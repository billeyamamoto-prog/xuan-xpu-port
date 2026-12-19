#include "r9700/paths.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

FILE* g_log_fp = nullptr;

void dual_printf(const char* fmt, ...) {
    va_list ap1;
    va_start(ap1, fmt);
    va_list ap2;
    va_copy(ap2, ap1);
    std::vprintf(fmt, ap1);
    std::fflush(stdout);
    if (g_log_fp) {
        std::vfprintf(g_log_fp, fmt, ap2);
        std::fflush(g_log_fp);
    }
    va_end(ap2);
    va_end(ap1);
}

#define HIP_CHECK(expr)                                                                        \
    do {                                                                                       \
        hipError_t _st = (expr);                                                               \
        if (_st != hipSuccess) {                                                               \
            dual_printf("[HIP FAIL] %s -> %s (%s:%d)\n",                                       \
                        #expr, hipGetErrorString(_st), __FILE__, __LINE__);                    \
            if (g_log_fp) std::fclose(g_log_fp);                                               \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

#define CHECK_GATE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            dual_printf("[GATE FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);                \
            if (g_log_fp) std::fclose(g_log_fp);                                               \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

uint64_t query_rocm_smi_vram_used_bytes() {
    FILE* fp = popen("rocm-smi --showmeminfo vram 2>/dev/null", "r");
    if (!fp) {
        return 0;
    }
    char line[512];
    uint64_t used_bytes = 0;
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (std::strstr(line, "GPU[0]") != nullptr &&
            std::strstr(line, "VRAM Total Used Memory (B):") != nullptr) {
            const char* colon = std::strrchr(line, ':');
            if (colon != nullptr) {
                used_bytes = std::strtoull(colon + 1, nullptr, 10);
                break;
            }
        }
    }
    pclose(fp);
    return used_bytes;
}

std::string query_rocm_smi_power_line() {
    FILE* fp = popen("rocm-smi --showpower 2>/dev/null", "r");
    if (!fp) return "N/A";
    char line[512];
    std::string out = "N/A";
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (std::strstr(line, "GPU[0]") != nullptr && std::strstr(line, "Power") != nullptr) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            out = s;
            break;
        }
    }
    pclose(fp);
    return out;
}

int64_t query_gpu_page_fault_count() {
    FILE* fp = popen("(dmesg 2>/dev/null || journalctl -k --no-pager 2>/dev/null) | grep -icE 'amdgpu.*fault|kfd.*fault|page fault|vm fault'", "r");
    if (!fp) return 0;
    char buf[128] = {};
    int64_t cnt = 0;
    if (std::fgets(buf, sizeof(buf), fp) != nullptr) {
        cnt = std::strtoll(buf, nullptr, 10);
    }
    pclose(fp);
    return cnt;
}

struct LatentMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    double psnr_db = 0.0;
    size_t nan_inf = 0;
};

LatentMetrics compute_metrics(const float* pred, const float* ref, size_t n) {
    double dot = 0.0;
    double pred_sq = 0.0;
    double ref_sq = 0.0;
    double diff_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    double ref_peak = 0.0;
    size_t nan_inf = 0;

    for (size_t i = 0; i < n; ++i) {
        const float pf = pred[i];
        const float rf = ref[i];
        if (!std::isfinite(pf)) {
            ++nan_inf;
            continue;
        }
        const double p = static_cast<double>(pf);
        const double r = static_cast<double>(rf);
        const double d = p - r;
        const double ad = std::abs(d);
        dot += p * r;
        pred_sq += p * p;
        ref_sq += r * r;
        diff_sq += d * d;
        abs_sum += ad;
        if (ad > max_abs) max_abs = ad;
        if (std::abs(r) > ref_peak) ref_peak = std::abs(r);
    }

    LatentMetrics m{};
    m.nan_inf = nan_inf;
    const double denom = std::sqrt(pred_sq) * std::sqrt(ref_sq);
    m.cos_sim = (denom > 0.0) ? (dot / denom) : 0.0;
    m.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    m.mae = (n > 0) ? (abs_sum / static_cast<double>(n)) : 0.0;
    m.max_abs = max_abs;
    const double rmse = (n > 0) ? std::sqrt(diff_sq / static_cast<double>(n)) : 0.0;
    m.psnr_db = (rmse > 0.0) ? (20.0 * std::log10(std::max(ref_peak, 1e-12) / rmse)) : 999.0;
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = (r9700::default_models_dir() + "/latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors");
    std::string in_path = "build/latent_544p_s20261215_final.safetensors";
    std::string ref_path = "build/ref_upscaler_3d_544p_to_1088p.safetensors";
    std::string log_path = "build/lane2a_upscaler3d_gpu.log";
    int warm_iters = 10;

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--in") == 0) {
            in_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0) {
            ref_path = argv[++i];
        } else if (std::strcmp(argv[i], "--log") == 0) {
            log_path = argv[++i];
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            warm_iters = std::max(1, std::atoi(argv[++i]));
        }
    }

    g_log_fp = std::fopen(log_path.c_str(), "w");
    CHECK_GATE(g_log_fp != nullptr, "Failed to open output log file");

    const int64_t pf_before = query_gpu_page_fault_count();
    const uint64_t vram_cold = query_rocm_smi_vram_used_bytes();

    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    {
        // Eagerly initialize HIP runtime, blit queue, and hipBLASLt gfx1201 BF16 code-object
        // module cache before sampling baseline VRAM (ROCm lazily loads Tensile .co on first matmul).
        void* warm = nullptr;
        HIP_CHECK(hipMalloc(&warm, 4096));
        HIP_CHECK(hipMemset(warm, 0, 4096));
        {
            r9700::kernels::BlasLtContext warm_blas;
            std::string werr;
            CHECK_GATE(warm_blas.init(4ULL * 1024ULL * 1024ULL, nullptr, &werr),
                       (std::string("warm_blas.init failed: ") + werr).c_str());
            auto* wa = static_cast<__hip_bfloat16*>(warm);
            auto* wb = wa + 256;
            auto* wc = wa + 512;
            auto* wbias = wa + 768;
            CHECK_GATE(warm_blas.linear_bf16(wa, wb, wbias, wc, 16, 16, 16, nullptr, &werr),
                       (std::string("warm_blas bias matmul failed: ") + werr).c_str());
            CHECK_GATE(warm_blas.linear_bf16(wa, wb, nullptr, wc, 16, 16, 16, nullptr, &werr),
                       (std::string("warm_blas nobias matmul failed: ") + werr).c_str());
            HIP_CHECK(hipDeviceSynchronize());
            warm_blas.release();
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(warm));
        hipMemPool_t def_pool = nullptr;
        if (hipDeviceGetDefaultMemPool(&def_pool, 0) == hipSuccess && def_pool != nullptr) {
            (void)hipMemPoolTrimTo(def_pool, 0);
        }
        HIP_CHECK(hipDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const uint64_t vram_baseline = query_rocm_smi_vram_used_bytes();
    CHECK_GATE(vram_baseline > 0, "rocm-smi VRAM query must succeed on GPU[0]");

    dual_printf("=== [Stage C] MiniMax-H3 3D Latent Upscaler BF16 GPU Verification ===\n");
    dual_printf("  Device         : %s (gcnArchName=%s, warpSize=%d)\n",
                prop.name, prop.gcnArchName, prop.warpSize);
    dual_printf("  Model (RO)     : %s\n", model_path.c_str());
    dual_printf("  Input Latent   : %s\n", in_path.c_str());
    dual_printf("  Oracle Ref     : %s\n", ref_path.c_str());

    std::string err;
    r9700::upscaler_3d::LatentUpscaler3D upscaler;
    CHECK_GATE(upscaler.load_and_probe(model_path, &err),
               (std::string("LatentUpscaler3D::load_and_probe failed: ") + err).c_str());

    const auto& cfg = upscaler.config();
    dual_printf("  Probed Config  : in_ch=%d out_ch=%d model_ch=%d emb_ch=%d groups=%d\n",
                cfg.in_channels, cfg.out_channels, cfg.model_channels, cfg.emb_channels, cfg.num_groups);
    dual_printf("  Schedule       : in_res=%d in_temp=%d out_res=%d out_temp=%d temp_k=%d tensors=%zu/%zu (%.2f MiB)\n",
                cfg.in_res_blocks, cfg.in_temporal_blocks, cfg.out_res_blocks, cfg.out_temporal_blocks,
                cfg.temporal_kernel, cfg.mapped_tensors, cfg.total_tensors,
                static_cast<double>(cfg.total_weight_bytes) / (1024.0 * 1024.0));
    CHECK_GATE(upscaler.unmapped_keys().empty() && cfg.mapped_tensors == cfg.total_tensors,
               "All 3D Latent Upscaler safetensors keys must map cleanly");

    r9700::SafetensorsMmap st_in;
    CHECK_GATE(st_in.open(in_path, &err), (std::string("Open input safetensors failed: ") + err).c_str());
    CHECK_GATE(st_in.has("video_latent"), "Missing 'video_latent' in input safetensors");
    const auto& in_t = st_in.at("video_latent");
    CHECK_GATE(in_t.dtype == r9700::DType::F32 && in_t.shape.size() == 5,
               "video_latent must be 5D F32 [B, C, T, H, W]");

    r9700::SafetensorsMmap st_ref;
    CHECK_GATE(st_ref.open(ref_path, &err), (std::string("Open ref safetensors failed: ") + err).c_str());
    CHECK_GATE(st_ref.has("upscaled_latent"), "Missing 'upscaled_latent' in ref safetensors");
    const auto& ref_t = st_ref.at("upscaled_latent");
    CHECK_GATE(ref_t.dtype == r9700::DType::F32 && ref_t.shape.size() == 5,
               "upscaled_latent must be 5D F32 [B, C, T, H, W]");

    const int32_t B = static_cast<int32_t>(in_t.shape[0]);
    const int32_t C = static_cast<int32_t>(in_t.shape[1]);
    const int32_t T = static_cast<int32_t>(in_t.shape[2]);
    const int32_t in_H = static_cast<int32_t>(in_t.shape[3]);
    const int32_t in_W = static_cast<int32_t>(in_t.shape[4]);
    const int32_t out_H = static_cast<int32_t>(ref_t.shape[3]);
    const int32_t out_W = static_cast<int32_t>(ref_t.shape[4]);

    CHECK_GATE(B == static_cast<int32_t>(ref_t.shape[0]) &&
               C == static_cast<int32_t>(ref_t.shape[1]) &&
               T == static_cast<int32_t>(ref_t.shape[2]),
               "Input/Output B, C, T mismatch");

    dual_printf("  Latent Shape   : [%d, %d, %d, %d, %d] -> [%d, %d, %d, %d, %d]\n",
                B, C, T, in_H, in_W, B, C, T, out_H, out_W);

    const auto budget = upscaler.estimate_vram_budget(B, T, in_H, in_W, out_H, out_W);
    const double mib = 1024.0 * 1024.0;
    dual_printf("  VmmPool Budget : total=%.2f MiB (weights=%.2f MiB, clip_act=%.2f MiB, slab=%.2f MiB, col=%.2f MiB, blas=%.2f MiB)\n",
                static_cast<double>(budget.vmm_aligned_bytes) / mib,
                static_cast<double>(budget.weights_bytes) / mib,
                static_cast<double>(budget.persistent_act_bytes) / mib,
                static_cast<double>(budget.slab_scratch_bytes) / mib,
                static_cast<double>(budget.l3_im2col_col_bytes) / mib,
                static_cast<double>(budget.blas_workspace_bytes) / mib);

    r9700::VmmPool pool;
    CHECK_GATE(pool.init(0, /*allow_fallback=*/true, &err),
               (std::string("VmmPool::init failed: ") + err).c_str());

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    auto t_stage0 = std::chrono::steady_clock::now();
    CHECK_GATE(upscaler.stage_to_vmm(pool, B, T, in_H, in_W, out_H, out_W, stream, &err),
               (std::string("stage_to_vmm failed: ") + err).c_str());
    auto t_stage1 = std::chrono::steady_clock::now();
    const double stage_ms = std::chrono::duration<double, std::milli>(t_stage1 - t_stage0).count();
    dual_printf("  Stage Upload   : %.2f ms (using_vmm=%s, mapped=%.2f MiB, sub_used=%.2f MiB)\n",
                stage_ms, pool.using_vmm() ? "true" : "false",
                static_cast<double>(pool.stage_mapped_bytes()) / mib,
                static_cast<double>(pool.sub_used()) / mib);

    const size_t in_bytes = in_t.nbytes();
    const size_t out_bytes = ref_t.nbytes();
    const size_t out_numel = out_bytes / sizeof(float);

    float* d_in = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, in_bytes));
    HIP_CHECK(hipMalloc(&d_out, out_bytes));
    HIP_CHECK(hipMemcpy(d_in, in_t.host_ptr, in_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_out, 0, out_bytes));
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

    // 1. Cold run (includes hipBLASLt heuristic selection + cache population)
    auto t_cold0 = std::chrono::steady_clock::now();
    HIP_CHECK(hipEventRecord(ev_start, stream));
    CHECK_GATE(upscaler.upscale_gpu(d_in, d_out, B, T, in_H, in_W, out_H, out_W, stream, &err),
               (std::string("upscale_gpu cold run failed: ") + err).c_str());
    HIP_CHECK(hipEventRecord(ev_stop, stream));
    HIP_CHECK(hipEventSynchronize(ev_stop));
    auto t_cold1 = std::chrono::steady_clock::now();

    float cold_ev_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&cold_ev_ms, ev_start, ev_stop));
    const double cold_wall_ms = std::chrono::duration<double, std::milli>(t_cold1 - t_cold0).count();

    uint64_t vram_peak = query_rocm_smi_vram_used_bytes();
    std::string power_snap = query_rocm_smi_power_line();

    std::vector<float> h_out(out_numel, 0.0f);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, out_bytes, hipMemcpyDeviceToHost));
    const auto metrics = compute_metrics(h_out.data(), static_cast<const float*>(ref_t.host_ptr), out_numel);

    // 2. Warm timed runs
    std::vector<double> warm_ms(static_cast<size_t>(warm_iters), 0.0);
    for (int it = 0; it < warm_iters; ++it) {
        HIP_CHECK(hipEventRecord(ev_start, stream));
        CHECK_GATE(upscaler.upscale_gpu(d_in, d_out, B, T, in_H, in_W, out_H, out_W, stream, &err),
                   (std::string("upscale_gpu warm run failed: ") + err).c_str());
        HIP_CHECK(hipEventRecord(ev_stop, stream));
        HIP_CHECK(hipEventSynchronize(ev_stop));
        float elapsed = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&elapsed, ev_start, ev_stop));
        warm_ms[static_cast<size_t>(it)] = static_cast<double>(elapsed);
        if (it == warm_iters / 2) {
            vram_peak = std::max(vram_peak, query_rocm_smi_vram_used_bytes());
            power_snap = query_rocm_smi_power_line();
        }
    }

    std::vector<double> sorted_ms = warm_ms;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    const double min_ms = sorted_ms.front();
    const double max_ms = sorted_ms.back();
    const double median_ms = (sorted_ms.size() % 2 == 1)
        ? sorted_ms[sorted_ms.size() / 2]
        : 0.5 * (sorted_ms[sorted_ms.size() / 2 - 1] + sorted_ms[sorted_ms.size() / 2]);
    const size_t p90_idx = std::min(sorted_ms.size() - 1,
                                    static_cast<size_t>(std::ceil(0.90 * static_cast<double>(sorted_ms.size()))) - 1);
    const double p90_ms = sorted_ms[p90_idx];
    const double mean_ms = std::accumulate(sorted_ms.begin(), sorted_ms.end(), 0.0) / static_cast<double>(sorted_ms.size());

    // 3. Release GPU stage & test buffers and verify VRAM return
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    upscaler.release_gpu(&pool);
    CHECK_GATE(!pool.has_active_stage() && pool.stage_mapped_bytes() == 0,
               "VmmPool stage must be 100% unmapped after release_gpu");
    HIP_CHECK(hipStreamDestroy(stream));
    {
        hipMemPool_t def_pool = nullptr;
        if (hipDeviceGetDefaultMemPool(&def_pool, 0) == hipSuccess && def_pool != nullptr) {
            (void)hipMemPoolTrimTo(def_pool, 0);
        }
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    const uint64_t vram_final = query_rocm_smi_vram_used_bytes();
    const int64_t pf_after = query_gpu_page_fault_count();
    const int64_t pf_delta = std::max<int64_t>(0, pf_after - pf_before);
    const int64_t vram_release_delta_b =
        static_cast<int64_t>(vram_final) - static_cast<int64_t>(vram_baseline);

    dual_printf("\n--- Numerical Parity vs PyTorch BF16 Oracle ---\n");
    dual_printf("  Elements       : %zu\n", out_numel);
    dual_printf("  NaN / Inf      : %zu\n", metrics.nan_inf);
    dual_printf("  cos_sim        : %.8f  (gate > 0.999)\n", metrics.cos_sim);
    dual_printf("  relL2          : %.6e  (gate < 5.0e-3)\n", metrics.rel_l2);
    dual_printf("  MAE            : %.6e\n", metrics.mae);
    dual_printf("  max_abs        : %.6e\n", metrics.max_abs);
    dual_printf("  PSNR           : %.2f dB\n", metrics.psnr_db);

    dual_printf("\n--- R9700 210W Latency Benchmark (124 frames: T=37, 544p -> 1088p) ---\n");
    dual_printf("  PyTorch Ref    : cold = 6038.26 ms | warm = 5581.67 ms | peak_alloc = 5682.34 MiB\n");
    dual_printf("  Engine Cold    : %.2f ms (HIP event) / %.2f ms (wall)\n", cold_ev_ms, cold_wall_ms);
    dual_printf("  Engine Warm    : ");
    for (size_t i = 0; i < warm_ms.size(); ++i) {
        dual_printf("%s%.2f", (i == 0 ? "" : ", "), warm_ms[i]);
    }
    dual_printf(" ms\n");
    dual_printf("  Warm Summary   : min=%.2f ms | median=%.2f ms | P90=%.2f ms | mean=%.2f ms | max=%.2f ms (gate < 4000.0 ms)\n",
                min_ms, median_ms, p90_ms, mean_ms, max_ms);
    dual_printf("  Speedup vs PT  : %.2fx (median %.2f ms vs 5581.67 ms)\n", 5581.67 / median_ms, median_ms);

    dual_printf("\n--- VRAM, Power & Page-Fault Telemetry ---\n");
    dual_printf("  Power Snapshot : %s\n", power_snap.c_str());
    dual_printf("  VRAM Cold      : %.2f MiB\n", static_cast<double>(vram_cold) / mib);
    dual_printf("  VRAM Baseline  : %.2f MiB  (post HIP + hipBLASLt module load, +%0.2f MiB vs cold)\n",
                static_cast<double>(vram_baseline) / mib,
                static_cast<double>(static_cast<int64_t>(vram_baseline) - static_cast<int64_t>(vram_cold)) / mib);
    dual_printf("  VRAM Peak      : %.2f MiB  (gate < 8192.00 MiB)\n", static_cast<double>(vram_peak) / mib);
    dual_printf("  VRAM Post-Free : %.2f MiB  (delta vs baseline = %+.2f MiB, gate <= +32.00 MiB)\n",
                static_cast<double>(vram_final) / mib,
                static_cast<double>(vram_release_delta_b) / mib);
    dual_printf("  PF_DELTA       : %lld  (before=%lld, after=%lld, gate == 0)\n",
                static_cast<long long>(pf_delta),
                static_cast<long long>(pf_before),
                static_cast<long long>(pf_after));

    CHECK_GATE(metrics.nan_inf == 0, "Output contains NaN/Inf");
    CHECK_GATE(metrics.cos_sim > 0.999, "cos_sim must exceed 0.999");
    CHECK_GATE(metrics.rel_l2 < 5e-3, "relL2 must be < 5e-3");
    CHECK_GATE(median_ms < 4000.0, "Warm median latency must be < 4000.0 ms");
    CHECK_GATE(p90_ms < 4000.0, "Warm P90 latency must be < 4000.0 ms");
    CHECK_GATE(vram_peak < (8ULL * 1024ULL * 1024ULL * 1024ULL), "Peak VRAM must be < 8 GiB");
    CHECK_GATE(vram_release_delta_b <= static_cast<int64_t>(32ULL * 1024ULL * 1024ULL),
               "Post-release VRAM delta must be <= +32 MiB");
    CHECK_GATE(pf_delta == 0, "PF_DELTA must be 0");

    dual_printf("\n[ALL STAGE C GATES PASSED] MiniMax-H3 3D Latent Upscaler BF16 verified on R9700!\n");
    if (g_log_fp) {
        std::fclose(g_log_fp);
        g_log_fp = nullptr;
    }
    return 0;
}
