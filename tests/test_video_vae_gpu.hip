#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "codecs/video_vae/av_mux_io.hpp"
#include "codecs/video_vae/video_vae_gpu.hpp"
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
#include <string>
#include <thread>
#include <vector>

namespace {

FILE* g_log_fp = nullptr;
void dual_printf(const char* fmt, ...) {
    va_list ap1, ap2;
    va_start(ap1, fmt);
    va_copy(ap2, ap1);
    std::vprintf(fmt, ap1);
    std::fflush(stdout);
    if (g_log_fp) { std::vfprintf(g_log_fp, fmt, ap2); std::fflush(g_log_fp); }
    va_end(ap2);
    va_end(ap1);
}

#define HIP_CHECK(expr) do { hipError_t _st = (expr); if (_st != hipSuccess) { \
    dual_printf("[HIP FAIL] %s -> %s (%s:%d)\n", #expr, hipGetErrorString(_st), __FILE__, __LINE__); \
    if (g_log_fp) std::fclose(g_log_fp); return 1; } } while (0)

#define CHECK_GATE(cond, msg) do { if (!(cond)) { \
    dual_printf("[GATE FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
    if (g_log_fp) std::fclose(g_log_fp); return 1; } } while (0)

uint64_t query_rocm_smi_vram_used_bytes() {
    FILE* fp = popen("rocm-smi --showmeminfo vram 2>/dev/null", "r");
    if (!fp) return 0;
    char line[512];
    uint64_t used = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strstr(line, "GPU[0]") && std::strstr(line, "VRAM Total Used Memory (B):")) {
            const char* c = std::strrchr(line, ':');
            if (c) used = std::strtoull(c + 1, nullptr, 10);
            break;
        }
    }
    pclose(fp);
    return used;
}

std::string query_rocm_smi_power_line() {
    FILE* fp = popen("rocm-smi --showpower 2>/dev/null", "r");
    if (!fp) return "N/A";
    char line[512];
    std::string out = "N/A";
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strstr(line, "GPU[0]") && std::strstr(line, "Power")) {
            out = line;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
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
    int64_t cnt = std::fgets(buf, sizeof(buf), fp) ? std::strtoll(buf, nullptr, 10) : 0;
    pclose(fp);
    return cnt;
}

struct FrameMetrics {
    double psnr_db = 0.0, ssim = 0.0, mae = 0.0;
    size_t nan_inf = 0;
};

double compute_ssim_f32_frames(const float* a, const float* b, int32_t nf, int32_t h, int32_t w) {
    constexpr double kC1 = 0.01 * 0.01, kC2 = 0.03 * 0.03;
    const int32_t bh = h / 8, bw = w / 8;
    double ssim_sum = 0.0;
    int64_t count = 0;
    for (int32_t f = 0; f < nf; ++f) {
        const float* fa = a + static_cast<size_t>(f) * h * w * 3ULL;
        const float* fb = b + static_cast<size_t>(f) * h * w * 3ULL;
        for (int32_t by = 0; by < bh; ++by) {
            for (int32_t bx = 0; bx < bw; ++bx) {
                for (int32_t c = 0; c < 3; ++c) {
                    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
                    for (int32_t dy = 0; dy < 8; ++dy) {
                        for (int32_t dx = 0; dx < 8; ++dx) {
                            const size_t idx = (static_cast<size_t>(by * 8 + dy) * w + (bx * 8 + dx)) * 3ULL + c;
                            const double vx = fa[idx], vy = fb[idx];
                            sx += vx; sy += vy; sxx += vx * vx; syy += vy * vy; sxy += vx * vy;
                        }
                    }
                    const double mx = sx / 64.0, my = sy / 64.0;
                    const double vx = std::max(0.0, sxx / 64.0 - mx * mx);
                    const double vy = std::max(0.0, syy / 64.0 - my * my);
                    const double cxy = sxy / 64.0 - mx * my;
                    ssim_sum += ((2.0 * mx * my + kC1) * (2.0 * cxy + kC2)) / ((mx * mx + my * my + kC1) * (vx + vy + kC2));
                    ++count;
                }
            }
        }
    }
    return count > 0 ? (ssim_sum / static_cast<double>(count)) : 0.0;
}

FrameMetrics eval_keyframes_f32(
    const std::vector<float>& pred_all, int32_t nf, int32_t h, int32_t w,
    const float* ref_kf_f32, const std::vector<int32_t>& idx1)
{
    FrameMetrics m{};
    const size_t fe = static_cast<size_t>(h) * w * 3ULL;
    for (float v : pred_all) if (!std::isfinite(v)) ++m.nan_inf;
    std::vector<float> pred_kf(idx1.size() * fe, 0.0f);
    double diff_sq = 0.0, abs_sum = 0.0;
    const size_t tot = idx1.size() * fe;
    for (size_t k = 0; k < idx1.size(); ++k) {
        const float* src = pred_all.data() + static_cast<size_t>(std::clamp(idx1[k] - 1, 0, nf - 1)) * fe;
        std::memcpy(pred_kf.data() + k * fe, src, fe * 4ULL);
        const float* ref = ref_kf_f32 + k * fe;
        for (size_t i = 0; i < fe; ++i) {
            const double d = static_cast<double>(src[i]) - static_cast<double>(ref[i]);
            diff_sq += d * d; abs_sum += std::abs(d);
        }
    }
    const double mse = diff_sq / static_cast<double>(tot);
    m.psnr_db = (mse > 0.0) ? (10.0 * std::log10(1.0 / mse)) : 999.0;
    m.mae = abs_sum / static_cast<double>(tot);
    m.ssim = compute_ssim_f32_frames(pred_kf.data(), ref_kf_f32, static_cast<int32_t>(idx1.size()), h, w);
    return m;
}

FrameMetrics eval_all_u8(const uint8_t* pred_u8, const uint8_t* ref_u8, int32_t nf, int32_t h, int32_t w) {
    FrameMetrics m{};
    const size_t fe = static_cast<size_t>(h) * w * 3ULL, tot = static_cast<size_t>(nf) * fe;
    double diff_sq = 0.0, abs_sum = 0.0;
    for (size_t i = 0; i < tot; ++i) {
        const double d = (static_cast<double>(pred_u8[i]) - static_cast<double>(ref_u8[i])) / 255.0;
        diff_sq += d * d; abs_sum += std::abs(d);
    }
    const double mse = diff_sq / static_cast<double>(tot);
    m.psnr_db = (mse > 0.0) ? (10.0 * std::log10(1.0 / mse)) : 999.0;
    m.mae = abs_sum / static_cast<double>(tot);
    std::vector<float> pa, pb;
    int32_t s_cnt = 0;
    for (int32_t f = 0; f < nf; f += std::max(1, nf / 12)) {
        for (size_t i = 0; i < fe; ++i) {
            pa.push_back(static_cast<float>(pred_u8[static_cast<size_t>(f) * fe + i]) / 255.0f);
            pb.push_back(static_cast<float>(ref_u8[static_cast<size_t>(f) * fe + i]) / 255.0f);
        }
        ++s_cnt;
    }
    m.ssim = compute_ssim_f32_frames(pa.data(), pb.data(), s_cnt, h, w);
    return m;
}

struct CaseSpec {
    const char* name; std::string vae_path; const char* lat_path; const char* ref_path;
    double max_sec_gate; double pytorch_ref_sec; bool emit_av_mp4;
};

} // namespace

int main(int argc, char** argv) {
    std::string filter = "all", log_path = "build/lane2a_video_vae_gpu.log";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--case") == 0) filter = argv[++i];
        else if (std::strcmp(argv[i], "--log") == 0) log_path = argv[++i];
    }
    g_log_fp = std::fopen(log_path.c_str(), "w");
    CHECK_GATE(g_log_fp != nullptr, "Failed to open log file");

    const int64_t pf_before = query_gpu_page_fault_count();
    const uint64_t vram_cold = query_rocm_smi_vram_used_bytes();
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    {
        const size_t warm_ws_bytes = 96ULL << 20;
        const size_t warm_buf_bytes = 512ULL << 20;
        void* warm = nullptr;
        void* warm_ws = nullptr;
        HIP_CHECK(hipMalloc(&warm, warm_buf_bytes));
        HIP_CHECK(hipMalloc(&warm_ws, warm_ws_bytes));
        HIP_CHECK(hipMemset(warm, 0, 65536));
        hipStream_t wstream = nullptr;
        HIP_CHECK(hipStreamCreate(&wstream));
        r9700::kernels::BlasLtContext warm_blas;
        std::string werr;
        CHECK_GATE(warm_blas.init(warm_ws_bytes, warm_ws, &werr), werr.c_str());
        auto* wa = static_cast<__hip_bfloat16*>(warm);
        auto* wb = reinterpret_cast<__hip_bfloat16*>(static_cast<uint8_t*>(warm) + (128ULL << 20));
        auto* wc = reinterpret_cast<__hip_bfloat16*>(static_cast<uint8_t*>(warm) + (272ULL << 20));
        auto* wbias = reinterpret_cast<__hip_bfloat16*>(static_cast<uint8_t*>(warm) + (496ULL << 20));
        HIP_CHECK(hipMemsetAsync(wb, 0, 65536, wstream));
        HIP_CHECK(hipMemsetAsync(wc, 0, 65536, wstream));
        HIP_CHECK(hipMemsetAsync(wbias, 0, 65536, wstream));
        const int32_t warm_ms[] = {16, 1280, 1285, 1792, 1797, 6400, 6425, 8960, 8985};
        const int32_t warm_nks[][2] = {
            {2048, 24}, {6144, 2048}, {2048, 2048}, {11264, 2048}, {2048, 5632}, {3072, 2048}
        };
        for (int32_t wm : warm_ms) {
            for (const auto& nk : warm_nks) {
                CHECK_GATE(warm_blas.linear_bf16(wa, wb, wbias, wc, wm, nk[0], nk[1], wstream, &werr), werr.c_str());
                CHECK_GATE(warm_blas.linear_bf16(wa, wb, nullptr, wc, wm, nk[0], nk[1], wstream, &werr), werr.c_str());
            }
        }
        // Pre-load all linked HSA code objects (.hip.co) + kernarg/queue/VMM pools before baseline.
        r9700::kernels::launch_convrot_quant_i8(
            wa, reinterpret_cast<int8_t*>(wc), reinterpret_cast<float*>(wbias),
            16, 256, 256, false, true, wstream);
        r9700::QuantWeightView warm_qw{};
        warm_qw.qdata = reinterpret_cast<const int8_t*>(wb);
        warm_qw.scale = reinterpret_cast<const float*>(wbias);
        warm_qw.bias = nullptr;
        warm_qw.N = 256;
        warm_qw.K = 256;
        warm_qw.convrot_group = 256;
        warm_qw.weight_tiled = true;
        r9700::kernels::launch_gemm_i8_bf16(
            reinterpret_cast<const int8_t*>(wc), warm_qw, reinterpret_cast<const float*>(wbias),
            wa, 16, true, wstream);
        r9700::kernels::AttnQKVDesc warm_aqkv{wa, wa, wa, 3 * 4 * 64};
        r9700::kernels::launch_attn_dense_wmma(warm_aqkv, wc, warm_ws, 16, 4, 64, 0.125f, wstream);
        r9700::video_vae::kernels::launch_rmsnorm_bf16(wa, wb, wc, 16, 256, 1e-6f, wstream);
        r9700::video_vae::kernels::launch_vit3d_flash_attn_d64_wmma_bf16_batched(wa, wc, 1, 16, 4, 0.125f, wstream);
        r9700::audio_vae::launch_snake_beta_f32(
            reinterpret_cast<const float*>(wa), reinterpret_cast<const float*>(wb),
            reinterpret_cast<const float*>(wbias), reinterpret_cast<float*>(wc),
            1, 16, 16, wstream);
        {
            r9700::VmmPool warm_pool;
            if (warm_pool.init(0, true, &werr)) {
                (void)warm_pool.allocate_stage(2ULL << 20, &werr);
                warm_pool.release_stage();
            }
        }
        HIP_CHECK(hipStreamSynchronize(wstream));
        HIP_CHECK(hipStreamDestroy(wstream));
        HIP_CHECK(hipDeviceSynchronize());
        warm_blas.release();
        HIP_CHECK(hipFree(warm_ws));
        HIP_CHECK(hipFree(warm));
        hipMemPool_t def_pool = nullptr;
        if (hipDeviceGetDefaultMemPool(&def_pool, 0) == hipSuccess && def_pool) (void)hipMemPoolTrimTo(def_pool, 0);
        HIP_CHECK(hipDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    const uint64_t vram_baseline = query_rocm_smi_vram_used_bytes();
    const double mib = 1024.0 * 1024.0;
    dual_printf("=== [Stage D] MiniMax-H3 ViT3D Video VAE + AV MP4 GPU Verification ===\n");
    dual_printf("  Device: %s (%s, warp=%d) | VRAM Cold=%.2f MiB | Baseline=%.2f MiB\n",
                prop.name, prop.gcnArchName, prop.warpSize,
                static_cast<double>(vram_cold) / mib, static_cast<double>(vram_baseline) / mib);

    const CaseSpec cases[] = {
        {"544p_fp16", (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors"),
         "build/latent_544p_s20261215_final.safetensors", "build/ref_video_vae_544p_fp16.safetensors", 13.0, 15.31, false},
        {"544p_int8", (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
         "build/latent_544p_s20261215_final.safetensors", "build/ref_video_vae_544p_int8.safetensors", 8.0, 13.18, false},
        {"1088p_fp16", (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors"),
         "build/latent_1088p_s20261215_final.safetensors", "build/ref_video_vae_1088p_fp16.safetensors", 48.0, 58.40, false},
        {"1088p_int8", (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
         "build/latent_1088p_s20261215_final.safetensors", "build/ref_video_vae_1088p_int8.safetensors", 25.0, 48.22, true},
    };

    r9700::VmmPool pool;
    std::string err;
    CHECK_GATE(pool.init(0, true, &err), err.c_str());
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    uint64_t global_vram_peak = vram_baseline;
    bool all_passed = true;

    for (const auto& cs : cases) {
        if (filter != "all" && filter != cs.name) continue;
        dual_printf("\n--- Case [%s] ---\n", cs.name);
        r9700::video_vae::VideoVAE vae;
        CHECK_GATE(vae.load_and_probe(cs.vae_path, &err), err.c_str());
        r9700::SafetensorsMmap st_in, st_ref;
        CHECK_GATE(st_in.open(cs.lat_path, &err), err.c_str());
        CHECK_GATE(st_ref.open(cs.ref_path, &err), err.c_str());
        const auto& lat = st_in.at("video_latent");
        const int32_t B = lat.shape[0], C = lat.shape[1], T = lat.shape[2], H = lat.shape[3], W = lat.shape[4];

        r9700::video_vae::VideoVaeGpuSession sess;
        CHECK_GATE(r9700::video_vae::stage_video_vae_decoder_gpu(
                       vae, pool, sess, 7, vae.config().tile_size, vae.config().tile_size, stream, &err), err.c_str());

        std::vector<float> frames_f32;
        int32_t nf = 0, out_h = 0, out_w = 0;
        auto t0 = std::chrono::steady_clock::now();
        CHECK_GATE(r9700::video_vae::decode_video_vae_latents_gpu(
                       sess, static_cast<const float*>(lat.host_ptr), B, C, T, H, W, frames_f32, nf, out_h, out_w, stream, &err), err.c_str());
        auto t1 = std::chrono::steady_clock::now();
        const double cold_s = std::chrono::duration<double>(t1 - t0).count();
        uint64_t case_peak = query_rocm_smi_vram_used_bytes();
        std::string pwr = query_rocm_smi_power_line();

        auto tw0 = std::chrono::steady_clock::now();
        CHECK_GATE(r9700::video_vae::decode_video_vae_latents_gpu(
                       sess, static_cast<const float*>(lat.host_ptr), B, C, T, H, W, frames_f32, nf, out_h, out_w, stream, &err), err.c_str());
        auto tw1 = std::chrono::steady_clock::now();
        const double warm_s = std::chrono::duration<double>(tw1 - tw0).count();
        case_peak = std::max(case_peak, query_rocm_smi_vram_used_bytes());
        global_vram_peak = std::max(global_vram_peak, case_peak);

        const std::vector<int32_t> kf_idx = {1, 30, 62, 93, 120};
        const auto mkf = eval_keyframes_f32(frames_f32, nf, out_h, out_w,
                                            static_cast<const float*>(st_ref.at("keyframes_f32").host_ptr), kf_idx);
        std::vector<uint8_t> pred_u8(frames_f32.size());
        r9700::video_vae::convert_rgb_f32_to_u8(frames_f32.data(), pred_u8.data(), frames_f32.size());
        const auto mu8 = eval_all_u8(pred_u8.data(), static_cast<const uint8_t*>(st_ref.at("frames_u8").host_ptr), nf, out_h, out_w);
        r9700::video_vae::release_video_vae_decoder_gpu(sess);

        if (cs.emit_av_mp4) {
            CHECK_GATE(r9700::video_vae::write_stage_d_keyframe_pngs(
                           pred_u8.data(), nf, out_h, out_w, kf_idx, "build/qa_stage_d_1088p_cpp", &err), err.c_str());
            const auto& alat = st_in.at("audio_latent");
            r9700::audio_vae::MiniMaxAudioVAE avae;
            CHECK_GATE(avae.probe_safetensors((r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors"), &err), err.c_str());
            const int32_t ab = alat.shape[0], as_ch = alat.shape[2], at_lat = alat.shape[3];
            const size_t aw_b = avae.required_weight_bytes(), aws_b = avae.required_workspace_bytes(ab, as_ch, at_lat);
            const size_t ain_b = alat.nbytes();
            const int32_t out_samples = at_lat * avae.schema().hop_length;
            const size_t aout_b = static_cast<size_t>(ab) * as_ch * out_samples * 4ULL;
            CHECK_GATE(pool.allocate_stage(aw_b + aws_b + ain_b + aout_b + (16ULL << 20), &err) != nullptr, err.c_str());
            void* d_aw = pool.sub_alloc(aw_b + 4096, 256);
            void* d_aws = pool.sub_alloc(aws_b + 4096, 256);
            auto* d_ain = static_cast<float*>(pool.sub_alloc(ain_b, 256));
            auto* d_aout = static_cast<float*>(pool.sub_alloc(aout_b, 256));
            CHECK_GATE(avae.upload_weights(d_aw, aw_b + 4096, stream, &err), err.c_str());
            HIP_CHECK(hipMemcpyAsync(d_ain, alat.host_ptr, ain_b, hipMemcpyHostToDevice, stream));
            CHECK_GATE(avae.decode_gpu(d_ain, d_aout, ab, as_ch, at_lat, d_aws, aws_b + 4096, stream, &err), err.c_str());
            std::vector<float> h_audio(static_cast<size_t>(as_ch) * out_samples);
            HIP_CHECK(hipMemcpyAsync(h_audio.data(), d_aout, aout_b, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            global_vram_peak = std::max(global_vram_peak, query_rocm_smi_vram_used_bytes());
            avae.release_device();
            pool.release_stage();
            CHECK_GATE(r9700::video_vae::mux_rgb24_and_planar_f32_audio_mp4(
                           pred_u8.data(), nf, out_h, out_w, 24,
                           h_audio.data(), as_ch, out_samples, avae.schema().sample_rate,
                           "build/out_1088p_stage_d_cpp_av.mp4", &err), err.c_str());
            dual_printf("  [AV MUX] Wrote build/out_1088p_stage_d_cpp_av.mp4 + 5 PNGs in build/qa_stage_d_1088p_cpp/\n");
        }

        dual_printf("  Shape          : [%d, %d, %d, 3] | Cold=%.3f s | Warm=%.3f s (gate < %.1f s) | Speedup vs PyTorch (%.2f s) = %.2fx\n",
                    nf, out_h, out_w, cold_s, warm_s, cs.max_sec_gate, cs.pytorch_ref_sec, cs.pytorch_ref_sec / warm_s);
        dual_printf("  Keyframes F32  : PSNR=%.3f dB | SSIM=%.6f | MAE=%.6e | NaN/Inf=%zu\n", mkf.psnr_db, mkf.ssim, mkf.mae, mkf.nan_inf);
        dual_printf("  Full-124f U8   : PSNR=%.3f dB | SSIM=%.6f | MAE=%.6e\n", mu8.psnr_db, mu8.ssim, mu8.mae);
        dual_printf("  VRAM Peak      : %.2f MiB | Power: %s\n", static_cast<double>(case_peak) / mib, pwr.c_str());
        if (mkf.nan_inf != 0 || mkf.psnr_db <= 45.0 || mkf.ssim <= 0.995 || warm_s >= cs.max_sec_gate) all_passed = false;
    }

    HIP_CHECK(hipStreamDestroy(stream));
    hipMemPool_t def_pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&def_pool, 0) == hipSuccess && def_pool) (void)hipMemPoolTrimTo(def_pool, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    const uint64_t vram_final = query_rocm_smi_vram_used_bytes();
    const int64_t vram_delta = static_cast<int64_t>(vram_final) - static_cast<int64_t>(vram_baseline);
    const int64_t pf_delta = std::max<int64_t>(0, query_gpu_page_fault_count() - pf_before);
    dual_printf("\n=== Final Telemetry ===\n");
    dual_printf("  Global Peak VRAM : %.2f MiB (gate < 18432.00 MiB)\n", static_cast<double>(global_vram_peak) / mib);
    dual_printf("  VRAM Post-Free   : %.2f MiB (delta = %+.2f MiB, gate <= +32.00 MiB)\n", static_cast<double>(vram_final) / mib, static_cast<double>(vram_delta) / mib);
    dual_printf("  PF_DELTA         : %lld (gate == 0)\n", static_cast<long long>(pf_delta));

    CHECK_GATE(all_passed, "One or more Stage D numerical/latency gates failed");
    CHECK_GATE(global_vram_peak < (18ULL << 30), "Peak VRAM exceeded 18 GiB");
    CHECK_GATE(vram_delta <= static_cast<int64_t>(32ULL << 20), "Post-Free VRAM delta exceeded +32 MiB");
    CHECK_GATE(pf_delta == 0, "PF_DELTA must be 0");
    dual_printf("\n[ALL STAGE D GATES PASSED]\n");
    if (g_log_fp) std::fclose(g_log_fp);
    return 0;
}
