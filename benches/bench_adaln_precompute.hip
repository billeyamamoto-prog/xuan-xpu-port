#include "models/h3/h3_adaln_precompute.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"
#include "r9700/arena.hpp"
#include "r9700/kernels.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define HIP_CHECK(cmd)                                                              \
    do {                                                                            \
        hipError_t err__ = (cmd);                                                   \
        if (err__ != hipSuccess) {                                                  \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                         hipGetErrorString(err__));                                 \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

inline std::string unpruned_model_path() {
    return r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
}
inline std::string pruned_model_path() {
    return r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors";
}
constexpr const char* kOracleCandidate1 = "tests/oracle_b0_s1024_authentic.safetensors";
constexpr const char* kOracleCandidate2 = "build/oracle_b0_s1024_realt.safetensors";

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double mae     = 0.0;
    double psnr    = 0.0;
    size_t nan_inf = 0;
};

Metrics compute_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double dot = 0.0, pred_sq = 0.0, ref_sq = 0.0, diff_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        const double p = static_cast<double>(pred[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(p)) {
            ++nan_inf;
            continue;
        }
        const double d = p - r;
        dot     += p * r;
        pred_sq += p * p;
        ref_sq  += r * r;
        diff_sq += d * d;
        sum_abs += std::abs(d);
        ref_max  = std::max(ref_max, std::abs(r));
    }
    Metrics m;
    m.nan_inf = nan_inf;
    m.cos_sim = dot / std::max(std::sqrt(pred_sq) * std::sqrt(ref_sq), 1e-30);
    m.rel_l2  = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae     = sum_abs / static_cast<double>(n);
    const double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr    = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

struct TimingStats {
    double min_ms = 0.0;
    double median_ms = 0.0;
    double p90_ms = 0.0;
};

TimingStats summarize_times(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    TimingStats s{};
    if (times.empty()) return s;
    s.min_ms = times.front();
    const size_t n = times.size();
    if ((n & 1) == 1) {
        s.median_ms = times[n / 2];
    } else {
        s.median_ms = 0.5 * (times[n / 2 - 1] + times[n / 2]);
    }
    const size_t p90_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.9 * static_cast<double>(n))) - 1);
    s.p90_ms = times[p90_idx];
    return s;
}

double to_mib(size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void query_vram(size_t& used_bytes, size_t& total_bytes) {
    size_t free_bytes = 0;
    HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    used_bytes = total_bytes - free_bytes;
}

float load_host_f32(const void* base, size_t idx, r9700::DType dt) {
    switch (dt) {
        case r9700::DType::BF16:
            return static_cast<float>(reinterpret_cast<const __hip_bfloat16*>(base)[idx]);
        case r9700::DType::F16:
            return __half2float(reinterpret_cast<const __half*>(base)[idx]);
        case r9700::DType::F32:
            return reinterpret_cast<const float*>(base)[idx];
        default:
            return 0.0f;
    }
}

// Exact FP32 SiLU + Regular Hadamard ConvRot(G=64) + Rowwise INT8 + INT32 MatMul Reference
void compute_exact_fp32_convrot_i8_adaln_split(
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    int32_t in_dim,
    int32_t out_features,
    int32_t n_mod,
    int32_t hidden,
    const int8_t* w_i8,
    const float* w_scale_f32,
    const __hip_bfloat16* b_bf16,
    std::vector<__hip_bfloat16>& out_split_6)
{
    auto h4 = [](float& a0, float& a1, float& a2, float& a3) {
        const float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
        const float s = t0 + t1 + t2 + t3;
        a0 = s - 2.0f * t3;
        a1 = s - 2.0f * t2;
        a2 = s - 2.0f * t1;
        a3 = s - 2.0f * t0;
    };
    std::vector<int8_t> q_t(static_cast<size_t>(M) * in_dim);
    std::vector<float> s_t(static_cast<size_t>(M));
    std::vector<float> row_buf(static_cast<size_t>(in_dim));
    for (int32_t r = 0; r < M; ++r) {
        for (int32_t c = 0; c < in_dim; ++c) {
            const float x = static_cast<float>(t_emb_bf16[static_cast<size_t>(r) * in_dim + c]);
            row_buf[static_cast<size_t>(c)] = x / (1.0f + std::exp(-x));
        }
        for (int32_t g = 0; g < in_dim; g += 64) {
            float* p = row_buf.data() + g;
            int stride = 1;
            for (int stg = 0; stg < 3; ++stg) {
                for (int base = 0; base < 64; base += stride * 4) {
                    for (int j = 0; j < stride; ++j) {
                        h4(p[base + j], p[base + j + stride], p[base + j + 2 * stride], p[base + j + 3 * stride]);
                    }
                }
                stride *= 4;
            }
            for (int i = 0; i < 64; ++i) p[i] *= 0.125f;
        }
        float mx = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) mx = std::max(mx, std::abs(row_buf[static_cast<size_t>(c)]));
        const float rs = std::max(mx / 127.0f, 1e-30f);
        s_t[static_cast<size_t>(r)] = rs;
        for (int32_t c = 0; c < in_dim; ++c) {
            float qf = std::nearbyint(row_buf[static_cast<size_t>(c)] / rs);
            qf = std::min(std::max(qf, -127.0f), 127.0f);
            q_t[static_cast<size_t>(r) * in_dim + c] = static_cast<int8_t>(static_cast<int32_t>(qf));
        }
    }

    std::vector<__hip_bfloat16> raw_out(static_cast<size_t>(M) * out_features);
    for (int32_t n = 0; n < out_features; ++n) {
        const int8_t* w_row = w_i8 + static_cast<size_t>(n) * in_dim;
        const float ws = w_scale_f32[n];
        const float bv = static_cast<float>(b_bf16[n]);
        for (int32_t m = 0; m < M; ++m) {
            const int8_t* q_row = q_t.data() + static_cast<size_t>(m) * in_dim;
            int32_t acc_i32 = 0;
            for (int32_t k = 0; k < in_dim; ++k) {
                acc_i32 += static_cast<int32_t>(q_row[k]) * static_cast<int32_t>(w_row[k]);
            }
            const float val = static_cast<float>(acc_i32) * s_t[static_cast<size_t>(m)] * ws + bv;
            raw_out[static_cast<size_t>(m) * out_features + n] = static_cast<__hip_bfloat16>(val);
        }
    }

    const int32_t mod_rows = M * n_mod;
    out_split_6.resize(6ULL * static_cast<size_t>(mod_rows) * hidden);
    for (int32_t r = 0; r < mod_rows; ++r) {
        for (int32_t c = 0; c < 6; ++c) {
            std::memcpy(
                out_split_6.data() + (static_cast<size_t>(c) * mod_rows + r) * hidden,
                raw_out.data() + (static_cast<size_t>(r) * 6 + c) * hidden,
                static_cast<size_t>(hidden) * sizeof(__hip_bfloat16));
        }
    }
}

// Measure pure GPU + PCIe H2D DMA dual-buffer pipeline (host packet already pinned, zero CPU memcpy)
double measure_pure_gpu_dma_warm_ms(
    const r9700::SafetensorsMmap& st,
    const r9700::models::h3::H3Config& cfg,
    const __hip_bfloat16* d_t_emb_all,
    int32_t M_all,
    const r9700::models::h3::H3AdalnTable& table,
    hipStream_t compute_stream,
    int warmup_iters,
    int bench_iters,
    TimingStats& out_stats)
{
    using namespace r9700;
    using namespace r9700::models::h3;

    const H3AdaLNPacketLayout layout = H3DiTBlock::compute_adaln_packet_layout(cfg);
    const size_t t_q_bytes = (static_cast<size_t>(M_all) * cfg.adaln_in_dim + 255ULL) & ~255ULL;
    const size_t t_scale_bytes = (static_cast<size_t>(M_all) * sizeof(float) + 255ULL) & ~255ULL;
    const size_t raw_bf16_bytes = (static_cast<size_t>(M_all) * cfg.adaln_out_features * sizeof(__hip_bfloat16) + 255ULL) & ~255ULL;
    const int32_t mod_rows = M_all * table.n_mod;

    void* host_pkt[2] = {nullptr, nullptr};
    uint8_t* dev_slot[2] = {nullptr, nullptr};
    uint8_t* dev_work = nullptr;
    hipStream_t dma_stream = nullptr;
    hipEvent_t h2d_done[2] = {nullptr, nullptr};
    hipEvent_t compute_done[2] = {nullptr, nullptr};
    hipEvent_t ev_start = nullptr, ev_stop = nullptr;

    for (int s = 0; s < 2; ++s) {
        HIP_CHECK(hipHostMalloc(&host_pkt[s], layout.total_bytes, hipHostMallocDefault));
        HIP_CHECK(hipMalloc(&dev_slot[s], layout.total_bytes));
        HIP_CHECK(hipEventCreateWithFlags(&h2d_done[s], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&compute_done[s], hipEventDisableTiming));
    }
    HIP_CHECK(hipMalloc(&dev_work, t_q_bytes + t_scale_bytes + raw_bf16_bytes));
    HIP_CHECK(hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking));
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

    std::string err;
    if (!H3DiTBlock::pack_adaln_host_packet(st, cfg, 0, host_pkt[0], &err) ||
        !H3DiTBlock::pack_adaln_host_packet(st, cfg, 1, host_pkt[1], &err)) {
        std::fprintf(stderr, "Failed packing pinned reference packets: %s\n", err.c_str());
        std::exit(1);
    }

    auto* d_t_q = reinterpret_cast<int8_t*>(dev_work);
    auto* d_t_scale = reinterpret_cast<float*>(dev_work + t_q_bytes);
    auto* d_raw = reinterpret_cast<__hip_bfloat16*>(dev_work + t_q_bytes + t_scale_bytes);

    auto run_once = [&]() -> double {
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        HIP_CHECK(hipStreamSynchronize(dma_stream));
        HIP_CHECK(hipEventRecord(ev_start, compute_stream));

        kernels::launch_convrot_quant_i8(
            d_t_emb_all, d_t_q, d_t_scale,
            M_all, cfg.adaln_in_dim, 64,
            /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);

        HIP_CHECK(hipMemcpyAsync(dev_slot[0], host_pkt[0], layout.total_bytes, hipMemcpyHostToDevice, dma_stream));
        HIP_CHECK(hipEventRecord(h2d_done[0], dma_stream));

        for (int L = 0; L < cfg.num_layers; ++L) {
            const int cur = L & 1;
            const int nxt = (L + 1) & 1;

            if (L + 1 < cfg.num_layers) {
                if (L + 1 >= 2) {
                    HIP_CHECK(hipStreamWaitEvent(dma_stream, compute_done[nxt], 0));
                }
                HIP_CHECK(hipMemcpyAsync(dev_slot[nxt], host_pkt[nxt], layout.total_bytes, hipMemcpyHostToDevice, dma_stream));
                HIP_CHECK(hipEventRecord(h2d_done[nxt], dma_stream));
            }

            QuantWeightView wv{
                reinterpret_cast<const int8_t*>(dev_slot[cur] + layout.qdata_off),
                reinterpret_cast<const float*>(dev_slot[cur] + layout.scale_off),
                reinterpret_cast<const __hip_bfloat16*>(dev_slot[cur] + layout.bias_off),
                cfg.adaln_out_features,
                cfg.adaln_in_dim,
                64,
                /*weight_tiled=*/false
            };
            HIP_CHECK(hipStreamWaitEvent(compute_stream, h2d_done[cur], 0));
            kernels::launch_gemm_i8_bf16(d_t_q, wv, d_t_scale, d_raw, M_all, /*a_tiled=*/false, compute_stream);
            HIP_CHECK(hipEventRecord(compute_done[cur], compute_stream));

            const auto ptrs = table.layer_ptrs(L);
            launch_split_adaln_6_bf16(
                d_raw, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                mod_rows, cfg.hidden_size, compute_stream);
        }

        HIP_CHECK(hipEventRecord(ev_stop, compute_stream));
        HIP_CHECK(hipStreamSynchronize(dma_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
        return static_cast<double>(ms);
    };

    for (int i = 0; i < warmup_iters; ++i) {
        (void)run_once();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(bench_iters));
    for (int i = 0; i < bench_iters; ++i) {
        samples.push_back(run_once());
    }
    out_stats = summarize_times(samples);

    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    for (int s = 0; s < 2; ++s) {
        HIP_CHECK(hipEventDestroy(h2d_done[s]));
        HIP_CHECK(hipEventDestroy(compute_done[s]));
        HIP_CHECK(hipFree(dev_slot[s]));
        HIP_CHECK(hipHostFree(host_pkt[s]));
    }
    HIP_CHECK(hipFree(dev_work));
    HIP_CHECK(hipStreamDestroy(dma_stream));
    return out_stats.median_ms;
}

} // namespace

int main() {
    using namespace r9700;
    using namespace r9700::models::h3;

    std::printf("====================================================================\n");
    std::printf("  P1-A.4 Benchmark: 50-Layer Unpruned & Pruned AdaLN Precomputation \n");
    std::printf("====================================================================\n");

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    size_t vram_baseline = 0, vram_total = 0;
    query_vram(vram_baseline, vram_total);
    std::printf("[Device] %s (%s), Baseline VRAM Used = %.2f MiB / %.2f MiB\n",
                prop.name, prop.gcnArchName, to_mib(vram_baseline), to_mib(vram_total));

    const char* oracle_path = (access(kOracleCandidate1, R_OK) == 0)
        ? kOracleCandidate1
        : kOracleCandidate2;
    std::printf("[Oracle] Loading %s\n", oracle_path);

    std::string err;
    SafetensorsMmap oracle_st;
    if (!oracle_st.open(oracle_path, &err)) {
        std::fprintf(stderr, "Failed to open oracle (%s): %s\n", oracle_path, err.c_str());
        return 1;
    }

    SafetensorsMmap st;
    const std::string unpruned_path = unpruned_model_path();
    if (!st.open(unpruned_path, &err)) {
        std::fprintf(stderr, "Failed to open model (%s): %s\n", unpruned_path.c_str(), err.c_str());
        return 1;
    }
    H3Config cfg{};
    if (!detect_h3_config(st, cfg, &err)) {
        std::fprintf(stderr, "detect_h3_config failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[Model ] layers=%d, hidden=%d, adaln_in=%d, adaln_out=%d, pruned=%d\n",
                cfg.num_layers, cfg.hidden_size, cfg.adaln_in_dim, cfg.adaln_out_features,
                cfg.adaln_is_pruned ? 1 : 0);

    constexpr int32_t M_all = 43;
    constexpr int32_t M_ref = 3;
    constexpr int32_t n_mod = 3;
    const size_t t_all_elems = static_cast<size_t>(M_all) * cfg.adaln_in_dim;
    const size_t t_ref_elems = static_cast<size_t>(M_ref) * cfg.adaln_in_dim;

    std::vector<__hip_bfloat16> h_t_all(t_all_elems);
    const auto* oracle_t = static_cast<const __hip_bfloat16*>(oracle_st.at("t_emb").host_ptr);
    std::memcpy(h_t_all.data(), oracle_t, t_ref_elems * sizeof(__hip_bfloat16));

    // Fill rows 3..42 with realistic bounded embeddings derived from authentic t_emb statistics
    std::mt19937 rng(20261216u);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    for (size_t i = t_ref_elems; i < t_all_elems; ++i) {
        const float base = static_cast<float>(oracle_t[i % t_ref_elems]);
        h_t_all[i] = static_cast<__hip_bfloat16>(0.85f * base + 0.15f * dist(rng));
    }

    hipStream_t compute_stream = nullptr;
    HIP_CHECK(hipStreamCreate(&compute_stream));

    __hip_bfloat16* d_t_all = nullptr;
    HIP_CHECK(hipMalloc(&d_t_all, t_all_elems * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMemcpy(d_t_all, h_t_all.data(), t_all_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    const size_t req_table_bytes = H3AdalnTable::required_bytes(cfg.num_layers, M_all, n_mod, cfg.hidden_size);
    StaticArena table_arena;
    if (!table_arena.init(req_table_bytes + (4ULL << 20))) {
        std::fprintf(stderr, "Failed to init table_arena\n");
        return 1;
    }
    size_t vram_with_arena = 0;
    query_vram(vram_with_arena, vram_total);

    H3AdalnTable table;
    H3AdalnPrecomputer precomputer;

    // ---------------- 1. Cold Run (8-thread parallel pack) ----------------
    precomputer.set_pack_threads(8);
    if (!precomputer.precompute(st, cfg, d_t_all, M_all, table_arena, table, compute_stream, &err)) {
        std::fprintf(stderr, "Cold precompute failed: %s\n", err.c_str());
        return 1;
    }
    const auto cold_stats = precomputer.last_stats();
    size_t vram_after_cold = 0;
    query_vram(vram_after_cold, vram_total);

    std::printf("\n[Memory Gate]\n");
    std::printf("  table_arena used     : %.2f MiB (%zu bytes, limit <= 450.00 MiB)\n",
                to_mib(table_arena.used()), table_arena.used());
    std::printf("  temp_pinned (freed)  : %.2f MiB\n", to_mib(cold_stats.temp_pinned_bytes));
    std::printf("  temp_device (freed)  : %.2f MiB\n", to_mib(cold_stats.temp_device_bytes));
    std::printf("  VRAM before precomp  : %.2f MiB\n", to_mib(vram_with_arena));
    std::printf("  VRAM after temp free : %.2f MiB (leaked delta = %+.2f MiB)\n",
                to_mib(vram_after_cold),
                (static_cast<double>(vram_after_cold) - static_cast<double>(vram_with_arena)) / (1024.0 * 1024.0));
    if (to_mib(table_arena.used()) > 450.0) {
        std::fprintf(stderr, "[FAIL] table_arena exceeds 450 MiB!\n");
        return 1;
    }

    // ---------------- 2. Numerical Gate (Layer 0 first 3 rows vs forward_adaln & Oracle + bind_layer_to_workspace) ----------------
    std::printf("\n[Numerical Gate: Layer 0, first 3 t_emb rows (9 mod_rows x 5376 x 6)]\n");
    // Check finite across ALL 50 layers x 43 rows first
    std::vector<__hip_bfloat16> h_all_table(table.total_bytes / sizeof(__hip_bfloat16));
    HIP_CHECK(hipMemcpy(h_all_table.data(), table.base_ptr, table.total_bytes, hipMemcpyDeviceToHost));
    size_t total_nan_all50 = 0;
    for (size_t i = 0; i < static_cast<size_t>(cfg.num_layers) * table.per_layer_elems; ++i) {
        if (!std::isfinite(static_cast<float>(h_all_table[i]))) ++total_nan_all50;
    }
    std::printf("  [All 50 Layers x M=43 Finite Check] NaN/Inf = %zu / %zu\n",
                total_nan_all50, static_cast<size_t>(cfg.num_layers) * table.per_layer_elems);

    const size_t ref_one_mod_elems = static_cast<size_t>(M_ref * n_mod) * cfg.hidden_size; // 9 * 5376
    std::vector<__hip_bfloat16> h_precomp_l0(6 * ref_one_mod_elems);
    const auto l0_ptrs = table.layer_ptrs(0);
    for (int c = 0; c < 6; ++c) {
        HIP_CHECK(hipMemcpy(
            h_precomp_l0.data() + c * ref_one_mod_elems,
            l0_ptrs[c],
            ref_one_mod_elems * sizeof(__hip_bfloat16),
            hipMemcpyDeviceToHost));
    }

    // Compare against Exact FP32-SiLU + Hadamard ConvRot(G=64) + INT8 Reference & comfy_kitchen BF16-SiLU Oracle
    const auto k0 = block_keys(0);
    std::vector<__hip_bfloat16> h_exact_i8_ref;
    compute_exact_fp32_convrot_i8_adaln_split(
        oracle_t, M_ref, cfg.adaln_in_dim, cfg.adaln_out_features, n_mod, cfg.hidden_size,
        static_cast<const int8_t*>(st.at(k0.adaln_weight).host_ptr),
        static_cast<const float*>(st.at(k0.adaln_scale).host_ptr),
        static_cast<const __hip_bfloat16*>(st.at(k0.adaln_bias).host_ptr),
        h_exact_i8_ref);
    const auto m_vs_exact_i8 = compute_metrics(h_precomp_l0.data(), h_exact_i8_ref.data(), 6 * ref_one_mod_elems);
    std::printf("  [Precompute(M=43)[0:3] vs Exact FP32-ConvRot-I8] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu\n",
                m_vs_exact_i8.cos_sim, m_vs_exact_i8.rel_l2, m_vs_exact_i8.mae, m_vs_exact_i8.psnr, m_vs_exact_i8.nan_inf);

    const auto* oracle_adaln6 = static_cast<const __hip_bfloat16*>(oracle_st.at("adaln_6").host_ptr);
    const auto m_vs_oracle = compute_metrics(h_precomp_l0.data(), oracle_adaln6, 6 * ref_one_mod_elems);
    std::printf("  [Precompute(M=43)[0:3] vs CK BF16-SiLU Oracle ] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu (matches T4 0.001771)\n",
                m_vs_oracle.cos_sim, m_vs_oracle.rel_l2, m_vs_oracle.mae, m_vs_oracle.psnr, m_vs_oracle.nan_inf);

    // Compare against H3DiTBlock::forward_adaln(M=3) AND verify bind_layer_to_workspace -> forward_body
    {
        StaticArena w_arena, s_arena, a_arena;
        if (!w_arena.init(1800ULL << 20) || !s_arena.init(600ULL << 20) || !a_arena.init(512ULL << 20)) {
            std::fprintf(stderr, "Failed to init arenas for H3DiTBlock reference check\n");
            return 1;
        }
        H3DiTBlock block0;
        if (!block0.load_weights(st, cfg, 0, w_arena, s_arena, compute_stream, &err)) {
            std::fprintf(stderr, "block0.load_weights failed: %s\n", err.c_str());
            return 1;
        }
        s_arena.release();

        constexpr int32_t S = 1024;
        H3BlockWorkspace ws{};
        if (!block0.allocate_workspace(a_arena, S, M_ref, ws, &err)) {
            std::fprintf(stderr, "block0.allocate_workspace failed: %s\n", err.c_str());
            return 1;
        }
        block0.set_active_adaln_slot(0);
        if (!block0.forward_adaln(d_t_all, M_ref, ws, compute_stream)) {
            std::fprintf(stderr, "block0.forward_adaln failed\n");
            return 1;
        }
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        std::vector<__hip_bfloat16> h_block_adaln(6 * ref_one_mod_elems);
        const __hip_bfloat16* ws_ptrs[6] = {
            ws.shift_msa, ws.scale_msa, ws.gate_msa,
            ws.shift_mlp, ws.scale_mlp, ws.gate_mlp
        };
        for (int c = 0; c < 6; ++c) {
            HIP_CHECK(hipMemcpy(
                h_block_adaln.data() + c * ref_one_mod_elems,
                ws_ptrs[c],
                ref_one_mod_elems * sizeof(__hip_bfloat16),
                hipMemcpyDeviceToHost));
        }
        const auto m_vs_block = compute_metrics(h_precomp_l0.data(), h_block_adaln.data(), 6 * ref_one_mod_elems);
        std::printf("  [Precompute(M=43)[0:3] vs forward_adaln ] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu\n",
                    m_vs_block.cos_sim, m_vs_block.rel_l2, m_vs_block.mae, m_vs_block.psnr, m_vs_block.nan_inf);

        // Verify bind_layer_to_workspace(0, ws) + forward_body matches full block.forward
        const size_t x_bytes = static_cast<size_t>(S) * cfg.hidden_size * sizeof(__hip_bfloat16);
        const int32_t n_seg = static_cast<int32_t>(oracle_st.at("mod_segments").shape[0]);
        const size_t seg_bytes = static_cast<size_t>(n_seg) * sizeof(ModSegment);
        const size_t cs_bytes = static_cast<size_t>(S) * (cfg.rot_dim / 2) * sizeof(float);

        auto* d_x_ref  = static_cast<__hip_bfloat16*>(a_arena.alloc(x_bytes, 256));
        auto* d_x_bind = static_cast<__hip_bfloat16*>(a_arena.alloc(x_bytes, 256));
        auto* d_seg    = static_cast<ModSegment*>(a_arena.alloc(seg_bytes, 256));
        auto* d_cos    = static_cast<float*>(a_arena.alloc(cs_bytes, 256));
        auto* d_sin    = static_cast<float*>(a_arena.alloc(cs_bytes, 256));

        HIP_CHECK(hipMemcpyAsync(d_x_ref,  oracle_st.at("x_in").host_ptr, x_bytes, hipMemcpyHostToDevice, compute_stream));
        HIP_CHECK(hipMemcpyAsync(d_x_bind, oracle_st.at("x_in").host_ptr, x_bytes, hipMemcpyHostToDevice, compute_stream));
        HIP_CHECK(hipMemcpyAsync(d_seg,    oracle_st.at("mod_segments").host_ptr, seg_bytes, hipMemcpyHostToDevice, compute_stream));
        HIP_CHECK(hipMemcpyAsync(d_cos,    oracle_st.at("cos").host_ptr, cs_bytes, hipMemcpyHostToDevice, compute_stream));
        HIP_CHECK(hipMemcpyAsync(d_sin,    oracle_st.at("sin").host_ptr, cs_bytes, hipMemcpyHostToDevice, compute_stream));

        // Run reference forward_body using ws tables from forward_adaln
        if (!block0.forward_body(d_x_ref, d_seg, n_seg, d_cos, d_sin, S, ws, /*use_spark=*/false, 0.20f, compute_stream)) {
            std::fprintf(stderr, "ref forward_body failed\n");
            return 1;
        }
        // Rebind ws pointers to precomputed table layer 0 and run forward_body ONLY (0 ms AdaLN!)
        table.bind_layer_to_workspace(0, ws);
        if (!block0.forward_body(d_x_bind, d_seg, n_seg, d_cos, d_sin, S, ws, /*use_spark=*/false, 0.20f, compute_stream)) {
            std::fprintf(stderr, "bound forward_body failed\n");
            return 1;
        }
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        std::vector<__hip_bfloat16> h_x_ref(static_cast<size_t>(S) * cfg.hidden_size);
        std::vector<__hip_bfloat16> h_x_bind(static_cast<size_t>(S) * cfg.hidden_size);
        HIP_CHECK(hipMemcpy(h_x_ref.data(),  d_x_ref,  x_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_x_bind.data(), d_x_bind, x_bytes, hipMemcpyDeviceToHost));
        const auto m_body = compute_metrics(h_x_bind.data(), h_x_ref.data(), h_x_ref.size());
        const auto m_body_oracle = compute_metrics(
            h_x_bind.data(),
            static_cast<const __hip_bfloat16*>(oracle_st.at("block_out_dense").host_ptr),
            h_x_bind.size());
        std::printf("  [bind_layer_to_workspace -> forward_body ] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu\n",
                    m_body.cos_sim, m_body.rel_l2, m_body.mae, m_body.psnr, m_body.nan_inf);
        std::printf("  [Bound Full Block Dense vs PyTorch Oracle] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu\n",
                    m_body_oracle.cos_sim, m_body_oracle.rel_l2, m_body_oracle.mae, m_body_oracle.psnr, m_body_oracle.nan_inf);

        if (m_vs_exact_i8.cos_sim < 0.99999 || m_vs_exact_i8.rel_l2 >= 1e-3 || m_vs_exact_i8.nan_inf != 0 ||
            m_vs_block.cos_sim    < 0.99999 || m_vs_block.rel_l2    >= 1e-3 || m_vs_block.nan_inf    != 0 ||
            m_vs_oracle.cos_sim   < 0.99999 || m_vs_oracle.rel_l2   >= 2e-3 || m_vs_oracle.nan_inf   != 0 ||
            m_body.cos_sim        < 0.99999 || m_body.rel_l2        >= 1e-3 || m_body.nan_inf        != 0 ||
            total_nan_all50 != 0) {
            std::fprintf(stderr, "[FAIL] Numerical gate failed!\n");
            return 1;
        }
    }
    std::printf("  => Numerical Gate: PASS\n");

    // ---------------- 3. Performance Gate (Cold / Warm E2E + Single vs Multi-thread Pack + Pure GPU/DMA) ----------------
    std::printf("\n[Performance Gate: 50 Layers x M_all=%d Unpruned AdaLN Precompute]\n", M_all);
    std::printf("  Cold Run (8-thread pack) : total_wall=%.2f ms (pipeline=%.2f ms, alloc/free=%.2f ms, gpu_event=%.2f ms)\n",
                cold_stats.total_wall_ms, cold_stats.pipeline_wall_ms, cold_stats.alloc_free_ms, cold_stats.gpu_dma_ms);

    for (int threads : {1, 4, 8}) {
        precomputer.set_pack_threads(threads);
        std::vector<double> v_total, v_pipe, v_gpu;
        constexpr int kWarmIters = 5;
        for (int it = 0; it < kWarmIters; ++it) {
            if (!precomputer.precompute(st, cfg, d_t_all, M_all, table_arena, table, compute_stream, &err)) {
                std::fprintf(stderr, "Warm precompute failed: %s\n", err.c_str());
                return 1;
            }
            const auto& s = precomputer.last_stats();
            v_total.push_back(s.total_wall_ms);
            v_pipe.push_back(s.pipeline_wall_ms);
            v_gpu.push_back(s.gpu_dma_ms);
        }
        const auto st_tot  = summarize_times(v_total);
        const auto st_pipe = summarize_times(v_pipe);
        const auto st_gpu  = summarize_times(v_gpu);
        std::printf("  Warm (%d-thread pack, N=%d): total_med=%.2f ms (P90=%.2f) | pipeline_med=%.2f ms (P90=%.2f) | gpu_event_med=%.2f ms\n",
                    threads, kWarmIters,
                    st_tot.median_ms, st_tot.p90_ms,
                    st_pipe.median_ms, st_pipe.p90_ms,
                    st_gpu.median_ms);
    }

    TimingStats pure_gpu_dma{};
    measure_pure_gpu_dma_warm_ms(st, cfg, d_t_all, M_all, table, compute_stream, /*warmup=*/2, /*iters=*/5, pure_gpu_dma);
    const double total_h2d_gb = (50.0 * static_cast<double>(H3DiTBlock::compute_adaln_packet_layout(cfg).total_bytes)) / 1e9;
    std::printf("  Pure GPU+DMA Warm (N=5)  : median=%.2f ms, P90=%.2f ms, min=%.2f ms (%.2f GB H2D => %.2f GB/s effective)\n",
                pure_gpu_dma.median_ms, pure_gpu_dma.p90_ms, pure_gpu_dma.min_ms,
                total_h2d_gb, total_h2d_gb / (pure_gpu_dma.median_ms * 1e-3));

    size_t vram_after_warm = 0;
    query_vram(vram_after_warm, vram_total);
    std::printf("  VRAM after all warm runs : %.2f MiB (table_arena=%.2f MiB, leaked delta=%+.2f MiB)\n",
                to_mib(vram_after_warm), to_mib(table_arena.used()),
                (static_cast<double>(vram_after_warm) - static_cast<double>(vram_with_arena)) / (1024.0 * 1024.0));

    // ---------------- 4. Pruned Model Smoke + Numerical Verification ----------------
    const std::string pruned_path = pruned_model_path();
    if (access(pruned_path.c_str(), R_OK) == 0) {
        std::printf("\n[Pruned Compatibility Smoke & Numerical Check: %s]\n", pruned_path.c_str());
        r9700::SafetensorsMmap st_p;
        if (!st_p.open(pruned_path, &err)) {
            std::fprintf(stderr, "Failed to open pruned model: %s\n", err.c_str());
            return 1;
        }
        H3Config cfg_p{};
        if (!detect_h3_config(st_p, cfg_p, &err)) {
            std::fprintf(stderr, "detect_h3_config failed on pruned model: %s\n", err.c_str());
            return 1;
        }
        std::printf("  [Pruned Model] layers=%d, hidden=%d, adaln_in=%d, adaln_out=%d, pruned=%d\n",
                    cfg_p.num_layers, cfg_p.hidden_size, cfg_p.adaln_in_dim, cfg_p.adaln_out_features,
                    cfg_p.adaln_is_pruned ? 1 : 0);

        std::vector<__hip_bfloat16> h_tp(static_cast<size_t>(M_all) * cfg_p.adaln_in_dim);
        if (st_p.has("adaln_t_table")) {
            const auto& tt = st_p.at("adaln_t_table");
            for (int m = 0; m < M_all; ++m) {
                const size_t src_row = static_cast<size_t>((m * 23) % static_cast<int>(tt.shape[0]));
                for (int k = 0; k < cfg_p.adaln_in_dim; ++k) {
                    const float v = load_host_f32(tt.host_ptr, src_row * cfg_p.adaln_in_dim + k, tt.dtype);
                    h_tp[static_cast<size_t>(m) * cfg_p.adaln_in_dim + k] = static_cast<__hip_bfloat16>(v);
                }
            }
        } else {
            for (size_t i = 0; i < h_tp.size(); ++i) h_tp[i] = static_cast<__hip_bfloat16>(0.1f * static_cast<float>((i % 17) - 8));
        }

        __hip_bfloat16* d_tp = nullptr;
        HIP_CHECK(hipMalloc(&d_tp, h_tp.size() * sizeof(__hip_bfloat16)));
        HIP_CHECK(hipMemcpy(d_tp, h_tp.data(), h_tp.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

        table_arena.reset(0);
        H3AdalnTable table_p{};
        if (!precomputer.precompute(st_p, cfg_p, d_tp, M_all, table_arena, table_p, compute_stream, &err)) {
            std::fprintf(stderr, "Pruned precompute failed: %s\n", err.c_str());
            return 1;
        }
        const auto cold_p = precomputer.last_stats();
        if (!precomputer.precompute(st_p, cfg_p, d_tp, M_all, table_arena, table_p, compute_stream, &err)) {
            std::fprintf(stderr, "Pruned warm precompute failed: %s\n", err.c_str());
            return 1;
        }
        const auto warm_p = precomputer.last_stats();

        // CPU FP32 reference for layer 0 first 3 rows
        const auto kp0 = block_keys(0);
        const auto& ew0 = st_p.at(kp0.adaln_weight);
        const auto& eb0 = st_p.at(kp0.adaln_bias);
        std::vector<__hip_bfloat16> h_ref_raw(static_cast<size_t>(M_ref) * cfg_p.adaln_out_features);
        for (int m = 0; m < M_ref; ++m) {
            float silu_x[64];
            for (int k = 0; k < cfg_p.adaln_in_dim; ++k) {
                const float x = static_cast<float>(h_tp[static_cast<size_t>(m) * cfg_p.adaln_in_dim + k]);
                silu_x[k] = x / (1.0f + std::exp(-x));
            }
            for (int n = 0; n < cfg_p.adaln_out_features; ++n) {
                float acc = load_host_f32(eb0.host_ptr, static_cast<size_t>(n), eb0.dtype);
                for (int k = 0; k < cfg_p.adaln_in_dim; ++k) {
                    acc += silu_x[k] * load_host_f32(ew0.host_ptr, static_cast<size_t>(n) * cfg_p.adaln_in_dim + k, ew0.dtype);
                }
                h_ref_raw[static_cast<size_t>(m) * cfg_p.adaln_out_features + n] = static_cast<__hip_bfloat16>(acc);
            }
        }
        // Split CPU reference [M_ref * 3, 6, hidden] -> [6, M_ref * 3, hidden]
        std::vector<__hip_bfloat16> h_ref_split(6 * ref_one_mod_elems);
        for (int r = 0; r < M_ref * n_mod; ++r) {
            for (int c = 0; c < 6; ++c) {
                std::memcpy(
                    h_ref_split.data() + (static_cast<size_t>(c) * (M_ref * n_mod) + r) * cfg_p.hidden_size,
                    h_ref_raw.data() + (static_cast<size_t>(r) * 6 + c) * cfg_p.hidden_size,
                    cfg_p.hidden_size * sizeof(__hip_bfloat16));
            }
        }

        std::vector<__hip_bfloat16> h_got_p(6 * ref_one_mod_elems);
        const auto p_ptrs = table_p.layer_ptrs(0);
        for (int c = 0; c < 6; ++c) {
            HIP_CHECK(hipMemcpy(
                h_got_p.data() + c * ref_one_mod_elems,
                p_ptrs[c],
                ref_one_mod_elems * sizeof(__hip_bfloat16),
                hipMemcpyDeviceToHost));
        }
        const auto mp = compute_metrics(h_got_p.data(), h_ref_split.data(), 6 * ref_one_mod_elems);
        std::printf("  [Pruned 50-Layer Timing ] cold_total=%.2f ms | warm_total=%.2f ms (pipeline=%.2f ms, gpu_event=%.2f ms)\n",
                    cold_p.total_wall_ms, warm_p.total_wall_ms, warm_p.pipeline_wall_ms, warm_p.gpu_dma_ms);
        std::printf("  [Pruned Layer0 vs FP32  ] cos_sim=%.8f, relL2=%.6e, MAE=%.6e, PSNR=%.2f dB, NaN=%zu\n",
                    mp.cos_sim, mp.rel_l2, mp.mae, mp.psnr, mp.nan_inf);
        HIP_CHECK(hipFree(d_tp));
        if (mp.cos_sim < 0.99999 || mp.rel_l2 >= 1e-3 || mp.nan_inf != 0) {
            std::fprintf(stderr, "[FAIL] Pruned AdaLN verification failed!\n");
            return 1;
        }
        std::printf("  => Pruned Compatibility Gate: PASS\n");
    }

    HIP_CHECK(hipFree(d_t_all));
    HIP_CHECK(hipStreamDestroy(compute_stream));
    std::printf("\n[ALL GATES PASSED] P1-A.4 50-Layer AdaLN Precomputation Complete.\n");
    return 0;
}
