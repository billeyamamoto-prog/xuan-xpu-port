#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/arena.hpp"
#include "kernels/attn_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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
        double p = static_cast<double>(pred[i]);
        double r = static_cast<double>(ref[i]);
        if (!std::isfinite(p)) {
            ++nan_inf;
            continue;
        }
        double d = p - r;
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
    double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr    = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

// Fast deterministic pseudo-random BF16 fill kernel for large benchmark buffers
__global__ void fill_pseudo_qkv_kernel(__hip_bfloat16* buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t x = static_cast<uint32_t>(idx * 747796405u + 2891336453u);
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        float v = (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        buf[idx] = static_cast<__hip_bfloat16>(v);
    }
}

// Position-sensitive CPU FP32 reference for Dense Attention
void cpu_dense_attn_ref(
    const std::vector<__hip_bfloat16>& q,
    const std::vector<__hip_bfloat16>& k,
    const std::vector<__hip_bfloat16>& v,
    std::vector<__hip_bfloat16>& out,
    int32_t S, int32_t H, int32_t D, float scale) {
    out.resize(static_cast<size_t>(S) * H * D);
    std::vector<float> scores(S);
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t qi = 0; qi < S; ++qi) {
            float m = -1e30f;
            for (int32_t ki = 0; ki < S; ++ki) {
                float acc = 0.0f;
                const size_t q_off = (static_cast<size_t>(qi) * H + h) * D;
                const size_t k_off = (static_cast<size_t>(ki) * H + h) * D;
                for (int32_t d = 0; d < D; ++d) {
                    acc += static_cast<float>(q[q_off + d]) * static_cast<float>(k[k_off + d]);
                }
                scores[ki] = acc * scale;
                m = std::max(m, scores[ki]);
            }
            float l = 0.0f;
            for (int32_t ki = 0; ki < S; ++ki) {
                scores[ki] = std::exp(scores[ki] - m);
                l += scores[ki];
            }
            const size_t out_off = (static_cast<size_t>(qi) * H + h) * D;
            for (int32_t d = 0; d < D; ++d) {
                float o = 0.0f;
                for (int32_t ki = 0; ki < S; ++ki) {
                    const size_t v_off = (static_cast<size_t>(ki) * H + h) * D;
                    o += scores[ki] * static_cast<float>(v[v_off + d]);
                }
                out[out_off + d] = static_cast<__hip_bfloat16>(o / l);
            }
        }
    }
}

bool run_position_sensitive_test(hipStream_t stream) {
    std::printf("=== [1/3] Position-Sensitive Peaked Delta + Unaligned S Slot Test ===\n");
    // Test unaligned S=160 (2.5 blocks of 64) with H=4, D=128 and packed QKV row_stride = 3*H*D
    const int32_t S = 160;
    const int32_t H = 4;
    const int32_t D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(20261216);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    // Orthonormal-like random keys + peaked query aligned to unique target key k_star(q, h),
    // and position+channel ramped V[k, h, d] so ANY row/col/lane/half swap triggers huge error.
    std::vector<__hip_bfloat16> h_q(static_cast<size_t>(S) * H * D);
    std::vector<__hip_bfloat16> h_k(static_cast<size_t>(S) * H * D);
    std::vector<__hip_bfloat16> h_v(static_cast<size_t>(S) * H * D);
    std::vector<__hip_bfloat16> h_qkv_packed(static_cast<size_t>(S) * 3 * H * D);

    for (int32_t k = 0; k < S; ++k) {
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                // Distinct random signature per (k, h, d) plus constant channel bias to test K-mean centering
                float kv = dist(rng) * 2.0f + 0.35f * std::sin(0.17f * d + 0.3f * h);
                h_k[(static_cast<size_t>(k) * H + h) * D + d] = static_cast<__hip_bfloat16>(kv);

                // V uniquely encodes both token index k and channel index d
                float vv = (static_cast<float>(k + 1) / static_cast<float>(S)) * (1.0f + 0.01f * (d - 64))
                         + 0.25f * std::cos(0.11f * k + 0.07f * d + 0.5f * h);
                h_v[(static_cast<size_t>(k) * H + h) * D + d] = static_cast<__hip_bfloat16>(vv);
            }
        }
    }

    for (int32_t q = 0; q < S; ++q) {
        for (int32_t h = 0; h < H; ++h) {
            const int32_t k_star = (q * 11 + h * 29 + 7) % S;
            for (int32_t d = 0; d < D; ++d) {
                float k_centered_dir = static_cast<float>(h_k[(static_cast<size_t>(k_star) * H + h) * D + d])
                                     - 0.35f * std::sin(0.17f * d + 0.3f * h);
                float qv = k_centered_dir * 6.0f + dist(rng) * 0.2f;
                h_q[(static_cast<size_t>(q) * H + h) * D + d] = static_cast<__hip_bfloat16>(qv);
            }
        }
    }

    for (int32_t t = 0; t < S; ++t) {
        std::memcpy(&h_qkv_packed[static_cast<size_t>(t) * 3 * H * D + 0 * H * D],
                    &h_q[static_cast<size_t>(t) * H * D], H * D * sizeof(__hip_bfloat16));
        std::memcpy(&h_qkv_packed[static_cast<size_t>(t) * 3 * H * D + 1 * H * D],
                    &h_k[static_cast<size_t>(t) * H * D], H * D * sizeof(__hip_bfloat16));
        std::memcpy(&h_qkv_packed[static_cast<size_t>(t) * 3 * H * D + 2 * H * D],
                    &h_v[static_cast<size_t>(t) * H * D], H * D * sizeof(__hip_bfloat16));
    }

    std::vector<__hip_bfloat16> h_ref;
    cpu_dense_attn_ref(h_q, h_k, h_v, h_ref, S, H, D, scale);

    __hip_bfloat16* d_qkv = nullptr;
    __hip_bfloat16* d_out = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = r9700::kernels::attn_workspace_bytes(S, H, D, true);
    HIP_CHECK(hipMalloc(&d_qkv, h_qkv_packed.size() * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_out, h_ref.size() * sizeof(__hip_bfloat16)));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
    HIP_CHECK(hipMemcpy(d_qkv, h_qkv_packed.data(), h_qkv_packed.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    r9700::kernels::AttnQKVDesc desc{
        d_qkv + 0 * H * D,
        d_qkv + 1 * H * D,
        d_qkv + 2 * H * D,
        3 * H * D
    };

    HIP_CHECK(hipMemsetAsync(d_out, 0, h_ref.size() * sizeof(__hip_bfloat16), stream));
    r9700::kernels::launch_attn_dense_wmma(desc, d_out, d_ws, S, H, D, scale, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> h_pred(h_ref.size());
    HIP_CHECK(hipMemcpy(h_pred.data(), d_out, h_pred.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    Metrics md = compute_metrics(h_pred.data(), h_ref.data(), h_ref.size());
    std::printf("  [PosTest Dense S=%d packed-QKV] cos_sim=%.6f, relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu\n",
                S, md.cos_sim, md.rel_l2, md.mae, md.psnr, md.nan_inf);

    // Also verify Spark with topk_ratio=1.0 reproduces Dense on unaligned S=160
    HIP_CHECK(hipMemsetAsync(d_out, 0, h_ref.size() * sizeof(__hip_bfloat16), stream));
    r9700::kernels::launch_attn_spark_wmma(desc, d_out, d_ws, S, H, D, scale, 1.0f, 0, 0, true, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(h_pred.data(), d_out, h_pred.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    Metrics ms = compute_metrics(h_pred.data(), h_ref.data(), h_ref.size());
    std::printf("  [PosTest Spark(topk=1.0) S=%d]  cos_sim=%.6f, relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu\n",
                S, ms.cos_sim, ms.rel_l2, ms.mae, ms.psnr, ms.nan_inf);

    HIP_CHECK(hipFree(d_qkv));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_ws));

    bool ok = (md.nan_inf == 0 && md.cos_sim > 0.999 && md.rel_l2 < 2e-2 &&
               ms.nan_inf == 0 && ms.cos_sim > 0.999 && ms.rel_l2 < 2e-2);
    std::printf("  -> Position-Sensitive Gate: %s\n\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_oracle_test(hipStream_t stream) {
    std::printf("=== [2/3] Real H3 blocks.0 Oracle Verification (S=1024, H=56, D=128) ===\n");
    r9700::SafetensorsMmap st;
    std::string err;
    if (!st.open("build/oracle_b0_s1024.safetensors", &err)) {
        std::fprintf(stderr, "Failed to open build/oracle_b0_s1024.safetensors: %s\n", err.c_str());
        return false;
    }

    const auto& e_q   = st.at("q_rope");
    const auto& e_k   = st.at("k_rope");
    const auto& e_v   = st.at("v_in");
    const auto& e_den = st.at("attn_dense_out");
    const auto& e_spk = st.at("attn_spark_out");

    const int32_t S = 1024;
    const int32_t H = 56;
    const int32_t D = 128;
    const size_t elems = static_cast<size_t>(S) * H * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    __hip_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = r9700::kernels::attn_workspace_bytes(S, H, D, true);

    HIP_CHECK(hipMalloc(&d_q, e_q.nbytes()));
    HIP_CHECK(hipMalloc(&d_k, e_k.nbytes()));
    HIP_CHECK(hipMalloc(&d_v, e_v.nbytes()));
    HIP_CHECK(hipMalloc(&d_out, e_den.nbytes()));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    HIP_CHECK(hipMemcpy(d_q, e_q.host_ptr, e_q.nbytes(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, e_k.host_ptr, e_k.nbytes(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, e_v.host_ptr, e_v.nbytes(), hipMemcpyHostToDevice));

    r9700::kernels::AttnQKVDesc desc{d_q, d_k, d_v, H * D};
    std::vector<__hip_bfloat16> h_out(elems);

    // Dense check
    HIP_CHECK(hipMemsetAsync(d_out, 0, e_den.nbytes(), stream));
    r9700::kernels::launch_attn_dense_wmma(desc, d_out, d_ws, S, H, D, scale, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, e_den.nbytes(), hipMemcpyDeviceToHost));
    Metrics md = compute_metrics(
        h_out.data(), static_cast<const __hip_bfloat16*>(e_den.host_ptr), elems);
    std::printf("  [Oracle Dense vs FP32 Softmax]  cos_sim=%.6f (gate >0.999), relL2=%.6f (gate <0.020), MAE=%.6f, PSNR=%.2f dB, NaN=%zu\n",
                md.cos_sim, md.rel_l2, md.mae, md.psnr, md.nan_inf);

    // Spark (20%) check
    HIP_CHECK(hipMemsetAsync(d_out, 0, e_spk.nbytes(), stream));
    r9700::kernels::launch_attn_spark_wmma(desc, d_out, d_ws, S, H, D, scale, 0.2f, 0, 0, true, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, e_spk.nbytes(), hipMemcpyDeviceToHost));
    Metrics ms = compute_metrics(
        h_out.data(), static_cast<const __hip_bfloat16*>(e_spk.host_ptr), elems);
    Metrics ms_vs_dense = compute_metrics(
        h_out.data(), static_cast<const __hip_bfloat16*>(e_den.host_ptr), elems);
    std::printf("  [Oracle Spark20%% vs sol_attn]   cos_sim=%.6f (gate >0.998), relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu\n",
                ms.cos_sim, ms.rel_l2, ms.mae, ms.psnr, ms.nan_inf);
    std::printf("  [Oracle Spark20%% vs FP32 Dense] cos_sim=%.6f, relL2=%.6f, PSNR=%.2f dB\n",
                ms_vs_dense.cos_sim, ms_vs_dense.rel_l2, ms_vs_dense.psnr);

    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_ws));

    bool ok_dense = (md.nan_inf == 0 && md.cos_sim > 0.999 && md.rel_l2 < 2e-2);
    bool ok_spark = (ms.nan_inf == 0 && ms.cos_sim > 0.998);
    std::printf("  -> Oracle Gate: Dense=%s, Spark=%s\n\n",
                ok_dense ? "PASS" : "FAIL", ok_spark ? "PASS" : "FAIL");
    return ok_dense && ok_spark;
}

struct TimingStats {
    float median_ms = 0.0f;
    float p90_ms    = 0.0f;
    float min_ms    = 0.0f;
};

template <typename Fn>
TimingStats benchmark_op(Fn&& fn, hipStream_t stream, int warmup = 3, int iters = 10) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<hipEvent_t> ev_start(iters), ev_stop(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventCreate(&ev_start[i]));
        HIP_CHECK(hipEventCreate(&ev_stop[i]));
    }
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev_start[i], stream));
        fn();
        HIP_CHECK(hipEventRecord(ev_stop[i], stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventElapsedTime(&times[i], ev_start[i], ev_stop[i]));
        HIP_CHECK(hipEventDestroy(ev_start[i]));
        HIP_CHECK(hipEventDestroy(ev_stop[i]));
    }
    std::sort(times.begin(), times.end());
    TimingStats st;
    st.min_ms = times.front();
    if (iters % 2 == 1) {
        st.median_ms = times[iters / 2];
    } else {
        st.median_ms = 0.5f * (times[iters / 2 - 1] + times[iters / 2]);
    }
    int p90_idx = std::min(iters - 1, static_cast<int>(std::ceil(0.90 * iters)) - 1);
    st.p90_ms = times[p90_idx];
    return st;
}

bool run_perf_benchmarks(hipStream_t stream) {
    std::printf("=== [3/3] R9700 Performance Benchmarks (H=56, D=128, Packed QKV Stride) ===\n");
    const int32_t H = 56;
    const int32_t D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    struct Workload {
        const char* name;
        int32_t S;
        float dense_limit_ms;
        float spark_limit_ms;
    };
    const Workload workloads[2] = {
        {"Workload A (544p)",  21504,   95.0f,  40.0f},
        {"Workload B (1088p)", 77824, 1050.0f, 320.0f},
    };

    // Allocate once from StaticArena for the largest workload (S=77824)
    const int32_t max_S = 77824;
    const size_t qkv_elems = static_cast<size_t>(max_S) * 3 * H * D;
    const size_t out_elems = static_cast<size_t>(max_S) * H * D;
    const size_t ws_bytes  = r9700::kernels::attn_workspace_bytes(max_S, H, D, true);
    const size_t arena_cap = (qkv_elems + out_elems) * sizeof(__hip_bfloat16) + ws_bytes + (64ull << 20);

    r9700::StaticArena arena;
    if (!arena.init(arena_cap)) {
        std::fprintf(stderr, "Failed to allocate StaticArena of %.2f MiB\n", arena_cap / (1024.0 * 1024.0));
        return false;
    }

    auto* d_qkv = static_cast<__hip_bfloat16*>(arena.alloc(qkv_elems * sizeof(__hip_bfloat16)));
    auto* d_out = static_cast<__hip_bfloat16*>(arena.alloc(out_elems * sizeof(__hip_bfloat16)));
    void* d_ws  = arena.alloc(ws_bytes);

    fill_pseudo_qkv_kernel<<<static_cast<uint32_t>((qkv_elems + 255) / 256), 256, 0, stream>>>(d_qkv, qkv_elems);
    HIP_CHECK(hipStreamSynchronize(stream));

    bool all_pass = true;
    for (const auto& wl : workloads) {
        const size_t ws_dense = r9700::kernels::attn_workspace_bytes(wl.S, H, D, false);
        const size_t ws_spark = r9700::kernels::attn_workspace_bytes(wl.S, H, D, true);
        r9700::kernels::AttnQKVDesc desc{
            d_qkv + 0 * H * D,
            d_qkv + 1 * H * D,
            d_qkv + 2 * H * D,
            3 * H * D
        };

        TimingStats td = benchmark_op([&]() {
            r9700::kernels::launch_attn_dense_wmma(desc, d_out, d_ws, wl.S, H, D, scale, stream);
        }, stream, 3, 10);

        auto ws_d_ptrs = r9700::kernels::attn_detail::bind_attn_workspace(d_ws, wl.S, H, D, false);
        TimingStats td_pre = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_preprocess(desc, ws_d_ptrs, wl.S, H, D, false, stream);
        }, stream, 2, 5);
        TimingStats td_main = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_dense_wmma_main(ws_d_ptrs, d_out, wl.S, H, scale, stream);
        }, stream, 2, 5);

        TimingStats ts = benchmark_op([&]() {
            r9700::kernels::launch_attn_spark_wmma(desc, d_out, d_ws, wl.S, H, D, scale, 0.2f, 0, 0, true, stream);
        }, stream, 3, 10);

        auto ws_s_ptrs = r9700::kernels::attn_detail::bind_attn_workspace(d_ws, wl.S, H, D, true);
        TimingStats ts_pre = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_preprocess(desc, ws_s_ptrs, wl.S, H, D, true, stream);
        }, stream, 2, 5);
        TimingStats ts_prx = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_spark_proxy(ws_s_ptrs, wl.S, wl.S, H, scale, stream);
        }, stream, 2, 5);
        TimingStats ts_sel = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_spark_select(ws_s_ptrs, wl.S, wl.S, H, 0.2f, 0, 0, true, stream);
        }, stream, 2, 5);
        TimingStats ts_main = benchmark_op([&]() {
            r9700::kernels::attn_detail::launch_attn_spark_wmma_main(ws_s_ptrs, d_out, wl.S, wl.S, H, scale, true, stream);
        }, stream, 2, 5);

        const double dense_flops = 4.0 * static_cast<double>(H) * wl.S * wl.S * D;
        const double dense_tflops = (dense_flops / (td.median_ms * 1e-3)) * 1e-12;
        const bool pass_d = (td.median_ms <= wl.dense_limit_ms);
        const bool pass_s = (ts.median_ms <= wl.spark_limit_ms);
        all_pass = all_pass && pass_d && pass_s;

        std::printf("  [%s, S=%d] ws_dense=%.1f MiB, ws_spark=%.1f MiB\n",
                    wl.name, wl.S, ws_dense / (1024.0 * 1024.0), ws_spark / (1024.0 * 1024.0));
        std::printf("    Dense Attention : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms (eff %.2f TFLOPS) [gate <= %.1f ms] %s\n",
                    td.median_ms, td.p90_ms, td.min_ms, dense_tflops, wl.dense_limit_ms, pass_d ? "PASS" : "FAIL");
        std::printf("      -> breakdown  : preprocess=%.2f ms, wmma_main=%.2f ms\n",
                    td_pre.median_ms, td_main.median_ms);
        std::printf("    Spark(20%%) Attn : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms (%.2fx vs Dense) [gate <= %.1f ms] %s\n",
                    ts.median_ms, ts.p90_ms, ts.min_ms, td.median_ms / ts.median_ms, wl.spark_limit_ms, pass_s ? "PASS" : "FAIL");
        std::printf("      -> breakdown  : preprocess=%.2f ms, proxy=%.2f ms, select=%.2f ms, wmma_main=%.2f ms\n",
                    ts_pre.median_ms, ts_prx.median_ms, ts_sel.median_ms, ts_main.median_ms);
    }

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("  Peak Arena Used: %.2f MiB | Device VRAM Used: %.2f / %.2f MiB\n\n",
                arena.used() / (1024.0 * 1024.0),
                (total_b - free_b) / (1024.0 * 1024.0),
                total_b / (1024.0 * 1024.0));
    return all_pass;
}

} // namespace

int main() {
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    bool ok1 = run_position_sensitive_test(stream);
    bool ok2 = run_oracle_test(stream);
    bool ok3 = run_perf_benchmarks(stream);

    HIP_CHECK(hipStreamDestroy(stream));

    if (ok1 && ok2 && ok3) {
        std::printf("[OVERALL T3] ALL GATES PASSED.\n");
        return 0;
    }
    std::printf("[OVERALL T3] SOME GATES FAILED (pos=%d, oracle=%d, perf=%d).\n",
                ok1 ? 1 : 0, ok2 ? 1 : 0, ok3 ? 1 : 0);
    return 1;
}
