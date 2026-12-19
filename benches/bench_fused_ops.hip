#include "r9700/kernels.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/arena.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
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

// Pure FP32 Regular Hadamard butterfly test kernel (verifies butterfly math < 1e-5)
__device__ __forceinline__ int32_t pad_idx(int32_t idx) { return idx + (idx >> 5); }

__device__ __forceinline__ void h4(float& a0, float& a1, float& a2, float& a3) {
    float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
    float s = t0 + t1 + t2 + t3;
    a0 = s - 2.0f * t3;
    a1 = s - 2.0f * t2;
    a2 = s - 2.0f * t1;
    a3 = s - 2.0f * t0;
}

__global__ __launch_bounds__(256)
void test_hadamard_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int32_t M, int32_t K, int32_t G) {
    __shared__ float s_waves[8][264];
    int32_t row = blockIdx.x;
    if (row >= M) return;
    int32_t wave_id = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    float* sw = s_waves[wave_id];

    for (int32_t base = 0; base < K; base += 2048) {
        int32_t wcol = base + wave_id * 256;
        bool active = (wcol < K);
        int32_t col = wcol + lane * 8;
        float v[8] = {0};
        if (active && col < K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = x[static_cast<int64_t>(row) * K + col + i];
            h4(v[0], v[1], v[2], v[3]);
            h4(v[4], v[5], v[6], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sw[pad_idx(lane * 8 + i)] = v[i];
        }
        __syncthreads();
        if (active) {
            int32_t b1 = ((lane >> 1) << 4) + ((lane & 1) << 1);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int32_t p0 = pad_idx(b1 + c), p1 = pad_idx(b1 + c + 4), p2 = pad_idx(b1 + c + 8), p3 = pad_idx(b1 + c + 12);
                float t0 = sw[p0], t1 = sw[p1], t2 = sw[p2], t3 = sw[p3];
                h4(t0, t1, t2, t3);
                sw[p0] = t0; sw[p1] = t1; sw[p2] = t2; sw[p3] = t3;
            }
        }
        __syncthreads();
        int32_t b2 = ((lane >> 3) << 6) + ((lane & 7) << 1);
        if (G == 64) {
            if (active) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int32_t p0 = pad_idx(b2 + c), p1 = pad_idx(b2 + c + 16), p2 = pad_idx(b2 + c + 32), p3 = pad_idx(b2 + c + 48);
                    float t0 = sw[p0], t1 = sw[p1], t2 = sw[p2], t3 = sw[p3];
                    h4(t0, t1, t2, t3);
                    sw[p0] = t0 * 0.125f; sw[p1] = t1 * 0.125f; sw[p2] = t2 * 0.125f; sw[p3] = t3 * 0.125f;
                }
            }
            __syncthreads();
        } else {
            if (active) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int32_t p0 = pad_idx(b2 + c), p1 = pad_idx(b2 + c + 16), p2 = pad_idx(b2 + c + 32), p3 = pad_idx(b2 + c + 48);
                    float t0 = sw[p0], t1 = sw[p1], t2 = sw[p2], t3 = sw[p3];
                    h4(t0, t1, t2, t3);
                    sw[p0] = t0; sw[p1] = t1; sw[p2] = t2; sw[p3] = t3;
                }
            }
            __syncthreads();
            if (active) {
                int32_t b3 = lane << 1;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int32_t p0 = pad_idx(b3 + c), p1 = pad_idx(b3 + c + 64), p2 = pad_idx(b3 + c + 128), p3 = pad_idx(b3 + c + 192);
                    float t0 = sw[p0], t1 = sw[p1], t2 = sw[p2], t3 = sw[p3];
                    h4(t0, t1, t2, t3);
                    sw[p0] = t0 * 0.0625f; sw[p1] = t1 * 0.0625f; sw[p2] = t2 * 0.0625f; sw[p3] = t3 * 0.0625f;
                }
            }
            __syncthreads();
        }
        if (active && col < K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                y[static_cast<int64_t>(row) * K + col + i] = sw[pad_idx(lane * 8 + i)];
            }
        }
        __syncthreads();
    }
}

struct Metrics {
    double rel_l2 = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    double psnr = 0.0;
};

Metrics compute_f32_metrics(const float* pred, const float* ref, size_t n) {
    double diff_sq = 0.0, ref_sq = 0.0, sum_abs = 0.0, max_abs = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = pred[i];
        double r = ref[i];
        double d = std::abs(p - r);
        diff_sq += d * d;
        ref_sq += r * r;
        sum_abs += d;
        if (d > max_abs) max_abs = d;
        if (std::abs(r) > ref_max) ref_max = std::abs(r);
    }
    Metrics m;
    m.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae = sum_abs / static_cast<double>(n);
    m.max_abs = max_abs;
    double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

Metrics compute_bf16_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    std::vector<float> pf(n), rf(n);
    for (size_t i = 0; i < n; ++i) {
        pf[i] = __bfloat162float(pred[i]);
        rf[i] = __bfloat162float(ref[i]);
    }
    return compute_f32_metrics(pf.data(), rf.data(), n);
}

struct QuantMetrics {
    double exact_pct = 0.0;
    double within1_pct = 0.0;
    double scale_rel_l2 = 0.0;
    double deq_rel_l2 = 0.0;
};

QuantMetrics compute_quant_metrics(
    const int8_t* q_pred, const float* s_pred,
    const int8_t* q_ref, const float* s_ref,
    int32_t rows, int32_t cols)
{
    size_t total = static_cast<size_t>(rows) * cols;
    size_t exact = 0, within1 = 0;
    double diff_sq = 0.0, ref_sq = 0.0;
    for (int32_t r = 0; r < rows; ++r) {
        double sp = s_pred[r], sr = s_ref[r];
        for (int32_t c = 0; c < cols; ++c) {
            size_t idx = static_cast<size_t>(r) * cols + c;
            int dp = q_pred[idx], dr = q_ref[idx];
            int ad = std::abs(dp - dr);
            if (ad == 0) ++exact;
            if (ad <= 1) ++within1;
            double vp = dp * sp;
            double vr = dr * sr;
            diff_sq += (vp - vr) * (vp - vr);
            ref_sq += vr * vr;
        }
    }
    QuantMetrics qm;
    qm.exact_pct = 100.0 * static_cast<double>(exact) / static_cast<double>(total);
    qm.within1_pct = 100.0 * static_cast<double>(within1) / static_cast<double>(total);
    qm.scale_rel_l2 = compute_f32_metrics(s_pred, s_ref, rows).rel_l2;
    qm.deq_rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    return qm;
}

template <typename T>
T* upload_tensor(const r9700::SafetensorsMmap& st, const std::string& key) {
    const auto& e = st.at(key);
    T* d = nullptr;
    HIP_CHECK(hipMalloc(&d, e.nbytes()));
    HIP_CHECK(hipMemcpy(d, e.host_ptr, e.nbytes(), hipMemcpyHostToDevice));
    return d;
}

} // namespace

int main() {
    std::printf("=== T1 Bench & Verification: Regular Hadamard ConvRot + Fused Peripheral Ops ===\n");

    // 1. Verify Regular Hadamard Oracle
    r9700::SafetensorsMmap st_had;
    std::string err;
    if (!st_had.open("build/oracle_hadamard.safetensors", &err)) {
        std::fprintf(stderr, "[FAIL] open oracle_hadamard: %s\n", err.c_str());
        return 1;
    }

    bool all_pass = true;
    {
        float* d_x64 = upload_tensor<float>(st_had, "x_g64_f32");
        float* d_y64 = nullptr;
        HIP_CHECK(hipMalloc(&d_y64, 16 * 2688 * sizeof(float)));
        hipLaunchKernelGGL(test_hadamard_f32_kernel, dim3(16), dim3(256), 0, nullptr, d_x64, d_y64, 16, 2688, 64);

        float* d_x256 = upload_tensor<float>(st_had, "x_g256_f32");
        float* d_y256 = nullptr;
        HIP_CHECK(hipMalloc(&d_y256, 16 * 5376 * sizeof(float)));
        hipLaunchKernelGGL(test_hadamard_f32_kernel, dim3(16), dim3(256), 0, nullptr, d_x256, d_y256, 16, 5376, 256);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> h_y64(16 * 2688), h_y256(16 * 5376);
        HIP_CHECK(hipMemcpy(h_y64.data(), d_y64, h_y64.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_y256.data(), d_y256, h_y256.size() * sizeof(float), hipMemcpyDeviceToHost));

        auto m64 = compute_f32_metrics(h_y64.data(), static_cast<const float*>(st_had.at("y_g64_f32").host_ptr), h_y64.size());
        auto m256 = compute_f32_metrics(h_y256.data(), static_cast<const float*>(st_had.at("y_g256_f32").host_ptr), h_y256.size());
        std::printf("[Hadamard F32 G=64 ] max_abs_err=%.3e relL2=%.3e PSNR=%.1f dB\n", m64.max_abs, m64.rel_l2, m64.psnr);
        std::printf("[Hadamard F32 G=256] max_abs_err=%.3e relL2=%.3e PSNR=%.1f dB\n", m256.max_abs, m256.rel_l2, m256.psnr);
        if (m64.max_abs >= 1e-5 || m256.max_abs >= 1e-5) all_pass = false;

        // Test launch_convrot_quant_i8 (G=64 plain, G=64 silu, G=256 plain)
        auto* d_xb64 = upload_tensor<__hip_bfloat16>(st_had, "x_g64_bf16");
        auto* d_xb256 = upload_tensor<__hip_bfloat16>(st_had, "x_g256_bf16");
        int8_t *d_q64 = nullptr, *d_q64s = nullptr, *d_q256 = nullptr;
        float *d_s64 = nullptr, *d_s64s = nullptr, *d_s256 = nullptr;
        HIP_CHECK(hipMalloc(&d_q64, 16 * 2688));
        HIP_CHECK(hipMalloc(&d_q64s, 16 * 2688));
        HIP_CHECK(hipMalloc(&d_q256, 16 * 5376));
        HIP_CHECK(hipMalloc(&d_s64, 16 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s64s, 16 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s256, 16 * sizeof(float)));

        r9700::kernels::launch_convrot_quant_i8(d_xb64, d_q64, d_s64, 16, 2688, 64, false, false, nullptr);
        r9700::kernels::launch_convrot_quant_i8(d_xb64, d_q64s, d_s64s, 16, 2688, 64, true, false, nullptr);
        r9700::kernels::launch_convrot_quant_i8(d_xb256, d_q256, d_s256, 16, 5376, 256, false, false, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int8_t> h_q64(16 * 2688), h_q64s(16 * 2688), h_q256(16 * 5376);
        std::vector<float> h_s64(16), h_s64s(16), h_s256(16);
        HIP_CHECK(hipMemcpy(h_q64.data(), d_q64, h_q64.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_q64s.data(), d_q64s, h_q64s.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_q256.data(), d_q256, h_q256.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_s64.data(), d_s64, 64, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_s64s.data(), d_s64s, 64, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_s256.data(), d_s256, 64, hipMemcpyDeviceToHost));

        auto qm64 = compute_quant_metrics(h_q64.data(), h_s64.data(),
            static_cast<const int8_t*>(st_had.at("q_g64").host_ptr),
            static_cast<const float*>(st_had.at("scale_g64").host_ptr), 16, 2688);
        auto qm64s = compute_quant_metrics(h_q64s.data(), h_s64s.data(),
            static_cast<const int8_t*>(st_had.at("q_g64_silu").host_ptr),
            static_cast<const float*>(st_had.at("scale_g64_silu").host_ptr), 16, 2688);
        auto qm256 = compute_quant_metrics(h_q256.data(), h_s256.data(),
            static_cast<const int8_t*>(st_had.at("q_g256").host_ptr),
            static_cast<const float*>(st_had.at("scale_g256").host_ptr), 16, 5376);

        std::printf("[ConvRotQuant G=64 ] exact=%.3f%% within1=%.3f%% scale_relL2=%.3e deq_relL2=%.3e\n",
                    qm64.exact_pct, qm64.within1_pct, qm64.scale_rel_l2, qm64.deq_rel_l2);
        std::printf("[ConvRotQuant G=64S] exact=%.3f%% within1=%.3f%% scale_relL2=%.3e deq_relL2=%.3e\n",
                    qm64s.exact_pct, qm64s.within1_pct, qm64s.scale_rel_l2, qm64s.deq_rel_l2);
        std::printf("[ConvRotQuant G=256] exact=%.3f%% within1=%.3f%% scale_relL2=%.3e deq_relL2=%.3e\n",
                    qm256.exact_pct, qm256.within1_pct, qm256.scale_rel_l2, qm256.deq_rel_l2);
        if (qm64.exact_pct <= 99.5 || qm64s.exact_pct <= 99.5 || qm256.exact_pct <= 99.5) all_pass = false;

        HIP_CHECK(hipFree(d_x64)); HIP_CHECK(hipFree(d_y64));
        HIP_CHECK(hipFree(d_x256)); HIP_CHECK(hipFree(d_y256));
        HIP_CHECK(hipFree(d_xb64)); HIP_CHECK(hipFree(d_xb256));
        HIP_CHECK(hipFree(d_q64)); HIP_CHECK(hipFree(d_q64s)); HIP_CHECK(hipFree(d_q256));
        HIP_CHECK(hipFree(d_s64)); HIP_CHECK(hipFree(d_s64s)); HIP_CHECK(hipFree(d_s256));
    }

    // 2. Verify Real blocks.0 Oracle (S=1024)
    r9700::SafetensorsMmap st_b0, st_model;
    if (!st_b0.open("build/oracle_b0_s1024.safetensors", &err)) {
        std::fprintf(stderr, "[FAIL] open oracle_b0_s1024: %s\n", err.c_str());
        return 1;
    }
    const std::string model_path = r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
    if (!st_model.open(model_path, &err)) {
        std::fprintf(stderr, "[FAIL] open model: %s\n", err.c_str());
        return 1;
    }
    r9700::models::h3::H3Config cfg{};
    if (!r9700::models::h3::detect_h3_config(st_model, cfg, &err)) {
        std::fprintf(stderr, "[FAIL] detect_h3_config: %s\n", err.c_str());
        return 1;
    }
    const auto keys = r9700::models::h3::block_keys(0);

    const int32_t S_orc = 1024;
    const int32_t K_hid = cfg.hidden_size;
    const int32_t H = cfg.num_heads;
    const int32_t D = cfg.head_dim;
    const int32_t FFN = cfg.ffn_size;
    const int32_t ROT = cfg.rot_dim;

    auto* d_norm1_w = upload_tensor<__hip_bfloat16>(st_model, keys.norm1_weight);
    auto* d_norm2_w = upload_tensor<__hip_bfloat16>(st_model, keys.norm2_weight);
    auto* d_q_norm_w = upload_tensor<__hip_bfloat16>(st_model, keys.q_norm_weight);
    auto* d_k_norm_w = upload_tensor<__hip_bfloat16>(st_model, keys.k_norm_weight);

    auto* d_x_in = upload_tensor<__hip_bfloat16>(st_b0, "x_in");
    auto* d_adaln_6 = upload_tensor<__hip_bfloat16>(st_b0, "adaln_6");
    auto* d_segs = reinterpret_cast<r9700::ModSegment*>(upload_tensor<int32_t>(st_b0, "mod_segments"));
    const int32_t n_segs = static_cast<int32_t>(st_b0.at("mod_segments").shape[0]);
    const int64_t mod_table_elems = st_b0.at("adaln_6").shape[1] * K_hid;

    const __hip_bfloat16* d_shift_msa = d_adaln_6 + 0 * mod_table_elems;
    const __hip_bfloat16* d_scale_msa = d_adaln_6 + 1 * mod_table_elems;
    const __hip_bfloat16* d_gate_msa  = d_adaln_6 + 2 * mod_table_elems;
    const __hip_bfloat16* d_shift_mlp = d_adaln_6 + 3 * mod_table_elems;
    const __hip_bfloat16* d_scale_mlp = d_adaln_6 + 4 * mod_table_elems;
    const __hip_bfloat16* d_gate_mlp  = d_adaln_6 + 5 * mod_table_elems;

    // 2a. Fused RMSNorm1 + Mod + ConvRot + Quant
    {
        int8_t* d_q = nullptr;
        float* d_s = nullptr;
        HIP_CHECK(hipMalloc(&d_q, S_orc * K_hid));
        HIP_CHECK(hipMalloc(&d_s, S_orc * sizeof(float)));
        r9700::kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            d_x_in, d_norm1_w, d_shift_msa, d_scale_msa, d_segs, n_segs,
            d_q, d_s, S_orc, K_hid, 256, cfg.norm_eps, false, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int8_t> h_q(S_orc * K_hid);
        std::vector<float> h_s(S_orc);
        HIP_CHECK(hipMemcpy(h_q.data(), d_q, h_q.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_s.data(), d_s, h_s.size() * sizeof(float), hipMemcpyDeviceToHost));

        auto qm = compute_quant_metrics(
            h_q.data(), h_s.data(),
            static_cast<const int8_t*>(st_b0.at("norm1_mod_q").host_ptr),
            static_cast<const float*>(st_b0.at("norm1_mod_scale").host_ptr),
            S_orc, K_hid);
        std::printf("[B0 Norm1+Mod+ConvRot] exact=%.3f%% within1=%.3f%% scale_relL2=%.3e deq_relL2=%.3e\n",
                    qm.exact_pct, qm.within1_pct, qm.scale_rel_l2, qm.deq_rel_l2);
        if (qm.exact_pct <= 99.5 || qm.deq_rel_l2 >= 1e-3) all_pass = false;
        HIP_CHECK(hipFree(d_q));
        HIP_CHECK(hipFree(d_s));
    }

    // 2b. Fused QK RMSNorm + Partial Split-Half RoPE
    {
        auto* d_qkv = upload_tensor<__hip_bfloat16>(st_b0, "qkv_out");
        auto* d_cos = upload_tensor<float>(st_b0, "cos");
        auto* d_sin = upload_tensor<float>(st_b0, "sin");
        r9700::kernels::launch_qk_rmsnorm_rope_split_half_inplace(
            d_qkv, d_q_norm_w, d_k_norm_w, d_cos, d_sin, S_orc, H, D, ROT, cfg.qk_norm_eps, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        const int32_t inner = H * D;
        std::vector<__hip_bfloat16> h_qkv(static_cast<size_t>(S_orc) * 3 * inner);
        HIP_CHECK(hipMemcpy(h_qkv.data(), d_qkv, h_qkv.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

        std::vector<__hip_bfloat16> h_q(static_cast<size_t>(S_orc) * inner);
        std::vector<__hip_bfloat16> h_k(static_cast<size_t>(S_orc) * inner);
        std::vector<__hip_bfloat16> h_v(static_cast<size_t>(S_orc) * inner);
        for (int32_t s = 0; s < S_orc; ++s) {
            std::memcpy(&h_q[static_cast<size_t>(s) * inner], &h_qkv[static_cast<size_t>(s) * 3 * inner + 0 * inner], inner * sizeof(__hip_bfloat16));
            std::memcpy(&h_k[static_cast<size_t>(s) * inner], &h_qkv[static_cast<size_t>(s) * 3 * inner + 1 * inner], inner * sizeof(__hip_bfloat16));
            std::memcpy(&h_v[static_cast<size_t>(s) * inner], &h_qkv[static_cast<size_t>(s) * 3 * inner + 2 * inner], inner * sizeof(__hip_bfloat16));
        }

        const auto* orig_qkv = static_cast<const __hip_bfloat16*>(st_b0.at("qkv_out").host_ptr);
        const auto* h_cos_ref = static_cast<const float*>(st_b0.at("cos").host_ptr);
        const auto* h_sin_ref = static_cast<const float*>(st_b0.at("sin").host_ptr);
        const auto* h_qnw = static_cast<const __hip_bfloat16*>(st_model.at(keys.q_norm_weight).host_ptr);
        const auto* h_knw = static_cast<const __hip_bfloat16*>(st_model.at(keys.k_norm_weight).host_ptr);

        std::vector<__hip_bfloat16> ref_q_f32(static_cast<size_t>(S_orc) * inner);
        std::vector<__hip_bfloat16> ref_k_f32(static_cast<size_t>(S_orc) * inner);
        const int32_t half_rot = ROT / 2;
        for (int32_t s = 0; s < S_orc; ++s) {
            const float* c_row = h_cos_ref + static_cast<size_t>(s) * half_rot;
            const float* s_row = h_sin_ref + static_cast<size_t>(s) * half_rot;
            for (int32_t qk = 0; qk < 2; ++qk) {
                const __hip_bfloat16* nw = (qk == 0) ? h_qnw : h_knw;
                __hip_bfloat16* dst_all = (qk == 0) ? ref_q_f32.data() : ref_k_f32.data();
                for (int32_t h = 0; h < H; ++h) {
                    const __hip_bfloat16* src = orig_qkv + static_cast<size_t>(s) * 3 * inner + qk * inner + h * D;
                    __hip_bfloat16* dst = dst_all + static_cast<size_t>(s) * inner + h * D;
                    float sq = 0.0f;
                    float tmp[128];
                    for (int32_t d = 0; d < D; ++d) {
                        float v = __bfloat162float(src[d]);
                        tmp[d] = v;
                        sq += v * v;
                    }
                    float rstd = 1.0f / std::sqrt(sq / static_cast<float>(D) + cfg.qk_norm_eps);
                    for (int32_t d = 0; d < D; ++d) tmp[d] = (tmp[d] * rstd) * __bfloat162float(nw[d]);
                    for (int32_t j = 0; j < half_rot; ++j) {
                        float x0 = tmp[j], x1 = tmp[j + half_rot];
                        dst[j] = __float2bfloat16(x0 * c_row[j] - x1 * s_row[j]);
                        dst[j + half_rot] = __float2bfloat16(x0 * s_row[j] + x1 * c_row[j]);
                    }
                    for (int32_t d = ROT; d < D; ++d) dst[d] = __float2bfloat16(tmp[d]);
                }
            }
        }

        auto mq_exact = compute_bf16_metrics(h_q.data(), ref_q_f32.data(), h_q.size());
        auto mk_exact = compute_bf16_metrics(h_k.data(), ref_k_f32.data(), h_k.size());
        auto mq_ck = compute_bf16_metrics(h_q.data(), static_cast<const __hip_bfloat16*>(st_b0.at("q_rope").host_ptr), h_q.size());
        auto mk_ck = compute_bf16_metrics(h_k.data(), static_cast<const __hip_bfloat16*>(st_b0.at("k_rope").host_ptr), h_k.size());
        auto mv = compute_bf16_metrics(h_v.data(), static_cast<const __hip_bfloat16*>(st_b0.at("v_in").host_ptr), h_v.size());
        std::printf("[B0 Q-RMSNorm+RoPE] vs_FP32Contract: relL2=%.3e MAE=%.3e PSNR=%.1f dB | vs_CK_BF16Freq: relL2=%.3e\n",
                    mq_exact.rel_l2, mq_exact.mae, mq_exact.psnr, mq_ck.rel_l2);
        std::printf("[B0 K-RMSNorm+RoPE] vs_FP32Contract: relL2=%.3e MAE=%.3e PSNR=%.1f dB | vs_CK_BF16Freq: relL2=%.3e\n",
                    mk_exact.rel_l2, mk_exact.mae, mk_exact.psnr, mk_ck.rel_l2);
        std::printf("[B0 V-Passthrough ] relL2=%.3e MAE=%.3e\n", mv.rel_l2, mv.mae);
        if (mq_exact.rel_l2 >= 1e-3 || mk_exact.rel_l2 >= 1e-3 || mv.max_abs > 0.0) all_pass = false;

        HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_cos)); HIP_CHECK(hipFree(d_sin));
    }

    // 2c. Fused SwiGLU + ConvRot + Quant
    {
        auto* d_fc1 = upload_tensor<__hip_bfloat16>(st_b0, "fc1_out");
        int8_t* d_sq = nullptr;
        float* d_ss = nullptr;
        HIP_CHECK(hipMalloc(&d_sq, static_cast<size_t>(S_orc) * FFN));
        HIP_CHECK(hipMalloc(&d_ss, S_orc * sizeof(float)));
        r9700::kernels::launch_fused_swiglu_convrot_quant_i8(d_fc1, d_sq, d_ss, S_orc, FFN, 256, false, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<int8_t> h_sq(static_cast<size_t>(S_orc) * FFN);
        std::vector<float> h_ss(S_orc);
        HIP_CHECK(hipMemcpy(h_sq.data(), d_sq, h_sq.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_ss.data(), d_ss, h_ss.size() * sizeof(float), hipMemcpyDeviceToHost));

        auto qm = compute_quant_metrics(
            h_sq.data(), h_ss.data(),
            static_cast<const int8_t*>(st_b0.at("swiglu_q").host_ptr),
            static_cast<const float*>(st_b0.at("swiglu_scale").host_ptr),
            S_orc, FFN);
        std::printf("[B0 SwiGLU+ConvRot] exact=%.3f%% within1=%.3f%% scale_relL2=%.3e deq_relL2=%.3e\n",
                    qm.exact_pct, qm.within1_pct, qm.scale_rel_l2, qm.deq_rel_l2);
        if (qm.exact_pct <= 99.5 || qm.deq_rel_l2 >= 1e-3) all_pass = false;

        HIP_CHECK(hipFree(d_fc1)); HIP_CHECK(hipFree(d_sq)); HIP_CHECK(hipFree(d_ss));
    }

    // 2d. Segmented Gated Residual (after_attn_res + mlp_out * gate_mlp == block_out_dense)
    {
        auto* d_res = upload_tensor<__hip_bfloat16>(st_b0, "after_attn_res");
        auto* d_mlp = upload_tensor<__hip_bfloat16>(st_b0, "mlp_out");
        r9700::kernels::launch_segmented_gated_residual_inplace(
            d_res, d_mlp, d_gate_mlp, d_segs, n_segs, S_orc, K_hid, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_res(static_cast<size_t>(S_orc) * K_hid);
        HIP_CHECK(hipMemcpy(h_res.data(), d_res, h_res.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        auto mr = compute_bf16_metrics(h_res.data(), static_cast<const __hip_bfloat16*>(st_b0.at("block_out_dense").host_ptr), h_res.size());
        std::printf("[B0 SegGatedResid ] relL2=%.3e MAE=%.3e PSNR=%.1f dB\n", mr.rel_l2, mr.mae, mr.psnr);
        if (mr.rel_l2 >= 1e-3) all_pass = false;

        HIP_CHECK(hipFree(d_res)); HIP_CHECK(hipFree(d_mlp));
    }

    // 3. Performance Benchmarks at S=21504 (Workload A) and S=77824 (Workload B)
    auto run_perf_workload = [&](const char* label, int32_t S_bench, double limit_ms) {
        r9700::StaticArena arena;
        const int32_t inner = H * D;
        const int32_t S_pad = ((S_bench + 127) / 128) * 128;
        size_t need_bytes =
            static_cast<size_t>(S_bench) * K_hid * 2 * 3 +        // x, delta1, delta2
            static_cast<size_t>(S_bench) * (3 * inner) * 2 +      // qkv
            static_cast<size_t>(S_bench) * inner * 2 +            // attn_out
            static_cast<size_t>(S_bench) * (2 * FFN) * 2 +        // fc1
            static_cast<size_t>(S_pad) * FFN * 1 +                // q_buf (largest K = FFN)
            static_cast<size_t>(S_bench) * 4 +                    // scale_buf
            static_cast<size_t>(S_bench) * (ROT / 2) * 4 * 2 +    // cos, sin
            static_cast<size_t>(3) * 2688 * 2 +                   // t_emb
            16 * 1024 * 1024;

        if (!arena.init(need_bytes)) {
            std::fprintf(stderr, "[FAIL] StaticArena init failed for S=%d\n", S_bench);
            std::exit(1);
        }
        HIP_CHECK(hipMemset(arena.alloc(0), 0, 0));

        auto* b_x        = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * K_hid * 2));
        auto* b_delta    = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * K_hid * 2));
        auto* b_qkv      = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * 3 * inner * 2));
        auto* b_attn_out = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * inner * 2));
        auto* b_fc1      = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * 2 * FFN * 2));
        auto* b_q        = static_cast<int8_t*>(arena.alloc(static_cast<size_t>(S_pad) * FFN));
        auto* b_scale    = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * 4));
        auto* b_cos      = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * (ROT / 2) * 4));
        auto* b_sin      = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * (ROT / 2) * 4));
        auto* b_temb     = static_cast<__hip_bfloat16*>(arena.alloc(3 * 2688 * 2));
        auto* b_segs     = static_cast<r9700::ModSegment*>(arena.alloc(5 * sizeof(r9700::ModSegment)));

        int32_t seg_step = S_bench / 5;
        r9700::ModSegment h_segs[5] = {
            {0, seg_step, 1},
            {seg_step, 2 * seg_step, 8},
            {2 * seg_step, 3 * seg_step, 6},
            {3 * seg_step, 4 * seg_step, 5},
            {4 * seg_step, S_bench, 3}
        };
        HIP_CHECK(hipMemcpy(b_segs, h_segs, sizeof(h_segs), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(b_x, 0x3C, static_cast<size_t>(S_bench) * K_hid * 2));
        HIP_CHECK(hipMemset(b_delta, 0x38, static_cast<size_t>(S_bench) * K_hid * 2));
        HIP_CHECK(hipMemset(b_qkv, 0x3C, static_cast<size_t>(S_bench) * 3 * inner * 2));
        HIP_CHECK(hipMemset(b_attn_out, 0x3C, static_cast<size_t>(S_bench) * inner * 2));
        HIP_CHECK(hipMemset(b_fc1, 0x3C, static_cast<size_t>(S_bench) * 2 * FFN * 2));
        HIP_CHECK(hipMemset(b_cos, 0, static_cast<size_t>(S_bench) * (ROT / 2) * 4));
        HIP_CHECK(hipMemset(b_sin, 0, static_cast<size_t>(S_bench) * (ROT / 2) * 4));
        HIP_CHECK(hipMemset(b_temb, 0x3C, 3 * 2688 * 2));

        hipStream_t stream = nullptr;
        HIP_CHECK(hipStreamCreate(&stream));

        auto emit_all_ops = [&](hipStream_t st) {
            // 1. t_emb SiLU + ConvRot(G=64) + Quant
            r9700::kernels::launch_convrot_quant_i8(b_temb, b_q, b_scale, 3, 2688, 64, true, false, st);
            // 2. Norm1 + AdaLN Mod + ConvRot(G=256) + Quant
            r9700::kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                b_x, d_norm1_w, d_shift_msa, d_scale_msa, b_segs, 5, b_q, b_scale, S_bench, K_hid, 256, cfg.norm_eps, false, st);
            // 3. QK RMSNorm + Partial Split-Half RoPE
            r9700::kernels::launch_qk_rmsnorm_rope_split_half_inplace(
                b_qkv, d_q_norm_w, d_k_norm_w, b_cos, b_sin, S_bench, H, D, ROT, cfg.qk_norm_eps, st);
            // 4. Attn Out ConvRot(G=256) + Quant
            r9700::kernels::launch_convrot_quant_i8(b_attn_out, b_q, b_scale, S_bench, inner, 256, false, false, st);
            // 5. Segmented Gated Residual 1
            r9700::kernels::launch_segmented_gated_residual_inplace(
                b_x, b_delta, d_gate_msa, b_segs, 5, S_bench, K_hid, st);
            // 6. Norm2 + AdaLN Mod + ConvRot(G=256) + Quant
            r9700::kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
                b_x, d_norm2_w, d_shift_mlp, d_scale_mlp, b_segs, 5, b_q, b_scale, S_bench, K_hid, 256, cfg.norm_eps, false, st);
            // 7. SwiGLU + ConvRot(G=256) + Quant
            r9700::kernels::launch_fused_swiglu_convrot_quant_i8(b_fc1, b_q, b_scale, S_bench, FFN, 256, false, st);
            // 8. Segmented Gated Residual 2
            r9700::kernels::launch_segmented_gated_residual_inplace(
                b_x, b_delta, d_gate_mlp, b_segs, 5, S_bench, K_hid, st);
        };

        r9700::GraphRunner gr;
        if (!gr.begin_capture(stream)) {
            std::fprintf(stderr, "[FAIL] Graph capture begin failed\n");
            std::exit(1);
        }
        emit_all_ops(stream);
        if (!gr.end_capture_and_instantiate(stream)) {
            std::fprintf(stderr, "[FAIL] Graph capture instantiate failed\n");
            std::exit(1);
        }

        for (int w = 0; w < 4; ++w) gr.launch(stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        const int iters = 15;
        std::vector<float> times(iters);
        hipEvent_t ev0, ev1;
        HIP_CHECK(hipEventCreate(&ev0));
        HIP_CHECK(hipEventCreate(&ev1));
        for (int i = 0; i < iters; ++i) {
            HIP_CHECK(hipEventRecord(ev0, stream));
            gr.launch(stream);
            HIP_CHECK(hipEventRecord(ev1, stream));
            HIP_CHECK(hipEventSynchronize(ev1));
            HIP_CHECK(hipEventElapsedTime(&times[i], ev0, ev1));
        }
        std::sort(times.begin(), times.end());
        float med = times[iters / 2];
        float p90 = times[static_cast<int>(iters * 0.9)];
        std::printf("[PERF %s S=%d] HIP Graph Median=%.3f ms  P90=%.3f ms  (Gate <= %.1f ms)\n",
                    label, S_bench, med, p90, limit_ms);
        if (med > limit_ms) all_pass = false;

        HIP_CHECK(hipEventDestroy(ev0));
        HIP_CHECK(hipEventDestroy(ev1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(stream));
    };

    run_perf_workload("Workload-A", 21504, 12.0);
    run_perf_workload("Workload-B", 77824, 35.0);

    HIP_CHECK(hipFree(d_norm1_w));
    HIP_CHECK(hipFree(d_norm2_w));
    HIP_CHECK(hipFree(d_q_norm_w));
    HIP_CHECK(hipFree(d_k_norm_w));
    HIP_CHECK(hipFree(d_x_in));
    HIP_CHECK(hipFree(d_adaln_6));
    HIP_CHECK(hipFree(d_segs));

    if (!all_pass) {
        std::fprintf(stderr, "[FAIL] T1 bench_fused_ops did NOT pass all gates!\n");
        return 1;
    }
    std::printf("[PASS] T1 bench_fused_ops passed ALL numerical & performance gates!\n");
    return 0;
}
