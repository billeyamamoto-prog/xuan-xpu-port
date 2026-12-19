#include "r9700/kernels.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/arena.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#if __has_include(<hipblaslt/hipblaslt.h>)
#define R9700_USE_HIPBLASLT 1
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-copy-with-user-provided-copy"
#include <hipblaslt/hipblaslt.h>
#pragma clang diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    double rel_l2 = 0.0;
    double mae = 0.0;
    double psnr = 0.0;
};

Metrics compute_bf16_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double diff_sq = 0.0, ref_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = __bfloat162float(pred[i]);
        double r = __bfloat162float(ref[i]);
        double d = std::abs(p - r);
        diff_sq += d * d;
        ref_sq += r * r;
        sum_abs += d;
        if (std::abs(r) > ref_max) ref_max = std::abs(r);
    }
    Metrics m;
    m.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae = sum_abs / static_cast<double>(n);
    double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

// Compact CPU reference ConvRot + INT8 quantizer for preparing compact test inputs
// (M=3 for adaln_proj, M=64 for out_proj & fc1) without linking T1 convrot_quant.hip.
void cpu_convrot_quant_ref(
    const __hip_bfloat16* x_bf16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    bool apply_silu,
    std::vector<int8_t>& out_q,
    std::vector<float>& out_scale)
{
    out_q.resize(static_cast<size_t>(rows) * cols);
    out_scale.resize(rows);
    auto h4 = [](float& a0, float& a1, float& a2, float& a3) {
        float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
        float s = t0 + t1 + t2 + t3;
        a0 = s - 2.0f * t3;
        a1 = s - 2.0f * t2;
        a2 = s - 2.0f * t1;
        a3 = s - 2.0f * t0;
    };

    std::vector<float> row_buf(cols);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            float v = __bfloat162float(x_bf16[static_cast<size_t>(r) * cols + c]);
            if (apply_silu) v = v / (1.0f + std::exp(-v));
            row_buf[c] = v;
        }
        for (int32_t g = 0; g < cols; g += group_size) {
            float* p = row_buf.data() + g;
            int stages = (group_size == 64) ? 3 : 4;
            int stride = 1;
            for (int st = 0; st < stages; ++st) {
                for (int base = 0; base < group_size; base += stride * 4) {
                    for (int j = 0; j < stride; ++j) {
                        h4(p[base + j], p[base + j + stride], p[base + j + 2 * stride], p[base + j + 3 * stride]);
                    }
                }
                stride *= 4;
            }
            float sc = (group_size == 64) ? 0.125f : 0.0625f;
            for (int i = 0; i < group_size; ++i) p[i] *= sc;
        }
        float mx = 0.0f;
        for (int32_t c = 0; c < cols; ++c) mx = std::max(mx, std::abs(row_buf[c]));
        float rs = std::max(mx / 127.0f, 1e-30f);
        out_scale[r] = rs;
        for (int32_t c = 0; c < cols; ++c) {
            float qf = std::nearbyint(row_buf[c] / rs);
            qf = std::min(std::max(qf, -127.0f), 127.0f);
            out_q[static_cast<size_t>(r) * cols + c] = static_cast<int8_t>(static_cast<int32_t>(qf));
        }
    }
}

void cpu_pack_tiled_a(
    const int8_t* src,
    int32_t M,
    int32_t K,
    std::vector<int8_t>& dst)
{
    const int32_t m_pad = r9700::kernels::tiled_a_padded_rows(M);
    const int32_t num_k_tiles = K / 64;
    dst.assign(static_cast<size_t>(m_pad) * K, 0);
    for (int32_t m = 0; m < M; ++m) {
        const int32_t mb = m / 128;
        const int32_t mi = m % 128;
        for (int32_t kb = 0; kb < num_k_tiles; ++kb) {
            std::memcpy(
                dst.data() + (static_cast<size_t>(mb) * num_k_tiles + kb) * (128 * 64) + mi * 64,
                src + static_cast<size_t>(m) * K + kb * 64,
                64);
        }
    }
}

struct DeviceLinearWeight {
    int8_t* d_raw = nullptr;
    int8_t* d_tiled = nullptr;
    float* d_scale = nullptr;
    __hip_bfloat16* d_bias = nullptr;
    r9700::QuantWeightView view_raw{};
    r9700::QuantWeightView view_tiled{};

    void load(const r9700::SafetensorsMmap& st,
              const std::string& w_key,
              const std::string& s_key,
              const std::string& b_key,
              int16_t group_size,
              bool build_tiled)
    {
        const auto& ew = st.at(w_key);
        const auto& es = st.at(s_key);
        int32_t N = static_cast<int32_t>(ew.shape[0]);
        int32_t K = static_cast<int32_t>(ew.shape[1]);

        HIP_CHECK(hipMalloc(&d_raw, ew.nbytes()));
        HIP_CHECK(hipMemcpy(d_raw, ew.host_ptr, ew.nbytes(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_scale, es.nbytes()));
        HIP_CHECK(hipMemcpy(d_scale, es.host_ptr, es.nbytes(), hipMemcpyHostToDevice));

        if (!b_key.empty() && st.has(b_key)) {
            const auto& eb = st.at(b_key);
            HIP_CHECK(hipMalloc(&d_bias, eb.nbytes()));
            HIP_CHECK(hipMemcpy(d_bias, eb.host_ptr, eb.nbytes(), hipMemcpyHostToDevice));
        }

        view_raw = r9700::QuantWeightView{d_raw, d_scale, d_bias, N, K, group_size, false};
        view_tiled = view_raw;
        if (build_tiled) {
            size_t tb = r9700::kernels::tiled_weight_i8_bytes(N, K);
            HIP_CHECK(hipMalloc(&d_tiled, tb));
            r9700::kernels::launch_repack_weight_i8_tiled(d_raw, d_tiled, N, K, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            view_tiled.qdata = d_tiled;
            view_tiled.weight_tiled = true;
        }
    }

    void release() {
        if (d_raw) HIP_CHECK(hipFree(d_raw));
        if (d_tiled) HIP_CHECK(hipFree(d_tiled));
        if (d_scale) HIP_CHECK(hipFree(d_scale));
        if (d_bias) HIP_CHECK(hipFree(d_bias));
        d_raw = d_tiled = nullptr;
        d_scale = nullptr;
        d_bias = nullptr;
    }
};

#ifdef R9700_USE_HIPBLASLT
void run_hipblaslt_i8_i32_probe(const DeviceLinearWeight& qkv_w, int32_t M) {
    hipblasLtHandle_t handle;
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
        std::printf("[hipBLASLt Probe] hipblasLtCreate failed, skipping.\n");
        return;
    }

    const int32_t N = qkv_w.view_raw.N;
    const int32_t K = qkv_w.view_raw.K;

    int8_t* d_a = nullptr;
    int32_t* d_c = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 32 * 1024 * 1024;
    HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * K));
    HIP_CHECK(hipMalloc(&d_c, static_cast<size_t>(M) * N * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
    HIP_CHECK(hipMemset(d_a, 1, static_cast<size_t>(M) * K));

    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t layA, layB, layC;
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32I, HIP_R_32I);
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    // Column-major view: C_col[N, M] = W_col[K, N]^T * A_col[K, M]
    hipblasLtMatrixLayoutCreate(&layA, HIP_R_8I, K, N, K);
    hipblasLtMatrixLayoutCreate(&layB, HIP_R_8I, K, M, K);
    hipblasLtMatrixLayoutCreate(&layC, HIP_R_32I, N, M, N);

    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    hipblasLtMatmulHeuristicResult_t heur[4];
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(handle, desc, layA, layB, layC, layC, pref, 4, heur, &returned);
    if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
        int32_t alpha = 1, beta = 0;
        for (int w = 0; w < 3; ++w) {
            hipblasLtMatmul(handle, desc, &alpha, qkv_w.d_raw, layA, d_a, layB, &beta, d_c, layC, d_c, layC, &heur[0].algo, d_ws, ws_bytes, nullptr);
        }
        HIP_CHECK(hipDeviceSynchronize());

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        std::vector<float> ts(10);
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipEventRecord(e0, nullptr));
            hipblasLtMatmul(handle, desc, &alpha, qkv_w.d_raw, layA, d_a, layB, &beta, d_c, layC, d_c, layC, &heur[0].algo, d_ws, ws_bytes, nullptr);
            HIP_CHECK(hipEventRecord(e1, nullptr));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[5];
        double tops = (2.0 * M * N * K) / (med * 1e9);
        double c_i32_gb = (static_cast<double>(M) * N * 4.0) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[hipBLASLt I8->I32 Probe] qkv_proj [M=%d, N=%d, K=%d]: Median=%.3f ms (%.1f TOPS), raw I32 buf=%.2f GiB (no fused row/col scale -> BF16)\n",
                    M, N, K, med, tops, c_i32_gb);
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
    } else {
        std::printf("[hipBLASLt I8->I32 Probe] No heuristic algo returned (status=%d, count=%d)\n", static_cast<int>(st), returned);
    }

    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(layA);
    hipblasLtMatrixLayoutDestroy(layB);
    hipblasLtMatrixLayoutDestroy(layC);
    hipblasLtMatmulDescDestroy(desc);
    hipblasLtDestroy(handle);
    HIP_CHECK(hipFree(d_ws));
    HIP_CHECK(hipFree(d_c));
    HIP_CHECK(hipFree(d_a));
}
#endif

} // namespace

int main() {
    std::printf("=== T2 Bench & Verification: gfx1201 Native Wave32 WMMA INT8 GEMM + GEMV ===\n");

    r9700::SafetensorsMmap st_b0, st_model;
    std::string err;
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

    DeviceLinearWeight w_adaln, w_qkv, w_out, w_fc1, w_fc2;
    w_adaln.load(st_model, keys.adaln_weight, keys.adaln_scale, keys.adaln_bias, 64, false);
    w_qkv.load(st_model, keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, 256, true);
    w_out.load(st_model, keys.out_weight, keys.out_scale, keys.out_bias, 256, true);
    w_fc1.load(st_model, keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, 256, true);
    w_fc2.load(st_model, keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, 256, true);

    bool all_pass = true;

    auto check_linear = [&](const char* name,
                            const int8_t* h_aq,
                            const float* h_as,
                            int32_t M,
                            const r9700::QuantWeightView& wv,
                            const std::string& w_key,
                            const std::string& s_key,
                            const std::string& b_key,
                            bool test_tiled_a,
                            const __hip_bfloat16* h_ref_ck,
                            const __hip_bfloat16* h_ref_deq,
                            int32_t M_deq)
    {
        int8_t* d_a = nullptr;
        float* d_as = nullptr;
        __hip_bfloat16* d_out = nullptr;

        if (test_tiled_a) {
            std::vector<int8_t> h_tiled;
            cpu_pack_tiled_a(h_aq, M, wv.K, h_tiled);
            HIP_CHECK(hipMalloc(&d_a, h_tiled.size()));
            HIP_CHECK(hipMemcpy(d_a, h_tiled.data(), h_tiled.size(), hipMemcpyHostToDevice));
        } else {
            HIP_CHECK(hipMalloc(&d_a, static_cast<size_t>(M) * wv.K));
            HIP_CHECK(hipMemcpy(d_a, h_aq, static_cast<size_t>(M) * wv.K, hipMemcpyHostToDevice));
        }
        HIP_CHECK(hipMalloc(&d_as, M * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_as, h_as, M * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(M) * wv.N * sizeof(__hip_bfloat16)));

        r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, M, test_tiled_a, nullptr);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out(static_cast<size_t>(M) * wv.N);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

        // Exact integer GEMM reference on the identical INT8 quantized input (first M_exact rows)
        const int32_t M_exact = std::min(M, 4);
        const auto* hw = static_cast<const int8_t*>(st_model.at(w_key).host_ptr);
        const auto* hws = static_cast<const float*>(st_model.at(s_key).host_ptr);
        const __hip_bfloat16* hb = (!b_key.empty() && st_model.has(b_key))
            ? static_cast<const __hip_bfloat16*>(st_model.at(b_key).host_ptr) : nullptr;
        std::vector<__hip_bfloat16> h_exact(static_cast<size_t>(M_exact) * wv.N);
        for (int32_t n = 0; n < wv.N; ++n) {
            const int8_t* w_row = hw + static_cast<size_t>(n) * wv.K;
            float ws = hws[n];
            float bz = hb ? __bfloat162float(hb[n]) : 0.0f;
            for (int32_t m = 0; m < M_exact; ++m) {
                const int8_t* a_row = h_aq + static_cast<size_t>(m) * wv.K;
                int32_t acc = 0;
                for (int32_t k = 0; k < wv.K; ++k) {
                    acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(w_row[k]);
                }
                h_exact[static_cast<size_t>(m) * wv.N + n] =
                    __float2bfloat16(static_cast<float>(acc) * (h_as[m] * ws) + bz);
            }
        }

        auto m_i8 = compute_bf16_metrics(h_out.data(), h_exact.data(), h_exact.size());
        auto m_ck = compute_bf16_metrics(h_out.data(), h_ref_ck, h_out.size());
        auto m_dq = compute_bf16_metrics(h_out.data(), h_ref_deq, static_cast<size_t>(M_deq) * wv.N);
        std::printf("[%-22s] vs_ExactI8: relL2=%.4e PSNR=%.1f dB | vs_DeqFP32: relL2=%.4e | vs_CK_BF16Act: relL2=%.4e\n",
                    name, m_i8.rel_l2, m_i8.psnr, m_dq.rel_l2, m_ck.rel_l2);
        if (m_i8.rel_l2 >= 3e-3 || m_dq.rel_l2 >= 1.5e-2) {
            all_pass = false;
        }

        HIP_CHECK(hipFree(d_a));
        HIP_CHECK(hipFree(d_as));
        HIP_CHECK(hipFree(d_out));
    };

    // 1. adaln_proj (M=3 GEMV)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("t_emb").host_ptr),
            3, 2688, 64, true, aq, as);
        check_linear("adaln_proj (M=3 GEMV)", aq.data(), as.data(), 3, w_adaln.view_raw,
                     keys.adaln_weight, keys.adaln_scale, keys.adaln_bias, false,
                     static_cast<const __hip_bfloat16*>(st_b0.at("adaln_raw").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("adaln_deq").host_ptr), 3);
    }

    // 2. qkv_proj (M=1024 WMMA, both untiled and tiled A+B)
    {
        const auto* aq = static_cast<const int8_t*>(st_b0.at("norm1_mod_q").host_ptr);
        const auto* as = static_cast<const float*>(st_b0.at("norm1_mod_scale").host_ptr);
        const auto* r_ck = static_cast<const __hip_bfloat16*>(st_b0.at("qkv_out").host_ptr);
        const auto* r_dq = static_cast<const __hip_bfloat16*>(st_b0.at("qkv_deq64").host_ptr);
        check_linear("qkv_proj (raw A+B)", aq, as, 1024, w_qkv.view_raw,
                     keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, false, r_ck, r_dq, 64);
        check_linear("qkv_proj (tiled A+B)", aq, as, 1024, w_qkv.view_tiled,
                     keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, true, r_ck, r_dq, 64);
    }

    // 3. out_proj (M=64 WMMA)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("attn_dense_out").host_ptr),
            64, 7168, 256, false, aq, as);
        check_linear("out_proj (tiled A+B)", aq.data(), as.data(), 64, w_out.view_tiled,
                     keys.out_weight, keys.out_scale, keys.out_bias, true,
                     static_cast<const __hip_bfloat16*>(st_b0.at("out_ck64").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("out_deq64").host_ptr), 64);
    }

    // 4. mlp.fc1 (M=64 WMMA)
    {
        std::vector<int8_t> aq; std::vector<float> as;
        cpu_convrot_quant_ref(
            static_cast<const __hip_bfloat16*>(st_b0.at("h2_mod64").host_ptr),
            64, 5376, 256, false, aq, as);
        check_linear("mlp.fc1 (tiled A+B)", aq.data(), as.data(), 64, w_fc1.view_tiled,
                     keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, true,
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_out").host_ptr),
                     static_cast<const __hip_bfloat16*>(st_b0.at("fc1_deq64").host_ptr), 64);
    }

    // 5. mlp.fc2 (M=1024 WMMA)
    {
        const auto* aq = static_cast<const int8_t*>(st_b0.at("swiglu_q").host_ptr);
        const auto* as = static_cast<const float*>(st_b0.at("swiglu_scale").host_ptr);
        const auto* r_ck = static_cast<const __hip_bfloat16*>(st_b0.at("mlp_out").host_ptr);
        const auto* r_dq = static_cast<const __hip_bfloat16*>(st_b0.at("fc2_deq64").host_ptr);
        check_linear("mlp.fc2 (tiled A+B)", aq, as, 1024, w_fc2.view_tiled,
                     keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, true, r_ck, r_dq, 64);
    }

    // Benchmark adaln_proj GEMV (M=3)
    {
        int8_t* d_a = nullptr;
        float* d_as = nullptr;
        __hip_bfloat16* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_a, 3 * 2688));
        HIP_CHECK(hipMalloc(&d_as, 3 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_out, 3 * 96768 * sizeof(__hip_bfloat16)));
        HIP_CHECK(hipMemset(d_a, 1, 3 * 2688));
        HIP_CHECK(hipMemset(d_as, 0, 3 * sizeof(float)));

        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        r9700::GraphRunner gr;
        gr.begin_capture(st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_adaln.view_raw, d_as, d_out, 3, false, st);
        gr.end_capture_and_instantiate(st);

        for (int w = 0; w < 4; ++w) gr.launch(st);
        HIP_CHECK(hipStreamSynchronize(st));

        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        std::vector<float> ts(15);
        for (int i = 0; i < 15; ++i) {
            HIP_CHECK(hipEventRecord(e0, st));
            gr.launch(st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[7], p90 = ts[13];
        double bw_gbs = (static_cast<double>(96768) * 2688.0) / (med * 1e6);
        std::printf("[PERF adaln_proj M=3] Median=%.3f ms  P90=%.3f ms  EffBW=%.1f GB/s  (Gate <= 1.2 ms)\n",
                    med, p90, bw_gbs);
        if (med > 1.2) all_pass = false;

        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(st));
        HIP_CHECK(hipFree(d_a));
        HIP_CHECK(hipFree(d_as));
        HIP_CHECK(hipFree(d_out));
    }

#ifdef R9700_USE_HIPBLASLT
    run_hipblaslt_i8_i32_probe(w_qkv, 21504);
#endif

    // Benchmark 4 Large GEMMs at S=21504 (Workload A) and S=77824 (Workload B)
    auto bench_4_gemms = [&](const char* label, int32_t S_bench, double gate_ms) {
        const int32_t m_pad = r9700::kernels::tiled_a_padded_rows(S_bench);
        r9700::StaticArena arena;
        size_t need =
            static_cast<size_t>(m_pad) * 14336 +                  // max A_i8 (K=14336)
            static_cast<size_t>(S_bench) * sizeof(float) +        // a_scale
            static_cast<size_t>(S_bench) * 28672 * 2 +            // max out_bf16 (N=28672)
            16 * 1024 * 1024;
        if (!arena.init(need)) {
            std::fprintf(stderr, "[FAIL] StaticArena init failed for S=%d\n", S_bench);
            std::exit(1);
        }
        auto* d_a   = static_cast<int8_t*>(arena.alloc(static_cast<size_t>(m_pad) * 14336));
        auto* d_as  = static_cast<float*>(arena.alloc(static_cast<size_t>(S_bench) * sizeof(float)));
        auto* d_out = static_cast<__hip_bfloat16*>(arena.alloc(static_cast<size_t>(S_bench) * 28672 * 2));
        HIP_CHECK(hipMemset(d_a, 1, static_cast<size_t>(m_pad) * 14336));
        HIP_CHECK(hipMemset(d_as, 0, static_cast<size_t>(S_bench) * sizeof(float)));

        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));

        auto bench_single = [&](const char* op_name, const r9700::QuantWeightView& wv, bool a_tiled) {
            for (int w = 0; w < 3; ++w) {
                r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, S_bench, a_tiled, st);
            }
            HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> ts(11);
            for (int i = 0; i < 11; ++i) {
                HIP_CHECK(hipEventRecord(e0, st));
                r9700::kernels::launch_gemm_i8_bf16(d_a, wv, d_as, d_out, S_bench, a_tiled, st);
                HIP_CHECK(hipEventRecord(e1, st));
                HIP_CHECK(hipEventSynchronize(e1));
                HIP_CHECK(hipEventElapsedTime(&ts[i], e0, e1));
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[5];
            double tops = (2.0 * S_bench * wv.N * wv.K) / (med * 1e9);
            std::printf("  [%-10s S=%d a_tiled=%d] [M=%d, N=%d, K=%d] Median=%.3f ms (%.1f TOPS)\n",
                        op_name, S_bench, a_tiled ? 1 : 0, S_bench, wv.N, wv.K, med, tops);
            return med;
        };

        std::printf("--- %s (S=%d) Individual GEMMs ---\n", label, S_bench);
        bench_single("qkv_proj", w_qkv.view_tiled, true);
        bench_single("out_proj", w_out.view_tiled, true);
        bench_single("mlp.fc1",  w_fc1.view_tiled, true);
        bench_single("mlp.fc2",  w_fc2.view_tiled, true);

        // Full 4-GEMM HIP Graph replay (10+ hot iterations)
        r9700::GraphRunner gr;
        gr.begin_capture(st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_qkv.view_tiled, d_as, d_out, S_bench, true, st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_out.view_tiled, d_as, d_out, S_bench, true, st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc1.view_tiled, d_as, d_out, S_bench, true, st);
        r9700::kernels::launch_gemm_i8_bf16(d_a, w_fc2.view_tiled, d_as, d_out, S_bench, true, st);
        gr.end_capture_and_instantiate(st);

        for (int w = 0; w < 3; ++w) gr.launch(st);
        HIP_CHECK(hipStreamSynchronize(st));

        std::vector<float> gts(11);
        for (int i = 0; i < 11; ++i) {
            HIP_CHECK(hipEventRecord(e0, st));
            gr.launch(st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            HIP_CHECK(hipEventElapsedTime(&gts[i], e0, e1));
        }
        std::sort(gts.begin(), gts.end());
        double med = gts[5], p90 = gts[9];
        double total_ops = 2.0 * S_bench * (
            static_cast<double>(w_qkv.view_tiled.N) * w_qkv.view_tiled.K +
            static_cast<double>(w_out.view_tiled.N) * w_out.view_tiled.K +
            static_cast<double>(w_fc1.view_tiled.N) * w_fc1.view_tiled.K +
            static_cast<double>(w_fc2.view_tiled.N) * w_fc2.view_tiled.K);
        double avg_tops = total_ops / (med * 1e9);
        std::printf("[PERF %s S=%d 4-GEMM Graph] Median=%.3f ms  P90=%.3f ms  Avg=%.1f TOPS  (Gate <= %.1f ms)\n",
                    label, S_bench, med, p90, avg_tops, gate_ms);
        if (med > gate_ms) all_pass = false;

        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        gr.reset();
        HIP_CHECK(hipStreamDestroy(st));
    };

    bench_4_gemms("Workload-A", 21504, 95.0);
    bench_4_gemms("Workload-B", 77824, 310.0);

    w_adaln.release();
    w_qkv.release();
    w_out.release();
    w_fc1.release();
    w_fc2.release();

    if (!all_pass) {
        std::fprintf(stderr, "[FAIL] T2 bench_gemm_i8 did NOT pass all gates!\n");
        return 1;
    }
    std::printf("[PASS] T2 bench_gemm_i8 passed ALL numerical & performance gates!\n");
    return 0;
}
