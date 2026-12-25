// test_elementwise.cpp — host C++20 unit test driver for xpu-elementwise.
// Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
#include "../include/elementwise_xpu.hpp"
#include "../include/bf16_rne.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace xpu_elementwise;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// Host reference path: the queue argument is unused by the reference kernels.
static sycl::queue q_local;

static float rel_l2(const float* a, const float* b, size_t n) {
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += static_cast<double>(a[i]) * a[i];
        sb += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    }
    return sa > 0.0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

// Convert a bf16 vector to f32 values for comparison (phase 16: the delivered
// test compared raw bf16 storage via reinterpret_cast<const float*>, which
// only type-checks when __hip_bfloat16 is a uint16_t alias and is numerically
// wrong; we now materialise the f32 values explicitly).
static std::vector<float> to_f32(const std::vector<__hip_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i].bits);
    return out;
}

// ---------------------------------------------------------------------------
// bf16 RNE ties-to-even
// ---------------------------------------------------------------------------
static void test_bf16_rne() {
    section("bf16 RNE (ties-to-even)");
    // Exactly representable values round-trip (phase 16: the delivered test
    // expected 0.5->0, 1.5->2 ... which is not what RNE on bf16 means: those
    // values are exactly representable in bf16).
    check(std::fabs(bf16_rne(0.5f) - 0.5f) < 1e-6f, "bf16_rne(0.5)==0.5 exact");
    check(std::fabs(bf16_rne(1.5f) - 1.5f) < 1e-6f, "bf16_rne(1.5)==1.5 exact");
    check(std::fabs(bf16_rne(2.5f) - 2.5f) < 1e-6f, "bf16_rne(2.5)==2.5 exact");
    check(std::fabs(bf16_rne(3.5f) - 3.5f) < 1e-6f, "bf16_rne(3.5)==3.5 exact");
    // Ties-to-even between adjacent bf16 values (ulp = 2^-7 near 1.0):
    //   1.00390625 = 1 + 2^-8 is the tie between 1.0 (0x3F80, even) and
    //   1.0078125  = 1 + 2^-7 (0x3F81, odd)  -> rounds to even (1.0).
    //   1.01171875 = 1 + 2^-7 + 2^-8 is the tie between 0x3F81 (odd) and
    //   1.015625   = 1 + 2^-6 (0x3F82, even)  -> rounds to even (1.015625).
    check(f32_to_bf16_rne(1.00390625f) == 0x3F80u, "bf16_rne tie -> even (1.0)");
    check(f32_to_bf16_rne(1.01171875f) == 0x3F82u, "bf16_rne tie -> even (1.015625)");
    // Non-ties: nearest
    check(f32_to_bf16_rne(1.001953125f) == 0x3F80u, "bf16_rne nearest down");
    check(f32_to_bf16_rne(1.005859375f) == 0x3F81u, "bf16_rne nearest up");
    // NaN -> canonical bf16 NaN (0x7FC0 = top 16 bits | quiet bit)
    uint16_t nan_bits = f32_to_bf16_rne(std::numeric_limits<float>::quiet_NaN());
    check(nan_bits == 0x7FC0u, "bf16_rne(NaN) canonical");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
static void test_rmsnorm() {
    section("RMSNorm bf16");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t rows = 4, dims = 32;
    const float eps = 1e-5f;

    std::vector<__hip_bfloat16> x(rows * dims), w(dims), y(rows * dims);
    std::vector<float> y_ref(rows * dims);
    std::vector<float> x_f(rows * dims), w_f(dims);
    for (int32_t i = 0; i < rows * dims; ++i) { x_f[i] = dist(rng); x[i].bits = f32_to_bf16_rne(x_f[i]); }
    for (int32_t i = 0; i < dims; ++i) { w_f[i] = dist(rng) * 0.5f + 1.0f; w[i].bits = f32_to_bf16_rne(w_f[i]); }

    // Reference (double accum, single bf16 cast). Inputs are the bf16-rounded
    // storage values (phase 16: the delivered test used the pre-rounding f32
    // samples here, which differs by ~1 bf16 ulp from what the kernel sees).
    for (int32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int32_t d = 0; d < dims; ++d) {
            float xv = bf16_to_f32(x[r * dims + d].bits);
            sq += static_cast<double>(xv) * xv;
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / dims) + eps);
        for (int32_t d = 0; d < dims; ++d) {
            y_ref[r * dims + d] = bf16_to_f32(f32_to_bf16_rne(
                bf16_to_f32(x[r * dims + d].bits) * rstd * bf16_to_f32(w[d].bits)));
        }
    }

    ElementwiseXpu mod;
    check(mod.rmsnorm_bf16(x.data(), w.data(), y.data(), rows, dims, eps, q_local, nullptr), "rmsnorm runs");
    float rl2 = rel_l2(y_ref.data(), to_f32(y).data(), rows * dims);
    std::printf("  relL2 vs reference = %.6f\n", rl2);
    check(rl2 < 1e-4f, "rmsnorm relL2 < 1e-4");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// QK RMSNorm + RoPE (split-half)
// ---------------------------------------------------------------------------
static void test_qk_rope() {
    section("QK RMSNorm + RoPE split-half");
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t S = 2, H = 2, D = 128, rot_dim = 96, half_rot = 48;
    const float eps = 1e-5f;

    std::vector<__hip_bfloat16> qkv(S * 3 * H * D), qkv_ref(S * 3 * H * D);
    std::vector<float> cos_tbl(S * half_rot), sin_tbl(S * half_rot);
    for (int32_t i = 0; i < S * 3 * H * D; ++i) qkv[i].bits = f32_to_bf16_rne(dist(rng));
    qkv_ref = qkv;
    for (int32_t s = 0; s < S; ++s)
        for (int32_t d = 0; d < half_rot; ++d) {
            cos_tbl[s * half_rot + d] = dist(rng) * 0.5f;
            sin_tbl[s * half_rot + d] = dist(rng) * 0.5f;
        }

    ElementwiseXpu mod;
    check(mod.qk_rmsnorm_rope(qkv.data(), S, H, D, rot_dim, cos_tbl.data(), sin_tbl.data(),
                              eps, q_local, nullptr), "qk_rmsnorm_rope runs");

    // Manual reference (split-half, bf16 RNE per product)
    for (int32_t s = 0; s < S; ++s) {
        __hip_bfloat16* row = qkv_ref.data() + static_cast<size_t>(s) * 3 * H * D;
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t qk = 0; qk < 2; ++qk) {
                __hip_bfloat16* hd = (qk == 0) ? (row + static_cast<size_t>(h) * D)
                                               : (row + static_cast<size_t>(H + h) * D);
                double sq = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32(hd[d].bits);
                    sq += static_cast<double>(v) * v;
                }
                float rstd = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                for (int32_t d = 0; d < D; ++d) {
                    hd[d].bits = f32_to_bf16_rne(bf16_to_f32(hd[d].bits) * rstd);
                }
                for (int32_t d = 0; d < half_rot; ++d) {
                    float x0 = bf16_to_f32(hd[d].bits);
                    float x1 = bf16_to_f32(hd[d + half_rot].bits);
                    float c = cos_tbl[s * half_rot + d];
                    float sn = sin_tbl[s * half_rot + d];
                    hd[d].bits = f32_to_bf16_rne(x0 * c - x1 * sn);
                    hd[d + half_rot].bits = f32_to_bf16_rne(x0 * sn + x1 * c);
                }
            }
        }
    }

    float md = max_abs_diff(
        to_f32(qkv).data(), to_f32(qkv_ref).data(),
        static_cast<size_t>(S * 3 * H * D));
    std::printf("  max abs diff vs reference = %.6e\n", md);
    check(md < 7e-5f, "qk_rope max abs diff < 7e-5");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------
static void test_swiglu() {
    section("SwiGLU bf16");
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t rows = 4, ffn = 32;

    std::vector<__hip_bfloat16> gate(rows * ffn), up(rows * ffn), out(rows * ffn);
    std::vector<float> out_ref(rows * ffn);
    std::vector<float> gate_f(rows * ffn), up_f(rows * ffn);
    for (int32_t i = 0; i < rows * ffn; ++i) { gate_f[i] = dist(rng); gate[i].bits = f32_to_bf16_rne(gate_f[i]); }
    for (int32_t i = 0; i < rows * ffn; ++i) { up_f[i] = dist(rng); up[i].bits = f32_to_bf16_rne(up_f[i]); }

    for (int32_t i = 0; i < rows * ffn; ++i) {
        float g = bf16_to_f32(gate[i].bits);
        float u = bf16_to_f32(up[i].bits);
        float silu = g / (1.0f + std::exp(-g));
        out_ref[i] = bf16_to_f32(f32_to_bf16_rne(silu * u));
    }

    ElementwiseXpu mod;
    check(mod.swiglu_bf16(gate.data(), up.data(), out.data(), rows, ffn, q_local, nullptr), "swiglu runs");
    float rl2 = rel_l2(out_ref.data(), to_f32(out).data(), rows * ffn);
    std::printf("  relL2 vs reference = %.6f\n", rl2);
    check(rl2 < 1e-4f, "swiglu relL2 < 1e-4");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Residual add / gated residual
// ---------------------------------------------------------------------------
static void test_residual() {
    section("Residual add / gated residual");
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t n = 1024;

    std::vector<__hip_bfloat16> x(n), delta(n), gate(n), value(n), out(n);
    std::vector<float> out_ref(n);
    std::vector<float> x_f(n), delta_f(n), gate_f(n), value_f(n);
    for (int64_t i = 0; i < n; ++i) {
        x_f[i] = dist(rng); delta_f[i] = dist(rng); gate_f[i] = dist(rng) * 0.5f; value_f[i] = dist(rng);
        x[i].bits = f32_to_bf16_rne(x_f[i]); delta[i].bits = f32_to_bf16_rne(delta_f[i]);
        gate[i].bits = f32_to_bf16_rne(gate_f[i]); value[i].bits = f32_to_bf16_rne(value_f[i]);
    }
    for (int64_t i = 0; i < n; ++i) {
        out_ref[i] = bf16_to_f32(f32_to_bf16_rne(
            bf16_to_f32(x[i].bits) + bf16_to_f32(delta[i].bits)));
    }

    ElementwiseXpu mod;
    check(mod.residual_add_bf16(x.data(), delta.data(), out.data(), n, q_local, nullptr), "residual_add runs");
    float md = max_abs_diff(out_ref.data(), to_f32(out).data(), n);
    std::printf("  residual_add max abs diff = %.6e\n", md);
    check(md < 2e-4f, "residual_add max abs diff < 2e-4");

    for (int64_t i = 0; i < n; ++i) {
        out_ref[i] = bf16_to_f32(f32_to_bf16_rne(
            bf16_to_f32(x[i].bits) + bf16_to_f32(gate[i].bits) * bf16_to_f32(value[i].bits)));
    }
    check(mod.gated_residual_bf16(x.data(), gate.data(), value.data(), out.data(), n, q_local, nullptr), "gated_residual runs");
    md = max_abs_diff(out_ref.data(), to_f32(out).data(), n);
    std::printf("  gated_residual max abs diff = %.6e\n", md);
    check(md < 2e-4f, "gated_residual max abs diff < 2e-4");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// bf16 GEMM (FP32 accum, fused bias, bf16 RNE out)
// ---------------------------------------------------------------------------
static void test_gemm() {
    section("bf16 GEMM FP32 accum + fused bias + bf16 RNE out");
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t M = 8, N = 16, K = 32;

    std::vector<__hip_bfloat16> A(M * K), W(N * K), C(M * N);
    std::vector<float> C_ref(M * N);
    std::vector<float> bias(N), bias_f(N);
    std::vector<float> A_f(M * K), W_f(N * K);
    for (int32_t i = 0; i < M * K; ++i) { A_f[i] = dist(rng); A[i].bits = f32_to_bf16_rne(A_f[i]); }
    for (int32_t i = 0; i < N * K; ++i) { W_f[i] = dist(rng); W[i].bits = f32_to_bf16_rne(W_f[i]); }
    for (int32_t i = 0; i < N; ++i) { bias_f[i] = dist(rng); bias[i] = bf16_to_f32(f32_to_bf16_rne(bias_f[i])); }

    // Reference: sequential K-order, f32, fused bias, single bf16 RNE cast
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k)
                acc += bf16_to_f32(A[m * K + k].bits) * bf16_to_f32(W[n * K + k].bits);
            acc += bias[n];
            C_ref[m * N + n] = bf16_to_f32(f32_to_bf16_rne(acc));
        }
    }

    ElementwiseXpu mod;
    // Sequential (k_split=false): bit-exact vs reference
    check(mod.gemm_bf16_f32acc_bias_bf16out(A.data(), W.data(), bias.data(), C.data(),
                                            M, N, K, false, 0, q_local, nullptr),
          "gemm sequential runs");
    float rl2 = rel_l2(C_ref.data(), to_f32(C).data(), M * N);
    std::printf("  sequential relL2 vs reference = %.6e\n", rl2);
    check(rl2 < 1e-6f, "gemm sequential relL2 ~0 (bit-exact)");

    // K-split: small relL2 (<=1 ulp differences)
    std::fill(C.begin(), C.end(), __hip_bfloat16(static_cast<uint16_t>(0)));
    check(mod.gemm_bf16_f32acc_bias_bf16out(A.data(), W.data(), bias.data(), C.data(),
                                            M, N, K, true, 8, q_local, nullptr),
          "gemm k-split runs");
    rl2 = rel_l2(C_ref.data(), to_f32(C).data(), M * N);
    std::printf("  k-split relL2 vs reference = %.6e\n", rl2);
    check(rl2 < 5e-4f, "gemm k-split relL2 < 5e-4");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_bf16_rne();
    test_rmsnorm();
    test_qk_rope();
    test_swiglu();
    test_residual();
    test_gemm();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
