// test_xmx_kernels.cpp — host C++20 unit test driver for xpu-xmx-kernels.
// Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
//
// Original code, Apache-2.0, derivative of xuan TE/VAE/attention designs.
//
// Safety rules: single kernel launch <= 98,304 work-items (rows_per_launch).
#include "../include/xmx_kernels.hpp"
#include "../include/xmx_compat.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace xpu_xmx;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

static sycl::queue q_local;  // host reference path: queue argument unused
static std::vector<float> to_f32(const std::vector<__hip_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i].bits);
    return out;
}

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

// ---------------------------------------------------------------------------
// bf16 RNE ties-to-even
// ---------------------------------------------------------------------------
static void test_bf16_rne() {
    section("bf16 RNE");
    // 0.5 / 1.5 / 2.5 / 3.5 are exactly representable in bf16 (round-trip).
    // Ties-to-even is exercised at the bf16 ulp boundary near 1.0 (ulp 2^-7):
    // 1+2^-8 -> 0x3F80 (even), 1+2^-7+2^-8 -> 0x3F82 (even).
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(0.5f)) - 0.5f) < 1e-6f,
          "bf16_rne(0.5)==0.5 exact");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(1.5f)) - 1.5f) < 1e-6f,
          "bf16_rne(1.5)==1.5 exact");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(2.5f)) - 2.5f) < 1e-6f,
          "bf16_rne(2.5)==2.5 exact");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(3.5f)) - 3.5f) < 1e-6f,
          "bf16_rne(3.5)==3.5 exact");
    check(f32_to_bf16_rne(1.00390625f) == 0x3F80u, "bf16_rne tie -> even (1.0)");
    check(f32_to_bf16_rne(1.01171875f) == 0x3F82u, "bf16_rne tie -> even (1.015625)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// conv3d reference comparison
// ---------------------------------------------------------------------------
static void test_conv3d() {
    section("conv3d bf16");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t N = 1, C = 4, T = 4, H = 4, W = 4;
    const int32_t Cout = 2, Kt = 2, Kh = 2, Kw = 2;
    std::vector<__hip_bfloat16> input(N * C * T * H * W), weight(Cout * C * Kt * Kh * Kw);
    std::vector<__hip_bfloat16> bias(Cout);
    std::vector<float> input_f(N * C * T * H * W), weight_f(Cout * C * Kt * Kh * Kw);
    std::vector<float> bias_f(Cout);
    for (size_t i = 0; i < input.size(); ++i) {
        input_f[i] = dist(rng); input[i].bits = f32_to_bf16_rne(input_f[i]);
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        weight_f[i] = dist(rng); weight[i].bits = f32_to_bf16_rne(weight_f[i]);
    }
    for (int32_t i = 0; i < Cout; ++i) {
        bias_f[i] = dist(rng); bias[i].bits = f32_to_bf16_rne(bias_f[i]);
    }

    XmxKernels kerns(XmxConfig{});
    int32_t oT = 0, oH = 0, oW = 0;
    std::vector<__hip_bfloat16> output(N * Cout * 64);  // over-allocate
    bool ok = kerns.conv3d_bf16(input.data(), N, C, T, H, W,
                                weight.data(), Cout, Kt, Kh, Kw,
                                bias.data(), output.data(), oT, oH, oW,
                                q_local, nullptr);
    check(ok && oT > 0 && oH > 0 && oW > 0, "conv3d_bf16 runs");

    // Reference
    std::vector<float> out_ref(N * Cout * oT * oH * oW, 0.0f);
    const int32_t in_plane = H * W, in_vol = T * in_plane;
    const int32_t out_plane = oH * oW, out_vol = oT * out_plane;
    const int32_t kv = Kt * Kh * Kw;
    for (int32_t n = 0; n < N; ++n)
        for (int32_t oc = 0; oc < Cout; ++oc)
            for (int32_t t = 0; t < oT; ++t)
                for (int32_t y = 0; y < oH; ++y)
                    for (int32_t x = 0; x < oW; ++x) {
                        float acc = bf16_to_f32(bias[oc].bits);
                        for (int32_t ic = 0; ic < C; ++ic)
                            for (int32_t kt = 0; kt < Kt; ++kt)
                                for (int32_t kh = 0; kh < Kh; ++kh)
                                    for (int32_t kw = 0; kw < Kw; ++kw) {
                                        const size_t iidx =
                                            ((size_t)n * C + ic) * in_vol +
                                            (t + kt) * in_plane + (y + kh) * W + (x + kw);
                                        const size_t widx =
                                            ((size_t)oc * C + ic) * kv + kt * Kh * Kw + kh * Kw + kw;
                                        acc += bf16_to_f32(input[iidx].bits) *
                                               bf16_to_f32(weight[widx].bits);
                                    }
                        const size_t oidx =
                            ((size_t)n * Cout + oc) * out_vol + t * out_plane + y * oW + x;
                        out_ref[oidx] = bf16_to_f32(f32_to_bf16_rne(acc));
                    }
    float rl2 = rel_l2(out_ref.data(), to_f32(output).data(),
                       static_cast<size_t>(N) * Cout * out_vol);
    std::printf("  conv3d relL2 = %.6f\n", rl2);
    check(rl2 < 1e-3f, "conv3d relL2 < 1e-3");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// conv1d reference comparison
// ---------------------------------------------------------------------------
static void test_conv1d() {
    section("conv1d bf16");
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t N = 1, C = 4, L = 16, Cout = 2, Kw = 3;
    std::vector<__hip_bfloat16> input(N * C * L), weight(Cout * C * Kw);
    std::vector<__hip_bfloat16> bias(Cout);
    std::vector<float> input_f(N * C * L), weight_f(Cout * C * Kw), bias_f(Cout);
    for (size_t i = 0; i < input.size(); ++i) {
        input_f[i] = dist(rng); input[i].bits = f32_to_bf16_rne(input_f[i]);
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        weight_f[i] = dist(rng); weight[i].bits = f32_to_bf16_rne(weight_f[i]);
    }
    for (int32_t i = 0; i < Cout; ++i) {
        bias_f[i] = dist(rng); bias[i].bits = f32_to_bf16_rne(bias_f[i]);
    }

    XmxKernels kerns(XmxConfig{});
    int32_t oL = 0;
    std::vector<__hip_bfloat16> output(N * Cout * 32);
    bool ok = kerns.conv1d_bf16(input.data(), N, C, L,
                                weight.data(), Cout, Kw,
                                bias.data(), output.data(), oL,
                                q_local, nullptr);
    check(ok && oL == L - Kw + 1, "conv1d_bf16 runs");

    std::vector<float> out_ref(N * Cout * oL, 0.0f);
    for (int32_t n = 0; n < N; ++n)
        for (int32_t oc = 0; oc < Cout; ++oc)
            for (int32_t l = 0; l < oL; ++l) {
                float acc = bf16_to_f32(bias[oc].bits);
                for (int32_t ic = 0; ic < C; ++ic)
                    for (int32_t k = 0; k < Kw; ++k) {
                        const size_t iidx = (size_t)n * C * L + ic * L + l + k;
                        const size_t widx = (size_t)oc * C * Kw + ic * Kw + k;
                        acc += bf16_to_f32(input[iidx].bits) *
                               bf16_to_f32(weight[widx].bits);
                    }
                out_ref[(size_t)n * Cout * oL + oc * oL + l] =
                    bf16_to_f32(f32_to_bf16_rne(acc));
            }
    float rl2 = rel_l2(out_ref.data(), to_f32(output).data(),
                       static_cast<size_t>(N) * Cout * oL);
    std::printf("  conv1d relL2 = %.6f\n", rl2);
    check(rl2 < 1e-3f, "conv1d relL2 < 1e-3");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// gemm_int8_bf16_out reference comparison
// ---------------------------------------------------------------------------
static void test_gemm_int8_bf16_out() {
    section("gemm_int8_bf16_out (int8 act x int8 weight)");
    std::mt19937 rng(45);
    std::uniform_int_distribution<int8_t> dist_i8(-127, 127);
    std::uniform_real_distribution<float> dist_f(0.1f, 2.0f);
    const int32_t M = 4, N = 6, K = 8;
    std::vector<int8_t> act(M * K), w(N * K);
    std::vector<float> a_scale(M), w_scale(N);
    std::vector<__hip_bfloat16> bias(N), out(M * N), out_ref(M * N);
    std::vector<float> out_ref_f(M * N);
    for (size_t i = 0; i < act.size(); ++i) act[i] = dist_i8(rng);
    for (size_t i = 0; i < w.size(); ++i) w[i] = dist_i8(rng);
    for (int32_t i = 0; i < M; ++i) a_scale[i] = dist_f(rng);
    for (int32_t i = 0; i < N; ++i) w_scale[i] = dist_f(rng);
    for (int32_t i = 0; i < N; ++i) bias[i].bits = f32_to_bf16_rne(dist_f(rng) * 0.1f);

    // Reference
    for (int32_t m = 0; m < M; ++m) {
        float a_mul = a_scale[m];
        for (int32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<float>(act[static_cast<size_t>(m) * K + k]) *
                       static_cast<float>(w[static_cast<size_t>(n) * K + k]);
            }
            acc *= a_mul * w_scale[n];
            acc += bf16_to_f32(bias[n].bits);
            out_ref_f[static_cast<size_t>(m) * N + n] =
                bf16_to_f32(f32_to_bf16(acc));
        }
    }
    for (size_t i = 0; i < out_ref_f.size(); ++i)
        out_ref[i].bits = f32_to_bf16_rne(out_ref_f[i]);

    XmxKernels kerns(XmxConfig{});
    bool ok = kerns.gemm_int8_bf16_out(
        act.data(), M, K, a_scale.data(),
        w.data(), w_scale.data(),
        bias.data(), out.data(), N,
        q_local, nullptr);
    check(ok, "gemm_int8_bf16_out runs");
    float rl2 = rel_l2(to_f32(out_ref).data(), to_f32(out).data(),
                       static_cast<size_t>(M) * N);
    std::printf("  gemm_int8_bf16_out relL2 = %.6f\n", rl2);
    check(rl2 < 1e-3f, "gemm_int8_bf16_out relL2 < 1e-3");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// snake reference comparison
// ---------------------------------------------------------------------------
static void test_snake() {
    section("snake bf16");
    std::mt19937 rng(44);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t n = 256;
    std::vector<__hip_bfloat16> input(n), output(n), out_ref(n);
    std::vector<float> input_f(n);
    float alpha = 2.0f;
    for (int64_t i = 0; i < n; ++i) {
        input_f[i] = dist(rng); input[i].bits = f32_to_bf16_rne(input_f[i]);
        out_ref[i].bits = f32_to_bf16_rne(bf16_to_f32(input[i].bits) +
            (1.0f / alpha) * std::sin(alpha * bf16_to_f32(input[i].bits)));
    }
    XmxKernels kerns(XmxConfig{});
    bool ok = kerns.snake_bf16(input.data(), output.data(), n, alpha,
                               q_local, nullptr);
    check(ok, "snake_bf16 runs");
    float rl2 = rel_l2(to_f32(out_ref).data(), to_f32(output).data(), n);
    std::printf("  snake relL2 = %.6f\n", rl2);
    check(rl2 < 1e-3f, "snake relL2 < 1e-3");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_bf16_rne();
    test_conv3d();
    test_conv1d();
    test_gemm_int8_bf16_out();
    test_snake();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
