// test_lora_upscale_kernels.cpp — host C++20 unit test driver for
// xpu-lora-upscale-sycl-kernels (LoRA fold + Stage C SYCL kernels).
// Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
//
// Original code, Apache-2.0, derivative of xuan's LoRA fold / 3D upscaler design.
//
// Safety rules: single kernel launch <= 98,304 work-items (rows_per_launch).
#include "../include/lora_fold_kernels.hpp"
#include "../include/upscaler_3d_kernels.hpp"
#include "../include/bf16_rne.hpp"
#include "../include/xpu_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace xpu_lora_fold_kernels;
using namespace xpu_upscaler_3d_kernels;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

static float rel_l2(const float* a, const float* b, size_t n) {
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sa += static_cast<double>(a[i]) * a[i];
        sb += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    }
    return sa > 0.0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
}

// ---------------------------------------------------------------------------
// bf16 RNE ties-to-even
// ---------------------------------------------------------------------------
static void test_bf16_rne() {
    section("bf16 RNE");
    // phase 19: the old expectations treated 0.5/1.5/2.5/3.5 as bf16 ties, but
    // they are exactly representable in bf16 (8-bit significand) — RNE must
    // return them unchanged. Real ties-to-even cases: 1+2^-8 (tie between 1.0
    // and 1+2^-7 -> even = 1.0) and 1+2^-7+2^-8 (tie between 1+2^-7 and
    // 1+2^-6 -> even = 1+2^-6); same convention as xpu-conditioning's test.
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(0.5f)) - 0.5f) < 1e-6f,
          "bf16_rne(0.5)==0.5 (exact)");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(1.5f)) - 1.5f) < 1e-6f,
          "bf16_rne(1.5)==1.5 (exact)");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(2.5f)) - 2.5f) < 1e-6f,
          "bf16_rne(2.5)==2.5 (exact)");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(3.5f)) - 3.5f) < 1e-6f,
          "bf16_rne(3.5)==3.5 (exact)");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(1.0f + 1.0f / 256.0f)) - 1.0f) < 1e-6f,
          "bf16_rne(1+2^-8)==1 (ties-to-even)");
    check(std::fabs(bf16_to_f32(f32_to_bf16_rne(1.0f + 1.0f / 128.0f + 1.0f / 256.0f)) -
                    (1.0f + 1.0f / 64.0f)) < 1e-6f,
          "bf16_rne(1+2^-7+2^-8)==1+2^-6 (ties-to-even)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Hadamard ConvRot round-trip (identity since T is self-inverse)
// ---------------------------------------------------------------------------
static void test_convrot_roundtrip() {
    section("Hadamard ConvRot round-trip");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t N = 4, K = 256;

    std::vector<float> x(N * K), x2(N * K);
    for (int32_t i = 0; i < N * K; ++i) x[i] = dist(rng);
    x2 = x;

    // Apply T twice -> should be identity (T·T = I).
    ref_hadamard_convrot_f32(x.data(), N, K, 256);
    ref_hadamard_convrot_f32(x.data(), N, K, 256);

    float md = 0.0f;
    for (int32_t i = 0; i < N * K; ++i) md = std::max(md, std::fabs(x[i] - x2[i]));
    std::printf("  ConvRot round-trip max abs diff = %.6e\n", md);
    check(md < 1e-5f, "ConvRot round-trip is identity");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// LoRA fold end-to-end vs CPU reference
// ---------------------------------------------------------------------------
static void test_lora_fold() {
    section("LoRA fold end-to-end");
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t N = 16, K = 64, rank = 8;
    const float alpha = 1.0f, strength = 1.0f;

    // Stored INT8 weight (rotated domain), per-row scale.
    std::vector<int8_t> qdata(N * K);
    std::vector<float> scale(N), w_rot_ref(N * K);
    for (int32_t n = 0; n < N; ++n) {
        scale[n] = 0.5f + 0.5f * dist(rng);
        float amax = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float v = dist(rng);
            w_rot_ref[n * K + k] = v;
            amax = std::max(amax, std::fabs(v));
        }
        float a_scale = (amax > 0.0f) ? (amax / 127.0f) : (1.0f / 127.0f);
        for (int32_t k = 0; k < K; ++k) {
            int32_t q = static_cast<int32_t>(
                std::min(std::max(std::nearbyint(w_rot_ref[n * K + k] / a_scale), -127.0f), 127.0f));
            qdata[n * K + k] = static_cast<int8_t>(q);
        }
        // Dequant back to get the stored rotated value (reference uses quantized).
        for (int32_t k = 0; k < K; ++k) {
            w_rot_ref[n * K + k] = static_cast<float>(qdata[n * K + k]) * scale[n];
        }
    }

    // LoRA delta (original domain): delta = (alpha/rank) * B @ A
    std::vector<__hip_bfloat16> lora_A(rank * K), lora_B(N * rank);
    std::vector<float> lora_A_f(rank * K), lora_B_f(N * rank);
    for (int32_t i = 0; i < rank * K; ++i) {
        lora_A_f[i] = dist(rng) * 0.1f; lora_A[i].bits = f32_to_bf16_rne(lora_A_f[i]);
    }
    for (int32_t i = 0; i < N * rank; ++i) {
        lora_B_f[i] = dist(rng) * 0.1f; lora_B[i].bits = f32_to_bf16_rne(lora_B_f[i]);
    }

    // SUT: fold_target_inplace.
    LoRALinearTarget tgt;
    tgt.model_prefix = "test";
    tgt.qdata_device = qdata.data();
    tgt.weight_scale_device = scale.data();
    tgt.N = N; tgt.K = K;
    // phase 19: ConvRot group must divide K (weight layout is 64 when K=64);
    // the old fixture asked for group=256 > K=64 which made the reference
    // rotate 256 elements per 64-element row -> heap corruption.
    tgt.convrot_group = 64;

    // Reference: unrotate w_rot -> add delta -> re-rotate -> quantize.
    std::vector<float> w_orig = w_rot_ref;
    ref_hadamard_convrot_f32(w_orig.data(), N, K, tgt.convrot_group);  // unrotate
    std::vector<float> delta(N * K, 0.0f);
    ref_gemm_delta_bf16(lora_A.data(), lora_B.data(), delta.data(),
                        N, K, rank, alpha / rank);
    ref_add_delta_inplace(w_orig.data(), delta.data(), N, K);
    ref_hadamard_convrot_f32(w_orig.data(), N, K, tgt.convrot_group);  // re-rotate
    std::vector<int8_t> q_ref(N * K);
    ref_quant_pack_int8(q_ref.data(), w_orig.data(), N, K);

    sycl::queue q_local;  // phase 17: queue& cannot bind to a temporary
    LoRAFolderKernels fold;
    bool ok = fold.fold_target_inplace(q_local, tgt, strength,
                                       lora_A.data(), lora_B.data(),
                                       rank, alpha, nullptr);
    check(ok, "fold_target_inplace runs");

    float md = 0.0f;
    for (int32_t i = 0; i < N * K; ++i) {
        md = std::max(md, std::fabs(static_cast<float>(qdata[i]) - static_cast<float>(q_ref[i])));
    }
    std::printf("  LoRA fold max abs diff (INT8) = %.6f\n", md);
    check(md <= 2.0f, "LoRA fold INT8 diff <= 2 (quant tolerance)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// strength == 0 short-circuits
// ---------------------------------------------------------------------------
static void test_strength_zero() {
    section("strength == 0 short-circuit");
    LoRALinearTarget tgt;
    tgt.qdata_device = nullptr;
    tgt.weight_scale_device = nullptr;
    tgt.N = 0; tgt.K = 0;

    sycl::queue q_local;  // phase 17
    LoRAFolderKernels fold;
    bool ok = fold.fold_target_inplace(q_local, tgt, 0.0f,
                                       nullptr, nullptr, 0, 1.0f, nullptr);
    check(ok, "strength==0 short-circuits (no crash, no null deref)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Stage C slab plan + upscale (shape checks only, synthetic weights)
// ---------------------------------------------------------------------------
static void test_stage_c() {
    section("Stage C 3D upscale");
    std::mt19937 rng(44);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t B = 1, C = 24, T = 31, H = 68, W = 120;  // 544p latent
    const int32_t H_out = 136, W_out = 240;  // 2x

    std::vector<float> input(B * C * T * H * W), output(B * 24 * T * H_out * W_out, 0.0f);
    for (auto& v : input) v = dist(rng);

    Upscaler3DConfig cfg;
    cfg.in_channels = C; cfg.out_channels = 24;
    cfg.model_channels = 24; cfg.emb_channels = 0;
    cfg.num_groups = 32;
    cfg.slab_frames = 16; cfg.norm_eps = 1e-5f;

    sycl::queue q_local;  // phase 17
    Upscaler3DKernels up;
    bool ok = up.upscale_gpu(q_local, input.data(), output.data(),
                             B, T, H, W, H_out, W_out, cfg,
                             /*scratch=*/nullptr, 0, nullptr);
    check(ok, "upscale_gpu runs");
    // Check output region [0,T) is non-zero (slabs written).
    float sum = 0.0f;
    for (int32_t t = 0; t < T; ++t)
        for (int32_t y = 0; y < H_out; ++y)
            for (int32_t x = 0; x < W_out; ++x) {
                size_t oidx = ((size_t)0 * 24 * T + t) * H_out * W_out + y * W_out + x;
                sum += std::fabs(output[oidx]);
            }
    std::printf("  Stage C output abs sum over full clip = %.6f\n", sum);
    check(sum > 0.0f, "Stage C produces non-zero output");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Slab plan correctness
// ---------------------------------------------------------------------------
static void test_slab_plan() {
    section("Temporal slab plan");
    auto slabs = plan_temporal_slabs(124, 1, 16);
    bool ok = !slabs.empty();
    // Check slabs cover [0, 124) without gaps in output range.
    int32_t prev_t1 = 0;
    for (const auto& s : slabs) {
        ok &= (s[0] == prev_t1);  // contiguous output
        prev_t1 = s[1];
        // halo: a <= t0, b >= t1
        ok &= (s[2] <= s[0] && s[3] >= s[1]);
    }
    ok &= (prev_t1 == 124);
    check(ok, "slab plan covers [0,T) contiguously with halo");
    std::printf("  num slabs = %zu\n", slabs.size());
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_bf16_rne();
    test_convrot_roundtrip();
    test_lora_fold();
    test_strength_zero();
    test_slab_plan();
    test_stage_c();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
