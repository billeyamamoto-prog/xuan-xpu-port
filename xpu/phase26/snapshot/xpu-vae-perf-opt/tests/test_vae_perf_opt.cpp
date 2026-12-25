// test_vae_perf_opt.cpp — host C++20 unit test driver for xpu-vae-perf-opt.
//
// Focus: config validation, workspace bounds computation, bf16 conversion,
// conv3d/conv1d/attention/RVQ reference correctness (hand-computed cases),
// fast-path disabled fallback behavior. Compiles with g++ -std=c++20; no GPU.
// Device-only behavior (oneDNN/XMX kernels, work-item caps in flight, USM
// checks against a live queue) needs B70 + DPC++ and is NOT covered here —
// see NOTES-IMPL.md for the device runbook.
//
// Original code, Apache-2.0. NOT compiled here (no compiler / B70).
#include "../include/vae_perf_opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

using namespace xpu_vae_perf_opt;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

static __hip_bfloat16 bf(float v) { return __hip_bfloat16(f32_to_bf16_rne(v)); }
static float fb(const __hip_bfloat16& b) { return bf16_to_f32(b.bits); }

// ---------------------------------------------------------------------------
// 1. Config validation
// ---------------------------------------------------------------------------
static void test_config() {
    section("VaePerfOptConfig validation");
    std::string err;
    VaePerfOptXpu opt;

    // FP32: fast path disabled
    // phase 22 test fix: the header's default precision is BF16 (README
    // config table: precision default BF16), so a default-constructed config
    // has the fast path ENABLED. The prototype test called the default config
    // "FP32" and expected it disabled. Set FP32 explicitly.
    {
        VaePerfOptConfig c;
        bool ok = opt.configure(c, &err);
        check(ok && err.empty(), "default config OK");
        check(c.precision == VaePrecision::BF16,
              "default precision is BF16 (README config table)");
        c.precision = VaePrecision::FP32;
        ok = opt.configure(c, &err);
        check(ok && err.empty(), "FP32 config OK");
        check(!opt.fast_path_enabled(), "FP32 => fast path disabled");
    }

    // BF16 enabled
    {
        VaePerfOptConfig c;
        c.precision = VaePrecision::BF16;
        c.use_xmx_conv3d = true;
        bool ok = opt.configure(c, &err);
        check(ok && err.empty(), "BF16 config OK");
        check(opt.fast_path_enabled(), "BF16+conv3d => fast path enabled");
    }

    // F16 accepted by configure (config is still accepted), but phase 24
    // makes the F16 fast path fail-closed: is_fast_path_enabled() is false.
    {
        VaePerfOptConfig c;
        c.precision = VaePrecision::F16;
        check(opt.configure(c, &err), "F16 config OK");
        check(!opt.fast_path_enabled(),
              "F16 => fast path disabled (fail-closed, phase 24)");
    }

    // max_batch_items bounds
    {
        VaePerfOptConfig c;
        c.precision = VaePrecision::BF16;
        c.max_batch_items = 0;
        check(!opt.configure(c, &err) && !err.empty(), "max_batch_items=0 rejected");
    }
    {
        VaePerfOptConfig c;
        c.precision = VaePrecision::BF16;
        c.max_batch_items = 100000;
        check(!opt.configure(c, &err) && !err.empty(), "max_batch_items=100000 rejected");
    }
    {
        VaePerfOptConfig c;
        c.precision = VaePrecision::BF16;
        c.max_batch_items = 98304;
        check(opt.configure(c, &err), "max_batch_items=98304 accepted");
    }

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. Workspace bounds
// ---------------------------------------------------------------------------
static void test_workspace_bytes() {
    section("workspace bounds");
    // conv3d: N=1,C=24,T=31,H=128,W=224,Cout=24,Kt=3,Kh=3,Kw=3
    size_t wb = VaePerfOptXpu::conv3d_workspace_bytes(1, 24, 31, 128, 224, 24, 3, 3, 3);
    check(wb > 0, "conv3d workspace > 0");
    check(wb % 256 == 0, "conv3d workspace 256-aligned");

    size_t wb0 = VaePerfOptXpu::conv3d_workspace_bytes(1, 24, 2, 4, 4, 24, 3, 3, 3);
    check(wb0 == 0, "conv3d invalid out dims => 0");
    check(VaePerfOptXpu::conv3d_workspace_bytes(0, 24, 8, 8, 8, 24, 3, 3, 3) == 0,
          "conv3d N=0 => 0");

    // conv1d / conv_transpose1d / linear / swiglu
    check(VaePerfOptXpu::conv1d_workspace_bytes(1, 32, 400, 32, 3) > 0,
          "conv1d workspace > 0");
    check(VaePerfOptXpu::conv1d_workspace_bytes(1, 32, 2, 32, 3) == 0,
          "conv1d Kw > L => 0");
    check(VaePerfOptXpu::conv_transpose1d_workspace_bytes(1, 32, 200, 32, 3) > 0,
          "convT1d workspace > 0");
    check(VaePerfOptXpu::conv_transpose1d_workspace_bytes(1, 32, 0, 32, 3) == 0,
          "convT1d L=0 => 0");
    check(VaePerfOptXpu::linear_workspace_bytes(1024, 24, 512) > 0,
          "linear workspace > 0");
    check(VaePerfOptXpu::linear_workspace_bytes(0, 24, 512) == 0, "linear M=0 => 0");
    check(VaePerfOptXpu::swiglu_workspace_bytes(4096, 128, 512) > 0,
          "swiglu workspace > 0");
    check(VaePerfOptXpu::swiglu_workspace_bytes(0, 128, 512) == 0, "swiglu seq=0 => 0");
    check(VaePerfOptXpu::swiglu_workspace_bytes(16, 128, 512) <
          VaePerfOptXpu::swiglu_workspace_bytes(4096, 128, 512),
          "swiglu workspace scales with seq (capped at 512 rows)");

    // attention
    size_t ab = VaePerfOptXpu::attention_workspace_bytes(590, 590, 32, 128);
    check(ab > 0, "attention workspace > 0");
    check(ab % 256 == 0, "attention workspace 256-aligned");
    check(VaePerfOptXpu::attention_workspace_bytes(0, 590, 32, 128) == 0,
          "attention Sq=0 => 0");
    // video decoder shape: workspace must stay independent of Sq/Sk (tiled)
    size_t ab_big = VaePerfOptXpu::attention_workspace_bytes(37740, 37740, 32, 128);
    check(ab_big == VaePerfOptXpu::attention_workspace_bytes(1024, 1024, 32, 128),
          "attention workspace tile-bounded (independent of Sq/Sk)");

    // rvq
    size_t rb = VaePerfOptXpu::rvq_workspace_bytes(4, 2048, 400, 4, 1024, 512);
    check(rb > 0, "rvq workspace > 0");
    check(VaePerfOptXpu::rvq_workspace_bytes(4, 2048, 400, 4, 1024, 511) > 0,
          "rvq dim mismatch still budgets (validated at call time)");

    std::printf("  conv3d ws=%zu  attn ws=%zu  rvq ws=%zu\n", wb, ab, rb);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. bf16 conversion
// ---------------------------------------------------------------------------
static void test_bf16_conversion() {
    section("bf16 conversion");
    // Known values: 1.0f -> bf16 bits 0x3F80; 0.0f -> 0; -1.0f -> 0xBF80
    uint16_t b1 = f32_to_bf16_rne(1.0f);
    uint16_t b2 = f32_to_bf16_rne(0.0f);
    uint16_t b3 = f32_to_bf16_rne(-1.0f);
    check(b1 == 0x3F80u, "1.0f -> bf16 0x3F80");
    check(b2 == 0x0000u, "0.0f -> bf16 0x0000");
    check(b3 == 0xBF80u, "-1.0f -> bf16 0xBF80");

    // RNE ties-to-even: 1.00390625 is exactly halfway between 0x3F80 (even)
    // and 0x3F81 (odd) -> 0x3F80; 1.01171875 is halfway between 0x3F81 (odd)
    // and 0x3F82 (even) -> 0x3F82.
    check(f32_to_bf16_rne(1.00390625f) == 0x3F80u, "RNE tie -> even 0x3F80");
    check(f32_to_bf16_rne(1.01171875f) == 0x3F82u, "RNE tie -> even 0x3F82");
    // Non-tie: 1.0224609375 (= 1 + 5.75/256) is closer to 0x3F83 -> 0x3F83.
    check(f32_to_bf16_rne(1.0224609375f) == 0x3F83u, "RNE non-tie -> 0x3F83");

    // round-trip
    check(bf16_to_f32(b1) == 1.0f, "bf16 0x3F80 -> 1.0f");
    check(bf16_to_f32(b3) == -1.0f, "bf16 0xBF80 -> -1.0f");

    // relL2 of identical buffers = 0
    __hip_bfloat16 buf[4] = {__hip_bfloat16(static_cast<uint16_t>(0x3F80u)), __hip_bfloat16(static_cast<uint16_t>(0x4000u)),
                             __hip_bfloat16(static_cast<uint16_t>(0x0000u)), __hip_bfloat16(static_cast<uint16_t>(0xBF80u))};
    check(rel_l2_bf16(buf, buf, 4) == 0.0f, "relL2 identical = 0");

    // relL2 of different buffers > 0
    __hip_bfloat16 buf2[4] = {__hip_bfloat16(static_cast<uint16_t>(0x3F80u)), __hip_bfloat16(static_cast<uint16_t>(0x4001u)),
                              __hip_bfloat16(static_cast<uint16_t>(0x0000u)), __hip_bfloat16(static_cast<uint16_t>(0xBF80u))};
    check(rel_l2_bf16(buf, buf2, 4) > 0.0f, "relL2 different > 0");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. Reference conv3d correctness (small)
// ---------------------------------------------------------------------------
static void test_ref_conv3d() {
    section("ref_conv3d correctness");
    // 1x1x3x2x2 input, 2x1x1x1x1 weight (identity-ish), bias 0
    __hip_bfloat16 in[12];
    __hip_bfloat16 w[2];
    __hip_bfloat16 bias[2];
    // phase 22 test fix: Cout=2 -> output [N,Cout,T,H,W] = 1x2x3x2x2 = 24
    // elements; the prototype declared out[12] and wrote 24 (stack-buffer
    // overflow -> "stack smashing detected" at exit, found with ASAN).
    __hip_bfloat16 out[24];
    for (int i = 0; i < 12; ++i) in[i] = bf(static_cast<float>(i + 1));
    w[0] = bf(1.0f);
    w[1] = bf(0.0f);
    bias[0] = bf(0.0f);
    bias[1] = bf(0.0f);

    int32_t oT = 0, oH = 0, oW = 0;
    ref_conv3d_bf16(in, 1, 1, 3, 2, 2, w, 2, 1, 1, 1, bias, out, oT, oH, oW);
    check(oT == 3 && oH == 2 && oW == 2, "conv3d out dims 3x2x2");
    // channel 0 = input (weight 1.0), channel 1 = 0 (weight 0)
    check(fb(out[0]) == 1.0f, "conv3d ch0 = in");
    check(fb(out[12]) == 0.0f, "conv3d ch1 = 0");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// Multi-input-channel case: catches weight-indexing bugs across C.
static void test_ref_conv3d_multi_ic() {
    section("ref_conv3d multi-input-channel");
    // N=1, C=2, T=1, H=1, W=2; in[ic0]=[3,5], in[ic1]=[4,6]
    __hip_bfloat16 in[4] = {bf(3.0f), bf(5.0f), bf(4.0f), bf(6.0f)};
    // Cout=1, C=2, Kt=Kh=Kw=1; weight [oc0,ic0]=1, [oc0,ic1]=2
    __hip_bfloat16 w[2] = {bf(1.0f), bf(2.0f)};
    __hip_bfloat16 bias[1] = {bf(0.0f)};
    __hip_bfloat16 out[2];
    int32_t oT = 0, oH = 0, oW = 0;
    ref_conv3d_bf16(in, 1, 2, 1, 1, 2, w, 1, 1, 1, 1, bias, out, oT, oH, oW);
    check(oT == 1 && oH == 1 && oW == 2, "conv3d multi-ic out dims 1x1x2");
    check(fb(out[0]) == 11.0f, "conv3d multi-ic w0[0] = 3*1+4*2 = 11");
    check(fb(out[1]) == 17.0f, "conv3d multi-ic w0[1] = 5*1+6*2 = 17");

    // 3-tap temporal kernel: T=3, Kt=3, H=W=1, C=1 -> out_T=1, causal front sum
    __hip_bfloat16 in2[3] = {bf(1.0f), bf(2.0f), bf(3.0f)};
    __hip_bfloat16 w2[3] = {bf(1.0f), bf(1.0f), bf(1.0f)};
    __hip_bfloat16 bias2[1] = {bf(0.0f)};
    __hip_bfloat16 out2[1];
    int32_t oT2 = 0, oH2 = 0, oW2 = 0;
    ref_conv3d_bf16(in2, 1, 1, 3, 1, 1, w2, 1, 3, 1, 1, bias2, out2, oT2, oH2, oW2);
    check(oT2 == 1, "conv3d Kt=3 out_T=1");
    check(fb(out2[0]) == 6.0f, "conv3d Kt=3 sum = 1+2+3");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. Reference conv1d correctness
// ---------------------------------------------------------------------------
static void test_ref_conv1d() {
    section("ref_conv1d correctness");
    __hip_bfloat16 in[6];   // 1x2x3
    __hip_bfloat16 w[4];    // 2x2x1
    __hip_bfloat16 bias[2];
    // phase 22 test fix: out_L = L - Kw + 1 = 3 - 1 + 1 = 3, so the output is
    // 1x2x3 = 6 elements [n][oc][l].  The prototype allocated out[4] (1x2x2)
    // and expected oL == 2 — an out-of-bounds write of 2 elements (the run
    // ended with "stack smashing detected") plus a wrong length check.
    __hip_bfloat16 out[6];  // 1x2x3
    for (int i = 0; i < 6; ++i) in[i] = bf(static_cast<float>(i + 1));
    w[0] = bf(1.0f); w[1] = bf(0.0f);
    w[2] = bf(0.0f); w[3] = bf(1.0f);
    bias[0] = bf(0.0f);
    bias[1] = bf(0.0f);

    int32_t oL = 0;
    ref_conv1d_bf16(in, 1, 2, 3, w, 2, 1, bias, out, oL);
    check(oL == 3, "conv1d out length 3 (L - Kw + 1)");
    // layout [n][oc][l]: oc0 = in[ic0] = [1,2,3], oc1 = in[ic1] = [4,5,6]
    check(fb(out[0]) == 1.0f, "conv1d oc0 l0 = 1");
    check(fb(out[1]) == 2.0f, "conv1d oc0 l1 = 2");
    check(fb(out[2]) == 3.0f, "conv1d oc0 l2 = 3");
    check(fb(out[3]) == 4.0f, "conv1d oc1 l0 = 4");
    check(fb(out[4]) == 5.0f, "conv1d oc1 l1 = 5");
    check(fb(out[5]) == 6.0f, "conv1d oc1 l2 = 6");

    // multi-ic + bias: C=2, L=2, Kw=1, w=[1,2], bias=[10] -> [21, 27]
    __hip_bfloat16 in2[4] = {bf(3.0f), bf(5.0f), bf(4.0f), bf(6.0f)};
    __hip_bfloat16 w2[2] = {bf(1.0f), bf(2.0f)};
    __hip_bfloat16 bias2[1] = {bf(10.0f)};
    __hip_bfloat16 out2[2];
    int32_t oL2 = 0;
    ref_conv1d_bf16(in2, 1, 2, 2, w2, 1, 1, bias2, out2, oL2);
    check(oL2 == 2 && fb(out2[0]) == 21.0f && fb(out2[1]) == 27.0f,
          "conv1d multi-ic+bias = [21, 27]");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 6. Reference attention correctness (tiny, hand-computed)
// ---------------------------------------------------------------------------
static void test_ref_attention() {
    section("ref_attention correctness");
    // H=1, D=1, Sq=2, Sk=3; scale=1.
    // Q=[1,2], K=[3,4,5], V=[5,6,7].
    // Row i: p_j = exp(q_i*k_j - m_i)/l; out_i = sum p_j * v_j.
    const int32_t H = 1, D = 1, Sq = 2, Sk = 3;
    __hip_bfloat16 Q[Sq] = {bf(1.0f), bf(2.0f)};
    __hip_bfloat16 K[Sk] = {bf(3.0f), bf(4.0f), bf(5.0f)};
    __hip_bfloat16 V[Sk] = {bf(5.0f), bf(6.0f), bf(7.0f)};
    __hip_bfloat16 out[Sq];

    ref_attention_bf16(Q, K, V, out, Sq, Sk, H, D, 1.0f);

    for (int32_t i = 0; i < Sq; ++i) {
        float scores[3];
        float m = -1e30f;
        for (int32_t j = 0; j < Sk; ++j) {
            scores[j] = fb(Q[i]) * fb(K[j]);
            m = std::max(m, scores[j]);
        }
        float l = 0.0f, acc = 0.0f;
        for (int32_t j = 0; j < Sk; ++j) {
            float p = std::exp(scores[j] - m);
            l += p;
            acc += p * fb(V[j]);
        }
        float expect = acc / l;
        float got = fb(out[i]);
        float denom = (std::fabs(expect) > 1.0f) ? std::fabs(expect) : 1.0f;
        check(std::fabs(got - expect) / denom < 2e-2f, "attention row matches oracle");
    }

    // Single key: softmax over one element = 1 -> out == V[0] exactly.
    __hip_bfloat16 out1[Sq];
    ref_attention_bf16(Q, K, V, out1, Sq, 1, H, D, 1.0f);
    check(fb(out1[0]) == 5.0f && fb(out1[1]) == 5.0f, "attention Sk=1 out == V0");

    // Causal: row 0 sees only key 0 -> out[0] == V[0]; row 1 sees keys 0,1.
    __hip_bfloat16 outc[Sq];
    ref_attention_bf16(Q, K, V, outc, Sq, Sk, H, D, 1.0f, /*causal=*/true);
    check(fb(outc[0]) == 5.0f, "attention causal row0 == V0");
    float s0 = fb(Q[1]) * fb(K[0]), s1 = fb(Q[1]) * fb(K[1]);
    // phase 22 test fix: the softmax weights are p_j = exp(s_j - max(s0, s1));
    // the prototype hard-coded p0 = 1.0f (only correct if s0 is the max), so
    // the causal row-1 oracle was wrong whenever s1 > s0 (here 8 > 6).
    float smax = std::max(s0, s1);
    float p0 = std::exp(s0 - smax), p1 = std::exp(s1 - smax);
    float expect1 = (p0 * fb(V[0]) + p1 * fb(V[1])) / (p0 + p1);
    check(std::fabs(fb(outc[1]) - expect1) / expect1 < 2e-2f,
          "attention causal row1 matches oracle");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 7. Reference RVQ correctness (tiny)
// ---------------------------------------------------------------------------
static void test_ref_rvq() {
    section("ref_rvq_quantize_bf16");
    // phase 22 test rewrite: the prototype test assumed a single SHARED
    // codebook and a [B, Ta, latent_dim] (time-major) layout.  The documented
    // API (vae_perf_opt.hpp: quant_in/quant_out [B, latent_dim, Ta], codebook
    // [num_quantizers, codebook_size, codebook_dim]; codes [B, num_quantizers,
    // Ta]), the device kernel and the existing xpu-audio-vae-encode
    // launch_quantizer_rvq all use a PER-QUANTIZER codebook and channel-major
    // ([c][t], channel stride Ta) layout.  The expectations below follow that
    // contract (and the cb2[4] buffer that was too small — the ref reads
    // num_quantizers*codebook_size*codebook_dim = 8 entries).
    // B=1, latent_dim=4, Ta=1, num_quantizers=2, codebook_size=2, codebook_dim=2
    __hip_bfloat16 qin[4];   // [1,4,1]
    __hip_bfloat16 cb[8];    // [2,2,2]
    int32_t codes[2];
    __hip_bfloat16 qout[4];
    // qin[0,0,:,0] = [1,2,3,4]
    qin[0] = bf(1.0f);
    qin[1] = bf(2.0f);
    qin[2] = bf(3.0f);
    qin[3] = bf(4.0f);
    // per-quantizer codebook: q0 = [[1,2],[3,4]], q1 = [[5,6],[3,4]]
    // (q1's k1 == the q1 input [3,4] so the k=1 branch is exercised).
    cb[0] = bf(1.0f); cb[1] = bf(2.0f); cb[2] = bf(3.0f); cb[3] = bf(4.0f);
    cb[4] = bf(5.0f); cb[5] = bf(6.0f); cb[6] = bf(3.0f); cb[7] = bf(4.0f);

    ref_rvq_quantize_bf16(qin, cb, codes, qout, 1, 4, 1, 2, 2, 2);
    // q0 input [1,2] -> q0 k0=[1,2] (dist 0) -> k=0, dequant [1,2]
    // q1 input [3,4] -> q1 k1=[3,4] (dist 0) -> k=1, dequant [3,4]
    check(codes[0] == 0, "rvq q0 -> k=0");
    check(codes[1] == 1, "rvq q1 -> k=1");
    check(fb(qout[0]) == 1.0f, "rvq out[0]=1");
    check(fb(qout[1]) == 2.0f, "rvq out[1]=2");
    check(fb(qout[2]) == 3.0f, "rvq out[2]=3");
    check(fb(qout[3]) == 4.0f, "rvq out[3]=4");

    // Ta=2 layout check: quantizer q owns channels [q*cd, (q+1)*cd), strided
    // by Ta across time (element index = c*Ta + t).
    __hip_bfloat16 qin2[8];  // B=1, latent_dim=4, Ta=2
    for (int i = 0; i < 8; ++i) qin2[i] = bf(0.0f);
    // q0 channels 0,1: t0 -> [1,1], t1 -> [2,2]  (c0t0=idx0, c1t0=idx2,
    // c0t1=idx1, c1t1=idx3)
    qin2[0] = bf(1.0f); qin2[2] = bf(1.0f);
    qin2[1] = bf(2.0f); qin2[3] = bf(2.0f);
    // q1 channels 2,3 stay zero.
    // per-quantizer codebook [2,2,2]: q0 = q1 = [[1,1],[2,2]]
    __hip_bfloat16 cb2[8] = {bf(1.0f), bf(1.0f), bf(2.0f), bf(2.0f),
                             bf(1.0f), bf(1.0f), bf(2.0f), bf(2.0f)};
    int32_t codes2[4];       // [B=1, q=2, Ta=2]
    __hip_bfloat16 qout2[8];
    ref_rvq_quantize_bf16(qin2, cb2, codes2, qout2, 1, 4, 2, 2, 2, 2);
    // latent_dim=4, num_quantizers=2 -> dim_per_q=2 == codebook_dim=2; quantizer
    // q reads channels [q*cd, (q+1)*cd). codes index (q, t): [q*Ta + t].
    // q0,t0: [1,1] -> k0 (dist 0). q0,t1: [2,2] -> k1 (dist 0).
    // q1 (channels 2,3, all zero): dist to k0=[1,1] is 2, to k1=[2,2] is 8 -> k0.
    check(codes2[0] == 0, "rvq Ta=2 (q0,t0) -> k0");
    check(codes2[1] == 1, "rvq Ta=2 (q0,t1) -> k1");
    check(codes2[2] == 0 && codes2[3] == 0, "rvq Ta=2 q1 zeros -> k0");
    // Dequant layout [B, latent_dim, Ta]: ch c at c*Ta + t. q0 writes channels
    // 0..1, q1 writes channels 2..3.
    check(fb(qout2[0]) == 1.0f && fb(qout2[2]) == 1.0f,
          "rvq Ta=2 dequant q0t0=k0 [c0t0,c1t0]");
    check(fb(qout2[1]) == 2.0f && fb(qout2[3]) == 2.0f,
          "rvq Ta=2 dequant q0t1=k1 [c0t1,c1t1]");
    check(fb(qout2[4]) == 1.0f && fb(qout2[7]) == 1.0f && fb(qout2[5]) == 1.0f &&
              fb(qout2[6]) == 1.0f,
          "rvq Ta=2 dequant q1=k0 (all 4 ch/t)");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 8. Fast path disabled -> fallback (host build, no XMX)
// ---------------------------------------------------------------------------
static void test_fast_path_disabled() {
    section("fast path disabled (host stub)");
    std::string err;
    VaePerfOptConfig c;
    c.precision = VaePrecision::FP32;
    VaePerfOptXpu opt;
    check(opt.configure(c, &err), "FP32 config OK");
    check(!opt.fast_path_enabled(), "FP32 => fast path disabled");

    // conv3d should fail (fallback to caller)
    // phase 22: a null sycl::queue reference was built with
    // reinterpret_cast<sycl::queue*>(nullptr), which g++ rejects
    // ("invalid cast from std::nullptr_t").  A plain default queue object is
    // used instead; on the host build the config gate rejects before any
    // queue call, so no GPU/device is ever touched.
    sycl::queue nq;
    __hip_bfloat16 dummy[1];
    int32_t oT = 0, oH = 0, oW = 0;
    // phase 22 test fix: the call was missing the `output` argument
    // (conv3d_bf16(q, input, N,C,T,H,W, weight, Cout,Kt,Kh,Kw, bias, output,
    // out_T, out_H, out_W, err)); the prototype passed oT there.
    bool ok = opt.conv3d_bf16(nq,
                              dummy, 1, 1, 1, 1, 1, dummy, 1, 1, 1, 1, dummy,
                              dummy, oT, oH, oW, &err);
    check(!ok && !err.empty(), "conv3d disabled on host stub");
    (void)ok;

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// Host build without oneDNN/SYCL kernels: every fast path must return false
// (never crash) so callers use their scalar kernels.
static void test_host_build_fallbacks() {
#if !defined(XPU_USE_ONEDNN) && !defined(XPU_USE_XMX_KERNELS)
    section("host-build fallbacks (all fast paths false)");
    std::string err;
    VaePerfOptConfig c;
    c.precision = VaePrecision::BF16;
    VaePerfOptXpu opt;
    check(opt.configure(c, &err), "BF16 config OK");
    check(opt.fast_path_enabled(), "BF16 => fast path requested");

    // NOTE: on the host build these return false BEFORE touching the queue
    // (config/compile-time gates). phase 22: use a plain default queue object
    // instead of reinterpret_cast<sycl::queue*>(nullptr) (g++ rejects the cast).
    sycl::queue nq;
    __hip_bfloat16 dummy[4];
    int32_t oT = 0, oH = 0, oW = 0, oL = 0;
    check(!opt.conv3d_bf16(nq, dummy, 1, 1, 3, 2, 2, dummy, 1, 1, 1, 1, nullptr,
                           dummy, oT, oH, oW, &err), "conv3d false on host build");
    check(!opt.conv1d_bf16(nq, dummy, 1, 1, 3, dummy, 1, 1, nullptr, dummy, oL, &err),
          "conv1d false on host build");
    check(!opt.conv_transpose1d_bf16(nq, dummy, 1, 1, 3, dummy, 1, 1, nullptr,
                                     dummy, oL, &err), "convT1d false on host build");
    check(!opt.linear_bf16(nq, dummy, 2, 2, dummy, 2, nullptr, dummy, &err),
          "linear false on host build");
    check(!opt.attention_bf16(nq, dummy, dummy, dummy, dummy, 2, 2, 1, 1, false, &err),
          "attention false on host build");
    check(!opt.swiglu_ffn_bf16(nq, dummy, dummy, dummy, nullptr, dummy, nullptr,
                               dummy, nullptr, 2, 2, 2, 0.0f, &err),
          "swiglu false on host build");
    check(!opt.rvq_quantize_bf16(nq, dummy, dummy, nullptr, dummy, 1, 2, 1, 2, 2, 2,
                                 &err), "rvq false on host build");
    check(!opt.attn_projection_bf16(nq, dummy, 1, 2, 2, 2, dummy, nullptr, dummy,
                                    &err), "attn_projection false on host build");
    check(!opt.f32_to_bf16_dev(nq, nullptr, dummy, 1, &err),
          "f32->bf16 conversion false on host build");
    check(!opt.bf16_to_f32_dev(nq, dummy, nullptr, 1, &err),
          "bf16->f32 conversion false on host build");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
#endif
}

// ---------------------------------------------------------------------------
// phase 24 (item 93): F16 output check predicates (NaN/Inf/overflow/relL2)
// ---------------------------------------------------------------------------
static void test_f16_output_check() {
    section("f16 output check (phase 24 hardened)");
    // f16 bit patterns: 0x3C00 = 1.0, 0x7BFF = 65504 (max finite), 0x7C00 =
    // +Inf, 0xFC00 = -Inf, 0x7E00 = NaN, 0xBC00 = -1.0, 0x0000 = 0, 0x8000 = -0
    check(f16_decode(0x3C00u) == 1.0f, "f16 0x3C00 -> 1.0");
    check(f16_decode(0xBC00u) == -1.0f, "f16 0xBC00 -> -1.0");
    check(f16_decode(0x0000u) == 0.0f, "f16 0x0000 -> 0.0");
    check(f16_decode(0x7BFFu) == 65504.0f, "f16 0x7BFF -> 65504 (max finite)");
    check(std::isinf(f16_decode(0x7C00u)) && f16_decode(0x7C00u) > 0,
          "f16 0x7C00 -> +Inf");
    check(std::isinf(f16_decode(0xFC00u)) && f16_decode(0xFC00u) < 0,
          "f16 0xFC00 -> -Inf");
    check(std::isnan(f16_decode(0x7E00u)), "f16 0x7E00 -> NaN");
    check(std::isnan(f16_decode(0x7C01u)), "f16 0x7C01 -> NaN (sNaN pattern)");
    check(f16_decode(0x0001u) == std::ldexp(1.0f, -24), "f16 0x0001 -> min subnormal");

    // bit-level predicate: finite in-range -> true
    {
        const uint16_t ok[4] = {0x3C00u, 0xBC00u, 0x0000u, 0x7BFFu};
        check(f16_output_bits_ok(ok, 4), "all finite in-range bits -> true");
    }
    // NaN -> false
    {
        const uint16_t v[3] = {0x3C00u, 0x7E00u, 0x3C00u};
        check(!f16_output_bits_ok(v, 3), "NaN in output -> false");
    }
    // +Inf -> false
    {
        const uint16_t v[2] = {0x3C00u, 0x7C00u};
        check(!f16_output_bits_ok(v, 2), "+Inf in output -> false");
    }
    // -Inf -> false
    {
        const uint16_t v[2] = {0xFC00u, 0x3C00u};
        check(!f16_output_bits_ok(v, 2), "-Inf in output -> false");
    }
    // finite but > 65504 (0x7C00..0x7FFF are NaN/Inf; the largest finite is
    // 0x7BFF; 0x7C00 is Inf.  A magnitude above 65504 is non-finite, so
    // the "overflow" bit is redundant in IEEE half but still Fire).
    {
        const uint16_t v[1] = {0x7C00u};
        check(!f16_output_bits_ok(v, 1), "65505/Inf range overflow -> false");
    }
    check(f16_output_bits_ok(nullptr, 0), "n=0 -> true");
    check(!f16_output_bits_ok(nullptr, 4), "null bits with n>0 -> false");

    // relL2: identical -> true; small error -> true; large error -> false;
    // NaN output -> false.
    {
        const uint16_t out[4] = {0x3C00u, 0xBC00u, 0x4000u, 0x0000u};  // 1,-1,2,0
        const float ref[4] = {1.0f, -1.0f, 2.0f, 0.0f};
        check(f16_output_relL2_ok(out, ref, 4), "relL2 identical = 0 -> true");
    }
    {
        const uint16_t out[2] = {0x3C02u, 0xBC00u};   // 1.00195, -1
        const float ref[2] = {1.0f, -1.0f};
        check(f16_output_relL2_ok(out, ref, 2), "relL2 ~1.5e-3 -> true");
    }
    {
        // relL2 >> 5e-2 (the phase 23 failure magnitude was 2.5e3)
        const uint16_t out[2] = {0x4400u, 0x0000u};   // 4.0, 0
        const float ref[2] = {1.0f, -1.0f};
        check(!f16_output_relL2_ok(out, ref, 2), "relL2 huge -> false");
    }
    {
        const uint16_t out[3] = {0x3C00u, 0x7E00u, 0x3C00u};  // NaN present
        const float ref[3] = {1.0f, 1.0f, 1.0f};
        check(!f16_output_relL2_ok(out, ref, 3), "NaN output -> relL2 false");
    }
    // The phase-23 failure signature (finite=NO, relL2 2.5e3) must fail.
    {
        const uint16_t out[1] = {0x7C00u};  // Inf
        const float ref[1] = {1.0f};
        check(!f16_output_bits_ok(out, 1), "phase-23 signature (non-finite) -> false");
        check(!f16_output_relL2_ok(out, ref, 1), "phase-23 signature -> relL2 false");
    }

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// phase 24 (item 93): F16 fail-closed fallback (returns false, no device work)
// ---------------------------------------------------------------------------
static void test_f16_disabled_fallback() {
    section("F16 fail-closed fallback (phase 24)");
    std::string err;
    VaePerfOptConfig c;
    c.precision = VaePrecision::F16;
    VaePerfOptXpu opt;
    check(opt.configure(c, &err), "F16 config OK");
    check(!opt.fast_path_enabled(), "F16 => fast path disabled (fail-closed)");
    check(!kF16FastPathEnabled, "kF16FastPathEnabled == false");

    // On a host build the gate / config check returns false before the queue
    // is touched; the same code runs on device builds (the gate is before
    // any XPU_USE_ONEDNN branch).
    sycl::queue nq;
    __hip_bfloat16 dummy[4];
    int32_t oT = 0, oH = 0, oW = 0, oL = 0;
    err.clear();
    check(!opt.conv3d_bf16(nq, dummy, 1, 1, 3, 2, 2, dummy, 1, 1, 1, 1, nullptr,
                           dummy, oT, oH, oW, &err), "F16 conv3d false");
    check(err.find("F16 fast path is disabled") != std::string::npos,
          "F16 conv3d err says fail-closed");
    err.clear();
    check(!opt.conv1d_bf16(nq, dummy, 1, 1, 3, dummy, 1, 1, nullptr, dummy, oL, &err),
          "F16 conv1d false");
    check(err.find("F16 fast path is disabled") != std::string::npos,
          "F16 conv1d err says fail-closed");
    err.clear();
    check(!opt.conv_transpose1d_bf16(nq, dummy, 1, 1, 3, dummy, 1, 1, nullptr,
                                     dummy, oL, &err), "F16 convT1d false");
    err.clear();
    check(!opt.linear_bf16(nq, dummy, 2, 2, dummy, 2, nullptr, dummy, &err),
          "F16 linear false");
    check(err.find("F16 fast path is disabled") != std::string::npos,
          "F16 linear err says fail-closed");
    err.clear();
    check(!opt.attention_bf16(nq, dummy, dummy, dummy, dummy, 2, 2, 1, 1, false, &err),
          "F16 attention false");
    err.clear();
    check(!opt.swiglu_ffn_bf16(nq, dummy, dummy, dummy, nullptr, dummy, nullptr,
                               dummy, nullptr, 2, 2, 2, 0.0f, &err),
          "F16 swiglu false");
    err.clear();
    check(!opt.rvq_quantize_bf16(nq, dummy, dummy, nullptr, dummy, 1, 2, 1, 2, 2, 2,
                                 &err), "F16 rvq false");
    err.clear();
    check(!opt.attn_projection_bf16(nq, dummy, 1, 2, 2, 2, dummy, nullptr, dummy,
                                    &err), "F16 attn_projection false");

    // BF16 regression: the same calls with BF16 must NOT be rejected by the
    // F16 gate (they pass the precision gate and, on a host build, fail later
    // with the "not compiled"/"fast path not compiled" message).
    {
        VaePerfOptConfig cb;
        cb.precision = VaePrecision::BF16;
        VaePerfOptXpu optb;
        std::string e2;
        check(optb.configure(cb, &e2), "BF16 config OK");
        check(optb.fast_path_enabled(), "BF16 => fast path enabled");
        err.clear();
        (void)optb.conv3d_bf16(nq, dummy, 1, 1, 3, 2, 2, dummy, 1, 1, 1, 1, nullptr,
                               dummy, oT, oH, oW, &err);
        check(err.find("F16 fast path is disabled") == std::string::npos,
              "BF16 conv3d not rejected by the F16 gate");
    }

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_config();
    test_workspace_bytes();
    test_bf16_conversion();
    test_ref_conv3d();
    test_ref_conv3d_multi_ic();
    test_ref_conv1d();
    test_ref_attention();
    test_ref_rvq();
    test_fast_path_disabled();
    test_host_build_fallbacks();
    test_f16_output_check();
    test_f16_disabled_fallback();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
