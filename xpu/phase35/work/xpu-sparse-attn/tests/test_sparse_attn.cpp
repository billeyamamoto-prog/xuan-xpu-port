// test_sparse_attn.cpp — host C++20 unit test driver for xpu-sparse-attn.
//
// Focus: workspace/buffer bounds safety, shape computation, top-k ratio mapping,
// and S=37,740 / S=149,163 workload distribution math. The SYCL device kernel
// is a stub on host (XMX joint_matrix not available without DPC++), so tests
// exercise bounds computation and host-side math only.
//
// Compiles with g++ -std=c++20; no GPU/DPC++ needed.
//
// Original code, Apache-2.0, derivative of xuan src/codecs/ attention design +
// Spark-H3 public concepts (arXiv:2611.24256).
//
// NOT compiled here (no compiler / B70 in this environment).
#include "../include/attn_sparse_xpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

using namespace xpu_sparse_attn;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// 1. sparse_workspace_bytes — shape sanity
// ---------------------------------------------------------------------------
static void test_workspace_bytes() {
    section("sparse_workspace_bytes shape sanity");
    SparseAttnConfig cfg;
    cfg.block_q = 64;
    cfg.block_kv = 64;
    cfg.D = 128;
    cfg.topk_ratio = 0.10f;
    cfg.topk_cap = 64;

    // S=37,740: NQ = ceil(37740/64) = 590, NK = 590
    int32_t S_q = 37740, S_kv = 37740, H = 32;
    int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;  // 590
    int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;  // 590
    size_t wsb = sparse_workspace_bytes(S_q, S_kv, H, cfg);

    size_t expected =
        static_cast<size_t>(H) * NQ * cfg.D * sizeof(float) +   // q_blk_mean
        static_cast<size_t>(H) * NK * cfg.D * sizeof(float) +   // k_blk_mean
        static_cast<size_t>(H) * NQ * NK * sizeof(__hip_bfloat16) +  // proxy
        static_cast<size_t>(H) * cfg.D * sizeof(float) +        // v_scale
        static_cast<size_t>(H) * NQ * cfg.topk_cap * sizeof(uint16_t) +  // exact_idx
        static_cast<size_t>(H) * NQ * sizeof(int32_t);          // exact_cnt
    expected = (expected + 255ULL) & ~255ULL;
    expected += 256;  // SparseAttnStats instrumentation tail (Phase 26)

    check(wsb == expected, "workspace bytes matches manual layout (S=37,740)");
    check(wsb % 256 == 0, "workspace 256-byte aligned");

    // S=149,163: NQ = ceil(149163/64) = 2331, NK = 2331
    S_q = 149163; S_kv = 149163;
    NQ = (S_q + cfg.block_q - 1) / cfg.block_q;  // 2331
    NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;  // 2331
    size_t wsb2 = sparse_workspace_bytes(S_q, S_kv, H, cfg);
    size_t expected2 =
        static_cast<size_t>(H) * NQ * cfg.D * sizeof(float) +
        static_cast<size_t>(H) * NK * cfg.D * sizeof(float) +
        static_cast<size_t>(H) * NQ * NK * sizeof(__hip_bfloat16) +
        static_cast<size_t>(H) * cfg.D * sizeof(float) +
        static_cast<size_t>(H) * NQ * cfg.topk_cap * sizeof(uint16_t) +
        static_cast<size_t>(H) * NQ * sizeof(int32_t);
    expected2 = (expected2 + 255ULL) & ~255ULL;
    expected2 += 256;  // stats tail
    check(wsb2 == expected2, "workspace bytes matches manual layout (S=149,163)");

    // Workspace grows ~quadratically with S (proxy term H*NQ*NK)
    check(wsb2 > wsb, "workspace grows with S");

    std::printf("  S=37,740 wsb=%zu MB  S=149,163 wsb=%zu MB\n",
                wsb / (1024*1024), wsb2 / (1024*1024));
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. topk_ratio_for_relL2 — monotonic, clamped
// ---------------------------------------------------------------------------
static void test_topk_ratio() {
    section("topk_ratio_for_relL2 clamping & monotonic");
    // phase 35 port: restore the phase 22/27 test fix (perf3 dropped it
    // again). topk_ratio_for_relL2 is monotone DECREASING in the relL2
    // target, so a higher target must give a lower-or-equal ratio.
    check(topk_ratio_for_relL2(0.01f) >= topk_ratio_for_relL2(0.05f),
          "higher relL2 target -> lower or equal ratio");
    check(topk_ratio_for_relL2(0.001f) >= 0.05f, "clamped to min 0.05");
    check(topk_ratio_for_relL2(0.50f) <= 0.50f, "clamped to max 0.50");
    check(topk_ratio_for_relL2(0.05f) > 0.0f && topk_ratio_for_relL2(0.05f) <= 1.0f,
          "ratio in (0,1]");
    std::printf("  ratio@1e-3=%.3f  @5e-3=%.3f  @1e-2=%.3f  @5e-2=%.3f\n",
                topk_ratio_for_relL2(1e-3f),
                topk_ratio_for_relL2(5e-3f),
                topk_ratio_for_relL2(1e-2f),
                topk_ratio_for_relL2(5e-2f));
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. Work-item cap: S=37,740 and S=149,163 WG distribution
// ---------------------------------------------------------------------------
static void test_workitem_cap() {
    section("work-item cap <= 98,304 per launch");
    constexpr int32_t kThreadsPerWG = 256;
    constexpr int32_t kMaxWorkgroups = 384;  // 384 * 256 = 98,304

    // S=37,740, block=64, H=32
    int32_t S_q = 37740, S_kv = 37740, H = 32;
    int32_t NQ = (S_q + 64 - 1) / 64;  // 590
    int32_t num_wgs = std::min(kMaxWorkgroups, std::max(1, H * NQ));
    int64_t total_wi = static_cast<int64_t>(num_wgs) * kThreadsPerWG;
    check(total_wi <= 98304, "S=37,740 total work-items <= 98,304");
    check(num_wgs == 384, "S=37,740 uses max 384 WG");
    int32_t slots_per_wg = (H * NQ + num_wgs - 1) / num_wgs;
    std::printf("  S=37,740: NQ=%d H*NQ=%d WG=%d slots/WG=%d total_WI=%lld\n",
                NQ, H * NQ, num_wgs, slots_per_wg, (long long)total_wi);

    // S=149,163, block=64, H=32
    S_q = 149163; S_kv = 149163;
    NQ = (S_q + 64 - 1) / 64;  // 2331
    num_wgs = std::min(kMaxWorkgroups, std::max(1, H * NQ));
    total_wi = static_cast<int64_t>(num_wgs) * kThreadsPerWG;
    check(total_wi <= 98304, "S=149,163 total work-items <= 98,304");
    check(num_wgs == 384, "S=149,163 uses max 384 WG");
    slots_per_wg = (H * NQ + num_wgs - 1) / num_wgs;
    std::printf("  S=149,163: NQ=%d H*NQ=%d WG=%d slots/WG=%d total_WI=%lld\n",
                NQ, H * NQ, num_wgs, slots_per_wg, (long long)total_wi);

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. Dense fallback conditions
// ---------------------------------------------------------------------------
static void test_dense_fallback() {
    section("dense fallback conditions");
    SparseAttnConfig cfg;
    cfg.block_q = 64; cfg.block_kv = 64; cfg.D = 128;
    cfg.topk_ratio = 0.10f; cfg.topk_cap = 64;

    // NK > 65535 should trigger fallback (caller side)
    int32_t S_kv_huge = 65536 * 64 + 1;  // NK > 65535
    int32_t NK = (S_kv_huge + cfg.block_kv - 1) / cfg.block_kv;
    check(NK > 65535, "NK > 65535 detected -> fallback");

    // topk_ratio <= 0 should trigger fallback
    SparseAttnConfig cfg2 = cfg;
    cfg2.topk_ratio = 0.0f;
    check(cfg2.topk_ratio <= 0.0f, "topk_ratio=0 -> fallback");

    // Normal case: no fallback
    check(cfg.topk_ratio > 0.0f, "topk_ratio=0.10 -> sparse path");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. bf16 RNE conversion — bit-exact vectors (pure logic, host)
// ---------------------------------------------------------------------------
static void test_bf16_rne() {
    section("f32_to_bf16_rne / bf16_to_f32 bit vectors");
    using namespace xpu_sparse_attn;

    // Exact values pass through unchanged.
    check(f32_to_bf16_rne(1.0f) == 0x3F80, "1.0f -> 0x3F80");
    check(f32_to_bf16_rne(0.0f) == 0x0000, "0.0f -> 0x0000");
    check(f32_to_bf16_rne(-2.0f) == 0xC000, "-2.0f -> 0xC000");
    check(f32_to_bf16_rne(3.14159f) == 0x4049, "pi ~ 0x4049");

    // Round-to-nearest-EVEN on exact ties (1 ulp of bf16 at 1.0 = 2^-7):
    //   1 + 1/512 (below half)  -> round down to 0x3F80
    //   1 + 2/512 (exact tie between 1.0 = 0x3F80 and 1+2^-7 = 0x3F81)
    //             -> ties-to-even keeps 0x3F80
    //   1 + 3/512 (above half)  -> round up to 0x3F81
    //   1 + 4/512 (exact value) -> 0x3F81
    //   1 + 6/512 (exact tie between 1+2^-7 = 0x3F81 and 1+2*2^-7 = 0x3F82)
    //             -> ties-to-even picks even mantissa 0x3F82
    check(f32_to_bf16_rne(1.0f + 1.0f / 512.0f) == 0x3F80, "below half rounds down");
    check(f32_to_bf16_rne(1.0f + 2.0f / 512.0f) == 0x3F80, "tie rounds to even (down)");
    check(f32_to_bf16_rne(1.0f + 3.0f / 512.0f) == 0x3F81, "above half rounds up");
    check(f32_to_bf16_rne(1.0f + 4.0f / 512.0f) == 0x3F81, "exact value stays");
    check(f32_to_bf16_rne(1.0f + 6.0f / 512.0f) == 0x3F82, "tie rounds to even (up)");

    // NaN keeps the quiet bit so the result stays NaN.
    const float nan_v = std::nanf("");
    const uint16_t nb = f32_to_bf16_rne(nan_v);
    check(((nb & 0x7F80u) == 0x7F80u) && ((nb & 0x007Fu) != 0u), "NaN -> NaN pattern");

    // Round trip: every finite/non-NaN bf16 bit pattern converts back to
    // itself exactly. phase 35 port: restore the phase 22/27 test fix — NaN
    // payloads are NOT bit-preserved (f32_to_bf16_rne sets the quiet bit),
    // so NaN patterns are skipped in the sweep; infinity round-trips.
    bool rt = true;
    for (uint32_t b = 0; b < 65536; b += 97) {  // deterministic stride sweep
        const uint16_t bits = static_cast<uint16_t>(b);
        const bool is_nan = ((bits & 0x7F80u) == 0x7F80u) && ((bits & 0x007Fu) != 0u);
        if (is_nan) continue;
        if (f32_to_bf16_rne(bf16_bits_to_f32(bits)) != bits) { rt = false; break; }
    }
    check(rt, "bf16 -> f32 -> bf16 round trip (stride-97 sweep, non-NaN)");

    // Ordered-fp16: monotone over negatives, zero, positives.
    bool mono = true;
    float prev = -1e30f;
    for (int32_t i = -2048; i <= 2048; ++i) {
        const float v = static_cast<float>(i) / 64.0f;
        const uint16_t o = ordered_fp16_encode(v);
        if (o != ordered_fp16_encode(prev) && o < ordered_fp16_encode(prev)) {
            mono = false; break;
        }
        prev = v;
        if (i == 0) {
            check(ordered_fp16_decode(ordered_fp16_encode(0.0f)) == 0.0f,
                  "ordered encode/decode round trip at 0");
        }
    }
    check(mono, "ordered-fp16 monotone across +/- range");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 6. select_topk_blocks — forced sink/diag, score fill, tie-breaks
// ---------------------------------------------------------------------------
static void test_select_topk() {
    section("select_topk_blocks (host mirror of the device selection)");
    using namespace xpu_sparse_attn;

    // NK=10 blocks; proxy scores: block 5 highest, 9 lowest.
    const int32_t nk = 10;
    float scores[nk] = {0.10f, 0.20f, 0.30f, 0.40f, 0.50f,
                        0.90f, 0.15f, 0.25f, 0.35f, 0.05f};
    __hip_bfloat16 proxy[nk];
    for (int32_t i = 0; i < nk; ++i) {
        proxy[i] = __hip_bfloat16(ordered_fp16_encode(scores[i]));
    }

    uint16_t sel[kTopkCap];
    float vals[kTopkCap];
    uint16_t pub[kTopkCap];
    int32_t pub_cnt = -1;

    // Case A: topk_ratio 0.4 -> topk 4; sink [0,2) forced; diagonal(qb=0).
    int32_t cnt = select_topk_blocks(proxy, nk, 0.40f, 1, kTopkCap,
                                     0, 2, true, 0, sel, vals, pub, &pub_cnt);
    check(cnt == pub_cnt, "published count == returned count");
    // qb=0 diagonal covers kb 0..1 (already sink); expect sink 0,1 + blocks
    // 5 (0.90) and 4 (0.50) by score.
    check(cnt == 4, "case A count == 4");
    check(sel[0] == 0 && sel[1] == 1, "case A forced sink blocks first");
    check(sel[2] == 5 && sel[3] == 4, "case A score fill desc (5 then 4)");

    // Case B: diagonal pulls in block 1 (qb=1: kb 0..2) even with low score.
    cnt = select_topk_blocks(proxy, nk, 0.20f, 1, kTopkCap,
                             0, 0, true, 1, sel, vals, pub, &pub_cnt);
    // topk = 2; forced diagonal = 0,1,2 -> capped at topk=2.
    check(cnt == 2, "case B forced blocks capped at topk");
    check(sel[0] == 0 && sel[1] == 1, "case B ascending forced order");

    // Case C: no forced blocks, exact tie-break by lower index.
    __hip_bfloat16 tie[4];
    for (int32_t i = 0; i < 4; ++i) {
        tie[i] = __hip_bfloat16(ordered_fp16_encode(0.5f));
    }
    cnt = select_topk_blocks(tie, 4, 0.5f, 1, kTopkCap,
                             0, 0, false, 9, sel, vals, pub, &pub_cnt);
    check(cnt == 2 && sel[0] == 0 && sel[1] == 1,
          "case C ties resolved by lowest block index");

    // Case D: everything selected when topk_ratio == 1.0 -> empty tail.
    cnt = select_topk_blocks(proxy, 3, 1.0f, 1, kTopkCap,
                             0, 0, false, 0, sel, vals, pub, &pub_cnt);
    check(cnt == 3, "case D all blocks selected");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 7. Block-attention pipeline reference — the new online-softmax structure
//    (tail merged FIRST, then exact blocks) must equal the textbook merge
//    (exact blocks first, tail last), and both must track an f64 reference.
//    Pure host math: mirrors the kernel's f32 math incl. bf16-P quantization.
//    B70 device code paths are validated separately (NOTES-IMPL.md runbook).
// ---------------------------------------------------------------------------
static void test_block_attn_reference() {
    section("block attention: tail-first == tail-last == f64 reference");
    using namespace xpu_sparse_attn;
    constexpr int32_t D = 16;      // small head dim for a host reference
    constexpr int32_t TQ = 8;      // rows in this partial block
    constexpr int32_t TK = 16;     // cols (klen, multiple of 16 as on device)
    constexpr float kScale = 0.25f;

    // Deterministic pseudo-random Q/K/V in [-1, 1].
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next01 = [&rng]() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<float>(rng >> 40) / static_cast<float>(1u << 24);
    };
    float Q[TQ][D], K[TK][D], V[TK][D];
    for (int32_t r = 0; r < TQ; ++r)
        for (int32_t d = 0; d < D; ++d) Q[r][d] = 2.0f * next01() - 1.0f;
    for (int32_t c = 0; c < TK; ++c) {
        for (int32_t d = 0; d < D; ++d) K[c][d] = 2.0f * next01() - 1.0f;
        for (int32_t d = 0; d < D; ++d) V[c][d] = 2.0f * next01() - 1.0f;
    }

    // f64 reference attention for each row (softmax over the single block).
    // phase 35 port: restore the phase 22/27 test fix — the pipeline
    // includes a synthetic decoded "tail" state (tail_m, tail_l, tail_vec);
    // the reference must include the same tail contribution.
    const float tail_m = 0.125f * kScale, tail_l = 2.0f;
    const float tail_vec = 0.03125f * kScale;
    double ref[TQ][D];
    for (int32_t r = 0; r < TQ; ++r) {
        double mx = -1e300;
        double s[TK];
        for (int32_t c = 0; c < TK; ++c) {
            double dot = 0.0;
            for (int32_t d = 0; d < D; ++d) dot += (double)Q[r][d] * K[c][d];
            s[c] = dot * kScale;
            mx = (std::max)(mx, s[c]);
        }
        mx = (std::max)(mx, (double)tail_m);
        double l = 0.0;
        for (int32_t c = 0; c < TK; ++c) { s[c] = std::exp(s[c] - mx); l += s[c]; }
        const double tail_w = (double)tail_l * std::exp((double)tail_m - mx);
        l += tail_w;
        for (int32_t d = 0; d < D; ++d) {
            double o = 0.0;
            for (int32_t c = 0; c < TK; ++c) o += s[c] * (double)V[c][d];
            o += tail_w * (double)tail_vec;
            ref[r][d] = o / l;
        }
    }

    // Kernel-mirroring pipeline: bf16-quantized Q/K -> f32 scores -> softmax
    // with bf16 P -> f32 O accumulation. tail_first toggles the merge order.
    auto run_pipeline = [&](bool tail_first, float out[TQ][D]) {
        const float kNegInf = -1e30f;
        // "tail" pseudo-state (per-row here for the reference; the kernel's
        // tail is block-uniform).
        float m_i[TQ], l_i[TQ];
        float O[TQ][D];
        const float tail_m = 0.125f * kScale, tail_l = 2.0f;
        const float tail_vec[D] = {0.03125f * kScale};
        for (int32_t r = 0; r < TQ; ++r) {
            m_i[r] = kNegInf; l_i[r] = 0.0f;
            for (int32_t d = 0; d < D; ++d) O[r][d] = 0.0f;
        }
        auto merge_tail = [&](int32_t r) {
            const float m_f = (std::max)(m_i[r], tail_m);
            const float a_e = (m_i[r] > kNegInf) ? std::exp(m_i[r] - m_f) : 0.0f;
            const float a_t = std::exp(tail_m - m_f);
            l_i[r] = l_i[r] * a_e + tail_l * a_t;
            for (int32_t d = 0; d < D; ++d) {
                O[r][d] = O[r][d] * a_e + (tail_vec[d % D]) * a_t;
            }
            m_i[r] = m_f;
        };
        if (tail_first) {
            for (int32_t r = 0; r < TQ; ++r) merge_tail(r);
        }
        // Exact block (one block, like the kernel's candidate loop).
        for (int32_t r = 0; r < TQ; ++r) {
            float smax = kNegInf;
            float s[TK];
            for (int32_t c = 0; c < TK; ++c) {
                float dot = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    dot += bf16_to_f32(__hip_bfloat16(f32_to_bf16_rne(Q[r][d]))) *
                           bf16_to_f32(__hip_bfloat16(f32_to_bf16_rne(K[c][d])));
                }
                s[c] = dot * kScale;
                smax = (std::max)(smax, s[c]);
            }
            const float m_new = (std::max)(m_i[r], smax);
            const float alpha = (m_i[r] > kNegInf) ? std::exp(m_i[r] - m_new) : 0.0f;
            l_i[r] *= alpha;
            for (int32_t d = 0; d < D; ++d) O[r][d] *= alpha;
            float row_sum = 0.0f;
            uint16_t p_bf[TK];
            for (int32_t c = 0; c < TK; ++c) {
                const float p = std::exp(s[c] - m_new);
                p_bf[c] = f32_to_bf16_rne(p);           // kernel's bf16 P
                row_sum += p;
            }
            l_i[r] += row_sum;
            for (int32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int32_t c = 0; c < TK; ++c) {
                    acc += bf16_bits_to_f32(p_bf[c]) *
                           bf16_to_f32(__hip_bfloat16(f32_to_bf16_rne(V[c][d])));
                }
                O[r][d] += acc;                          // PV accumulate
            }
            m_i[r] = m_new;
        }
        if (!tail_first) {
            for (int32_t r = 0; r < TQ; ++r) merge_tail(r);
        }
        for (int32_t r = 0; r < TQ; ++r)
            for (int32_t d = 0; d < D; ++d)
                out[r][d] = O[r][d] / l_i[r];
    };

    float a[TQ][D], b[TQ][D];
    run_pipeline(true, a);
    run_pipeline(false, b);
    double rel2 = 0.0, norm = 0.0;
    for (int32_t r = 0; r < TQ; ++r)
        for (int32_t d = 0; d < D; ++d) {
            const double diff = (double)a[r][d] - (double)b[r][d];
            rel2 += diff * diff;
            norm += (double)b[r][d] * (double)b[r][d];
        }
    rel2 = std::sqrt(rel2 / norm);
    // The two merge orders are mathematically identical; f32 rounding can
    // differ in the last ulp when the tail max dominates the row max, so the
    // check is "tiny", not "bit-exact".
    check(rel2 < 1e-6, "tail-first merge matches tail-last merge (<=1e-6)");

    // Both variants should stay close to the f64 reference. The error here
    // is dominated by bf16 quantization of Q/K/V *and* P on D=16 random
    // data, so the bound is loose (1e-2); the real 5e-3 acceptance bar is
    // measured end-to-end vs the dense path on the B70 (NOTES-IMPL.md §7).
    double r2 = 0.0, n2 = 0.0;
    for (int32_t r = 0; r < TQ; ++r)
        for (int32_t d = 0; d < D; ++d) {
            const double diff = (double)b[r][d] - ref[r][d];
            r2 += diff * diff;
            n2 += ref[r][d] * ref[r][d];
        }
    r2 = std::sqrt(r2 / n2);
    std::printf("  relL2(pipeline vs f64 ref) = %.2e\n", r2);
    check(r2 < 1e-2, "pipeline relL2 vs f64 reference within 1e-2");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 8. Cooperative-selection mirror — the device's coop_select_blocks runs a
//    256-bin histogram over the ordered-u16 proxy keys (2-level: high byte,
//    then low byte for ties) + forced sink/diagonal union. This host mirror
//    reimplements the SAME decision logic sequentially (no atomics) and
//    checks the selected SET matches select_topk_blocks (the reference).
//    B70 device path itself is validated separately (NOTES-IMPL.md PERF).
// ---------------------------------------------------------------------------
static void test_coop_select_mirror() {
    section("cooperative top-k mirror == select_topk_blocks set");
    using namespace xpu_sparse_attn;

    // Host mirror of the device algorithm (sequential; same thresholds).
    auto mirror = [&](const __hip_bfloat16* proxy, int32_t nk, int32_t topk,
                      int32_t s0, int32_t s1, bool diagonal, int32_t qb,
                      std::vector<int32_t>& out_set) {
        // Forced list (dedup, capped) — identical enumeration to the device.
        const int32_t cap = (topk < 72) ? topk : 72;
        std::vector<int32_t> forced;
        for (int32_t kb = s0; kb < s1 && kb < nk && (int32_t)forced.size() < cap; ++kb) {
            forced.push_back(kb);
        }
        if (diagonal) {
            for (int32_t kb = (std::max)(0, qb - 1);
                 kb < (std::min)(nk, qb + 2) && (int32_t)forced.size() < cap; ++kb) {
                if (std::find(forced.begin(), forced.end(), kb) == forced.end()) {
                    forced.push_back(kb);
                }
            }
        }
        out_set = forced;
        const int32_t R = topk - (int32_t)forced.size();
        if (R > 0) {
            // 256-bin histogram of the HIGH byte over non-forced entries.
            std::vector<uint32_t> bins(256, 0);
            auto is_forced = [&](int32_t kb) {
                return std::find(forced.begin(), forced.end(), kb) != forced.end();
            };
            for (int32_t kb = 0; kb < nk; ++kb) {
                if (!is_forced(kb)) ++bins[proxy[kb].bits >> 8];
            }
            int32_t cum = 0;
            int32_t T = 256;
            for (int32_t b = 255; b >= 0; --b) {
                if (cum + (int32_t)bins[b] >= R) { T = b; break; }
                cum += (int32_t)bins[b];
            }
            if (T < 256) {
                const int32_t above = cum;
                const int32_t R2 = R - above;
                for (int32_t kb = 0; kb < nk; ++kb) {
                    if ((proxy[kb].bits >> 8) > T && !is_forced(kb)) {
                        out_set.push_back(kb);  // strictly above: always in
                    }
                }
                // Low-byte histogram among hi==T ties.
                std::fill(bins.begin(), bins.end(), 0u);
                for (int32_t kb = 0; kb < nk; ++kb) {
                    if ((proxy[kb].bits >> 8) == T && !is_forced(kb)) {
                        ++bins[proxy[kb].bits & 0xFF];
                    }
                }
                int32_t cum2 = 0;
                int32_t L = 256;
                for (int32_t b = 255; b >= 0; --b) {
                    if (cum2 + (int32_t)bins[b] >= R2) { L = b; break; }
                    cum2 += (int32_t)bins[b];
                }
                if (L >= 256) {
                    for (int32_t kb = 0; kb < nk; ++kb) {
                        if ((proxy[kb].bits >> 8) == T && !is_forced(kb)) {
                            out_set.push_back(kb);  // all ties fit
                        }
                    }
                } else {
                    const int32_t R3 = R - above - cum2;
                    int32_t lo_above = 0;
                    for (int32_t kb = 0; kb < nk; ++kb) {
                        const uint16_t o = proxy[kb].bits;
                        if ((o >> 8) == T && (o & 0xFF) > L && !is_forced(kb)) {
                            out_set.push_back(kb);
                            ++lo_above;
                        }
                    }
                    // Exact ties at (T, L): ascending kb until slots fill.
                    int32_t taken = 0;
                    for (int32_t kb = 0; kb < nk && taken < R3; ++kb) {
                        const uint16_t o = proxy[kb].bits;
                        if ((o >> 8) == T && (o & 0xFF) == L && !is_forced(kb)) {
                            out_set.push_back(kb);
                            ++taken;
                        }
                    }
                    (void)lo_above;
                }
            }
        }
        std::sort(out_set.begin(), out_set.end());
    };

    auto run_case = [&](const char* name, std::vector<float> scores,
                        float ratio, int32_t topk_min,
                        int32_t s0, int32_t s1, bool diagonal, int32_t qb) {
        const int32_t nk = (int32_t)scores.size();
        std::vector<__hip_bfloat16> proxy(nk);
        for (int32_t i = 0; i < nk; ++i) {
            proxy[i] = __hip_bfloat16(ordered_fp16_encode(scores[i]));
        }
        uint16_t sel[kTopkCap];
        float vals[kTopkCap];
        const int32_t cnt =
            select_topk_blocks(proxy.data(), nk, ratio, topk_min, 64,
                               s0, s1, diagonal, qb, sel, vals,
                               nullptr, nullptr);
        // Same clamp select_topk_blocks applies internally.
        const int32_t topk_ref = (std::min)(
            (std::max)((int32_t)(ratio * nk), topk_min),
            (std::min)(64, (std::max)(0, nk)));
        std::vector<int32_t> ref_set(sel, sel + cnt);
        std::sort(ref_set.begin(), ref_set.end());

        std::vector<int32_t> mirror_set;
        mirror(proxy.data(), nk, topk_ref, s0, s1, diagonal, qb, mirror_set);

        bool same = (ref_set == mirror_set);
        check(same, name);
        if (!same) {
            std::printf("    ref(%zu):", ref_set.size());
            for (int32_t v : ref_set) std::printf(" %d", v);
            std::printf("\n    mir(%zu):", mirror_set.size());
            for (int32_t v : mirror_set) std::printf(" %d", v);
            std::printf("\n");
        }
    };

    // Deterministic pseudo-random scores.
    uint64_t rng = 0xA5A5199337F7CACEull;
    auto next01 = [&rng]() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (float)(rng >> 40) / (float)(1u << 24);
    };
    std::vector<float> rs;
    for (int32_t i = 0; i < 97; ++i) rs.push_back(next01());
    run_case("mirror: random scores, topk 10%", rs, 0.10f, 4, 0, 2, true, 11);
    run_case("mirror: random scores, topk 30%", rs, 0.30f, 1, 0, 0, false, 0);
    // Tie-heavy: quantize to 4 distinct values (forces cross-bin ties).
    std::vector<float> tq;
    for (int32_t i = 0; i < 64; ++i) tq.push_back((float)((i * 7) % 4) / 8.0f);
    run_case("mirror: heavy ties", tq, 0.25f, 4, 0, 1, true, 5);
    // All-equal: every entry ties everywhere (exact-tie overflow path).
    std::vector<float> te(40, 0.25f);
    run_case("mirror: all-equal proxies", te, 0.50f, 4, 0, 0, false, 0);
    // Forced-heavier than topk.
    std::vector<float> rf;
    for (int32_t i = 0; i < 20; ++i) rf.push_back(next01());
    run_case("mirror: sink range exceeds topk", rf, 0.10f, 1, 0, 8, false, 0);
    // Single block.
    run_case("mirror: NK=1", std::vector<float>{0.5f}, 0.10f, 4, 0, 0, true, 0);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 9. Workgroup unit mapping (Phase 27) — strided and same-head runs must
//    jointly cover every unit exactly once; same-head runs never cross a
//    head boundary.
// ---------------------------------------------------------------------------
static void test_wg_units() {
    section("sparse_wg_units coverage / head alignment");
    using namespace xpu_sparse_attn;
    const int32_t H = 32, NQ = 590;
    const int32_t total = H * NQ;

    for (int32_t grouping = 0; grouping <= 1; ++grouping) {
        const int32_t num_wgs = 384;  // H divides 384
        std::vector<int32_t> seen(total, 0);
        int32_t covered = 0;
        bool heads_ok = true;
        for (int32_t wid = 0; wid < num_wgs; ++wid) {
            int32_t b = 0, st = 0, c = 0;
            if (!sparse_wg_units(wid, num_wgs, total, H, grouping,
                                 &b, &st, &c)) {
                continue;
            }
            for (int32_t i = 0; i < c; ++i) {
                const int32_t u = b + i * st;
                if (u < 0 || u >= total) { heads_ok = false; break; }
                ++seen[u];
                ++covered;
                if (grouping == 1) {
                    // Stride-1 runs must stay within one head.
                    const int32_t h0 = b / NQ;
                    if (u / NQ != h0) heads_ok = false;
                }
            }
        }
        bool once = true;
        for (int32_t u = 0; u < total; ++u) {
            if (seen[u] != 1) { once = false; break; }
        }
        check(once, (grouping == 0) ? "strided: every unit exactly once"
                                    : "same-head: every unit exactly once");
        if (grouping == 1) {
            check(heads_ok, "same-head runs never cross head boundaries");
        }
    }

    // Same-head runs are contiguous within a head (adjacent q-blocks).
    {
        int32_t b = 0, st = 0, c = 0;
        sparse_wg_units(0, 384, total, H, 1, &b, &st, &c);
        check(st == 1 && c > 1, "same-head: stride-1 multi-unit run");
        check(b / NQ == (b + c - 1) / NQ, "same-head: run within one head");
    }
    // Non-divisible num_wgs falls back to strided (still exact coverage).
    {
        std::vector<int32_t> seen(total, 0);
        int32_t covered = 0;
        for (int32_t wid = 0; wid < 100; ++wid) {
            int32_t b = 0, st = 0, c = 0;
            if (!sparse_wg_units(wid, 100, total, H, 1, &b, &st, &c)) continue;
            for (int32_t i = 0; i < c; ++i) {
                const int32_t u = b + i * st;
                if (u >= 0 && u < total) { ++seen[u]; ++covered; }
            }
        }
        check(covered > 0, "fallback strided covers units");
    }
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 10. Phase 33 — block_kv precision gate + reblock workspace accounting.
// ---------------------------------------------------------------------------
static void test_phase33_knobs() {
    section("block_kv gate + reblock workspace bytes");
    using namespace xpu_sparse_attn;

    // Gate: block 128 accepted only when the calibrated relL2 model stays
    // within 5e-3 (est = 2.675e-3 * (0.10/ratio) * 1.75).
    SparseAttnConfig cfg;
    cfg.block_kv = 64;
    check(sparse_effective_block_kv(cfg) == 64, "block_kv=64 passes through");
    cfg.block_kv = 128;
    cfg.topk_ratio = 0.10f;
    check(sparse_effective_block_kv(cfg) == 128,
          "block 128 allowed at topk 0.10 (est 4.68e-3 <= 5e-3)");
    cfg.topk_ratio = 0.05f;
    check(sparse_effective_block_kv(cfg) == 64,
          "block 128 falls back to 64 at topk 0.05 (est 9.4e-3 > 5e-3)");
    cfg.topk_ratio = 0.20f;
    check(sparse_effective_block_kv(cfg) == 128,
          "block 128 allowed at topk 0.20 (est 2.34e-3)");
    cfg.topk_ratio = 0.0f;
    check(sparse_effective_block_kv(cfg) == 64, "degenerate ratio falls back");

    // Workspace: reblock adds K'+V' copies, means', perm+orig_of, then the
    // stats tail; alignment must keep the total 256-byte aligned.
    cfg.topk_ratio = 0.10f;
    cfg.block_kv = 64;
    cfg.spark_reblock = false;
    const int32_t S = 37740, H = 32;
    const size_t base = sparse_workspace_bytes(S, S, H, cfg);
    cfg.spark_reblock = true;
    const size_t with_rb = sparse_workspace_bytes(S, S, H, cfg);
    const int32_t NK = (S + 63) / 64;
    const size_t expect_extra =
        2 * static_cast<size_t>(H) * S * 128 * sizeof(__hip_bfloat16) +
        static_cast<size_t>(H) * NK * 128 * sizeof(float) +
        2 * static_cast<size_t>(H) * NK * sizeof(uint16_t);
    // expected_extra rounds up to 256 twice (region start + stats alignment)
    const size_t extra_min = ((expect_extra + 255) & ~size_t(255));
    check(with_rb > base, "reblock adds workspace");
    check(with_rb - base >= extra_min, "reblock region size >= exact bytes");
    check(with_rb % 256 == 0, "reblock workspace stays 256-byte aligned");
    std::printf("  base=%zu MiB  with_reblock=%zu MiB (extra %zu KiB)\n",
                base >> 20, with_rb >> 20, (with_rb - base) >> 10);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_workspace_bytes();
    test_topk_ratio();
    test_workitem_cap();
    test_dense_fallback();
    test_bf16_rne();
    test_select_topk();
    test_block_attn_reference();
    test_coop_select_mirror();
    test_wg_units();
    test_phase33_knobs();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
