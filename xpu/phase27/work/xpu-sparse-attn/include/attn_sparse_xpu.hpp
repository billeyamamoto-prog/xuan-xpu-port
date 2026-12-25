// attn_sparse_xpu.hpp — Block-sparse Spark/Sol attention for Intel XPU (SYCL + XMX).
//
// Redesign (this handoff): XMX joint_matrix bf16/int8 QK/PV, fused proxy →
// top-k block select → online softmax over exact blocks → pooled-tail merge →
// epilogue in ONE kernel launch per layer. Workgroups loop over multiple
// (h, qb) slots so total work-items per launch stay ≤ 98,304. Supports
// S=37,740 and S=149,163. Dense fallback preserved (caller decides).
//
// Spark-H3 (arXiv:2611.24256): Reblock (host-side block-affinity reordering,
// optional v2, no kernel change) and Reweight (tail calibration with global-
// mean-query anchor logit bias, in-kernel option via cfg.reweight_tail).
//
// Mirrors xuan's fixed 64-token Spark/Sol variant (Apache-2.0,
// https://github.com/yixuzang01-design/xuan) architecture facts.
//
// Original code, Apache-2.0. Prototype source: this environment has no DPC++
// compiler / Arc B70, so it has NOT been compiled here; build and validate on
// the B70 with oneAPI DPC++ 2026.2 (see BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

// __hip_bfloat16 fallback used by the public API types. NOTE: this struct is
// intentionally defined for DPC++ device passes too (__SYCL_DEVICE_ONLY__ is
// NOT excluded): SYCL does not provide __hip_bfloat16, and excluding it made
// every device-pass kernel parameter of this type fail to compile. Device
// joint_matrix tiles use sycl::ext::oneapi::bfloat16 via pointer
// reinterpretation (bit-compatible 16-bit wrappers; see NOTES-IMPL.md).
#if !defined(__hip_bfloat16__) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIP_PLATFORM_NVIDIA__)
// phase 27 (p27 patch): the header is included by attn_sparse_xpu.cpp, so the
// struct must be defined exactly once per TU.  Define the HIP guard macro
// after the definition so the .cpp's own guarded re-definition is skipped
// (the perf1 revision redefined the struct in the .cpp as well and failed to
// compile with "redefinition of '__hip_bfloat16'").
#ifndef XPU_SPARSE_HIP_BF16_DEFINED
#define __hip_bfloat16__ 1
#define XPU_SPARSE_HIP_BF16_DEFINED 1
#endif
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
};
#endif

namespace xpu_sparse_attn {

using namespace sycl;

// ---------------------------------------------------------------------------
// Shared host/device utilities — pure logic, no SYCL calls, unit-testable
// from the host test driver. The device kernels and the fused pipeline use
// exactly these, so the tests validate the same code that runs on the B70.
// ---------------------------------------------------------------------------

// Maximum exact blocks per query block (bounds private scratch + workload).
inline constexpr int32_t kTopkCap = 64;

// f32 -> bf16, round-to-nearest-even (matches xuan bf16_round_f32).
inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// bf16 (bit pattern) -> f32.
inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}
inline float bf16_to_f32(__hip_bfloat16 v) noexcept {
    return bf16_bits_to_f32(v.bits);
}

// Ordered-fp16 proxy encoding: monotone map float -> uint16 such that
// greater (real) float <=> greater order bits, usable as unsigned ranks.
inline uint16_t ordered_fp16_encode(float v) noexcept {
    uint16_t u = f32_to_bf16_rne(v);
    return (u & 0x8000u) ? static_cast<uint16_t>(~u)
                         : static_cast<uint16_t>(u ^ 0x8000u);
}
inline float ordered_fp16_decode(uint16_t ordered) noexcept {
    // phase 27 (p27 patch): keep the phase 22 fix. NIMNIM's perf1 revision
    // dropped it, which made decode(encode(0.0f)) return a NaN pattern
    // (0x7fff) instead of 0.0f and mis-ranked decoded proxy scores in
    // select_topk_blocks (host test_select_topk case C failed).
    // decode must be the inverse of ordered_fp16_encode: encode maps
    // non-negative u -> u ^ 0x8000 (high bit SET) and negative u -> ~u
    // (high bit CLEAR).
    uint16_t raw = (ordered & 0x8000u) ? static_cast<uint16_t>(ordered ^ 0x8000u)
                                       : static_cast<uint16_t>(~ordered);
    return bf16_bits_to_f32(raw);
}

// Workgroup-uniform top-k block selection from a proxy row (see
// NOTES-IMPL.md §"Top-k selection"). Deterministic: sink range and diagonal
// blocks are forced in (ascending kb), remaining slots fill by (score desc,
// block index asc). Runs on device per thread and on host in the tests.
inline int32_t select_topk_blocks(
    const __hip_bfloat16* proxy_row, int32_t nk, float topk_ratio,
    int32_t topk_min, int32_t topk_cap, int32_t sink_kv0, int32_t sink_kv1,
    bool diagonal, int32_t qb, uint16_t* sel_idx, float* sel_val,
    uint16_t* exact_idx, int32_t* exact_cnt) {
    int32_t topk = static_cast<int32_t>(topk_ratio * static_cast<float>(nk));
    topk = (std::min)((std::max)(topk, topk_min),
                      (std::min)(topk_cap, (std::max)(0, nk)));
    if (topk > kTopkCap) topk = kTopkCap;

    int32_t cnt = 0;
    for (int32_t kb = 0; kb < nk && cnt < topk; ++kb) {
        const bool is_sink = (kb >= sink_kv0) && (kb < sink_kv1);
        const bool is_diag = diagonal && (kb >= qb - 1) && (kb <= qb + 1);
        if (is_sink || is_diag) {
            sel_val[cnt] = ordered_fp16_decode(proxy_row[kb].bits);
            sel_idx[cnt] = static_cast<uint16_t>(kb);
            ++cnt;
        }
    }
    const int32_t forced_cnt = cnt;
    // phase 27 (p27 patch): keep the phase 22 fix. When the forced blocks
    // (sink + diagonal) already fill the whole top-k budget there is no fill
    // slot left; the prototype's fill loop still compared a candidate against
    // sel_val[topk-1] (a forced entry) and rewrote it (host test case B).
    for (int32_t kb = 0; kb < nk && forced_cnt < topk; ++kb) {
        const bool is_sink = (kb >= sink_kv0) && (kb < sink_kv1);
        const bool is_diag = diagonal && (kb >= qb - 1) && (kb <= qb + 1);
        if (is_sink || is_diag) continue;
        const float fv = ordered_fp16_decode(proxy_row[kb].bits);
        const bool beats_last =
            (cnt < topk) || (fv > sel_val[topk - 1]) ||
            (fv == sel_val[topk - 1] &&
             static_cast<uint16_t>(kb) < sel_idx[topk - 1]);
        if (!beats_last) continue;
        const int32_t cap = (cnt < topk) ? cnt : topk - 1;
        int32_t j = cap - 1;
        while (j >= forced_cnt &&
               (sel_val[j] < fv ||
                (sel_val[j] == fv && sel_idx[j] > static_cast<uint16_t>(kb)))) {
            sel_val[j + 1] = sel_val[j];
            sel_idx[j + 1] = sel_idx[j];
            --j;
        }
        sel_val[j + 1] = fv;
        sel_idx[j + 1] = static_cast<uint16_t>(kb);
        if (cnt < topk) ++cnt;
    }
    if (exact_cnt) *exact_cnt = cnt;
    if (exact_idx) {
        for (int32_t i = 0; i < cnt; ++i) exact_idx[i] = sel_idx[i];
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct SparseAttnConfig {
    int32_t block_q = 64;         // query block size (tokens)   -- xuan uses 64
    int32_t block_kv = 64;        // key/value block size        -- xuan uses 64
    int32_t D = 128;              // head dimension              -- xuan uses 128
    float topk_ratio = 0.10f;     // fraction of KV blocks kept exact (Spark-H3: 0.10-0.20)
    int32_t topk_min = 4;         // at least this many exact blocks per q-block
    int32_t topk_cap = 64;        // at most this many (bounds SLM/work imbalance)
    int32_t sink_kv0 = 0;         // sink KV range [sink0, sink1) always exact
    int32_t sink_kv1 = 4;
    bool diagonal = true;         // include |kb - qb_diag| <= 1 blocks
    bool reweight_tail = false;   // Spark-Reweight: global-mean-query calibrated tail bias
    // If true, the driver dispatches to the existing dense attention path
    // instead of sparse (e.g. NK > 65535 or topk_ratio <= 0). Not modified here.
    bool force_dense_fallback = false;
    // Work-item cap enforced by the port: total work-items per launch <= 98,304.
    // The driver caps concurrent workgroups at floor(98304 / threads_per_wg)
    // and lets each workgroup loop over multiple q-blocks.
};

// ---------------------------------------------------------------------------
// Instrumentation (additive, Phase 26): a 256-byte stats block lives in the
// LAST 256 bytes of the workspace (sparse_workspace_bytes reserves it). The
// prep's k-means kernel zeroes it; the fused kernel atomically accumulates
// counters there; read them back on the host after q.wait() to attribute
// time (XMX vs scalar blocks, slots, tail). The fused launch must run after
// launch_sparse_prep_xpu completes (existing ordering requirement).
// ---------------------------------------------------------------------------
inline constexpr uint32_t kSparseStatsMagic = 0x31534158u;  // "XSA1"
inline constexpr size_t kSparseStatsBytes = 256;

struct SparseAttnStats {
    uint32_t magic;           // kSparseStatsMagic when valid
    uint32_t xmx_blocks;      // exact blocks computed via joint_matrix
    uint32_t scalar_blocks;   // exact blocks computed via scalar fallback
    uint32_t slots_done;      // (h, qb) slots processed by the fused kernel
    uint32_t tail_blocks;     // unselected blocks folded into the pooled tail
    uint32_t kv_staged;       // 1 when K/V SLM staging + double-buffer ran
    uint32_t prep_mode;       // 1 = two-kernel prep (k-means + proxy)
    uint32_t pad[57];         // total sizeof == kSparseStatsBytes
};
static_assert(sizeof(SparseAttnStats) <= kSparseStatsBytes,
              "stats block must fit the reserved 256-byte workspace tail");

// Host reader (USM/host-accessible workspaces only): copies the stats block
// out and returns true when the magic matches. For buffer-based workspaces,
// copy the last 256 bytes back with your own mechanism and parse the struct.
bool sparse_read_stats(queue& q, const void* workspace,
                       size_t workspace_bytes, SparseAttnStats* out);

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// One fused kernel launch per attention layer.
//
//   q_bf16      : [S_q, H, D] bf16, row_stride = q_row_stride (caller stages to device)
//   k_bf16, v_bf16: [S_kv, H, D] bf16
//   out_bf16    : [S_q, H, D] bf16
//   attn_scale  : 1/sqrt(D) (applied to QK logits)
//   workspace   : device buffer >= workspace_bytes() bytes (caller owns it)
//   global_mean_q: [H, D] f32 optional; when reweight_tail=true, the global
//                  mean query per head used to calibrate tail logit bias.
// Returns a SYCL event; caller waits/syncs as needed. All host pointers are
// only used to compute offsets; kernels receive device pointers only.
sycl::event launch_attn_sparse_xpu(
    queue& q,
    const void* q_bf16, int64_t q_row_stride,
    const void* k_bf16, const void* v_bf16, int64_t kv_row_stride,
    void* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H,
    float attn_scale,
    const SparseAttnConfig& cfg,
    void* workspace, size_t workspace_bytes,
    const void* global_mean_q = nullptr);

// Worst-case device workspace bytes for (S_q, S_kv, H). Call before allocating.
// Layout: q_blk_mean [H,NQ,D] f32 | k_blk_mean [H,NK,D] f32 |
//         proxy [H,NQ,NK] bf16 (ordered) | v_scale [H,D] f32 |
//         [optional] global_mean_q [H,D] f32 | exact_idx [H,NQ,topk_cap] uint16 |
//         exact_cnt [H,NQ] int32 | stats [256 B] (SparseAttnStats, workspace tail)
size_t sparse_workspace_bytes(int32_t S_q, int32_t S_kv, int32_t H,
                              const SparseAttnConfig& cfg);

// phase 27 (additive helper, host-only): byte offset of the 256-byte
// SparseAttnStats block inside the workspace (== workspace_bytes - 256).
// Lets host code read the counters directly (e.g. from a USM device
// workspace) without duplicating the workspace layout.
inline size_t sparse_stats_offset(int32_t S_q, int32_t S_kv, int32_t H,
                                  const SparseAttnConfig& cfg) {
    return sparse_workspace_bytes(S_q, S_kv, H, cfg) - kSparseStatsBytes;
}

// Pure-host helper: choose top-k ratio from a quality budget (optional).
// relL2 vs dense scales roughly linearly with exact-block density in xuan's
// measurements; this maps a target relL2 ceiling to a starting ratio.
float topk_ratio_for_relL2(float target_relL2);

// ---------------------------------------------------------------------------
// XMX joint_matrix QK / PV helpers — REAL device implementations (no stubs).
//
// Both are WHOLE-WORKGROUP cooperative device functions: every work-item of
// the calling workgroup must execute the same call (they contain grouped
// barriers and sub-group joint_matrix ops). All pointers must be device or
// local pointers. On host builds without the SYCL device compiler they
// return false so callers keep their scalar fallback.
//
// Tile plan: 16x16 bf16 joint_matrix tiles, f32 accumulators; QK^T splits
// D into 16-deep chunks; PV consumes P as bf16 (RNE).
//
// Caller guarantees for the device path:
//   * tq, tk <= 64; D % 16 == 0; tk % 16 == 0 (ragged edge blocks fall back
//     to the scalar path inside the fused kernel)
//   * QK: lds >= 64 so partial edge tiles stay inside the padded score
//     buffer; K rows [0,tk) x D cols must be in bounds at k_tile
//   * PV: out_tile is the persistent f32 accumulator (loaded/stored per tile)
// ---------------------------------------------------------------------------

// QK^T: q_tile [TQ, D] bf16 (row stride D) × k_tile^T [D, TK] bf16 (k_tile
// is [TK, D] row-major, stride D) → scores [TQ, TK] f32 (overwrite, scaled
// by attn_scale). Returns true on the device path.
bool xmx_qk_bf16(const __hip_bfloat16* q_tile, int32_t tq,
                 const __hip_bfloat16* k_tile, int32_t tk,
                 int32_t D, float attn_scale,
                 float* scores, int32_t lds,
                 const nd_item<1>& it, std::string* err = nullptr);

// PV: P [TQ, TK] × v_tile [TK, D] bf16 → out_tile [TQ, D] f32 (accumulate).
// DESTRUCTIVE: on the device path the f32 `scores` buffer is quantized
// in place to bf16 P (XMX bf16 pipe requirement) before the multiply —
// the f32 values are destroyed. On host builds the buffer is untouched and
// the call returns false.
bool xmx_pv_bf16(const float* scores, int32_t tq, int32_t tk,
                 const __hip_bfloat16* v_tile, int32_t D,
                 float* out_tile, int32_t ldo,
                 const nd_item<1>& it, std::string* err = nullptr);

// ---------------------------------------------------------------------------
// Prep launch (block means + proxy scores) — runs once per layer before the
// fused attention kernel. Kernels see device pointers only.
// ---------------------------------------------------------------------------
sycl::event launch_sparse_prep_xpu(
    queue& q,
    const void* q_bf16, int64_t q_stride,
    const void* k_bf16, int64_t k_stride,
    const void* v_bf16, int64_t v_stride,
    void* workspace, size_t workspace_bytes,
    int32_t S_q, int32_t S_kv, int32_t H,
    const SparseAttnConfig& cfg);

// Host-side gate for the XMX joint_matrix path: true when the queue's device
// can run the fused kernel's joint_matrix configuration (GPU, >= 64 KiB SLM).
// When false, launch_attn_sparse_xpu still runs — every block takes the
// scalar sub-group path inside the same kernel.
bool sparse_xmx_available(const queue& q);

}  // namespace xpu_sparse_attn
