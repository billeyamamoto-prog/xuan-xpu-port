// attn_sparse_xpu.hpp — Block-sparse Spark/Sol attention for Intel XPU (SYCL).
//
// Fused single-kernel block-sparse attention: proxy scores -> top-k block select ->
// online softmax over exact blocks -> pooled-tail merge -> epilogue, in ONE launch
// per layer (eliminates the per (head, q-block) sidecar launch overhead that
// dominated the current port at large S).
//
// Design follows xuan's fixed 64-token Spark/Sol variant (Apache-2.0,
// https://github.com/yixuzang01-design/xuan) architecture facts, plus the
// Spark-H3 ideas (arXiv:2611.24256: Spark-Reblock / Spark-Reweight) as options.
//
// Original code, Apache-2.0. Prototype source: this environment has no DPC++
// compiler / Arc B70, so it has NOT been compiled here; build and validate on
// the B70 with oneAPI DPC++ 2026.2 (see BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_sparse_attn {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct SparseAttnConfig {
    int32_t block_q = 64;        // query block size (tokens)   -- xuan uses 64
    int32_t block_kv = 64;       // key/value block size        -- xuan uses 64
    int32_t D = 128;             // head dimension              -- xuan uses 128
    float topk_ratio = 0.10f;    // fraction of KV blocks kept exact (Spark-H3: 0.10-0.20)
    int32_t topk_min = 4;        // at least this many exact blocks per q-block
    int32_t topk_cap = 64;       // at most this many (bounds SLM/work imbalance)
    int32_t sink_kv0 = 0;        // sink KV range [sink0, sink1) always exact
    int32_t sink_kv1 = 4;
    bool diagonal = true;        // include |kb - qb_diag| <= 1 blocks
    bool reweight_tail = false;  // Spark-Reweight style: global-mean-query calibrated tail bias
    // Work-item cap enforced by the port: total work-items per launch <= 98,304.
    // The driver caps concurrent workgroups at floor(98304 / threads_per_wg)
    // and lets each workgroup loop over multiple q-blocks.
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// One fused kernel launch per attention layer.
//
//   q_bf16      : [S_q, H, D] bf16, row_stride = q_row_stride (host pointer, staged to device by caller)
//   k_bf16, v_bf16: [S_kv, H, D] bf16
//   out_bf16    : [S_q, H, D] bf16
//   attn_scale  : 1/sqrt(D) (applied to QK logits)
//   workspace   : device buffer >= workspace_bytes() bytes, holding block means,
//                proxy scores, exact-block indices (see below). Caller owns it.
// Returns a SYCL event; caller waits/syncs as needed. All host pointers are only
// used to compute offsets; kernels receive device pointers only.
sycl::event launch_attn_sparse_xpu(
    queue& q,
    const void* q_bf16, int64_t q_row_stride,
    const void* k_bf16, const void* v_bf16, int64_t kv_row_stride,
    void* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H,
    float attn_scale,
    const SparseAttnConfig& cfg,
    void* workspace, size_t workspace_bytes);

// Worst-case device workspace bytes for (S_q, S_kv, H). Call before allocating.
size_t sparse_workspace_bytes(int32_t S_q, int32_t S_kv, int32_t H,
                              const SparseAttnConfig& cfg);

// Pure-host helper: choose top-k ratio from a quality budget (optional).
// relL2 vs dense scales roughly linearly with exact-block density in xuan's
// measurements; this maps a target relL2 ceiling to a starting ratio.
float topk_ratio_for_relL2(float target_relL2);

}  // namespace xpu_sparse_attn
