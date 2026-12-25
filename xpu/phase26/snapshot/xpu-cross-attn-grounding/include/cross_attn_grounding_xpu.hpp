// cross_attn_grounding_xpu.hpp — Grounding / Cross-Attention for DiT (Intel XPU SYCL).
//
// Cross-attention (CR) module: reference image latents (from VAE encode) are used as
// K/V, DiT hidden states as Q, producing cross-attention output that is added to DiT
// hidden via residual. Optionally shares K/V with self-attention in the same DiT block
// to avoid recomputation.
//
//   Q  : DiT hidden        [S,  hidden]  (from DiT)
//   K/V: reference latent  [S_ref, ref_dim]  (from VAE encode of reference image)
//   out: cross-attn output [S,  hidden]      (added to DiT hidden via residual)
//
// KV sharing: the K/V computed for cross-attention can be cached and reused by the
// DiT block's self-attention when dimensions match, saving recomputation.
//
// Original code, Apache-2.0, derivative of xuan's cross-attention / grounding design
// and public ComfyUI attention semantics (architecture facts; no ComfyUI code copied).
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Scalar SYCL
// correctness-first; on B70 replace the QK/attention inner loops with XMX joint_matrix
// or oneDNN matmul.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by batching); no weight overcommit; existing xpu/
// paths untouched (additive only).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_cross_attn_grounding {

using namespace sycl;

// ===========================================================================
// Configuration
// ===========================================================================

struct CrossAttnConfig {
    int32_t hidden_size = 0;          // DiT hidden size (Q dim)
    int32_t ref_hidden_size = 0;      // reference latent dim (K/V dim)
    int32_t num_heads = 0;            // number of attention heads
    int32_t head_dim = 0;             // per-head dim
    int32_t kv_heads = 0;             // KV heads (for GQA; 0 = same as num_heads)
    float attn_scale = 0.0f;          // 0 -> 1/sqrt(head_dim)
    bool share_kv_with_self_attn = false;  // share cross-attn K/V with DiT self-attn
    int32_t max_seq_len = 6144;       // max DiT sequence length
    int32_t max_ref_len = 1024;       // max reference latent length
};

// ===========================================================================
// Runtime buffers (device, caller-owned via VMM pool / single device buffer)
// ===========================================================================

struct CrossAttnBuffers {
    // Q from DiT hidden: [S, hidden]  (device, borrowed from DiT)
    const float* q_dev = nullptr;
    // K/V from reference latent: [S_ref, ref_hidden]  (device, borrowed from VAE encode)
    const float* k_dev = nullptr;
    const float* v_dev = nullptr;
    // Cross-attention output: [S, hidden]  (device, added to DiT hidden via residual)
    float* out_dev = nullptr;
    // Cached K/V for sharing with self-attention: [S_ref, ref_hidden] each
    float* cached_k_dev = nullptr;
    float* cached_v_dev = nullptr;
    int32_t S = 0;
    int32_t S_ref = 0;
    bool kv_cached = false;
};

// ===========================================================================
// Public API — CrossAttnGroundingXpu
// ===========================================================================

class CrossAttnGroundingXpu {
public:
    CrossAttnGroundingXpu() = default;
    ~CrossAttnGroundingXpu() = default;
    CrossAttnGroundingXpu(const CrossAttnGroundingXpu&) = delete;
    CrossAttnGroundingXpu& operator=(const CrossAttnGroundingXpu&) = delete;

    // Configure from probed dims. No GPU calls.
    bool configure(const CrossAttnConfig& cfg, std::string* err = nullptr);
    bool is_configured() const noexcept { return configured_; }
    const CrossAttnConfig& config() const noexcept { return cfg_; }

    // Worst-case device bytes for cross-attention (QK scratch + output + KV cache).
    size_t plan_device_bytes(int32_t S, int32_t S_ref) const;

    // Stage: bind device buffer, sub-allocate QK scratch + output + KV cache.
    // Single device copy of weights (none for pure cross-attn; projections are
    // borrowed from TE/VAE encode outputs).
    bool stage(queue& q, void* device_buffer, size_t device_bytes,
               std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // Cross-attention: out[s] = softmax(Q[s] @ K^T / sqrt(d)) @ V.
    // Q from DiT hidden, K/V from reference latent. Output added to DiT hidden
    // via residual by the caller.
    bool cross_attend(const float* q_dev, const float* k_dev, const float* v_dev,
                      float* out_dev, int32_t S, int32_t S_ref,
                      std::string* err = nullptr);

    // Cache K/V for sharing with DiT self-attention (avoids recomputation).
    // Returns pointers to cached K/V that the DiT block can use as its self-attn K/V.
    bool cache_kv_for_self_attn(const float* k_dev, const float* v_dev,
                                int32_t S_ref,
                                float** out_k_dev, float** out_v_dev,
                                std::string* err = nullptr);
    bool kv_cached() const noexcept { return kv_cached_; }

private:
    CrossAttnConfig cfg_{};
    bool configured_ = false;
    bool staged_ = false;
    bool kv_cached_ = false;
    queue* q_ = nullptr;

    // Sub-ranges inside caller's device buffer (computed by stage()).
    float* qk_scratch_dev_ = nullptr;   // [S, S_ref] FP32 QK scores (per head, chunked)
    float* out_dev_ = nullptr;          // [S, hidden] cross-attn output
    float* cached_k_dev_ = nullptr;     // [S_ref, ref_hidden]
    float* cached_v_dev_ = nullptr;     // [S_ref, ref_hidden]
    mutable size_t qk_scratch_bytes_ = 0;  // phase 17: assigned from const plan_device_bytes()
    mutable size_t out_bytes_ = 0;
    mutable size_t cached_kv_bytes_ = 0;
};

// Version string (bump on API/behavior change).
inline const char* kXpuCrossAttnGroundingVersion =
    "xpu-cross-attn-grounding v1.0.0 (2026-12-23)";

}  // namespace xpu_cross_attn_grounding
