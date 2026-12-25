// sycl_kernels.hpp — Cross-attention / grounding SYCL kernel declarations.
//
// Cross-attention: Q [S, H, D], K [S_ref, H, D], V [S_ref, H, D] -> out [S, H, D].
// Online softmax for numerical stability. KV cache store for sharing with self-attn.
//
// Original code, Apache-2.0, derivative of xuan's attention design and public
// ComfyUI attention semantics.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Scalar SYCL
// correctness-first; on B70 replace QK/attention inner loops with XMX joint_matrix
// or oneDNN matmul.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by batching).
#pragma once

#include <string>

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_cross_attn_grounding {
namespace kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;
constexpr size_t kDefaultLocal = 256;

template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = kDefaultLocal) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        int64_t count = std::min<int64_t>(cap, total - base);
        size_t global = static_cast<size_t>(((count + local_size - 1) / local_size) * local_size);
        q.submit([&](handler& cgh) {
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

// ---------------------------------------------------------------------------
// Cross-attention: out[s,h,:] = softmax(Q[s,h,:] @ K[:,h,:]^T / sqrt(D)) @ V[:,h,:]
//   Q: [S, num_heads, head_dim]  (DiT hidden, projected)
//   K: [S_ref, num_heads, head_dim]  (reference latent, projected)
//   V: [S_ref, num_heads, head_dim]
//   out: [S, num_heads, head_dim]
//   Online softmax (two-pass: compute m,d then weighted sum).
// ---------------------------------------------------------------------------
void launch_cross_attention(queue& q,
    const float* q_ptr, const float* k, const float* v,
    float* out,
    int32_t S, int32_t S_ref, int32_t D,
    int32_t num_heads, int32_t head_dim,
    float attn_scale, std::string* err = nullptr);

// ---------------------------------------------------------------------------
// KV cache store: copy K/V to cached buffers for self-attention sharing.
//   k: [S_ref, ref_hidden], v: [S_ref, ref_hidden]
//   out_k, out_v: cached copies (same shape)
// ---------------------------------------------------------------------------
void launch_kv_cache_store(queue& q,
    const float* k, const float* v,
    float* out_k, float* out_v,
    int64_t numel, std::string* err = nullptr);

// ---------------------------------------------------------------------------
// Residual add: out += alpha * delta (elementwise, fp32)
// ---------------------------------------------------------------------------
void launch_residual_add(queue& q,
    float* out, const float* delta, float alpha,
    int64_t numel, std::string* err = nullptr);

}  // namespace kernels
}  // namespace xpu_cross_attn_grounding
