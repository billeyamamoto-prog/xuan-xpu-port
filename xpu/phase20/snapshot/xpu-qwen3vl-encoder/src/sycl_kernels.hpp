// sycl_kernels.hpp — Qwen3-VL text encoder SYCL kernels (Intel XPU prototype).
//
// Kernels mirror xuan's kernels_qwen3vl (Apache-2.0):
//   embed_lookup, rmsnorm+ConvRot+INT8-quant, int8 ConvRot GEMM->bf16,
//   QK RMSNorm + 3D M-RoPE, GQA causal attention, SwiGLU+ConvRot+quant,
//   residual add, M-RoPE cos/sin table build.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here,
// so NOT compiled. Scalar SYCL for correctness; on B70 replace the GEMM /
// attention inner loops with ext::oneapi::experimental::matrix (joint_matrix,
// bf16 16x16x16 / 32x64x32) or oneDNN matmul.
//
// Port rules: kernels receive device pointers only; host pointers are used only
// to compute offsets; single kernel launch <= 98,304 work-items (enforced by
// batching the 1-D index space at <= 98,304 per launch).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_qwen3vl {
namespace kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// 1-D batched launcher: runs `body(g, total)` over [0, total) in batches of at
// most kMaxWorkItemsPerLaunch work-items per launch. Honors the port cap.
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
// embed_lookup_bf16_to_f32: token ids [S] -> hidden [S, hidden] (fp32 residual)
// ---------------------------------------------------------------------------
void launch_embed_lookup_bf16_to_f32(queue& q,
    const __hip_bfloat16* embed_weight, const int32_t* token_ids,
    float* out_hidden, int32_t S, int32_t vocab_size, int32_t hidden_size);

// ---------------------------------------------------------------------------
// rmsnorm_f32_convrot_quant_i8:
//   x [S, K] (fp32 residual stream, bf16 storage) -> rmsnorm -> H(x) (Hadamard
//   ConvRot, group_size) -> rowwise int8 quant (scale = max|.|/127, rintf,
//   clamp [-127,127]) -> quant_a [pad(S,128), K] i8 + scale [S] f32.
//   Fused: rmsnorm + convrot + quant in one kernel to avoid materialising H(x).
// ---------------------------------------------------------------------------
void launch_rmsnorm_f32_convrot_quant_i8(queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a);

// ---------------------------------------------------------------------------
// gemm_i8_bf16: y = (int8_a [M,K] rowwise scale a_scale[M]) x (int8_w [N,K]
//   rowwise scale w_scale[N])  ->  y [M, N] bf16, fp32 acc.
//   Weight already Hadamard-rotated; activation rotated on the fly.
// ---------------------------------------------------------------------------
void launch_gemm_i8_bf16(queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    __hip_bfloat16* y_bf16,
    int32_t M, int32_t N, int32_t K, bool tiled_a);

// ---------------------------------------------------------------------------
// qk_rmsnorm_mrope_bf16: per-head QK rmsnorm + 3D M-RoPE (split-half,
//   interleaved, sections mrope_section) in place on q [S, q_dim], k [S, kv_dim].
//   cos/sin [S, head_dim/2] f32 precomputed by launch_build_mrope_cos_sin_f32.
// ---------------------------------------------------------------------------
void launch_qk_rmsnorm_mrope_bf16(queue& q,
    __hip_bfloat16* q_bf16, __hip_bfloat16* k_bf16,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    const float* cos_f32, const float* sin_f32,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float eps, const std::vector<int32_t>& mrope_section);

// ---------------------------------------------------------------------------
// build_mrope_cos_sin_f32: cos/sin tables [S, head_dim/2] from position_ids
//   [3, S] (or nullptr for 0..S-1). Matches ComfyUI precompute_freqs_cis.
// ---------------------------------------------------------------------------
void launch_build_mrope_cos_sin_f32(queue& q,
    const int64_t* position_ids_3xs,
    float* cos_out, float* sin_out,
    int32_t S, int32_t head_dim, float rope_theta,
    int32_t sec0, int32_t sec1, int32_t sec2, bool interleaved);

// ---------------------------------------------------------------------------
// gqa_causal_attn_wmma_bf16: GQA causal flash attention, bf16, fp32 acc.
//   q [S, num_heads*head_dim], k/v [S, num_kv_heads*head_dim], out [S, q_dim].
// ---------------------------------------------------------------------------
void launch_gqa_causal_attn_wmma_bf16(queue& q,
    const __hip_bfloat16* q_bf16, const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16, __hip_bfloat16* out_bf16,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, float scale, bool causal);

// ---------------------------------------------------------------------------
// swiglu_convrot_quant_i8: silu(gate)*up [S, I] -> ConvRot -> int8 quant ->
//   quant_a + scale. (Used before down_proj.)
// ---------------------------------------------------------------------------
void launch_swiglu_convrot_quant_i8(queue& q,
    const __hip_bfloat16* gate_bf16, const __hip_bfloat16* up_bf16,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t I, int32_t group_size, bool tiled_a);

// ---------------------------------------------------------------------------
// residual_add_bf16_to_f32: hidden_f32 [S, K] += bf16(delta) (fp32 acc)
// ---------------------------------------------------------------------------
void launch_residual_add_bf16_to_f32(queue& q,
    float* hidden_f32, const __hip_bfloat16* delta, int32_t S, int32_t K);

// ---------------------------------------------------------------------------
// o_proj activation helper (phase 18): attention output is bf16 but the int8
// ConvRot GEMM takes int8 activations.  Rotate (Hadamard ConvRot) + rowwise
// quantize the bf16 activation [S, K] -> int8 [S, K] + per-row f32 scale,
// matching the activation quantization the non-XMX fallback path expects.
// ---------------------------------------------------------------------------
void launch_convrot_quant_i8_bf16(queue& q,
    const __hip_bfloat16* x_bf16, int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, bool tiled_a);

// ---------------------------------------------------------------------------
// dtype casts
// ---------------------------------------------------------------------------
void launch_f32_to_bf16(queue& q, const float* src, __hip_bfloat16* dst, int64_t n);
void launch_bf16_to_f32(queue& q, const __hip_bfloat16* src, float* dst, int64_t n);

}  // namespace kernels
}  // namespace xpu_qwen3vl
