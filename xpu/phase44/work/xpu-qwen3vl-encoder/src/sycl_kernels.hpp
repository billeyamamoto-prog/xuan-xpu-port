// sycl_kernels.hpp — Qwen3-VL text encoder SYCL kernels (Intel XPU prototype).
//
// Phase 26 rewrite for the REAL MiniMax-H3 TE weights
// (qwen3vl_32b_minimax_h3_int8_convrot.safetensors):
//   * int8_tensorwise ConvRot with convrot_groupsize = 256 and the REGULAR
//     Hadamard matrix (comfy-kitchen h4 kron h4 ... / sqrt(gs)), not the
//     Sylvester/Walsh butterfly the phase-25 prototype used;
//   * fp32 activation stream (the ComfyUI gold runs the hidden stream in
//     float32: int8 linear out_dtype = x.dtype = fp32, RMSNorm/RoPE/SDPA fp32);
//   * no 16384-element stack cap (K up to 25600 — the prototype kernels
//     silently returned on intermediate_size);
//   * the QK RMSNorm + M-RoPE kernel is actually implemented (was a no-op);
//   * gemm no longer double-rotates the activation (the quantize kernel
//     already rotated it).
//
// Original code, Apache-2.0. Port rules: kernels receive device pointers only;
// single kernel launch <= 98,304 work-items (for_each_1d batching).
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

// phase 44: same batching, but every launch DEPENDS ON `dep` (the producer
// event, e.g. the joint_matrix GEMM that wrote the accumulator scratch).
// Without this the unpack only happens to be ordered on an in-order queue;
// a default-constructed sycl::queue is OUT-OF-ORDER (verified on B70,
// is_in_order()==0), which produced a launch-2 unpack/GEMM race
// (bf16 M=32/N=99200: 56 corrupted tiles that shift between runs).
template <typename Fn>
void for_each_1d_dep(queue& q, int64_t total, event dep, Fn&& body,
                     size_t local_size = kDefaultLocal) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        int64_t count = std::min<int64_t>(cap, total - base);
        size_t global = static_cast<size_t>(((count + local_size - 1) / local_size) * local_size);
        q.submit([&](handler& cgh) {
            cgh.depends_on(dep);
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

// ---------------------------------------------------------------------------
// embed_lookup_bf16_to_f32: token ids [S] -> hidden [S, hidden] (fp32 stream)
// ---------------------------------------------------------------------------
void launch_embed_lookup_bf16_to_f32(queue& q,
    const __hip_bfloat16* embed_weight, const int32_t* token_ids,
    float* out_hidden, int32_t S, int32_t vocab_size, int32_t hidden_size);

// ---------------------------------------------------------------------------
// rmsnorm_f32_convrot_quant_i8:
//   x [S, K] fp32 -> rmsnorm (fp32, weight bf16) -> regular-Hadamard ConvRot
//   (group_size 64|256, normalized 1/sqrt(gs)) -> rowwise int8 quant
//   (scale = max|.|/127, rintf, clamp [-127,127]) -> out_q_i8 [S, K] + scale [S].
// ---------------------------------------------------------------------------
void launch_rmsnorm_f32_convrot_quant_i8(queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a);

// ---------------------------------------------------------------------------
// convrot_quant_i8_f32: x [S, K] fp32 -> regular-Hadamard ConvRot -> rowwise
//   int8 quant. Used for o_proj (attention output fp32) and after SwiGLU.
// ---------------------------------------------------------------------------
void launch_convrot_quant_i8_f32(queue& q,
    const float* x_f32, int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, bool tiled_a);

// ---------------------------------------------------------------------------
// gemm_i8_f32: y [M, N] fp32 = (a_i8 [M,K] * a_scale[M]) x (w_i8 [N,K] *
//   w_scale[N]).  Activation is ALREADY rotated+quantized by the preceding
//   quantize kernel; weight is already rotated.  fp32 accumulation.
// ---------------------------------------------------------------------------
void launch_gemm_i8_f32(queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    float* y_f32,
    int32_t M, int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// phase 26 gold-faithful path (matches ComfyUI int8_tensorwise with
// quantize_input=False: the weight is dequantised to fp32, no activation
// int8 quantisation):
//   rmsnorm_f32_convrot_f32 : x [S,K] fp32 -> rmsnorm (fp32) -> regular-Hadamard
//       ConvRot -> out_rot [S,K] fp32.
//   convrot_rotate_f32      : x [S,K] fp32 -> regular-Hadamard ConvRot -> out.
//   swiglu_convrot_f32      : silu(gate)*up [S,I] fp32 -> ConvRot -> out fp32.
//   gemm_f32_i8w            : y [M,N] fp32 = sum_k a_f32[m,k] * (w_i8[n,k] *
//       w_scale[n]); a is the rotated activation, w is the already-rotated
//       int8 ConvRot weight.  Algebraically == linear(x, dequant(w)) (fp32).
// ---------------------------------------------------------------------------
void launch_rmsnorm_f32_convrot_f32(queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w, float* out_rot_f32,
    int32_t S, int32_t K, int32_t group_size, float eps);

void launch_convrot_rotate_f32(queue& q,
    const float* x_f32, float* out_rot_f32,
    int32_t S, int32_t K, int32_t group_size);

void launch_swiglu_convrot_f32(queue& q,
    const float* gate_f32, const float* up_f32, float* out_rot_f32,
    int32_t S, int32_t I, int32_t group_size);

void launch_gemm_f32_i8w(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// phase 36 fast-path candidate: same math as launch_gemm_f32_i8w but one
// work-item computes kBlockN output columns for the same activation row
// (amortises the activation read; per-output accumulation order is unchanged,
// so the result is bit-identical to the scalar kernel).  + int8x4 loads.
// ---------------------------------------------------------------------------
void launch_gemm_f32_i8w_vec(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K);

// phase 36: ILP/unroll variants of gemm_f32_i8w (1 output / 2 outputs per
// work-item, 2-4 partial accumulators -> fp32 reassociation ~1e-7).
void launch_gemm_f32_i8w_ilp(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K);
void launch_gemm_f32_i8w_ilp2(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K);

// phase 36: coalesced k-chunk GEMM (atomic accumulate into zeroed y_f32).
void launch_gemm_f32_i8w_coal(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// qk_rmsnorm_mrope_f32: per-head QK RMSNorm (fp32) + 3D M-RoPE (split-half,
//   interleaved per ComfyUI precompute_freqs_cis) in place on q [S, q_dim]
//   and k [S, kv_dim] (fp32 stream).
// ---------------------------------------------------------------------------
void launch_qk_rmsnorm_mrope_f32(queue& q,
    float* q_f32, float* k_f32,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    const float* cos_f32, const float* sin_f32,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float eps);

// ---------------------------------------------------------------------------
// build_mrope_cos_sin_f32: cos/sin tables [S, head_dim/2] from position_ids
//   [3, S] (or nullptr for 0..S-1). ComfyUI interleaved M-RoPE semantics:
//   T freqs by default; axis 1 replaces freq idx % 3 == 1 and idx < sec1*3;
//   axis 2 replaces idx % 3 == 2 and idx < sec2*3.
// ---------------------------------------------------------------------------
void launch_build_mrope_cos_sin_f32(queue& q,
    const int64_t* position_ids_3xs,
    float* cos_out, float* sin_out,
    int32_t S, int32_t head_dim, float rope_theta,
    int32_t sec0, int32_t sec1, int32_t sec2, bool interleaved);

// ---------------------------------------------------------------------------
// gqa_causal_attn_f32: GQA causal attention, fp32 in/out (fp32 softmax,
//   fp32 accumulation), q [S, H*D], k/v [S, KVH*D], out [S, H*D].
// ---------------------------------------------------------------------------
void launch_gqa_causal_attn_f32(queue& q,
    const float* q_f32, const float* k_f32, const float* v_f32, float* out_f32,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float scale, bool causal);

// ---------------------------------------------------------------------------
// swiglu_convrot_quant_i8: silu(gate)*up [S, I] fp32 -> regular-Hadamard
//   ConvRot -> rowwise int8 quant -> quant_a + scale (used before down_proj).
// ---------------------------------------------------------------------------
void launch_swiglu_convrot_quant_i8(queue& q,
    const float* gate_f32, const float* up_f32,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t I, int32_t group_size, bool tiled_a);

// ---------------------------------------------------------------------------
// residual_add_f32: hidden_f32 [S, K] += delta [S, K] (fp32)
// ---------------------------------------------------------------------------
void launch_residual_add_f32(queue& q,
    float* hidden_f32, const float* delta_f32, int32_t S, int32_t K);

// ---------------------------------------------------------------------------
// dtype casts
// ---------------------------------------------------------------------------
void launch_f32_to_bf16(queue& q, const float* src, __hip_bfloat16* dst, int64_t n);
void launch_bf16_to_f32(queue& q, const __hip_bfloat16* src, float* dst, int64_t n);

// ---------------------------------------------------------------------------
// phase 37 (xmx fast path, experimental): int8 -> bf16 mirror for the bf16
// joint_matrix GEMM. EXACT for all 256 int8 values (bf16 has an 8-bit
// significand); no scale folding — the per-row w_scale is applied in fp32 in
// the GEMM unpack, matching the scalar kernel's single multiply.
// ---------------------------------------------------------------------------
void launch_i8_to_bf16_mirror(queue& q, const int8_t* w_i8, __hip_bfloat16* out_bf16,
                              int64_t n);

}  // namespace kernels
}  // namespace xpu_qwen3vl
