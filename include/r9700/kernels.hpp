#pragma once
#include "r9700/types.hpp"

namespace r9700::kernels {

// --- 1. Regular Hadamard ConvRot + Fused Epilogue/Prologue Quantization ---
// out_q_i8: [M_pad, K] (if tiled_a=true and K % 64 == 0, M_pad is 128-row tile-aligned; otherwise M_pad == S)
// out_scale_f32: [S]
// Requires K % 8 == 0 and group_size in {0, 64, 256} dividing K.
void launch_fused_rmsnorm_mod_convrot_quant_i8(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,   // [n_mod_rows, K]
    const __hip_bfloat16* scale_table,   // [n_mod_rows, K]
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size,
    float eps, bool tiled_a, hipStream_t stream,
    int32_t row_offset = 0);

// fc1_bf16: [S, 2 * K_out], gate = first half, up = second half -> silu(gate) * up -> ConvRot -> INT8
void launch_fused_swiglu_convrot_quant_i8(
    const __hip_bfloat16* fc1_bf16,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K_out, int32_t group_size,
    bool tiled_a, hipStream_t stream);

// General ConvRot + Rowwise INT8 quantization (optional fused SiLU, used by adaln_proj and out_proj)
void launch_convrot_quant_i8(
    const __hip_bfloat16* x,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M, int32_t K, int32_t group_size,
    bool apply_silu, bool tiled_a, hipStream_t stream);

// --- 2. Native gfx1201 Wave32 WMMA INT8 GEMM / GEMV ---
// Returns byte capacity required for pre-tiled INT8 weights (matching 128x64 tile geometry).
size_t tiled_weight_i8_bytes(int32_t N, int32_t K);
int32_t tiled_a_padded_rows(int32_t M);

void launch_repack_weight_i8_tiled(
    const int8_t* w_rowmajor,
    int8_t* w_tiled,
    int32_t N, int32_t K, hipStream_t stream);

// Computes out_bf16[M, N] = (a_i8 @ b_i8^T) * a_scale[m] * b_scale[n] + bias[n].
// Automatically dispatches high-bandwidth GEMV for M <= 8 (when layout-compatible)
// or native Wave32 16x16x16 WMMA 128x128x64 tiles.
void launch_gemm_i8_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream);

// --- 3. Fused QK RMSNorm + Partial Split-Half RoPE & Segmented Gated Residual ---
// qkv_bf16: [S, 3 * H * D] (updates Q and K in-place across the first 2*H*D columns; V is untouched)
// cos_f32 / sin_f32: [S, rot_dim / 2]
void launch_qk_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream);

// x[a:b] += delta[a:b] * gate_table[mod_row]
void launch_segmented_gated_residual_inplace(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int32_t S, int32_t K, hipStream_t stream,
    int32_t row_offset = 0);

// --- 4. Native gfx1201 Wave32 WMMA Attention (Dense & Spark/Sol) ---
// q / k / v support custom row_stride_elems (e.g. slicing packed QKV [S, 3*H*D] directly without copies).
struct AttnQKVDesc {
    const __hip_bfloat16* q;
    const __hip_bfloat16* k;
    const __hip_bfloat16* v;
    int64_t row_stride_elems; // e.g. 3 * H * D for packed QKV, or H * D for standalone buffers
};

size_t attn_workspace_bytes(int32_t S, int32_t H, int32_t D, bool sparse);

// Computes full-KV attention for query rows [q_row_start, S); rows [0, q_row_start) in out_bf16 are preserved.
void launch_attn_dense_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    int32_t q_row_start = 0);

// Computes Spark sparse + pooled-tail attention for query rows [q_row_start, S) (preserving out_bf16[0..q_row_start));
// transparently falls back to launch_attn_dense_wmma when NK = ceil(S / 64) > 2048.
void launch_attn_spark_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0);

} // namespace r9700::kernels
