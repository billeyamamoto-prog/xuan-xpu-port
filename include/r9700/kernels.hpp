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
struct GemmFusedGatedResidualDesc {
    __hip_bfloat16* x_inout = nullptr;        // [M, N] updated in-place: bf16(x + bf16(gemm_out) * gate)
    const __hip_bfloat16* gate_table = nullptr; // [n_mod_rows, N]
    const ModSegment* segments_dev = nullptr;
    int32_t n_segments = 0;
    int32_t row_offset = 0;
};

void launch_gemm_i8_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res = nullptr);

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

// Single-tensor (Q or K) in-place per-head RMSNorm + Partial Split-Half RoPE with custom row stride
// (e.g. Q [S_q, H*D] with row_stride_elems = H*D, or K inside KV [c_len, 2*H*D] with row_stride_elems = 2*H*D).
void launch_single_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* norm_w,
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
size_t attn_kv_workspace_bytes(int32_t S_kv, int32_t H, int32_t D, bool sparse);
size_t attn_q_chunk_workspace_bytes(int32_t max_q_rows, int32_t S_kv, int32_t H, int32_t D, bool sparse);

// Computes full-KV attention for query rows [q_row_start, S); rows [0, q_row_start) in out_bf16 are preserved.
void launch_attn_dense_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, hipStream_t stream,
    int32_t q_row_start = 0);

// Computes Spark sparse + pooled-tail attention for query rows [q_row_start, S) (preserving out_bf16[0..q_row_start));
// supports NK = ceil(S / 64) up to 65535 (S <= 4,194,240) natively on gfx1201 Wave32 WMMA.
void launch_attn_spark_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16, // [S, H * D] contiguous
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0);

// Chunked KV + Q-chunked Dense/Spark Attention entrypoints for ultra-long sequences (zero full-QKV bloat)
void launch_attn_kv_stats_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t H, int32_t D,
    int32_t stat_slot_base, int32_t stat_slots_per_chunk,
    hipStream_t stream);

void launch_attn_kv_reduce_stats(
    void* kv_workspace,
    int32_t S_kv, int32_t H, int32_t D,
    int32_t total_stat_slots,
    hipStream_t stream);

void launch_attn_preprocess_kv_chunk(
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    int64_t row_stride_elems,
    void* kv_workspace,
    int32_t chunk_rows, int32_t S_kv, int32_t H, int32_t D,
    int32_t kv_row_start, bool write_block_stats,
    hipStream_t stream);

void launch_attn_dense_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16, // [S_q, H * D] contiguous
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, hipStream_t stream);

void launch_attn_spark_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16, // [S_q, H * D] contiguous
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream);

} // namespace r9700::kernels
