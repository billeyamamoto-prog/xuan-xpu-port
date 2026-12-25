// xpu_common.hpp — shared reference helpers for LoRA fold / Stage C SYCL kernels.
// C++20 reference implementations used on the host for validation; on B70 these
// become SYCL device kernels reading device pointers only.
//
// Includes bf16 RNE, Hadamard ConvRot, INT8 quant/dequant, FP32 GEMM.
// Original code, Apache-2.0, derivative of xuan's LoRA fold / upscaler design.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#pragma once

#include "bf16_rne.hpp"

#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Reference: dequant INT8 -> FP32 (rotated domain): W_rot[n,k] = int8 * scale[n]
// ---------------------------------------------------------------------------
void ref_dequant_int8_rot(const int8_t* qdata, float* w_rot_f32,
                          const float* scale, int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// Reference: normalized Hadamard ConvRot on groups of G: T(x) = H(x)/sqrt(G),
// self-inverse (T·T = I). In-place on w[N, K], per row per group.
// ---------------------------------------------------------------------------
void ref_hadamard_convrot_f32(float* w, int32_t N, int32_t K, int32_t group);

// ---------------------------------------------------------------------------
// Reference: GEMM delta[n,k] = (alpha/rank) * sum_r B[n,r] * A[r,k]
//   A [rank, K] bf16, B [N, rank] bf16, FP32 accumulation, k-order contiguous.
// ---------------------------------------------------------------------------
void ref_gemm_delta_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B,
                         float* delta, int32_t N, int32_t K, int32_t rank,
                         float alpha_over_rank);

// ---------------------------------------------------------------------------
// Reference: add delta in place: w_orig += delta (FP32)
// ---------------------------------------------------------------------------
void ref_add_delta_inplace(float* w_orig, const float* delta,
                           int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// Reference: quantize + pack raw INT8 [N, K] (per-row amax scale, clamp [-127,127]).
//   Tiled btiled packing layout handled by item 31 repack kernel; here raw [N,K].
// ---------------------------------------------------------------------------
void ref_quant_pack_int8(int8_t* qdata, const float* w_rot_f32,
                         int32_t N, int32_t K);
