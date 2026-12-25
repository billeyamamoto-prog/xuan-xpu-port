// xpu_common.hpp — shared reference helpers for conditioning + elementwise
// SYCL kernels. C++20 reference implementations used on the host for
// validation; on B70 these become SYCL device kernels reading device pointers
// only.
//
// Includes bf16 RNE, FP32 GEMM, RMSNorm, SwiGLU, RoPE reference helpers.
// Original code, Apache-2.0, derivative of items 40/44.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#pragma once

#include "bf16_rne.hpp"

#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Reference: FP32-accumulated GEMM with f32 fused bias, bf16 RNE output.
//   C[M,N] = bf16_rne( A[M,K] @ W[N,K]^T + bias[N] )
// ---------------------------------------------------------------------------
void ref_gemm_f32acc_f32bias_bf16out(const __hip_bfloat16* A,
                                     const __hip_bfloat16* W,
                                     const __hip_bfloat16* bias,
                                     __hip_bfloat16* C,
                                     int32_t M, int32_t N, int32_t K);

// ---------------------------------------------------------------------------
// Reference: RMSNorm (bf16), f32 accumulation, single bf16 RNE output cast.
//   y[r] = bf16_rne( x[r] * rsqrt(mean(x^2) + eps) * w[r] )
// ---------------------------------------------------------------------------
void ref_rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                      __hip_bfloat16* y, int32_t rows, int32_t cols,
                      float eps);

// ---------------------------------------------------------------------------
// Reference: SwiGLU (bf16), f32 silu + f32 mul, single bf16 RNE output cast.
//   out[c] = bf16_rne( silu(gate[c]) * up[c] )
// ---------------------------------------------------------------------------
void ref_swiglu_bf16(const __hip_bfloat16* gate, const __hip_bfloat16* up,
                     __hip_bfloat16* out, int32_t rows, int32_t ffn);

// ---------------------------------------------------------------------------
// Reference: QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D]).
// Matches comfy_kitchen rms_rope_split_half_ bf16 rounding.
// ---------------------------------------------------------------------------
void ref_qk_rmsnorm_rope(__hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
                         int32_t rot_dim, const float* cos_f32,
                         const float* sin_f32, float eps);
