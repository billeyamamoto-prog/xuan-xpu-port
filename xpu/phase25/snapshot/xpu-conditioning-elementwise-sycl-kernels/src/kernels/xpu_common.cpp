// xpu_common.cpp — shared reference helpers for conditioning + elementwise
// SYCL kernels. C++20 reference implementations used on the host for
// validation; on B70 these become SYCL device kernels reading device pointers
// only.
//
// Includes bf16 RNE, FP32 GEMM, RMSNorm, SwiGLU, RoPE reference helpers.
// Original code, Apache-2.0, derivative of items 40/44.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#include "xpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

void ref_gemm_f32acc_f32bias_bf16out(const __hip_bfloat16* A,
                                      const __hip_bfloat16* W,
                                      const __hip_bfloat16* bias,
                                      __hip_bfloat16* C,
                                      int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const __hip_bfloat16* Ar = A + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const __hip_bfloat16* Wr = W + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += bf16_to_f32(Ar[k].bits) * bf16_to_f32(Wr[k].bits);
            }
            if (bias) acc += bf16_to_f32(bias[n].bits);  // f32 fused bias
            Cr[n] = f32_to_bf16(acc);  // single bf16 RNE cast
        }
    }
}

void ref_rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                       __hip_bfloat16* y, int32_t rows, int32_t cols,
                       float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const __hip_bfloat16* xr = x + static_cast<size_t>(r) * cols;
        __hip_bfloat16* yr = y + static_cast<size_t>(r) * cols;
        double sq = 0.0;
        for (int32_t d = 0; d < cols; ++d) {
            float v = bf16_to_f32(xr[d].bits);
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / cols) + eps);
        for (int32_t d = 0; d < cols; ++d) {
            float v = bf16_to_f32(xr[d].bits) * rstd;
            if (w) v *= bf16_to_f32(w[d].bits);
            yr[d] = f32_to_bf16(v);  // single bf16 RNE cast
        }
    }
}

void ref_swiglu_bf16(const __hip_bfloat16* gate, const __hip_bfloat16* up,
                      __hip_bfloat16* out, int32_t rows, int32_t ffn) {
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    for (int64_t i = 0; i < total; ++i) {
        float g = bf16_to_f32(gate[i].bits);
        float u = bf16_to_f32(up[i].bits);
        float silu = g / (1.0f + std::exp(-g));  // f32 silu
        out[i] = f32_to_bf16(silu * u);  // f32 mul, single bf16 RNE cast
    }
}

void ref_qk_rmsnorm_rope(__hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
                          int32_t rot_dim, const float* cos_f32,
                          const float* sin_f32, float eps) {
    const int32_t half_rot = rot_dim / 2;
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    for (int32_t s = 0; s < S; ++s) {
        __hip_bfloat16* row = qkv + static_cast<size_t>(s) * row_stride;
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t qk = 0; qk < 2; ++qk) {
                __hip_bfloat16* hd = (qk == 0) ? (row + static_cast<size_t>(h) * D)
                                               : (row + static_cast<size_t>(H + h) * D);
                // RMSNorm over D (f32 accumulation)
                double sq = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32(hd[d].bits);
                    sq += static_cast<double>(v) * static_cast<double>(v);
                }
                float rstd = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                for (int32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32(hd[d].bits) * rstd;
                    hd[d] = f32_to_bf16(v);  // bf16 RNE after norm
                }
                // Split-half RoPE on [0, rot_dim)
                for (int32_t d = 0; d < half_rot; ++d) {
                    float x0 = bf16_to_f32(hd[d].bits);
                    float x1 = bf16_to_f32(hd[d + half_rot].bits);
                    float c = cos_f32[static_cast<size_t>(s) * half_rot + d];
                    float sn = sin_f32[static_cast<size_t>(s) * half_rot + d];
                    hd[d] = f32_to_bf16(x0 * c - x1 * sn);
                    hd[d + half_rot] = f32_to_bf16(x0 * sn + x1 * c);
                }
                // [rot_dim, D): already bf16 from RMSNorm
            }
        }
    }
}
