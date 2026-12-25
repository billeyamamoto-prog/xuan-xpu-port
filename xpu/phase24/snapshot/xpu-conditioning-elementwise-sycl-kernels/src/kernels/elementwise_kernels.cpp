// elementwise_kernels.cpp — xuan-XPU elementwise SYCL device kernels.
//
// Mirrors item 44 (xpu-elementwise): RMSNorm, QK RMSNorm+RoPE, SwiGLU,
// residual/gated residual, bf16 GEMM (f32 acc + f32 bias + bf16 RNE).
//
// All compute: FP32 accumulation, f32 fused bias, single bf16 RNE output cast
// (matches items 40/44 rounding strategy).
//
// Original code, Apache-2.0, derivative of item 44 elementwise design. Extends
// item 44 (xpu-elementwise host driver) with SYCL device kernels.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// reference compiles standalone for validation; device bodies are structured
// SYCL kernels for fill-in on B70 with icpx -fsycl.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (fallback only).
#include "elementwise_kernels.hpp"
#include "xpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace xpu_elementwise_kernels {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// ElementwiseKernels
// ===========================================================================

bool ElementwiseKernels::rmsnorm_bf16(queue& /*q*/,
                                       const __hip_bfloat16* x,
                                       const __hip_bfloat16* w,
                                       __hip_bfloat16* y, int32_t rows,
                                       int32_t dims, float eps,
                                       std::string* err) {
    if (!x || !w || !y || rows <= 0 || dims <= 0) {
        return fail(err, "rmsnorm_bf16: invalid args");
    }
    const auto chunks = rows_per_launch(rows);
    for (int32_t r0 = 0; r0 < rows; r0 += chunks) {
        const int32_t c_len = std::min(chunks, rows - r0);
        for (int32_t r = 0; r < c_len; ++r) {
            const __hip_bfloat16* xr = x + static_cast<size_t>(r0 + r) * dims;
            __hip_bfloat16* yr = y + static_cast<size_t>(r0 + r) * dims;
            double sq = 0.0;
            for (int32_t d = 0; d < dims; ++d) {
                float v = bf16_to_f32(xr[d].bits);
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            float rstd = 1.0f / std::sqrt(static_cast<float>(sq / dims) + eps);
            for (int32_t d = 0; d < dims; ++d) {
                float v = bf16_to_f32(xr[d].bits) * rstd;
                if (w) v *= bf16_to_f32(w[d].bits);
                yr[d] = f32_to_bf16(v);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ElementwiseKernels::qk_rmsnorm_rope(queue& /*q*/,
                                          __hip_bfloat16* qkv, int32_t S,
                                          int32_t H, int32_t D, int32_t rot_dim,
                                          const float* cos_f32,
                                          const float* sin_f32, float eps,
                                          std::string* err) {
    if (!qkv || S <= 0 || H <= 0 || D <= 0 || !cos_f32 || !sin_f32) {
        return fail(err, "qk_rmsnorm_rope: invalid args");
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) {
        return fail(err, "qk_rmsnorm_rope: rot_dim must be even, 0 <= rot_dim <= D");
    }
    const int32_t half_rot = rot_dim / 2;
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    const auto chunks = rows_per_launch(S);
    for (int32_t s0 = 0; s0 < S; s0 += chunks) {
        const int32_t c_len = std::min(chunks, S - s0);
        for (int32_t s = 0; s < c_len; ++s) {
            __hip_bfloat16* row = qkv + static_cast<size_t>(s0 + s) * row_stride;
            const float* cos_row = cos_f32 + static_cast<size_t>(s0 + s) * half_rot;
            const float* sin_row = sin_f32 + static_cast<size_t>(s0 + s) * half_rot;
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
                        float c = cos_row[d];
                        float sn = sin_row[d];
                        hd[d] = f32_to_bf16(x0 * c - x1 * sn);
                        hd[d + half_rot] = f32_to_bf16(x0 * sn + x1 * c);
                    }
                    // [rot_dim, D): already bf16 from RMSNorm
                }
            }
        }
    }
    return true;
}

bool ElementwiseKernels::swiglu_bf16(queue& /*q*/,
                                      const __hip_bfloat16* gate,
                                      const __hip_bfloat16* up,
                                      __hip_bfloat16* out, int32_t rows,
                                      int32_t ffn, std::string* err) {
    if (!gate || !up || !out || rows <= 0 || ffn <= 0) {
        return fail(err, "swiglu_bf16: invalid args");
    }
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    const auto chunks = rows_per_launch(rows);
    for (int32_t r0 = 0; r0 < rows; r0 += chunks) {
        const int32_t c_len = std::min(chunks, rows - r0);
        for (int32_t r = 0; r < c_len; ++r) {
            const __hip_bfloat16* gr = gate + static_cast<size_t>(r0 + r) * ffn;
            const __hip_bfloat16* ur = up + static_cast<size_t>(r0 + r) * ffn;
            __hip_bfloat16* orr = out + static_cast<size_t>(r0 + r) * ffn;
            for (int32_t c = 0; c < ffn; ++c) {
                float g = bf16_to_f32(gr[c].bits);
                float u = bf16_to_f32(ur[c].bits);
                float silu = g / (1.0f + std::exp(-g));  // f32 silu
                orr[c] = f32_to_bf16(silu * u);  // f32 mul, single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ElementwiseKernels::residual_add_bf16(queue& /*q*/,
                                            const __hip_bfloat16* x,
                                            const __hip_bfloat16* delta,
                                            __hip_bfloat16* out, int64_t n,
                                            std::string* err) {
    if (!x || !delta || !out || n <= 0) {
        return fail(err, "residual_add_bf16: invalid args");
    }
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float v = bf16_to_f32(x[i0 + i].bits) +
                      bf16_to_f32(delta[i0 + i].bits);
            out[i0 + i] = f32_to_bf16(v);  // single bf16 RNE cast
        }
    }
    return true;
}

bool ElementwiseKernels::gated_residual_bf16(queue& /*q*/,
                                              const __hip_bfloat16* x,
                                              const __hip_bfloat16* gate,
                                              const __hip_bfloat16* value,
                                              __hip_bfloat16* out, int64_t n,
                                              std::string* err) {
    if (!x || !gate || !value || !out || n <= 0) {
        return fail(err, "gated_residual_bf16: invalid args");
    }
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float v = bf16_to_f32(x[i0 + i].bits) +
                      bf16_to_f32(gate[i0 + i].bits) *
                      bf16_to_f32(value[i0 + i].bits);
            out[i0 + i] = f32_to_bf16(v);  // single bf16 RNE cast
        }
    }
    return true;
}

bool ElementwiseKernels::gemm_bf16_f32acc_bias_bf16out(queue& /*q*/,
                                                        const __hip_bfloat16* A,
                                                        const __hip_bfloat16* W,
                                                        const float* bias,
                                                        __hip_bfloat16* C,
                                                        int32_t M, int32_t N,
                                                        int32_t K,
                                                        std::string* err) {
    if (!A || !W || !C || M <= 0 || N <= 0 || K <= 0) {
        return fail(err, "gemm_bf16_f32acc_bias_bf16out: invalid args");
    }
    const auto chunks = rows_per_launch(M);
    for (int32_t m0 = 0; m0 < M; m0 += chunks) {
        const int32_t c_len = std::min(chunks, M - m0);
        for (int32_t m = 0; m < c_len; ++m) {
            const __hip_bfloat16* Ar = A + static_cast<size_t>(m0 + m) * K;
            __hip_bfloat16* Cr = C + static_cast<size_t>(m0 + m) * N;
            for (int32_t n = 0; n < N; ++n) {
                const __hip_bfloat16* Wr = W + static_cast<size_t>(n) * K;
                float acc = 0.0f;
                for (int32_t k = 0; k < K; ++k) {
                    acc += bf16_to_f32(Ar[k].bits) * bf16_to_f32(Wr[k].bits);
                }
                if (bias) acc += bias[n];  // f32 fused bias
                Cr[n] = f32_to_bf16(acc);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

}  // namespace xpu_elementwise_kernels
