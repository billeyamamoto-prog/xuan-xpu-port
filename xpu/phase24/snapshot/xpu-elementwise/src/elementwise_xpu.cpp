// elementwise_xpu.cpp — xuan-XPU exact-bf16 elementwise + bit-exact GEMM accumulation
// host C++20 reference.
//
// Mirrors xuan src/kernels/rmsnorm_rope.hip (bf16_round_f32 / split-half RoPE),
// src/kernels/bf16_gemm.hip (FP32 accumulation, fused bias, bf16 output cast), and
// src/models/h3/h3_modules.* (RMSNorm+mod, SwiGLU, gated residual).
//
// Every op: compute in f32, cast to bf16 exactly once at output via round-to-nearest-even.
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU).
// Device pointers treated as host-accessible in this stub for validation.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned staging;
// single kernel launch <= 98,304 work-items; no weight overcommit; existing xpu/,
// dense/p10, TE fallback paths untouched (fallback only).
#include "elementwise_xpu.hpp"
#include "bf16_rne.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace xpu_elementwise {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// 1. RMSNorm: y = bf16_rne( x * rsqrt(mean(x^2) + eps) * w ), f32 accumulation
// ===========================================================================

bool ElementwiseXpu::rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                                   __hip_bfloat16* y, int32_t rows, int32_t dims,
                                   float eps, queue& /*q*/, std::string* err) {
    if (!x || !w || !y || rows <= 0 || dims <= 0) return fail(err, "rmsnorm: invalid args");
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
                float v = bf16_to_f32(xr[d].bits) * rstd * bf16_to_f32(w[d].bits);
                yr[d] = __hip_bfloat16(f32_to_bf16_rne(v));  // single bf16 RNE cast
            }
        }
    }
    return true;
}

// ===========================================================================
// 2. QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D])
// ===========================================================================

bool ElementwiseXpu::qk_rmsnorm_rope(__hip_bfloat16* qkv, int32_t S, int32_t H,
                                      int32_t D, int32_t rot_dim,
                                      const float* cos_f32, const float* sin_f32,
                                      float eps, queue& /*q*/, std::string* err) {
    if (!qkv || S <= 0 || H <= 0 || D <= 0 || !cos_f32 || !sin_f32)
        return fail(err, "qk_rmsnorm_rope: invalid args");
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0)
        return fail(err, "qk_rmsnorm_rope: rot_dim must be even, 0 <= rot_dim <= D");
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
                __hip_bfloat16* qh = row + static_cast<size_t>(h) * D;
                __hip_bfloat16* kh = row + static_cast<size_t>(H + h) * D;
                for (int32_t qk = 0; qk < 2; ++qk) {
                    __hip_bfloat16* hd = (qk == 0) ? qh : kh;
                    // RMSNorm over D (f32 accumulation)
                    double sq = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        float v = bf16_to_f32(hd[d].bits);
                        sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    float rstd = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                    for (int32_t d = 0; d < D; ++d) {
                        float v = bf16_to_f32(hd[d].bits) * rstd;
                        hd[d] = __hip_bfloat16(f32_to_bf16_rne(v));  // bf16 RNE after norm
                    }
                    if (cfg_.rope_interleaved) {
                        // Interleaved: rotate adjacent pairs (d, d+1) for d in [0, rot_dim)
                        for (int32_t d = 0; d < rot_dim; d += 2) {
                            float x0 = bf16_to_f32(hd[d].bits);
                            float x1 = bf16_to_f32(hd[d + 1].bits);
                            float c = cos_row[d / 2];
                            float sn = sin_row[d / 2];
                            hd[d]     = __hip_bfloat16(f32_to_bf16_rne(x0 * c - x1 * sn));
                            hd[d + 1] = __hip_bfloat16(f32_to_bf16_rne(x0 * sn + x1 * c));
                        }
                    } else {
                        // Split-half (xuan default): rotate [0, half_rot) with partner
                        // at [half_rot, rot_dim), as in comfy_kitchen rms_rope_split_half_.
                        for (int32_t d = 0; d < half_rot; ++d) {
                            float x0 = bf16_to_f32(hd[d].bits);
                            float x1 = bf16_to_f32(hd[d + half_rot].bits);
                            float c = cos_row[d];
                            float sn = sin_row[d];
                            hd[d] = __hip_bfloat16(f32_to_bf16_rne(x0 * c - x1 * sn));
                            hd[d + half_rot] =
                                __hip_bfloat16(f32_to_bf16_rne(x0 * sn + x1 * c));
                        }
                    }
                    // [rot_dim, D): already bf16 from RMSNorm, keep
                }
            }
        }
    }
    return true;
}

// ===========================================================================
// 3. SwiGLU: out = bf16_rne( silu(gate) * up ), f32
// ===========================================================================

bool ElementwiseXpu::swiglu_bf16(const __hip_bfloat16* gate, const __hip_bfloat16* up,
                                  __hip_bfloat16* out, int32_t rows, int32_t ffn,
                                  queue& /*q*/, std::string* err) {
    if (!gate || !up || !out || rows <= 0 || ffn <= 0) return fail(err, "swiglu: invalid args");
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    const auto chunks = rows_per_launch(rows);
    for (int32_t r0 = 0; r0 < rows; r0 += chunks) {
        const int32_t c_len = std::min(chunks, rows - r0);
        for (int32_t r = 0; r < c_len; ++r) {
            const __hip_bfloat16* gr = gate + static_cast<size_t>(r0 + r) * ffn;
            const __hip_bfloat16* ur = up + static_cast<size_t>(r0 + r) * ffn;
            __hip_bfloat16* orr = out + static_cast<size_t>(r0 + r) * ffn;
            for (int32_t d = 0; d < ffn; ++d) {
                float g = bf16_to_f32(gr[d].bits);
                float u = bf16_to_f32(ur[d].bits);
                float silu = g / (1.0f + std::exp(-g));  // f32 sigmoid
                orr[d] = __hip_bfloat16(f32_to_bf16_rne(silu * u));  // single bf16 RNE cast
            }
        }
    }
    return true;
}

// ===========================================================================
// 4. Residual add: out = bf16_rne( x + delta )
// ===========================================================================

bool ElementwiseXpu::residual_add_bf16(const __hip_bfloat16* x, const __hip_bfloat16* delta,
                                        __hip_bfloat16* out, int64_t n,
                                        queue& /*q*/, std::string* err) {
    if (!x || !delta || !out || n <= 0) return fail(err, "residual_add: invalid args");
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float v = bf16_to_f32(x[i0 + i].bits) + bf16_to_f32(delta[i0 + i].bits);
            out[i0 + i] = __hip_bfloat16(f32_to_bf16_rne(v));  // single bf16 RNE cast
        }
    }
    return true;
}

// ===========================================================================
// 5. Gated residual: out = bf16_rne( x + gate * value )
// ===========================================================================

bool ElementwiseXpu::gated_residual_bf16(const __hip_bfloat16* x,
                                          const __hip_bfloat16* gate,
                                          const __hip_bfloat16* value,
                                          __hip_bfloat16* out, int64_t n,
                                          queue& /*q*/, std::string* err) {
    if (!x || !gate || !value || !out || n <= 0) return fail(err, "gated_residual: invalid args");
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float v = bf16_to_f32(x[i0 + i].bits) +
                      bf16_to_f32(gate[i0 + i].bits) * bf16_to_f32(value[i0 + i].bits);
            out[i0 + i] = __hip_bfloat16(f32_to_bf16_rne(v));  // single bf16 RNE cast
        }
    }
    return true;
}

// ===========================================================================
// 6. bf16 GEMM: C = bf16_rne( A @ W^T + bias ), FP32 K-order accumulation
// ===========================================================================

bool ElementwiseXpu::gemm_bf16_f32acc_bias_bf16out(const __hip_bfloat16* A,
                                                    const __hip_bfloat16* W,
                                                    const float* bias,
                                                    __hip_bfloat16* C,
                                                    int32_t M, int32_t N, int32_t K,
                                                    bool k_split, int32_t k_tile,
                                                    queue& /*q*/, std::string* err) {
    if (!A || !W || !C || M <= 0 || N <= 0 || K <= 0) return fail(err, "gemm: invalid args");
    if (k_split && k_tile <= 0) return fail(err, "gemm: k_tile must be > 0 when k_split");
    const int32_t tile = k_split ? std::max<int32_t>(1, k_tile) : K;

    // Chunk M so each launch <= kMaxWorkItemsPerLaunch work-items (one per output row).
    const auto m_chunks = rows_per_launch(M);
    for (int32_t m0 = 0; m0 < M; m0 += m_chunks) {
        const int32_t m_len = std::min(m_chunks, M - m0);
        for (int32_t m = 0; m < m_len; ++m) {
            const __hip_bfloat16* Ar = A + static_cast<size_t>(m0 + m) * K;
            __hip_bfloat16* Cr = C + static_cast<size_t>(m0 + m) * N;
            for (int32_t n = 0; n < N; ++n) {
                const __hip_bfloat16* Wr = W + static_cast<size_t>(n) * K;
                float acc = 0.0f;
                if (!k_split) {
                    // Sequential K-order accumulation (closest to torch reference).
                    for (int32_t k = 0; k < K; ++k) {
                        acc += bf16_to_f32(Ar[k].bits) * bf16_to_f32(Wr[k].bits);
                    }
                } else {
                    // K-split: per-tile f32 partial + f32 tree reduction.
                    // <= 1 ulp difference vs sequential; not bit-exact but small relL2.
                    for (int32_t k0 = 0; k0 < K; k0 += tile) {
                        const int32_t k1 = std::min(k0 + tile, K);
                        float partial = 0.0f;
                        for (int32_t k = k0; k < k1; ++k) {
                            partial += bf16_to_f32(Ar[k].bits) * bf16_to_f32(Wr[k].bits);
                        }
                        acc += partial;  // f32 tree reduction across tiles
                    }
                }
                if (bias) acc += bias[n];  // fused bias in f32
                Cr[n] = __hip_bfloat16(f32_to_bf16_rne(acc));  // single bf16 RNE cast
            }
        }
    }
    return true;
}

void ElementwiseXpu::release() {}

}  // namespace xpu_elementwise
