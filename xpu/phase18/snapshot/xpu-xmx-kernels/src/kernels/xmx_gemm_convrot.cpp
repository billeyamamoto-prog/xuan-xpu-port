// xmx_gemm_convrot.cpp — TE INT8 ConvRot GEMM kernel (XMX joint_matrix stub).
//
// out[M,N] = bf16_rne( w_scale[n] * (act[M,K] @ W[N,K]^T) + bias[n] )
//   act: bf16 [M, K]; W: tiled int8 [N, K] (ConvRot, per-row scale); bias: bf16 [N] opt.
//   XMX dot produces FP32 accumulation; fused f32 bias; single BF16 RNE output cast.
//
// Mirrors xuan hadamard_convrot_inplace + bf16_round_f32 semantics.
//
// Original code, Apache-2.0, derivative of xuan TE GEMM design + public Intel
// XMX joint_matrix programming guidance.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// reference compiles standalone; SYCL device body is a stub for fill-in on B70.
//
// Safety rules: kernels see device pointers only; single kernel <= 98,304
// work-items; no weight overcommit.
#include "xmx_kernels.hpp"
#include "xmx_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xpu_xmx {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

// Host reference: FP32-accumulated ConvRot GEMM with f32 fused bias, bf16 RNE out.
void ref_gemm_convrot_int8_bf16_out(
    const __hip_bfloat16* act, const int8_t* w, const float* w_scale,
    const __hip_bfloat16* bias, __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K, int32_t convrot_group) {
    for (int32_t m = 0; m < M; ++m) {
        const __hip_bfloat16* Ar = act + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = out + static_cast<size_t>(m) * N;
        // Apply inverse Hadamard ConvRot to the activation row (in f32).
        std::vector<float> act_f(K);
        for (int32_t k = 0; k < K; ++k) act_f[k] = bf16_to_f32(Ar[k].bits);
        if (convrot_group > 0 && (K % convrot_group) == 0) {
            const float scale = (convrot_group == 64) ? 0.125f : 0.0625f;
            for (int32_t base = 0; base < K; base += convrot_group) {
                float* g = act_f.data() + base;
                for (int32_t stride = 1; stride < convrot_group; stride *= 4) {
                    for (int32_t blk = 0; blk < convrot_group; blk += stride * 4) {
                        for (int32_t r = 0; r < stride; ++r) {
                            const int32_t i = blk + r;
                            const float a0 = g[i], a1 = g[i + stride],
                                        a2 = g[i + 2 * stride], a3 = g[i + 3 * stride];
                            g[i] = (a0 + a1 + a2 + a3) - 2.0f * a3;
                            g[i + stride] = (a0 + a1 + a2 + a3) - 2.0f * a2;
                            g[i + 2 * stride] = (a0 + a1 + a2 + a3) - 2.0f * a1;
                            g[i + 3 * stride] = (a0 + a1 + a2 + a3) - 2.0f * a0;
                        }
                    }
                }
                for (int32_t i = 0; i < convrot_group; ++i) g[i] *= scale;
            }
        }
        for (int32_t n = 0; n < N; ++n) {
            const int8_t* Wr = w + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += act_f[k] * static_cast<float>(Wr[k]);  // FP32 accum (XMX dot)
            }
            acc *= w_scale[n];            // per-row scale (FP32)
            if (bias) acc += bf16_to_f32(bias[n].bits);  // f32 fused bias
            Cr[n] = f32_to_bf16(acc);     // single BF16 RNE cast
        }
    }
}

}  // namespace

// Host reference: INT8 act x INT8 weight GEMM with FP32 accumulation, per-row
// scales, fused f32 bias, single BF16 RNE output cast.
// out[M,N] = bf16_rne( w_scale[n] * sum_k( a_scale[m] * act_i8[m,k] * w_i8[n,k] ) + bias[n] )
//   act: int8 [M, K] with per-row f32 scale a_scale [M]
//   w  : int8 [N, K] with per-row f32 scale w_scale [N]
//   bias: bf16 [N] optional (fused f32 bias before output cast)
void ref_gemm_int8_bf16_out(
    const int8_t* act, const float* a_scale,
    const int8_t* w, const float* w_scale,
    const __hip_bfloat16* bias, __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const int8_t* Ar = act + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = out + static_cast<size_t>(m) * N;
        float a_mul = a_scale[m];   // per-row act scale (f32)
        for (int32_t n = 0; n < N; ++n) {
            const int8_t* Wr = w + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<float>(Ar[k]) * static_cast<float>(Wr[k]);  // FP32 accum (XMX dot)
            }
            acc *= a_mul;                     // per-row act scale
            acc *= w_scale[n];                // per-row weight scale
            if (bias) acc += bf16_to_f32(bias[n].bits);  // f32 fused bias
            Cr[n] = f32_to_bf16(acc);         // single BF16 RNE cast
        }
    }
}

// Host reference: bf16 act x int8 weight GEMM with FP32 accumulation, per-row
// scales, fused f32 bias, single BF16 RNE output cast.
// out[M,N] = bf16_rne( w_scale[n] * sum_k( act_bf16[m,k] * w_i8[n,k] ) + bias[n] )
void ref_gemm_bf16_int8_bf16_out(
    const __hip_bfloat16* act, const int8_t* w, const float* w_scale,
    const __hip_bfloat16* bias, __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const __hip_bfloat16* Ar = act + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = out + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const int8_t* Wr = w + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += bf16_to_f32(Ar[k]) * static_cast<float>(Wr[k]);  // FP32 accum
            }
            acc *= w_scale[n];                // per-row weight scale
            if (bias) acc += bf16_to_f32(bias[n].bits);  // f32 fused bias
            Cr[n] = f32_to_bf16(acc);         // single BF16 RNE cast
        }
    }
}

bool XmxKernels::gemm_convrot_int8_bf16_out(
    const __hip_bfloat16* act, int32_t M, int32_t K,
    const int8_t* w, const float* w_scale,
    const __hip_bfloat16* bias,
    __hip_bfloat16* out, int32_t N,
    queue& /*q*/, std::string* err) {
    if (!act || !w || !w_scale || !out || M <= 0 || N <= 0 || K <= 0) {
        return fail(err, "gemm_convrot_int8_bf16_out: invalid args");
    }
    // Chunk M so each launch <= kMaxWorkItemsPerLaunch work-items (one per row).
    const auto chunks = rows_per_launch(M);
    for (int32_t m0 = 0; m0 < M; m0 += chunks) {
        const int32_t c_len = std::min(chunks, M - m0);
        ref_gemm_convrot_int8_bf16_out(
            act + static_cast<size_t>(m0) * K, w, w_scale, bias,
            out + static_cast<size_t>(m0) * N,
            c_len, N, K, cfg_.convrot_group);
    }
    return true;
}

bool XmxKernels::gemm_int8_bf16_out(
    const int8_t* act, int32_t M, int32_t K, const float* a_scale,
    const int8_t* w, const float* w_scale,
    const __hip_bfloat16* bias,
    __hip_bfloat16* out, int32_t N,
    queue& /*q*/, std::string* err) {
    if (!act || !a_scale || !w || !w_scale || !out || M <= 0 || N <= 0 || K <= 0) {
        return fail(err, "gemm_int8_bf16_out: invalid args");
    }
    // Chunk M so each launch <= kMaxWorkItemsPerLaunch work-items (one per row).
    const auto chunks = rows_per_launch(M);
    for (int32_t m0 = 0; m0 < M; m0 += chunks) {
        const int32_t c_len = std::min(chunks, M - m0);
        ref_gemm_int8_bf16_out(
            act + static_cast<size_t>(m0) * K, a_scale + m0,
            w, w_scale, bias,
            out + static_cast<size_t>(m0) * N,
            c_len, N, K);
    }
    return true;
}

}  // namespace xpu_xmx
