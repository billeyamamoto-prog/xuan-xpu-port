// xpu_common.cpp — shared reference helpers for LoRA fold / Stage C SYCL kernels.
// C++20 reference implementations used on the host for validation; on B70 these
// become SYCL device kernels reading device pointers only.
//
// Includes bf16 RNE, Hadamard ConvRot, INT8 quant/dequant, FP32 GEMM.
// Original code, Apache-2.0, derivative of xuan's LoRA fold / upscaler design.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#include "xpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

void ref_dequant_int8_rot(const int8_t* qdata, float* w_rot_f32,
                          const float* scale, int32_t N, int32_t K) {
    for (int32_t n = 0; n < N; ++n) {
        const int8_t* qr = qdata + static_cast<size_t>(n) * K;
        float* wr = w_rot_f32 + static_cast<size_t>(n) * K;
        float s = scale[n];
        for (int32_t k = 0; k < K; ++k) wr[k] = static_cast<float>(qr[k]) * s;
    }
}

void ref_hadamard_convrot_f32(float* w, int32_t N, int32_t K, int32_t group) {
    // phase 19: guard against a group larger than a row (e.g. K=64 with the
    // spec default convrot_group=256): the old code stepped base=0, processed
    // `group` elements past the end of every row -> heap corruption (glibc
    // "malloc(): corrupted top size", exit 134). A group must divide the row;
    // otherwise fall back to the ConvRot group actually used by the INT8
    // weight layout (64 when K is a multiple of 64, else K itself).
    if (group <= 0 || (K % group) != 0 || group > K) {
        if (group > K || group <= 0) {
            group = (K % 64 == 0) ? 64 : ((K % 256 == 0) ? 256 : K);
        }
        if (group <= 0 || (K % group) != 0) return;  // not rectangular; no-op
    }
    if (N <= 0 || K <= 0) return;
    const float scale = (group == 64) ? 0.125f : ((group == 256) ? 0.0625f
                                                  : 1.0f / std::sqrt(static_cast<float>(group)));
    for (int32_t n = 0; n < N; ++n) {
        float* row = w + static_cast<size_t>(n) * K;
        for (int32_t base = 0; base < K; base += group) {
            float* g = row + base;
            for (int32_t stride = 1; stride < group; stride *= 4) {
                for (int32_t blk = 0; blk < group; blk += stride * 4) {
                    for (int32_t r = 0; r < stride; ++r) {
                        const int32_t i = blk + r;
                        float a0 = g[i], a1 = g[i + stride],
                              a2 = g[i + 2 * stride], a3 = g[i + 3 * stride];
                        float s = a0 + a1 + a2 + a3;
                        g[i] = s - 2.0f * a3;
                        g[i + stride] = s - 2.0f * a2;
                        g[i + 2 * stride] = s - 2.0f * a1;
                        g[i + 3 * stride] = s - 2.0f * a0;
                    }
                }
            }
            for (int32_t i = 0; i < group; ++i) g[i] *= scale;
        }
    }
}

void ref_gemm_delta_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B,
                         float* delta, int32_t N, int32_t K, int32_t rank,
                         float alpha_over_rank) {
    for (int32_t n = 0; n < N; ++n) {
        const __hip_bfloat16* Br = B + static_cast<size_t>(n) * rank;
        float* dr = delta + static_cast<size_t>(n) * K;
        for (int32_t k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int32_t r = 0; r < rank; ++r) {
                acc += bf16_to_f32(Br[r].bits) *
                       bf16_to_f32(A[static_cast<size_t>(r) * K + k].bits);
            }
            dr[k] = acc * alpha_over_rank;
        }
    }
}

void ref_add_delta_inplace(float* w_orig, const float* delta,
                           int32_t N, int32_t K) {
    for (int32_t n = 0; n < N; ++n) {
        const float* dr = delta + static_cast<size_t>(n) * K;
        float* wr = w_orig + static_cast<size_t>(n) * K;
        for (int32_t k = 0; k < K; ++k) wr[k] += dr[k];
    }
}

void ref_quant_pack_int8(int8_t* qdata, const float* w_rot_f32,
                         int32_t N, int32_t K) {
    for (int32_t n = 0; n < N; ++n) {
        const float* wr = w_rot_f32 + static_cast<size_t>(n) * K;
        int8_t* qr = qdata + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(wr[k]));
        float a_scale = (amax > 0.0f) ? (amax / 127.0f) : (1.0f / 127.0f);
        for (int32_t k = 0; k < K; ++k) {
            int32_t q = static_cast<int32_t>(
                std::min(std::max(std::nearbyint(wr[k] / a_scale), -127.0f), 127.0f));
            qr[k] = static_cast<int8_t>(q);
        }
    }
}
