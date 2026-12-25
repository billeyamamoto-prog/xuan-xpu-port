// xuan → Intel XPU phase-5: in-place ConvRot weight rotation (int8 → rotated int8).
//
// The H3 checkpoint stores its INT8 linear weights (`weight` I8 [N,K] +
// `weight_scale` F32 [N]) in the plain (unrotated) basis, with a per-output-
// channel scale.  The ConvRot inference path multiplies activations that were
// quantised *after* a radix-4 FWHT (G=256, 1/sqrt(G)) on every 256-element
// group, so the GEMM weight must live in the same rotated basis:
//     Wr[n, :] = W_deq[n, :] @ H_256^T     (H_256 symmetric, /16 already in Hn)
//     s[n]     = max|Wr[n,:]| / 127          (clamped >= 1e-30)
//     q[n, :]  = clamp(rint(Wr[n,:] / s[n]), -127, 127)
// This is exactly the rotation phase 3 did in torch (`w_convrot_i8` in
// make_p3_real.py) — here it is an original SYCL/ESIMD kernel that runs on the
// XPU so that all 50 layers (~19.4 GB of weights) can be rotated at load time
// without a host-side fp32 copy.
//
// Design mirrors the fused_prologue_esimd.cpp kernel: one work-group per output
// row (N rows), WG=8 ESIMD work-items, each work-item owns GS-wide groups in a
// round-robin (g = tid + r*WG), the rotated group stays in registers.  K is
// always a multiple of 256 for H3 weights (5376, 7168, 14336 → 21/28/56
// groups → ROUNDS_MAX 4/4/8 with WG=8).  The kernel is in-place per row (a
// work-group only ever touches its own row).
//
// Numerics: dequant in f32 (w_i8 * scale), radix-4 butterfly with the same
// 1/sqrt(GS) scaling as the activation prologue (GS=256 → 1/16), absmax over
// the row reduced through SLM (group_barrier), scale = max(row_max/127,1e-30),
// quant = rnde(v/scale) then clamp [-127,127] (RNE, matches xuan quant_i8_elem
// and torch.round).
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace xuan_xpu_p5 {

namespace esimd = sycl::ext::intel::esimd;

template <int GS, int Stride = 1>
static inline void radix4_stage(esimd::simd<float, GS>& v) {
#pragma unroll
    for (int base = 0; base < GS; base += 4 * Stride) {
        auto a = v.template select<Stride, 1>(base);
        auto b = v.template select<Stride, 1>(base + Stride);
        auto c = v.template select<Stride, 1>(base + 2 * Stride);
        auto d = v.template select<Stride, 1>(base + 3 * Stride);
        auto r0 = a + b + c - d;
        auto r1 = a + b - c + d;
        auto r2 = a - b + c + d;
        auto r3 = -a + b + c + d;
        v.template select<Stride, 1>(base) = r0;
        v.template select<Stride, 1>(base + Stride) = r1;
        v.template select<Stride, 1>(base + 2 * Stride) = r2;
        v.template select<Stride, 1>(base + 3 * Stride) = r3;
    }
    if constexpr (Stride * 4 < GS) radix4_stage<GS, Stride * 4>(v);
}

template <int GS>
static inline esimd::simd<float, GS> rotate_scale(esimd::simd<float, GS> v) {
    radix4_stage<GS>(v);
    v *= 1.0f / sycl::sqrt(static_cast<float>(GS));
    return v;
}

template <int GS>
static inline esimd::simd<int8_t, GS> quantize_vec(esimd::simd<float, GS> v, float inv_scale) {
    esimd::simd<float, GS> q = esimd::rnde<float, GS>(v * inv_scale);
    q = esimd::max<float, GS>(esimd::min<float, GS>(q, esimd::simd<float, GS>(127.0f)),
                              esimd::simd<float, GS>(-127.0f));
    return q;
}

// int8 weight row [K] + per-row scale -> rotated int8 row (in place) + new scale.
// ROUNDS_MAX = ceil((K/GS)/WG) bucket chosen at dispatch (WG=8, GS=256).
template <int GS, int ROUNDS_MAX>
static void weight_rotate_kernel(int8_t* __restrict__ w_q, const float* __restrict__ w_scale,
                                 float* __restrict__ out_scale, int64_t N, int64_t K,
                                 sycl::queue& q) {
    constexpr int WG = 8;
    const int64_t n_groups = K / GS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cred(sycl::range<1>(WG), h);
        h.parallel_for<std::integral_constant<int, 9621 + GS * 10 + ROUNDS_MAX>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)N * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int64_t row = item.get_group(0);
                const int64_t tid = (int64_t)item.get_local_id(0);
                const int64_t row_off = row * K;
                const float rs = w_scale ? w_scale[row] : 1.0f;
                esimd::simd<float, GS> reg[ROUNDS_MAX];
                float local_max = 0.0f;
                for (int r = 0; r < ROUNDS_MAX; ++r) {
                    const int64_t g = tid + (int64_t)r * WG;
                    if (g >= n_groups) { reg[r] = esimd::simd<float, GS>(0.0f); continue; }
                    esimd::simd<int8_t, GS> raw = esimd::block_load<int8_t, GS>(w_q + row_off + g * GS);
                    esimd::simd<float, GS> v = raw;  // int8 -> float elementwise (implicit ESIMD conversion)
                    v *= rs;                        // dequant: w_i8 * per-row scale (fp32)
                    reg[r] = rotate_scale<GS>(v);   // FWHT x 1/sqrt(GS)
                    float gm = esimd::hmax<float>(esimd::abs<float, GS>(reg[r]));
                    local_max = gm > local_max ? gm : local_max;
                }
                cred[tid] = local_max;
                sycl::group_barrier(item.get_group());
                float row_max = 0.0f;
                for (int i = 0; i < WG; ++i) {
                    float v = cred[i];
                    row_max = v > row_max ? v : row_max;
                }
                sycl::group_barrier(item.get_group());
                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                const float inv = 1.0f / scale;
                if (tid == 0) out_scale[row] = scale;
                for (int r = 0; r < ROUNDS_MAX; ++r) {
                    const int64_t g = tid + (int64_t)r * WG;
                    if (g >= n_groups) continue;
                    esimd::block_store<int8_t, GS>(w_q + row_off + g * GS,
                                                   quantize_vec<GS>(reg[r], inv));
                }
            });
    });
}

// Public launcher.  w_q: device int8 [N,K] row-major (in place, rotated output);
// w_scale: device f32 [N] (the checkpoint's weight_scale; may be null = 1.0);
// out_scale: device f32 [N] receiving the new rowwise scale.
// Returns 0 on success.  Supported K must be a multiple of 256.
int launch_weight_rotate_i8(int8_t* w_q, const float* w_scale, float* out_scale,
                            int64_t N, int64_t K, sycl::queue* q) {
    if (N <= 0 || K <= 0) return 0;
    if (K % 256 != 0) return 1;
    const int64_t gr = (K / 256 + 7) / 8;   // groups per work-item round count
    if (gr <= 1) weight_rotate_kernel<256, 1>(w_q, w_scale, out_scale, N, K, *q);
    else if (gr <= 2) weight_rotate_kernel<256, 2>(w_q, w_scale, out_scale, N, K, *q);
    else if (gr <= 4) weight_rotate_kernel<256, 4>(w_q, w_scale, out_scale, N, K, *q);
    else if (gr <= 8) weight_rotate_kernel<256, 8>(w_q, w_scale, out_scale, N, K, *q);
    else if (gr <= 16) weight_rotate_kernel<256, 16>(w_q, w_scale, out_scale, N, K, *q);
    else weight_rotate_kernel<256, 20>(w_q, w_scale, out_scale, N, K, *q);
    return 0;
}

}  // namespace xuan_xpu_p5
