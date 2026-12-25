// xuan → Intel XPU phase-2: ESIMD ConvRot activation rotate + rowwise INT8 quant.
//
// Original code for xuan-xpu-port. Semantics mirror xuan's
// r9700::kernels::launch_convrot_quant_i8(apply_silu=false):
//   - per 256-element group across the row: radix-4 FWHT (same Kronecker H4
//     structure as xuan's wave32_convrot_256), then multiply by 1/sqrt(G)
//   - row-wise absmax over the whole row, scale = max(absmax/127, 1e-30)
//   - q = clamp(rint(v/scale), -127, 127) with RNE -> int8
//   - out_scale_f32[row] = scale
// Supports G=64 and G=256 (H3 body lines use 256, AdaLN uses 64; both are powers of 4).
// Input: bf16 [M,K] row-major (overload for f32); optional SiLU before rotation.
//
// Implementation: one work-item handles ONE ROW (all K elements in GS-wide groups),
// so the row absmax and the quantisation need no cross-work-item reduction/barrier.
// Each group is an ESIMD simd<float,GS>; the radix-4 FWHT is in registers (no LDS).
// K is a runtime value; the loops over groups are serial per work-item. To avoid
// recomputing the rotation twice (for the absmax then the quant) when K is large, we
// use a two-pass strategy with fp32 rotate cached in... nothing: two passes over
// global memory. Rotate+absmax pass + rotate+quant pas (2 reads + 1 write of the
// row). For K=5376, 21 groups of 256 per row.
//
// Correctness note: xuan keeps fp32 through the rotation and quantises with rintf;
// we keep fp32 through rotation and use rnde (round-half-to-even) which equals
// rintf for values in the int8 range.
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;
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

// Load one GS-wide group from bf16/f32, optionally SiLU, rotate, scale by 1/sqrt(GS).
template <typename InT, int GS>
static inline esimd::simd<float, GS> load_rotate(const InT* __restrict__ p, bool apply_silu) {
    esimd::simd<InT, GS> raw = esimd::block_load<InT, GS>(p);
    esimd::simd<float, GS> v = raw;
    if (apply_silu) {
        esimd::simd<float, GS> e = esimd::exp<float, GS>(v * -(1.0f));
        v = v / (esimd::simd<float, GS>(1.0f) + e);
    }
    radix4_stage<GS>(v);
    v *= 1.0f / sycl::sqrt(static_cast<float>(GS));
    return v;
}

// One work-item per row (or per chunk of the row when K is huge; here K<=28672 fits the
// simple per-row loop and keeps row absmax local).
template <typename InT, int GS>
static void convrot_quant_row_kernel(const InT* __restrict__ x, int8_t* __restrict__ out,
                                     float* __restrict__ scales, int64_t M, int64_t K,
                                     bool apply_silu, sycl::queue& q, int wg) {
    const int64_t groups = K / GS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, GS * 100 + (int)sizeof(InT)>>(
            sycl::nd_range<1>(sycl::range<1>(((M + wg - 1) / wg) * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int64_t row = item.get_global_id(0);
                if (row >= M) return;
                const int64_t row_off = row * K;
                float row_max = 0.0f;
                for (int64_t g = 0; g < groups; ++g) {
                    esimd::simd<float, GS> v = load_rotate<InT, GS>(x + row_off + g * GS, apply_silu);
                    esimd::simd<float, GS> mag =
                        sycl::ext::intel::esimd::abs<float, GS>(v);
                    float gm = esimd::hmax<float>(mag);
                    row_max = gm > row_max ? gm : row_max;
                }
                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                const float inv = 1.0f / scale;
                scales[row] = scale;
                const esimd::simd<float, GS> lo(-128.0f), hi(127.0f);
                for (int64_t g = 0; g < groups; ++g) {
                    esimd::simd<float, GS> v = load_rotate<InT, GS>(x + row_off + g * GS, apply_silu);
                    esimd::simd<float, GS> qv = esimd::rnde<float, GS>(v * inv);
                    qv = esimd::max<float, GS>(esimd::min<float, GS>(qv, hi), lo);
                    const esimd::simd<int8_t, GS> packed = qv;
                    esimd::block_store<int8_t, GS>(out + row_off + g * GS, packed);
                }
            });
    });
}

// launcher: returns 0 on success, non-zero for unsupported config.
int launch_convrot_quant_i8(const bf16* x, int8_t* out_q, float* out_scale, int M, int K,
                            int group_size, bool apply_silu, sycl::queue* q) {
    if (M <= 0 || K <= 0) return 0;
    if (K % group_size != 0) return 1;
    if (group_size == 256) {
        convrot_quant_row_kernel<bf16, 256>(x, out_q, out_scale, M, K, apply_silu, *q, 64);
    } else if (group_size == 64) {
        convrot_quant_row_kernel<bf16, 64>(x, out_q, out_scale, M, K, apply_silu, *q, 64);
    } else {
        return 2;
    }
    return 0;
}

int launch_convrot_quant_i8_f32(const float* x, int8_t* out_q, float* out_scale, int M, int K,
                                int group_size, bool apply_silu, sycl::queue* q) {
    if (M <= 0 || K <= 0) return 0;
    if (K % group_size != 0) return 1;
    if (group_size == 256) {
        convrot_quant_row_kernel<float, 256>(x, out_q, out_scale, M, K, apply_silu, *q, 64);
    } else if (group_size == 64) {
        convrot_quant_row_kernel<float, 64>(x, out_q, out_scale, M, K, apply_silu, *q, 64);
    } else {
        return 2;
    }
    return 0;
}

}  // namespace xuan_xpu
