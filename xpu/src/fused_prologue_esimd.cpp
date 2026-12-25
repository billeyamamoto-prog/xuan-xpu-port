// xuan → Intel XPU phase-3: fused ConvRot prologue kernels.
//
// Original code for xuan-xpu-port (Apache-2.0).  Numerics follow xuan's
// src/kernels/convrot_quant.hip (Apache-2.0):
//   * fused_rmsnorm_mod_convrot_quant_i8   (MODE=2 of fused_convrot_quant_reg_kernel)
//   * fused_swiglu_convrot_quant_i8        (MODE=1)
//   * convrot_quant_i8(apply_silu=true)    (MODE=0, AdaLN t-embedding path)
//   * convrot_quant_i8 (no silu)           (MODE=0, post-attention / output conversion)
// This is an independent SYCL/ESIMD rewrite: no gfx1201 intrinsics, no wave32
// shuffle FWHT.  The transform is the same radix-4 Kronecker H4^d with 1/sqrt(G);
// the rowwise contract is the same: absmax over the whole row, scale =
// max(absmax/127, 1e-30), q = clamp(rint_f32(v/scale), -127, 127) (RNE).
// The kernel is one work-group per row: WG=8 ESIMD work-items, each owning one
// GS-wide group per round (GS=256 -> 2048 cols/round; GS=64 -> 512 cols/round
// with 8 groups per round in one work-item vector).  Compared to phase 2 (2-pass
// rotate) the rotated group stays in registers, the row absmax is a WG reduction
// through SLM, and RMSNorm/Mod/SwiGLU are fused before the rotation (as in xuan).
//
// Output q_i8 is plain row-major [S,K] (xuan's tiled_a 128x64 layout is NOT
// implemented; see XPU_PORT_PHASE3.md).
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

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

template <int GS>
static inline esimd::simd<float, GS> rotate_scale(esimd::simd<float, GS> v) {
    radix4_stage<GS>(v);
    v *= 1.0f / sycl::sqrt(static_cast<float>(GS));
    return v;
}

// xuan quant_i8_elem: rintf(v/scale) clamped [-127,127].  rnde == rintf (RNE) for
// the f32 range; the clamp to -127 (not -128) matches xuan.
template <int GS>
static inline esimd::simd<int8_t, GS> quantize_vec(esimd::simd<float, GS> v, float inv_scale) {
    esimd::simd<float, GS> q = esimd::rnde<float, GS>(v * inv_scale);
    q = esimd::max<float, GS>(esimd::min<float, GS>(q, esimd::simd<float, GS>(127.0f)),
                              esimd::simd<float, GS>(-127.0f));
    return q;
}

// xuan silu_f32: x / (1 + expf(-x)); ESIMD exp maps to the same f32 contract.
static inline float silu_f32(float x) { return x / (1.0f + sycl::exp(-x)); }

// MODE 2 (RMSNorm+Mod+ConvRot), MODE 1 (SwiGLU+ConvRot), MODE 3 (SiLU+ConvRot, AdaLN
// t_embedding), MODE 0 (ConvRot only, attn_out -> out_proj).
// ROUNDS_MAX = maximum number of rounds (ceil(K/(GS*WG))), compile-time so the
// rotated groups can stay in registers.  K is a runtime value but callers pick
// the ROUNDS_MAX bucket at dispatch.
template <int MODE, int GS, int ROUNDS_MAX>
static void fused_prologue_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ norm_w,
    const bf16* __restrict__ shift_table, const bf16* __restrict__ scale_table,
    const int32_t* __restrict__ mod_row, int8_t* __restrict__ out_q,
    float* __restrict__ out_scale, int64_t S, int64_t K, float eps, sycl::queue& q) {
    constexpr int WG = 8;
    const int64_t n_groups = K / GS;  // for MODE 1, K = ffn (half of fc1 width)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cred(sycl::range<1>(WG), h);
        h.parallel_for<std::integral_constant<int, 9321 + MODE * 1000 + GS * 10 + ROUNDS_MAX>>(
            sycl::nd_range<1>(sycl::range<1>(S * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int64_t row = item.get_group(0);
                const int64_t tid = (int64_t)item.get_local_id(0);
                const int64_t row_off = row * K;
                esimd::simd<float, GS> reg[ROUNDS_MAX];

                float rstd = 1.0f;
                int32_t mr = -1;
                if constexpr (MODE == 2) {
                    mr = mod_row[row];
                    float sum_sq = 0.0f;
                    for (int64_t g = tid; g < n_groups; g += WG) {
                        esimd::simd<bf16, GS> raw =
                            esimd::block_load<bf16, GS>(x + row_off + g * GS);
                        esimd::simd<float, GS> v = raw;
                        sum_sq += esimd::detail::sum<float, float, GS>(v * v);
                    }
                    cred[tid] = sum_sq;
                    sycl::group_barrier(item.get_group());
                    float total = 0.0f;
                    for (int i = 0; i < WG; ++i) total += cred[i];
                    sycl::group_barrier(item.get_group());
                    rstd = 1.0f / sycl::sqrt(total / static_cast<float>(K) + eps);
                }

                float local_max = 0.0f;
                for (int r = 0; r < ROUNDS_MAX; ++r) {
                    const int64_t g = tid + (int64_t)r * WG;
                    if (g >= n_groups) {
                        reg[r] = esimd::simd<float, GS>(0.0f);
                        continue;
                    }
                    esimd::simd<float, GS> v;
                    if constexpr (MODE == 1) {
                        // fc1 [S, 2K]: gate at cols [0,K), up at cols [K,2K)
                        esimd::simd<bf16, GS> pg =
                            esimd::block_load<bf16, GS>(x + row * (2 * K) + g * GS);
                        esimd::simd<bf16, GS> pu =
                            esimd::block_load<bf16, GS>(x + row * (2 * K) + K + g * GS);
                        esimd::simd<float, GS> gv = pg, uv = pu;
                        esimd::simd<float, GS> e = esimd::exp<float, GS>(gv * -1.0f);
                        v = (gv / (esimd::simd<float, GS>(1.0f) + e)) * uv;
                    } else {
                        esimd::simd<bf16, GS> raw =
                            esimd::block_load<bf16, GS>(x + row_off + g * GS);
                        v = raw;
                        if constexpr (MODE == 3) {
                            esimd::simd<float, GS> e = esimd::exp<float, GS>(v * -1.0f);
                            v = v / (esimd::simd<float, GS>(1.0f) + e);
                        } else if constexpr (MODE == 2) {
                            esimd::simd<float, GS> nw =
                                esimd::block_load<bf16, GS>(norm_w + g * GS);
                            v = (v * rstd) * nw;
                            if (mr >= 0) {
                                esimd::simd<float, GS> sc = esimd::block_load<bf16, GS>(
                                    scale_table + (int64_t)mr * K + g * GS);
                                esimd::simd<float, GS> sh = esimd::block_load<bf16, GS>(
                                    shift_table + (int64_t)mr * K + g * GS);
                                v = v * (esimd::simd<float, GS>(1.0f) + sc) + sh;
                            }
                        }
                    }
                    reg[r] = rotate_scale<GS>(v);
                    float gm = esimd::hmax<float>(esimd::abs<float, GS>(reg[r]));
                    local_max = gm > local_max ? gm : local_max;
                }

                // row absmax across the WG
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
                    esimd::block_store<int8_t, GS>(out_q + row_off + g * GS,
                                                   quantize_vec<GS>(reg[r], inv));
                }
            });
    });
}

// Dispatch helpers: bucket ROUNDS_MAX so K up to 32768 is supported (WG=8).
template <int MODE, int GS>
static void dispatch_rounds(const bf16* x, const bf16* norm_w, const bf16* shift_table,
                            const bf16* scale_table, const int32_t* mod_row,
                            int8_t* out_q, float* out_scale, int64_t S, int64_t K,
                            float eps, sycl::queue& q) {
    const int64_t gr = (K / GS + 7) / 8;
    if (gr <= 1) fused_prologue_kernel<MODE, GS, 1>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
    else if (gr <= 2) fused_prologue_kernel<MODE, GS, 2>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
    else if (gr <= 4) fused_prologue_kernel<MODE, GS, 4>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
    else if (gr <= 8) fused_prologue_kernel<MODE, GS, 8>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
    else if (gr <= 16) fused_prologue_kernel<MODE, GS, 16>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
    else fused_prologue_kernel<MODE, GS, 20>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, q);
}

// xuan launch_fused_rmsnorm_mod_convrot_quant_i8: x bf16[S,K] -> ConvRot int8.
// mod_row[S] per-row modulation index (-1 = no shift/scale; tables ignored).
int launch_fused_rmsnorm_mod_convrot_quant_i8(
    const bf16* x, const bf16* norm_w, const bf16* shift_table, const bf16* scale_table,
    const int32_t* mod_row, int8_t* out_q, float* out_scale, int64_t S, int64_t K,
    int group_size, float eps, sycl::queue* q) {
    if (S <= 0 || K <= 0) return 0;
    if (K % group_size != 0) return 1;
    if (group_size == 256) dispatch_rounds<2, 256>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, *q);
    else if (group_size == 64) dispatch_rounds<2, 64>(x, norm_w, shift_table, scale_table, mod_row, out_q, out_scale, S, K, eps, *q);
    else return 2;
    return 0;
}

// xuan launch_fused_swiglu_convrot_quant_i8: fc1 bf16[S, 2*K] -> silu(gate)*up -> ConvRot int8.
int launch_fused_swiglu_convrot_quant_i8(const bf16* fc1, int8_t* out_q, float* out_scale,
                                         int64_t S, int64_t K_half, int group_size,
                                         sycl::queue* q) {
    if (S <= 0 || K_half <= 0) return 0;
    if (K_half % group_size != 0) return 1;
    if (group_size == 256) dispatch_rounds<1, 256>(fc1, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K_half, 0.0f, *q);
    else if (group_size == 64) dispatch_rounds<1, 64>(fc1, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K_half, 0.0f, *q);
    else return 2;
    return 0;
}

// xuan launch_convrot_quant_i8(apply_silu): bf16[S,K] -> optional silu -> ConvRot int8.
int launch_convrot_quant_i8_fused(const bf16* x, int8_t* out_q, float* out_scale, int64_t S,
                                  int64_t K, int group_size, bool apply_silu,
                                  sycl::queue* q) {
    if (S <= 0 || K <= 0) return 0;
    if (K % group_size != 0) return 1;
    if (apply_silu) {
        if (group_size == 256) dispatch_rounds<3, 256>(x, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K, 0.0f, *q);
        else if (group_size == 64) dispatch_rounds<3, 64>(x, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K, 0.0f, *q);
        else return 2;
    } else {
        if (group_size == 256) dispatch_rounds<0, 256>(x, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K, 0.0f, *q);
        else if (group_size == 64) dispatch_rounds<0, 64>(x, nullptr, nullptr, nullptr, nullptr, out_q, out_scale, S, K, 0.0f, *q);
        else return 2;
    }
    return 0;
}

}  // namespace xuan_xpu
