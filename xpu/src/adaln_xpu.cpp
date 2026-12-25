// xuan → Intel XPU phase-3: AdaLN path for the pruned curve-form checkpoint.
//
// The checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors ships
//   adaln_t_table            f32 [1025, 8]   (time-embedding curve basis grid)
//   blocks.L.adaln_proj.linear.weight  f16 [96768, 8]   (= 3*6*5376, K=8)
//   blocks.L.adaln_proj.linear.bias    f16 [96768]
// ComfyUI's model.py (curve form, use_adaln_curves=True) replaces the time
// embedder by interpolating the curve table at t in [0,1] (clamp; i0=floor(
// t*1024) clamped to <=1023; t_emb = lerp(table[i0], table[i0+1], frac)),
// then:  adaln_proj.linear(t_emb)  (NO silu in curve form: apply_silu = not
// use_adaln_curves) -> view(M*3, 6*hidden) -> chunk(6, dim=-1) =
// [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] for rows
// (m*3 + modality_tag), tag = 0 video, 1 text, 2 audio (xuan/oracle tag map).
// The full-width INT8 ConvRot adaln_proj of xuan's unpruned path (K=2688,
// G=64) does NOT apply to this checkpoint: its adaln weight is F16 K=8, so the
// projection is a tiny M x 96768 x 8 F16 GEMV (M = number of unique t).
//
// Original implementation for xuan-xpu-port (Apache-2.0); semantics follow
// ComfyUI's comfy/ldm/minimax/model.py AdalnProj (GPL-3.0, formula only) and
// xuan's h3_adaln_precompute.* / h3_adaln_split.hip (Apache-2.0; split layout
// [mod_row, 6*hidden] -> 6 tables of [mod_row, hidden]).
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;

// curve table lookup + interpolation: t[M] f32 -> t_emb[M, KD] f32
// (KD=8 here; general KD).
static void adaln_curve_lookup(const float* t_m, const float* table, float* t_emb, int M,
                               int KD, int grid, sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8701>>(sycl::range<1>((size_t)M * KD), [=](sycl::id<1> i) {
            const int m = (int)(i[0] / KD), k = (int)(i[0] % KD);
            float tv = t_m[m];
            if (tv < 0.0f) tv = 0.0f;
            if (tv > 1.0f) tv = 1.0f;
            const float pos = tv * (float)(grid - 1);
            int i0 = (int)sycl::floor(pos);
            if (i0 > grid - 2) i0 = grid - 2;
            const float frac = pos - (float)i0;
            const float a = table[(size_t)i0 * KD + k];
            const float b = table[(size_t)(i0 + 1) * KD + k];
            t_emb[(size_t)m * KD + k] = a + (b - a) * frac;  // lerp
        });
    });
}

// Small-M GEMV: out[M, N] f32 = t_emb[M, K] f32 . W[N, K] f16 + bias[N] f16.
// One work-item per (m, n): serial K loop (K=8).  M = unique t count (1..8).
// F16 weight/bias are converted to f32 in-kernel (xuan launch_pruned_adaln_
// linear_bf16 supports F16/BF16/F32 weights; this checkpoint is F16).
static void adaln_linear_f16(const float* t_emb, const uint16_t* w_f16, const uint16_t* b_f16,
                             float* out, int M, int N, int K, sycl::queue& q) {
    // convert f16 -> f32 on the fly: fp16 bits -> float (IEEE binary16)
    auto f16_to_f32 = [](uint16_t h) -> float {
        const float sign = (h & 0x8000) ? -1.0f : 1.0f;
        const uint32_t exp = (h >> 10) & 0x1f;
        const uint32_t man = h & 0x3ff;
        float v;
        if (exp == 0) {
            v = static_cast<float>(man) * 5.960464477539063e-8f;  // 2^-24 subnormal
        } else if (exp == 31) {
            v = man ? NAN : INFINITY;
        } else {
            const uint32_t u = ((exp + 112) << 23) | (man << 13);
            float f;
            __builtin_memcpy(&f, &u, 4);
            v = f;
        }
        return sign * v;
    };
    // Phase-13c: the vendor's adaln_proj.linear (gold) on the XPU runs with the
    // weight/bias cast from f16 to bf16 (torch bf16 linear: f32 input t_emb,
    // bf16-rounded weights, f32 accumulate, f32 output) -> bit-exact match to
    // the gold adaln f32 dumps (rel 1.9e-8).  Using the f16 values directly is
    // off by 1.6e-3 and, after bf16 rounding + (1+scale), makes the modulation
    // ~1% off.  So round f16 -> f32 -> bf16 here.
    auto to_bf16 = [](float v) -> float {
        // round-to-nearest-even f32 -> bf16 (mask low 16 bits with RNE)
        uint32_t u; __builtin_memcpy(&u, &v, 4);
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        u &= 0xFFFF0000u;
        float r; __builtin_memcpy(&r, &u, 4);
        return r;
    };
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8702>>(sycl::range<2>((size_t)M, (size_t)N), [=](sycl::id<2> id) {
            const int m = (int)id[0], n = (int)id[1];
            float acc = b_f16 ? to_bf16(f16_to_f32(b_f16[n])) : 0.0f;
            const float* tr = t_emb + (size_t)m * K;
            const uint16_t* wr = w_f16 + (size_t)n * K;
            for (int k = 0; k < K; ++k) acc += tr[k] * to_bf16(f16_to_f32(wr[k]));
            out[(size_t)m * N + n] = acc;
        });
    });
}

// Split: raw [mod_rows, 6*hidden] f32 -> 6 tables each [mod_rows, hidden] bf16.
// Output tensors are laid out as [mod_row, col] for each of 6 chunks (xuan
// h3_adaln_split.hip: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
// gate_mlp, each [mod_rows, hidden]).
static void adaln_split6(const float* raw, bf16* out6[6], int mod_rows, int hidden,
                         sycl::queue& q) {
    const int64_t total = (int64_t)mod_rows * hidden * 6;
    bf16* bases[6] = {out6[0], out6[1], out6[2], out6[3], out6[4], out6[5]};
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8703>>(sycl::range<1>((size_t)total), [=](sycl::id<1> i) {
            const int64_t idx = (int64_t)i[0];
            const int c = (int)(idx / ((int64_t)mod_rows * hidden));  // chunk 0..5
            const int64_t rem = idx % ((int64_t)mod_rows * hidden);
            const int r = (int)(rem / hidden), col = (int)(rem % hidden);
            const float v = raw[((int64_t)r * 6 + c) * hidden + col];
            bases[c][rem] = (bf16)v;
        });
    });
}

// Public launcher: full AdaLN stage for the curve-form checkpoint.
//   t_vals[M] f32 in [0,1]; table[grid, KD] f32; adaln_w f16 [N=6*3*hidden, KD]
//   adaln_b f16 [N]; raw_out f32 [M*3, 6*hidden]; mod6_out[6] bf16 [M*3, hidden].
int launch_adaln_curve(const float* t_vals, int M, const float* table, int grid, int KD,
                       const uint16_t* adaln_w, const uint16_t* adaln_b, float* raw_out,
                       bf16* const mod6_out[6], int hidden, sycl::queue* q) {
    const int mod_rows = M * 3;
    const int N = mod_rows * 6 * hidden;
    float* t_emb = sycl::malloc_device<float>((size_t)M * KD, *q);
    adaln_curve_lookup(t_vals, table, t_emb, M, KD, grid, *q);
    adaln_linear_f16(t_emb, adaln_w, adaln_b, raw_out, M, N, KD, *q);
    bf16* outs[6] = {mod6_out[0], mod6_out[1], mod6_out[2], mod6_out[3], mod6_out[4], mod6_out[5]};
    adaln_split6(raw_out, outs, mod_rows, hidden, *q);
    q->wait();
    sycl::free(t_emb, *q);
    return 0;
}

}  // namespace xuan_xpu
