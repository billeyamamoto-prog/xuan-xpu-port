// xmx_reference.hpp — host reference emulations of the two XMX GEMM paths,
// used by the parity tests (phase 37). These mirror the device kernels line by
// line (see xmx_fastpath.cpp) so the numeric semantics are pinned down on the
// host, where they can actually be checked:
//
//   ref_gemm_f32i8w_bf16 : y = (sum_k bf16_rne(a[m,k]) * bf16(w_i8[n,k])) * w_scale[n]
//                  fp32 accumulation, k ascending (kt-major = plain order);
//                  weights EXACT (int8 -> bf16 exact for all 256 values).
//                  Semantics vs the scalar oracle: activation bf16 rounding
//                  only (+ fp32 reassociation inside the hardware acc).
//
//   ref_gemm_i8_xmx  : y = f32(sum_k a_i8[m,k] * w_i8[n,k]) * (a_scale[m] * w_scale[n])
//                  EXACT integer accumulation (int64 emulation of the sint32
//                  accumulator; asserts the 2^31 bound), one final rounding.
//
// Both use the SAME tile decode as the kernel (xmx_tiling.hpp tile_origin) so
// a tiling bug shows up here first.
#pragma once

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../src/xmx_tiling.hpp"

using namespace xpu_qwen3vl;   // phase 39 fix: xmx:: lives in xpu_qwen3vl

namespace xmxref {

// ---- deterministic RNG (no <random>: distribution behavior is stdlib-dependent) --
inline uint64_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
inline float rnd_uniform(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(lcg(s) % 1000000u) / 1000000.0f;
}
inline int8_t rnd_int8_w(uint64_t& s) {
    // ConvRot int8 weights: symmetric-ish, full range
    return static_cast<int8_t>(static_cast<int>(lcg(s) % 255u) - 127);
}

// ---- bf16 RNE (identical bit math to the stub + the device convert) ----
inline uint32_t f32_bits(float v) { uint32_t b; std::memcpy(&b, &v, 4); return b; }
inline float bits_f32(uint32_t b) { float v; std::memcpy(&v, &b, 4); return v; }
inline float f32_to_bf16_f32(float v) {
    const uint32_t b = f32_bits(v);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0)
        return bits_f32((((b >> 16) | 0x0040u) & 0xFFFFu) << 16);  // NaN
    const uint32_t lsb = (b >> 16) & 1u;
    return bits_f32((((b + 0x7FFFu + lsb) >> 16) & 0xFFFFu) << 16);
}

// ---- relL2 = ||a - b|| / ||b|| (b = reference) ----
inline double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    const size_t n = ref.size();
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// int8 -> bf16 exactness for all 256 values (the weight-side claim).
inline bool check_i8_to_bf16_exact() {
    for (int v = -128; v <= 127; ++v) {
        if (f32_to_bf16_f32(static_cast<float>(v)) != static_cast<float>(v)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Emulation of xmx::f32i8w_bf16_gemm (gold-faithful modulo act bf16 rounding).
// a_f32 [M,K], w_i8 [N,K], w_scale [N] -> y [M,N].
// ---------------------------------------------------------------------------
inline void ref_gemm_f32i8w_bf16(const float* a_f32, const int8_t* w_i8,
                                 const float* w_scale, float* y,
                                 int64_t M, int64_t N, int64_t K,
                                 int64_t TM, int64_t TN, int64_t TK) {
    const xmx::TilePlan p = xmx::plan_tiles(M, N, K, TM, TN, TK);
    if (!p.ok) { std::fprintf(stderr, "ref_bf16: plan rejected %zux%zux%zu\n",
                              size_t(M), size_t(N), size_t(K)); std::abort(); }
    for (int64_t launch = 0; launch < p.launches; ++launch) {
        const int64_t base = launch * p.blocks_per_launch;
        const int64_t nblk = (p.blocks_per_launch < p.blocks - base)
                                 ? p.blocks_per_launch : (p.blocks - base);
        for (int64_t blk = 0; blk < nblk; ++blk) {
            int64_t m0, n0;
            // phase 39 fix: decode the GLOBAL block id (base + local blk) —
            // mirrors the fixed device kernels; multi-launch shapes in
            // test_xmx_emulation.cpp pin this.
            xmx::tile_origin(p.ntiles, TM, TN, base + blk, &m0, &n0);
            float acc[32][64];                 // >= max in-spec tile (32x64)
            for (int64_t r = 0; r < TM; ++r)
                for (int64_t c = 0; c < TN; ++c) acc[r][c] = 0.0f;
            for (int64_t kt = 0; kt < p.ksteps; ++kt) {
                for (int64_t r = 0; r < TM; ++r) {
                    const int64_t m = m0 + r;
                    if (m >= M) continue;      // tail row: garbage on device (masked later)
                    for (int64_t c = 0; c < TN; ++c) {
                        float s = acc[r][c];
                        const int64_t n = n0 + c;
                        const int8_t* wrow = w_i8 + n * K;
                        const float* arow = a_f32 + m * K;
                        for (int64_t kk = 0; kk < TK; ++kk) {
                            // hardware: bf16 inputs, EXACT product, fp32 add
                            s += f32_to_bf16_f32(arow[kt * TK + kk]) *
                                 f32_to_bf16_f32(static_cast<float>(wrow[kt * TK + kk]));
                        }
                        acc[r][c] = s;
                    }
                }
            }
            for (int64_t r = 0; r < TM; ++r) {
                const int64_t m = m0 + r;
                if (m >= M) continue;          // unpack masks stores to m < M
                for (int64_t c = 0; c < TN; ++c)
                    y[m * N + n0 + c] = acc[r][c] * w_scale[n0 + c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Emulation of xmx::i8_gemm (w8a8; exact integer accumulator).
// a_i8 [rows_padded, K] (rows >= M ignored), a_scale [M], w_i8 [N,K],
// w_scale [N] -> y [M,N].
// ---------------------------------------------------------------------------
inline void ref_gemm_i8_xmx(const int8_t* a_i8, const float* a_scale,
                            const int8_t* w_i8, const float* w_scale, float* y,
                            int64_t M, int64_t N, int64_t K,
                            int64_t TM, int64_t TN, int64_t TK) {
    const xmx::TilePlan p = xmx::plan_tiles(M, N, K, TM, TN, TK);
    if (!p.ok) { std::fprintf(stderr, "ref_i8: plan rejected %zux%zux%zu\n",
                              size_t(M), size_t(N), size_t(K)); std::abort(); }
    constexpr int64_t kS32Max = 2147483647LL;
    for (int64_t launch = 0; launch < p.launches; ++launch) {
        const int64_t base = launch * p.blocks_per_launch;
        const int64_t nblk = (p.blocks_per_launch < p.blocks - base)
                                 ? p.blocks_per_launch : (p.blocks - base);
        for (int64_t blk = 0; blk < nblk; ++blk) {
            int64_t m0, n0;
            xmx::tile_origin(p.ntiles, TM, TN, base + blk, &m0, &n0);  // global id
            for (int64_t r = 0; r < TM; ++r) {
                const int64_t m = m0 + r;
                if (m >= M) continue;
                for (int64_t c = 0; c < TN; ++c) {
                    const int64_t n = n0 + c;
                    const int8_t* arow = a_i8 + m * K;
                    const int8_t* wrow = w_i8 + n * K;
                    int64_t acc = 0;         // EXACT (emulates the sint32 tile acc)
                    for (int64_t kt = 0; kt < p.ksteps; ++kt)
                        for (int64_t kk = 0; kk < TK; ++kk)
                            acc += static_cast<int64_t>(arow[kt * TK + kk]) *
                                   static_cast<int64_t>(wrow[kt * TK + kk]);
                    if (acc > kS32Max || acc < -kS32Max - 1) {
                        std::fprintf(stderr, "ref_i8: sint32 overflow %lld at (m=%lld,n=%lld)\n",
                                     static_cast<long long>(acc),
                                     static_cast<long long>(m), static_cast<long long>(n));
                        std::abort();
                    }
                    y[m * N + n] = static_cast<float>(static_cast<int32_t>(acc)) *
                                   (a_scale[m] * w_scale[n]);
                }
            }
        }
    }
}

// Rowwise int8 activation quantisation (xuan w8a8, matches
// launch_convrot_quant_i8_f32's quant step: scale = max|.|/127, rint, clamp).
inline void quant_rowwise_i8(const float* x, int8_t* q, float* scale,
                             int64_t rows, int64_t K) {
    for (int64_t m = 0; m < rows; ++m) {
        const float* xr = x + m * K;
        int8_t* qr = q + m * K;
        float mx = 0.0f;
        for (int64_t k = 0; k < K; ++k) mx = (std::fabs(xr[k]) > mx) ? std::fabs(xr[k]) : mx;
        const float s = (mx / 127.0f > 1e-30f) ? mx / 127.0f : 1e-30f;
        scale[m] = s;
        const float inv = 1.0f / s;
        for (int64_t k = 0; k < K; ++k) {
            float v = std::nearbyint(xr[k] * inv);   // rint (round-half-even)
            v = (v > 127.0f) ? 127.0f : ((v < -127.0f) ? -127.0f : v);
            qr[k] = static_cast<int8_t>(static_cast<int>(v));
        }
    }
}

}  // namespace xmxref
