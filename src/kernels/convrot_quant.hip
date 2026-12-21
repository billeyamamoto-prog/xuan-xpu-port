#include "r9700/kernels.hpp"

#include <cstdio>

namespace r9700::kernels {

namespace {

constexpr int32_t kTileM = 128;
constexpr int32_t kTileK = 64;

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

struct alignas(8) I8x8 {
    int8_t v[8];
};

__device__ __forceinline__ void hadamard4_inplace(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3;
    x1 = s - 2.0f * a2;
    x2 = s - 2.0f * a1;
    x3 = s - 2.0f * a0;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor4(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}
__device__ __forceinline__ float lane_xor6(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10325476u, 0x98badcfeu, false, true));
}
__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}
__device__ __forceinline__ float lane_xor24(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v);
    v += lane_xor2(v);
    v += lane_xor4(v);
    v += lane_xor8(v);
    v += lane_xor16(v);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, lane_xor1(v));
    v = fmaxf(v, lane_xor2(v));
    v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v));
    v = fmaxf(v, lane_xor16(v));
    return v;
}

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) s_red[wave_id] = v;
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

__device__ __forceinline__ float block256_max(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_max(v);
    if (lane == 0) s_red[wave_id] = v;
    lds_barrier_gfx12();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv = fmaxf(wv, lane_xor1(wv));
    wv = fmaxf(wv, lane_xor2(wv));
    wv = fmaxf(wv, lane_xor4(wv));
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

__device__ __forceinline__ int32_t find_segment_mod_row(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
    if (segs == nullptr || n_segments <= 0) {
        return -1;
    }
    if (n_segments <= 8) {
        for (int32_t i = 0; i < n_segments; ++i) {
            if (row >= segs[i].start && row < segs[i].stop) {
                return segs[i].mod_row;
            }
        }
        return -1;
    }
    int32_t lo = 0, hi = n_segments - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        if (row < segs[mid].start) hi = mid - 1;
        else if (row >= segs[mid].stop) lo = mid + 1;
        else return segs[mid].mod_row;
    }
    return -1;
}

// Transform 256 elements (or up to 4 independent G=64 groups) inside one Wave32
// purely in registers via Wave32 __shfl_xor (ZERO LDS, ZERO __syncthreads).
// Input/Output: x[0..7] in lane `lane` holds contiguous elements [8*lane .. 8*lane+7].
__device__ __forceinline__ void wave32_convrot_256(
    float (&x)[8],
    int32_t group_size)
{
    if (group_size != 64 && group_size != 256) {
        return;
    }

    // Stage 0: stride 1 (d0 in-register)
    hadamard4_inplace(x[0], x[1], x[2], x[3]);
    hadamard4_inplace(x[4], x[5], x[6], x[7]);

    // Stage 1: stride 4 (d1 = ((lane & 1) << 1) | (i >> 2))
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r];
        float hi = x[r + 4];
        float opp_lo = lane_xor1(lo);
        float opp_hi = lane_xor1(hi);
        float s = (lo + hi) + (opp_lo + opp_hi);
        x[r]     = s - 2.0f * opp_hi;
        x[r + 4] = s - 2.0f * opp_lo;
    }

    // Stage 2: stride 16 (d2 = (lane >> 1) & 3)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i];
        float s = v + lane_xor2(v);
        s += lane_xor4(s);
        float u_opp = lane_xor6(v);
        float out = s - 2.0f * u_opp;
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }

    // Stage 3: stride 64 (d3 = (lane >> 3) & 3), G=256 only
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i];
            float s = v + lane_xor8(v);
            s += lane_xor16(s);
            float u_opp = lane_xor24(v);
            x[i] = (s - 2.0f * u_opp) * 0.0625f;
        }
    }
}

__device__ __forceinline__ int8_t quant_i8_elem(float v, float row_scale) {
    float q = rintf(v / row_scale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int32_t>(q));
}

__device__ __forceinline__ void store_q_vec8(
    int8_t* __restrict__ out_q_i8,
    int32_t row,
    int32_t col,
    int32_t K,
    bool tiled_a,
    const I8x8& pack)
{
    if (tiled_a && ((K & (kTileK - 1)) == 0)) {
        const int32_t m_blk = row >> 7;
        const int32_t m_in  = row & 127;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        const int32_t num_k_tiles = K >> 6;
        const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_blk) << 13;
        *reinterpret_cast<I8x8*>(out_q_i8 + tile_base + (m_in << 6) + k_in) = pack;
    } else {
        *reinterpret_cast<I8x8*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = pack;
    }
}

// Mode 0: plain / silu convrot quant
// Mode 1: swiglu convrot quant (fc1 is [S, 2*K])
// Mode 2: rmsnorm + mod + convrot quant
template <int MODE, int MAX_ITERS>
__global__ __launch_bounds__(256)
void fused_convrot_quant_reg_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    float eps,
    bool apply_silu,
    bool tiled_a,
    int32_t row_offset)
{
    __shared__ float s_red_sum[8];
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

    // Padding rows for tiled_a: zero-fill out_q_i8 without touching out_scale_f32.
    if (row >= S) {
        I8x8 z{};
        for (int32_t col = static_cast<int32_t>(threadIdx.x) * 8; col < K; col += 256 * 8) {
            if (col + 8 <= K) {
                store_q_vec8(out_q_i8, row, col, K, tiled_a, z);
            }
        }
        return;
    }

    int32_t mod_row = 0;
    if constexpr (MODE == 2) {
        mod_row = find_segment_mod_row(segments_dev, n_segments, row + row_offset);
    }

    float regs[MAX_ITERS][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
        if (col < K) {
            if constexpr (MODE == 1) {
                const int64_t row_base = static_cast<int64_t>(row) * (2 * K);
                BF16x8 pg = *reinterpret_cast<const BF16x8*>(x + row_base + col);
                BF16x8 pu = *reinterpret_cast<const BF16x8*>(x + row_base + K + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float g = __bfloat162float(pg.v[i]);
                    float u = __bfloat162float(pu.v[i]);
                    regs[it][i] = silu_f32(g) * u;
                }
            } else {
                const int64_t off = static_cast<int64_t>(row) * K + col;
                BF16x8 px = *reinterpret_cast<const BF16x8*>(x + off);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = __bfloat162float(px.v[i]);
                    if constexpr (MODE == 0) {
                        if (apply_silu) v = silu_f32(v);
                    } else if constexpr (MODE == 2) {
                        sum_sq += v * v;
                    }
                    regs[it][i] = v;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[it][i] = 0.0f;
        }
    }

    if constexpr (MODE == 2) {
        float total_sq = block256_sum(sum_sq, s_red_sum, wave_id, lane);
        float rstd = rsqrtf(total_sq / static_cast<float>(K) + eps);
        const bool has_mod = (mod_row >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
        const int64_t mod_base = has_mod ? (static_cast<int64_t>(mod_row) * K) : 0;

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
            if (col < K) {
                BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
                if (has_mod) {
                    BF16x8 psc = *reinterpret_cast<const BF16x8*>(scale_table + mod_base + col);
                    BF16x8 psh = *reinterpret_cast<const BF16x8*>(shift_table + mod_base + col);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float nw = __bfloat162float(pw.v[i]);
                        float sc = __bfloat162float(psc.v[i]);
                        float sh = __bfloat162float(psh.v[i]);
                        float h = (regs[it][i] * rstd) * nw;
                        regs[it][i] = h * (1.0f + sc) + sh;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float nw = __bfloat162float(pw.v[i]);
                        regs[it][i] = (regs[it][i] * rstd) * nw;
                    }
                }
            }
        }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t wave_col = it * 2048 + wave_id * 256;
        if (wave_col < K) {
            wave32_convrot_256(regs[it], group_size);
            const int32_t col = wave_col + lane * 8;
            if (col < K) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    local_max = fmaxf(local_max, fabsf(regs[it][i]));
                }
            }
        }
    }

    float row_max = block256_max(local_max, s_red_max, wave_id, lane);
    float row_scale = fmaxf(row_max / 127.0f, 1e-30f);
    if (threadIdx.x == 0) {
        out_scale_f32[row] = row_scale;
    }

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int32_t col = it * 2048 + wave_id * 256 + lane * 8;
        if (col < K) {
            I8x8 qpack;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qpack.v[i] = quant_i8_elem(regs[it][i], row_scale);
            }
            store_q_vec8(out_q_i8, row, col, K, tiled_a, qpack);
        }
    }
}

// Fallback 2-pass kernel for arbitrarily large K (> 16384).
template <int MODE>
__global__ __launch_bounds__(256)
void fused_convrot_quant_2pass_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ norm_w,
    const __hip_bfloat16* __restrict__ shift_table,
    const __hip_bfloat16* __restrict__ scale_table,
    const ModSegment* __restrict__ segments_dev,
    int32_t n_segments,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    float eps,
    bool apply_silu,
    bool tiled_a,
    int32_t row_offset)
{
    __shared__ float s_red_sum[8];
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

    if (row >= S) {
        I8x8 z{};
        for (int32_t col = static_cast<int32_t>(threadIdx.x) * 8; col < K; col += 2048) {
            if (col + 8 <= K) store_q_vec8(out_q_i8, row, col, K, tiled_a, z);
        }
        return;
    }

    float rstd = 1.0f;
    int64_t mod_base = 0;
    bool has_mod = false;
    if constexpr (MODE == 2) {
        int32_t mr = find_segment_mod_row(segments_dev, n_segments, row + row_offset);
        has_mod = (mr >= 0) && (scale_table != nullptr) && (shift_table != nullptr);
        mod_base = has_mod ? (static_cast<int64_t>(mr) * K) : 0;
        float sum_sq = 0.0f;
        for (int32_t col = static_cast<int32_t>(threadIdx.x) * 8; col < K; col += 2048) {
            BF16x8 px = *reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * K + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(px.v[i]);
                sum_sq += v * v;
            }
        }
        rstd = rsqrtf(block256_sum(sum_sq, s_red_sum, wave_id, lane) / static_cast<float>(K) + eps);
    }

    auto load_and_rot = [&](int32_t wave_col, float (&vals)[8]) {
        const bool active = (wave_col < K);
        const int32_t col = wave_col + lane * 8;
        if (active && col < K) {
            if constexpr (MODE == 1) {
                const int64_t rb = static_cast<int64_t>(row) * (2 * K);
                BF16x8 pg = *reinterpret_cast<const BF16x8*>(x + rb + col);
                BF16x8 pu = *reinterpret_cast<const BF16x8*>(x + rb + K + col);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = silu_f32(__bfloat162float(pg.v[i])) * __bfloat162float(pu.v[i]);
                }
            } else {
                BF16x8 px = *reinterpret_cast<const BF16x8*>(x + static_cast<int64_t>(row) * K + col);
                if constexpr (MODE == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = __bfloat162float(px.v[i]);
                        vals[i] = apply_silu ? silu_f32(v) : v;
                    }
                } else {
                    BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
                    if (has_mod) {
                        BF16x8 psc = *reinterpret_cast<const BF16x8*>(scale_table + mod_base + col);
                        BF16x8 psh = *reinterpret_cast<const BF16x8*>(shift_table + mod_base + col);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float h = (__bfloat162float(px.v[i]) * rstd) * __bfloat162float(pw.v[i]);
                            vals[i] = h * (1.0f + __bfloat162float(psc.v[i])) + __bfloat162float(psh.v[i]);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] = (__bfloat162float(px.v[i]) * rstd) * __bfloat162float(pw.v[i]);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
        }
        if (active) {
            wave32_convrot_256(vals, group_size);
        }
    };

    float local_max = 0.0f;
    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_and_rot(wave_col, vals);
        if (wave_col + lane * 8 < K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(vals[i]));
        }
    }

    float row_scale = fmaxf(block256_max(local_max, s_red_max, wave_id, lane) / 127.0f, 1e-30f);
    if (threadIdx.x == 0) out_scale_f32[row] = row_scale;

    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_and_rot(wave_col, vals);
        const int32_t col = wave_col + lane * 8;
        if (col < K) {
            I8x8 qp;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qp.v[i] = quant_i8_elem(vals[i], row_scale);
            store_q_vec8(out_q_i8, row, col, K, tiled_a, qp);
        }
    }
}

template <int MODE>
void dispatch_convrot(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M,
    int32_t K,
    int32_t group_size,
    float eps,
    bool apply_silu,
    bool tiled_a,
    hipStream_t stream,
    int32_t row_offset = 0)
{
    if (M <= 0 || K <= 0) return;
    const bool valid_group =
        (group_size == 0) ||
        ((group_size == 64 || group_size == 256) && (K % group_size == 0));
    if ((K & 7) != 0 || !valid_group) {
        std::fprintf(stderr,
                     "[r9700::kernels::convrot_quant] Invalid arguments: M=%d K=%d group_size=%d "
                     "(requires K %% 8 == 0 and group_size in {0, 64, 256} dividing K)\n",
                     M, K, group_size);
        return;
    }
    const bool use_tiled_a = tiled_a && ((K & (kTileK - 1)) == 0);
    const int32_t grid_rows = use_tiled_a ? ((M + kTileM - 1) & ~(kTileM - 1)) : M;
    const dim3 grid(static_cast<uint32_t>(grid_rows));
    const dim3 block(256);

    if (K <= 6144) {
        hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, 3>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, group_size, eps, apply_silu, tiled_a, row_offset);
    } else if (K <= 8192) {
        hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, 4>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, group_size, eps, apply_silu, tiled_a, row_offset);
    } else if (K <= 14336) {
        hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, 7>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, group_size, eps, apply_silu, tiled_a, row_offset);
    } else if (K <= 16384) {
        hipLaunchKernelGGL((fused_convrot_quant_reg_kernel<MODE, 8>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, group_size, eps, apply_silu, tiled_a, row_offset);
    } else {
        hipLaunchKernelGGL((fused_convrot_quant_2pass_kernel<MODE>), grid, block, 0, stream,
            x, norm_w, shift_table, scale_table, segments_dev, n_segments,
            out_q_i8, out_scale_f32, M, K, group_size, eps, apply_silu, tiled_a, row_offset);
    }
}

} // namespace

void launch_fused_rmsnorm_mod_convrot_quant_i8(
    const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w,
    const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size,
    float eps, bool tiled_a, hipStream_t stream,
    int32_t row_offset)
{
    dispatch_convrot<2>(x, norm_w, shift_table, scale_table, segments_dev, n_segments,
                        out_q_i8, out_scale_f32, S, K, group_size, eps, false, tiled_a, stream, row_offset);
}

void launch_fused_swiglu_convrot_quant_i8(
    const __hip_bfloat16* fc1_bf16,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S, int32_t K_out, int32_t group_size,
    bool tiled_a, hipStream_t stream)
{
    dispatch_convrot<1>(fc1_bf16, nullptr, nullptr, nullptr, nullptr, 0,
                        out_q_i8, out_scale_f32, S, K_out, group_size, 0.0f, false, tiled_a, stream);
}

void launch_convrot_quant_i8(
    const __hip_bfloat16* x,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M, int32_t K, int32_t group_size,
    bool apply_silu, bool tiled_a, hipStream_t stream)
{
    dispatch_convrot<0>(x, nullptr, nullptr, nullptr, nullptr, 0,
                        out_q_i8, out_scale_f32, M, K, group_size, 0.0f, apply_silu, tiled_a, stream);
}

} // namespace r9700::kernels
