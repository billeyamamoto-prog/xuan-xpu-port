#include "attn_common.hpp"

namespace r9700::kernels {

namespace attn_detail {

// Stage 1: Compute block proxy scores s_blk[h, qb, kb] = (Q_blk_mean * K_blk_mean^T) * (scale * log2e)
// and store directly as order-preserving FP16 uint16 (OPT-A6).
// Grid: (ceil(NQ_act/64), ceil(NK/64), H), Block: 256 threads (16x16 thread grid, 4x4 register tile -> 64x64 block tile).
__global__ __launch_bounds__(256)
void spark_proxy_scores_u16_kernel(
    const float* __restrict__ q_blk_mean, // [H, NQ, 128]
    const float* __restrict__ k_blk_mean, // [H, NK, 128]
    uint16_t* __restrict__ spark_scores,  // [H, NQ, NK] (ordered FP16 uint16)
    int32_t NQ, int32_t NK,
    float scale_log2e,
    int32_t qb_start) {
    __shared__ float smem_q[64][33];
    __shared__ float smem_k[64][33];

    const int32_t qb0 = qb_start + static_cast<int32_t>(blockIdx.x) * 64;
    const int32_t kb0 = static_cast<int32_t>(blockIdx.y) * 64;
    const int32_t h   = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x); // 0..255
    const int32_t ty  = tid >> 4;  // 0..15
    const int32_t tx  = tid & 15;  // 0..15
    const int32_t ld_r = tid >> 3; // 0..31
    const int32_t ld_c = (tid & 7) * 4; // 0, 4, ..., 28

    const float* q_base = q_blk_mean + static_cast<size_t>(h) * NQ * kAttnD;
    const float* k_base = k_blk_mean + static_cast<size_t>(h) * NK * kAttnD;

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    #pragma unroll
    for (int32_t kc = 0; kc < kAttnD; kc += 32) {
        #pragma unroll
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t r = ld_r + pass * 32;
            float4 qv = {0.0f, 0.0f, 0.0f, 0.0f};
            float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (qb0 + r < NQ) {
                qv = *reinterpret_cast<const float4*>(q_base + static_cast<size_t>(qb0 + r) * kAttnD + kc + ld_c);
            }
            if (kb0 + r < NK) {
                kv = *reinterpret_cast<const float4*>(k_base + static_cast<size_t>(kb0 + r) * kAttnD + kc + ld_c);
            }
            smem_q[r][ld_c + 0] = qv.x;
            smem_q[r][ld_c + 1] = qv.y;
            smem_q[r][ld_c + 2] = qv.z;
            smem_q[r][ld_c + 3] = qv.w;
            smem_k[r][ld_c + 0] = kv.x;
            smem_k[r][ld_c + 1] = kv.y;
            smem_k[r][ld_c + 2] = kv.z;
            smem_k[r][ld_c + 3] = kv.w;
        }
        lds_barrier_gfx12();

        #pragma unroll 8
        for (int32_t d = 0; d < 32; ++d) {
            const float q0 = smem_q[ty * 4 + 0][d];
            const float q1 = smem_q[ty * 4 + 1][d];
            const float q2 = smem_q[ty * 4 + 2][d];
            const float q3 = smem_q[ty * 4 + 3][d];
            const float k0 = smem_k[tx * 4 + 0][d];
            const float k1 = smem_k[tx * 4 + 1][d];
            const float k2 = smem_k[tx * 4 + 2][d];
            const float k3 = smem_k[tx * 4 + 3][d];
            acc[0][0] = fmaf(q0, k0, acc[0][0]);
            acc[0][1] = fmaf(q0, k1, acc[0][1]);
            acc[0][2] = fmaf(q0, k2, acc[0][2]);
            acc[0][3] = fmaf(q0, k3, acc[0][3]);
            acc[1][0] = fmaf(q1, k0, acc[1][0]);
            acc[1][1] = fmaf(q1, k1, acc[1][1]);
            acc[1][2] = fmaf(q1, k2, acc[1][2]);
            acc[1][3] = fmaf(q1, k3, acc[1][3]);
            acc[2][0] = fmaf(q2, k0, acc[2][0]);
            acc[2][1] = fmaf(q2, k1, acc[2][1]);
            acc[2][2] = fmaf(q2, k2, acc[2][2]);
            acc[2][3] = fmaf(q2, k3, acc[2][3]);
            acc[3][0] = fmaf(q3, k0, acc[3][0]);
            acc[3][1] = fmaf(q3, k1, acc[3][1]);
            acc[3][2] = fmaf(q3, k2, acc[3][2]);
            acc[3][3] = fmaf(q3, k3, acc[3][3]);
        }
        if (kc + 32 < kAttnD) {
            lds_barrier_gfx12();
        }
    }

    #pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t qr = qb0 + ty * 4 + i;
        if (qr < NQ) {
            uint16_t* dst_row = spark_scores + (static_cast<size_t>(h) * NQ + qr) * NK;
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t kr = kb0 + tx * 4 + j;
                if (kr < NK) {
                    const float sc = fminf(fmaxf(acc[i][j] * scale_log2e, -65504.0f), 65504.0f);
                    dst_row[kr] = float_to_ordered_u16(sc);
                }
            }
        }
    }
}

// Stage 2: Select exact blocks (top-k on non-sink unioned with |kb - (qb + qb_diag_offset)| <= 1
// and [sink_kv0, sink_kv1)) via 2-pass 256-bin radix histogram Top-K on ordered FP16 uint16
// + parallel prefix compaction, and pre-reduce pooled tail (m_tail, l_tail, o_tail[128]) per (h, qb).
// Grid: (ceil(NQ_act/8), H, 1), Block: 256 threads. Supports NK up to 65535 (S_kv <= 4,194,240) in 32 KiB LDS.
static constexpr int32_t kMaxSparkBlocks   = 65535;
static constexpr int32_t kTailKTile        = 2048;
static constexpr int32_t kSparkSelectQTile = 8;

__device__ __forceinline__ float ordered_u16_to_float(uint16_t ou) {
    uint16_t raw = (ou & 0x8000u) ? static_cast<uint16_t>(ou ^ 0x8000u) : static_cast<uint16_t>(~ou);
    return static_cast<float>(__builtin_bit_cast(_Float16, raw));
}

__device__ __forceinline__ float wave32_sum_f32_local(float v) {
    int b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, false));
    b = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlane16(b, b, 0xfedcba98u, 0x76543210u, false, false));
    return v + swap_half_wave32(v);
}

__device__ __forceinline__ void wave_ds_fence() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    __threadfence_block();
#endif
}

__device__ __forceinline__ void wave32_hist_add(int32_t* __restrict__ hist, uint32_t bin, int32_t lane) {
    const uint32_t fb = __builtin_amdgcn_readfirstlane(bin);
    const uint32_t m  = __builtin_amdgcn_ballot_w32(bin == fb);
    if (bin == fb) {
        if (static_cast<int32_t>(__builtin_ctz(m)) == lane) {
            atomicAdd(&hist[fb], __popc(m));
        }
    } else {
        atomicAdd(&hist[bin], 1);
    }
}

__global__ __launch_bounds__(256)
void spark_select_and_tail_kernel(
    const uint16_t* __restrict__ spark_scores,    // [H, NQ, NK] (ordered FP16 uint16)
    const float*    __restrict__ v_blk_sum,       // [H, NK, 128]
    uint16_t*       __restrict__ spark_exact_idx, // [H, NQ, NK] (NK <= 65535)
    int32_t*        __restrict__ spark_exact_cnt, // [H, NQ]
    float*          __restrict__ spark_tail_ml,   // [H, NQ, 2]
    float*          __restrict__ spark_tail_o,    // [H, NQ, 128]
    int32_t S_kv, int32_t NQ, int32_t NK,
    float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail,
    int32_t qb_start,
    int32_t qb_diag_offset) {
    // Exact 32 KiB union LDS -> 2 CTAs / WGP (4 waves / SIMD32) + tiled Phase-2 supporting NK <= 65535
    union alignas(16) SharedSelect32K {
        struct {
            int32_t hist[kSparkSelectQTile][256]; // 8192 B
            int32_t any_tail;
        } s;
        _Float16 w16_t[kTailKTile][kSparkSelectQTile]; // 32768 B (16B = uint4 per kb)
        float4   s_o4[kSparkSelectQTile][8][32];       // 32768 B
    };
    __shared__ SharedSelect32K sm;

    const int32_t qb_base = qb_start + static_cast<int32_t>(blockIdx.x) * kSparkSelectQTile;
    const int32_t q_cnt   = min(kSparkSelectQTile, NQ - qb_base);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t d4      = tid & 31;  // lane 0..31
    const int32_t w_grp   = tid >> 5;  // wave 0..7

    if (q_cnt <= 0) return;

    const int32_t sink0  = max(0, sink_kv0);
    const int32_t sink1  = min(NK, sink_kv1);
    const int32_t n_sink = max(0, sink1 - sink0);
    const float clamped_ratio = !(topk_ratio >= 0.0f) ? 0.0f : (topk_ratio > 1.0f ? 1.0f : topk_ratio);
    int32_t topk = static_cast<int32_t>(__builtin_rintf(clamped_ratio * static_cast<float>(NK - n_sink)));
    if (NK > 1) {
        topk = max(1, min(topk, NK - 1));
    } else {
        topk = 0;
    }
    const int32_t n_non_sink = max(0, NK - n_sink);
    const int32_t k_select   = min(topk, n_non_sink);
    const int32_t n_iters    = (NK + 31) >> 5;

    uint16_t thr_u16  = 0xFFFFu;
    float    m_tail   = -1e30f;
    bool     has_tail = false;

    // Phase 1: All 8 waves independently select 1 query block directly from global uint16 spark_scores
    if (w_grp < q_cnt) {
        const int32_t qb         = qb_base + w_grp;
        const int32_t qb_diag    = qb + qb_diag_offset;
        const size_t  hq_idx     = static_cast<size_t>(h) * NQ + qb;
        const uint16_t* scores_row = spark_scores + hq_idx * NK;
        int32_t*      my_hist    = sm.s.hist[w_grp];

        if (k_select > 0 && k_select < n_non_sink) {
            #pragma unroll
            for (int32_t b = d4; b < 256; b += 32) my_hist[b] = 0;
            wave_ds_fence();

            for (int32_t it = 0; it < n_iters; ++it) {
                const int32_t i = (it << 5) + d4;
                if (i < NK && !(i >= sink0 && i < sink1)) {
                    const uint16_t u = scores_row[i];
                    wave32_hist_add(my_hist, static_cast<uint32_t>(u >> 8), d4);
                }
            }
            wave_ds_fence();

            int32_t target_hi = 0;
            int32_t rem_k     = k_select;
            int32_t acc       = 0;
            #pragma nounroll
            for (int32_t c = 0; c < 8; ++c) {
                const int32_t b   = 255 - (c * 32 + d4);
                const int32_t cnt = my_hist[b];
                const int32_t chunk_sum = wave32_sum_i32(cnt);
                if (acc + chunk_sum >= k_select) {
                    int32_t chosen_hi = 0;
                    int32_t rk        = k_select;
                    if (d4 == 0) {
                        int32_t run = acc;
                        #pragma nounroll
                        for (int32_t j = 0; j < 32; ++j) {
                            const int32_t bj = 255 - (c * 32 + j);
                            const int32_t cj = my_hist[bj];
                            if (run + cj >= k_select) {
                                chosen_hi = bj;
                                rk = k_select - run;
                                break;
                            }
                            run += cj;
                        }
                    }
                    target_hi = __builtin_amdgcn_readfirstlane(chosen_hi);
                    rem_k     = __builtin_amdgcn_readfirstlane(rk);
                    break;
                }
                acc += chunk_sum;
            }

            #pragma unroll
            for (int32_t b = d4; b < 256; b += 32) my_hist[b] = 0;
            wave_ds_fence();

            const uint16_t thi_u16 = static_cast<uint16_t>(target_hi);
            for (int32_t it = 0; it < n_iters; ++it) {
                const int32_t i = (it << 5) + d4;
                if (i < NK && !(i >= sink0 && i < sink1)) {
                    const uint16_t u = scores_row[i];
                    if ((u >> 8) == thi_u16) {
                        wave32_hist_add(my_hist, static_cast<uint32_t>(u & 0xFFu), d4);
                    }
                }
            }
            wave_ds_fence();

            int32_t target_lo = 0;
            acc = 0;
            #pragma nounroll
            for (int32_t c = 0; c < 8; ++c) {
                const int32_t b   = 255 - (c * 32 + d4);
                const int32_t cnt = my_hist[b];
                const int32_t chunk_sum = wave32_sum_i32(cnt);
                if (acc + chunk_sum >= rem_k) {
                    int32_t chosen_lo = 0;
                    if (d4 == 0) {
                        int32_t run = acc;
                        #pragma nounroll
                        for (int32_t j = 0; j < 32; ++j) {
                            const int32_t bj = 255 - (c * 32 + j);
                            const int32_t cj = my_hist[bj];
                            if (run + cj >= rem_k) {
                                chosen_lo = bj;
                                break;
                            }
                            run += cj;
                        }
                    }
                    target_lo = __builtin_amdgcn_readfirstlane(chosen_lo);
                    break;
                }
                acc += chunk_sum;
            }
            thr_u16 = static_cast<uint16_t>((target_hi << 8) | target_lo);
        }

        uint16_t* exact_dst = spark_exact_idx + hq_idx * NK;
        int32_t   exact_cnt = 0;
        float     m_local   = -1e30f;
        for (int32_t it = 0; it < n_iters; ++it) {
            const int32_t i = (it << 5) + d4;
            bool ex = false;
            if (i < NK) {
                const uint16_t u = scores_row[i];
                if (k_select >= n_non_sink) {
                    ex = true;
                } else {
                    const bool is_diag = (i >= qb_diag - 1) && (i <= qb_diag + 1);
                    const bool is_sink = (i >= sink0) && (i < sink1);
                    ex = is_diag || is_sink || (k_select > 0 && u >= thr_u16);
                }
                if (!ex) {
                    m_local = fmaxf(m_local, ordered_u16_to_float(u));
                }
            }
            const uint32_t mask = __builtin_amdgcn_ballot_w32(ex);
            if (ex) {
                const uint32_t prefix = __builtin_amdgcn_mbcnt_lo(mask, 0u);
                exact_dst[exact_cnt + static_cast<int32_t>(prefix)] = static_cast<uint16_t>(i);
            }
            exact_cnt += __popc(mask);
        }
        if (d4 == 0) {
            spark_exact_cnt[hq_idx] = exact_cnt;
        }

        const int32_t tail_cnt = NK - exact_cnt;
        has_tail = include_tail && (tail_cnt > 0);
        if (!has_tail) {
            if (d4 == 0) {
                spark_tail_ml[hq_idx * 2 + 0] = -1e30f;
                spark_tail_ml[hq_idx * 2 + 1] = 0.0f;
            }
        } else {
            m_tail = wave32_max_f32(m_local);
            float l_local = 0.0f;
            for (int32_t it = 0; it < n_iters; ++it) {
                const int32_t i = (it << 5) + d4;
                if (i < NK) {
                    const uint16_t u = scores_row[i];
                    const bool is_diag = (i >= qb_diag - 1) && (i <= qb_diag + 1);
                    const bool is_sink = (i >= sink0) && (i < sink1);
                    const bool ex = is_diag || is_sink || (k_select > 0 && u >= thr_u16);
                    if (!ex) {
                        const int32_t len = min(64, S_kv - i * 64);
                        const float w = __builtin_amdgcn_exp2f(ordered_u16_to_float(u) - m_tail);
                        l_local += static_cast<float>(len) * w;
                    }
                }
            }
            const float l_tail = wave32_sum_f32_local(l_local);
            if (d4 == 0) {
                spark_tail_ml[hq_idx * 2 + 0] = m_tail;
                spark_tail_ml[hq_idx * 2 + 1] = l_tail;
            }
        }
    }

    // WAR safety barrier: ensure all waves finish Phase-1 LDS reads before modifying sm.s.any_tail / union
    lds_barrier_gfx12();
    if (tid == 0) sm.s.any_tail = 0;
    lds_barrier_gfx12();
    if (has_tail && d4 == 0) sm.s.any_tail = 1;
    lds_barrier_gfx12();
    const int32_t any_tail = sm.s.any_tail;
    lds_barrier_gfx12();

    if (!include_tail || any_tail == 0) {
        for (int32_t qi = 0; qi < q_cnt; ++qi) {
            if (tid < kAttnD) {
                spark_tail_o[(static_cast<size_t>(h) * NQ + (qb_base + qi)) * kAttnD + tid] = 0.0f;
            }
        }
        return;
    }

    // Phase 2: Stream NK in tiles of kTailKTile (2048) through 32 KiB union LDS w16_t[kTailKTile][8]
    // All 8 waves sweep V_blk_sum once per tile across Q_TILE=8 query blocks using 128-bit LDS weight loads
    const float4* v_sum_head4 = reinterpret_cast<const float4*>(
        v_blk_sum + static_cast<size_t>(h) * NK * kAttnD);
    const uint4* w16_vec = reinterpret_cast<const uint4*>(&sm.w16_t[0][0]);

    float4 o_acc[kSparkSelectQTile];
    #pragma unroll
    for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
        o_acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    auto accum_kb = [&](const float4& v, const uint4& wp) __attribute__((always_inline)) {
        const f16x2 h01 = __builtin_bit_cast(f16x2, wp.x);
        const f16x2 h23 = __builtin_bit_cast(f16x2, wp.y);
        const f16x2 h45 = __builtin_bit_cast(f16x2, wp.z);
        const f16x2 h67 = __builtin_bit_cast(f16x2, wp.w);
        const float w[8] = {
            static_cast<float>(h01[0]), static_cast<float>(h01[1]),
            static_cast<float>(h23[0]), static_cast<float>(h23[1]),
            static_cast<float>(h45[0]), static_cast<float>(h45[1]),
            static_cast<float>(h67[0]), static_cast<float>(h67[1])
        };
        #pragma unroll
        for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
            o_acc[qi].x = fmaf(w[qi], v.x, o_acc[qi].x);
            o_acc[qi].y = fmaf(w[qi], v.y, o_acc[qi].y);
            o_acc[qi].z = fmaf(w[qi], v.z, o_acc[qi].z);
            o_acc[qi].w = fmaf(w[qi], v.w, o_acc[qi].w);
        }
    };

    for (int32_t kb_tile = 0; kb_tile < NK; kb_tile += kTailKTile) {
        const int32_t tile_len   = min(kTailKTile, NK - kb_tile);
        const int32_t tile_iters = (tile_len + 31) >> 5;

        if (has_tail) {
            const int32_t qb         = qb_base + w_grp;
            const int32_t qb_diag    = qb + qb_diag_offset;
            const uint16_t* scores_row = spark_scores + (static_cast<size_t>(h) * NQ + qb) * NK + kb_tile;
            for (int32_t it = 0; it < tile_iters; ++it) {
                const int32_t li = (it << 5) + d4;
                if (li < tile_len) {
                    const int32_t i = kb_tile + li;
                    const uint16_t u = scores_row[li];
                    const bool is_diag = (i >= qb_diag - 1) && (i <= qb_diag + 1);
                    const bool is_sink = (i >= sink0) && (i < sink1);
                    const bool ex = is_diag || is_sink || (k_select > 0 && u >= thr_u16);
                    const float w = ex ? 0.0f : __builtin_amdgcn_exp2f(ordered_u16_to_float(u) - m_tail);
                    sm.w16_t[li][w_grp] = static_cast<_Float16>(w);
                }
            }
        } else {
            for (int32_t li = d4; li < tile_len; li += 32) {
                sm.w16_t[li][w_grp] = static_cast<_Float16>(0.0f);
            }
        }
        lds_barrier_gfx12();

        const float4* v_tile4 = v_sum_head4 + static_cast<size_t>(kb_tile) * 32;
        int32_t li = w_grp;
        for (; li + 24 < tile_len; li += 32) {
            const float4 v0  = v_tile4[static_cast<size_t>(li + 0)  * 32 + d4];
            const float4 v1  = v_tile4[static_cast<size_t>(li + 8)  * 32 + d4];
            const float4 v2  = v_tile4[static_cast<size_t>(li + 16) * 32 + d4];
            const float4 v3  = v_tile4[static_cast<size_t>(li + 24) * 32 + d4];
            const uint4  wp0 = w16_vec[li + 0];
            const uint4  wp1 = w16_vec[li + 8];
            const uint4  wp2 = w16_vec[li + 16];
            const uint4  wp3 = w16_vec[li + 24];
            accum_kb(v0, wp0);
            accum_kb(v1, wp1);
            accum_kb(v2, wp2);
            accum_kb(v3, wp3);
        }
        for (; li < tile_len; li += 8) {
            const float4 v0  = v_tile4[static_cast<size_t>(li) * 32 + d4];
            const uint4  wp0 = w16_vec[li];
            accum_kb(v0, wp0);
        }
        lds_barrier_gfx12();
    }

    #pragma unroll
    for (int32_t qi = 0; qi < kSparkSelectQTile; ++qi) {
        sm.s_o4[qi][w_grp][d4] = o_acc[qi];
    }
    lds_barrier_gfx12();

    if (w_grp < q_cnt) {
        float4 sum4 = sm.s_o4[w_grp][0][d4];
        #pragma unroll
        for (int32_t g = 1; g < 8; ++g) {
            float4 v = sm.s_o4[w_grp][g][d4];
            sum4.x += v.x;
            sum4.y += v.y;
            sum4.z += v.z;
            sum4.w += v.w;
        }
        const size_t out_hq = static_cast<size_t>(h) * NQ + (qb_base + w_grp);
        reinterpret_cast<float4*>(spark_tail_o + out_hq * kAttnD)[d4] = sum4;
    }
}

// Stage 3: Main gfx1201 Wave32 WMMA Spark/Sol Attention Kernel (OPT-A2)
// Branchless clamped-index dual K + V^T VMEM prefetch overlapped across Pair 0 / Pair 1 WMMAs.
template <bool Aligned64>
__global__
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(9, 9)))
void attn_spark_wmma_kernel(
    const int8_t*   __restrict__ q_i8,
    const float*    __restrict__ q_scale,
    const int8_t*   __restrict__ k_i8,
    const float*    __restrict__ k_scale,
    const uint8_t*  __restrict__ v_t_fp8,
    const float*    __restrict__ v_scale,
    const uint16_t* __restrict__ spark_exact_idx,
    const int32_t*  __restrict__ spark_exact_cnt,
    const float*    __restrict__ spark_tail_ml,
    const float*    __restrict__ spark_tail_o,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t NQ, int32_t NK,
    float attn_scale,
    bool include_tail,
    int32_t q_row_start) {
    __shared__ uint4 smem_k[64][8];
    __shared__ uint4 smem_vt[128][4];

    const int32_t qb      = (q_row_start >> 6) + static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const size_t q_s_pad = static_cast<size_t>(NQ) * 64;
    const size_t k_s_pad = static_cast<size_t>(NK) * 64;
    const size_t hq_idx  = static_cast<size_t>(h) * NQ + qb;
    const int32_t q_global  = qb * 64 + wave_id * 16 + idx16;
    const int32_t q_clamped = (q_global < S_q) ? q_global : (S_q - 1);

    i32x2 q_reg[8];
    const int8_t* q_row_ptr = q_i8 + (static_cast<size_t>(h) * q_s_pad + q_clamped) * kAttnD;
    #pragma unroll
    for (int32_t ds = 0; ds < 8; ++ds) {
        q_reg[ds] = *reinterpret_cast<const i32x2*>(q_row_ptr + ds * 16 + half * 8);
    }
    const float q_row_scale_log2e =
        q_scale[static_cast<size_t>(h) * q_s_pad + q_clamped] * attn_scale * kLog2E;

    f32x8 o_acc[8];
    #pragma unroll
    for (int32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float neg_m_shifted = 8.0f - (-1e20f);
    float l_i = 0.0f;

    const int8_t*  k_head_base  = k_i8    + static_cast<size_t>(h) * k_s_pad * kAttnD;
    const float*   ks_head_base = k_scale + static_cast<size_t>(h) * NK;
    const uint8_t* vt_head_base = v_t_fp8 + static_cast<size_t>(h) * NK * (kAttnD * kAttnBc);

    const uint16_t* exact_list = spark_exact_idx + hq_idx * NK;
    const int32_t   n_exact    = spark_exact_cnt[hq_idx];
    const int32_t   full_nk    = S_kv >> 6;

    const uint8_t* smem_k_u8  = reinterpret_cast<const uint8_t*>(&smem_k[0][0]);
    const uint8_t* smem_vt_u8 = reinterpret_cast<const uint8_t*>(&smem_vt[0][0]);
    const uint32_t sw_k       = static_cast<uint32_t>(idx16 & 7);
    const uint32_t ph_k       = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t k_row_off  = static_cast<uint32_t>(idx16 * 128) + ph_k * 8u;
    const uint32_t sw_vt      = static_cast<uint32_t>((idx16 >> 1) & 3);
    const uint32_t vt_row_off = static_cast<uint32_t>(idx16 * 64) + ph_k * 8u;

    if (n_exact > 0) {
        int32_t kb = static_cast<int32_t>(exact_list[0]);
        {
            const uint4* k_src4  = reinterpret_cast<const uint4*>(
                k_head_base + static_cast<size_t>(kb) * (64 * kAttnD));
            const uint4* vt_src4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(kb) * (kAttnD * kAttnBc));
            #pragma unroll
            for (int32_t it = 0; it < 4; ++it) {
                const int32_t vec_idx = it * 128 + tid;
                store_k_lds(smem_k, vec_idx >> 3, vec_idx & 7, k_src4[vec_idx]);
                store_vt_lds(smem_vt, vec_idx >> 2, vec_idx & 3, vt_src4[vec_idx]);
            }
        }
        float s_scale = q_row_scale_log2e * ks_head_base[kb];
        lds_barrier_gfx12();

        auto run_pair = [&](int32_t kb_t0, bool is_full, int32_t ks_base) __attribute__((always_inline)) {
            if constexpr (!Aligned64) {
                if (kb_t0 + ks_base * 16 >= S_kv) {
                    return;
                }
            }

            i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t k_base = k_row_off + static_cast<uint32_t>(ks_base * 2048);
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                const uint32_t off = k_base + ((static_cast<uint32_t>(ds) ^ sw_k) << 4);
                i32x2 a_k0 = lds_load_b64_off(smem_k_u8, off);
                i32x2 a_k1 = lds_load_b64_off(smem_k_u8, off + 2048u);
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_k0, true, q_reg[ds], acc0, false);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_k1, true, q_reg[ds], acc1, false);
            }

            float m_pair;
            if (Aligned64 || is_full) {
                int32_t m_i32 = acc0[0];
                #pragma unroll
                for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc0[r]);
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc1[r]);
                const int32_t m_i32_wave = max(m_i32, swap_half_wave32_i32(m_i32));
                m_pair = static_cast<float>(m_i32_wave) * s_scale;
            } else {
                const int32_t rem0 = S_kv - (kb_t0 + ks_base * 16 + half * 8);
                float m_local = -1e30f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    if (r < rem0) m_local = fmaxf(m_local, static_cast<float>(acc0[r]) * s_scale);
                    if (r + 16 < rem0) m_local = fmaxf(m_local, static_cast<float>(acc1[r]) * s_scale);
                }
                m_pair = fmaxf(m_local, swap_half_wave32(m_local));
            }

            if (!wave32_any(m_pair > m_i + kPvTauLog2)) {
                return;
            }
            if (m_pair > m_i) {
                const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
                l_i *= alpha;
                #pragma unroll
                for (int32_t dt = 0; dt < 8; ++dt) {
                    o_acc[dt] *= alpha;
                }
                m_i = m_pair;
                neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);
            }

            __builtin_amdgcn_sched_barrier(0);
            float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[0]), s_scale, neg_m_shifted));
            float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[1]), s_scale, neg_m_shifted));
            float p2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[2]), s_scale, neg_m_shifted));
            float p3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[3]), s_scale, neg_m_shifted));
            if constexpr (!Aligned64) {
                if (!is_full) {
                    const int32_t rem = S_kv - (kb_t0 + ks_base * 16 + half * 8);
                    if (0 >= rem) p0 = 0.0f;
                    if (1 >= rem) p1 = 0.0f;
                    if (2 >= rem) p2 = 0.0f;
                    if (3 >= rem) p3 = 0.0f;
                }
            }
            float p_sum_local = (p0 + p1) + (p2 + p3);
            i32x2 p_fp8_0;
            p_fp8_0[0] = pack_4xf32_prob_to_fp8_e4m3(p0, p1, p2, p3);

            float p4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[4]), s_scale, neg_m_shifted));
            float p5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[5]), s_scale, neg_m_shifted));
            float p6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[6]), s_scale, neg_m_shifted));
            float p7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc0[7]), s_scale, neg_m_shifted));
            if constexpr (!Aligned64) {
                if (!is_full) {
                    const int32_t rem = S_kv - (kb_t0 + ks_base * 16 + half * 8);
                    if (4 >= rem) p4 = 0.0f;
                    if (5 >= rem) p5 = 0.0f;
                    if (6 >= rem) p6 = 0.0f;
                    if (7 >= rem) p7 = 0.0f;
                }
            }
            p_sum_local += (p4 + p5) + (p6 + p7);
            p_fp8_0[1] = pack_4xf32_prob_to_fp8_e4m3(p4, p5, p6, p7);
            __builtin_amdgcn_sched_barrier(0);

            const uint32_t vt_off0 = vt_row_off + ((static_cast<uint32_t>(ks_base + 0) ^ sw_vt) << 4);
            #pragma unroll
            for (int32_t dt = 0; dt < 4; ++dt) {
                i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off0 + static_cast<uint32_t>(dt * 1024));
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    a_vt, p_fp8_0, o_acc[dt]);
            }

            float q0 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[0]), s_scale, neg_m_shifted));
            float q1 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[1]), s_scale, neg_m_shifted));
            float q2 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[2]), s_scale, neg_m_shifted));
            float q3 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[3]), s_scale, neg_m_shifted));
            if constexpr (!Aligned64) {
                if (!is_full) {
                    const int32_t rem = S_kv - (kb_t0 + (ks_base + 1) * 16 + half * 8);
                    if (0 >= rem) q0 = 0.0f;
                    if (1 >= rem) q1 = 0.0f;
                    if (2 >= rem) q2 = 0.0f;
                    if (3 >= rem) q3 = 0.0f;
                }
            }
            p_sum_local += (q0 + q1) + (q2 + q3);
            i32x2 p_fp8_1;
            p_fp8_1[0] = pack_4xf32_prob_to_fp8_e4m3(q0, q1, q2, q3);

            #pragma unroll
            for (int32_t dt = 4; dt < 8; ++dt) {
                i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off0 + static_cast<uint32_t>(dt * 1024));
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    a_vt, p_fp8_0, o_acc[dt]);
            }

            float q4 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[4]), s_scale, neg_m_shifted));
            float q5 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[5]), s_scale, neg_m_shifted));
            float q6 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[6]), s_scale, neg_m_shifted));
            float q7 = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc1[7]), s_scale, neg_m_shifted));
            if constexpr (!Aligned64) {
                if (!is_full) {
                    const int32_t rem = S_kv - (kb_t0 + (ks_base + 1) * 16 + half * 8);
                    if (4 >= rem) q4 = 0.0f;
                    if (5 >= rem) q5 = 0.0f;
                    if (6 >= rem) q6 = 0.0f;
                    if (7 >= rem) q7 = 0.0f;
                }
            }
            p_sum_local += (q4 + q5) + (q6 + q7);
            p_fp8_1[1] = pack_4xf32_prob_to_fp8_e4m3(q4, q5, q6, q7);
            l_i += p_sum_local + swap_half_wave32(p_sum_local);

            const uint32_t vt_off1 = vt_row_off + ((static_cast<uint32_t>(ks_base + 1) ^ sw_vt) << 4);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int32_t dt = 0; dt < 4; ++dt) {
                i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off1 + static_cast<uint32_t>(dt * 1024));
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    a_vt, p_fp8_1, o_acc[dt]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int32_t dt = 4; dt < 8; ++dt) {
                i32x2 a_vt = lds_load_b64_off(smem_vt_u8, vt_off1 + static_cast<uint32_t>(dt * 1024));
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    a_vt, p_fp8_1, o_acc[dt]);
            }
        };

        for (int32_t ei = 0; ei < n_exact; ++ei) {
            const int32_t kb_t0   = kb * 64;
            const bool    is_full = Aligned64 ? true : (kb < full_nk);
            const bool    has_nxt = (ei + 1 < n_exact);
            const int32_t next_ei = has_nxt ? (ei + 1) : ei;
            const int32_t next_kb = static_cast<int32_t>(exact_list[next_ei]);

            // Branchless clamped K prefetch overlapped with Pair 0 (32 WMMAs)
            const uint4* next_k4 = reinterpret_cast<const uint4*>(
                k_head_base + static_cast<size_t>(next_kb) * (64 * kAttnD));
            const uint4 pf_k0 = next_k4[tid];
            const uint4 pf_k1 = next_k4[tid + 128];
            const uint4 pf_k2 = next_k4[tid + 256];
            const uint4 pf_k3 = next_k4[tid + 384];
            __builtin_amdgcn_sched_barrier(0);

            run_pair(kb_t0, is_full, 0);

            // Branchless clamped V^T + k_scale prefetch overlapped with Pair 1 (32 WMMAs)
            __builtin_amdgcn_sched_barrier(0);
            const uint4* next_vt4 = reinterpret_cast<const uint4*>(
                vt_head_base + static_cast<size_t>(next_kb) * (kAttnD * kAttnBc));
            const uint4 pf_vt0  = next_vt4[tid];
            const uint4 pf_vt1  = next_vt4[tid + 128];
            const uint4 pf_vt2  = next_vt4[tid + 256];
            const uint4 pf_vt3  = next_vt4[tid + 384];
            const float next_ks = ks_head_base[next_kb];
            __builtin_amdgcn_sched_barrier(0);

            run_pair(kb_t0, is_full, 2);

            __builtin_amdgcn_sched_barrier(0);
            if (has_nxt) {
                lds_barrier_gfx12();
                store_k_lds(smem_k,  tid >> 3,        tid & 7, pf_k0);
                store_k_lds(smem_k, (tid + 128) >> 3, tid & 7, pf_k1);
                store_k_lds(smem_k, (tid + 256) >> 3, tid & 7, pf_k2);
                store_k_lds(smem_k, (tid + 384) >> 3, tid & 7, pf_k3);
                store_vt_lds(smem_vt,  tid >> 2,        tid & 3, pf_vt0);
                store_vt_lds(smem_vt, (tid + 128) >> 2, tid & 3, pf_vt1);
                store_vt_lds(smem_vt, (tid + 256) >> 2, tid & 3, pf_vt2);
                store_vt_lds(smem_vt, (tid + 384) >> 2, tid & 3, pf_vt3);
                s_scale = q_row_scale_log2e * next_ks;
                kb = next_kb;
                lds_barrier_gfx12();
            }
        }
    }

    // Epilogue: merge pooled tail (m_tail, l_tail, o_tail) into online softmax and write BF16
    if (q_global >= q_row_start && q_global < S_q) {
        const float* vs_ptr = v_scale + static_cast<size_t>(h) * kAttnD;
        __hip_bfloat16* out_row = out_bf16 +
            (static_cast<size_t>(q_global) * H + h) * kAttnD;

        float m_tail = -1e30f;
        float l_tail = 0.0f;
        if (include_tail) {
            m_tail = spark_tail_ml[hq_idx * 2 + 0];
            l_tail = spark_tail_ml[hq_idx * 2 + 1];
        }

        if (l_tail > 0.0f) {
            const float l_exact     = l_i * (1.0f / 256.0f);
            const float m_final     = fmaxf(m_i, m_tail);
            const float alpha_exact = __builtin_amdgcn_exp2f(m_i - m_final);
            const float alpha_tail  = __builtin_amdgcn_exp2f(m_tail - m_final);
            const float l_final     = l_exact * alpha_exact + l_tail * alpha_tail;
            const float inv_l       = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
            const float exact_mul   = (alpha_exact * (1.0f / 256.0f)) * inv_l;
            const float tail_mul    = alpha_tail * inv_l;
            const float* ot_ptr     = spark_tail_o + hq_idx * kAttnD;

            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                __builtin_amdgcn_sched_barrier(0);
                const int32_t d_base = dt * 16 + half * 8;
                __hip_bfloat16 out_vec[8];
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float exact_v = o_acc[dt][r] * (vs_ptr[d_base + r] * exact_mul);
                    float tail_v  = ot_ptr[d_base + r] * tail_mul;
                    out_vec[r] = static_cast<__hip_bfloat16>(exact_v + tail_v);
                }
                *reinterpret_cast<uint4*>(out_row + d_base) = *reinterpret_cast<const uint4*>(out_vec);
            }
        } else {
            const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                const int32_t d_base = dt * 16 + half * 8;
                __hip_bfloat16 out_vec[8];
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float val = o_acc[dt][r] * (vs_ptr[d_base + r] * inv_denom);
                    out_vec[r] = static_cast<__hip_bfloat16>(val);
                }
                *reinterpret_cast<uint4*>(out_row + d_base) = *reinterpret_cast<const uint4*>(out_vec);
            }
        }
    }
}

void launch_attn_spark_proxy(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb_start = ((q_row_start > 0) ? q_row_start : 0) / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0 || nk <= 0) return;
    dim3 score_grid(
        static_cast<uint32_t>((nq_act + 63) / 64),
        static_cast<uint32_t>((nk + 63) / 64),
        static_cast<uint32_t>(H));
    spark_proxy_scores_u16_kernel<<<score_grid, 256, 0, stream>>>(
        ws.q_blk_mean, ws.k_blk_mean, ws.spark_scores,
        nq, nk, scale * kLog2E, qb_start);
}

void launch_attn_spark_select(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start,
    int32_t qb_diag_offset) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    if (nk <= 0 || nk > kMaxSparkBlocks) return;
    const int32_t qb_start = ((q_row_start > 0) ? q_row_start : 0) / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0) return;
    const float safe_ratio = !(topk_ratio >= 0.0f) ? 0.0f : (topk_ratio > 1.0f ? 1.0f : topk_ratio);
    dim3 sel_grid(
        static_cast<uint32_t>((nq_act + kSparkSelectQTile - 1) / kSparkSelectQTile),
        static_cast<uint32_t>(H),
        1);
    spark_select_and_tail_kernel<<<sel_grid, 256, 0, stream>>>(
        ws.spark_scores, ws.v_blk_sum,
        ws.spark_exact_idx, ws.spark_exact_cnt,
        ws.spark_tail_ml, ws.spark_tail_o,
        S_kv, nq, nk, safe_ratio, sink_kv0, sink_kv1, include_tail, qb_start, qb_diag_offset);
}

void launch_attn_spark_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start) {
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S_q || S_kv <= 0 || H <= 0) return;
    const int32_t nq = (S_q + kAttnBr - 1) / kAttnBr;
    const int32_t nk = (S_kv + kAttnBc - 1) / kAttnBc;
    const int32_t qb_start = q_start / kAttnBr;
    const int32_t nq_act = nq - qb_start;
    if (nq_act <= 0 || nk <= 0) return;
    dim3 sel_grid(static_cast<uint32_t>(nq_act), static_cast<uint32_t>(H), 1);
    if ((S_kv & 63) == 0) {
        attn_spark_wmma_kernel<true><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale,
            ws.spark_exact_idx, ws.spark_exact_cnt, ws.spark_tail_ml, ws.spark_tail_o,
            out_bf16, S_q, S_kv, H, nq, nk, scale, include_tail, q_start);
    } else {
        attn_spark_wmma_kernel<false><<<sel_grid, 128, 0, stream>>>(
            ws.q_i8, ws.q_scale, ws.k_i8, ws.k_scale, ws.v_t_fp8, ws.v_scale,
            ws.spark_exact_idx, ws.spark_exact_cnt, ws.spark_tail_ml, ws.spark_tail_o,
            out_bf16, S_q, S_kv, H, nq, nk, scale, include_tail, q_start);
    }
}

} // namespace attn_detail

void launch_attn_spark_wmma(
    const AttnQKVDesc& qkv,
    __hip_bfloat16* out_bf16,
    void* workspace,
    int32_t S, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start) {
    if (S <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!workspace || !out_bf16 || !qkv.q || !qkv.k || !qkv.v) return;
    if (qkv.row_stride_elems < static_cast<int64_t>(H) * D || (qkv.row_stride_elems & 7) != 0) return;
    if (((reinterpret_cast<uintptr_t>(workspace) |
          reinterpret_cast<uintptr_t>(out_bf16) |
          reinterpret_cast<uintptr_t>(qkv.k) |
          reinterpret_cast<uintptr_t>(qkv.v)) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(qkv.q) & 7ULL) != 0ULL) {
        return;
    }
    const int32_t nk = (S + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk > attn_detail::kMaxSparkBlocks) {
        launch_attn_dense_wmma(qkv, out_bf16, workspace, S, H, D, scale, stream, q_row_start);
        return;
    }
    const int32_t q_start = (q_row_start > 0) ? q_row_start : 0;
    if (q_start >= S) return;
    const int32_t q_prep_start = (q_start / attn_detail::kAttnBr) * attn_detail::kAttnBr;
    auto ws = attn_detail::bind_attn_workspace(workspace, S, H, D, true);

    attn_detail::launch_attn_preprocess(qkv, ws, S, H, D, true, stream, q_prep_start);
    attn_detail::launch_attn_spark_proxy(ws, S, S, H, scale, stream, q_prep_start);
    attn_detail::launch_attn_spark_select(
        ws, S, S, H, topk_ratio, sink_kv0, sink_kv1, include_tail, stream, q_prep_start, 0);
    attn_detail::launch_attn_spark_wmma_main(ws, out_bf16, S, S, H, scale, include_tail, stream, q_start);
}

void launch_attn_spark_wmma_qchunk(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const void* kv_workspace,
    void* q_workspace,
    __hip_bfloat16* out_chunk_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    float scale, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, int32_t qb_diag_offset,
    hipStream_t stream) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0 || D != attn_detail::kAttnD) return;
    if (!q_bf16 || !kv_workspace || !q_workspace || !out_chunk_bf16) return;
    if (q_row_stride_elems < static_cast<int64_t>(H) * D || (q_row_stride_elems & 3) != 0) return;
    if (((reinterpret_cast<uintptr_t>(kv_workspace) |
          reinterpret_cast<uintptr_t>(q_workspace) |
          reinterpret_cast<uintptr_t>(out_chunk_bf16)) & 15ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(q_bf16) & 7ULL) != 0ULL) {
        return;
    }
    const int32_t nk = (S_kv + attn_detail::kAttnBc - 1) / attn_detail::kAttnBc;
    if (nk > attn_detail::kMaxSparkBlocks) {
        launch_attn_dense_wmma_qchunk(
            q_bf16, q_row_stride_elems, kv_workspace, q_workspace, out_chunk_bf16,
            S_q, S_kv, H, D, scale, stream);
        return;
    }
    auto kv_ws = attn_detail::bind_attn_kv_workspace(
        const_cast<void*>(kv_workspace), S_kv, H, D, true);
    auto ws = attn_detail::bind_attn_q_chunk_workspace(
        q_workspace, kv_ws, S_q, S_kv, H, D, true);

    attn_detail::launch_attn_preprocess_q_only(
        q_bf16, q_row_stride_elems, ws, S_q, H, true, stream);
    attn_detail::launch_attn_spark_proxy(ws, S_q, S_kv, H, scale, stream, 0);
    attn_detail::launch_attn_spark_select(
        ws, S_q, S_kv, H, topk_ratio, sink_kv0, sink_kv1, include_tail, stream, 0, qb_diag_offset);
    attn_detail::launch_attn_spark_wmma_main(
        ws, out_chunk_bf16, S_q, S_kv, H, scale, include_tail, stream, 0);
}

} // namespace r9700::kernels
