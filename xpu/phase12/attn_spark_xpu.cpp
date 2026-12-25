// xuan → Intel XPU phase-12: Spark/Sol block-sparse attention (xuan semantics).
//
// ORIGINAL implementation for xuan-xpu-port (Apache-2.0).  The *contract* is
// the math of xuan's src/kernels/attn_spark_wmma.hip (Apache-2.0, read-only
// semantics reference; no HIP code copied, no gfx1201 intrinsics):
//
//   block size B = 64 (kAttnBc), head dim D = 128, no causal mask.
//   NQ = ceil(S_q/64), NK = ceil(S_kv/64).
//   Stage 1 (block stats / proxy):
//     q_blk_mean[h,qb,:] = mean of the real q rows of block qb (partial last
//                          block = mean of its real rows only)
//     k_blk_mean[h,kb,:] = mean of the real k rows of block kb
//     k_mean[h,:]        = mean of all k rows (xuan preprocess k_mean)
//     v_blk_sum[h,kb,:]  = sum of the real v rows of block kb
//     s_blk[h,qb,kb]     = (q_blk_mean[h,qb] . (k_blk_mean[h,kb] - k_mean[h]))
//                          * (scale * log2(e))   stored as ordered fp16
//                          (clamped +-65504 -> order preserving uint16 value).
//   Stage 2 (select + pooled tail), per (h,qb):
//     n_sink = sink1 - sink0 (clamped to [0,NK]); n_non_sink = NK - n_sink
//     topk = rint(clamp(topk_ratio,0,1) * n_non_sink); if NK > 1:
//              topk = max(1, min(topk, NK-1))   else topk = 0
//     k_select = min(topk, n_non_sink)
//     exact(qb,kb) = (|kb - (qb+qb_diag_offset)| <= 1) || sink || (k_select>0 &&
//                    ordered_u16(s_blk) >= thr)  where thr is the k_select-th
//                    largest ordered score among non-sink blocks; when
//                    k_select >= n_non_sink every block is exact.
//     tail blocks = the rest.  m_tail = max ordered score of tail blocks;
//     l_tail = sum over tail blocks len(kb)*exp2(u - m_tail);
//     o_tail[d] = sum over tail blocks exp2(u - m_tail) * v_blk_sum[kb,d].
//     include_tail=false drops the tail (m_tail=-1e30,l_tail=0,o_tail=0).
//   Stage 3 (main): f32 softmax over the exact blocks' KV tokens merged with
//     the pooled tail:  m_final = max(m_exact, m_tail);
//     l_final = l_exact*exp2(m_exact-m_final) + l_tail*exp2(m_tail-m_final);
//     o = (o_exact*exp2(m_exact-m_final) + o_tail*exp2(m_tail-m_final)) / l_final.
//
// Implementation:
//   Stage 1a/1b/2 are ordinary SYCL kernels (scalar, 128-thread work-groups).
//   Stage 3 exact part is an original XMX joint_matrix (16x16x16) block-sparse
//   attention kernel in the style of our phase-4 attn_dense_fast.cpp
//   (Apache-2.0, xuan-xpu-port): one work-group per (h, 32-query group),
//   online softmax in f32 (exp2, scale*log2e folded), P@V with f32
//   accumulators, bf16 P (like the phase-4 kernel), and the selected block
//   loop driven by the stage-2 threshold (no per-(h,qb) index list is
//   materialised — the threshold + k_select encode the selection).
//   The tail merge happens in the same kernel's epilogue (f32, exp2).
//
// Notes / limits (see XPU_PORT_PHASE12.md):
//   * xuan fixed 64-token block Sol variant only; official Spark-H3
//     Reblock+Reweight is NOT implemented.
//   * nk > 65535 (S_kv > 4.19M) is rejected by the caller (dense fallback).
//   * The kernel is a *quality/functional* prototype: it is not tuned to the
//     dense p7/p10 f16 sidecar's throughput class (the dense p10 path uses the
//     omni lgrf_sdp fp16 sidecar, which has no per-query-block block list);
//     see XPU_PORT_PHASE12.md for measured numbers and limitations.
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace xuan_xpu_p12 {

using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;
namespace sm = sycl::ext::oneapi::experimental::matrix;

constexpr int32_t kD = 128;
constexpr int32_t kB = 64;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kInfNeg = -1e30f;
constexpr uint32_t kMaxWI = 98304;    // B70 xe-kernel launch limit (work-items)
constexpr int32_t kMaxBlocks = 65535; // xuan kMaxSparkBlocks (NK <= 65535)

// order-preserving fp16 <-> uint16: positive values map to [0x8000,0xFFFF]
// (bits ^ 0x8000), negative values to [0x0000,0x7FFF] (bits ^ 0xFFFF), so
// unsigned compare == float compare (xuan's float_to_ordered_u16 scheme).
static inline uint16_t f32_to_ordered_u16(float v) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    f16 h = (f16)v;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return (u & 0x8000u) ? (uint16_t)(u ^ 0xFFFFu) : (uint16_t)(u ^ 0x8000u);
}
static inline float ordered_u16_to_f32(uint16_t ou) {
    uint16_t raw = (ou & 0x8000u) ? (uint16_t)(ou ^ 0x8000u) : (uint16_t)(ou ^ 0xFFFFu);
    f16 h;
    std::memcpy(&h, &raw, 2);
    return (float)h;
}
// exact/tail decision shared by stage 2 and stage 3.
// sel encoding (u32): bits 0..15 = thr_u16; 0x10000 = all_exact
// (k_select >= n_non_sink); 0x20000 = has_thr (k_select in (0,n_non_sink)).
static inline bool is_exact_kb(int32_t kb, const float* srow, int32_t qb_diag,
                               int32_t sink0, int32_t sink1, uint32_t selv) {
    if (selv & 0x10000u) return true;
    if ((kb >= qb_diag - 1) && (kb <= qb_diag + 1)) return true;
    if (kb >= sink0 && kb < sink1) return true;
    if (!(selv & 0x20000u)) return false;
    const uint16_t u = f32_to_ordered_u16(srow[kb]);
    return u >= (uint16_t)(selv & 0xFFFFu);
}

// ---------------------------------------------------------------------------
// Stage 1a: block statistics.  x [S, H*D] f16 (head block at h*D per row).
// out_mean [H, NB, D] f32 (mean over the real rows of the block) or out_sum
// [H, NB, D] f32 (sum).  One work-group (64 threads) per (h, block).
// ---------------------------------------------------------------------------
static void block_stats_f16(const f16* __restrict__ x, float* __restrict__ out_mean,
                            float* __restrict__ out_sum, int32_t S, int32_t H, int32_t D,
                            bool is_sum, sycl::queue& qu) {
    const int32_t NB = (S + kB - 1) / kB;
    const int32_t inner = H * D;
    const int32_t total = H * NB;
    if (total <= 0) return;
    const int32_t WG = 64;
    const int32_t per_wave = (int32_t)(kMaxWI / WG);
    for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
        const int32_t gn = std::min(per_wave, total - g0);
        qu.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 32001>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int32_t g = g0 + (int32_t)it.get_group(0);
                    const int32_t h = g / NB;
                    const int32_t kb = g % NB;
                    const int32_t tid = (int32_t)it.get_local_id(0);
                    const int32_t r0 = kb * kB;
                    const int32_t r1 = sycl::min(S, r0 + kB);
                    const int32_t nrows = r1 - r0;
                    for (int32_t dd = tid; dd < D; dd += WG) {
                        float acc = 0.0f;
                        for (int32_t r = r0; r < r1; ++r)
                            acc += (float)x[(int64_t)r * inner + h * D + dd];
                        const int32_t o = (h * NB + kb) * D + dd;
                        if (is_sum) out_sum[o] = acc;
                        else out_mean[o] = (nrows > 0) ? (acc / (float)nrows) : 0.0f;
                    }
                });
        });
    }
}

// k_mean[h,:] = mean over all rows of k for head h.
static void k_head_mean_f16(const f16* __restrict__ k, float* __restrict__ out, int32_t S,
                            int32_t H, int32_t D, sycl::queue& qu) {
    const int32_t inner = H * D;
    const int32_t WG = 128;
    const int32_t total = H * D;
    const int32_t per_wave = (int32_t)(kMaxWI / WG);
    for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
        const int32_t gn = std::min(per_wave, total - g0);
        qu.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
            hd.parallel_for<std::integral_constant<int, 32002>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int32_t g = g0 + (int32_t)it.get_group(0);
                    const int32_t h = g / D, dd = g % D;
                    const int32_t tid = (int32_t)it.get_local_id(0);
                    float acc = 0.0f;
                    for (int32_t r = tid; r < S; r += WG)
                        acc += (float)k[(int64_t)r * inner + h * D + dd];
                    red[tid] = acc;
                    sycl::group_barrier(it.get_group());
                    for (int32_t s = WG / 2; s > 0; s >>= 1) {
                        if (tid < s) red[tid] += red[tid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) out[g] = red[0] / (float)S;
                });
        });
    }
}

// kmc[h,kb,d] = km[h,kb,d] - kmean[h,d]
static void centre_kmeans(const float* __restrict__ km, const float* __restrict__ kmean,
                          float* __restrict__ kmc, int32_t H, int32_t NK, sycl::queue& qu) {
    const int64_t n = (int64_t)H * NK * kD;
    const int64_t per_wave = (int64_t)kMaxWI;
    for (int64_t o = 0; o < n; o += per_wave) {
        const int64_t cnt = std::min(per_wave, n - o);
        qu.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 32005>>(sycl::range<1>((size_t)cnt), [=](sycl::id<1> id) {
                const int64_t i = o + (int64_t)id[0];
                const int64_t h = i / ((int64_t)NK * kD);
                const int32_t d = (int32_t)(i % kD);
                kmc[i] = km[i] - kmean[h * kD + d];
            });
        });
    }
}

// ---------------------------------------------------------------------------
// Stage 1b: proxy scores.  qm [H, NQ, D] f32, kmc [H, NK, D] f32 ->
// s_blk [H, NQ, NK] f32 = ordered-fp16 *value* of (qm·kmc)*scale_log2e.
// One work-group per (h,qb), WG = 128 threads; the dot is reduced in SLM.
// ---------------------------------------------------------------------------
static void proxy_scores(const float* __restrict__ qm, const float* __restrict__ kmc,
                         float* __restrict__ s_blk, int32_t NQ, int32_t NK, int32_t H,
                         float scale_log2e, sycl::queue& qu) {
    const int32_t total = H * NQ;
    if (total <= 0) return;
    const int32_t WG = 128;
    const int32_t per_wave = (int32_t)(kMaxWI / WG);
    for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
        const int32_t gn = std::min(per_wave, total - g0);
        qu.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
            hd.parallel_for<std::integral_constant<int, 32003>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int32_t g = g0 + (int32_t)it.get_group(0);
                    const int32_t h = g / NQ, qb = g % NQ;
                    const int32_t tid = (int32_t)it.get_local_id(0);
                    const float qv = qm[(int64_t)g * kD + tid];
                    for (int32_t kb = 0; kb < NK; ++kb) {
                        red[tid] = qv * kmc[((int64_t)h * NK + kb) * kD + tid];
                        sycl::group_barrier(it.get_group());
                        for (int32_t s = WG / 2; s > 0; s >>= 1) {
                            if (tid < s) red[tid] += red[tid + s];
                            sycl::group_barrier(it.get_group());
                        }
                        if (tid == 0) {
                            const uint16_t ou = f32_to_ordered_u16(red[0] * scale_log2e);
                            s_blk[((int64_t)h * NQ + qb) * NK + kb] = ordered_u16_to_f32(ou);
                        }
                        sycl::group_barrier(it.get_group());
                    }
                });
        });
    }
}

// ---------------------------------------------------------------------------
// Stage 2: selection + pooled tail.
// Outputs per (h,qb): exact_cnt[g] i32, tail_ml[g*2] = m_tail, tail_ml[g*2+1]
// = l_tail, tail_o[g*D + d], sel[g] u32 = (thr_u16 | (all_exact ? 0x10000 : 0)).
// ---------------------------------------------------------------------------
static void select_and_tail(const float* __restrict__ s_blk, const float* __restrict__ vsum,
                            int32_t* __restrict__ exact_cnt, float* __restrict__ tail_ml,
                            float* __restrict__ tail_o, uint32_t* __restrict__ sel,
                            int32_t H, int32_t NQ, int32_t NK, int32_t S_kv,
                            float topk_ratio, int32_t sink0_in, int32_t sink1_in,
                            bool include_tail, int32_t qb_diag_offset, sycl::queue& qu,
                            bool cap_topk = true) {
    const int32_t sink0 = std::max(0, sink0_in);
    const int32_t sink1 = std::min(NK, sink1_in);
    const int32_t n_sink = std::max(0, sink1 - sink0);
    const float clamped = !(topk_ratio >= 0.0f) ? 0.0f : (topk_ratio > 1.0f ? 1.0f : topk_ratio);
    int32_t topk = (int32_t)std::lrintf(clamped * (float)(NK - n_sink));
    // xuan: topk = max(1, min(topk, NK-1)) whenever NK>1 (a full selection
    // therefore leaves 1 tail block); cap_topk=false (our test option) keeps
    // topk=NK so topk_ratio=1.0 is the all-exact dense-equivalent case.
    if (NK > 1) topk = cap_topk ? std::max(1, std::min(topk, NK - 1)) : std::max(0, std::min(topk, NK));
    else topk = 0;
    const int32_t n_non_sink = std::max(0, NK - n_sink);
    const int32_t k_select = std::min(topk, n_non_sink);

    const int32_t total = H * NQ;
    if (total <= 0) return;
    const int32_t WG = 128;
    const int32_t per_wave = (int32_t)(kMaxWI / WG);
    for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
        const int32_t gn = std::min(per_wave, total - g0);
        qu.submit([&](sycl::handler& hd) {
            sycl::local_accessor<int32_t, 1> hist(sycl::range<1>(256), hd);
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
            sycl::local_accessor<int32_t, 1> ired(sycl::range<1>(WG), hd);
            sycl::local_accessor<int32_t, 1> shared(sycl::range<1>(4), hd);
            hd.parallel_for<std::integral_constant<int, 32004>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int32_t g = g0 + (int32_t)it.get_group(0);
                    const int32_t h = g / NQ, qb = g % NQ;
                    const int32_t tid = (int32_t)it.get_local_id(0);
                    const float* srow = s_blk + ((int64_t)h * NQ + qb) * NK;
                    const int32_t qb_diag = qb + qb_diag_offset;

                    uint16_t thr_u16 = 0xFFFFu;
                    if (k_select > 0 && k_select < n_non_sink) {
                        for (int32_t b = tid; b < 256; b += WG) hist[b] = 0;
                        sycl::group_barrier(it.get_group());
                        for (int32_t kb = tid; kb < NK; kb += WG) {
                            if (kb >= sink0 && kb < sink1) continue;
                            uint16_t u = f32_to_ordered_u16(srow[kb]);
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::local_space>
                                a(hist[u >> 8]);
                            a.fetch_add(1);
                        }
                        sycl::group_barrier(it.get_group());
                        if (tid == 0) {
                            int32_t acc = 0, target_hi = 0, rem_k = 0;
                            for (int32_t b = 255; b >= 0; --b) {
                                if (acc + hist[b] >= k_select) {
                                    target_hi = b; rem_k = k_select - acc; break;
                                }
                                acc += hist[b];
                            }
                            shared[0] = target_hi;
                            shared[1] = rem_k;
                        }
                        sycl::group_barrier(it.get_group());
                        const int32_t target_hi = shared[0], rem_k = shared[1];
                        for (int32_t b = tid; b < 256; b += WG) hist[b] = 0;
                        sycl::group_barrier(it.get_group());
                        for (int32_t kb = tid; kb < NK; kb += WG) {
                            if (kb >= sink0 && kb < sink1) continue;
                            uint16_t u = f32_to_ordered_u16(srow[kb]);
                            if ((int32_t)(u >> 8) == target_hi) {
                                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::local_space>
                                    a(hist[u & 0xFFu]);
                                a.fetch_add(1);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (tid == 0) {
                            int32_t acc2 = 0, target_lo = 0;
                            for (int32_t b = 255; b >= 0; --b) {
                                if (acc2 + hist[b] >= rem_k) { target_lo = b; break; }
                                acc2 += hist[b];
                            }
                            shared[2] = target_lo;
                        }
                        sycl::group_barrier(it.get_group());
                        thr_u16 = (uint16_t)((target_hi << 8) | shared[2]);
                    }

                    const uint32_t selv = (uint32_t)thr_u16 |
                                          ((k_select >= n_non_sink) ? 0x10000u : 0u) |
                                          (((k_select > 0 && k_select < n_non_sink) ? 1u : 0u) << 17);
                    // pass B: exact count and m_tail
                    int32_t cnt_local = 0;
                    float m_local = kInfNeg;
                    for (int32_t kb = tid; kb < NK; kb += WG) {
                        const bool ex = is_exact_kb(kb, srow, qb_diag, sink0, sink1, selv);
                        if (ex) cnt_local += 1;
                        else m_local = sycl::fmax(m_local, ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])));
                    }
                    red[tid] = m_local;
                    ired[tid] = cnt_local;
                    sycl::group_barrier(it.get_group());
                    for (int32_t s = WG / 2; s > 0; s >>= 1) {
                        if (tid < s) { red[tid] = sycl::fmax(red[tid], red[tid + s]); ired[tid] += ired[tid + s]; }
                        sycl::group_barrier(it.get_group());
                    }
                    const float m_tail = red[0];
                    const int32_t exact_total = ired[0];
                    if (tid == 0) {
                        exact_cnt[g] = exact_total;
                        sel[g] = selv;
                    }

                    const int32_t tail_cnt = NK - exact_total;
                    const bool has_tail = include_tail && (tail_cnt > 0);
                    if (!has_tail) {
                        if (tid == 0) {
                            tail_ml[(int64_t)g * 2 + 0] = kInfNeg;
                            tail_ml[(int64_t)g * 2 + 1] = 0.0f;
                        }
                        for (int32_t d = tid; d < kD; d += WG) tail_o[(int64_t)g * kD + d] = 0.0f;
                        return;
                    }
                    // pass C: l_tail = sum len(kb)*exp2(u - m_tail)
                    float l_local = 0.0f;
                    for (int32_t kb = tid; kb < NK; kb += WG) {
                        const bool ex = is_exact_kb(kb, srow, qb_diag, sink0, sink1, selv);
                        if (!ex) {
                            const int32_t len = sycl::min(kB, S_kv - kb * kB);
                            const float w = sycl::exp2(ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])) - m_tail);
                            l_local += (float)len * w;
                        }
                    }
                    red[tid] = l_local;
                    sycl::group_barrier(it.get_group());
                    for (int32_t s = WG / 2; s > 0; s >>= 1) {
                        if (tid < s) red[tid] += red[tid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        tail_ml[(int64_t)g * 2 + 0] = m_tail;
                        tail_ml[(int64_t)g * 2 + 1] = red[0];
                    }
                    // pass D: o_tail[d] = sum_{tail} w * vsum[kb,d]
                    if (tid < kD) {
                        float acc = 0.0f;
                        for (int32_t kb = 0; kb < NK; ++kb) {
                            const bool ex = is_exact_kb(kb, srow, qb_diag, sink0, sink1, selv);
                            if (!ex) {
                                const float w = sycl::exp2(ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])) - m_tail);
                                acc += w * vsum[((int64_t)h * NK + kb) * kD + tid];
                            }
                        }
                        tail_o[(int64_t)g * kD + tid] = acc;
                    }
                });
        });
    }
}

// ---------------------------------------------------------------------------
// Stage 3: block-sparse exact attention (XMX 16x16x16 joint_matrix), original
// kernel for xuan-xpu-port (cf. xpu/src/attn_dense_fast.cpp, Apache-2.0).
//
// One work-group = 1 sub-group (32 threads) owning 16 query rows of one head
// (BQ=16, same tile as phase-4 v1 which was correct).  Per (h, 16-query
// group): loop over kb = 0..NK-1 with exact(kb) per the stage-2 selection
// (diag | sink | thr | all_exact), compute the exact-block scores for the 16
// query rows x 64 KV tokens with 8 joint_matrix_mad (16x16x16, 8 d-chunks),
// softmax in f32 (exp2, per-row m/l updated online), P rounded to bf16 and
// P@V with 8 [16,16] f32 accumulators stored to the running f32 output.
// Tail merge in the epilogue: out = (o*exp2(m-mf) + ot*exp2(mt-mf)) / lf.
//
// Output is f32 [S,H,D] (caller applies outscale 1/vscale -> bf16).
// Note: the phase-4 v1 layout (K^T staged transposed per 16-chunk, V
// row-major) is reused *as a contract*; the code is written fresh here.
// ---------------------------------------------------------------------------
constexpr int kM = 16;      // query rows per work-group (1 sub-group)
constexpr int kSG3 = 32;    // sub-group size
constexpr int kThreads3 = kSG3;
constexpr int kMaxGroupsPerWave3 = (int)(kMaxWI / kThreads3);  // 3072

struct SparkMainSlm {
    alignas(64) float sc[16 * kD];      // scores stage / Q staging (16*128 bf16 = 4 KB = 16*128 f32/2)
    alignas(64) float o[16 * kD];       // running output [16][128] f32  = 8 KB
    alignas(64) float fresh[16 * kD];   // P@V accumulator store [16][128] f32 = 8 KB
    alignas(64) bf16 p[16 * kB];        // probabilities [16][64] bf16 = 2 KB
    alignas(64) bf16 kt[kD * kB];       // K staged transposed? see below: kt[dc*4+tc][16][16]
    alignas(64) bf16 v[kB * kD];        // V tile [64][128] row-major = 16 KB
    float m[16];
    float l[16];
    float hmax[16 * 2];
    float hsum[16 * 2];
};

template <typename T>
inline auto make_local_ptr3(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::yes>(p);
}

// q rows are the local [q_rows] rows starting at global row q_row_start;
// out is local [q_rows, inner].  The selection (s_blk/sel/tail_ml/tail_o) is
// for the full sequence (Q blocks = global q-row/64).  qb_diag_offset =
// q_row_start/64 (the global q-block of local row 0).
static void spark_main_exact(const f16* __restrict__ q, const f16* __restrict__ k,
                             const f16* __restrict__ v, const float* __restrict__ s_blk,
                             const float* __restrict__ tail_ml, const float* __restrict__ tail_o,
                             const uint32_t* __restrict__ sel,
                             float* __restrict__ out, int32_t q_row_start, int32_t q_rows,
                             int32_t S_kv, int32_t H,
                             float scale, bool include_tail, int32_t sink0_in, int32_t sink1_in,
                             int32_t qb_diag_offset, float out_scale, sycl::queue& qu) {
    const int32_t S_q = q_rows;   // local rows
    const int32_t NQ_full = ((q_row_start + q_rows) + kB - 1) / kB; // upper bound for sel indexing
    const int32_t NQ = NQ_full;
    const int32_t NK = (S_kv + kB - 1) / kB;
    const int32_t inner = H * kD;
    const int32_t sink0 = std::max(0, sink0_in);
    const int32_t sink1 = std::min(NK, sink1_in);
    const int32_t n_qg = (S_q + kM - 1) / kM;      // 16-row query groups (local)
    const int64_t total = (int64_t)H * n_qg;
    if (total <= 0) return;
    const float scale_log2 = scale * kLog2E;

    for (int64_t g0 = 0; g0 < total; g0 += kMaxGroupsPerWave3) {
        const int64_t gn = std::min((int64_t)kMaxGroupsPerWave3, total - g0);
        qu.submit([&](sycl::handler& h) {
            sycl::local_accessor<SparkMainSlm, 1> slm(sycl::range<1>(1), h);
            h.parallel_for<std::integral_constant<int, 32006>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)gn * kThreads3), sycl::range<1>(kThreads3)),
                [=](sycl::nd_item<1> it) {
                    auto& sl = slm[0];
                    auto qsub = it.get_sub_group();
                    const int32_t lane = (int32_t)it.get_local_id(0);   // 0..31
                    const int64_t gid = g0 + (int64_t)it.get_group(0);
                    const int32_t h = (int32_t)(gid / n_qg);
                    const int32_t qg = (int32_t)(gid % n_qg);
                    const int32_t q0 = qg * kM;                    // local row
                    const int32_t qg_global = (q_row_start + q0) / kM;   // global 16-row group
                    const int32_t qb = (q_row_start + q0) / kB;    // global q-block of this 16-row group
                    const int32_t qb_diag = qb;
                    const uint32_t selv = sel[(int64_t)h * NQ + qb];
                    const float* srow = s_blk + ((int64_t)h * NQ + qb) * NK;

                    // ---- stage Q [16][128] bf16 into sl.sc (4 KB) ----
                    bf16* q_stage = reinterpret_cast<bf16*>(&sl.sc[0]);
                    for (int32_t i = lane; i < 16 * kD; i += kSG3) {
                        const int32_t r = i / kD, d = i % kD;
                        const int32_t qi = q0 + r;           // local row of this chunk
                        bf16 val = bf16(0.0f);
                        if (qi < S_q) val = (bf16)((float)q[(int64_t)qi * inner + h * kD + d]);
                        q_stage[i] = val;
                    }
                    if (lane < 16) { sl.m[lane] = kInfNeg; sl.l[lane] = 0.0f; }
                    for (int32_t i = lane; i < 16 * kD; i += kSG3) sl.o[i] = 0.0f;
                    sycl::group_barrier(it.get_group());

                    sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 16, 16, sm::layout::row_major>
                        qA[8];
                    for (int c = 0; c < 8; ++c)
                        sm::joint_matrix_load(qsub, qA[c], make_local_ptr3(q_stage + c * 16), (size_t)kD);

                    // ---- loop over KV blocks, only exact ones ----
                    for (int32_t kb = 0; kb < NK; ++kb) {
                        if (!is_exact_kb(kb, srow, qb_diag, sink0, sink1, selv)) continue;
                        const int32_t t0 = kb * kB;
                        const int32_t tn = (t0 + kB <= S_kv) ? kB : (S_kv - t0);
                        if (tn <= 0) continue;
                        // stage K^T and V into SLM.
                        //   kt[(dc*4+tc)*16*16 + d16*16 + t16] = K[t0+tc*16+t16, dc*16+d16]
                        //   v[t][d] row-major [64][128] (f16 -> bf16)
                        // Vectorised: 8 bf16 (16 B) per load; lane l handles
                        // vector v = l, l+32, ... of the 64*128/8 = 1024 vectors.
                        // k is f16 [S,inner]: read 8 f16 as 16 B, convert.
                        {
                            using vec8u16 = sycl::vec<uint16_t, 8>;
                            const vec8u16* kvec = reinterpret_cast<const vec8u16*>(k + (int64_t)t0 * inner + (int64_t)h * kD);
                            const vec8u16* vvec = reinterpret_cast<const vec8u16*>(v + (int64_t)t0 * inner + (int64_t)h * kD);
                            const int64_t rowstep = inner / 8;   // vectors per KV row
                            for (int32_t vi = lane; vi < (kB * kD) / 8; vi += kSG3) {
                                const int32_t tt = vi / (kD / 8);       // 0..63
                                const int32_t dv = vi % (kD / 8);       // 0..15 (x8 dims)
                                bf16 kv[8], vvk[8];
                                if (tt < tn) {
                                    const vec8u16 kvr = kvec[(int64_t)tt * rowstep + dv];
                                    const vec8u16 vvr = vvec[(int64_t)tt * rowstep + dv];
                                    const f16* kh = reinterpret_cast<const f16*>(&kvr);
                                    const f16* vh = reinterpret_cast<const f16*>(&vvr);
#pragma unroll
                                    for (int j = 0; j < 8; ++j) { kv[j] = (bf16)(float)kh[j]; vvk[j] = (bf16)(float)vh[j]; }
                                } else {
#pragma unroll
                                    for (int j = 0; j < 8; ++j) { kv[j] = bf16(0.0f); vvk[j] = bf16(0.0f); }
                                }
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int32_t dd = dv * 8 + j;
                                    const int32_t dc = dd / 16, d16 = dd % 16;
                                    const int32_t tc = tt / 16, t16 = tt % 16;
                                    sl.kt[(size_t)(dc * 4 + tc) * 16 * 16 + d16 * 16 + t16] = kv[j];
                                    sl.v[tt * kD + dd] = vvk[j];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());

                        // QK^T: 4 accumulators [16,16] (one per t-chunk of 16)
                        sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 16, 16,
                                         sm::layout::dynamic> sacc[4];
                        for (int tc = 0; tc < 4; ++tc) sm::joint_matrix_fill(qsub, sacc[tc], 0.0f);
                        for (int dc = 0; dc < 8; ++dc) {
                            for (int tc = 0; tc < 4; ++tc) {
                                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 16, 16,
                                                 sm::layout::row_major> kB3;
                                bf16* kbase = &sl.kt[(size_t)(dc * 4 + tc) * 16 * 16];
                                sm::joint_matrix_load(qsub, kB3, make_local_ptr3(kbase), (size_t)16);
                                sm::joint_matrix_mad(qsub, sacc[tc], qA[dc], kB3, sacc[tc]);
                            }
                        }
                        for (int tc = 0; tc < 4; ++tc) {
                            float* sbase = &sl.sc[0] + tc * 16;
                            sm::joint_matrix_store(qsub, sacc[tc], make_local_ptr3(sbase), (size_t)kB,
                                                   sm::layout::row_major);
                        }
                        sycl::group_barrier(it.get_group());

                        // softmax: lane (r = lane & 15, half = lane >> 4) handles query row r, cols half*32..+31
                        {
                            const int32_t r = lane & 15;
                            const int32_t half = lane >> 4;
                            float* scrow = &sl.sc[r * kB];
                            float vmax = kInfNeg;
                            for (int32_t t = half * 32; t < half * 32 + 32; ++t) {
                                const float s = (t < tn) ? scrow[t] * scale_log2 : kInfNeg;
                                scrow[t] = s;
                                vmax = s > vmax ? s : vmax;
                            }
                            sl.hmax[r * 2 + half] = vmax;
                            sycl::group_barrier(it.get_group());
                            const float vmax_all = sl.hmax[r * 2 + 0] > sl.hmax[r * 2 + 1]
                                                       ? sl.hmax[r * 2 + 0] : sl.hmax[r * 2 + 1];
                            const float m_old = sl.m[r];
                            const float m_new = vmax_all > m_old ? vmax_all : m_old;
                            const float alpha = sycl::exp2(m_old - m_new);
                            float psum = 0.0f;
                            for (int32_t t = half * 32; t < half * 32 + 32; ++t) {
                                const float e = (t < tn) ? sycl::exp2(scrow[t] - m_new) : 0.0f;
                                psum += e;
                                sl.p[r * kB + t] = (bf16)e;
                            }
                            sl.hsum[r * 2 + half] = psum;
                            sycl::group_barrier(it.get_group());
                            const float psum_all = sl.hsum[r * 2 + 0] + sl.hsum[r * 2 + 1];
                            if (half == 0) {
                                sl.l[r] = sl.l[r] * alpha + psum_all;
                                sl.m[r] = m_new;
                            }
                            for (int32_t d = half * 64; d < half * 64 + 64; ++d)
                                sl.o[r * kD + d] *= alpha;
                        }
                        sycl::group_barrier(it.get_group());

                        // P@V: P [16,64] = 4 A tiles [16,16]; V [64,128] = B tiles [16,16] row-major stride 128
                        sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 16, 16,
                                         sm::layout::dynamic> oacc[8];
                        for (int nc = 0; nc < 8; ++nc) sm::joint_matrix_fill(qsub, oacc[nc], 0.0f);
                        for (int kc = 0; kc < 4; ++kc) {
                            sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 16, 16,
                                             sm::layout::row_major> pA;
                            sm::joint_matrix_load(qsub, pA, make_local_ptr3(&sl.p[0] + kc * 16),
                                                  (size_t)kB);
                            for (int nc = 0; nc < 8; ++nc) {
                                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 16, 16,
                                                 sm::layout::row_major> vB;
                                bf16* vbase = &sl.v[(size_t)(kc * 16) * kD + nc * 16];
                                sm::joint_matrix_load(qsub, vB, make_local_ptr3(vbase), (size_t)kD);
                                sm::joint_matrix_mad(qsub, oacc[nc], pA, vB, oacc[nc]);
                            }
                        }
                        for (int nc = 0; nc < 8; ++nc) {
                            float* fbase = &sl.fresh[0] + nc * 16;
                            sm::joint_matrix_store(qsub, oacc[nc], make_local_ptr3(fbase), (size_t)kD,
                                                   sm::layout::row_major);
                        }
                        sycl::group_barrier(it.get_group());
                        for (int32_t i = lane; i < 16 * kD; i += kSG3) sl.o[i] += sl.fresh[i];
                        sycl::group_barrier(it.get_group());
                    }

                    // ---- epilogue: tail merge + write f32 output ----
                    const float* tml = tail_ml + ((int64_t)h * NQ + qb) * 2;
                    const float* to = tail_o + ((int64_t)h * NQ + qb) * kD;
                    for (int32_t i = lane; i < 16 * kD; i += kSG3) {
                        const int32_t r = i / kD, d = i % kD;
                        const int32_t qi = q0 + r;
                        if (qi < S_q) {
                            const float le = sl.l[r];
                            const float me = sl.m[r];
                            float val = 0.0f;
                            if (include_tail && tml[1] > 0.0f) {
                                const float mt = tml[0];
                                const float mf = sycl::fmax(me, mt);
                                const float ae = sycl::exp2(me - mf);
                                const float at = sycl::exp2(mt - mf);
                                const float lf = le * ae + tml[1] * at;
                                val = (sl.o[i] * ae + to[d] * at) / lf;
                            } else if (le > 0.0f) {
                                val = sl.o[i] / le;
                            }
                            out[(int64_t)qi * inner + h * kD + d] = val * out_scale;
                        }
                    }
                });
        });
    }
}

// ---------------------------------------------------------------------------
// Workspace + public API
// ---------------------------------------------------------------------------
struct SparkWs {
    int32_t S_q = 0, S_kv = 0, H = 0;
    int32_t NQ = 0, NK = 0;
    float *qm = nullptr, *km = nullptr, *kmc = nullptr, *kmean = nullptr, *vsum = nullptr;
    float *sblk = nullptr;
    int32_t* exact_cnt = nullptr;
    float *tail_ml = nullptr, *tail_o = nullptr;
    uint32_t* sel = nullptr;
    f16 *q16 = nullptr, *k16 = nullptr, *v16 = nullptr;   // f16 KV views for the main kernel
    float* out32 = nullptr;                               // f32 [S_q, H*D]
    int64_t bytes = 0;
    sycl::queue* qy = nullptr;
};

void spark_ws_free(SparkWs& w) {
    if (w.qy) {
        auto f = [&](void* p) { if (p) sycl::free(p, *w.qy); };
        f(w.qm); f(w.km); f(w.kmc); f(w.kmean); f(w.vsum); f(w.sblk);
        f(w.exact_cnt); f(w.tail_ml); f(w.tail_o); f(w.sel);
        f(w.q16); f(w.k16); f(w.v16); f(w.out32);
    }
    w = SparkWs{};
}
SparkWs* spark_ws_create() { return new SparkWs(); }
void spark_ws_destroy(SparkWs* w) { if (w) { spark_ws_free(*w); delete w; } }
long long spark_ws_bytes(const SparkWs* w) { return w ? (long long)w->bytes : 0; }
float* spark_ws_out32(SparkWs* w) { return w ? w->out32 : nullptr; }

bool spark_ws_alloc(SparkWs& w, sycl::queue& qu, int32_t S_q, int32_t S_kv, int32_t H,
                    int32_t out_rows = 0) {
    spark_ws_free(w);
    w.qy = &qu; w.S_q = S_q; w.S_kv = S_kv; w.H = H;
    if (out_rows <= 0 || out_rows > S_q) out_rows = S_q;
    w.NQ = (S_q + kB - 1) / kB; w.NK = (S_kv + kB - 1) / kB;
    const int64_t inner = (int64_t)H * kD;
    auto da = [&](size_t bytes) { w.bytes += (int64_t)bytes; return sycl::malloc_device(bytes, qu); };
    w.qm = (float*)da((size_t)H * w.NQ * kD * 4);
    w.km = (float*)da((size_t)H * w.NK * kD * 4);
    w.kmc = (float*)da((size_t)H * w.NK * kD * 4);
    w.kmean = (float*)da((size_t)H * kD * 4);
    w.vsum = (float*)da((size_t)H * w.NK * kD * 4);
    w.sblk = (float*)da((size_t)H * w.NQ * w.NK * 4);
    w.exact_cnt = (int32_t*)da((size_t)H * w.NQ * 4);
    w.tail_ml = (float*)da((size_t)H * w.NQ * 2 * 4);
    w.tail_o = (float*)da((size_t)H * w.NQ * kD * 4);
    w.sel = (uint32_t*)da((size_t)H * w.NQ * 4);
    // f16 views: q is the f16 Q [S_q, inner]; k/v are the persistent f16 KV
    // [Sp, inner] (Sp = ceil64(S_kv)); we only allocate q16 here when the
    // caller did not supply it.  For p10 integration the caller passes its
    // existing qf/kf/vf buffers via spark_run_views.
    w.q16 = nullptr; w.k16 = nullptr; w.v16 = nullptr;
    w.out32 = (float*)da((size_t)out_rows * inner * 4);
    const bool ok = w.qm && w.km && w.kmc && w.kmean && w.vsum && w.sblk && w.exact_cnt &&
                    w.tail_ml && w.tail_o && w.sel && w.out32;
    if (!ok) { spark_ws_free(w); return false; }
    return true;
}

// Convenience: allocate f16 views (own buffers) for standalone tests.
static bool spark_ws_alloc_views(SparkWs& w, sycl::queue& qu, int32_t S_q, int32_t S_kv, int32_t H) {
    if (!spark_ws_alloc(w, qu, S_q, S_kv, H, 0)) return false;
    const int64_t inner = (int64_t)H * kD;
    const int64_t Sp = (int64_t)((S_kv + kB - 1) / kB) * kB;
    w.q16 = sycl::malloc_device<f16>((size_t)S_q * inner, qu);
    w.k16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
    w.v16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
    if (!w.q16 || !w.k16 || !w.v16) { spark_ws_free(w); return false; }
    w.bytes += ((int64_t)S_q + 2 * Sp) * inner * 2;
    return true;
}

// f16 [S, inner] -> bf16/f32 packed qkv style helpers are done by the caller.

// Main entry: q/k/v are f16 [S, inner] (head at h*D per row); k/v rows
// [S_kv, Sp) must be zero; out32 [S_q, inner] f32 (already multiplied by
// out_scale = 1/vscale).  topk_ratio in [0,1].  sink0/sink1 in KV blocks.
// qb_diag_offset: 0 for a full call; for a q-chunk starting at local row 0
// covering global q-block qb0, pass qb0 (the diagonal rule uses the global
// q-block index).
int spark_run_views(SparkWs& w, const f16* q, const f16* k, const f16* v,
                           float topk_ratio, int32_t sink0, int32_t sink1,
                           bool include_tail, int32_t qb_diag_offset, float scale,
                           float out_scale, sycl::queue& qu, bool cap_topk = true) {
    if (w.S_kv <= 0 || w.H <= 0 || w.NK > kMaxBlocks) return 2;
    // stage 1: q block means, k block means, k mean, (centred), v block sums
    block_stats_f16(q, w.qm, nullptr, w.S_q, w.H, kD, false, qu);
    block_stats_f16(k, w.km, nullptr, w.S_kv, w.H, kD, false, qu);
    block_stats_f16(v, nullptr, w.vsum, w.S_kv, w.H, kD, true, qu);
    k_head_mean_f16(k, w.kmean, w.S_kv, w.H, kD, qu);
    centre_kmeans(w.km, w.kmean, w.kmc, w.H, w.NK, qu);
    proxy_scores(w.qm, w.kmc, w.sblk, w.NQ, w.NK, w.H, scale * kLog2E, qu);
    select_and_tail(w.sblk, w.vsum, w.exact_cnt, w.tail_ml, w.tail_o, w.sel,
                    w.H, w.NQ, w.NK, w.S_kv, topk_ratio, sink0, sink1, include_tail,
                    qb_diag_offset, qu, cap_topk);
    spark_main_exact(q, k, v, w.sblk, w.tail_ml, w.tail_o, w.sel, w.out32,
                     0, w.S_q, w.S_kv, w.H, scale, include_tail, sink0, sink1,
                     qb_diag_offset, out_scale, qu);
    return 0;
}

// Split entries for the chunked p10 path:
//   spark_kv_prepare: full-sequence stage-1/2 for the persistent f16 KV
//     (block means/sums, proxy for ALL q-blocks, select + tail) — call once
//     per layer after the KV pass (q block means need the full Q! q is only
//     available chunk by chunk in p10, so the full Q block means are computed
//     from the full f16 Q... p10 keeps qf only [R,inner] and rebuilds Q per
//     chunk.  => We use the q-chunk's Q for its own q-block means in
//     spark_q_chunk (stage 1/2 only for the blocks of that chunk), while the
//     K stats/proxy over NK and the tail can be computed per chunk block.
//     For the chunked path: per Q-chunk call spark_q_chunk(qf_chunk,
//     q_row_start, rows, kf, vf, ...) which computes q block means for the
//     chunk's q-blocks, proxy scores for those q-blocks (NK columns), select
//     + tail (per q-block) and main for the chunk.  K-side stats (km, kmc,
//     kmean, vsum) are computed once per layer by spark_kv_prepare.
void spark_kv_prepare(SparkWs& w, const f16* k, const f16* v, int32_t S_kv,
                             int32_t H, float scale, sycl::queue& qu) {
    w.S_kv = S_kv; w.NK = (S_kv + kB - 1) / kB; w.H = H;
    block_stats_f16(k, w.km, nullptr, S_kv, H, kD, false, qu);
    block_stats_f16(v, nullptr, w.vsum, S_kv, H, kD, true, qu);
    k_head_mean_f16(k, w.kmean, S_kv, H, kD, qu);
    centre_kmeans(w.km, w.kmean, w.kmc, H, w.NK, qu);
    (void)scale;
}

// Per Q-chunk: q is f16 [rows, inner] (local rows starting at global
// q_row_start); out32 [rows, inner] f32 (out_scale applied).  Allocates the
// per-chunk q-block stats inside the same workspace arrays: the workspace
// must be sized for the full S (spark_ws_alloc(S, S, H)) — this entry
// indexes qm/sblk/sel/tail_* by the global q-block (q_row_start/64 + local).
int spark_q_chunk(SparkWs& w, const f16* q, int32_t q_row_start, int32_t rows,
                         const f16* k, const f16* v, float topk_ratio, int32_t sink0,
                         int32_t sink1, bool include_tail, float scale, float out_scale,
                         sycl::queue& qu, bool cap_topk = true) {
    if (w.S_kv <= 0 || w.H <= 0 || w.NK > kMaxBlocks) return 2;
    const int32_t H = w.H, NK = w.NK, S_kv = w.S_kv;
    const int32_t qb0 = q_row_start / kB;                    // global q-block of local 0
    // the chunk is a whole number of 64-row blocks (p10 R is a multiple of 64)
    const int32_t nqb = (rows + kB - 1) / kB;
    const int32_t NQ_full = w.NQ;
    if (qb0 + nqb > NQ_full) return 3;
    // q block means for the chunk's blocks -> qm global [H, NQ, D]
    // (block_stats_f16 works on [S,H*D] local rows; write into qm at offset qb0)
    {
        // compute mean over the chunk rows into a temp region: reuse block
        // stats with out pointer offset by qb0 blocks: qm is [H, NQ_full, D],
        // so we need the per-(h, qb) mean written at (h*NQ_full + qb0+kb).
        // Do it directly with a small kernel:
        const int32_t total = H * nqb;
        const int32_t WG = 64;
        const int32_t per_wave = (int32_t)(kMaxWI / WG);
        for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
            const int32_t gn = std::min(per_wave, total - g0);
            qu.submit([&](sycl::handler& hd) {
                hd.parallel_for<std::integral_constant<int, 32010>>(
                    sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) {
                        const int32_t g = g0 + (int32_t)it.get_group(0);
                        const int32_t h = g / nqb, kb = g % nqb;
                        const int32_t tid = (int32_t)it.get_local_id(0);
                        const int32_t r0 = kb * kB;
                        const int32_t r1 = sycl::min(rows, r0 + kB);
                        const int32_t nrows = r1 - r0;
                        for (int32_t dd = tid; dd < kD; dd += WG) {
                            float acc = 0.0f;
                            for (int32_t r = r0; r < r1; ++r)
                                acc += (float)q[(int64_t)r * H * kD + h * kD + dd];
                            w.qm[((int64_t)h * NQ_full + qb0 + kb) * kD + dd] =
                                (nrows > 0) ? (acc / (float)nrows) : 0.0f;
                        }
                    });
            });
        }
    }
    // proxy scores for the chunk's q-blocks only: s_blk [H, NQ_full, NK];
    // compute for qb in [qb0, qb0+nqb).  Reuse proxy_scores on a slice: it
    // indexes qm by [h*NQ + qb]; we implement a slice-aware variant inline.
    {
        const int32_t total = H * nqb;
        const int32_t WG = 128;
        const int32_t per_wave = (int32_t)(kMaxWI / WG);
        const float scale_log2e = scale * kLog2E;
        for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
            const int32_t gn = std::min(per_wave, total - g0);
            qu.submit([&](sycl::handler& hd) {
                sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
                hd.parallel_for<std::integral_constant<int, 32011>>(
                    sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) {
                        const int32_t g = g0 + (int32_t)it.get_group(0);
                        const int32_t h = g / nqb, lqb = g % nqb;
                        const int32_t qb = qb0 + lqb;
                        const int32_t tid = (int32_t)it.get_local_id(0);
                        const float qv = w.qm[((int64_t)h * NQ_full + qb) * kD + tid];
                        for (int32_t kb = 0; kb < NK; ++kb) {
                            red[tid] = qv * w.kmc[((int64_t)h * NK + kb) * kD + tid];
                            sycl::group_barrier(it.get_group());
                            for (int32_t s = WG / 2; s > 0; s >>= 1) {
                                if (tid < s) red[tid] += red[tid + s];
                                sycl::group_barrier(it.get_group());
                            }
                            if (tid == 0) {
                                const uint16_t ou = f32_to_ordered_u16(red[0] * scale_log2e);
                                w.sblk[((int64_t)h * NQ_full + qb) * NK + kb] = ordered_u16_to_f32(ou);
                            }
                            sycl::group_barrier(it.get_group());
                        }
                    });
            });
        }
    }
    // select + tail for the chunk's q-blocks: implement slice-aware inline
    // (same math as select_and_tail but writes at global qb).
    {
        const int32_t sink0i = std::max(0, sink0);
        const int32_t sink1i = std::min(NK, sink1);
        const int32_t n_sink = std::max(0, sink1i - sink0i);
        const float clamped = !(topk_ratio >= 0.0f) ? 0.0f : (topk_ratio > 1.0f ? 1.0f : topk_ratio);
        int32_t topk = (int32_t)std::lrintf(clamped * (float)(NK - n_sink));
        if (NK > 1) topk = cap_topk ? std::max(1, std::min(topk, NK - 1)) : std::max(0, std::min(topk, NK));
        else topk = 0;
        const int32_t n_non_sink = std::max(0, NK - n_sink);
        const int32_t k_select = std::min(topk, n_non_sink);
        const int32_t total = H * nqb;
        const int32_t WG = 128;
        const int32_t per_wave = (int32_t)(kMaxWI / WG);
        for (int32_t g0 = 0; g0 < total; g0 += per_wave) {
            const int32_t gn = std::min(per_wave, total - g0);
            qu.submit([&](sycl::handler& hd) {
                sycl::local_accessor<int32_t, 1> hist(sycl::range<1>(256), hd);
                sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
                sycl::local_accessor<int32_t, 1> ired(sycl::range<1>(WG), hd);
                sycl::local_accessor<int32_t, 1> shared(sycl::range<1>(4), hd);
                hd.parallel_for<std::integral_constant<int, 32012>>(
                    sycl::nd_range<1>(sycl::range<1>((size_t)gn * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) {
                        const int32_t g = g0 + (int32_t)it.get_group(0);
                        const int32_t h = g / nqb, lqb = g % nqb;
                        const int32_t qb = qb0 + lqb;
                        const int32_t tid = (int32_t)it.get_local_id(0);
                        const float* srow = w.sblk + ((int64_t)h * NQ_full + qb) * NK;
                        const int32_t gidx = (int32_t)((int64_t)h * NQ_full + qb);

                        uint16_t thr_u16 = 0xFFFFu;
                        if (k_select > 0 && k_select < n_non_sink) {
                            for (int32_t b = tid; b < 256; b += WG) hist[b] = 0;
                            sycl::group_barrier(it.get_group());
                            for (int32_t kb = tid; kb < NK; kb += WG) {
                                if (kb >= sink0i && kb < sink1i) continue;
                                uint16_t u = f32_to_ordered_u16(srow[kb]);
                                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::local_space>
                                    a(hist[u >> 8]);
                                a.fetch_add(1);
                            }
                            sycl::group_barrier(it.get_group());
                            if (tid == 0) {
                                int32_t acc = 0, target_hi = 0, rem_k = 0;
                                for (int32_t b = 255; b >= 0; --b) {
                                    if (acc + hist[b] >= k_select) { target_hi = b; rem_k = k_select - acc; break; }
                                    acc += hist[b];
                                }
                                shared[0] = target_hi; shared[1] = rem_k;
                            }
                            sycl::group_barrier(it.get_group());
                            const int32_t target_hi = shared[0], rem_k = shared[1];
                            for (int32_t b = tid; b < 256; b += WG) hist[b] = 0;
                            sycl::group_barrier(it.get_group());
                            for (int32_t kb = tid; kb < NK; kb += WG) {
                                if (kb >= sink0i && kb < sink1i) continue;
                                uint16_t u = f32_to_ordered_u16(srow[kb]);
                                if ((int32_t)(u >> 8) == target_hi) {
                                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                     sycl::memory_scope::device,
                                                     sycl::access::address_space::local_space>
                                        a(hist[u & 0xFFu]);
                                    a.fetch_add(1);
                                }
                            }
                            sycl::group_barrier(it.get_group());
                            if (tid == 0) {
                                int32_t acc2 = 0, target_lo = 0;
                                for (int32_t b = 255; b >= 0; --b) {
                                    if (acc2 + hist[b] >= rem_k) { target_lo = b; break; }
                                    acc2 += hist[b];
                                }
                                shared[2] = target_lo;
                            }
                            sycl::group_barrier(it.get_group());
                            thr_u16 = (uint16_t)((target_hi << 8) | shared[2]);
                        }
                        const uint32_t selv = (uint32_t)thr_u16 |
                                              ((k_select >= n_non_sink) ? 0x10000u : 0u) |
                                              (((k_select > 0 && k_select < n_non_sink) ? 1u : 0u) << 17);
                        int32_t cnt_local = 0;
                        float m_local = kInfNeg;
                        for (int32_t kb = tid; kb < NK; kb += WG) {
                            const bool ex = is_exact_kb(kb, srow, qb, sink0i, sink1i, selv);
                            if (ex) cnt_local += 1;
                            else m_local = sycl::fmax(m_local, ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])));
                        }
                        red[tid] = m_local; ired[tid] = cnt_local;
                        sycl::group_barrier(it.get_group());
                        for (int32_t s = WG / 2; s > 0; s >>= 1) {
                            if (tid < s) { red[tid] = sycl::fmax(red[tid], red[tid + s]); ired[tid] += ired[tid + s]; }
                            sycl::group_barrier(it.get_group());
                        }
                        const float m_tail = red[0];
                        const int32_t exact_total = ired[0];
                        if (tid == 0) { w.exact_cnt[gidx] = exact_total; w.sel[gidx] = selv; }
                        const bool has_tail = include_tail && (NK - exact_total > 0);
                        if (!has_tail) {
                            if (tid == 0) { w.tail_ml[(int64_t)gidx * 2 + 0] = kInfNeg; w.tail_ml[(int64_t)gidx * 2 + 1] = 0.0f; }
                            for (int32_t d = tid; d < kD; d += WG) w.tail_o[(int64_t)gidx * kD + d] = 0.0f;
                            return;
                        }
                        float l_local = 0.0f;
                        for (int32_t kb = tid; kb < NK; kb += WG) {
                            const bool ex = is_exact_kb(kb, srow, qb, sink0i, sink1i, selv);
                            if (!ex) {
                                const int32_t len = sycl::min(kB, S_kv - kb * kB);
                                l_local += (float)len * sycl::exp2(ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])) - m_tail);
                            }
                        }
                        red[tid] = l_local;
                        sycl::group_barrier(it.get_group());
                        for (int32_t s = WG / 2; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; sycl::group_barrier(it.get_group()); }
                        if (tid == 0) {
                            w.tail_ml[(int64_t)gidx * 2 + 0] = m_tail;
                            w.tail_ml[(int64_t)gidx * 2 + 1] = red[0];
                        }
                        if (tid < kD) {
                            float acc = 0.0f;
                            for (int32_t kb = 0; kb < NK; ++kb) {
                                const bool ex = is_exact_kb(kb, srow, qb, sink0i, sink1i, selv);
                                if (!ex) {
                                    const float ww = sycl::exp2(ordered_u16_to_f32(f32_to_ordered_u16(srow[kb])) - m_tail);
                                    acc += ww * w.vsum[((int64_t)h * NK + kb) * kD + tid];
                                }
                            }
                            w.tail_o[(int64_t)gidx * kD + tid] = acc;
                        }
                    });
            });
        }
    }
    spark_main_exact(q, k, v, w.sblk, w.tail_ml, w.tail_o, w.sel, w.out32,
                     q_row_start, rows, S_kv, H, scale, include_tail, sink0, sink1,
                     qb0, out_scale, qu);
    return 0;
}

// Standalone entry (own views allocated in w): qkv [S, 3*inner] bf16 in ->
// out [S, inner] bf16 (out_scale applied).  bf16 qkv rows: q at [0,inner),
// k at [inner,2inner), v at [2inner,3inner); V is *not* pre-scaled here
// (vscale=1) for the simple test path.
static int spark_run_bf16qkv(SparkWs& w, const bf16* qkv, bf16* out,
                             float topk_ratio, int32_t sink0, int32_t sink1,
                             bool include_tail, float scale, sycl::queue& qu) {
    const int64_t inner = (int64_t)w.H * kD;
    const int32_t S = w.S_q;
    // fill f16 views: q rows -> q16; k/v rows -> k16/v16 (zero pad after S)
    {
        const int64_t nvec = (int64_t)S * inner / 8;
        const int64_t per = inner / 8;
        qu.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 32007>>(sycl::range<1>((size_t)nvec), [=](sycl::id<1> id) {
                const int64_t i = (int64_t)id[0];
                const int64_t row = i / per, col = i % per;
                const int64_t base = row * 3 * inner + col * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w.q16[i * 8 + j] = (f16)(float)qkv[base + j];
                    w.k16[i * 8 + j] = (f16)(float)qkv[base + inner + j];
                    w.v16[i * 8 + j] = (f16)(float)qkv[base + 2 * inner + j];
                }
            });
        });
        const int64_t Sp = (int64_t)((S + kB - 1) / kB) * kB;
        if (Sp > S) {
            const int64_t n = (Sp - S) * inner;
            qu.submit([&](sycl::handler& hd) {
                hd.parallel_for<std::integral_constant<int, 32008>>(sycl::range<1>((size_t)n), [=](sycl::id<1> id) {
                    w.k16[(int64_t)S * inner + id[0]] = (f16)0.0f;
                    w.v16[(int64_t)S * inner + id[0]] = (f16)0.0f;
                });
            });
        }
    }
    int rc = spark_run_views(w, w.q16, w.k16, w.v16, topk_ratio, sink0, sink1, include_tail, 0,
                             scale, 1.0f, qu);
    if (rc) return rc;
    const int64_t n = (int64_t)S * inner;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 32009>>(sycl::range<1>((size_t)(n / 8)), [=](sycl::id<1> id) {
#pragma unroll
            for (int j = 0; j < 8; ++j) out[(int64_t)id[0] * 8 + j] = (bf16)w.out32[(int64_t)id[0] * 8 + j];
        });
    });
    return 0;
}

}  // namespace xuan_xpu_p12
