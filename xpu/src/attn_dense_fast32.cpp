// xuan → Intel XPU phase-4: fast dense bf16 attention v2 — XMX 32x64x32 joint_matrix.
//
// Semantic contract: identical to attn_dense_sycl.cpp (naive) and
// attn_dense_fast.cpp (16x16x16 v1); same as xuan launch_attn_dense_wmma:
//   o[q,h,:] = softmax_t(scale * q[q,h,:].k[t,h,:]) @ v[t,h,:],
//   packed qkv [S, 3*H*D] bf16 (q at 0, k at inner, v at 2*inner), out [S, H*D]
//   bf16, scale passed by caller (1/sqrt(D)), no mask, f32 accumulation,
//   bf16 in/out.
//
// Why v2: the 16x16x16-tile kernel (attn_dense_fast.cpp) is correct but only
// reaches ~0.57 TOPS at S=1024 (52.5 ms), ~100x below the measured 16x16x16
// XMX peak (~57 TOPS) — the SMALL mads plus the SLM round-trips per tile are
// latency-bound.  B70's supported bf16 joint_matrix shapes are only
// 16x16x16 and 32x64x32 (row-major operands; col-major operand loads are NOT
// compiled on this device, probed).  `32x64x32` was measured at ~51–70 TOPS
// in phase 1 (XPU_PORT_POC.md) and 4x fewer mads: use it.
//
// Design (flash-attention style, 32x64x32 XMX tiles):
//   * One work-group = 2 sub-groups (64 threads); sub-group s owns 32 query
//     rows q0 + 32*s .. +31, so a WG covers BQ = 64 queries for one head.
//     BK = 64 KV rows per tile.  Both sub-groups cooperate to stage the
//     K^T and V tiles in SLM (16 KB + 16 KB).
//   * QK^T per sub-group: A = Q tile [32 rows x 32 K] loaded per dc from the
//     staged Q (4 chunks of 32 dims, each a 32x32 row-major tile); B = K^T
//     chunk [32 K x 64 N] = kT[dc][d_local][t] row-major stride 64 (d rows,
//     t columns).  One accumulator [32,64] f32 per sub-group: 4 mads
//     (dc=0..3) accumulate the full D=128 score tile.
//   * Softmax over the 64 KV columns: lane l of the sub-group owns rows
//     l (0..15) and l+16 (16..31) — i.e. two rows per lane, each over all
//     64 columns in registers (64 floats), sequential max/exp2/sum, then
//     rescale the two rows in sl.o.  P is rounded to bf16 into p[32][64].
//   * P@V: A = P [32 rows x 32 K] per kc (2 chunks of 32 KV rows; the P tile
//     is p[32][64] row-major, stride 64); B = V [32 K x 64 N] per (kc, nc)
//     (2 kc x 2 nc = 4 mads to cover N=128); two accumulators [32,64] f32
//     hold O columns 0..63 and 64..127.
//   * Online softmax: running max m[32] and denominator l[32] in SLM (f32);
//     the accumulator O is stored per tile into sl.o (f32 [32][128]),
//     rescaled by alpha[r] and added to (i.e. o = o*alpha + fresh).
//   * Work-item budget: 64 threads * H * ceil(S/64) groups/wave <= 98304
//     (waves of <= 1536 groups, same rule as v1 and phase 3).
//
// SLM per WG: kT 16 KB + v 16 KB + sc 2 x 8 KB + p 2 x 4 KB + o 2 x 16 KB +
// fresh 2 x 16 KB + small = ~112 KB (B70 XVE has 128 KB SLM).  One WG per
// XVE: acceptable for the 32x64x32 mads (each mad is 32*64*32*2 = 131072
// FLOP; 4 independent mads per tile give the issue pipeline something to do).
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace sm = sycl::ext::oneapi::experimental::matrix;

namespace v2_detail {

constexpr int kBQ2 = 64;      // query rows per work-group (2 sub-groups x 32)
constexpr int kSubs2 = kBQ2 / 32;   // 2 sub-groups per work-group
constexpr int kThreads2 = kSG * kSubs2;  // 64
constexpr int kMaxGroupsPerWave2 = kMaxThreadsPerWave / kThreads2;  // 1536

struct AttnFast32Slm {
    alignas(64) bf16 q[kSubs2][32 * kD];     // phase-13e: Q tile staging per sub-group (16 KB):
                                             // must NOT alias sl.sc: sl.sc is overwritten with
                                             // the QK scores after block 0, which corrupted Q for
                                             // every KV block >= 1 (NaN at S > 64).
    alignas(64) bf16 kt[4 * 32 * 64];        // 4 dc chunks x [32 d][64 t] : 16 KB
    alignas(64) bf16 v[kBK * kD];            // [64 t][128 d] row-major : 16 KB
    alignas(64) float sc[kSubs2][32 * kBK];   // scores [32][64] f32 : 2 x 8 KB
    alignas(64) bf16 p[kSubs2][32 * kBK];     // probabilities [32][64] bf16 : 2 x 4 KB
    alignas(64) float o[kSubs2][32 * kD];     // running output [32][128] f32 : 2 x 16 KB
    float m[kSubs2][32];
    float l[kSubs2][32];
    float hmax[kSubs2][32];
    float hsum[kSubs2][32];
};

template <typename T>
inline auto make_local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::yes>(p);
}

static void attn_fast32_wave(const bf16* __restrict__ qkv, bf16* __restrict__ out,
                             int32_t S, int32_t H, int32_t q_row_start, int32_t n_qb,
                             float scale_log2, int32_t g0, int32_t gn, sycl::queue& q) {
    if (gn <= 0) return;
    const int32_t inner = H * kD;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<AttnFast32Slm, 1> slm(sycl::range<1>(1), h);
        h.parallel_for<std::integral_constant<int, 7717>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gn * kThreads2), sycl::range<1>(kThreads2)),
            [=](sycl::nd_item<1> it) {
                auto& sl = slm[0];
                auto qsub = it.get_sub_group();
                const int32_t tid = (int32_t)it.get_local_id(0);
                const int32_t sg = tid / kSG;
                const int32_t lane = tid % kSG;
                const int32_t gidx = g0 + (int32_t)it.get_group(0);
                const int32_t head = gidx / n_qb;
                const int32_t qb = gidx % n_qb;
                const int32_t q0 = q_row_start + qb * kBQ2;
                const int32_t my_q0 = q0 + sg * 32;

                // ---- Q tile: [32 rows x 128] staged into sl.q[sg] (phase-13e:
                //      separate from sl.sc; the old alias was overwritten by the
                //      first QK score store), then 4 A tiles [32,32] (dc chunks)
                //      loaded with row stride 128 (from offset dc*32 within row).
                bf16* q_stage = &sl.q[sg][0];
                for (int32_t i = lane; i < 32 * kD; i += kSG) {
                    const int32_t r = i / kD, d = i % kD;
                    const int32_t qi = my_q0 + r;
                    bf16 val = bf16(0.0f);
                    if (qi < S && qi >= q_row_start)
                        val = qkv[(int64_t)qi * 3 * inner + head * kD + d];
                    q_stage[i] = val;
                }
                sycl::group_barrier(it.get_group());

                for (int32_t i = lane; i < 32; i += kSG) {
                    sl.m[sg][i] = -1e30f;
                    sl.l[sg][i] = 0.0f;
                }
                for (int32_t i = lane; i < 32 * kD; i += kSG) sl.o[sg][i] = 0.0f;
                sycl::group_barrier(it.get_group());

                const int32_t koff = inner + head * kD;
                const int32_t voff = 2 * inner + head * kD;
                for (int32_t t0 = 0; t0 < S; t0 += kBK) {
                    const int32_t tn = (t0 + kBK <= S) ? kBK : (S - t0);
                    // ---- stage K^T (kt[dc][d32][t], t contiguous, stride 64) and
                    //      V (v[t][d], stride 128): both sub-groups cooperate.
                    for (int32_t i = tid; i < kBK * kD; i += kThreads2) {
                        const int32_t tt = i / kD, dd = i % kD;
                        const int32_t dc = dd / 32, d32 = dd % 32;
                        bf16 kv = bf16(0.0f), vv = bf16(0.0f);
                        if (tt < tn) {
                            const bf16* r = qkv + (int64_t)(t0 + tt) * 3 * inner;
                            kv = r[koff + dd];
                            vv = r[voff + dd];
                        }
                        sl.kt[(size_t)dc * 32 * 64 + (size_t)d32 * 64 + tt] = kv;
                        sl.v[i] = vv;
                    }
                    sycl::group_barrier(it.get_group());

                    // ---- QK^T: one accumulator [32,64] f32, 4 mads over dc.
                    sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 32, 64,
                                     sm::layout::dynamic> sacc;
                    sm::joint_matrix_fill(qsub, sacc, 0.0f);
                    for (int dc = 0; dc < 4; ++dc) {
                        sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 32, 32,
                                         sm::layout::row_major> qA;
                        sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 32, 64,
                                         sm::layout::row_major> kB;
                        bf16* kbase = &sl.kt[(size_t)dc * 32 * 64];
                        // Q tile re-read from the staged [32][128] bf16 copy in
                        // sl.sc[sg] (the Q tile is not kept in registers: 4 tiles
                        // would be 64 registers/lane on top of the accumulator;
                        // the SLM re-read is cheap).
                        sm::joint_matrix_load(qsub, qA, make_local_ptr(q_stage + dc * 32), (size_t)kD);
                        sm::joint_matrix_load(qsub, kB, make_local_ptr(kbase), (size_t)64);
                        sm::joint_matrix_mad(qsub, sacc, qA, kB, sacc);
                    }
                    sm::joint_matrix_store(qsub, sacc, make_local_ptr(&sl.sc[sg][0]), (size_t)kBK,
                                           sm::layout::row_major);
                    sycl::group_barrier(it.get_group());

                    // ---- softmax: each lane owns one row (r = lane, 32 rows per
                    //      sub-group); all 64 columns are read/written sequentially
                    //      by that lane (no cross-lane reductions needed).
                    {
                        {
                            const int32_t r = lane;
                            float* scrow = &sl.sc[sg][r * kBK];
                            float vmax = -1e30f;
                            for (int32_t t = 0; t < kBK; ++t) {
                                const float s = (t < tn) ? scrow[t] * scale_log2 : -1e30f;
                                scrow[t] = s;
                                vmax = s > vmax ? s : vmax;
                            }
                            const float m_old = sl.m[sg][r];
                            const float m_new = vmax > m_old ? vmax : m_old;
                            const float alpha = sycl::exp2(m_old - m_new);
                            float psum = 0.0f;
                            for (int32_t t = 0; t < kBK; ++t) {
                                const float e = (t < tn) ? sycl::exp2(scrow[t] - m_new) : 0.0f;
                                psum += e;
                                sl.p[sg][r * kBK + t] = (bf16)e;
                            }
                            sl.l[sg][r] = sl.l[sg][r] * alpha + psum;
                            sl.m[sg][r] = m_new;
                            for (int32_t d = 0; d < kD; ++d) sl.o[sg][r * kD + d] *= alpha;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    // ---- P@V: A = P [32,32] per kc (stride 64), B = V [32,64] per
                    //      (kc, nc) (stride 128), 2 accumulators [32,64] f32.
                    // one N chunk at a time: the running output o[32][128] f32
                    // lives in SLM; load the chunk's accumulator straight from it
                    // (dynamic-layout accumulator load, row-major stride kD), run
                    // the two kc mads, store the result back.  (Saves a 32 KB
                    // 'fresh' buffer vs the first version.)
                    for (int nc = 0; nc < 2; ++nc) {
                        sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 32, 64,
                                         sm::layout::dynamic> oacc;
                        sm::joint_matrix_load(qsub, oacc,
                                              make_local_ptr(&sl.o[sg][0] + nc * 64),
                                              (size_t)kD, sm::layout::row_major);
                        for (int kc = 0; kc < 2; ++kc) {
                            sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 32, 32,
                                             sm::layout::row_major> pA;
                            sm::joint_matrix_load(qsub, pA,
                                                  make_local_ptr(&sl.p[sg][0] + kc * 32),
                                                  (size_t)kBK);
                            sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 32, 64,
                                             sm::layout::row_major> vB;
                            bf16* vbase = &sl.v[(size_t)(kc * 32) * kD + nc * 64];
                            sm::joint_matrix_load(qsub, vB, make_local_ptr(vbase), (size_t)kD);
                            sm::joint_matrix_mad(qsub, oacc, pA, vB, oacc);
                        }
                        sm::joint_matrix_store(qsub, oacc,
                                               make_local_ptr(&sl.o[sg][0] + nc * 64),
                                               (size_t)kD, sm::layout::row_major);
                    }
                    sycl::group_barrier(it.get_group());
                }
                // ---- epilogue
                for (int32_t i = lane; i < 32 * kD; i += kSG) {
                    const int32_t r = i / kD, d = i % kD;
                    const int32_t qi = my_q0 + r;
                    if (qi < S && qi >= q_row_start) {
                        const float lv = sl.l[sg][r];
                        const float inv = lv > 0.0f ? 1.0f / lv : 0.0f;
                        out[(int64_t)qi * inner + head * kD + d] = (bf16)(sl.o[sg][i] * inv);
                    }
                }
            });
    });
}

}  // namespace v2_detail
using namespace v2_detail;
int launch_attn_dense_fast32(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                             float scale, int32_t q_row_start, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D != kD || q_row_start >= S) return 0;
    if (q_row_start < 0) q_row_start = 0;
    const int32_t q_rows = S - q_row_start;
    const int32_t n_qb = (q_rows + kBQ2 - 1) / kBQ2;
    const int32_t total = H * n_qb;
    const float scale_log2 = scale * 1.44269504088896340736f;
    for (int32_t g0 = 0; g0 < total; g0 += kMaxGroupsPerWave2) {
        const int32_t gn = std::min(kMaxGroupsPerWave2, total - g0);
        attn_fast32_wave(qkv, out, S, H, q_row_start, n_qb, scale_log2, g0, gn, *q);
    }
    return 0;
}

}  // namespace xuan_xpu
