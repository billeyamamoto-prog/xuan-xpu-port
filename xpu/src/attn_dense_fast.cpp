// xuan → Intel XPU phase-4: fast dense bf16 attention (SYCL, XMX joint_matrix).
//
// Semantic contract = xuan's r9700::kernels::launch_attn_dense_wmma
// (src/kernels/attn_dense_wmma.hip, Apache-2.0) and the phase-3 naive port
// (attn_dense_sycl.cpp):
//
//   for each head h (0..H-1) and query row q:
//     o[q,h,:] = softmax_t( scale * (q[q,h,:] . k[t,h,:]) ) @ v[t,h,:]
//   Q/K/V live in a packed QKV buffer [S, 3*H*D] bf16:
//       q at col [0, H*D), k at [H*D, 2*H*D), v at [2*H*D, 3*H*D)
//       row stride = 3*H*D elements.
//   out: [S, H*D] bf16 contiguous (row stride H*D = "inner").
//   scale = 1/sqrt(D) (caller passes it); no mask / no causal; full KV.
//   f32 accumulation for QK^T and P@V; bf16 in/out (P is rounded to bf16
//   before P@V, like a flash-attention kernel).
//
// This is an ORIGINAL implementation for xuan-xpu-port (Apache-2.0).  It was
// designed after looking at the public algorithm of omni_xpu_kernel's ESIMD
// flash attention (lgrf_uni/single_kernels/flash.attn.b.mha128.bf16io.h,
// Apache-2.0: bf16 QK DPAS with fp32 accumulator, bf16 P@V DPAS, online
// softmax, exp2-based softmax with scale_log2 folded in) but shares no code
// with it and uses the standard SYCL joint_matrix API instead of ESIMD.
//
// Joint-matrix shapes: on B70 / oneAPI 2026.2 the only supported bf16 shapes
// (probed) are A(16x16) x B(16x16) -> acc(16x16) and A(32x32) x B(32x64) ->
// acc(32x64) (the "32x64x32" shape from phase 1/2); A(16x128) etc. are NOT
// supported.  This kernel therefore uses the 16x16x16 tile:
//
// Design (flash-attention style, one work-group per (head, query block of 16)):
//   * D = 128 = 8 x 16: Q is loaded as 8 joint_matrix A tiles [16,16] (one per
//     16-dim chunk).  K is staged [64,128] bf16 in SLM and viewed as 16x16
//     B tiles: to compute S[q,t] = sum_d Q[q,d] K[t,d] we need B in
//     "K^T" orientation, i.e. logical B[d, t].  joint_matrix B layout is
//     row-major [K=16 rows][N=16 cols] = element (d_mod16, t) = K[t, d_chunk+d].
//     We stage K into SLM **transposed per 16-chunk** in the staging loop:
//     kT[chunk][t][d16] (t contiguous? no: row-major B means row=d16, col=t ->
//     store kT[chunk*16*64 + d16*64 + t]).  Then B tile load from
//     &kT[chunk][0][tile_t] with stride 64.
//     The 8 (d-chunk) x 4 (t-chunk of 16) tile products accumulate into 4
//     accumulators [16,16] -> 4 * 8 = 32 joint_matrix_mad per KV tile for QK.
//     Hmm: that is the same FLOPs as the 32x64x32 path but with 16x16 tiles
//     which run at ~57 TOPS peak (probe).
//   * softmax over 64 KV columns per row (row-owned by lane r = lane & 15).
//   * P@V: P tile [16,64] bf16 is the A operand (K=64 = 4 chunks of 16);
//     V [64,128] is the B operand (K=64 rows, N=128 cols) loaded as 8 column
//     tiles [16,16] (N chunks) per 16-row K chunk, row-major stride 128:
//     B[16 rows][16 cols] from &V[(kchunk*16)*128 + nchunk*16] with stride 128.
//     Accumulator [16,16] per N chunk: 8 accumulators per sub-group, K loop
//     over 4 chunks -> 32 mad per KV tile.
//     Wait: accumulator shape must be 16x16 f32 (supported).  8 accumulators
//     [16,16] = 8*16*16 f32 = 8 KB per sub-group.  OK (kept in registers).
//   * online softmax state in SLM: o[16][128] f32 per sub-group; per tile we
//     rescale by alpha and add the fresh P@V accumulators.
//   * resubmit per wave of groups with <= 98304 total work-items (lesson from
//     phase 3: the B70 Xe driver may fault on huge single launches).
//
// Per-sub-group SLM: scores 16x64 f32 = 4 KB, P bf16 16x64 = 2 KB, o f32
// 16x128 = 8 KB, fresh f32 16x128 = 8 KB, Q stage 16x128 bf16 = 4 KB (reuse
// scores), plus shared K^T staging 64*128 bf16 = 16 KB and V 64*128 bf16 =
// 16 KB.  Total ~ 2*(4+2+8+8) + 32 = 76 KB per WG.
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

namespace {

constexpr int kD = 128;        // H3 head dim
constexpr int kBQ = 16;        // query rows per work-group (1 sub-group)
constexpr int kBK = 64;        // KV rows per tile
constexpr int kSG = 32;        // sub-group size
constexpr int kSubs = 2;       // sub-groups per work-group (2 x 16 query rows)
constexpr int kThreads = kSG * kSubs;  // 64 threads per work-group
constexpr int kMaxThreadsPerWave = 98304;
constexpr int kMaxGroupsPerWave = kMaxThreadsPerWave / kThreads;  // 1536

// SLM per work-group: shared K^T staging + V staging + per-sub-group scratch.
struct AttnFastSlm {
    alignas(64) bf16 kT[kBK * kD];              // K^T staged: [d-chunk][d16][t] ... see staging code
    alignas(64) bf16 v[kBK * kD];               // V tile [64,128] row-major (t, d)
    alignas(64) float sc[kSubs][16 * kBK];      // scores [16,64] f32 (also Q stage)
    alignas(64) bf16 p[kSubs][16 * kBK];        // probabilities [16,64] bf16
    alignas(64) float o[kSubs][16 * kD];        // running output [16,128] f32
    alignas(64) float fresh[kSubs][16 * kD];    // temporary P@V result [16,128] f32
    float m[kSubs][16];                         // running max per query row
    float l[kSubs][16];                         // running denominator per query row
    float hmax[kSubs][16 * 2];                  // per-half max exchange (row*2+half)
    float hsum[kSubs][16 * 2];                  // per-half sum exchange (row*2+half)
};

template <typename T>
inline auto make_local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::yes>(p);
}

// One wave of up to kMaxGroupsPerWave groups (each 64 threads) of the
// (head, q-block) grid: groups g0 .. g0+gn-1.
static void attn_fast_wave(const bf16* __restrict__ qkv, bf16* __restrict__ out,
                           int32_t S, int32_t H, int32_t q_row_start, int32_t n_qb,
                           float scale_log2, int32_t g0, int32_t gn, sycl::queue& q) {
    if (gn <= 0) return;
    const int32_t inner = H * kD;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<AttnFastSlm, 1> slm(sycl::range<1>(1), h);
        h.parallel_for<std::integral_constant<int, 7713>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gn * kThreads), sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> it) {
                auto& sl = slm[0];
                auto qsub = it.get_sub_group();
                const int32_t tid = (int32_t)it.get_local_id(0);
                const int32_t sg = tid / kSG;
                const int32_t lane = tid % kSG;
                const int32_t gidx = g0 + (int32_t)it.get_group(0);
                const int32_t head = gidx / n_qb;
                const int32_t qb = gidx % n_qb;
                const int32_t q0 = q_row_start + qb * kSubs * kBQ;
                const int32_t my_q0 = q0 + sg * kBQ;   // first query row of this sub-group

                // ---- Q tiles: 8 joint_matrix A [16,16] row-major, loaded from a
                //      per-sg SLM copy (Q[16][128] bf16) at &stage[chunk].
                //      Stage into sl.sc[sg] (16*64 f32 = 4 KB = 16*128 bf16).
                bf16* q_stage = reinterpret_cast<bf16*>(&sl.sc[sg][0]);
                for (int32_t i = lane; i < 16 * kD; i += kSG) {
                    const int32_t r = i / kD, d = i % kD;
                    const int32_t qi = my_q0 + r;
                    bf16 val = bf16(0.0f);
                    if (qi < S && qi >= q_row_start)
                        val = qkv[(int64_t)qi * 3 * inner + head * kD + d];
                    q_stage[i] = val;
                }
                sycl::group_barrier(it.get_group());
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 16, 16, sm::layout::row_major>
                    qA[8];
                for (int c = 0; c < 8; ++c)
                    sm::joint_matrix_load(qsub, qA[c], make_local_ptr(q_stage + c * 16), (size_t)kD);

                if (lane < 16) { sl.m[sg][lane] = -1e30f; sl.l[sg][lane] = 0.0f; }
                for (int32_t i = lane; i < 16 * kD; i += kSG) sl.o[sg][i] = 0.0f;
                sycl::group_barrier(it.get_group());

                const int32_t koff = inner + head * kD;
                const int32_t voff = 2 * inner + head * kD;
                for (int32_t t0 = 0; t0 < S; t0 += kBK) {
                    const int32_t tn = (t0 + kBK <= S) ? kBK : (S - t0);
                    // ---- stage K^T and V into SLM:
                    //   kT[dchunk][tchunk][d16][t16]: element at
                    //     ((dc*4 + tc)*16 + d16)*16 + t16 = K[t0+tc*16+t16, dc*16+d16]
                    //   so that the B tile for (dc, tc) is 16 rows (d16) x 16 cols (t16)
                    //   contiguous with stride 16.
                    //   v[t][d] row-major.
                    for (int32_t i = tid; i < kBK * kD; i += kThreads) {
                        const int32_t tt = i / kD, dd = i % kD;
                        const int32_t dc = dd / 16, d16 = dd % 16;
                        const int32_t tc = tt / 16, t16 = tt % 16;
                        bf16 kv = bf16(0.0f), vv = bf16(0.0f);
                        if (tt < tn) {
                            const bf16* r = qkv + (int64_t)(t0 + tt) * 3 * inner;
                            kv = r[koff + dd];
                            vv = r[voff + dd];
                        }
                        sl.kT[(size_t)(dc * 4 + tc) * 16 * 16 + d16 * 16 + t16] = kv;
                        sl.v[i] = vv;
                    }
                    sycl::group_barrier(it.get_group());

                    // ---- QK^T: 4 accumulators [16,16] (one per t-chunk of 16).
                    //      A = qA[dchunk] (16x16), B = kT tile [dchunk][tchunk]
                    //      (row d16, col t16, stride 64), 8 d-chunks accumulated.
                    //      kT layout: [dc][t][d16] (t-major within each d-chunk) so the
                    //      B tile for (dc, tc) starts at &kT[(dc*4+tc)*16*16] with
                    //      row stride 16 (d16 rows, t16 cols).
                    sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 16, 16,
                                     sm::layout::dynamic> sacc[4];
                    for (int tc = 0; tc < 4; ++tc) sm::joint_matrix_fill(qsub, sacc[tc], 0.0f);
                    // dc outer / tc inner: the 4 accumulators are independent, so
                    // the 4 mads of one dc step can be issued back-to-back without a
                    // dependency stall (tc outer / dc inner gave a serial 8-deep
                    // chain on one accumulator: the measured ~0.56 TOPS, 100x below
                    // the 16x16x16 XMX peak).
                    for (int dc = 0; dc < 8; ++dc) {
                        for (int tc = 0; tc < 4; ++tc) {
                            sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 16, 16,
                                             sm::layout::row_major> kB;
                            bf16* kbase = &sl.kT[(size_t)(dc * 4 + tc) * 16 * 16];
                            sm::joint_matrix_load(qsub, kB, make_local_ptr(kbase), (size_t)16);
                            sm::joint_matrix_mad(qsub, sacc[tc], qA[dc], kB, sacc[tc]);
                        }
                    }
                    for (int tc = 0; tc < 4; ++tc) {
                        // store this 16x16 score chunk into sc[16][64] at column tc*16
                        float* sbase = &sl.sc[sg][0] + tc * 16;
                        sm::joint_matrix_store(qsub, sacc[tc], make_local_ptr(sbase), (size_t)kBK,
                                               sm::layout::row_major);
                    }
                    sycl::group_barrier(it.get_group());

                    // ---- softmax: lane (r = lane & 15, half = lane >> 4) handles
                    //      query row r, columns half*32 .. half*32+31.
                    //      The two halves exchange their partial max/sum through a
                    //      small SLM scratch array (hmax/hsum): B70's
                    //      permute_group_by_xor inside this kernel returned 0 for
                    //      the partner lane (observed, oneAPI 2026.2), so we do not
                    //      rely on sub-group shuffles here.
                    {
                        const int32_t r = lane & 15;
                        const int32_t half = lane >> 4;
                        float* scrow = &sl.sc[sg][r * kBK];
                        float vmax = -1e30f;
                        for (int32_t t = half * 32; t < half * 32 + 32; ++t) {
                            const float s = (t < tn) ? scrow[t] * scale_log2 : -1e30f;
                            scrow[t] = s;
                            vmax = s > vmax ? s : vmax;
                        }
                        sl.hmax[sg][r * 2 + half] = vmax;
                        sycl::group_barrier(it.get_group());
                        const float vmax_all =
                            sl.hmax[sg][r * 2 + 0] > sl.hmax[sg][r * 2 + 1]
                                ? sl.hmax[sg][r * 2 + 0] : sl.hmax[sg][r * 2 + 1];
                        const float m_old = sl.m[sg][r];
                        const float m_new = vmax_all > m_old ? vmax_all : m_old;
                        const float alpha = sycl::exp2(m_old - m_new);
                        float psum = 0.0f;
                        for (int32_t t = half * 32; t < half * 32 + 32; ++t) {
                            const float e = (t < tn) ? sycl::exp2(scrow[t] - m_new) : 0.0f;
                            psum += e;
                            sl.p[sg][r * kBK + t] = (bf16)e;
                        }
                        sl.hsum[sg][r * 2 + half] = psum;
                        sycl::group_barrier(it.get_group());
                        const float psum_all = sl.hsum[sg][r * 2 + 0] + sl.hsum[sg][r * 2 + 1];
                        if (half == 0) {
                            sl.l[sg][r] = sl.l[sg][r] * alpha + psum_all;
                            sl.m[sg][r] = m_new;
                        }
                        for (int32_t d = half * 64; d < half * 64 + 64; ++d)
                            sl.o[sg][r * kD + d] *= alpha;
                    }
                    sycl::group_barrier(it.get_group());

                    // ---- P@V: P [16,64] = 4 A tiles of [16,16] (K chunks), V
                    //      [64,128] = B tiles [16,16] (K chunk rows x N chunk cols,
                    //      row-major stride 128).  Accumulator [16,16] per N chunk
                    //      (8 chunks).  P is bf16 in sl.p (row r at p[r*64 + t]).
                    sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 16, 16,
                                     sm::layout::dynamic> oacc[8];
                    for (int nc = 0; nc < 8; ++nc) sm::joint_matrix_fill(qsub, oacc[nc], 0.0f);
                    for (int kc = 0; kc < 4; ++kc) {
                        sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, 16, 16,
                                         sm::layout::row_major> pA;
                        // A tile = p[16 rows][kc*16 .. kc*16+15] with row stride 64
                        sm::joint_matrix_load(qsub, pA, make_local_ptr(&sl.p[sg][0] + kc * 16),
                                              (size_t)kBK);
                        for (int nc = 0; nc < 8; ++nc) {
                            sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, 16, 16,
                                             sm::layout::row_major> vB;
                            // B tile = V rows [kc*16..+15], cols [nc*16..+15], stride 128
                            bf16* vbase = &sl.v[(size_t)(kc * 16) * kD + nc * 16];
                            sm::joint_matrix_load(qsub, vB, make_local_ptr(vbase), (size_t)kD);
                            sm::joint_matrix_mad(qsub, oacc[nc], pA, vB, oacc[nc]);
                        }
                    }
                    // store the 8 [16,16] accumulators into fresh[16][128] f32
                    for (int nc = 0; nc < 8; ++nc) {
                        float* fbase = &sl.fresh[sg][0] + nc * 16;
                        sm::joint_matrix_store(qsub, oacc[nc], make_local_ptr(fbase), (size_t)kD,
                                               sm::layout::row_major);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int32_t i = lane; i < 16 * kD; i += kSG) sl.o[sg][i] += sl.fresh[sg][i];
                    sycl::group_barrier(it.get_group());
                }
                // ---- epilogue
                for (int32_t i = lane; i < 16 * kD; i += kSG) {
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

}  // namespace

// Entry point: dense bf16 attention, packed qkv [S, 3*H*D] -> out [S, H*D].
// q_row_start: rows [0, q_row_start) of out are left untouched.
int launch_attn_dense_fast(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                           float scale, int32_t q_row_start, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D != kD || q_row_start >= S) return 0;
    if (q_row_start < 0) q_row_start = 0;
    const int32_t q_rows = S - q_row_start;
    const int32_t n_qb = (q_rows + kSubs * kBQ - 1) / (kSubs * kBQ);
    const int32_t total = H * n_qb;
    const float scale_log2 = scale * 1.44269504088896340736f;
    for (int32_t g0 = 0; g0 < total; g0 += kMaxGroupsPerWave) {
        const int32_t gn = std::min(kMaxGroupsPerWave, total - g0);
        attn_fast_wave(qkv, out, S, H, q_row_start, n_qb, scale_log2, g0, gn, *q);
    }
    return 0;
}

}  // namespace xuan_xpu
