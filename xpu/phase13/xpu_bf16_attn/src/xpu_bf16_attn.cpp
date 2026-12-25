// xpu_bf16_attn.cpp — completed bf16 flash attention for the Ref2VA DiT (B70).
//
// This is the B70-validated completion of the delivered prototype
// (xpu-bf16-attn tarball, 2026-12-22): same numerical design — bf16 Q/K/V,
// f32 QK dot, f32 online softmax with max-subtract, f32 PV accumulation ->
// bf16 output — implemented with the XMX 32x64x32 joint_matrix flash kernel
// (the fixed dense_fast32 body: see phase-13e: the Q tile staging must NOT
// alias the score buffer, which was the old NaN bug) and with separate q/k/v
// pointers + strides and non-causal (full) attention as the DiT needs.
//
// Differences from the delivered sketch: it used __hip_bfloat16, only handled
// head 0 in the QK dot, had divergent per-thread online state (m/l per lane)
// and was causal; this file is the working B70 version.
//
// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "xpu_bf16_attn.hpp"

namespace xpu_bf16_attn {

using bf16 = sycl::ext::oneapi::bfloat16;
// shared attention constants (provided by attn_dense_fast.cpp when included
// from p5_dit_run.cpp; declared here for the standalone prototype)
constexpr int kD = 128;
constexpr int kBK = 64;
constexpr int kSG = 32;
constexpr int kMaxThreadsPerWave = 98304;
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

static void attn_fast32_wave(const bf16* __restrict__ qptr, int64_t q_stride,
                             const bf16* __restrict__ kptr, int64_t k_stride,
                             const bf16* __restrict__ vptr, int64_t v_stride,
                             bf16* __restrict__ out, int64_t out_stride,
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
                        val = qptr[(int64_t)qi * q_stride + head * kD + d];
                    q_stage[i] = val;
                }
                sycl::group_barrier(it.get_group());

                for (int32_t i = lane; i < 32; i += kSG) {
                    sl.m[sg][i] = -1e30f;
                    sl.l[sg][i] = 0.0f;
                }
                for (int32_t i = lane; i < 32 * kD; i += kSG) sl.o[sg][i] = 0.0f;
                sycl::group_barrier(it.get_group());

                const int32_t koff = head * kD;
                const int32_t voff = head * kD;
                for (int32_t t0 = 0; t0 < S; t0 += kBK) {
                    const int32_t tn = (t0 + kBK <= S) ? kBK : (S - t0);
                    // ---- stage K^T (kt[dc][d32][t], t contiguous, stride 64) and
                    //      V (v[t][d], stride 128): both sub-groups cooperate.
                    for (int32_t i = tid; i < kBK * kD; i += kThreads2) {
                        const int32_t tt = i / kD, dd = i % kD;
                        const int32_t dc = dd / 32, d32 = dd % 32;
                        bf16 kv = bf16(0.0f), vv = bf16(0.0f);
                        if (tt < tn) {
                            kv = kptr[(int64_t)(t0 + tt) * k_stride + koff + dd];
                            vv = vptr[(int64_t)(t0 + tt) * v_stride + voff + dd];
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
                        out[(int64_t)qi * out_stride + head * kD + d] = (bf16)(sl.o[sg][i] * inv);
                    }
                }
            });
    });
}

}  // namespace v2_detail
using namespace v2_detail;
int launch_attn_bf16_flash_impl(
    const bf16* q, int64_t q_stride, const bf16* k, int64_t k_stride,
    const bf16* v, int64_t v_stride, bf16* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale, sycl::queue& qu) {
    if (S <= 0 || H <= 0 || D != kD) return -1;
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt((float)D);
    const int32_t n_qb = (S + kBQ2 - 1) / kBQ2;
    const int32_t total = H * n_qb;
    const float scale_log2 = attn_scale * 1.44269504088896340736f;
    for (int32_t g0 = 0; g0 < total; g0 += kMaxGroupsPerWave2) {
        const int32_t gn = std::min(kMaxGroupsPerWave2, total - g0);
        attn_fast32_wave(q, q_stride, k, k_stride, v, v_stride, out, out_stride,
                         S, H, 0, n_qb, scale_log2, g0, gn, qu);
    }
    return 0;
}

// Host reference (f32 online softmax, non-causal): q/k/v [S, H, D] with the
// given strides, out [S, H*D] with out_stride.  Used for parity checks.
void bf16_flash_reference_f32(const bf16* q, int64_t q_stride,
                              const bf16* k, int64_t k_stride,
                              const bf16* v, int64_t v_stride,
                              bf16* out, int64_t out_stride,
                              int32_t S, int32_t H, int32_t D, float attn_scale, int32_t n_rows) {
    if (n_rows < 0 || n_rows > S) n_rows = S;
    for (int32_t s = 0; s < n_rows; ++s) {
        for (int32_t h = 0; h < H; ++h) {
            const bf16* qr = q + (int64_t)s * q_stride + h * D;
            float m = -1e30f, l = 0.0f;
            static thread_local float acc[128];
            for (int32_t d = 0; d < D; ++d) acc[d] = 0.0f;
            for (int32_t t = 0; t < S; ++t) {
                const bf16* kr = k + (int64_t)t * k_stride + h * D;
                float sv = 0.0f;
                for (int32_t d = 0; d < D; ++d) sv += (float)qr[d] * (float)kr[d];
                sv *= attn_scale;
                float mn = sv > m ? sv : m;
                if (mn > m) {
                    float a = std::exp(m - mn);
                    l *= a;
                    for (int32_t d = 0; d < D; ++d) acc[d] *= a;
                    m = mn;
                }
                float p = std::exp(sv - m);
                l += p;
                const bf16* vr = v + (int64_t)t * v_stride + h * D;
                for (int32_t d = 0; d < D; ++d) acc[d] += p * (float)vr[d];
            }
            float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            bf16* orow = out + (int64_t)s * out_stride + h * D;
            for (int32_t d = 0; d < D; ++d) orow[d] = (bf16)(acc[d] * inv);
        }
    }
}

sycl::event launch_attn_bf16_flash_xpu(
    queue& qu, const bf16* q, int64_t q_stride, const bf16* k, int64_t k_stride,
    const bf16* v, int64_t v_stride, bf16* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale, const Bf16AttnConfig& cfg) {
    launch_attn_bf16_flash_impl(q, q_stride, k, k_stride, v, v_stride, out, out_stride,
                                S, H, D, attn_scale, qu);
    return sycl::event{};
}

}  // namespace xpu_bf16_attn
