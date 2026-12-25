// xuan → Intel XPU phase-3: dense bf16 attention (SYCL).
//
// Semantic port of xuan's r9700::kernels::launch_attn_dense_wmma (attn_dense_wmma.hip,
// Apache-2.0).  Original implementation for xuan-xpu-port (Apache-2.0):
//
//   For each head h and query row q in [q_row_start, S):
//     o[q,h,:] = softmax_t( scale * (q[q,h,:] . k[t,h,:]) ) @ v[t,h,:]
//   q/k/v live in a packed QKV buffer [S, 3*H*D] (row stride 3*H*D; Q at 0,
//   K at inner, V at 2*inner) and the output is [S, H*D] contiguous bf16.
//   scale = 1/sqrt(D); no mask / no causal (H3 dense attention attends to the
//   full sequence, including the text prefix).  Accumulation is f32
//   (scores, softmax, p@v); inputs are bf16 and the final output is rounded to
//   bf16.  xuan's RDNA4 version packs probabilities to FP8 E4M3 for its WMMA
//   p@v; this port keeps f32 probabilities (higher precision, different fusion).
//
// Work decomposition: one work-group per (head, query block of BQ=4 rows),
// BD=32 output dims per thread -> 128 threads; online softmax over KV tiles of
// BK=32 rows staged in SLM.  Scores are computed cooperatively: each thread
// t < BK loads the row's score by a warp-free serial dot over D (D<=128 bf16
// loads from SLM) - cheap relative to the KV dot stages at small S.  (At S=64
// the single KV tile is 2 rows of 32 = 64 scores; the work-group's cost is
// dominated by the D-dot product for scores: BQ*BK*D products = 4*32*128.)
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cmath>
#include <cstdint>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;

// Helper: online-softmax attention for one (head, query row) with full f32.
// qrow: [D] bf16 (already in registers/global), kbase/vbase row offsets in qkv,
// outrow: [D] bf16.
static inline float bf16_value(const bf16 v) { return static_cast<float>(v); }

// Template on D (64 or 128) and BQ (queries per work-group), BD = D (one output
// dim per thread for BQ=2: threads = BQ*D <= 256).
template <int D, int BQ, int BK>
static void attn_dense_impl(const bf16* __restrict__ qkv, bf16* __restrict__ out,
                            int32_t S, int32_t H, int32_t q_row_start, int32_t q_rows,
                            float scale, sycl::queue& q) {
    const int32_t inner = H * D;
    const int32_t n_qb = (q_rows + BQ - 1) / BQ;
    const int32_t threads = BQ * D;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<bf16, 1> sk(sycl::range<1>(BK * D), h);
        sycl::local_accessor<bf16, 1> sv(sycl::range<1>(BK * D), h);
        sycl::local_accessor<float, 1> sscore(sycl::range<1>(BQ * BK), h);
        h.parallel_for<std::integral_constant<int, 7901 + D * 1000 + BQ * 10 + BK>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)H * n_qb * threads), sycl::range<1>(threads)),
            [=](sycl::nd_item<1> it) {
                const int32_t wg = (int32_t)it.get_group(0);
                const int32_t head = wg / n_qb;
                const int32_t qb = wg % n_qb;
                const int32_t tid = (int32_t)it.get_local_id(0);
                const int32_t qr = tid / D;   // 0..BQ-1
                const int32_t d = tid % D;    // 0..D-1
                const int32_t qi = q_row_start + qb * BQ + qr;
                const bool valid = qi < S;

                float m = -1e30f, l = 0.0f, acc = 0.0f;
                const int32_t koff = inner + head * D;
                const int32_t voff = 2 * inner + head * D;
                for (int32_t t0 = 0; t0 < S; t0 += BK) {
                    const int32_t tn = (t0 + BK <= S) ? BK : (S - t0);
                    for (int32_t i = tid; i < BK * D; i += threads) {
                        const int32_t tt = i / D, dd = i % D;
                        if (tt < tn) {
                            const bf16* r = qkv + (int64_t)(t0 + tt) * 3 * inner;
                            sk[i] = r[koff + dd];
                            sv[i] = r[voff + dd];
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    // online softmax update for this thread's query row: each thread
                    // recomputes all scores for its own row (tan per thread, D
                    // products each).  Only threads with qr valid & qi < S matter.
                    // To cut redundant work, thread (qr, d<tn) computes score[t=d]
                    // into sscore, then all threads read them.  D>=BK so t=d is valid.
                    if (qr < BQ && qi < S && d < tn) {
                        float dot = 0.0f;
                        const bf16* krow = &sk[(size_t)d * D];
                        const bf16* q_g = qkv + (int64_t)qi * 3 * inner + head * D;
                        for (int32_t j = 0; j < D; ++j)
                            dot += bf16_value(q_g[j]) * bf16_value(krow[j]);
                        sscore[qr * BK + d] = dot * scale;
                    }
                    sycl::group_barrier(it.get_group());
                    if (qr < BQ && qi < S) {
                        // find tile max and sum, update online softmax
                        float tm = -1e30f;
                        for (int32_t t = 0; t < tn; ++t) {
                            float s = sscore[qr * BK + t];
                            tm = s > tm ? s : tm;
                        }
                        float mn = m > tm ? m : tm;
                        float alpha = sycl::exp(m - mn);
                        float sum = 0.0f;
                        float o = acc * alpha;
                        for (int32_t t = 0; t < tn; ++t) {
                            float p = sycl::exp(sscore[qr * BK + t] - mn);
                            sum += p;
                            o += p * bf16_value(sv[(size_t)t * D + d]);
                        }
                        m = mn;
                        l = l * alpha + sum;
                        acc = o;
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (valid && qr < BQ) {
                    out[(int64_t)qi * inner + head * D + d] = (bf16)(acc / l);
                }
            });
    });
}

// xuan launch_attn_dense_wmma entrypoint (dense, bf16, full-KV attention for
// rows [q_row_start, S); rows < q_row_start of out are preserved - the caller
// should copy them, this port writes only rows >= q_row_start).
int launch_attn_dense_wmma(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                           float scale, int32_t q_row_start, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D <= 0 || q_row_start >= S) return 0;
    const int32_t q_rows = S - q_row_start;
    if (D == 128) attn_dense_impl<128, 2, 32>(qkv, out, S, H, q_row_start, q_rows, scale, *q);
    else if (D == 64) attn_dense_impl<64, 4, 32>(qkv, out, S, H, q_row_start, q_rows, scale, *q);
    else return 1;
    return 0;
}

}  // namespace xuan_xpu
