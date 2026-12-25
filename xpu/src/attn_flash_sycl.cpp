// xuan → Intel XPU phase-3: dense bf16 attention v4 (SYCL, subgroup-blocked
// online-softmax kernel).
//
// Original implementation for xuan-xpu-port (Apache-2.0).  Numerical contract is
// the same as attn_dense_sycl.cpp (naive) / xuan's launch_attn_dense_wmma:
//   for each head h and query row q: o[q,h,:] = softmax_t(scale q.k^T) @ v,
//   Q/K/V packed in [S, 3*H*D] bf16 (Q at 0, K at inner, V at 2*inner),
//   output [S, H*D] bf16 contiguous, scale = 1/sqrt(D), no mask/causal,
//   f32 accumulation, bf16 in/out.
//
// Design (v4): one sub-group (32 lanes) per query row; lane l owns D/32 f32
// columns [l, l+32, l+64, ...].  For each KV block of BK=32 rows staged in SLM:
// s = reduce_add(q*k[t]) via sycl::reduce_over_group; p = exp(s - m);
// o_lane += p * v[t] (D/32 f32 axpy).  Per KV row the lane work is D/32 bf16
// mults + a shuffle reduce + one exp + D/32 fma.  At S=1024: 56 heads * 1024
// rows * 1024 kv = 58.7M row updates over ~2000 sub-groups -> ~29k steps each.
// (v1 naive per-(q,d) 50.5 ms; v3 70.9 ms; this has 8x less redundant ALU and
// coalesced SLM access.)
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cmath>
#include <cstdint>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;

template <int D>
static void attn_dense_v4_impl(const bf16* __restrict__ qkv, bf16* __restrict__ out,
                               int32_t S, int32_t H, int32_t q_row_start, int32_t q_rows,
                               float scale, sycl::queue& q) {
    constexpr int SG = 32;
    constexpr int NL = D / SG;       // f32 per lane (D=128 -> 4; D=64 -> 2)
    constexpr int BK = 32;           // KV tile rows staged in SLM
    constexpr int SGS = 2;           // sub-groups per work-group (64 threads)
    const int32_t inner = H * D;
    const int32_t n_rows = q_rows;
    const int32_t nqg = (n_rows + SGS - 1) / SGS;
    const int32_t n_groups = (int32_t)H * nqg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<bf16, 1> sk(sycl::range<1>(BK * D), h);
        sycl::local_accessor<bf16, 1> sv(sycl::range<1>(BK * D), h);
        h.parallel_for<std::integral_constant<int, 7971 + D>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)n_groups * SG * SGS), sycl::range<1>(SG * SGS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int32_t sg_id = (int32_t)it.get_local_id(0) / SG;
                const int32_t lane = (int32_t)it.get_local_id(0) % SG;
                const int32_t wg = (int32_t)it.get_group(0);
                const int32_t head = wg / nqg;
                const int32_t qg = wg % nqg;
                const int32_t qr = q_row_start + qg * SGS + sg_id;
                const bool valid = qr < S && head < H;
                float qv[NL], ov[NL];
                for (int i = 0; i < NL; ++i) {
                    const int32_t d = lane + i * SG;
                    qv[i] = valid ? (float)qkv[(int64_t)qr * 3 * inner + head * D + d] : 0.0f;
                    ov[i] = 0.0f;
                }
                float m = -1e30f, l = 0.0f;
                const int32_t koff = inner + head * D;
                const int32_t voff = 2 * inner + head * D;
                for (int32_t t0 = 0; t0 < S; t0 += BK) {
                    const int32_t tn = (t0 + BK <= S) ? BK : (S - t0);
                    for (int32_t i = (int32_t)it.get_local_id(0); i < BK * D; i += SG * SGS) {
                        const int32_t tt = i / D, dd = i % D;
                        if (tt < tn) {
                            const bf16* r = qkv + (int64_t)(t0 + tt) * 3 * inner;
                            sk[i] = r[koff + dd];
                            sv[i] = r[voff + dd];
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if (valid) {
                        for (int32_t t = 0; t < tn; ++t) {
                            const bf16* krow = &sk[t * D];
                            float dot = 0.0f;
                            for (int i = 0; i < NL; ++i)
                                dot += qv[i] * (float)krow[lane + i * SG];
                            dot = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
                            const float s = dot * scale;
                            if (s > m) {
                                const float alpha = sycl::exp(m - s);
                                l = l * alpha + 1.0f;
                                for (int i = 0; i < NL; ++i) ov[i] *= alpha;
                                m = s;
                                const bf16* vrow = &sv[t * D];
                                for (int i = 0; i < NL; ++i) ov[i] += (float)vrow[lane + i * SG];
                            } else {
                                const float p = sycl::exp(s - m);
                                l += p;
                                const bf16* vrow = &sv[t * D];
                                for (int i = 0; i < NL; ++i) ov[i] += p * (float)vrow[lane + i * SG];
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (valid) {
                    for (int i = 0; i < NL; ++i)
                        out[(int64_t)qr * inner + head * D + lane + i * SG] = (bf16)(ov[i] / l);
                }
            });
    });
}

int launch_attn_flash_wmma(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                           float scale, int32_t q_row_start, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D <= 0 || q_row_start >= S) return 0;
    const int32_t q_rows = S - q_row_start;
    if (D == 128) attn_dense_v4_impl<128>(qkv, out, S, H, q_row_start, q_rows, scale, *q);
    else if (D == 64) attn_dense_v4_impl<64>(qkv, out, S, H, q_row_start, q_rows, scale, *q);
    else return 1;
    return 0;
}

}  // namespace xuan_xpu
