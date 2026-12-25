// xuan → Intel XPU phase-12: Spark attention test/bench library (original, Apache-2.0).
//
// A small C ABI (ctypes) around the phase-12 Spark/Sol SYCL module
// (attn_spark_xpu.cpp) + an independent dense fp32 SYCL reference kernel for
// small S so the Python side can verify the Spark implementation without a
// torch reference of the same data.
//
//   const char* p12_last_error();
//   int  p12_attn_bf16(const void* qkv_bf16, void* out_bf16, int S, int H,
//                      float topk_ratio, int sink0, int sink1, int include_tail,
//                      int iters, double* out_ms, int warmup, int cap_topk);
//       - one call per test: allocate workspace for (S,H), run literal
//         xuan-Spark attention on the packed qkv [S,3*H*128] bf16 rows
//         (q at 0, k at inner, v at 2*inner), write out [S, inner] bf16.
//       - V is NOT pre-scaled (vscale=1) in this entry (tests at small S).
//   int  p12_dense_bf16(const void* qkv_bf16, void* out_bf16, int S, int H, int iters,
//                       double* out_ms, int warmup);
//       - independent exact fp32 softmax attention (naive, one WG per query
//         row, no block structure) on the same packed qkv layout -> the
//         "dense reference" for the correctness check.
//   int  p12_spark_f16v(const void* q_f16, const void* k_f16, const void* v_f16,
//                       void* out_f32, int S_q, int S_kv, int H,
//                       float topk_ratio, int sink0, int sink1, int include_tail,
//                       int qb_diag_offset, float out_scale, int iters, double* out_ms);
//       - Spark on arbitrary f16 views [S, H*128] (k/v padded to ceil64(S_kv)
//         with zeros by the caller), f32 output [S_q, H*128]; used for
//         chunked / vscale tests.
//   int  p12_dense_f16v(const void* q_f16, const void* k_f16, const void* v_f16,
//                       void* out_f32, int S_q, int S_kv, int H, int iters, double* out_ms);
//   void p12_mem_info(long long* out);   // [last spark ws bytes, ...]
//
// ONE handle/queue per process (single sycl::queue; the xe one-handle rule is
// respected: a single in-process queue opened once).
//
// SPDX-License-Identifier: Apache-2.0

#include "attn_spark_xpu.cpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using namespace xuan_xpu_p12;

static sycl::queue* g_q = nullptr;
static xuan_xpu_p12::SparkWs g_ws;
static char g_err[512] = "";

static sycl::queue& q12() {
    if (!g_q) {
        // in-order queue (same as the production p5/p10 queue): the spark
        // stages are separate kernel launches that depend on each other
        // (stats -> proxy -> select -> main); an out-of-order queue races
        // them (observed: wrong selection thresholds).
        g_q = new sycl::queue(sycl::gpu_selector_v, sycl::property::queue::in_order());
    }
    return *g_q;
}

// dense naive fp32 attention: one work-group (128 threads) per (h, q-row);
// each thread owns d; logits via SLM reduction.  For tests only (slow).
static void dense_naive_f16v(const f16* q, const f16* k, const f16* v, float* out,
                             int32_t S_q, int32_t S_kv, int32_t H, float scale, sycl::queue& qu) {
    const int32_t inner = H * kD;
    const int64_t total = (int64_t)S_q * H;
    const int32_t WG = 128;
    const int64_t per_wave = (int64_t)(kMaxWI / WG);
    const float scale_log2 = scale * kLog2E;
    for (int64_t r0 = 0; r0 < total; r0 += per_wave) {
        const int64_t rn = std::min(per_wave, total - r0);
        qu.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG), hd);
            hd.parallel_for<std::integral_constant<int, 32020>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)rn * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int64_t gi = r0 + (int64_t)it.get_group(0);
                    const int32_t qr = (int32_t)(gi / H), h = (int32_t)(gi % H);
                    const int32_t tid = (int32_t)it.get_local_id(0);
                    const int64_t hoff = (int64_t)h * kD;
                    const float qv = (float)q[(int64_t)qr * inner + hoff + tid];
                    float m_i = kInfNeg, l_i = 0.0f, o_i = 0.0f;
                    for (int32_t t = 0; t < S_kv; ++t) {
                        const float dot = qv * (float)k[(int64_t)t * inner + hoff + tid];
                        red[tid] = dot;
                        sycl::group_barrier(it.get_group());
                        for (int32_t s = WG / 2; s > 0; s >>= 1) {
                            if (tid < s) red[tid] += red[tid + s];
                            sycl::group_barrier(it.get_group());
                        }
                        const float sc = red[0] * scale_log2;
                        const float m_new = sycl::fmax(m_i, sc);
                        const float alpha = sycl::exp2(m_i - m_new);
                        const float p = sycl::exp2(sc - m_new);
                        o_i = o_i * alpha + p * (float)v[(int64_t)t * inner + hoff + tid];
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                        sycl::group_barrier(it.get_group());
                    }
                    out[(int64_t)qr * inner + hoff + tid] = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
                });
        });
    }
}

static double wall_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// qkv MUST be a device pointer (never a host pointer: xe GPU fault rule).
static void bf16qkv_to_f16(const xuan_xpu_p12::bf16* qkv, f16* q, f16* k, f16* v,
                           int32_t S, int32_t inner, int32_t Sp, sycl::queue& qu) {
    const int64_t nvec = (int64_t)S * inner / 8;
    const int64_t per = inner / 8;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 32021>>(sycl::range<1>((size_t)nvec), [=](sycl::id<1> id) {
            const int64_t i = (int64_t)id[0];
            const int64_t row = i / per, col = i % per;
            const int64_t base = row * 3 * inner + col * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q[i * 8 + j] = (f16)(float)qkv[base + j];
                k[i * 8 + j] = (f16)(float)qkv[base + inner + j];
                v[i * 8 + j] = (f16)(float)qkv[base + 2 * inner + j];
            }
        });
    });
    if (Sp > S) {
        const int64_t n = (int64_t)(Sp - S) * inner;
        qu.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 32022>>(sycl::range<1>((size_t)n), [=](sycl::id<1> id) {
                k[(int64_t)S * inner + id[0]] = (f16)0.0f;
                v[(int64_t)S * inner + id[0]] = (f16)0.0f;
            });
        });
    }
}


// ---------------------------------------------------------------------------
// Host<->device staging (xe/drm_gpusvm rule from XPU_PORT_PHASE10.md):
//   * kernels only ever receive DEVICE pointers;
//   * host->device copies go through a sycl::malloc_host pinned buffer
//     (a pageable host pointer passed to memcpy could be migrated and fault
//     later when the CPU touches it -> the phase-10 Oops);
//   * device->host copies write into a already-pinned host buffer (the
//     mirror: allocate host result via malloc_host, memcpy device->pinned,
//     memcpy pinned->python buffer on the CPU).
// grow-only staging; one queue (single handle per process).
// ---------------------------------------------------------------------------
struct P12Stage { void* buf = nullptr; int64_t cap = 0; sycl::queue* q = nullptr; };
static P12Stage g_stage;
static bool ensure_stage(sycl::queue& q, size_t bytes) {
    if (g_stage.q && g_stage.q != &q) return false;
    if (g_stage.cap >= (int64_t)bytes) return true;
    if (g_stage.buf) sycl::free(g_stage.buf, q);
    g_stage.buf = sycl::malloc_host(bytes, q);
    if (!g_stage.buf) { g_stage.cap = 0; return false; }
    g_stage.cap = (int64_t)bytes; g_stage.q = &q;
    return true;
}
// host -> device (pinned staging)
static bool h2d_stage(sycl::queue& q, void* dev, const void* host, size_t bytes) {
    if (!bytes) return true;
    if (!ensure_stage(q, bytes)) return false;
    memcpy(g_stage.buf, host, bytes);
    q.memcpy(dev, g_stage.buf, bytes).wait();
    return true;
}
// device -> host (pinned staging; the destination is a plain host buffer written by CPU memcpy)
static bool d2h_stage(sycl::queue& q, void* host, const void* dev, size_t bytes) {
    if (!bytes) return true;
    if (!ensure_stage(q, bytes)) return false;
    q.memcpy(g_stage.buf, dev, bytes).wait();
    memcpy(host, g_stage.buf, bytes);
    return true;
}
// grow-only device buffer for the incoming bf16 qkv (loaded via h2d_stage)
struct P12DevBuf { void* p = nullptr; int64_t cap = 0; };
static P12DevBuf g_dqkv, g_dout32;
static void* dev_buf(sycl::queue& q, P12DevBuf& b, size_t bytes) {
    if (b.cap >= (int64_t)bytes) return b.p;
    if (b.p) sycl::free(b.p, q);
    b.p = sycl::malloc_device(bytes, q);
    b.cap = b.p ? (int64_t)bytes : 0;
    return b.p;
}
}  // namespace

extern "C" const char* p12_last_error() { return g_err; }

extern "C" void p12_mem_info(long long* out) {
    if (out) out[0] = (long long)g_ws.bytes;
}

// Spark attention on a packed bf16 qkv [S, 3*H*128]; out [S, H*128] bf16.
// Returns iterations' median ms in *out_ms.
extern "C" int p12_attn_bf16(const void* qkv_bf16, void* out_bf16, int S, int H,
                             float topk_ratio, int sink0, int sink1, int include_tail,
                             int iters, double* out_ms, int warmup, int cap_topk) {
    if (S <= 0 || H <= 0 || S % 64 != 0) { snprintf(g_err, sizeof(g_err), "bad S/H (S multiple of 64 required for this entry)"); return 1; }
    sycl::queue& qu = q12();
    const int32_t inner = H * kD;
    const int32_t Sp = (S + kB - 1) / kB * kB;
    const int NQ = (S + kB - 1) / kB;
    if (NQ > kMaxBlocks) { snprintf(g_err, sizeof(g_err), "NK > %d", kMaxBlocks); return 2; }
    // persistent f16 views (own)
    static f16 *q16 = nullptr, *k16 = nullptr, *v16 = nullptr;
    static int32_t cap_S = 0, cap_H = 0;
    if (!q16 || cap_S < S || cap_H < H) {
        if (q16) { sycl::free(q16, qu); sycl::free(k16, qu); sycl::free(v16, qu); }
        q16 = sycl::malloc_device<f16>((size_t)S * inner, qu);
        k16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        v16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        cap_S = S; cap_H = H;
    }
    const size_t qkv_bytes = (size_t)S * 3 * inner * 2;
    auto* dqkv = (xuan_xpu_p12::bf16*)dev_buf(qu, g_dqkv, qkv_bytes);
    if (!dqkv || !h2d_stage(qu, dqkv, qkv_bf16, qkv_bytes)) { snprintf(g_err, sizeof(g_err), "qkv h2d failed"); return 4; }
    bf16qkv_to_f16(dqkv, q16, k16, v16, S, inner, Sp, qu);
    // reuse the workspace when the shape is unchanged (free+re-alloc on the
    // same queue hit UR_RESULT_ERROR_INVALID_MEM_OBJECT on repeated calls)
    if (g_ws.S_q != S || g_ws.S_kv != S || g_ws.H != H || !g_ws.out32) {
        if (!spark_ws_alloc(g_ws, qu, S, S, H)) { snprintf(g_err, sizeof(g_err), "ws alloc failed"); return 3; }
    }
    g_ws.q16 = q16; g_ws.k16 = k16; g_ws.v16 = v16;   // views point to persistent f16 buffers
    const float scale = 1.0f / std::sqrt((float)kD);
    auto run_once = [&]() {
        (void)spark_run_views(g_ws, q16, k16, v16, topk_ratio, sink0, sink1, include_tail != 0, 0,
                              scale, 1.0f, qu, cap_topk != 0);
    };
    for (int i = 0; i < warmup; ++i) run_once();
    qu.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        double t = wall_ms();
        run_once();
        qu.wait();
        ts.push_back(wall_ms() - t);
    }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts.empty() ? 0.0 : ts[ts.size() / 2];
    // convert out32 -> bf16 (device) then pinned d2h copy to the host out
    const int64_t n = (int64_t)S * inner;
    auto* dout = (xuan_xpu_p12::bf16*)dev_buf(qu, g_dout32, (size_t)n * 2);
    if (!dout) { snprintf(g_err, sizeof(g_err), "out buf alloc failed"); return 5; }
    const float* const src32 = g_ws.out32;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 32023>>(sycl::range<1>((size_t)(n / 8)), [=](sycl::id<1> id) {
            for (int j = 0; j < 8; ++j)
                dout[(int64_t)id[0] * 8 + j] = (xuan_xpu_p12::bf16)src32[(int64_t)id[0] * 8 + j];
        });
    });
    qu.wait();
    if (!d2h_stage(qu, out_bf16, dout, (size_t)n * 2)) { snprintf(g_err, sizeof(g_err), "out d2h failed"); return 6; }
    return 0;
}

// Dense fp32 reference on the same packed bf16 qkv; out [S, H*128] f32.
extern "C" int p12_dense_bf16(const void* qkv_bf16, void* out_f32, int S, int H,
                              int iters, double* out_ms, int warmup) {
    if (S <= 0 || H <= 0) { snprintf(g_err, sizeof(g_err), "bad S/H"); return 1; }
    sycl::queue& qu = q12();
    const int32_t inner = H * kD;
    const int32_t Sp = (S + kB - 1) / kB * kB;
    static f16 *q16 = nullptr, *k16 = nullptr, *v16 = nullptr;
    static int32_t cap_S = 0, cap_H = 0;
    if (!q16 || cap_S < S || cap_H < H) {
        if (q16) { sycl::free(q16, qu); sycl::free(k16, qu); sycl::free(v16, qu); }
        q16 = sycl::malloc_device<f16>((size_t)S * inner, qu);
        k16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        v16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        cap_S = S; cap_H = H;
    }
    static float* dout = nullptr; static int64_t dcap = 0;
    if (dcap < (int64_t)S * inner) { if (dout) sycl::free(dout, qu); dout = sycl::malloc_device<float>((size_t)S * inner, qu); dcap = (int64_t)S * inner; }
    const size_t qkv_bytes = (size_t)S * 3 * inner * 2;
    auto* dqkv = (xuan_xpu_p12::bf16*)dev_buf(qu, g_dqkv, qkv_bytes);
    if (!dqkv || !h2d_stage(qu, dqkv, qkv_bf16, qkv_bytes)) { snprintf(g_err, sizeof(g_err), "qkv h2d failed"); return 4; }
    bf16qkv_to_f16(dqkv, q16, k16, v16, S, inner, Sp, qu);
    const float scale = 1.0f / std::sqrt((float)kD);
    auto run_once = [&]() { dense_naive_f16v(q16, k16, v16, dout, S, S, H, scale, qu); };
    for (int i = 0; i < warmup; ++i) run_once();
    qu.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        double t = wall_ms(); run_once(); qu.wait(); ts.push_back(wall_ms() - t);
    }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts.empty() ? 0.0 : ts[ts.size() / 2];
    if (!d2h_stage(qu, out_f32, dout, (size_t)S * inner * 4)) { snprintf(g_err, sizeof(g_err), "dense d2h failed"); return 5; }
    return 0;
}

// Spark on arbitrary f16 views [S, H*128] (k/v padded to ceil64(S_kv) by the
// caller), f32 output [S_q, H*128]; out_scale multiplies the result.
extern "C" int p12_spark_f16v(const void* q_f16, const void* k_f16, const void* v_f16,
                              void* out_f32, int S_q, int S_kv, int H,
                              float topk_ratio, int sink0, int sink1, int include_tail,
                              int qb_diag_offset, float out_scale, int iters, double* out_ms,
                              int cap_topk) {
    sycl::queue& qu = q12();
    if (!spark_ws_alloc(g_ws, qu, S_q, S_kv, H)) { snprintf(g_err, sizeof(g_err), "ws alloc"); return 3; }
    const float scale = 1.0f / std::sqrt((float)kD);
    auto run_once = [&]() {
        (void)spark_run_views(g_ws, (const f16*)q_f16, (const f16*)k_f16, (const f16*)v_f16,
                              topk_ratio, sink0, sink1, include_tail != 0, qb_diag_offset,
                              scale, out_scale, qu, cap_topk != 0);
    };
    for (int i = 0; i < 2; ++i) run_once();
    qu.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) { double t = wall_ms(); run_once(); qu.wait(); ts.push_back(wall_ms() - t); }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts.empty() ? 0.0 : ts[ts.size() / 2];
    if (!d2h_stage(qu, out_f32, g_ws.out32, (size_t)S_q * H * kD * 4)) { snprintf(g_err, sizeof(g_err), "spark d2h failed"); return 5; }
    return 0;
}

// Dense fp32 reference over f16 views (k/v padded), f32 output.
extern "C" int p12_dense_f16v(const void* q_f16, const void* k_f16, const void* v_f16,
                              void* out_f32, int S_q, int S_kv, int H, int iters, double* out_ms) {
    sycl::queue& qu = q12();
    static float* dout = nullptr; static int64_t dcap = 0;
    if (dcap < (int64_t)S_q * H * kD) { if (dout) sycl::free(dout, qu); dout = sycl::malloc_device<float>((size_t)S_q * H * kD, qu); dcap = (int64_t)S_q * H * kD; }
    const float scale = 1.0f / std::sqrt((float)kD);
    auto run_once = [&]() { dense_naive_f16v((const f16*)q_f16, (const f16*)k_f16, (const f16*)v_f16, dout, S_q, S_kv, H, scale, qu); };
    for (int i = 0; i < 1; ++i) run_once();
    qu.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) { double t = wall_ms(); run_once(); qu.wait(); ts.push_back(wall_ms() - t); }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts.empty() ? 0.0 : ts[ts.size() / 2];
    if (!d2h_stage(qu, out_f32, dout, (size_t)S_q * H * kD * 4)) { snprintf(g_err, sizeof(g_err), "dense d2h failed"); return 5; }
    return 0;
}

// Debug: dump the selection tables (exact_cnt [H,NQ], sel [H,NQ], tail_ml [H,NQ,2])
// after a spark_run_views on the packed bf16 qkv (same args as p12_attn_bf16).
// Buffers are HOST pointers; copied through pinned staging.
extern "C" int p12_dump_sel(const void* qkv_bf16, int S, int H, float topk_ratio, int sink0,
                            int sink1, int include_tail, int cap_topk,
                            void* out_cnt, void* out_sel, void* out_tail_ml) {
    if (S <= 0 || H <= 0 || S % 64 != 0) { snprintf(g_err, sizeof(g_err), "bad S/H"); return 1; }
    sycl::queue& qu = q12();
    const int32_t inner = H * kD;
    const int32_t Sp = (S + kB - 1) / kB * kB;
    static f16 *q16 = nullptr, *k16 = nullptr, *v16 = nullptr;
    static int32_t cap_S = 0, cap_H = 0;
    if (!q16 || cap_S < S || cap_H < H) {
        if (q16) { sycl::free(q16, qu); sycl::free(k16, qu); sycl::free(v16, qu); }
        q16 = sycl::malloc_device<f16>((size_t)S * inner, qu);
        k16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        v16 = sycl::malloc_device<f16>((size_t)Sp * inner, qu);
        cap_S = S; cap_H = H;
    }
    const size_t qkv_bytes = (size_t)S * 3 * inner * 2;
    auto* dqkv = (xuan_xpu_p12::bf16*)dev_buf(qu, g_dqkv, qkv_bytes);
    if (!dqkv || !h2d_stage(qu, dqkv, qkv_bf16, qkv_bytes)) return 4;
    bf16qkv_to_f16(dqkv, q16, k16, v16, S, inner, Sp, qu);
    if (g_ws.S_q != S || g_ws.S_kv != S || g_ws.H != H || !g_ws.out32) {
        if (!spark_ws_alloc(g_ws, qu, S, S, H)) return 3;
    }
    const float scale = 1.0f / std::sqrt((float)kD);
    // inline stage-1/2 only
    xuan_xpu_p12::block_stats_f16(q16, g_ws.qm, nullptr, S, H, kD, false, qu);
    xuan_xpu_p12::block_stats_f16(k16, g_ws.km, nullptr, S, H, kD, false, qu);
    xuan_xpu_p12::block_stats_f16(v16, nullptr, g_ws.vsum, S, H, kD, true, qu);
    xuan_xpu_p12::k_head_mean_f16(k16, g_ws.kmean, S, H, kD, qu);
    xuan_xpu_p12::centre_kmeans(g_ws.km, g_ws.kmean, g_ws.kmc, H, g_ws.NK, qu);
    xuan_xpu_p12::proxy_scores(g_ws.qm, g_ws.kmc, g_ws.sblk, g_ws.NQ, g_ws.NK, H, scale * xuan_xpu_p12::kLog2E, qu);
    xuan_xpu_p12::select_and_tail(g_ws.sblk, g_ws.vsum, g_ws.exact_cnt, g_ws.tail_ml, g_ws.tail_o,
                                  g_ws.sel, H, g_ws.NQ, g_ws.NK, S, topk_ratio, sink0, sink1,
                                  include_tail != 0, 0, qu, cap_topk != 0);
    qu.wait();
    if (const char* f = getenv("P12_DUMP_STATS")) {
        const size_t nq = (size_t)H * g_ws.NQ * kD, nk = (size_t)H * g_ws.NK * kD;
        std::vector<float> buf(nq + nk + nk + (size_t)H * kD);
        d2h_stage(qu, buf.data(), g_ws.qm, nq * 4);
        d2h_stage(qu, buf.data() + nq, g_ws.km, nk * 4);
        d2h_stage(qu, buf.data() + nq + nk, g_ws.kmc, nk * 4);
        d2h_stage(qu, buf.data() + nq + 2 * nk, g_ws.kmean, (size_t)H * kD * 4);
        FILE* fp = fopen(f, "wb"); if (fp) { fwrite(buf.data(), 4, buf.size(), fp); fclose(fp); }
    }
    if (const char* f = getenv("P12_DUMP_TAILO")) {
        std::vector<float> ho((size_t)H * g_ws.NQ * kD);
        d2h_stage(qu, ho.data(), g_ws.tail_o, ho.size() * 4);
        FILE* fp = fopen(f, "wb"); if (fp) { fwrite(ho.data(), 4, ho.size(), fp); fclose(fp); }
    }
    if (const char* f = getenv("P12_DUMP_SBLK")) {
        std::vector<float> hs((size_t)H * g_ws.NQ * g_ws.NK);
        d2h_stage(qu, hs.data(), g_ws.sblk, hs.size() * 4);
        FILE* fp = fopen(f, "wb"); if (fp) { fwrite(hs.data(), 4, hs.size(), fp); fclose(fp); }
    }
    if (!d2h_stage(qu, out_cnt, g_ws.exact_cnt, (size_t)H * g_ws.NQ * 4)) return 5;
    if (!d2h_stage(qu, out_sel, g_ws.sel, (size_t)H * g_ws.NQ * 4)) return 5;
    if (!d2h_stage(qu, out_tail_ml, g_ws.tail_ml, (size_t)H * g_ws.NQ * 2 * 4)) return 5;
    return 0;
}
