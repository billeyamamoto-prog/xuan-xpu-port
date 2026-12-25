// Phase-12 Spark/Sol XPU module API (xuan_xpu_p12).  The implementation is
// in attn_spark_xpu.cpp (original, Apache-2.0).  Declared here so it can be
// compiled in its own translation unit (keeping the phase-5/6 ESIMD dense
// codegen untouched: including the Spark kernels in the same TU as p5/p6
// slowed the dense prologue ~4.7x - see XPU_PORT_PHASE12.md).
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
namespace xuan_xpu_p12 {
using f16 = sycl::half;
struct SparkWs;
SparkWs* spark_ws_create();
void spark_ws_destroy(SparkWs* w);
long long spark_ws_bytes(const SparkWs* w);
float* spark_ws_out32(SparkWs* w);   // [S_q, H*128] f32 output buffer
// allocate / free the full-sequence workspace (S_q=S, S_kv=S, H heads)
bool spark_ws_alloc(SparkWs& w, sycl::queue& qu, int32_t S_q, int32_t S_kv, int32_t H,
                    int32_t out_rows = 0);  // out_rows=0: S_q rows of out32 (chunked: R rows)
void spark_ws_free(SparkWs& w);
// stage 1 KV-side stats (k block means, centred means, k mean, v block sums):
// call once per layer after the KV pass.
void spark_kv_prepare(SparkWs& w, const f16* k, const f16* v, int32_t S_kv, int32_t H,
                      float scale, sycl::queue& qu);
// per Q-chunk: q block means, proxy, select+tail (per global q-block of the
// chunk) and the exact-block attention + tail merge for [q_row_start, +rows).
int spark_q_chunk(SparkWs& w, const f16* q, int32_t q_row_start, int32_t rows,
                  const f16* k, const f16* v, float topk_ratio, int32_t sink0,
                  int32_t sink1, bool include_tail, float scale, float out_scale,
                  sycl::queue& qu, bool cap_topk = true);
// full single call (stats+proxy+select+main) on f16 views [S, H*128]
int spark_run_views(SparkWs& w, const f16* q, const f16* k, const f16* v,
                    float topk_ratio, int32_t sink0, int32_t sink1,
                    bool include_tail, int32_t qb_diag_offset, float scale,
                    float out_scale, sycl::queue& qu, bool cap_topk = true);
}  // namespace xuan_xpu_p12
