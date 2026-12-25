// xuan → Intel XPU phase-10: long-sequence chunked DiT forward (S > 96K class).
//
// Original code for xuan-xpu-port (Apache-2.0).  Reads xuan's
// src/models/h3/h3_block.cpp (forward_body_chunked: KV pass 1 stats, KV pass 2
// quantised KV workspace, Q-chunk attention, chunked MLP), h3_modules.cpp
// (chunked FinalLayer projections, kMaxProjChunkTokens=16384) and
// src/kernels/attn_dense_wmma.hip (attn_kv_workspace / attn_q_chunk_workspace,
// qchunk launch) as the semantics/design contract; the kernels are our own
// SYCL/oneDNN code reused from phases 2-7 (xpu_i8_gemm.cpp, fused_prologue_esimd.cpp,
// adaln_xpu.cpp, attn_p7_bridge.cpp's dlopen'd omni sdp_fp16 sidecar).
//
// Why a separate library instead of p6_dit.cpp's full-tensor path: the full
// dense workspace (qkv [S,21504] bf16 + attn [S,7168] + fc1 [S,28672] + qi8
// [S,21504] + p7 f16 attention scratch 4x[S,inner] f16) needs ~22 GiB at
// S=149,184 — on top of 19.37 GB block weights + 1.6 GB cond weights that does
// not fit 32 GB.  The chunked path keeps only:
//   x            [S, 5376] bf16                       (persistent, 1.53 GiB @149k)
//   mod_row/final_mod_row/cos/sin/tvals/te/mod6       (small: ~60 MiB @149k)
//   KV workspace: K f16 [Sp,H,D] + V f16 [Sp,H,D]     (2 * S*7168*2 = 4.28 GiB @149k;
//                 Sp = ceil64(S) zero padded like the p7 bridge)
//   chunk buffers (row chunk R): qkv [R,21504] bf16, attn [R,7168] bf16,
//                 fc1 [R,28672] bf16, delta [R,5376] bf16, qi8 [R,21504] i8,
//                 qscale [R] f32, q_f16 [R,H,D] + out_f16 [R,H,D]
//   final-layer chunk buffers (row chunk R)
// Isolated per-chunk compute is bit-identical in contract to the dense path:
// same fused rmsnorm/mod/ConvRot prologue (on a row slice with mod_row slice),
// same oneDNN scaled int8 GEMM (M=R chunk -> cache entry per (R,K,N) shape),
// same QK RMSNorm+RoPE (rows slice with cos/sin slice), same fp16 sidecar
// attention kernel (q_len=R, kv_len=S), same gated residual (row slice),
// same chunked MLP (SwiGLU+ConvRot -> fc2), same chunked final layer
// (modulate->fp32 + 96/32-wide fp32 linear per chunk).
//
// Attention: the omni lgrf_sdp fp16 sidecar (sdp_fp16 / sdp_fp16_fast, owner
// venv artifact Apache-2.0; dlopen'd at runtime, not copied) takes
// Q [1,q_len,H,D] f16, K [1,kv_len,H,D] f16, V f16, out f16 and is invoked with
// q_len=R (the Q chunk) and kv_len=S (full sequence).  The sidecar's
// kv loop reads K/V in 64-row tiles masked by kv_len; K/V rows [S,Sp) are zero
// (same trick the p7 bridge uses for S%64 != 0).  V is pre-scaled by g_vscale
// (2^-3 default, P7_ATTN_F16_VSCALE) and the output scaled back, exactly like
// attn_p7_bridge.cpp so the fp16 SxV accumulator cannot overflow on late
// layers.  The sidecar's internal softmax scale is hard-coded 1/sqrt(128).
//
// C ABI (ctypes):
//   const char* p10_last_error();
//   const char* p10_omni_error();          // sidecar dlopen/dlsym error ("" ok)
//   int  p10_open(const char* ckpt, int nlayers, int with_top);
//   void p10_close(int h);
//   int  p10_reset(int h, int S, int M, int chunk_rows);
//   int  p10_upload(int h, const void* x_bf16, const int32_t* seg, int nseg,
//                   int M, const float* tvals, const float* cosf, const float* sinf);
//   int  p10_embed_batch(int h, int kind, const void* rows, int n_rows, void* out, double* ms);
//   int  p10_text_rope(int h, int n_text, const float* cosf, const float* sinf);
//   int  p10_forward(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows, int na,
//                    void* out_video_f32, void* out_audio_f32, double* ms);
//   int  p10_attn_bench(int h, double* ms, long long* bytes);   // optional micro-bench
//   void p10_mem_info(long long* out);                         // [weights, ws, total] allocated bytes
// ms[0] = 50 blocks ms, ms[1] = final layer ms, ms[2] = attention ms inside blocks,
// ms[3] = KV build ms, ms[4] = MLP ms.
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

// phase-6 DiT library as a TU (weights, Ctx, cond weights, helper kernels,
// Bf16Gemm, p6_refiner_block are static/anonymous inside it — we reuse them).
#define main p6_dit_main_unused
#include "p6_dit.cpp"
#undef main

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
// Phase-55 micro-optimizations (P11_ATTN_MICRO: bit 1 = qkv GEMM column skip
// via compact outputs + pure-copy scatters; bit 2 = default chunk 16384).
#include "p11_attn_micro.hpp"
// Phase-76: validated fused KV/MLP module (p73 tree: dit_perf_opt.cpp +
// dit_perf_opt.hpp + xpu_i8_gemm.cpp linked into libp10dit.so).  Additive and
// opt-in: P10_USE_FUSED_KV=1 / P10_USE_FUSED_MLP=1 (default OFF => the
// validated dense path below runs byte-identically).  The fused wrappers
// (launch_fused_kv_projection / launch_fused_mlp_swiglu) are the p73 warm
// best settings (P68_OPT_FAST/TILE, P71_OPT_PAR=1, warm-up) via env toggles.
#include "dit_perf_opt.hpp"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace p10 {

using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;

// ---------------------------------------------------------------------------
// Phase-76: p10 fused KV/MLP toggles (env, default OFF) + state.
//   P10_USE_FUSED_KV=1   -> p10_block KV pass uses launch_fused_kv_projection
//   P10_USE_FUSED_MLP=1  -> p10_block MLP pass uses launch_fused_mlp_swiglu
// Both 0/unset: the validated dense path is executed unchanged (bit-identical).
// On value differences vs the validated dense path inside p10_block (a
// fused-path parity failure) the fused toggle is fail-closed for the rest of
// the process (and, with fail_closed=true, the forward call returns -1).
// ---------------------------------------------------------------------------
static inline bool p10_env_on(const char* e) {
    return e && e[0] != 0 && e[0] != '0';
}
// True when the fused KV path is configured AND the validated dense path's
// KV pass for this chunk is NOT altered by P11_ATTN_MICRO bit 1 (the compact
// kvc/qc qkv-GEMM column skip).  With micro bit 1 on, the dense KV pass
// skips the Q columns (and gate_msa delta rows are not re-applied) while the
// fused KV wrapper always computes/records full q/k/v; the two compositions
// are NOT parity-equivalent, so fused KV is fail-closed (disabled, logged
// once) when micro bit 1 is set at the same time.
static bool g_fused_kv_micro_warned = false;
static bool g_fused_mlp_micro_warned = false;
static bool g_fused_state_ok = true;   // set false on a fused parity failure
static bool g_fused_abort = false;      // set true on a fused wrapper error (abort forward)

// BlockWeights (p5_dit_run.cpp, all device INT8 ConvRot + per-row f32 scales)
// -> DitLayerWeights view (no copy; the buffers are already resident from
// p6_open).  Carries the norm weights the fused wrappers require.
static inline xpu_dit_perf_opt::DitLayerWeights p10_layer_weights_view(const BlockWeights& bw) {
    using namespace xpu_dit_perf_opt;
    DitLayerWeights dlw;
    dlw.wqkv = {bw.wqkv, bw.wsqkv, kQkvCombined, kHidden};
    dlw.wo   = {bw.wo,   bw.wso,   kHidden, kInner};
    dlw.wfc1 = {bw.wfc1, bw.wsfc1, kFc1Combined, kHidden};
    dlw.wfc2 = {bw.wfc2, bw.wsfc2, kHidden, kFfn};
    dlw.n1 = bw.n1; dlw.n2 = bw.n2; dlw.qn = bw.qn; dlw.kn = bw.kn;
    return dlw;
}

// ---------------------------------------------------------------------------
// omni lgrf_sdp fp16 sidecar bridge (same sidecar as attn_p7_bridge.cpp)
// ---------------------------------------------------------------------------
using sdp_fn = void (*)(void*, void*, void*, void*, void*, int, int, int, int, void*);
struct Sidecar {
    void* h = nullptr;
    sdp_fn fp16 = nullptr, fp16_fast = nullptr;
    std::string err;
};
static Sidecar g_sc;
static const char* kSidecarPath =
    "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so";

static bool sidecar_load() {
    if (g_sc.h) return true;
    void* h = dlopen(kSidecarPath, RTLD_NOW | RTLD_LOCAL);
    if (!h) { g_sc.err = dlerror() ? dlerror() : "dlopen failed"; return false; }
    g_sc.fp16 = reinterpret_cast<sdp_fn>(dlsym(h, "sdp_fp16"));
    g_sc.fp16_fast = reinterpret_cast<sdp_fn>(dlsym(h, "sdp_fp16_fast"));
    if (!g_sc.fp16 || !g_sc.fp16_fast) { g_sc.err = "dlsym fp16 failed"; return false; }
    g_sc.h = h;
    return true;
}

// bf16 packed qkv rows [R, 3*inner] -> q_f16 [R,H,D] (q rows only), k_f16 rows
// written into the persistent K buffer at row offset r0, v_f16 (x vscale) into
// the persistent V buffer at r0.  Layout: rows are [row, head, d] (H*D inner).
static void gather_qkv_f16_rows(const bf16* __restrict__ qkv, f16* __restrict__ q,
                                f16* __restrict__ kbase, f16* __restrict__ vbase,
                                int64_t r0, int32_t R, int32_t S, int32_t Sp,
                                int32_t H, int32_t D, float vsc, sycl::queue& qu) {
    const int32_t inner = H * D;
    const int64_t per = inner / 8;
    const int64_t total = (int64_t)R * inner / 8;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9831>>(sycl::range<1>((size_t)total), [=](sycl::id<1> id) {
            const int64_t i = (int64_t)id[0];
            const int64_t row = i / per, col = i % per;
            const int64_t base = (row * 3 * inner) + col * 8;
            const int64_t outrow = r0 + row;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q[i * 8 + j] = (f16)(float)qkv[base + j];
                kbase[outrow * inner + col * 8 + j] = (f16)(float)qkv[base + inner + j];
                vbase[outrow * inner + col * 8 + j] = (f16)((float)qkv[base + 2 * inner + j] * vsc);
            }
        });
    });
}

static void zero_kv_rows(f16* __restrict__ kbase, f16* __restrict__ vbase,
                         int64_t r0, int64_t r1, int32_t inner, sycl::queue& qu) {
    if (r1 <= r0) return;
    const int64_t n = (r1 - r0) * inner;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9832>>(sycl::range<1>((size_t)n), [=](sycl::id<1> id) {
            kbase[r0 * inner + (int64_t)id[0]] = (f16)0.0f;
            vbase[r0 * inner + (int64_t)id[0]] = (f16)0.0f;
        });
    });
}

static void out_f16_to_bf16(const f16* __restrict__ src, bf16* __restrict__ dst, int64_t n, float osc,
                            sycl::queue& qu) {
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9833>>(sycl::range<1>((size_t)(n / 8)), [=](sycl::id<1> id) {
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[(int64_t)id[0] * 8 + j] = (bf16)((float)src[(int64_t)id[0] * 8 + j] * osc);
        });
    });
}

// ---------------------------------------------------------------------------
// Pinned-staging H2D: copy pageable host bytes into a sycl::malloc_host buffer
// first and memcpy from there (device <- pinned host).  Rationale: on this B70
// (kernel 7.0.0-43 + xe/drm_gpusvm) a user page fault on a page the GPU has
// migrated to VRAM (device-private pagemap PTE) can hit a GPF in
// drm_pagemap_zdd_destroy (see XPU_PORT_PHASE10.md).  syscl::memcpy from a raw
// pageable heap pointer is the only place in our code that hands host memory to
// the driver; staging through malloc_host (pinned, non-migratable) removes the
// possibility that the driver migrates the source pages.  grow-only buffer.
// ---------------------------------------------------------------------------
struct PinnedStage {
    void* buf = nullptr;
    int64_t cap = 0;
    sycl::queue* q = nullptr;
};
static PinnedStage g_stage;
static bool pinned_h2d(sycl::queue& q, void* dev, const void* host, size_t bytes) {
    if (bytes == 0) return true;
    if (g_stage.q && g_stage.q != &q) return false;
    if (g_stage.cap < (int64_t)bytes) {
        if (g_stage.buf) sycl::free(g_stage.buf, q);
        g_stage.buf = nullptr; g_stage.cap = 0;
        g_stage.buf = sycl::malloc_host((size_t)bytes, q);
        if (!g_stage.buf) return false;
        g_stage.cap = (int64_t)bytes; g_stage.q = &q;
    }
    memcpy(g_stage.buf, host, bytes);
    q.memcpy(dev, g_stage.buf, bytes).wait();
    return true;
}
static void pinned_h2d_free(sycl::queue& q) {
    if (g_stage.buf) { sycl::free(g_stage.buf, q); g_stage.buf = nullptr; g_stage.cap = 0; g_stage.q = nullptr; }
}

// ---------------------------------------------------------------------------
// Long-sequence context: extends the p6 context with the chunked workspace.
// One p6_open handle per process (xe driver rule: never open two libp6dit
// handles) — p10_open reuses the same p6_open so the caller must only use p10
// in a process (or keep a single handle).
// ---------------------------------------------------------------------------
struct P10Ws {
    int64_t S = 0, M = 0, R = 0;      // sequence, unique-t count, row chunk
    // persistent row state
    bf16* x = nullptr;                // [S, hidden]
    int32_t* mod_row = nullptr;       // [S]
    int32_t* final_mod_row = nullptr; // [S]
    float *cosf = nullptr, *sinf = nullptr;  // [S, 48]
    float* tvals = nullptr;           // [M]
    float* te = nullptr;              // [M, 8]
    bf16* mod6[6] = {nullptr};        // [M*3, hidden]
    float* raw_adaln = nullptr;       // [M*3, 6*hidden]
    // persistent KV (f16, padded to Sp rows)
    f16 *kf = nullptr, *vf = nullptr; // [Sp, inner]
    int64_t Sp = 0;
    // chunk buffers (R rows)
    bf16* qkv = nullptr;              // [R, 3*inner]
    bf16* attn = nullptr;             // [R, inner]
    bf16* fc1 = nullptr;              // [R, 2*ffn]
    bf16* delta = nullptr;            // [R, hidden]
    int8_t* qi8 = nullptr;            // [R, 21504]
    float* qscale = nullptr;          // [R]
    f16 *qf = nullptr, *of = nullptr; // [R, inner]
    // P11_ATTN_MICRO bit 1 (value 1): compact qkv-GEMM outputs for the column
    // skip. kvc = [R, 2*INNER] (K,V cols, weights rows [INNER,3*INNER)),
    // qc = [R, INNER] (Q cols, weights rows [0,INNER)); scatters place them
    // into the strided qkv layout so rope/gather are untouched. Allocated
    // only when the flag is set at reset; on alloc failure micro is disabled
    // for the process (fail-closed) and the full-GEMM path runs.
    bf16 *kvc = nullptr;              // [R, 2*INNER] bf16 (micro only)
    bf16 *qc = nullptr;               // [R, INNER] bf16 (micro only)
    float* alpha = nullptr;           // [H*D] f32 ones (sidecar normAlpha)
    int64_t alloc_bytes = 0;
};

// ---------------------------------------------------------------------------
// Phase-76: validated dense KV-pass / MLP-pass sequences as standalone helpers
// (identical to the validated p10_block loops; used by the parity gate to
// materialise the dense reference result into scratch buffers resp. the state
// buffers).  Never called on the default (toggles off) path.
// ---------------------------------------------------------------------------
static void p10_dense_kv_pass(const BlockWeights& bw, P10Ws& w, sycl::queue& q, float vscale,
                              f16* dk, f16* dv, bool micro_ok) {
    const int64_t S = w.S, R = w.R;
    const char* impl = nullptr;
    bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1];
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n1, shift_msa, scale_msa,
                                                  w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
        if (micro_ok) {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv + (int64_t)INNER * HIDDEN, w.qscale,
                             bw.wsqkv + INNER, 0, nullptr, nullptr, w.kvc, rows, HIDDEN, 2 * INNER, &q, &impl);
            p11micro::expand_kv(q, w.kvc, w.qkv, rows, INNER);
        } else {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, rows, HIDDEN, 21504, &q, &impl);
        }
        // PHASE79 diagnostic (P10_FUSED_KV_DIAG=<dir>; default OFF): dump the
        // dense prologue quant rows + qkv GEMM rows (pre-rope, chunk 0) and
        // the post-rope qkv so the fused intermediates can be compared.
        const char* ddir0 = std::getenv("P10_FUSED_KV_DIAG");
        if (ddir0 && ddir0[0] && r0 == 0) {
            std::vector<int8_t> hq((size_t)rows * HIDDEN);
            std::vector<float> hs((size_t)rows);
            std::vector<uint16_t> hb((size_t)rows * 3 * INNER);
            q.memcpy(hq.data(), w.qi8, hq.size()).wait();
            q.memcpy(hs.data(), w.qscale, hs.size() * 4).wait();
            q.memcpy(hb.data(), w.qkv, hb.size() * 2).wait();
            char fn[1200];
            std::snprintf(fn, sizeof(fn), "%s/dense_prologue_qi8_rows%lld.bin", ddir0, (long long)rows);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hq.data(), 1, hq.size(), f); std::fclose(f); }
            std::snprintf(fn, sizeof(fn), "%s/dense_prologue_qscale.bin", ddir0);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hs.data(), 4, hs.size(), f); std::fclose(f); }
            std::snprintf(fn, sizeof(fn), "%s/dense_qkv_gemm_rows%lld.bf16", ddir0, (long long)rows);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hb.data(), 2, hb.size(), f); std::fclose(f); }
        }
        launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf + r0 * 48, w.sinf + r0 * 48,
                                       rows, HEADS, HDIM, ROT_DIM, EPS, q);
        if (ddir0 && ddir0[0] && r0 == 0) {
            std::vector<uint16_t> hb((size_t)rows * 3 * INNER);
            q.memcpy(hb.data(), w.qkv, hb.size() * 2).wait();
            char fn[1200];
            std::snprintf(fn, sizeof(fn), "%s/dense_qkv_postrope_rows%lld.bf16", ddir0, (long long)rows);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hb.data(), 2, hb.size(), f); std::fclose(f); }
        }
        gather_qkv_f16_rows(w.qkv, w.qf, dk, dv, r0, (int32_t)rows, (int32_t)S, (int32_t)w.Sp,
                            HEADS, HDIM, vscale, q);
    }
    zero_kv_rows(dk, dv, S, w.Sp, INNER, q);
    q.wait();
}
static void p10_dense_mlp_pass(const BlockWeights& bw, P10Ws& w, sycl::queue& q, bf16* delta_out) {
    const int64_t S = w.S, R = w.R;
    const char* impl = nullptr;
    bf16* shift_mlp = w.mod6[3]; bf16* scale_mlp = w.mod6[4];
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n2, shift_mlp, scale_mlp,
                                                  w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
        xpu_i8_gemm_bf16(w.qi8, bw.wfc1, w.qscale, bw.wsfc1, 0, nullptr, nullptr, w.fc1, rows, HIDDEN, 28672, &q, &impl);
        launch_swiglu_convrot_chunked(w.fc1, w.qi8, w.qscale, rows, FFN, q);
        xpu_i8_gemm_bf16(w.qi8, bw.wfc2, w.qscale, bw.wsfc2, 0, nullptr, nullptr, delta_out + r0 * HIDDEN, rows, FFN, HIDDEN, &q, &impl);
    }
    q.wait();
}
// Phase-76 parity gate metric (p73-harness style): relL2 / maxabs of fused a
// vs validated dense b over n 16-bit words, dtype 0 = f16, 1 = bf16, plus
// non-finite counts and mismatch count.  The p73-validated fused wrappers are
// NOT bit-identical to the dense path (compact prologue double vs float
// RMSNorm sum: relL2 ~2.9e-3 level); gate tolerance 3e-3 (p73 harness gate).
struct P10Cmp { double relL2 = 0.0, maxabs = 0.0; int64_t nonfinite_a = 0, nonfinite_b = 0, mismatch = 0, n = 0; };
static P10Cmp p10_buf_relL2(sycl::queue& q, const void* a, const void* b, size_t n, int dtype) {
    P10Cmp r{}; r.n = (int64_t)n;
    std::vector<unsigned char> ha(n * 2), hb(n * 2);
    q.memcpy(ha.data(), a, ha.size()).wait();
    q.memcpy(hb.data(), b, hb.size()).wait();
    auto conv = [&](uint16_t u) -> float {
        // dtype 1 = bf16 word: f32 = bits<<16 (exact).  dtype 0 = f16 word:
        // decode via the hardware-independent bit formula (no half(float)
        // value conversion, which would treat the word as an integer value).
        if (dtype == 1) { uint32_t x = (uint32_t)u << 16; float f; std::memcpy(&f, &x, 4); return f; }
        const uint32_t sign = (uint32_t)(u & 0x8000) << 16;
        const uint32_t exp = (u >> 10) & 0x1fu;
        const uint32_t man = u & 0x3ffu;
        if (exp == 0) {
            const float f = std::ldexp((float)man, -24);   // subnormal / zero
            return sign ? -f : f;
        }
        if (exp == 0x1fu) { uint32_t x = sign | 0x7f800000u | (man << 13); float f; std::memcpy(&f, &x, 4); return f; }
        uint32_t bits = sign | ((exp + 112u) << 23) | (man << 13);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        uint16_t ua, ub; std::memcpy(&ua, ha.data() + i * 2, 2); std::memcpy(&ub, hb.data() + i * 2, 2);
        if (ua != ub) ++r.mismatch;
        if ((ua & 0x7c00) == 0x7c00) ++r.nonfinite_a;
        if ((ub & 0x7c00) == 0x7c00) ++r.nonfinite_b;
        const float fa = conv(ua), fb = conv(ub);
        const double d = (double)fa - (double)fb;
        num += d * d; den += (double)fb * (double)fb;
        const double ad = d < 0 ? -d : d; if (ad > r.maxabs) r.maxabs = ad;
    }
    r.relL2 = den > 0.0 ? std::sqrt(num / den) : 0.0;
    return r;
}
// Phase-76: materialise the validated dense KV result into the state buffers
// (used only when the fused parity gate fails: revert + disable fused).
static void p10_dense_kv_materialize(const BlockWeights& bw, P10Ws& w, sycl::queue& q, float vscale, bool micro_ok) {
    const int64_t S = w.S, R = w.R;
    const char* impl = nullptr;
    bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1];
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n1, shift_msa, scale_msa,
                                                  w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
        if (micro_ok) {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv + (int64_t)INNER * HIDDEN, w.qscale,
                             bw.wsqkv + INNER, 0, nullptr, nullptr, w.kvc, rows, HIDDEN, 2 * INNER, &q, &impl);
            p11micro::expand_kv(q, w.kvc, w.qkv, rows, INNER);
        } else {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, rows, HIDDEN, 21504, &q, &impl);
        }
        launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf + r0 * 48, w.sinf + r0 * 48,
                                       rows, HEADS, HDIM, ROT_DIM, EPS, q);
        gather_qkv_f16_rows(w.qkv, w.qf, w.kf, w.vf, r0, (int32_t)rows, (int32_t)S, (int32_t)w.Sp,
                            HEADS, HDIM, vscale, q);
    }
    zero_kv_rows(w.kf, w.vf, S, w.Sp, INNER, q);
    q.wait();
}
// Phase-76: KV parity gate.  Fused kf/vf rows [0,S) vs validated dense rows
// (scratch dk/dv); p73 harness tolerance relL2 <= 3e-3 (fused KV is not
// bit-identical to dense; compact prologue rounding).  Returns true on PASS;
// on FAIL the validated dense result is re-materialised into kf/vf and the
// caller disables the fused toggle for the process.
static bool p10_fused_kv_gate(const BlockWeights& bw, const P10Ws& w, P10Ws& wm, sycl::queue& q, float vscale, bool micro_ok) {
    const int64_t S = w.S;
    f16 *dk = dmalloc<f16>(q, (size_t)w.Sp * INNER);
    f16 *dv = dmalloc<f16>(q, (size_t)w.Sp * INNER);
    if (!dk || !dv) { if (dk) sycl::free(dk, q); if (dv) sycl::free(dv, q); return true; }  // no gate possible
    p10_dense_kv_pass(bw, wm, q, vscale, dk, dv, micro_ok);
    const P10Cmp ck = p10_buf_relL2(q, w.kf, dk, (size_t)S * INNER, 0);
    const P10Cmp cv = p10_buf_relL2(q, w.vf, dv, (size_t)S * INNER, 0);
    int64_t padm = 0;
    if (w.Sp > S) { const P10Cmp cp = p10_buf_relL2(q, w.kf + S * INNER, dk + S * INNER, (size_t)(w.Sp - S) * INNER, 0); padm = cp.mismatch; }
    // PHASE79 diagnostic (P10_FUSED_KV_DIAG=<dir>; default OFF): dump the
    // validated dense reference dk/dv (in-process, host memcpy) so the fused
    // intermediate dump from dit_perf_opt.cpp can be compared offline.
    if (const char* ddir = std::getenv("P10_FUSED_KV_DIAG"); ddir && ddir[0]) {
        const size_t n = (size_t)S * INNER;
        std::vector<uint16_t> hk(n), hv(n);
        q.memcpy(hk.data(), dk, n * 2).wait();
        q.memcpy(hv.data(), dv, n * 2).wait();
        char fn[1200];
        std::snprintf(fn, sizeof(fn), "%s/dense_k_f16_rows%lld.bin", ddir, (long long)S);
        if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hk.data(), 2, n, f); std::fclose(f); }
        std::snprintf(fn, sizeof(fn), "%s/dense_v_f16_rows%lld.bin", ddir, (long long)S);
        if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hv.data(), 2, n, f); std::fclose(f); }
        std::fprintf(stderr, "[p10][kv-diag] dumped dense reference k/v rows=%lld -> %s\n", (long long)S, ddir);
    }
    sycl::free(dk, q); sycl::free(dv, q);
    const double gate = 3e-3;
    const bool ok = ck.relL2 <= gate && cv.relL2 <= gate && ck.nonfinite_a == 0 && ck.nonfinite_b == 0 &&
                    cv.nonfinite_a == 0 && cv.nonfinite_b == 0 && padm == 0 && ck.n == S * INNER;
    std::fprintf(stderr, "[p10][fused-kv-gate] %s k_relL2=%.6e k_maxabs=%.6e k_mismatch=%lld k_nonfinite=%lld/%lld "
                 "v_relL2=%.6e v_maxabs=%.6e v_mismatch=%lld v_nonfinite=%lld/%lld pad_mismatch=%lld n=%lld\n",
                 ok ? "PASS" : "FAIL", ck.relL2, ck.maxabs, (long long)ck.mismatch, (long long)ck.nonfinite_a,
                 (long long)ck.nonfinite_b, cv.relL2, cv.maxabs, (long long)cv.mismatch,
                 (long long)cv.nonfinite_a, (long long)cv.nonfinite_b, (long long)padm, (long long)(S * INNER));
    if (!ok) p10_dense_kv_materialize(bw, wm, q, vscale, micro_ok);
    return ok;
}
// Fail-closed state for the micro path: set once per process at p10_reset
// (single-handle-per-process rule makes the global safe — same pattern as
// g_stage). False = the flag-1 GEMM column skip must not run.
static bool g_micro_ok = false;

static inline int64_t p10_chunk_default(int64_t S) {
    // xuan: kLongSeqAttnChunkRows = 16384, mlp chunk 16384 (S > 84000).
    // We use one row chunk size for attention and MLP (simpler workspace);
    // 8192 keeps chunk buffers ~0.66 GiB and oneDNN primitive per shape ~
    // one extra entry per GEMM (M=R), cache hit for all 50 layers.
    // P11_ATTN_MICRO bit 2 (value 2): default 16384 (xuan's own chunk rows) —
    // 3 sidecar calls/layer instead of 5 (fewer full-K/V DRAM re-reads).
    // Chunk invariance is bit-identical (measured, Phase 11: 4096 vs 8192);
    // an explicit chunk_rows from the caller still wins in p10_reset.
    if (p11micro::micro_flags() & p11micro::kMicroChunk16384) return 16384;
    (void)S;
    return 8192;
}

static void p10_ws_free(P10Ws& w, sycl::queue& q);
static bool p10_ws_alloc(P10Ws& w, sycl::queue& q, int64_t S, int64_t M, int64_t R) {
    w.S = S; w.M = M; w.R = R;
    w.Sp = (S + 63) / 64 * 64;
    w.alloc_bytes = 0;
    // ALL allocations are given in BYTES (the previous revision passed byte sizes as
    // element counts to dmalloc<T>, making the bf16/f16 buffers 2x and the f32
    // buffers 4x too large -> 225 MiB instead of 116 MiB at S=884/R=512 and ~14 GiB
    // instead of ~7 GiB at S=149k).  da<T>(bytes) = dmalloc<T>(bytes / sizeof(T)).
    auto A = [&](size_t bytes) { w.alloc_bytes += (int64_t)bytes; return bytes; };
    auto da = [&](auto tag, size_t bytes) {
        using T = decltype(tag);
        return dmalloc<T>(q, A(bytes) / sizeof(T));
    };
    w.x = da(bf16{}, (size_t)S * HIDDEN * 2);
    w.mod_row = da(int32_t{}, (size_t)S * 4);
    w.final_mod_row = da(int32_t{}, (size_t)S * 4);
    w.cosf = da(float{}, (size_t)S * 48 * 4);
    w.sinf = da(float{}, (size_t)S * 48 * 4);
    w.tvals = da(float{}, (size_t)M * 4);
    w.te = da(float{}, (size_t)M * 8 * 4);
    for (int i = 0; i < 6; ++i) w.mod6[i] = da(bf16{}, (size_t)M * 3 * HIDDEN * 2);
    w.raw_adaln = da(float{}, (size_t)M * 3 * ADALN_N * 4);
    w.kf = da(f16{}, (size_t)w.Sp * INNER * 2);
    w.vf = da(f16{}, (size_t)w.Sp * INNER * 2);
    w.qkv = da(bf16{}, (size_t)R * 3 * INNER * 2);
    w.attn = da(bf16{}, (size_t)R * INNER * 2);
    w.fc1 = da(bf16{}, (size_t)R * 2 * FFN * 2);
    w.delta = da(bf16{}, (size_t)R * HIDDEN * 2);
    w.qi8 = da(int8_t{}, (size_t)R * 21504);
    w.qscale = da(float{}, (size_t)R * 4);
    w.qf = da(f16{}, (size_t)R * INNER * 2);
    w.of = da(f16{}, (size_t)R * INNER * 2);
    w.alpha = da(float{}, (size_t)INNER * 4);
    if (w.alpha) q.fill(w.alpha, 1.0f, (size_t)INNER);
    // P11_ATTN_MICRO bit 1: compact qkv-GEMM outputs. Fail-closed: an alloc
    // failure only disables the micro path (g_micro_ok = false) — the reset
    // still succeeds with the full-GEMM layout.
    g_micro_ok = false;
    if (p11micro::micro_flags() & p11micro::kMicroGemmSkip) {
        w.kvc = da(bf16{}, (size_t)R * 2 * INNER * 2);
        w.qc = da(bf16{}, (size_t)R * INNER * 2);
        g_micro_ok = (w.kvc && w.qc);
        if (g_micro_ok) {
            // One-time zero of qkv: under the column skip the Q columns are
            // not written by the KV-pass GEMM, so the very first chunk would
            // rope uninitialized bytes (harmless but unclean — the values are
            // provably dead). ~0.6 ms once per reset.
            q.memset(w.qkv, 0, (size_t)R * 3 * INNER * 2).wait();
        }
    }
    bool ok = w.x && w.mod_row && w.final_mod_row && w.cosf && w.sinf && w.tvals && w.te &&
              w.kf && w.vf && w.qkv && w.attn && w.fc1 && w.delta && w.qi8 && w.qscale &&
              w.qf && w.of && w.alpha && w.raw_adaln;
    for (int i = 0; i < 6; ++i) ok = ok && w.mod6[i];
    if (!ok) { p10_ws_free(w, q); return false; }
    if (!w.x || !w.mod_row || !w.final_mod_row || !w.cosf || !w.sinf || !w.tvals || !w.te ||
        !w.kf || !w.vf || !w.qkv || !w.attn || !w.fc1 || !w.delta || !w.qi8 || !w.qscale ||
        !w.qf || !w.of || !w.alpha) return false;
    for (int i = 0; i < 6; ++i) if (!w.mod6[i]) return false;
    if (!w.raw_adaln) return false;
    return true;
}

static void p10_ws_free(P10Ws& w, sycl::queue& q) {
    auto f = [&](auto* p) { if (p) sycl::free(p, q); };
    f(w.x); f(w.mod_row); f(w.final_mod_row); f(w.cosf); f(w.sinf); f(w.tvals); f(w.te);
    for (int i = 0; i < 6; ++i) f(w.mod6[i]);
    f(w.raw_adaln); f(w.kf); f(w.vf); f(w.qkv); f(w.attn); f(w.fc1); f(w.delta);
    f(w.qi8); f(w.qscale); f(w.qf); f(w.of); f(w.alpha);
    f(w.kvc); f(w.qc);
    g_micro_ok = false;
    w = P10Ws{};
}

// ---------------------------------------------------------------------------
// Chunked block: exact contract of run_block() (p5_dit_run.cpp) but over row
// slices, keeping only x [S,hidden] + KV f16 resident.
//
//   KV pass: for each chunk [r0, r1): prologue norm1+mod+ConvRot -> qi8[x slice]
//            -> oneDNN qkv GEMM [R,21504] -> qk rmsnorm+rope on the chunk rows
//            -> gather K / V rows into the f16 KV buffers (V pre-scaled).
//            (xuan chunked: two KV passes for int8/FP8 quantised KV; our fp16
//             sidecar needs plain f16 KV so a single pass suffices — the
//             Q part of this pass is computed and discarded; it is 1/3 of the
//             qkv GEMM cost, same as xuan's pass 1.)
//   Q pass:   for each chunk: prologue norm1+mod+ConvRot -> qi8 -> qkv GEMM ->
//            qk rmsnorm+rope -> gather Q rows to qf -> sidecar sdp_fp16(q_len=R,
//            kv_len=S) -> out f16 -> bf16 -> out-proj ConvRot -> oneDNN wo GEMM
//            -> gated residual 1 (row slice).
//   MLP:      for each chunk: prologue norm2+mod+ConvRot -> qi8 -> fc1 GEMM ->
//            swiglu+ConvRot -> fc2 GEMM -> gated residual 2 (row slice).
// Attention tail/head: sdp_fp16 writes only rows < q_len (mask), so qf/of are
// R-row buffers; the out-proj GEMM M=R.
// ---------------------------------------------------------------------------
struct P10Times {
    double attn_kv_ms = 0, attn_q_ms = 0, mlp_ms = 0, out_ms = 0, prologue_ms = 0;
};
static P10Times g_times;

static void p10_block(const P6Ctx& x, const BlockWeights& bw, P10Ws& w, sycl::queue& q,
                      int variant, float vscale, P10Times* tm, int stop_stage = 0,
                      int dbg_layer = -1, const char* dbg_dir = nullptr) {
    // Optional debug dumps (P10_DUMP_ATTN=dir, P10_DUMP_QKVROPE=dir) of the
    // first chunk of layer dbg_layer: attn output [rows,inner] / qkv after rope
    // [rows,3*inner] bf16 -> compare with dense p6_stage_block dumps.
    const char* dump_attn = getenv("P10_DUMP_ATTN");
    const char* dump_qkv = getenv("P10_DUMP_QKVROPE");
    const int64_t S = w.S, R = w.R;
    const float attn_scale = 1.0f / std::sqrt((float)HDIM);
    const float osc = 1.0f / vscale;
    const char* impl = nullptr;
    adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
    adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
    bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1]; bf16* gate_msa = w.mod6[2];
    bf16* shift_mlp = w.mod6[3]; bf16* scale_mlp = w.mod6[4]; bf16* gate_mlp = w.mod6[5];
    sdp_fn fn = variant ? g_sc.fp16_fast : g_sc.fp16;

    // ---- Phase-76 fused toggles (default OFF => validated dense path) ------
    // P10_USE_FUSED_KV / P10_USE_FUSED_MLP are read per forward call (env).
    // fused KV requires: micro bit 1 OFF (g_micro_ok == false; the compact-kvc
    // dense path is not parity-equivalent to the fused full-q/k/v wrapper) and
    // the parity gate state OK.  Otherwise the validated dense path runs.
    const bool want_fused_kv = p10_env_on(std::getenv("P10_USE_FUSED_KV"));
    const bool want_fused_mlp = p10_env_on(std::getenv("P10_USE_FUSED_MLP"));
    bool fused_kv = want_fused_kv && !g_micro_ok && g_fused_state_ok;
    bool fused_mlp = want_fused_mlp && g_fused_state_ok;
    if (want_fused_mlp && g_micro_ok && !g_fused_mlp_micro_warned) {
        g_fused_mlp_micro_warned = true;
        std::fprintf(stderr, "[p10] P10_USE_FUSED_MLP=1 with P11_ATTN_MICRO bit1 on: fused MLP runs (it does "
                             "not depend on qkv columns); parity vs the validated path is checked per chunk\n");
    }
    if (want_fused_kv && g_micro_ok && !g_fused_kv_micro_warned) {
        g_fused_kv_micro_warned = true;
        std::fprintf(stderr, "[p10] P10_USE_FUSED_KV=1 with P11_ATTN_MICRO bit1 on: fused KV DISABLED "
                             "(fail-closed: micro compact-kvc dense path is not parity-equivalent); dense path.\n");
        fused_kv = false;
    }
    if ((want_fused_kv || want_fused_mlp) && !g_fused_state_ok) {
        std::fprintf(stderr, "[p10] fused KV/MLP disabled for this process after a parity failure\n");
    }
    // PHASE78 Option A (item 272): the fused MLP fc1 GEMM output dtype must
    // match the validated dense p10 MLP (p10_dense_mlp_pass uses
    // xpu_i8_gemm_bf16 -> bf16 fc1 intermediate).  The Phase 67 fused default
    // f32_fc1_output=true kept fc1 f32 (no intermediate bf16 rounding) and was
    // the root cause of the Phase 77 MLP delta parity failure (6.13e-3 vs the
    // dense bf16 fc1 reference; a pure GEMM dtype mismatch, unrelated to
    // ConvRot/RoPE).  Option A: run the fused MLP with f32_fc1_output=false
    // (bf16 fc1 output, xpu_i8_gemm_bf16 + the bf16-input epilogue).
    // P10_FUSED_FC1_F32=1 restores the old p67 f32 fc1 path for A/B only.
    // The validated dense p10 path (default-off toggles) is NOT changed.
    const bool fused_fc1_f32 = [&] {
        const char* e = std::getenv("P10_FUSED_FC1_F32");
        return e && e[0] != 0 && e[0] != '0';
    }();
    const xpu_dit_perf_opt::DitPerfOptConfig fcfg = [&] {
        xpu_dit_perf_opt::DitPerfOptConfig c;
        c.use_fused_kv = true; c.use_fused_mlp = true;   // toggles are decided here
        c.use_fused_final = false; c.weight_resident = false;
        c.use_xmx_gemm = true;
        c.f32_fc1_output = fused_fc1_f32;   // PHASE78 Option A: default false = bf16 fc1 (dense parity)
        c.fail_closed = true;
        return c;
    }();
    std::fprintf(stderr, "[p10][fused-config] f32_fc1_output=%d (P10_FUSED_FC1_F32=%d; Option A default bf16 fc1)\n",
                 (int)fcfg.f32_fc1_output, (int)fused_fc1_f32);

    // ---- KV pass -----------------------------------------------------------
    double t0 = now_ms();
    if (fused_kv) {
        // Phase-76: validated fused KV projection wrapper (p73: P69_KV_SLM_CAP
        // =65536, P68_OPT_TILE=1, P71_OPT_PAR=1, P68_OPT_WARMUP=1 => rt=32,
        // 2 tiles at R=64; prologue 8192 WI / 65,536 B SLM, RoPE 57,344 WI).
        // Writes K/V rows [r0,r0+rows) into the persistent kf/vf (pre-scaled V)
        // and Q rows to the q_out scratch (discarded: the Q pass re-computes
        // Q exactly like the validated dense path: the KV pass's qf is never
        // read before the Q pass overwrites it).
        const xpu_dit_perf_opt::DitLayerWeights dlw = p10_layer_weights_view(bw);
        for (int64_t r0 = 0; r0 < S; r0 += R) {
            const int64_t rows = std::min(R, S - r0);
            xpu_dit_perf_opt::FusedKvResult kvr;
            const bool ok = xpu_dit_perf_opt::launch_fused_kv_projection(
                q, w.x + r0 * HIDDEN, dlw, shift_msa, scale_msa, w.mod_row,
                w.cosf + r0 * 48, w.sinf + r0 * 48,
                w.qf, w.kf, w.vf,
                (int32_t)rows, (int32_t)S, (int32_t)w.Sp, (int32_t)r0, vscale, fcfg, &kvr);
            if (!ok) {
                // fail-closed: stop the block/forward (no partial state use).
                std::fprintf(stderr, "[p10] fused KV failed: %s\n", kvr.err.c_str());
                g_fused_state_ok = false; g_fused_abort = true;
                tm->attn_kv_ms += now_ms() - t0;
                return;   // fail-closed: forward aborts (p10_forward sees g_fused_abort)
            }
        }
    } else {
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n1, shift_msa, scale_msa,
                                                  w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
        if (g_micro_ok) {
            // P11_ATTN_MICRO bit 1: compute only the K,V columns (weights
            // rows [INNER, 3*INNER)) into the compact kvc buffer, then a
            // pure-copy scatter into qkv[:, INNER:3*INNER]. Kept columns are
            // bit-identical to the full-GEMM run (per-column independence of
            // the int8 GEMM); the discarded Q columns were never consumed.
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv + (int64_t)INNER * HIDDEN, w.qscale,
                             bw.wsqkv + INNER, 0, nullptr, nullptr, w.kvc, rows, HIDDEN, 2 * INNER, &q, &impl);
            p11micro::expand_kv(q, w.kvc, w.qkv, rows, INNER);
        } else {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, rows, HIDDEN, 21504, &q, &impl);
        }
        launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf + r0 * 48, w.sinf + r0 * 48,
                                       rows, HEADS, HDIM, ROT_DIM, EPS, q);
        gather_qkv_f16_rows(w.qkv, w.qf, w.kf, w.vf, r0, (int32_t)rows, (int32_t)S, (int32_t)w.Sp,
                            HEADS, HDIM, vscale, q);
    }
    }
    zero_kv_rows(w.kf, w.vf, S, w.Sp, INNER, q);
    q.wait();
    // Phase-76 parity gate (opt-in, P10_FUSED_PARITY_GATE=1): when fused KV ran,
    // the validated dense KV pass is additionally run into scratch k/v buffers
    // and compared with the fused kf/vf rows [0,S) + pad rows [S,Sp)
    // (bit-identical expected).  A mismatch re-materialises the validated dense
    // result into kf/vf and marks the fused toggle fail-closed for this process.
    if (fused_kv && getenv("P10_FUSED_PARITY_GATE") && atoi(getenv("P10_FUSED_PARITY_GATE")) != 0 && dbg_layer < 0) {
        if (!p10_fused_kv_gate(bw, w, w, q, vscale, g_micro_ok)) {
            g_fused_state_ok = false;
            fused_kv = false;
        }
    }
    tm->attn_kv_ms += now_ms() - t0;
    if (stop_stage == 1) return;

    // ---- Q pass: attention over [r0, r1) against full KV -------------------
    double tq = now_ms();
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n1, shift_msa, scale_msa,
                                                  w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
        if (g_micro_ok) {
            // P11_ATTN_MICRO bit 1: compute only the Q columns (weights rows
            // [0, INNER)) into the compact qc buffer, then a pure-copy
            // scatter into qkv[:, 0:INNER]. Q columns are bit-identical to
            // the full-GEMM run. The K,V columns keep the KV pass's values
            // for the same rows (roped once) and are re-roped in place by
            // the unchanged rope kernel — never consumed (the extract kernel
            // reads Q only; the next chunk's KV-pass expand rewrites them).
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qc, rows, HIDDEN, INNER, &q, &impl);
            p11micro::expand_q(q, w.qc, w.qkv, rows, INNER);
        } else {
            xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, rows, HIDDEN, 21504, &q, &impl);
        }
        launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf + r0 * 48, w.sinf + r0 * 48,
                                       rows, HEADS, HDIM, ROT_DIM, EPS, q);
        if (dbg_dir && dbg_layer >= 0 && dump_qkv && (dbg_layer == dbg_layer) && r0 == 0) {
            q.wait();
            std::vector<uint16_t> hb((size_t)rows * 3 * INNER);
            d2h(q, hb.data(), w.qkv, hb.size() * 2);
            char fn[600]; snprintf(fn, sizeof(fn), "%s/qkvrope.bf16", dbg_dir);
            FILE* f = fopen(fn, "wb"); if (f) { fwrite(hb.data(), 1, hb.size() * 2, f); fclose(f); }
        }
        // gather Q rows [rows, inner] bf16 -> qf f16 [rows, H*D]
        {
            const int64_t nvec = rows * INNER / 8;
            const int64_t inner_vec = INNER / 8;
            q.submit([&](sycl::handler& hd) {
                hd.parallel_for<std::integral_constant<int, 9834>>(sycl::range<1>((size_t)nvec), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t)id[0];
                    const int64_t row = i / inner_vec, col = i % inner_vec;
                    const int64_t base = row * 3 * inner_vec + col;
                    for (int j = 0; j < 8; ++j) w.qf[i * 8 + j] = (f16)(float)w.qkv[base * 8 + j];
                });
            });
        }
        double ta = now_ms();
        fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)S, HEADS, HEADS, (void*)&q);
        q.wait();
        tm->attn_q_ms += now_ms() - ta;
        // output f16 -> bf16 [rows, inner] then ConvRot -> qi8 -> wo GEMM -> delta
        out_f16_to_bf16(w.of, w.attn, rows * INNER, osc, q);
        if (dbg_dir && dbg_layer >= 0 && dump_attn && r0 == 0) {
            q.wait();
            std::vector<uint16_t> hb((size_t)rows * INNER);
            d2h(q, hb.data(), w.attn, hb.size() * 2);
            char fn[600]; snprintf(fn, sizeof(fn), "%s/attn.bf16", dbg_dir);
            FILE* f = fopen(fn, "wb"); if (f) { fwrite(hb.data(), 1, hb.size() * 2, f); fclose(f); }
        }
        launch_convrot_chunked(w.attn, w.qi8, w.qscale, rows, INNER, q);
        xpu_i8_gemm_bf16(w.qi8, bw.wo, w.qscale, bw.wso, 0, nullptr, nullptr, w.delta, rows, INNER, HIDDEN, &q, &impl);
        gated_residual_p5(w.delta, gate_msa, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
    }
    q.wait();
    tm->out_ms += now_ms() - tq;
    if (stop_stage == 2) return;

    // ---- MLP pass (chunked) -------------------------------------------------
    double t2 = now_ms();
    if (fused_mlp) {
        // Phase-76: validated fused MLP SwiGLU wrapper (p73: P69_MLP_SLM_CAP=
        // 131072, P68_OPT_FAST=1, P68_OPT_TILE=1, P71_OPT_PAR=1, P68_OPT_WARMUP
        // =1 => rt=1 at R=64; PHASE78 Option A: fc1 bf16 out (f32_fc1_output
        // =false, default) -> fast bf16in epilogue; P10_FUSED_FC1_F32=1
        // restores the old p67 f32 fc1 -> f32in epilogue for A/B).  The
        // wrapper returns the PURE delta (no gated residual): the validated
        // gated_residual_p5 is applied below for both paths, exactly like the
        // validated dense MLP sequence (launch_swiglu_convrot_chunked ->
        // fc2 GEMM -> gated_residual_p5).
        const xpu_dit_perf_opt::DitLayerWeights dlw = p10_layer_weights_view(bw);
        bool mlp_ok = true;
        // PHASE80 FIX (workspace-bounds / chunk-ownership): w.delta is a [R,hidden]
        // per-chunk buffer (p10_ws_alloc: R * HIDDEN * 2 bytes), and the fused
        // wrapper writes its PURE delta into delta_out[0..rows) for the chunk it
        // is given (row_offset only steers the mod_row lookup).  The Phase-76
        // integration applied gated_residual_p5(w.delta + r0*HIDDEN, ...) after
        // the chunk loop, i.e. it read past the [R,hidden] allocation for every
        // chunk r0 > 0 and mis-mapped the chunk-0 residual to the last chunk
        // delta (only visible at full shape: the tiny gate had S == R == 128).
        // Fix: apply the validated gated_residual_p5 to THIS chunk's delta
        // immediately after the wrapper returns, exactly like the validated
        // dense MLP sequence (fc2 GEMM -> gated_residual_p5 per chunk), i.e.
        // the same semantics as the default-off path.
        const bool gate_on = getenv("P10_FUSED_PARITY_GATE") && atoi(getenv("P10_FUSED_PARITY_GATE")) != 0 && dbg_layer < 0;
        bf16* dd = nullptr;
        if (gate_on) {
            // parity gate: validated dense MLP delta for all S rows into a
            // scratch buffer (dd [S,hidden]); compared per chunk below against
            // the fused chunk delta (w.delta [rows,hidden]); p73 harness
            // tolerance relL2 <= 3e-3 (fused MLP is not bit-identical to dense:
            // compact prologue rounding; measured ~1.15e-4 level).
            dd = dmalloc<bf16>(q, (size_t)S * HIDDEN);
            if (dd) p10_dense_mlp_pass(bw, w, q, dd);
        }
        for (int64_t r0 = 0; r0 < S && mlp_ok; r0 += R) {
            const int64_t rows = std::min(R, S - r0);
            xpu_dit_perf_opt::FusedMlpResult mlpr;
            if (!xpu_dit_perf_opt::launch_fused_mlp_swiglu(
                    q, w.x + r0 * HIDDEN, dlw, shift_mlp, scale_mlp, w.mod_row,
                    w.delta, (int32_t)rows, (int32_t)r0, fcfg, &mlpr)) {
                std::fprintf(stderr, "[p10] fused MLP failed: %s\n", mlpr.err.c_str());
                mlp_ok = false; g_fused_state_ok = false; g_fused_abort = true;
                break;
            }
            const bf16* dsrc = w.delta;   // [rows, hidden] fused PURE delta for this chunk
            if (gate_on && dd) {
                const P10Cmp cm = p10_buf_relL2(q, w.delta, dd + r0 * HIDDEN, (size_t)rows * HIDDEN, 1);
                const bool pok = (cm.relL2 <= 3e-3 && cm.nonfinite_a == 0 && cm.nonfinite_b == 0);
                std::fprintf(stderr, "[p10][fused-mlp-gate] %s delta_relL2=%.6e delta_maxabs=%.6e mismatch=%lld n=%lld nonfinite fused=%lld dense=%lld chunk_rows=%lld..%lld\n",
                             pok ? "PASS" : "FAIL", cm.relL2, cm.maxabs, (long long)cm.mismatch, (long long)(rows * HIDDEN),
                             (long long)cm.nonfinite_a, (long long)cm.nonfinite_b, (long long)r0, (long long)(r0 + rows));
                if (!pok) { dsrc = dd + r0 * HIDDEN; g_fused_state_ok = false; }
            }
            gated_residual_p5(dsrc, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
        }
        q.wait();
        if (dd) sycl::free(dd, q);
        if (!mlp_ok) { tm->mlp_ms += now_ms() - t2; return; }
    } else {
        for (int64_t r0 = 0; r0 < S; r0 += R) {
            const int64_t rows = std::min(R, S - r0);
            launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0 * HIDDEN, bw.n2, shift_mlp, scale_mlp,
                                                      w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q);
            xpu_i8_gemm_bf16(w.qi8, bw.wfc1, w.qscale, bw.wsfc1, 0, nullptr, nullptr, w.fc1, rows, HIDDEN, 28672, &q, &impl);
            launch_swiglu_convrot_chunked(w.fc1, w.qi8, w.qscale, rows, FFN, q);
            xpu_i8_gemm_bf16(w.qi8, bw.wfc2, w.qscale, bw.wsfc2, 0, nullptr, nullptr, w.delta, rows, FFN, HIDDEN, &q, &impl);
            gated_residual_p5(w.delta, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
        }
        q.wait();
    }
    tm->mlp_ms += now_ms() - t2;
}

// ---------------------------------------------------------------------------
// Chunked final layer: same math as run_final_layer() (p5_dit_run.cpp) but
// per row chunk R (xuan kMaxProjChunkTokens=16384): modulate -> f32 buffer
// [R,hidden], 96-wide video_out / 32-wide audio_out fp32 linear for target
// rows only (rows with final_mod_row >= 0 and tag 0 / 2).
// ---------------------------------------------------------------------------
static void p10_final_layer(const DitWeights& dw, P10Ws& w, const std::vector<int32_t>& vr,
                            const std::vector<int32_t>& ar, FinalOut& fo, sycl::queue& q) {
    const int64_t S = w.S, R = w.R, M = w.M;
    float* raw_final = dmalloc<float>(q, (size_t)M * FINAL_N);
    adaln_linear_f16(w.te, dw.final_aw, dw.final_ab, raw_final, (int)M, FINAL_N, 8, q);
    q.wait();
    const int64_t nv = (int64_t)vr.size(), na = (int64_t)ar.size();
    fo.video.assign((size_t)nv * VIDEO_OUT, 0.0f);
    fo.audio.assign((size_t)na * AUDIO_OUT, 0.0f);
    float* mod_buf = dmalloc<float>(q, (size_t)R * HIDDEN);
    const int64_t total_rows = S;
    // target row index lists -> device arrays for gathers
    int32_t *dvr = nullptr, *dar = nullptr;
    if (nv) { dvr = dmalloc<int32_t>(q, nv); if (!pinned_h2d(q, dvr, vr.data(), (size_t)nv * 4)) { sycl::free(dvr, q); dvr = nullptr; } }
    if (na) { dar = dmalloc<int32_t>(q, na); if (!pinned_h2d(q, dar, ar.data(), (size_t)na * 4)) { sycl::free(dar, q); dar = nullptr; } }
    // For each chunk: modulate chunk rows to f32, then compute video/audio out
    // rows whose indices fall in [r0, r0+rows).  Row index lists are sorted and
    // contiguous segments in practice -> we pass the row lists and filter by
    // range inside the linear kernel launch (per-chunk selection on host).
    for (int64_t r0 = 0; r0 < S; r0 += R) {
        const int64_t rows = std::min(R, S - r0);
        launch_final_modulate(w.x + r0 * HIDDEN, dw.final_norm, raw_final, w.final_mod_row + r0,
                              mod_buf, rows, HIDDEN, EPS, q);
        q.wait();
        // video rows inside the chunk: contiguous slice of the sorted vr list
        // NOTE (BUGFIX, XPU_PORT_PHASE10.md §crash): the gather kernel must read
        // the DEVICE copy of the row list (dvr/dar).  The first revision passed
        // list.data() (a host std::vector heap pointer) into the kernel -> the
        // GPU dereferenced a host address -> xe GPU fault -> drm_gpusvm migrated
        // that host page to VRAM (device-private) -> the next CPU touch of the
        // page hit an Oops in drm_pagemap_zdd_destroy.  Never pass host pointers
        // to a kernel.
        auto proc = [&](const std::vector<int32_t>& list, const int32_t* dlist, const float* wt,
                        const float* bt, int64_t OUT, float* out) {
            auto lo = std::lower_bound(list.begin(), list.end(), (int32_t)r0);
            auto hi = std::lower_bound(list.begin(), list.end(), (int32_t)(r0 + rows));
            const int64_t n = hi - lo;
            if (n <= 0 || !dlist) return;
            const int64_t base = lo - list.begin();
            float* h = dmalloc<float>(q, (size_t)n * HIDDEN);
            const int32_t* lptr = dlist + base;   // device pointer (+ base offset)
            const float* mb = mod_buf;
            const int64_t r0c = r0;
            q.submit([&](sycl::handler& hd) {
                hd.parallel_for<std::integral_constant<int, 9835>>(sycl::range<1>((size_t)n * HIDDEN), [=](sycl::id<1> i) {
                    const int64_t k = (int64_t)i[0]; const int64_t r = k / HIDDEN, c = k % HIDDEN;
                    const int64_t grow = (int64_t)lptr[r] - r0c;
                    h[k] = mb[grow * HIDDEN + c];
                });
            });
            float* o = dmalloc<float>(q, (size_t)n * OUT);
            launch_final_linear(h, wt, bt, o, n, HIDDEN, OUT, q);
            d2h(q, out + base * OUT, o, (size_t)n * OUT * 4);
            sycl::free(h, q); sycl::free(o, q);
        };
        proc(vr, dvr, dw.video_out_w, dw.video_out_b, VIDEO_OUT, fo.video.data());
        proc(ar, dar, dw.audio_out_w, dw.audio_out_b, AUDIO_OUT, fo.audio.data());
    }
    q.wait();
    sycl::free(mod_buf, q);
    sycl::free(raw_final, q);
    if (dvr) sycl::free(dvr, q);
    if (dar) sycl::free(dar, q);
}

}  // namespace p10

// ============================================================================
// extern "C" API (p10_*)
// ============================================================================
namespace {
struct P10Ctx {
    P6Ctx* p6 = nullptr;       // the single p6 handle (weights + cond)
    p10::P10Ws ws;
    bool ws_ok = false;
    std::string last_err;
};
static std::vector<P10Ctx*> g_p10;

static p10::P10Ws* p10_get_ws(int h) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return nullptr;
    return &g_p10[h]->ws;
}
}  // namespace

extern "C" const char* p10_last_error() {
    for (auto* p : g_p10) if (p && !p->last_err.empty()) return p->last_err.c_str();
    return "";
}
extern "C" const char* p10_omni_error() { return p10::g_sc.err.c_str(); }

// Opens the phase-6 library (single handle per process; see xe driver rule) and
// if it succeeds uses that same handle for p10.  HARD RULE (xe driver list
// corruption): only ONE p6/p10 open per process.  A second p10_open in the same
// process returns the existing handle instead of opening another handle; a
// previous failed open (ctx with p6 == nullptr) can be retried only if no p6
// handle is alive.
extern "C" int p10_open(const char* ckpt, int nlayers, int with_top) {
    for (size_t i = 0; i < g_p10.size(); ++i) {
        if (g_p10[i] && g_p10[i]->p6) return (int)i;   // already open: same handle
    }
    auto* c = new P10Ctx();
    g_p10.push_back(c);
    int h6 = p6_open(ckpt, nlayers, with_top);
    if (h6 < 0) { c->last_err = std::string("p6_open failed: ") + p6_last_error(); return -1; }
    c->p6 = g_p6[h6];
    if (!p10::sidecar_load()) {
        c->last_err = "sidecar: " + p10::g_sc.err;
        p6_close(h6);            // release the single handle so a later retry cannot double-open
        g_p6[h6] = nullptr;
        c->p6 = nullptr;
        return -1;
    }
    g_p10.push_back(c);          // (kept last so the loop above sees it)
    return (int)g_p10.size() - 1;
}

extern "C" void p10_close(int h) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return;
    if (g_p10[h]->ws_ok) p10::p10_ws_free(g_p10[h]->ws, g_p10[h]->p6->c.q);
    p10::pinned_h2d_free(g_p10[h]->p6->c.q);
    delete g_p10[h];
    g_p10[h] = nullptr;
}

extern "C" int p10_reset(int h, int S, int M, int chunk_rows) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return -1;
    P10Ctx& c = *g_p10[h];
    std::lock_guard<std::mutex> lk(c.p6->mu);
    int64_t R = chunk_rows > 0 ? chunk_rows : p10::p10_chunk_default(S);
    if (R > S) R = S;
    if (c.ws_ok) p10::p10_ws_free(c.ws, c.p6->c.q);
    c.ws_ok = false;
    if (!p10::p10_ws_alloc(c.ws, c.p6->c.q, S, M, R)) { c.last_err = "p10 ws alloc failed"; return -1; }
    c.ws_ok = true;
    c.p6->c.q.wait();
    return 0;
}

extern "C" int p10_upload(int h, const void* x_bf16, const int32_t* seg, int nseg,
                          int M, const float* tvals, const float* cosf, const float* sinf) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return -1;
    P10Ctx& c = *g_p10[h];
    std::lock_guard<std::mutex> lk(c.p6->mu);
    p10::P10Ws& w = c.ws;
    sycl::queue& q = c.p6->c.q;
    const int64_t S = w.S;
    if ((int64_t)M != w.M) { c.last_err = "M mismatch"; return -1; }
    std::vector<int32_t> sg(seg, seg + (size_t)nseg * 3);
    auto mr = expand_mod_rows(sg, S);
    if (!p10::pinned_h2d(q, w.x, x_bf16, (size_t)S * HIDDEN * 2)) { c.last_err = "pinned_h2d x"; return -1; }
    p10::pinned_h2d(q, w.tvals, tvals, (size_t)M * 4);
    p10::pinned_h2d(q, w.cosf, cosf, (size_t)S * 48 * 4);
    p10::pinned_h2d(q, w.sinf, sinf, (size_t)S * 48 * 4);
    p10::pinned_h2d(q, w.mod_row, mr.data(), (size_t)S * 4);
    std::vector<int32_t> fmr(S, -1);
    for (size_t i = 0; i + 2 < sg.size(); i += 3) {
        const int32_t a = sg[i], b = std::min<int32_t>(sg[i + 1], (int32_t)S), r = sg[i + 2];
        const int32_t trow = r / 3, tag = r % 3;
        for (int32_t j = a; j < b; ++j) {
            if (tag == 1) continue;
            fmr[j] = trow;
        }
    }
    p10::pinned_h2d(q, w.final_mod_row, fmr.data(), (size_t)S * 4);
    adaln_curve_lookup(w.tvals, c.p6->c.dw.ttable, w.te, (int)M, 8, 1025, q);
    q.wait();
    return 0;
}

// embed rows by kind (0 video patch proj, 1 audio patch proj, 2 condition_proj+
// token_refiner): identical to p6_embed_batch, reuses the p6 code path.
extern "C" int p10_embed_batch(int h, int kind, const void* rows, int n_rows, void* out_bf16, double* ms) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return -1;
    int h6 = -1;
    for (size_t i = 0; i < g_p6.size(); ++i) if (g_p6[i] == g_p10[h]->p6) h6 = (int)i;
    return p6_embed_batch(h6, kind, rows, n_rows, out_bf16, ms);
}

extern "C" int p10_text_rope(int h, int n_text, const float* cosf, const float* sinf) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return -1;
    int h6 = -1;
    for (size_t i = 0; i < g_p6.size(); ++i) if (g_p6[i] == g_p10[h]->p6) h6 = (int)i;
    return p6_text_rope(h6, n_text, cosf, sinf);
}

// 50-layer chunked forward + chunked final layer.  ms[0]=blocks, ms[1]=final,
// ms[2]=attention kernel ms, ms[3]=KV build pass ms, ms[4]=MLP ms.
extern "C" int p10_forward(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows, int na,
                           void* out_video_f32, void* out_audio_f32, double* ms) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h] || !g_p10[h]->ws_ok) return -1;
    P10Ctx& c = *g_p10[h];
    std::lock_guard<std::mutex> lk(c.p6->mu);
    P6Ctx& x = *c.p6;
    if (!x.with_top) { c.last_err = "no final layer"; return -1; }
    sycl::queue& q = x.c.q;
    p10::P10Ws& w = c.ws;
    std::vector<int32_t> vr(vid_rows, vid_rows + nv), ar(aud_rows, aud_rows + na);
    // attention options: P10_ATTN_VARIANT (0 sdp_fp16 default, 1 sdp_fp16_fast),
    // P10_VSCALE (default 0.125 = 2^-3 like the p7 bridge).
    int variant = 0;
    if (const char* e = std::getenv("P10_ATTN_VARIANT")) variant = std::atoi(e) != 0;
    float vscale = 0.125f;
    if (const char* e = std::getenv("P10_VSCALE")) { float v = (float)atof(e); if (v > 0.0f) vscale = v; }
    const int Lonly = std::getenv("P10_LAYER_ONLY") ? std::atoi(std::getenv("P10_LAYER_ONLY")) : -1;
    const char* dump_dir = std::getenv("P10_DUMP_DIR");
    std::vector<int> dump_layers;
    if (dump_dir) {
        std::stringstream ss(std::getenv("P10_DUMP_LAYERS") ? std::getenv("P10_DUMP_LAYERS") : "0");
        std::string it;
        while (std::getline(ss, it, ',')) dump_layers.push_back(std::atoi(it.c_str()));
    }
    // Debug bisect: P10_STOP_AFTER=kv|attn stops each block after that stage
    // (KV pass / Q-chunk attention pass) so a crash can be attributed to a stage.
    int stop_stage = 0;
    if (const char* e = std::getenv("P10_STOP_AFTER")) {
        if (std::strcmp(e, "kv") == 0) stop_stage = 1;
        else if (std::strcmp(e, "attn") == 0) stop_stage = 2;
    }
    p10::P10Times tm{};
    const char* dbg_dir = std::getenv("P10_DUMP_ATTN") ? std::getenv("P10_DUMP_ATTN")
                                                        : std::getenv("P10_DUMP_QKVROPE");
    const int dbg_layer = std::getenv("P10_DBG_LAYER") ? std::atoi(std::getenv("P10_DBG_LAYER")) : 0;
    double t0 = now_ms();
    for (int L = 0; L < x.nlayers; ++L) {
        if (Lonly >= 0 && L != Lonly) continue;
        p10::p10_block(x, x.c.dw.blocks[L], w, q, variant, vscale, &tm, stop_stage,
                       (dbg_dir && L == dbg_layer) ? dbg_layer : -1, dbg_dir);
        if (!p10::g_fused_state_ok && p10::g_fused_abort) {
            // Phase-76 fail-closed: a fused KV/MLP wrapper error (or an opt-in
            // parity-gate FAIL that could not be reverted) aborts the forward;
            // the caller must p10_reset/re-upload before reusing the handle.
            c.last_err = "p10_block: fused KV/MLP fail-closed (wrapper error)";
            q.wait();
            return -1;
        }
        if (stop_stage) { q.wait(); }
        if (dump_dir) {
            bool want = false;
            for (int d : dump_layers) if (d == L) want = true;
            if (want) {
                q.wait();
                std::vector<uint16_t> hx((size_t)w.S * HIDDEN);
                d2h(q, hx.data(), w.x, hx.size() * 2);
                char fn[512]; snprintf(fn, sizeof(fn), "%s/xp10_layer_%d.bf16", dump_dir, L);
                FILE* f = fopen(fn, "wb"); if (f) { fwrite(hx.data(), 1, hx.size() * 2, f); fclose(f); }
            }
        }
    }
    q.wait();
    double tl = now_ms() - t0;
    if (stop_stage) { if (ms) { ms[0] = tl; ms[1] = 0; ms[2] = tm.attn_q_ms; ms[3] = tm.attn_kv_ms; ms[4] = tm.mlp_ms; } return 0; }
    FinalOut fo;
    double tf = now_ms();
    p10::p10_final_layer(x.c.dw, w, vr, ar, fo, q);
    tf = now_ms() - tf;
    if (nv > 0 && out_video_f32) memcpy(out_video_f32, fo.video.data(), (size_t)nv * VIDEO_OUT * 4);
    if (na > 0 && out_audio_f32) memcpy(out_audio_f32, fo.audio.data(), (size_t)na * AUDIO_OUT * 4);
    if (ms) { ms[0] = tl; ms[1] = tf; ms[2] = tm.attn_q_ms; ms[3] = tm.attn_kv_ms; ms[4] = tm.mlp_ms; }
    return 0;
}

// Attention micro-benchmark on the current workspace buffers: run the sidecar
// qchunk call `iters` times and return median ms (attention kernel only).
extern "C" int p10_attn_bench(int h, int iters, double* out_ms) {
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h] || !g_p10[h]->ws_ok) return -1;
    P10Ctx& c = *g_p10[h];
    std::lock_guard<std::mutex> lk(c.p6->mu);
    sycl::queue& q = c.p6->c.q;
    p10::P10Ws& w = c.ws;
    int variant = 0;
    if (const char* e = std::getenv("P10_ATTN_VARIANT")) variant = std::atoi(e) != 0;
    p10::sdp_fn fn = variant ? p10::g_sc.fp16_fast : p10::g_sc.fp16;
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        double t = now_ms();
        for (int64_t r0 = 0; r0 < w.S; r0 += w.R) {
            const int64_t rows = std::min(w.R, w.S - r0);
            fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)w.S, HEADS, HEADS, (void*)&q);
        }
        q.wait();
        ts.push_back(now_ms() - t);
    }
    std::sort(ts.begin(), ts.end());
    if (out_ms) *out_ms = ts[ts.size() / 2];
    return 0;
}

// Allocated workspace bytes (host side bookkeeping) + weights estimate.
extern "C" void p10_mem_info(int h, long long* out) {
    out[0] = 0; out[1] = 0; out[2] = 0;
    if (h < 0 || h >= (int)g_p10.size() || !g_p10[h]) return;
    out[0] = g_p10[h]->p6->nlayers * 387361600LL;  // int8 blocks ~ 387.36 MB each
    out[1] = g_p10[h]->ws.alloc_bytes;
    out[2] = out[0] + out[1];
}
