// Phase-13b: full-precision (exact-bf16, "gold operator") DiT GEMM path.
//
// Root cause found in phase 13b: on Intel XPU, ComfyUI's gold disables the int8
// tensorwise quantized matmul (comfy.model_management.supports_int8_compute()
// returns False for Intel XPU) -> every quantized Linear has
// `_full_precision_mm = True` and the vendor path is
//     y = F.linear(x, dequantize_int8_convrot_weight(int8_weight, scale, 256))
// i.e. the int8 ConvRot weights are DEQUANTIZED (f32) and un-rotated (per-256
// group Hadamard) to bf16, and the GEMM is a plain bf16 matmul (f32 accum).
// Our XPU path instead rotates the activation and runs the int8 GEMM (per-row
// rowwise quantisation) -> that operator differs from gold by ~6.3e-3 (qkv) /
// 1.24e-2 (out_proj) / 1.42e-2 (block 0).
//
// This library layers the gold operator on top of the phase-6 DiT library
// WITHOUT keeping 38.5 GB of bf16 weights: the int8 ConvRot weights stay (as
// loaded by p6), and per layer / per GEMM we dequantise+un-rotate the weight
// into a per-GEMM scratch buffer (max 28672*5376 bf16 = 308 MB) and run a
// oneDNN bf16 GEMM.  Extra VRAM: one scratch buffer of <= 308 MB + the bf16
// prologue buffer (S*28672 bf16 = 644 MB at S=11221 — the existing fc1 buffer
// is already that big, so we reuse a bf16 buffer of the same size).
// The GEMM call is the two-step: dequant+unrotate (a SYCL kernel) -> oneDNN
// bf16 matmul (f32 accumulate), exactly the vendor dequant->F.linear chain.
//
// API (probe; p6_* symbols from the included p6_dit.cpp still work):
//   p13b_open(ckpt, nlayers, with_top) -> handle
//   p13b_forward_fp(h, vid_rows, nv, aud_rows, na, out_video_f32, out_audio_f32, ms)
//   p13b_close(h)
//   p13b_dump_fp_weight(h, L, which, path) / p13b_set_fp_weight(h, L, which, data)
//     (parity probes)
// SPDX-License-Identifier: Apache-2.0

#define main p13b_p6_main_unused
#include "p6_dit.cpp"
#undef main

namespace p13b {

using bf16 = sycl::ext::oneapi::bfloat16;

// ---- Hadamard (regular, G=256, same construction as comfy_kitchen) ---------
static void build_hadamard256(std::vector<float>& h) {
    const float h4[16] = {1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1};
    h.assign(16, 0.f);
    for (int i = 0; i < 16; ++i) h[i] = h4[i];
    int cur = 4;
    while (cur < 256) {
        std::vector<float> nxt((size_t)cur * 4 * cur * 4, 0.f);
        for (int i = 0; i < cur; ++i)
            for (int j = 0; j < cur; ++j) {
                const float a = h[i * cur + j];
                for (int x = 0; x < 4; ++x)
                    for (int y = 0; y < 4; ++y)
                        nxt[(i * 4 + x) * (cur * 4) + (j * 4 + y)] = a * h4[x * 4 + y];
            }
        h.swap(nxt);
        cur *= 4;
    }
    for (auto& v : h) v /= 16.0f;
}

// dequantise + un-rotate [N,K] int8 weight to bf16:
//   w_f32 = int8*scale (f32); w_unrot[c] = sum_j w_f32[j]*H[j,c] per 256 group
//   out = bf16(w_unrot)   (acc f32; H symmetric == H^T)
// One WG=64 per output row; rows chunked so each launch <= 98304 work-items.
static void dequant_unrotate_bf16(const int8_t* __restrict__ w, const float* __restrict__ scale,
                                  const float* __restrict__ hmat, bf16* __restrict__ out,
                                  int64_t N, int64_t K, sycl::queue& q) {
    const int64_t G = 256;
    const int64_t n_groups = K / G;
    const int64_t WG = 64;
    const int64_t rows_per_chunk = 98304 / WG;  // 1536
    for (int64_t r0 = 0; r0 < N; r0 += rows_per_chunk) {
        const int64_t rows = std::min(rows_per_chunk, N - r0);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 14301>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)rows * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> item) {
                    const int64_t r = r0 + (int64_t)item.get_group(0);
                    const int64_t tid = (int64_t)item.get_local_id(0);
                    const float sc = scale[r];
                    const int8_t* wr = w + r * K;
                    bf16* orow = out + r * K;
                    // phase-13e: the vendor dequant is
                    //   w_f32 = int8 * scale (f32, per element)
                    //   unrot = w_f32.reshape(N,K/256,256) @ H^T   (f32 accumulate)
                    //   cast bf16
                    // i.e. the scale is applied BEFORE the 256-dot (not after the
                    // sum): the old code multiplied the (unscaled) sum by sc, which
                    // is not identical in f32 and left the weight 3.2e-5 / 0.09% of
                    // elements off the vendor dequant.
                    for (int64_t g = 0; g < n_groups; ++g) {
                        const int8_t* wg = wr + g * G;
                        for (int64_t c = tid; c < G; c += WG) {
                            float acc = 0.0f;
                            for (int64_t j = 0; j < G; ++j)
                                acc += ((float)wg[j] * sc) * hmat[j * G + c];
                            orow[g * G + c] = (bf16)acc;
                        }
                    }
                });
        });
    }
}

// oneDNN's SYCL stream (dnnl::stream::wait()) does not order against the
// in-order sycl queue: enqueue a tiny task on the queue so that subsequent
// queue operations (and the next GEMM) observe the GEMM's results.  (phase-13b
// standalone test: without this the bf16 GEMM is flaky for some M.)
static void dnnl_queue_sync(sycl::queue& q) {
    q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
}

// RMSNorm + mod in bf16, exactly like the vendor _mod_scale_shift on bf16 x:
//   h = bf16(x * rstd * norm_w)
//   out = bf16(bf16(h * bf16(1 + scale)) + bf16(shift))   (shift/scale bf16 tables)
static void rmsnorm_mod_bf16(const bf16* __restrict__ x, const bf16* __restrict__ norm_w,
                             const bf16* __restrict__ shift_table, const bf16* __restrict__ scale_table,
                             const int32_t* __restrict__ mod_row, bf16* __restrict__ out,
                             int64_t S, int64_t K, float eps, sycl::queue& q) {
    const int64_t WG = 64;
    const int64_t rows_per_chunk = 98304 / WG;
    for (int64_t r0 = 0; r0 < S; r0 += rows_per_chunk) {
        const int64_t rows = std::min(rows_per_chunk, S - r0);
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> cred(sycl::range<1>(WG), hd);
            hd.parallel_for<std::integral_constant<int, 14302>>(
                sycl::nd_range<1>(sycl::range<1>((size_t)rows * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> item) {
                    const int64_t r = r0 + (int64_t)item.get_group(0);
                    const int64_t tid = (int64_t)item.get_local_id(0);
                    const bf16* xr = x + r * K;
                    bf16* orow = out + r * K;
                    float sq = 0.0f;
                    for (int64_t c = tid; c < K; c += WG) { float v = (float)xr[c]; sq += v * v; }
                    cred[tid] = sq;
                    sycl::group_barrier(item.get_group());
                    float total = 0.0f;
                    for (int i = 0; i < WG; ++i) total += cred[i];
                    sycl::group_barrier(item.get_group());
                    const float rstd = 1.0f / sycl::sqrt(total / (float)K + eps);
                    const int32_t mr = mod_row[r];
                    for (int64_t c = tid; c < K; c += WG) {
                        float v = (float)xr[c];
                        bf16 h = (bf16)((v * rstd) * (float)norm_w[c]);
                        if (mr >= 0) {
                            const bf16 sc = scale_table[(int64_t)mr * K + c];
                            const bf16 sh = shift_table[(int64_t)mr * K + c];
                            const bf16 sc1 = (bf16)(1.0f + (float)sc);
                            bf16 p = (bf16)((float)h * (float)sc1);
                            orow[c] = (bf16)((float)p + (float)sh);
                        } else {
                            orow[c] = h;
                        }
                    }
                });
        });
    }
}

// SwiGLU bf16: out = bf16(silu(gate) * up); fc1 [S, 2*ffn] -> out [S, ffn]
static void swiglu_bf16(const bf16* __restrict__ fc1, bf16* __restrict__ out, int64_t S, int64_t ffn,
                        sycl::queue& q) {
    const int64_t total = S * ffn;
    for (int64_t base = 0; base < total; base += 65536 * 8) {
        const int64_t n = std::min<int64_t>(65536 * 8, total - base);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 14303>>(sycl::range<1>((size_t)(n / 8)), [=](sycl::id<1> i) {
                const int64_t k8 = base + (int64_t)i[0] * 8;
                for (int j = 0; j < 8 && k8 + j < total; ++j) {
                    const int64_t k = k8 + j;
                    const int64_t r = k / ffn, c = k % ffn;
                    const float g = (float)fc1[r * 2 * ffn + c];
                    const float u = (float)fc1[r * 2 * ffn + ffn + c];
                    const float s = g / (1.0f + sycl::exp(-g));
                    out[k] = (bf16)(s * u);
                }
            });
        });
    }
}

// (oneDNN bf16 GEMM: reuses the p6 Bf16Gemm struct from p6_dit.cpp)

}  // namespace p13b

struct P13bCtx {
    P6Ctx* p6 = nullptr;
    float* hmat = nullptr;         // [256*256] f32
    bf16* wscratch = nullptr;      // [28672*5376] bf16 (max GEMM weight scratch, 308 MB)
    int64_t wscratch_elems = 0;
    // phase-13e: per-layer scratch for the split pre/post attention bridge
    bf16* lbuf1 = nullptr;         // [S*5376] bf16 (prologue input)
    bf16* lbuf2 = nullptr;         // [S*14336] bf16 (swiglu output)
    int64_t lbuf_S = 0;
};
static std::vector<P13bCtx*> g_p13b;

extern "C" int p13b_open(const char* ckpt, int nlayers, int with_top) {
    int h = p6_open(ckpt, nlayers, with_top);
    if (h < 0) return -1;
    auto* y = new P13bCtx();
    y->p6 = g_p6[h];
    P6Ctx& x = *g_p6[h];
    sycl::queue& q = x.c.q;
    std::vector<float> hh;
    p13b::build_hadamard256(hh);
    y->hmat = dmalloc<float>(q, hh.size());
    { std::vector<float> tmp = hh; h2d(q, y->hmat, tmp.data(), tmp.size() * 4); }
    y->wscratch_elems = 28672 * (int64_t)HIDDEN;   // largest: fc1 [28672, 5376]
    y->wscratch = dmalloc<bf16>(q, (size_t)y->wscratch_elems);
    q.wait();
    g_p13b.push_back(y);
    return (int)g_p13b.size() - 1;
}

extern "C" void p13b_close(int h) {
    if (h < 0 || h >= (int)g_p13b.size()) return;
    P13bCtx* y = g_p13b[h];
    if (!y) return;
    P6Ctx& x = *y->p6;
    sycl::queue& q = x.c.q;
    if (y->wscratch) sycl::free(y->wscratch, q);
    if (y->hmat) sycl::free(y->hmat, q);
    if (y->lbuf1) sycl::free(y->lbuf1, q);
    if (y->lbuf2) sycl::free(y->lbuf2, q);
    g_p13b[h] = nullptr;
    delete y;
}

// forward with the full-precision block body
extern "C" int p13b_forward_fp(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows, int na,
                               void* out_video_f32, void* out_audio_f32, double* ms) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6;
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.with_top) { x.last_err = "no final layer"; return -1; }
    sycl::queue& q = x.c.q;
    const int64_t S = x.c.w.S;
    ActWs& w = x.c.w;
    double t0 = now_ms();
    // P13B_LAYER_ONLY=L (env, optional): run only block L in isolation (parity probes:
    // feed the gold's in_blk{L} -> our block L -> compare with gold after_blk{L}).
    const char* layer_only = std::getenv("P13B_LAYER_ONLY");
    const int Lonly = layer_only ? std::atoi(layer_only) : -1;
    for (int L = 0; L < x.nlayers; ++L) {
        if (Lonly >= 0 && L != Lonly) continue;
        const BlockWeights& bw = x.c.dw.blocks[L];
        const float attn_scale = 1.0f / std::sqrt((float)HDIM);
        adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
        adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
        bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1]; bf16* gate_msa = w.mod6[2];
        bf16* shift_mlp = w.mod6[3]; bf16* scale_mlp = w.mod6[4]; bf16* gate_mlp = w.mod6[5];
        bf16* hbuf = dmalloc<bf16>(q, (size_t)S * 28672);
        bf16* hbuf2 = dmalloc<bf16>(q, (size_t)S * 14336);
        // 1) norm1+mod -> bf16; qkv bf16 GEMM (dequantise the int8 weight into wscratch)
        p13b::rmsnorm_mod_bf16(w.x, bw.n1, shift_msa, scale_msa, w.mod_row, hbuf, S, HIDDEN, EPS, q);
        p13b::dequant_unrotate_bf16(bw.wqkv, bw.wsqkv, y->hmat, y->wscratch, 21504, HIDDEN, q);
        q.wait();   // oneDNN GEMM runs on its own stream: serialize (prologue + dequant) -> GEMM
        { Bf16Gemm g(S, HIDDEN, 21504); g.run(hbuf, y->wscratch, w.qkv); }
        p13b::dnnl_queue_sync(q);
        const char* sdump = std::getenv("P13B_DUMP_STAGES");
        const bool sd = sdump && std::atoi(sdump) == L;
        auto sddump = [&](const char* nm2, const void* dev, size_t bytes) {
            if (!sd) return;
            const char* dd = std::getenv("P13B_DUMP_DIR");
            if (!dd) return;
            std::vector<uint8_t> buf(bytes);
            d2h(q, buf.data(), dev, bytes);
            char fn[512]; snprintf(fn, sizeof(fn), "%s/xp13b_s%d_%s", dd, L, nm2);
            FILE* f = fopen(fn, "wb"); if (f) { fwrite(buf.data(), 1, bytes, f); fclose(f); }
        };
        sddump("prologue.bf16", hbuf, (size_t)S * HIDDEN * 2);
        sddump("qkv.bf16", w.qkv, (size_t)S * 21504 * 2);
        // 2) QK RMSNorm + RoPE
        launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf, w.sinf, S, HEADS, HDIM, ROT_DIM, EPS, q);
        sddump("qkv_rope.bf16", w.qkv, (size_t)S * 21504 * 2);
        // 3) attention (f16 sidecar, unchanged)
        launch_attn_p5(w.qkv, w.attn, S, HEADS, HDIM, attn_scale, &q);
        sddump("attn.bf16", w.attn, (size_t)S * INNER * 2);
        // 4) out_proj bf16 GEMM
        p13b::dequant_unrotate_bf16(bw.wo, bw.wso, y->hmat, y->wscratch, HIDDEN, INNER, q);
        q.wait();
        { Bf16Gemm g(S, INNER, HIDDEN); g.run(w.attn, y->wscratch, w.delta); }
        p13b::dnnl_queue_sync(q);
        sddump("delta1.bf16", w.delta, (size_t)S * HIDDEN * 2);
        gated_residual_p5(w.delta, gate_msa, w.mod_row, w.x, S, HIDDEN, q);
        sddump("x1.bf16", w.x, (size_t)S * HIDDEN * 2);
        // 5) norm2+mod; fc1
        p13b::rmsnorm_mod_bf16(w.x, bw.n2, shift_mlp, scale_mlp, w.mod_row, hbuf, S, HIDDEN, EPS, q);
        sddump("prologue2.bf16", hbuf, (size_t)S * HIDDEN * 2);
        p13b::dequant_unrotate_bf16(bw.wfc1, bw.wsfc1, y->hmat, y->wscratch, 28672, HIDDEN, q);
        q.wait();
        { Bf16Gemm g(S, HIDDEN, 28672); g.run(hbuf, y->wscratch, w.fc1); }
        p13b::dnnl_queue_sync(q);
        sddump("fc1.bf16", w.fc1, (size_t)S * 28672 * 2);
        // 6) swiglu bf16; fc2
        p13b::swiglu_bf16(w.fc1, hbuf2, S, FFN, q);
        sddump("swiglu.bf16", hbuf2, (size_t)S * FFN * 2);
        p13b::dequant_unrotate_bf16(bw.wfc2, bw.wsfc2, y->hmat, y->wscratch, HIDDEN, FFN, q);
        q.wait();
        { Bf16Gemm g(S, FFN, HIDDEN); g.run(hbuf2, y->wscratch, w.delta); }
        p13b::dnnl_queue_sync(q);
        sddump("delta2.bf16", w.delta, (size_t)S * HIDDEN * 2);
        gated_residual_p5(w.delta, gate_mlp, w.mod_row, w.x, S, HIDDEN, q);
        sddump("x2.bf16", w.x, (size_t)S * HIDDEN * 2);
        sycl::free(hbuf, q);
        sycl::free(hbuf2, q);
        if (const char* dd = std::getenv("P13B_DUMP_DIR")) {
            q.wait();
            char fn[512]; snprintf(fn, sizeof(fn), "%s/xp13b_layer_%d.bf16", dd, L);
            std::vector<uint16_t> hx((size_t)S * HIDDEN);
            d2h(q, hx.data(), w.x, hx.size() * 2);
            FILE* f = fopen(fn, "wb"); if (f) { fwrite(hx.data(), 1, hx.size() * 2, f); fclose(f); }
        }
    }
    q.wait();
    double tl = now_ms() - t0;
    std::vector<int32_t> vr(vid_rows, vid_rows + nv), ar(aud_rows, aud_rows + na);
    FinalOut fo;
    double tf = now_ms();
    run_final_layer(x.c.dw, x.c.w, vr, ar, fo, q);
    tf = now_ms() - tf;
    if (nv > 0 && out_video_f32) memcpy(out_video_f32, fo.video.data(), (size_t)nv * VIDEO_OUT * 4);
    if (na > 0 && out_audio_f32) memcpy(out_audio_f32, fo.audio.data(), (size_t)na * AUDIO_OUT * 4);
    if (ms) { ms[0] = tl; ms[1] = tf; ms[2] = 0.0; }
    return 0;
}

// ===========================================================================
// Phase-13e: per-layer split API for the torch-SDPA attention bridge.
//   p13b_layer_pre(h, L, qkv_dst) : adaln -> norm1+mod -> qkv GEMM -> qk-norm+rope,
//       then device-copy the rope'd qkv [S, 21504] bf16 to qkv_dst (a torch xpu
//       tensor's USM pointer).
//   p13b_layer_post(h, L, attn_src): device-copy the attention output [S, 7168]
//       from attn_src into w.attn, then out_proj GEMM -> gated residual 1 ->
//       norm2+mod -> fc1 -> swiglu -> fc2 -> gated residual 2.
//   p13b_final_only(h, vr, nv, ar, na, out_v, out_a, ms): run the final layer on
//       the current w.x.
// This lets python run torch SDPA (the vendor's exact attention operator on the
// XPU: 33 ms at S=11221) between the two halves of every block.
// ===========================================================================
static int p13b_ensure_lbufs(P13bCtx* y, P6Ctx& x, int64_t S) {
    if (y->lbuf_S == S && y->lbuf1 && y->lbuf2) return 0;
    sycl::queue& q = x.c.q;
    if (y->lbuf1) sycl::free(y->lbuf1, q);
    if (y->lbuf2) sycl::free(y->lbuf2, q);
    y->lbuf1 = dmalloc<bf16>(q, (size_t)S * HIDDEN);
    y->lbuf2 = dmalloc<bf16>(q, (size_t)S * FFN);
    y->lbuf_S = S;
    return (y->lbuf1 && y->lbuf2) ? 0 : -1;
}

extern "C" int p13b_layer_pre(int h, int L, void* qkv_dev, double* ms) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6;
    std::lock_guard<std::mutex> lk(x.mu);
    if (L < 0 || L >= x.nlayers) { x.last_err = "layer out of range"; return -1; }
    sycl::queue& q = x.c.q;
    const int64_t S = x.c.w.S;
    ActWs& w = x.c.w;
    if (p13b_ensure_lbufs(y, x, S) != 0) { x.last_err = "lbuf alloc"; return -1; }
    double t0 = now_ms();
    const BlockWeights& bw = x.c.dw.blocks[L];
    adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
    adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
    bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1];
    p13b::rmsnorm_mod_bf16(w.x, bw.n1, shift_msa, scale_msa, w.mod_row, y->lbuf1, S, HIDDEN, EPS, q);
    p13b::dequant_unrotate_bf16(bw.wqkv, bw.wsqkv, y->hmat, y->wscratch, 21504, HIDDEN, q);
    q.wait();
    { Bf16Gemm g(S, HIDDEN, 21504); g.run(y->lbuf1, y->wscratch, w.qkv); }
    p13b::dnnl_queue_sync(q);
    launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf, w.sinf, S, HEADS, HDIM, ROT_DIM, EPS, q);
    q.wait();
    if (qkv_dev) q.memcpy(qkv_dev, w.qkv, (size_t)S * 21504 * 2).wait();
    if (ms) *ms = now_ms() - t0;
    return 0;
}

extern "C" int p13b_layer_post(int h, int L, const void* attn_dev, double* ms) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6;
    std::lock_guard<std::mutex> lk(x.mu);
    if (L < 0 || L >= x.nlayers) { x.last_err = "layer out of range"; return -1; }
    sycl::queue& q = x.c.q;
    const int64_t S = x.c.w.S;
    ActWs& w = x.c.w;
    if (p13b_ensure_lbufs(y, x, S) != 0) { x.last_err = "lbuf alloc"; return -1; }
    double t0 = now_ms();
    const BlockWeights& bw = x.c.dw.blocks[L];
    bf16* gate_msa = w.mod6[2];
    bf16* shift_mlp = w.mod6[3]; bf16* scale_mlp = w.mod6[4]; bf16* gate_mlp = w.mod6[5];
    if (attn_dev) q.memcpy(w.attn, attn_dev, (size_t)S * INNER * 2).wait();
    const char* sdump = std::getenv("P13E_DUMP_STAGES");
    const bool sd = sdump && std::atoi(sdump) == L;
    auto sddump = [&](const char* nm2, const void* dev, size_t bytes) {
        if (!sd) return;
        const char* dd = std::getenv("P13B_DUMP_DIR");
        if (!dd) return;
        std::vector<uint8_t> buf(bytes);
        d2h(q, buf.data(), dev, bytes);
        char fn[512]; snprintf(fn, sizeof(fn), "%s/xp13e_s%d_%s", dd, L, nm2);
        FILE* f = fopen(fn, "wb"); if (f) { fwrite(buf.data(), 1, bytes, f); fclose(f); }
    };
    sddump("attn_in.bf16", w.attn, (size_t)S * INNER * 2);
    // out_proj bf16 GEMM
    p13b::dequant_unrotate_bf16(bw.wo, bw.wso, y->hmat, y->wscratch, HIDDEN, INNER, q);
    q.wait();
    { Bf16Gemm g(S, INNER, HIDDEN); g.run(w.attn, y->wscratch, w.delta); }
    p13b::dnnl_queue_sync(q);
    sddump("delta1.bf16", w.delta, (size_t)S * HIDDEN * 2);
    gated_residual_p5(w.delta, gate_msa, w.mod_row, w.x, S, HIDDEN, q);
    sddump("x1.bf16", w.x, (size_t)S * HIDDEN * 2);
    // norm2+mod; fc1
    p13b::rmsnorm_mod_bf16(w.x, bw.n2, shift_mlp, scale_mlp, w.mod_row, y->lbuf1, S, HIDDEN, EPS, q);
    sddump("prologue2.bf16", y->lbuf1, (size_t)S * HIDDEN * 2);
    p13b::dequant_unrotate_bf16(bw.wfc1, bw.wsfc1, y->hmat, y->wscratch, 28672, HIDDEN, q);
    q.wait();
    { Bf16Gemm g(S, HIDDEN, 28672); g.run(y->lbuf1, y->wscratch, w.fc1); }
    p13b::dnnl_queue_sync(q);
    sddump("fc1.bf16", w.fc1, (size_t)S * 28672 * 2);
    // swiglu bf16; fc2
    p13b::swiglu_bf16(w.fc1, y->lbuf2, S, FFN, q);
    sddump("swiglu.bf16", y->lbuf2, (size_t)S * FFN * 2);
    p13b::dequant_unrotate_bf16(bw.wfc2, bw.wsfc2, y->hmat, y->wscratch, HIDDEN, FFN, q);
    q.wait();
    { Bf16Gemm g(S, FFN, HIDDEN); g.run(y->lbuf2, y->wscratch, w.delta); }
    p13b::dnnl_queue_sync(q);
    sddump("delta2.bf16", w.delta, (size_t)S * HIDDEN * 2);
    gated_residual_p5(w.delta, gate_mlp, w.mod_row, w.x, S, HIDDEN, q);
    sddump("x2.bf16", w.x, (size_t)S * HIDDEN * 2);
    q.wait();
    if (ms) *ms = now_ms() - t0;
    return 0;
}

// copy the current hidden state w.x [S, 5376] bf16 to a host buffer (parity probes)
extern "C" int p13b_get_x(int h, void* host_bf16) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6;
    std::lock_guard<std::mutex> lk(x.mu);
    sycl::queue& q = x.c.q;
    const int64_t S = x.c.w.S;
    d2h(q, host_bf16, x.c.w.x, (size_t)S * HIDDEN * 2);
    q.wait();
    return 0;
}

extern "C" int p13b_final_only(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows, int na,
                               void* out_video_f32, void* out_audio_f32, double* ms) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6;
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.with_top) { x.last_err = "no final layer"; return -1; }
    sycl::queue& q = x.c.q;
    double t0 = now_ms();
    std::vector<int32_t> vr(vid_rows, vid_rows + nv), ar(aud_rows, aud_rows + na);
    FinalOut fo;
    run_final_layer(x.c.dw, x.c.w, vr, ar, fo, q);
    if (nv > 0 && out_video_f32) memcpy(out_video_f32, fo.video.data(), (size_t)nv * VIDEO_OUT * 4);
    if (na > 0 && out_audio_f32) memcpy(out_audio_f32, fo.audio.data(), (size_t)na * AUDIO_OUT * 4);
    if (ms) ms[0] = now_ms() - t0;
    return 0;
}

// dump the dequantised+unrotated weight of layer L/which to a host file (parity probe)
extern "C" int p13b_dump_fp_weight(int h, int L, int which, const char* path) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6; sycl::queue& q = x.c.q;
    const BlockWeights& bw = x.c.dw.blocks[L];
    const int8_t* w = nullptr; const float* ws = nullptr; int64_t N = 0, K = 0;
    if (which == 0) { w = bw.wqkv; ws = bw.wsqkv; N = 21504; K = HIDDEN; }
    else if (which == 1) { w = bw.wo; ws = bw.wso; N = HIDDEN; K = INNER; }
    else if (which == 2) { w = bw.wfc1; ws = bw.wsfc1; N = 28672; K = HIDDEN; }
    else if (which == 3) { w = bw.wfc2; ws = bw.wsfc2; N = HIDDEN; K = FFN; }
    else return -2;
    p13b::dequant_unrotate_bf16(w, ws, y->hmat, y->wscratch, N, K, q);
    q.wait();
    std::vector<uint16_t> buf((size_t)N * K);
    d2h(q, buf.data(), y->wscratch, buf.size() * 2);
    FILE* f = fopen(path, "wb"); if (!f) return -3;
    fwrite(buf.data(), 1, buf.size() * 2, f); fclose(f);
    return 0;
}

// run one GEMM through the full-precision path on caller-provided bf16 x
// (parity probe: our bf16 GEMM on the gold's attention input -> compare with
// gold qkv).  the weight is the dequantised+unrotated bf16 weight of layer L.
extern "C" int p13b_gemm_fp(int h, int L, int which, const void* x_bf16, int64_t M, void* out_bf16) {
    if (h < 0 || h >= (int)g_p13b.size() || !g_p13b[h]) return -1;
    P13bCtx* y = g_p13b[h];
    P6Ctx& x = *y->p6; sycl::queue& q = x.c.q;
    const BlockWeights& bw = x.c.dw.blocks[L];
    const int8_t* w = nullptr; const float* ws = nullptr; int64_t N = 0, K = 0;
    if (which == 0) { w = bw.wqkv; ws = bw.wsqkv; N = 21504; K = HIDDEN; }
    else if (which == 1) { w = bw.wo; ws = bw.wso; N = HIDDEN; K = INNER; }
    else if (which == 2) { w = bw.wfc1; ws = bw.wsfc1; N = 28672; K = HIDDEN; }
    else if (which == 3) { w = bw.wfc2; ws = bw.wsfc2; N = HIDDEN; K = FFN; }
    else return -2;
    bf16* dx = dmalloc<bf16>(q, (size_t)M * K);
    h2d(q, dx, x_bf16, (size_t)M * K * 2);
    bf16* dout = dmalloc<bf16>(q, (size_t)M * N);
    p13b::dequant_unrotate_bf16(w, ws, y->hmat, y->wscratch, N, K, q);
    q.wait();
    { Bf16Gemm g(M, K, N); g.run(dx, y->wscratch, dout); }
    p13b::dnnl_queue_sync(q);
    d2h(q, out_bf16, dout, (size_t)M * N * 2);
    sycl::free(dx, q); sycl::free(dout, q);
    return 0;
}
