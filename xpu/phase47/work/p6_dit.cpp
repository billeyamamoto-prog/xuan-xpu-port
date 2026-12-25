// xuan → Intel XPU phase-6: H3 DiT library with the full conditioning path.
//
// Reuses the phase-5 driver (p5_dit_run.cpp: 50-block loop, final layer, AdaLN,
// attention dispatch, weight loader with on-XPU ConvRot rotation) and adds the
// pieces the pipeline needs to go from real conditioning to a velocity:
//
//   * video_patch_proj  (fp32 [5376,96] / [96])   patchify rows -> hidden
//   * audio_patch_proj  (fp32 [5376,32] / [32])   audio rows   -> hidden
//   * condition_proj    (bf16 [5376,5120] / [5120]) Qwen3-VL hidden -> hidden
//   * token_refiner     2 x BF16 transformer block (RMSNorm / dense attention
//                       with QK RMSNorm + split-half RoPE / SwiGLU MLP,
//                       residuals; final RMSNorm)
//   * PackedLayout      [text | cond | refs -> audio | video] segment table,
//                       3-axis position grid (t,h,w), per-row modulation rows
//                       (t_row*3 + tag), text token tags, final-layer t rows
//   * forward           cond rows + target rows -> 50 blocks + final layer ->
//                       video velocity rows [n_video,96] and audio velocity
//                       rows [n_audio,32] (exactly the ComfyUI model.py rows:
//                       patch-space rows; the model's output is negated by the
//                       Python orchestrator like the ComfyUI wrapper does)
//
// BF16 matmuls (condition_proj, refiner qkv/out/fc1/fc2) run through oneDNN
// (bf16 src/weights -> bf16 dst, f32 accumulation inside oneDNN) on the XPU
// engine (dnnl_sycl.hpp; USM device memory handles).  The fp32 patch-proj
// linears are small custom SYCL kernels (64/32-wide inner dims).
//
// The library exposes an extern "C" API (ctypes from the Python orchestrator):
//   const char* p6_last_error();
//   int  p6_open(const char* ckpt, int nlayers, int with_top);     -> handle
//   void p6_close(int h);
//   int  p6_reset(int h, int S, int M);              (re)alloc workspace
//   int  p6_upload(int h, const void* x_bf16, const int32_t* seg, int M,
//                  const float* tvals, const float* cosf, const float* sinf)
//   int  p6_embed_batch(int h, int kind, const void* rows, int n_rows,
//                       void* out_bf16, double* ms);
//   int  p6_text_rope(int h, int n_text, const float* cosf, const float* sinf)
//   int  p6_forward(int h, const int32_t* final_video_rows, int nv,
//                   const int32_t* final_audio_rows, int na,
//                   void* out_video_f32, void* out_audio_f32, double* ms);
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

// phase-5 driver as a TU: helpers, run_block, run_final_layer, loaders, Ctx.
#define main p5_dit_run_main_unused
#include "p5_dit_run.cpp"
#undef main

#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

// ------------------------------- oneDNN BF16 GEMM ---------------------------
// out[M,N] = a[M,K] @ w[N,K]^T + bias[N]   (bf16 in/out, f32 accumulation)
// oneDNN's SYCL engine works directly on USM device pointers (the B70 oneDNN
// build is the SYCL/USM one — phase 2 verified its engine is gpu).
struct Bf16Gemm {
    dnnl::engine eng{dnnl::engine::kind::gpu, 0};
    dnnl::memory::desc a_md, b_md, c_md;
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul prim;
    Bf16Gemm(int64_t M, int64_t K, int64_t N)
        : a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab),
          // the checkpoint stores weights [N,K] row-major = logical [K,N] transposed
          // (format_tag::ba with dims {K,N}: verified on the B70 with a known matrix;
          //  strides {N,1} and ab both fail / miscompute on this oneDNN build).
          b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba),
          c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab),
          pd(eng, a_md, b_md, c_md, dnnl::primitive_attr()),
          prim(pd) {}
    void run(const bf16* a, const bf16* w, bf16* out) {
        dnnl::memory am(a_md, eng, const_cast<bf16*>(a));
        dnnl::memory bm(b_md, eng, const_cast<bf16*>(w));
        dnnl::memory cm(c_md, eng, out);
        prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
        dnnl::stream(eng).wait();
    }
};

// Phase-13c: oneDNN bf16 GEMM with a f32 destination + fused f32 bias, cast to
// bf16 once:   out[M,N] = bf16( f32_acc(a@w^T) + (float)bias[N] )
// This reproduces the vendor torch.nn.functional.linear(x, w, bias) on the XPU
// BIT-EXACTLY (phase-13c probe: (a3) f32-dst GEMM + f32 bias + cast -> 0.0 rel
// vs gold's cond_proj_out; the old path (bf16 GEMM dst + bf16 bias add) rounds
// twice -> 7.6e-4; oneDNN matmul bias_desc primitive cannot be constructed for
// bf16 dst in this build).  Same descriptor convention as Bf16Gemm.
struct Bf16GemmF32Bias {
    dnnl::engine eng{dnnl::engine::kind::gpu, 0};
    dnnl::memory::desc a_md, b_md, c_md;
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul prim;
    Bf16GemmF32Bias(int64_t M, int64_t K, int64_t N)
        : a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab),
          b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba),
          c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab),
          pd(eng, a_md, b_md, c_md, dnnl::primitive_attr()),
          prim(pd) {}
    void run(const bf16* a, const bf16* w, float* out) {
        dnnl::memory am(a_md, eng, const_cast<bf16*>(a));
        dnnl::memory bm(b_md, eng, const_cast<bf16*>(w));
        dnnl::memory cm(c_md, eng, out);
        prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
        dnnl::stream(eng).wait();
    }
};

// out_bf16[r,n] = bf16(acc[r,n] + (float)bias[n])   (single bf16 rounding)
static void launch_bias_f32_to_bf16(const float* acc, const bf16* bias, bf16* out, int64_t rows,
                                    int64_t hidden, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9867>>(sycl::range<1>((size_t)rows * hidden), [=](sycl::id<1> i) {
            const int64_t k = (int64_t)i[0];
            out[k] = (bf16)(acc[k] + (float)bias[k % hidden]);
        });
    });
}

// ------------------------------- small SYCL kernels -------------------------
static constexpr int P6_WG = 128;

// RMSNorm bf16 x -> out (bf16), optional weight w (null = no weight)
static void launch_rmsnorm_bf16(const bf16* x, const bf16* w, bf16* out, int64_t rows,
                                int64_t hidden, float eps, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> cred(sycl::range<1>(P6_WG), hd);
        hd.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)rows * P6_WG), sycl::range<1>(P6_WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t r = (int64_t)item.get_group(0);
                const int64_t tid = (int64_t)item.get_local_id(0);
                const bf16* xr = x + r * hidden;
                float sq = 0.0f;
                for (int64_t c = tid; c < hidden; c += P6_WG) { float v = (float)xr[c]; sq += v * v; }
                cred[tid] = sq;
                sycl::group_barrier(item.get_group());
                float total = 0.0f;
                for (int i = 0; i < P6_WG; ++i) total += cred[i];
                sycl::group_barrier(item.get_group());
                const float rstd = 1.0f / sycl::sqrt(total / (float)hidden + eps);
                for (int64_t c = tid; c < hidden; c += P6_WG)
                    out[r * hidden + c] = (bf16)((float)xr[c] * rstd * (w ? (float)w[c] : 1.0f));
            });
    });
}

// SwiGLU: fc1 [rows, 2*ffn] -> out [rows, ffn] bf16: silu(gate) * up
static void launch_swiglu_bf16(const bf16* fc1, bf16* out, int64_t rows, int64_t ffn, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9861>>(sycl::range<1>((size_t)rows * ffn), [=](sycl::id<1> i) {
            const int64_t k = (int64_t)i[0];
            const int64_t r = k / ffn, c = k % ffn;
            const float g = (float)fc1[r * 2 * ffn + c];
            const float u = (float)fc1[r * 2 * ffn + ffn + c];
            out[k] = (bf16)(silu_f(g) * u);
        });
    });
}

// residual add: x += other (bf16)
static void launch_add_bf16(bf16* x, const bf16* other, int64_t n, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9862>>(sycl::range<1>((size_t)((n + 7) / 8)), [=](sycl::id<1> i) {
            const int64_t b = (int64_t)i[0] * 8;
            for (int64_t j = 0; j < 8 && b + j < n; ++j) x[b + j] = (bf16)((float)x[b + j] + (float)other[b + j]);
        });
    });
}

// copy rows: dst[r] = src[idx[r]] (bf16, hidden cols)
static void launch_gather_rows(const bf16* src, const int32_t* idx, bf16* dst, int64_t nrows,
                               int64_t hidden, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9863>>(sycl::range<1>((size_t)nrows * hidden), [=](sycl::id<1> i) {
            const int64_t k = (int64_t)i[0];
            const int64_t r = k / hidden, c = k % hidden;
            dst[k] = src[(int64_t)idx[r] * hidden + c];
        });
    });
}

// scatter rows: dst[idx[r]] = src[r] (bf16, hidden cols)
static void launch_scatter_rows(const bf16* src, const int32_t* idx, bf16* dst, int64_t nrows,
                                int64_t hidden, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9864>>(sycl::range<1>((size_t)nrows * hidden), [=](sycl::id<1> i) {
            const int64_t k = (int64_t)i[0];
            const int64_t r = k / hidden, c = k % hidden;
            dst[(int64_t)idx[r] * hidden + c] = src[k];
        });
    });
}

// fp32 patch-project: rows [n, in] f32 -> [n, hidden] bf16
static void launch_patch_proj_f32(const float* rows, const float* w, const float* bias,
                                  bf16* out, int64_t n, int64_t in, int64_t hidden, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9865>>(sycl::nd_range<1>(sycl::range<1>((size_t)n * P6_WG), sycl::range<1>(P6_WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t r = (int64_t)item.get_group(0);
                const int64_t tid = (int64_t)item.get_local_id(0);
                const float* inr = rows + r * in;
                for (int64_t h = tid; h < hidden; h += P6_WG) {
                    const float* wr = w + h * in;
                    float acc = 0.0f;
                    for (int64_t c = 0; c < in; ++c) acc += inr[c] * wr[c];
                    acc += bias[h];
                    out[r * hidden + h] = (bf16)acc;
                }
            });
    });
}

// bias add into a bf16 [rows, hidden] buffer: out[r,c] += bias[c]
static void launch_bias_bf16(bf16* out, const bf16* bias, int64_t rows, int64_t hidden, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9866>>(sycl::range<1>((size_t)rows * hidden), [=](sycl::id<1> i) {
            const int64_t k = (int64_t)i[0];
            out[k] = (bf16)((float)out[k] + (float)bias[k % hidden]);
        });
    });
}

// ---------------------------------------------------------------------------
// forward context
// ---------------------------------------------------------------------------
struct RefBlock {
    bf16 *n1 = nullptr, *n2 = nullptr;          // RMSNorm weights
    bf16 *qkv = nullptr, *wo = nullptr, *fc1 = nullptr, *fc2 = nullptr;
    bf16 *qn = nullptr, *kn = nullptr;          // qk norm
};

struct P6Ctx {
    std::mutex mu;
    Ctx c;                     // phase-5 ctx (queue, weights, ws, data)
    bool is_open = false;
    int nlayers = 0;
    bool with_top = false;
    bool cond_loaded = false;
    // cond weights
    float* video_patch_w = nullptr; float* video_patch_b = nullptr;
    float* audio_patch_w = nullptr; float* audio_patch_b = nullptr;
    // phase-13c: the vendor video_patch_proj / audio_patch_proj run as **bf16
    // linear** on the XPU (bf16 inputs, bf16-rounded weights/bias, f32 accum,
    // single bf16 cast): probe (f32-acc bf16 GEMM + f32 bias + cast) == gold
    // packed rows rel 0.0 (eq 1.0); the previous f32 patch-proj kernel was
    // 3.1e-3 off.  We keep bf16 copies of the weights and the bias as f32
    // (bf16-rounded values) for the epilogue.
    bf16* video_patch_w_bf = nullptr; bf16* audio_patch_w_bf = nullptr;
    float* video_patch_b_bf = nullptr; float* audio_patch_b_bf = nullptr;
    // phase-13d: the vendor video_patch_proj/audio_patch_proj is a *bf16-weight*
    // linear with an f32 input: the checkpoint weight/bias are bf16-rounded at
    // load (the model is loaded in bf16), the input stays f32 for the condition
    // rows, and the target rows are f32 values that are already bf16-valued
    // (the model casts the sampler x to the model dtype bf16 at the model
    // boundary).  Probe: f32 input x bf16-rounded weight, f32 accumulate, +f32
    // bias, single bf16 cast == gold packed rows rel 0.0 (eq 1.0).
    float* video_patch_w_bf32 = nullptr; float* audio_patch_w_bf32 = nullptr;
    bf16* cond_proj_w = nullptr;   bf16* cond_proj_b = nullptr;
    RefBlock ref[2];
    bf16* ref_final_norm = nullptr;
    // per-forward scratch for the refiner path (capacity in rows)
    int64_t tcap = 0;
    bf16 *t_rms = nullptr;    // [cap, 5376]   rmsnorm scratch
    bf16 *t_fc = nullptr;     // [cap, 28672]  refiner fc1 out
    bf16 *t_sw = nullptr;     // [cap, 14336]  swiglu out
    bf16 *t_qkv = nullptr;    // [cap, 21504]
    bf16 *t_att = nullptr;    // [cap, 7168]
    bf16 *t_okv = nullptr;    // [cap, 5376]   out-proj / residual delta
    bf16 *t_cond = nullptr;   // [cap, 5376]   condition_proj out (refiner input)
    // uploaded per-forward inputs
    std::vector<int32_t> mod_rows, final_mod_row;
    // text rope tables (copied to device on upload)
    float *t_cos = nullptr, *t_sin = nullptr;
    int64_t t_cos_cap = 0;
    // uploaded final-row index lists (device)
    int32_t *d_vid_rows = nullptr, *d_aud_rows = nullptr;
    int64_t nv = 0, na = 0;
    // output gather scratch
    bf16* t_all = nullptr;    // [tcap, 5376] final-modulated all-text buffer (not needed)
    std::string last_err;
};

static bool load_bf16_mat(SafetensorsMap& st, const std::string& name, int64_t n, bf16** out,
                          sycl::queue& q) {
    const StTensor* t = st.find(name);
    if (!t) { fprintf(stderr, "[p6] missing %s\n", name.c_str()); return false; }
    if (SafetensorsMap::numel(*t) != n) { fprintf(stderr, "[p6] %s numel %lld != %lld\n", name.c_str(),
                                                         (long long)SafetensorsMap::numel(*t), (long long)n); return false; }
    if (t->dtype != "BF16") { fprintf(stderr, "[p6] %s dtype %s (expected BF16)\n", name.c_str(), t->dtype.c_str()); return false; }
    *out = dmalloc<bf16>(q, (size_t)n);
    return h2d_tensor(st, *t, *out, q);
}

static bool p6_load_cond_weights(P6Ctx& x, SafetensorsMap& st, sycl::queue& q) {
    auto load_f32 = [&](const char* name, int64_t n) -> float* {
        const StTensor* t = st.find(name);
        if (!t) { fprintf(stderr, "[p6] missing %s\n", name); return nullptr; }
        if (SafetensorsMap::numel(*t) != n) { fprintf(stderr, "[p6] %s numel mismatch\n", name); return nullptr; }
        float* d = dmalloc<float>(q, (size_t)n);
        if (!h2d_tensor(st, *t, d, q)) { fprintf(stderr, "[p6] h2d %s failed\n", name); return nullptr; }
        return d;
    };
    x.video_patch_w = load_f32("video_patch_proj.weight", 5376 * 96);
    x.video_patch_b = load_f32("video_patch_proj.bias", 5376);
    x.audio_patch_w = load_f32("audio_patch_proj.weight", 5376 * 32);
    x.audio_patch_b = load_f32("audio_patch_proj.bias", 5376);
    if (!x.video_patch_w || !x.video_patch_b || !x.audio_patch_w || !x.audio_patch_b) return false;
    // phase-13c: bf16-rounded copies of the patch-proj weights (f32 -> bf16 RNE)
    // and the f32 value of the bf16-rounded bias (for the f32 bias add epilogue).
    {
        auto to_bf16_host = [&](const char* name, int64_t n, bf16** wbf, float** bbf, bool is_bias) -> bool {
            const StTensor* t = st.find(name);
            if (!t) return false;
            std::vector<float> hf((size_t)n);
            if (!st.read_into(name, hf.data())) return false;
            std::vector<bf16> hb((size_t)n);
            for (int64_t i = 0; i < n; ++i) hb[i] = (bf16)hf[i];
            if (wbf) {
                *wbf = dmalloc<bf16>(q, (size_t)n);
                q.memcpy(*wbf, hb.data(), (size_t)n * 2).wait();
            }
            if (bbf) {
                std::vector<float> bf32((size_t)n);
                for (int64_t i = 0; i < n; ++i) bf32[i] = (float)hb[i];
                *bbf = dmalloc<float>(q, (size_t)n);
                q.memcpy(*bbf, bf32.data(), (size_t)n * 4).wait();
            }
            return true;
        };
        auto to_bf32_host = [&](const char* name, int64_t n, float** out) -> bool {
            const StTensor* t = st.find(name);
            if (!t) return false;
            std::vector<float> hf((size_t)n);
            if (!st.read_into(name, hf.data())) return false;
            std::vector<bf16> hb((size_t)n);
            for (int64_t i = 0; i < n; ++i) hb[i] = (bf16)hf[i];
            std::vector<float> bf32((size_t)n);
            for (int64_t i = 0; i < n; ++i) bf32[i] = (float)hb[i];
            *out = dmalloc<float>(q, (size_t)n);
            q.memcpy(*out, bf32.data(), (size_t)n * 4).wait();
            return true;
        };
        if (!to_bf16_host("video_patch_proj.weight", 5376 * 96, &x.video_patch_w_bf, nullptr, false)) return false;
        if (!to_bf16_host("audio_patch_proj.weight", 5376 * 32, &x.audio_patch_w_bf, nullptr, false)) return false;
        if (!to_bf16_host("video_patch_proj.bias", 5376, nullptr, &x.video_patch_b_bf, true)) return false;
        if (!to_bf16_host("audio_patch_proj.bias", 5376, nullptr, &x.audio_patch_b_bf, true)) return false;
        if (!to_bf32_host("video_patch_proj.weight", 5376 * 96, &x.video_patch_w_bf32)) return false;
        if (!to_bf32_host("audio_patch_proj.weight", 5376 * 32, &x.audio_patch_w_bf32)) return false;
    }
    if (!load_bf16_mat(st, "condition_proj.weight", 5376 * 5120, &x.cond_proj_w, q)) return false;
    if (!load_bf16_mat(st, "condition_proj.bias", 5376, &x.cond_proj_b, q)) return false;
    for (int i = 0; i < 2; ++i) {
        const std::string p = "token_refiner.blocks." + std::to_string(i) + ".";
        if (!load_bf16_mat(st, p + "norm1.weight", 5376, &x.ref[i].n1, q)) return false;
        if (!load_bf16_mat(st, p + "norm2.weight", 5376, &x.ref[i].n2, q)) return false;
        if (!load_bf16_mat(st, p + "attn.q_norm.weight", 128, &x.ref[i].qn, q)) return false;
        if (!load_bf16_mat(st, p + "attn.k_norm.weight", 128, &x.ref[i].kn, q)) return false;
        if (!load_bf16_mat(st, p + "attn.qkv_proj.weight", 21504 * 5376, &x.ref[i].qkv, q)) return false;
        if (!load_bf16_mat(st, p + "attn.out_proj.weight", 5376 * 7168, &x.ref[i].wo, q)) return false;
        if (!load_bf16_mat(st, p + "mlp.fc1.weight", 28672 * 5376, &x.ref[i].fc1, q)) return false;
        if (!load_bf16_mat(st, p + "mlp.fc2.weight", 5376 * 14336, &x.ref[i].fc2, q)) return false;
    }
    if (!load_bf16_mat(st, "token_refiner.final_norm.weight", 5376, &x.ref_final_norm, q)) return false;
    q.wait();
    x.cond_loaded = true;
    return true;
}

static bool p6_ensure_text_cap(P6Ctx& x, int64_t n, sycl::queue& q) {
    if (n <= x.tcap) return true;
    auto re = [&](bf16** p, int64_t cols) {
        if (*p) sycl::free(*p, q);
        *p = dmalloc<bf16>(q, (size_t)n * cols);
    };
    re(&x.t_rms, 5376); re(&x.t_fc, 28672); re(&x.t_sw, 14336);
    re(&x.t_qkv, 21504); re(&x.t_att, 7168); re(&x.t_okv, 5376); re(&x.t_cond, 5376);
    x.tcap = n;
    return true;
}

// One token_refiner block, in place on rows [n, 5376] bf16.
//   h = x + attn(RMSNorm1(x))         (dense self-attn over the text rows)
//   x = h + mlp(RMSNorm2(h))          (fc1 -> swiglu -> fc2)
static void p6_refiner_block(P6Ctx& x, const RefBlock& b, bf16* rows, int64_t n,
                             const float* cosf, const float* sinf, sycl::queue& q) {
    if (n <= 0) return;
    // --- attention branch
    launch_rmsnorm_bf16(rows, b.n1, x.t_rms, n, 5376, EPS, q);
    { Bf16Gemm g(n, 5376, 21504); g.run(x.t_rms, b.qkv, x.t_qkv); }
    // QK RMSNorm + split-half RoPE (in place on qkv), row-chunked
    launch_qk_rmsnorm_rope_chunked(x.t_qkv, b.qn, b.kn, cosf, sinf, n, HEADS, HDIM, ROT_DIM, EPS, q);
    launch_attn_p5(x.t_qkv, x.t_att, n, HEADS, HDIM, 1.0f / std::sqrt((float)HDIM), &q);
    { Bf16Gemm g(n, 7168, 5376); g.run(x.t_att, b.wo, x.t_okv); }
    launch_add_bf16(rows, x.t_okv, n * 5376, q);
    // --- mlp branch
    launch_rmsnorm_bf16(rows, b.n2, x.t_rms, n, 5376, EPS, q);
    { Bf16Gemm g(n, 5376, 28672); g.run(x.t_rms, b.fc1, x.t_fc); }
    launch_swiglu_bf16(x.t_fc, x.t_sw, n, FFN, q);
    { Bf16Gemm g(n, 14336, 5376); g.run(x.t_sw, b.fc2, x.t_okv); }
    launch_add_bf16(rows, x.t_okv, n * 5376, q);
}

}  // namespace

// ============================================================================
// extern "C" API
// ============================================================================
static std::vector<P6Ctx*> g_p6;

extern "C" const char* p6_last_error() {
    for (auto* p : g_p6) if (!p->last_err.empty()) return p->last_err.c_str();
    return "";
}

extern "C" int p6_open(const char* ckpt, int nlayers, int with_top) {
    auto* x = new P6Ctx();
    g_p6.push_back(x);
    if (!x->c.st.open(ckpt ? ckpt : CKPT_DEFAULT)) { x->last_err = "cannot open checkpoint"; return -1; }
    x->nlayers = nlayers > 0 ? std::min(nlayers, (int)NLAYERS) : (int)NLAYERS;
    x->with_top = with_top != 0;
    // phase-5 loader: blocks + curve table (+ final layer when with_top)
    if (!load_weights(x->c.st, x->c.dw, x->nlayers, x->c.q, &x->c.load_ms, &x->c.rot_ms, x->with_top)) {
        x->last_err = "load_weights failed"; return -1;
    }
    if (!p6_load_cond_weights(*x, x->c.st, x->c.q)) { x->last_err = "cond weights failed"; return -1; }
    if (!x->c.dw.ttable) {
        const StTensor* tt = x->c.st.find("adaln_t_table");
        if (tt) { x->c.dw.ttable = dmalloc<float>(x->c.q, 1025 * 8); h2d_tensor(x->c.st, *tt, x->c.dw.ttable, x->c.q); }
    }
    x->c.q.wait();
    x->is_open = true;
    return (int)g_p6.size() - 1;
}

// phase 47 (item 134): ADDITIVE weight release for the staged pipeline.
// The validated p6_close() only frees the small scratch/top-level buffers
// ("device memory is reclaimed by process exit (weights are large; free
// top-level only)").  A staged pipeline (DiT stage -> VAE decoder stage, one
// 32 GiB device) needs the DiT weights (≈19.5 GiB) released at the DiT stage
// boundary.  p6_release_weights(h) frees every device weight tensor the p6
// loader allocated (block weights/scales/norms/adaln, final layer, condition
// weights: patch proj copies, cond_proj, token_refiner) and nulls the
// pointers.  The DiT math/load code is untouched; calling it on an already
// closed/released handle is a no-op.  p6_close(h) frees the remaining
// (top-level scratch) buffers.
extern "C" void p6_release_weights(int h) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h]) return;
    P6Ctx* x = g_p6[h];
    sycl::queue& q = x->c.q;
    // Phase 47 review fix (F6): quiesce the queue BEFORE freeing.  sycl::free
    // is a host-side operation and does not wait for in-flight kernels; every
    // p6 entry point waits before returning today, so this is belt-and-braces,
    // but if release is ever called with work in flight the frees below would
    // race the kernels reading these buffers.
    q.wait();
    for (auto& b : x->c.dw.blocks) {
        for (auto** p : {&b.wqkv, &b.wo, &b.wfc1, &b.wfc2}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
        for (auto** p : {&b.wsqkv, &b.wso, &b.wsfc1, &b.wsfc2}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
        for (auto** p : {&b.n1, &b.n2, &b.qn, &b.kn}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
        for (auto** p : {&b.aw, &b.ab}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
    }
    auto& dw = x->c.dw;
    // (split per pointer type — the same-type lists)
    for (float** p : {&dw.ttable, &dw.video_out_w, &dw.video_out_b, &dw.audio_out_w, &dw.audio_out_b,
                      &x->video_patch_w, &x->video_patch_b, &x->audio_patch_w, &x->audio_patch_b,
                      &x->video_patch_b_bf, &x->audio_patch_b_bf, &x->video_patch_w_bf32,
                      &x->audio_patch_w_bf32}) {
        if (*p) { sycl::free(*p, q); *p = nullptr; }
    }
    for (bf16** p : {&dw.final_norm, &x->video_patch_w_bf, &x->audio_patch_w_bf,
                     &x->cond_proj_w, &x->cond_proj_b, &x->ref_final_norm}) {
        if (*p) { sycl::free(*p, q); *p = nullptr; }
    }
    for (uint16_t** p : {&dw.final_aw, &dw.final_ab}) {
        if (*p) { sycl::free(*p, q); *p = nullptr; }
    }
    for (RefBlock& r : x->ref) {
        for (bf16** p : {&r.n1, &r.n2, &r.qkv, &r.wo, &r.fc1, &r.fc2, &r.qn, &r.kn}) {
            if (*p) { sycl::free(*p, q); *p = nullptr; }
        }
    }
    x->cond_loaded = false;
}

extern "C" void p6_close(int h) {
    if (h < 0 || h >= (int)g_p6.size()) return;
    // device memory is reclaimed by process exit (weights are large; free top-level only)
    P6Ctx* x = g_p6[h];
    if (x && x->t_rms) {
        sycl::queue& q = x->c.q;
        for (auto** p : {&x->t_rms, &x->t_fc, &x->t_sw, &x->t_qkv, &x->t_att, &x->t_okv, &x->t_cond}) {
            if (*p) { sycl::free(*p, q); *p = nullptr; }
        }
        for (auto** p : {&x->t_cos, &x->t_sin}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
        for (auto** p : {&x->d_vid_rows, &x->d_aud_rows}) { if (*p) { sycl::free(*p, q); *p = nullptr; } }
        if (x->c.w.x) {
            ActWs& w = x->c.w;
            sycl::free(w.x, q); sycl::free(w.qkv, q); sycl::free(w.attn, q); sycl::free(w.fc1, q);
            sycl::free(w.delta, q); sycl::free(w.qi8, q); sycl::free(w.qscale, q); sycl::free(w.mod_row, q);
            for (int i = 0; i < 6; ++i) sycl::free(w.mod6[i], q);
            sycl::free(w.raw_adaln, q); sycl::free(w.te, q); sycl::free(w.cosf, q); sycl::free(w.sinf, q);
            sycl::free(w.tvals, q); sycl::free(w.final_mod_row, q);
            w.x = nullptr;
        }
    }
    g_p6[h] = nullptr;
}

// (re)allocate the activation workspace for S rows / M unique t values
extern "C" int p6_reset(int h, int S, int M) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    ActWs& w = x.c.w;
    if (w.x) {
        sycl::queue& q = x.c.q;
        sycl::free(w.x, q); sycl::free(w.qkv, q); sycl::free(w.attn, q); sycl::free(w.fc1, q);
        sycl::free(w.delta, q); sycl::free(w.qi8, q); sycl::free(w.qscale, q); sycl::free(w.mod_row, q);
        for (int i = 0; i < 6; ++i) sycl::free(w.mod6[i], q);
        sycl::free(w.raw_adaln, q); sycl::free(w.te, q); sycl::free(w.cosf, q); sycl::free(w.sinf, q);
        sycl::free(w.tvals, q); sycl::free(w.final_mod_row, q);
    }
    alloc_ws(w, x.c.q, S, M, S);
    x.c.d.S = S; x.c.d.M = M;
    x.c.q.wait();
    return 0;
}

// upload the per-forward inputs: x [S,hidden] bf16, seg triples [nseg*3],
// tvals [M] f32, cos/sin [S,48] f32.  mod_row/final_mod_row are derived from
// seg exactly like make_p5_real.py / the phase-5 driver do.
extern "C" int p6_upload(int h, const void* x_bf16, const int32_t* seg, int nseg,
                         int M, const float* tvals, const float* cosf, const float* sinf) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    ActWs& w = x.c.w;
    const int64_t S = w.S;
    if ((int64_t)M != w.M) { x.last_err = "M mismatch"; return -1; }
    std::vector<int32_t> sg(seg, seg + (size_t)nseg * 3);
    auto mr = expand_mod_rows(sg, S);
    h2d(x.c.q, w.x, x_bf16, (size_t)S * HIDDEN * 2);
    h2d(x.c.q, w.tvals, tvals, (size_t)M * 4);
    h2d(x.c.q, w.cosf, cosf, (size_t)S * 48 * 4);
    h2d(x.c.q, w.sinf, sinf, (size_t)S * 48 * 4);
    h2d(x.c.q, w.mod_row, mr.data(), (size_t)S * 4);
    std::vector<int32_t> fmr(S, -1), vr, ar;
    for (size_t i = 0; i + 2 < sg.size(); i += 3) {
        const int32_t a = sg[i], b = std::min<int32_t>(sg[i + 1], (int32_t)S), r = sg[i + 2];
        const int32_t trow = r / 3, tag = r % 3;
        for (int32_t j = a; j < b; ++j) {
            if (tag == 1) continue;
            fmr[j] = trow;
            if (tag == 0) vr.push_back(j);
            else if (tag == 2) ar.push_back(j);
        }
    }
    h2d(x.c.q, w.final_mod_row, fmr.data(), (size_t)S * 4);
    adaln_curve_lookup(w.tvals, x.c.dw.ttable, w.te, (int)M, 8, 1025, x.c.q);
    x.c.q.wait();
    return 0;
}

// embed rows by kind: 0 video patch proj (f32 [n,96] -> bf16 [n,5376]),
//                     1 audio patch proj (f32 [n,32] -> bf16 [n,5376]),
//                     2 condition_proj + token_refiner (bf16 [n,5120] -> bf16 [n,5376])
// The output rows are written to `out_bf16`; ms receives the elapsed ms.
extern "C" int p6_embed_batch(int h, int kind, const void* rows, int n_rows, void* out_bf16, double* ms) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    sycl::queue& q = x.c.q;
    const int64_t n = n_rows;
    double t0 = now_ms();
    if (kind == 0 || kind == 1) {
        // phase-13c: gold's patch proj is a bf16 linear (bf16 input rows, bf16
        // weights, f32 accumulate, f32 bias add, single bf16 cast) - matches gold
        // packed rows rel 0.0 (eq 1.0).  (the old f32 kernel was 3.1e-3 off.)
        // phase-13d: f32 input rows x bf16-rounded weights (stored as f32), f32
        // accumulate, + f32 bias (bf16-rounded), single bf16 cast.  Condition rows
        // pass f32 values; target rows pass bf16-valued f32 values (the vendor
        // casts the sampler x to model dtype bf16 before embedding).
        const int64_t in = kind == 0 ? 96 : 32;
        float* din = dmalloc<float>(q, (size_t)n * in);
        h2d(q, din, rows, (size_t)n * in * 4);
        bf16* dout = dmalloc<bf16>(q, (size_t)n * 5376);
        launch_patch_proj_f32(din, kind == 0 ? x.video_patch_w_bf32 : x.audio_patch_w_bf32,
                              kind == 0 ? x.video_patch_b_bf : x.audio_patch_b_bf, dout, n, in, 5376, q);
        d2h(q, out_bf16, dout, (size_t)n * 5376 * 2);
        sycl::free(din, q); sycl::free(dout, q);
    } else {
        // condition_proj (bf16 GEMM 5120->5376) then token_refiner (2 blocks + final norm)
        if (!p6_ensure_text_cap(x, n, q)) { x.last_err = "text scratch"; return -1; }
        bf16* din = dmalloc<bf16>(q, (size_t)n * 5120);
        h2d(q, din, rows, (size_t)n * 5120 * 2);
        {
            // phase-13c: f32-dst GEMM + f32 bias + single bf16 cast
            // (matches gold F.linear(x, w, bias) bit-exactly)
            float* acc = dmalloc<float>(q, (size_t)n * 5376);
            { Bf16GemmF32Bias g(n, 5120, 5376); g.run(din, x.cond_proj_w, acc); }
            // oneDNN's SYCL stream is not ordered with this in-order queue (phase 13b):
            // enqueue a trivial task so the following queue kernel sees the GEMM result.
            q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
            launch_bias_f32_to_bf16(acc, x.cond_proj_b, x.t_cond, n, 5376, q);
            sycl::free(acc, q);
        }
        // the token_refiner attention has NO RoPE in ComfyUI's model (Attention.forward
        // with rope_freqs=None): the QK RMSNorm+rope kernel gets identity cos=1, sin=0
        std::vector<float> ones((size_t)n * 48, 1.0f), zeros((size_t)n * 48, 0.0f);
        float* cosd = dmalloc<float>(q, (size_t)n * 48);
        float* sind = dmalloc<float>(q, (size_t)n * 48);
        h2d(q, cosd, ones.data(), ones.size() * 4);
        h2d(q, sind, zeros.data(), zeros.size() * 4);
        for (int i = 0; i < 2; ++i) p6_refiner_block(x, x.ref[i], x.t_cond, n, cosd, sind, q);
        launch_rmsnorm_bf16(x.t_cond, x.ref_final_norm, x.t_cond, n, 5376, EPS, q);
        q.wait();
        d2h(q, out_bf16, x.t_cond, (size_t)n * 5376 * 2);
        sycl::free(din, q);
        sycl::free(cosd, q); sycl::free(sind, q);
    }
    q.wait();
    if (ms) *ms = now_ms() - t0;
    return 0;
}

// upload the text-row RoPE tables [n_text,48] cos/sin used by the refiner
extern "C" int p6_text_rope(int h, int n_text, const float* cosf, const float* sinf) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    sycl::queue& q = x.c.q;
    if (n_text > x.t_cos_cap) {
        if (x.t_cos) { sycl::free(x.t_cos, q); sycl::free(x.t_sin, q); }
        x.t_cos = dmalloc<float>(q, (size_t)n_text * 48);
        x.t_sin = dmalloc<float>(q, (size_t)n_text * 48);
        x.t_cos_cap = n_text;
    }
    h2d(q, x.t_cos, cosf, (size_t)n_text * 48 * 4);
    h2d(q, x.t_sin, sinf, (size_t)n_text * 48 * 4);
    q.wait();
    return 0;
}

// 50-layer forward on the uploaded x, then the final layer on the given
// video/audio row index lists; outputs are f32 velocity rows [nv,96] /
// [na,32] (the same rows ComfyUI's FinalLayer produces).  ms -> ms of the
// 50 blocks (ms[1] = final layer ms).
extern "C" int p6_forward(int h, const int32_t* vid_rows, int nv, const int32_t* aud_rows, int na,
                          void* out_video_f32, void* out_audio_f32, double* ms) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.with_top) { x.last_err = "no final layer"; return -1; }
    sycl::queue& q = x.c.q;
    const int64_t S = x.c.w.S;
    std::vector<int32_t> vr(vid_rows, vid_rows + nv), ar(aud_rows, aud_rows + na);
    // device copies (per-call; small)
    int32_t* dvr = nullptr; int32_t* dar = nullptr;
    if (nv > 0) { dvr = dmalloc<int32_t>(q, nv); h2d(q, dvr, vid_rows, (size_t)nv * 4); }
    if (na > 0) { dar = dmalloc<int32_t>(q, na); h2d(q, dar, aud_rows, (size_t)na * 4); }
    // optional intermediate hidden-state dumps (debug/parity): P6_DUMP_DIR dir,
    // P6_DUMP_LAYERS comma list e.g. "0,1,2,49" (the state after that block index)
    const char* dump_dir = std::getenv("P6_DUMP_DIR");
    std::vector<std::string> dump_layers;
    if (dump_dir) {
        const char* dl = std::getenv("P6_DUMP_LAYERS");
        std::stringstream ss(dl ? dl : "0");
        std::string item;
        while (std::getline(ss, item, ',')) dump_layers.push_back(item);
    }
    // P6_LAYER_ONLY=L: run only block L (isolated per-layer parity: feed the gold's
    // input state and compare against the gold's output state)
    const char* layer_only = std::getenv("P6_LAYER_ONLY");
    const int Lonly = layer_only ? std::atoi(layer_only) : -1;
    double t0 = now_ms();
    for (int L = 0; L < x.nlayers; ++L) {
        if (Lonly >= 0 && L != Lonly) continue;
        run_block(x.c.dw.blocks[L], x.c.w, q);
        if (dump_dir) {
            bool want = false;
            for (auto& d : dump_layers) if (std::atoi(d.c_str()) == L) want = true;
            if (want) {
                q.wait();
                std::vector<uint16_t> hx((size_t)S * HIDDEN);
                d2h(q, hx.data(), x.c.w.x, hx.size() * 2);
                char fn[512]; snprintf(fn, sizeof(fn), "%s/xp6_layer_%d.bf16", dump_dir, L);
                FILE* f = fopen(fn, "wb"); if (f) { fwrite(hx.data(), 1, hx.size() * 2, f); fclose(f); }
        }
        }
    }
    q.wait();
    double tl = now_ms() - t0;
    // final layer: rows of x are the final-mod rows (video/audio segments only;
    // text rows are skipped by run_final_layer's index lists)
    FinalOut fo;
    double tf = now_ms();
    run_final_layer(x.c.dw, x.c.w, vr, ar, fo, q);
    tf = now_ms() - tf;
    if (nv > 0 && out_video_f32) memcpy(out_video_f32, fo.video.data(), (size_t)nv * VIDEO_OUT * 4);
    if (na > 0 && out_audio_f32) memcpy(out_audio_f32, fo.audio.data(), (size_t)na * AUDIO_OUT * 4);
    if (dvr) sycl::free(dvr, q);
    if (dar) sycl::free(dar, q);
    if (ms) { ms[0] = tl; ms[1] = tf; }
    return 0;
}

// ---------------------------------------------------------------------------
// Debug helper: stage 0 of block L — AdaLN tables (dump mod6), then the
// RMSNorm+mod+ConvRot prologue + qkv GEMM; writes qi8/qscale/qkv to host
// buffers for parity against the gold (ComfyUI) path.
// ---------------------------------------------------------------------------
extern "C" int p6_stage_qkv(int h, int L, void* out_qi8, void* out_qscale, void* out_qkv,
                            void* out_mod6, int64_t* dims) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    sycl::queue& q = x.c.q;
    ActWs& w = x.c.w;
    const int64_t S = w.S;
    const BlockWeights& bw = x.c.dw.blocks[L];
    adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
    adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
    launch_rmsnorm_mod_convrot_chunked(w.x, bw.n1, w.mod6[0], w.mod6[1], w.mod_row, w.qi8, w.qscale, S, HIDDEN, EPS, q);
    const char* impl = nullptr;
    xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, S, HIDDEN, 21504, &q, &impl);
    q.wait();
    if (out_qi8) q.memcpy(out_qi8, w.qi8, (size_t)S * 21504).wait();
    if (out_qscale) q.memcpy(out_qscale, w.qscale, (size_t)S * 4).wait();
    if (out_qkv) q.memcpy(out_qkv, w.qkv, (size_t)S * 21504 * 2).wait();
    if (out_mod6) {
        for (int i = 0; i < 6; ++i) {
            q.memcpy((uint8_t*)out_mod6 + (size_t)i * (size_t)w.M * 3 * HIDDEN * 2, w.mod6[i], (size_t)w.M * 3 * HIDDEN * 2).wait();
        }
    }
    if (dims) { dims[0] = S; dims[1] = w.M; }
    return 0;
}

// Debug: run one block L's steps manually, dumping intermediates to P6_STAGE_DIR if set.
// Returns per-step stats: the buffers are written as .bf16 files: qkv_rope, attn, delta1, x1,
// fc1, swiglu_q (int8 + scale), delta2, x2.
extern "C" int p6_stage_block(int h, int L, const char* dir) {
    if (h < 0 || h >= (int)g_p6.size() || !g_p6[h] || !g_p6[h]->is_open) return -1;
    P6Ctx& x = *g_p6[h];
    std::lock_guard<std::mutex> lk(x.mu);
    sycl::queue& q = x.c.q;
    ActWs& w = x.c.w;
    const int64_t S = w.S;
    const BlockWeights& bw = x.c.dw.blocks[L];
    auto dump = [&](const char* nm, const void* dev, size_t bytes) {
        if (!dir) return;
        std::vector<uint8_t> buf(bytes);
        d2h(q, buf.data(), dev, bytes);
        std::string fn = std::string(dir) + "/xp_" + nm;
        FILE* f = fopen(fn.c_str(), "wb"); if (f) { fwrite(buf.data(), 1, bytes, f); fclose(f); }
    };
    const float attn_scale = 1.0f / std::sqrt((float)HDIM);
    const char* impl = nullptr;
    adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
    adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
    launch_rmsnorm_mod_convrot_chunked(w.x, bw.n1, w.mod6[0], w.mod6[1], w.mod_row, w.qi8, w.qscale, S, HIDDEN, EPS, q);
    xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, S, HIDDEN, 21504, &q, &impl);
    dump("qkv_pre_rope.bf16", w.qkv, (size_t)S * 21504 * 2);
    launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf, w.sinf, S, HEADS, HDIM, ROT_DIM, EPS, q);
    dump("qkv_rope.bf16", w.qkv, (size_t)S * 21504 * 2);
    // Phase-7 debug: dump the qkv GEMM output (pre-rope) AND the convrot prologue input
    // (norm1+mod output) reconstructed on host from qi8*qscale would be rotated; so
    // materialise the un-rotated norm+mod value with a small kernel before rotation is
    // not available; instead dump qkv_pre_rope (above) + the attention input by
    // decoding the rotated qi8 into the rotated basis is not comparable; we compare
    // the *quantised* rotated h (qi8*qscale) vs gold h rotated (torch) in Python.
    launch_attn_p5(w.qkv, w.attn, S, HEADS, HDIM, attn_scale, &q);
    dump("attn.bf16", w.attn, (size_t)S * INNER * 2);
    launch_convrot_chunked(w.attn, w.qi8, w.qscale, S, INNER, q);
    dump("attn_q.i8", w.qi8, (size_t)S * INNER);
    dump("attn_qscale.f32", w.qscale, (size_t)S * 4);
    xpu_i8_gemm_bf16(w.qi8, bw.wo, w.qscale, bw.wso, 0, nullptr, nullptr, w.delta, S, INNER, HIDDEN, &q, &impl);
    dump("delta1.bf16", w.delta, (size_t)S * HIDDEN * 2);
    gated_residual_p5(w.delta, w.mod6[2], w.mod_row, w.x, S, HIDDEN, q);
    dump("x1.bf16", w.x, (size_t)S * HIDDEN * 2);
    // mlp input (norm2+mod) is produced inside the fused prologue; dump the quantised
    // rotated flavour (qi8*qscale) as *_qdeq for the Python side to compare after
    // rotating the gold reference.
    launch_rmsnorm_mod_convrot_chunked(w.x, bw.n2, w.mod6[3], w.mod6[4], w.mod_row, w.qi8, w.qscale, S, HIDDEN, EPS, q);
    dump("mlp_q.i8", w.qi8, (size_t)S * HIDDEN);
    dump("mlp_qscale.f32", w.qscale, (size_t)S * 4);
    xpu_i8_gemm_bf16(w.qi8, bw.wfc1, w.qscale, bw.wsfc1, 0, nullptr, nullptr, w.fc1, S, HIDDEN, 28672, &q, &impl);
    dump("fc1.bf16", w.fc1, (size_t)S * 28672 * 2);
    launch_swiglu_convrot_chunked(w.fc1, w.qi8, w.qscale, S, FFN, q);
    dump("swiglu_q.i8", w.qi8, (size_t)S * FFN);
    dump("swiglu_qscale.f32", w.qscale, (size_t)S * 4);
    xpu_i8_gemm_bf16(w.qi8, bw.wfc2, w.qscale, bw.wsfc2, 0, nullptr, nullptr, w.delta, S, FFN, HIDDEN, &q, &impl);
    dump("delta2.bf16", w.delta, (size_t)S * HIDDEN * 2);
    gated_residual_p5(w.delta, w.mod6[5], w.mod_row, w.x, S, HIDDEN, q);
    dump("x2.bf16", w.x, (size_t)S * HIDDEN * 2);
    q.wait();
    return 0;
}
