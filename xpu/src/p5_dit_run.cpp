// xuan → Intel XPU phase-5: 50-layer H3 DiT forward + final layer (real checkpoint).
//
// This driver loads the real pruned INT8 ConvRot checkpoint
//   /home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/
//       minimax_h3_ref2va_pruned_int8_convrot.safetensors
// (mmap, read-only) and runs the complete 50-block DiT loop on the B70 with the
// phase-3/4 XPU building blocks:
//   * per-layer AdaLN (curve lookup once per forward + per-layer F16 GEMV +
//     split6 -> 6 modulation tables)                           [adaln_xpu.cpp]
//   * fused RMSNorm+mod+ConvRot / SwiGLU+ConvRot / ConvRot prologues [fused_prologue_esimd.cpp]
//   * oneDNN scaled INT8 GEMM (primitive cache reused by all layers) [xpu_i8_gemm.cpp]
//   * QK RMSNorm + split-half RoPE (in place, chunked launches)
//   * dense attention: omni lgrf_sdp sidecar bridge (S%16==0) else the phase-4
//     v1 joint_matrix kernel                                 [attn_omni_bridge.cpp]
//   * gated residual
//   * final layer: RMSNorm (bf16 intermediate rounding as ComfyUI/xuan) +
//     mod from the final F16 10752x8 adaln_proj + fp32 video_out [96] /
//     audio_out [32] projections
// Weights: the checkpoint stores every `weight` as plain int8 + per-channel
// `weight_scale` (unrotated basis); p5_weight_rotate.cpp rotates each linear
// weight in place on the XPU (FWHT G=256 + rowwise requant) at load time.
//
// Commands (env P5_DIR = data dir, P5_S = sequence length, P5_NLAYERS, P5_ITERS):
//   rotate-check  compare the XPU rotation of block-0 qkv against the phase-3
//                 torch-rotated b0_wqkv_rot.i8 / b0_wqkv_rot_ws.f32
//   layers-check  N layers forward vs the torch fp32 reference dumps
//                 (ref_layer{L}.f32 written by make_p5_real.py)
//   layers-bench  N layers loop timing (median, load time, oneDNN hits)
//   final-check   final layer parity vs ref_final_{video,audio}.f32
//   forward       50 layers + final layer end-to-end: timing + parity vs
//                 ref_layer49.f32 / ref_final_*.f32 when present
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "xpu_i8_gemm.cpp"
#include "fused_prologue_esimd.cpp"
#include "adaln_xpu.cpp"
#include "attn_dense_sycl.cpp"
#include "attn_flash_sycl.cpp"
#include "attn_dense_fast.cpp"
#include "attn_dense_fast32.cpp"
#include "attn_omni_bridge.cpp"
#include "attn_p7_bridge.cpp"
#include "p5_weight_rotate.cpp"
#include "p5_safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xuan_xpu;
using namespace xuan_xpu_p5;
using bf16 = sycl::ext::oneapi::bfloat16;

// ------------------------------- H3 constants (this checkpoint) ------------
static constexpr int64_t HIDDEN = 5376, HEADS = 56, HDIM = 128, INNER = HEADS * HDIM, FFN = 14336;
static constexpr int64_t NLAYERS = 50;
static constexpr int64_t ROT_DIM = 96;
static constexpr float EPS = 1e-5f;
static constexpr int64_t ADALN_N = 96768;   // 6 * 3 * HIDDEN
static constexpr int64_t FINAL_N = 10752;   // 2 * HIDDEN
static constexpr int64_t VIDEO_OUT = 96, AUDIO_OUT = 32;

static const char* CKPT_DEFAULT =
    "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors";

// ------------------------------- misc helpers ------------------------------
static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
static void readfile(const std::string& p, void* dst, size_t n) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(3); }
    size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
}
static void writefile(const std::string& p, const void* src, size_t n) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) return;
    fwrite(src, 1, n, f); fclose(f);
}
static bool file_exists(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false; fclose(f); return true;
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)a[i] * (double)a[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}
static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}
static bool all_finite(const std::vector<float>& a) {
    for (float v : a) if (!std::isfinite(v)) return false;
    return true;
}
static std::vector<float> bf16_to_f32v(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) { uint32_t u = (uint32_t)v[i] << 16; float f; memcpy(&f, &u, 4); o[i] = f; }
    return o;
}
template <typename T> static T* dmalloc(sycl::queue& q, size_t n) { return sycl::malloc_device<T>(n, q); }
static void h2d(sycl::queue& q, void* dst, const void* src, size_t bytes) { q.memcpy(dst, src, bytes).wait(); }
// copy a safetensors tensor to device memory: buffered pread -> host buffer -> memcpy.
// (pread is ~50x faster than touching the mmap on cold pages on the B70 host.)
static bool h2d_tensor(const SafetensorsMap& st, const StTensor& t, void* dev_dst, sycl::queue& q) {
    std::vector<char> buf((size_t)t.bytes);
    if (!st.read_into(t, buf.data())) return false;
    q.memcpy(dev_dst, buf.data(), (size_t)t.bytes).wait();
    return true;
}
static void d2h(sycl::queue& q, void* dst, const void* src, size_t bytes) { q.memcpy(dst, src, bytes).wait(); }
static std::vector<float> load_f32_file(const std::string& p, size_t n) {
    std::vector<float> h(n); readfile(p, h.data(), n * 4); return h;
}
static std::vector<uint16_t> load_bf16_file(const std::string& p, size_t n) {
    std::vector<uint16_t> h(n); readfile(p, h.data(), n * 2); return h;
}
static std::vector<int32_t> load_i32_file(const std::string& p, size_t n) {
    std::vector<int32_t> h(n); readfile(p, h.data(), n * 4); return h;
}
static std::vector<int32_t> expand_mod_rows(const std::vector<int32_t>& seg, int64_t S) {
    std::vector<int32_t> r(S, -1);
    for (size_t i = 0; i + 2 < seg.size(); i += 3)
        for (int32_t j = seg[i]; j < seg[i + 1] && j < S; ++j) r[j] = seg[i + 2];
    return r;
}
static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

// ------------------------------- weight blocks -----------------------------
// All 50 blocks live in device memory at once (19.4 GB of int8 weights).
struct BlockWeights {
    int8_t *wqkv = nullptr, *wo = nullptr, *wfc1 = nullptr, *wfc2 = nullptr;
    float *wsqkv = nullptr, *wso = nullptr, *wsfc1 = nullptr, *wsfc2 = nullptr;
    bf16 *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr;
    uint16_t *aw = nullptr, *ab = nullptr;  // f16 adaln GEMV weight/bias [96768,8]/[96768]
};

struct DitWeights {
    std::vector<BlockWeights> blocks;
    float *ttable = nullptr;               // [1025,8]
    // final layer
    bf16 *final_norm = nullptr;            // [hidden]
    uint16_t *final_aw = nullptr, *final_ab = nullptr;  // f16 [10752,8]/[10752]
    float *video_out_w = nullptr, *video_out_b = nullptr;  // [96,hidden]/[96]
    float *audio_out_w = nullptr, *audio_out_b = nullptr;  // [32,hidden]/[32]
};

// load one [N,K] int8 weight + scale: h2d copym, then rotate in place on XPU
static bool load_rot_weight(SafetensorsMap& st, const std::string& name, int64_t N, int64_t K,
                            int8_t** w, float** ws, sycl::queue& q, double* t_rot_ms) {
    const StTensor* tw = st.find(name + ".weight");
    const StTensor* ts = st.find(name + ".weight_scale");
    if (!tw || !ts) { fprintf(stderr, "missing tensor %s.weight/.weight_scale\n", name.c_str()); return false; }
    if (tw->dtype != "I8" || ts->dtype != "F32" || tw->shape.size() != 2 || tw->shape[0] != N || tw->shape[1] != K) {
        fprintf(stderr, "unexpected %s.weight shape/dtype %s %lldx%lld\n", name.c_str(), tw->dtype.c_str(), (long long)tw->shape[0], (long long)tw->shape[1]);
        return false;
    }
    *w = dmalloc<int8_t>(q, (size_t)N * K);
    float* sin = dmalloc<float>(q, (size_t)N);
    *ws = dmalloc<float>(q, (size_t)N);
    { std::vector<int8_t> hbuf((size_t)N * K);
      if (!st.read_into(name + ".weight", hbuf.data())) return false;
      q.memcpy(*w, hbuf.data(), (size_t)N * K).wait(); }
    { std::vector<float> hbuf((size_t)N);
      if (!st.read_into(name + ".weight_scale", hbuf.data())) return false;
      q.memcpy(sin, hbuf.data(), (size_t)N * 4).wait(); }
    // Phase-6 fix (XPU_PORT_PHASE6.md §5): the checkpoint's int8 weights are ALREADY in the
    // ConvRot (regular-Hadamard, G=256) rotated basis — the ComfyUI/comfy_kitchen and xuan
    // consumers use the stored int8 weights as-is and only rotate the activation online
    // (x -> x@H, then GEMM against the stored weight).  Phase 3..5 rotated the weights
    // again at load, which cancels the rotation on the activation side (y = x @ W_stored^T
    // instead of (x@H) @ W_stored^T) — a different linear operator.  Default is now the
    // correct stored-basis mode; P6_WEIGHT_ROTATE=1 restores the old phase-3..5 behaviour
    // (for reproducing the phase-3..5 parity numbers).
    const char* wr = std::getenv("P6_WEIGHT_ROTATE");
    const bool rotate = wr && std::atoi(wr) != 0;
    if (rotate) {
        double t0 = now_ms();
        if (launch_weight_rotate_i8(*w, sin, *ws, N, K, &q) != 0) return false;
        q.wait();
        if (t_rot_ms) *t_rot_ms += now_ms() - t0;
    } else {
        // use the stored per-row weight_scale as-is (dequant of the stored int8 basis)
        q.memcpy(*ws, sin, (size_t)N * 4).wait();
    }
    sycl::free(sin, q);
    return true;
}
static bool load_bf16(SafetensorsMap& st, const std::string& name, int64_t n, bf16** out, sycl::queue& q) {
    const StTensor* t = st.find(name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name.c_str()); return false; }
    const int64_t cnt = SafetensorsMap::numel(*t);
    if (cnt != n) { fprintf(stderr, "tensor %s numel %lld != %lld\n", name.c_str(), (long long)cnt, (long long)n); return false; }
    *out = dmalloc<bf16>(q, (size_t)n);
    return h2d_tensor(st, *t, *out, q);
}

// ------------------------------- activation workspace ----------------------
struct ActWs {
    int64_t S = 0, M = 0;  // M = number of unique t values
    bf16 *x = nullptr;     // [S, hidden] in/out
    bf16 *qkv = nullptr;   // [S, 3*inner]
    bf16 *attn = nullptr;  // [S, inner]
    bf16 *fc1 = nullptr;   // [S, 2*ffn]
    bf16 *delta = nullptr; // [S, hidden]
    int8_t* qi8 = nullptr; // [S, 21504]
    float* qscale = nullptr;  // [S]
    int32_t* mod_row = nullptr;  // [S]
    bf16* mod6[6] = {nullptr};
    float* raw_adaln = nullptr;  // [M*3, 6*hidden]
    float* te = nullptr;         // [M, 8]
    float *cosf = nullptr, *sinf = nullptr;  // [S, 48]
    float* tvals = nullptr;      // [M]
    int32_t* final_mod_row = nullptr;  // [S] final-layer mod row (t_row) or -1
};

static void alloc_ws(ActWs& w, sycl::queue& q, int64_t S, int64_t M, int64_t final_mod_rows_total) {
    w.S = S; w.M = M;
    w.x = dmalloc<bf16>(q, (size_t)S * HIDDEN);
    w.qkv = dmalloc<bf16>(q, (size_t)S * 3 * INNER);
    w.attn = dmalloc<bf16>(q, (size_t)S * INNER);
    w.fc1 = dmalloc<bf16>(q, (size_t)S * 2 * FFN);
    w.delta = dmalloc<bf16>(q, (size_t)S * HIDDEN);
    w.qi8 = dmalloc<int8_t>(q, (size_t)S * 21504);
    w.qscale = dmalloc<float>(q, (size_t)S);
    w.mod_row = dmalloc<int32_t>(q, (size_t)S);
    for (int i = 0; i < 6; ++i) w.mod6[i] = dmalloc<bf16>(q, (size_t)M * 3 * HIDDEN);
    w.raw_adaln = dmalloc<float>(q, (size_t)M * 3 * ADALN_N);
    w.te = dmalloc<float>(q, (size_t)M * 8);
    w.cosf = dmalloc<float>(q, (size_t)S * 48);
    w.sinf = dmalloc<float>(q, (size_t)S * 48);
    w.tvals = dmalloc<float>(q, (size_t)M);
    w.final_mod_row = dmalloc<int32_t>(q, (size_t)S);
    (void)final_mod_rows_total;
}

// ------------------------------- kernels (from phase 3, chunked) -----------
// QK RMSNorm + split-half RoPE in place.  Row-chunked so that no single launch
// exceeds ~98304 work-items (phase-3 note: huge single launches on B70 fault
// sporadically).  Grid per chunk = rows * 2 * H work-items.
static void launch_qk_rmsnorm_rope_chunked(bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                           const float* cos_f, const float* sin_f, int64_t S,
                                           int64_t H, int64_t D, int64_t rot_dim, float eps,
                                           sycl::queue& q) {
    const int64_t half_rot = rot_dim >> 1;
    const int64_t max_rows = std::max<int64_t>(1, 98304 / (2 * H));  // <= 98304 work-items
    for (int64_t r0 = 0; r0 < S; r0 += max_rows) {
        const int64_t rows = std::min(max_rows, S - r0);
        const int64_t total = rows * 2 * H;
        bf16* qkv_c = qkv + r0 * 3 * H * D;
        const float* cos_c = cos_f + r0 * half_rot;
        const float* sin_c = sin_f + r0 * half_rot;
        q.submit([&](sycl::handler& h) {
            h.parallel_for<std::integral_constant<int, 9873>>(sycl::range<1>((size_t)total), [=](sycl::id<1> id) {
                const int64_t gidx = id[0], s = gidx / (2 * H), qk_h = gidx % (2 * H);
                const bf16* nw = (qk_h >= H) ? k_norm_w : q_norm_w;
                bf16* head = qkv_c + s * (3 * H * D) + qk_h * D;
                float buf[256]; float sq = 0.0f;
                for (int64_t d = 0; d < D; ++d) { float v = (float)head[d]; buf[d] = v; sq += v * v; }
                const float rstd = 1.0f / sycl::sqrt(sq / (float)D + eps);
                // phase-13d: match the vendor comfy_kitchen rms_rope_split_half_
                // arithmetic (eager reference, verified 7e-6): the RMSNorm output is
                // materialised to bf16 first, the rotation table cos/sin are bf16,
                // the first product x*c is rounded to bf16, then the addcmul with
                // x1*(-s) happens in f32 and rounds once.  (was: f32 norm, f32
                // cos/sin, f32 products -> 6.5e-4 off the vendor qkv_rope, which the
                // huge L49 logits amplify to 5.7e-2 in the attention branch.)
                for (int64_t d = 0; d < D; ++d) buf[d] = (float)(bf16)(buf[d] * rstd * (float)nw[d]);
                const float* crow = cos_c + s * half_rot;
                const float* srow = sin_c + s * half_rot;
                for (int64_t j = 0; j < half_rot; ++j) {
                    const float c = (float)(bf16)crow[j];
                    const float sn = (float)(bf16)srow[j];
                    const float x0 = buf[j], x1 = buf[j + half_rot];
                    const float p0 = (float)(bf16)(x0 * c);
                    const float p1 = (float)(bf16)(x1 * c);
                    head[j] = (bf16)(p0 + x1 * (-sn));
                    head[j + half_rot] = (bf16)(p1 + x0 * sn);
                }
                for (int64_t d = rot_dim; d < D; ++d) head[d] = (bf16)buf[d];
            });
        });
    }
}

// gated residual: x[m,n] = bf16(x[m,n] + delta[m,n]*gate[mod_row[m], n])
static void gated_residual_p5(const bf16* delta, const bf16* gate_table, const int32_t* mod_row,
                              bf16* x, int64_t M, int64_t N, sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 9874>>(sycl::range<2>((size_t)M, (size_t)((N + 7) / 8)), [=](sycl::id<2> id) {
            const int64_t m = id[0], n0 = (int64_t)id[1] * 8;
            const int32_t mr = mod_row[m]; if (mr < 0) return;
            for (int64_t i = 0; i < 8 && n0 + i < N; ++i) {
                float dv = (float)delta[m * N + n0 + i], gv = (float)gate_table[(int64_t)mr * N + n0 + i], xv = (float)x[m * N + n0 + i];
                x[m * N + n0 + i] = (bf16)(xv + dv * gv);
            }
        });
    });
}

// chunked prologue launches (row blocks of at most 8192 rows -> <=65536 work-items at WG=8)
static constexpr int64_t PROLOGUE_ROW_CHUNK = 8192;
static void launch_rmsnorm_mod_convrot_chunked(const bf16* x, const bf16* norm_w,
                                               const bf16* shift_table, const bf16* scale_table,
                                               const int32_t* mod_row, int8_t* out_q, float* out_scale,
                                               int64_t S, int64_t K, float eps, sycl::queue& q) {
    for (int64_t r0 = 0; r0 < S; r0 += PROLOGUE_ROW_CHUNK) {
        const int64_t rows = std::min(PROLOGUE_ROW_CHUNK, S - r0);
        launch_fused_rmsnorm_mod_convrot_quant_i8(x + r0 * K, norm_w, shift_table, scale_table,
                                                  mod_row + r0, out_q + r0 * K, out_scale + r0,
                                                  rows, K, 256, eps, &q);
    }
}
static void launch_swiglu_convrot_chunked(const bf16* fc1, int8_t* out_q, float* out_scale,
                                          int64_t S, int64_t K_half, sycl::queue& q) {
    for (int64_t r0 = 0; r0 < S; r0 += PROLOGUE_ROW_CHUNK) {
        const int64_t rows = std::min(PROLOGUE_ROW_CHUNK, S - r0);
        launch_fused_swiglu_convrot_quant_i8(fc1 + r0 * 2 * K_half, out_q + r0 * K_half,
                                             out_scale + r0, rows, K_half, 256, &q);
    }
}
static void launch_convrot_chunked(const bf16* x, int8_t* out_q, float* out_scale, int64_t S,
                                   int64_t K, sycl::queue& q) {
    for (int64_t r0 = 0; r0 < S; r0 += PROLOGUE_ROW_CHUNK) {
        const int64_t rows = std::min(PROLOGUE_ROW_CHUNK, S - r0);
        launch_convrot_quant_i8_fused(x + r0 * K, out_q + r0 * K, out_scale + r0, rows, K, 256, false, &q);
    }
}

// attention dispatch: omni sidecar when exact (S%16==0, D=128) else phase-4 v1 kernel
// Phase-7: P5_ATTN=f16 selects the omni sidecar's fp16-input kernels
// (sdp_fp16 / sdp_fp16_fast; fp16 SxV accumulator instead of bf16) via
// attn_p7_bridge.cpp.  P7_ATTN_F16_FAST=1 picks sdp_fp16_fast.  The bf16
// accumulator in omni sidecar is the precision bottleneck at S~4.7k
// (3.66e-2 vs fp32 on real q/k/v); the fp16 kernels measure 3.4e-3.
static int p5_attn_impl() {
    const char* e = std::getenv("P5_ATTN");
    if (!e) return 3;  // omni by default (with fallback)
    if (std::strcmp(e, "v1") == 0) return 1;
    if (std::strcmp(e, "v2") == 0) return 5;   // phase-13c: dense_fast32 (32x64x32 XMX tiles)
    if (std::strcmp(e, "f16") == 0) return 4;
    return 3;
}
static int p7_attn_f16_variant() {
    const char* e = std::getenv("P7_ATTN_F16_FAST");
    return (e && std::atoi(e) != 0) ? 1 : 0;
}
static void launch_attn_p5(const bf16* qkv, bf16* out, int64_t S, int64_t H, int64_t D, float scale, sycl::queue* q) {
    const int impl = p5_attn_impl();
    if (impl == 4) {
        if (D == 128 && (H * D) % 8 == 0) {
            if (xuan_xpu_p7::launch_attn_fp16(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, p7_attn_f16_variant(), q) == 0) return;
            std::fprintf(stderr, "[attn] fp16 sidecar failed (%s); fallback to v1\n", xuan_xpu_p7::p7_attn_fp16_error());
        }
        launch_attn_dense_fast(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, q);
        return;
    }
    if (impl == 5) {   // phase-13c: dense_fast32 (bf16 flash, 32x64x32 tiles)
        launch_attn_dense_fast32(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, q);
        return;
    }
    if (impl == 3) {
        if (((S % 16) == 0) && D == 128) {
            if (launch_attn_omni(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, q) == 0) return;
            std::fprintf(stderr, "[attn] omni sidecar failed (%s); fallback to v1\n", omni_sdp_error());
        }
        launch_attn_dense_fast(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, q);
    } else {
        launch_attn_dense_fast(qkv, out, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, q);
    }
}

// ------------------------------- one H3 DiT block --------------------------
static void run_block(const BlockWeights& bw, ActWs& w, sycl::queue& q) {
    const int64_t S = w.S;
    const float attn_scale = 1.0f / std::sqrt((float)HDIM);
    const char* impl = nullptr;
    // AdaLN for this layer: lookup (t_emb already computed in w.te) -> GEMV -> split6
    adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, (int)w.M, ADALN_N, 8, q);
    adaln_split6(w.raw_adaln, w.mod6, (int)(w.M * 3), HIDDEN, q);
    bf16* shift_msa = w.mod6[0]; bf16* scale_msa = w.mod6[1]; bf16* gate_msa = w.mod6[2];
    bf16* shift_mlp = w.mod6[3]; bf16* scale_mlp = w.mod6[4]; bf16* gate_mlp = w.mod6[5];
    // 1) norm1 + mod + ConvRot -> wqkv
    launch_rmsnorm_mod_convrot_chunked(w.x, bw.n1, shift_msa, scale_msa, w.mod_row, w.qi8, w.qscale, S, HIDDEN, EPS, q);
    xpu_i8_gemm_bf16(w.qi8, bw.wqkv, w.qscale, bw.wsqkv, 0, nullptr, nullptr, w.qkv, S, HIDDEN, 21504, &q, &impl);
    // 2) QK RMSNorm + RoPE in place
    launch_qk_rmsnorm_rope_chunked(w.qkv, bw.qn, bw.kn, w.cosf, w.sinf, S, HEADS, HDIM, ROT_DIM, EPS, q);
    // 3) dense attention
    launch_attn_p5(w.qkv, w.attn, S, HEADS, HDIM, attn_scale, &q);
    // 4) attn_out ConvRot -> wo -> gated residual 1
    launch_convrot_chunked(w.attn, w.qi8, w.qscale, S, INNER, q);
    xpu_i8_gemm_bf16(w.qi8, bw.wo, w.qscale, bw.wso, 0, nullptr, nullptr, w.delta, S, INNER, HIDDEN, &q, &impl);
    gated_residual_p5(w.delta, gate_msa, w.mod_row, w.x, S, HIDDEN, q);
    // 5) norm2 + mod -> wfc1
    launch_rmsnorm_mod_convrot_chunked(w.x, bw.n2, shift_mlp, scale_mlp, w.mod_row, w.qi8, w.qscale, S, HIDDEN, EPS, q);
    xpu_i8_gemm_bf16(w.qi8, bw.wfc1, w.qscale, bw.wsfc1, 0, nullptr, nullptr, w.fc1, S, HIDDEN, 28672, &q, &impl);
    // 6) SwiGLU + ConvRot -> wfc2 -> gated residual 2
    launch_swiglu_convrot_chunked(w.fc1, w.qi8, w.qscale, S, FFN, q);
    xpu_i8_gemm_bf16(w.qi8, bw.wfc2, w.qscale, bw.wsfc2, 0, nullptr, nullptr, w.delta, S, FFN, HIDDEN, &q, &impl);
    gated_residual_p5(w.delta, gate_mlp, w.mod_row, w.x, S, HIDDEN, q);
}

// ------------------------------- final layer --------------------------------
// FinalLayer (ComfyUI comfy/ldm/minimax/model.py FinalLayer + xuan
// h3_modules.hip final_modulate_to_f32_kernel semantics):
//   adaln_proj: f16 [10752,8] GEMV -> [M, 2*hidden] = [shift | scale] (per unique t)
//   modulate:   h = bf16(rmsnorm_bf16(x) * bf16(1 + scale_f32->bf16) + shift_f32->bf16)
//   video_out:  fp32 [96, hidden] linear -> [rows, 96]
//   audio_out:  fp32 [32, hidden] linear -> [rows, 32]
static void launch_final_modulate(const bf16* x, const bf16* norm_w, const float* raw_adaln,
                                  const int32_t* final_mod_row, float* out_mod, int64_t rows,
                                  int64_t hidden, float eps, sycl::queue& q) {
    // one work-group (64 threads) per row: reduce sum of squares, then modulate
    const int WG = 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cred(sycl::range<1>(WG), h);
        h.parallel_for<std::integral_constant<int, 9875>>(sycl::nd_range<1>(sycl::range<1>((size_t)rows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t r = (int64_t)item.get_group(0);
                const int64_t tid = (int64_t)item.get_local_id(0);
                const int32_t mr = final_mod_row[r];
                const bf16* xr = x + r * hidden;
                float* orow = out_mod + r * hidden;
                if (mr < 0) {  // text rows have no final-layer modulation (skipped by the final head)
                    for (int64_t c = tid; c < hidden; c += WG) orow[c] = 0.0f;
                    return;
                }
                float sq = 0.0f;
                for (int64_t c = tid; c < hidden; c += WG) { float v = (float)xr[c]; sq += v * v; }
                cred[tid] = sq;
                sycl::group_barrier(item.get_group());
                float total = 0.0f;
                for (int i = 0; i < WG; ++i) total += cred[i];
                sycl::group_barrier(item.get_group());
                const float rstd = 1.0f / sycl::sqrt(total / (float)hidden + eps);
                const float* shift_row = raw_adaln + (int64_t)mr * (2 * hidden);
                const float* scale_row = shift_row + hidden;
                for (int64_t c = tid; c < hidden; c += WG) {
                    float v = (float)xr[c];
                    float wf = (float)norm_w[c];
                    // exact BF16 intermediate rounding (as xuan final_modulate_to_f32_kernel / ComfyUI FinalLayer)
                    float norm_bf16 = (float)(bf16)((v * rstd) * wf);
                    float sc_bf16 = (float)(bf16)(1.0f + scale_row[c]);
                    float prod_bf16 = (float)(bf16)(norm_bf16 * sc_bf16);
                    float res_bf16 = (float)(bf16)(prod_bf16 + shift_row[c]);
                    orow[c] = res_bf16;
                }
            });
    });
}

// out[rows, OUT] f32 = out_bias[n] + sum_k h[rows,k] f32 * w[n,k] f32
// one work-item per (row, out col): OUT is small (96 / 32) and rows <= S.
static void launch_final_linear(const float* h, const float* w, const float* bias, float* out,
                                int64_t rows, int64_t K, int64_t OUT, sycl::queue& q) {
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 9876>>(sycl::range<2>((size_t)rows, (size_t)OUT), [=](sycl::id<2> id) {
            const int64_t r = (int64_t)id[0], n = (int64_t)id[1];
            float acc = bias ? bias[n] : 0.0f;
            const float* hr = h + r * K;
            const float* wr = w + n * K;
            for (int64_t k = 0; k < K; ++k) acc += hr[k] * wr[k];
            out[r * OUT + n] = acc;
        });
    });
}

// Final-layer modulation rows: rows belonging to video/audio segments.  The
// caller builds `seg_rows` as (start, stop, t_row) triples for the video and
// audio segments; text rows are left as -1 and skipped.
struct FinalOut {
    std::vector<float> video;  // [n_video, 96] f32
    std::vector<float> audio;  // [n_audio, 32] f32
};

static void run_final_layer(const DitWeights& dw, ActWs& w, const std::vector<int32_t>& vid_seg_rows,
                            const std::vector<int32_t>& aud_seg_rows, FinalOut& fo, sycl::queue& q) {
    const int64_t S = w.S;
    const int64_t M = w.M;
    // device copies of the row index lists (kernel captures must be device-copyable)
    int32_t* dv_rows = nullptr;
    int32_t* da_rows = nullptr;
    if (!vid_seg_rows.empty()) { dv_rows = dmalloc<int32_t>(q, vid_seg_rows.size()); h2d(q, dv_rows, vid_seg_rows.data(), vid_seg_rows.size() * 4); }
    if (!aud_seg_rows.empty()) { da_rows = dmalloc<int32_t>(q, aud_seg_rows.size()); h2d(q, da_rows, aud_seg_rows.data(), aud_seg_rows.size() * 4); }
    // final adaln GEMV: te [M,8] f16 W [10752,8] -> raw [M, 10752] f32
    float* raw_final = dmalloc<float>(q, (size_t)M * FINAL_N);
    adaln_linear_f16(w.te, dw.final_aw, dw.final_ab, raw_final, (int)M, FINAL_N, 8, q);
    q.wait();
    // apply the modulation to every row that has a final mod row (video and audio rows)
    const int64_t n_rows = S;
    float* mod_buf = dmalloc<float>(q, (size_t)n_rows * HIDDEN);
    launch_final_modulate(w.x, dw.final_norm, raw_final, w.final_mod_row, mod_buf, n_rows, HIDDEN, EPS, q);
    q.wait();
    // video segment rows
    const int64_t nv = (int64_t)vid_seg_rows.size();
    const int64_t na = (int64_t)aud_seg_rows.size();
    fo.video.assign((size_t)nv * VIDEO_OUT, 0.0f);
    fo.audio.assign((size_t)na * AUDIO_OUT, 0.0f);
    if (nv > 0) {
        // gather rows of mod_buf for the video segment into contiguous [nv, hidden]
        float* hv = dmalloc<float>(q, (size_t)nv * HIDDEN);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<std::integral_constant<int, 9877>>(sycl::range<1>((size_t)nv * HIDDEN), [=](sycl::id<1> i) {
                const int64_t k = (int64_t)i[0]; const int64_t r = k / HIDDEN, c = k % HIDDEN;
                hv[k] = mod_buf[(int64_t)dv_rows[r] * HIDDEN + c];
            });
        });
        float* ov = dmalloc<float>(q, (size_t)nv * VIDEO_OUT);
        launch_final_linear(hv, dw.video_out_w, dw.video_out_b, ov, nv, HIDDEN, VIDEO_OUT, q);
        d2h(q, fo.video.data(), ov, (size_t)nv * VIDEO_OUT * 4);
        sycl::free(hv, q); sycl::free(ov, q);
    }
    if (na > 0) {
        float* ha = dmalloc<float>(q, (size_t)na * HIDDEN);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<std::integral_constant<int, 9878>>(sycl::range<1>((size_t)na * HIDDEN), [=](sycl::id<1> i) {
                const int64_t k = (int64_t)i[0]; const int64_t r = k / HIDDEN, c = k % HIDDEN;
                ha[k] = mod_buf[(int64_t)da_rows[r] * HIDDEN + c];
            });
        });
        float* oa = dmalloc<float>(q, (size_t)na * AUDIO_OUT);
        launch_final_linear(ha, dw.audio_out_w, dw.audio_out_b, oa, na, HIDDEN, AUDIO_OUT, q);
        d2h(q, fo.audio.data(), oa, (size_t)na * AUDIO_OUT * 4);
        sycl::free(ha, q); sycl::free(oa, q);
    }
    q.wait();
    sycl::free(raw_final, q);
    sycl::free(mod_buf, q);
    if (dv_rows) sycl::free(dv_rows, q);
    if (da_rows) sycl::free(da_rows, q);
}

// ------------------------------- data loading ------------------------------
struct LoadedData {
    std::vector<int32_t> seg;     // triples
    int64_t S = 0, M = 0;
    std::vector<float> tvals, ttable, cosf, sinf;
    std::vector<uint16_t> xbf;
};

static bool load_data_dir(const std::string& dir, LoadedData& d, std::string* err) {
    const std::string meta = dir + "/meta.txt";
    FILE* f = fopen(meta.c_str(), "rb");
    if (!f) { if (err) *err = "no meta.txt in " + dir; return false; }
    long S = 0, M = 0, nseg = 0;
    if (fscanf(f, "%ld %ld %ld", &S, &M, &nseg) != 3) { fclose(f); if (err) *err = "bad meta"; return false; }
    fclose(f);
    d.S = S; d.M = M;
    d.seg = load_i32_file(dir + "/seg.i32", (size_t)nseg * 3);
    d.tvals = load_f32_file(dir + "/tvals.f32", (size_t)M);
    d.ttable = load_f32_file(dir + "/ttable.f32", 1025 * 8);
    d.cosf = load_f32_file(dir + "/cos.f32", (size_t)S * 48);
    d.sinf = load_f32_file(dir + "/sin.f32", (size_t)S * 48);
    d.xbf = load_bf16_file(dir + "/x.bf16", (size_t)S * HIDDEN);
    return true;
}

// Load the weights of `nlayers` blocks (0..nlayers-1) into device memory, with
// on-XPU rotation; returns the elapsed milliseconds of the load+rotate step.
static bool load_weights(SafetensorsMap& st, DitWeights& dw, int nlayers, sycl::queue& q,
                         double* load_ms, double* rot_ms, bool with_top) {
    double t0 = now_ms(), trot = 0;
    dw.blocks.resize(nlayers);
    for (int L = 0; L < nlayers; ++L) {
        const std::string p = "blocks." + std::to_string(L) + ".";
        BlockWeights& b = dw.blocks[L];
        if (!load_rot_weight(st, p + "attn.qkv_proj", 21504, HIDDEN, &b.wqkv, &b.wsqkv, q, &trot)) return false;
        if (!load_rot_weight(st, p + "attn.out_proj", HIDDEN, INNER, &b.wo, &b.wso, q, &trot)) return false;
        if (!load_rot_weight(st, p + "mlp.fc1", 28672, HIDDEN, &b.wfc1, &b.wsfc1, q, &trot)) return false;
        if (!load_rot_weight(st, p + "mlp.fc2", HIDDEN, FFN, &b.wfc2, &b.wsfc2, q, &trot)) return false;
        if (!load_bf16(st, p + "norm1.weight", HIDDEN, &b.n1, q)) return false;
        if (!load_bf16(st, p + "norm2.weight", HIDDEN, &b.n2, q)) return false;
        if (!load_bf16(st, p + "attn.q_norm.weight", HDIM, &b.qn, q)) return false;
        if (!load_bf16(st, p + "attn.k_norm.weight", HDIM, &b.kn, q)) return false;
        {
            const StTensor* tw = st.find(p + "adaln_proj.linear.weight");
            const StTensor* tb = st.find(p + "adaln_proj.linear.bias");
            if (!tw || !tb || tw->dtype != "F16" || tb->dtype != "F16") { fprintf(stderr, "missing adaln %d\n", L); return false; }
            b.aw = dmalloc<uint16_t>(q, (size_t)ADALN_N * 8);
            b.ab = dmalloc<uint16_t>(q, (size_t)ADALN_N);
            if (!h2d_tensor(st, *tw, b.aw, q) || !h2d_tensor(st, *tb, b.ab, q)) return false;
        }
    }
    {
        // the curve table is always needed: t_emb (per unique t) is the AdaLN input
        const StTensor* tt = st.find("adaln_t_table");
        if (!tt) return false;
        dw.ttable = dmalloc<float>(q, 1025 * 8);
        if (!h2d_tensor(st, *tt, dw.ttable, q)) return false;
    }
    if (with_top) {
        if (!load_bf16(st, "final_layer.norm.weight", HIDDEN, &dw.final_norm, q)) return false;
        {
            const StTensor* tw = st.find("final_layer.adaln_proj.linear.weight");
            const StTensor* tb = st.find("final_layer.adaln_proj.linear.bias");
            if (!tw || !tb) return false;
            dw.final_aw = dmalloc<uint16_t>(q, (size_t)FINAL_N * 8);
            dw.final_ab = dmalloc<uint16_t>(q, (size_t)FINAL_N);
            if (!h2d_tensor(st, *tw, dw.final_aw, q) || !h2d_tensor(st, *tb, dw.final_ab, q)) return false;
        }
        {
            const StTensor* tw = st.find("final_layer.video_out.weight");
            const StTensor* tb = st.find("final_layer.video_out.bias");
            const StTensor* aw = st.find("final_layer.audio_out.weight");
            const StTensor* ab = st.find("final_layer.audio_out.bias");
            if (!tw || !tb || !aw || !ab) return false;
            dw.video_out_w = dmalloc<float>(q, (size_t)VIDEO_OUT * HIDDEN);
            dw.video_out_b = dmalloc<float>(q, VIDEO_OUT);
            dw.audio_out_w = dmalloc<float>(q, (size_t)AUDIO_OUT * HIDDEN);
            dw.audio_out_b = dmalloc<float>(q, AUDIO_OUT);
            if (!h2d_tensor(st, *tw, dw.video_out_w, q) || !h2d_tensor(st, *tb, dw.video_out_b, q) ||
                !h2d_tensor(st, *aw, dw.audio_out_w, q) || !h2d_tensor(st, *ab, dw.audio_out_b, q)) return false;
        }
    }
    q.wait();
    if (load_ms) *load_ms = now_ms() - t0;
    if (rot_ms) *rot_ms = trot;
    return true;
}

// final mod rows: video rows (seg tag==0) -> t_row = row/3; audio rows (tag==2) -> t_row = row/3
static void build_final_rows(const std::vector<int32_t>& seg, int64_t S,
                             std::vector<int32_t>& final_mod_row,
                             std::vector<int32_t>& vid_rows, std::vector<int32_t>& aud_rows) {
    final_mod_row.assign((size_t)S, -1);
    vid_rows.clear(); aud_rows.clear();
    for (size_t i = 0; i + 2 < seg.size(); i += 3) {
        const int32_t a = seg[i], b = std::min<int32_t>(seg[i + 1], (int32_t)S), r = seg[i + 2];
        const int32_t trow = r / 3, tag = r % 3;
        for (int32_t j = a; j < b; ++j) {
            if (tag == 1) continue;
            final_mod_row[j] = trow;
            if (tag == 0) vid_rows.push_back(j);
            else if (tag == 2) aud_rows.push_back(j);
        }
    }
}

// ------------------------------- commands -----------------------------------
static const char* env_or(const char* k, const char* d) { const char* e = std::getenv(k); return e ? e : d; }

static int cmd_rotate_check(sycl::queue& q) {
    // compare the XPU rotation of block-0 qkv against phase-3 torch-rotated files
    std::string p3 = env_or("P3_DIR", "/tmp/xuan-xpu-p3/real");
    const std::string wf = p3 + "/b0_wqkv_rot.i8";
    const std::string sf = p3 + "/b0_wqkv_rot_ws.f32";
    if (!file_exists(wf) || !file_exists(sf)) { printf("[rotate-check] phase-3 files not found in %s\n", p3.c_str()); return 2; }
    SafetensorsMap st;
    if (!st.open(env_or("P5_CKPT", CKPT_DEFAULT))) { printf("[rotate-check] cannot open ckpt\n"); return 2; }
    const size_t n = (size_t)21504 * HIDDEN;
    std::vector<int8_t> ref_q(n), got_q(n);
    std::vector<float> ref_s(21504), got_s(21504);
    readfile(wf, ref_q.data(), n); readfile(sf, ref_s.data(), 21504 * 4);
    double trot = 0;
    int8_t* dq = nullptr; float* ds = nullptr;
    if (!load_rot_weight(st, "blocks.0.attn.qkv_proj", 21504, HIDDEN, &dq, &ds, q, &trot)) return 2;
    d2h(q, got_q.data(), dq, n); d2h(q, got_s.data(), ds, 21504 * 4);
    // second launch: warm time (first launch includes the ESIMD JIT compile)
    {
        double t0 = now_ms();
        launch_weight_rotate_i8(dq, ds, ds, 21504, HIDDEN, &q);  // in-place again; only timing matters
        q.wait();
        double warm = now_ms() - t0;
        printf("[rotate-check] cold (incl. JIT) %.1f ms; warm in-place launch %.2f ms (%.1f GB/s)\n", trot, warm, 2.0 * n / (warm * 1e6));
        // reload the correct rotated weight (the double rotation above overwrote it)
        if (!load_rot_weight(st, "blocks.0.attn.qkv_proj", 21504, HIDDEN, &dq, &ds, q, nullptr)) return 2;
        d2h(q, got_q.data(), dq, n); d2h(q, got_s.data(), ds, 21504 * 4);
    }
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) if (ref_q[i] != got_q[i]) ++diff;
    double maxs = 0, rel = 0;
    for (int i = 0; i < 21504; ++i) {
        double d = std::fabs(ref_s[i] - got_s[i]) / std::max(1e-30, (double)std::fabs(ref_s[i]));
        rel = std::max(rel, d);
        maxs = std::max(maxs, (double)std::fabs(ref_s[i] - got_s[i]));
    }
    printf("[rotate-check] block0 qkv: %zu / %zu int8 elements differ (%.6f%%); scale max rel err %.3e max abs %.3e; rotate %.1f ms\n",
           diff, n, 100.0 * diff / n, rel, maxs, trot);
    return 0;
}

// Common setup: load data dir, weights, workspace.
struct Ctx {
    sycl::queue q{sycl::property::queue::in_order()};
    SafetensorsMap st;
    DitWeights dw;
    ActWs w;
    LoadedData d;
    double load_ms = 0, rot_ms = 0;
    int nlayers = 0;
};

static bool ctx_load(Ctx& c, int nlayers, bool with_top, const std::string& dir, int64_t S_override) {
    if (!c.st.open(env_or("P5_CKPT", CKPT_DEFAULT))) { fprintf(stderr, "cannot open checkpoint\n"); return false; }
    if (!load_data_dir(dir, c.d, nullptr)) return false;
    if (S_override > 0) c.d.S = S_override;
    c.nlayers = nlayers;
    if (!load_weights(c.st, c.dw, nlayers, c.q, &c.load_ms, &c.rot_ms, with_top)) return false;
    alloc_ws(c.w, c.q, c.d.S, c.d.M, (int64_t)c.d.S);
    // upload data buffers
    h2d(c.q, c.w.x, c.d.xbf.data(), (size_t)c.d.S * HIDDEN * 2);
    h2d(c.q, c.w.tvals, c.d.tvals.data(), (size_t)c.d.M * 4);
    h2d(c.q, c.w.cosf, c.d.cosf.data(), (size_t)c.d.S * 48 * 4);
    h2d(c.q, c.w.sinf, c.d.sinf.data(), (size_t)c.d.S * 48 * 4);
    auto mr = expand_mod_rows(c.d.seg, c.d.S);
    h2d(c.q, c.w.mod_row, mr.data(), (size_t)c.d.S * 4);
    std::vector<int32_t> fmr, vr, ar;
    build_final_rows(c.d.seg, c.d.S, fmr, vr, ar);
    h2d(c.q, c.w.final_mod_row, fmr.data(), (size_t)c.d.S * 4);
    // t_emb curve lookup (once per forward, shared by all layers)
    if (c.dw.ttable) adaln_curve_lookup(c.w.tvals, c.dw.ttable, c.w.te, (int)c.d.M, 8, 1025, c.q);
    c.q.wait();
    return true;
}

static int cmd_layers(Ctx& c, bool bench) {
    const std::string dir = env_or("P5_DIR", "/tmp/xuan-xpu-p5/real64");
    int nl = atoi(env_or("P5_NLAYERS", "3"));
    if (nl > (int)NLAYERS) nl = (int)NLAYERS;
    if (!ctx_load(c, nl, false, dir, 0)) return 2;
    printf("[p5] S=%lld M=%lld layers=%d dir=%s load=%.1f ms (rotate %.1f ms) attn=%s\n",
           (long long)c.d.S, (long long)c.d.M, nl, dir.c_str(), c.load_ms, c.rot_ms, p5_attn_impl() == 3 ? "omni" : "v1");
    const int64_t S = c.d.S;
    for (int L = 0; L < nl; ++L) {
        double t0 = now_ms();
        run_block(c.dw.blocks[L], c.w, c.q);
        c.q.wait();
        double dt = now_ms() - t0;
        std::vector<uint16_t> hx((size_t)S * HIDDEN);
        d2h(c.q, hx.data(), c.w.x, hx.size() * 2);
        auto got = bf16_to_f32v(hx);
        std::string rf = dir + "/ref_layer" + std::to_string(L) + ".f32";
        if (file_exists(rf)) {
            auto ref = load_f32_file(rf, (size_t)S * HIDDEN);
            printf("[layers-check] layer %d: relL2=%.4e maxabs=%.4e finite=%d (vs fp32 ref)  %.2f ms\n", L,
                   rel_l2(ref, got), max_abs_diff(ref, got), (int)all_finite(got), dt);
        } else {
            printf("[layers-check] layer %d: %.2f ms (no ref file)\n", L, dt);
        }
    }
    if (bench) {
        const int iters = atoi(env_or("P5_ITERS", "5"));
        for (int i = 0; i < 2; ++i) { for (int L = 0; L < nl; ++L) run_block(c.dw.blocks[L], c.w, c.q); c.q.wait(); }
        std::vector<double> tot, per;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            for (int L = 0; L < nl; ++L) run_block(c.dw.blocks[L], c.w, c.q);
            c.q.wait();
            double dt = now_ms() - t0;
            tot.push_back(dt); per.push_back(dt / nl);
        }
        std::sort(tot.begin(), tot.end());
        printf("[layers-bench] %d layers: median total=%.2f ms, per-layer=%.3f ms (S=%lld, iters=%d, min=%.2f max=%.2f)\n",
               nl, tot[tot.size() / 2], tot[tot.size() / 2] / nl, (long long)S, iters, tot.front(), tot.back());
        int64_t hits = 0, misses = 0, entries = 0;
        xpu_i8_gemm_stats(&hits, &misses, &entries);
        printf("[layers-bench] oneDNN cache: hits=%lld misses=%lld entries=%lld\n", (long long)hits, (long long)misses, (long long)entries);
    }
    return 0;
}

static int cmd_final(Ctx& c) {
    const std::string dir = env_or("P5_DIR", "/tmp/xuan-xpu-p5/real64");
    int nl = atoi(env_or("P5_NLAYERS", "3"));
    bool do_layers = nl > 0 && std::getenv("P5_FINAL_NO_LAYERS") == nullptr;
    if (!ctx_load(c, (int)NLAYERS, true, dir, 0)) return 2;
    printf("[p5] final-check S=%lld M=%lld dir=%s load=%.1f ms\n", (long long)c.d.S, (long long)c.d.M, dir.c_str(), c.load_ms);
    // For a standalone final-layer parity test the data dir contains `final_x.bf16`
    // (a bf16 input) -> use it directly and compare to ref_standalone_*.f32;
    // otherwise run the loaded layers first and compare to ref_final_*.f32.
    const std::string fxf = dir + "/final_x.bf16";
    const char* vref = "ref_final_video.f32";
    const char* aref = "ref_final_audio.f32";
    const char* vrefb = "ref_final_video_bf16mod.f32";
    const char* arefb = "ref_final_audio_bf16mod.f32";
    if (!do_layers) {
        if (!file_exists(fxf)) { printf("[final-check] missing %s\n", fxf.c_str()); return 2; }
        std::vector<uint16_t> h((size_t)c.d.S * HIDDEN);
        readfile(fxf, h.data(), h.size() * 2);
        h2d(c.q, c.w.x, h.data(), h.size() * 2);
        vref = "ref_standalone_video.f32"; aref = "ref_standalone_audio.f32";
        vrefb = "ref_standalone_video_bf16mod.f32"; arefb = "ref_standalone_audio_bf16mod.f32";
        printf("[final-check] standalone input final_x.bf16\n");
    } else {
        for (int L = 0; L < nl; ++L) run_block(c.dw.blocks[L], c.w, c.q);
        c.q.wait();
        printf("[final-check] chain: %d layers then final layer\n", nl);
    }
    std::vector<int32_t> fmr, vr, ar;
    build_final_rows(c.d.seg, c.d.S, fmr, vr, ar);
    FinalOut fo;
    double t0 = now_ms();
    run_final_layer(c.dw, c.w, vr, ar, fo, c.q);
    double dt = now_ms() - t0;
    printf("[final-check] video rows=%zu audio rows=%zu  final layer %.2f ms\n", vr.size(), ar.size(), dt);
    auto cmp = [&](const char* tag, const std::vector<float>& got, const char* file, size_t rows, size_t cols) {
        if (got.empty()) { printf("[final-check] %s: (no rows)\n", tag); return; }
        std::string rf = dir + "/" + file;
        if (!file_exists(rf)) { printf("[final-check] %s: shape [%zu,%zu] finite=%d (no ref file %s)\n", tag, rows, cols, (int)all_finite(got), file); return; }
        auto ref = load_f32_file(rf, rows * cols);
        printf("[final-check] %s vs %s: shape [%zu,%zu] relL2=%.4e maxabs=%.4e finite=%d\n", tag, file, rows, cols,
               rel_l2(ref, got), max_abs_diff(ref, got), (int)all_finite(got));
    };
    cmp("video_out", fo.video, vref, vr.size(), VIDEO_OUT);
    cmp("video_out", fo.video, vrefb, vr.size(), VIDEO_OUT);
    cmp("audio_out", fo.audio, aref, ar.size(), AUDIO_OUT);
    cmp("audio_out", fo.audio, arefb, ar.size(), AUDIO_OUT);
    if (!fo.video.empty()) writefile(dir + "/out_final_video.f32", fo.video.data(), fo.video.size() * 4);
    if (!fo.audio.empty()) writefile(dir + "/out_final_audio.f32", fo.audio.data(), fo.audio.size() * 4);
    return 0;
}

// Per-layer isolated parity: feed layer L with the fp32 reference's own input
// state (ref_in{L}.bf16) and compare its output with ref_layer{L}.f32.  This
// separates "is every layer's implementation right" from the compounding of
// int8 quantisation noise over 50 chained layers.
static int cmd_isolated(Ctx& c) {
    const std::string dir = env_or("P5_DIR", "/tmp/xuan-xpu-p5/real64");
    int nl = atoi(env_or("P5_NLAYERS", "50"));
    if (!ctx_load(c, nl, false, dir, 0)) return 2;
    const int64_t S = c.d.S;
    printf("[p5] isolated-check S=%lld layers=%d dir=%s load=%.1f ms\n", (long long)S, nl, dir.c_str(), c.load_ms);
    std::vector<double> rels;
    for (int L = 0; L < nl; ++L) {
        std::string inf = dir + "/ref_in" + std::to_string(L) + ".bf16";
        std::string rf = dir + "/ref_layer" + std::to_string(L) + ".f32";
        if (!file_exists(inf) || !file_exists(rf)) continue;
        std::vector<uint16_t> hin((size_t)S * HIDDEN);
        readfile(inf, hin.data(), hin.size() * 2);
        h2d(c.q, c.w.x, hin.data(), hin.size() * 2);
        double t0 = now_ms();
        run_block(c.dw.blocks[L], c.w, c.q);
        c.q.wait();
        double dt = now_ms() - t0;
        std::vector<uint16_t> hx((size_t)S * HIDDEN);
        d2h(c.q, hx.data(), c.w.x, hx.size() * 2);
        auto got = bf16_to_f32v(hx);
        auto ref = load_f32_file(rf, (size_t)S * HIDDEN);
        double r = rel_l2(ref, got);
        rels.push_back(r);
        printf("[isolated-check] layer %d: relL2=%.4e (%.2f ms)\n", L, r, dt);
    }
    if (!rels.empty()) {
        double mn = *std::min_element(rels.begin(), rels.end()), mx = *std::max_element(rels.begin(), rels.end());
        double sum = 0; for (double v : rels) sum += v;
        printf("[isolated-check] layers=%zu relL2 min=%.4e mean=%.4e max=%.4e\n", rels.size(), mn, sum / rels.size(), mx);
    }
    return 0;
}

static int cmd_forward(Ctx& c) {
    // 50 layers + final layer: the end-to-end DiT forward
    const std::string dir = env_or("P5_DIR", "/tmp/xuan-xpu-p5/real64");
    int nl = atoi(env_or("P5_NLAYERS", "50"));
    if (nl > (int)NLAYERS) nl = (int)NLAYERS;
    if (!ctx_load(c, nl, true, dir, 0)) return 2;
    const int64_t S = c.d.S;
    printf("[p5] forward S=%lld M=%lld layers=%d dir=%s load=%.1f ms (rotate %.1f ms) attn=%s\n",
           (long long)S, (long long)c.d.M, nl, dir.c_str(), c.load_ms, c.rot_ms, p5_attn_impl() == 3 ? "omni" : "v1");
    double t0 = now_ms();
    for (int L = 0; L < nl; ++L) run_block(c.dw.blocks[L], c.w, c.q);
    c.q.wait();
    double tl = now_ms() - t0;
    printf("[forward] %d layers: %.2f ms total, %.3f ms/layer\n", nl, tl, tl / nl);
    std::vector<uint16_t> hx((size_t)S * HIDDEN);
    d2h(c.q, hx.data(), c.w.x, hx.size() * 2);
    auto got = bf16_to_f32v(hx);
    {
        std::string rf = dir + "/ref_layer" + std::to_string(nl - 1) + ".f32";
        if (file_exists(rf)) {
            auto ref = load_f32_file(rf, (size_t)S * HIDDEN);
            printf("[forward] after %d layers vs fp32 ref: relL2=%.4e maxabs=%.4e finite=%d\n", nl,
                   rel_l2(ref, got), max_abs_diff(ref, got), (int)all_finite(got));
        } else {
            printf("[forward] after %d layers: finite=%d (no ref_layer%d.f32)\n", nl, (int)all_finite(got), nl - 1);
        }
    }
    std::vector<int32_t> fmr, vr, ar;
    build_final_rows(c.d.seg, S, fmr, vr, ar);
    FinalOut fo;
    double tf = now_ms();
    run_final_layer(c.dw, c.w, vr, ar, fo, c.q);
    tf = now_ms() - tf;
    printf("[forward] final layer %.2f ms: video [%zu,%d] finite=%d; audio [%zu,%d] finite=%d\n", tf,
           vr.size(), (int)VIDEO_OUT, (int)all_finite(fo.video), ar.size(), (int)AUDIO_OUT, (int)all_finite(fo.audio));
    auto cmp = [&](const char* tag, const std::vector<float>& g, const char* file, size_t cols) {
        if (g.empty()) return;
        std::string rf = dir + "/" + file;
        if (!file_exists(rf)) { printf("[forward] %s: (no ref)\n", tag); return; }
        auto ref = load_f32_file(rf, g.size());
        printf("[forward] %s vs fp32 ref: relL2=%.4e maxabs=%.4e\n", tag, rel_l2(ref, g), max_abs_diff(ref, g));
    };
    cmp("video velocity", fo.video, "ref_final_video.f32", VIDEO_OUT);
    cmp("audio velocity", fo.audio, "ref_final_audio.f32", AUDIO_OUT);

    // benchmark: time the full 50-layer loop (median of P5_ITERS)
    const int iters = atoi(env_or("P5_ITERS", "3"));
    std::vector<double> tot;
    for (int i = 0; i < iters; ++i) {
        double t1 = now_ms();
        for (int L = 0; L < nl; ++L) run_block(c.dw.blocks[L], c.w, c.q);
        c.q.wait();
        tot.push_back(now_ms() - t1);
    }
    std::sort(tot.begin(), tot.end());
    printf("[forward-bench] %d layers median=%.2f ms (%.3f ms/layer; iters=%d)\n", nl, tot[tot.size() / 2],
           tot[tot.size() / 2] / nl, iters);
    return 0;
}

int main(int argc, char** argv) {
    Ctx c;
    std::string cmd = argc > 1 ? argv[1] : "help";
    if (cmd == "help" || cmd == "--help") {
        printf("cmds: rotate-check layers-check layers-bench isolated-check final-check forward\n");
        return 0;
    }
    if (cmd == "rotate-check") return cmd_rotate_check(c.q);
    if (cmd == "layers-check") return cmd_layers(c, false);
    if (cmd == "layers-bench") return cmd_layers(c, true);
    if (cmd == "isolated-check") return cmd_isolated(c);
    if (cmd == "final-check") return cmd_final(c);
    if (cmd == "forward") return cmd_forward(c);
    printf("unknown cmd %s\n", cmd.c_str());
    return 1;
}
