// audio_lineage_kernels.hpp — Phase 31 (item 108): SYCL kernels for the real
// MiniMax-H3 audio VAE DAC encoder (lineage) in xpu-audio-vae-encode.
//
// Original code, Apache-2.0, derivative of the public architecture facts of the
// DAC encoder (descript-audio-codec, MIT lineage; ComfyUI MiniMaxH3AudioVAE
// encoder graph, public). The Phase-15 xpu-av-vd module validated this exact
// pipeline against the vendor ComfyUI torch gold on B70 (relL2 2.3e-6..4.0e-6).
// This file re-implements it under the xpu-audio-vae-encode owner workspace
// contract (bounds-checked, single in-order queue, <= 98,304 work-items per
// launch, device pointers only).
//
// All ops are FP32 scalar-correctness-first; the BF16 fast path (Phase 29
// bridge in audio_vae_encode_xpu.cpp) is opt-in via use_vae_fastpath.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace xpu_audio_vae_encode {
namespace lineage_kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;

template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = 256) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        const int64_t count = (total - base < cap) ? (total - base) : cap;
        const size_t global =
            static_cast<size_t>(((count + static_cast<int64_t>(local_size) - 1) /
                                 static_cast<int64_t>(local_size)) *
                                static_cast<int64_t>(local_size));
        q.submit([&](handler& cgh) {
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                const int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

// y[b, c, l] = x[b, c, l] for l < L_in, 0 for l >= L_in (right zero pad): [bs,1,L_in] -> [bs,1,Lpad]
void pad_waveform(queue& q, const float* x, float* y, int32_t bs, int32_t L_in, int32_t Lpad);

// Snake1d alpha: y = x + (1/alpha) * sin^2(alpha * x), alpha per channel [C].
// exact vendor Snake1d: t = sin(alpha*x); x + t*t/alpha  (beta == alpha in Snake1d).
void snake_alpha(queue& q, const float* x, const float* alpha, float* y,
                 int32_t bs, int32_t C, int32_t L);

// conv1d: y[b, oc, lo] = bias[oc] + sum_{ic,k} x[b, ic, lo*stride + k*dil - pad] * w[oc, ic, k]
// x [bs, C_in, L_in], w [C_out, C_in, K], bias [C_out] or nullptr.
// L_out = (L_in + 2*pad - dil*(K-1) - 1)/stride + 1.
void conv1d(queue& q, const float* x, const float* w, const float* b, float* y,
            int32_t bs, int32_t C_in, int32_t C_out, int32_t L_in,
            int32_t K, int32_t stride, int32_t pad, int32_t dil);

void add_inplace(queue& q, float* dst, const float* src, int64_t n);

// transpose [bs, C, L] -> [bs, L, C]
void ncl_to_nlc(queue& q, const float* x, float* y, int32_t bs, int32_t C, int32_t L);
// transpose [bs, L, C] -> [bs, C, L]
void nlc_to_ncl(queue& q, const float* x, float* y, int32_t bs, int32_t C, int32_t L);

// LayerNorm over the last dim (rows = M, dim = D, per-row mean/var, eps), affine w/b.
void layernorm(queue& q, const float* x, const float* w, const float* b, float* y,
               int64_t rows, int32_t dim, float eps);

// y[M, N] = x[M, K] @ w[N, K]^T + bias[N]   (torch nn.Linear layout); bias may be null.
void linear_nt(queue& q, const float* x, const float* w, const float* bias, float* y,
               int64_t M, int32_t K, int32_t N);

// qkv = linear(x, w) + cat(q_bias, 0, v_bias) — fused bias add for the attention qkv.
void qkv_bias_add(queue& q, float* qkv, const float* q_bias, const float* v_bias,
                  int64_t rows, int32_t dim);

// Causal multi-head attention on qkv [T, 3*D] (D = heads*head_dim), per sample:
//   out[t, h*D + d] = sum_{s<=t} softmax_s( dot(q[t,h], k[s,h]) / sqrt(D) ) v[s, h, d]
// (unscaled? vendor uses scaled_dot_product_attention default scale 1/sqrt(head_dim)).
void attn_causal(queue& q, const float* qkv, float* out, int32_t T, int32_t heads,
                 int32_t head_dim);

// mean over heads: x [rows, heads, head_dim] -> y [rows, head_dim]
void mean_heads(queue& q, const float* x, float* y, int64_t rows, int32_t heads,
                int32_t head_dim);

// adaptive_avg_pool1d on the last axis: [rows, din] -> [rows, dout] (vendor: pool
// of the head-mean vector [head_dim] down to out_dim; [start, end) per bin).
void adaptive_pool(queue& q, const float* x, float* y, int64_t rows, int32_t din,
                   int32_t dout);

// GeGLU (GELU tanh approximation) * up: h[g] = gelu_tanh(gate[g]) * up[g]
void gelu_tanh_mul(queue& q, const float* gate, const float* up, float* out, int64_t n);

// normalize latents: y[g] = (x[g] - mean[c]) / std[c], c = (g / T) % C  (x [bs, C, T])
void norm_latent(queue& q, const float* x, const float* mean, const float* std_dev, float* y,
                 int32_t bs, int32_t C, int32_t T);

// RVQ nearest-codebook (f32): for each (b,q,t) argmin_k || quant_in[b, q*cd..(q+1)*cd, t] - cb[q,k] ||^2
// codes [bs, num_quantizers, T]; quant_out[b, q*cd+d, t] = cb[q, codes[b,q,t], d].
void rvq_quantize(queue& q, const float* quant_in, const float* codebook, int32_t* codes,
                  float* quant_out, int32_t bs, int32_t latent_dim, int32_t Ta,
                  int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim);

// Concat: copy src into dst (+ optional add), for building the statistics buffers.
void copy_f32(queue& q, float* dst, const float* src, int64_t n);

}  // namespace lineage_kernels
}  // namespace xpu_audio_vae_encode
