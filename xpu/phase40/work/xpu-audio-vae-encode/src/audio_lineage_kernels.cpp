// audio_lineage_kernels.cpp — Phase 31 (item 108): SYCL kernels for the real
// MiniMax-H3 audio VAE DAC encoder (lineage) in xpu-audio-vae-encode.
//
// Original code, Apache-2.0, derivative of the public DAC encoder architecture
// facts (descript-audio-codec, MIT lineage; ComfyUI MiniMaxH3AudioVAE encoder
// graph). Port rules: kernels see device pointers only; every launch is
// chunked through lineage_kernels::for_each_1d to <= 98,304 work-items; the
// queue is in-order. All FP32 (the BF16 fast path lives in the encode bridge).
#include "audio_lineage_kernels.hpp"

#include <cmath>
#include <cstdint>

namespace xpu_audio_vae_encode {
namespace lineage_kernels {

using namespace sycl;

void pad_waveform(queue& q, const float* x, float* y, int32_t bs, int32_t L_in, int32_t Lpad) {
    for_each_1d(q, static_cast<int64_t>(bs) * Lpad, [=](int64_t g, int64_t) {
        const int64_t r = g / Lpad;
        const int64_t t = g - r * Lpad;
        y[g] = (t < L_in) ? x[r * L_in + t] : 0.0f;
    });
}

void snake_alpha(queue& q, const float* x, const float* alpha, float* y,
                 int32_t bs, int32_t C, int32_t L) {
    for_each_1d(q, static_cast<int64_t>(bs) * C * L, [=](int64_t g, int64_t) {
        const int32_t c = static_cast<int32_t>((g / L) % C);
        const float v = x[g];
        const float a = alpha[c];
        const float t = sinf(a * v);
        y[g] = v + t * t / a;
    });
}

void conv1d(queue& q, const float* x, const float* w, const float* b, float* y,
            int32_t bs, int32_t C_in, int32_t C_out, int32_t L_in,
            int32_t K, int32_t stride, int32_t pad, int32_t dil) {
    const int32_t L_out = (L_in + 2 * pad - dil * (K - 1) - 1) / stride + 1;
    for_each_1d(q, static_cast<int64_t>(bs) * C_out * L_out, [=](int64_t g, int64_t) {
        const int64_t bb = g / (static_cast<int64_t>(C_out) * L_out);
        const int64_t rem = g - bb * static_cast<int64_t>(C_out) * L_out;
        const int32_t oc = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - static_cast<int64_t>(oc) * L_out);
        const int32_t l_start = lo * stride - pad;
        float acc = b ? b[oc] : 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t li = l_start + k * dil;
            if (li < 0 || li >= L_in) continue;
            for (int32_t ic = 0; ic < C_in; ++ic) {
                acc += x[(bb * C_in + ic) * L_in + li] *
                       w[(static_cast<int64_t>(oc) * C_in + ic) * K + k];
            }
        }
        y[g] = acc;
    });
}

void add_inplace(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] += src[g]; });
}

void ncl_to_nlc(queue& q, const float* x, float* y, int32_t bs, int32_t C, int32_t L) {
    // y[bb, l, c] = x[bb, c, l]  (destination-indexed over the NLC layout)
    for_each_1d(q, static_cast<int64_t>(bs) * C * L, [=](int64_t g, int64_t) {
        const int64_t bb = g / (static_cast<int64_t>(L) * C);
        const int64_t rem = g - bb * static_cast<int64_t>(L) * C;
        const int32_t l = static_cast<int32_t>(rem / C);
        const int32_t c = static_cast<int32_t>(rem - static_cast<int64_t>(l) * C);
        y[g] = x[(bb * C + c) * L + l];
    });
}

void nlc_to_ncl(queue& q, const float* x, float* y, int32_t bs, int32_t C, int32_t L) {
    // y[bb, c, l] = x[bb, l, c]  (destination-indexed over the NCL layout)
    for_each_1d(q, static_cast<int64_t>(bs) * C * L, [=](int64_t g, int64_t) {
        const int64_t bb = g / (static_cast<int64_t>(C) * L);
        const int64_t rem = g - bb * static_cast<int64_t>(C) * L;
        const int32_t c = static_cast<int32_t>(rem / L);
        const int32_t l = static_cast<int32_t>(rem - static_cast<int64_t>(c) * L);
        y[g] = x[(bb * L + l) * C + c];
    });
}

void layernorm(queue& q, const float* x, const float* w, const float* b, float* y,
               int64_t rows, int32_t dim, float eps) {
    for_each_1d(q, rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t d = static_cast<int32_t>(g - r * dim);
        const float* row = x + r * dim;
        // two-pass mean/var (stable; the one-pass E[x^2]-mean^2 cancels badly
        // for the large pre_block activations, relL2 ~1.5)
        float sum = 0.0f;
        for (int32_t i = 0; i < dim; ++i) sum += row[i];
        const float mean = sum / static_cast<float>(dim);
        float sq = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            const float dv = row[i] - mean;
            sq += dv * dv;
        }
        const float var = sq / static_cast<float>(dim);
        const float rstd = 1.0f / sqrtf(var + eps);
        y[g] = (row[d] - mean) * rstd * (w ? w[d] : 1.0f) + (b ? b[d] : 0.0f);
    });
}

void linear_nt(queue& q, const float* x, const float* w, const float* bias, float* y,
               int64_t M, int32_t K, int32_t N) {
    for_each_1d(q, M * N, [=](int64_t g, int64_t) {
        const int64_t m = g / N;
        const int32_t n = static_cast<int32_t>(g - m * N);
        const float* xr = x + m * K;
        const float* wr = w + static_cast<int64_t>(n) * K;
        float acc = bias ? bias[n] : 0.0f;
        for (int32_t k = 0; k < K; ++k) acc += xr[k] * wr[k];
        y[g] = acc;
    });
}

void qkv_bias_add(queue& q, float* qkv, const float* q_bias, const float* v_bias,
                  int64_t rows, int32_t dim) {
    for_each_1d(q, rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t d = static_cast<int32_t>(g - r * dim);
        float* row = qkv + r * 3 * dim;
        row[d] += q_bias[d];
        row[2 * static_cast<int64_t>(dim) + d] += v_bias[d];
    });
}

void attn_causal(queue& q, const float* qkv, float* out, int32_t T, int32_t heads,
                 int32_t head_dim) {
    const int32_t D = head_dim;
    const int32_t H = heads;
    const int64_t row = 3 * static_cast<int64_t>(H) * D;
    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    for_each_1d(q, static_cast<int64_t>(T) * H * D, [=](int64_t g, int64_t) {
        const int64_t t = g / (static_cast<int64_t>(H) * D);
        const int64_t rem = g - t * static_cast<int64_t>(H) * D;
        const int32_t h = static_cast<int32_t>(rem / D);
        const int32_t d = static_cast<int32_t>(rem - static_cast<int64_t>(h) * D);
        const float* qrow = qkv + t * row + h * D;
        const float* kbase = qkv + static_cast<int64_t>(H) * D + h * D;
        const float* vbase = qkv + 2 * static_cast<int64_t>(H) * D + h * D + d;
        float m = -1e30f;
        for (int64_t j = 0; j <= t; ++j) {
            const float* krow = kbase + j * row;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < D; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            m = fmaxf(m, sv);
        }
        float l = 0.0f, acc = 0.0f;
        for (int64_t j = 0; j <= t; ++j) {
            const float* krow = kbase + j * row;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < D; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            const float p = expf(sv - m);
            l += p;
            acc += p * vbase[j * row];
        }
        out[t * static_cast<int64_t>(H) * D + h * D + d] = acc / l;
    });
}

void mean_heads(queue& q, const float* x, float* y, int64_t rows, int32_t heads,
                int32_t head_dim) {
    for_each_1d(q, rows * head_dim, [=](int64_t g, int64_t) {
        const int64_t r = g / head_dim;
        const int32_t d = static_cast<int32_t>(g - r * head_dim);
        float acc = 0.0f;
        for (int32_t h = 0; h < heads; ++h) acc += x[(r * heads + h) * head_dim + d];
        y[g] = acc / static_cast<float>(heads);
    });
}

void adaptive_pool(queue& q, const float* x, float* y, int64_t rows, int32_t din,
                   int32_t dout) {
    for_each_1d(q, rows * dout, [=](int64_t g, int64_t) {
        const int64_t r = g / dout;
        const int32_t o = static_cast<int32_t>(g - r * dout);
        const int32_t s = static_cast<int32_t>((static_cast<int64_t>(o) * din) / dout);
        const int32_t e = static_cast<int32_t>(
            ((static_cast<int64_t>(o) + 1) * din + dout - 1) / dout);
        float acc = 0.0f;
        for (int32_t d = s; d < e; ++d) acc += x[r * din + d];
        y[g] = acc / static_cast<float>(e - s);
    });
}

void gelu_tanh_mul(queue& q, const float* gate, const float* up, float* out, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) {
        const float x = gate[g];
        const float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        out[g] = gelu * up[g];
    });
}

void norm_latent(queue& q, const float* x, const float* mean, const float* std_dev, float* y,
                 int32_t bs, int32_t C, int32_t T) {
    for_each_1d(q, static_cast<int64_t>(bs) * C * T, [=](int64_t g, int64_t) {
        const int32_t ch = static_cast<int32_t>((g / T) % C);
        const float s = std_dev[ch];
        y[g] = (x[g] - mean[ch]) / s;
    });
}

void rvq_quantize(queue& q, const float* quant_in, const float* codebook, int32_t* codes,
                  float* quant_out, int32_t bs, int32_t latent_dim, int32_t Ta,
                  int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim) {
    for_each_1d(q, static_cast<int64_t>(bs) * num_quantizers * Ta, [=](int64_t g, int64_t) {
        const int64_t bb = g / (static_cast<int64_t>(num_quantizers) * Ta);
        const int64_t rem = g - bb * static_cast<int64_t>(num_quantizers) * Ta;
        const int32_t qq = static_cast<int32_t>(rem / Ta);
        const int32_t t = static_cast<int32_t>(rem - static_cast<int64_t>(qq) * Ta);
        const float* qin = quant_in + bb * latent_dim * Ta +
                           static_cast<int64_t>(qq) * codebook_dim * Ta + t;
        const float* cb = codebook + static_cast<int64_t>(qq) * codebook_size * codebook_dim;
        int32_t best_k = 0;
        float best_dist = 0.0f;
        bool first = true;
        for (int32_t k = 0; k < codebook_size; ++k) {
            float dist = 0.0f;
            const float* cbk = cb + static_cast<int64_t>(k) * codebook_dim;
            for (int32_t d = 0; d < codebook_dim; ++d) {
                const float diff = qin[static_cast<int64_t>(d) * Ta] - cbk[d];
                dist += diff * diff;
            }
            if (first || dist < best_dist) {
                best_dist = dist;
                best_k = k;
                first = false;
            }
        }
        codes[(bb * num_quantizers + qq) * Ta + t] = best_k;
        float* qout = quant_out + bb * latent_dim * Ta +
                      static_cast<int64_t>(qq) * codebook_dim * Ta;
        const float* cbk = cb + static_cast<int64_t>(best_k) * codebook_dim;
        for (int32_t d = 0; d < codebook_dim; ++d) qout[static_cast<int64_t>(d) * Ta + t] = cbk[d];
    });
}

void copy_f32(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] = src[g]; });
}

}  // namespace lineage_kernels
}  // namespace xpu_audio_vae_encode
