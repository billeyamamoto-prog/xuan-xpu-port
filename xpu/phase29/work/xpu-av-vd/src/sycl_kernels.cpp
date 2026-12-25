// sycl_kernels.cpp — audio VAE + video VAE decoder SYCL kernel bodies.
// Original code, Apache-2.0 (xuan-xpu-port phase 15).
//
// All kernels are FP32, scalar SYCL, and are the parity reference for the XPU port.
// Large GEMMs go through the host's oneDNN fast path when enabled (see av_vd_xpu.cpp);
// the kernels here are always correct and are used as the fallback.
//
// Port rules: kernels only touch device USM pointers; every launch <= 98,304 work-items.
#include "sycl_kernels.hpp"

#include <cmath>

namespace xpu_av_vd {
namespace kernels {

using namespace sycl;

namespace {
constexpr float kEpsBeta = 1e-9f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};
}  // namespace

// ===========================================================================
// Audio VAE
// ===========================================================================

void launch_denorm_c_t(queue& q, const float* in, const float* mean, const float* std_dev,
                       float* out, int32_t B, int32_t C, int32_t T) {
    const int64_t numel = static_cast<int64_t>(B) * C * T;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t c = (g / T) % C;
        out[g] = in[g] * std_dev[c] + mean[c];
    });
}

void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation) {
    const int32_t L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    if (L_out <= 0) return;
    const int64_t numel = static_cast<int64_t>(B) * C_out * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(C_out) * L_out);
        const int64_t rem = g - b * static_cast<int64_t>(C_out) * L_out;
        const int32_t oc = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - static_cast<int64_t>(oc) * L_out);
        const int32_t l_start = lo * stride - padding;
        float acc = bias ? bias[oc] : 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li = l_start + k * dilation;
            if (li < 0 || li >= L_in) continue;
            const float* xp = x + b * static_cast<int64_t>(C_in) * L_in + li;
            const float* wp = weight + static_cast<int64_t>(oc) * C_in * kernel_size + k;
            for (int32_t ic = 0; ic < C_in; ++ic) {
                acc += xp[static_cast<int64_t>(ic) * L_in] * wp[static_cast<int64_t>(ic) * kernel_size];
            }
        }
        y[g] = acc;
    });
}

void launch_conv_transpose1d(queue& q, const float* x, const float* weight, const float* bias,
                             float* y, int32_t B, int32_t C_in, int32_t C_out,
                             int32_t L_in, int32_t kernel_size, int32_t stride,
                             int32_t padding) {
    const int32_t L_out = (L_in - 1) * stride - 2 * padding + kernel_size;
    if (L_out <= 0) return;
    const int64_t numel_out = static_cast<int64_t>(B) * C_out * L_out;
    // gather formulation: each output element is a dot over (ic, k)
    for_each_1d(q, numel_out, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(C_out) * L_out);
        const int64_t rem = g - b * static_cast<int64_t>(C_out) * L_out;
        const int32_t oc = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - static_cast<int64_t>(oc) * L_out);
        float acc = bias ? bias[oc] : 0.0f;
        const int32_t num = lo + padding;  // = li*stride + k
        for (int32_t k = 0; k < kernel_size; ++k) {
            if (num - k < 0 || (num - k) % stride != 0) continue;
            const int32_t li = (num - k) / stride;
            if (li >= L_in) continue;
            const float* xp = x + b * static_cast<int64_t>(C_in) * L_in + li;
            const float* w0 = weight + (static_cast<int64_t>(oc) * kernel_size);
            for (int32_t ic = 0; ic < C_in; ++ic) {
                acc += xp[static_cast<int64_t>(ic) * L_in] *
                       w0[static_cast<int64_t>(ic) * C_out * kernel_size + k];
            }
        }
        y[g] = acc;
    });
}

void launch_kaiser_upsample(queue& q, const float* x, const float* filter, float* y,
                            int32_t B, int32_t C, int32_t L_in,
                            int32_t ratio, int32_t kernel_size) {
    // UpSample1d: replicate pad P both sides, conv_transpose1d(grouped) stride=ratio,
    // crop pad_left/pad_right, * ratio.  Output length = L_in * ratio.
    const int32_t P = kernel_size / ratio - 1;
    const int32_t pad_left = P * ratio + (kernel_size - ratio) / 2;
    const int32_t Lpad = L_in + 2 * P;
    const int32_t L_out = L_in * ratio;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(C) * L_out);
        const int64_t rem = g - b * static_cast<int64_t>(C) * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - static_cast<int64_t>(c) * L_out);
        const int32_t lof = lo + pad_left;  // index in the conv_transpose output before crop
        float acc = 0.0f;
        // conv_transpose1d(pad(x), filter, stride=ratio, groups=C): out[j] = sum_{k : j-k >= 0,
        // (j-k) % ratio == 0, (j-k)/ratio < Lpad} x_pad[(j-k)/ratio] * filter[k]
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t num = lof - k;
            if (num < 0 || (num % ratio) != 0) continue;
            const int32_t lip = num / ratio;
            if (lip >= Lpad) continue;
            int32_t li = lip - P;
            if (li < 0) li = 0;
            if (li > L_in - 1) li = L_in - 1;
            acc += x[(b * C + c) * static_cast<int64_t>(L_in) + li] * filter[k];
        }
        y[g] = acc * static_cast<float>(ratio);
    });
}

void launch_kaiser_lowpass(queue& q, const float* x, const float* filter, float* y,
                           int32_t B, int32_t C, int32_t L_in,
                           int32_t stride, int32_t kernel_size) {
    // LowPassFilter1d + stride: replicate pad (kernel//2 - even, kernel//2), grouped conv1d.
    const int32_t pad_left = kernel_size / 2 - (kernel_size % 2 == 0 ? 1 : 0);
    const int32_t pad_right = kernel_size / 2;
    const int32_t Lpad = L_in + pad_left + pad_right;
    const int32_t L_out = (Lpad - kernel_size) / stride + 1;
    if (L_out <= 0) return;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(C) * L_out);
        const int64_t rem = g - b * static_cast<int64_t>(C) * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - static_cast<int64_t>(c) * L_out);
        float acc = 0.0f;
        const float* xb = x + (b * C + c) * static_cast<int64_t>(L_in);
        for (int32_t k = 0; k < kernel_size; ++k) {
            int32_t li = lo * stride + k - pad_left;
            if (li < 0) li = 0;
            if (li > L_in - 1) li = L_in - 1;
            acc += xb[li] * filter[k];
        }
        y[g] = acc;
    });
}

void launch_snake_beta(queue& q, const float* x, const float* alpha_log, const float* beta_log,
                       float* y, int32_t B, int32_t C, int32_t L) {
    const int64_t numel = static_cast<int64_t>(B) * C * L;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int32_t c = static_cast<int32_t>((g / L) % C);
        const float v = x[g];
        const float alpha = sycl::exp(alpha_log[c]);
        const float beta = sycl::exp(beta_log[c]);
        const float t = sycl::sin(alpha * v);
        y[g] = v + t * t / (beta + kEpsBeta);
    });
}

void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] += src[g]; });
}
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] *= scale; });
}
void launch_scale(queue& q, float* dst, const float* src, float scale, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] = src[g] * scale; });
}
void launch_clamp_inplace(queue& q, float* dst, float lo, float hi, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) {
        const float v = dst[g];
        dst[g] = v < lo ? lo : (v > hi ? hi : v);
    });
}

// ===========================================================================
// Video VAE decoder
// ===========================================================================

void launch_denormalize_latents(queue& q, const float* in, const float* mean, const float* std_dev,
                                float* out, int32_t B, int32_t C, int32_t THW) {
    const int64_t numel = static_cast<int64_t>(B) * C * THW;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t c = (g / THW) % C;
        out[g] = in[g] * std_dev[c] + mean[c];
    });
}

void launch_conv3d_1x1x1(queue& q, const float* x, const float* weight, const float* bias,
                         float* out, int32_t B, int32_t C_in, int32_t C_out, int32_t THW) {
    const int64_t numel = static_cast<int64_t>(B) * C_out * THW;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(C_out) * THW);
        const int64_t rem = g - b * static_cast<int64_t>(C_out) * THW;
        const int32_t co = static_cast<int32_t>(rem / THW);
        const int64_t sp = rem - static_cast<int64_t>(co) * THW;
        float acc = bias ? bias[co] : 0.0f;
        const float* x_base = x + b * static_cast<int64_t>(C_in) * THW + sp;
        const float* w_row = weight + static_cast<int64_t>(co) * C_in;
        for (int32_t ci = 0; ci < C_in; ++ci) acc += x_base[static_cast<int64_t>(ci) * THW] * w_row[ci];
        out[g] = acc;
    });
}

void launch_linear(queue& q, const float* x, const float* weight, const float* bias,
                   float* out, int64_t rows, int32_t in_f, int32_t out_f) {
    for_each_1d(q, rows * out_f, [=](int64_t g, int64_t) {
        const int64_t r = g / out_f;
        const int32_t f = static_cast<int32_t>(g - r * out_f);
        float acc = bias ? bias[f] : 0.0f;
        const float* x_row = x + r * in_f;
        const float* w_row = weight + static_cast<int64_t>(f) * in_f;
        for (int32_t i = 0; i < in_f; ++i) acc += x_row[i] * w_row[i];
        out[g] = acc;
    });
}

void launch_x_embedder(queue& q, const float* x, const float* w, const float* b,
                       const float* register_tokens, float* out,
                       int32_t num_patches, int32_t C, int32_t dim, int32_t num_reg) {
    const int32_t suffix = num_reg + 1;
    const int64_t total_rows = num_patches + suffix;
    // rows [0, num_patches): x @ w^T + b ; suffix rows: register tokens then zero.
    for_each_1d(q, total_rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t f = static_cast<int32_t>(g - r * dim);
        if (r < num_patches) {
            const float* x_row = x + r * C;
            const float* w_row = w + static_cast<int64_t>(f) * C;
            float acc = b ? b[f] : 0.0f;
            for (int32_t i = 0; i < C; ++i) acc += x_row[i] * w_row[i];
            out[g] = acc;
        } else if (r < num_patches + num_reg) {
            out[g] = register_tokens[(r - num_patches) * dim + f];
        } else {
            out[g] = 0.0f;
        }
    });
}

void launch_rmsnorm_linear(queue& q, const float* x, const float* norm_w, float eps,
                           const float* w, const float* b, float* out,
                           int64_t rows, int32_t dim, int32_t out_f) {
    // out[r, f] = sum_i rmsnorm(x[r])[i] * w[f, i] + b[f]
    for_each_1d(q, rows * out_f, [=](int64_t g, int64_t) {
        const int64_t r = g / out_f;
        const int32_t f = static_cast<int32_t>(g - r * out_f);
        const float* x_row = x + r * dim;
        float ss = 0.0f;
        for (int32_t i = 0; i < dim; ++i) ss += x_row[i] * x_row[i];
        const float rstd = 1.0f / sycl::sqrt(ss / static_cast<float>(dim) + eps);
        const float* w_row = w + static_cast<int64_t>(f) * dim;
        float acc = b ? b[f] : 0.0f;
        for (int32_t i = 0; i < dim; ++i) acc += x_row[i] * rstd * norm_w[i] * w_row[i];
        out[g] = acc;
    });
}

void launch_rmsnorm_qk_rope(queue& q, float* qbuf, float* kbuf,
                            const float* norm_w, const float* cos_f32, const float* sin_f32,
                            int64_t seq, int32_t num_heads, int32_t head_dim,
                            int32_t rot_dim, float eps) {
    const int32_t half = rot_dim / 2;
    const int64_t jobs = seq * num_heads;
    for_each_1d(q, jobs, [=](int64_t g, int64_t) {
        const int64_t s = g / num_heads;
        const int32_t h = static_cast<int32_t>(g - s * num_heads);
        float* qrow = qbuf + (s * num_heads + h) * head_dim;
        float* krow = kbuf + (s * num_heads + h) * head_dim;
        float sq = 0.0f, sk = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) { sq += qrow[d] * qrow[d]; sk += krow[d] * krow[d]; }
        const float rq = 1.0f / sycl::sqrt(sq / head_dim + eps);
        const float rk = 1.0f / sycl::sqrt(sk / head_dim + eps);
        // normalize the whole head first (affine weight = qk_norm_scale)
        for (int32_t d = 0; d < head_dim; ++d) {
            qrow[d] = qrow[d] * rq * norm_w[d];
            krow[d] = krow[d] * rk * norm_w[d];
        }
        // rotate the first rot_dim dims (split-half: pairs (i, i+half))
        const float* c = cos_f32 + s * half;
        const float* sn = sin_f32 + s * half;
        for (int32_t i = 0; i < half; ++i) {
            const float q0 = qrow[i], q1 = qrow[i + half];
            const float k0 = krow[i], k1 = krow[i + half];
            const float cc = c[i], ss = sn[i];
            qrow[i] = q0 * cc - q1 * ss;
            qrow[i + half] = q0 * ss + q1 * cc;
            krow[i] = k0 * cc - k1 * ss;
            krow[i + half] = k0 * ss + k1 * cc;
        }
    });
}

void launch_attn_bidir(queue& q, const float* qbuf, const float* kbuf, const float* vbuf, float* out,
                       int64_t seq, int32_t num_heads, int32_t head_dim, float scale) {
    const int64_t jobs = seq * num_heads * head_dim;
    const int64_t row_stride = static_cast<int64_t>(num_heads) * head_dim;
    for_each_1d(q, jobs, [=](int64_t g, int64_t) {
        const int64_t t = g / (static_cast<int64_t>(num_heads) * head_dim);
        const int64_t rem = g - t * static_cast<int64_t>(num_heads) * head_dim;
        const int32_t h = static_cast<int32_t>(rem / head_dim);
        const int32_t d = static_cast<int32_t>(rem - static_cast<int64_t>(h) * head_dim);
        const float* qrow = qbuf + t * row_stride + static_cast<int64_t>(h) * head_dim;
        const float* kbase = kbuf + static_cast<int64_t>(h) * head_dim;
        const float* vbase = vbuf + static_cast<int64_t>(h) * head_dim + d;
        float m = -1e30f;
        for (int64_t j = 0; j < seq; ++j) {
            const float* krow = kbase + j * row_stride;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < head_dim; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            m = sycl::fmax(m, sv);
        }
        float l = 0.0f, acc = 0.0f;
        for (int64_t j = 0; j < seq; ++j) {
            const float* krow = kbase + j * row_stride;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < head_dim; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            const float p = sycl::exp(sv - m);
            l += p;
            acc += p * vbase[j * row_stride];
        }
        out[t * row_stride + static_cast<int64_t>(h) * head_dim + d] = acc / l;
    });
}

void launch_out_proj_residual(queue& q, const float* x, const float* w, const float* b,
                              const float* residual, const float* scale, float* out,
                              int64_t rows, int32_t dim) {
    for_each_1d(q, rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t f = static_cast<int32_t>(g - r * dim);
        const float* x_row = x + r * dim;
        const float* w_row = w + static_cast<int64_t>(f) * dim;
        float acc = b ? b[f] : 0.0f;
        for (int32_t i = 0; i < dim; ++i) acc += x_row[i] * w_row[i];
        out[g] = residual[g] + scale[f] * acc;
    });
}

void launch_ffn_swiglu(queue& q, const float* x, const float* norm2_w, const float* w1,
                       const float* b1, const float* w2, const float* b2,
                       const float* scale2, float* out, float* tmp,
                       int64_t rows, int32_t dim, int32_t inner, float eps) {
    // pass 1: tmp[r, f] = silu(gate) * up with gate = h @ w1[f] (f in [0, inner)), up = h @ w1[inner+f]
    for_each_1d(q, rows * inner, [=](int64_t g, int64_t) {
        const int64_t r = g / inner;
        const int32_t f = static_cast<int32_t>(g - r * inner);
        const float* x_row = x + r * dim;
        float ss = 0.0f;
        for (int32_t i = 0; i < dim; ++i) ss += x_row[i] * x_row[i];
        const float rstd = 1.0f / sycl::sqrt(ss / static_cast<float>(dim) + eps);
        const float* wg = w1 + static_cast<int64_t>(f) * dim;
        const float* wu = w1 + static_cast<int64_t>(inner + f) * dim;
        float ag = b1 ? b1[f] : 0.0f;
        float au = b1 ? b1[inner + f] : 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            const float h = x_row[i] * rstd * norm2_w[i];
            ag += h * wg[i];
            au += h * wu[i];
        }
        const float silu = ag / (1.0f + sycl::exp(-ag));
        tmp[g] = silu * au;
    });
    // pass 2: out = x + scale2 * (tmp @ w2^T + b2)
    for_each_1d(q, rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t d = static_cast<int32_t>(g - r * dim);
        const float* t_row = tmp + r * inner;
        const float* w_row = w2 + static_cast<int64_t>(d) * inner;
        float acc = b2 ? b2[d] : 0.0f;
        for (int32_t i = 0; i < inner; ++i) acc += t_row[i] * w_row[i];
        out[g] = x[g] + scale2[d] * acc;
    });
}

void launch_layer_norm(queue& q, const float* x, const float* w, const float* b,
                       float* out, int64_t rows, int32_t dim, float eps) {
    for_each_1d(q, rows * dim, [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t d = static_cast<int32_t>(g - r * dim);
        const float* row = x + r * dim;
        float sum = 0.0f, sq = 0.0f;
        for (int32_t i = 0; i < dim; ++i) { const float v = row[i]; sum += v; sq += v * v; }
        const float mean = sum / static_cast<float>(dim);
        const float var = sycl::fmax(0.0f, sq / static_cast<float>(dim) - mean * mean);
        const float rstd = 1.0f / sycl::sqrt(var + eps);
        out[g] = (row[d] - mean) * rstd * (w ? w[d] : 1.0f) + (b ? b[d] : 0.0f);
    });
}

void launch_proj_out_unpatchify_finalize(queue& q,
    const float* h, const float* w, const float* bias,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w, bool finalize) {
    const int32_t out_t = latent_t * patch_size_t;
    const int32_t out_h = latent_h * patch_size;
    const int32_t out_w = latent_w * patch_size;
    const int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    const int64_t jobs = static_cast<int64_t>(B) * num_patches * patch_dim;
    const int64_t out_frame = static_cast<int64_t>(out_h) * out_w;
    for_each_1d(q, jobs, [=](int64_t g, int64_t) {
        const int64_t b = g / (static_cast<int64_t>(num_patches) * patch_dim);
        const int64_t rem = g - b * static_cast<int64_t>(num_patches) * patch_dim;
        const int32_t p = static_cast<int32_t>(rem / patch_dim);
        const int32_t sub = static_cast<int32_t>(rem - static_cast<int64_t>(p) * patch_dim);
        const int32_t c = sub / (patch_size_t * patch_size * patch_size);
        const int32_t rem2 = sub - c * patch_size_t * patch_size * patch_size;
        const int32_t dt = rem2 / (patch_size * patch_size);
        const int32_t rem3 = rem2 - dt * patch_size * patch_size;
        const int32_t dh = rem3 / patch_size;
        const int32_t dw = rem3 - dh * patch_size;
        const float* prow = h + (b * num_patches + p) * static_cast<int64_t>(dim);
        const float* w_row = w + static_cast<int64_t>(sub) * dim;
        float acc = bias ? bias[sub] : 0.0f;
        for (int32_t i = 0; i < dim; ++i) acc += prow[i] * w_row[i];
        const int32_t lt = p / (latent_h * latent_w);
        const int32_t rem4 = p - lt * latent_h * latent_w;
        const int32_t lh = rem4 / latent_w;
        const int32_t lw = rem4 - lh * latent_w;
        const int32_t ft = lt * patch_size_t + dt;
        const int32_t fh = lh * patch_size + dh;
        const int32_t fw = lw * patch_size + dw;
        float v = acc;
        if (finalize && c < 3) {
            v = v * kImgStd[c] + kImgMean[c];
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        const int64_t out_idx = (static_cast<int64_t>(b) * out_channels + c) * out_t * out_frame +
                                static_cast<int64_t>(ft) * out_frame +
                                static_cast<int64_t>(fh) * out_w + fw;
        rgb_out[out_idx] = v;
    });
}

void build_rope_cos_sin(queue& q, float* cos_out, float* sin_out,
                        int32_t latent_t, int32_t latent_h, int32_t latent_w,
                        int32_t num_suffix, int32_t rot_dim, float rotary_base) {
    constexpr int32_t kNDim = 3;
    const int32_t half_rot = rot_dim / 2;
    const int32_t freqs_per_axis = rot_dim / (2 * kNDim);
    const int32_t num_patches = latent_t * latent_h * latent_w;
    const int32_t seq_len = num_patches + num_suffix;
    for_each_1d(q, static_cast<int64_t>(seq_len) * half_rot, [=](int64_t g, int64_t) {
        const int64_t s = g / half_rot;
        const int32_t idx = static_cast<int32_t>(g - s * half_rot);
        if (s >= num_patches) { cos_out[g] = 1.0f; sin_out[g] = 0.0f; return; }
        const int32_t ax = idx / freqs_per_axis;
        const int32_t f = idx - ax * freqs_per_axis;
        const float exponent = static_cast<float>(2 * kNDim * f) / static_cast<float>(rot_dim);
        const float inv_freq = 1.0f / sycl::pow(rotary_base, exponent);
        const int32_t ti = static_cast<int32_t>(s) / (latent_h * latent_w);
        const int32_t rem = static_cast<int32_t>(s) - ti * latent_h * latent_w;
        const int32_t hi = rem / latent_w;
        const int32_t wi = rem - hi * latent_w;
        const float ct = 2.0f * ((static_cast<float>(ti) + 0.5f) / static_cast<float>(latent_t)) - 1.0f;
        const float ch = 2.0f * ((static_cast<float>(hi) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
        const float cw = 2.0f * ((static_cast<float>(wi) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
        const float coord = ax == 0 ? ct : (ax == 1 ? ch : cw);
        const float angle = kTwoPi * coord * inv_freq;
        cos_out[g] = sycl::cos(angle);
        sin_out[g] = sycl::sin(angle);
    });
}

// ---------------------------------------------------------------------------
// Generic tiled GEMM (f32): C[M,N] = A[M,K] @ B^T (B is [N, K] row-major) (+ bias[N]).
// Tiles 16 rows x 32 cols per work-item; used as the f32 fallback for the
// video decoder's linear layers when oneDNN is unavailable.
// ---------------------------------------------------------------------------
void launch_gemm(queue& q, const float* A, const float* B, const float* bias,
                 float* C, int64_t M, int32_t K, int32_t N) {
    constexpr int32_t kTM = 16;
    constexpr int32_t kTN = 32;
    const int64_t tiles_m = (M + kTM - 1) / kTM;
    const int64_t tiles_n = (N + kTN - 1) / kTN;
    const int64_t jobs = tiles_m * tiles_n;
    for_each_1d(q, jobs, [=](int64_t g, int64_t) {
        const int64_t tm = g / tiles_n;
        const int64_t tn = g - tm * tiles_n;
        const int64_t m0 = tm * kTM;
        const int32_t n0 = static_cast<int32_t>(tn * kTN);
        for (int64_t m = m0; m < m0 + kTM && m < M; ++m) {
            const float* a = A + m * K;
            for (int32_t n = n0; n < n0 + kTN && n < N; ++n) {
                const float* b = B + static_cast<int64_t>(n) * K;
                float acc = bias ? bias[n] : 0.0f;
                for (int32_t k = 0; k < K; ++k) acc += a[k] * b[k];
                C[m * N + n] = acc;
            }
        }
    });
}

}  // namespace kernels
}  // namespace xpu_av_vd

// ===========================================================================
// Additional helpers (phase 15 additions for the video decoder host path)
// ===========================================================================
namespace xpu_av_vd {
namespace kernels {

void launch_extract_cols(queue& q, const float* src, float* dst, int64_t rows,
                         int32_t stride, int32_t off, int32_t n) {
    for_each_1d(q, rows * static_cast<int64_t>(n), [=](int64_t g, int64_t) {
        const int64_t r = g / n;
        const int32_t c = static_cast<int32_t>(g - r * n);
        dst[g] = src[r * stride + off + c];
    });
}

void launch_transpose_cn(queue& q, const float* src, float* dst, int32_t C, int64_t N) {
    for_each_1d(q, N * static_cast<int64_t>(C), [=](int64_t g, int64_t) {
        const int64_t n = g / C;
        const int32_t c = static_cast<int32_t>(g - n * C);
        dst[g] = src[static_cast<int64_t>(c) * N + n];
    });
}

void launch_add_scaled_rows(queue& q, float* x, const float* y, const float* scale,
                            int64_t rows, int32_t dim) {
    for_each_1d(q, rows * static_cast<int64_t>(dim), [=](int64_t g, int64_t) {
        const int32_t d = static_cast<int32_t>(g % dim);
        x[g] += scale[d] * y[g];
    });
}

void launch_scale_rows(queue& q, float* x, const float* scale, int64_t rows, int32_t dim) {
    for_each_1d(q, rows * static_cast<int64_t>(dim), [=](int64_t g, int64_t) {
        const int32_t d = static_cast<int32_t>(g % dim);
        x[g] *= scale[d];
    });
}

void launch_swiglu_act(queue& q, const float* g, float* mid, int64_t rows, int32_t inner) {
    for_each_1d(q, rows * static_cast<int64_t>(inner), [=](int64_t i, int64_t) {
        const int64_t r = i / inner;
        const int32_t f = static_cast<int32_t>(i - r * inner);
        const float* gr = g + r * 2 * static_cast<int64_t>(inner);
        const float gate = gr[f];
        const float up = gr[inner + f];
        const float silu = gate / (1.0f + sycl::exp(-gate));
        mid[i] = silu * up;
    });
}

void launch_residual_scaled(queue& q, const float* x, const float* y, const float* scale,
                            float* out, int64_t rows, int32_t dim) {
    for_each_1d(q, rows * static_cast<int64_t>(dim), [=](int64_t g, int64_t) {
        const int32_t d = static_cast<int32_t>(g % dim);
        out[g] = x[g] + scale[d] * y[g];
    });
}

void launch_finalize_rgb(queue& q, const float* raw, float* out, int64_t total,
                         int64_t frame_stride, int64_t channel_stride) {
    // layout: raw[b, c, f, h, w] with channel_stride = t*h*w and frame_stride = h*w (all
    // frames contiguous inside a channel for B=1).  channel index = (g / channel_stride) % 3.
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int32_t c = static_cast<int32_t>((g / channel_stride) % 3);
        float v = raw[g] * kImgStd[c] + kImgMean[c];
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        out[g] = v;
    });
    (void)frame_stride;
}

// b [.., dim_len] blended with a [.., dim_len] on the first `blend_extent` positions
// along the -2 axis (rows within each channel): out[.., r< E] = a[.., dim_len-E+r]*wa +
// b[.., r]*wb, out[.., r>=E] = b[.., r].  For B=1, [C, dim_len, inner] layout.
void launch_blend_dim(queue& q, float* b, const float* a, int64_t outer, int64_t inner,
                      int32_t dim_len, int64_t axis_stride_rows, int32_t blend_extent) {
    // axis_stride_rows = inner (stride of the -2 axis element). outer = number of (c, ...)
    // slices; each slice: b_slice[r*inner + i] with E = blend_extent.
    (void)axis_stride_rows;
    const int64_t E = blend_extent;
    const int64_t total = outer * static_cast<int64_t>(dim_len) * inner;
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int64_t slice = g / (static_cast<int64_t>(dim_len) * inner);
        const int64_t rem = g - slice * static_cast<int64_t>(dim_len) * inner;
        const int64_t r = rem / inner;
        const int64_t i = rem - r * inner;
        if (r < E) {
            const float wa = 1.0f - static_cast<float>(r) / static_cast<float>(E);
            const float wb = static_cast<float>(r) / static_cast<float>(E);
            const int64_t ar = static_cast<int64_t>(dim_len) - E + r;
            b[g] = a[slice * static_cast<int64_t>(dim_len) * inner + ar * inner + i] * wa + b[g] * wb;
        }
    });
    (void)total;
}

void launch_blend_cols(queue& q, float* b, const float* a, int64_t outer, int64_t inner_rows,
                       int32_t dim_len, int32_t blend_extent) {
    // outer = number of chunks each of inner_rows rows; layout [outer, inner_rows, dim_len]
    // b[o, r, w<E] = a[o, r, dim_len-E+w]*wa + b[o, r, w]*wb
    const int64_t E = blend_extent;
    const int64_t total = outer * inner_rows * dim_len;
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int64_t row = g / dim_len;
        const int64_t w = g - row * dim_len;
        if (w < E) {
            const float wa = 1.0f - static_cast<float>(w) / static_cast<float>(E);
            const float wb = static_cast<float>(w) / static_cast<float>(E);
            const int64_t aw = static_cast<int64_t>(dim_len) - E + w;
            b[g] = a[row * dim_len + aw] * wa + b[g] * wb;
        }
    });
}

void launch_copy(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] = src[g]; });
}

void launch_scale_copy(queue& q, float* dst, const float* src, float s, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] = src[g] * s; });
}

void launch_add2(queue& q, float* dst, const float* a, const float* b, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { dst[g] = a[g] + b[g]; });
}

}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {

void launch_repeat_frames(queue& q, const float* src, float* dst, int32_t C, int32_t T,
                          int32_t T_out, int64_t yx) {
    const int64_t total = static_cast<int64_t>(C) * T_out * yx;
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int64_t t = (g / yx) % T_out;
        const int32_t ts = static_cast<int32_t>(t % T);
        const int64_t c = g / (static_cast<int64_t>(T_out) * yx);
        const int64_t rem = g - (c * T_out + t) * yx;
        dst[g] = src[(c * T + ts) * yx + rem];
    });
}

void launch_slice_frames(queue& q, const float* src, float* dst, int32_t C, int32_t t0,
                         int32_t tlen, int64_t src_t, int64_t dst_t, int64_t yx) {
    // dst[c, t, yx] = src[c, t0 + t, yx]  (src time extent = src_t, dst time extent = dst_t)
    const int64_t total = static_cast<int64_t>(C) * tlen * yx;
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int64_t t = (g / yx) % tlen;
        const int64_t c = g / (static_cast<int64_t>(tlen) * yx);
        const int64_t rem = g - (c * tlen + t) * yx;
        const int64_t st = t0 + t;
        dst[(c * dst_t + t) * yx + rem] =
            (st >= 0 && st < src_t) ? src[(c * src_t + st) * yx + rem] : 0.0f;
    });
}

void launch_blit_plane(queue& q, float* dst, const float* src,
                       int32_t F, int32_t th, int32_t tw, int32_t H, int32_t W,
                       int32_t y0, int32_t x0) {
    for_each_1d(q, static_cast<int64_t>(3) * F * th * tw, [=](int64_t g, int64_t) {
        const int64_t tp = static_cast<int64_t>(th) * tw;
        const int64_t f = (g / tp) % F;
        const int64_t rem = g - (g / tp) * tp;
        const int64_t yy = rem / tw;
        const int64_t xx = rem - yy * tw;
        const int64_t c = g / (static_cast<int64_t>(F) * tp);
        dst[((c * F + f) * H + (y0 + yy)) * W + (x0 + xx)] = src[g];
        (void)rem;
    });
}

void launch_extract_rect(queue& q, const float* src, float* dst, int32_t F, int32_t rows,
                         int32_t cols, int32_t H, int32_t W, int32_t y0, int32_t x0) {
    for_each_1d(q, static_cast<int64_t>(3) * F * rows * cols, [=](int64_t g, int64_t) {
        const int64_t tp = static_cast<int64_t>(rows) * cols;
        const int64_t f = (g / tp) % F;
        const int64_t rem = g - (g / tp) * tp;
        const int64_t yy = rem / cols;
        const int64_t xx = rem - yy * cols;
        const int64_t c = g / (static_cast<int64_t>(F) * tp);
        dst[g] = src[((c * F + f) * H + (y0 + yy)) * W + (x0 + xx)];
    });
}

void launch_finalize_frames(queue& q, const float* raw, float* out, int32_t C, int64_t F, int64_t hw) {
    const int64_t total = static_cast<int64_t>(C) * F * hw;
    for_each_1d(q, total, [=](int64_t g, int64_t) {
        const int64_t c = g / (F * hw);
        static constexpr float km[3] = {0.485f, 0.456f, 0.406f};
        static constexpr float ks[3] = {0.229f, 0.224f, 0.225f};
        float v = raw[g] * ks[c] + km[c];
        out[g] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    });
}

}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {

void launch_snake_alpha(queue& q, const float* x, const float* alpha, float* y,
                        int32_t B, int32_t C, int32_t L) {
    const int64_t numel = static_cast<int64_t>(B) * C * L;
    for_each_1d(q, numel, [=](int64_t g, int64_t) {
        const int32_t c = static_cast<int32_t>((g / L) % C);
        const float v = x[g];
        const float a = alpha[c];
        const float t = sycl::sin(a * v);
        y[g] = v + t * t / (a + 1e-9f);
    });
}

void launch_gelu_tanh(queue& q, const float* a, const float* b, float* out, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) {
        const float x = a[g];
        const float t = sycl::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x));
        const float gelu = 0.5f * x * (1.0f + t);
        out[g] = gelu * b[g];
    });
}

void launch_ln_affine(queue& q, const float* x, const float* w, const float* b, float* out,
                      int64_t rows, int32_t dim, float eps) {
    launch_layer_norm(q, x, w, b, out, rows, dim, eps);
}

void launch_mean_heads(queue& q, const float* head_out, float* pooled, int64_t rows,
                       int32_t H, int32_t D) {
    for_each_1d(q, rows * static_cast<int64_t>(D), [=](int64_t g, int64_t) {
        const int64_t r = g / D;
        const int32_t d = static_cast<int32_t>(g - r * D);
        float acc = 0.0f;
        for (int32_t h = 0; h < H; ++h) acc += head_out[(r * H + h) * D + d];
        pooled[g] = acc / static_cast<float>(H);
    });
}

void launch_adaptive_pool_c(queue& q, const float* in, float* out, int64_t T, int32_t D, int32_t C_out) {
    for_each_1d(q, T * static_cast<int64_t>(C_out), [=](int64_t g, int64_t) {
        const int64_t t = g / C_out;
        const int32_t o = static_cast<int32_t>(g - t * C_out);
        const int32_t d_start = static_cast<int32_t>((static_cast<int64_t>(o) * D) / C_out);
        const int32_t d_end = static_cast<int32_t>(((static_cast<int64_t>(o) + 1) * D + C_out - 1) / C_out);
        float acc = 0.0f;
        for (int32_t d = d_start; d < d_end; ++d) acc += in[t * D + d];
        out[g] = acc / static_cast<float>(d_end - d_start);
    });
}

void launch_attn_causal(queue& q, const float* qkv, float* head_out, int64_t T,
                        int32_t H, int32_t D) {
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));
    for_each_1d(q, T * H * static_cast<int64_t>(D), [=](int64_t g, int64_t) {
        const int64_t t = g / (static_cast<int64_t>(H) * D);
        const int64_t rem = g - t * static_cast<int64_t>(H) * D;
        const int32_t h = static_cast<int32_t>(rem / D);
        const int32_t d = static_cast<int32_t>(rem - static_cast<int64_t>(h) * D);
        const int64_t row = 3 * static_cast<int64_t>(H) * D;
        const float* qrow = qkv + t * row + h * D;
        // fused qkv rows are [q(D*H) | k(D*H) | v(D*H)]; k starts at H*D, v at 2*H*D
        const float* kbase = qkv + static_cast<int64_t>(H) * D + h * D;
        const float* vbase = qkv + 2 * static_cast<int64_t>(H) * D + h * D + d;
        float m = -1e30f;
        for (int64_t j = 0; j <= t; ++j) {
            const float* krow = kbase + j * row;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < D; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            m = sycl::fmax(m, sv);
        }
        float l = 0.0f, acc = 0.0f;
        for (int64_t j = 0; j <= t; ++j) {
            const float* krow = kbase + j * row;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < D; ++dd) sv += qrow[dd] * krow[dd];
            sv *= scale;
            const float p = sycl::exp(sv - m);
            l += p;
            acc += p * vbase[j * row];
        }
        head_out[t * H * static_cast<int64_t>(D) + h * D + d] = acc / l;
    });
}

void launch_mul2(queue& q, const float* a, const float* b, float* out, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) { out[g] = a[g] * b[g]; });
}
void launch_silu(queue& q, const float* a, float* out, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t) {
        const float x = a[g];
        out[g] = x / (1.0f + sycl::exp(-x));
    });
}

}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {
void launch_transpose_sdt(queue& q, const float* src, float* dst, int32_t S, int32_t D, int32_t T) {
    for_each_1d(q, static_cast<int64_t>(S) * T * D, [=](int64_t g, int64_t) {
        const int64_t s = g / (static_cast<int64_t>(T) * D);
        const int64_t rem = g - s * static_cast<int64_t>(T) * D;
        const int64_t t = rem / D;
        const int64_t d = rem - t * D;
        dst[g] = src[(s * D + d) * T + t];
    });
}
void launch_transpose_std(queue& q, const float* src, float* dst, int32_t S, int32_t D, int32_t T) {
    for_each_1d(q, static_cast<int64_t>(S) * D * T, [=](int64_t g, int64_t) {
        const int64_t s = g / (static_cast<int64_t>(D) * T);
        const int64_t rem = g - s * static_cast<int64_t>(D) * T;
        const int64_t d = rem / T;
        const int64_t t = rem - d * T;
        dst[g] = src[(s * T + t) * D + d];
    });
}
}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {
void launch_rms_norm(queue& q, const float* x, const float* w, float* out,
                     int64_t rows, int32_t dim, float eps) {
    for_each_1d(q, rows * static_cast<int64_t>(dim), [=](int64_t g, int64_t) {
        const int64_t r = g / dim;
        const int32_t d = static_cast<int32_t>(g - r * dim);
        const float* row = x + r * dim;
        float ss = 0.0f;
        for (int32_t i = 0; i < dim; ++i) ss += row[i] * row[i];
        const float rstd = 1.0f / sycl::sqrt(ss / static_cast<float>(dim) + eps);
        out[g] = row[d] * rstd * (w ? w[d] : 1.0f);
    });
}
}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {
void launch_split_qkv_interleaved(queue& q, const float* qkv, float* qout, float* kout, float* vout,
                                  int64_t seq, int32_t num_heads, int32_t head_dim) {
    // vendor layout: view(seq, num_heads, 3*head_dim) then chunk(3, dim=-1):
    //   q[h, d] = qkv[s, h*3*head_dim + d], k = +head_dim, v = +2*head_dim
    const int64_t row = 3 * static_cast<int64_t>(num_heads) * head_dim;
    for_each_1d(q, seq * num_heads * static_cast<int64_t>(head_dim), [=](int64_t g, int64_t) {
        const int64_t s = g / (static_cast<int64_t>(num_heads) * head_dim);
        const int64_t rem = g - s * static_cast<int64_t>(num_heads) * head_dim;
        const int32_t h = static_cast<int32_t>(rem / head_dim);
        const int32_t d = static_cast<int32_t>(rem - static_cast<int64_t>(h) * head_dim);
        const int64_t base = s * row + static_cast<int64_t>(h) * 3 * head_dim + d;
        qout[g] = qkv[base];
        kout[g] = qkv[base + head_dim];
        vout[g] = qkv[base + 2 * head_dim];
    });
}
}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {
void launch_finalize_channel(queue& q, const float* raw, float* out, int32_t c, int64_t n) {
    const float km[3] = {0.485f, 0.456f, 0.406f};
    const float ks[3] = {0.229f, 0.224f, 0.225f};
    const float mean = km[c < 0 ? 0 : (c > 2 ? 2 : c)];
    const float std = ks[c < 0 ? 0 : (c > 2 ? 2 : c)];
    for_each_1d(q, n, [=](int64_t g, int64_t) {
        float v = raw[g] * std + mean;
        out[g] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    });
}
}  // namespace kernels
}  // namespace xpu_av_vd

namespace xpu_av_vd {
namespace kernels {
// phase 28 (item 102): parallel softmax over rows.
// The original scalar version assigns one work-item per row and loops n=seq
// items sequentially (seq=1797 -> 57.5k rows x 1797 x 3 passes = ~310 M scalar
// ops per block, the dominant cost of a real decode tile).  This version keeps
// one work-group per row (kSoftmaxWG=256 lanes) with a shared-memory
// max/sum reduction; results are identical to the scalar version (same
// math: scale -> max -> exp -> sum -> normalize, f32 accumulation).
// Fallback to the scalar row when the row is tiny (n < 256) is unnecessary:
// the WG path handles any n (lanes guard with i < n).
void launch_softmax_rows(queue& q, float* data, int64_t rows, int32_t n, float scale) {
    if (rows <= 0 || n <= 0) return;
    constexpr size_t kLanes = 256;
    // Cap work-group count per launch so total work-items <= 98,304.
    const int64_t max_wgs = 98304 / static_cast<int64_t>(kLanes);  // 384
    int64_t r0 = 0;
    while (r0 < rows) {
        const int64_t count = std::min<int64_t>(max_wgs, rows - r0);
        try {
            q.submit([&](handler& cgh) {
                local_accessor<float, 1> red(range<1>(kLanes), cgh);  // kLanes floats
                cgh.parallel_for(nd_range<1>(range<1>(static_cast<size_t>(count) * kLanes),
                                             range<1>(kLanes)),
                                 [=](nd_item<1> it) {
                    const int64_t r = r0 + static_cast<int64_t>(it.get_group(0));
                    if (r >= rows) return;
                    const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
                    float* row = data + r * n;
                    float m = -1e30f;
                    for (int32_t i = static_cast<int32_t>(lid); i < n; i += kLanes) {
                        const float v = row[i] * scale;
                        row[i] = v;
                        m = sycl::fmax(m, v);
                    }
                    red[lid] = m;
                    sycl::group_barrier(it.get_group());
                    for (size_t s = kLanes / 2; s > 0; s >>= 1) {
                        if (lid < static_cast<int64_t>(s)) red[lid] = sycl::fmax(red[lid], red[lid + s]);
                        sycl::group_barrier(it.get_group());
                    }
                    m = red[0];
                    float sum = 0.0f;
                    for (int32_t i = static_cast<int32_t>(lid); i < n; i += kLanes) {
                        const float e = sycl::exp(row[i] - m);
                        row[i] = e;
                        sum += e;
                    }
                    red[lid] = sum;
                    sycl::group_barrier(it.get_group());
                    for (size_t s = kLanes / 2; s > 0; s >>= 1) {
                        if (lid < static_cast<int64_t>(s)) red[lid] += red[lid + s];
                        sycl::group_barrier(it.get_group());
                    }
                    const float inv = 1.0f / red[0];
                    for (int32_t i = static_cast<int32_t>(lid); i < n; i += kLanes) row[i] *= inv;
                });
            });
        } catch (...) {
            // fall back to the scalar row (should not happen on B70)
            for_each_1d(q, count, [=](int64_t rr, int64_t) {
                float* row = data + (r0 + rr) * n;
                float m = -1e30f;
                for (int32_t i = 0; i < n; ++i) { row[i] *= scale; m = sycl::fmax(m, row[i]); }
                float sum = 0.0f;
                for (int32_t i = 0; i < n; ++i) { row[i] = sycl::exp(row[i] - m); sum += row[i]; }
                const float inv = 1.0f / sum;
                for (int32_t i = 0; i < n; ++i) row[i] *= inv;
            });
        }
        r0 += count;
    }
}
}  // namespace kernels
}  // namespace xpu_av_vd
