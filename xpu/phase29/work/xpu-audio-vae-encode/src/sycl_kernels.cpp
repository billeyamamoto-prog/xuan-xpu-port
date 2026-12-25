// sycl_kernels.cpp — xpu-audio-vae-encode SYCL kernel bodies.
//
// MiniMaxAudioVAE DAC encoder kernels (all FP32, scalar correctness-first).
// Mirrors xuan src/codecs/audio_vae/ encoder (Apache-2.0).
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// compiles standalone; SYCL device bodies are stubs for fill-in on B70.
//
// Safety rules: kernels see device pointers only; single kernel <= 98,304
// work-items (for_each_1d batching); no weight overcommit.
#include "sycl_kernels.hpp"

#include <bit>
#include <cmath>
#include <numeric>

namespace xpu_audio_vae_encode {
namespace kernels {

using namespace sycl;

namespace {
// phase 17: fail() is used by launch_* above its original definition (line ~340)
// — forward declare it here so the file compiles under icpx/clang too.
inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}


// clamp helper
inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
}  // namespace

// ===========================================================================
// pad1d
// ===========================================================================
void launch_pad1d(queue& q, const float* x, float* y,
                  int32_t B, int32_t C, int32_t L_in,
                  int32_t pad_left, int32_t pad_right) {
    const int32_t L_out = L_in + pad_left + pad_right;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L_out);
        const int64_t rem = g - b * C * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - c * L_out);
        const int32_t li = lo - pad_left;
        y[g] = (li >= 0 && li < L_in)
                   ? x[static_cast<size_t>(b) * C * L_in + c * L_in + li]
                   : 0.0f;
    });
}

// ===========================================================================
// conv1d
// ===========================================================================
void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation) {
    const int32_t L_out =
        (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int64_t numel = static_cast<int64_t>(B) * C_out * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C_out * L_out);
        const int64_t rem = g - b * C_out * L_out;
        const int32_t oc = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - oc * L_out);
        const int32_t l_start = lo * stride - padding;
        float acc = bias ? bias[oc] : 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li = l_start + k * dilation;
            if (li < 0 || li >= L_in) continue;
            for (int32_t ic = 0; ic < C_in; ++ic) {
                acc += x[static_cast<size_t>(b) * C_in * L_in + ic * L_in + li] *
                       weight[static_cast<size_t>(oc) * C_in * kernel_size +
                              ic * kernel_size + k];
            }
        }
        y[g] = acc;
    });
}

// ===========================================================================
// downsample1d kaiser
// ===========================================================================
void launch_downsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                                int32_t B, int32_t C, int32_t L_in,
                                int32_t ratio, int32_t kernel_size) {
    const int32_t L_out = L_in / ratio;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L_out);
        const int64_t rem = g - b * C * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - c * L_out);
        const int32_t center = lo * ratio;
        const int32_t half = kernel_size / 2;
        float acc = 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li_k = center + (k - half);
            if (li_k < 0 || li_k >= L_in) continue;
            acc += x[static_cast<size_t>(b) * C * L_in + c * L_in + li_k] * filter[k];
        }
        y[g] = acc;
    });
}

// ===========================================================================
// upsample1d kaiser
// ===========================================================================
void launch_upsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                              int32_t B, int32_t C, int32_t L_in,
                              int32_t ratio, int32_t kernel_size) {
    const int32_t L_out = L_in * ratio;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L_out);
        const int64_t rem = g - b * C * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - c * L_out);
        const int32_t li = lo / ratio;
        const int32_t off = lo % ratio;
        float acc = 0.0f;
        const int32_t half = kernel_size / 2;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li_k = li + (k - half);
            if (li_k < 0 || li_k >= L_in) continue;
            acc += x[static_cast<size_t>(b) * C * L_in + c * L_in + li_k] *
                   filter[static_cast<size_t>(k) * ratio + off];
        }
        y[g] = acc;
    });
}

// ===========================================================================
// snake_beta
// ===========================================================================
void launch_snake_beta(queue& q, const float* x, const float* exp_alpha,
                       const float* inv_exp_beta, float* y,
                       int32_t B, int32_t C, int32_t L) {
    const int64_t numel = static_cast<int64_t>(B) * C * L;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L);
        const int64_t rem = g - b * C * L;
        const int32_t c = static_cast<int32_t>(rem / L);
        const float v = x[g];
        const float a = exp_alpha[c];
        const float sinh_ax = (std::exp(a * v) - std::exp(-a * v)) * 0.5f;
        y[g] = (sinh_ax == 0.0f) ? v : (v / sinh_ax) * inv_exp_beta[c];
    });
}

// ===========================================================================
// AMPBlock residual block
//   y = x + (1/num_kernels) * sum_j resblock_j(x)
//   resblock_j: act1d(downsample1d_kaiser(x)) -> conv1d -> act1d -> conv1d
//   act1d: upsample1d_kaiser(2x) -> snake_beta -> downsample1d_kaiser(2x)
// temp buffers (caller-provided): each [B, C, L]
// ===========================================================================
void launch_ampblock(queue& q, const float* x, float* y,
                     const float* down_filter, const float* up_filter,
                     const float* exp_alpha, const float* inv_exp_beta,
                     const float* w1, const float* b1,
                     const float* w2, const float* b2,
                     int32_t B, int32_t C, int32_t L,
                     int32_t kernel_size, int32_t up_kernel_size,
                     int32_t down_kernel_size,
                     float* temp_down, float* temp_up, float* temp_conv1,
                     float* temp_conv2, std::string* err) {
    if (!x || !y || !down_filter || !up_filter || !exp_alpha || !inv_exp_beta ||
        !w1 || !w2 || !temp_down || !temp_up || !temp_conv1 || !temp_conv2) {
        fail(err, "launch_ampblock: null pointer");
        return;
    }
    if (B <= 0 || C <= 0 || L <= 0) {
        fail(err, "launch_ampblock: invalid dims");
        return;
    }
    const int64_t n = static_cast<int64_t>(B) * C * L;

    // Downsample 2x: temp_down = downsample1d_kaiser(x, ratio=2)
    // L must be even; L_down = L/2
    const int32_t L_down = L / 2;
    launch_downsample1d_kaiser(q, x, down_filter, temp_down, B, C, L, 2, down_kernel_size);
    // snake_beta on downsampled
    launch_snake_beta(q, temp_down, exp_alpha, inv_exp_beta, temp_down, B, C, L_down);
    // Upsample 2x back: temp_up = upsample1d_kaiser(temp_down, ratio=2) -> [B,C,L]
    launch_upsample1d_kaiser(q, temp_down, up_filter, temp_up, B, C, L_down, 2, up_kernel_size);
    // act1d done: temp_up = act1d(x)

    // conv1: temp_conv1 = conv1d(temp_up, w1, b1) [B,C,L]
    launch_conv1d(q, temp_up, w1, b1, temp_conv1, B, C, C, L, kernel_size, 1,
                  kernel_size / 2, 1);
    // act1d(conv1): downsample -> snake -> upsample
    launch_downsample1d_kaiser(q, temp_conv1, down_filter, temp_down, B, C, L, 2,
                               down_kernel_size);
    launch_snake_beta(q, temp_down, exp_alpha, inv_exp_beta, temp_down, B, C, L_down);
    launch_upsample1d_kaiser(q, temp_down, up_filter, temp_up, B, C, L_down, 2,
                             up_kernel_size);
    // conv2: temp_conv2 = conv1d(temp_up, w2, b2) [B,C,L]
    launch_conv1d(q, temp_up, w2, b2, temp_conv2, B, C, C, L, kernel_size, 1,
                  kernel_size / 2, 1);
    // y = x + (1/num_kernels) * temp_conv2  -- num_kernels scaling applied by caller
    launch_add_inplace(q, temp_conv2, x, n);
    // scale by 1/num_kernels done outside (caller scales y)
    (void)err;
}

// ===========================================================================
// RVQ quantizer encode
// ===========================================================================
void launch_quantizer_rvq(queue& q, const float* quant_in,
                          const float* codebook,
                          int32_t* codes, float* quant_out,
                          int32_t B, int32_t latent_dim, int32_t Ta,
                          int32_t num_quantizers, int32_t codebook_size,
                          int32_t codebook_dim, std::string* err) {
    if (!quant_in || !codebook || !codes || !quant_out) {
        fail(err, "launch_quantizer_rvq: null pointer");
        return;
    }
    if (B <= 0 || latent_dim <= 0 || Ta <= 0 || num_quantizers <= 0 ||
        codebook_size <= 0 || codebook_dim <= 0) {
        fail(err, "launch_quantizer_rvq: invalid dims");
        return;
    }
    if (latent_dim % num_quantizers != 0) {
        fail(err, "launch_quantizer_rvq: latent_dim not divisible by num_quantizers");
        return;
    }
    const int32_t dim_per_q = latent_dim / num_quantizers;
    if (dim_per_q != codebook_dim) {
        fail(err, "launch_quantizer_rvq: dim_per_q != codebook_dim");
        return;
    }

    // One thread per (b, q, t): total = B * num_quantizers * Ta
    const int64_t total = static_cast<int64_t>(B) * num_quantizers * Ta;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (num_quantizers * Ta);
        const int64_t rem = g - b * num_quantizers * Ta;
        const int32_t qq = static_cast<int32_t>(rem / Ta);
        const int32_t t = static_cast<int32_t>(rem - qq * Ta);

        const float* qin = quant_in +
                           static_cast<size_t>(b) * latent_dim * Ta +
                           static_cast<size_t>(qq) * codebook_dim * Ta + t;
        const float* cb = codebook +
                          static_cast<size_t>(qq) * codebook_size * codebook_dim;

        int32_t best_k = 0;
        float best_dist = 0.0f;
        bool first = true;
        for (int32_t k = 0; k < codebook_size; ++k) {
            float dist = 0.0f;
            for (int32_t d = 0; d < codebook_dim; ++d) {
                const float diff = qin[static_cast<size_t>(d) * Ta] -
                                   cb[static_cast<size_t>(k) * codebook_dim + d];
                dist += diff * diff;
            }
            if (first || dist < best_dist) {
                best_dist = dist;
                best_k = k;
                first = false;
            }
        }
        codes[static_cast<size_t>(b) * num_quantizers * Ta +
              static_cast<size_t>(qq) * Ta + t] = best_k;

        // Dequantized: quant_out[b, qq*codebook_dim + d, t] = codebook[qq, best_k, d]
        float* qout = quant_out +
                      static_cast<size_t>(b) * latent_dim * Ta +
                      static_cast<size_t>(qq) * codebook_dim * Ta;
        const float* cbk = cb + static_cast<size_t>(best_k) * codebook_dim;
        for (int32_t d = 0; d < codebook_dim; ++d) {
            qout[static_cast<size_t>(d) * Ta + t] = cbk[d];
        }
    });
}

// ===========================================================================
// AttNProjection linear
// ===========================================================================
void launch_attn_projection(queue& q, const float* x, const float* weight,
                            const float* bias, float* y,
                            int32_t B, int32_t latent_dim, int32_t latent_channels,
                            int32_t Ta, std::string* err) {
    if (!x || !weight || !y) {
        fail(err, "launch_attn_projection: null pointer");
        return;
    }
    if (B <= 0 || latent_dim <= 0 || latent_channels <= 0 || Ta <= 0) {
        fail(err, "launch_attn_projection: invalid dims");
        return;
    }
    const int64_t total = static_cast<int64_t>(B) * latent_channels * Ta;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (latent_channels * Ta);
        const int64_t rem = g - b * latent_channels * Ta;
        const int32_t oc = static_cast<int32_t>(rem / Ta);
        const int32_t t = static_cast<int32_t>(rem - oc * Ta);
        float acc = bias ? bias[oc] : 0.0f;
        for (int32_t ic = 0; ic < latent_dim; ++ic) {
            acc += x[static_cast<size_t>(b) * latent_dim * Ta + ic * Ta + t] *
                   weight[static_cast<size_t>(oc) * latent_dim + ic];
        }
        y[g] = acc;
    });
}

// ===========================================================================
// Latent norm: y = (x - mean) / std
// ===========================================================================
void launch_norm_latent(queue& q, const float* x, const float* mean,
                        const float* std_dev, float* y,
                        int32_t B, int32_t C, int32_t STa, std::string* err) {
    if (!x || !mean || !std_dev || !y) {
        fail(err, "launch_norm_latent: null pointer");
        return;
    }
    if (B <= 0 || C <= 0 || STa <= 0) {
        fail(err, "launch_norm_latent: invalid dims");
        return;
    }
    const int64_t total = static_cast<int64_t>(B) * C * STa;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * STa);
        const int64_t rem = g - b * C * STa;
        const int32_t c = static_cast<int32_t>(rem / STa);
        const int32_t ta = static_cast<int32_t>(rem - c * STa);
        const float v = x[static_cast<size_t>(b) * C * STa + c * STa + ta];
        float s = std_dev[c];
        if (s == 0.0f) s = 1.0f;
        y[static_cast<size_t>(b) * C * STa + c * STa + ta] = (v - mean[c]) / s;
    });
}

// ===========================================================================
// Elementwise
// ===========================================================================
void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] += src[g]; });
}
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] *= scale; });
}
void launch_clamp(queue& q, float* dst, float lo, float hi, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        float v = dst[g];
        dst[g] = v < lo ? lo : (v > hi ? hi : v);
    });
}


}  // namespace kernels
}  // namespace xpu_audio_vae_encode
