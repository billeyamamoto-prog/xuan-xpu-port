// sycl_kernels.hpp — xpu-audio-vae-encode SYCL kernel declarations.
//
// MiniMaxAudioVAE DAC encoder kernels (all FP32, scalar correctness-first):
//   conv1d (downsample), downsample1d_kaiser, upsample1d_kaiser, snake_beta,
//   AMPBlock residual, RVQ quantizer encode, AttnProjection linear,
//   latent norm, waveform pad, stereo reshape.
//
// Mirrors xuan src/codecs/audio_vae/ encoder (Apache-2.0).
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Scalar SYCL
// correctness-first; on B70 replace conv/linear inner loops with oneDNN matmul
// or joint_matrix.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by batching the 1-D index space).
#pragma once

#include <string>

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_audio_vae_encode {
namespace kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;
constexpr size_t kDefaultLocal = 256;

template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = kDefaultLocal) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        int64_t count = std::min<int64_t>(cap, total - base);
        size_t global = static_cast<size_t>(((count + local_size - 1) / local_size) * local_size);
        q.submit([&](handler& cgh) {
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

// ===========================================================================
// Audio VAE encoder kernels (all FP32)
// ===========================================================================

// Pad waveform: y[b, c, l_out] = x[b, c, l] with zero padding [pad_left, pad_right]
// l_out = L_in + pad_left + pad_right
void launch_pad1d(queue& q, const float* x, float* y,
                  int32_t B, int32_t C, int32_t L_in,
                  int32_t pad_left, int32_t pad_right);

// conv1d: y[b, oc, l_out] = sum_{ic,k} x[b, ic, l_in_offset+k] * w[oc, ic, k] + bias[oc]
// l_out = (L_in + 2*padding - dilation*(kernel_size-1) - 1)/stride + 1
void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation);

// downsample1d kaiser: convolve filter [kernel_size] then decimate by ratio
// l_out = L_in / ratio  (L_in must be divisible by ratio)
void launch_downsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                                int32_t B, int32_t C, int32_t L_in,
                                int32_t ratio, int32_t kernel_size);

// upsample1d kaiser: zero-insert by ratio, convolve filter [kernel_size]
// l_out = L_in * ratio
void launch_upsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                              int32_t B, int32_t C, int32_t L_in,
                              int32_t ratio, int32_t kernel_size);

// snake_beta: y = x / sinh(exp_alpha * x) * exp(inv_exp_beta), per channel
void launch_snake_beta(queue& q, const float* x, const float* exp_alpha,
                       const float* inv_exp_beta, float* y,
                       int32_t B, int32_t C, int32_t L);

// AMPBlock residual block:
//   y = x + (1/num_kernels) * sum_j resblock_j(x)
//   resblock_j: act1d(downsample1d_kaiser(x)) -> conv1d -> act1d -> conv1d -> residual
//   act1d: upsample1d_kaiser(2x) -> snake_beta -> downsample1d_kaiser(2x)
// All in-place-ish with temp buffers provided by caller.
void launch_ampblock(queue& q, const float* x, float* y,
                     const float* down_filter, const float* up_filter,
                     const float* exp_alpha, const float* inv_exp_beta,
                     const float* w1, const float* b1,
                     const float* w2, const float* b2,
                     int32_t B, int32_t C, int32_t L,
                     int32_t kernel_size, int32_t up_kernel_size,
                     int32_t down_kernel_size,
                     float* temp_down, float* temp_up, float* temp_conv1,
                     float* temp_conv2,  // caller-provided temp, each [B,C,L]
                     std::string* err = nullptr);

// RVQ quantizer encode: for each (b, q, t), find nearest codebook entry.
// codes[b, q, t] = argmin_k || quant_in[b, q_dim_slice, t] - codebook[q, k, :] ||
// quant_out[b, :, t] = codebook[q, codes[b,q,t], :] concatenated across q.
// quant_in: [B, latent_dim, Ta] split into num_quantizers chunks of codebook_dim each.
// codebook: [num_quantizers, codebook_size, codebook_dim]
void launch_quantizer_rvq(queue& q, const float* quant_in,
                          const float* codebook,
                          int32_t* codes, float* quant_out,
                          int32_t B, int32_t latent_dim, int32_t Ta,
                          int32_t num_quantizers, int32_t codebook_size,
                          int32_t codebook_dim, std::string* err = nullptr);

// AttNProjection linear: y[b, oc, t] = sum_ic x[b, ic, t] * w[oc, ic] + bias[oc]
// x: [B, latent_dim, Ta] -> y: [B, latent_channels, Ta]
void launch_attn_projection(queue& q, const float* x, const float* weight,
                            const float* bias, float* y,
                            int32_t B, int32_t latent_dim, int32_t latent_channels,
                            int32_t Ta, std::string* err = nullptr);

// Latent norm: y[b, c, t] = (x[b, c, t] - mean[c]) / std[c]
// x, y: [B, C, Ta] (S=1 after stereo reshape handled by caller) or [B, C, S, Ta] flattened
void launch_norm_latent(queue& q, const float* x, const float* mean, const float* std_dev,
                        float* y, int32_t B, int32_t C, int32_t STa, std::string* err = nullptr);

// Elementwise
void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n);
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n);
void launch_clamp(queue& q, float* dst, float lo, float hi, int64_t n);

}  // namespace kernels
}  // namespace xpu_audio_vae_encode
