// sycl_kernels.hpp — audio VAE + video VAE decoder SYCL kernels (Intel XPU prototype).
//
// Mirrors xuan src/codecs/audio_vae/ (denorm, conv1d, conv_transpose1d, kaiser
// upsample/downsample, snake_beta, add/scale/clamp, all FP32) and
// src/codecs/video_vae/ ViT3D decoder (denormalize, post_quant_conv 1x1x1,
// linear x_embedder/proj_out, RMSNorm+QK RoPE+QKV+bidirectional attention,
// SwiGLU FFN, LayerNorm, unpatchify+Imagenet finalize).
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here,
// so NOT compiled. Scalar SYCL correctness-first; on B70 replace the conv /
// linear / attention inner loops with oneDNN matmul or joint_matrix.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by batching the 1-D index space).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_av_vd {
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
// Audio VAE kernels (all FP32)
// ===========================================================================

// denorm_stereo: out[b,c,s,t] = in[b,c,s,t] * std[c] + mean[c]
void launch_denorm_stereo(queue& q, const float* in, const float* mean, const float* std_dev,
                          float* out, int32_t B, int32_t C, int32_t S, int32_t T);

// conv1d: y[b, oc, l_out] = sum_{ic, k} x[b, ic, l_in_offset+k] * w[oc, ic, k] + bias[oc]
void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation);

// conv_transpose1d: y[b, out_ch, l_out] = sum x[in_ch, l_in] * w[in_ch, out_ch, k]
//   l_out = (L_in-1)*stride - 2*padding + kernel_size
void launch_conv_transpose1d(queue& q, const float* x, const float* weight, const float* bias,
                             float* y, int32_t B, int32_t C_in, int32_t C_out,
                             int32_t L_in, int32_t kernel_size, int32_t stride,
                             int32_t padding);

// upsample1d kaiser: zero-insert 2x, convolve with filter [up_kernel_size], ratio=2
void launch_upsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                              int32_t B, int32_t C, int32_t L_in,
                              int32_t ratio, int32_t kernel_size);

// downsample1d kaiser: convolve filter then decimate by 2
void launch_downsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                                int32_t B, int32_t C, int32_t L_in,
                                int32_t ratio, int32_t kernel_size);

// snake_beta: y = x / sinh(exp_alpha * x) * exp(inv_exp_beta), per channel
void launch_snake_beta(queue& q, const float* x, const float* exp_alpha, const float* inv_exp_beta,
                       float* y, int32_t B, int32_t C, int32_t L);

// elementwise
void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n);
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n);
void launch_clamp(queue& q, float* dst, float lo, float hi, int64_t n);

// ===========================================================================
// Video VAE decoder kernels (ViT3D)
// ===========================================================================

// denormalize latents: out = in * std[c] + mean[c], [B, C, T, H, W]
void launch_denormalize_latents(queue& q, const float* in, const float* mean, const float* std_dev,
                                float* out, int32_t B, int32_t C, int32_t T, int32_t H, int32_t W);

// post_quant_conv 1x1x1 conv3d: [B, C_in, T, H, W] -> [B, C_out, T, H, W]
void launch_conv3d_1x1x1(queue& q, const float* x, const float* weight, const float* bias,
                         float* out, int32_t B, int32_t C_in, int32_t C_out,
                         int32_t T, int32_t H, int32_t W);

// linear: [B*seq, in_f] -> [B*seq, out_f], bf16 accumulation in f32
void launch_linear(queue& q, const float* x, const float* weight, const float* bias,
                   float* out, int64_t rows, int32_t in_f, int32_t out_f);

// RMSNorm + QK split-half RoPE in place on q,k [B*seq, num_heads, head_dim] (bf16 storage, f32 acc)
// cos/sin [seq, rot_dim/2] f32; rot_dim split across sections handled by caller via cos/sin tables.
// phase 18: norm_w is FP32 on the decoder (host weight views are const float*,
// xuan's ViT3D RMSNorm weight is FP32 in the residual stream design); the bf16
// overload is kept for callers that stage bf16 norm weights.
void launch_rmsnorm_qk_rope(queue& q,
    __hip_bfloat16* qbuf, __hip_bfloat16* kbuf,
    const float* norm_w, const float* cos_f32, const float* sin_f32,
    int64_t seq, int32_t num_heads, int32_t head_dim, int32_t rot_dim, float eps);
void launch_rmsnorm_qk_rope(queue& q,
    __hip_bfloat16* qbuf, __hip_bfloat16* kbuf,
    const __hip_bfloat16* norm_w, const float* cos_f32, const float* sin_f32,
    int64_t seq, int32_t num_heads, int32_t head_dim, int32_t rot_dim, float eps);

// QKV linear + bidirectional varlen attention (no causal mask), fp32 softmax, online.
// qkv_in [B*seq, dim] bf16 -> attn_out [B*seq, dim] bf16.
// cu_seqlens [num_seqs+1] int32.
void launch_qkv_bidir_attn(queue& q,
    const __hip_bfloat16* qkv_in, __hip_bfloat16* attn_out,
    const float* q_w, const float* q_b, const float* k_w, const float* k_b,
    const float* v_w, const float* v_b, const float* o_w, const float* o_b,
    int64_t seq, int32_t dim, int32_t num_heads, int32_t head_dim, float scale,
    const int32_t* cu_seqlens, int32_t num_seqs);

// RMSNorm + SwiGLU FFN: h = silu(x@w1+b1) * (x@w2+b2) -> @w3+b3, residual
// phase 18: ViT3D FFN is norm2(rmsnorm) -> ff_w1 (gate, up) -> silu*up ->
// ff_w2 (down) -> residual (no separate out_w/bias; see xuan video_vae.hpp
// run_vit3d_block_gpu).  The old 3-matrix signature is kept as an overload.
void launch_ffn_swiglu(queue& q,
    const __hip_bfloat16* x, __hip_bfloat16* out,
    const float* w1, const float* b1, const float* w2, const float* b2,
    int64_t seq, int32_t dim, int32_t ffn_inner, float eps);
void launch_ffn_swiglu(queue& q,
    const __hip_bfloat16* x, __hip_bfloat16* out,
    const float* w1, const float* b1, const float* w2, const float* b2,
    const float* w3, const float* b3,
    int64_t seq, int32_t dim, int32_t ffn_inner, float eps);

// LayerNorm (bf16 storage, f32 acc)
void launch_layer_norm(queue& q, const __hip_bfloat16* x, __hip_bfloat16* out,
                       const float* weight, const float* bias,
                       int64_t seq, int32_t dim, float eps);

// proj_out linear + unpatchify + Imagenet finalize:
// attn_out [B, num_patches, dim] bf16 -> rgb [B, 3, T*pt, H*p, W*p] f32 [0,1]
void launch_proj_out_unpatchify_finalize(queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w);

// build 3D RoPE cos/sin tables [seq, rot_dim/2] f32 (matches xuan cpu_build_vit3d_rope_cos_sin)
void build_rope_cos_sin(queue& q,
    float* cos_out, float* sin_out,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base);

}  // namespace kernels
}  // namespace xpu_av_vd
