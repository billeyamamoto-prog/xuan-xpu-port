// sycl_kernels.hpp — audio VAE + video VAE decoder SYCL kernels (Intel XPU).
//
// Mirrors xuan src/codecs/audio_vae/ (denorm, conv1d, conv_transpose1d, kaiser
// upsample/downsample, snake_beta, add/scale/clamp, all FP32) and
// src/codecs/video_vae/ ViT3D decoder (denormalize, post_quant_conv 1x1x1,
// linear x_embedder/proj_out, RMSNorm+QK RoPE+QKV+bidirectional attention,
// SwiGLU FFN, LayerNorm, unpatchify+Imagenet finalize).
//
// Original code, Apache-2.0.  B70-hardened in phase 15:
//   * NO __hip_bfloat16 (AMD type) — all kernels are FP32 (f32 storage, f32 acc).
//     The video decoder host path can optionally use oneDNN f32 GEMMs for large
//     linear layers; these scalar kernels are the correctness reference.
//   * kernels receive device USM pointers only (never host pointers).
//   * every kernel launch is <= 98,304 work-items (for_each_1d batching).
//   * sycl:: math functions only (no std:: libm on device).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>

namespace xpu_av_vd {
namespace kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;
constexpr size_t kDefaultLocal = 256;

template <typename Fn>
inline void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = kDefaultLocal) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        int64_t count = std::min<int64_t>(cap, total - base);
        size_t global = static_cast<size_t>(((count + (int64_t)local_size - 1) / (int64_t)local_size) * local_size);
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

// denorm: out[b,c,t] = in[b,c,t] * std[c] + mean[c]   [B, C, T]
void launch_denorm_c_t(queue& q, const float* in, const float* mean, const float* std_dev,
                       float* out, int32_t B, int32_t C, int32_t T);

// conv1d: y[b, oc, l_out] = sum_{ic,k} x[b, ic, l_in*stride - padding + k*dilation] * w[oc, ic, k] + bias[oc]
void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation);

// conv_transpose1d: y[b, oc, l_out] = sum_{ic,k : l_out == li*stride - padding + k} x[b,ic,li]*w[ic,oc,k] + bias[oc]
void launch_conv_transpose1d(queue& q, const float* x, const float* weight, const float* bias,
                             float* y, int32_t B, int32_t C_in, int32_t C_out,
                             int32_t L_in, int32_t kernel_size, int32_t stride,
                             int32_t padding);

// UpSample1d (alias-free, BigVGAN): replicate pad P=ratio*2-1 (= kernel//ratio-1) both sides,
// conv_transpose1d with per-channel filter [C,1,kernel], stride=ratio, then crop
// pad_left = P*ratio + (kernel-ratio)//2, pad_right = P*ratio + (kernel-ratio+1)//2, * ratio.
// filter is [kernel] (shared across channels).
void launch_kaiser_upsample(queue& q, const float* x, const float* filter, float* y,
                            int32_t B, int32_t C, int32_t L_in,
                            int32_t ratio, int32_t kernel_size);

// LowPassFilter1d + stride: replicate pad (kernel//2 - even, kernel//2), conv1d grouped, stride.
// filter [kernel].
void launch_kaiser_lowpass(queue& q, const float* x, const float* filter, float* y,
                           int32_t B, int32_t C, int32_t L_in,
                           int32_t stride, int32_t kernel_size);

// SnakeBeta: y = x + (1/beta) * sin^2(alpha * x) = x + sin(alpha*x)^2 / (exp(beta_log) + 1e-9)
// alpha/beta stored in log scale (alpha = exp(alpha_log[c]), beta = exp(beta_log[c])).
void launch_snake_beta(queue& q, const float* x, const float* alpha_log, const float* beta_log,
                       float* y, int32_t B, int32_t C, int32_t L);

// elementwise
void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n);
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n);
void launch_scale(queue& q, float* dst, const float* src, float scale, int64_t n);
void launch_clamp_inplace(queue& q, float* dst, float lo, float hi, int64_t n);

// ===========================================================================
// Video VAE decoder kernels (ViT3D), FP32
// ===========================================================================

// denormalize latents: out = in * std[c] + mean[c], [B, C, THW]
void launch_denormalize_latents(queue& q, const float* in, const float* mean, const float* std_dev,
                                float* out, int32_t B, int32_t C, int32_t THW);

// post_quant_conv 1x1x1 conv3d: [B, C_in, THW] -> [B, C_out, THW]
void launch_conv3d_1x1x1(queue& q, const float* x, const float* weight, const float* bias,
                         float* out, int32_t B, int32_t C_in, int32_t C_out, int32_t THW);

// linear: [rows, in_f] -> [rows, out_f], f32 acc; bias optional (nullptr).
void launch_linear(queue& q, const float* x, const float* weight, const float* bias,
                   float* out, int64_t rows, int32_t in_f, int32_t out_f);

// x_embedder: h_in [num_patches, C] -> out [num_patches + num_reg + 1, dim]:
//   rows [0, num_patches) = x_embedder(x) ; next num_reg rows = register_tokens ; last row = 0.
void launch_x_embedder(queue& q, const float* x, const float* w, const float* b,
                       const float* register_tokens, float* out,
                       int32_t num_patches, int32_t C, int32_t dim, int32_t num_reg);

// fused RMSNorm (over dim, affine weight, eps) of the row then linear to 3*dim (q,k,v) + bias.
// out [rows, 3*dim] f32.  norm_w [dim] f32.
void launch_rmsnorm_linear(queue& q, const float* x, const float* norm_w, float eps,
                           const float* w, const float* b, float* out,
                           int64_t rows, int32_t dim, int32_t out_f);

// per-head RMSNorm (over head_dim, affine weight qk_norm_scale [head_dim], eps) + split-half
// 3D RoPE on q and k, in place.  q,k [seq, num_heads*dim_head] f32.
// cos/sin [seq, rot_dim/2] f32 (suffix rows cos=1 sin=0).
// xuan split-half: x0 = x[.., 0:rot/2), x1 = x[.., rot/2:rot); out0 = x0*c - x1*s, out1 = x0*s + x1*c.
void launch_rmsnorm_qk_rope(queue& q, float* qbuf, float* kbuf,
                            const float* norm_w, const float* cos_f32, const float* sin_f32,
                            int64_t seq, int32_t num_heads, int32_t head_dim,
                            int32_t rot_dim, float eps);

// q,k,v layout [seq, num_heads, head_dim] f32 (row stride = num_heads*head_dim).
// bidirectional attention (no causal mask), fp32 online softmax: out [seq, num_heads, head_dim].
// scale = 1/sqrt(head_dim).  One work-item per (seq, head, d); O(seq^2) per output.
void launch_attn_bidir(queue& q, const float* qbuf, const float* kbuf, const float* vbuf, float* out,
                       int64_t seq, int32_t num_heads, int32_t head_dim, float scale);

// out-projection linear with residual addcmul: out = residual + scale * (attn_out @ w^T + b)
// x [rows, dim], w [dim, dim], b [dim], residual [rows, dim], scale [dim] per-dim.
void launch_out_proj_residual(queue& q, const float* x, const float* w, const float* b,
                              const float* residual, const float* scale, float* out,
                              int64_t rows, int32_t dim);

// SwiGLU FFN with pre-norm and scaled residual:
//   h = rmsnorm(x, norm2_w, eps)
//   g = h @ w1^T + b1   [rows, 2*inner]  (w1 [2*inner, dim]; first inner = gate, second = up)
//   mid = silu(g[:, :inner]) * g[:, inner:]
//   out = x + scale2 * (mid @ w2^T + b2)   (w2 [dim, inner], b2 [dim])
// x [rows, dim]; out [rows, dim]; tmp [rows, inner] scratch (caller-owned device buffer).
void launch_ffn_swiglu(queue& q, const float* x, const float* norm2_w, const float* w1,
                       const float* b1, const float* w2, const float* b2,
                       const float* scale2, float* out, float* tmp,
                       int64_t rows, int32_t dim, int32_t inner, float eps);

// LayerNorm (f32, affine weight+bias), out = (x-mean)/std * w + b.
void launch_layer_norm(queue& q, const float* x, const float* w, const float* b,
                       float* out, int64_t rows, int32_t dim, float eps);

// proj_out linear (dim -> out_channels*pt*p*p) then unpatchify + Imagenet finalize -> rgb [0,1] f32.
// h [B, num_patches, dim] f32 -> rgb_out [B, 3, latent_t*pt, latent_h*p, latent_w*p] f32.
void launch_proj_out_unpatchify_finalize(queue& q,
    const float* h, const float* w, const float* bias,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w, bool finalize);

// build 3D RoPE cos/sin tables [seq, rot_dim/2] f32 (matches xuan cpu_build_vit3d_rope_cos_sin).
// coords per axis: 2*((i+0.5)/n) - 1; angle = 2*pi*coord*inv_freq, inv_freq = 1/theta^(2*ndim*f/rot_dim)
// freq index f is per-axis (freqs_per_axis = rot_dim/(2*ndim)).
// suffix rows (s >= num_patches): cos=1, sin=0.
void build_rope_cos_sin(queue& q, float* cos_out, float* sin_out,
                        int32_t latent_t, int32_t latent_h, int32_t latent_w,
                        int32_t num_suffix, int32_t rot_dim, float rotary_base);

// ===========================================================================
// Generic tiled GEMM helpers (f32) — used for large linear layers.
// A [M, K], B [K, N] (row-major), C [M, N] = A @ B (+ bias[N] optional).
// ===========================================================================
void launch_gemm(queue& q, const float* A, const float* B, const float* bias,
                 float* C, int64_t M, int32_t K, int32_t N);


// copy a row slice: dst[r*n + c] = src[r*stride + off + c]  (used to split qkv rows)
void launch_extract_cols(queue& q, const float* src, float* dst, int64_t rows,
                         int32_t stride, int32_t off, int32_t n);

// transpose [C, N] -> [N, C] (for x_embedder on channel-first latents)
void launch_transpose_cn(queue& q, const float* src, float* dst, int32_t C, int64_t N);

// in-place: x = x + scale * y  (per-row per-dim scale [dim] applied to y[row, d])
void launch_add_scaled_rows(queue& q, float* x, const float* y, const float* scale,
                            int64_t rows, int32_t dim);

// in-place: x = x * scale (per-dim [dim])
void launch_scale_rows(queue& q, float* x, const float* scale, int64_t rows, int32_t dim);

// out = x + scale * (y @ w^T + b) for rows x (dim->dim) [same as launch_out_proj_residual]
// NOTE: launch_out_proj_residual already covers this.

// (gated) SwiGLU from an already computed w1 output: mid[r,f] = silu(g[r,f]) * g[r,f+inner]
// g [rows, 2*inner] -> mid [rows, inner]
void launch_swiglu_act(queue& q, const float* g, float* mid, int64_t rows, int32_t inner);

// residual addcmul: out = x + scale * y    (x, y [rows, dim], scale [dim])
void launch_residual_scaled(queue& q, const float* x, const float* y, const float* scale,
                            float* out, int64_t rows, int32_t dim);

// finalize: rgb[ft,fh,fw,c] = clamp(rgb_raw * std[c] + mean[c], 0, 1)  (raw layout [3, t, h, w])
void launch_finalize_rgb(queue& q, const float* raw, float* out, int64_t total,
                         int64_t frame_stride, int64_t channel_stride);

// blend along -2 (rows) of a tile: out[c, ft, fh, fw] = a*wa + b*wb on overlap rows
// a is the full tile (H rows), b is the newly decoded tile (H rows) blended with the
// previous strip: out rows [0, E) = a[..., H-E+row] * wa + b[..., row] * wb; rows
// [E, H) = b[..., row].  Implemented via two kernels: launch_blend_rows (in place on b
// for rows [0,E)) and the caller copies the rest.
void launch_blend_dim(queue& q, float* b, const float* a, int64_t outer, int64_t inner,
                      int32_t dim_len, int64_t axis_stride_rows, int32_t blend_extent);

// blend along -1 (cols): a [.., W], b [.., W], out [.., W] with out[.., w< E] =
// a[..., W-E+w]*wa + b[..., w]*wb ; w >= E = b[..., w].
void launch_blend_cols(queue& q, float* b, const float* a, int64_t outer, int64_t inner_rows,
                       int32_t dim_len, int32_t blend_extent);

// copy with per-row offset: dst[r, d] = src[r, d] (contiguous) — plain memcpy helper
void launch_copy(queue& q, float* dst, const float* src, int64_t n);

// scale copy: dst = src * s (elementwise, scalar)
void launch_scale_copy(queue& q, float* dst, const float* src, float s, int64_t n);

// add: dst = a + b (elementwise)
void launch_add2(queue& q, float* dst, const float* a, const float* b, int64_t n);

// repeat a frame: dst[c, t, y, x] = src[c, (t % T), y, x]  -> src [C, T, Y, X]
// (used for the still-frame z repeat and temporal pad).
void launch_repeat_frames(queue& q, const float* src, float* dst, int32_t C, int32_t T,
                          int32_t T_out, int64_t yx);

// copy a latent slice [z, clip_t, h, w] out of [z, zt, h, w] and zero-fill rows
// beyond the source; used to build each chunk's z slice on device.
void launch_slice_frames(queue& q, const float* src, float* dst, int32_t C, int32_t t0,
                         int32_t tlen, int64_t src_t, int64_t dst_t, int64_t yx);

// copy a tile (pixels) into a destination sub-rectangle of a frame plane
// dst [3, F, H, W], src [3, F, th, tw], at (y0,x0)  -- elementwise copy.
void launch_blit_plane(queue& q, float* dst, const float* src,
                       int32_t F, int32_t th, int32_t tw, int32_t H, int32_t W,
                       int32_t y0, int32_t x0);

// copy a sub-rectangle out of a plane into a strip buffer: dst[f, r, c] = src[f, y0+r, x0+c]
void launch_extract_rect(queue& q, const float* src, float* dst, int32_t F, int32_t rows,
                         int32_t cols, int32_t H, int32_t W, int32_t y0, int32_t x0);

// per-frame channel finalize on raw frames [3, F, h, w] (h,w arbitrary) -> dst [3,F,h,w]
// (same as launch_finalize_rgb but generic frame_h/frame_w).
void launch_finalize_frames(queue& q, const float* raw, float* out, int32_t C, int64_t F, int64_t hw);


// --- audio encode helpers --------------------------------------------------
// Snake1d: x + 1/alpha * sin^2(alpha * x); alpha stored directly (not log) per channel
void launch_snake_alpha(queue& q, const float* x, const float* alpha, float* y,
                        int32_t B, int32_t C, int32_t L);
// GELU (tanh approximate): 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715 x^3)))
void launch_gelu_tanh(queue& q, const float* a, const float* b, float* out, int64_t n);
// layernorm f32 [rows, dim] with affine weight/bias (eps)
void launch_ln_affine(queue& q, const float* x, const float* w, const float* b, float* out,
                      int64_t rows, int32_t dim, float eps);
// mean over heads: head_out [rows, H*D] -> [rows, D]  (mean across H heads per token)
void launch_mean_heads(queue& q, const float* head_out, float* pooled, int64_t rows, int32_t H, int32_t D);
// adaptive avg pool over time: pooled [T, D] -> out [T, C_out], each o averages d in
// [o*D/C_out, ceil((o+1)*D/C_out))  (torch adaptive_avg_pool1d semantics)
void launch_adaptive_pool_c(queue& q, const float* in, float* out, int64_t T, int32_t D, int32_t C_out);
// causal attention (bidirectional=false) on qkv [T, 3*D] -> head_out [T, H*D] with
// per-head scale 1/sqrt(D).  One work-item per (t, h, d).
void launch_attn_causal(queue& q, const float* qkv, float* head_out, int64_t T,
                        int32_t H, int32_t D);
// scalar fused: y = relu? no; elementwise mul: out = a * b
void launch_mul2(queue& q, const float* a, const float* b, float* out, int64_t n);
// silu: out = a * sigmoid(a)
void launch_silu(queue& q, const float* a, float* out, int64_t n);
// elementwise: dst += src (in place)
// (launch_add_inplace already declared)


// transpose per-sample [S, D, T] <-> [S, T, D]:  x_ct  [S, D, T] -> x_tc [S, T, D]
void launch_transpose_sdt(queue& q, const float* src, float* dst, int32_t S, int32_t D, int32_t T);
// x_tc [S, T, D] -> x_ct [S, D, T]
void launch_transpose_std(queue& q, const float* src, float* dst, int32_t S, int32_t D, int32_t T);


// RMSNorm (no mean centering): out = x * rstd * w, rstd = 1/sqrt(mean(x^2) + eps)
void launch_rms_norm(queue& q, const float* x, const float* w, float* out,
                     int64_t rows, int32_t dim, float eps);


// split the vendor-interleaved qkv: qkv [seq, num_heads, 3*head_dim] -> q,k,v [seq, num_heads*head_dim]
void launch_split_qkv_interleaved(queue& q, const float* qkv, float* qout, float* kout, float* vout,
                                  int64_t seq, int32_t num_heads, int32_t head_dim);


// finalize one channel: out[i] = clamp(raw[i]*std[c] + mean[c], 0, 1)  (Imagenet)
void launch_finalize_channel(queue& q, const float* raw, float* out, int32_t c, int64_t n);


// in-place softmax over the last dim: data [rows, n]; one work-item per row.
void launch_softmax_rows(queue& q, float* data, int64_t rows, int32_t n, float scale);

}  // namespace kernels
}  // namespace xpu_av_vd
