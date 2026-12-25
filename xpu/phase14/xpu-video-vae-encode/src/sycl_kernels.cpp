// sycl_kernels.cpp — SYCL kernel bodies for the MiniMax-H3 video VAE encoder (XPU port).
// Original code, Apache-2.0, derivative of xuan's encoder design.
// All kernel pointers are device USM pointers; all launches <= 98,304 work-items.
#include "sycl_kernels.hpp"

#include <cmath>
#include <numeric>

namespace xpu_vae {
namespace sycl_kernels {

using namespace sycl;

// ===========================================================================
// normalize_pixels
// ===========================================================================
void launch_normalize_pixels(queue& q, const float* in, float* out, int32_t t, int32_t h,
                             int32_t w, const float mean[3], const float std[3],
                             size_t local_size) {
    const int64_t thw = static_cast<int64_t>(t) * h * w;
    const int64_t numel = 3 * thw;
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t c = g / thw;
        const float x = in[g];
        const float m = mean[static_cast<size_t>(c)];
        const float s = std[static_cast<size_t>(c)];
        out[g] = ((x + 1.0f) * 0.5f - m) / s;
    });
}

// ===========================================================================
// causal_conv3d (NCTHW)
//
// out[oc, ot, oh, ow] = bias[oc] + sum_{ic,kt,kh,kw} in[ic, it, iy, ix] * W[oc,ic,kt,kh,kw]
//   it = ot*stride_t - front_t + kt           (out of [0,in_t) -> 0; causal front pad)
//   iy = reflect(oh*stride_h - pad_top + kh, in_h)
//   ix = reflect(ow*stride_w - pad_left + kw, in_w)
// Single-frame (in_t == 1, k_t > 1): reference (ComfyUI autopad="causal_zero") truncates
// the temporal taps to the last one -> only kt == k_t-1 contributes (front pad zeros make
// the earlier taps zero). Implemented by the it<0 guard: for in_t==1, ot==0, kt<k_t-1
// gives it = kt - front_t < 0 when front_t = k_t-1, so only kt = k_t-1 is in range.
// ===========================================================================
void launch_causal_conv3d(queue& q, const float* in, int32_t in_t, int32_t in_h,
                          int32_t in_w, float* out, int32_t& out_t, int32_t& out_h,
                          int32_t& out_w, const Conv3dSpec& spec, size_t local_size) {
    const int32_t kt = spec.k_t, kh_ = spec.k_h, kw_ = spec.k_w;
    // valid conv after padding: out = floor((in + pad - k) / stride) + 1.
    // front_t = k_t - 1 (causal front zeros). For in_t == 1 the zero front pad makes every
    // temporal tap except the last hit zero, so only kti == k_t-1 contributes: this is
    // exactly ComfyUI's autopad="causal_zero" truncation (weight[..., -in_t:, :, :]).
    const int32_t t_pad = spec.front_t;
    const int32_t t_num = in_t + t_pad - kt;
    const int32_t h_num = in_h + spec.pad_top + spec.pad_bottom - kh_;
    const int32_t w_num = in_w + spec.pad_left + spec.pad_right - kw_;
    if (t_num < 0 || h_num < 0 || w_num < 0) {
        out_t = out_h = out_w = 0;
        return;
    }
    out_t = t_num / spec.stride_t + 1;
    out_h = h_num / spec.stride_h + 1;
    out_w = w_num / spec.stride_w + 1;

    const int64_t out_hw = static_cast<int64_t>(out_h) * out_w;
    const int64_t out_thw = static_cast<int64_t>(out_t) * out_hw;
    const int64_t numel = static_cast<int64_t>(spec.out_ch) * out_thw;
    if (numel <= 0) return;

    const int64_t in_hw = static_cast<int64_t>(in_h) * in_w;
    const int64_t in_thw = static_cast<int64_t>(in_t) * in_hw;
    const int64_t khw = static_cast<int64_t>(kh_) * kw_;
    const int64_t kthw = static_cast<int64_t>(kt) * khw;
    const int64_t in_ch = spec.in_ch;
    const int64_t K = in_ch * kthw;
    const int64_t out_ch = spec.out_ch;
    const float* w_base = spec.weight;
    const float* b_base = spec.bias;
    const int32_t st_t = spec.stride_t, st_h = spec.stride_h, st_w = spec.stride_w;
    const int32_t pad_top = spec.pad_top, pad_left = spec.pad_left;
    const int32_t front_t = spec.front_t;

    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t oc = g / out_thw;
        const int64_t rem = g - oc * out_thw;
        const int64_t ot = rem / out_hw;
        const int64_t orem = rem - ot * out_hw;
        const int64_t oh = orem / out_w;
        const int64_t ow = orem - oh * out_w;

        const float* w_row = w_base + oc * K;
        float acc = b_base ? b_base[oc] : 0.0f;

        for (int32_t c = 0; c < static_cast<int32_t>(in_ch); ++c) {
            const float* in_c = in + static_cast<int64_t>(c) * in_thw;
            const float* w_c = w_row + static_cast<int64_t>(c) * kthw;
            for (int32_t kti = 0; kti < kt; ++kti) {
                const int64_t it = ot * st_t + kti - t_pad;
                if (it < 0 || it >= in_t) continue;
                const float* in_t_p = in_c + it * in_hw;
                for (int32_t khi = 0; khi < kh_; ++khi) {
                    const int32_t iy = reflect_coord(static_cast<int32_t>(oh * st_h - pad_top + khi), in_h);
                    const float* in_y = in_t_p + static_cast<int64_t>(iy) * in_w;
                    const float* w_k = w_c + (static_cast<int64_t>(kti) * kh_ + khi) * kw_;
                    for (int32_t kwi = 0; kwi < kw_; ++kwi) {
                        const int32_t ix = reflect_coord(static_cast<int32_t>(ow * st_w - pad_left + kwi), in_w);
                        acc += in_y[ix] * w_k[kwi];
                    }
                }
            }
        }
        float v = acc;
        if (spec.fuse_silu) v = v / (1.0f + sycl::exp(-v));
        out[g] = v;
    });
}


// ===========================================================================
// Reflect spatial pad + causal front zero pad (for the oneDNN conv fast path).
// out[C, T+front_t, H+pt+pb, W+pl+pr]; out[c,t,y,x] = in[c, t-front_t, reflect(y-pt),
// reflect(x-pl)] with zeros when t-front_t < 0 (causal front zeros).
// ===========================================================================
void launch_pad_reflect_causal(queue& q, const float* in, float* out, int32_t c, int32_t t,
                               int32_t h, int32_t w, int32_t front_t, int32_t pt, int32_t pb,
                               int32_t pl, int32_t pr, size_t local_size) {
    const int32_t ot = t + front_t, oh = h + pt + pb, ow = w + pl + pr;
    const int64_t onum = static_cast<int64_t>(c) * ot * oh * ow;
    const int64_t in_thw = static_cast<int64_t>(t) * h * w;
    const int64_t in_hw = static_cast<int64_t>(h) * w;
    const int64_t o_hw = static_cast<int64_t>(oh) * ow;
    const int64_t o_thw = static_cast<int64_t>(ot) * o_hw;
    for_each_1d(q, onum, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t ch = g / o_thw;
        const int64_t r1 = g - ch * o_thw;
        const int64_t tt = r1 / o_hw;
        const int64_t r2 = r1 - tt * o_hw;
        const int64_t oy = r2 / ow;
        const int64_t ox = r2 - oy * ow;
        const int64_t it = tt - front_t;
        float v = 0.0f;
        if (it >= 0 && it < t) {
            const int32_t iy = reflect_coord(static_cast<int32_t>(oy - pt), h);
            const int32_t ix = reflect_coord(static_cast<int32_t>(ox - pl), w);
            v = in[ch * in_thw + it * in_hw + static_cast<int64_t>(iy) * w + ix];
        }
        out[g] = v;
    });
}

// ===========================================================================
// GroupNorm stats: per (t, group) mean + rstd (one work-item per (t, g); sequential
// reduction over the group's cpg*hw elements). x in [C,T,H,W].
// ===========================================================================
void launch_groupnorm_stats(queue& q, const float* in, float* mean_out, float* rstd_out,
                            int32_t channels, int32_t t, int32_t h, int32_t w,
                            int32_t num_groups, float eps, size_t local_size) {
    const int32_t cpg = channels / num_groups;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const float inv_n = 1.0f / static_cast<float>(static_cast<int64_t>(cpg) * hw);
    const int64_t jobs = static_cast<int64_t>(t) * num_groups;

    for_each_1d(q, jobs, local_size, [=](int64_t j, int64_t /*total*/) {
        const int32_t tt = static_cast<int32_t>(j / num_groups);
        const int32_t gi = static_cast<int32_t>(j - static_cast<int64_t>(tt) * num_groups);
        const int32_t cb = gi * cpg;
        const int64_t base = static_cast<int64_t>(tt) * hw;  // frame offset inside a channel
        float sum = 0.0f;
        float sq = 0.0f;
        for (int32_t c = 0; c < cpg; ++c) {
            const float* sp = in + static_cast<int64_t>(cb + c) * thw + base;
            for (int64_t i = 0; i < hw; ++i) {
                const float v = sp[i];
                sum += v;
                sq += v * v;
            }
        }
        const float mean = sum * inv_n;
        const float var = (sq * inv_n) - mean * mean;
        const float v_clamped = var > 0.0f ? var : 0.0f;
        mean_out[j] = mean;
        rstd_out[j] = 1.0f / sycl::sqrt(v_clamped + eps);
    });
}

void launch_groupnorm_silu(queue& q, const float* in, const float* gamma, const float* beta,
                           const float* mean, const float* rstd, float* out,
                           int32_t channels, int32_t t, int32_t h, int32_t w,
                           int32_t num_groups, size_t local_size) {
    const int32_t cpg = channels / num_groups;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const int64_t numel = static_cast<int64_t>(channels) * thw;

    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t ch = g / thw;
        const int64_t rem = g - ch * thw;
        const int32_t tt = static_cast<int32_t>(rem / hw);   // frame index
        const int64_t j = static_cast<int64_t>(tt) * num_groups + (ch / cpg);
        const float x = in[g];
        const float sc = gamma[ch] * rstd[j];
        const float sh = beta[ch] - mean[j] * sc;
        const float y = x * sc + sh;
        out[g] = y / (1.0f + sycl::exp(-y));
    });
}

// ===========================================================================
// add_residual: io += residual
// ===========================================================================
void launch_add_residual(queue& q, float* io, const float* residual, int64_t numel,
                         size_t local_size) {
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        io[g] += residual[g];
    });
}

void launch_add(queue& q, const float* a, const float* b, float* out, int64_t numel,
                size_t local_size) {
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        out[g] = a[g] + b[g];
    });
}

// ===========================================================================
// finalize_latent
// ===========================================================================
void launch_finalize_latent(queue& q, const float* moments_mean, float* out, int32_t channels,
                            int32_t t, int32_t h, int32_t w, const float* latents_mean,
                            const float* latents_std, size_t local_size) {
    const int64_t l_thw = static_cast<int64_t>(t) * h * w;
    const int64_t numel = static_cast<int64_t>(channels) * l_thw;
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t c = g / l_thw;
        out[g] = (moments_mean[g] - latents_mean[c]) / latents_std[c];
    });
}

}  // namespace sycl_kernels
}  // namespace xpu_vae
