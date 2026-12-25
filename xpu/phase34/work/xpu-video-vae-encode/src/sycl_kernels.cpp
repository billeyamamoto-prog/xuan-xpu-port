// sycl_kernels.cpp — SYCL kernel bodies for the MiniMax-H3 video VAE encoder.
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
    const int64_t numel = static_cast<int64_t>(3) * t * h * w;
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t c = g / static_cast<int64_t>(t * h * w);
        const int64_t v = g - c * static_cast<int64_t>(t * h * w);
        const float x = in[g];
        const float m = mean[static_cast<size_t>(c)];
        const float s = std[static_cast<size_t>(c)];
        out[g] = ((x + 1.0f) * 0.5f - m) / s;
    });
}

// ===========================================================================
// causal_conv3d (NCHW)
// ===========================================================================
void launch_causal_conv3d(queue& q, const float* in, int32_t in_t, int32_t in_h,
                          int32_t in_w, float* out, int32_t& out_t, int32_t& out_h,
                          int32_t& out_w, const Conv3dSpec& spec, size_t local_size) {
    const int32_t front_t = spec.front_t;
    const int32_t t_num = in_t + front_t - spec.k_t;
    const int32_t h_num = in_h + spec.pad_top + spec.pad_bottom - spec.k_h;
    const int32_t w_num = in_w + spec.pad_left + spec.pad_right - spec.k_w;
    if (t_num < 0 || h_num < 0 || w_num < 0) return;
    out_t = t_num / spec.stride_t + 1;
    out_h = h_num / spec.stride_h + 1;
    out_w = w_num / spec.stride_w + 1;

    const int64_t out_hw = static_cast<int64_t>(out_h) * out_w;
    const int64_t out_thw = static_cast<int64_t>(out_t) * out_hw;
    const int64_t numel = static_cast<int64_t>(spec.out_ch) * out_thw;
    if (numel <= 0) return;

    const int64_t in_hw = static_cast<int64_t>(in_h) * in_w;
    const int64_t in_thw = static_cast<int64_t>(in_t) * in_hw;
    const int64_t khw = static_cast<int64_t>(spec.k_h) * spec.k_w;
    const int64_t kthw = static_cast<int64_t>(spec.k_t) * khw;
    const int64_t K = static_cast<int64_t>(spec.in_ch) * kthw;

    const int64_t weight_stride = K;  // [out_ch][K]

    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        const int64_t oc = g / out_thw;
        const int64_t rem = g - oc * out_thw;
        const int64_t ot = rem / out_hw;
        const int64_t orem = rem - ot * out_hw;
        const int64_t oh = orem / out_w;
        const int64_t ow = orem - oh * out_w;

        const float* w_row = spec.weight + oc * weight_stride;
        const float b0 = spec.bias ? spec.bias[oc] : 0.0f;

        float acc = b0;
        for (int64_t ic = 0; ic < spec.in_ch; ++ic) {
            const int64_t ic_base = ic * kthw;
            const float* in_ic = in + ic * in_thw;
            for (int64_t kt = 0; kt < spec.k_t; ++kt) {
                const int64_t it = ot * spec.stride_t - front_t + kt;
                if (it < 0 || it >= in_t) continue;  // causal zero -> contributes 0
                const int64_t it_hw = it * in_hw;
                for (int64_t kh = 0; kh < spec.k_h; ++kh) {
                    const int64_t iy = reflect_coord(static_cast<int32_t>(oh * spec.stride_h -
                                                             spec.pad_top + kh),
                                                     in_h);
                    const int64_t iy_w = iy * in_w;
                    for (int64_t kw = 0; kw < spec.k_w; ++kw) {
                        const int64_t ix = reflect_coord(static_cast<int32_t>(ow * spec.stride_w -
                                                             spec.pad_left + kw),
                                                         in_w);
                        const int64_t k_idx = ic_base + kt * khw + kh * spec.k_w + kw;
                        acc += in_ic[it_hw + iy_w + ix] * w_row[k_idx];
                    }
                }
            }
        }
        out[g] = spec.fuse_silu ? (acc / (1.0f + std::exp(-acc))) : acc;
    });
}

// ===========================================================================
// Phase 31: pad kernel (causal front zeros, reflect spatial) for fast paths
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
// GroupNorm stats: per (t, group) mean + rstd
// ===========================================================================
void launch_groupnorm_stats(queue& q, const float* in, float* mean_out, float* rstd_out,
                            int32_t channels, int32_t t, int32_t h, int32_t w,
                            int32_t num_groups, float eps, size_t local_size) {
    const int32_t cpg = channels / num_groups;
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const double inv_n = 1.0 / static_cast<double>(cpg * hw);
    const int64_t jobs = static_cast<int64_t>(t) * num_groups;

    for_each_1d(q, jobs, local_size, [=](int64_t j, int64_t /*total*/) {
        const int32_t tt = static_cast<int32_t>(j / num_groups);
        const int32_t g = static_cast<int32_t>(j - tt * num_groups);
        const int32_t cb = g * cpg;
        // phase 31 fix: the per-frame offset is tt*hw (frame size h*w inside a
        // channel plane), NOT tt*thw; the old tt*thw read far OOB for t > 1
        // (causal 17x64x64 run: ccs faults / job timeout / bcs+ccs resets).
        const int64_t base = static_cast<int64_t>(tt) * hw;
        double sum = 0.0, sq = 0.0;
        for (int32_t c = 0; c < cpg; ++c) {
            const int64_t ch = cb + c;
            const float* sp = in + static_cast<int64_t>(ch) * thw + base;
            for (int64_t i = 0; i < hw; ++i) {
                const double v = sp[i];
                sum += v;
                sq += v * v;
            }
        }
        const double mean = sum * inv_n;
        const double var = std::max(0.0, sq * inv_n - mean * mean);
        const float rstd = static_cast<float>(1.0 / std::sqrt(var + eps));
        mean_out[j] = static_cast<float>(mean);
        rstd_out[j] = rstd;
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
        const int32_t tt = static_cast<int32_t>(rem / hw);
        const int32_t gnum = static_cast<int32_t>(ch / cpg);
        const int64_t j = static_cast<int64_t>(tt) * num_groups + gnum;
        const float x = in[g];
        const float sc = gamma[ch] * rstd[j];
        const float sh = beta[ch] - static_cast<float>(mean[j]) * sc;
        const float y = x * sc + sh;
        out[g] = y / (1.0f + std::exp(-y));
    });
}

// ===========================================================================
// add_residual
// ===========================================================================
void launch_add_residual(queue& q, float* io, const float* residual, int64_t numel,
                         size_t local_size) {
    for_each_1d(q, numel, local_size, [=](int64_t g, int64_t /*total*/) {
        io[g] += residual[g];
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
        const float m = latents_mean[c];
        const float inv_s = 1.0f / latents_std[c];
        out[g] = (moments_mean[g] - m) * inv_s;
    });
}

}  // namespace sycl_kernels
}  // namespace xpu_vae
