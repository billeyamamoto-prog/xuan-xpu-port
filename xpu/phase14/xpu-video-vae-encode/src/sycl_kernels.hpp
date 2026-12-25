// sycl_kernels.hpp — SYCL kernels for the MiniMax-H3 video VAE encoder (XPU port).
// Original code, Apache-2.0, derivative of xuan's encoder design.
//
// SAFETY CONTRACT (xuan-XPU port rules, see XPU_PORT_PHASE14.md):
//  * every pointer passed to a kernel is a DEVICE USM pointer (malloc_device); host
//    std::vector / NumPy pointers are never passed to a kernel (only q.memcpy);
//  * host<->device copies go through a pinned (malloc_host) staging allocation;
//  * every launch has <= kMaxWorkItemsPerLaunch (98,304) work-items: the 1-D index
//    space is split into batches by for_each_1d;
//  * the queue must be in-order so dependent launches execute in program order.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_vae {

namespace sycl_kernels {

using namespace sycl;

inline constexpr int64_t kMaxWorkItemsPerLaunch = 98304;

// Reflect (PyTorch 'reflect' padding) coordinate for width len. len==1 -> 0.
inline int32_t reflect_coord(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    const int32_t period = 2 * (len - 1);
    idx %= period;
    if (idx < 0) idx += period;
    if (idx >= len) idx = period - idx;
    return idx;
}

// Run a 1-D index-space kernel in batches never exceeding kMaxWorkItemsPerLaunch
// work-items per launch. `body` receives (global_idx, total).
template <typename Fn>
void for_each_1d(queue& q, int64_t total, size_t local_size, Fn&& body) {
    if (total <= 0) return;
    const int64_t cap = kMaxWorkItemsPerLaunch;
    int64_t base = 0;
    while (base < total) {
        const int64_t count = (total - base < cap) ? (total - base) : cap;
        const size_t global = static_cast<size_t>(((count + static_cast<int64_t>(local_size) - 1) /
                                                   static_cast<int64_t>(local_size)) *
                                                  static_cast<int64_t>(local_size));
        if (global > static_cast<size_t>(cap)) {
            // local rounding would exceed the cap -> fall back to exact global range
            q.submit([&](handler& cgh) {
                cgh.parallel_for(range<1>(static_cast<size_t>(count)), [=](id<1> idx) {
                    body(static_cast<int64_t>(idx[0]) + base, total);
                });
            });
        } else {
            q.submit([&](handler& cgh) {
                cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                    const int64_t g = static_cast<int64_t>(idx[0]) + base;
                    if (g < total) body(g, total);
                });
            });
        }
        base += count;
    }
}

// ---------------------------------------------------------------------------
// Pixel normalization: [3,T,H,W] f32 in [-1,1] -> ((x+1)*0.5 - mean)/std
// ---------------------------------------------------------------------------
void launch_normalize_pixels(queue& q, const float* in, float* out, int32_t t, int32_t h,
                             int32_t w, const float mean[3], const float std[3],
                             size_t local_size = 256);

// ---------------------------------------------------------------------------
// Causal 3D convolution, NCTHW layout.
//
// Input  : [in_ch, in_t, in_h, in_w]
// Output : [out_ch, out_t, out_h, out_w]
// Temporal: front-only zeros (front_t zeros; out_t = (in_t + front_t - k_t)/stride_t + 1)
// Spatial : reflect pad with (pad_top, pad_bottom, pad_left, pad_right).
// Reference semantics (ComfyUI/xuan CausalConv3d): the input is padded with zeros in
// front (and only front) in time, reflect in space, then a valid conv with stride is
// applied. For the single-frame case (in_t == 1, k_t == 3) the vendor truncates the
// temporal taps (autopad="causal_zero"): equivalent to keeping only the LAST temporal
// tap (weight[..., kt-1, :, :]) because the earlier taps hit the zero front pad.
// ---------------------------------------------------------------------------
struct Conv3dSpec {
    const float* weight;   // [out_ch, in_ch, k_t, k_h, k_w] contiguous (device)
    const float* bias;     // [out_ch] or nullptr (device)
    int32_t in_ch, out_ch;
    int32_t k_t, k_h, k_w;
    int32_t stride_t, stride_h, stride_w;
    int32_t front_t;       // causal front zeros (ignored when in_t == 1 && k_t > 1)
    int32_t pad_top, pad_bottom, pad_left, pad_right;
    bool fuse_silu = false;
};

// out_t/out_h/out_w are computed here (reference: valid conv after padding).
void launch_causal_conv3d(queue& q, const float* in, int32_t in_t, int32_t in_h,
                          int32_t in_w, float* out, int32_t& out_t, int32_t& out_h,
                          int32_t& out_w, const Conv3dSpec& spec, size_t local_size = 256);

// ---------------------------------------------------------------------------
// Temporal-isolated GroupNorm(32) + SiLU on [C, T, H, W] (NCTHW).
// Statistics per (t, group). Two kernels: stats then normalize+silu.
// stats layout: mean/rstd are [T * num_groups] device buffers.
// ---------------------------------------------------------------------------
void launch_groupnorm_stats(queue& q, const float* in, float* mean_out, float* rstd_out,
                            int32_t channels, int32_t t, int32_t h, int32_t w,
                            int32_t num_groups, float eps, size_t local_size = 256);

void launch_groupnorm_silu(queue& q, const float* in, const float* gamma, const float* beta,
                           const float* mean, const float* rstd, float* out,
                           int32_t channels, int32_t t, int32_t h, int32_t w,
                           int32_t num_groups, size_t local_size = 256);

// ---------------------------------------------------------------------------
// Elementwise out = io + residual (both [C, T, H, W] NCTHW).
// ---------------------------------------------------------------------------
void launch_add_residual(queue& q, float* io, const float* residual, int64_t numel,
                         size_t local_size = 256);

// Elementwise out = a + b (used for the residual-free case of the residual add).
void launch_add(queue& q, const float* a, const float* b, float* out, int64_t numel,
                size_t local_size = 256);

// ---------------------------------------------------------------------------
// Latent finalize: (mean - latents_mean) / latents_std, per channel, NCTHW.
// ---------------------------------------------------------------------------
void launch_finalize_latent(queue& q, const float* moments_mean, float* out, int32_t channels,
                            int32_t t, int32_t h, int32_t w, const float* latents_mean,
                            const float* latents_std, size_t local_size = 256);

}  // namespace sycl_kernels
}  // namespace xpu_vae
