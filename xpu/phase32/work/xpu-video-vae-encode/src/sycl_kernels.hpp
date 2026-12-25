// sycl_kernels.hpp — SYCL kernels for the MiniMax-H3 video VAE encoder (XPU port).
// Original code, Apache-2.0, derivative of xuan's encoder design.
//
// All launches respect kMaxWorkItemsPerLaunch (98,304) by batching the 1-D
// flattened output index space. The queue must be an in-order GPU queue so
// successive submits execute in program order.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_vae {

namespace sycl_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

inline int32_t reflect_coord(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    }
    return idx;
}

// Run a 1-D index-space kernel in batches never exceeding kMaxWorkItemsPerLaunch
// work-items per launch. `body` receives (global_idx, total) and must guard
// `global_idx < total` itself (the last batch may be short).
template <typename Fn>
void for_each_1d(queue& q, int64_t total, size_t local_size, Fn&& body) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(98304ULL);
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
// phase 18: the driver calls the 3-argument spelling with the default local size.
template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body) {
    for_each_1d(q, total, /*local_size=*/static_cast<size_t>(256), std::forward<Fn>(body));
}

// ---------------------------------------------------------------------------
// Pixel normalization: [1,3,T,H,W] f32 in [-1,1] -> ((x+1)*0.5 - mean)/std
// ---------------------------------------------------------------------------

void launch_normalize_pixels(queue& q, const float* in, float* out, int32_t t, int32_t h,
                             int32_t w, const float mean[3], const float std[3],
                             size_t local_size = 256);

// ---------------------------------------------------------------------------
// Causal 3D convolution, NCHW layout.
//
// Input  : [in_ch, in_t, in_h, in_w]  (n is folded into pointer offset)
// Output : [out_ch, out_t, out_h, out_w]
// Temporal : front-only causal zeros (front_t zeros, 0 on back).
// Spatial  : reflect pad with (pad_top, pad_bottom, pad_left, pad_right).
// ---------------------------------------------------------------------------

struct Conv3dSpec {
    const float* weight;   // [out_ch, in_ch, k_t, k_h, k_w] contiguous
    const float* bias;     // [out_ch] or nullptr
    int32_t in_ch, out_ch;
    int32_t k_t, k_h, k_w;
    int32_t stride_t, stride_h, stride_w;
    int32_t front_t;       // causal front zeros
    int32_t pad_top, pad_bottom, pad_left, pad_right;
    bool fuse_silu = false;
};

void launch_causal_conv3d(queue& q, const float* in, int32_t in_t, int32_t in_h,
                          int32_t in_w, float* out, int32_t& out_t, int32_t& out_h,
                          int32_t& out_w, const Conv3dSpec& spec, size_t local_size = 256);

// Phase 31: materialise the causal front zero pad + reflect spatial pad of
// [C,T,H,W] into a contiguous padded buffer (for the oneDNN/bf16 fast paths
// which take pad 0).  out dims: [c, t+front_t, h+pt+pb, w+pl+pr].
void launch_pad_reflect_causal(queue& q, const float* in, float* out, int32_t c, int32_t t,
                               int32_t h, int32_t w, int32_t front_t, int32_t pt, int32_t pb,
                               int32_t pl, int32_t pr, size_t local_size = 256);

#ifdef XPU_VAE_USE_ONEDNN
// oneDNN conv3d f32 path (ncdhw, phase-14 verified semantics): materialises the
// causal front pad + reflect spatial pad, then dnnl::convolution_forward with
// pad 0 on the padded input.  Returns false on any error (caller falls back to
// scalar SYCL).
bool launch_onednn_conv3d(queue& q, const float* in, int32_t in_t, int32_t in_h,
                          int32_t in_w, float* out, int32_t& out_t, int32_t& out_h,
                          int32_t& out_w, const Conv3dSpec& spec);
#endif  // XPU_VAE_USE_ONEDNN

// ---------------------------------------------------------------------------
// Temporal-isolated GroupNorm(32) + SiLU on [C, T, H, W] (NCHW).
// Statistics per (t, group). Two kernels: stats then normalize.
// ---------------------------------------------------------------------------

void launch_groupnorm_stats(queue& q, const float* in, float* mean_out, float* rstd_out,
                            int32_t channels, int32_t t, int32_t h, int32_t w,
                            int32_t num_groups, float eps, size_t local_size = 256);

void launch_groupnorm_silu(queue& q, const float* in, const float* gamma, const float* beta,
                           const float* mean, const float* rstd, float* out,
                           int32_t channels, int32_t t, int32_t h, int32_t w,
                           int32_t num_groups, size_t local_size = 256);

// ---------------------------------------------------------------------------
// Elementwise out += residual (both [C, T, H, W] NCHW).
// ---------------------------------------------------------------------------

void launch_add_residual(queue& q, float* io, const float* residual, int64_t numel,
                         size_t local_size = 256);

// ---------------------------------------------------------------------------
// Latent finalize: (mean - latents_mean) / latents_std, per channel, NCHW.
// ---------------------------------------------------------------------------

void launch_finalize_latent(queue& q, const float* moments_mean, float* out, int32_t channels,
                            int32_t t, int32_t h, int32_t w, const float* latents_mean,
                            const float* latents_std, size_t local_size = 256);

}  // namespace sycl_kernels
}  // namespace xpu_vae
