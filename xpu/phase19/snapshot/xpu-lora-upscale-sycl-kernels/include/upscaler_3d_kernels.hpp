// upscaler_3d_kernels.hpp — Stage C 3D latent upscale SYCL device kernels.
//
// Mirrors xuan src/codecs/upscaler_3d/* (LatentUpscaler3D):
//   denorm latent -> patch embed -> per-block
//   (GroupNorm(32)+SiLU + 3D conv L3-tiled GEMM + emb_proj + residual) +
//   temporal conv (depthwise+pointwise) -> post norm -> conv_out ->
//   pixel_shuffle_2x -> renorm -> output.
//   Slab-based (slab_frames=16, halo) temporal processing with slab-edge dedup.
//
// Original code, Apache-2.0, derivative of xuan's 3D Latent Upscaler design.
// Extends item 37 (xpu-lora-upscale host driver) with SYCL device kernels.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Device kernels
// written for icpx -fsycl on B70; host wrapper compiles standalone with C++20.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (fallback only).
#pragma once

#include "sycl_compat.hpp"
#include "bf16_rne.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_upscaler_3d_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration (mirrors item 37 Upscaler3DConfig)
// ---------------------------------------------------------------------------

struct Upscaler3DConfig {
    int32_t in_channels = 24, out_channels = 24;
    int32_t model_channels = 0, emb_channels = 0;
    int32_t num_groups = 32;
    int32_t in_res_blocks = 0, in_temporal_blocks = 0;
    int32_t out_res_blocks = 0, out_temporal_blocks = 0;
    int32_t temporal_kernel = 0;
    int32_t slab_frames = 16;
    float norm_eps = 1e-5f;
};

// Temporal slab (mirror item 37 plan_temporal_slabs, SLAB=16, halo).
struct TemporalSlab {
    int32_t t0 = 0;   // output start frame in clip [0, T)
    int32_t t1 = 0;   // output end frame in clip (exclusive)
    int32_t a = 0;    // input slab start frame with halo
    int32_t b = 0;    // input slab end frame with halo
};

// ---------------------------------------------------------------------------
// Host wrapper — Upscaler3DKernels
//
// Delegates to SYCL device kernels on B70. On this host, the wrapper compiles
// standalone (device pointers treated as host-accessible for validation) but
// the device bodies are stubs returning "needs B70/SYCL".
// ---------------------------------------------------------------------------

class Upscaler3DKernels {
public:
    Upscaler3DKernels() = default;
    ~Upscaler3DKernels() = default;
    Upscaler3DKernels(const Upscaler3DKernels&) = delete;
    Upscaler3DKernels& operator=(const Upscaler3DKernels&) = delete;

    // Execute one slab of the 3D Latent Upscaler:
    //   denorm -> patch embed -> per-block (GN+SiLU + 3D conv + emb_proj +
    //   residual) + temporal conv -> post norm -> conv_out ->
    //   pixel_shuffle_2x -> renorm -> write output slab [t0, t1) (dedup halo).
    //   input  [B, in_channels, T, H, W]   FP32 device
    //   output [B, out_channels, T, H_out, W_out] FP32 device (H_out=H*2, W_out=W*2)
    //   scratch_fp32: caller-provided scratch (size >= scratch_elems), FP32 device
    bool upscale_slab(queue& q,
                      const float* input,
                      float* output,
                      int32_t B, int32_t T, int32_t H, int32_t W,
                      int32_t t0, int32_t t1, int32_t a, int32_t b,
                      int32_t halo,
                      const Upscaler3DConfig& cfg,
                      float* scratch_fp32, size_t scratch_elems,
                      std::string* err = nullptr);

    // Full Stage C: loop over slabs of [0, T).
    bool upscale_gpu(queue& q,
                     const float* input, float* output,
                     int32_t B, int32_t T, int32_t H, int32_t W,
                     int32_t H_out, int32_t W_out,
                     const Upscaler3DConfig& cfg,
                     float* scratch_fp32, size_t scratch_elems,
                     std::string* err = nullptr);

private:
    // Per-slab stage kernel launchers (SYCL stubs on this host; real on B70).
    bool launch_denorm(queue& q, float* x, int32_t n,
                       const float* mean, const float* std,
                       int32_t C, std::string* err);
    bool launch_patch_embed(queue& q,
                            const float* video,  // [1, C, T, H, W] FP32
                            float* tokens,       // [n_tok, patch_dim] FP32 out
                            int32_t T, int32_t H, int32_t W, int32_t C,
                            int32_t patch_dim,
                            const float* weight, const float* bias,  // [hidden, patch_dim]
                            int32_t hidden, std::string* err);
    bool launch_groupnorm_silu(queue& q, float* x,
                               int32_t n_tok, int32_t hidden,
                               const float* weight, float eps, std::string* err);
    bool launch_conv3d_l3_gemm(queue& q,
                               const float* tokens, int32_t n_tok, int32_t in_ch,
                               float* out_tokens, int32_t out_ch,
                               const float* weight, const float* bias,  // [out_ch, in_ch]
                               std::string* err);
    bool launch_emb_proj_residual(queue& q, float* x, int32_t n_tok, int32_t hidden,
                                  const float* t_emb_proj, std::string* err);
    bool launch_temporal_conv(queue& q, float* x,
                              int32_t B, int32_t T, int32_t H, int32_t W, int32_t C,
                              const float* dw_weight, const float* pw_weight,
                              const float* dw_bias, const float* pw_bias,
                              std::string* err);
    bool launch_post_norm_conv_out(queue& q, float* x, int32_t n_tok, int32_t hidden,
                                   const float* weight, const float* bias,
                                   int32_t out_ch, std::string* err);
    bool launch_pixel_shuffle_2x(queue& q,
                                 const float* input, float* output,
                                 int32_t B, int32_t C, int32_t T,
                                 int32_t H_half, int32_t W_half,
                                 std::string* err);
    bool launch_renorm(queue& q, float* x, int32_t n,
                       const float* mean, const float* std,
                       int32_t C, std::string* err);
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

// Build temporal slab plan (mirror item 37 plan_temporal_slabs, SLAB=16, halo).
// Returns vector of (t0, t1, a, b).
inline std::vector<std::array<int32_t, 4>> plan_temporal_slabs(
    int32_t total_t, int32_t halo, int32_t slab_frames = 16) {
    std::vector<std::array<int32_t, 4>> slabs;
    if (total_t <= 0 || slab_frames <= 0) return slabs;
    int32_t t0 = 0;
    while (t0 < total_t) {
        int32_t t1 = std::min(t0 + slab_frames, total_t);
        int32_t a = std::max(t0 - halo, 0);
        int32_t b = std::min(t1 + halo, total_t);
        slabs.push_back({t0, t1, a, b});
        t0 = t1;
    }
    return slabs;
}

}  // namespace xpu_upscaler_3d_kernels
