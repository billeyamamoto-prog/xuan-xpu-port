// upscaler_3d_xpu.hpp — Stage C 3D latent upscale (Intel XPU, SYCL).
//
// Mirrors xuan src/codecs/upscaler_3d/* (Apache-2.0):
//   LatentUpscaler3D: denorm latent -> patch embed -> per-block
//   (GroupNorm(32)+SiLU + 3D conv + emb_proj + residual) + temporal conv ->
//   post norm -> conv_out -> pixel_shuffle_2x -> renorm -> output.
//   Slab-based (slab_frames=16, halo) temporal processing with L3-tiled im2col
//   + BF16 GEMM (col <= 36 MiB, acc <= 16 MiB, inside 64 MiB L3). Stage C VRAM
//   < 8 GiB for 124f 1088p latent [1, 24, 31, 68, 120].
//
// Original code, Apache-2.0, derivative of xuan's 3D Latent Upscaler design.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Build +
// validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no overcommit; existing VAE /
// DiT paths untouched (fallback only).
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_lora_upscale {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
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

struct UpscalerVramBudget {
    size_t weights_bytes = 0;
    size_t persistent_act_bytes = 0;
    size_t slab_scratch_bytes = 0;
    size_t l3_im2col_col_bytes = 0;
    size_t l3_im2col_acc_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t total_stage_bytes = 0;
    size_t vmm_aligned_bytes = 0;
};

// Temporal slab (mirror xuan build_temporal_slabs, SLAB=16, halo).
struct TemporalSlab {
    int32_t t0 = 0;   // output start frame in clip [0, T)
    int32_t t1 = 0;   // output end frame in clip (exclusive)
    int32_t a = 0;    // input slab start frame with halo: max(t0 - halo, 0)
    int32_t b = 0;    // input slab end frame with halo: min(t1 + halo, T)
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

class LatentUpscaler3DXpu {
public:
    LatentUpscaler3DXpu() = default;
    ~LatentUpscaler3DXpu() = default;
    LatentUpscaler3DXpu(const LatentUpscaler3DXpu&) = delete;
    LatentUpscaler3DXpu& operator=(const LatentUpscaler3DXpu&) = delete;

    // Open and probe safetensors (host mmap, 0 GPU): dynamically probe all
    // tensors & dimensions from minimax_h3_latent_upscaler_3d_bf16.safetensors.
    bool load_and_probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    const Upscaler3DConfig& config() const noexcept { return cfg_; }

    // Stage C VRAM budget for VmmPool (< 8 GiB for 124f 1088p latent).
    UpscalerVramBudget estimate_vram_budget(int32_t batch, int32_t latent_t,
                                            int32_t in_h, int32_t in_w,
                                            int32_t out_h, int32_t out_w) const;

    // Stage weights + workspace into caller's VmmPool (single device copy).
    // pool is the caller's VmmPool handle (opaque void* here; real type bound
    // at integration time against item 33 pipeline).
    bool stage_to_vmm(void* pool, int32_t max_batch, int32_t max_t,
                      int32_t max_in_h, int32_t max_in_w,
                      int32_t max_out_h, int32_t max_out_w,
                      queue& stream, std::string* err = nullptr);

    // Execute full 3D Latent Upscaler BF16 forward (slab loop, halo overlap):
    //   d_in_ncthw  [B, 24, t, in_h,  in_w]  f32 device
    //   d_out_ncthw [B, 24, t, out_h, out_w] f32 device
    bool upscale_gpu(const float* d_in_ncthw, float* d_out_ncthw,
                     int32_t batch, int32_t t,
                     int32_t in_h, int32_t in_w,
                     int32_t out_h, int32_t out_w,
                     queue& stream, std::string* err = nullptr);

    bool is_staged() const noexcept { return staged_; }
    void release();

private:
    bool loaded_ = false, staged_ = false;
    Upscaler3DConfig cfg_;
    // Weight/workspace sub-alloc pointers inside caller's VmmPool (filled by
    // stage_to_vmm on B70; declared here for interface completeness).
    void* staged_weights_ = nullptr;
    size_t staged_weights_bytes_ = 0;
    void* staged_scratch_ = nullptr;
    size_t staged_scratch_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Pipeline integration helpers (pure host, no GPU)
// ---------------------------------------------------------------------------

// Build temporal slab plan (mirror xuan build_temporal_slabs, SLAB=16, halo).
// Returns vector of (t0, t1, a, b).
std::vector<std::array<int32_t, 4>> plan_temporal_slabs(
    int32_t total_t, int32_t halo, int32_t slab_frames = 16);

// Is Stage C needed? (two_pass && in/out resolution differ)
inline bool upscale_needed(bool two_pass, int32_t in_h, int32_t in_w,
                           int32_t out_h, int32_t out_w) {
    return two_pass && (in_h != out_h || in_w != out_w);
}

}  // namespace xpu_lora_upscale
