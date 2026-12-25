// reinject_kernels.hpp — xuan-XPU AddGuide / denoise mask / reinject SYCL
// device kernels.
//
// Mirrors xuan src/models/h3/h3_full_modes.* (H3KeyframeReinjectState,
// resolve_h3_keyframes_and_guides, reinject_h3_keyframe_latents_step,
// compute_h3_mask_row_values) and h3_controlnet_prep.* and ComfyUI
// samplers.py:650 + MiniMaxH3.scale_latent_inpaint semantics.
//
// Provides:
//   * AddGuide keyframe/audio guide latent selection/placement/update
//     (resolved frame_idx, negative ordinals, multi-frame, timeline offset,
//     cond segment)
//   * Denoise mask / reinject per-step: mask==0 locks clean latent (anchor),
//     mask==1 keeps model output; per-element replace with grid mask / row mask
//   * Reinject state build and per-step O(S) replace pipelined with DiT stream
//
// All compute: FP32, bit-exact vs ComfyUI samplers.py + scale_latent_inpaint.
// Original code, Apache-2.0, derivative of xuan's AddGuide/reinject design.
// Extends item 25 (xpu-addguide-multiref host layout) and item 33 (pipeline
// skeleton) with SYCL device kernels.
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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_addguide_reinject_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct ReinjectConfig {
    float visual_cond_timestep = 0.999f;   // VISUAL_COND_TIMESTEP
    float audio_cond_timestep = 1.0f;      // AUDIO_COND_TIMESTEP
    float frame_rescale = 5.0f / 3.0f;     // FRAME_RESCALE
    int32_t min_frames = 5;
    int32_t frame_stride = 17;
    int32_t spatial_patch = 2;
    float mask_threshold = 1.0f - 1e-3f;   // ComfyUI mask_row_values threshold
};

// ---------------------------------------------------------------------------
// Resolved keyframe (mirrors xuan H3ResolvedKeyframe)
// ---------------------------------------------------------------------------

struct ResolvedKeyframe {
    int32_t raw_frame_idx = 0;       // negative = count-from-end
    int32_t resolved_frame_index = 0;
    double timeline_offset_t = 0.0;  // FRAME_RESCALE * resolved_frame_index
    int32_t guide_pixel_frames = 0;  // <5 -> 1 still; >=5 -> 17k+5 family
    int32_t video_latent_t = 0, video_latent_h = 0, video_latent_w = 0;
    bool has_video = false;
    bool has_audio = false;
    int32_t max_audio_latent_t = 0;
    int32_t cropped_audio_latent_t = 0;
    // Device pointers (or host-accessible in this host stub).
    const float* video_latent = nullptr;   // [1, 24, vt, h, w]
    size_t video_numel = 0;
    const float* audio_latent = nullptr;   // [1, 32, 2, cropped_audio_latent_t]
    size_t audio_numel = 0;
};

// ---------------------------------------------------------------------------
// Reinject state (mirrors xuan H3KeyframeReinjectState)
// ---------------------------------------------------------------------------

struct ReinjectState {
    // video
    int32_t video_t = 0, video_h = 0, video_w = 0;
    float* video_clean_latent = nullptr;       // [1, 24, T, H, W] device
    float* video_denoise_mask = nullptr;       // [1, 1, T, H, W] device
    float* video_token_grid_mask = nullptr;    // [1, 1, T, H_pad/2, W_pad/2]
    float* video_patch_row_mask = nullptr;     // [T * ceil(H/2) * ceil(W/2)]
    bool has_masked_video = false;
    // audio
    int32_t audio_t = 0;
    float* audio_clean_latent = nullptr;       // [1, 32, 2, Ta] device
    float* audio_denoise_mask = nullptr;       // [1, 1, 2, Ta] device
    float* audio_token_grid_mask = nullptr;    // [1, 1, 2, Ta]
    float* audio_row_mask = nullptr;           // [2 * Ta]
    bool has_masked_audio = false;
};

// ---------------------------------------------------------------------------
// Ref video frame sampling (17k+5 family)
// ---------------------------------------------------------------------------

struct RefVideoSample {
    int32_t sampled_frames = 0;      // cf after 17k+5 clamp
    int32_t latent_t = 0;            // 2 + 5*k (or 1 for still)
};

// Sample raw_frame_count down to target_frame_count using the 17k+5 family.
RefVideoSample sample_ref_video(int32_t raw_frame_count, int32_t target_frame_count);

// Audio latent crop for a keyframe.
int32_t keyframe_audio_crop_t(int32_t target_audio_t, double timeline_offset_t,
                              int32_t raw_audio_latent_t);
int32_t keyframe_audio_start_t(double timeline_offset_t, int32_t target_audio_t);

// ---------------------------------------------------------------------------
// Host wrapper — ReinjectKernels
//
// Delegates to SYCL device kernels on B70. On this host, the wrapper compiles
// standalone (device pointers treated as host-accessible for validation) but
// the device bodies are stubs returning "needs B70/SYCL".
// ---------------------------------------------------------------------------

class ReinjectKernels {
public:
    ReinjectKernels() = default;
    ~ReinjectKernels() = default;
    ReinjectKernels(const ReinjectKernels&) = delete;
    ReinjectKernels& operator=(const ReinjectKernels&) = delete;

    explicit ReinjectKernels(const ReinjectConfig& cfg) : cfg_(cfg) {}
    const ReinjectConfig& config() const noexcept { return cfg_; }

    // Build reinject state from resolved keyframes (host-side mask/row
    // computation, device pointers for latent buffers).
    bool build_reinject_state(queue& q,
                              int32_t video_t, int32_t video_h, int32_t video_w,
                              int32_t audio_t,
                              const std::vector<ResolvedKeyframe>& keyframes,
                              ReinjectState& state,
                              std::string* err = nullptr);

    // Per-step reinject: mask==0 anchor to clean, mask==1 keep model output.
    // Pipelined with DiT compute stream; O(S) per-step.
    bool reinject_step(queue& q,
                       const ReinjectState& state,
                       float sigma_v, float sigma_a,
                       const float* video_noise, float* io_video_x,
                       const float* audio_noise, float* io_audio_x,
                       bool audio_in_sampler_carry_space, float audio_scale,
                       std::string* err = nullptr);

    // Compute mask row values (grid mask -> row mask) for sparse reinject.
    bool compute_mask_row_values(queue& q,
                                 const float* mask_thw,   // [T, H, W] f32
                                 int32_t latent_t, int32_t mask_h, int32_t mask_w,
                                 int32_t lat_h_pad, int32_t lat_w_pad,
                                 float* out_row_mask,   // [T * ceil(H/2) * ceil(W/2)]
                                 bool& has_mask,
                                 std::string* err = nullptr);

    // Select/place AddGuide keyframe/audio guide latent into cond segment.
    bool select_place_guide(queue& q,
                            const ResolvedKeyframe& kf,
                            float* cond_latent,     // [1, 24, T_cond, H, W] device
                            int32_t cond_t, int32_t cond_h, int32_t cond_w,
                            int32_t place_t, int32_t place_h, int32_t place_w,
                            std::string* err = nullptr);

    void release();

private:
    ReinjectConfig cfg_;
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

}  // namespace xpu_addguide_reinject_kernels
