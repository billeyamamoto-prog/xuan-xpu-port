// xpu_addguide.hpp — AddGuide / denoise mask / multi-reference input, Intel XPU.
//
// C++ host interface mirroring xuan's H3GuideSpec / H3KeyframeReinjectState /
// H3MultimodalPackedLayout (Apache-2.0, src/models/h3/h3_full_modes.hpp),
// exposing them to a Python sampler/pipeline. SYCL reinject kernel is
// device-pointer-only and <= 98,304 work-items per launch.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here,
// so the SYCL parts are NOT compiled; host C++ is standard C++20. Build on
// B70 with oneAPI DPC++ 2026.2 (BUILD.md). Independent module; does not
// touch existing T2VA/FL2VA/Ref2VA code paths.
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_addguide {

using namespace sycl;

enum class H3ResizeCropMode : uint8_t { Disabled = 0, Center = 1 };
enum class H3RefImageSizeMode : uint8_t { Match = 0, Max = 1 };

// Mirrors xuan H3GuideSpec (ComfyUI MiniMaxH3AddGuide semantics).
struct AddGuideSpec {
    int32_t frame_idx = 0;            // negative counts from end
    bool has_image = false;
    int32_t raw_image_frames = 1;     // <5 -> 1 still; >=5 -> crop to 17k+5
    H3ResizeCropMode crop_mode = H3ResizeCropMode::Center;
    const float* video_latent = nullptr;   // [1,24,guide_vt,lat_h,lat_w] f32 or nullptr
    size_t video_latent_numel = 0;
    bool has_audio = false;
    int32_t raw_audio_latent_t = 0;
    const float* audio_latent = nullptr;   // [1,32,2,raw_audio_latent_t] f32 or nullptr
    size_t audio_latent_numel = 0;
};

// Resolved result of resolve_h3_keyframes_and_guides (host side).
struct ResolvedKeyframe {
    int32_t raw_frame_idx = 0;
    int32_t resolved_frame_index = 0;
    double timeline_offset_t = 0.0;
    H3ResizeCropMode crop_mode = H3ResizeCropMode::Center;
    bool has_video = false;
    int32_t guide_pixel_frames = 0;
    int32_t video_latent_t = 0, video_latent_h = 0, video_latent_w = 0;
    std::vector<float> video_latent;   // [1,24,t,h,w] f32
    bool has_audio = false;
    int32_t max_audio_latent_t = 0;
    int32_t cropped_audio_latent_t = 0;
    std::vector<float> audio_latent;   // [1,32,2,t] f32
};

// Mirrors xuan H3RefImageSpec / H3RefVideoSpec / H3RefAudioSpec.
struct RefImageSpec { int32_t width = 0, height = 0; const float* latent_data = nullptr; size_t latent_numel = 0; };
struct RefVideoSpec { int32_t width = 0, height = 0, frame_count = 0, has_soundtrack = 0, soundtrack_audio_latent_t = 0; const float* video_latent_data = nullptr; size_t video_latent_numel = 0; const float* audio_latent_data = nullptr; size_t audio_latent_numel = 0; };
struct RefAudioSpec { int32_t audio_latent_t = 0; const float* audio_latent_data = nullptr; size_t audio_latent_numel = 0; };

enum class H3RefBlockKind : uint8_t { Image = 0, Audio = 1, Video = 2, VideoAudio = 3 };
struct ResolvedRefBlock {
    H3RefBlockKind kind = H3RefBlockKind::Image;
    int32_t latent_t = 0, latent_h = 0, latent_w = 0, ref_audio_t = 0;
    const float* video_latent = nullptr; size_t video_numel = 0;
    const float* audio_latent = nullptr; size_t audio_numel = 0;
};

// Packed layout segment update masks (mirrors H3MultimodalPackedLayout).
// 0 = cond / ref (conditioning), 1 = target (denoised).
struct PackedLayout {
    int32_t text_len = 0;
    int32_t latent_t = 0, latent_h = 0, latent_w = 0, audio_t = 0;
    std::vector<uint8_t> img_update;    // per image/ref slot
    std::vector<uint8_t> audio_update;  // per audio/ref slot
    std::vector<int32_t> img_pos;       // position in packed sequence
    std::vector<int32_t> audio_pos;
    double target_origin_t = 0.0;
};

// Keyframe reinject state (mirrors H3KeyframeReinjectState).
struct ReinjectState {
    std::vector<float> video_clean_latent;       // [1,24,T,H,W]
    std::vector<float> video_denoise_mask;       // [1,1,T,H,W]: 0=anchored, 1=generated
    std::vector<float> video_token_grid_mask;    // [1,1,T,H/2,W/2]
    std::vector<float> video_patch_row_mask;     // [T*ceil(H/2)*ceil(W/2)]
    std::vector<float> audio_clean_latent;       // [1,32,2,Ta]
    std::vector<float> audio_denoise_mask;       // [1,1,2,Ta]
    std::vector<float> audio_token_grid_mask;    // [1,1,2,Ta]
    std::vector<float> audio_row_mask;           // [2*Ta]
    bool has_masked_video = false;
    bool has_masked_audio = false;
};

// ---------------------------------------------------------------------------
// Host C++ API (standard C++20, no GPU; mirrors xuan h3_full_modes.hpp)
// ---------------------------------------------------------------------------

// Resolve AddGuide specs into resolved keyframes (frame_idx, crop, latent).
bool resolve_add_guides(
    int32_t target_video_latent_t, int32_t target_latent_h, int32_t target_latent_w,
    int32_t target_audio_latent_t,
    const AddGuideSpec* guides, int32_t num_guides,
    std::vector<ResolvedKeyframe>& out_keyframes, std::string* err = nullptr);

// Resolve multi references (images/videos/audios) with ref_image_size mode.
bool resolve_multi_refs(
    int32_t target_width, int32_t target_height, int32_t target_frame_count,
    H3RefImageSizeMode ref_image_size,
    const RefImageSpec* ref_images, int32_t num_ref_images,
    const RefVideoSpec* ref_videos, int32_t num_ref_videos,
    const RefAudioSpec* ref_audios, int32_t num_ref_audios,
    std::vector<ResolvedRefBlock>& out_ref_blocks, std::string* err = nullptr);

// Build packed layout from resolved keyframes + refs (ComfyUI parity).
bool build_packed_layout(
    int32_t text_len,
    const std::vector<ResolvedKeyframe>& keyframes,
    const std::vector<ResolvedRefBlock>& refs,
    int32_t audio_t,
    int32_t latent_h, int32_t latent_w,
    PackedLayout& out_layout, std::string* err = nullptr);

// Build keyframe + denoise mask reinject state (ComfyUI samplers.py:650 parity).
bool build_reinject_state(
    int32_t video_latent_t, int32_t latent_h, int32_t latent_w,
    int32_t audio_latent_t,
    const std::vector<ResolvedKeyframe>& keyframes,
    ReinjectState& out_state, std::string* err = nullptr);

// ---------------------------------------------------------------------------
// SYCL API (device pointers only; single launch <= 98,304 work-items)
// ---------------------------------------------------------------------------

// Per-step latent reinject: io_x[mask==0] = clean (anchored), [mask==1] = keep.
// video: [1,24,T,H,W] f32; mask broadcast [1,1,T,H,W] or per-pixel.
sycl::event launch_reinject_video_step_xpu(
    queue& q,
    float* io_video_x, const float* video_clean_latent,
    const float* video_denoise_mask,
    int32_t T, int32_t H, int32_t W,
    float sigma_v, float shift_v,
    const float* video_noise = nullptr);

// audio: [1,32,2,Ta]; lock_audio => skip (caller should not call).
sycl::event launch_reinject_audio_step_xpu(
    queue& q,
    float* io_audio_x, const float* audio_clean_latent,
    const float* audio_denoise_mask,
    int32_t Ta, float sigma_a, float shift_a,
    const float* audio_noise = nullptr);

// Compute mask row values [T*(H_pad/2)*(W_pad/2)] from [T,H,W] mask (ComfyUI model.py).
sycl::event launch_compute_mask_row_values_xpu(
    queue& q,
    const float* mask_thw, float* out_values,
    int32_t T, int32_t H, int32_t W,
    int32_t lat_h_pad, int32_t lat_w_pad,
    bool& out_all_rows_ge_one,   // true => ComfyUI returns None (no mask)
    std::string* err = nullptr);

// Worst-case device bytes for reinject (mask + clean latent staging).
size_t reinject_workspace_bytes(int32_t T, int32_t H, int32_t W, int32_t C,
                                int32_t Ta, int32_t Ca);

}  // namespace xpu_addguide
