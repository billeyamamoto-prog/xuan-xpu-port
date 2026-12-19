#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "models/h3/h3_cond_io.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace r9700::models::h3 {

struct H3TemporalConfig {
    int32_t min_frames = 5;
    int32_t frame_stride = 17;
    int32_t latent_tokens_per_stride = 5;
    int32_t base_latent_tokens = 2;
    double video_fps = 24.0;
    double audio_latent_fps = 40.0;
};

struct H3TemporalShape {
    int32_t frame_count = 0;
    int32_t video_latent_t = 0;
    int32_t audio_latent_t = 0;

    bool operator==(const H3TemporalShape&) const = default;
};

struct H3LayoutConfig {
    int32_t spatial_patch = 2;
    double coord_scale = 32.0;
    double frame_rescale = 5.0 / 3.0;
    std::vector<int32_t> frame_per_token{1, 4, 4, 4, 4};
    int32_t audio_tracks_per_step = 2;
};

struct H3PackedLayout {
    int32_t seq_len = 0;
    std::vector<double> position_ids; // Row-major F64 [seq_len, 3]
    std::vector<H3SegmentDesc> segments;
};

// Align pixel frame count to VAE temporal stride: n >= min_frames, n % stride == min_frames % stride.
int32_t align_frame_count(int32_t length, const H3TemporalConfig& cfg = {});

// Convert aligned pixel frame count into compressed video latent temporal length.
int32_t video_latent_t(int32_t frame_count, const H3TemporalConfig& cfg = {});

// Compute (aligned_frames, video_latent_t, audio_latent_t) dynamically from target frame length.
H3TemporalShape temporal_shape(int32_t length, const H3TemporalConfig& cfg = {});

// Compute aspect-preserving reference canvas (tw, th) rounded to canvas_multiple without upscaling.
std::pair<int32_t, int32_t> compute_match_ref_size(
    int32_t img_w,
    int32_t img_h,
    int32_t target_w,
    int32_t target_h,
    int32_t canvas_multiple = 32);

// Build packed multimodal sequence RoPE position_ids (F64 [S, 3]) and segment descriptors.
// cond_video_shapes: list of [Tc, Hc, Wc]; video_shape: [T, H, W].
bool build_h3_packed_layout(
    int32_t text_len,
    std::span<const std::array<int32_t, 3>> cond_video_shapes,
    int32_t audio_t,
    const std::array<int32_t, 3>& video_shape,
    H3PackedLayout& out_layout,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

bool build_h3_packed_layout(
    int32_t text_len,
    std::span<const std::array<int32_t, 3>> cond_video_shapes,
    int32_t audio_t,
    const std::array<int32_t, 3>& video_shape,
    std::vector<double>& out_position_ids,
    std::vector<H3SegmentDesc>& out_segments,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

// Validate @image_1..@image_N (and <Picture 1>..<Picture N>) tags against num_refs.
// When from_file is true, `prompt_or_path` is read as a UTF-8 file path.
bool parse_h3_prompt_refs(
    const std::string& prompt_or_path,
    int32_t num_refs,
    std::vector<int32_t>* out_ref_indices = nullptr,
    std::string* err = nullptr,
    bool from_file = false,
    std::string* out_loaded_prompt = nullptr);

bool parse_h3_prompt_refs_from_file(
    const std::string& prompt_path,
    int32_t num_refs,
    std::string& out_prompt,
    std::vector<int32_t>* out_ref_indices = nullptr,
    std::string* err = nullptr);

} // namespace r9700::models::h3
