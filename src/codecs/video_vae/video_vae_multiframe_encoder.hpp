#pragma once

#include "r9700/safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace r9700::video_vae {

struct VideoVaeMultiFrameSchema {
    int32_t in_channels = 0;
    int32_t base_channels = 0;
    int32_t out_channels = 0;
    int32_t z_channels = 0;
    int32_t num_levels = 0;
    int32_t total_res_blocks = 0;
    int32_t num_downsamples = 0;
    int32_t spatial_downsample_factor = 1;
    int32_t temporal_downsample_factor = 1;
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;
    bool has_quant_conv = false;
    std::vector<int32_t> space_down;
    std::vector<int32_t> time_down;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

// Decode video frames via /usr/bin/ffmpeg using fork/execvp + pipe (never invokes a shell)
// at target_fps (e.g. 2.0 for Qwen3-VL vision tower or 24.0 for Video VAE), capped to max_frames (>0),
// outputting contiguous RGB float32 [out_t, out_h, out_w, 3] normalized to [0.0f, 1.0f].
bool load_video_frames_rgb_f32_ffmpeg(
    const std::string& path,
    double target_fps,
    int32_t max_frames,
    std::vector<float>& out_frames_thwc,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err = nullptr);

// Pack [T, H, W, 3] RGB float32 in [0.0f, 1.0f] into [1, 3, T, H, W] float32 in [-1.0f, 1.0f].
bool pack_thwc_01_to_ncthw_neg1_1(
    const float* frames_thwc_01,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<float>& out_ncthw_neg1_1,
    std::string* err = nullptr);

class VideoVaeMultiFrameEncoderCpu {
public:
    VideoVaeMultiFrameEncoderCpu();
    ~VideoVaeMultiFrameEncoderCpu();
    VideoVaeMultiFrameEncoderCpu(const VideoVaeMultiFrameEncoderCpu&) = delete;
    VideoVaeMultiFrameEncoderCpu& operator=(const VideoVaeMultiFrameEncoderCpu&) = delete;
    VideoVaeMultiFrameEncoderCpu(VideoVaeMultiFrameEncoderCpu&&) noexcept;
    VideoVaeMultiFrameEncoderCpu& operator=(VideoVaeMultiFrameEncoderCpu&&) noexcept;

    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept;
    const VideoVaeMultiFrameSchema& schema() const noexcept;

    // Full ComfyUI MiniMaxH3VideoVAE.encode() causal 3D forward (including temporal chunking/padding
    // for T > 1, or single-frame causal_zero path for T == 1, plus spatial tiling + latents_mean/std).
    // Input: [1, 3, num_frames, height, width] in [-1.0f, 1.0f].
    // Output: [1, z_channels(24), out_t, out_h, out_w].
    bool encode_video_f32(
        const float* rgb_ncthw_neg1_1,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        std::vector<float>& out_latent_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

    // Direct raw EncoderFCN3D + quant_conv forward without MiniMaxH3VideoVAE temporal clip_length=17
    // padding/token_drop wrapper, useful when caller passes already-normalized [1, 3, T, H, W] (ImageNet
    // normalized) or wants raw moments [1, 2*z_channels(48), Tc, Hc, Wc] or normalized latents.
    // If input_is_neg1_1 is true, applies ImageNet pixel normalization ((x + 1)*0.5 - mean)/std first.
    // If apply_latent_norm is true, takes first half (mean) and applies (mean - latents_mean)/latents_std;
    // otherwise outputs full moments [1, 48, Tc, Hc, Wc].
    bool encode_fcn3d_direct_f32(
        const float* input_ncthw,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        bool input_is_neg1_1,
        bool use_spatial_tiling,
        bool apply_latent_norm,
        std::vector<float>& out_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace r9700::video_vae
