#pragma once

#include "r9700/safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace r9700::video_vae {

struct SpatialPad2D {
    int32_t left = 0;
    int32_t right = 0;
    int32_t top = 0;
    int32_t bottom = 0;
};

struct VideoVaeEncoderSchema {
    int32_t in_channels = 0;
    int32_t base_channels = 0;
    int32_t out_channels = 0;
    int32_t z_channels = 0;
    int32_t num_levels = 0;
    int32_t total_res_blocks = 0;
    int32_t num_downsamples = 0;
    int32_t spatial_downsample_factor = 1;
    bool has_quant_conv = false;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

// Per-frame TemporalIsolatedGroupNorm(num_groups, eps) + optional SiLU on [C, H, W] (T=1 slice).
bool group_norm_silu_f32(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int32_t channels,
    int32_t height,
    int32_t width,
    int32_t num_groups = 32,
    float eps = 1e-6f,
    bool apply_silu = true,
    int32_t num_threads = 1);

// Single-frame (T=1) 3D causal conv with spatial reflect pad and causal_zero last-tap [kT - 1].
bool causal_conv3d_single_frame_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int32_t in_channels,
    int32_t out_channels,
    int32_t height,
    int32_t width,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_h,
    int32_t stride_w,
    SpatialPad2D pad,
    int32_t num_threads = 1);

class VideoVaeEncoderCpu {
public:
    VideoVaeEncoderCpu() = default;
    ~VideoVaeEncoderCpu() = default;
    VideoVaeEncoderCpu(const VideoVaeEncoderCpu&) = delete;
    VideoVaeEncoderCpu& operator=(const VideoVaeEncoderCpu&) = delete;

    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    const VideoVaeEncoderSchema& schema() const noexcept { return schema_; }

    bool encode_single_frame_f32(
        const float* rgb_nchw_neg1_1,
        int32_t height,
        int32_t width,
        std::vector<float>& out_latent_ncthw,
        int32_t& out_c,
        int32_t& out_h,
        int32_t& out_w,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

private:
    struct NormLayer {
        std::vector<float> weight, bias;
        int32_t channels = 0;
    };
    struct ConvLayer {
        std::vector<float> weight_last_tap, bias;
        int32_t in_ch = 0, out_ch = 0, k_t = 1, k_h = 1, k_w = 1, stride_h = 1, stride_w = 1;
        SpatialPad2D pad{};
    };
    struct ResBlock {
        bool is_shortcut_only = false, has_nin_shortcut = false;
        NormLayer norm1, norm2;
        ConvLayer conv1, conv2, nin_shortcut;
    };
    struct DownLevel {
        std::vector<ResBlock> blocks;
        bool has_downsample = false;
        ConvLayer downsample;
    };

    bool encode_tile_moments(const float* norm_rgb, int32_t h, int32_t w, int32_t threads, std::vector<float>& out) const;

    bool loaded_ = false;
    VideoVaeEncoderSchema schema_{};
    ConvLayer conv_in_{}, conv_out_{}, quant_conv_{};
    std::vector<DownLevel> levels_{};
    NormLayer norm_out_{};
};

} // namespace r9700::video_vae
