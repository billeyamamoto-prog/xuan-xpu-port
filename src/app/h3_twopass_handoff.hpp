#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "models/h3/h3_cond_builder.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace r9700::app {

struct Stage2HandoffConfig {
    int64_t seed_override = -1; // < 0 inherits Stage 1 seed + seed_offset
    int64_t seed_offset = 0;
    int32_t steps = 4;
    float denoise = 0.50f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 1;
    float spark_topk = 0.20f;
    bool lock_audio = true;
    std::string stage = "1088p";
    bool enforce_2x_spatial = true;
    std::optional<r9700::models::h3::H3LayoutConfig> layout_cfg = std::nullopt;
};

struct Stage2HandoffRequest {
    std::string stage1_cond_path;
    std::string stage1_latent_path;
    std::string out_stage2_cond_path;

    // Stage C 2x upscaled video latent [1, 24, T2, H2, W2]: provide either host pointer or safetensors path.
    const float* video_upscaled = nullptr;
    std::array<int64_t, 5> video_upscaled_shape{1, 24, 0, 0, 0};
    std::string stage_c_upscaled_path;
    std::string stage_c_tensor_key;

    // Optional unpadded Stage 2 latent dims (0 defaults to [T2, H2, W2]).
    int32_t orig_t = 0;
    int32_t orig_h = 0;
    int32_t orig_w = 0;

    Stage2HandoffConfig cfg{};
};

struct Stage2HandoffResult {
    int64_t seed = 0;
    int32_t text_len = 0;
    int32_t text_dim = 0;
    int32_t num_cond_videos = 0;
    std::array<int64_t, 5> stage1_video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 5> stage2_video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    int32_t seq_len = 0;
    int32_t num_segments = 0;
    double elapsed_ms = 0.0;
};

// Pure C++20 544p -> Stage C 3D 2x Latent Upscale -> 1088p Stage 2 condition handoff builder.
bool build_stage2_cond_from_stage1(
    const Stage2HandoffRequest& req,
    Stage2HandoffResult* out_res = nullptr,
    std::string* err = nullptr);

bool build_stage2_cond_from_stage1(
    const std::string& stage1_cond_path,
    const std::string& stage1_latent_path,
    const float* video_upscaled,
    const std::array<int64_t, 5>& video_upscaled_shape,
    const std::string& out_stage2_cond_path,
    Stage2HandoffResult* out_res = nullptr,
    std::string* err = nullptr,
    const Stage2HandoffConfig& cfg = {});

} // namespace r9700::app
