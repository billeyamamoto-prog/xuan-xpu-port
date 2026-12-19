#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace r9700::models::h3 {

struct H3CondAssembleInput {
    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    std::string stage = "544p";

    // Unpadded target video latent dims [T, H, W] -> video tensor shape [1, 24, orig_t, orig_h, orig_w]
    // (If video_latent_t/h/w are left 0, orig_t/orig_h/orig_w are used directly as latent [T, H, W]).
    int32_t orig_t = 0;
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    int32_t video_t = 0;
    int32_t video_h = 0;
    int32_t video_w = 0;

    // Target audio latent temporal length Ta -> audio tensor shape [1, 32, 2, audio_t]
    int32_t audio_t = 0;

    // Text embeddings: BF16 [text_len, text_dim]
    const __hip_bfloat16* text_embeds = nullptr;
    int32_t text_len = 0;
    int32_t text_dim = 0;

    // Optional text token modality/role tags: I32 [text_len]
    const int32_t* text_token_tags = nullptr;

    // Optional visual reference latents: each F32 [1, 24, Tc, Hc, Wc]
    std::vector<H3CondVideoView> cond_videos;

    // Optional initial latents for img2vid/upscale (denoise < 0.9999) or locked audio
    const float* video_init = nullptr;
    size_t video_init_numel = 0;
    const float* audio_init = nullptr;
    size_t audio_init_numel = 0;

    // Optional custom packed-sequence layout configuration
    std::optional<H3LayoutConfig> layout_cfg = std::nullopt;
};

// Deterministic C++20 AV Gaussian noise generator matching export_comfy_cond.py::prepare_av_noise
// seed derivation & lock_audio semantics (lock_audio=true -> audio_noise is exact zeros).
bool prepare_av_noise_f32(
    int64_t seed,
    float* out_video_noise,
    size_t video_numel,
    float* out_audio_noise,
    size_t audio_numel,
    bool lock_audio,
    std::string* err = nullptr);

bool prepare_av_noise_f32(
    int64_t seed,
    size_t video_numel,
    size_t audio_numel,
    bool lock_audio,
    std::vector<float>& out_video_noise,
    std::vector<float>& out_audio_noise,
    std::string* err = nullptr);

// Assemble and serialize a complete cond_in.safetensors package 100% compatible with H3CondIO::load_cond_in.
bool assemble_h3_cond_safetensors(
    const std::string& out_path,
    const H3CondAssembleInput& in,
    std::string* err = nullptr);

} // namespace r9700::models::h3
