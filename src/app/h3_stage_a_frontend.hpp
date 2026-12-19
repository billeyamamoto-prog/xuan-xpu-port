#pragma once

#include "codecs/qwen3vl/qwen3vl_prompt_cache.hpp"
#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "r9700/paths.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::app {

struct StageAFrontendRequest {
    std::string prompt_text;
    std::vector<std::string> ref_image_paths;
    std::string qwen_model_path;
    std::string tokenizer_dir = r9700::default_tokenizer_dir();
    std::string cache_dir;
    std::string cache_extra_tag;
    std::string out_cond_path;

    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;

    int32_t target_w = 960;
    int32_t target_h = 544;
    int32_t num_frames = 121;
    std::string stage = "544p";

    const float* video_init = nullptr;
    size_t video_init_numel = 0;
    const float* audio_init = nullptr;
    size_t audio_init_numel = 0;
};

struct StageAFrontendResult {
    std::string cache_key_hex;
    bool prompt_cache_hit = false;
    int32_t text_len = 0;
    int32_t hidden_size = 0;
    int32_t num_cond_videos = 0;
    int32_t seq_len = 0;
    int32_t n_segments = 0;
    double elapsed_ms = 0.0;
};

// Invoked ONLY on Qwen3-VL prompt cache miss. Dynamic hidden_size (no 5120 hardcoding).
using RunQwenEncodeFn = std::function<bool(
    const r9700::codecs::qwen3vl::H3EncodedPrompt& encoded_prompt,
    std::vector<uint16_t>& out_text_embeds_bf16,
    int32_t& out_hidden_size,
    std::string* err)>;

// Encodes a 32-aligned reference frame [1, 3, 1, th, tw] in [-1, 1] into cond_video [1, 24, Tc, Hc, Wc].
using EncodeRefVideoFn = std::function<bool(
    const std::vector<float>& rgb_nchw_neg1_1,
    int32_t th,
    int32_t tw,
    std::vector<float>& out_cond_video,
    std::array<int64_t, 5>& out_shape,
    std::string* err)>;

bool run_stage_a_frontend_to_cond(
    const StageAFrontendRequest& req,
    const RunQwenEncodeFn& run_qwen_encode,
    const EncodeRefVideoFn& encode_ref_video,
    StageAFrontendResult& out_res,
    std::string* err = nullptr,
    r9700::codecs::qwen3vl::Qwen3VLPromptCache* shared_cache = nullptr,
    const r9700::codecs::qwen3vl::QwenBPETokenizer* shared_tokenizer = nullptr);

} // namespace r9700::app
