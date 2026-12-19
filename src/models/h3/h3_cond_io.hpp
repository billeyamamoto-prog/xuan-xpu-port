#pragma once

#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// Segment kind codes per PARALLEL_PLAN.md §2.1:
// 0 = text, 1 = ref_img/cond_video, 2 = ref_audio, 3 = audio, 4 = video
enum class H3SegmentKind : int32_t {
    Text = 0,
    CondVideo = 1,
    RefAudio = 2,
    Audio = 3,
    Video = 4,
};

struct H3SegmentDesc {
    int32_t start = 0;
    int32_t stop = 0;
    int32_t kind_code = 0;
    int32_t sub_index = 0;
};

struct H3CondVideoView {
    std::string key;
    std::array<int64_t, 5> shape{1, 24, 0, 0, 0}; // [1, 24, Tc, Hc, Wc]
    const float* data = nullptr;
    size_t numel = 0;
};

struct H3CondAudioView {
    std::string key;
    std::array<int64_t, 4> shape{1, 32, 2, 0}; // [1, 32, 2, La]
    const float* data = nullptr;
    size_t numel = 0;
};

struct H3CondMetadata {
    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    int32_t num_cond_videos = 0;
    int32_t num_cond_audios = 0;
    int32_t orig_t = 0;
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    std::string stage = "544p";
};

// Zero-copy host views into an opened cond_in.safetensors mmap plus parsed metadata/segments/sigmas.
struct H3CondPackage {
    SafetensorsMmap mmap;
    H3CondMetadata meta;

    // text_embeds: BF16 [L_txt, text_dim] (or [1, L_txt, text_dim])
    const __hip_bfloat16* text_embeds = nullptr;
    int32_t text_len = 0;
    int32_t text_dim = 0;

    // Optional text_token_tags: I32 [L_txt]
    const int32_t* text_token_tags = nullptr;

    // Target video latent noise / optional init: F32 [1, 24, T, H, W]
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    const float* video_noise = nullptr;
    const float* video_init = nullptr;
    size_t video_numel = 0;

    // Target audio latent noise / optional init: F32 [1, 32, 2, Ta]
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    const float* audio_noise = nullptr;
    const float* audio_init = nullptr;
    size_t audio_numel = 0;

    // Reference / condition video latents: cond_video_0 .. cond_video_{K-1}
    std::vector<H3CondVideoView> cond_videos;

    // Reference / condition audio latents: cond_audio_0 .. cond_audio_{Ka-1}
    std::vector<H3CondAudioView> cond_audios;

    // Packed sequence RoPE position_ids: F64 [S, 3]
    const double* position_ids = nullptr;
    int32_t seq_len = 0;

    // Parsed segments from I32 [n_seg, 4]
    std::vector<H3SegmentDesc> segments;

    // Exact exported sigmas: F32 [steps + 1]
    std::vector<float> sigmas;

    void reset() {
        mmap.close();
        meta = H3CondMetadata{};
        text_embeds = nullptr;
        text_len = 0;
        text_dim = 0;
        text_token_tags = nullptr;
        video_shape = {1, 24, 0, 0, 0};
        video_noise = nullptr;
        video_init = nullptr;
        video_numel = 0;
        audio_shape = {1, 32, 2, 0};
        audio_noise = nullptr;
        audio_init = nullptr;
        audio_numel = 0;
        cond_videos.clear();
        cond_audios.clear();
        position_ids = nullptr;
        seq_len = 0;
        segments.clear();
        sigmas.clear();
    }

    H3SampleConfig to_sample_config() const {
        H3SampleConfig cfg;
        cfg.steps = meta.steps;
        cfg.denoise = meta.denoise;
        cfg.shift_v = meta.shift_v;
        cfg.shift_a = meta.shift_a;
        cfg.dense_steps = meta.dense_steps;
        cfg.spark_topk = meta.spark_topk;
        cfg.lock_audio = meta.lock_audio;
        cfg.reuse_kv = false;
        return cfg;
    }

    bool has_visual_cond() const {
        if (!cond_videos.empty()) return true;
        for (const auto& s : segments) {
            if (s.kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo)) return true;
        }
        return false;
    }

    bool has_audio_cond() const {
        if (!cond_audios.empty()) return true;
        for (const auto& s : segments) {
            if (s.kind_code == static_cast<int32_t>(H3SegmentKind::RefAudio)) return true;
        }
        return false;
    }
};

struct H3LatentOutMetadata {
    double dit_wall_ms = 0.0;
    double adaln_precomp_ms = 0.0;
    double lora_fold_ms = 0.0;
    double peak_vram_mib = 0.0;
    int32_t steps = 0;
    bool reuse_kv = false;
};

class H3CondIO {
public:
    // Open and strictly validate cond_in.safetensors per PARALLEL_PLAN.md §2.1.
    static bool load_cond_in(
        const std::string& path,
        H3CondPackage& out_pkg,
        std::string* err = nullptr);

    // Write latent_out.safetensors with video_latent, audio_latent, and benchmark __metadata__.
    static bool save_latent_out(
        const std::string& path,
        const float* video_latent,
        const std::array<int64_t, 5>& video_shape,
        const float* audio_latent,
        const std::array<int64_t, 4>& audio_shape,
        const H3LatentOutMetadata& meta,
        std::string* err = nullptr);
};

} // namespace r9700::models::h3
