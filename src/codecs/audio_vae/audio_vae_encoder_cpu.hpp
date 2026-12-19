#pragma once

#include "r9700/safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace r9700::audio_vae {

struct AudioVaeEncoderSchema {
    int32_t in_channels = 0;
    int32_t d_model_init = 0;
    int32_t encoder_out_dim = 0;
    int32_t latent_channels = 0;
    int32_t hop_length = 0;
    int32_t sample_rate = 32000;
    int32_t attn_dim = 0;
    int32_t attn_heads = 0;
    int32_t attn_head_dim = 0;
    int32_t attn_window_size = 0;
    int32_t mlp_hidden_dim = 0;
    std::vector<int32_t> strides;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

// Decode arbitrary audio/video media container (wav/mp3/flac/mp4/...) via /usr/bin/ffmpeg
// using fork/execvp + pipe (never invokes a shell) into planar float32 stereo [2, N] at sample_rate.
bool load_audio_stereo_f32_ffmpeg(
    const std::string& path,
    int32_t sample_rate,
    std::vector<float>& out_planar_f32,
    int32_t& out_samples,
    std::string* err = nullptr);

inline bool load_audio_stereo_f32_ffmpeg(
    const std::string& path,
    std::vector<float>& out_planar_f32,
    int32_t& out_samples,
    std::string* err = nullptr) {
    return load_audio_stereo_f32_ffmpeg(path, 32000, out_planar_f32, out_samples, err);
}

class AudioVaeEncoderCpu {
public:
    AudioVaeEncoderCpu();
    ~AudioVaeEncoderCpu();
    AudioVaeEncoderCpu(const AudioVaeEncoderCpu&) = delete;
    AudioVaeEncoderCpu& operator=(const AudioVaeEncoderCpu&) = delete;
    AudioVaeEncoderCpu(AudioVaeEncoderCpu&&) noexcept;
    AudioVaeEncoderCpu& operator=(AudioVaeEncoderCpu&&) noexcept;

    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept;
    const AudioVaeEncoderSchema& schema() const noexcept;

    // Encode stereo waveform [batch, stereo_channels(2), num_samples] in [-1, 1] at 32 kHz
    // to normalized latents [batch, latent_channels(32), stereo_channels(2), out_t_40hz].
    bool encode_stereo_f32(
        const float* waveform_bsl,
        int32_t batch,
        int32_t stereo_channels,
        int32_t num_samples,
        std::vector<float>& out_latent_bcst,
        int32_t& out_c,
        int32_t& out_s,
        int32_t& out_t,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

    // Convenience overload for [2, num_samples] (B = 1) -> [1, 32, 2, out_t_40hz].
    bool encode_f32(
        const float* stereo_planar_2xn,
        int32_t num_samples,
        std::vector<float>& out_latent_1cst,
        int32_t& out_c,
        int32_t& out_s,
        int32_t& out_t,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace r9700::audio_vae
