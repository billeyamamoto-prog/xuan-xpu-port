#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::video_vae {

void convert_rgb_f32_to_u8(const float* src_f32, uint8_t* dst_u8, size_t numel);

bool write_rgb24_png_ffmpeg(
    const uint8_t* rgb24,
    int32_t width,
    int32_t height,
    const std::string& out_png_path,
    std::string* err = nullptr);

bool write_stage_d_keyframe_pngs(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    const std::vector<int32_t>& indices_1based,
    const std::string& out_dir,
    std::string* err = nullptr);

bool mux_rgb24_and_planar_f32_audio_mp4(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t fps,
    const float* planar_stereo_f32,
    int32_t stereo_channels,
    int32_t audio_samples_per_ch,
    int32_t audio_sample_rate,
    const std::string& out_mp4_path,
    std::string* err = nullptr);

} // namespace r9700::video_vae
