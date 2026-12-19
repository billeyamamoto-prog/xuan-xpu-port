#pragma once

#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace r9700::video_vae {

struct LoadedRgbImage {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<float> rgb_hwc; // [H, W, 3] normalized to [0.0f, 1.0f]
};

// Probe display dimensions (accounting for EXIF / displaymatrix rotation, matching PIL exif_transpose).
// Uses fork/execvp + pipe directly with /usr/bin/ffprobe (never invokes a shell).
bool probe_image_dimensions_ffprobe(
    const std::string& img_path,
    int32_t& out_w,
    int32_t& out_h,
    std::string* err = nullptr);

// Decode single-frame RGB24 via /usr/bin/ffmpeg (fork/execvp + pipe) into [H, W, 3] float32 in [0, 1].
bool load_image_rgb_f32_ffmpeg(
    const std::string& img_path,
    LoadedRgbImage& out_img,
    std::string* err = nullptr);

// Pure CPU float32 bilinear resize (align_corners=false) on [H, W, 3] RGB buffers.
bool resize_rgb_hwc_bilinear_f32(
    const float* src_hwc,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_hwc,
    std::string* err = nullptr);

bool resize_rgb_hwc_bilinear_f32(
    const LoadedRgbImage& src,
    int32_t dst_w,
    int32_t dst_h,
    LoadedRgbImage& out_img,
    std::string* err = nullptr);

// Pure CPU separable 3-lobe Lanczos (a=3, antialiased) resize on [H, W, 3] RGB buffers.
bool resize_rgb_hwc_lanczos_f32(
    const float* src_hwc,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    std::vector<float>& out_hwc,
    std::string* err = nullptr);

bool resize_rgb_hwc_lanczos_f32(
    const LoadedRgbImage& src,
    int32_t dst_w,
    int32_t dst_h,
    LoadedRgbImage& out_img,
    std::string* err = nullptr);

// Compute aspect-preserving 32-aligned canvas via compute_match_ref_size, bilinear resize
// (align_corners=false), and pack into Video VAE [1, 3, 1, out_th, out_tw] in [-1.0f, 1.0f].
bool prepare_ref_image_for_video_vae(
    const LoadedRgbImage& img,
    int32_t target_w,
    int32_t target_h,
    std::vector<float>& out_nchw_neg1_1,
    int32_t& out_tw,
    int32_t& out_th,
    std::string* err = nullptr);

// Bridge LoadedRgbImage [H, W, 3] in [0, 1] into Qwen3-VL vision patches and validate finiteness.
bool prepare_ref_image_for_qwen3vl(
    const LoadedRgbImage& img,
    r9700::codecs::qwen3vl::QwenVisionPatchOutput& out_patch,
    std::string* err = nullptr);

} // namespace r9700::video_vae
