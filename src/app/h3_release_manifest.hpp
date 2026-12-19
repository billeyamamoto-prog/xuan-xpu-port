#pragma once

#include "app/h3_cli.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::app {

struct FrameQaReport {
    bool passed = false;
    uint32_t width = 0;
    uint32_t height = 0;
    bool has_nan_or_inf = false;
    double luma_mean = 0.0;
    double luma_std = 0.0;
    double sat_mean = 0.0;
    double sat_std = 0.0;
    double col_even_diff = 0.0;
    double col_odd_diff = 0.0;
    double col2px_polarity_ratio = 0.0;
    double col_comb_diff = 0.0;
    double col_comb_ratio = 0.0;
    double row2px_polarity_ratio = 0.0;
    std::vector<std::string> reasons;
};

struct AudioQaReport {
    bool passed = false;
    uint32_t channels = 0;
    size_t num_samples = 0;
    uint32_t sample_rate = 32000;
    bool has_nan_or_inf = false;
    double duration_sec = 0.0;
    double rms = 0.0;
    double peak = 0.0;
    double dc_offset = 0.0;
    std::vector<std::string> reasons;
};

struct StageGateMetrics {
    std::string stage_id;
    std::string stage_name;
    std::string precision_tag;
    bool enabled = true;
    bool executed = true;
    bool succeeded = true;
    bool vmm_released = true;
    bool used_int4 = false;
    double elapsed_ms = 0.0;
    double max_elapsed_ms = 600000.0;
    uint64_t peak_vram_mib = 0;
    uint64_t vram_limit_mib = kMaxStageVramSafeMiB;
    uint64_t vmm_post_free_mib = 0;
    uint64_t pf_delta = 0;
};

struct ReleaseGateReport {
    bool passed = false;
    bool stages_complete = false;
    bool zero_int4_verified = false;
    double total_elapsed_ms = 0.0;
    uint64_t max_peak_vram_mib = 0;
    uint64_t max_vmm_post_free_mib = 0;
    uint64_t total_pf_delta = 0;
    std::vector<std::string> reasons;
};

struct ReleaseManifest {
    std::string schema_version = "h3.release_manifest.v2";
    std::string build_version = kH3CliVersion;
    std::string run_id;
    std::string output_mp4_path;
    std::vector<StageGateMetrics> stages;
    FrameQaReport frame_qa;
    AudioQaReport audio_qa;
    ReleaseGateReport gate;
};

std::string json_escape_manifest(const std::string& raw);
FrameQaReport inspect_frame_rgb_u8(const uint8_t* rgb, uint32_t width, uint32_t height);
FrameQaReport inspect_frame_rgb_f32(const float* rgb, uint32_t width, uint32_t height);
AudioQaReport inspect_stereo_audio_f32(const float* samples,
                                       uint32_t channels,
                                       size_t samples_per_channel,
                                       uint32_t sample_rate = 32000,
                                       bool allow_silent = false);
ReleaseGateReport evaluate_four_stage_gate(const std::vector<StageGateMetrics>& stages);
bool finalize_release_manifest(ReleaseManifest& manifest);
std::string serialize_release_manifest_json(const ReleaseManifest& manifest);
bool write_release_manifest_atomic(const std::string& path,
                                   const ReleaseManifest& manifest,
                                   std::string* err = nullptr);

}  // namespace r9700::app
