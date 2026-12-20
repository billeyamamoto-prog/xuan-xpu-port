#pragma once

#include "models/h3/h3_full_modes.hpp"
#include "r9700/paths.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::app {

inline constexpr uint64_t kParityVmmPostFreeGateMiB = 32;

struct ParityGuideCliItem {
    int32_t frame_idx = 0;
    std::string media_path;
    float strength = 1.0f;
    int32_t pixel_frames = 1;
    bool is_first_frame = false;
    bool is_last_frame = false;
};

struct ParityRefVideoItem {
    std::string path;
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool has_soundtrack = false;
    int32_t soundtrack_audio_latent_t = 0;
};

struct ParityRefAudioItem {
    std::string path;
    int32_t audio_latent_t = 0;
};

struct ParityCliRequest {
    models::h3::H3GenerationMode mode = models::h3::H3GenerationMode::T2VA;
    bool mode_explicit = false;

    int32_t width = 1344;
    int32_t height = 768;
    bool width_explicit = false;
    bool height_explicit = false;
    int32_t frames = 124;
    bool frames_explicit = false;

    int64_t seed = 42;
    int64_t pass2_seed_override = -1;
    int32_t steps = 20;
    int32_t pass2_steps = 4;
    float denoise = 1.0f;
    float pass2_denoise = 0.50f;
    float cfg = 1.0f;
    float pass2_cfg = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    int32_t pass2_dense_steps = 1;
    float spark_topk = 0.20f;
    bool reuse_kv = false;
    bool lock_audio = false;
    // Reference video embedded soundtrack mode: -1 = auto (extract only when prompt cites <Audio/@audio_),
    // 0 = video-only (VO, matching ComfyUI ref_video without ref_video_audio), 1 = force audio+video (AV).
    int32_t ref_video_audio = -1;
    bool twopass = false;
    int32_t pass2_width = 0;
    int32_t pass2_height = 0;

    std::string prompt;
    std::string negative_prompt;
    int32_t text_len = 128;
    int32_t neg_text_len = 32;
    std::string out_path = "build/h3_out.mp4";

    std::vector<models::h3::H3LoraSpec> loras;
    std::vector<models::h3::H3LoraSpec> pass2_loras;

    std::string first_frame_path;
    std::string last_frame_path;
    std::vector<ParityGuideCliItem> guides;

    models::h3::H3RefImageSizeMode ref_image_size_mode = models::h3::H3RefImageSizeMode::Match;
    int32_t ref_image_size_px = 0;
    std::vector<std::string> ref_images;
    std::vector<ParityRefVideoItem> ref_videos;
    std::vector<ParityRefAudioItem> ref_audios;

    std::string models_dir = r9700::default_models_dir();
    std::string tokenizer_dir;
    std::string dit_model_path;
    std::string qwen_model_path;
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string image_vae_path;
    std::string upscaler_3d_path;

    bool plan_only = false;
    bool dry_run = false;
    bool json_output = false;
    std::string video_vae_mode = "fp16";
};

struct ParityStageBudgetDesc {
    models::h3::H3PipelineStageId stage_id = models::h3::H3PipelineStageId::StageA_EncodeCond;
    std::string stage_code;   // "A", "B1", "C", "B2", "D"
    std::string stage_name;
    bool enabled = true;
    double estimated_peak_mib = 0.0;
    uint64_t post_free_gate_mib = kParityVmmPostFreeGateMiB;
};

struct FullModeExecutionPlan {
    ParityCliRequest request{};
    models::h3::H3FullModeSpec full_spec{};
    models::h3::H3ValidatedModePlan validated{};
    std::vector<ParityStageBudgetDesc> stages;
    bool is_twopass = false;
};

// Strict video temporal check: frame_count >= 5 and (frame_count - 5) % 17 == 0.
bool is_strict_h3_video_frame_count(int32_t frames) noexcept;

// Parse "--guide <frame_idx:img_path[:strength]>" specification.
bool parse_parity_guide_arg(
    std::string_view raw,
    ParityGuideCliItem& out_item,
    std::string* err = nullptr);

// Parse CLI argument vector into ParityCliRequest (without mutating global state).
bool parse_parity_cli_args(
    std::span<const std::string> args,
    ParityCliRequest& out_req,
    std::string* err = nullptr,
    bool from_http_json = false);

bool parse_parity_cli_argv(
    int argc,
    const char* const* argv,
    ParityCliRequest& out_req,
    std::string* err = nullptr);

// Parse HTTP Server JSON request payload into ParityCliRequest.
bool parse_server_parity_request_json(
    std::string_view json_body,
    ParityCliRequest& out_req,
    std::string* err = nullptr,
    bool from_http_json = true);

// Build and validate FullModeExecutionPlan via h3_full_modes.
bool build_full_mode_execution_plan(
    const ParityCliRequest& req,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr);

// Parse CLI args and directly produce a validated FullModeExecutionPlan.
bool parse_and_plan_parity_cli(
    std::span<const std::string> args,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr);

// Parse Server JSON and directly produce a validated FullModeExecutionPlan.
bool parse_and_plan_server_parity_json(
    std::string_view json_body,
    FullModeExecutionPlan& out_plan,
    std::string* err = nullptr,
    bool from_http_json = true);

// Canonical deterministic JSON serialization of FullModeExecutionPlan.
std::string format_parity_plan_json(const FullModeExecutionPlan& plan);

} // namespace r9700::app
