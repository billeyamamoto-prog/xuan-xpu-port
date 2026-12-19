#pragma once

#include "app/h3_parity_cli_args.hpp"
#include "app/h3_twopass_orchestrator.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_mode_runtime.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::app {

struct Tier1SyntheticMediaInjector {
    // Optional deterministic CPU media/weight synthesis hooks for pure-CPU tests
    // when external media containers or multi-GB safetensors are not mounted.
    bool allow_synthetic_weights = false;
    bool allow_synthetic_media = false;
    int32_t default_hidden_size = 5120;
    int32_t default_num_layers = 50;
    int32_t max_cpu_threads = 8;

    models::h3::DualPassVelocityCallback custom_velocity_fn;
};

struct Tier1LoraFoldRecord {
    int32_t pass_index = 1;
    std::string stage_code;
    std::vector<models::h3::H3LoraSpec> active_loras;
    int32_t planned_fold_ops = 0;
    bool refolded_from_prev_pass = false;
};

struct Tier1PassTrace {
    int32_t pass_index = 1;
    std::string stage_code;
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    float denoise = 1.0f;
    float cfg_scale = 1.0f;
    bool lock_audio = false;
    int32_t model_evals = 0;
    int32_t cond_evals = 0;
    int32_t uncond_evals = 0;
    bool used_video_init = false;
    bool used_audio_init = false;
    bool used_reinject_engine = false;
};

struct Tier1BridgeConfig {
    bool probe_weights_on_disk = true;
    Tier1SyntheticMediaInjector synthetic{};
    TwoPassBackendHooks external_hook_overrides{};
    uint64_t max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
};

struct Tier1BridgeResult {
    FullModeExecutionPlan plan{};
    models::h3::H3DitProbeReport dit_probe{};
    bool dit_probed_from_disk = false;
    TwoPassExecutionResult pipeline_result{};
    std::vector<Tier1LoraFoldRecord> lora_history;
    std::vector<Tier1PassTrace> pass_traces;
    int32_t encoded_ref_videos = 0;
    int32_t encoded_ref_audios = 0;
    int32_t encoded_guide_items = 0;
    bool upscaler_invoked = false;
    bool decode_invoked = false;
    std::string plan_json;
};

class Tier1ParityBridge {
public:
    explicit Tier1ParityBridge(Tier1BridgeConfig cfg = {});
    ~Tier1ParityBridge();

    Tier1ParityBridge(const Tier1ParityBridge&) = delete;
    Tier1ParityBridge& operator=(const Tier1ParityBridge&) = delete;
    Tier1ParityBridge(Tier1ParityBridge&&) noexcept;
    Tier1ParityBridge& operator=(Tier1ParityBridge&&) noexcept;

    const Tier1BridgeConfig& config() const noexcept { return cfg_; }

    // Rejects any quantized/lossy INT4, AWQ, or GPTQ weight identifier or path,
    // and enforces 32-aligned WxH plus 17k+5 video frame counts via h3_full_modes.
    bool build_and_validate_plan(
        const ParityCliRequest& request,
        FullModeExecutionPlan& out_plan,
        std::string* err = nullptr) const;

    bool plan_from_cli(
        std::span<const std::string> args,
        FullModeExecutionPlan& out_plan,
        std::string* err = nullptr) const;

    bool plan_from_argv(
        int argc,
        const char* const* argv,
        FullModeExecutionPlan& out_plan,
        std::string* err = nullptr) const;

    bool plan_from_json(
        std::string_view json_body,
        FullModeExecutionPlan& out_plan,
        std::string* err = nullptr) const;

    // Execute validated plan end-to-end through TwoPassOrchestrator with
    // AudioVaeEncoderCpu, VideoVaeMultiFrameEncoderCpu, and h3_mode_runtime wired.
    bool execute_plan(
        const FullModeExecutionPlan& plan,
        Tier1BridgeResult& out_result,
        std::string* err = nullptr);

    bool run_request(
        const ParityCliRequest& request,
        Tier1BridgeResult& out_result,
        std::string* err = nullptr);

    bool run_cli(
        std::span<const std::string> args,
        Tier1BridgeResult& out_result,
        std::string* err = nullptr);

    bool run_argv(
        int argc,
        const char* const* argv,
        Tier1BridgeResult& out_result,
        std::string* err = nullptr);

    bool run_json(
        std::string_view json_body,
        Tier1BridgeResult& out_result,
        std::string* err = nullptr);

    // Thin glue factory: binds bridge CPU codecs & h3_mode_runtime callbacks
    // into TwoPassBackendHooks for h3_full_backend / h3_cli / h3_server.
    TwoPassBackendHooks make_orchestrator_hooks(
        const FullModeExecutionPlan& plan,
        Tier1BridgeResult* trace_sink = nullptr);

private:
    Tier1BridgeConfig cfg_{};
    std::unique_ptr<audio_vae::AudioVaeEncoderCpu> audio_encoder_;
    std::string loaded_audio_vae_path_;
    std::unique_ptr<video_vae::VideoVaeMultiFrameEncoderCpu> video_encoder_;
    std::string loaded_video_vae_path_;
};

bool is_forbidden_lossy_quant_identifier(std::string_view path_or_name) noexcept;

} // namespace r9700::app
