#pragma once

#include "app/h3_parity_cli_args.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "models/h3/h3_mode_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r9700::app {

struct EncodedRefVideoPayload {
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::vector<float> video_latent;
    bool has_audio = false;
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    std::vector<float> audio_latent;
};

struct EncodedRefAudioPayload {
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    std::vector<float> audio_latent;
};

struct StageACondArtifacts {
    int32_t text_tokens = 0;
    int32_t neg_text_tokens = 0;
    std::vector<float> text_embed;
    std::vector<float> neg_text_embed;
    models::h3::MultimodalPackedCondBundle mm_bundle{};
    std::vector<models::h3::VideoGuideSpec> resolved_video_guides;
    std::vector<models::h3::AudioGuideSpec> resolved_audio_guides;
    std::vector<float> locked_ref_audio_latent;
    std::array<int64_t, 4> locked_ref_audio_shape{1, 32, 2, 0};
    std::vector<uint16_t> text_embed_bf16;
    std::vector<int32_t> text_token_tags;
    int32_t text_dim = 0;
    std::vector<uint16_t> neg_text_embed_bf16;
    std::vector<int32_t> neg_text_token_tags;
    int32_t neg_text_dim = 0;
    std::vector<models::h3::H3ResolvedKeyframe> encoded_keyframes;
};

struct DitPassInvokeContext {
    int32_t pass_index = 1; // 1 = Stage B1, 2 = Stage B2
    std::string stage_code; // "B1" or "B2"
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    int64_t seed = 0;
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    models::h3::H3DualPassScheduleConfig schedule_cfg{};
    models::h3::H3DualPassScheduleTable schedule_table{};
    std::vector<models::h3::H3LoraSpec> active_loras;
    bool lora_refolded_from_prev_pass = false;
    const StageACondArtifacts* cond = nullptr;
    const models::h3::KeyframeReinjectEngine* reinject_engine = nullptr;
    const float* video_init = nullptr; // Stage C upscaled latent in B2
    size_t video_numel = 0;
    const float* audio_init = nullptr; // Locked ref audio in B1 or B1 audio in B2
    size_t audio_numel = 0;
};

struct DitPassResult {
    std::vector<float> video_latent;
    std::vector<float> audio_latent;
    int32_t model_evals = 0;
    int32_t cond_evals = 0;
    int32_t uncond_evals = 0;
};

struct Upscale3DInvokeContext {
    std::array<int64_t, 5> input_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 5> target_shape{1, 24, 0, 0, 0};
    const float* input_video_latent = nullptr;
    size_t input_numel = 0;
    std::string upscaler_path;
};

struct VaeMuxInvokeContext {
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool audio_locked_from_b1 = false;
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};
    const float* video_latent = nullptr;
    size_t video_numel = 0;
    const float* audio_latent = nullptr;
    size_t audio_numel = 0;
    std::string out_path;
};

struct TwoPassStageMetric {
    models::h3::H3PipelineStageId stage_id = models::h3::H3PipelineStageId::StageA_EncodeCond;
    std::string stage_code; // "A", "B1", "C", "B2", "D"
    std::string stage_name;
    bool executed = false;
    bool vmm_released = false;
    uint64_t post_free_delta_mib = 0;
    double elapsed_ms = 0.0;
    int32_t model_evals = 0;
};

struct TwoPassExecutionResult {
    bool completed = false;
    bool is_twopass = false;
    FullModeExecutionPlan plan{};
    StageACondArtifacts stage_a{};
    std::vector<float> b1_video_latent;
    std::vector<float> b1_audio_latent;
    std::vector<float> c_upscaled_video_latent;
    std::vector<float> b2_video_latent;
    std::vector<float> b2_audio_latent;
    bool b2_audio_bit_exact_locked = false;
    int32_t b1_model_evals = 0;
    int32_t b2_model_evals = 0;
    uint64_t max_post_free_delta_mib = 0;
    std::vector<std::string> stage_order;
    std::vector<std::string> vmm_release_order;
    std::vector<TwoPassStageMetric> stage_metrics; // Always 5 entries (A, B1, C, B2, D)
    std::string muxed_output_path;
};

struct TwoPassBackendHooks {
    std::function<bool(
        const FullModeExecutionPlan& plan,
        StageACondArtifacts& io_cond,
        std::string* err)> run_stage_a;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const DitPassInvokeContext& ctx,
        DitPassResult& out_res,
        std::string* err)> run_dit_pass;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const Upscale3DInvokeContext& ctx,
        std::vector<float>& out_upscaled_video,
        std::string* err)> run_upscaler_3d;

    std::function<bool(
        const FullModeExecutionPlan& plan,
        const VaeMuxInvokeContext& ctx,
        std::string* err)> run_vae_mux;

    std::function<bool(
        const std::string& media_path,
        int32_t target_width,
        int32_t target_height,
        int32_t max_frames,
        bool is_single_image,
        EncodedRefVideoPayload& out_payload,
        std::string* err)> encode_ref_video_cpu;

    std::function<bool(
        const std::string& audio_path,
        int32_t target_audio_latent_t,
        EncodedRefAudioPayload& out_payload,
        std::string* err)> encode_ref_audio_cpu;

    std::function<bool(
        models::h3::H3PipelineStageId stage_id,
        const std::string& stage_code,
        uint64_t* out_post_free_delta_mib,
        std::string* err)> release_stage_vmm;

    const audio_vae::AudioVaeEncoderCpu* cpu_audio_encoder = nullptr;
    const video_vae::VideoVaeMultiFrameEncoderCpu* cpu_video_encoder = nullptr;
    uint64_t max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
};

// Execute full-mode single-pass (A->B1->D) or two-pass (A->B1->C->B2->D) pipeline.
bool execute_parity_pipeline(
    const ParityCliRequest& request,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err = nullptr);

bool execute_parity_pipeline_plan(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err = nullptr);

// Helper for CPU hooks/tests: executes H3DualPassScheduler::run_euler_loop on DitPassInvokeContext.
bool run_cpu_euler_dit_pass(
    const DitPassInvokeContext& ctx,
    const models::h3::DualPassVelocityCallback& velocity_fn,
    DitPassResult& out_res,
    std::string* err = nullptr);

} // namespace r9700::app
