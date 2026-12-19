#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_sampler.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace r9700::models::h3 {

// ============================================================================
// 1. Lossless DiT Variant & Dynamic Dimension Probe (H3 5120/5376 & H3.1 6144+)
// ============================================================================

enum class H3DitArchVariant : uint8_t {
    Unknown = 0,
    T2VA_Ref2VA = 1,
    FL2VA = 2,
    H3Image = 3,
};

const char* to_string(H3DitArchVariant variant) noexcept;

struct H3DitProbeReport {
    H3DitArchVariant variant = H3DitArchVariant::Unknown;
    H3GenerationMode default_mode = H3GenerationMode::T2VA;

    int32_t hidden_size = 0;            // Dynamically probed (e.g. 5120, 5376, 6144)
    int32_t num_layers = 0;             // Dynamically probed (e.g. 50)
    int32_t token_refiner_layers = 0;   // Dynamically probed (e.g. 2)
    int32_t num_heads = 0;              // Probed via attn_inner_dim / head_dim
    int32_t head_dim = 128;             // Probed from q_norm / k_norm
    int32_t attn_inner_dim = 0;         // Probed from out_proj.shape[1] or qkv_proj.shape[0]/3
    int32_t kv_heads = 0;               // Probed from (qkv_out - q_dim) / (2 * head_dim)
    int32_t ffn_hidden_size = 0;        // Probed from mlp.fc2.shape[1] or mlp.fc1.shape[0]/2
    int32_t video_in_channels = 0;      // e.g. 24 (or >24 for channel-concat FL2VA/Guide)
    int32_t video_out_channels = 0;     // e.g. 24 (video) or 144 (H3-Image)
    int32_t audio_in_channels = 0;      // e.g. 32 (0 for H3-Image)
    int32_t text_in_dim = 0;            // e.g. 5120 (from condition_proj / txt_in)
    std::array<int32_t, 3> patch_size{1, 2, 2};

    bool has_audio_branch = false;
    bool has_fl2va_guide = false;
    bool adaln_is_pruned = false;
    bool has_int8_convrot = false;
    bool is_bf16_or_fp16_or_fp32 = false;
    size_t tensor_count = 0;
    std::string primary_dtype;
};

// Rejects INT4 / W4A8 / AWQ / GPTQ / NF4 / FP4 weights or quantization descriptors.
bool validate_lossless_quant_policy(
    const SafetensorsMmap& st,
    std::string* err = nullptr);

bool validate_lossless_param_tag(
    std::string_view quant_or_dtype_tag,
    std::string* err = nullptr);

// Probes dynamic dimensions from tensor shapes without hardcoding layer/hidden/head constants.
bool probe_h3_dit_entries(
    const SafetensorsMmap& st,
    H3DitProbeReport& out_report,
    std::string* err = nullptr);

bool probe_h3_dit_safetensors(
    const std::string& safetensors_path,
    H3DitProbeReport& out_report,
    std::string* err = nullptr);

// ============================================================================
// 2. FL2VA First/Last Frame & Arbitrary frame_idx Guide Reinjection Engine
// ============================================================================

struct VideoGuideSpec {
    int32_t frame_idx = 0;            // Supports 0 (first), -1 (last), negative (-k -> T-k), or [0, T-1]
    int32_t num_frames = 1;           // 1 for single keyframe, >1 for multi-frame Guide segment
    float strength = 1.0f;            // [0.0, 1.0]
    std::vector<float> clean_latent;  // [1, C_v, num_frames, H, W]
};

struct AudioGuideSpec {
    int32_t start_frame = 0;          // Supports negative offset from L_a
    int32_t num_frames = 0;           // >= 1 for local guide segment
    float strength = 1.0f;            // [0.0, 1.0]
    std::vector<float> clean_latent;  // [1, C_a, 2, num_frames]
};

class KeyframeReinjectEngine {
public:
    KeyframeReinjectEngine() = default;

    bool configure_video(
        int32_t channels,
        int32_t total_frames,
        int32_t height,
        int32_t width,
        std::span<const VideoGuideSpec> guides,
        std::string* err = nullptr);

    bool configure_audio(
        int32_t channels,
        int32_t stereo_channels,
        int32_t latent_length,
        bool lock_audio,
        const float* full_track_clean_audio,
        std::span<const AudioGuideSpec> guides = {},
        std::string* err = nullptr);

    bool has_video_guides() const noexcept { return video_configured_ && video_active_; }
    bool has_audio_guides() const noexcept { return audio_configured_ && audio_active_; }
    bool lock_audio() const noexcept { return lock_audio_; }

    const std::vector<float>& video_temporal_mask() const noexcept { return video_mask_t_; }
    const std::vector<float>& audio_temporal_mask() const noexcept { return audio_mask_l_; }
    const std::vector<float>& video_clean_canvas() const noexcept { return video_clean_; }
    const std::vector<float>& audio_clean_canvas() const noexcept { return audio_clean_; }

    // Forward Flow-Matching reinjection before DiT forward:
    // x_in = (1 - m) * x_t + m * ((1 - sigma) * x_clean + sigma * noise)
    bool reinject_video_forward(
        const float* x_t,
        const float* noise,
        float sigma,
        float* x_in_out,
        size_t numel,
        std::string* err = nullptr) const;

    bool reinject_audio_forward(
        const float* x_t,
        const float* noise,
        float sigma,
        float* x_in_out,
        size_t numel,
        std::string* err = nullptr) const;

    // Backward post-step clean anchor writeback after Euler step:
    // x_next = (1 - m) * x_next + m * x_clean
    bool writeback_video_post_step(
        float* x_next_inplace,
        size_t numel,
        std::string* err = nullptr) const;

    bool writeback_audio_post_step(
        float* x_next_inplace,
        size_t numel,
        std::string* err = nullptr) const;

private:
    bool video_configured_ = false;
    bool video_active_ = false;
    int32_t c_v_ = 0;
    int32_t t_v_ = 0;
    int32_t h_v_ = 0;
    int32_t w_v_ = 0;
    std::vector<float> video_mask_t_; // [T]
    std::vector<float> video_clean_;  // [1, C_v, T, H, W]

    bool audio_configured_ = false;
    bool audio_active_ = false;
    bool lock_audio_ = false;
    int32_t c_a_ = 0;
    int32_t s_a_ = 2;
    int32_t l_a_ = 0;
    std::vector<float> audio_mask_l_; // [L_a]
    std::vector<float> audio_clean_;  // [1, C_a, 2, L_a]
};

// ============================================================================
// 3. Ref2VA Multimodal Reference Encoder & Flat Buffer Packer
// ============================================================================

struct RawPictureRefInput {
    int32_t height = 0;                   // Must be multiple of 32
    int32_t width = 0;                    // Must be multiple of 32
    std::vector<float> rgb_ncthw_neg1_1;  // [1, 3, 1, H, W] in [-1, 1]
};

struct RawAudioVideoRefInput {
    int32_t num_frames = 0;               // 1 or 17k + 5
    int32_t height = 0;                   // Multiple of 32
    int32_t width = 0;                    // Multiple of 32
    std::vector<float> rgb_ncthw_neg1_1;  // [1, 3, T, H, W] in [-1, 1]
    int32_t num_audio_samples = 0;
    std::vector<float> stereo_planar_2xn; // [2, num_audio_samples] at 32kHz
};

struct RawAudioRefInput {
    int32_t num_audio_samples = 0;
    std::vector<float> stereo_planar_2xn; // [2, num_audio_samples] at 32kHz
};

struct PackedCondVideoMeta {
    std::string key;                      // "cond_video_0", ...
    std::string prompt_tag;               // "<Picture 1>" or "<Video 1>"
    H3ComfySegmentKind comfy_kind = H3ComfySegmentKind::RefImg;
    H3SegmentKind segment_kind = H3SegmentKind::CondVideo;
    std::array<int64_t, 5> shape{1, 24, 0, 0, 0}; // [1, 24, Tc, Hc, Wc]
    size_t offset = 0;                    // Element offset in cond_videos_flat
    size_t numel = 0;
    int32_t token_len = 0;                // Tc * (Hc / patch_h) * (Wc / patch_w)
};

struct PackedCondAudioMeta {
    std::string key;                      // "cond_audio_0", ...
    std::string prompt_tag;               // "<Audio 1>"
    H3ComfySegmentKind comfy_kind = H3ComfySegmentKind::RefAudio;
    H3SegmentKind segment_kind = H3SegmentKind::RefAudio;
    std::array<int64_t, 4> shape{1, 32, 2, 0};    // [1, 32, 2, L_a]
    size_t offset = 0;                    // Element offset in cond_audios_flat
    size_t numel = 0;
    int32_t token_len = 0;                // L_a
};

struct MultimodalOrderedItem {
    H3ComfySegmentKind comfy_kind = H3ComfySegmentKind::Text;
    H3SegmentKind segment_kind = H3SegmentKind::Text;
    int32_t cond_video_index = -1;
    int32_t cond_audio_index = -1;
    int32_t token_len = 0;
    std::string tag;
};

struct MultimodalPackedCondBundle {
    std::vector<float> cond_videos_flat;
    std::vector<float> cond_audios_flat;
    std::vector<PackedCondVideoMeta> video_metas;
    std::vector<PackedCondAudioMeta> audio_metas;
    std::vector<MultimodalOrderedItem> ordered_items;
    std::string canonical_tag_prefix; // Ordered tags: <Picture i> -> <Audio j><Video k> -> <Audio j>

    std::vector<H3CondVideoView> make_video_views() const;
};

class MultimodalCondPacker {
public:
    static bool validate_canvas_and_frames(
        int32_t width,
        int32_t height,
        int32_t num_frames,
        bool allow_single_frame,
        std::string* err = nullptr);

    // End-to-end encode via AudioVaeEncoderCpu + VideoVaeMultiFrameEncoderCpu and pack in ComfyUI order:
    //   1) <Picture i> (pictures)
    //   2) <Audio j><Video k> (av_clips)
    //   3) standalone <Audio j> (audios)
    static bool encode_and_pack(
        const audio_vae::AudioVaeEncoderCpu* audio_encoder,
        const video_vae::VideoVaeMultiFrameEncoderCpu* video_encoder,
        std::span<const RawPictureRefInput> pictures,
        std::span<const RawAudioVideoRefInput> av_clips,
        std::span<const RawAudioRefInput> standalone_audios,
        MultimodalPackedCondBundle& out_bundle,
        int32_t max_threads = 4,
        std::array<int32_t, 3> patch_size = {1, 2, 2},
        std::string* err = nullptr);

    // Pack pre-encoded latent tensors in exact ComfyUI order.
    static bool pack_encoded_latents(
        std::span<const std::pair<std::array<int64_t, 5>, std::vector<float>>> picture_latents,
        std::span<const std::pair<std::pair<std::array<int64_t, 4>, std::vector<float>>,
                                  std::pair<std::array<int64_t, 5>, std::vector<float>>>> av_latents,
        std::span<const std::pair<std::array<int64_t, 4>, std::vector<float>>> standalone_audio_latents,
        MultimodalPackedCondBundle& out_bundle,
        std::array<int32_t, 3> patch_size = {1, 2, 2},
        std::string* err = nullptr);
};

// ============================================================================
// 4. Multi-LoRA Sequential FP32 Lossless Composer
// ============================================================================

struct LoraLayerEntry {
    std::string module_key;       // Normalized module path, e.g. "blocks.0.attn.qkv_proj"
    std::string down_key;         // [rank, K] or empty if diff-only
    std::string up_key;           // [N, rank] or empty if diff-only
    std::string alpha_key;        // Scalar alpha tensor if present
    std::string diff_key;         // Full delta [N, K] if present
    int32_t out_features = 0;     // N
    int32_t in_features = 0;      // K
    int32_t rank = 0;             // r
    float alpha = 0.0f;           // Defaults to rank when alpha_key absent
};

struct MultiLoraFoldSummary {
    int32_t loras_loaded = 0;
    int32_t loras_applied = 0;
    int32_t matched_modules = 0;
    double max_abs_delta = 0.0;
};

class MultiLoraComposer {
public:
    static bool inspect_lora_safetensors(
        const SafetensorsMmap& lora_st,
        std::vector<LoraLayerEntry>& out_entries,
        std::string* err = nullptr);

    // Accumulates sum_i strength_i * delta_W_i into inout_weight_f32 [N, K] in FP32.
    static bool fold_linear_f32(
        std::span<const H3LoraSpec> loras,
        std::string_view target_module_key,
        float* inout_weight_f32,
        int32_t N,
        int32_t K,
        MultiLoraFoldSummary* out_summary = nullptr,
        std::string* err = nullptr);

    // Accumulates lossless FP32 delta across all LoRAs, then converts back to BF16.
    static bool fold_linear_bf16(
        std::span<const H3LoraSpec> loras,
        std::string_view target_module_key,
        __hip_bfloat16* inout_weight_bf16,
        int32_t N,
        int32_t K,
        MultiLoraFoldSummary* out_summary = nullptr,
        std::string* err = nullptr);

    // CPU linear superposition consistency check:
    // Verifies sequential fold(W0, [L1, L2, ...]) == W0 + sum_i fold_delta(0, [L_i]).
    static bool verify_superposition_consistency(
        std::span<const H3LoraSpec> loras,
        std::string_view target_module_key,
        const float* base_weight_f32,
        int32_t N,
        int32_t K,
        double& out_rel_l2,
        std::string* err = nullptr);
};

// ============================================================================
// 5. CFG > 1 Dual-Pass Guidance + Stage B2 Scheduler
// ============================================================================

struct H3DualPassScheduleConfig {
    int32_t steps = 20;
    float denoise = 1.0f;         // (0, 1], e.g. 0.50 for Stage B2 4-step Turbo
    float cfg_scale = 1.0f;       // <= 1.0 single-pass passthrough; > 1.0 dual-pass CFG
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;      // true in Stage B2 1088p upscale refine
    bool reuse_kv = false;        // Experimental approximate KV reuse (off by default; forced false when cfg_scale > 1.0f)
};

struct H3DualPassStepPlan {
    int32_t step = 0;
    int32_t total_steps = 0;
    float sigma_v = 0.0f;
    float sigma_v_next = 0.0f;
    float sigma_a = 0.0f;
    float sigma_a_next = 0.0f;
    bool need_uncond_pass = false;
    bool use_spark = false;
    bool lock_audio = false;
};

struct H3DualPassScheduleTable {
    std::vector<float> sigmas_v;  // [steps + 1], ending in 0.0f
    std::vector<float> sigmas_a;  // [steps + 1], ending in 0.0f (or constant 0 when lock_audio)
    std::vector<H3DualPassStepPlan> steps;
};

using DualPassVelocityCallback = std::function<bool(
    const H3DualPassStepPlan& step,
    bool is_uncond,
    const float* video_x,
    const float* audio_x,
    float* out_v_video,
    float* out_v_audio,
    std::string* err)>;

class H3DualPassScheduler {
public:
    static double shift_sigma(double sigma, double from_shift, double to_shift) noexcept;

    static bool build_schedule(
        const H3DualPassScheduleConfig& cfg,
        H3DualPassScheduleTable& out_table,
        std::string* err = nullptr);

    // Convenience preset for 1088p Stage B2 (e.g. 4 steps, denoise=0.50, lock_audio=true).
    static H3DualPassScheduleConfig make_stage_b2_config(
        int32_t steps = 4,
        float denoise = 0.50f,
        float cfg_scale = 1.0f,
        bool lock_audio = true,
        float shift_v = 12.0f,
        float shift_a = 3.0f) noexcept;

    // Applies CFG guidance:
    // - cfg_scale <= 1.0f: zero-math passthrough from v_cond (still validates finite values)
    // - cfg_scale >  1.0f: out[i] = v_uncond[i] + cfg_scale * (v_cond[i] - v_uncond[i]), rejects NaN/Inf
    static bool apply_cfg_guidance(
        const float* v_cond,
        const float* v_uncond,
        float* out_guided,
        size_t numel,
        float cfg_scale,
        std::string* err = nullptr);

    // Runs complete Flow-Matching Euler loop (supports denoise < 1.0 latent noise mixing,
    // CFG > 1 dual-pass, lock_audio, and optional KeyframeReinjectEngine hooks).
    static bool run_euler_loop(
        const H3DualPassScheduleConfig& cfg,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        size_t video_numel,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        size_t audio_numel,
        const DualPassVelocityCallback& model_fn,
        const KeyframeReinjectEngine* reinject_engine = nullptr,
        int32_t* out_model_evals = nullptr,
        std::string* err = nullptr);
};

} // namespace r9700::models::h3
