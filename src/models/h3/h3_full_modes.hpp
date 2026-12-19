#pragma once

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "app/h3_twopass_handoff.hpp"
#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_sampler.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace r9700::models::h3 {

inline constexpr int32_t H3_CANVAS_MULTIPLE = 32;
inline constexpr int32_t H3_SPATIAL_COMPRESSION = 16;
inline constexpr int32_t H3_BASE_SHORT_EDGE = 768;
inline constexpr int32_t H3_MAX_ADAPT_PIXELS = 768 * 1344;
inline constexpr int32_t H3_REF_IMAGE_MAX_SHORT_EDGE = 2048;
inline constexpr int32_t H3_IMAGE_DEFAULT_SIZE = 2048;
inline constexpr int32_t H3_IMAGE_REF_SHORT_EDGE = 1024;
inline constexpr int32_t H3_IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048;
inline constexpr double H3_FRAME_RESCALE = 5.0 / 3.0;

enum class H3GenerationMode : int32_t {
    T2VA = 0,
    FL2VA = 1,
    Ref2VA = 2,
    H3Image = 3,
};

const char* to_string(H3GenerationMode mode);
bool parse_h3_generation_mode(std::string_view text, H3GenerationMode& out_mode, std::string* err = nullptr);

enum class H3RefImageSizeMode : uint8_t {
    Match = 0, // Scale down to match target generation area (never upscaled)
    Max = 1,   // Scale down to 2048px short edge (never upscaled)
};

const char* to_string(H3RefImageSizeMode mode);
bool parse_h3_ref_image_size_mode(std::string_view text, H3RefImageSizeMode& out_mode, std::string* err = nullptr);

// Exact ComfyUI PackedLayout segment labels mapped onto H3SegmentKind (0..4).
enum class H3ComfySegmentKind : uint8_t {
    Text = 0,      // "text"       -> H3SegmentKind::Text (0)
    Cond = 1,      // "cond"       -> H3SegmentKind::CondVideo (1)
    CondAudio = 2, // "cond_audio" -> H3SegmentKind::RefAudio (2)
    RefImg = 3,    // "ref_img"    -> H3SegmentKind::CondVideo (1)
    RefAudio = 4,  // "ref_audio"  -> H3SegmentKind::RefAudio (2)
    Audio = 5,     // "audio"      -> H3SegmentKind::Audio (3)
    Video = 6,     // "video"      -> H3SegmentKind::Video (4)
};

const char* to_comfy_kind_name(H3ComfySegmentKind kind);
H3SegmentKind to_engine_segment_kind(H3ComfySegmentKind kind);

// Strict redline check against INT4 / W4A8 / W4A4 / AWQ / GPTQ / NF4 / FP4 paths or quant descriptors.
bool contains_forbidden_quant_token(std::string_view text, std::string* out_matched_token = nullptr);
bool validate_lossless_quant_safetensors(
    const SafetensorsMmap& st,
    std::string_view source_path,
    std::string* err = nullptr);

// ============================================================================
// 1. Multi-LoRA, CFG, Canvas/Temporal Alignment, Full Mode & Two-Pass Specs
// ============================================================================

struct H3LoraSpec {
    std::string path;
    float strength = 1.0f;
    bool is_turbo = false;

    bool operator==(const H3LoraSpec&) const = default;
};

// Parse "--lora path[:strength]" (handles optional negative/decimal strength and rejects INT4/W4A8).
bool parse_h3_lora_spec(std::string_view raw_spec, H3LoraSpec& out_spec, std::string* err = nullptr);
bool parse_h3_lora_specs(
    std::span<const std::string> raw_specs,
    std::vector<H3LoraSpec>& out_specs,
    std::string* err = nullptr);

struct H3CfgPlan {
    float cfg_scale = 1.0f;
    bool enabled = false;             // true iff cfg_scale > 1.0 + 1e-5
    int32_t num_branches = 1;         // 1 (cond-only) or 2 (cond + uncond)
    bool requires_negative_cond = false;
    std::string negative_prompt;
};

bool build_h3_cfg_plan(
    float cfg_scale,
    const std::string& negative_prompt,
    H3CfgPlan& out_plan,
    std::string* err = nullptr);

// Combine cond/uncond AV velocity predictions: v = v_uncond + cfg * (v_cond - v_uncond).
void combine_h3_cfg_velocity_av(
    const float* v_cond,
    const float* v_uncond,
    float* v_out,
    size_t video_numel,
    const float* a_cond,
    const float* a_uncond,
    float* a_out,
    size_t audio_numel,
    float cfg_scale,
    bool lock_audio = false);

int32_t align_h3_canvas_dim(int32_t dim, int32_t canvas_multiple = H3_CANVAS_MULTIPLE);
std::pair<int32_t, int32_t> adapt_h3_canvas(
    int32_t width,
    int32_t height,
    int32_t canvas_multiple = H3_CANVAS_MULTIPLE);

// ============================================================================
// 2. FL2VA + MiniMaxH3AddGuide Keyframe / Guide Semantics & Re-Injection
// ============================================================================

enum class H3ResizeCropMode : uint8_t {
    Disabled = 0, // Plain stretch to canvas (MiniMaxH3ImageToVideo first_frame)
    Center = 1,   // Aspect-preserving center cover-crop (last_frame & MiniMaxH3AddGuide)
};

struct H3GuideSpec {
    int32_t frame_idx = 0; // Negative values count from end of aligned video: frame_count + frame_idx
    bool has_image = false;
    int32_t raw_image_frames = 1; // <5 -> 1 still frame; >=5 -> cropped down to 17k + 5
    H3ResizeCropMode crop_mode = H3ResizeCropMode::Center;
    const float* video_latent_data = nullptr; // Optional host F32 [1, 24, guide_vt, lat_h, lat_w]
    size_t video_latent_numel = 0;

    bool has_audio = false;
    int32_t raw_audio_latent_t = 0;
    const float* audio_latent_data = nullptr; // Optional host F32 [1, 32, 2, raw_audio_latent_t]
    size_t audio_latent_numel = 0;

    static H3GuideSpec first_frame(const float* latent = nullptr, size_t numel = 0);
    static H3GuideSpec last_frame(const float* latent = nullptr, size_t numel = 0);
    static H3GuideSpec add_guide(
        int32_t frame_idx,
        int32_t raw_image_frames,
        int32_t raw_audio_latent_t = 0,
        const float* video_latent = nullptr,
        size_t video_numel = 0,
        const float* audio_latent = nullptr,
        size_t audio_numel = 0);
};

struct H3ResolvedKeyframe {
    int32_t raw_frame_idx = 0;
    int32_t resolved_frame_index = 0;
    double timeline_offset_t = 0.0; // FRAME_RESCALE * resolved_frame_index
    H3ResizeCropMode crop_mode = H3ResizeCropMode::Center;

    bool has_video = false;
    int32_t guide_pixel_frames = 0;
    int32_t video_latent_t = 0;
    int32_t video_latent_h = 0;
    int32_t video_latent_w = 0;
    std::vector<float> video_latent; // [1, 24, video_latent_t, video_latent_h, video_latent_w] if provided

    bool has_audio = false;
    int32_t max_audio_latent_t = 0;     // floor(target_audio_t - FRAME_RESCALE * resolved_frame_index)
    int32_t cropped_audio_latent_t = 0; // min(raw_audio_latent_t, max_audio_latent_t)
    std::vector<float> audio_latent;    // [1, 32, 2, cropped_audio_latent_t] if provided
};

int32_t frame_count_from_video_latent_t(int32_t video_latent_t, const H3LayoutConfig& cfg = {});
std::vector<int32_t> latent_pixel_frame_starts(int32_t video_latent_t, const H3LayoutConfig& cfg = {});

bool resolve_h3_keyframes_and_guides(
    int32_t target_video_latent_t,
    int32_t target_latent_h,
    int32_t target_latent_w,
    int32_t target_audio_latent_t,
    std::span<const H3GuideSpec> guides,
    std::vector<H3ResolvedKeyframe>& out_keyframes,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

struct H3KeyframeReinjectState {
    std::array<int64_t, 5> video_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_shape{1, 32, 2, 0};

    std::vector<float> video_clean_latent;    // [1, 24, T, H, W]
    std::vector<float> video_denoise_mask;    // [1, 1, T, H, W]: 0 = anchored, 1 = generated
    std::vector<float> video_token_grid_mask; // [1, 1, T, H, W]: 2x2 patch amax + ceil(m*256)/256
    std::vector<float> video_patch_row_mask;  // [T * ceil(H/2) * ceil(W/2)] if active, else empty

    std::vector<float> audio_clean_latent;    // [1, 32, 2, Ta]
    std::vector<float> audio_denoise_mask;    // [1, 1, 2, Ta]: 0 = anchored, 1 = generated
    std::vector<float> audio_token_grid_mask; // [1, 1, 2, Ta]: channel amax + ceil(m*256)/256
    std::vector<float> audio_row_mask;        // [2 * Ta] if active, else empty

    bool has_masked_video = false;
    bool has_masked_audio = false;
};

// Exact match to ComfyUI model.py::mask_row_values ([T, H, W] -> [T*(H_pad/2)*(W_pad/2)]).
// Returns false (leaving out_values empty) when all rows >= 1.0 - 1e-3 (ComfyUI returns None).
bool compute_h3_mask_row_values(
    const float* mask_thw,
    int32_t latent_t,
    int32_t mask_h,
    int32_t mask_w,
    int32_t lat_h_pad,
    int32_t lat_w_pad,
    std::vector<float>& out_values);

bool build_h3_keyframe_reinject_state(
    int32_t video_latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t audio_latent_t,
    std::span<const H3ResolvedKeyframe> keyframes,
    H3KeyframeReinjectState& out_state,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

// Per-step latent mask + replace matching ComfyUI samplers.py:650 + MiniMaxH3.scale_latent_inpaint.
bool reinject_h3_keyframe_latents_step(
    const H3KeyframeReinjectState& state,
    float sigma_v,
    float shift_v,
    float shift_a,
    const float* video_noise,
    float* io_video_x,
    const float* audio_noise,
    float* io_audio_x,
    bool audio_in_sampler_carry_space = false,
    float audio_scale = 1.0f,
    float visual_cond_timestep = VISUAL_COND_TIMESTEP,
    float audio_cond_timestep = AUDIO_COND_TIMESTEP,
    std::string* err = nullptr);

// Packed-sequence condition row assembly matching ComfyUI MiniMaxH3Model._embed_and_pack:
// out_rows[~update_mask] = cond_rows, out_rows[update_mask] = target_rows.
bool pack_h3_rows_with_cond_mask(
    const float* target_rows,
    size_t num_target_rows,
    const float* cond_rows,
    size_t num_cond_rows,
    std::span<const uint8_t> update_mask,
    int32_t feat_dim,
    std::vector<float>& out_all_rows,
    std::string* err = nullptr);

// ============================================================================
// 3. Ref2VA & H3-Image Multimodal Reference Packing & RoPE Layout
// ============================================================================

enum class H3RefPresentationKind : uint8_t {
    Picture = 0,
    Video = 1,
    Audio = 2,
};

struct H3RefImageSpec {
    int32_t width = 0;
    int32_t height = 0;
    const float* latent_data = nullptr; // Optional host F32 [1, 24, 1, th/16, tw/16]
    size_t latent_numel = 0;
};

struct H3RefVideoSpec {
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool has_soundtrack = false;
    int32_t soundtrack_audio_latent_t = 0;
    const float* video_latent_data = nullptr; // Optional host F32 [1, 24, vt, ch/16, cw/16]
    size_t video_latent_numel = 0;
    const float* audio_latent_data = nullptr; // Optional host F32 [1, 32, 2, soundtrack_audio_latent_t]
    size_t audio_latent_numel = 0;
};

struct H3RefAudioSpec {
    int32_t audio_latent_t = 0;
    const float* audio_latent_data = nullptr; // Optional host F32 [1, 32, 2, audio_latent_t]
    size_t audio_latent_numel = 0;
};

struct H3RefPresentationItem {
    H3RefPresentationKind kind = H3RefPresentationKind::Picture;
    int32_t ordinal = 1; // 1-based per modality (<Picture i>, <Video k>, <Audio j>)
    std::string tag;
    int32_t scaled_width = 0;
    int32_t scaled_height = 0;
    int32_t cropped_frames = 0;
    std::vector<double> qwen_timestamps_sec; // 2 fps timestamps for reference videos
};

enum class H3RefBlockKind : uint8_t {
    Image = 0,
    Audio = 1,
    Video = 2,
    VideoAudio = 3,
};

struct H3ResolvedRefBlock {
    H3RefBlockKind kind = H3RefBlockKind::Image;
    int32_t latent_t = 0;
    int32_t latent_h = 0;
    int32_t latent_w = 0;
    int32_t ref_audio_t = 0;
    const float* video_latent = nullptr;
    size_t video_numel = 0;
    const float* audio_latent = nullptr;
    size_t audio_numel = 0;
};

std::pair<int32_t, int32_t> compute_h3_ref_image_size(
    int32_t img_w,
    int32_t img_h,
    int32_t target_w,
    int32_t target_h,
    H3RefImageSizeMode mode,
    int32_t canvas_multiple = H3_CANVAS_MULTIPLE);

std::pair<int32_t, int32_t> compute_h3_image_edit_ref_size(
    int32_t img_w,
    int32_t img_h,
    bool for_vae = true,
    int32_t canvas_multiple = H3_CANVAS_MULTIPLE);

std::pair<int32_t, int32_t> compute_h3_ref_video_size(
    int32_t vid_w,
    int32_t vid_h,
    int32_t canvas_multiple = H3_CANVAS_MULTIPLE);

bool resolve_h3_multimodal_refs(
    int32_t target_width,
    int32_t target_height,
    int32_t target_frame_count,
    H3RefImageSizeMode ref_image_size,
    std::span<const H3RefImageSpec> ref_images,
    std::span<const H3RefVideoSpec> ref_videos,
    std::span<const H3RefAudioSpec> ref_audios,
    std::vector<H3RefPresentationItem>& out_presentation,
    std::vector<H3ResolvedRefBlock>& out_ref_blocks,
    bool include_vae_blocks = true,
    std::string* err = nullptr);

bool validate_h3_multimodal_prompt_tags(
    const std::string& prompt,
    int32_t num_pictures,
    int32_t num_videos,
    int32_t num_audios,
    std::string* err = nullptr);

double compute_h3_ref_t_span(const H3ResolvedRefBlock& blk, const H3LayoutConfig& cfg = {});

struct H3MultimodalPackedLayout {
    H3PackedLayout packed;
    std::vector<H3ComfySegmentKind> comfy_segment_kinds;
    std::vector<int32_t> img_pos;
    std::vector<uint8_t> img_update;   // 0 = cond / ref_img, 1 = target video
    std::vector<int32_t> audio_pos;
    std::vector<uint8_t> audio_update; // 0 = cond_audio / ref_audio, 1 = target audio
    double target_origin_t = 0.0;
    std::array<int32_t, 5> signature{0, 0, 0, 0, 0}; // (text_len, latent_t, lat_h_pad, lat_w_pad, audio_t)
};

// Full ComfyUI PackedLayout parity builder supporting keyframes (cond + cond_audio),
// refs (image + video + video_audio + audio), optional target audio (audio_t == 0 for H3Image),
// and target video.
bool build_h3_multimodal_packed_layout(
    int32_t text_len,
    std::span<const H3ResolvedKeyframe> keyframes,
    std::span<const H3ResolvedRefBlock> refs,
    int32_t audio_t,
    const std::array<int32_t, 3>& video_shape,
    H3MultimodalPackedLayout& out_layout,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

// Extended build_h3_packed_layout overload supporting both cond_video_shapes [Tc, Hc, Wc]
// and standalone cond_audio_lengths [Ta_cond].
bool build_h3_packed_layout(
    int32_t text_len,
    std::span<const std::array<int32_t, 3>> cond_video_shapes,
    std::span<const int32_t> cond_audio_lengths,
    int32_t audio_t,
    const std::array<int32_t, 3>& video_shape,
    H3PackedLayout& out_layout,
    const H3LayoutConfig& cfg = {},
    std::string* err = nullptr);

// ============================================================================
// 4. Unified Full-Mode Request Validation & Complete Two-Pass Plan
// ============================================================================

struct H3ControlNetRequestSpec {
    bool enabled = false;
    std::string model_patch_path;
    float strength = 1.0f;
    float start_percent = 0.0f;
    float end_percent = 1.0f;
    bool has_control_video = false;
    bool has_mask = false;
    bool has_source_video = false;
};

struct H3TwoPassSpec {
    bool enabled = false;
    int32_t stage2_width = 0;  // 0 defaults to 2 * stage1_width (e.g. 960->1920, 544->1088)
    int32_t stage2_height = 0; // 0 defaults to 2 * stage1_height
    int32_t stage2_steps = 4;
    float stage2_denoise = 0.50f;
    float stage2_cfg = 1.0f;
    float stage2_shift_v = 12.0f;
    float stage2_shift_a = 3.0f;
    int32_t stage2_dense_steps = 1;
    float stage2_spark_topk = 0.20f;
    bool stage2_reuse_kv = false; // Experimental approximate KV reuse (off by default; forced false when stage2_cfg > 1.0f)
    bool stage2_lock_audio = true;
    int64_t stage2_seed_override = -1;
    int64_t stage2_seed_offset = 0;
    std::vector<H3LoraSpec> stage2_loras; // e.g. 4-step Turbo LoRA + style LoRA
    std::string upscaler_3d_path;
    double vram_budget_mib = 32768.0;
};

enum class H3PipelineStageId : uint8_t {
    StageA_EncodeCond = 0,
    StageB1_Pass1DiT = 1,
    StageC_LatentUpscale3D = 2,
    StageB2_Pass2DiT = 3,
    StageD_DecodeMux = 4,
};

struct H3VramStagePlan {
    H3PipelineStageId stage = H3PipelineStageId::StageA_EncodeCond;
    std::string stage_name;
    std::vector<std::string> load_modules;
    std::vector<std::string> resident_modules;
    std::vector<std::string> evict_after;
    double estimated_weights_mib = 0.0;
    double estimated_activations_mib = 0.0;
    double estimated_peak_mib = 0.0;
};

struct H3TwoPassPlan {
    int32_t stage1_width = 0;
    int32_t stage1_height = 0;
    int32_t stage2_width = 0;
    int32_t stage2_height = 0;

    std::array<int64_t, 5> stage1_video_latent_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 5> stage2_video_latent_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_latent_shape{1, 32, 2, 0};

    int64_t stage1_seed = 0;
    int64_t stage2_seed = 0;
    H3SampleConfig stage1_sample_cfg{};
    H3SampleConfig stage2_sample_cfg{};
    H3CfgPlan stage1_cfg_plan{};
    H3CfgPlan stage2_cfg_plan{};

    std::vector<H3LoraSpec> stage1_loras;
    std::vector<H3LoraSpec> stage2_loras;
    bool requires_lora_refold_before_b2 = false;

    std::vector<float> stage1_sigmas_v;
    std::vector<float> stage1_sigmas_a;
    std::vector<float> stage2_sigmas_v;
    std::vector<float> stage2_sigmas_a;
    H3TimestepSchedule stage1_schedule{};
    H3TimestepSchedule stage2_schedule{};

    r9700::app::Stage2HandoffConfig handoff_cfg{};
    std::vector<H3VramStagePlan> vram_stages;
    double max_peak_vram_mib = 0.0;
};

struct H3FullModeSpec {
    H3GenerationMode mode = H3GenerationMode::T2VA;

    // Spatial & temporal canvas: width/height must be multiples of 32 when auto_align_canvas=false
    // (for H3Image, width=0 or height=0 derives from image_1 scaled size or 2048x2048).
    int32_t width = 1344;
    int32_t height = 768;
    bool auto_align_canvas = false;
    int32_t length = 124; // Auto-snaps up to 17k + 5 (5, 124, 243, 362, ...) for video modes

    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float cfg = 1.0f;
    std::string prompt;
    std::string negative_prompt;
    int32_t text_len = 128;      // Positive prompt token count for layout planning
    int32_t neg_text_len = 32;   // Negative prompt token count when cfg > 1.0

    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool reuse_kv = false; // Experimental approximate KV reuse (off by default; forced false when cfg > 1.0f)
    bool lock_audio = false;

    std::vector<H3LoraSpec> loras;

    // Optional model paths (checked against forbidden INT4/W4A8/AWQ/GPTQ redline)
    std::string dit_model_path;
    std::string qwen_model_path;
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string image_vae_path;

    // FL2VA + AddGuide inputs
    std::vector<H3GuideSpec> guides;

    // Ref2VA + H3Image reference inputs
    H3RefImageSizeMode ref_image_size = H3RefImageSizeMode::Match;
    std::vector<H3RefImageSpec> ref_images;
    std::vector<H3RefVideoSpec> ref_videos;
    std::vector<H3RefAudioSpec> ref_audios;

    // Optional Fun-ControlNet Union patch
    H3ControlNetRequestSpec controlnet{};

    // Optional Two-Pass (B1 -> C -> B2 -> D) pipeline spec
    H3TwoPassSpec twopass{};

    std::optional<H3TemporalConfig> temporal_cfg = std::nullopt;
    std::optional<H3LayoutConfig> layout_cfg = std::nullopt;
};

struct H3ValidatedModePlan {
    H3GenerationMode mode = H3GenerationMode::T2VA;
    int32_t aligned_width = 0;
    int32_t aligned_height = 0;
    H3TemporalShape temporal{};
    std::array<int64_t, 5> video_latent_shape{1, 24, 0, 0, 0};
    std::array<int64_t, 4> audio_latent_shape{1, 32, 2, 0};

    H3SampleConfig sample_cfg{};
    H3CfgPlan cfg_plan{};
    std::vector<H3LoraSpec> loras;
    std::vector<float> sigmas_v;
    std::vector<float> sigmas_a;
    H3TimestepSchedule schedule{};

    std::vector<H3ResolvedKeyframe> keyframes;
    std::vector<H3RefPresentationItem> ref_presentation;
    std::vector<H3ResolvedRefBlock> ref_blocks;

    H3MultimodalPackedLayout pos_layout{};
    std::optional<H3MultimodalPackedLayout> neg_layout = std::nullopt;

    bool controlnet_active = false;
    float controlnet_sigma_start = 0.0f;
    float controlnet_sigma_end = 0.0f;

    std::optional<H3TwoPassPlan> twopass_plan = std::nullopt;
};

bool build_h3_twopass_plan(
    const H3FullModeSpec& base_spec,
    const H3ValidatedModePlan& stage1_plan,
    H3TwoPassPlan& out_twopass,
    std::string* err = nullptr);

bool validate_h3_full_mode_spec(
    const H3FullModeSpec& spec,
    H3ValidatedModePlan& out_plan,
    std::string* err = nullptr);

// ============================================================================
// 5. Real Safetensors Weight Probing (Zero Hardcoded Dimensions)
// ============================================================================

enum class H3DitVariantKind : uint8_t {
    Ref2VA = 0,
    FL2VA = 1,
    H3Image = 2,
    GenericAV = 3,
};

const char* to_string(H3DitVariantKind kind);

struct H3DitVariantInfo {
    H3DitVariantKind kind = H3DitVariantKind::GenericAV;
    std::string variant_tag; // e.g. "minimax_h3_ref2va_int8_convrot", "minimax_h3_image_pruned_int8_convrot"
    bool has_audio_stream = false;
    bool adaln_is_pruned = false;
    bool is_int8_quantized = false;
    bool is_convrot = false;
    int32_t attn_mlp_convrot_group = 0;
    int32_t adaln_convrot_group = 0;
    bool gate_compress = false;

    int32_t num_tensors = 0;
    int32_t num_layers = 0;
    int32_t token_refiner_num_layers = 0;
    int32_t hidden_size = 0;
    int32_t num_attention_heads = 0;
    int32_t attention_head_dim = 0;
    int32_t ffn_hidden_size = 0;
    int32_t text_dim = 0;
    int32_t latents_dim = 0;
    int32_t audio_latents_dim = 0;
    int32_t video_patch_dim = 0;
    std::array<int32_t, 3> patch_size{1, 2, 2};

    int32_t timestep_input_dim = 0;
    int32_t time_embed_hidden_size = 0;
    int32_t time_embed_dim = 0;
    int32_t adaln_curve_grid = 0;
    int32_t adaln_in_dim = 0;
    int32_t adaln_out_features = 0;
    int32_t final_adaln_out_features = 0;
    int32_t rope_inv_freq_len = 0;
    int32_t rot_dim = 0;

    int32_t pdd_steps = 1;
    std::vector<double> pdd_sigmas;
    std::vector<H3GenerationMode> supported_modes;
};

struct H3FunControlNetSchema {
    int32_t num_tensors = 0;
    int32_t num_control_blocks = 0;
    std::vector<int32_t> injection_layers; // e.g. [0,10,20,30,40] (v1) or [0,5,10,15,20,25,30,35,40,45] (v2)
    bool contains_layers_0_10_20_30_40 = false;
    bool has_control_proj_in = false;
    bool first_block_has_before_proj = false;
    bool all_blocks_have_after_proj = false;
    bool use_adaln_curves = false;
    bool inpaint_post_norm = false;
    bool fc1_swiglu_swapped = false;
    DType weight_dtype = DType::BF16;

    int32_t hidden_size = 0;
    int32_t patch_dim = 0;
    int32_t control_in_dim = 0;
    int32_t num_attention_heads = 0;
    int32_t attention_head_dim = 0;
    int32_t ffn_hidden_size = 0;
    int32_t time_embed_dim = 0;
    int32_t adaln_out_features = 0;
    std::string converted_from;
};

struct H3ImageVaeSchema {
    int32_t num_tensors = 0;
    bool has_encoder = false;
    bool has_decoder = false;
    bool has_quant_conv = false;
    bool has_post_quant_conv = false;
    bool has_register_tokens = false;
    bool has_mask_token = false;
    bool is_ph3_image_vae = false;
    DType weight_dtype = DType::F16;

    int32_t in_image_channels = 0;
    int32_t encoder_base_channels = 0;
    int32_t quant_conv_channels = 0;
    int32_t latent_channels = 0;
    int32_t post_quant_spatial_dims = 0; // 2 for MiniMaxH3ImageVAE Conv2d, 3 for PH3ImageVAE Conv3d
    int32_t decoder_num_layers = 0;
    int32_t decoder_dim = 0;
    int32_t decoder_ffn_dim = 0;
    int32_t decoder_proj_out_dim = 0;
    int32_t spatial_compression = 0;
    int32_t num_register_tokens = 0;
};

bool probe_h3_dit_variant(
    const std::string& safetensors_path,
    H3DitVariantInfo& out_info,
    std::string* err = nullptr);

bool probe_h3_fun_controlnet(
    const std::string& safetensors_path,
    H3FunControlNetSchema& out_schema,
    std::string* err = nullptr);

bool probe_h3_image_vae(
    const std::string& safetensors_path,
    H3ImageVaeSchema& out_schema,
    std::string* err = nullptr);

} // namespace r9700::models::h3
