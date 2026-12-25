// preprocess_xpu.hpp — xuan-XPU ref media preprocessing + prompt tag / vision packaging
// (Intel XPU standalone pipeline, host C++20, no GPU, no DPC++).
//
// Mirrors xuan src/models/h3/h3_full_modes.* / h3_cond_builder.* / h3_controlnet_prep.* and
// ComfyUI MiniMaxH3 preprocessing / packed-layout semantics:
//
//   * ref image resize (Match / Max, ≤2048 short edge, never upscale, ×32 canvas align)
//   * ref video frame sampling (17k+5 family: 5, 124, 243, 362 …; latent t; qwen 2fps timestamps)
//   * audio preprocess (pad / trim / resample interface) for [1, 32, 2, Ta] latents
//   * prompt tag rules: <Picture i>/<Video k>/<Audio j>, @image_/@video_/@audio_,
//     order + range validation, tag↔ref count alignment
//   * Qwen vision blocks / <T.T seconds> packaging
//   * multimodal packed layout builder (H3MultimodalPackedLayout parity)
//
// Original code, Apache-2.0, derivative of xuan's preprocessing / packing design.
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU).
//
// Safety rules: independent module (xpu-preprocess/ only); no edits to existing xpu/,
// dense/p10, TE fallback; no private files/keys/personal data; all media paths caller-supplied.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <span>
#include <utility>
#include <vector>

namespace xpu_preprocess {

// ===========================================================================
// Configuration (mirrors xuan H3LayoutConfig + full-modes constants)
// ===========================================================================

enum class RefImageSizeMode : uint8_t {
    Match = 0,  // scale down to match target generation area, never upscale
    Max = 1,    // scale down to 2048px short edge, never upscale
};

struct PreprocessConfig {
    int32_t canvas_multiple = 32;
    int32_t spatial_patch = 2;
    double coord_scale = 32.0;
    double frame_rescale = 5.0 / 3.0;   // FRAME_RESCALE
    double video_fps = 24.0;
    double audio_latent_fps = 40.0;
    std::vector<int32_t> frame_per_token{1, 4, 4, 4, 4};
    int32_t audio_tracks_per_step = 2;
    int32_t min_frames = 5;
    int32_t frame_stride = 17;
    int32_t latent_tokens_per_stride = 5;
    int32_t base_latent_tokens = 2;
};

// ===========================================================================
// 2.1 Ref image resize
// ===========================================================================

// Aspect-preserving downscale (never upscale), then align each dim to canvas_multiple
// (floor = canvas_multiple).
//   Match: scale = min(1.0, sqrt((tw*th)/(iw*ih)))
//   Max:   scale = min(1.0, 2048 / short_edge(iw, ih))
std::pair<int32_t, int32_t> compute_ref_image_size(
    int32_t img_w, int32_t img_h, int32_t target_w, int32_t target_h,
    RefImageSizeMode mode, int32_t canvas_multiple = 32, std::string* err = nullptr);

// Video ref: additionally capped at 768px short edge and 768*1344 total pixels (adapt canvas).
std::pair<int32_t, int32_t> compute_ref_video_size(
    int32_t vid_w, int32_t vid_h, int32_t canvas_multiple = 32, std::string* err = nullptr);

// ===========================================================================
// 2.2 Ref video frame sampling (17k+5 family)
// ==========================================================================

struct RefVideoSample {
    int32_t sampled_frames = 0;      // cf after 17k+5 clamp
    int32_t latent_t = 0;            // 2 + 5*k (or 1 for still)
    std::vector<double> qwen_timestamps_sec;  // 0, 0.5, 1.0, ... while t < cf/24
};

// Sample raw_frame_count down to target_frame_count using the 17k+5 family,
// and emit Qwen 2-fps vision timestamps (<T.T seconds> anchors).
RefVideoSample sample_ref_video(
    int32_t raw_frame_count, int32_t target_frame_count,
    double fps = 24.0, std::string* err = nullptr);

// ===========================================================================
// 2.3 Audio preprocess (pad / trim / resample interface)
// ==========================================================================

// Audio latent shape [1, 32, 2, Ta] (channels=32, tracks=2).
// Trim: in_t > target_t -> keep first target_t.
// Pad:  in_t < target_t -> zero-pad (silence) to target_t.
// Resample: interface only (no resample library); caller supplies resampled waveform,
//           this module validates shape / pad / trim.
struct AudioPrep {
    int32_t out_t = 0;                       // Ta'
    std::vector<float> latent;               // [1, 32, 2, out_t], row-major
};

AudioPrep prep_audio_latent(
    const float* in_latent, int32_t in_t, int32_t target_t,
    std::string* err = nullptr);

// Soundtrack audio latent t for a ref video (FRAME_RESCALE = 5/3).
int32_t ref_video_soundtrack_audio_t(int32_t sampled_frames, double fps = 24.0,
                                     std::string* err = nullptr);

// ===========================================================================
// 2.5 Prompt tag parsing
// ==========================================================================

struct TagRefs {
    std::vector<int32_t> pictures;  // 1-based ordinals, deduped, sorted
    std::vector<int32_t> videos;
    std::vector<int32_t> audios;
};

// Parse <Picture i> / <Video k> / <Audio j> / @image_i / @video_k / @audio_j.
// Negative ordinals supported (count from end). Malformed / out-of-range -> err.
bool parse_prompt_tags(
    const std::string& prompt, int32_t num_pictures, int32_t num_videos,
    int32_t num_audios, TagRefs& out, std::string* err = nullptr);

// Strict validation: every tag index in [1, limit]; malformed tag -> err.
// Returns true iff prompt is consistent with the supplied ref counts.
bool validate_prompt_tags(
    const std::string& prompt, int32_t num_pictures, int32_t num_videos,
    int32_t num_audios, std::string* err = nullptr);

// ===========================================================================
// 2.4 / 2.7 Ref specs & blocks + presentation items
// ==========================================================================

struct RefImageSpec {
    int32_t width = 0;
    int32_t height = 0;
    // Optional: caller-supplied VAE-encoded latent [1, 24, 1, th/16, tw/16]
    const float* latent_data = nullptr;
    size_t latent_numel = 0;
};

struct RefVideoSpec {
    int32_t width = 0;
    int32_t height = 0;
    int32_t frame_count = 0;
    bool has_soundtrack = false;
    int32_t soundtrack_audio_latent_t = 0;
    const float* video_latent_data = nullptr;     // [1, 24, vt, ch/16, cw/16]
    size_t video_latent_numel = 0;
    const float* audio_latent_data = nullptr;     // [1, 32, 2, soundtrack_audio_latent_t]
    size_t audio_latent_numel = 0;
};

struct RefAudioSpec {
    int32_t audio_latent_t = 0;
    const float* audio_latent_data = nullptr;     // [1, 32, 2, audio_latent_t]
    size_t audio_latent_numel = 0;
};

enum class RefBlockKind : uint8_t { Image = 0, Audio = 1, Video = 2, VideoAudio = 3 };

struct RefPresentationItem {
    int32_t kind = 0;                    // 0=Picture,1=Video,2=Audio
    int32_t ordinal = 1;                 // 1-based per modality
    std::string tag;                     // "<Picture i>" / "<Video k>" / "<Audio j>"
    int32_t scaled_width = 0;
    int32_t scaled_height = 0;
    int32_t cropped_frames = 0;
    std::vector<double> qwen_timestamps_sec;  // 2 fps anchors for ref videos
};

struct ResolvedRefBlock {
    int32_t kind = 0;                    // RefBlockKind
    int32_t latent_t = 0;
    int32_t latent_h = 0;
    int32_t latent_w = 0;
    int32_t ref_audio_t = 0;
    // Latent payload pointers (caller-owned, not copied here unless noted)
    const float* video_latent = nullptr;
    size_t video_numel = 0;
    const float* audio_latent = nullptr;
    size_t audio_numel = 0;
};

// Resolve refs into presentation items + resolved blocks (xuan resolve_h3_multimodal_refs parity).
bool resolve_multimodal_refs(
    int32_t target_w, int32_t target_h, int32_t target_frame_count,
    RefImageSizeMode ref_image_size,
    std::span<const RefImageSpec> ref_images,
    std::span<const RefVideoSpec> ref_videos,
    std::span<const RefAudioSpec> ref_audios,
    std::vector<RefPresentationItem>& out_presentation,
    std::vector<ResolvedRefBlock>& out_ref_blocks,
    const PreprocessConfig& cfg = PreprocessConfig{}, std::string* err = nullptr);

// ===========================================================================
// 2.6 Packed layout builder (xuan H3MultimodalPackedLayout parity)
// ==========================================================================

struct PackedLayout {
    std::vector<double> position_ids;   // F64 [seq_len, 3]
    // segments flat: [start, stop, kind_code, sub_index] x n_segments
    std::vector<int32_t> segments;
    std::vector<int32_t> img_pos;       // row index in position_ids for each image row
    std::vector<uint8_t> img_update;    // 0 = cond/ref, 1 = target video
    std::vector<int32_t> audio_pos;
    std::vector<uint8_t> audio_update;  // 0 = cond_audio/ref_audio, 1 = target audio
    double target_origin_t = 0.0;
    int32_t text_len = 0;
    int32_t latent_t = 0;
    int32_t lat_h_pad = 0;
    int32_t lat_w_pad = 0;
    int32_t audio_t = 0;
};

// Build pos (+ optional neg) packed layout from refs + target dims.
// Layout order: Text -> refs (Picture/Video+Audio) -> AddGuide keyframes (Cond/CondAudio)
// -> target audio (update=1) -> target video (update=1).
bool build_packed_layout(
    int32_t text_len,
    std::span<const ResolvedRefBlock> refs,
    int32_t target_audio_t,
    int32_t target_video_t, int32_t target_latent_h, int32_t target_latent_w,
    PackedLayout& out_pos, std::string* err = nullptr,
    PackedLayout* out_neg = nullptr, std::string* err_neg = nullptr,
    const PreprocessConfig& cfg = PreprocessConfig{});

}  // namespace xpu_preprocess
