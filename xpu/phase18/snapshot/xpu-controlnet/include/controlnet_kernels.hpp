// controlnet_kernels.hpp — xuan-XPU ControlNet / control hint support (host C++20).
//
// Mirrors xuan src/models/h3/h3_controlnet_prep.* / h3_full_modes.* and ComfyUI
// ControlNet / control hint semantics:
//
//   * Control types: Depth / Canny / Pose / Tile / Inpaint (H3ControlNetMode)
//   * Control hint: image or video, control scale, timestep range (start/end
//     percent), pass2 flag, inpaint mask
//   * Control schedule: percent_to_h3_sigma + compute_controlnet_active_steps
//   * Integration: control hint latents packed as cond segments (kind=CondVideo,
//     img_update=0) into H3MultimodalPackedLayout; injected into DiT conditioning
//     via packed-segment row masking
//
// Original code, Apache-2.0, derivative of xuan's ControlNet / control hint
// design and public ComfyUI ControlNet semantics. Extends item 25
// (xpu-addguide-multiref host layout) and item 33 (pipeline skeleton).
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no
// GPU). SYCL device kernels are not required for control hint injection (control
// hints are conditioning tokens); if future work adds ControlNet model
// inference, SYCL kernels would be added here following item 54/56 patterns.
//
// Safety rules: independent module (xpu-controlnet/ only); no edits to existing
// xpu/, dense/p10, TE fallback; no private files/keys/personal data; device
// pointers only in kernels; weights copied once via pinned staging; single
// kernel launch <= 98,304 work-items; no weight overcommit.
#pragma once

#include "sycl_compat.hpp"
#include "bf16_rne.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_controlnet {

using namespace sycl;

// ---------------------------------------------------------------------------
// Control types (mirrors xuan H3ControlNetMode)
// ---------------------------------------------------------------------------

enum class ControlNetMode : uint8_t {
    Depth = 0,
    Canny = 1,
    Pose = 2,
    Tile = 3,
    Inpaint = 4,
};

inline const char* controlnet_mode_name(ControlNetMode m) {
    static constexpr const char* kNames[] = {"depth", "canny", "pose", "tile", "inpaint"};
    uint8_t i = static_cast<uint8_t>(m);
    return i < 5 ? kNames[i] : "depth";
}

// ---------------------------------------------------------------------------
// Control hint specification (mirrors xuan H3ControlNetRequestSpec)
// ---------------------------------------------------------------------------

struct ControlHintSpec {
    ControlNetMode mode = ControlNetMode::Depth;
    float strength = 1.0f;               // 0.0 = off, 1.0 = full
    float start_percent = 0.0f;          // active from this percent
    float end_percent = 1.0f;            // active to this percent
    bool pass2_enabled = false;          // active in pass 2 (two-pass mode)
    bool has_mask = false;               // inpaint mask present

    // Hint media (caller-supplied public paths or pre-encoded latents)
    std::string hint_image_path;         // public hint image path
    std::string hint_video_path;         // public hint video path
    std::string inpaint_mask_path;       // public inpaint mask path (inpaint mode)

    // Optional pre-encoded hint latent (caller-owned, not copied here)
    const float* hint_latent = nullptr;          // [1, 24, vt, h/16, w/16] f32
    size_t hint_latent_numel = 0;
    const float* hint_mask_latent = nullptr;     // [1, 1, Ta] or [1, 1, H, W] f32
    size_t hint_mask_numel = 0;
};

// ---------------------------------------------------------------------------
// Resolved control hint (output of resolve_hint)
// ---------------------------------------------------------------------------

struct ControlHintResolved {
    ControlNetMode mode = ControlNetMode::Depth;
    int32_t cond_segment_index = -1;   // index into packed layout segments
    int32_t latent_t = 0, latent_h = 0, latent_w = 0;
    int32_t ref_audio_t = 0;           // audio latent t if hint has audio
    float strength = 1.0f;
    float start_sigma = 0.0f;          // active sigma range [end, start]
    float end_sigma = 1.0f;

    // Returns true if control is active at this step (sigma within range).
    bool active_at_step(int32_t step_idx,
                        const std::vector<float>& sigmas_v) const {
        if (strength <= 0.0f) return false;
        if (step_idx < 0 || step_idx >= static_cast<int32_t>(sigmas_v.size()) - 1)
            return false;
        float s = sigmas_v[step_idx];
        return (s <= start_sigma + 1e-6f) && (s >= end_sigma - 1e-6f);
    }
};

// ---------------------------------------------------------------------------
// Preprocess config (mirrors item 42 PreprocessConfig; forward-declared)
// ---------------------------------------------------------------------------

struct PreprocessConfig {
    int32_t canvas_multiple = 32;
    int32_t spatial_patch = 2;
    double coord_scale = 32.0;
    double frame_rescale = 5.0 / 3.0;
    double video_fps = 24.0;
    double audio_latent_fps = 40.0;
    std::vector<int32_t> frame_per_token{1, 4, 4, 4, 4};
    int32_t audio_tracks_per_step = 2;
    int32_t min_frames = 5, frame_stride = 17;
    int32_t latent_tokens_per_stride = 5;
    int32_t base_latent_tokens = 2;
};

// ---------------------------------------------------------------------------
// Packed layout (mirrors item 42 PackedLayout; forward-declared)
// ---------------------------------------------------------------------------

struct PackedLayout {
    std::vector<double> position_ids;   // F64 [seq_len, 3]
    std::vector<int32_t> segments;      // flat [start,stop,kind_code,sub_index] x n
    std::vector<int32_t> img_pos;
    std::vector<uint8_t> img_update;    // 0 = cond/ref, 1 = target
    std::vector<int32_t> audio_pos;
    std::vector<uint8_t> audio_update;  // 0 = cond_audio/ref_audio, 1 = target audio
    double target_origin_t = 0.0;
    int32_t text_len = 0, latent_t = 0, lat_h_pad = 0, lat_w_pad = 0, audio_t = 0;
};

// ---------------------------------------------------------------------------
// Public API — ControlNetModule
//
// Host-callable. All methods are pure host C++20 (no GPU). queue parameters are
// accepted for future SYCL fill-in on B70 but are unused in this prototype.
// ---------------------------------------------------------------------------

class ControlNetModule {
public:
    ControlNetModule() = default;
    ~ControlNetModule() = default;
    ControlNetModule(const ControlNetModule&) = delete;
    ControlNetModule& operator=(const ControlNetModule&) = delete;

    // Parse + validate control hint request (host, no GPU).
    bool parse_request(const ControlHintSpec& spec, std::string* err = nullptr);
    bool is_parsed() const noexcept { return parsed_; }

    // Resolve hint media -> latents + cond segment. Uses item 42 preprocess
    // (resize / canvas align) and item 17/27 VAE encoder for latent encoding;
    // caller supplies device buffer for latent output.
    bool resolve_hint(const ControlHintSpec& spec,
                      const PreprocessConfig& pcfg,
                      ControlHintResolved& resolved,
                      std::string* err = nullptr);

    // Build active-step schedule from sigma schedule (host, no GPU).
    // Mirrors xuan compute_controlnet_active_steps / percent_to_h3_sigma.
    bool build_active_schedule(const std::vector<float>& sigmas_v,
                               float shift_v,
                               const ControlHintResolved& resolved,
                               std::vector<uint8_t>& active_steps,
                               std::string* err = nullptr);

    // Get control strength at a step (0.0 if inactive).
    float strength_at_step(int32_t step_idx,
                           const std::vector<uint8_t>& active_steps) const;

    // Inject control hint tokens into packed layout segments (host layout).
    // Adds a cond segment (kind=CondVideo, img_update=0) with position_ids
    // grid for the hint latent spatial/temporal shape.
    bool inject_into_packed_layout(PackedLayout& layout,
                                   ControlHintResolved& resolved,
                                   std::string* err = nullptr);

    void release();

private:
    bool parsed_ = false;
    ControlHintSpec spec_;
    PreprocessConfig pcfg_;
};

// ---------------------------------------------------------------------------
// Percent-to-sigma (mirrors xuan percent_to_h3_sigma)
// ---------------------------------------------------------------------------

float percent_to_h3_sigma(float pct, float shift) noexcept;

// ---------------------------------------------------------------------------
// Compute active steps (mirrors xuan compute_controlnet_active_steps)
// ---------------------------------------------------------------------------

std::vector<uint8_t> compute_controlnet_active_steps(
    const std::vector<float>& sigmas_v,
    float shift_v,
    float start_pct,
    float end_pct,
    float strength);

// ---------------------------------------------------------------------------
// Hint resize / canvas align (mirrors item 42 compute_ref_video_size)
// ---------------------------------------------------------------------------

std::pair<int32_t, int32_t> compute_hint_video_size(
    int32_t vid_w, int32_t vid_h, int32_t canvas_multiple = 32);

}  // namespace xpu_controlnet
