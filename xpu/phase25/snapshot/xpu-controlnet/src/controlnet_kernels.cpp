// controlnet_kernels.cpp — xuan-XPU ControlNet / control hint support (host C++20).
//
// Mirrors xuan src/models/h3/h3_controlnet_prep.* / h3_full_modes.* and ComfyUI
// ControlNet / control hint semantics.
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU).
//
// Safety rules: independent module (xpu-controlnet/ only); no edits to existing
// xpu/ paths; no private files/keys/personal data; device pointers only in
// kernels; weights copied once via pinned staging; single kernel launch
// <= 98,304 work-items; no weight overcommit.
#include "controlnet_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace xpu_controlnet {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

}  // namespace

// ===========================================================================
// Percent-to-sigma (mirrors xuan percent_to_h3_sigma)
// ---------------------------------------------------------------------------

float percent_to_h3_sigma(float pct, float shift) noexcept {
    if (pct <= 0.0f) return 1.0f;
    if (pct >= 1.0f) return 0.0f;
    const double t = 1.0 - static_cast<double>(pct);
    const double s = static_cast<double>(shift);
    if (s == 1.0) return static_cast<float>(t);
    return static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
}

// ---------------------------------------------------------------------------
// Compute active steps (mirrors xuan compute_controlnet_active_steps)
// ---------------------------------------------------------------------------

std::vector<uint8_t> compute_controlnet_active_steps(
    const std::vector<float>& sigmas_v,
    float shift_v,
    float start_pct,
    float end_pct,
    float strength) {
    const size_t steps = sigmas_v.size() > 1 ? (sigmas_v.size() - 1) : 0;
    std::vector<uint8_t> mask(steps, 0);
    if (steps == 0 || !(strength > 0.0f) || start_pct >= end_pct) {
        return mask;
    }
    const float start_sigma = percent_to_h3_sigma(start_pct, shift_v);
    const float end_sigma = percent_to_h3_sigma(end_pct, shift_v);
    for (size_t i = 0; i < steps; ++i) {
        float s = sigmas_v[i];
        if ((s <= start_sigma + 1e-6f) && (s >= end_sigma - 1e-6f)) {
            mask[i] = 1;
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------
// Hint video size (mirrors item 42 compute_ref_video_size)
// ---------------------------------------------------------------------------

std::pair<int32_t, int32_t> compute_hint_video_size(
    int32_t vid_w, int32_t vid_h, int32_t canvas_multiple) {
    if (vid_w <= 0 || vid_h <= 0 || canvas_multiple <= 0) {
        return {0, 0};
    }
    constexpr int32_t kBaseShortEdge = 768;
    constexpr int32_t kMaxAdaptPixels = 768 * 1344;
    double s = std::min({1.0,
                         static_cast<double>(kBaseShortEdge) /
                             std::max(1, std::min(vid_w, vid_h)),
                         std::sqrt(static_cast<double>(kMaxAdaptPixels) /
                                   std::max(1.0, 1.0 * vid_w * vid_h))});
    int32_t sw = static_cast<int32_t>(std::llround(static_cast<double>(vid_w) * s));
    int32_t sh = static_cast<int32_t>(std::llround(static_cast<double>(vid_h) * s));
    sw = std::min(sw, vid_w);
    sh = std::min(sh, vid_h);
    auto align_canvas_dim = [](int32_t d, int32_t m) {
        int32_t k = std::max<int32_t>(1, m);
        int32_t dd = std::max<int32_t>(1, d);
        return std::max(k, ((dd + k / 2) / k) * k);
    };
    return {align_canvas_dim(sw, canvas_multiple), align_canvas_dim(sh, canvas_multiple)};
}

// ===========================================================================
// ControlNetModule
// ===========================================================================

bool ControlNetModule::parse_request(const ControlHintSpec& spec,
                                     std::string* err) {
    spec_ = spec;
    parsed_ = false;

    if (spec.strength < 0.0f || spec.strength > 1.0f) {
        return fail(err, "controlnet: strength must be in [0, 1]");
    }
    if (spec.start_percent < 0.0f || spec.start_percent > 1.0f) {
        return fail(err, "controlnet: start_percent must be in [0, 1]");
    }
    if (spec.end_percent < 0.0f || spec.end_percent > 1.0f) {
        return fail(err, "controlnet: end_percent must be in [0, 1]");
    }
    if (spec.start_percent > spec.end_percent) {
        return fail(err, "controlnet: start_percent must be <= end_percent");
    }

    // Hint input presence check
    bool has_hint = !spec.hint_image_path.empty() ||
                    !spec.hint_video_path.empty() ||
                    spec.hint_latent != nullptr;
    if (!has_hint) {
        return fail(err, "controlnet: no hint image/video/latent provided");
    }

    // Inpaint mode requires mask
    if (spec.mode == ControlNetMode::Inpaint &&
        !spec.has_mask && spec.inpaint_mask_path.empty() &&
        spec.hint_mask_latent == nullptr) {
        return fail(err, "controlnet: inpaint mode requires a mask");
    }

    parsed_ = true;
    return true;
}

bool ControlNetModule::resolve_hint(const ControlHintSpec& spec,
                                     const PreprocessConfig& pcfg,
                                     ControlHintResolved& resolved,
                                     std::string* err) {
    if (!parsed_) {
        return fail(err, "controlnet: not parsed; call parse_request first");
    }
    resolved = ControlHintResolved{};
    resolved.mode = static_cast<ControlNetMode>(spec.mode);
    resolved.strength = spec.strength;
    resolved.start_sigma = percent_to_h3_sigma(spec.start_percent, 12.0f);
    resolved.end_sigma = percent_to_h3_sigma(spec.end_percent, 12.0f);
    pcfg_ = pcfg;

    // Determine hint latent shape. If caller supplied pre-encoded latent, use
    // its shape; otherwise the caller must encode via item 17/27 VAE encoder
    // and set latent_t/h/w after this call returns.
    if (spec.hint_latent != nullptr && spec.hint_latent_numel > 0) {
        // [1, 24, vt, h/16, w/16] — numel = 24 * vt * (h/16) * (w/16).
        // Caller should set latent_t/h/w after this call; here we just record
        // that a latent was provided.
        resolved.latent_t = 1;
        resolved.latent_h = 1;
        resolved.latent_w = 1;
        resolved.ref_audio_t = 0;
    } else {
        // No latent provided; caller must encode via VAE encoder and set
        // latent_t/h/w/ref_audio_t after this call returns.
        resolved.latent_t = 0;
        resolved.latent_h = 0;
        resolved.latent_w = 0;
        resolved.ref_audio_t = 0;
    }

    // For hint video, compute frame sampling (17k+5 family).
    if (!spec.hint_video_path.empty()) {
        // Caller provides raw frame count; real implementation decodes hint
        // video, gets frame count, then:
        //   cf = min(raw, max(1, target));
        //   latent_t = (cf < 5) ? 1 : (2 + 5 * ((cf - 5) / 17));
        resolved.latent_t = 1;
        resolved.ref_audio_t = spec.has_mask ? 1 : 0;
    }

    resolved.cond_segment_index = -1;  // set by inject_into_packed_layout
    return true;
}

bool ControlNetModule::build_active_schedule(
    const std::vector<float>& sigmas_v,
    float shift_v,
    const ControlHintResolved& resolved,
    std::vector<uint8_t>& active_steps,
    std::string* err) {
    active_steps = compute_controlnet_active_steps(sigmas_v, shift_v,
                                                    spec_.start_percent,
                                                    spec_.end_percent,
                                                    spec_.strength);
    return true;
}

float ControlNetModule::strength_at_step(
    int32_t step_idx, const std::vector<uint8_t>& active_steps) const {
    if (step_idx < 0 || step_idx >= static_cast<int32_t>(active_steps.size())) {
        return 0.0f;
    }
    return active_steps[step_idx] ? spec_.strength : 0.0f;
}

bool ControlNetModule::inject_into_packed_layout(
    PackedLayout& layout,
    ControlHintResolved& resolved,
    std::string* err) {
    if (resolved.cond_segment_index >= 0) {
        return fail(err, "controlnet: cond segment already injected");
    }
    if (resolved.strength <= 0.0f) {
        return true;  // control disabled, nothing to inject
    }

    int32_t p = std::max(1, 2);  // spatial_patch from item 42 PreprocessConfig
    int32_t h_pad = ((resolved.latent_h + p - 1) / p) * p;
    int32_t w_pad = ((resolved.latent_w + p - 1) / p) * p;
    int32_t h_tok = h_pad / p;
    int32_t w_tok = w_pad / p;
    int32_t n_tok = resolved.latent_t * h_tok * w_tok;
    if (n_tok <= 0) {
        return fail(err, "controlnet: hint latent produces zero tokens");
    }

    // Cursor position: after text + existing refs, at target_origin_t if set.
    double cur_t = (layout.target_origin_t > 0.0)
                       ? layout.target_origin_t
                       : static_cast<double>(layout.text_len);

    // Axis coordinates for hint latent spatial grid.
    auto make_axis = [&](int32_t dim_pad, int32_t dim_tokens,
                         double coord_scale) -> std::vector<double> {
        std::vector<double> ax(dim_tokens);
        double sq = std::sqrt(static_cast<double>(dim_pad) *
                              static_cast<double>(dim_pad));
        double r = static_cast<double>(dim_pad) / sq;
        double step = r / dim_tokens;
        double off = (1.0 - r) * 0.5;
        for (int32_t i = 0; i < dim_tokens; ++i) {
            ax[i] = (i * step + off) * coord_scale;
        }
        return ax;
    };
    double sq = std::sqrt(static_cast<double>(h_pad) * w_pad);
    auto ha = make_axis(h_pad, h_tok, pcfg_.coord_scale);
    auto wa = make_axis(w_pad, w_tok, pcfg_.coord_scale);

    int32_t s0 = static_cast<int32_t>(layout.position_ids.size() / 3);
    for (int32_t t = 0; t < resolved.latent_t; ++t) {
        double tc = cur_t + static_cast<double>(t) * pcfg_.frame_rescale;
        for (double yc : ha) {
            for (double xc : wa) {
                layout.position_ids.push_back(tc);
                layout.position_ids.push_back(yc);
                layout.position_ids.push_back(xc);
                layout.img_pos.push_back(
                    static_cast<int32_t>(layout.position_ids.size() / 3 - 1));
                layout.img_update.push_back(0);  // cond/ref, not target
            }
        }
    }

    // Segment record: [start, stop, kind_code=1(CondVideo), sub_index]
    int32_t sub_index = 0;  // control hint index (0 for first)
    layout.segments.push_back(s0);
    layout.segments.push_back(s0 + n_tok);
    layout.segments.push_back(1);   // kind_code = CondVideo
    layout.segments.push_back(sub_index);
    resolved.cond_segment_index =
        static_cast<int32_t>((layout.segments.size() / 4) - 1);

    return true;
}

void ControlNetModule::release() {
    parsed_ = false;
    spec_ = ControlHintSpec{};
    pcfg_ = PreprocessConfig{};
}

}  // namespace xpu_controlnet
