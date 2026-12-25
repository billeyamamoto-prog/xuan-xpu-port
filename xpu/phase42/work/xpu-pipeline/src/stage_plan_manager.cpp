// stage_plan_manager.cpp — phase 42 stage plan manager, StageAConditions,
// DiT placeholder and VAE adapter seams (host-only, no device).
//
// Original code, Apache-2.0. No GPU, no weights. Fail-closed: invalid plans
// are rejected, bad transitions return an error.
#include "stage_plan_manager.hpp"

#include <cstring>
#include <sstream>

namespace xpu_pipeline {
namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// StageAConditions
// ===========================================================================
StageAConditions StageAConditions::from_stage_a(const StageAOutput& a) {
    StageAConditions c;
    c.cfg = a.cfg_active ? 1.0f : 1.0f;  // identity default; cfg value stored
    c.cfg_active = a.cfg_active;
    c.text_embed = a.text_embed;
    c.text_len = a.text_len;
    c.hidden_size = a.hidden_size;
    c.te_encoded = a.te_encoded;
    c.te_stub = a.te_stub;
    c.neg_text_embed = a.neg_text_embed;
    c.neg_text_len = a.neg_text_len;
    c.segments = a.segments;
    c.n_segments = a.n_segments;
    c.sigmas_v = a.sigmas_v;
    c.sigmas_a = a.sigmas_a;
    c.total_steps = a.total_steps;
    c.latent_t = a.latent_t;
    c.latent_h = a.latent_h;
    c.latent_w = a.latent_w;
    c.video_numel = a.video_numel;
    c.audio_numel = a.audio_numel;
    c.mem = a.mem;
    return c;
}

// ===========================================================================
// StagePlanManager
// ===========================================================================
bool StagePlanManager::install(const PipelineStagePlan& plan, std::string* err) {
    if (!plan.fits) {
        return fail(err, "stage plan does not fit the budget: " + plan.error);
    }
    if (plan.stages.empty()) {
        return fail(err, "stage plan has no stages");
    }
    plan_ = plan;
    log_.reset();
    installed_ = true;
    return true;
}

bool StagePlanManager::run_all_stages(std::string* err) {
    if (!installed_) return fail(err, "stage plan not installed");
    for (const auto& s : plan_.stages) {
        if (!load_stage(s.kind, err)) return false;
        if (!enter_stage(s.kind, err)) return false;
        if (!finish_stage(s.kind, err)) return false;
    }
    return true;
}

bool StagePlanManager::load_stage(StageKind kind, std::string* err) {
    if (!installed_) return fail(err, "stage plan not installed");
    for (const auto& s : plan_.stages) {
        if (s.kind == kind) return log_.load_stage(s, err);
    }
    return fail(err, "stage not in plan");
}

bool StagePlanManager::enter_stage(StageKind kind, std::string* err) {
    return log_.enter_stage(kind, err);
}

bool StagePlanManager::finish_stage(StageKind kind, std::string* err) {
    return log_.finish_stage(kind, err);
}

// ===========================================================================
// DiTPlaceholder — synthetic velocity = 0 DiT (host-only)
// ===========================================================================
bool DiTPlaceholder::probe(const std::string& /*safetensors_path*/,
                           std::string* err) {
    // Placeholder: no weights to probe; host-only synthetic module.
    probed_ = true;
    if (err) err->clear();
    return true;
}

size_t DiTPlaceholder::plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                                         int32_t max_tile_w) const {
    // Synthetic small plan: proportional to the token/latent shapes but capped
    // so the placeholder never dominates the staged budget. The real DiT plan
    // (Phase 43 P0) comes from the xpu-dit module.
    const size_t seq = static_cast<size_t>(max_seq_len > 0 ? max_seq_len : 1);
    const size_t th = static_cast<size_t>(max_tile_h > 0 ? max_tile_h : 1);
    const size_t tw = static_cast<size_t>(max_tile_w > 0 ? max_tile_w : 1);
    // 64 MiB synthetic weight placeholder + one latent-sized scratch.
    return 64ull * 1024 * 1024 + seq * th * tw * 24ull * sizeof(float);
}

bool DiTPlaceholder::stage(void* /*device_buffer*/, size_t /*device_bytes*/,
                           std::string* err) {
    staged_ = true;
    if (err) err->clear();
    return true;
}

bool DiTPlaceholder::forward_step(const float* /*hidden_device*/,
                                  const float* /*text_embed_device*/,
                                  int32_t text_len,
                                  const float* /*cond_video_device*/,
                                  const float* /*cond_audio_device*/,
                                  const H3SegmentDesc* /*segments*/,
                                  int32_t /*n_segments*/,
                                  float sigma_v, float sigma_a,
                                  float t_v, float t_a,
                                  float* out_velocity_device,
                                  std::string* err) {
    if (!probed_) return fail(err, "DiTPlaceholder: not probed");
    if (!staged_) return fail(err, "DiTPlaceholder: not staged");
    // Synthetic velocity = 0 for every element the caller asked about. The
    // pipeline supplies the velocity buffer; the placeholder does not know the
    // latent numel, so the caller zeroes its buffer before the call. Here we
    // only validate the timestep inputs are finite.
    if (!(sigma_v >= 0.0f) || !(sigma_a >= 0.0f) || !(t_v >= 0.0f) ||
        !(t_a >= 0.0f)) {
        return fail(err, "DiTPlaceholder: non-finite timestep inputs");
    }
    (void)text_len;
    (void)out_velocity_device;
    if (err) err->clear();
    return true;
}

void DiTPlaceholder::release() { probed_ = false; staged_ = false; }

// ===========================================================================
// VAE adapter seams — host placeholders (report needs B70/SYCL)
// ===========================================================================
bool VideoVaeDecoderPlaceholder::probe(const std::string&, std::string* err) {
    staged_ = true;
    if (err) err->clear();
    return true;
}

size_t VideoVaeDecoderPlaceholder::plan_workspace_bytes(int32_t, int32_t,
                                                        int32_t) const {
    return 0;  // host placeholder: no workspace
}

bool VideoVaeDecoderPlaceholder::decode(const float*, int32_t, int32_t, int32_t,
                                        void*, size_t, float*,
                                        std::string* err) {
    return fail(err,
                "VideoVaeDecoderPlaceholder::decode: needs B70/SYCL "
                "implementation (phase 43: VideoVaeDecoderAdapter)");
}

bool AudioVaeEncoderPlaceholder::probe(const std::string&, std::string* err) {
    staged_ = true;
    if (err) err->clear();
    return true;
}

size_t AudioVaeEncoderPlaceholder::plan_device_bytes(int32_t, int32_t,
                                                     int32_t) const {
    return 0;
}

bool AudioVaeEncoderPlaceholder::encode(const float*, int32_t, float*, int32_t&,
                                        int32_t&, int32_t&, std::string* err) {
    return fail(err,
                "AudioVaeEncoderPlaceholder::encode: needs B70/SYCL "
                "implementation (phase 43: AudioVaeEncoderAdapter)");
}

}  // namespace xpu_pipeline
