// dit_adapter.cpp — phase 43: RealDiTAdapter + backend seam implementation.
//
// Host C++20 only, no GPU, no weights.  See dit_adapter.hpp for the design.
// Original code, Apache-2.0.
#include "dit_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace xpu_pipeline {
namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline bool finite_nonneg(float v) { return std::isfinite(v) && v >= 0.0f; }

}  // namespace

// ===========================================================================
// RealDiTAdapter
// ===========================================================================
bool RealDiTAdapter::probe(const std::string& safetensors_path,
                           std::string* err) {
    if (!backend_) {
        return fail(err, "RealDiTAdapter: no backend (needs B70/SYCL device "
                        "backend or a CPU reference backend)");
    }
    if (!backend_->probe(safetensors_path, err)) return false;
    probed_ = true;
    hidden_size_ = backend_->hidden_size();
    if (err) err->clear();
    return true;
}

size_t RealDiTAdapter::plan_device_bytes(int32_t max_seq_len,
                                         int32_t max_tile_h,
                                         int32_t max_tile_w) const {
    if (!backend_) return 0;
    return backend_->plan_device_bytes(max_seq_len, max_tile_h, max_tile_w);
}

bool RealDiTAdapter::stage(void* device_buffer, size_t device_bytes,
                           std::string* err) {
    if (!backend_) return fail(err, "RealDiTAdapter: no backend");
    if (!probed_) return fail(err, "RealDiTAdapter: not probed");
    if (!backend_->stage(device_buffer, device_bytes, err)) return false;
    staged_ = true;
    if (err) err->clear();
    return true;
}

bool RealDiTAdapter::run_backend(const DiTForwardArgs& args, std::string* err) {
    if (!probed_) return fail(err, "RealDiTAdapter: not probed");
    if (!staged_) return fail(err, "RealDiTAdapter: not staged");
    if (!args.hidden || args.hidden_numel == 0) {
        return fail(err, "RealDiTAdapter: empty latent hidden state");
    }
    if (!args.out_velocity || args.out_velocity_numel == 0) {
        return fail(err, "RealDiTAdapter: empty velocity output buffer");
    }
    if (!finite_nonneg(args.sigma_v) || !finite_nonneg(args.sigma_a) ||
        !finite_nonneg(args.t_v) || !finite_nonneg(args.t_a)) {
        return fail(err, "RealDiTAdapter: non-finite/negative timestep input");
    }
    if (args.text_len < 0) {
        return fail(err, "RealDiTAdapter: negative text_len");
    }
    return backend_->forward(args, err);
}

bool RealDiTAdapter::forward_step(const float* hidden_device,
                                  const float* text_embed_device,
                                  int32_t text_len,
                                  const float* cond_video_device,
                                  const float* cond_audio_device,
                                  const H3SegmentDesc* segments,
                                  int32_t n_segments,
                                  float sigma_v, float sigma_a,
                                  float t_v, float t_a,
                                  float* out_velocity_device,
                                  std::string* err) {
    DiTForwardArgs args;
    args.hidden = hidden_device;
    // The IDiT contract does not carry numel: derive from the geometry the
    // adapter learned via configure_geometry() (or default 0 => backend uses
    // its own numel).  Use the stored latent geometry when set.
    args.latent_t = latent_t_;
    args.latent_h = latent_h_;
    args.latent_w = latent_w_;
    args.text_embed = text_embed_device;
    args.text_len = text_len;
    args.hidden_size = hidden_size_;
    args.cond_video = cond_video_device;
    args.cond_audio = cond_audio_device;
    args.segments = segments;
    args.n_segments = n_segments;
    args.sigma_v = sigma_v;
    args.sigma_a = sigma_a;
    args.t_v = t_v;
    args.t_a = t_a;
    args.out_velocity = out_velocity_device;
    // out_velocity_numel: the caller (pipeline) knows the latent numel; when
    // it is not set we treat the same numel as the hidden state (the DiT
    // velocity has the same layout as the latent).  The pipeline sets it via
    // set_latent_geometry()/set_hidden_numel().
    args.out_velocity_numel = hidden_numel_;
    args.hidden_numel = hidden_numel_;
    bool ok = run_backend(args, err);
    if (ok) {
        last_args_ = args;
        ++forward_calls_;
    }
    return ok;
}

bool RealDiTAdapter::forward_step_cfg(const float* hidden_device,
                                      const float* text_embed_device,
                                      int32_t text_len,
                                      const float* neg_text_embed_device,
                                      int32_t neg_text_len,
                                      float cfg_scale, bool lock_audio,
                                      const float* cond_video_device,
                                      const float* cond_audio_device,
                                      const H3SegmentDesc* segments,
                                      int32_t n_segments,
                                      float sigma_v, float sigma_a,
                                      float t_v, float t_a,
                                      float* out_velocity_device,
                                      std::string* err) {
    if (!probed_) return fail(err, "RealDiTAdapter: not probed");
    if (!staged_) return fail(err, "RealDiTAdapter: not staged");
    if (!(cfg_scale >= 1.0f)) {
        return fail(err, "RealDiTAdapter: cfg_scale must be >= 1.0");
    }
    const bool cfg_on = cfg_scale > 1.0f && neg_text_embed_device != nullptr &&
                        neg_text_len > 0;
    if (!cfg_on) {
        // Identity: single positive branch.  Still propagate lock_audio via
        // the backend args.
        DiTForwardArgs args;
        args.hidden = hidden_device;
        args.hidden_numel = hidden_numel_;
        args.text_embed = text_embed_device;
        args.text_len = text_len;
        args.hidden_size = hidden_size_;
        args.cond_video = cond_video_device;
        args.cond_audio = cond_audio_device;
        args.segments = segments;
        args.n_segments = n_segments;
        args.sigma_v = sigma_v;
        args.sigma_a = sigma_a;
        args.t_v = t_v;
        args.t_a = t_a;
        args.out_velocity = out_velocity_device;
        args.out_velocity_numel = hidden_numel_;
        args.cfg_scale = cfg_scale;
        args.lock_audio = lock_audio;
        args.latent_t = latent_t_;
        args.latent_h = latent_h_;
        args.latent_w = latent_w_;
        bool ok = run_backend(args, err);
        if (ok) {
            last_args_ = args;
            ++forward_calls_;
        }
        return ok;
    }
    // CFG: run positive (cond) and negative (uncond) branches and blend
    //   v = v_pos + cfg_scale * (v_pos - v_neg)
    // The negative branch uses the negative text embedding and otherwise the
    // same latent/timesteps.  lock_audio => audio velocity uses the negative
    // (unconditional) branch selection semantics: the audio rows are taken
    // from the conditional branch while video blends (the Stage A contract:
    // lock_audio keeps audio anchored to the condition) — represented here by
    // blending all rows and letting the backend's lock_audio handling decide.
    const size_t n = hidden_numel_;
    if (n == 0) return fail(err, "RealDiTAdapter: hidden_numel not set for CFG");
    std::vector<float> v_pos(n, 0.0f), v_neg(n, 0.0f);
    DiTForwardArgs pos;
    pos.hidden = hidden_device;
    pos.hidden_numel = n;
    pos.text_embed = text_embed_device;
    pos.text_len = text_len;
    pos.hidden_size = hidden_size_;
    pos.cond_video = cond_video_device;
    pos.cond_audio = cond_audio_device;
    pos.segments = segments;
    pos.n_segments = n_segments;
    pos.sigma_v = sigma_v;
    pos.sigma_a = sigma_a;
    pos.t_v = t_v;
    pos.t_a = t_a;
    pos.out_velocity = v_pos.data();
    pos.out_velocity_numel = n;
    pos.cfg_scale = 1.0f;
    pos.lock_audio = lock_audio;
    pos.latent_t = latent_t_;
    pos.latent_h = latent_h_;
    pos.latent_w = latent_w_;
    if (!run_backend(pos, err)) return false;
    ++forward_calls_;

    DiTForwardArgs neg = pos;
    neg.text_embed = neg_text_embed_device;
    neg.text_len = neg_text_len;
    neg.out_velocity = v_neg.data();
    neg.cfg_scale = cfg_scale;
    if (!run_backend(neg, err)) return false;
    ++forward_calls_;
    ++neg_calls_;

    if (!out_velocity_device) {
        return fail(err, "RealDiTAdapter: null out_velocity_device for CFG");
    }
    for (size_t i = 0; i < n; ++i) {
        out_velocity_device[i] =
            v_pos[i] + cfg_scale * (v_pos[i] - v_neg[i]);
    }
    last_args_ = pos;
    if (err) err->clear();
    return true;
}

int32_t RealDiTAdapter::hidden_size() const { return hidden_size_; }
bool RealDiTAdapter::is_staged() const { return staged_; }
void RealDiTAdapter::release() {
    if (backend_) backend_->release();
    probed_ = false;
    staged_ = false;
}

// ===========================================================================
// CpuReferenceDiTBackend
// ===========================================================================
bool CpuReferenceDiTBackend::probe(const std::string& safetensors_path,
                                   std::string* err) {
    if (cfg_.require_probe && safetensors_path.empty()) {
        return fail(err, "CpuReferenceDiTBackend: empty safetensors path");
    }
    probed_ = true;
    if (err) err->clear();
    return true;
}

size_t CpuReferenceDiTBackend::plan_device_bytes(int32_t max_seq_len,
                                                 int32_t max_tile_h,
                                                 int32_t max_tile_w) const {
    (void)max_seq_len;
    (void)max_tile_h;
    (void)max_tile_w;
    return cfg_.plan_bytes;
}

bool CpuReferenceDiTBackend::stage(void* device_buffer, size_t device_bytes,
                                   std::string* err) {
    if (!probed_) return fail(err, "CpuReferenceDiTBackend: not probed");
    // Host stub: device_buffer is host-accessible; must be big enough for the
    // plan.  A null buffer is allowed only when the caller does not stage
    // memory (host test path) — the CPU backend does not dereference it.
    if (device_buffer == nullptr && device_bytes != 0) {
        return fail(err, "CpuReferenceDiTBackend: null device buffer");
    }
    staged_ = true;
    if (err) err->clear();
    return true;
}

bool CpuReferenceDiTBackend::forward(const DiTForwardArgs& args,
                                     std::string* err) {
    if (!probed_) return fail(err, "CpuReferenceDiTBackend: not probed");
    if (!staged_) return fail(err, "CpuReferenceDiTBackend: not staged");
    if (!args.hidden || !args.out_velocity || args.hidden_numel == 0) {
        return fail(err, "CpuReferenceDiTBackend: empty hidden/velocity");
    }
    if (args.text_len > 0 && args.text_embed == nullptr) {
        return fail(err, "CpuReferenceDiTBackend: text_len>0 but text_embed "
                        "is null");
    }
    const size_t n = args.hidden_numel;
    const size_t hs = static_cast<size_t>(cfg_.hidden_size > 0
                                              ? cfg_.hidden_size : 1);
    // Deterministic per-element velocity: a * hidden[i] + timestep term +
    // text_gain * text_embed[i % (text_len*hidden)].
    for (size_t i = 0; i < n; ++i) {
        double v = cfg_.weight_a * static_cast<double>(args.hidden[i]);
        // timestep mixing (small, deterministic)
        v += 0.05 * static_cast<double>(args.t_v) +
             0.05 * static_cast<double>(args.t_a);
        if (args.text_len > 0 && args.text_embed) {
            const size_t ti = i % (static_cast<size_t>(args.text_len) * hs);
            v += cfg_.text_gain * static_cast<double>(args.text_embed[ti]);
        }
        args.out_velocity[i] = static_cast<float>(v);
    }
    last_args_ = args;
    ++forward_calls_;
    // The unconditional/negative branch is sent with cfg_scale > 1.0 by
    // RealDiTAdapter::forward_step_cfg (the positive branch uses 1.0).
    if (args.cfg_scale > 1.0f) ++neg_calls_;
    if (err) err->clear();
    return true;
}

// ===========================================================================
// P6DiTBackend — device backend (not built on the host; declaration only)
// ===========================================================================
// The real p6/phase13 DiT is extern "C" device code requiring icpx -fsycl and
// oneDNN on B70 (xpu/phase6/p6_dit.cpp, xpu/phase13/p13b_dit.cpp).  This host
// build keeps the seam declaration and the mapping notes (see header).  The
// device implementation is Phase 44 work: call p6_open(ckpt, 50, 1) in
// probe/stage, p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward in
// forward(), two forward calls for CFG (see RealDiTAdapter::forward_step_cfg),
// and p6_close in release().
P6DiTBackend::P6DiTBackend() = default;
P6DiTBackend::~P6DiTBackend() = default;

bool P6DiTBackend::probe(const std::string& /*safetensors_path*/,
                         std::string* err) {
    return fail(err, "P6DiTBackend: needs B70/SYCL device backend "
                    "(xpu/phase6/p6_dit.cpp extern \"C\" API; icpx -fsycl + "
                    "oneDNN) — host build only declares the seam");
}
size_t P6DiTBackend::plan_device_bytes(int32_t, int32_t, int32_t) const {
    return 0;
}
bool P6DiTBackend::stage(void*, size_t, std::string* err) {
    return fail(err, "P6DiTBackend: needs B70/SYCL device backend");
}
bool P6DiTBackend::forward(const DiTForwardArgs&, std::string* err) {
    return fail(err, "P6DiTBackend: needs B70/SYCL device backend");
}
bool P6DiTBackend::is_staged() const { return false; }
void P6DiTBackend::release() {}

}  // namespace xpu_pipeline
