// dit_adapter.cpp — phase 43: RealDiTAdapter + backend seam implementation.
//
// Host C++20 only, no GPU, no weights.  See dit_adapter.hpp for the design.
// Original code, Apache-2.0.
#include "dit_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// phase 45: CFG-aware step with the audio velocity out.  The positive and
// negative branches are identical to forward_step_cfg (same DiTForwardArgs,
// same two backend calls); the backend writes the video velocity into the
// branch buffers and, when the backend supports the audio out
// (args.out_audio_velocity), the audio velocity into the audio branch
// buffers.  Blend: video v = v_pos + cfg*(v_pos - v_neg); audio is anchored to
// the positive branch when lock_audio (v_a = v_pos_a), otherwise the same CFG
// blend on audio rows.  cfg_scale == 1 / no neg embed => single positive
// branch; the audio out is copied from the positive branch.
bool RealDiTAdapter::forward_step_cfg_audio(
    const float* hidden_device, const float* text_embed_device,
    int32_t text_len, const float* neg_text_embed_device,
    int32_t neg_text_len, float cfg_scale, bool lock_audio,
    const float* cond_video_device, const float* cond_audio_device,
    const H3SegmentDesc* segments, int32_t n_segments,
    float sigma_v, float sigma_a, float t_v, float t_a,
    float* out_velocity_device, float* out_audio_velocity_device,
    std::string* err) {
    if (!probed_) return fail(err, "RealDiTAdapter: not probed");
    if (!staged_) return fail(err, "RealDiTAdapter: not staged");
    if (!(cfg_scale >= 1.0f))
        return fail(err, "RealDiTAdapter: cfg_scale must be >= 1.0");
    if (!out_audio_velocity_device || audio_numel_ == 0) {
        // No audio geometry / out: identical to the video-only CFG step.
        return forward_step_cfg(hidden_device, text_embed_device, text_len,
                                neg_text_embed_device, neg_text_len,
                                cfg_scale, lock_audio,
                                cond_video_device, cond_audio_device,
                                segments, n_segments, sigma_v, sigma_a, t_v,
                                t_a, out_velocity_device, err);
    }
    const size_t n = hidden_numel_;
    if (n == 0) return fail(err, "RealDiTAdapter: hidden_numel not set for CFG");
    const size_t an = audio_numel_;
    const bool cfg_on = cfg_scale > 1.0f && neg_text_embed_device != nullptr &&
                        neg_text_len > 0;

    auto make_args = [&](const float* text_embed, int32_t tlen,
                         std::vector<float>& vbuf,
                         std::vector<float>& abuf) -> DiTForwardArgs {
        DiTForwardArgs a;
        a.hidden = hidden_device;
        a.hidden_numel = n;
        a.text_embed = text_embed;
        a.text_len = tlen;
        a.hidden_size = hidden_size_;
        a.cond_video = cond_video_device;
        a.cond_audio = cond_audio_device;
        a.segments = segments;
        a.n_segments = n_segments;
        a.sigma_v = sigma_v;
        a.sigma_a = sigma_a;
        a.t_v = t_v;
        a.t_a = t_a;
        a.out_velocity = vbuf.data();
        a.out_velocity_numel = n;
        // phase 45: the seam's hidden buffer is video-only (video_numel =
        // hidden_numel_); the audio latent is a separate stream whose length is
        // audio_numel_.  The backend's audio fill reads the hidden buffer's
        // tail [hidden_numel - audio_numel, hidden_numel) for the audio latent
        // when hidden_numel >= audio_numel; when the caller's hidden buffer is
        // video-only we pass audio_numel = 0 so the backend uses its own
        // audio-velocity model (the CPU reference fills the out regardless;
        // the P6 runtime reads the audio rows from the audio buffer).
        a.out_audio_velocity = abuf.data();
        a.out_audio_velocity_numel = an;
        a.audio_numel = (n >= an) ? an : 0;
        a.latent_t = latent_t_;
        a.latent_h = latent_h_;
        a.latent_w = latent_w_;
        a.audio_t = audio_t_;
        a.cfg_scale = 1.0f;
        a.lock_audio = lock_audio;
        return a;
    };

    std::vector<float> v_pos(n, 0.0f), a_pos(an, 0.0f);
    DiTForwardArgs pos = make_args(text_embed_device, text_len, v_pos, a_pos);
    if (!run_backend(pos, err)) return false;
    ++forward_calls_;
    if (!cfg_on) {
        if (out_velocity_device) std::memcpy(out_velocity_device, v_pos.data(),
                                             n * sizeof(float));
        std::memcpy(out_audio_velocity_device, a_pos.data(), an * sizeof(float));
        last_args_ = pos;
        if (err) err->clear();
        return true;
    }
    std::vector<float> v_neg(n, 0.0f), a_neg(an, 0.0f);
    DiTForwardArgs neg = make_args(neg_text_embed_device, neg_text_len, v_neg,
                                   a_neg);
    neg.cfg_scale = cfg_scale;
    if (!run_backend(neg, err)) return false;
    ++forward_calls_;
    ++neg_calls_;
    if (!out_velocity_device)
        return fail(err, "RealDiTAdapter: null out_velocity_device for CFG");
    for (size_t i = 0; i < n; ++i)
        out_velocity_device[i] = v_pos[i] + cfg_scale * (v_pos[i] - v_neg[i]);
    if (lock_audio) {
        // lock_audio: audio anchored to the positive branch (Stage A contract)
        std::memcpy(out_audio_velocity_device, a_pos.data(), an * sizeof(float));
    } else {
        for (size_t i = 0; i < an; ++i)
            out_audio_velocity_device[i] =
                a_pos[i] + cfg_scale * (a_pos[i] - a_neg[i]);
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
    // phase 45: audio velocity out (same deterministic model on the audio
    // stream).  The audio latent sits at the tail of hidden when the caller
    // supplies the combined buffer (hidden_numel >= audio_numel > 0); when the
    // seam's hidden buffer is video-only (pipeline path), the audio model is
    // evaluated on the audio out indices (same size numel) as a deterministic
    // reference: a * (hidden tail if audio rows are present else 0) +
    // timestep term + text gain.  Filled whenever the caller supplies the
    // audio out (audio_numel == 0 means "video-only hidden").
    if (args.out_audio_velocity && args.out_audio_velocity_numel > 0 &&
        args.hidden) {
        const size_t an = args.out_audio_velocity_numel < args.audio_numel
                              ? args.out_audio_velocity_numel
                              : args.audio_numel;
        const size_t an_out = an > 0 ? an : args.out_audio_velocity_numel;
        const bool have_tail = args.audio_numel > 0 &&
                               args.hidden_numel >= args.audio_numel;
        const size_t base = have_tail ? args.hidden_numel - args.audio_numel
                                      : 0;
        for (size_t i = 0; i < an_out; ++i) {
            double v = 0.0;
            if (have_tail) {
                v = cfg_.weight_a *
                    static_cast<double>(args.hidden[base + i]);
            } else if (args.hidden_numel > 0) {
                v = cfg_.weight_a * static_cast<double>(
                        args.hidden[i % args.hidden_numel]);
            }
            v += 0.05 * static_cast<double>(args.t_v) +
                 0.05 * static_cast<double>(args.t_a);
            if (args.text_len > 0 && args.text_embed) {
                const size_t ti = i % (static_cast<size_t>(args.text_len) * hs);
                v += cfg_.text_gain * static_cast<double>(args.text_embed[ti]);
            }
            args.out_audio_velocity[i] = static_cast<float>(v);
        }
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
// P6DiTBackend — phase 45: real implementation seam over the validated DiT
// ===========================================================================
//
// The real workload is the existing validated device library
//   xpu/phase6/p6_dit.cpp   (p6_open/p6_reset/p6_upload/p6_embed_batch/
//                            p6_text_rope/p6_forward/p6_close; dense path)
//   xpu/phase13/p13b_dit.cpp (p13b_open/p13b_forward_fp/p13b_close; fp path)
// It is device-only (icpx -fsycl + oneDNN + B70) and is reached through the
// POD vtable P6DiTRuntime (declared in dit_adapter.hpp).  On the host build
// p6dit_runtime() is the weak nullptr => every method fails closed with the
// same "needs B70/SYCL device backend" message as phase 43.  On the B70 SYCL
// build the runtime is provided by xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp
// (links libp6dit.so = libp6dit sources compiled with -DXPU_DIT_BACKEND_P6).
//
// Mapping (see XPU_DIT_MAPPING.md):
//   DiTForwardArgs.hidden        -> patchify rows -> p6_embed_batch(kind 0/1)
//   DiTForwardArgs.text_embed    -> condition rows -> p6_embed_batch(kind 2)
//   segments (H3SegmentDesc)     -> P6DiTSegment (mod_row = t_row*3 + tag)
//   sigma_v/sigma_a/t_v/t_a      -> unique-t table (tvals) -> p6_upload
//   latent geometry              -> RoPE position grid (cos/sin) -> p6_upload
//   forward()                    -> p6_forward (or p13b_forward_fp)
//   out_velocity                 -> video velocity rows only (video_numel);
//                                   audio velocity out is a later-phase item
//                                   (pipeline passes video buffers)
// CFG is done by RealDiTAdapter::forward_step_cfg (two forward() calls and
// the blend); lock_audio is forwarded in DiTForwardArgs and honoured by the
// pipeline sampler.  reuse_kv is carried but not consumed by p6 (no KV cache).
struct P6DiTBackend::Impl {
    const P6DiTRuntime* rt = nullptr;
    bool probed = false, staged = false, opened = false;
    std::string ckpt;
    int nlayers = 50;
    int probe_seq = 0;
    int calls = 0;
    int last_S = 0, last_M = 0;
    int last_forward_calls = 0;
    void* open_user = nullptr;
    std::string last_embed;   // fingerprint for host tests (not device data)
    // phase 46 (item 132): RoPE (checkpoint rope.inv_freq [16] f32 + tables),
    // audio latent frames fallback, cond-row geometry and the last-forward
    // diagnostics.
    bool have_inv_freq = false;
    float inv_freq[16] = {0};
    int32_t audio_frames_hint = 0;
    int32_t last_cond_video_rows = 0, last_cond_audio_rows = 0;
    std::vector<float> last_cosf, last_sinf;          // [S,48]
    std::vector<float> last_tcosf, last_tsinf;        // [text_len,48]
    bool text_rope_uploaded = false;
};

P6DiTBackend::P6DiTBackend(const P6DiTRuntime* runtime)
    : impl_(new Impl()) {
    if (runtime) {
        impl_->rt = runtime;
    } else if (&p6dit_runtime && p6dit_runtime) {
        impl_->rt = p6dit_runtime();
    }
}
P6DiTBackend::~P6DiTBackend() {
    if (impl_) {
        if (impl_->opened && impl_->rt && impl_->rt->close)
            impl_->rt->close(impl_->open_user);
        delete impl_;
        impl_ = nullptr;
    }
}

void P6DiTBackend::set_runtime(const P6DiTRuntime* rt) {
    if (!impl_) impl_ = new Impl();
    impl_->rt = rt;
    impl_->probed = impl_->staged = impl_->opened = false;
    impl_->open_user = nullptr;
}
const P6DiTRuntime* P6DiTBackend::runtime() const {
    return impl_ ? impl_->rt : nullptr;
}
void* P6DiTBackend::runtime_user() const {
    return (impl_ && impl_->opened) ? impl_->open_user : nullptr;
}
bool P6DiTBackend::has_runtime() const { return impl_ && impl_->rt != nullptr; }
int P6DiTBackend::nlayers() const { return impl_ ? impl_->nlayers : 0; }
int P6DiTBackend::runtime_calls() const { return impl_ ? impl_->calls : 0; }

bool P6DiTBackend::set_rope_inv_freq(const float* inv_freq16) {
    if (!impl_) impl_ = new Impl();
    if (!inv_freq16) { impl_->have_inv_freq = false; return false; }
    bool ok = true;
    for (int32_t i = 0; i < kP6RoPEHalf; ++i) {
        impl_->inv_freq[i] = inv_freq16[i];
        if (!std::isfinite(inv_freq16[i])) ok = false;
    }
    impl_->have_inv_freq = ok;
    return ok;
}
bool P6DiTBackend::rope_inv_freq_ok() const {
    return impl_ && impl_->have_inv_freq;
}
void P6DiTBackend::set_audio_frames(int32_t audio_t) {
    if (!impl_) impl_ = new Impl();
    impl_->audio_frames_hint = audio_t > 0 ? audio_t : 0;
}
const std::vector<float>& P6DiTBackend::last_rope_cos() const {
    static const std::vector<float> kEmpty;
    return impl_ ? impl_->last_cosf : kEmpty;
}
const std::vector<float>& P6DiTBackend::last_rope_sin() const {
    static const std::vector<float> kEmpty;
    return impl_ ? impl_->last_sinf : kEmpty;
}
const std::vector<float>& P6DiTBackend::last_text_rope_cos() const {
    static const std::vector<float> kEmpty;
    return impl_ ? impl_->last_tcosf : kEmpty;
}
const std::vector<float>& P6DiTBackend::last_text_rope_sin() const {
    static const std::vector<float> kEmpty;
    return impl_ ? impl_->last_tsinf : kEmpty;
}
bool P6DiTBackend::last_text_rope_uploaded() const {
    return impl_ && impl_->text_rope_uploaded;
}

// phase 46: cond-row geometry helper.  The caller's segments (if any) are the
// source of truth for the packed layout; cond rows are the H3SegmentKind::
// CondVideo (tag 0, label max(t_v,0.999)) and RefAudio (tag 2, label
// max(t_a,1.0)) segments.  The seam's hidden buffer carries the video latent
// [24,T,h,w] followed by the audio latent tail [32,2,T_a] (T_a = audio_rows/2);
// the cond latents are the optional `cond_video` / `cond_audio` pointers, laid
// out like the target latents (video latent C-major, audio latent [32,2,T]).
// This helper validates the segment table against the seam geometry and
// returns the row ranges of the cond segments (in packed row order).
struct P6CondRows {
    int32_t n_cond_video = 0, n_cond_audio = 0;
    int32_t cond_video_start = 0, cond_video_stop = 0;   // first CondVideo run
    int32_t cond_audio_start = 0, cond_audio_stop = 0;   // first RefAudio run
    int32_t cond_total = 0;
};
static bool p6_cond_rows_from_segments(const DiTForwardArgs& args,
                                       int32_t text_len, int32_t audio_rows,
                                       int32_t video_rows, P6CondRows* out,
                                       std::string* err) {
    *out = P6CondRows{};
    if (args.n_segments <= 0 || !args.segments) return true;
    const int32_t base_rows = text_len + audio_rows + video_rows;
    // The segment table describes the full packed layout [text | cond | audio
    // | video]: it must be a contiguous partition of [0, S) where S is the sum
    // of the segment lengths; cond rows are the CondVideo/RefAudio segments
    // (validated p6_layout SEG_TAG: cond -> tag 0, cond_audio/ref_audio -> 2).
    int32_t covered = 0;
    for (int32_t i = 0; i < args.n_segments; ++i) {
        const H3SegmentDesc& sd = args.segments[i];
        if (sd.start < 0 || sd.stop < sd.start || sd.start != covered) {
            if (err) *err = "P6DiTBackend: segment table is not a contiguous "
                            "partition ([text|cond|audio|video])";
            return false;
        }
        const auto k = static_cast<H3SegmentKind>(sd.kind_code);
        if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefImage ||
            k == H3SegmentKind::RefVideo) {
            int32_t vrows = sd.stop - sd.start;
            if (k == H3SegmentKind::RefVideo) {
                // RefVideo = [ref audio rows (2*rt, rt = sub_index)] then
                // ref video rows (whole frame blocks).  The video rows are
                // the cond_video rows; the audio rows are cond_audio rows.
                const int32_t rt = sd.sub_index > 0 ? sd.sub_index : 0;
                const int32_t arows = rt * 2;
                if (vrows < arows) {
                    if (err) *err = "P6DiTBackend: RefVideo rows shorter than "
                                    "its audio rows";
                    return false;
                }
                if (arows > 0) {
                    if (out->n_cond_audio == 0) {
                        out->cond_audio_start = sd.start;
                        out->cond_audio_stop = sd.start + arows;
                    }
                    out->n_cond_audio += arows;
                }
                vrows -= arows;
            }
            if (out->n_cond_video == 0) {
                out->cond_video_start = sd.start;
                out->cond_video_stop = sd.start + vrows;
            }
            out->n_cond_video += vrows;
        } else if (k == H3SegmentKind::RefAudio || k == H3SegmentKind::CondAudio) {
            if (out->n_cond_audio == 0) {
                out->cond_audio_start = sd.start;
                out->cond_audio_stop = sd.stop;
            }
            out->n_cond_audio += sd.stop - sd.start;
            // an audio-only cond layout (CondAudio without CondVideo) still
            // starts the cond rows at the first cond row.
            if (out->cond_video_start == 0 && out->n_cond_video == 0)
                out->cond_video_start = sd.start;
        }
        covered = sd.stop;
    }
    out->cond_total = out->n_cond_video + out->n_cond_audio;
    if (covered != base_rows + out->cond_total) {
        if (err) *err = "P6DiTBackend: segments do not cover S rows";
        return false;
    }
    return true;
}

bool P6DiTBackend::probe(const std::string& safetensors_path, std::string* err) {
    if (!impl_ || !impl_->rt) {
        return fail(err, "P6DiTBackend: needs B70/SYCL device backend "
                         "(xpu/phase6/p6_dit.cpp extern \"C\" API; icpx -fsycl "
                         "+ oneDNN) — host build only declares the seam");
    }
    const P6DiTRuntime* rt = impl_->rt;
    if (safetensors_path.empty()) {
        return fail(err, "P6DiTBackend: empty safetensors path");
    }
    impl_->ckpt = safetensors_path;
    // probe is host-only in the contract: the runtime must provide a
    // host-side header check (the real runtime parses the safetensors header
    // and validates the DiT tensor set without touching the device).
    if (!rt->open || !rt->reset || !rt->upload || !rt->embed_batch ||
        !rt->text_rope || (!rt->forward && !rt->forward_fp)) {
        return fail(err, "P6DiTBackend: runtime is missing p6 entry points");
    }
    impl_->probed = true;
    impl_->staged = false;
    impl_->nlayers = 50;
    // phase 46: the runtime can supply the checkpoint rope.inv_freq [16]
    // (read from the safetensors header at open).  When present, keep it for
    // the RoPE tables; when absent the host tests inject it explicitly and a
    // runtime without it fails closed in forward().
    if (rt->rope_inv_freq) {
        float f[16] = {0};
        if (rt->rope_inv_freq(rt->user, f)) {
            set_rope_inv_freq(f);
        }
    }
    if (err) err->clear();
    return true;
}

size_t P6DiTBackend::plan_device_bytes(int32_t max_seq_len,
                                       int32_t max_tile_h,
                                       int32_t max_tile_w) const {
    (void)max_tile_h; (void)max_tile_w;
    if (!impl_ || !impl_->rt) return 0;
    // phase 47 (item 134): plan measurement.  When the runtime provides the
    // plan callback (the real SYCL runtime does: safetensors weight bytes +
    // p13b fp scratch + p6 activation workspace for (S, M)), use the measured
    // bytes for the requested sequence length.  max_seq_len here is the packed
    // S (pipeline passes length/4; our host tests pass the packed S).  The
    // runtime sizes the workspace for M = 2 (T2VA) — cond rows use M <= 4;
    // add the extra worst-case cond workspace (M=4 sizing is small) by asking
    // the runtime for M=4 when max_seq_len is large enough to carry cond rows?
    // Simpler: the runtime receives M = 2 (the common T2VA layout); the
    // M=4 workspace delta is below 8 MiB at S<=64 (see XPU_PORT_PHASE47.md),
    // so the runtime adds a small fixed cond margin.  No device access.
    if (impl_->rt->plan_device_bytes) {
        const int32_t S = max_seq_len > 0 ? max_seq_len : 1;
        const size_t measured = impl_->rt->plan_device_bytes(
            impl_->rt->user, impl_->ckpt.c_str(), S, 2);
        if (measured > 0) return measured;
    }
    // Fallback (no plan callback): deterministic conservative constant from
    // phase 45 (20 GiB int8 weights + 64 MiB scratch).
    const size_t weights = 21474836480ull;              // 20 GiB int8 weights
    const size_t scratch = 64ull * 1024 * 1024;          // per-row scratch min
    return weights + scratch;
}

bool P6DiTBackend::stage(void* device_buffer, size_t device_bytes,
                         std::string* err) {
    (void)device_buffer; (void)device_bytes;   // weights live in the p6 runtime
    if (!impl_ || !impl_->rt) {
        return fail(err, "P6DiTBackend: needs B70/SYCL device backend "
                         "(xpu/phase6/p6_dit.cpp extern \"C\" API; icpx -fsycl "
                         "+ oneDNN) — host build only declares the seam");
    }
    if (!impl_->probed) return fail(err, "P6DiTBackend: not probed");
    const P6DiTRuntime* rt = impl_->rt;
    if (impl_->opened) {
        impl_->staged = true;
        if (err) err->clear();
        return true;
    }
    if (!rt->open)
        return fail(err, "P6DiTBackend: runtime has no open entry point");
    // open: the runtime creates the p6/p13b context and uploads the weights.
    // Host tests inject a fake runtime whose open() fills *user_io.
    std::string rt_err;
    void* user = rt->user;
    if (rt->open(&user, impl_->ckpt.c_str(), impl_->nlayers > 0 ? impl_->nlayers : 50, 1,
                 &rt_err) != 0) {
        return fail(err, "P6DiTBackend: open/upload failed: " + rt_err);
    }
    impl_->open_user = user;
    impl_->opened = true;
    impl_->staged = true;
    // phase 46: after open the runtime can supply the checkpoint rope.inv_freq
    // (read from the safetensors header by open()).  Pick it up now so the
    // diagnostic rope_inv_freq_ok() reflects the runtime state.
    if (rt->rope_inv_freq && user) {
        float f[16] = {0};
        if (rt->rope_inv_freq(user, f)) set_rope_inv_freq(f);
    }
    if (err) err->clear();
    return true;
}

bool P6DiTBackend::is_staged() const { return impl_ && impl_->staged; }

void P6DiTBackend::release() {
    if (!impl_) return;
    if (impl_->rt && impl_->rt->close && impl_->opened) {
        impl_->rt->close(impl_->open_user);
    }
    impl_->opened = false;
    impl_->probed = false;
    impl_->staged = false;
}

namespace {

// ---- phase 45 mapping helpers (pure layout; no DiT math) --------------------
//
// The validated DiT (xpu/phase6/p6_dit.cpp) works on PACKED patch rows:
//   video rows   [n_video, 96]  f32   patchify_video(latent, (1,2,2))
//   audio rows   [n_audio, 32]  f32   pack_audio(latent)  channel-major
//   cond rows    [n_cond, 96]   f32   (keyframe/ref latents, optional)
//   text rows    [text_len, 5120] bf16 (TE hidden)  -> p6_embed_batch(kind 2)
// The IDiT seam hands over flat f32 buffers:
//   hidden [video_numel (+ audio_numel)] f32,
//   text_embed [text_len, hidden_size] f32 (TE output, NOT bf16),
// so the runtime needs a small host-side layout step (patchify / f32->bf16
// RNE / channel-major audio pack / cond rows pass-through).  This file does
// that mapping on the HOST buffers (device pointers are host-accessible in
// this adapter convention: the pipeline host-stub path aliases host vectors;
// the real runtime sits behind P6DiTRuntime and does the same step on the
// host-visible staging copy it hands to p6_upload and p6_embed_batch).
//
// Segments (H3SegmentDesc): kind_code == H3SegmentKind; p6 wants a mod_row
// triple per run: (start, stop, mod_row = t_row*3 + tag) with tag: video 0,
// text 1, audio 2 (validated PackedLayout.SEG_TAG).  Text rows are laid out
// first (text_len rows), then audio rows are appended to the audio patch
// rows, then video rows, exactly like PackedLayout: [text | cond | audio |
// video].  Cond rows are optional; this phase's host tests have none.

inline bool p6_finite_nonneg(float v) { return std::isfinite(v) && v >= 0.0f; }

// p6 attention tag (validated PackedLayout): video 0, text 1, audio 2.
int32_t p6_tag_of_kind(int32_t kind_code) {
    switch (kind_code) {
        case static_cast<int32_t>(H3SegmentKind::Text):    return 1;
        case static_cast<int32_t>(H3SegmentKind::Audio):   return 2;
        case static_cast<int32_t>(H3SegmentKind::RefAudio): return 2;
        case static_cast<int32_t>(H3SegmentKind::CondVideo): return 0;
        case static_cast<int32_t>(H3SegmentKind::Video):   return 0;
        case static_cast<int32_t>(H3SegmentKind::RefVideo): return 0;
        case static_cast<int32_t>(H3SegmentKind::RefImage): return 0;
        case static_cast<int32_t>(H3SegmentKind::CondAudio): return 2;
    }
    return -1;   // invalid
}

// Validate the caller's segment table (if present).  Returns false on any
// kind/range error; n==0 is allowed (the backend then uses the implicit
// layout: [text | audio | video]).
bool p6_check_segments(const H3SegmentDesc* seg, int32_t n) {
    if (n == 0) return true;
    if (!seg) return false;
    for (int32_t i = 0; i < n; ++i) {
        if (p6_tag_of_kind(seg[i].kind_code) < 0) return false;
        if (seg[i].start < 0 || seg[i].stop < seg[i].start) return false;
    }
    return true;
}

// The p6_upload segment triples for a step.  Every segment is derived from
// the seam's geometry (text | cond? | audio | video) when the caller does not
// supply one: mod_row = t_row*3 + tag where t_row is the index of the row's
// timestep label in the unique-t table.
//
// unique_t: [t_v, t_a] (and cond labels max(t_v,0.999) / max(t_a,1.0) when
// cond rows exist).  The table is padded to M >= 2 with a repeat of its last
// entry (p6 workspace sized once per shape, M_FIXED = 2 for T2VA).
struct P6ModTable {
    int32_t M = 0;
    std::vector<float> tvals;           // [M]
    std::vector<int32_t> triples;       // [nseg*3] (a, b, mod_row)
    int32_t nseg() const { return static_cast<int32_t>(triples.size() / 3); }
};

// phase 47 (item 134): the unique-t table matches the validated p6_layout
// build_t_rows() exactly:
//   seg_t = {text: t_v, video: t_v, audio: t_a,
//            cond/ref_img: max(t_v, 0.999), cond_audio/ref_audio: max(t_a, 1.0)}
//   unique_t = sorted(set(round(v, 6)))
//   mod_row = t_row(round(label,6)) * 3 + tag (tag 0 video, 1 text, 2 audio)
// The phase-46 version used unrounded labels and a nearest-label lookup; the
// round-6 normalisation + text_tag runs are what the Python orchestrator
// computes (the C++ side has no vision text tags; text rows are a single
// tag-1 run, matching build_t_rows(text_tags=None)).
static float p6_round6(float v) {
    // Python round(v, 6) (round-half-to-even on the binary float); the
    // difference only matters at the 7th decimal — labels are timesteps in
    // [0,1] and the cond labels are constants 0.999/1.0.
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
    return std::strtof(buf, nullptr);
}

P6ModTable p6_make_mod_table(const DiTForwardArgs& args, int32_t text_len,
                             int32_t audio_rows, int32_t video_rows) {
    (void)text_len; (void)audio_rows; (void)video_rows;
    P6ModTable t;
    const float tv = args.t_v, ta = args.t_a;
    // phase 47: the validated build_t_rows() unique_t is ALWAYS the sorted
    // set of all six seg_t values (text/video t_v, audio t_a, cond/ref_img
    // max(t_v,0.999), cond_audio/ref_audio max(t_a,1.0)) — the labels are
    // part of the static table, not conditional on which segments exist (the
    // adapter's mod rows pick the same labels for the rows it has).  The
    // phase-46 version only added the cond labels when a cond segment existed
    // (M=2/3), which disagreed with the Python orchestrator's table (M=4)
    // whenever t_a or t_v is distinct from the cond labels.
    std::vector<float> labels;
    labels.push_back(p6_round6(tv));
    labels.push_back(p6_round6(ta));
    labels.push_back(p6_round6(std::max(tv, 0.999f)));
    labels.push_back(p6_round6(std::max(ta, 1.0f)));
    // unique sorted
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    while (static_cast<int32_t>(labels.size()) < 2) labels.push_back(labels.back());
    t.tvals = labels;
    t.M = static_cast<int32_t>(labels.size());
    auto t_row = [&](float lab) -> int32_t {
        const float r = p6_round6(lab);
        for (int32_t i = 0; i < t.M; ++i)
            if (t.tvals[i] == r) return i;
        return 0;
    };
    auto push = [&](int a, int b, float lab, int tag) {
        t.triples.push_back(a); t.triples.push_back(b);
        t.triples.push_back(t_row(lab) * 3 + tag);
    };
    if (args.n_segments > 0 && args.segments) {
        for (int32_t i = 0; i < args.n_segments; ++i) {
            const H3SegmentDesc& s = args.segments[i];
            const auto k = static_cast<H3SegmentKind>(s.kind_code);
            float lab = tv;
            if (k == H3SegmentKind::Audio) lab = ta;
            if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefImage ||
                k == H3SegmentKind::RefVideo)
                lab = std::max(tv, 0.999f);
            if (k == H3SegmentKind::RefAudio || k == H3SegmentKind::CondAudio)
                lab = std::max(ta, 1.0f);
            if (k == H3SegmentKind::RefVideo) {
                // validated p6_layout refs: a ref video_audio block's ref
                // audio rows (2*rt, rt = sub_index) carry the audio cond
                // label max(t_a,1.0)/tag 2, its video rows the vis cond
                // label max(t_v,0.999)/tag 0.  Split into two triples (the
                // reference build_t_rows emits separate ref_audio/ref_img
                // runs for the block).
                const int32_t rt = s.sub_index > 0 ? s.sub_index : 0;
                const int32_t arows = rt * 2;
                if (arows > 0)
                    push(s.start, s.start + arows, std::max(ta, 1.0f), 2);
                if (s.stop > s.start + arows)
                    push(s.start + arows, s.stop, lab, 0);
            } else {
                push(s.start, s.stop, lab, p6_tag_of_kind(s.kind_code));
            }
        }
    } else {
        // implicit [text | audio | video] (T2VA, no cond rows).
        int32_t cur = 0;
        push(cur, cur + text_len, tv, 1); cur += text_len;
        if (audio_rows > 0) { push(cur, cur + audio_rows, ta, 2); cur += audio_rows; }
        if (video_rows > 0) { push(cur, cur + video_rows, tv, 0); cur += video_rows; }
    }
    return t;
}

// Flat f32 [24, T, h, w] (seam layout: C-major latent) -> patch rows
// [T*h/2*w/2, 96] in (t, h/2, w/2, c, 2, 2) order, identical to the
// validated patchify_video(latent, (1,2,2)) row order (p6/p9).
std::vector<float> p6_patchify_video(const float* latent, int32_t T, int32_t h,
                                     int32_t w) {
    const int32_t ht = h / 2, wt = w / 2;
    std::vector<float> rows(static_cast<size_t>(T) * ht * wt * 96);
    size_t o = 0;
    for (int32_t t = 0; t < T; ++t)
        for (int32_t i = 0; i < ht; ++i)
            for (int32_t j = 0; j < wt; ++j)
                for (int32_t c = 0; c < 24; ++c)
                    for (int32_t di = 0; di < 2; ++di)
                        for (int32_t dj = 0; dj < 2; ++dj) {
                            const size_t src = (((static_cast<size_t>(c) * T + t) * h +
                                                 (2 * i + di)) * w + (2 * j + dj));
                            rows[o++] = latent[src];
                        }
    return rows;
}

// Flat f32 [32, 2, T] (C, ch, t) -> channel-major audio rows [2*T, 32]
// (ch0 t=0..T-1, ch1 t=0..T-1), the validated pack_audio order.
std::vector<float> p6_pack_audio(const float* latent, int32_t T) {
    std::vector<float> rows(static_cast<size_t>(2 * T) * 32);
    size_t o = 0;
    for (int32_t ch = 0; ch < 2; ++ch)
        for (int32_t t = 0; t < T; ++t)
            for (int32_t c = 0; c < 32; ++c)
                rows[o++] = latent[((static_cast<size_t>(c) * 2 + ch) * T + t)];
    return rows;
}

// f32 -> bf16 RNE (round-to-nearest-even) as uint16 bits, then convert back
// to f32: p6_embed_batch(kind 2) wants bf16 rows; the TE seam hands f32
// values.  (The p6 path itself rounds internally as bf16; we mirror that
// exactly: rne to bf16, widen back to f32 so the buffer is bf16-valued f32.)
inline float bf16_rne_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;   // inf/nan pass-through
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}


// ---- phase 46: PackedLayout position grid + RoPE tables ---------------------
// Validated p6_layout.py semantics (rope_cos_sin / rope_cos_sin_text /
// _frame_grid / _audio_grid / _video_grid / _video_t_grid / _video_t_spans).
// Mirrors the Python float64 arithmetic so the tables are identical.
constexpr double kRoPEFrameRescale = 5.0 / 3.0;
constexpr int32_t kRoPEFramePerToken[5] = {1, 4, 4, 4, 4};
constexpr double kRoPEFPS = 24.0;
constexpr double kRoPEAudioLatentFPS = 40.0;
constexpr double kRoPEPi = 3.14159265358979323846;

// axis_from_sqrt_area (p6_layout.py): dim -> patch-grid coordinates scaled 32
static void p6_rope_axis_from_sqrt_area(int32_t dim, int32_t patch,
                                        double sqrt_area,
                                        std::vector<double>& out) {
    const int32_t n = dim / patch;
    out.resize(static_cast<size_t>(n));
    const double ratio = static_cast<double>(dim) / sqrt_area;
    for (int32_t k = 0; k < n; ++k)
        out[static_cast<size_t>(k)] =
            (static_cast<double>(k) * (ratio / static_cast<double>(n)) +
             (1.0 - ratio) / 2.0) * 32.0;
}




}  // namespace

// Packed-layout position grid (validated p6_layout.py semantics).  T2VA layout
// [text | audio | video] when `segments` is null; with a segment table the
// cond rows (CondVideo / RefAudio / RefVideo / RefImage) are positioned by the
// validated p6_layout.PackedLayout rules:
//   * CondVideo segment: keyframe-style cond block at
//     cond_t = text_len + FRAME_RESCALE * sub_index (sub_index = keyframe
//     resolved frame index, 0 when unset; only valid when the segment is a
//     whole number of frame blocks).
//   * RefAudio segment: channel-major stereo audio grid at the current refs
//     cursor, w pinned to the target frame grid extremes.
//   * RefImage segment: one reference image block (frame grid of the ref
//     image, target h/w geometry) at the current refs cursor; the refs cursor
//     then advances by 1.0.
//   * RefVideo segment: ref video_audio block: its RefAudio rows (if any)
//     come FIRST at the current cursor (the ref own frame grid w extremes),
//     then the ref video grid at the same cursor (the ref own frame grid,
//     v t grid from the cursor); the refs cursor then advances by
//     max(rt, sum(video_t_spans(vt))).
//   * Refs cursor: starts at text_len and advances per ref block
//     (p6_layout: image +1, audio +rt, video/video_audio +max(rt,t_spans));
//     when the segment table is a refs layout (no keyframe CondVideo block
//     with a sub_index) the cursor is the refs cursor; for a keyframe-style
//     table the keyframe rules above keep the phase-46 cursor = text_len.
//   * Target audio grid then target video grid both at cursor = text_len +
//     (refs cursor advance) — p6_layout: target audio/video are placed at the
//     cursor after all ref blocks; with no refs the cursor is text_len.
static bool p6_rope_build(int32_t text_len, int32_t latent_t, int32_t latent_h,
                          int32_t latent_w, int32_t audio_t,
                          const H3SegmentDesc* segs, int32_t nseg,
                          P6RoPEPlan* out, std::string* err) {
    if (!out) { if (err) *err = "p6_rope_positions: null out"; return false; }
    if (text_len < 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0 ||
        audio_t < 0) {
        if (err) *err = "p6_rope_positions: invalid geometry";
        return false;
    }
    if ((latent_h % 2) != 0 || (latent_w % 2) != 0) {
        if (err) *err = "p6_rope_positions: latent_h/latent_w must be even";
        return false;
    }
    const int32_t hh = latent_h / 2, ww = latent_w / 2;
    const int32_t frame_rows = hh * ww;
    const double area = std::sqrt(static_cast<double>(latent_h) *
                                  static_cast<double>(latent_w));
    std::vector<double> hgrid, wgrid;
    p6_rope_axis_from_sqrt_area(latent_h, 2, area, hgrid);
    p6_rope_axis_from_sqrt_area(latent_w, 2, area, wgrid);
    const double w_low = wgrid.front(), w_high = wgrid.back();

    const int32_t audio_rows = audio_t * 2;
    const int32_t video_rows = latent_t * frame_rows;
    // cond rows (if any): whole CondVideo / RefAudio / RefVideo / RefImage
    // segments.  In the validated p6_layout the cond layout is:
    //   [text | keyframe cond blocks (in segment order) | ref blocks ... |
    //    audio | video]
    // so keyframe blocks (CondVideo with a keyframe sub_index, and the
    // keyframe cond_audio RefAudio blocks that follow them) come before the
    // ref blocks (RefImage / RefVideo / RefAudio ref_audio).
    int32_t cond_rows = 0;
    for (int32_t i = 0; i < nseg; ++i) {
        const auto k = static_cast<H3SegmentKind>(segs[i].kind_code);
        if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefAudio ||
            k == H3SegmentKind::RefVideo || k == H3SegmentKind::RefImage ||
            k == H3SegmentKind::CondAudio)
            cond_rows += segs[i].stop - segs[i].start;
    }
    const int32_t S = text_len + cond_rows + audio_rows + video_rows;
    P6RoPEPlan plan;
    plan.rows = S;
    plan.positions.assign(static_cast<size_t>(S) * 3, 0.0);
    plan.text_rows = text_len;
    plan.text_positions.assign(static_cast<size_t>(text_len) * 3, 0.0);
    for (int32_t i = 0; i < text_len; ++i) {
        plan.text_positions[static_cast<size_t>(i) * 3] = static_cast<double>(i);
        plan.positions[static_cast<size_t>(i) * 3] = static_cast<double>(i);
    }

    // ---- classify + validate the segment table -----------------------------
    // keyframe: CondVideo blocks carry the keyframe frame index in sub_index;
    //   RefAudio rows immediately following a CondVideo block in the segment
    //   list are that keyframe's cond_audio rows (placed on the keyframe audio
    //   grid at the same cond_t).  A RefAudio segment directly after a
    //   CondVideo with the same... (the pipeline sets sub_index=0 for a
    //   keyframe audio; a RefAudio NOT following a CondVideo is a ref block).
    // refs: RefImage / RefVideo / RefAudio (not belonging to a keyframe) are
    //   the reference blocks: cursor starts at text_len and advances per
    //   block (image +1, audio +rt, video +max(rt, sum(t_spans))); the
    //   refs_advance also offsets the keyframe cond_t (p6_layout: keyframes
    //   are placed at text_len + refs_advance + FRAME_RESCALE*idx).
    double refs_advance = 0.0;
    int32_t nseg_clamped = nseg > 256 ? 256 : nseg;
    bool any_keyframe = false;
    for (int32_t i = 0; i < nseg_clamped; ++i) {
        const int32_t a = segs[i].start, b = segs[i].stop;
        if (b <= a) continue;
        const auto k = static_cast<H3SegmentKind>(segs[i].kind_code);
        const int32_t rows = b - a;
        const bool prev_is_cond_video =
            i > 0 && static_cast<H3SegmentKind>(segs[i - 1].kind_code) ==
                         H3SegmentKind::CondVideo &&
            segs[i - 1].stop == a;
        if (k == H3SegmentKind::CondVideo) {
            if (rows % frame_rows != 0) {
                if (err) *err = "p6_rope_positions: CondVideo rows not a whole "
                                "frame block";
                return false;
            }
            any_keyframe = true;
        } else if (k == H3SegmentKind::CondAudio) {
            any_keyframe = true;
            if ((rows % 2) != 0) {
                if (err) *err = "p6_rope_positions: CondAudio rows must be 2*T "
                                "rows";
                return false;
            }
        } else if (k == H3SegmentKind::RefAudio) {
            (void)prev_is_cond_video;
            if ((rows % 2) != 0) {
                if (err) *err = "p6_rope_positions: RefAudio rows must be 2*T "
                                "rows";
                return false;
            }
            refs_advance += static_cast<double>(rows / 2);
        } else if (k == H3SegmentKind::RefImage) {
            if (rows != frame_rows) {
                if (err) *err = "p6_rope_positions: RefImage rows must be one "
                                "frame block";
                return false;
            }
            refs_advance += 1.0;
        } else if (k == H3SegmentKind::RefVideo) {
            const int32_t rt = segs[i].sub_index > 0 ? segs[i].sub_index : 0;
            const int32_t arows = rt * 2;
            if (rows < arows) {
                if (err) *err = "p6_rope_positions: RefVideo rows shorter than "
                                "its audio rows";
                return false;
            }
            const int32_t vrows = rows - arows;
            if (vrows <= 0 || (vrows % frame_rows) != 0) {
                if (err) *err = "p6_rope_positions: RefVideo rows not a whole "
                                "frame block";
                return false;
            }
            const int32_t vt = vrows / frame_rows;
            double span = 0.0;
            for (int32_t t = 0; t < vt; ++t)
                span += kRoPEFrameRescale *
                        static_cast<double>(kRoPEFramePerToken[t % 5]);
            refs_advance += std::max(static_cast<double>(rt), span);
        }
    }
    (void)any_keyframe;

    // ---- keyframe cond blocks + ref blocks (segment order) -----------------
    // The keyframe cond_t base is text_len + refs_advance (p6_layout: the
    // keyframes are placed after the refs cursor has advanced), and the
    // keyframe audio grid pins w to the TARGET frame grid extremes.
    const double kf_base = static_cast<double>(text_len) + refs_advance;
    double refs_cursor = static_cast<double>(text_len);
    for (int32_t i = 0; i < nseg_clamped; ++i) {
        const int32_t a = segs[i].start, b = segs[i].stop;
        if (b <= a) continue;
        const auto k = static_cast<H3SegmentKind>(segs[i].kind_code);
        const int32_t rows = b - a;
        if (k == H3SegmentKind::CondVideo) {
            const int32_t nblocks = rows / frame_rows;
            const double cond_t = kf_base + kRoPEFrameRescale *
                                               static_cast<double>(segs[i].sub_index);
            for (int32_t blk = 0; blk < nblocks; ++blk) {
                const double t_blk = cond_t + kRoPEFrameRescale *
                                                   static_cast<double>(blk);
                for (int32_t hi = 0; hi < hh; ++hi)
                    for (int32_t wi = 0; wi < ww; ++wi) {
                        const size_t row = static_cast<size_t>(a + blk * frame_rows +
                                                               hi * ww + wi) * 3;
                        plan.positions[row + 0] = t_blk;
                        plan.positions[row + 1] = hgrid[static_cast<size_t>(hi)];
                        plan.positions[row + 2] = wgrid[static_cast<size_t>(wi)];
                    }
            }
        } else if (k == H3SegmentKind::CondAudio) {
            // keyframe cond_audio: audio grid at the keyframe cond_t
            // (text_len + refs_advance + FRAME_RESCALE * sub_index), w pinned
            // to the target frame grid extremes.
            const int32_t rt = rows / 2;
            const double cond_t = kf_base + kRoPEFrameRescale *
                                              static_cast<double>(segs[i].sub_index);
            for (int32_t j = 0; j < rows; ++j) {
                const int32_t tt = j % rt, ch = j / rt;
                const size_t row = static_cast<size_t>(a + j) * 3;
                plan.positions[row + 0] = cond_t + static_cast<double>(tt);
                plan.positions[row + 1] = 0.0;
                plan.positions[row + 2] = (ch == 0) ? w_low : w_high;
            }
        } else if (k == H3SegmentKind::RefAudio) {
            const int32_t rt = rows / 2;
            {
                // ref audio block: channel-major audio grid at the refs cursor
                // (w pinned to the TARGET frame grid extremes).
                for (int32_t j = 0; j < rows; ++j) {
                    const int32_t tt = j % rt, ch = j / rt;
                    const size_t row = static_cast<size_t>(a + j) * 3;
                    plan.positions[row + 0] = refs_cursor + static_cast<double>(tt);
                    plan.positions[row + 1] = 0.0;
                    plan.positions[row + 2] = (ch == 0) ? w_low : w_high;
                }
                refs_cursor += static_cast<double>(rt);
            }
        } else if (k == H3SegmentKind::RefImage) {
            for (int32_t hi = 0; hi < hh; ++hi)
                for (int32_t wi = 0; wi < ww; ++wi) {
                    const size_t row = static_cast<size_t>(a + hi * ww + wi) * 3;
                    plan.positions[row + 0] = refs_cursor;
                    plan.positions[row + 1] = hgrid[static_cast<size_t>(hi)];
                    plan.positions[row + 2] = wgrid[static_cast<size_t>(wi)];
                }
            refs_cursor += 1.0;
        } else if (k == H3SegmentKind::RefVideo) {
            const int32_t rt = segs[i].sub_index > 0 ? segs[i].sub_index : 0;
            const int32_t arows = rt * 2;
            int32_t r = a;
            if (arows > 0) {
                // the ref video block's own ref audio rows: audio grid at the
                // refs cursor, w pinned to the ref's own frame grid extremes
                // (validated p6_layout: _audio_grid(cursor, rt, r_w_grid[0],
                // r_w_grid[-1])); with the target h/w geometry the extremes
                // equal the target w grid.
                for (int32_t j = 0; j < arows; ++j) {
                    const int32_t tt = j % rt, ch = j / rt;
                    const size_t row = static_cast<size_t>(r + j) * 3;
                    plan.positions[row + 0] = refs_cursor + static_cast<double>(tt);
                    plan.positions[row + 1] = 0.0;
                    plan.positions[row + 2] = (ch == 0) ? w_low : w_high;
                }
                r += arows;
            }
            const int32_t vt = (rows - arows) / frame_rows;
            double acc = 0.0;
            for (int32_t t = 0; t < vt; ++t) {
                const double t_blk = refs_cursor + acc;
                for (int32_t hi = 0; hi < hh; ++hi)
                    for (int32_t wi = 0; wi < ww; ++wi) {
                        const size_t row = static_cast<size_t>(
                            r + t * frame_rows + hi * ww + wi) * 3;
                        plan.positions[row + 0] = t_blk;
                        plan.positions[row + 1] = hgrid[static_cast<size_t>(hi)];
                        plan.positions[row + 2] = wgrid[static_cast<size_t>(wi)];
                    }
                acc += kRoPEFrameRescale *
                       static_cast<double>(kRoPEFramePerToken[t % 5]);
            }
            refs_cursor += std::max(static_cast<double>(rt), acc);
        }
    }

    // ---- target audio + video rows (at the final refs cursor) --------------
    const double cursor = static_cast<double>(text_len) + refs_advance;
    const int32_t audio_off = text_len + cond_rows;
    for (int32_t i = 0; i < audio_rows; ++i) {
        const int32_t tt = i % audio_t;
        const int32_t ch = i / audio_t;
        const size_t row = static_cast<size_t>(audio_off + i) * 3;
        plan.positions[row + 0] = cursor + static_cast<double>(tt);
        plan.positions[row + 1] = 0.0;
        plan.positions[row + 2] = (ch == 0) ? w_low : w_high;
    }
    const int32_t video_off = audio_off + audio_rows;
    std::vector<double> tgrid(static_cast<size_t>(latent_t));
    {
        double acc = 0.0;
        for (int32_t k = 0; k < latent_t; ++k) {
            tgrid[static_cast<size_t>(k)] = cursor + acc;
            acc += kRoPEFrameRescale *
                   static_cast<double>(kRoPEFramePerToken[k % 5]);
        }
    }
    size_t o = static_cast<size_t>(video_off) * 3;
    for (int32_t t = 0; t < latent_t; ++t)
        for (int32_t hi = 0; hi < hh; ++hi)
            for (int32_t wi = 0; wi < ww; ++wi) {
                plan.positions[o + 0] = tgrid[static_cast<size_t>(t)];
                plan.positions[o + 1] = hgrid[static_cast<size_t>(hi)];
                plan.positions[o + 2] = wgrid[static_cast<size_t>(wi)];
                o += 3;
            }
    *out = std::move(plan);
    if (err) err->clear();
    return true;
}

bool p6_rope_positions(int32_t text_len, int32_t latent_t, int32_t latent_h,
                       int32_t latent_w, int32_t audio_t, P6RoPEPlan* out,
                       std::string* err) {
    return p6_rope_build(text_len, latent_t, latent_h, latent_w, audio_t,
                         nullptr, 0, out, err);
}

bool p6_rope_positions_segments(const DiTForwardArgs& args, int32_t audio_t,
                                P6RoPEPlan* out, std::string* err) {
    return p6_rope_build(args.text_len, args.latent_t, args.latent_h,
                         args.latent_w, audio_t, args.segments, args.n_segments,
                         out, err);
}

bool p6_rope_cos_sin(const std::vector<double>& positions, int32_t rows,
                     const float* inv_freq16, std::vector<float>* cosf,
                     std::vector<float>* sinf, std::string* err) {
    if (!cosf || !sinf) { if (err) *err = "p6_rope_cos_sin: null table"; return false; }
    if (rows < 0 || positions.size() < static_cast<size_t>(rows) * 3) {
        if (err) *err = "p6_rope_cos_sin: positions too short";
        return false;
    }
    if (!inv_freq16) { if (err) *err = "p6_rope_cos_sin: inv_freq missing"; return false; }
    cosf->assign(static_cast<size_t>(rows) * kP6RoPEDim, 0.0f);
    sinf->assign(static_cast<size_t>(rows) * kP6RoPEDim, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t axis = 0; axis < kP6RoPEAxes; ++axis) {
            const double pval = positions[static_cast<size_t>(r) * 3 + axis];
            for (int32_t j = 0; j < kP6RoPEHalf; ++j) {
                const double half = pval * static_cast<double>(inv_freq16[j]);
                const size_t idx = static_cast<size_t>(r) * kP6RoPEDim +
                                   static_cast<size_t>(axis * kP6RoPEHalf + j);
                (*cosf)[idx] = static_cast<float>(std::cos(half));
                (*sinf)[idx] = static_cast<float>(std::sin(half));
            }
        }
    }
    if (err) err->clear();
    return true;
}




bool P6DiTBackend::describe_layout(const DiTForwardArgs& args,
                                   LayoutInfo* out, std::string* err) const {
    if (!out) { if (err) *err = "describe_layout: null out"; return false; }
    if (args.latent_t <= 0 || args.latent_h <= 0 || args.latent_w <= 0 ||
        (args.latent_h % 2) != 0 || (args.latent_w % 2) != 0 ||
        args.text_len <= 0) {
        if (err) *err = "describe_layout: invalid geometry";
        return false;
    }
    const int32_t video_rows = args.latent_t * (args.latent_h / 2) *
                               (args.latent_w / 2);
    const size_t video_numel = static_cast<size_t>(video_rows) * kP6DiTVideoPatch;
    if (args.hidden_numel < video_numel ||
        (args.hidden_numel - video_numel) % kP6DiTAudioPatch != 0) {
        if (err) *err = "describe_layout: hidden_numel mismatch";
        return false;
    }
    const int32_t audio_rows = static_cast<int32_t>(
        (args.hidden_numel - video_numel) / kP6DiTAudioPatch);
    P6CondRows cr;
    if (!p6_cond_rows_from_segments(args, args.text_len, audio_rows,
                                    video_rows, &cr, err))
        return false;
    P6ModTable table = p6_make_mod_table(args, args.text_len, audio_rows,
                                         video_rows);
    out->text_rows = args.text_len;
    out->video_rows = video_rows;
    out->audio_rows = audio_rows;
    out->cond_video_rows = cr.n_cond_video;
    out->cond_audio_rows = cr.n_cond_audio;
    out->seq_len = args.text_len + cr.cond_total + audio_rows + video_rows;
    out->M = table.M;
    out->n_segments = table.nseg();
    if (err) err->clear();
    return true;
}


bool P6DiTBackend::forward(const DiTForwardArgs& args, std::string* err) {
    if (!impl_ || !impl_->rt) {
        return fail(err, "P6DiTBackend: needs B70/SYCL device backend "
                         "(xpu/phase6/p6_dit.cpp extern \"C\" API; icpx -fsycl "
                         "+ oneDNN) — host build only declares the seam");
    }
    if (!impl_->probed) return fail(err, "P6DiTBackend: not probed");
    if (!impl_->staged) return fail(err, "P6DiTBackend: not staged");

    // ---- shape / argument validation (fail-closed, host + device) ----------
    if (!args.hidden || args.hidden_numel == 0)
        return fail(err, "P6DiTBackend: empty latent hidden state");
    if (!args.out_velocity || args.out_velocity_numel == 0)
        return fail(err, "P6DiTBackend: empty velocity output buffer");
    if (args.out_velocity_numel < args.hidden_numel)
        return fail(err, "P6DiTBackend: out_velocity_numel < hidden_numel");
    if (args.text_len <= 0 || !args.text_embed)
        return fail(err, "P6DiTBackend: text condition missing");
    if (args.hidden_size <= 0)
        return fail(err, "P6DiTBackend: hidden_size not set");
    if (args.latent_t <= 0 || args.latent_h <= 0 || args.latent_w <= 0)
        return fail(err, "P6DiTBackend: latent geometry not set (latent_t/h/w)");
    if ((args.latent_h % 2) != 0 || (args.latent_w % 2) != 0)
        return fail(err, "P6DiTBackend: latent_h/latent_w must be even "
                         "(patch 2x2)");
    if (!p6_finite_nonneg(args.sigma_v) || !p6_finite_nonneg(args.sigma_a) ||
        !p6_finite_nonneg(args.t_v) || !p6_finite_nonneg(args.t_a))
        return fail(err, "P6DiTBackend: non-finite/negative timestep input");
    if (!p6_check_segments(args.segments, args.n_segments))
        return fail(err, "P6DiTBackend: invalid segment descriptor");
    if (args.hidden_size != kP6DiTHidden)
        return fail(err, "P6DiTBackend: hidden_size != 5376 (validated DiT)");

    const int32_t text_len = args.text_len;
    const size_t video_rows = static_cast<size_t>(args.latent_t) *
                              static_cast<size_t>(args.latent_h / 2) *
                              static_cast<size_t>(args.latent_w / 2);
    const size_t video_numel = video_rows * static_cast<size_t>(kP6DiTVideoPatch);
    // The seam hidden/out are the video latent buffers followed by the audio
    // latent tail (audio_numel = 32*2*T_a floats, phase 46).  A video-only
    // hidden (no audio tail) is still accepted (phase 45 behaviour).
    if (args.hidden_numel < video_numel ||
        (args.hidden_numel - video_numel) % kP6DiTAudioPatch != 0)
        return fail(err, "P6DiTBackend: hidden_numel does not match latent "
                         "geometry (video rows x 96 [+ audio rows x 32])");
    const size_t audio_rows = (args.hidden_numel - video_numel) /
                              static_cast<size_t>(kP6DiTAudioPatch);
    if (audio_rows > 0 && (audio_rows % 2) != 0)
        return fail(err, "P6DiTBackend: audio tail must be 2*T_a rows (stereo "
                         "channel-major)");
    // audio_t: explicit arg wins; otherwise the tail geometry; otherwise the
    // adapter's configure_audio_geometry hint (the pipeline audio stream is
    // separate from the video hidden buffer; the P6 audio tail is T_a = 32*2*
    // audio_t when the caller wired audio_numel into the seam's hidden).
    int32_t audio_t = args.audio_t;
    if (audio_t <= 0 && audio_rows > 0) audio_t = static_cast<int32_t>(audio_rows / 2);
    if (audio_t <= 0 && impl_->audio_frames_hint > 0)
        audio_t = impl_->audio_frames_hint;
    if (audio_rows > 0 && args.audio_t > 0 && args.audio_t != static_cast<int32_t>(audio_rows / 2))
        return fail(err, "P6DiTBackend: audio_t does not match the audio tail "
                         "(audio_rows/2)");

    // ---- cond rows (phase 46) ---------------------------------------------
    // The caller's H3SegmentDesc table (if any) describes the packed layout
    // including conditioning rows.  Cond rows sit after text: keyframe/ref
    // video latents (CondVideo, embedded like video rows via embed_batch(0))
    // and ref audio latents (RefAudio, embed_batch(1)).  The seam carries them
    // as cond_video (C-major latent [24, T_c, h, w] per cond row block) and
    // cond_audio ([32, 2, T_a] per block); their row counts come from the
    // CondVideo/RefAudio segments.  When segments carry cond rows but the
    // matching latent pointer is missing, fail closed (no zero cond rows).
    P6CondRows cr;
    const int32_t video_r = static_cast<int32_t>(video_rows);
    const int32_t audio_r = static_cast<int32_t>(audio_rows);
    if (args.n_segments > 0 && args.segments) {
        if (!p6_cond_rows_from_segments(args, text_len, audio_r, video_r,
                                        &cr, err))
            return false;
        if (cr.n_cond_video > 0 || cr.n_cond_audio > 0) {
            if (cr.cond_video_start != text_len) {
                return fail(err, "P6DiTBackend: cond rows must directly follow "
                                 "the text rows ([text | cond | audio | video])");
            }
            const int32_t cond_rows = cr.cond_total;
            if (audio_r > 0) {
                const int32_t expect_audio = text_len + cond_rows;
                bool audio_at_expect = false;
                for (int32_t i = 0; i < args.n_segments; ++i) {
                    const auto k = static_cast<H3SegmentKind>(
                        args.segments[i].kind_code);
                    if (k == H3SegmentKind::Audio &&
                        args.segments[i].start == expect_audio)
                        audio_at_expect = true;
                }
                if (!audio_at_expect)
                    return fail(err, "P6DiTBackend: audio rows must follow the "
                                     "cond rows");
            }
        }
        // phase 48: cond video blocks keep the validated p6_layout geometry:
        // a cond video block is [24, T_c, h, w] with its OWN latent T_c (a
        // keyframe / ref image block may be 1 frame while the target latent_t
        // is larger; the validated layout patchifies the block with its own
        // T).  T_c per cond-video segment = video rows / frame_rows; the
        // total cond-video latent float count = sum(T_c) * frame_rows * 96.
        // (phase 46/47 required the cond rows to be a whole multiple of the
        // target video rows — that only matched cases where T_c == latent_t.)
        if (cr.n_cond_video > 0) {
            if (!args.cond_video)
                return fail(err, "P6DiTBackend: CondVideo rows require cond_video "
                                 "latents");
            const int32_t frame_rows = (args.latent_h / 2) * (args.latent_w / 2);
            if (frame_rows <= 0 || (cr.n_cond_video % frame_rows) != 0)
                return fail(err, "P6DiTBackend: CondVideo rows are not a whole "
                                 "number of cond latent frame blocks");
            const size_t cond_t_total =
                static_cast<size_t>(cr.n_cond_video / frame_rows);
            const size_t need = cond_t_total * static_cast<size_t>(frame_rows) *
                                static_cast<size_t>(kP6DiTVideoPatch);
            if (args.cond_video_numel != 0 && args.cond_video_numel != need)
                return fail(err, "P6DiTBackend: cond_video_numel mismatch");
        }
        if (cr.n_cond_audio > 0) {
            if (!args.cond_audio)
                return fail(err, "P6DiTBackend: RefAudio rows require cond_audio "
                                 "latents");
            if ((cr.n_cond_audio % 2) != 0)
                return fail(err, "P6DiTBackend: RefAudio rows must be 2*T rows");
            const size_t need = static_cast<size_t>(cr.n_cond_audio) *
                                static_cast<size_t>(kP6DiTAudioPatch);
            if (args.cond_audio_numel != 0 && args.cond_audio_numel != need)
                return fail(err, "P6DiTBackend: cond_audio_numel mismatch");
        }
    }

    // ---- S / M / segment triples ------------------------------------------
    // No segments supplied => implicit T2VA layout [text | audio | video]
    // (phase 45).  Segments supplied => use them verbatim (caller owns the
    // packed layout; cond rows included).
    const int32_t S = text_len + cr.cond_total + audio_r + video_r;
    P6ModTable table = p6_make_mod_table(args, text_len, audio_r, video_r);
    const int32_t M = table.M;

    // ---- layout mapping: patchify / pack / text rows -----------------------
    std::vector<float> video_patch = p6_patchify_video(
        args.hidden, args.latent_t, args.latent_h, args.latent_w);
    std::vector<float> video_bf16val(video_patch.size());
    for (size_t i = 0; i < video_patch.size(); ++i)
        video_bf16val[i] = bf16_rne_round(video_patch[i]);
    std::vector<float> audio_patch;
    if (audio_r > 0) {
        audio_patch = p6_pack_audio(args.hidden + video_numel, audio_t);
        for (float& v : audio_patch) v = bf16_rne_round(v);
    }
    // Cond rows: cond_video blocks are video latents (C-major [24,T,h,w] per
    // block, patchified like the target video); cond_audio blocks are audio
    // latents ([32,2,T] per block, packed channel-major like the target audio).
    std::vector<float> cond_video_patch, cond_audio_patch;
    int32_t cond_video_blocks = 0, cond_audio_blocks = 0;
    if (cr.n_cond_video > 0) {
        const int32_t frame_rows = (args.latent_h / 2) * (args.latent_w / 2);
        // phase 48: each cond-video segment is patchified with its own T_c
        // (validated p6_layout refs / keyframe blocks: the block's own latent
        // T is video rows / frame_rows).  cond_video is the stacked latent
        // blocks in segment order (each T_c frames: T_c * frame_rows * 96
        // floats).
        cond_video_patch.resize(static_cast<size_t>(cr.n_cond_video) *
                                kP6DiTVideoPatch);
        size_t dst_row = 0, src_off = 0;
        for (int32_t i = 0; i < args.n_segments; ++i) {
            const H3SegmentDesc& sd = args.segments[i];
            const auto k = static_cast<H3SegmentKind>(sd.kind_code);
            int32_t off = sd.start;
            int32_t n = sd.stop - sd.start;
            if (k == H3SegmentKind::RefVideo) {
                const int32_t rt = sd.sub_index > 0 ? sd.sub_index : 0;
                off += rt * 2;
                n -= rt * 2;
            } else if (k != H3SegmentKind::CondVideo &&
                       k != H3SegmentKind::RefImage) {
                continue;
            }
            if (n <= 0) continue;
            const int32_t tc = n / frame_rows;
            std::vector<float> rows = p6_patchify_video(
                args.cond_video + src_off, tc, args.latent_h, args.latent_w);
            for (size_t q = 0; q < rows.size(); ++q)
                cond_video_patch[dst_row * kP6DiTVideoPatch + q] =
                    bf16_rne_round(rows[q]);
            dst_row += static_cast<size_t>(n);
            src_off += static_cast<size_t>(tc) * frame_rows * 96;
            cond_video_blocks += tc;
        }
    }
    if (cr.n_cond_audio > 0) {
        // phase 48: cond audio rows are packed per segment (the segment's own
        // T = rows/2) — a RefVideo's ref-audio rows may have a different T
        // than a RefAudio / CondAudio block (validated p6_layout refs:
        // _audio_grid(cursor, rt, ...) per block with rt = the block's T).
        // args.cond_audio is the stacked audio latents [32,2,T_b] in segment
        // order (channel-major per block).
        cond_audio_blocks = 0;
        cond_audio_patch.resize(static_cast<size_t>(cr.n_cond_audio) *
                                kP6DiTAudioPatch);
        size_t dst_row = 0, src_off = 0;
        for (int32_t i = 0; i < args.n_segments; ++i) {
            const H3SegmentDesc& sd = args.segments[i];
            const auto k = static_cast<H3SegmentKind>(sd.kind_code);
            int32_t n = sd.stop - sd.start;
            if (k == H3SegmentKind::RefVideo) {
                const int32_t rt = sd.sub_index > 0 ? sd.sub_index : 0;
                n = rt * 2;
            } else if (k == H3SegmentKind::CondAudio ||
                       k == H3SegmentKind::RefAudio) {
                // own T = rows/2
            } else {
                continue;
            }
            if (n <= 0) continue;
            const int32_t tb = n / 2;
            std::vector<float> rows =
                p6_pack_audio(args.cond_audio + src_off, tb);
            for (size_t q = 0; q < rows.size(); ++q)
                cond_audio_patch[dst_row * kP6DiTAudioPatch + q] =
                    bf16_rne_round(rows[q]);
            dst_row += static_cast<size_t>(n);
            src_off += static_cast<size_t>(tb) * 64;
            cond_audio_blocks += tb;
        }
    }
    // Text rows: the seam's text_embed is f32 [text_len, 5376]; the p6
    // condition path consumes bf16 values of TEXT_DIM=5120 per row.  The TE
    // hidden for p6 is the [S,5120] condition tensor; when hidden_size is
    // 5376 (pipeline default) the first 5120 columns are used (the TE module
    // emits 5120-wide for MiniMax-H3 — see XPU_PORT_PHASE45.md §5.3).
    const int32_t kTextDim = 5120;
    std::vector<float> text_rows(static_cast<size_t>(text_len) * kTextDim);
    for (int32_t r = 0; r < text_len; ++r)
        for (int32_t c = 0; c < kTextDim; ++c) {
            const float v = (c < args.hidden_size)
                ? args.text_embed[static_cast<size_t>(r) * args.hidden_size + c]
                : 0.0f;
            text_rows[static_cast<size_t>(r) * kTextDim + c] = bf16_rne_round(v);
        }

    // ---- RoPE tables (phase 46) -------------------------------------------
    // [S,48] cos/sin for the packed rows: text positions arange(text_len),
    // audio grid, video grid (validated p6_layout pack order [text|audio|video]
    // with the video cursor = text_len + audio_rows).  Requires the checkpoint
    // rope.inv_freq [16]; fail closed when it is missing (a zero table is
    // silently "no RoPE", the phase-45 bug).
    if (!impl_->have_inv_freq && impl_->rt && impl_->rt->rope_inv_freq) {
        float f[16] = {0};
        if (impl_->rt->rope_inv_freq(impl_->rt->user, f)) set_rope_inv_freq(f);
    }
    if (!impl_->have_inv_freq)
        return fail(err, "P6DiTBackend: rope.inv_freq not available (the runtime "
                         "must supply the checkpoint rope table; host tests use "
                         "set_rope_inv_freq)");
    P6RoPEPlan plan;
    if (args.n_segments > 0 && args.segments) {
        if (!p6_rope_positions_segments(args, audio_t, &plan, err))
            return fail(err, std::string("P6DiTBackend: ") + (err ? *err : "rope"));
    } else if (!p6_rope_positions(text_len, args.latent_t, args.latent_h,
                                  args.latent_w, audio_t, &plan, err)) {
        return fail(err, std::string("P6DiTBackend: ") + (err ? *err : "rope"));
    }
    if (plan.rows != S)
        return fail(err, "P6DiTBackend: RoPE plan rows != S");
    std::vector<float> cosf, sinf;
    if (!p6_rope_cos_sin(plan.positions, S, impl_->inv_freq, &cosf, &sinf, err))
        return fail(err, std::string("P6DiTBackend: ") + (err ? *err : "rope"));
    std::vector<float> tcosf, tsinf;
    if (text_len > 0) {
        if (!p6_rope_cos_sin(plan.text_positions, text_len, impl_->inv_freq,
                             &tcosf, &tsinf, err))
            return fail(err, std::string("P6DiTBackend: ") + (err ? *err : "text rope"));
    }

    // ---- p6 runtime calls (sequence: reset -> embed/upload -> forward) -----
    const P6DiTRuntime* rt = impl_->rt;
    void* uh = impl_->open_user;
    auto rt_fail = [&](const char* what) -> bool {
        std::string m = (rt->last_error && uh) ? std::string(rt->last_error(uh)) : "";
        if (!m.empty()) m = ": " + m;
        return fail(err, std::string("P6DiTBackend: ") + what + " failed" + m);
    };
    if (!uh) return fail(err, "P6DiTBackend: runtime handle is null (not opened)");
    if (rt->reset(uh, S, M) != 0)
        return rt_fail("p6_reset");
    ++impl_->calls;
    impl_->last_S = S;
    impl_->last_M = M;
    impl_->last_cond_video_rows = cr.n_cond_video;
    impl_->last_cond_audio_rows = cr.n_cond_audio;

    // embed: video rows (kind 0), audio rows (kind 1), text rows (kind 2)
    // out bf16 [rows, 5376].  The combined packed x [S,5376] is assembled
    // in the packed layout order [text | cond | audio | video]
    // (validated PackedLayout).
    const int32_t audio_off = text_len + cr.cond_total;
    const int32_t video_off = audio_off + audio_r;
    std::vector<float> x(static_cast<size_t>(S) * kP6DiTHidden, 0.0f);
    if (video_r > 0) {
        std::vector<float> vout(static_cast<size_t>(video_r) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 0, video_bf16val.data(), video_r,
                            vout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(video)");
        std::memcpy(x.data() + static_cast<size_t>(video_off) * kP6DiTHidden,
                    vout.data(), vout.size() * sizeof(float));
    }
    // Cond rows are placed at their segment offsets in the caller's segment
    // order (CondVideo and RefAudio segments may be interleaved or repeated).
    // cond_video_patch / cond_audio_patch hold the blocks in segment order.
    if (cr.n_cond_video > 0) {
        std::vector<float> cout(static_cast<size_t>(cr.n_cond_video) *
                                kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 0, cond_video_patch.data(), cr.n_cond_video,
                            cout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(cond_video)");
        // place each cond-video block segment's rows at its offset:
        // CondVideo / RefImage segments are whole video blocks; a RefVideo
        // segment starts with its ref audio rows (2*sub_index, embedded with
        // the cond-audio batch below) followed by its video rows.
        size_t src_row = 0;
        for (int32_t i = 0; i < args.n_segments; ++i) {
            const auto k = static_cast<H3SegmentKind>(args.segments[i].kind_code);
            int32_t off = args.segments[i].start;
            int32_t n = args.segments[i].stop - args.segments[i].start;
            if (k == H3SegmentKind::RefVideo) {
                const int32_t rt = args.segments[i].sub_index > 0
                                       ? args.segments[i].sub_index : 0;
                off += rt * 2;
                n -= rt * 2;
            } else if (k != H3SegmentKind::CondVideo &&
                       k != H3SegmentKind::RefImage) {
                continue;
            }
            if (n <= 0) continue;
            std::memcpy(x.data() + static_cast<size_t>(off) * kP6DiTHidden,
                        cout.data() + src_row * kP6DiTHidden,
                        static_cast<size_t>(n) * kP6DiTHidden * sizeof(float));
            src_row += static_cast<size_t>(n);
        }
    }
    if (audio_r > 0) {
        std::vector<float> aout(static_cast<size_t>(audio_r) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 1, audio_patch.data(), audio_r,
                            aout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(audio)");
        std::memcpy(x.data() + static_cast<size_t>(audio_off) * kP6DiTHidden,
                    aout.data(), aout.size() * sizeof(float));
    }
    if (cr.n_cond_audio > 0) {
        std::vector<float> cout(static_cast<size_t>(cr.n_cond_audio) *
                                kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 1, cond_audio_patch.data(), cr.n_cond_audio,
                            cout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(cond_audio)");
        size_t src_row = 0;
        for (int32_t i = 0; i < args.n_segments; ++i) {
            const auto k = static_cast<H3SegmentKind>(args.segments[i].kind_code);
            int32_t off = args.segments[i].start;
            int32_t n = args.segments[i].stop - args.segments[i].start;
            if (k == H3SegmentKind::RefVideo) {
                const int32_t rt = args.segments[i].sub_index > 0
                                       ? args.segments[i].sub_index : 0;
                n = rt * 2;
            } else if (k == H3SegmentKind::CondAudio || k == H3SegmentKind::RefAudio) {
                // cond_audio (keyframe) and ref_audio rows are cond-audio rows
            } else {
                continue;
            }
            if (n <= 0) continue;
            std::memcpy(x.data() + static_cast<size_t>(off) * kP6DiTHidden,
                        cout.data() + src_row * kP6DiTHidden,
                        static_cast<size_t>(n) * kP6DiTHidden * sizeof(float));
            src_row += static_cast<size_t>(n);
        }
    }
    {
        std::vector<float> tout(static_cast<size_t>(text_len) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 2, text_rows.data(), text_len,
                            tout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(text)");
        std::memcpy(x.data(), tout.data(), tout.size() * sizeof(float));
    }

    // text-row RoPE tables for the refiner (p6_text_rope); p6_upload's per-row
    // tables cover every packed row.  text_rope is optional in the vtable
    // (probe requires it) - call when present.
    if (rt->text_rope && text_len > 0) {
        if (rt->text_rope(uh, text_len, tcosf.data(), tsinf.data()) != 0)
            return rt_fail("p6_text_rope");
        impl_->text_rope_uploaded = true;
    }

    // ---- p6_upload: x [S,5376], seg triples, M, tvals, cosf, sinf ----------
    std::vector<int32_t> seg = table.triples;
    const int nseg = table.nseg();
    if (rt->upload(uh, x.data(), seg.data(), nseg, M,
                   table.tvals.data(), cosf.data(), sinf.data()) != 0)
        return rt_fail("p6_upload");

    // ---- p6_forward: video rows (target) + audio rows (target) -------------
    std::vector<int32_t> vid_rows(static_cast<size_t>(video_r)), aud_rows(
        static_cast<size_t>(audio_r));
    for (int32_t i = 0; i < video_r; ++i) vid_rows[i] = video_off + i;
    for (int32_t i = 0; i < audio_r; ++i) aud_rows[i] = audio_off + i;
    std::vector<float> out_v(static_cast<size_t>(video_r) * kP6DiTVideoPatch, 0.0f);
    std::vector<float> out_a(static_cast<size_t>(audio_r) * kP6DiTAudioPatch, 0.0f);
    double ms[2] = {0, 0};
    int rc = 0;
    if (rt->forward_fp)
        rc = rt->forward_fp(uh, vid_rows.data(), video_r,
                            aud_rows.data(), audio_r,
                            out_v.data(), audio_r ? out_a.data() : nullptr, ms);
    else
        rc = rt->forward(uh, vid_rows.data(), video_r,
                         aud_rows.data(), audio_r,
                         out_v.data(), audio_r ? out_a.data() : nullptr, ms);
    if (rc != 0) return rt_fail("p6_forward");

    // ---- un-patchify the video velocity rows into the flat velocity --------
    // The validated p6 result rows are [-video_out] (the ComfyUI wrapper
    // negates); the flat seam output is the same layout as hidden: the
    // velocity is written as the video latent layout [24,T,h,w].  The
    // pipeline's sampler applies x += dt * v (euler) so the negated sign
    // convention of p9_run.py's model_step (raw_v = -unpatchify(...)) is
    // preserved: we write -row value.
    for (int32_t t = 0; t < args.latent_t; ++t)
        for (int32_t i = 0; i < args.latent_h / 2; ++i)
            for (int32_t j = 0; j < args.latent_w / 2; ++j) {
                const size_t r = ((static_cast<size_t>(t) * (args.latent_h / 2) + i) *
                                   (args.latent_w / 2) + j) * 96;
                size_t k = 0;
                for (int32_t c = 0; c < 24; ++c)
                    for (int32_t di = 0; di < 2; ++di)
                        for (int32_t dj = 0; dj < 2; ++dj)
                            args.out_velocity[
                                (((static_cast<size_t>(c) * args.latent_t + t) * args.latent_h +
                                  (2 * i + di)) * args.latent_w + (2 * j + dj))] =
                                -out_v[r + k++];
            }

    // audio velocity out (phase 45): the validated p6 result rows are
    // [-audio_out] (ComfyUI wrapper negates); the audio out is laid out like
    // the audio latent [32, 2, T_a] (channel-major rows (ch*T+t) x 32).
    if (args.out_audio_velocity && args.out_audio_velocity_numel > 0 &&
        audio_r > 0) {
        const size_t an = args.out_audio_velocity_numel <
                                  static_cast<size_t>(audio_r) * kP6DiTAudioPatch
                              ? args.out_audio_velocity_numel
                              : static_cast<size_t>(audio_r) * kP6DiTAudioPatch;
        const size_t at = static_cast<size_t>(audio_r / 2);   // T_a latent frames
        float* __restrict__ aov = args.out_audio_velocity;
        const float* __restrict__ oa = out_a.data();
        for (size_t ch = 0; ch < 2; ++ch)
            for (size_t t = 0; t < at; ++t)
                for (size_t c = 0; c < 32; ++c) {
                    const size_t row = ch * at + t;
                    const size_t dst = (c * 2 + ch) * at + t;
                    if (dst < an)
                        aov[dst] = -oa[row * 32 + c];
                }
    }
    // phase 46: keep the tables for diagnostics/tests (last forward only).
    impl_->last_cosf = std::move(cosf);
    impl_->last_sinf = std::move(sinf);
    impl_->last_tcosf = std::move(tcosf);
    impl_->last_tsinf = std::move(tsinf);
    impl_->last_embed = "ok";
    impl_->last_forward_calls = (impl_->last_forward_calls + 1);

    if (err) err->clear();
    return true;
}
}  // namespace xpu_pipeline
