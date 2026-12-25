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
    if (err) err->clear();
    return true;
}

size_t P6DiTBackend::plan_device_bytes(int32_t max_seq_len,
                                       int32_t max_tile_h,
                                       int32_t max_tile_w) const {
    (void)max_tile_h; (void)max_tile_w;
    if (!impl_ || !impl_->rt) return 0;
    // Deterministic plan derived from the validated DiT working set:
    // best-known: 50-layer int8 ConvRot weights in VRAM + the p6 activation
    // working set (S rows x hidden x activation buffers) + p13b fp scratch.
    // The real weight bytes come from the checkpoint (21.05 GB file); the
    // runtime has no plan callback, so this is a conservative constant that
    // the Phase 46 measurement must replace (see XPU_PORT_PHASE45.md).
    (void)max_seq_len;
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

P6ModTable p6_make_mod_table(const DiTForwardArgs& args, int32_t text_len,
                             int32_t audio_rows, int32_t video_rows) {
    (void)text_len; (void)audio_rows; (void)video_rows;
    P6ModTable t;
    const float tv = args.t_v, ta = args.t_a;
    std::vector<float> labels;
    labels.push_back(tv);
    if (std::fabs(tv - ta) > 1e-6f) labels.push_back(ta);
    // cond labels (only if the caller supplies conditioning rows).
    bool have_cond_video = false, have_cond_audio = false;
    for (int32_t i = 0; i < args.n_segments; ++i) {
        const auto k = static_cast<H3SegmentKind>(args.segments[i].kind_code);
        if (k == H3SegmentKind::CondVideo) have_cond_video = true;
        if (k == H3SegmentKind::RefAudio) have_cond_audio = true;
    }
    if (have_cond_video) labels.push_back(std::max(tv, 0.999f));
    if (have_cond_audio) labels.push_back(std::max(ta, 1.0f));
    // unique sorted
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    while (static_cast<int32_t>(labels.size()) < 2) labels.push_back(labels.back());
    t.tvals = labels;
    t.M = static_cast<int32_t>(labels.size());
    auto t_row = [&](float lab) -> int32_t {
        int32_t best = 0; float bd = 1e9f;
        for (int32_t i = 0; i < t.M; ++i) {
            const float d = std::fabs(t.tvals[i] - lab);
            if (d < bd) { bd = d; best = i; }
        }
        return best;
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
            if (k == H3SegmentKind::Audio || k == H3SegmentKind::RefAudio) lab = ta;
            if (k == H3SegmentKind::CondVideo) lab = std::max(tv, 0.999f);
            if (k == H3SegmentKind::RefAudio &&
                s.kind_code == static_cast<int32_t>(H3SegmentKind::RefAudio))
                lab = std::max(ta, 1.0f);
            push(s.start, s.stop, lab, p6_tag_of_kind(s.kind_code));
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

}  // namespace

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

    const size_t video_rows = static_cast<size_t>(args.latent_t) *
                              static_cast<size_t>(args.latent_h / 2) *
                              static_cast<size_t>(args.latent_w / 2);
    const size_t video_numel = video_rows * static_cast<size_t>(kP6DiTVideoPatch);
    // The seam hidden/out are the video latent buffers (pipeline passes
    // video_x / v_pred_video): numel must match patch rows x 96.  An audio
    // tail is accepted (and ignored for now: audio velocity out is a
    // later-phase item, see XPU_PORT_PHASE45.md §6).
    if (args.hidden_numel < video_numel ||
        (args.hidden_numel - video_numel) % kP6DiTAudioPatch != 0)
        return fail(err, "P6DiTBackend: hidden_numel does not match latent "
                         "geometry (video rows x 96 [+ audio rows x 32])");
    const size_t audio_rows = (args.hidden_numel - video_numel) /
                              static_cast<size_t>(kP6DiTAudioPatch);

    const int32_t text_len = args.text_len;
    const int32_t audio_r = static_cast<int32_t>(audio_rows);
    const int32_t video_r = static_cast<int32_t>(video_rows);
    const int32_t S = text_len + audio_r + video_r;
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
        audio_patch = p6_pack_audio(args.hidden + video_numel, audio_r / 2);
        for (float& v : audio_patch) v = bf16_rne_round(v);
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

    // embed: video rows (kind 0), audio rows (kind 1), text rows (kind 2)
    // out bf16 [rows, 5376].  The combined packed x [S,5376] is assembled
    // from the three pieces in [text | audio | video] order (validated
    // PackedLayout; cond rows are not modelled in this phase).
    std::vector<float> x(S * kP6DiTHidden, 0.0f);
    if (video_r > 0) {
        std::vector<float> vout(static_cast<size_t>(video_r) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 0, video_bf16val.data(), video_r,
                            vout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(video)");
        std::memcpy(x.data() + static_cast<size_t>(text_len + audio_r) *
                                     kP6DiTHidden,
                    vout.data(), vout.size() * sizeof(float));
    }
    if (audio_r > 0) {
        std::vector<float> aout(static_cast<size_t>(audio_r) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 1, audio_patch.data(), audio_r,
                            aout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(audio)");
        std::memcpy(x.data() + static_cast<size_t>(text_len) * kP6DiTHidden,
                    aout.data(), aout.size() * sizeof(float));
    }
    {
        std::vector<float> tout(static_cast<size_t>(text_len) * kP6DiTHidden, 0.0f);
        double ms = 0;
        if (rt->embed_batch(uh, 2, text_rows.data(), text_len,
                            tout.data(), &ms) != 0)
            return rt_fail("p6_embed_batch(text)");
        std::memcpy(x.data(), tout.data(), tout.size() * sizeof(float));
    }

    // RoPE tables: [S, 48] cos/sin (3 axes x 16).  Text rows: arange text_len
    // (h=0,w=0); audio rows: t = arange(T)*2 (channel-major stereo) and
    // video rows: grid from the validated _frame_grid / _video_t_grid.  This
    // phase's host tests supply no cos/sin from the pipeline; the backend
    // builds them from the geometry here (documented in XPU_PORT_PHASE45.md
    // §5.3; the validated rope frequencies come from the checkpoint
    // `rope.inv_freq` and are read by the runtime, not re-derived here).
    // ---- p6_upload: x [S,5376], seg triples, M, tvals, cosf, sinf ----------
    // For the host-testable path the runtime supplies the RoPE tables via
    // its own upload() arguments; we pass nullptr cos/sin (the runtime fills
    // the validated tables from the checkpoint inv_freq + geometry).
    std::vector<int32_t> seg = table.triples;
    const int nseg = table.nseg();
    if (rt->upload(uh, x.data(), seg.data(), nseg, M,
                   table.tvals.data(), nullptr, nullptr) != 0)
        return rt_fail("p6_upload");

    // ---- p6_forward: video rows (target) + audio rows (target) -------------
    std::vector<int32_t> vid_rows(static_cast<size_t>(video_r)), aud_rows(
        static_cast<size_t>(audio_r));
    for (int32_t i = 0; i < video_r; ++i) vid_rows[i] = text_len + audio_r + i;
    for (int32_t i = 0; i < audio_r; ++i) aud_rows[i] = text_len + i;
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
    std::vector<float> vel(static_cast<size_t>(video_rows) * 96, 0.0f);
    for (size_t i = 0; i < vel.size(); ++i) vel[i] = -out_v[i];
    // unpatchify: rows (t, i, j) -> latent [24, T, h, w] in the same layout
    // as hidden (C-major: c*T*h*w + t*h*w + y*w + x).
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
    (void)vel;

    // audio velocity out (phase 45): the validated p6 result rows are
    // [-audio_out] (ComfyUI wrapper negates); the audio out is laid out like
    // the audio latent [32, 2, T_a] (channel-major rows (ch*T+t) x 32).
    if (args.out_audio_velocity && args.out_audio_velocity_numel > 0 &&
        audio_r > 0) {
        const size_t an = args.out_audio_velocity_numel <
                                  static_cast<size_t>(audio_r) * kP6DiTAudioPatch
                              ? args.out_audio_velocity_numel
                              : static_cast<size_t>(audio_r) * kP6DiTAudioPatch;
        const int32_t at = audio_r / 2;   // T_a latent frames (2 ch)
        for (int32_t ch = 0; ch < 2; ++ch)
            for (int32_t t = 0; t < at; ++t)
                for (int32_t c = 0; c < 32; ++c) {
                    const size_t row = static_cast<size_t>(ch * at + t);
                    const size_t dst = ((static_cast<size_t>(c) * 2 + ch) *
                                        static_cast<size_t>(at) + t);
                    if (dst < an)
                        args.out_audio_velocity[dst] = -out_a[row * 32 +
                                                             static_cast<size_t>(c)];
                }
    }
    impl_->last_embed = "ok";
    impl_->last_forward_calls = (impl_->last_forward_calls + 1);

    if (err) err->clear();
    return true;
}

}  // namespace xpu_pipeline
