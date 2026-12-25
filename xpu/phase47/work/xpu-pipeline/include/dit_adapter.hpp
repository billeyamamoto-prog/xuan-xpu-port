// dit_adapter.hpp — phase 43: real IDiT adapter + backend seam.
//
// The phase-42 DiT was a host-only placeholder (DiTPlaceholder, velocity=0).
// This header turns IDiT into a real adapter:
//
//   IDiTBackend        abstract backend seam (host-testable).  The adapter
//                      calls the backend; a backend is either a CPU reference
//                      (CpuReferenceDiTBackend, host tests), the real p6/phase13
//                      SYCL DiT (P6DiTBackend, device-only — documents the
//                      mapping to the existing validated extern "C" API),
//                      or a test double.
//   DiTForwardArgs     the full forward-step contract (latent hidden, text
//                      condition, cond video/audio, segments, timesteps, CFG
//                      negative branch, lock_audio, reuse_kv).
//   RealDiTAdapter     IDiT implementation that maps IDiT::forward_step to the
//                      backend and adds the CFG-aware entry point
//                      forward_step_cfg() (unconditional branch + cfg_scale,
//                      lock_audio; the additive IDiT::forward_step_cfg hook).
//   CpuReferenceDiTBackend  small, deterministic CPU backend (no GPU, no
//                      weights): exercises the adapter interface / lifecycle /
//                      fallback / CFG wiring in host tests.
//   P6DiTBackend       declaration of the device backend that wraps the
//                      existing validated DiT implementation (xpu/phase6/
//                      p6_dit.cpp + phase13 p13b_dit.cpp, extern "C" p6_open /
//                      p6_reset / p6_upload / p6_embed_batch / p6_text_rope /
//                      p6_forward / p6_close).  Device-only; the host build
//                      keeps the declaration + the mapping notes below and
//                      reports "needs B70/SYCL".
//
// Original code, Apache-2.0. Host C++20 only; no DPC++, no GPU, no weights.
// Safety: fail-closed (missing backend / not staged / bad timestep => error);
// the existing IDiT abstract interface is extended additively only.
#pragma once

#include "module_interfaces.hpp"

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_pipeline {

// ===========================================================================
// DiT forward contract (what the adapter passes to a backend)
// ===========================================================================
//
// All pointers are host-accessible in the CPU backend and device pointers in
// the SYCL backend (same convention as the rest of module_interfaces.hpp: a
// host stub treats device pointers as host-accessible).
struct DiTForwardArgs {
    // Latent hidden state [video_numel + audio_numel] f32: the sampler's
    // video latent [24, T_lat, H/16, W/16] followed by the audio latent
    // [32, 2, T_a].  Backends know the split from latent geometry below.
    const float* hidden = nullptr;
    size_t hidden_numel = 0;

    // Text condition [text_len, hidden_size] f32 (TE output / CFG positive).
    const float* text_embed = nullptr;
    int32_t text_len = 0;
    int32_t hidden_size = 0;

    // Optional conditioning latent inputs (ref media; nullptr for T2VA).
    // phase 46 (item 132): cond rows are wired into the P6 packed layout when
    // the caller's H3SegmentDesc table contains CondVideo / RefAudio segments.
    // cond_video is the C-major video latent [24, T_c, h, w] (same layout as
    // hidden) for each CondVideo latent block; cond_audio is the audio latent
    // [32, 2, T] for the RefAudio block.  *_numel: total floats of the pointer
    // (0 = derive from the segment row counts: rows * 96 / rows * 32).
    const float* cond_video = nullptr;
    const float* cond_audio = nullptr;
    size_t cond_video_numel = 0;
    size_t cond_audio_numel = 0;
    const H3SegmentDesc* segments = nullptr;
    int32_t n_segments = 0;

    // Timesteps: sigma (noise level) and t (flow time) for video and audio.
    float sigma_v = 0.0f, sigma_a = 0.0f;
    float t_v = 0.0f, t_a = 0.0f;

    // Output velocity (device/host buffers owned by the caller), same layout
    // as `hidden`.
    float* out_velocity = nullptr;
    size_t out_velocity_numel = 0;

    // phase 45 (item 129): audio velocity out (audio stream only, layout
    // [32, 2, T_a] = audio_numel floats).  nullptr / 0 when the caller has no
    // audio stream (phase-43 callers are unchanged).
    float* out_audio_velocity = nullptr;
    size_t out_audio_velocity_numel = 0;
    size_t audio_numel = 0;      // total audio latent numel (32*2*T_a)

    // Latent geometry (Stage A): video [24, T, h, w] + audio [32, 2, T_a].
    int32_t latent_t = 0, latent_h = 0, latent_w = 0;
    int32_t video_t = 0;    // latent_t (timestep frames) -- kept explicit
    int32_t audio_t = 0;

    // CFG (phase 43): unconditional branch + cfg scale + lock_audio.
    // cfg_scale <= 1.0 or neg_text_embed == nullptr => no unconditional pass
    // (identity, equivalent to the positive branch only).
    float cfg_scale = 1.0f;
    const float* neg_text_embed = nullptr;
    int32_t neg_text_len = 0;
    bool lock_audio = false;

    // reuse_kv: the sampling loop may reuse KV between steps (long-context
    // S>=149k acceleration).  Backend decides; the adapter forwards it.
    bool reuse_kv = false;
};

// ===========================================================================
// IDiTBackend — backend seam the adapter calls (host-testable)
// ===========================================================================
//
// Contract:
//   * probe()  — host-only (mmap/parse safetensors), no GPU.
//   * plan_device_bytes() — worst-case device bytes (weights + activations).
//   * stage()  — upload weights once (single device copy).
//   * forward() — one DiT step: fill args.out_velocity from args.hidden with
//                 the conditions and timesteps; returns false + err on error.
//   * is_staged()/release()/hidden_size().
class IDiTBackend {
public:
    virtual ~IDiTBackend() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                                     int32_t max_tile_w) const = 0;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    virtual bool forward(const DiTForwardArgs& args, std::string* err) = 0;
    virtual int32_t hidden_size() const = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ===========================================================================
// RealDiTAdapter — IDiT implementation bound to an IDiTBackend
// ===========================================================================
//
// Maps IDiT::forward_step(hidden, text_embed, text_len, cond_video, cond_audio,
//   segments, n_segments, sigma_v, sigma_a, t_v, t_a, out_velocity, err)
// to DiTForwardArgs::forward().
//
// The adapter keeps a pointer to an IDiTBackend (not owned by default) and
// exposes take_backend / set_backend; a null backend => fail-closed
// "RealDiTAdapter: no backend (needs B70/SYCL or a CPU reference backend)".
//
// CFG: forward_step_cfg(hidden, ..., cfg_scale, neg_text_embed, neg_text_len,
//   lock_audio, out_velocity, err) runs the unconditional branch (when
//   cfg_scale > 1 and a negative embedding is supplied) and blends
//   v = v_pos + cfg_scale * (v_pos - v_neg), matching the Stage A CFG contract.
class RealDiTAdapter : public IDiT {
public:
    RealDiTAdapter() = default;
    explicit RealDiTAdapter(IDiTBackend* backend) : backend_(backend) {}
    ~RealDiTAdapter() override = default;
    RealDiTAdapter(const RealDiTAdapter&) = delete;
    RealDiTAdapter& operator=(const RealDiTAdapter&) = delete;

    void set_backend(IDiTBackend* backend) { backend_ = backend; }
    IDiTBackend* backend() const noexcept { return backend_; }

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override;
    bool forward_step(const float* hidden_device,
                      const float* text_embed_device, int32_t text_len,
                      const float* cond_video_device,
                      const float* cond_audio_device,
                      const H3SegmentDesc* segments, int32_t n_segments,
                      float sigma_v, float sigma_a,
                      float t_v, float t_a,
                      float* out_velocity_device,
                      std::string* err) override;

    // CFG-aware step: when cfg_scale > 1.0 and neg_text_embed is supplied,
    // runs the unconditional branch and blends with cfg_scale; otherwise
    // equivalent to forward_step().  lock_audio passes through to the backend.
    // This is the additive IDiT::forward_step_cfg hook (default impl on IDiT
    // calls forward_step twice and blends, so test doubles without CFG still
    // work).
    bool forward_step_cfg(const float* hidden_device,
                          const float* text_embed_device, int32_t text_len,
                          const float* neg_text_embed_device,
                          int32_t neg_text_len,
                          float cfg_scale, bool lock_audio,
                          const float* cond_video_device,
                          const float* cond_audio_device,
                          const H3SegmentDesc* segments, int32_t n_segments,
                          float sigma_v, float sigma_a,
                          float t_v, float t_a,
                          float* out_velocity_device,
                          std::string* err) override;

    // phase 45: CFG-aware step with the audio velocity out (additive hook on
    // IDiT; default implementation on IDiT calls forward_step_cfg and ignores
    // the audio out).  Implemented here: the positive/negative branches are
    // run exactly as forward_step_cfg, and when an audio velocity out is
    // supplied the backend's audio output (same args) is blended for the
    // audio rows only: audio is anchored to the positive branch when
    // lock_audio (v_a = v_pos_a), otherwise v_pos_a + cfg*(v_pos_a - v_neg_a).
    bool forward_step_cfg_audio(const float* hidden_device,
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
                                float* out_audio_velocity_device,
                                std::string* err) override;
    bool audio_velocity_supported() const override { return audio_numel_ > 0; }

    // phase 45: audio geometry / numel (audio latent [32,2,T_a]).
    void set_audio_geometry(int32_t audio_t, size_t audio_numel) {
        audio_t_ = audio_t;
        audio_numel_ = audio_numel;
    }
    // IDiT::configure_audio_geometry hook (pipeline tells the adapter the
    // audio latent geometry / numel once per run).
    void configure_audio_geometry(int32_t audio_t,
                                  size_t audio_numel) override {
        set_audio_geometry(audio_t, audio_numel);
    }
    size_t audio_numel() const noexcept { return audio_numel_; }
    int32_t audio_t() const noexcept { return audio_t_; }

    int32_t hidden_size() const override;
    bool is_staged() const override;
    void release() override;

    // Latent geometry / velocity numel: the IDiT::forward_step signature does
    // not carry the latent numel, so the caller (pipeline Stage A/B1) sets it
    // once from the Stage A geometry before the sampling loop.  CFG requires
    // it (the blend needs to know how many elements to blend).
    void set_latent_geometry(int32_t latent_t, int32_t latent_h,
                             int32_t latent_w, size_t hidden_numel) {
        latent_t_ = latent_t;
        latent_h_ = latent_h;
        latent_w_ = latent_w;
        hidden_numel_ = hidden_numel;
    }
    size_t hidden_numel() const noexcept { return hidden_numel_; }

    // IDiT::configure_latent_geometry hook (pipeline tells the adapter the
    // latent geometry / velocity numel once per run).
    void configure_latent_geometry(int32_t latent_t, int32_t latent_h,
                                   int32_t latent_w,
                                   size_t hidden_numel) override {
        latent_t_ = latent_t;
        latent_h_ = latent_h;
        latent_w_ = latent_w;
        hidden_numel_ = hidden_numel;
    }

    // Test/diagnostic hooks: counts + last args forwarded to the backend.
    int forward_calls() const noexcept { return forward_calls_; }
    int neg_calls() const noexcept { return neg_calls_; }
    const DiTForwardArgs& last_args() const noexcept { return last_args_; }

private:
    bool run_backend(const DiTForwardArgs& args, std::string* err);

    IDiTBackend* backend_ = nullptr;
    bool probed_ = false;
    bool staged_ = false;
    int32_t hidden_size_ = 5376;
    int32_t latent_t_ = 0, latent_h_ = 0, latent_w_ = 0;
    size_t hidden_numel_ = 0;
    int32_t audio_t_ = 0;
    size_t audio_numel_ = 0;    // 32*2*audio_t (0 = no audio stream)
    int forward_calls_ = 0;
    int neg_calls_ = 0;
    DiTForwardArgs last_args_{};
};

// ===========================================================================
// CpuReferenceDiTBackend — deterministic CPU backend (host tests only)
// ===========================================================================
//
// Small (no real weights, no GPU): a linear "velocity" model that
//   v[i] = a(hidden[i], t_v, t_a, sigma_v, sigma_a) + text_mix(text_embed, i)
// so adapter tests can assert:
//   * interface / lifecycle (probe -> stage -> forward -> release)
//   * fallback (no weights => probe/stage fail or succeed per flag)
//   * CFG: with neg_text_embed, v_cfg = v_pos + cfg*(v_pos - v_neg) differs
//     from v_pos by exactly cfg * (v_pos - v_neg)
//   * hidden_numel / out_velocity_numel consistency and timestep validation
class CpuReferenceDiTBackend : public IDiTBackend {
public:
    struct Config {
        int32_t hidden_size = 5376;
        double weight_a = 1.0;     // per-element velocity gain (deterministic)
        double text_gain = 1e-3;   // how much text_embed shifts the velocity
        bool require_probe = true; // false => probe always succeeds
        size_t plan_bytes = 64ull * 1024 * 1024;
    };
    CpuReferenceDiTBackend() = default;
    explicit CpuReferenceDiTBackend(const Config& cfg) : cfg_(cfg) {}
    ~CpuReferenceDiTBackend() override = default;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override;
    bool forward(const DiTForwardArgs& args, std::string* err) override;
    int32_t hidden_size() const override { return cfg_.hidden_size; }
    bool is_staged() const override { return staged_; }
    void release() override { probed_ = false; staged_ = false; }

    // Test hooks: count forward calls, last args (CFG wiring verification).
    int forward_calls() const noexcept { return forward_calls_; }
    const DiTForwardArgs& last_args() const noexcept { return last_args_; }
    int neg_branch_calls() const noexcept { return neg_calls_; }

private:
    Config cfg_;
    bool probed_ = false, staged_ = false;
    int forward_calls_ = 0;
    int neg_calls_ = 0;
    DiTForwardArgs last_args_{};
};

// ===========================================================================
// P6DiTBackend — device backend declaration (existing validated DiT impl)
// ===========================================================================
//
// Mapping to the existing validated DiT (xpu/phase6/p6_dit.cpp, phase13
// p13b_dit.cpp — both extern "C" device-only; need icpx -fsycl + oneDNN +
// B70, so this host build only declares the seam and reports needs B70/SYCL).
//
//   p6_open(ckpt, nlayers=50, with_top=1)            <-> probe()/stage()
//   p6_reset(h, S, M)                               <-> per shape forward
//   p6_upload(h, x_bf16, seg, M, tvals, cosf, sinf)  <-> hidden/latent upload
//   p6_embed_batch(h, kind, rows, n_rows, out)       <-> patch_proj / cond_proj
//   p6_text_rope(h, n_text, cosf, sinf)              <-> text position rope
//   p6_forward(h, vid_rows, nv, aud_rows, na, out_v, out_a, ms)
//                                                     <-> forward() velocity
//   p6_close(h)                                      <-> release()
//
// CFG = two p6_forward calls (cond + uncond) then
//   v = v_uncond + cfg_scale * (v_cond - v_uncond)
// (same as comfy/k-diffusion cfg; lock_audio => audio uses the uncond/cond
//  branch selected by lock_audio, matching the Stage A cfg/lock_audio contract).
// reuse_kv -> not yet used by p6; forwarded to the backend (Phase 44 TODO).
//
// Device-only: compiled only when XPU_DIT_BACKEND_P6 is defined AND the SYCL
// toolchain (-fsycl) is present.  On the host build this class is not linked;
// its header declaration documents the seam.
//
// Phase 45 (item 129): the header now declares the *real* implementation seam
// (not a stub).  The backend calls the validated p6/p13b DiT extern "C" API
// through a small host-testable C-ABI vtable (P6DiTRuntime), so:
//   * on the host build  -> runtime() == nullptr, every call fails closed with
//     "P6DiTBackend: needs B70/SYCL device backend (xpu/phase6/p6_dit.cpp ...)"
//     (identical behaviour to phase 43);
//   * on the B70 SYCL build with -DXPU_DIT_BACKEND_P6=ON and libp6dit linked
//     (target xpu_p6dit_sycl) -> runtime() returns the p13b (fp) or p6 (dense)
//     extern "C" runtime (xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp).
// The DiT mathematics / parameters are unchanged: the backend only maps
// DiTForwardArgs -> p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward
// (p13b_forward_fp for the fp path).  The mapping is documented in
// XPU_PORT_PHASE45.md.
//
// The runtime vtable is a POD of function pointers (no SYCL types here), so
// host C++20 can compile and unit-test the whole argument mapping with a fake
// runtime; only the real runtime (SYCL TU) touches oneDNN / device queues.
struct P6DiTSegment {
    int32_t start = 0, stop = 0, mod_row = 0;   // mod_row = t_row*3 + tag
};
struct P6DiTRuntime {
    // A vtable of plain function pointers (no SYCL types).  The runtime
    // opens the p6/p13b handle lazily: open() returns 0 on success and the
    // runtime fills its own opaque state; `user` is passed to every call
    // (host tests use a fake runtime with a static state pointer).  Exactly
    // one of forward / forward_fp must be set; forward_fp (p13b, exact-bf16
    // validated path) is preferred when both are present.
    int (*open)(void** user_io, const char* ckpt, int nlayers, int with_top,
                std::string* err) = nullptr;
    int (*close)(void* user) = nullptr;
    int (*reset)(void* user, int S, int M) = nullptr;
    int (*upload)(void* user, const void* x_bf16, const int32_t* seg,
                  int nseg, int M, const float* tvals,
                  const float* cosf, const float* sinf) = nullptr;
    int (*embed_batch)(void* user, int kind, const void* rows, int n_rows,
                       void* out_bf16, double* ms) = nullptr;
    int (*text_rope)(void* user, int n_text, const float* cosf,
                     const float* sinf) = nullptr;
    int (*forward)(void* user, const int32_t* vid_rows, int nv,
                   const int32_t* aud_rows, int na, void* out_video_f32,
                   void* out_audio_f32, double* ms) = nullptr;
    int (*forward_fp)(void* user, const int32_t* vid_rows, int nv,
                      const int32_t* aud_rows, int na, void* out_video_f32,
                      void* out_audio_f32, double* ms) = nullptr;
    const char* (*last_error)(void* user) = nullptr;
    // phase 46 (item 132): checkpoint rope.inv_freq [16] f32 (optional).  The
    // runtime reads it from the safetensors header when it opens the
    // checkpoint; returns true and fills inv_freq when present.  When the
    // runtime does not provide it, P6DiTBackend needs set_rope_inv_freq()
    // (host tests) and otherwise fails closed on forward (a zero RoPE table
    // would silently disable RoPE).
    bool (*rope_inv_freq)(void* user, float* inv_freq16) = nullptr;
    // phase 47 (item 134): plan measurement callback (optional).  Returns the
    // runtime actual device bytes for the open handle (weights + p13b fp
    // scratch + p6 activation workspace for (S, M); 0 => unknown).  The real
    // SYCL runtime reads the safetensors header (weights bytes) and adds the
    // p13b scratch (wscratch + hmat) and the p6 workspace sizing formula.
    // Host tests inject a fake runtime whose plan_device_bytes returns a
    // deterministic value.  When absent, P6DiTBackend::plan_device_bytes
    // falls back to the phase-45 conservative constant.
    // (phase 47) the callback takes the checkpoint path so the plan can be
    // measured at probe time (host-only header scan, no device open).
    size_t (*plan_device_bytes)(void* user, const char* ckpt, int32_t S,
                                int32_t M) = nullptr;
    void* user = nullptr;          // opaque runtime state (p6 handle etc.)
};

// Runtime accessors implemented by the SYCL TU (dit_p6_sycl_runtime.cpp):
//   p6dit_runtime_available() — true on the B70 SYCL build;
//   p6dit_runtime()           — the process-wide p6/p13b runtime (or nullptr).
// Declared weak on purpose: a host build that does not compile the SYCL TU
// simply sees nullptr (no link error).
extern "C" bool p6dit_runtime_available() __attribute__((weak));
extern "C" const P6DiTRuntime* p6dit_runtime() __attribute__((weak));

// ===========================================================================
// Phase 46 (item 132): P6DiTBackend RoPE tables (runtime fill)
// ===========================================================================
//
// The validated DiT (xpu/phase6/p6_dit.cpp p6_upload) consumes per-row cos/sin
// tables [S, 48] f32 (3 position axes x 16 rotary dims, split-half RoPE, ROT_DIM
// = 96) and the text-row tables [text_len, 48] via p6_text_rope.  Phase 45
// passed cosf = sinf = nullptr to p6_upload (zero tables => no RoPE).  Phase 46
// fills the tables here, on the host, from
//   * the checkpoint rope.inv_freq [16] f32 (read by the runtime/SYCL side),
//   * the latent geometry (text_len, latent_t/h/w, audio_t) and the validated
//     PackedLayout position grid: text rows are (t=arange(text_len), h=0, w=0),
//     audio rows are channel-major stereo (t advances, w pinned to the frame
//     grid extremes, h=0), video rows are the 2x2-patch frame grid (t from the
//     video t-spans, h/w from the area-normalised frame grid) with the cursor
//     offset = text_len + audio_rows (the target-audio segment precedes video).
// All math is float64 like xpu/phase6/p6_layout.py (rope_cos_sin), so the
// tables are identical to the validated Python orchestrator's.
constexpr int32_t kP6RoPEHalf = 16;              // inv_freq [16]
constexpr int32_t kP6RoPEDim = 3 * kP6RoPEHalf;  // cos/sin [S, 48] per row
constexpr int32_t kP6RoPEAxes = 3;

// The PackedLayout position grid for the T2VA layout [text | audio | video]
// (no cond rows): positions [S, 3] float64 per packed row (t, h, w), and the
// text-row positions [text_len, 3] float64 (t=arange, h=0, w=0).
struct P6RoPEPlan {
    std::vector<double> positions;       // [rows, 3] float64
    int32_t rows = 0;
    std::vector<double> text_positions;  // [text_rows, 3] float64
    int32_t text_rows = 0;
};

// Build the PackedLayout position grid (validated p6_layout.py semantics).
// Returns false (err) on invalid geometry.
bool p6_rope_positions(int32_t text_len, int32_t latent_t, int32_t latent_h,
                       int32_t latent_w, int32_t audio_t, P6RoPEPlan* out,
                       std::string* err);

// cos/sin [rows, 48] f32 tables from positions + inv_freq [16]
// (rope_cos_sin): per_axis = pos[:, axis] * inv_freq[j]; half = concat(axes);
// cos = cos(half), sin = sin(half).
// Same, but with the caller's segment table: cond rows (CondVideo / RefAudio)
// get the validated cond position grid (CondVideo = keyframe-style cond block
// at cond_t = text_len + FRAME_RESCALE * sub_index; RefAudio = audio grid at
// cursor = text_len).
struct DiTForwardArgs;
bool p6_rope_positions_segments(const DiTForwardArgs& args, int32_t audio_t,
                                P6RoPEPlan* out, std::string* err);

bool p6_rope_cos_sin(const std::vector<double>& positions, int32_t rows,
                     const float* inv_freq16, std::vector<float>* cosf,
                     std::vector<float>* sinf, std::string* err);

// Hidden sizes / row widths of the validated H3 DiT (xpu/phase6/p6_dit.cpp
// HIDDEN / VIDEO_OUT / AUDIO_OUT): video latent rows are 96 floats, audio
// latent rows are 32 floats; the model hidden size is 5376.
constexpr int32_t kP6DiTHidden = 5376;
constexpr int32_t kP6DiTVideoPatch = 96;   // 24 channels * 2 * 2 patch
constexpr int32_t kP6DiTAudioPatch = 32;

class P6DiTBackend : public IDiTBackend {
public:
    explicit P6DiTBackend(const P6DiTRuntime* runtime = nullptr);
    ~P6DiTBackend() override;
    P6DiTBackend(const P6DiTBackend&) = delete;
    P6DiTBackend& operator=(const P6DiTBackend&) = delete;

    // Bind a runtime (host tests inject a fake; nullptr => resolve
    // p6dit_runtime() weakly; still nullptr on a host build => fail-closed).
    void set_runtime(const P6DiTRuntime* rt);
    const P6DiTRuntime* runtime() const;
    // Runtime state (after open) — used by the SYCL runtime and by tests.
    void* runtime_user() const;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override;
    bool forward(const DiTForwardArgs& args, std::string* err) override;
    int32_t hidden_size() const override { return kP6DiTHidden; }
    bool is_staged() const override;
    void release() override;

    // Diagnostics for tests / host callers.
    bool has_runtime() const;
    int nlayers() const;
    int runtime_calls() const;

    // phase 46 (item 132): checkpoint rope.inv_freq [16] f32.  The SYCL
    // runtime reads it from the safetensors header at open(); on the host the
    // tests inject it with set_rope_inv_freq().  rope_inv_freq_ok() tells
    // whether the RoPE tables can be filled.
    bool set_rope_inv_freq(const float* inv_freq16);
    bool rope_inv_freq_ok() const;
    // phase 46: audio latent frames (audio_t = audio_rows / 2) for the RoPE
    // audio row grid.  The seam's DiTForwardArgs.audio_t is used when set;
    // this is the fallback the pipeline sets once via the adapter.
    void set_audio_frames(int32_t audio_t);
    // phase 46: RoPE tables built for the last forward (diagnostics / tests):
    // cos/sin [S,48] as passed to the runtime upload(); text cos/sin
    // [text_len,48] as passed to text_rope().  Empty until a forward with a
    // valid inv_freq ran.
    const std::vector<float>& last_rope_cos() const;
    const std::vector<float>& last_rope_sin() const;
    const std::vector<float>& last_text_rope_cos() const;
    const std::vector<float>& last_text_rope_sin() const;
    bool last_text_rope_uploaded() const;
    // phase 46: audio-tail + cond-row interface: report the packed layout the
    // backend uses for the given latent geometry (rows and segments) without
    // touching the device; returns false (err) on invalid geometry.
    struct LayoutInfo {
        int32_t seq_len = 0;   // S = text_len + cond_rows + audio_rows + video_rows
        int32_t video_rows = 0;
        int32_t audio_rows = 0;
        int32_t cond_video_rows = 0;
        int32_t cond_audio_rows = 0;
        int32_t text_rows = 0;
        int32_t M = 0;         // unique-t table size
        int32_t n_segments = 0;
    };
    bool describe_layout(const DiTForwardArgs& args, LayoutInfo* out,
                         std::string* err) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace xpu_pipeline
