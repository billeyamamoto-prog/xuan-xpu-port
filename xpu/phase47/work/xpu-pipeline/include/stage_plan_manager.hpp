// stage_plan_manager.hpp — phase 42: staged VRAM plan manager + stage data
// structures for the standalone pipeline (Stage A input stage and Stage B/C/D
// conditions / interfaces).
//
// This header is the single place that names the per-stage device residency
// strategy and exposes host-testable helpers:
//   * StagePlanManager — wraps PipelineStagePlan + StageTransitionLog, and
//     implements load/unload/reuse of module residency: a stage's modules are
//     loaded only for the duration of that stage and released at the stage
//     boundary; persistent buffers (latents, text_embed) are accounted once.
//   * StageAInput / StageAConditions — the data structure passed from Stage A
//     into Stage B (DiT) and inherited by C/D: text_embed + CFG negative
//     branch + cond video/audio latents + segments + sampler schedule.
//   * IDiTPlaceholder — the DiT (IDiT) interface definition / placeholder
//     used by host tests: a synthetic velocity function (returns zeros or a
//     deterministic pattern) so the pipeline data flow can be validated on
//     CPU without a real DiT module. This is the explicit "DiT placeholder"
//     interface item 126 asks for (Phase 43 implements the real DiT P0).
//   * VAE adapter seams: VideoVaeDecoderAdapter / AudioVaeEncoderAdapter
//     declarations (pure virtual seam interfaces + host placeholders that
//     report "needs B70/SYCL" until the real modules are wired in Phase 43).
//
// Original code, Apache-2.0. Host C++20 only; no DPC++, no GPU, no weights.
// Safety: fail-closed (budget overflow / missing module => error, never a
// silent fallback); existing module interfaces in module_interfaces.hpp are
// not modified (additive only).
#pragma once

#include "module_interfaces.hpp"
#include "pipeline_stages.hpp"

#include <cstdint>
#include <cstddef>
#include <map>
#include <string>
#include <vector>
#include <memory>

namespace xpu_pipeline {

// ===========================================================================
// Stage A input + conditions data structure (Stage A -> B/C/D seam)
// ===========================================================================
//
// StageAInput is the validated input contract (prompt, tokens, config).
// StageAConditions is what Stage B (DiT) consumes and C/D inherit:
//   * text_embed [S, hidden] f32 (TE output; host-visible copy for host tests)
//   * neg_text_embed (CFG unconditional branch; empty when cfg == 1.0)
//   * cond_video_latent / cond_audio_latent (ref media, optional)
//   * segments (H3SegmentDesc packed flat)
//   * sigmas_v / sigmas_a (sampler schedule, CPU)
//   * latent geometry (latent_t/h/w, video_numel, audio_numel)
//   * mem (StageMemoryRequirements, for the staged plan)
struct StageAInput {
    StageARequest req;
    std::vector<int32_t> token_ids;
    std::vector<int32_t> neg_token_ids;
    std::vector<int64_t> mrope_pos;   // [3, S]
    bool valid = false;
    std::string error;
};

struct StageAConditions {
    // CFG: cfg == 1.0 => identity (no unconditional pass, only one branch).
    float cfg = 1.0f;
    bool cfg_active = false;
    // text condition (prompt branch)
    std::vector<float> text_embed;        // [S, hidden] f32
    int32_t text_len = 0;
    int32_t hidden_size = 0;
    bool te_encoded = false;
    bool te_stub = false;
    // negative / unconditional branch (CFG only)
    std::vector<float> neg_text_embed;
    int32_t neg_text_len = 0;
    // cond video/audio latents (ref media; empty for plain T2VA)
    std::vector<float> cond_video_latent;
    std::vector<float> cond_audio_latent;
    int32_t cond_video_t = 0, cond_video_h = 0, cond_video_w = 0;
    int32_t cond_audio_t = 0;
    // packed layout segments (flat [start,stop,kind,sub] x n)
    std::vector<int32_t> segments;
    int32_t n_segments = 0;
    // sampler schedule (CPU, built in Stage A)
    std::vector<float> sigmas_v, sigmas_a;
    int32_t total_steps = 0;
    // latent geometry + memory requirements
    int32_t latent_t = 0, latent_h = 0, latent_w = 0;
    size_t video_numel = 0, audio_numel = 0;
    StageMemoryRequirements mem;
    // Chain everything from StageAOutput (the stage-A result).
    static StageAConditions from_stage_a(const StageAOutput& a);
};

// ===========================================================================
// Stage boundary buffer allocator seam (phase 43)
// ===========================================================================
//
// Phase 42 left "stage boundary device buffer malloc/free" unwired: prepare()
// allocated one Stage A buffer and the Stage B1/B2/D buffers were never
// allocated.  This seam makes the stage boundary explicit and host-testable:
//
//   StageBufferAllocator  abstract device-buffer allocator:
//       alloc(name, bytes) -> handle (opaque)  /  free(handle)
//     HostStubStageBufferAllocator — host malloc/free (no GPU, host tests).
//     SyclStageBufferAllocator     — sycl::malloc_device / sycl::free bound to
//                                    a queue (device; declared in the .hpp,
//                                    implemented in the .cpp guarded by the
//                                    sycl_compat host stub or real SYCL).
//
//   StagePlanManager::set_allocator(allocator) — when set, load_stage()
//   allocates the stage backend buffer (stage.resident_bytes rounded to the
//   allocator alignment) and finish_stage() frees it ("modules released" at
//   the stage boundary).  Persistent buffers (stage.retention_bytes) are
//   accounted once by the plan and not re-allocated per stage.
//
// Failure semantics: alloc failure => fail-closed (load_stage returns false
// with err; the transition is not recorded), free(nullptr) is a no-op.
class StageBufferAllocator {
public:
    virtual ~StageBufferAllocator() = default;
    // Allocate a device buffer of `bytes` (name is diagnostic only).
    // Returns nullptr on failure (err set); 0-byte requests may return a
    // non-null sentinel.
    virtual void* alloc(const std::string& name, size_t bytes,
                        std::string* err) = 0;
    virtual void free(void* handle) = 0;
    virtual size_t alignment() const { return 256; }
};

// Host-allocator (malloc/free) — no GPU, for host tests and the host path.
class HostStubStageBufferAllocator : public StageBufferAllocator {
public:
    void* alloc(const std::string& name, size_t bytes,
                std::string* err) override;
    void free(void* handle) override;
    int alloc_calls() const noexcept { return alloc_calls_; }
    int free_calls() const noexcept { return free_calls_; }
    size_t peak_bytes() const noexcept { return peak_bytes_; }
    size_t live_bytes() const noexcept { return live_bytes_; }

private:
    int alloc_calls_ = 0;
    int free_calls_ = 0;
    size_t peak_bytes_ = 0;
    size_t live_bytes_ = 0;
    std::map<void*, size_t> alloc_sizes_;
};

// SYCL device allocator (sycl::malloc_device / sycl::free).  On the host stub
// (no real DPC++) sycl_compat maps these to malloc/free, so this is also
// CPU-safe; on B70 it allocates real device USM.  queue_ may be null => alloc
// fails with "no queue bound".
class SyclStageBufferAllocator : public StageBufferAllocator {
public:
    explicit SyclStageBufferAllocator(sycl::queue* q = nullptr) : q_(q) {}
    void bind_queue(sycl::queue& q) noexcept { q_ = &q; }
    void* alloc(const std::string& name, size_t bytes,
                std::string* err) override;
    void free(void* handle) override;

private:
    sycl::queue* q_ = nullptr;
};

// ---------------------------------------------------------------------------
// Phase 46 (item 132): host-visible (pinned) SYCL allocator for the Stage D
// PCM path.  sycl::malloc_host gives host-visible USM that the device kernel
// can write and the host (HostMux) can read without an extra copy; the
// Stage D PCM buffer is allocated with this allocator when a queue is bound
// (PCM is small: 2*T_a*800*4 bytes = 128 KB per latent frame).  fallback
// (q_ == nullptr): host malloc.  Same failure semantics as the other
// allocators (nullptr + err on failure; free(nullptr) no-op).
// ---------------------------------------------------------------------------
class SyclStageHostBufferAllocator : public StageBufferAllocator {
public:
    explicit SyclStageHostBufferAllocator(sycl::queue* q = nullptr) : q_(q) {}
    void bind_queue(sycl::queue& q) noexcept { q_ = &q; }
    void* alloc(const std::string& name, size_t bytes,
                std::string* err) override;
    void free(void* handle) override;
    bool host_visible() const noexcept { return true; }

private:
    sycl::queue* q_ = nullptr;
};

// ---------------------------------------------------------------------------
// Phase 46 (item 132): host-visible PCM copy for the audio decode -> mux path.
//
// The audio VAE decode writes PCM into a device buffer (allocated through the
// Stage D allocator).  HostMux (xpu_missing::Muxer) reads PCM on the host, so
// the pipeline needs a host-visible copy: either the PCM buffer itself is
// host-visible (SyclStageHostBufferAllocator -> sycl::malloc_host: the kernel
// can write it directly), or a device PCM buffer is copied to a host-visible
// staging buffer with "PcmHostCopy" (queue memcpy + wait).
//
// pcm_copy_device_to_host(): copies `samples` floats from a device PCM pointer
// to a host-visible destination (caller-allocated; must be host-visible USM or
// plain host memory).  Wait: the copy is synchronous (in-order queue).
// On the host stub (q == nullptr) the copy is a plain memcpy.
// Returns false + err on null pointers / copy failure.  The queue overload is
// the one the SYCL path uses; the no-queue overload is the host stub.
bool pcm_copy_device_to_host(const float* device_pcm, float* host_pcm,
                             size_t samples, std::string* err);
bool pcm_copy_device_to_host(sycl::queue* q, const float* device_pcm,
                             float* host_pcm, size_t samples,
                             std::string* err);

// ===========================================================================
// Stage plan manager (load / unload / reuse per stage)
// ===========================================================================
class StagePlanManager {
public:
    StagePlanManager() = default;

    // Install a validated staged plan (compute_stage_plan must have succeeded;
    // a plan that does not fit is rejected here — fail-closed).
    bool install(const PipelineStagePlan& plan, std::string* err = nullptr);

    // Run the whole plan through the transition state machine: for each stage
    // in order: load (modules resident) -> enter -> finish (unload modules,
    // keep persistent buffers). Returns false on the first bad transition.
    bool run_all_stages(std::string* err = nullptr);

    // Load / enter / finish a single stage by kind (must be in plan order).
    bool load_stage(StageKind kind, std::string* err = nullptr);
    // phase 47: record the load transition WITHOUT allocating a stage buffer.
    // Used for modules that manage their own device memory (the P6 DiT
    // runtime allocates its weights/workspace itself; the measured plan is
    // accounting, not a caller arena) -> avoids allocating the plan buffer on
    // top of the runtime's own weights (no double count in the 32 GiB budget).
    bool load_stage_without_buffer(StageKind kind, std::string* err = nullptr);
    bool enter_stage(StageKind kind, std::string* err = nullptr);
    bool finish_stage(StageKind kind, std::string* err = nullptr);

    const PipelineStagePlan& plan() const noexcept { return plan_; }
    const StageTransitionLog& log() const noexcept { return log_; }
    bool installed() const noexcept { return installed_; }
    size_t peak_resident_bytes() const noexcept { return log_.peak_resident_bytes(); }
    size_t persistent_bytes() const noexcept { return log_.persistent_bytes(); }

    // phase 43: stage boundary buffer allocator.  When set, load_stage()
    // allocates the stage backend buffer (resident_bytes) and finish_stage()
    // frees it.  allocator is NOT owned by the manager.  Passing nullptr
    // disables buffer allocation (phase 42 behaviour: transition log only).
    void set_allocator(StageBufferAllocator* allocator) noexcept {
        allocator_ = allocator;
    }
    StageBufferAllocator* allocator() const noexcept { return allocator_; }
    // Buffers allocated by the last load_stage() (one per loaded stage, freed
    // at finish_stage).  handle_for(kind) returns nullptr when not allocated.
    void* buffer_for(StageKind kind) const noexcept;
    size_t buffer_bytes_for(StageKind kind) const noexcept;
    // Free every live stage buffer (called by install()/reset of the plan).
    void free_all_buffers() noexcept;

private:
    struct StageBuffer {
        StageKind kind;
        void* handle = nullptr;
        size_t bytes = 0;
    };

    PipelineStagePlan plan_;
    StageTransitionLog log_;
    bool installed_ = false;
    StageBufferAllocator* allocator_ = nullptr;
    std::vector<StageBuffer> buffers_;
};

// ===========================================================================
// DiT placeholder (IDiT interface definition / host placeholder)
// ===========================================================================
//
// Host-only deterministic "velocity = 0" DiT: accepts the IDiT interface so
// the Stage A -> B1 -> sampler data flow can be exercised on CPU. It reports
// needs_b70=false and succeeds so host tests can validate the full data flow
// (tokenize -> Stage A -> B1 loop -> sampler), independent of the real DiT
// module (Phase 43). The real DiT (xpu-dit P0) must replace it; the interface
// itself is unchanged (IDiT in module_interfaces.hpp).
class DiTPlaceholder : public IDiT {
public:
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
    int32_t hidden_size() const override { return hidden_size_; }
    bool is_staged() const override { return staged_; }
    void release() override;

private:
    bool probed_ = false, staged_ = false;
    int32_t hidden_size_ = 5376;
};

// ===========================================================================
// VAE adapter seams (Phase 43: VideoVaeDecoderAdapter / AudioVaeEncoderAdapter)
// ===========================================================================
//
// Phase 40 gap analysis: HostVideoVaeAdapter::decode() is encoder-only and
// returns "needs B70/SYCL"; AudioVae encode adapter is missing. These are
// the *seam declarations* for Phase 43 (no real implementation here):
//   * IVideoVaeDecoder — wraps VideoVaeDecoderXpu::decode(d_z, d_rgb_out,
//     t_lat, h_lat, w_lat, d_workspace, workspace_bytes, err) incl. the
//     workspace plan (plan_workspace_bytes) and the latent shape mapping
//     [1,24,T,H/16,W/16] <-> pipeline latent_t/h/w.
//   * IAudioVaeEncoder — wraps AudioVaeXpu::encode (xpu-av-vd, validated
//     p15/p29) for reference audio.
// Both are pure virtual seams + a host placeholder (needs B70/SYCL) so the
// pipeline can accept them without touching validated module internals.

class IVideoVaeDecoder {
public:
    virtual ~IVideoVaeDecoder() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_workspace_bytes(int32_t latent_t, int32_t latent_h,
                                        int32_t latent_w) const = 0;
    virtual bool decode(const float* latent_ncthw, int32_t latent_t,
                        int32_t latent_h, int32_t latent_w,
                        void* d_workspace, size_t workspace_bytes,
                        float* out_rgb_device, std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
    // phase 47 (item 134): additive default = vendor decode output frame plan
    // for t_lat latent frames (VideoVaeDecoderXpu::decode_output_frames).  The
    // real adapter overrides it; placeholders keep 1 frame (still).
    virtual int32_t output_frames(int32_t t_lat) const {
        return t_lat == 1 ? 1 : (t_lat > 0 ? t_lat : 0);
    }
    // phase 47: stage the decoder weights into a caller-provided device
    // buffer (default accepts nullptr/0: host placeholder).
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) {
        (void)device_buffer; (void)device_bytes;
        if (err) err->clear();
        return true;
    }
    // phase 47: device bytes plan (weights + one tile decode workspace) for
    // the stage plan (0 = unknown / placeholder).  The real adapter reports
    // VideoVaeDecoderXpu::plan_device_bytes(1, clip_latent_t, h, w).
    virtual size_t plan_device_bytes(int32_t latent_t, int32_t latent_h,
                                     int32_t latent_w) const {
        (void)latent_t; (void)latent_h; (void)latent_w;
        return 0;
    }
};

class IAudioVaeEncoder {
public:
    virtual ~IAudioVaeEncoder() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_device_bytes(int32_t batch, int32_t stereo_ch,
                                     int32_t latent_frames) const = 0;
    virtual bool encode(const float* pcm, int32_t num_samples,
                        float* out_latent_device, int32_t& out_c,
                        int32_t& out_stereo, int32_t& out_t,
                        std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// Host placeholders: report "needs B70/SYCL" on the device calls, succeed on
// probe/plan (0 plan on host) so the seam can be exercised in host tests.
class VideoVaeDecoderPlaceholder : public IVideoVaeDecoder {
public:
    bool probe(const std::string&, std::string* err) override;
    size_t plan_workspace_bytes(int32_t, int32_t, int32_t) const override;
    bool decode(const float*, int32_t, int32_t, int32_t, void*, size_t,
                float*, std::string* err) override;
    bool is_staged() const override { return staged_; }
    void release() override { staged_ = false; }

private:
    bool staged_ = false;
};

class AudioVaeEncoderPlaceholder : public IAudioVaeEncoder {
public:
    bool probe(const std::string&, std::string* err) override;
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override;
    bool encode(const float*, int32_t, float*, int32_t&, int32_t&, int32_t&,
                std::string* err) override;
    bool is_staged() const override { return staged_; }
    void release() override { staged_ = false; }

private:
    bool staged_ = false;
};

}  // namespace xpu_pipeline
