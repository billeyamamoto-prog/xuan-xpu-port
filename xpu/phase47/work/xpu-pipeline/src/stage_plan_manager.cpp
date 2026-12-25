// stage_plan_manager.cpp — phase 42 stage plan manager, StageAConditions,
// DiT placeholder and VAE adapter seams (host-only, no device).
//
// Original code, Apache-2.0. No GPU, no weights. Fail-closed: invalid plans
// are rejected, bad transitions return an error.
#include "stage_plan_manager.hpp"

#include "sycl_compat.hpp"

#include <cstdlib>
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
// Stage boundary buffer allocator seam (phase 43)
// ===========================================================================
void* HostStubStageBufferAllocator::alloc(const std::string& name, size_t bytes,
                                          std::string* err) {
    (void)name;
    ++alloc_calls_;
    // Round up to the alignment (256) and keep at least 1 byte so a 0-byte
    // resident stage still yields a non-null handle.
    const size_t rounded = ((bytes + alignment() - 1) / alignment()) * alignment();
    void* p = std::malloc(rounded == 0 ? alignment() : rounded);
    if (!p) {
        fail(err, "HostStubStageBufferAllocator: malloc failed (" +
                      std::to_string(bytes) + " bytes)");
        return nullptr;
    }
    live_bytes_ += rounded;
    alloc_sizes_[p] = rounded;
    if (live_bytes_ > peak_bytes_) peak_bytes_ = live_bytes_;
    return p;
}
void HostStubStageBufferAllocator::free(void* handle) {
    if (!handle) return;
    ++free_calls_;
    // live_bytes_ bookkeeping: remember the allocation size in a map so we
    // can subtract it.  (Host allocator only; trivial map is fine.)
    auto it = alloc_sizes_.find(handle);
    if (it != alloc_sizes_.end()) {
        live_bytes_ -= it->second;
        alloc_sizes_.erase(it);
    }
    std::free(handle);
}

void* SyclStageBufferAllocator::alloc(const std::string& name, size_t bytes,
                                      std::string* err) {
    (void)name;
    if (!q_) {
        fail(err, "SyclStageBufferAllocator: no queue bound");
        return nullptr;
    }
    const size_t rounded = ((bytes + alignment() - 1) / alignment()) * alignment();
    void* p = sycl::malloc_device(rounded == 0 ? alignment() : rounded, *q_);
    if (!p) {
        fail(err, "SyclStageBufferAllocator: sycl::malloc_device failed (" +
                      std::to_string(bytes) + " bytes)");
        return nullptr;
    }
    return p;
}
void SyclStageBufferAllocator::free(void* handle) {
    if (handle && q_) sycl::free(handle, *q_);
}

// ---------------------------------------------------------------------------
// Phase 46 (item 132): host-visible (pinned) allocator + PCM copy
// ---------------------------------------------------------------------------
void* SyclStageHostBufferAllocator::alloc(const std::string& name, size_t bytes,
                                          std::string* err) {
    (void)name;
    const size_t rounded = ((bytes + alignment() - 1) / alignment()) * alignment();
    const size_t n = rounded == 0 ? alignment() : rounded;
    void* p = nullptr;
    if (q_) {
        p = sycl::malloc_host(n, *q_);
    } else {
        p = std::malloc(n);
    }
    if (!p) {
        fail(err, "SyclStageHostBufferAllocator: host-visible allocation failed (" +
                      std::to_string(bytes) + " bytes)");
        return nullptr;
    }
    return p;
}
void SyclStageHostBufferAllocator::free(void* handle) {
    if (!handle) return;
    if (q_) sycl::free(handle, *q_);
    else std::free(handle);
}

bool pcm_copy_device_to_host(const float* device_pcm, float* host_pcm,
                             size_t samples, std::string* err) {
    return pcm_copy_device_to_host(nullptr, device_pcm, host_pcm, samples, err);
}

bool pcm_copy_device_to_host(sycl::queue* q, const float* device_pcm,
                             float* host_pcm, size_t samples,
                             std::string* err) {
    if (!device_pcm || !host_pcm) {
        fail(err, "pcm_copy_device_to_host: null PCM pointer");
        return false;
    }
    if (samples == 0) return true;
    if (q) {
        // device -> host-visible USM (in-order queue => wait() is enough)
        q->memcpy(host_pcm, device_pcm, samples * sizeof(float));
        q->wait();
    } else {
        std::memcpy(host_pcm, device_pcm, samples * sizeof(float));
    }
    if (err) err->clear();
    return true;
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
    if (installed_) free_all_buffers();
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
        if (s.kind != kind) continue;
        // phase 43: allocate the stage backend buffer at the stage boundary
        // BEFORE recording the transition (alloc failure => stage stays
        // Unloaded, fail-closed).  allocator_ null => phase-42 behaviour.
        void* buf = nullptr;
        if (allocator_) {
            buf = allocator_->alloc(s.name, s.resident_bytes, err);
            if (!buf) return false;  // fail-closed; load_stage not recorded
        }
        if (!log_.load_stage(s, err)) {
            if (allocator_ && buf) allocator_->free(buf);
            return false;
        }
        if (allocator_) {
            buffers_.push_back(StageBuffer{kind, buf, s.resident_bytes});
        }
        return true;
    }
    return fail(err, "stage not in plan");
}

bool StagePlanManager::load_stage_without_buffer(StageKind kind,
                                                 std::string* err) {
    if (!installed_) return fail(err, "stage plan not installed");
    for (const auto& s : plan_.stages) {
        if (s.kind != kind) continue;
        return log_.load_stage(s, err);
    }
    return fail(err, "stage not in plan");
}

bool StagePlanManager::enter_stage(StageKind kind, std::string* err) {
    return log_.enter_stage(kind, err);
}

bool StagePlanManager::finish_stage(StageKind kind, std::string* err) {
    if (!log_.finish_stage(kind, err)) return false;
    // Stage boundary: free the stage's backend buffer (modules released,
    // persistent buffers kept).
    for (auto it = buffers_.begin(); it != buffers_.end(); ++it) {
        if (it->kind == kind) {
            if (allocator_ && it->handle) allocator_->free(it->handle);
            buffers_.erase(it);
            break;
        }
    }
    return true;
}

void StagePlanManager::free_all_buffers() noexcept {
    for (auto& b : buffers_) {
        if (allocator_ && b.handle) allocator_->free(b.handle);
    }
    buffers_.clear();
}

void* StagePlanManager::buffer_for(StageKind kind) const noexcept {
    for (const auto& b : buffers_) {
        if (b.kind == kind) return b.handle;
    }
    return nullptr;
}
size_t StagePlanManager::buffer_bytes_for(StageKind kind) const noexcept {
    for (const auto& b : buffers_) {
        if (b.kind == kind) return b.bytes;
    }
    return 0;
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
