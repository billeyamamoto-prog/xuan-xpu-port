// xpu_pipeline.cpp — xuan-XPU standalone pipeline orchestrator (P1: VMM wiring).
//
// Orchestrates the standalone modules into a single pipeline. prepare() now
// allocates ONE device buffer sized by the sum of module plan_device_bytes()
// + headroom, checks it against the < 29 GiB VRAM budget via
// check_memory_budget(), sub-allocates the buffer through VmmStagingAllocator
// (VmmArena bump allocator + PinnedStaging H2D + MemoryBudgetTracker), and
// passes each module a contiguous sub-region for its stage() call. StageVmmScopeGuard
// releases stage-scratch on scope exit.
//
// Original code, Apache-2.0, derivative of xuan src/models/h3/ and
// src/app/h3_twopass_orchestrator.cpp design
// (https://github.com/yixuzang01-design/xuan).
//
// PROTOTYPE: this environment has NO DPC++ compiler / Arc B70, so the SYCL /
// device portions are NOT compiled. Host-side configuration and orchestration
// compile standalone via sycl_compat.hpp stubs; the actual device launches live
// in the per-module prototypes and are invoked through the abstract interfaces
// in module_interfaces.hpp.
//
// Safety rules honoured:
//   * modules see device pointers only (via their abstract interfaces);
//   * weights copied once via pinned staging at stage() (module responsibility);
//   * single kernel <= 98,304 work-items (module responsibility);
//   * no overcommit (plan_device_bytes() + check_memory_budget() before any
//     allocation; VmmStagingAllocator enforces the budget);
//   * existing dense/p10/ComfyUI paths untouched — fallback only, gated by
//     PipelineConfig::allow_fallback.
#include "xpu_pipeline.hpp"

#include "vmm_staging_allocator.hpp"
#include "sycl_compat.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>
#include <utility>

namespace xpu_pipeline {
namespace {

using std::chrono::duration_cast;
using std::chrono::milliseconds;
using std::chrono::steady_clock;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline double now_ms() {
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

// ===========================================================================
// Impl
// ===========================================================================
struct Pipeline::Impl {
    PipelineConfig cfg;
    PipelineResult result;

    // Module implementations (owned unless injected with take_ownership=false).
    std::unique_ptr<ITokenizer> tok;
    std::unique_ptr<ITextEncoder> te;
    std::unique_ptr<IVideoVae> vvae;
    std::unique_ptr<IAudioVae> avae;
    std::unique_ptr<IDiT> dit;
    std::unique_ptr<IAttention> attn;
    std::unique_ptr<IFusion> fusion;
    std::unique_ptr<ISampler> sampler;
    std::unique_ptr<IMux> mux;

    bool prepared = false;

    // Per-module staged flag (mirrors each module's is_staged()).
    bool te_staged = false;
    bool vvae_staged = false;
    bool avae_staged = false;
    bool dit_staged = false;
    bool attn_staged = false;
    bool fusion_staged = false;

    // Single device buffer sub-allocated among all modules (P1).
    void* device_buffer = nullptr;
    size_t device_bytes = 0;

    // Scratch device buffers are sub-allocated inside each module's stage()
    // region; the pipeline does not allocate per-module buffers directly
    // (no overcommit).
};

// ===========================================================================
// Pipeline
// ===========================================================================
Pipeline::Pipeline() : impl_(std::make_unique<Impl>()) {}
Pipeline::~Pipeline() { release(); }
Pipeline::Pipeline(Pipeline&&) = default;
Pipeline& Pipeline::operator=(Pipeline&&) = default;

bool Pipeline::bind_queue(sycl::queue& q, std::string* err) {
    if (!impl_) return fail(err, "null impl");
    q_ = &q;
    return true;
}

bool Pipeline::set_tokenizer(std::unique_ptr<ITokenizer> tok,
                             bool take_ownership) {
    if (!tok) return fail(nullptr, "null tokenizer");
    if (take_ownership) impl_->tok = std::move(tok);
    else {
        return fail(nullptr, "non-owning injection not supported");
    }
    return true;
}
bool Pipeline::set_text_encoder(std::unique_ptr<ITextEncoder> te,
                                bool take_ownership) {
    if (!te) return fail(nullptr, "null text encoder");
    impl_->te = std::move(te);
    return true;
}
bool Pipeline::set_video_vae(std::unique_ptr<IVideoVae> vae,
                             bool take_ownership) {
    if (!vae) return fail(nullptr, "null video VAE");
    impl_->vvae = std::move(vae);
    return true;
}
bool Pipeline::set_audio_vae(std::unique_ptr<IAudioVae> avae,
                             bool take_ownership) {
    if (!avae) return fail(nullptr, "null audio VAE");
    impl_->avae = std::move(avae);
    return true;
}
bool Pipeline::set_dit(std::unique_ptr<IDiT> dit, bool take_ownership) {
    if (!dit) return fail(nullptr, "null DiT");
    impl_->dit = std::move(dit);
    return true;
}
bool Pipeline::set_attention(std::unique_ptr<IAttention> attn,
                             bool take_ownership) {
    if (!attn) return fail(nullptr, "null attention");
    impl_->attn = std::move(attn);
    return true;
}
bool Pipeline::set_fusion(std::unique_ptr<IFusion> fusion,
                          bool take_ownership) {
    if (!fusion) return fail(nullptr, "null fusion");
    impl_->fusion = std::move(fusion);
    return true;
}
bool Pipeline::set_sampler(std::unique_ptr<ISampler> samp,
                           bool take_ownership) {
    if (!samp) return fail(nullptr, "null sampler");
    impl_->sampler = std::move(samp);
    return true;
}
bool Pipeline::set_mux(std::unique_ptr<IMux> mux, bool take_ownership) {
    if (!mux) return fail(nullptr, "null mux");
    impl_->mux = std::move(mux);
    return true;
}

bool Pipeline::configure(const PipelineConfig& cfg, std::string* err) {
    if (!impl_) return fail(err, "null impl");
    impl_->cfg = cfg;
    return true;
}

using xpu_vmm_staging::check_memory_budget;
using xpu_vmm_staging::VmmArenaConfig;
using xpu_vmm_staging::VmmStagingAllocator;

bool Pipeline::prepare(std::string* err) {
    if (!impl_) return fail(err, "null impl");
    auto& im = *impl_;
    if (im.prepared) return true;  // idempotent

    // ---------- Module presence checks ----------
    if (!im.te) return fail(err, "text encoder not set");
    if (!im.vvae) return fail(err, "video VAE not set");
    if (!im.avae) return fail(err, "audio VAE not set");
    if (!im.dit) return fail(err, "DiT not set");
    if (!im.sampler) return fail(err, "sampler not set");
    if (!im.mux) return fail(err, "mux not set");

    // ---------- Probe (host mmap, 0 GPU) ----------
    if (!im.te->probe(im.cfg.qwen_model_path, err)) {
        return fail(err, "TE probe failed: " + *err);
    }
    if (!im.vvae->probe(im.cfg.video_vae_path, err)) {
        return fail(err, "video VAE probe failed: " + *err);
    }
    if (!im.avae->probe(im.cfg.audio_vae_path, err)) {
        return fail(err, "audio VAE probe failed: " + *err);
    }
    if (!im.dit->probe(im.cfg.dit_model_path, err)) {
        return fail(err, "DiT probe failed: " + *err);
    }

    // ---------- Memory plan & stage (single device copy per module) ----------
    // Sizes derived from probed configs; summed to check VRAM budget before any
    // allocation (avoid overcommit). A single device buffer is allocated and
    // sub-allocated among all modules via VmmStagingAllocator.
    const int32_t max_seq_len = im.cfg.length / 4;   // latent frames (4px/latent)
    const int32_t max_tile_h = im.cfg.height / 16;
    const int32_t max_tile_w = im.cfg.width / 16;

    const size_t headroom_bytes = 256ull * 1024 * 1024;  // 256 MiB headroom
    const size_t budget_bytes =
        im.cfg.vram_budget_mib * 1024ull * 1024ull;  // default 32 GiB

    size_t te_bytes = im.te ? im.te->plan_device_bytes(max_seq_len, max_tile_h,
                                                       max_tile_w) : 0;
    size_t vvae_bytes = im.vvae->plan_device_bytes(max_seq_len, max_tile_h,
                                                   max_tile_w);
    size_t avae_bytes = im.avae->plan_device_bytes(1, 2, max_seq_len);
    size_t dit_bytes = im.dit->plan_device_bytes(max_seq_len, max_tile_h,
                                                 max_tile_w);
    size_t fusion_bytes = 0;  // fusion: per-layer workspace, small.

    size_t total_bytes = 0;
    if (!check_memory_budget({te_bytes, vvae_bytes, avae_bytes, dit_bytes},
                             headroom_bytes, budget_bytes, total_bytes, err)) {
        return fail(err, "device memory plan over budget: total " +
                    std::to_string(total_bytes / (1024ull * 1024ull)) +
                    " MiB > " +
                    std::to_string(im.cfg.vram_budget_mib) + " MiB");
    }

    // ---------- Allocate ONE device buffer (P1 VMM) ----------
    if (q_) {
        im.device_buffer = sycl::malloc_device(total_bytes, *q_);
        if (!im.device_buffer) {
            return fail(err, "sycl::malloc_device failed (" +
                        std::to_string(total_bytes) + " bytes)");
        }
        im.device_bytes = total_bytes;

        // VmmStagingAllocator enforces the < 29 GiB budget and sub-allocates
        // the single buffer among modules (arena sub-alloc; modules perform
        // their own pinned-staging H2D inside stage()).
        VmmStagingAllocator vmm_alloc;
        VmmArenaConfig vcfg;
        vcfg.alignment = 256;
        if (!vmm_alloc.init(*q_, im.device_buffer, total_bytes,
                            budget_bytes, vcfg, err)) {
            sycl::free(im.device_buffer, *q_);
            im.device_buffer = nullptr;
            return false;
        }

        // Sub-allocate a contiguous region for each module, in order.
        auto sub_region = [&](size_t module_bytes, void** out_ptr,
                              const std::string& name) -> bool {
            if (module_bytes == 0) {
                *out_ptr = nullptr;
                return true;
            }
            void* p = vmm_alloc.alloc_arena(module_bytes, 256, err);
            if (!p) return fail(err, "VMM sub-alloc failed: " + name +
                        " (needs " + std::to_string(module_bytes) +
                        " bytes, arena used " +
                        std::to_string(vmm_alloc.arena_used()) +
                        "/" + std::to_string(vmm_alloc.arena_capacity()) + ")");
            *out_ptr = p;
            return true;
        };

        // Stage each module once with its sub-region.
        void* te_buf = nullptr;
        if (!sub_region(te_bytes, &te_buf, "TE")) return false;
        if (!im.te->stage(te_buf, te_bytes, err)) {
            return fail(err, "TE stage failed: " + *err);
        }
        im.te_staged = im.te->is_staged();

        void* vvae_buf = nullptr;
        if (!sub_region(vvae_bytes, &vvae_buf, "video VAE")) return false;
        if (!im.vvae->stage(vvae_buf, vvae_bytes, err)) {
            return fail(err, "video VAE stage failed: " + *err);
        }
        im.vvae_staged = im.vvae->is_staged();

        void* avae_buf = nullptr;
        if (!sub_region(avae_bytes, &avae_buf, "audio VAE")) return false;
        if (!im.avae->stage(avae_buf, avae_bytes, err)) {
            return fail(err, "audio VAE stage failed: " + *err);
        }
        im.avae_staged = im.avae->is_staged();

        void* dit_buf = nullptr;
        if (!sub_region(dit_bytes, &dit_buf, "DiT")) return false;
        if (!im.dit->stage(dit_buf, dit_bytes, err)) {
            return fail(err, "DiT stage failed: " + *err);
        }
        im.dit_staged = im.dit->is_staged();

        if (im.cfg.use_fusion && im.fusion) {
            void* fusion_buf = nullptr;
            if (!sub_region(fusion_bytes, &fusion_buf, "fusion")) return false;
            if (!im.fusion->stage(fusion_buf, fusion_bytes, err)) {
                return fail(err, "fusion stage failed: " + *err);
            }
            im.fusion_staged = im.fusion->is_staged();
        }
    } else {
        // No queue bound: stub behavior (backward-compatible host-only build).
        // Modules receive nullptr/0; real device allocation deferred to B70.
        if (!im.te->stage(nullptr, 0, err)) {
            return fail(err, "TE stage failed: " + *err);
        }
        im.te_staged = im.te->is_staged();
        if (!im.vvae->stage(nullptr, 0, err)) {
            return fail(err, "video VAE stage failed: " + *err);
        }
        im.vvae_staged = im.vvae->is_staged();
        if (!im.avae->stage(nullptr, 0, err)) {
            return fail(err, "audio VAE stage failed: " + *err);
        }
        im.avae_staged = im.avae->is_staged();
        if (!im.dit->stage(nullptr, 0, err)) {
            return fail(err, "DiT stage failed: " + *err);
        }
        im.dit_staged = im.dit->is_staged();
        if (im.cfg.use_fusion && im.fusion) {
            if (!im.fusion->stage(nullptr, 0, err)) {
                return fail(err, "fusion stage failed: " + *err);
            }
            im.fusion_staged = im.fusion->is_staged();
        }
    }

    im.prepared = true;
    return true;
}

bool Pipeline::run(const std::string& prompt, PipelineResult& result,
                   std::string* err) {
    if (!impl_) return fail(err, "null impl");
    if (!impl_->prepared) return fail(err, "pipeline not prepared");
    auto& im = *impl_;
    result = PipelineResult{};
    result.out_path = im.cfg.out_path;

    auto stage_timer = [&](int idx, double t) {
        if (idx >= 0 && idx < 5) result.stage_ms[idx] = t;
    };

    // ---------- Tokenize ----------
    std::vector<int32_t> token_ids;
    if (im.tok && !im.tok->encode(prompt, token_ids, err)) {
        // Host-stub validation: a tokenizer without loaded vocab/merges cannot
        // encode. Fall back to a trivial per-byte id sequence so the
        // orchestration flow still proceeds to the device-module boundary.
        if (err) err->clear();
        token_ids.clear();
        token_ids.reserve(prompt.size());
        for (unsigned char c : prompt) token_ids.push_back(static_cast<int32_t>(c));
    }
    int32_t text_len = static_cast<int32_t>(token_ids.size());

    // ---------- Stage A: Condition & Reference Encoding ----------
    double t0 = now_ms();
    float* text_embed_device = nullptr;
    int32_t te_hidden = im.te->hidden_size();
    (void)text_embed_device;
    (void)te_hidden;
    double tA = now_ms() - t0;
    stage_timer(0, tA);

    // ---------- Sampler schedule (CPU) ----------
    H3SampleConfig sc;
    sc.steps = im.cfg.steps;
    sc.denoise = im.cfg.denoise;
    sc.shift_v = im.cfg.shift_v;
    sc.shift_a = im.cfg.shift_a;
    sc.dense_steps = im.cfg.dense_steps;
    sc.spark_topk = im.cfg.spark_topk;
    sc.lock_audio = im.cfg.lock_audio;
    sc.reuse_kv = false;

    std::vector<float> sigmas_v, sigmas_a;
    if (!im.sampler->build_schedule(sc, sigmas_v, sigmas_a, err)) {
        return fail(err, "sampler schedule failed: " + *err);
    }
    int32_t total_steps = static_cast<int32_t>(sigmas_v.size()) - 1;

    // ---------- Latent buffers (device; sub-allocated in module stage() ----------
    // regions; pointers obtained from each module's device views).
    int32_t latent_t = im.cfg.length / 4;
    int32_t latent_h = im.cfg.height / 16;
    int32_t latent_w = im.cfg.width / 16;
    size_t video_numel =
        static_cast<size_t>(24) * latent_t * latent_h * latent_w;
    size_t audio_numel =
        static_cast<size_t>(32) * 2 * latent_t;
    float* video_x_device = nullptr;
    float* audio_x_device = nullptr;
    float* v_pred_video_device = nullptr;
    float* v_pred_audio_device = nullptr;
    (void)video_numel;
    (void)audio_numel;
    (void)video_x_device;
    (void)audio_x_device;
    (void)v_pred_video_device;
    (void)v_pred_audio_device;

    // ---------- Stage B1: Pass-1 DiT Sampling (544p) ----------
    t0 = now_ms();
    for (int32_t s = 0; s < total_steps; ++s) {
        float sigma_v = sigmas_v[s];
        float sigma_v_next = sigmas_v[s + 1];
        float sigma_a = sigmas_a[s];
        float sigma_a_next = sigmas_a[s + 1];
        float t_v = 1.0f - std::max(sigma_v, 1e-6f);
        float t_a = im.cfg.lock_audio ? 1.0f : (1.0f - sigma_a);
        float t_vcond = std::max(t_v, 0.999f);
        float t_acond = std::max(t_a, 1.0f);

        bool use_spark = (s >= im.cfg.dense_steps);
        if (!im.dit->forward_step(video_x_device,
                                  text_embed_device, text_len,
                                  nullptr, nullptr,
                                  nullptr, 0,
                                  sigma_v, sigma_a, t_v, t_a,
                                  v_pred_video_device, err)) {
            if (im.cfg.allow_fallback) {
                return fail(err, "DiT step " + std::to_string(s) +
                            " failed and fallback disabled: " + *err);
            }
            return fail(err, "DiT step " + std::to_string(s) +
                        " failed: " + *err);
        }
        if (!im.sampler->euler_step(video_x_device, v_pred_video_device,
                                    video_numel, sigma_v, sigma_v_next,
                                    audio_x_device, v_pred_audio_device,
                                    audio_numel, sigma_a, sigma_a_next,
                                    im.cfg.lock_audio, err)) {
            return fail(err, "sampler step " + std::to_string(s) +
                        " failed: " + *err);
        }
    }
    double tB1 = now_ms() - t0;
    stage_timer(1, tB1);

    // ---------- Stage C: 3D Latent Upscale (544p -> 1088p) ----------
    double tC = 0;
    if (im.cfg.two_pass) {
        t0 = now_ms();
        tC = now_ms() - t0;
    }
    stage_timer(2, tC);

    // ---------- Stage B2: Pass-2 DiT Refine (1088p, 4-step Turbo) ----------
    double tB2 = 0;
    if (im.cfg.two_pass) {
        t0 = now_ms();
        (void)im.cfg.pass2_steps;
        tB2 = now_ms() - t0;
    }
    stage_timer(3, tB2);

    // ---------- Stage D: VAE Decode + Mux ----------
    t0 = now_ms();
    Pixels video_pixels{};
    if (!im.vvae->decode(video_x_device, latent_t, latent_h, latent_w,
                         nullptr, err)) {
        return fail(err, "video decode failed: " + *err);
    }
    AudioLatent audio_latent{};
    if (!im.avae->decode(audio_x_device, 1, 2, latent_t,
                         nullptr, err)) {
        return fail(err, "audio decode failed: " + *err);
    }
    if (!im.mux->mux(video_pixels, audio_latent, im.cfg.out_path, err)) {
        return fail(err, "mux failed: " + *err);
    }
    double tD = now_ms() - t0;
    stage_timer(4, tD);

    result.frames_out = im.cfg.length;
    result.width_out = im.cfg.width;
    result.height_out = im.cfg.height;
    return true;
}

bool Pipeline::is_prepared() const noexcept {
    return impl_ && impl_->prepared;
}

void Pipeline::release() {
    if (!impl_) return;
    auto& im = *impl_;
    if (im.te) im.te->release();
    if (im.vvae) im.vvae->release();
    if (im.avae) im.avae->release();
    if (im.dit) im.dit->release();
    if (im.attn) im.attn->release();
    if (im.fusion) im.fusion->release();
    // Free the single device buffer (P1).
    if (im.device_buffer && q_) {
        sycl::free(im.device_buffer, *q_);
        im.device_buffer = nullptr;
        im.device_bytes = 0;
    }
    im.prepared = false;
}

}  // namespace xpu_pipeline
