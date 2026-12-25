// xpu_pipeline.cpp — xuan-XPU standalone pipeline orchestrator (P1: VMM wiring;
// phase 42: Stage A contract + staged staging / memory budget).
//
// Phase 42 (item 126) changes:
//   * Stage A is no longer empty: run() tokenizes the prompt via the injected
//     tokenizer, builds the mrope position ids, encodes the text condition
//     (ITextEncoder::encode) and builds the CFG / negative-prompt branch when
//     cfg != 1.0 and a negative prompt is present (see pipeline_stages.hpp).
//   * prepare() no longer sums every module plan into ONE device buffer.
//     compute_stage_plan() builds a per-stage memory plan: TE is its own
//     stage (24.32 GiB plan), DiT (+attention) its own stage, VAE decoders
//     are loaded sequentially in Stage D; persistent latent buffers are
//     accounted once. The budget check is max(stage) + persistent + headroom
//     <= vram_budget (B70 32 GiB) and is fail-closed.
//   * Each stage's device buffer is allocated only while the stage runs; the
//     runtime records the stage transitions in StageTransitionLog so host
//     tests can verify load/unload/reuse.
//   * The no-queue (host stub) path still calls module stage(nullptr, 0) so
//     host-only orchestration tests keep working; the staged plan is computed
//     and validated on both paths.
//
// The previous single-buffer "sum of every module plan" design is retained
// only as the fallback budget check for the legacy callers (see §prepare).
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
#include "pipeline_stages.hpp"
#include "stage_plan_manager.hpp"

#include "vmm_staging_allocator.hpp"
#include "sycl_compat.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

// phase 47: optional progress trace (stderr, unbuffered) when XPU_P47_TRACE is
// set: stage boundaries for the gated standalone smoke diagnostics.
inline void p47_trace(const char* msg) {
    static const bool on = std::getenv("XPU_P47_TRACE") != nullptr;
    if (!on) return;
    std::fprintf(stderr, "[p47 trace %9.1f ms] %s\n", now_ms(), msg);
    std::fflush(stderr);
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

    // phase 45 (item 129): Stage D PCM buffer allocator (optional).  When set
    // (with a queue bound) the decoded PCM device buffer is allocated from it
    // and freed after mux.  nullptr => host-stub path uses a host vector.
    StageBufferAllocator* pcm_allocator = nullptr;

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

    // ---- Phase 42: Stage A contract + staged memory plan ----
    // The staged plan computed in prepare() from module plan_device_bytes().
    PipelineStagePlan stage_plan;
    bool stage_plan_ready = false;
    // Stage A output populated by run(): tokens, mrope, TE hidden, sampler
    // schedule, latent geometry. Host-visible f32 copies only (validation).
    StageAOutput stage_a;
    // Runtime stage transition log (load -> enter -> finish per stage).
    StageTransitionLog stage_log;

    // Scratch device buffers are sub-allocated inside each module's stage()
    // region; the pipeline does not allocate per-module buffers directly
    // (no overcommit).

    // ---- Phase 47 (item 134): staged loading/unloading + measured plan ----
    // The stage plan is MEASURED from the probed modules (module
    // plan_device_bytes() at the configured shapes) instead of the phase-42
    // synthetic/analogue constants; one module (or module group) is resident
    // at a time: TE stage -> DiT stage -> VAE stage.  The device buffers are
    // allocated at stage entry and freed at stage exit (SyclStageBufferAllocator
    // when a queue is bound; the host-stub path records the transitions with a
    // HostStubStageBufferAllocator).  On the host-stub path the module stage()
    // call gets nullptr/0 (existing host-stub contract); on the device path
    // the measured plan is checked against the VRAM budget (fail-closed).
    StagePlanManager stage_mgr;
    bool stage_mgr_ready = false;
    bool te_resident = false, dit_resident = false, avae_resident = false,
         vvae_resident = false;   // phase 47: staged module residency flags
    // Phase 47: measured staged plan (bytes) recorded by prepare() for callers
    // / diagnostics (the report / tests read stage_plan_bytes()).
    size_t measured_plan_bytes[6] = {0, 0, 0, 0, 0, 0};  // te, dit, vvae, avae, stage_max, required
    size_t measured_peak_stage_bytes = 0;
    // Phase 47: persistent host-side text embed (the TE output survives the TE
    // stage release; the DiT stage reads the host copy -> host-visible staging
    // on the device path, d2h after TE encode).
    std::vector<float> text_embed_host;
    std::vector<float> neg_text_embed_host;
    // phase 47: optional video VAE decoder adapter (xpu-av-vd
    // VideoVaeDecoderXpu seam: IVideoVaeDecoder) — needed because the
    // IVideoVae adapter (xpu-video-vae-encode) is encoder-only.
    IVideoVaeDecoder* vdec = nullptr;
    // phase 47 (item 134): Ref2VA / FL2VA condition rows (host copies).
    std::vector<float> cond_video_host, cond_audio_host;
    size_t cond_video_numel = 0, cond_audio_numel = 0;
    int32_t cond_video_t = 0, cond_video_h = 0, cond_video_w = 0;
    int32_t cond_video_sub_index = 0, cond_audio_t = 0;
    std::vector<H3SegmentDesc> cond_segments;
    // phase 48: refs-style cond blocks (cfg.ref_blocks) host copies.  The
    // video blocks are stacked into cond_video_host in segment order (one
    // video_numel block each) and the audio blocks into cond_audio_host
    // (channel-major stereo rows); cond_segments carries the packed layout.
    std::vector<float> ref_video_host, ref_audio_host;
    bool ref_blocks_active = false;
    StageDOutputs outputs;
    std::string dump_video_path, dump_audio_path, dump_summary_path;
    std::string dump_text_embed_path;   // phase 48
    std::string dump_latent_path;       // phase 49: final latents (video then audio)
};

// ===========================================================================
// Pipeline
// ===========================================================================
Pipeline::Pipeline() : impl_(std::make_unique<Impl>()) {}
Pipeline::~Pipeline() { release(); }
Pipeline::Pipeline(Pipeline&&) = default;
Pipeline& Pipeline::operator=(Pipeline&&) = default;

// phase 45: Stage D allocator setter (forward-declared in module_interfaces).
void Pipeline::set_stage_buffer_allocator(StageBufferAllocator* allocator) noexcept {
    if (impl_) impl_->pcm_allocator = allocator;
}

// phase 47: optional video VAE decoder adapter (IVideoVaeDecoder).
void Pipeline::set_video_vae_decoder(IVideoVaeDecoder* decoder) noexcept {
    if (impl_) impl_->vdec = decoder;
}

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
    // Phase 42: Stage A config validation (fail-closed) — device resource
    // config (budget / headroom / streams) and the geometry (dims multiple
    // of 16, length >= 5, steps >= 1, denoise in (0,1]) are checked at
    // configure time so a bad config never reaches probe/prepare.
    DeviceResourceConfig rc;
    rc.vram_budget_bytes = cfg.vram_budget_mib * 1024ull * 1024ull;
    rc.headroom_bytes = 256ull * 1024 * 1024;
    rc.num_streams = cfg.num_streams;
    if (!validate_device_resources(rc, err)) {
        return fail(err, std::string("configure: ") + (err ? *err : ""));
    }
    StageARequest sa_req = stage_a_request_from_config(cfg);
    StageAOutput sa_geom;
    if (!compute_stage_a_geometry(sa_req, sa_geom, err)) {
        return fail(err, std::string("configure: Stage A geometry: ") +
                             (err ? *err : ""));
    }
    impl_->cfg = cfg;
    return true;
}

using xpu_vmm_staging::check_memory_budget;
using xpu_vmm_staging::VmmArenaConfig;
using xpu_vmm_staging::VmmStagingAllocator;

// ---------------------------------------------------------------------------
// Phase 42: build the Stage A request from the pipeline config.
// ---------------------------------------------------------------------------
StageARequest stage_a_request_from_config(const PipelineConfig& cfg) {
    StageARequest r;
    r.prompt = cfg.prompt;
    r.negative_prompt = cfg.negative_prompt;
    r.cfg = cfg.cfg;
    r.width = cfg.width;
    r.height = cfg.height;
    r.length = cfg.length;
    r.steps = cfg.steps;
    r.denoise = cfg.denoise;
    r.shift_v = cfg.shift_v;
    r.shift_a = cfg.shift_a;
    r.dense_steps = cfg.dense_steps;
    r.spark_topk = cfg.spark_topk;
    r.lock_audio = cfg.lock_audio;
    r.text_len = cfg.text_len;
    r.neg_text_len = cfg.neg_text_len;
    r.two_pass = cfg.two_pass;
    r.ref_images = cfg.ref_images;
    r.ref_videos = cfg.ref_videos;
    r.ref_audios = cfg.ref_audios;
    r.vram_budget_mib = cfg.vram_budget_mib;
    r.headroom_mib = 256;
    r.num_streams = cfg.num_streams;
    r.out_path = cfg.out_path;
    return r;
}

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

    // ---------- Phase 42: staged memory plan (do NOT sum all modules) ----------
    // TE 24.32 GiB + DiT + VAE can never be resident together in the B70
    // 32 GiB budget; each module is loaded in its own stage and released at
    // the stage boundary. compute_stage_plan() is fail-closed: over budget =>
    // error naming the first overflowing stage.
    const int32_t max_seq_len = im.cfg.length / 4;   // latent frames (4px/latent)
    const int32_t max_tile_h = im.cfg.height / 16;
    const int32_t max_tile_w = im.cfg.width / 16;

    const size_t headroom_bytes = 256ull * 1024 * 1024;  // 256 MiB headroom
    const size_t budget_bytes =
        im.cfg.vram_budget_mib * 1024ull * 1024ull;  // default 32 GiB

    // Module plans at the configured shapes (module plan_device_bytes()).
    // phase 47: the TE plan is sized by the TE's own workspace seq cap
    // (Qwen3VLEncoderXpu cfg_.max_seq_len; te->plan_seq_len()), not the latent
    // frame count: stage() rejects a buffer smaller than
    // plan_device_bytes(cfg_.max_seq_len).
    const int32_t te_plan_seq = im.te->plan_seq_len() > 0 ? im.te->plan_seq_len()
                                                          : max_seq_len;
    size_t te_bytes = im.te->plan_device_bytes(te_plan_seq, max_tile_h,
                                               max_tile_w);
    size_t vvae_bytes = im.vvae->plan_device_bytes(max_seq_len, max_tile_h,
                                                   max_tile_w);
    size_t avae_bytes = im.avae->plan_device_bytes(1, 2, max_seq_len);
    size_t dit_bytes = im.dit->plan_device_bytes(max_seq_len, max_tile_h,
                                                 max_tile_w);
    size_t fusion_bytes = 0;   // fusion: per-layer workspace, small.
    size_t attn_bytes = 0;     // attention: per-stage, optional.
    (void)fusion_bytes;

    // Host-stub modules report plan 0. For the staged plan a zero plan means
    // "module not probed / no device weights" -> use a synthetic non-zero
    // plan only in the no-queue host path, so the budget math still runs and
    // the plan is visible to the tests. On a real B70 build all plans are > 0.
    StageARequest sa_req = stage_a_request_from_config(im.cfg);
    StageAOutput sa_geom;
    if (!compute_stage_a_geometry(sa_req, sa_geom, err)) {
        return fail(err, std::string("Stage A geometry: ") + (err ? *err : ""));
    }
    im.stage_a = sa_geom;

    const bool host_stub = (q_ == nullptr);
    // Phase 47 (item 134): the staged plan uses the MEASURED plans reported by
    // the probed modules (module plan_device_bytes() at the configured shapes:
    // TE plan(seq_len) = 24.32 GiB @256 / 27.70 GiB @6144, P6 DiT measured
    // plan (safetensors weights + p13b scratch + p6 workspace), audio VAE
    // decode plan, video VAE encoder plan; the video VAE decoder is a
    // separate module (xpu-av-vd VideoVaeDecoderXpu) not attached as IVideoVae
    // in phase 47).  A zero plan on the host-stub path still gets the
    // synthetic 64 MiB entry so the host orchestration tests keep working;
    // a zero plan on the device path (q_ != nullptr) is fail-closed inside
    // compute_stage_plan (module not probed).
    auto synth = [&](size_t v) -> size_t {
        return (host_stub && v == 0) ? (64ull * 1024 * 1024) : v;
    };
    // Note: on the host-stub path with the host module stubs the plans are 0
    // (synthetic 64 MiB); with the real-module adapters bound to a stub queue
    // the real modules report measured plans (TE 24+ GiB, audio VAE, video VAE).
    te_bytes = synth(te_bytes);
    vvae_bytes = synth(vvae_bytes);
    avae_bytes = synth(avae_bytes);
    dit_bytes = synth(dit_bytes);
    // phase 47: the video VAE decoder adapter (xpu-av-vd VideoVaeDecoderXpu,
    // set_video_vae_decoder) is a separate module from the IVideoVae encoder
    // adapter; it is loaded sequentially inside Stage D, so the Stage D
    // resident requirement is max(video VAE encoder plan, video VAE decoder
    // plan, audio VAE plan).  Add the decoder plan to the stage plan's
    // "video_vae" entry (max of the two) so the budget check covers it.
    size_t vdec_bytes = 0;
    if (im.vdec) {
        const int32_t ct = max_seq_len > 0 ? max_seq_len : 1;
        vdec_bytes = im.vdec->plan_device_bytes(ct, max_tile_h, max_tile_w);
        if (vdec_bytes > vvae_bytes) vvae_bytes = vdec_bytes;
    }

    std::vector<ModuleResidency> module_plans = {
        ModuleResidency{"te", te_bytes, false, false},
        ModuleResidency{"dit", dit_bytes, false, false},
        ModuleResidency{"video_vae", vvae_bytes, false, false},
        ModuleResidency{"audio_vae", avae_bytes, false, false},
        ModuleResidency{"attention", attn_bytes, false, true},
        ModuleResidency{"fusion", fusion_bytes, false, true},
    };
    if (!compute_stage_plan(im.stage_a, module_plans, budget_bytes,
                            headroom_bytes, im.cfg.two_pass, im.stage_plan,
                            err)) {
        return fail(err, "staged memory plan rejected: " +
                             (err ? *err : std::string("over budget")));
    }
    im.stage_plan_ready = true;
    // phase 47: record the measured plan numbers for diagnostics/tests.
    {
        const auto& sp = im.stage_plan;
        im.measured_plan_bytes[0] = te_bytes;
        im.measured_plan_bytes[1] = dit_bytes;
        im.measured_plan_bytes[2] = vvae_bytes;
        im.measured_plan_bytes[3] = avae_bytes;
        im.measured_plan_bytes[4] = sp.max_stage_bytes;
        im.measured_plan_bytes[5] = sp.required_bytes;
        im.measured_peak_stage_bytes = sp.peak_bytes;
    }

    // ---------- Allocate per-stage device buffers (only while the stage runs) ----------
    // Phase 42: instead of ONE buffer sized by the sum of every module plan,
    // each stage gets a buffer sized by its own resident requirement (stage
    // plan.peak_bytes includes the persistent latent buffers). The buffers
    // are allocated at stage entry and freed at stage exit. On the host-stub
    // path (no queue) modules receive nullptr/0 as before.
    auto stage_peak = [&](StageKind k) -> size_t {
        for (const auto& s : im.stage_plan.stages) {
            if (s.kind == k) return s.peak_bytes;
        }
        return 0;
    };
    (void)stage_peak;

    // Phase 47 (item 134): staged loading/unloading.  ONE module (or module
    // group) is resident at a time and its buffer is allocated at the stage
    // boundary and freed at the stage boundary (the 32 GiB B70 budget cannot
    // hold the TE 24.32 GiB stage and the P6 DiT ~20 GiB stage simultaneously).
    //   * device path (q_ != nullptr): the StagePlanManager + allocator
    //     (SyclStageBufferAllocator: sycl::malloc_device / sycl::free) allocate
    //     the stage buffer for the TE stage, the TE module is staged inside it,
    //     then the stage buffer is freed (TE stage exit) BEFORE the DiT stage
    //     starts; the DiT stage buffer is allocated at run() Stage B1 entry and
    //     freed at Stage B1 exit; the Stage D decoders are loaded/freed inside
    //     Stage D.
    //   * host-stub path (q_ == nullptr): modules receive nullptr/0 (existing
    //     host-stub contract); the transitions are recorded with a
    //     HostStubStageBufferAllocator (malloc/free) so the load/unload order
    //     is observable in the transition log; module staged flags are set.
    // The persistent buffers (text_embed, latents) are accounted once in the
    // stage plan (plan.persistent_bytes) and are not re-allocated per stage.
    if (!im.stage_mgr_ready) {
        if (q_) {
            static thread_local SyclStageBufferAllocator sycl_alloc(q_);
            im.stage_mgr.set_allocator(&sycl_alloc);
        } else {
            static thread_local HostStubStageBufferAllocator host_alloc;
            im.stage_mgr.set_allocator(&host_alloc);
        }
        if (!im.stage_mgr.install(im.stage_plan, err)) {
            return fail(err, "stage plan install failed: " +
                                 (err ? *err : std::string("")));
        }
        im.stage_mgr_ready = true;
    }
    p47_trace("prepare: stage plan computed");
    // --- Stage A: TE staging ---
    // phase 47: DEVICE path (q_ != nullptr): prepare() does NOT stage any
    // module on the device (probe + measured stage plan only).  Each stage
    // (TE in Stage A, DiT in Stage B1, decoders in Stage D) loads its own
    // stage buffer and stages its module at run() stage entry and frees it at
    // the stage boundary (never TE 24.5 GiB + DiT ~20 GiB resident together).
    // Host-stub path: modules receive nullptr/0 (existing contract); the TE
    // stage transitions are recorded here with the host stub allocator so the
    // orchestration tests observe the load/enter/finish sequence.
    if (!q_) {
        StagePlanManager& mgr = im.stage_mgr;
        if (!mgr.load_stage(StageKind::StageA_Encode, err)) {
            if (err) err->clear();
        }
        if (!im.te->stage(nullptr, 0, err)) {
            return fail(err, "TE stage failed: " + *err);
        }
        im.te_staged = im.te->is_staged();
        im.te_resident = im.te_staged;
        if (!mgr.enter_stage(StageKind::StageA_Encode, err)) {
            return fail(err, "TE enter failed: " + (err ? *err : std::string("")));
        }
        if (!mgr.finish_stage(StageKind::StageA_Encode, err)) {
            return fail(err, "TE finish failed: " + (err ? *err : std::string("")));
        }
        im.te_resident = false;
    }
    if (!q_) {
        // Host-stub path: stage the remaining stub modules (nullptr/0) so the
        // orchestration flow proceeds to the device boundary as before.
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
        if (im.attn) {
            if (!im.attn->stage(nullptr, 0, err)) {
                return fail(err, "attention stage failed: " + *err);
            }
            im.attn_staged = im.attn->is_staged();
        }
    }
    // The phase-42 compatibility members (device_buffer/device_bytes) are
    // now the last stage buffer that was live; on the device path the stage
    // manager owns the stage buffers (freed at the stage boundary).
    {
        StagePlanManager& mgr = im.stage_mgr;
        im.device_buffer = nullptr;
        im.device_bytes = 0;
        im.stage_log = mgr.log();
    }

    (void)check_memory_budget;  // legacy helper retained for callers/tests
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

    // ---------- Tokenize (Stage A input: prompt -> token ids) ----------
    std::vector<int32_t> token_ids;
    bool tok_ok = false;
    if (im.tok && im.tok->is_loaded()) {
        tok_ok = im.tok->encode(prompt, token_ids, err);
    }
    if (!tok_ok) {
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
    // Phase 42: explicit input stage. Build the StageARequest from the config,
    // tokenize, build the mrope position ids, encode the text condition with
    // the injected TE (when a tokenizer is loaded), and build the CFG /
    // negative-prompt branch when cfg != 1.0 and a negative prompt exists.
    // On the host-stub path the TE returns a synthetic zero hidden state (the
    // host stub is designed for orchestration validation only).
    double t0 = now_ms();
    StageARequest sa_req = stage_a_request_from_config(im.cfg);
    sa_req.prompt = prompt;
    StageAOutput& sa = im.stage_a;
    sa.token_ids = token_ids;
    sa.text_len = text_len;
    sa.have_prompt = text_len > 0;
    stage_a_make_mrope(text_len, sa.mrope_pos);
    float* text_embed_device = nullptr;
    int32_t te_hidden = im.te->hidden_size();
    if (te_hidden > 0) sa.hidden_size = te_hidden;
    if (!sa.hidden_size) sa.hidden_size = 5376;
    // phase 47 (item 134): Stage A stage transition.  The TE module (Qwen3-VL
    // encoder, xpu-qwen3vl-encoder: plan(256) 24.32 GiB / plan(6144) 27.70 GiB)
    // is loaded into its own stage buffer for the Stage A encode only; the
    // stage buffer is freed at the Stage A exit (finish_stage) BEFORE the DiT
    // stage is loaded -> TE 24.32 GiB and DiT ~20 GiB are NEVER resident
    // together (32 GiB budget).  The TE output is copied to a host-side
    // persistent buffer (text_embed_host) which the DiT stage uploads via the
    // seam's host-visible staging (host pointer contract of DiTForwardArgs).
    // On the host-stub path the TE is the host stub (stage(nullptr,0) done in
    // prepare); stage_transition recording is best-effort there.
    const size_t text_embed_numel =
        static_cast<size_t>(sa.hidden_size) * static_cast<size_t>(text_len);
    sa.text_embed.assign(text_embed_numel, 0.0f);
    sa.te_stub = true;
    if (q_ && im.stage_mgr_ready && !im.te_resident) {
        // load TE stage buffer and stage the TE module (device path)
        if (!im.stage_mgr.load_stage(StageKind::StageA_Encode, err)) {
            return fail(err, "Stage A: TE stage load failed: " + (err ? *err : std::string("")));
        }
        void* te_buf = im.stage_mgr.buffer_for(StageKind::StageA_Encode);
        size_t te_buf_bytes = im.stage_mgr.buffer_bytes_for(StageKind::StageA_Encode);
        const int32_t te_seq = im.te->plan_seq_len() > 0 ? im.te->plan_seq_len()
                                                         : (sa_req.text_len > 0 ? sa_req.text_len : 256);
        if (!te_buf ||
            te_buf_bytes < im.te->plan_device_bytes(te_seq,
                                                    im.cfg.height / 16, im.cfg.width / 16)) {
            return fail(err, "Stage A: TE stage buffer too small for TE plan");
        }
        if (!im.te->stage(te_buf, te_buf_bytes, err)) {
            return fail(err, "Stage A: TE stage failed: " + (err ? *err : std::string("")));
        }
        im.te_staged = im.te->is_staged();
        im.te_resident = im.te_staged;
        if (!im.stage_mgr.enter_stage(StageKind::StageA_Encode, err)) {
            return fail(err, "Stage A: TE enter failed");
        }
    }
    p47_trace("stage A: TE stage loaded/staged; encoding");
    if (tok_ok && im.te->is_staged() && !sa.token_ids.empty()) {
        int32_t out_hidden = 0;
        std::string te_err;
        if (stage_a_encode(sa_req, sa, im.te.get(), sa.text_embed.data(),
                           out_hidden, &te_err)) {
            sa.te_encoded = true;
            sa.te_stub = false;
            if (out_hidden > 0) sa.hidden_size = out_hidden;
        } else {
            if (err) *err = te_err;
            sa.error = te_err;
            // Fail-closed: TE encode failure aborts the run when not in
            // allowed-fallback mode.
            if (!im.cfg.allow_fallback) {
                return fail(err, "Stage A TE encode failed: " + te_err);
            }
            if (err) err->clear();
        }
    }
    // CFG / negative prompt branch (only when cfg != 1.0 and negative prompt).
    if (sa_req.prompt.size() > 0 && sa_req.cfg != 1.0f &&
        !sa_req.negative_prompt.empty()) {
        std::string cfg_err;
        if (!stage_a_build_cfg(sa_req, im.tok.get(), im.te.get(), sa,
                               &cfg_err)) {
            if (!im.cfg.allow_fallback) {
                return fail(err, "Stage A CFG encode failed: " + cfg_err);
            }
        }
    }
    // phase 47 (item 134): the TE hidden (Qwen3-VL, hidden 5120) vs the DiT
    // seam's text-embedding width (RealDiTAdapter.hidden_size_ = 5376 =
    // kP6DiTHidden; P6DiTBackend reads the first kTextDim=5120 columns of each
    // row).  Re-lay the TE output rows from te_hidden (5120) to the DiT
    // hidden width (5376, zero padded columns) so the seam stride is right.
    {
        const int32_t dit_hidden = im.dit->hidden_size();
        if (sa.te_encoded && dit_hidden > 0 &&
            dit_hidden != sa.hidden_size) {
            auto relayout = [&](std::vector<float>& v, int32_t rows) {
                if (rows <= 0 || v.empty()) return;
                std::vector<float> out(static_cast<size_t>(rows) * dit_hidden, 0.0f);
                const int32_t copy = std::min<int32_t>(sa.hidden_size, dit_hidden);
                for (int32_t r = 0; r < rows; ++r)
                    std::memcpy(out.data() + static_cast<size_t>(r) * dit_hidden,
                                v.data() + static_cast<size_t>(r) * sa.hidden_size,
                                static_cast<size_t>(copy) * sizeof(float));
                v = std::move(out);
            };
            relayout(sa.text_embed, text_len);
            if (!sa.neg_text_embed.empty()) relayout(sa.neg_text_embed, sa.neg_text_len);
            sa.hidden_size = dit_hidden;
        }
    }
    text_embed_device = sa.te_encoded ? sa.text_embed.data() : nullptr;
    // phase 47: Stage A stage boundary — free the TE stage buffer (the TE
    // weights are released) and keep the TE output host-side for the DiT
    // stage.  TE (24.32 GiB) and DiT (~20 GiB) are never resident together.
    im.text_embed_host = sa.text_embed;
    im.neg_text_embed_host = sa.neg_text_embed;
    if (q_ && im.stage_mgr_ready && im.te_resident) {
        if (!im.stage_mgr.finish_stage(StageKind::StageA_Encode, err)) {
            return fail(err, "Stage A: TE finish failed");
        }
        im.te_resident = false;
        im.te_staged = false;
        // release the TE module's own views (the stage buffer is freed above)
        im.te->release();
        p47_trace("stage A: TE stage finished (buffer freed)");
    }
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
    sa.sigmas_v = sigmas_v;
    sa.sigmas_a = sigmas_a;
    sa.total_steps = total_steps;

    // ---------- Latent buffers (device; sub-allocated in module stage() ----------
    // regions; pointers obtained from each module's device views).
    // Phase 42: the latent geometry comes from the Stage A computation
    // (compute_stage_a_geometry); host-visible latent buffers exist only for
    // the synthetic/stub path — the device buffers are allocated per stage.
    int32_t latent_t = sa.latent_t > 0 ? sa.latent_t : im.cfg.length / 4;
    int32_t latent_h = sa.latent_h > 0 ? sa.latent_h : im.cfg.height / 16;
    int32_t latent_w = sa.latent_w > 0 ? sa.latent_w : im.cfg.width / 16;
    size_t video_numel = sa.video_numel > 0
                             ? sa.video_numel
                             : static_cast<size_t>(24) * latent_t * latent_h * latent_w;
    size_t audio_numel = sa.audio_numel > 0
                             ? sa.audio_numel
                             : static_cast<size_t>(32) * 2 * latent_t;
    float* video_x_device = nullptr;
    float* audio_x_device = nullptr;
    float* v_pred_video_device = nullptr;
    float* v_pred_audio_device = nullptr;
    (void)video_numel;
    (void)audio_numel;

    // Phase 42: on the host-stub path (no SYCL queue bound) the latents have
    // no device backing yet. When the injected DiT is a host placeholder
    // (DiTPlaceholder runs on CPU and never dereferences the buffers), give
    // the sampler host-side zeroed buffers so the Stage A -> B1 -> sampler
    // data flow can be exercised on CPU. With a real B70 queue the buffers
    // are the staged device allocations (not yet wired here; Phase 43). On
    // the host stub path with the plain HostDiT stub, forward_step fails first
    // with "needs B70/SYCL" before the sampler is touched, so the buffers are
    // only materialised when a host DiT is present (non-null device_buffer
    // alias or placeholder). We keep it simple: allocate on the stub path.
    // phase 47 (item 134): the latent buffers are ONE combined [video |
    // audio] host-visible buffer (video_x = base, audio_x = base +
    // video_numel) and ONE combined velocity buffer (v_pred_video = vbase,
    // v_pred_audio = vbase + video_numel): the DiT seam's P6 backend needs the
    // audio latent tail inside `hidden` (hidden_numel = video_numel +
    // audio_numel) and the RealDiTAdapter's out_velocity buffer must hold the
    // same numel (it writes n = hidden_numel_ floats including the audio rows
    // before the separate audio out).  Device path: SyclStageHostBufferAllocator
    // (sycl::malloc_host pinned USM, host-visible, the seam reads/writes host
    // pointers and the sampler is a host loop).  Persistent across stages
    // (accounted once in the stage plan persistent_bytes).  Host-stub path:
    // the same layout in host vectors.  Freed in release() / error paths.
    SyclStageHostBufferAllocator latent_alloc(q_);
    bool owned_latents = false;
    const size_t latent_total = video_numel + audio_numel;
    std::vector<float> host_latent_x, host_latent_v;
    if (q_) {
        std::string aerr;
        void* xbase = latent_alloc.alloc("latent_x", latent_total * sizeof(float), &aerr);
        if (!xbase) return fail(err, "latent alloc failed: " + aerr);
        void* vbase = latent_alloc.alloc("latent_v", latent_total * sizeof(float), &aerr);
        if (!vbase) { latent_alloc.free(xbase); return fail(err, "latent alloc failed: " + aerr); }
        video_x_device = static_cast<float*>(xbase);
        audio_x_device = video_x_device + video_numel;
        v_pred_video_device = static_cast<float*>(vbase);
        v_pred_audio_device = v_pred_video_device + video_numel;
        std::memset(xbase, 0, latent_total * sizeof(float));
        std::memset(vbase, 0, latent_total * sizeof(float));
        if (im.cfg.seed_initial_latent) {
            // phase 47: optional deterministic small pattern (gated smoke: the
            // flow state is not trivially zero so the velocity/state are
            // observable).  Same for audio.
            // phase 48: a nonzero cfg.seed switches to a deterministic seeded
            // PRNG pattern (splitmix64 of seed ^ i, mapped to [-0.25, 0.25]);
            // the same seed reproduces the same latent on every run/process.
            if (im.cfg.seed == 0) {
                for (size_t i = 0; i < latent_total; ++i)
                    video_x_device[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
            } else {
                uint64_t st = im.cfg.seed;
                for (size_t i = 0; i < latent_total; ++i) {
                    st += 0x9e3779b97f4a7c15ull;
                    uint64_t z = st;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
                    z = z ^ (z >> 31);
                    // map the top 24 bits to [0,1) then to [-0.25, 0.25)
                    const float u = static_cast<float>(z >> 40) / 16777216.0f;
                    video_x_device[i] = 0.5f * u - 0.25f;
                }
            }
        }
        owned_latents = true;
    } else {
        host_latent_x.assign(latent_total, 0.0f);
        host_latent_v.assign(latent_total, 0.0f);
        video_x_device = host_latent_x.data();
        audio_x_device = host_latent_x.data() + video_numel;
        v_pred_video_device = host_latent_v.data();
        v_pred_audio_device = host_latent_v.data() + video_numel;
    }
    auto free_owned_latents = [&]() {
        if (owned_latents) {
            latent_alloc.free(video_x_device);   // x base (audio is an offset)
            latent_alloc.free(v_pred_video_device);   // v base
            owned_latents = false;
            video_x_device = audio_x_device = v_pred_video_device = v_pred_audio_device = nullptr;
        }
    };

    // phase 47 (item 134): Stage B1 stage transition.  Load the DiT stage
    // buffer (measured plan: P6 ~20 GiB, NOT resident with TE), stage the DiT
    // module (P6DiTBackend::stage -> p6/p13b open: weights upload), enter the
    // stage.  The host-stub path keeps the module staged by prepare().
    if (q_ && im.stage_mgr_ready && !im.dit_resident) {
        // phase 47: the DiT stage is recorded without a caller arena — the P6
        // runtime allocates its own weights/workspace (measured plan ~20 GiB);
        // allocating the plan buffer on top would double-count the 32 GiB
        // budget.  P6DiTBackend::stage(nullptr, 0) opens the p6/p13b handle
        // (weights upload) and ignores the caller buffer.
        if (!im.stage_mgr.load_stage_without_buffer(StageKind::StageB1_Sample, err)) {
            free_owned_latents();
            return fail(err, "Stage B1: DiT stage load failed: " + (err ? *err : std::string("")));
        }
        if (!im.dit->stage(nullptr, 0, err)) {
            free_owned_latents();
            return fail(err, "Stage B1: DiT stage failed: " + (err ? *err : std::string("")));
        }
        im.dit_staged = im.dit->is_staged();
        im.dit_resident = im.dit_staged;
        p47_trace("stage B1: DiT staged (weights open)");
        if (!im.stage_mgr.enter_stage(StageKind::StageB1_Sample, err)) {
            free_owned_latents();
            return fail(err, "Stage B1: DiT enter failed");
        }
    }

    // phase 43: tell the DiT the Stage A latent geometry / velocity numel
    // (IDiT::configure_latent_geometry hook; default no-op for stubs).
    // The IDiT::forward_step contract carries ONE velocity buffer
    // (out_velocity_device) — the pipeline passes the video latent/velocity
    // buffers (video_x_device / v_pred_video_device).  So the numel the DiT
    // adapter needs is video_numel only (audio velocity is a Phase 44 item:
    // forward_step_cfg would need a second out pointer).
    // phase 47 (item 134): Ref2VA / FL2VA cond rows.  When the caller supplied
    // cond latents (cfg.cond_video_latent / cond_audio_latent, host pointers;
    // copied here), build the packed segments [text | CondVideo | RefAudio |
    // audio | video] and pass them to the DiT together with the cond latent
    // pointers.  Without cond latents the DiT gets nullptr segments/n=0 (the
    // implicit T2VA [text|audio|video] layout).  The DiT stage is fail-closed
    // if the cond rows do not match the geometry (P6DiTBackend validation).
    const float* cond_video_ptr = nullptr;
    const float* cond_audio_ptr = nullptr;
    const H3SegmentDesc* seg_ptr = nullptr;
    int32_t n_seg = 0;
    im.cond_segments.clear();
    im.ref_blocks_active = false;
    // phase 48 (item 136): refs-style cond blocks (cfg.ref_blocks).  Build
    // the validated p6_layout packed layout [text | keyframe cond blocks |
    // ref blocks | audio | video]: each block contributes its segment rows
    // (CondVideo/CondAudio keyframe blocks use sub_index = resolved frame
    // index; RefImage = one frame block; RefVideo = its ref audio rows (2*rt,
    // sub_index = rt) followed by its video frame blocks; RefAudio = 2*T
    // rows).  The video latent blocks are stacked in segment order into the
    // cond_video pointer, the audio blocks into cond_audio (the P6 backend
    // reads them in the same segment order).
    if (!im.cfg.ref_blocks.empty()) {
        im.ref_video_host.clear();
        im.ref_audio_host.clear();
        im.cond_segments.clear();
        int32_t cur = text_len;
        for (const auto& rb : im.cfg.ref_blocks) {
            const auto k = static_cast<H3SegmentKind>(rb.kind);
            if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefImage) {
                const int32_t lt = rb.latent_t > 0 ? rb.latent_t : latent_t;
                const int32_t lh = rb.latent_h > 0 ? rb.latent_h : latent_h;
                const int32_t lw = rb.latent_w > 0 ? rb.latent_w : latent_w;
                if (rb.video_latent && rb.video_numel > 0) {
                    im.ref_video_host.insert(im.ref_video_host.end(),
                                             rb.video_latent,
                                             rb.video_latent + rb.video_numel);
                }
                const int32_t rows = lt * (lh / 2) * (lw / 2);
                H3SegmentDesc sd{cur, cur + rows, rb.kind, rb.sub_index};
                im.cond_segments.push_back(sd);
                cur += rows;
            } else if (k == H3SegmentKind::RefVideo) {
                const int32_t lt = rb.latent_t > 0 ? rb.latent_t : latent_t;
                const int32_t lh = rb.latent_h > 0 ? rb.latent_h : latent_h;
                const int32_t lw = rb.latent_w > 0 ? rb.latent_w : latent_w;
                const int32_t rt = rb.audio_t > 0 ? rb.audio_t : rb.sub_index;
                if (rt > 0 && rb.audio_latent && rb.audio_numel > 0) {
                    im.ref_audio_host.insert(im.ref_audio_host.end(),
                                             rb.audio_latent,
                                             rb.audio_latent + rb.audio_numel);
                }
                if (rb.video_latent && rb.video_numel > 0) {
                    im.ref_video_host.insert(im.ref_video_host.end(),
                                             rb.video_latent,
                                             rb.video_latent + rb.video_numel);
                }
                const int32_t rows = rt * 2 + lt * (lh / 2) * (lw / 2);
                H3SegmentDesc sd{cur, cur + rows, rb.kind, rt};
                im.cond_segments.push_back(sd);
                cur += rows;
            } else if (k == H3SegmentKind::RefAudio ||
                       k == H3SegmentKind::CondAudio) {
                const int32_t rt = rb.audio_t > 0 ? rb.audio_t : rb.sub_index;
                if (rb.audio_latent && rb.audio_numel > 0) {
                    im.ref_audio_host.insert(im.ref_audio_host.end(),
                                             rb.audio_latent,
                                             rb.audio_latent + rb.audio_numel);
                }
                const int32_t rows = rt * 2;
                H3SegmentDesc sd{cur, cur + rows, rb.kind, rb.sub_index};
                im.cond_segments.push_back(sd);
                cur += rows;
            } else {
                fail(err, "cond ref_blocks: invalid block kind");
                return false;
            }
        }
        // target audio + video segments
        {
            const int32_t arows = static_cast<int32_t>(audio_numel / 32);
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + arows,
                static_cast<int32_t>(H3SegmentKind::Audio), 0});
            cur += arows;
            const int32_t vrows = static_cast<int32_t>(video_numel / 96);
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + vrows,
                static_cast<int32_t>(H3SegmentKind::Video), 0});
            cur += vrows;
        }
        std::vector<H3SegmentDesc> all;
        all.push_back(H3SegmentDesc{0, text_len,
            static_cast<int32_t>(H3SegmentKind::Text), 0});
        all.insert(all.end(), im.cond_segments.begin(), im.cond_segments.end());
        im.cond_segments = std::move(all);
        seg_ptr = im.cond_segments.data();
        n_seg = static_cast<int32_t>(im.cond_segments.size());
        if (!im.ref_video_host.empty())
            cond_video_ptr = im.ref_video_host.data();
        if (!im.ref_audio_host.empty())
            cond_audio_ptr = im.ref_audio_host.data();
        im.ref_blocks_active = true;
    }
    if (im.cfg.cond_video_latent && im.cfg.cond_video_numel > 0 && !im.ref_blocks_active) {
        im.cond_video_host.assign(im.cfg.cond_video_latent,
                                  im.cfg.cond_video_latent + im.cfg.cond_video_numel);
        im.cond_video_numel = im.cfg.cond_video_numel;
        im.cond_video_t = im.cfg.cond_video_t;
        im.cond_video_h = im.cfg.cond_video_h;
        im.cond_video_w = im.cfg.cond_video_w;
        im.cond_video_sub_index = im.cfg.cond_video_sub_index;
    }
    if (im.cfg.cond_audio_latent && im.cfg.cond_audio_numel > 0) {
        im.cond_audio_host.assign(im.cfg.cond_audio_latent,
                                  im.cfg.cond_audio_latent + im.cfg.cond_audio_numel);
        im.cond_audio_numel = im.cfg.cond_audio_numel;
        im.cond_audio_t = im.cfg.cond_audio_t;
    }
    if (!im.ref_blocks_active && (im.cond_video_numel > 0 || im.cond_audio_numel > 0)) {
        // CondVideo rows: the cond latent is [24, T_c, h, w] with the same
        // patch geometry as the target: rows = T_c * (h/2) * (w/2).  RefAudio
        // rows: 2*T rows (channel-major stereo).  Both must have the geometry
        // the P6 backend expects: cond_video blocks must be whole target frames
        // (or the backend rejects them -> fail-closed).
        int32_t cur = text_len;
        if (im.cond_video_numel > 0) {
            const int32_t ct = im.cond_video_t > 0 ? im.cond_video_t : latent_t;
            const int32_t ch = im.cond_video_h > 0 ? im.cond_video_h : latent_h;
            const int32_t cw = im.cond_video_w > 0 ? im.cond_video_w : latent_w;
            const int32_t rows = ct * (ch / 2) * (cw / 2);
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + rows,
                static_cast<int32_t>(H3SegmentKind::CondVideo),
                im.cond_video_sub_index});
            cur += rows;
        }
        if (im.cond_audio_numel > 0) {
            const int32_t rows = im.cond_audio_t * 2;
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + rows,
                static_cast<int32_t>(H3SegmentKind::RefAudio), 0});
            cur += rows;
        }
        // target audio + video segments
        {
            const int32_t arows = static_cast<int32_t>(audio_numel / 32);
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + arows,
                static_cast<int32_t>(H3SegmentKind::Audio), 0});
            cur += arows;
            const int32_t vrows = static_cast<int32_t>(video_numel / 96);
            im.cond_segments.push_back(H3SegmentDesc{cur, cur + vrows,
                static_cast<int32_t>(H3SegmentKind::Video), 0});
            cur += vrows;
        }
        // the text segment leads the partition
        std::vector<H3SegmentDesc> all;
        all.push_back(H3SegmentDesc{0, text_len,
            static_cast<int32_t>(H3SegmentKind::Text), 0});
        all.insert(all.end(), im.cond_segments.begin(), im.cond_segments.end());
        im.cond_segments = std::move(all);
        seg_ptr = im.cond_segments.data();
        n_seg = static_cast<int32_t>(im.cond_segments.size());
        if (im.cond_video_numel > 0) cond_video_ptr = im.cond_video_host.data();
        if (im.cond_audio_numel > 0) cond_audio_ptr = im.cond_audio_host.data();
    }
    // phase 47: the DiT seam hidden numel is the full combined latent (video
    // + audio tail) so the P6 audio tail rows are embedded and the audio
    // velocity out is written; the sampler still steps the two streams with
    // their own numels (video_numel / audio_numel).
    im.dit->configure_latent_geometry(latent_t, latent_h, latent_w,
                                      latent_total);
    // phase 45 (item 129): the audio stream needs its own velocity out; tell
    // the DiT adapter the audio latent geometry / numel (additive
    // IDiT::configure_audio_geometry hook, default no-op for stubs).
    im.dit->configure_audio_geometry(latent_t, audio_numel);
    // phase 43: CFG wiring.  Stage A built the negative branch (cfg_active +
    // neg_text_embed) when cfg != 1.0 and a negative prompt exists; the DiT
    // consumes it through the additive IDiT::forward_step_cfg() hook
    // (v = v_pos + cfg * (v_pos - v_neg)); cfg_active == false => the hook
    // forwards to forward_step() unchanged (identity).
    const bool cfg_on = sa.cfg_active && im.cfg.cfg != 1.0f &&
                        !sa.neg_text_embed.empty();
    const float* neg_text_embed_device =
        cfg_on ? sa.neg_text_embed.data() : nullptr;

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
        bool dit_ok;
        // phase 45 (item 129): audio velocity out pointer wiring.  The
        // phase-43 DiT interface carries ONE velocity out (video).  The
        // additive forward_step_cfg_audio hook adds the audio velocity out
        // (layout [32,2,T_a] = audio_numel floats) so the sampler's
        // euler_step can Euler-step the audio stream as well.  lock_audio
        // keeps audio anchored to the positive branch (adapter contract).
        // Backends without audio support (audio_velocity_supported()==false,
        // e.g. DiTPlaceholder / HostDiT stubs) keep the phase-43 path and
        // leave v_pred_audio untouched (zeros => audio stream stays put).
        const bool audio_on = im.dit->audio_velocity_supported() &&
                              v_pred_audio_device != nullptr;
        if (audio_on) {
            dit_ok = im.dit->forward_step_cfg_audio(
                video_x_device, text_embed_device, text_len,
                neg_text_embed_device, sa.neg_text_len,
                im.cfg.cfg, im.cfg.lock_audio,
                cond_video_ptr, cond_audio_ptr, seg_ptr, n_seg,
                sigma_v, sigma_a, t_v, t_a,
                v_pred_video_device, v_pred_audio_device, err);
        } else if (cfg_on) {
            dit_ok = im.dit->forward_step_cfg(
                video_x_device, text_embed_device, text_len,
                neg_text_embed_device, sa.neg_text_len,
                im.cfg.cfg, im.cfg.lock_audio,
                cond_video_ptr, cond_audio_ptr, seg_ptr, n_seg,
                sigma_v, sigma_a, t_v, t_a,
                v_pred_video_device, err);
        } else {
            dit_ok = im.dit->forward_step(video_x_device,
                                          text_embed_device, text_len,
                                          cond_video_ptr, cond_audio_ptr,
                                          seg_ptr, n_seg,
                                          sigma_v, sigma_a, t_v, t_a,
                                          v_pred_video_device, err);
        }
        p47_trace("stage B1: DiT forward step done");
        if (!dit_ok) {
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
    // phase 47: Stage B1 boundary — free the DiT stage buffer (the DiT weights
    // are released before Stage D loads the VAE decoders).
    if (q_ && im.stage_mgr_ready && im.dit_resident) {
        if (!im.stage_mgr.finish_stage(StageKind::StageB1_Sample, err)) {
            free_owned_latents();
            return fail(err, "Stage B1: DiT finish failed");
        }
        im.dit_resident = false;
        im.dit_staged = false;
        im.dit->release();
        p47_trace("stage B1: DiT stage finished (weights freed)");
    }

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
    // phase 47 (item 134): Stage D stage transition — the decoders are loaded
    // only for the decode (sequential: audio VAE decode, then video VAE
    // decode when a decoder adapter is attached via set_video_vae_decoder).
    // The DiT stage buffer was released at the Stage B1 boundary above.
    if (q_ && im.stage_mgr_ready && !im.avae_resident) {
        if (!im.stage_mgr.load_stage(StageKind::StageD_Decode, err)) {
            free_owned_latents();
            return fail(err, "Stage D: load failed: " + (err ? *err : std::string("")));
        }
        if (!im.stage_mgr.enter_stage(StageKind::StageD_Decode, err)) {
            free_owned_latents();
            return fail(err, "Stage D: enter failed");
        }
    }
    p47_trace("stage D: entered");
    Pixels video_pixels{};
    // phase 47: video VAE decode.  IVideoVae::decode is the phase-17 encoder-
    // only adapter (HostVideoVaeAdapter::decode returns "encoder-only"); a
    // real video VAE decoder is the separate xpu-av-vd VideoVaeDecoderXpu.
    // When the caller injects an IVideoVaeDecoder adapter (set_video_vae_
    // decoder: probe/plan/decode with the module's d_workspace plan), Stage D
    // calls its decode(latent, latent_t, h, w, workspace, ws_bytes, rgb,
    // &err) and copies the decoded RGB to a host-visible buffer for mux /
    // dump.  Without that adapter the IVideoVae::decode call is kept (the
    // encoder-only adapter fails closed "encoder-only" on the host, and the
    // host-stub IVideoVae returns "needs B70/SYCL").
    if (im.vdec) {
        // phase 47: stage the decoder weights into the Stage D stage buffer
        // (device path; the decoder module records the caller buffer as its
        // weight arena).  Host-stub path: stage(nullptr, 0) is accepted.
        if (q_ && im.stage_mgr_ready) {
            void* vdbuf = im.stage_mgr.buffer_for(StageKind::StageD_Decode);
            size_t vdbytes = im.stage_mgr.buffer_bytes_for(StageKind::StageD_Decode);
            if (!vdbuf) {
                free_owned_latents();
                return fail(err, "Stage D: video decoder stage buffer missing");
            }
            if (!im.vdec->stage(vdbuf, vdbytes, err)) {
                free_owned_latents();
                return fail(err, "Stage D: video decoder stage failed: " + (err ? *err : std::string("")));
            }
            p47_trace("stage D: video decoder staged");
        }
        const size_t ws_bytes = im.vdec->plan_workspace_bytes(latent_t, latent_h, latent_w);
        float* rgb_dev = nullptr;
        size_t rgb_n = 0;
        {
            // decoded frames: the VideoVaeDecoderXpu output frame plan
            // (t_lat == 1 -> 1 frame; otherwise the vendor temporal plan).
            const int32_t out_frames = im.vdec->output_frames(latent_t);
            rgb_n = static_cast<size_t>(3) * out_frames * latent_h * 16 * latent_w * 16;
            if (ws_bytes > 0) {
                SyclStageBufferAllocator ws_alloc(q_);
                void* ws = ws_alloc.alloc("stage_d_vdec_ws", ws_bytes, err);
                if (!ws) { free_owned_latents(); return fail(err, "Stage D: video decode workspace alloc failed: " + (err ? *err : std::string(""))); }
                void* rgb_buf = ws_alloc.alloc("stage_d_vdec_rgb", rgb_n * sizeof(float), err);
                if (!rgb_buf) { ws_alloc.free(ws); free_owned_latents(); return fail(err, "Stage D: video decode rgb alloc failed"); }
                const bool dok = im.vdec->decode(video_x_device, latent_t, latent_h, latent_w,
                                                  ws, ws_bytes, static_cast<float*>(rgb_buf), err);
                if (!dok) {
                    ws_alloc.free(rgb_buf); ws_alloc.free(ws); free_owned_latents();
                    return fail(err, "video decode failed: " + (err ? *err : std::string("")));
                }
                // device (malloc_device rgb_buf) -> host copy (q->memcpy +
                // wait) for mux / dump.
                p47_trace("stage D: video decoder decode returned");
                std::vector<float> host_rgb(rgb_n, 0.0f);
                q_->memcpy(host_rgb.data(), rgb_buf, rgb_n * sizeof(float));
                q_->wait();
                p47_trace("stage D: video rgb copied to host");
                im.outputs.video_pixels = std::move(host_rgb);
                im.outputs.video_shape = {1, 3, out_frames, latent_h * 16, latent_w * 16};
                im.outputs.has_video = true;
                ws_alloc.free(rgb_buf);
                ws_alloc.free(ws);
                rgb_dev = static_cast<float*>(im.outputs.video_pixels.data());
            } else {
                // host-stub decoder adapter: no workspace plan (host path)
                std::vector<float> tmp(rgb_n, 0.0f);
                if (!im.vdec->decode(video_x_device, latent_t, latent_h, latent_w,
                                      nullptr, 0, tmp.data(), err)) {
                    free_owned_latents();
                    return fail(err, "video decode failed: " + (err ? *err : std::string("")));
                }
                im.outputs.video_pixels = tmp;
                im.outputs.video_shape = {1, 3, out_frames, latent_h * 16, latent_w * 16};
                im.outputs.has_video = true;
                rgb_dev = im.outputs.video_pixels.data();
            }
            (void)rgb_dev;
        }
        video_pixels.data = im.outputs.video_pixels.data();
        video_pixels.shape = im.outputs.video_shape;
        video_pixels.on_device = false;
        video_pixels.owned = false;
    } else {
        if (!im.vvae->decode(video_x_device, latent_t, latent_h, latent_w,
                             nullptr, err)) {
            free_owned_latents();
            return fail(err, "video decode failed: " + *err);
        }
    }
    AudioLatent audio_latent{};
    // phase 43/45: HostMux PCM wiring.  The audio VAE decode outputs PCM
    // [B,2,T_a*800] (hop 800 samples per latent frame); the muxer consumes
    // that PCM (AudioLatent::pcm) instead of the latent shape.  phase 45:
    // allocate the PCM output buffer (Stage D buffer allocator when bound, or
    // host vector on the host-stub path), call avae->decode with the PCM
    // pointer, and attach the decoded PCM (host-visible) to AudioLatent
    // before muxing.  On the host-stub path decode() still returns
    // "needs B70/SYCL" first, so the host flow is unchanged.
    const int32_t audio_channels = 2;
    const int32_t hop = 800;   // AudioVaeXpu::AudioVaeConfig hop_length
    const int32_t pcm_samples = latent_t * hop;
    const size_t pcm_numel = static_cast<size_t>(audio_channels) * pcm_samples;
    std::vector<float> host_pcm;
    float* pcm_device = nullptr;
    // phase 46 (item 132): device PCM -> host-visible copy.  The audio VAE
    // decode writes PCM into a device buffer; HostMux reads PCM on the host.
    //   * no queue (host-stub path): host vector (phase 45 behaviour);
    //   * queue + caller allocator (pcm_allocator): decode into the allocator
    //     buffer, then copy to a host-visible staging buffer (pcm_copy_device_
    //     to_host: q->memcpy + wait) and attach THAT to AudioLatent::pcm;
    //   * queue without caller allocator: allocate the PCM buffer from a
    //     host-visible SYCL allocator (SyclStageHostBufferAllocator: malloc_host
    //     pinned USM) so the device writes host-readable memory directly
    //     (no extra copy).  Either way the muxer sees a host-visible pointer.
    // The PCM buffer is freed after mux (device path).
    SyclStageHostBufferAllocator host_pcm_alloc(q_);
    std::vector<float> pcm_staging;   // host-visible copy (device -> host)
    bool pcm_from_allocator = false;
    if (!q_) {
        host_pcm.assign(pcm_numel, 0.0f);
        pcm_device = host_pcm.data();
    } else if (im.pcm_allocator) {
        std::string alloc_err;
        pcm_device = static_cast<float*>(im.pcm_allocator->alloc(
            "stage_d_pcm", pcm_numel * sizeof(float), &alloc_err));
        if (!pcm_device) {
            return fail(err, "audio PCM buffer allocation failed: " + alloc_err);
        }
        pcm_from_allocator = true;
        pcm_staging.assign(pcm_numel, 0.0f);
    } else {
        std::string alloc_err;
        pcm_device = static_cast<float*>(host_pcm_alloc.alloc(
            "stage_d_pcm_host", pcm_numel * sizeof(float), &alloc_err));
        if (!pcm_device) {
            return fail(err, "audio PCM host-visible buffer allocation failed: " +
                                 alloc_err);
        }
    }
    // phase 47: stage the audio VAE module into the Stage D buffer (device
    // path; sequential after the video decoder decode — the decoder's arena is
    // freed/overwritten).  The audio VAE weights are 0.56 GiB, inside the
    // Stage D buffer sized by max(video VAE encoder, video decoder, audio VAE)
    // plans.
    if (q_ && im.stage_mgr_ready && !im.avae_resident) {
        void* adbuf = im.stage_mgr.buffer_for(StageKind::StageD_Decode);
        size_t adbytes = im.stage_mgr.buffer_bytes_for(StageKind::StageD_Decode);
        if (!adbuf) {
            if (q_ && pcm_from_allocator) im.pcm_allocator->free(pcm_device);
            else if (q_) host_pcm_alloc.free(pcm_device);
            free_owned_latents();
            return fail(err, "Stage D: audio VAE stage buffer missing");
        }
        if (!im.avae->stage(adbuf, adbytes, err)) {
            if (q_ && pcm_from_allocator) im.pcm_allocator->free(pcm_device);
            else if (q_) host_pcm_alloc.free(pcm_device);
            free_owned_latents();
            return fail(err, "Stage D: audio VAE stage failed: " + (err ? *err : std::string("")));
        }
        im.avae_resident = true;
        p47_trace("stage D: audio VAE staged");
    }
    if (!im.avae->decode(audio_x_device, 1, audio_channels, latent_t,
                         pcm_device, err)) {
        if (q_ && pcm_from_allocator) im.pcm_allocator->free(pcm_device);
        else if (q_) host_pcm_alloc.free(pcm_device);
        free_owned_latents();
        return fail(err, "audio decode failed: " + *err);
    }
    p47_trace("stage D: audio decode returned");
    const float* pcm_host_ptr = pcm_device;
    if (q_) q_->wait();   // phase 47: ensure the decode kernels finished before host reads
    if (q_ && pcm_from_allocator) {
        // device PCM -> host-visible staging (q->memcpy + wait)
        if (!pcm_copy_device_to_host(q_, pcm_device, pcm_staging.data(),
                                     pcm_numel, err)) {
            im.pcm_allocator->free(pcm_device);
            return fail(err, "audio PCM device->host copy failed: " + *err);
        }
        pcm_host_ptr = pcm_staging.data();
    }
    audio_latent.pcm = pcm_host_ptr;     // decoded PCM (host-visible)
    audio_latent.pcm_channels = audio_channels;
    audio_latent.pcm_samples = pcm_samples;
    // phase 47: record the decoded audio (host-visible copy) for inspection /
    // dump.  The PCM buffer is host-visible (malloc_host pinned USM or the
    // host-stub vector) or copied to the host-visible staging buffer above.
    im.outputs.audio_pcm.assign(pcm_host_ptr, pcm_host_ptr + pcm_numel);
    im.outputs.audio_channels = audio_channels;
    im.outputs.audio_samples = pcm_samples;
    im.outputs.latent_t = latent_t; im.outputs.latent_h = latent_h;
    im.outputs.latent_w = latent_w;
    im.outputs.has_audio = im.outputs.audio_pcm.size() == pcm_numel;
    p47_trace("stage D: mux starting");
    const bool mux_ok = im.mux->mux(video_pixels, audio_latent, im.cfg.out_path, err);
    p47_trace("stage D: mux returned");
    if (q_ && pcm_from_allocator) {
        im.pcm_allocator->free(pcm_device);   // freed after mux (device path)
    } else if (q_) {
        host_pcm_alloc.free(pcm_device);      // host-visible USM freed after mux
    }
    audio_latent.pcm = nullptr;
    // phase 49 (item 141): final-latent dump (the sampler's x stream: video
    // then audio, the tensors the decoders just consumed) for owner-gold
    // parity diagnosis.  Host copy via q_->memcpy + wait; fail-closed.
    if (!im.dump_latent_path.empty()) {
        std::vector<float> lat(video_numel + audio_numel, 0.0f);
        if (q_) {
            q_->memcpy(lat.data(), video_x_device, video_numel * sizeof(float));
            q_->memcpy(lat.data() + video_numel, audio_x_device, audio_numel * sizeof(float));
            q_->wait();
        } else {
            std::memcpy(lat.data(), video_x_device, video_numel * sizeof(float));
            std::memcpy(lat.data() + video_numel, audio_x_device, audio_numel * sizeof(float));
        }
        std::FILE* lf = std::fopen(im.dump_latent_path.c_str(), "wb");
        if (!lf) return fail(err, "output dump: latent write failed (open)");
        const size_t nw = std::fwrite(lat.data(), sizeof(float), lat.size(), lf);
        std::fclose(lf);
        if (nw != lat.size()) return fail(err, "output dump: latent write failed");
    }
    free_owned_latents();
    // phase 47: Stage D boundary — free the Stage D buffer (only when the
    // stage was entered: device path; the host-stub path never enters D).
    if (q_ && im.stage_mgr_ready &&
        im.stage_mgr.log().state_of(StageKind::StageD_Decode) ==
            StageResidencyState::Running) {
        if (!im.stage_mgr.finish_stage(StageKind::StageD_Decode, err)) {
            return fail(err, "Stage D: finish failed");
        }
    }
    im.avae_resident = false;
    if (!mux_ok) {
        return fail(err, "mux failed: " + *err);
    }
    // phase 47: optional output dump (raw f32 + summary json).  Written on the
    // host from the captured host-visible copies; fail-closed (a requested
    // dump that cannot be written is an error).
    if (!im.dump_video_path.empty() || !im.dump_audio_path.empty() ||
        !im.dump_summary_path.empty() || !im.dump_text_embed_path.empty()) {
        auto write_f32 = [](const std::string& path, const std::vector<float>& v) -> bool {
            std::FILE* f = std::fopen(path.c_str(), "wb");
            if (!f) return false;
            const size_t n = std::fwrite(v.data(), sizeof(float), v.size(), f);
            std::fclose(f);
            return n == v.size();
        };
        // phase 48: Stage A TE hidden state host copy (text_embed_host is the
        // relayout'ed [text_len, 5376] f32: the first 5120 columns are the TE
        // hidden, zero-padded to the DiT hidden size).  Empty when no TE run.
        if (!im.dump_text_embed_path.empty()) {
            if (im.text_embed_host.empty() ||
                !write_f32(im.dump_text_embed_path, im.text_embed_host)) {
                return fail(err, "output dump: text embed write failed");
            }
        }
        if (!im.dump_video_path.empty()) {
            if (!im.outputs.has_video ||
                !write_f32(im.dump_video_path, im.outputs.video_pixels)) {
                err ? (*err = "output dump: video write failed") : *err;
                return fail(err, "output dump: video write failed");
            }
        }
        if (!im.dump_audio_path.empty()) {
            if (!im.outputs.has_audio ||
                !write_f32(im.dump_audio_path, im.outputs.audio_pcm)) {
                return fail(err, "output dump: audio write failed");
            }
        }
        if (!im.dump_summary_path.empty()) {
            std::FILE* f = std::fopen(im.dump_summary_path.c_str(), "w");
            if (!f) return fail(err, "output dump: summary write failed");
            std::fprintf(f,
                "{\"ok\": true, \"latent_t\": %d, \"latent_h\": %d, \"latent_w\": %d, "
                "\"has_video\": %s, \"video_numel\": %zu, \"video_shape\": [%lld,%lld,%lld,%lld,%lld], "
                "\"has_audio\": %s, \"pcm_channels\": %d, \"pcm_samples\": %d, \"pcm_numel\": %zu, "
                "\"stage_ms\": [%.1f, %.1f, %.1f, %.1f, %.1f]}\n",
                latent_t, latent_h, latent_w,
                im.outputs.has_video ? "true" : "false",
                im.outputs.has_video ? im.outputs.video_pixels.size() : 0,
                (long long)im.outputs.video_shape[0], (long long)im.outputs.video_shape[1],
                (long long)im.outputs.video_shape[2], (long long)im.outputs.video_shape[3],
                (long long)im.outputs.video_shape[4],
                im.outputs.has_audio ? "true" : "false",
                im.outputs.audio_channels, im.outputs.audio_samples,
                im.outputs.audio_pcm.size(),
                result.stage_ms[0], result.stage_ms[1], result.stage_ms[2],
                result.stage_ms[3], result.stage_ms[4]);
            std::fclose(f);
        }
    }
    p47_trace("stage D: dump done");
    double tD = now_ms() - t0;
    stage_timer(4, tD);
    im.outputs.mux_path = im.cfg.out_path;
    result.frames_out = im.outputs.has_video
                            ? static_cast<int32_t>(im.outputs.video_shape[2])
                            : im.cfg.length;
    result.width_out = im.outputs.has_video
                           ? static_cast<int32_t>(im.outputs.video_shape[4])
                           : im.cfg.width;
    result.height_out = im.outputs.has_video
                            ? static_cast<int32_t>(im.outputs.video_shape[3])
                            : im.cfg.height;
    return true;

    result.frames_out = im.cfg.length;
    result.width_out = im.cfg.width;
    result.height_out = im.cfg.height;
    return true;
}

bool Pipeline::is_prepared() const noexcept {
    return impl_ && impl_->prepared;
}

Pipeline::StagePlanSummary Pipeline::stage_plan_summary() const noexcept {
    StagePlanSummary out;
    if (!impl_ || !impl_->stage_plan_ready) return out;
    const auto& sp = impl_->stage_plan;
    out.te_bytes = impl_->measured_plan_bytes[0];
    out.dit_bytes = impl_->measured_plan_bytes[1];
    out.video_vae_bytes = impl_->measured_plan_bytes[2];
    out.audio_vae_bytes = impl_->measured_plan_bytes[3];
    out.max_stage_bytes = impl_->measured_plan_bytes[4];
    out.required_bytes = impl_->measured_plan_bytes[5];
    out.persistent_bytes = sp.persistent_bytes;
    out.fits = sp.fits;
    out.n_stages = static_cast<int>(sp.stages.size());
    return out;
}

std::string Pipeline::stage_transition_log() const {
    if (!impl_) return std::string();
    std::ostringstream oss;
    for (const auto& t : impl_->stage_mgr.log().transitions()) {
        oss << stage_name(t.kind) << " " << static_cast<int>(t.before) << "->"
            << static_cast<int>(t.after) << " ok=" << (t.ok ? 1 : 0) << " "
            << t.detail << "\n";
    }
    return oss.str();
}

bool Pipeline::te_stage_resident() const noexcept {
    return impl_ && impl_->te_resident;
}
bool Pipeline::dit_stage_resident() const noexcept {
    return impl_ && impl_->dit_resident;
}
const Pipeline::StageDOutputs& Pipeline::last_outputs() const noexcept {
    static const StageDOutputs kEmpty;
    return impl_ ? impl_->outputs : kEmpty;
}
const std::vector<float>& Pipeline::last_text_embed() const noexcept {
    static const std::vector<float> kEmpty;
    return impl_ ? impl_->text_embed_host : kEmpty;
}
int32_t Pipeline::last_text_len() const noexcept {
    return impl_ ? impl_->stage_a.text_len : 0;
}
void Pipeline::set_text_embed_dump_path(const std::string& path) {
    if (impl_) impl_->dump_text_embed_path = path;
}
void Pipeline::set_latent_dump_path(const std::string& path) {
    if (impl_) impl_->dump_latent_path = path;
}
void Pipeline::set_output_dump_paths(const std::string& video_path,
                                     const std::string& audio_path,
                                     const std::string& summary_path) {
    if (!impl_) return;
    impl_->dump_video_path = video_path;
    impl_->dump_audio_path = audio_path;
    impl_->dump_summary_path = summary_path;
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
    // phase 47: free any residual stage buffer (a run() that returned early
    // can leave the TE / DiT / Stage D stage buffer allocated).  The
    // allocator is still bound to the stage manager (set in prepare()).
    if (im.stage_mgr_ready) {
        im.stage_mgr.free_all_buffers();
        im.stage_mgr_ready = false;
    }
    im.te_resident = im.dit_resident = im.avae_resident = im.vvae_resident = false;
    im.prepared = false;
}

}  // namespace xpu_pipeline
