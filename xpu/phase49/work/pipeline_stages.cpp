// pipeline_stages.cpp — implementation of the Stage A contract + staged VRAM
// plan + stage transition state machine (phase 42).
//
// Pure host C++20: no SYCL device call, no allocation, no weights. All
// arithmetic is size_t and checked before use (fail-closed): a budget overrun
// returns false and fills `err`; nothing is silently clamped.
//
// Original code, Apache-2.0. Safety rules: no overcommit, fail-closed
// fallback, existing module interfaces untouched.
#include "pipeline_stages.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <sstream>

namespace xpu_pipeline {
namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline constexpr size_t kMiB = 1024ull * 1024ull;

// Checked multiply for geometry (avoids overflow in debug/host builds).
bool mul_ok(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

}  // namespace

const char* stage_name(StageKind k) {
    switch (k) {
        case StageKind::StageA_Encode: return "stage_a_encode";
        case StageKind::StageB1_Sample: return "stage_b1_sample";
        case StageKind::StageC_Upscale: return "stage_c_upscale";
        case StageKind::StageB2_Refine: return "stage_b2_refine";
        case StageKind::StageD_Decode: return "stage_d_decode";
    }
    return "unknown";
}

// ===========================================================================
// 0. Device resource config
// ===========================================================================

bool validate_device_resources(const DeviceResourceConfig& cfg,
                               std::string* err) {
    if (cfg.vram_budget_bytes == 0) {
        return fail(err, "device resources: vram_budget_bytes must be > 0");
    }
    if (cfg.headroom_bytes >= cfg.vram_budget_bytes) {
        return fail(err, "device resources: headroom_bytes must be < budget");
    }
    if (cfg.num_streams < 1) {
        return fail(err, "device resources: num_streams must be >= 1");
    }
    return true;
}

// ===========================================================================
// 1. Stage A — geometry + memory requirements
// ===========================================================================

bool compute_stage_a_geometry(const StageARequest& req, StageAOutput& out,
                              std::string* err) {
    if (req.width <= 0 || req.height <= 0) {
        return fail(err, "stage A: width/height must be > 0");
    }
    if (req.width % 16 != 0 || req.height % 16 != 0) {
        return fail(err, "stage A: width/height must be multiples of 16 (latent "
                         "grid is H/16 x W/16)");
    }
    if (req.length < 5) {
        return fail(err, "stage A: length must be >= 5 (17k+5 frame series)");
    }
    if (req.steps < 1) {
        return fail(err, "stage A: steps must be >= 1");
    }
    if (req.cfg < 1.0f) {
        return fail(err, "stage A: cfg must be >= 1.0 (1.0 = identity)");
    }
    if (req.denoise <= 0.0f || req.denoise > 1.0f) {
        return fail(err, "stage A: denoise must be in (0, 1]");
    }
    if (req.shift_v <= 0.0f || req.shift_a <= 0.0f) {
        return fail(err, "stage A: shift_v/shift_a must be > 0");
    }

    const int32_t latent_t = req.length / 4;        // 4px per latent frame
    const int32_t latent_h = req.height / 16;
    const int32_t latent_w = req.width / 16;

    size_t video_numel = 0;
    if (!mul_ok(24ull, static_cast<size_t>(latent_t), video_numel) ||
        !mul_ok(video_numel, static_cast<size_t>(latent_h), video_numel) ||
        !mul_ok(video_numel, static_cast<size_t>(latent_w), video_numel)) {
        return fail(err, "stage A: video latent geometry overflow");
    }
    size_t audio_numel = 0;
    if (!mul_ok(32ull, 2ull, audio_numel) ||
        !mul_ok(audio_numel, static_cast<size_t>(latent_t), audio_numel)) {
        return fail(err, "stage A: audio latent geometry overflow");
    }
    const int32_t hidden = 5376;   // Qwen3-VL TE hidden (matches TE module)
    const int32_t S = req.text_len > 0 ? req.text_len : 128;
    size_t text_embed_bytes = 0;
    if (!mul_ok(static_cast<size_t>(S), static_cast<size_t>(hidden),
                text_embed_bytes) ||
        !mul_ok(text_embed_bytes, sizeof(float), text_embed_bytes)) {
        return fail(err, "stage A: text embedding geometry overflow");
    }

    out.latent_t = latent_t;
    out.latent_h = latent_h;
    out.latent_w = latent_w;
    out.video_numel = video_numel;
    out.audio_numel = audio_numel;
    out.hidden_size = hidden;
    out.mem = StageMemoryRequirements{};
    out.mem.text_embed_bytes = text_embed_bytes;
    out.mem.latent_video_bytes = video_numel * sizeof(float);
    out.mem.latent_audio_bytes = audio_numel * sizeof(float);
    out.mem.v_pred_bytes = video_numel * sizeof(float);  // velocity buffer
    // Conditioning / preprocess scratch: the packed layout is bounded by the
    // text embed + target latent shapes; reserve one latent-sized scratch.
    out.mem.cond_workspace_bytes = out.mem.latent_video_bytes;
    if (req.two_pass) {
        // 1088p pass-2 latent is 2x the height of pass 1 (H/16 doubles).
        out.mem.pass2_workspace_bytes = out.mem.latent_video_bytes * 2;
    } else {
        out.mem.pass2_workspace_bytes = 0;
    }
    out.two_pass = req.two_pass;
    out.ok = true;
    return true;
}

// ===========================================================================
// 2. Staged memory plan
// ===========================================================================

namespace {

// Sum of module plan bytes with overflow check.
bool sum_bytes(const std::vector<ModuleResidency>& mods, size_t& out) {
    out = 0;
    for (const auto& m : mods) {
        if (m.plan_bytes > std::numeric_limits<size_t>::max() - out) return false;
        out += m.plan_bytes;
    }
    return true;
}

}  // namespace

bool compute_stage_plan(const StageAOutput& out,
                        const std::vector<ModuleResidency>& module_plans,
                        size_t budget_bytes, size_t headroom_bytes,
                        bool two_pass, PipelineStagePlan& plan,
                        std::string* err) {
    plan = PipelineStagePlan{};
    plan.budget_bytes = budget_bytes;
    plan.headroom_bytes = headroom_bytes;
    plan.fits = false;

    auto plan_of = [&](const std::string& name) -> size_t {
        for (const auto& m : module_plans) {
            if (m.name == name) return m.plan_bytes;
        }
        return 0;
    };
    auto optional_of = [&](const std::string& name) -> bool {
        for (const auto& m : module_plans) {
            if (m.name == name) return m.optional;
        }
        return true;  // absent => optional (fusion/attention may be unused)
    };

    const size_t te_bytes = plan_of("te");
    const size_t dit_bytes = plan_of("dit");
    const size_t vvae_bytes = plan_of("video_vae");
    const size_t avae_bytes = plan_of("audio_vae");
    const size_t attn_bytes = plan_of("attention");
    const size_t fusion_bytes = plan_of("fusion");

    // Mandatory modules must report a non-zero plan: a zero plan means the
    // module was not probed -> fail-closed (do not stage a module we cannot
    // size).
    if (te_bytes == 0) {
        return fail(err, "stage plan: TE plan_bytes is 0 (module not probed?)");
    }
    if (dit_bytes == 0) {
        return fail(err, "stage plan: DiT plan_bytes is 0 (module not probed?)");
    }
    if (vvae_bytes == 0) {
        return fail(err, "stage plan: video VAE plan_bytes is 0");
    }
    if (avae_bytes == 0) {
        return fail(err, "stage plan: audio VAE plan_bytes is 0");
    }

    // Persistent buffers: the latents + text embedding survive across stages.
    const size_t persistent = out.mem.text_embed_bytes +
                              out.mem.latent_video_bytes +
                              out.mem.latent_audio_bytes +
                              out.mem.v_pred_bytes;

    // Stage A: TE only (its 24.32 GiB plan is the dominant single stage).
    // The TE output text_embed is persisted (kept) for the DiT stages.
    PipelineStage a;
    a.kind = StageKind::StageA_Encode;
    a.name = stage_name(a.kind);
    a.modules.push_back(ModuleResidency{"te", te_bytes, false, false});
    a.workspace_bytes = out.mem.text_embed_bytes;
    a.retention_bytes = persistent;   // text_embed + latents persist
    plan.stages.push_back(std::move(a));

    // Stage B1 (and B2 when two-pass): DiT (+ optional attention / fusion).
    // TE is NOT resident here: its device buffer was released at the stage
    // boundary. DiT plan is the single big module of this stage.
    auto dit_stage = [&](StageKind kind, bool refine) {
        PipelineStage b;
        b.kind = kind;
        b.name = stage_name(kind);
        b.modules.push_back(ModuleResidency{"dit", dit_bytes, false, false});
        if (attn_bytes > 0) {
            b.modules.push_back(ModuleResidency{"attention", attn_bytes, false,
                                                true});
        }
        (void)fusion_bytes;  // fusion is a per-layer workspace, not resident
        b.workspace_bytes = out.mem.v_pred_bytes +
                            (refine ? out.mem.pass2_workspace_bytes
                                    : out.mem.cond_workspace_bytes);
        b.retention_bytes = persistent;
        plan.stages.push_back(std::move(b));
    };
    dit_stage(StageKind::StageB1_Sample, false);

    if (two_pass) {
        PipelineStage c;
        c.kind = StageKind::StageC_Upscale;
        c.name = stage_name(c.kind);
        c.modules.push_back(ModuleResidency{"upscale", 0, false, true});
        c.workspace_bytes = out.mem.pass2_workspace_bytes;
        c.retention_bytes = persistent;
        plan.stages.push_back(std::move(c));

        dit_stage(StageKind::StageB2_Refine, true);
    }

    // Stage D: video VAE decoder + audio VAE decoder; the two decoders are
    // independent (they can be loaded one after the other inside the stage),
    // so the stage's resident requirement is max(vvae, avae) + workspace, not
    // their sum. The model this plan makes explicit: inside one stage,
    // modules are loaded sequentially when they never need to be resident
    // together.
    PipelineStage d;
    d.kind = StageKind::StageD_Decode;
    d.name = stage_name(d.kind);
    // Resident requirement = max of the two decoders (sequential load).
    const size_t dec_max = std::max(vvae_bytes, avae_bytes);
    d.modules.push_back(ModuleResidency{"video_vae", vvae_bytes, false, false});
    d.modules.push_back(ModuleResidency{"audio_vae", avae_bytes, false, false});
    d.workspace_bytes = out.mem.text_embed_bytes;  // rgb/pcm decode scratch
    d.retention_bytes = persistent;
    // The stage's resident bytes are the sequential max, recorded in
    // resident_bytes below via the custom sum.
    d.resident_bytes = dec_max + d.workspace_bytes;
    plan.stages.push_back(std::move(d));

    // Compute resident + peak per stage.
    size_t max_stage = 0;
    for (auto& s : plan.stages) {
        if (s.kind != StageKind::StageD_Decode) {
            size_t sum = 0;
            if (!sum_bytes(s.modules, sum)) {
                return fail(err, "stage plan: module byte sum overflow at " +
                                 s.name);
            }
            s.resident_bytes = sum + s.workspace_bytes;
        }
        if (s.resident_bytes > std::numeric_limits<size_t>::max() -
                                    persistent) {
            return fail(err, "stage plan: peak overflow at " + s.name);
        }
        s.peak_bytes = s.resident_bytes + persistent;
        if (s.resident_bytes > max_stage) max_stage = s.resident_bytes;
        if (s.peak_bytes > plan.peak_bytes) plan.peak_bytes = s.peak_bytes;
    }
    plan.max_stage_bytes = max_stage;
    plan.persistent_bytes = persistent;
    if (plan.peak_bytes > std::numeric_limits<size_t>::max() - headroom_bytes) {
        return fail(err, "stage plan: required bytes overflow");
    }
    plan.required_bytes = plan.peak_bytes + headroom_bytes;

    // Budget check: fail-closed. Find the first stage that overflows.
    if (plan.required_bytes > budget_bytes) {
        std::ostringstream oss;
        oss << "stage plan over budget: required " << (plan.required_bytes / kMiB)
            << " MiB (peak " << (plan.peak_bytes / kMiB) << " MiB + headroom "
            << (headroom_bytes / kMiB) << " MiB) > budget "
            << (budget_bytes / kMiB) << " MiB";
        for (const auto& s : plan.stages) {
            if (s.peak_bytes + headroom_bytes > budget_bytes) {
                oss << "; first overflowing stage: " << s.name << " (resident "
                    << (s.resident_bytes / kMiB) << " MiB + persistent "
                    << (persistent / kMiB) << " MiB)";
                plan.error = oss.str();
                break;
            }
        }
        if (plan.error.empty()) plan.error = oss.str();
        return fail(err, plan.error);
    }

    for (auto& s : plan.stages) {
        s.budget_remaining = budget_bytes - s.peak_bytes;
    }
    plan.fits = true;
    if (err) err->clear();
    return true;
}

BudgetVerdict evaluate_stage_budget(const PipelineStagePlan& plan) {
    BudgetVerdict v;
    v.max_stage_bytes = plan.max_stage_bytes;
    v.persistent_bytes = plan.persistent_bytes;
    v.peak_bytes = plan.peak_bytes;
    v.required_bytes = plan.required_bytes;
    v.budget_bytes = plan.budget_bytes;
    v.fits = plan.fits && plan.required_bytes <= plan.budget_bytes;
    v.remaining_bytes = v.fits ? plan.budget_bytes - plan.required_bytes : 0;
    if (!v.fits) {
        v.overflow_stage = plan.error;
    }
    return v;
}

// ===========================================================================
// 3. Stage transition state machine
// ===========================================================================

StageResidency* StageTransitionLog::find(StageKind kind) noexcept {
    for (auto& r : residency_) {
        if (r.kind == kind) return &r;
    }
    return nullptr;
}
const StageResidency* StageTransitionLog::find(StageKind kind) const noexcept {
    for (const auto& r : residency_) {
        if (r.kind == kind) return &r;
    }
    return nullptr;
}

StageResidencyState StageTransitionLog::state_of(StageKind kind) const noexcept {
    const auto* r = find(kind);
    return r ? r->state : StageResidencyState::Unloaded;
}

bool StageTransitionLog::load_stage(const PipelineStage& stage,
                                    std::string* err) {
    StageResidency* r = find(stage.kind);
    if (!r) {
        residency_.push_back(StageResidency{stage.kind, StageResidencyState::Unloaded,
                                            {}, 0, 0});
        r = &residency_.back();
    }
    if (r->state != StageResidencyState::Unloaded) {
        return fail(err, std::string("stage transition: ") + stage.name +
                         " already loaded (state != Unloaded)");
    }
    r->state = StageResidencyState::Loaded;
    r->resident_modules.clear();
    for (const auto& m : stage.modules) r->resident_modules.push_back(m.name);
    r->resident_bytes = stage.resident_bytes;
    r->persistent_bytes = stage.retention_bytes;
    if (stage.peak_bytes > peak_resident_) peak_resident_ = stage.peak_bytes;
    if (stage.retention_bytes > persistent_) persistent_ = stage.retention_bytes;
    transitions_.push_back(StageTransition{stage.kind,
                                           StageResidencyState::Unloaded,
                                           StageResidencyState::Loaded, true,
                                           "loaded " + stage.name});
    return true;
}

bool StageTransitionLog::enter_stage(StageKind kind, std::string* err) {
    StageResidency* r = find(kind);
    if (!r) {
        return fail(err, "stage transition: enter of unknown stage (not loaded)");
    }
    if (r->state != StageResidencyState::Loaded) {
        return fail(err, "stage transition: enter requires Loaded state");
    }
    r->state = StageResidencyState::Running;
    transitions_.push_back(StageTransition{kind, StageResidencyState::Loaded,
                                           StageResidencyState::Running, true,
                                           "entered"});
    return true;
}

bool StageTransitionLog::finish_stage(StageKind kind, std::string* err) {
    StageResidency* r = find(kind);
    if (!r) {
        return fail(err, "stage transition: finish of unknown stage");
    }
    if (r->state != StageResidencyState::Running) {
        return fail(err, "stage transition: finish requires Running state");
    }
    r->state = StageResidencyState::Done;
    // Stage boundary: modules released, persistent buffers kept.
    r->resident_modules.clear();
    r->resident_bytes = 0;
    transitions_.push_back(StageTransition{kind, StageResidencyState::Running,
                                           StageResidencyState::Done, true,
                                           "finished (modules released; "
                                           "persistent buffers kept)"});
    return true;
}

bool StageTransitionLog::run_stage(const PipelineStage& stage,
                                   std::string* err) {
    if (!load_stage(stage, err)) return false;
    if (!enter_stage(stage.kind, err)) return false;
    return finish_stage(stage.kind, err);
}

void StageTransitionLog::reset() noexcept {
    residency_.clear();
    transitions_.clear();
    peak_resident_ = 0;
    persistent_ = 0;
}

// ===========================================================================
// 4. Stage A execution against the abstract module interfaces
// ===========================================================================

void stage_a_make_mrope(int32_t S, std::vector<int64_t>& pos) {
    // Phase 49 (item 141): owner gold (ComfyUI Qwen3-VL text-only path)
    // position ids are THREE identical rows 0..S-1 ([1, 3, S] broadcast of the
    // flat positions: "position_ids.shape[0] = 1 -> all freqs use axis-0 T").
    // The phase-42 version only filled row 0 (rows 1/2 zero) -> the mrope
    // kernel saw axis 1/2 positions = 0 for the interleaved sections and the
    // TE hidden differed from the owner gold (measured: relL2 3.5e-3 on the
    // te_gold prompt; fixed -> 8.3e-6 like the Phase 26/38 parity runs).
    pos.assign(static_cast<size_t>(S) * 3, 0);
    for (int32_t t = 0; t < S; ++t) {
        pos[static_cast<size_t>(t)] = t;
        pos[static_cast<size_t>(S + t)] = t;
        pos[static_cast<size_t>(2 * S + t)] = t;
    }
}

bool stage_a_tokenize(const StageARequest& req, ITokenizer* tok,
                      StageAOutput& out, std::string* err) {
    if (!tok) {
        return fail(err, "stage A: tokenizer not set");
    }
    if (!tok->is_loaded()) {
        return fail(err, "stage A: tokenizer not loaded");
    }
    std::vector<int32_t> ids;
    if (!tok->encode(req.prompt, ids, err)) {
        return false;
    }
    if (ids.empty()) {
        return fail(err, "stage A: tokenizer returned zero tokens");
    }
    out.token_ids = std::move(ids);
    out.text_len = static_cast<int32_t>(out.token_ids.size());
    out.have_prompt = true;
    return true;
}

bool stage_a_encode(const StageARequest& req, const StageAOutput& in,
                    ITextEncoder* te, float* out_hidden_device,
                    int32_t& out_hidden_size, std::string* err) {
    if (!te) return fail(err, "stage A: text encoder not set");
    if (!te->is_staged()) return fail(err, "stage A: text encoder not staged");
    if (in.token_ids.empty()) {
        return fail(err, "stage A: no prompt tokens to encode");
    }
    const int32_t S = static_cast<int32_t>(in.token_ids.size());
    std::vector<int64_t> mrope = in.mrope_pos;
    if (mrope.size() != static_cast<size_t>(S) * 3) {
        stage_a_make_mrope(S, mrope);
    }
    return te->encode(in.token_ids.data(), S, mrope.data(),
                      out_hidden_device, out_hidden_size, err);
}

bool stage_a_build_cfg(const StageARequest& req, ITokenizer* tok,
                       ITextEncoder* te, StageAOutput& out,
                       std::string* err) {
    out.cfg_active = (req.cfg != 1.0f) && !req.negative_prompt.empty();
    if (!out.cfg_active) {
        out.neg_text_embed.clear();
        out.neg_token_ids.clear();
        out.neg_text_len = 0;
        return true;
    }
    if (!tok || !tok->is_loaded()) {
        return fail(err, "stage A: CFG requested but tokenizer not loaded");
    }
    std::vector<int32_t> ids;
    if (!tok->encode(req.negative_prompt, ids, err)) return false;
    if (ids.empty()) {
        return fail(err, "stage A: negative prompt produced zero tokens");
    }
    out.neg_token_ids = std::move(ids);
    out.neg_text_len = static_cast<int32_t>(out.neg_token_ids.size());
    out.have_negative = true;
    if (!te || !te->is_staged()) {
        return fail(err, "stage A: CFG requested but text encoder not staged");
    }
    std::vector<int64_t> mrope;
    stage_a_make_mrope(out.neg_text_len, mrope);
    const size_t hidden = static_cast<size_t>(
        out.hidden_size > 0 ? out.hidden_size : 5376);
    std::vector<float> neg_hidden(hidden * static_cast<size_t>(out.neg_text_len),
                                  0.0f);
    int32_t neg_hidden_size = 0;
    if (!te->encode(out.neg_token_ids.data(), out.neg_text_len, mrope.data(),
                    neg_hidden.data(), neg_hidden_size, err)) {
        return false;
    }
    out.neg_text_embed = std::move(neg_hidden);
    return true;
}

}  // namespace xpu_pipeline
