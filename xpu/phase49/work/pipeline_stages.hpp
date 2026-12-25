// pipeline_stages.hpp — Stage A input stage + staged VRAM planning for the
// xuan-XPU standalone pipeline (phase 42).
//
// Phase 40 gap analysis showed two P0 gaps in the item-33 pipeline skeleton:
//   (1) Stage A (condition / TE encoding) was empty: prepare() summed every
//       module plan into ONE device buffer and run() never called the text
//       encoder or allocated any latent buffer;
//   (2) the single-buffer sum (TE 24.32 GiB + DiT + VAE) can never fit the
//       B70 32 GiB budget -> prepare() would fail with real weights.
//
// This header adds:
//   * PipelineInputStage  — the explicit Stage A input contract (prompt /
//     tokenizer direction, token ids + mrope position ids, CFG / negative
//     prompt, reference media, sampler settings, device resource config);
//   * PipelineStagePlan / compute_stage_plan() — staged memory planning: each
//     module is loaded in its own stage and unloaded at the stage boundary;
//     only the max single-stage requirement + the persistent latent buffers
//     must fit the budget (NOT the sum of all module plans);
//   * StageTransition / StageTransitionRecord — a small state machine that
//     models stage load / unload / reuse so host tests can verify transitions
//     without any device;
//   * Stage A execution helpers (make_stage_a_plan / run_stage_a_encode /
//     build_cfg_inputs) that only call the existing abstract module
//     interfaces (ITextEncoder::plan_device_bytes/stage/encode, ISampler,
//     ITokenizer) — no GPU, no real weights.
//
// Original code, Apache-2.0. PROTOTYPE: host C++20 only; no DPC++ needed.
// Safety rules honoured: no overcommit (budget check before any allocation),
// fail-closed (budget overrun returns an error, never silently clamps),
// existing dense/p10/ComfyUI paths untouched.
#pragma once

#include "module_interfaces.hpp"

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>

namespace xpu_pipeline {

// ===========================================================================
// 1. Stage A — input stage (prompt / tokenization / TE condition / config)
// ===========================================================================

// What the caller wants to generate. Mirrors PipelineConfig but is the
// explicit Stage A contract consumed by the pipeline (Phase 42).
struct StageARequest {
    std::string prompt;
    std::string negative_prompt;      // CFG / negative prompt (empty => none)
    float cfg = 1.0f;                 // 1.0 => identity, no unconditional pass
    int32_t width = 1344;
    int32_t height = 768;
    int32_t length = 124;             // frames; snaps to 17k+5 series
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    int32_t text_len = 128;           // max text tokens (TE plan / layout)
    int32_t neg_text_len = 32;
    bool two_pass = false;
    std::vector<std::string> ref_images;
    std::vector<std::string> ref_videos;
    std::vector<std::string> ref_audios;
    // Device resource configuration (Stage A "device resource config").
    size_t vram_budget_mib = 32768;   // B70 32 GiB
    size_t headroom_mib = 256;        // safety headroom kept free
    int32_t num_streams = 3;          // compute / H2D / D2H
    std::string out_path;
};

// Per-stage device requirement, in bytes, before any allocation.
// A stage that allocates its own activation workspace reports it here
// (e.g. CFG doubles the text-embedding workspace; two-pass adds pass-2
// scratch). 0 => no workspace beyond the module plan.
struct StageMemoryRequirements {
    size_t text_embed_bytes = 0;      // [S, hidden] f32 (TE output / cfg buffer)
    size_t latent_video_bytes = 0;    // [24, T, H/16, W/16] f32
    size_t latent_audio_bytes = 0;    // [32, 2, T_a] f32
    size_t v_pred_bytes = 0;          // DiT velocity output buffer
    size_t cond_workspace_bytes = 0;  // preprocess/conditioning scratch
    size_t pass2_workspace_bytes = 0; // two-pass upscale scratch
};

// Stage A — enumerated pipeline phases (matches PipelineResult::stage_ms).
enum class StageKind : int32_t {
    StageA_Encode = 0,   // TE condition encoding + conditioning inputs
    StageB1_Sample = 1,  // pass-1 DiT sampling loop
    StageC_Upscale = 2,  // 3D latent upscale (two-pass only)
    StageB2_Refine = 3,  // pass-2 DiT refine (two-pass only)
    StageD_Decode = 4,   // VAE decode + mux
};

// Stage A output: everything the downstream stages (B/C/D) consume.
struct StageAOutput {
    std::vector<int32_t> token_ids;        // prompt tokens (fallback per-byte)
    std::vector<int32_t> neg_token_ids;    // negative prompt tokens (CFG)
    std::vector<int64_t> mrope_pos;        // [3, S] position ids (synthetic if none)
    int32_t text_len = 0;                  // number of prompt tokens
    int32_t neg_text_len = 0;              // number of negative tokens
    int32_t hidden_size = 0;               // TE hidden size (5376)
    // f32 host-visible copy of the TE hidden state [S, hidden] (validation).
    std::vector<float> text_embed;
    std::vector<float> neg_text_embed;     // CFG unconditional branch
    bool te_encoded = false;               // true => TE returned hidden states
    bool te_stub = false;                  // true => host stub (synthetic zeros)
    // Sampler schedule (CPU, built in Stage A).
    std::vector<float> sigmas_v;
    std::vector<float> sigmas_a;
    int32_t total_steps = 0;
    // Latent geometry derived in Stage A (device buffers stay in the pipeline).
    int32_t latent_t = 0, latent_h = 0, latent_w = 0;
    size_t video_numel = 0;
    size_t audio_numel = 0;
    // Conditioning inputs (segments / cond latents, from items 40/42/44).
    std::vector<int32_t> segments;
    int32_t n_segments = 0;
    // Per-stage requirements computed from the Stage A geometry.
    StageMemoryRequirements mem;
    // Validity flags (fail-closed: a stage refuses to run when false).
    bool have_prompt = false;
    bool have_negative = false;
    bool cfg_active = false;
    bool two_pass = false;
    bool ok = false;
    std::string error;
};

// Device-resource configuration for Stage A (validated before use).
struct DeviceResourceConfig {
    size_t vram_budget_bytes = 32768ull * 1024ull * 1024ull;
    size_t headroom_bytes = 256ull * 1024ull * 1024ull;
    int32_t num_streams = 3;
    bool valid = false;
    std::string error;
};

// Validate a DeviceResourceConfig (budget > 0, headroom < budget, streams >= 1).
bool validate_device_resources(const DeviceResourceConfig& cfg,
                               std::string* err = nullptr);

// Build a StageARequest from a PipelineConfig (no pipeline.hpp include cycle:
// PipelineConfig is forward-declared in module_interfaces.hpp; the definition
// lives in xpu_pipeline.hpp — callers include xpu_pipeline.hpp first).
struct PipelineConfig;
StageARequest stage_a_request_from_config(const PipelineConfig& cfg);

// Human-readable stage name ("stage_a_encode", ...) — additive (phase 47).
const char* stage_name(StageKind k);

// Compute the Stage A latent geometry + per-stage memory requirements from a
// request. Pure arithmetic, no allocation, no device. Fail-closed on invalid
// dimensions (width/height not multiples of 16, length < 5, steps < 1).
bool compute_stage_a_geometry(const StageARequest& req, StageAOutput& out,
                              std::string* err = nullptr);

// ===========================================================================
// 2. Staged memory plan (replaces "sum every module plan into one buffer")
// ===========================================================================
//
// Phase 40 showed: TE plan(256)=24.32 GiB + DiT (~20.9 GB int8) + video VAE
// decode (~15.5 GiB fast / ~9.7 GiB base) + audio VAE (~0.35 GB) cannot be
// resident together inside the B70 32 GiB budget. The pipeline therefore
// stages ONE module (or module group) at a time and releases it at the stage
// boundary; the only allocations that persist across stages are the latent
// buffers (video_x / audio_x / text_embed).
//
// Budget rule (fail-closed):
//   max_stage = max(over stages of: sum(stage.module_bytes) + stage.workspace)
//   persistent = latent_video + latent_audio + text_embed (+ v_pred)
//   required   = max_stage + persistent + headroom
//   required <= budget  ->  OK, else error with the overflowing stage named.
//
// This is strictly smaller than sum(all module plans) because modules that are
// never resident together are never summed together.

// One module's residency requirement inside a stage.
struct ModuleResidency {
    std::string name;        // "te" / "dit" / "video_vae" / "audio_vae" / ...
    size_t plan_bytes = 0;   // module plan_device_bytes() at the stage shapes
    bool persistent = false; // stays resident across stages (e.g. text_embed)
    bool optional = false;   // skipped when not available (fusion/attention)
};

// One pipeline stage: which modules are resident from begin to end.
struct PipelineStage {
    StageKind kind = StageKind::StageA_Encode;
    std::string name;               // human-readable ("stage_a_encode")
    std::vector<ModuleResidency> modules;  // resident module plans
    size_t workspace_bytes = 0;     // stage scratch (activations / v_pred)
    size_t retention_bytes = 0;     // persistent buffers produced by this stage
    // Filled by compute_stage_plan():
    size_t resident_bytes = 0;      // sum(module plan_bytes) + workspace
    size_t peak_bytes = 0;          // resident + union of persistent buffers
    size_t budget_remaining = 0;    // budget - peak (never negative on success)
};

// The full staged plan (computed by compute_stage_plan, pure host math).
struct PipelineStagePlan {
    std::vector<PipelineStage> stages;
    size_t budget_bytes = 0;        // vram_budget_mib
    size_t headroom_bytes = 0;      // safety headroom
    size_t max_stage_bytes = 0;     // max over stages of resident_bytes
    size_t persistent_bytes = 0;    // union of persistent buffers across stages
    size_t peak_bytes = 0;          // max over stages of (resident + persistent)
    size_t required_bytes = 0;      // peak + headroom
    bool fits = false;              // required <= budget
    std::string error;              // first overflow stage / reason
};

// Build the five-stage plan from the Stage A geometry and module plans.
//   module_plans: keyed names "te", "dit", "video_vae", "audio_vae",
//                 "attention", "fusion"; missing/zero => skipped (optional or
//                 reported as an error for mandatory modules).
//   persisted   : persistent buffers (latents + text_embed) are accounted in
//                 persistent_bytes once, not per stage.
// Returns false (fail-closed) with error text on budget overflow.
bool compute_stage_plan(const StageAOutput& out,
                        const std::vector<ModuleResidency>& module_plans,
                        size_t budget_bytes, size_t headroom_bytes,
                        bool two_pass,
                        PipelineStagePlan& plan, std::string* err = nullptr);

// Budget arithmetic helpers (exported for host tests).
struct BudgetVerdict {
    size_t max_stage_bytes = 0;
    size_t persistent_bytes = 0;
    size_t peak_bytes = 0;
    size_t required_bytes = 0;
    size_t budget_bytes = 0;
    size_t remaining_bytes = 0;
    bool fits = false;
    std::string overflow_stage;   // empty when fits
};
BudgetVerdict evaluate_stage_budget(const PipelineStagePlan& plan);

// ===========================================================================
// 3. Stage transition state machine (host-testable, no device)
// ===========================================================================
//
// Models the load / unload / reuse lifecycle so the pipeline (and host tests)
// can verify: a stage's modules are resident only during that stage; the
// persistent buffers survive; a blocked transition (leaving a stage without
// releasing its modules, or entering a stage whose modules are not resident)
// is reported instead of being silently ignored.

enum class StageResidencyState : int32_t {
    Unloaded = 0,     // nothing resident
    Loaded = 1,       // stage modules resident, stage not yet entered
    Running = 2,      // inside the stage
    Done = 3,         // stage finished, modules released, outputs persisted
};

struct StageTransition {
    StageKind kind = StageKind::StageA_Encode;
    StageResidencyState before = StageResidencyState::Unloaded;
    StageResidencyState after = StageResidencyState::Done;
    bool ok = false;
    std::string detail;
};

// One stage's runtime residency record.
struct StageResidency {
    StageKind kind = StageKind::StageA_Encode;
    StageResidencyState state = StageResidencyState::Unloaded;
    std::vector<std::string> resident_modules;
    size_t resident_bytes = 0;
    size_t persistent_bytes = 0;
};

// The transition recorder: an ordered log of transitions (for tests and
// for the pipeline's stage-boundary bookkeeping).
class StageTransitionLog {
public:
    // Enter a stage: modules must be loaded first (load_stage), then enter.
    bool load_stage(const PipelineStage& stage, std::string* err = nullptr);
    bool enter_stage(StageKind kind, std::string* err = nullptr);
    bool finish_stage(StageKind kind, std::string* err = nullptr);
    // Convenience: load -> enter -> finish for one stage (the normal flow).
    bool run_stage(const PipelineStage& stage, std::string* err = nullptr);

    const std::vector<StageTransition>& transitions() const noexcept {
        return transitions_;
    }
    const std::vector<StageResidency>& residency() const noexcept {
        return residency_;
    }
    StageResidencyState state_of(StageKind kind) const noexcept;
    size_t peak_resident_bytes() const noexcept { return peak_resident_; }
    size_t persistent_bytes() const noexcept { return persistent_; }
    void reset() noexcept;

private:
    StageResidency* find(StageKind kind) noexcept;
    const StageResidency* find(StageKind kind) const noexcept;

    std::vector<StageResidency> residency_;
    std::vector<StageTransition> transitions_;
    size_t peak_resident_ = 0;
    size_t persistent_ = 0;
};

// ===========================================================================
// 4. Stage A execution against the abstract module interfaces (host-only)
// ===========================================================================

// Fill StageAOutput::token_ids / neg_token_ids / mrope_pos using the
// tokenizer (ITokenizer) — the caller's tokenizer. If the tokenizer is null
// or fails, falls back to a per-byte id sequence (existing behavior) and
// returns false with err (callers may continue with the fallback).
bool stage_a_tokenize(const StageARequest& req, ITokenizer* tok,
                      StageAOutput& out, std::string* err = nullptr);

// Build the synthetic mrope position ids [3, S] (row-major, 3 rows of S).
// Phase 49 (item 141): owner gold convention for text-only input is three
// identical rows 0..S-1 (ComfyUI text-only position_ids broadcast to all
// three mrope axes).  (The phase-42 version left rows 1/2 zero -> TE hidden
// differed from owner gold relL2 3.5e-3; fixed.)
void stage_a_make_mrope(int32_t S, std::vector<int64_t>& pos);

// Run the TE encode call for Stage A (ITextEncoder::encode). The TE must be
// staged (is_staged()). out_hidden is [S, hidden] f32 host-visible: the
// adapter contract is that out_hidden_device is the caller's device buffer;
// on the host-stub path it is host-accessible. Returns false on TE failure
// (err set) — the caller decides whether to fail or continue with zeros.
bool stage_a_encode(const StageARequest& req, const StageAOutput& in,
                    ITextEncoder* te, float* out_hidden_device,
                    int32_t& out_hidden_size, std::string* err = nullptr);

// Build the CFG inputs: when cfg != 1.0 and a negative prompt exists, the
// negative branch is tokenized and encoded into out.neg_token_ids /
// out.neg_text_embed (empty when cfg == 1.0 => identity, no extra pass).
// Returns true when CFG is inactive (cfg == 1.0) or both branches built.
bool stage_a_build_cfg(const StageARequest& req, ITokenizer* tok,
                       ITextEncoder* te, StageAOutput& out,
                       std::string* err = nullptr);

}  // namespace xpu_pipeline
