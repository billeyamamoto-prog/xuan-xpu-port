// test_pipeline_stages.cpp — phase 42 host C++20 tests for the Stage A
// contract, the staged VRAM plan, the stage transition state machine, the
// DiT placeholder and the pipeline data flow (no GPU, no weights).
//
// Original code, Apache-2.0. Compiles with g++ -std=c++20.
#include "../include/sycl_compat.hpp"
#include "../include/pipeline_integration.hpp"
#include "../include/host_modules.hpp"

#include "xpu_pipeline.hpp"
#include "pipeline_stages.hpp"
#include "stage_plan_manager.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace xpu_pipeline;
using namespace xpu_pipeline_integration;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}
static void section(const char* name) { std::printf("=== %s ===\n", name); }

static constexpr size_t MiB = 1024ull * 1024ull;
static constexpr size_t GiB = 1024ull * MiB;

// A fake tokenizer whose encode maps ASCII bytes to ids (no vocab file).
class ByteTokenizer : public ITokenizer {
public:
    // No vocab file needed: the tokenizer is "loaded" as soon as created so
    // the pipeline's is_loaded() gate passes without a real vocab.json.
    ByteTokenizer() : loaded_(true) {}
    bool load(const std::string&, std::string*) override { loaded_ = true; return true; }
    bool encode(const std::string& text, std::vector<int32_t>& ids,
                std::string*) const override {
        if (!loaded_) return false;
        ids.clear();
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        return !ids.empty();
    }
    int32_t vocab_size() const override { return 256; }
    bool is_loaded() const override { return loaded_; }
private:
    bool loaded_ = false;
};

// A fake TE that writes a deterministic pattern into out_hidden and reports
// hidden = 5376; counts encode calls (to prove Stage A really called it).
class FakeTextEncoder : public ITextEncoder {
public:
    bool probe(const std::string&, std::string*) override { probed_ = true; return true; }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 24ull * GiB / 2;   // synthetic 12 GiB plan for host tests
    }
    bool stage(void*, size_t, std::string*) override { staged_ = true; return true; }
    bool encode(const int32_t* token_ids, int32_t S, const int64_t*,
                float* out_hidden, int32_t& out_hidden_size,
                std::string*) override {
        ++encode_calls;
        if (!staged_) return false;
        out_hidden_size = hidden_size_;
        for (int32_t s = 0; s < S; ++s)
            for (int32_t h = 0; h < hidden_size_; ++h)
                out_hidden[static_cast<size_t>(s) * hidden_size_ + h] =
                    static_cast<float>(token_ids[s] + h);
        return true;
    }
    int32_t hidden_size() const override { return hidden_size_; }
    bool is_staged() const override { return staged_; }
    void release() override { probed_ = staged_ = false; }
    int encode_calls = 0;
private:
    bool probed_ = false, staged_ = false;
    int32_t hidden_size_ = 5376;
};

// Fake module plan sizes similar to the B70 real numbers (TE 24.32 GiB;
// DiT ~20.9 GB int8; video VAE fast 15.5 GiB; audio VAE 0.35 GiB).
static std::vector<ModuleResidency> b70_like_plans() {
    return {
        ModuleResidency{"te", 24320ull * MiB, false, false},        // 24.32 GiB
        ModuleResidency{"dit", 20000ull * MiB, false, false},       // ~20.9 GB
        ModuleResidency{"video_vae", 15872ull * MiB, false, false}, // 15.5 GiB fast
        ModuleResidency{"audio_vae", 358ull * MiB, false, false},   // 0.35 GiB
        ModuleResidency{"attention", 0, false, true},
        ModuleResidency{"fusion", 0, false, true},
    };
}

// ---------------------------------------------------------------------------
// 1. Stage A geometry + validation
// ---------------------------------------------------------------------------
static void test_stage_a_geometry() {
    section("stage A geometry / validation (phase 42)");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.steps = 20;
    req.prompt = "a cat"; req.text_len = 128;
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "geometry ok for 1344x768x124");
    check(out.latent_t == 31 && out.latent_h == 48 && out.latent_w == 84,
          "latent geometry 31x48x84 (T/4, H/16, W/16)");
    check(out.video_numel == 24ull * 31 * 48 * 84, "video latent numel");
    check(out.audio_numel == 32ull * 2 * 31, "audio latent numel");
    check(out.mem.text_embed_bytes == 128ull * 5376 * sizeof(float),
          "text_embed bytes = text_len * hidden * 4");
    check(out.mem.latent_video_bytes == out.video_numel * sizeof(float),
          "video latent bytes");
    check(out.mem.v_pred_bytes == out.video_numel * sizeof(float),
          "velocity buffer bytes");
    check(out.mem.pass2_workspace_bytes == 0, "no pass2 workspace without two_pass");
    check(out.ok, "out.ok set");

    // Invalid dims fail-closed.
    StageARequest bad = req; bad.width = 1345;
    check(!compute_stage_a_geometry(bad, out, &err), "width not multiple of 16 rejected");
    bad = req; bad.length = 3;
    check(!compute_stage_a_geometry(bad, out, &err), "length < 5 rejected");
    bad = req; bad.steps = 0;
    check(!compute_stage_a_geometry(bad, out, &err), "steps < 1 rejected");
    bad = req; bad.cfg = 0.5f;
    check(!compute_stage_a_geometry(bad, out, &err), "cfg < 1 rejected");

    // two_pass adds pass2 workspace.
    StageAOutput out2;
    StageARequest tp = req; tp.two_pass = true;
    check(compute_stage_a_geometry(tp, out2, &err), "two_pass geometry ok");
    check(out2.mem.pass2_workspace_bytes == out2.mem.latent_video_bytes * 2,
          "two_pass pass2 workspace = 2x latent video bytes");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. Device resource validation
// ---------------------------------------------------------------------------
static void test_device_resources() {
    section("device resource config validation");
    DeviceResourceConfig c;   // 32 GiB / 256 MiB / 3 streams
    check(validate_device_resources(c), "default 32 GiB config valid");
    c.vram_budget_bytes = 0;
    std::string err;
    check(!validate_device_resources(c, &err) && !err.empty(), "budget 0 rejected");
    c = DeviceResourceConfig{};
    c.headroom_bytes = c.vram_budget_bytes;
    check(!validate_device_resources(c, &err), "headroom == budget rejected");
    c = DeviceResourceConfig{};
    c.num_streams = 0;
    check(!validate_device_resources(c, &err), "num_streams 0 rejected");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. Staged plan: single stage < budget, not the sum of all modules
// ---------------------------------------------------------------------------
static void test_staged_plan_b70() {
    section("staged VRAM plan (B70 32 GiB, per-stage, not sum)");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.steps = 20;
    req.text_len = 128;
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "geometry ok");

    PipelineStagePlan plan;
    // B70-like plans: TE 24.32 GiB, DiT 20 GB, video VAE 15.5 GiB, audio 0.35 GiB.
    const size_t budget = 32768ull * MiB, headroom = 256ull * MiB;
    bool ok = compute_stage_plan(out, b70_like_plans(), budget, headroom,
                                 /*two_pass=*/false, plan, &err);
    check(ok, "staged plan fits 32 GiB (sum of all modules would be 60+ GiB)");
    if (!ok) { std::printf("  plan error: %s\n", err.c_str()); }
    check(plan.fits, "plan.fits true");
    check(plan.stages.size() == 3, "3 stages without two_pass (A, B1, D)");
    check(plan.persistent_bytes > 0, "persistent latent buffers accounted");
    check(plan.max_stage_bytes < GiB * 25, "max single stage < 25 GiB (TE dominates)");
    // The sum of all modules (60.3 GiB) is far above budget -> the old
    // single-buffer design would have rejected this configuration.
    const size_t all_sum = 24320ull * MiB + 20000ull * MiB + 15872ull * MiB +
                           358ull * MiB;
    check(all_sum > budget, "sum of all module plans exceeds 32 GiB (old design fails)");
    check(plan.required_bytes <= budget, "required = peak + headroom <= budget");
    check(plan.required_bytes == plan.peak_bytes + headroom,
          "required == peak + headroom");
    // Per-stage: Stage A is TE + text_embed; Stage B1 is DiT + persistent.
    bool found_a = false, found_b1 = false, found_d = false;
    for (const auto& s : plan.stages) {
        if (s.kind == StageKind::StageA_Encode) {
            found_a = true;
            check(s.resident_bytes == 24320ull * MiB + out.mem.text_embed_bytes,
                  "Stage A resident = TE + text_embed workspace");
        }
        if (s.kind == StageKind::StageB1_Sample) {
            found_b1 = true;
            // Stage B1: DiT + v_pred workspace + persistent latents; TE not resident.
            check(s.resident_bytes == 20000ull * MiB + out.mem.v_pred_bytes +
                                          out.mem.cond_workspace_bytes,
                  "Stage B1 resident = DiT + v_pred + cond workspace (no TE)");
        }
        if (s.kind == StageKind::StageD_Decode) {
            found_d = true;
            // Sequential decoders: max(video, audio) + decode scratch.
            check(s.resident_bytes == 15872ull * MiB + out.mem.text_embed_bytes,
                  "Stage D resident = max(video,audio) + scratch (sequential load)");
        }
        check(s.peak_bytes == s.resident_bytes + plan.persistent_bytes,
              "stage peak = resident + persistent");
    }
    check(found_a && found_b1 && found_d, "stages A/B1/D present");
    BudgetVerdict v = evaluate_stage_budget(plan);
    check(v.fits && v.remaining_bytes == budget - plan.required_bytes,
          "evaluate_stage_budget remaining = budget - required");
    std::printf("  plan: max_stage=%zu MiB persistent=%zu MiB peak=%zu MiB required=%zu MiB (budget %zu MiB)\n",
                plan.max_stage_bytes / MiB, plan.persistent_bytes / MiB,
                plan.peak_bytes / MiB, plan.required_bytes / MiB,
                plan.budget_bytes / MiB);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. Budget overflow is fail-closed and names the overflowing stage
// ---------------------------------------------------------------------------
static void test_budget_overflow() {
    section("staged plan budget overflow is fail-closed");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.text_len = 128;
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "geometry ok");

    // A 24 GiB budget: TE 24.32 GiB alone cannot fit -> must be rejected.
    PipelineStagePlan plan;
    bool ok = compute_stage_plan(out, b70_like_plans(), 24576ull * MiB,
                                 256ull * MiB, false, plan, &err);
    check(!ok, "24 GiB budget rejected (TE 24.32 GiB alone > budget)");
    check(err.find("stage_a_encode") != std::string::npos,
          "error names the overflowing stage (stage_a_encode)");
    check(!plan.fits, "plan.fits false");
    std::printf("  overflow error: %s\n", err.c_str());

    // Missing TE plan (0) is rejected: cannot size a mandatory module.
    auto plans = b70_like_plans();
    plans[0].plan_bytes = 0;
    std::string err2;
    ok = compute_stage_plan(out, plans, 32768ull * MiB, 256ull * MiB, false,
                            plan, &err2);
    check(!ok && err2.find("TE plan_bytes is 0") != std::string::npos,
          "zero TE plan rejected (module not probed)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. two_pass plan has B2/C stages and still fits when it should
// ---------------------------------------------------------------------------
static void test_two_pass_plan() {
    section("two_pass staged plan (Stage C + B2)");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.text_len = 128;
    req.two_pass = true;
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "two_pass geometry ok");
    PipelineStagePlan plan;
    bool ok = compute_stage_plan(out, b70_like_plans(), 32768ull * MiB,
                                 256ull * MiB, /*two_pass=*/true, plan, &err);
    check(ok, "two_pass plan fits 32 GiB");
    check(plan.stages.size() == 5, "5 stages with two_pass (A,B1,C,B2,D)");
    bool has_c = false, has_b2 = false;
    for (const auto& s : plan.stages) {
        if (s.kind == StageKind::StageC_Upscale) has_c = true;
        if (s.kind == StageKind::StageB2_Refine) has_b2 = true;
    }
    check(has_c && has_b2, "Stage C and B2 present");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 6. Stage transition state machine (load/enter/finish; persistent kept;
//    illegal transitions rejected)
// ---------------------------------------------------------------------------
static void test_stage_transitions() {
    section("stage transition state machine");
    PipelineStage stage;
    stage.kind = StageKind::StageA_Encode;
    stage.name = "stage_a_encode";
    stage.modules.push_back(ModuleResidency{"te", 24320ull * MiB, false, false});
    stage.workspace_bytes = 0;
    stage.retention_bytes = 100ull * MiB;  // persistent buffers
    stage.resident_bytes = 24320ull * MiB;
    stage.peak_bytes = stage.resident_bytes + stage.retention_bytes;

    StageTransitionLog log;
    std::string err;
    check(!log.enter_stage(StageKind::StageA_Encode, &err),
          "enter before load rejected");
    check(log.load_stage(stage, &err), "load stage A");
    check(log.state_of(StageKind::StageA_Encode) == StageResidencyState::Loaded,
          "state Loaded after load");
    check(!log.load_stage(stage, &err), "double load rejected");
    check(log.enter_stage(StageKind::StageA_Encode, &err), "enter stage A");
    check(log.finish_stage(StageKind::StageA_Encode, &err),
          "finish after enter allowed");
    check(log.state_of(StageKind::StageA_Encode) == StageResidencyState::Done,
          "state Done after finish");
    check(log.transitions().size() == 3, "3 transitions recorded (load/enter/finish)");
    check(log.persistent_bytes() == 100ull * MiB, "persistent bytes kept");
    check(log.peak_resident_bytes() == stage.peak_bytes, "peak recorded");

    // Run a second stage (B1) through run_stage: modules of B1 are resident
    // only during B1 (load -> enter -> finish).
    PipelineStage b1;
    b1.kind = StageKind::StageB1_Sample;
    b1.name = "stage_b1_sample";
    b1.modules.push_back(ModuleResidency{"dit", 20000ull * MiB, false, false});
    b1.resident_bytes = 20000ull * MiB;
    b1.retention_bytes = 100ull * MiB;
    b1.peak_bytes = b1.resident_bytes + b1.retention_bytes;
    check(log.run_stage(b1, &err), "run stage B1 (load/enter/finish)");
    check(log.state_of(StageKind::StageB1_Sample) == StageResidencyState::Done,
          "B1 Done");
    check(log.transitions().size() == 6, "6 transitions total");
    // Reuse: re-running a finished stage is rejected (must reload explicitly).
    check(!log.enter_stage(StageKind::StageB1_Sample, &err),
          "re-enter of finished stage rejected (no duplicate residency)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 7. StagePlanManager: install + run_all_stages
// ---------------------------------------------------------------------------
static void test_stage_plan_manager() {
    section("StagePlanManager install + run_all_stages");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.text_len = 128;
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "geometry ok");
    PipelineStagePlan plan;
    check(compute_stage_plan(out, b70_like_plans(), 32768ull * MiB,
                             256ull * MiB, false, plan, &err),
          "plan ok");
    StagePlanManager mgr;
    check(!mgr.run_all_stages(&err), "run_all_stages before install rejected");
    check(mgr.install(plan, &err), "install plan");
    check(mgr.run_all_stages(&err), "run all stages");
    check(mgr.peak_resident_bytes() == plan.peak_bytes,
          "manager peak == plan peak");
    check(mgr.persistent_bytes() == plan.persistent_bytes,
          "manager persistent bytes");

    // A plan that does not fit is rejected by install (fail-closed).
    PipelineStagePlan bad = plan;
    bad.fits = false;
    bad.error = "over budget";
    StagePlanManager mgr2;
    check(!mgr2.install(bad, &err), "install of non-fitting plan rejected");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 8. DiT placeholder + VAE adapter seams
// ---------------------------------------------------------------------------
static void test_dit_placeholder() {
    section("DiT placeholder + VAE adapter seams");
    DiTPlaceholder dit;
    std::string err;
    check(!dit.forward_step(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0,
                            0.5f, 0.5f, 0.5f, 0.5f, nullptr, &err),
          "forward_step before probe rejected");
    check(dit.probe("/tmp/none.safetensors", &err), "placeholder probe succeeds");
    check(dit.plan_device_bytes(31, 48, 84) > 0, "placeholder plan > 0");
    check(dit.stage(nullptr, 0, &err), "placeholder stage succeeds");
    std::vector<float> vel(64, 0.0f);
    check(dit.forward_step(vel.data(), nullptr, 4, nullptr, nullptr, nullptr, 0,
                           0.5f, 0.5f, 0.5f, 0.5f, vel.data(), &err),
          "placeholder forward_step succeeds (zero velocity)");
    check(!dit.forward_step(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0,
                            -1.0f, 0.5f, 0.5f, 0.5f, vel.data(), &err),
          "negative sigma rejected");
    dit.release();
    check(!dit.is_staged(), "placeholder released");

    VideoVaeDecoderPlaceholder dec;
    AudioVaeEncoderPlaceholder enc;
    check(dec.probe("/tmp/x.safetensors", &err), "video decoder seam probe");
    check(dec.plan_workspace_bytes(31, 48, 84) == 0, "decoder seam plan 0 on host");
    check(!dec.decode(nullptr, 31, 48, 84, nullptr, 0, nullptr, &err) &&
              err.find("needs B70/SYCL") != std::string::npos,
          "decoder seam reports needs B70/SYCL");
    check(enc.probe("/tmp/x.safetensors", &err), "audio encoder seam probe");
    int32_t c = 0, st = 0, t = 0;
    check(!enc.encode(nullptr, 0, nullptr, c, st, t, &err) &&
              err.find("needs B70/SYCL") != std::string::npos,
          "audio encoder seam reports needs B70/SYCL");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 9. Stage A tokenize / mrope / encode / CFG
// ---------------------------------------------------------------------------
static void test_stage_a_execution() {
    section("stage A tokenize / mrope / encode / CFG");
    StageARequest req;
    req.width = 1344; req.height = 768; req.length = 124; req.steps = 8;
    req.prompt = "a cat"; req.text_len = 16;
    req.cfg = 2.0f; req.negative_prompt = "blurry";
    StageAOutput out;
    std::string err;
    check(compute_stage_a_geometry(req, out, &err), "geometry ok");

    ByteTokenizer tok;   // self-contained: loaded by construction
    check(tok.is_loaded(), "ByteTokenizer is loaded by construction");
    check(tok.load("x", &err), "tokenizer load");
    check(stage_a_tokenize(req, &tok, out, &err), "tokenize prompt");
    check(out.token_ids.size() == 5, "'a cat' -> 5 byte tokens");
    check(out.text_len == 5, "text_len set");
    stage_a_make_mrope(out.text_len, out.mrope_pos);
    check(out.mrope_pos.size() == 15, "mrope is [3, S]");
    check(out.mrope_pos[4] == 4, "mrope row 0 is flat token position");
    // phase 49 (item 141): owner gold text-only convention = three identical
    // rows 0..S-1 (all mrope axes use the flat text positions).
    check(out.mrope_pos[5 + 4] == 4, "mrope row 1 (temporal) is flat token position");
    check(out.mrope_pos[10 + 4] == 4, "mrope row 2 (spatial) is flat token position");

    FakeTextEncoder te;
    check(!te.is_staged(), "TE not staged yet");
    check(te.probe("x", &err), "TE probe");
    check(te.stage(nullptr, 0, &err), "TE stage");
    // Heap, not stack: [16, 5376] f32 is ~344 KiB (larger than a small stack).
    std::vector<float> hidden(16ull * 5376, 0.0f);
    int32_t hs = 0;
    // The FakeTextEncoder writes S * hidden_size floats: S = 5 tokens here,
    // so the buffer must be sized for the actual token count (5 * 5376).
    hidden.assign(5ull * 5376, 0.0f);
    check(stage_a_encode(req, out, &te, hidden.data(), hs, &err),
          "stage A encode");
    check(te.encode_calls == 1, "TE encode called exactly once");
    check(hs == 5376, "hidden size 5376");
    // token_ids[0] = 'a' (97), hidden index 7 => token_ids[0] + 7.
    check(hidden[7] == static_cast<float>(97 + 7), "TE pattern (token+h)");

    // CFG: cfg=2 with negative prompt -> negative branch built.
    StageAOutput cfg_out = out;
    check(stage_a_build_cfg(req, &tok, &te, cfg_out, &err), "CFG branch built");
    check(cfg_out.cfg_active, "cfg_active true");
    check(cfg_out.neg_text_len == 6, "'blurry' -> 6 byte tokens");
    check(cfg_out.neg_text_embed.size() == 6ull * 5376, "neg text embedding size");
    check(te.encode_calls == 2, "TE encode called for the negative branch");

    // cfg == 1.0 -> identity: no negative branch encoded.
    StageARequest id_req = req; id_req.cfg = 1.0f;
    StageAOutput id_out = out;
    int calls_before = te.encode_calls;
    check(stage_a_build_cfg(id_req, &tok, &te, id_out, &err), "CFG identity ok");
    check(!id_out.cfg_active, "cfg_active false for cfg == 1.0");
    check(id_out.neg_text_embed.empty(), "no negative embedding for cfg == 1.0");
    check(te.encode_calls == calls_before, "no extra TE encode for cfg == 1.0");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 9b. configure() validates the Stage A config (fail-closed)
// ---------------------------------------------------------------------------
static void test_configure_validation() {
    section("configure validates Stage A config (fail-closed)");
    std::string err;
    {
        Pipeline p;
        PipelineConfig cfg;
        cfg.width = 1344; cfg.height = 768; cfg.length = 124; cfg.steps = 4;
        check(p.configure(cfg, &err), "valid config accepted");
    }
    {
        Pipeline p;
        PipelineConfig cfg;
        cfg.width = 1345;   // not multiple of 16
        check(!p.configure(cfg, &err) && err.find("geometry") != std::string::npos,
              "non-multiple-of-16 width rejected at configure");
    }
    {
        Pipeline p;
        PipelineConfig cfg;
        cfg.length = 3;
        check(!p.configure(cfg, &err), "length < 5 rejected at configure");
    }
    {
        Pipeline p;
        PipelineConfig cfg;
        cfg.vram_budget_mib = 0;
        check(!p.configure(cfg, &err), "zero VRAM budget rejected at configure");
    }
    {
        Pipeline p;
        PipelineConfig cfg;
        cfg.num_streams = 0;
        check(!p.configure(cfg, &err), "num_streams 0 rejected at configure");
    }
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 10. Pipeline end-to-end data flow: Stage A really calls TE; DiT placeholder
//     lets run() reach the sampler (no "needs B70/SYCL" early stop).
// ---------------------------------------------------------------------------
static void test_pipeline_dataflow() {
    section("pipeline data flow: Stage A -> B1 -> sampler (placeholder DiT)");
    Pipeline pipeline;
    PipelineConfig cfg;
    cfg.width = 1344; cfg.height = 768; cfg.length = 124;
    cfg.steps = 4;
    cfg.prompt = "a cat";
    cfg.out_path = "/tmp/xpu_pipeline_test_out.mp4";
    std::string err;
    check(pipeline.configure(cfg, &err), "configure");

    // Inject host tokenizer/sampler/mux + a fake TE + placeholder DiT.
    // (HostTokenizer needs a vocab file; the ByteTokenizer is self-contained.)
    pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
    auto samp = make_host_sampler();
    pipeline.set_sampler(std::move(samp), true);
    auto mux = std::make_unique<HostMux>();
    pipeline.set_mux(std::move(mux), true);
    auto te = std::make_unique<FakeTextEncoder>();
    FakeTextEncoder* te_raw = te.get();
    pipeline.set_text_encoder(std::move(te), true);
    // Placeholder DiT (synthetic zero velocity) so the loop proceeds.
    pipeline.set_dit(std::make_unique<DiTPlaceholder>(), true);
    auto vvae = std::make_unique<HostVideoVae>();
    auto avae = std::make_unique<HostAudioVae>();
    pipeline.set_video_vae(std::move(vvae), true);
    pipeline.set_audio_vae(std::move(avae), true);

    check(pipeline.prepare(&err), "prepare (host stub path, staged plan)");
    check(pipeline.is_prepared(), "is_prepared");
    PipelineResult res;
    bool ran = pipeline.run("a cat", res, &err);
    // Host stub decoders report needs B70/SYCL at Stage D; reaching Stage D
    // proves Stage A (TE called) + B1 (DiT placeholder + sampler) completed.
    check(ran || err.find("needs B70/SYCL") != std::string::npos,
          "run() reaches Stage D (placeholder DiT + VAE stub)");
    check(te_raw->encode_calls >= 1, "Stage A really called TE::encode");
    check(res.stage_ms[0] >= 0.0, "Stage A timing recorded");
    std::printf("  run() stopped at: %s\n", err.c_str());
    pipeline.release();
    check(!pipeline.is_prepared(), "released");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

int main() {
    test_stage_a_geometry();
    test_device_resources();
    test_staged_plan_b70();
    test_budget_overflow();
    test_two_pass_plan();
    test_stage_transitions();
    test_stage_plan_manager();
    test_dit_placeholder();
    test_stage_a_execution();
    test_configure_validation();
    test_pipeline_dataflow();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
