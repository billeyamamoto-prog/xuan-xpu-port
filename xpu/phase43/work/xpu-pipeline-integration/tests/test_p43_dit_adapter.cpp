// test_p43_dit_adapter.cpp — phase 43 host C++20 tests for the real IDiT
// adapter (backend seam), CFG wiring, stage boundary buffer allocator, and
// the additive IDiT hooks (no GPU, no weights, CPU only).
//
// Original code, Apache-2.0. Compiles with g++ -std=c++20.
#include "../include/sycl_compat.hpp"
#include "../include/pipeline_integration.hpp"
#include "../include/host_modules.hpp"

#include "xpu_pipeline.hpp"
#include "pipeline_stages.hpp"
#include "stage_plan_manager.hpp"
#include "dit_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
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

// ---------------------------------------------------------------------------
// Test doubles
// ---------------------------------------------------------------------------

// A backend that fails probe (simulates "no real device backend on host").
class FailingBackend : public IDiTBackend {
public:
    bool probe(const std::string&, std::string* err) override {
        if (err) *err = "FailingBackend: probe always fails";
        return false;
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 0; }
    bool stage(void*, size_t, std::string* err) override {
        if (err) *err = "FailingBackend: not probed";
        return false;
    }
    bool forward(const DiTForwardArgs&, std::string* err) override {
        if (err) *err = "FailingBackend: forward always fails";
        return false;
    }
    int32_t hidden_size() const override { return 0; }
    bool is_staged() const override { return false; }
    void release() override {}
};

// A backend that records the forwarded args and fills a constant velocity.
class RecordingBackend : public IDiTBackend {
public:
    RecordingBackend(float fill, bool fail_forward = false)
        : fill_(fill), fail_forward_(fail_forward) {}
    bool probe(const std::string&, std::string* err) override {
        probed_ = true;
        if (err) err->clear();
        return true;
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 8 * MiB;
    }
    bool stage(void*, size_t, std::string* err) override {
        staged_ = true;
        if (err) err->clear();
        return true;
    }
    bool forward(const DiTForwardArgs& args, std::string* err) override {
        if (fail_forward_) {
            if (err) *err = "RecordingBackend: forward failure";
            return false;
        }
        calls_.push_back(args);
        ++n_calls_;
        if (args.out_velocity) {
            for (size_t i = 0; i < args.hidden_numel; ++i)
                args.out_velocity[i] = fill_;
        }
        if (err) err->clear();
        return true;
    }
    int32_t hidden_size() const override { return hidden_; }
    bool is_staged() const override { return staged_; }
    void release() override { probed_ = staged_ = false; }

    int n_calls() const { return n_calls_; }
    const DiTForwardArgs& last() const { return calls_.back(); }
    int32_t hidden_ = 5376;
private:
    float fill_ = 0.0f;
    bool fail_forward_ = false;
    bool probed_ = false, staged_ = false;
    int n_calls_ = 0;
    std::vector<DiTForwardArgs> calls_;
};

// ---------------------------------------------------------------------------
// Tests: RealDiTAdapter interface / lifecycle / fallback
// ---------------------------------------------------------------------------
static void test_real_dit_adapter_lifecycle() {
    section("RealDiTAdapter: interface / lifecycle / fallback");
    // 1) No backend => fail-closed (host build without a device backend).
    {
        RealDiTAdapter a;
        std::string err;
        check(!a.probe("x.safetensors", &err), "no backend: probe fails");
        check(err.find("no backend") != std::string::npos,
              "no backend: error says no backend");
        check(!a.stage(nullptr, 0, &err), "no backend: stage fails");
        check(a.plan_device_bytes(1, 1, 1) == 0, "no backend: plan is 0");
        check(a.hidden_size() == 5376, "hidden_size default 5376");
        check(!a.is_staged(), "not staged by default");
        float h[4] = {1, 2, 3, 4}, v[4] = {0, 0, 0, 0};
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.2f, 0.9f, 0.8f, v, &err),
              "no backend: forward_step fails");
        a.release();
    }
    // 2) Lifecycle: probe -> stage -> forward -> release with CPU backend.
    {
        CpuReferenceDiTBackend backend;
        RealDiTAdapter a(&backend);
        std::string err;
        check(!a.stage(nullptr, 0, &err), "stage before probe fails");
        check(a.probe("cpu.safetensors", &err), "probe with CPU backend");
        check(a.is_staged() == false, "not staged until stage()");
        check(a.stage(nullptr, 0, &err), "stage with CPU backend");
        check(a.is_staged(), "is_staged true after stage()");
        check(a.plan_device_bytes(1, 1, 1) == 64ull * MiB,
              "plan forwarded (64 MiB synthetic)");
        const size_t n = 8;
        float h[n] = {0.5f, -0.5f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
        float v[n] = {0};
        a.configure_latent_geometry(2, 2, 2, n);
        check(a.hidden_numel() == n, "configure_latent_geometry sets numel");
        check(a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                             0.1f, 0.2f, 0.9f, 0.8f, v, &err),
              "forward_step with CPU backend");
        bool finite = true;
        for (float x : v) if (!std::isfinite(x)) finite = false;
        check(finite, "CPU backend velocity finite");
        check(v[0] != 0.0f, "CPU backend wrote velocity");
        a.release();
        check(!a.is_staged(), "release resets staged");
    }
    // 3) Fallback: backend probe failing => adapter probe fails (no silent
    //    fallback), forward_step fails with the backend error.
    {
        FailingBackend fb;
        RealDiTAdapter a(&fb);
        std::string err;
        check(!a.probe("x.safetensors", &err), "failing backend: probe fails");
        check(err.find("FailingBackend") != std::string::npos,
              "failing backend: error propagated");
        float h[2] = {1, 1}, v[2] = {0};
        a.configure_latent_geometry(1, 1, 1, 2);
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.1f, 0.9f, 0.9f, v, &err),
              "failing backend: forward_step fails");
    }
    // 4) Stage before probe (with a backend that has not been probed) fails.
    {
        RecordingBackend rb(1.0f);
        RealDiTAdapter a(&rb);
        std::string err;
        float h[2] = {1, 2}, v[2] = {0};
        a.configure_latent_geometry(1, 1, 1, 2);
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.1f, 0.9f, 0.9f, v, &err),
              "forward_step before probe fails");
        check(a.probe("p.safetensors", &err), "probe ok");
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.1f, 0.9f, 0.9f, v, &err),
              "forward_step before stage fails");
    }
    // 5) Timestep validation (non-finite / negative => fail-closed).
    {
        RecordingBackend rb(1.0f);
        RealDiTAdapter a(&rb);
        std::string err;
        check(a.probe("p.safetensors", &err), "probe");
        check(a.stage(nullptr, 0, &err), "stage");
        const size_t n = 4;
        float h[n] = {1, 2, 3, 4}, v[n] = {0};
        a.configure_latent_geometry(1, 1, 1, n);
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              -0.1f, 0.1f, 0.9f, 0.9f, v, &err),
              "negative sigma_v rejected");
        check(!a.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.1f, 0.9f, 0.9f, nullptr, &err),
              "null out_velocity rejected");
        check(!a.forward_step(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0,
                              0.1f, 0.1f, 0.9f, 0.9f, v, &err),
              "null hidden rejected");
    }
}

// ---------------------------------------------------------------------------
// Tests: CFG wiring (forward_step_cfg)
// ---------------------------------------------------------------------------
static void test_cfg_wiring() {
    section("CFG wiring: forward_step_cfg");
    const size_t n = 6;
    std::vector<float> hidden(n);
    for (size_t i = 0; i < n; ++i) hidden[i] = 0.25f * static_cast<float>(i);
    const int32_t hs = 3;
    std::vector<float> text(static_cast<size_t>(hs) * 2, 1.0f);
    std::vector<float> neg(static_cast<size_t>(hs) * 2, -1.0f);

    // 1) cfg_scale == 1.0 => identity: single forward call, same result as
    //    forward_step (positive branch only; no negative pass).
    {
        RecordingBackend rb(2.0f);
        RealDiTAdapter a(&rb);
        std::string err;
        a.probe("p", &err); a.stage(nullptr, 0, &err);
        a.configure_latent_geometry(1, 1, 1, n);
        std::vector<float> v_cfg(n, 0.0f), v_pos(n, 0.0f);
        check(a.forward_step_cfg(hidden.data(), text.data(), 2,
                                 neg.data(), 2, /*cfg_scale=*/1.0f,
                                 /*lock_audio=*/false,
                                 nullptr, nullptr, nullptr, 0,
                                 0.1f, 0.2f, 0.9f, 0.8f, v_cfg.data(), &err),
              "cfg=1 forward_step_cfg succeeds");
        check(rb.n_calls() == 1, "cfg=1 => single (positive) branch call");
        check(a.neg_calls() == 0, "cfg=1 => no negative branch");
        check(v_cfg == std::vector<float>(n, 2.0f), "cfg=1 => velocity = positive");

        check(a.forward_step(hidden.data(), text.data(), 2, nullptr, nullptr,
                             nullptr, 0, 0.1f, 0.2f, 0.9f, 0.8f,
                             v_pos.data(), &err),
              "forward_step positive");
        check(v_cfg == v_pos, "cfg=1 identical to forward_step");
    }
    // 2) cfg_scale > 1.0 with negative embed => two calls (pos + neg) and
    //    v = v_pos + cfg * (v_pos - v_neg).  The recorder returns fill 2.0
    //    for positive and the same fill (2.0) for negative => v_cfg = 2.0.
    //    Use a backend with DIFFERENT fills per call to assert the blend math.
    {
        class BlendBackend : public IDiTBackend {
        public:
            bool probe(const std::string&, std::string*) override { p_ = true; return true; }
            size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 0; }
            bool stage(void*, size_t, std::string*) override { s_ = true; return true; }
            bool forward(const DiTForwardArgs& args, std::string*) override {
                ++calls_;
                // positive branch: text_embed != nullptr and cfg_scale == 1.0
                // negative branch: cfg_scale > 1.0
                const float fill = (args.cfg_scale > 1.0f) ? neg_fill_ : pos_fill_;
                for (size_t i = 0; i < args.hidden_numel; ++i)
                    args.out_velocity[i] = fill;
                return true;
            }
            int32_t hidden_size() const override { return 3; }
            bool is_staged() const override { return s_; }
            void release() override {}
            float pos_fill_ = 1.0f, neg_fill_ = 0.0f;
            int calls_ = 0;
        private:
            bool p_ = false, s_ = false;
        };
        BlendBackend bb;
        bb.pos_fill_ = 3.0f;
        bb.neg_fill_ = 1.0f;
        RealDiTAdapter a(&bb);
        std::string err;
        a.probe("p", &err); a.stage(nullptr, 0, &err);
        a.configure_latent_geometry(1, 1, 1, n);
        std::vector<float> v(n, 0.0f);
        const float cfg = 2.5f;
        check(a.forward_step_cfg(hidden.data(), text.data(), 2, neg.data(), 2,
                                 cfg, /*lock_audio=*/false,
                                 nullptr, nullptr, nullptr, 0,
                                 0.1f, 0.2f, 0.9f, 0.8f, v.data(), &err),
              "cfg>1 forward_step_cfg succeeds");
        check(bb.calls_ == 2, "cfg>1 => two branch calls");
        // v = v_pos + cfg*(v_pos - v_neg) = 3 + 2.5*(3 - 1) = 8.0
        check(std::fabs(v[0] - 8.0f) < 1e-5f, "cfg blend math v=v_pos+cfg*(v_pos-v_neg)");
        check(a.neg_calls() == 1, "neg branch counted");
        check(a.forward_calls() == 2, "forward calls = 2");
    }
    // 3) cfg>1 but no negative embed => identity (single branch, no neg pass).
    {
        RecordingBackend rb(1.5f);
        RealDiTAdapter a(&rb);
        std::string err;
        a.probe("p", &err); a.stage(nullptr, 0, &err);
        a.configure_latent_geometry(1, 1, 1, n);
        std::vector<float> v(n, 0.0f);
        check(a.forward_step_cfg(hidden.data(), text.data(), 2, nullptr, 0,
                                 2.5f, false, nullptr, nullptr, nullptr, 0,
                                 0.1f, 0.2f, 0.9f, 0.8f, v.data(), &err),
              "cfg>1 no neg embed => succeeds");
        check(rb.n_calls() == 1, "cfg>1 no neg embed => single branch");
        check(v == std::vector<float>(n, 1.5f), "velocity = positive only");
    }
    // 4) cfg_scale < 1.0 rejected (fail-closed).
    {
        RecordingBackend rb(1.0f);
        RealDiTAdapter a(&rb);
        std::string err;
        a.probe("p", &err); a.stage(nullptr, 0, &err);
        a.configure_latent_geometry(1, 1, 1, n);
        std::vector<float> v(n, 0.0f);
        check(!a.forward_step_cfg(hidden.data(), text.data(), 2, neg.data(), 2,
                                  0.5f, false, nullptr, nullptr, nullptr, 0,
                                  0.1f, 0.2f, 0.9f, 0.8f, v.data(), &err),
              "cfg_scale < 1.0 rejected");
    }
    // 5) lock_audio is forwarded to the backend args.
    {
        RecordingBackend rb(1.0f);
        RealDiTAdapter a(&rb);
        std::string err;
        a.probe("p", &err); a.stage(nullptr, 0, &err);
        a.configure_latent_geometry(1, 1, 1, n);
        std::vector<float> v(n, 0.0f);
        check(a.forward_step_cfg(hidden.data(), text.data(), 2,
                                 neg.data(), 2, 2.0f, /*lock_audio=*/true,
                                 nullptr, nullptr, nullptr, 0,
                                 0.1f, 0.2f, 0.9f, 0.8f, v.data(), &err),
              "lock_audio path succeeds");
        check(rb.last().lock_audio == true, "lock_audio forwarded to backend");
    }
}

// ---------------------------------------------------------------------------
// Tests: additive IDiT hooks keep old implementations compiling
// ---------------------------------------------------------------------------
static void test_idit_default_hooks() {
    section("IDiT additive hooks: default forward_step_cfg / geometry");
    DiTPlaceholder p;
    std::string err;
    check(p.probe("x", &err), "DiTPlaceholder probe");
    check(p.stage(nullptr, 0, &err), "DiTPlaceholder stage");
    const size_t n = 4;
    float h[n] = {1, 2, 3, 4}, v[n] = {0, 0, 0, 0};
    // Default forward_step_cfg on DiTPlaceholder forwards to forward_step.
    check(p.forward_step_cfg(h, nullptr, 0, nullptr, 0, 2.0f, false,
                             nullptr, nullptr, nullptr, 0,
                             0.1f, 0.2f, 0.9f, 0.8f, v, &err),
          "default forward_step_cfg works for DiTPlaceholder");
    // Default configure_latent_geometry is a no-op and must not break.
    p.configure_latent_geometry(1, 1, 1, n);
    check(true, "default configure_latent_geometry is a no-op");
    // HostDiT still compiles and keeps its stub behaviour through the hook.
    HostDiT hd;
    check(hd.probe("x", &err), "HostDiT probe");
    check(hd.stage(nullptr, 0, &err), "HostDiT stage");
    check(!hd.forward_step(h, nullptr, 0, nullptr, nullptr, nullptr, 0,
                           0.1f, 0.2f, 0.9f, 0.8f, v, &err),
          "HostDiT forward_step still reports needs B70/SYCL");
    check(!hd.forward_step_cfg(h, nullptr, 0, nullptr, 0, 2.0f, false,
                               nullptr, nullptr, nullptr, 0,
                               0.1f, 0.2f, 0.9f, 0.8f, v, &err),
          "HostDiT forward_step_cfg default forwards and still reports needs B70/SYCL");
}

// ---------------------------------------------------------------------------
// Tests: stage boundary buffer allocator seam
// ---------------------------------------------------------------------------
static PipelineStagePlan make_plan(StageAOutput& out) {
    // Build a valid Stage A geometry + a B70-analog plan (constant module
    // plans like the phase 42 test): TE 24,320 MiB, DiT 20,000 MiB,
    // video VAE 15,872 MiB, audio VAE 358 MiB, budget 32 GiB, headroom 256 MiB.
    StageARequest req;
    req.prompt = "x";
    req.width = 1344; req.height = 768; req.length = 124;
    req.steps = 4;
    std::string err;
    compute_stage_a_geometry(req, out, &err);
    std::vector<ModuleResidency> plans = {
        {"te", 24320ull * MiB, false, false},
        {"dit", 20000ull * MiB, false, false},
        {"video_vae", 15872ull * MiB, false, false},
        {"audio_vae", 358ull * MiB, false, false},
    };
    PipelineStagePlan plan;
    compute_stage_plan(out, plans, 32768ull * MiB, 256ull * MiB,
                       /*two_pass=*/false, plan, &err);
    return plan;
}

static void test_stage_boundary_allocator() {
    section("stage boundary buffer allocator (host stub) + StagePlanManager");
    StageAOutput out;
    PipelineStagePlan plan = make_plan(out);
    check(plan.fits, "staged plan still fits (B70 analog)");
    check(plan.required_bytes <= 32768ull * MiB,
          "staged plan required <= budget");

    // 1) HostStubStageBufferAllocator alloc/free counters.
    {
        HostStubStageBufferAllocator a;
        std::string err;
        void* p = a.alloc("stage_a_encode", 1024, &err);
        check(p != nullptr, "host alloc returns a handle");
        check(a.alloc_calls() == 1, "alloc counted");
        check(a.live_bytes() >= 1024, "live bytes tracked");
        a.free(p);
        check(a.free_calls() == 1, "free counted");
        check(a.live_bytes() == 0, "live bytes back to 0 after free");
        a.free(nullptr);  // no-op
        check(a.free_calls() == 1, "free(nullptr) is a no-op");
    }
    // 2) StagePlanManager without allocator: phase-42 behaviour (no buffer).
    {
        StagePlanManager mgr;
        std::string err;
        check(mgr.install(plan, &err), "install plan (no allocator)");
        check(mgr.allocator() == nullptr, "allocator not set");
        check(mgr.run_all_stages(&err), "run_all_stages (no allocator)");
        check(mgr.buffer_for(StageKind::StageB1_Sample) == nullptr,
              "no allocator => no stage buffer");
    }
    // 3) StagePlanManager WITH allocator: load allocates stage buffer
    //    (resident_bytes), enter keeps it, finish frees it.
    {
        HostStubStageBufferAllocator alloc;
        StagePlanManager mgr;
        mgr.set_allocator(&alloc);
        std::string err;
        check(mgr.install(plan, &err), "install plan (allocator)");
        check(mgr.load_stage(StageKind::StageB1_Sample, &err),
              "load Stage B1 allocates buffer");
        void* buf = mgr.buffer_for(StageKind::StageB1_Sample);
        check(buf != nullptr, "Stage B1 buffer allocated at load");
        // The B1 resident_bytes = stage.resident_bytes from the plan.
        const PipelineStage* b1 = nullptr;
        for (const auto& s : plan.stages)
            if (s.kind == StageKind::StageB1_Sample) b1 = &s;
        check(b1 != nullptr && b1->resident_bytes > 0,
              "B1 stage resident_bytes > 0");
        check(b1 != nullptr &&
                  mgr.buffer_bytes_for(StageKind::StageB1_Sample) ==
                      b1->resident_bytes,
              "B1 buffer bytes == stage.resident_bytes");
        check(alloc.alloc_calls() == 1, "allocator alloc called once");
        check(mgr.enter_stage(StageKind::StageB1_Sample, &err),
              "enter Stage B1");
        check(mgr.buffer_for(StageKind::StageB1_Sample) == buf,
              "buffer still alive while running");
        check(mgr.finish_stage(StageKind::StageB1_Sample, &err),
              "finish Stage B1 frees buffer");
        check(mgr.buffer_for(StageKind::StageB1_Sample) == nullptr,
              "buffer freed at finish (stage boundary)");
        check(alloc.free_calls() == 1, "allocator free called at boundary");
        check(alloc.live_bytes() == 0, "no live stage buffers after finish");
    }
    // 4) Full run_all_stages with allocator: every stage allocs+frees once,
    //    peak live equals max stage resident, everything freed at the end.
    {
        HostStubStageBufferAllocator alloc;
        StagePlanManager mgr;
        mgr.set_allocator(&alloc);
        std::string err;
        check(mgr.install(plan, &err), "install coverage plan");
        check(mgr.run_all_stages(&err), "run_all_stages with allocator");
        check(alloc.alloc_calls() == static_cast<int>(plan.stages.size()),
              "one alloc per stage");
        check(alloc.free_calls() == static_cast<int>(plan.stages.size()),
              "one free per stage");
        check(alloc.live_bytes() == 0, "all stage buffers freed");
        check(mgr.peak_resident_bytes() == plan.peak_bytes,
              "peak resident matches plan peak");
    }
    // 5) Fail-closed: allocator failure aborts load (load not recorded).
    {
        class FailingAlloc : public StageBufferAllocator {
        public:
            void* alloc(const std::string&, size_t, std::string* err) override {
                if (err) *err = "FailingAlloc: out of memory";
                return nullptr;
            }
            void free(void*) override {}
        };
        FailingAlloc fa;
        StagePlanManager mgr;
        mgr.set_allocator(&fa);
        std::string err;
        check(mgr.install(plan, &err), "install plan");
        check(!mgr.load_stage(StageKind::StageB1_Sample, &err),
              "alloc failure => load_stage fails");
        check(err.find("FailingAlloc") != std::string::npos,
              "alloc failure error propagated");
        check(mgr.log().state_of(StageKind::StageB1_Sample) ==
                  StageResidencyState::Unloaded,
              "failed load leaves stage Unloaded");
    }
    // 6) SyclStageBufferAllocator without a bound queue => fail-closed
    //    (no device queue is opened in the host tests).
    {
        SyclStageBufferAllocator sa;
        std::string err;
        void* p = sa.alloc("x", 256, &err);
        check(p == nullptr, "sycl allocator with no queue => nullptr");
        check(err.find("no queue") != std::string::npos,
              "sycl allocator no-queue error message");
        sa.free(nullptr);  // no-op
    }
}

// ---------------------------------------------------------------------------
// Tests: pipeline with RealDiTAdapter (CPU backend) + CFG wiring end-to-end
// ---------------------------------------------------------------------------
class ByteTokenizer : public ITokenizer {
public:
    ByteTokenizer() : loaded_(true) {}
    bool load(const std::string&, std::string*) override { loaded_ = true; return true; }
    bool encode(const std::string& text, std::vector<int32_t>& ids,
                std::string*) const override {
        ids.clear();
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        return !ids.empty();
    }
    int32_t vocab_size() const override { return 256; }
    bool is_loaded() const override { return loaded_; }
private:
    bool loaded_ = false;
};

class FakeTE : public ITextEncoder {
public:
    bool probe(const std::string&, std::string*) override { probed_ = true; return true; }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 12ull * MiB;
    }
    bool stage(void*, size_t, std::string*) override { staged_ = true; return true; }
    bool encode(const int32_t* token_ids, int32_t S, const int64_t*,
                float* out_hidden, int32_t& out_hidden_size,
                std::string*) override {
        ++encode_calls;
        out_hidden_size = hidden_size_;
        for (int32_t s = 0; s < S; ++s)
            for (int32_t h = 0; h < hidden_size_; ++h)
                out_hidden[static_cast<size_t>(s) * hidden_size_ + h] =
                    static_cast<float>((token_ids[s] + h) % 7) * 0.01f;
        return true;
    }
    int32_t hidden_size() const override { return hidden_size_; }
    bool is_staged() const override { return staged_; }
    void release() override { probed_ = staged_ = false; }
    int encode_calls = 0;
    int32_t hidden_size_ = 5376;
private:
    bool probed_ = false, staged_ = false;
};

static void test_pipeline_with_real_adapter_and_cfg() {
    section("pipeline with RealDiTAdapter (CPU backend) + CFG wiring");
    Pipeline pipeline;
    PipelineConfig cfg;
    cfg.width = 64; cfg.height = 64; cfg.length = 8;
    cfg.steps = 2;
    cfg.cfg = 2.0f;
    cfg.prompt = "a cat";
    cfg.negative_prompt = "a dog";
    cfg.out_path = "/tmp/p43_test_out.mp4";
    std::string err;
    check(pipeline.configure(cfg, &err), "configure (cfg=2, neg prompt)");

    pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
    pipeline.set_sampler(make_host_sampler(), true);
    pipeline.set_mux(std::make_unique<HostMux>(), true);
    pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);

    // RealDiTAdapter over the deterministic CPU reference backend.  The
    // adapter holds a raw pointer to the backend (not owned); keep the backend
    // alive for the pipeline's lifetime via a static unique_ptr (test scope).
    static std::unique_ptr<CpuReferenceDiTBackend> kept_backend;
    CpuReferenceDiTBackend::Config cbcfg;
    cbcfg.require_probe = false;   // host test: no real safetensors path
    kept_backend = std::make_unique<CpuReferenceDiTBackend>(cbcfg);
    auto adapter = std::make_unique<RealDiTAdapter>();
    adapter->set_backend(kept_backend.get());
    pipeline.set_dit(std::move(adapter), true);

    pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
    pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);

    { bool ok = pipeline.prepare(&err);
      check(ok, "prepare (staged plan + RealDiTAdapter)");
      if (!ok) std::printf("  prepare err: %s\n", err.c_str()); }
    check(pipeline.is_prepared(), "is_prepared");
    PipelineResult res;
    bool ran = pipeline.run("a cat", res, &err);
    // Host stub VVAE/AVAE decoders report needs B70/SYCL at Stage D; reaching
    // Stage D proves Stage A (TE) + B1 (RealDiTAdapter CPU backend + CFG) ran.
    check(ran || err.find("needs B70/SYCL") != std::string::npos,
          "run() reaches Stage D (RealDiTAdapter CPU backend + CFG)");
    check(kept_backend->forward_calls() >= 2,
          "CFG active => at least 2 forward calls (pos+neg per step)");
    check(kept_backend->neg_branch_calls() >= 1, "negative branch called");
    std::printf("  run() stopped at: %s\n", err.c_str());
    pipeline.release();
    check(!pipeline.is_prepared(), "released");
}

static void test_pipeline_cfg_identity() {
    section("pipeline CFG identity (cfg=1.0 => single branch)");
    Pipeline pipeline;
    PipelineConfig cfg;
    cfg.width = 64; cfg.height = 64; cfg.length = 8;
    cfg.steps = 2;
    cfg.cfg = 1.0f;
    cfg.prompt = "a cat";
    cfg.negative_prompt = "a dog";
    cfg.out_path = "/tmp/p43_test_out2.mp4";
    std::string err;
    check(pipeline.configure(cfg, &err), "configure (cfg=1)");
    pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
    pipeline.set_sampler(make_host_sampler(), true);
    pipeline.set_mux(std::make_unique<HostMux>(), true);
    pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
    static std::unique_ptr<CpuReferenceDiTBackend> kept_backend;
    CpuReferenceDiTBackend::Config cbcfg;
    cbcfg.require_probe = false;   // host test: no real safetensors path
    kept_backend = std::make_unique<CpuReferenceDiTBackend>(cbcfg);
    auto adapter = std::make_unique<RealDiTAdapter>();
    adapter->set_backend(kept_backend.get());
    pipeline.set_dit(std::move(adapter), true);
    pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
    pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);
    { bool ok = pipeline.prepare(&err);
      check(ok, "prepare (cfg=1)");
      if (!ok) std::printf("  prepare err: %s\n", err.c_str()); }
    PipelineResult res;
    bool ran = pipeline.run("a cat", res, &err);
    check(ran || err.find("needs B70/SYCL") != std::string::npos,
          "run() reaches Stage D (cfg=1 identity)");
    check(kept_backend->neg_branch_calls() == 0,
          "cfg=1 => no negative branch calls");
    check(kept_backend->forward_calls() == 2, "cfg=1 => one call per step");
    pipeline.release();
}

int main() {
    test_real_dit_adapter_lifecycle();
    test_cfg_wiring();
    test_idit_default_hooks();
    test_stage_boundary_allocator();
    test_pipeline_with_real_adapter_and_cfg();
    test_pipeline_cfg_identity();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
