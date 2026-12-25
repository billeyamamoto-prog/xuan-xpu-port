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
#include "p47_cond_ref_data.hpp"   // phase 47 cond-rows reference (p6_layout.py, torch CPU)
#include "p48_cond_ref_data.hpp"   // phase 48 extended cond-rows reference (refs cursor / kf audio)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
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


// ---------------------------------------------------------------------------
// Phase 45 (item 129): P6DiTBackend implementation seam tests (CPU only)
// ---------------------------------------------------------------------------
//
// A fake P6DiTRuntime records every p6 entry-point call (open/reset/upload/
// embed_batch/text_rope/forward_fp/close) and writes marker velocity rows so
// the whole mapping (patchify -> embed -> upload -> forward -> unpatchify +
// negation) can be asserted without a device.  The real runtime is the
// SYCL TU xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp (B70 only).
struct FakeP6State {
    int opens = 0, closes = 0, resets = 0, uploads = 0, embeds = 0, ropes = 0,
        forwards = 0;
    int last_S = 0, last_M = 0, last_kind = -1, last_nrows = 0, last_nseg = 0;
    int last_nv = 0, last_na = 0;
    std::vector<int32_t> last_triples;
    std::vector<float> last_tvals;
    std::vector<float> last_x;          // [S, 5376] as uploaded
    std::vector<float> last_embed_rows; // last embed input rows
    // phase 46: RoPE tables seen by the runtime (upload cos/sin [S,48],
    // text_rope cos/sin [n_text,48]); empty => nullptr was passed.
    std::vector<float> last_cos, last_sin, last_tcos, last_tsin;
    bool upload_rope_nonnull = false;
    int last_embed_kinds_log = 0;
    int embed_kinds[8] = {0};
    int n_embed_kinds = 0;
    std::vector<int32_t> last_vid_rows, last_aud_rows;
    int fail_at = 0;                    // 0 ok; 1=>open/reset;2=>upload;3=>embed;4=>forward
    float vel_fill = 0.0f;
    std::string err;
};
static FakeP6State g_fake;

static int fake_open(void** user, const char*, int, int, std::string* err) {
    g_fake.opens++;
    if (g_fake.fail_at == 1) { if (err) *err = "fake open failed"; return -1; }
    *user = &g_fake;
    return 0;
}
static int fake_close(void*) { g_fake.closes++; return 0; }
static int fake_reset(void*, int S, int M) {
    g_fake.resets++; g_fake.last_S = S; g_fake.last_M = M;
    if (g_fake.fail_at == 1) { g_fake.err = "fake reset failed"; return -1; }
    return 0;
}
static int fake_upload(void*, const void* x_bf16, const int32_t* seg, int nseg,
                       int M, const float* tvals, const float* cosf,
                       const float* sinf) {
    g_fake.uploads++;
    g_fake.last_nseg = nseg;
    g_fake.last_triples.assign(seg, seg + static_cast<size_t>(nseg) * 3);
    g_fake.last_tvals.assign(tvals, tvals + static_cast<size_t>(M));
    const float* xf = static_cast<const float*>(x_bf16);
    g_fake.last_x.assign(xf, xf + static_cast<size_t>(g_fake.last_S) * 5376);
    g_fake.upload_rope_nonnull = (cosf != nullptr && sinf != nullptr);
    if (cosf && sinf) {
        g_fake.last_cos.assign(cosf, cosf + static_cast<size_t>(g_fake.last_S) * 48);
        g_fake.last_sin.assign(sinf, sinf + static_cast<size_t>(g_fake.last_S) * 48);
    } else {
        g_fake.last_cos.clear(); g_fake.last_sin.clear();
    }
    if (g_fake.fail_at == 2) { g_fake.err = "fake upload failed"; return -1; }
    return 0;
}
static int fake_embed_batch(void*, int kind, const void* rows, int n,
                            void* out, double*) {
    g_fake.embeds++; g_fake.last_kind = kind; g_fake.last_nrows = n;
    if (g_fake.n_embed_kinds < 8) g_fake.embed_kinds[g_fake.n_embed_kinds++] = kind;
    const float* in = static_cast<const float*>(rows);
    g_fake.last_embed_rows.assign(in, in + static_cast<size_t>(n) *
        static_cast<size_t>(kind == 2 ? 5120 : (kind == 0 ? 96 : 32)));
    float* o = static_cast<float*>(out);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < 5376; ++c)
            o[static_cast<size_t>(r) * 5376 + c] =
                static_cast<float>(kind) + 0.001f * static_cast<float>(r) +
                0.000001f * static_cast<float>(c);
    if (g_fake.fail_at == 3) { g_fake.err = "fake embed failed"; return -1; }
    return 0;
}
static int fake_text_rope(void*, int n_text, const float* cosf,
                          const float* sinf) {
    g_fake.ropes++;
    if (cosf && sinf && n_text > 0) {
        g_fake.last_tcos.assign(cosf, cosf + static_cast<size_t>(n_text) * 48);
        g_fake.last_tsin.assign(sinf, sinf + static_cast<size_t>(n_text) * 48);
    }
    return 0;
}
static int fake_forward_fp(void*, const int32_t* vr, int nv, const int32_t* ar,
                           int na, void* ov, void* oa, double* ms) {
    g_fake.forwards++; g_fake.last_nv = nv; g_fake.last_na = na;
    g_fake.last_vid_rows.assign(vr, vr + nv);
    g_fake.last_aud_rows.assign(ar, ar + na);
    float* v = static_cast<float*>(ov);
    float* a = static_cast<float*>(oa);
    for (int i = 0; i < nv; ++i)
        for (int c = 0; c < 96; ++c)
            v[static_cast<size_t>(i) * 96 + c] =
                g_fake.vel_fill + 0.001f * static_cast<float>(i) +
                0.00001f * static_cast<float>(c);
    for (int i = 0; i < na && a; ++i)
        for (int c = 0; c < 32; ++c)
            a[static_cast<size_t>(i) * 32 + c] = 7.0f;
    if (ms) { ms[0] = 1.0; ms[1] = 0.5; }
    (void)vr; (void)ar;
    if (g_fake.fail_at == 4) { g_fake.err = "fake forward failed"; return -1; }
    return 0;
}
static const char* fake_last_error(void*) { return g_fake.err.c_str(); }

// phase 47: fake plan callback (measured plan = deterministic function of S).
static size_t fake_plan_device_bytes(void*, const char*, int32_t S, int32_t M) {
    return 123456789ull + static_cast<size_t>(S) * 1024ull +
           static_cast<size_t>(M) * 16ull;
}
static P6DiTRuntime make_fake_runtime() {
    P6DiTRuntime rt;
    rt.open = fake_open; rt.close = fake_close; rt.reset = fake_reset;
    rt.upload = fake_upload; rt.embed_batch = fake_embed_batch;
    rt.text_rope = fake_text_rope; rt.forward_fp = fake_forward_fp;
    rt.last_error = fake_last_error;
    rt.plan_device_bytes = fake_plan_device_bytes;
    rt.user = &g_fake;
    return rt;
}

// phase 46: deterministic test rope.inv_freq [16] (a geometrically decaying
// sequence; the real checkpoint table is read from the safetensors file by the
// SYCL runtime).  Values are arbitrary finite floats for the host tests.
static std::vector<float> test_rope_inv_freq() {
    std::vector<float> f(16);
    for (int i = 0; i < 16; ++i)
        f[i] = 1.0f / std::pow(10000.0f, static_cast<float>(i) / 16.0f);
    return f;
}
static bool set_test_inv_freq(P6DiTBackend& b) {
    const std::vector<float> f = test_rope_inv_freq();
    return b.set_rope_inv_freq(f.data());
}

static void test_p6_backend_lifecycle_and_mapping() {
    section("Phase 45: P6DiTBackend (fake runtime) lifecycle + mapping");
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    check(b.has_runtime(), "runtime bound");
    check(!b.is_staged(), "not staged initially");
    check(!b.forward(DiTForwardArgs{}, &err), "forward before probe/stage fails");
    check(b.probe("fake.safetensors", &err), "probe ok with runtime");
    check(b.probe("", &err) == false, "probe rejects empty path");
    b.probe("fake.safetensors", &err);
    check(b.stage(nullptr, 0, &err), "stage opens the runtime (weights)");
    check(g_fake.opens == 1, "open called once");
    check(b.is_staged(), "is_staged after stage");
    check(b.hidden_size() == 5376, "hidden_size 5376");
    check(b.plan_device_bytes(32, 4, 4) > 0, "plan_device_bytes > 0 with runtime");
    check(b.plan_device_bytes(32, 4, 4) == fake_plan_device_bytes(nullptr, "", 32, 2),
          "phase 47: plan_device_bytes uses the runtime plan callback (measured)");

    const int32_t T = 1, h = 4, w = 4, TL = 3;
    const size_t video_numel = static_cast<size_t>(T) * (h / 2) * (w / 2) * 96;
    std::vector<float> hidden(video_numel);
    for (size_t i = 0; i < video_numel; ++i) hidden[i] = 0.5f * static_cast<float>(i % 7);
    std::vector<float> text(static_cast<size_t>(TL) * 5376, 0.25f);
    std::vector<float> out(video_numel, -1.0f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = video_numel;
    a.out_velocity = out.data(); a.out_velocity_numel = video_numel;
    a.text_embed = text.data(); a.text_len = TL; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = T; a.latent_h = h; a.latent_w = w;
    check(b.forward(a, &err), "forward with video-only latent succeeds");
    check(g_fake.resets == 1 && g_fake.last_S == 7 && g_fake.last_M >= 2,
          "reset called with S=text+video rows, M>=2");
    check(g_fake.embeds == 2, "embed called for video and text rows (2)");
    check(g_fake.last_kind == 2 && g_fake.last_nrows == TL,
          "text embed kind 2 with text_len rows");
    check(g_fake.uploads == 1, "upload called once");
    check(g_fake.last_nseg == 2, "implicit layout = text + video segments");
    check(g_fake.last_triples.size() == 6 &&
              g_fake.last_triples[0] == 0 && g_fake.last_triples[1] == TL &&
              g_fake.last_triples[2] % 3 == 1,
          "text segment triple (0,text_len, t_row*3+1)");
    check(g_fake.last_triples[3] == TL &&
              g_fake.last_triples[4] == TL + 4 &&
              g_fake.last_triples[5] % 3 == 0,
          "video segment triple (text_len.., tag 0)");
    check(g_fake.forwards == 1 && g_fake.last_nv == 4 && g_fake.last_na == 0,
          "forward_fp called with 4 video rows, no audio rows");
    check(out[0] == 0.0f, "velocity at latent [0,0,0,0] = -row0 c0 = 0");
    check(std::fabs(out[1] - (-0.00001f)) < 1e-7f,
          "unpatchify maps (c,di,dj) k=1 to latent (t=0,y=0,x=1)");
    check(std::fabs(out[16] - (-0.00004f)) < 1e-7f,
          "unpatchify maps channel c=1 to latent offset 16");
    check(out[video_numel - 1] != -1.0f, "velocity written");
    b.release();
    check(g_fake.closes == 1, "close called on release");
    check(!b.is_staged(), "not staged after release");
}

static void test_p6_backend_shape_validation_and_failures() {
    section("Phase 45: P6DiTBackend shape validation + fail-closed paths");
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    b.probe("fake.safetensors", &err);
    b.stage(nullptr, 0, &err);
    const size_t n = 4 * 2 * 2 * 96;  // T=1,h=4,w=4
    std::vector<float> hidden(n, 1.0f), out(n, 0.0f), text(2 * 5376, 0.1f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = n;
    a.out_velocity = out.data(); a.out_velocity_numel = n;
    a.text_embed = text.data(); a.text_len = 2; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = 1; a.latent_h = 4; a.latent_w = 4;
    {
        DiTForwardArgs bad = a; bad.out_velocity_numel = n - 1;
        check(!b.forward(bad, &err), "out_velocity_numel < hidden_numel rejected");
    }
    {
        DiTForwardArgs bad = a; bad.hidden_numel = n + 1;
        check(!b.forward(bad, &err), "hidden_numel not matching geometry rejected");
    }
    {
        DiTForwardArgs bad = a; bad.text_embed = nullptr;
        check(!b.forward(bad, &err), "missing text condition rejected");
    }
    {
        DiTForwardArgs bad = a; bad.hidden_size = 4096;
        check(!b.forward(bad, &err), "hidden_size != 5376 rejected");
    }
    {
        DiTForwardArgs bad = a; bad.sigma_v = -1.0f;
        check(!b.forward(bad, &err), "negative sigma rejected");
    }
    {
        DiTForwardArgs bad = a; bad.hidden = nullptr;
        check(!b.forward(bad, &err), "null hidden rejected");
    }
    {
        DiTForwardArgs bad = a; bad.latent_t = 0;
        check(!b.forward(bad, &err), "unset latent geometry rejected");
    }
    g_fake.fail_at = 4;
    check(!b.forward(a, &err), "runtime forward failure propagates");
    check(err.find("fake forward failed") != std::string::npos,
          "runtime error message included");
    g_fake.fail_at = 0;
    check(b.forward(a, &err), "forward recovers after clearing failure");
    b.release();
}

static void test_p6_backend_audio_tail_and_segments() {
    section("Phase 45: P6DiTBackend audio tail + explicit segments + audio_t");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    b.probe("fake.safetensors", &err);
    b.stage(nullptr, 0, &err);
    const size_t vn = 4 * 96, an = 4 * 32;
    std::vector<float> hidden(vn + an, 0.5f), out(vn + an, 0.0f),
        text(2 * 5376, 0.25f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = vn + an;
    a.out_velocity = out.data(); a.out_velocity_numel = vn + an;
    a.text_embed = text.data(); a.text_len = 2; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = 1; a.latent_h = 4; a.latent_w = 4; a.audio_t = 2;
    H3SegmentDesc segs[3];
    segs[0] = {0, 2, static_cast<int32_t>(H3SegmentKind::Text), 0};
    segs[1] = {2, 6, static_cast<int32_t>(H3SegmentKind::Audio), 0};
    segs[2] = {6, 10, static_cast<int32_t>(H3SegmentKind::Video), 0};
    a.segments = segs; a.n_segments = 3;
    check(b.forward(a, &err), "forward with audio tail + segments succeeds");
    check(g_fake.last_S == 10 && g_fake.last_M >= 2,
          "S = text 2 + audio 4 + video 4; M>=2");
    check(g_fake.embeds == 3, "embed called for video, audio and text (3)");
    check(g_fake.last_nseg == 3, "explicit 3 segments forwarded");
    check(g_fake.last_triples[3] == 2 && g_fake.last_triples[4] == 6 &&
              g_fake.last_triples[5] % 3 == 2,
          "audio segment triple tag 2");
    check(g_fake.last_na == 4 && g_fake.last_nv == 4,
          "forward receives 4 audio rows + 4 video rows");
    H3SegmentDesc badseg = {0, 2, 99, 0};
    a.segments = &badseg; a.n_segments = 1;
    check(!b.forward(a, &err), "invalid segment kind rejected");
    a.segments = segs; a.n_segments = 3;
    DiTForwardArgs b2 = a; b2.audio_t = 0;
    check(b.forward(b2, &err), "audio tail without audio_t accepted");
    DiTForwardArgs bad = a; bad.hidden_numel = vn + an + 1;
    bad.out_velocity_numel = bad.hidden_numel;
    std::vector<float> h2(bad.hidden_numel, 0.1f), o2(bad.hidden_numel, 0.0f);
    bad.hidden = h2.data(); bad.out_velocity = o2.data();
    check(!b.forward(bad, &err), "non-32 tail rejected");
    b.release();
}

static void test_p6_backend_host_fallback() {
    section("Phase 45: P6DiTBackend host build (no runtime) stays fail-closed");
    P6DiTBackend b;
    std::string err;
    if (!b.has_runtime()) {
        check(!b.probe("x", &err), "no runtime => probe fails");
        check(err.find("needs B70/SYCL") != std::string::npos,
              "probe error says needs B70/SYCL");
        check(!b.stage(nullptr, 0, &err), "no runtime => stage fails");
        check(!b.forward(DiTForwardArgs{}, &err), "no runtime => forward fails");
        check(b.plan_device_bytes(1, 1, 1) == 0, "no runtime => plan 0");
        check(!b.is_staged(), "no runtime => not staged");
    }
    RealDiTAdapter a(&b);
    check(!a.probe("x", &err), "RealDiTAdapter+P6(no runtime) probe fails");
    check(err.find("P6DiTBackend") != std::string::npos ||
              b.has_runtime(),
          "RealDiTAdapter propagates P6DiTBackend error (or runtime present)");
}

static void test_p6_adapter_cfg_over_p6() {
    section("Phase 45: RealDiTAdapter CFG over P6DiTBackend (fake runtime)");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    RealDiTAdapter a(&b);
    std::string err;
    set_test_inv_freq(b);
    check(a.probe("fake.safetensors", &err), "adapter probe over P6");
    check(a.stage(nullptr, 0, &err), "adapter stage over P6");
    const size_t n = 4 * 96;
    std::vector<float> hidden(n, 0.5f), out(n, 0.0f), text(2 * 5376, 0.25f),
        neg(2 * 5376, -0.25f);
    a.configure_latent_geometry(1, 4, 4, n);
    g_fake.vel_fill = 1.0f;
    check(a.forward_step_cfg(hidden.data(), text.data(), 2, neg.data(), 2,
                             2.0f, false, nullptr, nullptr, nullptr, 0,
                             0.8f, 0.6f, 0.2f, 0.4f, out.data(), &err),
          "forward_step_cfg over P6 succeeds");
    check(g_fake.forwards == 2, "CFG: two P6 forward calls (pos + neg)");
    check(a.neg_calls() == 1, "neg branch counted");
    b.release();
}


static void test_phase45_audio_velocity_cfg() {
    section("Phase 45: audio velocity out + CFG blend (RealDiTAdapter)");
    // A backend that fills video and audio outs with different constants so
    // the CFG blend can be asserted on both streams.
    class AudioBlendBackend : public IDiTBackend {
    public:
        bool probe(const std::string&, std::string*) override { p_ = true; return true; }
        size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 0; }
        bool stage(void*, size_t, std::string*) override { s_ = true; return true; }
        bool forward(const DiTForwardArgs& args, std::string*) override {
            ++calls_;
            const bool neg = args.cfg_scale > 1.0f;
            const float vf = neg ? 1.0f : 3.0f;
            const float af = neg ? 0.5f : 1.5f;
            for (size_t i = 0; i < args.out_velocity_numel; ++i)
                args.out_velocity[i] = vf;
            if (args.out_audio_velocity)
                for (size_t i = 0; i < args.out_audio_velocity_numel; ++i)
                    args.out_audio_velocity[i] = af;
            return true;
        }
        int32_t hidden_size() const override { return 4; }
        bool is_staged() const override { return s_; }
        void release() override {}
        int calls_ = 0;
    private:
        bool p_ = false, s_ = false;
    };
    AudioBlendBackend bb;
    RealDiTAdapter a(&bb);
    std::string err;
    a.probe("p", &err); a.stage(nullptr, 0, &err);
    const size_t n = 4, an = 8;
    a.configure_latent_geometry(1, 4, 4, n);
    check(!a.audio_velocity_supported(), "audio not supported before geometry");
    a.set_audio_geometry(2, an);
    check(a.audio_velocity_supported(), "audio supported after set_audio_geometry");
    std::vector<float> hidden(n, 0.5f), text(8, 1.0f), neg(8, -1.0f);
    std::vector<float> v(n, 0.0f), av(an, 0.0f);
    check(a.forward_step_cfg_audio(hidden.data(), text.data(), 2, neg.data(),
                                   2, 2.5f, false, nullptr, nullptr, nullptr,
                                   0, 0.1f, 0.2f, 0.9f, 0.8f, v.data(),
                                   av.data(), &err),
          "forward_step_cfg_audio (cfg>1, lock_audio=false) succeeds");
    check(bb.calls_ == 2, "two branch calls (pos + neg)");
    check(std::fabs(v[0] - 8.0f) < 1e-5f, "video blend v_pos + cfg*(v_pos-v_neg)");
    // audio: 1.5 + 2.5*(1.5-0.5) = 4.0
    check(std::fabs(av[0] - 4.0f) < 1e-5f, "audio blend a_pos + cfg*(a_pos-a_neg)");
    // lock_audio => audio anchored to positive branch => 1.5
    bb.calls_ = 0;
    std::fill(av.begin(), av.end(), 0.0f);
    check(a.forward_step_cfg_audio(hidden.data(), text.data(), 2, neg.data(),
                                   2, 2.5f, /*lock_audio=*/true, nullptr,
                                   nullptr, nullptr, 0, 0.1f, 0.2f, 0.9f, 0.8f,
                                   v.data(), av.data(), &err),
          "forward_step_cfg_audio (lock_audio=true) succeeds");
    check(bb.calls_ == 2, "lock_audio: still two branch calls");
    check(std::fabs(av[0] - 1.5f) < 1e-5f, "lock_audio: audio = positive branch");
    check(std::fabs(v[0] - 8.0f) < 1e-5f, "lock_audio: video still blended");
    // cfg == 1 => single positive branch, audio = positive
    bb.calls_ = 0;
    std::fill(av.begin(), av.end(), 0.0f);
    check(a.forward_step_cfg_audio(hidden.data(), text.data(), 2, neg.data(),
                                   2, 1.0f, false, nullptr, nullptr, nullptr,
                                   0, 0.1f, 0.2f, 0.9f, 0.8f, v.data(),
                                   av.data(), &err),
          "forward_step_cfg_audio (cfg=1) succeeds");
    check(bb.calls_ == 1, "cfg=1 => single branch");
    check(std::fabs(av[0] - 1.5f) < 1e-5f, "cfg=1: audio = positive");
    // no audio out => delegates to forward_step_cfg (video only)
    bb.calls_ = 0;
    check(a.forward_step_cfg_audio(hidden.data(), text.data(), 2, neg.data(),
                                   2, 2.5f, false, nullptr, nullptr, nullptr,
                                   0, 0.1f, 0.2f, 0.9f, 0.8f, v.data(),
                                   nullptr, &err),
          "no audio out => video-only CFG succeeds");
    check(bb.calls_ == 2, "video-only CFG still runs two branches");
    check(std::fabs(v[0] - 8.0f) < 1e-5f, "video-only CFG blend");

    // CpuReferenceDiTBackend fills the audio out deterministically too.
    CpuReferenceDiTBackend::Config cc; cc.require_probe = false;
    CpuReferenceDiTBackend cpu(cc);
    RealDiTAdapter ca(&cpu);
    ca.probe("p", &err); ca.stage(nullptr, 0, &err);
    ca.configure_latent_geometry(1, 4, 4, n);
    ca.set_audio_geometry(2, an);
    std::vector<float> cv(n, 0.0f), cav(an, 0.0f);
    check(ca.forward_step_cfg_audio(hidden.data(), text.data(), 2, neg.data(),
                                    2, 2.0f, false, nullptr, nullptr, nullptr,
                                    0, 0.1f, 0.2f, 0.9f, 0.8f, cv.data(),
                                    cav.data(), &err),
          "CpuReferenceDiTBackend audio CFG succeeds");
    bool many_nz = false;
    for (float x : cav) many_nz = many_nz || x != 0.0f;
    check(many_nz, "CpuReferenceDiTBackend fills audio velocity out");
}

static void test_phase45_p6_audio_velocity_out() {
    section("Phase 45: P6DiTBackend audio velocity out (fake runtime)");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    b.probe("fake.safetensors", &err);
    b.stage(nullptr, 0, &err);
    const size_t vn = 4 * 96, an = 4 * 32;   // T=1,h=4,w=4; audio_t=2
    std::vector<float> hidden(vn + an, 0.5f), out(vn + an, 0.0f),
        aout(an, -1.0f), text(2 * 5376, 0.25f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = vn + an;
    a.out_velocity = out.data(); a.out_velocity_numel = vn + an;
    a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = an;
    a.text_embed = text.data(); a.text_len = 2; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = 1; a.latent_h = 4; a.latent_w = 4; a.audio_t = 2;
    check(b.forward(a, &err), "forward with audio velocity out succeeds");
    // fake audio rows are 7.0 -> negated -7.0 everywhere.
    bool all_neg7 = true;
    for (float x : aout) if (std::fabs(x - (-7.0f)) > 1e-6f) all_neg7 = false;
    check(all_neg7, "audio velocity out written = -audio rows (negation)");
    b.release();
}


static void test_phase45_pipeline_pcm_fill() {
    section("Phase 45: pipeline Stage D PCM fill (host stub audio VAE + recording mux)");
    // Pipeline with stub VAE that succeeds on decode and writes marker PCM;
    // a recording mux checks the AudioLatent::pcm pointer is attached.
    class RecMux : public IMux {
    public:
        bool mux(const Pixels&, const AudioLatent& audio,
                 const std::string&, std::string*) override {
            ++calls;
            seen_pcm = audio.pcm;
            if (audio.pcm) first_value = audio.pcm[0];
            seen_channels = audio.pcm_channels;
            seen_samples = audio.pcm_samples;
            return true;
        }
        int calls = 0;
        const float* seen_pcm = nullptr;
        int32_t seen_channels = 0, seen_samples = 0;
        float first_value = -1.0f;
    };
    class WriteAudioVae : public IAudioVae {
    public:
        bool probe(const std::string&, std::string*) override { probed_ = true; return true; }
        size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 1024; }
        bool stage(void*, size_t, std::string*) override { staged_ = true; return true; }
        bool encode(const float*, int32_t, float*, int32_t&, int32_t&, int32_t&,
                    std::string*) override { return false; }
        bool decode(const float* latent, int32_t, int32_t ch, int32_t frames,
                    float* out_pcm, std::string*) override {
            ++decode_calls;
            if (!out_pcm) { last_out = nullptr; return true; }
            last_out = out_pcm;
            for (int32_t i = 0; i < ch * frames * 800; ++i)
                out_pcm[i] = 0.25f;   // marker PCM
            return true;
        }
        bool is_staged() const override { return staged_; }
        void release() override { probed_ = staged_ = false; }
        int decode_calls = 0;
        float* last_out = nullptr;
    private:
        bool probed_ = false, staged_ = false;
    };
    class OkV : public IVideoVae {
    public:
        bool probe(const std::string&, std::string*) override { return true; }
        size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 1024; }
        bool stage(void*, size_t, std::string*) override { return true; }
        bool encode(const float*, int32_t, int32_t, int32_t, float*, int32_t&,
                    int32_t&, int32_t&, int32_t&, std::string*) override { return false; }
        bool decode(const float*, int32_t, int32_t, int32_t, float* out,
                    std::string*) override {
            if (out) for (int i = 0; i < 64; ++i) out[i] = 0.5f;
            return true;
        }
        bool is_staged() const override { return true; }
        void release() override {}
    };
    Pipeline pipeline;
    PipelineConfig cfg;
    cfg.width = 64; cfg.height = 64; cfg.length = 8;
    cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
    cfg.out_path = "/tmp/p45_pcm_test.mp4";
    std::string err;
    check(pipeline.configure(cfg, &err), "configure (pcm test)");
    pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
    pipeline.set_sampler(make_host_sampler(), true);
    auto* rmux = new RecMux();
    pipeline.set_mux(std::unique_ptr<IMux>(rmux), true);
    pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
    static std::unique_ptr<CpuReferenceDiTBackend> kept;
    CpuReferenceDiTBackend::Config cb; cb.require_probe = false;
    kept = std::make_unique<CpuReferenceDiTBackend>(cb);
    auto ad = std::make_unique<RealDiTAdapter>();
    ad->set_backend(kept.get());
    pipeline.set_dit(std::move(ad), true);
    pipeline.set_video_vae(std::make_unique<OkV>(), true);
    auto* av = new WriteAudioVae();
    pipeline.set_audio_vae(std::unique_ptr<IAudioVae>(av), true);
    bool ok = pipeline.prepare(&err);
    check(ok, "prepare (pcm test)");
    if (!ok) std::printf("  prepare err: %s\n", err.c_str());
    PipelineResult res;
    bool ran = pipeline.run("a cat", res, &err);
    check(ran, "run reaches mux with PCM-filled AudioLatent");
    if (!ran) std::printf("  run err: %s\n", err.c_str());
    check(av->decode_calls >= 1, "audio VAE decode called");
    check(rmux->calls == 1, "mux called once");
    check(rmux->seen_pcm != nullptr, "AudioLatent::pcm attached to mux");
    check(rmux->seen_pcm == av->last_out,
          "mux PCM pointer == decode output buffer");
    check(rmux->seen_channels == 2, "pcm_channels = 2");
    check(rmux->seen_samples == 2 * 800, "pcm_samples = latent_t*800 (latent_t=2)");
    // The host-stub PCM buffer is a stack-local vector inside run(); it is
    // valid until mux returns (freed after), so the recording mux copied the
    // pointer — verify the marker via the decode call's output pointer.
    check(av->last_out == rmux->seen_pcm && av->last_out != nullptr,
          "decode output buffer == PCM attached to mux");
    // The host-stub PCM buffer is freed after mux returns; the recording mux
    // captured the decoded first value while the buffer was live.
    check(std::fabs(rmux->first_value - 0.25f) < 1e-6f,
          "PCM content written by decode (observed inside mux)");
    pipeline.release();
}


// ---------------------------------------------------------------------------
// Phase 46 (item 132): RoPE table runtime fill + audio tail / cond rows
// interface + host-visible PCM copy (CPU only, fake runtime, no GPU).
// ---------------------------------------------------------------------------
static void test_p46_rope_tables_uploaded() {
    section("Phase 46: P6DiTBackend RoPE tables built + uploaded (fake runtime)");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    const std::vector<float> inv = test_rope_inv_freq();
    check(b.set_rope_inv_freq(inv.data()), "rope.inv_freq accepted (16 values)");
    check(b.rope_inv_freq_ok(), "rope_inv_freq_ok");
    check(!b.set_rope_inv_freq(nullptr), "null inv_freq rejected");
    b.set_rope_inv_freq(inv.data());
    check(b.probe("fake.safetensors", &err), "probe ok");
    check(b.stage(nullptr, 0, &err), "stage ok");
    const int32_t T = 1, h = 4, w = 4, TL = 3, AT = 2;
    const size_t vn = static_cast<size_t>(T) * (h / 2) * (w / 2) * 96;
    const size_t an = static_cast<size_t>(AT) * 2 * 32;
    std::vector<float> hidden(vn + an, 0.25f), out(vn + an, 0.0f),
        aout(an, 0.0f), text(static_cast<size_t>(TL) * 5376, 0.125f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = vn + an;
    a.out_velocity = out.data(); a.out_velocity_numel = vn + an;
    a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = an;
    a.text_embed = text.data(); a.text_len = TL; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = T; a.latent_h = h; a.latent_w = w; a.audio_t = AT;
    check(b.forward(a, &err), "forward with audio tail + RoPE succeeds");
    // S = text 3 + audio 4 + video 4 = 11; phase 47: the unique-t table is
    // the validated build_t_rows() set {t_v=0.2, t_a=0.4, max(t_v,0.999)=0.999,
    // max(t_a,1.0)=1.0} => M = 4 always (the phase-46 conditional table gave
    // M=2 when no cond segment existed; the Python orchestrator's table is
    // static, so the adapter now matches it exactly).
    check(g_fake.last_S == 11, "S = text_len + audio_rows + video_rows = 11");
    check(g_fake.last_M == 4, "M = 4 unique timesteps (validated build_t_rows)");
    check(std::fabs(g_fake.last_tvals[0] - 0.2f) < 1e-6f &&
              std::fabs(g_fake.last_tvals[1] - 0.4f) < 1e-6f &&
              std::fabs(g_fake.last_tvals[2] - 0.999f) < 1e-6f &&
              std::fabs(g_fake.last_tvals[3] - 1.0f) < 1e-6f,
          "tvals = {t_v, t_a, 0.999, 1.0}");
    check(g_fake.upload_rope_nonnull, "upload got non-null cos/sin tables");
    check(g_fake.last_cos.size() == 11 * 48, "upload cos table [S,48]");
    check(g_fake.last_sin.size() == 11 * 48, "upload sin table [S,48]");
    check(g_fake.ropes == 1, "text_rope called once");
    check(g_fake.last_tcos.size() == 3 * 48, "text_rope cos [text_len,48]");
    // text row values: cos = 1 for t=0 row (position 0 => cos=1, sin=0)
    check(std::fabs(g_fake.last_cos[0] - 1.0f) < 1e-7f,
          "cos row 0 (t=0) = 1 (cosine table)");
    check(std::fabs(g_fake.last_sin[0]) < 1e-7f, "sin row 0 (t=0) = 0");
    // row 1 (t=1): cos[axis=0, j=0] = cos(1*inv_freq[0]) = cos(1)
    check(std::fabs(g_fake.last_cos[48 + 0] - std::cos(1.0f * inv[0])) < 1e-6f,
          "cos row 1 col 0 = cos(1*inv_freq[0])");
    // audio rows (3..6): t = cursor + [0..T-1] = 3,4; w pinned 0/16
    // row 3 axis-0 col-0: cos(3*inv_freq[0]); axis-2 col-0: cos(0*inv)=1
    check(std::fabs(g_fake.last_cos[3 * 48 + 0] - std::cos(3.0f * inv[0])) < 1e-6f,
          "audio row 3 (t=3): axis-0 cos = cos(3*inv_freq[0])");
    check(std::fabs(g_fake.last_cos[3 * 48 + 32] - 1.0f) < 1e-6f,
          "audio row 3 (w=0): axis-2 cos = 1");
    // video rows (7..10) exist and are finite
    bool finite = true;
    for (float v : g_fake.last_cos) if (!std::isfinite(v)) finite = false;
    check(finite, "RoPE tables all finite");
    check(b.last_text_rope_uploaded(), "last_text_rope_uploaded");
    check(b.last_rope_cos().size() == 11 * 48, "diagnostic table kept");
    b.release();

    // Without inv_freq the forward is fail-closed (no silent zero tables).
    g_fake = FakeP6State{};
    P6DiTRuntime rt2 = make_fake_runtime();
    P6DiTBackend b2(&rt2);
    check(b2.probe("fake.safetensors", &err), "probe (no inv_freq)");
    check(b2.stage(nullptr, 0, &err), "stage (no inv_freq)");
    check(!b2.forward(a, &err), "forward without inv_freq fails closed");
    check(err.find("rope.inv_freq") != std::string::npos,
          "error mentions rope.inv_freq");
    check(g_fake.uploads == 0, "no upload without RoPE tables");
    b2.release();
}

static void test_p46_describe_layout_and_audio_tail() {
    section("Phase 46: describe_layout + audio tail/cond rows interface");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    b.probe("fake.safetensors", &err);
    b.stage(nullptr, 0, &err);
    const int32_t T = 1, h = 4, w = 4, TL = 3, AT = 2;
    const size_t vn = static_cast<size_t>(T) * (h / 2) * (w / 2) * 96;
    const size_t an = static_cast<size_t>(AT) * 2 * 32;
    std::vector<float> hidden(vn + an, 0.25f), out(vn + an, 0.0f),
        aout(an, 0.0f), text(static_cast<size_t>(TL) * 5360, 0.125f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = vn + an;
    a.out_velocity = out.data(); a.out_velocity_numel = vn + an;
    a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = an;
    a.text_embed = text.data(); a.text_len = TL; a.hidden_size = 5376;
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = T; a.latent_h = h; a.latent_w = w; a.audio_t = AT;
    P6DiTBackend::LayoutInfo li;
    check(b.describe_layout(a, &li, &err), "describe_layout (video+audio)");
    check(li.video_rows == 4 && li.audio_rows == 4 && li.text_rows == 3,
          "describe_layout rows 4/4/3");
    check(li.seq_len == 11, "describe_layout seq_len 11");
    check(li.M == 4, "describe_layout M = 4 (validated table)");
    check(li.n_segments == 3, "describe_layout implicit 3 segments");
    // feed the layout through forward: audio tail rows are embedded (kind 1)
    // and the audio velocity out is written.
    check(b.forward(a, &err), "forward with audio tail succeeds");
    check(g_fake.n_embed_kinds == 3, "3 embed calls (video, audio, text)");
    bool saw_video = false, saw_audio = false, saw_text = false;
    for (int i = 0; i < g_fake.n_embed_kinds; ++i) {
        if (g_fake.embed_kinds[i] == 0) saw_video = true;
        if (g_fake.embed_kinds[i] == 1) saw_audio = true;
        if (g_fake.embed_kinds[i] == 2) saw_text = true;
    }
    check(saw_video && saw_audio && saw_text, "embed kinds 0/1/2 all called");
    check(g_fake.last_nv == 4 && g_fake.last_na == 4, "forward video 4 + audio 4 rows");
    check(aout[0] == -7.0f, "audio velocity out = -audio row value");
    check(g_fake.last_aud_rows.size() == 4 && g_fake.last_aud_rows[0] == TL,
          "audio row indices start at text_len");
    check(g_fake.last_vid_rows.size() == 4 &&
              g_fake.last_vid_rows[0] == TL + AT * 2,
          "video row indices start at text_len+audio_rows");

    // audio_t consistency check: a mismatch with the tail is rejected.
    {
        DiTForwardArgs bad = a;
        bad.audio_t = AT + 1;
        check(!b.forward(bad, &err), "audio_t inconsistent with audio tail rejected");
    }
    // odd audio tail (not 2*T) rejected
    {
        DiTForwardArgs bad = a;
        bad.hidden_numel = vn + 3 * 32;
        check(!b.forward(bad, &err), "odd audio tail rejected");
    }
    b.release();
}

static void test_p46_cond_rows_layout() {
    section("Phase 46: P6DiTBackend cond rows (CondVideo + RefAudio segments)");
    g_fake = FakeP6State{};
    P6DiTRuntime rt = make_fake_runtime();
    P6DiTBackend b(&rt);
    std::string err;
    set_test_inv_freq(b);
    b.probe("fake.safetensors", &err);
    b.stage(nullptr, 0, &err);
    // Layout: text(3) | cond video block (1 latent frame x (4/2)*(4/2)=4 rows) |
    //         cond audio ref (2*T=4 rows, T=2) | audio(4 rows) | video(4 rows)
    const int32_t T = 1, h = 4, w = 4, TL = 3, AT = 2;
    const size_t vn = static_cast<size_t>(T) * (h / 2) * (w / 2) * 96;   // 4 rows
    const size_t an = static_cast<size_t>(AT) * 2 * 32;                  // 4 rows
    const int32_t cond_video_rows = 4;     // one CondVideo latent block (same geometry)
    const int32_t cond_audio_rows = 4;     // RefAudio 2*T rows (T=2)
    std::vector<float> hidden(vn + an, 0.25f), out(vn + an, 0.0f),
        aout(an, 0.0f), text(static_cast<size_t>(TL) * 5376, 0.125f);
    std::vector<float> cond_v(static_cast<size_t>(cond_video_rows) * 96, 0.5f);
    std::vector<float> cond_a(static_cast<size_t>(cond_audio_rows) * 32, 0.75f);
    DiTForwardArgs a;
    a.hidden = hidden.data(); a.hidden_numel = vn + an;
    a.out_velocity = out.data(); a.out_velocity_numel = vn + an;
    a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = an;
    a.text_embed = text.data(); a.text_len = TL; a.hidden_size = 5376;
    a.cond_video = cond_v.data(); a.cond_video_numel = cond_v.size();
    a.cond_audio = cond_a.data(); a.cond_audio_numel = cond_a.size();
    a.sigma_v = 0.8f; a.sigma_a = 0.6f; a.t_v = 0.2f; a.t_a = 0.4f;
    a.latent_t = T; a.latent_h = h; a.latent_w = w; a.audio_t = AT;
    // segment table: text | CondVideo | RefAudio | audio | video
    H3SegmentDesc segs[5];
    segs[0] = {0, TL, static_cast<int32_t>(H3SegmentKind::Text), 0};
    segs[1] = {TL, TL + cond_video_rows,
               static_cast<int32_t>(H3SegmentKind::CondVideo), 0};
    segs[2] = {TL + cond_video_rows, TL + cond_video_rows + cond_audio_rows,
               static_cast<int32_t>(H3SegmentKind::RefAudio), 0};
    segs[3] = {TL + cond_video_rows + cond_audio_rows,
               TL + cond_video_rows + cond_audio_rows + static_cast<int32_t>(an / 32),
               static_cast<int32_t>(H3SegmentKind::Audio), 0};
    segs[4] = {TL + cond_video_rows + cond_audio_rows + static_cast<int32_t>(an / 32),
               TL + cond_video_rows + cond_audio_rows + static_cast<int32_t>(an / 32) + 4,
               static_cast<int32_t>(H3SegmentKind::Video), 0};
    a.segments = segs; a.n_segments = 5;
    P6DiTBackend::LayoutInfo li;
    check(b.describe_layout(a, &li, &err), "describe_layout (cond rows)");
    check(li.cond_video_rows == 4 && li.cond_audio_rows == 4,
          "describe_layout cond rows 4 + 4");
    check(li.seq_len == 3 + 4 + 4 + 4 + 4, "describe_layout S = 19");
    check(li.M == 4, "describe_layout M = 4 (t_v, t_a, cond 0.999/1.0 labels)");
    check(b.forward(a, &err), "forward with cond rows succeeds");
    check(g_fake.last_S == 19, "reset S = 19 (text+cond+audio+video)");
    check(g_fake.last_M == 4, "reset M = 4 unique timesteps");
    // embed kinds: video 0, cond_video 0, cond_audio 1, audio 1, text 2 => 5
    check(g_fake.embeds == 5, "5 embed calls (video, cond_video, audio, cond_audio, text)");
    check(g_fake.last_nv == 4 && g_fake.last_na == 4, "target rows still 4 / 4");
    // segment triples include the cond rows at their t labels
    // text (0,3,tag1*t_row) then cond video (3,7) tag 0 with label 0.999
    check(g_fake.last_triples.size() == 15, "5 segment triples uploaded");
    check(g_fake.last_triples[3] == TL && g_fake.last_triples[4] == TL + 4,
          "cond video segment rows 3..7");
    check(g_fake.last_triples[5] % 3 == 0, "cond video tag 0 (video modality)");
    check(g_fake.last_triples[6] == TL + 4 && g_fake.last_triples[7] == TL + 8,
          "ref audio segment rows 7..11");
    check(g_fake.last_triples[8] % 3 == 2, "ref audio tag 2 (audio modality)");
    // M=4 tvals contain the cond labels max(t_v,0.999) and max(t_a,1.0)
    bool has_999 = false, has_1 = false;
    for (float v : g_fake.last_tvals) {
        if (std::fabs(v - 0.999f) < 1e-6f) has_999 = true;
        if (std::fabs(v - 1.0f) < 1e-6f) has_1 = true;
    }
    check(has_999, "tvals contain cond video label 0.999");
    check(has_1, "tvals contain cond audio label 1.0");
    // missing cond latent => fail closed
    {
        DiTForwardArgs bad = a;
        bad.cond_video = nullptr;
        check(!b.forward(bad, &err), "CondVideo rows without cond_video rejected");
    }
    // segment table not covering all rows => fail closed
    {
        DiTForwardArgs bad = a;
        bad.n_segments = 4;
        check(!b.forward(bad, &err), "segments not covering S rejected");
    }
    b.release();
}

static void test_p46_pcm_host_visible_copy() {
    section("Phase 46: host-visible PCM allocator + device->host PCM copy");
    // 1) SyclStageHostBufferAllocator: host stub (no queue) allocates host
    //    memory; queue-bound uses malloc_host (host stub => malloc).
    {
        SyclStageHostBufferAllocator a(nullptr);
        std::string err;
        void* p = a.alloc("stage_d_pcm_host", 256, &err);
        check(p != nullptr, "host-visible allocator returns a buffer (no queue)");
        check(a.host_visible(), "host-visible flag");
        static_cast<float*>(p)[0] = 0.5f;
        check(static_cast<float*>(p)[0] == 0.5f, "buffer is host readable");
        a.free(p);
        a.free(nullptr);  // no-op
        check(true, "free(nullptr) is a no-op");
    }
    {
        // queue-bound host-visible allocator (host stub queue => malloc path)
        sycl::queue q;
        SyclStageHostBufferAllocator a(&q);
        std::string err;
        void* p = a.alloc("stage_d_pcm_host", 128, &err);
        check(p != nullptr, "queue-bound host-visible allocator works (host stub)");
        a.free(p);
    }
    // 2) pcm_copy_device_to_host: no-queue (host) overload copies the values
    {
        std::vector<float> dev = {0.1f, -0.2f, 0.3f, 0.4f};
        std::vector<float> host(4, 0.0f);
        std::string err;
        check(pcm_copy_device_to_host(dev.data(), host.data(), 4, &err),
              "pcm_copy_device_to_host (no queue) ok");
        check(host == dev, "PCM copied exactly (host stub)");
        check(!pcm_copy_device_to_host(nullptr, host.data(), 4, &err),
              "null device PCM rejected");
        check(err.find("null") != std::string::npos, "null PCM error message");
        check(pcm_copy_device_to_host(dev.data(), host.data(), 0, &err),
              "zero samples is a no-op success");
    }
    // 3) queue overload on the host stub queue => sycl_compat memcpy path
    {
        sycl::queue q;
        std::vector<float> dev = {1.0f, 2.0f, 3.0f};
        std::vector<float> host(3, -1.0f);
        std::string err;
        check(pcm_copy_device_to_host(&q, dev.data(), host.data(), 3, &err),
              "pcm_copy_device_to_host(queue) ok");
        check(host == dev, "PCM copied via queue memcpy");
    }
    // 4) pipeline Stage D with a caller allocator on the host path: the muxer
    //    sees host-visible PCM (pcm pointer is host memory), the decode output
    //    is the host vector (no queue => phase45 behaviour).
    {
        class RecMux : public IMux {
        public:
            bool mux(const Pixels&, const AudioLatent& audio, const std::string&,
                     std::string*) override {
                ++calls;
                if (audio.pcm) first_value = audio.pcm[0];
                seen_channels = audio.pcm_channels;
                seen_samples = audio.pcm_samples;
                host_visible = true;
                return true;
            }
            int calls = 0;
            int32_t seen_channels = 0, seen_samples = 0;
            float first_value = -1.0f;
            bool host_visible = false;
        };
        class WriteAudioVae2 : public IAudioVae {
        public:
            bool probe(const std::string&, std::string*) override { return true; }
            size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 1024; }
            bool stage(void*, size_t, std::string*) override { return true; }
            bool encode(const float*, int32_t, float*, int32_t&, int32_t&, int32_t&,
                        std::string*) override { return false; }
            bool decode(const float* latent, int32_t, int32_t ch, int32_t frames,
                        float* out_pcm, std::string*) override {
                if (!out_pcm) return true;
                for (int32_t i = 0; i < ch * frames * 800; ++i) out_pcm[i] = 0.75f;
                return true;
            }
            bool is_staged() const override { return true; }
            void release() override {}
        };
        class OkV2 : public IVideoVae {
        public:
            bool probe(const std::string&, std::string*) override { return true; }
            size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 1024; }
            bool stage(void*, size_t, std::string*) override { return true; }
            bool encode(const float*, int32_t, int32_t, int32_t, float*, int32_t&,
                        int32_t&, int32_t&, int32_t&, std::string*) override { return false; }
            bool decode(const float*, int32_t, int32_t, int32_t, float* out,
                        std::string*) override {
                if (out) for (int i = 0; i < 64; ++i) out[i] = 0.5f;
                return true;
            }
            bool is_staged() const override { return true; }
            void release() override {}
        };
        Pipeline pipeline;
        PipelineConfig cfg;
        cfg.width = 64; cfg.height = 64; cfg.length = 8;
        cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
        cfg.out_path = "/tmp/p46_pcm_test.mp4";
        std::string err;
        check(pipeline.configure(cfg, &err), "configure (pcm46 test)");
        pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
        pipeline.set_sampler(make_host_sampler(), true);
        auto* rmux = new RecMux();
        pipeline.set_mux(std::unique_ptr<IMux>(rmux), true);
        pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
        static std::unique_ptr<CpuReferenceDiTBackend> kept2;
        CpuReferenceDiTBackend::Config cb; cb.require_probe = false;
        kept2 = std::make_unique<CpuReferenceDiTBackend>(cb);
        auto ad = std::make_unique<RealDiTAdapter>();
        ad->set_backend(kept2.get());
        pipeline.set_dit(std::move(ad), true);
        pipeline.set_video_vae(std::make_unique<OkV2>(), true);
        pipeline.set_audio_vae(std::make_unique<WriteAudioVae2>(), true);
        check(pipeline.prepare(&err), "prepare (pcm46 test)");
        PipelineResult res;
        const bool ran = pipeline.run("a cat", res, &err);
        check(ran, "run reaches mux (pcm46 test)");
        if (!ran) std::printf("  run err: %s\n", err.c_str());
        check(rmux->calls == 1, "mux called once (pcm46)");
        check(rmux->seen_channels == 2 && rmux->seen_samples == 2 * 800,
              "PCM channels 2 / samples latent_t*800");
        check(std::fabs(rmux->first_value - 0.75f) < 1e-6f,
              "PCM content observed by mux = 0.75");
        pipeline.release();
    }
}


// ---------------------------------------------------------------------------
// Phase 47 (item 134) tests
// ---------------------------------------------------------------------------
// 1) cond rows parity: P6DiTBackend RoPE position grid + cos/sin tables +
//    unique-t mod table vs the validated xpu/phase6/p6_layout.py reference
//    (torch CPU, owner venv read-only; data generated by gen_cond_ref.py).
static void test_p47_cond_rows_parity() {
    section("Phase 47: cond rows parity vs p6_layout.py (kf + refs)");
    // inv_freq matching the generator (1/10000^(i/16) f32)
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) inv[i] = 1.0f / std::pow(10000.0f, float(i) / 16.0f);
    for (int ci = 0; ci < p47_cond_ref::kNCases; ++ci) {
        const auto& c = p47_cond_ref::kCases[ci];
        const int32_t TL = c.text_len, lt = c.lt, lh = c.lh, lw = c.lw, at = c.at;
        const int32_t frame_rows = (lh / 2) * (lw / 2);
        const int32_t video_rows = lt * frame_rows;
        const int32_t audio_rows = 2 * at;
        DiTForwardArgs a;
        a.text_len = TL; a.latent_t = lt; a.latent_h = lh; a.latent_w = lw;
        a.audio_t = at;
        // t values matching the reference build_t_rows(sigma_v=0.8, shift
        // 12/3): t_v = 1 - sigma_v = 0.2, t_a = 1 - time_shift_sigma(...) =
        // 0.5 (time_shift_sigma(0.8,12,3) = 0.5).
        a.sigma_v = 0.8f; a.t_v = 0.2f; a.t_a = 0.5f;
        std::vector<H3SegmentDesc> segs;
        segs.push_back({0, TL, static_cast<int32_t>(H3SegmentKind::Text), 0});
        int32_t cur = TL;
        if (std::string(c.kind) == "kf") {
            // CondVideo keyframe block: 1 latent frame block at sub_index kf
            const int32_t rows = frame_rows;
            H3SegmentDesc s;
            s.start = cur; s.stop = cur + rows;
            s.kind_code = static_cast<int32_t>(H3SegmentKind::CondVideo);
            // sub_index: the keyframe resolved_frame_index (0 or 2)
            s.sub_index = (ci == 1) ? 2 : 0;
            segs.push_back(s);
            cur += rows;
        } else {
            // refs (validated p6_layout refs kinds): ref_img (target frame
            // block, 4 rows) -> RefImage; ref_audio (T=2) -> RefAudio (4
            // rows); ref video vt=1 rt=1 -> RefVideo: its 2 ref audio rows
            // (sub_index = rt) followed by 1 video frame block (4 rows) ->
            // 6 rows.  Phases 48: the validated refs cursor rule is now
            // implemented (p6_rope_build: RefImage +1, RefAudio +rt,
            // RefVideo +max(rt, t_spans)).
            auto push = [&](int32_t n, H3SegmentKind k, int32_t sub) {
                H3SegmentDesc s; s.start = cur; s.stop = cur + n;
                s.kind_code = static_cast<int32_t>(k); s.sub_index = sub;
                segs.push_back(s); cur += n;
            };
            push(4, H3SegmentKind::RefImage, 0);
            push(4, H3SegmentKind::RefAudio, 0);
            push(6, H3SegmentKind::RefVideo, 1);   // 2 audio rows + 4 video rows
        }
        // target audio / video
        segs.push_back({cur, cur + audio_rows, static_cast<int32_t>(H3SegmentKind::Audio), 0});
        cur += audio_rows;
        segs.push_back({cur, cur + video_rows, static_cast<int32_t>(H3SegmentKind::Video), 0});
        cur += video_rows;
        a.segments = segs.data();
        a.n_segments = static_cast<int32_t>(segs.size());
        a.hidden_numel = static_cast<size_t>(video_rows) * 96 + static_cast<size_t>(audio_rows) * 32;
        a.hidden_size = 5376;
        std::string err;
        P6DiTBackend b;
        P6DiTBackend::LayoutInfo li;
        // describe_layout validates the segments; cmp rows/S/M
        (void)inv;
        // --- positions + cos/sin via p6_rope_positions_segments ---
        P6RoPEPlan plan;
        const bool okp = p6_rope_positions_segments(a, at, &plan, &err);
        check(okp, (std::string("cond parity [") + c.name + "]: positions built").c_str());
        if (okp) {
            const int32_t rows = c.rows;
            check(plan.rows == rows, (std::string("cond parity [") + c.name + "]: rows == reference").c_str());
            const bool kf = std::string(c.kind) == "kf";
            double maxpos = 0.0;
            for (size_t i = 0; i < std::min<size_t>(plan.positions.size(), size_t(rows) * 3); ++i)
                maxpos = std::fmax(maxpos, std::fabs(plan.positions[i] - c.pos[i]));
            char buf[160];
            // Phase 48: the validated refs cursor rules are implemented
            // (ref_img/ref_audio/ref_video blocks advance the cursor; the
            // keyframe CondVideo sub_index rule stays); the refs case is now
            // checked to the same tolerance as kf.
            std::snprintf(buf, sizeof(buf), "cond parity [%s]: positions maxabs <= 1e-6 (got %.3e)", c.name, maxpos);
            check(maxpos <= 1e-6, buf);
            std::vector<float> cf, sf;
            const bool okc = p6_rope_cos_sin(plan.positions, plan.rows, inv.data(), &cf, &sf, &err);
            check(okc, (std::string("cond parity [") + c.name + "]: cos/sin built").c_str());
            if (okc) {
                double mxc = 0.0, mxs = 0.0;
                for (size_t i = 0; i < cf.size() && i < size_t(rows) * 48; ++i) {
                    mxc = std::fmax(mxc, std::fabs(double(cf[i]) - double(c.cos[i])));
                    mxs = std::fmax(mxs, std::fabs(double(sf[i]) - double(c.sin[i])));
                }
                char b1[160];
                std::snprintf(b1, sizeof(b1), "cond parity [%s]: cos maxabs <= 1e-5 (got %.3e)", c.name, mxc);
                check(mxc <= 1e-5, b1);
                std::snprintf(b1, sizeof(b1), "cond parity [%s]: sin maxabs <= 1e-5 (got %.3e)", c.name, mxs);
                check(mxs <= 1e-5, b1);
            }
            std::vector<float> tcf, tsf;
            const bool okt = p6_rope_cos_sin(plan.text_positions, plan.text_rows, inv.data(), &tcf, &tsf, &err);
            check(okt, (std::string("cond parity [") + c.name + "]: text cos/sin built").c_str());
            if (okt) {
                double mxc = 0.0;
                for (size_t i = 0; i < tcf.size() && i < size_t(TL) * 48; ++i)
                    mxc = std::fmax(mxc, std::fabs(double(tcf[i]) - double(c.tcos[i])));
                char b1[160];
                std::snprintf(b1, sizeof(b1), "cond parity [%s]: text cos maxabs <= 1e-5 (got %.3e)", c.name, mxc);
                check(mxc <= 1e-5, b1);
            }
        }
        // --- unique-t table + mod segments via p6_make_mod_table (fake runtime) ---
        // The table is observable through p6_upload's seg/tvals arguments: use
        // the fake runtime with the cond rows and inspect last_triples /
        // last_tvals after forward (the forward is valid on the fake runtime).
        g_fake = FakeP6State{};
        P6DiTRuntime rt = make_fake_runtime();
        P6DiTBackend fb(&rt);
        set_test_inv_freq(fb);
        fb.probe("fake.safetensors", &err);
        fb.stage(nullptr, 0, &err);
        std::vector<float> hidden(a.hidden_numel, 0.25f), out(a.hidden_numel, 0.0f),
            aout(size_t(audio_rows) * 32, 0.0f), text(size_t(TL) * 5376, 0.125f);
        // cond latents sized from the cond segments (CondVideo / RefImage /
        // RefVideo video rows*96; RefAudio rows*32 each; a RefVideo segment
        // = its ref audio rows (2*sub_index) + video rows), matching the
        // backend's validation.
        size_t cond_v_rows = 0, cond_a_rows = 0;
        for (const auto& sd : segs) {
            const auto k = static_cast<H3SegmentKind>(sd.kind_code);
            const int32_t n = sd.stop - sd.start;
            if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefImage) {
                cond_v_rows += n;
            } else if (k == H3SegmentKind::RefVideo) {
                const int32_t rt = sd.sub_index > 0 ? sd.sub_index : 0;
                cond_a_rows += rt * 2;
                cond_v_rows += n - rt * 2;
            } else if (k == H3SegmentKind::RefAudio) {
                cond_a_rows += n;
            }
        }
        std::vector<float> cond_v(cond_v_rows * 96, 0.5f);
        std::vector<float> cond_a(cond_a_rows * 32, 0.75f);
        a.hidden = hidden.data();
        a.out_velocity = out.data(); a.out_velocity_numel = a.hidden_numel;
        a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = aout.size();
        a.text_embed = text.data();
        a.cond_video = cond_v.data(); a.cond_video_numel = cond_v.size();
        a.cond_audio = cond_a.data(); a.cond_audio_numel = cond_a.size();
        const bool okf = fb.forward(a, &err);
        check(okf, (std::string("cond parity [") + c.name + "]: fake-runtime forward ok").c_str());
        if (okf) {
            check(g_fake.last_S == c.rows, (std::string("cond parity [") + c.name + "]: S == reference").c_str());
            // unique_t: reference has n_t labels; our table is the rounded set
            const int32_t n_t = c.n_t;
            check(g_fake.last_M == n_t, (std::string("cond parity [") + c.name + "]: M == reference unique_t count").c_str());
            double mt = 0.0;
            for (int i = 0; i < g_fake.last_M && i < n_t; ++i)
                mt = std::fmax(mt, std::fabs(double(g_fake.last_tvals[i]) - c.unique_t[i]));
            char b1[160];
            std::snprintf(b1, sizeof(b1), "cond parity [%s]: tvals match unique_t (maxabs %.3e)", c.name, mt);
            check(mt <= 1e-6, b1);
            // mod segments: compare the triples to the reference mod_segments.
            // Reference segments use names: text/cond/audio/video/ref_img/
            // ref_audio.  Our triples are in the same row order (we built the
            // same partition), so compare (a,b,mod_row).
            bool same = g_fake.last_triples.size() == size_t(c.n_mod) * 3;
            double mtri = 0.0;
            if (same) {
                for (int i = 0; i < c.n_mod * 3; ++i)
                    mtri = std::fmax(mtri, std::fabs(double(g_fake.last_triples[i]) - double(c.mod_segments[i])));
            }
            std::snprintf(b1, sizeof(b1), "cond parity [%s]: mod segments match reference (n=%d)", c.name, c.n_mod);
            check(same && mtri == 0.0, b1);
        }
        (void)li;
        fb.release();
    }
    // reference layout naming for debugging: the case names/geometry
    check(p47_cond_ref::kNCases == 3, "3 cond reference cases loaded (kf0, kf2, refs)");
}

// ---------------------------------------------------------------------------
// Phase 48 (item 136) tests: validated refs cursor rules + extra cond cases.
// Builds the segment tables for the extended p6_layout reference (p48_cond_ref_
// data.hpp: kf_audio, refs2, refs3, kf_audio_only) and checks positions /
// cos/sin / rows / S / M / tvals / mod segments against the torch CPU
// reference.  Also checks the pipeline cond-row segment construction for a
// refs-style layout (RefImage / RefVideo / RefAudio) and the keyframe + audio.
// ---------------------------------------------------------------------------
static void test_p48_cond_rows_parity_ext() {
    section("Phase 48: refs cursor / kf audio cond rows parity vs p6_layout.py");
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) inv[i] = 1.0f / std::pow(10000.0f, float(i) / 16.0f);
    for (int ci = 0; ci < p48_cond_ref::kNCases; ++ci) {
        const auto& c = p48_cond_ref::kCases[ci];
        const int32_t TL = c.text_len, lt = c.lt, lh = c.lh, lw = c.lw, at = c.at;
        const int32_t frame_rows = (lh / 2) * (lw / 2);
        const int32_t video_rows = lt * frame_rows;
        const int32_t audio_rows = 2 * at;
        DiTForwardArgs a;
        a.text_len = TL; a.latent_t = lt; a.latent_h = lh; a.latent_w = lw;
        a.audio_t = at;
        a.sigma_v = 0.8f; a.t_v = 0.2f; a.t_a = 0.5f;
        std::vector<H3SegmentDesc> segs;
        segs.push_back({0, TL, static_cast<int32_t>(H3SegmentKind::Text), 0});
        int32_t cur = TL;
        auto push = [&](int32_t n, H3SegmentKind k, int32_t sub) {
            H3SegmentDesc sd; sd.start = cur; sd.stop = cur + n;
            sd.kind_code = static_cast<int32_t>(k); sd.sub_index = sub;
            segs.push_back(sd); cur += n;
        };
        if (std::string(c.kind) == "kf") {
            // keyframe cond blocks (validated p6_layout names: cond for the
            // video block, cond_audio for the audio block): CondVideo /
            // CondAudio with sub_index = resolved frame index.
            if (std::string(c.seg_kinds).find("cond,") != std::string::npos)
                push(frame_rows, H3SegmentKind::CondVideo, c.kf_index);
            if (c.kf_audio_t > 0)
                push(c.kf_audio_t * 2, H3SegmentKind::CondAudio, c.kf_index);
        } else {
            for (int r = 0; r < c.n_refs; ++r) {
                const int32_t rk = c.ref_kind[r];
                if (rk == 6) {        // RefImage: one frame block
                    push(frame_rows, H3SegmentKind::RefImage, 0);
                } else if (rk == 5) { // RefVideo: audio rows (2*rt) + video rows
                    const int32_t rt = c.ref_rt[r], vt = c.ref_vt[r];
                    push(rt * 2 + vt * frame_rows, H3SegmentKind::RefVideo, rt);
                } else if (rk == 2) { // RefAudio: 2*rt rows
                    push(c.ref_rt[r] * 2, H3SegmentKind::RefAudio, 0);
                }
            }
        }
        segs.push_back({cur, cur + audio_rows, static_cast<int32_t>(H3SegmentKind::Audio), 0});
        cur += audio_rows;
        segs.push_back({cur, cur + video_rows, static_cast<int32_t>(H3SegmentKind::Video), 0});
        cur += video_rows;
        a.segments = segs.data();
        a.n_segments = static_cast<int32_t>(segs.size());
        a.hidden_numel = static_cast<size_t>(video_rows) * 96 + static_cast<size_t>(audio_rows) * 32;
        a.hidden_size = 5376;
        std::string err;
        P6RoPEPlan plan;
        const bool okp = p6_rope_positions_segments(a, at, &plan, &err);
        check(okp, (std::string("p48 parity [") + c.name + "]: positions built").c_str());
        if (!okp) { std::printf("  ERR %s\n", err.c_str()); continue; }
        check(plan.rows == c.rows, (std::string("p48 parity [") + c.name + "]: rows == reference").c_str());
        double maxpos = 0.0;
        for (size_t i = 0; i < std::min<size_t>(plan.positions.size(), size_t(c.rows) * 3); ++i)
            maxpos = std::fmax(maxpos, std::fabs(plan.positions[i] - c.pos[i]));
        char buf[160];
        std::snprintf(buf, sizeof(buf), "p48 parity [%s]: positions maxabs <= 1e-6 (got %.3e)", c.name, maxpos);
        check(maxpos <= 1e-6, buf);
        std::vector<float> cf, sf;
        const bool okc = p6_rope_cos_sin(plan.positions, plan.rows, inv.data(), &cf, &sf, &err);
        check(okc, (std::string("p48 parity [") + c.name + "]: cos/sin built").c_str());
        if (okc) {
            double mxc = 0.0, mxs = 0.0;
            for (size_t i = 0; i < cf.size() && i < size_t(c.rows) * 48; ++i) {
                mxc = std::fmax(mxc, std::fabs(double(cf[i]) - double(c.cos[i])));
                mxs = std::fmax(mxs, std::fabs(double(sf[i]) - double(c.sin[i])));
            }
            std::snprintf(buf, sizeof(buf), "p48 parity [%s]: cos maxabs <= 1e-5 (got %.3e)", c.name, mxc);
            check(mxc <= 1e-5, buf);
            std::snprintf(buf, sizeof(buf), "p48 parity [%s]: sin maxabs <= 1e-5 (got %.3e)", c.name, mxs);
            check(mxs <= 1e-5, buf);
        }
        std::vector<float> tcf, tsf;
        const bool okt = p6_rope_cos_sin(plan.text_positions, plan.text_rows, inv.data(), &tcf, &tsf, &err);
        check(okt, (std::string("p48 parity [") + c.name + "]: text cos/sin built").c_str());
        if (okt) {
            double mxc = 0.0;
            for (size_t i = 0; i < tcf.size() && i < size_t(TL) * 48; ++i)
                mxc = std::fmax(mxc, std::fabs(double(tcf[i]) - double(c.tcos[i])));
            std::snprintf(buf, sizeof(buf), "p48 parity [%s]: text cos maxabs <= 1e-5 (got %.3e)", c.name, mxc);
            check(mxc <= 1e-5, buf);
        }
        // unique-t table + mod segments via the fake runtime (p6_make_mod_table)
        g_fake = FakeP6State{};
        P6DiTRuntime rt = make_fake_runtime();
        P6DiTBackend fb(&rt);
        set_test_inv_freq(fb);
        fb.probe("fake.safetensors", &err);
        fb.stage(nullptr, 0, &err);
        size_t cond_v_rows = 0, cond_a_rows = 0;
        for (const auto& sd : segs) {
            const auto k = static_cast<H3SegmentKind>(sd.kind_code);
            const int32_t n = sd.stop - sd.start;
            if (k == H3SegmentKind::CondVideo || k == H3SegmentKind::RefImage) {
                cond_v_rows += n;
            } else if (k == H3SegmentKind::RefVideo) {
                const int32_t rt_a = sd.sub_index > 0 ? sd.sub_index : 0;
                cond_a_rows += rt_a * 2;
                cond_v_rows += n - rt_a * 2;
            } else if (k == H3SegmentKind::RefAudio ||
                       k == H3SegmentKind::CondAudio) {
                cond_a_rows += n;
            }
        }
        std::vector<float> cond_v(cond_v_rows * 96, 0.5f);
        std::vector<float> cond_a(cond_a_rows * 32, 0.75f);
        std::vector<float> hidden(a.hidden_numel, 0.25f), out(a.hidden_numel, 0.0f),
            aout(size_t(audio_rows) * 32, 0.0f), text(size_t(TL) * 5376, 0.125f);
        a.hidden = hidden.data();
        a.out_velocity = out.data(); a.out_velocity_numel = a.hidden_numel;
        a.out_audio_velocity = aout.data(); a.out_audio_velocity_numel = aout.size();
        a.text_embed = text.data();
        a.cond_video = cond_v.data(); a.cond_video_numel = cond_v.size();
        a.cond_audio = cond_a.data(); a.cond_audio_numel = cond_a.size();
        const bool okf = fb.forward(a, &err);
        check(okf, (std::string("p48 parity [") + c.name + "]: fake-runtime forward ok").c_str());
        if (!okf) { std::printf("  ERR %s\n", err.c_str()); fb.release(); continue; }
        check(g_fake.last_S == c.rows, (std::string("p48 parity [") + c.name + "]: S == reference").c_str());
        check(g_fake.last_M == c.n_t, (std::string("p48 parity [") + c.name + "]: M == reference unique_t count").c_str());
        double mt = 0.0;
        for (int i = 0; i < g_fake.last_M && i < c.n_t; ++i)
            mt = std::fmax(mt, std::fabs(double(g_fake.last_tvals[i]) - c.unique_t[i]));
        std::snprintf(buf, sizeof(buf), "p48 parity [%s]: tvals match unique_t (maxabs %.3e)", c.name, mt);
        check(mt <= 1e-6, buf);
        bool same = g_fake.last_triples.size() == size_t(c.n_mod) * 3;
        double mtri = 0.0;
        if (same) {
            for (int i = 0; i < c.n_mod * 3; ++i)
                mtri = std::fmax(mtri, std::fabs(double(g_fake.last_triples[i]) - double(c.mod_segments[i])));
        }
        std::snprintf(buf, sizeof(buf), "p48 parity [%s]: mod segments match reference (n=%d)", c.name, c.n_mod);
        check(same && mtri == 0.0, buf);
        fb.release();
    }
}

// 2) Stage transitions: TE -> DiT -> VAE never resident together; the host
//    path records the transitions and releases the stage buffers; measured plan
//    numbers come from module plan_device_bytes().
static void test_p47_stage_transitions_and_plan() {
    section("Phase 47: stage transitions (TE->DiT->VAE) + measured plan");
    // Build a pipeline with fake modules reporting measured plans and record
    // the staging order.  Use the real Pipeline with host-stub queue (no q):
    // the module stubs' plans are 0 -> the pipeline synthetic 64 MiB; with the
    // r32 FakeTE (12 MiB) and a RecordingBackend (8 MiB) we have real numbers.
    Pipeline pipeline;
    PipelineConfig cfg;
    cfg.width = 64; cfg.height = 64; cfg.length = 8;
    cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
    cfg.out_path = "/tmp/p47_stage_test.mp4";
    std::string err;
    check(pipeline.configure(cfg, &err), "configure (p47 stage)");
    pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
    pipeline.set_sampler(make_host_sampler(), true);
    pipeline.set_mux(std::make_unique<HostMux>(), true);
    pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
    static std::unique_ptr<CpuReferenceDiTBackend> kept;
    CpuReferenceDiTBackend::Config cb; cb.require_probe = false;
    kept = std::make_unique<CpuReferenceDiTBackend>(cb);
    auto ad = std::make_unique<RealDiTAdapter>();
    ad->set_backend(kept.get());
    pipeline.set_dit(std::move(ad), true);
    pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
    pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);
    bool ok = pipeline.prepare(&err);
    check(ok, "prepare (p47 stage)");
    if (!ok) { std::printf("  prepare err: %s\n", err.c_str()); return; }
    const auto sp = pipeline.stage_plan_summary();
    check(sp.fits, "stage plan fits the budget");
    check(sp.te_bytes == 12ull * MiB, "measured TE plan from module plan_device_bytes (12 MiB fake)");
    check(sp.dit_bytes > 0, "measured DiT plan > 0");
    check(sp.n_stages >= 3, "stage plan has >= 3 stages (A, B1, D)");
    check(!pipeline.te_stage_resident(), "TE stage buffer released after prepare (TE stage exit)");
    check(!pipeline.dit_stage_resident(), "DiT stage not resident before run");
    // The transition log records the TE load/enter/finish.
    const std::string log = pipeline.stage_transition_log();
    check(log.find("stage_a_encode") != std::string::npos, "transition log has stage_a_encode");
    check(log.find("stage_a_encode 1->2") != std::string::npos ||
          log.find("stage_a_encode 0->1") != std::string::npos,
          "transition log records TE load/enter");
    check(log.find("stage_a_encode 2->3") != std::string::npos,
          "transition log records TE finish (buffer freed)");
    // run: the host-stub path reaches the VAE "needs B70/SYCL".
    PipelineResult res;
    bool ran = pipeline.run("a cat", res, &err);
    check(ran || err.find("needs B70/SYCL") != std::string::npos,
          "run reaches the device boundary (host stubs)");
    pipeline.release();
    check(!pipeline.is_prepared(), "released");
}


// 3) Pipeline-level Ref2VA cond wiring + Stage D output dump path: the
//    pipeline passes the CondVideo/RefAudio segments + cond latents to the DiT
//    (RecordingBackend sees them), and the Stage D decoded video/audio outputs
//    are captured in last_outputs() and written to the dump paths.
static void test_p47_pipeline_cond_and_outputs() {
    section("Phase 47: pipeline cond rows wiring + Stage D outputs / dump");
    // --- cond wiring: RecordingBackend records the DiT args ---
    {
        Pipeline pipeline;
        PipelineConfig cfg;
        cfg.width = 64; cfg.height = 64; cfg.length = 8;
        cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
        cfg.out_path = "/tmp/p47_cond_test.mp4";
        // cond latents: CondVideo one 1-frame block (24*1*4*4 = 384 floats:
        // latent_t=2 (length 8 / 4), latent_h=4, latent_w=4 for 64x64 -> cond
        // block T=1: 24*1*4*4 = 384), RefAudio [32,2,T=2] = 128 floats.
        std::vector<float> cv(24 * 1 * 4 * 4, 0.5f), ca(32 * 2 * 2, 0.25f);
        cfg.cond_video_latent = cv.data(); cfg.cond_video_numel = cv.size();
        cfg.cond_video_t = 1; cfg.cond_video_h = 4; cfg.cond_video_w = 4;
        cfg.cond_audio_latent = ca.data(); cfg.cond_audio_numel = ca.size();
        cfg.cond_audio_t = 2;
        std::string err;
        check(pipeline.configure(cfg, &err), "configure (cond rows)");
        pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
        pipeline.set_sampler(make_host_sampler(), true);
        pipeline.set_mux(std::make_unique<HostMux>(), true);
        pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
        static std::unique_ptr<RecordingBackend> kept_rb;
        kept_rb = std::make_unique<RecordingBackend>(0.01f);
        auto ad = std::make_unique<RealDiTAdapter>();
        ad->set_backend(kept_rb.get());
        pipeline.set_dit(std::move(ad), true);
        pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
        pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);
        bool ok = pipeline.prepare(&err);
        check(ok, "prepare (cond rows)");
        if (ok) {
            PipelineResult res;
            bool ran = pipeline.run("a cat", res, &err);
            check(ran || err.find("needs B70/SYCL") != std::string::npos,
                  "run reaches device boundary (cond rows)");
            check(kept_rb->n_calls() >= 1, "DiT forward called");
            const auto& la = kept_rb->last();
            check(la.n_segments == 5, "DiT got 5 segments (text|CondVideo|RefAudio|audio|video)");
            check(la.segments != nullptr && la.cond_video != nullptr &&
                      la.cond_audio != nullptr,
                  "DiT got cond_video/cond_audio pointers");
            if (la.n_segments == 5) {
                check(la.segments[1].kind_code == static_cast<int32_t>(H3SegmentKind::CondVideo) &&
                          la.segments[2].kind_code == static_cast<int32_t>(H3SegmentKind::RefAudio),
                      "segment kinds: text, CondVideo, RefAudio, Audio, Video");
                // ByteTokenizer: "a cat" = 5 tokens -> text rows 0..5; the
                // CondVideo block (1 frame x 2x2 patch rows) = rows 5..9;
                // RefAudio 2*T=4 rows = 9..13; audio 2*latent_t=4 rows = 13..17;
                // video latent_t*4=8 rows = 17..25.
                check(la.segments[0].start == 0 && la.segments[0].stop == 5,
                      "text segment 0..5 (5 tokens)");
                check(la.segments[1].start == 5 && la.segments[1].stop == 9,
                      "CondVideo rows 5..9 (1 frame block 4 rows)");
                check(la.segments[2].start == 9 && la.segments[2].stop == 13,
                      "RefAudio rows 9..13 (2*T=4 rows)");
                check(la.segments[3].start == 13 && la.segments[3].stop == 17,
                      "Audio rows 13..17");
                check(la.segments[4].start == 17 && la.segments[4].stop == 25,
                      "Video rows 17..25");
            }
            pipeline.release();
        }
    }
    // --- Stage D outputs + dump paths: a decoder-parity stub IVideoVae that
    //     fills the output and an audio VAE stub returning PCM, with the dump
    //     paths set -> the pipeline captures outputs and writes the files.
    {
        class OutV : public IVideoVae {
        public:
            bool probe(const std::string&, std::string*) override { return true; }
            size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 4ull * MiB; }
            bool stage(void*, size_t, std::string*) override { return true; }
            bool encode(const float*, int32_t, int32_t, int32_t, float*, int32_t&, int32_t&, int32_t&, int32_t&, std::string*) override { return false; }
            bool decode(const float*, int32_t, int32_t, int32_t, float* out, std::string*) override {
                if (out) for (int i = 0; i < 64; ++i) out[i] = 0.25f;
                return true;
            }
            bool is_staged() const override { return true; }
            void release() override {}
        };
        class OutA : public IAudioVae {
        public:
            bool probe(const std::string&, std::string*) override { return true; }
            size_t plan_device_bytes(int32_t, int32_t, int32_t) const override { return 4ull * MiB; }
            bool stage(void*, size_t, std::string*) override { return true; }
            bool encode(const float*, int32_t, float*, int32_t&, int32_t&, int32_t&, std::string*) override { return false; }
            bool decode(const float* l, int32_t b, int32_t ch, int32_t t, float* out, std::string*) override {
                (void)l; (void)b;
                const size_t n = static_cast<size_t>(ch) * t * 800;
                for (size_t i = 0; i < n; ++i) out[i] = 0.1f + 0.001f * static_cast<float>(i);
                return true;
            }
            bool is_staged() const override { return true; }
            void release() override {}
        };
        class OkMux : public IMux {
        public:
            int calls = 0;
            bool mux(const Pixels&, const AudioLatent& a, const std::string&, std::string*) override {
                ++calls;
                last_audio = a;
                return true;
            }
            AudioLatent last_audio{};
        };
        Pipeline pipeline;
        PipelineConfig cfg;
        cfg.width = 64; cfg.height = 64; cfg.length = 8;
        cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
        cfg.out_path = "/tmp/p47_dump_test.mp4";
        std::string err;
        check(pipeline.configure(cfg, &err), "configure (outputs)");
        pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
        pipeline.set_sampler(make_host_sampler(), true);
        pipeline.set_mux(std::make_unique<HostMux>(), true);
        pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
        static std::unique_ptr<CpuReferenceDiTBackend> kept2;
        CpuReferenceDiTBackend::Config cb2; cb2.require_probe = false;
        kept2 = std::make_unique<CpuReferenceDiTBackend>(cb2);
        auto ad = std::make_unique<RealDiTAdapter>();
        ad->set_backend(kept2.get());
        pipeline.set_dit(std::move(ad), true);
        pipeline.set_video_vae(std::make_unique<OutV>(), true);
        pipeline.set_audio_vae(std::make_unique<OutA>(), true);
        auto* om = new OkMux();
        pipeline.set_mux(std::unique_ptr<IMux>(om), true);
        // no video decoder adapter in this test -> only audio + summary dumps
        pipeline.set_output_dump_paths("",
                                       "/tmp/p47_dump_audio.f32",
                                       "/tmp/p47_dump_summary.json");
        bool ok = pipeline.prepare(&err);
        check(ok, "prepare (outputs)");
        if (ok) {
            PipelineResult res;
            bool ran = pipeline.run("a cat", res, &err);
            check(ran, "run (outputs)");
            if (!ran) std::printf("  run(outputs) err: %s\n", err.c_str());
            const auto& o = pipeline.last_outputs();
            check(o.has_audio && o.audio_channels == 2 && o.audio_samples == 2 * 800,
                  "Stage D outputs: audio 2ch x 1600 samples");
            check(o.audio_pcm.size() == 2 * 1600, "Stage D outputs: PCM numel");
            check(!o.audio_pcm.empty() && std::fabs(o.audio_pcm[0] - 0.1f) < 1e-6f,
                  "Stage D outputs: PCM content");
            check(!o.has_video, "Stage D outputs: no video decoder adapter => no video");
            std::ifstream fa("/tmp/p47_dump_audio.f32", std::ios::binary);
            check(fa.good(), "audio dump written");
            std::ifstream fs("/tmp/p47_dump_summary.json");
            check(fs.good(), "summary dump written");
            std::string js((std::istreambuf_iterator<char>(fs)),
                           std::istreambuf_iterator<char>());
            check(js.find("\"ok\": true") != std::string::npos, "summary json ok");
            check(js.find("\"has_audio\": true") != std::string::npos, "summary json has_audio");
            pipeline.release();
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 48 (item 136): pipeline refs-style cond blocks (cfg.ref_blocks) ->
// validated segments [text | keyframe cond | ref blocks | audio | video] and
// the cond_video / cond_audio block stacking order the P6 backend reads.
// ---------------------------------------------------------------------------
static void test_p48_pipeline_ref_blocks() {
    section("Phase 48: pipeline ref_blocks -> refs segments (validated layout)");
    // --- refs layout: RefImage + RefAudio(T=2) + RefVideo(vt=1, rt=1) ---
    {
        Pipeline pipeline;
        PipelineConfig cfg;
        cfg.width = 64; cfg.height = 64; cfg.length = 8;   // latent 2x4x4
        cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
        cfg.out_path = "/tmp/p48_refblocks_test.mp4";
        // latents: ref image block [24,1,4,4] = 384 floats; ref audio T=2 =
        // 32*2*2 = 128 floats; ref video block vt=1 (384 floats) + its ref
        // audio T=1 (32*2*1 = 64 floats).
        std::vector<float> img(24 * 1 * 4 * 4, 0.11f);
        std::vector<float> aud(32 * 2 * 2, 0.22f);
        std::vector<float> vid(24 * 1 * 4 * 4, 0.33f);
        std::vector<float> vaud(32 * 2 * 1, 0.44f);
        PipelineConfig::RefSpan b1; b1.kind = (int32_t)H3SegmentKind::RefImage;
        b1.video_latent = img.data(); b1.video_numel = img.size();
        b1.latent_t = 1; b1.latent_h = 4; b1.latent_w = 4;
        PipelineConfig::RefSpan b2; b2.kind = (int32_t)H3SegmentKind::RefAudio;
        b2.audio_latent = aud.data(); b2.audio_numel = aud.size(); b2.audio_t = 2;
        PipelineConfig::RefSpan b3; b3.kind = (int32_t)H3SegmentKind::RefVideo;
        b3.video_latent = vid.data(); b3.video_numel = vid.size();
        b3.latent_t = 1; b3.latent_h = 4; b3.latent_w = 4;
        b3.audio_latent = vaud.data(); b3.audio_numel = vaud.size(); b3.audio_t = 1;
        cfg.ref_blocks = {b1, b2, b3};
        std::string err;
        check(pipeline.configure(cfg, &err), "configure (ref_blocks)");
        pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
        pipeline.set_sampler(make_host_sampler(), true);
        pipeline.set_mux(std::make_unique<HostMux>(), true);
        pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
        static std::unique_ptr<RecordingBackend> kept_rb48;
        kept_rb48 = std::make_unique<RecordingBackend>(0.01f);
        auto ad = std::make_unique<RealDiTAdapter>();
        ad->set_backend(kept_rb48.get());
        pipeline.set_dit(std::move(ad), true);
        pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
        pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);
        bool ok = pipeline.prepare(&err);
        check(ok, "prepare (ref_blocks)");
        if (ok) {
            PipelineResult res;
            bool ran = pipeline.run("a cat", res, &err);
            check(ran || err.find("needs B70/SYCL") != std::string::npos,
                  "run reaches device boundary (ref_blocks)");
            check(kept_rb48->n_calls() >= 1, "DiT forward called (ref_blocks)");
            const auto& la = kept_rb48->last();
            // text 5 tokens (ByteTokenizer "a cat" -> 5) | RefImage 4 rows |
            // RefAudio 2*T=4 rows | RefVideo 2*rt + vt*4 = 2+4=6 rows | audio
            // 4 rows | video 8 rows -> 6 segments, S = 31.
            check(la.n_segments == 6, "DiT got 6 segments (text|RefImage|RefAudio|RefVideo|audio|video)");
            if (la.n_segments == 6) {
                check(la.segments[0].start == 0 && la.segments[0].stop == 5,
                      "text segment 0..5");
                check(la.segments[1].kind_code == (int32_t)H3SegmentKind::RefImage &&
                          la.segments[1].start == 5 && la.segments[1].stop == 9,
                      "RefImage rows 5..9");
                check(la.segments[2].kind_code == (int32_t)H3SegmentKind::RefAudio &&
                          la.segments[2].start == 9 && la.segments[2].stop == 13,
                      "RefAudio rows 9..13");
                check(la.segments[3].kind_code == (int32_t)H3SegmentKind::RefVideo &&
                          la.segments[3].start == 13 && la.segments[3].stop == 19 &&
                          la.segments[3].sub_index == 1,
                      "RefVideo rows 13..19 (sub_index = ref audio T=1)");
                check(la.segments[4].kind_code == (int32_t)H3SegmentKind::Audio &&
                          la.segments[4].start == 19 && la.segments[4].stop == 23,
                      "Audio rows 19..23");
                check(la.segments[5].kind_code == (int32_t)H3SegmentKind::Video &&
                          la.segments[5].start == 23 && la.segments[5].stop == 31,
                      "Video rows 23..31");
                // cond video blocks stacked in segment order: RefImage
                // (384 floats, fill 0.11) then RefVideo video rows (384,
                // 0.33); cond audio: RefAudio (128, 0.22) then RefVideo audio
                // rows (64, 0.44).  The adapter derives the numels from the
                // segments; check the stacked block values instead.
                check(la.cond_video != nullptr && la.cond_audio != nullptr,
                      "cond_video/cond_audio pointers non-null");
                if (la.cond_video) {
                    check(la.cond_video[0] == 0.11f, "cond_video[0] = RefImage block (0.11)");
                    check(la.cond_video[384] == 0.33f, "cond_video[384] = RefVideo block (0.33)");
                }
                if (la.cond_audio) {
                    check(la.cond_audio[0] == 0.22f, "cond_audio[0] = RefAudio block (0.22)");
                    check(la.cond_audio[128] == 0.44f, "cond_audio[128] = RefVideo audio rows (0.44)");
                }
            }
            pipeline.release();
        }
    }
    // --- keyframe layout: CondVideo (sub_index=2) + CondAudio (sub_index=2) ---
    {
        Pipeline pipeline;
        PipelineConfig cfg;
        cfg.width = 64; cfg.height = 64; cfg.length = 8;
        cfg.steps = 1; cfg.cfg = 1.0f; cfg.prompt = "a cat";
        cfg.out_path = "/tmp/p48_kfblocks_test.mp4";
        std::vector<float> kv(24 * 1 * 4 * 4, 0.5f), ka(32 * 2 * 2, 0.25f);
        PipelineConfig::RefSpan v; v.kind = (int32_t)H3SegmentKind::CondVideo;
        v.video_latent = kv.data(); v.video_numel = kv.size();
        v.latent_t = 1; v.latent_h = 4; v.latent_w = 4; v.sub_index = 2;
        PipelineConfig::RefSpan a; a.kind = (int32_t)H3SegmentKind::CondAudio;
        a.audio_latent = ka.data(); a.audio_numel = ka.size(); a.audio_t = 2;
        a.sub_index = 2;
        cfg.ref_blocks = {v, a};
        std::string err;
        check(pipeline.configure(cfg, &err), "configure (kf ref_blocks)");
        pipeline.set_tokenizer(std::make_unique<ByteTokenizer>(), true);
        pipeline.set_sampler(make_host_sampler(), true);
        pipeline.set_mux(std::make_unique<HostMux>(), true);
        pipeline.set_text_encoder(std::make_unique<FakeTE>(), true);
        static std::unique_ptr<RecordingBackend> kept_rb48b;
        kept_rb48b = std::make_unique<RecordingBackend>(0.01f);
        auto ad = std::make_unique<RealDiTAdapter>();
        ad->set_backend(kept_rb48b.get());
        pipeline.set_dit(std::move(ad), true);
        pipeline.set_video_vae(std::make_unique<HostVideoVae>(), true);
        pipeline.set_audio_vae(std::make_unique<HostAudioVae>(), true);
        bool ok = pipeline.prepare(&err);
        check(ok, "prepare (kf ref_blocks)");
        if (ok) {
            PipelineResult res;
            bool ran = pipeline.run("a cat", res, &err);
            check(ran || err.find("needs B70/SYCL") != std::string::npos,
                  "run reaches device boundary (kf ref_blocks)");
            const auto& la = kept_rb48b->last();
            check(la.n_segments == 5 &&
                      la.segments[1].kind_code == (int32_t)H3SegmentKind::CondVideo &&
                      la.segments[1].sub_index == 2 &&
                      la.segments[2].kind_code == (int32_t)H3SegmentKind::CondAudio &&
                      la.segments[2].sub_index == 2,
                  "keyframe cond segments: CondVideo(sub 2) + CondAudio(sub 2)");
            pipeline.release();
        }
    }
}

int main() {
    test_real_dit_adapter_lifecycle();
    test_cfg_wiring();
    test_idit_default_hooks();
    test_stage_boundary_allocator();
    test_pipeline_with_real_adapter_and_cfg();
    test_pipeline_cfg_identity();
    test_p6_backend_lifecycle_and_mapping();
    test_p6_backend_shape_validation_and_failures();
    test_p6_backend_audio_tail_and_segments();
    test_p6_backend_host_fallback();
    test_p6_adapter_cfg_over_p6();
    test_phase45_audio_velocity_cfg();
    test_phase45_p6_audio_velocity_out();
    test_phase45_pipeline_pcm_fill();
    test_p46_rope_tables_uploaded();
    test_p46_describe_layout_and_audio_tail();
    test_p46_cond_rows_layout();
    test_p46_pcm_host_visible_copy();
    test_p47_cond_rows_parity();
    test_p48_cond_rows_parity_ext();
    test_p48_pipeline_ref_blocks();
    test_p47_stage_transitions_and_plan();
    test_p47_pipeline_cond_and_outputs();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
