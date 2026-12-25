// test_p43_real_adapters.cpp — phase 43 host smoke test for the P3 real
// module adapters (XPU_PIPELINE_USE_REAL_MODULES=ON).
//
// CPU-only: constructs the real-module adapter classes bound to a host
// sycl::queue stub (no device queue is ever created; no GPU kernel), checks
// construction / interface defaults / probe-failure handling / release.
// Built only when the real-modules option is ON (the adapters do not exist in
// the host-stub build).
#include "../include/sycl_compat.hpp"
#include "../include/pipeline_integration.hpp"
#include "../include/host_modules.hpp"

#include <cstdio>
#include <string>

using namespace xpu_pipeline_integration;

static int passed = 0, failed = 0;
static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

int main() {
#ifdef XPU_PIPELINE_USE_REAL_MODULES
    std::printf("=== P3 real adapters host smoke (XPU_PIPELINE_USE_REAL_MODULES) ===\n");
    sycl::queue q;   // host stub queue; no device, no kernel

    // ---- HostTextEncoderAdapter (wraps Qwen3VLEncoderXpu) ----------------
    {
        HostTextEncoderAdapter a;
        std::string err;
        check(!a.is_staged(), "TE adapter: not staged initially");
        check(a.hidden_size() == 0, "TE adapter: hidden 0 before probe");
        check(a.plan_device_bytes(256, 0, 0) == 0, "TE adapter: plan 0 before probe");
        // probe with a queue bound but a non-existent safetensors path: the
        // real module's host mmap probe fails cleanly (no crash).
        a.bind_queue(q);
        bool ok = a.probe("/tmp/p43_does_not_exist.safetensors", &err);
        check(!ok, "TE adapter: probe of missing file fails");
        check(!err.empty(), "TE adapter: probe error message set");
        check(!a.is_staged(), "TE adapter: not staged after failed probe");
        // encode before stage fails closed.
        int32_t ids[2] = {1, 2};
        int64_t mrope[6] = {0, 1, 0, 0, 0, 0};
        float out[8] = {0};
        int32_t oh = 0;
        check(!a.encode(ids, 2, mrope, out, oh, &err),
              "TE adapter: encode before stage fails");
        a.release();
        check(!a.is_staged(), "TE adapter: release resets");
        // probe without a bound queue fails.
        HostTextEncoderAdapter b;
        check(!b.probe("x", &err), "TE adapter: probe without queue fails");
        check(err.find("queue") != std::string::npos,
              "TE adapter: unbound-queue error message");
    }

    // ---- HostAudioVaeAdapter (wraps AudioVaeXpu) -------------------------
    {
        HostAudioVaeAdapter a;
        std::string err;
        check(!a.is_staged(), "audio adapter: not staged initially");
        check(a.plan_device_bytes(1, 2, 16) == 0,
              "audio adapter: plan 0 before probe");
        check(!a.probe("/tmp/p43_does_not_exist.safetensors", &err),
              "audio adapter: probe of missing file fails");
        check(!err.empty(), "audio adapter: probe error message set");
        float pcm[8] = {0}, lat[8] = {0};
        int32_t c = 0, s = 0, t = 0;
        check(!a.encode(pcm, 8, lat, c, s, t, &err),
              "audio adapter: encode fails without queue");
        check(err.find("queue") != std::string::npos,
              "audio adapter: unbound-queue error message");
        a.release();
        HostAudioVaeAdapter b;
        b.bind_queue(q);
        check(!b.encode(pcm, 8, lat, c, s, t, &err),
              "audio adapter: encode before stage fails closed");
        b.release();
    }

    // ---- HostVideoVaeAdapter (wraps VideoVaeEncoderXpu) ------------------
    {
        HostVideoVaeAdapter a;
        std::string err;
        check(!a.is_staged(), "video adapter: not staged initially");
        // plan_memory_bytes before probe returns the activation part of the
        // plan (the encoder schema is not loaded: weights are 0) — the call
        // must be safe; a probed encoder would add the weight bytes.
        (void)a.plan_device_bytes(17, 256, 256);
        check(true, "video adapter: plan_device_bytes callable before probe");
        check(!a.probe("/tmp/p43_does_not_exist.safetensors", &err),
              "video adapter: probe of missing file fails");
        check(!err.empty(), "video adapter: probe error message set");
        // decode is encoder-only: always reports encoder-only.
        float lat[8] = {0}, rgb[8] = {0};
        check(!a.decode(lat, 1, 2, 2, rgb, &err),
              "video adapter: decode reports encoder-only");
        check(err.find("encoder-only") != std::string::npos,
              "video adapter: decode error says encoder-only");
        a.release();
        HostVideoVaeAdapter b;
        check(!b.stage(nullptr, 0, &err),
              "video adapter: stage without queue fails");
    }

    // ---- build_and_inject_real_modules: smoke the factory path -----------
    // Missing model files => probes fail cleanly, pipeline not left half-set.
    {
        xpu_pipeline::Pipeline pipeline;
        xpu_pipeline::PipelineConfig cfg;
        std::string err;
        pipeline.configure(cfg, &err);
        SyntheticModelSpec spec;
        spec.tokenizer_vocab_json = "/tmp/p43_no_such_vocab.json";
        bool ok = build_and_inject_real_modules(pipeline, q, spec, &err);
        check(!ok, "build_and_inject_real_modules: fails on missing tokenizer");
    }
#else
    std::printf("XPU_PIPELINE_USE_REAL_MODULES not defined: skipping real adapter smoke\n");
#endif
    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
