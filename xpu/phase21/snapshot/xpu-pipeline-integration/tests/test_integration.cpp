// test_integration.cpp — host C++20 integration test driver for xpu-pipeline-integration.
//
// Exercises: tokenizer, sampler, preprocess + packed layout, conditioning +
// elementwise, and end-to-end pipeline orchestration (configure → prepare → run
// → release) with synthetic data. Compiles with g++ -std=c++20; no GPU needed.
//
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
// and the xuan-XPU pipeline skeleton (item 33).
#include "../include/sycl_compat.hpp"
#include "../include/pipeline_integration.hpp"
#include "../include/host_modules.hpp"

// Delivered module headers (items 35 / 40 / 42 / 44)
#include "tokenizer.hpp"
#include "sampler.hpp"
#include "muxer.hpp"
#include "conditioning_xpu.hpp"
#include "preprocess_xpu.hpp"
#include "elementwise_xpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace xpu_pipeline_integration;
using namespace xpu_missing;
using namespace xpu_preprocess;
using namespace xpu_conditioning;
using namespace xpu_elementwise;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// Host reference path: queue argument is unused by the reference kernels.
static sycl::queue q_local;

// ---------------------------------------------------------------------------
// 1. Tokenizer (item 35) — encode sample prompt
// ---------------------------------------------------------------------------
static void test_tokenizer() {
    section("tokenizer (item 35)");
    std::string err;
    QwenTokenizer tok;
    QwenTokenizerConfig cfg;
    cfg.vocab_json = "/tmp/xpu_pipeline_test_vocab.json";
    cfg.merges_txt = "/tmp/xpu_pipeline_test_merges.txt";
    // Write minimal synthetic vocab + merges so tokenizer can load
    {
        std::ofstream vf(cfg.vocab_json);
        // NOTE: raw-string delimiter must avoid the embedded `)"` in `")": 8`.
        vf << R"J({"!" : 0, "\"": 1, "#": 2, "$": 3, "%": 4, "&": 5, "'": 6, "(": 7, ")": 8, "*": 9, "+": 10, ",": 11, "-": 12, ".": 13, "/": 14, "0": 15, "1": 16, "a": 17, "b": 18, "c": 19, " ": 20})J";
    }
    {
        std::ofstream mf(cfg.merges_txt);
        mf << "#version: 1.0\n";
    }
    bool ok = tok.load(cfg, &err);
    check(ok && err.empty(), "tokenizer load synthetic vocab");
    if (ok) {
        std::vector<int32_t> ids;
        ok = tok.encode("a b c", ids, &err);
        check(ok && err.empty() && ids.size() == 5, "tokenizer encode 'a b c' -> 5 ids (incl spaces)");
        check(tok.vocab_size() == 21, "tokenizer vocab_size == 21");
        check(tok.is_loaded(), "tokenizer is_loaded");
    }
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. Sampler (item 35) — build_schedule + euler_step
// ---------------------------------------------------------------------------
static void test_sampler() {
    section("sampler (item 35)");
    std::string err;
    SamplerScheduler sched;
    SamplerConfig sc;
    sc.steps = 10;
    sc.denoise = 1.0f;
    sc.shift_v = 12.0f;
    sc.shift_a = 3.0f;
    sc.lock_audio = false;

    std::vector<float> sv, sa;
    std::vector<StepTimestepMap> maps;
    bool ok = sched.build_schedule(sc, sv, sa, maps, &err);
    check(ok && err.empty(), "sampler build_schedule");
    check(ok && sv.size() == 11 && sa.size() == 11, "sigmas length == steps+1");
    check(ok && sv[0] > sv.back(), "sigmas_v decreasing");
    check(ok && sched.total_steps() == 10, "sampler total_steps == 10");

    // euler_step: x_next = x + (sigma_next - sigma) * v_pred
    const size_t n = 64;
    std::vector<float> vx(n, 1.0f), va(n, 1.0f);
    std::vector<float> vv(n, 2.0f), va_pred(n, 2.0f);
    float sv0 = 0.9f, sv1 = 0.7f;  // sigma_next - sigma = -0.2
    float sa0 = 0.8f, sa1 = 0.6f;
    // expected: 1.0 + (-0.2)*2.0 = 0.6
    ok = sched.euler_step(vx.data(), vv.data(), n, sv0, sv1,
                          va.data(), va_pred.data(), n, sa0, sa1, false, &err);
    check(ok && err.empty(), "sampler euler_step runs");
    if (ok) {
        bool all_expected = true;
        float expected = 0.6f;
        for (size_t i = 0; i < n; ++i) {
            if (std::fabs(vx[i] - expected) > 1e-6f) all_expected = false;
            if (std::fabs(va[i] - expected) > 1e-6f) all_expected = false;
        }
        check(all_expected, "euler_step x_next = x + (sigma_next-sigma)*v_pred");
    }

    // lock_audio: audio unchanged
    std::vector<float> va2(n, 1.0f), va_pred2(n, 5.0f);
    ok = sched.euler_step(vx.data(), vv.data(), n, sv0, sv1,
                          va2.data(), va_pred2.data(), n, sa0, sa1, true, &err);
    check(ok && err.empty(), "sampler euler_step lock_audio runs");
    if (ok) {
        bool audio_unchanged = true;
        for (size_t i = 0; i < n; ++i) {
            if (std::fabs(va2[i] - 1.0f) > 1e-6f) audio_unchanged = false;
        }
        check(audio_unchanged, "euler_step lock_audio leaves audio unchanged");
    }
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. Preprocess + packed layout (item 42)
// ---------------------------------------------------------------------------
static void test_preprocess_layout() {
    section("preprocess + packed layout (item 42)");
    std::string err;
    PreprocessConfig cfg;

    // Ref image resize: Match mode, never upscale
    auto [sw, sh] = compute_ref_image_size(4096, 2160, 1344, 768,
                                            RefImageSizeMode::Match, 32, &err);
    check(err.empty() && sw > 0 && sh > 0 && sw % 32 == 0 && sh % 32 == 0,
          "ref image resize Match x32 align");

    // Ref video sampling: 17k+5 family
    auto vs = sample_ref_video(124, 124, 24.0, &err);
    check(err.empty() && vs.sampled_frames == 124 && vs.latent_t == 37,
          "ref video sample 124 -> latent_t=37");
    check(!vs.qwen_timestamps_sec.empty(), "qwen timestamps non-empty");

    // Audio preprocess pad/trim
    std::vector<float> ain(64 * 10, 1.0f);
    auto ap = prep_audio_latent(ain.data(), 10, 5, &err);
    check(err.empty() && ap.out_t == 5 && ap.latent.size() == 64 * 5, "audio trim 10->5");

    // Prompt tags parse + validate
    TagRefs tr;
    bool ok = parse_prompt_tags("<Picture 1> <Video 2>", 2, 3, 1, tr, &err);
    check(ok && err.empty(), "parse_prompt_tags");
    check(tr.pictures.size() == 1 && tr.pictures[0] == 1, "picture ordinal");
    check(tr.videos.size() == 1 && tr.videos[0] == 2, "video ordinal");
    ok = validate_prompt_tags("<Picture 1>", 1, 1, 1, &err);
    check(ok && err.empty(), "validate_prompt_tags valid");
    ok = validate_prompt_tags("<Picture 2>", 1, 1, 1, &err);
    check(!ok && !err.empty(), "validate_prompt_tags rejects out-of-range");

    // Packed layout build (clear err from the negative validate check above)
    err.clear();
    RefImageSpec rif{1024, 768};
    RefVideoSpec rvid{640, 360, 124, true, 37};
    std::vector<RefPresentationItem> pres;
    std::vector<ResolvedRefBlock> blks;
    ok = resolve_multimodal_refs(1344, 768, 124, RefImageSizeMode::Match,
                                  std::span<const RefImageSpec>(&rif, 1),
                                  std::span<const RefVideoSpec>(&rvid, 1),
                                  std::span<const RefAudioSpec>(),
                                  pres, blks, cfg, &err);
    check(ok && err.empty(), "resolve_multimodal_refs");
    check(blks.size() == 2, "2 ref blocks (image + video+audio)");

    PackedLayout layout;
    err.clear();
    ok = build_packed_layout(128, std::span<const ResolvedRefBlock>(blks),
                              100, 31, 48, 84, layout, &err);
    check(ok && err.empty(), "build_packed_layout");
    check(layout.text_len == 128, "layout text_len");
    check(layout.audio_t == 100, "layout audio_t");
    check(!layout.position_ids.empty() && layout.position_ids.size() % 3 == 0,
          "layout position_ids [S,3]");
    // segments flat [start,stop,kind,sub] x n: check kind codes present
    bool has_text = false, has_ref_video = false, has_target_video = false;
    for (size_t i = 0; i + 3 < layout.segments.size(); i += 4) {
        int32_t kc = layout.segments[i + 2];
        if (kc == 0) has_text = true;
        if (kc == 1) has_ref_video = true;   // CondVideo/RefImg
        if (kc == 4) has_target_video = true; // Video target
    }
    check(has_text, "layout has Text segment (kind=0)");
    check(has_ref_video, "layout has ref video segment (kind=1)");
    check(has_target_video, "layout has target video segment (kind=4)");
    // img_update: refs=0, target=1
    bool has_target_update = false;
    for (uint8_t u : layout.img_update) if (u == 1) has_target_update = true;
    check(has_target_update, "layout target video img_update=1");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. Conditioning + elementwise (items 40 + 44)
// ---------------------------------------------------------------------------
static void test_conditioning_elementwise() {
    section("conditioning + elementwise (items 40 + 44)");
    std::string err;

    // Elementwise RMSNorm
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int32_t rows = 2, dims = 32;
    std::vector<__hip_bfloat16> x(rows * dims), w(dims), y(rows * dims), y_ref(rows * dims);
    std::vector<float> x_f(rows * dims), w_f(dims);
    float eps = 1e-5f;
    for (int32_t i = 0; i < rows * dims; ++i) {
        x_f[i] = dist(rng); x[i].bits = f32_to_bf16_rne(x_f[i]);
    }
    for (int32_t i = 0; i < dims; ++i) {
        w_f[i] = dist(rng) * 0.5f + 1.0f; w[i].bits = f32_to_bf16_rne(w_f[i]);
    }
    for (int32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int32_t d = 0; d < dims; ++d) {
            float xv = bf16_to_f32(x[r * dims + d].bits);
            sq += static_cast<double>(xv) * xv;
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / dims) + eps);
        for (int32_t d = 0; d < dims; ++d) {
            y_ref[r * dims + d] = f32_to_bf16_rne(bf16_to_f32(x[r * dims + d].bits) * rstd * bf16_to_f32(w[d].bits), 0);
        }
    }
    ElementwiseXpu elem;
    bool ok = elem.rmsnorm_bf16(x.data(), w.data(), y.data(), rows, dims, eps, q_local, &err);
    check(ok && err.empty(), "elementwise rmsnorm runs");
    float rl2 = 0.0f;
    {
        double sa = 0.0, sb = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            float a = bf16_to_f32(y_ref[i].bits);
            float b = bf16_to_f32(y[i].bits);
            sa += a * a; sb += (a - b) * (a - b);
        }
        rl2 = sa > 0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
    }
    std::printf("  rmsnorm relL2 = %.6f\n", rl2);
    check(rl2 < 1e-4f, "rmsnorm relL2 < 1e-4");

    // Elementwise GEMM sequential (bit-exact)
    const int32_t M = 4, N = 8, K = 16;
    std::vector<__hip_bfloat16> A(M * K), W(N * K), C(M * N), C_ref(M * N);
    std::vector<float> bias(N), A_f(M * K), W_f(N * K);
    for (int32_t i = 0; i < M * K; ++i) { A_f[i] = dist(rng); A[i].bits = f32_to_bf16_rne(A_f[i]); }
    for (int32_t i = 0; i < N * K; ++i) { W_f[i] = dist(rng); W[i].bits = f32_to_bf16_rne(W_f[i]); }
    for (int32_t i = 0; i < N; ++i) bias[i] = dist(rng);
    for (int32_t m = 0; m < M; ++m)
        for (int32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k)
                acc += bf16_to_f32(A[m * K + k].bits) * bf16_to_f32(W[n * K + k].bits);
            acc += bias[n];
            C_ref[m * N + n] = f32_to_bf16_rne(acc, 0);
        }
    ok = elem.gemm_bf16_f32acc_bias_bf16out(A.data(), W.data(), bias.data(), C.data(),
                                            M, N, K, false, 0, q_local, &err);
    check(ok && err.empty(), "elementwise gemm sequential runs");
    {
        double sa = 0.0, sb = 0.0;
        for (size_t i = 0; i < C_ref.size(); ++i) {
            float a = bf16_to_f32(C_ref[i].bits);
            float b = bf16_to_f32(C[i].bits);
            sa += a * a; sb += (a - b) * (a - b);
        }
        rl2 = sa > 0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
    }
    std::printf("  gemm sequential relL2 = %.6e\n", rl2);
    check(rl2 < 1e-6f, "gemm sequential bit-exact (~0 relL2)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. End-to-end pipeline orchestration (item 33 skeleton + host modules)
// ---------------------------------------------------------------------------
static void test_pipeline_orchestration() {
    section("pipeline orchestration (item 33 + host modules)");
    std::string err;

    SyntheticModelSpec spec;
    spec.width = 1344; spec.height = 768; spec.length = 124;
    spec.steps = 8;
    spec.prompt = "a synthetic test video";
    spec.tokenizer_vocab_json = "/tmp/xpu_pipeline_test_vocab.json";
    spec.tokenizer_merges_txt = "/tmp/xpu_pipeline_test_merges.txt";
    spec.out_path = "/tmp/xpu_pipeline_test_out.mp4";

    // Ensure synthetic vocab/merges exist. The synthetic vocab must cover every
    // byte-mapped character of the prompt ("a synthetic test video") so the
    // byte-level BPE tokenizer can encode it.
    {
        std::ofstream vf(spec.tokenizer_vocab_json);
        vf << R"({"a": 0, "b": 1, "c": 2, " ": 3, "d": 4, "e": 5, "i": 6, "n": 7, "o": 8, "s": 9, "t": 10, "v": 11, "h": 12, "y": 13})";
    }
    {
        std::ofstream mf(spec.tokenizer_merges_txt);
        mf << "#version: 1.0\n";
    }

    Pipeline pipeline;
    PipelineConfig cfg = make_pipeline_config(spec);
    check(pipeline.configure(cfg, &err), "pipeline.configure");
    check(build_and_inject_host_modules(pipeline, spec, true, &err),
          "build_and_inject_host_modules");
    check(pipeline.prepare(&err), "pipeline.prepare");
    check(pipeline.is_prepared(), "pipeline.is_prepared");

    PipelineResult result;
    // On host-only build, run() hits device stubs ("needs B70/SYCL") which is
    // expected; orchestration flow up to device boundary is validated.
    bool ran = pipeline.run(spec.prompt, result, &err);
    check(ran || (!err.empty() && err.find("needs B70/SYCL") != std::string::npos),
          "pipeline.run reaches device boundary (stub expected on host)");
    if (!ran && !err.empty()) std::printf("  run() stopped at: %s\n", err.c_str());
    pipeline.release();
    check(!pipeline.is_prepared(), "pipeline released after release()");

    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_tokenizer();
    test_sampler();
    test_preprocess_layout();
    test_conditioning_elementwise();
    test_pipeline_orchestration();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
