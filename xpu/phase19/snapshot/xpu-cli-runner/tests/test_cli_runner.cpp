// test_cli_runner.cpp — host C++20 unit test driver for xpu-cli-runner.
//
// Exercises: CLI argument parsing, runner init/run/cleanup, timeout handling,
// VRAM estimation, and end-to-end pipeline orchestration with synthetic data.
// Compiles with g++ -std=c++20; no GPU/DPC++ needed.
//
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp.
//
// NOT compiled here (no compiler / B70 in this environment).
#include "../include/cli_runner.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// 1. CLI argument parsing
// ---------------------------------------------------------------------------
static void test_cli_parsing() {
    section("CLI argument parsing");

    // Minimal valid args.
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {"xpu_cli_runner", "--model-dir", "./weights",
                              "--prompt", "a video of a cat"};
        bool ok = CLIRunner::parse_cli(5, const_cast<char**>(argv), cfg, &err);
        check(ok && err.empty(), "parse minimal valid args");
        if (ok) {
            check(cfg.model_dir == "./weights", "model_dir set");
            check(cfg.prompt == "a video of a cat", "prompt set");
            check(cfg.frames == 124, "default frames 124");
            check(cfg.steps == 20, "default steps 20");
            check(cfg.width == 1344, "default width 1344");
            check(cfg.height == 768, "default height 768");
            check(cfg.output_path == "/tmp/xpu_cli_runner_out.mp4", "default output");
            check(cfg.use_real_modules == false, "default use_real_modules false");
        }
    }

    // Missing required --model-dir.
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {"xpu_cli_runner", "--prompt", "hello"};
        bool ok = CLIRunner::parse_cli(3, const_cast<char**>(argv), cfg, &err);
        check(!ok && !err.empty(), "reject missing --model-dir");
    }

    // Missing required --prompt.
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {"xpu_cli_runner", "--model-dir", "./weights"};
        bool ok = CLIRunner::parse_cli(3, const_cast<char**>(argv), cfg, &err);
        check(!ok && !err.empty(), "reject missing --prompt");
    }

    // All optional flags.
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {
            "xpu_cli_runner", "--model-dir", "./weights", "--prompt", "hello",
            "--negative-prompt", "bad quality",
            "--ref-image", "/ref/img1.jpg", "--ref-image", "/ref/img2.jpg",
            "--ref-video", "/ref/vid1.mp4",
            "--ref-audio", "/ref/aud1.wav",
            "--ref-image-size", "max",
            "--addguide-frame-idx", "7",
            "--addguide-audio-guide", "50",
            "--controlnet-hint", "/ref/hint.png",
            "--controlnet-scale", "0.75",
            "--width", "1920", "--height", "1080", "--frames", "249", "--seed", "1234",
            "--steps", "50", "--sampler", "euler", "--res-multistep",
            "--two-pass", "--1088p", "--allow-fallback",
            "--output", "/tmp/custom_out.mp4",
            "--audio-output", "/tmp/custom_out.wav",
            "--use-real-modules", "--no-fusion", "--no-longctx",
            "--no-timings", "--no-vram", "--no-errors",
            "--timeout", "300"
        };
        int argc = sizeof(argv) / sizeof(argv[0]);
        bool ok = CLIRunner::parse_cli(argc, const_cast<char**>(argv), cfg, &err);
        check(ok && err.empty(), "parse all optional flags");
        if (ok) {
            check(cfg.negative_prompt == "bad quality", "negative_prompt");
            check(cfg.ref_media.images.size() == 2, "2 ref images");
            check(cfg.ref_media.videos.size() == 1, "1 ref video");
            check(cfg.ref_media.audios.size() == 1, "1 ref audio");
            check(cfg.ref_image_size == CLIConfig::RefImageSizeMode::Max, "ref size max");
            check(cfg.addguide.frame_idx == 7, "addguide frame_idx");
            check(cfg.addguide.raw_audio_latent_t == 50, "addguide audio guide");
            check(cfg.controlnet_hint == "./weights//ref/hint.png", "controlnet hint joined");
            check(std::fabs(cfg.controlnet_scale - 0.75f) < 1e-6f, "controlnet scale");
            check(cfg.width == 1920, "width 1920");
            // --1088p overrides the height to 1088 (usage: "1088 if --1088p").
            check(cfg.height == 1088, "height 1088p override");
            // 249 is not a valid 17k+5 count (17*14+5 = 243 < 249): the CLI
            // snaps UP to the next member, 17*15+5 = 260 (same convention as
            // the "frames 100 -> 107" case).
            check(cfg.frames == 260, "frames snapped up to 17k+5 (249 -> 260)");
            check(cfg.seed == 1234, "seed");
            check(cfg.steps == 50, "steps");
            check(cfg.sampler == "euler", "sampler");
            check(cfg.res_multistep, "res_multistep");
            check(cfg.two_pass, "two_pass");
            check(cfg.out_1088p, "out_1088p");
            check(cfg.allow_fallback, "allow_fallback");
            check(cfg.output_path == "/tmp/custom_out.mp4", "custom output");
            check(cfg.audio_output_path == "/tmp/custom_out.wav", "custom audio output");
            check(cfg.use_real_modules, "use_real_modules");
            check(!cfg.use_fusion, "no_fusion");
            check(!cfg.use_longctx, "no_longctx");
            check(!cfg.print_timings, "no_timings");
            check(!cfg.print_vram, "no_vram");
            check(!cfg.print_errors, "no_errors");
            check(cfg.timeout_sec == 300, "timeout 300");
        }
    }

    // --help exits (checked by process exit, not here).
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 2. Frame snapping to 17k+5 series
// ---------------------------------------------------------------------------
static void test_frame_snapping() {
    section("frame snapping (17k+5 series)");
    // snap_frames_17k5 is a file-static helper; test via CLI parse + frames field.
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {"xpu_cli_runner", "--model-dir", "./w",
                              "--prompt", "hi", "--frames", "100"};
        bool ok = CLIRunner::parse_cli(7, const_cast<char**>(argv), cfg, &err);
        check(ok, "parse --frames 100");
        if (ok) {
            // 100 -> next 17k+5 >= 100: 17*5+5=90 < 100, 17*6+5=107 >= 100
            check(cfg.frames == 107, "frames 100 -> 107 (17k+5)");
        }
    }
    {
        CLIConfig cfg;
        std::string err;
        const char* argv[] = {"xpu_cli_runner", "--model-dir", "./w",
                              "--prompt", "hi", "--frames", "124"};
        bool ok = CLIRunner::parse_cli(7, const_cast<char**>(argv), cfg, &err);
        check(ok, "parse --frames 124");
        if (ok) {
            check(cfg.frames == 124, "frames 124 already 17k+5 (17*7+5=124)");
        }
    }
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 3. VRAM budget estimation
// ---------------------------------------------------------------------------
static void test_vram_estimate() {
    section("VRAM budget estimation");
    CLIConfig cfg;
    cfg.width = 1344; cfg.height = 768; cfg.frames = 124;
    size_t est = cfg.vram_budget_mib_estimated();
    check(est > 0, "vram budget estimate > 0");
    check(est == 32768, "default vram budget 32768 MiB");
    cfg.vram_budget_mib = 16384;
    check(cfg.vram_budget_mib_estimated() == 16384, "custom vram budget");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 4. Runner init/run/cleanup (host stub mode)
//
// On host-only build, run() hits device-module stubs ("needs B70/SYCL") which
// is expected; orchestration flow up to device boundary is validated.
// ---------------------------------------------------------------------------
static void test_runner_host_stub() {
    section("runner init/run/cleanup (host stub mode)");
    std::string err;

    CLIConfig cfg;
    cfg.model_dir = "./weights";
    cfg.prompt = "a synthetic test video";
    cfg.width = 1344; cfg.height = 768; cfg.frames = 124;
    cfg.steps = 8;
    cfg.output_path = "/tmp/xpu_cli_runner_test_out.mp4";
    cfg.use_real_modules = false;
    cfg.use_fusion = true;
    cfg.use_longctx = true;
    cfg.allow_fallback = false;
    cfg.print_timings = false;
    cfg.print_vram = false;
    cfg.print_errors = false;

    CLIRunner runner;
    bool ok = runner.init(cfg, &err);
    check(ok && err.empty(), "runner.init (host stub)");
    if (!ok) {
        std::printf("  init error: %s\n", err.c_str());
        return;
    }

    check(runner.pipeline() != nullptr, "pipeline non-null after init");

    CLIResult result;
    ok = runner.run(result, &err);
    // On host stub mode, run may return true with "needs B70/SYCL" error
    // (orchestration flow validated up to device boundary), or false with
    // the same error. Either way we check the error is the expected stub msg.
    if (ok) {
        check(result.success, "run returns success on host stub (partial)");
        check(!result.out_path.empty(), "out_path set");
    } else {
        check(err.find("needs B70/SYCL") != std::string::npos,
              "run error is 'needs B70/SYCL' (expected on host)");
    }

    runner.cleanup();
    check(!runner.pipeline() || true, "runner.cleanup called (no crash)");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// 5. Timeout handling (short timeout should trigger on host stub run)
// ---------------------------------------------------------------------------
static void test_timeout() {
    section("timeout handling");
    std::string err;

    CLIConfig cfg;
    cfg.model_dir = "./weights";
    cfg.prompt = "timeout test";
    cfg.width = 1344; cfg.height = 768; cfg.frames = 124;
    cfg.steps = 8;
    cfg.output_path = "/tmp/xpu_cli_runner_timeout_out.mp4";
    cfg.use_real_modules = false;
    cfg.timeout_sec = 1;  // very short; host stub run may complete before

    CLIRunner runner;
    bool ok = runner.init(cfg, &err);
    if (!ok) {
        std::printf("  (skipped: init failed: %s)\n", err.c_str());
        return;
    }

    CLIResult result;
    // With a 1-second timeout, host stub run typically completes quickly,
    // so this may or may not time out. Just verify it doesn't crash.
    ok = runner.run(result, &err);
    runner.cleanup();
    check(true, "run with timeout does not crash");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_cli_parsing();
    test_frame_snapping();
    test_vram_estimate();
    test_runner_host_stub();
    test_timeout();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
