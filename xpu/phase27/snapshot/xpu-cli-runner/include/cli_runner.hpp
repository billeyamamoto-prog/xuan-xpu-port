// cli_runner.hpp — standalone CLI / end-to-end runner for xuan-XPU pipeline.
//
// Generates MP4/WAV from prompt + ref media through the unified pipeline
// interface (tokenizer → TE → preprocess/conditioning → sampler → DiT → VAE → mux),
// without depending on owner ComfyUI/torch at runtime.
//
// Host stub mode (default): pure host C++20, compiles with any C++20 compiler,
// no GPU/DPC++ needed. Device modules (TE/DiT/VAE/attention/fusion) return
// "needs B70/SYCL" errors — orchestration flow validated up to device boundary.
//
// B70 real module mode (-DXPU_CLI_USE_REAL_MODULES=ON): injects P3 real-module
// adapters (HostTextEncoderAdapter/HostAudioVaeAdapter/HostVideoVaeAdapter)
// bound to a sycl::queue; device calls need oneAPI DPC++ 2026.2 + Arc B70.
//
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
// and xuan-XPU pipeline integration (item 46). Public information only.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (additive only).
#pragma once

#include "module_interfaces.hpp"
#include "pipeline_integration.hpp"

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <chrono>
#include <functional>

// ---------------------------------------------------------------------------
// CLI configuration — parsed from argv by parse_cli()
// ---------------------------------------------------------------------------

struct CLIRefMedia {
    std::vector<std::string> images;
    std::vector<std::string> videos;
    std::vector<std::string> audios;
};

struct CLIGuideSpec {
    int32_t frame_idx = 0;          // AddGuide frame index
    bool has_image = false;         // ref image present
    int32_t raw_image_frames = 1;
    int32_t raw_audio_latent_t = 0; // ref audio latent length
};

struct CLIConfig {
    // ---------- Model / weights ----------
    std::string model_dir;          // directory containing safetensors + tokenizer
    std::string dit_model;          // relative path within model_dir (int8 ConvRot DiT)
    std::string qwen_model;         // Qwen3-VL TE safetensors
    std::string video_vae;          // video VAE safetensors
    std::string audio_vae;          // audio VAE safetensors
    std::string tokenizer_vocab;    // public Qwen vocab.json
    std::string tokenizer_merges;   // public Qwen merges.txt

    // ---------- Prompts ----------
    std::string prompt;
    std::string negative_prompt;

    // ---------- Ref media ----------
    CLIRefMedia ref_media;

    // ---------- Ref image size mode ----------
    enum class RefImageSizeMode { Match = 0, Max = 1 };
    RefImageSizeMode ref_image_size = RefImageSizeMode::Match;

    // ---------- AddGuide ----------
    CLIGuideSpec addguide;          // frame_idx, audio guide

    // ---------- ControlNet ----------
    std::string controlnet_hint;    // path to control hint image/latent
    float controlnet_scale = 1.0f;  // hint strength

    // ---------- Generation ----------
    int32_t width = 1344;
    int32_t height = 768;
    int32_t frames = 124;           // auto-snaps to 17k+5 series
    int32_t seed = 42;

    // ---------- Sampler ----------
    int32_t steps = 20;
    std::string sampler = "euler";  // "euler" only for now
    bool res_multistep = false;     // resolution multistep sampling

    // ---------- Two-pass / 1088p ----------
    bool two_pass = false;
    bool out_1088p = false;         // final pass at 1088p height

    // ---------- Fallback ----------
    bool allow_fallback = false;    // fall back to ComfyUI/torch on module failure

    // ---------- Output ----------
    std::string output_path = "/tmp/xpu_cli_runner_out.mp4";
    std::string audio_output_path;  // if set, also write WAV sidecar
    size_t vram_budget_mib = 32768; // B70 32 GB budget in MiB

    // ---------- Runtime switches ----------
    bool use_real_modules = false;  // B70: inject P3 real-module adapters
    bool use_fusion = true;         // item 31 fusion kernels
    bool use_longctx = true;        // item 30 Q-chunked flash attention
    bool print_timings = true;      // print per-stage wall time
    bool print_vram = true;         // print VRAM budget/usage estimate
    bool print_errors = true;       // print error details
    int32_t timeout_sec = 0;        // 0 = no timeout

    size_t vram_budget_mib_estimated() const noexcept {
        return vram_budget_mib > 0 ? vram_budget_mib : 32768;
    }
};

// ---------------------------------------------------------------------------
// Runner result — filled by CLIRunner::run()
// ---------------------------------------------------------------------------

struct CLIResult {
    bool success = false;
    std::string error;
    std::string out_path;
    std::string audio_out_path;
    double total_ms = 0.0;
    double stage_configure_ms = 0.0;
    double stage_prepare_ms = 0.0;
    double stage_run_ms = 0.0;
    double stage_mux_ms = 0.0;
    size_t vram_budget_mib = 32768;
    size_t vram_peak_est_mib = 0;   // host-side estimate only
    int32_t frames_out = 0;
    int32_t width_out = 0;
    int32_t height_out = 0;
    int32_t steps_run = 0;
};

// ---------------------------------------------------------------------------
// CLI runner — orchestrates configure → prepare → run → release with timing,
// VRAM estimation, error handling, timeout, and resource cleanup.
// ---------------------------------------------------------------------------

class CLIRunner {
public:
    CLIRunner() = default;
    ~CLIRunner() { cleanup(); }
    CLIRunner(const CLIRunner&) = delete;
    CLIRunner& operator=(const CLIRunner&) = delete;

    // Parse argc/argv into CLIConfig. Returns false on parse error (err set).
    static bool parse_cli(int argc, char** argv, CLIConfig& cfg,
                          std::string* err = nullptr);

    // Print usage to stdout.
    static void print_usage();

    // Initialize from config. Allocates/prepares nothing yet.
    bool init(const CLIConfig& cfg, std::string* err = nullptr);

    // Run the full generation pipeline with timing, VRAM tracking, timeout.
    // On host stub mode, run() proceeds through tokenize/sampler/preprocess/
    // conditioning then hits device-module stubs ("needs B70/SYCL").
    bool run(CLIResult& result, std::string* err = nullptr);

    // Release all modules & device buffers.
    void cleanup();

    // Current pipeline pointer (for advanced users / testing).
    xpu_pipeline::Pipeline* pipeline() { return pipeline_.get(); }

    // Entry point: parse_cli + init + run + cleanup (called from main.cpp).
    static int run_cli_main(int argc, char** argv);

private:
    // phase 19: shared ownership so a timeout worker can hold a reference to
    // the pipeline independently of the runner object; init() fills it.
    std::shared_ptr<xpu_pipeline::Pipeline> pipeline_;
    CLIConfig cfg_;
    bool initialized_ = false;
    std::string stage_error_;

    // Build PipelineConfig from CLIConfig.
    static xpu_pipeline::PipelineConfig make_pipeline_config(const CLIConfig& c);

    // Inject host modules (stub mode) or real-module adapters (B70 mode).
    bool inject_modules(std::string* err);

    // Run with optional timeout (std::thread + condition_variable).
    bool run_with_timeout(CLIResult& result, std::string* err);

    // phase 19: pipeline execution body (no timeout wrapper).  Runs against
    // the shared, heap-owned pipeline pointer so a timed-out worker never
    // touches the runner's stack or mutates *this after detach/join.
    bool run_body(std::shared_ptr<xpu_pipeline::Pipeline> pl,
                  const CLIConfig& cfg, bool* initialized_flag,
                  CLIResult& result, std::string* err);

    // Estimate VRAM usage from module plan_device_bytes() calls.
    size_t estimate_vram_mib() const;

    // Timing helper.
    static double now_ms();
};

// ---------------------------------------------------------------------------
// Convenience: parse_cli + init + run + cleanup in one call (script-friendly).
// Returns 0 on success, non-zero on failure.
// ---------------------------------------------------------------------------
int run_cli_main(int argc, char** argv);
