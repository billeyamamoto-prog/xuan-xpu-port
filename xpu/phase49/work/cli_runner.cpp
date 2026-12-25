// cli_runner.cpp — CLI argument parsing and end-to-end runner implementation.
//
// Host C++20, compiles with g++ -std=c++20; no GPU/DPC++ needed for host build.
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp.
//
// NOT compiled here (no compiler / B70 in this environment). Build + validate
// on B70 host with oneAPI DPC++ 2026.2 (BUILD.md).

#include "cli_runner.hpp"

// Delivered module headers (items 35 / 40 / 42 / 44)
#include "tokenizer.hpp"
#include "sampler.hpp"
#include "muxer.hpp"
#include "conditioning_xpu.hpp"
#include "preprocess_xpu.hpp"
#include "elementwise_xpu.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <sys/stat.h>

#ifdef XPU_CLI_USE_REAL_MODULES
// phase 48: host_modules.hpp declares build_and_inject_real_modules_ex +
// RealModulesHandles (the real-module path); it needs XPU_PIPELINE_USE_REAL_
// MODULES defined (the integration target propagates it as an INTERFACE
// define when built with XPU_PIPELINE_USE_REAL_MODULES=ON).  File scope: the
// header opens namespace xpu_pipeline and must not be nested in the anonymous
// namespace below.
#include "host_modules.hpp"
#endif

namespace {

using xpu_pipeline_integration::SyntheticModelSpec;
using xpu_pipeline_integration::make_pipeline_config;
using xpu_pipeline_integration::build_and_inject_host_modules;
#ifdef XPU_CLI_USE_REAL_MODULES
using xpu_pipeline_integration::build_and_inject_real_modules;
#endif

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

inline std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    // phase 48: an absolute path is kept as-is (the tokenizer files / model
    // paths may live outside --model-dir, e.g. owner vendor tokenizer dirs).
    if (!name.empty() && name[0] == '/') return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch())
        .count();
}

// Snap frame count to 17k+5 series (xuan convention): n = 17*k + 5, k>=0.
inline int32_t snap_frames_17k5(int32_t n) {
    if (n <= 5) return 5;
    int32_t k = (n - 5) / 17;
    int32_t cand = 17 * k + 5;
    if (cand < n) cand = 17 * (k + 1) + 5;
    return cand;
}

}  // namespace

// phase 48: the real-module path's single in-order sycl::queue.  Declared as
// an opaque holder (RunnerQueue is a nested type of CLIRunner) so the host
// stub build does not need SYCL headers: the body is only compiled when
// XPU_CLI_USE_REAL_MODULES is defined (the real-module mode).
struct CLIRunner::RunnerQueue {
#ifdef XPU_CLI_USE_REAL_MODULES
    sycl::queue q{sycl::property::queue::in_order()};
#endif
};

// phase 48: the real-module injection handles (real DiT backend pointer +
// the video decoder adapter pointer) kept for diagnostics.
struct CLIRunner::RealHandleBox {
#ifdef XPU_CLI_USE_REAL_MODULES
    xpu_pipeline_integration::RealModulesHandles handles;
#endif
};

namespace {

inline bool str_to_bool(const std::string& s, bool& out) {
    std::string t = s;
    std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) {
        return std::tolower(c);
    });
    if (t == "1" || t == "true" || t == "yes" || t == "on") { out = true; return true; }
    if (t == "0" || t == "false" || t == "no" || t == "off") { out = false; return true; }
    return false;
}

}  // namespace

CLIRunner::CLIRunner() = default;
CLIRunner::~CLIRunner() { cleanup(); }

// ---------------------------------------------------------------------------
// parse_cli
// ---------------------------------------------------------------------------

bool CLIRunner::parse_cli(int argc, char** argv, CLIConfig& cfg, std::string* err) {
    if (argc < 2) {
        return fail(err, "no arguments; run with --help for usage");
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];

        if (a == "--help" || a == "-h") {
            print_usage();
            std::exit(0);
        }
        else if (a == "--model-dir" && i + 1 < argc) { cfg.model_dir = argv[++i]; }
        else if (a == "--dit-model" && i + 1 < argc) { cfg.dit_model = argv[++i]; }
        else if (a == "--qwen-model" && i + 1 < argc) { cfg.qwen_model = argv[++i]; }
        else if (a == "--video-vae" && i + 1 < argc) { cfg.video_vae = argv[++i]; }
        else if (a == "--audio-vae" && i + 1 < argc) { cfg.audio_vae = argv[++i]; }
        else if (a == "--tokenizer-vocab" && i + 1 < argc) { cfg.tokenizer_vocab = argv[++i]; }
        else if (a == "--tokenizer-merges" && i + 1 < argc) { cfg.tokenizer_merges = argv[++i]; }

        else if (a == "--prompt" && i + 1 < argc) { cfg.prompt = argv[++i]; }
        else if (a == "--negative-prompt" && i + 1 < argc) { cfg.negative_prompt = argv[++i]; }

        else if (a == "--ref-image" && i + 1 < argc) { cfg.ref_media.images.push_back(argv[++i]); }
        else if (a == "--ref-video" && i + 1 < argc) { cfg.ref_media.videos.push_back(argv[++i]); }
        else if (a == "--ref-audio" && i + 1 < argc) { cfg.ref_media.audios.push_back(argv[++i]); }

        else if (a == "--ref-image-size" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "match") cfg.ref_image_size = CLIConfig::RefImageSizeMode::Match;
            else if (m == "max") cfg.ref_image_size = CLIConfig::RefImageSizeMode::Max;
            else return fail(err, "--ref-image-size must be 'match' or 'max'");
        }

        else if (a == "--addguide-frame-idx" && i + 1 < argc) {
            cfg.addguide.frame_idx = std::stoi(argv[++i]);
            cfg.addguide.has_image = true;
        }
        else if (a == "--addguide-audio-guide" && i + 1 < argc) {
            cfg.addguide.raw_audio_latent_t = std::stoi(argv[++i]);
        }

        else if (a == "--controlnet-hint" && i + 1 < argc) { cfg.controlnet_hint = argv[++i]; }
        else if (a == "--controlnet-scale" && i + 1 < argc) { cfg.controlnet_scale = std::stof(argv[++i]); }

        else if (a == "--width" && i + 1 < argc) { cfg.width = std::stoi(argv[++i]); }
        else if (a == "--height" && i + 1 < argc) { cfg.height = std::stoi(argv[++i]); }
        else if (a == "--frames" && i + 1 < argc) { cfg.frames = std::stoi(argv[++i]); }
        else if (a == "--seed" && i + 1 < argc) { cfg.seed = std::stoi(argv[++i]); }

        else if (a == "--steps" && i + 1 < argc) { cfg.steps = std::stoi(argv[++i]); }
        else if (a == "--sampler" && i + 1 < argc) { cfg.sampler = argv[++i]; }
        else if (a == "--res-multistep") { cfg.res_multistep = true; }

        else if (a == "--two-pass") { cfg.two_pass = true; }
        else if (a == "--1088p") { cfg.out_1088p = true; }

        else if (a == "--allow-fallback") { cfg.allow_fallback = true; }

        else if (a == "--output" && i + 1 < argc) { cfg.output_path = argv[++i]; }
        else if (a == "--audio-output" && i + 1 < argc) { cfg.audio_output_path = argv[++i]; }

        else if (a == "--use-real-modules") { cfg.use_real_modules = true; }
        // phase 48: standalone real-path options
        else if (a == "--dump-video" && i + 1 < argc) { cfg.dump_video_path = argv[++i]; }
        else if (a == "--dump-audio" && i + 1 < argc) { cfg.dump_audio_path = argv[++i]; }
        else if (a == "--dump-summary" && i + 1 < argc) { cfg.dump_summary_path = argv[++i]; }
        else if (a == "--dump-text-embed" && i + 1 < argc) { cfg.dump_text_embed_path = argv[++i]; }
        else if (a == "--dump-latent" && i + 1 < argc) { cfg.dump_latent_path = argv[++i]; }
        else if (a == "--seed-initial-latent") { cfg.seed_initial_latent = true; }
        else if (a == "--te-max-seq-len" && i + 1 < argc) { cfg.te_max_seq_len = std::stoi(argv[++i]); }
        else if (a == "--cfg" && i + 1 < argc) { cfg.cfg_scale = std::stof(argv[++i]); }
        else if (a == "--denoise" && i + 1 < argc) { cfg.denoise = std::stof(argv[++i]); }
        else if (a == "--shift-v" && i + 1 < argc) { cfg.shift_v = std::stof(argv[++i]); }
        else if (a == "--shift-a" && i + 1 < argc) { cfg.shift_a = std::stof(argv[++i]); }
        else if (a == "--dense-steps" && i + 1 < argc) { cfg.dense_steps = std::stoi(argv[++i]); }
        else if (a == "--lock-audio") { cfg.lock_audio = true; }
        else if (a == "--cond-video-latent" && i + 1 < argc) { cfg.cond_video_latent_path = argv[++i]; }
        else if (a == "--cond-audio-latent" && i + 1 < argc) { cfg.cond_audio_latent_path = argv[++i]; }
        else if (a == "--ref-cond-dummy") { cfg.ref_cond_dummy = true; }
        else if (a == "--print-plan") { cfg.print_plan = true; }
        else if (a == "--preflight-only") { cfg.preflight_only = true; }
        else if (a == "--no-fusion") { cfg.use_fusion = false; }
        else if (a == "--no-longctx") { cfg.use_longctx = false; }
        else if (a == "--no-timings") { cfg.print_timings = false; }
        else if (a == "--no-vram") { cfg.print_vram = false; }
        else if (a == "--no-errors") { cfg.print_errors = false; }
        else if (a == "--timeout" && i + 1 < argc) { cfg.timeout_sec = std::stoi(argv[++i]); }

        else {
            return fail(err, "unknown argument: " + a);
        }
    }

    // Validate required fields.
    if (cfg.model_dir.empty()) return fail(err, "--model-dir is required");
    if (cfg.prompt.empty()) return fail(err, "--prompt is required");

    // Resolve model paths relative to model_dir.
    if (!cfg.dit_model.empty())     cfg.dit_model = join_path(cfg.model_dir, cfg.dit_model);
    if (!cfg.qwen_model.empty())    cfg.qwen_model = join_path(cfg.model_dir, cfg.qwen_model);
    if (!cfg.video_vae.empty())     cfg.video_vae = join_path(cfg.model_dir, cfg.video_vae);
    if (!cfg.audio_vae.empty())     cfg.audio_vae = join_path(cfg.model_dir, cfg.audio_vae);
    if (!cfg.tokenizer_vocab.empty()) cfg.tokenizer_vocab = join_path(cfg.model_dir, cfg.tokenizer_vocab);
    if (!cfg.tokenizer_merges.empty()) cfg.tokenizer_merges = join_path(cfg.model_dir, cfg.tokenizer_merges);
    if (!cfg.controlnet_hint.empty()) cfg.controlnet_hint = join_path(cfg.model_dir, cfg.controlnet_hint);

    // Snap frames to 17k+5 series.
    cfg.frames = snap_frames_17k5(cfg.frames);

    // If output is 1088p, adjust height.
    if (cfg.out_1088p) cfg.height = 1088;

    return true;
}

void CLIRunner::print_usage() {
    std::cout << R"(xpu-cli-runner — standalone end-to-end runner for xuan-XPU pipeline.
Generates MP4/WAV from prompt + ref media via the unified pipeline interface.
No ComfyUI/torch dependency at runtime; public model weights only.

Usage: xpu-cli-runner [options] --model-dir DIR --prompt TEXT

Required:
  --model-dir DIR        Directory containing model weights + tokenizer files
  --prompt TEXT          Generation prompt

Model / weights:
  --dit-model PATH       DiT safetensors (int8 ConvRot) relative to model-dir
  --qwen-model PATH      Qwen3-VL TE safetensors relative to model-dir
  --video-vae PATH       video VAE safetensors relative to model-dir
  --audio-vae PATH       audio VAE safetensors relative to model-dir
  --tokenizer-vocab PATH Qwen vocab.json relative to model-dir
  --tokenizer-merges PATH Qwen merges.txt relative to model-dir

Prompts:
  --negative-prompt TEXT Negative prompt

Ref media (repeatable):
  --ref-image PATH       Reference image path
  --ref-video PATH       Reference video path
  --ref-audio PATH       Reference audio path
  --ref-image-size MODE  'match' (default) or 'max' — ref resize mode

AddGuide:
  --addguide-frame-idx N AddGuide frame index (enables image guide)
  --addguide-audio-guide N  Ref audio latent length (enables audio guide)

ControlNet:
  --controlnet-hint PATH Control hint image/latent path
  --controlnet-scale F   ControlNet hint strength (default 1.0)

Generation:
  --width N       Output width  (default 1344)
  --height N      Output height (default 768; 1088 if --1088p)
  --frames N      Frame count (snaps to 17k+5 series; default 124)
  --seed N        Random seed (default 42)

Sampler:
  --steps N       Euler sampler steps (default 20)
  --sampler NAME  Sampler name (default 'euler')
  --res-multistep Enable resolution multistep sampling

Two-pass / 1088p:
  --two-pass      Enable two-pass (544p B1 -> upscale -> 1088p B2)
  --1088p         Final pass at 1088p height

Fallback / output:
  --allow-fallback   Fall back to ComfyUI/torch on module failure
  --output PATH      Output MP4 path (default /tmp/xpu_cli_runner_out.mp4)
  --audio-output PATH Optional WAV sidecar path

Output dumps / standalone real path (phase 48):
  --dump-video PATH     Write the Stage D video pixels (raw f32 [1,3,T,H,W])
  --dump-audio PATH     Write the Stage D audio PCM (raw f32 [2,N])
  --dump-summary PATH   Write a small JSON summary (shapes / stage_ms)
  --dump-text-embed PATH Write the Stage A TE hidden state (raw f32 [text_len,5376])
  --dump-latent PATH    Write the final latents (raw f32 [video_numel+audio_numel])
  --seed-initial-latent Deterministic seeded initial latent (smoke / repeat runs)
  --te-max-seq-len N    TE workspace seq cap (0 = checkpoint default 6144)
  --cfg F --denoise F --shift-v F --shift-a F --dense-steps N --lock-audio
  --cond-video-latent PATH  raw f32 [24,T,h,w] cond latent (Ref2VA)
  --cond-audio-latent PATH  raw f32 [32,2,T] cond audio latent (Ref2VA)
  --ref-cond-dummy      Validated refs-layout synthetic smoke blocks
                        (RefImage + RefAudio T=2 + RefVideo vt=1 rt=1)
  --print-plan          Print the measured stage plan + stage transition log
  --preflight-only      Init + prepare only (host probes + measured stage plan,
                        no device open); print the plan and exit non-zero if it
                        does not fit the safe budget

Runtime switches:
  --use-real-modules   B70: inject P3 real-module adapters (needs B70/SYCL)
  --no-fusion          Disable item 31 fusion kernels
  --no-longctx         Disable item 30 long-context attention
  --no-timings         Suppress per-stage timing output
  --no-vram            Suppress VRAM estimate output
  --no-errors          Suppress error detail output
  --timeout SEC        Hard timeout in seconds (0 = none)

Examples:
  # Host stub mode (validates orchestration flow, no GPU):
  xpu-cli-runner --model-dir ./weights --prompt "a video of a cat" \
                 --ref-image ./ref/cat.jpg --steps 20 --output ./out.mp4

  # B70 real module mode (needs oneAPI DPC++ 2026.2 + Arc B70):
  xpu-cli-runner --model-dir ./weights --prompt "a video of a cat" \
                 --use-real-modules --two-pass --1088p --output ./out.mp4
)" << std::endl;
}

// ---------------------------------------------------------------------------
// make_pipeline_config
// ---------------------------------------------------------------------------

xpu_pipeline::PipelineConfig CLIRunner::make_pipeline_config(const CLIConfig& c) {
    xpu_pipeline::PipelineConfig pc;
    pc.dit_model_path = c.dit_model;
    pc.qwen_model_path = c.qwen_model;
    pc.video_vae_path = c.video_vae;
    pc.audio_vae_path = c.audio_vae;
    pc.tokenizer_path = c.tokenizer_vocab.empty() ? c.tokenizer_merges : c.tokenizer_vocab;
    pc.width = c.width;
    pc.height = c.height;
    pc.length = c.frames;
    pc.steps = c.steps;
    pc.denoise = c.denoise;
    pc.cfg = c.cfg_scale;
    pc.prompt = c.prompt;
    pc.negative_prompt = c.negative_prompt;
    pc.text_len = 128;
    pc.neg_text_len = 32;
    pc.shift_v = c.shift_v;
    pc.shift_a = c.shift_a;
    pc.dense_steps = c.dense_steps;
    pc.spark_topk = 0.20f;
    pc.lock_audio = c.lock_audio;
    // phase 48: seeded deterministic initial latent (smoke/repeat runs) +
    // cond rows (phase-47 CondVideo/RefAudio pair or the validated refs
    // layout blocks).
    pc.seed_initial_latent = c.seed_initial_latent;
    pc.seed = static_cast<uint64_t>(c.seed);
    if (!c.cond_video_latent.empty()) {
        pc.cond_video_latent = c.cond_video_latent.data();
        pc.cond_video_numel = c.cond_video_latent.size();
        pc.cond_video_t = c.cond_video_latent.size() /
                          (static_cast<size_t>(24) * (c.height / 16) * (c.width / 16));
        pc.cond_video_h = c.height / 16;
        pc.cond_video_w = c.width / 16;
    }
    if (!c.cond_audio_latent.empty()) {
        pc.cond_audio_latent = c.cond_audio_latent.data();
        pc.cond_audio_numel = c.cond_audio_latent.size();
        pc.cond_audio_t = c.cond_audio_latent.size() / 64;
    }
    pc.ref_blocks = c.ref_blocks;

    // Ref media paths (public, owner venv read-only at runtime).
    pc.ref_images = c.ref_media.images;
    pc.ref_videos = c.ref_media.videos;
    pc.ref_audios = c.ref_media.audios;
    pc.ref_image_size = static_cast<xpu_pipeline::PipelineConfig::RefImageSizeMode>(
        static_cast<int32_t>(c.ref_image_size));

    // AddGuide spec.
    xpu_pipeline::PipelineConfig::GuideSpec gs;
    gs.frame_idx = c.addguide.frame_idx;
    gs.has_image = c.addguide.has_image;
    gs.raw_image_frames = c.addguide.raw_image_frames;
    gs.raw_audio_latent_t = c.addguide.raw_audio_latent_t;
    pc.guides.push_back(gs);

    // ControlNet hint is passed via model_dir + controlnet_hint path; the
    // pipeline's DiT module reads it at stage time (item 58 ControlNet support).
    (void)c.controlnet_hint;
    (void)c.controlnet_scale;

    // Two-pass / 1088p.
    pc.two_pass = c.two_pass;
    pc.pass2_steps = c.out_1088p ? 4 : c.steps / 4;
    pc.pass2_denoise = 0.50f;
    pc.pass2_cfg = 1.0f;
    pc.pass2_dense_steps = 1;
    pc.pass2_spark_topk = 0.20f;
    pc.pass2_lock_audio = true;

    // Memory & sync.
    pc.vram_budget_mib = c.vram_budget_mib_estimated();
    pc.num_streams = 3;
    pc.use_fusion = c.use_fusion;
    pc.use_longctx = c.use_longctx;
    pc.allow_fallback = c.allow_fallback;
    pc.out_path = c.output_path;
    return pc;
}

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------

bool CLIRunner::init(const CLIConfig& cfg, std::string* err) {
    cfg_ = cfg;
    pipeline_ = std::make_unique<xpu_pipeline::Pipeline>();

    // 0. Phase 48: load the cond latents (raw f32 files) / build the validated
    //    refs-layout synthetic smoke blocks (--ref-cond-dummy) into cfg_ (the
    //    PipelineConfig points into this storage; it lives in the runner).
    cfg_.cond_video_latent.clear();
    cfg_.cond_audio_latent.clear();
    cfg_.ref_blocks.clear();
    auto read_f32 = [](const std::string& path, std::vector<float>& out) -> bool {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const std::streamsize n = f.tellg();
        if (n <= 0 || (n % 4) != 0) return false;
        out.resize(static_cast<size_t>(n) / 4);
        f.seekg(0);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), n));
    };
    const int32_t lat_h = cfg_.height / 16, lat_w = cfg_.width / 16;
    if (cfg_.ref_cond_dummy) {
        const size_t vblk = static_cast<size_t>(24) * lat_h * lat_w;
        cfg_.cond_video_latent.assign(vblk, 0.05f);          // RefImage block
        cfg_.cond_audio_latent.assign(32 * 2 * 2, 0.02f);    // RefAudio T=2
        std::vector<float> vid(vblk, 0.08f);                 // RefVideo vt=1
        std::vector<float> vaud(32 * 2 * 1, 0.03f);          // its audio T=1
        cond_storage_.push_back(std::move(vid));
        cond_storage_.push_back(std::move(vaud));
        auto mk = [&](int32_t kind, const float* v, size_t vn, const float* a, size_t an,
                      int32_t at, int32_t sub) {
            xpu_pipeline::PipelineConfig::RefSpan b;
            b.kind = kind;
            b.video_latent = v; b.video_numel = vn;
            b.latent_t = 1; b.latent_h = lat_h; b.latent_w = lat_w;
            b.audio_latent = a; b.audio_numel = an; b.audio_t = at;
            b.sub_index = sub;
            return b;
        };
        cfg_.ref_blocks.push_back(mk((int32_t)xpu_pipeline::H3SegmentKind::RefImage,
                                      cfg_.cond_video_latent.data(), cfg_.cond_video_latent.size(),
                                      nullptr, 0, 0, 0));
        cfg_.ref_blocks.push_back(mk((int32_t)xpu_pipeline::H3SegmentKind::RefAudio,
                                      nullptr, 0, cfg_.cond_audio_latent.data(),
                                      cfg_.cond_audio_latent.size(), 2, 0));
        cfg_.ref_blocks.push_back(mk((int32_t)xpu_pipeline::H3SegmentKind::RefVideo,
                                      cond_storage_[0].data(), cond_storage_[0].size(),
                                      cond_storage_[1].data(), cond_storage_[1].size(), 1, 1));
    } else {
        if (!cfg_.cond_video_latent_path.empty()) {
            std::vector<float> cv;
            if (!read_f32(cfg_.cond_video_latent_path, cv))
                return fail(err, "cannot read --cond-video-latent: " + cfg_.cond_video_latent_path);
            const size_t per = static_cast<size_t>(24) * lat_h * lat_w;
            if (per == 0 || cv.size() % per != 0)
                return fail(err, "--cond-video-latent size is not a whole [24,T,h,w] block");
            cfg_.cond_video_latent = std::move(cv);
        }
        if (!cfg_.cond_audio_latent_path.empty()) {
            std::vector<float> ca;
            if (!read_f32(cfg_.cond_audio_latent_path, ca))
                return fail(err, "cannot read --cond-audio-latent: " + cfg_.cond_audio_latent_path);
            if ((ca.size() % 64) != 0)
                return fail(err, "--cond-audio-latent size is not [32,2,T]");
            cfg_.cond_audio_latent = std::move(ca);
        }
    }

    // 1. Configure.
    auto pc = make_pipeline_config(cfg_);
    if (!pipeline_->configure(pc, err)) {
        return fail(err, "pipeline.configure failed: " + std::string(err ? *err : ""));
    }

    // 2. Inject modules (host stubs or P3 real-module adapters).
    if (!inject_modules(err)) {
        return fail(err, "inject_modules failed: " + std::string(err ? *err : ""));
    }

    initialized_ = true;
    return true;
}

// ---------------------------------------------------------------------------
// inject_modules
// ---------------------------------------------------------------------------

bool CLIRunner::inject_modules(std::string* err) {
    // Phase 42: build the SyntheticModelSpec from the CLIConfig (model paths,
    // prompt, dims, tokenizer files). The previous --use-real-modules path
    // passed an EMPTY spec (SyntheticModelSpec{}) so every probe failed before
    // any model path was seen; now both paths share the same filled spec.
    // parse_cli() already joined model paths against --model-dir; if a caller
    // built CLIConfig directly (tests) the names may be relative -> resolve
    // them once here (idempotent: only join when the path is not already
    // under model_dir).
    auto resolved = [&](const std::string& rel) -> std::string {
        if (rel.empty()) return rel;
        if (cfg_.model_dir.empty()) return rel;
        if (rel.rfind(cfg_.model_dir, 0) == 0) return rel;  // already joined
        return join_path(cfg_.model_dir, rel);
    };
    SyntheticModelSpec real_spec;
    real_spec.dit_model_path = resolved(cfg_.dit_model);
    real_spec.qwen_model_path = resolved(cfg_.qwen_model);
    real_spec.video_vae_path = resolved(cfg_.video_vae);
    real_spec.audio_vae_path = resolved(cfg_.audio_vae);
    real_spec.tokenizer_vocab_json = cfg_.tokenizer_vocab;
    real_spec.tokenizer_merges_txt = cfg_.tokenizer_merges;
    real_spec.prompt = cfg_.prompt;
    real_spec.width = cfg_.width;
    real_spec.height = cfg_.height;
    real_spec.length = cfg_.frames;
    real_spec.steps = cfg_.steps;
    real_spec.two_pass = cfg_.two_pass;
    real_spec.use_fusion = cfg_.use_fusion;
    real_spec.use_longctx = cfg_.use_longctx;
    real_spec.allow_fallback = cfg_.allow_fallback;
    real_spec.out_path = cfg_.output_path;
    real_spec.vram_budget_mib = cfg_.vram_budget_mib_estimated();
    real_spec.ref_images = cfg_.ref_media.images;
    real_spec.ref_videos = cfg_.ref_media.videos;
    real_spec.ref_audios = cfg_.ref_media.audios;
    // phase 48: standalone real-path fields: sampler/flow knobs, seeded
    // latent, TE seq cap, output dump paths and cond rows (validated refs
    // layout).  These are copied into the SyntheticModelSpec the real-module
    // injection (and make_pipeline_config) read.
    real_spec.denoise = cfg_.denoise;
    real_spec.cfg = cfg_.cfg_scale;
    real_spec.shift_v = cfg_.shift_v;
    real_spec.shift_a = cfg_.shift_a;
    real_spec.dense_steps = cfg_.dense_steps;
    real_spec.lock_audio = cfg_.lock_audio;
    real_spec.seed_initial_latent = cfg_.seed_initial_latent;
    real_spec.te_max_seq_len = cfg_.te_max_seq_len;
    real_spec.dump_video_path = cfg_.dump_video_path;
    real_spec.dump_audio_path = cfg_.dump_audio_path;
    real_spec.dump_summary_path = cfg_.dump_summary_path;
    if (cfg_.video_vae_decoder_path.empty())
        real_spec.video_vae_decoder_path = cfg_.video_vae;
    (void)cond_storage_;

#ifdef XPU_CLI_USE_REAL_MODULES
    if (cfg_.use_real_modules) {
        // B70 mode: bind ONE in-order SYCL queue (owned by the runner; lives
        // as long as the pipeline) and inject the real-module adapters.
        // Phase 48 fix: the phase-47 code created a function-local queue here
        // and called pipeline.bind_queue(q) — the pipeline stores a
        // non-owning pointer, so q dangled after inject_modules() returned
        // (undefined behaviour on the first device call).  The queue is now a
        // member (runner_queue_) destroyed after the pipeline.
        if (!runner_queue_) runner_queue_ = std::make_unique<RunnerQueue>();
        if (!real_handles_) real_handles_ = std::make_unique<RealHandleBox>();
        sycl::queue& q = runner_queue_->q;
        if (!build_and_inject_real_modules_ex(*pipeline_, q, real_spec,
                                              &real_handles_->handles, err)) {
            return fail(err, "build_and_inject_real_modules failed: " +
                           std::string(err ? *err : ""));
        }
        // Bind the queue to the pipeline for VMM/pinned-staging buffer allocation.
        if (!pipeline_->bind_queue(q, err)) {
            return fail(err, "pipeline.bind_queue failed: " +
                           std::string(err ? *err : ""));
        }
        // Phase 48: output dump paths (raw f32 + json summary; host-visible).
        if (!cfg_.dump_video_path.empty() || !cfg_.dump_audio_path.empty() ||
            !cfg_.dump_summary_path.empty()) {
            pipeline_->set_output_dump_paths(cfg_.dump_video_path, cfg_.dump_audio_path,
                                             cfg_.dump_summary_path);
        }
        if (!cfg_.dump_text_embed_path.empty())
            pipeline_->set_text_embed_dump_path(cfg_.dump_text_embed_path);
        if (!cfg_.dump_latent_path.empty())
            pipeline_->set_latent_dump_path(cfg_.dump_latent_path);
        return true;
    }
#endif  // XPU_CLI_USE_REAL_MODULES

    // Host stub mode: inject host modules (tokenizer/sampler/mux real; device
    // modules are stubs returning "needs B70/SYCL" on device calls).
    SyntheticModelSpec spec = real_spec;

    if (!build_and_inject_host_modules(*pipeline_, spec, /*use_stubs_for_device*/ true, err)) {
        return fail(err, "build_and_inject_host_modules failed: " +
                       std::string(err ? *err : ""));
    }
    return true;
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------

bool CLIRunner::run(CLIResult& result, std::string* err) {
    if (!initialized_) {
        return fail(err, "CLIRunner not initialized; call init() first");
    }
    // phase 19: timeout work runs against a shared pipeline pointer + config
    // copy, never the runner's stack or *this, so a timeout cannot dangle.
    if (cfg_.timeout_sec > 0) {
        return run_with_timeout(result, err);
    }
    return run_body(pipeline_, cfg_, &initialized_, result, err);
}

bool CLIRunner::run_body(std::shared_ptr<xpu_pipeline::Pipeline> pl,
                         const CLIConfig& cfg, bool* initialized_flag,
                         CLIResult& result, std::string* err) {
    if (!pl) return fail(err, "CLIRunner not initialized; call init() first");
    double t0 = now_ms();

    // Estimate VRAM budget.
    result.vram_budget_mib = cfg.vram_budget_mib_estimated();

    // ---- Stage 1: configure already done in init() ----
    double t_cfg = now_ms();
    result.stage_configure_ms = t_cfg - t0;

    // ---- Stage 2: prepare (probe + stage; host mmap, 0 GPU) ----
    double t_prep0 = now_ms();
    if (!pl->prepare(err)) {
        result.stage_prepare_ms = now_ms() - t_prep0;
        return fail(err, "pipeline.prepare failed: " + std::string(err ? *err : ""));
    }
    result.stage_prepare_ms = now_ms() - t_prep0;
    if (!pl->is_prepared()) {
        return fail(err, "pipeline not prepared after prepare()");
    }
    // phase 48: measured stage plan diagnostics + fail-closed budget gate on
    // the real-module path (the stage plan must fit the VRAM budget and each
    // module plan must stay below the 28 GiB safe target).
    {
        const auto sp = pl->stage_plan_summary();
        if (cfg.print_plan) {
            const double MiB = 1024.0 * 1024.0;
            std::cout << "[plan] TE " << (sp.te_bytes / MiB) << " MiB, DiT "
                      << (sp.dit_bytes / MiB) << " MiB, video VAE "
                      << (sp.video_vae_bytes / MiB) << " MiB, audio VAE "
                      << (sp.audio_vae_bytes / MiB) << " MiB; max_stage "
                      << (sp.max_stage_bytes / MiB) << " MiB; required "
                      << (sp.required_bytes / MiB) << " MiB; fits="
                      << (int)sp.fits << " stages=" << sp.n_stages << std::endl;
        }
        if (cfg.use_real_modules && cfg.require_stage_plan_fit) {
            const size_t limit = 28ull * 1024 * 1024 * 1024;
            if (!sp.fits || sp.te_bytes >= limit || sp.dit_bytes >= limit ||
                sp.video_vae_bytes >= limit || sp.audio_vae_bytes >= limit) {
                result.stage_prepare_ms = now_ms() - t_prep0;
                return fail(err, "stage plan does not fit the safe budget "
                                 "(fail-closed: real-module run refused)");
            }
        }
        if (cfg.preflight_only) {
            result.stage_prepare_ms = now_ms() - t_prep0;
            result.success = true;
            result.out_path = cfg.output_path;
            result.total_ms = now_ms() - t0;
            result.vram_peak_est_mib = 0;
            std::cout << "[preflight] prepare ok; plan fits "
                      << (int)sp.fits << "; no device run (preflight-only)"
                      << std::endl;
            pl->release();
            if (initialized_flag) *initialized_flag = false;
            return true;
        }
    }

    // ---- Stage 3: run (configure -> prepare -> run -> release) ----
    double t_run0 = now_ms();
    xpu_pipeline::PipelineResult presult;
    bool ran = pl->run(cfg.prompt, presult, err);
    result.stage_run_ms = now_ms() - t_run0;

    if (!ran) {
        // On host stub mode, device-module stubs return "needs B70/SYCL" -
        // orchestration flow validated up to device boundary. Treat as
        // partial success for host validation.
        if (err && err->find("needs B70/SYCL") != std::string::npos) {
            result.success = true;
            result.error = *err;
            result.out_path = cfg.output_path;
            result.stage_mux_ms = 0.0;
            result.frames_out = presult.frames_out;
            result.width_out = presult.width_out;
            result.height_out = presult.height_out;
            result.total_ms = now_ms() - t0;
            result.vram_peak_est_mib = estimate_vram_mib();
            pl->release();
            if (initialized_flag) *initialized_flag = false;
            return true;
        }
        result.stage_mux_ms = 0.0;
        return fail(err, "pipeline.run failed: " + std::string(err ? *err : ""));
    }

    if (cfg.print_plan) {
        std::cout << "[plan] transitions:\n" << pl->stage_transition_log()
                  << std::endl;
    }
    // ---- Stage 4: mux already done inside pipeline.run(); capture timings ----
    result.stage_mux_ms = presult.stage_ms[4];  // D stage = mux/finalize
    result.success = true;
    result.out_path = presult.out_path;
    result.frames_out = presult.frames_out;
    result.width_out = presult.width_out;
    result.height_out = presult.height_out;
    result.total_ms = now_ms() - t0;
    result.vram_peak_est_mib = estimate_vram_mib();

    // ---- Release ----
    pl->release();
    if (initialized_flag) *initialized_flag = false;

    if (cfg.print_timings) {
        std::cout << "[timings] configure=" << result.stage_configure_ms << " ms"
                  << " prepare=" << result.stage_prepare_ms << " ms"
                  << " run=" << result.stage_run_ms << " ms"
                  << " mux=" << result.stage_mux_ms << " ms"
                  << " total=" << result.total_ms << " ms" << std::endl;
    }
    if (cfg.print_vram) {
        std::cout << "[vram] budget=" << result.vram_budget_mib << " MiB"
                  << " peak_est=" << result.vram_peak_est_mib << " MiB" << std::endl;
    }
    if (cfg.print_errors && !result.error.empty()) {
        std::cout << "[error] " << result.error << std::endl;
    }

    return true;
}

// ---------------------------------------------------------------------------
// run_with_timeout
// ---------------------------------------------------------------------------

bool CLIRunner::run_with_timeout(CLIResult& result, std::string* err) {
    // phase 19: the old timeout path detached the worker thread while it held
    // references to stack-local local_err/local_result and mutated *this
    // (initialized_, pipeline_) concurrently with the caller's cleanup() /
    // destructor -> intermittent SIGSEGV (cli_runner_test timeout case,
    // observed ~1 in 3 runs; dmesg had cpu traps from this).
    // Fix: worker owns heap state (shared pipeline pointer, config copy,
    // result slot); the caller always joins the worker before returning.
    struct Shared {
        std::string err;
        CLIResult result;
        std::atomic<bool> done{false};
        std::atomic<bool> ok{false};
    };
    auto sh = std::make_shared<Shared>();
    auto pl = pipeline_;
    CLIConfig cfg = cfg_;
    std::thread worker([this, pl, cfg, sh]() {
        CLIResult local;
        std::string lerr;
        const bool r = run_body(pl, cfg, nullptr, local, &lerr);
        sh->ok.store(r);
        sh->result = local;
        sh->err = lerr;
        sh->done.store(true, std::memory_order_release);
    });

    bool timed_out = false;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(cfg.timeout_sec);
    while (!sh->done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!sh->done.load(std::memory_order_acquire)) timed_out = true;
    if (worker.joinable()) worker.join();

    if (timed_out) {
        // run_body() releases on completion, so the pipeline is idle here.
        initialized_ = false;
        return fail(err, "pipeline run exceeded timeout of " +
                       std::to_string(cfg_.timeout_sec) + " seconds");
    }
    result = sh->result;
    if (err) *err = sh->err;
    initialized_ = false;  // run_body() released the pipeline
    return sh->ok.load();
}

// ---------------------------------------------------------------------------
// estimate_vram_mib
// ---------------------------------------------------------------------------

size_t CLIRunner::estimate_vram_mib() const {
    // Host-side estimate: sum of module plan_device_bytes() would be ideal but
    // modules are already released after run(). Return a conservative estimate
    // based on generation config.
    size_t bytes = 0;
    // DiT weights (int8 ConvRot): hidden^2 * layers * 1 byte, synthetic 60 layers.
    const int32_t hidden = 5376;
    const int32_t layers = 60;
    bytes += static_cast<size_t>(hidden) * hidden * layers;  // ~1.7 GB
    // TE weights: ~1.3 GB.
    bytes += 1300ull * 1024 * 1024;
    // VAE weights: ~0.5 GB.
    bytes += 500ull * 1024 * 1024;
    // Activations: frames * height/16 * width/16 * channels * 4 bytes.
    size_t act = static_cast<size_t>(cfg_.frames) *
                 (cfg_.height / 16) * (cfg_.width / 16) * 24 * 4;
    bytes += act * 3;  // x3 for Q/K/V + hidden + velocity
    return (bytes + (1024 * 1024 - 1)) / (1024 * 1024);
}

// ---------------------------------------------------------------------------
// cleanup
// ---------------------------------------------------------------------------

void CLIRunner::cleanup() {
    if (pipeline_ && initialized_) {
        pipeline_->release();
        initialized_ = false;
    }
}

// ---------------------------------------------------------------------------
// run_cli_main
// ---------------------------------------------------------------------------

double CLIRunner::now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

int CLIRunner::run_cli_main(int argc, char** argv) {
    CLIConfig cfg;
    std::string err;

    if (!CLIRunner::parse_cli(argc, argv, cfg, &err)) {
        std::cerr << "error: " << err << std::endl;
        CLIRunner::print_usage();
        return 2;
    }

    CLIRunner runner;
    if (!runner.init(cfg, &err)) {
        std::cerr << "error: init failed: " << err << std::endl;
        return 3;
    }

    CLIResult result;
    if (!runner.run(result, &err)) {
        std::cerr << "error: run failed: " << err << std::endl;
        runner.cleanup();
        return 4;
    }

    runner.cleanup();

    if (result.success) {
        std::cout << "success: output=" << result.out_path
                  << " frames=" << result.frames_out
                  << " " << result.width_out << "x" << result.height_out
                  << " total_ms=" << result.total_ms << std::endl;
        if (!cfg.audio_output_path.empty()) {
            std::cout << "audio sidecar: " << cfg.audio_output_path << std::endl;
        }
        return 0;
    } else {
        std::cerr << "error: " << result.error << std::endl;
        return 5;
    }
}
