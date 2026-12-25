// pipeline_integration.hpp — xuan-XPU host-side standalone pipeline integration
// program header.
//
// Wires delivered host-only modules (items 35/40/42/44) into the item 33
// pipeline skeleton abstract interfaces (module_interfaces.hpp) and drives
// configure → prepare → run → release with synthetic data for host-only
// validation (no DPC++, no B70, no GPU).
//
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
// and xuan-XPU pipeline skeleton (item 33).
//
// PROTOTYPE: pure host C++20, compiles with g++ -std=c++20; SYCL device bodies
// live in per-module prototypes; host stubs mark B70/SYCL-required methods.
//
// Safety rules: kernels see device pointers only (stubs treat device pointers as
// host-accessible for validation); weights copied once via pinned staging; single
// kernel <= 98,304 work-items; no weight overcommit; existing xpu/ paths untouched.
#pragma once

#include "xpu_pipeline.hpp"   // item 33 skeleton: Pipeline, PipelineConfig, PipelineResult

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>
#include <functional>

// ---------------------------------------------------------------------------
// Integration program: wires all delivered modules into the pipeline skeleton.
// ---------------------------------------------------------------------------

namespace xpu_pipeline_integration {

// The pipeline skeleton types live in namespace xpu_pipeline (item 33).
using xpu_pipeline::Pipeline;
using xpu_pipeline::PipelineConfig;
using xpu_pipeline::PipelineResult;

// Synthetic model spec for host-only testing (no real weights needed).
struct SyntheticModelSpec {
    std::string dit_model_path;       // placeholder (not loaded on host)
    std::string qwen_model_path;      // placeholder
    std::string video_vae_path;       // placeholder
    std::string audio_vae_path;       // placeholder
    std::string tokenizer_vocab_json; // public vocab.json (optional; stub if missing)
    std::string tokenizer_merges_txt; // public merges.txt (optional; stub if missing)
    std::string prompt = "a synthetic test video";
    std::vector<std::string> ref_images;   // public ref image paths
    std::vector<std::string> ref_videos;   // public ref video paths
    std::vector<std::string> ref_audios;   // public ref audio paths
    int32_t width = 1344, height = 768, length = 124;
    int32_t steps = 20;
    float denoise = 1.0f, cfg = 1.0f;
    float shift_v = 12.0f, shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool two_pass = false;
    // two-pass second-stage parameters (mirror PipelineConfig::pass2_*)
    int32_t pass2_steps = 4;
    float pass2_denoise = 0.50f;
    float pass2_cfg = 1.0f;
    int32_t pass2_dense_steps = 1;
    float pass2_spark_topk = 0.20f;
    bool pass2_lock_audio = true;
    bool use_fusion = true;
    bool use_longctx = true;
    bool allow_fallback = false;
    bool use_real_modules = false;   // P3: use real module adapters (needs
                                     // XPU_PIPELINE_USE_REAL_MODULES + B70)
    std::string out_path = "/tmp/xpu_pipeline_test_out.mp4";
    size_t vram_budget_mib = 32768;
    // phase 47 (item 134): real-module injection switches (build_and_inject_
    // real_modules_ex).  use_real_dit: inject RealDiTAdapter(&P6DiTBackend)
    // (needs the B70 SYCL runtime TU + libp13bdit.so; the host build fails
    // closed on a null p6dit_runtime()); use_real_video_decoder: also inject
    // the xpu-av-vd VideoVaeDecoderXpu adapter as the pipeline video decoder
    // (IVideoVaeDecoder) via set_video_vae_decoder).
    bool use_real_dit = true;
    bool use_real_video_decoder = true;
    // phase 47: optional per-run output dump paths (raw f32 + json summary).
    std::string dump_video_path, dump_audio_path, dump_summary_path;
    // phase 47: the video VAE decoder checkpoint (xpu-av-vd VideoVaeDecoderXpu
    // needs the video VAE safetensors with the decoder weights: the fp16
    // vendor file minimax_h3_video_vae_fp16.safetensors is what the decoder
    // probe accepts; empty => falls back to video_vae_path).  The IVideoVae
    // (encoder) path keeps video_vae_path.
    std::string video_vae_decoder_path;
    // phase 47: Ref2VA condition inputs for the DiT (cond rows): cond video
    // latent [24,T,h,w] (one CondVideo block, same geometry as the target
    // latent) and cond audio latent [32,2,T_a] (one RefAudio block).  Empty =>
    // plain T2VA (implicit [text | audio | video] layout).  When non-empty the
    // pipeline adds the CondVideo/RefAudio segments after the text rows and
    // passes the latents to the DiT (IDiT::forward_step_cfg_audio
    // cond_video_device/cond_audio_device + segments + n_segments).
    std::vector<float> cond_video_latent;
    std::vector<float> cond_audio_latent;
    int32_t cond_video_t = 0, cond_video_h = 0, cond_video_w = 0;
    int32_t cond_video_sub_index = 0;   // CondVideo keyframe index (RoPE)
    int32_t cond_audio_t = 0;   // RefAudio T (rows = 2*T)
    size_t cond_video_numel = 0;   // 0 => cond_video_latent.size()
    size_t cond_audio_numel = 0;   // 0 => cond_audio_latent.size()
    // phase 47: deterministic seeded initial latent for a gated smoke (zero =>
    // zero init, the pipeline default; the smoke sets a small deterministic
    // pattern so the velocity/state is not trivially zero).
    bool seed_initial_latent = false;
    // phase 48: deterministic seed for the seeded initial latent (0 = phase-47
    // fixed pattern; nonzero = seeded splitmix64 pattern).
    uint64_t seed = 0;
    // phase 47: TE workspace seq cap (Qwen3VLEncoderXpu set_max_seq_len) —
    // 0 = checkpoint default (6144 -> 27.70 GiB plan).  A minimal standalone
    // sample sets a small value (e.g. 32 -> 24.51 GiB plan).
    int32_t te_max_seq_len = 0;
    // phase 48 (item 136): refs-style cond blocks (validated p6_layout refs:
    // ref_img / ref_video / ref_audio + keyframe cond / cond_audio blocks).
    // When non-empty the pipeline builds the packed layout
    // [text | keyframe cond blocks | ref blocks | audio | video] with the
    // validated refs cursor rules (replaces the phase-47 CondVideo+RefAudio
    // pair).  Same block struct as PipelineConfig::RefSpan.
    std::vector<xpu_pipeline::PipelineConfig::RefSpan> ref_blocks;
    // phase 48: CLI-facing switches for the standalone real path: per-run
    // output dump paths are already in dump_* above; seed_initial_latent is
    // above; the CLI sets them from flags (--dump-*, --seed-initial-latent).
};

// Build a PipelineConfig from a SyntheticModelSpec.
PipelineConfig make_pipeline_config(const SyntheticModelSpec& spec);

// Build all host module implementations and inject into the pipeline.
//   use_stubs_for_device: if true, TE/VAE/DiT/attention/fusion use host stubs
//                         (return "needs B70/SYCL" errors); if false, real
//                         module prototypes are used where available.
// Returns true if all modules injected; err set on failure.
bool build_and_inject_host_modules(Pipeline& pipeline,
                                   const SyntheticModelSpec& spec,
                                   bool use_stubs_for_device,
                                   std::string* err);

// ---------------------------------------------------------------------------
// P3: build real-module adapters (Qwen3VL TE / Video VAE encoder / Audio VAE)
// and inject into the pipeline, binding a sycl::queue. Only available when
// XPU_PIPELINE_USE_REAL_MODULES is defined; device modules remain partial
// (encode/decode kernels need B70/SYCL).
// ---------------------------------------------------------------------------
#ifdef XPU_PIPELINE_USE_REAL_MODULES
bool build_and_inject_real_modules(Pipeline& pipeline, sycl::queue& q,
                                   const SyntheticModelSpec& spec,
                                   std::string* err);
#endif  // XPU_PIPELINE_USE_REAL_MODULES

// Run the full integration flow: configure → prepare → run → release.
// Returns PipelineResult; err set on failure. On host-only build, run() will
// reach as far as the stubs allow (tokenize/sampler succeed; device modules
// return "needs B70/SYCL").
bool run_integration(const SyntheticModelSpec& spec,
                     PipelineResult& result,
                     std::string* err);

// ---------------------------------------------------------------------------
// Conditioning integrator (items 40 + 42 + 44).
//
// Wires preprocess packed layout + conditioning module + elementwise ops to
// produce conditioning inputs consumed by DiT::forward_step().
// ---------------------------------------------------------------------------

struct ConditioningInputs {
    // Text embed [B, L_txt, hidden] (bf16, device or host-accessible for validation)
    std::vector<float> text_embed;      // f32 host copy for validation
    int32_t text_len = 0;
    int32_t hidden_size = 0;
    // Cond video/audio latents (device or host-accessible)
    std::vector<float> cond_video_latent;   // [1, 24, T, H/16, W/16] f32
    std::vector<float> cond_audio_latent;   // [1, 32, 2, Ta] f32
    int32_t cond_video_t = 0, cond_video_h = 0, cond_video_w = 0;
    int32_t cond_audio_t = 0;
    // Packed layout segments (H3SegmentDesc flat [start,stop,kind,sub] x n)
    std::vector<int32_t> segments;
    int32_t n_segments = 0;
};

// Build conditioning inputs from prompt + ref media specs using items 40/42/44.
//   text        : user prompt
//   ref_images  : ref image paths (public)
//   ref_videos  : ref video paths (public)
//   ref_audios  : ref audio paths (public)
//   target_w/h/t: target generation dims
// Returns true and fills inputs; err on failure.
bool build_conditioning_inputs(const std::string& text,
                               const std::vector<std::string>& ref_images,
                               const std::vector<std::string>& ref_videos,
                               const std::vector<std::string>& ref_audios,
                               int32_t target_w, int32_t target_h, int32_t target_t,
                               ConditioningInputs& out,
                               std::string* err = nullptr);

}  // namespace xpu_pipeline_integration
