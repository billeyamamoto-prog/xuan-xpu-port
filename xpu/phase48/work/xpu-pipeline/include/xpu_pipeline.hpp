// xpu_pipeline.hpp — xuan-XPU standalone pipeline orchestrator public API.
//
// Orchestrates the standalone modules (TE, DiT, video/audio VAE encode/decode,
// Ref2VA/AddGuide conditioning, bf16 attention, long-context two-pass, fusion
// kernels, sampler, mux) into a single pipeline that does not depend on
// owner ComfyUI/torch at runtime (only on public model weights / tokenizer
// files). Original code, Apache-2.0.
//
// PROTOTYPE: this environment has no DPC++ compiler / Arc B70, so the SYCL /
// device portions are NOT compiled. Host-side configuration and the module
// orchestration skeleton are standard C++20 and compile standalone; the actual
// device launches live in the per-module prototypes (items 17/23/25/26/27/30/31).
//
// Safety rules: kernels see device pointers only; weights copied once via
// pinned staging; single kernel <= 98,304 work-items; no overcommit; existing
// dense/p10/ComfyUI paths untouched (fallback only).
#pragma once

#include "module_interfaces.hpp"

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>

// phase 47: under a real SYCL compiler (icpx -fsycl defines SYCL_LANGUAGE_VERSION)
// the oneAPI headers already declare sycl::queue (sycl::_V1::queue + using
// namespace _V1); a competing forward declaration in namespace sycl makes the
// name ambiguous.  Only forward-declare in host builds (no SYCL headers).
#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>   // real SYCL compiler: sycl::queue already declared
#else
namespace sycl {
class queue;  // forward declaration; full definition in sycl_compat.hpp / <sycl/sycl.hpp>
}
#endif

namespace xpu_pipeline {

// ---------------------------------------------------------------------------
// Pipeline configuration
// ---------------------------------------------------------------------------

struct PipelineConfig {
    // ---------- Public model / tokenizer paths (no private data) ----------
    std::string dit_model_path;       // int8 ConvRoT DiT safetensors
    std::string qwen_model_path;      // Qwen3-VL TE safetensors
    std::string video_vae_path;       // video VAE safetensors
    std::string audio_vae_path;       // audio VAE safetensors
    std::string tokenizer_path;       // public Qwen BPE tokenizer

    // ---------- Generation parameters ----------
    int32_t width = 1344;
    int32_t height = 768;
    int32_t length = 124;             // frames; auto-snaps to 17k+5 series
    int32_t steps = 20;
    float denoise = 1.0f;
    float cfg = 1.0f;
    std::string prompt;
    std::string negative_prompt;
    int32_t text_len = 128;
    int32_t neg_text_len = 32;

    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;

    // Ref2VA / AddGuide conditioning
    struct GuideSpec {
        int32_t frame_idx = 0;
        bool has_image = false;
        int32_t raw_image_frames = 1;
        int32_t raw_audio_latent_t = 0;
        const float* video_latent = nullptr;
        size_t video_numel = 0;
        const float* audio_latent = nullptr;
        size_t audio_numel = 0;
    };
    std::vector<GuideSpec> guides;
    // phase 47: deterministic small initial latent pattern (gated smoke only;
    // false = zero-init).
    bool seed_initial_latent = false;
    // phase 48: deterministic seed for the seeded initial latent.  0 = the
    // phase-47 fixed pattern (0.05f * ((i%11)-5)); nonzero = a deterministic
    // PRNG pattern derived from the seed (reproducible across runs and
    // processes — the same seed reproduces the exact same latent).
    uint64_t seed = 0;
    // phase 47 (item 134): Ref2VA / FL2VA condition latents for the packed
    // layout cond rows: one CondVideo latent [24, T_c, H/16, W/16] (C-major,
    // same geometry as the target video latent; a keyframe or a ref image /
    // ref video frame block) and one RefAudio latent [32, 2, T_a] (C-major,
    // channel-major stereo — same layout as the target audio latent).  These
    // are host pointers (copied into the cond buffers at run() start; the
    // sampler never mutates them — they are conditioning inputs, not targets).
    // Empty => plain T2VA (implicit [text | audio | video] layout, no cond
    // rows).  When set, the DiT gets the segments [text | CondVideo |
    // RefAudio | audio | video] and cond_video/cond_audio pointers via
    // IDiT::forward_step_cfg_audio (P6DiTBackend embeds them with
    // embed_batch(0)/(1), cond labels max(t_v,0.999) / max(t_a,1.0)).
    const float* cond_video_latent = nullptr;
    size_t cond_video_numel = 0;
    int32_t cond_video_t = 0, cond_video_h = 0, cond_video_w = 0;
    int32_t cond_video_sub_index = 0;   // CondVideo keyframe index (RoPE cond_t)
    const float* cond_audio_latent = nullptr;
    size_t cond_audio_numel = 0;
    int32_t cond_audio_t = 0;           // RefAudio latent T (rows = 2*T)
    // phase 48 (item 136): refs-style cond blocks for the validated p6_layout
    // refs cursor rule (Ref2VA): the fields above describe one keyframe-style
    // CondVideo block + one RefAudio block (phase 47 path); a caller that
    // wants the validated refs layout (ref_img / ref_video / ref_audio blocks
    // that advance the refs cursor) supplies a list of blocks here instead.
    // Each block: kind = the H3SegmentKind code (CondVideo=1, RefAudio=2,
    // RefVideo=5, RefImage=6, CondAudio=7); video_latent is [24, T, h, w] for
    // the video kinds (CondVideo/RefImage/RefVideo), audio_latent is
    // [32, 2, T] for the audio kinds (RefAudio/CondAudio) and for a RefVideo
    // block's ref-audio rows (audio_t = ref_audio_t).  sub_index = the
    // keyframe resolved frame index for CondVideo/CondAudio and the ref audio
    // latent T for RefVideo.  The blocks are placed in the packed layout
    // order: keyframe blocks first, then ref blocks (p6_layout
    // [text | keyframe cond | ref blocks | audio | video]).
    struct RefSpan {
        int32_t kind = 0;                // H3SegmentKind numeric code
        const float* video_latent = nullptr;
        size_t video_numel = 0;
        int32_t latent_t = 0, latent_h = 0, latent_w = 0;
        const float* audio_latent = nullptr;
        size_t audio_numel = 0;
        int32_t audio_t = 0;
        int32_t sub_index = 0;
    };
    std::vector<RefSpan> ref_blocks;
    std::vector<std::string> ref_images;      // paths (public)
    std::vector<std::string> ref_videos;      // paths (public)
    std::vector<std::string> ref_audios;      // paths (public)
    enum class RefImageSizeMode { Match = 0, Max = 1 };
    RefImageSizeMode ref_image_size = RefImageSizeMode::Match;

    // Two-pass (544p B1 -> 3D upscale -> 1088p B2)
    bool two_pass = false;
    int32_t pass2_steps = 4;
    float pass2_denoise = 0.50f;
    float pass2_cfg = 1.0f;
    int32_t pass2_dense_steps = 1;
    float pass2_spark_topk = 0.20f;
    bool pass2_lock_audio = true;

    // ---------- Memory & synchronization ----------
    size_t vram_budget_mib = 32768;   // B70 32 GB
    int32_t num_streams = 3;          // compute / H2D / D2H
    bool use_fusion = true;           // item 31 fusion kernels
    bool use_longctx = true;          // item 30 Q-chunked flash attention
    bool allow_fallback = false;      // if true, fall back to ComfyUI/torch on
                                      // module failure (owner venv, read-only)
    std::string out_path;             // output MP4 path
};

// ---------------------------------------------------------------------------
// Pipeline result
// ---------------------------------------------------------------------------

struct PipelineResult {
    std::string out_path;             // produced MP4
    double stage_ms[5] = {0, 0, 0, 0, 0};  // A / B1 / C / B2 / D wall time
    double relL2_video_vs_gold = -1.0; // benchmark only
    double relL2_audio_vs_gold = -1.0;
    std::string error;
    int32_t frames_out = 0;
    int32_t width_out = 0;
    int32_t height_out = 0;
};

}  // namespace xpu_pipeline
