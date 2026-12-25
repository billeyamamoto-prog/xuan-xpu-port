// module_interfaces.hpp — xuan-XPU standalone pipeline module abstract interfaces.
//
// Defines the abstract C++ interfaces that each standalone module (TE, DiT,
// video/audio VAE encode/decode, conditioning, attention, sampler, mux) must
// implement. The pipeline orchestrator (xpu_pipeline.cpp) holds pointers to
// these interfaces and does not depend on any SYCL/XPU implementation detail.
// Implementations live in the per-module tarballs (items 17/23/25/26/27/30/31).
//
// Original code, Apache-2.0, derivative of xuan src/models/h3/ design
// (https://github.com/yixuzang01-design/xuan). PROTOTYPE: no DPC++/B70 here;
// host interfaces are standard C++20 and compile standalone; SYCL bodies are
// in the per-module prototypes.
//
// Safety rules honoured by implementations: kernels see device pointers only;
// weights copied once via pinned staging; single kernel <= 98,304 work-items;
// no overcommit; existing dense/p10/ComfyUI paths untouched (fallback only).
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <memory>
#include <functional>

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
// Common types
// ---------------------------------------------------------------------------

// phase 48: RefVideo / RefImage are the ref2va reference blocks (the
// validated p6_layout refs kinds: ref_img -> RefImage, ref_audio -> RefAudio,
// ref video / video_audio -> RefVideo; CondVideo stays the keyframe cond
// block).  Additive enum values (existing codes unchanged).
enum class H3SegmentKind : int32_t { Text = 0, CondVideo = 1, RefAudio = 2,
                                    Audio = 3, Video = 4, RefVideo = 5,
                                    RefImage = 6, CondAudio = 7 };

struct H3SegmentDesc {
    int32_t start = 0;
    int32_t stop = 0;
    int32_t kind_code = 0;
    int32_t sub_index = 0;
};

struct H3CondMetadata {
    int64_t seed = 0;
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    int32_t num_cond_videos = 0;
    int32_t num_cond_audios = 0;
    int32_t orig_t = 0;
    int32_t orig_h = 0;
    int32_t orig_w = 0;
    std::string stage = "544p";
};

struct H3SampleConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool reuse_kv = false;
};

// Stage result containers (host-visible metadata; tensor data lives on device
// via the caller's VMM pool unless copied out for mux).
struct VideoLatent {
    // [B, 24, T_lat, H/16, W/16] f32 on device (caller-owned buffer).
    float* device_ptr = nullptr;
    std::array<int64_t, 5> shape{1, 24, 0, 0, 0};
    bool device_owned = false;   // if true, pipeline frees on release
};
struct AudioLatent {
    // [B, 32, 2, T_a] f32 on device.
    float* device_ptr = nullptr;
    std::array<int64_t, 4> shape{1, 32, 2, 0};
    bool device_owned = false;
    // phase 43 (HostMux latent -> PCM gap): decoded PCM [B, 2, N] f32
    // host-visible (the audio VAE decode output).  The pipeline fills this
    // from IAudioVae::decode(); HostMux muxes PCM, not the latent.  When
    // null, mux falls back to the latent-shape placeholder and says so.
    const float* pcm = nullptr;
    int32_t pcm_channels = 0;   // 2 (stereo) for MiniMax-H3 audio
    int32_t pcm_samples = 0;    // samples per channel
};
struct Pixels {
    // [B, 3, T, H, W] f32 [0,1] on host (small enough for mux) or device.
    float* data = nullptr;
    std::array<int64_t, 5> shape{1, 3, 0, 0, 0};
    bool on_device = false;
    bool owned = false;
};

// ---------------------------------------------------------------------------
// Module interfaces (abstract)
// ---------------------------------------------------------------------------

// ---------- Tokenizer ----------
class ITokenizer {
public:
    virtual ~ITokenizer() = default;
    // Load public Qwen tokenizer (vocab + merges). Zero GPU calls.
    virtual bool load(const std::string& tokenizer_path, std::string* err) = 0;
    virtual bool encode(const std::string& text,
                        std::vector<int32_t>& token_ids,
                        std::string* err) const = 0;
    virtual int32_t vocab_size() const = 0;
    virtual bool is_loaded() const = 0;
};

// ---------- Text encoder (Qwen3-VL TE, item 23) ----------
class ITextEncoder {
public:
    virtual ~ITextEncoder() = default;
    // Probe safetensors (host mmap, 0 GPU).
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    // Device-memory plan for the given sequence/token shapes (bytes).
    virtual size_t plan_device_bytes(int32_t max_seq_len,
                                     int32_t max_tile_h,
                                     int32_t max_tile_w) const = 0;
    // Stage weights into caller-provided device buffer (single device copy).
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // Encode token ids [S] + mrope position_ids [3,S] -> hidden [S, hidden]
    // (bf16 on device; output pointer may be caller-provided device buffer).
    virtual bool encode(const int32_t* token_ids, int32_t S,
                        const int64_t* mrope_pos_3xs,
                        float* out_hidden_device, int32_t& out_hidden_size,
                        std::string* err) = 0;
    virtual int32_t hidden_size() const = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
    // phase 47 (item 134): the sequence length the TE workspace was sized for
    // (Qwen3VLEncoderXpu cfg_.max_seq_len; 0 = unknown => the pipeline's
    // latent-frame estimate is used).  plan_device_bytes(plan_seq_len()) is
    // the actual TE stage buffer requirement that stage() checks.
    virtual int32_t plan_seq_len() const { return 0; }
};

// ---------- Video VAE encode/decode (items 17/27) ----------
class IVideoVae {
public:
    virtual ~IVideoVae() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_device_bytes(int32_t max_seq_len,
                                     int32_t max_tile_h,
                                     int32_t max_tile_w) const = 0;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // Encode pixels [B,3,T,H,W] f32 [-1,1] -> latents [B,24,T/16,H/16,W/16] f32
    // (device; output may be caller buffer).
    virtual bool encode(const float* rgb_ncthw, int32_t num_frames,
                        int32_t height, int32_t width,
                        float* out_latent_device, int32_t& out_c,
                        int32_t& out_t, int32_t& out_h, int32_t& out_w,
                        std::string* err) = 0;
    // Decode latents [B,24,T/16,H/16,W/16] f32 -> pixels [B,3,T,H,W] f32 [0,1].
    virtual bool decode(const float* latent_ncthw, int32_t num_frames,
                        int32_t latent_h, int32_t latent_w,
                        float* out_rgb_device, std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ---------- Audio VAE encode/decode (item 27) ----------
class IAudioVae {
public:
    virtual ~IAudioVae() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_device_bytes(int32_t batch, int32_t stereo_ch,
                                     int32_t latent_frames) const = 0;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // Encode PCM f32 [B,2,N] -> audio latent [B,32,2,T_a] f32 (device).
    virtual bool encode(const float* pcm, int32_t num_samples,
                        float* out_latent_device, int32_t& out_c,
                        int32_t& out_stereo, int32_t& out_t,
                        std::string* err) = 0;
    // Decode audio latent -> PCM [B,2,T_a*800] f32 [-1,1] (device).
    virtual bool decode(const float* latent_device, int32_t batch,
                        int32_t stereo_ch, int32_t latent_frames,
                        float* out_pcm_device, std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ---------- DiT forward (items 26/30/31 + this skeleton) ----------
class IDiT {
public:
    virtual ~IDiT() = default;
    virtual bool probe(const std::string& safetensors_path, std::string* err) = 0;
    virtual size_t plan_device_bytes(int32_t max_seq_len,
                                     int32_t max_tile_h,
                                     int32_t max_tile_w) const = 0;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // One DiT step: hidden [S,hidden] + cond + timestep -> velocity [S,hidden]
    // (device). conditioning: text embed [B,Ltxt,hidden] + cond video/audio
    // latents + segment desc.
    virtual bool forward_step(const float* hidden_device,
                              const float* text_embed_device, int32_t text_len,
                              const float* cond_video_device,
                              const float* cond_audio_device,
                              const H3SegmentDesc* segments, int32_t n_segments,
                              float sigma_v, float sigma_a,
                              float t_v, float t_a,
                              float* out_velocity_device,
                              std::string* err) = 0;
    // phase 43 (CFG hook): CFG-aware step.  When cfg_scale > 1.0 and a
    // negative text embedding is supplied, the DiT evaluates the unconditional
    // branch too and returns v = v_pos + cfg_scale * (v_pos - v_neg); when CFG
    // is inactive (cfg_scale <= 1.0 or neg_text_embed == nullptr) this is
    // equivalent to forward_step().  lock_audio keeps the audio branch anchored
    // to the positive condition (Stage A cfg/lock_audio contract).
    //
    // Default implementation (additive, non-pure): call forward_step() twice
    // (positive and negative text condition) and blend.  Implementations that
    // can fuse the two branches (RealDiTAdapter -> backend) override it.
    // Existing IDiT implementations (HostDiT, DiTPlaceholder) keep compiling
    // unchanged: the default forwards to forward_step().
    virtual bool forward_step_cfg(const float* hidden_device,
                                  const float* text_embed_device,
                                  int32_t text_len,
                                  const float* neg_text_embed_device,
                                  int32_t neg_text_len,
                                  float cfg_scale, bool lock_audio,
                                  const float* cond_video_device,
                                  const float* cond_audio_device,
                                  const H3SegmentDesc* segments,
                                  int32_t n_segments,
                                  float sigma_v, float sigma_a,
                                  float t_v, float t_a,
                                  float* out_velocity_device,
                                  std::string* err) {
        (void)neg_text_embed_device;
        (void)neg_text_len;
        (void)cfg_scale;
        (void)lock_audio;
        return forward_step(hidden_device, text_embed_device, text_len,
                            cond_video_device, cond_audio_device, segments,
                            n_segments, sigma_v, sigma_a, t_v, t_a,
                            out_velocity_device, err);
    }

    // phase 43: latent geometry hook.  The IDiT::forward_step signature carries
    // raw pointers only (no numel); the pipeline sets the Stage A latent
    // geometry once before the sampling loop so adapters/backends know the
    // latent numel (needed for CFG blending and for velocity buffer sizing).
    // Default: no-op (existing implementations keep compiling unchanged).
    virtual void configure_latent_geometry(int32_t latent_t, int32_t latent_h,
                                           int32_t latent_w,
                                           size_t hidden_numel) {
        (void)latent_t;
        (void)latent_h;
        (void)latent_w;
        (void)hidden_numel;
    }

    // phase 45 (item 129): audio latent geometry hook (audio latent
    // [32, 2, T_a], audio_numel = 32*2*T_a floats).  Default no-op (existing
    // implementations keep compiling unchanged).
    virtual void configure_audio_geometry(int32_t audio_t, size_t audio_numel) {
        (void)audio_t;
        (void)audio_numel;
    }

    // phase 45 (item 129): audio velocity + CFG out pointer.  The phase-43
    // forward_step / forward_step_cfg carry ONE velocity output (the video
    // buffer).  This additive hook adds the audio velocity out (same layout
    // as the audio latent [32, 2, T_a], audio_numel floats) so the pipeline's
    // sampler can Euler-step the audio stream too.  Default implementation
    // delegates to forward_step_cfg() and ignores the audio out (existing
    // implementations keep compiling unchanged; callers detect audio support
    // via audio_velocity_supported()).  lock_audio keeps the audio stream
    // anchored to the positive branch (Stage A contract).
    virtual bool forward_step_cfg_audio(const float* hidden_device,
                                        const float* text_embed_device,
                                        int32_t text_len,
                                        const float* neg_text_embed_device,
                                        int32_t neg_text_len,
                                        float cfg_scale, bool lock_audio,
                                        const float* cond_video_device,
                                        const float* cond_audio_device,
                                        const H3SegmentDesc* segments,
                                        int32_t n_segments,
                                        float sigma_v, float sigma_a,
                                        float t_v, float t_a,
                                        float* out_velocity_device,
                                        float* out_audio_velocity_device,
                                        std::string* err) {
        (void)out_audio_velocity_device;
        return forward_step_cfg(hidden_device, text_embed_device, text_len,
                                neg_text_embed_device, neg_text_len,
                                cfg_scale, lock_audio,
                                cond_video_device, cond_audio_device,
                                segments, n_segments,
                                sigma_v, sigma_a, t_v, t_a,
                                out_velocity_device, err);
    }

    // phase 45: does this IDiT implementation fill the audio velocity out?
    // (RealDiTAdapter + a backend that supports meta.audio_numel > 0 => true;
    //  stubs / placeholders => false, audio velocity stays untouched.)
    virtual bool audio_velocity_supported() const { return false; }

    virtual int32_t hidden_size() const = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ---------- Attention (item 26) ----------
class IAttention {
public:
    virtual ~IAttention() = default;
    virtual bool probe(const std::string& /*config*/, std::string* err) = 0;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // Q,K,V [S,H,D] bf16 -> out [S,H,D] bf16 (device).
    virtual bool forward(const void* q, const void* k, const void* v,
                         void* out, int32_t S, int32_t H, int32_t D,
                         float attn_scale, bool causal,
                         std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ---------- Fusion kernels (item 31) ----------
class IFusion {
public:
    virtual ~IFusion() = default;
    virtual bool stage(void* device_buffer, size_t device_bytes,
                       std::string* err) = 0;
    // Fused MLP SwiGLU: gate/up GEMM -> SwiGLU -> ConvRot+quant ->
    // down_proj GEMM + residual.
    virtual bool fused_mlp_swiglu(const int8_t* act_q_i8,
                                  const float* act_scale,
                                  const int8_t* w_gate,
                                  const float* w_gate_scale,
                                  const int8_t* w_up,
                                  const float* w_up_scale,
                                  const int8_t* w_down,
                                  const float* w_down_scale,
                                  const float* x_residual_f32,
                                  float* out_f32,
                                  int32_t M, int32_t hidden, int32_t ffn,
                                  std::string* err) = 0;
    virtual bool is_staged() const = 0;
    virtual void release() = 0;
};

// ---------- Sampler scheduler (item 23; CPU-side Euler dual-clock) ----------
class ISampler {
public:
    virtual ~ISampler() = default;
    // Build sigma schedule + per-step timestep map (CPU).
    virtual bool build_schedule(const H3SampleConfig& cfg,
                                std::vector<float>& sigmas_v,
                                std::vector<float>& sigmas_a,
                                std::string* err) = 0;
    // One Euler step on host buffers (CPU; used for velocity_fn glue).
    virtual bool euler_step(float* video_x, const float* v_pred_video,
                            size_t video_numel, float sigma_v,
                            float sigma_v_next, float* audio_x,
                            const float* v_pred_audio, size_t audio_numel,
                            float sigma_a, float sigma_a_next,
                            bool lock_audio, std::string* err) = 0;
};

// ---------- Mux (item 17 av_mux_io / FFmpeg) ----------
class IMux {
public:
    virtual ~IMux() = default;
    // Mux video pixels + audio PCM -> MP4 (H.264+AAC).
    virtual bool mux(const Pixels& video, const AudioLatent& audio,
                     const std::string& out_path,
                     std::string* err) = 0;
};

// ---------------------------------------------------------------------------
// Pipeline configuration & result (full definition in xpu_pipeline.hpp;
// forward-declared here to avoid circular include)
// ---------------------------------------------------------------------------
struct PipelineConfig;
struct PipelineResult;

// ---------------------------------------------------------------------------
// Pipeline orchestrator
// ---------------------------------------------------------------------------

class StageBufferAllocator;   // stage_plan_manager.hpp (phase 43)
class IVideoVaeDecoder;       // stage_plan_manager.hpp (phase 47)

class Pipeline {
public:
    Pipeline();
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&);
    Pipeline& operator=(Pipeline&&);

    // Inject module implementations (pipeline does NOT own them unless
    // take_ownership == true).
    bool set_tokenizer(std::unique_ptr<ITokenizer> tok, bool take_ownership = true);
    bool set_text_encoder(std::unique_ptr<ITextEncoder> te,
                          bool take_ownership = true);
    bool set_video_vae(std::unique_ptr<IVideoVae> vae,
                       bool take_ownership = true);
    bool set_audio_vae(std::unique_ptr<IAudioVae> avae,
                       bool take_ownership = true);
    bool set_dit(std::unique_ptr<IDiT> dit, bool take_ownership = true);
    bool set_attention(std::unique_ptr<IAttention> attn,
                       bool take_ownership = true);
    bool set_fusion(std::unique_ptr<IFusion> fusion,
                    bool take_ownership = true);
    bool set_sampler(std::unique_ptr<ISampler> samp,
                     bool take_ownership = true);
    bool set_mux(std::unique_ptr<IMux> mux, bool take_ownership = true);

    // Configure from PipelineConfig.
    bool configure(const PipelineConfig& cfg, std::string* err);

    // Probe + stage all modules (weights loaded once, single device copy each).
    bool prepare(std::string* err);

    // Run one full generation: text prompt -> MP4.
    bool run(const std::string& prompt, PipelineResult& result,
             std::string* err);

    // Release all modules & device buffers.
    void release();

    bool is_prepared() const noexcept;

    // Bind a SYCL queue used for device buffer allocation (sycl::malloc_device)
    // and VmmStagingAllocator init in prepare() (P1 VMM wiring). Host-only stub
    // builds may bind a stub queue; device buffers are then not actually
    // allocated (prepare() skips allocation when q_ is null).
    bool bind_queue(sycl::queue& q, std::string* err = nullptr);
    sycl::queue* queue() const noexcept { return q_; }

    // phase 45 (item 129): optional Stage D buffer allocator (PCM output /
    // stage boundary buffers).  Not owned by the pipeline; nullptr disables
    // (host-stub path uses a host vector).  StageBufferAllocator is declared
    // in stage_plan_manager.hpp (forward-declared in the namespace below).
    void set_stage_buffer_allocator(StageBufferAllocator* allocator) noexcept;

    // phase 47 (item 134): optional video VAE decoder adapter (xpu-av-vd
    // VideoVaeDecoderXpu seam IVideoVaeDecoder from stage_plan_manager.hpp).
    // Not owned by the pipeline; nullptr => Stage D uses IVideoVae::decode
    // (encoder-only adapter reports "encoder-only").  Callers that attach the
    // decoder get video pixels in last_outputs() (host-visible copy) and the
    // mux gets the decoded Pixels.
    void set_video_vae_decoder(IVideoVaeDecoder* decoder) noexcept;

    // phase 47 (item 134): measured staged plan + stage transitions.
    // The pipeline loads one module group at a time: Stage A (TE) -> Stage B1
    // (DiT) -> Stage D (audio VAE decode; the video VAE decode needs the
    // separate xpu-av-vd VideoVaeDecoderXpu adapter).  The stage plan is the
    // measured plan from the probed modules (module plan_device_bytes() at the
    // configured shapes): plan_bytes() reports {te, dit, vvae, avae, max_stage,
    // required} and the current transition log (load/enter/finish per stage).
    // The transition log records whether each stage's module buffer is
    // resident; the TE stage buffer is freed before the DiT stage is loaded
    // (never resident together).
    struct StagePlanSummary {
        size_t te_bytes = 0;
        size_t dit_bytes = 0;
        size_t video_vae_bytes = 0;
        size_t audio_vae_bytes = 0;
        size_t max_stage_bytes = 0;
        size_t required_bytes = 0;
        size_t persistent_bytes = 0;
        bool fits = false;
        int n_stages = 0;
    };
    StagePlanSummary stage_plan_summary() const noexcept;
    // Stage transition log (load/enter/finish events as a flat text: one line
    // per transition) for host tests / diagnostics.
    std::string stage_transition_log() const;
    // phase 47: stage residency flags (after prepare/run): the TE stage buffer
    // is released at the TE stage boundary; on the host-stub path the stub
    // modules keep their is_staged() flag semantics.
    bool te_stage_resident() const noexcept;
    bool dit_stage_resident() const noexcept;
    // phase 47: output paths / diagnostics of the last run().
    //   video_pixels: decoded video [B,3,T,H,W] f32 [0,1] (host-visible copy
    //                 when the video VAE dcoder ran; empty otherwise)
    //   audio_pcm:    decoded PCM [2, T_a*800] f32 (host-visible copy)
    //   video_shape / has_video / has_audio
    // The pipeline records the Stage D outputs for inspection (no mux needed).
    struct StageDOutputs {
        std::vector<float> video_pixels;   // [B,3,T,H,W] f32 [0,1]
        std::array<int64_t, 5> video_shape{1, 3, 0, 0, 0};
        std::vector<float> audio_pcm;      // [2, T_a*hop] f32
        int32_t audio_channels = 0;
        int32_t audio_samples = 0;
        int32_t latent_t = 0, latent_h = 0, latent_w = 0;
        bool has_video = false, has_audio = false;
        std::string video_path, audio_path, mux_path;
    };
    const StageDOutputs& last_outputs() const noexcept;
    // phase 48 (item 136): the Stage A TE hidden state host copy
    // (text_embed_host: [text_len, hidden_size] f32; the TE stage's output —
    // the DiT stage reads this copy).  For TE git/component gold parity
    // checks (relL2 vs the owner torch TE reference).
    const std::vector<float>& last_text_embed() const noexcept;
    int32_t last_text_len() const noexcept;
    // phase 48: optional text-embed dump path (raw f32 [text_len, hidden]);
    // written with the Stage D dumps (fail-closed when the dump fails).
    void set_text_embed_dump_path(const std::string& path);
    // phase 49 (item 141): optional final-latent dump (after the sampler, the
    // x stream the decoders consume) for owner-gold parity diagnosis: raw f32
    // [video_numel] followed by [audio_numel] (video then audio, same stream
    // order as the sampler).  Empty = none; written with the Stage D dumps
    // (fail-closed).
    void set_latent_dump_path(const std::string& path);
    // phase 47: request the pipeline to dump the Stage D outputs (raw f32
    // files + a small .json summary) to these paths (empty = none).  The
    // files are written on the host (host-visible copies); the video VAE
    // decode path writes video_pixels when the IVideoVae::decode filled them.
    void set_output_dump_paths(const std::string& video_path,
                               const std::string& audio_path,
                               const std::string& summary_path);

private:
    sycl::queue* q_ = nullptr;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace xpu_pipeline
