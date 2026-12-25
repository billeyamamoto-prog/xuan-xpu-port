// xpu_av_vd_xpu.hpp — xuan audio VAE + video VAE decoder for Intel XPU (SYCL).
//
// Original code, Apache-2.0 (xuan-xpu-port phase 15), derivative of the public
// xuan codec design (src/codecs/audio_vae/, src/codecs/video_vae/).
//
// Audio VAE decode (BigVGAN, FP32): denorm -> dec_in_proj conv1d -> conv_pre ->
//   [ConvTranspose1d upsample + num_kernels x AMPBlock1 (SnakeBeta + alias-free
//   Activation1d + dilated conv1d)] x 7 stages -> activation_post -> conv_post ->
//   clamp[-1,1] -> waveform [B, 2, T_lat*800].
// Video VAE decoder (ViT3D, FP32): denormalize -> post_quant_conv 1x1x1 -> patchify ->
//   x_embedder + register tokens + mask token -> 36 transformer blocks (RMSNorm +
//   QK-RMSNorm + 3D split-half RoPE + QKV + bidirectional attention + out-proj with
//   scaled residual -> RMSNorm + SwiGLU FFN with scaled residual) -> norm_out LayerNorm
//   -> proj_out -> unpatchify -> Imagenet finalize [0,1].
// Audio VAE encode (the DAC encoder + AttnProjection posterior head) is also ported
// (encode()) for round-trip testing.
//
// API contract (phase 15):
//   probe(path)              host only, no GPU
//   plan_device_bytes(...)   worst-case bytes (weights + workspace); caller allocates one
//                            device USM buffer and passes it to stage()
//   stage(q, dev, bytes)     uploads every weight once via pinned staging (q.memcpy+q.wait)
//   decode()/decode_chunk()  device->device only; kernels see device USM pointers only
//   release()                unstages (caller owns the buffer)
//
// Runtime knobs (env): P15_NO_ONEDNN=1 (SYCL reference kernels for GEMM), P15_VERBOSE=1.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xpu_av_vd {

using namespace sycl;

// ===========================================================================
// Audio VAE
// ===========================================================================

struct AudioVaeConfig {
    int32_t sample_rate = 32000;
    int32_t latent_channels = 32;
    int32_t latent_dim = 2048;           // dec_in_proj out_channels = num_mels
    int32_t upsample_initial_ch = 1024;  // conv_pre out_channels
    int32_t num_upsamples = 7;           // rates -> hop 800
    int32_t num_kernels = 3;             // resblocks per upsample stage
    int32_t hop_length = 800;            // samples per latent frame
    int32_t dec_in_proj_kernel = 1;
    std::vector<int32_t> upsample_rates;        // [5,5,2,2,2,2,2]
    std::vector<int32_t> upsample_kernel_sizes; // bigvgan upsample kernel sizes [9,9,4,4,4,4,4]
    std::vector<int32_t> stage_channels;
    std::vector<int32_t> resblock_kernel_sizes;  // [3,7,11]
    std::vector<std::vector<int32_t>> resblock_dilations;  // per kernel: (1,3,5)
    std::vector<float> latents_mean;   // [latent_channels]
    std::vector<float> latents_std;    // [latent_channels]
    // Phase 29 (item 103): opt-in BF16 fast path for the audio VAE encode/decode
    // (conv1d / conv_transpose1d / AttnProjection linear / RVQ) through
    // xpu-vae-perf-opt (oneDNN bf16 primitives, f32 accumulation).  Off by
    // default: the Phase-15 f32 scalar path stays the baseline; every op
    // falls back to it automatically when the fast path declines.
    bool use_vae_fastpath = false;
};

class AudioVaeXpu {
public:
    AudioVaeXpu();
    ~AudioVaeXpu();
    AudioVaeXpu(const AudioVaeXpu&) = delete;
    AudioVaeXpu& operator=(const AudioVaeXpu&) = delete;

    // Host-only: parse the safetensors header (no GPU).
    bool probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_probed() const noexcept { return probed_; }
    const AudioVaeConfig& config() const noexcept { return cfg_; }
    // Phase 29 (item 103): opt in/out of the BF16 fast path after probe()
    // (default false = Phase-15 f32 baseline).
    void set_use_vae_fastpath(bool on) noexcept { cfg_.use_vae_fastpath = on; }

    // Worst-case device bytes for `batch` stereo clips of `latent_frames`: weights + 4-chunk
    // activation workspace (mirrors xuan required_workspace_bytes).
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const;
    size_t weight_bytes() const noexcept;
    // Activation workspace bytes needed by decode() at this shape (4 max-length chunks).
    size_t plan_workspace_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const;

    // Upload the weights once through pinned staging.  device_buffer is caller-owned device
    // USM (malloc_device); its first `weight_bytes()` bytes are the weight arena, the rest
    // is the activation arena.
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // Decode: d_latents [B, S, C_lat(32), T_lat] FP32 (xuan layout) -> d_waveform_out
    // [B, S, T_lat*hop_length] FP32 in [-1, 1].
    // d_workspace: device USM arena (malloc_device, may alias the arena passed to stage()
    // after the weight arena) of at least plan_workspace_bytes(...).
    bool decode(const float* d_latents, float* d_waveform_out,
                int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

    // Convenience layout: d_latents [B, C_lat(32), S(2), T_lat] (ComfyUI MiniMaxH3AudioVAE.decode
    // layout) -> d_waveform_out [B, S, T_lat*hop].
    bool decode_comfy(const float* d_latents, float* d_waveform_out,
                      int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                      void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

    // Audio VAE encode (DAC encoder + AttnProjection posterior mean): d_waveform [B, S, L]
    // FP32 in [-1,1] (L right-padded to a multiple of hop_length with zeros);
    // d_latents_out [B, S, 32, T_lat] normalized latents (xuan layout).
    bool encode(const float* d_waveform, float* d_latents_out,
                int32_t batch, int32_t stereo_ch, int32_t num_samples,
                void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);
    size_t plan_encode_workspace_bytes(int32_t batch, int32_t stereo_ch, int32_t num_samples) const;

private:
    struct Impl;
    AudioVaeConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;
    std::string ckpt_path_;
    size_t weight_bytes_ = 0;
    void* warena_ = nullptr;   // caller device buffer (weight arena + activation arena)
    std::shared_ptr<void> state_;  // Impl
};

// ===========================================================================
// Video VAE decoder (ViT3D)
// ===========================================================================

struct VideoVaeDecoderConfig {
    int32_t z_channels = 24, out_channels = 3;
    int32_t patch_size = 16, patch_size_t = 4;
    int32_t decoder_dim = 2048, decoder_heads = 32, decoder_head_dim = 64;
    int32_t decoder_ffn_inner = 8192, decoder_layers = 36;
    int32_t num_register_tokens = 4;
    float rope_theta = 100.0f, rope_ratio = 0.75f;
    int32_t rope_rot_dim = 48;
    int32_t rope_freqs_per_axis = 8;
    float rms_eps = 1e-5f, qk_norm_eps = 1e-5f, ln_eps = 1e-5f;
    std::vector<float> latents_mean;   // [z_channels]
    std::vector<float> latents_std;    // [z_channels]
    // Temporal chunking (MiniMaxH3VideoVAE semantics): clip_length=17, token_drop=3,
    // vae_ratio_t=4, vae_ratio=16.
    int32_t clip_length = 17, token_drop = 3;
    int32_t vae_ratio = 16, vae_ratio_t = 4;
    // Spatial tiling (pixels): tile_size=256, tile_overlap_min=64.
    int32_t tile_size = 256, tile_overlap_min = 64;
    // Phase 28: opt-in BF16 fast path for the ViT3D decoder linear GEMMs via
    // xpu-vae-perf-opt (oneDNN bf16 matmul, f32 accumulation). Off by default:
    // the Phase-15 f32 path (oneDNN f32 GEMM / scalar kernel) stays the
    // baseline. When on, per-op fallback to the f32 path is automatic; the
    // decoded values are compared against the f32 baseline by the smoke test.
    bool use_vae_fastpath = false;
};

class VideoVaeDecoderXpu {
public:
    VideoVaeDecoderXpu();
    ~VideoVaeDecoderXpu();
    VideoVaeDecoderXpu(const VideoVaeDecoderXpu&) = delete;
    VideoVaeDecoderXpu& operator=(const VideoVaeDecoderXpu&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_probed() const noexcept { return probed_; }
    const VideoVaeDecoderConfig& config() const noexcept { return cfg_; }
    // Phase 28 (item 102): opt in/out of the BF16 fast path after probe().
    // Default is false (f32 baseline).  Can also be set directly on cfg() in
    // a config-producing caller; this setter exists for tests/drivers.
    void set_use_vae_fastpath(bool on) noexcept { cfg_.use_vae_fastpath = on; }

    // Worst-case device bytes for: decoder weights + one tile decode [1, 24, chunk_latent_t,
    // tile_latent_h, tile_latent_w] + RGB tile buffer.  chunk_latent_t <= clip_latent().
    size_t plan_device_bytes(int32_t max_tile_batch, int32_t chunk_latent_t,
                             int32_t tile_latent_h, int32_t tile_latent_w) const;
    size_t weight_bytes() const noexcept;
    // Workspace bytes needed by decode()/decode_chunk() for a given latent grid (worst case
    // over the temporal chunk plan and the spatial tile grid).
    size_t plan_workspace_bytes(int32_t t_lat, int32_t h_lat, int32_t w_lat) const;
    // Worst-case workspace bytes for a single tile of latent [batch, 24, t_lat, h_lat, w_lat].
    size_t plan_workspace_bytes_tile(int32_t batch, int32_t t_lat, int32_t h_lat, int32_t w_lat) const;
    // Number of latent frames in one temporal clip (tokens_chunk_size + token_overlap).
    int32_t clip_latent_t() const;

    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // Number of output frames the vendor decode path yields for t_lat latent frames
    // (same as MiniMaxH3VideoVAE.decode_output_shape(z)[2]).
    int32_t decode_output_frames(int32_t t_lat) const;

    // Full vendor decode: z [1, 24, t_lat, h_lat, w_lat] normalized latents FP32 (any
    // t_lat >= 1) -> rgb [1, 3, decode_output_frames(t_lat), h_lat*16, w_lat*16] FP32 [0,1].
    // Includes the vendor spatial tiling, blend, temporal chunk plan and still-frame path.
    bool decode(const float* d_z, float* d_rgb_out, int32_t t_lat, int32_t h_lat, int32_t w_lat,
                void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

    // Single tile, single temporal clip, NO tiling/blending: z [1,24,t,h,w] -> rgb
    // [1,3,t*4,h*16,w*16] FP32 (raw pre-Imagenet values, no clamp).  Useful for parity and
    // for callers that want to drive their own tiling.  t must be <= clip_latent_t().
    bool decode_chunk(const float* d_z, float* d_rgb_raw, int32_t t, int32_t h_lat, int32_t w_lat,
                      void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

    // Same as decode_chunk but with the vendor finalize ([0,1] clamp + Imagenet mean/std).
    bool decode_chunk_final(const float* d_z, float* d_rgb_out, int32_t t, int32_t h_lat,
                            int32_t w_lat, void* d_workspace, size_t workspace_bytes,
                            std::string* err = nullptr);

    // Decode one tile, one temporal clip, NO tiling/blending, raw (pre-Imagenet) output:
    //   d_z [1, z_channels, t_lat, h_lat, w_lat] -> d_rgb_raw [1, 3, t_lat*4, h_lat*16, w_lat*16].
    // Used by decode() internally and exposed for parity testing.
    bool decode_tile_raw(const float* d_z, float* d_rgb_raw, int32_t t_lat, int32_t h_lat,
                         int32_t w_lat, void* d_workspace, size_t workspace_bytes,
                         std::string* err = nullptr);

private:
    struct Impl;
    VideoVaeDecoderConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;
    std::string ckpt_path_;
    size_t weight_bytes_ = 0;
    void* warena_ = nullptr;   // caller device buffer (weight arena + activation arena)
    std::shared_ptr<void> state_;  // Impl
};

}  // namespace xpu_av_vd
