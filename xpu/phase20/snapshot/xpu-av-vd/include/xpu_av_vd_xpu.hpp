// xpu_av_vd_xpu.hpp — xuan audio VAE encode/decode + video VAE decoder for Intel XPU (SYCL).
//
// Audio VAE: port of xuan src/codecs/audio_vae/ (Apache-2.0):
//   denorm -> dec_in_proj conv1d -> conv_pre conv1d ->
//   [conv_transpose1d upsample + num_kernels x AMPBlock1(resblock)] per stage ->
//   activation_post -> conv_post -> clamp[-1,1].  All FP32.
// Video VAE decoder: port of xuan src/codecs/video_vae/ ViT3D decoder:
//   denormalize latents -> post_quant_conv 1x1x1 -> patchify -> x_embedder linear ->
//   register_tokens + 3D RoPE -> transformer blocks (RMSNorm+QK RoPE+QKV+bidirectional
//   attention+out proj+residual, RMSNorm+SwiGLU FFN+residual) -> norm_out ->
//   proj_out linear -> unpatchify -> Imagenet finalize [0,1].
//
// Original code, Apache-2.0, derivative of xuan's codec design.
//
// PROTOTYPE: this environment has NO DPC++ compiler / Arc B70, so it has NOT
// been compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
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
    int32_t latent_dim = 2048;      // dec_in_proj out_channels
    int32_t upsample_initial_ch = 1024;
    int32_t num_upsamples = 7;      // rates -> hop 800
    int32_t num_kernels = 3;        // resblocks per upsample stage
    int32_t hop_length = 800;
    std::vector<int32_t> upsample_rates;
    std::vector<int32_t> upsample_kernel_sizes;
    std::vector<int32_t> stage_channels;
    std::vector<int32_t> resblock_kernel_sizes;
    std::vector<std::vector<int32_t>> resblock_dilations;
    std::vector<float> latents_mean;   // [latent_channels]
    std::vector<float> latents_std;    // [latent_channels]
    // XMX fast path (B70 only; requires -DXPU_USE_XMX_KERNELS + xpu-xmx-kernels)
    bool use_xmx = false;             // delegate conv1d/conv_transpose1d/snake
                                       // (audio VAE decode) to XmxKernels;
                                       // scalar SYCL fallback when false or XMX
                                       // reports an error. RVQ/AttNProjection stay
                                       // FP32 scalar (audio VAE encode, see
                                       // xpu-audio-vae-encode module).
};

struct AudioConv1dView {
    const float* weight = nullptr;  // [out_ch, in_ch, kernel_size]
    const float* bias = nullptr;    // [out_ch] or nullptr
    int32_t in_ch = 0, out_ch = 0, kernel_size = 0, stride = 1, padding = 0, dilation = 1;
};
struct AudioConvT1dView {
    const float* weight = nullptr;  // [in_ch, out_ch, kernel_size]
    const float* bias = nullptr;
    int32_t in_ch = 0, out_ch = 0, kernel_size = 0, stride = 1, padding = 0;
    int32_t dilation = 1;  // phase 17: .cpp sets stage.ups.dilation = 1
};
struct AudioAct1dView {
    const float* exp_alpha = nullptr;     // [channels]
    const float* inv_exp_beta = nullptr;  // [channels]
    const float* up_filter = nullptr;     // [up_kernel_size]
    const float* down_filter = nullptr;   // [down_kernel_size]
    int32_t channels = 0, up_ratio = 2, down_ratio = 2, up_kernel = 12, down_kernel = 12;
};

// Per-upsample-stage weight views for audio VAE decode.
struct AudioUpStageView {
    AudioConvT1dView ups;           // conv_transpose1d: in_ch -> out_ch
    std::vector<AudioConv1dView> res_convs1;  // [num_kernels] conv1d: ch -> ch
    std::vector<AudioConv1dView> res_convs2;  // [num_kernels] conv1d: ch -> ch
    std::vector<AudioAct1dView> res_acts;     // [num_kernels] act1d (filters + snake)
    int32_t out_ch = 0;
};

// Workspace bounds (Phase 15 safety): worst-case per-buffer bounds for the
// decode workspace. up buffer requires max(2*latent_dim*(T+4), bs*64*Lpad).
struct AudioDecodeWorkspaceBounds {
    size_t buf_denorm = 0;      // [bs, C, S, T_lat] f32
    size_t buf_dec_in = 0;      // [bs, D, T_lat] f32
    size_t buf_conv_pre = 0;    // [bs, U, T_lat] f32
    size_t buf_ups = 0;         // per-stage ping-pong, max stage bytes f32
    size_t buf_act_post = 0;    // [bs, U, T_out] f32
    size_t buf_conv_post = 0;   // [bs, C, T_out] f32
    size_t total = 0;           // sum + 256-byte alignment
    bool fits_within(size_t workspace_bytes) const noexcept {
        return total <= workspace_bytes;
    }
};

// ===========================================================================
// Public API — AudioVaeXpu
// ===========================================================================

class AudioVaeXpu {
public:
    AudioVaeXpu() = default;
    ~AudioVaeXpu() = default;
    AudioVaeXpu(const AudioVaeXpu&) = delete;
    AudioVaeXpu& operator=(const AudioVaeXpu&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err = nullptr);   // host mmap, 0 GPU
    bool is_probed() const noexcept { return probed_; }
    const AudioVaeConfig& config() const noexcept { return cfg_; }

    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const;
    static AudioDecodeWorkspaceBounds compute_workspace_bounds(
        int32_t batch, int32_t stereo_ch, int32_t latent_frames,
        const AudioVaeConfig& cfg);
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // d_latents [B, C_lat, S, T_lat] FP32 -> d_waveform [B, S, T_lat*hop_length] FP32 [-1,1]
    bool decode(const float* d_latents, float* d_waveform_out,
                int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

private:
    AudioVaeConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;

    // Weight device pointers (sub-allocated from device_buffer at stage()).
    AudioConv1dView dec_in_proj_;   // [D, C, 3]
    AudioConv1dView conv_pre_;      // [U, D, 3]
    std::vector<AudioUpStageView> ups_stages_;  // [num_upsamples]
    AudioAct1dView act_post_;       // activation_post act1d
    AudioConv1dView conv_post_;     // [C, U, 3]
    const float* latents_mean_dev_ = nullptr;  // [C]
    const float* latents_std_dev_ = nullptr;   // [C]

    // Sub-allocation offset into device_buffer (bytes).
    size_t weight_offset_ = 0;
};

// ===========================================================================
// Video VAE decoder (ViT3D)
// ===========================================================================

struct VideoVaeDecoderConfig {
    int32_t z_channels = 24, out_channels = 3;
    int32_t patch_size = 16, patch_size_t = 4;
    int32_t decoder_dim = 3072, decoder_heads = 32, decoder_head_dim = 64;
    int32_t decoder_ffn_inner = 4096, decoder_layers = 36;
    int32_t num_register_tokens = 4;
    float rope_theta = 100.0f, rope_ratio = 0.75f;
    int32_t rope_rot_dim = 48;
    float rms_norm_eps = 1e-6f;  // phase 17: .cpp reads c.rms_norm_eps
    int32_t clip_length = 17, token_drop = 3;
    std::vector<float> latents_mean;   // [z_channels]
    std::vector<float> latents_std;    // [z_channels]
    // XMX fast path (B70 only; requires -DXPU_USE_XMX_KERNELS + xpu-xmx-kernels)
    bool use_xmx = false;             // delegate conv3d/linear/attention/SwiGLU
                                       // (video VAE decoder ViT3D) to XmxKernels
                                       // (conv3d_bf16 / attention_bf16); scalar
                                       // SYCL fallback when false or XMX reports
                                       // an error.
};

class VideoVaeDecoderXpu {
public:
    VideoVaeDecoderXpu() = default;
    ~VideoVaeDecoderXpu() = default;
    VideoVaeDecoderXpu(const VideoVaeDecoderXpu&) = delete;
    VideoVaeDecoderXpu& operator=(const VideoVaeDecoderXpu&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err = nullptr);   // host mmap, 0 GPU
    bool is_probed() const noexcept { return probed_; }
    const VideoVaeDecoderConfig& config() const noexcept { return cfg_; }

    size_t plan_device_bytes(int32_t max_tile_batch, int32_t chunk_latent_t,
                             int32_t tile_latent_h, int32_t tile_latent_w) const;
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // decode one spatial/temporal chunk: z [B,24,T,h,w] FP32 -> rgb [B,3,T*pt,h*p,w*p] FP32 [0,1]
    bool decode_chunk(const float* d_z, float* d_rgb_out,
                      int32_t batch, int32_t t, int32_t h, int32_t w,
                      void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);

private:
    VideoVaeDecoderConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;

    // Weight device pointers (sub-allocated from device_buffer at stage()).
    AudioConv1dView post_quant_conv_;   // [C_out, C_in, 1, 1, 1]
    AudioConv1dView x_embedder_;        // [dim, 24]
    AudioConv1dView proj_out_;          // [out_ch*pt*p*p, dim]
    const float* register_tokens_dev_ = nullptr;  // [1, num_register_tokens, dim]
    const float* latents_mean_dev_ = nullptr;     // [z_channels]
    const float* latents_std_dev_ = nullptr;      // [z_channels]
    AudioConv1dView norm_out_w_;          // LayerNorm weight [dim]
    AudioConv1dView norm_out_b_;          // LayerNorm bias [dim]
    // Per-transformer-block weights (staged contiguously).
    struct VideoBlockWeights {
        AudioConv1dView norm1_w, norm1_b;   // [dim], [dim]
        AudioConv1dView q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;  // [dim, dim] each
        AudioConv1dView norm2_w, norm2_b;   // [dim], [dim]
        AudioConv1dView ff_w1, ff_w1_b, ff_w2, ff_w2_b;  // [ffn_inner, dim] each
    };
    std::vector<VideoBlockWeights> block_weights_;
    size_t weight_offset_ = 0;
};

}  // namespace xpu_av_vd
