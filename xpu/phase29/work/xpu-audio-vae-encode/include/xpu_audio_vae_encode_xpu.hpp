// xpu_audio_vae_encode_xpu.hpp — xuan MiniMaxAudioVAE DAC encoder for Intel XPU (SYCL).
//
// Standalone audio VAE ENCODE (companion to xpu-av-vd item 27 decode):
//   waveform [B, S=2, T_samples] FP32 [-1,1]
//     -> enc_conv_in conv1d -> [downsample conv1d + num_kernels x AMPBlock] x N
//     -> enc_conv_out conv1d [ch -> latent_dim]
//     -> RVQ quantizer (codes + dequantized latent)
//     -> AttnProjection [latent_dim -> latent_channels]
//     -> latent norm (subtract mean, divide std)
//     -> audio latent [B, latent_channels, 2, Ta]  (Ta = T_samples / hop_length)
//
// Round-trips with xpu-av-vd AudioVaeXpu::decode(). All FP32, matching xuan
// MiniMaxAudioVAE encode_gpu (Apache-2.0, src/codecs/audio_vae/).
//
// Original code, Apache-2.0, derivative of xuan's audio_vae encoder design +
// public ComfyUI audio VAE semantics. Public information only; no ComfyUI code
// copied; no private files/keys/personal data.
//
// PROTOTYPE: this environment has NO DPC++ compiler / Arc B70, so it has NOT
// been compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
//
// CRITICAL SAFETY: every workspace sub-buffer has an explicit worst-case bound
// computed by plan_device_bytes() / encode_workspace_bounds(), and
// check_workspace_bounds() verifies the caller-supplied workspace fits before
// any kernel launches. This prevents the OOB / xe ccs engine reset seen when
// the up buffer was undersized (up buffer >= max(2*latent_dim*(T+4),
// bs*64*Lpad)).
//
// Port rules: kernels receive device pointers only; weights copied once via
// pinned staging (stage()); single kernel launch <= 98,304 work-items
// (for_each_1d batching); no weight overcommit; existing xpu/ paths untouched.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_audio_vae_encode {

using namespace sycl;

// ===========================================================================
// Configuration (probed from safetensors; host mmap, 0 GPU)
// ===========================================================================

struct AudioVaeEncodeConfig {
    int32_t sample_rate = 32000;
    int32_t latent_channels = 32;      // C_lat (2 stereo)
    int32_t latent_dim = 2048;         // enc_conv_out out_channels
    int32_t enc_dim = 1024;            // enc_conv_in out_channels
    int32_t num_downsamples = 7;       // downsample stages (rates product = hop)
    int32_t num_kernels = 3;           // AMPBlock resblocks per stage
    int32_t hop_length = 800;          // samples per latent frame
    std::vector<int32_t> downsample_rates;     // length num_downsamples, product = hop
    std::vector<int32_t> downsample_kernel_sizes; // length num_downsamples
    std::vector<int32_t> stage_channels;       // per-stage out_ch (length num_downsamples+1)
    std::vector<int32_t> resblock_kernel_sizes; // length num_kernels
    std::vector<std::vector<int32_t>> resblock_dilations; // [num_kernels][dilations]
    std::vector<float> latents_mean;   // [latent_channels]
    std::vector<float> latents_std;    // [latent_channels]
    // XMX fast path (B70 only; requires -DXPU_USE_XMX_KERNELS + xpu-xmx-kernels)
    bool use_xmx = false;             // delegate conv1d/conv_transpose1d/snake to
                                       // XmxKernels (oneDNN/XMX); scalar SYCL fallback
                                       // when false or XMX reports an error. RVQ/
                                       // AttNProjection stay FP32 scalar (per handoff).
    // Phase 29 (item 103): opt-in BF16 fast path via xpu-vae-perf-opt (oneDNN bf16
    // conv1d / RVQ).  Off by default: the FP32 scalar SYCL path stays the baseline;
    // per-op fallback is automatic.  Requires the module to be built with
    // -DXPU_VO_USE_VAE_FASTPATH=1.
    bool use_vae_fastpath = false;
    // RVQ quantizer
    int32_t num_quantizers = 4;
    int32_t codebook_size = 1024;
    int32_t codebook_dim = 512;        // latent_dim / num_quantizers
    // AttnProjection
    int32_t attn_dim = 2048;
    int32_t attn_heads = 32;
    int32_t attn_head_dim = 64;
};

// ===========================================================================
// Weight views (device pointers, filled at stage() time)
// ===========================================================================

struct AudioConv1dView {
    const float* weight = nullptr;  // [out_ch, in_ch, kernel_size]
    const float* bias = nullptr;    // [out_ch] or nullptr
    int32_t in_ch = 0, out_ch = 0, kernel_size = 0, stride = 1, padding = 0, dilation = 1;
};

struct AudioLinearView {
    const float* weight = nullptr;  // [out_f, in_f]
    const float* bias = nullptr;    // [out_f] or nullptr
    int32_t in_f = 0, out_f = 0;
};

// ===========================================================================
// Workspace bounds — explicit worst-case per-tensor bounds
// ===========================================================================

// One sub-buffer within the caller-supplied device workspace.
struct WorkspaceSlice {
    size_t offset = 0;   // bytes from workspace base (256-byte aligned)
    size_t bytes = 0;    // size in bytes
    std::string name;    // debug name
};

// Complete worst-case workspace bounds for one encode() call.
struct AudioVaeEncodeWorkspaceBounds {
    // Per-tensor slices (offsets are relative to workspace base).
    WorkspaceSlice buf_wave_pad;   // padded waveform   [bs, 1, T_pad]
    WorkspaceSlice buf_proj;       // enc_conv_in out   [bs, enc_dim, T_pad]
    WorkspaceSlice buf_down;       // downsample out    [bs, ch, L]  (ping-pong A)
    WorkspaceSlice buf_amp;        // AMPBlock out      [bs, ch, L]  (ping-pong B)
    WorkspaceSlice buf_latent;     // enc_conv_out      [bs, latent_dim, Ta]
    WorkspaceSlice buf_quant;      // dequantized latent [bs, latent_dim, Ta]
    WorkspaceSlice buf_attn;       // AttnProjection out [bs, latent_channels, Ta]
    WorkspaceSlice buf_out;        // normalized latent [bs, latent_channels, Ta]
    WorkspaceSlice codes;          // RVQ codes         [bs, num_quantizers, Ta] int32
    WorkspaceSlice codebook;       // RVQ codebook      [num_quantizers, codebook_size, codebook_dim] (staged as weight, NOT in workspace)
    WorkspaceSlice attn_weight;    // AttnProjection weight (staged as weight, NOT in workspace)

    size_t weights_bytes = 0;      // total device weight bytes (staged separately)
    size_t activation_bytes = 0;   // total activation workspace bytes
    size_t total_bytes = 0;        // weights + activation + slack
    size_t slack_bytes = 32ull * 1024 * 1024;

    bool fits_within(size_t workspace_bytes) const noexcept {
        return total_bytes <= workspace_bytes;
    }
};

// Compute worst-case workspace bounds for encode(batch, stereo_ch, T_samples).
// Returns bounds with 256-byte-aligned offsets. On overflow (size_t), bytes
// saturate to a huge value so fits_within() returns false.
AudioVaeEncodeWorkspaceBounds encode_workspace_bounds(
    int32_t batch, int32_t stereo_ch, int32_t T_samples,
    const AudioVaeEncodeConfig& cfg);

// Verify every slice is within [0, workspace_bytes) and non-overlapping.
// Returns false (and sets err) on any violation.
bool check_workspace_bounds(size_t workspace_bytes,
                            const AudioVaeEncodeWorkspaceBounds& b,
                            std::string* err = nullptr);

// ===========================================================================
// Public API — AudioVaeEncoderXpu
// ===========================================================================

class AudioVaeEncoderXpu {
public:
    AudioVaeEncoderXpu() = default;
    ~AudioVaeEncoderXpu() = default;
    AudioVaeEncoderXpu(const AudioVaeEncoderXpu&) = delete;
    AudioVaeEncoderXpu& operator=(const AudioVaeEncoderXpu&) = delete;

    // Probe safetensors (host mmap, 0 GPU). Populates config + weight shapes.
    bool probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_probed() const noexcept { return probed_; }
    const AudioVaeEncodeConfig& config() const noexcept { return cfg_; }

    // Worst-case device bytes for encode(batch, stereo_ch, T_samples).
    // Includes weights + activation workspace + slack.
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch,
                             int32_t T_samples) const;

    // Stage weights into caller-provided device buffer (single device copy).
    // Returns the sub-region bounds for activations via out_bounds (optional).
    bool stage(queue& q, void* device_buffer, size_t device_bytes,
               std::string* err = nullptr,
               AudioVaeEncodeWorkspaceBounds* out_bounds = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();

    // Encode: d_waveform [B, S, T_samples] FP32 -> d_latent [B, C_lat, S, Ta] FP32.
    // d_workspace must be >= plan_device_bytes() and satisfy check_workspace_bounds().
    bool encode(const float* d_waveform, float* d_latent_out,
                int32_t batch, int32_t stereo_ch, int32_t T_samples,
                void* d_workspace, size_t workspace_bytes,
                std::string* err = nullptr);

private:
    AudioVaeEncodeConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;

    // Weight device pointers (sub-allocated from device_buffer at stage()).
    AudioConv1dView enc_conv_in_;
    std::vector<AudioConv1dView> enc_downs_;
    std::vector<AudioConv1dView> enc_amps_convs1_;  // [num_downsamples][num_kernels]
    std::vector<AudioConv1dView> enc_amps_convs2_;
    AudioConv1dView enc_conv_out_;
    AudioLinearView attn_proj_;
    // codebook handled separately (staged as weight, pointer into device_buffer)
    const float* codebook_dev_ = nullptr;  // [num_quantizers, codebook_size, codebook_dim]
};

// Version string (bump on API/behavior change).
inline const char* kXpuAudioVaeEncodeVersion = "xpu-audio-vae-encode v1.0.0 (2026-12-23)";

}  // namespace xpu_audio_vae_encode
