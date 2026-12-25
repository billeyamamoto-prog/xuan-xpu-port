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
#include <map>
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
// Phase 31 (item 108): real encoder architecture — the Checkpoint Layout
// ===========================================================================
//
// The DAC lineage checkpoint (public ComfyUI MiniMaxH3AudioVAE encoder,
// comfy/ldm/minimax/audio_vae.py) is NOT the flat "enc_conv_in + AMPBlock"
// skeleton: it is
//   Conv1d(1 -> 64, k=7, pad=3)
//   x5 EncoderBlock(stride): 3 x ResidualUnit(dim/2; dilation 1, 3, 9)
//                            [Snake1d, Conv1d(k=7, dil, pad), Snake1d, Conv1d(k=1)]
//                            + Snake1d + Conv1d(rch -> 2*rch, k=2*stride, stride, pad=ceil(stride/2))
//   Snake1d + Conv1d(dim -> latent_dim, k=3, pad=1)
//   AttnProjection (norm1/qkv/attn.proj + proj(norm3) + GeGluMlp(norm2); 8 heads)
//   mean_proj Conv1d(32 -> 32, k=1) + (z - latents_mean) / latents_std
// This is the same pipeline as xpu-av-vd AudioVaeXpu::encode() (Phase 15
// validated against ComfyUI gold, relL2 2.3e-6..4.0e-6) but with the
// xpu-audio-vae-encode owner-provided workspace contract (encode_workspace_bounds,
// check_workspace_bounds) and the Phase 29 BF16 fast path (f32 -> bf16 bridge).
//
// Wire format == the "lineage" codec used by the Phase 15 driver:
//   waveform [bs= B*S, L_in] f32 (L_in <= Lpad = T_lat*hop; zero right-pad)
//   -> d_latent_out [B, S, C_lat, T_lat] normalized latents (xuan layout).
// RVQ codes (d_codes, optional) are the argmin codebook indices of the
// pre-AttnProjection latent [bs, num_quantizers, T_lat] int32.

struct AudioEncLayout {
    int32_t in_channels = 1;       // conv_in in_ch
    int32_t d_model_init = 64;     // conv_in out_ch (block.0)
    int32_t num_blocks = 5;        // encoder blocks (strides 2,4,4,5,5)
    int32_t residual_units = 3;    // per block
    int32_t dilations[3] = {1, 3, 9};
    int32_t kernel = 7;            // residual conv kernel
    int32_t latent_dim = 2048;     // enc_conv_out out_ch
    int32_t latent_channels = 32;  // mean_proj out (C_lat)
    int32_t hop_length = 800;      // product of strides
    int32_t attn_heads = 8;
    int32_t attn_dim = 2048;       // in_dim of pre_block (== latent_dim)
    int32_t mlp_hidden = 64;
    int32_t codebook_size = 1024;  // optional RVQ codebook
    int32_t codebook_dim = 512;
    int32_t num_quantizers = 4;
    float layernorm_eps = 1e-5f;
    // The Phase-29/31 BF16 fast path lives in encode() behind
    // AudioVaeEncodeConfig::use_vae_fastpath.

    int32_t channels_at(int32_t block_idx) const {  // channels after block block_idx (0-based conv_in = block 0)
        int32_t c = d_model_init;
        for (int32_t i = 0; i < block_idx; ++i) c *= 2;
        return c;
    }
};

// Weight tensors of the encoder (device pointers after stage()).
struct AudioEncWeights {
    // encoder.block.0 (conv_in): weight [d_model_init, 1, 7], bias [d_model_init]
    const float* conv_in_w = nullptr;
    const float* conv_in_b = nullptr;
    // per block, per residual unit: alpha [rch], w1 [rch,rch,7], b1 [rch], alpha2, w2 [rch,rch,1], b2
    struct RU { const float* alpha0 = nullptr; const float* w1 = nullptr; const float* b1 = nullptr;
                const float* alpha1 = nullptr; const float* w2 = nullptr; const float* b2 = nullptr; };
    struct Block {
        RU ru[3];
        const float* alpha_out = nullptr;
        const float* w_out = nullptr;   // down conv [2*rch, rch, 2*stride]
        const float* b_out = nullptr;
        int32_t c_in = 0, c_out = 0, stride = 1;
        int32_t rk[3] = {7, 7, 7};      // residual kernel per unit (7)
        int32_t dil[3] = {1, 3, 9};
    };
    Block blocks[8];                    // up to 8 encoder blocks
    int32_t num_blocks = 0;
    // encoder.block.(N+1) Snake1d + Conv1d(2048): final
    const float* final_alpha = nullptr;
    const float* final_w = nullptr;     // [latent_dim, ch, 3]
    const float* final_b = nullptr;
    // AttnProjection (pre_block):
    const float* n1_w = nullptr; const float* n1_b = nullptr;   // norm1 [2048]
    const float* n2_w = nullptr; const float* n2_b = nullptr;   // norm2 [32]
    const float* n3_w = nullptr; const float* n3_b = nullptr;   // norm3 [2048]
    const float* qkv_w = nullptr;                               // [6144, 2048]
    const float* q_bias = nullptr; const float* v_bias = nullptr; // [2048] each (zero_k_bias = 0)
    const float* attn_proj_w = nullptr; const float* attn_proj_b = nullptr;  // [32,32]
    const float* proj_w = nullptr; const float* proj_b = nullptr;            // [32,2048]
    const float* mlp_norm_w = nullptr; const float* mlp_norm_b = nullptr;    // [32]
    const float* w0 = nullptr; const float* b0 = nullptr;       // [64,32]
    const float* w1 = nullptr; const float* b1 = nullptr;       // [64,32]
    const float* w2 = nullptr; const float* b2 = nullptr;       // [32,64]
    // mean_proj Conv1d(32 -> 32, k=1)
    const float* mean_proj_w = nullptr; const float* mean_proj_b = nullptr;
    // optional RVQ codebook [num_quantizers, codebook_size, codebook_dim] f32 (device)
    const float* codebook = nullptr;
    // normalization constants [latent_channels] (device f32)
    const float* lat_mean = nullptr;
    const float* lat_std = nullptr;
};

// ===========================================================================
// Weight views (device pointers, filled at stage() time) — skeleton API kept for compatibility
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
    // NOTE (phase 31): the real pipeline needs the encoder weights/architecture to be
    // bound by probing the lineage checkpoint (probe() accepts it) — the flat skeleton
    // config is then unused. Call asLlatched() / bind_arch() to bind a lineage probe.
    bool encode(const float* d_waveform, float* d_latent_out,
                int32_t batch, int32_t stereo_ch, int32_t T_samples,
                void* d_workspace, size_t workspace_bytes,
                std::string* err = nullptr);

    // ---------------------------------------------------------------------
    // Phase 31 (item 108): wire format for the lineage checkpoint encoder.
    // ---------------------------------------------------------------------
    // Host-only probe of the public MiniMaxH3AudioVAE safetensors: parses the
    // lineage tensor graph (encoder.block.*, pre_block.*, mean_proj.*) into
    // layout_ + the host weight copies (0 GPU calls, ~read-only mapping).
    bool probe_lineage(const std::string& safetensors_path, std::string* err = nullptr);
    const AudioEncLayout& layout() const noexcept { return layout_; }
    bool is_lineage() const noexcept { return is_lineage_; }

    // Stage the lineage weights: one q.memcpy per tensor through a pinned
    // staging buffer (<= 32 MiB chunks), single device copy per tensor.
    // device_buffer is caller-owned and must be >= required_weight_bytes().
    bool stage_lineage(queue& q, void* device_buffer, size_t device_bytes,
                       std::string* err = nullptr);
    size_t required_weight_bytes() const noexcept { return lineage_weight_bytes_; }

    // Lineage encode: d_waveform [B, S, T_samples] f32 -> d_latent_out [B, S, C_lat, T_lat] f32
    // (xuan layout, same as xpu-av-vd AudioVaeXpu::encode). T_lat = ceil(T_samples / hop);
    // the waveform is zero right-padded to T_lat*hop. d_codes (optional, may be null):
    // int32 [B*S, num_quantizers, T_lat] RVQ codebook indices (argmin) of the
    // pre-AttnProjection latent. Workspace: encode_workspace_bounds() owner contract
    // (same check as encode()).
    bool encode_lineage(const float* d_waveform, float* d_latent_out, int32_t* d_codes,
                        int32_t batch, int32_t stereo_ch, int32_t T_samples,
                        void* d_workspace, size_t workspace_bytes,
                        std::string* err = nullptr);

    // Phase 31: runtime toggle for the BF16 fast path of the lineage encoder
    // (default: cfge.use_vae_fastpath). Used by the smoke driver A/B.
    void set_use_vae_fastpath(bool on) noexcept { fp_override_ = on ? 1 : -1; }
    bool use_vae_fastpath() const noexcept {
        return fp_override_ > 0 || (fp_override_ == 0 && cfg_.use_vae_fastpath);
    }

    // Worst-case device bytes for encode_lineage() (weights + activation workspace).
    size_t plan_lineage_bytes(int32_t batch, int32_t stereo_ch, int32_t T_samples) const;

    // Lineage activation workspace bounds (offsets relative to workspace base).
    AudioVaeEncodeWorkspaceBounds encode_lineage_workspace_bounds(
        int32_t batch, int32_t stereo_ch, int32_t T_samples) const;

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

    // Phase 31 lineage state (host copies until stage_lineage() uploads them).
    bool is_lineage_ = false;
    AudioEncLayout layout_{};
    AudioEncWeights lineage_{};
    struct HostTensorLite { std::vector<int64_t> shape; std::vector<float> data; };
    std::map<std::string, HostTensorLite> lineage_host_;
    size_t lineage_weight_bytes_ = 0;
    std::map<std::string, float*> lineage_dev_;
    std::vector<float*> lineage_dev_vec_;
    float* lineage_pinned_ = nullptr;
    size_t lineage_pinned_bytes_ = 0;
    bool lineage_staged_ = false;
    int8_t fp_override_ = 0;  // -1 off, 0 use cfg, +1 on (phase 31 A/B toggle)
};

// Version string (bump on API/behavior change).
inline const char* kXpuAudioVaeEncodeVersion = "xpu-audio-vae-encode v1.0.0 (2026-12-23)";

}  // namespace xpu_audio_vae_encode
