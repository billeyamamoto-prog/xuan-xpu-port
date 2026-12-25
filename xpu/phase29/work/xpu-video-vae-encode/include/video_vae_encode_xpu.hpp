// video_vae_encode_xpu.hpp — MiniMax-H3 video VAE *encoder* for Intel XPU (SYCL + oneDNN).
//
// Ports the causal 3D CNN encoder of MiniMax-H3's video VAE (as implemented by the
// Apache-2.0 xuan engine, src/codecs/video_vae/) to oneAPI DPC++/SYCL with oneDNN
// convolutions. Semantics follow xuan's VideoVaeMultiFrameEncoderCpu / ComfyUI's
// comfy/ldm/minimax/vae.py EncoderFCN3D (architecture facts only; no ComfyUI code).
//
//   input : float32 [1, 3, T, H, W] pixels in [-1, 1]   (host memory)
//   output: float32 [1, 24, T_lat, H/16, W/16] normalized latents
//
// This file: original code, Apache-2.0, derivative of xuan's encoder design.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xpu_vae {

enum class ComputeDType { F16 = 0, BF16 = 1, F32 = 2 };

struct EncoderSchema {
    int32_t in_channels = 0;
    int32_t base_channels = 0;
    int32_t moments_channels = 0;   // 2 * z (48 for H3)
    int32_t z_channels = 0;         // 24
    int32_t num_levels = 0;
    int32_t total_res_blocks = 0;
    int32_t num_downsamples = 0;
    int32_t spatial_ratio = 1;      // 16
    int32_t spatial_downsample_factor = 1;  // phase 17: same as spatial_ratio (driver sets/reads it)
    int32_t temporal_downsample_factor = 1;  // phase 17: same as temporal_ratio
    int32_t out_channels = 0;                // phase 17: driver reads schema.out_channels
    std::vector<int32_t> level_max_blk;      // phase 18: per-level last block index (driver fills/reads)
    int32_t temporal_ratio = 1;     // 4
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;
    bool has_quant_conv = false;
    std::vector<int32_t> space_down;
    std::vector<int32_t> time_down;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
    // XMX fast path (B70 only; requires -DXPU_USE_XMX_KERNELS + xpu-xmx-kernels)
    bool use_xmx = false;             // delegate conv3d to XmxKernels::conv3d_bf16
                                       // (oneDNN/XMX); scalar SYCL fallback when
                                       // false or XMX reports an error. Input/output
                                       // are FP32 in this module; bf16 conversion
                                       // is handled internally at the XMX boundary.
    // Phase 29 (item 103): opt-in BF16 fast path via xpu-vae-perf-opt conv3d_bf16
    // (oneDNN bf16 convolution, f32 accumulation, stride 1 / pad 0 / dilation 1
    // after an explicit causal front-pad + reflect spatial pad).  Off by default;
    // the FP32 scalar/oneDNN path stays the baseline; per-conv fallback automatic.
    // Requires the module to be built with -DXPU_VO_USE_VAE_FASTPATH=1.
    bool use_vae_fastpath = false;
};

struct TileAxisPlan {
    std::vector<int32_t> starts;
    std::vector<int32_t> lens;
    std::vector<int32_t> overlaps;
};

struct TileGridPlan {
    int32_t input_h = 0, input_w = 0;
    int32_t latent_h = 0, latent_w = 0;
    int32_t ratio = 16;
    bool tiled = false;
    TileAxisPlan y_axis, x_axis;
};

struct TemporalChunkPlan {
    int32_t num_frames = 0;
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t num_chunks = 0;
    int32_t tokens_per_chunk = 0;
    int32_t raw_total_tokens = 0;
    int32_t kept_tokens = 0;
    int32_t temporal_downsample = 1;
    std::vector<int32_t> chunk_start_frame;
    std::vector<int32_t> chunk_valid_frames;
};

class VideoVaeEncoderXpu {
public:
    // 32 MiB pinned H2D staging tile (exactly one max input tile: 3 x 17 x 256 x 256 x f32).
    static constexpr size_t kPinnedStagingBytes = 32ull << 20;
    // Hard per-launch work-item cap requested by the XPU port (96 * 1024).
    static constexpr size_t kMaxWorkItemsPerLaunch = 98304;

    VideoVaeEncoderXpu();
    ~VideoVaeEncoderXpu();
    VideoVaeEncoderXpu(const VideoVaeEncoderXpu&) = delete;
    VideoVaeEncoderXpu& operator=(const VideoVaeEncoderXpu&) = delete;
    // phase 17: the .cpp defines these out-of-line; the header had no declaration.
    VideoVaeEncoderXpu(VideoVaeEncoderXpu&&) noexcept;
    VideoVaeEncoderXpu& operator=(VideoVaeEncoderXpu&&) noexcept;

    // Pure CPU: mmap safetensors + probe architecture from tensor keys (zero GPU calls).
    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept;
    const EncoderSchema& schema() const noexcept;

    // Upload weights (single device copy) through pinned staging and build oneDNN
    // primitives. The queue must be an in-order GPU SYCL queue (DPC++ default).
    bool stage(sycl::queue& q, ComputeDType compute = ComputeDType::F16, std::string* err = nullptr);
    bool is_staged() const noexcept;
    void release();  // frees device USM; caller keeps ownership of the queue

    // Worst-case device bytes for a pipeline sized to (clip_len, max_tile, max_tile).
    size_t plan_memory_bytes(int32_t max_clip_t = 17, int32_t max_tile_h = 256,
                             int32_t max_tile_w = 256) const;

    // Full MiniMaxH3VideoVAE.encode() semantics (temporal chunking, last-frame pad,
    // token_drop, spatial tiling + feathered blend, latent mean/std normalization).
    bool encode_video_f32(const float* rgb_ncthw_neg1_1, int32_t num_frames, int32_t height,
                          int32_t width, std::vector<float>& out_latent_ncthw, int32_t& out_c,
                          int32_t& out_t, int32_t& out_h, int32_t& out_w, std::string* err = nullptr);

    // Direct EncoderFCN3D + quant_conv forward (no clip_length/token_drop wrapper).
    // input_is_neg1_1: apply ImageNet pixel normalization first; apply_latent_norm:
    // take the mean half of moments and normalize (else dump raw 48ch moments).
    // Useful for per-tile parity against a torch reference.
    bool encode_fcn3d_direct_f32(const float* input_ncthw, int32_t num_frames, int32_t height,
                                 int32_t width, bool input_is_neg1_1, bool use_spatial_tiling,
                                 bool apply_latent_norm, std::vector<float>& out_ncthw,
                                 int32_t& out_c, int32_t& out_t, int32_t& out_h, int32_t& out_w,
                                 std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- pure host planners (unit-testable without a GPU) ----
TileAxisPlan plan_tile_axis(int32_t input_len, int32_t tile_size, int32_t tile_overlap_min,
                            int32_t vae_ratio);
TileGridPlan plan_tile_grid(int32_t height, int32_t width, int32_t tile_size,
                            int32_t tile_overlap_min, int32_t vae_ratio);
// temporal_ratio: product of temporal downsample strides (4 for H3). tokens_per_chunk
// is derived by walking the downsample chain over clip_length frames.
TemporalChunkPlan plan_temporal_chunks(int32_t num_frames, int32_t clip_length, int32_t token_drop,
                                       const std::vector<int32_t>& time_down,
                                       const std::vector<int32_t>& downsample_kt, int32_t conv_kt);

}  // namespace xpu_vae
