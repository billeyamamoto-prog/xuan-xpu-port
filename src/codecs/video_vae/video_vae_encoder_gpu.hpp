#pragma once

#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace r9700::video_vae {

struct SpatialTileAxisPlan {
    std::vector<int32_t> starts;
    std::vector<int32_t> lens;
    std::vector<int32_t> overlaps;
};

struct SpatialTileGridPlan {
    int32_t input_h = 0;
    int32_t input_w = 0;
    int32_t latent_h = 0;
    int32_t latent_w = 0;
    int32_t ratio = 8;
    bool tiled = false;
    SpatialTileAxisPlan y_axis;
    SpatialTileAxisPlan x_axis;
};

struct TemporalClipChunkPlan {
    int32_t num_frames = 0;
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t temporal_downsample = 4;
    bool single_frame_mode = false;
    int32_t num_chunks = 0;
    int32_t tokens_per_chunk = 0;
    int32_t raw_total_tokens = 0;
    int32_t kept_tokens = 0;
    std::vector<int32_t> chunk_start_frame;
    std::vector<int32_t> chunk_valid_frames;
};

struct VideoVaeEncoderMemoryBudget {
    int32_t max_clip_t = 0;
    int32_t max_tile_h = 0;
    int32_t max_tile_w = 0;
    DType compute_dtype = DType::F16;
    size_t weight_bytes = 0;
    size_t activation_a_bytes = 0;
    size_t activation_b_bytes = 0;
    size_t activation_c_bytes = 0;
    size_t l3_col_tile_bytes = 0;
    size_t l3_acc_tile_bytes = 0;
    size_t norm_stats_bytes = 0;
    size_t blaslt_workspace_bytes = 0;
    size_t total_requested_bytes = 0;
    size_t total_vmm_mapped_bytes = 0;
    size_t pinned_staging_bytes = 0;
};

// Pure CPU planners for spatial tiling, linear feathering weights, L3 3D conv tiling, and temporal chunking.
SpatialTileAxisPlan plan_spatial_tile_axis(
    int32_t input_len,
    int32_t tile_size,
    int32_t tile_overlap_min,
    int32_t vae_ratio);

SpatialTileGridPlan plan_spatial_tile_grid(
    int32_t height,
    int32_t width,
    int32_t tile_size,
    int32_t tile_overlap_min,
    int32_t vae_ratio);

TemporalClipChunkPlan plan_temporal_clip_chunks(
    int32_t num_frames,
    int32_t clip_length,
    int32_t token_drop,
    int32_t temporal_downsample);

void compute_linear_feather_ramp(
    int32_t overlap_ext,
    std::vector<float>& out_prev_w,
    std::vector<float>& out_cur_w);

upscaler_3d::L3Conv3dTilePlan plan_video_enc_l3_conv3d_tiling(
    int32_t out_t,
    int32_t out_h,
    int32_t out_w,
    int32_t in_channels,
    int32_t out_channels,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    size_t elem_bytes = 2,
    size_t max_col_bytes = 36ULL * 1024ULL * 1024ULL,
    size_t max_acc_bytes = 16ULL * 1024ULL * 1024ULL);

namespace gpu_enc_kernels {

inline constexpr int32_t kMaxGnSpatialChunks = 64;

void launch_video_enc_repack_weight_oikdhw_to_ok(
    const void* src_oikdhw,
    DType src_dtype,
    void* dst_ok_ndhwc,
    DType dst_dtype,
    int32_t c_out,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    hipStream_t stream);

void launch_video_enc_ncthw_to_ndhwc(
    const float* in_ncthw,
    void* out_ndhwc,
    DType out_dtype,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    bool apply_imagenet_norm,
    hipStream_t stream);

void launch_video_enc_ndhwc_to_ncthw_f32(
    const void* in_ndhwc,
    DType in_dtype,
    float* out_ncthw,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    hipStream_t stream);

void launch_video_enc_temporal_groupnorm_stats_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    float* partial_scratch,
    float* out_mean_tg,
    float* out_rstd_tg,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    float eps,
    hipStream_t stream);

void launch_video_enc_temporal_groupnorm_silu_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    const float* gamma_f32,
    const float* beta_f32,
    const float* mean_tg,
    const float* rstd_tg,
    void* y_ndhwc,
    DType y_dtype,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    hipStream_t stream);

void launch_video_enc_causal_im2col3d_ndhwc_tile(
    const void* in_ndhwc,
    DType io_dtype,
    void* col_mk,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_in,
    int32_t out_h,
    int32_t out_w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start,
    int32_t num_rows,
    hipStream_t stream);

void launch_video_enc_f32_bias_residual_to_ndhwc(
    const float* acc_mn_f32,
    const float* bias_f32,
    const void* residual_ndhwc_row,
    DType out_dtype,
    void* out_ndhwc_row,
    int32_t num_rows,
    int32_t c_out,
    hipStream_t stream);

} // namespace gpu_enc_kernels

class VideoVaeEncoderGpu {
public:
    static constexpr size_t kPinnedStagingBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kBlasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kL3MaxColBytes = 36ULL * 1024ULL * 1024ULL;
    static constexpr size_t kL3MaxAccBytes = 16ULL * 1024ULL * 1024ULL;

    VideoVaeEncoderGpu();
    ~VideoVaeEncoderGpu();
    VideoVaeEncoderGpu(const VideoVaeEncoderGpu&) = delete;
    VideoVaeEncoderGpu& operator=(const VideoVaeEncoderGpu&) = delete;
    VideoVaeEncoderGpu(VideoVaeEncoderGpu&&) noexcept;
    VideoVaeEncoderGpu& operator=(VideoVaeEncoderGpu&&) noexcept;

    // Pure CPU safetensors mmap + dynamic architecture probing (zero GPU calls).
    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept;
    const VideoVaeMultiFrameSchema& schema() const noexcept;
    DType compute_dtype() const noexcept;
    size_t required_weight_bytes() const noexcept;

    // Pure CPU memory & VMM sub-range planner (callable with zero GPUs visible).
    bool plan_memory_budget(
        int32_t max_clip_t,
        int32_t max_tile_h,
        int32_t max_tile_w,
        VideoVaeEncoderMemoryBudget& out_budget,
        std::string* err = nullptr) const;

    // Stage encoder weights + L3 im2col/GEMM workspace into caller's VmmPool via 32 MiB pinned H2D staging.
    bool stage_to_vmm(
        VmmPool& pool,
        int32_t max_clip_t = 17,
        int32_t max_tile_h = 256,
        int32_t max_tile_w = 256,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Release GPU handles/staging cleanly (caller's VmmPool::release_stage unmaps physical pages).
    void release_gpu();
    bool is_staged() const noexcept;

    // Full MiniMaxH3VideoVAE.encode() causal 3D forward on GPU using caller's VmmPool.
    bool encode_video_f32_vmm(
        VmmPool& pool,
        const float* rgb_ncthw_neg1_1,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        std::vector<float>& out_latent_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Direct EncoderFCN3D + quant_conv forward on GPU using caller's VmmPool.
    bool encode_fcn3d_direct_f32_vmm(
        VmmPool& pool,
        const float* input_ncthw,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        bool input_is_neg1_1,
        bool use_spatial_tiling,
        bool apply_latent_norm,
        std::vector<float>& out_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Drop-in signature parity with VideoVaeMultiFrameEncoderCpu::encode_video_f32.
    bool encode_video_f32(
        const float* rgb_ncthw_neg1_1,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        std::vector<float>& out_latent_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

    // Drop-in signature parity with VideoVaeMultiFrameEncoderCpu::encode_fcn3d_direct_f32.
    bool encode_fcn3d_direct_f32(
        const float* input_ncthw,
        int32_t num_frames,
        int32_t height,
        int32_t width,
        bool input_is_neg1_1,
        bool use_spatial_tiling,
        bool apply_latent_norm,
        std::vector<float>& out_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace r9700::video_vae
