#pragma once
#include "r9700/bf16_gemm.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::upscaler_3d {

// Default MiniMax-H3 VAE latent statistics (used by 3D Latent Upscaler for pre-norm / post-denorm).
// Also dynamically syncable from VideoVAE metadata / tensors when paired.
inline constexpr int32_t kDefaultLatentChannels = 24;
const std::array<float, 24>& default_latents_mean();
const std::array<float, 24>& default_latents_std();

// Temporal slabbing schedule aligned with ComfyUI latent_upscaler.py (SLAB = 16).
struct TemporalSlab {
    int32_t t0 = 0;   // output start frame in clip [0, T)
    int32_t t1 = 0;   // output end frame in clip (exclusive)
    int32_t a = 0;    // input slab start frame with halo: max(t0 - halo, 0)
    int32_t b = 0;    // input slab end frame with halo: min(t1 + halo, T)
};

std::vector<TemporalSlab> build_temporal_slabs(int32_t total_t, int32_t halo, int32_t slab_frames = 16);

// 64 MiB Infinity Cache (L3) resident im2col + BF16 GEMM tiling plan for 3D convolutions.
// Guarantees single-tile working set:
//   col_bytes <= 36 MiB  and  acc_bytes <= 16 MiB  (total tile footprint well inside 64 MiB L3).
struct L3Conv3dTilePlan {
    int32_t total_tokens = 0;     // M_total = T_slab * H * W
    int32_t k_dim = 0;            // K = C_in * kT * kH * kW
    int32_t out_channels = 0;     // N = C_out
    int32_t tile_tokens = 0;      // M_tile chosen so col <= 36 MiB and acc <= 16 MiB
    int32_t num_tiles = 0;
    size_t col_tile_bytes = 0;    // M_tile * K * sizeof(bf16) <= 36 MiB
    size_t acc_tile_bytes = 0;    // M_tile * N * sizeof(f32)  <= 16 MiB
    size_t weight_bytes = 0;      // N * K * sizeof(bf16)
};

L3Conv3dTilePlan plan_l3_conv3d_tiling(
    int32_t t_slab,
    int32_t height,
    int32_t width,
    int32_t in_channels,
    int32_t out_channels,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    size_t max_col_bytes = 36ULL * 1024ULL * 1024ULL,
    size_t max_acc_bytes = 16ULL * 1024ULL * 1024ULL);

// Dynamically probed structure of minimax_h3_latent_upscaler_3d_bf16.safetensors (zero hardcoded constants).
enum class UpscalerBlockKind : uint8_t {
    ResBlockEmb3D = 0,
    TemporalConv = 1,
};

struct Conv3dHostView {
    const __hip_bfloat16* weight = nullptr; // [C_out, C_in / groups, kT, kH, kW]
    const __hip_bfloat16* bias = nullptr;   // [C_out]
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t groups = 1;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;
    int32_t pad_t = 0;
    int32_t pad_h = 0;
    int32_t pad_w = 0;
};

struct GroupNormHostView {
    const __hip_bfloat16* weight = nullptr; // [C]
    const __hip_bfloat16* bias = nullptr;   // [C]
    int32_t channels = 0;
    int32_t num_groups = 32;
    float eps = 1e-5f;
};

struct LinearHostView {
    const __hip_bfloat16* weight = nullptr; // [N, K]
    const __hip_bfloat16* bias = nullptr;   // [N]
    int32_t in_features = 0;
    int32_t out_features = 0;
};

struct ResBlockEmb3DDesc {
    int32_t module_index = -1;
    GroupNormHostView in_norm;
    Conv3dHostView in_conv;
    LinearHostView emb_proj;
    GroupNormHostView out_norm;
    Conv3dHostView out_conv;
};

struct TemporalConvDesc {
    int32_t module_index = -1;
    GroupNormHostView norm;
    Conv3dHostView dwconv;
    Conv3dHostView pwconv;
};

struct UpscalerStageSlot {
    UpscalerBlockKind kind = UpscalerBlockKind::ResBlockEmb3D;
    int32_t sub_index = -1; // index into res_blocks or temporal_blocks
};

struct Upscaler3DConfig {
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t model_channels = 0;
    int32_t emb_channels = 0;
    int32_t num_groups = 32;
    int32_t in_res_blocks = 0;
    int32_t in_temporal_blocks = 0;
    int32_t out_res_blocks = 0;
    int32_t out_temporal_blocks = 0;
    int32_t temporal_kernel = 0;
    int32_t slab_frames = 16;
    float norm_eps = 1e-5f;
    size_t total_tensors = 0;
    size_t mapped_tensors = 0;
    size_t total_weight_bytes = 0;
};

struct UpscalerVramBudget {
    size_t weights_bytes = 0;
    size_t persistent_act_bytes = 0;
    size_t slab_scratch_bytes = 0;
    size_t l3_im2col_col_bytes = 0;
    size_t l3_im2col_acc_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t total_stage_bytes = 0;
    size_t vmm_aligned_bytes = 0;
};

// Pure CPU reference math routines (for offline verification & parity checks).
void cpu_clip_group_norm_stats(
    const float* x_ncthw,
    int32_t batch,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t num_groups,
    float eps,
    float* out_mean,
    float* out_rstd);

// SiLU(GroupNorm(x, clip_stats) * (1 + scale) + shift), emitting NDHWC [B, T_slab, H, W, C].
void cpu_fused_group_norm_mod_silu_ndhwc(
    const float* x_ncthw_slab,
    const float* norm_weight,
    const float* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const float* mod_scale, // optional [C]
    const float* mod_shift, // optional [C]
    float* out_ndhwc,
    int32_t batch,
    int32_t channels,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t num_groups);

// Extract 3D im2col tile rows [row_start, row_start + num_rows) from NDHWC input [T_slab, H, W, C_in]
// into row-major [num_rows, C_in * kT * kH * kW] matching weight [C_out, C_in, kT, kH, kW].
void cpu_im2col3d_ndhwc_tile(
    const float* in_ndhwc,
    float* col_out,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w,
    int32_t row_start,
    int32_t num_rows);

// L3-tiled Conv3D via cpu_im2col3d_ndhwc_tile + GEMM, emitting NCTHW or NDHWC.
void cpu_conv3d_l3_tiled_ref(
    const float* in_ndhwc,
    const float* weight_oikdhw,
    const float* bias,
    float* out_ndhwc,
    int32_t t_slab,
    int32_t h,
    int32_t w,
    int32_t c_in,
    int32_t c_out,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w,
    size_t max_col_bytes = 36ULL * 1024ULL * 1024ULL,
    size_t max_acc_bytes = 16ULL * 1024ULL * 1024ULL);

// Naive direct 3D convolution in NCTHW for ground-truth CPU unit test comparison.
void cpu_conv3d_naive_ncthw(
    const float* in_ncthw,
    const float* weight_oikdhw,
    const float* bias,
    float* out_ncthw,
    int32_t batch,
    int32_t c_in,
    int32_t c_out,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t pad_t,
    int32_t pad_h,
    int32_t pad_w);

// Trilinear align_corners=False resize in NDHWC (matches F.interpolate(mode='trilinear', align_corners=False)).
void cpu_trilinear_upsample3d_ndhwc(
    const float* in_ndhwc,
    float* out_ndhwc,
    int32_t batch,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t out_t,
    int32_t out_h,
    int32_t out_w,
    int32_t channels);

// Spatial 2x PixelShuffle [B, T, H, W, C*4] -> [B, T, H*2, W*2, C] helper.
void cpu_pixel_shuffle_2x_ndhwc(
    const float* in_ndhwc,
    float* out_ndhwc,
    int32_t batch,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t out_channels);

// Native gfx1201 Wave32 HIP kernel launchers (implemented in upscaler_3d.hip).
namespace kernels {

void launch_latent_SecondNorm_ncthw_to_ndhwc(
    const float* in_ncthw,
    const float* mean_c,
    const float* std_c,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream);

void launch_latent_denorm_ndhwc_to_ncthw(
    const __hip_bfloat16* in_ndhwc,
    const float* mean_c,
    const float* std_c,
    float* out_ncthw,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream);

void launch_group_norm_stats_ndhwc(
    const __hip_bfloat16* x_ndhwc,
    float* group_sum,
    float* group_sq_sum,
    int32_t batch, int32_t t, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream);

void launch_group_norm_finalize_stats(
    const float* group_sum,
    const float* group_sq_sum,
    float* out_mean,
    float* out_rstd,
    int32_t batch, int32_t num_groups,
    int64_t elems_per_group, float eps,
    hipStream_t stream);

void launch_fused_group_norm_mod_silu_ndhwc(
    const __hip_bfloat16* x_ndhwc_slab,
    const __hip_bfloat16* norm_weight,
    const __hip_bfloat16* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const __hip_bfloat16* mod_scale, // nullable
    const __hip_bfloat16* mod_shift, // nullable
    __hip_bfloat16* out_ndhwc_slab,
    int32_t batch, int32_t t_slab, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream);

void launch_im2col3d_bf16_tile(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* col_out,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_in,
    int32_t k_t, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start, int32_t num_rows,
    hipStream_t stream);

void launch_temporal_dwconv_ndhwc(
    const __hip_bfloat16* in_ndhwc_slab,
    const __hip_bfloat16* dw_weight, // [C, 1, kT, 1, 1]
    const __hip_bfloat16* dw_bias,   // [C]
    __hip_bfloat16* out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t k_t,
    hipStream_t stream);

void launch_trilinear_upsample3d_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t channels,
    hipStream_t stream);

void launch_pixel_shuffle_2x_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t t, int32_t h, int32_t w, int32_t out_channels,
    hipStream_t stream);

void launch_residual_add_slab_ndhwc(
    __hip_bfloat16* dst_clip_ndhwc,
    const __hip_bfloat16* delta_slab_ndhwc,
    int32_t t_dst_offset,
    int32_t t_slab_offset,
    int32_t t_len,
    int32_t clip_t,
    int32_t slab_t,
    int32_t h, int32_t w, int32_t channels,
    hipStream_t stream);

void launch_repack_conv3d_weight_oikdhw_to_ok(
    const __hip_bfloat16* w_oikdhw,
    __hip_bfloat16* w_ok_ndhwc_order,
    int32_t c_out, int32_t c_in, int32_t k_t, int32_t k_h, int32_t k_w,
    hipStream_t stream);

void launch_silu_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream);

} // namespace kernels

class LatentUpscaler3D {
public:
    struct GpuState;

    LatentUpscaler3D() = default;
    ~LatentUpscaler3D();

    LatentUpscaler3D(const LatentUpscaler3D&) = delete;
    LatentUpscaler3D& operator=(const LatentUpscaler3D&) = delete;

    // Open and dynamically probe all tensors & dimensions from minimax_h3_latent_upscaler_3d_bf16.safetensors.
    // Pure CPU read-only mmap, zero GPU calls.
    bool load_and_probe(const std::string& safetensors_path, std::string* err = nullptr);

    // Compute Stage C VRAM budget for VmmPool (< 8 GiB for 124 frames -> 1088p latent [1, 24, 31, 68, 120]).
    UpscalerVramBudget estimate_vram_budget(
        int32_t batch,
        int32_t latent_t,
        int32_t in_h,
        int32_t in_w,
        int32_t out_h,
        int32_t out_w) const;

    // Bind stage workspace from external VmmPool and upload BF16 weights (GPU runtime path).
    template <typename PoolT = VmmPool>
    bool stage_to_vmm(
        PoolT& pool,
        int32_t max_batch,
        int32_t max_t,
        int32_t max_in_h,
        int32_t max_in_w,
        int32_t max_out_h,
        int32_t max_out_w,
        hipStream_t stream,
        std::string* err = nullptr)
    {
        UpscalerVramBudget budget = estimate_vram_budget(
            max_batch, max_t, max_in_h, max_in_w, max_out_h, max_out_w);
        void* base = pool.allocate_stage(budget.vmm_aligned_bytes, err);
        if (!base) {
            return false;
        }
        staged_base_ = base;
        staged_bytes_ = budget.vmm_aligned_bytes;
        return stage_weights_and_workspace_gpu(
            pool, max_batch, max_t, max_in_h, max_in_w, max_out_h, max_out_w, stream, err);
    }

    // Full GPU Stage C setup inside VmmPool (uploads + repacks all BF16 3D Conv weights,
    // binds L3-tiled im2col + BlasLtContext workspace with zero hidden hipMalloc).
    bool stage_weights_and_workspace_gpu(
        VmmPool& pool,
        int32_t max_batch,
        int32_t max_t,
        int32_t max_in_h,
        int32_t max_in_w,
        int32_t max_out_h,
        int32_t max_out_w,
        hipStream_t stream,
        std::string* err = nullptr);

    // Execute full 3D Latent Upscaler BF16 forward on GPU:
    //   d_in_ncthw:  F32 [batch, 24, t, in_h, in_w] (device pointer)
    //   d_out_ncthw: F32 [batch, 24, t, out_h, out_w] (device pointer)
    bool upscale_gpu(
        const float* d_in_ncthw,
        float* d_out_ncthw,
        int32_t batch,
        int32_t t,
        int32_t in_h,
        int32_t in_w,
        int32_t out_h,
        int32_t out_w,
        hipStream_t stream,
        std::string* err = nullptr);

    // Convenience helper allocating input/output inside the active VmmPool scratch or staging from host.
    bool upscale_host_to_host(
        const float* h_in_ncthw,
        float* h_out_ncthw,
        int32_t batch,
        int32_t t,
        int32_t in_h,
        int32_t in_w,
        int32_t out_h,
        int32_t out_w,
        hipStream_t stream,
        std::string* err = nullptr);

    // Release BlasLtContext handle and unmap VmmPool stage.
    void release_gpu(VmmPool* pool = nullptr);

    void set_latent_stats(const std::vector<float>& mean, const std::vector<float>& std_dev);

    const Upscaler3DConfig& config() const { return cfg_; }
    const std::vector<UpscalerStageSlot>& in_schedule() const { return in_schedule_; }
    const std::vector<UpscalerStageSlot>& out_schedule() const { return out_schedule_; }
    const std::vector<ResBlockEmb3DDesc>& in_res_blocks() const { return in_res_; }
    const std::vector<TemporalConvDesc>& in_temporal_blocks() const { return in_temp_; }
    const std::vector<ResBlockEmb3DDesc>& out_res_blocks() const { return out_res_; }
    const std::vector<TemporalConvDesc>& out_temporal_blocks() const { return out_temp_; }
    const std::vector<std::string>& unmapped_keys() const { return unmapped_keys_; }
    size_t max_conv_weight_bytes() const noexcept;

private:
    SafetensorsMmap mmap_;
    Upscaler3DConfig cfg_{};
    Conv3dHostView conv_in_{};
    LinearHostView embed_0_{};
    LinearHostView embed_2_{};
    std::vector<UpscalerStageSlot> in_schedule_;
    std::vector<ResBlockEmb3DDesc> in_res_;
    std::vector<TemporalConvDesc> in_temp_;
    std::vector<UpscalerStageSlot> out_schedule_;
    std::vector<ResBlockEmb3DDesc> out_res_;
    std::vector<TemporalConvDesc> out_temp_;
    GroupNormHostView norm_out_{};
    Conv3dHostView conv_out_{};
    std::vector<float> latents_mean_;
    std::vector<float> latents_std_;
    std::vector<std::string> unmapped_keys_;

    // Staged device pointers inside caller's VmmPool
    void* staged_base_ = nullptr;
    size_t staged_bytes_ = 0;
    GpuState* gpu_ = nullptr;
    void (*gpu_deleter_)(GpuState*) = nullptr;
};

} // namespace r9700::upscaler_3d
