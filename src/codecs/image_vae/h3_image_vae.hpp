#pragma once
#include "r9700/bf16_gemm.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::image_vae {

// ImageNet pixel statistics aligned with ComfyUI comfy/ldm/minimax/vae.py
inline constexpr std::array<float, 3> kImagenetMean = {0.485f, 0.456f, 0.406f};
inline constexpr std::array<float, 3> kImagenetStd  = {0.229f, 0.224f, 0.225f};

// Default MiniMax H3 latent channel statistics (24 channels, used when checkpoint omits tensor buffers)
inline constexpr std::array<float, 24> kDefaultLatentsMean = {
    0.858090341091156f,  -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
   -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
   -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f,  0.19690127670764923f,
   -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
   -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f,  0.3581933379173279f,
   -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

inline constexpr std::array<float, 24> kDefaultLatentsStd = {
    1.2223774194717407f,  1.2767263650894165f,  1.68317747116088865f, 1.7549455165863037f,
    1.5636216402053833f,  2.194143533706665f,   0.96531379222869875f, 1.05698859691619875f,
    0.841948926448822f,   0.7729952931404114f,  1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f,  0.44988900423049925f, 0.7197399735450745f,  0.69362932443618775f,
    2.961095094680786f,   2.7694199085235595f,  3.0496184825897215f,  2.1088054180145265f,
    3.276226282119751f,   3.1627357006073f,     2.28168129920959475f, 2.6127843856811525f,
};

inline constexpr uint64_t kImageEncodeSeed = 42ULL;
inline constexpr size_t kPinnedStagingBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB H2D staging

enum class ImageVaeWeightFormat : uint8_t {
    Unknown = 0,
    FP16 = 1,
    BF16 = 2,
    FP32 = 3,
};

struct ImageLinearHostDesc {
    const void* weight = nullptr; // [out_features, in_features]
    const void* bias = nullptr;   // [out_features] (nullable)
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t in_features = 0;
    int32_t out_features = 0;
};

struct ImageNormHostDesc {
    const void* weight = nullptr; // [dim]
    const void* bias = nullptr;   // [dim] (nullable for RMSNorm)
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t dim = 0;
    int32_t num_groups = 1;       // 1 for RMSNorm/LayerNorm, 32 for GroupNorm
    float eps = 1e-5f;
};

struct ImageConvHostDesc {
    const void* weight = nullptr; // [out_ch, in_ch, (k_t,) k_h, k_w]
    const void* bias = nullptr;   // [out_ch]
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t ndim = 5;             // 4 for Conv2d (post_quant_conv), 5 for Conv3d
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;
    int32_t stride_t = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
};

struct ImageVitBlockHostDesc {
    int32_t layer_index = -1;
    ImageNormHostDesc norm1;
    ImageLinearHostDesc attn_to_qkv;
    ImageLinearHostDesc attn_to_out;
    const void* scale1 = nullptr;
    DType scale1_dtype = DType::F16;
    ImageNormHostDesc norm2;
    ImageLinearHostDesc ff_w1;    // [2 * ffn_inner, dim] gated SiLU
    ImageLinearHostDesc ff_w2;    // [dim, ffn_inner]
    const void* scale2 = nullptr;
    DType scale2_dtype = DType::F16;
};

struct ImageEncoderResBlockDesc {
    int32_t level_index = -1;
    int32_t block_index = -1;
    ImageNormHostDesc norm1;
    ImageConvHostDesc conv1;
    ImageNormHostDesc norm2;
    ImageConvHostDesc conv2;
    bool has_nin_shortcut = false;
    ImageConvHostDesc nin_shortcut;
};

struct ImageEncoderDownLevelDesc {
    int32_t level_index = -1;
    std::vector<ImageEncoderResBlockDesc> blocks;
    bool has_downsample = false;
    ImageConvHostDesc downsample_conv;
};

struct H3ImageVaeConfig {
    ImageVaeWeightFormat format = ImageVaeWeightFormat::Unknown;
    bool has_tensor_stats = false;
    bool has_metadata_stats = false;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;

    // Dynamically probed dimensions from safetensors
    int32_t embed_dim = 0;            // 24
    int32_t z_channels = 0;           // 24
    bool post_quant_is_2d = true;     // true for MiniMaxH3ImageVAE Conv2d(24,24,1)

    int32_t decoder_layers = 0;       // 24
    int32_t decoder_dim = 0;          // 1024
    int32_t decoder_heads = 0;        // 16
    int32_t decoder_head_dim = 0;     // 64
    int32_t decoder_ffn_inner = 0;    // 4096
    int32_t num_register_tokens = 0;  // 4
    int32_t num_mask_tokens = 0;      // 1
    int32_t out_channels = 0;         // 3
    int32_t patch_size = 0;           // 16
    int32_t patch_size_t = 0;         // 1
    int32_t rope_dims = 2;            // 2 for MiniMaxH3ImageVAE
    int32_t rope_rot_dim = 32;        // int(head_dim * 0.5) = 32
    float rope_theta = 100.0f;
    float norm_eps = 1e-5f;

    // Tiling parameters aligned with ComfyUI MiniMaxH3ImageVAE
    bool tiling = true;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;

    // 3D Causal CNN Encoder parameters (dynamically probed)
    int32_t encoder_in_channels = 0;      // 3
    int32_t encoder_base_ch = 0;          // 128
    int32_t encoder_out_ch = 0;           // 48 (2 * z_channels)
    int32_t encoder_num_levels = 0;       // 6
    int32_t encoder_total_res_blocks = 0; // 12
    int32_t encoder_num_downsamples = 0;  // 4

    // Safetensors accounting
    size_t total_tensors = 0;
    size_t mapped_tensors = 0;
    size_t total_weight_bytes = 0;
};

struct TileAxisPlan {
    std::vector<int32_t> start_idx; // pixel start coordinate of each tile
    std::vector<int32_t> tile_len;  // pixel length of each tile
    std::vector<int32_t> overlaps;  // pixel overlap between tile i and i+1 (N-1 entries)
};

struct H3ImageVaeVramBudget {
    size_t decoder_weights_bytes = 0;
    size_t activation_bytes = 0;
    size_t tile_canvas_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t total_requested_bytes = 0;
    size_t vmm_aligned_bytes = 0;
};

struct ImageVitDeviceLayerBindings {
    const __hip_bfloat16* norm1_w = nullptr;      // [D]
    const __hip_bfloat16* qkv_w = nullptr;        // [3*D, D]
    const __hip_bfloat16* qkv_b = nullptr;        // [3*D]
    const __hip_bfloat16* out_w = nullptr;        // [D, D]
    const __hip_bfloat16* out_b = nullptr;        // [D]
    const __hip_bfloat16* scale1 = nullptr;       // [D]
    const __hip_bfloat16* norm2_w = nullptr;      // [D]
    const __hip_bfloat16* ff_w1_w = nullptr;      // [2*F, D]
    const __hip_bfloat16* ff_w1_b = nullptr;      // [2*F]
    const __hip_bfloat16* ff_w2_w = nullptr;      // [D, F]
    const __hip_bfloat16* ff_w2_b = nullptr;      // [D]
    const __hip_bfloat16* scale2 = nullptr;       // [D]
};

// Pure CPU helpers for 2D RoPE, tile splitting, and linear feather blending
TileAxisPlan split_spatial_tiles_1d(
    int32_t input_len,
    int32_t tile_size = 256,
    int32_t tile_overlap_min = 64,
    int32_t vae_ratio = 16);

void build_2d_rope_cos_sin_cpu(
    std::vector<float>& out_cos,
    std::vector<float>& out_sin,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base = 100.0f);

// Blend 2D grid of decoded tiles [N_y][N_x] where each tile has layout [C, tile_h, tile_w]
// using ComfyUI MiniMaxH3VideoVAE::tiled_decode sequential row/col linear feathering.
std::vector<float> stitch_decoded_tiles_2d_cpu(
    const std::vector<std::vector<std::vector<float>>>& tile_grid_chw,
    int32_t channels,
    int32_t full_h,
    int32_t full_w,
    const TileAxisPlan& y_plan,
    const TileAxisPlan& x_plan);

// Pack float32 CHW [3, H, W] in [0, 1] -> uint8 RGB24 HWC [H, W, 3]
void finalize_chw_to_rgb24_cpu(
    const float* chw_in,
    uint8_t* rgb24_out,
    int32_t height,
    int32_t width,
    bool apply_imagenet_denorm = false);

namespace kernels {

void launch_convert_f16_to_bf16(
    const __half* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream);

void launch_convert_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream);

// Slice tile [B, C, 1, tile_lh, tile_lw] from full latent [B, C, full_lh, full_lw],
// denormalize z * std + mean, apply 1x1 post_quant_conv2d, and emit [B * tile_lh * tile_lw, C_out] BF16.
void launch_extract_denorm_post_quant_2d_bf16(
    const float* z_norm_nchw,
    const float* latents_mean,
    const float* latents_std,
    const float* post_quant_w_f32,
    const float* post_quant_b_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t batch,
    int32_t c_in,
    int32_t c_out,
    int32_t full_lh,
    int32_t full_lw,
    int32_t y0_lh,
    int32_t x0_lw,
    int32_t tile_lh,
    int32_t tile_lw,
    hipStream_t stream);

// Append [num_reg] learned register tokens and 1 zero suffix token per tile in batch.
void launch_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* patch_embeds,   // [B * num_patches, D]
    const __hip_bfloat16* register_tokens,// [num_reg, D]
    __hip_bfloat16* out_seq,              // [B * (num_patches + num_reg + 1), D]
    int32_t batch,
    int32_t num_patches,
    int32_t num_reg,
    int32_t dim,
    hipStream_t stream);

// Build 2D split-half RoPE cos/sin tables [S, rot_dim/2] for latent grid (H, W) + zero-angle suffix.
void launch_build_2d_rope_cos_sin(
    float* out_cos,
    float* out_sin,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* y,
    int32_t M,
    int32_t D,
    float eps,
    hipStream_t stream);

void launch_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const __hip_bfloat16* bias,
    __hip_bfloat16* y,
    int32_t M,
    int32_t D,
    float eps,
    hipStream_t stream);

// Per-head unit-scale QK RMSNorm + 2D Split-Half RoPE inplace on Q and K in qkv_bf16 [B*S, 3*H*D_head].
void launch_qk_unit_rmsnorm_2d_rope_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t batch,
    int32_t S,
    int32_t H,
    int32_t D_head,
    int32_t rot_dim,
    float eps,
    hipStream_t stream);

// Pure native gfx1201 Wave32 BF16->FP32 16x16x16 WMMA FlashAttention (head_dim == 64).
void launch_image_vit_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* qkv_bf16, // [B_tiles * S, 3 * H * 64]
    __hip_bfloat16* out_bf16,       // [B_tiles * S, H * 64]
    int32_t B_tiles,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream);

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_up,  // [M, 2 * inner_dim]
    __hip_bfloat16* out,            // [M, inner_dim]
    int32_t M,
    int32_t inner_dim,
    hipStream_t stream);

void launch_scaled_residual_add_bf16(
    __hip_bfloat16* residual_inout, // [M, D]
    const __hip_bfloat16* delta,    // [M, D]
    const __hip_bfloat16* scale_vec,// [D]
    int32_t M,
    int32_t D,
    hipStream_t stream);

// 16x unpatchify [B, S_stride, C * p * p] -> raw CHW float32 [B, C, H*p, W*p] (before ImageNet finalize).
void launch_unpatchify_2d_chw_f32(
    const __hip_bfloat16* proj_tokens,
    float* out_chw_f32,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_h,
    int32_t latent_w,
    int32_t out_channels,
    int32_t patch_size,
    hipStream_t stream);

// Feather-blend horizontal overlap along X or vertical overlap along Y in CHW float32.
void launch_feather_blend_2d_chw_f32(
    const float* src_a,
    const float* src_b,
    float* dst,
    int32_t channels,
    int32_t a_h,
    int32_t a_w,
    int32_t b_h,
    int32_t b_w,
    int32_t out_h,
    int32_t out_w,
    int32_t blend_extent,
    int32_t axis, // 0 = Y (height), 1 = X (width)
    hipStream_t stream);

// Copy 2D sub-rectangle from src [C, src_h, src_w] to dst [C, dst_h, dst_w].
void launch_copy_subrect_chw_f32(
    const float* src,
    float* dst,
    int32_t channels,
    int32_t src_h,
    int32_t src_w,
    int32_t src_y0,
    int32_t src_x0,
    int32_t dst_h,
    int32_t dst_w,
    int32_t dst_y0,
    int32_t dst_x0,
    int32_t copy_h,
    int32_t copy_w,
    hipStream_t stream);

// Finalize raw canvas [B, 3, H, W] -> ImageNet denorm + clamp [0, 1] + pack RGB24 HWC [B, H, W, 3] + optional float CHW.
void launch_finalize_imagenet_to_rgb24(
    const float* raw_chw,
    float* out_chw_01,     // nullable: [B, 3, H, W] float32 in [0, 1]
    uint8_t* out_rgb24,    // nullable: [B, H, W, 3] uint8
    int32_t batch,
    int32_t height,
    int32_t width,
    hipStream_t stream);

} // namespace kernels

class H3ImageVAE {
public:
    H3ImageVAE() = default;
    ~H3ImageVAE();

    H3ImageVAE(const H3ImageVAE&) = delete;
    H3ImageVAE& operator=(const H3ImageVAE&) = delete;

    // Pure CPU read-only safetensors mmap + dynamic shape & format probing.
    // Strictly rejects INT4 / quantized checkpoints.
    bool load_and_probe(const std::string& safetensors_path, std::string* err = nullptr);

    // Estimate VRAM required for Stage D image decode.
    H3ImageVaeVramBudget estimate_vram_budget(
        int32_t max_pixel_h = 2048,
        int32_t max_pixel_w = 2048,
        int32_t max_tile_batch = 1) const;

    // Stage decoder weights into VmmPool using a 32 MiB hipHostMalloc pinned H2D staging buffer,
    // allocate activation/canvas sub-ranges, and initialize BlasLtContext on VMM workspace.
    bool stage_to_vmm(
        VmmPool& pool,
        int32_t max_pixel_h = 2048,
        int32_t max_pixel_w = 2048,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Pure native gfx1201 GPU decode of normalized latents [1, C, 1, H_lat, W_lat] (or [C, H_lat, W_lat])
    // for arbitrary 32-aligned output pixel resolutions (H = H_lat * 16, W = W_lat * 16).
    // Supports spatial tiling (tile_size=256, overlap>=64) with linear feathering.
    bool decode_gpu(
        const float* host_or_dev_latents_nchw,
        bool latents_on_device,
        int32_t latent_h,
        int32_t latent_w,
        std::vector<uint8_t>* out_rgb24_hwc,
        std::vector<float>* out_float_chw_01 = nullptr,
        bool enable_tiling = true,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Release hipBLASLt handle, 32 MiB pinned staging buffer, and VMM stage allocation.
    void release_gpu(VmmPool* pool = nullptr);

    // Pure CPU reference decode for offline parity & small-resolution verification (zero GPU calls).
    // Input: normalized latents [1, C, 1, latent_h, latent_w].
    // Output: float32 CHW [3, H, W] in [0, 1] and optional RGB24 HWC [H, W, 3].
    bool decode_cpu(
        const float* latents_nchw,
        int32_t latent_h,
        int32_t latent_w,
        std::vector<float>& out_chw_01,
        std::vector<uint8_t>* out_rgb24_hwc = nullptr,
        bool enable_tiling = true,
        int32_t max_layers = -1,
        std::string* err = nullptr) const;

    // Pure CPU single-frame reference image encoder for H3-Image editing / reference conditioning.
    // Input: float32 CHW [3, H, W] in [-1, 1] (or [0, 1] if input_in_zero_one == true), 32-aligned H, W.
    // If sample_posterior == false, uses deterministic posterior mean; otherwise adds N(0,1) noise.
    bool encode_cpu(
        const float* image_chw,
        int32_t height,
        int32_t width,
        std::vector<float>& out_latents_nchw,
        bool input_in_zero_one = false,
        bool sample_posterior = false,
        const float* custom_noise_nchw = nullptr,
        bool enable_tiling = true,
        std::string* err = nullptr) const;

    const H3ImageVaeConfig& config() const { return cfg_; }
    const ImageConvHostDesc& post_quant_conv() const { return post_quant_conv_; }
    const ImageConvHostDesc& quant_conv() const { return quant_conv_; }
    const ImageLinearHostDesc& decoder_x_embedder() const { return dec_x_embedder_; }
    const ImageNormHostDesc& decoder_norm_out() const { return dec_norm_out_; }
    const ImageLinearHostDesc& decoder_proj_out() const { return dec_proj_out_; }
    const std::vector<ImageVitBlockHostDesc>& decoder_blocks() const { return dec_blocks_; }
    const std::vector<ImageEncoderDownLevelDesc>& encoder_levels() const { return enc_levels_; }
    const std::vector<std::string>& unmapped_keys() const { return unmapped_keys_; }
    bool is_gpu_staged() const { return gpu_staged_; }

private:
    bool decode_single_tile_cpu(
        const float* z_denorm_chw,
        int32_t tile_lh,
        int32_t tile_lw,
        std::vector<float>& out_raw_chw,
        int32_t max_layers,
        std::string* err) const;

    bool encode_single_tile_moments_cpu(
        const float* norm_img_chw,
        int32_t tile_h,
        int32_t tile_w,
        std::vector<float>& out_moments_chw,
        std::string* err) const;

    bool decode_single_tile_gpu(
        int32_t y0_lh,
        int32_t x0_lw,
        int32_t tile_lh,
        int32_t tile_lw,
        const float* d_z_full,
        int32_t full_lh,
        int32_t full_lw,
        float* d_tile_raw_chw,
        hipStream_t stream,
        std::string* err);

    SafetensorsMmap mmap_;
    H3ImageVaeConfig cfg_{};

    // Host descriptors mapped directly into safetensors mmap
    ImageConvHostDesc quant_conv_{};
    ImageConvHostDesc post_quant_conv_{};
    const void* dec_register_tokens_ = nullptr;
    DType dec_register_dtype_ = DType::F16;
    const void* dec_mask_token_ = nullptr;
    DType dec_mask_dtype_ = DType::F16;
    ImageLinearHostDesc dec_x_embedder_{};
    std::vector<ImageVitBlockHostDesc> dec_blocks_;
    ImageNormHostDesc dec_norm_out_{};
    ImageLinearHostDesc dec_proj_out_{};

    ImageConvHostDesc enc_conv_in_{};
    std::vector<ImageEncoderDownLevelDesc> enc_levels_;
    ImageNormHostDesc enc_norm_out_{};
    ImageConvHostDesc enc_conv_out_{};
    std::vector<std::string> unmapped_keys_;

    // Staged GPU state (all device memory sub-allocated from VmmPool)
    bool gpu_staged_ = false;
    void* staged_pool_base_ = nullptr;
    int32_t staged_max_h_ = 0;
    int32_t staged_max_w_ = 0;
    int32_t staged_max_s_ = 0;
    void* pinned_staging_ = nullptr;
    size_t pinned_staging_bytes_ = 0;
#ifndef R9700_H3_IMAGE_VAE_CPU_ONLY
    r9700::kernels::BlasLtContext blas_ctx_;
#endif

    // Device pointers inside VmmPool
    float* d_latents_mean_ = nullptr;
    float* d_latents_std_ = nullptr;
    float* d_post_quant_w_ = nullptr;
    float* d_post_quant_b_ = nullptr;
    __hip_bfloat16* d_register_tokens_ = nullptr;
    __hip_bfloat16* d_x_embed_w_ = nullptr;
    __hip_bfloat16* d_x_embed_b_ = nullptr;
    std::vector<ImageVitDeviceLayerBindings> d_blocks_;
    __hip_bfloat16* d_norm_out_w_ = nullptr;
    __hip_bfloat16* d_norm_out_b_ = nullptr;
    __hip_bfloat16* d_proj_out_w_ = nullptr;
    __hip_bfloat16* d_proj_out_b_ = nullptr;

    // Device activation & canvas workspace inside VmmPool
    float* d_z_in_ = nullptr;
    __hip_bfloat16* d_patch_in_ = nullptr;
    __hip_bfloat16* d_patch_emb_ = nullptr;
    __hip_bfloat16* d_x_seq_ = nullptr;
    __hip_bfloat16* d_norm_buf_ = nullptr;
    __hip_bfloat16* d_qkv_buf_ = nullptr;
    __hip_bfloat16* d_attn_out_ = nullptr;
    __hip_bfloat16* d_ff1_buf_ = nullptr;
    __hip_bfloat16* d_ff_mid_buf_ = nullptr;
    __hip_bfloat16* d_proj_buf_ = nullptr;
    __hip_bfloat16* d_unpatch_tok_ = nullptr;
    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;
    float* d_tile_raw_ = nullptr;
    float* d_blend_tmp_a_ = nullptr;
    float* d_blend_tmp_b_ = nullptr;
    float* d_left_tail_ = nullptr;
    float* d_strip_ = nullptr;
    float* d_new_strip_ = nullptr;
    float* d_canvas_ = nullptr;
    float* d_out_chw_01_ = nullptr;
    uint8_t* d_out_rgb24_ = nullptr;
};

} // namespace r9700::image_vae
