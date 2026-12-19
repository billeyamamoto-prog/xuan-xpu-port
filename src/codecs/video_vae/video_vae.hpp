#pragma once
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"
#include <hip/hip_fp16.h>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace r9700::video_vae {

// ImageNet normalization constants aligned with ComfyUI vae.py
inline constexpr std::array<float, 3> kImagenetMean = {0.485f, 0.456f, 0.406f};
inline constexpr std::array<float, 3> kImagenetStd  = {0.229f, 0.224f, 0.225f};

enum class VideoVaeWeightFormat : uint8_t {
    Unknown = 0,
    FP16 = 1,          // minimax_h3_video_vae_fp16.safetensors (562 tensors)
    INT8_CONVROT = 2,  // minimax_h3_video_vae_int8_convrot.safetensors (850 tensors)
};

// Host-side descriptor for either dense (F16/F32) or ConvRot INT8 linear layer.
struct VaeLinearHostDesc {
    const void* weight = nullptr;      // F16, F32, or I8 [N, K]
    const void* bias = nullptr;        // F16 or F32 [N] (nullable)
    const float* weight_scale = nullptr; // F32 [N, 1] for INT8_CONVROT
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t in_features = 0;
    int32_t out_features = 0;
    bool is_quantized = false;
    bool convrot = false;
    int32_t convrot_groupsize = 0;
    std::string quant_format;
};

struct VaeNormHostDesc {
    const void* weight = nullptr;      // F16 or F32 [C]
    const void* bias = nullptr;        // F16 or F32 [C] (nullable for RMSNorm)
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t dim = 0;
    int32_t num_groups = 1;            // 1 for LayerNorm/RMSNorm, 32 for GroupNorm
    float eps = 1e-5f;
};

struct VaeConv3dHostDesc {
    const void* weight = nullptr;      // F16 or F32 [C_out, C_in, kT, kH, kW]
    const void* bias = nullptr;        // F16 or F32 [C_out]
    DType weight_dtype = DType::F16;
    DType bias_dtype = DType::F16;
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;
    int32_t stride_t = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
};

// ViT3D Decoder TransformerBlock descriptor (dynamically probed).
struct Vit3dBlockDesc {
    int32_t layer_index = -1;
    VaeNormHostDesc norm1;
    VaeLinearHostDesc attn_to_qkv;
    VaeLinearHostDesc attn_to_out;
    const void* scale1 = nullptr;
    DType scale1_dtype = DType::F16;
    VaeNormHostDesc norm2;
    VaeLinearHostDesc ff_w1; // gated SiLU [2 * inner_dim, dim]
    VaeLinearHostDesc ff_w2; // [dim, inner_dim]
    const void* scale2 = nullptr;
    DType scale2_dtype = DType::F16;
};

// 3D Causal CNN Encoder ResnetBlock3D descriptor.
struct EncoderResBlock3dDesc {
    int32_t level_index = -1;
    int32_t block_index = -1;
    bool is_pruned_shortcut = false;
    VaeNormHostDesc norm1;
    VaeConv3dHostDesc conv1;
    VaeNormHostDesc norm2;
    VaeConv3dHostDesc conv2;
    bool has_nin_shortcut = false;
    VaeConv3dHostDesc nin_shortcut;
};

struct EncoderDownLevelDesc {
    int32_t level_index = -1;
    std::vector<EncoderResBlock3dDesc> blocks;
    bool has_downsample = false;
    VaeConv3dHostDesc downsample_conv;
};

struct VideoVaeConfig {
    VideoVaeWeightFormat format = VideoVaeWeightFormat::Unknown;
    // Latent stats (from __metadata__.minimax_h3_video_vae and/or latents_mean/std tensors)
    bool has_metadata_stats = false;
    bool has_tensor_stats = false;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;

    // Top-level convs
    int32_t embed_dim = 0;            // 24
    int32_t z_channels = 0;           // 24

    // ViT3D Decoder parameters (all dynamically inferred from tensor shapes)
    int32_t decoder_layers = 0;       // 36
    int32_t decoder_dim = 0;          // 2048
    int32_t decoder_heads = 0;        // 32
    int32_t decoder_head_dim = 0;     // 64
    int32_t decoder_ffn_inner = 0;    // 8192
    int32_t num_register_tokens = 0;  // 4
    int32_t num_mask_tokens = 0;      // 1
    int32_t out_channels = 0;         // 3
    int32_t patch_size = 0;           // 16
    int32_t patch_size_t = 0;         // 4
    int32_t rope_dims = 3;
    int32_t rope_rot_dim = 48;        // int(dim_head * 0.75) = 48
    float rope_theta = 100.0f;
    float norm_eps = 1e-5f;

    // Temporal & spatial chunking parameters aligned with MiniMaxH3VideoVAE
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;

    // 3D Causal CNN Encoder parameters (dynamically inferred)
    int32_t encoder_in_channels = 0;  // 3
    int32_t encoder_base_ch = 0;      // 128
    int32_t encoder_out_ch = 0;       // 48 (2 * z_channels)
    int32_t encoder_num_levels = 0;   // 6
    int32_t encoder_total_res_blocks = 0; // 12
    int32_t encoder_num_downsamples = 0;  // 4

    // Accounting
    size_t total_tensors = 0;
    size_t mapped_tensors = 0;
    size_t total_weight_bytes = 0;
    int32_t convrot_groupsize = 0;    // 256 when INT8_CONVROT
};

struct VideoVaeVramBudget {
    size_t decoder_weights_bytes = 0;
    size_t encoder_weights_bytes = 0;
    size_t tile_token_act_bytes = 0;
    size_t attn_qkv_workspace_bytes = 0;
    size_t ffn_workspace_bytes = 0;
    size_t convrot_quant_scratch_bytes = 0;
    size_t decoded_chunk_rgb_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t total_stage_d_bytes = 0;
    size_t vmm_aligned_bytes = 0;
};

// Device-ready execution views hooking directly into existing gfx1201 Wave32 WMMA kernels:
//   - r9700::kernels::launch_gemm_i8_bf16 / QuantWeightView (for INT8_CONVROT)
//   - r9700::kernels::BlasLtContext::linear_bf16            (for FP16->BF16 path)
//   - r9700::kernels::launch_attn_dense_wmma                (for ViT3D Multi-Head Attention)
struct Vit3dDeviceLayerBindings {
    const __hip_bfloat16* norm1_w = nullptr;
    QuantWeightView qkv_i8{};
    const __hip_bfloat16* qkv_bf16_w = nullptr;
    const __hip_bfloat16* qkv_bf16_b = nullptr;
    QuantWeightView out_i8{};
    const __hip_bfloat16* out_bf16_w = nullptr;
    const __hip_bfloat16* out_bf16_b = nullptr;
    const __hip_bfloat16* scale1_bf16 = nullptr;

    const __hip_bfloat16* norm2_w = nullptr;
    QuantWeightView ff_w1_i8{};
    const __hip_bfloat16* ff_w1_bf16_w = nullptr;
    const __hip_bfloat16* ff_w1_bf16_b = nullptr;
    QuantWeightView ff_w2_i8{};
    const __hip_bfloat16* ff_w2_bf16_w = nullptr;
    const __hip_bfloat16* ff_w2_bf16_b = nullptr;
    const __hip_bfloat16* scale2_bf16 = nullptr;
};

// --- Pure CPU Reference Math & Layout Utilities ---

// Denormalize latent z_raw = z_norm * latents_std + latents_mean on NCTHW [B, C, T, H, W].
void cpu_denormalize_latents_ncthw(
    const float* z_norm,
    const float* latents_mean,
    const float* latents_std,
    float* z_out,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w);

// 1x1x1 post_quant_conv on NCTHW [B, C_in, T, H, W] -> token patches [B, T*H*W, C_out].
void cpu_post_quant_conv_to_tokens(
    const float* z_ncthw,
    const float* conv_w_f32, // [C_out, C_in]
    const float* conv_b_f32, // [C_out]
    float* tokens_out,       // [B, T*H*W, C_out]
    int32_t batch, int32_t c_in, int32_t c_out, int32_t t, int32_t h, int32_t w);

// Assemble ViT3D sequence: [x_embed(patches), register_tokens (4), zero_suffix (1)].
// Matches ViT3DDecoder.forward: num_suffix = 1 + num_register_tokens.
void cpu_assemble_vit3d_tokens(
    const float* patch_embeds,    // [B, N_patches, D]
    const float* register_tokens, // [num_reg, D]
    float* seq_out,               // [B, N_patches + num_reg + 1, D]
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim);

// Build 3D normalized coordinates in [-1, 1] + zero suffix coordinates, and compute split-half RoPE cos/sin.
// Matches create_token_ids((T, H, W)) and RotaryEmbeddingND(rot_dim=48, base=100.0, n_dim=3).
void cpu_build_vit3d_rope_cos_sin(
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base,
    std::vector<float>& out_cos, // [S, rot_dim / 2]
    std::vector<float>& out_sin  // [S, rot_dim / 2]
);

// Unpatchify token patches [B, T*H*W, out_ch * pt * p * p] -> RGB frames [B, T*pt, H*p, W*p, out_ch]
// with optional ImageNet denormalization + [0, 1] clamp (matching _finalize_pixels).
void cpu_unpatchify_to_thwc(
    const float* patch_tokens, // [B, T*H*W, C * pt * p * p]
    float* out_bthwc,          // [B, T*pt, H*p, W*p, C]
    int32_t batch,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t out_channels,
    int32_t patch_size_t,
    int32_t patch_size,
    bool finalize_imagenet_rgb = true);

// Inverse patchify: RGB frames [B, T*pt, H*p, W*p, C] -> [B, T*H*W, C * pt * p * p].
void cpu_patchify_from_thwc(
    const float* in_bthwc,
    float* patch_tokens,
    int32_t batch,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t channels,
    int32_t patch_size_t,
    int32_t patch_size);

// Temporal chunking output frame count aligned with MiniMaxH3VideoVAE.decode_output_shape.
int32_t compute_decoded_frame_count(
    int32_t latent_t,
    int32_t vae_ratio_t = 4,
    int32_t clip_length = 17,
    int32_t token_drop = 3,
    bool noncausal = false);

// Spatial tile split aligned with MiniMaxH3VideoVAE.split_tiles.
struct SpatialTilePlan {
    std::vector<int32_t> starts;
    std::vector<int32_t> lengths;
    std::vector<int32_t> overlaps;
};
SpatialTilePlan plan_spatial_tiles(int32_t pixel_len, int32_t tile_size = 256, int32_t min_overlap = 64, int32_t vae_ratio = 16);

// --- Native gfx1201 Wave32 HIP Kernel Launchers (implemented in video_vae.hip) ---
struct SpatialTileGpuDesc {
    int32_t py0;
    int32_t px0;
    int32_t w_offset;
};

namespace kernels {

void launch_denorm_post_quant_to_tokens_bf16(
    const float* z_norm_ncthw,         // [B, C, T, H, W]
    const float* latents_mean,         // [C]
    const float* latents_std,          // [C]
    const float* post_quant_w_f32,     // [C_out, C_in] (1x1x1 conv)
    const float* post_quant_b_f32,     // [C_out]
    __hip_bfloat16* out_tokens_bf16,   // [B, T*H*W, C_out]
    int32_t batch, int32_t c_in, int32_t c_out,
    int32_t t, int32_t h, int32_t w,
    hipStream_t stream);

void launch_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* patch_embeds,    // [B, N_patches, D]
    const __hip_bfloat16* register_tokens, // [num_reg, D]
    __hip_bfloat16* out_seq,               // [B, N_patches + num_reg + 1, D]
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim,
    hipStream_t stream);

void launch_build_3d_rope_cos_sin(
    float* out_cos, // [S, rot_dim / 2]
    float* out_sin, // [S, rot_dim / 2]
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,      // [M, D]
    const __hip_bfloat16* weight, // [D] (nullable for unit-scale RMSNorm)
    __hip_bfloat16* y,            // [M, D]
    int32_t M, int32_t D, float eps,
    hipStream_t stream);

void launch_layernorm_bf16(
    const __hip_bfloat16* x,      // [M, D]
    const __hip_bfloat16* weight, // [D]
    const __hip_bfloat16* bias,   // [D]
    __hip_bfloat16* y,            // [M, D]
    int32_t M, int32_t D, float eps,
    hipStream_t stream);

void launch_qk_unit_rmsnorm_3d_rope_bf16(
    __hip_bfloat16* qkv_bf16, // [B*S, 3 * H * D_head] inplace on Q and K
    const float* cos_f32,     // [S, rot_dim / 2]
    const float* sin_f32,     // [S, rot_dim / 2]
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps,
    hipStream_t stream);

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_up, // [M, 2 * inner_dim] (chunk 0 = gate, chunk 1 = up; or interleaved)
    __hip_bfloat16* out,           // [M, inner_dim]
    int32_t M, int32_t inner_dim,
    hipStream_t stream);

void launch_gelu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int64_t numel,
    hipStream_t stream);

void launch_scaled_residual_add_bf16(
    __hip_bfloat16* residual_inout,    // [M, D]
    const __hip_bfloat16* delta,       // [M, D]
    const __hip_bfloat16* scale_vec,   // [D]
    int32_t M, int32_t D,
    hipStream_t stream);

void launch_unpatchify_finalize_rgb_thwc(
    const __hip_bfloat16* proj_tokens, // [B, S_stride, out_ch * pt * p * p] (reads first T*H*W rows per batch)
    float* out_rgb_bthwc,              // [B, T*pt, H*p, W*p, 3] in [0, 1]
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb,
    hipStream_t stream);

void launch_patchify_rgb_thwc_to_bf16(
    const float* in_rgb_bthwc,         // [B, T*pt, H*p, W*p, C]
    __hip_bfloat16* out_patch_tokens,  // [B, T*H*W, C * pt * p * p]
    int32_t batch,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t channels, int32_t patch_size_t, int32_t patch_size,
    hipStream_t stream);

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

// Native gfx1201 Wave32 BF16 16x16x16 WMMA FlashAttention for ViT3D head_dim == 64.
void launch_vit3d_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* qkv_bf16, // [S, 3 * H * 64]
    __hip_bfloat16* out_bf16,       // [S, H * 64]
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream);

void launch_vit3d_flash_attn_d64_wmma_bf16_batched(
    const __hip_bfloat16* qkv_bf16, // [B_tiles * S, 3 * H * 64]
    __hip_bfloat16* out_bf16,       // [B_tiles * S, H * 64]
    int32_t B_tiles,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream);

void launch_vit3d_flash_attn_d64_q8_fp8_batched(
    const __hip_bfloat16* qkv_bf16, // [B_tiles * S, 3 * H * 64]
    __hip_bfloat16* out_bf16,       // [B_tiles * S, H * 64]
    void* workspace,
    size_t ws_bytes,
    int32_t B_tiles,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream);

void launch_vit3d_rmsnorm_convrot_quant_i8(
    __hip_bfloat16* x_inout,
    const __hip_bfloat16* res_delta,
    const __hip_bfloat16* res_scale,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* fallback_norm_buf,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t M, int32_t D, int32_t group_size,
    float eps, bool tiled_a, hipStream_t stream);

void launch_scaled_residual_vec8_bf16(
    __hip_bfloat16* residual_inout,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* scale_vec,
    int32_t M, int32_t D, hipStream_t stream);

void launch_vit3d_qk_norm_rope_d64_fast_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps, hipStream_t stream);

void launch_blend_spatial_tiles_rgb_f32(
    const float* tile_rgb,
    const SpatialTileGpuDesc* descs,
    const float* tile_weights,
    const float* inv_wsum,
    float* chunk_acc,
    int32_t b_cur, int32_t clip_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch, hipStream_t stream);

void launch_finalize_chunk_rgb_f32(
    const float* chunk_acc,
    const float* prev_tail,
    float* dst_rgb,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames,
    hipStream_t stream);

void launch_vit3d_ff1_swiglu_bf16(
    const int8_t* a_i8,
    const r9700::QuantWeightView& w_ff1,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream);

} // namespace kernels

class VideoVAE {
public:
    VideoVAE() = default;
    ~VideoVAE() = default;

    VideoVAE(const VideoVAE&) = delete;
    VideoVAE& operator=(const VideoVAE&) = delete;

    // Open and dynamically probe either minimax_h3_video_vae_fp16.safetensors (562 tensors)
    // or minimax_h3_video_vae_int8_convrot.safetensors (850 tensors) + __metadata__.minimax_h3_video_vae.
    // Pure CPU read-only mmap, zero GPU calls.
    bool load_and_probe(const std::string& safetensors_path, std::string* err = nullptr);

    // Estimate Stage D VRAM budget for VmmPool (< 18 GiB even at 1088p + Audio VAE).
    VideoVaeVramBudget estimate_vram_budget(
        int32_t max_tile_batch = 2,
        int32_t chunk_latent_t = 5,
        int32_t tile_pixel_h = 256,
        int32_t tile_pixel_w = 256,
        bool include_encoder_weights = false,
        size_t audio_vae_reserve_bytes = 600ULL * 1024ULL * 1024ULL) const;

    // Reserve Stage D arena in caller's VmmPool.
    template <typename PoolT = VmmPool>
    bool stage_decoder_to_vmm(
        PoolT& pool,
        int32_t max_tile_batch,
        int32_t chunk_latent_t,
        int32_t tile_pixel_h,
        int32_t tile_pixel_w,
        hipStream_t stream,
        std::string* err = nullptr)
    {
        VideoVaeVramBudget budget = estimate_vram_budget(
            max_tile_batch, chunk_latent_t, tile_pixel_h, tile_pixel_w, false);
        void* base = pool.allocate_stage(budget.vmm_aligned_bytes, err);
        if (!base) {
            return false;
        }
        staged_base_ = base;
        staged_bytes_ = budget.vmm_aligned_bytes;
        (void)stream;
        return true;
    }

    // Execute single ViT3D TransformerBlock via existing gfx1201 Wave32 WMMA interfaces
    // (launch_gemm_i8_bf16 / BlasLtContext::linear_bf16 / launch_attn_dense_wmma).
    template <typename BlasCtxT = r9700::kernels::BlasLtContext>
    bool run_vit3d_block_gpu(
        int32_t layer_idx,
        const Vit3dDeviceLayerBindings& bind,
        __hip_bfloat16* x_seq,          // [S, D] in/out
        __hip_bfloat16* norm_buf,       // [S, D]
        __hip_bfloat16* qkv_buf,        // [S, 3*D]
        __hip_bfloat16* attn_out_buf,   // [S, D]
        __hip_bfloat16* ff1_buf,        // [S, 2*ffn_inner]
        __hip_bfloat16* ff_mid_buf,     // [S, ffn_inner]
        __hip_bfloat16* proj_out_buf,   // [S, D]
        int8_t* act_q_i8_scratch,       // [S_pad, max_K] for INT8_CONVROT
        float* act_scale_scratch,       // [S] for INT8_CONVROT
        void* attn_workspace,
        const float* rope_cos,
        const float* rope_sin,
        int32_t seq_len,
        BlasCtxT* blas_ctx,
        hipStream_t stream,
        std::string* err = nullptr,
        int32_t batch_tiles = 1,
        const __hip_bfloat16* prev_res2_delta = nullptr,
        const __hip_bfloat16* prev_res2_scale = nullptr) const
    {
        const int32_t D = cfg_.decoder_dim;
        const int32_t H = cfg_.decoder_heads;
        const int32_t Dh = cfg_.decoder_head_dim;
        const int32_t F = cfg_.decoder_ffn_inner;
        const int32_t M_total = batch_tiles * seq_len;
        const bool is_i8 = (cfg_.format == VideoVaeWeightFormat::INT8_CONVROT);
        const bool prof = (std::getenv("R9700_VAE_PROFILE") != nullptr);
        static double s_t_qkv = 0, s_t_rope = 0, s_t_attn = 0, s_t_out = 0, s_t_ff1 = 0, s_t_ff2 = 0;
        static int64_t s_calls = 0, s_tile_layers = 0;
        auto sync_now = [&]() {
            if (prof) (void)hipStreamSynchronize(stream);
            return std::chrono::steady_clock::now();
        };
        auto p0 = sync_now();

        // 1. Pre-Attn RMSNorm + QKV projection
        if (is_i8) {
            kernels::launch_vit3d_rmsnorm_convrot_quant_i8(
                x_seq, prev_res2_delta, prev_res2_scale, bind.norm1_w, norm_buf,
                act_q_i8_scratch, act_scale_scratch,
                M_total, D, cfg_.convrot_groupsize, cfg_.norm_eps, true, stream);
            r9700::kernels::launch_gemm_i8_bf16(
                act_q_i8_scratch, bind.qkv_i8, act_scale_scratch, qkv_buf, M_total, true, stream);
        } else {
            kernels::launch_rmsnorm_bf16(x_seq, bind.norm1_w, norm_buf, M_total, D, cfg_.norm_eps, stream);
            if (!blas_ctx || !blas_ctx->linear_bf16(norm_buf, bind.qkv_bf16_w, bind.qkv_bf16_b, qkv_buf, M_total, 3 * D, D, stream, err)) {
                return false;
            }
        }

        auto p1 = sync_now();
        // 2. Per-head unit-scale QK RMSNorm + 3D Split-Half RoPE
        kernels::launch_vit3d_qk_norm_rope_d64_fast_bf16(
            qkv_buf, rope_cos, rope_sin, batch_tiles, seq_len, H, Dh, cfg_.rope_rot_dim, cfg_.norm_eps, stream);
        auto p2 = sync_now();

        // 3. Attention: dispatch to shared launch_attn_dense_wmma when Dh == 128, or ViT3D Dh == 64 Batched Wave32 WMMA
        const float attn_scale = 1.0f / __builtin_sqrtf(static_cast<float>(Dh));
        const char* env_bf16 = std::getenv("R9700_VAE_ATTN_BF16");
        const bool use_bf16_override = (env_bf16 != nullptr && env_bf16[0] != '\0');
        if (Dh == 128 && attn_workspace != nullptr) {
            for (int32_t b = 0; b < batch_tiles; ++b) {
                const __hip_bfloat16* qb = qkv_buf + static_cast<int64_t>(b) * seq_len * 3 * H * Dh;
                __hip_bfloat16* ob = attn_out_buf + static_cast<int64_t>(b) * seq_len * H * Dh;
                r9700::kernels::AttnQKVDesc qkv_desc{
                    qb,
                    qb + static_cast<int64_t>(H) * Dh,
                    qb + static_cast<int64_t>(2 * H) * Dh,
                    static_cast<int64_t>(3 * H) * Dh
                };
                r9700::kernels::launch_attn_dense_wmma(
                    qkv_desc, ob, attn_workspace, seq_len, H, Dh, attn_scale, stream);
            }
        } else if (is_i8 && Dh == 64 && !use_bf16_override) {
            const size_t ff1_ws_bytes = (ff1_buf != nullptr)
                ? (static_cast<size_t>(M_total) * 2ULL * static_cast<size_t>(F) * sizeof(__hip_bfloat16))
                : 0ULL;
            kernels::launch_vit3d_flash_attn_d64_q8_fp8_batched(
                qkv_buf, attn_out_buf, ff1_buf, ff1_ws_bytes,
                batch_tiles, seq_len, H, attn_scale, stream);
        } else {
            kernels::launch_vit3d_flash_attn_d64_wmma_bf16_batched(
                qkv_buf, attn_out_buf, batch_tiles, seq_len, H, attn_scale, stream);
        }
        auto p3 = sync_now();

        // 4. Out projection + scale1 residual + 5. Pre-FFN RMSNorm + SwiGLU FFN + scale2 residual
        if (is_i8) {
            r9700::kernels::launch_convrot_quant_i8(
                attn_out_buf, act_q_i8_scratch, act_scale_scratch,
                M_total, D, cfg_.convrot_groupsize, false, true, stream);
            r9700::kernels::launch_gemm_i8_bf16(
                act_q_i8_scratch, bind.out_i8, act_scale_scratch, proj_out_buf, M_total, true, stream);
            auto p4 = sync_now();

            // Fused x_seq += proj_out * scale1 -> RMSNorm(norm2) -> ConvRotQuant(I8)
            kernels::launch_vit3d_rmsnorm_convrot_quant_i8(
                x_seq, proj_out_buf, bind.scale1_bf16, bind.norm2_w, norm_buf,
                act_q_i8_scratch, act_scale_scratch,
                M_total, D, cfg_.convrot_groupsize, cfg_.norm_eps, true, stream);

            auto p4_pre_ffn = sync_now();
            int32_t ffn_sub_m = M_total;
            if (const char* env_sub = std::getenv("R9700_VAE_FFN_SUBM")) {
                int v = std::atoi(env_sub);
                if (v <= 0) ffn_sub_m = M_total;
                else ffn_sub_m = ((v + 127) / 128) * 128;
            }
            if (ffn_sub_m >= M_total) {
                __hip_bfloat16* mid_dst = (ff_mid_buf != nullptr) ? ff_mid_buf : ff1_buf;
                kernels::launch_vit3d_ff1_swiglu_bf16(
                    act_q_i8_scratch, bind.ff_w1_i8, act_scale_scratch, mid_dst, M_total, true, stream);
                auto p5i = sync_now();
                r9700::kernels::launch_convrot_quant_i8(
                    mid_dst, act_q_i8_scratch, act_scale_scratch, M_total, F, cfg_.convrot_groupsize, false, true, stream);
                r9700::kernels::launch_gemm_i8_bf16(
                    act_q_i8_scratch, bind.ff_w2_i8, act_scale_scratch, proj_out_buf, M_total, true, stream);
                if (prof) s_t_ff1 += std::chrono::duration<double>(p5i - p4).count();
                auto p6i = sync_now();
                if (prof) s_t_ff2 += std::chrono::duration<double>(p6i - p5i).count();
            } else {
                int8_t* ffn_mid_q_i8 = reinterpret_cast<int8_t*>(ff_mid_buf);
                if (prof) s_t_ff1 += std::chrono::duration<double>(p4_pre_ffn - p4).count();
                auto p_sub = p4_pre_ffn;
                for (int32_t m0 = 0; m0 < M_total; m0 += ffn_sub_m) {
                    const int32_t cur_m = std::min(ffn_sub_m, M_total - m0);
                    const int8_t* sub_a_q = act_q_i8_scratch + static_cast<int64_t>(m0) * D;
                    const float* sub_a_sc = act_scale_scratch + m0;
                    __hip_bfloat16* sub_proj = proj_out_buf + static_cast<int64_t>(m0) * D;
                    kernels::launch_vit3d_ff1_swiglu_bf16(
                        sub_a_q, bind.ff_w1_i8, sub_a_sc, ff1_buf, cur_m, true, stream);
                    auto p5i = sync_now();
                    r9700::kernels::launch_convrot_quant_i8(
                        ff1_buf, ffn_mid_q_i8, act_scale_scratch + m0, cur_m, F, cfg_.convrot_groupsize, false, true, stream);
                    r9700::kernels::launch_gemm_i8_bf16(
                        ffn_mid_q_i8, bind.ff_w2_i8, act_scale_scratch + m0, sub_proj, cur_m, true, stream);
                    if (prof) s_t_ff1 += std::chrono::duration<double>(p5i - p_sub).count();
                    auto p6i = sync_now();
                    if (prof) s_t_ff2 += std::chrono::duration<double>(p6i - p5i).count();
                    p_sub = p6i;
                }
            }
            if (layer_idx == cfg_.decoder_layers - 1) {
                kernels::launch_scaled_residual_vec8_bf16(x_seq, proj_out_buf, bind.scale2_bf16, M_total, D, stream);
            }
            if (prof) {
                auto p7 = sync_now();
                (void)p7;
                s_t_qkv += std::chrono::duration<double>(p1 - p0).count();
                s_t_rope += std::chrono::duration<double>(p2 - p1).count();
                s_t_attn += std::chrono::duration<double>(p3 - p2).count();
                s_t_out += std::chrono::duration<double>(p4 - p3).count();
            }
        } else {
            if (!blas_ctx || !blas_ctx->linear_bf16(attn_out_buf, bind.out_bf16_w, bind.out_bf16_b, proj_out_buf, M_total, D, D, stream, err)) {
                return false;
            }
            kernels::launch_scaled_residual_vec8_bf16(x_seq, proj_out_buf, bind.scale1_bf16, M_total, D, stream);
            auto p4 = sync_now();
            kernels::launch_rmsnorm_bf16(x_seq, bind.norm2_w, norm_buf, M_total, D, cfg_.norm_eps, stream);
            if (!blas_ctx || !blas_ctx->linear_bf16(norm_buf, bind.ff_w1_bf16_w, bind.ff_w1_bf16_b, ff1_buf, M_total, 2 * F, D, stream, err)) {
                return false;
            }
            auto p5f = sync_now();
            kernels::launch_swiglu_bf16(ff1_buf, ff_mid_buf, M_total, F, stream);
            if (!blas_ctx || !blas_ctx->linear_bf16(ff_mid_buf, bind.ff_w2_bf16_w, bind.ff_w2_bf16_b, proj_out_buf, M_total, D, F, stream, err)) {
                return false;
            }
            if (prof) s_t_ff1 += std::chrono::duration<double>(p5f - p4).count();
            auto p6f = sync_now();
            if (prof) s_t_ff2 += std::chrono::duration<double>(p6f - p5f).count();
            kernels::launch_scaled_residual_vec8_bf16(x_seq, proj_out_buf, bind.scale2_bf16, M_total, D, stream);
            if (prof) {
                auto p7 = sync_now();
                (void)p7;
                s_t_qkv += std::chrono::duration<double>(p1 - p0).count();
                s_t_rope += std::chrono::duration<double>(p2 - p1).count();
                s_t_attn += std::chrono::duration<double>(p3 - p2).count();
                s_t_out += std::chrono::duration<double>(p4 - p3).count();
            }
        }
        if (prof) {
            ++s_calls;
            s_tile_layers += batch_tiles;
            if (s_tile_layers >= 36 * 15 * 7) {
                std::printf("      [BlockProf %lld calls / %lld tile-layers] norm1+qkv=%.3fs | qk_rope=%.3fs | attn=%.3fs | out+res1=%.3fs | norm2+ff1=%.3fs | swiglu+ff2=%.3fs\n",
                            static_cast<long long>(s_calls), static_cast<long long>(s_tile_layers),
                            s_t_qkv, s_t_rope, s_t_attn, s_t_out, s_t_ff1, s_t_ff2);
                s_t_qkv = s_t_rope = s_t_attn = s_t_out = s_t_ff1 = s_t_ff2 = 0;
                s_calls = 0;
                s_tile_layers = 0;
            }
        }
        return true;
    }

    const VideoVaeConfig& config() const { return cfg_; }
    const VaeConv3dHostDesc& post_quant_conv() const { return post_quant_conv_; }
    const VaeConv3dHostDesc& quant_conv() const { return quant_conv_; }
    const VaeLinearHostDesc& decoder_x_embedder() const { return dec_x_embedder_; }
    const VaeNormHostDesc& decoder_norm_out() const { return dec_norm_out_; }
    const VaeLinearHostDesc& decoder_proj_out() const { return dec_proj_out_; }
    const std::vector<Vit3dBlockDesc>& decoder_blocks() const { return dec_blocks_; }
    const std::vector<EncoderDownLevelDesc>& encoder_levels() const { return enc_levels_; }
    const std::vector<std::string>& unmapped_keys() const { return unmapped_keys_; }

    // Read converted F32 host vectors for CPU parity tests (handles F16 or F32 source tensors).
    std::vector<float> host_post_quant_weight_f32() const;
    std::vector<float> host_post_quant_bias_f32() const;
    std::vector<float> host_register_tokens_f32() const;

private:
    SafetensorsMmap mmap_;
    VideoVaeConfig cfg_{};

    // Top-level
    VaeConv3dHostDesc quant_conv_{};
    VaeConv3dHostDesc post_quant_conv_{};

    // ViT3D Decoder
    const void* dec_register_tokens_ = nullptr;
    DType dec_register_dtype_ = DType::F16;
    const void* dec_mask_token_ = nullptr;
    DType dec_mask_dtype_ = DType::F16;
    VaeLinearHostDesc dec_x_embedder_{};
    std::vector<Vit3dBlockDesc> dec_blocks_;
    VaeNormHostDesc dec_norm_out_{};
    VaeLinearHostDesc dec_proj_out_{};

    // 3D Causal CNN Encoder
    VaeConv3dHostDesc enc_conv_in_{};
    std::vector<EncoderDownLevelDesc> enc_levels_;
    VaeNormHostDesc enc_norm_out_{};
    VaeConv3dHostDesc enc_conv_out_{};

    std::vector<std::string> unmapped_keys_;
    void* staged_base_ = nullptr;
    size_t staged_bytes_ = 0;
};

} // namespace r9700::video_vae
