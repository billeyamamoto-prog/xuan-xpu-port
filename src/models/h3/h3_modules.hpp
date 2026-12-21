#pragma once

#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

// Dynamically probed dimensions for all 35 non-block tensors in MiniMax-H3.
struct H3NonBlockDims {
    int32_t hidden_size = 0;         // e.g. 5376
    int32_t num_heads = 0;           // e.g. 56
    int32_t head_dim = 0;            // e.g. 128
    int32_t ffn_size = 0;            // e.g. 14336
    int32_t text_dim = 0;            // e.g. 5120
    int32_t time_freq_dim = 0;       // e.g. 256
    int32_t time_hidden_dim = 0;     // e.g. 5376
    int32_t time_embed_dim = 0;      // e.g. 2688
    int32_t video_patch_dim = 0;     // e.g. 96 (C=24 * 1 * 2 * 2)
    int32_t video_channels = 0;      // e.g. 24
    int32_t patch_t = 1;
    int32_t patch_h = 2;
    int32_t patch_w = 2;
    int32_t audio_patch_dim = 0;     // e.g. 32
    int32_t audio_channels = 2;
    int32_t rope_inv_freq_len = 0;   // e.g. 16 -> half_rot = 48, rot_dim = 96
    int32_t refiner_layers = 0;      // e.g. 2
    int32_t final_modalities = 1;    // e.g. 1 (FinalLayer AdalnProj expand=2, modalities=1 -> 10752)
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    float final_norm_eps = 1e-5f;
};

struct H3RefinerLayerWeights {
    const __hip_bfloat16* norm1_w = nullptr;    // [hidden]
    const __hip_bfloat16* norm2_w = nullptr;    // [hidden]
    const __hip_bfloat16* qkv_w = nullptr;      // [3 * inner, hidden]
    const __hip_bfloat16* q_norm_w = nullptr;   // [head_dim]
    const __hip_bfloat16* k_norm_w = nullptr;   // [head_dim]
    const __hip_bfloat16* out_w = nullptr;      // [hidden, inner]
    const __hip_bfloat16* fc1_w = nullptr;      // [2 * ffn, hidden]
    const __hip_bfloat16* fc2_w = nullptr;      // [hidden, ffn]
};

struct H3ModulesWorkspace {
    int32_t max_m = 0;
    int32_t max_l_txt = 0;
    int32_t max_video_tokens = 0;
    int32_t max_audio_tokens = 0;

    // TimeEmbedder scratch
    float* te_sinusoid_f32 = nullptr;   // [max_m, time_freq_dim]
    float* te_hidden_f32 = nullptr;     // [max_m, time_hidden_dim]
    float* te_out_f32 = nullptr;        // [max_m, time_embed_dim]

    // TokenRefiner scratch
    __hip_bfloat16* ref_norm_bf16 = nullptr;   // [max_l_txt, hidden]
    __hip_bfloat16* ref_qkv_bf16 = nullptr;    // [max_l_txt, 3 * inner]
    __hip_bfloat16* ref_attn_bf16 = nullptr;   // [max_l_txt, inner]
    __hip_bfloat16* ref_fc1_bf16 = nullptr;    // [max_l_txt, 2 * ffn]
    __hip_bfloat16* ref_mlp_in_bf16 = nullptr; // [max_l_txt, ffn]
    __hip_bfloat16* ref_proj_bf16 = nullptr;   // [max_l_txt, hidden]

    // PatchEmbed / FinalLayer scratch
    int32_t max_proj_chunk = 0;
    float* patch_buf_f32 = nullptr;            // [max(max_video_tokens*96, max_audio_tokens*32)]
    float* proj_f32 = nullptr;                 // [min(max(max_video_tokens, max_audio_tokens), kMaxProjChunkTokens), hidden]
    __hip_bfloat16* final_tsilu_bf16 = nullptr;// [max_m, time_embed_dim]
    __hip_bfloat16* final_adaln_bf16 = nullptr;// [max_m * final_modalities, 2 * hidden]
};

// Device kernel launchers implemented in h3_modules.hip (all 0-spill, 0-scratch, 0-ds_bpermute)
void launch_time_sinusoid_f32(
    const float* t_f32,
    float* out_emb_f32,
    int32_t M,
    int32_t freq_dim,
    hipStream_t stream);

void launch_silu_inplace_f32(
    float* x,
    int64_t n,
    hipStream_t stream);

void launch_silu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int64_t n,
    hipStream_t stream);

void launch_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t n,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int32_t rows,
    int32_t cols,
    float eps,
    hipStream_t stream);

// Per-head QK RMSNorm in-place on packed qkv [S, 3 * H * D] (no RoPE, used by TokenRefiner)
void launch_qk_rmsnorm_no_rope_inplace_bf16(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps,
    hipStream_t stream);

// Exact FP32-accumulated Dense Attention for short text sequences (L_txt <= ~1024)
// Reads Q, K, V directly from packed qkv [L, 3 * H * D], writes contiguous [L, H * D] BF16.
void launch_refiner_dense_attn_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale,
    hipStream_t stream);

// SwiGLU on [rows, 2 * ffn] ([gate | up] split-half): out[r, c] = silu(fc1[r, c]) * fc1[r, c + ffn]
void launch_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    __hip_bfloat16* out_bf16,
    int32_t rows,
    int32_t ffn,
    hipStream_t stream);

void launch_add_inplace_bf16(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    int64_t n,
    hipStream_t stream);

// Video patchify (pad H/W to multiple of patch_h/patch_w with replicate/edge or zero? See ComfyUI pad_to_patch_size)
// ComfyUI pad_to_patch_size uses circular/reflect/constant=0? Checked in model.py -> pad_to_patch_size!
void launch_patchify_video_f32(
    const float* video_ncthw, // [1, C, T, H, W]
    float* out_patches_f32,   // [T * (H_pad/ph) * (W_pad/pw), C * pt * ph * pw]
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    hipStream_t stream);

void launch_unpatchify_video_f32(
    const float* rows_f32,    // [t_tok * h_tok * w_tok, C * pt * ph * pw]
    float* out_video_ncthw,   // [1, C, T_orig, H_orig, W_orig]
    int32_t C,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output,
    hipStream_t stream);

void launch_pack_audio_f32(
    const float* audio_f32,   // [1, C=32, ch=2, Ta]
    float* out_rows_f32,      // [ch * Ta, C]
    int32_t C,
    int32_t ch,
    int32_t Ta,
    hipStream_t stream);

void launch_unpack_audio_f32(
    const float* rows_f32,    // [ch * Ta, C]
    float* out_audio_f32,     // [1, C, ch, Ta]
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream);

// 3-axis RoPE cos/sin generator from position_ids [S, 3] (F64 or F32) x inv_freq [16] -> cos_f32, sin_f32 [S, 48]
void launch_rope_3axis_cos_sin_from_f64(
    const double* pos_f64,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream);

void launch_rope_3axis_cos_sin_from_f32(
    const float* pos_f32,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream);

// FinalLayer modulation: h_f32[r, c] = float(bf16_rmsnorm(x[start + r]) * (1 + scale[mod_row]) + shift[mod_row])
// Matches model.py FinalLayer._modulate exact BF16 intermediate rounding then .to(torch.float32)!
void launch_final_modulate_to_f32(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16, // [M * final_modalities, 2 * hidden] ([shift | scale])
    float* out_mod_f32,               // [seg_len, hidden]
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps,
    hipStream_t stream);

class H3NonBlockModules {
public:
    // Chunk size for F32 patch projection / FinalLayer modulation to bound proj_f32 VRAM (~336 MiB max)
    static constexpr int32_t kMaxProjChunkTokens = 16384;

    H3NonBlockModules() = default;

    // Dynamically probe all 35 non-block weights from safetensors and copy into weight_arena.
    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        StaticArena& weight_arena,
        hipStream_t stream,
        std::string* err = nullptr,
        PinnedStagingBuffer* h2d_stage = nullptr);

    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_m,
        int32_t max_l_txt,
        int32_t max_video_tokens,
        int32_t max_audio_tokens,
        H3ModulesWorkspace& out_ws,
        std::string* err = nullptr) const;

    const H3NonBlockDims& dims() const { return dims_; }
    int32_t loaded_tensor_count() const { return loaded_tensors_; }
    const std::vector<H3RefinerLayerWeights>& refiner_layers() const { return refiner_layers_; }

    // 1. TimeEmbedder: t_f32 [M] -> out_t_emb_bf16 [M, 2688] (and optional out_t_emb_f32 [M, 2688])
    bool forward_time_embedder(
        const kernels::BlasLtContext& blas,
        const float* t_dev_f32,
        int32_t M,
        __hip_bfloat16* out_t_emb_bf16,
        float* out_t_emb_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 2. TokenRefiner: text_in_bf16 [L_txt, 5120] -> out_text_bf16 [L_txt, 5376]
    bool forward_token_refiner(
        const kernels::BlasLtContext& blas,
        const __hip_bfloat16* text_in_bf16,
        int32_t L_txt,
        __hip_bfloat16* out_text_bf16,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 3a. Video PatchEmbed: video_ncthw_f32 [1, 24, T, H, W] -> out_tokens_bf16 [T*(H_pad/2)*(W_pad/2), 5376]
    bool forward_video_patch_embed(
        const kernels::BlasLtContext& blas,
        const float* video_ncthw_f32,
        int32_t T,
        int32_t H,
        int32_t W,
        __hip_bfloat16* out_tokens_bf16,
        float* out_patches_f32_opt,
        float* out_proj_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 3b. Audio PatchEmbed: audio_f32 [1, 32, 2, Ta] -> out_tokens_bf16 [2*Ta, 5376]
    bool forward_audio_patch_embed(
        const kernels::BlasLtContext& blas,
        const float* audio_f32,
        int32_t Ta,
        __hip_bfloat16* out_tokens_bf16,
        float* out_packed_f32_opt,
        float* out_proj_f32_opt,
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // 4. 3-axis RoPE cos/sin [S, 48] directly matching launch_qk_rmsnorm_rope_split_half_inplace
    bool forward_rope_from_f64(
        const double* pos_f64_dev,
        int32_t S,
        float* out_cos_f32,
        float* out_sin_f32,
        hipStream_t stream) const;

    bool forward_rope_from_f32(
        const float* pos_f32_dev,
        int32_t S,
        float* out_cos_f32,
        float* out_sin_f32,
        hipStream_t stream) const;

    // 5. FinalLayer (FP32 island): modulates video_seg and optional audio_seg, projects to FP32 patch rows
    bool forward_final_layer(
        const kernels::BlasLtContext& blas,
        const __hip_bfloat16* x_bf16,
        const __hip_bfloat16* t_emb_bf16,
        int32_t M,
        ModSegment video_seg,
        float* out_video_rows_f32, // [video_seg.stop - video_seg.start, 96]
        const ModSegment* audio_seg_opt,
        float* out_audio_rows_f32_opt, // [audio_seg.stop - audio_seg.start, 32]
        const H3ModulesWorkspace& ws,
        hipStream_t stream,
        std::string* err = nullptr) const;

private:
    H3NonBlockDims dims_{};
    int32_t loaded_tensors_ = 0;

    // TimeEmbedder (F32)
    const float* te_in_w_ = nullptr;
    const float* te_in_b_ = nullptr;
    const float* te_out_w_ = nullptr;
    const float* te_out_b_ = nullptr;

    // ConditionProj & TokenRefiner (BF16)
    const __hip_bfloat16* cond_proj_w_ = nullptr;
    const __hip_bfloat16* cond_proj_b_ = nullptr;
    std::vector<H3RefinerLayerWeights> refiner_layers_;
    const __hip_bfloat16* refiner_final_norm_w_ = nullptr;

    // Patch projections (F32)
    const float* video_patch_w_ = nullptr;
    const float* video_patch_b_ = nullptr;
    const float* audio_patch_w_ = nullptr;
    const float* audio_patch_b_ = nullptr;

    // RoPE (F32)
    const float* rope_inv_freq_ = nullptr;

    // FinalLayer (BF16 norm/adaln + F32 heads)
    const __hip_bfloat16* final_norm_w_ = nullptr;
    const __hip_bfloat16* final_adaln_w_ = nullptr;
    const __hip_bfloat16* final_adaln_b_ = nullptr;
    const float* final_video_w_ = nullptr;
    const float* final_video_b_ = nullptr;
    const float* final_audio_w_ = nullptr;
    const float* final_audio_b_ = nullptr;
};

} // namespace r9700::models::h3
