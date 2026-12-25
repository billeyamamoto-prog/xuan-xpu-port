// conditioning_kernels.hpp — xuan-XPU conditioning SYCL device kernels.
//
// Mirrors xuan src/models/h3/h3_modules.* (condition_proj / token_refiner /
// patch proj), h3_adaln_precompute.* (AdaLN), h3_block.cpp (qk-norm+rope), and
// src/codecs/qwen3vl/qwen3vl_cpu_ref.py (torch bf16 rounding semantics).
//
// Provides: TimeEmbedder, ConditionProj (bf16 GEMM + f32 fused bias + bf16 RNE),
// TokenRefiner (torch bf16), video/audio PatchEmbed, AdaLN pruned GEMV,
// RMSNorm+mod, QK RMSNorm+RoPE.
//
// All compute: FP32 accumulation, f32 fused bias, single bf16 RNE output cast
// (matches items 40/44 rounding strategy).
//
// Original code, Apache-2.0, derivative of xuan's conditioning design. Extends
// item 40 (xpu-conditioning host driver) with SYCL device kernels.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Device kernels
// written for icpx -fsycl on B70; host wrapper compiles standalone with C++20.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (fallback only).
#pragma once

#include "sycl_compat.hpp"
#include "bf16_rne.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_conditioning_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration (mirrors item 40 ConditioningConfig)
// ---------------------------------------------------------------------------

struct ConditioningConfig {
    int32_t hidden_size = 5376;
    int32_t text_dim = 5120;
    int32_t time_embed_dim = 2688;
    int32_t num_heads = 56;
    int32_t head_dim = 128;
    int32_t rot_dim = 96;
    int32_t ffn_size = 14336;
    int32_t refiner_layers = 2;
    int32_t patch_t = 1, patch_h = 2, patch_w = 2;
    int32_t video_channels = 24;
    int32_t video_patch_dim = 96;
    int32_t audio_channels = 2;
    int32_t audio_patch_dim = 32;
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    float final_norm_eps = 1e-5f;
    // phase 17: kernels read the cond_proj weight via cfg_.cond_proj_w; the
    // prototype's ConditioningConfig had no weight view (ConditioningWeights
    // carries it).  Add a plain pointer so the code compiles; staging fills it.
    const __hip_bfloat16* cond_proj_w = nullptr;  // [hidden_size, text_dim]
};

// ---------------------------------------------------------------------------
// Weight views (device pointers, filled at stage time)
// Mirrors item 40 ConditioningWeights
// ---------------------------------------------------------------------------

struct RefinerLayerWeights {
    const __hip_bfloat16* norm1_w = nullptr;
    const __hip_bfloat16* norm2_w = nullptr;
    const __hip_bfloat16* qkv_w = nullptr;
    const __hip_bfloat16* q_norm_w = nullptr;
    const __hip_bfloat16* k_norm_w = nullptr;
    const __hip_bfloat16* out_w = nullptr;
    const __hip_bfloat16* fc1_w = nullptr;
    const __hip_bfloat16* fc2_w = nullptr;
};

struct ConditioningWeights {
    const __hip_bfloat16* cond_proj_w = nullptr;   // [hidden, text_dim]
    const __hip_bfloat16* cond_proj_b = nullptr;   // [hidden]
    std::vector<RefinerLayerWeights> refiner_layers;
    const __hip_bfloat16* refiner_final_norm_w = nullptr;  // [hidden]
    const float* video_patch_w = nullptr;          // [hidden, video_patch_dim]
    const float* video_patch_b = nullptr;          // [hidden]
    const float* audio_patch_w = nullptr;          // [hidden, audio_patch_dim]
    const float* audio_patch_b = nullptr;          // [hidden]
    const float* rope_inv_freq = nullptr;          // [rope_inv_freq_len]
    const float* te_in_w = nullptr;                // [time_hidden_dim, time_freq_dim]
    const float* te_in_b = nullptr;                // [time_hidden_dim]
    const float* te_out_w = nullptr;               // [time_embed_dim, time_hidden_dim]
    const float* te_out_b = nullptr;               // [time_embed_dim]
    const void* adaln_w = nullptr;                 // [out, in]
    int8_t adaln_w_dt = 2;                         // BF16
    const void* adaln_b = nullptr;                 // [out] or nullptr
    int8_t adaln_b_dt = 2;                         // BF16
    const __hip_bfloat16* final_norm_w = nullptr;  // [hidden]
    const float* final_video_w = nullptr;          // [video_patch_dim, hidden]
    const float* final_video_b = nullptr;          // [video_patch_dim]
    const float* final_audio_w = nullptr;          // [audio_patch_dim, hidden]
    const float* final_audio_b = nullptr;          // [audio_patch_dim]
};

// ---------------------------------------------------------------------------
// Host wrapper — ConditioningKernels
//
// Delegates to SYCL device kernels on B70. On this host, the wrapper compiles
// standalone (device pointers treated as host-accessible for validation) but
// the device bodies are stubs returning "needs B70/SYCL".
// ---------------------------------------------------------------------------

class ConditioningKernels {
public:
    ConditioningKernels() = default;
    ~ConditioningKernels() = default;
    ConditioningKernels(const ConditioningKernels&) = delete;
    ConditioningKernels& operator=(const ConditioningKernels&) = delete;

    explicit ConditioningKernels(const ConditioningConfig& cfg) : cfg_(cfg) {}
    const ConditioningConfig& config() const noexcept { return cfg_; }

    // 1. TimeEmbedder: t_f32[M] -> t_emb_bf16[M, time_embed_dim]
    bool time_embedder(queue& q, const float* t_dev_f32, int32_t M,
                       __hip_bfloat16* out_t_emb_bf16,
                       std::string* err = nullptr);

    // 2. ConditionProj: text_in_bf16[L, text_dim] -> out_bf16[L, hidden]
    //    bf16 GEMM + f32 fused bias + bf16 RNE (gold conditioning detail)
    bool condition_proj(queue& q, const __hip_bfloat16* text_in_bf16, int32_t L,
                        __hip_bfloat16* out_bf16,
                        std::string* err = nullptr);

    // 3. TokenRefiner: text_bf16[L, hidden] -> out_bf16[L, hidden] (torch bf16)
    bool token_refiner(queue& q, const __hip_bfloat16* text_bf16, int32_t L,
                       __hip_bfloat16* out_bf16,
                       std::string* err = nullptr);

    // 4a. Video PatchEmbed: video_f32[1,24,T,H,W] -> tokens_bf16[n_tok, hidden]
    bool video_patch_embed(queue& q, const float* video_ncthw_f32,
                           int32_t T, int32_t H, int32_t W,
                           __hip_bfloat16* out_tokens_bf16,
                           std::string* err = nullptr);

    // 4b. Audio PatchEmbed: audio_f32[1,32,2,Ta] -> tokens_bf16[2*Ta, hidden]
    bool audio_patch_embed(queue& q, const float* audio_nc2ta_f32, int32_t Ta,
                           __hip_bfloat16* out_tokens_bf16,
                           std::string* err = nullptr);

    // 5. QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D])
    bool qk_rmsnorm_rope(queue& q, __hip_bfloat16* qkv_bf16,
                         int32_t S, int32_t H, int32_t D, int32_t rot_dim,
                         const float* cos_f32, const float* sin_f32, float eps,
                         std::string* err = nullptr);

    // 6. RMSNorm+mod (FinalLayer modulate): bf16 x + BF16 mod -> f32 out
    bool rmsnorm_mod(queue& q, const __hip_bfloat16* x_bf16,
                     const __hip_bfloat16* norm_w_bf16,
                     const __hip_bfloat16* adaln_bf16,  // [M*modalities, 2*hidden]
                     float* out_mod_f32,
                     int32_t seg_start, int32_t seg_len, int32_t mod_row,
                     int32_t hidden, float eps,
                     std::string* err = nullptr);

    // 7. AdaLN pruned GEMV: f32 t_emb x bf16-rounded f16 weights -> bf16 out
    bool adaln_pruned_gemv(queue& q, const float* t_emb_f32, int32_t M,
                           int32_t in_dim,
                           const void* weight_dev, int8_t weight_dtype,
                           const void* bias_dev, int8_t bias_dtype,
                           __hip_bfloat16* out_bf16, int32_t out_features,
                           std::string* err = nullptr);

private:
    ConditioningConfig cfg_;
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

}  // namespace xpu_conditioning_kernels
