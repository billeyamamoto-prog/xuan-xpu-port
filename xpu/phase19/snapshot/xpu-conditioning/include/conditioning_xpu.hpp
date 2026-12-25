// conditioning_xpu.hpp — xuan-XPU exact-bf16 conditioning module (Intel XPU, SYCL).
//
// Mirrors xuan src/models/h3/h3_modules.* (condition_proj / token_refiner /
// patch proj), h3_adaln_precompute.* (AdaLN), h3_block.cpp (qk-norm+rope), and
// src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp (torch bf16 rounding semantics).
//
// Provides: text refiner / token refiner, condition_proj, patch embed/proj,
// AdaLN/mod, RMSNorm+mod, qk-norm+RoPE — all with exact-bf16 GEMM
// accumulation/rounding aligned to torch/ComfyUI bf16:
//   * FP32 accumulation (never bf16 accumulation)
//   * f32 fused bias added in FP32 before the output cast
//   * single bf16 round-to-nearest-even (RNE) cast at output
//
// Original code, Apache-2.0, derivative of xuan's conditioning design.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// reference implementations compile standalone for validation; SYCL device
// kernels are structured for fill-in on B70 with oneAPI DPC++ 2026.2
// (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// DiT / dense/p10 / TE fallback paths untouched (fallback only).
#pragma once

#include "bf16_compat.hpp"
#include "sycl_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_conditioning {

using namespace sycl;

// ===========================================================================
// BF16 round-to-nearest-even (RNE) — from bf16_compat.hpp, matches xuan
// bf16_round_f32 / rms_rope_split_half_: (u + 0x7FFF + ((u >> 16) & 1u))
// ===========================================================================

inline float bf16_rne(float v) noexcept {
    return bf16_to_f32_portable(f32_to_bf16_portable(v));
}

// ===========================================================================
// DType (mirrors r9700/types.hpp)
// ===========================================================================

enum class DType : int8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 4,
    U8 = 5,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::I8: return 1;
        case DType::U8: return 1;
        default: return 0;
    }
}

// ===========================================================================
// Configuration — dynamically probed from safetensors (like xuan H3Config)
// ===========================================================================

struct ConditioningConfig {
    int32_t hidden_size = 5376;        // DiT hidden
    int32_t text_dim = 5120;           // text refiner input dim
    int32_t time_embed_dim = 2688;     // TimeEmbedder output
    int32_t num_heads = 56;
    int32_t head_dim = 128;
    int32_t rot_dim = 96;              // RoPE rotary dim (<= head_dim, even)
    int32_t ffn_size = 14336;
    int32_t refiner_layers = 2;        // token refiner block count
    int32_t refiner_inner = 0;         // refiner attn inner = heads*head_dim
    int32_t refiner_ffn = 0;           // refiner MLP hidden
    int32_t patch_t = 1, patch_h = 2, patch_w = 2;
    int32_t video_channels = 24;
    int32_t video_patch_dim = 96;      // 24*1*2*2
    int32_t audio_channels = 2;
    int32_t audio_patch_dim = 32;      // audio patch in dim
    int32_t adaln_in_dim = 0;          // pruned AdaLN in dim (<=64 for pruned path)
    int32_t adaln_out_features = 0;    // = 6 * hidden * n_modalities
    int32_t final_modalities = 1;      // FinalLayer modalities (1=video only)
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    float final_norm_eps = 1e-5f;
    bool adaln_is_pruned = false;      // true -> small-dim AdaLN GEMV path
};

// ===========================================================================
// Weight views (device pointers, filled at stage time)
// ===========================================================================

struct RefinerLayerWeights {
    const __hip_bfloat16* norm1_w = nullptr;   // [hidden]
    const __hip_bfloat16* norm2_w = nullptr;   // [hidden]
    const __hip_bfloat16* qkv_w = nullptr;     // [3*inner, hidden]
    const __hip_bfloat16* q_norm_w = nullptr;  // [head_dim]
    const __hip_bfloat16* k_norm_w = nullptr;  // [head_dim]
    const __hip_bfloat16* out_w = nullptr;     // [hidden, inner]
    const __hip_bfloat16* fc1_w = nullptr;     // [2*ffn, hidden]
    const __hip_bfloat16* fc2_w = nullptr;     // [hidden, ffn]
};

struct ConditioningWeights {
    // ConditionProj (BF16): text [L, text_dim] -> [L, hidden], f32 fused bias -> bf16
    const __hip_bfloat16* cond_proj_w = nullptr;  // [hidden, text_dim]
    const __hip_bfloat16* cond_proj_b = nullptr;  // [hidden]

    // TokenRefiner layers (BF16)
    std::vector<RefinerLayerWeights> refiner_layers;
    const __hip_bfloat16* refiner_final_norm_w = nullptr;  // [hidden]

    // Patch projections (F32 weights/bias)
    const float* video_patch_w = nullptr;   // [hidden, video_patch_dim]
    const float* video_patch_b = nullptr;   // [hidden]
    const float* audio_patch_w = nullptr;   // [hidden, audio_patch_dim]
    const float* audio_patch_b = nullptr;   // [hidden]

    // RoPE inv_freq (F32) [rope_inv_freq_len]
    const float* rope_inv_freq = nullptr;

    // TimeEmbedder (F32)
    const float* te_in_w = nullptr;   // [time_hidden_dim, time_freq_dim]
    const float* te_in_b = nullptr;   // [time_hidden_dim]
    const float* te_out_w = nullptr;  // [time_embed_dim, time_hidden_dim]
    const float* te_out_b = nullptr;  // [time_embed_dim]

    // AdaLN (pruned path): f32 t_emb x bf16-rounded f16 weights
    const void* adaln_w = nullptr;    // [out, in]
    DType adaln_w_dt = DType::BF16;
    const void* adaln_b = nullptr;    // [out] or nullptr
    DType adaln_b_dt = DType::BF16;

    // FinalLayer (FP32 island)
    const __hip_bfloat16* final_norm_w = nullptr;   // [hidden]
    const float* final_video_w = nullptr;           // [video_patch_dim, hidden]
    const float* final_video_b = nullptr;           // [video_patch_dim]
    const float* final_audio_w = nullptr;           // [audio_patch_dim, hidden]
    const float* final_audio_b = nullptr;           // [audio_patch_dim]
};

// ===========================================================================
// Workspace (device pointers, caller-allocated)
// ===========================================================================

struct ConditioningWorkspace {
    // Scratch for GEMM outputs / intermediates (bf16 unless noted)
    __hip_bfloat16* scratch_bf16 = nullptr;   // caller-sized
    size_t scratch_bf16_elems = 0;
    float* scratch_f32 = nullptr;             // caller-sized
    size_t scratch_f32_elems = 0;
};

// ===========================================================================
// Public API — ConditioningModuleXpu
//
// All methods are host-callable. queue/stream parameters are accepted for SYCL
// device kernel launches; on this host the device bodies run a C++20 reference
// implementation (treating device pointers as host-accessible for validation).
// On B70, replace stubs with real SYCL kernels that read device pointers only.
// ===========================================================================

class ConditioningModuleXpu {
public:
    ConditioningModuleXpu() = default;
    ~ConditioningModuleXpu() = default;
    ConditioningModuleXpu(const ConditioningModuleXpu&) = delete;
    ConditioningModuleXpu& operator=(const ConditioningModuleXpu&) = delete;

    // Probe & load all conditioning weights from safetensors (single device copy,
    // pinned staging). Host-side, compiles standalone with any C++20 compiler.
    bool load_weights(const std::string& safetensors_path,
                      const ConditioningConfig& cfg,
                      void* /*weight_arena*/,
                      queue& /*q*/,
                      std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    const ConditioningConfig& config() const noexcept { return cfg_; }

    // ---- 1. TimeEmbedder: t_f32[M] -> t_emb_bf16[M, time_embed_dim] ----
    // F32 compute (sinusoid + 2 linear layers + silu), f32 fused bias,
    // bf16 RNE cast at output.
    bool forward_time_embedder(const float* t_dev_f32, int32_t M,
                               __hip_bfloat16* out_t_emb_bf16,
                               ConditioningWorkspace& ws,
                               queue& q,
                               std::string* err = nullptr);

    // ---- 2. ConditionProj: text_in_bf16[L, text_dim] -> out_bf16[L, hidden] ----
    // BF16 linear, f32 fused bias -> bf16 RNE cast (gold conditioning detail).
    bool forward_condition_proj(const __hip_bfloat16* text_in_bf16, int32_t L,
                                __hip_bfloat16* out_bf16,
                                queue& q,
                                std::string* err = nullptr);

    // ---- 3. TokenRefiner / text refiner: text_bf16[L, hidden] -> out_bf16[L, hidden] ----
    // torch bf16 refiner: N x (RMSNorm -> QKV -> QK RMSNorm(no RoPE) -> dense attn
    // -> outproj+res -> RMSNorm -> FC1->SwiGLU->FC2+res -> final RMSNorm).
    bool forward_token_refiner(const __hip_bfloat16* text_bf16, int32_t L,
                               __hip_bfloat16* out_bf16,
                               ConditioningWorkspace& ws,
                               queue& q,
                               std::string* err = nullptr);

    // ---- 4a. Video PatchEmbed: video_f32[1,24,T,H,W] -> tokens_bf16[n_tok, hidden] ----
    // Patchify (pt=1,ph=2,pw=2) -> linear_f32 -> bf16 RNE cast per row.
    bool forward_video_patch_embed(const float* video_ncthw_f32,
                                   int32_t T, int32_t H, int32_t W,
                                   __hip_bfloat16* out_tokens_bf16,
                                   queue& q,
                                   std::string* err = nullptr);

    // ---- 4b. Audio PatchEmbed: audio_f32[1,32,2,Ta] -> tokens_bf16[2*Ta, hidden] ----
    // Pack -> linear_f32 -> bf16 RNE cast per row.
    bool forward_audio_patch_embed(const float* audio_nc2ta_f32,
                                   int32_t Ta,
                                   __hip_bfloat16* out_tokens_bf16,
                                   queue& q,
                                   std::string* err = nullptr);

    // ---- 5. QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D]) ----
    // Matches comfy_kitchen rms_rope_split_half_ bf16 rounding: f32 RMSNorm,
    // f32 RoPE, single bf16 RNE cast at output. Non-RoPE variant for token refiner.
    bool forward_qk_rmsnorm_rope(__hip_bfloat16* qkv_bf16,
                                 int32_t S, int32_t H, int32_t D, int32_t rot_dim,
                                 const float* cos_f32, const float* sin_f32,
                                 float eps,
                                 queue& q,
                                 std::string* err = nullptr);

    bool forward_qk_rmsnorm_no_rope(__hip_bfloat16* qkv_bf16,
                                    int32_t S, int32_t H, int32_t D,
                                    const __hip_bfloat16* q_norm_w,
                                    const __hip_bfloat16* k_norm_w,
                                    float eps,
                                    queue& q,
                                    std::string* err = nullptr);

    // ---- 6. RMSNorm + mod (FinalLayer modulate): bf16 x + BF16 mod -> f32 out ----
    // h_f32[r,c] = float(bf16_rmsnorm(x[r]) * (1 + bf16_scale[mod_row]) +
    //                   bf16_shift[mod_row]); exact BF16 intermediate, then f32.
    bool forward_rmsnorm_mod(const __hip_bfloat16* x_bf16,
                             const __hip_bfloat16* norm_w_bf16,
                             const __hip_bfloat16* adaln_bf16,  // [M*modalities, 2*hidden] [shift|scale]
                             float* out_mod_f32,
                             int32_t seg_start, int32_t seg_len, int32_t mod_row,
                             int32_t hidden, float eps,
                             queue& q,
                             std::string* err = nullptr);

    // ---- 7. AdaLN pruned GEMV: f32 t_emb x bf16-rounded f16 weights -> bf16 out ----
    // out_bf16[M, out] = bf16_rne( t_emb_f32[M,in] @ W_bf16[out,in]^T + bias_f32[out] )
    bool forward_adaln_pruned_gemv(const float* t_emb_f32, int32_t M, int32_t in_dim,
                                   const void* weight_dev, DType weight_dtype,
                                   const void* bias_dev, DType bias_dtype,
                                   __hip_bfloat16* out_bf16, int32_t out_features,
                                   queue& q,
                                   std::string* err = nullptr);

    // ---- 8. AdaLN 6-way split (pure BF16 compute) ----
    // Splits adaln_raw_bf16[M, out] into 6 mod tables [shift|scale|gate] x 2 (MSA+MLP).
    bool forward_adaln_split(const __hip_bfloat16* adaln_raw_bf16,
                             __hip_bfloat16* shift_msa, __hip_bfloat16* scale_msa,
                             __hip_bfloat16* gate_msa,
                             __hip_bfloat16* shift_mlp, __hip_bfloat16* scale_mlp,
                             __hip_bfloat16* gate_mlp,
                             int32_t mod_rows, int32_t hidden,
                             queue& q,
                             std::string* err = nullptr);

    void release();

private:
    bool loaded_ = false;
    ConditioningConfig cfg_{};
    ConditioningWeights w_{};
};

// ===========================================================================
// Host reference primitives (implemented in src/conditioning_xpu.cpp).
// Declared here so unit tests / callers can use the exact-bf16 reference path.
// ===========================================================================
void gemm_f32_acc_f32_bias_bf16_out(const float* A, const float* W, const float* bias,
                                    __hip_bfloat16* C, int32_t M, int32_t N, int32_t K);
void gemm_bf16_acc_f32_bias_bf16_out(const __hip_bfloat16* A, const __hip_bfloat16* W,
                                     const __hip_bfloat16* bias,
                                     __hip_bfloat16* C, int32_t M, int32_t N, int32_t K);
void rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                  __hip_bfloat16* y, int32_t rows, int32_t cols, float eps);

// ===========================================================================
// Chunking helpers — keep every kernel launch <= 98,304 work-items
// ===========================================================================

// Maximum work-items per single kernel launch (safety rule).
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;

// Split [0, n) into chunks of at most max_chunk. Returns vector of (start, len).
inline std::vector<std::pair<int32_t, int32_t>> chunk_range(int32_t n, int32_t max_chunk) {
    std::vector<std::pair<int32_t, int32_t>> chunks;
    if (n <= 0 || max_chunk <= 0) return chunks;
    for (int32_t r0 = 0; r0 < n; r0 += max_chunk) {
        chunks.emplace_back(r0, std::min(max_chunk, n - r0));
    }
    return chunks;
}

// Work-items needed for a 2D grid M x N; returns chunk count along M to stay
// within kMaxWorkItemsPerLaunch when launching one work-item per output row.
inline int32_t rows_per_launch(int32_t M, int32_t N) {
    if (M <= 0 || N <= 0) return M;
    const int32_t max_rows = kMaxWorkItemsPerLaunch;
    return (M <= max_rows) ? M : max_rows;
}

}  // namespace xpu_conditioning
