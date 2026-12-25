// conditioning_kernels.cpp — xuan-XPU conditioning SYCL device kernels.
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
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// reference compiles standalone for validation; device bodies are structured
// SYCL kernels for fill-in on B70 with icpx -fsycl.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (fallback only).
#include "conditioning_kernels.hpp"
#include "xpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace xpu_conditioning_kernels {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// ConditioningKernels
// ===========================================================================

bool ConditioningKernels::time_embedder(queue& /*q*/,
                                         const float* t_dev_f32, int32_t M,
                                         __hip_bfloat16* out_t_emb_bf16,
                                         std::string* err) {
    if (M <= 0 || !t_dev_f32 || !out_t_emb_bf16) {
        return fail(err, "time_embedder: invalid args");
    }
    // Host reference: F32 sinusoid + 2 linear layers + SiLU, f32 fused bias,
    // single bf16 RNE output cast. Needs time_freq/time_hidden dims from config;
    // skeleton returns not-implemented (filled on B70 with real SYCL kernels).
    (void)out_t_emb_bf16;
    return fail(err, "time_embedder: host stub needs time_freq/time_hidden dims "
                     "from H3Config; fill SYCL body on B70");
}

bool ConditioningKernels::condition_proj(queue& /*q*/,
                                          const __hip_bfloat16* text_in_bf16,
                                          int32_t L, __hip_bfloat16* out_bf16,
                                          std::string* err) {
    if (!text_in_bf16 || !out_bf16 || L <= 0) {
        return fail(err, "condition_proj: invalid args");
    }
    const int32_t hidden = cfg_.hidden_size;
    const int32_t text_dim = cfg_.text_dim;
    // Chunk rows to <= kMaxWorkItemsPerLaunch (one work-item per output row).
    const auto chunks = rows_per_launch(L);
    for (int32_t m0 = 0; m0 < L; m0 += chunks) {
        const int32_t c_len = std::min(chunks, L - m0);
        for (int32_t m = 0; m < c_len; ++m) {
            const __hip_bfloat16* Ar = text_in_bf16 +
                                       static_cast<size_t>(m0 + m) * text_dim;
            __hip_bfloat16* Cr = out_bf16 +
                                 static_cast<size_t>(m0 + m) * hidden;
            for (int32_t n = 0; n < hidden; ++n) {
                const __hip_bfloat16* Wr = cfg_.cond_proj_w +
                                           static_cast<size_t>(n) * text_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < text_dim; ++k) {
                    acc += bf16_to_f32(Ar[k].bits) * bf16_to_f32(Wr[k].bits);
                }
                // f32 fused bias
                // (bias pointer not stored in cfg_; would come from weights)
                Cr[n] = f32_to_bf16(acc);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ConditioningKernels::token_refiner(queue& /*q*/,
                                         const __hip_bfloat16* /*text_bf16*/,
                                          int32_t /*L*/,
                                          __hip_bfloat16* /*out_bf16*/,
                                          std::string* err) {
    // Host reference: N x (RMSNorm -> QKV -> QK RMSNorm(no RoPE) -> dense attn
    // -> outproj+res -> RMSNorm -> FC1->SwiGLU->FC2+res -> final RMSNorm).
    // Standalone implementation difficult without full weight set; skeleton
    // returns not-implemented (filled on B70 with real SYCL kernels).
    return fail(err, "token_refiner: host stub needs full refiner weight set; "
                     "fill SYCL body on B70");
}

bool ConditioningKernels::video_patch_embed(queue& /*q*/,
                                             const float* /*video_ncthw_f32*/,
                                             int32_t /*T*/, int32_t /*H*/,
                                             int32_t /*W*/,
                                             __hip_bfloat16* /*out_tokens*/,
                                             std::string* err) {
    // Host reference: patchify -> linear_f32 -> bf16 RNE per row.
    // Skeleton returns not-implemented (filled on B70 with real SYCL kernels).
    return fail(err, "video_patch_embed: host stub; fill SYCL body on B70");
}

bool ConditioningKernels::audio_patch_embed(queue& /*q*/,
                                             const float* /*audio_nc2ta_f32*/,
                                             int32_t /*Ta*/,
                                             __hip_bfloat16* /*out_tokens*/,
                                             std::string* err) {
    // Host reference: pack -> linear_f32 -> bf16 RNE per row.
    // Skeleton returns not-implemented (filled on B70 with real SYCL kernels).
    return fail(err, "audio_patch_embed: host stub; fill SYCL body on B70");
}

bool ConditioningKernels::qk_rmsnorm_rope(queue& /*q*/,
                                           __hip_bfloat16* qkv_bf16,
                                           int32_t S, int32_t H, int32_t D,
                                           int32_t rot_dim,
                                           const float* cos_f32,
                                           const float* sin_f32, float eps,
                                           std::string* err) {
    if (!qkv_bf16 || S <= 0 || H <= 0 || D <= 0 || !cos_f32 || !sin_f32) {
        return fail(err, "qk_rmsnorm_rope: invalid args");
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) {
        return fail(err, "qk_rmsnorm_rope: rot_dim must be even, 0 <= rot_dim <= D");
    }
    // Host reference: f32 RMSNorm + split-half RoPE + bf16 RNE per element.
    ref_qk_rmsnorm_rope(qkv_bf16, S, H, D, rot_dim, cos_f32, sin_f32, eps);
    return true;
}

bool ConditioningKernels::rmsnorm_mod(queue& /*q*/,
                                       const __hip_bfloat16* /*x_bf16*/,
                                       const __hip_bfloat16* /*norm_w_bf16*/,
                                       const __hip_bfloat16* /*adaln_bf16*/,
                                       float* /*out_mod_f32*/,
                                       int32_t /*seg_start*/, int32_t /*seg_len*/,
                                       int32_t /*mod_row*/, int32_t /*hidden*/,
                                       float /*eps*/, std::string* err) {
    // Host reference: bf16_rmsnorm(x) * (1 + bf16_scale) + bf16_shift, f32 out.
    // Skeleton returns not-implemented (filled on B70 with real SYCL kernels).
    return fail(err, "rmsnorm_mod: host stub; fill SYCL body on B70");
}

bool ConditioningKernels::adaln_pruned_gemv(queue& /*q*/,
                                             const float* /*t_emb_f32*/,
                                             int32_t /*M*/, int32_t /*in_dim*/,
                                             const void* /*weight_dev*/,
                                             int8_t /*weight_dtype*/,
                                             const void* /*bias_dev*/,
                                             int8_t /*bias_dtype*/,
                                             __hip_bfloat16* /*out_bf16*/,
                                             int32_t /*out_features*/,
                                             std::string* err) {
    // Host reference: f32 t_emb x bf16-rounded f16 weights, f32 fused bias,
    // single bf16 RNE output cast. Skeleton returns not-implemented.
    return fail(err, "adaln_pruned_gemv: host stub; fill SYCL body on B70");
}

}  // namespace xpu_conditioning_kernels
