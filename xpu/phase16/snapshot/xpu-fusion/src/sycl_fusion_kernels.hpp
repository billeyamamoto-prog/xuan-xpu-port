// sycl_fusion_kernels.hpp — fusion kernel declarations (Intel XPU SYCL prototype).
//
// Mirrors xuan src/kernels/ (Apache-2.0): fused gated residual, fused GEMM +
// residual, fused MLP SwiGLU (paired Gate+Up), fused prologue (RMSNorm +
// ConvRot + quant), pixel-shuffle/unpatchify.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. Scalar SYCL correctness-first; on B70 replace GEMM/MLP inner
// loops with ext::oneapi::experimental::matrix (joint_matrix, bf16 16x16x16 /
// 32x64x32) or oneDNN matmul, keeping the fusion structure.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by batching the 1-D index space).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace xpu_fusion {
namespace kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;
constexpr size_t kDefaultLocal = 256;

// Batch [0, total) into launches of <= kMaxWorkItemsPerLaunch work-items.
template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = kDefaultLocal);

// ===========================================================================
// 1. Fused gated residual: x[row] += delta[row] * gate[mod_row][row]
// ===========================================================================
void launch_fused_gated_residual_xpu(
    queue& q,
    __hip_bfloat16* x,               // [S, K] in-place
    const __hip_bfloat16* delta,     // [S, K]
    const __hip_bfloat16* gate_table,// [n_mod_rows, K]
    const int32_t* segments_dev,     // [n_segments] x {start, stop, mod_row}
    int32_t n_segments, int32_t S, int32_t K, int32_t row_offset);

// ===========================================================================
// 2. Fused GEMM + residual (int8 a x int8 w, f32 acc, per-row/col scales)
// ===========================================================================
void launch_fused_gemm_residual_xpu(
    queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    const __hip_bfloat16* x_residual,   // may be nullptr
    __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K, bool a_tiled);

// ===========================================================================
// 3. Fused MLP (paired SwiGLU): gate/up -> SwiGLU -> ConvRot + quant ->
//    down_proj -> residual, all in one kernel.
// ===========================================================================
struct MlpFusionConfig {
    int32_t hidden = 0;
    int32_t ffn = 0;
    int32_t convrot_group = 64;
    float rms_norm_eps = 1e-6f;
    bool tiled_a = false;
};

void launch_fused_mlp_swiglu_xpu(
    queue& q,
    const int8_t* act_q_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up,   const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, const MlpFusionConfig& cfg);

// ===========================================================================
// 4. Fused prologue: RMSNorm + AdaLN modulation + ConvRot + rowwise int8 quant
// ===========================================================================
void launch_fused_rmsnorm_convrot_quant_xpu(
    queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a);

// ===========================================================================
// 5. Pixel-shuffle / unpatchify + Imagenet finalize
// ===========================================================================
void launch_pixel_shuffle_unpatchify_xpu(
    queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w);

}  // namespace kernels
}  // namespace xpu_fusion
