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

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xpu_fusion {
namespace kernels {

using namespace sycl;

constexpr size_t kMaxWorkItemsPerLaunch = 98304;
constexpr size_t kDefaultLocal = 256;

// Batch [0, total) into launches of <= kMaxWorkItemsPerLaunch work-items.
// phase 17: the template is defined inline here so sycl_fusion_kernels.cpp can
// instantiate it (it previously only had the definition in xpu_fusion_xpu.cpp,
// so every use from the kernels .cpp failed to link / compile).
template <typename Fn>
inline void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = kDefaultLocal) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    int64_t base = 0;
    while (base < total) {
        int64_t count = std::min<int64_t>(cap, total - base);
        size_t global = static_cast<size_t>(((count + local_size - 1) / local_size) * local_size);
        q.submit([&](handler& cgh) {
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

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
    int32_t M, int32_t N, int32_t K, bool a_tiled, bool use_xmx = false);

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
    bool use_xmx = false;  // phase 17: the .cpp already reads cfg.use_xmx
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
// 3b. Fused down_proj: SwiGLU row [M, ffn] bf16 -> ConvRot + quant -> down_proj
//     int8 GEMM -> + residual (second stage of fused MLP) — declared here for
//     the driver in xpu_fusion_xpu.cpp (phase 17: was missing from the header).
// ===========================================================================
void launch_fused_downproj_quant_xpu(
    queue& q,
    const __hip_bfloat16* swiglu_bf16,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, int32_t hidden, int32_t ffn,
    int32_t convrot_group, float rms_norm_eps, bool use_xmx);

// ===========================================================================
// 4. Fused prologue: RMSNorm + AdaLN modulation + ConvRot + rowwise int8 quant
// ===========================================================================
void launch_fused_rmsnorm_convrot_quant_xpu(
    queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a, bool use_xmx = false);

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
