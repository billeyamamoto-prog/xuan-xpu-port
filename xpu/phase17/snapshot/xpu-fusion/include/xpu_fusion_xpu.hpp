// xpu_fusion_xpu.hpp — xuan-XPU fusion kernels & performance optimization (SYCL + oneDNN).
//
// Fusion primitives mirroring xuan src/kernels/ (Apache-2.0):
//   fused gated residual (residual.hip),
//   fused GEMM + residual (gemm_i8_wmma.hip),
//   fused MLP SwiGLU: gate/up int8 GEMM -> SwiGLU -> ConvRot + quant -> down_proj + residual
//     (gemm_i8_paired_swiglu.hip),
//   fused prologue: RMSNorm + AdaLN modulation + ConvRot + rowwise int8 quant
//     (convrot_quant.hip),
//   pixel-shuffle / unpatchify + Imagenet finalize (VAE decoder).
//
// All kernels: bf16 storage, f32 accumulation; single launch <= 98,304 work-items;
// device pointers only inside kernels; weights staged once via pinned staging.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT
// compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_fusion {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct FusionConfig {
    int32_t D = 128;                 // head dim (attention) / hidden (MLP)
    int32_t block = 256;             // per-launch work unit (tokens / rows)
    bool use_esimd = false;          // try ESIMD/XMX joint_matrix fast path on B70
    bool use_xmx = false;            // XMX/oneDNN fast path (B70 only); delegates
                                     // GEMM/MLP/prologue to XmxKernels when set,
                                     // falls back to scalar SYCL otherwise
    float attn_scale = 0.0f;         // 0 -> 1/sqrt(D)
};

struct MlpFusionConfig {
    int32_t hidden = 0;              // input hidden size
    int32_t ffn = 0;                 // intermediate size
    int32_t convrot_group = 64;      // 64 or 256
    float rms_norm_eps = 1e-6f;
    bool tiled_a = false;            // tiled activation buffer layout (item 23/27)
    bool use_xmx = false;            // XMX joint_matrix fast path for gate/up and
                                     // down_proj GEMMs (B70 only); scalar SYCL
                                     // fallback when false or XMX fails
};

// ---------------------------------------------------------------------------
// 1. Fused gated residual: x[row] += delta[row] * gate[mod_row][row]
//    x, delta: [S, K] bf16 (x in-place). gate_table: [n_mod_rows, K] bf16.
//    segments_dev: [n_segments] x int32_t[3] = {start, stop, mod_row}.
//    row_offset: global row base for sub-block launches.
// Mirrors xuan residual.hip segmented_gated_residual_vec8_kernel.
// ---------------------------------------------------------------------------
sycl::event launch_fused_gated_residual_xpu(
    queue& q,
    __hip_bfloat16* x,               // [S, K] in-place
    const __hip_bfloat16* delta,     // [S, K]
    const __hip_bfloat16* gate_table,// [n_mod_rows, K]
    const int32_t* segments_dev,     // [n_segments] x {start, stop, mod_row}
    int32_t n_segments, int32_t S, int32_t K, int32_t row_offset = 0);

// ---------------------------------------------------------------------------
// 2. Fused GEMM + residual:
//    out[m,n] = bf16( f32( sum_k a_i8[m,k]*w_i8[n,k] ) * a_scale[m] * w_scale[n]
//                     + f32(x_residual[m,n]) )
//    a_i8: [M, K] int8 (tiled_a optional), a_scale: [M] f32 per row.
//    w_i8: [N, K] int8, w_scale: [N] f32 per col.
//    x_residual: [M, N] bf16 (may be nullptr -> no residual). out: [M, N] bf16.
// Mirrors xuan gemm_i8_wmma with GemmFusedGatedResidualDesc.
// ---------------------------------------------------------------------------
sycl::event launch_fused_gemm_residual_xpu(
    queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    const __hip_bfloat16* x_residual,   // may be nullptr
    __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K,
    bool a_tiled = false,
    bool use_xmx = false);               // XMX int8 act x int8 weight GEMM (B70 only)

// ---------------------------------------------------------------------------
// 3. Fused MLP (paired SwiGLU):
//    gate/up int8 GEMM (shared a) -> SwiGLU(f32) -> ConvRot + rowwise int8 quant
//    -> down_proj int8 GEMM -> + residual. All in one kernel.
// Mirrors xuan gemm_i8_paired_swiglu_* + fused_swiglu_convrot_quant_i8 +
// launch_gemm_i8_bf16(residual).
// ---------------------------------------------------------------------------
sycl::event launch_fused_mlp_swiglu_xpu(
    queue& q,
    const int8_t* act_q_i8, const float* act_scale,   // [M, hidden] int8 + [M] f32
    const int8_t* w_gate, const float* w_gate_scale,  // [ffn, hidden]
    const int8_t* w_up,   const float* w_up_scale,    // [ffn, hidden]
    const int8_t* w_down, const float* w_down_scale,  // [hidden, ffn]
    const __hip_bfloat16* x_residual,                 // [M, hidden] bf16
    __hip_bfloat16* out,                              // [M, hidden] bf16
    int32_t M, const MlpFusionConfig& cfg);

// ---- 3b. Fused down_proj: SwiGLU row [M, ffn] bf16 -> ConvRot + quant ->
//    down_proj int8 GEMM -> + residual (second stage of fused MLP)
// ---------------------------------------------------------------------------
sycl::event launch_fused_downproj_quant_xpu(
    queue& q,
    const __hip_bfloat16* swiglu_bf16,   // [M, ffn] bf16 (SwiGLU output)
    const int8_t* w_down, const float* w_down_scale,  // [hidden, ffn]
    const __hip_bfloat16* x_residual,    // [M, hidden] bf16
    __hip_bfloat16* out,                 // [M, hidden] bf16
    int32_t M, int32_t hidden, int32_t ffn,
    int32_t convrot_group, float rms_norm_eps,
    bool use_xmx = false);               // XMX down_proj GEMM (B70 only)

// ---------------------------------------------------------------------------
// 4. Fused prologue: RMSNorm + AdaLN modulation + ConvRot + rowwise int8 quant
//    Mirrors item 23 launch_rmsnorm_f32_convrot_quant_i8.
// ---------------------------------------------------------------------------
sycl::event launch_fused_rmsnorm_convrot_quant_xpu(
    queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a,
    bool use_xmx = false);               // XMX RMSNorm (B70 only)

// ---------------------------------------------------------------------------
// 5. Pixel-shuffle / unpatchify + Imagenet finalize (VAE decoder option)
//    attn_out [B, num_patches, dim] bf16 -> rgb [B, 3, T*pt, H*p, W*p] f32 [0,1].
// ---------------------------------------------------------------------------
sycl::event launch_pixel_shuffle_unpatchify_xpu(
    queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w);

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

// Batch a 1-D index space [0, total) into launches of <= 98,304 work-items
// (port cap). local_size default 256 (8 x SIMD32 on XPU).
template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = 256);

// Pinned staging wrapper (mirrors item 27 DoublePinnedStagingBuffer): one host
// buffer reachable by device; used for H2D weight staging and small constant
// uploads. Caller keeps the queue alive for the wrapper's lifetime.
class PinnedStaging {
public:
    PinnedStaging(queue& q, size_t bytes);
    ~PinnedStaging();
    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;

    void* ptr() const noexcept { return ptr_; }
    size_t bytes() const noexcept { return bytes_; }

    // Upload src (host) -> dst (device) asynchronously on q.
    sycl::event upload_to(queue& q, void* dst, const void* src, size_t nbytes);

private:
    queue* q_;
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// Worst-case device bytes for one fused-MLP layer (activations + scales).
size_t fused_mlp_workspace_bytes(int32_t M, int32_t hidden, int32_t ffn);

}  // namespace xpu_fusion
