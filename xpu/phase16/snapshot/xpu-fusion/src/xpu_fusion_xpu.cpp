// xpu_fusion_xpu.cpp — fusion kernel host driver (Intel XPU SYCL prototype).
//
// Orchestrates the fusion kernels in src/sycl_fusion_kernels.cpp:
//   fused gated residual, fused GEMM + residual, fused MLP (SwiGLU + down_proj
//   + residual), fused prologue (RMSNorm + ConvRot + quant), unpatchify.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. stage()/launch wrappers are compile-checked skeletons; fill in
// the sub-allocator + per-tensor q.memcpy on B70 with oneAPI DPC++ 2026.2
// (BUILD.md). Host-side scheduling logic is standard C++20 and compiles
// standalone.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging (PinnedStaging); single kernel <= 98,304 work-items (for_each_1d);
// no overcommit; existing dense/p10 paths untouched.
#include "xpu_fusion_xpu.hpp"
#include "sycl_fusion_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>

namespace xpu_fusion {
namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// PinnedStaging
// ===========================================================================
PinnedStaging::PinnedStaging(queue& q, size_t bytes)
    : q_(&q), ptr_(nullptr), bytes_(bytes) {
    if (bytes_ > 0) {
        ptr_ = malloc_device(bytes_, q);
        if (ptr_ == nullptr) {
            bytes_ = 0;
        }
    }
}
PinnedStaging::~PinnedStaging() {
    if (ptr_ != nullptr && q_ != nullptr) {
        free(ptr_, *q_);
    }
}
sycl::event PinnedStaging::upload_to(queue& q, void* dst, const void* src,
                                     size_t nbytes) {
    if (nbytes == 0) return {};
    return q.memcpy(dst, src, nbytes);
}

// ===========================================================================
// for_each_1d (also defined in sycl_fusion_kernels.cpp; keep single definition)
// ===========================================================================
template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size) {
    if (total <= 0) return;
    const int64_t cap = static_cast<int64_t>(98304ULL);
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

// Explicit instantiation so the header-declared template has a definition.
// (The kernel-side batching used by the fusion kernels lives in
// sycl_fusion_kernels.cpp under xpu_fusion::kernels.)

size_t fused_mlp_workspace_bytes(int32_t M, int32_t hidden, int32_t ffn) {
    if (M <= 0 || hidden <= 0 || ffn <= 0) return 0;
    size_t bytes = 0;
    // act_q_i8 [M, hidden] + act_scale [M] + swiglu temp [M, ffn] bf16
    bytes += static_cast<size_t>(M) * hidden * sizeof(int8_t);
    bytes += static_cast<size_t>(M) * sizeof(float);
    bytes += static_cast<size_t>(M) * ffn * sizeof(__hip_bfloat16);
    bytes += 32ull * 1024 * 1024;  // slack
    return (bytes + 255) & ~255;
}

// ===========================================================================
// Launch wrappers (thin; real device binding filled on B70)
// ===========================================================================
sycl::event launch_fused_gated_residual_xpu(
    queue& q,
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table,
    const int32_t* segments_dev,
    int32_t n_segments, int32_t S, int32_t K, int32_t row_offset) {
    if (S <= 0 || K <= 0 || n_segments <= 0) return {};
    return kernels::launch_fused_gated_residual_xpu(
        q, x, delta, gate_table, segments_dev, n_segments, S, K, row_offset);
}

sycl::event launch_fused_gemm_residual_xpu(
    queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K, bool a_tiled, bool use_xmx = false) {
    if (M <= 0 || N <= 0 || K <= 0) return {};
    return kernels::launch_fused_gemm_residual_xpu(
        q, a_i8, a_scale, w_i8, w_scale, x_residual, out, M, N, K, a_tiled, use_xmx);
}

sycl::event launch_fused_mlp_swiglu_xpu(
    queue& q,
    const int8_t* act_q_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up, const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, const MlpFusionConfig& cfg) {
    if (M <= 0 || cfg.hidden <= 0 || cfg.ffn <= 0) return {};
    // Stage 1: gate/up -> SwiGLU bf16 [M, ffn] into a temp buffer.
    // Caller must provide a temp buffer of M*ffn bf16; here we require out to
    // double as temp when x_residual == out (in-place), otherwise caller must
    // alias. For simplicity the prototype writes SwiGLU into `out` and then
    // launch_fused_downproj_quant_xpu reads it and writes final — caller must
    // ensure out != x_residual or pass a distinct temp.
    return kernels::launch_fused_mlp_swiglu_xpu(
        q, act_q_i8, act_scale, w_gate, w_gate_scale, w_up, w_up_scale,
        w_down, w_down_scale, x_residual, out, M, cfg);
}

sycl::event launch_fused_downproj_quant_xpu(
    queue& q,
    const __hip_bfloat16* swiglu_bf16,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, int32_t hidden, int32_t ffn,
    int32_t convrot_group, float rms_norm_eps,
    bool use_xmx = false) {
    if (M <= 0 || hidden <= 0 || ffn <= 0) return {};
    return kernels::launch_fused_downproj_quant_xpu(
        q, swiglu_bf16, w_down, w_down_scale, x_residual, out,
        M, hidden, ffn, convrot_group, rms_norm_eps, use_xmx);
}

sycl::event launch_fused_rmsnorm_convrot_quant_xpu(
    queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool tiled_a,
    bool use_xmx = false) {
    if (S <= 0 || K <= 0 || group_size <= 0) return {};
    return kernels::launch_fused_rmsnorm_convrot_quant_xpu(
        q, x_f32, norm_w, out_q_i8, out_scale_f32, S, K, group_size, eps,
        tiled_a, use_xmx);
}

sycl::event launch_pixel_shuffle_unpatchify_xpu(
    queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w) {
    if (B <= 0 || num_patches <= 0 || dim <= 0) return {};
    return kernels::launch_pixel_shuffle_unpatchify_xpu(
        q, attn_out, w, b, rgb_out, B, num_patches, dim, out_channels,
        patch_size_t, patch_size, latent_t, latent_h, latent_w);
}

}  // namespace xpu_fusion
