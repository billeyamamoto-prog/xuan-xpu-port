// xmx_kernels.hpp — xuan-XPU XMX/oneDNN fast kernels for TE / VAE / attention
// performance (Intel Arc Pro B70, oneAPI 2026.2 / oneDNN 2026.1 / SYCL).
//
// Provides:
//   * TE INT8 ConvRot GEMM (QKV, gate/up, down, o_proj) with XMX joint_matrix
//     blocking/tiling/SLM/double-buffering
//   * fused RMSNorm + split-half RoPE
//   * SwiGLU + gated residual epilogue
//   * oneDNN-backed conv3d / conv1d / conv_transpose1d (video/audio VAE)
//   * snake activation (audio VAE)
//   * XMX attention (SLM-staged K/V)
//
// All compute in BF16 dot + FP32 accumulation, single BF16 RNE output cast
// (matches item 40/44 rounding strategy).
//
// Original code, Apache-2.0, derivative of xuan TE/VAE/attention designs and
// public Intel oneAPI/oneDNN/SYCL programming guidance.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 /
// SYCL headers structured for fill-in on B70 (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel launch <= 98,304 work-items; no weight overcommit;
// existing xpu/ paths untouched (fallback only).
#pragma once

#include "xmx_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_xmx {

using namespace sycl;

// ===========================================================================
// Configuration
// ===========================================================================

struct XmxConfig {
    // XMX tile selection (B70 Xe-LP+: 32x64x32 bf16/int8 dot, 16x16x16 alt)
    int32_t gemm_m = 32;
    int32_t gemm_n = 64;
    int32_t gemm_k = 32;
    int32_t slm_kb = 64;             // SLM bank size KiB
    bool double_buffer = true;
    int32_t convrot_group = 64;      // 64 or 256 (Hadamard ConvRot group)
    float rms_norm_eps = 1e-5f;
    int32_t head_dim = 128;
    int32_t rot_dim = 96;            // <= head_dim, even
};

// ===========================================================================
// Weight views (device pointers, filled at stage time)
// ===========================================================================

struct XmxWeights {
    // INT8 ConvRot weights (per-row scale, already Hadamard-rotated, tiled)
    const int8_t* qkv_w = nullptr;     // [3*inner, K] tiled INT8
    const float* qkv_scale = nullptr;  // [3*inner] f32 per-row scale
    const int8_t* gate_w = nullptr;    // [2*ffn, hidden] tiled INT8
    const float* gate_scale = nullptr; // [2*ffn]
    const int8_t* up_w = nullptr;      // [2*ffn, hidden] tiled INT8
    const float* up_scale = nullptr;   // [2*ffn]
    const int8_t* down_w = nullptr;    // [hidden, ffn] tiled INT8
    const float* down_scale = nullptr; // [hidden]
    const int8_t* o_w = nullptr;       // [hidden, inner] tiled INT8
    const float* o_scale = nullptr;    // [hidden]

    // BF16 biases (optional, upcast to f32, fused bias before output cast)
    const __hip_bfloat16* qkv_b = nullptr;
    const __hip_bfloat16* gate_b = nullptr;
    const __hip_bfloat16* up_b = nullptr;
    const __hip_bfloat16* down_b = nullptr;
    const __hip_bfloat16* o_b = nullptr;

    // RMSNorm weight [hidden]
    const __hip_bfloat16* rms_w = nullptr;
};

// ===========================================================================
// Public API — XmxKernels
//
// Host-callable. queue params accepted for SYCL device kernel launches; on this
// host the bodies are stubs that compile standalone (treating device pointers
// as host-accessible for validation). On B70, replace with real SYCL
// joint_matrix / oneDNN device kernels that read device pointers only.
// ===========================================================================

class XmxKernels {
public:
    explicit XmxKernels(const XmxConfig& cfg) : cfg_(cfg) {}
    ~XmxKernels() = default;
    XmxKernels(const XmxKernels&) = delete;
    XmxKernels& operator=(const XmxKernels&) = delete;

    const XmxConfig& config() const noexcept { return cfg_; }

    // ------------------------------------------------------------------
    // 1. TE INT8 ConvRot GEMM: out = bf16_rne( scale*(act @ W^T) + bias )
    //    FP32 accumulation via XMX dot; fused f32 bias; single bf16 RNE cast.
    //    act [M, K] bf16, W [N, K] tiled int8 (ConvRot), bias [N] bf16 opt.
    // ------------------------------------------------------------------
    bool gemm_convrot_int8_bf16_out(
        const __hip_bfloat16* act, int32_t M, int32_t K,
        const int8_t* w, const float* w_scale,
        const __hip_bfloat16* bias,
        __hip_bfloat16* out, int32_t N,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 1b. INT8 act x INT8 weight GEMM: out = bf16_rne( scale*(act @ W^T) + bias )
    //    act [M, K] int8 with per-row f32 scale a_scale [M]
    //    w   [N, K] int8 with per-row f32 scale w_scale [N]
    //    bias [N] bf16 optional (fused f32 bias before output cast)
    //    FP32 accumulation via XMX dot; single bf16 RNE output cast.
    //    Mirrors xuan int8 act GEMM for gate/up/down projections.
    // ------------------------------------------------------------------
    bool gemm_int8_bf16_out(
        const int8_t* act, int32_t M, int32_t K, const float* a_scale,
        const int8_t* w, const float* w_scale,
        const __hip_bfloat16* bias,
        __hip_bfloat16* out, int32_t N,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 2. Fused RMSNorm + split-half RoPE (in-place on qkv[S, 3*H*D]).
    //    Matches comfy_kitchen rms_rope_split_half_ bf16 rounding.
    // ------------------------------------------------------------------
    bool rmsnorm_rope_inplace(
        __hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
        int32_t rot_dim,
        const __hip_bfloat16* norm_w,
        const float* cos, const float* sin,
        float eps,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 3. SwiGLU + gated residual epilogue:
    //    out = bf16_rne( x + silu(gate) * up )   (elementwise, f32)
    //    or gated: out = bf16_rne( x + gate_res * value )
    // ------------------------------------------------------------------
    bool swiglu_gated_residual(
        const __hip_bfloat16* gate,
        const __hip_bfloat16* up,
        const __hip_bfloat16* x,
        const __hip_bfloat16* gate_res,   // optional per-element gate (AdaLN)
        const __hip_bfloat16* value,      // optional value vector for gated add
        __hip_bfloat16* out,
        int64_t n,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 4. oneDNN-backed conv3d (video VAE encoder/decoder).
    //    BF16 dot + FP32 acc, BF16 RNE output.
    // ------------------------------------------------------------------
    bool conv3d_bf16(
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
        int32_t H, int32_t W,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
        int32_t Kh, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_T, int32_t& out_H, int32_t& out_W,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 5. oneDNN-backed conv1d (audio VAE encoder).
    // ------------------------------------------------------------------
    bool conv1d_bf16(
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_L,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 6. oneDNN-backed conv_transpose1d (audio VAE decoder).
    // ------------------------------------------------------------------
    bool conv_transpose1d_bf16(
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_L,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 7. Snake activation (audio VAE): out = bf16_rne( x + (1/a)*sin(a*x) )
    // ------------------------------------------------------------------
    bool snake_bf16(
        const __hip_bfloat16* input,
        __hip_bfloat16* output,
        int64_t n,
        float alpha,
        queue& q,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // 8. XMX attention: Q [Sq,H,D], K [Sk,H,D], V [Sk,H,D] -> out [Sq,H,D].
    //    SLM-staged K/V tiles, XMX dot, online softmax, BF16 RNE output.
    // ------------------------------------------------------------------
    bool attention_bf16(
        const __hip_bfloat16* Q,
        const __hip_bfloat16* K,
        const __hip_bfloat16* V,
        __hip_bfloat16* out,
        int32_t Sq, int32_t Sk, int32_t H, int32_t D,
        bool causal,
        queue& q,
        std::string* err = nullptr);

    void release();

private:
    XmxConfig cfg_;
};

// ===========================================================================
// Chunking helper — keep every kernel launch <= 98,304 work-items
// ===========================================================================

// Maximum work-items per single kernel launch (safety rule).
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;

// Rows to launch at once (one work-item per row), capped at kMaxWorkItemsPerLaunch.
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

}  // namespace xpu_xmx
