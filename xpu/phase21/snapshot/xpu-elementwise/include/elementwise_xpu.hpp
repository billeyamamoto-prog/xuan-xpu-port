// elementwise_xpu.hpp — xuan-XPU exact-bf16 elementwise + bit-exact GEMM accumulation
// (Intel XPU, host C++20, no GPU, no DPC++).
//
// Mirrors xuan src/kernels/rmsnorm_rope.hip (bf16_round_f32 / split-half RoPE),
// src/kernels/bf16_gemm.hip (FP32 accumulation, fused bias, bf16 output cast), and
// src/models/h3/h3_modules.* (RMSNorm+mod, SwiGLU, gated residual).
//
// Every op: compute in f32, cast to bf16 exactly once at output via round-to-nearest-even.
//   1. RMSNorm        : f32 accum of x^2, rsqrt, y = x*rstd*w, single bf16 RNE cast
//   2. QK RMSNorm+RoPE: split-half (or interleaved), f32 angle*rotation,
//                      bf16 RNE per output element (matches comfy_kitchen rms_rope_split_half_)
//   3. SwiGLU         : silu(gate) in f32, * up in f32, single bf16 RNE cast
//   4. Residual add   : f32 upcast add, single bf16 RNE cast
//   5. Gated residual : x + gate*value in f32, single bf16 RNE cast
//   6. bf16 GEMM      : FP32 K-order accumulation, fused bias in f32,
//                      single bf16 RNE output cast; optional K-split + f32 tree reduction
//
// Original code, Apache-2.0, derivative of xuan's elementwise/GEMM design.
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU).
// SYCL device kernels are structured for fill-in on B70 (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned staging;
// single kernel launch <= 98,304 work-items; no weight overcommit; existing xpu/,
// dense/p10, TE fallback paths untouched (fallback only).
#pragma once

#include "bf16_rne.hpp"
#include "sycl_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_elementwise {

using namespace sycl;

// ===========================================================================
// Configuration
// ===========================================================================

struct ElemConfig {
    float rms_norm_eps = 1e-5f;   // RMSNorm eps (inside sqrt)
    float qk_norm_eps = 1e-5f;    // QK norm eps
    int32_t head_dim = 128;       // per-head dim D
    int32_t rot_dim = 96;         // rotary dim (<= head_dim, even)
    bool rope_interleaved = false;// false = split-half (xuan default); true = interleaved
};

// ===========================================================================
// Weight views (device pointers, filled at stage time)
// ===========================================================================

struct ElementwiseWeights {
    const __hip_bfloat16* rms_w = nullptr;    // [dim]  RMSNorm weight
    const __hip_bfloat16* q_norm_w = nullptr; // [head_dim] Q norm weight
    const __hip_bfloat16* k_norm_w = nullptr; // [head_dim] K norm weight
};

// ===========================================================================
// Public API — ElementwiseXpu
//
// Host-callable. queue params accepted for SYCL device kernel launches; on this
// host the bodies run a C++20 reference (device pointers treated as host-accessible
// for validation). On B70, replace with real SYCL kernels reading device pointers only.
// ===========================================================================

class ElementwiseXpu {
public:
    ElementwiseXpu() = default;
    ~ElementwiseXpu() = default;
    ElementwiseXpu(const ElementwiseXpu&) = delete;
    ElementwiseXpu& operator=(const ElementwiseXpu&) = delete;

    explicit ElementwiseXpu(const ElemConfig& cfg) : cfg_(cfg) {}
    const ElemConfig& config() const noexcept { return cfg_; }

    // ---- 1. RMSNorm: y[r,d] = bf16_rne( x[r,d] * rstd[r] * w[d] ) ----
    // rstd[r] = 1 / sqrt( (1/dims) * sum_d x[r,d]^2 + eps ), f32 accumulation.
    bool rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                      __hip_bfloat16* y, int32_t rows, int32_t dims,
                      float eps, queue& q, std::string* err = nullptr);

    // ---- 2. QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D]) ----
    // RMSNorm over D per head (shared norm weights q_norm_w/k_norm_w), then split-half
    // rotation on [0, rot_dim): x'[d]   = bf16_rne(x0*c - x1*s),
    //                              x'[d+h]= bf16_rne(x0*s + x1*c).
    // [rot_dim, D) passes through RMSNorm only. Matches comfy_kitchen rms_rope_split_half_.
    bool qk_rmsnorm_rope(__hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
                         int32_t rot_dim, const float* cos_f32, const float* sin_f32,
                         float eps, queue& q, std::string* err = nullptr);

    // ---- 3. SwiGLU: out[r,d] = bf16_rne( silu(gate[r,d]) * up[r,d] ), f32 ----
    bool swiglu_bf16(const __hip_bfloat16* gate, const __hip_bfloat16* up,
                     __hip_bfloat16* out, int32_t rows, int32_t ffn,
                     queue& q, std::string* err = nullptr);

    // ---- 4. Residual add: out[i] = bf16_rne( x[i] + delta[i] ) ----
    bool residual_add_bf16(const __hip_bfloat16* x, const __hip_bfloat16* delta,
                           __hip_bfloat16* out, int64_t n, queue& q,
                           std::string* err = nullptr);

    // ---- 5. Gated residual: out[i] = bf16_rne( x[i] + gate[i] * value[i] ) ----
    bool gated_residual_bf16(const __hip_bfloat16* x, const __hip_bfloat16* gate,
                             const __hip_bfloat16* value, __hip_bfloat16* out,
                             int64_t n, queue& q, std::string* err = nullptr);

    // ---- 6. bf16 GEMM: C[m,n] = bf16_rne( sum_k A[m,k]*W[n,k] + bias[n] ) ----
    // FP32 K-order accumulation; fused bias in f32; single bf16 RNE output cast.
    // k_split: split K into k_tile tiles, per-tile f32 accumulator + f32 tree reduction
    //          (differs from sequential by <=1 ulp; use k_split=false for bit-exact).
    bool gemm_bf16_f32acc_bias_bf16out(const __hip_bfloat16* A, const __hip_bfloat16* W,
                                       const float* bias, __hip_bfloat16* C,
                                       int32_t M, int32_t N, int32_t K,
                                       bool k_split, int32_t k_tile,
                                       queue& q, std::string* err = nullptr);

    void release();

private:
    ElemConfig cfg_;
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

}  // namespace xpu_elementwise
