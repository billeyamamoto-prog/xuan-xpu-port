// elementwise_kernels.hpp — xuan-XPU elementwise SYCL device kernels.
//
// Mirrors item 44 (xpu-elementwise): RMSNorm, QK RMSNorm+RoPE, SwiGLU,
// residual/gated residual, bf16 GEMM (f32 acc + f32 bias + bf16 RNE).
//
// All compute: FP32 accumulation, f32 fused bias, single bf16 RNE output cast
// (matches items 40/44 rounding strategy).
//
// Original code, Apache-2.0, derivative of item 44 elementwise design. Extends
// item 44 (xpu-elementwise host driver) with SYCL device kernels.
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

namespace xpu_elementwise_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration (mirrors item 44 ElemConfig)
// ---------------------------------------------------------------------------

struct ElemConfig {
    float rms_norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
    int32_t head_dim = 128;
    int32_t rot_dim = 96;
};

// ---------------------------------------------------------------------------
// Host wrapper — ElementwiseKernels
//
// Delegates to SYCL device kernels on B70. On this host, the wrapper compiles
// standalone (device pointers treated as host-accessible for validation) but
// the device bodies are stubs returning "needs B70/SYCL".
// ---------------------------------------------------------------------------

class ElementwiseKernels {
public:
    ElementwiseKernels() = default;
    ~ElementwiseKernels() = default;
    ElementwiseKernels(const ElementwiseKernels&) = delete;
    ElementwiseKernels& operator=(const ElementwiseKernels&) = delete;

    explicit ElementwiseKernels(const ElemConfig& cfg) : cfg_(cfg) {}
    const ElemConfig& config() const noexcept { return cfg_; }

    // 1. RMSNorm: y = bf16_rne( x * rsqrt(mean(x^2) + eps) * w ), f32 accum
    bool rmsnorm_bf16(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* w,
                      __hip_bfloat16* y, int32_t rows, int32_t dims, float eps,
                      std::string* err = nullptr);

    // 2. QK RMSNorm + split-half RoPE (in-place on packed qkv[S, 3*H*D])
    bool qk_rmsnorm_rope(queue& q, __hip_bfloat16* qkv, int32_t S, int32_t H,
                         int32_t D, int32_t rot_dim,
                         const float* cos_f32, const float* sin_f32, float eps,
                         std::string* err = nullptr);

    // 3. SwiGLU: out = bf16_rne( silu(gate) * up ), f32 silu, f32 mul
    bool swiglu_bf16(queue& q, const __hip_bfloat16* gate,
                     const __hip_bfloat16* up, __hip_bfloat16* out,
                     int32_t rows, int32_t ffn,
                     std::string* err = nullptr);

    // 4. Residual add: out = bf16_rne( x + delta )
    bool residual_add_bf16(queue& q, const __hip_bfloat16* x,
                           const __hip_bfloat16* delta, __hip_bfloat16* out,
                           int64_t n,
                           std::string* err = nullptr);

    // 5. Gated residual: out = bf16_rne( x + gate * value )
    bool gated_residual_bf16(queue& q, const __hip_bfloat16* x,
                             const __hip_bfloat16* gate,
                             const __hip_bfloat16* value, __hip_bfloat16* out,
                             int64_t n,
                             std::string* err = nullptr);

    // 6. bf16 GEMM: C = bf16_rne( A @ W^T + bias ), FP32 K-order accumulation
    bool gemm_bf16_f32acc_bias_bf16out(queue& q, const __hip_bfloat16* A,
                                       const __hip_bfloat16* W,
                                       const float* bias, __hip_bfloat16* C,
                                       int32_t M, int32_t N, int32_t K,
                                       std::string* err = nullptr);

private:
    ElemConfig cfg_;
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

}  // namespace xpu_elementwise_kernels
