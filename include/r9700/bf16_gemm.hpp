#pragma once

#include "r9700/types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace r9700::kernels {

// Lightweight model-agnostic GEMM context wrapping hipBLASLt on gfx1201.
// Supports:
//   - F32  x F32  -> F32
//   - BF16 x BF16 -> BF16
//   - BF16 x BF16 -> F32  (including beta=1.0 accumulation for low-rank updates)
//   - F16  x F16  -> F16 / F32
// Row-major semantics:
//   If b_transposed == true:  C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] + bias[N]
//   If b_transposed == false: C[M, N] = alpha * A[M, K] @ B[K, N]   + beta * C[M, N] + bias[N]
class BlasLtContext {
public:
    BlasLtContext() = default;
    ~BlasLtContext();
    BlasLtContext(const BlasLtContext&) = delete;
    BlasLtContext& operator=(const BlasLtContext&) = delete;

    // Initialize hipBLASLt handle and optional caller-owned or internal workspace.
    // If external_workspace != nullptr, no internal hipMalloc is performed.
    bool init(size_t workspace_bytes = 32ull * 1024ull * 1024ull,
              void* external_workspace = nullptr,
              std::string* err = nullptr);
    void release();
    bool valid() const { return handle_ != nullptr; }

    // Generic row-major GEMM.
    // bias (optional, length N): must match c_dtype (F32, BF16, or F16) if non-null.
    // Heuristic lookup cache is mutex-protected; workspace_ must not be shared
    // concurrently across unsynchronized HIP streams on the same BlasLtContext.
    bool gemm(
        const void* a,
        DType a_dtype,
        const void* b,
        DType b_dtype,
        bool b_transposed,
        void* c,
        DType c_dtype,
        int32_t M,
        int32_t N,
        int32_t K,
        float alpha,
        float beta,
        const void* bias,
        hipStream_t stream,
        std::string* err = nullptr) const;

    // Convenience helpers for Linear(x, w, b): out[M, N] = x[M, K] @ w[N, K]^T + b[N]
    bool linear_f32(
        const float* x,
        const float* w,
        const float* bias,
        float* out,
        int32_t M,
        int32_t N,
        int32_t K,
        hipStream_t stream,
        std::string* err = nullptr) const
    {
        return gemm(x, DType::F32, w, DType::F32, true, out, DType::F32,
                    M, N, K, 1.0f, 0.0f, bias, stream, err);
    }

    bool linear_bf16(
        const __hip_bfloat16* x,
        const __hip_bfloat16* w,
        const __hip_bfloat16* bias,
        __hip_bfloat16* out,
        int32_t M,
        int32_t N,
        int32_t K,
        hipStream_t stream,
        std::string* err = nullptr) const
    {
        return gemm(x, DType::BF16, w, DType::BF16, true, out, DType::BF16,
                    M, N, K, 1.0f, 0.0f, bias, stream, err);
    }

    bool linear_f16(
        const void* x,
        const void* w,
        const void* bias,
        void* out,
        int32_t M,
        int32_t N,
        int32_t K,
        hipStream_t stream,
        std::string* err = nullptr) const
    {
        return gemm(x, DType::F16, w, DType::F16, true, out, DType::F16,
                    M, N, K, 1.0f, 0.0f, bias, stream, err);
    }

    // C_f32[M, N] = alpha * A_bf16[M, K] @ B_bf16[K, N] + beta * C_f32[M, N]
    bool gemm_bf16_to_f32(
        const __hip_bfloat16* a,
        const __hip_bfloat16* b,
        bool b_transposed,
        float* c,
        int32_t M,
        int32_t N,
        int32_t K,
        float alpha,
        float beta,
        hipStream_t stream,
        std::string* err = nullptr) const
    {
        return gemm(a, DType::BF16, b, DType::BF16, b_transposed, c, DType::F32,
                    M, N, K, alpha, beta, nullptr, stream, err);
    }

private:
    void* handle_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    bool owns_workspace_ = false;
    mutable void* cache_ = nullptr;
};

} // namespace r9700::kernels
