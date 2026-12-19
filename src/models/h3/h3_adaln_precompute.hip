#include "models/h3/h3_adaln_precompute.hpp"

#include <hip/hip_fp16.h>

namespace r9700::models::h3 {

namespace {

__device__ __forceinline__ float load_scalar_f32(const void* base, size_t idx, DType dt) {
    switch (dt) {
        case DType::BF16:
            return static_cast<float>(reinterpret_cast<const __hip_bfloat16*>(base)[idx]);
        case DType::F16:
            return __half2float(reinterpret_cast<const __half*>(base)[idx]);
        case DType::F32:
            return reinterpret_cast<const float*>(base)[idx];
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

constexpr int32_t kPrunedTileM = 8;
constexpr int32_t kPrunedMaxInDim = 64;

__global__ __launch_bounds__(256, 4)
void pruned_adaln_linear_bf16_kernel(
    const __hip_bfloat16* __restrict__ t_emb_dev,
    const void* __restrict__ weight_dev,
    DType weight_dtype,
    const void* __restrict__ bias_dev,
    DType bias_dtype,
    __hip_bfloat16* __restrict__ out_raw_bf16,
    int32_t M_all,
    int32_t in_dim,
    int32_t out_features)
{
    __shared__ float s_t_silu[kPrunedTileM][kPrunedMaxInDim];

    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kPrunedTileM;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t total_t = kPrunedTileM * in_dim;

    for (int32_t idx = tid; idx < total_t; idx += 256) {
        const int32_t r = idx / in_dim;
        const int32_t k = idx - r * in_dim;
        const int32_t m = m_base + r;
        float val = 0.0f;
        if (m < M_all) {
            val = silu_f32(static_cast<float>(t_emb_dev[static_cast<size_t>(m) * in_dim + k]));
        }
        s_t_silu[r][k] = val;
    }
    __syncthreads();

    const int32_t n = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= out_features) {
        return;
    }

    const float b_val = (bias_dev != nullptr)
        ? load_scalar_f32(bias_dev, static_cast<size_t>(n), bias_dtype)
        : 0.0f;

    float acc0 = b_val;
    float acc1 = b_val;
    float acc2 = b_val;
    float acc3 = b_val;
    float acc4 = b_val;
    float acc5 = b_val;
    float acc6 = b_val;
    float acc7 = b_val;

    const size_t w_row_off = static_cast<size_t>(n) * static_cast<size_t>(in_dim);
    for (int32_t k = 0; k < in_dim; ++k) {
        const float w = load_scalar_f32(weight_dev, w_row_off + static_cast<size_t>(k), weight_dtype);
        acc0 = __builtin_fmaf(s_t_silu[0][k], w, acc0);
        acc1 = __builtin_fmaf(s_t_silu[1][k], w, acc1);
        acc2 = __builtin_fmaf(s_t_silu[2][k], w, acc2);
        acc3 = __builtin_fmaf(s_t_silu[3][k], w, acc3);
        acc4 = __builtin_fmaf(s_t_silu[4][k], w, acc4);
        acc5 = __builtin_fmaf(s_t_silu[5][k], w, acc5);
        acc6 = __builtin_fmaf(s_t_silu[6][k], w, acc6);
        acc7 = __builtin_fmaf(s_t_silu[7][k], w, acc7);
    }

    const size_t out_stride = static_cast<size_t>(out_features);
    if (m_base + 0 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 0) * out_stride + n] = static_cast<__hip_bfloat16>(acc0);
    if (m_base + 1 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 1) * out_stride + n] = static_cast<__hip_bfloat16>(acc1);
    if (m_base + 2 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 2) * out_stride + n] = static_cast<__hip_bfloat16>(acc2);
    if (m_base + 3 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 3) * out_stride + n] = static_cast<__hip_bfloat16>(acc3);
    if (m_base + 4 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 4) * out_stride + n] = static_cast<__hip_bfloat16>(acc4);
    if (m_base + 5 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 5) * out_stride + n] = static_cast<__hip_bfloat16>(acc5);
    if (m_base + 6 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 6) * out_stride + n] = static_cast<__hip_bfloat16>(acc6);
    if (m_base + 7 < M_all) out_raw_bf16[static_cast<size_t>(m_base + 7) * out_stride + n] = static_cast<__hip_bfloat16>(acc7);
}

} // namespace

hipError_t launch_pruned_adaln_linear_bf16(
    const __hip_bfloat16* t_emb_dev,
    const void* weight_dev,
    DType weight_dtype,
    const void* bias_dev,
    DType bias_dtype,
    __hip_bfloat16* out_raw_bf16,
    int32_t M_all,
    int32_t in_dim,
    int32_t out_features,
    hipStream_t stream)
{
    if (M_all <= 0 || in_dim <= 0 || in_dim > kPrunedMaxInDim || out_features <= 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((out_features + 255) / 256);
    const uint32_t gy = static_cast<uint32_t>((M_all + kPrunedTileM - 1) / kPrunedTileM);
    hipLaunchKernelGGL(
        pruned_adaln_linear_bf16_kernel,
        dim3(gx, gy, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream,
        t_emb_dev,
        weight_dev,
        weight_dtype,
        bias_dev,
        bias_dtype,
        out_raw_bf16,
        M_all,
        in_dim,
        out_features);
    return hipGetLastError();
}

} // namespace r9700::models::h3
