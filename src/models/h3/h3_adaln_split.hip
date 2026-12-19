#include "models/h3/h3_block.hpp"

namespace r9700::models::h3 {

namespace {

struct AdaLN6TablePtrs {
    __hip_bfloat16* p[6];
};

__global__ __launch_bounds__(256, 4)
void split_adaln_6_kernel(
    const __hip_bfloat16* __restrict__ src,
    AdaLN6TablePtrs dst,
    int32_t hidden,
    bool vec8_path)
{
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t c = static_cast<int32_t>(blockIdx.z);
    const __hip_bfloat16* __restrict__ src_row =
        src + (static_cast<size_t>(r) * 6ull + static_cast<size_t>(c)) * static_cast<size_t>(hidden);
    __hip_bfloat16* __restrict__ dst_row =
        dst.p[c] + static_cast<size_t>(r) * static_cast<size_t>(hidden);

    if (vec8_path) {
        const int32_t vcol = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
        const int32_t hidden_vec8 = hidden >> 3;
        if (vcol < hidden_vec8) {
            reinterpret_cast<uint4*>(dst_row)[vcol] = reinterpret_cast<const uint4*>(src_row)[vcol];
        }
    } else {
        const int32_t col = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
        if (col < hidden) {
            dst_row[col] = src_row[col];
        }
    }
}

__global__ __launch_bounds__(256, 4)
void pack_kv_prefix_vec8_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ dst_kv_bf16,
    int32_t inner_vec8)
{
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t vcol = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t kv_vec8 = inner_vec8 * 2;
    if (vcol < kv_vec8) {
        const uint4* src_row = reinterpret_cast<const uint4*>(qkv_bf16) +
                               static_cast<size_t>(r) * static_cast<size_t>(inner_vec8 * 3) +
                               static_cast<size_t>(inner_vec8);
        uint4* dst_row = reinterpret_cast<uint4*>(dst_kv_bf16) +
                         static_cast<size_t>(r) * static_cast<size_t>(kv_vec8);
        dst_row[vcol] = src_row[vcol];
    }
}

__global__ __launch_bounds__(256, 4)
void unpack_kv_prefix_vec8_kernel(
    const __hip_bfloat16* __restrict__ src_kv_bf16,
    __hip_bfloat16* __restrict__ qkv_bf16,
    int32_t inner_vec8)
{
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t vcol = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t kv_vec8 = inner_vec8 * 2;
    if (vcol < kv_vec8) {
        const uint4* src_row = reinterpret_cast<const uint4*>(src_kv_bf16) +
                               static_cast<size_t>(r) * static_cast<size_t>(kv_vec8);
        uint4* dst_row = reinterpret_cast<uint4*>(qkv_bf16) +
                         static_cast<size_t>(r) * static_cast<size_t>(inner_vec8 * 3) +
                         static_cast<size_t>(inner_vec8);
        dst_row[vcol] = src_row[vcol];
    }
}

} // namespace

void launch_split_adaln_6_bf16(
    const __hip_bfloat16* adaln_raw_bf16,
    __hip_bfloat16* shift_msa,
    __hip_bfloat16* scale_msa,
    __hip_bfloat16* gate_msa,
    __hip_bfloat16* shift_mlp,
    __hip_bfloat16* scale_mlp,
    __hip_bfloat16* gate_mlp,
    int32_t mod_rows,
    int32_t hidden,
    hipStream_t stream)
{
    if (mod_rows <= 0 || hidden <= 0) return;

    AdaLN6TablePtrs dst{{
        shift_msa, scale_msa, gate_msa,
        shift_mlp, scale_mlp, gate_mlp
    }};

    uintptr_t align_mask = reinterpret_cast<uintptr_t>(adaln_raw_bf16);
    for (int i = 0; i < 6; ++i) {
        align_mask |= reinterpret_cast<uintptr_t>(dst.p[i]);
    }
    const bool vec8_path = ((hidden & 7) == 0) && ((align_mask & 15u) == 0u);
    const uint32_t work_per_row = vec8_path
        ? static_cast<uint32_t>(hidden >> 3)
        : static_cast<uint32_t>(hidden);
    const uint32_t blocks_x = (work_per_row + 255u) / 256u;
    const dim3 grid(blocks_x, static_cast<uint32_t>(mod_rows), 6u);

    hipLaunchKernelGGL(
        split_adaln_6_kernel,
        grid, dim3(256u, 1u, 1u), 0, stream,
        adaln_raw_bf16, dst, hidden, vec8_path);
}

void launch_pack_kv_prefix_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* dst_kv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream)
{
    if (rows <= 0 || inner <= 0) return;
    const int32_t inner_vec8 = inner >> 3;
    const uint32_t kv_vec8 = static_cast<uint32_t>(inner_vec8 * 2);
    const uint32_t blocks_x = (kv_vec8 + 255u) / 256u;
    const dim3 grid(blocks_x, static_cast<uint32_t>(rows), 1u);
    hipLaunchKernelGGL(
        pack_kv_prefix_vec8_kernel,
        grid, dim3(256u, 1u, 1u), 0, stream,
        qkv_bf16, dst_kv_bf16, inner_vec8);
}

void launch_unpack_kv_prefix_bf16(
    const __hip_bfloat16* src_kv_bf16,
    __hip_bfloat16* qkv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream)
{
    if (rows <= 0 || inner <= 0) return;
    const int32_t inner_vec8 = inner >> 3;
    const uint32_t kv_vec8 = static_cast<uint32_t>(inner_vec8 * 2);
    const uint32_t blocks_x = (kv_vec8 + 255u) / 256u;
    const dim3 grid(blocks_x, static_cast<uint32_t>(rows), 1u);
    hipLaunchKernelGGL(
        unpack_kv_prefix_vec8_kernel,
        grid, dim3(256u, 1u, 1u), 0, stream,
        src_kv_bf16, qkv_bf16, inner_vec8);
}

} // namespace r9700::models::h3
