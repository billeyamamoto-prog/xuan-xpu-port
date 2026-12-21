#include "r9700/kernels.hpp"

#include <cstdio>

namespace r9700::kernels {

namespace {

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

__device__ __forceinline__ float row16_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v = row16_sum(v);
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float perm_rope_partner(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10ba9876u, 0xfedc5432u, false, true));
}

// 100%-coalesced 16-byte (BF16x8) per-token kernel for D == 128, rot_dim == 96.
// 1 CTA (256 threads = 16 half-waves) processes 1 token `s` across all 2*H Q/K heads,
// caching cos/sin[48] and q_norm_w/k_norm_w[128] once in LDS.
__global__ __launch_bounds__(256, 4)
void qk_rmsnorm_rope_d128_r96_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    float eps)
{
    constexpr int32_t D = 128;
    constexpr int32_t HALF_ROT = 48;
    __shared__ float s_qw[128];
    __shared__ float s_kw[128];
    __shared__ float s_cos[48];
    __shared__ float s_sin[48];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 128) {
        s_qw[tid] = __bfloat162float(q_norm_w[tid]);
    } else {
        s_kw[tid - 128] = __bfloat162float(k_norm_w[tid - 128]);
    }
    if (tid < 48) {
        s_cos[tid] = cos_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
        s_sin[tid] = sin_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
    }
    lds_barrier_gfx12();

    const int32_t half_wave_id = tid >> 4; // 0..15
    const int32_t sub = tid & 15;          // 0..15
    const int32_t d_base = sub * 8;        // 0..120
    const int32_t total_qk_heads = 2 * H;
    __hip_bfloat16* __restrict__ row_ptr = qkv_bf16 + static_cast<int64_t>(s) * (3 * H * D);

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_reg[i] = s_cos[rbase + i];
            s_reg[i] = s_sin[rbase + i];
        }
    }

    for (int32_t qk_h = half_wave_id; qk_h < total_qk_heads; qk_h += 16) {
        const float* nw = (qk_h >= H) ? s_kw : s_qw;
        __hip_bfloat16* __restrict__ head_ptr = row_ptr + static_cast<int64_t>(qk_h) * D;

        BF16x8 px = *reinterpret_cast<const BF16x8*>(head_ptr + d_base);
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(px.v[i]);
            sq += v[i] * v[i];
        }
        float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * nw[d_base + i];
        }

        float p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = perm_rope_partner(v[i]);
        }

        if (sub < 12) {
            const float sign = (sub < 6) ? -1.0f : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = v[i] * c_reg[i] + sign * p[i] * s_reg[i];
            }
        }

        BF16x8 po;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            po.v[i] = __float2bfloat16(v[i]);
        }
        *reinterpret_cast<BF16x8*>(head_ptr + d_base) = po;
    }
}

// Model-agnostic general path for arbitrary D and rot_dim (1 wave per head, dynamic LDS).
__global__ __launch_bounds__(256)
void qk_rmsnorm_rope_general_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t rot_dim,
    float eps)
{
    extern __shared__ float smem[];
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    float* wave_buf = smem + wave_id * D;

    const int64_t total_qk_heads = 2LL * static_cast<int64_t>(H);
    const int64_t global_head_idx = static_cast<int64_t>(blockIdx.x) * 8LL + wave_id;
    const int64_t s = global_head_idx / total_qk_heads;
    const bool valid = (s < static_cast<int64_t>(S));
    __hip_bfloat16* __restrict__ head_ptr = nullptr;
    const __hip_bfloat16* __restrict__ nw = nullptr;
    if (valid) {
        const int32_t qk_h = static_cast<int32_t>(global_head_idx - s * total_qk_heads);
        nw = (qk_h >= H) ? k_norm_w : q_norm_w;
        const int64_t row_stride = 3LL * static_cast<int64_t>(H) * static_cast<int64_t>(D);
        head_ptr = qkv_bf16 + s * row_stride + static_cast<int64_t>(qk_h) * D;

        float sq = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float x = __bfloat162float(head_ptr[d]);
            wave_buf[d] = x;
            sq += x * x;
        }
        sq = wave32_sum(sq);
        float rstd = rsqrtf(sq / static_cast<float>(D) + eps);

        for (int32_t d = lane; d < D; d += 32) {
            wave_buf[d] = (wave_buf[d] * rstd) * __bfloat162float(nw[d]);
        }
    }
    lds_barrier_gfx12();

    if (valid) {
        const int32_t half_rot = rot_dim >> 1;
        const float* __restrict__ cos_row = cos_f32 + s * half_rot;
        const float* __restrict__ sin_row = sin_f32 + s * half_rot;

        for (int32_t j = lane; j < half_rot; j += 32) {
            float x0 = wave_buf[j];
            float x1 = wave_buf[j + half_rot];
            float c = cos_row[j];
            float sn = sin_row[j];
            head_ptr[j] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[j + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
        for (int32_t d = rot_dim + lane; d < D; d += 32) {
            head_ptr[d] = __float2bfloat16(wave_buf[d]);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void single_rmsnorm_rope_d128_r96_kernel(
    __hip_bfloat16* __restrict__ x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    float eps)
{
    constexpr int32_t D = 128;
    constexpr int32_t HALF_ROT = 48;
    __shared__ float s_nw[128];
    __shared__ float s_cos[48];
    __shared__ float s_sin[48];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 128) {
        s_nw[tid] = __bfloat162float(norm_w[tid]);
    }
    if (tid < 48) {
        s_cos[tid] = cos_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
        s_sin[tid] = sin_f32[static_cast<int64_t>(s) * HALF_ROT + tid];
    }
    lds_barrier_gfx12();

    const int32_t half_wave_id = tid >> 4;
    const int32_t sub = tid & 15;
    const int32_t d_base = sub * 8;
    __hip_bfloat16* __restrict__ row_ptr = x_bf16 + static_cast<int64_t>(s) * row_stride_elems;

    float c_reg[8];
    float s_reg[8];
    if (sub < 12) {
        const int32_t rbase = (sub < 6) ? (sub * 8) : ((sub - 6) * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_reg[i] = s_cos[rbase + i];
            s_reg[i] = s_sin[rbase + i];
        }
    }

    for (int32_t h = half_wave_id; h < H; h += 16) {
        __hip_bfloat16* __restrict__ head_ptr = row_ptr + static_cast<int64_t>(h) * D;
        BF16x8 px = *reinterpret_cast<const BF16x8*>(head_ptr + d_base);
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(px.v[i]);
            sq += v[i] * v[i];
        }
        float rstd = rsqrtf(row16_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * s_nw[d_base + i];
        }
        float p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = perm_rope_partner(v[i]);
        }
        if (sub < 12) {
            const float sign = (sub < 6) ? -1.0f : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = v[i] * c_reg[i] + sign * p[i] * s_reg[i];
            }
        }
        BF16x8 po;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            po.v[i] = __float2bfloat16(v[i]);
        }
        *reinterpret_cast<BF16x8*>(head_ptr + d_base) = po;
    }
}

__global__ __launch_bounds__(256)
void single_rmsnorm_rope_general_kernel(
    __hip_bfloat16* __restrict__ x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t rot_dim,
    float eps)
{
    extern __shared__ float smem[];
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    float* wave_buf = smem + wave_id * D;

    const int64_t global_head_idx = static_cast<int64_t>(blockIdx.x) * 8LL + wave_id;
    const int64_t s = global_head_idx / static_cast<int64_t>(H);
    const bool valid = (s < static_cast<int64_t>(S));
    __hip_bfloat16* __restrict__ head_ptr = nullptr;
    if (valid) {
        const int32_t h = static_cast<int32_t>(global_head_idx - s * static_cast<int64_t>(H));
        head_ptr = x_bf16 + s * row_stride_elems + static_cast<int64_t>(h) * D;
        float sq = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float x = __bfloat162float(head_ptr[d]);
            wave_buf[d] = x;
            sq += x * x;
        }
        sq = wave32_sum(sq);
        float rstd = rsqrtf(sq / static_cast<float>(D) + eps);
        for (int32_t d = lane; d < D; d += 32) {
            wave_buf[d] = (wave_buf[d] * rstd) * __bfloat162float(norm_w[d]);
        }
    }
    lds_barrier_gfx12();

    if (valid) {
        const int32_t half_rot = rot_dim >> 1;
        const float* __restrict__ cos_row = cos_f32 + s * half_rot;
        const float* __restrict__ sin_row = sin_f32 + s * half_rot;
        for (int32_t j = lane; j < half_rot; j += 32) {
            float x0 = wave_buf[j];
            float x1 = wave_buf[j + half_rot];
            float c = cos_row[j];
            float sn = sin_row[j];
            head_ptr[j] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[j + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
        for (int32_t d = rot_dim + lane; d < D; d += 32) {
            head_ptr[d] = __float2bfloat16(wave_buf[d]);
        }
    }
}

} // namespace

void launch_qk_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0 || D > 2048) {
        std::fprintf(stderr,
                     "[r9700::kernels::rmsnorm_rope] Invalid arguments: D=%d rot_dim=%d "
                     "(requires 0 <= rot_dim <= D <= 2048 and rot_dim %% 2 == 0)\n",
                     D, rot_dim);
        return;
    }
    if (D == 128 && rot_dim == 96) {
        hipLaunchKernelGGL(
            qk_rmsnorm_rope_d128_r96_kernel,
            dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
            qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, H, eps);
    } else {
        const int64_t total_heads = static_cast<int64_t>(S) * 2 * H;
        const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
        size_t smem_bytes = static_cast<size_t>(8 * D) * sizeof(float);
        hipLaunchKernelGGL(
            qk_rmsnorm_rope_general_kernel,
            dim3(blocks), dim3(256), smem_bytes, stream,
            qkv_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, H, D, rot_dim, eps);
    }
}

void launch_single_rmsnorm_rope_split_half_inplace(
    __hip_bfloat16* x_bf16,
    int64_t row_stride_elems,
    const __hip_bfloat16* norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    float eps, hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0 || D > 2048) {
        std::fprintf(stderr,
                     "[r9700::kernels::rmsnorm_rope] Invalid single arguments: D=%d rot_dim=%d\n",
                     D, rot_dim);
        return;
    }
    if (D == 128 && rot_dim == 96 && (row_stride_elems & 7) == 0) {
        hipLaunchKernelGGL(
            single_rmsnorm_rope_d128_r96_kernel,
            dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
            x_bf16, row_stride_elems, norm_w, cos_f32, sin_f32, S, H, eps);
    } else {
        const int64_t total_heads = static_cast<int64_t>(S) * H;
        const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
        size_t smem_bytes = static_cast<size_t>(8 * D) * sizeof(float);
        hipLaunchKernelGGL(
            single_rmsnorm_rope_general_kernel,
            dim3(blocks), dim3(256), smem_bytes, stream,
            x_bf16, row_stride_elems, norm_w, cos_f32, sin_f32, S, H, D, rot_dim, eps);
    }
}

} // namespace r9700::kernels
