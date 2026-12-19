#include "video_vae.hpp"

namespace r9700::video_vae::kernels {

namespace {

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float fast_silu_exact(float g) {
    const float denom = 1.0f + __expf(-g);
    float inv = __builtin_amdgcn_rcpf(denom);
    inv = inv * (2.0f - denom * inv);
    return g * inv;
}

template <int ROWS>
__device__ __forceinline__ void smem_store_swizzled16(
    uint64_t smem[ROWS][8],
    int32_t row,
    int32_t c16,
    ulong2 val)
{
    const int32_t phys_c16 = c16 ^ ((row >> 2) & 3);
    const int32_t swap_lo  = (row >> 1) & 1;
    const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
    *reinterpret_cast<ulong2*>(&smem[row][phys_c16 * 2]) = sv;
}

union FfnSwigluShared {
    struct {
        alignas(16) uint64_t sA[2][128][8];
        alignas(16) uint64_t sBg[2][64][8];
        alignas(16) uint64_t sBu[2][64][8];
    } main;
    alignas(16) __hip_bfloat16 sOut[128][72];
};

// Fused ViT3D FF1 (Gate + Up INT8 WMMA) + SwiGLU -> BF16 [M, F]
// Macro-tile: BM=128, BN=64 (64 gate + 64 up), BK=64. 256 threads (4x2 Wave32s).
template <bool A_TILED, bool B_TILED>
__global__ __launch_bounds__(256, 2)
void vit3d_ff1_swiglu_128x64x64_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    int32_t grid_m,
    int32_t grid_n,
    int32_t num_k_tiles)
{
    (void)K;
    __shared__ FfnSwigluShared sh;

    constexpr int32_t kGroupM = 8;
    const int32_t pid = static_cast<int32_t>(blockIdx.x);
    const int32_t num_pid_in_group = kGroupM * grid_n;
    const int32_t group_id = pid / num_pid_in_group;
    const int32_t first_pid_m = group_id * kGroupM;
    const int32_t rem_m = grid_m - first_pid_m;
    const int32_t group_size_m = rem_m < kGroupM ? rem_m : kGroupM;
    const int32_t pid_in_group = pid - group_id * num_pid_in_group;
    const int32_t pid_m = first_pid_m + (pid_in_group % group_size_m);
    const int32_t pid_n = pid_in_group / group_size_m;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wave_m_base = (wave_id >> 1) * 32;
    const int32_t wave_n_base = (wave_id & 1) * 32;
    const int32_t half = lane >> 4;
    const int32_t idx16 = lane & 15;

    const int32_t r0 = tid >> 2;
    const int32_t r1 = r0 + 64;
    const int32_t c0 = tid & 3;

    auto fetch_a = [&](int32_t kt, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED) {
            const int64_t base = (static_cast<int64_t>(pid_m) * num_k_tiles + kt) * 8192;
            const ulong2* p16 = reinterpret_cast<const ulong2*>(a_i8 + base);
            v0 = p16[tid];
            v1 = p16[tid + 256];
        } else {
            const int32_t gm0 = pid_m * 128 + r0;
            const int32_t gm1 = pid_m * 128 + r1;
            const int32_t gk  = kt * 64 + c0 * 16;
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm0) * K + gk)
                           : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm1) * K + gk)
                           : ulong2{0ULL, 0ULL};
        }
    };

    auto fetch_b_gu = [&](int32_t kt, ulong2& vg, ulong2& vu) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            const int32_t gate_n_blk = pid_n >> 1;
            const int32_t up_n_blk   = (F >> 7) + gate_n_blk;
            const int64_t half_n_off = static_cast<int64_t>(pid_n & 1) * 4096;
            const int64_t bg_base = (static_cast<int64_t>(gate_n_blk) * num_k_tiles + kt) * 8192 + half_n_off;
            const int64_t bu_base = (static_cast<int64_t>(up_n_blk)   * num_k_tiles + kt) * 8192 + half_n_off;
            vg = reinterpret_cast<const ulong2*>(b_i8 + bg_base)[tid];
            vu = reinterpret_cast<const ulong2*>(b_i8 + bu_base)[tid];
        } else {
            const int32_t gng = pid_n * 64 + r0;
            const int32_t gnu = F + gng;
            const int32_t gk  = kt * 64 + c0 * 16;
            vg = *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gng) * K + gk);
            vu = *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gnu) * K + gk);
        }
    };

    i32x8 acc_g[2][2];
    i32x8 acc_u[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc_g[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    {
        ulong2 a0, a1, bg, bu;
        fetch_a(0, a0, a1);
        fetch_b_gu(0, bg, bu);
        smem_store_swizzled16<128>(sh.main.sA[0], r0, c0, a0);
        smem_store_swizzled16<128>(sh.main.sA[0], r1, c0, a1);
        smem_store_swizzled16<64>(sh.main.sBg[0], r0, c0, bg);
        smem_store_swizzled16<64>(sh.main.sBu[0], r0, c0, bu);
    }
    lds_barrier_gfx12();

    const int32_t rA0 = wave_m_base + 0 + idx16;
    const int32_t rA1 = wave_m_base + 16 + idx16;
    const int32_t swA0 = (rA0 >> 1) & 7;
    const int32_t swA1 = (rA1 >> 1) & 7;

    const int32_t rB0 = wave_n_base + 0 + idx16;
    const int32_t rB1 = wave_n_base + 16 + idx16;
    const int32_t swB0 = (rB0 >> 1) & 7;
    const int32_t swB1 = (rB1 >> 1) & 7;

    for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        ulong2 ga0{0ULL, 0ULL}, ga1{0ULL, 0ULL}, gbg{0ULL, 0ULL}, gbu{0ULL, 0ULL};
        const bool has_next = (kt + 1 < num_k_tiles);
        if (has_next) {
            fetch_a(kt + 1, ga0, ga1);
            fetch_b_gu(kt + 1, gbg, gbu);
        }

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int32_t base_chunk = kk * 2 + half;
            const i32x2 af0 = *reinterpret_cast<const i32x2*>(&sh.main.sA[cur][rA0][base_chunk ^ swA0]);
            const i32x2 af1 = *reinterpret_cast<const i32x2*>(&sh.main.sA[cur][rA1][base_chunk ^ swA1]);
            {
                const i32x2 bf0 = *reinterpret_cast<const i32x2*>(&sh.main.sBg[cur][rB0][base_chunk ^ swB0]);
                const i32x2 bf1 = *reinterpret_cast<const i32x2*>(&sh.main.sBg[cur][rB1][base_chunk ^ swB1]);
                acc_g[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, acc_g[0][0], false);
                acc_g[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf1, acc_g[0][1], false);
                acc_g[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf0, acc_g[1][0], false);
                acc_g[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, acc_g[1][1], false);
            }
            {
                const i32x2 uf0 = *reinterpret_cast<const i32x2*>(&sh.main.sBu[cur][rB0][base_chunk ^ swB0]);
                const i32x2 uf1 = *reinterpret_cast<const i32x2*>(&sh.main.sBu[cur][rB1][base_chunk ^ swB1]);
                acc_u[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, uf0, acc_u[0][0], false);
                acc_u[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, uf1, acc_u[0][1], false);
                acc_u[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, uf0, acc_u[1][0], false);
                acc_u[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, uf1, acc_u[1][1], false);
            }
        }

        if (has_next) {
            smem_store_swizzled16<128>(sh.main.sA[nxt], r0, c0, ga0);
            smem_store_swizzled16<128>(sh.main.sA[nxt], r1, c0, ga1);
            smem_store_swizzled16<64>(sh.main.sBg[nxt], r0, c0, gbg);
            smem_store_swizzled16<64>(sh.main.sBu[nxt], r0, c0, gbu);
            lds_barrier_gfx12();
        }
    }

    lds_barrier_gfx12();

    float as[2][8];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int32_t m_base = pid_m * 128 + wave_m_base + wm * 16 + half * 8;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int32_t gm = m_base + r;
            as[wm][r] = (gm < M) ? a_scale[gm] : 0.0f;
        }
    }

    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        const int32_t local_n = wave_n_base + wn * 16 + idx16;
        const int32_t gn = pid_n * 64 + local_n;
        const float bsg = b_scale[gn];
        const float bsu = b_scale[F + gn];
        const float bzg = (bias != nullptr) ? __bfloat162float(bias[gn]) : 0.0f;
        const float bzu = (bias != nullptr) ? __bfloat162float(bias[F + gn]) : 0.0f;
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int32_t local_m = wave_m_base + wm * 16 + half * 8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float sm = as[wm][r];
                const float g = static_cast<float>(acc_g[wm][wn][r]) * (sm * bsg) + bzg;
                const float u = static_cast<float>(acc_u[wm][wn][r]) * (sm * bsu) + bzu;
                sh.sOut[local_m + r][local_n] = __float2bfloat16(fast_silu_exact(g) * u);
            }
        }
    }

    lds_barrier_gfx12();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int32_t lin = tid + p * 256;
        const int32_t lm = lin >> 3;
        const int32_t ln = (lin & 7) * 8;
        const int32_t gm = pid_m * 128 + lm;
        if (gm < M) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sh.sOut[lm][ln]);
            *reinterpret_cast<uint4*>(out_mid_bf16 + static_cast<int64_t>(gm) * F + pid_n * 64 + ln) = v;
        }
    }
}

__device__ __forceinline__ int8_t load_i8_elem(
    const int8_t* __restrict__ ptr,
    int32_t row,
    int32_t col,
    int32_t K,
    bool tiled,
    int32_t tile_rows)
{
    if (tiled && ((K & 63) == 0)) {
        const int32_t r_blk = row / tile_rows;
        const int32_t r_in  = row % tile_rows;
        const int32_t k_blk = col >> 6;
        const int32_t k_in  = col & 63;
        const int32_t num_k_tiles = K >> 6;
        const int64_t off = (static_cast<int64_t>(r_blk) * num_k_tiles + k_blk) * (tile_rows * 64) + r_in * 64 + k_in;
        return ptr[off];
    }
    return ptr[static_cast<int64_t>(row) * K + col];
}

__device__ __forceinline__ int32_t wave32_sum_i32_dpp(int32_t sum) {
    sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xf, 0xf, true);
    sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xf, 0xf, true);
    uint32_t u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    u = static_cast<uint32_t>(sum);
    sum += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return sum;
}

__global__ __launch_bounds__(256)
void vit3d_ff1_swiglu_fallback_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_mid_bf16,
    int32_t M,
    int32_t F,
    int32_t K,
    bool a_tiled,
    bool b_tiled)
{
    const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    const int32_t total = M * F;
    if (idx >= total) return;

    const int32_t m = idx / F;
    const int32_t fn = idx % F;

    int32_t acc_g = 0;
    int32_t acc_u = 0;
    for (int32_t k = lane; k < K; k += 32) {
        const int32_t av = static_cast<int32_t>(load_i8_elem(a_i8, m, k, K, a_tiled, 128));
        const int32_t wg = static_cast<int32_t>(load_i8_elem(b_i8, fn, k, K, b_tiled, 128));
        const int32_t wu = static_cast<int32_t>(load_i8_elem(b_i8, F + fn, k, K, b_tiled, 128));
        acc_g += av * wg;
        acc_u += av * wu;
    }

    acc_g = wave32_sum_i32_dpp(acc_g);
    acc_u = wave32_sum_i32_dpp(acc_u);
    if (lane == 0) {
        const float as = a_scale[m];
        const float bzg = (bias != nullptr) ? __bfloat162float(bias[fn]) : 0.0f;
        const float bzu = (bias != nullptr) ? __bfloat162float(bias[F + fn]) : 0.0f;
        const float g = static_cast<float>(acc_g) * (as * b_scale[fn]) + bzg;
        const float u = static_cast<float>(acc_u) * (as * b_scale[F + fn]) + bzu;
        out_mid_bf16[static_cast<int64_t>(m) * F + fn] = __float2bfloat16(fast_silu_exact(g) * u);
    }
}

} // namespace

void launch_vit3d_ff1_swiglu_bf16(
    const int8_t* a_i8,
    const r9700::QuantWeightView& w_ff1,
    const float* a_scale_f32,
    __hip_bfloat16* out_mid_bf16,
    int32_t M,
    bool a_tiled,
    hipStream_t stream)
{
    const int32_t F = w_ff1.N >> 1;
    const int32_t K = w_ff1.K;
    if (M <= 0 || F <= 0 || K <= 0) return;

    if (M > 8 && (w_ff1.N == 2 * F) && ((F & 127) == 0) && ((K & 63) == 0)) {
        const int32_t grid_m = (M + 127) / 128;
        const int32_t grid_n = F / 64;
        const int32_t num_k_tiles = K / 64;
        const dim3 grid(static_cast<uint32_t>(grid_m * grid_n));
        const dim3 block(256);
        if (a_tiled && w_ff1.weight_tiled) {
            hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, true>), grid, block, 0, stream,
                a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                M, F, K, grid_m, grid_n, num_k_tiles);
        } else if (!a_tiled && w_ff1.weight_tiled) {
            hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<false, true>), grid, block, 0, stream,
                a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                M, F, K, grid_m, grid_n, num_k_tiles);
        } else if (a_tiled && !w_ff1.weight_tiled) {
            hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<true, false>), grid, block, 0, stream,
                a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                M, F, K, grid_m, grid_n, num_k_tiles);
        } else {
            hipLaunchKernelGGL((vit3d_ff1_swiglu_128x64x64_kernel<false, false>), grid, block, 0, stream,
                a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
                M, F, K, grid_m, grid_n, num_k_tiles);
        }
        return;
    }

    const int64_t total = static_cast<int64_t>(M) * F;
    const uint32_t blocks = static_cast<uint32_t>((total + 7) / 8);
    hipLaunchKernelGGL(vit3d_ff1_swiglu_fallback_kernel, dim3(blocks), dim3(256), 0, stream,
        a_i8, w_ff1.qdata, a_scale_f32, w_ff1.scale, w_ff1.bias, out_mid_bf16,
        M, F, K, a_tiled, w_ff1.weight_tiled);
}

} // namespace r9700::video_vae::kernels
