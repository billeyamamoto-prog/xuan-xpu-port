#include "r9700/kernels.hpp"

namespace r9700::kernels {

namespace {

constexpr int32_t kTileM = 128;
constexpr int32_t kTileN = 128;
constexpr int32_t kTileK = 64;

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x8 = int __attribute__((ext_vector_type(8)));

struct alignas(16) BF16x8 {
    __hip_bfloat16 v[8];
};

union GemmSharedStorage {
    struct {
        alignas(16) uint64_t sA[128][8];
        alignas(16) uint64_t sB[128][8];
    } main;
    alignas(16) BF16x8 epilogue[8][16][8]; // 8 waves x 16 rows x 64 bf16 (2 KiB/wave = 16 KiB)
};

__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void wave_lds_fence_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ ulong2 load_row16_safe(
    const int8_t* __restrict__ base,
    int32_t row,
    int32_t col,
    int32_t max_rows,
    int32_t K)
{
    if (row >= max_rows || col >= K) {
        return ulong2{0ULL, 0ULL};
    }
    const int8_t* ptr = base + static_cast<int64_t>(row) * K + col;
    if (col + 16 <= K && ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL)) {
        return *reinterpret_cast<const ulong2*>(ptr);
    }
    const int32_t rem = K - col;
    const int32_t cnt = rem < 16 ? rem : 16;
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        if (i < cnt) {
            lo |= static_cast<uint64_t>(static_cast<uint8_t>(ptr[i])) << (i * 8);
        }
        if (i + 8 < cnt) {
            hi |= static_cast<uint64_t>(static_cast<uint8_t>(ptr[i + 8])) << (i * 8);
        }
    }
    return ulong2{lo, hi};
}

__global__ __launch_bounds__(256)
void repack_weight_i8_tiled_kernel(
    const int8_t* __restrict__ w_rowmajor,
    int8_t* __restrict__ w_tiled,
    int32_t N,
    int32_t K,
    int32_t num_k_tiles)
{
    const int32_t n_blk = static_cast<int32_t>(blockIdx.y);
    const int32_t k_blk = static_cast<int32_t>(blockIdx.x);
    const int64_t tile_base =
        (static_cast<int64_t>(n_blk) * num_k_tiles + k_blk) * (kTileN * kTileK);
    ulong2* __restrict__ dst16 = reinterpret_cast<ulong2*>(w_tiled + tile_base);

    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t lin16 = static_cast<int32_t>(threadIdx.x) + p * 256; // 0..511
        const int32_t r = lin16 >> 2;        // 0..127
        const int32_t c16 = lin16 & 3;       // 0..3
        const int32_t gn = n_blk * kTileN + r;
        const int32_t gk = k_blk * kTileK + c16 * 16;
        dst16[lin16] = load_row16_safe(w_rowmajor, gn, gk, N, K);
    }
}

__device__ __forceinline__ int32_t find_mod_row_gemm(
    const ModSegment* __restrict__ segs,
    int32_t n_segments,
    int32_t row)
{
    if (segs == nullptr || n_segments <= 0) {
        return -1;
    }
    if (n_segments <= 8) {
        for (int32_t i = 0; i < n_segments; ++i) {
            if (row >= segs[i].start && row < segs[i].stop) {
                return segs[i].mod_row;
            }
        }
        return -1;
    }
    int32_t lo = 0, hi = n_segments - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t st = segs[mid].start;
        int32_t sp = segs[mid].stop;
        if (row < st) {
            hi = mid - 1;
        } else if (row >= sp) {
            lo = mid + 1;
        } else {
            return segs[mid].mod_row;
        }
    }
    return -1;
}

// High-bandwidth GEMV path for M <= 8 (e.g., adaln_proj: [3, 2688] x [96768, 2688]^T).
// 8 Wave32s per CTA -> 8 output rows `n` per CTA.
// Stages entire A[M, K] into LDS when M * K <= 24576 bytes (e.g., 3 * 2688 = 8064 B),
// allowing barrier-free streaming of W across K with hardware v_dot4_i32_iu8.
template <bool FUSED_RES = false>
__global__ __launch_bounds__(256)
void gemv_i8_bf16_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    bool a_tiled,
    bool b_tiled,
    GemmFusedGatedResidualDesc res_desc)
{
    constexpr int32_t kMaxSmemBytes = 24576;
    __shared__ alignas(16) int8_t s_a[kMaxSmemBytes];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;

    const int32_t total_a_bytes = M * K;
    const bool use_smem_a = (total_a_bytes <= kMaxSmemBytes) && ((K & 15) == 0);
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;

    if (use_smem_a) {
        const int32_t total_vec16 = total_a_bytes >> 4;
        ulong2* dst_a = reinterpret_cast<ulong2*>(s_a);
        for (int32_t idx16 = tid; idx16 < total_vec16; idx16 += 256) {
            const int32_t byte_off = idx16 << 4;
            const int32_t m = byte_off / K;
            const int32_t k = byte_off - m * K;
            if (a_tiled && ((K & 63) == 0)) {
                const int32_t kb = k >> 6;
                const int32_t ki = k & 63;
                const int64_t off = (static_cast<int64_t>(kb) << 13) + (m << 6) + ki;
                dst_a[idx16] = *reinterpret_cast<const ulong2*>(a_i8 + off);
            } else {
                dst_a[idx16] = *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(m) * K + k);
            }
        }
        lds_barrier_gfx12();
    }

    if (n >= N) return;

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((K & 15) == 0) {
        const int32_t n_blk = n / kTileN;
        const int32_t n_in  = n % kTileN;
        for (int32_t k = lane * 16; k < K; k += 32 * 16) {
            int4 wv;
            if (b_tiled) {
                const int32_t kb = k / kTileK;
                const int32_t ki = k % kTileK;
                const int64_t w_off =
                    (static_cast<int64_t>(n_blk) * num_k_tiles + kb) * (kTileN * kTileK) +
                    n_in * kTileK + ki;
                wv = *reinterpret_cast<const int4*>(b_i8 + w_off);
            } else {
                wv = *reinterpret_cast<const int4*>(b_i8 + static_cast<int64_t>(n) * K + k);
            }

            for (int32_t m = 0; m < M; ++m) {
                int4 av;
                if (use_smem_a) {
                    av = *reinterpret_cast<const int4*>(s_a + m * K + k);
                } else if (a_tiled && (K % kTileK == 0)) {
                    const int32_t kb = k / kTileK;
                    const int32_t ki = k % kTileK;
                    const int64_t a_off = static_cast<int64_t>(kb) * (kTileM * kTileK) + m * kTileK + ki;
                    av = *reinterpret_cast<const int4*>(a_i8 + a_off);
                } else {
                    av = *reinterpret_cast<const int4*>(a_i8 + static_cast<int64_t>(m) * K + k);
                }
                acc[m] = __builtin_amdgcn_sudot4(true, av.x, true, wv.x, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.y, true, wv.y, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.z, true, wv.z, acc[m], false);
                acc[m] = __builtin_amdgcn_sudot4(true, av.w, true, wv.w, acc[m], false);
            }
        }
    } else {
        for (int32_t k = lane; k < K; k += 32) {
            int32_t w_val = static_cast<int32_t>(b_i8[static_cast<int64_t>(n) * K + k]);
            for (int32_t m = 0; m < M; ++m) {
                int32_t a_val = static_cast<int32_t>(a_i8[static_cast<int64_t>(m) * K + k]);
                acc[m] += a_val * w_val;
            }
        }
    }

    const float ws = b_scale[n];
    const float bz = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;

    for (int32_t m = 0; m < M; ++m) {
        int32_t sum = acc[m];
        sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xf, 0xf, true);
        sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xf, 0xf, true);
        uint32_t u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
        u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
        u = static_cast<uint32_t>(sum);
        sum += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
        if (lane == 0) {
            float val = static_cast<float>(sum) * (a_scale[m] * ws) + bz;
            const __hip_bfloat16 d_bf16 = __float2bfloat16(val);
            if constexpr (FUSED_RES) {
                const int32_t mod_row = find_mod_row_gemm(
                    res_desc.segments_dev, res_desc.n_segments, m + res_desc.row_offset);
                if (mod_row >= 0) {
                    const int64_t x_off = static_cast<int64_t>(m) * N + n;
                    const float xv = __bfloat162float(res_desc.x_inout[x_off]);
                    const float dv = __bfloat162float(d_bf16);
                    const float gv = __bfloat162float(
                        res_desc.gate_table[static_cast<int64_t>(mod_row) * N + n]);
                    res_desc.x_inout[x_off] = __float2bfloat16(xv + dv * gv);
                }
            } else {
                out_bf16[static_cast<int64_t>(m) * N + n] = d_bf16;
            }
        }
    }
}

// Store 16 bytes (`val`) for logical (row 0..127, c16 0..3) into LDS with XOR bank-conflict-free swizzle.
__device__ __forceinline__ void smem_store_swizzled16(
    uint64_t (&smem)[128][8],
    int32_t row,
    int32_t c16,
    ulong2 val)
{
    const int32_t phys_c16 = c16 ^ ((row >> 2) & 3);
    const int32_t swap_lo  = (row >> 1) & 1;
    const ulong2 sv = swap_lo ? ulong2{val.y, val.x} : val;
    *reinterpret_cast<ulong2*>(&smem[row][phys_c16 * 2]) = sv;
}

// Native gfx1201 Wave32 WMMA 16x16x16 INT8 GEMM with single-stage 16 KiB LDS + register VMEM prefetch
// Macro-tile: BM=128, BN=128, BK=64. 8 Wave32s (4 in M x 2 in N) -> each wave 32x64 (2x4 WMMAs).
template <bool A_TILED, bool B_TILED, bool K_ALIGNED64, bool FUSED_RES = false>
__global__ __launch_bounds__(256, 4)
void gemm_i8_wmma_128x128x64_kernel(
    const int8_t* __restrict__ a_i8,
    const int8_t* __restrict__ b_i8,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t grid_m,
    int32_t grid_n,
    int32_t num_k_tiles,
    GemmFusedGatedResidualDesc res_desc)
{
    __shared__ GemmSharedStorage sh;

    // Adaptive L3/Infinity-Cache swizzled CTA tile coordinates
    const int32_t group_m = (grid_m >= 32 && grid_n >= 42) ? 32 : 8;
    const int32_t pid = static_cast<int32_t>(blockIdx.x);
    const int32_t num_pid_in_group = group_m * grid_n;
    const int32_t group_id = pid / num_pid_in_group;
    const int32_t first_pid_m = group_id * group_m;
    const int32_t rem_m = grid_m - first_pid_m;
    const int32_t group_size_m = rem_m < group_m ? rem_m : group_m;
    const int32_t pid_in_group = pid - group_id * num_pid_in_group;
    const int32_t pid_m = first_pid_m + (pid_in_group % group_size_m);
    const int32_t pid_n = pid_in_group / group_size_m;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;           // 0..7
    const int32_t lane = tid & 31;              // 0..31
    const int32_t wave_m_base = (wave_id >> 1) * 32; // 0, 32, 64, 96
    const int32_t wave_n_base = (wave_id & 1) * 64;  // 0, 64
    const int32_t half = lane >> 4;             // 0..1
    const int32_t idx16 = lane & 15;            // 0..15

    const int32_t lin0 = tid;
    const int32_t lin1 = tid + 256;
    const int32_t r0 = lin0 >> 2;
    const int32_t r1 = lin1 >> 2;
    const int32_t c0 = lin0 & 3;
    const int32_t c1 = lin1 & 3;

    auto fetch_a = [&](int32_t kt, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (A_TILED && K_ALIGNED64) {
            const int64_t base = (static_cast<int64_t>(pid_m) * num_k_tiles + kt) * 8192;
            const ulong2* p16 = reinterpret_cast<const ulong2*>(a_i8 + base);
            v0 = p16[lin0];
            v1 = p16[lin1];
        } else if constexpr (K_ALIGNED64) {
            const int32_t gm0 = pid_m * 128 + r0;
            const int32_t gm1 = pid_m * 128 + r1;
            const int32_t gk0 = kt * 64 + c0 * 16;
            const int32_t gk1 = kt * 64 + c1 * 16;
            v0 = (gm0 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm0) * K + gk0)
                           : ulong2{0ULL, 0ULL};
            v1 = (gm1 < M) ? *reinterpret_cast<const ulong2*>(a_i8 + static_cast<int64_t>(gm1) * K + gk1)
                           : ulong2{0ULL, 0ULL};
        } else {
            v0 = load_row16_safe(a_i8, pid_m * 128 + r0, kt * 64 + c0 * 16, M, K);
            v1 = load_row16_safe(a_i8, pid_m * 128 + r1, kt * 64 + c1 * 16, M, K);
        }
    };

    auto fetch_b = [&](int32_t kt, ulong2& v0, ulong2& v1) __attribute__((always_inline)) {
        if constexpr (B_TILED) {
            const int64_t base = (static_cast<int64_t>(pid_n) * num_k_tiles + kt) * 8192;
            const ulong2* p16 = reinterpret_cast<const ulong2*>(b_i8 + base);
            v0 = p16[lin0];
            v1 = p16[lin1];
        } else if constexpr (K_ALIGNED64) {
            const int32_t gn0 = pid_n * 128 + r0;
            const int32_t gn1 = pid_n * 128 + r1;
            const int32_t gk0 = kt * 64 + c0 * 16;
            const int32_t gk1 = kt * 64 + c1 * 16;
            v0 = (gn0 < N) ? *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gn0) * K + gk0)
                           : ulong2{0ULL, 0ULL};
            v1 = (gn1 < N) ? *reinterpret_cast<const ulong2*>(b_i8 + static_cast<int64_t>(gn1) * K + gk1)
                           : ulong2{0ULL, 0ULL};
        } else {
            v0 = load_row16_safe(b_i8, pid_n * 128 + r0, kt * 64 + c0 * 16, N, K);
            v1 = load_row16_safe(b_i8, pid_n * 128 + r1, kt * 64 + c1 * 16, N, K);
        }
    };

    i32x8 acc[2][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // Prologue: load kt = 0 into 16 KiB LDS
    {
        ulong2 a0, a1, b0, b1;
        fetch_a(0, a0, a1);
        fetch_b(0, b0, b1);
        smem_store_swizzled16(sh.main.sA, r0, c0, a0);
        smem_store_swizzled16(sh.main.sA, r1, c1, a1);
        smem_store_swizzled16(sh.main.sB, r0, c0, b0);
        smem_store_swizzled16(sh.main.sB, r1, c1, b1);
    }
    lds_barrier_gfx12();

    const int32_t rA0 = wave_m_base + 0 + idx16;
    const int32_t rA1 = wave_m_base + 16 + idx16;
    const int32_t swA0 = (rA0 >> 1) & 7;
    const int32_t swA1 = (rA1 >> 1) & 7;

    const int32_t rB0 = wave_n_base + 0 + idx16;
    const int32_t rB1 = wave_n_base + 16 + idx16;
    const int32_t rB2 = wave_n_base + 32 + idx16;
    const int32_t rB3 = wave_n_base + 48 + idx16;
    const int32_t swB0 = (rB0 >> 1) & 7;
    const int32_t swB1 = (rB1 >> 1) & 7;
    const int32_t swB2 = (rB2 >> 1) & 7;
    const int32_t swB3 = (rB3 >> 1) & 7;

    for (int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const bool has_next = (kt + 1 < num_k_tiles);
        const int32_t next_kt = has_next ? (kt + 1) : kt;
        ulong2 ga0, ga1, gb0, gb1;
        fetch_a(next_kt, ga0, ga1);
        fetch_b(next_kt, gb0, gb1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int32_t base_chunk = kk * 2 + half;
            i32x2 af0 = *reinterpret_cast<const i32x2*>(&sh.main.sA[rA0][base_chunk ^ swA0]);
            i32x2 af1 = *reinterpret_cast<const i32x2*>(&sh.main.sA[rA1][base_chunk ^ swA1]);
            i32x2 bf0 = *reinterpret_cast<const i32x2*>(&sh.main.sB[rB0][base_chunk ^ swB0]);
            i32x2 bf1 = *reinterpret_cast<const i32x2*>(&sh.main.sB[rB1][base_chunk ^ swB1]);
            i32x2 bf2 = *reinterpret_cast<const i32x2*>(&sh.main.sB[rB2][base_chunk ^ swB2]);
            i32x2 bf3 = *reinterpret_cast<const i32x2*>(&sh.main.sB[rB3][base_chunk ^ swB3]);

            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf1, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf2, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf3, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf2, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf3, acc[1][3], false);
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("" : "+v"(ga0.x), "+v"(ga0.y), "+v"(ga1.x), "+v"(ga1.y),
                          "+v"(gb0.x), "+v"(gb0.y), "+v"(gb1.x), "+v"(gb1.y));

        if (has_next) {
            lds_barrier_gfx12();
            smem_store_swizzled16(sh.main.sA, r0, c0, ga0);
            smem_store_swizzled16(sh.main.sA, r1, c1, ga1);
            smem_store_swizzled16(sh.main.sB, r0, c0, gb0);
            smem_store_swizzled16(sh.main.sB, r1, c1, gb1);
            lds_barrier_gfx12();
        }
    }

    // Ensure all waves finish reading sA/sB before reusing LDS for wave-private BF16x8 epilogue.
    lds_barrier_gfx12();

    // Hoist per-row a_scale[2][8] and per-column b_scale[4] / bias[4] once per wave.
    float as[2][8];
    if (pid_m * 128 + 128 <= M) {
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int32_t m_base = pid_m * 128 + wave_m_base + wm * 16 + half * 8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                as[wm][r] = a_scale[m_base + r];
            }
        }
    } else {
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int32_t m_base = pid_m * 128 + wave_m_base + wm * 16 + half * 8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t gm = m_base + r;
                as[wm][r] = (gm < M) ? a_scale[gm] : 0.0f;
            }
        }
    }

    float bs[4];
    float bz[4];
    if (pid_n * 128 + 128 <= N) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const int32_t gn = pid_n * 128 + wave_n_base + wn * 16 + idx16;
            bs[wn] = b_scale[gn];
            bz[wn] = (bias != nullptr) ? __bfloat162float(bias[gn]) : 0.0f;
        }
    } else {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const int32_t gn = pid_n * 128 + wave_n_base + wn * 16 + idx16;
            if (gn < N) {
                bs[wn] = b_scale[gn];
                bz[wn] = (bias != nullptr) ? __bfloat162float(bias[gn]) : 0.0f;
            } else {
                bs[wn] = 0.0f;
                bz[wn] = 0.0f;
            }
        }
    }

    // Wave-private 2 KiB LDS-staged coalesced BF16x8 (global_store_b128) epilogue.
    BF16x8 (&wave_lds)[16][8] = sh.epilogue[wave_id];
    const int32_t base_vec8 = (idx16 >> 3) ^ (half << 2);
    const int32_t elem_in_vec8 = idx16 & 7;
    const int32_t read_r_off = lane >> 3;   // 0..3
    const int32_t read_c_vec8 = lane & 7;   // 0..7
    const bool fast_vec8_store = [&]() __attribute__((always_inline)) {
        if constexpr (FUSED_RES) {
            return (pid_n * 128 + 128 <= N) &&
                   ((N & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(res_desc.x_inout) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(res_desc.gate_table) & 15ULL) == 0ULL);
        } else {
            return (pid_n * 128 + 128 <= N) &&
                   ((N & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out_bf16) & 15ULL) == 0ULL);
        }
    }();

    int32_t cached_mod_row = -2;
    float gv[8];

    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const float w_scale = bs[wn];
            const float w_bias = bz[wn];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float scale_prod = as[wm][r] * w_scale;
                const float val = static_cast<float>(acc[wm][wn][r]) * scale_prod + w_bias;
                const int32_t phys_vec8 = base_vec8 ^ ((wn * 2) ^ r);
                wave_lds[half * 8 + r][phys_vec8].v[elem_in_vec8] = __float2bfloat16(val);
            }
        }
        wave_lds_fence_gfx12();

        const int32_t tile_m_base = pid_m * 128 + wave_m_base + wm * 16;
        const int32_t tile_n_base = pid_n * 128 + wave_n_base;
        const int32_t gn_base = tile_n_base + read_c_vec8 * 8;
        if constexpr (FUSED_RES) {
            if (fast_vec8_store) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M) {
                        const int32_t mod_row = find_mod_row_gemm(
                            res_desc.segments_dev, res_desc.n_segments, gm + res_desc.row_offset);
                        if (mod_row >= 0) {
                            if (mod_row != cached_mod_row) {
                                const BF16x8 pg = *reinterpret_cast<const BF16x8*>(
                                    res_desc.gate_table + static_cast<int64_t>(mod_row) * N + gn_base);
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    gv[i] = __bfloat162float(pg.v[i]);
                                }
                                cached_mod_row = mod_row;
                            }
                            const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                            const BF16x8 pak = wave_lds[row16][read_c_vec8 ^ sw];
                            __hip_bfloat16* x_ptr = res_desc.x_inout + static_cast<int64_t>(gm) * N + gn_base;
                            const BF16x8 px = *reinterpret_cast<const BF16x8*>(x_ptr);
                            BF16x8 po;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float xv = __bfloat162float(px.v[i]);
                                const float dv = __bfloat162float(pak.v[i]);
                                po.v[i] = __float2bfloat16(xv + dv * gv[i]);
                            }
                            *reinterpret_cast<BF16x8*>(x_ptr) = po;
                        }
                    }
                }
            } else {
                #pragma nounroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M && gn_base < N) {
                        const int32_t mod_row = find_mod_row_gemm(
                            res_desc.segments_dev, res_desc.n_segments, gm + res_desc.row_offset);
                        if (mod_row >= 0) {
                            const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                            const BF16x8 pak = wave_lds[row16][read_c_vec8 ^ sw];
                            __hip_bfloat16* x_ptr = res_desc.x_inout + static_cast<int64_t>(gm) * N + gn_base;
                            const __hip_bfloat16* g_ptr = res_desc.gate_table + static_cast<int64_t>(mod_row) * N + gn_base;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if (gn_base + i < N) {
                                    const float xv = __bfloat162float(x_ptr[i]);
                                    const float dv = __bfloat162float(pak.v[i]);
                                    const float g  = __bfloat162float(g_ptr[i]);
                                    x_ptr[i] = __float2bfloat16(xv + dv * g);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (fast_vec8_store) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M) {
                        const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                        const BF16x8 pak = wave_lds[row16][read_c_vec8 ^ sw];
                        *reinterpret_cast<BF16x8*>(
                            out_bf16 + static_cast<int64_t>(gm) * N + gn_base) = pak;
                    }
                }
            } else {
                #pragma nounroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t row16 = p * 4 + read_r_off;
                    const int32_t gm = tile_m_base + row16;
                    if (gm < M && gn_base < N) {
                        const int32_t sw = (row16 & 7) ^ ((row16 & 8) >> 1);
                        const BF16x8 pak = wave_lds[row16][read_c_vec8 ^ sw];
                        __hip_bfloat16* dst = out_bf16 + static_cast<int64_t>(gm) * N + gn_base;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (gn_base + i < N) {
                                dst[i] = pak.v[i];
                            }
                        }
                    }
                }
            }
        }
        if (wm == 0) {
            wave_lds_fence_gfx12();
        }
    }
}

} // namespace

size_t tiled_weight_i8_bytes(int32_t N, int32_t K) {
    if (N <= 0 || K <= 0) return 0;
    const size_t n_pad = static_cast<size_t>(((N + kTileN - 1) / kTileN) * kTileN);
    const size_t k_pad = static_cast<size_t>(((K + kTileK - 1) / kTileK) * kTileK);
    return n_pad * k_pad;
}

int32_t tiled_a_padded_rows(int32_t M) {
    if (M <= 0) return 0;
    return ((M + kTileM - 1) / kTileM) * kTileM;
}

void launch_repack_weight_i8_tiled(
    const int8_t* w_rowmajor,
    int8_t* w_tiled,
    int32_t N, int32_t K, hipStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const int32_t num_n_tiles = (N + kTileN - 1) / kTileN;
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;
    dim3 grid(static_cast<uint32_t>(num_k_tiles), static_cast<uint32_t>(num_n_tiles), 1);
    hipLaunchKernelGGL(
        repack_weight_i8_tiled_kernel,
        grid, dim3(256), 0, stream,
        w_rowmajor, w_tiled, N, K, num_k_tiles);
}

void launch_gemm_i8_bf16(
    const int8_t* a_i8,
    const QuantWeightView& w,
    const float* a_scale_f32,
    __hip_bfloat16* out_bf16,
    int32_t M, bool a_tiled, hipStream_t stream,
    const GemmFusedGatedResidualDesc* fused_res)
{
    if (M <= 0 || w.N <= 0 || w.K <= 0) return;

    const bool use_fused_res = (fused_res != nullptr && fused_res->x_inout != nullptr);
    GemmFusedGatedResidualDesc res_desc{};
    if (use_fused_res) {
        if (fused_res->gate_table == nullptr ||
            fused_res->segments_dev == nullptr ||
            fused_res->n_segments <= 0) {
            return;
        }
        res_desc = *fused_res;
    } else if (out_bf16 == nullptr) {
        return;
    }

    const bool can_use_gemv =
        (M <= 8) &&
        !((a_tiled || w.weight_tiled) && (((w.K & 15) != 0) || (a_tiled && ((w.K & 63) != 0))));
    if (can_use_gemv) {
        const uint32_t blocks = static_cast<uint32_t>((w.N + 7) / 8);
        if (use_fused_res) {
            hipLaunchKernelGGL(
                (gemv_i8_bf16_kernel<true>),
                dim3(blocks), dim3(256), 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16,
                M, w.N, w.K, a_tiled, w.weight_tiled, res_desc);
        } else {
            hipLaunchKernelGGL(
                (gemv_i8_bf16_kernel<false>),
                dim3(blocks), dim3(256), 0, stream,
                a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16,
                M, w.N, w.K, a_tiled, w.weight_tiled, res_desc);
        }
        return;
    }

    const int32_t grid_m = (M + kTileM - 1) / kTileM;
    const int32_t grid_n = (w.N + kTileN - 1) / kTileN;
    const int32_t num_k_tiles = (w.K + kTileK - 1) / kTileK;
    const dim3 grid(static_cast<uint32_t>(grid_m * grid_n));
    const dim3 block(256);
    const bool k_aligned64 = ((w.K & 63) == 0);

    auto dispatch_wmma = [&]<bool FUSED>() {
        if (k_aligned64) {
            if (a_tiled && w.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<true, true, true, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            } else if (!a_tiled && w.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<false, true, true, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            } else if (a_tiled && !w.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<true, false, true, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            } else {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<false, false, true, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            }
        } else {
            if (w.weight_tiled) {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<false, true, false, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            } else {
                hipLaunchKernelGGL((gemm_i8_wmma_128x128x64_kernel<false, false, false, FUSED>), grid, block, 0, stream,
                    a_i8, w.qdata, a_scale_f32, w.scale, w.bias, out_bf16, M, w.N, w.K, grid_m, grid_n, num_k_tiles, res_desc);
            }
        }
    };

    if (use_fused_res) {
        dispatch_wmma.template operator()<true>();
    } else {
        dispatch_wmma.template operator()<false>();
    }
}

} // namespace r9700::kernels
