#include "models/h3/h3_lora_fold.hpp"

namespace r9700::models::h3 {

namespace {

constexpr int32_t kTileN = 128;
constexpr int32_t kTileK = 64;

struct alignas(8) I8x8 {
    int8_t v[8];
};

__device__ __forceinline__ void hadamard4_inplace(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3;
    x1 = s - 2.0f * a2;
    x2 = s - 2.0f * a1;
    x3 = s - 2.0f * a0;
}

__device__ __forceinline__ float lane_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float lane_xor4(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}
__device__ __forceinline__ float lane_xor6(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x10325476u, 0x98badcfeu, false, true));
}
__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}
__device__ __forceinline__ float lane_xor24(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, lane_xor1(v));
    v = fmaxf(v, lane_xor2(v));
    v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v));
    v = fmaxf(v, lane_xor16(v));
    return v;
}

__device__ __forceinline__ float block256_max(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_max(v);
    if (lane == 0) s_red[wave_id] = v;
    __syncthreads();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv = fmaxf(wv, lane_xor1(wv));
    wv = fmaxf(wv, lane_xor2(wv));
    wv = fmaxf(wv, lane_xor4(wv));
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

// Symmetric orthogonal Regular Hadamard (H == H^T == H^-1) in Wave32 registers via DPP + permlane.
// Zero LDS, zero barriers, zero ds_bpermute.
__device__ __forceinline__ void wave32_convrot_256(float (&x)[8], int32_t group_size) {
    if (group_size != 64 && group_size != 256) {
        return;
    }

    hadamard4_inplace(x[0], x[1], x[2], x[3]);
    hadamard4_inplace(x[4], x[5], x[6], x[7]);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r];
        float hi = x[r + 4];
        float opp_lo = lane_xor1(lo);
        float opp_hi = lane_xor1(hi);
        float s = (lo + hi) + (opp_lo + opp_hi);
        x[r]     = s - 2.0f * opp_hi;
        x[r + 4] = s - 2.0f * opp_lo;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i];
        float s = v + lane_xor2(v);
        s += lane_xor4(s);
        float u_opp = lane_xor6(v);
        float out = s - 2.0f * u_opp;
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }

    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i];
            float s = v + lane_xor8(v);
            s += lane_xor16(s);
            float u_opp = lane_xor24(v);
            x[i] = (s - 2.0f * u_opp) * 0.0625f;
        }
    }
}

__device__ __forceinline__ int64_t btiled_offset(
    int32_t row,
    int32_t col,
    int32_t num_k_tiles)
{
    const int32_t n_blk = row / kTileN;
    const int32_t n_in  = row % kTileN;
    const int32_t k_blk = col / kTileK;
    const int32_t k_in  = col % kTileK;
    return (static_cast<int64_t>(n_blk) * num_k_tiles + k_blk) * (kTileN * kTileK) +
           n_in * kTileK + k_in;
}

// 8 Wave32s per CTA -> 8 groups of 256 elements.
// Dequantizes INT8 (from B-tiled or row-major) * scale[row] and applies inverse Regular Hadamard -> FP32.
__global__ __launch_bounds__(256)
void dequant_inv_convrot_to_f32_kernel(
    const int8_t* __restrict__ qdata,
    const float* __restrict__ scale,
    float* __restrict__ out_w_f32,
    int32_t N,
    int32_t K,
    int32_t num_groups_per_row,
    int32_t num_k_tiles,
    int32_t group_size,
    bool src_btiled)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int64_t global_group = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    const int64_t total_groups = static_cast<int64_t>(N) * num_groups_per_row;
    if (global_group >= total_groups) return;

    const int32_t row = static_cast<int32_t>(global_group / num_groups_per_row);
    const int32_t grp = static_cast<int32_t>(global_group - static_cast<int64_t>(row) * num_groups_per_row);
    const int32_t col = grp * 256 + lane * 8;

    float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 8 <= K) {
        I8x8 qpack;
        if (src_btiled) {
            qpack = *reinterpret_cast<const I8x8*>(qdata + btiled_offset(row, col, num_k_tiles));
        } else {
            qpack = *reinterpret_cast<const I8x8*>(qdata + static_cast<int64_t>(row) * K + col);
        }
        const float sc = scale[row];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = static_cast<float>(qpack.v[i]) * sc;
        }
    }

    wave32_convrot_256(x, group_size);

    if (col + 8 <= K) {
        float* dst = out_w_f32 + static_cast<int64_t>(row) * K + col;
        *reinterpret_cast<float4*>(dst)     = make_float4(x[0], x[1], x[2], x[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(x[4], x[5], x[6], x[7]);
    }
}

// Stateless 4-round SplitMix64 counter-based uniform PRNG in [0, 1) for unbiased
// stochastic rounding during INT8 ConvRot LoRA requantization (0 LDS, 0 spills).
__device__ __forceinline__ float sr_uniform_01(uint32_t sr_seed, uint32_t row, uint32_t col) {
    uint64_t x = (static_cast<uint64_t>(sr_seed) << 32) ^ static_cast<uint64_t>(sr_seed);
    x ^= static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL;
    x ^= static_cast<uint64_t>(col) * 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

// 1 CTA (256 threads = 8 Wave32s) per output row `row` in [0, N_pad).
// Pass 1: Forward Regular Hadamard (G=256/64) on w_f32[row, :], write rotated FP32 to w_f32[row, :] (L2/MALL),
//         reduce exact per-row absmax -> new_scale = max(absmax / 127.0f, 1e-30f).
// Pass 2: Quantize (unbiased stochastic rounding when sr_seed != 0, else rintf) -> [-128, 127]
//         and write directly into B-tiled layout (+ optional rowmajor).
__global__ __launch_bounds__(256)
void convrot_requant_pack_btiled_kernel(
    float* __restrict__ w_f32_scratch,
    int8_t* __restrict__ out_btiled_i8,
    float* __restrict__ out_scale_f32,
    int8_t* __restrict__ out_rowmajor_i8_opt,
    int32_t N,
    int32_t K,
    int32_t K_pad,
    int32_t num_k_tiles,
    int32_t group_size,
    uint32_t sr_seed)
{
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    // Zero-fill padding rows in B-tiled buffer if N is not a multiple of kTileN (128)
    if (row >= N) {
        I8x8 z{};
        for (int32_t col = tid * 8; col < K_pad; col += 2048) {
            *reinterpret_cast<I8x8*>(out_btiled_i8 + btiled_offset(row, col, num_k_tiles)) = z;
        }
        return;
    }

    float* row_f32 = w_f32_scratch + static_cast<int64_t>(row) * K;
    float local_max = 0.0f;

    for (int32_t wave_col = wave_id * 256; wave_col < K; wave_col += 2048) {
        const int32_t col = wave_col + lane * 8;
        float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (col + 8 <= K) {
            const float4 v0 = *reinterpret_cast<const float4*>(row_f32 + col);
            const float4 v1 = *reinterpret_cast<const float4*>(row_f32 + col + 4);
            x[0] = v0.x; x[1] = v0.y; x[2] = v0.z; x[3] = v0.w;
            x[4] = v1.x; x[5] = v1.y; x[6] = v1.z; x[7] = v1.w;
        }

        wave32_convrot_256(x, group_size);

        if (col + 8 <= K) {
            *reinterpret_cast<float4*>(row_f32 + col)     = make_float4(x[0], x[1], x[2], x[3]);
            *reinterpret_cast<float4*>(row_f32 + col + 4) = make_float4(x[4], x[5], x[6], x[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                local_max = fmaxf(local_max, fabsf(x[i]));
            }
        }
    }

    const float row_max = block256_max(local_max, s_red_max, wave_id, lane);
    const float row_scale = fmaxf(row_max / 127.0f, 1e-30f);
    if (tid == 0) {
        out_scale_f32[row] = row_scale;
    }

    for (int32_t col = tid * 8; col < K_pad; col += 2048) {
        I8x8 qpack{};
        if (col + 8 <= K) {
            const float4 v0 = *reinterpret_cast<const float4*>(row_f32 + col);
            const float4 v1 = *reinterpret_cast<const float4*>(row_f32 + col + 4);
            const float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = vals[i] / row_scale;
                float q;
                if (sr_seed != 0u) {
                    const float lo = floorf(y);
                    const float u = sr_uniform_01(sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(col + i));
                    q = lo + (u < (y - lo) ? 1.0f : 0.0f);
                } else {
                    q = rintf(y);
                }
                q = fminf(fmaxf(q, -128.0f), 127.0f);
                qpack.v[i] = static_cast<int8_t>(static_cast<int32_t>(q));
            }
            if (out_rowmajor_i8_opt != nullptr) {
                *reinterpret_cast<I8x8*>(out_rowmajor_i8_opt + static_cast<int64_t>(row) * K + col) = qpack;
            }
        }
        *reinterpret_cast<I8x8*>(out_btiled_i8 + btiled_offset(row, col, num_k_tiles)) = qpack;
    }
}

__global__ __launch_bounds__(256)
void unpack_btiled_i8_to_rowmajor_kernel(
    const int8_t* __restrict__ btiled_i8,
    int8_t* __restrict__ out_rowmajor_i8,
    int32_t N,
    int32_t K,
    int32_t num_k_tiles)
{
    const int64_t total_vec8 = (static_cast<int64_t>(N) * K) >> 3;
    const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx8 >= total_vec8) return;
    const int64_t elem = idx8 << 3;
    const int32_t row = static_cast<int32_t>(elem / K);
    const int32_t col = static_cast<int32_t>(elem - static_cast<int64_t>(row) * K);
    const I8x8 pack = *reinterpret_cast<const I8x8*>(btiled_i8 + btiled_offset(row, col, num_k_tiles));
    *reinterpret_cast<I8x8*>(out_rowmajor_i8 + elem) = pack;
}

__global__ __launch_bounds__(256)
void f32_add_to_bf16_inplace_kernel(
    __hip_bfloat16* __restrict__ dst_bf16,
    const float* __restrict__ delta_f32,
    int64_t n)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(dst_bf16[idx]) + delta_f32[idx];
        dst_bf16[idx] = __float2bfloat16(v);
    }
}

} // namespace

void launch_dequant_inv_convrot_to_f32(
    const int8_t* qdata,
    const float* scale,
    float* out_w_f32,
    int32_t N,
    int32_t K,
    int32_t group_size,
    bool src_btiled,
    hipStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    const int32_t num_groups_per_row = (K + 255) / 256;
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;
    const int64_t total_groups = static_cast<int64_t>(N) * num_groups_per_row;
    const uint32_t blocks = static_cast<uint32_t>((total_groups + 7) / 8);
    dequant_inv_convrot_to_f32_kernel<<<blocks, 256, 0, stream>>>(
        qdata, scale, out_w_f32, N, K, num_groups_per_row, num_k_tiles, group_size, src_btiled);
}

void launch_convrot_requant_pack_btiled(
    float* w_f32_scratch,
    int8_t* out_btiled_i8,
    float* out_scale_f32,
    int8_t* out_rowmajor_i8_opt,
    int32_t N,
    int32_t K,
    int32_t group_size,
    hipStream_t stream,
    uint32_t sr_seed)
{
    if (N <= 0 || K <= 0) return;
    const int32_t N_pad = ((N + kTileN - 1) / kTileN) * kTileN;
    const int32_t K_pad = ((K + kTileK - 1) / kTileK) * kTileK;
    const int32_t num_k_tiles = K_pad / kTileK;
    convrot_requant_pack_btiled_kernel<<<static_cast<uint32_t>(N_pad), 256, 0, stream>>>(
        w_f32_scratch, out_btiled_i8, out_scale_f32, out_rowmajor_i8_opt,
        N, K, K_pad, num_k_tiles, group_size, sr_seed);
}

void launch_unpack_btiled_i8_to_rowmajor(
    const int8_t* btiled_i8,
    int8_t* out_rowmajor_i8,
    int32_t N,
    int32_t K,
    hipStream_t stream)
{
    const int64_t total_vec8 = (static_cast<int64_t>(N) * K) >> 3;
    if (total_vec8 <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total_vec8 + 255) / 256);
    const int32_t num_k_tiles = (K + kTileK - 1) / kTileK;
    unpack_btiled_i8_to_rowmajor_kernel<<<blocks, 256, 0, stream>>>(
        btiled_i8, out_rowmajor_i8, N, K, num_k_tiles);
}

void launch_f32_add_to_bf16_inplace(
    __hip_bfloat16* dst_bf16,
    const float* delta_f32,
    int64_t n,
    hipStream_t stream)
{
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    f32_add_to_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(dst_bf16, delta_f32, n);
}

} // namespace r9700::models::h3
