#include "codecs/video_vae/video_vae.hpp"

namespace r9700::video_vae::kernels {
namespace {

using s16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
struct alignas(8)  BF16x4 { __hip_bfloat16 v[4]; };
struct alignas(16) BF16x8 { __hip_bfloat16 v[8]; };
struct alignas(8)  I8x8   { int8_t v[8]; };

constexpr int32_t kTileM = 128;
constexpr int32_t kTileK = 64;
constexpr float kLog2E = 1.44269504088896340736f;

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
__device__ __forceinline__ float swap_half_wave32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v); v += lane_xor2(v); v += lane_xor4(v); v += lane_xor8(v); v += lane_xor16(v);
    return v;
}
__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, lane_xor1(v)); v = fmaxf(v, lane_xor2(v)); v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v)); v = fmaxf(v, lane_xor16(v));
    return v;
}
__device__ __forceinline__ void hadamard4_inplace(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3, s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3; x1 = s - 2.0f * a2; x2 = s - 2.0f * a1; x3 = s - 2.0f * a0;
}
__device__ __forceinline__ void wave32_convrot_256(float (&x)[8], int32_t group_size) {
    if (group_size != 64 && group_size != 256) return;
    hadamard4_inplace(x[0], x[1], x[2], x[3]);
    hadamard4_inplace(x[4], x[5], x[6], x[7]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r], hi = x[r + 4], olo = lane_xor1(lo), ohi = lane_xor1(hi);
        float s = (lo + hi) + (olo + ohi);
        x[r] = s - 2.0f * ohi; x[r + 4] = s - 2.0f * olo;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i], s = v + lane_xor2(v);
        s += lane_xor4(s);
        float out = s - 2.0f * lane_xor6(v);
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i], s = v + lane_xor8(v);
            s += lane_xor16(s);
            x[i] = (s - 2.0f * lane_xor24(v)) * 0.0625f;
        }
    }
}
__device__ __forceinline__ void store_q_vec8(
    int8_t* __restrict__ out_q_i8, int32_t row, int32_t col, int32_t K, bool tiled_a, const I8x8& pack)
{
    if (tiled_a && (K % kTileK == 0)) {
        const int64_t tile_base = (static_cast<int64_t>(row / kTileM) * (K / kTileK) + (col / kTileK)) * (kTileM * kTileK);
        *reinterpret_cast<I8x8*>(out_q_i8 + tile_base + (row % kTileM) * kTileK + (col % kTileK)) = pack;
    } else {
        *reinterpret_cast<I8x8*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = pack;
    }
}

__global__ __launch_bounds__(256)
void k_vit3d_rmsnorm_convrot_quant_i8(
    __hip_bfloat16* __restrict__ x_inout, const __hip_bfloat16* __restrict__ res_delta,
    const __hip_bfloat16* __restrict__ res_scale, const __hip_bfloat16* __restrict__ norm_w,
    int8_t* __restrict__ out_q_i8, float* __restrict__ out_scale_f32,
    int32_t M, int32_t D, int32_t group_size, float eps, bool tiled_a)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, col = tid * 8;
    if (row >= M) {
        if (col + 8 <= D) { I8x8 z{}; store_q_vec8(out_q_i8, row, col, D, tiled_a, z); }
        return;
    }
    float regs[8] = {0, 0, 0, 0, 0, 0, 0, 0}, sum_sq = 0.0f;
    const int64_t off = static_cast<int64_t>(row) * D + col;
    if (col < D) {
        BF16x8 px = *reinterpret_cast<const BF16x8*>(x_inout + off);
        if (res_delta != nullptr) {
            BF16x8 pd = *reinterpret_cast<const BF16x8*>(res_delta + off);
            BF16x8 ps = res_scale ? *reinterpret_cast<const BF16x8*>(res_scale + col) : BF16x8{};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sc = res_scale ? __bfloat162float(ps.v[i]) : 1.0f;
                __hip_bfloat16 xn = __float2bfloat16(fmaf(__bfloat162float(pd.v[i]), sc, __bfloat162float(px.v[i])));
                px.v[i] = xn;
                float v = __bfloat162float(xn);
                regs[i] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
            *reinterpret_cast<BF16x8*>(x_inout + off) = px;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(px.v[i]);
                regs[i] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
    }
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_red[wave_id] = sum_sq;
    __syncthreads();
    float wsq = (lane < 8) ? s_red[lane] : 0.0f;
    wsq += lane_xor1(wsq); wsq += lane_xor2(wsq); wsq += lane_xor4(wsq);
    float rstd = rsqrtf(__builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wsq))) / static_cast<float>(D) + eps);
    if (col < D) {
        if (norm_w != nullptr) {
            BF16x8 pw = *reinterpret_cast<const BF16x8*>(norm_w + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[i] = (regs[i] * rstd) * __bfloat162float(pw.v[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[i] *= rstd;
        }
    }
    if (wave_id * 256 < D) wave32_convrot_256(regs, group_size);
    float lmax = 0.0f;
    if (col < D) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(regs[i]));
    }
    lmax = wave32_max(lmax);
    __syncthreads();
    if (lane == 0) s_red[wave_id] = lmax;
    __syncthreads();
    float wmx = (lane < 8) ? s_red[lane] : 0.0f;
    wmx = fmaxf(wmx, lane_xor1(wmx)); wmx = fmaxf(wmx, lane_xor2(wmx)); wmx = fmaxf(wmx, lane_xor4(wmx));
    float row_scale = fmaxf(__builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wmx))) / 127.0f, 1e-30f);
    if (tid == 0) out_scale_f32[row] = row_scale;
    if (col < D) {
        I8x8 qpack;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qpack.v[i] = static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(regs[i] / row_scale), -127.0f), 127.0f)));
        }
        store_q_vec8(out_q_i8, row, col, D, tiled_a, qpack);
    }
}

__global__ __launch_bounds__(256)
void k_scaled_residual_vec8_bf16(
    __hip_bfloat16* __restrict__ residual_inout, const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ scale_vec, int64_t total_vec8, int32_t d_vec8)
{
    int64_t idx8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx8 >= total_vec8) return;
    BF16x8 pr = reinterpret_cast<const BF16x8*>(residual_inout)[idx8];
    BF16x8 pd = reinterpret_cast<const BF16x8*>(delta)[idx8];
    BF16x8 ps = scale_vec ? reinterpret_cast<const BF16x8*>(scale_vec)[idx8 % d_vec8] : BF16x8{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sc = scale_vec ? __bfloat162float(ps.v[i]) : 1.0f;
        pr.v[i] = __float2bfloat16(fmaf(__bfloat162float(pd.v[i]), sc, __bfloat162float(pr.v[i])));
    }
    reinterpret_cast<BF16x8*>(residual_inout)[idx8] = pr;
}

__global__ __launch_bounds__(256)
void k_vit3d_qk_norm_rope_d64_fast_bf16(
    __hip_bfloat16* __restrict__ qkv_bf16, const float* __restrict__ cos_f32, const float* __restrict__ sin_f32,
    int64_t total_pairs, int32_t S, int32_t H, int32_t rot_dim, float eps)
{
    __shared__ float s_qk[8][2][64];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wid = tid >> 5, lane = tid & 31, half = lane >> 4, d_base = (lane & 15) * 4;
    const int32_t half_rot = rot_dim >> 1;
    const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    const bool active = (pair_idx < total_pairs);
    __hip_bfloat16* head_ptr = nullptr;
    int32_t s_idx = 0;
    float v[4] = {0, 0, 0, 0};
    if (active) {
        const int64_t bs = pair_idx / H;
        const int32_t h_idx = static_cast<int32_t>(pair_idx % H);
        s_idx = static_cast<int32_t>(bs % S);
        head_ptr = qkv_bf16 + bs * (static_cast<int64_t>(3) * H * 64) + static_cast<int64_t>(3 * h_idx + half) * 64;
        BF16x4 px = *reinterpret_cast<const BF16x4*>(head_ptr + d_base);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = __bfloat162float(px.v[i]); sq = fmaf(v[i], v[i], sq); }
        sq += lane_xor1(sq); sq += lane_xor2(sq); sq += lane_xor4(sq); sq += lane_xor8(sq);
        float rstd = rsqrtf(sq * (1.0f / 64.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rstd;
        if (d_base < rot_dim) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_qk[wid][half][d_base + i] = v[i];
        }
    }
    __syncthreads();
    if (active) {
        const float* cos_row = cos_f32 + static_cast<int64_t>(s_idx) * half_rot;
        const float* sin_row = sin_f32 + static_cast<int64_t>(s_idx) * half_rot;
        if (d_base < rot_dim) {
            const bool first_half = (d_base < half_rot);
            const int32_t p_base = first_half ? d_base : (d_base - half_rot);
            const float4 c4 = *reinterpret_cast<const float4*>(cos_row + p_base);
            const float4 sn4 = *reinterpret_cast<const float4*>(sin_row + p_base);
            const float ca[4] = {c4.x, c4.y, c4.z, c4.w}, sa[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float mate = s_qk[wid][half][(first_half ? (d_base + half_rot) : p_base) + i];
                v[i] = first_half ? (v[i] * ca[i] - mate * sa[i]) : (mate * sa[i] + v[i] * ca[i]);
            }
        }
        BF16x4 out_p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out_p.v[i] = __float2bfloat16(v[i]);
        *reinterpret_cast<BF16x4*>(head_ptr + d_base) = out_p;
    }
}

__device__ __forceinline__ void lds_barrier_gfx12_vae() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__global__ __launch_bounds__(256, 3)
void k_vit3d_flash_attn_d64_wmma_bf16_batched(
    const __hip_bfloat16* __restrict__ qkv_bf16, __hip_bfloat16* __restrict__ out_bf16,
    int32_t S, int32_t H, float scale)
{
    constexpr int32_t kD = 64, kBr = 128, kBc = 64;
    __shared__ alignas(16) s16x8 smem_k[2][kBc][8];
    __shared__ alignas(16) s16x8 smem_vt[2][kD][8];

    const int32_t qb128 = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y), b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx16 = lane & 15;
    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const short* qkv_s16 = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(b) * S * qkv_stride);
    __hip_bfloat16* out_b = out_bf16 + static_cast<int64_t>(b) * S * H * kD;
    const int64_t q_off_h = static_cast<int64_t>(3 * h + 0) * kD;
    const int64_t k_off_h = static_cast<int64_t>(3 * h + 1) * kD;
    const int64_t v_off_h = static_cast<int64_t>(3 * h + 2) * kD;
    const int32_t wave_q_base = qb128 * kBr + wave_id * 16;
    const int32_t qr = wave_q_base + idx16;

    s16x8 q_reg[4];
    f32x8 o_acc[4];
    {
        const int32_t qr_c = (qr < S) ? qr : (S - 1);
        const short* qp = qkv_s16 + static_cast<int64_t>(qr_c) * qkv_stride + q_off_h;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            q_reg[ds] = *reinterpret_cast<const s16x8*>(qp + ds * 16 + half * 8);
            o_acc[ds] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    float m_i = -1e30f, l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    const int32_t r_pair = tid >> 3;   // 0..31
    const int32_t r0 = r_pair * 2;     // 0, 2, ..., 62
    const int32_t r1 = r0 + 1;         // 1, 3, ..., 63
    const int32_t c8 = tid & 7;        // 0..7
    const int32_t load_d = c8 * 8;     // 0, 8, ..., 56
    const int32_t vt_k8 = r_pair >> 2; // 0..7
    const int32_t vt_sub = r_pair & 3; // 0..3
    const int32_t nk_tiles = (S + kBc - 1) / kBc;

    auto load_kv_gmem = [&](int32_t kb_base, s16x8& kv0, s16x8& kv1, s16x8& vv0, s16x8& vv1) {
        const int32_t gk0 = kb_base + r0;
        const int32_t gk1 = kb_base + r1;
        if (kb_base + kBc <= S) {
            const short* rb0 = qkv_s16 + static_cast<int64_t>(gk0) * qkv_stride + load_d;
            const short* rb1 = qkv_s16 + static_cast<int64_t>(gk1) * qkv_stride + load_d;
            kv0 = *reinterpret_cast<const s16x8*>(rb0 + k_off_h);
            vv0 = *reinterpret_cast<const s16x8*>(rb0 + v_off_h);
            kv1 = *reinterpret_cast<const s16x8*>(rb1 + k_off_h);
            vv1 = *reinterpret_cast<const s16x8*>(rb1 + v_off_h);
        } else {
            kv0 = {0, 0, 0, 0, 0, 0, 0, 0}; vv0 = {0, 0, 0, 0, 0, 0, 0, 0};
            kv1 = {0, 0, 0, 0, 0, 0, 0, 0}; vv1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gk0 < S) {
                const short* rb0 = qkv_s16 + static_cast<int64_t>(gk0) * qkv_stride + load_d;
                kv0 = *reinterpret_cast<const s16x8*>(rb0 + k_off_h);
                vv0 = *reinterpret_cast<const s16x8*>(rb0 + v_off_h);
            }
            if (gk1 < S) {
                const short* rb1 = qkv_s16 + static_cast<int64_t>(gk1) * qkv_stride + load_d;
                kv1 = *reinterpret_cast<const s16x8*>(rb1 + k_off_h);
                vv1 = *reinterpret_cast<const s16x8*>(rb1 + v_off_h);
            }
        }
    };

    auto store_kv_lds = [&](int32_t stage, const s16x8& kv0, const s16x8& kv1, const s16x8& vv0, const s16x8& vv1) {
        smem_k[stage][r0][c8 ^ (r0 & 7)] = kv0;
        smem_k[stage][r1][c8 ^ (r1 & 7)] = kv1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t d_row = load_d + j;
            const uint32_t pair_u32 =
                static_cast<uint32_t>(static_cast<uint16_t>(vv0[j])) |
                (static_cast<uint32_t>(static_cast<uint16_t>(vv1[j])) << 16);
            reinterpret_cast<uint32_t*>(&smem_vt[stage][d_row][vt_k8 ^ j ^ c8])[vt_sub] = pair_u32;
        }
    };

    {
        s16x8 kv0, kv1, vv0, vv1;
        load_kv_gmem(0, kv0, kv1, vv0, vv1);
        store_kv_lds(0, kv0, kv1, vv0, vv1);
        lds_barrier_gfx12_vae();
    }

    const int32_t sw_k = idx16 & 7;
    const int32_t sw_vt_base = (idx16 & 7) ^ (idx16 >> 3);

    for (int32_t ti = 0; ti < nk_tiles; ++ti) {
        const int32_t stage = ti & 1;
        const int32_t kb = ti * kBc;

        s16x8 n_kv0, n_kv1, n_vv0, n_vv1;
        if (ti + 1 < nk_tiles) {
            load_kv_gmem(kb + kBc, n_kv0, n_kv1, n_vv0, n_vv1);
        }
        __builtin_amdgcn_sched_barrier(0);

        if (wave_q_base < S) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int32_t ks0 = kp * 2;
                const int32_t k_pair_base = kb + ks0 * 16;
                if (k_pair_base < S) {
                    f32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    f32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int32_t kr_a0 = ks0 * 16 + idx16;
                    const int32_t kr_a1 = kr_a0 + 16;
                    #pragma unroll
                    for (int ds = 0; ds < 4; ++ds) {
                        const int32_t pk = (ds * 2 + half) ^ sw_k;
                        s16x8 a_k0 = smem_k[stage][kr_a0][pk];
                        s16x8 a_k1 = smem_k[stage][kr_a1][pk];
                        s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k0, q_reg[ds], s_acc0);
                        s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k1, q_reg[ds], s_acc1);
                    }
                    const bool full32 = (k_pair_base + 32 <= S);
                    const int32_t k_lane0 = k_pair_base + half * 8;
                    const int32_t k_lane1 = k_lane0 + 16;
                    float m_loc = -1e30f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float sv0 = (full32 || (k_lane0 + r < S)) ? (s_acc0[r] * scale_log2e) : -1e30f;
                        float sv1 = (full32 || (k_lane1 + r < S)) ? (s_acc1[r] * scale_log2e) : -1e30f;
                        s_acc0[r] = sv0;
                        s_acc1[r] = sv1;
                        m_loc = fmaxf(m_loc, fmaxf(sv0, sv1));
                    }
                    float m_sub = fmaxf(m_loc, swap_half_wave32(m_loc));
                    if (m_sub > m_i) {
                        float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                        l_i *= alpha;
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
                        m_i = m_sub;
                    }
                    s16x8 p_bf16_0, p_bf16_1;
                    float p_sum = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float pv0 = (full32 || (k_lane0 + r < S)) ? __builtin_amdgcn_exp2f(s_acc0[r] - m_i) : 0.0f;
                        p_sum += pv0;
                        p_bf16_0[r] = __builtin_bit_cast(short, __float2bfloat16(pv0));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int32_t d_row = dt * 16 + idx16;
                        const int32_t pk_vt0 = (ks0 * 2 + half) ^ (sw_vt_base ^ (dt * 2));
                        s16x8 a_vt0 = smem_vt[stage][d_row][pk_vt0];
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt0, p_bf16_0, o_acc[dt]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float pv1 = (full32 || (k_lane1 + r < S)) ? __builtin_amdgcn_exp2f(s_acc1[r] - m_i) : 0.0f;
                        p_sum += pv1;
                        p_bf16_1[r] = __builtin_bit_cast(short, __float2bfloat16(pv1));
                    }
                    l_i += p_sum + swap_half_wave32(p_sum);
                    if (k_pair_base + 16 < S) {
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            const int32_t d_row = dt * 16 + idx16;
                            const int32_t pk_vt1 = ((ks0 + 1) * 2 + half) ^ (sw_vt_base ^ (dt * 2));
                            s16x8 a_vt1 = smem_vt[stage][d_row][pk_vt1];
                            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt1, p_bf16_1, o_acc[dt]);
                        }
                    }
                }
            }
        }

        if (ti + 1 < nk_tiles) {
            store_kv_lds(stage ^ 1, n_kv0, n_kv1, n_vv0, n_vv1);
        }
        lds_barrier_gfx12_vae();
    }

    if (qr < S) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        short* out_row = reinterpret_cast<short*>(out_b + (static_cast<int64_t>(qr) * H + h) * kD);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            s16x8 ov;
            #pragma unroll
            for (int r = 0; r < 8; ++r) ov[r] = __builtin_bit_cast(short, __float2bfloat16(o_acc[dt][r] * inv_l));
            *reinterpret_cast<s16x8*>(out_row + dt * 16 + half * 8) = ov;
        }
    }
}

__global__ __launch_bounds__(256)
void k_blend_spatial_tiles_rgb_f32(
    const float* __restrict__ tile_rgb, const SpatialTileGpuDesc* __restrict__ descs,
    const float* __restrict__ tile_weights, const float* __restrict__ inv_wsum,
    float* __restrict__ chunk_acc, int32_t b_cur, int32_t clip_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch)
{
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 16, y0 = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t ft = static_cast<int32_t>(blockIdx.z);
    const int32_t x = x0 + static_cast<int32_t>(threadIdx.x & 15), y = y0 + static_cast<int32_t>(threadIdx.x >> 4);
    if (x >= out_w || y >= out_h) return;
    int32_t hits[9], nhit = 0;
    for (int32_t bi = 0; bi < b_cur; ++bi) {
        const SpatialTileGpuDesc d = descs[bi];
        if (y0 >= d.py0 && y0 < d.py0 + py_len && x0 >= d.px0 && x0 < d.px0 + px_len) {
            if (nhit < 9) {
                hits[nhit++] = bi;
            }
        }
    }
    if (nhit == 0 && !first_batch && !last_batch) return;
    const size_t pix_idx = (static_cast<size_t>(ft) * out_h + y) * out_w + x;
    float r = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 0];
    float g = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 1];
    float b = first_batch ? 0.0f : chunk_acc[pix_idx * 3 + 2];
    const size_t one_tile_elems = static_cast<size_t>(clip_frames) * py_len * px_len * 3ULL;
    for (int32_t hi = 0; hi < nhit; ++hi) {
        const int32_t bi = hits[hi];
        const SpatialTileGpuDesc d = descs[bi];
        const int32_t ty = y - d.py0, tx = x - d.px0;
        const float w = tile_weights[static_cast<size_t>(d.w_offset) + static_cast<size_t>(ty) * px_len + tx];
        const float* sp = tile_rgb + static_cast<size_t>(bi) * one_tile_elems + ((static_cast<size_t>(ft) * py_len + ty) * px_len + tx) * 3ULL;
        r = fmaf(sp[0], w, r); g = fmaf(sp[1], w, g); b = fmaf(sp[2], w, b);
    }
    if (last_batch) {
        const float iw = inv_wsum[static_cast<size_t>(y) * out_w + x];
        r *= iw; g *= iw; b *= iw;
    }
    chunk_acc[pix_idx * 3 + 0] = r; chunk_acc[pix_idx * 3 + 1] = g; chunk_acc[pix_idx * 3 + 2] = b;
}

__global__ __launch_bounds__(256)
void k_finalize_chunk_rgb_f32(
    const float* __restrict__ chunk_acc, const float* __restrict__ prev_tail, float* __restrict__ dst_rgb,
    int64_t frame_pixels, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames)
{
    const int32_t k = static_cast<int32_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= emit_frames || p >= frame_pixels) return;
    const int64_t p_off = p * 3;
    const float* cur = chunk_acc + (static_cast<int64_t>(frame_pre_pad + k) * frame_pixels) * 3 + p_off;
    float r = cur[0], g = cur[1], b = cur[2];
    if (k < prev_tail_frames) {
        const float a = static_cast<float>(k + 1) / static_cast<float>(prev_tail_frames + 1), oma = 1.0f - a;
        const float* prv = prev_tail + (static_cast<int64_t>(k) * frame_pixels) * 3 + p_off;
        r = oma * prv[0] + a * r; g = oma * prv[1] + a * g; b = oma * prv[2] + a * b;
    }
    float* dst = dst_rgb + (static_cast<int64_t>(k) * frame_pixels + p) * 3;
    dst[0] = fminf(fmaxf(fmaf(r, 0.229f, 0.485f), 0.0f), 1.0f);
    dst[1] = fminf(fmaxf(fmaf(g, 0.224f, 0.456f), 0.0f), 1.0f);
    dst[2] = fminf(fmaxf(fmaf(b, 0.225f, 0.406f), 0.0f), 1.0f);
}

} // namespace

void launch_vit3d_rmsnorm_convrot_quant_i8(
    __hip_bfloat16* x_inout, const __hip_bfloat16* res_delta, const __hip_bfloat16* res_scale,
    const __hip_bfloat16* norm_w, __hip_bfloat16* fallback_norm_buf, int8_t* out_q_i8, float* out_scale_f32,
    int32_t M, int32_t D, int32_t group_size, float eps, bool tiled_a, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if (D <= 2048 && (D % 8 == 0)) {
        const int32_t grid_rows = tiled_a ? (((M + kTileM - 1) / kTileM) * kTileM) : M;
        hipLaunchKernelGGL(k_vit3d_rmsnorm_convrot_quant_i8, dim3(static_cast<uint32_t>(grid_rows)), dim3(256), 0, stream,
                           x_inout, res_delta, res_scale, norm_w, out_q_i8, out_scale_f32, M, D, group_size, eps, tiled_a);
        return;
    }
    if (res_delta != nullptr) launch_scaled_residual_vec8_bf16(x_inout, res_delta, res_scale, M, D, stream);
    launch_rmsnorm_bf16(x_inout, norm_w, fallback_norm_buf, M, D, eps, stream);
    r9700::kernels::launch_convrot_quant_i8(fallback_norm_buf, out_q_i8, out_scale_f32, M, D, group_size, false, tiled_a, stream);
}

void launch_scaled_residual_vec8_bf16(
    __hip_bfloat16* residual_inout, const __hip_bfloat16* delta, const __hip_bfloat16* scale_vec,
    int32_t M, int32_t D, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    if (D % 8 == 0) {
        const int64_t total_vec8 = (static_cast<int64_t>(M) * D) >> 3;
        hipLaunchKernelGGL(k_scaled_residual_vec8_bf16, dim3(static_cast<uint32_t>((total_vec8 + 255) / 256)), dim3(256), 0, stream,
                           residual_inout, delta, scale_vec, total_vec8, D >> 3);
    } else {
        launch_scaled_residual_add_bf16(residual_inout, delta, scale_vec, M, D, stream);
    }
}

void launch_vit3d_qk_norm_rope_d64_fast_bf16(
    __hip_bfloat16* qkv_bf16, const float* cos_f32, const float* sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim, float eps, hipStream_t stream)
{
    if (batch <= 0 || S <= 0 || H <= 0) return;
    if (D_head == 64 && rot_dim > 0 && rot_dim <= 64 && (rot_dim % 8 == 0)) {
        const int64_t total_pairs = static_cast<int64_t>(batch) * S * H;
        hipLaunchKernelGGL(k_vit3d_qk_norm_rope_d64_fast_bf16, dim3(static_cast<uint32_t>((total_pairs + 7) / 8)), dim3(256), 0, stream,
                           qkv_bf16, cos_f32, sin_f32, total_pairs, S, H, rot_dim, eps);
    } else {
        launch_qk_unit_rmsnorm_3d_rope_bf16(qkv_bf16, cos_f32, sin_f32, batch, S, H, D_head, rot_dim, eps, stream);
    }
}

void launch_vit3d_flash_attn_d64_wmma_bf16_batched(
    const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16,
    int32_t B_tiles, int32_t S, int32_t H, float scale, hipStream_t stream)
{
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_vit3d_flash_attn_d64_wmma_bf16_batched,
                       dim3(static_cast<uint32_t>((S + 127) / 128), static_cast<uint32_t>(H), static_cast<uint32_t>(B_tiles)),
                       dim3(256), 0, stream, qkv_bf16, out_bf16, S, H, scale);
}

void launch_blend_spatial_tiles_rgb_f32(
    const float* tile_rgb, const SpatialTileGpuDesc* descs, const float* tile_weights,
    const float* inv_wsum, float* chunk_acc,
    int32_t b_cur, int32_t clip_frames, int32_t py_len, int32_t px_len,
    int32_t out_h, int32_t out_w, bool first_batch, bool last_batch, hipStream_t stream)
{
    if (b_cur <= 0 || clip_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    hipLaunchKernelGGL(k_blend_spatial_tiles_rgb_f32,
                       dim3(static_cast<uint32_t>((out_w + 15) / 16), static_cast<uint32_t>((out_h + 15) / 16), static_cast<uint32_t>(clip_frames)),
                       dim3(256), 0, stream, tile_rgb, descs, tile_weights, inv_wsum, chunk_acc,
                       b_cur, clip_frames, py_len, px_len, out_h, out_w, first_batch, last_batch);
}

void launch_finalize_chunk_rgb_f32(
    const float* chunk_acc, const float* prev_tail, float* dst_rgb,
    int32_t out_h, int32_t out_w, int32_t emit_frames, int32_t frame_pre_pad, int32_t prev_tail_frames, hipStream_t stream)
{
    if (emit_frames <= 0 || out_h <= 0 || out_w <= 0) return;
    const int64_t frame_pixels = static_cast<int64_t>(out_h) * out_w;
    hipLaunchKernelGGL(k_finalize_chunk_rgb_f32, dim3(static_cast<uint32_t>((frame_pixels + 255) / 256), static_cast<uint32_t>(emit_frames)), dim3(256), 0, stream,
                       chunk_acc, prev_tail, dst_rgb, frame_pixels, emit_frames, frame_pre_pad, prev_tail_frames);
}

} // namespace r9700::video_vae::kernels
