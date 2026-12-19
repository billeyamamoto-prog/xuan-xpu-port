#include "codecs/video_vae/video_vae.hpp"
#include "kernels/attn_common.hpp"

namespace r9700::video_vae::kernels {
namespace {
using namespace r9700::kernels::attn_detail;
struct alignas(16) BF16x8 { __hip_bfloat16 v[8]; };

__device__ __forceinline__ float row_max8_f32(float v) {
    int b = __float_as_int(v); v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true)));
    b = __float_as_int(v); v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true)));
    b = __float_as_int(v); return fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, false)));
}

__device__ __forceinline__ void store_lds_64x64(void* stage_ptr, int32_t row, int32_t c16, uint4 v) {
    reinterpret_cast<uint4*>(stage_ptr)[row * 4 + (c16 ^ ((row >> 1) & 3))] = ((row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
}

__device__ __forceinline__ i32x2 load_lds_64x64(const void* stage_ptr, int32_t blk16, int32_t idx16, int32_t sub4, int32_t half) {
    const int32_t row = blk16 * 16 + idx16, pc = sub4 ^ ((idx16 >> 1) & 3), ph = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(reinterpret_cast<const uint4*>(stage_ptr) + row * 4 + pc)[ph];
}

__global__ __launch_bounds__(256)
void k_vit3d_v_scale_d64(const __hip_bfloat16* __restrict__ qkv_bf16, float* __restrict__ v_scale, int32_t S, int32_t H) {
    __shared__ float smem[4][64];
    const int32_t h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, grp = tid >> 6, d = tid & 63;
    const size_t qkv_stride = static_cast<size_t>(H) * 192;
    const __hip_bfloat16* v_ptr = qkv_bf16 + static_cast<size_t>(b) * S * qkv_stride + static_cast<size_t>(h) * 192 + 128 + d;
    float amax = 0.0f;
    for (int32_t s = grp; s < S; s += 4) amax = fmaxf(amax, fabsf(__bfloat162float(v_ptr[static_cast<size_t>(s) * qkv_stride])));
    smem[grp][d] = amax;
    lds_barrier_gfx12();
    if (grp == 0) {
        const float m = fmaxf(fmaxf(smem[0][d], smem[1][d]), fmaxf(smem[2][d], smem[3][d]));
        v_scale[(static_cast<size_t>(b) * H + h) * 64 + d] = fmaxf(m / kFp8Max, 1e-12f);
    }
}

__global__ __launch_bounds__(256)
void k_vit3d_qkv_quant_d64(const __hip_bfloat16* __restrict__ qkv_bf16, const float* __restrict__ v_scale,
    int8_t* __restrict__ q_i8, float* __restrict__ q_scale, int8_t* __restrict__ k_i8, float* __restrict__ k_scale,
    uint8_t* __restrict__ v_t_fp8, int32_t S, int32_t H, int32_t NK) {
    __shared__ alignas(16) uint8_t smem_v[64][68];
    __shared__ float smem_kmax[8];
    const int32_t kb = blockIdx.x, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int32_t wid = tid >> 5, lane = tid & 31, sub_row = lane >> 3, col8 = lane & 7, d0 = col8 * 8;
    const size_t bh = static_cast<size_t>(b) * H + h, s_pad = static_cast<size_t>(NK) * 64, qkv_stride = static_cast<size_t>(H) * 192;
    const float4* vs4 = reinterpret_cast<const float4*>(v_scale + bh * 64 + d0);
    const float4 vs0 = vs4[0], vs1 = vs4[1];
    const float inv_vs[8] = {1.0f/vs0.x, 1.0f/vs0.y, 1.0f/vs0.z, 1.0f/vs0.w, 1.0f/vs1.x, 1.0f/vs1.y, 1.0f/vs1.z, 1.0f/vs1.w};
    float kf[2][8], k_amax = 0.0f;
    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t r = p * 32 + wid * 4 + sub_row, s = kb * 64 + r;
        const size_t q_off = (bh * s_pad + static_cast<size_t>(s)) * 64 + d0;
        if (s < S) {
            const __hip_bfloat16* rp = qkv_bf16 + (static_cast<size_t>(b) * S + s) * qkv_stride + static_cast<size_t>(h) * 192;
            const BF16x8 qv = *reinterpret_cast<const BF16x8*>(rp + d0);
            const BF16x8 kv = *reinterpret_cast<const BF16x8*>(rp + 64 + d0);
            const BF16x8 vv = *reinterpret_cast<const BF16x8*>(rp + 128 + d0);
            float qf[8], q_amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = __bfloat162float(qv.v[i]); q_amax = fmaxf(q_amax, fabsf(qf[i]));
                kf[p][i] = __bfloat162float(kv.v[i]); k_amax = fmaxf(k_amax, fabsf(kf[p][i]));
            }
            q_amax = row_max8_f32(q_amax);
            const float qs = fmaxf(q_amax / 127.0f, 1e-12f), inv_qs = (q_amax > 1e-12f) ? (127.0f / q_amax) : 0.0f;
            int8_t qi[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) qi[i] = quant_f32_to_i8(qf[i] * inv_qs);
            *reinterpret_cast<uint64_t*>(q_i8 + q_off) = *reinterpret_cast<const uint64_t*>(qi);
            if (col8 == 0) q_scale[bh * s_pad + static_cast<size_t>(s)] = qs;
            *reinterpret_cast<int*>(smem_v[r] + d0) = pack_4xf32_to_fp8_e4m3(
                __bfloat162float(vv.v[0])*inv_vs[0], __bfloat162float(vv.v[1])*inv_vs[1], __bfloat162float(vv.v[2])*inv_vs[2], __bfloat162float(vv.v[3])*inv_vs[3]);
            *reinterpret_cast<int*>(smem_v[r] + d0 + 4) = pack_4xf32_to_fp8_e4m3(
                __bfloat162float(vv.v[4])*inv_vs[4], __bfloat162float(vv.v[5])*inv_vs[5], __bfloat162float(vv.v[6])*inv_vs[6], __bfloat162float(vv.v[7])*inv_vs[7]);
        } else {
            *reinterpret_cast<uint64_t*>(q_i8 + q_off) = 0ull;
            if (col8 == 0) q_scale[bh * s_pad + static_cast<size_t>(s)] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) kf[p][i] = 0.0f;
            *reinterpret_cast<int*>(smem_v[r] + d0) = 0; *reinterpret_cast<int*>(smem_v[r] + d0 + 4) = 0;
        }
    }
    k_amax = wave32_max_f32(k_amax);
    if (lane == 0) smem_kmax[wid] = k_amax;
    lds_barrier_gfx12();
    const float blk_kmax = fmaxf(fmaxf(fmaxf(smem_kmax[0], smem_kmax[1]), fmaxf(smem_kmax[2], smem_kmax[3])),
                                 fmaxf(fmaxf(smem_kmax[4], smem_kmax[5]), fmaxf(smem_kmax[6], smem_kmax[7])));
    const float ks = fmaxf(blk_kmax / 127.0f, 1e-12f), inv_ks = (blk_kmax > 1e-12f) ? (127.0f / blk_kmax) : 0.0f;
    if (tid == 0) k_scale[bh * NK + kb] = ks;
    #pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t s = kb * 64 + p * 32 + wid * 4 + sub_row;
        int8_t ki[8] = {0,0,0,0,0,0,0,0};
        if (s < S) { for (int i = 0; i < 8; ++i) ki[i] = quant_f32_to_i8(kf[p][i] * inv_ks); }
        *reinterpret_cast<uint64_t*>(k_i8 + (bh * s_pad + static_cast<size_t>(s)) * 64 + d0) = *reinterpret_cast<const uint64_t*>(ki);
    }
    const int32_t d_out = tid >> 2, r_base = (tid & 3) * 16;
    uint32_t w[4];
    #pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        const int32_t r0 = r_base + u * 4;
        w[u] = static_cast<uint32_t>(smem_v[r0][d_out]) | (static_cast<uint32_t>(smem_v[r0 + 1][d_out]) << 8) |
               (static_cast<uint32_t>(smem_v[r0 + 2][d_out]) << 16) | (static_cast<uint32_t>(smem_v[r0 + 3][d_out]) << 24);
    }
    reinterpret_cast<uint4*>(v_t_fp8 + (bh * NK + kb) * 4096)[tid] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ __launch_bounds__(256)
void k_vit3d_flash_attn_d64_q8_fp8_batched(
    const int8_t* __restrict__ q_i8, const float* __restrict__ q_scale, const int8_t* __restrict__ k_i8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_t_fp8, const float* __restrict__ v_scale, __hip_bfloat16* __restrict__ out_bf16,
    int32_t S, int32_t H, int32_t NK, float attn_scale) {
    __shared__ alignas(16) int8_t  smem_k[2][64][64];
    __shared__ alignas(16) uint8_t smem_vt[2][64][64];
    const int32_t qb128 = blockIdx.x, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int32_t wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx16 = lane & 15;
    const size_t bh = static_cast<size_t>(b) * H + h, s_pad = static_cast<size_t>(NK) * 64;
    const int32_t q_global = qb128 * 128 + wave_id * 16 + idx16, q_clamped = (q_global < S) ? q_global : (S - 1);
    i32x2 q_reg[4];
    const int8_t* q_row_ptr = q_i8 + (bh * s_pad + q_clamped) * 64;
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) q_reg[ds] = *reinterpret_cast<const i32x2*>(q_row_ptr + ds * 16 + half * 8);
    const float q_row_scale_log2e = q_scale[bh * s_pad + q_clamped] * attn_scale * kLog2E;
    f32x8 o_acc[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    float m_i = -1e30f, neg_m_shifted = 8.0f - (-1e20f), l_i = 0.0f;
    const int8_t* k_head_base = k_i8 + bh * s_pad * 64;
    const float* ks_head_base = k_scale + bh * NK;
    const uint8_t* vt_head_base = v_t_fp8 + bh * NK * 4096;
    store_lds_64x64(smem_k[0],  tid >> 2, tid & 3, reinterpret_cast<const uint4*>(k_head_base)[tid]);
    store_lds_64x64(smem_vt[0], tid >> 2, tid & 3, reinterpret_cast<const uint4*>(vt_head_base)[tid]);
    float s_scale = q_row_scale_log2e * ks_head_base[0];
    lds_barrier_gfx12();
    const uint8_t* smem_k_u8 = reinterpret_cast<const uint8_t*>(&smem_k[0][0][0]), *smem_vt_u8 = &smem_vt[0][0][0];
    const uint32_t sw = static_cast<uint32_t>((idx16 >> 1) & 3), ph = static_cast<uint32_t>(half ^ ((idx16 >> 3) & 1));
    const uint32_t row_off = static_cast<uint32_t>(idx16 * 64) + ph * 8u;

    auto run_pair_full = [&](uint32_t stage_bytes, int32_t ks_base) __attribute__((always_inline)) {
        i32x8 acc[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        const uint32_t k_base = stage_bytes + row_off + static_cast<uint32_t>(ks_base * 1024);
        #pragma unroll
        for (int32_t ds = 0; ds < 4; ++ds) {
            const uint32_t off = k_base + ((static_cast<uint32_t>(ds) ^ sw) << 4);
            acc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lds_load_b64_off(smem_k_u8, off), true, q_reg[ds], acc[0], false);
            acc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lds_load_b64_off(smem_k_u8, off + 1024u), true, q_reg[ds], acc[1], false);
        }
        int32_t m_i32 = acc[0][0];
        #pragma unroll
        for (int32_t r = 1; r < 8; ++r) m_i32 = max(m_i32, acc[0][r]);
        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) m_i32 = max(m_i32, acc[1][r]);
        const float m_pair = static_cast<float>(max(m_i32, swap_half_wave32_i32(m_i32))) * s_scale;
        if (!wave32_any(m_pair > m_i + kPvTauLog2)) return;
        if (m_pair > m_i) {
            const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair);
            l_i *= alpha; for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha;
            m_i = m_pair; neg_m_shifted = 8.0f - fmaxf(m_i, -1e20f);
        }
        float p_sum = 0.0f;
        #pragma unroll
        for (int32_t sub = 0; sub < 2; ++sub) {
            float p[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) p[r] = __builtin_amdgcn_exp2f(__builtin_fmaf(static_cast<float>(acc[sub][r]), s_scale, neg_m_shifted));
            p_sum += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            i32x2 p_fp8 = {pack_4xf32_prob_to_fp8_e4m3(p[0], p[1], p[2], p[3]), pack_4xf32_prob_to_fp8_e4m3(p[4], p[5], p[6], p[7])};
            const uint32_t vt_off = stage_bytes + row_off + ((static_cast<uint32_t>(ks_base + sub) ^ sw) << 4);
            #pragma unroll
            for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lds_load_b64_off(smem_vt_u8, vt_off + static_cast<uint32_t>(dt * 1024)), p_fp8, o_acc[dt]);
        }
        l_i += p_sum + swap_half_wave32(p_sum);
    };

    const int32_t full_nk = S >> 6;
    for (int32_t kb = 0; kb < full_nk; ++kb) {
        const int32_t cur = kb & 1, nxt = cur ^ 1;
        const uint32_t stage_bytes = static_cast<uint32_t>(cur) << 12;
        const bool has_next = (kb + 1 < NK);
        uint4 pf = has_next ? reinterpret_cast<const uint4*>(k_head_base + static_cast<size_t>(kb + 1) * 4096)[tid] : uint4{};
        __builtin_amdgcn_sched_barrier(0); run_pair_full(stage_bytes, 0); __builtin_amdgcn_sched_barrier(0);
        float next_ks = 0.0f;
        if (has_next) {
            store_lds_64x64(smem_k[nxt], tid >> 2, tid & 3, pf);
            pf = reinterpret_cast<const uint4*>(vt_head_base + static_cast<size_t>(kb + 1) * 4096)[tid];
            next_ks = ks_head_base[kb + 1];
        }
        __builtin_amdgcn_sched_barrier(0); run_pair_full(stage_bytes, 2); __builtin_amdgcn_sched_barrier(0);
        if (has_next) { store_lds_64x64(smem_vt[nxt], tid >> 2, tid & 3, pf); s_scale = q_row_scale_log2e * next_ks; lds_barrier_gfx12(); }
    }
    if (full_nk < NK) {
        const int32_t cur = full_nk & 1, kb_t0 = full_nk * 64;
        for (int32_t pair = 0; pair < 2; ++pair) {
            float s_f32[2][8], m_local = -1e30f;
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                const int32_t ks = pair * 2 + sub, k_base_global = kb_t0 + ks * 16 + half * 8;
                i32x8 s_i32 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int32_t ds = 0; ds < 4; ++ds) s_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, load_lds_64x64(smem_k[cur], ks, idx16, ds, half), true, q_reg[ds], s_i32, false);
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) { float sv = (k_base_global + r < S) ? (static_cast<float>(s_i32[r]) * s_scale) : -1e30f; s_f32[sub][r] = sv; m_local = fmaxf(m_local, sv); }
            }
            const float m_pair = fmaxf(m_local, swap_half_wave32(m_local));
            if (m_pair > m_i) { const float alpha = __builtin_amdgcn_exp2f(m_i - m_pair); l_i *= alpha; for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] *= alpha; m_i = m_pair; }
            const float m_shifted = fmaxf(m_i, -1e20f) - 8.0f;
            float p_sum = 0.0f;
            #pragma unroll
            for (int32_t sub = 0; sub < 2; ++sub) {
                float p[8];
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) p[r] = __builtin_amdgcn_exp2f(s_f32[sub][r] - m_shifted);
                p_sum += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                i32x2 p_fp8 = {pack_4xf32_prob_to_fp8_e4m3(p[0], p[1], p[2], p[3]), pack_4xf32_prob_to_fp8_e4m3(p[4], p[5], p[6], p[7])};
                const int32_t ks = pair * 2 + sub;
                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(load_lds_64x64(smem_vt[cur], dt, idx16, ks, half), p_fp8, o_acc[dt]);
            }
            l_i += p_sum + swap_half_wave32(p_sum);
        }
    }
    if (q_global < S) {
        const float inv_denom = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float* vs_ptr = v_scale + bh * 64;
        __hip_bfloat16* out_row = out_bf16 + ((static_cast<size_t>(b) * S + q_global) * H + h) * 64;
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            __hip_bfloat16 out_vec[8];
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) out_vec[r] = static_cast<__hip_bfloat16>(o_acc[dt][r] * (vs_ptr[d_base + r] * inv_denom));
            *reinterpret_cast<uint4*>(out_row + d_base) = *reinterpret_cast<const uint4*>(out_vec);
        }
    }
}
} // namespace

void launch_vit3d_flash_attn_d64_q8_fp8_batched(const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16,
    void* workspace, size_t ws_bytes, int32_t B_tiles, int32_t S, int32_t H, float scale, hipStream_t stream) {
    if (B_tiles <= 0 || S <= 0 || H <= 0) return;
    const int32_t nk = (S + 63) / 64;
    const size_t bh_total = static_cast<size_t>(B_tiles) * H, s_pad = static_cast<size_t>(nk) * 64;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace), base = (raw + 255ull) & ~255ull;
    const size_t sz_vs = align256(bh_total * 256), sz_qs = align256(bh_total * s_pad * 4), sz_ks = align256(bh_total * nk * 4);
    const size_t sz_qi = align256(bh_total * s_pad * 64), sz_vt = align256(bh_total * static_cast<size_t>(nk) * 4096);
    if (!workspace || ws_bytes < static_cast<size_t>(base - raw) + sz_vs + sz_qs + sz_ks + 2 * sz_qi + sz_vt) {
        launch_vit3d_flash_attn_d64_wmma_bf16_batched(qkv_bf16, out_bf16, B_tiles, S, H, scale, stream);
        return;
    }
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    float* v_scale = reinterpret_cast<float*>(p); p += sz_vs; float* q_scale = reinterpret_cast<float*>(p); p += sz_qs;
    float* k_scale = reinterpret_cast<float*>(p); p += sz_ks; int8_t* q_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    int8_t* k_i8 = reinterpret_cast<int8_t*>(p); p += sz_qi;
    k_vit3d_v_scale_d64<<<dim3(H, B_tiles), 256, 0, stream>>>(qkv_bf16, v_scale, S, H);
    k_vit3d_qkv_quant_d64<<<dim3(nk, H, B_tiles), 256, 0, stream>>>(qkv_bf16, v_scale, q_i8, q_scale, k_i8, k_scale, p, S, H, nk);
    k_vit3d_flash_attn_d64_q8_fp8_batched<<<dim3((S + 127) / 128, H, B_tiles), 256, 0, stream>>>(q_i8, q_scale, k_i8, k_scale, p, v_scale, out_bf16, S, H, nk, scale);
}
} // namespace r9700::video_vae::kernels
