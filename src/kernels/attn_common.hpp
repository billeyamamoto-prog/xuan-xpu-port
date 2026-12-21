#pragma once
#include "r9700/kernels.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstddef>

namespace r9700::kernels::attn_detail {

using i32x2  = int      __attribute__((ext_vector_type(2)));
using i32x8  = int      __attribute__((ext_vector_type(8)));
using f32x8  = float    __attribute__((ext_vector_type(8)));
using f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using bf16x8 = __bf16   __attribute__((ext_vector_type(8)));

static constexpr int32_t kAttnBr     = 64;
static constexpr int32_t kAttnBc     = 64;
static constexpr int32_t kAttnD      = 128;
static constexpr int32_t kStatChunks = 128;
static constexpr float   kLog2E      = 1.44269504088896340736f;
static constexpr float   kFp8Max     = 448.0f;
static constexpr float   kPvTauLog2  = -20.0f; // exp2(-20) < 1e-6 whole-wave PV skip threshold

// RDNA4 (gfx1201) lightweight LDS barrier: waits only on pending DS ops without draining VMEM prefetches
__device__ __forceinline__ void lds_barrier_gfx12() {
#if defined(__gfx1201__) || defined(__gfx1200__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

// Hardware Wave32 predicate any (zero ds_bpermute)
__device__ __forceinline__ bool wave32_any(bool cond) {
    return __builtin_amdgcn_ballot_w32(cond) != 0u;
}

// Order-preserving float -> FP16 -> uint16 mapping for 2-pass 256-bin radix Top-K
__device__ __forceinline__ uint16_t float_to_ordered_u16(float x) {
    _Float16 h = static_cast<_Float16>(x);
    uint16_t u = __builtin_bit_cast(uint16_t, h);
    return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

__host__ __device__ __forceinline__ size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

// Hardware FP8 E4M3fn pack (2x v_cvt_pk_fp8_f32), verified on gfx1201
__device__ __forceinline__ int pack_4xf32_to_fp8_e4m3(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -kFp8Max), kFp8Max);
    b = fminf(fmaxf(b, -kFp8Max), kFp8Max);
    c = fminf(fmaxf(c, -kFp8Max), kFp8Max);
    d = fminf(fmaxf(d, -kFp8Max), kFp8Max);
#if defined(__gfx1201__) || defined(__gfx1200__)
    int lo;
    asm("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(lo) : "v"(a), "v"(b));
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#else
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#endif
}

// Non-negative probability FP8 pack (inputs already >= 0 and <= 256.0f <= 448.0f)
__device__ __forceinline__ int pack_4xf32_prob_to_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    int lo;
    asm("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(lo) : "v"(a), "v"(b));
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#else
    int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
#endif
}

// Hardware cross-half Wave32 lane^16 swap (v_permlanex16_b32, zero ds_bpermute)
__device__ __forceinline__ float swap_half_wave32(float v) {
    int bits = __float_as_int(v);
    int swapped = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    return __int_as_float(swapped);
}

__device__ __forceinline__ int32_t swap_half_wave32_i32(int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    return static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

// Hardware Wave32 all-reduce max (zero ds_bpermute, zero LDS)
__device__ __forceinline__ float wave32_max_f32(float v) {
    int b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0x32107654u, 0xba98fedcu, false, false)));
    b = __float_as_int(v);
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlane16(b, b, 0xfedcba98u, 0x76543210u, false, false)));
    return fmaxf(v, swap_half_wave32(v));
}

__device__ __forceinline__ int32_t wave32_sum_i32(int32_t v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, true);
    uint32_t u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    u = static_cast<uint32_t>(v);
    v += static_cast<int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    return v;
}

__device__ __forceinline__ int8_t quant_f32_to_i8(float x) {
    int q = static_cast<int>(__builtin_rintf(x));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ i32x2 lds_load_b64_off(const uint8_t* lds_base, uint32_t byte_off) {
    return *reinterpret_cast<const i32x2*>(lds_base + byte_off);
}

// Bank-conflict-free 8 KiB XOR-swizzled LDS helpers for K [64, 128] and V_T [128, 64]
__device__ __forceinline__ void store_k_lds(uint4 (&smem_k)[64][8], int32_t row, int32_t c16, uint4 v) {
    const int32_t pc = c16 ^ (row & 7);
    const uint4 sv = ((row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
    smem_k[row][pc] = sv;
}

__device__ __forceinline__ i32x2 load_k_lds(
    const uint4 (&smem_k)[64][8], int32_t ks, int32_t idx16, int32_t ds, int32_t half) {
    const int32_t row = ks * 16 + idx16;
    const int32_t pc  = ds ^ (idx16 & 7);
    const int32_t ph  = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(&smem_k[row][pc])[ph];
}

__device__ __forceinline__ void store_vt_lds(uint4 (&smem_vt)[128][4], int32_t d_row, int32_t c16, uint4 v) {
    const int32_t pc = c16 ^ ((d_row >> 1) & 3);
    const uint4 sv = ((d_row & 8) != 0) ? make_uint4(v.z, v.w, v.x, v.y) : v;
    smem_vt[d_row][pc] = sv;
}

__device__ __forceinline__ i32x2 load_vt_lds(
    const uint4 (&smem_vt)[128][4], int32_t dt, int32_t idx16, int32_t ks, int32_t half) {
    const int32_t d_row = dt * 16 + idx16;
    const int32_t pc    = ks ^ ((idx16 >> 1) & 3);
    const int32_t ph    = half ^ ((idx16 >> 3) & 1);
    return reinterpret_cast<const i32x2*>(&smem_vt[d_row][pc])[ph];
}

struct AttnWorkspacePtrs {
    float*    partial_ksum;    // [kStatChunks, H, 128]
    float*    partial_vmax;    // [kStatChunks, H, 128]
    float*    k_mean;          // [H, 128]
    float*    v_scale;         // [H, 128]
    int8_t*   q_i8;            // [H, NQ*64, 128]
    float*    q_scale;         // [H, NQ*64]
    int8_t*   k_i8;            // [H, NK*64, 128]
    float*    k_scale;         // [H, NK]
    uint8_t*  v_t_fp8;         // [H, NK, 128, 64]
    // Sparse-only buffers (non-null when sparse == true)
    float*    q_blk_mean;      // [H, NQ, 128]
    float*    k_blk_mean;      // [H, NK, 128] (centered by k_mean)
    float*    v_blk_sum;       // [H, NK, 128]
    uint16_t* spark_scores;    // [H, NQ, NK] (ordered FP16 uint16)
    uint16_t* spark_exact_idx; // [H, NQ, NK] (NK <= 65535)
    int32_t*  spark_exact_cnt; // [H, NQ]
    float*    spark_tail_ml;   // [H, NQ, 2] -> (m_tail, l_tail)
    float*    spark_tail_o;    // [H, NQ, 128] -> pooled tail numerator
    size_t    total_bytes;
};

inline AttnWorkspacePtrs bind_attn_kv_workspace(void* base, int32_t S_kv, int32_t H, int32_t D, bool sparse) {
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t k_s_pad = nk * kAttnBc;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws{};
    ws.partial_ksum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmax = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.k_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_scale      = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.k_i8         = static_cast<int8_t*>(alloc(h * k_s_pad * d * sizeof(int8_t)));
    ws.k_scale      = static_cast<float*>(alloc(h * nk * sizeof(float)));
    ws.v_t_fp8      = static_cast<uint8_t*>(alloc(h * nk * d * kAttnBc * sizeof(uint8_t)));
    if (sparse) {
        ws.k_blk_mean = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.v_blk_sum  = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
    }
    ws.total_bytes = off;
    return ws;
}

inline AttnWorkspacePtrs bind_attn_q_chunk_workspace(
    void* q_base, const AttnWorkspacePtrs& kv_ws,
    int32_t max_q_rows, int32_t S_kv, int32_t H, int32_t D, bool sparse)
{
    const size_t nq = static_cast<size_t>((max_q_rows + kAttnBr - 1) / kAttnBr);
    const size_t nk = static_cast<size_t>((S_kv + kAttnBc - 1) / kAttnBc);
    const size_t q_s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(q_base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws = kv_ws;
    ws.q_i8    = static_cast<int8_t*>(alloc(h * q_s_pad * d * sizeof(int8_t)));
    ws.q_scale = static_cast<float*>(alloc(h * q_s_pad * sizeof(float)));
    if (sparse) {
        ws.q_blk_mean      = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
        ws.spark_scores    = static_cast<uint16_t*>(alloc(h * nq * nk * sizeof(uint16_t)));
        ws.spark_exact_idx = static_cast<uint16_t*>(alloc(h * nq * nk * sizeof(uint16_t)));
        ws.spark_exact_cnt = static_cast<int32_t*>(alloc(h * nq * sizeof(int32_t)));
        ws.spark_tail_ml   = static_cast<float*>(alloc(h * nq * 2 * sizeof(float)));
        ws.spark_tail_o    = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
    }
    ws.total_bytes = off;
    return ws;
}

inline AttnWorkspacePtrs bind_attn_workspace(void* base, int32_t S, int32_t H, int32_t D, bool sparse) {
    const size_t nq = static_cast<size_t>((S + kAttnBr - 1) / kAttnBr);
    const size_t nk = nq;
    const size_t s_pad = nq * kAttnBr;
    const size_t h = static_cast<size_t>(H);
    const size_t d = static_cast<size_t>(D);

    uint8_t* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    AttnWorkspacePtrs ws{};
    ws.partial_ksum = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.partial_vmax = static_cast<float*>(alloc(kStatChunks * h * d * sizeof(float)));
    ws.k_mean       = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.v_scale      = static_cast<float*>(alloc(h * d * sizeof(float)));
    ws.q_i8         = static_cast<int8_t*>(alloc(h * s_pad * d * sizeof(int8_t)));
    ws.q_scale      = static_cast<float*>(alloc(h * s_pad * sizeof(float)));
    ws.k_i8         = static_cast<int8_t*>(alloc(h * s_pad * d * sizeof(int8_t)));
    ws.k_scale      = static_cast<float*>(alloc(h * nk * sizeof(float)));
    ws.v_t_fp8      = static_cast<uint8_t*>(alloc(h * nk * d * kAttnBc * sizeof(uint8_t)));

    if (sparse) {
        ws.q_blk_mean      = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
        ws.k_blk_mean      = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.v_blk_sum       = static_cast<float*>(alloc(h * nk * d * sizeof(float)));
        ws.spark_scores    = static_cast<uint16_t*>(alloc(h * nq * nk * sizeof(uint16_t)));
        ws.spark_exact_idx = static_cast<uint16_t*>(alloc(h * nq * nk * sizeof(uint16_t)));
        ws.spark_exact_cnt = static_cast<int32_t*>(alloc(h * nq * sizeof(int32_t)));
        ws.spark_tail_ml   = static_cast<float*>(alloc(h * nq * 2 * sizeof(float)));
        ws.spark_tail_o    = static_cast<float*>(alloc(h * nq * d * sizeof(float)));
    }
    ws.total_bytes = off;
    return ws;
}

// Shared preprocessing entrypoint implemented in attn_dense_wmma.hip
void launch_attn_preprocess(
    const AttnQKVDesc& qkv,
    const AttnWorkspacePtrs& ws,
    int32_t S, int32_t H, int32_t D,
    bool write_block_stats,
    hipStream_t stream,
    int32_t q_row_start = 0);

void launch_attn_preprocess_q_only(
    const __hip_bfloat16* q_bf16,
    int64_t q_row_stride_elems,
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t H,
    bool write_block_stats,
    hipStream_t stream);

void launch_attn_dense_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t S_kv_override = 0);

void launch_attn_spark_proxy(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    hipStream_t stream,
    int32_t q_row_start = 0);

void launch_attn_spark_select(
    const AttnWorkspacePtrs& ws,
    int32_t S_q, int32_t S_kv, int32_t H, float topk_ratio,
    int32_t sink_kv0, int32_t sink_kv1,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0,
    int32_t qb_diag_offset = 0);

void launch_attn_spark_wmma_main(
    const AttnWorkspacePtrs& ws,
    __hip_bfloat16* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float scale,
    bool include_tail, hipStream_t stream,
    int32_t q_row_start = 0);

} // namespace r9700::kernels::attn_detail
