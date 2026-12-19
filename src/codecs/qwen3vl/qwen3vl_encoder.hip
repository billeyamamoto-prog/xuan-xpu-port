#include "codecs/qwen3vl/qwen3vl_encoder.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace r9700::codecs::qwen3vl::kernels_qwen3vl {

namespace {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

struct alignas(16) BF16Pack8 {
    __hip_bfloat16 v[8];
};

struct alignas(8) I8Pack8 {
    int8_t v[8];
};

static constexpr float kLog2E = 1.44269504088896340736f;

// Pure DPP + v_permlane16 / v_permlanex16 Wave32 reductions (ZERO ds_bpermute)
__device__ __forceinline__ float lane_xor1(float v) {
    int b = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(b, 0xB1, 0xf, 0xf, true));
}

__device__ __forceinline__ float lane_xor2(float v) {
    int b = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(b, 0x4E, 0xf, 0xf, true));
}

__device__ __forceinline__ float lane_xor4(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
}

__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}

__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}

__device__ __forceinline__ float row16_sum(float v) {
    v += lane_xor1(v);
    v += lane_xor2(v);
    v += lane_xor4(v);
    v += lane_xor8(v);
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v = row16_sum(v);
    v += lane_xor16(v);
    return v;
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) {
        s_red[wave_id] = v;
    }
    __syncthreads();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

__device__ __forceinline__ float block256_max(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = fmaxf(v, lane_xor1(v));
    v = fmaxf(v, lane_xor2(v));
    v = fmaxf(v, lane_xor4(v));
    v = fmaxf(v, lane_xor8(v));
    v = fmaxf(v, lane_xor16(v));
    if (lane == 0) {
        s_red[wave_id] = v;
    }
    __syncthreads();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv = fmaxf(wv, lane_xor1(wv));
    wv = fmaxf(wv, lane_xor2(wv));
    wv = fmaxf(wv, lane_xor4(wv));
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

// ----------------------------------------------------------------------------
// 1. Token Embedding Lookup (BF16x8 vectorized)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void embed_lookup_bf16_kernel(
    const __hip_bfloat16* __restrict__ embed_weight,
    const int32_t* __restrict__ token_ids,
    __hip_bfloat16* __restrict__ out_hidden,
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size)
{
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    int32_t tok = token_ids[s];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    const __hip_bfloat16* src_row = embed_weight + static_cast<int64_t>(tok) * hidden_size;
    __hip_bfloat16* dst_row = out_hidden + static_cast<int64_t>(s) * hidden_size;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((hidden_size & 7) == 0) {
        const int32_t vec_cols = hidden_size >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
        for (int32_t c = tid; c < vec_cols; c += 256) {
            dst4[c] = src4[c];
        }
    } else {
        for (int32_t c = tid; c < hidden_size; c += 256) {
            dst_row[c] = src_row[c];
        }
    }
}

__global__ __launch_bounds__(256)
void embed_lookup_bf16_to_f32_kernel(
    const __hip_bfloat16* __restrict__ embed_weight,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_hidden_f32,
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size)
{
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    int32_t tok = token_ids[s];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    const __hip_bfloat16* src_row = embed_weight + static_cast<int64_t>(tok) * hidden_size;
    float* dst_row = out_hidden_f32 + static_cast<int64_t>(s) * hidden_size;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((hidden_size & 7) == 0) {
        for (int32_t col = tid * 8; col < hidden_size; col += 2048) {
            BF16Pack8 ps = *reinterpret_cast<const BF16Pack8*>(src_row + col);
            float4 lo, hi;
            lo.x = __bfloat162float(ps.v[0]);
            lo.y = __bfloat162float(ps.v[1]);
            lo.z = __bfloat162float(ps.v[2]);
            lo.w = __bfloat162float(ps.v[3]);
            hi.x = __bfloat162float(ps.v[4]);
            hi.y = __bfloat162float(ps.v[5]);
            hi.z = __bfloat162float(ps.v[6]);
            hi.w = __bfloat162float(ps.v[7]);
            *reinterpret_cast<float4*>(dst_row + col) = lo;
            *reinterpret_cast<float4*>(dst_row + col + 4) = hi;
        }
    } else {
        for (int32_t c = tid; c < hidden_size; c += 256) {
            dst_row[c] = __bfloat162float(src_row[c]);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Vision Embedding Scatter / DeepStack Residual Injection
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void vision_scatter_or_inject_bf16_kernel(
    __hip_bfloat16* __restrict__ seq_hidden,
    const __hip_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ seq_positions,
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate)
{
    const int32_t v_idx = static_cast<int32_t>(blockIdx.x);
    if (v_idx >= num_vis_tokens) return;

    const int32_t pos = seq_positions[v_idx];
    if (pos < 0 || pos >= S) return;

    const __hip_bfloat16* src = vis_embeds + static_cast<int64_t>(v_idx) * hidden_size;
    __hip_bfloat16* dst = seq_hidden + static_cast<int64_t>(pos) * hidden_size;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (!accumulate) {
        if ((hidden_size & 7) == 0) {
            const int32_t vec_cols = hidden_size >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (int32_t c = tid; c < vec_cols; c += 256) {
                dst4[c] = src4[c];
            }
        } else {
            for (int32_t c = tid; c < hidden_size; c += 256) {
                dst[c] = src[c];
            }
        }
    } else {
        if ((hidden_size & 7) == 0) {
            for (int32_t col = tid * 8; col < hidden_size; col += 2048) {
                BF16Pack8 pd = *reinterpret_cast<const BF16Pack8*>(dst + col);
                BF16Pack8 ps = *reinterpret_cast<const BF16Pack8*>(src + col);
                BF16Pack8 po;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    po.v[i] = __float2bfloat16(__bfloat162float(pd.v[i]) + __bfloat162float(ps.v[i]));
                }
                *reinterpret_cast<BF16Pack8*>(dst + col) = po;
            }
        } else {
            for (int32_t col = tid; col < hidden_size; col += 256) {
                dst[col] = __float2bfloat16(__bfloat162float(dst[col]) + __bfloat162float(src[col]));
            }
        }
    }
}

__global__ __launch_bounds__(256)
void vision_scatter_or_inject_f32_kernel(
    float* __restrict__ seq_hidden_f32,
    const float* __restrict__ vis_embeds_f32,
    const int32_t* __restrict__ seq_positions,
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate)
{
    const int32_t v_idx = static_cast<int32_t>(blockIdx.x);
    if (v_idx >= num_vis_tokens) return;

    const int32_t pos = seq_positions[v_idx];
    if (pos < 0 || pos >= S) return;

    const float* src = vis_embeds_f32 + static_cast<int64_t>(v_idx) * hidden_size;
    float* dst = seq_hidden_f32 + static_cast<int64_t>(pos) * hidden_size;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (!accumulate) {
        if ((hidden_size & 3) == 0) {
            const int32_t vec_cols = hidden_size >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4* dst4 = reinterpret_cast<float4*>(dst);
            for (int32_t c = tid; c < vec_cols; c += 256) {
                dst4[c] = src4[c];
            }
        } else {
            for (int32_t c = tid; c < hidden_size; c += 256) {
                dst[c] = src[c];
            }
        }
    } else {
        if ((hidden_size & 3) == 0) {
            const int32_t vec_cols = hidden_size >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4* dst4 = reinterpret_cast<float4*>(dst);
            for (int32_t c = tid; c < vec_cols; c += 256) {
                float4 d = dst4[c];
                float4 s = src4[c];
                d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
                dst4[c] = d;
            }
        } else {
            for (int32_t col = tid; col < hidden_size; col += 256) {
                dst[col] += src[col];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Row-wise RMSNorm (BF16 -> FP32 accumulate -> BF16)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ out,
    int32_t S,
    int32_t K,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
    __hip_bfloat16* o_row = out + static_cast<int64_t>(row) * K;

    float sq_sum = 0.0f;
    if ((K & 7) == 0) {
        for (int32_t col = tid * 8; col < K; col += 2048) {
            BF16Pack8 px = *reinterpret_cast<const BF16Pack8*>(x_row + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(px.v[i]);
                sq_sum += v * v;
            }
        }
    } else {
        for (int32_t col = tid; col < K; col += 256) {
            float v = __bfloat162float(x_row[col]);
            sq_sum += v * v;
        }
    }

    const float total_sq = block256_sum(sq_sum, s_red, wave_id, lane);
    const float rstd = rsqrtf(total_sq / static_cast<float>(K) + eps);

    if ((K & 7) == 0) {
        for (int32_t col = tid * 8; col < K; col += 2048) {
            BF16Pack8 px = *reinterpret_cast<const BF16Pack8*>(x_row + col);
            BF16Pack8 pw = *reinterpret_cast<const BF16Pack8*>(weight + col);
            BF16Pack8 po;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(px.v[i]) * rstd * __bfloat162float(pw.v[i]);
                po.v[i] = __float2bfloat16(v);
            }
            *reinterpret_cast<BF16Pack8*>(o_row + col) = po;
        }
    } else {
        for (int32_t col = tid; col < K; col += 256) {
            float v = __bfloat162float(x_row[col]) * rstd * __bfloat162float(weight[col]);
            o_row[col] = __float2bfloat16(v);
        }
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x_f32,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ out,
    int32_t S,
    int32_t K,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const float* x_row = x_f32 + static_cast<int64_t>(row) * K;
    __hip_bfloat16* o_row = out + static_cast<int64_t>(row) * K;

    float sq_sum = 0.0f;
    if ((K & 3) == 0) {
        const int32_t vec_cols = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int32_t c = tid; c < vec_cols; c += 256) {
            float4 v = x4[c];
            sq_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int32_t col = tid; col < K; col += 256) {
            float v = x_row[col];
            sq_sum += v * v;
        }
    }

    const float total_sq = block256_sum(sq_sum, s_red, wave_id, lane);
    const float rstd = rsqrtf(total_sq / static_cast<float>(K) + eps);

    if ((K & 7) == 0) {
        for (int32_t col = tid * 8; col < K; col += 2048) {
            float4 lo = *reinterpret_cast<const float4*>(x_row + col);
            float4 hi = *reinterpret_cast<const float4*>(x_row + col + 4);
            BF16Pack8 pw = *reinterpret_cast<const BF16Pack8*>(weight + col);
            BF16Pack8 po;
            po.v[0] = __float2bfloat16((lo.x * rstd) * __bfloat162float(pw.v[0]));
            po.v[1] = __float2bfloat16((lo.y * rstd) * __bfloat162float(pw.v[1]));
            po.v[2] = __float2bfloat16((lo.z * rstd) * __bfloat162float(pw.v[2]));
            po.v[3] = __float2bfloat16((lo.w * rstd) * __bfloat162float(pw.v[3]));
            po.v[4] = __float2bfloat16((hi.x * rstd) * __bfloat162float(pw.v[4]));
            po.v[5] = __float2bfloat16((hi.y * rstd) * __bfloat162float(pw.v[5]));
            po.v[6] = __float2bfloat16((hi.z * rstd) * __bfloat162float(pw.v[6]));
            po.v[7] = __float2bfloat16((hi.w * rstd) * __bfloat162float(pw.v[7]));
            *reinterpret_cast<BF16Pack8*>(o_row + col) = po;
        }
    } else {
        for (int32_t col = tid; col < K; col += 256) {
            float v = (x_row[col] * rstd) * __bfloat162float(weight[col]);
            o_row[col] = __float2bfloat16(v);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Residual Add In-Place (BF16x8 vectorized)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void residual_add_bf16_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ delta,
    int64_t total_elems)
{
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t vec_idx = tid * 8;
    if (vec_idx + 8 <= total_elems) {
        BF16Pack8 px = *reinterpret_cast<const BF16Pack8*>(x + vec_idx);
        BF16Pack8 pd = *reinterpret_cast<const BF16Pack8*>(delta + vec_idx);
        BF16Pack8 po;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            po.v[i] = __float2bfloat16(__bfloat162float(px.v[i]) + __bfloat162float(pd.v[i]));
        }
        *reinterpret_cast<BF16Pack8*>(x + vec_idx) = po;
    } else {
        for (int64_t i = vec_idx; i < total_elems; ++i) {
            x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
        }
    }
}

__global__ __launch_bounds__(256)
void residual_add_bf16_to_f32_kernel(
    float* __restrict__ x_f32,
    const __hip_bfloat16* __restrict__ delta,
    int64_t total_elems)
{
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t vec_idx = tid * 8;
    if (vec_idx + 8 <= total_elems) {
        float4 lo = *reinterpret_cast<const float4*>(x_f32 + vec_idx);
        float4 hi = *reinterpret_cast<const float4*>(x_f32 + vec_idx + 4);
        BF16Pack8 pd = *reinterpret_cast<const BF16Pack8*>(delta + vec_idx);
        lo.x += __bfloat162float(pd.v[0]);
        lo.y += __bfloat162float(pd.v[1]);
        lo.z += __bfloat162float(pd.v[2]);
        lo.w += __bfloat162float(pd.v[3]);
        hi.x += __bfloat162float(pd.v[4]);
        hi.y += __bfloat162float(pd.v[5]);
        hi.z += __bfloat162float(pd.v[6]);
        hi.w += __bfloat162float(pd.v[7]);
        *reinterpret_cast<float4*>(x_f32 + vec_idx) = lo;
        *reinterpret_cast<float4*>(x_f32 + vec_idx + 4) = hi;
    } else {
        for (int64_t i = vec_idx; i < total_elems; ++i) {
            x_f32[i] += __bfloat162float(delta[i]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. 3D M-RoPE Frequency Table Builder (Interleaved & Section, matches llama.py)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void build_mrope_cos_sin_f32_kernel(
    const int64_t* __restrict__ position_ids_3xs,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int32_t S,
    int32_t head_dim,
    float rope_theta,
    int32_t sec0,
    int32_t sec1,
    int32_t sec2,
    bool interleaved)
{
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t half_dim = head_dim >> 1;
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (s >= S || d >= half_dim) return;

    int32_t axis = 0;
    if (position_ids_3xs != nullptr) {
        if (interleaved) {
            // ComfyUI llama.py lines 670-674:
            // T-freqs by default; axis 1 replaces slice(1, sec1*3, 3); axis 2 replaces slice(2, sec2*3, 3).
            const int32_t mod3 = d % 3;
            if (mod3 == 1 && d < sec1 * 3) {
                axis = 1;
            } else if (mod3 == 2 && d < sec2 * 3) {
                axis = 2;
            }
        } else {
            if (d >= sec0 && d < sec0 + sec1) {
                axis = 1;
            } else if (d >= sec0 + sec1 && d < sec0 + sec1 + sec2) {
                axis = 2;
            }
        }
    }

    const float pos = (position_ids_3xs != nullptr)
        ? static_cast<float>(position_ids_3xs[static_cast<int64_t>(axis) * S + s])
        : static_cast<float>(s);
    const float exponent = static_cast<float>(2 * d) / static_cast<float>(head_dim);
    const float inv_freq = 1.0f / powf(rope_theta, exponent);
    const float angle = pos * inv_freq;

    const int64_t out_idx = static_cast<int64_t>(s) * half_dim + d;
    cos_out[out_idx] = cosf(angle);
    sin_out[out_idx] = sinf(angle);
}

// ----------------------------------------------------------------------------
// 6. Fused Per-Head QK-RMSNorm + Full 128D Split-Half 3D M-RoPE (Zero ds_bpermute)
//    16 threads (half-wave) process 1 head of D=128 (8 BF16 per thread).
//    Split-half partner lane = sub ^ 8 -> pure v_permlane16_b32 (0x76543210 / 0xfedcba98)!
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void qk_rmsnorm_mrope_d128_kernel(
    __hip_bfloat16* __restrict__ q_bf16,
    __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    float eps)
{
    constexpr int32_t D = 128;
    constexpr int32_t HALF_D = 64;
    __shared__ float s_qw[128];
    __shared__ float s_kw[128];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= S) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 128) {
        s_qw[tid] = __bfloat162float(q_norm_w[tid]);
    } else {
        s_kw[tid - 128] = __bfloat162float(k_norm_w[tid - 128]);
    }
    if (tid < HALF_D) {
        s_cos[tid] = cos_f32[static_cast<int64_t>(s) * HALF_D + tid];
        s_sin[tid] = sin_f32[static_cast<int64_t>(s) * HALF_D + tid];
    }
    __syncthreads();

    const int32_t hw_id = tid >> 4;   // 0..15 (16 half-waves per CTA)
    const int32_t sub   = tid & 15;   // 0..15
    const int32_t d_off = sub * 8;    // 0..120
    const int32_t r_off = (sub & 7) * 8;
    const float sign    = (sub < 8) ? -1.0f : 1.0f;

    float c_reg[8];
    float s_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c_reg[i] = s_cos[r_off + i];
        s_reg[i] = s_sin[r_off + i];
    }

    const int32_t total_qk = num_heads + num_kv_heads;
    for (int32_t h_idx = hw_id; h_idx < total_qk; h_idx += 16) {
        __hip_bfloat16* head_ptr = nullptr;
        const float* nw = nullptr;
        if (h_idx < num_heads) {
            head_ptr = q_bf16 + (static_cast<int64_t>(s) * num_heads + h_idx) * D;
            nw = s_qw;
        } else {
            const int32_t k_h = h_idx - num_heads;
            head_ptr = k_bf16 + (static_cast<int64_t>(s) * num_kv_heads + k_h) * D;
            nw = s_kw;
        }

        BF16Pack8 px = *reinterpret_cast<const BF16Pack8*>(head_ptr + d_off);
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(px.v[i]);
            sq += v[i] * v[i];
        }
        // Keep normed Q/K in FP32 into RoPE (matches ComfyUI rmsnorm.py on FP32 hidden stream).
        const float rstd = rsqrtf(row16_sum(sq) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = (v[i] * rstd) * nw[d_off + i];
        }

        // Partner in split-half D=128 is (d_off ^ 64), which is lane (sub ^ 8) == lane_xor8!
        BF16Pack8 po;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float partner = lane_xor8(v[i]);
            const float rot = v[i] * c_reg[i] + sign * partner * s_reg[i];
            po.v[i] = __float2bfloat16(rot);
        }
        *reinterpret_cast<BF16Pack8*>(head_ptr + d_off) = po;
    }
}

// ----------------------------------------------------------------------------
// 7. Native gfx1201 Wave32 WMMA GQA Causal FlashAttention (D=128)
//    Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 (FP16 Q/K/V & P
//    for 8x finer softmax resolution vs BF16, 0 spill, 0 ds_bpermute).
//    CTA = 256 threads (8 Wave32s). All 8 waves share 1 KV head & 16-row Q tile,
//    amplifying KV LDS reuse 8x (for Qwen3-VL 32B GQA 64:8).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void gqa_causal_attn_wmma_d128_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t gqa_ratio,
    float scale,
    bool causal)
{
    constexpr int32_t D = 128;
    constexpr int32_t LDS_STRIDE = 136; // +8 f16 padding avoids 32-bank LDS conflicts
    __shared__ _Float16 smem_k[16][LDS_STRIDE];
    __shared__ _Float16 smem_v[16][LDS_STRIDE];

    const int32_t q_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_h   = static_cast<int32_t>(blockIdx.y);
    const int32_t g_blk  = static_cast<int32_t>(blockIdx.z);

    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;       // 0..7
    const int32_t lane    = tid & 31;       // 0..31
    const int32_t half    = lane >> 4;      // 0..1
    const int32_t idx16   = lane & 15;      // 0..15

    const int32_t q_base = q_tile * 16;
    if (q_base >= S) return;

    const int32_t g_idx    = g_blk * 8 + wave_id;
    const bool valid_head  = (g_idx < gqa_ratio);
    const int32_t q_h      = valid_head ? (kv_h * gqa_ratio + g_idx) : (kv_h * gqa_ratio);
    const int32_t q_pos    = q_base + idx16;
    const int32_t q_clamp  = (q_pos < S) ? q_pos : (S - 1);

    auto to_clamped_f16 = [](__hip_bfloat16 b) -> _Float16 {
        const float v = __bfloat162float(b);
        return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
    };

    // Preload Q [16, 128] into persistent FP16 registers for this wave
    f16x8 q_reg[8];
    const __hip_bfloat16* q_row_ptr =
        q_bf16 + (static_cast<int64_t>(q_clamp) * num_heads + q_h) * D;
    #pragma unroll
    for (int32_t ds = 0; ds < 8; ++ds) {
        const BF16Pack8 pq = *reinterpret_cast<const BF16Pack8*>(q_row_ptr + ds * 16 + half * 8);
        q_reg[ds] = {
            to_clamped_f16(pq.v[0]), to_clamped_f16(pq.v[1]),
            to_clamped_f16(pq.v[2]), to_clamped_f16(pq.v[3]),
            to_clamped_f16(pq.v[4]), to_clamped_f16(pq.v[5]),
            to_clamped_f16(pq.v[6]), to_clamped_f16(pq.v[7]),
        };
    }

    f32x8 o_acc[8];
    #pragma unroll
    for (int32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    const int32_t k_limit = causal ? ((q_base + 16 < S) ? (q_base + 16) : S) : S;
    const int32_t load_r  = tid >> 4;       // 0..15
    const int32_t load_c  = (tid & 15) * 8; // 0..120

    for (int32_t k_base = 0; k_base < k_limit; k_base += 16) {
        // Cooperative 256-thread coalesced 128-bit load of K[16, 128] and V[16, 128]
        const int32_t gk = k_base + load_r;
        f16x8 kv_zero = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                         static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                         static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                         static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
        f16x8 k_vec = kv_zero;
        f16x8 v_vec = kv_zero;
        if (gk < S) {
            const int64_t kv_off = (static_cast<int64_t>(gk) * num_kv_heads + kv_h) * D + load_c;
            const BF16Pack8 pk = *reinterpret_cast<const BF16Pack8*>(k_bf16 + kv_off);
            const BF16Pack8 pv = *reinterpret_cast<const BF16Pack8*>(v_bf16 + kv_off);
            k_vec = {
                to_clamped_f16(pk.v[0]), to_clamped_f16(pk.v[1]),
                to_clamped_f16(pk.v[2]), to_clamped_f16(pk.v[3]),
                to_clamped_f16(pk.v[4]), to_clamped_f16(pk.v[5]),
                to_clamped_f16(pk.v[6]), to_clamped_f16(pk.v[7]),
            };
            v_vec = {
                to_clamped_f16(pv.v[0]), to_clamped_f16(pv.v[1]),
                to_clamped_f16(pv.v[2]), to_clamped_f16(pv.v[3]),
                to_clamped_f16(pv.v[4]), to_clamped_f16(pv.v[5]),
                to_clamped_f16(pv.v[6]), to_clamped_f16(pv.v[7]),
            };
        }
        *reinterpret_cast<f16x8*>(&smem_k[load_r][load_c]) = k_vec;
        *reinterpret_cast<f16x8*>(&smem_v[load_r][load_c]) = v_vec;
        __syncthreads();

        if (valid_head) {
            // 1. Score S = K_tile[16, 128] @ Q_tile[16, 128]^T
            f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                f16x8 k_frag = *reinterpret_cast<const f16x8*>(&smem_k[idx16][ds * 16 + half * 8]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[ds], s_acc);
            }

            float s_val[8];
            float m_local = -1e30f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t kp = k_base + half * 8 + r;
                const bool ok = (kp < S) && (!causal || kp <= q_pos);
                const float sv = ok ? (s_acc[r] * scale_log2e) : -1e30f;
                s_val[r] = sv;
                m_local = fmaxf(m_local, sv);
            }
            const float m_tile = fmaxf(m_local, lane_xor16(m_local));

            const bool valid_tile = (m_tile > -1e25f);
            const float m_new = valid_tile ? fmaxf(m_i, m_tile) : m_i;
            const float alpha = valid_tile ? __builtin_amdgcn_exp2f(m_i - m_new) : 1.0f;
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i = m_new;

            f16x8 p_f16;
            float p_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = (valid_tile && s_val[r] > -1e25f) ? __builtin_amdgcn_exp2f(s_val[r] - m_i) : 0.0f;
                p_sum += p;
                p_f16[r] = static_cast<_Float16>(p);
            }
            l_i += p_sum + lane_xor16(p_sum);

            // 2. Output O += V^T[128, 16] @ P[16, 16]
            const int32_t k_sub = half * 8;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                const int32_t d_col = dt * 16 + idx16;
                f16x8 v_frag = {
                    smem_v[k_sub + 0][d_col],
                    smem_v[k_sub + 1][d_col],
                    smem_v[k_sub + 2][d_col],
                    smem_v[k_sub + 3][d_col],
                    smem_v[k_sub + 4][d_col],
                    smem_v[k_sub + 5][d_col],
                    smem_v[k_sub + 6][d_col],
                    smem_v[k_sub + 7][d_col],
                };
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    v_frag, p_f16, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (valid_head && q_pos < S) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __hip_bfloat16* out_row = out_bf16 + (static_cast<int64_t>(q_pos) * num_heads + q_h) * D;
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            BF16Pack8 po;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                po.v[r] = __float2bfloat16(o_acc[dt][r] * inv_l);
            }
            *reinterpret_cast<BF16Pack8*>(out_row + d_base) = po;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. SwiGLU Activation (separate gate & up BF16 -> BF16)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void swiglu_bf16_kernel(
    const __hip_bfloat16* __restrict__ gate_bf16,
    const __hip_bfloat16* __restrict__ up_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int64_t total_elems)
{
    const int64_t vec_idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 8;
    if (vec_idx + 8 <= total_elems) {
        BF16Pack8 pg = *reinterpret_cast<const BF16Pack8*>(gate_bf16 + vec_idx);
        BF16Pack8 pu = *reinterpret_cast<const BF16Pack8*>(up_bf16 + vec_idx);
        BF16Pack8 po;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __bfloat162float(pg.v[i]);
            const float u = __bfloat162float(pu.v[i]);
            const float silu = g / (1.0f + expf(-g));
            po.v[i] = __float2bfloat16(silu * u);
        }
        *reinterpret_cast<BF16Pack8*>(out_bf16 + vec_idx) = po;
        } else {
            for (int64_t i = vec_idx; i < total_elems; ++i) {
                const float g = __bfloat162float(gate_bf16[i]);
                const float u = __bfloat162float(up_bf16[i]);
                out_bf16[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
            }
        }
    }

constexpr int32_t kConvRotTileM = 128;
constexpr int32_t kConvRotTileK = 64;

__device__ __forceinline__ void had4_f32(float& x0, float& x1, float& x2, float& x3) {
    const float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    const float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3;
    x1 = s - 2.0f * a2;
    x2 = s - 2.0f * a1;
    x3 = s - 2.0f * a0;
}

__device__ __forceinline__ void wave32_convrot_f32(float (&x)[8], int32_t group_size) {
    if (group_size != 64 && group_size != 256) return;
    had4_f32(x[0], x[1], x[2], x[3]);
    had4_f32(x[4], x[5], x[6], x[7]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float lo = x[r], hi = x[r + 4];
        const float o_lo = lane_xor1(lo), o_hi = lane_xor1(hi);
        const float s = (lo + hi) + (o_lo + o_hi);
        x[r]     = s - 2.0f * o_hi;
        x[r + 4] = s - 2.0f * o_lo;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = x[i];
        float s = v + lane_xor2(v);
        s += lane_xor4(s);
        const float u_opp = lane_xor2(lane_xor4(v));
        const float out = s - 2.0f * u_opp;
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = x[i];
            float s = v + lane_xor8(v);
            s += lane_xor16(s);
            const float u_opp = lane_xor8(lane_xor16(v));
            x[i] = (s - 2.0f * u_opp) * 0.0625f;
        }
    }
}

__device__ __forceinline__ int8_t quant_i8_rn(float v, float row_scale) {
    float q = rintf(v / row_scale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int32_t>(q));
}

__device__ __forceinline__ void store_q_i8_vec8(
    int8_t* __restrict__ out_q_i8,
    int32_t row,
    int32_t col,
    int32_t K,
    bool tiled_a,
    const I8Pack8& pack)
{
    if (tiled_a && (K % kConvRotTileK == 0)) {
        const int32_t m_blk = row / kConvRotTileM;
        const int32_t m_in  = row % kConvRotTileM;
        const int32_t k_blk = col / kConvRotTileK;
        const int32_t k_in  = col % kConvRotTileK;
        const int32_t num_k_tiles = K / kConvRotTileK;
        const int64_t tile_base = (static_cast<int64_t>(m_blk) * num_k_tiles + k_blk) * (kConvRotTileM * kConvRotTileK);
        *reinterpret_cast<I8Pack8*>(out_q_i8 + tile_base + m_in * kConvRotTileK + k_in) = pack;
    } else {
        *reinterpret_cast<I8Pack8*>(out_q_i8 + static_cast<int64_t>(row) * K + col) = pack;
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_f32_convrot_quant_i8_kernel(
    const float* __restrict__ x_f32,
    const __hip_bfloat16* __restrict__ norm_w,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    float eps,
    bool tiled_a)
{
    __shared__ float s_red_sum[8];
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    if (row >= S) {
        I8Pack8 z{};
        for (int32_t col = tid * 8; col < K; col += 2048) {
            if (col + 8 <= K) store_q_i8_vec8(out_q_i8, row, col, K, tiled_a, z);
        }
        return;
    }

    const float* x_row = x_f32 + static_cast<int64_t>(row) * K;
    float sq_sum = 0.0f;
    for (int32_t col = tid * 8; col < K; col += 2048) {
        if (col + 8 <= K) {
            const float4 lo = *reinterpret_cast<const float4*>(x_row + col);
            const float4 hi = *reinterpret_cast<const float4*>(x_row + col + 4);
            sq_sum += lo.x * lo.x + lo.y * lo.y + lo.z * lo.z + lo.w * lo.w +
                      hi.x * hi.x + hi.y * hi.y + hi.z * hi.z + hi.w * hi.w;
        }
    }
    const float rstd = rsqrtf(block256_sum(sq_sum, s_red_sum, wave_id, lane) / static_cast<float>(K) + eps);

    auto load_norm_rot = [&](int32_t wave_col, float (&vals)[8]) {
        const bool active = (wave_col < K);
        const int32_t col = wave_col + lane * 8;
        if (active && col + 8 <= K) {
            const float4 lo = *reinterpret_cast<const float4*>(x_row + col);
            const float4 hi = *reinterpret_cast<const float4*>(x_row + col + 4);
            const BF16Pack8 pw = *reinterpret_cast<const BF16Pack8*>(norm_w + col);
            vals[0] = (lo.x * rstd) * __bfloat162float(pw.v[0]);
            vals[1] = (lo.y * rstd) * __bfloat162float(pw.v[1]);
            vals[2] = (lo.z * rstd) * __bfloat162float(pw.v[2]);
            vals[3] = (lo.w * rstd) * __bfloat162float(pw.v[3]);
            vals[4] = (hi.x * rstd) * __bfloat162float(pw.v[4]);
            vals[5] = (hi.y * rstd) * __bfloat162float(pw.v[5]);
            vals[6] = (hi.z * rstd) * __bfloat162float(pw.v[6]);
            vals[7] = (hi.w * rstd) * __bfloat162float(pw.v[7]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
        }
        if (active) wave32_convrot_f32(vals, group_size);
    };

    float local_max = 0.0f;
    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_norm_rot(wave_col, vals);
        if (wave_col + lane * 8 + 8 <= K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(vals[i]));
        }
    }
    const float row_scale = fmaxf(block256_max(local_max, s_red_max, wave_id, lane) / 127.0f, 1e-30f);
    if (tid == 0) out_scale_f32[row] = row_scale;

    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_norm_rot(wave_col, vals);
        const int32_t col = wave_col + lane * 8;
        if (col + 8 <= K) {
            I8Pack8 qp;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qp.v[i] = quant_i8_rn(vals[i], row_scale);
            store_q_i8_vec8(out_q_i8, row, col, K, tiled_a, qp);
        }
    }
}

__global__ __launch_bounds__(256)
void swiglu_convrot_quant_i8_kernel(
    const __hip_bfloat16* __restrict__ gate_bf16,
    const __hip_bfloat16* __restrict__ up_bf16,
    int8_t* __restrict__ out_q_i8,
    float* __restrict__ out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    bool tiled_a)
{
    __shared__ float s_red_max[8];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    if (row >= S) {
        I8Pack8 z{};
        for (int32_t col = tid * 8; col < K; col += 2048) {
            if (col + 8 <= K) store_q_i8_vec8(out_q_i8, row, col, K, tiled_a, z);
        }
        return;
    }

    const int64_t row_off = static_cast<int64_t>(row) * K;
    auto load_swiglu_rot = [&](int32_t wave_col, float (&vals)[8]) {
        const bool active = (wave_col < K);
        const int32_t col = wave_col + lane * 8;
        if (active && col + 8 <= K) {
            const BF16Pack8 pg = *reinterpret_cast<const BF16Pack8*>(gate_bf16 + row_off + col);
            const BF16Pack8 pu = *reinterpret_cast<const BF16Pack8*>(up_bf16 + row_off + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float g = __bfloat162float(pg.v[i]);
                const float u = __bfloat162float(pu.v[i]);
                vals[i] = (g / (1.0f + expf(-g))) * u;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
        }
        if (active) wave32_convrot_f32(vals, group_size);
    };

    float local_max = 0.0f;
    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_swiglu_rot(wave_col, vals);
        if (wave_col + lane * 8 + 8 <= K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(vals[i]));
        }
    }
    const float row_scale = fmaxf(block256_max(local_max, s_red_max, wave_id, lane) / 127.0f, 1e-30f);
    if (tid == 0) out_scale_f32[row] = row_scale;

    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t wave_col = base + wave_id * 256;
        float vals[8];
        load_swiglu_rot(wave_col, vals);
        const int32_t col = wave_col + lane * 8;
        if (col + 8 <= K) {
            I8Pack8 qp;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qp.v[i] = quant_i8_rn(vals[i], row_scale);
            store_q_i8_vec8(out_q_i8, row, col, K, tiled_a, qp);
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Vision Tower Kernels: F32->BF16, LayerNorm, GELU, 2D RoPE, Varlen WMMA Attn
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t n_elems)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n_elems) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ __launch_bounds__(256)
void bf16_to_f32_kernel(
    const __hip_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_elems)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n_elems) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

__global__ __launch_bounds__(256)
void layernorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ out,
    int32_t N,
    int32_t D,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
    __hip_bfloat16* o_row = out + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    for (int32_t col = tid; col < D; col += 256) {
        sum += __bfloat162float(x_row[col]);
    }
    const float mean = block256_sum(sum, s_red, wave_id, lane) / static_cast<float>(D);
    __syncthreads();

    float var_sum = 0.0f;
    for (int32_t col = tid; col < D; col += 256) {
        const float diff = __bfloat162float(x_row[col]) - mean;
        var_sum += diff * diff;
    }
    const float rstd = rsqrtf(block256_sum(var_sum, s_red, wave_id, lane) / static_cast<float>(D) + eps);

    for (int32_t col = tid; col < D; col += 256) {
        const float norm = (__bfloat162float(x_row[col]) - mean) * rstd;
        const float w = (weight != nullptr) ? __bfloat162float(weight[col]) : 1.0f;
        const float b = (bias != nullptr) ? __bfloat162float(bias[col]) : 0.0f;
        o_row[col] = __float2bfloat16(norm * w + b);
    }
}

__global__ __launch_bounds__(256)
void gelu_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ out,
    int64_t n_elems,
    bool approximate_tanh)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n_elems) return;
    const float v = __bfloat162float(x[idx]);
    float res = 0.0f;
    if (approximate_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        res = 0.5f * v * (1.0f + tanhf(inner));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        res = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    out[idx] = __float2bfloat16(res);
}

// Apply 2D split-half RoPE in-place to Q and K inside packed QKV [N, 3, num_heads, head_dim]
__global__ __launch_bounds__(256)
void vis_qkv_rope_bf16_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim)
{
    const int32_t half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(N) * 2 * num_heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_pairs) return;

    const int32_t d = static_cast<int32_t>(idx % half_dim);
    const int64_t rem1 = idx / half_dim;
    const int32_t h = static_cast<int32_t>(rem1 % num_heads);
    const int64_t rem2 = rem1 / num_heads;
    const int32_t qk = static_cast<int32_t>(rem2 & 1); // 0 = Q, 1 = K
    const int32_t n = static_cast<int32_t>(rem2 >> 1);

    const float c = cos_f32[static_cast<int64_t>(n) * half_dim + d];
    const float s = sin_f32[static_cast<int64_t>(n) * half_dim + d];

    const int64_t base = ((static_cast<int64_t>(n) * 3 + qk) * num_heads + h) * head_dim;
    const float x0 = __bfloat162float(qkv_bf16[base + d]);
    const float x1 = __bfloat162float(qkv_bf16[base + half_dim + d]);

    qkv_bf16[base + d]            = __float2bfloat16(x0 * c - x1 * s);
    qkv_bf16[base + half_dim + d] = __float2bfloat16(x1 * c + x0 * s);
}

__global__ __launch_bounds__(256)
void layernorm_f32_kernel(
    const float* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight_bf16,
    const __hip_bfloat16* __restrict__ bias_bf16,
    float* __restrict__ out,
    int32_t N,
    int32_t D,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const float* x_row = x + static_cast<int64_t>(row) * D;
    float* o_row = out + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    for (int32_t col = tid; col < D; col += 256) {
        sum += x_row[col];
    }
    const float mean = block256_sum(sum, s_red, wave_id, lane) / static_cast<float>(D);
    __syncthreads();

    float var_sum = 0.0f;
    for (int32_t col = tid; col < D; col += 256) {
        const float diff = x_row[col] - mean;
        var_sum += diff * diff;
    }
    const float rstd = rsqrtf(block256_sum(var_sum, s_red, wave_id, lane) / static_cast<float>(D) + eps);

    for (int32_t col = tid; col < D; col += 256) {
        const float norm = (x_row[col] - mean) * rstd;
        const float w = (weight_bf16 != nullptr) ? __bfloat162float(weight_bf16[col]) : 1.0f;
        const float b = (bias_bf16 != nullptr) ? __bfloat162float(bias_bf16[col]) : 0.0f;
        o_row[col] = norm * w + b;
    }
}

__global__ __launch_bounds__(256)
void gelu_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t n_elems,
    bool approximate_tanh)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n_elems) return;
    const float v = x[idx];
    float res = 0.0f;
    if (approximate_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        res = 0.5f * v * (1.0f + tanhf(inner));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        res = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    out[idx] = res;
}

__global__ __launch_bounds__(256)
void residual_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n_elems)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n_elems) {
        dst[idx] += src[idx];
    }
}

__global__ __launch_bounds__(256)
void vis_qkv_rope_f32_to_bf16_kernel(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    __hip_bfloat16* __restrict__ qkv_bf16,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim)
{
    const int32_t half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(N) * 3 * num_heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_pairs) return;

    const int32_t d = static_cast<int32_t>(idx % half_dim);
    const int64_t rem1 = idx / half_dim;
    const int32_t h = static_cast<int32_t>(rem1 % num_heads);
    const int64_t rem2 = rem1 / num_heads;
    const int32_t comp = static_cast<int32_t>(rem2 % 3); // 0 = Q, 1 = K, 2 = V
    const int32_t n = static_cast<int32_t>(rem2 / 3);

    const int64_t base = ((static_cast<int64_t>(n) * 3 + comp) * num_heads + h) * head_dim;
    const float x0 = qkv_f32[base + d];
    const float x1 = qkv_f32[base + half_dim + d];
    if (comp < 2) {
        const float c = cos_f32[static_cast<int64_t>(n) * half_dim + d];
        const float s = sin_f32[static_cast<int64_t>(n) * half_dim + d];
        qkv_bf16[base + d]            = __float2bfloat16(x0 * c - x1 * s);
        qkv_bf16[base + half_dim + d] = __float2bfloat16(x1 * c + x0 * s);
    } else {
        qkv_bf16[base + d]            = __float2bfloat16(x0);
        qkv_bf16[base + half_dim + d] = __float2bfloat16(x1);
    }
}

__global__ __launch_bounds__(256)
void vis_qkv_rope_f32_to_f16_kernel(
    const float* __restrict__ qkv_f32,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    _Float16* __restrict__ qkv_f16,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim)
{
    const int32_t half_dim = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(N) * 3 * num_heads * half_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_pairs) return;

    const int32_t d = static_cast<int32_t>(idx % half_dim);
    const int64_t rem1 = idx / half_dim;
    const int32_t h = static_cast<int32_t>(rem1 % num_heads);
    const int64_t rem2 = rem1 / num_heads;
    const int32_t comp = static_cast<int32_t>(rem2 % 3);
    const int32_t n = static_cast<int32_t>(rem2 / 3);

    const int64_t base = ((static_cast<int64_t>(n) * 3 + comp) * num_heads + h) * head_dim;
    const float x0 = qkv_f32[base + d];
    const float x1 = qkv_f32[base + half_dim + d];
    auto clamp_f16 = [](float v) -> _Float16 {
        return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
    };
    if (comp < 2) {
        const float c = cos_f32[static_cast<int64_t>(n) * half_dim + d];
        const float s = sin_f32[static_cast<int64_t>(n) * half_dim + d];
        qkv_f16[base + d]            = clamp_f16(x0 * c - x1 * s);
        qkv_f16[base + half_dim + d] = clamp_f16(x1 * c + x0 * s);
    } else {
        qkv_f16[base + d]            = clamp_f16(x0);
        qkv_f16[base + half_dim + d] = clamp_f16(x1);
    }
}

template <int MAX_TILES>
__global__ __launch_bounds__(256, 2)
void vis_varlen_attn_wmma_f16_to_f32_kernel(
    const _Float16* __restrict__ qkv_f16,
    float* __restrict__ out_f32,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs,
    int32_t num_heads,
    int32_t head_dim,
    float scale)
{
    constexpr int32_t LDS_STRIDE = 136;
    __shared__ _Float16 smem_k[16][LDS_STRIDE];
    __shared__ _Float16 smem_v[16][LDS_STRIDE];

    const int32_t q_macro = static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
    if (seq_idx >= num_seqs || h >= num_heads) return;

    const int32_t seq_start = cu_seqlens[seq_idx];
    const int32_t seq_end   = cu_seqlens[seq_idx + 1];
    const int32_t seq_len   = seq_end - seq_start;
    const int32_t q_macro_base = q_macro * 128;
    if (q_macro_base >= seq_len) return;

    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t q_pos_rel = q_macro_base + wave_id * 16 + idx16;
    const bool valid_q      = (q_pos_rel < seq_len);
    const int32_t q_global  = seq_start + (valid_q ? q_pos_rel : (seq_len - 1));
    const int32_t hd_stride = num_heads * head_dim;
    const int64_t qkv_row_stride = static_cast<int64_t>(3) * hd_stride;

    f16x8 q_reg[MAX_TILES];
    const _Float16* q_ptr = qkv_f16 + static_cast<int64_t>(q_global) * qkv_row_stride + h * head_dim;
    #pragma unroll
    for (int32_t ds = 0; ds < MAX_TILES; ++ds) {
        const int32_t d0 = ds * 16 + half * 8;
        q_reg[ds] = {
            (d0 + 0 < head_dim) ? q_ptr[d0 + 0] : static_cast<_Float16>(0.0f),
            (d0 + 1 < head_dim) ? q_ptr[d0 + 1] : static_cast<_Float16>(0.0f),
            (d0 + 2 < head_dim) ? q_ptr[d0 + 2] : static_cast<_Float16>(0.0f),
            (d0 + 3 < head_dim) ? q_ptr[d0 + 3] : static_cast<_Float16>(0.0f),
            (d0 + 4 < head_dim) ? q_ptr[d0 + 4] : static_cast<_Float16>(0.0f),
            (d0 + 5 < head_dim) ? q_ptr[d0 + 5] : static_cast<_Float16>(0.0f),
            (d0 + 6 < head_dim) ? q_ptr[d0 + 6] : static_cast<_Float16>(0.0f),
            (d0 + 7 < head_dim) ? q_ptr[d0 + 7] : static_cast<_Float16>(0.0f),
        };
    }

    f32x8 o_acc[MAX_TILES];
    #pragma unroll
    for (int32_t dt = 0; dt < MAX_TILES; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;
    const int32_t load_r = tid >> 4;
    const int32_t load_c = (tid & 15) * 8;
    const _Float16* kv_head_base = qkv_f16 + static_cast<int64_t>(seq_start) * qkv_row_stride + hd_stride + h * head_dim;

    for (int32_t k_rel = 0; k_rel < seq_len; k_rel += 16) {
        const int32_t k_pos_rel = k_rel + load_r;
        if (k_pos_rel < seq_len && load_c < head_dim) {
            const _Float16* k_src = kv_head_base + static_cast<int64_t>(k_pos_rel) * qkv_row_stride;
            const _Float16* v_src = k_src + hd_stride;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t c = load_c + i;
                smem_k[load_r][c] = (c < head_dim) ? k_src[c] : static_cast<_Float16>(0.0f);
                smem_v[load_r][c] = (c < head_dim) ? v_src[c] : static_cast<_Float16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_k[load_r][load_c + i] = static_cast<_Float16>(0.0f);
                smem_v[load_r][load_c + i] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        if (q_macro_base + wave_id * 16 < seq_len) {
            f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int32_t ds = 0; ds < MAX_TILES; ++ds) {
                f16x8 k_frag = *reinterpret_cast<const f16x8*>(&smem_k[idx16][ds * 16 + half * 8]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[ds], s_acc);
            }

            float s_val[8];
            float m_local = -1e30f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t kp = k_rel + half * 8 + r;
                const float sv = (kp < seq_len) ? (s_acc[r] * scale_log2e) : -1e30f;
                s_val[r] = sv;
                m_local = fmaxf(m_local, sv);
            }
            const float m_tile = fmaxf(m_local, lane_xor16(m_local));

            const bool valid_tile = (m_tile > -1e25f);
            const float m_new = valid_tile ? fmaxf(m_i, m_tile) : m_i;
            const float alpha = valid_tile ? __builtin_amdgcn_exp2f(m_i - m_new) : 1.0f;
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < MAX_TILES; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i = m_new;

            f16x8 p_f16;
            float p_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = (valid_tile && s_val[r] > -1e25f) ? __builtin_amdgcn_exp2f(s_val[r] - m_i) : 0.0f;
                p_sum += p;
                p_f16[r] = static_cast<_Float16>(p);
            }
            l_i += p_sum + lane_xor16(p_sum);

            const int32_t k_sub = half * 8;
            #pragma unroll
            for (int32_t dt = 0; dt < MAX_TILES; ++dt) {
                const int32_t d_col = dt * 16 + idx16;
                f16x8 v_frag = {
                    smem_v[k_sub + 0][d_col],
                    smem_v[k_sub + 1][d_col],
                    smem_v[k_sub + 2][d_col],
                    smem_v[k_sub + 3][d_col],
                    smem_v[k_sub + 4][d_col],
                    smem_v[k_sub + 5][d_col],
                    smem_v[k_sub + 6][d_col],
                    smem_v[k_sub + 7][d_col],
                };
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_f16, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* out_row = out_f32 + static_cast<int64_t>(q_global) * hd_stride + h * head_dim;
        #pragma unroll
        for (int32_t dt = 0; dt < MAX_TILES; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            if (d_base < head_dim) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (d_base + r < head_dim) {
                        out_row[d_base + r] = o_acc[dt][r] * inv_l;
                    }
                }
            }
        }
    }
}

// Native gfx1201 Wave32 WMMA Bidirectional Varlen Vision Attention (supports arbitrary head_dim <= 128, e.g. 72)
// Grid: (ceil(max_seq_len / 128), num_heads, num_seqs), Block: 256 threads (8 Wave32s).
// All 8 waves share the same (seq_idx, head) and process 8x16 = 128 query tokens, reusing K/V LDS 8x.
__global__ __launch_bounds__(256, 2)
void vis_varlen_attn_wmma_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs,
    int32_t num_heads,
    int32_t head_dim,
    float scale)
{
    constexpr int32_t LDS_STRIDE = 136;
    __shared__ __bf16 smem_k[16][LDS_STRIDE];
    __shared__ __bf16 smem_v[16][LDS_STRIDE];

    const int32_t q_macro = static_cast<int32_t>(blockIdx.x);
    const int32_t h       = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
    if (seq_idx >= num_seqs || h >= num_heads) return;

    const int32_t seq_start = cu_seqlens[seq_idx];
    const int32_t seq_end   = cu_seqlens[seq_idx + 1];
    const int32_t seq_len   = seq_end - seq_start;
    const int32_t q_macro_base = q_macro * 128;
    if (q_macro_base >= seq_len) return;

    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane    = tid & 31;
    const int32_t half    = lane >> 4;
    const int32_t idx16   = lane & 15;

    const int32_t q_pos_rel = q_macro_base + wave_id * 16 + idx16;
    const bool valid_q      = (q_pos_rel < seq_len);
    const int32_t q_global  = seq_start + (valid_q ? q_pos_rel : (seq_len - 1));
    const int32_t hd_stride = num_heads * head_dim;
    const int64_t qkv_row_stride = static_cast<int64_t>(3) * hd_stride;

    bf16x8 q_reg[8];
    const __bf16* q_ptr = reinterpret_cast<const __bf16*>(
        qkv_bf16 + static_cast<int64_t>(q_global) * qkv_row_stride + h * head_dim);
    #pragma unroll
    for (int32_t ds = 0; ds < 8; ++ds) {
        const int32_t d0 = ds * 16 + half * 8;
        q_reg[ds] = {
            (d0 + 0 < head_dim) ? q_ptr[d0 + 0] : static_cast<__bf16>(0.0f),
            (d0 + 1 < head_dim) ? q_ptr[d0 + 1] : static_cast<__bf16>(0.0f),
            (d0 + 2 < head_dim) ? q_ptr[d0 + 2] : static_cast<__bf16>(0.0f),
            (d0 + 3 < head_dim) ? q_ptr[d0 + 3] : static_cast<__bf16>(0.0f),
            (d0 + 4 < head_dim) ? q_ptr[d0 + 4] : static_cast<__bf16>(0.0f),
            (d0 + 5 < head_dim) ? q_ptr[d0 + 5] : static_cast<__bf16>(0.0f),
            (d0 + 6 < head_dim) ? q_ptr[d0 + 6] : static_cast<__bf16>(0.0f),
            (d0 + 7 < head_dim) ? q_ptr[d0 + 7] : static_cast<__bf16>(0.0f),
        };
    }

    f32x8 o_acc[8];
    #pragma unroll
    for (int32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;
    const int32_t load_r = tid >> 4;       // 0..15
    const int32_t load_c = (tid & 15) * 8; // 0..120

    for (int32_t k_rel = 0; k_rel < seq_len; k_rel += 16) {
        const int32_t k_pos_rel = k_rel + load_r;
        if (k_pos_rel < seq_len && load_c < head_dim) {
            const int32_t gk = seq_start + k_pos_rel;
            const __bf16* k_src = reinterpret_cast<const __bf16*>(
                qkv_bf16 + static_cast<int64_t>(gk) * qkv_row_stride + hd_stride + h * head_dim);
            const __bf16* v_src = reinterpret_cast<const __bf16*>(
                qkv_bf16 + static_cast<int64_t>(gk) * qkv_row_stride + 2 * hd_stride + h * head_dim);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t c = load_c + i;
                smem_k[load_r][c] = (c < head_dim) ? k_src[c] : static_cast<__bf16>(0.0f);
                smem_v[load_r][c] = (c < head_dim) ? v_src[c] : static_cast<__bf16>(0.0f);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_k[load_r][load_c + i] = static_cast<__bf16>(0.0f);
                smem_v[load_r][load_c + i] = static_cast<__bf16>(0.0f);
            }
        }
        __syncthreads();

        if (q_macro_base + wave_id * 16 < seq_len) {
            f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int32_t ds = 0; ds < 8; ++ds) {
                if (ds * 16 < head_dim) {
                    bf16x8 k_frag = *reinterpret_cast<const bf16x8*>(&smem_k[idx16][ds * 16 + half * 8]);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k_frag, q_reg[ds], s_acc);
                }
            }

            float s_val[8];
            float m_local = -1e30f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t kp = k_rel + half * 8 + r;
                const float sv = (kp < seq_len) ? (s_acc[r] * scale_log2e) : -1e30f;
                s_val[r] = sv;
                m_local = fmaxf(m_local, sv);
            }
            const float m_tile = fmaxf(m_local, lane_xor16(m_local));

            const bool valid_tile = (m_tile > -1e25f);
            const float m_new = valid_tile ? fmaxf(m_i, m_tile) : m_i;
            const float alpha = valid_tile ? __builtin_amdgcn_exp2f(m_i - m_new) : 1.0f;
            l_i *= alpha;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                o_acc[dt] *= alpha;
            }
            m_i = m_new;

            bf16x8 p_bf16;
            float p_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = (valid_tile && s_val[r] > -1e25f) ? __builtin_amdgcn_exp2f(s_val[r] - m_i) : 0.0f;
                p_sum += p;
                p_bf16[r] = static_cast<__bf16>(p);
            }
            l_i += p_sum + lane_xor16(p_sum);

            const int32_t k_sub = half * 8;
            #pragma unroll
            for (int32_t dt = 0; dt < 8; ++dt) {
                if (dt * 16 < head_dim) {
                    const int32_t d_col = dt * 16 + idx16;
                    bf16x8 v_frag = {
                        smem_v[k_sub + 0][d_col],
                        smem_v[k_sub + 1][d_col],
                        smem_v[k_sub + 2][d_col],
                        smem_v[k_sub + 3][d_col],
                        smem_v[k_sub + 4][d_col],
                        smem_v[k_sub + 5][d_col],
                        smem_v[k_sub + 6][d_col],
                        smem_v[k_sub + 7][d_col],
                    };
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        v_frag, p_bf16, o_acc[dt]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __hip_bfloat16* out_row = out_bf16 + static_cast<int64_t>(q_global) * hd_stride + h * head_dim;
        #pragma unroll
        for (int32_t dt = 0; dt < 8; ++dt) {
            const int32_t d_base = dt * 16 + half * 8;
            if (d_base + 8 <= head_dim) {
                BF16Pack8 po;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    po.v[r] = __float2bfloat16(o_acc[dt][r] * inv_l);
                }
                *reinterpret_cast<BF16Pack8*>(out_row + d_base) = po;
            } else if (d_base < head_dim) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (d_base + r < head_dim) {
                        out_row[d_base + r] = __float2bfloat16(o_acc[dt][r] * inv_l);
                    }
                }
            }
        }
    }
}

} // namespace

void launch_embed_lookup_bf16(
    const __hip_bfloat16* embed_weight,
    const int32_t* token_ids,
    __hip_bfloat16* out_hidden,
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size,
    hipStream_t stream)
{
    if (S <= 0 || vocab_size <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(embed_lookup_bf16_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
        embed_weight, token_ids, out_hidden, S, vocab_size, hidden_size);
}

void launch_embed_lookup_bf16_to_f32(
    const __hip_bfloat16* embed_weight,
    const int32_t* token_ids,
    float* out_hidden_f32,
    int32_t S,
    int32_t vocab_size,
    int32_t hidden_size,
    hipStream_t stream)
{
    if (S <= 0 || vocab_size <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(embed_lookup_bf16_to_f32_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
        embed_weight, token_ids, out_hidden_f32, S, vocab_size, hidden_size);
}

void launch_vision_scatter_or_inject_bf16(
    __hip_bfloat16* seq_hidden,
    const __hip_bfloat16* vis_embeds,
    const int32_t* seq_positions,
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate,
    hipStream_t stream)
{
    if (num_vis_tokens <= 0 || S <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(vision_scatter_or_inject_bf16_kernel,
        dim3(static_cast<uint32_t>(num_vis_tokens)), dim3(256), 0, stream,
        seq_hidden, vis_embeds, seq_positions, num_vis_tokens, S, hidden_size, accumulate);
}

void launch_vision_scatter_or_inject_f32(
    float* seq_hidden_f32,
    const float* vis_embeds_f32,
    const int32_t* seq_positions,
    int32_t num_vis_tokens,
    int32_t S,
    int32_t hidden_size,
    bool accumulate,
    hipStream_t stream)
{
    if (num_vis_tokens <= 0 || S <= 0 || hidden_size <= 0) return;
    hipLaunchKernelGGL(vision_scatter_or_inject_f32_kernel,
        dim3(static_cast<uint32_t>(num_vis_tokens)), dim3(256), 0, stream,
        seq_hidden_f32, vis_embeds_f32, seq_positions, num_vis_tokens, S, hidden_size, accumulate);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* out,
    int32_t S,
    int32_t K,
    float eps,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0) return;
    hipLaunchKernelGGL(rmsnorm_bf16_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
        x, weight, out, S, K, eps);
}

void launch_rmsnorm_f32_to_bf16(
    const float* x_f32,
    const __hip_bfloat16* weight,
    __hip_bfloat16* out,
    int32_t S,
    int32_t K,
    float eps,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0) return;
    hipLaunchKernelGGL(rmsnorm_f32_to_bf16_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
        x_f32, weight, out, S, K, eps);
}

void launch_residual_add_bf16(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    int32_t S,
    int32_t K,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * K;
    if (total <= 0) return;
    const int64_t vecs = (total + 7) / 8;
    const uint32_t grid = static_cast<uint32_t>((vecs + 255) / 256);
    hipLaunchKernelGGL(residual_add_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        x, delta, total);
}

void launch_residual_add_bf16_to_f32(
    float* x_f32,
    const __hip_bfloat16* delta,
    int32_t S,
    int32_t K,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * K;
    if (total <= 0) return;
    const int64_t vecs = (total + 7) / 8;
    const uint32_t grid = static_cast<uint32_t>((vecs + 255) / 256);
    hipLaunchKernelGGL(residual_add_bf16_to_f32_kernel,
        dim3(grid), dim3(256), 0, stream,
        x_f32, delta, total);
}

void launch_qk_rmsnorm_mrope_bf16(
    __hip_bfloat16* q_bf16,
    __hip_bfloat16* k_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float eps,
    hipStream_t stream)
{
    if (S <= 0 || head_dim != 128) return;
    hipLaunchKernelGGL(qk_rmsnorm_mrope_d128_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream,
        q_bf16, k_bf16, q_norm_w, k_norm_w, cos_f32, sin_f32, S, num_heads, num_kv_heads, eps);
}

void launch_build_mrope_cos_sin_f32(
    const int64_t* position_ids_3xs,
    float* cos_out,
    float* sin_out,
    int32_t S,
    int32_t head_dim,
    float rope_theta,
    int32_t sec0,
    int32_t sec1,
    int32_t sec2,
    bool interleaved,
    hipStream_t stream)
{
    if (S <= 0 || head_dim <= 0) return;
    hipLaunchKernelGGL(build_mrope_cos_sin_f32_kernel,
        dim3(static_cast<uint32_t>(S)), dim3(128), 0, stream,
        position_ids_3xs, cos_out, sin_out, S, head_dim, rope_theta, sec0, sec1, sec2, interleaved);
}

void launch_gqa_causal_attn_wmma_bf16(
    const __hip_bfloat16* q_bf16,
    const __hip_bfloat16* k_bf16,
    const __hip_bfloat16* v_bf16,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t num_heads,
    int32_t num_kv_heads,
    float scale,
    bool causal,
    hipStream_t stream)
{
    if (S <= 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) return;
    const int32_t gqa_ratio = num_heads / num_kv_heads;
    const uint32_t q_tiles = static_cast<uint32_t>((S + 15) / 16);
    const uint32_t g_blks  = static_cast<uint32_t>((gqa_ratio + 7) / 8);
    dim3 grid(q_tiles, static_cast<uint32_t>(num_kv_heads), g_blks);
    hipLaunchKernelGGL(gqa_causal_attn_wmma_d128_kernel,
        grid, dim3(256), 0, stream,
        q_bf16, k_bf16, v_bf16, out_bf16, S, num_heads, num_kv_heads, gqa_ratio, scale, causal);
}

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_bf16,
    const __hip_bfloat16* up_bf16,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t I,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * I;
    if (total <= 0) return;
    const int64_t vecs = (total + 7) / 8;
    const uint32_t grid = static_cast<uint32_t>((vecs + 255) / 256);
    hipLaunchKernelGGL(swiglu_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        gate_bf16, up_bf16, out_bf16, total);
}

void launch_rmsnorm_f32_convrot_quant_i8(
    const float* x_f32,
    const __hip_bfloat16* norm_w,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    float eps,
    bool tiled_a,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0) return;
    const int32_t grid_rows = tiled_a ? (((S + kConvRotTileM - 1) / kConvRotTileM) * kConvRotTileM) : S;
    hipLaunchKernelGGL(rmsnorm_f32_convrot_quant_i8_kernel,
        dim3(static_cast<uint32_t>(grid_rows)), dim3(256), 0, stream,
        x_f32, norm_w, out_q_i8, out_scale_f32, S, K, group_size, eps, tiled_a);
}

void launch_swiglu_convrot_quant_i8(
    const __hip_bfloat16* gate_bf16,
    const __hip_bfloat16* up_bf16,
    int8_t* out_q_i8,
    float* out_scale_f32,
    int32_t S,
    int32_t K,
    int32_t group_size,
    bool tiled_a,
    hipStream_t stream)
{
    if (S <= 0 || K <= 0) return;
    const int32_t grid_rows = tiled_a ? (((S + kConvRotTileM - 1) / kConvRotTileM) * kConvRotTileM) : S;
    hipLaunchKernelGGL(swiglu_convrot_quant_i8_kernel,
        dim3(static_cast<uint32_t>(grid_rows)), dim3(256), 0, stream,
        gate_bf16, up_bf16, out_q_i8, out_scale_f32, S, K, group_size, tiled_a);
}

void launch_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t n_elems,
    hipStream_t stream)
{
    if (n_elems <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((n_elems + 255) / 256);
    hipLaunchKernelGGL(f32_to_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        src, dst, n_elems);
}

void launch_bf16_to_f32(
    const __hip_bfloat16* src,
    float* dst,
    int64_t n_elems,
    hipStream_t stream)
{
    if (n_elems <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((n_elems + 255) / 256);
    hipLaunchKernelGGL(bf16_to_f32_kernel,
        dim3(grid), dim3(256), 0, stream,
        src, dst, n_elems);
}

void launch_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const __hip_bfloat16* bias,
    __hip_bfloat16* out,
    int32_t N,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(layernorm_bf16_kernel,
        dim3(static_cast<uint32_t>(N)), dim3(256), 0, stream,
        x, weight, bias, out, N, D, eps);
}

void launch_layernorm_f32(
    const float* x,
    const __hip_bfloat16* weight_bf16,
    const __hip_bfloat16* bias_bf16,
    float* out,
    int32_t N,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(layernorm_f32_kernel,
        dim3(static_cast<uint32_t>(N)), dim3(256), 0, stream,
        x, weight_bf16, bias_bf16, out, N, D, eps);
}

void launch_gelu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* out,
    int64_t n_elems,
    bool approximate_tanh,
    hipStream_t stream)
{
    if (n_elems <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((n_elems + 255) / 256);
    hipLaunchKernelGGL(gelu_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        x, out, n_elems, approximate_tanh);
}

void launch_gelu_f32(
    const float* x,
    float* out,
    int64_t n_elems,
    bool approximate_tanh,
    hipStream_t stream)
{
    if (n_elems <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((n_elems + 255) / 256);
    hipLaunchKernelGGL(gelu_f32_kernel,
        dim3(grid), dim3(256), 0, stream,
        x, out, n_elems, approximate_tanh);
}

void launch_residual_add_f32(
    float* dst,
    const float* src,
    int32_t rows,
    int32_t cols,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(residual_add_f32_kernel,
        dim3(grid), dim3(256), 0, stream,
        dst, src, total);
}

void launch_vis_qkv_rope_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream)
{
    const int64_t total_pairs = static_cast<int64_t>(N) * 2 * num_heads * (head_dim >> 1);
    if (total_pairs <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((total_pairs + 255) / 256);
    hipLaunchKernelGGL(vis_qkv_rope_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        qkv_bf16, cos_f32, sin_f32, N, num_heads, head_dim);
}

void launch_vis_qkv_rope_f32_to_bf16(
    const float* qkv_f32,
    const float* cos_f32,
    const float* sin_f32,
    __hip_bfloat16* qkv_bf16,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream)
{
    const int64_t total_pairs = static_cast<int64_t>(N) * 3 * num_heads * (head_dim >> 1);
    if (total_pairs <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((total_pairs + 255) / 256);
    hipLaunchKernelGGL(vis_qkv_rope_f32_to_bf16_kernel,
        dim3(grid), dim3(256), 0, stream,
        qkv_f32, cos_f32, sin_f32, qkv_bf16, N, num_heads, head_dim);
}

void launch_vis_varlen_attn_wmma_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    const int32_t* cu_seqlens_dev,
    int32_t num_seqs,
    int32_t max_seq_len,
    int32_t num_heads,
    int32_t head_dim,
    float scale,
    hipStream_t stream)
{
    if (num_seqs <= 0 || max_seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 128) return;
    const uint32_t q_macro_tiles = static_cast<uint32_t>((max_seq_len + 127) / 128);
    dim3 grid(q_macro_tiles, static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs));
    hipLaunchKernelGGL(vis_varlen_attn_wmma_kernel,
        grid, dim3(256), 0, stream,
        qkv_bf16, out_bf16, cu_seqlens_dev, num_seqs, num_heads, head_dim, scale);
}

void launch_vis_qkv_rope_f32_to_f16(
    const float* qkv_f32,
    const float* cos_f32,
    const float* sin_f32,
    void* qkv_f16,
    int32_t N,
    int32_t num_heads,
    int32_t head_dim,
    hipStream_t stream)
{
    const int64_t total_pairs = static_cast<int64_t>(N) * 3 * num_heads * (head_dim >> 1);
    if (total_pairs <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((total_pairs + 255) / 256);
    hipLaunchKernelGGL(vis_qkv_rope_f32_to_f16_kernel,
        dim3(grid), dim3(256), 0, stream,
        qkv_f32, cos_f32, sin_f32, static_cast<_Float16*>(qkv_f16), N, num_heads, head_dim);
}

void launch_vis_varlen_attn_wmma_f16_to_f32(
    const void* qkv_f16,
    float* out_f32,
    const int32_t* cu_seqlens_dev,
    int32_t num_seqs,
    int32_t max_seq_len,
    int32_t num_heads,
    int32_t head_dim,
    float scale,
    hipStream_t stream)
{
    if (num_seqs <= 0 || max_seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim > 128) return;
    const uint32_t q_macro_tiles = static_cast<uint32_t>((max_seq_len + 127) / 128);
    dim3 grid(q_macro_tiles, static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs));
    if (head_dim <= 80) {
        hipLaunchKernelGGL((vis_varlen_attn_wmma_f16_to_f32_kernel<5>),
            grid, dim3(256), 0, stream,
            static_cast<const _Float16*>(qkv_f16), out_f32, cu_seqlens_dev, num_seqs, num_heads, head_dim, scale);
    } else {
        hipLaunchKernelGGL((vis_varlen_attn_wmma_f16_to_f32_kernel<8>),
            grid, dim3(256), 0, stream,
            static_cast<const _Float16*>(qkv_f16), out_f32, cu_seqlens_dev, num_seqs, num_heads, head_dim, scale);
    }
}

namespace {
__global__ __launch_bounds__(256)
void ab_find_max_scale_kernel(const float* __restrict__ row_scales, float* __restrict__ max_out, int32_t S) {
    __shared__ float s_red[8];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;
    float m = 1e-30f;
    for (int32_t r = tid; r < S; r += 256) {
        m = fmaxf(m, row_scales[r]);
    }
    m = fmaxf(m, lane_xor1(m));
    m = fmaxf(m, lane_xor2(m));
    m = fmaxf(m, lane_xor4(m));
    m = fmaxf(m, lane_xor8(m));
    m = fmaxf(m, lane_xor16(m));
    if (lane == 0) s_red[wave_id] = m;
    __syncthreads();
    float wm = (lane < 8) ? s_red[lane] : 1e-30f;
    wm = fmaxf(wm, lane_xor1(wm));
    wm = fmaxf(wm, lane_xor2(wm));
    wm = fmaxf(wm, lane_xor4(wm));
    if (tid == 0) max_out[0] = wm;
}

__global__ __launch_bounds__(256)
void ab_requant_untiled_i8_kernel(int8_t* __restrict__ q_i8, const float* __restrict__ row_scales, const float* __restrict__ max_s_ptr, int32_t S, int32_t K) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;
    const float ratio = row_scales[row] / fmaxf(max_s_ptr[0], 1e-30f);
    int8_t* rptr = q_i8 + static_cast<int64_t>(row) * K;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < K; c += 256) {
        float v = rintf(static_cast<float>(rptr[c]) * ratio);
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        rptr[c] = static_cast<int8_t>(static_cast<int32_t>(v));
    }
}

__global__ __launch_bounds__(256)
void ab_fill_max_scale_kernel(float* __restrict__ row_scales, const float* __restrict__ max_s_ptr, int32_t S) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (idx < S) row_scales[idx] = max_s_ptr[0];
}

__device__ __forceinline__ void ab_had4(float& x0, float& x1, float& x2, float& x3) {
    float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3;
    x1 = s - 2.0f * a2;
    x2 = s - 2.0f * a1;
    x3 = s - 2.0f * a0;
}

__device__ __forceinline__ void ab_wave32_convrot(float (&x)[8], int32_t group_size) {
    ab_had4(x[0], x[1], x[2], x[3]);
    ab_had4(x[4], x[5], x[6], x[7]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float lo = x[r], hi = x[r + 4];
        float o_lo = lane_xor1(lo), o_hi = lane_xor1(hi);
        float s = (lo + hi) + (o_lo + o_hi);
        x[r]     = s - 2.0f * o_hi;
        x[r + 4] = s - 2.0f * o_lo;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i];
        float s = v + lane_xor2(v);
        s += lane_xor4(s);
        float u_opp = lane_xor2(lane_xor4(v));
        float out = s - 2.0f * u_opp;
        x[i] = (group_size == 64) ? (out * 0.125f) : out;
    }
    if (group_size == 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = x[i];
            float s = v + lane_xor8(v);
            s += lane_xor16(s);
            float u_opp = lane_xor8(lane_xor16(v));
            x[i] = (s - 2.0f * u_opp) * 0.0625f;
        }
    }
}

__global__ __launch_bounds__(256)
void ab_convrot_bf16_kernel(const __hip_bfloat16* __restrict__ x_in, __hip_bfloat16* __restrict__ x_out, int32_t S, int32_t K, int32_t gs) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= S) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t base = 0; base < K; base += 2048) {
        const int32_t col = base + tid * 8;
        float regs[8] = {0,0,0,0,0,0,0,0};
        if (col + 8 <= K) {
            BF16Pack8 px = *reinterpret_cast<const BF16Pack8*>(x_in + static_cast<int64_t>(row) * K + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) regs[i] = __bfloat162float(px.v[i]);
        }
        ab_wave32_convrot(regs, gs);
        if (col + 8 <= K) {
            BF16Pack8 po;
            #pragma unroll
            for (int i = 0; i < 8; ++i) po.v[i] = __float2bfloat16(regs[i]);
            *reinterpret_cast<BF16Pack8*>(x_out + static_cast<int64_t>(row) * K + col) = po;
        }
    }
}

__global__ __launch_bounds__(256)
void ab_dequant_i8_to_bf16_kernel(const int8_t* __restrict__ w_i8, const float* __restrict__ w_scale, __hip_bfloat16* __restrict__ w_bf16, int64_t n_elems, int32_t K, bool per_chan) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n_elems) {
        const float sc = per_chan ? w_scale[idx / K] : w_scale[0];
        w_bf16[idx] = __float2bfloat16(static_cast<float>(w_i8[idx]) * sc);
    }
}

__global__ __launch_bounds__(32)
void ab_vis_varlen_attn_f32_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs, int32_t num_heads, int32_t head_dim, float scale)
{
    const int32_t q_rel = static_cast<int32_t>(blockIdx.x);
    const int32_t h     = static_cast<int32_t>(blockIdx.y);
    const int32_t seq_i = static_cast<int32_t>(blockIdx.z);
    if (seq_i >= num_seqs || h >= num_heads) return;
    const int32_t seq_start = cu_seqlens[seq_i];
    const int32_t seq_len   = cu_seqlens[seq_i + 1] - seq_start;
    if (q_rel >= seq_len) return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t hd_stride = num_heads * head_dim;
    const int64_t qkv_stride = static_cast<int64_t>(3) * hd_stride;
    const int32_t q_glob = seq_start + q_rel;
    const __hip_bfloat16* q_ptr = qkv_bf16 + static_cast<int64_t>(q_glob) * qkv_stride + h * head_dim;
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t d = lane + j * 32;
        if (d < head_dim) qv[j] = __bfloat162float(q_ptr[d]);
    }
    float m_i = -1e30f, l_i = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t kr = 0; kr < seq_len; ++kr) {
        const int32_t kg = seq_start + kr;
        const __hip_bfloat16* k_ptr = qkv_bf16 + static_cast<int64_t>(kg) * qkv_stride + hd_stride + h * head_dim;
        const __hip_bfloat16* v_ptr = qkv_bf16 + static_cast<int64_t>(kg) * qkv_stride + 2 * hd_stride + h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t d = lane + j * 32;
            if (d < head_dim) dot += qv[j] * __bfloat162float(k_ptr[d]);
        }
        const float s = wave32_sum(dot) * scale;
        const float m_new = fmaxf(m_i, s);
        const float alpha = expf(m_i - m_new);
        const float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int32_t d = lane + j * 32;
            const float vv = (d < head_dim) ? __bfloat162float(v_ptr[d]) : 0.0f;
            o_acc[j] = o_acc[j] * alpha + p * vv;
        }
        m_i = m_new;
    }
    __hip_bfloat16* out_ptr = out_bf16 + static_cast<int64_t>(q_glob) * hd_stride + h * head_dim;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t d = lane + j * 32;
        if (d < head_dim) out_ptr[d] = __float2bfloat16(o_acc[j] * inv_l);
    }
}

__global__ __launch_bounds__(32)
void ab_gqa_causal_attn_f32_kernel(
    const __hip_bfloat16* __restrict__ q_bf16,
    const __hip_bfloat16* __restrict__ k_bf16,
    const __hip_bfloat16* __restrict__ v_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t gqa_ratio, float scale)
{
    const int32_t q_pos = static_cast<int32_t>(blockIdx.x);
    const int32_t q_h   = static_cast<int32_t>(blockIdx.y);
    if (q_pos >= S || q_h >= num_heads) return;
    const int32_t kv_h = q_h / gqa_ratio;
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t D = 128;
    const __hip_bfloat16* q_ptr = q_bf16 + (static_cast<int64_t>(q_pos) * num_heads + q_h) * D;
    float qv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = __bfloat162float(q_ptr[lane + j * 32]);
    float m_i = -1e30f, l_i = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t kp = 0; kp <= q_pos; ++kp) {
        const int64_t kv_off = (static_cast<int64_t>(kp) * num_kv_heads + kv_h) * D;
        const __hip_bfloat16* k_ptr = k_bf16 + kv_off;
        const __hip_bfloat16* v_ptr = v_bf16 + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += qv[j] * __bfloat162float(k_ptr[lane + j * 32]);
        const float s = wave32_sum(dot) * scale;
        const float m_new = fmaxf(m_i, s);
        const float alpha = expf(m_i - m_new);
        const float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o_acc[j] = o_acc[j] * alpha + p * __bfloat162float(v_ptr[lane + j * 32]);
        }
        m_i = m_new;
    }
    __hip_bfloat16* out_ptr = out_bf16 + (static_cast<int64_t>(q_pos) * num_heads + q_h) * D;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) out_ptr[lane + j * 32] = __float2bfloat16(o_acc[j] * inv_l);
}
} // namespace

void launch_ab_requant_tensorwise_untiled(int8_t* q_i8, float* row_scales, float* scratch_max_f32, int32_t S, int32_t K, hipStream_t stream) {
    if (S <= 0 || K <= 0) return;
    hipLaunchKernelGGL(ab_find_max_scale_kernel, dim3(1), dim3(256), 0, stream, row_scales, scratch_max_f32, S);
    hipLaunchKernelGGL(ab_requant_untiled_i8_kernel, dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream, q_i8, row_scales, scratch_max_f32, S, K);
    hipLaunchKernelGGL(ab_fill_max_scale_kernel, dim3(static_cast<uint32_t>((S + 255) / 256)), dim3(256), 0, stream, row_scales, scratch_max_f32, S);
}

void launch_ab_convrot_bf16(const __hip_bfloat16* x_in, __hip_bfloat16* x_out, int32_t S, int32_t K, int32_t gs, hipStream_t stream) {
    if (S <= 0 || K <= 0) return;
    hipLaunchKernelGGL(ab_convrot_bf16_kernel, dim3(static_cast<uint32_t>(S)), dim3(256), 0, stream, x_in, x_out, S, K, gs);
}

void launch_ab_dequant_i8_to_bf16(const int8_t* w_i8, const float* w_scale, __hip_bfloat16* w_bf16, int32_t N, int32_t K, bool per_chan, hipStream_t stream) {
    const int64_t n_el = static_cast<int64_t>(N) * K;
    if (n_el <= 0) return;
    hipLaunchKernelGGL(ab_dequant_i8_to_bf16_kernel, dim3(static_cast<uint32_t>((n_el + 255) / 256)), dim3(256), 0, stream, w_i8, w_scale, w_bf16, n_el, K, per_chan);
}

void launch_ab_vis_varlen_attn_f32(const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16, const int32_t* cu_seqlens_dev, int32_t num_seqs, int32_t max_seq_len, int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream) {
    if (num_seqs <= 0 || max_seq_len <= 0 || num_heads <= 0) return;
    hipLaunchKernelGGL(ab_vis_varlen_attn_f32_kernel, dim3(static_cast<uint32_t>(max_seq_len), static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_seqs)), dim3(32), 0, stream, qkv_bf16, out_bf16, cu_seqlens_dev, num_seqs, num_heads, head_dim, scale);
}

void launch_ab_gqa_causal_attn_f32(const __hip_bfloat16* q_bf16, const __hip_bfloat16* k_bf16, const __hip_bfloat16* v_bf16, __hip_bfloat16* out_bf16, int32_t S, int32_t num_heads, int32_t num_kv_heads, float scale, hipStream_t stream) {
    if (S <= 0 || num_heads <= 0 || num_kv_heads <= 0) return;
    hipLaunchKernelGGL(ab_gqa_causal_attn_f32_kernel, dim3(static_cast<uint32_t>(S), static_cast<uint32_t>(num_heads), 1), dim3(32), 0, stream, q_bf16, k_bf16, v_bf16, out_bf16, S, num_heads, num_kv_heads, num_heads / num_kv_heads, scale);
}

void launch_ab_layernorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b, __hip_bfloat16* out, int32_t N, int32_t D, float eps, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(layernorm_bf16_kernel, dim3(static_cast<uint32_t>(N)), dim3(256), 0, stream, x, w, b, out, N, D, eps);
}

void launch_ab_gelu_bf16(const __hip_bfloat16* x, __hip_bfloat16* out, int64_t n_elems, bool approx, hipStream_t stream) {
    if (n_elems <= 0) return;
    hipLaunchKernelGGL(gelu_bf16_kernel, dim3(static_cast<uint32_t>((n_elems + 255) / 256)), dim3(256), 0, stream, x, out, n_elems, approx);
}

void launch_ab_vis_qkv_rope_bf16(__hip_bfloat16* qkv_bf16, const float* cos_f32, const float* sin_f32, int32_t N, int32_t num_heads, int32_t head_dim, hipStream_t stream) {
    const int64_t total_pairs = static_cast<int64_t>(N) * 2 * num_heads * (head_dim >> 1);
    if (total_pairs <= 0) return;
    hipLaunchKernelGGL(vis_qkv_rope_bf16_kernel, dim3(static_cast<uint32_t>((total_pairs + 255) / 256)), dim3(256), 0, stream, qkv_bf16, cos_f32, sin_f32, N, num_heads, head_dim);
}

} // namespace r9700::codecs::qwen3vl::kernels_qwen3vl
