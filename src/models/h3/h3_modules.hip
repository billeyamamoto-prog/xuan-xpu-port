#include "models/h3/h3_modules.hpp"

namespace r9700::models::h3 {

namespace {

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
__device__ __forceinline__ float lane_xor8(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
}
__device__ __forceinline__ float lane_xor16(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += lane_xor1(v);
    v += lane_xor2(v);
    v += lane_xor4(v);
    v += lane_xor8(v);
    v += lane_xor16(v);
    return v;
}

__device__ __forceinline__ float block256_sum(float v, float* s_red, int32_t wave_id, int32_t lane) {
    v = wave32_sum(v);
    if (lane == 0) s_red[wave_id] = v;
    __syncthreads();
    float wv = (lane < 8) ? s_red[lane] : 0.0f;
    wv += lane_xor1(wv);
    wv += lane_xor2(wv);
    wv += lane_xor4(wv);
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, wv)));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__global__ __launch_bounds__(256)
void time_sinusoid_f32_kernel(
    const float* __restrict__ t_f32,
    float* __restrict__ out_emb_f32,
    int32_t M,
    int32_t freq_dim)
{
    const int32_t half = freq_dim >> 1;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t total = M * half;
    if (idx >= total) return;

    const int32_t m = idx / half;
    const int32_t i = idx - m * half;
    // -ln(10000.0) = -9.210340371976184f
    const float freq = expf(-9.210340371976184f * static_cast<float>(i) / static_cast<float>(half));
    const float arg = t_f32[m] * freq;
    float* row_out = out_emb_f32 + static_cast<int64_t>(m) * freq_dim;
    row_out[i] = cosf(arg);
    row_out[half + i] = sinf(arg);
}

__global__ __launch_bounds__(256)
void silu_inplace_f32_kernel(float* __restrict__ x, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        x[idx] = silu_f32(x[idx]);
    }
}

__global__ __launch_bounds__(256)
void silu_bf16_kernel(const __hip_bfloat16* __restrict__ x, __hip_bfloat16* __restrict__ y, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        y[idx] = __float2bfloat16(silu_f32(__bfloat162float(x[idx])));
    }
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ y,
    int32_t rows,
    int32_t cols,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * cols;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * cols;

    float sq = 0.0f;
    for (int32_t c = tid; c < cols; c += 256) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(cols) + eps);

    for (int32_t c = tid; c < cols; c += 256) {
        float v = __bfloat162float(x_row[c]);
        float wf = __bfloat162float(w[c]);
        y_row[c] = __float2bfloat16((v * rstd) * wf);
    }
}

__global__ __launch_bounds__(256)
void qk_rmsnorm_no_rope_inplace_bf16_kernel(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t total_qk_heads = 2 * H;
    const int64_t global_head = static_cast<int64_t>(blockIdx.x) * 8 + wave_id;
    if (global_head >= static_cast<int64_t>(S) * total_qk_heads) return;

    const int32_t s = static_cast<int32_t>(global_head / total_qk_heads);
    const int32_t qk_h = static_cast<int32_t>(global_head - static_cast<int64_t>(s) * total_qk_heads);
    const __hip_bfloat16* nw = (qk_h >= H) ? k_norm_w : q_norm_w;
    const int64_t row_stride = static_cast<int64_t>(3) * H * D;
    __hip_bfloat16* head_ptr = qkv_bf16 + static_cast<int64_t>(s) * row_stride + static_cast<int64_t>(qk_h) * D;

    float sq = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float v = __bfloat162float(head_ptr[d]);
        sq += v * v;
    }
    sq = wave32_sum(sq);
    const float rstd = rsqrtf(sq / static_cast<float>(D) + eps);

    for (int32_t d = lane; d < D; d += 32) {
        float v = __bfloat162float(head_ptr[d]);
        float wf = __bfloat162float(nw[d]);
        head_ptr[d] = __float2bfloat16((v * rstd) * wf);
    }
}

struct alignas(8) BF16x4 {
    __hip_bfloat16 v[4];
};

// Ultra-clean 0-spill 32-key-tile online-softmax Attention for TokenRefiner (D=128 fast path).
// Matches RDNA4 FlashAttention block-32 exp2 + BF16 P*V rounding while keeping 0 spill / 0 ds_bpermute.
__global__ __launch_bounds__(256)
void refiner_dense_attn_d128_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t L,
    int32_t H,
    float scale)
{
    __shared__ float s_scores[8][32];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t qh_idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (qh_idx >= L * H) return;

    const int32_t q_row = qh_idx / H;
    const int32_t head = qh_idx - q_row * H;
    const int32_t inner = H * 128;
    const int64_t qkv_stride = static_cast<int64_t>(3) * inner;
    const int32_t d_base = lane * 4;

    const float scale_log2 = scale * 1.4426950408889634f;
    const BF16x4 q_vec = *reinterpret_cast<const BF16x4*>(
        qkv_bf16 + static_cast<int64_t>(q_row) * qkv_stride + head * 128 + d_base);
    const float q0 = __bfloat162float(q_vec.v[0]) * scale_log2;
    const float q1 = __bfloat162float(q_vec.v[1]) * scale_log2;
    const float q2 = __bfloat162float(q_vec.v[2]) * scale_log2;
    const float q3 = __bfloat162float(q_vec.v[3]) * scale_log2;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __hip_bfloat16* k_col_base = qkv_bf16 + inner + head * 128 + d_base;
    const __hip_bfloat16* v_col_base = qkv_bf16 + 2 * inner + head * 128 + d_base;

    for (int32_t kv_base = 0; kv_base < L; kv_base += 32) {
        const int32_t tile_len = (kv_base + 32 <= L) ? 32 : (L - kv_base);
        float tile_max = -1.0e30f;
        for (int32_t t = 0; t < tile_len; ++t) {
            const int32_t kv = kv_base + t;
            const BF16x4 k_vec = *reinterpret_cast<const BF16x4*>(k_col_base + static_cast<int64_t>(kv) * qkv_stride);
            float dot = q0 * __bfloat162float(k_vec.v[0]) +
                        q1 * __bfloat162float(k_vec.v[1]) +
                        q2 * __bfloat162float(k_vec.v[2]) +
                        q3 * __bfloat162float(k_vec.v[3]);
            float sc = wave32_sum(dot);
            if (lane == 0) {
                s_scores[wave_id][t] = sc;
            }
            tile_max = fmaxf(tile_max, sc);
        }
        asm volatile("s_wait_dscnt 0x0" ::: "memory");

        const float new_max = fmaxf(m_max, tile_max);
        const float alpha = exp2f(m_max - new_max);
        m_max = new_max;

        const float p_lane = (lane < tile_len) ? exp2f(s_scores[wave_id][lane] - m_max) : 0.0f;
        l_sum = l_sum * alpha + wave32_sum(p_lane);
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;
        o3 *= alpha;

        for (int32_t t = 0; t < tile_len; ++t) {
            const float p_bf16 = __bfloat162float(__float2bfloat16(exp2f(s_scores[wave_id][t] - m_max)));
            const int32_t kv = kv_base + t;
            const BF16x4 v_vec = *reinterpret_cast<const BF16x4*>(v_col_base + static_cast<int64_t>(kv) * qkv_stride);
            o0 += p_bf16 * __bfloat162float(v_vec.v[0]);
            o1 += p_bf16 * __bfloat162float(v_vec.v[1]);
            o2 += p_bf16 * __bfloat162float(v_vec.v[2]);
            o3 += p_bf16 * __bfloat162float(v_vec.v[3]);
        }
    }

    const float inv_l = 1.0f / l_sum;
    BF16x4 out_vec;
    out_vec.v[0] = __float2bfloat16(o0 * inv_l);
    out_vec.v[1] = __float2bfloat16(o1 * inv_l);
    out_vec.v[2] = __float2bfloat16(o2 * inv_l);
    out_vec.v[3] = __float2bfloat16(o3 * inv_l);
    *reinterpret_cast<BF16x4*>(out_bf16 + (static_cast<int64_t>(q_row) * H + head) * 128 + d_base) = out_vec;
}

// General head_dim fallback using dynamic LDS (zero local arrays -> zero scratch/spill)
__global__ __launch_bounds__(256)
void refiner_dense_attn_general_kernel(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale)
{
    extern __shared__ float smem[];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t qh_idx = static_cast<int32_t>(blockIdx.x) * 8 + wave_id;
    if (qh_idx >= L * H) return;

    float* s_q = smem + wave_id * (2 * D);
    float* s_o = s_q + D;

    const int32_t q_row = qh_idx / H;
    const int32_t head = qh_idx - q_row * H;
    const int32_t inner = H * D;
    const int64_t qkv_stride = static_cast<int64_t>(3) * inner;

    for (int32_t d = lane; d < D; d += 32) {
        s_q[d] = __bfloat162float(qkv_bf16[static_cast<int64_t>(q_row) * qkv_stride + head * D + d]) * scale;
        s_o[d] = 0.0f;
    }

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    for (int32_t kv = 0; kv < L; ++kv) {
        const __hip_bfloat16* k_ptr = qkv_bf16 + static_cast<int64_t>(kv) * qkv_stride + inner + head * D;
        const __hip_bfloat16* v_ptr = k_ptr + inner;
        float dot = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            dot += s_q[d] * __bfloat162float(k_ptr[d]);
        }
        float score = wave32_sum(dot);
        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
        for (int32_t d = lane; d < D; d += 32) {
            s_o[d] = s_o[d] * alpha + p * __bfloat162float(v_ptr[d]);
        }
    }

    const float inv_l = 1.0f / l_sum;
    __hip_bfloat16* out_ptr = out_bf16 + (static_cast<int64_t>(q_row) * H + head) * D;
    for (int32_t d = lane; d < D; d += 32) {
        out_ptr[d] = __float2bfloat16(s_o[d] * inv_l);
    }
}

__global__ __launch_bounds__(256)
void swiglu_bf16_kernel(
    const __hip_bfloat16* __restrict__ fc1_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t ffn)
{
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / ffn);
    const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * ffn);
    const __hip_bfloat16* row_in = fc1_bf16 + static_cast<int64_t>(r) * (2 * ffn);
    const float gate = __bfloat162float(row_in[c]);
    const float up   = __bfloat162float(row_in[c + ffn]);
    // Match ComfyUI _swiglu_eager: F.silu(gate).mul_(up) where F.silu(bf16) rounds to BF16 before mul_(up)
    const float silu_bf16 = __bfloat162float(__float2bfloat16(silu_f32(gate)));
    out_bf16[idx] = __float2bfloat16(silu_bf16 * up);
}

__global__ __launch_bounds__(256)
void add_inplace_bf16_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ delta,
    int64_t n)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(delta[idx]));
    }
}

// Matches comfy.ldm.common_dit.pad_to_patch_size (circular padding) + einsum("nctrhpwq->nthwcrpq")
__global__ __launch_bounds__(256)
void patchify_video_f32_kernel(
    const float* __restrict__ video_ncthw,
    float* __restrict__ out_patches_f32,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw)
{
    const int32_t patch_dim = C * pt * ph * pw;
    const int64_t total = static_cast<int64_t>(t_tok) * h_tok * w_tok * patch_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t d_in = static_cast<int32_t>(idx % patch_dim);
    int64_t tok = idx / patch_dim;
    const int32_t wt = static_cast<int32_t>(tok % w_tok); tok /= w_tok;
    const int32_t ht = static_cast<int32_t>(tok % h_tok); tok /= h_tok;
    const int32_t tt = static_cast<int32_t>(tok);

    // d_in layout: c * (pt * ph * pw) + r * (ph * pw) + p * pw + q
    int32_t rem = d_in;
    const int32_t q = rem % pw; rem /= pw;
    const int32_t p = rem % ph; rem /= ph;
    const int32_t r = rem % pt; rem /= pt;
    const int32_t c = rem;

    const int32_t t_src = (tt * pt + r) % T;
    const int32_t h_src = (ht * ph + p) % H;
    const int32_t w_src = (wt * pw + q) % W;

    const int64_t src_idx = (((static_cast<int64_t>(c) * T + t_src) * H + h_src) * W) + w_src;
    out_patches_f32[idx] = video_ncthw[src_idx];
}

// Matches unpatchify_video + crop [:T_orig, :H_orig, :W_orig] + optional velocity negation (-out)
__global__ __launch_bounds__(256)
void unpatchify_video_f32_kernel(
    const float* __restrict__ rows_f32,
    float* __restrict__ out_video_ncthw,
    int32_t C,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output)
{
    const int64_t total = static_cast<int64_t>(C) * T_orig * H_orig * W_orig;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    int64_t tmp = idx;
    const int32_t w_full = static_cast<int32_t>(tmp % W_orig); tmp /= W_orig;
    const int32_t h_full = static_cast<int32_t>(tmp % H_orig); tmp /= H_orig;
    const int32_t t_full = static_cast<int32_t>(tmp % T_orig); tmp /= T_orig;
    const int32_t c      = static_cast<int32_t>(tmp);

    const int32_t tt = t_full / pt;
    const int32_t r  = t_full % pt;
    const int32_t ht = h_full / ph;
    const int32_t p  = h_full % ph;
    const int32_t wt = w_full / pw;
    const int32_t q  = w_full % pw;

    const int32_t patch_dim = C * pt * ph * pw;
    const int64_t row_idx = (static_cast<int64_t>(tt) * h_tok + ht) * w_tok + wt;
    const int32_t col_idx = ((c * pt + r) * ph + p) * pw + q;
    float val = rows_f32[row_idx * patch_dim + col_idx];
    out_video_ncthw[idx] = negate_output ? -val : val;
}

// pack_audio: [1, C=32, ch=2, Ta] -> [ch * Ta, C] channel-major
__global__ __launch_bounds__(256)
void pack_audio_f32_kernel(
    const float* __restrict__ audio_f32,
    float* __restrict__ out_rows_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta)
{
    const int64_t total = static_cast<int64_t>(ch) * Ta * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % C);
    const int64_t row = idx / C;
    const int32_t s_ch = static_cast<int32_t>(row / Ta);
    const int32_t t = static_cast<int32_t>(row - static_cast<int64_t>(s_ch) * Ta);

    const int64_t src_idx = (static_cast<int64_t>(c) * ch + s_ch) * Ta + t;
    out_rows_f32[idx] = audio_f32[src_idx];
}

// unpack_audio: [ch * Ta, C] -> [1, C, ch, Ta]
__global__ __launch_bounds__(256)
void unpack_audio_f32_kernel(
    const float* __restrict__ rows_f32,
    float* __restrict__ out_audio_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output)
{
    const int64_t total = static_cast<int64_t>(C) * ch * Ta;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    int64_t tmp = idx;
    const int32_t t    = static_cast<int32_t>(tmp % Ta); tmp /= Ta;
    const int32_t s_ch = static_cast<int32_t>(tmp % ch); tmp /= ch;
    const int32_t c    = static_cast<int32_t>(tmp);

    const int64_t row = static_cast<int64_t>(s_ch) * Ta + t;
    float val = rows_f32[row * C + c];
    out_audio_f32[idx] = negate_output ? -val : val;
}

__global__ __launch_bounds__(256)
void rope_3axis_cos_sin_f64_kernel(
    const double* __restrict__ pos_f64,
    const float* __restrict__ inv_freq_f32,
    float* __restrict__ cos_f32,
    float* __restrict__ sin_f32,
    int32_t S,
    int32_t inv_freq_len)
{
    const int32_t half_rot = 3 * inv_freq_len;
    const int64_t total = static_cast<int64_t>(S) * half_rot;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t s = static_cast<int32_t>(idx / half_rot);
    const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(s) * half_rot);
    const int32_t axis = j / inv_freq_len;
    const int32_t fi   = j - axis * inv_freq_len;

    // Matches model.py: pos = position_ids.to(torch.float32); per_axis = pos.unsqueeze(-1) * inv_freq
    const float p = static_cast<float>(pos_f64[static_cast<int64_t>(s) * 3 + axis]);
    const float ang = p * inv_freq_f32[fi];
    cos_f32[idx] = cosf(ang);
    sin_f32[idx] = sinf(ang);
}

__global__ __launch_bounds__(256)
void rope_3axis_cos_sin_f32_kernel(
    const float* __restrict__ pos_f32,
    const float* __restrict__ inv_freq_f32,
    float* __restrict__ cos_f32,
    float* __restrict__ sin_f32,
    int32_t S,
    int32_t inv_freq_len)
{
    const int32_t half_rot = 3 * inv_freq_len;
    const int64_t total = static_cast<int64_t>(S) * half_rot;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t s = static_cast<int32_t>(idx / half_rot);
    const int32_t j = static_cast<int32_t>(idx - static_cast<int64_t>(s) * half_rot);
    const int32_t axis = j / inv_freq_len;
    const int32_t fi   = j - axis * inv_freq_len;

    const float p = pos_f32[static_cast<int64_t>(s) * 3 + axis];
    const float ang = p * inv_freq_f32[fi];
    cos_f32[idx] = cosf(ang);
    sin_f32[idx] = sinf(ang);
}

__global__ __launch_bounds__(256)
void final_modulate_to_f32_kernel(
    const __hip_bfloat16* __restrict__ x_bf16,
    const __hip_bfloat16* __restrict__ norm_w_bf16,
    const __hip_bfloat16* __restrict__ adaln_bf16,
    float* __restrict__ out_mod_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps)
{
    __shared__ float s_red[8];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= seg_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;
    const int32_t lane = tid & 31;

    const __hip_bfloat16* x_row = x_bf16 + static_cast<int64_t>(seg_start + r) * hidden;
    const __hip_bfloat16* shift_row = adaln_bf16 + static_cast<int64_t>(mod_row) * (2 * hidden);
    const __hip_bfloat16* scale_row = shift_row + hidden;
    float* out_row = out_mod_f32 + static_cast<int64_t>(r) * hidden;

    float sq = 0.0f;
    for (int32_t c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = block256_sum(sq, s_red, wave_id, lane);
    const float rstd = rsqrtf(sq / static_cast<float>(hidden) + eps);

    for (int32_t c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(x_row[c]);
        float wf = __bfloat162float(norm_w_bf16[c]);
        // Match FinalLayer._modulate exact BF16 intermediate ops before .to(torch.float32)
        float norm_bf16 = __bfloat162float(__float2bfloat16((v * rstd) * wf));
        float sc_bf16 = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(scale_row[c])));
        float prod_bf16 = __bfloat162float(__float2bfloat16(norm_bf16 * sc_bf16));
        float res_bf16 = __bfloat162float(__float2bfloat16(prod_bf16 + __bfloat162float(shift_row[c])));
        out_row[c] = res_bf16;
    }
}

} // namespace

void launch_time_sinusoid_f32(
    const float* t_f32,
    float* out_emb_f32,
    int32_t M,
    int32_t freq_dim,
    hipStream_t stream)
{
    if (M <= 0 || freq_dim <= 0) return;
    const int32_t half = freq_dim >> 1;
    const uint32_t blocks = static_cast<uint32_t>((M * half + 255) / 256);
    time_sinusoid_f32_kernel<<<blocks, 256, 0, stream>>>(t_f32, out_emb_f32, M, freq_dim);
}

void launch_silu_inplace_f32(float* x, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    silu_inplace_f32_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void launch_silu_bf16(const __hip_bfloat16* x, __hip_bfloat16* y, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    silu_bf16_kernel<<<blocks, 256, 0, stream>>>(x, y, n);
}

void launch_f32_to_bf16(const float* src, __hip_bfloat16* dst, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* y,
    int32_t rows,
    int32_t cols,
    float eps,
    hipStream_t stream)
{
    if (rows <= 0 || cols <= 0) return;
    rmsnorm_bf16_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(x, w, y, rows, cols, eps);
}

void launch_qk_rmsnorm_no_rope_inplace_bf16(
    __hip_bfloat16* qkv_bf16,
    const __hip_bfloat16* q_norm_w,
    const __hip_bfloat16* k_norm_w,
    int32_t S,
    int32_t H,
    int32_t D,
    float eps,
    hipStream_t stream)
{
    if (S <= 0 || H <= 0 || D <= 0) return;
    const int64_t total_heads = static_cast<int64_t>(S) * 2 * H;
    const uint32_t blocks = static_cast<uint32_t>((total_heads + 7) / 8);
    qk_rmsnorm_no_rope_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(
        qkv_bf16, q_norm_w, k_norm_w, S, H, D, eps);
}

void launch_refiner_dense_attn_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t L,
    int32_t H,
    int32_t D,
    float scale,
    hipStream_t stream)
{
    if (L <= 0 || H <= 0 || D <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((L * H + 7) / 8);
    if (D == 128) {
        refiner_dense_attn_d128_kernel<<<blocks, 256, 0, stream>>>(
            qkv_bf16, out_bf16, L, H, scale);
    } else {
        const size_t smem = static_cast<size_t>(8) * 2 * D * sizeof(float);
        refiner_dense_attn_general_kernel<<<blocks, 256, smem, stream>>>(
            qkv_bf16, out_bf16, L, H, D, scale);
    }
}

void launch_swiglu_bf16(
    const __hip_bfloat16* fc1_bf16,
    __hip_bfloat16* out_bf16,
    int32_t rows,
    int32_t ffn,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    swiglu_bf16_kernel<<<blocks, 256, 0, stream>>>(fc1_bf16, out_bf16, rows, ffn);
}

void launch_add_inplace_bf16(
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    int64_t n,
    hipStream_t stream)
{
    if (n <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((n + 255) / 256);
    add_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(x, delta, n);
}

void launch_patchify_video_f32(
    const float* video_ncthw,
    float* out_patches_f32,
    int32_t C,
    int32_t T,
    int32_t H,
    int32_t W,
    int32_t H_pad,
    int32_t W_pad,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    hipStream_t stream)
{
    const int32_t T_pad = ((T + pt - 1) / pt) * pt;
    const int32_t t_tok = T_pad / pt;
    const int32_t h_tok = H_pad / ph;
    const int32_t w_tok = W_pad / pw;
    const int64_t total = static_cast<int64_t>(t_tok) * h_tok * w_tok * (C * pt * ph * pw);
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    patchify_video_f32_kernel<<<blocks, 256, 0, stream>>>(
        video_ncthw, out_patches_f32, C, T, H, W, t_tok, h_tok, w_tok, pt, ph, pw);
}

void launch_unpatchify_video_f32(
    const float* rows_f32,
    float* out_video_ncthw,
    int32_t C,
    int32_t t_tok,
    int32_t h_tok,
    int32_t w_tok,
    int32_t pt,
    int32_t ph,
    int32_t pw,
    int32_t T_orig,
    int32_t H_orig,
    int32_t W_orig,
    bool negate_output,
    hipStream_t stream)
{
    (void)t_tok;
    const int64_t total = static_cast<int64_t>(C) * T_orig * H_orig * W_orig;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    unpatchify_video_f32_kernel<<<blocks, 256, 0, stream>>>(
        rows_f32, out_video_ncthw, C, h_tok, w_tok, pt, ph, pw, T_orig, H_orig, W_orig, negate_output);
}

void launch_pack_audio_f32(
    const float* audio_f32,
    float* out_rows_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(ch) * Ta * C;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    pack_audio_f32_kernel<<<blocks, 256, 0, stream>>>(audio_f32, out_rows_f32, C, ch, Ta);
}

void launch_unpack_audio_f32(
    const float* rows_f32,
    float* out_audio_f32,
    int32_t C,
    int32_t ch,
    int32_t Ta,
    bool negate_output,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(C) * ch * Ta;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    unpack_audio_f32_kernel<<<blocks, 256, 0, stream>>>(rows_f32, out_audio_f32, C, ch, Ta, negate_output);
}

void launch_rope_3axis_cos_sin_from_f64(
    const double* pos_f64,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * 3 * inv_freq_len;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    rope_3axis_cos_sin_f64_kernel<<<blocks, 256, 0, stream>>>(
        pos_f64, inv_freq_f32, cos_f32, sin_f32, S, inv_freq_len);
}

void launch_rope_3axis_cos_sin_from_f32(
    const float* pos_f32,
    const float* inv_freq_f32,
    float* cos_f32,
    float* sin_f32,
    int32_t S,
    int32_t inv_freq_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * 3 * inv_freq_len;
    if (total <= 0) return;
    const uint32_t blocks = static_cast<uint32_t>((total + 255) / 256);
    rope_3axis_cos_sin_f32_kernel<<<blocks, 256, 0, stream>>>(
        pos_f32, inv_freq_f32, cos_f32, sin_f32, S, inv_freq_len);
}

void launch_final_modulate_to_f32(
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* norm_w_bf16,
    const __hip_bfloat16* adaln_bf16,
    float* out_mod_f32,
    int32_t seg_start,
    int32_t seg_len,
    int32_t mod_row,
    int32_t hidden,
    float eps,
    hipStream_t stream)
{
    if (seg_len <= 0 || hidden <= 0) return;
    final_modulate_to_f32_kernel<<<static_cast<uint32_t>(seg_len), 256, 0, stream>>>(
        x_bf16, norm_w_bf16, adaln_bf16, out_mod_f32, seg_start, seg_len, mod_row, hidden, eps);
}

} // namespace r9700::models::h3
