#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"

#include <hip/hip_runtime.h>
#include <cmath>

namespace r9700::audio_vae::gpu_enc_kernels {

namespace {

// Pure gfx1201 Wave32 butterfly reductions using DPP + permlane16 + permlanex16 (zero ds_bpermute!).
__device__ __forceinline__ float wave32_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    u = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
    return v;
}

__device__ __forceinline__ float gelu_tanh_device(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    constexpr float kCoeff = 0.044715f;
    const float u = kSqrt2OverPi * fmaf(kCoeff * x * x, x, x);
    const float abs_u = fabsf(u);
    const float e = __expf(-2.0f * abs_u);
    const float t = copysignf((1.0f - e) / (1.0f + e), u);
    return 0.5f * x * (1.0f + t);
}

// Zero-scratch periodic range-reduced sine for Snake1d: sin(x) with <1e-7 accuracy and zero stack frame.
__device__ __forceinline__ float fast_exact_sinf(float x) {
    return sinf(x);
}

__global__ __launch_bounds__(256)
void k_audio_enc_pad_waveform_f32(
    const float* __restrict__ src_bsl,
    float* __restrict__ dst_b1l,
    int32_t bs,
    int32_t num_samples,
    int32_t padded_len)
{
    const int64_t total = static_cast<int64_t>(bs) * padded_len;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t b = static_cast<int32_t>(idx / padded_len);
    const int32_t t = static_cast<int32_t>(idx % padded_len);
    dst_b1l[idx] = (t < num_samples) ? src_bsl[static_cast<int64_t>(b) * num_samples + t] : 0.0f;
}

__global__ __launch_bounds__(256)
void k_audio_enc_snake1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ y,
    int32_t bs,
    int32_t channels,
    int32_t length)
{
    const int64_t total = static_cast<int64_t>(bs) * channels * length;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t bc = static_cast<int32_t>(idx / length);
    const int32_t c = bc % channels;
    const float a = alpha[c];
    const float inv_beta = 1.0f / (a + 1e-9f);
    const float v = x[idx];
    const float s = fast_exact_sinf(a * v);
    y[idx] = fmaf(s * s, inv_beta, v);
}

// Wave32 LDS-tiled Conv1d (8 waves x 32 time positions per CTA, zero ds_bpermute, zero spill).
__global__ __launch_bounds__(256)
void k_audio_enc_conv1d_tiled_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t bs,
    int32_t c_in,
    int32_t c_out,
    int32_t l_in,
    int32_t l_out,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation)
{
    constexpr int32_t TILE_T = 32;
    constexpr int32_t TILE_CO = 8;
    constexpr int32_t TILE_CI = 16;

    __shared__ float smem_x[TILE_CI][TILE_T];
    __shared__ float smem_w[TILE_CO][TILE_CI];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane_t = tid & 31;
    const int32_t wave_co = tid >> 5;

    const int32_t t_out = static_cast<int32_t>(blockIdx.x) * TILE_T + lane_t;
    const int32_t co = static_cast<int32_t>(blockIdx.y) * TILE_CO + wave_co;
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    if (b >= bs) return;

    float acc = (bias != nullptr && co < c_out) ? bias[co] : 0.0f;
    const float* x_batch = x + static_cast<int64_t>(b) * c_in * l_in;

    #pragma unroll 1
    for (int32_t ci_base = 0; ci_base < c_in; ci_base += TILE_CI) {
        #pragma unroll 1
        for (int32_t ku = 0; ku < kernel_size; ++ku) {
            const int32_t t_in = t_out * stride + ku * dilation - padding;
            const bool valid_t = (t_out < l_out) && (t_in >= 0) && (t_in < l_in);

            #pragma unroll
            for (int32_t pass = 0; pass < 2; ++pass) {
                const int32_t ci_local = wave_co + pass * 8;
                const int32_t ci_global = ci_base + ci_local;
                float val = 0.0f;
                if (valid_t && ci_global < c_in) {
                    val = x_batch[static_cast<int64_t>(ci_global) * l_in + t_in];
                }
                smem_x[ci_local][lane_t] = val;
            }

            if (tid < TILE_CO * TILE_CI) {
                const int32_t w_co_local = tid >> 4;
                const int32_t w_ci_local = tid & 15;
                const int32_t w_co_global = static_cast<int32_t>(blockIdx.y) * TILE_CO + w_co_local;
                const int32_t w_ci_global = ci_base + w_ci_local;
                float w_val = 0.0f;
                if (w_co_global < c_out && w_ci_global < c_in) {
                    w_val = weight[(static_cast<int64_t>(w_co_global) * c_in + w_ci_global) * kernel_size + ku];
                }
                smem_w[w_co_local][w_ci_local] = w_val;
            }

            __syncthreads();

            #pragma unroll
            for (int32_t c = 0; c < TILE_CI; ++c) {
                acc = fmaf(smem_w[wave_co][c], smem_x[c][lane_t], acc);
            }

            __syncthreads();
        }
    }

    if (co < c_out && t_out < l_out) {
        y[(static_cast<int64_t>(b) * c_out + co) * l_out + t_out] = acc;
    }
}

__global__ __launch_bounds__(256)
void k_audio_enc_im2col1d_f32(
    const float* __restrict__ x,
    float* __restrict__ col_mk,
    int32_t bs,
    int32_t in_ch,
    int32_t in_len,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation)
{
    (void)bs;
    const int32_t k_dim = in_ch * kernel_size;
    const int64_t total = static_cast<int64_t>(num_rows) * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / k_dim);
    const int32_t k_col = static_cast<int32_t>(idx % k_dim);
    const int32_t ic = k_col / kernel_size;
    const int32_t ku = k_col % kernel_size;

    const int32_t global_row = row_start + r;
    const int32_t b = global_row / out_len;
    const int32_t t_out = global_row % out_len;
    const int32_t t_in = t_out * stride + ku * dilation - padding;

    float val = 0.0f;
    if (t_in >= 0 && t_in < in_len) {
        val = x[(static_cast<int64_t>(b) * in_ch + ic) * in_len + t_in];
    }
    col_mk[idx] = val;
}

__global__ __launch_bounds__(256)
void k_audio_enc_col2ncl_f32(
    const float* __restrict__ gemm_mn,
    float* __restrict__ y_ncl,
    int32_t bs,
    int32_t out_ch,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows)
{
    (void)bs;
    const int64_t total = static_cast<int64_t>(num_rows) * out_ch;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / out_ch);
    const int32_t oc = static_cast<int32_t>(idx % out_ch);
    const int32_t global_row = row_start + r;
    const int32_t b = global_row / out_len;
    const int32_t t_out = global_row % out_len;

    y_ncl[(static_cast<int64_t>(b) * out_ch + oc) * out_len + t_out] = gemm_mn[idx];
}

__global__ __launch_bounds__(256)
void k_audio_enc_residual_center_add_f32(
    const float* __restrict__ skip_x,
    float* __restrict__ y,
    int32_t bs_ch,
    int32_t skip_len,
    int32_t y_len,
    int32_t pad_offset)
{
    const int64_t total = static_cast<int64_t>(bs_ch) * y_len;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t bc = static_cast<int32_t>(idx / y_len);
    const int32_t t = static_cast<int32_t>(idx % y_len);
    y[idx] += skip_x[static_cast<int64_t>(bc) * skip_len + pad_offset + t];
}

__global__ __launch_bounds__(256)
void k_audio_enc_ncl_to_nlc_f32(
    const float* __restrict__ x_ncl,
    float* __restrict__ y_nlc,
    int32_t bs,
    int32_t channels,
    int32_t length)
{
    const int64_t total = static_cast<int64_t>(bs) * length * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t bt = idx / channels;
    const int32_t t = static_cast<int32_t>(bt % length);
    const int32_t b = static_cast<int32_t>(bt / length);

    y_nlc[idx] = x_ncl[(static_cast<int64_t>(b) * channels + c) * length + t];
}

__global__ __launch_bounds__(256)
void k_audio_enc_nlc_to_ncl_f32(
    const float* __restrict__ x_nlc,
    float* __restrict__ y_ncl,
    int32_t bs,
    int32_t channels,
    int32_t length)
{
    const int64_t total = static_cast<int64_t>(bs) * channels * length;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t t = static_cast<int32_t>(idx % length);
    const int64_t bc = idx / length;
    const int32_t c = static_cast<int32_t>(bc % channels);
    const int32_t b = static_cast<int32_t>(bc / channels);

    y_ncl[idx] = x_nlc[(static_cast<int64_t>(b) * length + t) * channels + c];
}

// Row-wise LayerNorm over [rows, dim] using Wave32 butterfly + 8-wave LDS reduction.
__global__ __launch_bounds__(256)
void k_audio_enc_layernorm_f32(
    const float* __restrict__ x_nlc,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y_nlc,
    int32_t rows,
    int32_t dim,
    float eps)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* src = x_nlc + static_cast<int64_t>(row) * dim;
    float* dst = y_nlc + static_cast<int64_t>(row) * dim;

    float sum = 0.0f;
    for (int32_t i = tid; i < dim; i += 256) {
        sum += src[i];
    }
    sum = wave32_sum(sum);
    if ((tid & 31) == 0) {
        lds_sum[tid >> 5] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sum = 0.0f;
        #pragma unroll
        for (int32_t w = 0; w < 8; ++w) total_sum += lds_sum[w];
        s_mean = total_sum / static_cast<float>(dim);
    }
    __syncthreads();

    const float mean = s_mean;
    float sq = 0.0f;
    for (int32_t i = tid; i < dim; i += 256) {
        const float d = src[i] - mean;
        sq = fmaf(d, d, sq);
    }
    sq = wave32_sum(sq);
    if ((tid & 31) == 0) {
        lds_sq[tid >> 5] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int32_t w = 0; w < 8; ++w) total_sq += lds_sq[w];
        const float var = total_sq / static_cast<float>(dim);
        s_rstd = rsqrtf(var + eps);
    }
    __syncthreads();

    const float rstd = s_rstd;
    for (int32_t i = tid; i < dim; i += 256) {
        dst[i] = fmaf((src[i] - mean) * rstd, weight[i], bias[i]);
    }
}

// Online-softmax causal attention over qkv [bs, T, 3 * (H * D)] -> head_out [bs, H, T, D].
// Grid: (T, bs * H), Block: 256 (8 Wave32). Supports arbitrary seq_len T and head_dim <= 1024.
__global__ __launch_bounds__(256)
void k_audio_enc_causal_attn_f32(
    const float* __restrict__ qkv_nl3c,
    float* __restrict__ head_out_bhtd,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t window_size)
{
    constexpr int32_t kMaxHeadDim = 1024;
    __shared__ float s_q[kMaxHeadDim];
    __shared__ float s_out[kMaxHeadDim];
    __shared__ float s_red[8];
    __shared__ float s_dot;

    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t mh = static_cast<int32_t>(blockIdx.y);
    if (qi >= seq_len || mh >= bs * num_heads) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t m = mh / num_heads;
    const int32_t h = mh % num_heads;
    const int32_t c_in = num_heads * head_dim;
    const int64_t qkv_stride_t = static_cast<int64_t>(3) * c_in;
    const float* qkv_m = qkv_nl3c + static_cast<int64_t>(m) * seq_len * qkv_stride_t;
    const float* q_ptr = qkv_m + static_cast<int64_t>(qi) * qkv_stride_t + static_cast<int64_t>(h) * head_dim;

    for (int32_t d = tid; d < head_dim && d < kMaxHeadDim; d += 256) {
        s_q[d] = q_ptr[d];
        s_out[d] = 0.0f;
    }
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int32_t k_start = (window_size > 0 && (qi - window_size + 1) > 0) ? (qi - window_size + 1) : 0;

    float max_s = -1e30f;
    float sum_exp = 0.0f;

    #pragma unroll 1
    for (int32_t kj = k_start; kj <= qi; ++kj) {
        const float* k_ptr = qkv_m + static_cast<int64_t>(kj) * qkv_stride_t + static_cast<int64_t>(c_in + h * head_dim);
        float partial = 0.0f;
        for (int32_t d = tid; d < head_dim && d < kMaxHeadDim; d += 256) {
            partial = fmaf(s_q[d], k_ptr[d], partial);
        }
        partial = wave32_sum(partial);
        if ((tid & 31) == 0) {
            s_red[tid >> 5] = partial;
        }
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) dot += s_red[w];
            s_dot = dot * scale;
        }
        __syncthreads();

        const float score = s_dot;
        const float new_max = fmaxf(max_s, score);
        const float rescale = (kj == k_start) ? 0.0f : __expf(max_s - new_max);
        const float weight_k = __expf(score - new_max);
        sum_exp = fmaf(sum_exp, rescale, weight_k);
        max_s = new_max;

        const float* v_ptr = qkv_m + static_cast<int64_t>(kj) * qkv_stride_t + static_cast<int64_t>(2 * c_in + h * head_dim);
        for (int32_t d = tid; d < head_dim && d < kMaxHeadDim; d += 256) {
            s_out[d] = fmaf(s_out[d], rescale, weight_k * v_ptr[d]);
        }
        __syncthreads();
    }

    const float inv_sum = 1.0f / fmaxf(sum_exp, 1e-30f);
    float* out_row = head_out_bhtd + (static_cast<int64_t>(mh) * seq_len + qi) * head_dim;
    for (int32_t d = tid; d < head_dim && d < kMaxHeadDim; d += 256) {
        out_row[d] = s_out[d] * inv_sum;
    }
}

// Mean over heads [bs, H, T, D] -> [bs, T, D] fused with adaptive_avg_pool1d(D -> c_out) -> [bs * T, c_out].
__global__ __launch_bounds__(256)
void k_audio_enc_head_mean_adaptive_pool_f32(
    const float* __restrict__ head_out_bhtd,
    float* __restrict__ pooled_bt_cout,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t c_out)
{
    const int64_t total = static_cast<int64_t>(bs) * seq_len * c_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t o = static_cast<int32_t>(idx % c_out);
    const int64_t bt = idx / c_out;
    const int32_t t = static_cast<int32_t>(bt % seq_len);
    const int32_t m = static_cast<int32_t>(bt / seq_len);

    const int32_t d_start = (o * head_dim) / c_out;
    const int32_t d_end = ((o + 1) * head_dim + c_out - 1) / c_out;
    const float inv_heads = 1.0f / static_cast<float>(num_heads);
    const float inv_span = 1.0f / static_cast<float>(d_end - d_start);

    float acc = 0.0f;
    for (int32_t d = d_start; d < d_end; ++d) {
        float h_sum = 0.0f;
        for (int32_t h = 0; h < num_heads; ++h) {
            const int64_t off = (static_cast<int64_t>(m * num_heads + h) * seq_len + t) * head_dim + d;
            h_sum += head_out_bhtd[off];
        }
        acc = fmaf(h_sum, inv_heads, acc);
    }
    pooled_bt_cout[idx] = acc * inv_span;
}

__global__ __launch_bounds__(256)
void k_audio_enc_geglu_mul_f32(
    const float* __restrict__ w0_gate,
    const float* __restrict__ w1_up,
    float* __restrict__ out_hidden,
    int64_t numel)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;
    out_hidden[idx] = gelu_tanh_device(w0_gate[idx]) * w1_up[idx];
}

__global__ __launch_bounds__(256)
void k_audio_enc_add_inplace_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t numel)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] += src[idx];
}

// Normalize (z - mean[c]) / std[c] and permute [B, S, C_lat, T] -> [B, C_lat, S, T].
__global__ __launch_bounds__(256)
void k_audio_enc_pack_norm_latents_f32(
    const float* __restrict__ z_bsct,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    float* __restrict__ out_bcst,
    int32_t batch,
    int32_t stereo_channels,
    int32_t latent_channels,
    int32_t latent_len)
{
    const int64_t total = static_cast<int64_t>(batch) * latent_channels * stereo_channels * latent_len;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t t = static_cast<int32_t>(idx % latent_len);
    const int64_t rem1 = idx / latent_len;
    const int32_t s = static_cast<int32_t>(rem1 % stereo_channels);
    const int64_t rem2 = rem1 / stereo_channels;
    const int32_t c = static_cast<int32_t>(rem2 % latent_channels);
    const int32_t b = static_cast<int32_t>(rem2 / latent_channels);

    const int32_t m = b * stereo_channels + s;
    const int64_t src_idx = (static_cast<int64_t>(m) * latent_channels + c) * latent_len + t;
    out_bcst[idx] = (z_bsct[src_idx] - latents_mean[c]) / latents_std[c];
}

} // namespace

void launch_audio_enc_pad_waveform_f32(
    const float* src_bsl,
    float* dst_b1l,
    int32_t bs,
    int32_t num_samples,
    int32_t padded_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs) * padded_len;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_pad_waveform_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        src_bsl, dst_b1l, bs, num_samples, padded_len);
}

void launch_audio_enc_snake1d_f32(
    const float* x,
    const float* alpha,
    float* y,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs) * channels * length;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_snake1d_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x, alpha, y, bs, channels, length);
}

void launch_audio_enc_conv1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t bs,
    int32_t in_ch,
    int32_t out_ch,
    int32_t in_len,
    int32_t out_len,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    hipStream_t stream)
{
    if (bs <= 0 || in_ch <= 0 || out_ch <= 0 || in_len <= 0 || out_len <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((out_len + 31) / 32);
    const uint32_t gy = static_cast<uint32_t>((out_ch + 7) / 8);
    const uint32_t gz = static_cast<uint32_t>(bs);
    hipLaunchKernelGGL(
        k_audio_enc_conv1d_tiled_f32,
        dim3(gx, gy, gz), dim3(256, 1, 1), 0, stream,
        x, weight, bias, y, bs, in_ch, out_ch, in_len, out_len,
        kernel_size, stride, padding, dilation);
}

void launch_audio_enc_im2col1d_f32(
    const float* x,
    float* col_mk,
    int32_t bs,
    int32_t in_ch,
    int32_t in_len,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(num_rows) * in_ch * kernel_size;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_im2col1d_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x, col_mk, bs, in_ch, in_len, out_len, row_start, num_rows,
        kernel_size, stride, padding, dilation);
}

void launch_audio_enc_col2ncl_f32(
    const float* gemm_mn,
    float* y_ncl,
    int32_t bs,
    int32_t out_ch,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(num_rows) * out_ch;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_col2ncl_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        gemm_mn, y_ncl, bs, out_ch, out_len, row_start, num_rows);
}

void launch_audio_enc_residual_center_add_f32(
    const float* skip_x,
    float* y,
    int32_t bs_ch,
    int32_t skip_len,
    int32_t y_len,
    int32_t pad_offset,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs_ch) * y_len;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_residual_center_add_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        skip_x, y, bs_ch, skip_len, y_len, pad_offset);
}

void launch_audio_enc_ncl_to_nlc_f32(
    const float* x_ncl,
    float* y_nlc,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs) * channels * length;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_ncl_to_nlc_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x_ncl, y_nlc, bs, channels, length);
}

void launch_audio_enc_nlc_to_ncl_f32(
    const float* x_nlc,
    float* y_ncl,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs) * channels * length;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_nlc_to_ncl_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x_nlc, y_ncl, bs, channels, length);
}

void launch_audio_enc_layernorm_f32(
    const float* x_nlc,
    const float* weight,
    const float* bias,
    float* y_nlc,
    int32_t rows,
    int32_t dim,
    float eps,
    hipStream_t stream)
{
    if (rows <= 0 || dim <= 0) return;
    hipLaunchKernelGGL(
        k_audio_enc_layernorm_f32,
        dim3(static_cast<uint32_t>(rows), 1, 1), dim3(256, 1, 1), 0, stream,
        x_nlc, weight, bias, y_nlc, rows, dim, eps);
}

void launch_audio_enc_causal_attn_f32(
    const float* qkv_nl3c,
    float* head_out_bhtd,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t window_size,
    hipStream_t stream)
{
    if (bs <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return;
    hipLaunchKernelGGL(
        k_audio_enc_causal_attn_f32,
        dim3(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(bs * num_heads), 1),
        dim3(256, 1, 1), 0, stream,
        qkv_nl3c, head_out_bhtd, bs, seq_len, num_heads, head_dim, window_size);
}

void launch_audio_enc_head_mean_adaptive_pool_f32(
    const float* head_out_bhtd,
    float* pooled_bt_cout,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t c_out,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(bs) * seq_len * c_out;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_head_mean_adaptive_pool_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        head_out_bhtd, pooled_bt_cout, bs, seq_len, num_heads, head_dim, c_out);
}

void launch_audio_enc_geglu_mul_f32(
    const float* w0_gate,
    const float* w1_up,
    float* out_hidden,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((numel + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_geglu_mul_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        w0_gate, w1_up, out_hidden, numel);
}

void launch_audio_enc_add_inplace_f32(
    const float* src,
    float* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((numel + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_add_inplace_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        src, dst, numel);
}

void launch_audio_enc_pack_norm_latents_f32(
    const float* z_bsct,
    const float* latents_mean,
    const float* latents_std,
    float* out_bcst,
    int32_t batch,
    int32_t stereo_channels,
    int32_t latent_channels,
    int32_t latent_len,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(batch) * latent_channels * stereo_channels * latent_len;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_audio_enc_pack_norm_latents_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        z_bsct, latents_mean, latents_std, out_bcst,
        batch, stereo_channels, latent_channels, latent_len);
}

} // namespace r9700::audio_vae::gpu_enc_kernels
