#include "codecs/video_vae/video_vae_encoder_gpu.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>

namespace r9700::video_vae::gpu_enc_kernels {

namespace {

// Pure gfx1201 Wave32 butterfly reduction using DPP + permlane16 + permlanex16 (zero ds_bpermute!).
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

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float load_elem_f32(const void* ptr, DType dt, int64_t idx) {
    if (dt == DType::F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    }
    if (dt == DType::BF16) {
        return __bfloat162float(static_cast<const __hip_bfloat16*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_elem_from_f32(void* ptr, DType dt, int64_t idx, float val) {
    if (dt == DType::F16) {
        static_cast<__half*>(ptr)[idx] = __float2half(val);
    } else if (dt == DType::BF16) {
        static_cast<__hip_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    } else {
        static_cast<float*>(ptr)[idx] = val;
    }
}

// Closed-form exact reflect coordinate matching PyTorch reflection_pad2d.
__device__ __forceinline__ int32_t reflect_coord_dev(int32_t idx, int32_t len) {
    if (len <= 1) return 0;
    const int32_t period = 2 * (len - 1);
    int32_t a = idx < 0 ? -idx : idx;
    if (a >= period) a %= period;
    return (a >= len) ? (period - a) : a;
}

__global__ __launch_bounds__(256)
void k_video_enc_repack_weight_oikdhw_to_ok(
    const void* __restrict__ src_oikdhw,
    DType src_dtype,
    void* __restrict__ dst_ok,
    DType dst_dtype,
    int32_t c_out,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w)
{
    const int32_t k_spatial = k_t * k_h * k_w;
    const int64_t k_dim = static_cast<int64_t>(k_spatial) * c_in;
    const int64_t total = static_cast<int64_t>(c_out) * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t co = static_cast<int32_t>(idx / k_dim);
    const int64_t rem = idx % k_dim;
    const int32_t ks = static_cast<int32_t>(rem / c_in);
    const int32_t ci = static_cast<int32_t>(rem % c_in);
    const int64_t src_idx = (static_cast<int64_t>(co) * c_in + ci) * k_spatial + ks;
    const float v = load_elem_f32(src_oikdhw, src_dtype, src_idx);
    store_elem_from_f32(dst_ok, dst_dtype, idx, v);
}

__global__ __launch_bounds__(256)
void k_video_enc_ncthw_to_ndhwc(
    const float* __restrict__ in_ncthw,
    void* __restrict__ out_ndhwc,
    DType out_dtype,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    bool apply_imagenet_norm)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const int64_t total = thw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t sp = idx / channels;
    float v = in_ncthw[static_cast<int64_t>(c) * thw + sp];
    if (apply_imagenet_norm) {
        const int32_t cm = c % 3;
        const float mean_c = (cm == 0) ? 0.485f : ((cm == 1) ? 0.456f : 0.406f);
        const float inv_std_c = (cm == 0) ? (1.0f / 0.229f) : ((cm == 1) ? (1.0f / 0.224f) : (1.0f / 0.225f));
        v = (fmaf(v, 0.5f, 0.5f) - mean_c) * inv_std_c;
    }
    store_elem_from_f32(out_ndhwc, out_dtype, idx, v);
}

__global__ __launch_bounds__(256)
void k_video_enc_ndhwc_to_ncthw_f32(
    const void* __restrict__ in_ndhwc,
    DType in_dtype,
    float* __restrict__ out_ncthw,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t thw = static_cast<int64_t>(t) * hw;
    const int64_t total = thw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t sp = idx / channels;
    out_ncthw[static_cast<int64_t>(c) * thw + sp] = load_elem_f32(in_ndhwc, in_dtype, idx);
}

// Per-(frame, group) partial reduction over H * W * (C / G) on NDHWC [T, H, W, C].
__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_partial_ndhwc(
    const void* __restrict__ x_ndhwc,
    DType x_dtype,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int32_t t_dim,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    int32_t num_chunks)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    const int32_t tg = static_cast<int32_t>(blockIdx.y);
    if (tg >= t_dim * num_groups) return;
    const int32_t ti = tg / num_groups;
    const int32_t g = tg % num_groups;
    const int32_t cpg = channels / num_groups;
    const int32_t c_base = g * cpg;

    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t group_elems = hw * cpg;
    const int64_t frame_base = static_cast<int64_t>(ti) * hw * channels;
    const int64_t stride = static_cast<int64_t>(num_chunks) * 256;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int64_t i = start; i < group_elems; i += stride) {
        const int64_t sp = i / cpg;
        const int32_t co = static_cast<int32_t>(i % cpg);
        const float v = load_elem_f32(x_ndhwc, x_dtype, frame_base + sp * channels + c_base + co);
        sum += v;
        sq = fmaf(v, v, sq);
    }

    sum = wave32_sum(sum);
    sq = wave32_sum(sq);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((tid & 31) == 0) {
        lds_sum[tid >> 5] = sum;
        lds_sq[tid >> 5] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        float b_sum = 0.0f;
        float b_sq = 0.0f;
        #pragma unroll
        for (int32_t wv = 0; wv < 8; ++wv) {
            b_sum += lds_sum[wv];
            b_sq += lds_sq[wv];
        }
        const int64_t out_idx = static_cast<int64_t>(tg) * num_chunks + blockIdx.x;
        partial_sum[out_idx] = b_sum;
        partial_sq[out_idx] = b_sq;
    }
}

__global__ __launch_bounds__(64)
void k_video_enc_temporal_gn_finalize(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq,
    float* __restrict__ out_mean_tg,
    float* __restrict__ out_rstd_tg,
    int32_t total_tg,
    int32_t num_chunks,
    int64_t elems_per_group,
    float eps)
{
    __shared__ float lds_s[2];
    __shared__ float lds_q[2];

    const int32_t tg = static_cast<int32_t>(blockIdx.x);
    if (tg >= total_tg) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* ps = partial_sum + static_cast<int64_t>(tg) * num_chunks;
    const float* pq = partial_sq + static_cast<int64_t>(tg) * num_chunks;

    float s = (tid < num_chunks) ? ps[tid] : 0.0f;
    float q = (tid < num_chunks) ? pq[tid] : 0.0f;
    s = wave32_sum(s);
    q = wave32_sum(q);
    if ((tid & 31) == 0) {
        lds_s[tid >> 5] = s;
        lds_q[tid >> 5] = q;
    }
    __syncthreads();

    if (tid == 0) {
        const double total_s = static_cast<double>(lds_s[0]) + static_cast<double>(lds_s[1]);
        const double total_q = static_cast<double>(lds_q[0]) + static_cast<double>(lds_q[1]);
        const double inv_n = 1.0 / static_cast<double>(elems_per_group);
        const double mean = total_s * inv_n;
        const double var_raw = total_q * inv_n - mean * mean;
        const double var = var_raw > 0.0 ? var_raw : 0.0;
        out_mean_tg[tg] = static_cast<float>(mean);
        out_rstd_tg[tg] = rsqrtf(static_cast<float>(var) + eps);
    }
}

__global__ __launch_bounds__(256)
void k_video_enc_temporal_gn_silu_ndhwc(
    const void* __restrict__ x_ndhwc,
    DType x_dtype,
    const float* __restrict__ gamma_f32,
    const float* __restrict__ beta_f32,
    const float* __restrict__ mean_tg,
    const float* __restrict__ rstd_tg,
    void* __restrict__ y_ndhwc,
    DType y_dtype,
    int32_t t_dim,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups)
{
    const int64_t hw = static_cast<int64_t>(h) * w;
    const int64_t total = static_cast<int64_t>(t_dim) * hw * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t c = static_cast<int32_t>(idx % channels);
    const int64_t sp_t = idx / channels;
    const int32_t ti = static_cast<int32_t>(sp_t / hw);
    const int32_t cpg = channels / num_groups;
    const int32_t g = c / cpg;
    const int32_t tg = ti * num_groups + g;

    const float x = load_elem_f32(x_ndhwc, x_dtype, idx);
    const float nv = fmaf((x - mean_tg[tg]) * rstd_tg[tg], gamma_f32[c], beta_f32[c]);
    store_elem_from_f32(y_ndhwc, y_dtype, idx, fast_silu(nv));
}

// Vectorized 128-bit (8x FP16/BF16) L3-resident causal 3D im2col with spatial reflection padding.
__global__ __launch_bounds__(64)
void k_video_enc_causal_im2col3d_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ col_vec,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_vec,
    int32_t out_h,
    int32_t out_w,
    int32_t k_spatial,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start)
{
    const uint32_t r = blockIdx.x;
    const uint32_t ks = blockIdx.y;

    const uint32_t kw_u = static_cast<uint32_t>(k_w);
    const uint32_t kh_u = static_cast<uint32_t>(k_h);
    const int32_t kw = static_cast<int32_t>(ks % kw_u);
    const uint32_t ks_th = ks / kw_u;
    const int32_t kh = static_cast<int32_t>(ks_th % kh_u);
    const int32_t kt = static_cast<int32_t>(ks_th / kh_u);

    const uint32_t ow_u = static_cast<uint32_t>(out_w);
    const uint32_t ohw_u = static_cast<uint32_t>(out_h) * ow_u;
    const uint32_t global_row = static_cast<uint32_t>(row_start) + r;
    const int32_t ot = static_cast<int32_t>(global_row / ohw_u);
    const uint32_t rem = global_row % ohw_u;
    const int32_t oh = static_cast<int32_t>(rem / ow_u);
    const int32_t ow = static_cast<int32_t>(rem % ow_u);

    const int32_t it = ot * stride_t - front_pad_t + kt;
    uint4* dst = col_vec + (static_cast<int64_t>(r) * k_spatial + ks) * c_vec;

    if (it >= 0 && it < in_t) {
        const int32_t ih = reflect_coord_dev(oh * stride_h - pad_top + kh, in_h);
        const int32_t iw = reflect_coord_dev(ow * stride_w - pad_left + kw, in_w);
        const uint4* src = in_vec + ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * c_vec;
        for (int32_t cv = static_cast<int32_t>(threadIdx.x); cv < c_vec; cv += 64) {
            dst[cv] = src[cv];
        }
    } else {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (int32_t cv = static_cast<int32_t>(threadIdx.x); cv < c_vec; cv += 64) {
            dst[cv] = zero;
        }
    }
}

// Scalar fallback for C_in not divisible by 8 (e.g. conv_in with C_in = 3).
__global__ __launch_bounds__(256)
void k_video_enc_causal_im2col3d_scalar(
    const void* __restrict__ in_ndhwc,
    DType io_dtype,
    void* __restrict__ col_mk,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_in,
    int32_t out_h,
    int32_t out_w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start,
    int32_t num_rows)
{
    const int32_t k_spatial = k_t * k_h * k_w;
    const int32_t k_dim = k_spatial * c_in;
    const int64_t total = static_cast<int64_t>(num_rows) * k_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / k_dim);
    const int32_t k_col = static_cast<int32_t>(idx % k_dim);
    const int32_t ks = k_col / c_in;
    const int32_t ci = k_col % c_in;

    const int32_t kw = ks % k_w;
    const int32_t ks_th = ks / k_w;
    const int32_t kh = ks_th % k_h;
    const int32_t kt = ks_th / k_h;

    const int32_t ohw = out_h * out_w;
    const int32_t global_row = row_start + r;
    const int32_t ot = global_row / ohw;
    const int32_t rem = global_row % ohw;
    const int32_t oh = rem / out_w;
    const int32_t ow = rem % out_w;

    const int32_t it = ot * stride_t - front_pad_t + kt;
    float val = 0.0f;
    if (it >= 0 && it < in_t) {
        const int32_t ih = reflect_coord_dev(oh * stride_h - pad_top + kh, in_h);
        const int32_t iw = reflect_coord_dev(ow * stride_w - pad_left + kw, in_w);
        const int64_t src_idx = ((static_cast<int64_t>(it) * in_h + ih) * in_w + iw) * c_in + ci;
        val = load_elem_f32(in_ndhwc, io_dtype, src_idx);
    }
    store_elem_from_f32(col_mk, io_dtype, idx, val);
}

__global__ __launch_bounds__(256)
void k_video_enc_f32_bias_residual_to_ndhwc(
    const float* __restrict__ acc_mn_f32,
    const float* __restrict__ bias_f32,
    const void* __restrict__ residual_ndhwc_row,
    DType out_dtype,
    void* __restrict__ out_ndhwc_row,
    int32_t num_rows,
    int32_t c_out)
{
    const int64_t total = static_cast<int64_t>(num_rows) * c_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;

    const int32_t co = static_cast<int32_t>(idx % c_out);
    float v = acc_mn_f32[idx];
    if (bias_f32 != nullptr) {
        v += bias_f32[co];
    }
    if (residual_ndhwc_row != nullptr) {
        v += load_elem_f32(residual_ndhwc_row, out_dtype, idx);
    }
    store_elem_from_f32(out_ndhwc_row, out_dtype, idx, v);
}

} // namespace

void launch_video_enc_repack_weight_oikdhw_to_ok(
    const void* src_oikdhw,
    DType src_dtype,
    void* dst_ok_ndhwc,
    DType dst_dtype,
    int32_t c_out,
    int32_t c_in,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(c_out) * c_in * k_t * k_h * k_w;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_repack_weight_oikdhw_to_ok,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        src_oikdhw, src_dtype, dst_ok_ndhwc, dst_dtype, c_out, c_in, k_t, k_h, k_w);
}

void launch_video_enc_ncthw_to_ndhwc(
    const float* in_ncthw,
    void* out_ndhwc,
    DType out_dtype,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    bool apply_imagenet_norm,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(channels) * t * h * w;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_ncthw_to_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ncthw, out_ndhwc, out_dtype, channels, t, h, w, apply_imagenet_norm);
}

void launch_video_enc_ndhwc_to_ncthw_f32(
    const void* in_ndhwc,
    DType in_dtype,
    float* out_ncthw,
    int32_t channels,
    int32_t t,
    int32_t h,
    int32_t w,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(channels) * t * h * w;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_ndhwc_to_ncthw_f32,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ndhwc, in_dtype, out_ncthw, channels, t, h, w);
}

void launch_video_enc_temporal_groupnorm_stats_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    float* partial_scratch,
    float* out_mean_tg,
    float* out_rstd_tg,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    float eps,
    hipStream_t stream)
{
    if (t <= 0 || h <= 0 || w <= 0 || channels <= 0 || num_groups <= 0) return;
    const int32_t cpg = channels / num_groups;
    const int64_t group_elems = static_cast<int64_t>(h) * w * cpg;
    const int32_t needed_chunks = static_cast<int32_t>((group_elems + 255) / 256);
    const int32_t num_chunks = std::clamp(needed_chunks, 1, kMaxGnSpatialChunks);
    const int32_t total_tg = t * num_groups;

    float* partial_sum = partial_scratch;
    float* partial_sq = partial_scratch + static_cast<size_t>(total_tg) * kMaxGnSpatialChunks;

    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_partial_ndhwc,
        dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(total_tg), 1),
        dim3(256, 1, 1), 0, stream,
        x_ndhwc, x_dtype, partial_sum, partial_sq, t, h, w, channels, num_groups, num_chunks);

    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_finalize,
        dim3(static_cast<uint32_t>(total_tg), 1, 1),
        dim3(64, 1, 1), 0, stream,
        partial_sum, partial_sq, out_mean_tg, out_rstd_tg, total_tg, num_chunks, group_elems, eps);
}

void launch_video_enc_temporal_groupnorm_silu_ndhwc(
    const void* x_ndhwc,
    DType x_dtype,
    const float* gamma_f32,
    const float* beta_f32,
    const float* mean_tg,
    const float* rstd_tg,
    void* y_ndhwc,
    DType y_dtype,
    int32_t t,
    int32_t h,
    int32_t w,
    int32_t channels,
    int32_t num_groups,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(t) * h * w * channels;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_temporal_gn_silu_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        x_ndhwc, x_dtype, gamma_f32, beta_f32, mean_tg, rstd_tg, y_ndhwc, y_dtype,
        t, h, w, channels, num_groups);
}

void launch_video_enc_causal_im2col3d_ndhwc_tile(
    const void* in_ndhwc,
    DType io_dtype,
    void* col_mk,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t c_in,
    int32_t out_h,
    int32_t out_w,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    int32_t stride_t,
    int32_t stride_h,
    int32_t stride_w,
    int32_t front_pad_t,
    int32_t pad_top,
    int32_t pad_left,
    int32_t row_start,
    int32_t num_rows,
    hipStream_t stream)
{
    if (num_rows <= 0 || c_in <= 0) return;
    const int32_t k_spatial = k_t * k_h * k_w;
    if ((io_dtype == DType::F16 || io_dtype == DType::BF16) && (c_in % 8) == 0) {
        const int32_t c_vec = c_in / 8;
        hipLaunchKernelGGL(
            k_video_enc_causal_im2col3d_vec8,
            dim3(static_cast<uint32_t>(num_rows), static_cast<uint32_t>(k_spatial), 1),
            dim3(64, 1, 1), 0, stream,
            reinterpret_cast<const uint4*>(in_ndhwc),
            reinterpret_cast<uint4*>(col_mk),
            in_t, in_h, in_w, c_vec, out_h, out_w, k_spatial, k_h, k_w,
            stride_t, stride_h, stride_w, front_pad_t, pad_top, pad_left, row_start);
        return;
    }
    const int64_t total = static_cast<int64_t>(num_rows) * k_spatial * c_in;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_causal_im2col3d_scalar,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        in_ndhwc, io_dtype, col_mk, in_t, in_h, in_w, c_in, out_h, out_w,
        k_t, k_h, k_w, stride_t, stride_h, stride_w, front_pad_t, pad_top, pad_left,
        row_start, num_rows);
}

void launch_video_enc_f32_bias_residual_to_ndhwc(
    const float* acc_mn_f32,
    const float* bias_f32,
    const void* residual_ndhwc_row,
    DType out_dtype,
    void* out_ndhwc_row,
    int32_t num_rows,
    int32_t c_out,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(num_rows) * c_out;
    if (total <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        k_video_enc_f32_bias_residual_to_ndhwc,
        dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream,
        acc_mn_f32, bias_f32, residual_ndhwc_row, out_dtype, out_ndhwc_row, num_rows, c_out);
}

} // namespace r9700::video_vae::gpu_enc_kernels
