#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include <cmath>

namespace r9700::upscaler_3d::kernels {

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

__global__ __launch_bounds__(256)
void k_latent_second_norm_ncthw_to_ndhwc(
    const float* __restrict__ in_ncthw,
    const float* __restrict__ mean_c,
    const float* __restrict__ std_c,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int64_t sp = sp_b % thw;

    float v = __bfloat162float(__float2bfloat16(in_ncthw[(static_cast<int64_t>(b) * channels + c) * thw + sp]));
    float m = __bfloat162float(__float2bfloat16(mean_c[c]));
    float s = __bfloat162float(__float2bfloat16(std_c[c]));
    float diff = __bfloat162float(__float2bfloat16(v - m));
    out_ndhwc[idx] = __float2bfloat16(diff / s);
}

__global__ __launch_bounds__(256)
void k_latent_denorm_ndhwc_to_ncthw(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    const float* __restrict__ mean_c,
    const float* __restrict__ std_c,
    float* __restrict__ out_ncthw,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int64_t sp = sp_b % thw;

    float v = __bfloat162float(in_ndhwc[idx]);
    float m = __bfloat162float(__float2bfloat16(mean_c[c]));
    float s = __bfloat162float(__float2bfloat16(std_c[c]));
    out_ncthw[(static_cast<int64_t>(b) * channels + c) * thw + sp] =
        __bfloat162float(__float2bfloat16(fmaf(v, s, m)));
}

// Clip-wide GroupNorm partial sum/sq_sum reduction on NDHWC [B, T, H, W, C].
// Grid: (spatial_chunks, B * G). Each block of 256 threads (8 Wave32) reduces a slice of THW * (C/G).
__global__ __launch_bounds__(256)
void k_group_norm_stats_ndhwc(
    const __hip_bfloat16* __restrict__ x_ndhwc,
    float* __restrict__ group_sum,
    float* __restrict__ group_sq_sum,
    int32_t batch, int32_t t, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];

    int32_t bg = static_cast<int32_t>(blockIdx.y);
    if (bg >= batch * num_groups) return;
    int32_t b = bg / num_groups;
    int32_t g = bg % num_groups;
    int32_t c_per_g = channels / num_groups;
    int32_t c_base = g * c_per_g;

    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t group_elems = thw * c_per_g;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const __hip_bfloat16* b_ptr = x_ndhwc + static_cast<int64_t>(b) * thw * channels;
    float s = 0.0f;
    float sq = 0.0f;
    for (int64_t i = tid; i < group_elems; i += stride) {
        int64_t sp = i / c_per_g;
        int32_t ci = static_cast<int32_t>(i % c_per_g);
        float v = __bfloat162float(b_ptr[sp * channels + c_base + ci]);
        s += v;
        sq += v * v;
    }

    s = wave32_sum(s);
    sq = wave32_sum(sq);

    int32_t lane = threadIdx.x & 31;
    int32_t wid = threadIdx.x >> 5;
    if (lane == 0) {
        lds_sum[wid] = s;
        lds_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float ws = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        ws = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            atomicAdd(&group_sum[bg], ws);
            atomicAdd(&group_sq_sum[bg], wsq);
        }
    }
}

__global__ __launch_bounds__(64)
void k_group_norm_finalize_stats(
    const float* __restrict__ group_sum,
    const float* __restrict__ group_sq_sum,
    float* __restrict__ out_mean,
    float* __restrict__ out_rstd,
    int32_t total_bg,
    int64_t elems_per_group,
    float eps)
{
    int32_t bg = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bg >= total_bg) return;
    float inv_n = 1.0f / static_cast<float>(elems_per_group);
    float mean = group_sum[bg] * inv_n;
    float var = fmaxf(0.0f, group_sq_sum[bg] * inv_n - mean * mean);
    out_mean[bg] = mean;
    out_rstd[bg] = rsqrtf(var + eps);
}

__global__ __launch_bounds__(256)
void k_fused_group_norm_mod_silu_ndhwc(
    const __hip_bfloat16* __restrict__ x_ndhwc_slab,
    const __hip_bfloat16* __restrict__ norm_weight,
    const __hip_bfloat16* __restrict__ norm_bias,
    const float* __restrict__ clip_mean,
    const float* __restrict__ clip_rstd,
    const __hip_bfloat16* __restrict__ mod_scale,
    const __hip_bfloat16* __restrict__ mod_shift,
    __hip_bfloat16* __restrict__ out_ndhwc_slab,
    int32_t batch, int32_t t_slab, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups)
{
    int64_t thw = static_cast<int64_t>(t_slab) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / thw);
    int32_t c_per_g = channels / num_groups;
    int32_t g = c / c_per_g;

    float mean = clip_mean[b * num_groups + g];
    float rstd = clip_rstd[b * num_groups + g];
    float x = __bfloat162float(x_ndhwc_slab[idx]);
    float gn = (x - mean) * rstd;

    float w_eff = __bfloat162float(norm_weight[c]);
    float b_eff = __bfloat162float(norm_bias[c]);
    if (mod_scale) {
        float s = __bfloat162float(__float2bfloat16(1.0f + __bfloat162float(mod_scale[c])));
        float sh = mod_shift ? __bfloat162float(mod_shift[c]) : 0.0f;
        w_eff = __bfloat162float(__float2bfloat16(w_eff * s));
        b_eff = __bfloat162float(__float2bfloat16(fmaf(b_eff, s, sh)));
    }
    out_ndhwc_slab[idx] = __float2bfloat16(fast_silu(fmaf(gn, w_eff, b_eff)));
}

// L3-resident 3D im2col tile builder: extracts [num_rows, kT * kH * kW * C_in] in NDHWC K-order
// matching repacked weight [C_out, kT * kH * kW * C_in] for coalesced vector loads.
__global__ __launch_bounds__(64)
void k_im2col3d_bf16_tile_vec8(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ col_vec,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_vec,
    int32_t k_spatial, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start)
{
    uint32_t r = blockIdx.x;
    uint32_t ks = blockIdx.y;

    uint32_t kw_u = static_cast<uint32_t>(k_w);
    uint32_t kh_u = static_cast<uint32_t>(k_h);
    int32_t dw = static_cast<int32_t>(ks % kw_u);
    uint32_t ks_th = ks / kw_u;
    int32_t dh = static_cast<int32_t>(ks_th % kh_u);
    int32_t dt = static_cast<int32_t>(ks_th / kh_u);

    uint32_t w_u = static_cast<uint32_t>(w);
    uint32_t hw_u = static_cast<uint32_t>(h) * w_u;
    uint32_t global_row = static_cast<uint32_t>(row_start) + r;
    int32_t to = static_cast<int32_t>(global_row / hw_u);
    uint32_t rem = global_row % hw_u;
    int32_t ho = static_cast<int32_t>(rem / w_u);
    int32_t wo = static_cast<int32_t>(rem % w_u);

    int32_t ti = to + dt - pad_t;
    int32_t hi = ho + dh - pad_h;
    int32_t wi = wo + dw - pad_w;

    uint4* dst = col_vec + (static_cast<int64_t>(r) * k_spatial + static_cast<int64_t>(ks)) * c_vec;
    if (ti >= 0 && ti < t_slab && hi >= 0 && hi < h && wi >= 0 && wi < w) {
        const uint4* src = in_vec + ((static_cast<int64_t>(ti) * h + hi) * w + wi) * c_vec;
        for (int32_t v = static_cast<int32_t>(threadIdx.x); v < c_vec; v += static_cast<int32_t>(blockDim.x)) {
            dst[v] = src[v];
        }
    } else {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (int32_t v = static_cast<int32_t>(threadIdx.x); v < c_vec; v += static_cast<int32_t>(blockDim.x)) {
            dst[v] = zero;
        }
    }
}

__global__ __launch_bounds__(256)
void k_im2col3d_bf16_tile(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ col_out,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_in,
    int32_t k_t, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start, int32_t num_rows)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t k_dim = static_cast<int64_t>(k_spatial) * c_in;
    int64_t total = static_cast<int64_t>(num_rows) * k_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t r = static_cast<int32_t>(idx / k_dim);
    int64_t k_idx = idx % k_dim;
    int32_t ci = static_cast<int32_t>(k_idx % c_in);
    int32_t ks = static_cast<int32_t>(k_idx / c_in);
    int32_t dw = ks % k_w;
    int32_t ks_th = ks / k_w;
    int32_t dh = ks_th % k_h;
    int32_t dt = ks_th / k_h;

    int64_t hw = static_cast<int64_t>(h) * w;
    int64_t global_row = static_cast<int64_t>(row_start) + r;
    int32_t to = static_cast<int32_t>(global_row / hw);
    int32_t rem = static_cast<int32_t>(global_row % hw);
    int32_t ho = rem / w;
    int32_t wo = rem % w;

    int32_t ti = to + dt - pad_t;
    int32_t hi = ho + dh - pad_h;
    int32_t wi = wo + dw - pad_w;

    __hip_bfloat16 val = __float2bfloat16(0.0f);
    if (ti >= 0 && ti < t_slab && hi >= 0 && hi < h && wi >= 0 && wi < w) {
        val = in_ndhwc[((static_cast<int64_t>(ti) * h + hi) * w + wi) * c_in + ci];
    }
    col_out[idx] = val;
}

// Repack PyTorch Conv3d weight [C_out, C_in, kT, kH, kW] -> [C_out, kT, kH, kW, C_in] to match coalesced NDHWC im2col.
__global__ __launch_bounds__(256)
void k_repack_conv3d_weight_oikdhw_to_ok(
    const __hip_bfloat16* __restrict__ w_oikdhw,
    __hip_bfloat16* __restrict__ w_ok,
    int32_t c_out, int32_t c_in, int32_t k_t, int32_t k_h, int32_t k_w)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t k_dim = static_cast<int64_t>(k_spatial) * c_in;
    int64_t total = static_cast<int64_t>(c_out) * k_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t co = static_cast<int32_t>(idx / k_dim);
    int64_t k_idx = idx % k_dim;
    int32_t ci = static_cast<int32_t>(k_idx % c_in);
    int32_t ks = static_cast<int32_t>(k_idx / c_in);

    int64_t src_idx = (static_cast<int64_t>(co) * c_in + ci) * k_spatial + ks;
    w_ok[idx] = w_oikdhw[src_idx];
}

__global__ __launch_bounds__(256)
void k_temporal_dwconv_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc_slab,
    const __hip_bfloat16* __restrict__ dw_weight,
    const __hip_bfloat16* __restrict__ dw_bias,
    __hip_bfloat16* __restrict__ out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t k_t)
{
    int64_t hw_c = static_cast<int64_t>(h) * w * channels;
    int64_t total = static_cast<int64_t>(batch) * t_valid_len * hw_c;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t rem = idx / channels;
    int64_t sp = rem % (static_cast<int64_t>(h) * w);
    int64_t bt = rem / (static_cast<int64_t>(h) * w);
    int32_t tv = static_cast<int32_t>(bt % t_valid_len);
    int32_t b = static_cast<int32_t>(bt / t_valid_len);

    int32_t t_center = t_valid_offset + tv;
    int32_t pad = k_t / 2;
    float acc = dw_bias ? __bfloat162float(dw_bias[c]) : 0.0f;
    const __hip_bfloat16* w_ptr = dw_weight + static_cast<int64_t>(c) * k_t;
    int64_t b_base = static_cast<int64_t>(b) * t_slab * hw_c;

    for (int32_t kt = 0; kt < k_t; ++kt) {
        int32_t ti = t_center + kt - pad;
        if (ti >= 0 && ti < t_slab) {
            float x = __bfloat162float(in_ndhwc_slab[b_base + static_cast<int64_t>(ti) * hw_c + sp * channels + c]);
            acc += x * __bfloat162float(w_ptr[kt]);
        }
    }
    out_ndhwc_valid[idx] = __float2bfloat16(acc);
}

__device__ __forceinline__ void interp_axis(int32_t out_i, int32_t in_len, int32_t out_len, int32_t& i0, int32_t& i1, float& lam) {
    if (out_len == in_len || in_len == 1) {
        i0 = out_i < in_len ? out_i : (in_len - 1);
        i1 = i0;
        lam = 0.0f;
        return;
    }
    float scale = static_cast<float>(in_len) / static_cast<float>(out_len);
    float src = (static_cast<float>(out_i) + 0.5f) * scale - 0.5f;
    if (src <= 0.0f) {
        i0 = 0;
        i1 = 0;
        lam = 0.0f;
    } else if (src >= static_cast<float>(in_len - 1)) {
        i0 = in_len - 1;
        i1 = in_len - 1;
        lam = 0.0f;
    } else {
        float fl = floorf(src);
        i0 = static_cast<int32_t>(fl);
        i1 = i0 + 1;
        lam = src - fl;
    }
}

__global__ __launch_bounds__(256)
void k_trilinear_upsample3d_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t channels)
{
    int64_t out_thw = static_cast<int64_t>(out_t) * out_h * out_w;
    int64_t total = static_cast<int64_t>(batch) * out_thw * channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % channels);
    int64_t sp_b = idx / channels;
    int32_t b = static_cast<int32_t>(sp_b / out_thw);
    int64_t sp = sp_b % out_thw;
    int32_t ow = static_cast<int32_t>(sp % out_w);
    int64_t th = sp / out_w;
    int32_t oh = static_cast<int32_t>(th % out_h);
    int32_t ot = static_cast<int32_t>(th / out_h);

    int32_t t0, t1, h0, h1, w0, w1;
    float wt, wh, ww;
    interp_axis(ot, in_t, out_t, t0, t1, wt);
    interp_axis(oh, in_h, out_h, h0, h1, wh);
    interp_axis(ow, in_w, out_w, w0, w1, ww);

    int64_t in_thw = static_cast<int64_t>(in_t) * in_h * in_w;
    const __hip_bfloat16* b_in = in_ndhwc + static_cast<int64_t>(b) * in_thw * channels + c;

    auto rd = [&](int32_t ti, int32_t hi, int32_t wi) {
        return __bfloat162float(b_in[((static_cast<int64_t>(ti) * in_h + hi) * in_w + wi) * channels]);
    };

    float c00 = fmaf(rd(t0, h0, w1) - rd(t0, h0, w0), ww, rd(t0, h0, w0));
    float c01 = fmaf(rd(t0, h1, w1) - rd(t0, h1, w0), ww, rd(t0, h1, w0));
    float c10 = fmaf(rd(t1, h0, w1) - rd(t1, h0, w0), ww, rd(t1, h0, w0));
    float c11 = fmaf(rd(t1, h1, w1) - rd(t1, h1, w0), ww, rd(t1, h1, w0));
    float c0 = fmaf(c01 - c00, wh, c00);
    float c1 = fmaf(c11 - c10, wh, c10);
    out_ndhwc[idx] = __float2bfloat16(fmaf(c1 - c0, wt, c0));
}

__global__ __launch_bounds__(256)
void k_pixel_shuffle_2x_ndhwc(
    const __hip_bfloat16* __restrict__ in_ndhwc,
    __hip_bfloat16* __restrict__ out_ndhwc,
    int32_t batch, int32_t t, int32_t h, int32_t w, int32_t out_channels)
{
    int32_t out_h = h * 2;
    int32_t out_w = w * 2;
    int64_t out_thw = static_cast<int64_t>(t) * out_h * out_w;
    int64_t total = static_cast<int64_t>(batch) * out_thw * out_channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t c = static_cast<int32_t>(idx % out_channels);
    int64_t sp_b = idx / out_channels;
    int32_t b = static_cast<int32_t>(sp_b / out_thw);
    int64_t sp = sp_b % out_thw;
    int32_t ow = static_cast<int32_t>(sp % out_w);
    int64_t th = sp / out_w;
    int32_t oh = static_cast<int32_t>(th % out_h);
    int32_t ti = static_cast<int32_t>(th / out_h);

    int32_t hi = oh >> 1;
    int32_t wi = ow >> 1;
    int32_t sub = ((oh & 1) << 1) | (ow & 1);
    int32_t in_c = out_channels * 4;
    int64_t src_idx = (((static_cast<int64_t>(b) * t + ti) * h + hi) * w + wi) * in_c + c * 4 + sub;
    out_ndhwc[idx] = in_ndhwc[src_idx];
}

__global__ __launch_bounds__(256)
void k_residual_add_slab_ndhwc(
    __hip_bfloat16* __restrict__ dst_clip_ndhwc,
    const __hip_bfloat16* __restrict__ delta_slab_ndhwc,
    int32_t t_dst_offset,
    int32_t t_slab_offset,
    int32_t t_len,
    int32_t clip_t,
    int32_t slab_t,
    int32_t h, int32_t w, int32_t channels)
{
    (void)clip_t;
    (void)slab_t;
    int64_t hw_c = static_cast<int64_t>(h) * w * channels;
    int64_t total = static_cast<int64_t>(t_len) * hw_c;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int64_t dst_idx = static_cast<int64_t>(t_dst_offset) * hw_c + idx;
    int64_t src_idx = static_cast<int64_t>(t_slab_offset) * hw_c + idx;
    float v = __bfloat162float(dst_clip_ndhwc[dst_idx]) + __bfloat162float(delta_slab_ndhwc[src_idx]);
    dst_clip_ndhwc[dst_idx] = __float2bfloat16(v);
}

__global__ __launch_bounds__(256)
void k_silu_bf16(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(fast_silu(__bfloat162float(src[idx])));
}

} // namespace

void launch_latent_SecondNorm_ncthw_to_ndhwc(
    const float* in_ncthw,
    const float* mean_c,
    const float* std_c,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_latent_second_norm_ncthw_to_ndhwc, grid, block, 0, stream,
                       in_ncthw, mean_c, std_c, out_ndhwc, batch, channels, t, h, w);
}

void launch_latent_denorm_ndhwc_to_ncthw(
    const __hip_bfloat16* in_ndhwc,
    const float* mean_c,
    const float* std_c,
    float* out_ncthw,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_latent_denorm_ndhwc_to_ncthw, grid, block, 0, stream,
                       in_ndhwc, mean_c, std_c, out_ncthw, batch, channels, t, h, w);
}

void launch_group_norm_stats_ndhwc(
    const __hip_bfloat16* x_ndhwc,
    float* group_sum,
    float* group_sq_sum,
    int32_t batch, int32_t t, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream)
{
    int32_t total_bg = batch * num_groups;
    if (total_bg <= 0) return;
    (void)hipMemsetAsync(group_sum, 0, static_cast<size_t>(total_bg) * sizeof(float), stream);
    (void)hipMemsetAsync(group_sq_sum, 0, static_cast<size_t>(total_bg) * sizeof(float), stream);
    int64_t group_elems = static_cast<int64_t>(t) * h * w * (channels / num_groups);
    uint32_t chunks = static_cast<uint32_t>(std::min<int64_t>(128, (group_elems + 255) / 256));
    dim3 block(256);
    dim3 grid(chunks, static_cast<uint32_t>(total_bg));
    hipLaunchKernelGGL(k_group_norm_stats_ndhwc, grid, block, 0, stream,
                       x_ndhwc, group_sum, group_sq_sum, batch, t, h, w, channels, num_groups);
}

void launch_group_norm_finalize_stats(
    const float* group_sum,
    const float* group_sq_sum,
    float* out_mean,
    float* out_rstd,
    int32_t batch, int32_t num_groups,
    int64_t elems_per_group, float eps,
    hipStream_t stream)
{
    int32_t total_bg = batch * num_groups;
    if (total_bg <= 0) return;
    dim3 block(64);
    dim3 grid(static_cast<uint32_t>((total_bg + 63) / 64));
    hipLaunchKernelGGL(k_group_norm_finalize_stats, grid, block, 0, stream,
                       group_sum, group_sq_sum, out_mean, out_rstd, total_bg, elems_per_group, eps);
}

void launch_fused_group_norm_mod_silu_ndhwc(
    const __hip_bfloat16* x_ndhwc_slab,
    const __hip_bfloat16* norm_weight,
    const __hip_bfloat16* norm_bias,
    const float* clip_mean,
    const float* clip_rstd,
    const __hip_bfloat16* mod_scale,
    const __hip_bfloat16* mod_shift,
    __hip_bfloat16* out_ndhwc_slab,
    int32_t batch, int32_t t_slab, int32_t h, int32_t w,
    int32_t channels, int32_t num_groups,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t_slab * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_fused_group_norm_mod_silu_ndhwc, grid, block, 0, stream,
                       x_ndhwc_slab, norm_weight, norm_bias, clip_mean, clip_rstd,
                       mod_scale, mod_shift, out_ndhwc_slab, batch, t_slab, h, w, channels, num_groups);
}

void launch_im2col3d_bf16_tile(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* col_out,
    int32_t t_slab, int32_t h, int32_t w, int32_t c_in,
    int32_t k_t, int32_t k_h, int32_t k_w,
    int32_t pad_t, int32_t pad_h, int32_t pad_w,
    int32_t row_start, int32_t num_rows,
    hipStream_t stream)
{
    int32_t k_spatial = k_t * k_h * k_w;
    int64_t total = static_cast<int64_t>(num_rows) * k_spatial * c_in;
    if (total <= 0) return;

    const bool aligned_16b =
        ((reinterpret_cast<uintptr_t>(in_ndhwc) & 0xFu) == 0u) &&
        ((reinterpret_cast<uintptr_t>(col_out) & 0xFu) == 0u);
    if ((c_in % 8 == 0) && aligned_16b && k_spatial <= 65535) {
        dim3 block(64);
        dim3 grid(static_cast<uint32_t>(num_rows), static_cast<uint32_t>(k_spatial));
        hipLaunchKernelGGL(
            k_im2col3d_bf16_tile_vec8, grid, block, 0, stream,
            reinterpret_cast<const uint4*>(in_ndhwc),
            reinterpret_cast<uint4*>(col_out),
            t_slab, h, w, c_in / 8,
            k_spatial, k_h, k_w,
            pad_t, pad_h, pad_w, row_start);
        return;
    }

    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_im2col3d_bf16_tile, grid, block, 0, stream,
                       in_ndhwc, col_out, t_slab, h, w, c_in,
                       k_t, k_h, k_w, pad_t, pad_h, pad_w, row_start, num_rows);
}

void launch_temporal_dwconv_ndhwc(
    const __hip_bfloat16* in_ndhwc_slab,
    const __hip_bfloat16* dw_weight,
    const __hip_bfloat16* dw_bias,
    __hip_bfloat16* out_ndhwc_valid,
    int32_t batch, int32_t t_slab, int32_t t_valid_offset, int32_t t_valid_len,
    int32_t h, int32_t w, int32_t channels, int32_t k_t,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t_valid_len * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_temporal_dwconv_ndhwc, grid, block, 0, stream,
                       in_ndhwc_slab, dw_weight, dw_bias, out_ndhwc_valid,
                       batch, t_slab, t_valid_offset, t_valid_len, h, w, channels, k_t);
}

void launch_trilinear_upsample3d_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t channels,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * out_t * out_h * out_w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_trilinear_upsample3d_ndhwc, grid, block, 0, stream,
                       in_ndhwc, out_ndhwc, batch, in_t, in_h, in_w, out_t, out_h, out_w, channels);
}

void launch_pixel_shuffle_2x_ndhwc(
    const __hip_bfloat16* in_ndhwc,
    __hip_bfloat16* out_ndhwc,
    int32_t batch, int32_t t, int32_t h, int32_t w, int32_t out_channels,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * (h * 2) * (w * 2) * out_channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_pixel_shuffle_2x_ndhwc, grid, block, 0, stream,
                       in_ndhwc, out_ndhwc, batch, t, h, w, out_channels);
}

void launch_residual_add_slab_ndhwc(
    __hip_bfloat16* dst_clip_ndhwc,
    const __hip_bfloat16* delta_slab_ndhwc,
    int32_t t_dst_offset,
    int32_t t_slab_offset,
    int32_t t_len,
    int32_t clip_t,
    int32_t slab_t,
    int32_t h, int32_t w, int32_t channels,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(t_len) * h * w * channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_residual_add_slab_ndhwc, grid, block, 0, stream,
                       dst_clip_ndhwc, delta_slab_ndhwc, t_dst_offset, t_slab_offset,
                       t_len, clip_t, slab_t, h, w, channels);
}

void launch_repack_conv3d_weight_oikdhw_to_ok(
    const __hip_bfloat16* w_oikdhw,
    __hip_bfloat16* w_ok_ndhwc_order,
    int32_t c_out, int32_t c_in, int32_t k_t, int32_t k_h, int32_t k_w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(c_out) * c_in * k_t * k_h * k_w;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_repack_conv3d_weight_oikdhw_to_ok, grid, block, 0, stream,
                       w_oikdhw, w_ok_ndhwc_order, c_out, c_in, k_t, k_h, k_w);
}

void launch_silu_bf16(
    const __hip_bfloat16* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_silu_bf16, grid, block, 0, stream, src, dst, numel);
}

} // namespace r9700::upscaler_3d::kernels
