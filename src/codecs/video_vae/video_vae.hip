#include "codecs/video_vae/video_vae.hpp"
#include <cmath>

namespace r9700::video_vae::kernels {

namespace {

using s16x8 = short __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kLog2E = 1.44269504088896340736f;

// Pure gfx1201 Wave32 butterfly sum using DPP + permlane16 + permlanex16 (zero ds_bpermute!).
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

// Cross-half Wave32 lane^16 swap (v_permlanex16_b32, zero ds_bpermute!).
__device__ __forceinline__ float swap_half_wave32(float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__global__ __launch_bounds__(256)
void k_denorm_post_quant_to_tokens_bf16(
    const float* __restrict__ z_norm_ncthw,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    const float* __restrict__ post_quant_w_f32,
    const float* __restrict__ post_quant_b_f32,
    __hip_bfloat16* __restrict__ out_tokens_bf16,
    int32_t batch, int32_t c_in, int32_t c_out,
    int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    int64_t total = static_cast<int64_t>(batch) * thw * c_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t co = static_cast<int32_t>(idx % c_out);
    int64_t b_sp = idx / c_out;
    int32_t b = static_cast<int32_t>(b_sp / thw);
    int64_t sp = b_sp % thw;

    float acc = post_quant_b_f32 ? post_quant_b_f32[co] : 0.0f;
    const float* w_row = post_quant_w_f32 + static_cast<int64_t>(co) * c_in;
    const float* b_z = z_norm_ncthw + static_cast<int64_t>(b) * c_in * thw + sp;
    for (int32_t ci = 0; ci < c_in; ++ci) {
        float z_raw = fmaf(b_z[static_cast<int64_t>(ci) * thw], latents_std[ci], latents_mean[ci]);
        acc = fmaf(z_raw, w_row[ci], acc);
    }
    out_tokens_bf16[idx] = __float2bfloat16(acc);
}

__global__ __launch_bounds__(256)
void k_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* __restrict__ patch_embeds,
    const __hip_bfloat16* __restrict__ register_tokens,
    __hip_bfloat16* __restrict__ out_seq,
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim)
{
    int32_t seq_len = num_patches + num_reg + 1;
    int64_t total = static_cast<int64_t>(batch) * seq_len * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t d = static_cast<int32_t>(idx % dim);
    int64_t b_s = idx / dim;
    int32_t s = static_cast<int32_t>(b_s % seq_len);
    int32_t b = static_cast<int32_t>(b_s / seq_len);

    __hip_bfloat16 val = __float2bfloat16(0.0f);
    if (s < num_patches) {
        val = patch_embeds[(static_cast<int64_t>(b) * num_patches + s) * dim + d];
    } else if (s < num_patches + num_reg && register_tokens != nullptr) {
        val = register_tokens[static_cast<int64_t>(s - num_patches) * dim + d];
    }
    out_seq[idx] = val;
}

__global__ __launch_bounds__(256)
void k_build_3d_rope_cos_sin(
    float* __restrict__ out_cos,
    float* __restrict__ out_sin,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base)
{
    int32_t half_rot = rot_dim >> 1;
    int32_t freqs_per_axis = rot_dim / 6; // n_dim == 3
    int32_t num_patches = latent_t * latent_h * latent_w;
    int32_t seq_len = num_patches + num_suffix;
    int64_t total = static_cast<int64_t>(seq_len) * half_rot;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t pair_idx = static_cast<int32_t>(idx % half_rot);
    int32_t s = static_cast<int32_t>(idx / half_rot);

    if (s >= num_patches || freqs_per_axis <= 0) {
        out_cos[idx] = 1.0f;
        out_sin[idx] = 0.0f;
        return;
    }

    int32_t lw = s % latent_w;
    int32_t th = s / latent_w;
    int32_t lh = th % latent_h;
    int32_t lt = th / latent_h;

    int32_t ax = pair_idx / freqs_per_axis;
    int32_t f = pair_idx % freqs_per_axis;

    float coord = 0.0f;
    if (ax == 0) {
        coord = 2.0f * ((static_cast<float>(lt) + 0.5f) / static_cast<float>(latent_t)) - 1.0f;
    } else if (ax == 1) {
        coord = 2.0f * ((static_cast<float>(lh) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
    } else {
        coord = 2.0f * ((static_cast<float>(lw) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
    }

    float exponent = static_cast<float>(6 * f) / static_cast<float>(rot_dim);
    float inv_freq = 1.0f / powf(rotary_base, exponent);
    float angle = kTwoPi * coord * inv_freq;
    out_cos[idx] = cosf(angle);
    out_sin[idx] = sinf(angle);
}

// 1 CTA (256 threads = 8 Wave32s) per row M.
__global__ __launch_bounds__(256)
void k_rmsnorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t D, float eps)
{
    __shared__ float lds_sq[8];
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * D;

    float sq = 0.0f;
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]);
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) {
        lds_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            lds_sq[0] = rsqrtf(wsq / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    float rstd = lds_sq[0];
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]) * rstd;
        if (weight != nullptr) {
            v *= __bfloat162float(weight[d]);
        }
        y_row[d] = __float2bfloat16(v);
    }
}

// 1 CTA (256 threads = 8 Wave32s) per row M for decoder.norm_out LayerNorm.
__global__ __launch_bounds__(256)
void k_layernorm_bf16(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ bias,
    __hip_bfloat16* __restrict__ y,
    int32_t M, int32_t D, float eps)
{
    __shared__ float lds_sum[8];
    __shared__ float lds_sq[8];
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= M) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;

    const __hip_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
    __hip_bfloat16* y_row = y + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int32_t d = tid; d < D; d += 256) {
        float v = __bfloat162float(x_row[d]);
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = wave32_sum(sum);
    sq = wave32_sum(sq);
    if (lane == 0) {
        lds_sum[wid] = sum;
        lds_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float ws = (lane < 8) ? lds_sum[lane] : 0.0f;
        float wsq = (lane < 8) ? lds_sq[lane] : 0.0f;
        ws = wave32_sum(ws);
        wsq = wave32_sum(wsq);
        if (lane == 0) {
            float inv_d = 1.0f / static_cast<float>(D);
            float mean = ws * inv_d;
            float var = fmaxf(0.0f, wsq * inv_d - mean * mean);
            lds_sum[0] = mean;
            lds_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    float mean = lds_sum[0];
    float rstd = lds_sq[0];
    for (int32_t d = tid; d < D; d += 256) {
        float gn = (__bfloat162float(x_row[d]) - mean) * rstd;
        float w = weight ? __bfloat162float(weight[d]) : 1.0f;
        float b = bias ? __bfloat162float(bias[d]) : 0.0f;
        y_row[d] = __float2bfloat16(fmaf(gn, w, b));
    }
}

// Per-head unit-scale QK RMSNorm + 3D Split-Half RoPE inplace on Q and K in qkv_bf16 [B*S, 3*H*D_head].
// 8 Wave32s per CTA -> 8 Q/K heads per CTA. Uses static LDS (4 KiB) for zero spills & zero scratch.
__global__ __launch_bounds__(256)
void k_qk_unit_rmsnorm_3d_rope_bf16(
    __hip_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps)
{
    __shared__ float s_rot[8][128];

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t wid = tid >> 5;
    int32_t lane = tid & 31;

    int64_t qk_heads_per_row = static_cast<int64_t>(2) * H;
    int64_t total_heads = static_cast<int64_t>(batch) * S * qk_heads_per_row;
    int64_t global_head = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    bool active = (global_head < total_heads);

    __hip_bfloat16* head_ptr = nullptr;
    const float* cos_row = nullptr;
    const float* sin_row = nullptr;
    int32_t half_rot = rot_dim >> 1;
    float rstd = 1.0f;

    if (active) {
        int64_t bs = global_head / qk_heads_per_row;
        int32_t qk_h = static_cast<int32_t>(global_head % qk_heads_per_row);
        int32_t h_idx = qk_h >> 1;
        int32_t is_k = qk_h & 1;
        int32_t s_idx = static_cast<int32_t>(bs % S);
        int64_t row_stride = static_cast<int64_t>(3) * H * D_head;
        head_ptr = qkv_bf16 + bs * row_stride + static_cast<int64_t>(3 * h_idx + is_k) * D_head;
        cos_row = cos_f32 + static_cast<int64_t>(s_idx) * half_rot;
        sin_row = sin_f32 + static_cast<int64_t>(s_idx) * half_rot;

        float sq = 0.0f;
        for (int32_t d = lane; d < D_head; d += 32) {
            float v = __bfloat162float(head_ptr[d]);
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        rstd = rsqrtf(sq / static_cast<float>(D_head) + eps);

        for (int32_t d = lane; d < D_head; d += 32) {
            float vn = __bfloat162float(head_ptr[d]) * rstd;
            if (d < rot_dim && d < 128) {
                s_rot[wid][d] = vn;
            } else {
                head_ptr[d] = __float2bfloat16(vn);
            }
        }
    }
    __syncthreads();

    if (active && rot_dim <= 128) {
        for (int32_t p = lane; p < half_rot; p += 32) {
            float x0 = s_rot[wid][p];
            float x1 = s_rot[wid][p + half_rot];
            float c = cos_row[p];
            float sn = sin_row[p];
            head_ptr[p] = __float2bfloat16(x0 * c - x1 * sn);
            head_ptr[p + half_rot] = __float2bfloat16(x0 * sn + x1 * c);
        }
    }
}

__global__ __launch_bounds__(256)
void k_swiglu_bf16(
    const __hip_bfloat16* __restrict__ gate_up,
    __hip_bfloat16* __restrict__ out,
    int32_t M, int32_t inner_dim)
{
    int64_t total = static_cast<int64_t>(M) * inner_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t col = static_cast<int32_t>(idx % inner_dim);
    int32_t row = static_cast<int32_t>(idx / inner_dim);
    const __hip_bfloat16* r_ptr = gate_up + static_cast<int64_t>(row) * (2 * inner_dim);
    float gate = __bfloat162float(r_ptr[col]);
    float up = __bfloat162float(r_ptr[inner_dim + col]);
    out[idx] = __float2bfloat16(fast_silu(gate) * up);
}

__global__ __launch_bounds__(256)
void k_gelu_bf16(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ y,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    y[idx] = __float2bfloat16(fast_gelu(__bfloat162float(x[idx])));
}

__global__ __launch_bounds__(256)
void k_scaled_residual_add_bf16(
    __hip_bfloat16* __restrict__ residual_inout,
    const __hip_bfloat16* __restrict__ delta,
    const __hip_bfloat16* __restrict__ scale_vec,
    int32_t M, int32_t D)
{
    int64_t total = static_cast<int64_t>(M) * D;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t col = static_cast<int32_t>(idx % D);
    float r = __bfloat162float(residual_inout[idx]);
    float d = __bfloat162float(delta[idx]);
    float s = scale_vec ? __bfloat162float(scale_vec[col]) : 1.0f;
    residual_inout[idx] = __float2bfloat16(fmaf(d, s, r));
}

__global__ __launch_bounds__(256)
void k_unpatchify_finalize_rgb_thwc(
    const __hip_bfloat16* __restrict__ proj_tokens,
    float* __restrict__ out_rgb_bthwc,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb)
{
    int32_t out_t = latent_t * patch_size_t;
    int32_t out_h = latent_h * patch_size;
    int32_t out_w = latent_w * patch_size;
    int64_t total_pixels = static_cast<int64_t>(batch) * out_t * out_h * out_w * out_channels;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int32_t c = static_cast<int32_t>(idx % out_channels);
    int64_t rem = idx / out_channels;
    int32_t fw = static_cast<int32_t>(rem % out_w);
    rem /= out_w;
    int32_t fh = static_cast<int32_t>(rem % out_h);
    rem /= out_h;
    int32_t ft = static_cast<int32_t>(rem % out_t);
    int32_t b = static_cast<int32_t>(rem / out_t);

    int32_t lt = ft / patch_size_t;
    int32_t dt = ft % patch_size_t;
    int32_t lh = fh / patch_size;
    int32_t dh = fh % patch_size;
    int32_t lw = fw / patch_size;
    int32_t dw = fw % patch_size;

    int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
    int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    int32_t sub = (((c * patch_size_t + dt) * patch_size + dh) * patch_size) + dw;

    const __hip_bfloat16* tok = proj_tokens +
        (static_cast<int64_t>(b) * seq_stride + pidx) * patch_dim;
    float v = __bfloat162float(tok[sub]);
    if (finalize_imagenet_rgb) {
        float std_c = (c == 0) ? 0.229f : ((c == 1) ? 0.224f : 0.225f);
        float mean_c = (c == 0) ? 0.485f : ((c == 1) ? 0.456f : 0.406f);
        v = fminf(fmaxf(fmaf(v, std_c, mean_c), 0.0f), 1.0f);
    }
    out_rgb_bthwc[idx] = v;
}

__global__ __launch_bounds__(256)
void k_patchify_rgb_thwc_to_bf16(
    const float* __restrict__ in_rgb_bthwc,
    __hip_bfloat16* __restrict__ out_patch_tokens,
    int32_t batch,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t channels, int32_t patch_size_t, int32_t patch_size)
{
    int32_t patch_dim = channels * patch_size_t * patch_size * patch_size;
    int64_t num_patches = static_cast<int64_t>(latent_t) * latent_h * latent_w;
    int64_t total = static_cast<int64_t>(batch) * num_patches * patch_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int32_t sub = static_cast<int32_t>(idx % patch_dim);
    int64_t bp = idx / patch_dim;
    int64_t pidx = bp % num_patches;
    int32_t b = static_cast<int32_t>(bp / num_patches);

    int32_t lw = static_cast<int32_t>(pidx % latent_w);
    int64_t th = pidx / latent_w;
    int32_t lh = static_cast<int32_t>(th % latent_h);
    int32_t lt = static_cast<int32_t>(th / latent_h);

    int32_t dw = sub % patch_size;
    int32_t t1 = sub / patch_size;
    int32_t dh = t1 % patch_size;
    int32_t t2 = t1 / patch_size;
    int32_t dt = t2 % patch_size_t;
    int32_t c = t2 / patch_size_t;

    int32_t in_t = latent_t * patch_size_t;
    int32_t in_h = latent_h * patch_size;
    int32_t in_w = latent_w * patch_size;
    int32_t ft = lt * patch_size_t + dt;
    int32_t fh = lh * patch_size + dh;
    int32_t fw = lw * patch_size + dw;

    int64_t in_idx = ((((static_cast<int64_t>(b) * in_t + ft) * in_h + fh) * in_w + fw) * channels) + c;
    out_patch_tokens[idx] = __float2bfloat16(in_rgb_bthwc[in_idx]);
}

__global__ __launch_bounds__(256)
void k_convert_f16_to_bf16(
    const __half* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(__half2float(src[idx]));
}

__global__ __launch_bounds__(256)
void k_convert_f32_to_bf16(
    const float* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(src[idx]);
}

// Native gfx1201 Wave32 BF16 16x16x16 WMMA Online-Softmax FlashAttention for ViT3D D_head == 64.
// Grid: (ceil(S / 64), H, 1), Block: 128 threads (4 Wave32s, 16 query rows per wave).
// Streams KV in tiles of Bc = 32 using LDS smem_k[32][72] and transposed smem_vt[64][40].
__global__ __launch_bounds__(128)
void k_vit3d_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* __restrict__ qkv_bf16,
    __hip_bfloat16* __restrict__ out_bf16,
    int32_t S,
    int32_t H,
    float scale)
{
    constexpr int32_t kD = 64;
    constexpr int32_t kBc = 32;
    __shared__ alignas(16) short smem_k[kBc][72];
    __shared__ alignas(16) short smem_vt[kD][40];

    const int32_t qb64 = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t wave_id = tid >> 5;   // 0..3
    const int32_t lane = tid & 31;
    const int32_t half = lane >> 4;     // 0..1
    const int32_t idx16 = lane & 15;    // 0..15

    const int64_t qkv_stride = static_cast<int64_t>(3) * H * kD;
    const int64_t q_off_h = static_cast<int64_t>(3 * h + 0) * kD;
    const int64_t k_off_h = static_cast<int64_t>(3 * h + 1) * kD;
    const int64_t v_off_h = static_cast<int64_t>(3 * h + 2) * kD;

    const int32_t q_row = qb64 * 64 + wave_id * 16 + idx16;
    const int32_t q_clamped = (q_row < S) ? q_row : (S - 1);

    // Load Q[q_row, 0..63] into persistent registers (4 slices of 16 -> 8 bf16 per half-wave)
    s16x8 q_reg[4];
    const short* q_ptr = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(q_clamped) * qkv_stride + q_off_h);
    #pragma unroll
    for (int32_t ds = 0; ds < 4; ++ds) {
        q_reg[ds] = *reinterpret_cast<const s16x8*>(q_ptr + ds * 16 + half * 8);
    }

    f32x8 o_acc[4];
    #pragma unroll
    for (int32_t dt = 0; dt < 4; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale_log2e = scale * kLog2E;

    for (int32_t kb = 0; kb < S; kb += kBc) {
        // Cooperative load of K[32, 64] and V[32, 64] -> smem_vt[64, 32] across 128 threads (16 elems/thread)
        #pragma unroll
        for (int32_t p = 0; p < 16; ++p) {
            int32_t lin = tid + p * 128; // 0..2047
            int32_t r = lin >> 6;        // 0..31
            int32_t d = lin & 63;        // 0..63
            int32_t gk = kb + r;
            short kv = 0;
            short vv = 0;
            if (gk < S) {
                const short* row_base = reinterpret_cast<const short*>(qkv_bf16 + static_cast<int64_t>(gk) * qkv_stride);
                kv = row_base[k_off_h + d];
                vv = row_base[v_off_h + d];
            }
            smem_k[r][d] = kv;
            smem_vt[d][r] = vv;
        }
        __syncthreads();

        // Process the two 16-key sub-tiles (ks = 0, 1)
        #pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t k_sub_base = kb + ks * 16;
            if (k_sub_base < S) {
                f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int32_t ds = 0; ds < 4; ++ds) {
                    s16x8 a_k = *reinterpret_cast<const s16x8*>(&smem_k[ks * 16 + idx16][ds * 16 + half * 8]);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_k, q_reg[ds], s_acc);
                }

                const int32_t k_lane_base = k_sub_base + half * 8;
                float m_local = -1e30f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float sv = (k_lane_base + r < S) ? (s_acc[r] * scale_log2e) : -1e30f;
                    s_acc[r] = sv;
                    m_local = fmaxf(m_local, sv);
                }
                float m_sub = fmaxf(m_local, swap_half_wave32(m_local));
                if (m_sub > m_i) {
                    float alpha = __builtin_amdgcn_exp2f(m_i - m_sub);
                    l_i *= alpha;
                    #pragma unroll
                    for (int32_t dt = 0; dt < 4; ++dt) {
                        o_acc[dt] *= alpha;
                    }
                    m_i = m_sub;
                }

                s16x8 p_bf16;
                float p_sum = 0.0f;
                #pragma unroll
                for (int32_t r = 0; r < 8; ++r) {
                    float p_val = (k_lane_base + r < S) ? __builtin_amdgcn_exp2f(s_acc[r] - m_i) : 0.0f;
                    p_sum += p_val;
                    __hip_bfloat16 pb = __float2bfloat16(p_val);
                    p_bf16[r] = __builtin_bit_cast(short, pb);
                }
                l_i += p_sum + swap_half_wave32(p_sum);

                #pragma unroll
                for (int32_t dt = 0; dt < 4; ++dt) {
                    s16x8 a_vt = *reinterpret_cast<const s16x8*>(&smem_vt[dt * 16 + idx16][ks * 16 + half * 8]);
                    o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_vt, p_bf16, o_acc[dt]);
                }
            }
        }
        __syncthreads();
    }

    if (q_row < S) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        short* out_row = reinterpret_cast<short*>(out_bf16 + (static_cast<int64_t>(q_row) * H + h) * kD);
        #pragma unroll
        for (int32_t dt = 0; dt < 4; ++dt) {
            s16x8 out_vec;
            #pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                __hip_bfloat16 ob = __float2bfloat16(o_acc[dt][r] * inv_l);
                out_vec[r] = __builtin_bit_cast(short, ob);
            }
            *reinterpret_cast<s16x8*>(out_row + dt * 16 + half * 8) = out_vec;
        }
    }
}

} // namespace

void launch_denorm_post_quant_to_tokens_bf16(
    const float* z_norm_ncthw,
    const float* latents_mean,
    const float* latents_std,
    const float* post_quant_w_f32,
    const float* post_quant_b_f32,
    __hip_bfloat16* out_tokens_bf16,
    int32_t batch, int32_t c_in, int32_t c_out,
    int32_t t, int32_t h, int32_t w,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * t * h * w * c_out;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_denorm_post_quant_to_tokens_bf16, grid, block, 0, stream,
                       z_norm_ncthw, latents_mean, latents_std,
                       post_quant_w_f32, post_quant_b_f32, out_tokens_bf16,
                       batch, c_in, c_out, t, h, w);
}

void launch_append_register_and_zero_tokens_bf16(
    const __hip_bfloat16* patch_embeds,
    const __hip_bfloat16* register_tokens,
    __hip_bfloat16* out_seq,
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * (num_patches + num_reg + 1) * dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_append_register_and_zero_tokens_bf16, grid, block, 0, stream,
                       patch_embeds, register_tokens, out_seq, batch, num_patches, num_reg, dim);
}

void launch_build_3d_rope_cos_sin(
    float* out_cos,
    float* out_sin,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(latent_t * latent_h * latent_w + num_suffix) * (rot_dim / 2);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_build_3d_rope_cos_sin, grid, block, 0, stream,
                       out_cos, out_sin, latent_t, latent_h, latent_w, num_suffix, rot_dim, rotary_base);
}

void launch_rmsnorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* y,
    int32_t M, int32_t D, float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    hipLaunchKernelGGL(k_rmsnorm_bf16, grid, block, 0, stream, x, weight, y, M, D, eps);
}

void launch_layernorm_bf16(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const __hip_bfloat16* bias,
    __hip_bfloat16* y,
    int32_t M, int32_t D, float eps,
    hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>(M));
    hipLaunchKernelGGL(k_layernorm_bf16, grid, block, 0, stream, x, weight, bias, y, M, D, eps);
}

void launch_qk_unit_rmsnorm_3d_rope_bf16(
    __hip_bfloat16* qkv_bf16,
    const float* cos_f32,
    const float* sin_f32,
    int32_t batch, int32_t S, int32_t H, int32_t D_head, int32_t rot_dim,
    float eps,
    hipStream_t stream)
{
    int64_t total_heads = static_cast<int64_t>(batch) * S * 2 * H;
    if (total_heads <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total_heads + 7) / 8));
    hipLaunchKernelGGL(k_qk_unit_rmsnorm_3d_rope_bf16, grid, block, 0, stream,
                       qkv_bf16, cos_f32, sin_f32, batch, S, H, D_head, rot_dim, eps);
}

void launch_swiglu_bf16(
    const __hip_bfloat16* gate_up,
    __hip_bfloat16* out,
    int32_t M, int32_t inner_dim,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * inner_dim;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_swiglu_bf16, grid, block, 0, stream, gate_up, out, M, inner_dim);
}

void launch_gelu_bf16(
    const __hip_bfloat16* x,
    __hip_bfloat16* y,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_gelu_bf16, grid, block, 0, stream, x, y, numel);
}

void launch_scaled_residual_add_bf16(
    __hip_bfloat16* residual_inout,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* scale_vec,
    int32_t M, int32_t D,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * D;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_scaled_residual_add_bf16, grid, block, 0, stream,
                       residual_inout, delta, scale_vec, M, D);
}

void launch_unpatchify_finalize_rgb_thwc(
    const __hip_bfloat16* proj_tokens,
    float* out_rgb_bthwc,
    int32_t batch,
    int32_t seq_stride,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    bool finalize_imagenet_rgb,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * (latent_t * patch_size_t) *
                    (latent_h * patch_size) * (latent_w * patch_size) * out_channels;
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_unpatchify_finalize_rgb_thwc, grid, block, 0, stream,
                       proj_tokens, out_rgb_bthwc, batch, seq_stride,
                       latent_t, latent_h, latent_w, out_channels,
                       patch_size_t, patch_size, finalize_imagenet_rgb);
}

void launch_patchify_rgb_thwc_to_bf16(
    const float* in_rgb_bthwc,
    __hip_bfloat16* out_patch_tokens,
    int32_t batch,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t channels, int32_t patch_size_t, int32_t patch_size,
    hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(batch) * latent_t * latent_h * latent_w *
                    (channels * patch_size_t * patch_size * patch_size);
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    hipLaunchKernelGGL(k_patchify_rgb_thwc_to_bf16, grid, block, 0, stream,
                       in_rgb_bthwc, out_patch_tokens, batch,
                       latent_t, latent_h, latent_w, channels, patch_size_t, patch_size);
}

void launch_convert_f16_to_bf16(
    const __half* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_convert_f16_to_bf16, grid, block, 0, stream, src, dst, numel);
}

void launch_convert_f32_to_bf16(
    const float* src,
    __hip_bfloat16* dst,
    int64_t numel,
    hipStream_t stream)
{
    if (numel <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<uint32_t>((numel + 255) / 256));
    hipLaunchKernelGGL(k_convert_f32_to_bf16, grid, block, 0, stream, src, dst, numel);
}

void launch_vit3d_flash_attn_d64_wmma_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* out_bf16,
    int32_t S,
    int32_t H,
    float scale,
    hipStream_t stream)
{
    if (S <= 0 || H <= 0) return;
    dim3 block(128);
    dim3 grid(static_cast<uint32_t>((S + 63) / 64), static_cast<uint32_t>(H), 1);
    hipLaunchKernelGGL(k_vit3d_flash_attn_d64_wmma_bf16, grid, block, 0, stream,
                       qkv_bf16, out_bf16, S, H, scale);
}

} // namespace r9700::video_vae::kernels
