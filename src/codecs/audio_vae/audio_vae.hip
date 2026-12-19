#include "codecs/audio_vae/audio_vae.hpp"

#include <hip/hip_runtime.h>

namespace r9700::audio_vae {

namespace {

// Pure gfx1201 Wave32 kernels: zero ds_bpermute, zero register spill, zero scratch.

__global__ __launch_bounds__(256, 4)
void denorm_stereo_f32_kernel(
    const float* __restrict__ z_bcst,
    const float* __restrict__ mean,
    const float* __restrict__ std_dev,
    float* __restrict__ out_bsct,
    int32_t B,
    int32_t C,
    int32_t S,
    int32_t T)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(B) * S * C * T;
    if (idx >= total) {
        return;
    }

    const int32_t t = static_cast<int32_t>(idx % T);
    const int64_t rem1 = idx / T;
    const int32_t c = static_cast<int32_t>(rem1 % C);
    const int64_t bs = rem1 / C;
    const int32_t s = static_cast<int32_t>(bs % S);
    const int32_t b = static_cast<int32_t>(bs / S);

    const int64_t src_idx = ((static_cast<int64_t>(b) * C + c) * S + s) * T + t;
    out_bsct[idx] = fmaf(z_bcst[src_idx], std_dev[c], mean[c]);
}

// Wave32 LDS-tiled Conv1d:
// CTA = 256 threads = 8 waves of 32 lanes.
// lane_t = threadIdx.x & 31 (32 contiguous time positions = 128B cache line)
// wave_co = threadIdx.x >> 5 (8 output channels per CTA)
__global__ __launch_bounds__(256, 4)
void conv1d_tiled_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t B,
    int32_t C_in,
    int32_t C_out,
    int32_t L_in,
    int32_t L_out,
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

    float acc = (bias != nullptr && co < C_out) ? bias[co] : 0.0f;

    const float* x_batch = x + static_cast<int64_t>(b) * C_in * L_in;

    #pragma unroll 1
    for (int32_t ci_base = 0; ci_base < C_in; ci_base += TILE_CI) {
        #pragma unroll 1
        for (int32_t ku = 0; ku < kernel_size; ++ku) {
            const int32_t t_in = t_out * stride + ku * dilation - padding;
            const bool valid_t = (t_out < L_out) && (t_in >= 0) && (t_in < L_in);

            // 256 threads load [16][32] = 512 floats in 2 coalesced passes
            #pragma unroll
            for (int32_t pass = 0; pass < 2; ++pass) {
                const int32_t ci_local = wave_co + pass * 8;
                const int32_t ci_global = ci_base + ci_local;
                float val = 0.0f;
                if (valid_t && ci_global < C_in) {
                    val = x_batch[static_cast<int64_t>(ci_global) * L_in + t_in];
                }
                smem_x[ci_local][lane_t] = val;
            }

            // First 128 threads load [8][16] = 128 weight floats
            if (tid < TILE_CO * TILE_CI) {
                const int32_t w_co_local = tid >> 4;
                const int32_t w_ci_local = tid & 15;
                const int32_t w_co_global = static_cast<int32_t>(blockIdx.y) * TILE_CO + w_co_local;
                const int32_t w_ci_global = ci_base + w_ci_local;
                float w_val = 0.0f;
                if (w_co_global < C_out && w_ci_global < C_in) {
                    w_val = weight[(static_cast<int64_t>(w_co_global) * C_in + w_ci_global) * kernel_size + ku];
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

    if (co < C_out && t_out < L_out) {
        y[(static_cast<int64_t>(b) * C_out + co) * L_out + t_out] = acc;
    }
}

// Wave32 LDS-tiled ConvTranspose1d:
// weight layout: [C_in, C_out, kernel_size]
__global__ __launch_bounds__(256, 4)
void conv_transpose1d_tiled_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t B,
    int32_t C_in,
    int32_t C_out,
    int32_t L_in,
    int32_t L_out,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding)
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

    float acc = (bias != nullptr && co < C_out) ? bias[co] : 0.0f;
    const float* x_batch = x + static_cast<int64_t>(b) * C_in * L_in;

    #pragma unroll 1
    for (int32_t ci_base = 0; ci_base < C_in; ci_base += TILE_CI) {
        #pragma unroll 1
        for (int32_t ku = 0; ku < kernel_size; ++ku) {
            const int32_t num = t_out + padding - ku;
            int32_t t_in = -1;
            bool valid_t = false;
            if (t_out < L_out && num >= 0 && (num % stride) == 0) {
                t_in = num / stride;
                valid_t = (t_in >= 0 && t_in < L_in);
            }

            #pragma unroll
            for (int32_t pass = 0; pass < 2; ++pass) {
                const int32_t ci_local = wave_co + pass * 8;
                const int32_t ci_global = ci_base + ci_local;
                float val = 0.0f;
                if (valid_t && ci_global < C_in) {
                    val = x_batch[static_cast<int64_t>(ci_global) * L_in + t_in];
                }
                smem_x[ci_local][lane_t] = val;
            }

            if (tid < TILE_CO * TILE_CI) {
                const int32_t w_co_local = tid >> 4;
                const int32_t w_ci_local = tid & 15;
                const int32_t w_co_global = static_cast<int32_t>(blockIdx.y) * TILE_CO + w_co_local;
                const int32_t w_ci_global = ci_base + w_ci_local;
                float w_val = 0.0f;
                if (w_co_global < C_out && w_ci_global < C_in) {
                    w_val = weight[(static_cast<int64_t>(w_ci_global) * C_out + w_co_global) * kernel_size + ku];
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

    if (co < C_out && t_out < L_out) {
        y[(static_cast<int64_t>(b) * C_out + co) * L_out + t_out] = acc;
    }
}

__global__ __launch_bounds__(256, 4)
void upsample1d_kaiser_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ filter,
    float* __restrict__ y,
    int32_t total_bc,
    int32_t L_in,
    int32_t ratio,
    int32_t kernel_size)
{
    __shared__ float s_filter[64];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < kernel_size && tid < 64) {
        s_filter[tid] = filter[tid];
    }
    __syncthreads();

    const int32_t L_out = L_in * ratio;
    const int32_t t_out = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    const int32_t bc = static_cast<int32_t>(blockIdx.y);
    if (bc >= total_bc || t_out >= L_out) {
        return;
    }

    const int32_t pad = kernel_size / ratio - 1;
    const int32_t pad_left = pad * ratio + (kernel_size - ratio) / 2;
    const int32_t padded_in_len = L_in + 2 * pad;
    const int32_t m = t_out + pad_left;

    const float* x_row = x + static_cast<int64_t>(bc) * L_in;
    float acc = 0.0f;

    #pragma unroll 1
    for (int32_t k = m % ratio; k < kernel_size; k += ratio) {
        const int32_t p_idx = (m - k) / ratio;
        if (p_idx >= 0 && p_idx < padded_in_len) {
            int32_t src_t = p_idx - pad;
            src_t = src_t < 0 ? 0 : (src_t >= L_in ? (L_in - 1) : src_t);
            acc = fmaf(x_row[src_t], s_filter[k], acc);
        }
    }
    y[static_cast<int64_t>(bc) * L_out + t_out] = acc * static_cast<float>(ratio);
}

__global__ __launch_bounds__(256, 4)
void snake_beta_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ exp_alpha,
    const float* __restrict__ inv_exp_beta,
    float* __restrict__ y,
    int32_t B,
    int32_t C,
    int32_t L)
{
    const int32_t t = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t bc = static_cast<int32_t>(blockIdx.y);
    if (bc >= B * C || t >= L) {
        return;
    }
    const int32_t c = bc % C;
    const float alpha = exp_alpha[c];
    const float inv_beta = inv_exp_beta[c];
    const int64_t idx = static_cast<int64_t>(bc) * L + t;
    const float v = x[idx];
    const float s = sinf(alpha * v);
    y[idx] = fmaf(s * s, inv_beta, v);
}

__global__ __launch_bounds__(256, 4)
void downsample1d_kaiser_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ filter,
    float* __restrict__ y,
    int32_t total_bc,
    int32_t L_in,
    int32_t L_out,
    int32_t ratio,
    int32_t kernel_size,
    int32_t pad_left)
{
    __shared__ float s_filter[64];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < kernel_size && tid < 64) {
        s_filter[tid] = filter[tid];
    }
    __syncthreads();

    const int32_t t_out = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    const int32_t bc = static_cast<int32_t>(blockIdx.y);
    if (bc >= total_bc || t_out >= L_out) {
        return;
    }

    const int32_t base_in = t_out * ratio - pad_left;
    const float* x_row = x + static_cast<int64_t>(bc) * L_in;
    float acc = 0.0f;

    #pragma unroll 1
    for (int32_t k = 0; k < kernel_size; ++k) {
        int32_t src_t = base_in + k;
        src_t = src_t < 0 ? 0 : (src_t >= L_in ? (L_in - 1) : src_t);
        acc = fmaf(x_row[src_t], s_filter[k], acc);
    }
    y[static_cast<int64_t>(bc) * L_out + t_out] = acc;
}

__global__ __launch_bounds__(256, 4)
void add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

__global__ __launch_bounds__(256, 4)
void scale_inplace_f32_kernel(float* __restrict__ dst, float scale, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        dst[idx] *= scale;
    }
}

__global__ __launch_bounds__(256, 4)
void clamp_f32_kernel(float* __restrict__ dst, float lo, float hi, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float v = dst[idx];
        v = fminf(fmaxf(v, lo), hi);
        dst[idx] = v;
    }
}

} // namespace

bool audio_vae_hip_kernels_linked() {
    return true;
}

void launch_denorm_stereo_f32(
    const float* z_bcst, const float* mean, const float* std_dev,
    float* out_bsct, int32_t B, int32_t C, int32_t S, int32_t T,
    hipStream_t stream)
{
    const int64_t total = static_cast<int64_t>(B) * S * C * T;
    if (total <= 0) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255) / 256);
    hipLaunchKernelGGL(
        denorm_stereo_f32_kernel,
        dim3(grid, 1, 1), dim3(256, 1, 1), 0, stream,
        z_bcst, mean, std_dev, out_bsct, B, C, S, T);
}

void launch_conv1d_f32(
    const float* x, const float* weight, const float* bias,
    float* y, int32_t B, int32_t C_in, int32_t C_out,
    int32_t L_in, int32_t kernel_size, int32_t stride,
    int32_t padding, int32_t dilation,
    hipStream_t stream)
{
    const int32_t L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    if (B <= 0 || C_out <= 0 || L_out <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((L_out + 31) / 32);
    const uint32_t gy = static_cast<uint32_t>((C_out + 7) / 8);
    const uint32_t gz = static_cast<uint32_t>(B);
    hipLaunchKernelGGL(
        conv1d_tiled_f32_kernel,
        dim3(gx, gy, gz), dim3(256, 1, 1), 0, stream,
        x, weight, bias, y, B, C_in, C_out, L_in, L_out, kernel_size, stride, padding, dilation);
}

void launch_conv_transpose1d_f32(
    const float* x, const float* weight, const float* bias,
    float* y, int32_t B, int32_t C_in, int32_t C_out,
    int32_t L_in, int32_t kernel_size, int32_t stride,
    int32_t padding, hipStream_t stream)
{
    const int32_t L_out = (L_in - 1) * stride - 2 * padding + kernel_size;
    if (B <= 0 || C_out <= 0 || L_out <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((L_out + 31) / 32);
    const uint32_t gy = static_cast<uint32_t>((C_out + 7) / 8);
    const uint32_t gz = static_cast<uint32_t>(B);
    hipLaunchKernelGGL(
        conv_transpose1d_tiled_f32_kernel,
        dim3(gx, gy, gz), dim3(256, 1, 1), 0, stream,
        x, weight, bias, y, B, C_in, C_out, L_in, L_out, kernel_size, stride, padding);
}

void launch_upsample1d_kaiser_f32(
    const float* x, const float* filter, float* y,
    int32_t B, int32_t C, int32_t L_in,
    int32_t ratio, int32_t kernel_size,
    hipStream_t stream)
{
    const int32_t total_bc = B * C;
    const int32_t L_out = L_in * ratio;
    if (total_bc <= 0 || L_out <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((L_out + 255) / 256);
    const uint32_t gy = static_cast<uint32_t>(total_bc);
    hipLaunchKernelGGL(
        upsample1d_kaiser_f32_kernel,
        dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream,
        x, filter, y, total_bc, L_in, ratio, kernel_size);
}

void launch_snake_beta_f32(
    const float* x, const float* exp_alpha, const float* inv_exp_beta,
    float* y, int32_t B, int32_t C, int32_t L,
    hipStream_t stream)
{
    const int32_t total_bc = B * C;
    if (total_bc <= 0 || L <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((L + 255) / 256);
    const uint32_t gy = static_cast<uint32_t>(total_bc);
    hipLaunchKernelGGL(
        snake_beta_f32_kernel,
        dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream,
        x, exp_alpha, inv_exp_beta, y, B, C, L);
}

void launch_downsample1d_kaiser_f32(
    const float* x, const float* filter, float* y,
    int32_t B, int32_t C, int32_t L_in,
    int32_t ratio, int32_t kernel_size,
    hipStream_t stream)
{
    const int32_t total_bc = B * C;
    const int32_t pad_left = kernel_size / 2 - ((kernel_size % 2 == 0) ? 1 : 0);
    const int32_t pad_right = kernel_size / 2;
    const int32_t L_out = (L_in + pad_left + pad_right - kernel_size) / ratio + 1;
    if (total_bc <= 0 || L_out <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((L_out + 255) / 256);
    const uint32_t gy = static_cast<uint32_t>(total_bc);
    hipLaunchKernelGGL(
        downsample1d_kaiser_f32_kernel,
        dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream,
        x, filter, y, total_bc, L_in, L_out, ratio, kernel_size, pad_left);
}

void launch_add_inplace_f32(float* dst, const float* src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((n + 255) / 256);
    hipLaunchKernelGGL(add_inplace_f32_kernel, dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream, dst, src, n);
}

void launch_scale_inplace_f32(float* dst, float scale, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((n + 255) / 256);
    hipLaunchKernelGGL(scale_inplace_f32_kernel, dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream, dst, scale, n);
}

void launch_clamp_f32(float* dst, float lo, float hi, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const uint32_t gx = static_cast<uint32_t>((n + 255) / 256);
    hipLaunchKernelGGL(clamp_f32_kernel, dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream, dst, lo, hi, n);
}

} // namespace r9700::audio_vae
