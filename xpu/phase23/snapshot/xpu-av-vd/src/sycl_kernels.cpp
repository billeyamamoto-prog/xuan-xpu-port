// sycl_kernels.cpp — audio VAE + video VAE decoder SYCL kernel bodies.
#include "sycl_kernels.hpp"

#include <bit>
#include <cmath>
#include <numeric>

namespace xpu_av_vd {
namespace kernels {

using namespace sycl;

namespace {
// kaiser sinc 12-tap upsample/downsample filter (precomputed on host, passed in)
// snake_beta: x / sinh(a*x) * exp(inv_beta), where a = exp_alpha per channel
}  // namespace

// ===========================================================================
// Audio VAE
// ===========================================================================

void launch_denorm_stereo(queue& q, const float* in, const float* mean, const float* std_dev,
                          float* out, int32_t B, int32_t C, int32_t S, int32_t T) {
    const int64_t numel = static_cast<int64_t>(B) * C * S * T;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * S * T);
        const int64_t rem = g - b * C * S * T;
        const int64_t c = rem / (S * T);
        const int64_t v = rem - c * S * T;
        out[g] = in[g] * std_dev[c] + mean[c];
    });
}

void launch_conv1d(queue& q, const float* x, const float* weight, const float* bias,
                   float* y, int32_t B, int32_t C_in, int32_t C_out,
                   int32_t L_in, int32_t kernel_size, int32_t stride,
                   int32_t padding, int32_t dilation) {
    const int32_t L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int64_t numel = static_cast<int64_t>(B) * C_out * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C_out * L_out);
        const int64_t rem = g - b * C_out * L_out;
        const int32_t oc = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - oc * L_out);
        const int32_t l_start = lo * stride - padding;
        float acc = bias ? bias[oc] : 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li = l_start + k * dilation;
            if (li < 0 || li >= L_in) continue;
            for (int32_t ic = 0; ic < C_in; ++ic) {
                acc += x[static_cast<size_t>(b) * C_in * L_in + ic * L_in + li] *
                       weight[static_cast<size_t>(oc) * C_in * kernel_size + ic * kernel_size + k];
            }
        }
        y[g] = acc;
    });
}

void launch_conv_transpose1d(queue& q, const float* x, const float* weight, const float* bias,
                             float* y, int32_t B, int32_t C_in, int32_t C_out,
                             int32_t L_in, int32_t kernel_size, int32_t stride,
                             int32_t padding) {
    const int32_t L_out = (L_in - 1) * stride - 2 * padding + kernel_size;
    // zero init
    const int64_t numel_out = static_cast<int64_t>(B) * C_out * L_out;
    for_each_1d(q, numel_out, [=](int64_t g, int64_t /*total*/) { y[g] = bias ? bias[0] : 0.0f; });
    // scatter-add: each output tap gathers from input
    // Simpler correct version: one thread per (b, oc, l_in, k)
    const int64_t jobs = static_cast<int64_t>(B) * C_in * L_in * kernel_size;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C_in * L_in * kernel_size);
        const int64_t rem = g - b * C_in * L_in * kernel_size;
        const int32_t ic = static_cast<int32_t>(rem / (L_in * kernel_size));
        const int64_t rem2 = rem - ic * L_in * kernel_size;
        const int32_t li = static_cast<int32_t>(rem2 / kernel_size);
        const int32_t k = static_cast<int32_t>(rem2 - li * kernel_size);
        const int32_t lo = li * stride - padding + k;
        if (lo < 0 || lo >= (L_in - 1) * stride - 2 * padding + kernel_size) return;
        for (int32_t oc = 0; oc < C_out; ++oc) {
            const float w = weight[static_cast<size_t>(ic) * C_out * kernel_size + oc * kernel_size + k];
            y[static_cast<size_t>(b) * C_out * L_out + oc * L_out + lo] +=
                x[static_cast<size_t>(b) * C_in * L_in + ic * L_in + li] * w;
        }
    });
    // add bias
    if (bias) {
        const int64_t numel = static_cast<int64_t>(B) * C_out * L_out;
        for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
            const int64_t b = g / (C_out * L_out);
            const int64_t rem = g - b * C_out * L_out;
            const int32_t oc = static_cast<int32_t>(rem / L_out);
            y[g] += bias[oc];
        });
    }
}

void launch_upsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                              int32_t B, int32_t C, int32_t L_in,
                              int32_t ratio, int32_t kernel_size) {
    const int32_t L_out = L_in * ratio;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L_out);
        const int64_t rem = g - b * C * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - c * L_out);
        const int32_t li = lo / ratio;        // input index
        const int32_t off = lo % ratio;       // offset within upsampled slot
        float acc = 0.0f;
        const int32_t half = kernel_size / 2;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li_k = li + (k - half);
            if (li_k < 0 || li_k >= L_in) continue;
            acc += x[static_cast<size_t>(b) * C * L_in + c * L_in + li_k] *
                   filter[k * ratio + off];
        }
        y[g] = acc;
    });
}

void launch_downsample1d_kaiser(queue& q, const float* x, const float* filter, float* y,
                                int32_t B, int32_t C, int32_t L_in,
                                int32_t ratio, int32_t kernel_size) {
    const int32_t L_out = L_in / ratio;
    const int64_t numel = static_cast<int64_t>(B) * C * L_out;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L_out);
        const int64_t rem = g - b * C * L_out;
        const int32_t c = static_cast<int32_t>(rem / L_out);
        const int32_t lo = static_cast<int32_t>(rem - c * L_out);
        const int32_t center = lo * ratio;
        const int32_t half = kernel_size / 2;
        float acc = 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t li_k = center + (k - half);
            if (li_k < 0 || li_k >= L_in) continue;
            acc += x[static_cast<size_t>(b) * C * L_in + c * L_in + li_k] * filter[k];
        }
        y[g] = acc;
    });
}

void launch_snake_beta(queue& q, const float* x, const float* exp_alpha, const float* inv_exp_beta,
                       float* y, int32_t B, int32_t C, int32_t L) {
    const int64_t numel = static_cast<int64_t>(B) * C * L;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * L);
        const int64_t rem = g - b * C * L;
        const int32_t c = static_cast<int32_t>(rem / L);
        const float v = x[g];
        const float a = exp_alpha[c];
        const float sinh_ax = (std::exp(a * v) - std::exp(-a * v)) * 0.5f;
        y[g] = (sinh_ax == 0.0f) ? v : (v / sinh_ax) * inv_exp_beta[c];
    });
}

void launch_add_inplace(queue& q, float* dst, const float* src, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] += src[g]; });
}
void launch_scale_inplace(queue& q, float* dst, float scale, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] *= scale; });
}
void launch_clamp(queue& q, float* dst, float lo, float hi, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        float v = dst[g];
        dst[g] = v < lo ? lo : (v > hi ? hi : v);
    });
}

// ===========================================================================
// Video VAE decoder
// ===========================================================================

void launch_denormalize_latents(queue& q, const float* in, const float* mean, const float* std_dev,
                                float* out, int32_t B, int32_t C, int32_t T, int32_t H, int32_t W) {
    const int64_t thw = static_cast<int64_t>(T) * H * W;
    const int64_t numel = static_cast<int64_t>(B) * C * thw;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * thw);
        const int64_t rem = g - b * C * thw;
        const int32_t c = static_cast<int32_t>(rem / thw);
        out[g] = in[g] * std_dev[c] + mean[c];
    });
}

void launch_conv3d_1x1x1(queue& q, const float* x, const float* weight, const float* bias,
                         float* out, int32_t B, int32_t C_in, int32_t C_out,
                         int32_t T, int32_t H, int32_t W) {
    const int64_t thw = static_cast<int64_t>(T) * H * W;
    const int64_t numel = static_cast<int64_t>(B) * C_out * thw;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C_out * thw);
        const int64_t rem = g - b * C_out * thw;
        const int32_t co = static_cast<int32_t>(rem / thw);
        const int64_t sp = rem - co * thw;
        float acc = bias ? bias[co] : 0.0f;
        const float* x_base = x + static_cast<size_t>(b) * C_in * thw + sp;
        const float* w_row = weight + static_cast<size_t>(co) * C_in;
        for (int32_t ci = 0; ci < C_in; ++ci) {
            acc += x_base[static_cast<size_t>(ci) * thw] * w_row[ci];
        }
        out[g] = acc;
    });
}

void launch_linear(queue& q, const float* x, const float* weight, const float* bias,
                   float* out, int64_t rows, int32_t in_f, int32_t out_f) {
    for_each_1d(q, rows * out_f, [=](int64_t g, int64_t /*total*/) {
        const int64_t r = g / out_f;
        const int32_t f = static_cast<int32_t>(g - r * out_f);
        float acc = bias ? bias[f] : 0.0f;
        const float* x_row = x + static_cast<size_t>(r) * in_f;
        const float* w_row = weight + static_cast<size_t>(f) * in_f;
        for (int32_t i = 0; i < in_f; ++i) acc += x_row[i] * w_row[i];
        out[g] = acc;
    });
}

// phase 17: removed the duplicate stub definition of launch_rmsnorm_qk_rope —
// the real fused implementation below (rmsnorm_head x2 + apply_rope) is kept.

// NOTE: per-head RMSNorm over head_dim requires a reduction; implemented below
// as launch_rmsnorm_head (one thread per (seq,head) reducing over head_dim).
// RoPE is applied elementwise after rmsnorm in launch_apply_rope.

// RMSNorm per head over head_dim (bf16 storage, f32 acc), in place.
// phase 18: the decoder stages norm weights as FP32 (host weight views are
// const float*), and xuan's ViT3D RMSNorm keeps the weight in FP32; the bf16
// overload is kept for bf16-staged callers.
template <typename W>
void launch_rmsnorm_head_t(queue& q,
    __hip_bfloat16* io, const W* w,
    int64_t seq, int32_t num_heads, int32_t head_dim, float eps) {
    const int64_t jobs = seq * num_heads;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / num_heads;
        const int32_t h = static_cast<int32_t>(g - s * num_heads);
        const __hip_bfloat16* row = io + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) {
            float v = static_cast<float>(row[d]);
            sum_sq += v * v;
        }
        float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
        __hip_bfloat16* out_row = io + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
        for (int32_t d = 0; d < head_dim; ++d) {
            out_row[d] = static_cast<__hip_bfloat16>(static_cast<float>(row[d]) * rstd *
                                                     static_cast<float>(w[d]));
        }
    });
}
void launch_rmsnorm_head(queue& q,
    __hip_bfloat16* io, const __hip_bfloat16* w,
    int64_t seq, int32_t num_heads, int32_t head_dim, float eps) {
    launch_rmsnorm_head_t(q, io, w, seq, num_heads, head_dim, eps);
}
void launch_rmsnorm_head(queue& q,
    __hip_bfloat16* io, const float* w,
    int64_t seq, int32_t num_heads, int32_t head_dim, float eps) {
    launch_rmsnorm_head_t(q, io, w, seq, num_heads, head_dim, eps);
}

// Apply split-half 3D RoPE to q,k in place (bf16, f32 acc).
// cos/sin [seq, rot_dim/2]; rot_dim interleaved pairs over the first rot_dim
// dims of each head; remaining dims unchanged.
void launch_apply_rope(queue& q,
    __hip_bfloat16* qbuf, __hip_bfloat16* kbuf,
    const float* cos_f32, const float* sin_f32,
    int64_t seq, int32_t num_heads, int32_t head_dim, int32_t rot_dim) {
    const int32_t half = rot_dim / 2;
    const int64_t jobs = seq * num_heads * half;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / (num_heads * half);
        const int64_t rem = g - s * num_heads * half;
        const int32_t h = static_cast<int32_t>(rem / half);
        const int32_t pair = static_cast<int32_t>(rem % half);
        const int32_t d0 = pair * 2;
        const int32_t d1 = pair * 2 + 1;
        if (d1 >= head_dim) return;
        const float c = cos_f32[static_cast<size_t>(s) * half + pair];
        const float s_ = sin_f32[static_cast<size_t>(s) * half + pair];
        __hip_bfloat16* qrow = qbuf + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
        __hip_bfloat16* krow = kbuf + static_cast<size_t>(s) * num_heads * head_dim + h * head_dim;
        float q0 = static_cast<float>(qrow[d0]);
        float q1 = static_cast<float>(qrow[d1]);
        float k0 = static_cast<float>(krow[d0]);
        float k1 = static_cast<float>(krow[d1]);
        qrow[d0] = static_cast<__hip_bfloat16>(q0 * c - q1 * s_);
        qrow[d1] = static_cast<__hip_bfloat16>(q0 * s_ + q1 * c);
        krow[d0] = static_cast<__hip_bfloat16>(k0 * c - k1 * s_);
        krow[d1] = static_cast<__hip_bfloat16>(k0 * s_ + k1 * c);
    });
}

// Fused: RMSNorm(q,k) then RoPE, per head.
void launch_rmsnorm_qk_rope(queue& q,
    __hip_bfloat16* qbuf, __hip_bfloat16* kbuf,
    const float* norm_w, const float* cos_f32, const float* sin_f32,
    int64_t seq, int32_t num_heads, int32_t head_dim, int32_t rot_dim, float eps) {
    launch_rmsnorm_head(q, qbuf, norm_w, seq, num_heads, head_dim, eps);
    launch_rmsnorm_head(q, kbuf, norm_w, seq, num_heads, head_dim, eps);
    launch_apply_rope(q, qbuf, kbuf, cos_f32, sin_f32, seq, num_heads, head_dim, rot_dim);
}
void launch_rmsnorm_qk_rope(queue& q,
    __hip_bfloat16* qbuf, __hip_bfloat16* kbuf,
    const __hip_bfloat16* norm_w, const float* cos_f32, const float* sin_f32,
    int64_t seq, int32_t num_heads, int32_t head_dim, int32_t rot_dim, float eps) {
    launch_rmsnorm_head(q, qbuf, norm_w, seq, num_heads, head_dim, eps);
    launch_rmsnorm_head(q, kbuf, norm_w, seq, num_heads, head_dim, eps);
    launch_apply_rope(q, qbuf, kbuf, cos_f32, sin_f32, seq, num_heads, head_dim, rot_dim);
}

// QKV linear + bidirectional varlen attention (no causal mask), fp32 online
// softmax. qkv_in [B*seq, 3*dim] bf16 (q,k,v concatenated per head-major layout:
// [seq, num_heads, head_dim] for q then k then v). attn_out [B*seq, dim] bf16.
// Correct-first O(seq^2) per thread; B70 build should use tiled flash attention
// with online softmax (see item 26 design).
void launch_qkv_bidir_attn(queue& q,
    const __hip_bfloat16* qkv_in, __hip_bfloat16* attn_out,
    const float* q_w, const float* q_b, const float* k_w, const float* k_b,
    const float* v_w, const float* v_b, const float* o_w, const float* o_b,
    int64_t seq, int32_t dim, int32_t num_heads, int32_t head_dim, float scale,
    const int32_t* cu_seqlens, int32_t num_seqs) {
    for (int64_t seg = 0; seg < num_seqs; ++seg) {
        const int32_t s0 = cu_seqlens[seg], s1 = cu_seqlens[seg + 1];
        const int64_t seg_len = s1 - s0;
        if (seg_len <= 0) continue;
        const int64_t jobs = seg_len * num_heads * head_dim;
        for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
            const int64_t t = g / (num_heads * head_dim);
            const int64_t rem = g - t * num_heads * head_dim;
            const int32_t h = static_cast<int32_t>(rem / head_dim);
            const int32_t d = static_cast<int32_t>(rem - h * head_dim);
            const __hip_bfloat16* qrow = qkv_in + (static_cast<size_t>(s0 + t) * (3 * dim) + h * head_dim);
            float m = -1e30f, l = 0.0f, acc = 0.0f;
            for (int64_t t2 = 0; t2 < seg_len; ++t2) {
                const __hip_bfloat16* krow = qkv_in + (static_cast<size_t>(s0 + t2) * (3 * dim) + dim + h * head_dim);
                float sv = 0.0f;
                for (int32_t dd = 0; dd < head_dim; ++dd)
                    sv += static_cast<float>(qrow[dd]) * static_cast<float>(krow[dd]);
                sv *= scale;
                float mn = std::fmax(m, sv);
                if (mn > m) {
                    const float a = std::exp(m - mn);
                    l *= a; acc *= a; m = mn;
                }
                const float p = std::exp(sv - m);
                l += p;
                const __hip_bfloat16* vrow = qkv_in + (static_cast<size_t>(s0 + t2) * (3 * dim) + 2 * dim + h * head_dim + d);
                acc += p * static_cast<float>(vrow[0]);
            }
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            attn_out[static_cast<size_t>(s0 + t) * dim + h * head_dim + d] =
                static_cast<__hip_bfloat16>(acc * inv);
        });
    }
    (void)q_w; (void)q_b; (void)k_w; (void)k_b; (void)v_w; (void)v_b;
    (void)o_w; (void)o_b; (void)scale;
}

// FFN SwiGLU: mid = silu(x@w1+b1) * (x@w2+b2); out = mid@w3+b3, residual added to x.
// in/out [seq, dim] bf16; w1 [2*ffn_inner? no: ffn_inner->2*ffn_inner?]. Here:
// w1 [dim, ffn_inner] (gate), w2 [dim, ffn_inner] (up), w3 [ffn_inner, dim].
// out = x + (silu(gate)*up)@w3.
void launch_ffn_swiglu(queue& q,
    const __hip_bfloat16* x, __hip_bfloat16* out,
    const float* w1, const float* b1, const float* w2, const float* b2,
    const float* w3, const float* b3,
    int64_t seq, int32_t dim, int32_t ffn_inner, float eps) {
    const int64_t mid_jobs = seq * ffn_inner;
    // gate/up -> mid [seq, ffn_inner] bf16 (stored in a temp via out aliasing? we
    // need a temp buffer; caller must ensure out has room or pass separate mid.
    // Prototype: compute gate & up into a temp allocated by caller is complex;
    // instead compute out directly in two passes using a temp buffer of size
    // seq*ffn_inner passed as `out` scratch is not available. We implement
    // gate/up into a host-visible temp is not possible here. Instead we do:
    //   for each output dim d: out[s,d] = x[s,d] + sum_f silu(gate[s,f])*up[s,f]*w3[f,d]
    // requiring gate/up recomputed per d — wasteful but correct-first.
    for_each_1d(q, seq * dim, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / dim;
        const int32_t d = static_cast<int32_t>(g - s * dim);
        const __hip_bfloat16* xrow = x + static_cast<size_t>(s) * dim;
        // gate[f], up[f]
        float sum = 0.0f;
        for (int32_t f = 0; f < ffn_inner; ++f) {
            float gv = 0.0f, uv = 0.0f;
            for (int32_t i = 0; i < dim; ++i) {
                gv += static_cast<float>(xrow[i]) * w1[static_cast<size_t>(f) * dim + i];
                uv += static_cast<float>(xrow[i]) * w2[static_cast<size_t>(f) * dim + i];
            }
            gv += b1[f];
            uv += b2[f];
            float gate = gv / (1.0f + std::exp(-gv));  // silu
            sum += gate * uv * w3[static_cast<size_t>(d) * ffn_inner + f];
        }
        sum += b3[d];
        out[g] = static_cast<__hip_bfloat16>(static_cast<float>(xrow[d]) + sum);
    });
    (void)eps;
}

// phase 18: ViT3D FFN as used by xuan run_vit3d_block_gpu: h = silu(x@w1+b1) *
// (x@w2+b2); out = x + h@w3 ... xuan's non-i8 path is norm2 -> ff_w1 (-> 2F,
// gate+up) -> swiglu -> ff_w2 (-> D) -> residual.  The prototype's
// launch_ffn_swiglu computed gate = x@w1 (F), up = x@w2 (F), both then a
// third matrix w3 (F -> D); the decoder has ff_w1/ff_w2 only, where ff_w1 is
// the stacked gate+up projection.  This overload implements that mapping:
//   mid[f] = silu(x@w1[f] + b1[f]) * (x@w1[F + f] + b1[F + f])
//   out[d] = x[d] + sum_f mid[f] * w2[d*F + f] + b2[d]
// (w1 shape [2F, D], b1 [2F], w2 [D, F], b2 [D]).
void launch_ffn_swiglu(queue& q,
    const __hip_bfloat16* x, __hip_bfloat16* out,
    const float* w1, const float* b1, const float* w2, const float* b2,
    int64_t seq, int32_t dim, int32_t ffn_inner, float eps) {
    (void)eps;
    for_each_1d(q, seq * dim, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / dim;
        const int32_t d = static_cast<int32_t>(g - s * dim);
        const __hip_bfloat16* xrow = x + static_cast<size_t>(s) * dim;
        // Recompute gate/up per output dim (correct-first; see note above).
        float sum = 0.0f;
        for (int32_t f = 0; f < ffn_inner; ++f) {
            float gv = b1[f], uv = b1[ffn_inner + f];
            for (int32_t i = 0; i < dim; ++i) {
                const float xv = static_cast<float>(xrow[i]);
                gv += xv * w1[static_cast<size_t>(f) * dim + i];
                uv += xv * w1[static_cast<size_t>(ffn_inner + f) * dim + i];
            }
            const float gate = gv / (1.0f + std::exp(-gv));
            sum += gate * uv * w2[static_cast<size_t>(d) * ffn_inner + f];
        }
        out[g] = static_cast<__hip_bfloat16>(static_cast<float>(xrow[d]) + sum + b2[d]);
    });
}

// LayerNorm (bf16 storage, f32 acc), in place.
void launch_layer_norm(queue& q, const __hip_bfloat16* x, __hip_bfloat16* out,
                       const float* weight, const float* bias,
                       int64_t seq, int32_t dim, float eps) {
    const int64_t jobs = seq * dim;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / dim;
        const int32_t d = static_cast<int32_t>(g - s * dim);
        const __hip_bfloat16* row = x + static_cast<size_t>(s) * dim;
        float sum = 0.0f, sq = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            float v = static_cast<float>(row[i]);
            sum += v; sq += v * v;
        }
        float mean = sum / dim;
        float var = std::fmax(0.0f, sq / dim - mean * mean);
        float rstd = 1.0f / std::sqrt(var + eps);
        float v = static_cast<float>(row[d]);
        out[g] = static_cast<__hip_bfloat16>((v - mean) * rstd * weight[d] + bias[d]);
    });
}

// proj_out linear + unpatchify + Imagenet finalize -> rgb [0,1] f32.
// attn_out [B, num_patches, dim] bf16 -> [B,3,T*pt,H*p,W*p] f32.
void launch_proj_out_unpatchify_finalize(queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w) {
    const int32_t out_t = latent_t * patch_size_t;
    const int32_t out_h = latent_h * patch_size;
    const int32_t out_w = latent_w * patch_size;
    const int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    const int64_t jobs = static_cast<int64_t>(B) * num_patches * patch_dim;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t batch = g / (num_patches * patch_dim);  // phase 17: `b` is the bias param
        const int64_t rem = g - batch * num_patches * patch_dim;
        const int32_t p = static_cast<int32_t>(rem / patch_dim);
        const int32_t sub = static_cast<int32_t>(rem - p * patch_dim);
        // decode sub into (c,dt,dh,dw)
        const int32_t c = sub / (patch_size_t * patch_size * patch_size);
        const int32_t rem2 = sub - c * patch_size_t * patch_size * patch_size;
        const int32_t dt = rem2 / (patch_size * patch_size);
        const int32_t rem3 = rem2 - dt * patch_size * patch_size;
        const int32_t dh = rem3 / patch_size;
        const int32_t dw = rem3 - dh * patch_size;
        // linear: out_sub = attn_out[batch,p,:] @ w[sub,:] + b[sub]
        float acc = b ? b[sub] : 0.0f;
        const __hip_bfloat16* prow = attn_out + static_cast<size_t>(batch) * num_patches * dim + p * dim;
        const float* w_row = w + static_cast<size_t>(sub) * dim;
        for (int32_t i = 0; i < dim; ++i) acc += static_cast<float>(prow[i]) * w_row[i];
        // position
        const int32_t lt = p / (latent_h * latent_w);
        const int32_t rem4 = p - lt * latent_h * latent_w;
        const int32_t lh = rem4 / latent_w;
        const int32_t lw = rem4 - lh * latent_w;
        const int32_t ft = lt * patch_size_t + dt;
        const int32_t fh = lh * patch_size + dh;
        const int32_t fw = lw * patch_size + dw;
        float v = acc;
        // Imagenet finalize for RGB channels
        if (c < 3) {
            float std_c = 0.0f, mean_c = 0.0f;
            switch (c) {
                case 0: std_c = 0.229f; mean_c = 0.485f; break;
                case 1: std_c = 0.224f; mean_c = 0.456f; break;
                case 2: std_c = 0.225f; mean_c = 0.406f; break;
            }
            v = v * std_c + mean_c;
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        const int64_t out_idx = (((static_cast<int64_t>(ft) * out_h + fh) * out_w + fw) * out_channels) + c;
        rgb_out[out_idx] = v;
    });
}

// build 3D RoPE cos/sin tables [seq, rot_dim/2] f32 (matches xuan cpu_build_vit3d_rope_cos_sin)
void build_rope_cos_sin(queue& q,
    float* cos_out, float* sin_out,
    int32_t latent_t, int32_t latent_h, int32_t latent_w,
    int32_t num_suffix, int32_t rot_dim, float rotary_base) {
    constexpr int32_t kNDim = 3;
    const int32_t half_rot = rot_dim / 2;
    const int32_t freqs_per_axis = rot_dim / (2 * kNDim);
    const int32_t num_patches = latent_t * latent_h * latent_w;
    const int32_t seq_len = num_patches + num_suffix;
    const int64_t jobs = static_cast<int64_t>(seq_len) * half_rot;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t s = g / half_rot;
        const int32_t idx = static_cast<int32_t>(g - s * half_rot);
        if (s >= num_patches) { cos_out[g] = 1.0f; sin_out[g] = 0.0f; return; }
        const int32_t ax = idx / freqs_per_axis;
        const int32_t f = idx - ax * freqs_per_axis;
        float exponent = static_cast<float>(2 * kNDim * f) / static_cast<float>(rot_dim);
        float inv_freq = 1.0f / std::pow(rotary_base, exponent);
        const float two_pi = 2.0f * 3.14159265358979323846f;
        int32_t ti = 0, hi = 0, wi = 0;
        {
            int32_t rem = s;
            ti = rem / (latent_h * latent_w);
            rem -= ti * latent_h * latent_w;
            hi = rem / latent_w;
            wi = rem - hi * latent_w;
        }
        float ct = 2.0f * ((static_cast<float>(ti) + 0.5f) / static_cast<float>(latent_t)) - 1.0f;
        float ch = 2.0f * ((static_cast<float>(hi) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
        float cw = 2.0f * ((static_cast<float>(wi) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
        float coords[3] = {ct, ch, cw};
        float angle = two_pi * coords[ax] * inv_freq;
        cos_out[g] = std::cos(angle);
        sin_out[g] = std::sin(angle);
    });
}

}  // namespace kernels
}  // namespace xpu_av_vd

