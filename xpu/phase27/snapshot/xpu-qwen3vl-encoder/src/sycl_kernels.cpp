// sycl_kernels.cpp — Qwen3-VL text encoder SYCL kernel bodies (phase 26).
//
// Correctness-first scalar SYCL for the REAL MiniMax-H3 TE weights:
//   * ConvRot = REGULAR Hadamard (comfy-kitchen / xuan had4_f32):
//       h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
//       H(gs) = h4 kron h4 ... (log4(gs) times) / sqrt(gs),  gs in {64,256}
//     applied as a 4-point butterfly at strides 1,4(,16(,64)) — equals x @ H.
//     The phase-25 prototype used an unnormalised Sylvester (Walsh) butterfly,
//     which is the WRONG orthogonal transform for these weights.
//   * fp32 activation stream (ComfyUI gold: int8 linear out_dtype = x.dtype =
//     fp32; RMSNorm, RoPE, SDPA all fp32).
//   * no 16384-element stack buffer: quantize kernels recompute the rotated
//     value per group on the fly (pass 1 absmax, pass 2 quantize).
#include "sycl_kernels.hpp"

#include <bit>
#include <cmath>
#include <numeric>

namespace xpu_qwen3vl {
namespace kernels {

using namespace sycl;

namespace {

// Apply the regular-Hadamard 4x4 core to (a0,a1,a2,a3) — rows of h4.
inline void had4(float& a0, float& a1, float& a2, float& a3) {
    const float s = a0 + a1 + a2 + a3;
    const float o0 = s - 2.0f * a3;
    const float o1 = s - 2.0f * a2;
    const float o2 = s - 2.0f * a1;
    const float o3 = s - 2.0f * a0;
    a0 = o0; a1 = o1; a2 = o2; a3 = o3;
}

// Regular Hadamard of size 64 or 256 via 4-point butterflies at strides
// 1, 4, 16 and (for 256) 64, normalized by 1/sqrt(gs).
template <int GS>
inline void convrot_group_inplace(float* x) {
    constexpr int kLevels = (GS == 256) ? 4 : 3;   // 4^1=4 ... 4^4=256
    int stride = 1;
    for (int lv = 0; lv < kLevels; ++lv) {
        const int blk = stride * 4;
        for (int base = 0; base < GS; base += blk) {
            for (int off = 0; off < stride; ++off) {
                float a0 = x[base + off];
                float a1 = x[base + off + stride];
                float a2 = x[base + off + 2 * stride];
                float a3 = x[base + off + 3 * stride];
                had4(a0, a1, a2, a3);
                x[base + off] = a0;
                x[base + off + stride] = a1;
                x[base + off + 2 * stride] = a2;
                x[base + off + 3 * stride] = a3;
            }
        }
        stride *= 4;
    }
    const float norm = (GS == 256) ? 0.0625f : 0.125f;  // 1/sqrt(GS)
    for (int i = 0; i < GS; ++i) x[i] *= norm;
}

// int8 rintf+clamp (matches comfy-kitchen _round_int8: rintf, clamp [-127,127]).
inline int8_t q_i8(float v, float inv_scale) {
    float q = std::rint(v * inv_scale);
    q = std::fmin(std::fmax(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(q));
}

}  // namespace

// ===========================================================================
// embed_lookup_bf16_to_f32
// ===========================================================================
void launch_embed_lookup_bf16_to_f32(queue& q,
    const __hip_bfloat16* embed_weight, const int32_t* token_ids,
    float* out_hidden, int32_t S, int32_t vocab_size, int32_t hidden_size) {
    const int64_t numel = static_cast<int64_t>(S) * hidden_size;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(g / hidden_size);
        const int32_t d = static_cast<int32_t>(g - static_cast<int64_t>(s) * hidden_size);
        const int32_t tok = token_ids[s];
        float v = 0.0f;
        if (tok >= 0 && tok < vocab_size) {
            v = static_cast<float>(embed_weight[static_cast<size_t>(tok) * hidden_size + d]);
        }
        out_hidden[g] = v;
    });
}

// ===========================================================================
// rmsnorm_f32_convrot_quant_i8 (fused; fp32 stream, regular Hadamard gs)
//   1 work-item per row (S is small in phase 26: 7..32 tokens).
// ===========================================================================
void launch_rmsnorm_f32_convrot_quant_i8(queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool /*tiled_a*/) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* x = x_f32 + static_cast<int64_t>(s) * K;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < K; ++d) {
            const float v = x[d];
            sum_sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(K) + eps);
        int8_t* qrow = out_q_i8 + static_cast<int64_t>(s) * K;
        const int32_t ng = K / group_size;
        float row_max = 0.0f;
        float gq[256];
        // pass 1: row absmax of the normalized+rotated values
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) {
                gq[i] = x[base + i] * rstd * static_cast<float>(norm_w[base + i]);
            }
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) row_max = std::fmax(row_max, std::fabs(gq[i]));
        }
        const float row_scale = std::fmax(row_max / 127.0f, 1e-30f);
        out_scale_f32[s] = row_scale;
        const float inv = 1.0f / row_scale;
        // pass 2: quantize
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) {
                gq[i] = x[base + i] * rstd * static_cast<float>(norm_w[base + i]);
            }
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) qrow[base + i] = q_i8(gq[i], inv);
        }
    });
}

// ===========================================================================
// convrot_quant_i8_f32: fp32 x [S, K] -> regular Hadamard -> rowwise int8
// ===========================================================================
void launch_convrot_quant_i8_f32(queue& q,
    const float* x_f32, int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, bool /*tiled_a*/) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* x = x_f32 + static_cast<int64_t>(s) * K;
        int8_t* qrow = out_q_i8 + static_cast<int64_t>(s) * K;
        const int32_t ng = K / group_size;
        float row_max = 0.0f;
        float gq[256];
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) gq[i] = x[base + i];
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) row_max = std::fmax(row_max, std::fabs(gq[i]));
        }
        const float row_scale = std::fmax(row_max / 127.0f, 1e-30f);
        out_scale_f32[s] = row_scale;
        const float inv = 1.0f / row_scale;
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) gq[i] = x[base + i];
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) qrow[base + i] = q_i8(gq[i], inv);
        }
    });
}

// ===========================================================================
// gemm_i8_f32: y[M,N] fp32 = (a_i8[M,K]*a_scale[M]) x (w_i8[N,K]*w_scale[N])
//   work-item = one output element (m,n); K-dot in fp32.
//   Activation ALREADY rotated+quantized; weight ALREADY rotated.
// ===========================================================================
void launch_gemm_i8_f32(queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    float* y_f32,
    int32_t M, int32_t N, int32_t K) {
    const int64_t total = static_cast<int64_t>(M) * N;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int32_t m = static_cast<int32_t>(g / N);
        const int32_t n = static_cast<int32_t>(g - static_cast<int64_t>(m) * N);
        const int8_t* arow = a_i8 + static_cast<int64_t>(m) * K;
        const int8_t* wrow = w_i8 + static_cast<int64_t>(n) * K;
        float acc = 0.0f;
        for (int32_t d = 0; d < K; ++d) {
            acc += static_cast<float>(arow[d]) * static_cast<float>(wrow[d]);
        }
        y_f32[g] = acc * (a_scale[m] * w_scale[n]);
    });
}

// ===========================================================================
// phase 26 gold-faithful path
// ===========================================================================
// rmsnorm (fp32) -> regular Hadamard ConvRot -> out_rot [S,K] fp32 (1 work-item
// per row; no stack cap — per-group array of gs floats only).
void launch_rmsnorm_f32_convrot_f32(queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w, float* out_rot_f32,
    int32_t S, int32_t K, int32_t group_size, float eps) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* x = x_f32 + static_cast<int64_t>(s) * K;
        float* o = out_rot_f32 + static_cast<int64_t>(s) * K;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < K; ++d) sum_sq += x[d] * x[d];
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(K) + eps);
        const int32_t ng = K / group_size;
        float gq[256];
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i)
                gq[i] = x[base + i] * rstd * static_cast<float>(norm_w[base + i]);
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) o[base + i] = gq[i];
        }
    });
}

void launch_convrot_rotate_f32(queue& q,
    const float* x_f32, float* out_rot_f32,
    int32_t S, int32_t K, int32_t group_size) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* x = x_f32 + static_cast<int64_t>(s) * K;
        float* o = out_rot_f32 + static_cast<int64_t>(s) * K;
        const int32_t ng = K / group_size;
        float gq[256];
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) gq[i] = x[base + i];
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) o[base + i] = gq[i];
        }
    });
}

void launch_swiglu_convrot_f32(queue& q,
    const float* gate_f32, const float* up_f32, float* out_rot_f32,
    int32_t S, int32_t I, int32_t group_size) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* grow = gate_f32 + static_cast<int64_t>(s) * I;
        const float* urow = up_f32 + static_cast<int64_t>(s) * I;
        float* o = out_rot_f32 + static_cast<int64_t>(s) * I;
        const int32_t ng = I / group_size;
        float gq[256];
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) {
                const float gv = grow[base + i];
                gq[i] = (gv / (1.0f + std::exp(-gv))) * urow[base + i];
            }
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) o[base + i] = gq[i];
        }
    });
}

// y[m,n] = sum_k a_f32[m,k] * (float(w_i8[n,k]) * w_scale[n])
// (== linear(x, dequant(w)) when a_f32 = x @ H and w is the rotated weight).
void launch_gemm_f32_i8w(queue& q,
    const float* a_f32, const int8_t* w_i8, const float* w_scale,
    float* y_f32, int32_t M, int32_t N, int32_t K) {
    const int64_t total = static_cast<int64_t>(M) * N;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int32_t m = static_cast<int32_t>(g / N);
        const int32_t n = static_cast<int32_t>(g - static_cast<int64_t>(m) * N);
        const float* arow = a_f32 + static_cast<int64_t>(m) * K;
        const int8_t* wrow = w_i8 + static_cast<int64_t>(n) * K;
        float acc = 0.0f;
        for (int32_t d = 0; d < K; ++d) acc += arow[d] * static_cast<float>(wrow[d]);
        y_f32[g] = acc * w_scale[n];
    });
}

// ===========================================================================
// qk_rmsnorm_mrope_f32: per-head QK RMSNorm (fp32) + 3D M-RoPE (split-half,
//   interleaved). q [S, H*D] and k [S, KVH*D] fp32, in place.
//   ComfyUI: RMSNorm over D with weight (bf16→f32); apply_rope split-half:
//     out[d]      = x[d]*cos[d] - x[d+half]*sin[d]
//     out[d+half] = x[d]*sin[d] + x[d+half]*cos[d]
//   (cos/sin tables [S, half] = cos/sin of freq idx d).
// ===========================================================================
static void qk_rmsnorm_mrope_impl(queue& q,
    float* x_f32, int32_t rows, int32_t nheads, int32_t head_dim,
    const __hip_bfloat16* norm_w, const float* cos_f32, const float* sin_f32, float eps) {
    const int32_t half = head_dim / 2;
    const int64_t jobs = static_cast<int64_t>(rows) * nheads;
    for_each_1d(q, jobs, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi / nheads);
        const int32_t h = static_cast<int32_t>(gi - static_cast<int64_t>(s) * nheads);
        float* xh = x_f32 + (static_cast<int64_t>(s) * nheads + h) * head_dim;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) sum_sq += xh[d] * xh[d];
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
        const float* c = cos_f32 + static_cast<int64_t>(s) * half;
        const float* sn = sin_f32 + static_cast<int64_t>(s) * half;
        for (int32_t d = 0; d < half; ++d) {
            const float x0 = xh[d] * rstd * static_cast<float>(norm_w[d]);
            const float x1 = xh[d + half] * rstd * static_cast<float>(norm_w[d + half]);
            const float c0 = c[d], s0 = sn[d];
            xh[d] = x0 * c0 - x1 * s0;
            xh[d + half] = x0 * s0 + x1 * c0;
        }
    });
}

void launch_qk_rmsnorm_mrope_f32(queue& q,
    float* q_f32, float* k_f32,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    const float* cos_f32, const float* sin_f32,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float eps) {
    qk_rmsnorm_mrope_impl(q, q_f32, S, num_heads, head_dim, q_norm_w, cos_f32, sin_f32, eps);
    qk_rmsnorm_mrope_impl(q, k_f32, S, num_kv_heads, head_dim, k_norm_w, cos_f32, sin_f32, eps);
}

// ===========================================================================
// build_mrope_cos_sin_f32 : 3D M-RoPE tables [S, head_dim/2]
//   pos [3, S] (device).  ComfyUI interleaved mrope:
//     freqs = inv_freq * pos[0]   (T default, inv_freq[i] = theta^(-2i/D))
//     freqs_inter[..., idx] = freqs[1][idx]  for idx = slice(1, sec1*3, 3)
//     freqs_inter[..., idx] = freqs[2][idx]  for idx = slice(2, sec2*3, 3)
//   cos/sin = cos/sin(freqs_inter)  (half = D/2 entries)
// ===========================================================================
void launch_build_mrope_cos_sin_f32(queue& q,
    const int64_t* position_ids_3xs,
    float* cos_out, float* sin_out,
    int32_t S, int32_t head_dim, float rope_theta,
    int32_t sec0, int32_t sec1, int32_t sec2, bool interleaved) {
    const int32_t half = head_dim / 2;
    const int64_t numel = static_cast<int64_t>(S) * half;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(g / half);
        const int32_t d = static_cast<int32_t>(g - static_cast<int64_t>(s) * half);
        int32_t axis = 0;
        if (position_ids_3xs) {
            if (interleaved) {
                const int32_t mod3 = d % 3;
                if (mod3 == 1 && d < sec1 * 3) axis = 1;
                else if (mod3 == 2 && d < sec2 * 3) axis = 2;
            } else {
                if (d >= sec0 && d < sec0 + sec1) axis = 1;
                else if (d >= sec0 + sec1 && d < sec0 + sec1 + sec2) axis = 2;
            }
        }
        const int64_t pos = position_ids_3xs ? position_ids_3xs[static_cast<int64_t>(axis) * S + s] : s;
        const float inv_freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos) * inv_freq;
        cos_out[g] = std::cos(ang);
        sin_out[g] = std::sin(ang);
    });
}

// ===========================================================================
// gqa_causal_attn_f32 : scalar fp32 GQA causal attention (online softmax).
//   work-item = one (s, h, d) output element; loops over t <= s.
// ===========================================================================
void launch_gqa_causal_attn_f32(queue& q,
    const float* q_f32, const float* k_f32, const float* v_f32, float* out_f32,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float scale, bool causal) {
    const int32_t gqa_ratio = num_heads / num_kv_heads;
    const int64_t numel = static_cast<int64_t>(S) * num_heads * head_dim;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(g / (static_cast<int64_t>(num_heads) * head_dim));
        const int64_t rem = g - static_cast<int64_t>(s) * num_heads * head_dim;
        const int32_t h = static_cast<int32_t>(rem / head_dim);
        const int32_t d = static_cast<int32_t>(rem % head_dim);
        const int32_t kv_h = h / gqa_ratio;
        const int32_t t_end = causal ? (s + 1) : S;
        const float* qrow = q_f32 + (static_cast<int64_t>(s) * num_heads + h) * head_dim;
        float m_i = -1e30f;
        for (int32_t t = 0; t < t_end; ++t) {
            float s_val = 0.0f;
            const float* krow = k_f32 + (static_cast<int64_t>(t) * num_kv_heads + kv_h) * head_dim;
            for (int32_t dd = 0; dd < head_dim; ++dd) s_val += qrow[dd] * krow[dd];
            m_i = std::fmax(m_i, s_val * scale);
        }
        float l_i = 0.0f;
        float acc = 0.0f;
        for (int32_t t = 0; t < t_end; ++t) {
            const float* krow = k_f32 + (static_cast<int64_t>(t) * num_kv_heads + kv_h) * head_dim;
            float s_val = 0.0f;
            for (int32_t dd = 0; dd < head_dim; ++dd) s_val += qrow[dd] * krow[dd];
            const float p = std::exp(s_val * scale - m_i);
            l_i += p;
            acc += p * v_f32[(static_cast<int64_t>(t) * num_kv_heads + kv_h) * head_dim + d];
        }
        out_f32[g] = acc / l_i;
    });
}

// ===========================================================================
// swiglu_convrot_quant_i8 : silu(gate)*up -> regular Hadamard -> int8 quant
// ===========================================================================
void launch_swiglu_convrot_quant_i8(queue& q,
    const float* gate_f32, const float* up_f32,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t I, int32_t group_size, bool /*tiled_a*/) {
    for_each_1d(q, S, [=](int64_t gi, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(gi);
        const float* grow = gate_f32 + static_cast<int64_t>(s) * I;
        const float* urow = up_f32 + static_cast<int64_t>(s) * I;
        int8_t* qrow = out_q_i8 + static_cast<int64_t>(s) * I;
        const int32_t ng = I / group_size;
        float row_max = 0.0f;
        float gq[256];
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) {
                const float gv = grow[base + i];
                const float uv = urow[base + i];
                gq[i] = (gv / (1.0f + std::exp(-gv))) * uv;   // silu(gate)*up
            }
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) row_max = std::fmax(row_max, std::fabs(gq[i]));
        }
        const float row_scale = std::fmax(row_max / 127.0f, 1e-30f);
        out_scale_f32[s] = row_scale;
        const float inv = 1.0f / row_scale;
        for (int32_t g = 0; g < ng; ++g) {
            const int64_t base = static_cast<int64_t>(g) * group_size;
            for (int32_t i = 0; i < group_size; ++i) {
                const float gv = grow[base + i];
                const float uv = urow[base + i];
                gq[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            if (group_size == 256) convrot_group_inplace<256>(gq);
            else convrot_group_inplace<64>(gq);
            for (int32_t i = 0; i < group_size; ++i) qrow[base + i] = q_i8(gq[i], inv);
        }
    });
}

// ===========================================================================
// residual_add_f32 : hidden_f32 += delta (fp32)
// ===========================================================================
void launch_residual_add_f32(queue& q,
    float* hidden_f32, const float* delta_f32, int32_t S, int32_t K) {
    const int64_t numel = static_cast<int64_t>(S) * K;
    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) { hidden_f32[g] += delta_f32[g]; });
}

// ===========================================================================
// dtype casts
// ===========================================================================
void launch_f32_to_bf16(queue& q, const float* src, __hip_bfloat16* dst, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] = static_cast<__hip_bfloat16>(src[g]); });
}
void launch_bf16_to_f32(queue& q, const __hip_bfloat16* src, float* dst, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) { dst[g] = static_cast<float>(src[g]); });
}

}  // namespace kernels
}  // namespace xpu_qwen3vl
