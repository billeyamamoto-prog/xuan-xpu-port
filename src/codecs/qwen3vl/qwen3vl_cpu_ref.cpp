#include "codecs/qwen3vl/qwen3vl_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace r9700::codecs::qwen3vl::cpu_ref {

namespace {

inline void hadamard4_f32(float& x0, float& x1, float& x2, float& x3) {
    const float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
    const float s = a0 + a1 + a2 + a3;
    x0 = s - 2.0f * a3; x1 = s - 2.0f * a2; x2 = s - 2.0f * a1; x3 = s - 2.0f * a0;
}

inline void bf16_span_to_f32(const void* src, size_t n, std::vector<float>& dst) {
    dst.resize(n);
    const auto* u16 = static_cast<const uint16_t*>(src);
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(u16[i]);
}

void dense_linear_f32(const float* x, int32_t M, int32_t K, const float* w, const float* b, int32_t N, std::vector<float>& out) {
    out.resize(static_cast<size_t>(M) * static_cast<size_t>(N));
    for (int32_t m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        float* orow = out.data() + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* wr = w + static_cast<size_t>(n) * K;
            double acc = b ? static_cast<double>(b[n]) : 0.0;
            for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            orow[n] = static_cast<float>(acc);
        }
    }
}

} // namespace

float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0)) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float round_bf16(float v) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); }

void hadamard_convrot_inplace(float* data, int32_t len, int32_t group_size) {
    if (!data || len <= 0 || (group_size != 64 && group_size != 256) || (len % group_size) != 0) return;
    const float scale = (group_size == 64) ? 0.125f : 0.0625f;
    for (int32_t base = 0; base < len; base += group_size) {
        float* g = data + base;
        for (int32_t stride = 1; stride < group_size; stride *= 4) {
            for (int32_t blk = 0; blk < group_size; blk += stride * 4) {
                for (int32_t r = 0; r < stride; ++r) {
                    const int32_t i = blk + r;
                    hadamard4_f32(g[i], g[i + stride], g[i + 2 * stride], g[i + 3 * stride]);
                }
            }
        }
        for (int32_t i = 0; i < group_size; ++i) g[i] *= scale;
    }
}

void dequant_convrot_weight_rows(
    const int8_t* qweight_nk, const float* scale_n, int32_t K, int32_t group_size,
    int32_t row_start, int32_t row_count, bool unrotate_to_orig_domain, std::vector<float>& out_f32) {
    out_f32.resize(static_cast<size_t>(row_count) * static_cast<size_t>(K));
    for (int32_t r = 0; r < row_count; ++r) {
        const int32_t n = row_start + r;
        const int8_t* qr = qweight_nk + static_cast<size_t>(n) * K;
        float* dst = out_f32.data() + static_cast<size_t>(r) * K;
        for (int32_t k = 0; k < K; ++k) dst[k] = static_cast<float>(qr[k]) * scale_n[n];
        if (unrotate_to_orig_domain && group_size > 0) hadamard_convrot_inplace(dst, K, group_size);
    }
}

void quant_linear_convrot_i8_cpu(
    const float* x_mk, int32_t M, int32_t K, const int8_t* qweight_nk,
    const float* w_scale_n, int32_t N, int32_t group_size, std::vector<float>& out_mn) {
    out_mn.resize(static_cast<size_t>(M) * static_cast<size_t>(N));
    std::vector<float> rot_row(static_cast<size_t>(K));
    std::vector<int8_t> qx_row(static_cast<size_t>(K));
    for (int32_t m = 0; m < M; ++m) {
        std::memcpy(rot_row.data(), x_mk + static_cast<size_t>(m) * K, static_cast<size_t>(K) * sizeof(float));
        if (group_size > 0) hadamard_convrot_inplace(rot_row.data(), K, group_size);
        float amax = 0.0f;
        for (int32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(rot_row[k]));
        const float a_scale = (amax > 0.0f) ? (amax / 127.0f) : (1.0f / 127.0f);
        for (int32_t k = 0; k < K; ++k) {
            qx_row[k] = static_cast<int8_t>(static_cast<int32_t>(std::min(std::max(std::nearbyint(rot_row[k] / a_scale), -127.0f), 127.0f)));
        }
        float* orow = out_mn.data() + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const int8_t* qw = qweight_nk + static_cast<size_t>(n) * K;
            int32_t acc = 0;
            for (int32_t k = 0; k < K; ++k) acc += static_cast<int32_t>(qx_row[k]) * static_cast<int32_t>(qw[k]);
            orow[n] = static_cast<float>(acc) * a_scale * w_scale_n[n];
        }
    }
}

void rmsnorm_f32(const float* x, const float* weight, float* out, int32_t rows, int32_t dim, float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = out + static_cast<size_t>(r) * dim;
        double sq = 0.0;
        for (int32_t d = 0; d < dim; ++d) sq += static_cast<double>(xr[d]) * static_cast<double>(xr[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / dim) + eps);
        for (int32_t d = 0; d < dim; ++d) yr[d] = xr[d] * inv * (weight ? weight[d] : 1.0f);
    }
}

void layernorm_f32(
    const float* x, const float* weight, const float* bias, float* out, int32_t rows, int32_t dim, float eps)
{
    for (int32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = out + static_cast<size_t>(r) * dim;
        double sum = 0.0, var = 0.0;
        for (int32_t d = 0; d < dim; ++d) sum += xr[d];
        const float mean = static_cast<float>(sum / dim);
        for (int32_t d = 0; d < dim; ++d) { const double df = xr[d] - mean; var += df * df; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
        for (int32_t d = 0; d < dim; ++d) {
            yr[d] = (xr[d] - mean) * inv * (weight ? weight[d] : 1.0f) + (bias ? bias[d] : 0.0f);
        }
    }
}

void compute_mrope_cos_sin_f32(
    const int64_t* position_ids_3xs, int32_t S, int32_t head_dim, float rope_theta,
    const std::vector<int32_t>& mrope_section, bool interleaved_mrope,
    std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int32_t half = head_dim / 2;
    cos_out.resize(static_cast<size_t>(S) * half); sin_out.resize(static_cast<size_t>(S) * half);
    const int32_t sec0 = mrope_section.size() > 0 ? mrope_section[0] : half;
    const int32_t sec1 = mrope_section.size() > 1 ? mrope_section[1] : 0;
    const int32_t sec2 = mrope_section.size() > 2 ? mrope_section[2] : 0;
    for (int32_t d = 0; d < half; ++d) {
        const float inv_freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
        int32_t axis = 0;
        if (position_ids_3xs != nullptr) {
            if (interleaved_mrope) {
                if ((d % 3) == 1 && d < sec1 * 3) axis = 1;
                else if ((d % 3) == 2 && d < sec2 * 3) axis = 2;
            } else {
                if (d >= sec0 && d < sec0 + sec1) axis = 1;
                else if (d >= sec0 + sec1 && d < sec0 + sec1 + sec2) axis = 2;
            }
        }
        for (int32_t s = 0; s < S; ++s) {
            const float ang = static_cast<float>(position_ids_3xs ? position_ids_3xs[static_cast<size_t>(axis) * S + s] : s) * inv_freq;
            cos_out[static_cast<size_t>(s) * half + d] = std::cos(ang);
            sin_out[static_cast<size_t>(s) * half + d] = std::sin(ang);
        }
    }
}

void qk_rmsnorm_mrope_f32(
    float* q, float* k, const float* q_norm_w, const float* k_norm_w,
    const float* cos_table, const float* sin_table,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, float eps) {
    const int32_t half = head_dim / 2;
    auto apply_buf = [&](float* buf, int32_t H, const float* nw) {
        for (int32_t s = 0; s < S; ++s) {
            const float* cs = cos_table + static_cast<size_t>(s) * half;
            const float* sn = sin_table + static_cast<size_t>(s) * half;
            for (int32_t h = 0; h < H; ++h) {
                float* hd = buf + (static_cast<size_t>(s) * H + h) * head_dim;
                rmsnorm_f32(hd, nw, hd, 1, head_dim, eps);
                for (int32_t d = 0; d < half; ++d) {
                    const float x0 = hd[d], x1 = hd[d + half];
                    hd[d] = x0 * cs[d] - x1 * sn[d]; hd[d + half] = x1 * cs[d] + x0 * sn[d];
                }
            }
        }
    };
    apply_buf(q, num_heads, q_norm_w); apply_buf(k, num_kv_heads, k_norm_w);
}

void gqa_attention_f32(
    const float* q, const float* k, const float* v, float* out,
    int32_t S, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim, float scale, bool causal) {
    const int32_t group = num_heads / num_kv_heads;
    std::vector<float> scores(static_cast<size_t>(S));
    for (int32_t h = 0; h < num_heads; ++h) {
        const int32_t kvh = h / group;
        for (int32_t qi = 0; qi < S; ++qi) {
            const int32_t k_lim = causal ? (qi + 1) : S;
            const float* qv = q + (static_cast<size_t>(qi) * num_heads + h) * head_dim;
            float mval = -std::numeric_limits<float>::infinity();
            for (int32_t ki = 0; ki < k_lim; ++ki) {
                const float* kv = k + (static_cast<size_t>(ki) * num_kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (int32_t d = 0; d < head_dim; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                mval = std::max(mval, scores[ki] = static_cast<float>(dot) * scale);
            }
            double denom = 0.0;
            for (int32_t ki = 0; ki < k_lim; ++ki) denom += (scores[ki] = std::exp(scores[ki] - mval));
            float* ov = out + (static_cast<size_t>(qi) * num_heads + h) * head_dim;
            std::fill(ov, ov + head_dim, 0.0f);
            const float inv_d = static_cast<float>(1.0 / denom);
            for (int32_t ki = 0; ki < k_lim; ++ki) {
                const float w = scores[ki] * inv_d;
                const float* vv = v + (static_cast<size_t>(ki) * num_kv_heads + kvh) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) ov[d] += w * vv[d];
            }
        }
    }
}

void swiglu_f32(const float* gate, const float* up, float* out, size_t n_elems) {
    for (size_t i = 0; i < n_elems; ++i) out[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
}

void gelu_f32(const float* x, float* out, size_t n_elems, bool approximate_tanh) {
    constexpr float kSqrt2Inv = 0.7071067811865475244f, kSqrt2OverPi = 0.79788456080286535588f;
    for (size_t i = 0; i < n_elems; ++i) {
        const float v = x[i];
        out[i] = approximate_tanh ? (0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v))))
                                  : (0.5f * v * (1.0f + std::erf(v * kSqrt2Inv)));
    }
}

void vision_interpolate_pos_embed_f32(
    const uint16_t* pos_embed_bf16, int32_t num_pos, int32_t vis_hidden,
    int32_t spatial_merge_size, const std::vector<std::array<int32_t, 3>>& grid_thw, std::vector<float>& out_pos_f32)
{
    const int32_t gs = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(num_pos))));
    size_t total_patches = 0, cursor = 0;
    for (const auto& g : grid_thw) total_patches += static_cast<size_t>(g[0]) * g[1] * g[2];
    out_pos_f32.resize(total_patches * vis_hidden);
    auto linspace_f32 = [gs](int32_t n, int32_t i) -> float {
        if (n <= 1) return 0.0f;
        const double step = static_cast<double>(gs - 1) / static_cast<double>(n - 1);
        if (i < n / 2) return static_cast<float>(step * static_cast<double>(i));
        return static_cast<float>(static_cast<double>(gs - 1) - step * static_cast<double>(n - 1 - i));
    };
    for (const auto& g : grid_thw) {
        const int32_t gt = g[0], gh = g[1], gw = g[2], ms = spatial_merge_size;
        const size_t frame_patches = static_cast<size_t>(gh) * gw, base_cursor = cursor;
        for (int32_t hb = 0; hb < gh / ms; ++hb) {
            for (int32_t wb = 0; wb < gw / ms; ++wb) {
                for (int32_t mh = 0; mh < ms; ++mh) {
                    for (int32_t mw = 0; mw < ms; ++mw) {
                        const int32_t hi = hb * ms + mh, wi = wb * ms + mw;
                        const float fy = linspace_f32(gh, hi);
                        const float fx = linspace_f32(gw, wi);
                        const int32_t y0 = static_cast<int32_t>(fy), y1 = std::min(y0 + 1, gs - 1);
                        const int32_t x0 = static_cast<int32_t>(fx), x1 = std::min(x0 + 1, gs - 1);
                        const float dy = fy - static_cast<float>(y0), dx = fx - static_cast<float>(x0);
                        // Match Qwen35VisionModel.fast_pos_embed_interpolate (BF16 weights & 4-tap BF16 sum)
                        const float w00 = round_bf16((1.0f - dy) * (1.0f - dx));
                        const float w01 = round_bf16((1.0f - dy) * dx);
                        const float w10 = round_bf16(dy * (1.0f - dx));
                        const float w11 = round_bf16(dy * dx);
                        const uint16_t* p00 = pos_embed_bf16 + static_cast<size_t>(y0 * gs + x0) * vis_hidden;
                        const uint16_t* p01 = pos_embed_bf16 + static_cast<size_t>(y0 * gs + x1) * vis_hidden;
                        const uint16_t* p10 = pos_embed_bf16 + static_cast<size_t>(y1 * gs + x0) * vis_hidden;
                        const uint16_t* p11 = pos_embed_bf16 + static_cast<size_t>(y1 * gs + x1) * vis_hidden;
                        float* dst = out_pos_f32.data() + (cursor++) * vis_hidden;
                        for (int32_t d = 0; d < vis_hidden; ++d) {
                            const float e0 = round_bf16(bf16_bits_to_f32(p00[d]) * w00);
                            const float e1 = round_bf16(bf16_bits_to_f32(p01[d]) * w01);
                            const float e2 = round_bf16(bf16_bits_to_f32(p10[d]) * w10);
                            const float e3 = round_bf16(bf16_bits_to_f32(p11[d]) * w11);
                            dst[d] = round_bf16(round_bf16(round_bf16(e0 + e1) + e2) + e3);
                        }
                    }
                }
            }
        }
        for (int32_t t = 1; t < gt; ++t) {
            std::memcpy(out_pos_f32.data() + cursor * vis_hidden, out_pos_f32.data() + base_cursor * vis_hidden,
                        frame_patches * vis_hidden * sizeof(float));
            cursor += frame_patches;
        }
    }
}

void vision_rotary_cos_sin_f32(
    int32_t head_dim, int32_t spatial_merge_size, float rope_theta,
    const std::vector<std::array<int32_t, 3>>& grid_thw, std::vector<float>& cos_out, std::vector<float>& sin_out)
{
    const int32_t half = head_dim / 2, quarter = head_dim / 4;
    size_t total = 0, idx = 0;
    for (const auto& g : grid_thw) total += static_cast<size_t>(g[0]) * g[1] * g[2];
    cos_out.resize(total * half); sin_out.resize(total * half);
    std::vector<float> inv_freq(quarter);
    for (int32_t k = 0; k < quarter; ++k) inv_freq[k] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * k) / half);
    for (const auto& g : grid_thw) {
        const int32_t gt = g[0], gh = g[1], gw = g[2], ms = spatial_merge_size;
        for (int32_t t = 0; t < gt; ++t) {
            for (int32_t hb = 0; hb < gh / ms; ++hb) {
                for (int32_t wb = 0; wb < gw / ms; ++wb) {
                    for (int32_t mh = 0; mh < ms; ++mh) {
                        for (int32_t mw = 0; mw < ms; ++mw, ++idx) {
                            const float hp = static_cast<float>(hb * ms + mh), wp = static_cast<float>(wb * ms + mw);
                            float* cr = cos_out.data() + idx * half;
                            float* sr = sin_out.data() + idx * half;
                            for (int32_t k = 0; k < quarter; ++k) {
                                cr[k] = std::cos(hp * inv_freq[k]); sr[k] = std::sin(hp * inv_freq[k]);
                                cr[k + quarter] = std::cos(wp * inv_freq[k]); sr[k + quarter] = std::sin(wp * inv_freq[k]);
                            }
                        }
                    }
                }
            }
        }
    }
}

void vision_merger_forward_f32(
    const float* x_patches, int32_t n_patches, int32_t vis_hidden, int32_t merge_dim, int32_t out_hidden,
    bool post_shuffle_norm, const float* norm_w, const float* norm_b,
    const float* fc1_w, const float* fc1_b, const float* fc2_w, const float* fc2_b,
    float eps, std::vector<float>& out_merged)
{
    const int32_t n_merged = n_patches / (merge_dim / vis_hidden);
    std::vector<float> normed(static_cast<size_t>(n_patches) * vis_hidden), mid;
    if (post_shuffle_norm) layernorm_f32(x_patches, norm_w, norm_b, normed.data(), n_merged, merge_dim, eps);
    else layernorm_f32(x_patches, norm_w, norm_b, normed.data(), n_patches, vis_hidden, eps);
    dense_linear_f32(normed.data(), n_merged, merge_dim, fc1_w, fc1_b, merge_dim, mid);
    gelu_f32(mid.data(), mid.data(), mid.size(), false);
    dense_linear_f32(mid.data(), n_merged, merge_dim, fc2_w, fc2_b, out_hidden, out_merged);
}

bool run_real_weights_embed_and_layer_cpu(
    const SafetensorsMmap& st, const Qwen3VLConfig& cfg, const std::vector<int32_t>& token_ids,
    const int64_t* position_ids_3xs, int32_t layer_idx, bool use_int8_act_quant,
    float rope_theta, std::vector<float>& out_hidden_f32, std::string* err)
{
    const int32_t S = static_cast<int32_t>(token_ids.size());
    if (S <= 0 || layer_idx < 0 || layer_idx >= cfg.num_hidden_layers) {
        if (err) *err = "Invalid token sequence or layer_idx";
        return false;
    }
    const auto gk = global_keys();
    const auto lk = lm_layer_keys(layer_idx);
    const auto* emb_u16 = static_cast<const uint16_t*>(st.at(gk.embed_tokens_weight).host_ptr);
    out_hidden_f32.resize(static_cast<size_t>(S) * cfg.hidden_size);
    for (int32_t s = 0; s < S; ++s) {
        if (token_ids[s] < 0 || token_ids[s] >= cfg.vocab_size) { if (err) *err = "Token ID out of range"; return false; }
        const uint16_t* row = emb_u16 + static_cast<size_t>(token_ids[s]) * cfg.hidden_size;
        for (int32_t d = 0; d < cfg.hidden_size; ++d) out_hidden_f32[static_cast<size_t>(s) * cfg.hidden_size + d] = bf16_bits_to_f32(row[d]);
    }
    std::vector<float> in_nw, post_nw, q_nw, k_nw, normed(out_hidden_f32.size());
    bf16_span_to_f32(st.at(lk.input_layernorm_weight).host_ptr, cfg.hidden_size, in_nw);
    bf16_span_to_f32(st.at(lk.post_attention_layernorm_weight).host_ptr, cfg.hidden_size, post_nw);
    bf16_span_to_f32(st.at(lk.q_norm_weight).host_ptr, cfg.head_dim, q_nw);
    bf16_span_to_f32(st.at(lk.k_norm_weight).host_ptr, cfg.head_dim, k_nw);
    const int32_t gs = cfg.quant.convrot_groupsize;
    auto run_proj = [&](const Qwen3VLQuantLinearKeys& qk, const float* x_in, int32_t K, int32_t N, std::vector<float>& y) {
        const auto* qw = static_cast<const int8_t*>(st.at(qk.weight).host_ptr);
        const auto* qs = static_cast<const float*>(st.at(qk.weight_scale).host_ptr);
        if (use_int8_act_quant) quant_linear_convrot_i8_cpu(x_in, S, K, qw, qs, N, gs, y);
        else { std::vector<float> w_orig; dequant_convrot_weight_rows(qw, qs, K, gs, 0, N, true, w_orig); dense_linear_f32(x_in, S, K, w_orig.data(), nullptr, N, y); }
    };
    rmsnorm_f32(out_hidden_f32.data(), in_nw.data(), normed.data(), S, cfg.hidden_size, cfg.rms_norm_eps);
    std::vector<float> q, k, v, cos_t, sin_t, attn_out(static_cast<size_t>(S) * cfg.q_dim), o_out;
    run_proj(lk.q_proj, normed.data(), cfg.hidden_size, cfg.q_dim, q);
    run_proj(lk.k_proj, normed.data(), cfg.hidden_size, cfg.kv_dim, k);
    run_proj(lk.v_proj, normed.data(), cfg.hidden_size, cfg.kv_dim, v);
    compute_mrope_cos_sin_f32(position_ids_3xs, S, cfg.head_dim, rope_theta, cfg.mrope_section, true, cos_t, sin_t);
    qk_rmsnorm_mrope_f32(q.data(), k.data(), q_nw.data(), k_nw.data(), cos_t.data(), sin_t.data(),
                         S, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps);
    gqa_attention_f32(q.data(), k.data(), v.data(), attn_out.data(), S, cfg.num_heads, cfg.num_kv_heads,
                      cfg.head_dim, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), true);
    run_proj(lk.o_proj, attn_out.data(), cfg.q_dim, cfg.hidden_size, o_out);
    for (size_t i = 0; i < out_hidden_f32.size(); ++i) out_hidden_f32[i] += o_out[i];
    rmsnorm_f32(out_hidden_f32.data(), post_nw.data(), normed.data(), S, cfg.hidden_size, cfg.rms_norm_eps);
    std::vector<float> gate, up, act(static_cast<size_t>(S) * cfg.intermediate_size), down;
    run_proj(lk.gate_proj, normed.data(), cfg.hidden_size, cfg.intermediate_size, gate);
    run_proj(lk.up_proj, normed.data(), cfg.hidden_size, cfg.intermediate_size, up);
    swiglu_f32(gate.data(), up.data(), act.data(), act.size());
    run_proj(lk.down_proj, act.data(), cfg.intermediate_size, cfg.hidden_size, down);
    for (size_t i = 0; i < out_hidden_f32.size(); ++i) out_hidden_f32[i] += down[i];
    return true;
}

} // namespace r9700::codecs::qwen3vl::cpu_ref
