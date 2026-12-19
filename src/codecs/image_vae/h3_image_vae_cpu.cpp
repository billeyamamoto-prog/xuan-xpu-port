#include "codecs/image_vae/h3_image_vae.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace r9700::image_vae {
namespace detail {
std::vector<float> unpack_tensor_f32(const void* data, DType dt, size_t count);

static std::vector<float> blend_2d_axis(const std::vector<float>& a, int32_t ah, int32_t aw,
    const std::vector<float>& b, int32_t bh, int32_t bw, int32_t channels, int32_t ov, int32_t axis) {
    const int32_t oh = (axis == 0) ? (ah + bh - ov) : ah, ow = (axis == 1) ? (aw + bw - ov) : aw;
    std::vector<float> out(static_cast<size_t>(channels) * oh * ow, 0.0f);
    for (int32_t c = 0; c < channels; ++c) {
        const float *pa = a.data() + static_cast<size_t>(c) * ah * aw, *pb = b.data() + static_cast<size_t>(c) * bh * bw;
        float* po = out.data() + static_cast<size_t>(c) * oh * ow;
        for (int32_t y = 0; y < oh; ++y) for (int32_t x = 0; x < ow; ++x) {
            const int32_t pos = (axis == 1) ? x : y, lim = (axis == 1) ? aw : ah, k = pos - (lim - ov);
            if (pos < lim - ov) po[y * ow + x] = pa[y * aw + x];
            else if (pos < lim && ov > 0) {
                const float w = static_cast<float>(k) / static_cast<float>(ov);
                po[y * ow + x] = (1.0f - w) * pa[y * aw + x] + w * ((axis == 1) ? pb[y * bw + k] : pb[k * bw + x]);
            } else po[y * ow + x] = (axis == 1) ? pb[y * bw + k] : pb[k * bw + x];
        }
    }
    return out;
}

static void linear_f32(const float* x, int32_t M, const ImageLinearHostDesc& d, float* y) {
    const int32_t N = d.out_features, K = d.in_features;
    const auto w = unpack_tensor_f32(d.weight, d.weight_dtype, static_cast<size_t>(N) * K);
    const auto b = d.bias ? unpack_tensor_f32(d.bias, d.bias_dtype, N) : std::vector<float>(N, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = y + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            float acc = b[n];
            const float* wn = w.data() + static_cast<size_t>(n) * K;
            for (int32_t k = 0; k < K; ++k) acc += xm[k] * wn[k];
            ym[n] = acc;
        }
    }
}
static void norm1d_f32(const float* x, int32_t M, const ImageNormHostDesc& d, float eps, bool sub_mean, float* y) {
    const int32_t D = d.dim;
    const auto w = unpack_tensor_f32(d.weight, d.weight_dtype, D);
    const auto b = (sub_mean && d.bias) ? unpack_tensor_f32(d.bias, d.bias_dtype, D) : std::vector<float>(D, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * D;
        float* ym = y + static_cast<size_t>(m) * D, mean = 0.0f, sq = 0.0f;
        if (sub_mean) { for (int32_t i = 0; i < D; ++i) mean += xm[i]; mean /= static_cast<float>(D); }
        for (int32_t i = 0; i < D; ++i) { const float v = xm[i] - mean; sq += v * v; }
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
        for (int32_t i = 0; i < D; ++i) ym[i] = (xm[i] - mean) * inv * w[i] + b[i];
    }
}
static std::vector<float> groupnorm_silu_chw(const std::vector<float>& x, int32_t C, int32_t H, int32_t W, const ImageNormHostDesc& d, float eps) {
    const int32_t G = std::gcd(C, std::max(1, d.num_groups)), cpg = C / G, hw = H * W, gsz = cpg * hw;
    const auto w = unpack_tensor_f32(d.weight, d.weight_dtype, C);
    const auto b = d.bias ? unpack_tensor_f32(d.bias, d.bias_dtype, C) : std::vector<float>(C, 0.0f);
    std::vector<float> y(x.size(), 0.0f);
    for (int32_t g = 0; g < G; ++g) {
        const size_t base = static_cast<size_t>(g) * gsz;
        double mean = 0.0, var = 0.0;
        for (int32_t i = 0; i < gsz; ++i) mean += x[base + i];
        mean /= static_cast<double>(gsz);
        for (int32_t i = 0; i < gsz; ++i) { const double df = x[base + i] - mean; var += df * df; }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(gsz) + eps));
        for (int32_t c = 0; c < cpg; ++c) for (int32_t p = 0, ch = g * cpg + c; p < hw; ++p) {
            const float v = (x[static_cast<size_t>(ch) * hw + p] - static_cast<float>(mean)) * inv * w[ch] + b[ch];
            y[static_cast<size_t>(ch) * hw + p] = v / (1.0f + std::exp(-v));
        }
    }
    return y;
}

static inline int32_t reflect_coord_2d(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    }
    return idx;
}

static std::vector<float> causal_conv_t1_chw(const std::vector<float>& x, int32_t H, int32_t W, const ImageConvHostDesc& d) {
    const int32_t Ci = d.in_channels, Co = d.out_channels, kt = d.k_t, kh = d.k_h, kw = d.k_w;
    const int32_t sh = d.stride_h, sw = d.stride_w;
    const int32_t pad_top = (sh == 2) ? 0 : (kh / 2), pad_bot = (sh == 2) ? 1 : (kh / 2);
    const int32_t pad_left = (sw == 2) ? 0 : (kw / 2), pad_right = (sw == 2) ? 1 : (kw / 2);
    const int32_t Oh = (H + pad_top + pad_bot - kh) / sh + 1;
    const int32_t Ow = (W + pad_left + pad_right - kw) / sw + 1;
    const auto w_raw = unpack_tensor_f32(d.weight, d.weight_dtype, static_cast<size_t>(Co) * Ci * kt * kh * kw);
    const auto b = d.bias ? unpack_tensor_f32(d.bias, d.bias_dtype, Co) : std::vector<float>(Co, 0.0f);
    std::vector<float> w2d(static_cast<size_t>(Co) * Ci * kh * kw, 0.0f), y(static_cast<size_t>(Co) * Oh * Ow, 0.0f);
    // Causal temporal padding (kt - 1, 0) on T = 1 leaves only temporal tap ti = kt - 1 active.
    const int32_t ti = std::max(0, kt - 1);
    for (int32_t co = 0; co < Co; ++co)
        for (int32_t ci = 0; ci < Ci; ++ci)
            for (int32_t k = 0; k < kh * kw; ++k)
                w2d[(static_cast<size_t>(co) * Ci + ci) * kh * kw + k] =
                    w_raw[((static_cast<size_t>(co) * Ci + ci) * kt + ti) * kh * kw + k];
    for (int32_t co = 0; co < Co; ++co) for (int32_t oy = 0; oy < Oh; ++oy) for (int32_t ox = 0; ox < Ow; ++ox) {
        float acc = b[co];
        for (int32_t ci = 0; ci < Ci; ++ci) {
            const float *x_ci = x.data() + static_cast<size_t>(ci) * H * W, *w_ci = w2d.data() + (static_cast<size_t>(co) * Ci + ci) * kh * kw;
            for (int32_t ky = 0; ky < kh; ++ky) {
                const int32_t iy = reflect_coord_2d(oy * sh - pad_top + ky, H);
                for (int32_t kx = 0; kx < kw; ++kx) {
                    const int32_t ix = reflect_coord_2d(ox * sw - pad_left + kx, W);
                    acc += x_ci[iy * W + ix] * w_ci[ky * kw + kx];
                }
            }
        }
        y[(static_cast<size_t>(co) * Oh + oy) * Ow + ox] = acc;
    }
    return y;
}
} // namespace detail

std::vector<float> stitch_decoded_tiles_2d_cpu(
    const std::vector<std::vector<std::vector<float>>>& tile_grid_chw,
    int32_t channels, int32_t, int32_t, const TileAxisPlan& y_plan, const TileAxisPlan& x_plan) {
    std::vector<float> canvas;
    int32_t ch = 0, cw = 0;
    for (size_t iy = 0; iy < y_plan.tile_len.size(); ++iy) {
        const int32_t th = y_plan.tile_len[iy];
        std::vector<float> strip = tile_grid_chw[iy][0];
        int32_t sw = x_plan.tile_len[0];
        for (size_t ix = 1; ix < x_plan.tile_len.size(); ++ix) {
            const int32_t tw = x_plan.tile_len[ix], ov = x_plan.overlaps[ix - 1];
            strip = detail::blend_2d_axis(strip, th, sw, tile_grid_chw[iy][ix], th, tw, channels, ov, 1);
            sw += tw - ov;
        }
        if (iy == 0) { canvas = std::move(strip); ch = th; cw = sw; }
        else { const int32_t ov = y_plan.overlaps[iy - 1]; canvas = detail::blend_2d_axis(canvas, ch, cw, strip, th, sw, channels, ov, 0); ch += th - ov; }
    }
    return canvas;
}

bool H3ImageVAE::decode_single_tile_cpu(
    const float* z_denorm_chw, int32_t tile_lh, int32_t tile_lw,
    std::vector<float>& out_raw_chw, int32_t max_layers, std::string* err) const {
    if (cfg_.decoder_layers <= 0 || tile_lh <= 0 || tile_lw <= 0) { if (err) *err = "Invalid decoder tile."; return false; }
    const int32_t E = cfg_.embed_dim, Z = cfg_.z_channels, D = cfg_.decoder_dim, H = cfg_.decoder_heads;
    const int32_t Dh = cfg_.decoder_head_dim, F = cfg_.decoder_ffn_inner, P = cfg_.patch_size, Co = cfg_.out_channels;
    const int32_t np = tile_lh * tile_lw, n_reg = cfg_.num_register_tokens, n_suf = n_reg + 1, S = np + n_suf;
    const auto z_pq = detail::causal_conv_t1_chw(std::vector<float>(z_denorm_chw, z_denorm_chw + static_cast<size_t>(E) * np), tile_lh, tile_lw, post_quant_conv_);
    std::vector<float> patch_in(static_cast<size_t>(np) * Z, 0.0f), x_seq(static_cast<size_t>(S) * D, 0.0f);
    for (int32_t p = 0; p < np; ++p) for (int32_t c = 0; c < Z; ++c) patch_in[static_cast<size_t>(p) * Z + c] = z_pq[static_cast<size_t>(c) * np + p];
    detail::linear_f32(patch_in.data(), np, dec_x_embedder_, x_seq.data());
    if (n_reg > 0 && dec_register_tokens_) {
        const auto regs = detail::unpack_tensor_f32(dec_register_tokens_, dec_register_dtype_, static_cast<size_t>(n_reg) * D);
        std::copy(regs.begin(), regs.end(), x_seq.begin() + static_cast<size_t>(np) * D);
    }
    std::vector<float> rope_cos, rope_sin;
    build_2d_rope_cos_sin_cpu(rope_cos, rope_sin, tile_lh, tile_lw, n_suf, cfg_.rope_rot_dim, cfg_.rope_theta);
    const int32_t half_rot = cfg_.rope_rot_dim / 2, n_layers = (max_layers >= 0) ? std::min(max_layers, cfg_.decoder_layers) : cfg_.decoder_layers;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    std::vector<float> norm_buf(static_cast<size_t>(S) * D), qkv(static_cast<size_t>(S) * 3 * D), attn_out(static_cast<size_t>(S) * D);
    std::vector<float> proj(static_cast<size_t>(S) * D), ff1(static_cast<size_t>(S) * 2 * F), ff_mid(static_cast<size_t>(S) * F), scores(S);

    for (int32_t li = 0; li < n_layers; ++li) {
        const auto& blk = dec_blocks_[li];
        detail::norm1d_f32(x_seq.data(), S, blk.norm1, cfg_.norm_eps, false, norm_buf.data());
        detail::linear_f32(norm_buf.data(), S, blk.attn_to_qkv, qkv.data());
        for (int32_t s = 0; s < S; ++s) {
            const float *cs = rope_cos.data() + static_cast<size_t>(s) * half_rot, *sn = rope_sin.data() + static_cast<size_t>(s) * half_rot;
            for (int32_t qk = 0; qk < 2; ++qk) for (int32_t h = 0; h < H; ++h) {
                float *vec = qkv.data() + (static_cast<size_t>(s) * 3 + qk) * D + h * Dh, sq = 0.0f;
                for (int32_t d = 0; d < Dh; ++d) sq += vec[d] * vec[d];
                const float inv = 1.0f / std::sqrt(sq / static_cast<float>(Dh) + cfg_.norm_eps);
                for (int32_t d = 0; d < Dh; ++d) vec[d] *= inv;
                for (int32_t j = 0; j < half_rot; ++j) {
                    const float x0 = vec[j], x1 = vec[j + half_rot];
                    vec[j] = x0 * cs[j] - x1 * sn[j];
                    vec[j + half_rot] = x1 * cs[j] + x0 * sn[j];
                }
            }
        }
        std::fill(attn_out.begin(), attn_out.end(), 0.0f);
        for (int32_t h = 0; h < H; ++h) for (int32_t qi = 0; qi < S; ++qi) {
            const float* qv = qkv.data() + static_cast<size_t>(qi) * 3 * D + h * Dh;
            float mx = -1e30f, sum = 0.0f;
            for (int32_t ki = 0; ki < S; ++ki) {
                const float* kv = qkv.data() + (static_cast<size_t>(ki) * 3 + 1) * D + h * Dh;
                float dot = 0.0f;
                for (int32_t d = 0; d < Dh; ++d) dot += qv[d] * kv[d];
                scores[ki] = dot * attn_scale; mx = std::max(mx, scores[ki]);
            }
            for (int32_t ki = 0; ki < S; ++ki) { scores[ki] = std::exp(scores[ki] - mx); sum += scores[ki]; }
            float* out_h = attn_out.data() + static_cast<size_t>(qi) * D + h * Dh;
            for (int32_t ki = 0; ki < S; ++ki) {
                const float p = scores[ki] / sum, *vv = qkv.data() + (static_cast<size_t>(ki) * 3 + 2) * D + h * Dh;
                for (int32_t d = 0; d < Dh; ++d) out_h[d] += p * vv[d];
            }
        }
        detail::linear_f32(attn_out.data(), S, blk.attn_to_out, proj.data());
        const auto sc1 = detail::unpack_tensor_f32(blk.scale1, blk.scale1_dtype, D);
        for (int32_t s = 0; s < S; ++s) for (int32_t d = 0; d < D; ++d) x_seq[static_cast<size_t>(s) * D + d] += proj[static_cast<size_t>(s) * D + d] * sc1[d];
        detail::norm1d_f32(x_seq.data(), S, blk.norm2, cfg_.norm_eps, false, norm_buf.data());
        detail::linear_f32(norm_buf.data(), S, blk.ff_w1, ff1.data());
        for (int32_t s = 0; s < S; ++s) {
            const float* r = ff1.data() + static_cast<size_t>(s) * 2 * F;
            float* o = ff_mid.data() + static_cast<size_t>(s) * F;
            for (int32_t i = 0; i < F; ++i) o[i] = (r[i] / (1.0f + std::exp(-r[i]))) * r[F + i];
        }
        detail::linear_f32(ff_mid.data(), S, blk.ff_w2, proj.data());
        const auto sc2 = detail::unpack_tensor_f32(blk.scale2, blk.scale2_dtype, D);
        for (int32_t s = 0; s < S; ++s) for (int32_t d = 0; d < D; ++d) x_seq[static_cast<size_t>(s) * D + d] += proj[static_cast<size_t>(s) * D + d] * sc2[d];
    }
    detail::norm1d_f32(x_seq.data(), np, dec_norm_out_, cfg_.norm_eps, true, norm_buf.data());
    std::vector<float> patch_out(static_cast<size_t>(np) * dec_proj_out_.out_features, 0.0f);
    detail::linear_f32(norm_buf.data(), np, dec_proj_out_, patch_out.data());
    const int32_t th = tile_lh * P, tw = tile_lw * P;
    out_raw_chw.assign(static_cast<size_t>(Co) * th * tw, 0.0f);
    for (int32_t ly = 0; ly < tile_lh; ++ly) for (int32_t lx = 0; lx < tile_lw; ++lx) {
        const float* tok = patch_out.data() + static_cast<size_t>(ly * tile_lw + lx) * (Co * P * P);
        for (int32_t c = 0; c < Co; ++c) for (int32_t py = 0; py < P; ++py) for (int32_t px = 0; px < P; ++px)
            out_raw_chw[(static_cast<size_t>(c) * th + (ly * P + py)) * tw + (lx * P + px)] = tok[(c * P + py) * P + px];
    }
    return true;
}

bool H3ImageVAE::decode_cpu(
    const float* latents_nchw, int32_t latent_h, int32_t latent_w, std::vector<float>& out_chw_01,
    std::vector<uint8_t>* out_rgb24_hwc, bool enable_tiling, int32_t max_layers, std::string* err) const {
    if (!latents_nchw || latent_h <= 0 || latent_w <= 0) { if (err) *err = "Invalid latent input."; return false; }
    const int32_t E = cfg_.embed_dim, P = cfg_.patch_size, Co = cfg_.out_channels, fh = latent_h * P, fw = latent_w * P, lhw = latent_h * latent_w;
    std::vector<float> z_denorm(static_cast<size_t>(E) * lhw, 0.0f), raw_chw;
    for (int32_t c = 0; c < E; ++c) for (int32_t i = 0; i < lhw; ++i)
        z_denorm[static_cast<size_t>(c) * lhw + i] = latents_nchw[static_cast<size_t>(c) * lhw + i] * cfg_.latents_std[c] + cfg_.latents_mean[c];
    if (!enable_tiling || !cfg_.tiling || (fh <= cfg_.tile_size && fw <= cfg_.tile_size)) {
        if (!decode_single_tile_cpu(z_denorm.data(), latent_h, latent_w, raw_chw, max_layers, err)) return false;
    } else {
        const auto yp = split_spatial_tiles_1d(fh, cfg_.tile_size, cfg_.tile_overlap_min, P), xp = split_spatial_tiles_1d(fw, cfg_.tile_size, cfg_.tile_overlap_min, P);
        std::vector<std::vector<std::vector<float>>> grid(yp.tile_len.size(), std::vector<std::vector<float>>(xp.tile_len.size()));
        for (size_t iy = 0; iy < yp.tile_len.size(); ++iy) for (size_t ix = 0; ix < xp.tile_len.size(); ++ix) {
            const int32_t y0 = yp.start_idx[iy] / P, x0 = xp.start_idx[ix] / P, tlh = yp.tile_len[iy] / P, tlw = xp.tile_len[ix] / P;
            std::vector<float> sub(static_cast<size_t>(E) * tlh * tlw);
            for (int32_t c = 0; c < E; ++c) for (int32_t y = 0; y < tlh; ++y) for (int32_t x = 0; x < tlw; ++x)
                sub[(static_cast<size_t>(c) * tlh + y) * tlw + x] = z_denorm[(static_cast<size_t>(c) * latent_h + (y0 + y)) * latent_w + (x0 + x)];
            if (!decode_single_tile_cpu(sub.data(), tlh, tlw, grid[iy][ix], max_layers, err)) return false;
        }
        raw_chw = stitch_decoded_tiles_2d_cpu(grid, Co, fh, fw, yp, xp);
    }
    const size_t hw = static_cast<size_t>(fh) * fw;
    out_chw_01.resize(static_cast<size_t>(Co) * hw);
    for (int32_t c = 0; c < Co; ++c) {
        const float st = (c < 3) ? kImagenetStd[c] : 1.0f, mn = (c < 3) ? kImagenetMean[c] : 0.0f;
        for (size_t i = 0; i < hw; ++i) out_chw_01[static_cast<size_t>(c) * hw + i] = std::clamp(raw_chw[static_cast<size_t>(c) * hw + i] * st + mn, 0.0f, 1.0f);
    }
    if (out_rgb24_hwc && Co >= 3) { out_rgb24_hwc->resize(hw * 3); finalize_chw_to_rgb24_cpu(out_chw_01.data(), out_rgb24_hwc->data(), fh, fw, false); }
    return true;
}

bool H3ImageVAE::encode_single_tile_moments_cpu(
    const float* norm_img_chw, int32_t tile_h, int32_t tile_w, std::vector<float>& out_moments_chw, std::string* err) const {
    if (enc_levels_.empty() || tile_h <= 0 || tile_w <= 0) { if (err) *err = "Encoder not initialized."; return false; }
    int32_t cc = cfg_.encoder_in_channels, ch = tile_h, cw = tile_w;
    std::vector<float> h = detail::causal_conv_t1_chw(std::vector<float>(norm_img_chw, norm_img_chw + static_cast<size_t>(cc) * ch * cw), ch, cw, enc_conv_in_);
    cc = enc_conv_in_.out_channels;
    for (const auto& lv : enc_levels_) {
        for (const auto& rb : lv.blocks) {
            auto r = detail::causal_conv_t1_chw(detail::groupnorm_silu_chw(h, cc, ch, cw, rb.norm1, cfg_.norm_eps), ch, cw, rb.conv1);
            r = detail::causal_conv_t1_chw(detail::groupnorm_silu_chw(r, rb.conv1.out_channels, ch, cw, rb.norm2, cfg_.norm_eps), ch, cw, rb.conv2);
            const auto sc = rb.has_nin_shortcut ? detail::causal_conv_t1_chw(h, ch, cw, rb.nin_shortcut) : h;
            h.resize(r.size()); for (size_t i = 0; i < r.size(); ++i) h[i] = sc[i] + r[i];
            cc = rb.conv2.out_channels;
        }
        if (lv.has_downsample) { h = detail::causal_conv_t1_chw(h, ch, cw, lv.downsample_conv); cc = lv.downsample_conv.out_channels; ch /= 2; cw /= 2; }
    }
    h = detail::causal_conv_t1_chw(detail::groupnorm_silu_chw(h, cc, ch, cw, enc_norm_out_, cfg_.norm_eps), ch, cw, enc_conv_out_);
    out_moments_chw = detail::causal_conv_t1_chw(h, ch, cw, quant_conv_);
    return true;
}

bool H3ImageVAE::encode_cpu(
    const float* image_chw, int32_t height, int32_t width, std::vector<float>& out_latents_nchw,
    bool input_in_zero_one, bool sample_posterior, const float* custom_noise_nchw, bool enable_tiling, std::string* err) const {
    const int32_t ratio = 1 << cfg_.encoder_num_downsamples;
    if (!image_chw || height <= 0 || width <= 0 || height % ratio != 0 || width % ratio != 0) { if (err) *err = "Invalid image shape."; return false; }
    const int32_t Cin = cfg_.encoder_in_channels, E = cfg_.embed_dim, lh = height / ratio, lw = width / ratio;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    std::vector<float> norm_in(static_cast<size_t>(Cin) * hw), moments;
    // Match ComfyUI vae.py::_normalize_pixels: map [-1, 1] -> [0, 1], then apply ImageNet (u01 - mean) / std.
    for (int32_t c = 0; c < Cin; ++c) {
        const float mean_c = (c < 3) ? kImagenetMean[static_cast<size_t>(c)] : 0.5f;
        const float std_c  = (c < 3) ? kImagenetStd[static_cast<size_t>(c)]  : 0.5f;
        for (size_t p = 0; p < hw; ++p) {
            const size_t idx = static_cast<size_t>(c) * hw + p;
            const float u01 = input_in_zero_one ? image_chw[idx] : (image_chw[idx] * 0.5f + 0.5f);
            norm_in[idx] = (u01 - mean_c) / std_c;
        }
    }
    if (!enable_tiling || !cfg_.tiling || (height <= cfg_.tile_size && width <= cfg_.tile_size)) {
        if (!encode_single_tile_moments_cpu(norm_in.data(), height, width, moments, err)) return false;
    } else {
        const auto yp = split_spatial_tiles_1d(height, cfg_.tile_size, cfg_.tile_overlap_min, ratio), xp = split_spatial_tiles_1d(width, cfg_.tile_size, cfg_.tile_overlap_min, ratio);
        TileAxisPlan lyp = yp, lxp = xp;
        for (auto* pl : {&lyp, &lxp}) { for (auto& v : pl->start_idx) v /= ratio; for (auto& v : pl->tile_len) v /= ratio; for (auto& v : pl->overlaps) v /= ratio; }
        std::vector<std::vector<std::vector<float>>> grid(yp.tile_len.size(), std::vector<std::vector<float>>(xp.tile_len.size()));
        for (size_t iy = 0; iy < yp.tile_len.size(); ++iy) for (size_t ix = 0; ix < xp.tile_len.size(); ++ix) {
            const int32_t y0 = yp.start_idx[iy], x0 = xp.start_idx[ix], th = yp.tile_len[iy], tw = xp.tile_len[ix];
            std::vector<float> sub(static_cast<size_t>(Cin) * th * tw);
            for (int32_t c = 0; c < Cin; ++c) for (int32_t y = 0; y < th; ++y) for (int32_t x = 0; x < tw; ++x)
                sub[(static_cast<size_t>(c) * th + y) * tw + x] = norm_in[(static_cast<size_t>(c) * height + (y0 + y)) * width + (x0 + x)];
            if (!encode_single_tile_moments_cpu(sub.data(), th, tw, grid[iy][ix], err)) return false;
        }
        moments = stitch_decoded_tiles_2d_cpu(grid, 2 * E, lh, lw, lyp, lxp);
    }
    const size_t lhw = static_cast<size_t>(lh) * lw;
    out_latents_nchw.resize(static_cast<size_t>(E) * lhw);
    std::mt19937_64 rng(kImageEncodeSeed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (int32_t c = 0; c < E; ++c) for (size_t i = 0; i < lhw; ++i) {
        const float mn = moments[static_cast<size_t>(c) * lhw + i], lv = std::clamp(moments[static_cast<size_t>(E + c) * lhw + i], -30.0f, 20.0f);
        const float z = mn + (sample_posterior ? std::exp(0.5f * lv) * (custom_noise_nchw ? custom_noise_nchw[static_cast<size_t>(c) * lhw + i] : ndist(rng)) : 0.0f);
        out_latents_nchw[static_cast<size_t>(c) * lhw + i] = (z - cfg_.latents_mean[c]) / cfg_.latents_std[c];
    }
    return true;
}
} // namespace r9700::image_vae
