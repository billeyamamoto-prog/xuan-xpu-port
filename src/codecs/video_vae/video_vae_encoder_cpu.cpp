#include "codecs/video_vae/video_vae_encoder_cpu.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace r9700::video_vae {
namespace {
constexpr std::array<float, 3> kImgMean = {0.485f, 0.456f, 0.406f}, kImgStd = {0.229f, 0.224f, 0.225f};
constexpr int32_t kTileSize = 256, kTileOverlapMin = 64;
inline bool fail(std::string* err, const std::string& msg) { if (err) *err = msg; return false; }

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13));
    }
    return std::bit_cast<float>(sign | (exp == 31u ? 0x7F800000u : ((exp + 112u) << 23)) | (mant << 13));
}

inline float read_elem_f32(const void* ptr, DType dt, size_t idx) noexcept {
    if (dt == DType::F32) return static_cast<const float*>(ptr)[idx];
    if (dt == DType::F16) return fp16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dt == DType::BF16) return std::bit_cast<float>(uint32_t(static_cast<const uint16_t*>(ptr)[idx]) << 16);
    return dt == DType::F64 ? float(static_cast<const double*>(ptr)[idx]) : 0.0f;
}

inline bool is_float_dtype(DType dt) noexcept { return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32 || dt == DType::F64; }
inline bool has_forbidden_quant(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    for (const char* tok : {"int4", "fp4", "nf4", "awq", "gptq"}) if (s.find(tok) != std::string::npos) return true;
    return false;
}
inline int32_t reflect_coord(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    return idx;
}

template <typename Fn>
void parallel_for_1d(int32_t total, int32_t num_threads, Fn&& fn) {
    const int32_t nt = std::clamp(num_threads, 1, std::max(1, std::min(12, total))), chunk = (total + nt - 1) / nt;
    if (nt <= 1) { fn(0, total); return; }
    std::vector<std::thread> pool;
    for (int32_t t = 1; t < nt; ++t) if (t * chunk < total) pool.emplace_back([&, b = t * chunk, e = std::min(total, (t + 1) * chunk)]() { fn(b, e); });
    fn(0, std::min(total, chunk));
    for (auto& th : pool) th.join();
}

bool parse_json_floats(const std::string& json, const std::string& key, std::vector<float>& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto lb = (kp == std::string::npos) ? std::string::npos : json.find('[', kp);
    const auto rb = (lb == std::string::npos) ? std::string::npos : json.find(']', lb);
    if (rb == std::string::npos) return false;
    out.clear();
    for (const char *cur = json.c_str() + lb + 1, *end = json.c_str() + rb; cur < end;) {
        while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        out.push_back(std::strtof(cur, &next));
        if (next == cur) return false;
        cur = next;
    }
    return !out.empty();
}

bool load_vec1d(const SafetensorsMmap& st, const std::string& key, std::vector<float>& out, std::string* err) {
    if (!st.has(key)) return fail(err, "missing tensor: " + key);
    const auto& e = st.at(key);
    if (e.shape.size() != 1 || e.shape[0] <= 0 || !is_float_dtype(e.dtype)) return fail(err, "bad 1D tensor: " + key);
    out.resize(size_t(e.shape[0]));
    for (size_t i = 0; i < out.size(); ++i) out[i] = read_elem_f32(e.host_ptr, e.dtype, i);
    return true;
}
} // namespace

bool group_norm_silu_f32(const float* input, const float* gamma, const float* beta, float* output,
                         int32_t channels, int32_t height, int32_t width, int32_t num_groups, float eps, bool apply_silu, int32_t num_threads) {
    if (!input || !output || channels <= 0 || height <= 0 || width <= 0 || num_groups <= 0 || channels % num_groups != 0 || !(eps >= 0.0f)) return false;
    const int32_t cpg = channels / num_groups;
    const size_t hw = size_t(height) * size_t(width);
    const double inv_n = 1.0 / double(size_t(cpg) * hw);
    parallel_for_1d(num_groups, num_threads, [&](int32_t g0, int32_t g1) {
        for (int32_t g = g0; g < g1; ++g) {
            const int32_t cb = g * cpg;
            double sum = 0.0, sq = 0.0;
            for (int32_t c = 0; c < cpg; ++c) {
                const float* sp = input + size_t(cb + c) * hw;
                for (size_t i = 0; i < hw; ++i) { const double v = sp[i]; sum += v; sq += v * v; }
            }
            const double mean = sum * inv_n;
            const float inv_std = float(1.0 / std::sqrt(std::max(0.0, sq * inv_n - mean * mean) + eps));
            for (int32_t c = 0; c < cpg; ++c) {
                const int32_t ch = cb + c;
                const float sc = (gamma ? gamma[ch] : 1.0f) * inv_std, sh = (beta ? beta[ch] : 0.0f) - float(mean) * sc;
                const float* sp = input + size_t(ch) * hw;
                float* dp = output + size_t(ch) * hw;
                for (size_t i = 0; i < hw; ++i) {
                    const float y = sp[i] * sc + sh;
                    dp[i] = apply_silu ? (y / (1.0f + std::exp(-y))) : y;
                }
            }
        }
    });
    return true;
}

bool causal_conv3d_single_frame_f32(const float* input, const float* weight, const float* bias, float* output,
                                    int32_t in_channels, int32_t out_channels, int32_t height, int32_t width, int32_t k_t, int32_t k_h, int32_t k_w,
                                    int32_t stride_h, int32_t stride_w, SpatialPad2D pad, int32_t num_threads) {
    if (!input || !weight || !output || in_channels <= 0 || out_channels <= 0 || height <= 0 || width <= 0 || k_t <= 0 || k_h <= 0 || k_w <= 0 || stride_h <= 0 || stride_w <= 0) return false;
    const int32_t ph = height + pad.top + pad.bottom, pw = width + pad.left + pad.right;
    if (ph < k_h || pw < k_w) return false;
    const int32_t out_h = (ph - k_h) / stride_h + 1, out_w = (pw - k_w) / stride_w + 1, out_hw = out_h * out_w, khw = k_h * k_w, K = in_channels * khw;
    const size_t in_hw = size_t(height) * size_t(width);
    std::vector<float> w_tap;
    const float* w_mat = weight;
    if (k_t > 1) {
        w_tap.resize(size_t(out_channels) * size_t(K));
        for (int32_t oc = 0; oc < out_channels; ++oc)
            for (int32_t ic = 0; ic < in_channels; ++ic)
                std::memcpy(&w_tap[(size_t(oc) * in_channels + ic) * khw], &weight[((size_t(oc) * in_channels + ic) * k_t + (k_t - 1)) * khw], khw * sizeof(float));
        w_mat = w_tap.data();
    }
    constexpr int32_t kTN = 32;
    const int32_t n_tiles = (out_hw + kTN - 1) / kTN;
    std::vector<float> col_all(size_t(n_tiles) * size_t(K) * kTN, 0.0f);
    parallel_for_1d(n_tiles, num_threads, [&](int32_t t0, int32_t t1) {
        for (int32_t ti = t0; ti < t1; ++ti) {
            const int32_t sb = ti * kTN, sc = std::min(kTN, out_hw - sb);
            int32_t iyb[kTN], ixb[kTN], ry[kTN], off[kTN];
            for (int32_t s = 0; s < sc; ++s) { iyb[s] = ((sb + s) / out_w) * stride_h - pad.top; ixb[s] = ((sb + s) % out_w) * stride_w - pad.left; }
            float* col = col_all.data() + size_t(ti) * size_t(K) * kTN;
            for (int32_t kh = 0; kh < k_h; ++kh) {
                for (int32_t s = 0; s < sc; ++s) ry[s] = reflect_coord(iyb[s] + kh, height) * width;
                for (int32_t kw = 0; kw < k_w; ++kw) {
                    for (int32_t s = 0; s < sc; ++s) off[s] = ry[s] + reflect_coord(ixb[s] + kw, width);
                    for (int32_t ic = 0; ic < in_channels; ++ic) {
                        const float* in_c = input + size_t(ic) * in_hw;
                        float* dst = col + size_t(ic * khw + kh * k_w + kw) * kTN;
                        for (int32_t s = 0; s < sc; ++s) dst[s] = in_c[off[s]];
                    }
                }
            }
        }
    });
    parallel_for_1d(out_channels, num_threads, [&](int32_t oc0, int32_t oc1) {
        for (int32_t oc = oc0; oc < oc1; ++oc) {
            const float *w0 = w_mat + size_t(oc) * K, b0 = bias ? bias[oc] : 0.0f;
            float* out0 = output + size_t(oc) * out_hw;
            for (int32_t ti = 0; ti < n_tiles; ++ti) {
                alignas(32) float acc[kTN];
                std::fill_n(acc, kTN, b0);
                const float* col = col_all.data() + size_t(ti) * size_t(K) * kTN;
                for (int32_t k = 0; k < K; ++k) {
                    const float wk = w0[k], *ck = col + size_t(k) * kTN;
                    for (int32_t s = 0; s < kTN; ++s) acc[s] += wk * ck[s];
                }
                std::memcpy(out0 + ti * kTN, acc, size_t(std::min(kTN, out_hw - ti * kTN)) * sizeof(float));
            }
        }
    });
    return true;
}

bool VideoVaeEncoderCpu::load(const std::string& safetensors_path, std::string* err) {
    loaded_ = false; schema_ = {}; levels_.clear();
    if (has_forbidden_quant(safetensors_path)) return fail(err, "forbidden quantization format (INT4/AWQ/GPTQ) rejected: " + safetensors_path);
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) return false;
    for (const auto& [mk, mv] : st.metadata()) if (has_forbidden_quant(mk) || has_forbidden_quant(mv)) return fail(err, "forbidden quant metadata");
    for (const auto& k : st.keys())
        if (has_forbidden_quant(k) || (k.ends_with(".comfy_quant") && has_forbidden_quant(st.read_utf8_tensor(k)))) return fail(err, "forbidden quant key: " + k);
    auto load_norm = [&](const std::string& pre, NormLayer& nl) {
        if (!load_vec1d(st, pre + ".weight", nl.weight, err) || !load_vec1d(st, pre + ".bias", nl.bias, err)) return false;
        return nl.weight.size() == nl.bias.size() && (nl.channels = int32_t(nl.weight.size())) % 32 == 0 ? true : fail(err, "bad norm: " + pre);
    };
    auto load_conv = [&](const std::string& pre, int32_t sh, int32_t sw, SpatialPad2D pad, bool sym, ConvLayer& cl) {
        if (!st.has(pre + ".weight")) return fail(err, "missing conv: " + pre);
        const auto& we = st.at(pre + ".weight");
        if (we.shape.size() != 5 || !is_float_dtype(we.dtype)) return fail(err, "bad 5D conv: " + pre);
        cl.out_ch = int32_t(we.shape[0]); cl.in_ch = int32_t(we.shape[1]); cl.k_t = int32_t(we.shape[2]); cl.k_h = int32_t(we.shape[3]); cl.k_w = int32_t(we.shape[4]);
        cl.stride_h = sh; cl.stride_w = sw; cl.pad = sym ? SpatialPad2D{cl.k_w / 2, cl.k_w / 2, cl.k_h / 2, cl.k_h / 2} : pad;
        const size_t khw = size_t(cl.k_h) * size_t(cl.k_w);
        cl.weight_last_tap.resize(size_t(cl.out_ch) * size_t(cl.in_ch) * khw);
        for (int32_t oc = 0; oc < cl.out_ch; ++oc)
            for (int32_t ic = 0; ic < cl.in_ch; ++ic)
                for (size_t i = 0, sb = ((size_t(oc) * cl.in_ch + ic) * cl.k_t + (cl.k_t - 1)) * khw, db = (size_t(oc) * cl.in_ch + ic) * khw; i < khw; ++i)
                    cl.weight_last_tap[db + i] = read_elem_f32(we.host_ptr, we.dtype, sb + i);
        if (!st.has(pre + ".bias")) { cl.bias.assign(size_t(cl.out_ch), 0.0f); return true; }
        return load_vec1d(st, pre + ".bias", cl.bias, err) && int32_t(cl.bias.size()) == cl.out_ch ? true : fail(err, "bad bias: " + pre);
    };
    if (!load_conv("encoder.conv_in", 1, 1, {}, true, conv_in_)) return false;
    schema_.in_channels = conv_in_.in_ch; schema_.base_channels = conv_in_.out_ch;
    auto max_idx = [&](const std::string& pfx) {
        int32_t mx = -1;
        for (const auto& k : st.keys()) {
            if (!k.starts_with(pfx)) continue;
            char* ep = nullptr;
            const long v = std::strtol(k.c_str() + pfx.size(), &ep, 10);
            if (ep != k.c_str() + pfx.size() && *ep == '.' && v >= 0) mx = std::max(mx, int32_t(v));
        }
        return mx;
    };
    if ((schema_.num_levels = max_idx("encoder.down.") + 1) <= 0) return fail(err, "no encoder.down.<lvl> tensors");
    levels_.resize(size_t(schema_.num_levels));
    for (int32_t lv = 0; lv < schema_.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = max_idx(lpre + "block.");
        if (max_blk < 0) return fail(err, "empty level: " + lpre);
        auto& dl = levels_[size_t(lv)];
        dl.blocks.resize(size_t(max_blk + 1));
        for (int32_t bi = 0; bi <= max_blk; ++bi, ++schema_.total_res_blocks) {
            const std::string bp = lpre + "block." + std::to_string(bi);
            auto& rb = dl.blocks[size_t(bi)];
            if ((rb.has_nin_shortcut = st.has(bp + ".nin_shortcut.weight")) && !load_conv(bp + ".nin_shortcut", 1, 1, {}, false, rb.nin_shortcut)) return false;
            if (st.has(bp + ".conv1.weight")) {
                if (!load_norm(bp + ".norm1", rb.norm1) || !load_conv(bp + ".conv1", 1, 1, {}, true, rb.conv1) ||
                    !load_norm(bp + ".norm2", rb.norm2) || !load_conv(bp + ".conv2", 1, 1, {}, true, rb.conv2)) return false;
            } else rb.is_shortcut_only = true;
        }
        if ((dl.has_downsample = st.has(lpre + "downsample.conv.weight"))) {
            if (!load_conv(lpre + "downsample.conv", 2, 2, SpatialPad2D{0, 1, 0, 1}, false, dl.downsample)) return false;
            ++schema_.num_downsamples; schema_.spatial_downsample_factor *= 2;
        }
    }
    if (!load_norm("encoder.norm_out", norm_out_) || !load_conv("encoder.conv_out", 1, 1, {}, true, conv_out_)) return false;
    schema_.out_channels = conv_out_.out_ch;
    if ((schema_.has_quant_conv = st.has("quant_conv.weight")) && !load_conv("quant_conv", 1, 1, {}, false, quant_conv_)) return false;
    const int32_t m_ch = schema_.has_quant_conv ? quant_conv_.out_ch : conv_out_.out_ch;
    if (m_ch <= 0 || m_ch % 2 != 0) return fail(err, "invalid moments channels");
    schema_.z_channels = m_ch / 2;
    if (st.has("latents_mean") && st.has("latents_std")) {
        if (!load_vec1d(st, "latents_mean", schema_.latents_mean, err) || !load_vec1d(st, "latents_std", schema_.latents_std, err)) return false;
    } else {
        for (const auto& [mk, mv] : st.metadata())
            if (parse_json_floats(mv, "latents_mean", schema_.latents_mean) && parse_json_floats(mv, "latents_std", schema_.latents_std)) break;
    }
    return (int32_t(schema_.latents_mean.size()) == schema_.z_channels && int32_t(schema_.latents_std.size()) == schema_.z_channels)
               ? (loaded_ = true) : fail(err, "latents_mean/std size mismatch");
}

bool VideoVaeEncoderCpu::encode_tile_moments(const float* norm_rgb, int32_t h, int32_t w, int32_t threads, std::vector<float>& out) const {
    auto run_conv = [&](const ConvLayer& cl, const float* in, int32_t& ch, int32_t& ch_h, int32_t& ch_w, std::vector<float>& dst) {
        const int32_t nh = (ch_h + cl.pad.top + cl.pad.bottom - cl.k_h) / cl.stride_h + 1, nw = (ch_w + cl.pad.left + cl.pad.right - cl.k_w) / cl.stride_w + 1;
        dst.resize(size_t(cl.out_ch) * nh * nw);
        const bool ok = causal_conv3d_single_frame_f32(in, cl.weight_last_tap.data(), cl.bias.data(), dst.data(), cl.in_ch, cl.out_ch, ch_h, ch_w, 1, cl.k_h, cl.k_w, cl.stride_h, cl.stride_w, cl.pad, threads);
        ch = cl.out_ch; ch_h = nh; ch_w = nw; return ok;
    };
    int32_t ch = schema_.in_channels, cur_h = h, cur_w = w;
    std::vector<float> cur, t1, t2, sc;
    if (!run_conv(conv_in_, norm_rgb, ch, cur_h, cur_w, cur)) return false;
    for (const auto& dl : levels_) {
        for (const auto& rb : dl.blocks) {
            if (rb.is_shortcut_only) {
                if (rb.has_nin_shortcut && (!run_conv(rb.nin_shortcut, cur.data(), ch, cur_h, cur_w, t1) || (cur.swap(t1), false))) return false;
                continue;
            }
            t1.resize(cur.size());
            int32_t c1 = ch, h1 = cur_h, w1 = cur_w, sc_c = ch, sc_h = cur_h, sc_w = cur_w;
            if (!group_norm_silu_f32(cur.data(), rb.norm1.weight.data(), rb.norm1.bias.data(), t1.data(), ch, cur_h, cur_w, 32, 1e-6f, true, threads) ||
                !run_conv(rb.conv1, t1.data(), c1, h1, w1, t2) || (rb.has_nin_shortcut && !run_conv(rb.nin_shortcut, cur.data(), sc_c, sc_h, sc_w, sc)) ||
                !group_norm_silu_f32(t2.data(), rb.norm2.weight.data(), rb.norm2.bias.data(), t2.data(), c1, h1, w1, 32, 1e-6f, true, threads) ||
                !run_conv(rb.conv2, t2.data(), c1, h1, w1, t1)) return false;
            const float* scp = rb.has_nin_shortcut ? sc.data() : cur.data();
            for (size_t i = 0; i < t1.size(); ++i) t1[i] += scp[i];
            cur.swap(t1); ch = c1; cur_h = h1; cur_w = w1;
        }
        if (dl.has_downsample && (!run_conv(dl.downsample, cur.data(), ch, cur_h, cur_w, t1) || (cur.swap(t1), false))) return false;
    }
    if (!group_norm_silu_f32(cur.data(), norm_out_.weight.data(), norm_out_.bias.data(), cur.data(), ch, cur_h, cur_w, 32, 1e-6f, true, threads) ||
        !run_conv(conv_out_, cur.data(), ch, cur_h, cur_w, out)) return false;
    return !schema_.has_quant_conv || (run_conv(quant_conv_, out.data(), ch, cur_h, cur_w, t1) && (out.swap(t1), true));
}

bool VideoVaeEncoderCpu::encode_single_frame_f32(const float* rgb_nchw_neg1_1, int32_t height, int32_t width,
                                                 std::vector<float>& out_latent_ncthw, int32_t& out_c, int32_t& out_h, int32_t& out_w,
                                                 int32_t max_threads, std::string* err) const {
    if (!loaded_ || !rgb_nchw_neg1_1) return fail(err, !loaded_ ? "encoder not loaded" : "null input");
    const int32_t ratio = schema_.spatial_downsample_factor;
    if (height <= 0 || width <= 0 || height % ratio != 0 || width % ratio != 0 || schema_.in_channels != 3) return fail(err, "invalid spatial dimensions or channel count");
    const int32_t threads = std::clamp(max_threads, 1, 12), m_ch = schema_.has_quant_conv ? quant_conv_.out_ch : schema_.out_channels, lh = height / ratio, lw = width / ratio;
    const size_t hw = size_t(height) * size_t(width);
    std::vector<float> norm_rgb(3 * hw), moments;
    for (int32_t c = 0; c < 3; ++c)
        for (size_t i = 0; i < hw; ++i) {
            const float v = rgb_nchw_neg1_1[size_t(c) * hw + i];
            if (!std::isfinite(v)) return fail(err, "input contains NaN or Inf");
            norm_rgb[size_t(c) * hw + i] = ((v + 1.0f) * 0.5f - kImgMean[c]) / kImgStd[c];
        }
    auto split_tiles = [&](int32_t len, std::vector<int32_t>& st_idx, std::vector<int32_t>& lens, std::vector<int32_t>& ovs) {
        if (len <= kTileSize) { st_idx = {0}; lens = {len}; ovs.clear(); return; }
        for (int32_t n = (len + kTileSize - 1) / kTileSize;; ++n) {
            ovs.assign(size_t(n - 1), kTileOverlapMin);
            const int32_t rem = kTileSize * n - (n - 1) * kTileOverlapMin - len;
            if (rem < 0) continue;
            for (int32_t i = 0; i < rem / ratio; ++i) ovs[size_t(i % (n - 1))] += ratio;
            lens.assign(size_t(n), kTileSize); st_idx.assign(1, 0);
            for (int32_t i = 0; i < n - 1; ++i) st_idx.push_back(st_idx.back() + kTileSize - ovs[size_t(i)]);
            return;
        }
    };
    std::vector<int32_t> ys, yl, yo, xs, xl, xo;
    split_tiles(height, ys, yl, yo); split_tiles(width, xs, xl, xo);
    if (ys.size() == 1 && xs.size() == 1) {
        if (!encode_tile_moments(norm_rgb.data(), height, width, threads, moments)) return fail(err, "encode_tile_moments failed");
    } else {
        const size_t ny = ys.size(), nx = xs.size();
        std::vector<std::vector<float>> tiles(ny * nx);
        for (size_t iy = 0; iy < ny; ++iy)
            for (size_t ix = 0; ix < nx; ++ix) {
                std::vector<float> crop(size_t(3) * yl[iy] * xl[ix]);
                for (int32_t c = 0; c < 3; ++c)
                    for (int32_t r = 0; r < yl[iy]; ++r)
                        std::memcpy(&crop[(size_t(c) * yl[iy] + r) * xl[ix]], &norm_rgb[(size_t(c) * height + ys[iy] + r) * width + xs[ix]], xl[ix] * sizeof(float));
                if (!encode_tile_moments(crop.data(), yl[iy], xl[ix], threads, tiles[iy * nx + ix])) return fail(err, "tile encode failed");
            }
        moments.assign(size_t(m_ch) * lh * lw, 0.0f);
        for (size_t iy = 0; iy < ny; ++iy) {
            const int32_t ty0 = ys[iy] / ratio, th = yl[iy] / ratio, o_top = iy > 0 ? yo[iy - 1] / ratio : 0, o_bot = iy + 1 < ny ? yo[iy] / ratio : 0;
            for (size_t ix = 0; ix < nx; ++ix) {
                const int32_t tx0 = xs[ix] / ratio, tw = xl[ix] / ratio, o_left = ix > 0 ? xo[ix - 1] / ratio : 0, o_right = ix + 1 < nx ? xo[ix] / ratio : 0;
                std::vector<float> cur = tiles[iy * nx + ix];
                for (int32_t c = 0; iy > 0 && c < m_ch; ++c)
                    for (int32_t r = 0, pth = yl[iy - 1] / ratio; r < o_top; ++r)
                        for (int32_t col = 0; col < tw; ++col)
                            cur[(c * th + r) * tw + col] = tiles[(iy - 1) * nx + ix][(c * pth + pth - o_top + r) * tw + col] * (1.0f - float(r) / o_top) + cur[(c * th + r) * tw + col] * (float(r) / o_top);
                for (int32_t c = 0; ix > 0 && c < m_ch; ++c)
                    for (int32_t r = 0, ptw = xl[ix - 1] / ratio; r < th; ++r)
                        for (int32_t col = 0; col < o_left; ++col)
                            cur[(c * th + r) * tw + col] = tiles[iy * nx + ix - 1][(c * th + r) * ptw + ptw - o_left + col] * (1.0f - float(col) / o_left) + cur[(c * th + r) * tw + col] * (float(col) / o_left);
                for (int32_t c = 0; c < m_ch; ++c)
                    for (int32_t r = 0; r < th - o_bot; ++r)
                        std::memcpy(&moments[(size_t(c) * lh + ty0 + r) * lw + tx0], &cur[(c * th + r) * tw], (tw - o_right) * sizeof(float));
            }
        }
    }
    out_c = schema_.z_channels; out_h = lh; out_w = lw;
    const size_t lhw = size_t(lh) * size_t(lw);
    out_latent_ncthw.resize(size_t(out_c) * lhw);
    for (int32_t c = 0; c < out_c; ++c) {
        const float m = schema_.latents_mean[size_t(c)], inv_s = 1.0f / schema_.latents_std[size_t(c)];
        for (size_t i = 0; i < lhw; ++i)
            if (!std::isfinite(out_latent_ncthw[size_t(c) * lhw + i] = (moments[size_t(c) * lhw + i] - m) * inv_s))
                return fail(err, "non-finite latent output");
    }
    return true;
}

} // namespace r9700::video_vae
