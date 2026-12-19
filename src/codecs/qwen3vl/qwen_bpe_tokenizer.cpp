#include "codecs/qwen3vl/qwen_bpe_tokenizer.hpp"
#include "codecs/qwen3vl/qwen_bpe_ucd.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace r9700::codecs::qwen3vl {

namespace {

// Python 3 round() uses round-half-to-even
inline int64_t py_round_even(double x) {
    const double fl = std::floor(x);
    const double diff = x - fl;
    if (diff < 0.5) return static_cast<int64_t>(fl);
    if (diff > 0.5) return static_cast<int64_t>(fl) + 1;
    const int64_t i = static_cast<int64_t>(fl);
    return (i % 2 == 0) ? i : (i + 1);
}

// Resize [T, H, W, C] (using first 3 channels) -> [T, 3, out_h, out_w] via bilinear (align_corners=false),
// then normalize (v - 0.5f) / 0.5f.
std::vector<float> bilinear_resize_and_norm_tchw(
    const float* src_thwc,
    int32_t t_frames,
    int32_t in_h,
    int32_t in_w,
    int32_t in_c,
    int32_t out_h,
    int32_t out_w) {
    std::vector<float> dst(static_cast<size_t>(t_frames) * 3u * static_cast<size_t>(out_h) * static_cast<size_t>(out_w), 0.0f);

    struct InterpTap {
        int32_t i0;
        int32_t i1;
        float w0;
        float w1;
    };
    std::vector<InterpTap> y_taps(static_cast<size_t>(out_h));
    std::vector<InterpTap> x_taps(static_cast<size_t>(out_w));

    const double scale_h = static_cast<double>(in_h) / static_cast<double>(out_h);
    const double scale_w = static_cast<double>(in_w) / static_cast<double>(out_w);

    for (int32_t oh = 0; oh < out_h; ++oh) {
        double fy = (in_h == out_h) ? static_cast<double>(oh) : (scale_h * (static_cast<double>(oh) + 0.5) - 0.5);
        if (fy < 0.0) fy = 0.0;
        const int32_t iy0 = std::min(static_cast<int32_t>(std::floor(fy)), in_h - 1);
        const int32_t iy1 = std::min(iy0 + 1, in_h - 1);
        const float wy1 = static_cast<float>(fy - static_cast<double>(iy0));
        y_taps[static_cast<size_t>(oh)] = {iy0, iy1, 1.0f - wy1, wy1};
    }
    for (int32_t ow = 0; ow < out_w; ++ow) {
        double fx = (in_w == out_w) ? static_cast<double>(ow) : (scale_w * (static_cast<double>(ow) + 0.5) - 0.5);
        if (fx < 0.0) fx = 0.0;
        const int32_t ix0 = std::min(static_cast<int32_t>(std::floor(fx)), in_w - 1);
        const int32_t ix1 = std::min(ix0 + 1, in_w - 1);
        const float wx1 = static_cast<float>(fx - static_cast<double>(ix0));
        x_taps[static_cast<size_t>(ow)] = {ix0, ix1, 1.0f - wx1, wx1};
    }

    const size_t in_frame_stride = static_cast<size_t>(in_h) * static_cast<size_t>(in_w) * static_cast<size_t>(in_c);
    const size_t out_plane_stride = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);

    for (int32_t tf = 0; tf < t_frames; ++tf) {
        const float* frame_ptr = src_thwc + static_cast<size_t>(tf) * in_frame_stride;
        float* out_frame = dst.data() + static_cast<size_t>(tf) * 3u * out_plane_stride;
        for (int32_t oh = 0; oh < out_h; ++oh) {
            const auto& yt = y_taps[static_cast<size_t>(oh)];
            const float* row0 = frame_ptr + static_cast<size_t>(yt.i0) * static_cast<size_t>(in_w) * static_cast<size_t>(in_c);
            const float* row1 = frame_ptr + static_cast<size_t>(yt.i1) * static_cast<size_t>(in_w) * static_cast<size_t>(in_c);
            for (int32_t ow = 0; ow < out_w; ++ow) {
                const auto& xt = x_taps[static_cast<size_t>(ow)];
                const float* p00 = row0 + static_cast<size_t>(xt.i0) * static_cast<size_t>(in_c);
                const float* p01 = row0 + static_cast<size_t>(xt.i1) * static_cast<size_t>(in_c);
                const float* p10 = row1 + static_cast<size_t>(xt.i0) * static_cast<size_t>(in_c);
                const float* p11 = row1 + static_cast<size_t>(xt.i1) * static_cast<size_t>(in_c);
                for (int32_t c = 0; c < 3; ++c) {
                    const float v0 = xt.w0 * p00[c] + xt.w1 * p01[c];
                    const float v1 = xt.w0 * p10[c] + xt.w1 * p11[c];
                    const float val = yt.w0 * v0 + yt.w1 * v1;
                    out_frame[static_cast<size_t>(c) * out_plane_stride +
                              static_cast<size_t>(oh) * static_cast<size_t>(out_w) +
                              static_cast<size_t>(ow)] = (val - 0.5f) / 0.5f;
                }
            }
        }
    }
    return dst;
}

// Patchify [T, 3, H, W] -> [grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]
// Exact Qwen2-VL / Qwen3-VL permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
QwenVisionPatchOutput patchify_tchw(
    const std::vector<float>& tchw,
    int32_t total_t,
    int32_t h_bar,
    int32_t w_bar,
    int32_t patch_size,
    int32_t temporal_patch_size,
    int32_t merge_size) {
    QwenVisionPatchOutput out;
    out.resized_h = h_bar;
    out.resized_w = w_bar;
    out.grid_t = total_t / temporal_patch_size;
    out.grid_h = h_bar / patch_size;
    out.grid_w = w_bar / patch_size;
    out.merged_tokens = (out.grid_t * out.grid_h * out.grid_w) / (merge_size * merge_size);

    const int32_t gh_m = out.grid_h / merge_size;
    const int32_t gw_m = out.grid_w / merge_size;
    const size_t patch_dim = 3u * static_cast<size_t>(temporal_patch_size) *
                             static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size);
    out.flatten_patches.resize(static_cast<size_t>(out.grid_t * out.grid_h * out.grid_w) * patch_dim);

    const size_t plane_stride = static_cast<size_t>(h_bar) * static_cast<size_t>(w_bar);
    size_t dst_idx = 0;
    for (int32_t gt = 0; gt < out.grid_t; ++gt) {
        for (int32_t hb = 0; hb < gh_m; ++hb) {
            for (int32_t wb = 0; wb < gw_m; ++wb) {
                for (int32_t mh = 0; mh < merge_size; ++mh) {
                    for (int32_t mw = 0; mw < merge_size; ++mw) {
                        for (int32_t c = 0; c < 3; ++c) {
                            for (int32_t tp = 0; tp < temporal_patch_size; ++tp) {
                                const int32_t t_idx = gt * temporal_patch_size + tp;
                                const float* c_ptr = tchw.data() +
                                    (static_cast<size_t>(t_idx) * 3u + static_cast<size_t>(c)) * plane_stride;
                                for (int32_t ph = 0; ph < patch_size; ++ph) {
                                    const int32_t y = (hb * merge_size + mh) * patch_size + ph;
                                    const int32_t x0 = (wb * merge_size + mw) * patch_size;
                                    const float* row = c_ptr + static_cast<size_t>(y) * static_cast<size_t>(w_bar) +
                                                       static_cast<size_t>(x0);
                                    for (int32_t pw = 0; pw < patch_size; ++pw) {
                                        out.flatten_patches[dst_idx++] = row[pw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

} // namespace

std::pair<int32_t, int32_t> smart_resize(
    int32_t height,
    int32_t width,
    int32_t factor,
    int64_t min_pixels,
    int64_t max_pixels) {
    int64_t h_bar = py_round_even(static_cast<double>(height) / static_cast<double>(factor)) * factor;
    int64_t w_bar = py_round_even(static_cast<double>(width) / static_cast<double>(factor)) * factor;
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                                      static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / static_cast<double>(factor))) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / static_cast<double>(factor))) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / static_cast<double>(factor))) * factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / static_cast<double>(factor))) * factor;
    }
    return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

QwenVisionPatchOutput preprocess_qwen3vl_image(
    const float* rgb_hwc,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t patch_size,
    int32_t temporal_patch_size,
    int32_t merge_size,
    int64_t min_pixels,
    int64_t max_pixels) {
    if (!rgb_hwc || height <= 0 || width <= 0 || channels < 3) {
        return {};
    }
    const auto [h_bar, w_bar] = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels);
    std::vector<float> single_chw = bilinear_resize_and_norm_tchw(rgb_hwc, 1, height, width, channels, h_bar, w_bar);
    std::vector<float> tchw(static_cast<size_t>(temporal_patch_size) * single_chw.size());
    for (int32_t t = 0; t < temporal_patch_size; ++t) {
        std::memcpy(tchw.data() + static_cast<size_t>(t) * single_chw.size(),
                    single_chw.data(),
                    single_chw.size() * sizeof(float));
    }
    return patchify_tchw(tchw, temporal_patch_size, h_bar, w_bar, patch_size, temporal_patch_size, merge_size);
}

QwenVisionPatchOutput preprocess_qwen3vl_video_block(
    const float* frames_thwc,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t patch_size,
    int32_t temporal_patch_size,
    int32_t merge_size,
    int64_t min_pixels,
    int64_t max_pixels) {
    if (!frames_thwc || num_frames <= 0 || height <= 0 || width <= 0 || channels < 3) {
        return {};
    }
    const auto [h_bar, w_bar] = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels);
    std::vector<float> resized = bilinear_resize_and_norm_tchw(frames_thwc, num_frames, height, width, channels, h_bar, w_bar);
    const int32_t rem = num_frames % temporal_patch_size;
    if (rem != 0) {
        const int32_t pad = temporal_patch_size - rem;
        const size_t frame_elems = 3u * static_cast<size_t>(h_bar) * static_cast<size_t>(w_bar);
        const size_t old_size = resized.size();
        resized.resize(old_size + static_cast<size_t>(pad) * frame_elems);
        const float* last_frame = resized.data() + old_size - frame_elems;
        for (int32_t p = 0; p < pad; ++p) {
            std::memcpy(resized.data() + old_size + static_cast<size_t>(p) * frame_elems,
                        last_frame,
                        frame_elems * sizeof(float));
        }
        num_frames += pad;
    }
    return patchify_tchw(resized, num_frames, h_bar, w_bar, patch_size, temporal_patch_size, merge_size);
}

std::vector<int32_t> build_minimax_token_tags(
    int32_t seq_len,
    const std::vector<H3VisionSpanInfo>& vision_spans) {
    if (seq_len <= 0) return {};
    std::vector<int32_t> tags(static_cast<size_t>(seq_len), 1);
    for (const auto& sp : vision_spans) {
        const int32_t lo = std::max<int32_t>(0, sp.embed_start - 1);
        const int32_t hi = std::min<int32_t>(seq_len, sp.embed_start + sp.embed_size + 1);
        for (int32_t i = lo; i < hi; ++i) {
            tags[static_cast<size_t>(i)] = 0;
        }
    }
    return tags;
}

std::vector<int64_t> build_qwen3vl_mrope_position_ids(
    int32_t seq_len,
    const std::vector<H3VisionSpanInfo>& vision_spans,
    int32_t spatial_merge_size) {
    if (seq_len <= 0 || vision_spans.empty()) {
        return {};
    }
    std::vector<int64_t> pos(3u * static_cast<size_t>(seq_len), 0);
    int64_t* p0 = pos.data();
    int64_t* p1 = pos.data() + seq_len;
    int64_t* p2 = pos.data() + 2 * seq_len;

    bool initialized = false;
    int64_t offset = 0;
    for (const auto& sp : vision_spans) {
        const int32_t start = sp.embed_start;
        const int32_t size = sp.embed_size;
        const int32_t end = start + size;
        if (!initialized) {
            for (int32_t i = 0; i < start; ++i) {
                p0[i] = i;
                p1[i] = i;
                p2[i] = i;
            }
            initialized = true;
        }
        const int32_t g_max = std::max({sp.patch_data.grid_t, sp.patch_data.grid_h, sp.patch_data.grid_w});
        const int64_t len_max = g_max / spatial_merge_size;
        const int64_t start_next = len_max + start;
        for (int32_t i = end; i < seq_len; ++i) {
            const int64_t v = start_next + offset + (i - end);
            p0[i] = v;
            p1[i] = v;
            p2[i] = v;
        }
        for (int32_t i = start; i < end; ++i) {
            p0[i] = start + offset;
        }
        const int32_t max_h = std::max<int32_t>(1, sp.patch_data.grid_h / spatial_merge_size);
        const int32_t max_w = std::max<int32_t>(1, sp.patch_data.grid_w / spatial_merge_size);
        const int32_t h_rep = static_cast<int32_t>(std::ceil(static_cast<double>(size) / static_cast<double>(max_h)));
        for (int32_t idx = 0; idx < size; ++idx) {
            p1[start + idx] = start + offset + (idx / h_rep);
            p2[start + idx] = start + offset + (idx % max_w);
        }
        offset += len_max - size;
    }
    return pos;
}

namespace {

struct MiniJson {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < len && s[pos] == c) { ++pos; return true; }
        return false;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > len) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex_val(s[pos + i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        pos += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos >= len) return false;
            const char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(u1)) return false;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu && pos + 2 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                        pos += 2;
                        uint32_t u2 = 0;
                        if (!parse_hex4(u2)) return false;
                        if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            u1 = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        }
                    }
                    ucd::encode_utf8_one(u1, out);
                    break;
                }
                default: out.push_back(esc); break;
            }
        }
        return false;
    }

    bool parse_int32(int32_t& out) {
        skip_ws();
        if (pos >= len) return false;
        char* end_ptr = nullptr;
        const long v = std::strtol(s + pos, &end_ptr, 10);
        if (end_ptr == s + pos) return false;
        pos = static_cast<size_t>(end_ptr - s);
        out = static_cast<int32_t>(v);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { pos += 4; out = true; return true; }
        if (pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { pos += 5; out = false; return true; }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= len) return false;
        if (s[pos] == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (s[pos] == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s[pos] == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
            ++pos;
        }
        return true;
    }
};

bool read_whole_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(out.data(), sz));
}

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
}

inline bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

// Exact Qwen2 PRETOKENIZE_REGEX:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void qwen2_pretokenize_utf8(const std::string& piece, std::vector<std::string>& out_words) {
    struct CpSpan {
        uint32_t cp;
        size_t byte_off;
    };
    std::vector<CpSpan> cps;
    cps.reserve(piece.size());
    size_t p = 0;
    while (p < piece.size()) {
        const size_t start_off = p;
        const uint32_t cp = ucd::decode_utf8_one(piece.data(), piece.size(), p);
        cps.push_back({cp, start_off});
    }
    cps.push_back({0u, piece.size()}); // sentinel

    const size_t n = cps.size() - 1;
    size_t i = 0;
    while (i < n) {
        const uint32_t c = cps[i].cp;
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && i + 1 < n) {
            const uint32_t c1 = ascii_lower(cps[i + 1].cp);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out_words.emplace_back(piece.data() + cps[i].byte_off, cps[i + 2].byte_off - cps[i].byte_off);
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                const uint32_t c2 = ascii_lower(cps[i + 2].cp);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out_words.emplace_back(piece.data() + cps[i].byte_off, cps[i + 3].byte_off - cps[i].byte_off);
                    i += 3;
                    continue;
                }
            }
        }
        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (ucd::is_unicode_letter(c)) {
            size_t j = i + 1;
            while (j < n && ucd::is_unicode_letter(cps[j].cp)) ++j;
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[j].byte_off - cps[i].byte_off);
            i = j;
            continue;
        }
        if (!is_crlf(c) && !ucd::is_unicode_number(c) && i + 1 < n && ucd::is_unicode_letter(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && ucd::is_unicode_letter(cps[j].cp)) ++j;
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[j].byte_off - cps[i].byte_off);
            i = j;
            continue;
        }
        // Branch 3: \p{N}
        if (ucd::is_unicode_number(c)) {
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[i + 1].byte_off - cps[i].byte_off);
            ++i;
            continue;
        }
        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        auto is_other = [](uint32_t ch) {
            return !ucd::is_unicode_whitespace(ch) && !ucd::is_unicode_letter(ch) && !ucd::is_unicode_number(ch);
        };
        if ((c == ' ' && i + 1 < n && is_other(cps[i + 1].cp)) || is_other(c)) {
            size_t j = (c == ' ') ? (i + 2) : (i + 1);
            while (j < n && is_other(cps[j].cp)) ++j;
            while (j < n && is_crlf(cps[j].cp)) ++j;
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[j].byte_off - cps[i].byte_off);
            i = j;
            continue;
        }
        // Branches 5, 6, 7: whitespace run (\s*[\r\n]+ | \s+(?!\S) | \s+)
        size_t ws_end = i + 1;
        while (ws_end < n && ucd::is_unicode_whitespace(cps[ws_end].cp)) ++ws_end;
        ssize_t last_crlf = -1;
        for (size_t k = i; k < ws_end; ++k) {
            if (is_crlf(cps[k].cp)) last_crlf = static_cast<ssize_t>(k);
        }
        if (last_crlf >= 0) {
            const size_t next_i = static_cast<size_t>(last_crlf) + 1;
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[next_i].byte_off - cps[i].byte_off);
            i = next_i;
        } else if (ws_end == n) {
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[ws_end].byte_off - cps[i].byte_off);
            i = ws_end;
        } else if (ws_end - i >= 2) {
            const size_t next_i = ws_end - 1;
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[next_i].byte_off - cps[i].byte_off);
            i = next_i;
        } else {
            out_words.emplace_back(piece.data() + cps[i].byte_off, cps[i + 1].byte_off - cps[i].byte_off);
            ++i;
        }
    }
}

} // namespace

bool QwenBPETokenizer::load(
    const std::string& tokenizer_dir,
    bool register_minimax_extra_tokens,
    std::string* err) {
    loaded_ = false;
    vocab_.clear();
    added_encoder_.clear();
    added_tokens_sorted_.clear();
    bpe_ranks_.clear();
    {
        std::unique_lock<std::shared_mutex> wlk(bpe_cache_mu_);
        bpe_cache_.clear();
    }

    // 1. GPT-2 / Qwen2 bytes_to_unicode mapping
    auto is_direct_byte = [](uint32_t b) {
        return (b >= 0x21u && b <= 0x7Eu) ||
               (b >= 0xA1u && b <= 0xACu) ||
               (b >= 0xAEu && b <= 0xFFu);
    };
    uint32_t extra_idx = 0;
    for (uint32_t b = 0; b < 256u; ++b) {
        byte_encoder_[b].clear();
        const uint32_t cp = is_direct_byte(b) ? b : (256u + extra_idx++);
        ucd::encode_utf8_one(cp, byte_encoder_[b]);
    }

    // 2. Load vocab.json
    std::string vocab_raw;
    if (!read_whole_file(tokenizer_dir + "/vocab.json", vocab_raw)) {
        if (err) *err = "Failed to read vocab.json from " + tokenizer_dir;
        return false;
    }
    vocab_.reserve(155000);
    {
        MiniJson jp{vocab_raw.data(), vocab_raw.size(), 0};
        if (!jp.consume('{')) {
            if (err) *err = "Invalid JSON root in vocab.json";
            return false;
        }
        if (!jp.consume('}')) {
            while (true) {
                std::string tok;
                int32_t id = -1;
                if (!jp.parse_string(tok) || !jp.consume(':') || !jp.parse_int32(id)) {
                    if (err) *err = "Malformed entry in vocab.json";
                    return false;
                }
                vocab_.emplace(std::move(tok), id);
                if (jp.consume('}')) break;
                if (!jp.consume(',')) {
                    if (err) *err = "Expected ',' or '}' in vocab.json";
                    return false;
                }
            }
        }
    }

    // 3. Load merges.txt
    std::string merges_raw;
    if (!read_whole_file(tokenizer_dir + "/merges.txt", merges_raw)) {
        if (err) *err = "Failed to read merges.txt from " + tokenizer_dir;
        return false;
    }
    bpe_ranks_.reserve(155000);
    {
        int32_t rank = 0;
        size_t pos = 0;
        while (pos < merges_raw.size()) {
            size_t eol = merges_raw.find('\n', pos);
            if (eol == std::string::npos) eol = merges_raw.size();
            size_t line_end = eol;
            if (line_end > pos && merges_raw[line_end - 1] == '\r') --line_end;
            if (line_end > pos) {
                const std::string_view line(merges_raw.data() + pos, line_end - pos);
                if (!(line.size() >= 8 && line.substr(0, 8) == "#version")) {
                    const size_t sp = line.find(' ');
                    if (sp != std::string_view::npos) {
                        std::string key;
                        key.reserve(line.size());
                        key.append(line.data(), sp);
                        key.push_back('\x1f');
                        key.append(line.data() + sp + 1, line.size() - sp - 1);
                        bpe_ranks_.emplace(std::move(key), rank++);
                    }
                }
            }
            pos = eol + 1;
        }
    }

    // 4. Load added_tokens_decoder from tokenizer_config.json
    std::string cfg_raw;
    if (!read_whole_file(tokenizer_dir + "/tokenizer_config.json", cfg_raw)) {
        if (err) *err = "Failed to read tokenizer_config.json from " + tokenizer_dir;
        return false;
    }
    {
        MiniJson jp{cfg_raw.data(), cfg_raw.size(), 0};
        if (!jp.consume('{')) {
            if (err) *err = "Invalid JSON root in tokenizer_config.json";
            return false;
        }
        if (!jp.consume('}')) {
            while (true) {
                std::string top_key;
                if (!jp.parse_string(top_key) || !jp.consume(':')) {
                    if (err) *err = "Malformed key in tokenizer_config.json";
                    return false;
                }
                if (top_key == "added_tokens_decoder") {
                    if (!jp.consume('{')) {
                        if (err) *err = "Expected '{' for added_tokens_decoder";
                        return false;
                    }
                    if (!jp.consume('}')) {
                        while (true) {
                            std::string id_str;
                            if (!jp.parse_string(id_str) || !jp.consume(':') || !jp.consume('{')) {
                                if (err) *err = "Malformed added_tokens_decoder item";
                                return false;
                            }
                            AddedTokenEntry entry;
                            entry.id = static_cast<int32_t>(std::strtol(id_str.c_str(), nullptr, 10));
                            if (!jp.consume('}')) {
                                while (true) {
                                    std::string fk;
                                    if (!jp.parse_string(fk) || !jp.consume(':')) return false;
                                    if (fk == "content") {
                                        if (!jp.parse_string(entry.content)) return false;
                                    } else if (fk == "special") {
                                        if (!jp.parse_bool(entry.special)) return false;
                                    } else if (fk == "lstrip") {
                                        if (!jp.parse_bool(entry.lstrip)) return false;
                                    } else if (fk == "rstrip") {
                                        if (!jp.parse_bool(entry.rstrip)) return false;
                                    } else if (fk == "single_word") {
                                        if (!jp.parse_bool(entry.single_word)) return false;
                                    } else {
                                        if (!jp.skip_value()) return false;
                                    }
                                    if (jp.consume('}')) break;
                                    if (!jp.consume(',')) return false;
                                }
                            }
                            if (!entry.content.empty()) {
                                added_encoder_[entry.content] = entry.id;
                                added_tokens_sorted_.push_back(std::move(entry));
                            }
                            if (jp.consume('}')) break;
                            if (!jp.consume(',')) return false;
                        }
                    }
                } else {
                    if (!jp.skip_value()) {
                        if (err) *err = "Failed skipping value in tokenizer_config.json";
                        return false;
                    }
                }
                if (jp.consume('}')) break;
                if (!jp.consume(',')) {
                    if (err) *err = "Expected ',' or '}' in tokenizer_config.json";
                    return false;
                }
            }
        }
    }

    // 5. Register MINIMAX_EXTRA_TOKENS (151669..151675)
    if (register_minimax_extra_tokens) {
        const std::pair<const char*, int32_t> extras[] = {
            {"<d>", kMinimaxDialogueStartId},
            {"</d>", kMinimaxDialogueEndId},
            {"<|cutoff|>", kMinimaxCutoffId},
            {"<|lyrics_start|>", kMinimaxLyricsStartId},
            {"<|lyrics_end|>", kMinimaxLyricsEndId},
            {"<|caption_start|>", kMinimaxCaptionStartId},
            {"<|caption_end|>", kMinimaxCaptionEndId},
        };
        for (const auto& [tok_str, tid] : extras) {
            if (added_encoder_.find(tok_str) == added_encoder_.end()) {
                added_encoder_[tok_str] = tid;
                AddedTokenEntry e;
                e.content = tok_str;
                e.id = tid;
                e.special = true;
                added_tokens_sorted_.push_back(std::move(e));
            }
        }
    }

    std::sort(added_tokens_sorted_.begin(), added_tokens_sorted_.end(),
              [](const AddedTokenEntry& a, const AddedTokenEntry& b) {
                  if (a.content.size() != b.content.size()) {
                      return a.content.size() > b.content.size();
                  }
                  return a.id < b.id;
              });

    loaded_ = true;
    return true;
}

int32_t QwenBPETokenizer::token_to_id(const std::string& tok) const {
    auto it_add = added_encoder_.find(tok);
    if (it_add != added_encoder_.end()) return it_add->second;
    auto it_voc = vocab_.find(tok);
    if (it_voc != vocab_.end()) return it_voc->second;
    return -1;
}

std::vector<std::string> QwenBPETokenizer::bpe(const std::string& byte_encoded_token) const {
    {
        std::shared_lock<std::shared_mutex> rlk(bpe_cache_mu_);
        auto it_cache = bpe_cache_.find(byte_encoded_token);
        if (it_cache != bpe_cache_.end()) return it_cache->second;
    }

    std::vector<std::string> word;
    {
        size_t p = 0;
        while (p < byte_encoded_token.size()) {
            const size_t st = p;
            (void)ucd::decode_utf8_one(byte_encoded_token.data(), byte_encoded_token.size(), p);
            word.emplace_back(byte_encoded_token.data() + st, p - st);
        }
    }
    if (word.size() <= 1) {
        std::unique_lock<std::shared_mutex> wlk(bpe_cache_mu_);
        bpe_cache_.emplace(byte_encoded_token, word);
        return word;
    }

    std::string key_buf;
    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            key_buf.clear();
            key_buf.reserve(word[i].size() + 1 + word[i + 1].size());
            key_buf.append(word[i]);
            key_buf.push_back('\x1f');
            key_buf.append(word[i + 1]);
            auto it = bpe_ranks_.find(key_buf);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::numeric_limits<size_t>::max()) break;

        const std::string first = word[best_idx];
        const std::string second = word[best_idx + 1];
        const std::string merged = first + second;
        std::vector<std::string> next_word;
        next_word.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                next_word.push_back(merged);
                i += 2;
            } else {
                next_word.push_back(std::move(word[i]));
                ++i;
            }
        }
        word = std::move(next_word);
    }

    {
        std::unique_lock<std::shared_mutex> wlk(bpe_cache_mu_);
        bpe_cache_.emplace(byte_encoded_token, word);
    }
    return word;
}

void QwenBPETokenizer::encode_plain_piece(const std::string& piece, std::vector<int32_t>& out_ids) const {
    if (piece.empty()) return;
    std::vector<std::string> words;
    qwen2_pretokenize_utf8(piece, words);
    std::string byte_tok;
    for (const auto& w : words) {
        byte_tok.clear();
        byte_tok.reserve(w.size() * 2);
        for (unsigned char b : w) {
            byte_tok.append(byte_encoder_[b]);
        }
        const auto bpe_tokens = bpe(byte_tok);
        for (const auto& sub : bpe_tokens) {
            const int32_t id = token_to_id(sub);
            if (id >= 0) out_ids.push_back(id);
        }
    }
}

std::vector<int32_t> QwenBPETokenizer::encode_raw(const std::string& text) const {
    std::vector<int32_t> out_ids;
    if (!loaded_ || text.empty()) return out_ids;

    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const AddedTokenEntry* matched = nullptr;
        for (const auto& entry : added_tokens_sorted_) {
            const size_t elen = entry.content.size();
            if (pos + elen <= text.size() &&
                text[pos] == entry.content[0] &&
                std::memcmp(text.data() + pos, entry.content.data(), elen) == 0) {
                matched = &entry;
                break; // sorted descending by length -> greedy longest match at pos
            }
        }
        if (!matched) {
            ++pos;
            continue;
        }
        size_t plain_end = pos;
        if (matched->lstrip) {
            while (plain_end > seg_start && std::isspace(static_cast<unsigned char>(text[plain_end - 1]))) {
                --plain_end;
            }
        }
        if (plain_end > seg_start) {
            encode_plain_piece(text.substr(seg_start, plain_end - seg_start), out_ids);
        }
        out_ids.push_back(matched->id);
        pos += matched->content.size();
        if (matched->rstrip) {
            while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
        }
        seg_start = pos;
    }
    if (seg_start < text.size()) {
        encode_plain_piece(text.substr(seg_start), out_ids);
    }
    return out_ids;
}

std::vector<int32_t> QwenBPETokenizer::encode_comfy_text(const std::string& text, bool pad_if_empty) const {
    // Matches ComfyUI SDTokenizer.tokenize_with_weights(..., disable_weights=True)
    // escape_important + unescape_important turns "\)" -> ")" and "\(" -> "("
    std::string unescaped;
    unescaped.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
            unescaped.push_back(text[i + 1]);
            ++i;
        } else {
            unescaped.push_back(text[i]);
        }
    }

    std::vector<int32_t> ids;
    if (!unescaped.empty()) {
        // Match SDTokenizer re.split(r'(?<=\s)embedding:', to_tokenize)
        const std::string emb_id = "embedding:";
        size_t chunk_start = 0;
        size_t p = 0;
        while (p < unescaped.size()) {
            const uint32_t cp = ucd::decode_utf8_one(unescaped.data(), unescaped.size(), p);
            if (ucd::is_unicode_whitespace(cp) &&
                p + emb_id.size() <= unescaped.size() &&
                std::memcmp(unescaped.data() + p, emb_id.data(), emb_id.size()) == 0) {
                if (p > chunk_start) {
                    auto sub_ids = encode_raw(unescaped.substr(chunk_start, p - chunk_start));
                    ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
                }
                chunk_start = p;
                p += emb_id.size();
            }
        }
        if (chunk_start < unescaped.size()) {
            auto sub_ids = encode_raw(unescaped.substr(chunk_start));
            ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
        }
    }
    if (ids.empty() && pad_if_empty) {
        ids.push_back(kPadTokenId);
    }
    return ids;
}

H3EncodedPrompt QwenBPETokenizer::encode_h3(
    const std::string& prompt,
    const std::vector<H3RefConditionInput>& ref_items,
    const std::string& picture_label_prefix,
    const std::string& picture_label_suffix) const {
    H3EncodedPrompt out;

    auto append_text = [&](const std::string& s) {
        if (s.empty()) return;
        const auto tids = encode_comfy_text(s, /*pad_if_empty=*/true);
        out.raw_token_ids.insert(out.raw_token_ids.end(), tids.begin(), tids.end());
        out.expanded_token_ids.insert(out.expanded_token_ids.end(), tids.begin(), tids.end());
    };

    auto append_vision = [&](QwenVisionPatchOutput&& patch, bool is_video_block) {
        const int32_t pad_id = is_video_block ? kVideoPadId : kImagePadId;
        out.raw_token_ids.push_back(kVisionStartId);
        out.raw_token_ids.push_back(pad_id);
        out.raw_token_ids.push_back(kVisionEndId);

        out.expanded_token_ids.push_back(kVisionStartId);
        H3VisionSpanInfo span;
        span.embed_start = static_cast<int32_t>(out.expanded_token_ids.size());
        span.embed_size = patch.merged_tokens;
        span.is_video_block = is_video_block;
        span.patch_data = std::move(patch);
        out.expanded_token_ids.insert(out.expanded_token_ids.end(),
                                      static_cast<size_t>(span.embed_size),
                                      pad_id);
        out.expanded_token_ids.push_back(kVisionEndId);
        out.vision_spans.push_back(std::move(span));
    };

    bool has_non_image_ref = false;
    for (const auto& item : ref_items) {
        if (item.kind != H3RefKind::Image) {
            has_non_image_ref = true;
            break;
        }
    }

    int32_t img_count = 0;
    int32_t aud_count = 0;
    int32_t vid_count = 0;
    for (const auto& item : ref_items) {
        if (item.kind == H3RefKind::Image) {
            ++img_count;
            const std::string label = has_non_image_ref
                ? ("<Picture " + std::to_string(img_count) + ">: ")
                : (picture_label_prefix + std::to_string(img_count) + picture_label_suffix);
            append_text(label);
            append_vision(preprocess_qwen3vl_image(item.rgb_hwc, item.height, item.width, item.channels),
                          /*is_video_block=*/false);
        } else if (item.kind == H3RefKind::Audio) {
            ++aud_count;
            append_text("<Audio " + std::to_string(aud_count) + ">: ");
        } else if (item.kind == H3RefKind::Video) {
            ++vid_count;
            append_text("<Video " + std::to_string(vid_count) + ">: ");
            const int32_t orig_t = std::max<int32_t>(1, item.num_frames);
            std::vector<double> ts = item.timestamps;
            if (static_cast<int32_t>(ts.size()) < orig_t) {
                ts.resize(static_cast<size_t>(orig_t));
                for (int32_t i = 0; i < orig_t; ++i) ts[static_cast<size_t>(i)] = static_cast<double>(i) / 2.0;
            }
            const int32_t padded_t = (orig_t % 2 == 1) ? (orig_t + 1) : orig_t;
            if (padded_t > orig_t) ts.push_back(ts.back());
            const size_t frame_stride = static_cast<size_t>(item.height) *
                                        static_cast<size_t>(item.width) *
                                        static_cast<size_t>(item.channels);
            for (int32_t i = 0; i < padded_t; i += 2) {
                const double block_ts = (ts[static_cast<size_t>(i)] + ts[static_cast<size_t>(i + 1)]) * 0.5;
                char ts_buf[64];
                std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", block_ts);
                append_text(ts_buf);
                if (i + 1 < orig_t) {
                    append_vision(preprocess_qwen3vl_video_block(
                                      item.rgb_hwc + static_cast<size_t>(i) * frame_stride,
                                      2, item.height, item.width, item.channels),
                                  /*is_video_block=*/true);
                } else {
                    // Last odd frame repeat-padded inside preprocess_qwen3vl_video_block
                    append_vision(preprocess_qwen3vl_video_block(
                                      item.rgb_hwc + static_cast<size_t>(orig_t - 1) * frame_stride,
                                      1, item.height, item.width, item.channels),
                                  /*is_video_block=*/true);
                }
            }
        }
    }

    append_text(prompt);
    if (out.raw_token_ids.empty()) {
        out.raw_token_ids.push_back(kPadTokenId);
        out.expanded_token_ids.push_back(kPadTokenId);
    }

    const int32_t seq_len = static_cast<int32_t>(out.expanded_token_ids.size());
    out.token_tags = build_minimax_token_tags(seq_len, out.vision_spans);
    out.mrope_position_ids = build_qwen3vl_mrope_position_ids(seq_len, out.vision_spans, 2);
    return out;
}

} // namespace r9700::codecs::qwen3vl
