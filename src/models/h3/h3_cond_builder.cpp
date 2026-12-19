#include "models/h3/h3_cond_builder.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }

int32_t pad_to_multiple(int32_t dim, int32_t multiple) {
    const int32_t rem = dim % multiple;
    return (rem == 0) ? dim : (dim + (multiple - rem));
}

std::vector<double> axis_from_sqrt_area(int32_t dim, int32_t patch, double sqrt_area, double scale) {
    const double ratio = static_cast<double>(dim) / sqrt_area;
    const int32_t n = dim / patch;
    const double step = ratio / static_cast<double>(n);
    const double offset = (1.0 - ratio) / 2.0;
    std::vector<double> ax(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) ax[static_cast<size_t>(i)] = (i * step + offset) * scale;
    return ax;
}

struct FrameGrid2D {
    int32_t num_tokens = 0;
    std::vector<double> hw_pairs;
    std::vector<double> w_axis;
};

FrameGrid2D make_frame_grid(int32_t h_pad, int32_t w_pad, int32_t patch, double coord_scale) {
    const double area = std::sqrt(static_cast<double>(h_pad) * static_cast<double>(w_pad));
    const std::vector<double> h_ax = axis_from_sqrt_area(h_pad, patch, area, coord_scale);
    std::vector<double> w_ax = axis_from_sqrt_area(w_pad, patch, area, coord_scale);
    const int32_t nh = static_cast<int32_t>(h_ax.size());
    const int32_t nw = static_cast<int32_t>(w_ax.size());
    FrameGrid2D grid{nh * nw, std::vector<double>(static_cast<size_t>(nh * nw) * 2U), {}};
    size_t idx = 0;
    for (int32_t ih = 0; ih < nh; ++ih) {
        for (int32_t iw = 0; iw < nw; ++iw) {
            grid.hw_pairs[idx++] = h_ax[static_cast<size_t>(ih)];
            grid.hw_pairs[idx++] = w_ax[static_cast<size_t>(iw)];
        }
    }
    grid.w_axis = std::move(w_ax);
    return grid;
}

std::vector<double> video_t_spans(int32_t n, const H3LayoutConfig& cfg) {
    std::vector<double> spans(static_cast<size_t>(n));
    const size_t period = cfg.frame_per_token.size();
    for (int32_t k = 0; k < n; ++k) {
        spans[static_cast<size_t>(k)] =
            cfg.frame_rescale * static_cast<double>(cfg.frame_per_token[static_cast<size_t>(k) % period]);
    }
    return spans;
}

void append_video_grid(
    std::vector<double>& out_pos, int32_t vt, const FrameGrid2D& frame, double cursor, const H3LayoutConfig& cfg) {
    const std::vector<double> spans = video_t_spans(vt, cfg);
    double cum = 0.0;
    for (int32_t t = 0; t < vt; ++t) {
        const double t_coord = cursor + cum;
        cum += spans[static_cast<size_t>(t)];
        for (int32_t s = 0; s < frame.num_tokens; ++s) {
            out_pos.push_back(t_coord);
            out_pos.push_back(frame.hw_pairs[static_cast<size_t>(s) * 2U]);
            out_pos.push_back(frame.hw_pairs[static_cast<size_t>(s) * 2U + 1U]);
        }
    }
}

} // namespace

int32_t align_frame_count(int32_t length, const H3TemporalConfig& cfg) {
    if (cfg.min_frames <= 0 || cfg.frame_stride <= 0) {
        throw std::invalid_argument("Invalid H3TemporalConfig: min_frames/frame_stride must be > 0");
    }
    const int32_t target_rem = cfg.min_frames % cfg.frame_stride;
    int32_t n = std::max(cfg.min_frames, length);
    while (n % cfg.frame_stride != target_rem) ++n;
    return n;
}

int32_t video_latent_t(int32_t frame_count, const H3TemporalConfig& cfg) {
    if (frame_count <= 0 || cfg.min_frames <= 0 || cfg.frame_stride <= 0 ||
        cfg.latent_tokens_per_stride <= 0 || cfg.base_latent_tokens <= 0) {
        throw std::invalid_argument("Invalid arguments for video_latent_t");
    }
    if (frame_count <= cfg.min_frames) return cfg.base_latent_tokens;
    return ((frame_count - cfg.min_frames) / cfg.frame_stride) * cfg.latent_tokens_per_stride +
           cfg.base_latent_tokens;
}

H3TemporalShape temporal_shape(int32_t length, const H3TemporalConfig& cfg) {
    if (length <= 0 || cfg.video_fps <= 0.0 || cfg.audio_latent_fps < 0.0 ||
        !std::isfinite(cfg.video_fps) || !std::isfinite(cfg.audio_latent_fps)) {
        throw std::invalid_argument("Invalid arguments for temporal_shape");
    }
    const int32_t fc = align_frame_count(length, cfg);
    const double duration = static_cast<double>(fc) / cfg.video_fps;
    return H3TemporalShape{
        fc, video_latent_t(fc, cfg), static_cast<int32_t>(std::llrint(duration * cfg.audio_latent_fps))};
}

std::pair<int32_t, int32_t> compute_match_ref_size(
    int32_t img_w, int32_t img_h, int32_t target_w, int32_t target_h, int32_t canvas_multiple) {
    if (img_w <= 0 || img_h <= 0 || target_w <= 0 || target_h <= 0 || canvas_multiple <= 0) {
        throw std::invalid_argument("Dimensions and canvas_multiple must be > 0");
    }
    const double scale = std::min(
        1.0,
        std::sqrt((static_cast<double>(target_w) * target_h) / (static_cast<double>(img_w) * img_h)));
    const double mult = static_cast<double>(canvas_multiple);
    const int32_t tw = std::max(
        canvas_multiple, static_cast<int32_t>(std::llrint(img_w * scale / mult)) * canvas_multiple);
    const int32_t th = std::max(
        canvas_multiple, static_cast<int32_t>(std::llrint(img_h * scale / mult)) * canvas_multiple);
    return {tw, th};
}

bool build_h3_packed_layout(
    int32_t text_len,
    std::span<const std::array<int32_t, 3>> cond_video_shapes,
    int32_t audio_t,
    const std::array<int32_t, 3>& video_shape,
    H3PackedLayout& out_layout,
    const H3LayoutConfig& cfg,
    std::string* err) {
    out_layout = H3PackedLayout{};
    if (cfg.spatial_patch <= 0 || cfg.audio_tracks_per_step <= 0 || cfg.coord_scale <= 0.0 ||
        !std::isfinite(cfg.coord_scale) || cfg.frame_rescale <= 0.0 ||
        !std::isfinite(cfg.frame_rescale) || cfg.frame_per_token.empty()) {
        set_err(err, "Invalid H3LayoutConfig parameters");
        return false;
    }
    for (int32_t fpt : cfg.frame_per_token) {
        if (fpt <= 0) {
            set_err(err, "frame_per_token entries must be > 0");
            return false;
        }
    }
    if (text_len <= 0 || audio_t < 0 || video_shape[0] <= 0 || video_shape[1] <= 0 || video_shape[2] <= 0) {
        set_err(err, "Invalid text_len, audio_t, or video_shape");
        return false;
    }

    const int32_t lat_h_pad = pad_to_multiple(video_shape[1], cfg.spatial_patch);
    const int32_t lat_w_pad = pad_to_multiple(video_shape[2], cfg.spatial_patch);
    const FrameGrid2D target_frame =
        make_frame_grid(lat_h_pad, lat_w_pad, cfg.spatial_patch, cfg.coord_scale);

    int64_t total_tokens = text_len;
    for (size_t i = 0; i < cond_video_shapes.size(); ++i) {
        const auto& cs = cond_video_shapes[i];
        if (cs[0] <= 0 || cs[1] <= 0 || cs[2] <= 0) {
            set_err(err, "cond_video_shapes entry must be > 0");
            return false;
        }
        const int64_t r_sp = static_cast<int64_t>(pad_to_multiple(cs[1], cfg.spatial_patch) / cfg.spatial_patch) *
                             (pad_to_multiple(cs[2], cfg.spatial_patch) / cfg.spatial_patch);
        total_tokens += static_cast<int64_t>(cs[0]) * r_sp;
    }
    total_tokens += static_cast<int64_t>(audio_t) * cfg.audio_tracks_per_step;
    total_tokens += static_cast<int64_t>(video_shape[0]) * target_frame.num_tokens;
    if (total_tokens <= 0 || total_tokens > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        set_err(err, "Packed sequence length overflows int32_t");
        return false;
    }

    out_layout.position_ids.reserve(static_cast<size_t>(total_tokens) * 3U);
    out_layout.segments.reserve(2U + cond_video_shapes.size() + (audio_t > 0 ? 1U : 0U));
    int32_t off = 0;

    for (int32_t i = 0; i < text_len; ++i) {
        out_layout.position_ids.insert(out_layout.position_ids.end(), {static_cast<double>(i), 0.0, 0.0});
    }
    out_layout.segments.push_back({off, off + text_len, static_cast<int32_t>(H3SegmentKind::Text), 0});
    off += text_len;

    double cursor = static_cast<double>(text_len);
    for (size_t idx = 0; idx < cond_video_shapes.size(); ++idx) {
        const int32_t tc = cond_video_shapes[idx][0];
        const FrameGrid2D r_frame = make_frame_grid(
            pad_to_multiple(cond_video_shapes[idx][1], cfg.spatial_patch),
            pad_to_multiple(cond_video_shapes[idx][2], cfg.spatial_patch),
            cfg.spatial_patch,
            cfg.coord_scale);
        const int32_t n = tc * r_frame.num_tokens;
        if (tc == 1) {
            for (int32_t s = 0; s < r_frame.num_tokens; ++s) {
                out_layout.position_ids.push_back(cursor);
                out_layout.position_ids.push_back(r_frame.hw_pairs[static_cast<size_t>(s) * 2U]);
                out_layout.position_ids.push_back(r_frame.hw_pairs[static_cast<size_t>(s) * 2U + 1U]);
            }
            cursor += 1.0;
        } else {
            append_video_grid(out_layout.position_ids, tc, r_frame, cursor, cfg);
            for (double sp : video_t_spans(tc, cfg)) cursor += sp;
        }
        out_layout.segments.push_back(
            {off, off + n, static_cast<int32_t>(H3SegmentKind::CondVideo), static_cast<int32_t>(idx)});
        off += n;
    }

    if (audio_t > 0) {
        const int32_t n_aud = audio_t * cfg.audio_tracks_per_step;
        const double w_low = target_frame.w_axis.front();
        const double w_high = target_frame.w_axis.back();
        for (int32_t tr = 0; tr < cfg.audio_tracks_per_step; ++tr) {
            double w_val = w_low;
            if (cfg.audio_tracks_per_step == 2) {
                w_val = (tr == 0) ? w_low : w_high;
            } else if (cfg.audio_tracks_per_step > 2) {
                w_val = w_low + (w_high - w_low) *
                                    (static_cast<double>(tr) / (cfg.audio_tracks_per_step - 1));
            }
            for (int32_t t = 0; t < audio_t; ++t) {
                out_layout.position_ids.insert(
                    out_layout.position_ids.end(), {cursor + static_cast<double>(t), 0.0, w_val});
            }
        }
        out_layout.segments.push_back({off, off + n_aud, static_cast<int32_t>(H3SegmentKind::Audio), 0});
        off += n_aud;
    }

    const int32_t n_vid = video_shape[0] * target_frame.num_tokens;
    append_video_grid(out_layout.position_ids, video_shape[0], target_frame, cursor, cfg);
    out_layout.segments.push_back({off, off + n_vid, static_cast<int32_t>(H3SegmentKind::Video), 0});
    out_layout.seq_len = off + n_vid;
    return true;
}

bool build_h3_packed_layout(
    int32_t text_len, std::span<const std::array<int32_t, 3>> cond_video_shapes, int32_t audio_t,
    const std::array<int32_t, 3>& video_shape, std::vector<double>& out_position_ids,
    std::vector<H3SegmentDesc>& out_segments, const H3LayoutConfig& cfg, std::string* err) {
    H3PackedLayout layout;
    if (!build_h3_packed_layout(text_len, cond_video_shapes, audio_t, video_shape, layout, cfg, err)) {
        out_position_ids.clear();
        out_segments.clear();
        return false;
    }
    out_position_ids = std::move(layout.position_ids);
    out_segments = std::move(layout.segments);
    return true;
}

bool parse_h3_prompt_refs(
    const std::string& prompt_or_path, int32_t num_refs, std::vector<int32_t>* out_ref_indices,
    std::string* err, bool from_file, std::string* out_loaded_prompt) {
    if (out_ref_indices != nullptr) out_ref_indices->clear();
    if (num_refs < 0) {
        set_err(err, "num_refs must be >= 0");
        return false;
    }
    std::string text = prompt_or_path;
    if (from_file) {
        std::ifstream ifs(prompt_or_path, std::ios::binary);
        if (!ifs.is_open()) {
            set_err(err, "Prompt file not found: " + prompt_or_path);
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        text = oss.str();
    }
    if (std::all_of(text.begin(), text.end(), is_ascii_space)) {
        set_err(err, "Prompt text is empty");
        return false;
    }

    std::vector<int32_t> refs;
    auto record_idx = [&](int64_t idx, const char* tag) -> bool {
        if (idx < 1 || idx > static_cast<int64_t>(num_refs)) {
            set_err(err, std::string("Out-of-range ") + tag + " reference: " + std::to_string(idx));
            return false;
        }
        refs.push_back(static_cast<int32_t>(idx));
        return true;
    };

    for (size_t i = 0; i < text.size(); ++i) {
        if (text.compare(i, 7, "@image_") == 0) {
            size_t p = i + 7;
            if (p >= text.size() || !is_ascii_digit(text[p])) {
                set_err(err, "Malformed @image_ reference tag");
                return false;
            }
            int64_t val = 0;
            while (p < text.size() && is_ascii_digit(text[p])) {
                val = std::min<int64_t>(val * 10 + (text[p] - '0'), 1000000);
                ++p;
            }
            if (!record_idx(val, "@image_")) return false;
            i = p - 1;
        } else if (text.compare(i, 8, "<Picture") == 0 && i + 8 < text.size() && is_ascii_space(text[i + 8])) {
            size_t p = i + 8;
            while (p < text.size() && is_ascii_space(text[p])) ++p;
            bool neg = (p < text.size() && text[p] == '-');
            if (neg) ++p;
            if (p < text.size() && is_ascii_digit(text[p])) {
                int64_t val = 0;
                while (p < text.size() && is_ascii_digit(text[p])) {
                    val = std::min<int64_t>(val * 10 + (text[p] - '0'), 1000000);
                    ++p;
                }
                if (p < text.size() && text[p] == '>') {
                    if (!record_idx(neg ? -val : val, "<Picture>")) return false;
                    i = p;
                }
            }
        }
    }

    std::sort(refs.begin(), refs.end());
    refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
    if (out_ref_indices != nullptr) *out_ref_indices = std::move(refs);
    if (out_loaded_prompt != nullptr) *out_loaded_prompt = std::move(text);
    return true;
}

bool parse_h3_prompt_refs_from_file(
    const std::string& prompt_path, int32_t num_refs, std::string& out_prompt,
    std::vector<int32_t>* out_ref_indices, std::string* err) {
    return parse_h3_prompt_refs(prompt_path, num_refs, out_ref_indices, err, true, &out_prompt);
}

} // namespace r9700::models::h3
