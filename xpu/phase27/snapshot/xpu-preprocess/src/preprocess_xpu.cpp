// preprocess_xpu.cpp — xuan-XPU ref media preprocessing + prompt tag / vision packaging
// host C++20 prototype.
//
// Mirrors xuan src/models/h3/h3_full_modes.* / h3_cond_builder.* / h3_controlnet_prep.* and
// ComfyUI MiniMaxH3 preprocessing / packed-layout semantics.
//
// PROTOTYPE: pure host C++20, compiles/runs standalone (no DPC++, no B70, no GPU).
//
// Safety rules: independent module (xpu-preprocess/ only); no edits to existing xpu/,
// dense/p10, TE fallback; no private files/keys/personal data.
#include "preprocess_xpu.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace xpu_preprocess {

namespace {

using std::string;
using std::vector;

inline bool fail(string* err, const string& msg) {
    if (err) *err = msg;
    return false;
}

inline int32_t pad_mult(int32_t v, int32_t p) {
    if (p <= 0) return v;
    int32_t r = v % p;
    return r == 0 ? v : (v + (p - r));
}

inline int32_t align_canvas_dim(int32_t d, int32_t m) {
    int32_t k = std::max<int32_t>(1, m);
    int32_t dd = std::max<int32_t>(1, d);
    return std::max(k, ((dd + k / 2) / k) * k);
}

inline bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
inline bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

// ===========================================================================
// 2.1 Ref image resize
// ===========================================================================

std::pair<int32_t, int32_t> compute_ref_image_size(
    int32_t img_w, int32_t img_h, int32_t target_w, int32_t target_h,
    RefImageSizeMode mode, int32_t canvas_multiple, string* err) {
    if (img_w <= 0 || img_h <= 0 || target_w <= 0 || target_h <= 0 || canvas_multiple <= 0) {
        fail(err, "compute_ref_image_size: dims and canvas_multiple must be > 0");
        return {0, 0};
    }
    double scale = 1.0;
    if (mode == RefImageSizeMode::Max) {
        scale = std::min(1.0, 2048.0 / static_cast<double>(std::max(1, std::min(img_w, img_h))));
    } else {  // Match
        scale = std::min(1.0,
            std::sqrt((static_cast<double>(target_w) * target_h) /
                      std::max(1.0, 1.0 * img_w * img_h)));
    }
    // Never upscale: if scaled dim exceeds original, keep original.
    int32_t sw = static_cast<int32_t>(std::llround(static_cast<double>(img_w) * scale));
    int32_t sh = static_cast<int32_t>(std::llround(static_cast<double>(img_h) * scale));
    sw = std::min(sw, img_w);
    sh = std::min(sh, img_h);
    return {align_canvas_dim(sw, canvas_multiple), align_canvas_dim(sh, canvas_multiple)};
}

std::pair<int32_t, int32_t> compute_ref_video_size(
    int32_t vid_w, int32_t vid_h, int32_t canvas_multiple, string* err) {
    if (vid_w <= 0 || vid_h <= 0 || canvas_multiple <= 0) {
        fail(err, "compute_ref_video_size: dims and canvas_multiple must be > 0");
        return {0, 0};
    }
    constexpr int32_t kBaseShortEdge = 768;
    constexpr int32_t kMaxAdaptPixels = 768 * 1344;
    double s = std::min({1.0,
                         static_cast<double>(kBaseShortEdge) /
                             std::max(1, std::min(vid_w, vid_h)),
                         std::sqrt(static_cast<double>(kMaxAdaptPixels) /
                                   std::max(1.0, 1.0 * vid_w * vid_h))});
    int32_t sw = static_cast<int32_t>(std::llround(static_cast<double>(vid_w) * s));
    int32_t sh = static_cast<int32_t>(std::llround(static_cast<double>(vid_h) * s));
    sw = std::min(sw, vid_w);
    sh = std::min(sh, vid_h);
    return {align_canvas_dim(sw, canvas_multiple), align_canvas_dim(sh, canvas_multiple)};
}

// ===========================================================================
// 2.2 Ref video frame sampling (17k+5 family)
// ===========================================================================

RefVideoSample sample_ref_video(
    int32_t raw_frame_count, int32_t target_frame_count,
    double fps, string* err) {
    RefVideoSample out;
    if (raw_frame_count <= 0 || target_frame_count <= 0 || fps <= 0.0) {
        fail(err, "sample_ref_video: frame counts and fps must be > 0");
        return out;
    }
    int32_t cf = std::min(raw_frame_count, std::max(1, target_frame_count));
    int32_t latent_t = 0;
    if (cf < 5) {
        cf = 1;
        latent_t = 1;
    } else {
        int32_t k = (cf - 5) / 17;          // integer div
        cf = 17 * k + 5;
        latent_t = 2 + 5 * k;
    }
    out.sampled_frames = cf;
    out.latent_t = latent_t;
    // Qwen 2-fps vision timestamps: t = 0, 0.5, 1.0, ... while t < cf / 24.0
    double sec_per_frame = 1.0 / fps;
    double max_t = static_cast<double>(cf) / 24.0;
    for (double t = 0.0; t < max_t - 1e-9 || out.qwen_timestamps_sec.empty(); t += 0.5) {
        out.qwen_timestamps_sec.push_back(t);
    }
    return out;
}

int32_t ref_video_soundtrack_audio_t(int32_t sampled_frames, double fps, string* err) {
    if (sampled_frames <= 0 || fps <= 0.0) {
        fail(err, "ref_video_soundtrack_audio_t: sampled_frames and fps must be > 0");
        return 0;
    }
    // Ta = ceil(cf * FRAME_RESCALE - 1e-9), FRAME_RESCALE = 5/3
    double val = static_cast<double>(sampled_frames) * (5.0 / 3.0) - 1e-9;
    return static_cast<int32_t>(std::ceil(val));
}

// ===========================================================================
// 2.3 Audio preprocess (pad / trim / resample interface)
// ===========================================================================

AudioPrep prep_audio_latent(
    const float* in_latent, int32_t in_t, int32_t target_t, string* err) {
    AudioPrep out;
    if (target_t <= 0) {
        fail(err, "prep_audio_latent: target_t must be > 0");
        return out;
    }
    if (in_latent == nullptr && in_t > 0) {
        fail(err, "prep_audio_latent: null input with in_t > 0");
        return out;
    }
    const int32_t channels = 32;
    const int32_t tracks = 2;
    const int32_t ch_tracks = channels * tracks;  // 64
    out.out_t = target_t;
    out.latent.assign(static_cast<size_t>(ch_tracks) * static_cast<size_t>(target_t), 0.0f);
    if (in_latent != nullptr && in_t > 0) {
        int32_t copy_t = std::min(in_t, target_t);
        for (int32_t c = 0; c < ch_tracks; ++c) {
            for (int32_t t = 0; t < copy_t; ++t) {
                out.latent[static_cast<size_t>(c) * target_t + t] =
                    in_latent[static_cast<size_t>(c) * in_t + t];
            }
        }
        // Remaining positions already zero (pad).
    }
    return out;
}

// ===========================================================================
// 2.5 Prompt tag parsing
// ==========================================================================

namespace {

// Consume a decimal integer starting at p; returns value (capped) and advances p.
bool consume_digits(const string& s, size_t& p, int64_t& out_val) {
    if (p >= s.size() || !is_ascii_digit(s[p])) return false;
    int64_t val = 0;
    while (p < s.size() && is_ascii_digit(s[p])) {
        val = std::min<int64_t>(val * 10 + (s[p] - '0'), 1000000);
        ++p;
    }
    out_val = val;
    return true;
}

// Record one parsed tag index into the appropriate modality vector (dedup+sort later).
bool record_tag(vector<int32_t>& dst, int64_t idx, const string& tag, string* err) {
    if (idx < 1) {
        fail(err, "out-of-range " + tag + " reference: " + std::to_string(idx));
        return false;
    }
    if (idx > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        fail(err, tag + " reference too large: " + std::to_string(idx));
        return false;
    }
    dst.push_back(static_cast<int32_t>(idx));
    return true;
}

}  // namespace

bool parse_prompt_tags(
    const string& prompt, int32_t num_pictures, int32_t num_videos,
    int32_t num_audios, TagRefs& out, string* err) {
    out.pictures.clear();
    out.videos.clear();
    out.audios.clear();

    if (num_pictures < 0 || num_videos < 0 || num_audios < 0) {
        return fail(err, "ref counts must be >= 0");
    }
    if (prompt.empty()) {
        return fail(err, "prompt text is empty");
    }

    vector<int32_t> pics, vids, auds;

    for (size_t i = 0; i < prompt.size(); ++i) {
        const char c = prompt[i];
        // <Picture i> ... >
        if (prompt.compare(i, 8, "<Picture") == 0 && i + 8 < prompt.size() &&
            is_ascii_space(prompt[i + 8])) {
            size_t p = i + 8;
            while (p < prompt.size() && is_ascii_space(prompt[p])) ++p;
            bool neg = false;
            if (p < prompt.size() && prompt[p] == '-') { neg = true; ++p; }
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                // xuan validate_h3_multimodal_prompt_tags: malformed tag -> error
                return fail(err, "malformed <Picture> tag: expected digits");
            }
            if (p >= prompt.size() || prompt[p] != '>') {
                return fail(err, "malformed <Picture> tag: expected '>'");
            }
            {
                int64_t absv = neg ? -val : val;
                // Map negative ordinals: -n -> count-from-end handled by caller via limit check;
                // here we store absolute and flag negative for the validator.
                if (!record_tag(pics, std::abs(absv), "<Picture>", err)) return false;
                i = p;
            }
        }
        // <Video k> ... >
        else if (prompt.compare(i, 7, "<Video ") == 0) {
            size_t p = i + 7;
            while (p < prompt.size() && is_ascii_space(prompt[p])) ++p;
            bool neg = false;
            if (p < prompt.size() && prompt[p] == '-') { neg = true; ++p; }
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                return fail(err, "malformed <Video> tag: expected digits");
            }
            if (p >= prompt.size() || prompt[p] != '>') {
                return fail(err, "malformed <Video> tag: expected '>'");
            }
            if (!record_tag(vids, std::abs(val), "<Video>", err)) return false;
            i = p;
        }
        // <Audio j> ... >
        else if (prompt.compare(i, 7, "<Audio ") == 0) {
            size_t p = i + 7;
            while (p < prompt.size() && is_ascii_space(prompt[p])) ++p;
            bool neg = false;
            if (p < prompt.size() && prompt[p] == '-') { neg = true; ++p; }
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                return fail(err, "malformed <Audio> tag: expected digits");
            }
            if (p >= prompt.size() || prompt[p] != '>') {
                return fail(err, "malformed <Audio> tag: expected '>'");
            }
            if (!record_tag(auds, std::abs(val), "<Audio>", err)) return false;
            i = p;
        }
        // @image_i / @video_k / @audio_j (no closing >)
        else if (prompt.compare(i, 7, "@image_") == 0) {
            size_t p = i + 7;
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                return fail(err, "malformed @image_ tag: expected digits");
            }
            if (!record_tag(pics, val, "@image_", err)) return false;
            i = p - 1;
        }
        else if (prompt.compare(i, 7, "@video_") == 0) {
            size_t p = i + 7;
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                return fail(err, "malformed @video_ tag: expected digits");
            }
            if (!record_tag(vids, val, "@video_", err)) return false;
            i = p - 1;
        }
        else if (prompt.compare(i, 7, "@audio_") == 0) {
            size_t p = i + 7;
            int64_t val = 0;
            if (!consume_digits(prompt, p, val)) {
                return fail(err, "malformed @audio_ tag: expected digits");
            }
            if (!record_tag(auds, val, "@audio_", err)) return false;
            i = p - 1;
        }
    }

    auto dedup_sort = [](vector<int32_t>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    dedup_sort(pics); dedup_sort(vids); dedup_sort(auds);

    // Range check against supplied ref counts.
    for (int32_t v : pics) {
        if (v < 1 || v > num_pictures) {
            return fail(err, "<Picture> index " + std::to_string(v) +
                            " out of range [1, " + std::to_string(num_pictures) + "]");
        }
    }
    for (int32_t v : vids) {
        if (v < 1 || v > num_videos) {
            return fail(err, "<Video> index " + std::to_string(v) +
                            " out of range [1, " + std::to_string(num_videos) + "]");
        }
    }
    for (int32_t v : auds) {
        if (v < 1 || v > num_audios) {
            return fail(err, "<Audio> index " + std::to_string(v) +
                            " out of range [1, " + std::to_string(num_audios) + "]");
        }
    }

    out.pictures = std::move(pics);
    out.videos = std::move(vids);
    out.audios = std::move(auds);
    return true;
}

bool validate_prompt_tags(
    const string& prompt, int32_t num_pictures, int32_t num_videos,
    int32_t num_audios, string* err) {
    TagRefs unused;
    return parse_prompt_tags(prompt, num_pictures, num_videos, num_audios, unused, err);
}

// ===========================================================================
// 2.4 / 2.7 Ref specs & blocks + presentation items
// ===========================================================================

bool resolve_multimodal_refs(
    int32_t target_w, int32_t target_h, int32_t target_frame_count,
    RefImageSizeMode ref_image_size,
    std::span<const RefImageSpec> ref_images,
    std::span<const RefVideoSpec> ref_videos,
    std::span<const RefAudioSpec> ref_audios,
    std::vector<RefPresentationItem>& out_presentation,
    std::vector<ResolvedRefBlock>& out_ref_blocks,
    const PreprocessConfig& cfg, string* err) {
    out_presentation.clear();
    out_ref_blocks.clear();
    int32_t pi = 1, vi = 1, ai = 1;

    for (const auto& im : ref_images) {
        if (im.width <= 0 || im.height <= 0) {
            return fail(err, "resolve_multimodal_refs: bad ref image dims");
        }
        auto [sw, sh] = compute_ref_image_size(
            im.width, im.height, target_w, target_h, ref_image_size,
            cfg.canvas_multiple, err);
        if (err && !err->empty()) return false;
        out_presentation.push_back({
            0, pi, "<Picture " + std::to_string(pi) + ">", sw, sh, 1, {}});
        ++pi;
        out_ref_blocks.push_back({
            static_cast<int32_t>(RefBlockKind::Image), 1, sh / 16, sw / 16, 0,
            im.latent_data, im.latent_numel, nullptr, 0});
    }

    for (const auto& vd : ref_videos) {
        if (vd.width <= 0 || vd.height <= 0 || vd.frame_count <= 0) {
            return fail(err, "resolve_multimodal_refs: bad ref video");
        }
        auto [sw, sh] = compute_ref_video_size(vd.width, vd.height, cfg.canvas_multiple, err);
        if (err && !err->empty()) return false;
        int32_t rf = std::min(vd.frame_count, std::max(1, target_frame_count));
        int32_t cf = rf < 5 ? 1 : (17 * ((rf - 5) / 17) + 5);
        int32_t vt = rf < 5 ? 1 : (2 + 5 * ((rf - 5) / 17));
        std::vector<double> ts;
        for (double sc = 0.0; sc < static_cast<double>(cf) / 24.0 - 1e-9 || ts.empty(); sc += 0.5) {
            ts.push_back(sc);
        }
        int32_t at = 0;
        if (vd.has_soundtrack) {
            at = vd.soundtrack_audio_latent_t > 0
                     ? vd.soundtrack_audio_latent_t
                     : ref_video_soundtrack_audio_t(cf, cfg.video_fps, err);
            if (err && !err->empty()) return false;
            out_presentation.push_back({
                2, ai, "<Audio " + std::to_string(ai) + ">", 0, 0, 0, {}});
            ++ai;
        }
        out_presentation.push_back({
            1, vi, "<Video " + std::to_string(vi) + ">", sw, sh, cf, std::move(ts)});
        ++vi;
        out_ref_blocks.push_back({
            vd.has_soundtrack
                ? static_cast<int32_t>(RefBlockKind::VideoAudio)
                : static_cast<int32_t>(RefBlockKind::Video),
            vt, sh / 16, sw / 16, at,
            vd.video_latent_data, vd.video_latent_numel,
            vd.audio_latent_data, vd.audio_latent_numel});
    }

    for (const auto& au : ref_audios) {
        if (au.audio_latent_t <= 0) {
            return fail(err, "resolve_multimodal_refs: bad ref audio");
        }
        out_presentation.push_back({
            2, ai, "<Audio " + std::to_string(ai) + ">", 0, 0, 0, {}});
        ++ai;
        out_ref_blocks.push_back({
            static_cast<int32_t>(RefBlockKind::Audio), 0, 0, 0, au.audio_latent_t,
            nullptr, 0, au.audio_latent_data, au.audio_latent_numel});
    }
    return true;
}

// ===========================================================================
// 2.6 Packed layout builder (xuan H3MultimodalPackedLayout parity)
// ==========================================================================

namespace {

int32_t pad_to_multiple(int32_t dim, int32_t mult) {
    if (mult <= 0) return dim;
    int32_t r = dim % mult;
    return r == 0 ? dim : (dim + (mult - r));
}

vector<double> make_axis(int32_t dim_pad, int32_t patch, double sqrt_area, double scale) {
    int32_t n = dim_pad / patch;
    double r = static_cast<double>(dim_pad) / sqrt_area;
    double step = r / n;
    double off = (1.0 - r) * 0.5;
    vector<double> ax(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) ax[static_cast<size_t>(i)] = (i * step + off) * scale;
    return ax;
}

int32_t frame_count_from_video_latent_t(int32_t vt, const PreprocessConfig& cfg) {
    int32_t s = 0;
    int32_t m = static_cast<int32_t>(cfg.frame_per_token.size());
    for (int32_t t = 0; t < vt && m > 0; ++t) s += cfg.frame_per_token[t % m];
    return s;
}

vector<int32_t> latent_pixel_frame_starts(int32_t vt, const PreprocessConfig& cfg) {
    vector<int32_t> st(std::max<int32_t>(0, vt), 0);
    int32_t acc = 0, m = static_cast<int32_t>(cfg.frame_per_token.size());
    for (int32_t t = 0; t < vt && m > 0; ++t) { st[t] = acc; acc += cfg.frame_per_token[t % m]; }
    return st;
}

double compute_ref_t_span(int32_t latent_t, int32_t ref_audio_t, const PreprocessConfig& cfg) {
    double vs = latent_t <= 0 ? 0.0
        : static_cast<double>(cfg.frame_rescale) *
          static_cast<double>(frame_count_from_video_latent_t(latent_t, cfg));
    return std::max(vs, static_cast<double>(std::max<int32_t>(0, ref_audio_t)));
}

// Append a video segment: position grid (t, y, x), img_pos/img_update.
// kind_code: 1 = CondVideo/RefImg, 4 = Video (target).
void append_vseg(PackedLayout& out, int32_t sub, int32_t vt, int32_t vh, int32_t vw,
                 double base_t, uint8_t update, int32_t kind_code,
                 const PreprocessConfig& cfg) {
    int32_t p = std::max<int32_t>(1, cfg.spatial_patch);
    int32_t hp = pad_to_multiple(vh, p), wp = pad_to_multiple(vw, p);
    double sq = std::sqrt(static_cast<double>(hp) * wp);
    auto ha = make_axis(hp, p, sq, cfg.coord_scale);
    auto wa = make_axis(wp, p, sq, cfg.coord_scale);
    auto st = latent_pixel_frame_starts(vt, cfg);
    int32_t s0 = static_cast<int32_t>(out.position_ids.size() / 3);
    for (int32_t t = 0; t < vt; ++t) {
        double tc = base_t;
        if (!(vt == 1)) tc += cfg.frame_rescale * static_cast<double>(st[t]);
        for (double yc : ha) {
            for (double xc : wa) {
                const int32_t row = static_cast<int32_t>(out.position_ids.size() / 3);
                out.position_ids.push_back(tc);
                out.position_ids.push_back(yc);
                out.position_ids.push_back(xc);
                out.img_pos.push_back(row);
                out.img_update.push_back(update);
                // (seq_len is derived from position_ids.size(); no separate counter)
            }
        }
    }
    // segment record
    int32_t n = vt * hp * wp / (p * p);
    out.segments.push_back(s0);
    out.segments.push_back(s0 + n);
    out.segments.push_back(kind_code);
    out.segments.push_back(sub);
}

// Append an audio segment: (t, 0, w), audio_pos/audio_update.
// kind_code: 2 = RefAudio/CondAudio, 3 = Audio (target).
void append_aseg(PackedLayout& out, int32_t sub, int32_t at, double base_t,
                 uint8_t update, double wl, double wh, int32_t kind_code,
                 const PreprocessConfig& cfg) {
    int32_t trs = std::max<int32_t>(1, cfg.audio_tracks_per_step);
    int32_t s0 = static_cast<int32_t>(out.position_ids.size() / 3);
    for (int32_t tr = 0; tr < trs; ++tr) {
        double wv;
        if (trs == 1) wv = wl;
        else if (trs == 2) wv = (tr == 0) ? wl : wh;
        else wv = wl + (wh - wl) * (static_cast<double>(tr) / (trs - 1));
        for (int32_t t = 0; t < at; ++t) {
            const int32_t row = static_cast<int32_t>(out.position_ids.size() / 3);
            out.position_ids.push_back(base_t + static_cast<double>(t));
            out.position_ids.push_back(0.0);
            out.position_ids.push_back(wv);
            out.audio_pos.push_back(row);
            out.audio_update.push_back(update);
            // (seq_len is derived from position_ids.size(); no separate counter)
        }
    }
    out.segments.push_back(s0);
    out.segments.push_back(s0 + at * trs);
    out.segments.push_back(kind_code);
    out.segments.push_back(sub);
}

}  // namespace

bool build_packed_layout(
    int32_t text_len,
    std::span<const ResolvedRefBlock> refs,
    int32_t target_audio_t,
    int32_t target_video_t, int32_t target_latent_h, int32_t target_latent_w,
    PackedLayout& out_pos, string* err,
    PackedLayout* out_neg, string* err_neg,
    const PreprocessConfig& cfg) {
    auto build_one = [&](PackedLayout& out) -> bool {
        if (text_len <= 0 || target_video_t <= 0 || target_latent_h <= 0 ||
            target_latent_w <= 0 || target_audio_t < 0) {
            return fail(err, "build_packed_layout: bad dims");
        }
        out = PackedLayout{};
        // Text segment: (i, 0, 0)
        for (int32_t i = 0; i < text_len; ++i) {
            out.position_ids.push_back(static_cast<double>(i));
            out.position_ids.push_back(0.0);
            out.position_ids.push_back(0.0);
            // (seq_len is derived from position_ids.size(); no separate counter)
        }
        out.text_len = text_len;
        out.segments.push_back(0);
        out.segments.push_back(text_len);
        out.segments.push_back(0);   // kind_code = Text
        out.segments.push_back(0);

        int32_t p = std::max<int32_t>(1, cfg.spatial_patch);
        int32_t hp = pad_to_multiple(target_latent_h, p);
        int32_t wp = pad_to_multiple(target_latent_w, p);
        auto wa = make_axis(wp, p, std::sqrt(1.0 * hp * wp), cfg.coord_scale);
        double wl = wa.front(), wh = wa.back();
        double cur = static_cast<double>(text_len);

        int32_t cv = 0, ca = 0;
        for (const auto& r : refs) {
            if (r.kind == static_cast<int32_t>(RefBlockKind::Image)) {
                if (r.latent_t > 0) {
                    append_vseg(out, cv++, r.latent_t, r.latent_h, r.latent_w,
                                cur, 0, 1, cfg);   // kind_code=1 CondVideo/RefImg
                }
            } else if (r.kind == static_cast<int32_t>(RefBlockKind::Audio)) {
                if (r.ref_audio_t > 0) {
                    append_aseg(out, ca++, r.ref_audio_t, cur, 0, wl, wh, 2, cfg);  // kind_code=2 RefAudio
                }
            } else {  // Video / VideoAudio
                double rwl = wl, rwh = wh;
                if (r.latent_h > 0 && r.latent_w > 0) {
                    int32_t rhp = pad_to_multiple(r.latent_h, p);
                    int32_t rwp = pad_to_multiple(r.latent_w, p);
                    auto rwa = make_axis(rwp, p, std::sqrt(1.0 * rhp * rwp), cfg.coord_scale);
                    rwl = rwa.front();
                    rwh = rwa.back();
                }
                if (r.ref_audio_t > 0) {
                    append_aseg(out, ca++, r.ref_audio_t, cur, 0, rwl, rwh, 2, cfg);  // kind_code=2 RefAudio
                }
                if (r.latent_t > 0) {
                    append_vseg(out, cv++, r.latent_t, r.latent_h, r.latent_w,
                                cur, 0, 1, cfg);   // kind_code=1 CondVideo/RefImg
                }
            }
            cur += compute_ref_t_span(r.latent_t, r.ref_audio_t, cfg);
        }

        out.target_origin_t = cur;
        // Target audio (update=1) at cur
        if (target_audio_t > 0) {
            append_aseg(out, 0, target_audio_t, cur, 1, wl, wh, 3, cfg);  // kind_code=3 Audio
        }
        // Target video (update=1) at cur
        append_vseg(out, 0, target_video_t, target_latent_h, target_latent_w,
                    cur, 1, 4, cfg);   // kind_code=4 Video

        out.latent_t = target_video_t;
        out.lat_h_pad = hp;
        out.lat_w_pad = wp;
        out.audio_t = target_audio_t;
        return true;
    };

    if (!build_one(out_pos)) return false;
    if (out_neg) {
        string local_err;
        if (!build_one(*out_neg)) {
            if (err_neg) *err_neg = local_err;
            return fail(err, local_err.empty() ? "neg layout build failed" : local_err);
        }
    }
    return true;
}

}  // namespace xpu_preprocess
