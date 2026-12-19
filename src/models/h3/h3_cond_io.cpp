#include "models/h3/h3_cond_io.hpp"
#include "r9700/safetensors_writer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace r9700::models::h3 {

namespace {

bool parse_i64_str(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const long long val = std::strtoll(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool parse_i32_str(const std::string& s, int32_t& out) {
    int64_t v = 0;
    if (!parse_i64_str(s, v)) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_f32_str(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const float val = std::strtof(s.c_str(), &endp);
    if (endp == s.c_str() || *endp != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool parse_bool_str(const std::string& s, bool& out) {
    if (s == "1" || s == "true" || s == "True" || s == "TRUE") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "False" || s == "FALSE") {
        out = false;
        return true;
    }
    return false;
}

size_t shape_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) return 0;
        n *= static_cast<size_t>(d);
    }
    return n;
}

std::string format_f64_fixed(double v, int decimals = 3) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return std::string(buf);
}

} // namespace

bool H3CondIO::load_cond_in(
    const std::string& path,
    H3CondPackage& out_pkg,
    std::string* err) {
    out_pkg.reset();
    if (!out_pkg.mmap.open(path, err)) {
        return false;
    }
    const auto& st = out_pkg.mmap;
    const auto& md = st.metadata();

    auto read_opt_i64 = [&](const char* k, int64_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i64_str(it->second, dst)) {
            if (err) *err = std::string("Invalid integer metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_i32 = [&](const char* k, int32_t& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_i32_str(it->second, dst)) {
            if (err) *err = std::string("Invalid int32 metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_f32 = [&](const char* k, float& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_f32_str(it->second, dst)) {
            if (err) *err = std::string("Invalid float metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };
    auto read_opt_bool = [&](const char* k, bool& dst) -> bool {
        auto it = md.find(k);
        if (it == md.end()) return true;
        if (!parse_bool_str(it->second, dst)) {
            if (err) *err = std::string("Invalid bool metadata '") + k + "': " + it->second;
            return false;
        }
        return true;
    };

    if (!read_opt_i64("seed", out_pkg.meta.seed) ||
        !read_opt_i32("steps", out_pkg.meta.steps) ||
        !read_opt_f32("denoise", out_pkg.meta.denoise) ||
        !read_opt_f32("shift_v", out_pkg.meta.shift_v) ||
        !read_opt_f32("shift_a", out_pkg.meta.shift_a) ||
        !read_opt_i32("dense_steps", out_pkg.meta.dense_steps) ||
        !read_opt_f32("spark_topk", out_pkg.meta.spark_topk) ||
        !read_opt_bool("lock_audio", out_pkg.meta.lock_audio) ||
        !read_opt_i32("orig_t", out_pkg.meta.orig_t) ||
        !read_opt_i32("orig_h", out_pkg.meta.orig_h) ||
        !read_opt_i32("orig_w", out_pkg.meta.orig_w)) {
        return false;
    }
    if (auto it = md.find("stage"); it != md.end()) {
        out_pkg.meta.stage = it->second;
    }

    const bool has_num_cond_md = (md.find("num_cond_videos") != md.end());
    if (has_num_cond_md && !read_opt_i32("num_cond_videos", out_pkg.meta.num_cond_videos)) {
        return false;
    }
    const bool has_num_cond_aud_md = (md.find("num_cond_audios") != md.end());
    if (has_num_cond_aud_md && !read_opt_i32("num_cond_audios", out_pkg.meta.num_cond_audios)) {
        return false;
    }
    if (out_pkg.meta.steps <= 0) {
        if (err) *err = "cond_in metadata 'steps' must be > 0";
        return false;
    }
    if (out_pkg.meta.denoise <= 0.0f || out_pkg.meta.denoise > 1.0001f) {
        if (err) *err = "cond_in metadata 'denoise' out of range (0, 1]";
        return false;
    }
    if (out_pkg.meta.num_cond_videos < 0) {
        if (err) *err = "cond_in metadata 'num_cond_videos' must be >= 0";
        return false;
    }

    // 1. text_embeds: BF16 [L_txt, 5120] (also accept [1, L_txt, D_txt])
    if (!st.has("text_embeds")) {
        if (err) *err = "Missing required tensor 'text_embeds'";
        return false;
    }
    {
        const auto& e = st.at("text_embeds");
        if (e.dtype != DType::BF16) {
            if (err) *err = "'text_embeds' must have dtype BF16";
            return false;
        }
        if (e.shape.size() == 2) {
            out_pkg.text_len = static_cast<int32_t>(e.shape[0]);
            out_pkg.text_dim = static_cast<int32_t>(e.shape[1]);
        } else if (e.shape.size() == 3 && e.shape[0] == 1) {
            out_pkg.text_len = static_cast<int32_t>(e.shape[1]);
            out_pkg.text_dim = static_cast<int32_t>(e.shape[2]);
        } else {
            if (err) *err = "'text_embeds' must have shape [L_txt, D_txt] or [1, L_txt, D_txt]";
            return false;
        }
        if (out_pkg.text_len <= 0 || (out_pkg.text_dim != 5120 && out_pkg.text_dim != 5376)) {
            if (err) *err = "'text_embeds' has invalid dimensions (expected D_txt=5120 or 5376, L_txt>0)";
            return false;
        }
        out_pkg.text_embeds = static_cast<const __hip_bfloat16*>(e.host_ptr);
    }

    if (st.has("text_token_tags")) {
        const auto& e = st.at("text_token_tags");
        if (e.dtype != DType::I32) {
            if (err) *err = "'text_token_tags' must have dtype I32";
            return false;
        }
        const int64_t len = (e.shape.size() == 1) ? e.shape[0]
            : ((e.shape.size() == 2 && e.shape[0] == 1) ? e.shape[1] : -1);
        if (len != out_pkg.text_len) {
            if (err) *err = "'text_token_tags' length does not match text_embeds L_txt";
            return false;
        }
        out_pkg.text_token_tags = static_cast<const int32_t*>(e.host_ptr);
    }

    // 2. video_noise: F32 [1, 24, T, H, W]
    if (!st.has("video_noise")) {
        if (err) *err = "Missing required tensor 'video_noise'";
        return false;
    }
    {
        const auto& e = st.at("video_noise");
        if (e.dtype != DType::F32 || e.shape.size() != 5 || e.shape[0] != 1 || e.shape[1] != 24 ||
            e.shape[2] <= 0 || e.shape[3] <= 0 || e.shape[4] <= 0) {
            if (err) *err = "'video_noise' must be F32 with shape [1, 24, T, H, W] and T,H,W > 0";
            return false;
        }
        for (size_t i = 0; i < 5; ++i) out_pkg.video_shape[i] = e.shape[i];
        out_pkg.video_numel = shape_numel(e.shape);
        out_pkg.video_noise = static_cast<const float*>(e.host_ptr);
        if (out_pkg.meta.orig_t == 0) out_pkg.meta.orig_t = static_cast<int32_t>(e.shape[2]);
        if (out_pkg.meta.orig_h == 0) out_pkg.meta.orig_h = static_cast<int32_t>(e.shape[3]);
        if (out_pkg.meta.orig_w == 0) out_pkg.meta.orig_w = static_cast<int32_t>(e.shape[4]);
    }

    // 3. audio_noise: F32 [1, 32, 2, Ta]
    if (!st.has("audio_noise")) {
        if (err) *err = "Missing required tensor 'audio_noise'";
        return false;
    }
    {
        const auto& e = st.at("audio_noise");
        if (e.dtype != DType::F32 || e.shape.size() != 4 || e.shape[0] != 1 || e.shape[1] != 32 ||
            e.shape[2] != 2 || e.shape[3] <= 0) {
            if (err) *err = "'audio_noise' must be F32 with shape [1, 32, 2, Ta] and Ta > 0";
            return false;
        }
        for (size_t i = 0; i < 4; ++i) out_pkg.audio_shape[i] = e.shape[i];
        out_pkg.audio_numel = shape_numel(e.shape);
        out_pkg.audio_noise = static_cast<const float*>(e.host_ptr);
    }

    // 4. video_init / audio_init
    const bool require_video_init = (out_pkg.meta.denoise < 0.9999f);
    const bool require_audio_init = (out_pkg.meta.denoise < 0.9999f) || out_pkg.meta.lock_audio;
    if (st.has("video_init")) {
        const auto& e = st.at("video_init");
        if (e.dtype != DType::F32 || e.shape.size() != 5 ||
            e.shape[0] != out_pkg.video_shape[0] || e.shape[1] != out_pkg.video_shape[1] ||
            e.shape[2] != out_pkg.video_shape[2] || e.shape[3] != out_pkg.video_shape[3] ||
            e.shape[4] != out_pkg.video_shape[4]) {
            if (err) *err = "'video_init' must be F32 matching 'video_noise' shape";
            return false;
        }
        out_pkg.video_init = static_cast<const float*>(e.host_ptr);
    } else if (require_video_init) {
        if (err) *err = "Missing 'video_init' required when denoise < 1.0";
        return false;
    }

    if (st.has("audio_init")) {
        const auto& e = st.at("audio_init");
        if (e.dtype != DType::F32 || e.shape.size() != 4 ||
            e.shape[0] != out_pkg.audio_shape[0] || e.shape[1] != out_pkg.audio_shape[1] ||
            e.shape[2] != out_pkg.audio_shape[2] || e.shape[3] != out_pkg.audio_shape[3]) {
            if (err) *err = "'audio_init' must be F32 matching 'audio_noise' shape";
            return false;
        }
        out_pkg.audio_init = static_cast<const float*>(e.host_ptr);
    } else if (require_audio_init) {
        if (err) *err = "Missing 'audio_init' required when denoise < 1.0 or lock_audio=1";
        return false;
    }

    // 5. cond_video_0 .. cond_video_{K-1}
    if (!has_num_cond_md) {
        int32_t k = 0;
        while (st.has("cond_video_" + std::to_string(k))) {
            ++k;
        }
        out_pkg.meta.num_cond_videos = k;
    }
    out_pkg.cond_videos.reserve(static_cast<size_t>(out_pkg.meta.num_cond_videos));
    for (int32_t k = 0; k < out_pkg.meta.num_cond_videos; ++k) {
        const std::string key = "cond_video_" + std::to_string(k);
        if (!st.has(key)) {
            if (err) *err = "Missing condition video tensor '" + key + "' declared by num_cond_videos";
            return false;
        }
        const auto& e = st.at(key);
        if (e.dtype != DType::F32 || e.shape.size() != 5 || e.shape[0] != 1 || e.shape[1] != 24 ||
            e.shape[2] <= 0 || e.shape[3] <= 0 || e.shape[4] <= 0) {
            if (err) *err = "'" + key + "' must be F32 with shape [1, 24, Tc, Hc, Wc]";
            return false;
        }
        H3CondVideoView view;
        view.key = key;
        for (size_t i = 0; i < 5; ++i) view.shape[i] = e.shape[i];
        view.data = static_cast<const float*>(e.host_ptr);
        view.numel = shape_numel(e.shape);
        out_pkg.cond_videos.push_back(std::move(view));
    }

    // 5b. cond_audio_0 .. cond_audio_{Ka-1}
    if (!has_num_cond_aud_md) {
        int32_t ka = 0;
        while (st.has("cond_audio_" + std::to_string(ka))) {
            ++ka;
        }
        out_pkg.meta.num_cond_audios = ka;
    }
    out_pkg.cond_audios.reserve(static_cast<size_t>(out_pkg.meta.num_cond_audios));
    for (int32_t ka = 0; ka < out_pkg.meta.num_cond_audios; ++ka) {
        const std::string key = "cond_audio_" + std::to_string(ka);
        if (!st.has(key)) {
            if (err) *err = "Missing condition audio tensor '" + key + "' declared by num_cond_audios";
            return false;
        }
        const auto& e = st.at(key);
        if (e.dtype != DType::F32 || e.shape.size() != 4 || e.shape[0] != 1 || e.shape[1] != 32 ||
            e.shape[2] != 2 || e.shape[3] <= 0) {
            if (err) *err = "'" + key + "' must be F32 with shape [1, 32, 2, La]";
            return false;
        }
        H3CondAudioView view;
        view.key = key;
        for (size_t i = 0; i < 4; ++i) view.shape[i] = e.shape[i];
        view.data = static_cast<const float*>(e.host_ptr);
        view.numel = shape_numel(e.shape);
        out_pkg.cond_audios.push_back(std::move(view));
    }

    // 6. position_ids: F64 [S, 3]
    if (!st.has("position_ids")) {
        if (err) *err = "Missing required tensor 'position_ids'";
        return false;
    }
    {
        const auto& e = st.at("position_ids");
        if (e.dtype != DType::F64 || e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] != 3) {
            if (err) *err = "'position_ids' must be F64 with shape [S, 3] and S > 0";
            return false;
        }
        out_pkg.seq_len = static_cast<int32_t>(e.shape[0]);
        out_pkg.position_ids = static_cast<const double*>(e.host_ptr);
    }

    // 7. segments: I32 [n_seg, 4] ([start, stop, kind_code, sub_index])
    if (!st.has("segments")) {
        if (err) *err = "Missing required tensor 'segments'";
        return false;
    }
    {
        const auto& e = st.at("segments");
        if (e.dtype != DType::I32 || e.shape.size() != 2 || e.shape[0] <= 0 ||
            (e.shape[1] != 4 && e.shape[1] != 3)) {
            if (err) *err = "'segments' must be I32 with shape [n_seg, 4]";
            return false;
        }
        const int32_t n_seg = static_cast<int32_t>(e.shape[0]);
        const int32_t cols = static_cast<int32_t>(e.shape[1]);
        const auto* raw = static_cast<const int32_t*>(e.host_ptr);
        out_pkg.segments.resize(static_cast<size_t>(n_seg));
        for (int32_t i = 0; i < n_seg; ++i) {
            H3SegmentDesc seg;
            seg.start = raw[i * cols + 0];
            seg.stop = raw[i * cols + 1];
            seg.kind_code = raw[i * cols + 2];
            seg.sub_index = (cols == 4) ? raw[i * cols + 3] : 0;
            if (seg.start < 0 || seg.stop < seg.start || seg.stop > out_pkg.seq_len) {
                if (err) *err = "Segment row " + std::to_string(i) + " has out-of-range [start, stop) vs position_ids S";
                return false;
            }
            if (seg.kind_code < 0 || seg.kind_code > 4) {
                if (err) *err = "Segment row " + std::to_string(i) + " has invalid kind_code (expected 0..4)";
                return false;
            }
            out_pkg.segments[static_cast<size_t>(i)] = seg;
        }
    }

    // 8. sigmas: F32 [steps + 1]
    if (!st.has("sigmas")) {
        if (err) *err = "Missing required tensor 'sigmas'";
        return false;
    }
    {
        const auto& e = st.at("sigmas");
        if (e.dtype != DType::F32 || e.shape.size() != 1 || e.shape[0] < 2) {
            if (err) *err = "'sigmas' must be 1D F32 with length >= 2";
            return false;
        }
        if (has_num_cond_md || md.find("steps") != md.end()) {
            if (md.find("steps") != md.end() && e.shape[0] != static_cast<int64_t>(out_pkg.meta.steps) + 1) {
                if (err) {
                    *err = "'sigmas' length (" + std::to_string(e.shape[0]) +
                           ") does not match metadata steps + 1 (" +
                           std::to_string(out_pkg.meta.steps + 1) + ")";
                }
                return false;
            }
        }
        out_pkg.meta.steps = static_cast<int32_t>(e.shape[0] - 1);
        const auto* raw = static_cast<const float*>(e.host_ptr);
        out_pkg.sigmas.assign(raw, raw + e.shape[0]);
    }

    return true;
}

bool H3CondIO::save_latent_out(
    const std::string& path,
    const float* video_latent,
    const std::array<int64_t, 5>& video_shape,
    const float* audio_latent,
    const std::array<int64_t, 4>& audio_shape,
    const H3LatentOutMetadata& meta,
    std::string* err) {
    if (video_shape[0] != 1 || video_shape[1] != 24 ||
        video_shape[2] <= 0 || video_shape[3] <= 0 || video_shape[4] <= 0) {
        if (err) *err = "save_latent_out: invalid video_latent shape (expected [1, 24, T, H, W])";
        return false;
    }
    if (audio_shape[0] != 1 || audio_shape[1] != 32 ||
        audio_shape[2] != 2 || audio_shape[3] <= 0) {
        if (err) *err = "save_latent_out: invalid audio_latent shape (expected [1, 32, 2, Ta])";
        return false;
    }

    SafetensorsWriter writer;
    writer.add_metadata("dit_wall_ms", format_f64_fixed(meta.dit_wall_ms, 3));
    writer.add_metadata("adaln_precomp_ms", format_f64_fixed(meta.adaln_precomp_ms, 3));
    writer.add_metadata("lora_fold_ms", format_f64_fixed(meta.lora_fold_ms, 3));
    writer.add_metadata("peak_vram_mib", format_f64_fixed(meta.peak_vram_mib, 2));
    writer.add_metadata("steps", std::to_string(meta.steps));
    writer.add_metadata("reuse_kv", meta.reuse_kv ? "1" : "0");

    const std::vector<int64_t> v_shape(video_shape.begin(), video_shape.end());
    const std::vector<int64_t> a_shape(audio_shape.begin(), audio_shape.end());

    if (!writer.add_tensor("video_latent", DType::F32, v_shape, video_latent, false, err)) {
        return false;
    }
    if (!writer.add_tensor("audio_latent", DType::F32, a_shape, audio_latent, false, err)) {
        return false;
    }
    return writer.write_to_file(path, err);
}

} // namespace r9700::models::h3
