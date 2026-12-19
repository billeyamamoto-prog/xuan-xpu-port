#include "models/h3/h3_cond_assembler.hpp"
#include "r9700/safetensors_writer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace r9700::models::h3 {
namespace {

constexpr int64_t kVideoChannels = 24;
constexpr int64_t kAudioChannels = 32;
constexpr int64_t kAudioTracks = 2;

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool has_forbidden_quant_token(const std::string& s) {
    std::string low = s;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return low.find("int4") != std::string::npos ||
           low.find("awq") != std::string::npos ||
           low.find("gptq") != std::string::npos;
}

float bf16_to_f32(__hip_bfloat16 v) {
    uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(uint16_t));
    uint32_t fbits = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

bool all_finite_f32(const float* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

bool all_finite_bf16(const __hip_bfloat16* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(bf16_to_f32(data[i]))) return false;
    }
    return true;
}

// Portable, platform-independent SplitMix64 + xoshiro256** + IEEE-754 Box-Muller.
struct DeterministicRng {
    uint64_t s[4]{};

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit DeterministicRng(uint64_t seed) {
        uint64_t st = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(st);
    }

    uint64_t next_u64() {
        const uint64_t result = ((s[1] * 5ULL) << 7 | ((s[1] * 5ULL) >> 57)) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return result;
    }

    void fill_normal_f32(float* dst, size_t n) {
        constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        size_t i = 0;
        while (i < n) {
            const uint64_t r0 = next_u64();
            const uint64_t r1 = next_u64();
            const double u1 = (static_cast<double>(r0 >> 11) + 0.5) * kInv2Pow53;
            const double u2 = static_cast<double>(r1 >> 11) * (kInv2Pow53 * kTwoPi);
            const double mag = std::sqrt(-2.0 * std::log(u1));
            dst[i++] = static_cast<float>(mag * std::cos(u2));
            if (i < n) {
                dst[i++] = static_cast<float>(mag * std::sin(u2));
            }
        }
    }
};

std::string fmt_f32(float v) {
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    return oss.str();
}

} // namespace

bool prepare_av_noise_f32(
    int64_t seed,
    float* out_video_noise,
    size_t video_numel,
    float* out_audio_noise,
    size_t audio_numel,
    bool lock_audio,
    std::string* err) {
    if (video_numel == 0 || audio_numel == 0) {
        return set_err(err, "prepare_av_noise_f32: video_numel and audio_numel must be > 0");
    }
    if (!out_video_noise || !out_audio_noise) {
        return set_err(err, "prepare_av_noise_f32: output pointers must not be null");
    }
    DeterministicRng rng(static_cast<uint64_t>(seed));
    rng.fill_normal_f32(out_video_noise, video_numel);
    if (lock_audio) {
        std::fill_n(out_audio_noise, audio_numel, 0.0f);
    } else {
        rng.fill_normal_f32(out_audio_noise, audio_numel);
    }
    return true;
}

bool prepare_av_noise_f32(
    int64_t seed,
    size_t video_numel,
    size_t audio_numel,
    bool lock_audio,
    std::vector<float>& out_video_noise,
    std::vector<float>& out_audio_noise,
    std::string* err) {
    if (video_numel == 0 || audio_numel == 0) {
        return set_err(err, "prepare_av_noise_f32: video_numel and audio_numel must be > 0");
    }
    out_video_noise.resize(video_numel);
    out_audio_noise.resize(audio_numel);
    return prepare_av_noise_f32(
        seed, out_video_noise.data(), video_numel, out_audio_noise.data(), audio_numel, lock_audio, err);
}

bool assemble_h3_cond_safetensors(
    const std::string& out_path,
    const H3CondAssembleInput& in,
    std::string* err) {
    if (out_path.empty()) return set_err(err, "assemble_h3_cond: out_path is empty");
    if (in.stage.empty()) return set_err(err, "assemble_h3_cond: stage is empty");
    if (has_forbidden_quant_token(out_path) || has_forbidden_quant_token(in.stage)) {
        return set_err(err, "assemble_h3_cond: INT4/AWQ/GPTQ paths or stages are forbidden");
    }
    if (in.steps <= 0) return set_err(err, "assemble_h3_cond: steps must be > 0");
    if (!std::isfinite(in.denoise) || in.denoise <= 0.0f || in.denoise > 1.0f) {
        return set_err(err, "assemble_h3_cond: denoise must be finite and in (0, 1]");
    }
    if (!std::isfinite(in.shift_v) || in.shift_v <= 0.0f || !std::isfinite(in.shift_a) || in.shift_a <= 0.0f) {
        return set_err(err, "assemble_h3_cond: shift_v and shift_a must be finite and > 0");
    }
    if (in.dense_steps < 0) return set_err(err, "assemble_h3_cond: dense_steps must be >= 0");
    if (!std::isfinite(in.spark_topk) || in.spark_topk <= 0.0f || in.spark_topk > 1.0f) {
        return set_err(err, "assemble_h3_cond: spark_topk must be finite and in (0, 1]");
    }
    if (in.orig_t <= 0 || in.orig_h <= 0 || in.orig_w <= 0 || in.audio_t <= 0) {
        return set_err(err, "assemble_h3_cond: orig_t/orig_h/orig_w/audio_t must be > 0");
    }
    const int32_t vt = (in.video_t > 0) ? in.video_t : in.orig_t;
    const int32_t vh = (in.video_h > 0) ? in.video_h : in.orig_h;
    const int32_t vw = (in.video_w > 0) ? in.video_w : in.orig_w;
    if (in.video_t < 0 || in.video_h < 0 || in.video_w < 0) {
        return set_err(err, "assemble_h3_cond: negative video_t/h/w");
    }
    if (in.text_len <= 0 || in.text_dim <= 0 || !in.text_embeds) {
        return set_err(err, "assemble_h3_cond: text_embeds must be non-null with positive shape");
    }
    const size_t text_numel = static_cast<size_t>(in.text_len) * static_cast<size_t>(in.text_dim);
    if (!all_finite_bf16(in.text_embeds, text_numel)) {
        return set_err(err, "assemble_h3_cond: text_embeds contains NaN or Inf");
    }

    const size_t video_numel =
        static_cast<size_t>(kVideoChannels) * static_cast<size_t>(vt) * static_cast<size_t>(vh) * static_cast<size_t>(vw);
    const size_t audio_numel =
        static_cast<size_t>(kAudioChannels) * static_cast<size_t>(kAudioTracks) * static_cast<size_t>(in.audio_t);

    const bool need_video_init = (in.denoise < 0.9999f);
    const bool need_audio_init = (in.denoise < 0.9999f) || in.lock_audio;
    if (need_video_init) {
        if (!in.video_init) return set_err(err, "assemble_h3_cond: video_init required when denoise < 0.9999");
        if (in.video_init_numel != 0 && in.video_init_numel != video_numel) {
            return set_err(err, "assemble_h3_cond: video_init_numel mismatch");
        }
        if (!all_finite_f32(in.video_init, video_numel)) {
            return set_err(err, "assemble_h3_cond: video_init contains NaN or Inf");
        }
    } else if (in.video_init != nullptr) {
        return set_err(err, "assemble_h3_cond: unexpected video_init when denoise >= 0.9999");
    }

    if (need_audio_init) {
        if (!in.audio_init) {
            return set_err(err, "assemble_h3_cond: audio_init required when denoise < 0.9999 or lock_audio");
        }
        if (in.audio_init_numel != 0 && in.audio_init_numel != audio_numel) {
            return set_err(err, "assemble_h3_cond: audio_init_numel mismatch");
        }
        if (!all_finite_f32(in.audio_init, audio_numel)) {
            return set_err(err, "assemble_h3_cond: audio_init contains NaN or Inf");
        }
    } else if (in.audio_init != nullptr) {
        return set_err(err, "assemble_h3_cond: unexpected audio_init when denoise >= 0.9999 and !lock_audio");
    }

    std::vector<std::array<int32_t, 3>> cond_shapes;
    cond_shapes.reserve(in.cond_videos.size());
    for (size_t i = 0; i < in.cond_videos.size(); ++i) {
        const auto& cv = in.cond_videos[i];
        if (!cv.key.empty() && has_forbidden_quant_token(cv.key)) {
            return set_err(err, "assemble_h3_cond: cond_video key contains forbidden quant token");
        }
        if (cv.shape[0] != 1 || cv.shape[1] != kVideoChannels ||
            cv.shape[2] <= 0 || cv.shape[3] <= 0 || cv.shape[4] <= 0 || !cv.data) {
            return set_err(err, "assemble_h3_cond: invalid cond_video shape or null data");
        }
        const size_t expected =
            static_cast<size_t>(kVideoChannels) * static_cast<size_t>(cv.shape[2]) *
            static_cast<size_t>(cv.shape[3]) * static_cast<size_t>(cv.shape[4]);
        if (cv.numel != 0 && cv.numel != expected) {
            return set_err(err, "assemble_h3_cond: cond_video numel mismatch");
        }
        if (!all_finite_f32(cv.data, expected)) {
            return set_err(err, "assemble_h3_cond: cond_video contains NaN or Inf");
        }
        cond_shapes.push_back({
            static_cast<int32_t>(cv.shape[2]),
            static_cast<int32_t>(cv.shape[3]),
            static_cast<int32_t>(cv.shape[4]),
        });
    }

    H3PackedLayout layout;
    const H3LayoutConfig lcfg = in.layout_cfg.value_or(H3LayoutConfig{});
    if (!build_h3_packed_layout(in.text_len, cond_shapes, in.audio_t, {vt, vh, vw}, layout, lcfg, err)) {
        return false;
    }

    const std::vector<float> sigmas = build_simple_sigmas(in.steps, in.denoise, in.shift_v);
    if (static_cast<int32_t>(sigmas.size()) != in.steps + 1) {
        return set_err(err, "assemble_h3_cond: build_simple_sigmas produced unexpected length");
    }

    std::vector<float> video_noise;
    std::vector<float> audio_noise;
    if (!prepare_av_noise_f32(in.seed, video_numel, audio_numel, in.lock_audio, video_noise, audio_noise, err)) {
        return false;
    }

    std::vector<int32_t> seg_flat;
    seg_flat.reserve(layout.segments.size() * 4);
    for (const auto& s : layout.segments) {
        seg_flat.push_back(s.start);
        seg_flat.push_back(s.stop);
        seg_flat.push_back(s.kind_code);
        seg_flat.push_back(s.sub_index);
    }

    SafetensorsWriter writer;
    writer.add_metadata("seed", std::to_string(in.seed));
    writer.add_metadata("steps", std::to_string(in.steps));
    writer.add_metadata("denoise", fmt_f32(in.denoise));
    writer.add_metadata("shift_v", fmt_f32(in.shift_v));
    writer.add_metadata("shift_a", fmt_f32(in.shift_a));
    writer.add_metadata("dense_steps", std::to_string(in.dense_steps));
    writer.add_metadata("spark_topk", fmt_f32(in.spark_topk));
    writer.add_metadata("lock_audio", in.lock_audio ? "true" : "false");
    writer.add_metadata("num_cond_videos", std::to_string(in.cond_videos.size()));
    writer.add_metadata("orig_t", std::to_string(in.orig_t));
    writer.add_metadata("orig_h", std::to_string(in.orig_h));
    writer.add_metadata("orig_w", std::to_string(in.orig_w));
    writer.add_metadata("stage", in.stage);

    auto add_t = [&](const std::string& name, DType dt, const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        return writer.add_tensor(name, dt, shape, ptr, nbytes, false, err);
    };
    if (!add_t("text_embeds", DType::BF16, {in.text_len, in.text_dim}, in.text_embeds, text_numel * sizeof(__hip_bfloat16))) return false;
    if (in.text_token_tags &&
        !add_t("text_token_tags", DType::I32, {in.text_len}, in.text_token_tags, static_cast<size_t>(in.text_len) * sizeof(int32_t))) {
        return false;
    }
    if (!add_t("video_noise", DType::F32, {1, kVideoChannels, vt, vh, vw}, video_noise.data(), video_numel * sizeof(float))) return false;
    if (!add_t("audio_noise", DType::F32, {1, kAudioChannels, kAudioTracks, in.audio_t}, audio_noise.data(), audio_numel * sizeof(float))) return false;
    if (need_video_init &&
        !add_t("video_init", DType::F32, {1, kVideoChannels, vt, vh, vw}, in.video_init, video_numel * sizeof(float))) {
        return false;
    }
    if (need_audio_init &&
        !add_t("audio_init", DType::F32, {1, kAudioChannels, kAudioTracks, in.audio_t}, in.audio_init, audio_numel * sizeof(float))) {
        return false;
    }
    for (size_t i = 0; i < in.cond_videos.size(); ++i) {
        const auto& cv = in.cond_videos[i];
        const size_t bytes = static_cast<size_t>(kVideoChannels) * static_cast<size_t>(cv.shape[2]) *
                             static_cast<size_t>(cv.shape[3]) * static_cast<size_t>(cv.shape[4]) * sizeof(float);
        if (!add_t("cond_video_" + std::to_string(i), DType::F32,
                   {cv.shape[0], cv.shape[1], cv.shape[2], cv.shape[3], cv.shape[4]}, cv.data, bytes)) {
            return false;
        }
    }
    if (!add_t("position_ids", DType::F64, {layout.seq_len, 3}, layout.position_ids.data(), layout.position_ids.size() * sizeof(double))) return false;
    if (!add_t("segments", DType::I32, {static_cast<int64_t>(layout.segments.size()), 4}, seg_flat.data(), seg_flat.size() * sizeof(int32_t))) return false;
    if (!add_t("sigmas", DType::F32, {static_cast<int64_t>(sigmas.size())}, sigmas.data(), sigmas.size() * sizeof(float))) return false;

    return writer.write_to_file(out_path, err);
}

} // namespace r9700::models::h3
