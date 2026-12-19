#include "app/h3_twopass_handoff.hpp"

#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace r9700::app {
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
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return low.find("int4") != std::string::npos || low.find("awq") != std::string::npos || low.find("gptq") != std::string::npos;
}

bool inspect_no_forbidden_quant(const SafetensorsMmap& st, const char* label, std::string* err) {
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden_quant_token(mk) || has_forbidden_quant_token(mv)) {
            return set_err(err, std::string("stage2_handoff: forbidden INT4/AWQ/GPTQ metadata in ") + label);
        }
    }
    for (const auto& key : st.keys()) {
        if (has_forbidden_quant_token(key)) {
            return set_err(err, std::string("stage2_handoff: forbidden INT4/AWQ/GPTQ tensor key in ") + label);
        }
        const auto& e = st.at(key);
        if (e.dtype == DType::U8 && key.find("comfy_quant") != std::string::npos &&
            has_forbidden_quant_token(st.read_utf8_tensor(key))) {
            return set_err(err, std::string("stage2_handoff: forbidden INT4/AWQ/GPTQ comfy_quant in ") + label);
        }
    }
    return true;
}

float bf16_to_f32(__hip_bfloat16 v) {
    uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(uint16_t));
    const uint32_t fbits = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

bool all_finite_f32(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}

bool all_finite_bf16(const __hip_bfloat16* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(bf16_to_f32(p[i]))) return false;
    return true;
}

bool parse_i64_str(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const long long val = std::strtoll(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool paths_collide(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec;
    if (std::filesystem::exists(a, ec) && !ec && std::filesystem::exists(b, ec) && !ec) {
        return std::filesystem::equivalent(a, b, ec) && !ec;
    }
    return false;
}

} // namespace

bool build_stage2_cond_from_stage1(
    const Stage2HandoffRequest& req,
    Stage2HandoffResult* out_res,
    std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();

    if (req.stage1_cond_path.empty() || req.stage1_latent_path.empty() || req.out_stage2_cond_path.empty()) {
        return set_err(err, "stage2_handoff: stage1_cond_path, stage1_latent_path, and out_stage2_cond_path required");
    }
    if (req.cfg.stage.empty()) return set_err(err, "stage2_handoff: cfg.stage is empty");

    if (has_forbidden_quant_token(req.stage1_cond_path) || has_forbidden_quant_token(req.stage1_latent_path) ||
        has_forbidden_quant_token(req.out_stage2_cond_path) || has_forbidden_quant_token(req.stage_c_upscaled_path) ||
        has_forbidden_quant_token(req.stage_c_tensor_key) || has_forbidden_quant_token(req.cfg.stage)) {
        return set_err(err, "stage2_handoff: INT4/AWQ/GPTQ paths, keys, or stages are strictly forbidden");
    }
    if (paths_collide(req.out_stage2_cond_path, req.stage1_cond_path) ||
        paths_collide(req.out_stage2_cond_path, req.stage1_latent_path) ||
        paths_collide(req.out_stage2_cond_path, req.stage_c_upscaled_path)) {
        return set_err(err, "stage2_handoff: out_stage2_cond_path must not overwrite input safetensors");
    }
    if ((req.video_upscaled != nullptr) == (!req.stage_c_upscaled_path.empty())) {
        return set_err(err, "stage2_handoff: provide exactly one of video_upscaled pointer or stage_c_upscaled_path");
    }

    // 1. Load Stage 1 cond_544p.safetensors (dynamically supports H3 & H3.1+ hidden_size)
    SafetensorsMmap s1_st;
    if (!s1_st.open(req.stage1_cond_path, err) || !inspect_no_forbidden_quant(s1_st, "stage1_cond", err)) return false;

    int64_t s1_seed = 0;
    const auto& md = s1_st.metadata();
    if (auto it = md.find("seed"); it != md.end() && !parse_i64_str(it->second, s1_seed)) {
        return set_err(err, "stage2_handoff: invalid Stage 1 seed metadata");
    }
    if (!s1_st.has("text_embeds") || !s1_st.has("video_noise") || !s1_st.has("audio_noise")) {
        return set_err(err, "stage2_handoff: Stage 1 cond missing required text_embeds/video_noise/audio_noise");
    }

    int32_t text_len = 0, text_dim = 0;
    const auto& te = s1_st.at("text_embeds");
    if (te.dtype != DType::BF16) return set_err(err, "stage2_handoff: Stage 1 text_embeds must be BF16");
    if (te.shape.size() == 2) {
        text_len = static_cast<int32_t>(te.shape[0]);
        text_dim = static_cast<int32_t>(te.shape[1]);
    } else if (te.shape.size() == 3 && te.shape[0] == 1) {
        text_len = static_cast<int32_t>(te.shape[1]);
        text_dim = static_cast<int32_t>(te.shape[2]);
    } else {
        return set_err(err, "stage2_handoff: invalid Stage 1 text_embeds rank");
    }
    if (text_len <= 0 || text_dim <= 0) return set_err(err, "stage2_handoff: non-positive text_embeds shape");
    const size_t text_numel = static_cast<size_t>(text_len) * static_cast<size_t>(text_dim);
    const auto* text_embeds_ptr = static_cast<const __hip_bfloat16*>(te.host_ptr);
    if (te.nbytes() != text_numel * sizeof(__hip_bfloat16) || !all_finite_bf16(text_embeds_ptr, text_numel)) {
        return set_err(err, "stage2_handoff: Stage 1 text_embeds byte mismatch or contains NaN/Inf");
    }

    const int32_t* text_tags_ptr = nullptr;
    if (s1_st.has("text_token_tags")) {
        const auto& tte = s1_st.at("text_token_tags");
        const int64_t tag_len = (tte.shape.size() == 1) ? tte.shape[0]
                                : ((tte.shape.size() == 2 && tte.shape[0] == 1) ? tte.shape[1] : -1);
        if (tte.dtype != DType::I32 || tag_len != text_len ||
            tte.nbytes() != static_cast<size_t>(text_len) * sizeof(int32_t)) {
            return set_err(err, "stage2_handoff: invalid Stage 1 text_token_tags");
        }
        text_tags_ptr = static_cast<const int32_t*>(tte.host_ptr);
    }

    const auto& vn = s1_st.at("video_noise");
    if (vn.dtype != DType::F32 || vn.shape.size() != 5 || vn.shape[0] != 1 || vn.shape[1] != kVideoChannels ||
        vn.shape[2] <= 0 || vn.shape[3] <= 0 || vn.shape[4] <= 0) {
        return set_err(err, "stage2_handoff: invalid Stage 1 video_noise shape/dtype");
    }
    const std::array<int64_t, 5> s1_vshape{vn.shape[0], vn.shape[1], vn.shape[2], vn.shape[3], vn.shape[4]};
    const size_t s1_vnumel = static_cast<size_t>(kVideoChannels) * static_cast<size_t>(s1_vshape[2]) *
                             static_cast<size_t>(s1_vshape[3]) * static_cast<size_t>(s1_vshape[4]);

    const auto& an = s1_st.at("audio_noise");
    if (an.dtype != DType::F32 || an.shape.size() != 4 || an.shape[0] != 1 ||
        an.shape[1] != kAudioChannels || an.shape[2] != kAudioTracks || an.shape[3] <= 0) {
        return set_err(err, "stage2_handoff: invalid Stage 1 audio_noise shape/dtype");
    }

    int64_t num_cond_v = 0;
    if (auto it = md.find("num_cond_videos"); it != md.end()) {
        if (!parse_i64_str(it->second, num_cond_v) || num_cond_v < 0) {
            return set_err(err, "stage2_handoff: invalid Stage 1 num_cond_videos metadata");
        }
    } else {
        while (s1_st.has("cond_video_" + std::to_string(num_cond_v))) ++num_cond_v;
    }

    std::vector<models::h3::H3CondVideoView> cond_videos;
    std::vector<std::array<int32_t, 3>> cond_shapes;
    for (int64_t k = 0; k < num_cond_v; ++k) {
        const std::string ckey = "cond_video_" + std::to_string(k);
        if (!s1_st.has(ckey)) return set_err(err, "stage2_handoff: missing " + ckey);
        const auto& ce = s1_st.at(ckey);
        if (ce.dtype != DType::F32 || ce.shape.size() != 5 || ce.shape[0] != 1 || ce.shape[1] != kVideoChannels ||
            ce.shape[2] <= 0 || ce.shape[3] <= 0 || ce.shape[4] <= 0) {
            return set_err(err, "stage2_handoff: invalid shape/dtype for " + ckey);
        }
        const size_t cnumel = static_cast<size_t>(kVideoChannels) * static_cast<size_t>(ce.shape[2]) *
                              static_cast<size_t>(ce.shape[3]) * static_cast<size_t>(ce.shape[4]);
        const auto* cptr = static_cast<const float*>(ce.host_ptr);
        if (ce.nbytes() != cnumel * sizeof(float) || !all_finite_f32(cptr, cnumel)) {
            return set_err(err, "stage2_handoff: byte size mismatch or NaN/Inf in " + ckey);
        }
        cond_videos.push_back({ckey, {1, kVideoChannels, ce.shape[2], ce.shape[3], ce.shape[4]}, cptr, cnumel});
        cond_shapes.push_back({static_cast<int32_t>(ce.shape[2]),
                               static_cast<int32_t>(ce.shape[3]),
                               static_cast<int32_t>(ce.shape[4])});
    }

    // 2. Load Stage 1 latent_544p.safetensors (extract locked audio_latent)
    SafetensorsMmap s1_lat;
    if (!s1_lat.open(req.stage1_latent_path, err) || !inspect_no_forbidden_quant(s1_lat, "stage1_latent", err)) {
        return false;
    }
    if (!s1_lat.has("audio_latent")) return set_err(err, "stage2_handoff: missing 'audio_latent' in Stage 1 latent");

    const auto& a_entry = s1_lat.at("audio_latent");
    if (a_entry.dtype != DType::F32 || a_entry.shape.size() != 4 || a_entry.shape[0] != 1 ||
        a_entry.shape[1] != kAudioChannels || a_entry.shape[2] != kAudioTracks || a_entry.shape[3] != an.shape[3]) {
        return set_err(err, "stage2_handoff: Stage 1 audio_latent shape/dtype mismatch");
    }
    const size_t audio_numel =
        static_cast<size_t>(kAudioChannels) * static_cast<size_t>(kAudioTracks) * static_cast<size_t>(a_entry.shape[3]);
    const auto* audio_init_ptr = static_cast<const float*>(a_entry.host_ptr);
    if (a_entry.nbytes() != audio_numel * sizeof(float) || !all_finite_f32(audio_init_ptr, audio_numel)) {
        return set_err(err, "stage2_handoff: Stage 1 audio_latent byte mismatch or contains NaN/Inf");
    }
    if (s1_lat.has("video_latent")) {
        const auto& v1e = s1_lat.at("video_latent");
        if (v1e.dtype != DType::F32 || v1e.shape.size() != 5 ||
            v1e.shape[0] != s1_vshape[0] || v1e.shape[1] != s1_vshape[1] || v1e.shape[2] != s1_vshape[2] ||
            v1e.shape[3] != s1_vshape[3] || v1e.shape[4] != s1_vshape[4] ||
            v1e.nbytes() != s1_vnumel * sizeof(float) ||
            !all_finite_f32(static_cast<const float*>(v1e.host_ptr), s1_vnumel)) {
            return set_err(err, "stage2_handoff: Stage 1 video_latent invalid or contains NaN/Inf");
        }
    }

    // 3. Resolve Stage C 2x upscaled video latent
    SafetensorsMmap sc_mmap;
    const float* video_init_ptr = req.video_upscaled;
    std::array<int64_t, 5> v2_shape = req.video_upscaled_shape;
    if (!req.stage_c_upscaled_path.empty()) {
        if (!sc_mmap.open(req.stage_c_upscaled_path, err) ||
            !inspect_no_forbidden_quant(sc_mmap, "stage_c_upscaled", err)) {
            return false;
        }
        std::string vkey = req.stage_c_tensor_key.empty()
                               ? (sc_mmap.has("video_upscaled") ? "video_upscaled"
                                                                : (sc_mmap.has("video_latent") ? "video_latent" : ""))
                               : req.stage_c_tensor_key;
        if (vkey.empty() || !sc_mmap.has(vkey)) {
            return set_err(err, "stage2_handoff: missing upscaled video tensor in stage_c_upscaled_path");
        }
        const auto& ve = sc_mmap.at(vkey);
        if (ve.dtype != DType::F32 || ve.shape.size() != 5) {
            return set_err(err, "stage2_handoff: Stage C tensor must be 5D F32 [1, 24, T, H, W]");
        }
        v2_shape = {ve.shape[0], ve.shape[1], ve.shape[2], ve.shape[3], ve.shape[4]};
        const size_t exp_nbytes = static_cast<size_t>(std::max<int64_t>(0, v2_shape[0])) *
                                  static_cast<size_t>(std::max<int64_t>(0, v2_shape[1])) *
                                  static_cast<size_t>(std::max<int64_t>(0, v2_shape[2])) *
                                  static_cast<size_t>(std::max<int64_t>(0, v2_shape[3])) *
                                  static_cast<size_t>(std::max<int64_t>(0, v2_shape[4])) * sizeof(float);
        if (ve.nbytes() != exp_nbytes) return set_err(err, "stage2_handoff: Stage C tensor byte size mismatch");
        video_init_ptr = static_cast<const float*>(ve.host_ptr);
    }

    if (v2_shape[0] != 1 || v2_shape[1] != kVideoChannels ||
        v2_shape[2] <= 0 || v2_shape[3] <= 0 || v2_shape[4] <= 0) {
        return set_err(err, "stage2_handoff: invalid video_upscaled shape");
    }
    if (req.cfg.enforce_2x_spatial &&
        (v2_shape[2] != s1_vshape[2] || v2_shape[3] != s1_vshape[3] * 2 || v2_shape[4] != s1_vshape[4] * 2)) {
        return set_err(err, "stage2_handoff: Stage C video_upscaled shape must equal [1, 24, T1, 2*H1, 2*W1]");
    }
    const size_t v2_numel = static_cast<size_t>(kVideoChannels) * static_cast<size_t>(v2_shape[2]) *
                            static_cast<size_t>(v2_shape[3]) * static_cast<size_t>(v2_shape[4]);
    if (!all_finite_f32(video_init_ptr, v2_numel)) {
        return set_err(err, "stage2_handoff: Stage C video_upscaled contains NaN or Inf");
    }

    // 4. Assemble Stage 2 cond_1088p.safetensors
    const int32_t vt = static_cast<int32_t>(v2_shape[2]);
    const int32_t vh = static_cast<int32_t>(v2_shape[3]);
    const int32_t vw = static_cast<int32_t>(v2_shape[4]);
    const int32_t audio_t = static_cast<int32_t>(a_entry.shape[3]);
    const int64_t seed = (req.cfg.seed_override >= 0) ? req.cfg.seed_override : (s1_seed + req.cfg.seed_offset);

    models::h3::H3CondAssembleInput in;
    in.seed = seed; in.steps = req.cfg.steps; in.denoise = req.cfg.denoise;
    in.shift_v = req.cfg.shift_v; in.shift_a = req.cfg.shift_a;
    in.dense_steps = req.cfg.dense_steps; in.spark_topk = req.cfg.spark_topk;
    in.lock_audio = req.cfg.lock_audio; in.stage = req.cfg.stage;
    in.orig_t = (req.orig_t > 0) ? req.orig_t : vt;
    in.orig_h = (req.orig_h > 0) ? req.orig_h : vh;
    in.orig_w = (req.orig_w > 0) ? req.orig_w : vw;
    in.video_t = vt; in.video_h = vh; in.video_w = vw; in.audio_t = audio_t;
    in.text_embeds = text_embeds_ptr; in.text_len = text_len; in.text_dim = text_dim;
    in.text_token_tags = text_tags_ptr;
    in.cond_videos = std::move(cond_videos);
    in.video_init = video_init_ptr; in.video_init_numel = v2_numel;
    in.audio_init = audio_init_ptr; in.audio_init_numel = audio_numel;
    in.layout_cfg = req.cfg.layout_cfg;

    if (!models::h3::assemble_h3_cond_safetensors(req.out_stage2_cond_path, in, err)) return false;

    if (out_res) {
        models::h3::H3PackedLayout layout;
        const auto lcfg = req.cfg.layout_cfg.value_or(models::h3::H3LayoutConfig{});
        if (!models::h3::build_h3_packed_layout(text_len, cond_shapes, audio_t, {vt, vh, vw}, layout, lcfg, err)) {
            return false;
        }
        out_res->seed = seed;
        out_res->text_len = text_len;
        out_res->text_dim = text_dim;
        out_res->num_cond_videos = static_cast<int32_t>(num_cond_v);
        out_res->stage1_video_shape = s1_vshape;
        out_res->stage2_video_shape = v2_shape;
        out_res->audio_shape = {1, kAudioChannels, kAudioTracks, audio_t};
        out_res->seq_len = layout.seq_len;
        out_res->num_segments = static_cast<int32_t>(layout.segments.size());
        out_res->elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool build_stage2_cond_from_stage1(
    const std::string& stage1_cond_path,
    const std::string& stage1_latent_path,
    const float* video_upscaled,
    const std::array<int64_t, 5>& video_upscaled_shape,
    const std::string& out_stage2_cond_path,
    Stage2HandoffResult* out_res,
    std::string* err,
    const Stage2HandoffConfig& cfg) {
    Stage2HandoffRequest req{stage1_cond_path, stage1_latent_path, out_stage2_cond_path,
                             video_upscaled, video_upscaled_shape, "", "", 0, 0, 0, cfg};
    return build_stage2_cond_from_stage1(req, out_res, err);
}

} // namespace r9700::app
