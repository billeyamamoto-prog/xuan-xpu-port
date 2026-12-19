#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace r9700;
using namespace r9700::models::h3;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            return false;                                                               \
        }                                                                               \
    } while (0)

__hip_bfloat16 f32_to_bf16(float v) {
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, sizeof(float));
    uint16_t bbits = static_cast<uint16_t>((fbits + 0x7fffU + ((fbits >> 16) & 1U)) >> 16);
    __hip_bfloat16 out{};
    std::memcpy(&out, &bbits, sizeof(uint16_t));
    return out;
}

bool synthesize_cond_fixtures(const std::filesystem::path& scratch_dir,
                              std::string& out_544p,
                              std::string& out_1088p) {
    std::error_code ec;
    std::filesystem::create_directories(scratch_dir, ec);
    std::string err;

    const int32_t l_txt = 24;
    const int32_t d_txt = 5120;
    std::vector<__hip_bfloat16> txt(static_cast<size_t>(l_txt * d_txt));
    std::vector<int32_t> tags(static_cast<size_t>(l_txt), 0);
    for (size_t i = 0; i < txt.size(); ++i) {
        txt[i] = f32_to_bf16(0.01f * static_cast<float>(i % 89));
    }
    for (int32_t i = 0; i < l_txt; ++i) tags[static_cast<size_t>(i)] = i % 3;

    std::vector<float> cv0(24 * 1 * 16 * 16, 0.25f);
    std::vector<float> cv1(24 * 1 * 16 * 20, -0.5f);

    H3CondAssembleInput in544{};
    in544.seed = 20261215;
    in544.steps = 8;
    in544.denoise = 1.0f;
    in544.shift_v = 12.0f;
    in544.shift_a = 3.0f;
    in544.dense_steps = 4;
    in544.spark_topk = 0.20f;
    in544.lock_audio = false;
    in544.stage = "544p";
    in544.orig_t = 12;
    in544.orig_h = 34;
    in544.orig_w = 60;
    in544.video_t = 12;
    in544.video_h = 34;
    in544.video_w = 60;
    in544.audio_t = 40;
    in544.text_embeds = txt.data();
    in544.text_len = l_txt;
    in544.text_dim = d_txt;
    in544.text_token_tags = tags.data();
    in544.cond_videos = {
        {"cond_video_0", {1, 24, 1, 16, 16}, cv0.data(), cv0.size()},
        {"cond_video_1", {1, 24, 1, 16, 20}, cv1.data(), cv1.size()},
    };

    out_544p = (scratch_dir / "cond_544p.safetensors").string();
    CHECK_TRUE(assemble_h3_cond_safetensors(out_544p, in544, &err),
               ("Failed to synthesize 544p cond safetensors: " + err).c_str());

    std::vector<float> v_init(24 * 6 * 68 * 120, 0.1f);
    std::vector<float> a_init(32 * 2 * 20, -0.2f);
    H3CondAssembleInput in1088{};
    in1088.seed = 20261215;
    in1088.steps = 4;
    in1088.denoise = 0.50f;
    in1088.shift_v = 12.0f;
    in1088.shift_a = 3.0f;
    in1088.dense_steps = 2;
    in1088.spark_topk = 0.20f;
    in1088.lock_audio = true;
    in1088.stage = "1088p";
    in1088.orig_t = 6;
    in1088.orig_h = 68;
    in1088.orig_w = 120;
    in1088.video_t = 6;
    in1088.video_h = 68;
    in1088.video_w = 120;
    in1088.audio_t = 20;
    in1088.text_embeds = txt.data();
    in1088.text_len = l_txt;
    in1088.text_dim = d_txt;
    in1088.video_init = v_init.data();
    in1088.video_init_numel = v_init.size();
    in1088.audio_init = a_init.data();
    in1088.audio_init_numel = a_init.size();

    out_1088p = (scratch_dir / "cond_1088p.safetensors").string();
    CHECK_TRUE(assemble_h3_cond_safetensors(out_1088p, in1088, &err),
               ("Failed to synthesize 1088p cond safetensors: " + err).c_str());
    return true;
}

bool verify_against_safetensors(const std::string& path) {
    SafetensorsMmap mmap;
    std::string err;
    CHECK_TRUE(mmap.open(path, &err), ("Failed to open " + path + ": " + err).c_str());

    CHECK_TRUE(mmap.has("text_embeds"), "Missing text_embeds");
    const auto& txt_e = mmap.at("text_embeds");
    CHECK_TRUE(txt_e.shape.size() == 2 || txt_e.shape.size() == 3, "Unexpected text_embeds rank");
    const int32_t text_len =
        static_cast<int32_t>(txt_e.shape.size() == 2 ? txt_e.shape[0] : txt_e.shape[1]);

    std::vector<std::array<int32_t, 3>> cond_video_shapes;
    for (int32_t idx = 0;; ++idx) {
        const std::string key = "cond_video_" + std::to_string(idx);
        if (!mmap.has(key)) {
            break;
        }
        const auto& cv = mmap.at(key);
        CHECK_TRUE(cv.shape.size() == 5, "cond_video must be 5D [B, C, Tc, Hc, Wc]");
        cond_video_shapes.push_back(
            {static_cast<int32_t>(cv.shape[2]),
             static_cast<int32_t>(cv.shape[3]),
             static_cast<int32_t>(cv.shape[4])});
    }
    const auto& meta = mmap.metadata();
    if (auto it = meta.find("num_cond_videos"); it != meta.end()) {
        CHECK_TRUE(
            static_cast<int32_t>(cond_video_shapes.size()) == std::stoi(it->second),
            "num_cond_videos metadata mismatch");
    }

    const std::string vid_key = mmap.has("video_noise") ? "video_noise" : "video_init";
    CHECK_TRUE(mmap.has(vid_key), "Missing target video tensor");
    const auto& vid_e = mmap.at(vid_key);
    CHECK_TRUE(vid_e.shape.size() == 5, "Target video tensor must be 5D");
    const std::array<int32_t, 3> video_shape{
        static_cast<int32_t>(vid_e.shape[2]),
        static_cast<int32_t>(vid_e.shape[3]),
        static_cast<int32_t>(vid_e.shape[4])};

    int32_t audio_t = 0;
    const std::string aud_key = mmap.has("audio_noise") ? "audio_noise" : "audio_init";
    if (mmap.has(aud_key)) {
        const auto& aud_e = mmap.at(aud_key);
        CHECK_TRUE(aud_e.shape.size() == 4, "Target audio tensor must be 4D");
        audio_t = static_cast<int32_t>(aud_e.shape[3]);
    }

    H3PackedLayout built;
    CHECK_TRUE(
        build_h3_packed_layout(
            text_len, cond_video_shapes, audio_t, video_shape, built, H3LayoutConfig{}, &err),
        ("build_h3_packed_layout failed: " + err).c_str());

    CHECK_TRUE(mmap.has("segments") && mmap.has("position_ids"), "Missing segments/position_ids");
    const auto& seg_e = mmap.at("segments");
    CHECK_TRUE(
        seg_e.dtype == DType::I32 && seg_e.shape.size() == 2 && seg_e.shape[1] == 4,
        "Invalid segments tensor header");
    const size_t n_seg = static_cast<size_t>(seg_e.shape[0]);
    CHECK_TRUE(built.segments.size() == n_seg, "Segment count mismatch");
    const auto* ref_seg = static_cast<const int32_t*>(seg_e.host_ptr);
    for (size_t i = 0; i < n_seg; ++i) {
        const auto& s = built.segments[i];
        CHECK_TRUE(
            s.start == ref_seg[i * 4 + 0] && s.stop == ref_seg[i * 4 + 1] &&
                s.kind_code == ref_seg[i * 4 + 2] && s.sub_index == ref_seg[i * 4 + 3],
            "Segment row mismatch");
    }

    const auto& pos_e = mmap.at("position_ids");
    CHECK_TRUE(
        pos_e.dtype == DType::F64 && pos_e.shape.size() == 2 && pos_e.shape[1] == 3,
        "Invalid position_ids tensor header");
    const int32_t ref_seq_len = static_cast<int32_t>(pos_e.shape[0]);
    CHECK_TRUE(built.seq_len == ref_seq_len, "seq_len mismatch");
    CHECK_TRUE(
        built.position_ids.size() == static_cast<size_t>(ref_seq_len) * 3U,
        "position_ids numel mismatch");

    const auto* ref_pos = static_cast<const double*>(pos_e.host_ptr);
    double max_abs_err = 0.0;
    for (size_t i = 0; i < built.position_ids.size(); ++i) {
        const double diff = std::abs(built.position_ids[i] - ref_pos[i]);
        max_abs_err = std::max(max_abs_err, diff);
    }
    std::printf(
        "[PASS] %s | seq_len=%d | n_seg=%zu | max_abs_err=%.3e\n",
        path.c_str(),
        built.seq_len,
        n_seg,
        max_abs_err);
    CHECK_TRUE(max_abs_err < 1e-12, "position_ids max_abs_err >= 1e-12");
    return true;
}

bool test_helpers_and_custom_h31() {
    CHECK_TRUE(align_frame_count(1) == 5, "align_frame_count(1)");
    CHECK_TRUE(align_frame_count(5) == 5, "align_frame_count(5)");
    CHECK_TRUE(align_frame_count(6) == 22, "align_frame_count(6)");
    CHECK_TRUE(align_frame_count(121) == 124, "align_frame_count(121)");
    CHECK_TRUE(video_latent_t(5) == 2, "video_latent_t(5)");
    CHECK_TRUE(video_latent_t(124) == 37, "video_latent_t(124)");
    const auto ts = temporal_shape(121);
    CHECK_TRUE(
        ts.frame_count == 124 && ts.video_latent_t == 37 && ts.audio_latent_t == 207,
        "temporal_shape(121) mismatch");

    const auto [rw1, rh1] = compute_match_ref_size(1920, 1080, 960, 544);
    CHECK_TRUE(rw1 % 32 == 0 && rh1 % 32 == 0 && rw1 == 960 && rh1 == 544, "match_ref 16:9");
    const auto [rw2, rh2] = compute_match_ref_size(400, 300, 960, 544);
    CHECK_TRUE(rw2 == 384 && rh2 == 288, "match_ref no-upscale banker rounding");

    const std::vector<std::array<int32_t, 3>> custom_conds{{1, 17, 31}, {6, 18, 32}};
    H3PackedLayout odd_layout;
    std::string err;
    CHECK_TRUE(
        build_h3_packed_layout(64, custom_conds, 0, {7, 17, 31}, odd_layout, H3LayoutConfig{}, &err),
        ("Custom odd/no-audio layout failed: " + err).c_str());
    CHECK_TRUE(odd_layout.seq_len == 2080 && odd_layout.segments.size() == 4, "Custom odd seq_len");
    const size_t vid_off = static_cast<size_t>(odd_layout.segments.back().start) * 3U;
    CHECK_TRUE(std::abs(odd_layout.position_ids[vid_off] - 95.0) < 1e-12, "Custom video cursor");

    H3LayoutConfig h31_cfg;
    h31_cfg.spatial_patch = 4;
    h31_cfg.audio_tracks_per_step = 4;
    h31_cfg.frame_per_token = {1, 2, 2, 2};
    h31_cfg.frame_rescale = 1.25;
    H3PackedLayout h31_layout;
    CHECK_TRUE(
        build_h3_packed_layout(32, {{{1, 13, 20}}}, 10, {5, 14, 24}, h31_layout, h31_cfg, &err),
        ("H3.1 parameterized layout failed: " + err).c_str());
    CHECK_TRUE(h31_layout.seq_len == 212 && h31_layout.segments.size() == 4, "H3.1 seq_len");

    std::vector<int32_t> refs;
    CHECK_TRUE(
        parse_h3_prompt_refs("Scene with @image_2 and @image_1 talking to @image_2.", 3, &refs, &err),
        err.c_str());
    CHECK_TRUE(refs == std::vector<int32_t>({1, 2}), "Parsed @image_ refs mismatch");

    const std::string fixture_rel = "tests/fixtures/bench_deng_prompt_en.txt";
    if (std::filesystem::exists(fixture_rel)) {
        std::string file_prompt;
        CHECK_TRUE(
            parse_h3_prompt_refs_from_file(fixture_rel, 3, file_prompt, &refs, &err),
            ("Prompt fixture parse failed: " + err).c_str());
        CHECK_TRUE(!file_prompt.empty(), "Loaded fixture prompt empty");
    }

    std::printf("[PASS] custom H3.1 layout + temporal/canvas helpers + prompt parser\n");
    return true;
}

bool test_boundary_rejections() {
    H3PackedLayout out;
    std::string err;
    CHECK_TRUE(!build_h3_packed_layout(0, {}, 10, {2, 16, 16}, out, {}, &err), "Must reject text_len=0");
    CHECK_TRUE(!build_h3_packed_layout(8, {}, -1, {2, 16, 16}, out, {}, &err), "Must reject audio_t<0");
    CHECK_TRUE(!build_h3_packed_layout(8, {}, 10, {0, 16, 16}, out, {}, &err), "Must reject T=0");
    CHECK_TRUE(
        !build_h3_packed_layout(8, {{{1, 0, 16}}}, 10, {2, 16, 16}, out, {}, &err),
        "Must reject Hc=0");
    H3LayoutConfig bad_cfg;
    bad_cfg.spatial_patch = 0;
    CHECK_TRUE(
        !build_h3_packed_layout(8, {}, 10, {2, 16, 16}, out, bad_cfg, &err),
        "Must reject patch=0");

    CHECK_TRUE(!parse_h3_prompt_refs("   \n\t ", 2, nullptr, &err), "Must reject whitespace prompt");
    CHECK_TRUE(!parse_h3_prompt_refs("Bad @image_0 ref", 2, nullptr, &err), "Must reject @image_0");
    CHECK_TRUE(!parse_h3_prompt_refs("Bad @image_3 ref", 2, nullptr, &err), "Must reject @image_3");
    CHECK_TRUE(!parse_h3_prompt_refs("Bad @image_x ref", 2, nullptr, &err), "Must reject @image_x");
    CHECK_TRUE(!parse_h3_prompt_refs("Bad <Picture 4>", 3, nullptr, &err), "Must reject <Picture 4>");
    CHECK_TRUE(
        !parse_h3_prompt_refs("/nonexistent/prompt_xyz.txt", 1, nullptr, &err, true),
        "Must reject missing prompt file");

    bool caught = false;
    try {
        (void)compute_match_ref_size(0, 512, 960, 544);
    } catch (const std::exception&) {
        caught = true;
    }
    CHECK_TRUE(caught, "Must throw on invalid compute_match_ref_size");

    std::printf("[PASS] boundary error rejections\n");
    return true;
}

}  // namespace

int main() {
    const std::filesystem::path scratch = r9700::default_scratch_dir("test_cond_builder_cpu");
    struct ScratchGuard {
        std::filesystem::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } guard{scratch};

    std::string cond_544p, cond_1088p;
    if (!synthesize_cond_fixtures(scratch, cond_544p, cond_1088p)) {
        return 1;
    }
    if (!verify_against_safetensors(cond_544p)) {
        return 1;
    }
    if (!verify_against_safetensors(cond_1088p)) {
        return 1;
    }
    if (!test_helpers_and_custom_h31()) {
        return 1;
    }
    if (!test_boundary_rejections()) {
        return 1;
    }
    std::printf("ALL COND BUILDER CPU TESTS PASSED.\n");
    return 0;
}
