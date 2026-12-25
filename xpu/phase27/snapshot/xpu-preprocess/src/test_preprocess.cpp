// test_preprocess.cpp — host C++20 unit test driver for xpu-preprocess.
// Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
#include "preprocess_xpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace xpu_preprocess;
using std::string;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// compute_ref_image_size
// ---------------------------------------------------------------------------
static void test_ref_image_size() {
    section("compute_ref_image_size");
    string err;

    // Max: scale = 2048 / short_edge = 2048/2160 = 0.94815 (matches xuan
    // compute_h3_ref_image_size: H3_REF_IMAGE_MAX_SHORT_EDGE 2048 on the short
    // edge); 4096*0.94815=3884 -> align x32 nearest = 3872; 2160*0.94815=2048.
    auto r = compute_ref_image_size(4096, 2160, 1344, 768, RefImageSizeMode::Max, 32, &err);
    check(r.first == 3872 && r.second == 2048, "Max 4096x2160 -> 3872x2048 (short edge 2048)");

    // Match: downscale to target area, never upscale. 4096x2160 into 1344x768:
    // scale = sqrt(1344*768/(4096*2160)) = sqrt(1032192/8847360) = sqrt(0.11667) = 0.34156
    // 4096*0.34156=1399, 2160*0.34156=737 -> align x32
    r = compute_ref_image_size(4096, 2160, 1344, 768, RefImageSizeMode::Match, 32, &err);
    check(r.first > 0 && r.second > 0 && err.empty(), "Match downscale positive dims");

    // Never upscale: tiny image into huge target -> keep original (aligned up)
    r = compute_ref_image_size(100, 100, 2048, 2048, RefImageSizeMode::Match, 32, &err);
    // scale=1 (never upscale), then x32 nearest align (align_h3_canvas_dim): 100 -> 96.
    check(r.first == 96 && r.second == 96 && r.first % 32 == 0 && r.second % 32 == 0,
          "Match never upscale x32 align (96)");

    // Max never upscale either
    r = compute_ref_image_size(100, 100, 2048, 2048, RefImageSizeMode::Max, 32, &err);
    check(r.first == 96 && r.second == 96, "Max never upscale small image (96, x32 nearest)");

    // Invalid dims -> err, zeros
    r = compute_ref_image_size(0, 100, 2048, 2048, RefImageSizeMode::Max, 32, &err);
    check(r.first == 0 && r.second == 0 && !err.empty(), "invalid dims -> error");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// sample_ref_video
// ---------------------------------------------------------------------------
static void test_sample_ref_video() {
    section("sample_ref_video");
    string err;

    auto s = sample_ref_video(5, 124, 24.0, &err);
    // xuan: cf = rf < 5 ? 1 : 17*((rf-5)/17)+5 ; vt = rf < 5 ? 1 : 2+5*((rf-5)/17).
    // rf = 5 -> k=0 -> cf=5, latent_t=2 (not a still; still is rf<5).
    check(s.sampled_frames == 5 && s.latent_t == 2 && err.empty(),
          "5 frames -> cf=5, latent_t=2 (k=0)");
    check(!s.qwen_timestamps_sec.empty(), "qwen timestamps non-empty");

    s = sample_ref_video(124, 124, 24.0, &err);
    // cf=124, k=(124-5)/17=7, cf=17*7+5=124, latent_t=2+5*7=37
    check(s.sampled_frames == 124 && s.latent_t == 37, "124 -> latent_t=37");

    s = sample_ref_video(243, 243, 24.0, &err);
    // k=(243-5)/17=14, cf=243, latent_t=2+70=72
    check(s.sampled_frames == 243 && s.latent_t == 72, "243 -> latent_t=72");

    s = sample_ref_video(30, 124, 24.0, &err);
    // cf=min(30,124)=30, k=(30-5)/17=1, cf=22, latent_t=7
    check(s.sampled_frames == 22 && s.latent_t == 7, "30 clamped to 22, latent_t=7");

    s = sample_ref_video(3, 124, 24.0, &err);
    // cf=3<5 -> 1 still, latent_t=1
    check(s.sampled_frames == 1 && s.latent_t == 1, "3 -> 1 still");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// prep_audio_latent
// ---------------------------------------------------------------------------
static void test_audio_prep() {
    section("prep_audio_latent");
    string err;

    std::vector<float> in(64 * 10, 1.0f);  // [1,32,2,10]
    auto a = prep_audio_latent(in.data(), 10, 10, &err);
    check(a.out_t == 10 && a.latent.size() == 64 * 10 && err.empty(), "pad/trim identity");

    // Trim: 10 -> 5
    a = prep_audio_latent(in.data(), 10, 5, &err);
    check(a.out_t == 5 && a.latent.size() == 64 * 5, "trim 10->5");
    bool all_one = true;
    for (size_t i = 0; i < a.latent.size(); ++i) if (a.latent[i] != 1.0f) all_one = false;
    check(all_one, "trim keeps first 5 (all 1.0)");

    // Pad: 5 -> 10
    std::vector<float> in5(64 * 5, 2.0f);
    a = prep_audio_latent(in5.data(), 5, 10, &err);
    check(a.out_t == 10 && a.latent.size() == 64 * 10, "pad 5->10");
    bool padded = true;
    for (int32_t c = 0; c < 64; ++c) {
        for (int32_t t = 5; t < 10; ++t) {
            if (a.latent[static_cast<size_t>(c) * 10 + t] != 0.0f) padded = false;
        }
    }
    check(padded, "pad zeros silence");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// parse_prompt_tags / validate_prompt_tags
// ---------------------------------------------------------------------------
static void test_prompt_tags() {
    section("parse_prompt_tags");
    string err;

    TagRefs tr;
    bool ok = parse_prompt_tags("<Picture 1> and <Video 2>", 2, 3, 1, tr, &err);
    check(ok && err.empty(), "parse basic tags");
    check(tr.pictures.size() == 1 && tr.pictures[0] == 1, "picture ordinal 1");
    check(tr.videos.size() == 1 && tr.videos[0] == 2, "video ordinal 2");
    check(tr.audios.empty(), "no audio tags");

    // Short form @image_
    ok = parse_prompt_tags("@image_3 @video_1 @audio_2", 3, 2, 2, tr, &err);
    check(ok && tr.pictures.size() == 1 && tr.pictures[0] == 3 &&
              tr.videos.size() == 1 && tr.videos[0] == 1 &&
              tr.audios.size() == 1 && tr.audios[0] == 2, "short form tags");

    // Out of range -> err
    ok = parse_prompt_tags("<Picture 5>", 2, 1, 1, tr, &err);
    check(!ok && !err.empty(), "out-of-range picture -> err");

    // Malformed -> err (no digit)
    ok = parse_prompt_tags("<Picture >", 1, 1, 1, tr, &err);
    check(!ok && !err.empty(), "malformed <Picture> -> err");

    // Negative ordinal (count from end) accepted at parse, range-checked by limit
    ok = parse_prompt_tags("<Picture -1>", 2, 1, 1, tr, &err);
    check(ok && tr.pictures.size() == 1 && tr.pictures[0] == 1, "negative ordinal abs value");

    // Dedup + sort
    ok = parse_prompt_tags("<Picture 2> <Picture 1> <Picture 2>", 2, 1, 1, tr, &err);
    check(ok && tr.pictures.size() == 2 && tr.pictures[0] == 1 && tr.pictures[1] == 2,
          "dedup + sort");

    // validate wrapper (clear err first: the earlier negative cases set it)
    err.clear();
    ok = validate_prompt_tags("<Picture 1>", 1, 1, 1, &err);
    check(ok && err.empty(), "validate valid");
    ok = validate_prompt_tags("<Picture 2>", 1, 1, 1, &err);
    check(!ok && !err.empty(), "validate rejects out-of-range");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// resolve_multimodal_refs + build_packed_layout
// ---------------------------------------------------------------------------
static void test_layout() {
    section("resolve_multimodal_refs + build_packed_layout");
    string err;

    PreprocessConfig cfg;
    RefImageSpec img{1024, 768};
    RefVideoSpec vid{640, 360, 124, true, 37};
    RefAudioSpec aud{100};

    std::vector<RefPresentationItem> pres;
    std::vector<ResolvedRefBlock> blks;
    bool ok = resolve_multimodal_refs(1344, 768, 124, RefImageSizeMode::Match,
                                      std::span<const RefImageSpec>(&img, 1),
                                      std::span<const RefVideoSpec>(&vid, 1),
                                      std::span<const RefAudioSpec>(&aud, 1),
                                      pres, blks, cfg, &err);
    check(ok && err.empty(), "resolve_multimodal_refs");
    // xuan resolve_h3_multimodal_refs: picture(1) + video soundtrack audio(1) +
    // video(1) + audio ref(1) = 4 presentation items.
    check(pres.size() == 4, "4 presentation items");
    // blocks: image(1) + video+audio(1) + audio(1) = 3
    check(blks.size() == 3, "3 resolved blocks");

    // Packed layout
    PackedLayout pos;
    ok = build_packed_layout(128, std::span<const ResolvedRefBlock>(blks.data(), blks.size()),
                             100, 31, 48, 84, pos, &err, nullptr, nullptr, cfg);
    check(ok && err.empty(), "build_packed_layout");
    check(pos.text_len == 128, "text_len=128");
    check(pos.audio_t == 100, "audio_t=100");
    check(!pos.position_ids.empty(), "position_ids non-empty");
    check(pos.position_ids.size() % 3 == 0, "position_ids multiple of 3");
    // segments flat: [start, stop, kind_code, sub_index] x n_segments.
    // Verify kind codes: text=0, refs=1/2, target audio=3, target video=4.
    bool has_kind_text = false, has_kind_target_video = false;
    for (size_t i = 0; i + 3 < pos.segments.size(); i += 4) {
        int32_t kc = pos.segments[i + 2];
        if (kc == 0) has_kind_text = true;
        if (kc == 4) has_kind_target_video = true;
    }
    check(has_kind_text, "has text segment (kind=0)");
    check(has_kind_target_video, "has target video segment (kind=4)");
    // Target audio + target video are update=1
    bool has_target_audio = false, has_target_video = false;
    for (size_t i = 0; i < pos.audio_update.size(); ++i) {
        if (pos.audio_update[i] == 1) has_target_audio = true;
    }
    // img_update: refs=0, target video=1
    bool has_target_img = false;
    for (size_t i = 0; i < pos.img_update.size(); ++i) {
        if (pos.img_update[i] == 1) has_target_img = true;
    }
    check(has_target_audio, "has target audio (update=1)");
    check(has_target_img, "has target image/video (update=1)");
    check(pos.target_origin_t > 0.0, "target_origin_t > 0");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_ref_image_size();
    test_sample_ref_video();
    test_audio_prep();
    test_prompt_tags();
    test_layout();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
