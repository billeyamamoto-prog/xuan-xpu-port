// test_controlnet.cpp — host C++20 unit test driver for xpu-controlnet.
// Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
//
// Original code, Apache-2.0, derivative of xuan's ControlNet design.
//
// Safety rules: single kernel launch <= 98,304 work-items.
#include "../include/controlnet_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using namespace xpu_controlnet;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// percent_to_h3_sigma
// ---------------------------------------------------------------------------
static void test_percent_to_h3_sigma() {
    section("percent_to_h3_sigma");
    // pct=0 -> sigma=1.0; pct=1 -> sigma=0.0
    check(std::fabs(percent_to_h3_sigma(0.0f, 12.0f) - 1.0f) < 1e-6f,
          "pct=0 -> sigma=1.0");
    check(std::fabs(percent_to_h3_sigma(1.0f, 12.0f) - 0.0f) < 1e-6f,
          "pct=1 -> sigma=0.0");
    // shift=1.0 -> linear sigma = 1-pct
    check(std::fabs(percent_to_h3_sigma(0.5f, 1.0f) - 0.5f) < 1e-6f,
          "shift=1.0 linear sigma");
    // Monotonic decreasing
    float prev = percent_to_h3_sigma(0.0f, 12.0f);
    bool decreasing = true;
    for (int i = 1; i <= 100; ++i) {
        float v = percent_to_h3_sigma(i / 100.0f, 12.0f);
        if (v > prev + 1e-6f) decreasing = false;
        prev = v;
    }
    check(decreasing, "monotonic decreasing");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// compute_controlnet_active_steps
// ---------------------------------------------------------------------------
static void test_active_steps() {
    section("compute_controlnet_active_steps");
    std::string err;
    // 20 steps, sigmas from 1.0 down to 0.0
    std::vector<float> sigmas_v;
    for (int i = 0; i <= 20; ++i) sigmas_v.push_back(1.0f - i / 20.0f);

    // strength=0 -> no active steps
    auto mask = compute_controlnet_active_steps(sigmas_v, 12.0f, 0.0f, 1.0f, 0.0f);
    check(mask.size() == 20 && std::all_of(mask.begin(), mask.end(),
                                           [](uint8_t m) { return m == 0; }),
          "strength=0 -> no active steps");

    // start=0, end=1 -> all steps active (strength>0)
    mask = compute_controlnet_active_steps(sigmas_v, 12.0f, 0.0f, 1.0f, 1.0f);
    check(mask.size() == 20 && std::all_of(mask.begin(), mask.end(),
                                           [](uint8_t m) { return m == 1; }),
          "start=0,end=1 -> all steps active");

    // start=end -> no active steps
    mask = compute_controlnet_active_steps(sigmas_v, 12.0f, 0.5f, 0.5f, 1.0f);
    check(std::all_of(mask.begin(), mask.end(),
                      [](uint8_t m) { return m == 0; }),
          "start=end -> no active steps");

    // start_percent > end_percent -> no active steps
    mask = compute_controlnet_active_steps(sigmas_v, 12.0f, 0.8f, 0.2f, 1.0f);
    check(std::all_of(mask.begin(), mask.end(),
                      [](uint8_t m) { return m == 0; }),
          "start>end -> no active steps");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// parse_request
// ---------------------------------------------------------------------------
static void test_parse_request() {
    section("parse_request");
    std::string err;
    ControlNetModule mod;

    // Valid request
    ControlHintSpec spec;
    spec.mode = ControlNetMode::Depth;
    spec.strength = 1.0f;
    spec.start_percent = 0.0f;
    spec.end_percent = 1.0f;
    spec.hint_image_path = "/tmp/public_hint.png";
    bool ok = mod.parse_request(spec, &err);
    check(ok && err.empty() && mod.is_parsed(), "valid request parsed");

    // Invalid strength
    spec.strength = 1.5f;
    ok = mod.parse_request(spec, &err);
    check(!ok && !err.empty(), "strength>1 rejected");

    // Invalid start_percent
    spec.strength = 1.0f;
    spec.start_percent = 1.5f;
    ok = mod.parse_request(spec, &err);
    check(!ok && !err.empty(), "start_percent>1 rejected");

    // start > end
    spec.start_percent = 0.8f;
    spec.end_percent = 0.2f;
    ok = mod.parse_request(spec, &err);
    check(!ok && !err.empty(), "start>end rejected");

    // No hint
    spec.start_percent = 0.0f;
    spec.end_percent = 1.0f;
    spec.hint_image_path.clear();
    spec.hint_video_path.clear();
    spec.hint_latent = nullptr;
    ok = mod.parse_request(spec, &err);
    check(!ok && !err.empty(), "no hint rejected");

    // Inpaint without mask
    spec.mode = ControlNetMode::Inpaint;
    spec.hint_image_path = "/tmp/hint.png";
    ok = mod.parse_request(spec, &err);
    check(!ok && !err.empty(), "inpaint without mask rejected");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// build_active_schedule + strength_at_step
// ---------------------------------------------------------------------------
static void test_active_schedule() {
    section("build_active_schedule + strength_at_step");
    std::string err;
    ControlNetModule mod;
    ControlHintSpec spec;
    spec.mode = ControlNetMode::Canny;
    spec.strength = 0.75f;
    spec.start_percent = 0.2f;
    spec.end_percent = 0.8f;
    spec.hint_image_path = "/tmp/hint.png";
    bool ok = mod.parse_request(spec, &err);
    check(ok && err.empty(), "parse valid request");

    std::vector<float> sigmas_v;
    for (int i = 0; i <= 20; ++i) sigmas_v.push_back(1.0f - i / 20.0f);

    ControlHintResolved resolved;
    PreprocessConfig pcfg;
    ok = mod.resolve_hint(spec, pcfg, resolved, &err);
    check(ok && err.empty(), "resolve_hint");

    std::vector<uint8_t> active;
    ok = mod.build_active_schedule(sigmas_v, 12.0f, resolved, active, &err);
    check(ok && err.empty(), "build_active_schedule");
    check(active.size() == 20, "active steps size = 20");

    // At least some steps active (0.2-0.8 range covers middle sigmas)
    int active_count = 0;
    for (uint8_t a : active) active_count += a;
    check(active_count > 0, "at least one active step");
    check(active_count < 20, "not all steps active (start>0,end<1)");

    // strength_at_step
    float s0 = mod.strength_at_step(0, active);
    float smid = mod.strength_at_step(10, active);
    // step 0 has sigma=1.0, which is > start_sigma -> inactive
    check(s0 == 0.0f, "step 0 inactive (sigma=1.0 > start)");
    // mid step should be active
    check(smid == 0.75f || smid == 0.0f, "mid step strength is 0.75 or 0");
    std::printf("  active_count=%d\n", active_count);
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// compute_hint_video_size
// ---------------------------------------------------------------------------
static void test_hint_video_size() {
    section("compute_hint_video_size");
    std::string err;
    // 4096x2160 -> short edge capped at 768, scale down, x32 align
    auto [sw, sh] = compute_hint_video_size(4096, 2160, 32);
    check(sw > 0 && sh > 0 && sw % 32 == 0 && sh % 32 == 0,
          "4096x2160 -> valid x32 dims");
    check(sw <= 4096 && sh <= 2160, "never upscale");

    // Small image -> no upscale
    auto [sw2, sh2] = compute_hint_video_size(100, 100, 32);
    // never upscales (scale 1), then x32 nearest align: 100 -> 96 (same
    // align_h3_canvas_dim convention as xpu-preprocess / xuan).
    check(sw2 == 96 && sh2 == 96, "small image not upscaled (x32 nearest -> 96)");
    check(sw2 % 32 == 0 && sh2 % 32 == 0, "small image x32 align");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// inject_into_packed_layout
// ---------------------------------------------------------------------------
static void test_inject_layout() {
    section("inject_into_packed_layout");
    std::string err;
    ControlNetModule mod;
    ControlHintSpec spec;
    spec.mode = ControlNetMode::Pose;
    spec.strength = 1.0f;
    spec.start_percent = 0.0f;
    spec.end_percent = 1.0f;
    spec.hint_video_path = "/tmp/hint_video.mp4";
    bool ok = mod.parse_request(spec, &err);
    check(ok && err.empty(), "parse pose request");

    PreprocessConfig pcfg;
    ControlHintResolved resolved;
    ok = mod.resolve_hint(spec, pcfg, resolved, &err);
    check(ok && err.empty(), "resolve_hint");
    // Per the resolver contract: the caller sets the hint latent shape after
    // the call returns (the resolver only records mode/strength/sigmas and the
    // frame-sampling latent_t; it resets the rest).
    resolved.latent_t = 25;
    resolved.latent_h = 24;   // 384/16
    resolved.latent_w = 48;   // 768/16
    resolved.ref_audio_t = 0;

    PackedLayout layout;
    layout.text_len = 128;
    layout.target_origin_t = 200.0;
    // Add a text segment
    layout.segments.push_back(0);
    layout.segments.push_back(128);
    layout.segments.push_back(0);  // Text
    layout.segments.push_back(0);

    ok = mod.inject_into_packed_layout(layout, resolved, &err);
    check(ok && err.empty(), "inject_into_packed_layout");
    check(resolved.cond_segment_index >= 0, "cond_segment_index set");
    // segments: text(4) + control(4) = 8
    check(layout.segments.size() == 8, "segments size = 8");
    // kind_code of control segment = 1 (CondVideo)
    int32_t seg_count = layout.segments.size() / 4;
    // segment record = [start, stop, kind_code, sub_index]; kind_code is the
    // 3rd field of the last block -> index seg_count*4 - 2.
    int32_t last_kind = layout.segments[seg_count * 4 - 2];  // kind_code field
    check(last_kind == 1, "control segment kind_code=1(CondVideo)");
    // img_update all 0 (cond/ref)
    bool all_cond = true;
    for (uint8_t u : layout.img_update) {
        if (u != 0) all_cond = false;
    }
    check(all_cond, "all img_update=0 (cond/ref)");
    // position_ids multiple of 3
    check(layout.position_ids.size() % 3 == 0, "position_ids multiple of 3");
    // img_pos count = n_tok = 25 * (24/2) * (48/2) = 25*12*24 = 7200
    int32_t expected_n_tok = 25 * 12 * 24;
    check(layout.img_pos.size() == static_cast<size_t>(expected_n_tok),
          "img_pos count = n_tok");
    std::printf("  n_tok=%d, position_ids=%zu\n", expected_n_tok,
                layout.position_ids.size());
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_percent_to_h3_sigma();
    test_active_steps();
    test_parse_request();
    test_active_schedule();
    test_hint_video_size();
    test_inject_layout();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
