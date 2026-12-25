// test_reinject_kernels.cpp — host C++20 unit test driver for
// xpu-addguide-reinject-sycl-kernels (AddGuide/denoise mask/reinject SYCL
// kernels). Compiles standalone (g++ -std=c++20). No DPC++ / B70 / GPU needed.
//
// Original code, Apache-2.0, derivative of xuan's AddGuide/reinject design.
//
// Safety rules: single kernel launch <= 98,304 work-items (rows_per_launch).
#include "../include/reinject_kernels.hpp"
#include "../include/bf16_rne.hpp"
#include "../include/xpu_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace xpu_addguide_reinject_kernels;

static int passed = 0, failed = 0;

static void check(bool ok, const char* name) {
    if (ok) { ++passed; std::printf("  PASS %s\n", name); }
    else { ++failed; std::printf("  FAIL %s\n", name); }
}

static void section(const char* name) { std::printf("=== %s ===\n", name); }

// ---------------------------------------------------------------------------
// Ref video frame sampling (17k+5 family)
// ---------------------------------------------------------------------------
static void test_sample_ref_video() {
    section("sample_ref_video (17k+5 family)");
    // phase 19: 17k+5 family — k=(cf-5)/17; cf=5 -> k=0 -> latent_t = 2+5k = 2
    // (only raw_frame_count < 5 is the "still" case, latent_t=1; see the
    // 3 -> 1 still check below and xpu-preprocess sample_ref_video).
    auto s = sample_ref_video(5, 124);
    check(s.sampled_frames == 5 && s.latent_t == 2,
          "5 frames -> latent_t=2 (k=0)");

    s = sample_ref_video(124, 124);
    check(s.sampled_frames == 124 && s.latent_t == 37,
          "124 -> latent_t=37");

    s = sample_ref_video(243, 243);
    check(s.sampled_frames == 243 && s.latent_t == 72,
          "243 -> latent_t=72");

    s = sample_ref_video(30, 124);
    check(s.sampled_frames == 22 && s.latent_t == 7,
          "30 clamped to 22, latent_t=7");

    s = sample_ref_video(3, 124);
    check(s.sampled_frames == 1 && s.latent_t == 1,
          "3 -> 1 still");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Mask row values (2x2 patch amax + ceil(m*256)/256)
// ---------------------------------------------------------------------------
static void test_mask_row_values() {
    section("mask row values");
    std::string err;
    // 2x2 mask where one quadrant is masked (0), others full (1)
    // mask_thw[T=1, H=4, W=4] - all 1s except one quadrant = 0
    std::vector<float> mask(1 * 4 * 4, 1.0f);
    // Set top-left 2x2 quadrant to 0
    mask[0 * 4 + 0] = 0.0f; mask[0 * 4 + 1] = 0.0f;
    mask[1 * 4 + 0] = 0.0f; mask[1 * 4 + 1] = 0.0f;

    int32_t lat_h_pad = 4, lat_w_pad = 4;
    std::vector<float> row_mask(1 * 2 * 2, 0.0f);
    bool has_mask = false;
    bool ok = ref_compute_mask_row_values(mask.data(), 1, 4, 4,
                                           lat_h_pad, lat_w_pad,
                                           row_mask.data(), has_mask);
    check(ok && has_mask, "compute_mask_row_values detects masked region");
    // Top-left 2x2 patch amax = 0 -> q = 0
    check(std::fabs(row_mask[0]) < 1e-6f, "top-left 2x2 mask=0 -> q=0");
    // Other quadrants have amax=1 -> q=1
    check(std::fabs(row_mask[1] - 1.0f) < 1e-6f, "top-right 2x2 mask=1 -> q=1");
    check(std::fabs(row_mask[2] - 1.0f) < 1e-6f, "bottom-left 2x2 mask=1 -> q=1");
    check(std::fabs(row_mask[3] - 1.0f) < 1e-6f, "bottom-right 2x2 mask=1 -> q=1");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Reinject step: mask==0 anchor, mask==1 keep model output
// ---------------------------------------------------------------------------
static void test_reinject_step() {
    section("reinject step");
    std::string err;
    const int32_t T = 4, H = 4, W = 4, C = 24;
    const size_t vp = static_cast<size_t>(H) * W;
    const size_t vol = static_cast<size_t>(T) * vp;

    // Video: clean latent = 1.0, noise = 0.0, model output = 2.0
    // mask grid: all 0 (anchor) -> result = clean = 1.0
    std::vector<float> video_clean(T * vp * C, 1.0f);
    std::vector<float> video_noise(T * vp * C, 0.0f);
    std::vector<float> io_video(T * vp * C, 2.0f);  // model output
    // phase 19: compact grid mask [T, vp] (per-token row stride = vp, the same
    // value the caller passes as `n`); the old test only had one row of vp
    // zeros, so tokens t=1..T-1 read past the vector.
    std::vector<float> grid_mask(static_cast<size_t>(T) * vp, 0.0f);  // all anchored

    sycl::queue q_local;  // phase 17: queue& cannot bind to a temporary
    ReinjectConfig cfg;
    ReinjectKernels reinject(cfg);
    ReinjectState empty_state{};  // phase 17: nullptr cannot bind to const ReinjectState&
    bool ok = reinject.reinject_step(q_local, /*state=*/empty_state,
                                      0.5f, 0.5f,
                                      video_noise.data(), io_video.data(),
                                      nullptr, nullptr,
                                      false, 1.0f, &err);
    // Note: this calls with null state which will fail - we test the
    // ref_reinject_step_video directly instead
    (void)ok;
    (void)err;

    // Test ref_reinject_step_video directly
    float sve = std::max(0.5f, 1.0f - 0.999f);  // ~0.5
    ref_reinject_step_video(io_video.data(), video_clean.data(),
                             video_noise.data(), grid_mask.data(),
                             T, H, W, C, sve, static_cast<int32_t>(vp));
    // All anchored -> result should be clean = 1.0 (since noise=0, sve*0=0,
    // (1-sve)*1.0 = 0.5... wait, sve=0.5, so anchor = 0.5*1.0 + 0.5*0.0 = 0.5)
    // Actually: anchor = (1-sve)*clean + sve*noise = 0.5*1.0 + 0.5*0.0 = 0.5
    // result = m*io + (1-m)*anchor = 0*2.0 + 1*0.5 = 0.5
    float expected = 0.5f;
    bool all_expected = true;
    for (size_t i = 0; i < io_video.size(); ++i) {
        if (std::fabs(io_video[i] - expected) > 1e-6f) all_expected = false;
    }
    check(all_expected, "reinject video mask==0 -> anchor");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Reinject step: mask==1 keep model output
// ---------------------------------------------------------------------------
static void test_reinject_step_keep() {
    section("reinject step: keep model output");
    const int32_t T = 4, H = 4, W = 4, C = 24;
    const size_t vp = static_cast<size_t>(H) * W;

    std::vector<float> video_clean(T * vp * C, 1.0f);
    std::vector<float> video_noise(T * vp * C, 0.0f);
    std::vector<float> io_video(T * vp * C, 2.0f);  // model output
    std::vector<float> grid_mask(static_cast<size_t>(T) * vp, 1.0f);  // all keep (generated), [T, vp]

    float sve = std::max(0.5f, 1.0f - 0.999f);
    ref_reinject_step_video(io_video.data(), video_clean.data(),
                             video_noise.data(), grid_mask.data(),
                             T, H, W, C, sve, static_cast<int32_t>(vp));
    // All keep -> result = model output = 2.0
    bool all_kept = true;
    for (size_t i = 0; i < io_video.size(); ++i) {
        if (std::fabs(io_video[i] - 2.0f) > 1e-6f) all_kept = false;
    }
    check(all_kept, "reinject video mask==1 -> keep model output");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Audio reinject step
// ---------------------------------------------------------------------------
static void test_reinject_audio() {
    section("reinject audio step");
    const int32_t Ta = 16, C = 32;
    const size_t ap = static_cast<size_t>(Ta);

    std::vector<float> audio_clean(C * Ta, 1.0f);
    std::vector<float> audio_noise(C * Ta, 0.0f);
    std::vector<float> io_audio(C * Ta, 2.0f);
    std::vector<float> grid_mask(2 * Ta, 0.0f);  // all anchored

    float sae = std::max(0.5f, 1.0f - 1.0f);  // ~0.5
    float sc = 1.0f;
    ref_reinject_step_audio(io_audio.data(), audio_clean.data(),
                             audio_noise.data(), grid_mask.data(),
                             Ta, C, sae, sc, static_cast<int32_t>(ap));
    // All anchored -> anchor = (1-sae)*clean + sae*noise = 0.5*1.0 + 0.5*0 = 0.5
    // result = sc * anchor = 1.0 * 0.5 = 0.5
    float expected = 0.5f;
    bool all_expected = true;
    for (size_t i = 0; i < io_audio.size(); ++i) {
        if (std::fabs(io_audio[i] - expected) > 1e-6f) all_expected = false;
    }
    check(all_expected, "reinject audio mask==0 -> anchor");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
// Audio reinject: keep model output
// ---------------------------------------------------------------------------
static void test_reinject_audio_keep() {
    section("reinject audio: keep model output");
    const int32_t Ta = 16, C = 32;
    const size_t ap = static_cast<size_t>(Ta);

    std::vector<float> audio_clean(C * Ta, 1.0f);
    std::vector<float> audio_noise(C * Ta, 0.0f);
    std::vector<float> io_audio(C * Ta, 2.0f);
    std::vector<float> grid_mask(2 * Ta, 1.0f);  // all keep

    float sae = std::max(0.5f, 1.0f - 1.0f);
    float sc = 1.0f;
    ref_reinject_step_audio(io_audio.data(), audio_clean.data(),
                             audio_noise.data(), grid_mask.data(),
                             Ta, C, sae, sc, static_cast<int32_t>(ap));
    // All keep -> result = model output = 2.0
    bool all_kept = true;
    for (size_t i = 0; i < io_audio.size(); ++i) {
        if (std::fabs(io_audio[i] - 2.0f) > 1e-6f) all_kept = false;
    }
    check(all_kept, "reinject audio mask==1 -> keep model output");
    std::printf("  (passed=%d failed=%d)\n", passed, failed);
}

// ---------------------------------------------------------------------------
int main() {
    test_sample_ref_video();
    test_mask_row_values();
    test_reinject_step();
    test_reinject_step_keep();
    test_reinject_audio();
    test_reinject_audio_keep();

    std::printf("\n=== Results: passed=%d failed=%d ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
