#include "app/h3_release_manifest.hpp"
#include "r9700/paths.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace r9700::app;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> make_clean_rgb_u8(uint32_t w, uint32_t h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const double fx = static_cast<double>(x) / static_cast<double>(w - 1);
            const double fy = static_cast<double>(y) / static_cast<double>(h - 1);
            const double wave = 0.5 + 0.5 * std::sin(fx * 6.2831853 + fy * 3.1415926);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            img[idx + 0] = static_cast<uint8_t>(40.0 + 170.0 * fx);
            img[idx + 1] = static_cast<uint8_t>(35.0 + 160.0 * fy);
            img[idx + 2] = static_cast<uint8_t>(50.0 + 140.0 * wave);
        }
    }
    return img;
}

std::vector<float> make_clean_stereo_audio(size_t samples_per_ch, uint32_t sr) {
    std::vector<float> pcm(samples_per_ch * 2);
    for (size_t i = 0; i < samples_per_ch; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        pcm[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.141592653589793 * 440.0 * t));
        pcm[samples_per_ch + i] = static_cast<float>(0.22 * std::cos(2.0 * 3.141592653589793 * 660.0 * t));
    }
    return pcm;
}

std::vector<StageGateMetrics> make_green_four_stages() {
    return {
        StageGateMetrics{"stage_a_qwen3vl", "Qwen3-VL-32B", "INT8_CONVROT", true, true, true, true, false,
                         1840.5, 60000.0, 27400, kStageABudgetLimitMiB, 12, 0},
        StageGateMetrics{"stage_b_dit", "MiniMax-H3-50L-DiT", "INT8_CONVROT_FP16_ADALN", true, true, true, true, false,
                         14250.0, 120000.0, 26800, kStageBBudgetLimitMiB, 16, 0},
        StageGateMetrics{"stage_c_upscaler", "H3-3D-Latent-Upscaler", "BF16", true, true, true, true, false,
                         920.25, 30000.0, 6400, kStageCBudgetLimitMiB, 8, 0},
        StageGateMetrics{"stage_d_vae_mux", "ViT3D-VideoVAE+AudioVAE", "FP16_VIDEO_FP32_AUDIO", true, true, true, true, false,
                         3110.75, 60000.0, 15200, kStageDBudgetLimitMiB, 0, 0},
    };
}

void test_frame_qa() {
    constexpr uint32_t kW = 64, kH = 48;
    const auto clean_u8 = make_clean_rgb_u8(kW, kH);
    const FrameQaReport ok_u8 = inspect_frame_rgb_u8(clean_u8.data(), kW, kH);
    CHECK(ok_u8.passed);
    CHECK(ok_u8.reasons.empty());

    std::vector<float> clean_f32(clean_u8.size());
    for (size_t i = 0; i < clean_u8.size(); ++i) {
        clean_f32[i] = static_cast<float>(clean_u8[i]) / 255.0f;
    }
    const FrameQaReport ok_f32 = inspect_frame_rgb_f32(clean_f32.data(), kW, kH);
    CHECK(ok_f32.passed);

    // Pure black frame -> FAIL
    const std::vector<uint8_t> black(kW * kH * 3, 0);
    const FrameQaReport rep_black = inspect_frame_rgb_u8(black.data(), kW, kH);
    CHECK(!rep_black.passed);

    // Flat mid-gray frame -> FAIL
    const std::vector<uint8_t> gray(kW * kH * 3, 128);
    const FrameQaReport rep_gray = inspect_frame_rgb_u8(gray.data(), kW, kH);
    CHECK(!rep_gray.passed);

    // 2px periodic vertical stripe grid frame [A, A, B, B, ...] -> FAIL
    std::vector<uint8_t> grid2px = clean_u8;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const bool hi = ((x / 2U) % 2U) == 0U;
            const size_t idx = (static_cast<size_t>(y) * kW + x) * 3;
            grid2px[idx + 0] = hi ? 220 : 35;
            grid2px[idx + 1] = hi ? 180 : 30;
            grid2px[idx + 2] = hi ? 90 : 25;
        }
    }
    const FrameQaReport rep_grid = inspect_frame_rgb_u8(grid2px.data(), kW, kH);
    CHECK(!rep_grid.passed);
    CHECK(rep_grid.col2px_polarity_ratio > 4.0);
}

void test_audio_qa() {
    constexpr uint32_t kSr = 32000;
    constexpr size_t kLen = 3200;
    const auto clean_pcm = make_clean_stereo_audio(kLen, kSr);
    const AudioQaReport ok = inspect_stereo_audio_f32(clean_pcm.data(), 2, kLen, kSr, false);
    CHECK(ok.passed);
    CHECK(ok.rms > 0.1);

    // All-zero silent stereo track -> FAIL
    const std::vector<float> silent(kLen * 2, 0.0f);
    const AudioQaReport rep_silent = inspect_stereo_audio_f32(silent.data(), 2, kLen, kSr, false);
    CHECK(!rep_silent.passed);

    // NaN stereo track -> FAIL
    auto nan_pcm = clean_pcm;
    nan_pcm[137] = std::numeric_limits<float>::quiet_NaN();
    const AudioQaReport rep_nan = inspect_stereo_audio_f32(nan_pcm.data(), 2, kLen, kSr, false);
    CHECK(!rep_nan.passed);
    CHECK(rep_nan.has_nan_or_inf);
}

void test_stage_gates_and_atomic_json() {
    const auto green_stages = make_green_four_stages();
    const ReleaseGateReport green_gate = evaluate_four_stage_gate(green_stages);
    CHECK(green_gate.passed);
    CHECK(green_gate.stages_complete);
    CHECK(green_gate.zero_int4_verified);
    CHECK(green_gate.total_pf_delta == 0);
    CHECK(green_gate.max_vmm_post_free_mib <= kMaxPostFreeDeltaMiB);

    // Tripwire 1: PF_DELTA > 0 -> FAIL
    auto bad_pf = green_stages;
    bad_pf[1].pf_delta = 3;
    const ReleaseGateReport rep_pf = evaluate_four_stage_gate(bad_pf);
    CHECK(!rep_pf.passed);
    CHECK(rep_pf.total_pf_delta == 3);

    // Tripwire 2: VMM Post-Free > 32 MiB -> FAIL
    auto bad_vmm = green_stages;
    bad_vmm[0].vmm_post_free_mib = 33;
    const ReleaseGateReport rep_vmm = evaluate_four_stage_gate(bad_vmm);
    CHECK(!rep_vmm.passed);

    // Tripwire 3: INT4 flag or precision marker -> FAIL
    auto bad_int4 = green_stages;
    bad_int4[1].precision_tag = "W4A16_INT4_GROUP128";
    const ReleaseGateReport rep_int4 = evaluate_four_stage_gate(bad_int4);
    CHECK(!rep_int4.passed);
    CHECK(!rep_int4.zero_int4_verified);

    // End-to-end manifest + atomic JSON write & read-back verification
    ReleaseManifest manifest;
    manifest.run_id = "wave3_qa_\"quote\"_\\slash\\_\nline";
    manifest.output_mp4_path = "build/qa_out/h3_1088p.mp4";
    manifest.stages = green_stages;
    const auto clean_u8 = make_clean_rgb_u8(64, 48);
    const auto clean_pcm = make_clean_stereo_audio(3200, 32000);
    manifest.frame_qa = inspect_frame_rgb_u8(clean_u8.data(), 64, 48);
    manifest.audio_qa = inspect_stereo_audio_f32(clean_pcm.data(), 2, 3200, 32000, false);
    CHECK(finalize_release_manifest(manifest));

    const std::filesystem::path scratch_dir = r9700::default_scratch_dir("test_release_manifest_cpu");
    const std::string json_path = (scratch_dir / "release_manifest_v2.json").string();
    std::error_code ec;
    std::filesystem::remove(json_path, ec);
    std::filesystem::remove(json_path + ".tmp", ec);

    std::string err;
    CHECK(write_release_manifest_atomic(json_path, manifest, &err));
    CHECK(err.empty());
    CHECK(std::filesystem::exists(json_path));
    CHECK(!std::filesystem::exists(json_path + ".tmp"));

    std::ifstream ifs(json_path, std::ios::binary);
    CHECK(ifs.is_open());
    std::ostringstream buf;
    buf << ifs.rdbuf();
    const std::string disk_json = buf.str();
    CHECK(disk_json.find("\"schema_version\": \"h3.release_manifest.v2\"") != std::string::npos);
    CHECK(disk_json.find("\"passed\": true") != std::string::npos);
    CHECK(disk_json.find("\"zero_int4_verified\": true") != std::string::npos);
    CHECK(disk_json.find("\"total_pf_delta\": 0") != std::string::npos);
    CHECK(disk_json.find("wave3_qa_\\\"quote\\\"_\\\\slash\\\\_\\nline") != std::string::npos);
    std::filesystem::remove_all(scratch_dir, ec);
}

}  // namespace

int main() {
    test_frame_qa();
    test_audio_qa();
    test_stage_gates_and_atomic_json();
    if (g_failures != 0) {
        std::cerr << "[test_release_manifest_cpu] FAILED with " << g_failures << " error(s)\n";
        return 1;
    }
    std::cout << "[test_release_manifest_cpu] ALL PASS (pixel QA, stereo QA, 4-stage gates, atomic JSON)\n";
    return 0;
}
