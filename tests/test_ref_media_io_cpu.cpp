#include "r9700/paths.hpp"
#include "codecs/video_vae/ref_media_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

void require_true(bool cond, const char* expr, int line, const std::string& detail = {}) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
        std::exit(1);
    }
}

#define CHECK(cond) require_true((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) require_true((cond), #cond, __LINE__, (msg))

struct TensorStats {
    float min_v = 0.0f;
    float max_v = 0.0f;
    double mean_v = 0.0;
};

TensorStats compute_stats(const std::vector<float>& v) {
    CHECK(!v.empty());
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (float x : v) {
        CHECK(std::isfinite(x));
        mn = std::min(mn, x);
        mx = std::max(mx, x);
        sum += static_cast<double>(x);
    }
    return TensorStats{mn, mx, sum / static_cast<double>(v.size())};
}

void test_error_boundaries() {
    using namespace r9700::video_vae;

    int32_t w = -1;
    int32_t h = -1;
    std::string err;
    LoadedRgbImage img;

    // 1. Empty path
    CHECK(!probe_image_dimensions_ffprobe("", w, h, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!load_image_rgb_f32_ffmpeg("", img, &err));
    CHECK(!err.empty());

    // 2. Non-existent file
    err.clear();
    CHECK(!probe_image_dimensions_ffprobe(
        (r9700::default_scratch_dir().string() + "/definitely_missing_ref_404.png"), w, h, &err));
    CHECK(!err.empty());

    // 3. Shell-injection / special characters illegal path (must never invoke shell)
    const std::string sentinel = (r9700::default_scratch_dir().string() + "/shell_inject_sentinel_ref_io");
    std::filesystem::remove(sentinel);
    const std::string malicious = "/nonexistent/file.png; touch " + sentinel + " $(touch " + sentinel + ") `touch " + sentinel + "`";
    err.clear();
    CHECK(!load_image_rgb_f32_ffmpeg(malicious, img, &err));
    CHECK(!err.empty());
    CHECK(!std::filesystem::exists(sentinel));

    // Embedded NUL byte path
    const std::string nul_path("/tmp/bad\0path.png", 17);
    err.clear();
    CHECK(!probe_image_dimensions_ffprobe(nul_path, w, h, &err));
    CHECK(!err.empty());

    // Non-image ASCII text file (guards against ffmpeg tty demuxer)
    const std::string txt_path = (r9700::default_scratch_dir().string() + "/ref_media_io_not_image.txt");
    {
        std::ofstream ofs(txt_path);
        ofs << "not an image file\n";
    }
    err.clear();
    CHECK(!load_image_rgb_f32_ffmpeg(txt_path, img, &err));
    CHECK(!err.empty());
    std::filesystem::remove(txt_path);

    // 4. Zero-size / malformed / non-finite LoadedRgbImage rejection
    LoadedRgbImage zero_img{0, 0, {}};
    LoadedRgbImage out_resized;
    std::vector<float> vae_nchw;
    int32_t tw = 0;
    int32_t th = 0;
    r9700::codecs::qwen3vl::QwenVisionPatchOutput qwen_patch;

    err.clear();
    CHECK(!resize_rgb_hwc_bilinear_f32(zero_img, 64, 64, out_resized, &err));
    CHECK(!err.empty());

    err.clear();
    CHECK(!prepare_ref_image_for_video_vae(zero_img, 960, 544, vae_nchw, tw, th, &err));
    CHECK(!err.empty());

    err.clear();
    CHECK(!prepare_ref_image_for_qwen3vl(zero_img, qwen_patch, &err));
    CHECK(!err.empty());

    LoadedRgbImage nan_img{32, 32, std::vector<float>(32 * 32 * 3, 0.5f)};
    nan_img.rgb_hwc[17] = std::numeric_limits<float>::quiet_NaN();
    err.clear();
    CHECK(!prepare_ref_image_for_video_vae(nan_img, 960, 544, vae_nchw, tw, th, &err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!prepare_ref_image_for_qwen3vl(nan_img, qwen_patch, &err));
    CHECK(!err.empty());

    std::cout << "[PASS] Boundary & error cases (empty, missing, shell-meta, NUL, text, zero-dim, NaN)\n";
}

void test_comfy_benchmark_refs() {
    using namespace r9700::video_vae;

    const std::array<std::string, 3> ref_paths = {
        (r9700::default_input_dir() + "/bench_deng_ref1.png"),
        (r9700::default_input_dir() + "/bench_ship_ref2.png"),
        (r9700::default_input_dir() + "/bench_banner_ref3.png"),
    };

    for (const auto& path : ref_paths) {
        if (!std::filesystem::exists(path) && !require_real_models()) {
            std::cout << "[SKIP] benchmark ref image absent: " << path << "\n";
            continue;
        }
        std::string err;
        int32_t pw = 0;
        int32_t ph = 0;
        CHECK_MSG(probe_image_dimensions_ffprobe(path, pw, ph, &err), err);
        CHECK(pw > 0 && ph > 0);

        LoadedRgbImage img;
        CHECK_MSG(load_image_rgb_f32_ffmpeg(path, img, &err), err);
        CHECK(img.width == pw && img.height == ph);
        CHECK(img.rgb_hwc.size() == static_cast<size_t>(pw) * static_cast<size_t>(ph) * 3ULL);
        const auto rgb_stats = compute_stats(img.rgb_hwc);
        CHECK(rgb_stats.min_v >= 0.0f && rgb_stats.max_v <= 1.0f);

        std::vector<float> vae_544;
        int32_t tw_544 = 0;
        int32_t th_544 = 0;
        CHECK_MSG(prepare_ref_image_for_video_vae(img, 960, 544, vae_544, tw_544, th_544, &err), err);
        CHECK(tw_544 > 0 && th_544 > 0 && tw_544 % 32 == 0 && th_544 % 32 == 0);
        CHECK(vae_544.size() == 3ULL * static_cast<size_t>(tw_544) * static_cast<size_t>(th_544));
        const auto st_544 = compute_stats(vae_544);
        CHECK(st_544.min_v >= -1.0001f && st_544.max_v <= 1.0001f);

        std::vector<float> vae_1088;
        int32_t tw_1088 = 0;
        int32_t th_1088 = 0;
        CHECK_MSG(prepare_ref_image_for_video_vae(img, 1920, 1088, vae_1088, tw_1088, th_1088, &err), err);
        CHECK(tw_1088 > 0 && th_1088 > 0 && tw_1088 % 32 == 0 && th_1088 % 32 == 0);
        CHECK(vae_1088.size() == 3ULL * static_cast<size_t>(tw_1088) * static_cast<size_t>(th_1088));
        const auto st_1088 = compute_stats(vae_1088);
        CHECK(st_1088.min_v >= -1.0001f && st_1088.max_v <= 1.0001f);

        r9700::codecs::qwen3vl::QwenVisionPatchOutput qwen_patch;
        CHECK_MSG(prepare_ref_image_for_qwen3vl(img, qwen_patch, &err), err);
        CHECK(qwen_patch.grid_t == 1 && qwen_patch.grid_h > 0 && qwen_patch.grid_w > 0);
        CHECK(qwen_patch.merged_tokens == (qwen_patch.grid_t * qwen_patch.grid_h * qwen_patch.grid_w) / 4);
        const size_t expected_patch_floats =
            static_cast<size_t>(qwen_patch.grid_t * qwen_patch.grid_h * qwen_patch.grid_w) * (3ULL * 2ULL * 16ULL * 16ULL);
        CHECK(qwen_patch.flatten_patches.size() == expected_patch_floats);
        (void)compute_stats(qwen_patch.flatten_patches);

        const auto fname = std::filesystem::path(path).filename().string();
        std::printf(
            "[REF] %s | orig=(%d, %d) | 544p_vae=(%d, %d) range=[%.4f, %.4f] mean=%.4f | "
            "1088p_vae=(%d, %d) range=[%.4f, %.4f] mean=%.4f | "
            "qwen3vl grid_thw=(%d, %d, %d) resized=(%d, %d) merged_tokens=%d\n",
            fname.c_str(),
            img.width, img.height,
            tw_544, th_544, st_544.min_v, st_544.max_v, st_544.mean_v,
            tw_1088, th_1088, st_1088.min_v, st_1088.max_v, st_1088.mean_v,
            qwen_patch.grid_t, qwen_patch.grid_h, qwen_patch.grid_w,
            qwen_patch.resized_w, qwen_patch.resized_h,
            qwen_patch.merged_tokens);
    }
}

} // namespace

int main() {
    test_error_boundaries();
    test_comfy_benchmark_refs();
    std::cout << "[ALL TESTS PASSED] test_ref_media_io_cpu\n";
    return 0;
}
