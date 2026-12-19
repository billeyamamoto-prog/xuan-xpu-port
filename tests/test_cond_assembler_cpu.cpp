#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include "r9700/paths.hpp"
#include "models/h3/h3_cond_assembler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace r9700::models::h3;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return false;                                                          \
        }                                                                          \
    } while (0)

__hip_bfloat16 f32_to_bf16(float v) {
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, sizeof(float));
    uint16_t bbits = static_cast<uint16_t>((fbits + 0x7fffU + ((fbits >> 16) & 1U)) >> 16);
    __hip_bfloat16 out{};
    std::memcpy(&out, &bbits, sizeof(uint16_t));
    return out;
}

float bf16_to_f32(__hip_bfloat16 v) {
    uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(uint16_t));
    uint32_t fbits = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

bool test_noise_determinism_and_stats() {
    std::vector<float> v1, a1, v2, a2, v_locked, a_locked;
    std::string err;
    CHECK(prepare_av_noise_f32(20261215, 65536, 16384, false, v1, a1, &err), err.c_str());
    CHECK(prepare_av_noise_f32(20261215, 65536, 16384, false, v2, a2, &err), err.c_str());
    CHECK(v1 == v2 && a1 == a2, "same seed must be 100% bit-exact");

    CHECK(prepare_av_noise_f32(20261215, 65536, 16384, true, v_locked, a_locked, &err), err.c_str());
    CHECK(v1 == v_locked, "video noise must match regardless of lock_audio");
    for (float x : a_locked) CHECK(x == 0.0f, "lock_audio must zero audio_noise");

    for (int64_t seed : {0LL, 42LL, 20261217LL, -99999LL}) {
        std::vector<float> vn, an;
        CHECK(prepare_av_noise_f32(seed, 100000, 20000, false, vn, an, &err), err.c_str());
        double sum = 0.0, sq = 0.0;
        for (float x : vn) {
            CHECK(std::isfinite(x), "NaN/Inf in video noise");
            sum += x;
            sq += static_cast<double>(x) * x;
        }
        const double mean = sum / static_cast<double>(vn.size());
        const double stdv = std::sqrt(sq / static_cast<double>(vn.size()) - mean * mean);
        CHECK(std::abs(mean) < 0.05 && std::abs(stdv - 1.0) < 0.05, "noise stats out of bounds");
    }
    return true;
}

bool test_544p_and_1088p_roundtrip(const std::string& scratch_dir) {
    std::filesystem::create_directories(scratch_dir);

    // 1) 544p: denoise=1.0, lock_audio=false, steps=20, 3 cond_videos, dynamic text_dim=5120
    const int32_t l_txt = 64, d_txt_544 = 5120;
    std::vector<__hip_bfloat16> txt_544(static_cast<size_t>(l_txt * d_txt_544));
    std::vector<int32_t> tags_544(static_cast<size_t>(l_txt), 0);
    for (size_t i = 0; i < txt_544.size(); ++i) txt_544[i] = f32_to_bf16(0.01f * static_cast<float>(i % 97));
    for (int32_t i = 0; i < l_txt; ++i) tags_544[static_cast<size_t>(i)] = i % 3;

    std::vector<float> cv0(24 * 1 * 16 * 16, 0.25f), cv1(24 * 1 * 16 * 20, -0.5f), cv2(24 * 1 * 20 * 16, 0.125f);
    H3CondAssembleInput in544;
    in544.seed = 20261215;
    in544.steps = 20;
    in544.denoise = 1.0f;
    in544.shift_v = 12.0f;
    in544.shift_a = 3.0f;
    in544.dense_steps = 4;
    in544.spark_topk = 0.20f;
    in544.lock_audio = false;
    in544.stage = "544p";
    in544.orig_t = 12;
    in544.orig_h = 18;
    in544.orig_w = 30;
    in544.audio_t = 80;
    in544.text_embeds = txt_544.data();
    in544.text_len = l_txt;
    in544.text_dim = d_txt_544;
    in544.text_token_tags = tags_544.data();
    in544.cond_videos = {
        {"cond_video_0", {1, 24, 1, 16, 16}, cv0.data(), cv0.size()},
        {"cond_video_1", {1, 24, 1, 16, 20}, cv1.data(), cv1.size()},
        {"cond_video_2", {1, 24, 1, 20, 16}, cv2.data(), cv2.size()},
    };

    const std::string path_544 = scratch_dir + "/cond_test_544p.safetensors";
    std::string err;
    CHECK(assemble_h3_cond_safetensors(path_544, in544, &err), err.c_str());

    H3CondPackage pkg544;
    CHECK(H3CondIO::load_cond_in(path_544, pkg544, &err), err.c_str());
    CHECK(pkg544.meta.seed == 20261215 && pkg544.meta.steps == 20 && pkg544.meta.stage == "544p", "544p meta");
    CHECK(!pkg544.meta.lock_audio && pkg544.meta.num_cond_videos == 3, "544p cond count");
    CHECK(pkg544.text_len == l_txt && pkg544.text_dim == d_txt_544 && pkg544.text_token_tags != nullptr, "544p text");
    CHECK(pkg544.video_init == nullptr && pkg544.audio_init == nullptr, "544p no init");
    CHECK(pkg544.cond_videos.size() == 3 && pkg544.sigmas.size() == 21, "544p tensors");
    CHECK(bf16_to_f32(pkg544.text_embeds[13]) == bf16_to_f32(txt_544[13]), "544p bf16 exact");

    // 2) 1088p: denoise=0.50, lock_audio=true, steps=4, video_init + audio_init, dynamic text_dim=5376
    const int32_t d_txt_1088 = 5376;
    std::vector<__hip_bfloat16> txt_1088(static_cast<size_t>(l_txt * d_txt_1088), f32_to_bf16(0.5f));
    std::vector<float> v_init(24 * 6 * 34 * 60, 0.1f);
    std::vector<float> a_init(32 * 2 * 40, -0.2f);
    H3CondAssembleInput in1088;
    in1088.seed = 777;
    in1088.steps = 4;
    in1088.denoise = 0.50f;
    in1088.shift_v = 12.0f;
    in1088.shift_a = 3.0f;
    in1088.dense_steps = 2;
    in1088.spark_topk = 0.20f;
    in1088.lock_audio = true;
    in1088.stage = "1088p";
    in1088.orig_t = 6;
    in1088.orig_h = 34;
    in1088.orig_w = 60;
    in1088.audio_t = 40;
    in1088.text_embeds = txt_1088.data();
    in1088.text_len = l_txt;
    in1088.text_dim = d_txt_1088;
    in1088.video_init = v_init.data();
    in1088.video_init_numel = v_init.size();
    in1088.audio_init = a_init.data();
    in1088.audio_init_numel = a_init.size();

    const std::string path_1088 = scratch_dir + "/cond_test_1088p.safetensors";
    CHECK(assemble_h3_cond_safetensors(path_1088, in1088, &err), err.c_str());

    H3CondPackage pkg1088;
    CHECK(H3CondIO::load_cond_in(path_1088, pkg1088, &err), err.c_str());
    CHECK(pkg1088.meta.steps == 4 && pkg1088.meta.lock_audio && pkg1088.meta.stage == "1088p", "1088p meta");
    CHECK(pkg1088.text_dim == d_txt_1088 && pkg1088.video_init != nullptr && pkg1088.audio_init != nullptr, "1088p init");
    CHECK(pkg1088.sigmas.size() == 5, "1088p sigmas len");
    for (size_t i = 0; i < pkg1088.audio_numel; ++i) {
        CHECK(pkg1088.audio_noise[i] == 0.0f, "1088p locked audio_noise must be 0");
    }
    return true;
}

bool test_oracle_cross_check_and_negatives(const std::string& scratch_dir) {
    std::string err;
    const std::string legacy_ref = "build/cond_544p_s20261215.safetensors";
    const std::string ref_path = std::filesystem::exists(legacy_ref)
        ? legacy_ref
        : (scratch_dir + "/cond_test_544p.safetensors");
    CHECK(std::filesystem::exists(ref_path), "missing reference 544p cond safetensors");

    H3CondPackage ref;
    CHECK(H3CondIO::load_cond_in(ref_path, ref, &err), err.c_str());

    H3CondAssembleInput in;
    in.seed = ref.meta.seed;
    in.steps = ref.meta.steps;
    in.denoise = ref.meta.denoise;
    in.shift_v = ref.meta.shift_v;
    in.shift_a = ref.meta.shift_a;
    in.dense_steps = ref.meta.dense_steps;
    in.spark_topk = ref.meta.spark_topk;
    in.lock_audio = ref.meta.lock_audio;
    in.stage = ref.meta.stage;
    in.orig_t = ref.meta.orig_t;
    in.orig_h = ref.meta.orig_h;
    in.orig_w = ref.meta.orig_w;
    in.video_t = static_cast<int32_t>(ref.video_shape[2]);
    in.video_h = static_cast<int32_t>(ref.video_shape[3]);
    in.video_w = static_cast<int32_t>(ref.video_shape[4]);
    in.audio_t = static_cast<int32_t>(ref.audio_shape[3]);
    in.text_embeds = ref.text_embeds;
    in.text_len = ref.text_len;
    in.text_dim = ref.text_dim;
    in.text_token_tags = ref.text_token_tags;
    in.cond_videos = ref.cond_videos;
    in.video_init = ref.video_init;
    in.audio_init = ref.audio_init;

    const std::string repro_path = scratch_dir + "/cond_repro_oracle.safetensors";
    CHECK(assemble_h3_cond_safetensors(repro_path, in, &err), err.c_str());
    H3CondPackage got;
    CHECK(H3CondIO::load_cond_in(repro_path, got, &err), err.c_str());

    CHECK(got.sigmas.size() == ref.sigmas.size(), "oracle sigmas size");
    for (size_t i = 0; i < ref.sigmas.size(); ++i) {
        CHECK(std::abs(got.sigmas[i] - ref.sigmas[i]) < 1e-6f, "oracle sigmas diff >= 1e-6");
    }
    CHECK(got.seq_len == ref.seq_len, "oracle seq_len");
    for (size_t i = 0; i < static_cast<size_t>(ref.seq_len) * 3; ++i) {
        CHECK(std::abs(got.position_ids[i] - ref.position_ids[i]) < 1e-12, "oracle position_ids diff >= 1e-12");
    }
    CHECK(got.segments.size() == ref.segments.size(), "oracle segments size");
    for (size_t i = 0; i < ref.segments.size(); ++i) {
        CHECK(got.segments[i].start == ref.segments[i].start &&
              got.segments[i].stop == ref.segments[i].stop &&
              got.segments[i].kind_code == ref.segments[i].kind_code &&
              got.segments[i].sub_index == ref.segments[i].sub_index, "oracle segment mismatch");
    }

    // Negative & INT4 rejection gates
    float dummy = 0.0f;
    auto bad = in;
    bad.denoise = 0.5f; bad.video_init = nullptr; bad.audio_init = nullptr;
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad1.safetensors", bad, &err), "must reject missing init");
    bad = in; bad.denoise = 1.0f; bad.lock_audio = false; bad.video_init = &dummy;
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad2.safetensors", bad, &err), "must reject unexpected video_init");
    bad = in; bad.steps = 0;
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad3.safetensors", bad, &err), "must reject steps<=0");
    bad = in; bad.orig_h = 0;
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad4.safetensors", bad, &err), "must reject zero dim");
    bad = in; bad.denoise = std::numeric_limits<float>::quiet_NaN();
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad5.safetensors", bad, &err), "must reject NaN");
    bad = in; bad.stage = "544p_int4";
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/bad6.safetensors", bad, &err), "must reject int4 stage");
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/model_awq.safetensors", in, &err), "must reject awq path");
    CHECK(!assemble_h3_cond_safetensors(scratch_dir + "/model_gptq.safetensors", in, &err), "must reject gptq path");
    return true;
}

} // namespace

int main() {
    const std::filesystem::path scratch_path = r9700::default_scratch_dir("test_cond_assembler_cpu");
    struct ScratchGuard {
        std::filesystem::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } guard{scratch_path};
    const std::string scratch = scratch_path.string();
    if (!test_noise_determinism_and_stats()) return 1;
    if (!test_544p_and_1088p_roundtrip(scratch)) return 1;
    if (!test_oracle_cross_check_and_negatives(scratch)) return 1;
    std::printf("[PASS] test_cond_assembler_cpu: all deterministic noise, roundtrip, oracle & negative gates passed.\n");
    return 0;
}
