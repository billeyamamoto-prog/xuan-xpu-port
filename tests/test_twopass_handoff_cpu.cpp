#include "app/h3_twopass_handoff.hpp"

#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_sampler.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

__hip_bfloat16 f32_to_bf16(float v) {
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, sizeof(float));
    uint16_t bbits = static_cast<uint16_t>((fbits + 0x7FFFu + ((fbits >> 16) & 1u)) >> 16);
    __hip_bfloat16 out{};
    std::memcpy(&out, &bbits, sizeof(uint16_t));
    return out;
}

std::vector<float> make_f32_pattern(size_t n, float scale, float bias) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = std::sin(static_cast<float>(i) * 0.037f) * scale + bias;
    return out;
}

std::vector<__hip_bfloat16> make_bf16_pattern(size_t n, float scale) {
    std::vector<__hip_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.019f) * scale);
    return out;
}

int test_full_544p_to_1088p_handoff(const std::filesystem::path& dir) {
    using namespace r9700::models::h3;
    using namespace r9700::app;

    const int64_t seed = 20261217;
    const int32_t text_len = 19, text_dim = 5120, t1 = 7, h1 = 4, w1 = 6, ta = 12;
    const int32_t t2 = t1, h2 = h1 * 2, w2 = w1 * 2;

    const auto text_embeds = make_bf16_pattern(static_cast<size_t>(text_len * text_dim), 0.75f);
    std::vector<int32_t> token_tags(static_cast<size_t>(text_len));
    for (int32_t i = 0; i < text_len; ++i) token_tags[static_cast<size_t>(i)] = (i % 3);

    const auto cv0_buf = make_f32_pattern(24u * 2u * 4u * 4u, 0.5f, -0.1f);
    const auto cv1_buf = make_f32_pattern(24u * 1u * 4u * 6u, 0.4f, 0.2f);

    H3CondAssembleInput s1_in;
    s1_in.seed = seed;
    s1_in.steps = 20;
    s1_in.denoise = 1.0f;
    s1_in.stage = "544p";
    s1_in.orig_t = t1;
    s1_in.orig_h = h1;
    s1_in.orig_w = w1;
    s1_in.audio_t = ta;
    s1_in.text_embeds = text_embeds.data();
    s1_in.text_len = text_len;
    s1_in.text_dim = text_dim;
    s1_in.text_token_tags = token_tags.data();
    s1_in.cond_videos = {
        H3CondVideoView{"cond_video_0", {1, 24, 2, 4, 4}, cv0_buf.data(), cv0_buf.size()},
        H3CondVideoView{"cond_video_1", {1, 24, 1, 4, 6}, cv1_buf.data(), cv1_buf.size()},
    };

    const std::string s1_cond = (dir / "cond_544p.safetensors").string();
    const std::string s1_lat = (dir / "latent_544p.safetensors").string();
    const std::string s2_cond = (dir / "cond_1088p.safetensors").string();

    std::string err;
    CHECK(assemble_h3_cond_safetensors(s1_cond, s1_in, &err), err.c_str());
    const auto s1_video_lat = make_f32_pattern(static_cast<size_t>(24 * t1 * h1 * w1), 0.9f, 0.05f);
    const auto s1_audio_lat = make_f32_pattern(static_cast<size_t>(32 * 2 * ta), 0.6f, -0.03f);
    CHECK(H3CondIO::save_latent_out(s1_lat, s1_video_lat.data(), {1, 24, t1, h1, w1},
                                    s1_audio_lat.data(), {1, 32, 2, ta}, {123.4, 1.2, 0.0, 8192.0, 20, true}, &err),
          err.c_str());

    const auto video_upscaled = make_f32_pattern(static_cast<size_t>(24 * t2 * h2 * w2), 0.85f, 0.01f);
    Stage2HandoffResult res{};
    CHECK(build_stage2_cond_from_stage1(
              s1_cond, s1_lat, video_upscaled.data(), {1, 24, t2, h2, w2}, s2_cond, &res, &err),
          err.c_str());

    H3CondPackage pkg;
    CHECK(H3CondIO::load_cond_in(s2_cond, pkg, &err), err.c_str());
    CHECK(pkg.meta.stage == "1088p" && pkg.meta.steps == 4, "stage==1088p && steps==4");
    CHECK(std::fabs(pkg.meta.denoise - 0.50f) < 1e-6f && pkg.meta.dense_steps == 1, "denoise==0.50 && dense_steps==1");
    CHECK(std::fabs(pkg.meta.spark_topk - 0.20f) < 1e-6f && pkg.meta.lock_audio, "spark_topk==0.20 && lock_audio");
    CHECK(std::fabs(pkg.meta.shift_v - 12.0f) < 1e-6f && std::fabs(pkg.meta.shift_a - 3.0f) < 1e-6f, "shifts exact");
    CHECK(pkg.meta.seed == seed && pkg.text_len == text_len && pkg.text_dim == text_dim, "seed & text shape");
    CHECK(std::memcmp(pkg.text_embeds, text_embeds.data(), text_embeds.size() * sizeof(__hip_bfloat16)) == 0,
          "text_embeds bit-exact");
    CHECK(pkg.text_token_tags != nullptr &&
              std::memcmp(pkg.text_token_tags, token_tags.data(), token_tags.size() * sizeof(int32_t)) == 0,
          "text_token_tags bit-exact");
    CHECK(pkg.cond_videos.size() == 2 &&
              std::memcmp(pkg.cond_videos[0].data, cv0_buf.data(), cv0_buf.size() * sizeof(float)) == 0 &&
              std::memcmp(pkg.cond_videos[1].data, cv1_buf.data(), cv1_buf.size() * sizeof(float)) == 0,
          "cond_video_0..1 bit-exact");

    CHECK(pkg.audio_numel == s1_audio_lat.size(), "audio_numel matches");
    for (size_t i = 0; i < pkg.audio_numel; ++i) {
        CHECK(pkg.audio_noise[i] == 0.0f, "audio_noise must be all zeros when lock_audio=true");
    }
    CHECK(pkg.audio_init != nullptr &&
              std::memcmp(pkg.audio_init, s1_audio_lat.data(), s1_audio_lat.size() * sizeof(float)) == 0,
          "audio_init bit-exact with Stage 1 audio_latent");
    CHECK(pkg.video_init != nullptr && pkg.video_numel == video_upscaled.size() &&
              std::memcmp(pkg.video_init, video_upscaled.data(), video_upscaled.size() * sizeof(float)) == 0,
          "video_init bit-exact with Stage C video_upscaled");

    H3PackedLayout ref_layout;
    const std::array<std::array<int32_t, 3>, 2> cshapes{{{2, 4, 4}, {1, 4, 6}}};
    CHECK(build_h3_packed_layout(text_len, cshapes, ta, {t2, h2, w2}, ref_layout, {}, &err), err.c_str());
    CHECK(pkg.seq_len == ref_layout.seq_len && res.seq_len == ref_layout.seq_len, "seq_len exact");
    CHECK(std::memcmp(pkg.position_ids, ref_layout.position_ids.data(),
                      ref_layout.position_ids.size() * sizeof(double)) == 0,
          "position_ids bit-exact");
    CHECK(pkg.segments.size() == ref_layout.segments.size(), "segments count exact");
    for (size_t i = 0; i < pkg.segments.size(); ++i) {
        CHECK(pkg.segments[i].start == ref_layout.segments[i].start &&
                  pkg.segments[i].stop == ref_layout.segments[i].stop &&
                  pkg.segments[i].kind_code == ref_layout.segments[i].kind_code &&
                  pkg.segments[i].sub_index == ref_layout.segments[i].sub_index,
              "segment descriptor exact");
    }
    const auto ref_sigmas = build_simple_sigmas(4, 0.50f, 12.0f);
    CHECK(pkg.sigmas.size() == ref_sigmas.size() &&
              std::memcmp(pkg.sigmas.data(), ref_sigmas.data(), ref_sigmas.size() * sizeof(float)) == 0,
          "sigmas exact");
    return 0;
}

int test_h31_dynamic_dim_and_guards(const std::filesystem::path& dir) {
    using namespace r9700::models::h3;
    using namespace r9700::app;

    const int32_t text_len = 11, h31_dim = 6144, t1 = 2, h1 = 2, w1 = 4, ta = 6;
    const auto text_embeds = make_bf16_pattern(static_cast<size_t>(text_len * h31_dim), 0.5f);

    H3CondAssembleInput s1_in;
    s1_in.seed = 77;
    s1_in.orig_t = t1;
    s1_in.orig_h = h1;
    s1_in.orig_w = w1;
    s1_in.audio_t = ta;
    s1_in.text_embeds = text_embeds.data();
    s1_in.text_len = text_len;
    s1_in.text_dim = h31_dim;

    const std::string s1_cond = (dir / "h31_cond_544p.safetensors").string();
    const std::string s1_lat = (dir / "h31_latent_544p.safetensors").string();
    const std::string sc_path = (dir / "stage_c_up.safetensors").string();
    const std::string s2_cond = (dir / "h31_cond_1088p.safetensors").string();

    std::string err;
    CHECK(assemble_h3_cond_safetensors(s1_cond, s1_in, &err), err.c_str());
    const auto v1 = make_f32_pattern(static_cast<size_t>(24 * t1 * h1 * w1), 0.3f, 0.0f);
    auto a1 = make_f32_pattern(static_cast<size_t>(32 * 2 * ta), 0.4f, 0.0f);
    CHECK(H3CondIO::save_latent_out(s1_lat, v1.data(), {1, 24, t1, h1, w1}, a1.data(), {1, 32, 2, ta}, {}, &err),
          err.c_str());

    auto v2 = make_f32_pattern(static_cast<size_t>(24 * t1 * (h1 * 2) * (w1 * 2)), 0.7f, -0.02f);
    {
        r9700::SafetensorsWriter wr;
        CHECK(wr.add_tensor("video_upscaled", r9700::DType::F32, {1, 24, t1, h1 * 2, w1 * 2}, v2.data(), false, &err),
              err.c_str());
        CHECK(wr.write_to_file(sc_path, &err), err.c_str());
    }

    Stage2HandoffRequest req{s1_cond, s1_lat, s2_cond, nullptr, {1, 24, 0, 0, 0}, sc_path, "", 0, 0, 0, {}};
    Stage2HandoffResult res{};
    CHECK(build_stage2_cond_from_stage1(req, &res, &err) && res.text_dim == 6144, err.c_str());

    r9700::SafetensorsMmap st;
    CHECK(st.open(s2_cond, &err), err.c_str());
    const auto& te = st.at("text_embeds");
    CHECK(te.dtype == r9700::DType::BF16 && te.shape.size() == 2 && te.shape[0] == text_len && te.shape[1] == 6144 &&
              std::memcmp(te.host_ptr, text_embeds.data(), text_embeds.size() * sizeof(__hip_bfloat16)) == 0,
          "H3.1 serialized text_embeds [11, 6144] bit-exact");

    // Reject INT4 / GPTQ / NaN / Inf
    CHECK(!build_stage2_cond_from_stage1(
              s1_cond, s1_lat, v2.data(), {1, 24, t1, h1 * 2, w1 * 2},
              (dir / "bad_int4_cond.safetensors").string(), nullptr, &err),
          "must reject INT4 path");
    Stage2HandoffConfig bad_cfg;
    bad_cfg.stage = "1088p_gptq";
    CHECK(!build_stage2_cond_from_stage1(
              s1_cond, s1_lat, v2.data(), {1, 24, t1, h1 * 2, w1 * 2},
              (dir / "bad_stage.safetensors").string(), nullptr, &err, bad_cfg),
          "must reject GPTQ stage");
    auto v2_nan = v2;
    v2_nan[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!build_stage2_cond_from_stage1(
              s1_cond, s1_lat, v2_nan.data(), {1, 24, t1, h1 * 2, w1 * 2},
              (dir / "nan_vid.safetensors").string(), nullptr, &err),
          "must reject NaN in video_upscaled");
    const std::string bad_lat = (dir / "inf_latent.safetensors").string();
    a1[3] = std::numeric_limits<float>::infinity();
    CHECK(H3CondIO::save_latent_out(bad_lat, v1.data(), {1, 24, t1, h1, w1}, a1.data(), {1, 32, 2, ta}, {}, &err),
          err.c_str());
    CHECK(!build_stage2_cond_from_stage1(
              s1_cond, bad_lat, v2.data(), {1, 24, t1, h1 * 2, w1 * 2},
              (dir / "inf_aud.safetensors").string(), nullptr, &err),
          "must reject Inf in audio_latent");
    return 0;
}

} // namespace

int main() {
    const auto tmp_dir = r9700::default_scratch_dir("test_twopass_handoff_cpu");
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    if (test_full_544p_to_1088p_handoff(tmp_dir) != 0) {
        std::filesystem::remove_all(tmp_dir, ec);
        return 1;
    }
    if (test_h31_dynamic_dim_and_guards(tmp_dir) != 0) {
        std::filesystem::remove_all(tmp_dir, ec);
        return 1;
    }
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("[PASS] test_twopass_handoff_cpu: all 544p->StageC->1088p handoff & guard checks passed.\n");
    return 0;
}
