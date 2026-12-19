#include "r9700/paths.hpp"
#include "app/h3_stage_a_frontend.hpp"
#include "models/h3/h3_cond_builder.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "r9700/safetensors.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

struct ScratchDirGuard {
    fs::path path;
    ~ScratchDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool write_test_png_ffmpeg(const std::string& out_path, int w, int h, const std::string& color_hex) {
    const std::string filter = "color=c=0x" + color_hex + ":s=" + std::to_string(w) + "x" + std::to_string(h);
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        const char* argv[] = {
            "/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", filter.c_str(), "-frames:v", "1", out_path.c_str(), nullptr
        };
        execvp(argv[0], const_cast<char* const*>(argv));
        _exit(127);
    }
    int status = 0;
    return waitpid(pid, &status, 0) >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0 && fs::exists(out_path);
}

std::string read_text_file(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n";  \
            return 1;                                                           \
        }                                                                       \
    } while (0)

} // namespace

int main() {
    const std::string tok_dir = r9700::default_tokenizer_dir();
    if (!fs::exists(fs::path(tok_dir) / "vocab.json") && !require_real_models()) {
        std::cout << "[SKIP] Qwen2.5 tokenizer absent: " << tok_dir << "\n";
        return 0;
    }
    if (!fs::exists("/usr/bin/ffmpeg") && !require_real_models()) {
        std::cout << "[SKIP] /usr/bin/ffmpeg absent\n";
        return 0;
    }

    ScratchDirGuard guard{
        fs::path(r9700::default_scratch_dir().string()) / ("stage_a_fe_ut_" + std::to_string(::getpid()))};
    const fs::path& scratch_dir = guard.path;
    fs::create_directories(scratch_dir / "cache");

    const std::string model_stub = (scratch_dir / "Qwen3-VL-8B-Instruct-bf16.safetensors").string();
    std::ofstream(model_stub, std::ios::binary) << "stub_qwen3vl_bf16_header";

    const std::string img1 = (scratch_dir / "ref_1.png").string();
    const std::string img2 = (scratch_dir / "ref_2.png").string();
    const std::string img3 = (scratch_dir / "ref_3.png").string();
    CHECK(write_test_png_ffmpeg(img1, 160, 96, "8B2222"), "create ref_1.png");
    CHECK(write_test_png_ffmpeg(img2, 192, 128, "224466"), "create ref_2.png");
    CHECK(write_test_png_ffmpeg(img3, 128, 160, "AA8822"), "create ref_3.png");

    const std::string prompt_en = read_text_file("tests/fixtures/bench_deng_prompt_en.txt");
    CHECK(!prompt_en.empty(), "load bench_deng_prompt_en.txt");

    int qwen_calls = 0, vae_calls = 0;
    std::vector<uint16_t> expected_embeds;
    std::vector<int32_t> expected_tags;
    std::vector<std::vector<float>> expected_cond_videos;

    auto make_qwen_cb = [&](int32_t dyn_hidden) -> r9700::app::RunQwenEncodeFn {
        return [&, dyn_hidden](
                   const r9700::codecs::qwen3vl::H3EncodedPrompt& enc,
                   std::vector<uint16_t>& out_bf16,
                   int32_t& out_h,
                   std::string*) -> bool {
            ++qwen_calls;
            out_h = dyn_hidden;
            out_bf16.resize(enc.expanded_token_ids.size() * static_cast<size_t>(dyn_hidden));
            for (size_t i = 0; i < out_bf16.size(); ++i) {
                out_bf16[i] = f32_to_bf16_bits(static_cast<float>((i % 97)) * 0.015625f - 0.5f);
            }
            expected_embeds = out_bf16;
            expected_tags = enc.token_tags;
            return true;
        };
    };

    r9700::app::EncodeRefVideoFn vae_cb = [&](const std::vector<float>& nchw,
                                              int32_t th,
                                              int32_t tw,
                                              std::vector<float>& out_lat,
                                              std::array<int64_t, 5>& out_shape,
                                              std::string*) -> bool {
        ++vae_calls;
        if (nchw.size() != static_cast<size_t>(3 * th * tw)) return false;
        const int64_t hc = th / 16, wc = tw / 16;
        out_shape = {1, 24, 1, hc, wc};
        out_lat.resize(static_cast<size_t>(24 * hc * wc));
        for (size_t i = 0; i < out_lat.size(); ++i) {
            out_lat[i] = nchw[i % nchw.size()] * 0.25f + static_cast<float>(i % 13) * 0.01f;
        }
        expected_cond_videos.push_back(out_lat);
        return true;
    };

    // 1. Cold path -> Hot path with bench_deng_prompt_en.txt + 3 real PNG refs
    r9700::app::StageAFrontendRequest req;
    req.prompt_text = prompt_en;
    req.ref_image_paths = {img1, img2, img3};
    req.qwen_model_path = model_stub;
    req.cache_dir = (scratch_dir / "cache").string();
    req.out_cond_path = (scratch_dir / "cond_cold.safetensors").string();
    req.seed = 20261217;
    req.steps = 20;
    req.target_w = 320;
    req.target_h = 192;
    req.num_frames = 39;
    req.stage = "544p";

    r9700::codecs::qwen3vl::Qwen3VLPromptCache shared_cache(req.cache_dir);
    r9700::app::StageAFrontendResult cold_res, hot_res;
    std::string err;
    CHECK(r9700::app::run_stage_a_frontend_to_cond(req, make_qwen_cb(5120), vae_cb, cold_res, &err, &shared_cache),
          "cold run failed: " + err);
    CHECK(!cold_res.prompt_cache_hit && qwen_calls == 1 && vae_calls == 3, "cold counters");
    CHECK(cold_res.num_cond_videos == 3 && cold_res.hidden_size == 5120, "cold metadata");

    shared_cache.clear_memory();
    expected_cond_videos.clear();
    req.out_cond_path = (scratch_dir / "cond_hot.safetensors").string();
    CHECK(r9700::app::run_stage_a_frontend_to_cond(req, make_qwen_cb(5120), vae_cb, hot_res, &err, &shared_cache),
          "hot run failed: " + err);
    CHECK(hot_res.prompt_cache_hit && qwen_calls == 1, "hot path must hit cache without calling Qwen");
    CHECK(hot_res.cache_key_hex == cold_res.cache_key_hex, "cache_key_hex deterministic");
    CHECK(hot_res.elapsed_ms < 250.0, "hot path elapsed_ms < 250 ms, got " + std::to_string(hot_res.elapsed_ms));

    // 2. Round-trip verification via H3CondIO::load_cond_in
    r9700::models::h3::H3CondPackage pkg;
    CHECK(r9700::models::h3::H3CondIO::load_cond_in(req.out_cond_path, pkg, &err), "load_cond_in: " + err);
    CHECK(pkg.text_len == hot_res.text_len && pkg.text_dim == 5120, "loaded text shape");
    CHECK(pkg.cond_videos.size() == 3 && pkg.seq_len == hot_res.seq_len, "loaded cond_videos & seq_len");
    CHECK(static_cast<int32_t>(pkg.segments.size()) == hot_res.n_segments, "loaded segments count");
    CHECK(pkg.sigmas.size() == static_cast<size_t>(req.steps + 1), "loaded sigmas count");
    CHECK(pkg.position_ids != nullptr && pkg.text_token_tags != nullptr, "loaded pointers non-null");
    for (int32_t i = 0; i < pkg.text_len; ++i) {
        CHECK(pkg.text_token_tags[i] == expected_tags[static_cast<size_t>(i)], "token_tags match");
    }
    const auto* raw_u16 = reinterpret_cast<const uint16_t*>(pkg.text_embeds);
    for (size_t i = 0; i < expected_embeds.size(); i += 257) {
        CHECK(std::fabs(bf16_bits_to_f32(raw_u16[i]) - bf16_bits_to_f32(expected_embeds[i])) == 0.0f, "embeds match");
    }
    for (size_t k = 0; k < 3; ++k) {
        CHECK(pkg.cond_videos[k].numel == expected_cond_videos[k].size(), "cond_video numel");
        CHECK(std::memcmp(pkg.cond_videos[k].data, expected_cond_videos[k].data(),
                          expected_cond_videos[k].size() * sizeof(float)) == 0, "cond_video bytes");
    }
    pkg.reset();

    // 3. H3.1+ dynamic hidden_size = 6144 pass
    r9700::app::StageAFrontendRequest req_h31 = req;
    req_h31.prompt_text = "A cinematic ocean storm around <Picture 1>.";
    req_h31.ref_image_paths = {img1};
    req_h31.cache_extra_tag = "h3_1_6144";
    req_h31.out_cond_path = (scratch_dir / "cond_h31_6144.safetensors").string();
    r9700::app::StageAFrontendResult h31_cold, h31_hot;
    CHECK(r9700::app::run_stage_a_frontend_to_cond(req_h31, make_qwen_cb(6144), vae_cb, h31_cold, &err, &shared_cache),
          "H3.1 cold 6144: " + err);
    CHECK(r9700::app::run_stage_a_frontend_to_cond(req_h31, make_qwen_cb(6144), vae_cb, h31_hot, &err, &shared_cache),
          "H3.1 hot 6144: " + err);
    CHECK(!h31_cold.prompt_cache_hit && h31_hot.prompt_cache_hit && h31_hot.hidden_size == 6144, "H3.1 6144 cache");
    r9700::SafetensorsMmap st6144;
    CHECK(st6144.open(req_h31.out_cond_path, &err), "open H3.1 6144: " + err);
    const auto& te6144 = st6144.at("text_embeds");
    CHECK(te6144.dtype == r9700::DType::BF16 && te6144.shape.size() == 2 &&
          te6144.shape[0] == h31_hot.text_len && te6144.shape[1] == 6144, "H3.1 6144 shape");
    st6144.close();

    // 4. Reject INT4 / AWQ / GPTQ, illegal frames, and invalid prompt reference index
    for (const char* bad_model : {"model_int4.safetensors", "qwen_awq.safetensors", "qwen-gptq/model.safetensors"}) {
        r9700::app::StageAFrontendRequest bad_req = req_h31;
        bad_req.qwen_model_path = bad_model;
        r9700::app::StageAFrontendResult dummy;
        CHECK(!r9700::app::run_stage_a_frontend_to_cond(bad_req, make_qwen_cb(5120), vae_cb, dummy, &err, &shared_cache),
              std::string("must reject quant path: ") + bad_model);
    }
    r9700::app::StageAFrontendRequest bad_ref = req_h31;
    bad_ref.prompt_text = "Hero from <Picture 4> stands tall.";
    bad_ref.ref_image_paths = {img1, img2};
    r9700::app::StageAFrontendResult dummy;
    CHECK(!r9700::app::run_stage_a_frontend_to_cond(bad_ref, make_qwen_cb(5120), vae_cb, dummy, &err, &shared_cache),
          "must reject out-of-range <Picture 4> with 2 refs");
    bad_ref = req_h31;
    bad_ref.num_frames = 20;
    CHECK(!r9700::app::run_stage_a_frontend_to_cond(bad_ref, make_qwen_cb(5120), vae_cb, dummy, &err, &shared_cache),
          "must reject misaligned num_frames");

    std::cout << "[PASS] test_stage_a_frontend_cpu: cold_ms=" << cold_res.elapsed_ms
              << " hot_ms=" << hot_res.elapsed_ms << " text_len=" << hot_res.text_len
              << " seq_len=" << hot_res.seq_len << " n_segments=" << hot_res.n_segments
              << " h31_dim=" << h31_hot.hidden_size << "\n";
    return 0;
}
