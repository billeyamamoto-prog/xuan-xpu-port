#include "r9700/paths.hpp"
#include "app/h3_server_parity_api.hpp"
#include "r9700/safetensors_writer.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace r9700;
using namespace r9700::app;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg)     \
                      << "\n";                                                            \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

bool has_sub(std::string_view haystack, std::string_view needle) {
    return haystack.find(needle) != std::string_view::npos;
}

std::string extract_json_str(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\":\"";
    const size_t pos = body.find(pat);
    if (pos == std::string_view::npos) return {};
    const size_t start = pos + pat.size();
    const size_t end = body.find('"', start);
    if (end == std::string_view::npos) return {};
    return std::string(body.substr(start, end - start));
}

bool write_tiny_lora_safetensors(const fs::path& path, float scale) {
    SafetensorsWriter writer;
    const std::vector<float> lora_a(4 * 8, 0.05f * scale);
    const std::vector<float> lora_b(8 * 4, 0.04f * scale);
    const std::vector<float> alpha(1, 4.0f);
    std::string err;
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
            DType::F32, {4, 8}, lora_a.data(), false, &err)) {
        return false;
    }
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
            DType::F32, {8, 4}, lora_b.data(), false, &err)) {
        return false;
    }
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.alpha",
            DType::F32, {1}, alpha.data(), false, &err)) {
        return false;
    }
    return writer.write_to_file(path.string(), &err);
}

ServerParityApiConfig make_cpu_test_cfg(const fs::path& tmp_dir = {}) {
    ServerParityApiConfig cfg;
    cfg.models_dir = r9700::default_models_dir();
    if (!tmp_dir.empty()) {
        cfg.input_dir = tmp_dir.string();
        cfg.out_dir = (tmp_dir / "out").string();
    }
    cfg.bridge_config.probe_weights_on_disk = true;
    cfg.bridge_config.synthetic.allow_synthetic_weights = true;
    cfg.bridge_config.synthetic.allow_synthetic_media = true;
    cfg.bridge_config.synthetic.default_hidden_size = 5120;
    cfg.bridge_config.synthetic.default_num_layers = 50;
    cfg.bridge_config.synthetic.max_cpu_threads = 4;
    return cfg;
}

// (1) GET /v1/h3/capabilities real disk probe & lossless flags
bool test_1_capabilities_probe() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const auto resp = api.handle("GET", "/v1/h3/capabilities");
    CHECK(resp.status_code == 200, "expected HTTP 200 on capabilities");
    CHECK(has_sub(resp.body, "\"ok\":true"), "ok!=true");
    CHECK(has_sub(resp.body, "\"lossless_only\":true"), "lossless_only missing");
    CHECK(has_sub(resp.body, "\"reject_int4\":true"), "reject_int4 missing");
    CHECK(has_sub(resp.body, "\"reject_awq\":true"), "reject_awq missing");
    CHECK(has_sub(resp.body, "\"reject_gptq\":true"), "reject_gptq missing");
    CHECK(has_sub(resp.body, "\"spatial_alignment\":32"), "spatial_alignment!=32");
    CHECK(has_sub(resp.body, "\"temporal_formula\":\"17k+5\""), "temporal_formula!=17k+5");
    for (const char* m : {"t2va", "ref2va", "twopass_544_1088", "fl2va_guide", "rv2v", "voiceover_lipsync"}) {
        CHECK(has_sub(resp.body, m), std::string("missing tier1 mode: ") + m);
    }
    const auto caps = api.probe_capabilities();
    CHECK(caps.lossless_only && caps.reject_int4, "caps struct lossless flags false");
    CHECK(caps.tier1_modes.size() == 6, "expected 6 tier1 modes");
    CHECK(!caps.assets.empty(), "expected probed model assets");
    if (caps.models_dir_exists && caps.assets[0].exists) {
        CHECK(caps.dit_probed && caps.dit_num_layers > 0 && caps.dit_hidden_size > 0,
              "real disk DiT safetensors header probe failed");
    }
    std::cout << "[PASS] (1) GET /v1/h3/capabilities (models_dir_exists=" << caps.models_dir_exists
              << ", dit_probed=" << caps.dit_probed << ", layers=" << caps.dit_num_layers << ")\n";
    return true;
}

// (2) POST /v1/h3/plan T2VA 832x480 & 17k+5 frames (39 = 17*2+5)
bool test_2_plan_t2va_832x480() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const std::string body = R"({
        "mode": "t2va",
        "width": 832,
        "height": 480,
        "frames": 39,
        "steps": 20,
        "seed": 101,
        "shift_v": 12.0,
        "shift_a": 3.0,
        "prompt": "Golden hour waves rolling over volcanic rocks with crisp ocean surf"
    })";
    const auto resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(resp.status_code == 200, "T2VA plan failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"mode\":\"t2va\""), "expected mode=t2va");
    CHECK(has_sub(resp.body, "\"width\":832"), "expected width=832");
    CHECK(has_sub(resp.body, "\"height\":480"), "expected height=480");
    CHECK(has_sub(resp.body, "\"frames\":39"), "expected frames=39");
    CHECK(has_sub(resp.body, "\"is_twopass\":false"), "expected single-pass");
    CHECK(has_sub(resp.body, "\"code\":\"A\"") && has_sub(resp.body, "\"code\":\"B1\"") &&
              has_sub(resp.body, "\"code\":\"D\""),
          "expected stages A/B1/D");
    std::cout << "[PASS] (2) POST /v1/h3/plan T2VA 832x480 @ 39 frames (17*2+5)\n";
    return true;
}

// (3) POST /v1/h3/plan + /v1/h3/render Ref2VA multi-image references
bool test_3_ref2va_multi_image(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = R"({
        "mode": "ref2va",
        "width": 320,
        "height": 192,
        "frames": 22,
        "steps": 3,
        "seed": 202,
        "prompt": " Character in <Picture 1> greets <Picture 2> inside a warm cafe",
        "ref_images": ["synth://actor_a.png", "synth://actor_b.png"]
    })";
    const auto plan_resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(plan_resp.status_code == 200, "Ref2VA plan failed: " + plan_resp.body);
    CHECK(has_sub(plan_resp.body, "\"mode\":\"ref2va\""), "expected ref2va");
    CHECK(has_sub(plan_resp.body, "\"ref_images_count\":2"), "expected 2 ref_images");
    CHECK(has_sub(plan_resp.body, "<Picture 1>") && has_sub(plan_resp.body, "<Picture 2>"),
          "expected <Picture 1> & <Picture 2> presentation tags");

    const auto render_resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(render_resp.status_code == 200, "Ref2VA render failed: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"status\":\"succeeded\""), "expected succeeded");
    CHECK(has_sub(render_resp.body, "\"decode_invoked\":true"), "Stage D not invoked");
    CHECK(has_sub(render_resp.body, "\"passed\":true"), "release_manifest gate failed: " + render_resp.body);
    std::cout << "[PASS] (3) POST /v1/h3/plan + /render Ref2VA multi-image (<Picture 1>, <Picture 2>)\n";
    return true;
}

// (4) POST /v1/h3/render full TwoPass B1(544p)->C->B2(1088p Turbo LoRA denoise=0.50 lock_audio=true)->D + GET job
bool test_4_twopass_544_1088_and_job_query(const fs::path& tmp_dir, const fs::path& turbo_lora) {
    ServerParityApiConfig cfg = make_cpu_test_cfg(tmp_dir);
    cfg.upscaler_3d_path = "synth://minimax_h3_latent_upscaler_3d_bf16.safetensors";
    H3ServerParityApi api(std::move(cfg));
    const std::string body = std::string("{") +
        "\"mode\":\"t2va\","
        "\"twopass\":true,"
        "\"width\":960,\"height\":544,"
        "\"pass2_width\":1920,\"pass2_height\":1088,"
        "\"frames\":5,"
        "\"steps\":2,\"pass2_steps\":2,"
        "\"pass2_denoise\":0.50,"
        "\"lock_audio\":true,"
        "\"pass2_loras\":[{\"path\":\"" + turbo_lora.string() + "\",\"strength\":1.0}],"
        "\"prompt\":\"Aerial mountain ridge sunrise with wind ambience\"}";
    const auto plan_resp = api.handle("POST", "/v1/h3/plan", body);
    CHECK(plan_resp.status_code == 200, "TwoPass plan failed: " + plan_resp.body);
    CHECK(has_sub(plan_resp.body, "\"is_twopass\":true"), "expected is_twopass=true");
    CHECK(has_sub(plan_resp.body, "\"requires_lora_refold\":true"), "expected requires_lora_refold=true");

    const auto render_resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(render_resp.status_code == 200, "TwoPass render failed: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"stage_order\":[\"A\",\"B1\",\"C\",\"B2\",\"D\"]"),
          "stage order must be A->B1->C->B2->D: " + render_resp.body);
    CHECK(has_sub(render_resp.body, "\"upscaler_invoked\":true"), "Stage C upscaler not invoked");
    CHECK(has_sub(render_resp.body, "\"b2_audio_bit_exact_locked\":true"), "B2 audio lock failed");
    CHECK(has_sub(render_resp.body, "\"width\":960,\"height\":544"), "B1 544p trace missing");
    CHECK(has_sub(render_resp.body, "\"width\":1920,\"height\":1088"), "B2 1088p trace missing");
    CHECK(has_sub(render_resp.body, "\"denoise\":0.5"), "B2 denoise=0.50 trace missing");
    CHECK(has_sub(render_resp.body, "\"refolded_from_prev_pass\":true"), "Turbo LoRA refold missing");

    const std::string job_id = extract_json_str(render_resp.body, "job_id");
    CHECK(!job_id.empty(), "job_id missing in render response");
    const auto job_resp = api.handle("GET", "/v1/h3/jobs/" + job_id);
    CHECK(job_resp.status_code == 200, "GET job failed");
    CHECK(job_resp.body == render_resp.body, "GET job JSON mismatch");
    CHECK(api.handle("GET", "/v1/h3/jobs/nonexistent").status_code == 404, "missing job must be 404");
    std::cout << "[PASS] (4) POST /v1/h3/render TwoPass 544p->1088p Turbo LoRA + GET /v1/h3/jobs/" << job_id << "\n";
    return true;
}

// (5) POST /v1/h3/render FL2VA first+last frame + Guide
bool test_5_fl2va_first_last_guide(const fs::path& tmp_dir) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = R"({
        "mode": "fl2va",
        "width": 320,
        "height": 192,
        "frames": 22,
        "steps": 3,
        "first_frame": "synth://first_frame.png",
        "last_frame": "synth://last_frame.png",
        "guides": [{"frame_idx": 10, "path": "synth://mid_guide.png", "strength": 0.85}],
        "prompt": "Smooth camera push from doorway to sunlit window"
    })";
    const auto resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(resp.status_code == 200, "FL2VA render failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"mode\":\"fl2va\""), "expected fl2va mode");
    CHECK(has_sub(resp.body, "\"guide_items\":3"), "expected 3 guide items encoded: " + resp.body);
    CHECK(has_sub(resp.body, "\"used_reinject_engine\":true"), "expected KeyframeReinjectEngine active");
    std::cout << "[PASS] (5) POST /v1/h3/render FL2VA first+last+guide (guide_items=3, reinject=true)\n";
    return true;
}

// (6) POST /v1/h3/render RV2V ref video + external voiceover lip-sync + Multi-LoRA + CFG=3.5
bool test_6_rv2v_voiceover_multilora_cfg(const fs::path& tmp_dir, const fs::path& lora1, const fs::path& lora2) {
    H3ServerParityApi api(make_cpu_test_cfg(tmp_dir));
    const std::string body = std::string("{") +
        "\"mode\":\"ref2va\","
        "\"width\":320,\"height\":192,\"frames\":22,\"steps\":3,"
        "\"cfg\":3.5,\"negative_prompt\":\"blurry, muted, desync\","
        "\"lock_audio\":true,"
        "\"ref_images\":[\"synth://speaker_portrait.png\"],"
        "\"ref_videos\":[\"synth://motion_ref_clip.mp4\"],"
        "\"ref_audios\":[\"synth://voiceover_32khz.wav\"],"
        "\"loras\":[{\"path\":\"" + lora1.string() + "\",\"strength\":0.75},"
        "{\"path\":\"" + lora2.string() + "\",\"strength\":0.50}],"
        "\"prompt\":\"Speaker <Picture 1> follows <Video 1> motion while lip-syncing <Audio 1>\"}";
    const auto resp = api.handle("POST", "/v1/h3/render", body);
    CHECK(resp.status_code == 200, "RV2V+Voiceover+MultiLoRA+CFG render failed: " + resp.body);
    CHECK(has_sub(resp.body, "\"ref_videos\":1"), "expected 1 ref_video encoded");
    CHECK(has_sub(resp.body, "\"ref_audios\":1"), "expected 1 ref_audio encoded");
    CHECK(has_sub(resp.body, "\"cfg_scale\":3.5"), "expected cfg_scale=3.5");
    CHECK(has_sub(resp.body, "\"cond_evals\":3,\"uncond_evals\":3"), "expected dual CFG branches: " + resp.body);
    CHECK(has_sub(resp.body, "\"loras_count\":2"), "expected 2 active LoRAs");
    CHECK(has_sub(resp.body, "\"lock_audio\":true"), "expected lock_audio=true");
    std::cout << "[PASS] (6) POST /v1/h3/render RV2V + Voiceover Lip-Sync + Multi-LoRA(2) + CFG=3.5\n";
    return true;
}

// (7) Negative gates HTTP 400 & 404 checks
bool test_7_negative_gates() {
    H3ServerParityApi api(make_cpu_test_cfg());
    const auto bad_wxh = api.handle("POST", "/v1/h3/plan", R"({"mode":"t2va","width":500,"height":320,"frames":22})");
    CHECK(bad_wxh.status_code == 400 && has_sub(bad_wxh.body, "\"ok\":false"), "non-32 WxH must 400");

    const auto bad_f = api.handle("POST", "/v1/h3/plan", R"({"mode":"t2va","width":512,"height":320,"frames":24})");
    CHECK(bad_f.status_code == 400 && has_sub(bad_f.body, "\"ok\":false"), "non-17k+5 frames must 400");

    for (const char* q : {"minimax_h3_int4.safetensors", "minimax_h3_awq.safetensors", "minimax_h3_gptq.safetensors"}) {
        const std::string jb = std::string("{\"mode\":\"t2va\",\"width\":512,\"height\":320,\"frames\":22,")
            + "\"loras\":[{\"path\":\"" + q + "\",\"strength\":1.0}]}";
        const auto r1 = api.handle("POST", "/v1/h3/plan", jb);
        const auto r2 = api.handle("POST", "/v1/h3/render", jb);
        CHECK(r1.status_code == 400 && r2.status_code == 400, std::string("lossy quant must 400: ") + q);
    }
    for (const char* fld : {"dit_model_path", "upscaler_3d_path", "models_dir"}) {
        const std::string jb = std::string("{\"mode\":\"t2va\",\"width\":512,\"height\":320,\"frames\":22,\"")
            + fld + "\":\"/tmp/override\"}";
        const auto r1 = api.handle("POST", "/v1/h3/plan", jb);
        CHECK(r1.status_code == 400 && has_sub(r1.body, "forbidden"),
              std::string("HTTP model/dir override must 400: ") + fld);
    }
    const auto bad_json = api.handle("POST", "/v1/h3/plan", "{\"mode\":\"t2va\", broken");
    CHECK(bad_json.status_code == 400, "malformed JSON must 400");

    const auto r404 = api.handle("GET", "/v1/h3/unknown_endpoint");
    CHECK(r404.status_code == 404, "unknown route must 404");
    std::cout << "[PASS] (7) Negative Gates (HTTP 400 non-32 WxH, non-17k+5, INT4/AWQ/GPTQ, bad JSON; HTTP 404)\n";
    return true;
}

}  // namespace

int main() {
    const fs::path tmp_dir = r9700::default_scratch_dir("test_h3_server_parity_api_cpu");
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path turbo_lora = tmp_dir / "minimax_h3_turbo_4step_bf16.safetensors";
    const fs::path style_lora = tmp_dir / "style_cinema_f32.safetensors";
    const fs::path motion_lora = tmp_dir / "motion_crisp_f32.safetensors";
    bool ok = write_tiny_lora_safetensors(turbo_lora, 1.0f) &&
              write_tiny_lora_safetensors(style_lora, 0.8f) &&
              write_tiny_lora_safetensors(motion_lora, 0.6f);
    if (!ok) {
        std::cerr << "[FAIL] Failed to create tiny test LoRA files\n";
        fs::remove_all(tmp_dir, ec);
        return 1;
    }

    ok = ok && test_1_capabilities_probe();
    ok = ok && test_2_plan_t2va_832x480();
    ok = ok && test_3_ref2va_multi_image(tmp_dir);
    ok = ok && test_4_twopass_544_1088_and_job_query(tmp_dir, turbo_lora);
    ok = ok && test_5_fl2va_first_last_guide(tmp_dir);
    ok = ok && test_6_rv2v_voiceover_multilora_cfg(tmp_dir, style_lora, motion_lora);
    ok = ok && test_7_negative_gates();

    fs::remove_all(tmp_dir, ec);
    if (!ok) return 1;
    std::cout << "=== ALL P2_SERVER_API_PREP CPU TESTS PASSED ===\n";
    return 0;
}
