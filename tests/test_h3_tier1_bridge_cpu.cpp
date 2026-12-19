#include "app/h3_tier1_parity_bridge.hpp"
#include "r9700/safetensors_writer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace r9700;
using namespace r9700::app;
using namespace r9700::models::h3;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FUNCTION__ << ":" << __LINE__ << " — " << (msg) \
                      << "\n";                                                          \
            return false;                                                               \
        }                                                                               \
    } while (0)

Tier1BridgeConfig make_cpu_test_cfg(bool probe_disk = true) {
    Tier1BridgeConfig cfg{};
    cfg.probe_weights_on_disk = probe_disk;
    cfg.synthetic.allow_synthetic_weights = true;
    cfg.synthetic.allow_synthetic_media = true;
    cfg.synthetic.default_hidden_size = 128;
    cfg.synthetic.default_num_layers = 4;
    cfg.synthetic.max_cpu_threads = 4;
    return cfg;
}

bool write_synthetic_lora_safetensors(
    const std::string& path,
    int32_t out_dim,
    int32_t in_dim,
    int32_t rank,
    float scale_seed) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::vector<float> down(static_cast<size_t>(rank * in_dim), 0.0f);
    std::vector<float> up(static_cast<size_t>(out_dim * rank), 0.0f);
    for (size_t i = 0; i < down.size(); ++i) down[i] = 0.01f * scale_seed * static_cast<float>((i % 7) + 1);
    for (size_t i = 0; i < up.size(); ++i) up[i] = 0.02f * scale_seed * static_cast<float>((i % 5) + 1);
    const float alpha = static_cast<float>(rank);

    SafetensorsWriter writer;
    std::string err;
    if (!writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
            DType::F32, {rank, in_dim}, down.data(), true, &err) ||
        !writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
            DType::F32, {out_dim, rank}, up.data(), true, &err) ||
        !writer.add_tensor(
            "diffusion_model.blocks.0.attn.qkv_proj.alpha",
            DType::F32, {1}, &alpha, true, &err)) {
        return false;
    }
    return writer.write_to_file(path, &err);
}

// (1) T2VA via CLI argv
bool test_mode1_t2va_cli() {
    Tier1ParityBridge bridge(make_cpu_test_cfg(true));
    const std::vector<std::string> args = {
        "--mode", "t2va",
        "--width", "512",
        "--height", "320",
        "--frames", "22",
        "--steps", "4",
        "--seed", "101",
        "--prompt", "cinematic rain street with footsteps audio"
    };
    Tier1BridgeResult res{};
    std::string err;
    CHECK_TRUE(bridge.run_cli(args, res, &err), "T2VA run_cli failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed, "T2VA pipeline not completed");
    CHECK_TRUE(!res.pipeline_result.is_twopass, "T2VA must be single-pass");
    CHECK_TRUE(res.plan.validated.mode == H3GenerationMode::T2VA, "mode mismatch");
    CHECK_TRUE(res.plan.validated.aligned_width == 512 && res.plan.validated.aligned_height == 320, "canvas mismatch");
    CHECK_TRUE(res.plan.validated.temporal.frame_count == 22, "frame_count mismatch");
    CHECK_TRUE(res.pass_traces.size() == 1 && res.pass_traces[0].stage_code == "B1", "expected single B1 pass");
    CHECK_TRUE(res.pass_traces[0].model_evals == 4 && res.pass_traces[0].uncond_evals == 0, "eval count mismatch");
    CHECK_TRUE(res.decode_invoked, "Stage D decode/mux not invoked");
    CHECK_TRUE(res.dit_probe.hidden_size > 0 && res.dit_probe.num_layers > 0, "DiT probe dimensions invalid");
    CHECK_TRUE(!res.plan_json.empty(), "plan_json empty");
    std::cout << "[PASS] (1) T2VA CLI (probed_from_disk=" << res.dit_probed_from_disk
              << ", hidden=" << res.dit_probe.hidden_size << ")\n";
    return true;
}

// (2) Ref2VA via JSON request (<Picture 1> + multimodal reference image)
bool test_mode2_ref2va_json() {
    Tier1ParityBridge bridge(make_cpu_test_cfg(false));
    const std::string json_req = R"({
        "mode": "ref2va",
        "width": 512,
        "height": 320,
        "frames": 22,
        "steps": 3,
        "seed": 202,
        "prompt": "A character from <Picture 1> speaking warmly in a studio",
        "ref_images": ["synth://portrait_ref_01.png"]
    })";
    Tier1BridgeResult res{};
    std::string err;
    CHECK_TRUE(bridge.run_json(json_req, res, &err), "Ref2VA run_json failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed, "Ref2VA not completed");
    CHECK_TRUE(res.plan.validated.mode == H3GenerationMode::Ref2VA, "expected Ref2VA mode");
    CHECK_TRUE(!res.plan.validated.ref_blocks.empty(), "expected resolved ref_blocks");
    CHECK_TRUE(!res.pipeline_result.stage_a.mm_bundle.video_metas.empty(), "expected packed Picture cond_video");
    CHECK_TRUE(res.decode_invoked, "Stage D not invoked");
    std::cout << "[PASS] (2) Ref2VA JSON (<Picture 1> packed tokens="
              << res.pipeline_result.stage_a.mm_bundle.video_metas[0].token_len << ")\n";
    return true;
}

// (3) Two-Pass B1(544p: 960x544) -> C(3D Upscaler) -> B2(1088p: 1920x1088, Turbo LoRA, denoise=0.50, lock_audio=true) -> D
bool test_mode3_twopass_544p_to_1088p(const std::string& turbo_lora_path) {
    Tier1ParityBridge bridge(make_cpu_test_cfg(false));
    ParityCliRequest req{};
    req.mode = H3GenerationMode::T2VA;
    req.mode_explicit = true;
    req.width = 960;
    req.height = 544;
    req.width_explicit = true;
    req.height_explicit = true;
    req.frames = 5;
    req.frames_explicit = true;
    req.steps = 3;
    req.twopass = true;
    req.pass2_width = 1920;
    req.pass2_height = 1088;
    req.pass2_steps = 4;
    req.pass2_denoise = 0.50f;
    req.pass2_cfg = 1.0f;
    req.lock_audio = false;
    req.prompt = "epic ocean waves crashing against cliffs at sunset";
    req.pass2_loras.push_back(H3LoraSpec{turbo_lora_path, 1.0f, true});
    req.upscaler_3d_path = "synth://minimax_h3_3d_upscaler_fp16.safetensors";

    Tier1BridgeResult res{};
    std::string err;
    CHECK_TRUE(bridge.run_request(req, res, &err), "TwoPass 544p->1088p failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed && res.pipeline_result.is_twopass, "TwoPass not completed");
    CHECK_TRUE(res.upscaler_invoked && res.decode_invoked, "Stage C or Stage D missing");
    CHECK_TRUE(res.pass_traces.size() == 2, "expected B1 and B2 pass traces");
    CHECK_TRUE(res.pass_traces[0].stage_code == "B1" && res.pass_traces[0].width == 960 &&
                   res.pass_traces[0].height == 544,
               "B1 544p geometry mismatch");
    CHECK_TRUE(res.pass_traces[1].stage_code == "B2" && res.pass_traces[1].width == 1920 &&
                   res.pass_traces[1].height == 1088,
               "B2 1088p geometry mismatch");
    CHECK_TRUE(std::fabs(res.pass_traces[1].denoise - 0.50f) < 1e-6f, "B2 denoise != 0.50");
    CHECK_TRUE(res.pass_traces[1].lock_audio, "B2 lock_audio must be true");
    CHECK_TRUE(res.pass_traces[1].used_video_init && res.pass_traces[1].used_audio_init, "B2 init latents missing");
    CHECK_TRUE(res.pipeline_result.b2_audio_bit_exact_locked, "B2 audio must remain bit-exact locked to B1");
    CHECK_TRUE(res.lora_history.size() == 2 && res.lora_history[1].active_loras.size() == 1 &&
                   res.lora_history[1].refolded_from_prev_pass,
               "Turbo LoRA refold before B2 not recorded");
    CHECK_TRUE(res.pipeline_result.max_post_free_delta_mib <= kParityVmmPostFreeGateMiB, "VMM post-free gate exceeded");

    const auto& order = res.pipeline_result.stage_order;
    CHECK_TRUE(order.size() == 5 && order[0] == "A" && order[1] == "B1" && order[2] == "C" &&
                   order[3] == "B2" && order[4] == "D",
               "stage order must be A->B1->C->B2->D");
    std::cout << "[PASS] (3) TwoPass B1(960x544)->C->B2(1920x1088, Turbo LoRA, denoise=0.50, lock_audio=true)->D\n";
    return true;
}

// (4) FL2VA + Guide reinjection (first_frame + last_frame + mid-sequence guide)
bool test_mode4_fl2va_with_guide() {
    Tier1ParityBridge bridge(make_cpu_test_cfg(true));
    const std::vector<std::string> args = {
        "--mode", "fl2va",
        "--width", "512",
        "--height", "320",
        "--frames", "22",
        "--steps", "3",
        "--first-frame", "synth://first_anchor.png",
        "--last-frame", "synth://last_anchor.png",
        "--guide", "10:synth://mid_guide.png:0.85",
        "--prompt", "smooth camera dolly from doorway to window"
    };
    Tier1BridgeResult res{};
    std::string err;
    CHECK_TRUE(bridge.run_cli(args, res, &err), "FL2VA + Guide failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed, "FL2VA not completed");
    CHECK_TRUE(res.plan.validated.mode == H3GenerationMode::FL2VA, "expected FL2VA mode");
    CHECK_TRUE(res.plan.validated.keyframes.size() >= 3, "expected >=3 resolved keyframes/guides");
    CHECK_TRUE(!res.pipeline_result.stage_a.resolved_video_guides.empty(), "resolved_video_guides empty");
    CHECK_TRUE(res.pass_traces.size() == 1 && res.pass_traces[0].used_reinject_engine,
               "KeyframeReinjectEngine not active in B1");
    std::cout << "[PASS] (4) FL2VA + Guide (keyframes=" << res.plan.validated.keyframes.size() << ")\n";
    return true;
}

// (5) RV2V: Reference video multi-frame encoding (<Video 1> / <Audio 1><Video 1>)
bool test_mode5_rv2v_multiframe_video() {
    Tier1ParityBridge bridge(make_cpu_test_cfg(false));
    ParityCliRequest req{};
    req.mode = H3GenerationMode::Ref2VA;
    req.mode_explicit = true;
    req.width = 512;
    req.height = 320;
    req.width_explicit = true;
    req.height_explicit = true;
    req.frames = 22;
    req.frames_explicit = true;
    req.steps = 3;
    req.prompt = "Continue motion style of <Audio 1><Video 1> in neon cyber alley";
    ParityRefVideoItem rv{};
    rv.path = "synth://dance_ref_clip.mp4";
    rv.width = 512;
    rv.height = 320;
    rv.frame_count = 22;
    rv.has_soundtrack = true;
    rv.soundtrack_audio_latent_t = 37;
    req.ref_videos.push_back(rv);

    Tier1BridgeResult res{};
    std::string err;
    CHECK_TRUE(bridge.run_request(req, res, &err), "RV2V failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed, "RV2V not completed");
    CHECK_TRUE(res.encoded_ref_videos >= 1, "expected multi-frame ref video encoded");
    const auto& mm = res.pipeline_result.stage_a.mm_bundle;
    CHECK_TRUE(!mm.video_metas.empty() && mm.video_metas[0].shape[2] > 1,
               "RV2V latent temporal dim Tc must be > 1");
    std::cout << "[PASS] (5) RV2V Multi-Frame Ref Video (Tc=" << mm.video_metas[0].shape[2] << ")\n";
    return true;
}

// (6) External voiceover lip-sync (cond_audios + lock_audio) + Multi-LoRA + CFG > 1
bool test_mode6_voiceover_lipsync_multilora_cfg(
    const std::string& lora1_path,
    const std::string& lora2_path) {
    std::vector<H3LoraSpec> loras = {
        H3LoraSpec{lora1_path, 0.8f, false},
        H3LoraSpec{lora2_path, 0.5f, false},
    };
    std::vector<float> base_w(32 * 32, 0.1f);
    double sup_rel_l2 = 1.0;
    std::string err;
    CHECK_TRUE(
        MultiLoraComposer::verify_superposition_consistency(
            loras, "blocks.0.attn.qkv_proj", base_w.data(), 32, 32, sup_rel_l2, &err),
        "MultiLoraComposer superposition check failed: " + err);
    CHECK_TRUE(sup_rel_l2 < 1e-6, "Multi-LoRA superposition relL2 too high");

    Tier1ParityBridge bridge(make_cpu_test_cfg(false));
    ParityCliRequest req{};
    req.mode = H3GenerationMode::Ref2VA;
    req.mode_explicit = true;
    req.width = 512;
    req.height = 320;
    req.width_explicit = true;
    req.height_explicit = true;
    req.frames = 22;
    req.frames_explicit = true;
    req.steps = 3;
    req.cfg = 3.5f;
    req.lock_audio = true;
    req.prompt = "Speaker from <Picture 1> lip-syncing to <Audio 1> clearly";
    req.negative_prompt = "blurry mouth, desync, muted";
    req.ref_images.push_back("synth://speaker_face.png");
    req.ref_audios.push_back(ParityRefAudioItem{"synth://voiceover_32khz.wav", 37});
    req.loras = loras;

    Tier1BridgeResult res{};
    CHECK_TRUE(bridge.run_request(req, res, &err), "Voiceover + Multi-LoRA + CFG failed: " + err);
    CHECK_TRUE(res.pipeline_result.completed, "Mode 6 not completed");
    CHECK_TRUE(res.encoded_ref_audios >= 1, "expected external voiceover audio encoded");
    CHECK_TRUE(!res.pipeline_result.stage_a.mm_bundle.audio_metas.empty(), "cond_audios not packed");
    CHECK_TRUE(res.pass_traces.size() == 1, "expected 1 pass trace");
    CHECK_TRUE(res.pass_traces[0].cond_evals == 3 && res.pass_traces[0].uncond_evals == 3 &&
                   res.pass_traces[0].model_evals == 6,
               "CFG > 1 must execute dual cond+uncond evaluations per step");
    CHECK_TRUE(res.pass_traces[0].lock_audio, "lock_audio must be active for external voiceover");
    CHECK_TRUE(res.lora_history.size() == 1 && res.lora_history[0].active_loras.size() == 2 &&
                   res.lora_history[0].planned_fold_ops >= 2,
               "Multi-LoRA safetensors inspection not recorded");
    std::cout << "[PASS] (6) External Voiceover Lip-Sync + Multi-LoRA (relL2=" << sup_rel_l2
              << ") + CFG=3.5 (evals=" << res.pass_traces[0].model_evals << ")\n";
    return true;
}

// (7) Negative gates: non-32-aligned WxH, non-(17k+5) frames, and INT4/AWQ/GPTQ weights
bool test_mode7_negative_gates() {
    Tier1ParityBridge bridge(make_cpu_test_cfg(false));
    FullModeExecutionPlan plan{};
    std::string err;

    // 7a: Non-32-aligned width/height
    const std::vector<std::string> bad_wh = {
        "--mode", "t2va", "--width", "500", "--height", "320", "--frames", "22", "--prompt", "test"
    };
    CHECK_TRUE(!bridge.plan_from_cli(bad_wh, plan, &err), "500x320 must be rejected");

    // 7b: Non-(17k+5) frame count (e.g. 24 frames)
    err.clear();
    const std::vector<std::string> bad_frames = {
        "--mode", "t2va", "--width", "512", "--height", "320", "--frames", "24", "--prompt", "test"
    };
    CHECK_TRUE(!bridge.plan_from_cli(bad_frames, plan, &err), "frames=24 must be rejected");

    // 7c: Forbidden INT4 / AWQ / GPTQ identifiers in DiT & LoRA paths
    for (const char* bad_quant : {
             "models/minimax_h3_dit_int4.safetensors",
             "models/minimax_h3_awq_group128.safetensors",
             "models/minimax_h3_gptq_4bit.safetensors"}) {
        err.clear();
        ParityCliRequest req{};
        req.mode = H3GenerationMode::T2VA;
        req.width = 512;
        req.height = 320;
        req.frames = 22;
        req.prompt = "test";
        req.dit_model_path = bad_quant;
        CHECK_TRUE(!bridge.build_and_validate_plan(req, plan, &err),
                   std::string("quant weight must be rejected: ") + bad_quant);
    }
    std::cout << "[PASS] (7) Negative Gates (non-32 WxH, non-17k+5 frames, INT4/AWQ/GPTQ all rejected)\n";
    return true;
}

} // namespace

int main() {
    const std::filesystem::path tmp_path = r9700::default_scratch_dir("test_h3_tier1_bridge_cpu");
    struct ScratchGuard {
        std::filesystem::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } guard{tmp_path};
    std::error_code ec;
    std::filesystem::create_directories(tmp_path, ec);
    const std::string tmp_dir = tmp_path.string();
    const std::string turbo_lora = tmp_dir + "/minimax_h3_turbo_4step_bf16.safetensors";
    const std::string style_lora1 = tmp_dir + "/style_cinema_lora_f32.safetensors";
    const std::string style_lora2 = tmp_dir + "/motion_ crisp_lora_f32.safetensors";

    if (!write_synthetic_lora_safetensors(turbo_lora, 32, 32, 4, 1.0f) ||
        !write_synthetic_lora_safetensors(style_lora1, 32, 32, 4, 0.7f) ||
        !write_synthetic_lora_safetensors(style_lora2, 32, 32, 4, 1.3f)) {
        std::cerr << "[FAIL] Failed to write synthetic LoRA safetensors\n";
        return 1;
    }

    bool ok = true;
    ok = ok && test_mode1_t2va_cli();
    ok = ok && test_mode2_ref2va_json();
    ok = ok && test_mode3_twopass_544p_to_1088p(turbo_lora);
    ok = ok && test_mode4_fl2va_with_guide();
    ok = ok && test_mode5_rv2v_multiframe_video();
    ok = ok && test_mode6_voiceover_lipsync_multilora_cfg(style_lora1, style_lora2);
    ok = ok && test_mode7_negative_gates();

    if (!ok) return 1;
    std::cout << "[ALL GREEN] test_h3_tier1_bridge_cpu passed 7/7 suites.\n";
    return 0;
}
