#include "r9700/paths.hpp"
#include "app/h3_parity_cli_args.hpp"
#include "app/h3_twopass_orchestrator.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace r9700::app;
using namespace r9700::models::h3;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg)     \
                      << std::endl;                                                     \
            return false;                                                               \
        }                                                                               \
    } while (0)

struct MockBackendState {
    std::vector<DitPassInvokeContext> dit_calls;
    Upscale3DInvokeContext last_upscale{};
    VaeMuxInvokeContext last_mux{};
    int32_t stage_a_calls = 0;
    int32_t upscale_calls = 0;
    int32_t mux_calls = 0;
    int32_t ref_video_enc_calls = 0;
    int32_t ref_audio_enc_calls = 0;
    uint64_t simulated_delta_mib = 12;
    bool force_silent_ref_video = false;
    bool fail_dit_b1 = false;
    std::filesystem::path scratch_dir;
};

TwoPassBackendHooks make_mock_hooks(MockBackendState& st) {
    TwoPassBackendHooks h{};
    h.run_stage_a = [&](const FullModeExecutionPlan& plan, StageACondArtifacts& cond, std::string*) -> bool {
        ++st.stage_a_calls;
        cond.text_embed.assign(static_cast<size_t>(cond.text_tokens * 64), 0.125f);
        if (plan.validated.cfg_plan.enabled) {
            cond.neg_text_embed.assign(static_cast<size_t>(cond.neg_text_tokens * 64), -0.0625f);
        }
        return true;
    };
    h.encode_ref_video_cpu = [&](const std::string& path, int32_t tw, int32_t th, int32_t max_f,
                                 bool single_img, EncodedRefVideoPayload& out, std::string*) -> bool {
        ++st.ref_video_enc_calls;
        int32_t vt = single_img ? 1 : temporal_shape(max_f).video_latent_t;
        int32_t lh = tw > 0 ? (th / 16) : 1, lw = tw > 0 ? (tw / 16) : 1;
        out.video_shape = {1, 24, vt, lh, lw};
        size_t n = static_cast<size_t>(24 * vt * lh * lw);
        float base = static_cast<float>((path.size() % 11) + 1) * 0.25f;
        out.video_latent.assign(n, base);
        out.has_audio = !single_img && !st.force_silent_ref_video;
        if (out.has_audio) {
            int32_t at = temporal_shape(max_f).audio_latent_t;
            out.audio_shape = {1, 32, 2, at};
            out.audio_latent.assign(static_cast<size_t>(64 * at), 0.15f);
        } else {
            out.audio_shape = {1, 32, 2, 0};
            out.audio_latent.clear();
        }
        return true;
    };
    h.encode_ref_audio_cpu = [&](const std::string&, int32_t target_at,
                                 EncodedRefAudioPayload& out, std::string*) -> bool {
        ++st.ref_audio_enc_calls;
        int32_t at = std::max<int32_t>(1, target_at);
        out.audio_shape = {1, 32, 2, at};
        out.audio_latent.resize(static_cast<size_t>(64 * at));
        for (size_t i = 0; i < out.audio_latent.size(); ++i) {
            out.audio_latent[i] = 0.5f + 0.001f * static_cast<float>(i % 97);
        }
        return true;
    };
    h.run_dit_pass = [&](const FullModeExecutionPlan&, const DitPassInvokeContext& ctx,
                         DitPassResult& out_res, std::string* err) -> bool {
        st.dit_calls.push_back(ctx);
        if (st.fail_dit_b1 && ctx.pass_index == 1) {
            if (err) *err = "simulated Stage B1 error";
            return false;
        }
        float lora_gain = 1.0f;
        for (const auto& l : ctx.active_loras) lora_gain += 0.1f * l.strength;
        auto vel_fn = [&](const H3DualPassStepPlan& sp, bool is_uncond, const float* vx, const float* ax,
                          float* ov, float* oa, std::string*) -> bool {
            float bias = is_uncond ? -0.05f : (0.10f * lora_gain);
            for (size_t i = 0; i < ctx.video_numel; ++i) ov[i] = -0.35f * vx[i] + bias;
            for (size_t i = 0; i < ctx.audio_numel; ++i) {
                oa[i] = sp.lock_audio ? 0.0f : (-0.25f * ax[i] + bias);
            }
            return true;
        };
        return run_cpu_euler_dit_pass(ctx, vel_fn, out_res, err);
    };
    h.run_upscaler_3d = [&](const FullModeExecutionPlan&, const Upscale3DInvokeContext& ctx,
                            std::vector<float>& out_up, std::string*) -> bool {
        ++st.upscale_calls;
        st.last_upscale = ctx;
        int64_t T = ctx.input_shape[2], H = ctx.input_shape[3], W = ctx.input_shape[4];
        int64_t H2 = ctx.target_shape[3], W2 = ctx.target_shape[4];
        out_up.resize(static_cast<size_t>(24 * T * H2 * W2));
        for (int64_t c = 0; c < 24; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t y = 0; y < H2; ++y) {
                    for (int64_t x = 0; x < W2; ++x) {
                        size_t si = static_cast<size_t>(((c * T + t) * H + (y / 2)) * W + (x / 2));
                        size_t di = static_cast<size_t>(((c * T + t) * H2 + y) * W2 + x);
                        out_up[di] = ctx.input_video_latent[si];
                    }
                }
            }
        }
        return true;
    };
    h.run_vae_mux = [&](const FullModeExecutionPlan&, const VaeMuxInvokeContext& ctx, std::string*) -> bool {
        ++st.mux_calls;
        st.last_mux = ctx;
        std::ofstream ofs(ctx.out_path, std::ios::binary);
        const char kHeader[] = "MOCK_MP4_OK";
        ofs.write(kHeader, sizeof(kHeader) - 1);
        return ofs.good();
    };
    h.release_stage_vmm = [&](H3PipelineStageId, const std::string&, uint64_t* out_delta, std::string*) -> bool {
        if (out_delta) *out_delta = st.simulated_delta_mib;
        return true;
    };
    return h;
}

// [1] T2VA arbitrary 32-aligned WxH (832x480) + 17k+5 lengths (5s=124, 10s=243, 15s=362)
bool test_1_t2va_resolutions_and_durations(const std::filesystem::path& dir) {
    for (int32_t frames : {124, 243, 362, 56}) {
        std::string out_mp4 = (dir / ("t2va_" + std::to_string(frames) + ".mp4")).string();
        std::vector<std::string> args = {
            "--mode", "t2va", "--width", "832", "--height", "480",
            "--frames", std::to_string(frames), "--steps", "6",
            "--shift-v", "12.0", "--shift-a", "3.0",
            "--prompt", "cinematic ocean waves with thunder", "--out", out_mp4
        };
        FullModeExecutionPlan plan{};
        std::string err;
        CHECK_TRUE(parse_and_plan_parity_cli(args, plan, &err), err);
        CHECK_TRUE(plan.validated.mode == H3GenerationMode::T2VA, "mode T2VA");
        CHECK_TRUE(plan.validated.aligned_width == 832 && plan.validated.aligned_height == 480, "832x480 canvas");
        CHECK_TRUE(plan.validated.temporal.frame_count == frames, "exact 17k+5 frames");

        MockBackendState st{};
        TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline_plan(plan, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(res.completed && !res.is_twopass, "single-pass completed");
        CHECK_TRUE((res.stage_order == std::vector<std::string>{"A", "B1", "D"}), "A->B1->D order");
        CHECK_TRUE((res.vmm_release_order == std::vector<std::string>{"A", "B1", "D"}), "VMM release order");
    }
    std::cout << "[PASS 1] T2VA 832x480 + 17k+5 (124/243/362/56) CLI & Orchestration PASSED!\n";
    return true;
}

// [2] Ref2VA (3 images + --ref-image-size int & match/max + Server JSON parity)
bool test_2_ref2va_3pics_and_server_json(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "ref2va_3pic.mp4").string();
    std::vector<std::string> args = {
        "--mode", "ref2va", "--width", "960", "--height", "544", "--frames", "124", "--steps", "4",
        "--ref-image", "a.png", "--ref-image", "b.png", "--ref-image", "c.png",
        "--ref-image-size", "1024",
        "--prompt", "<Picture 1> talks with <Picture 2> inside <Picture 3>",
        "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    CHECK_TRUE(req.ref_images.size() == 3 && req.ref_image_size_px == 1024, "3 ref images + 1024 size");
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.stage_a.mm_bundle.video_metas.size() == 3, "3 packed picture metas");
    CHECK_TRUE(res.stage_a.mm_bundle.canonical_tag_prefix == "<Picture 1><Picture 2><Picture 3>", "canonical tags");

    std::string json_req = R"({"mode":"ref2va","width":960,"height":544,"frames":5,"steps":4,"ref_image_size":"match","ref_images":["p1.png","p2.png"],"prompt":"<Picture 1> and <Picture 2>","out_path":")" + out_mp4 + "\"}";
    FullModeExecutionPlan jplan{};
    CHECK_TRUE(parse_and_plan_server_parity_json(json_req, jplan, &err), err);
    std::string plan_json = format_parity_plan_json(jplan);
    CHECK_TRUE(plan_json.find("\"mode\":\"ref2va\"") != std::string::npos && plan_json.find("\"refs_count\":2") != std::string::npos, "format_parity_plan_json");
    std::cout << "[PASS 2] Ref2VA (3 images + --ref-image-size 1024/match) + Server JSON PASSED!\n";
    return true;
}

// [3] Complete Two-Pass: Stage A -> B1(544p,20 steps) -> C(3D 2x->1088p) -> B2(4-step Turbo LoRA, denoise=0.50, lock_audio=true) -> D
bool test_3_full_twopass_b1_c_b2_d(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "twopass_1088p.mp4").string();
    std::vector<std::string> args = {
        "--mode", "t2va", "--width", "960", "--height", "544", "--frames", "22",
        "--steps", "20", "--twopass",
        "--lora", "style_cinematic_bf16.safetensors:0.8",
        "--pass2-lora", "h3_1088p_4step_turbo_bf16.safetensors:1.0",
        "--pass2-steps", "4", "--pass2-denoise", "0.50",
        "--prompt", "cyberpunk neon street in rain", "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);

    const std::vector<std::string> kExpected5 = {"A", "B1", "C", "B2", "D"};
    CHECK_TRUE(res.completed && res.is_twopass, "twopass completed");
    CHECK_TRUE(res.stage_order == kExpected5, "exact A->B1->C->B2->D order");
    CHECK_TRUE(res.vmm_release_order == kExpected5, "all 5 VMM releases triggered");
    CHECK_TRUE(res.stage_metrics.size() == 5 && res.max_post_free_delta_mib <= 32, "5 metrics + delta<=32");
    CHECK_TRUE(st.dit_calls.size() == 2 && st.upscale_calls == 1 && st.mux_calls == 1, "hook counts");
    CHECK_TRUE(st.dit_calls[0].width == 960 && st.dit_calls[0].height == 544 && st.dit_calls[0].schedule_cfg.steps == 20, "B1 544p 20 steps");
    CHECK_TRUE(st.dit_calls[1].width == 1920 && st.dit_calls[1].height == 1088, "B2 1088p");
    CHECK_TRUE(st.dit_calls[1].schedule_cfg.steps == 4 && std::fabs(st.dit_calls[1].schedule_cfg.denoise - 0.50f) < 1e-6f, "B2 4 steps denoise=0.50");
    CHECK_TRUE(st.dit_calls[1].schedule_cfg.lock_audio && st.dit_calls[1].lora_refolded_from_prev_pass, "B2 lock_audio + Turbo LoRA refold");
    CHECK_TRUE(st.dit_calls[1].active_loras.size() == 1 && st.dit_calls[1].active_loras[0].is_turbo, "Turbo LoRA active in B2");
    CHECK_TRUE(res.b2_audio_bit_exact_locked, "b2_audio_bit_exact_locked flag");
    CHECK_TRUE(res.b1_audio_latent.size() == res.b2_audio_latent.size() &&
               std::memcmp(res.b1_audio_latent.data(), res.b2_audio_latent.data(), res.b1_audio_latent.size() * sizeof(float)) == 0,
               "audio latent bit-exact across Stage B2");
    CHECK_TRUE(st.last_mux.width == 1920 && st.last_mux.height == 1088 && st.last_mux.audio_locked_from_b1, "Stage D 1088p mux");
    std::cout << "[PASS 3] Full Two-Pass (A->B1->C->B2 1088p Turbo LoRA denoise=0.50 lock_audio->D) PASSED!\n";
    return true;
}

// [4] FL2VA (--first-frame + --last-frame + multiple --guide reinjection)
bool test_4_fl2va_first_last_and_guides(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "fl2va_out.mp4").string();
    std::vector<std::string> args = {
        "--mode", "fl2va", "--width", "640", "--height", "384", "--frames", "39", "--steps", "5",
        "--first-frame", "first.png", "--last-frame", "last.png",
        "--guide", "17:mid_a.png:1.0", "--guide", "25:mid_b.png:0.75",
        "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    MockBackendState st{};
    TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.stage_a.resolved_video_guides.size() == 4, "4 resolved guides");
    const auto& g0 = res.stage_a.resolved_video_guides[0];
    const auto& g1 = res.stage_a.resolved_video_guides[1];
    size_t frame_elems = static_cast<size_t>(24 * (384 / 16) * (640 / 16));
    int32_t vt = res.plan.validated.temporal.video_latent_t;
    for (int32_t c = 0; c < 24; ++c) {
        size_t first_off = static_cast<size_t>(c * vt + 0) * (frame_elems / 24);
        size_t last_off = static_cast<size_t>(c * vt + (vt - 1)) * (frame_elems / 24);
        size_t g_ch_off = static_cast<size_t>(c) * (frame_elems / 24);
        CHECK_TRUE(std::fabs(res.b1_video_latent[first_off] - g0.clean_latent[g_ch_off]) < 1e-6f, "first-frame anchored");
        CHECK_TRUE(std::fabs(res.b1_video_latent[last_off] - g1.clean_latent[g_ch_off]) < 1e-6f, "last-frame anchored");
    }
    std::cout << "[PASS 4] FL2VA (--first-frame + --last-frame + multi --guide reinjection) PASSED!\n";
    return true;
}

// [5] RV2V (--ref-video) & [6] External Voiceover Lip-Sync (--ref-audio + --lock-audio)
bool test_5_and_6_rv2v_and_locked_ref_audio(const std::filesystem::path& dir) {
    std::string err;
    {
        std::string out_rv = (dir / "rv2v.mp4").string();
        std::vector<std::string> args = {
            "--mode", "ref2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "4",
            "--ref-video", "dance_drive.mp4", "--prompt", "character mirrors <Video 1>", "--out", out_rv
        };
        ParityCliRequest req{};
        CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
        MockBackendState st{}; TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(st.ref_video_enc_calls == 1 && res.stage_a.mm_bundle.video_metas.size() == 1, "RV2V packed video");

        MockBackendState silent_st{};
        silent_st.force_silent_ref_video = true;
        TwoPassExecutionResult silent_res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(silent_st), silent_res, &err), err);
        CHECK_TRUE(silent_res.stage_a.mm_bundle.audio_metas.empty(), "silent ref_video must not synthesize CondAudio");
        CHECK_TRUE(silent_res.stage_a.mm_bundle.video_metas.size() == 1, "silent ref_video still packs video");
        CHECK_TRUE(silent_res.stage_a.mm_bundle.ordered_items.size() == 1 &&
                   silent_res.stage_a.mm_bundle.ordered_items[0].comfy_kind == H3ComfySegmentKind::Cond,
                   "silent ref_video emits standalone Cond item");
    }
    {
        std::string out_lip = (dir / "lipsync.mp4").string();
        std::vector<std::string> args = {
            "--mode", "ref2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "5",
            "--ref-image", "actor.png", "--ref-audio", "voiceover.flac", "--lock-audio",
            "--prompt", "<Picture 1> speaks <Audio 1>", "--out", out_lip
        };
        ParityCliRequest req{};
        CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
        MockBackendState st{}; TwoPassExecutionResult res{};
        CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
        CHECK_TRUE(st.ref_audio_enc_calls == 1 && !res.stage_a.locked_ref_audio_latent.empty(), "ref-audio encoded");
        CHECK_TRUE(std::memcmp(res.b1_audio_latent.data(), res.stage_a.locked_ref_audio_latent.data(),
                               res.b1_audio_latent.size() * sizeof(float)) == 0, "voiceover track locked bit-exact");
    }
    std::cout << "[PASS 5 & 6] RV2V (--ref-video) + External Voiceover (--ref-audio --lock-audio) PASSED!\n";
    return true;
}

// [7] Multi-LoRA + CFG=3.0 dual-pass + Invalid canvas/frames/guide/INT4/VMM-leak rejections
bool test_7_multilora_cfg_and_rejections(const std::filesystem::path& dir) {
    std::string out_mp4 = (dir / "cfg_lora.mp4").string();
    std::vector<std::string> args = {
        "--mode", "t2va", "--width", "640", "--height", "384", "--frames", "22", "--steps", "5",
        "--lora", "lora_a_bf16.safetensors:0.7", "--lora", "lora_b_fp16.safetensors:-0.35",
        "--cfg", "3.0", "--negative-prompt", "blurry, distorted", "--out", out_mp4
    };
    ParityCliRequest req{};
    std::string err;
    CHECK_TRUE(parse_parity_cli_args(args, req, &err), err);
    CHECK_TRUE(req.loras.size() == 2 && std::fabs(req.loras[1].strength + 0.35f) < 1e-6f, "2 LoRAs parsed");
    MockBackendState st{}; TwoPassExecutionResult res{};
    CHECK_TRUE(execute_parity_pipeline(req, make_mock_hooks(st), res, &err), err);
    CHECK_TRUE(res.b1_model_evals == 10, "CFG=3.0 dual-pass ran 2*5=10 model evals");

    FullModeExecutionPlan img_plan{};
    CHECK_TRUE(parse_and_plan_parity_cli(std::vector<std::string>{"--mode", "h3_image", "--width", "1024", "--height", "1024", "--steps", "8"}, img_plan, &err), err);
    CHECK_TRUE(img_plan.validated.mode == H3GenerationMode::H3Image && img_plan.validated.temporal.audio_latent_t == 0, "h3_image mode");

    FullModeExecutionPlan bad_plan{};
    auto reject_cli = [&](std::vector<std::string> bad_args) { return !parse_and_plan_parity_cli(bad_args, bad_plan, &err); };
    CHECK_TRUE(reject_cli({"--width", "830", "--height", "480", "--frames", "124"}), "reject non-32 width");
    CHECK_TRUE(reject_cli({"--width", "832", "--height", "480", "--frames", "100"}), "reject non-17k+5 frames");
    CHECK_TRUE(reject_cli({"--mode", "fl2va", "--width", "640", "--height", "384", "--frames", "22", "--guide", "25:x.png"}), "reject OOB guide frame_idx");
    CHECK_TRUE(reject_cli({"--lora", "bad_int4_lora.safetensors:1.0"}), "reject INT4 lora");
    CHECK_TRUE(reject_cli({"--dit-model", "h3_awq_model.safetensors"}), "reject AWQ dit");
    CHECK_TRUE(!parse_and_plan_server_parity_json(R"({"mode":"t2va","loras":["sneaky_gptq.safetensors"]})", bad_plan, &err), "reject GPTQ in JSON");

    st.simulated_delta_mib = 48; // > 32 MiB VMM residual gate
    TwoPassExecutionResult leak_res{};
    CHECK_TRUE(!execute_parity_pipeline(req, make_mock_hooks(st), leak_res, &err), "reject VMM delta > 32 MiB");

    MockBackendState fail_st{};
    fail_st.fail_dit_b1 = true;
    TwoPassExecutionResult fail_res{};
    CHECK_TRUE(!execute_parity_pipeline(req, make_mock_hooks(fail_st), fail_res, &err), "fail Stage B1 cleanly");
    CHECK_TRUE(fail_res.stage_metrics.size() == 5 && fail_res.stage_metrics[1].vmm_released,
               "RAII StageVmmScopeGuard must release Stage B1 VMM on early error");
    CHECK_TRUE(!fail_res.vmm_release_order.empty() && fail_res.vmm_release_order.back() == "B1",
               "vmm_release_order must record B1 on early error");
    std::cout << "[PASS 7] Multi-LoRA + CFG=3.0 Dual-Pass + All Strict Rejections PASSED!\n";
    return true;
}

} // namespace

int main() {
    std::cout << "=== [P2_CLI_TWOPASS_PREP] Pure CPU Full-Mode CLI & Two-Pass Orchestrator Tests ===\n";
    const std::filesystem::path scratch = r9700::default_scratch_dir("test_h3_cli_twopass_cpu");
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
    std::filesystem::create_directories(scratch, ec);

    bool ok = test_1_t2va_resolutions_and_durations(scratch) &&
              test_2_ref2va_3pics_and_server_json(scratch) &&
              test_3_full_twopass_b1_c_b2_d(scratch) &&
              test_4_fl2va_first_last_and_guides(scratch) &&
              test_5_and_6_rv2v_and_locked_ref_audio(scratch) &&
              test_7_multilora_cfg_and_rejections(scratch);

    std::filesystem::remove_all(scratch, ec);
    if (!ok) return 1;
    std::cout << "=== ALL P2_CLI_TWOPASS_PREP CPU TESTS PASSED ===\n";
    return 0;
}
