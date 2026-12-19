#include "r9700/paths.hpp"
#include "app/h3_cli.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

bool has_canonical_five_models(const fs::path& base) {
    return fs::exists(base / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors") &&
           fs::exists(base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors") &&
           fs::exists(base / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors") &&
           fs::exists(base / "vae/minimax_h3_video_vae_fp16.safetensors") &&
           fs::exists(base / "vae/minimax_h3_audio_vae_fp32.safetensors");
}

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " - " << (msg)     \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

void test_cli_subcommands_and_validation() {
    using namespace r9700::app;

    const std::string prompt_file = (r9700::default_scratch_dir("test_cli_plan_cpu") / "h3_cli_prompt_test.txt").string();
    fs::create_directories(fs::path(prompt_file).parent_path());
    {
        std::ofstream ofs(prompt_file);
        ofs << "cinematic ocean sunrise with seagulls";
    }

    ParsedCli p;
    std::string err;
    CHECK_TRUE(parse_h3_cli_args({
        "render", "--prompt", "@" + prompt_file, "--refs", "a.png,b.png",
        "--out", (r9700::default_scratch_dir().string() + "/out.mp4"),
        "--resolution", "544p+1088p", "--seed", "12345", "--steps", "16",
        "--dense-steps", "4", "--spark-topk", "0.25", "--reuse-kv", "0",
        "--video-vae-mode", "int8", "--plan-only", "--dry-run", "--json"
    }, p, &err), "render valid args should parse: " + err);
    CHECK_TRUE(p.subcommand == CliSubcommand::Render, "subcommand render");
    CHECK_TRUE(p.render.prompt_text == "cinematic ocean sunrise with seagulls", "@file prompt loaded");
    CHECK_TRUE(p.render.refs.size() == 2 && p.render.refs[1] == "b.png", "refs parsed");
    CHECK_TRUE(p.render.resolution == ResolutionMode::Res544pPlus1088p, "default/explicit 544p+1088p");
    CHECK_TRUE(p.render.seed == 12345ULL && p.render.steps == 16 && p.render.dense_steps == 4, "numeric render opts");
    CHECK_TRUE(!p.render.reuse_kv && p.render.video_vae_mode == VideoVaeMode::Int8ConvRot, "reuse_kv=0 & vae=int8");
    CHECK_TRUE(p.render.plan_only && p.render.dry_run && p.render.json, "plan_only/dry_run/json flags");

    CHECK_TRUE(parse_h3_cli_args({
        "serve", "--host", "0.0.0.0", "--port", "8890", "--out-dir", "build/srv",
        "--models-dir", r9700::default_models_dir(), "--mock-worker"
    }, p, &err), "serve valid args should parse: " + err);
    CHECK_TRUE(p.subcommand == CliSubcommand::Serve && p.serve.port == 8890 && p.serve.mock_worker, "serve fields");

    CHECK_TRUE(parse_h3_cli_args({"doctor", "--models-dir", r9700::default_models_dir(), "--json"}, p, &err),
               "doctor valid args should parse: " + err);
    CHECK_TRUE(p.subcommand == CliSubcommand::Doctor && p.doctor.json, "doctor fields");

    CHECK_TRUE(parse_h3_cli_args({"--help"}, p, &err) && p.subcommand == CliSubcommand::Help, "--help");
    CHECK_TRUE(parse_h3_cli_args({"--version"}, p, &err) && p.subcommand == CliSubcommand::Version, "--version");

    // Illegal argument interception
    CHECK_TRUE(!parse_h3_cli_args({}, p, &err), "reject empty args");
    CHECK_TRUE(!parse_h3_cli_args({"unknown"}, p, &err), "reject unknown subcommand");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--out", "a.mp4"}, p, &err), "reject missing --prompt");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "hi", "--resolution", "720p"}, p, &err), "reject 720p");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "hi", "--steps", "4", "--dense-steps", "8"}, p, &err),
               "reject dense-steps > steps");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "hi", "--spark-topk", "0"}, p, &err), "reject spark-topk=0");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "hi", "--reuse-kv", "2"}, p, &err), "reject reuse-kv=2");
    CHECK_TRUE(!parse_h3_cli_args({"serve", "--port", "70000"}, p, &err), "reject port > 65535");
    CHECK_TRUE(!parse_h3_cli_args({"doctor", "--bogus"}, p, &err), "reject unknown doctor flag");
}

void test_four_stage_resolutions_and_serial_barriers() {
    using namespace r9700::app;

    const ResolutionMode modes[3] = {
        ResolutionMode::Res544p,
        ResolutionMode::Res1088p,
        ResolutionMode::Res544pPlus1088p,
    };
    for (ResolutionMode mode : modes) {
        RenderCliOptions opts;
        opts.prompt_text = "test resolution plan";
        opts.resolution = mode;
        opts.plan_only = true;

        FullPipelinePlan plan;
        std::string err;
        const bool require_disk = has_canonical_five_models(r9700::default_models_dir());
        CHECK_TRUE(build_full_pipeline_plan(opts, require_disk, plan, &err),
                   std::string("build plan for ") + resolution_mode_name(mode) + ": " + err);
        CHECK_TRUE(plan.stages.size() == 4, "must have 4 stages A/B/C/D");
        CHECK_TRUE(plan.stages[0].stage_id == "A" && plan.stages[0].enabled, "Stage A enabled");
        CHECK_TRUE(plan.stages[1].stage_id == "B" && plan.stages[1].enabled, "Stage B enabled");
        CHECK_TRUE(plan.stages[2].stage_id == "C", "Stage C ordered at index 2");
        CHECK_TRUE(plan.stages[3].stage_id == "D" && plan.stages[3].enabled, "Stage D enabled");

        const bool expect_c = (mode == ResolutionMode::Res544pPlus1088p);
        CHECK_TRUE(plan.stages[2].enabled == expect_c, "Stage C enabled iff 544p+1088p");
        CHECK_TRUE(plan.stages[0].vram_budget_mib <= kStageABudgetLimitMiB, "Stage A <= 29696 MiB");
        CHECK_TRUE(plan.stages[1].vram_budget_mib <= kStageBBudgetLimitMiB, "Stage B <= 28672 MiB");
        CHECK_TRUE(plan.stages[2].vram_budget_mib <= kStageCBudgetLimitMiB, "Stage C <= 8192 MiB");
        CHECK_TRUE(plan.stages[3].vram_budget_mib <= kStageDBudgetLimitMiB, "Stage D <= 18432 MiB");
        if (!expect_c) {
            CHECK_TRUE(plan.stages[2].vram_budget_mib == 0 && plan.stages[2].vmm_mapped_bytes == 0,
                       "disabled Stage C zero VRAM");
        }

        for (const auto& s : plan.stages) {
            CHECK_TRUE(s.vram_budget_mib <= kMaxStageVramSafeMiB, "stage <= 30720 MiB safe ceiling");
            CHECK_TRUE(s.max_post_free_delta_mib == kMaxPostFreeDeltaMiB, "post-free delta == 32 MiB");
            if (s.enabled) {
                CHECK_TRUE(s.release_stage_on_exit && s.post_release_active_mib == 0,
                           "enabled stage must enforce release_stage() barrier to 0 MiB");
                CHECK_TRUE((s.vmm_mapped_bytes % kVmmStageGranularityBytes) == 0 && s.vmm_mapped_bytes > 0,
                           "2 MiB VMM alignment");
            }
        }
        CHECK_TRUE(plan.peak_concurrent_vram_mib <= kMaxStageVramSafeMiB,
                   "peak concurrent VRAM <= 30720 MiB");
        CHECK_TRUE(plan.peak_concurrent_vram_mib < plan.cumulative_staged_vram_mib,
                   "strict serial VMM: zero cross-stage VRAM accumulation");
    }
}

void test_local_comfyui_five_lossless_models_ro() {
    using namespace r9700::app;
    const fs::path base = r9700::default_models_dir();
    if ((!has_canonical_five_models(base) ||
         !fs::exists(base / "vae/minimax_h3_video_vae_int8_convrot.safetensors")) &&
        !require_real_models()) {
        std::cout << "[SKIP] local 5 lossless H3 checkpoints not present in " << base << "\n";
        return;
    }
    for (VideoVaeMode vm : {VideoVaeMode::Fp16, VideoVaeMode::Int8ConvRot}) {
        std::vector<ModelArtifactCheck> models;
        std::string err;
        CHECK_TRUE(discover_lossless_models(r9700::default_models_dir(), vm, {}, true, true, models, &err),
                   "5 lossless models discovery failed: " + err);
        CHECK_TRUE(models.size() == 5, "must discover all 5 canonical H3 lossless models");
        for (const auto& m : models) {
            CHECK_TRUE(m.exists && m.header_lossless_ok && m.size_bytes > 1024 * 1024,
                       "model exists & RO safetensors lossless header verified: " + m.path);
            CHECK_TRUE(!contains_forbidden_quant_token(m.path), "no forbidden quant token in model path");
        }
    }
}

void test_int4_hard_rejection() {
    using namespace r9700::app;
    ParsedCli p;
    std::string err;
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "x", "--video-vae-mode", "INT4"}, p, &err),
               "must reject --video-vae-mode INT4");
    CHECK_TRUE(!parse_h3_cli_args({"render", "--prompt", "x", "--models-dir", "/tmp/h3_Int4_models"}, p, &err),
               "must reject INT4 in --models-dir");

    RenderCliOptions opts;
    opts.prompt_text = "reject int4 checkpoint";
    opts.overrides.qwen3vl_path =
        (r9700::default_models_dir() + "/text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors");
    FullPipelinePlan plan;
    CHECK_TRUE(!build_full_pipeline_plan(opts, true, plan, &err),
               "must hard-reject qwen3vl int4 checkpoint override");

    // Craft synthetic safetensors file with clean filename but int4 inside header metadata
    const std::string fake_st = (r9700::default_scratch_dir("test_cli_plan_cpu") / "sneaky_model_clean_name.safetensors").string();
    {
        const std::string hdr = "{\"w.comfy_quant\":{\"dtype\":\"U8\",\"format\":\"int4_block\"}}";
        const uint64_t n = hdr.size();
        std::ofstream ofs(fake_st, std::ios::binary);
        for (int i = 0; i < 8; ++i) ofs.put(static_cast<char>((n >> (8 * i)) & 0xFF));
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.put('\0');
    }
    RenderCliOptions sneaky;
    sneaky.prompt_text = "sneaky header";
    sneaky.overrides.dit_path = fake_st;
    CHECK_TRUE(!build_full_pipeline_plan(sneaky, true, plan, &err),
               "must hard-reject safetensors header containing int4 metadata");
}

void test_plan_only_json_and_cli_exit_codes() {
    using namespace r9700::app;
    RenderCliOptions opts;
    opts.prompt_text = "json check";
    opts.out_path = (r9700::default_scratch_dir("test_cli_plan_cpu") / "dry.mp4").string();
    opts.plan_only = true;
    opts.json = true;

    FullPipelinePlan plan;
    std::string err;
    const bool require_disk = has_canonical_five_models(r9700::default_models_dir());
    CHECK_TRUE(build_full_pipeline_plan(opts, require_disk, plan, &err), "plan build ok: " + err);
    const std::string js = format_pipeline_plan_json(plan);
    CHECK_TRUE(!js.empty() && js.front() == '{' && js.back() == '}', "JSON outer braces");
    CHECK_TRUE(js.find("\"resolution\":\"544p+1088p\"") != std::string::npos, "JSON resolution");
    CHECK_TRUE(js.find("\"strict_serial_vmm\":true") != std::string::npos, "JSON strict_serial_vmm");
    CHECK_TRUE(js.find("\"max_post_free_delta_mib\":32") != std::string::npos, "JSON delta 32");
    CHECK_TRUE(js.find("\"id\":\"A\"") != std::string::npos && js.find("\"id\":\"D\"") != std::string::npos,
               "JSON stages A..D");

    const std::string dry_out = (r9700::default_scratch_dir("test_cli_plan_cpu") / "dry.mp4").string();
    const char* argv_plan[] = {"h3_cli", "render", "--prompt", "test", "--out",
                               dry_out.c_str(), "--plan-only", "--json"};
    CHECK_TRUE(run_h3_cli(8, argv_plan) == kExitOk, "run_h3_cli --plan-only --json returns 0");

    const char* argv_live[] = {"h3_cli", "render", "--prompt", "test", "--out",
                               dry_out.c_str()};
    const int live_rc = run_h3_cli(6, argv_live);
    if (require_disk) {
        CHECK_TRUE(live_rc == kExitGpuPipelineDisabled,
                   "run_h3_cli without --plan-only/--dry-run returns kExitGpuPipelineDisabled in CPU build");
    } else {
        CHECK_TRUE(live_rc == kExitInvalidOrUnsafe,
                   "run_h3_cli live render without models returns kExitInvalidOrUnsafe");
    }
}

}  // namespace

int main() {
    const fs::path scratch_dir = r9700::default_scratch_dir("test_cli_plan_cpu");
    struct ScratchGuard {
        fs::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } guard{scratch_dir};
    test_cli_subcommands_and_validation();
    test_four_stage_resolutions_and_serial_barriers();
    test_local_comfyui_five_lossless_models_ro();
    test_int4_hard_rejection();
    test_plan_only_json_and_cli_exit_codes();
    if (g_failures == 0) {
        std::cout << "[PASS] test_cli_plan_cpu: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_cli_plan_cpu: " << g_failures << " failure(s).\n";
    return 1;
}
