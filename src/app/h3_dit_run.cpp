#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_sampler.hpp"

#ifdef R9700_HAVE_H3_MODEL
#include "models/h3/h3_model.hpp"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct CliArgs {
    std::string model_path;
    std::string cond_in_path;
    std::string out_path;
    std::string lora_path;
    float lora_strength = 1.0f;

    bool has_steps = false;
    int32_t steps = 20;

    bool has_dense_steps = false;
    int32_t dense_steps = 4;

    bool has_spark_topk = false;
    float spark_topk = 0.20f;

    bool has_lock_audio = false;
    bool lock_audio = false;

    bool has_reuse_kv = false;
    bool reuse_kv = false;

    bool dry_run = false;
    bool help = false;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --model <path>           Path to MiniMax-H3 DiT .safetensors checkpoint\n"
        "  --cond-in <path>         Input conditioning package (.safetensors)\n"
        "  --out <path>             Output latent package (.safetensors)\n"
        "  --lora <path>            Optional LoRA .safetensors to fold at load time\n"
        "  --lora-strength <float>  LoRA strength multiplier (default: 1.0)\n"
        "  --steps <int>            Override sampling steps\n"
        "  --dense-steps <int>      First N steps run Dense attention, rest Spark\n"
        "  --spark-topk <float>     Spark attention top-k ratio in (0, 1] (default: 0.20)\n"
        "  --lock-audio [0|1]       Keep audio_init unchanged (t_a=1.0 condition only)\n"
        "  --reuse-kv [0|1]         Enable static-condition cross-step KV reuse\n"
        "  --dry-run                Validate cond_in and print schedule & unique_t table (CPU only)\n"
        "  -h, --help               Show this help message\n",
        prog);
}

bool try_parse_bool_token(const char* s, bool& out) {
    if (s == nullptr) return false;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 ||
        std::strcmp(s, "True") == 0 || std::strcmp(s, "on") == 0) {
        out = true;
        return true;
    }
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
        std::strcmp(s, "False") == 0 || std::strcmp(s, "off") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool parse_i32_arg(const char* flag, const char* val, int32_t& out) {
    if (val == nullptr) {
        std::fprintf(stderr, "Error: missing integer value for %s\n", flag);
        return false;
    }
    char* endp = nullptr;
    const long v = std::strtol(val, &endp, 10);
    if (endp == val || *endp != '\0') {
        std::fprintf(stderr, "Error: invalid integer '%s' for %s\n", val, flag);
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_f32_arg(const char* flag, const char* val, float& out) {
    if (val == nullptr) {
        std::fprintf(stderr, "Error: missing float value for %s\n", flag);
        return false;
    }
    char* endp = nullptr;
    const float v = std::strtof(val, &endp);
    if (endp == val || *endp != '\0') {
        std::fprintf(stderr, "Error: invalid float '%s' for %s\n", val, flag);
        return false;
    }
    out = v;
    return true;
}

bool parse_cli(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            args.help = true;
            return true;
        } else if (std::strcmp(a, "--model") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --model requires a path\n");
                return false;
            }
            args.model_path = argv[++i];
        } else if (std::strcmp(a, "--cond-in") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --cond-in requires a path\n");
                return false;
            }
            args.cond_in_path = argv[++i];
        } else if (std::strcmp(a, "--out") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --out requires a path\n");
                return false;
            }
            args.out_path = argv[++i];
        } else if (std::strcmp(a, "--lora") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --lora requires a path\n");
                return false;
            }
            args.lora_path = argv[++i];
        } else if (std::strcmp(a, "--lora-strength") == 0) {
            if (!parse_f32_arg(a, (i + 1 < argc) ? argv[++i] : nullptr, args.lora_strength)) {
                return false;
            }
        } else if (std::strcmp(a, "--steps") == 0) {
            if (!parse_i32_arg(a, (i + 1 < argc) ? argv[++i] : nullptr, args.steps)) {
                return false;
            }
            args.has_steps = true;
        } else if (std::strcmp(a, "--dense-steps") == 0) {
            if (!parse_i32_arg(a, (i + 1 < argc) ? argv[++i] : nullptr, args.dense_steps)) {
                return false;
            }
            args.has_dense_steps = true;
        } else if (std::strcmp(a, "--spark-topk") == 0) {
            if (!parse_f32_arg(a, (i + 1 < argc) ? argv[++i] : nullptr, args.spark_topk)) {
                return false;
            }
            args.has_spark_topk = true;
        } else if (std::strcmp(a, "--lock-audio") == 0) {
            args.has_lock_audio = true;
            bool bval = true;
            if (i + 1 < argc && try_parse_bool_token(argv[i + 1], bval)) {
                args.lock_audio = bval;
                ++i;
            } else {
                args.lock_audio = true;
            }
        } else if (std::strcmp(a, "--reuse-kv") == 0) {
            args.has_reuse_kv = true;
            bool bval = true;
            if (i + 1 < argc && try_parse_bool_token(argv[i + 1], bval)) {
                args.reuse_kv = bval;
                ++i;
            } else {
                args.reuse_kv = true;
            }
        } else if (std::strcmp(a, "--dry-run") == 0) {
            args.dry_run = true;
        } else {
            std::fprintf(stderr, "Error: unknown option '%s'\n", a);
            return false;
        }
    }
    return true;
}

const char* segment_kind_name(int32_t code) {
    switch (code) {
        case 0: return "text";
        case 1: return "cond_video";
        case 2: return "ref_audio";
        case 3: return "audio";
        case 4: return "video";
        default: return "unknown";
    }
}

void print_schedule_report(
    const r9700::models::h3::H3CondPackage& pkg,
    const r9700::models::h3::H3SampleConfig& cfg,
    const r9700::models::h3::H3TimestepSchedule& sched,
    const CliArgs& cli) {
    std::printf("=== R9700-H3 DiT Execution Plan ===\n");
    std::printf("  Stage            : %s (seed=%lld)\n",
                pkg.meta.stage.c_str(),
                static_cast<long long>(pkg.meta.seed));
    std::printf("  Text Embeds      : [%d, %d] BF16 (tags=%s)\n",
                pkg.text_len, pkg.text_dim, pkg.text_token_tags ? "yes" : "no");
    std::printf("  Video Latent     : [%lld, %lld, %lld, %lld, %lld] F32 (orig=%dx%dx%d, init=%s)\n",
                static_cast<long long>(pkg.video_shape[0]),
                static_cast<long long>(pkg.video_shape[1]),
                static_cast<long long>(pkg.video_shape[2]),
                static_cast<long long>(pkg.video_shape[3]),
                static_cast<long long>(pkg.video_shape[4]),
                pkg.meta.orig_t, pkg.meta.orig_h, pkg.meta.orig_w,
                pkg.video_init ? "yes" : "no");
    std::printf("  Audio Latent     : [%lld, %lld, %lld, %lld] F32 (init=%s, lock_audio=%d)\n",
                static_cast<long long>(pkg.audio_shape[0]),
                static_cast<long long>(pkg.audio_shape[1]),
                static_cast<long long>(pkg.audio_shape[2]),
                static_cast<long long>(pkg.audio_shape[3]),
                pkg.audio_init ? "yes" : "no",
                cfg.lock_audio ? 1 : 0);
    std::printf("  Cond Videos      : %zu\n", pkg.cond_videos.size());
    std::printf("  Packed Seq Len S : %d (%zu segments)\n", pkg.seq_len, pkg.segments.size());
    for (size_t i = 0; i < pkg.segments.size(); ++i) {
        const auto& seg = pkg.segments[i];
        std::printf("    seg[%zu]: [%d, %d) len=%d kind=%s(%d) sub=%d\n",
                    i, seg.start, seg.stop, seg.stop - seg.start,
                    segment_kind_name(seg.kind_code), seg.kind_code, seg.sub_index);
    }
    if (!cli.lora_path.empty()) {
        std::printf("  LoRA Fold        : %s (strength=%.3f)\n",
                    cli.lora_path.c_str(), cli.lora_strength);
    }
    std::printf("  Sampler Config   : steps=%d, denoise=%.4f, shift_v=%.1f, shift_a=%.1f, "
                "dense_steps=%d, spark_topk=%.2f, reuse_kv=%d\n",
                static_cast<int>(sched.step_maps.size()),
                cfg.denoise, cfg.shift_v, cfg.shift_a,
                cfg.dense_steps, cfg.spark_topk, cfg.reuse_kv ? 1 : 0);
    std::printf("  Unique Timesteps : M_all=%zu [", sched.unique_t.size());
    for (size_t i = 0; i < sched.unique_t.size(); ++i) {
        std::printf("%s%.6f", (i > 0) ? ", " : "", sched.unique_t[i]);
    }
    std::printf("]\n");
    std::printf("  Step Schedule    :\n");
    for (const auto& m : sched.step_maps) {
        const bool spark = (m.step >= cfg.dense_steps);
        std::printf("    step %2d [%s]: sigma_v %.6f->%.6f | sigma_a %.6f->%.6f | "
                    "t_v=%.6f(#%d) t_a=%.6f(#%d) vcond=#%d acond=#%d\n",
                    m.step,
                    spark ? "Spark" : "Dense",
                    m.sigma_v, m.sigma_v_next,
                    m.sigma_a, m.sigma_a_next,
                    m.t_v, m.idx_v,
                    m.t_a, m.idx_a,
                    m.idx_vcond, m.idx_acond);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        print_usage(argv[0]);
        return 1;
    }
    if (cli.help) {
        print_usage(argv[0]);
        return 0;
    }
    if (cli.cond_in_path.empty()) {
        std::fprintf(stderr, "Error: --cond-in <path> is required\n");
        print_usage(argv[0]);
        return 1;
    }

    using namespace r9700::models::h3;

    H3CondPackage pkg;
    std::string err;
    if (!H3CondIO::load_cond_in(cli.cond_in_path, pkg, &err)) {
        std::fprintf(stderr, "Error loading cond_in '%s': %s\n", cli.cond_in_path.c_str(), err.c_str());
        return 1;
    }

    H3SampleConfig cfg = pkg.to_sample_config();
    if (cli.has_steps) cfg.steps = cli.steps;
    if (cli.has_dense_steps) cfg.dense_steps = cli.dense_steps;
    if (cli.has_spark_topk) cfg.spark_topk = cli.spark_topk;
    if (cli.has_lock_audio) cfg.lock_audio = cli.lock_audio;
    if (cli.has_reuse_kv) cfg.reuse_kv = cli.reuse_kv;

    if (cfg.steps <= 0) {
        std::fprintf(stderr, "Error: steps must be > 0\n");
        return 1;
    }
    if (cfg.spark_topk <= 0.0f || cfg.spark_topk > 1.0f) {
        std::fprintf(stderr, "Error: --spark-topk must be in (0, 1]\n");
        return 1;
    }
    if (cfg.lock_audio && pkg.audio_init == nullptr) {
        std::fprintf(stderr, "Error: --lock-audio requires 'audio_init' tensor in cond_in\n");
        return 1;
    }

    // Use exported sigmas directly unless user explicitly overrode --steps to a different count.
    std::vector<float> sigmas_v = pkg.sigmas;
    if (cli.has_steps && static_cast<size_t>(cfg.steps + 1) != pkg.sigmas.size()) {
        sigmas_v = build_simple_sigmas(cfg.steps, cfg.denoise, cfg.shift_v);
    }

    const H3TimestepSchedule sched = collect_unique_timesteps(
        sigmas_v,
        cfg.shift_v,
        cfg.shift_a,
        cfg.lock_audio,
        pkg.has_visual_cond(),
        pkg.has_audio_cond());

    print_schedule_report(pkg, cfg, sched, cli);

    if (cli.dry_run) {
        std::printf("[DRY-RUN] Schema validation and Dual-Clock schedule build PASSED.\n");
        return 0;
    }

#ifdef R9700_HAVE_H3_MODEL
    if (cli.model_path.empty() || cli.out_path.empty()) {
        std::fprintf(stderr, "Error: --model <path> and --out <path> are required for non-dry-run execution\n");
        return 1;
    }

    H3Model model;
    H3ModelLoadOptions load_opts;
    load_opts.model_path = cli.model_path;
    load_opts.lora_path = cli.lora_path;
    load_opts.lora_strength = cli.lora_strength;
    load_opts.reuse_kv = cfg.reuse_kv;
    load_opts.lock_audio = cfg.lock_audio;

    if (!model.init(load_opts, pkg, sched, &err)) {
        std::fprintf(stderr, "Error initializing H3Model: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> video_out(pkg.video_numel, 0.0f);
    std::vector<float> audio_out(pkg.audio_numel, 0.0f);

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = H3Sampler::sample_host(
        cfg,
        sigmas_v,
        pkg.video_noise,
        pkg.video_init,
        video_out.data(),
        pkg.video_numel,
        pkg.audio_noise,
        pkg.audio_init,
        audio_out.data(),
        pkg.audio_numel,
        [&](const H3StepContext& step_ctx,
            const float* vx,
            const float* ax,
            float* v_pred_v,
            float* v_pred_a,
            std::string* step_err) {
            const auto st0 = std::chrono::steady_clock::now();
            const bool step_ok = model.run_step(step_ctx, vx, ax, v_pred_v, v_pred_a, step_err);
            const auto st1 = std::chrono::steady_clock::now();
            if (step_ok) {
                const double sms = std::chrono::duration<double, std::milli>(st1 - st0).count();
                std::printf("  [step %2d/%2d | %-5s | rkv=%d] %.2f ms (peak_vram=%.2f MiB)\n",
                            step_ctx.step, step_ctx.total_steps,
                            step_ctx.use_spark ? "Spark" : "Dense",
                            (step_ctx.reuse_kv && step_ctx.step > 0) ? 1 : 0,
                            sms, model.peak_vram_mib());
                std::fflush(stdout);
            }
            return step_ok;
        },
        &err,
        pkg.has_visual_cond(),
        pkg.has_audio_cond());
    const auto t1 = std::chrono::steady_clock::now();
    if (!ok) {
        std::fprintf(stderr, "Error during H3Sampler::sample: %s\n", err.c_str());
        return 1;
    }

    H3LatentOutMetadata out_meta;
    out_meta.dit_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_meta.adaln_precomp_ms = model.adaln_precomp_ms();
    out_meta.lora_fold_ms = model.lora_fold_ms();
    out_meta.peak_vram_mib = model.peak_vram_mib();
    out_meta.steps = static_cast<int32_t>(sched.step_maps.size());
    out_meta.reuse_kv = cfg.reuse_kv;

    if (!H3CondIO::save_latent_out(
            cli.out_path,
            video_out.data(),
            pkg.video_shape,
            audio_out.data(),
            pkg.audio_shape,
            out_meta,
            &err)) {
        std::fprintf(stderr, "Error writing latent_out '%s': %s\n", cli.out_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("[OK] Saved latent_out to %s (dit_wall_ms=%.2f ms, adaln_precomp_ms=%.2f ms, lora_fold_ms=%.2f ms, peak_vram_mib=%.2f MiB = %.2f GiB)\n",
                cli.out_path.c_str(), out_meta.dit_wall_ms, out_meta.adaln_precomp_ms,
                out_meta.lora_fold_ms, out_meta.peak_vram_mib, out_meta.peak_vram_mib / 1024.0);
    return 0;
#else
    std::fprintf(stderr,
                 "Error: binary built without R9700_HAVE_H3_MODEL (Lane 2 standalone mode). "
                 "Pass --dry-run to validate cond_in & schedule.\n");
    return 2;
#endif
}
