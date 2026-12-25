// p47_standalone_smoke.cpp — phase 47 (item 134) gated minimal standalone
// pipeline sample (T2VA).
//
// One process, one in-order sycl::queue, one Pipeline:
//   configure -> inject real modules (TE Qwen3VL encoder, P6DiTBackend behind
//   RealDiTAdapter via libp13bdit.so + the SYCL runtime TU, audio VAE decode,
//   video VAE decoder xpu-av-vd) -> bind_queue -> prepare (stage plan:
//   measured module plans; host probes only, no device open) -> run:
//     Stage A: TE stage buffer (load) -> TE encode -> TE stage buffer freed
//     Stage B1: DiT stage buffer (load) -> P6DiTBackend forward x steps ->
//               DiT stage buffer freed
//     Stage D: decoders loaded -> audio VAE decode -> video VAE decode ->
//               outputs captured + dumped -> freed
//
// Minimal latent geometry: width=64, height=64, length=8 (latent_t=2,
// latent_h=4, latent_w=4; audio latent_t=2), steps=1, cfg=1.0.  The prompt is
// tokenized by the injected Qwen tokenizer: "hello world" -> 11 tokens; TE
// workspace seq cap 256 (plan 24.62 GiB, the phase-44 validated band); the P6
// DiT at S=23 rows (text 11 + audio 4 + video 8), M=3 (t_v=0, t_a=0, 0.999, 1.0
// -> unique {0, 0.999, 1.0}).
//
// Safety: single process/queue/handle; the runner (p47_run_smoke.sh) does the
// preflight/postflight gate (dmesg Engine reset/Oops, xpu-smi, zombies,
// owner containers) and a timeout; any gate violation aborts with rc 99.
#include "xpu_pipeline.hpp"
#include "pipeline_integration.hpp"
#include "host_modules.hpp"
#include "stage_plan_manager.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using xpu_pipeline::Pipeline;
using xpu_pipeline::PipelineConfig;
using xpu_pipeline::PipelineResult;
using namespace xpu_pipeline_integration;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: keep the log on a crash
    const std::string root =
        "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/";
    const std::string out_dir = argc > 2 ? argv[2] : "/tmp/xuan-xpu-p47/out";
    const std::string mode = argc > 1 ? argv[1] : "t2va";
    const bool ref2va = (mode == "ref2va");
    SyntheticModelSpec spec;
    spec.dit_model_path = argv[3] ? argv[3] : "";
    if (spec.dit_model_path.empty())
        spec.dit_model_path =
            root + "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors";
    spec.qwen_model_path = root + "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
    spec.video_vae_path = root + "vae/minimax_h3_video_vae_fp16.safetensors";
    spec.video_vae_decoder_path = spec.video_vae_path;
    spec.audio_vae_path = root + "vae/minimax_h3_audio_vae_fp32.safetensors";
    spec.tokenizer_vocab_json =
        "/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/text_encoders/qwen35_tokenizer/vocab.json";
    spec.tokenizer_merges_txt =
        "/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/text_encoders/qwen35_tokenizer/merges.txt";
    spec.prompt = "hello world";   // Qwen tokenizer: 11 tokens (S=11+4+8=23)
    spec.width = 64;
    spec.height = 64;
    spec.length = 8;       // latent_t = 2, latent_h = 4, latent_w = 4
    spec.steps = 1;
    spec.cfg = 1.0f;
    spec.shift_v = 12.0f;
    spec.shift_a = 3.0f;
    spec.dense_steps = 1;
    spec.use_real_modules = true;
    spec.use_real_dit = true;
    spec.use_real_video_decoder = true;
    spec.te_max_seq_len = 256;  // TE workspace cap (phase-44 validated band: plan 24.62 GiB)
    spec.seed_initial_latent = true;
    spec.out_path = out_dir + "/out.mp4";
    spec.dump_video_path = out_dir + "/video_pixels.f32";
    spec.dump_audio_path = out_dir + "/audio_pcm.f32";
    spec.dump_summary_path = out_dir + "/summary.json";
    spec.vram_budget_mib = 32768;
    // optional Ref2VA cond: 1 CondVideo latent block (T=1, same h/w as target)
    // + RefAudio T=2 (32x2x2), matching the validated p6_layout cond rules.
    std::vector<float> cond_v, cond_a;
    if (ref2va) {
        // CondVideo block: one latent [24, T_c=2, 4, 4] (the P6 backend requires
        // the cond rows to be a whole multiple of the target video rows: the
        // target latent_t=2 -> 8 rows; T_c=2 -> 8 rows).  RefAudio [32,2,T=2]
        // -> 4 rows.
        cond_v.assign(24 * 2 * 4 * 4, 0.05f);
        cond_a.assign(32 * 2 * 2, 0.02f);
        spec.cond_video_latent = cond_v;      // [24, T_c=2, 4, 4] (vector copy)
        spec.cond_video_numel = cond_v.size();
        spec.cond_video_t = 2; spec.cond_video_h = 4; spec.cond_video_w = 4;
        spec.cond_audio_latent = cond_a;      // [32, 2, T=2]
        spec.cond_audio_numel = cond_a.size();
        spec.cond_audio_t = 2;
    }

    Pipeline pipeline;
    PipelineConfig cfg = make_pipeline_config(spec);
    std::string err;
    if (!pipeline.configure(cfg, &err)) {
        std::printf("[smoke47] FAIL configure: %s\n", err.c_str());
        return 2;
    }
    // single in-order queue (one process, one queue)
    sycl::queue q{sycl::property::queue::in_order()};
    std::printf("[smoke47] queue in_order=%d\n", (int)q.is_in_order());

    RealModulesHandles handles;
    if (!build_and_inject_real_modules_ex(pipeline, q, spec, &handles, &err)) {
        std::printf("[smoke47] FAIL inject: %s\n", err.c_str());
        return 3;
    }
    if (!pipeline.bind_queue(q, &err)) {
        std::printf("[smoke47] FAIL bind_queue: %s\n", err.c_str());
        return 4;
    }
    // phase 47: Stage D output dump (raw f32 video pixels / audio PCM + json
    // summary) captured from the host-visible copies.
    pipeline.set_output_dump_paths(spec.dump_video_path, spec.dump_audio_path,
                                   spec.dump_summary_path);

    // preflight: prepare() = host probes + measured stage plan (no device open
    // on the phase-47 device path).
    double t0 = now_ms();
    if (!pipeline.prepare(&err)) {
        std::printf("[smoke47] FAIL prepare: %s\n", err.c_str());
        return 5;
    }
    const auto sp = pipeline.stage_plan_summary();
    const double t_prep = now_ms() - t0;
    const double MiB = 1024.0 * 1024.0;
    std::printf("[smoke47] prepare ok in %.1f ms\n", t_prep);
    std::printf("[smoke47] measured plan: TE %.2f GiB, DiT %.2f GiB, video VAE (max enc/dec) %.2f GiB, audio VAE %.2f GiB\n",
                sp.te_bytes / (1024.0 * 1024 * 1024), sp.dit_bytes / (1024.0 * 1024 * 1024),
                sp.video_vae_bytes / (1024.0 * 1024 * 1024), sp.audio_vae_bytes / (1024.0 * 1024 * 1024));
    std::printf("[smoke47] stage plan: max_stage %.1f MiB, required(+headroom) %.1f MiB, fits=%d, stages=%d\n",
                sp.max_stage_bytes / MiB, sp.required_bytes / MiB, (int)sp.fits, sp.n_stages);
    for (const char* nm : {"te_bytes", "dit_bytes", "video_vae_bytes", "audio_vae_bytes"}) {
        const size_t v = std::strcmp(nm, "te_bytes") == 0 ? sp.te_bytes
                        : std::strcmp(nm, "dit_bytes") == 0 ? sp.dit_bytes
                        : std::strcmp(nm, "video_vae_bytes") == 0 ? sp.video_vae_bytes
                        : sp.audio_vae_bytes;
        if (v >= 28ull * 1024 * 1024 * 1024) {
            std::printf("[smoke47] FAIL preflight: %s %.2f GiB >= 28 GiB budget\n", nm, v / (1024.0*1024*1024));
            return 6;
        }
    }
    if (!sp.fits) { std::printf("[smoke47] FAIL preflight: stage plan does not fit\n"); return 6; }

    // run: staged pipeline (TE stage -> DiT stage -> Stage D decoders)
    PipelineResult res;
    t0 = now_ms();
    const bool ran = pipeline.run(spec.prompt, res, &err);
    const double t_run = now_ms() - t0;
    if (!ran) {
        std::printf("[smoke47] FAIL run: %s\n", err.c_str());
        std::printf("[smoke47] transitions:\n%s\n", pipeline.stage_transition_log().c_str());
        pipeline.release();
        return 7;
    }
    std::printf("[smoke47] run ok in %.1f ms: stage_ms A=%.0f B1=%.0f C=%.0f B2=%.0f D=%.0f\n",
                t_run, res.stage_ms[0], res.stage_ms[1], res.stage_ms[2],
                res.stage_ms[3], res.stage_ms[4]);
    const auto& o = pipeline.last_outputs();
    auto stats = [](const std::vector<float>& v, double& mx, double& rms, bool& finite) {
        mx = 0.0; double s2 = 0.0; finite = true; size_t n = 0;
        for (float x : v) { if (!std::isfinite(x)) finite = false; mx = std::fmax(mx, std::fabs((double)x)); s2 += (double)x * x; ++n; }
        rms = n ? std::sqrt(s2 / (double)n) : 0.0;
    };
    double vmx=0, vrms=0, amx=0, arms=0; bool vf=false, af=false;
    stats(o.video_pixels, vmx, vrms, vf);
    stats(o.audio_pcm, amx, arms, af);
    std::printf("[smoke47] outputs: video=%d numel=%zu shape=[%lld,%lld,%lld,%lld,%lld] finite=%d maxabs=%.4e rms=%.4e\n",
                (int)o.has_video, o.video_pixels.size(),
                (long long)o.video_shape[0], (long long)o.video_shape[1], (long long)o.video_shape[2],
                (long long)o.video_shape[3], (long long)o.video_shape[4], (int)vf, vmx, vrms);
    std::printf("[smoke47] outputs: audio=%d channels=%d samples=%d numel=%zu finite=%d maxabs=%.4e rms=%.4e\n",
                (int)o.has_audio, o.audio_channels, o.audio_samples, o.audio_pcm.size(), (int)af, amx, arms);
    bool all_ok = vf && af && o.has_video && o.has_audio && vmx > 0.0 && amx > 0.0;
    std::printf("[smoke47] outputs nonzero: video=%d audio=%d\n", (int)(vmx > 0), (int)(amx > 0));
    std::printf("[smoke47] transitions:\n%s", pipeline.stage_transition_log().c_str());
    std::printf("[smoke47] last_outputs: latent_t=%d latent_h=%d latent_w=%d\n",
                o.latent_t, o.latent_h, o.latent_w);
    pipeline.release();
    std::printf("[smoke47] %s (rc 0)\n", all_ok ? "PASS" : "FAIL outputs");
    return all_ok ? 0 : 8;
}
