// pipeline_integration_main.cpp — xuan-XPU host-side standalone pipeline
// integration driver: configure → prepare → run → release.
//
// Wires delivered host-only modules (items 35/40/42/44) into the item 33
// pipeline skeleton and exercises the full orchestration flow with synthetic
// data. No DPC++, no B70, no GPU required for host build.
//
// Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
// and the xuan-XPU pipeline skeleton (item 33).
//
// Safety rules: kernels see device pointers only (stubs treat device pointers as
// host-accessible for validation); no weight overcommit; existing xpu/ paths
// untouched.
#include "pipeline_integration.hpp"
#include "host_modules.hpp"

// Delivered module headers (items 40 / 42 / 44)
#include "conditioning_xpu.hpp"
#include "preprocess_xpu.hpp"
#include "elementwise_xpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

namespace xpu_pipeline_integration {
namespace {

using xpu_pipeline::H3SegmentDesc;
using xpu_pipeline::H3SegmentKind;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

// ---------------------------------------------------------------------------
// make_pipeline_config
// ---------------------------------------------------------------------------

PipelineConfig make_pipeline_config(const SyntheticModelSpec& spec) {
    PipelineConfig cfg;
    cfg.dit_model_path = spec.dit_model_path;
    cfg.qwen_model_path = spec.qwen_model_path;
    cfg.video_vae_path = spec.video_vae_path;
    cfg.audio_vae_path = spec.audio_vae_path;
    cfg.tokenizer_path = spec.tokenizer_vocab_json.empty()
                             ? spec.tokenizer_merges_txt
                             : spec.tokenizer_vocab_json;
    cfg.width = spec.width;
    cfg.height = spec.height;
    cfg.length = spec.length;
    cfg.steps = spec.steps;
    cfg.denoise = spec.denoise;
    cfg.cfg = spec.cfg;
    cfg.shift_v = spec.shift_v;
    cfg.shift_a = spec.shift_a;
    cfg.dense_steps = spec.dense_steps;
    cfg.spark_topk = spec.spark_topk;
    cfg.lock_audio = spec.lock_audio;
    cfg.two_pass = spec.two_pass;
    cfg.pass2_steps = spec.pass2_steps;
    cfg.pass2_denoise = spec.pass2_denoise;
    cfg.pass2_cfg = spec.pass2_cfg;
    cfg.pass2_dense_steps = spec.pass2_dense_steps;
    cfg.pass2_spark_topk = spec.pass2_spark_topk;
    cfg.pass2_lock_audio = spec.pass2_lock_audio;
    cfg.use_fusion = spec.use_fusion;
    cfg.use_longctx = spec.use_longctx;
    cfg.allow_fallback = spec.allow_fallback;
    cfg.out_path = spec.out_path;
    cfg.vram_budget_mib = spec.vram_budget_mib;
    cfg.seed_initial_latent = spec.seed_initial_latent;
    cfg.seed = spec.seed;
    // phase 47 (item 134): Ref2VA / FL2VA cond-row latents (additive; default
    // empty = plain T2VA).
    cfg.cond_video_latent = spec.cond_video_latent.empty()
                                ? nullptr : spec.cond_video_latent.data();
    cfg.cond_video_numel = spec.cond_video_numel > 0 ? spec.cond_video_numel
                                                     : spec.cond_video_latent.size();
    cfg.cond_video_t = spec.cond_video_t;
    cfg.cond_video_h = spec.cond_video_h;
    cfg.cond_video_w = spec.cond_video_w;
    cfg.cond_video_sub_index = spec.cond_video_sub_index;
    cfg.cond_audio_latent = spec.cond_audio_latent.empty()
                                ? nullptr : spec.cond_audio_latent.data();
    cfg.cond_audio_numel = spec.cond_audio_numel > 0 ? spec.cond_audio_numel
                                                     : spec.cond_audio_latent.size();
    cfg.cond_audio_t = spec.cond_audio_t;
    // phase 48: refs-style cond blocks (validated p6_layout refs cursor).
    cfg.ref_blocks = spec.ref_blocks;
    return cfg;
}

// ---------------------------------------------------------------------------
// build_and_inject_host_modules
// ---------------------------------------------------------------------------

bool build_and_inject_host_modules(Pipeline& pipeline,
                                    const SyntheticModelSpec& spec,
                                    bool use_stubs_for_device,
                                    std::string* err) {
    // Tokenizer (item 35) — real host implementation
    auto tok = make_host_tokenizer();
    auto* htok = dynamic_cast<HostTokenizer*>(tok.get());
    bool tok_ok = false;
    const bool have_vocab = !spec.tokenizer_vocab_json.empty();
    const bool have_merges = !spec.tokenizer_merges_txt.empty();
    if (htok && have_vocab && have_merges) {
        tok_ok = htok->load_files(spec.tokenizer_vocab_json, spec.tokenizer_merges_txt, err);
    } else if (have_vocab || have_merges) {
        tok_ok = tok->load(have_vocab ? spec.tokenizer_vocab_json
                                       : spec.tokenizer_merges_txt, err);
    } else {
        // No tokenizer paths given: skip loading quietly (host-only
        // validation); the dummy tokenizer is injected so the orchestration
        // flow can still be exercised.
        tok_ok = true;
    }
    if (!tok_ok) {
        // Tokenizer files may be absent in host-only validation; continue with
        // a dummy tokenizer so the orchestration flow can still be exercised.
        if (err) *err = std::string("tokenizer load (non-fatal for host stub): ") +
                        (err ? *err : std::string(""));
    }
    if (!pipeline.set_tokenizer(std::move(tok), true)) {
        return fail(err, "failed to inject tokenizer");
    }

    // Sampler (item 35) — real host implementation
    auto samp = make_host_sampler();
    if (!pipeline.set_sampler(std::move(samp), true)) {
        return fail(err, "failed to inject sampler");
    }

    // Mux (item 35) — real host implementation (needs ffmpeg at runtime)
    auto mux = make_host_mux();
    if (!pipeline.set_mux(std::move(mux), true)) {
        return fail(err, "failed to inject mux");
    }

    // Device modules (items 17/23/26/27/31) — host stubs unless real prototypes
    // are linked in. Stubs return "needs B70/SYCL" errors on device calls.
    auto te = make_host_text_encoder();
    if (!pipeline.set_text_encoder(std::move(te), true)) {
        return fail(err, "failed to inject text encoder");
    }
    auto vvae = make_host_video_vae();
    if (!pipeline.set_video_vae(std::move(vvae), true)) {
        return fail(err, "failed to inject video VAE");
    }
    auto avae = make_host_audio_vae();
    if (!pipeline.set_audio_vae(std::move(avae), true)) {
        return fail(err, "failed to inject audio VAE");
    }
    auto dit = make_host_dit();
    if (!pipeline.set_dit(std::move(dit), true)) {
        return fail(err, "failed to inject DiT");
    }
    auto attn = make_host_attention();
    if (!pipeline.set_attention(std::move(attn), true)) {
        return fail(err, "failed to inject attention");
    }
    auto fusion = make_host_fusion();
    if (!pipeline.set_fusion(std::move(fusion), true)) {
        return fail(err, "failed to inject fusion");
    }

    return true;
}

// ---------------------------------------------------------------------------
// build_conditioning_inputs (items 40 + 42 + 44)
// ---------------------------------------------------------------------------

bool build_conditioning_inputs(const std::string& text,
                                const std::vector<std::string>& ref_images,
                                const std::vector<std::string>& ref_videos,
                                const std::vector<std::string>& ref_audios,
                                int32_t target_w, int32_t target_h, int32_t target_t,
                                ConditioningInputs& out, std::string* err) {
    using xpu_preprocess::PreprocessConfig;
    using xpu_preprocess::RefImageSpec;
    using xpu_preprocess::RefVideoSpec;
    using xpu_preprocess::RefAudioSpec;
    using xpu_preprocess::RefImageSizeMode;
    using xpu_preprocess::ResolvedRefBlock;
    using xpu_preprocess::PackedLayout;
    using xpu_preprocess::compute_ref_image_size;
    using xpu_preprocess::sample_ref_video;
    using xpu_preprocess::prep_audio_latent;
    using xpu_preprocess::parse_prompt_tags;
    using xpu_preprocess::resolve_multimodal_refs;
    using xpu_preprocess::build_packed_layout;
    using xpu_preprocess::TagRefs;
    using xpu_preprocess::RefPresentationItem;
    using xpu_preprocess::compute_ref_video_size;
    using xpu_preprocess::ref_video_soundtrack_audio_t;
    using xpu_preprocess::AudioPrep;

    PreprocessConfig cfg;

    // 1. Prompt tags → validate tag/ref alignment
    TagRefs tags;
    if (!parse_prompt_tags(text, static_cast<int32_t>(ref_images.size()),
                           static_cast<int32_t>(ref_videos.size()),
                           static_cast<int32_t>(ref_audios.size()), tags, err)) {
        return false;
    }

    // 2. Ref image resize (Match mode): scaled dims, never upscale
    std::vector<RefImageSpec> rif_specs;
    for (size_t i = 0; i < ref_images.size(); ++i) {
        // Synthetic: assume each ref image is 1024x1024 (real impl would decode)
        int32_t iw = 1024, ih = 1024;
        auto [sw, sh] = compute_ref_image_size(iw, ih, target_w, target_h,
                                                RefImageSizeMode::Match,
                                                cfg.canvas_multiple, err);
        if (err && !err->empty()) return false;
        rif_specs.push_back(RefImageSpec{sw, sh});
    }

    // 3. Ref video frame sampling (17k+5 family)
    std::vector<RefVideoSpec> rvid_specs;
    std::vector<RefPresentationItem> presentation;
    for (size_t i = 0; i < ref_videos.size(); ++i) {
        // Synthetic: assume each ref video has target_t frames
        auto vsample = sample_ref_video(target_t, target_t, cfg.video_fps, err);
        if (err && !err->empty()) return false;
        auto [vw, vh] = compute_ref_video_size(640, 360, cfg.canvas_multiple, err);
        if (err && !err->empty()) return false;
        RefVideoSpec vspec;
        vspec.width = vw;
        vspec.height = vh;
        vspec.frame_count = vsample.sampled_frames;
        vspec.has_soundtrack = true;
        vspec.soundtrack_audio_latent_t = ref_video_soundtrack_audio_t(
            vsample.sampled_frames, cfg.video_fps, err);
        if (err && !err->empty()) return false;
        rvid_specs.push_back(vspec);
    }

    // 4. Ref audio preprocess (pad/trim)
    std::vector<RefAudioSpec> raud_specs;
    for (size_t i = 0; i < ref_audios.size(); ++i) {
        RefAudioSpec aspec;
        aspec.audio_latent_t = target_t / 2;  // synthetic
        raud_specs.push_back(aspec);
    }

    // 5. Resolve refs → presentation items + resolved blocks
    std::vector<ResolvedRefBlock> ref_blocks;
    if (!resolve_multimodal_refs(target_w, target_h, target_t,
                                  RefImageSizeMode::Match,
                                  std::span<const RefImageSpec>(rif_specs),
                                  std::span<const RefVideoSpec>(rvid_specs),
                                  std::span<const RefAudioSpec>(raud_specs),
                                  presentation, ref_blocks, cfg, err)) {
        return false;
    }

    // 6. Build packed layout (position_ids [S,3], segments, img/audio update)
    int32_t text_len = static_cast<int32_t>(text.size()) / 4;  // synthetic token estimate
    if (text_len <= 0) text_len = 1;
    int32_t latent_t = (target_t + 3) / 4;  // 4px/latent frame
    int32_t latent_h = target_h / 16;
    int32_t latent_w = target_w / 16;
    int32_t target_audio_t = latent_t;  // synthetic audio latent t

    PackedLayout layout;
    if (!build_packed_layout(text_len,
                              std::span<const ResolvedRefBlock>(ref_blocks),
                              target_audio_t,
                              latent_t, latent_h, latent_w,
                              layout, err, nullptr, nullptr, cfg)) {
        return false;
    }

    // 7. Convert packed layout segments to H3SegmentDesc flat array
    out.segments = layout.segments;
    out.n_segments = static_cast<int32_t>(layout.segments.size() / 4);

    // 8. Conditioning text embed via item 40 condition_proj (host stub)
    //    Synthetic: text embed = condition_proj applied to dummy text tokens
    out.text_len = text_len;
    out.hidden_size = 5376;
    out.text_embed.assign(static_cast<size_t>(text_len) * 5376, 0.0f);

    // 9. Cond video/audio latents via item 40 patch embed (host stub)
    out.cond_video_t = latent_t;
    out.cond_video_h = latent_h;
    out.cond_video_w = latent_w;
    size_t v_numel = static_cast<size_t>(24) * latent_t * latent_h * latent_w;
    out.cond_video_latent.assign(v_numel, 0.0f);
    size_t a_numel = static_cast<size_t>(32) * 2 * target_audio_t;
    out.cond_audio_latent.assign(a_numel, 0.0f);
    out.cond_audio_t = target_audio_t;

    (void)presentation;
    return true;
}

// ---------------------------------------------------------------------------
// run_integration
// ---------------------------------------------------------------------------

bool run_integration(const SyntheticModelSpec& spec,
                      PipelineResult& result, std::string* err) {
    Pipeline pipeline;

    // 1. Configure
    PipelineConfig cfg = make_pipeline_config(spec);
    if (!pipeline.configure(cfg, err)) {
        return fail(err, "pipeline.configure failed");
    }

    // 2. Inject host modules
#ifdef XPU_PIPELINE_USE_REAL_MODULES
    {
        // Bind a SYCL queue (stub on host, real on B70) and inject real-module
        // adapters bound to it. Device-required modules probe/plan on host;
        // encode/decode stage() calls need B70/SYCL and report accordingly.
        // (phase 43: the original `{ ... } else { ... }` was a bare block with
        //  an else — invalid C++; now a plain block for the real-module path.)
        sycl::queue q;
        if (!build_and_inject_real_modules(pipeline, q, spec, err)) {
            return fail(err, "build_and_inject_real_modules failed");
        }
    }
#else
    if (!build_and_inject_host_modules(pipeline, spec, true, err)) {
        return fail(err, "build_and_inject_host_modules failed");
    }
#endif  // XPU_PIPELINE_USE_REAL_MODULES

    // phase 47: optional Stage D output dump (raw f32 + summary json).
    if (!spec.dump_video_path.empty() || !spec.dump_audio_path.empty() ||
        !spec.dump_summary_path.empty()) {
        pipeline.set_output_dump_paths(spec.dump_video_path,
                                       spec.dump_audio_path,
                                       spec.dump_summary_path);
    }
    // 3. Prepare (probe + stage; host mmap, 0 GPU)
    if (!pipeline.prepare(err)) {
        return fail(err, "pipeline.prepare failed: " + *err);
    }
    if (!pipeline.is_prepared()) {
        return fail(err, "pipeline not prepared after prepare()");
    }

    // 4. Build conditioning inputs (items 40/42/44)
    ConditioningInputs cond;
    if (!build_conditioning_inputs(spec.prompt.empty() ? std::string("a video")
                                                       : spec.prompt,
                                    spec.ref_images, spec.ref_videos,
                                    spec.ref_audios,
                                    spec.width, spec.height, spec.length,
                                    cond, err)) {
        return fail(err, "build_conditioning_inputs failed: " + *err);
    }

    // 5. Run (configure → prepare → run → release)
    //    On host-only build, run() proceeds through tokenize/sampler then hits
    //    device-module stubs ("needs B70/SYCL"). This validates orchestration.
    if (!pipeline.run(spec.prompt, result, err)) {
        // Device stubs are expected to fail on host; report how far we got.
        if (err && err->find("needs B70/SYCL") != std::string::npos) {
            // Expected on host-only build; orchestration flow validated up to
            // the device boundary. Treat as success for host validation.
            result.error = *err;
            result.out_path = spec.out_path;
            return true;
        }
        return fail(err, "pipeline.run failed: " + *err);
    }

    // 6. Release
    pipeline.release();

    return true;
}

}  // namespace xpu_pipeline_integration
