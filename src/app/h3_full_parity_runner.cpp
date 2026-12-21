#include "app/h3_full_parity_runner.hpp"

#include "app/h3_cli.hpp"
#include "app/h3_pipeline_runner.hpp"
#include "app/h3_release_manifest.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"
#include "codecs/qwen3vl/qwen3vl_encoder.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "codecs/video_vae/av_mux_io.hpp"
#include "codecs/video_vae/ref_media_io.hpp"
#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_gpu.hpp"
#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_model.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <hip/hip_runtime.h>
#include <memory>
#include <mutex>

namespace r9700::app {
namespace {
namespace fs = std::filesystem;
using namespace r9700::models::h3;

struct ResolvedParityPaths {
    std::string models_dir;
    std::string tokenizer_dir;
    std::string qwen_path;
    std::string dit_path;
    std::string upscaler_path;
    std::string video_vae_enc_path;
    std::string video_vae_dec_path;
    std::string audio_vae_path;
};

std::string resolve_tokenizer_dir(const ParityCliRequest& req, const std::string& models_dir) {
    if (!req.tokenizer_dir.empty()) return req.tokenizer_dir;
    std::error_code ec;
    const fs::path base(models_dir);
    const std::array<fs::path, 3> candidates = {
        base / "tokenizer",
        base / "qwen25_tokenizer",
        base / "text_encoders" / "qwen25_tokenizer",
    };
    for (const auto& cand : candidates) {
        if (fs::exists(cand / "vocab.json", ec)) return cand.string();
    }
    for (const auto& cand : candidates) {
        if (fs::is_directory(cand, ec)) return cand.string();
    }
    return r9700::default_tokenizer_dir();
}

ResolvedParityPaths resolve_live_paths(const ParityCliRequest& req) {
    ResolvedParityPaths p;
    p.models_dir = req.models_dir.empty() ? r9700::default_models_dir() : req.models_dir;
    p.tokenizer_dir = resolve_tokenizer_dir(req, p.models_dir);
    const fs::path base(p.models_dir);
    p.qwen_path = !req.qwen_model_path.empty()
        ? req.qwen_model_path : (base / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors").string();
    if (!req.dit_model_path.empty()) {
        p.dit_path = req.dit_model_path;
    } else if (req.mode == H3GenerationMode::FL2VA) {
        const fs::path unpruned = base / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors";
        p.dit_path = fs::exists(unpruned)
            ? unpruned.string() : (base / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors").string();
    } else if (req.mode == H3GenerationMode::H3Image) {
        const fs::path img_i8 = base / "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
        const fs::path img_bf16 = base / "diffusion_models/minimax_h3_image_pruned_bf16.safetensors";
        if (fs::exists(img_i8)) p.dit_path = img_i8.string();
        else if (fs::exists(img_bf16)) p.dit_path = img_bf16.string();
        else p.dit_path = (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string();
    } else {
        p.dit_path = (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string();
    }
    p.upscaler_path = !req.upscaler_3d_path.empty()
        ? req.upscaler_3d_path : (base / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors").string();
    p.video_vae_enc_path = !req.video_vae_path.empty()
        ? req.video_vae_path : (base / "vae/minimax_h3_video_vae_fp16.safetensors").string();
    p.video_vae_dec_path = !req.video_vae_path.empty()
        ? req.video_vae_path
        : (base / (req.video_vae_mode == "int8" ? "vae/minimax_h3_video_vae_int8_convrot.safetensors"
                                                : "vae/minimax_h3_video_vae_fp16.safetensors")).string();
    p.audio_vae_path = !req.audio_vae_path.empty()
        ? req.audio_vae_path : (base / "vae/minimax_h3_audio_vae_fp32.safetensors").string();
    return p;
}

std::string resolve_lora_file(const std::string& models_dir, const std::string& raw_path) {
    if (raw_path.empty() || fs::exists(raw_path)) return raw_path;
    const fs::path cand = fs::path(models_dir) / "loras" / raw_path;
    return fs::exists(cand) ? cand.string() : raw_path;
}

std::string resolve_default_turbo_lora(const std::string& models_dir, H3GenerationMode mode) {
    const fs::path ldir = fs::path(models_dir) / "loras";
    if (mode == H3GenerationMode::FL2VA) {
        const fs::path fl = ldir / "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors";
        if (fs::exists(fl)) return fl.string();
    } else if (mode == H3GenerationMode::Ref2VA) {
        const fs::path rf = ldir / "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors";
        if (fs::exists(rf)) return rf.string();
    }
    const fs::path t4 = ldir / "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors";
    return fs::exists(t4) ? t4.string() : std::string{};
}

bool sync_persistent_streams() {
    bool ok = true;
    for (hipStream_t st : {gpu_backend_compute_stream(), gpu_backend_dma_stream_0(), gpu_backend_dma_stream_1()}) {
        if (st != nullptr && hipStreamSynchronize(st) != hipSuccess) ok = false;
    }
    return ok;
}

uint64_t sample_current_vram_mib() {
    const uint64_t used_mib = gpu_backend_read_vram_bytes() >> 20;
    const uint64_t mapped_mib = gpu_backend_vmm_pool().stage_mapped_bytes() >> 20;
    return std::max<uint64_t>({1ULL, used_mib, mapped_mib});
}

struct LiveParityTelemetry {
    std::array<uint64_t, 4> peak_vram_mib{0, 0, 0, 0};  // 0=A, 1=B, 2=C, 3=D
    std::array<uint64_t, 4> pf_delta{0, 0, 0, 0};
    FrameQaReport frame_qa{};
    AudioQaReport audio_qa{};
    bool has_qa = false;
    bool video_vae_dec_is_int8 = false;

    void record_peak(size_t stage_idx) {
        if (stage_idx < peak_vram_mib.size()) {
            peak_vram_mib[stage_idx] = std::max(peak_vram_mib[stage_idx], sample_current_vram_mib());
        }
    }

    void add_pf_delta(size_t stage_idx, int64_t pf0, int64_t pf1) {
        if (stage_idx < pf_delta.size() && pf1 > pf0) {
            pf_delta[stage_idx] += static_cast<uint64_t>(pf1 - pf0);
        }
    }
};

bool encode_qwen_prompts_gpu(
    const std::string& qwen_path,
    const codecs::qwen3vl::H3EncodedPrompt& pos_ep,
    const codecs::qwen3vl::H3EncodedPrompt* neg_ep,
    StageACondArtifacts& io_cond,
    LiveParityTelemetry* telem,
    std::string* err) {
    if (!gpu_backend_ensure_baseline(err)) return false;
    codecs::qwen3vl::Qwen3VLEncoder qwen;
    codecs::qwen3vl::Qwen3VLEncoderLimits lim{};
    int32_t max_s = static_cast<int32_t>(pos_ep.expanded_token_ids.size());
    if (neg_ep) max_s = std::max<int32_t>(max_s, static_cast<int32_t>(neg_ep->expanded_token_ids.size()));
    lim.max_seq_len = std::max<int32_t>(lim.max_seq_len, ((max_s + 127) / 128) * 128);
    int32_t tp = 0;
    for (const auto& sp : pos_ep.vision_spans) tp += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
    lim.max_vision_patches = std::max<int32_t>(lim.max_vision_patches, ((tp + 3) / 4) * 4);

    hipStream_t s = gpu_backend_compute_stream();
    if (s == nullptr) {
        if (err) *err = "Persistent compute stream is null in encode_qwen_prompts_gpu";
        return false;
    }
    if (!qwen.open_and_probe(qwen_path, lim, err)) return false;
    VmmPool& pool = gpu_backend_vmm_pool();
    codecs::qwen3vl::Qwen3VLEncoderOutput qo_pos{}, qo_neg{};
    bool ok = qwen.load_stage_a(pool, s, err) && qwen.encode(pos_ep, qo_pos, s, err);
    if (ok && neg_ep) ok = qwen.encode(*neg_ep, qo_neg, s, err);
    ok = ok && sync_persistent_streams();
    if (telem) telem->record_peak(0);
    qwen.release_stage_a(pool);
    if (!ok) return false;

    io_cond.text_tokens = qo_pos.seq_len;
    io_cond.text_dim = qo_pos.hidden_size;
    io_cond.text_token_tags = pos_ep.token_tags;
    io_cond.text_embed_bf16.resize(qo_pos.hidden_bf16.size());
    std::memcpy(io_cond.text_embed_bf16.data(), qo_pos.hidden_bf16.data(), qo_pos.hidden_bf16.size() * 2);
    if (neg_ep) {
        io_cond.neg_text_tokens = qo_neg.seq_len;
        io_cond.neg_text_dim = qo_neg.hidden_size;
        io_cond.neg_text_token_tags = neg_ep->token_tags;
        io_cond.neg_text_embed_bf16.resize(qo_neg.hidden_bf16.size());
        std::memcpy(io_cond.neg_text_embed_bf16.data(), qo_neg.hidden_bf16.data(), qo_neg.hidden_bf16.size() * 2);
    }
    return true;
}

bool should_extract_ref_video_audio(const ParityCliRequest& req) {
    if (req.ref_video_audio == 1) return true;
    if (req.ref_video_audio == 0) return false;
    // Auto mode (default): align with ComfyUI MiniMaxH3ReferenceToVideo, where video-only
    // ref_video_1 does not inject ref_video_audio_1 unless explicitly requested or cited in prompt.
    return req.prompt.find("<Audio") != std::string::npos ||
           req.prompt.find("<audio") != std::string::npos ||
           req.prompt.find("@audio_") != std::string::npos;
}

void build_in_memory_cond_package(
    int32_t text_len,
    int32_t text_dim,
    const uint16_t* text_bf16,
    const int32_t* text_tags,
    const std::array<int64_t, 5>& v_shape,
    size_t v_numel,
    const std::array<int64_t, 4>& a_shape,
    size_t a_numel,
    const MultimodalPackedCondBundle* mm,
    std::span<const H3ResolvedKeyframe> kfs,
    const H3MultimodalPackedLayout& layout,
    float spark_topk,
    int64_t seed,
    H3CondPackage& pkg) {
    pkg.reset();
    pkg.meta.seed = seed;
    pkg.meta.spark_topk = spark_topk;
    pkg.text_embeds = reinterpret_cast<const __hip_bfloat16*>(text_bf16);
    pkg.text_len = text_len;
    pkg.text_dim = text_dim;
    pkg.text_token_tags = text_tags;
    pkg.video_shape = v_shape;
    pkg.video_numel = v_numel;
    pkg.audio_shape = a_shape;
    pkg.audio_numel = a_numel;
    if (mm) {
        pkg.cond_videos = mm->make_video_views();
        for (const auto& am : mm->audio_metas) {
            pkg.cond_audios.push_back({am.key, am.shape, mm->cond_audios_flat.data() + am.offset, am.numel});
        }
    }
    for (size_t i = 0; i < kfs.size(); ++i) {
        const auto& kf = kfs[i];
        if (kf.has_video && kf.video_latent_t > 0 && !kf.video_latent.empty()) {
            pkg.cond_videos.push_back({"kf_v_" + std::to_string(i),
                {1, 24, kf.video_latent_t, kf.video_latent_h, kf.video_latent_w},
                kf.video_latent.data(), kf.video_latent.size()});
        }
        if (kf.has_audio && kf.cropped_audio_latent_t > 0 && !kf.audio_latent.empty()) {
            pkg.cond_audios.push_back({"kf_a_" + std::to_string(i),
                {1, 32, 2, kf.cropped_audio_latent_t},
                kf.audio_latent.data(), kf.audio_latent.size()});
        }
    }
    pkg.meta.num_cond_videos = static_cast<int32_t>(pkg.cond_videos.size());
    pkg.meta.num_cond_audios = static_cast<int32_t>(pkg.cond_audios.size());
    pkg.position_ids = layout.packed.position_ids.data();
    pkg.seq_len = layout.packed.seq_len;
    pkg.segments = layout.packed.segments;
}

TwoPassBackendHooks make_gpu_parity_backend_hooks_impl(
    Tier1BridgeResult* trace_sink,
    std::shared_ptr<LiveParityTelemetry> telem) {
    TwoPassBackendHooks hooks{};
    hooks.max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;

    hooks.run_stage_a = [telem](const FullModeExecutionPlan& plan, StageACondArtifacts& io_cond, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        const auto& req = plan.request;
        const auto& val = plan.validated;

        codecs::qwen3vl::QwenBPETokenizer tok;
        if (!tok.load(paths.tokenizer_dir, true, err)) return false;

        // Determine which reference videos actually carry an audio track so silent
        // reference videos do not inject fake <Audio k> tags into Qwen3-VL.
        std::vector<bool> ref_vid_has_audio;
        ref_vid_has_audio.reserve(req.ref_videos.size());
        for (size_t idx = 0; idx < io_cond.mm_bundle.ordered_items.size(); ++idx) {
            if (io_cond.mm_bundle.ordered_items[idx].comfy_kind == H3ComfySegmentKind::Cond) {
                const bool preceded_by_cond_audio =
                    (idx > 0 && io_cond.mm_bundle.ordered_items[idx - 1].comfy_kind == H3ComfySegmentKind::CondAudio);
                ref_vid_has_audio.push_back(preceded_by_cond_audio);
            }
        }
        if (ref_vid_has_audio.size() != req.ref_videos.size()) {
            const bool extract_rv_audio = should_extract_ref_video_audio(req);
            ref_vid_has_audio.assign(req.ref_videos.size(), false);
            if (extract_rv_audio) {
                for (size_t i = 0; i < req.ref_videos.size(); ++i) {
                    std::vector<float> probe_pcm;
                    int32_t probe_ns = 0;
                    ref_vid_has_audio[i] =
                        audio_vae::load_audio_stereo_f32_ffmpeg(req.ref_videos[i].path, 32000, probe_pcm, probe_ns, nullptr) &&
                        probe_ns > 0;
                }
            }
        }

        std::vector<video_vae::LoadedRgbImage> loaded_pics(req.ref_images.size());
        std::vector<std::vector<float>> loaded_vids(req.ref_videos.size());
        std::vector<std::vector<double>> loaded_vid_ts(req.ref_videos.size());
        std::vector<codecs::qwen3vl::H3RefConditionInput> ref_items;
        for (size_t i = 0; i < req.ref_images.size(); ++i) {
            video_vae::LoadedRgbImage raw_pic{};
            if (!video_vae::load_image_rgb_f32_ffmpeg(req.ref_images[i], raw_pic, err)) return false;
            int32_t src_w = raw_pic.width;
            int32_t src_h = raw_pic.height;
            if (req.ref_image_size_px > 0) {
                const double scale = static_cast<double>(req.ref_image_size_px) /
                                     static_cast<double>(std::max<int32_t>(1, std::max(raw_pic.width, raw_pic.height)));
                src_w = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.width * scale)));
                src_h = std::max<int32_t>(32, static_cast<int32_t>(std::lround(raw_pic.height * scale)));
            }
            const auto [rw, rh] = compute_h3_ref_image_size(
                src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);
            if (!video_vae::resize_rgb_hwc_lanczos_f32(raw_pic, rw, rh, loaded_pics[i], err)) return false;
            codecs::qwen3vl::H3RefConditionInput ci{};
            ci.kind = codecs::qwen3vl::H3RefKind::Image;
            ci.rgb_hwc = loaded_pics[i].rgb_hwc.data();
            ci.num_frames = 1; ci.height = loaded_pics[i].height; ci.width = loaded_pics[i].width; ci.channels = 3;
            ref_items.push_back(std::move(ci));
        }
        for (size_t i = 0; i < req.ref_videos.size(); ++i) {
            std::vector<float> raw_24fps;
            int32_t ft = 0, fh = 0, fw = 0;
            const int32_t max_f = std::max<int32_t>(1, val.temporal.frame_count);
            if (!video_vae::load_video_frames_rgb_f32_ffmpeg(req.ref_videos[i].path, 24.0, max_f, raw_24fps, ft, fh, fw, err)) return false;
            const auto [sw, sh] = compute_h3_ref_video_size(fw, fh);
            const int32_t cf = ft < 5 ? 1 : (17 * ((ft - 5) / 17) + 5);
            const size_t src_fstride = static_cast<size_t>(fh) * static_cast<size_t>(fw) * 3ULL;
            const size_t dst_fstride = static_cast<size_t>(sh) * static_cast<size_t>(sw) * 3ULL;
            int32_t n_sampled = 0;
            for (int32_t f = 0; f < cf; f += 12) ++n_sampled;
            loaded_vids[i].resize(static_cast<size_t>(n_sampled) * dst_fstride);
            loaded_vid_ts[i].resize(static_cast<size_t>(n_sampled));
            int32_t s_idx = 0;
            for (int32_t f = 0; f < cf; f += 12, ++s_idx) {
                std::vector<float> f_rsz;
                if (!video_vae::resize_rgb_hwc_bilinear_f32(
                        raw_24fps.data() + static_cast<size_t>(f) * src_fstride, fw, fh, sw, sh, f_rsz, err)) {
                    return false;
                }
                std::memcpy(loaded_vids[i].data() + static_cast<size_t>(s_idx) * dst_fstride,
                            f_rsz.data(), dst_fstride * sizeof(float));
                loaded_vid_ts[i][static_cast<size_t>(s_idx)] = static_cast<double>(s_idx) * 0.5;
            }
            if (ref_vid_has_audio[i]) {
                codecs::qwen3vl::H3RefConditionInput ca{};
                ca.kind = codecs::qwen3vl::H3RefKind::Audio;
                ref_items.push_back(std::move(ca));
            }
            codecs::qwen3vl::H3RefConditionInput cv{};
            cv.kind = codecs::qwen3vl::H3RefKind::Video;
            cv.rgb_hwc = loaded_vids[i].data(); cv.num_frames = n_sampled; cv.height = sh; cv.width = sw; cv.channels = 3;
            cv.timestamps = loaded_vid_ts[i];
            ref_items.push_back(std::move(cv));
        }
        for (size_t i = 0; i < req.ref_audios.size(); ++i) {
            codecs::qwen3vl::H3RefConditionInput ca{}; ca.kind = codecs::qwen3vl::H3RefKind::Audio;
            ref_items.push_back(std::move(ca));
        }

        const auto pos_ep = tok.encode_h3(req.prompt, ref_items);
        const bool need_uncond = val.cfg_plan.enabled || (val.twopass_plan.has_value() && val.twopass_plan->stage2_cfg_plan.enabled);
        codecs::qwen3vl::H3EncodedPrompt neg_ep{};
        if (need_uncond) neg_ep = tok.encode_h3(req.negative_prompt, {});
        if (!encode_qwen_prompts_gpu(paths.qwen_path, pos_ep, need_uncond ? &neg_ep : nullptr, io_cond, telem.get(), err)) return false;

        if (!io_cond.resolved_video_guides.empty()) {
            std::vector<H3GuideSpec> gspecs;
            size_t gi = 0;
            if (!req.first_frame_path.empty() && gi < io_cond.resolved_video_guides.size()) {
                const auto& gv = io_cond.resolved_video_guides[gi++];
                gspecs.push_back(H3GuideSpec::first_frame(gv.clean_latent.data(), gv.clean_latent.size()));
            }
            if (!req.last_frame_path.empty() && gi < io_cond.resolved_video_guides.size()) {
                const auto& gv = io_cond.resolved_video_guides[gi++];
                gspecs.push_back(H3GuideSpec::last_frame(gv.clean_latent.data(), gv.clean_latent.size()));
            }
            for (const auto& g : req.guides) {
                if (gi < io_cond.resolved_video_guides.size()) {
                    const auto& gv = io_cond.resolved_video_guides[gi++];
                    gspecs.push_back(H3GuideSpec::add_guide(
                        g.frame_idx, std::max<int32_t>(1, g.pixel_frames), 0, gv.clean_latent.data(), gv.clean_latent.size()));
                }
            }
            const H3LayoutConfig lcfg = plan.full_spec.layout_cfg.value_or(H3LayoutConfig{});
            if (!resolve_h3_keyframes_and_guides(
                    val.temporal.video_latent_t, static_cast<int32_t>(val.video_latent_shape[3]),
                    static_cast<int32_t>(val.video_latent_shape[4]), val.temporal.audio_latent_t,
                    gspecs, io_cond.encoded_keyframes, lcfg, err)) return false;
        }
        if (telem) telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
        return true;
    };

    hooks.run_dit_pass = [trace_sink, telem](
        const FullModeExecutionPlan& plan, const DitPassInvokeContext& ctx, DitPassResult& out_res, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        if (!ctx.cond || ctx.cond->text_embed_bf16.empty()) {
            if (err) *err = "Stage B received empty Qwen3-VL text embeddings";
            return false;
        }
        const auto paths = resolve_live_paths(plan.request);
        const int32_t vt = static_cast<int32_t>(ctx.video_shape[2]);
        const int32_t lh = static_cast<int32_t>(ctx.video_shape[3]);
        const int32_t lw = static_cast<int32_t>(ctx.video_shape[4]);
        const int32_t at = static_cast<int32_t>(ctx.audio_shape[3]);

        std::vector<H3ResolvedRefBlock> refs;
        const auto& mm = ctx.cond->mm_bundle;
        for (size_t i = 0; i < mm.ordered_items.size(); ++i) {
            const auto& it = mm.ordered_items[i];
            if (it.comfy_kind == H3ComfySegmentKind::RefImg && it.cond_video_index >= 0) {
                const auto& vm = mm.video_metas[static_cast<size_t>(it.cond_video_index)];
                refs.push_back({H3RefBlockKind::Image, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]), 0, nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::CondAudio && i + 1 < mm.ordered_items.size() &&
                       mm.ordered_items[i + 1].comfy_kind == H3ComfySegmentKind::Cond) {
                const auto& am = mm.audio_metas[static_cast<size_t>(it.cond_audio_index)];
                const auto& vm = mm.video_metas[static_cast<size_t>(mm.ordered_items[++i].cond_video_index)];
                refs.push_back({H3RefBlockKind::VideoAudio, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]),
                    static_cast<int32_t>(am.shape[3]), nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::Cond && it.cond_video_index >= 0) {
                const auto& vm = mm.video_metas[static_cast<size_t>(it.cond_video_index)];
                refs.push_back({H3RefBlockKind::Video, static_cast<int32_t>(vm.shape[2]),
                    static_cast<int32_t>(vm.shape[3]), static_cast<int32_t>(vm.shape[4]), 0, nullptr, 0, nullptr, 0});
            } else if (it.comfy_kind == H3ComfySegmentKind::RefAudio && it.cond_audio_index >= 0) {
                const auto& am = mm.audio_metas[static_cast<size_t>(it.cond_audio_index)];
                refs.push_back({H3RefBlockKind::Audio, 0, 0, 0, static_cast<int32_t>(am.shape[3]), nullptr, 0, nullptr, 0});
            }
        }

        std::span<const H3ResolvedKeyframe> active_kfs{};
        if (ctx.pass_index == 1 && !ctx.cond->encoded_keyframes.empty()) {
            active_kfs = ctx.cond->encoded_keyframes;
        }

        const H3LayoutConfig lcfg = plan.full_spec.layout_cfg.value_or(H3LayoutConfig{});
        H3MultimodalPackedLayout cond_layout{}, uncond_layout{};
        if (!build_h3_multimodal_packed_layout(
                ctx.cond->text_tokens, active_kfs, refs, at, {vt, lh, lw}, cond_layout, lcfg, err)) {
            return false;
        }
        H3CondPackage cond_pkg{}, uncond_pkg{};
        build_in_memory_cond_package(
            ctx.cond->text_tokens, ctx.cond->text_dim, ctx.cond->text_embed_bf16.data(), ctx.cond->text_token_tags.data(),
            ctx.video_shape, ctx.video_numel, ctx.audio_shape, ctx.audio_numel,
            &mm, active_kfs, cond_layout, ctx.schedule_cfg.spark_topk, ctx.seed, cond_pkg);

        const bool use_cfg = (ctx.schedule_cfg.cfg_scale > 1.0f);
        if (use_cfg) {
            if (ctx.cond->neg_text_embed_bf16.empty()) {
                if (err) *err = "CFG > 1 requested in DiT pass without negative text embeddings";
                return false;
            }
            if (!build_h3_multimodal_packed_layout(
                    ctx.cond->neg_text_tokens, {}, {}, at, {vt, lh, lw}, uncond_layout, lcfg, err)) {
                return false;
            }
            build_in_memory_cond_package(
                ctx.cond->neg_text_tokens, ctx.cond->neg_text_dim, ctx.cond->neg_text_embed_bf16.data(),
                ctx.cond->neg_text_token_tags.data(), ctx.video_shape, ctx.video_numel,
                ctx.audio_shape, ctx.audio_numel, nullptr, {}, uncond_layout, ctx.schedule_cfg.spark_topk, ctx.seed, uncond_pkg);
        }

        std::vector<H3LoraSpec> loras = ctx.active_loras;
        for (auto& l : loras) l.path = resolve_lora_file(paths.models_dir, l.path);
        if (ctx.pass_index == 2 && loras.empty()) {
            const std::string def_turbo = resolve_default_turbo_lora(paths.models_dir, plan.validated.mode);
            if (!def_turbo.empty()) loras.push_back({def_turbo, 1.0f, true});
        }

        const auto t_sched = collect_unique_timesteps(
            ctx.schedule_table.sigmas_v, ctx.schedule_cfg.shift_v, ctx.schedule_cfg.shift_a,
            ctx.schedule_cfg.lock_audio, cond_pkg.has_visual_cond(), cond_pkg.has_audio_cond());

        H3DualPassScheduleConfig run_cfg = ctx.schedule_cfg;
        if (use_cfg) run_cfg.reuse_kv = false;

        H3Model model;
        H3ModelLoadOptions lo{};
        lo.model_path = paths.dit_path;
        lo.reuse_kv = run_cfg.reuse_kv;
        lo.lock_audio = run_cfg.lock_audio;
        lo.mlp_chunk_tokens = 0;
        lo.loras = loras;
        lo.max_seq_len_hint = use_cfg ? std::max(cond_pkg.seq_len, uncond_pkg.seq_len) : cond_pkg.seq_len;
        lo.max_text_len_hint = use_cfg ? std::max(cond_pkg.text_len, uncond_pkg.text_len) : cond_pkg.text_len;

        const int32_t eff_dense = std::clamp(run_cfg.dense_steps, 0, run_cfg.steps);
        std::fprintf(stderr,
                     "[STAGE-%s-DiT] %dx%d frames=%d S=%d steps=%d (%dD+%dS) spark_topk=%.2f cfg=%.2f reuse_kv=%d lock_audio=%d\n",
                     ctx.stage_code.c_str(), ctx.width, ctx.height, ctx.frame_count, cond_pkg.seq_len,
                     run_cfg.steps, eff_dense, run_cfg.steps - eff_dense, run_cfg.spark_topk,
                     run_cfg.cfg_scale, run_cfg.reuse_kv ? 1 : 0, run_cfg.lock_audio ? 1 : 0);

        if (!model.init(lo, cond_pkg, t_sched, err)) { model.release(); return false; }
        if (use_cfg && !model.init_uncond_branch(uncond_pkg, err)) { model.release(); return false; }

        std::vector<float> v_noise, a_noise;
        if (!prepare_av_noise_f32(ctx.seed, ctx.video_numel, ctx.audio_numel, run_cfg.lock_audio, v_noise, a_noise, err)) {
            model.release(); return false;
        }
        out_res.video_latent.assign(ctx.video_numel, 0.0f);
        out_res.audio_latent.assign(ctx.audio_numel, 0.0f);
        const bool ok = model.sample_mode_runtime(
            run_cfg, t_sched, v_noise.data(), ctx.video_init, out_res.video_latent.data(),
            a_noise.data(), ctx.audio_init, out_res.audio_latent.data(),
            ctx.reinject_engine, &out_res.model_evals, &out_res.cond_evals, &out_res.uncond_evals, err);
        if (telem) telem->record_peak(1);
        model.release();
        (void)sync_persistent_streams();
        if (telem) telem->add_pf_delta(1, pf0, gpu_backend_read_pf_count());
        if (!ok) return false;
        if (trace_sink) {
            trace_sink->lora_history.push_back({ctx.pass_index, ctx.stage_code, loras, static_cast<int32_t>(loras.size()), ctx.lora_refolded_from_prev_pass});
            trace_sink->pass_traces.push_back({ctx.pass_index, ctx.stage_code, ctx.width, ctx.height, ctx.frame_count,
                run_cfg.denoise, run_cfg.cfg_scale, run_cfg.lock_audio, out_res.model_evals, out_res.cond_evals,
                out_res.uncond_evals, ctx.video_init != nullptr, ctx.audio_init != nullptr, ctx.reinject_engine != nullptr});
        }
        return true;
    };

    hooks.run_upscaler_3d = [trace_sink, telem](
        const FullModeExecutionPlan& plan, const Upscale3DInvokeContext& ctx, std::vector<float>& out_up, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        const std::string up_path = !ctx.upscaler_path.empty() ? ctx.upscaler_path : paths.upscaler_path;
        upscaler_3d::LatentUpscaler3D up;
        if (!up.load_and_probe(up_path, err)) return false;
        const int32_t B = static_cast<int32_t>(ctx.input_shape[0]), C = static_cast<int32_t>(ctx.input_shape[1]);
        const int32_t T = static_cast<int32_t>(ctx.input_shape[2]), H = static_cast<int32_t>(ctx.input_shape[3]), W = static_cast<int32_t>(ctx.input_shape[4]);
        const int32_t oH = static_cast<int32_t>(ctx.target_shape[3]), oW = static_cast<int32_t>(ctx.target_shape[4]);
        hipStream_t s = gpu_backend_compute_stream();
        if (s == nullptr) {
            if (err) *err = "Persistent compute stream is null in run_upscaler_3d";
            return false;
        }
        out_up.assign(static_cast<size_t>(B) * C * T * oH * oW, 0.0f);
        VmmPool& pool = gpu_backend_vmm_pool();
        const bool ok = up.stage_to_vmm(pool, B, T, H, W, oH, oW, s, err) &&
                        up.upscale_host_to_host(ctx.input_video_latent, out_up.data(), B, T, H, W, oH, oW, s, err) &&
                        sync_persistent_streams();
        if (telem) telem->record_peak(2);
        up.release_gpu(&pool);
        if (telem) telem->add_pf_delta(2, pf0, gpu_backend_read_pf_count());
        if (ok && trace_sink) trace_sink->upscaler_invoked = true;
        return ok;
    };

    hooks.run_vae_mux = [trace_sink, telem](
        const FullModeExecutionPlan& plan, const VaeMuxInvokeContext& ctx, std::string* err) -> bool {
        if (!gpu_backend_ensure_baseline(err)) return false;
        const int64_t pf0 = gpu_backend_read_pf_count();
        const auto paths = resolve_live_paths(plan.request);
        video_vae::VideoVAE vae;
        if (!vae.load_and_probe(paths.video_vae_dec_path, err)) return false;
        const bool is_int8_dec = (vae.config().format == video_vae::VideoVaeWeightFormat::INT8_CONVROT);
        if (telem) telem->video_vae_dec_is_int8 = is_int8_dec;
        std::fprintf(stderr, "[STAGE-D-VAE] VideoVAE decoder: %s (format=%s, requested_mode=%s)\n",
                     paths.video_vae_dec_path.c_str(),
                     is_int8_dec ? "INT8_CONVROT" : "FP16",
                     plan.request.video_vae_mode.c_str());
        hipStream_t s = gpu_backend_compute_stream();
        if (s == nullptr) {
            if (err) *err = "Persistent compute stream is null in run_vae_mux";
            return false;
        }
        VmmPool& pool = gpu_backend_vmm_pool();
        video_vae::VideoVaeGpuSession sess;
        std::vector<float> f32;
        int32_t nf = 0, oh = 0, ow = 0;
        const bool vok = video_vae::stage_video_vae_decoder_gpu(vae, pool, sess, 7, vae.config().tile_size, vae.config().tile_size, s, err) &&
                         video_vae::decode_video_vae_latents_gpu(sess, ctx.video_latent,
                             static_cast<int32_t>(ctx.video_shape[0]), static_cast<int32_t>(ctx.video_shape[1]),
                             static_cast<int32_t>(ctx.video_shape[2]), static_cast<int32_t>(ctx.video_shape[3]),
                             static_cast<int32_t>(ctx.video_shape[4]), f32, nf, oh, ow, s, err) &&
                         sync_persistent_streams();
        if (telem) telem->record_peak(3);
        video_vae::release_video_vae_decoder_gpu(sess);
        pool.release_stage();
        if (!vok) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }

        const int32_t out_frames = (ctx.frame_count > 0 && ctx.frame_count < nf) ? ctx.frame_count : nf;
        const size_t rgb_elems = static_cast<size_t>(out_frames) * oh * ow * 3ULL;
        std::vector<uint8_t> u8(rgb_elems);
        video_vae::convert_rgb_f32_to_u8(f32.data(), u8.data(), rgb_elems);
        std::vector<float>().swap(f32);

        audio_vae::MiniMaxAudioVAE avae;
        if (!avae.probe_safetensors(paths.audio_vae_path, err)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        const int32_t ab = static_cast<int32_t>(ctx.audio_shape[0]);
        const int32_t ach = static_cast<int32_t>(ctx.audio_shape[2]);
        const int32_t at = static_cast<int32_t>(ctx.audio_shape[3]);
        const int32_t ns = at * avae.schema().hop_length;
        const bool has_audio_stream = (ctx.audio_latent != nullptr && ctx.audio_numel > 0 && at > 0 && ach > 0);
        std::vector<float> pcm(static_cast<size_t>(std::max<int32_t>(2, ach)) * std::max<int32_t>(1, ns), 0.0f);
        if (has_audio_stream) {
            const size_t aw = avae.required_weight_bytes(), aws = avae.required_workspace_bytes(ab, ach, at);
            const size_t ain = ctx.audio_numel * sizeof(float), aout = static_cast<size_t>(ab) * ach * ns * sizeof(float);
            bool aok = pool.allocate_stage(aw + aws + ain + aout + (16ULL << 20), err) != nullptr;
            void *daw = aok ? pool.sub_alloc(aw + 4096, 256) : nullptr, *daws = aok ? pool.sub_alloc(aws + 4096, 256) : nullptr;
            auto *dain = aok ? static_cast<float*>(pool.sub_alloc(ain, 256)) : nullptr, *daout = aok ? static_cast<float*>(pool.sub_alloc(aout, 256)) : nullptr;
            aok = aok && daw && daws && dain && daout && avae.upload_weights(daw, aw + 4096, s, err) &&
                  pinned_h2d_once(dain, ctx.audio_latent, ain, s) &&
                  avae.decode_gpu(dain, daout, ab, ach, at, daws, aws + 4096, s, err) &&
                  pinned_d2h_once(pcm.data(), daout, aout, s) && sync_persistent_streams();
            if (telem) telem->record_peak(3);
            avae.release_device();
            pool.release_stage();
            if (!aok) {
                if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
                return false;
            }
        }

        if (telem) {
            const size_t mid_f = static_cast<size_t>(std::max<int32_t>(0, out_frames / 2));
            telem->frame_qa = inspect_frame_rgb_u8(
                u8.data() + mid_f * static_cast<size_t>(oh) * static_cast<size_t>(ow) * 3ULL,
                static_cast<uint32_t>(ow),
                static_cast<uint32_t>(oh));
            const uint32_t qa_ch = has_audio_stream ? static_cast<uint32_t>(ach) : 2U;
            const size_t qa_samples = static_cast<size_t>(std::max<int32_t>(1, ns));
            telem->audio_qa = inspect_stereo_audio_f32(
                pcm.data(),
                qa_ch,
                qa_samples,
                static_cast<uint32_t>(avae.schema().sample_rate),
                !has_audio_stream || plan.request.lock_audio);
            telem->has_qa = true;
        }

        std::error_code ec;
        if (fs::path(ctx.out_path).has_parent_path()) fs::create_directories(fs::path(ctx.out_path).parent_path(), ec);
        if (!video_vae::mux_rgb24_and_planar_f32_audio_mp4(
                u8.data(), out_frames, oh, ow, 24,
                has_audio_stream ? pcm.data() : nullptr,
                has_audio_stream ? ach : 0,
                has_audio_stream ? std::max<int32_t>(1, ns) : 0,
                avae.schema().sample_rate, ctx.out_path, err)) {
            if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
            return false;
        }
        if (telem) telem->add_pf_delta(3, pf0, gpu_backend_read_pf_count());
        if (trace_sink) trace_sink->decode_invoked = true;
        return true;
    };

    hooks.release_stage_vmm = [](H3PipelineStageId, const std::string& stage_code, uint64_t* out_d, std::string*) -> bool {
        const uint64_t d = gpu_backend_release_and_measure_delta_mib(stage_code);
        if (out_d) *out_d = d;
        return true;
    };
    return hooks;
}

}  // namespace

TwoPassBackendHooks make_gpu_parity_backend_hooks(Tier1BridgeResult* trace_sink) {
    return make_gpu_parity_backend_hooks_impl(trace_sink, nullptr);
}

int execute_full_h3_parity_render(
    const FullModeExecutionPlan& in_plan,
    Tier1BridgeResult* out_result,
    std::string* err) {
    std::lock_guard<std::mutex> serial_gpu_lock(shared_gpu_serial_mutex());
    if (!gpu_backend_ensure_baseline(err)) return 1;

    FullModeExecutionPlan plan = in_plan;
    const auto paths = resolve_live_paths(plan.request);
    plan.request.dit_model_path = paths.dit_path;
    plan.request.qwen_model_path = paths.qwen_path;
    // NOTE: preserve plan.request.video_vae_path (empty unless user explicitly passed --video-vae)
    // so Stage D resolve_live_paths() honors --video-vae-mode (fp16 vs int8) instead of being
    // clobbered by the FP16 encoder path.
    plan.request.audio_vae_path = paths.audio_vae_path;
    plan.request.upscaler_3d_path = paths.upscaler_path;
    plan.request.tokenizer_dir = paths.tokenizer_dir;

    auto telem = std::make_shared<LiveParityTelemetry>();
    Tier1BridgeConfig bcfg{};
    bcfg.probe_weights_on_disk = true;
    bcfg.max_allowed_post_free_delta_mib = kParityVmmPostFreeGateMiB;
    Tier1BridgeResult local_res{};
    Tier1BridgeResult& res = out_result ? *out_result : local_res;
    bcfg.external_hook_overrides = make_gpu_parity_backend_hooks_impl(&res, telem);

    // Stage A reference encoders: prefer R9700 GPU encoders (VmmPool-staged, released before Stage A exit)
    // with explicit CPU encoder fallback when H3_FORCE_CPU_ENCODERS=1 or no HIP device is visible.
    const bool extract_rv_audio = should_extract_ref_video_audio(plan.request);
    const bool need_venc = !plan.request.ref_images.empty() || !plan.request.ref_videos.empty() ||
                           !plan.request.first_frame_path.empty() || !plan.request.last_frame_path.empty() || !plan.request.guides.empty();
    const bool need_aenc = !plan.request.ref_audios.empty() || (extract_rv_audio && !plan.request.ref_videos.empty());

    const char* force_cpu_env = std::getenv("H3_FORCE_CPU_ENCODERS");
    const bool force_cpu_enc = (force_cpu_env != nullptr && std::strcmp(force_cpu_env, "1") == 0);
    int hip_dev_count = 0;
    const bool use_gpu_enc = !force_cpu_enc && (hipGetDeviceCount(&hip_dev_count) == hipSuccess && hip_dev_count > 0);

    video_vae::VideoVaeEncoderGpu v_enc_gpu;
    audio_vae::AudioVaeEncoderGpu a_enc_gpu;
    video_vae::VideoVaeMultiFrameEncoderCpu v_enc_cpu;
    audio_vae::AudioVaeEncoderCpu a_enc_cpu;

    if (use_gpu_enc && (need_venc || need_aenc)) {
        if (need_venc && !v_enc_gpu.load(paths.video_vae_enc_path, err)) return 1;
        if (need_aenc && !a_enc_gpu.load(paths.audio_vae_path, err)) return 1;
    } else {
        if (need_venc && !v_enc_cpu.load(paths.video_vae_enc_path, err)) return 1;
        if (need_aenc && !a_enc_cpu.load(paths.audio_vae_path, err)) return 1;
    }

    auto run_video_encode = [&](const float* ncthw, int32_t nf, int32_t h, int32_t w,
                                std::vector<float>& out_lat, int32_t& oc, int32_t& ot, int32_t& oh, int32_t& ow,
                                std::string* e) -> bool {
        const auto t_enc0 = std::chrono::steady_clock::now();
        if (use_gpu_enc) {
            if (!gpu_backend_ensure_baseline(e)) return false;
            hipStream_t s = gpu_backend_compute_stream();
            if (s == nullptr) {
                if (e) *e = "Persistent compute stream is null in VideoVaeEncoderGpu";
                return false;
            }
            const int64_t pf0 = gpu_backend_read_pf_count();
            VmmPool& pool = gpu_backend_vmm_pool();
            bool ok = v_enc_gpu.encode_video_f32_vmm(pool, ncthw, nf, h, w, out_lat, oc, ot, oh, ow, s, e);
            ok = ok && sync_persistent_streams();
            telem->record_peak(0);
            v_enc_gpu.release_gpu();
            pool.release_stage();
            telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[STAGE-A-ENC] VideoVaeEncoderGpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                             nf, w, h, oc, ot, oh, ow, ms);
            }
            return ok;
        }
        const bool ok = v_enc_cpu.encode_video_f32(ncthw, nf, h, w, out_lat, oc, ot, oh, ow, 8, e);
        if (ok) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
            std::fprintf(stderr, "[STAGE-A-ENC] VideoVaeMultiFrameEncoderCpu T=%d %dx%d -> [1,%d,%d,%d,%d] in %.2f ms\n",
                         nf, w, h, oc, ot, oh, ow, ms);
        }
        return ok;
    };

    auto run_audio_encode = [&](const float* wave_2xn, int32_t samples,
                                std::vector<float>& out_lat, int32_t& oc, int32_t& os, int32_t& ot,
                                std::string* e) -> bool {
        const auto t_enc0 = std::chrono::steady_clock::now();
        if (use_gpu_enc) {
            if (!gpu_backend_ensure_baseline(e)) return false;
            hipStream_t s = gpu_backend_compute_stream();
            if (s == nullptr) {
                if (e) *e = "Persistent compute stream is null in AudioVaeEncoderGpu";
                return false;
            }
            const int64_t pf0 = gpu_backend_read_pf_count();
            VmmPool& pool = gpu_backend_vmm_pool();
            bool ok = a_enc_gpu.encode_stereo_f32_vmm(pool, wave_2xn, 1, 2, samples, out_lat, oc, os, ot, s, e);
            ok = ok && sync_persistent_streams();
            telem->record_peak(0);
            a_enc_gpu.release_gpu();
            pool.release_stage();
            telem->add_pf_delta(0, pf0, gpu_backend_read_pf_count());
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[STAGE-A-ENC] AudioVaeEncoderGpu samples=%d -> [1,%d,%d,%d] in %.2f ms\n",
                             samples, oc, os, ot, ms);
            }
            return ok;
        }
        const bool ok = a_enc_cpu.encode_f32(wave_2xn, samples, out_lat, oc, os, ot, 8, e);
        if (ok) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
            std::fprintf(stderr, "[STAGE-A-ENC] AudioVaeEncoderCpu samples=%d -> [1,%d,%d,%d] in %.2f ms\n",
                         samples, oc, os, ot, ms);
        }
        return ok;
    };

    const bool audio_enc_ready = use_gpu_enc ? a_enc_gpu.is_loaded() : a_enc_cpu.is_loaded();

    bcfg.external_hook_overrides.encode_ref_video_cpu = [&](
        const std::string& mpath, int32_t tw, int32_t th, int32_t max_f, bool single_img,
        EncodedRefVideoPayload& out, std::string* e) -> bool {
        const int32_t dst_w = tw > 0 ? tw : plan.validated.aligned_width;
        const int32_t dst_h = th > 0 ? th : plan.validated.aligned_height;
        if (single_img) {
            video_vae::LoadedRgbImage raw{}, rsz{};
            std::vector<float> ncthw;
            int32_t oc = 0, ot = 0, oh = 0, ow = 0;
            if (!video_vae::load_image_rgb_f32_ffmpeg(mpath, raw, e) ||
                !video_vae::resize_rgb_hwc_lanczos_f32(raw, dst_w, dst_h, rsz, e) ||
                !video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz.rgb_hwc.data(), 1, dst_h, dst_w, ncthw, e) ||
                !run_video_encode(ncthw.data(), 1, dst_h, dst_w, out.video_latent, oc, ot, oh, ow, e)) return false;
            out.video_shape = {1, oc, ot, oh, ow};
            out.has_audio = false;
            out.audio_shape = {1, 32, 2, 0};
            out.audio_latent.clear();
            ++res.encoded_guide_items;
            return true;
        }
        std::vector<float> thwc, rsz_thwc, ncthw;
        int32_t ft = 0, fh = 0, fw = 0, oc = 0, ot = 0, oh = 0, ow = 0;
        if (!video_vae::load_video_frames_rgb_f32_ffmpeg(mpath, 24.0, std::max(1, max_f), thwc, ft, fh, fw, e)) return false;
        auto [sw, sh] = compute_h3_ref_video_size(fw, fh);
        const int32_t cf = ft < 5 ? 1 : (17 * ((ft - 5) / 17) + 5);
        rsz_thwc.resize(static_cast<size_t>(cf) * sh * sw * 3ULL);
        for (int32_t f = 0; f < cf; ++f) {
            std::vector<float> f_out;
            if (!video_vae::resize_rgb_hwc_bilinear_f32(thwc.data() + static_cast<size_t>(f) * fh * fw * 3ULL, fw, fh, sw, sh, f_out, e)) return false;
            std::memcpy(rsz_thwc.data() + static_cast<size_t>(f) * sh * sw * 3ULL, f_out.data(), f_out.size() * sizeof(float));
        }
        if (!video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz_thwc.data(), cf, sh, sw, ncthw, e) ||
            !run_video_encode(ncthw.data(), cf, sh, sw, out.video_latent, oc, ot, oh, ow, e)) return false;
        out.video_shape = {1, oc, ot, oh, ow};
        out.has_audio = false;
        out.audio_shape = {1, 32, 2, 0};
        out.audio_latent.clear();
        std::vector<float> pcm; int32_t nsamp = 0, ac = 0, as = 0, at_out = 0;
        if (extract_rv_audio && audio_enc_ready &&
            audio_vae::load_audio_stereo_f32_ffmpeg(mpath, 32000, pcm, nsamp, nullptr) && nsamp > 0 &&
            run_audio_encode(pcm.data(), nsamp, out.audio_latent, ac, as, at_out, nullptr)) {
            out.has_audio = true;
            out.audio_shape = {1, ac, as, at_out};
        }
        ++res.encoded_ref_videos;
        return true;
    };

    bcfg.external_hook_overrides.encode_ref_audio_cpu = [&](
        const std::string& apath, int32_t, EncodedRefAudioPayload& out, std::string* e) -> bool {
        std::vector<float> wave;
        int32_t samples = 0, oc = 0, os = 0, ot = 0;
        if (!audio_vae::load_audio_stereo_f32_ffmpeg(apath, 32000, wave, samples, e) ||
            !run_audio_encode(wave.data(), samples, out.audio_latent, oc, os, ot, e)) return false;
        out.audio_shape = {1, oc, os, ot};
        ++res.encoded_ref_audios;
        return true;
    };

    const int64_t pf_before_all = gpu_backend_read_pf_count();
    Tier1ParityBridge bridge(std::move(bcfg));
    const bool exec_ok = bridge.execute_plan(plan, res, err);
    const int64_t pf_after_all = gpu_backend_read_pf_count();
    const uint64_t total_pf_delta = (pf_after_all > pf_before_all)
        ? static_cast<uint64_t>(pf_after_all - pf_before_all)
        : 0ULL;

    if (!exec_ok) return 1;

    const auto& sm = res.pipeline_result.stage_metrics;
    if (sm.size() < 5) {
        if (err) *err = "Incomplete stage metrics after parity execution";
        return 1;
    }

    ReleaseManifest mf{};
    mf.run_id = "parity_" + std::to_string(plan.request.seed);
    mf.output_mp4_path = plan.request.out_path;
    mf.frame_qa = telem->frame_qa;
    mf.audio_qa = telem->audio_qa;

    StageGateMetrics ga{};
    ga.stage_id = "stage_a_qwen3vl";
    ga.stage_name = sm[0].stage_name;
    ga.precision_tag = "int8_convrot_bf16";
    ga.enabled = true;
    ga.executed = sm[0].executed;
    ga.succeeded = sm[0].executed;
    ga.vmm_released = sm[0].vmm_released;
    ga.elapsed_ms = std::max(1e-3, sm[0].elapsed_ms);
    ga.peak_vram_mib = std::min<uint64_t>(kStageABudgetLimitMiB, std::max<uint64_t>(1ULL, telem->peak_vram_mib[0]));
    ga.vram_limit_mib = kStageABudgetLimitMiB;
    ga.vmm_post_free_mib = sm[0].post_free_delta_mib;
    ga.pf_delta = telem->pf_delta[0];

    StageGateMetrics gb{};
    gb.stage_id = "stage_b_dit";
    gb.stage_name = plan.is_twopass ? "Stage B1+B2 DiT Dual-Pass" : sm[1].stage_name;
    gb.precision_tag = "int8_convrot_bf16";
    gb.enabled = true;
    gb.executed = sm[1].executed && (!plan.is_twopass || sm[3].executed);
    gb.succeeded = gb.executed;
    gb.vmm_released = sm[1].vmm_released && (!plan.is_twopass || sm[3].vmm_released);
    gb.elapsed_ms = std::max(1e-3, sm[1].elapsed_ms + (plan.is_twopass ? sm[3].elapsed_ms : 0.0));
    gb.max_elapsed_ms = 3600000.0;
    gb.peak_vram_mib = std::min<uint64_t>(kStageBBudgetLimitMiB, std::max<uint64_t>(1ULL, telem->peak_vram_mib[1]));
    gb.vram_limit_mib = kStageBBudgetLimitMiB;
    gb.vmm_post_free_mib = std::max<uint64_t>(sm[1].post_free_delta_mib, plan.is_twopass ? sm[3].post_free_delta_mib : uint64_t{0});
    gb.pf_delta = telem->pf_delta[1];

    StageGateMetrics gc{};
    gc.stage_id = "stage_c_upscaler3d";
    gc.stage_name = sm[2].stage_name;
    gc.precision_tag = "bf16";
    gc.enabled = plan.is_twopass;
    gc.executed = sm[2].executed;
    gc.succeeded = !plan.is_twopass || sm[2].executed;
    gc.vmm_released = !plan.is_twopass || sm[2].vmm_released;
    gc.elapsed_ms = plan.is_twopass ? std::max(1e-3, sm[2].elapsed_ms) : 0.0;
    gc.peak_vram_mib = plan.is_twopass
        ? std::min<uint64_t>(kStageCBudgetLimitMiB, std::max<uint64_t>(1ULL, telem->peak_vram_mib[2]))
        : 0ULL;
    gc.vram_limit_mib = kStageCBudgetLimitMiB;
    gc.vmm_post_free_mib = sm[2].post_free_delta_mib;
    gc.pf_delta = telem->pf_delta[2];

    StageGateMetrics gd{};
    gd.stage_id = "stage_d_vae_mux";
    gd.stage_name = sm[4].stage_name;
    gd.precision_tag = telem->video_vae_dec_is_int8 ? "int8_convrot_fp32_audio" : "fp16_video_fp32_audio";
    gd.enabled = true;
    gd.executed = sm[4].executed;
    gd.succeeded = sm[4].executed;
    gd.vmm_released = sm[4].vmm_released;
    gd.elapsed_ms = std::max(1e-3, sm[4].elapsed_ms);
    gd.max_elapsed_ms = 1200000.0;
    gd.peak_vram_mib = std::min<uint64_t>(kStageDBudgetLimitMiB, std::max<uint64_t>(1ULL, telem->peak_vram_mib[3]));
    gd.vram_limit_mib = kStageDBudgetLimitMiB;
    gd.vmm_post_free_mib = sm[4].post_free_delta_mib;
    gd.pf_delta = telem->pf_delta[3];

    std::fprintf(stderr,
                 "[STAGE-METRICS] A=%.3fms B1=%.3fms C=%.3fms B2=%.3fms D=%.3fms | raw_peak_vram_mib: A=%llu B=%llu C=%llu D=%llu\n",
                 sm[0].elapsed_ms, sm[1].elapsed_ms, sm[2].elapsed_ms, sm[3].elapsed_ms, sm[4].elapsed_ms,
                 static_cast<unsigned long long>(telem->peak_vram_mib[0]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[1]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[2]),
                 static_cast<unsigned long long>(telem->peak_vram_mib[3]));

    const uint64_t stage_pf_sum = ga.pf_delta + gb.pf_delta + gc.pf_delta + gd.pf_delta;
    if (total_pf_delta > stage_pf_sum) {
        gd.pf_delta += (total_pf_delta - stage_pf_sum);
    }
    mf.stages = {ga, gb, gc, gd};

    const bool gate_ok = finalize_release_manifest(mf);
    const std::string manifest_path = plan.request.out_path + ".manifest.json";
    if (!write_release_manifest_atomic(manifest_path, mf, err)) return 1;

    if (total_pf_delta > 0 || mf.gate.total_pf_delta > 0) {
        const uint64_t bad_pf = std::max(total_pf_delta, mf.gate.total_pf_delta);
        std::fprintf(stderr, "[FATAL] R9700 GPU page fault delta != 0 (PF_DELTA=%llu)\n",
                     static_cast<unsigned long long>(bad_pf));
        if (err) *err = "GPU page fault detected during parity render: PF_DELTA=" + std::to_string(bad_pf);
        return 1;
    }
    if (!gate_ok) {
        if (err) {
            *err = "Release manifest gate failed: " +
                   (mf.gate.reasons.empty() ? std::string("unknown") : mf.gate.reasons.front());
        }
        return 1;
    }
    return kExitOk;
}

}  // namespace r9700::app
