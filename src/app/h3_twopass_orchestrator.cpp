#include "app/h3_twopass_orchestrator.hpp"
#include "codecs/video_vae/ref_media_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>

namespace r9700::app {
namespace {

using namespace r9700::models::h3;

void set_err(std::string* err, std::string msg) {
    if (err != nullptr) *err = std::move(msg);
}

size_t numel_5d(const std::array<int64_t, 5>& s) {
    return static_cast<size_t>(std::max<int64_t>(0, s[0])) *
           static_cast<size_t>(std::max<int64_t>(0, s[1])) *
           static_cast<size_t>(std::max<int64_t>(0, s[2])) *
           static_cast<size_t>(std::max<int64_t>(0, s[3])) *
           static_cast<size_t>(std::max<int64_t>(0, s[4]));
}

size_t numel_4d(const std::array<int64_t, 4>& s) {
    return static_cast<size_t>(std::max<int64_t>(0, s[0])) *
           static_cast<size_t>(std::max<int64_t>(0, s[1])) *
           static_cast<size_t>(std::max<int64_t>(0, s[2])) *
           static_cast<size_t>(std::max<int64_t>(0, s[3]));
}

void fill_deterministic_noise(int64_t seed, uint64_t stream_tag, std::vector<float>& out, size_t n) {
    out.resize(n);
    std::mt19937_64 rng(static_cast<uint64_t>(seed) ^ (stream_tag * 0x9e3779b97f4a7c15ULL));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
}

int32_t map_pixel_frame_to_latent_idx(int32_t raw_pixel_idx, int32_t frame_count, int32_t video_latent_t) {
    int32_t p = raw_pixel_idx < 0 ? (frame_count + raw_pixel_idx) : raw_pixel_idx;
    p = std::clamp(p, 0, std::max<int32_t>(0, frame_count - 1));
    auto starts = latent_pixel_frame_starts(video_latent_t);
    int32_t best = 0;
    for (int32_t t = 0; t < static_cast<int32_t>(starts.size()); ++t) {
        if (starts[static_cast<size_t>(t)] <= p) best = t;
    }
    return std::clamp(best, 0, std::max<int32_t>(0, video_latent_t - 1));
}

void fit_audio_latent_length(const std::vector<float>& src, int32_t src_t, int32_t dst_t, std::vector<float>& dst) {
    dst.assign(static_cast<size_t>(32 * 2 * dst_t), 0.0f);
    int32_t copy_t = std::min(src_t, dst_t);
    if (copy_t <= 0 || src.size() < static_cast<size_t>(32 * 2 * src_t)) return;
    for (int32_t cs = 0; cs < 64; ++cs) {
        std::memcpy(dst.data() + static_cast<size_t>(cs * dst_t),
                    src.data() + static_cast<size_t>(cs * src_t),
                    static_cast<size_t>(copy_t) * sizeof(float));
    }
}

bool encode_video_media_helper(
    const std::string& path,
    int32_t tw,
    int32_t th,
    int32_t max_frames,
    bool single_img,
    const TwoPassBackendHooks& hooks,
    EncodedRefVideoPayload& out,
    std::string* err) {
    if (hooks.encode_ref_video_cpu) {
        return hooks.encode_ref_video_cpu(path, tw, th, max_frames, single_img, out, err);
    }
    if (hooks.cpu_video_encoder && hooks.cpu_video_encoder->is_loaded()) {
        std::vector<float> thwc, ncthw;
        int32_t ft = 0, fh = 0, fw = 0;
        if (!video_vae::load_video_frames_rgb_f32_ffmpeg(
                path, single_img ? 1.0 : 24.0, single_img ? 1 : max_frames, thwc, ft, fh, fw, err)) {
            return false;
        }
        if (!video_vae::pack_thwc_01_to_ncthw_neg1_1(thwc.data(), ft, fh, fw, ncthw, err)) return false;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        if (!hooks.cpu_video_encoder->encode_video_f32(ncthw.data(), ft, fh, fw, out.video_latent, oc, ot, oh, ow, 4, err)) {
            return false;
        }
        out.video_shape = {1, oc, ot, oh, ow};
        out.has_audio = false;
        return true;
    }
    int32_t vt = single_img ? 1 : temporal_shape(max_frames).video_latent_t;
    int32_t lh = std::max<int32_t>(1, th / 16), lw = std::max<int32_t>(1, tw / 16);
    out.video_shape = {1, 24, vt, lh, lw};
    fill_deterministic_noise(static_cast<int64_t>(std::hash<std::string>{}(path)), 0xA1u, out.video_latent, numel_5d(out.video_shape));
    out.has_audio = false;
    return true;
}

bool encode_audio_media_helper(
    const std::string& path,
    int32_t target_at,
    const TwoPassBackendHooks& hooks,
    EncodedRefAudioPayload& out,
    std::string* err) {
    if (hooks.encode_ref_audio_cpu) return hooks.encode_ref_audio_cpu(path, target_at, out, err);
    if (hooks.cpu_audio_encoder && hooks.cpu_audio_encoder->is_loaded()) {
        std::vector<float> pcm;
        int32_t n_samp = 0;
        if (!audio_vae::load_audio_stereo_f32_ffmpeg(path, 32000, pcm, n_samp, err)) return false;
        int32_t oc = 0, os = 0, ot = 0;
        if (!hooks.cpu_audio_encoder->encode_f32(pcm.data(), n_samp, out.audio_latent, oc, os, ot, 4, err)) return false;
        out.audio_shape = {1, oc, os, ot};
        return true;
    }
    int32_t at = std::max<int32_t>(1, target_at);
    out.audio_shape = {1, 32, 2, at};
    fill_deterministic_noise(static_cast<int64_t>(std::hash<std::string>{}(path)), 0xB2u, out.audio_latent, numel_4d(out.audio_shape));
    return true;
}

bool prepare_stage_a_multimodal_and_guides(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    StageACondArtifacts& cond,
    std::string* err) {
    const auto& req = plan.request;
    const auto& val = plan.validated;
    const int32_t vt = val.temporal.video_latent_t;
    const int32_t lh = static_cast<int32_t>(val.video_latent_shape[3]);
    const int32_t lw = static_cast<int32_t>(val.video_latent_shape[4]);
    const int32_t at = val.temporal.audio_latent_t;

    std::vector<std::pair<std::array<int64_t, 5>, std::vector<float>>> pic_latents;
    for (size_t i = 0; i < req.ref_images.size(); ++i) {
        int32_t src_w = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_width;
        int32_t src_h = req.ref_image_size_px > 0 ? req.ref_image_size_px : val.aligned_height;
        std::error_code fs_ec;
        if (std::filesystem::exists(req.ref_images[i], fs_ec)) {
            int32_t pw = 0, ph = 0;
            if (video_vae::probe_image_dimensions_ffprobe(req.ref_images[i], pw, ph, nullptr) && pw > 0 && ph > 0) {
                if (req.ref_image_size_px <= 0) {
                    src_w = pw;
                    src_h = ph;
                } else {
                    const double scale = static_cast<double>(req.ref_image_size_px) / static_cast<double>(std::max(pw, ph));
                    src_w = std::max<int32_t>(1, static_cast<int32_t>(std::llround(pw * scale)));
                    src_h = std::max<int32_t>(1, static_cast<int32_t>(std::llround(ph * scale)));
                }
            }
        }
        auto [rw, rh] = compute_h3_ref_image_size(
            src_w, src_h, val.aligned_width, val.aligned_height, req.ref_image_size_mode);
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(req.ref_images[i], rw, rh, 1, true, hooks, p, err)) return false;
        pic_latents.emplace_back(p.video_shape, std::move(p.video_latent));
    }
    std::vector<std::pair<std::pair<std::array<int64_t, 4>, std::vector<float>>,
                          std::pair<std::array<int64_t, 5>, std::vector<float>>>> av_latents;
    for (const auto& rv : req.ref_videos) {
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(rv.path, val.aligned_width, val.aligned_height, val.temporal.frame_count, false, hooks, p, err)) {
            return false;
        }
        if (!p.has_audio) {
            p.audio_shape = {1, 32, 2, 0};
            p.audio_latent.clear();
        }
        av_latents.push_back({{p.audio_shape, std::move(p.audio_latent)}, {p.video_shape, std::move(p.video_latent)}});
    }
    std::vector<std::pair<std::array<int64_t, 4>, std::vector<float>>> aud_latents;
    for (const auto& ra : req.ref_audios) {
        EncodedRefAudioPayload p{};
        if (!encode_audio_media_helper(ra.path, at, hooks, p, err)) return false;
        if (val.sample_cfg.lock_audio && cond.locked_ref_audio_latent.empty() && at > 0) {
            fit_audio_latent_length(p.audio_latent, static_cast<int32_t>(p.audio_shape[3]), at, cond.locked_ref_audio_latent);
            cond.locked_ref_audio_shape = {1, 32, 2, at};
        }
        aud_latents.emplace_back(p.audio_shape, std::move(p.audio_latent));
    }
    if (!pic_latents.empty() || !av_latents.empty() || !aud_latents.empty()) {
        if (!MultimodalCondPacker::pack_encoded_latents(pic_latents, av_latents, aud_latents, cond.mm_bundle, {1, 2, 2}, err)) {
            return false;
        }
    }

    auto add_vid_guide = [&](int32_t raw_frame_idx, const std::string& path, float strength) -> bool {
        EncodedRefVideoPayload p{};
        if (!encode_video_media_helper(path, val.aligned_width, val.aligned_height, 1, true, hooks, p, err)) return false;
        int32_t lat_idx = map_pixel_frame_to_latent_idx(raw_frame_idx, val.temporal.frame_count, vt);
        int32_t g_frames = static_cast<int32_t>(p.video_shape[2]);
        if (static_cast<int32_t>(p.video_shape[3]) != lh || static_cast<int32_t>(p.video_shape[4]) != lw) {
            set_err(err, "encoded guide latent spatial shape mismatch");
            return false;
        }
        cond.resolved_video_guides.push_back({lat_idx, g_frames, strength, std::move(p.video_latent)});
        return true;
    };
    if (!req.first_frame_path.empty() && !add_vid_guide(0, req.first_frame_path, 1.0f)) return false;
    if (!req.last_frame_path.empty() && !add_vid_guide(-1, req.last_frame_path, 1.0f)) return false;
    for (const auto& g : req.guides) {
        if (!add_vid_guide(g.frame_idx, g.media_path, g.strength)) return false;
    }
    cond.text_tokens = std::max<int32_t>(1, req.text_len);
    cond.neg_text_tokens = val.cfg_plan.enabled ? std::max<int32_t>(1, req.neg_text_len) : 0;
    return true;
}

struct StageVmmScopeGuard {
    size_t stage_idx;
    const TwoPassBackendHooks& hooks;
    TwoPassExecutionResult& res;

    ~StageVmmScopeGuard() {
        if (stage_idx >= res.stage_metrics.size()) return;
        auto& m = res.stage_metrics[stage_idx];
        if (!m.vmm_released) {
            uint64_t delta = 0;
            std::string ignore_err;
            if (hooks.release_stage_vmm) {
                (void)hooks.release_stage_vmm(m.stage_id, m.stage_code, &delta, &ignore_err);
            }
            m.vmm_released = true;
            m.post_free_delta_mib = delta;
            res.vmm_release_order.push_back(m.stage_code);
            res.max_post_free_delta_mib = std::max(res.max_post_free_delta_mib, delta);
        }
    }
};

} // namespace

bool run_cpu_euler_dit_pass(
    const DitPassInvokeContext& ctx,
    const models::h3::DualPassVelocityCallback& velocity_fn,
    DitPassResult& out_res,
    std::string* err) {
    if (!velocity_fn) {
        set_err(err, "velocity_fn is empty");
        return false;
    }
    std::vector<float> v_noise, a_noise;
    fill_deterministic_noise(ctx.seed, static_cast<uint64_t>(ctx.pass_index * 17 + 1), v_noise, ctx.video_numel);
    fill_deterministic_noise(ctx.seed, static_cast<uint64_t>(ctx.pass_index * 17 + 2), a_noise, ctx.audio_numel);
    out_res.video_latent.assign(ctx.video_numel, 0.0f);
    out_res.audio_latent.assign(ctx.audio_numel, 0.0f);
    out_res.cond_evals = 0;
    out_res.uncond_evals = 0;
    out_res.model_evals = 0;

    auto counted_fn = [&](const H3DualPassStepPlan& step, bool is_uncond, const float* vx, const float* ax,
                          float* out_vv, float* out_va, std::string* cb_err) -> bool {
        if (is_uncond) ++out_res.uncond_evals;
        else ++out_res.cond_evals;
        return velocity_fn(step, is_uncond, vx, ax, out_vv, out_va, cb_err);
    };
    return H3DualPassScheduler::run_euler_loop(
        ctx.schedule_cfg,
        v_noise.data(), ctx.video_init, out_res.video_latent.data(), ctx.video_numel,
        a_noise.data(), ctx.audio_init, out_res.audio_latent.data(), ctx.audio_numel,
        counted_fn, ctx.reinject_engine, &out_res.model_evals, err);
}

bool execute_parity_pipeline(
    const ParityCliRequest& request,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err) {
    FullModeExecutionPlan plan{};
    if (!build_full_mode_execution_plan(request, plan, err)) return false;
    return execute_parity_pipeline_plan(plan, hooks, out_result, err);
}

bool execute_parity_pipeline_plan(
    const FullModeExecutionPlan& plan,
    const TwoPassBackendHooks& hooks,
    TwoPassExecutionResult& out_result,
    std::string* err) {
    out_result = TwoPassExecutionResult{};
    out_result.plan = plan;
    out_result.is_twopass = plan.is_twopass;
    for (const auto& s : plan.stages) {
        out_result.stage_metrics.push_back({s.stage_id, s.stage_code, s.stage_name, false, false, 0, 0.0, 0});
    }
    if (!hooks.run_dit_pass) {
        set_err(err, "TwoPassBackendHooks::run_dit_pass is required");
        return false;
    }
    if (plan.is_twopass && !hooks.run_upscaler_3d) {
        set_err(err, "TwoPassBackendHooks::run_upscaler_3d is required for twopass");
        return false;
    }
    if (!hooks.run_vae_mux) {
        set_err(err, "TwoPassBackendHooks::run_vae_mux is required");
        return false;
    }

    auto finish_stage = [&](size_t idx, double elapsed_ms, int32_t evals) -> bool {
        auto& m = out_result.stage_metrics[idx];
        m.executed = true;
        m.elapsed_ms = elapsed_ms;
        m.model_evals = evals;
        out_result.stage_order.push_back(m.stage_code);
        uint64_t delta = 0;
        if (hooks.release_stage_vmm && !hooks.release_stage_vmm(m.stage_id, m.stage_code, &delta, err)) {
            m.vmm_released = true;
            m.post_free_delta_mib = delta;
            out_result.vmm_release_order.push_back(m.stage_code);
            out_result.max_post_free_delta_mib = std::max(out_result.max_post_free_delta_mib, delta);
            return false;
        }
        m.vmm_released = true;
        m.post_free_delta_mib = delta;
        out_result.vmm_release_order.push_back(m.stage_code);
        out_result.max_post_free_delta_mib = std::max(out_result.max_post_free_delta_mib, delta);
        if (delta > hooks.max_allowed_post_free_delta_mib) {
            set_err(err, "VMM post-free residual gate exceeded after stage " + m.stage_code +
                         ": delta=" + std::to_string(delta) + " MiB > " +
                         std::to_string(hooks.max_allowed_post_free_delta_mib));
            return false;
        }
        return true;
    };

    const auto& val = plan.validated;
    const size_t b1_v_numel = numel_5d(val.video_latent_shape);
    const size_t a_numel = numel_4d(val.audio_latent_shape);

    // Stage A: Condition & Reference Encoding
    {
        StageVmmScopeGuard vmm_guard{0, hooks, out_result};
        const auto t0 = std::chrono::steady_clock::now();
        if (!prepare_stage_a_multimodal_and_guides(plan, hooks, out_result.stage_a, err)) return false;
        if (hooks.run_stage_a && !hooks.run_stage_a(plan, out_result.stage_a, err)) return false;
        const double dt_a = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!finish_stage(0, dt_a, 0)) return false;
    }

    // Stage B1: Pass-1 DiT Sampling
    {
        StageVmmScopeGuard vmm_guard{1, hooks, out_result};
        const auto t0 = std::chrono::steady_clock::now();
        KeyframeReinjectEngine reinject_b1;
        bool use_reinject_b1 = false;
        if (!out_result.stage_a.resolved_video_guides.empty()) {
            if (!reinject_b1.configure_video(24, val.temporal.video_latent_t,
                    static_cast<int32_t>(val.video_latent_shape[3]), static_cast<int32_t>(val.video_latent_shape[4]),
                    out_result.stage_a.resolved_video_guides, err)) {
                return false;
            }
            use_reinject_b1 = true;
        }
        const float* b1_audio_init = nullptr;
        if (val.sample_cfg.lock_audio && a_numel > 0) {
            if (out_result.stage_a.locked_ref_audio_latent.size() != a_numel) {
                out_result.stage_a.locked_ref_audio_latent.assign(a_numel, 0.0f);
            }
            b1_audio_init = out_result.stage_a.locked_ref_audio_latent.data();
            if (!reinject_b1.configure_audio(32, 2, val.temporal.audio_latent_t, true, b1_audio_init, {}, err)) {
                return false;
            }
            use_reinject_b1 = true;
        }
        H3DualPassScheduleConfig b1_sc{
            val.sample_cfg.steps, val.sample_cfg.denoise, val.cfg_plan.cfg_scale,
            val.sample_cfg.shift_v, val.sample_cfg.shift_a, val.sample_cfg.dense_steps,
            val.sample_cfg.spark_topk, val.sample_cfg.lock_audio, val.sample_cfg.reuse_kv};
        H3DualPassScheduleTable b1_tbl{};
        if (!H3DualPassScheduler::build_schedule(b1_sc, b1_tbl, err)) return false;
        DitPassInvokeContext b1_ctx{
            1, "B1", val.aligned_width, val.aligned_height, val.temporal.frame_count, plan.request.seed,
            val.video_latent_shape, val.audio_latent_shape, b1_sc, std::move(b1_tbl), val.loras, false,
            &out_result.stage_a, use_reinject_b1 ? &reinject_b1 : nullptr, nullptr, b1_v_numel, b1_audio_init, a_numel};
        DitPassResult b1_res{};
        if (!hooks.run_dit_pass(plan, b1_ctx, b1_res, err)) return false;
        if (b1_res.video_latent.size() != b1_v_numel || b1_res.audio_latent.size() != a_numel) {
            set_err(err, "Stage B1 output latent size mismatch");
            return false;
        }
        out_result.b1_video_latent = std::move(b1_res.video_latent);
        out_result.b1_audio_latent = std::move(b1_res.audio_latent);
        out_result.b1_model_evals = b1_res.model_evals;
        const double dt_b1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!finish_stage(1, dt_b1, out_result.b1_model_evals)) return false;
    }

    const std::vector<float>* final_video = &out_result.b1_video_latent;
    const std::vector<float>* final_audio = &out_result.b1_audio_latent;
    std::array<int64_t, 5> final_v_shape = val.video_latent_shape;
    int32_t final_w = val.aligned_width, final_h = val.aligned_height;

    if (plan.is_twopass) {
        const auto& tp = *val.twopass_plan;
        const size_t b2_v_numel = numel_5d(tp.stage2_video_latent_shape);

        // Stage C: 3D 2x Latent Upscale (544p -> 1088p latent)
        {
            StageVmmScopeGuard vmm_guard{2, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            Upscale3DInvokeContext c_ctx{tp.stage1_video_latent_shape, tp.stage2_video_latent_shape,
                                         out_result.b1_video_latent.data(), b1_v_numel, plan.full_spec.twopass.upscaler_3d_path};
            if (!hooks.run_upscaler_3d(plan, c_ctx, out_result.c_upscaled_video_latent, err)) return false;
            if (out_result.c_upscaled_video_latent.size() != b2_v_numel) {
                set_err(err, "Stage C upscaled latent size mismatch");
                return false;
            }
            const double dt_c = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(2, dt_c, 0)) return false;
        }

        // Stage B2: 1088p 4-step Turbo LoRA Refine + Locked B1 Audio
        {
            StageVmmScopeGuard vmm_guard{3, hooks, out_result};
            const auto t0 = std::chrono::steady_clock::now();
            H3DualPassScheduleConfig b2_sc = H3DualPassScheduler::make_stage_b2_config(
                tp.stage2_sample_cfg.steps, tp.stage2_sample_cfg.denoise, tp.stage2_cfg_plan.cfg_scale,
                true, tp.stage2_sample_cfg.shift_v, tp.stage2_sample_cfg.shift_a);
            b2_sc.dense_steps = tp.stage2_sample_cfg.dense_steps;
            b2_sc.spark_topk = tp.stage2_sample_cfg.spark_topk;
            b2_sc.reuse_kv = tp.stage2_sample_cfg.reuse_kv;
            H3DualPassScheduleTable b2_tbl{};
            if (!H3DualPassScheduler::build_schedule(b2_sc, b2_tbl, err)) return false;
            KeyframeReinjectEngine reinject_b2;
            if (a_numel > 0 && !reinject_b2.configure_audio(32, 2, val.temporal.audio_latent_t, true, out_result.b1_audio_latent.data(), {}, err)) {
                return false;
            }
            DitPassInvokeContext b2_ctx{
                2, "B2", tp.stage2_width, tp.stage2_height, val.temporal.frame_count, tp.stage2_seed,
                tp.stage2_video_latent_shape, tp.audio_latent_shape, b2_sc, std::move(b2_tbl),
                tp.stage2_loras, tp.requires_lora_refold_before_b2, &out_result.stage_a,
                a_numel > 0 ? &reinject_b2 : nullptr,
                out_result.c_upscaled_video_latent.data(), b2_v_numel,
                a_numel > 0 ? out_result.b1_audio_latent.data() : nullptr, a_numel};
            DitPassResult b2_res{};
            if (!hooks.run_dit_pass(plan, b2_ctx, b2_res, err)) return false;
            if (b2_res.video_latent.size() != b2_v_numel || b2_res.audio_latent.size() != a_numel) {
                set_err(err, "Stage B2 output latent size mismatch");
                return false;
            }
            if (a_numel > 0 && std::memcmp(b2_res.audio_latent.data(), out_result.b1_audio_latent.data(), a_numel * sizeof(float)) != 0) {
                set_err(err, "Stage B2 violated lock_audio bit-exact invariance");
                return false;
            }
            out_result.b2_audio_bit_exact_locked = true;
            out_result.b2_video_latent = std::move(b2_res.video_latent);
            out_result.b2_audio_latent = std::move(b2_res.audio_latent);
            out_result.b2_model_evals = b2_res.model_evals;
            const double dt_b2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!finish_stage(3, dt_b2, out_result.b2_model_evals)) return false;
        }

        final_video = &out_result.b2_video_latent;
        final_audio = &out_result.b2_audio_latent;
        final_v_shape = tp.stage2_video_latent_shape;
        final_w = tp.stage2_width;
        final_h = tp.stage2_height;
    }

    // Stage D: Video VAE + Audio VAE + Streaming FFmpeg H.264+AAC MP4 Mux
    {
        StageVmmScopeGuard vmm_guard{4, hooks, out_result};
        const auto t0 = std::chrono::steady_clock::now();
        VaeMuxInvokeContext d_ctx{final_w, final_h, val.temporal.frame_count, plan.is_twopass || val.sample_cfg.lock_audio,
                                  final_v_shape, val.audio_latent_shape, final_video->data(), final_video->size(),
                                  a_numel > 0 ? final_audio->data() : nullptr, a_numel, plan.request.out_path};
        if (!hooks.run_vae_mux(plan, d_ctx, err)) return false;
        out_result.muxed_output_path = plan.request.out_path;
        const double dt_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!finish_stage(4, dt_d, 0)) return false;
    }

    out_result.completed = true;
    return true;
}

} // namespace r9700::app
