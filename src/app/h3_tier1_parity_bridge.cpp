#include "app/h3_tier1_parity_bridge.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>

namespace r9700::app {
namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

uint64_t fnv1a_hash(std::string_view text) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : text) h = (h ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
    return h;
}

void fill_deterministic_wave(std::vector<float>& buf, uint64_t seed, float amp = 0.25f) {
    uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
    for (float& v_out : buf) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t v = s * 2685821657736338717ULL;
        v_out = (static_cast<float>(v & 0xFFFFU) / 32767.5f - 1.0f) * amp;
    }
}

bool check_path_lossless(std::string_view label, std::string_view val, std::string* err) {
    if (val.empty()) return true;
    if (is_forbidden_lossy_quant_identifier(val)) {
        if (err) *err = "Forbidden lossy quant identifier in " + std::string(label) + ": " + std::string(val);
        return false;
    }
    return models::h3::validate_lossless_param_tag(val, err);
}

std::string resolve_default_dit_path(const ParityCliRequest& req) {
    if (!req.dit_model_path.empty()) return req.dit_model_path;
    if (req.models_dir.empty()) return {};
    const char* rel = "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
    if (req.mode == models::h3::H3GenerationMode::FL2VA) {
        const auto unpruned = std::filesystem::path(req.models_dir) / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors";
        if (std::filesystem::exists(unpruned)) return unpruned.string();
        rel = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
    } else if (req.mode == models::h3::H3GenerationMode::H3Image) {
        rel = "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors";
    }
    const auto full = std::filesystem::path(req.models_dir) / rel;
    return std::filesystem::exists(full) ? full.string() : std::string{};
}

void upscale_nearest_cpu(
    const float* src, const std::array<int64_t, 5>& in_s, const std::array<int64_t, 5>& out_s,
    std::vector<float>& dst) {
    const int64_t B = out_s[0], C = out_s[1], To = out_s[2], Ho = out_s[3], Wo = out_s[4];
    const int64_t Ti = in_s[2], Hi = in_s[3], Wi = in_s[4];
    dst.assign(static_cast<size_t>(B * C * To * Ho * Wo), 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < To; ++t) {
                const int64_t st = std::min(Ti - 1, (t * Ti) / std::max<int64_t>(1, To));
                for (int64_t h = 0; h < Ho; ++h) {
                    const int64_t sh = std::min(Hi - 1, (h * Hi) / std::max<int64_t>(1, Ho));
                    for (int64_t w = 0; w < Wo; ++w) {
                        const int64_t sw = std::min(Wi - 1, (w * Wi) / std::max<int64_t>(1, Wo));
                        dst[static_cast<size_t>((((b * C + c) * To + t) * Ho + h) * Wo + w)] =
                            src[static_cast<size_t>((((b * C + c) * Ti + st) * Hi + sh) * Wi + sw)];
                    }
                }
            }
        }
    }
}

} // namespace

bool is_forbidden_lossy_quant_identifier(std::string_view path_or_name) noexcept {
    if (path_or_name.empty()) return false;
    if (models::h3::contains_forbidden_quant_token(path_or_name)) return true;
    const std::string low = to_lower_ascii(path_or_name);
    auto is_alnum_ch = [](char c) noexcept {
        return std::isalnum(static_cast<unsigned char>(c)) != 0;
    };
    for (std::string_view tok : {"int4", "uint4", "w4a8", "w4a4", "awq", "gptq", "nf4", "fp4", "gguf_q4", "q4_k", "q4_0"}) {
        size_t pos = 0;
        while ((pos = low.find(tok, pos)) != std::string::npos) {
            const bool left_ok = (pos == 0) || !is_alnum_ch(low[pos - 1]);
            const size_t end = pos + tok.size();
            const bool right_ok = (end >= low.size()) || !is_alnum_ch(low[end]);
            if (left_ok && right_ok) return true;
            pos += tok.size();
        }
    }
    return false;
}

Tier1ParityBridge::Tier1ParityBridge(Tier1BridgeConfig cfg) : cfg_(std::move(cfg)) {}
Tier1ParityBridge::~Tier1ParityBridge() = default;
Tier1ParityBridge::Tier1ParityBridge(Tier1ParityBridge&&) noexcept = default;
Tier1ParityBridge& Tier1ParityBridge::operator=(Tier1ParityBridge&&) noexcept = default;

bool Tier1ParityBridge::build_and_validate_plan(
    const ParityCliRequest& req, FullModeExecutionPlan& out_plan, std::string* err) const {
    for (const auto& [lbl, val] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {"dit_model_path", req.dit_model_path}, {"qwen_model_path", req.qwen_model_path},
             {"video_vae_path", req.video_vae_path}, {"audio_vae_path", req.audio_vae_path},
             {"image_vae_path", req.image_vae_path}, {"upscaler_3d_path", req.upscaler_3d_path}}) {
        if (!check_path_lossless(lbl, val, err)) return false;
    }
    for (const auto& l : req.loras) if (!check_path_lossless("lora", l.path, err)) return false;
    for (const auto& l : req.pass2_loras) if (!check_path_lossless("pass2_lora", l.path, err)) return false;

    const bool is_img = (req.mode == models::h3::H3GenerationMode::H3Image);
    if ((!is_img || req.width > 0 || req.height > 0) &&
        (req.width <= 0 || req.height <= 0 || (req.width % 32) != 0 || (req.height % 32) != 0)) {
        if (err) *err = "Canvas WxH must be positive multiples of 32";
        return false;
    }
    if (req.twopass && (req.pass2_width > 0 || req.pass2_height > 0) &&
        (req.pass2_width <= 0 || req.pass2_height <= 0 ||
         (req.pass2_width % 32) != 0 || (req.pass2_height % 32) != 0)) {
        if (err) *err = "Pass-2 canvas WxH must be positive multiples of 32";
        return false;
    }
    if (!is_img && !is_strict_h3_video_frame_count(req.frames)) {
        if (err) *err = "Video frame count must satisfy 17k + 5 (frames >= 5)";
        return false;
    }
    return build_full_mode_execution_plan(req, out_plan, err);
}

bool Tier1ParityBridge::plan_from_cli(std::span<const std::string> args, FullModeExecutionPlan& out_plan, std::string* err) const {
    ParityCliRequest req{};
    return parse_parity_cli_args(args, req, err) && build_and_validate_plan(req, out_plan, err);
}
bool Tier1ParityBridge::plan_from_argv(int argc, const char* const* argv, FullModeExecutionPlan& out_plan, std::string* err) const {
    ParityCliRequest req{};
    return parse_parity_cli_argv(argc, argv, req, err) && build_and_validate_plan(req, out_plan, err);
}
bool Tier1ParityBridge::plan_from_json(std::string_view json_body, FullModeExecutionPlan& out_plan, std::string* err) const {
    ParityCliRequest req{};
    return parse_server_parity_request_json(json_body, req, err) && build_and_validate_plan(req, out_plan, err);
}

TwoPassBackendHooks Tier1ParityBridge::make_orchestrator_hooks(
    const FullModeExecutionPlan& plan, Tier1BridgeResult* trace_sink) {
    TwoPassBackendHooks hooks = cfg_.external_hook_overrides;
    hooks.max_allowed_post_free_delta_mib = cfg_.max_allowed_post_free_delta_mib;
    if (audio_encoder_ && audio_encoder_->is_loaded()) hooks.cpu_audio_encoder = audio_encoder_.get();
    if (video_encoder_ && video_encoder_->is_loaded()) hooks.cpu_video_encoder = video_encoder_.get();

    if (!hooks.encode_ref_video_cpu) {
        hooks.encode_ref_video_cpu = [this, &plan, trace_sink](
            const std::string& path, int32_t tw, int32_t th, int32_t max_f, bool single_img,
            EncodedRefVideoPayload& out, std::string* err) -> bool {
            const int32_t w = tw > 0 ? tw : plan.validated.aligned_width;
            const int32_t h = th > 0 ? th : plan.validated.aligned_height;
            if (video_encoder_ && video_encoder_->is_loaded() && std::filesystem::exists(path)) {
                std::vector<float> thwc, ncthw;
                int32_t ft = 0, fh = 0, fw = 0, oc = 0, ot = 0, oh = 0, ow = 0;
                if (!video_vae::load_video_frames_rgb_f32_ffmpeg(path, 24.0, single_img ? 1 : std::max(1, max_f), thwc, ft, fh, fw, err) ||
                    !video_vae::pack_thwc_01_to_ncthw_neg1_1(thwc.data(), ft, fh, fw, ncthw, err) ||
                    !video_encoder_->encode_video_f32(ncthw.data(), ft, fh, fw, out.video_latent, oc, ot, oh, ow, cfg_.synthetic.max_cpu_threads, err)) {
                    return false;
                }
                out.video_shape = {1, oc, ot, oh, ow};
            } else if (cfg_.synthetic.allow_synthetic_media) {
                const int32_t hc = std::max(1, h / models::h3::H3_SPATIAL_COMPRESSION);
                const int32_t wc = std::max(1, w / models::h3::H3_SPATIAL_COMPRESSION);
                const int32_t tc = (single_img || max_f <= 1) ? 1 : models::h3::video_latent_t(models::h3::align_frame_count(max_f));
                out.video_shape = {1, 24, tc, hc, wc};
                out.video_latent.resize(static_cast<size_t>(24 * tc * hc * wc));
                fill_deterministic_wave(out.video_latent, fnv1a_hash(path));
                for (const auto& rv : plan.request.ref_videos) {
                    if (rv.path == path && rv.has_soundtrack) {
                        const int32_t la = rv.soundtrack_audio_latent_t > 0
                            ? rv.soundtrack_audio_latent_t : models::h3::temporal_shape(std::max(5, max_f)).audio_latent_t;
                        out.has_audio = true;
                        out.audio_shape = {1, 32, 2, la};
                        out.audio_latent.resize(static_cast<size_t>(64 * la));
                        fill_deterministic_wave(out.audio_latent, fnv1a_hash(path + "#a"), 0.2f);
                        break;
                    }
                }
            } else {
                if (err) *err = "VideoVAE CPU encoder unavailable or media missing: " + path;
                return false;
            }
            if (trace_sink) ++(single_img ? trace_sink->encoded_guide_items : trace_sink->encoded_ref_videos);
            return true;
        };
    }

    if (!hooks.encode_ref_audio_cpu) {
        hooks.encode_ref_audio_cpu = [this, &plan, trace_sink](
            const std::string& path, int32_t target_t, EncodedRefAudioPayload& out, std::string* err) -> bool {
            if (audio_encoder_ && audio_encoder_->is_loaded() && std::filesystem::exists(path)) {
                std::vector<float> wave;
                int32_t samples = 0, oc = 0, os = 0, ot = 0;
                if (!audio_vae::load_audio_stereo_f32_ffmpeg(path, 32000, wave, samples, err) ||
                    !audio_encoder_->encode_f32(wave.data(), samples, out.audio_latent, oc, os, ot, cfg_.synthetic.max_cpu_threads, err)) {
                    return false;
                }
                out.audio_shape = {1, oc, os, ot};
            } else if (cfg_.synthetic.allow_synthetic_media) {
                const int32_t la = target_t > 0 ? target_t : std::max<int32_t>(1, static_cast<int32_t>(plan.validated.audio_latent_shape[3]));
                out.audio_shape = {1, 32, 2, la};
                out.audio_latent.resize(static_cast<size_t>(64 * la));
                fill_deterministic_wave(out.audio_latent, fnv1a_hash(path), 0.2f);
            } else {
                if (err) *err = "AudioVAE CPU encoder unavailable or audio missing: " + path;
                return false;
            }
            if (trace_sink) ++trace_sink->encoded_ref_audios;
            return true;
        };
    }

    if (!hooks.run_stage_a) {
        hooks.run_stage_a = [this](const FullModeExecutionPlan& p, StageACondArtifacts& io_cond, std::string*) -> bool {
            const int32_t dim = std::max(64, cfg_.synthetic.default_hidden_size);
            if (io_cond.text_embed.empty()) {
                io_cond.text_tokens = std::max(1, p.request.text_len);
                io_cond.text_embed.resize(static_cast<size_t>(io_cond.text_tokens * dim));
                fill_deterministic_wave(io_cond.text_embed, fnv1a_hash(p.request.prompt), 0.15f);
            }
            if ((p.validated.cfg_plan.enabled || (p.validated.twopass_plan && p.validated.twopass_plan->stage2_cfg_plan.enabled)) &&
                io_cond.neg_text_embed.empty()) {
                io_cond.neg_text_tokens = std::max(1, p.request.neg_text_len);
                io_cond.neg_text_embed.resize(static_cast<size_t>(io_cond.neg_text_tokens * dim));
                fill_deterministic_wave(io_cond.neg_text_embed, fnv1a_hash(p.request.negative_prompt + "#neg"), 0.05f);
            }
            return true;
        };
    }

    if (!hooks.run_dit_pass) {
        hooks.run_dit_pass = [this, trace_sink](
            const FullModeExecutionPlan&, const DitPassInvokeContext& ctx, DitPassResult& out_res, std::string* err) -> bool {
            int32_t planned_ops = 0;
            float lora_gain = 0.0f;
            for (const auto& l : ctx.active_loras) {
                if (!check_path_lossless("active_lora", l.path, err)) return false;
                lora_gain += 0.05f * l.strength;
                if (std::filesystem::exists(l.path)) {
                    SafetensorsMmap st;
                    std::vector<models::h3::LoraLayerEntry> entries;
                    if (!st.open(l.path, err) || !models::h3::validate_lossless_quant_policy(st, err) ||
                        !models::h3::MultiLoraComposer::inspect_lora_safetensors(st, entries, err)) return false;
                    planned_ops += static_cast<int32_t>(entries.size());
                } else {
                    ++planned_ops;
                }
            }
            if (trace_sink) {
                trace_sink->lora_history.push_back(
                    {ctx.pass_index, ctx.stage_code, ctx.active_loras, planned_ops, ctx.lora_refolded_from_prev_pass});
            }
            int32_t cond_cnt = 0, uncond_cnt = 0;
            const float bias = (ctx.cond && !ctx.cond->text_embed.empty()) ? ctx.cond->text_embed[0] : 0.02f;
            const auto vel_fn = [&](const models::h3::H3DualPassStepPlan& step, bool is_uncond,
                                    const float* vx, const float* ax, float* ov, float* oa, std::string* cb_err) -> bool {
                ++(is_uncond ? uncond_cnt : cond_cnt);
                if (cfg_.synthetic.custom_velocity_fn) {
                    return cfg_.synthetic.custom_velocity_fn(step, is_uncond, vx, ax, ov, oa, cb_err);
                }
                const float shift = is_uncond ? -0.03f : (bias + lora_gain);
                for (size_t i = 0; i < ctx.video_numel; ++i) ov[i] = 0.35f * vx[i] - shift;
                if (oa && ax && !step.lock_audio) {
                    for (size_t i = 0; i < ctx.audio_numel; ++i) oa[i] = 0.25f * ax[i] - 0.5f * shift;
                } else if (oa) {
                    std::fill(oa, oa + ctx.audio_numel, 0.0f);
                }
                return true;
            };
            if (!run_cpu_euler_dit_pass(ctx, vel_fn, out_res, err)) return false;
            out_res.cond_evals = cond_cnt;
            out_res.uncond_evals = uncond_cnt;
            if (trace_sink) {
                trace_sink->pass_traces.push_back({
                    ctx.pass_index, ctx.stage_code, ctx.width, ctx.height, ctx.frame_count,
                    ctx.schedule_cfg.denoise, ctx.schedule_cfg.cfg_scale, ctx.schedule_cfg.lock_audio,
                    out_res.model_evals, cond_cnt, uncond_cnt,
                    ctx.video_init != nullptr, ctx.audio_init != nullptr, ctx.reinject_engine != nullptr});
            }
            return true;
        };
    }

    if (!hooks.run_upscaler_3d) {
        hooks.run_upscaler_3d = [trace_sink](
            const FullModeExecutionPlan&, const Upscale3DInvokeContext& ctx, std::vector<float>& out_up, std::string* err) -> bool {
            if (!check_path_lossless("upscaler_3d_path", ctx.upscaler_path, err)) return false;
            if (!ctx.input_video_latent || ctx.input_numel == 0) {
                if (err) *err = "Stage C received empty input latent";
                return false;
            }
            upscale_nearest_cpu(ctx.input_video_latent, ctx.input_shape, ctx.target_shape, out_up);
            if (trace_sink) trace_sink->upscaler_invoked = true;
            return true;
        };
    }

    if (!hooks.run_vae_mux) {
        hooks.run_vae_mux = [trace_sink](const FullModeExecutionPlan&, const VaeMuxInvokeContext& ctx, std::string* err) -> bool {
            if (!ctx.video_latent || ctx.video_numel == 0) {
                if (err) *err = "Stage D received empty video latent";
                return false;
            }
            for (size_t i = 0; i < ctx.video_numel; ++i) {
                if (!std::isfinite(ctx.video_latent[i])) {
                    if (err) *err = "Non-finite video latent in Stage D";
                    return false;
                }
            }
            if (trace_sink) trace_sink->decode_invoked = true;
            return true;
        };
    }

    if (!hooks.release_stage_vmm) {
        hooks.release_stage_vmm = [](models::h3::H3PipelineStageId, const std::string&, uint64_t* out_d, std::string*) -> bool {
            if (out_d) *out_d = 0;
            return true;
        };
    }
    return hooks;
}

bool Tier1ParityBridge::execute_plan(
    const FullModeExecutionPlan& plan, Tier1BridgeResult& out_result, std::string* err) {
    out_result = Tier1BridgeResult{};
    out_result.plan = plan;
    out_result.plan_json = format_parity_plan_json(plan);

    const std::string dit_path = resolve_default_dit_path(plan.request);
    if (cfg_.probe_weights_on_disk && !dit_path.empty() && std::filesystem::exists(dit_path)) {
        if (!models::h3::probe_h3_dit_safetensors(dit_path, out_result.dit_probe, err)) return false;
        out_result.dit_probed_from_disk = true;
    } else if (cfg_.synthetic.allow_synthetic_weights) {
        out_result.dit_probe.variant = (plan.request.mode == models::h3::H3GenerationMode::FL2VA)
            ? models::h3::H3DitArchVariant::FL2VA : models::h3::H3DitArchVariant::T2VA_Ref2VA;
        out_result.dit_probe.default_mode = plan.request.mode;
        out_result.dit_probe.hidden_size = cfg_.synthetic.default_hidden_size;
        out_result.dit_probe.num_layers = cfg_.synthetic.default_num_layers;
        out_result.dit_probe.is_bf16_or_fp16_or_fp32 = true;
    }

    if (!plan.request.audio_vae_path.empty() && std::filesystem::exists(plan.request.audio_vae_path)) {
        if (!audio_encoder_) audio_encoder_ = std::make_unique<audio_vae::AudioVaeEncoderCpu>();
        if (loaded_audio_vae_path_ != plan.request.audio_vae_path) {
            if (!audio_encoder_->load(plan.request.audio_vae_path, err)) return false;
            loaded_audio_vae_path_ = plan.request.audio_vae_path;
        }
    }
    if (!plan.request.video_vae_path.empty() && std::filesystem::exists(plan.request.video_vae_path)) {
        if (!video_encoder_) video_encoder_ = std::make_unique<video_vae::VideoVaeMultiFrameEncoderCpu>();
        if (loaded_video_vae_path_ != plan.request.video_vae_path) {
            if (!video_encoder_->load(plan.request.video_vae_path, err)) return false;
            loaded_video_vae_path_ = plan.request.video_vae_path;
        }
    }
    TwoPassBackendHooks hooks = make_orchestrator_hooks(plan, &out_result);
    return execute_parity_pipeline_plan(plan, hooks, out_result.pipeline_result, err);
}

bool Tier1ParityBridge::run_request(const ParityCliRequest& req, Tier1BridgeResult& out, std::string* err) {
    FullModeExecutionPlan plan{};
    return build_and_validate_plan(req, plan, err) && execute_plan(plan, out, err);
}
bool Tier1ParityBridge::run_cli(std::span<const std::string> args, Tier1BridgeResult& out, std::string* err) {
    FullModeExecutionPlan plan{};
    return plan_from_cli(args, plan, err) && execute_plan(plan, out, err);
}
bool Tier1ParityBridge::run_argv(int argc, const char* const* argv, Tier1BridgeResult& out, std::string* err) {
    FullModeExecutionPlan plan{};
    return plan_from_argv(argc, argv, plan, err) && execute_plan(plan, out, err);
}
bool Tier1ParityBridge::run_json(std::string_view json_body, Tier1BridgeResult& out, std::string* err) {
    FullModeExecutionPlan plan{};
    return plan_from_json(json_body, plan, err) && execute_plan(plan, out, err);
}

} // namespace r9700::app
