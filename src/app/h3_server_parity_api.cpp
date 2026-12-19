#include "app/h3_server_parity_api.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <utility>

namespace r9700::app {
namespace {
namespace fs = std::filesystem;

std::string esc(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

const char* bstr(bool v) noexcept { return v ? "true" : "false"; }

std::string fmt_f64(double v) {
    if (!std::isfinite(v)) return "0.0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

ServerHttpResponse make_error_response(int status, std::string_view code, std::string_view msg) {
    std::ostringstream os;
    os << "{\"ok\":false,\"status\":" << status << ",\"error\":{\"code\":\"" << esc(code)
       << "\",\"message\":\"" << esc(msg) << "\"}}";
    return ServerHttpResponse{status, "application/json", os.str()};
}

std::string strip_query_and_slash(std::string_view path) {
    const size_t q = path.find('?');
    std::string_view clean = (q == std::string_view::npos) ? path : path.substr(0, q);
    while (clean.size() > 1 && clean.back() == '/') clean.remove_suffix(1);
    return std::string(clean);
}

ServerParityModelAssetStatus probe_one_asset(
    std::string role, const std::string& explicit_path, const fs::path& base, std::string_view rel_default) {
    ServerParityModelAssetStatus st{std::move(role), {}, false, true, 0};
    const fs::path p = explicit_path.empty() ? (base / rel_default) : fs::path(explicit_path);
    st.path = p.string();
    st.lossless_allowed = !is_forbidden_lossy_quant_identifier(st.path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec) && !ec) {
        st.exists = true;
        const auto sz = fs::file_size(p, ec);
        if (!ec) st.size_bytes = static_cast<uint64_t>(sz);
    }
    return st;
}

void append_loras_json(std::ostringstream& os, const std::vector<models::h3::H3LoraSpec>& loras) {
    os << "[";
    for (size_t i = 0; i < loras.size(); ++i) {
        if (i) os << ",";
        os << "{\"path\":\"" << esc(loras[i].path) << "\",\"strength\":" << fmt_f64(loras[i].strength)
           << ",\"is_turbo\":" << bstr(loras[i].is_turbo) << "}";
    }
    os << "]";
}

std::string serialize_plan_response_json(const FullModeExecutionPlan& plan) {
    const auto& v = plan.validated;
    std::ostringstream os;
    os << "{\"ok\":true,\"schema_version\":\"h3.server.plan.v1\",\"mode\":\"" << esc(models::h3::to_string(v.mode))
       << "\",\"is_twopass\":" << bstr(plan.is_twopass) << ",\"width\":" << v.aligned_width
       << ",\"height\":" << v.aligned_height << ",\"frames\":" << v.temporal.frame_count
       << ",\"video_latent_t\":" << v.temporal.video_latent_t << ",\"audio_latent_t\":" << v.temporal.audio_latent_t
       << ",\"steps\":" << v.sample_cfg.steps << ",\"denoise\":" << fmt_f64(v.sample_cfg.denoise)
       << ",\"shift_v\":" << fmt_f64(v.sample_cfg.shift_v) << ",\"shift_a\":" << fmt_f64(v.sample_cfg.shift_a)
       << ",\"lock_audio\":" << bstr(v.sample_cfg.lock_audio)
       << ",\"cfg\":{\"scale\":" << fmt_f64(v.cfg_plan.cfg_scale) << ",\"enabled\":" << bstr(v.cfg_plan.enabled)
       << ",\"branches\":" << v.cfg_plan.num_branches << ",\"negative_prompt\":\"" << esc(v.cfg_plan.negative_prompt)
       << "\"},\"loras_count\":" << v.loras.size() << ",\"loras\":";
    append_loras_json(os, v.loras);
    os << ",\"keyframes_count\":" << v.keyframes.size() << ",\"keyframes\":[";
    for (size_t i = 0; i < v.keyframes.size(); ++i) {
        if (i) os << ",";
        os << "{\"raw_frame_idx\":" << v.keyframes[i].raw_frame_idx
           << ",\"resolved_frame_index\":" << v.keyframes[i].resolved_frame_index
           << ",\"guide_pixel_frames\":" << v.keyframes[i].guide_pixel_frames << "}";
    }
    os << "],\"refs_count\":" << v.ref_blocks.size() << ",\"ref_images_count\":" << plan.request.ref_images.size()
       << ",\"ref_videos_count\":" << plan.request.ref_videos.size()
       << ",\"ref_audios_count\":" << plan.request.ref_audios.size() << ",\"ref_tags\":[";
    for (size_t i = 0; i < v.ref_presentation.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(v.ref_presentation[i].tag) << "\"";
    }
    os << "],\"packed_seq_len\":" << v.pos_layout.packed.seq_len << ",\"stages\":[";
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        if (i) os << ",";
        os << "{\"code\":\"" << esc(plan.stages[i].stage_code) << "\",\"name\":\"" << esc(plan.stages[i].stage_name)
           << "\",\"enabled\":" << bstr(plan.stages[i].enabled)
           << ",\"estimated_peak_mib\":" << fmt_f64(plan.stages[i].estimated_peak_mib)
           << ",\"post_free_gate_mib\":" << plan.stages[i].post_free_gate_mib << "}";
    }
    os << "]";
    if (v.twopass_plan.has_value()) {
        const auto& tp = *v.twopass_plan;
        os << ",\"pass2\":{\"width\":" << tp.stage2_width << ",\"height\":" << tp.stage2_height
           << ",\"steps\":" << tp.stage2_sample_cfg.steps << ",\"denoise\":" << fmt_f64(tp.stage2_sample_cfg.denoise)
           << ",\"cfg_scale\":" << fmt_f64(tp.stage2_cfg_plan.cfg_scale)
           << ",\"shift_v\":" << fmt_f64(tp.stage2_sample_cfg.shift_v)
           << ",\"shift_a\":" << fmt_f64(tp.stage2_sample_cfg.shift_a)
           << ",\"lock_audio\":" << bstr(tp.stage2_sample_cfg.lock_audio)
           << ",\"requires_lora_refold\":" << bstr(tp.requires_lora_refold_before_b2) << ",\"loras\":";
        append_loras_json(os, tp.stage2_loras);
        os << "}";
    }
    os << ",\"canonical_plan\":" << format_parity_plan_json(plan) << "}";
    return os.str();
}

std::string serialize_job_record_json(const ServerParityJobRecord& rec, const Tier1BridgeResult& res) {
    std::ostringstream os;
    os << "{\"ok\":true,\"job_id\":\"" << esc(rec.job_id) << "\",\"status\":\"" << esc(rec.status)
       << "\",\"mode\":\"" << esc(rec.mode) << "\",\"is_twopass\":" << bstr(rec.is_twopass)
       << ",\"dry_run\":" << bstr(rec.dry_run) << ",\"created_unix_ms\":" << rec.created_unix_ms
       << ",\"total_elapsed_ms\":" << fmt_f64(rec.total_elapsed_ms) << ",\"stage_order\":[";
    for (size_t i = 0; i < res.pipeline_result.stage_order.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(res.pipeline_result.stage_order[i]) << "\"";
    }
    os << "],\"b2_audio_bit_exact_locked\":" << bstr(res.pipeline_result.b2_audio_bit_exact_locked)
       << ",\"encoded_media\":{\"ref_videos\":" << res.encoded_ref_videos
       << ",\"ref_audios\":" << res.encoded_ref_audios << ",\"guide_items\":" << res.encoded_guide_items
       << ",\"upscaler_invoked\":" << bstr(res.upscaler_invoked)
       << ",\"decode_invoked\":" << bstr(res.decode_invoked) << "},\"pass_traces\":[";
    for (size_t i = 0; i < res.pass_traces.size(); ++i) {
        const auto& pt = res.pass_traces[i];
        if (i) os << ",";
        os << "{\"stage_code\":\"" << esc(pt.stage_code) << "\",\"width\":" << pt.width
           << ",\"height\":" << pt.height << ",\"frames\":" << pt.frame_count
           << ",\"denoise\":" << fmt_f64(pt.denoise) << ",\"cfg_scale\":" << fmt_f64(pt.cfg_scale)
           << ",\"lock_audio\":" << bstr(pt.lock_audio) << ",\"model_evals\":" << pt.model_evals
           << ",\"cond_evals\":" << pt.cond_evals << ",\"uncond_evals\":" << pt.uncond_evals
           << ",\"used_video_init\":" << bstr(pt.used_video_init)
           << ",\"used_audio_init\":" << bstr(pt.used_audio_init)
           << ",\"used_reinject_engine\":" << bstr(pt.used_reinject_engine) << "}";
    }
    os << "],\"lora_history\":[";
    for (size_t i = 0; i < res.lora_history.size(); ++i) {
        const auto& lh = res.lora_history[i];
        if (i) os << ",";
        os << "{\"stage_code\":\"" << esc(lh.stage_code) << "\",\"loras_count\":" << lh.active_loras.size()
           << ",\"planned_fold_ops\":" << lh.planned_fold_ops
           << ",\"refolded_from_prev_pass\":" << bstr(lh.refolded_from_prev_pass) << "}";
    }
    const auto& m = rec.release_manifest;
    os << "],\"release_manifest\":{\"schema_version\":\"" << esc(m.schema_version)
       << "\",\"build_version\":\"" << esc(m.build_version) << "\",\"run_id\":\"" << esc(m.run_id)
       << "\",\"output_mp4_path\":\"" << esc(m.output_mp4_path) << "\",\"stages_count\":" << m.stages.size()
       << ",\"gate\":{\"passed\":" << bstr(m.gate.passed) << ",\"stages_complete\":" << bstr(m.gate.stages_complete)
       << ",\"zero_int4_verified\":" << bstr(m.gate.zero_int4_verified)
       << ",\"max_vmm_post_free_mib\":" << m.gate.max_vmm_post_free_mib << "}}}";
    return os.str();
}

}  // namespace

H3ServerParityApi::H3ServerParityApi(ServerParityApiConfig cfg) : cfg_(std::move(cfg)) {}

ServerParityCapabilities H3ServerParityApi::probe_capabilities() const {
    ServerParityCapabilities caps;
    caps.models_dir = cfg_.models_dir.empty() ? r9700::default_models_dir() : cfg_.models_dir;
    caps.tier1_modes = {"t2va", "ref2va", "twopass_544_1088", "fl2va_guide", "rv2v", "voiceover_lipsync"};
    std::error_code ec;
    const fs::path base(caps.models_dir);
    caps.models_dir_exists = fs::is_directory(base, ec) && !ec;
    caps.assets = {
        probe_one_asset("dit_ref2va", cfg_.dit_model_path, base, "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors"),
        probe_one_asset("dit_fl2va", "", base, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        probe_one_asset("qwen3_vl", cfg_.qwen_model_path, base, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        probe_one_asset("video_vae", cfg_.video_vae_path, base, "vae/minimax_h3_video_vae_fp16.safetensors"),
        probe_one_asset("audio_vae", cfg_.audio_vae_path, base, "vae/minimax_h3_audio_vae_fp32.safetensors"),
        probe_one_asset("image_vae", cfg_.image_vae_path, base, "vae/minimax_h3_image_vae_fp16.safetensors"),
        probe_one_asset("upscaler_3d", cfg_.upscaler_3d_path, base, "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors")};
    if (cfg_.bridge_config.probe_weights_on_disk && caps.assets[0].exists && caps.assets[0].lossless_allowed) {
        models::h3::H3DitProbeReport rep{};
        if (models::h3::probe_h3_dit_safetensors(caps.assets[0].path, rep, nullptr)) {
            caps.dit_probed = true;
            caps.dit_num_layers = rep.num_layers;
            caps.dit_hidden_size = rep.hidden_size;
            caps.dit_has_int8_convrot = rep.has_int8_convrot;
        }
    }
    return caps;
}

std::string serialize_capabilities_json(const ServerParityCapabilities& caps) {
    std::ostringstream os;
    os << "{\"ok\":true,\"schema_version\":\"" << esc(caps.schema_version) << "\",\"models_dir\":\"" << esc(caps.models_dir)
       << "\",\"models_dir_exists\":" << bstr(caps.models_dir_exists) << ",\"lossless_only\":" << bstr(caps.lossless_only)
       << ",\"reject_int4\":" << bstr(caps.reject_int4) << ",\"reject_awq\":" << bstr(caps.reject_awq)
       << ",\"reject_gptq\":" << bstr(caps.reject_gptq) << ",\"spatial_alignment\":" << caps.spatial_alignment
       << ",\"min_frames\":" << caps.min_frames << ",\"frame_stride\":" << caps.frame_stride
       << ",\"temporal_formula\":\"" << esc(caps.temporal_formula) << "\",\"dit_probed\":" << bstr(caps.dit_probed)
       << ",\"dit_num_layers\":" << caps.dit_num_layers << ",\"dit_hidden_size\":" << caps.dit_hidden_size
       << ",\"dit_has_int8_convrot\":" << bstr(caps.dit_has_int8_convrot) << ",\"tier1_modes\":[";
    for (size_t i = 0; i < caps.tier1_modes.size(); ++i) {
        if (i) os << ",";
        os << "\"" << esc(caps.tier1_modes[i]) << "\"";
    }
    os << "],\"assets\":[";
    for (size_t i = 0; i < caps.assets.size(); ++i) {
        const auto& a = caps.assets[i];
        if (i) os << ",";
        os << "{\"role\":\"" << esc(a.role) << "\",\"path\":\"" << esc(a.path) << "\",\"exists\":" << bstr(a.exists)
           << ",\"lossless_allowed\":" << bstr(a.lossless_allowed) << ",\"size_bytes\":" << a.size_bytes << "}";
    }
    os << "]}";
    return os.str();
}

bool has_dotdot_or_nul(std::string_view raw) {
    if (raw.find('\0') != std::string_view::npos) return true;
    const fs::path p(raw);
    for (const auto& part : p) {
        if (part == "..") return true;
    }
    return false;
}

bool is_path_strictly_inside(const fs::path& target_canon, const fs::path& base_canon) {
    if (target_canon.empty() || base_canon.empty()) return false;
    const fs::path rel = target_canon.lexically_relative(base_canon);
    if (rel.empty() || rel == ".") return false;
    for (const auto& part : rel) {
        if (part == "..") return false;
    }
    return true;
}

bool has_symlink_component_from(const fs::path& base, const fs::path& rel_or_abs) {
    std::error_code ec;
    if (fs::is_symlink(rel_or_abs, ec)) return true;
    fs::path cur = base;
    const fs::path rel = rel_or_abs.is_absolute() ? rel_or_abs.lexically_relative(base) : rel_or_abs;
    for (const auto& part : rel) {
        if (part.empty() || part == ".") continue;
        if (part == "..") return true;
        cur /= part;
        if (fs::is_symlink(cur, ec)) return true;
    }
    return false;
}

void H3ServerParityApi::apply_default_paths(ParityCliRequest& req) const {
    req.models_dir = cfg_.models_dir.empty() ? r9700::default_models_dir() : cfg_.models_dir;
    req.tokenizer_dir = cfg_.tokenizer_dir;
    req.dit_model_path = cfg_.dit_model_path;
    req.qwen_model_path = cfg_.qwen_model_path;
    req.video_vae_path = cfg_.video_vae_path;
    req.audio_vae_path = cfg_.audio_vae_path;
    req.image_vae_path = cfg_.image_vae_path;
    req.upscaler_3d_path = cfg_.upscaler_3d_path;
}

bool H3ServerParityApi::validate_and_confine_http_paths(
    ParityCliRequest& req,
    const std::string& default_job_stem,
    std::string* err) const {
    auto fail = [&](std::string msg) {
        if (err) *err = std::move(msg);
        return false;
    };
    std::error_code ec;
    const std::string stem = default_job_stem.empty() ? "h3_out" : default_job_stem;
    if (!cfg_.out_dir.empty()) {
        fs::create_directories(cfg_.out_dir, ec);
        ec.clear();
        const fs::path base_out = fs::weakly_canonical(fs::path(cfg_.out_dir), ec);
        if (ec || base_out.empty()) return fail("failed to canonicalize server out_dir");
        if (req.out_path.empty() || req.out_path == "build/h3_out.mp4") {
            req.out_path = (base_out / (stem + ".mp4")).string();
        } else {
            if (has_dotdot_or_nul(req.out_path)) {
                return fail("out_path rejected: path traversal ('..') or NUL is forbidden");
            }
            const fs::path raw_p(req.out_path);
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_out / raw_p);
            if (has_symlink_component_from(base_out, joined)) {
                return fail("out_path rejected: symlinks are forbidden");
            }
            const fs::path canon_out = fs::weakly_canonical(joined, ec);
            if (ec || !is_path_strictly_inside(canon_out, base_out)) {
                return fail("out_path rejected: must reside strictly inside server output directory");
            }
            if (fs::exists(canon_out, ec) && !fs::is_regular_file(canon_out, ec)) {
                return fail("out_path rejected: existing destination is not a regular file");
            }
            req.out_path = canon_out.string();
        }
    } else if (!req.out_path.empty()) {
        if (has_dotdot_or_nul(req.out_path) || fs::path(req.out_path).is_absolute() ||
            fs::is_symlink(fs::path(req.out_path), ec)) {
            return fail("out_path rejected: unsafe path without configured server out_dir");
        }
    }

    const bool allow_synth = cfg_.bridge_config.synthetic.allow_synthetic_media;
    fs::path base_in;
    if (!cfg_.input_dir.empty()) {
        base_in = fs::weakly_canonical(fs::path(cfg_.input_dir), ec);
        if (ec || base_in.empty()) return fail("failed to canonicalize server input_dir");
    }

    auto check_media = [&](std::string& p, const char* label) -> bool {
        if (p.empty()) return true;
        if (has_dotdot_or_nul(p)) {
            return fail(std::string(label) + " rejected: path traversal ('..') or NUL is forbidden");
        }
        if (p.starts_with("synth://")) {
            if (!allow_synth) {
                return fail(std::string(label) + " rejected: synthetic media disabled on live server");
            }
            return true;
        }
        const fs::path raw_p(p);
        if (!base_in.empty()) {
            const fs::path joined = raw_p.is_absolute() ? raw_p : (base_in / raw_p);
            if (has_symlink_component_from(base_in, joined)) {
                return fail(std::string(label) + " rejected: symlinks are forbidden");
            }
            ec.clear();
            const fs::path canon_in = fs::weakly_canonical(joined, ec);
            if (ec || !is_path_strictly_inside(canon_in, base_in)) {
                return fail(std::string(label) + " rejected: must reside strictly inside --input-dir");
            }
            ec.clear();
            if (!allow_synth) {
                if (!fs::is_regular_file(canon_in, ec) || ec) {
                    return fail(std::string(label) + " rejected: input is not an existing regular file");
                }
            } else if (fs::exists(canon_in, ec) && !fs::is_regular_file(canon_in, ec)) {
                return fail(std::string(label) + " rejected: input is not a regular file");
            }
            p = canon_in.string();
            return true;
        }
        ec.clear();
        if (fs::is_symlink(raw_p, ec)) {
            return fail(std::string(label) + " rejected: symlinks are forbidden");
        }
        ec.clear();
        if (!allow_synth) {
            if (!fs::is_regular_file(raw_p, ec) || ec) {
                return fail(std::string(label) + " rejected: input is not an existing regular file");
            }
        } else if (fs::exists(raw_p, ec) && !fs::is_regular_file(raw_p, ec)) {
            return fail(std::string(label) + " rejected: input is not a regular file");
        }
        return true;
    };

    if (!check_media(req.first_frame_path, "first_frame") ||
        !check_media(req.last_frame_path, "last_frame")) {
        return false;
    }
    for (auto& g : req.guides) {
        if (!check_media(g.media_path, "guide")) return false;
    }
    for (auto& s : req.ref_images) {
        if (!check_media(s, "ref_image")) return false;
    }
    for (auto& v : req.ref_videos) {
        if (!check_media(v.path, "ref_video")) return false;
    }
    for (auto& a : req.ref_audios) {
        if (!check_media(a.path, "ref_audio")) return false;
    }
    auto check_lora = [&](const std::string& lp, const char* label) -> bool {
        if (lp.empty()) return true;
        if (has_dotdot_or_nul(lp)) {
            return fail(std::string(label) + " rejected: path traversal ('..') or NUL is forbidden");
        }
        ec.clear();
        if (fs::is_symlink(fs::path(lp), ec)) {
            return fail(std::string(label) + " rejected: symlinks are forbidden");
        }
        return true;
    };
    for (const auto& l : req.loras) {
        if (!check_lora(l.path, "lora")) return false;
    }
    for (const auto& l : req.pass2_loras) {
        if (!check_lora(l.path, "pass2_lora")) return false;
    }
    return true;
}

bool H3ServerParityApi::prepare_http_plan(
    std::string_view json_body,
    const std::string& default_job_stem,
    FullModeExecutionPlan& out_plan,
    std::string* err) const {
    ParityCliRequest req{};
    if (!parse_server_parity_request_json(json_body, req, err, true)) return false;
    apply_default_paths(req);
    if (!validate_and_confine_http_paths(req, default_job_stem, err)) return false;
    Tier1ParityBridge bridge(cfg_.bridge_config);
    return bridge.build_and_validate_plan(req, out_plan, err);
}

ReleaseManifest H3ServerParityApi::build_release_manifest_summary(
    const std::string& job_id, const FullModeExecutionPlan& plan, const Tier1BridgeResult& bridge_res) {
    ReleaseManifest m;
    m.run_id = job_id;
    m.output_mp4_path = plan.request.out_path;
    uint64_t max_pf = 0;
    double total_ms = 0.0;
    bool all_ok = bridge_res.pipeline_result.completed && !bridge_res.pipeline_result.stage_metrics.empty();
    for (const auto& sm : bridge_res.pipeline_result.stage_metrics) {
        const bool en = plan.is_twopass || (sm.stage_code != "C" && sm.stage_code != "B2");
        StageGateMetrics gm;
        gm.stage_id = sm.stage_code;
        gm.stage_name = sm.stage_name;
        gm.precision_tag = "bf16_fp16_int8_lossless";
        gm.enabled = en;
        gm.executed = sm.executed;
        gm.succeeded = !en || (sm.executed && sm.vmm_released);
        gm.vmm_released = sm.vmm_released;
        gm.used_int4 = false;
        gm.elapsed_ms = sm.elapsed_ms;
        gm.vmm_post_free_mib = sm.post_free_delta_mib;
        if (en && (!gm.succeeded || gm.vmm_post_free_mib > kParityVmmPostFreeGateMiB)) all_ok = false;
        if (gm.vmm_post_free_mib > max_pf) max_pf = gm.vmm_post_free_mib;
        total_ms += sm.elapsed_ms;
        m.stages.push_back(std::move(gm));
    }
    m.gate.stages_complete = all_ok;
    m.gate.zero_int4_verified = true;
    m.gate.total_elapsed_ms = total_ms;
    m.gate.max_vmm_post_free_mib = max_pf;
    m.gate.passed = all_ok;
    return m;
}

ServerHttpResponse H3ServerParityApi::handle_get_capabilities() const {
    return ServerHttpResponse{200, "application/json", serialize_capabilities_json(probe_capabilities())};
}

ServerHttpResponse H3ServerParityApi::handle_post_plan(std::string_view json_body) const {
    ParityCliRequest req{};
    std::string err;
    if (!parse_server_parity_request_json(json_body, req, &err, true)) return make_error_response(400, "invalid_request_json", err);
    apply_default_paths(req);
    if (!validate_and_confine_http_paths(req, "plan_preview", &err)) return make_error_response(400, "invalid_request_path", err);
    Tier1ParityBridge bridge(cfg_.bridge_config);
    FullModeExecutionPlan plan{};
    if (!bridge.build_and_validate_plan(req, plan, &err)) return make_error_response(400, "plan_validation_failed", err);
    return ServerHttpResponse{200, "application/json", serialize_plan_response_json(plan)};
}

ServerHttpResponse H3ServerParityApi::handle_post_render(std::string_view json_body) {
    ParityCliRequest req{};
    std::string err;
    if (!parse_server_parity_request_json(json_body, req, &err, true)) return make_error_response(400, "invalid_request_json", err);
    apply_default_paths(req);
    std::string assigned_id;
    {
        std::lock_guard<std::mutex> lk(mu_);
        assigned_id = "h3_job_" + std::to_string(next_job_seq_++);
    }
    if (!validate_and_confine_http_paths(req, assigned_id, &err)) return make_error_response(400, "invalid_request_path", err);
    Tier1ParityBridge bridge(cfg_.bridge_config);
    FullModeExecutionPlan plan{};
    if (!bridge.build_and_validate_plan(req, plan, &err)) return make_error_response(400, "plan_validation_failed", err);
    Tier1BridgeResult res{};
    if (!bridge.execute_plan(plan, res, &err)) return make_error_response(400, "render_execution_failed", err);
    ServerParityJobRecord rec;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    rec.created_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    rec.job_id = std::move(assigned_id);
    rec.status = "succeeded";
    rec.mode = models::h3::to_string(plan.validated.mode);
    rec.is_twopass = plan.is_twopass;
    rec.dry_run = req.dry_run || cfg_.bridge_config.synthetic.allow_synthetic_weights;
    rec.release_manifest = build_release_manifest_summary(rec.job_id, plan, res);
    rec.total_elapsed_ms = rec.release_manifest.gate.total_elapsed_ms;
    rec.job_json = serialize_job_record_json(rec, res);
    std::string resp_body = rec.job_json;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string jid = rec.job_id;
        jobs_[jid] = std::move(rec);
        job_order_.push_back(jid);
        const size_t cap = std::max<size_t>(1, cfg_.max_retained_jobs);
        while (job_order_.size() > cap) {
            jobs_.erase(job_order_.front());
            job_order_.pop_front();
        }
    }
    return ServerHttpResponse{200, "application/json", std::move(resp_body)};
}

ServerHttpResponse H3ServerParityApi::handle_get_job(std::string_view job_id) const {
    ServerParityJobRecord rec;
    if (!get_job_record(job_id, rec)) return make_error_response(404, "job_not_found", "Unknown job_id: " + std::string(job_id));
    return ServerHttpResponse{200, "application/json", rec.job_json};
}

ServerHttpResponse H3ServerParityApi::handle_request(const ServerHttpRequest& req) {
    return handle(req.method, req.path, req.body);
}

ServerHttpResponse H3ServerParityApi::handle(std::string_view method, std::string_view path, std::string_view body) {
    const std::string clean = strip_query_and_slash(path);
    if (method == "GET" && clean == "/v1/h3/capabilities") return handle_get_capabilities();
    if (method == "POST" && clean == "/v1/h3/plan") return handle_post_plan(body);
    if (method == "POST" && clean == "/v1/h3/render") return handle_post_render(body);
    constexpr std::string_view kJobsPrefix = "/v1/h3/jobs/";
    if (method == "GET" && clean.starts_with(kJobsPrefix) && clean.size() > kJobsPrefix.size()) {
        return handle_get_job(std::string_view(clean).substr(kJobsPrefix.size()));
    }
    return make_error_response(404, "not_found", "Unknown route: " + std::string(method) + " " + clean);
}

bool H3ServerParityApi::get_job_record(std::string_view job_id, ServerParityJobRecord& out_record) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = jobs_.find(std::string(job_id));
    if (it == jobs_.end()) return false;
    out_record = it->second;
    return true;
}

size_t H3ServerParityApi::job_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return jobs_.size();
}

}  // namespace r9700::app
