#include "app/h3_cli.hpp"
#include "app/h3_parity_cli_args.hpp"
#include "app/h3_tier1_parity_bridge.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#ifdef R9700_HAVE_FULL_PIPELINE
#include "app/h3_full_parity_runner.hpp"
namespace r9700::app {
int execute_full_h3_render(const RenderCliOptions& opts, const FullPipelinePlan& plan, std::string* err);
int execute_full_h3_serve(const ServeCliOptions& opts, std::string* err);
}  // namespace r9700::app
#endif

namespace fs = std::filesystem;

namespace r9700::app {
namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string json_escape(const std::string& s) {
    std::string out; out.reserve(s.size() + 8);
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

uint64_t align_up_u64(uint64_t v, uint64_t gran) {
    return gran == 0 ? v : ((v + gran - 1ULL) / gran) * gran;
}

bool set_err(std::string* err, const std::string& msg) { return (err ? (*err = msg) : std::string(), false); }

bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    return (endp && *endp == '\0') ? (out = static_cast<uint64_t>(v), true) : false;
}

bool parse_i32_strict(const std::string& s, int32_t& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    long v = std::strtol(s.c_str(), &endp, 10);
    return (endp && *endp == '\0' && v >= -2147483647L && v <= 2147483647L) ? (out = static_cast<int32_t>(v), true) : false;
}

bool parse_f32_strict(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    float v = std::strtof(s.c_str(), &endp);
    return (endp && *endp == '\0') ? (out = v, true) : false;
}

bool inspect_safetensors_lossless_ro(const fs::path& p, uint64_t& fsize, std::string& detail) {
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return (detail = "missing_file", false);
    fsize = static_cast<uint64_t>(fs::file_size(p, ec));
    if (ec || fsize <= 8) return (detail = "invalid_size", false);
    std::ifstream ifs(p, std::ios::binary);
    uint8_t hdr_le[8] = {};
    if (!ifs.is_open() || !ifs.read(reinterpret_cast<char*>(hdr_le), 8)) return (detail = "short_header", false);
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= (static_cast<uint64_t>(hdr_le[i]) << (8 * i));
    if (hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > fsize) return (detail = "corrupt_header_len", false);
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    if (!ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) return (detail = "header_read_failed", false);
    std::string hit;
    if (contains_forbidden_quant_token(hdr, &hit)) return (detail = "forbidden_quant_in_header:" + hit, false);
    return (detail = "ok_ro_safetensors", true);
}

void print_usage() {
    std::cout << "Usage: h3_cli [render|doctor] [options]\n"
              << "  render (or direct flags):\n"
              << "    --mode <t2va|ref2va|fl2va|rv2v|h3_image> --prompt <text|@file> [--negative-prompt <text>]\n"
              << "    [--width W --height H | --resolution 544p|1088p|544p+1088p] [--frames 17k+5]\n"
              << "    [--twopass] [--pass2-width W --pass2-height H] [--pass2-steps N] [--pass2-denoise F] [--lock-audio 0|1]\n"
              << "    [--first-frame img] [--last-frame img] [--guide idx:path[:strength]]\n"
              << "    [--ref-image img] [--ref-image-size match|max|32N] [--ref-video mp4] [--ref-audio wav]\n"
              << "    [--lora path[:strength]] [--pass2-lora path[:strength]] [--cfg F] [--pass2-cfg F]\n"
              << "    [--seed N] [--steps N] [--dense-steps N] [--spark-topk F] [--reuse-kv 0|1 (experimental)]\n"
              << "    [--shift-v F] [--shift-a F] [--video-vae-mode fp16|int8] [--models-dir dir] [--tokenizer-dir dir]\n"
              << "    [--out out.mp4] [--plan-only] [--dry-run] [--json]\n"
              << "  doctor  [--models-dir dir] [--json]\n"
              << "  note:   for the HTTP FIFO queue server, run the dedicated h3_server binary.\n";
}

}  // namespace

const char* resolution_mode_name(ResolutionMode m) {
    return m == ResolutionMode::Res544p ? "544p" : (m == ResolutionMode::Res1088p ? "1088p" : "544p+1088p");
}

const char* video_vae_mode_name(VideoVaeMode m) { return m == VideoVaeMode::Int8ConvRot ? "int8" : "fp16"; }

bool contains_forbidden_quant_token(const std::string& text, std::string* hit) {
    const std::string low = to_lower_ascii(text);
    auto is_alnum_ch = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0;
    };
    for (const char* tok : {"int4", "uint4", "nf4", "fp4", "w4a8", "w4a4", "awq", "gptq", "q4_k", "q4_0"}) {
        const std::string_view tv(tok);
        size_t pos = 0;
        while ((pos = low.find(tv, pos)) != std::string::npos) {
            const bool left_ok = (pos == 0) || !is_alnum_ch(low[pos - 1]);
            const size_t end = pos + tv.size();
            const bool right_ok = (end >= low.size()) || !is_alnum_ch(low[end]);
            if (left_ok && right_ok) {
                if (hit) *hit = tok;
                return true;
            }
            pos += tv.size();
        }
    }
    return false;
}

bool parse_h3_cli(int argc, const char* const* argv, ParsedCli& out, std::string* err) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i] ? argv[i] : "");
    return parse_h3_cli_args(args, out, err);
}

bool parse_h3_cli_args(const std::vector<std::string>& args, ParsedCli& out, std::string* err) {
    out = ParsedCli{};
    if (args.empty()) return set_err(err, "missing subcommand (expected render, serve, or doctor)");
    const std::string& sub = args[0];
    if (sub == "--help" || sub == "-h" || sub == "help") return (out.subcommand = CliSubcommand::Help, true);
    if (sub == "--version" || sub == "-V" || sub == "version") return (out.subcommand = CliSubcommand::Version, true);
    auto need_val = [&](size_t& idx, const std::string& flag, std::string& val) -> bool {
        return (idx + 1 < args.size()) ? (val = args[++idx], true) : set_err(err, "missing value for " + flag);
    };
    std::string hit;
    if (sub == "render") {
        out.subcommand = CliSubcommand::Render;
        bool has_prompt = false;
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& a = args[i]; std::string v;
            if (a == "--help" || a == "-h") return (out.subcommand = CliSubcommand::Help, true);
            if (a == "--plan-only") { out.render.plan_only = true; continue; }
            if (a == "--dry-run") { out.render.dry_run = true; continue; }
            if (a == "--json") { out.render.json = true; continue; }
            if (a == "--prompt") {
                if (!need_val(i, a, v)) return false;
                out.render.prompt_raw = v;
                if (!v.empty() && v[0] == '@') {
                    std::ifstream pf(v.substr(1));
                    if (v.size() == 1 || !pf.is_open()) return set_err(err, "cannot open prompt file: " + v);
                    std::ostringstream ss; ss << pf.rdbuf();
                    out.render.prompt_text = ss.str();
                } else out.render.prompt_text = v;
                if (out.render.prompt_text.empty()) return set_err(err, "prompt must not be empty");
                has_prompt = true;
            } else if (a == "--refs") {
                if (!need_val(i, a, v) || v.empty()) return set_err(err, "invalid --refs value");
                std::stringstream ss(v); std::string item;
                while (std::getline(ss, item, ',')) {
                    if (item.empty()) return set_err(err, "empty item in --refs");
                    out.render.refs.push_back(item);
                }
            } else if (a == "--out") {
                if (!need_val(i, a, out.render.out_path) || out.render.out_path.empty()) return set_err(err, "empty --out");
            } else if (a == "--resolution") {
                if (!need_val(i, a, v)) return false;
                if (v == "544p") out.render.resolution = ResolutionMode::Res544p;
                else if (v == "1088p") out.render.resolution = ResolutionMode::Res1088p;
                else if (v == "544p+1088p") out.render.resolution = ResolutionMode::Res544pPlus1088p;
                else return set_err(err, "unsupported --resolution: " + v);
            } else if (a == "--seed") {
                if (!need_val(i, a, v) || !parse_u64_strict(v, out.render.seed)) return set_err(err, "invalid --seed: " + v);
            } else if (a == "--steps") {
                if (!need_val(i, a, v) || !parse_i32_strict(v, out.render.steps) || out.render.steps <= 0) return set_err(err, "invalid --steps: " + v);
            } else if (a == "--dense-steps") {
                if (!need_val(i, a, v) || !parse_i32_strict(v, out.render.dense_steps) || out.render.dense_steps < 0) return set_err(err, "invalid --dense-steps: " + v);
                out.render.has_dense_steps = true;
            } else if (a == "--spark-topk") {
                if (!need_val(i, a, v) || !parse_f32_strict(v, out.render.spark_topk) || !(out.render.spark_topk > 0.0f && out.render.spark_topk <= 1.0f))
                    return set_err(err, "invalid --spark-topk: " + v);
            } else if (a == "--reuse-kv") {
                if (!need_val(i, a, v) || (v != "0" && v != "1")) return set_err(err, "--reuse-kv expects 0 or 1");
                out.render.reuse_kv = (v == "1");
            } else if (a == "--video-vae-mode") {
                if (!need_val(i, a, v)) return false;
                if (contains_forbidden_quant_token(v, &hit)) return set_err(err, "INT4 redline violation: " + hit);
                if (v == "fp16") out.render.video_vae_mode = VideoVaeMode::Fp16;
                else if (v == "int8" || v == "int8_convrot") out.render.video_vae_mode = VideoVaeMode::Int8ConvRot;
                else return set_err(err, "unsupported --video-vae-mode: " + v);
            } else if (a == "--models-dir") {
                if (!need_val(i, a, out.render.models_dir) || out.render.models_dir.empty()) return set_err(err, "empty --models-dir");
            } else return set_err(err, "unknown render option: " + a);
        }
        if (!has_prompt) return set_err(err, "render requires --prompt <text|@file>");
        if (!out.render.has_dense_steps && out.render.dense_steps > out.render.steps) out.render.dense_steps = out.render.steps;
        if (out.render.dense_steps > out.render.steps) return set_err(err, "--dense-steps cannot exceed --steps");
        return contains_forbidden_quant_token(out.render.models_dir, &hit) ? set_err(err, "INT4 redline in --models-dir: " + hit) : true;
    }
    if (sub == "serve") {
        out.subcommand = CliSubcommand::Serve;
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& a = args[i]; std::string v; uint64_t p = 0;
            if (a == "--help" || a == "-h") return (out.subcommand = CliSubcommand::Help, true);
            if (a == "--mock-worker") { out.serve.mock_worker = true; continue; }
            if (a == "--host") { if (!need_val(i, a, out.serve.host) || out.serve.host.empty()) return set_err(err, "empty --host"); }
            else if (a == "--port") {
                if (!need_val(i, a, v) || !parse_u64_strict(v, p) || p == 0 || p > 65535) return set_err(err, "invalid --port: " + v);
                out.serve.port = static_cast<uint16_t>(p);
            } else if (a == "--out-dir") {
                if (!need_val(i, a, out.serve.out_dir) || out.serve.out_dir.empty()) return set_err(err, "empty --out-dir");
            } else if (a == "--models-dir") {
                if (!need_val(i, a, out.serve.models_dir) || out.serve.models_dir.empty()) return set_err(err, "empty --models-dir");
                if (contains_forbidden_quant_token(out.serve.models_dir, &hit)) return set_err(err, "INT4 redline in --models-dir: " + hit);
            } else return set_err(err, "unknown serve option: " + a);
        }
        return true;
    }
    if (sub == "doctor") {
        out.subcommand = CliSubcommand::Doctor;
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& a = args[i];
            if (a == "--help" || a == "-h") return (out.subcommand = CliSubcommand::Help, true);
            if (a == "--json") out.doctor.json = true;
            else if (a == "--models-dir") {
                if (!need_val(i, a, out.doctor.models_dir) || out.doctor.models_dir.empty()) return set_err(err, "empty --models-dir");
                if (contains_forbidden_quant_token(out.doctor.models_dir, &hit)) return set_err(err, "INT4 redline in --models-dir: " + hit);
            } else return set_err(err, "unknown doctor option: " + a);
        }
        return true;
    }
    return set_err(err, "unknown subcommand: " + sub);
}

bool discover_lossless_models(const std::string& models_dir, VideoVaeMode vae_mode, const ModelPathOverrides& ov,
                              bool require_upscaler, bool require_disk_files, std::vector<ModelArtifactCheck>& out_models, std::string* err) {
    out_models.clear();
    std::string hit;
    if (contains_forbidden_quant_token(models_dir, &hit)) return set_err(err, "INT4 redline rejected models_dir: " + hit);
    const fs::path base(models_dir);
    const bool vi8 = (vae_mode == VideoVaeMode::Int8ConvRot);
    const std::string vae_rel = vi8 ? "vae/minimax_h3_video_vae_int8_convrot.safetensors" : "vae/minimax_h3_video_vae_fp16.safetensors";
    struct Spec { const char* role; std::string path; const char* prec; bool req; } const specs[5] = {
        {"qwen3vl_32b", ov.qwen3vl_path.empty() ? (base / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors").string() : ov.qwen3vl_path, "INT8_CONVROT", true},
        {"h3_dit_50l", ov.dit_path.empty() ? (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string() : ov.dit_path, "INT8_CONVROT", true},
        {"latent_upscaler_3d", ov.upscaler_path.empty() ? (base / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors").string() : ov.upscaler_path, "BF16", require_upscaler},
        {"video_vae", ov.video_vae_path.empty() ? (base / vae_rel).string() : ov.video_vae_path, vi8 ? "INT8_CONVROT" : "FP16", true},
        {"audio_vae", ov.audio_vae_path.empty() ? (base / "vae/minimax_h3_audio_vae_fp32.safetensors").string() : ov.audio_vae_path, "FP32", true},
    };
    for (const auto& sp : specs) {
        if (contains_forbidden_quant_token(sp.path, &hit)) return set_err(err, std::string("INT4 redline rejected [") + sp.role + "]: " + hit);
        ModelArtifactCheck mc{sp.role, sp.path, sp.prec, sp.req, false, true, 0, "skipped_disk_check"};
        if (fs::exists(sp.path) || require_disk_files) {
            mc.header_lossless_ok = inspect_safetensors_lossless_ro(sp.path, mc.size_bytes, mc.detail);
            mc.exists = (mc.size_bytes > 0);
            if (!mc.header_lossless_ok && mc.detail.rfind("forbidden_quant", 0) == 0)
                return set_err(err, "INT4 redline rejected header in " + sp.path + " (" + mc.detail + ")");
            if (require_disk_files && sp.req && (!mc.exists || !mc.header_lossless_ok))
                return set_err(err, "required lossless model check failed for " + sp.path + " (" + mc.detail + ")");
        }
        out_models.push_back(std::move(mc));
    }
    return true;
}

bool build_full_pipeline_plan(const RenderCliOptions& opts, bool require_disk_files, FullPipelinePlan& p, std::string* err) {
    p = FullPipelinePlan{};
    const bool use_up = (opts.resolution == ResolutionMode::Res544pPlus1088p);
    if (!discover_lossless_models(opts.models_dir, opts.video_vae_mode, opts.overrides, use_up, require_disk_files, p.models, err)) return false;
    p.resolution = opts.resolution; p.video_vae_mode = opts.video_vae_mode; p.reuse_kv = opts.reuse_kv;
    p.seed = opts.seed; p.steps = opts.steps; p.dense_steps = opts.dense_steps; p.spark_topk = opts.spark_topk;
    p.out_path = opts.out_path; p.models_dir = opts.models_dir; p.lossless_verified = true;
    const uint64_t dit_mib = (opts.resolution == ResolutionMode::Res544p) ? 26624ULL : 28672ULL;
    const uint64_t vae_mib = (opts.video_vae_mode == VideoVaeMode::Int8ConvRot) ? 14336ULL : 18432ULL;
    auto mk = [&](const char* id, uint32_t idx, const char* name, bool en, uint64_t bud, uint64_t lim, std::vector<std::string> paths, const char* notes) {
        PipelineStagePlan s{id, idx, name, en, en ? bud : 0ULL, lim, en ? align_up_u64(bud << 20, kVmmStageGranularityBytes) : 0ULL,
                            en, 0ULL, kMaxPostFreeDeltaMiB, std::move(paths), notes};
        p.peak_concurrent_vram_mib = std::max(p.peak_concurrent_vram_mib, s.vram_budget_mib);
        p.cumulative_staged_vram_mib += s.vram_budget_mib;
        p.stages.push_back(std::move(s));
    };
    mk("A", 0, "Qwen3-VL 32B INT8 ConvRot", true, 29184ULL, kStageABudgetLimitMiB, {p.models[0].path}, "prompt/ref encode -> release_stage()");
    mk("B", 1, "MiniMax-H3 50L DiT INT8 ConvRot", true, dit_mib, kStageBBudgetLimitMiB, {p.models[1].path}, "34GB 50L DiT -> release_stage()");
    mk("C", 2, "3D Latent Upscaler BF16", use_up, use_up ? 8192ULL : 0ULL, kStageCBudgetLimitMiB, {p.models[2].path}, "544p->1088p -> release_stage()");
    mk("D", 3, "ViT3D Video VAE + BigVGAN FP32 Audio VAE + Streaming FFmpeg H.264+AAC MP4 Mux", true, vae_mib, kStageDBudgetLimitMiB, {p.models[3].path, p.models[4].path}, "AV decode + MP4 mux -> release_stage()");
    return validate_full_pipeline_plan(p, err);
}

bool validate_full_pipeline_plan(const FullPipelinePlan& plan, std::string* err) {
    if (!plan.strict_serial_vmm || plan.max_post_free_delta_mib != kMaxPostFreeDeltaMiB || plan.stages.size() != 4)
        return set_err(err, "invalid pipeline structural invariants");
    uint64_t max_stage = 0; std::string hit;
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        const auto& s = plan.stages[i];
        if (s.stage_index != i || contains_forbidden_quant_token(s.stage_name, &hit)) return set_err(err, "stage order or INT4 violation");
        for (const auto& mp : s.model_paths) if (contains_forbidden_quant_token(mp, &hit)) return set_err(err, "INT4 model path: " + hit);
        if (s.vram_budget_mib > s.vram_limit_mib || s.vram_budget_mib > kMaxStageVramSafeMiB || s.max_post_free_delta_mib > kMaxPostFreeDeltaMiB)
            return set_err(err, "stage VRAM ceiling exceeded: " + s.stage_id);
        if (s.enabled ? (!s.release_stage_on_exit || s.post_release_active_mib != 0 || s.vram_budget_mib == 0) : (s.vram_budget_mib != 0 || s.vmm_mapped_bytes != 0))
            return set_err(err, "stage release_stage() barrier invariant violated: " + s.stage_id);
        max_stage = std::max(max_stage, s.vram_budget_mib);
    }
    return (plan.peak_concurrent_vram_mib == max_stage && max_stage <= kMaxStageVramSafeMiB) ? true : set_err(err, "peak concurrent VRAM mismatch");
}

std::string format_pipeline_plan_json(const FullPipelinePlan& plan) {
    std::ostringstream os;
    os << "{\"version\":\"" << kH3CliVersion << "\",\"resolution\":\"" << resolution_mode_name(plan.resolution)
       << "\",\"video_vae_mode\":\"" << video_vae_mode_name(plan.video_vae_mode) << "\",\"reuse_kv\":" << (plan.reuse_kv ? "true" : "false")
       << ",\"steps\":" << plan.steps << ",\"dense_steps\":" << plan.dense_steps << ",\"strict_serial_vmm\":" << (plan.strict_serial_vmm ? "true" : "false")
       << ",\"lossless_verified\":" << (plan.lossless_verified ? "true" : "false") << ",\"peak_concurrent_vram_mib\":" << plan.peak_concurrent_vram_mib
       << ",\"cumulative_staged_vram_mib\":" << plan.cumulative_staged_vram_mib << ",\"max_safe_vram_mib\":" << plan.max_safe_vram_mib
       << ",\"max_post_free_delta_mib\":" << plan.max_post_free_delta_mib << ",\"out_path\":\"" << json_escape(plan.out_path) << "\",\"stages\":[";
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        const auto& s = plan.stages[i];
        if (i) os << ',';
        os << "{\"id\":\"" << s.stage_id << "\",\"name\":\"" << json_escape(s.stage_name) << "\",\"enabled\":" << (s.enabled ? "true" : "false")
           << ",\"vram_budget_mib\":" << s.vram_budget_mib << ",\"vram_limit_mib\":" << s.vram_limit_mib
           << ",\"vmm_mapped_bytes\":" << s.vmm_mapped_bytes << ",\"release_stage_on_exit\":" << (s.release_stage_on_exit ? "true" : "false")
           << ",\"post_release_active_mib\":" << s.post_release_active_mib << ",\"max_post_free_delta_mib\":" << s.max_post_free_delta_mib << "}";
    }
    os << "]}";
    return os.str();
}

std::string format_pipeline_plan_text(const FullPipelinePlan& plan) {
    std::ostringstream os;
    os << "[h3_cli] 4-Stage Serial VmmPool Plan (res=" << resolution_mode_name(plan.resolution)
       << ", peak=" << plan.peak_concurrent_vram_mib << " MiB <= " << plan.max_safe_vram_mib << " MiB)\n";
    for (const auto& s : plan.stages)
        os << "  Stage " << s.stage_id << " [" << (s.enabled ? "ON " : "OFF") << "] " << s.stage_name
           << " | budget=" << s.vram_budget_mib << "/" << s.vram_limit_mib << " MiB | release_stage=" << (s.release_stage_on_exit ? "yes" : "skip") << "\n";
    return os.str();
}

std::string format_parity_plan_text(const FullModeExecutionPlan& plan, const Tier1BridgeResult* probe_info) {
    std::ostringstream os;
    const auto& r = plan.request;
    const auto& v = plan.validated;
    os << "[H3 Tier-1 Parity Execution Plan]\n"
       << "  mode=" << models::h3::to_string(v.mode)
       << " canvas=" << v.aligned_width << "x" << v.aligned_height
       << " frames=" << v.temporal.frame_count
       << " twopass=" << (plan.is_twopass ? "true" : "false")
       << " lossless_only=true int4_rejected=true\n"
       << "  steps=" << r.steps << " dense_steps=" << r.dense_steps << " cfg=" << r.cfg
       << " shift_v=" << r.shift_v << " shift_a=" << r.shift_a
       << " video_vae_mode=" << r.video_vae_mode
       << " seed=" << r.seed << " loras=" << r.loras.size()
       << " keyframes=" << v.keyframes.size()
       << " refs=" << v.ref_blocks.size()
       << " ref_videos=" << r.ref_videos.size()
       << " ref_audios=" << r.ref_audios.size() << "\n";
    if (v.twopass_plan.has_value()) {
        const auto& tp = *v.twopass_plan;
        os << "  pass2: " << tp.stage2_width << "x" << tp.stage2_height
           << " steps=" << tp.stage2_sample_cfg.steps
           << " dense_steps=" << tp.stage2_sample_cfg.dense_steps
           << " denoise=" << tp.stage2_sample_cfg.denoise
           << " cfg=" << tp.stage2_cfg_plan.cfg_scale
           << " lock_audio=" << (tp.stage2_sample_cfg.lock_audio ? "true" : "false")
           << " turbo_loras=" << tp.stage2_loras.size() << "\n";
    }
    if (probe_info && probe_info->dit_probed_from_disk) {
        os << "  dit_probe: layers=" << probe_info->dit_probe.num_layers
           << " hidden=" << probe_info->dit_probe.hidden_size
           << " int8_convrot=" << (probe_info->dit_probe.has_int8_convrot ? "true" : "false") << "\n";
    }
    for (const auto& s : plan.stages) {
        os << "  Stage " << s.stage_code << " [" << (s.enabled ? "ON " : "OFF") << "] "
           << s.stage_name << " | est_peak=" << s.estimated_peak_mib
           << " MiB | post_free_gate<=" << s.post_free_gate_mib << " MiB\n";
    }
    os << "  plan_json: " << format_parity_plan_json(plan);
    return os.str();
}

int run_h3_cli(int argc, const char* const* argv) {
#ifdef R9700_HAVE_FULL_PIPELINE
    extern void register_h3_full_backend();
    register_h3_full_backend();
#endif
    if (argc <= 1) {
        std::cerr << "Error: missing arguments (expected render/serve/doctor or parity CLI flags)\n";
        print_usage();
        return kExitInvalidOrUnsafe;
    }
    const std::string first = argv[1] ? argv[1] : "";
    if (first == "--help" || first == "-h" || first == "help") {
        print_usage();
        return kExitOk;
    }
    if (first == "--version" || first == "-V" || first == "version") {
        std::cout << kH3CliVersion << "\n";
        return kExitOk;
    }
    if (first == "doctor" || first == "serve") {
        ParsedCli cli;
        std::string err;
        if (!parse_h3_cli(argc, argv, cli, &err)) {
            std::cerr << "Error: " << err << "\n";
            return kExitInvalidOrUnsafe;
        }
        if (cli.subcommand == CliSubcommand::Doctor) {
            std::vector<ModelArtifactCheck> models;
            const bool ok = discover_lossless_models(cli.doctor.models_dir, VideoVaeMode::Fp16, {}, true, true, models, &err);
            if (cli.doctor.json) {
                std::cout << "{\"ok\":" << (ok ? "true" : "false") << ",\"models_checked\":" << models.size()
                          << ",\"error\":\"" << json_escape(err) << "\"}\n";
            } else {
                std::cout << "[doctor] ok=" << (ok ? "true" : "false") << " models=" << models.size()
                          << (ok ? "" : (" err=" + err)) << "\n";
            }
            return ok ? kExitOk : kExitInvalidOrUnsafe;
        }
        std::cerr << "Error: 'h3_cli serve' is deprecated; run the standalone 'h3_server' binary "
                  << "(e.g. h3_server --host " << cli.serve.host << " --port " << cli.serve.port
                  << " --output-dir " << cli.serve.out_dir << " --models-dir " << cli.serve.models_dir << ").\n";
        return kExitGpuPipelineDisabled;
    }

    // Route render subcommand or direct Tier-1 parity flags through h3_parity_cli_args + Tier1ParityBridge.
    std::vector<std::string> raw_args;
    for (int i = 1; i < argc; ++i) {
        if (argv[i]) raw_args.emplace_back(argv[i]);
    }
    for (const auto& a : raw_args) {
        if (a == "--help" || a == "-h") {
            print_usage();
            return kExitOk;
        }
    }

    std::string err;
    ParityCliRequest req{};
    if (!parse_parity_cli_args(raw_args, req, &err)) {
        std::cerr << "Error: " << err << "\n";
        return kExitInvalidOrUnsafe;
    }

    Tier1BridgeConfig bcfg{};
    bcfg.probe_weights_on_disk = true;
    Tier1ParityBridge bridge(bcfg);
    FullModeExecutionPlan plan{};
    if (!bridge.build_and_validate_plan(req, plan, &err)) {
        std::cerr << "Error: " << err << "\n";
        return kExitInvalidOrUnsafe;
    }

    // Enforce read-only lossless safetensors header verification on available model files.
    {
        ModelPathOverrides ov{};
        ov.qwen3vl_path = plan.request.qwen_model_path;
        ov.dit_path = plan.request.dit_model_path;
        ov.upscaler_path = plan.request.upscaler_3d_path;
        ov.video_vae_path = plan.request.video_vae_path;
        ov.audio_vae_path = plan.request.audio_vae_path;
        const VideoVaeMode vmode = (plan.request.video_vae_mode == "int8") ? VideoVaeMode::Int8ConvRot : VideoVaeMode::Fp16;
        const bool require_disk = !(plan.request.plan_only || plan.request.dry_run);
        std::vector<ModelArtifactCheck> model_checks;
        if (!discover_lossless_models(plan.request.models_dir, vmode, ov, plan.is_twopass, require_disk, model_checks, &err)) {
            std::cerr << "Error: " << err << "\n";
            return kExitInvalidOrUnsafe;
        }
    }

    if (plan.request.plan_only || plan.request.dry_run) {
        Tier1BridgeResult probe_info{};
        std::string dit_path = plan.request.dit_model_path;
        if (dit_path.empty()) {
            const fs::path base(plan.request.models_dir);
            if (plan.validated.mode == models::h3::H3GenerationMode::FL2VA) {
                const fs::path unpruned = base / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors";
                dit_path = fs::exists(unpruned)
                    ? unpruned.string()
                    : (base / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors").string();
            } else if (plan.validated.mode == models::h3::H3GenerationMode::H3Image) {
                dit_path = (base / "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors").string();
            } else {
                dit_path = (base / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors").string();
            }
        }
        if (fs::exists(dit_path) && models::h3::probe_h3_dit_safetensors(dit_path, probe_info.dit_probe, nullptr)) {
            probe_info.dit_probed_from_disk = true;
        }
        if (plan.request.json_output) {
            std::cout << format_parity_plan_json(plan) << "\n";
        } else {
            std::cout << format_parity_plan_text(plan, &probe_info) << "\n";
        }
        return kExitOk;
    }

#ifdef R9700_HAVE_FULL_PIPELINE
    Tier1BridgeResult render_res{};
    const int rc = execute_full_h3_parity_render(plan, &render_res, &err);
    if (rc != kExitOk && !err.empty()) {
        std::cerr << "Error: " << err << "\n";
    }
    return rc;
#else
    std::cerr << "Error: live GPU render disabled without R9700_HAVE_FULL_PIPELINE; pass --plan-only or --dry-run.\n";
    return kExitGpuPipelineDisabled;
#endif
}

}  // namespace r9700::app

#ifndef R9700_H3_CLI_NO_MAIN
int main(int argc, char** argv) { return r9700::app::run_h3_cli(argc, argv); }
#endif
