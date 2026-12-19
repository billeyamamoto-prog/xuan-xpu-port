#include "app/h3_pipeline_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>

namespace r9700::app {
namespace {

std::mutex& gpu_serial_execution_mutex() { static std::mutex mu; return mu; }
std::mutex& backend_registry_mutex() { static std::mutex mu; return mu; }
std::optional<StageBackendCallbacks>& active_backends_slot() { static std::optional<StageBackendCallbacks> s; return s; }
std::atomic<uint64_t>& global_run_sequence() { static std::atomic<uint64_t> seq{0}; return seq; }
void set_err(std::string* err, const std::string& msg) { if (err) *err = msg; }

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

int classify_stage_order(const PipelineStagePlan& st, size_t fallback_idx) {
    const std::string id = lower_ascii(st.stage_id);
    if (id == "a" || id.rfind("a_", 0) == 0 || id.rfind("stage_a", 0) == 0) return 0;
    if (id == "b" || id.rfind("b_", 0) == 0 || id.rfind("stage_b", 0) == 0) return 1;
    if (id == "c" || id.rfind("c_", 0) == 0 || id.rfind("stage_c", 0) == 0) return 2;
    if (id == "d" || id.rfind("d_", 0) == 0 || id.rfind("stage_d", 0) == 0) return 3;
    return (id.empty() && fallback_idx < 4) ? static_cast<int>(fallback_idx) : -1;
}

const char* canonical_stage_tag(int ord) {
    static constexpr const char* kTags[4] = {"A", "B", "C", "D"};
    return (ord >= 0 && ord < 4) ? kTags[ord] : "?";
}

const StageRunFn* select_stage_fn(const StageBackendCallbacks& cb, int ord) {
    if (ord == 0) return &cb.run_stage_a_qwen;
    if (ord == 1) return &cb.run_stage_b_dit;
    if (ord == 2) return &cb.run_stage_c_upscale;
    if (ord == 3) return &cb.run_stage_d_vae_mux;
    return nullptr;
}

bool check_no_forbidden_quant(const RenderCliOptions& opts, const FullPipelinePlan* plan, std::string* err) {
    std::string hit;
    auto bad = [&](const std::string& s, const char* ctx) {
        if (!contains_forbidden_quant_token(s, &hit)) return false;
        set_err(err, std::string("forbidden lossy quantization token in ") + ctx + ": " + hit);
        return true;
    };
    for (const auto& f : {opts.models_dir, opts.out_path, opts.overrides.qwen3vl_path, opts.overrides.dit_path,
                          opts.overrides.upscaler_path, opts.overrides.video_vae_path, opts.overrides.audio_vae_path})
        if (bad(f, "options")) return false;
    for (const auto& r : opts.refs)
        if (bad(r, "ref path")) return false;
    if (!plan) return true;
    if (bad(plan->models_dir, "plan") || bad(plan->out_path, "plan")) return false;
    for (const auto& m : plan->models)
        if (bad(m.path, "model artifact") || bad(m.precision, "model precision")) return false;
    for (const auto& s : plan->stages)
        for (const auto& mp : s.model_paths)
            if (bad(mp, "stage model path")) return false;
    return true;
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

bool find_json_value_pos(const std::string& json, const std::string& key, size_t& val_pos) {
    const std::string needle = "\"" + key + "\"";
    for (size_t from = 0; from < json.size();) {
        const size_t kpos = json.find(needle, from);
        if (kpos == std::string::npos) return false;
        const size_t p = skip_ws(json, kpos + needle.size());
        if (p < json.size() && json[p] == ':') {
            val_pos = skip_ws(json, p + 1);
            return val_pos < json.size();
        }
        from = kpos + needle.size();
    }
    return false;
}

bool extract_json_string(const std::string& json, const std::string& key, bool& found, std::string& out) {
    found = false;
    size_t p = 0;
    if (!find_json_value_pos(json, key, p)) return true;
    found = true;
    if (json[p] != '"') return false;
    ++p;
    std::string res;
    while (p < json.size()) {
        const char c = json[p++];
        if (c == '"') { out = std::move(res); return true; }
        if (c != '\\') { res.push_back(c); continue; }
        if (p >= json.size()) return false;
        const char esc = json[p++];
        if (esc == '"' || esc == '\\' || esc == '/') res.push_back(esc);
        else if (esc == 'n') res.push_back('\n');
        else if (esc == 'r') res.push_back('\r');
        else if (esc == 't') res.push_back('\t');
        else return false;
    }
    return false;
}

bool extract_json_int64(const std::string& json, const std::string& key, bool& found, int64_t& out) {
    found = false;
    size_t p = 0;
    if (!find_json_value_pos(json, key, p)) return true;
    found = true;
    char* end = nullptr;
    const long long val = std::strtoll(json.c_str() + p, &end, 10);
    if (end == json.c_str() + p) return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool extract_json_uint64(const std::string& json, const std::string& key, bool& found, uint64_t& out) {
    found = false;
    size_t p = 0;
    if (!find_json_value_pos(json, key, p)) return true;
    found = true;
    if (json[p] == '-') return false;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(json.c_str() + p, &end, 10);
    if (end == json.c_str() + p) return false;
    out = static_cast<uint64_t>(val);
    return true;
}

bool extract_json_bool(const std::string& json, const std::string& key, bool& found, bool& out) {
    found = false;
    size_t p = 0;
    if (!find_json_value_pos(json, key, p)) return true;
    found = true;
    if (json.compare(p, 4, "true") == 0) { out = true; return true; }
    if (json.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

std::optional<StageBackendCallbacks> snapshot_active_backends() {
    std::lock_guard<std::mutex> lk(backend_registry_mutex());
    return active_backends_slot();
}

}  // namespace

void set_active_stage_backends(const StageBackendCallbacks* callbacks) {
    std::lock_guard<std::mutex> lk(backend_registry_mutex());
    if (!callbacks) active_backends_slot().reset();
    else active_backends_slot() = *callbacks;
}

bool has_active_stage_backends() { return snapshot_active_backends().has_value(); }
std::mutex& shared_gpu_serial_mutex() { return gpu_serial_execution_mutex(); }

bool parse_render_job_request_json(const std::string& req_json, const std::string& out_path,
                                   RenderCliOptions& out_opts, bool* out_require_disk_files, std::string* err) {
    const size_t b = skip_ws(req_json, 0);
    size_t e = req_json.size();
    while (e > b && std::isspace(static_cast<unsigned char>(req_json[e - 1]))) --e;
    if (b >= e || req_json[b] != '{' || req_json[e - 1] != '}') {
        set_err(err, "invalid JSON request: expected JSON object");
        return false;
    }
    std::string hit;
    if (contains_forbidden_quant_token(req_json, &hit) || contains_forbidden_quant_token(out_path, &hit)) {
        set_err(err, "INT4/lossy quantization strictly forbidden in render job: " + hit);
        return false;
    }
    if (out_path.empty()) { set_err(err, "render job out_path must not be empty"); return false; }

    RenderCliOptions opts;
    opts.out_path = out_path;
    bool found = false;
    std::string s_val;
    if (!extract_json_string(req_json, "prompt", found, s_val) || !found || s_val.empty()) {
        set_err(err, "render job JSON requires non-empty string 'prompt'");
        return false;
    }
    opts.prompt_raw = opts.prompt_text = s_val;

    if (!extract_json_string(req_json, "resolution", found, s_val)) { set_err(err, "invalid 'resolution'"); return false; }
    if (found) {
        const std::string rl = lower_ascii(s_val);
        if (rl == "544p") opts.resolution = ResolutionMode::Res544p;
        else if (rl == "1088p") opts.resolution = ResolutionMode::Res1088p;
        else if (rl == "544p+1088p" || rl == "544p_plus_1088p") opts.resolution = ResolutionMode::Res544pPlus1088p;
        else { set_err(err, "unsupported resolution mode: " + s_val); return false; }
    }

    int64_t i_val = 0;
    if (!extract_json_int64(req_json, "steps", found, i_val) || (found && (i_val <= 0 || i_val > 500))) {
        set_err(err, "invalid or out-of-range 'steps' field in JSON");
        return false;
    }
    if (found) opts.steps = static_cast<int32_t>(i_val);

    uint64_t u_val = 0;
    if (!extract_json_uint64(req_json, "seed", found, u_val)) { set_err(err, "invalid 'seed'"); return false; }
    if (found) opts.seed = u_val;

    if (!extract_json_string(req_json, "video_vae_mode", found, s_val)) { set_err(err, "invalid 'video_vae_mode'"); return false; }
    if (found) {
        const std::string vl = lower_ascii(s_val);
        if (vl == "fp16") opts.video_vae_mode = VideoVaeMode::Fp16;
        else if (vl == "int8_convrot" || vl == "int8-convrot" || vl == "int8") opts.video_vae_mode = VideoVaeMode::Int8ConvRot;
        else { set_err(err, "unsupported video_vae_mode: " + s_val); return false; }
    }

    const std::pair<const char*, std::string*> str_fields[] = {
        {"models_dir", &opts.models_dir}, {"qwen3vl_path", &opts.overrides.qwen3vl_path},
        {"dit_path", &opts.overrides.dit_path}, {"upscaler_path", &opts.overrides.upscaler_path},
        {"video_vae_path", &opts.overrides.video_vae_path}, {"audio_vae_path", &opts.overrides.audio_vae_path},
    };
    for (const auto& kv : str_fields) {
        if (!extract_json_string(req_json, kv.first, found, s_val)) {
            set_err(err, std::string("invalid string field in JSON: ") + kv.first);
            return false;
        }
        if (found && (!s_val.empty() || std::string(kv.first) != "models_dir")) *kv.second = s_val;
    }

    bool req_disk = false;
    if (!extract_json_bool(req_json, "require_disk_files", found, req_disk)) {
        set_err(err, "invalid 'require_disk_files' field in JSON");
        return false;
    }
    if (out_require_disk_files && found) *out_require_disk_files = req_disk;
    out_opts = std::move(opts);
    return true;
}

bool run_staged_pipeline(const RenderCliOptions& opts, const FullPipelinePlan& plan,
                         const StageBackendCallbacks& callbacks, PipelineRunReport& report, std::string* err) {
    std::lock_guard<std::mutex> serial_gpu_lock(gpu_serial_execution_mutex());
    report = PipelineRunReport{};
    report.run_sequence = ++global_run_sequence();

    if (!check_no_forbidden_quant(opts, &plan, err) || !validate_full_pipeline_plan(plan, err)) return false;
    if (!plan.strict_serial_vmm || plan.stages.size() != 4) {
        set_err(err, "pipeline plan must enforce strict_serial_vmm across exactly 4 stages (A..D)");
        return false;
    }
    if (!callbacks.release_stage_vmm || !callbacks.query_vram_delta_mib) {
        set_err(err, "StageBackendCallbacks missing release_stage_vmm or query_vram_delta_mib");
        return false;
    }
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        const int ord = classify_stage_order(plan.stages[i], i);
        if (ord != static_cast<int>(i)) {
            set_err(err, "pipeline stages out of strict A->B->C->D order at index " + std::to_string(i));
            return false;
        }
        if (plan.stages[i].enabled && (!select_stage_fn(callbacks, ord) || !(*select_stage_fn(callbacks, ord)))) {
            set_err(err, std::string("missing backend callback for Stage ") + canonical_stage_tag(ord));
            return false;
        }
    }

    const uint64_t plan_delta_cap = std::min<uint64_t>(plan.max_post_free_delta_mib, kMaxPostFreeDeltaMiB);
    for (size_t i = 0; i < plan.stages.size(); ++i) {
        const auto& stage = plan.stages[i];
        const std::string tag = canonical_stage_tag(static_cast<int>(i));
        StageExecResult rec{tag, stage.stage_index, stage.enabled, false, false, false, 0, 0.0};
        if (!stage.enabled) { report.stage_results.push_back(std::move(rec)); continue; }

        const auto t0 = std::chrono::steady_clock::now();
        rec.executed = true;
        report.executed_stage_ids.push_back(tag);

        bool stage_ok = false, rel_ok = false;
        std::string stage_err, rel_err;
        try { stage_ok = (*select_stage_fn(callbacks, static_cast<int>(i)))(opts, plan, stage, &stage_err); }
        catch (const std::exception& ex) { stage_err = std::string("exception: ") + ex.what(); }
        catch (...) { stage_err = "unknown stage exception"; }

        try { rel_ok = callbacks.release_stage_vmm(stage, &rel_err); }
        catch (const std::exception& ex) { rel_err = std::string("release exception: ") + ex.what(); }
        catch (...) { rel_err = "unknown release exception"; }
        rec.vmm_released = rel_ok;
        if (rel_ok) report.released_stage_ids.push_back(tag);

        uint64_t delta_mib = std::numeric_limits<uint64_t>::max();
        try { delta_mib = callbacks.query_vram_delta_mib(stage); }
        catch (...) { rel_ok = false; if (rel_err.empty()) rel_err = "query_vram_delta_mib threw exception"; }
        rec.post_free_delta_mib = delta_mib;
        report.max_observed_delta_mib = std::max(report.max_observed_delta_mib, delta_mib);
        rec.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const uint64_t stage_cap = stage.max_post_free_delta_mib > 0
                                       ? std::min<uint64_t>(plan_delta_cap, stage.max_post_free_delta_mib)
                                       : plan_delta_cap;
        if (!stage_ok || !rel_ok || delta_mib > stage_cap) {
            report.stage_results.push_back(std::move(rec));
            std::string fail_msg;
            if (!stage_ok) fail_msg = "Stage " + tag + " failed: " + (stage_err.empty() ? "returned false" : stage_err);
            else if (!rel_ok) fail_msg = "Stage " + tag + " VMM release failed: " + rel_err;
            else fail_msg = "Stage " + tag + " post-free VRAM delta " + std::to_string(delta_mib) +
                            " MiB exceeds ceiling " + std::to_string(stage_cap) + " MiB";
            std::fprintf(stderr, "[H3-STAGE-ERROR] %s\n", fail_msg.c_str());
            set_err(err, fail_msg);
            return false;
        }
        rec.succeeded = true;
        report.stage_results.push_back(std::move(rec));
    }
    report.completed = true;
    return true;
}

int execute_full_h3_render(const RenderCliOptions& opts, const FullPipelinePlan& plan, std::string* err) {
    std::string local_err;
    std::string* ep = err ? err : &local_err;
    if (!check_no_forbidden_quant(opts, &plan, ep)) {
        std::fprintf(stderr, "[H3-RENDER-ERROR] %s\n", ep->c_str());
        return kExitInvalidOrUnsafe;
    }
    const auto cb = snapshot_active_backends();
    if (!cb.has_value()) {
        set_err(ep, "no active stage backends registered (CPU-only default hook)");
        std::fprintf(stderr, "[H3-RENDER-ERROR] %s\n", ep->c_str());
        return kExitGpuPipelineDisabled;
    }
    PipelineRunReport report;
    if (!run_staged_pipeline(opts, plan, *cb, report, ep)) {
        std::fprintf(stderr, "[H3-RENDER-ERROR] %s\n", ep->c_str());
        return kExitInvalidOrUnsafe;
    }
    return kExitOk;
}

int execute_full_h3_serve(const ServeCliOptions& opts, std::string* err) {
    std::string hit;
    if (contains_forbidden_quant_token(opts.models_dir, &hit) || contains_forbidden_quant_token(opts.out_dir, &hit)) {
        set_err(err, "forbidden lossy quantization token in serve options: " + hit);
        return kExitInvalidOrUnsafe;
    }
    const auto cb = snapshot_active_backends();
    if (!cb.has_value() || !cb->run_serve_loop) { set_err(err, "no active serve loop backend registered"); return kExitGpuPipelineDisabled; }
    return cb->run_serve_loop(opts, err);
}

bool execute_full_h3_render_job(const std::string& req_json, const std::string& out_path, std::string* err) {
    const auto cb = snapshot_active_backends();
    bool require_disk = cb.has_value() ? cb->require_disk_files_in_job : false;
    RenderCliOptions opts;
    FullPipelinePlan plan;
    if (!parse_render_job_request_json(req_json, out_path, opts, &require_disk, err)) return false;
    if (!build_full_pipeline_plan(opts, require_disk, plan, err)) return false;
    if (!cb.has_value()) { set_err(err, "no active stage backends registered for render job"); return false; }
    PipelineRunReport report;
    return run_staged_pipeline(opts, plan, *cb, report, err);
}

}  // namespace r9700::app
