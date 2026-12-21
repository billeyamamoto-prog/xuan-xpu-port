#include "app/h3_parity_cli_args.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace r9700::app {
namespace {

using namespace r9700::models::h3;

void set_err(std::string* err, std::string msg) { if (err != nullptr) *err = std::move(msg); }

std::string trim_copy(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}
bool parse_i64(std::string_view sv, int64_t& out) {
    std::string s = trim_copy(sv); char* ep = nullptr;
    if (s.empty()) return false;
    long long v = std::strtoll(s.c_str(), &ep, 10);
    if (ep == s.c_str() || *ep != '\0') return false;
    out = static_cast<int64_t>(v); return true;
}
bool parse_i32(std::string_view sv, int32_t& out) {
    int64_t v = 0;
    if (!parse_i64(sv, v) || v < -2147483647LL || v > 2147483647LL) return false;
    out = static_cast<int32_t>(v); return true;
}
bool parse_f32(std::string_view sv, float& out) {
    std::string s = trim_copy(sv); char* ep = nullptr;
    if (s.empty()) return false;
    float v = std::strtof(s.c_str(), &ep);
    if (ep == s.c_str() || *ep != '\0' || !std::isfinite(v)) return false;
    out = v; return true;
}

bool apply_res_preset(std::string_view val, ParityCliRequest& req, std::string* err) {
    std::string s = trim_copy(val);
    if (s == "544p") { req.width = 960; req.height = 544; req.twopass = false; }
    else if (s == "1088p") { req.width = 1920; req.height = 1088; req.twopass = false; }
    else if (s == "544p+1088p" || s == "twopass_1088p") { req.width = 960; req.height = 544; req.twopass = true; }
    else { set_err(err, "unsupported resolution preset: " + s); return false; }
    req.width_explicit = req.height_explicit = true; return true;
}

bool apply_ref_img_size(std::string_view raw, ParityCliRequest& req, std::string* err) {
    int32_t px = 0;
    if (parse_i32(raw, px)) {
        if (px < H3_CANVAS_MULTIPLE || (px % H3_CANVAS_MULTIPLE) != 0 || px > H3_REF_IMAGE_MAX_SHORT_EDGE) {
            set_err(err, "--ref-image-size int must be 32-aligned in [32, 2048]"); return false;
        }
        req.ref_image_size_px = px; req.ref_image_size_mode = H3RefImageSizeMode::Max; return true;
    }
    req.ref_image_size_px = 0; return parse_h3_ref_image_size_mode(raw, req.ref_image_size_mode, err);
}

std::string json_esc(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    for (unsigned char c : sv) {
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

struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    bool b = false; double n = 0.0; std::string s;
    std::vector<JVal> a, vals; std::vector<std::string> keys;
    const JVal* get(std::string_view key) const {
        for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == key) return &vals[i];
        return nullptr;
    }
};

struct JParser {
    std::string_view src; size_t p = 0;
    void ws() { while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p; }
    bool str(std::string& out, std::string* err) {
        if (p >= src.size() || src[p] != '"') { set_err(err, "expected JSON string"); return false; }
        ++p; out.clear();
        while (p < src.size()) {
            char c = src[p++];
            if (c == '"') return true;
            if (c == '\\' && p < src.size()) {
                char e = src[p++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    if (p + 4 > src.size()) { set_err(err, "short \\u escape"); return false; }
                    uint32_t cp = 0;
                    for (size_t k = 0; k < 4; ++k) {
                        char hc = src[p++];
                        cp <<= 4;
                        if (hc >= '0' && hc <= '9') cp |= static_cast<uint32_t>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') cp |= static_cast<uint32_t>(hc - 'a' + 10);
                        else if (hc >= 'A' && hc <= 'F') cp |= static_cast<uint32_t>(hc - 'A' + 10);
                        else { set_err(err, "invalid \\u hex escape"); return false; }
                    }
                    if (cp == 0) { set_err(err, "embedded NUL forbidden in JSON string"); return false; }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                } else { set_err(err, "bad JSON escape"); return false; }
            } else if (static_cast<unsigned char>(c) < 0x20) {
                set_err(err, "unescaped control char in JSON string"); return false;
            } else out.push_back(c);
        }
        set_err(err, "unterminated JSON string"); return false;
    }
    bool val(JVal& v, std::string* err) {
        ws(); if (p >= src.size()) { set_err(err, "JSON EOF"); return false; }
        char c = src[p];
        if (c == '"') { v.k = JVal::Str; return str(v.s, err); }
        if (c == '{') {
            v.k = JVal::Obj; ++p; ws();
            if (p < src.size() && src[p] == '}') { ++p; return true; }
            while (p < src.size()) {
                std::string key; ws(); if (!str(key, err)) return false;
                ws(); if (p >= src.size() || src[p++] != ':') { set_err(err, "expected ':'"); return false; }
                JVal ch; if (!val(ch, err)) return false;
                v.keys.push_back(std::move(key)); v.vals.push_back(std::move(ch)); ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == '}') { ++p; return true; }
                break;
            }
            set_err(err, "bad JSON object"); return false;
        }
        if (c == '[') {
            v.k = JVal::Arr; ++p; ws();
            if (p < src.size() && src[p] == ']') { ++p; return true; }
            while (p < src.size()) {
                JVal el; if (!val(el, err)) return false;
                v.a.push_back(std::move(el)); ws();
                if (p < src.size() && src[p] == ',') { ++p; continue; }
                if (p < src.size() && src[p] == ']') { ++p; return true; }
                break;
            }
            set_err(err, "bad JSON array"); return false;
        }
        if (src.substr(p, 4) == "true") { v.k = JVal::Bool; v.b = true; p += 4; return true; }
        if (src.substr(p, 5) == "false") { v.k = JVal::Bool; v.b = false; p += 5; return true; }
        if (src.substr(p, 4) == "null") { v.k = JVal::Null; p += 4; return true; }
        char* ep = nullptr; std::string tail(src.substr(p));
        double d = std::strtod(tail.c_str(), &ep);
        if (ep == tail.c_str() || !std::isfinite(d)) { set_err(err, "bad JSON token"); return false; }
        v.k = JVal::Num; v.n = d; p += static_cast<size_t>(ep - tail.c_str()); return true;
    }
};

bool apply_kv_option(std::string_view f, std::string_view v, ParityCliRequest& r, std::string* err, bool from_http_json) {
    if (f == "--mode") { r.mode_explicit = true; return parse_h3_generation_mode(v, r.mode, err); }
    if (f == "--resolution") return apply_res_preset(v, r, err);
    if (f == "--width") { r.width_explicit = true; return parse_i32(v, r.width); }
    if (f == "--height") { r.height_explicit = true; return parse_i32(v, r.height); }
    if (f == "--pass2-width") return parse_i32(v, r.pass2_width);
    if (f == "--pass2-height") return parse_i32(v, r.pass2_height);
    if (f == "--frames" || f == "--length") { r.frames_explicit = true; return parse_i32(v, r.frames); }
    if (f == "--seed") return parse_i64(v, r.seed);
    if (f == "--pass2-seed") return parse_i64(v, r.pass2_seed_override);
    if (f == "--steps") return parse_i32(v, r.steps);
    if (f == "--pass2-steps") return parse_i32(v, r.pass2_steps);
    if (f == "--dense-steps") return parse_i32(v, r.dense_steps) && r.dense_steps >= 0;
    if (f == "--pass2-dense-steps") return parse_i32(v, r.pass2_dense_steps) && r.pass2_dense_steps >= 0;
    if (f == "--text-len") return parse_i32(v, r.text_len);
    if (f == "--neg-text-len") return parse_i32(v, r.neg_text_len);
    if (f == "--denoise") return parse_f32(v, r.denoise);
    if (f == "--pass2-denoise") return parse_f32(v, r.pass2_denoise);
    if (f == "--cfg") return parse_f32(v, r.cfg);
    if (f == "--pass2-cfg") return parse_f32(v, r.pass2_cfg);
    if (f == "--shift-v") return parse_f32(v, r.shift_v);
    if (f == "--shift-a") return parse_f32(v, r.shift_a);
    if (f == "--spark-topk") return parse_f32(v, r.spark_topk);
    if (f == "--reuse-kv") { r.reuse_kv = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--lock-audio") { r.lock_audio = (v == "1" || v == "true"); return v == "0" || v == "1" || v == "false" || v == "true"; }
    if (f == "--ref-video-audio") {
        if (v == "auto") { r.ref_video_audio = -1; return true; }
        if (v == "1" || v == "true") { r.ref_video_audio = 1; return true; }
        if (v == "0" || v == "false") { r.ref_video_audio = 0; return true; }
        return false;
    }
    if (f == "--lora" || f == "--pass2-lora" || f == "--turbo-lora") {
        H3LoraSpec sp; if (!parse_h3_lora_spec(v, sp, err)) return false;
        if (f == "--turbo-lora") sp.is_turbo = true;
        (f == "--lora" ? r.loras : r.pass2_loras).push_back(std::move(sp)); return true;
    }
    if (f == "--first-frame") { r.first_frame_path = std::string(v); return !v.empty(); }
    if (f == "--last-frame") { r.last_frame_path = std::string(v); return !v.empty(); }
    if (f == "--guide") { ParityGuideCliItem g; if (!parse_parity_guide_arg(v, g, err)) return false; r.guides.push_back(std::move(g)); return true; }
    if (f == "--ref-image" || f == "--ref") { if (v.empty()) return false; r.ref_images.emplace_back(v); return true; }
    if (f == "--refs") {
        if (v.empty()) return false;
        for (size_t st = 0; st <= v.size();) {
            size_t cm = v.find(',', st);
            std::string_view it = (cm == std::string_view::npos) ? v.substr(st) : v.substr(st, cm - st);
            if (it.empty()) { set_err(err, "empty item in --refs"); return false; }
            r.ref_images.emplace_back(it);
            if (cm == std::string_view::npos) break;
            st = cm + 1;
        }
        return true;
    }
    if (f == "--ref-video") { if (v.empty()) return false; r.ref_videos.push_back({std::string(v), 0, 0, 0, false, 0}); return true; }
    if (f == "--ref-audio") { if (v.empty()) return false; r.ref_audios.push_back({std::string(v), 0}); return true; }
    if (f == "--ref-image-size") return apply_ref_img_size(v, r, err);
    if (f == "--prompt" || f == "-p") {
        const bool is_at_file_candidate =
            !v.empty() && v[0] == '@' && v.find(' ') == std::string_view::npos &&
            !v.starts_with("@image_") && !v.starts_with("@video_") && !v.starts_with("@audio_");
        if (from_http_json && is_at_file_candidate) {
            set_err(err, "@file prompt expansion is forbidden in HTTP requests");
            return false;
        }
        if (!from_http_json && v.size() > 1 && is_at_file_candidate) {
            std::ifstream pf(std::string(v.substr(1)));
            if (!pf.is_open()) { set_err(err, "cannot open prompt file: " + std::string(v)); return false; }
            std::ostringstream ss; ss << pf.rdbuf(); r.prompt = ss.str();
            return !r.prompt.empty();
        }
        r.prompt = std::string(v); return true;
    }
    if (f == "--negative-prompt" || f == "--neg-prompt") { r.negative_prompt = std::string(v); return true; }
    if (f == "--out" || f == "-o") { r.out_path = std::string(v); return !v.empty(); }
    if (f == "--video-vae-mode") {
        std::string m = trim_copy(v);
        for (char& ch : m) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (m == "int8_convrot" || m == "int8-convrot") m = "int8";
        if (m != "fp16" && m != "int8") { set_err(err, "unsupported --video-vae-mode: " + m); return false; }
        r.video_vae_mode = m; return true;
    }
    if (f == "--models-dir" || f == "--tokenizer-dir" || f == "--dit-model" || f == "--qwen-model" ||
        f == "--video-vae" || f == "--audio-vae" || f == "--image-vae" || f == "--upscaler-3d") {
        if (from_http_json) {
            set_err(err, "model/directory path override is forbidden in HTTP requests: " + std::string(f));
            return false;
        }
        if (f == "--models-dir") { r.models_dir = std::string(v); return !v.empty(); }
        if (f == "--tokenizer-dir") { r.tokenizer_dir = std::string(v); return !v.empty(); }
        if (f == "--dit-model") { r.dit_model_path = std::string(v); return true; }
        if (f == "--qwen-model") { r.qwen_model_path = std::string(v); return true; }
        if (f == "--video-vae") { r.video_vae_path = std::string(v); return true; }
        if (f == "--audio-vae") { r.audio_vae_path = std::string(v); return true; }
        if (f == "--image-vae") { r.image_vae_path = std::string(v); return true; }
        if (f == "--upscaler-3d") { r.upscaler_3d_path = std::string(v); return true; }
    }
    set_err(err, "unknown CLI option: " + std::string(f)); return false;
}

} // namespace

bool is_strict_h3_video_frame_count(int32_t frames) noexcept { return frames >= 5 && ((frames - 5) % 17) == 0; }

bool parse_parity_guide_arg(std::string_view raw, ParityGuideCliItem& out_item, std::string* err) {
    std::string s = trim_copy(raw); size_t c1 = s.find(':'); int32_t idx = 0;
    if (c1 == std::string::npos || c1 == 0 || c1 + 1 >= s.size() || !parse_i32(std::string_view(s).substr(0, c1), idx)) {
        set_err(err, "--guide must be <frame_idx:img_path[:strength]>"); return false;
    }
    std::string rest = s.substr(c1 + 1); float strength = 1.0f;
    if (size_t c2 = rest.rfind(':'); c2 != std::string::npos && c2 > 0 && c2 + 1 < rest.size()) {
        float ps = 1.0f; if (parse_f32(std::string_view(rest).substr(c2 + 1), ps)) { strength = ps; rest.resize(c2); }
    }
    if (rest.empty() || strength < 0.0f || strength > 1.0f) {
        set_err(err, "invalid guide path or strength in: " + s); return false;
    }
    out_item = {idx, rest, strength, 1, false, false}; return true;
}

bool parse_parity_cli_args(std::span<const std::string> args, ParityCliRequest& out_req, std::string* err, bool from_http_json) {
    ParityCliRequest req{};
    for (size_t i = 0; i < args.size(); ++i) {
        std::string a = args[i];
        if (i == 0 && (a == "render" || a == "h3_cli")) continue;
        if (a == "--twopass" || a == "--two-pass") { req.twopass = true; continue; }
        if (a == "--lock-audio") {
            req.lock_audio = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.lock_audio = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--reuse-kv") {
            req.reuse_kv = true;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true")) {
                req.reuse_kv = (args[++i] == "1" || args[i] == "true");
            }
            continue;
        }
        if (a == "--ref-video-audio") {
            req.ref_video_audio = 1;
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1" || args[i + 1] == "false" || args[i + 1] == "true" || args[i + 1] == "auto")) {
                const std::string& nv = args[++i];
                req.ref_video_audio = (nv == "auto") ? -1 : ((nv == "1" || nv == "true") ? 1 : 0);
            }
            continue;
        }
        if (a == "--plan-only") { req.plan_only = true; continue; }
        if (a == "--dry-run") { req.dry_run = true; continue; }
        if (a == "--json") { req.json_output = true; continue; }
        std::string flag = a, val;
        if (size_t eq = a.find('='); eq != std::string::npos && a.rfind("--", 0) == 0) {
            flag = a.substr(0, eq); val = a.substr(eq + 1);
        } else {
            if (i + 1 >= args.size()) { set_err(err, "missing value for " + flag); return false; }
            val = args[++i];
        }
        if (!apply_kv_option(flag, val, req, err, from_http_json)) {
            if (err && err->empty()) set_err(err, "invalid value for " + flag + ": " + val);
            return false;
        }
    }
    out_req = std::move(req); return true;
}

bool parse_parity_cli_argv(int argc, const char* const* argv, ParityCliRequest& out_req, std::string* err) {
    std::vector<std::string> args;
    for (int i = 1; i < argc && argv; ++i) if (argv[i]) args.emplace_back(argv[i]);
    return parse_parity_cli_args(args, out_req, err, false);
}

bool parse_server_parity_request_json(std::string_view json_body, ParityCliRequest& out_req, std::string* err, bool from_http_json) {
    JVal root; JParser jp{json_body, 0};
    if (!jp.val(root, err) || (jp.ws(), jp.p != json_body.size()) || root.k != JVal::Obj) {
        if (err && err->empty()) set_err(err, "invalid JSON request object");
        return false;
    }
    std::vector<std::string> synth;
    auto push_opt = [&](const std::string& f, const std::string& v) { synth.push_back(f); synth.push_back(v); };
    auto to_flag = [](std::string k) {
        if (k == "out_path") return std::string("--out");
        if (k == "dit_model_path") return std::string("--dit-model");
        if (k == "qwen_model_path") return std::string("--qwen-model");
        if (k == "video_vae_path") return std::string("--video-vae");
        if (k == "audio_vae_path") return std::string("--audio-vae");
        if (k == "image_vae_path") return std::string("--image-vae");
        if (k == "upscaler_3d_path") return std::string("--upscaler-3d");
        if (k == "first_frame_path") return std::string("--first-frame");
        if (k == "last_frame_path") return std::string("--last-frame");
        for (char& ch : k) if (ch == '_') ch = '-';
        return "--" + k;
    };
    for (size_t idx = 0; idx < root.keys.size(); ++idx) {
        const std::string& k = root.keys[idx]; const JVal& v = root.vals[idx];
        if (v.k == JVal::Null) continue;
        if (k == "twopass" || k == "two_pass" || k == "lock_audio" || k == "reuse_kv" || k == "ref_video_audio" || k == "plan_only" || k == "dry_run") {
            if (v.k != JVal::Bool) { set_err(err, k + " must be bool"); return false; }
            if (k == "lock_audio" || k == "reuse_kv" || k == "ref_video_audio") {
                push_opt(to_flag(k), v.b ? "1" : "0");
            } else if (v.b) {
                synth.push_back(k == "two_pass" ? "--two-pass" : to_flag(k));
            }
        } else if (k == "ref_image_size") {
            if (v.k == JVal::Num) push_opt("--ref-image-size", std::to_string(static_cast<int32_t>(v.n)));
            else if (v.k == JVal::Str) push_opt("--ref-image-size", v.s);
            else { set_err(err, "bad ref_image_size"); return false; }
        } else if (v.k == JVal::Str) {
            push_opt(to_flag(k), v.s);
        } else if (v.k == JVal::Num) {
            bool is_int = (k == "width" || k == "height" || k == "frames" || k == "length" || k == "seed" ||
                           k == "steps" || k == "pass2_steps" || k == "dense_steps" || k == "pass2_dense_steps" ||
                           k == "pass2_width" || k == "pass2_height" || k == "pass2_seed" ||
                           k == "text_len" || k == "neg_text_len");
            if (is_int && std::floor(v.n) != v.n) { set_err(err, k + " must be integer"); return false; }
            push_opt(to_flag(k), is_int ? std::to_string(static_cast<int64_t>(v.n)) : std::to_string(v.n));
        } else if (k == "loras" || k == "pass2_loras") {
            if (v.k != JVal::Arr) { set_err(err, k + " must be array"); return false; }
            std::string lf = (k == "loras") ? "--lora" : "--pass2-lora";
            for (const auto& el : v.a) {
                if (el.k == JVal::Str) push_opt(lf, el.s);
                else if (el.k == JVal::Obj && el.get("path") && el.get("path")->k == JVal::Str) {
                    double st = (el.get("strength") && el.get("strength")->k == JVal::Num) ? el.get("strength")->n : 1.0;
                    push_opt(lf, el.get("path")->s + ":" + std::to_string(st));
                } else { set_err(err, "bad lora entry"); return false; }
            }
        } else if (k == "guides") {
            if (v.k != JVal::Arr) { set_err(err, "guides must be array"); return false; }
            for (const auto& el : v.a) {
                if (el.k == JVal::Str) push_opt("--guide", el.s);
                else if (el.k == JVal::Obj && el.get("frame_idx") && el.get("path")) {
                    double st = (el.get("strength") && el.get("strength")->k == JVal::Num) ? el.get("strength")->n : 1.0;
                    push_opt("--guide", std::to_string(static_cast<int32_t>(el.get("frame_idx")->n)) + ":" + el.get("path")->s + ":" + std::to_string(st));
                } else { set_err(err, "bad guide entry"); return false; }
            }
        } else if (k == "ref_images" || k == "ref_videos" || k == "ref_audios") {
            if (v.k != JVal::Arr) { set_err(err, k + " must be array"); return false; }
            std::string rf = k == "ref_images" ? "--ref-image" : (k == "ref_videos" ? "--ref-video" : "--ref-audio");
            for (const auto& el : v.a) { if (el.k != JVal::Str) return false; push_opt(rf, el.s); }
        } else {
            set_err(err, "unsupported JSON field: " + k); return false;
        }
    }
    return parse_parity_cli_args(synth, out_req, err, from_http_json);
}

bool build_full_mode_execution_plan(const ParityCliRequest& in_req, FullModeExecutionPlan& out_plan, std::string* err) {
    ParityCliRequest req = in_req;
    if (req.twopass && !req.width_explicit && !req.height_explicit) { req.width = 960; req.height = 544; }
    bool has_guides = !req.first_frame_path.empty() || !req.last_frame_path.empty() || !req.guides.empty();
    bool has_refs = !req.ref_images.empty() || !req.ref_videos.empty() || !req.ref_audios.empty();
    if (!req.mode_explicit) req.mode = has_guides ? H3GenerationMode::FL2VA : (has_refs ? H3GenerationMode::Ref2VA : H3GenerationMode::T2VA);
    if (req.mode != H3GenerationMode::H3Image && !is_strict_h3_video_frame_count(req.frames)) {
        set_err(err, "video frames must satisfy 17k + 5 >= 5 (got " + std::to_string(req.frames) + ")"); return false;
    }
    auto clean_p = [&](std::string_view p, const char* tag) -> bool {
        std::string hit;
        if (!p.empty() && contains_forbidden_quant_token(p, &hit)) {
            set_err(err, std::string("forbidden quant '") + hit + "' in " + tag + ": " + std::string(p)); return false;
        }
        return true;
    };
    if (!clean_p(req.models_dir, "models-dir") || !clean_p(req.dit_model_path, "dit-model") ||
        !clean_p(req.qwen_model_path, "qwen-model") || !clean_p(req.video_vae_path, "video-vae") ||
        !clean_p(req.audio_vae_path, "audio-vae") || !clean_p(req.image_vae_path, "image-vae") ||
        !clean_p(req.upscaler_3d_path, "upscaler")) {
        return false;
    }
    for (const auto& l : req.loras) if (!clean_p(l.path, "lora")) return false;
    for (const auto& l : req.pass2_loras) if (!clean_p(l.path, "pass2-lora")) return false;

    H3FullModeSpec sp{};
    sp.mode = req.mode; sp.width = req.width; sp.height = req.height; sp.auto_align_canvas = false;
    sp.length = req.frames; sp.seed = req.seed; sp.steps = req.steps; sp.denoise = req.denoise;
    sp.cfg = req.cfg; sp.prompt = req.prompt; sp.negative_prompt = req.negative_prompt;
    sp.text_len = std::max<int32_t>(1, req.text_len); sp.neg_text_len = std::max<int32_t>(1, req.neg_text_len);
    sp.shift_v = req.shift_v; sp.shift_a = req.shift_a; sp.dense_steps = req.dense_steps;
    sp.spark_topk = req.spark_topk; sp.reuse_kv = req.reuse_kv; sp.lock_audio = req.lock_audio;
    sp.loras = (!req.twopass && req.loras.empty()) ? req.pass2_loras : req.loras;
    sp.dit_model_path = req.dit_model_path; sp.qwen_model_path = req.qwen_model_path;
    sp.video_vae_path = req.video_vae_path; sp.audio_vae_path = req.audio_vae_path; sp.image_vae_path = req.image_vae_path;
    sp.ref_image_size = req.ref_image_size_mode;
    if (!req.first_frame_path.empty()) sp.guides.push_back(H3GuideSpec::first_frame());
    if (!req.last_frame_path.empty()) sp.guides.push_back(H3GuideSpec::last_frame());
    for (const auto& g : req.guides) { if (g.media_path.empty()) { set_err(err, "empty guide media_path"); return false; } sp.guides.push_back(H3GuideSpec::add_guide(g.frame_idx, std::max<int32_t>(1, g.pixel_frames), 0)); }
    int32_t iw = req.ref_image_size_px > 0 ? req.ref_image_size_px : (req.width > 0 ? req.width : 1024);
    int32_t ih = req.ref_image_size_px > 0 ? req.ref_image_size_px : (req.height > 0 ? req.height : 1024);
    for (size_t i = 0; i < req.ref_images.size(); ++i) sp.ref_images.push_back({iw, ih, nullptr, 0});
    for (const auto& vd : req.ref_videos) sp.ref_videos.push_back({vd.width > 0 ? vd.width : req.width, vd.height > 0 ? vd.height : req.height, vd.frame_count > 0 ? vd.frame_count : req.frames, vd.has_soundtrack, vd.soundtrack_audio_latent_t, nullptr, 0, nullptr, 0});
    int32_t def_at = temporal_shape(req.frames).audio_latent_t;
    for (const auto& au : req.ref_audios) sp.ref_audios.push_back({au.audio_latent_t > 0 ? au.audio_latent_t : def_at, nullptr, 0});
    if (req.twopass) {
        std::vector<H3LoraSpec> s2_loras = req.pass2_loras.empty() ? req.loras : req.pass2_loras;
        sp.twopass = {true, req.pass2_width, req.pass2_height, req.pass2_steps, req.pass2_denoise, req.pass2_cfg, req.shift_v, req.shift_a, req.pass2_dense_steps, req.spark_topk, req.reuse_kv, true, req.pass2_seed_override, 0, std::move(s2_loras), req.upscaler_3d_path, 32768.0};
    }
    H3ValidatedModePlan val{};
    if (!validate_h3_full_mode_spec(sp, val, err)) return false;
    bool is_tp = val.twopass_plan.has_value();
    out_plan = {std::move(req), std::move(sp), std::move(val), {
        {H3PipelineStageId::StageA_EncodeCond, "A", "StageA_EncodeCond", true, 11400.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageB1_Pass1DiT, "B1", "StageB1_Pass1DiT", true, 22900.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageC_LatentUpscale3D, "C", "StageC_LatentUpscale3D", is_tp, 3400.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageB2_Pass2DiT, "B2", "StageB2_Pass2DiT", is_tp, 24500.0, kParityVmmPostFreeGateMiB},
        {H3PipelineStageId::StageD_DecodeMux, "D", "StageD_DecodeMux", true, 7400.0, kParityVmmPostFreeGateMiB},
    }, is_tp};
    return true;
}

bool parse_and_plan_parity_cli(std::span<const std::string> args, FullModeExecutionPlan& out_plan, std::string* err) {
    ParityCliRequest req{}; return parse_parity_cli_args(args, req, err, false) && build_full_mode_execution_plan(req, out_plan, err);
}

bool parse_and_plan_server_parity_json(std::string_view json_body, FullModeExecutionPlan& out_plan, std::string* err, bool from_http_json) {
    ParityCliRequest req{}; return parse_server_parity_request_json(json_body, req, err, from_http_json) && build_full_mode_execution_plan(req, out_plan, err);
}

std::string format_parity_plan_json(const FullModeExecutionPlan& plan) {
    const auto& r = plan.request; const auto& v = plan.validated;
    std::ostringstream os;
    os << "{\"mode\":\"" << to_string(v.mode) << "\",\"width\":" << v.aligned_width << ",\"height\":" << v.aligned_height
       << ",\"frames\":" << v.temporal.frame_count << ",\"video_latent_t\":" << v.temporal.video_latent_t
       << ",\"audio_latent_t\":" << v.temporal.audio_latent_t << ",\"steps\":" << v.sample_cfg.steps
       << ",\"dense_steps\":" << v.sample_cfg.dense_steps
       << ",\"denoise\":" << v.sample_cfg.denoise << ",\"cfg\":" << v.cfg_plan.cfg_scale << ",\"cfg_branches\":" << v.cfg_plan.num_branches
       << ",\"lock_audio\":" << (v.sample_cfg.lock_audio ? "true" : "false") << ",\"twopass\":" << (plan.is_twopass ? "true" : "false")
       << ",\"video_vae_mode\":\"" << json_esc(r.video_vae_mode) << "\""
       << ",\"loras_count\":" << v.loras.size() << ",\"keyframes_count\":" << v.keyframes.size()
       << ",\"refs_count\":" << v.ref_blocks.size() << ",\"out_path\":\"" << json_esc(r.out_path) << "\"";
    if (v.twopass_plan.has_value()) {
        const auto& tp = *v.twopass_plan;
        os << ",\"pass2\":{\"width\":" << tp.stage2_width << ",\"height\":" << tp.stage2_height << ",\"steps\":" << tp.stage2_sample_cfg.steps
           << ",\"dense_steps\":" << tp.stage2_sample_cfg.dense_steps
           << ",\"denoise\":" << tp.stage2_sample_cfg.denoise << ",\"lock_audio\":" << (tp.stage2_sample_cfg.lock_audio ? "true" : "false")
           << ",\"loras_count\":" << tp.stage2_loras.size() << "}";
    }
    os << "}"; return os.str();
}

} // namespace r9700::app
