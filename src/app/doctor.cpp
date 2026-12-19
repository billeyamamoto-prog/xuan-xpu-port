#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "models/h3/h3_config.hpp"
#include "codecs/qwen3vl/qwen3vl_config.hpp"

#include <hip/hip_version.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string json_escape(const std::string& s) {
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

bool read_first_line(const fs::path& p, std::string& out) {
    std::ifstream ifs(p);
    std::string line;
    if (!ifs.is_open() || !std::getline(ifs, line)) return false;
    out = trim(line);
    return !out.empty();
}

bool read_u64_sysfs(const fs::path& p, uint64_t& out) {
    std::string s;
    if (!read_first_line(p, s)) return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 0);
    if (endp == s.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

std::string run_version_cmd_cpu(const char* cmd) {
    std::string full = std::string("HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= ") + cmd + " 2>/dev/null";
    FILE* fp = ::popen(full.c_str(), "r");
    if (!fp) return "";
    char buf[256];
    std::string line = std::fgets(buf, sizeof(buf), fp) ? trim(buf) : "";
    ::pclose(fp);
    return line;
}

struct SysfsGpuInfo {
    bool found = false;
    std::string card_name;
    std::string device_id;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_used_bytes = 0;
    int64_t gpu_busy_percent = -1;
    double power_cap_w = 0.0;
    double power_default_w = 0.0;
    double power_max_w = 0.0;
    double temp_c = 0.0;
    std::string power_profile = "unknown";
};

SysfsGpuInfo probe_r9700_sysfs() {
    SysfsGpuInfo best{};
    std::error_code ec;
    if (!fs::exists("/sys/class/drm", ec)) return best;
    for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.size() <= 4 || name.find('-') != std::string::npos) continue;
        if (!std::isdigit(static_cast<unsigned char>(name[4]))) continue;

        const fs::path dev = entry.path() / "device";
        std::string vendor, device;
        if (!read_first_line(dev / "vendor", vendor) || vendor != "0x1002") continue;
        (void)read_first_line(dev / "device", device);

        uint64_t vram_tot = 0, vram_used = 0, busy = 0;
        (void)read_u64_sysfs(dev / "mem_info_vram_total", vram_tot);
        (void)read_u64_sysfs(dev / "mem_info_vram_used", vram_used);
        const bool has_busy = read_u64_sysfs(dev / "gpu_busy_percent", busy);
        const bool is_r9700 = (device == "0x7551");
        if (best.found && !is_r9700 && vram_tot <= best.vram_total_bytes) continue;

        SysfsGpuInfo cand{true, name, device, vram_tot, vram_used, has_busy ? static_cast<int64_t>(busy) : -1};
        if (fs::exists(dev / "hwmon", ec)) {
            for (const auto& hm : fs::directory_iterator(dev / "hwmon", ec)) {
                uint64_t cap = 0, def_cap = 0, max_cap = 0, temp_mc = 0;
                if (read_u64_sysfs(hm.path() / "power1_cap", cap)) cand.power_cap_w = static_cast<double>(cap) / 1e6;
                if (read_u64_sysfs(hm.path() / "power1_cap_default", def_cap)) cand.power_default_w = static_cast<double>(def_cap) / 1e6;
                if (read_u64_sysfs(hm.path() / "power1_cap_max", max_cap)) cand.power_max_w = static_cast<double>(max_cap) / 1e6;
                if (read_u64_sysfs(hm.path() / "temp1_input", temp_mc)) cand.temp_c = static_cast<double>(temp_mc) / 1e3;
                break;
            }
        }
        if (cand.power_cap_w > 0.0) {
            if (std::fabs(cand.power_cap_w - 210.0) <= 10.0)
                cand.power_profile = "210W_silent";
            else if (std::fabs(cand.power_cap_w - 300.0) <= 10.0)
                cand.power_profile = "300W_stock";
            else
                cand.power_profile = "custom";
        }
        best = cand;
        if (is_r9700) break;
    }
    return best;
}

struct ModelCheckResult {
    std::string id;
    std::string path;
    bool ok = false;
    uint64_t size_bytes = 0;
    size_t num_tensors = 0;
    std::string detail;
};

bool contains_forbidden_quant_marker(const std::string& text, std::string* matched = nullptr) {
    std::string low = text;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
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
                if (matched) *matched = tok;
                return true;
            }
            pos += tv.size();
        }
    }
    return false;
}

bool has_int4_contamination(const r9700::SafetensorsMmap& st, std::string& bad_key) {
    for (const auto& k : st.keys()) {
        if (k.size() >= 12 && k.compare(k.size() - 12, 12, ".comfy_quant") == 0) {
            std::string js = st.read_utf8_tensor(k);
            std::string hit;
            if (contains_forbidden_quant_marker(js, &hit)) {
                bad_key = k + " (" + hit + ") -> " + js;
                return true;
            }
        }
    }
    return false;
}

ModelCheckResult check_single_model(const std::string& id, const fs::path& path, uint64_t min_bytes, int kind) {
    ModelCheckResult r{id, path.string(), false, 0, 0, ""};
    std::error_code ec;
    if (!fs::exists(path, ec)) { r.detail = "missing file"; return r; }
    r.size_bytes = static_cast<uint64_t>(fs::file_size(path, ec));
    if (r.size_bytes < min_bytes) { r.detail = "file size too small"; return r; }
    const std::string fname = path.filename().string();
    std::string hit;
    if (contains_forbidden_quant_marker(fname, &hit)) {
        r.detail = "forbidden lossy quant filename rejected (" + hit + ")";
        return r;
    }

    r9700::SafetensorsMmap st;
    std::string err, bad_q;
    if (!st.open(path.string(), &err)) { r.detail = "safetensors open failed: " + err; return r; }
    r.num_tensors = st.keys().size();
    if (has_int4_contamination(st, bad_q)) { r.detail = "INT4 contamination: " + bad_q; return r; }

    if (kind == 0) {
        r9700::models::h3::H3Config cfg{};
        if (!r9700::models::h3::detect_h3_config(st, cfg, &err) || cfg.adaln_is_pruned) {
            r.detail = cfg.adaln_is_pruned ? "expected unpruned 34GB Ref2VA" : ("H3 probe failed: " + err);
            return r;
        }
        r.detail = "INT8_CONVROT unpruned layers=" + std::to_string(cfg.num_layers) + " hidden=" + std::to_string(cfg.hidden_size);
    } else if (kind == 1) {
        r9700::codecs::qwen3vl::Qwen3VLConfig cfg{};
        if (!r9700::codecs::qwen3vl::probe_and_validate_qwen3vl(st, cfg, &err)) { r.detail = "Qwen3-VL probe failed: " + err; return r; }
        r.detail = cfg.quant.format + " layers=" + std::to_string(cfg.num_hidden_layers) + " hidden=" + std::to_string(cfg.hidden_size);
    } else if (kind == 2) {
        const char* kq = "decoder.transformer_blocks.0.attn.to_qkv.weight";
        if (!st.has("post_quant_conv.weight") || !st.has("decoder.register_tokens") || !st.has(kq)) {
            r.detail = "missing mandatory ViT3D Video VAE tensors";
            return r;
        }
        const auto dt = st.at(kq).dtype;
        if (dt != r9700::DType::F16 && dt != r9700::DType::I8) { r.detail = "unexpected Video VAE dtype"; return r; }
        r.detail = (dt == r9700::DType::F16) ? "ViT3D FP16 lossless" : "ViT3D INT8_CONVROT lossless";
    } else if (kind == 3) {
        if (!st.has("dec_in_proj.weight") || !st.has("decoder.conv_pre.weight") || st.at("dec_in_proj.weight").dtype != r9700::DType::F32) {
            r.detail = "expected FP32 BigVGAN Audio VAE";
            return r;
        }
        r.detail = "BigVGAN FP32 lossless";
    } else if (kind == 4) {
        if (!st.has("conv_in.weight") || !st.has("conv_out.weight") || st.at("conv_in.weight").dtype != r9700::DType::BF16) {
            r.detail = "expected BF16 3D Latent Upscaler";
            return r;
        }
        r.detail = "LatentUpscaler3D BF16 lossless";
    }
    r.ok = true;
    return r;
}

fs::path resolve_tokenizer_dir_doctor(const fs::path& models_dir, const std::string& explicit_dir) {
    if (!explicit_dir.empty()) return fs::path(explicit_dir);
    std::error_code ec;
    for (const char* sub : {"tokenizer", "qwen25_tokenizer", "text_encoders/qwen25_tokenizer"}) {
        const fs::path cand = models_dir / sub;
        if (fs::exists(cand / "vocab.json", ec) && fs::exists(cand / "merges.txt", ec)) return cand;
    }
    return fs::path(r9700::default_tokenizer_dir());
}

} // namespace

int main(int argc, char** argv) {
    bool json_mode = false;
    fs::path models_dir = r9700::default_models_dir();
    std::string explicit_tok_dir;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") json_mode = true;
        else if (arg == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (arg.rfind("--models-dir=", 0) == 0) models_dir = arg.substr(13);
        else if (arg == "--tokenizer-dir" && i + 1 < argc) explicit_tok_dir = argv[++i];
        else if (arg.rfind("--tokenizer-dir=", 0) == 0) explicit_tok_dir = arg.substr(16);
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: r9700_doctor [--json] [--models-dir PATH] [--tokenizer-dir PATH]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    std::string rocm_root = "/opt/rocm";
#ifdef R9700_ROCM_PATH
    if (std::strlen(R9700_ROCM_PATH) > 0) rocm_root = R9700_ROCM_PATH;
#endif
    if (const char* env_rocm = std::getenv("ROCM_PATH"); env_rocm && env_rocm[0] != '\0') {
        rocm_root = env_rocm;
    }
    const fs::path rocm_dir(rocm_root);

    std::error_code ec;
    const bool has_hip_hdr = fs::exists(rocm_dir / "include/hip/hip_runtime.h", ec) ||
                             fs::exists("/opt/rocm/include/hip/hip_runtime.h", ec) ||
                             fs::exists("/usr/include/hip/hip_runtime.h", ec);
    std::string rocm_ver = "unknown";
    if (!read_first_line(rocm_dir / ".info/version", rocm_ver)) {
        (void)read_first_line("/opt/rocm/.info/version", rocm_ver);
    }
    const std::string hip_hdr_ver = std::to_string(HIP_VERSION_MAJOR) + "." +
                                    std::to_string(HIP_VERSION_MINOR) + "." +
                                    std::to_string(HIP_VERSION_PATCH);
    std::string clang_ver = run_version_cmd_cpu(((rocm_dir / "llvm/bin/clang++").string() + " --version").c_str());
    if (clang_ver.empty()) clang_ver = run_version_cmd_cpu("clang++ --version");
    if (clang_ver.empty()) clang_ver = __VERSION__;
    std::string hipcc_ver = run_version_cmd_cpu(((rocm_dir / "bin/hipcc").string() + " --version").c_str());
    if (hipcc_ver.empty()) hipcc_ver = run_version_cmd_cpu("hipcc --version");
    const std::string ffmpeg_ver = run_version_cmd_cpu("ffmpeg -version");
    const std::string ffprobe_ver = run_version_cmd_cpu("ffprobe -version");
    const bool ffmpeg_ok = !ffmpeg_ver.empty() && !ffprobe_ver.empty();
    const bool rocm_ok = has_hip_hdr && !hipcc_ver.empty();

    const fs::path tok_dir = resolve_tokenizer_dir_doctor(models_dir, explicit_tok_dir);
    const bool tok_ok = fs::is_regular_file(tok_dir / "vocab.json", ec) &&
                        fs::is_regular_file(tok_dir / "merges.txt", ec);

    const SysfsGpuInfo gpu = probe_r9700_sysfs();
    struct statvfs vfs{};
    const fs::path disk_probe_target = fs::exists(models_dir, ec) ? models_dir : fs::path("/");
    const bool disk_stat_ok = (::statvfs(disk_probe_target.c_str(), &vfs) == 0) || (::statvfs("/", &vfs) == 0);
    const double root_free_gib = disk_stat_ok ? (static_cast<double>(vfs.f_bavail) * vfs.f_frsize / 1073741824.0) : 0.0;
    const double root_total_gib = disk_stat_ok ? (static_cast<double>(vfs.f_blocks) * vfs.f_frsize / 1073741824.0) : 0.0;
    const bool disk_warn = !disk_stat_ok || (root_free_gib < 15.0);

    std::vector<ModelCheckResult> models;
    models.push_back(check_single_model("h3_ref2va_34gb_int8", models_dir / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors", 30000000000ULL, 0));
    models.push_back(check_single_model("qwen3vl_32b_int8", models_dir / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 25000000000ULL, 1));
    ModelCheckResult v16 = check_single_model("video_vae_fp16", models_dir / "vae/minimax_h3_video_vae_fp16.safetensors", 4500000000ULL, 2);
    ModelCheckResult vi8 = check_single_model("video_vae_int8_convrot", models_dir / "vae/minimax_h3_video_vae_int8_convrot.safetensors", 2500000000ULL, 2);
    if (v16.ok && vi8.ok) {
        v16.id = "video_vae_fp16_and_int8";
        v16.detail += " + INT8_CONVROT (" + std::to_string(vi8.size_bytes) + "B) both verified";
        models.push_back(v16);
    } else {
        models.push_back(v16.ok ? v16 : vi8);
    }
    models.push_back(check_single_model("audio_vae_fp32", models_dir / "vae/minimax_h3_audio_vae_fp32.safetensors", 550000000ULL, 3));
    models.push_back(check_single_model("upscaler_3d_bf16", models_dir / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors", 600000000ULL, 4));

    bool all_models_ok = true;
    for (const auto& m : models) if (!m.ok) all_models_ok = false;
    const bool overall_ok = rocm_ok && ffmpeg_ok && tok_ok && gpu.found && disk_stat_ok && all_models_ok;

    if (json_mode) {
        std::ostringstream js;
        js << std::fixed << std::setprecision(2)
           << "{\n  \"status\": \"" << (overall_ok ? (disk_warn ? "WARN" : "OK") : "ERROR") << "\",\n"
           << "  \"healthy\": " << (overall_ok ? "true" : "false") << ",\n"
           << "  \"toolchain\": {\"ok\": " << (rocm_ok ? "true" : "false")
           << ", \"rocm_path\": \"" << json_escape(rocm_dir.string())
           << "\", \"rocm_version\": \"" << json_escape(rocm_ver)
           << "\", \"hip_header_version\": \"" << json_escape(hip_hdr_ver)
           << "\", \"hipcc\": \"" << json_escape(hipcc_ver)
           << "\", \"clang\": \"" << json_escape(clang_ver)
           << "\", \"ffmpeg_ok\": " << (ffmpeg_ok ? "true" : "false")
           << ", \"ffmpeg\": \"" << json_escape(ffmpeg_ver)
           << "\", \"tokenizer_ok\": " << (tok_ok ? "true" : "false")
           << ", \"tokenizer_dir\": \"" << json_escape(tok_dir.string()) << "\"},\n"
           << "  \"gpu_sysfs\": {\"found\": " << (gpu.found ? "true" : "false")
           << ", \"card\": \"" << json_escape(gpu.card_name)
           << "\", \"device_id\": \"" << json_escape(gpu.device_id)
           << "\", \"vram_total_bytes\": " << gpu.vram_total_bytes
           << ", \"vram_used_bytes\": " << gpu.vram_used_bytes
           << ", \"gpu_busy_percent\": " << gpu.gpu_busy_percent
           << ", \"power_cap_w\": " << gpu.power_cap_w
           << ", \"power_default_w\": " << gpu.power_default_w
           << ", \"power_max_w\": " << gpu.power_max_w
           << ", \"power_profile\": \"" << json_escape(gpu.power_profile)
           << "\", \"temp_c\": " << gpu.temp_c << "},\n"
           << "  \"disk_root\": {\"status\": \"" << (disk_warn ? "WARN" : "OK")
           << "\", \"free_gib\": " << root_free_gib << ", \"total_gib\": " << root_total_gib << "},\n"
           << "  \"models\": [\n";
        for (size_t i = 0; i < models.size(); ++i) {
            const auto& m = models[i];
            js << "    {\"id\": \"" << json_escape(m.id) << "\", \"ok\": " << (m.ok ? "true" : "false")
               << ", \"size_bytes\": " << m.size_bytes << ", \"tensors\": " << m.num_tensors
               << ", \"path\": \"" << json_escape(m.path) << "\", \"detail\": \"" << json_escape(m.detail) << "\"}"
               << (i + 1 < models.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";
        std::cout << js.str();
    } else {
        std::cout << "[Toolchain] " << (rocm_ok ? "OK" : "FAIL") << " | ROCm " << rocm_ver << " (HIP " << hip_hdr_ver << ") | " << clang_ver << "\n"
                  << "[Media/Tok] ffmpeg=" << (ffmpeg_ok ? "OK" : "FAIL") << " | tokenizer=" << (tok_ok ? "OK" : "FAIL") << " (" << tok_dir.string() << ")\n"
                  << "[R9700 Sysfs] " << (gpu.found ? "OK" : "FAIL") << " | " << gpu.card_name << " (" << gpu.device_id << ") | VRAM "
                  << (gpu.vram_used_bytes >> 20) << "/" << (gpu.vram_total_bytes >> 20) << " MiB | Busy " << gpu.gpu_busy_percent
                  << "% | Temp " << std::fixed << std::setprecision(1) << gpu.temp_c << "C | Power: " << gpu.power_profile << "\n"
                  << "[Disk '/'] " << (disk_warn ? "WARN (<15 GiB)" : "OK") << " | Free " << std::setprecision(2) << root_free_gib << " / " << root_total_gib << " GiB\n";
        for (const auto& m : models) {
            std::cout << "[Model " << m.id << "] " << (m.ok ? "OK" : "FAIL") << " | " << (static_cast<double>(m.size_bytes) / 1e9) << " GB | " << m.detail << "\n";
        }
    }
    return overall_ok ? 0 : 1;
}
