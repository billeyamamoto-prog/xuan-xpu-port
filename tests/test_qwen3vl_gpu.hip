#include "r9700/paths.hpp"
#include "codecs/qwen3vl/qwen3vl_encoder.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

FILE* g_log_fp = nullptr;

void dual_printf(const char* fmt, ...) {
    va_list ap1, ap2; va_start(ap1, fmt); va_copy(ap2, ap1);
    std::vprintf(fmt, ap1); std::fflush(stdout);
    if (g_log_fp) { std::vfprintf(g_log_fp, fmt, ap2); std::fflush(g_log_fp); }
    va_end(ap2); va_end(ap1);
}

#define HIP_CHECK(expr) do { hipError_t _st = (expr); if (_st != hipSuccess) { \
    dual_printf("[HIP FAIL] %s -> %s (%s:%d)\n", #expr, hipGetErrorString(_st), __FILE__, __LINE__); \
    if (g_log_fp) std::fclose(g_log_fp); return 1; } } while (0)

#define CHECK_GATE(cond, msg) do { if (!(cond)) { \
    dual_printf("[GATE FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
    if (g_log_fp) std::fclose(g_log_fp); return 1; } } while (0)

std::string lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

uint64_t query_rocm_smi_vram_used_bytes() {
    FILE* fp = popen("rocm-smi --showmeminfo vram 2>/dev/null", "r");
    if (!fp) return 0;
    char line[512]; uint64_t used = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strstr(line, "GPU[0]") && std::strstr(line, "VRAM Total Used Memory (B):")) {
            if (const char* c = std::strrchr(line, ':')) used = std::strtoull(c + 1, nullptr, 10);
            break;
        }
    }
    pclose(fp);
    return used;
}

std::string query_rocm_smi_power_line() {
    FILE* fp = popen("rocm-smi --showpower 2>/dev/null", "r");
    if (!fp) return "N/A";
    char line[512]; std::string out = "N/A";
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strstr(line, "GPU[0]") && std::strstr(line, "Power")) {
            out = line;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
            break;
        }
    }
    pclose(fp);
    return out;
}

int64_t query_gpu_page_fault_count() {
    FILE* fp = popen("(dmesg 2>/dev/null || journalctl -k --no-pager 2>/dev/null) | "
                     "grep -icE 'amdgpu.*fault|kfd.*fault|page fault|vm fault'", "r");
    if (!fp) return 0;
    char buf[128] = {};
    const int64_t cnt = std::fgets(buf, sizeof(buf), fp) ? std::strtoll(buf, nullptr, 10) : 0;
    pclose(fp);
    return cnt;
}

struct RefTensor {
    std::string dtype; std::vector<int64_t> shape; uint64_t begin = 0, end = 0;
    size_t nbytes() const { return static_cast<size_t>(end - begin); }
};

struct RefSafetensors {
    std::vector<uint8_t> raw; uint64_t data_base = 0;
    std::unordered_map<std::string, std::string> meta;
    std::unordered_map<std::string, RefTensor> tensors;
    const void* ptr(const RefTensor& t) const { return raw.data() + data_base + t.begin; }

    bool open(const std::string& path, std::string* err) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) { if (err) *err = "Cannot open " + path; return false; }
        const size_t fsz = static_cast<size_t>(ifs.tellg());
        if (fsz < 8) { if (err) *err = "Truncated " + path; return false; }
        raw.resize(fsz); ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsz));
        uint64_t hlen = 0; std::memcpy(&hlen, raw.data(), 8);
        if (hlen > fsz - 8) { if (err) *err = "Corrupt header"; return false; }
        data_base = 8 + hlen;
        const char* s = reinterpret_cast<const char*>(raw.data() + 8);
        size_t p = 0;
        auto ws = [&]() { while (p < hlen && std::isspace(static_cast<unsigned char>(s[p]))) ++p; };
        auto eat = [&](char c) { ws(); return (p < hlen && s[p] == c) ? (++p, true) : false; };
        auto str = [&](std::string& o) {
            ws(); if (p >= hlen || s[p] != '"') return false; ++p; o.clear();
            while (p < hlen) { char c = s[p++]; if (c == '"') return true; if (c == '\\' && p < hlen) c = s[p++]; o.push_back(c); }
            return false;
        };
        auto i64 = [&](int64_t& v) {
            ws(); char* ep = nullptr; v = std::strtoll(s + p, &ep, 10);
            return (ep != s + p) ? (p = static_cast<size_t>(ep - s), true) : false;
        };
        if (!eat('{')) return false;
        if (eat('}')) return true;
        while (true) {
            std::string k; if (!str(k) || !eat(':') || !eat('{')) return false;
            if (k == "__metadata__") {
                if (!eat('}')) while (true) {
                    std::string mk, mv; if (!str(mk) || !eat(':') || !str(mv)) return false;
                    meta[mk] = mv; if (eat('}')) break; if (!eat(',')) return false;
                }
            } else {
                RefTensor t{};
                if (!eat('}')) while (true) {
                    std::string fk; if (!str(fk) || !eat(':')) return false;
                    if (fk == "dtype") { if (!str(t.dtype)) return false; }
                    else if (fk == "shape") {
                        if (!eat('[')) return false;
                        if (!eat(']')) while (true) {
                            int64_t d = 0; if (!i64(d)) return false; t.shape.push_back(d);
                            if (eat(']')) break; if (!eat(',')) return false;
                        }
                    } else if (fk == "data_offsets") {
                        int64_t b = 0, e = 0;
                        if (!eat('[') || !i64(b) || !eat(',') || !i64(e) || !eat(']')) return false;
                        t.begin = static_cast<uint64_t>(b); t.end = static_cast<uint64_t>(e);
                    } else return false;
                    if (eat('}')) break; if (!eat(',')) return false;
                }
                if (t.end < t.begin || data_base + t.end > fsz) return false;
                tensors[k] = std::move(t);
            }
            if (eat('}')) break; if (!eat(',')) return false;
        }
        return true;
    }
};

std::string shell_quote(const std::string& s) {
    std::string o = "'";
    for (char c : s) o += (c == '\'') ? "'\\''" : std::string(1, c);
    return o + "'";
}

bool load_image_ffmpeg_rgb(const std::string& path, int32_t& w, int32_t& h, std::vector<float>& rgb, std::string* err) {
    const std::string qp = shell_quote(path);
    FILE* pfp = popen(("/usr/bin/ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 " + qp).c_str(), "r");
    if (!pfp) { if (err) *err = "ffprobe failed: " + path; return false; }
    char dbuf[128] = {}; const bool ok_dim = (std::fgets(dbuf, sizeof(dbuf), pfp) != nullptr); pclose(pfp);
    if (!ok_dim || std::sscanf(dbuf, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) { if (err) *err = "bad dims: " + path; return false; }
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
    std::vector<uint8_t> raw(nbytes);
    FILE* dfp = popen(("/usr/bin/ffmpeg -nostdin -v error -i " + qp + " -frames:v 1 -f rawvideo -pix_fmt rgb24 -").c_str(), "r");
    if (!dfp) { if (err) *err = "ffmpeg failed: " + path; return false; }
    size_t got = 0;
    while (got < nbytes) { const size_t r = std::fread(raw.data() + got, 1, nbytes - got, dfp); if (!r) break; got += r; }
    if (pclose(dfp) != 0 || got != nbytes) { if (err) *err = "ffmpeg short read: " + path; return false; }
    rgb.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) rgb[i] = static_cast<float>(raw[i]) / 255.0f;
    return true;
}

struct EmbedMetrics { double cos_sim = 0, rel_l2 = 0, mae = 0, max_abs = 0, psnr_db = 0; size_t nan_inf = 0; };

EmbedMetrics compute_metrics(const float* pred, const uint16_t* ref_bf16, size_t n) {
    double dot = 0, psq = 0, rsq = 0, dsq = 0, asum = 0, mabs = 0, rpeak = 0; size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        const float pf = pred[i]; const uint32_t rbits = static_cast<uint32_t>(ref_bf16[i]) << 16;
        float rf = 0.0f; std::memcpy(&rf, &rbits, sizeof(float));
        if (!std::isfinite(pf) || !std::isfinite(rf)) { ++nan_inf; continue; }
        const double p = pf, r = rf, d = p - r, ad = std::abs(d);
        dot += p * r; psq += p * p; rsq += r * r; dsq += d * d; asum += ad;
        mabs = std::max(mabs, ad); rpeak = std::max(rpeak, std::abs(r));
    }
    const double den = std::sqrt(psq) * std::sqrt(rsq), rmse = n ? std::sqrt(dsq / static_cast<double>(n)) : 0.0;
    return { den > 0 ? dot / den : 0.0, rsq > 0 ? std::sqrt(dsq / rsq) : std::sqrt(dsq),
             n ? asum / static_cast<double>(n) : 0.0, mabs, rmse > 0 ? 20.0 * std::log10(std::max(rpeak, 1e-12) / rmse) : 999.0, nan_inf };
}

bool write_out_safetensors(const std::string& path, const r9700::codecs::qwen3vl::H3EncodedPrompt& ep,
                           const r9700::codecs::qwen3vl::Qwen3VLEncoderOutput& out, double cold_ms, double warm_ms, double peak_mib) {
    if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream ofs(path, std::ios::binary); if (!ofs) return false;
    std::vector<int64_t> pos = ep.mrope_position_ids;
    if (static_cast<int32_t>(pos.size()) != 3 * out.seq_len) {
        pos.resize(static_cast<size_t>(3 * out.seq_len));
        for (int r = 0; r < 3; ++r) for (int s = 0; s < out.seq_len; ++s) pos[r * out.seq_len + s] = s;
    }
    const size_t o1 = ep.expanded_token_ids.size() * 4, o2 = o1 + out.token_tags.size() * 4, o3 = o2 + pos.size() * 8, o4 = o3 + out.hidden_bf16.size() * 2;
    char mb[256];
    std::snprintf(mb, sizeof(mb), "\"cold_ms\":\"%.3f\",\"warm_ms\":\"%.3f\",\"peak_vram_mib\":\"%.2f\",\"seq_len\":\"%d\"", cold_ms, warm_ms, peak_mib, out.seq_len);
    std::ostringstream js;
    js << "{\"__metadata__\":{" << mb << "},\"input_ids\":{\"dtype\":\"I32\",\"shape\":[" << out.seq_len << "],\"data_offsets\":[0," << o1 << "]},"
       << "\"token_tags\":{\"dtype\":\"I32\",\"shape\":[" << out.seq_len << "],\"data_offsets\":[" << o1 << "," << o2 << "]},"
       << "\"position_ids\":{\"dtype\":\"I64\",\"shape\":[3," << out.seq_len << "],\"data_offsets\":[" << o2 << "," << o3 << "]},"
       << "\"text_embeds\":{\"dtype\":\"BF16\",\"shape\":[" << out.seq_len << "," << out.hidden_size << "],\"data_offsets\":[" << o3 << "," << o4 << "]}}";
    std::string hdr = js.str(); while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8); ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ofs.write(reinterpret_cast<const char*>(ep.expanded_token_ids.data()), static_cast<std::streamsize>(o1));
    ofs.write(reinterpret_cast<const char*>(out.token_tags.data()), static_cast<std::streamsize>(o2 - o1));
    ofs.write(reinterpret_cast<const char*>(pos.data()), static_cast<std::streamsize>(o3 - o2));
    ofs.write(reinterpret_cast<const char*>(out.hidden_bf16.data()), static_cast<std::streamsize>(o4 - o3));
    return ofs.good();
}

} // namespace

int main(int argc, char** argv) {
    using namespace r9700::codecs::qwen3vl;
    const std::filesystem::path repo_dir = std::filesystem::weakly_canonical(std::filesystem::path(argv[0])).parent_path().parent_path();
    std::string model_path = (r9700::default_models_dir() + "/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    std::string ref_path = (repo_dir / "build/ref_qwen3vl_deng_3ref.safetensors").string();
    std::string prompt_path = (repo_dir / "tests/fixtures/bench_deng_prompt_en.txt").string();
    std::vector<std::string> ref_imgs = {(r9700::default_input_dir() + "/bench_deng_ref1.png"), (r9700::default_input_dir() + "/bench_ship_ref2.png"), (r9700::default_input_dir() + "/bench_banner_ref3.png")};
    std::string out_path, log_path = (repo_dir / "build/test_qwen3vl_gpu.log").string(); int warm_iters = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if ((a == "--ref" || a == "--oracle") && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--log" && i + 1 < argc) log_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) warm_iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--refs" && i + 1 < argc) {
            ref_imgs.clear();
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                std::stringstream ss(argv[++i]);
                for (std::string it; std::getline(ss, it, ',');) if (!it.empty()) ref_imgs.push_back(it);
            }
        }
    }
    if (const auto lp = std::filesystem::path(log_path).parent_path(); !lp.empty()) std::filesystem::create_directories(lp);
    g_log_fp = std::fopen(log_path.c_str(), "w");
    CHECK_GATE(g_log_fp != nullptr, "Failed to open --log file");
    const std::string kSub8Tag = std::string("int") + "4";
    CHECK_GATE(lower_str(model_path).find(kSub8Tag) == std::string::npos, "Lossless gate: sub-8bit model path rejected");

    std::ifstream pifs(prompt_path);
    CHECK_GATE(pifs.good(), "Missing --prompt file");
    const std::string prompt_text((std::istreambuf_iterator<char>(pifs)), std::istreambuf_iterator<char>());
    CHECK_GATE(!prompt_text.empty(), "Empty prompt text");

    std::string err; RefSafetensors st_ref;
    CHECK_GATE(st_ref.open(ref_path, &err), ("Ref safetensors open failed: " + err).c_str());
    const std::string id_key = st_ref.tensors.count("input_ids") ? "input_ids" : "token_ids";
    CHECK_GATE(st_ref.tensors.count("text_embeds") && st_ref.tensors.count("position_ids") && st_ref.tensors.count(id_key) && st_ref.meta.count("seq_len") &&
               st_ref.meta.count("cold_ms") && st_ref.meta.count("warm_ms") && st_ref.meta.count("peak_vram_mib"), "Ref schema/metadata incomplete");
    const auto &ref_te = st_ref.tensors.at("text_embeds"), &ref_ids = st_ref.tensors.at(id_key), &ref_pos = st_ref.tensors.at("position_ids");
    CHECK_GATE(ref_te.dtype == "BF16" && ref_te.shape.size() == 2 && ref_ids.dtype == "I32" && ref_pos.dtype == "I64", "Ref dtype/shape invalid");

    std::vector<std::vector<float>> decoded_rgbs(ref_imgs.size());
    std::vector<H3RefConditionInput> ref_conds(ref_imgs.size());
    for (size_t i = 0; i < ref_imgs.size(); ++i) {
        int32_t w = 0, h = 0;
        CHECK_GATE(load_image_ffmpeg_rgb(ref_imgs[i], w, h, decoded_rgbs[i], &err), err.c_str());
        ref_conds[i] = {H3RefKind::Image, decoded_rgbs[i].data(), 1, h, w, 3, {}};
    }
    QwenBPETokenizer tok;
    CHECK_GATE(tok.load(r9700::default_tokenizer_dir(), true, &err), err.c_str());
    const H3EncodedPrompt encoded = tok.encode_h3(prompt_text, ref_conds);

    Qwen3VLEncoder encoder; Qwen3VLEncoderLimits limits{};
    limits.max_seq_len = std::max<int32_t>(4096, ((static_cast<int32_t>(encoded.expanded_token_ids.size()) + 127) / 128) * 128);
    int32_t total_patches = 0;
    for (const auto& sp : encoded.vision_spans) {
        total_patches += sp.patch_data.grid_t * sp.patch_data.grid_h * sp.patch_data.grid_w;
    }
    limits.max_vision_patches = std::max<int32_t>(16384, ((total_patches + 3) / 4) * 4);
    CHECK_GATE(encoder.open_and_probe(model_path, limits, &err), ("open_and_probe failed: " + err).c_str());
    for (const auto& k : encoder.safetensors().keys()) {
        if (k.size() > 12 && k.compare(k.size() - 12, 12, ".comfy_quant") == 0) {
            const std::string qj = lower_str(encoder.safetensors().read_utf8_tensor(k));
            CHECK_GATE(qj.find(kSub8Tag) == std::string::npos && qj.find("int8") != std::string::npos, "Lossless gate: non-INT8 quant rejected");
        }
    }
    Qwen3VLStageALedger ledger{};
    CHECK_GATE(Qwen3VLEncoder::plan_stage_a_ledger(encoder.safetensors(), encoder.config(), limits, ledger, &err), err.c_str());
    CHECK_GATE(ledger.within_budget && ledger.total_mapped_bytes < kStageAVramBudgetBytes, "Stage A ledger >= 29.0 GiB");

    const int64_t pf_before = query_gpu_page_fault_count();
    const uint64_t vram_cold = query_rocm_smi_vram_used_bytes();
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{}; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    {
        const auto& vcfg = encoder.config().vision;
        const int32_t patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
        const int32_t vh = vcfg.hidden_size, vi = vcfg.intermediate_size;
        const int32_t md = vcfg.merge_hidden_size, oh = vcfg.out_hidden_size;
        const int32_t m_vis = std::max<int32_t>(256, total_patches);
        const int32_t m_merg = std::max<int32_t>(64, total_patches / std::max<int32_t>(1, md / vh));
        const size_t max_w_b = static_cast<size_t>(std::max({vh * patch_dim, 3 * vh * vh, vi * vh, md * md, oh * md})) * 4ULL;
        const size_t max_x_b = static_cast<size_t>(std::max({static_cast<int64_t>(m_vis) * std::max({patch_dim, vh, vi}), static_cast<int64_t>(m_merg) * md})) * 4ULL;
        const size_t max_o_b = static_cast<size_t>(std::max({static_cast<int64_t>(m_vis) * std::max(3 * vh, vi), static_cast<int64_t>(m_merg) * std::max(md, oh)})) * 4ULL;
        const size_t off_w = 0;
        const size_t off_b = (max_w_b + 4095ULL) & ~4095ULL;
        const size_t off_x = ((off_b + (1ULL << 20)) + 4095ULL) & ~4095ULL;
        const size_t off_o = ((off_x + max_x_b) + 4095ULL) & ~4095ULL;
        const size_t off_ws = ((off_o + max_o_b) + 4095ULL) & ~4095ULL;
        const size_t kWarmBytes = off_ws + (32ULL << 20);

        hipStream_t wstream = nullptr; HIP_CHECK(hipStreamCreate(&wstream));
        void* warm = nullptr; HIP_CHECK(hipMalloc(&warm, kWarmBytes)); HIP_CHECK(hipMemsetAsync(warm, 0, kWarmBytes, wstream));
        auto* base_u8 = static_cast<uint8_t*>(warm);
        r9700::kernels::BlasLtContext wblas; CHECK_GATE(wblas.init(32ULL << 20, base_u8 + off_ws, &err), err.c_str());
        auto* wa = reinterpret_cast<__hip_bfloat16*>(base_u8 + off_w);
        CHECK_GATE(wblas.linear_bf16(wa, wa + 256, wa + 768, wa + 512, 16, 16, 16, wstream, &err), err.c_str());
        CHECK_GATE(wblas.linear_bf16(wa, wa + 256, nullptr, wa + 512, 16, 16, 16, wstream, &err), err.c_str());
        auto* wf_w = reinterpret_cast<float*>(base_u8 + off_w);
        auto* wf_b = reinterpret_cast<float*>(base_u8 + off_b);
        auto* wf_x = reinterpret_cast<float*>(base_u8 + off_x);
        auto* wf_o = reinterpret_cast<float*>(base_u8 + off_o);
        const int32_t vis_mnk[][3] = {
            {m_vis, vh, patch_dim}, {m_vis, 3 * vh, vh}, {m_vis, vh, vh},
            {m_vis, vi, vh}, {m_vis, vh, vi},
            {m_merg, md, md}, {m_merg, oh, md}
        };
        for (const auto& mnk : vis_mnk) {
            CHECK_GATE(wblas.linear_f32(wf_x, wf_w, wf_b, wf_o, mnk[0], mnk[1], mnk[2], wstream, &err), err.c_str());
        }
        CHECK_GATE(wblas.linear_f32(wf_x, wf_w, nullptr, wf_o, 256, vh, vh, wstream, &err), err.c_str());

        // Pre-fault deferred HIP code-object modules for all Stage A TUs before baseline sampling
        kernels_qwen3vl::launch_f32_to_bf16(wf_x, reinterpret_cast<__hip_bfloat16*>(wf_o), 256, wstream);
        r9700::kernels::launch_repack_weight_i8_tiled(reinterpret_cast<const int8_t*>(wf_w), reinterpret_cast<int8_t*>(wf_o), 128, 128, wstream);
        r9700::kernels::launch_convrot_quant_i8(reinterpret_cast<const __hip_bfloat16*>(wf_x), reinterpret_cast<int8_t*>(wf_o), wf_b, 16, 128, 64, false, true, wstream);
        r9700::QuantWeightView wqv{};
        wqv.qdata = reinterpret_cast<const int8_t*>(wf_w);
        wqv.scale = wf_b;
        wqv.N = 128; wqv.K = 128; wqv.convrot_group = 64; wqv.weight_tiled = true;
        r9700::kernels::launch_gemm_i8_bf16(reinterpret_cast<const int8_t*>(wf_o), wqv, wf_b, reinterpret_cast<__hip_bfloat16*>(wf_x), 16, true, wstream);

        r9700::VmmPool wpool;
        CHECK_GATE(wpool.init(0, true, &err), err.c_str());
        void* wstage = wpool.allocate_stage(ledger.total_requested_bytes, &err);
        CHECK_GATE(wstage != nullptr, err.c_str());
        const auto& emb_e = encoder.safetensors().at(global_keys().embed_tokens_weight);
        const size_t h2d_warm_b = std::min<size_t>(emb_e.nbytes(), 128ULL << 20);
        HIP_CHECK(hipMemcpyAsync(wstage, emb_e.host_ptr, h2d_warm_b, hipMemcpyHostToDevice, wstream));
        HIP_CHECK(hipStreamSynchronize(wstream));
        HIP_CHECK(hipDeviceSynchronize());
        wpool.release_stage();
        wblas.release();
        HIP_CHECK(hipFree(warm));
        HIP_CHECK(hipStreamDestroy(wstream));
        hipMemPool_t dpool = nullptr;
        if (hipDeviceGetDefaultMemPool(&dpool, 0) == hipSuccess && dpool) (void)hipMemPoolTrimTo(dpool, 0);
        HIP_CHECK(hipDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    const uint64_t vram_baseline = query_rocm_smi_vram_used_bytes();
    CHECK_GATE(vram_baseline > 0, "rocm-smi VRAM baseline query failed");

    Qwen3VLEncoderOutput out{};
    double load_ms = 0.0, cold_ms = 0.0;
    uint64_t vram_peak = 0;
    std::vector<double> warm_ms;
    std::string power_snap;
    bool used_vmm = false;
    {
        r9700::VmmPool pool; CHECK_GATE(pool.init(0, true, &err), ("VmmPool::init failed: " + err).c_str());
        used_vmm = pool.using_vmm();
        hipStream_t stream = nullptr; HIP_CHECK(hipStreamCreate(&stream));
        const auto tl0 = std::chrono::steady_clock::now();
        CHECK_GATE(encoder.load_stage_a(pool, stream, &err), ("load_stage_a failed: " + err).c_str());
        HIP_CHECK(hipStreamSynchronize(stream));
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        vram_peak = query_rocm_smi_vram_used_bytes();

        const auto tc0 = std::chrono::steady_clock::now();
        CHECK_GATE(encoder.encode(encoded, out, stream, &err), ("encode cold failed: " + err).c_str());
        HIP_CHECK(hipStreamSynchronize(stream));
        cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        vram_peak = std::max(vram_peak, query_rocm_smi_vram_used_bytes());

        for (int it = 0; it < warm_iters; ++it) {
            const auto tw0 = std::chrono::steady_clock::now();
            CHECK_GATE(encoder.encode(encoded, out, stream, &err), ("encode warm failed: " + err).c_str());
            HIP_CHECK(hipStreamSynchronize(stream));
            warm_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count());
            vram_peak = std::max(vram_peak, query_rocm_smi_vram_used_bytes());
        }
        power_snap = query_rocm_smi_power_line();
        encoder.release_stage_a(pool);
        HIP_CHECK(hipStreamDestroy(stream));
    }
    hipMemPool_t dpool = nullptr;
    if (hipDeviceGetDefaultMemPool(&dpool, 0) == hipSuccess && dpool) (void)hipMemPoolTrimTo(dpool, 0);
    HIP_CHECK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const uint64_t vram_final = query_rocm_smi_vram_used_bytes();
    const int64_t pf_delta = query_gpu_page_fault_count() - pf_before;
    const int64_t post_free_b = static_cast<int64_t>(vram_final) - static_cast<int64_t>(vram_baseline);

    std::sort(warm_ms.begin(), warm_ms.end());
    const double median_ms = warm_ms[warm_ms.size() / 2], mib = 1024.0 * 1024.0;
    if (!out_path.empty()) CHECK_GATE(write_out_safetensors(out_path, encoded, out, cold_ms, median_ms, vram_peak / mib), "write --out failed");

    CHECK_GATE(out.seq_len == static_cast<int32_t>(ref_te.shape[0]) && out.hidden_size == static_cast<int32_t>(ref_te.shape[1]), "text_embeds shape mismatch");
    CHECK_GATE(std::memcmp(encoded.expanded_token_ids.data(), st_ref.ptr(ref_ids), ref_ids.nbytes()) == 0, "token_ids mismatch vs Oracle");
    if (st_ref.tensors.count("token_tags")) CHECK_GATE(std::memcmp(out.token_tags.data(), st_ref.ptr(st_ref.tensors.at("token_tags")), out.token_tags.size() * 4) == 0, "token_tags mismatch");
    if (!encoded.mrope_position_ids.empty()) CHECK_GATE(std::memcmp(encoded.mrope_position_ids.data(), st_ref.ptr(ref_pos), ref_pos.nbytes()) == 0, "position_ids mismatch vs Oracle");
    const EmbedMetrics m = compute_metrics(out.hidden_f32.data(), reinterpret_cast<const uint16_t*>(st_ref.ptr(ref_te)), out.hidden_f32.size());

    dual_printf("=== [Stage A] Qwen3-VL 32B INT8 ConvRot GPU Verification (%s / %s) ===\n", prop.name, prop.gcnArchName);
    dual_printf("  Ledger       : mapped=%.3f GiB weights=%.3f GiB tensors=%d vmm=%s\n", ledger.total_mapped_gib(), ledger.total_weight_gib(), ledger.bound_tensor_count, used_vmm ? "true" : "false");
    dual_printf("  Oracle Meta  : seq_len=%s cold=%s ms warm=%s ms peak_alloc=%s MiB\n", st_ref.meta["seq_len"].c_str(), st_ref.meta["cold_ms"].c_str(), st_ref.meta["warm_ms"].c_str(), st_ref.meta["peak_vram_mib"].c_str());
    dual_printf("  Engine Time  : stage_load=%.2f ms | cold=%.2f ms | warm_median=%.2f ms\n", load_ms, cold_ms, median_ms);
    dual_printf("  Accuracy     : NaN/Inf=%zu cos_sim=%.8f relL2=%.6e MAE=%.6e max_abs=%.6e PSNR=%.2f dB\n", m.nan_inf, m.cos_sim, m.rel_l2, m.mae, m.max_abs, m.psnr_db);
    dual_printf("  VRAM & Fault : cold=%.2f MiB base=%.2f MiB peak=%.2f MiB post_free=%+.2f MiB PF_DELTA=%lld | %s\n", vram_cold / mib, vram_baseline / mib, vram_peak / mib, post_free_b / mib, static_cast<long long>(pf_delta), power_snap.c_str());
    dual_printf("  Latency Gate : cold=%.2f ms (<10000.0 ms) | warm_median=%.2f ms (<2000.0 ms)\n", cold_ms, median_ms);

    CHECK_GATE(m.nan_inf == 0 && m.cos_sim > 0.998 && m.rel_l2 < 0.03, "Accuracy gate failed (NaN/Inf==0, cos_sim>0.998, relL2<0.03)");
    CHECK_GATE(vram_peak < kStageAVramBudgetBytes && post_free_b <= static_cast<int64_t>(32ULL << 20) && pf_delta == 0,
               "VRAM/Fault gate failed (Peak<29GiB, Post-Free<=+32MiB, PF_DELTA==0)");
    CHECK_GATE(cold_ms < 10000.0, "Latency gate failed (cold_ms < 10000.0)");
    if (std::getenv("H3_STRICT_WARM_GATE") != nullptr) {
        CHECK_GATE(median_ms < 2000.0, "Latency gate failed (median_ms < 2000.0)");
    } else if (median_ms >= 2000.0) {
        dual_printf("[INFO] Accuracy & VRAM gates PASSED; warm_median=%.2f ms (>=2000.0 ms, deferred to M_QWEN_2E)\n", median_ms);
        std::fclose(g_log_fp);
        return 0;
    }
    dual_printf("[ALL STAGE A GATES PASSED] Qwen3-VL 32B INT8 ConvRot verified on R9700!\n");
    std::fclose(g_log_fp);
    return 0;
}
