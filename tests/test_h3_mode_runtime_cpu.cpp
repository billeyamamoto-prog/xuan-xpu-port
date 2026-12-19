#include "r9700/paths.hpp"
#include "models/h3/h3_mode_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace r9700;
using namespace r9700::models::h3;

inline const std::string kDitRef2vaPath = r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
inline const std::string kDitFl2vaPath = r9700::default_models_dir() + "/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors";
inline const std::string kDitImagePath = r9700::default_models_dir() + "/diffusion_models/minimax_h3_image_pruned_bf16.safetensors";
inline const std::string kAudioVaePath = r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors";
inline const std::string kVideoVaePath = r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors";
inline const std::string kLora1Path = r9700::default_models_dir() + "/loras/H3_Combat_V2.safetensors";
inline const std::string kLora2Path = r9700::default_models_dir() + "/loras/H3_Fight_Flow_V1.safetensors";
inline const std::string kLoraTurboPath = r9700::default_models_dir() + "/loras/minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors";
inline const std::string kPythonBin = r9700::default_python_exe();

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

bool can_run_python_torch_oracle() {
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        setenv("HIP_VISIBLE_DEVICES", "", 1);
        setenv("ROCR_VISIBLE_DEVICES", "", 1);
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        if (const int dn = open("/dev/null", O_RDWR); dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            close(dn);
        }
        std::string py = kPythonBin;
        std::string flag = "-c";
        std::string code = "import numpy, torch, safetensors.torch";
        char* argv[] = {py.data(), flag.data(), code.data(), nullptr};
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

struct ParityMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 1e9;
    double mae = 1e9;
    double max_abs = 1e9;
};

ParityMetrics compute_metrics(const std::vector<float>& a, const std::vector<float>& b) {
    ParityMetrics m{};
    if (a.empty() || a.size() != b.size()) return m;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double diff_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = va - vb;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff_sq += d * d;
        const double ad = std::abs(d);
        abs_sum += ad;
        if (ad > max_abs) max_abs = ad;
    }
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff_sq / nb) : std::sqrt(diff_sq);
    m.mae = abs_sum / static_cast<double>(a.size());
    m.max_abs = max_abs;
    return m;
}

bool write_f32_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    if (!v.empty()) {
        ofs.write(reinterpret_cast<const char*>(v.data()),
                  static_cast<std::streamsize>(v.size() * sizeof(float)));
    }
    return ofs.good();
}

bool read_f32_bin(const std::string& path, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(float))) != 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    if (!out.empty()) {
        ifs.read(reinterpret_cast<char*>(out.data()), sz);
    }
    return ifs.good();
}

bool run_python_cpu_oracle(const std::string& script_path) {
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        setenv("HIP_VISIBLE_DEVICES", "", 1);
        setenv("ROCR_VISIBLE_DEVICES", "", 1);
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        if (const int dn = open("/dev/null", O_RDONLY); dn >= 0) {
            dup2(dn, STDIN_FILENO);
            close(dn);
        }
        std::string py = kPythonBin;
        std::string sc = script_path;
        char* argv[] = {py.data(), sc.data(), nullptr};
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// Minimal safetensors writer for synthetic architecture / INT4-rejection / LoRA unit fixtures.
struct RawTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

bool write_minimal_safetensors(
    const std::string& path,
    const std::vector<RawTensorSpec>& tensors,
    const std::string& metadata_json_inner = "") {
    std::string header = "{";
    bool first = true;
    if (!metadata_json_inner.empty()) {
        header += "\"__metadata__\":{" + metadata_json_inner + "}";
        first = false;
    }
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        if (!first) header += ",";
        first = false;
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) header += ",";
            header += std::to_string(t.shape[i]);
        }
        const uint64_t end = offset + static_cast<uint64_t>(t.bytes.size());
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    header += "}";
    while (header.size() % 8 != 0) {
        header.push_back(' ');
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(uint64_t));
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    return ofs.good();
}

RawTensorSpec make_zero_bf16_spec(const std::string& name, std::vector<int64_t> shape) {
    // For header-only dimension probing with tiny footprint on synthetic large shapes,
    // allocate exact byte count only for small shapes; for synthetic DiT probe tests,
    // we use compact layer counts or small synthetic shapes.
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    RawTensorSpec s;
    s.name = name;
    s.dtype = "BF16";
    s.shape = std::move(shape);
    s.bytes.assign(n * 2u, 0u);
    return s;
}

RawTensorSpec make_f32_spec(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
    RawTensorSpec s;
    s.name = name;
    s.dtype = "F32";
    s.shape = std::move(shape);
    s.bytes.resize(vals.size() * sizeof(float));
    if (!vals.empty()) {
        std::memcpy(s.bytes.data(), vals.data(), s.bytes.size());
    }
    return s;
}

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n";     \
            return 1;                                                              \
        }                                                                          \
    } while (0)

} // namespace

int main() {
    std::cout << "=== [P2_MODEL_MODES] Pure CPU H3 Mode Runtime Verification ===\n";
    const std::filesystem::path scratch_path = r9700::default_scratch_dir("test_h3_mode_runtime_cpu");
    struct ScratchGuard {
        std::filesystem::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } guard{scratch_path};
    const std::string kScratchDir = scratch_path.string();
    std::error_code ec;
    std::filesystem::create_directories(scratch_path, ec);
    CHECK_TRUE(!ec, "create_directories scratch failed");

    // ========================================================================
    // TEST 1: Real Disk DiT & LoRA Probing + Dynamic H3(5120)/H3.1(6144) + INT4 Rejection
    // ========================================================================
    {
        std::string err;
        if (!std::filesystem::exists(kDitRef2vaPath) && !require_real_models()) {
            std::cout << "[SKIP] Ref2VA DiT checkpoint absent: " << kDitRef2vaPath << "\n";
        } else {
            H3DitProbeReport rep_ref{};
            CHECK_TRUE(probe_h3_dit_safetensors(kDitRef2vaPath, rep_ref, &err),
                       "probe_h3_dit_safetensors(ref2va) failed: " + err);
            std::cout << "[INFO] Probed real Ref2VA DiT: variant=" << to_string(rep_ref.variant)
                      << " hidden=" << rep_ref.hidden_size
                      << " layers=" << rep_ref.num_layers
                      << " heads=" << rep_ref.num_heads
                      << " head_dim=" << rep_ref.head_dim
                      << " ffn=" << rep_ref.ffn_hidden_size
                      << " vid_in=" << rep_ref.video_in_channels
                      << " aud_in=" << rep_ref.audio_in_channels
                      << " txt_in=" << rep_ref.text_in_dim << "\n";
            CHECK_TRUE(rep_ref.variant == H3DitArchVariant::T2VA_Ref2VA, "Ref2VA variant mismatch");
            CHECK_TRUE(rep_ref.hidden_size == 5376, "Ref2VA hidden_size mismatch");
            CHECK_TRUE(rep_ref.num_layers == 50, "Ref2VA num_layers mismatch");
            CHECK_TRUE(rep_ref.token_refiner_layers == 2, "Ref2VA token_refiner_layers mismatch");
            CHECK_TRUE(rep_ref.num_heads == 56 && rep_ref.head_dim == 128, "Ref2VA heads mismatch");
            CHECK_TRUE(rep_ref.ffn_hidden_size == 14336, "Ref2VA ffn mismatch");
            CHECK_TRUE(rep_ref.video_in_channels == 24 && rep_ref.video_out_channels == 24, "Ref2VA video channels mismatch");
            CHECK_TRUE(rep_ref.audio_in_channels == 32 && rep_ref.has_audio_branch, "Ref2VA audio branch mismatch");
            CHECK_TRUE(rep_ref.text_in_dim == 5120, "Ref2VA text_in_dim mismatch");
            CHECK_TRUE(!rep_ref.adaln_is_pruned && rep_ref.has_int8_convrot, "Ref2VA quant/adaln flags mismatch");
        }

        if (!std::filesystem::exists(kDitFl2vaPath) && !require_real_models()) {
            std::cout << "[SKIP] FL2VA DiT checkpoint absent: " << kDitFl2vaPath << "\n";
        } else {
            H3DitProbeReport rep_fl{};
            CHECK_TRUE(probe_h3_dit_safetensors(kDitFl2vaPath, rep_fl, &err),
                       "probe_h3_dit_safetensors(fl2va) failed: " + err);
            std::cout << "[INFO] Probed real FL2VA DiT: variant=" << to_string(rep_fl.variant)
                      << " hidden=" << rep_fl.hidden_size << " layers=" << rep_fl.num_layers
                      << " fl2va_guide=" << rep_fl.has_fl2va_guide << "\n";
            CHECK_TRUE(rep_fl.variant == H3DitArchVariant::FL2VA && rep_fl.has_fl2va_guide,
                       "FL2VA variant detection failed");
            CHECK_TRUE(rep_fl.hidden_size == 5376 && rep_fl.num_layers == 50, "FL2VA dims mismatch");
        }

        if (!std::filesystem::exists(kDitImagePath) && !require_real_models()) {
            std::cout << "[SKIP] H3-Image DiT checkpoint absent: " << kDitImagePath << "\n";
        } else {
            H3DitProbeReport rep_img{};
            CHECK_TRUE(probe_h3_dit_safetensors(kDitImagePath, rep_img, &err),
                       "probe_h3_dit_safetensors(h3_image) failed: " + err);
            std::cout << "[INFO] Probed real H3-Image DiT: variant=" << to_string(rep_img.variant)
                      << " hidden=" << rep_img.hidden_size << " layers=" << rep_img.num_layers
                      << " has_audio=" << rep_img.has_audio_branch
                      << " vid_out_ch=" << rep_img.video_out_channels
                      << " adaln_pruned=" << rep_img.adaln_is_pruned << "\n";
            CHECK_TRUE(rep_img.variant == H3DitArchVariant::H3Image && !rep_img.has_audio_branch,
                       "H3-Image variant detection failed");
            CHECK_TRUE(rep_img.adaln_is_pruned && rep_img.video_out_channels == 144,
                       "H3-Image pruned/out_ch mismatch");
        }

        // Dynamic H3 (hidden=5120, channel-concat FL2VA without filename hint) & H3.1 (hidden=6144)
        const std::string syn_5120 = std::string(kScratchDir) + "/synthetic_neutral_guide_model.safetensors";
        {
            std::vector<RawTensorSpec> specs;
            specs.push_back(make_zero_bf16_spec("video_patch_proj.weight", {5120, 200})); // 50 ch * 4 > 24
            specs.push_back(make_zero_bf16_spec("audio_patch_proj.weight", {5120, 32}));
            specs.push_back(make_zero_bf16_spec("final_layer.video_out.weight", {96, 5120}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.q_norm.weight", {128}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.qkv_proj.weight", {15360, 5120}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.out_proj.weight", {5120, 5120}));
            specs.push_back(make_zero_bf16_spec("blocks.0.mlp.fc2.weight", {5120, 13824}));
            specs.push_back(make_zero_bf16_spec("blocks.3.norm1.weight", {5120}));
            CHECK_TRUE(write_minimal_safetensors(syn_5120, specs), "write syn_5120 failed");
        }
        H3DitProbeReport rep_5120{};
        CHECK_TRUE(probe_h3_dit_safetensors(syn_5120, rep_5120, &err),
                   "probe syn_5120 failed: " + err);
        CHECK_TRUE(rep_5120.hidden_size == 5120 && rep_5120.num_heads == 40 && rep_5120.num_layers == 4,
                   "H3 dynamic hidden=5120 probe mismatch");
        CHECK_TRUE(rep_5120.variant == H3DitArchVariant::FL2VA && rep_5120.video_in_channels == 50,
                   "Channel-concat FL2VA structural probe failed");

        const std::string syn_6144 = std::string(kScratchDir) + "/synthetic_h3_1_6144.safetensors";
        {
            std::vector<RawTensorSpec> specs;
            specs.push_back(make_zero_bf16_spec("video_patch_proj.weight", {6144, 96}));
            specs.push_back(make_zero_bf16_spec("audio_patch_proj.weight", {6144, 32}));
            specs.push_back(make_zero_bf16_spec("condition_proj.weight", {6144, 6144}));
            specs.push_back(make_zero_bf16_spec("final_layer.video_out.weight", {96, 6144}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.q_norm.weight", {128}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.qkv_proj.weight", {18432, 6144}));
            specs.push_back(make_zero_bf16_spec("blocks.0.attn.out_proj.weight", {6144, 6144}));
            specs.push_back(make_zero_bf16_spec("blocks.0.mlp.fc2.weight", {6144, 16384}));
            specs.push_back(make_zero_bf16_spec("blocks.59.norm1.weight", {6144}));
            CHECK_TRUE(write_minimal_safetensors(syn_6144, specs), "write syn_6144 failed");
        }
        H3DitProbeReport rep_6144{};
        CHECK_TRUE(probe_h3_dit_safetensors(syn_6144, rep_6144, &err),
                   "probe syn_6144 failed: " + err);
        std::cout << "[INFO] Probed H3.1 dynamic architecture: hidden=" << rep_6144.hidden_size
                  << " layers=" << rep_6144.num_layers << " heads=" << rep_6144.num_heads
                  << " ffn=" << rep_6144.ffn_hidden_size << "\n";
        CHECK_TRUE(rep_6144.hidden_size == 6144 && rep_6144.num_heads == 48 &&
                   rep_6144.num_layers == 60 && rep_6144.ffn_hidden_size == 16384 &&
                   rep_6144.variant == H3DitArchVariant::T2VA_Ref2VA,
                   "H3.1 dynamic hidden=6144 probe mismatch");

        // Explicit INT4 / AWQ / GPTQ rejection checks
        CHECK_TRUE(!validate_lossless_param_tag("int4_convrot", &err), "failed to reject int4_convrot tag");
        CHECK_TRUE(!validate_lossless_param_tag("model_awq_4bit.safetensors", &err), "failed to reject awq tag");
        CHECK_TRUE(!validate_lossless_param_tag("model_gptq_w4a16.safetensors", &err), "failed to reject gptq tag");

        const std::string bad_awq = std::string(kScratchDir) + "/sneaky_clean_name.safetensors";
        {
            RawTensorSpec qz;
            qz.name = "blocks.0.attn.qkv_proj.qzeros";
            qz.dtype = "I32";
            qz.shape = {64, 16};
            qz.bytes.assign(64 * 16 * 4, 0);
            CHECK_TRUE(write_minimal_safetensors(bad_awq, {qz}), "write bad_awq failed");
        }
        H3DitProbeReport bad_rep{};
        CHECK_TRUE(!probe_h3_dit_safetensors(bad_awq, bad_rep, &err),
                   "probe_h3_dit_safetensors failed to reject AWQ qzeros tensor");
        std::cout << "[INFO] Rejected sneaky AWQ tensor as expected: " << err << "\n";

        const std::string bad_u8 = std::string(kScratchDir) + "/sneaky_comfy_quant.safetensors";
        {
            const std::string qjson = "{\"format\":\"int4_blockwise\"}";
            RawTensorSpec cq;
            cq.name = "blocks.0.attn.qkv_proj.comfy_quant";
            cq.dtype = "U8";
            cq.shape = {static_cast<int64_t>(qjson.size())};
            cq.bytes.assign(qjson.begin(), qjson.end());
            CHECK_TRUE(write_minimal_safetensors(bad_u8, {cq}), "write bad_u8 failed");
        }
        CHECK_TRUE(!probe_h3_dit_safetensors(bad_u8, bad_rep, &err),
                   "probe_h3_dit_safetensors failed to reject comfy_quant int4");
        std::cout << "[PASS 1] Real DiT probing + H3(5120)/H3.1(6144) dynamic dims + INT4/AWQ/GPTQ rejection PASSED!\n";
    }

    // ========================================================================
    // TEST 2: FL2VA First/Last/Middle Guide Reinjection & lock_audio vs PyTorch CPU
    // ========================================================================
    {
        constexpr int32_t C_v = 24, T = 9, H = 4, W = 4;
        constexpr int32_t C_a = 32, S_a = 2, L_a = 20;
        const size_t v_numel = static_cast<size_t>(C_v * T * H * W);
        const size_t a_numel = static_cast<size_t>(C_a * S_a * L_a);
        const size_t single_f_numel = static_cast<size_t>(C_v * 1 * H * W);
        const size_t two_f_numel = static_cast<size_t>(C_v * 2 * H * W);

        std::mt19937 rng(20261219u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        auto rand_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            return v;
        };

        const std::vector<float> v_noise = rand_vec(v_numel);
        const std::vector<float> a_noise = rand_vec(a_numel);
        const std::vector<float> a_clean_full = rand_vec(a_numel);
        const std::vector<float> first_clean = rand_vec(single_f_numel);
        const std::vector<float> last_clean = rand_vec(single_f_numel);
        const std::vector<float> mid_guide_clean = rand_vec(two_f_numel);

        std::vector<VideoGuideSpec> v_guides(3);
        v_guides[0] = VideoGuideSpec{0, 1, 1.0f, first_clean};     // First frame
        v_guides[1] = VideoGuideSpec{-1, 1, 1.0f, last_clean};     // Last frame (T - 1 = 8)
        v_guides[2] = VideoGuideSpec{3, 2, 0.65f, mid_guide_clean}; // Arbitrary frames [3, 4] guide

        std::string err;
        KeyframeReinjectEngine engine;
        CHECK_TRUE(engine.configure_video(C_v, T, H, W, v_guides, &err),
                   "configure_video failed: " + err);
        CHECK_TRUE(engine.configure_audio(C_a, S_a, L_a, true, a_clean_full.data(), {}, &err),
                   "configure_audio(lock_audio=true) failed: " + err);

        H3DualPassScheduleConfig cfg;
        cfg.steps = 6;
        cfg.denoise = 1.0f;
        cfg.cfg_scale = 1.0f;
        cfg.shift_v = 12.0f;
        cfg.shift_a = 3.0f;
        cfg.lock_audio = true;

        std::vector<float> v_out_cpp(v_numel, 0.0f);
        std::vector<float> a_out_cpp(a_numel, 0.0f);
        int32_t evals = 0;

        // Deterministic linear velocity field so C++ and PyTorch CPU integrate identical ODE dynamics
        auto mock_velocity = [](const H3DualPassStepPlan& sp,
                                bool is_uncond,
                                const float* vx,
                                const float* ax,
                                float* out_vv,
                                float* out_va,
                                std::string*) -> bool {
            const float factor = is_uncond ? 0.35f : (0.80f + 0.15f * sp.sigma_v);
            for (size_t i = 0; i < static_cast<size_t>(24 * 9 * 4 * 4); ++i) {
                out_vv[i] = factor * vx[i] - 0.125f * std::sin(0.01f * static_cast<float>(i));
            }
            for (size_t i = 0; i < static_cast<size_t>(32 * 2 * 20); ++i) {
                out_va[i] = 0.5f * ax[i];
            }
            return true;
        };

        CHECK_TRUE(H3DualPassScheduler::run_euler_loop(
                       cfg, v_noise.data(), nullptr, v_out_cpp.data(), v_numel,
                       a_noise.data(), a_clean_full.data(), a_out_cpp.data(), a_numel,
                       mock_velocity, &engine, &evals, &err),
                   "run_euler_loop FL2VA failed: " + err);
        CHECK_TRUE(evals == 6, "expected 6 single-pass evaluations");

        // Verify audio stayed locked bit-for-bit to a_clean_full
        const ParityMetrics m_lock_aud = compute_metrics(a_out_cpp, a_clean_full);
        CHECK_TRUE(m_lock_aud.max_abs == 0.0, "lock_audio modified clean audio track");

        // Write inputs for PyTorch CPU reference comparison
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/fl2va_v_noise.bin", v_noise), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/fl2va_first.bin", first_clean), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/fl2va_last.bin", last_clean), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/fl2va_mid.bin", mid_guide_clean), "io err");

        // Also prepare TEST 5 inputs so one clean PyTorch CPU invocation verifies both TEST 2 & TEST 5
        const std::vector<float> b2_v_noise = rand_vec(v_numel);
        const std::vector<float> b2_v_init  = rand_vec(v_numel);
        const std::vector<float> b2_a_noise = rand_vec(a_numel);
        const std::vector<float> b2_a_init  = rand_vec(a_numel);
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/b2_v_noise.bin", b2_v_noise), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/b2_v_init.bin", b2_v_init), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/b2_a_noise.bin", b2_a_noise), "io err");
        CHECK_TRUE(write_f32_bin(std::string(kScratchDir) + "/b2_a_init.bin", b2_a_init), "io err");

        H3DualPassScheduleConfig cfg_b2 = H3DualPassScheduler::make_stage_b2_config(
            4, 0.50f, 3.5f, true, 12.0f, 3.0f);
        std::vector<float> b2_v_out_cpp(v_numel, 0.0f);
        std::vector<float> b2_a_out_cpp(a_numel, 0.0f);
        int32_t b2_evals = 0;
        auto mock_cfg_vel = [](const H3DualPassStepPlan& sp,
                               bool is_uncond,
                               const float* vx,
                               const float* ax,
                               float* out_vv,
                               float* out_va,
                               std::string*) -> bool {
            const float alpha = is_uncond ? 0.25f : 0.90f;
            const float bias  = is_uncond ? -0.05f : (0.10f * sp.sigma_v);
            for (size_t i = 0; i < static_cast<size_t>(24 * 9 * 4 * 4); ++i) {
                out_vv[i] = alpha * vx[i] + bias;
            }
            for (size_t i = 0; i < static_cast<size_t>(32 * 2 * 20); ++i) {
                out_va[i] = (is_uncond ? 0.20f : 0.70f) * ax[i] + (is_uncond ? 0.01f : -0.03f * sp.sigma_a);
            }
            return true;
        };
        CHECK_TRUE(H3DualPassScheduler::run_euler_loop(
                       cfg_b2, b2_v_noise.data(), b2_v_init.data(), b2_v_out_cpp.data(), v_numel,
                       b2_a_noise.data(), b2_a_init.data(), b2_a_out_cpp.data(), a_numel,
                       mock_cfg_vel, nullptr, &b2_evals, &err),
                   "run_euler_loop Stage B2 failed: " + err);
        CHECK_TRUE(b2_evals == 8, "Stage B2 CFG=3.5 4-step must run 8 model evaluations");

        // Unlocked dual-clock AV CFG=2.5 denoise=0.75 test
        H3DualPassScheduleConfig cfg_av{};
        cfg_av.steps = 5;
        cfg_av.denoise = 0.75f;
        cfg_av.cfg_scale = 2.5f;
        cfg_av.shift_v = 12.0f;
        cfg_av.shift_a = 3.0f;
        cfg_av.lock_audio = false;
        std::vector<float> av_v_out_cpp(v_numel, 0.0f);
        std::vector<float> av_a_out_cpp(a_numel, 0.0f);
        int32_t av_evals = 0;
        CHECK_TRUE(H3DualPassScheduler::run_euler_loop(
                       cfg_av, b2_v_noise.data(), b2_v_init.data(), av_v_out_cpp.data(), v_numel,
                       b2_a_noise.data(), b2_a_init.data(), av_a_out_cpp.data(), a_numel,
                       mock_cfg_vel, nullptr, &av_evals, &err),
                   "run_euler_loop AV unlocked failed: " + err);
        CHECK_TRUE(av_evals == 10, "5-step CFG=2.5 must run 10 model evaluations");

        const std::string py_script = std::string(kScratchDir) + "/oracle_modes.py";
        {
            std::ofstream py(py_script, std::ios::trunc);
            py << R"PY(
import os
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from safetensors.torch import load_file

scratch = ")PY" << kScratchDir << R"PY("
device = torch.device("cpu")

def shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    if sigma <= 0.0:
        return 0.0
    if sigma >= 1.0:
        return 1.0
    return (to_shift * sigma) / (from_shift + (to_shift - from_shift) * sigma)

def build_sigmas(steps: int, denoise: float, shift_v: float):
    table = [shift_sigma((i + 1) / 1000.0, 1.0, shift_v) for i in range(1000)]
    expanded = steps if denoise >= 0.9999 else max(steps, int(steps / np.float32(denoise)))
    step_factor = 1000.0 / float(expanded)
    full = [np.float32(table[max(0, min(999, 999 - int(s * step_factor)))]) for s in range(expanded)]
    full.append(np.float32(0.0))
    return full[-(steps + 1):]

# 1) FL2VA Reinjection Oracle
C_v, T, H, W = 24, 9, 4, 4
v_noise = torch.from_numpy(np.fromfile(f"{scratch}/fl2va_v_noise.bin", dtype=np.float32)).reshape(1, C_v, T, H, W)
first_c = torch.from_numpy(np.fromfile(f"{scratch}/fl2va_first.bin", dtype=np.float32)).reshape(1, C_v, 1, H, W)
last_c  = torch.from_numpy(np.fromfile(f"{scratch}/fl2va_last.bin", dtype=np.float32)).reshape(1, C_v, 1, H, W)
mid_c   = torch.from_numpy(np.fromfile(f"{scratch}/fl2va_mid.bin", dtype=np.float32)).reshape(1, C_v, 2, H, W)

x_clean = torch.zeros((1, C_v, T, H, W), dtype=torch.float32, device=device)
m_t = torch.zeros((1, 1, T, 1, 1), dtype=torch.float32, device=device)
x_clean[:, :, 0:1] = first_c
m_t[:, :, 0:1] = 1.0
x_clean[:, :, -1:] = last_c
m_t[:, :, -1:] = 1.0
x_clean[:, :, 3:5] = mid_c
m_t[:, :, 3:5] = float(np.float32(0.65))

sigmas_fl = build_sigmas(6, 1.0, 12.0)
x = v_noise.clone()
idx_sin = torch.sin(0.01 * torch.arange(C_v * T * H * W, dtype=torch.float32)).reshape(1, C_v, T, H, W)
for s in range(6):
    sv = float(sigmas_fl[s])
    sv_next = float(sigmas_fl[s + 1])
    x_in = (1.0 - m_t) * x + m_t * ((1.0 - sv) * x_clean + sv * v_noise)
    v_pred = (0.80 + 0.15 * sv) * x_in - 0.125 * idx_sin
    x_next = x_in + (sv_next - sv) * v_pred
    x = (1.0 - m_t) * x_next + m_t * x_clean
x.numpy().astype(np.float32).tofile(f"{scratch}/fl2va_py_out.bin")

# 2) Stage B2 (steps=4, denoise=0.50, cfg=3.5, lock_audio=True)
b2_vn = torch.from_numpy(np.fromfile(f"{scratch}/b2_v_noise.bin", dtype=np.float32))
b2_vi = torch.from_numpy(np.fromfile(f"{scratch}/b2_v_init.bin", dtype=np.float32))
b2_an = torch.from_numpy(np.fromfile(f"{scratch}/b2_a_noise.bin", dtype=np.float32))
b2_ai = torch.from_numpy(np.fromfile(f"{scratch}/b2_a_init.bin", dtype=np.float32))

sig_b2 = build_sigmas(4, 0.50, 12.0)
xv = (1.0 - float(sig_b2[0])) * b2_vi + float(sig_b2[0]) * b2_vn
for s in range(4):
    sv = float(sig_b2[s])
    svn = float(sig_b2[s + 1])
    vc = 0.90 * xv + 0.10 * sv
    vu = 0.25 * xv - 0.05
    vg = vu + 3.5 * (vc - vu)
    xv = xv + (svn - sv) * vg
xv.numpy().astype(np.float32).tofile(f"{scratch}/b2_v_py_out.bin")

# 3) Dual-clock unlocked AV (steps=5, denoise=0.75, cfg=2.5, lock_audio=False)
sig_av_v = build_sigmas(5, 0.75, 12.0)
sig_av_a = [np.float32(shift_sigma(float(sv), 12.0, 3.0)) for sv in sig_av_v]
xv2 = (1.0 - float(sig_av_v[0])) * b2_vi + float(sig_av_v[0]) * b2_vn
xa2 = (1.0 - float(sig_av_a[0])) * b2_ai + float(sig_av_a[0]) * b2_an
for s in range(5):
    sv, svn = float(sig_av_v[s]), float(sig_av_v[s + 1])
    sa, san = float(sig_av_a[s]), float(sig_av_a[s + 1])
    vcv = 0.90 * xv2 + 0.10 * sv
    vuv = 0.25 * xv2 - 0.05
    vgv = vuv + 2.5 * (vcv - vuv)
    xv2 = xv2 + (svn - sv) * vgv

    vca = 0.70 * xa2 - 0.03 * sa
    vua = 0.20 * xa2 + 0.01
    vga = vua + 2.5 * (vca - vua)
    xa2 = xa2 + (san - sa) * vga
xv2.numpy().astype(np.float32).tofile(f"{scratch}/av_v_py_out.bin")
xa2.numpy().astype(np.float32).tofile(f"{scratch}/av_a_py_out.bin")

# 4) Real Multi-LoRA PyTorch CPU Oracle on token_refiner.blocks.0.attn.out_proj [5376, 7168]
if os.path.exists(")PY" << kLora1Path << R"PY(") and os.path.exists(")PY" << kLora2Path << R"PY("):
    l1 = load_file(")PY" << kLora1Path << R"PY(", device="cpu")
    l2 = load_file(")PY" << kLora2Path << R"PY(", device="cpu")
    k_a = "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_A.weight"
    k_b = "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_B.weight"
    delta1 = 0.75 * (l1[k_b].to(torch.float64) @ l1[k_a].to(torch.float64))
    delta2 = -0.35 * (l2[k_b].to(torch.float64) @ l2[k_a].to(torch.float64))
    (delta1 + delta2).to(torch.float32).numpy().tofile(f"{scratch}/lora_real_py_delta.bin")
)PY";
        }

        const bool has_py_torch = can_run_python_torch_oracle();
        if (!has_py_torch && !require_real_models()) {
            std::cout << "[SKIP] Python torch oracle unavailable; verifying C++ FL2VA anchors & B2 locked audio\n";
            for (int32_t c = 0; c < C_v; ++c) {
                const size_t hw = static_cast<size_t>(H * W);
                for (size_t i = 0; i < hw; ++i) {
                    const float got_first = v_out_cpp[(static_cast<size_t>(c * T + 0)) * hw + i];
                    const float got_last  = v_out_cpp[(static_cast<size_t>(c * T + (T - 1))) * hw + i];
                    CHECK_TRUE(std::abs(got_first - first_clean[static_cast<size_t>(c) * hw + i]) < 1e-7f,
                               "First frame anchor mismatch");
                    CHECK_TRUE(std::abs(got_last - last_clean[static_cast<size_t>(c) * hw + i]) < 1e-7f,
                               "Last frame anchor mismatch");
                }
            }
            const ParityMetrics m_b2_a = compute_metrics(b2_a_out_cpp, b2_a_init);
            CHECK_TRUE(m_b2_a.max_abs == 0.0, "Stage B2 locked audio mismatch");
        } else {
            CHECK_TRUE(run_python_cpu_oracle(py_script), "PyTorch CPU oracle script failed");

            std::vector<float> fl2va_py;
            CHECK_TRUE(read_f32_bin(std::string(kScratchDir) + "/fl2va_py_out.bin", fl2va_py), "read fl2va_py failed");
            const ParityMetrics m_fl = compute_metrics(v_out_cpp, fl2va_py);
            std::cout << "[PARITY FL2VA Reinject 6-step] cos=" << m_fl.cos_sim
                      << " relL2=" << m_fl.rel_l2 << " max_abs=" << m_fl.max_abs << "\n";
            CHECK_TRUE(m_fl.rel_l2 < 1e-6 && m_fl.cos_sim > 0.999999,
                       "FL2VA reinject PyTorch parity failed");

            for (int32_t c = 0; c < C_v; ++c) {
                const size_t hw = static_cast<size_t>(H * W);
                for (size_t i = 0; i < hw; ++i) {
                    const float got_first = v_out_cpp[(static_cast<size_t>(c * T + 0)) * hw + i];
                    const float got_last  = v_out_cpp[(static_cast<size_t>(c * T + (T - 1))) * hw + i];
                    CHECK_TRUE(std::abs(got_first - first_clean[static_cast<size_t>(c) * hw + i]) < 1e-7f,
                               "First frame anchor mismatch");
                    CHECK_TRUE(std::abs(got_last - last_clean[static_cast<size_t>(c) * hw + i]) < 1e-7f,
                               "Last frame anchor mismatch");
                }
            }
            std::cout << "[PASS 2] FL2VA First/Last/Arbitrary Guide Reinjection & lock_audio Parity PASSED!\n";

            std::vector<float> b2_v_py, av_v_py, av_a_py;
            CHECK_TRUE(read_f32_bin(std::string(kScratchDir) + "/b2_v_py_out.bin", b2_v_py), "read b2_v_py failed");
            CHECK_TRUE(read_f32_bin(std::string(kScratchDir) + "/av_v_py_out.bin", av_v_py), "read av_v_py failed");
            CHECK_TRUE(read_f32_bin(std::string(kScratchDir) + "/av_a_py_out.bin", av_a_py), "read av_a_py failed");

            const ParityMetrics m_b2_v = compute_metrics(b2_v_out_cpp, b2_v_py);
            const ParityMetrics m_b2_a = compute_metrics(b2_a_out_cpp, b2_a_init);
            const ParityMetrics m_av_v = compute_metrics(av_v_out_cpp, av_v_py);
            const ParityMetrics m_av_a = compute_metrics(av_a_out_cpp, av_a_py);
            std::cout << "[PARITY Stage B2 denoise=0.50 CFG=3.5] video relL2=" << m_b2_v.rel_l2
                      << " cos=" << m_b2_v.cos_sim << " | locked_audio max_abs=" << m_b2_a.max_abs << "\n";
            std::cout << "[PARITY DualClock AV denoise=0.75 CFG=2.5] video relL2=" << m_av_v.rel_l2
                      << " | audio relL2=" << m_av_a.rel_l2 << " cos=" << m_av_a.cos_sim << "\n";
            CHECK_TRUE(m_b2_v.rel_l2 < 1e-6 && m_b2_v.cos_sim > 0.999999 && m_b2_a.max_abs == 0.0,
                       "Stage B2 parity failed");
            CHECK_TRUE(m_av_v.rel_l2 < 1e-6 && m_av_a.rel_l2 < 1e-6 && m_av_a.cos_sim > 0.999999,
                       "DualClock AV CFG parity failed");
        }

        // Verify NaN/Inf interception in apply_cfg_guidance
        std::vector<float> nan_buf = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        std::vector<float> ok_buf  = {0.5f, 0.5f, 0.5f};
        std::vector<float> out_cfg(3, 0.0f);
        CHECK_TRUE(!H3DualPassScheduler::apply_cfg_guidance(
                       nan_buf.data(), ok_buf.data(), out_cfg.data(), 3, 2.0f, &err),
                   "apply_cfg_guidance failed to reject NaN");
        std::vector<float> huge_cond = {3.0e38f};
        std::vector<float> huge_uncond = {-3.0e38f};
        CHECK_TRUE(!H3DualPassScheduler::apply_cfg_guidance(
                       huge_cond.data(), huge_uncond.data(), out_cfg.data(), 1, 5.0f, &err),
                   "apply_cfg_guidance failed to reject Inf overflow");
        std::cout << "[PASS 5] H3DualPassScheduler CFG>1 + Stage B2 denoise=0.50 + NaN/Inf Guard PASSED!\n";
    }

    // ========================================================================
    // TEST 3: Cross-Module MultimodalCondPacker with AudioVaeEncoderCpu + VideoVaeMultiFrameEncoderCpu
    // ========================================================================
    {
        std::string err;
        // Canvas / 17k+5 validation checks
        CHECK_TRUE(!MultimodalCondPacker::validate_canvas_and_frames(60, 64, 5, false, &err),
                   "failed to reject non-32-multiple width");
        CHECK_TRUE(!MultimodalCondPacker::validate_canvas_and_frames(64, 64, 10, false, &err),
                   "failed to reject non-(17k+5) frame count");
        CHECK_TRUE(MultimodalCondPacker::validate_canvas_and_frames(64, 64, 22, false, &err),
                   "rejected valid 17*1+5=22 frame count");

        if ((!std::filesystem::exists(kAudioVaePath) || !std::filesystem::exists(kVideoVaePath)) && !require_real_models()) {
            std::cout << "[SKIP] Audio/Video VAE checkpoints absent; skipping real encode_and_pack in TEST 3\n";
        } else {
            audio_vae::AudioVaeEncoderCpu audio_enc;
            video_vae::VideoVaeMultiFrameEncoderCpu video_enc;
            CHECK_TRUE(audio_enc.load(kAudioVaePath, &err), "AudioVaeEncoderCpu load failed: " + err);
            CHECK_TRUE(video_enc.load(kVideoVaePath, &err), "VideoVaeMultiFrameEncoderCpu load failed: " + err);

        // 1) Picture 64x64 T=1
        RawPictureRefInput pic;
        pic.height = 64;
        pic.width = 64;
        pic.rgb_ncthw_neg1_1.resize(3 * 64 * 64);
        for (size_t i = 0; i < pic.rgb_ncthw_neg1_1.size(); ++i) {
            pic.rgb_ncthw_neg1_1[i] = 0.5f * std::sin(0.013f * static_cast<float>(i));
        }

        // 2) Audio+Video clip: 32x64 (rectangular 32-aligned), T=5 (17*0+5), 0.5s stereo @ 32kHz
        RawAudioVideoRefInput av;
        av.num_frames = 5;
        av.height = 32;
        av.width = 64;
        av.rgb_ncthw_neg1_1.resize(3 * 5 * 32 * 64);
        for (size_t i = 0; i < av.rgb_ncthw_neg1_1.size(); ++i) {
            av.rgb_ncthw_neg1_1[i] = 0.4f * std::cos(0.007f * static_cast<float>(i));
        }
        av.num_audio_samples = 16000;
        av.stereo_planar_2xn.resize(2 * 16000);
        for (int32_t s = 0; s < 16000; ++s) {
            const float t = static_cast<float>(s) / 32000.0f;
            av.stereo_planar_2xn[static_cast<size_t>(s)] = 0.3f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * t);
            av.stereo_planar_2xn[16000u + static_cast<size_t>(s)] = 0.3f * std::cos(2.0f * std::numbers::pi_v<float> * 330.0f * t);
        }

        // 3) Standalone Audio: 0.25s stereo @ 32kHz (8000 samples)
        RawAudioRefInput aud;
        aud.num_audio_samples = 8000;
        aud.stereo_planar_2xn.resize(2 * 8000);
        for (int32_t s = 0; s < 8000; ++s) {
            const float t = static_cast<float>(s) / 32000.0f;
            aud.stereo_planar_2xn[static_cast<size_t>(s)] = 0.25f * std::sin(2.0f * std::numbers::pi_v<float> * 520.0f * t);
            aud.stereo_planar_2xn[8000u + static_cast<size_t>(s)] = -0.25f * std::sin(2.0f * std::numbers::pi_v<float> * 520.0f * t);
        }

        MultimodalPackedCondBundle bundle;
        CHECK_TRUE(MultimodalCondPacker::encode_and_pack(
                       &audio_enc, &video_enc,
                       std::span<const RawPictureRefInput>(&pic, 1),
                       std::span<const RawAudioVideoRefInput>(&av, 1),
                       std::span<const RawAudioRefInput>(&aud, 1),
                       bundle, 4, {1, 2, 2}, &err),
                   "MultimodalCondPacker::encode_and_pack failed: " + err);

        std::cout << "[INFO] Packed Multimodal Cond Bundle: tags=" << bundle.canonical_tag_prefix
                  << " cond_videos_flat=" << bundle.cond_videos_flat.size()
                  << " cond_audios_flat=" << bundle.cond_audios_flat.size() << "\n";

        CHECK_TRUE(bundle.canonical_tag_prefix == "<Picture 1><Audio 1><Video 1><Audio 2>",
                   "ComfyUI multimodal tag ordering mismatch: " + bundle.canonical_tag_prefix);
        CHECK_TRUE(bundle.ordered_items.size() == 4, "ordered_items count mismatch");
        CHECK_TRUE(bundle.ordered_items[0].comfy_kind == H3ComfySegmentKind::RefImg &&
                   bundle.ordered_items[1].comfy_kind == H3ComfySegmentKind::CondAudio &&
                   bundle.ordered_items[2].comfy_kind == H3ComfySegmentKind::Cond &&
                   bundle.ordered_items[3].comfy_kind == H3ComfySegmentKind::RefAudio,
                   "ordered_items comfy_kind sequence mismatch");
        CHECK_TRUE(bundle.video_metas.size() == 2 && bundle.audio_metas.size() == 2,
                   "video_metas / audio_metas count mismatch");

        // Picture 64x64 -> [1, 24, 1, 4, 4] -> tokens = 1 * 2 * 2 = 4
        CHECK_TRUE(bundle.video_metas[0].shape == (std::array<int64_t, 5>{1, 24, 1, 4, 4}) &&
                   bundle.video_metas[0].token_len == 4,
                   "Picture latent shape/tokens mismatch");
        // Video 32x64, T=5 -> [1, 24, 2, 2, 4] -> tokens = 2 * 1 * 2 = 4
        CHECK_TRUE(bundle.video_metas[1].shape == (std::array<int64_t, 5>{1, 24, 2, 2, 4}) &&
                   bundle.video_metas[1].token_len == 4,
                   "AV Video latent shape/tokens mismatch");
        // Audio 16000 -> [1, 32, 2, 20]; Audio 8000 -> [1, 32, 2, 10]
        CHECK_TRUE(bundle.audio_metas[0].shape == (std::array<int64_t, 4>{1, 32, 2, 20}) &&
                   bundle.audio_metas[1].shape == (std::array<int64_t, 4>{1, 32, 2, 10}),
                   "Audio latent shapes mismatch");

        const auto views = bundle.make_video_views();
        CHECK_TRUE(views.size() == 2 && views[1].key == "cond_video_1" &&
                   views[1].data == bundle.cond_videos_flat.data() + bundle.video_metas[1].offset,
                   "make_video_views pointer/offset mismatch");
        std::cout << "[PASS 3] Cross-Module AudioVaeEncoderCpu + VideoVaeMultiFrameEncoderCpu Packing PASSED!\n";
        }
    }

    // ========================================================================
    // TEST 4: Multi-LoRA Sequential Fold & Superposition Equivalence (Real + Synthetic)
    // ========================================================================
    {
        std::string err;
        const bool has_real_loras = std::filesystem::exists(kLora1Path) &&
                                    std::filesystem::exists(kLora2Path) &&
                                    std::filesystem::exists(kLoraTurboPath);
        if (!has_real_loras && !require_real_models()) {
            std::cout << "[SKIP] Real H3 LoRA checkpoints absent in " << r9700::default_models_dir() << "\n";
        } else {
            SafetensorsMmap st_l1, st_turbo;
            CHECK_TRUE(st_l1.open(kLora1Path, &err), "open Lora1 failed: " + err);
            CHECK_TRUE(st_turbo.open(kLoraTurboPath, &err), "open LoraTurbo failed: " + err);

            std::vector<LoraLayerEntry> entries1, entries_turbo;
            CHECK_TRUE(MultiLoraComposer::inspect_lora_safetensors(st_l1, entries1, &err),
                       "inspect Lora1 failed: " + err);
            CHECK_TRUE(MultiLoraComposer::inspect_lora_safetensors(st_turbo, entries_turbo, &err),
                       "inspect LoraTurbo failed: " + err);
            std::cout << "[INFO] Inspected real H3 LoRAs: Combat_V2 modules=" << entries1.size()
                      << " (rank=" << entries1.front().rank << "), Turbo_v4 modules=" << entries_turbo.size()
                      << " (rank=" << entries_turbo.front().rank << ")\n";
            CHECK_TRUE(entries1.size() == 208 && entries1.front().rank == 16, "Combat_V2 LoRA inspect mismatch");
            CHECK_TRUE(entries_turbo.size() == 208 && entries_turbo.front().rank == 64, "Turbo LoRA inspect mismatch");

            constexpr int32_t N_real = 5376;
            constexpr int32_t K_real = 7168;
            const size_t numel_real = static_cast<size_t>(N_real) * static_cast<size_t>(K_real);
            std::vector<float> zero_base(numel_real, 0.0f);
            std::vector<H3LoraSpec> real_loras = {
                H3LoraSpec{kLora1Path, 0.75f, false},
                H3LoraSpec{kLora2Path, -0.35f, false},
            };
            MultiLoraFoldSummary summary{};
            CHECK_TRUE(MultiLoraComposer::fold_linear_f32(
                           real_loras, "token_refiner.blocks.0.attn.out_proj",
                           zero_base.data(), N_real, K_real, &summary, &err),
                       "fold_linear_f32 real LoRAs failed: " + err);
            CHECK_TRUE(summary.loras_applied == 2 && summary.matched_modules == 2,
                       "real LoRA summary mismatch");

            const std::string real_delta_bin = std::string(kScratchDir) + "/lora_real_py_delta.bin";
            if (std::filesystem::exists(real_delta_bin)) {
                std::vector<float> py_real_delta;
                CHECK_TRUE(read_f32_bin(real_delta_bin, py_real_delta),
                           "read lora_real_py_delta.bin failed");
                const ParityMetrics m_real_lora = compute_metrics(zero_base, py_real_delta);
                std::cout << "[PARITY Real 2-LoRA Fold 5376x7168] cos=" << m_real_lora.cos_sim
                          << " relL2=" << m_real_lora.rel_l2 << " max_abs=" << m_real_lora.max_abs << "\n";
                CHECK_TRUE(m_real_lora.rel_l2 < 1e-6 && m_real_lora.cos_sim > 0.999999,
                           "Real 2-LoRA PyTorch parity failed");
            }
        }

        // Superposition consistency check + explicit alpha + diff key support
        constexpr int32_t Ns = 64, Ks = 96, Rs = 8;
        std::mt19937 rng(42u);
        std::normal_distribution<float> dist(0.0f, 0.2f);
        auto rvec = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            return v;
        };
        const std::string syn_l1 = std::string(kScratchDir) + "/syn_lora_alpha.safetensors";
        const std::string syn_l2 = std::string(kScratchDir) + "/syn_lora_diff.safetensors";
        CHECK_TRUE(write_minimal_safetensors(syn_l1, {
            make_f32_spec("diffusion_model.blocks.0.mlp.fc2.lora_down.weight", {Rs, Ks}, rvec(Rs * Ks)),
            make_f32_spec("diffusion_model.blocks.0.mlp.fc2.lora_up.weight", {Ns, Rs}, rvec(Ns * Rs)),
            make_f32_spec("diffusion_model.blocks.0.mlp.fc2.alpha", {}, {4.0f}),
        }), "write syn_l1 failed");
        CHECK_TRUE(write_minimal_safetensors(syn_l2, {
            make_f32_spec("blocks.0.mlp.fc2.lora_A.weight", {Rs, Ks}, rvec(Rs * Ks)),
            make_f32_spec("blocks.0.mlp.fc2.lora_B.weight", {Ns, Rs}, rvec(Ns * Rs)),
            make_f32_spec("blocks.0.mlp.fc2.diff", {Ns, Ks}, rvec(Ns * Ks)),
        }), "write syn_l2 failed");

        const std::vector<float> base_w = rvec(Ns * Ks);
        const std::vector<H3LoraSpec> syn_specs = {
            H3LoraSpec{syn_l1, 0.85f, false},
            H3LoraSpec{syn_l2, -0.45f, false},
        };
        double sup_rel_l2 = 1.0;
        CHECK_TRUE(MultiLoraComposer::verify_superposition_consistency(
                       syn_specs, "blocks.0.mlp.fc2", base_w.data(), Ns, Ks, sup_rel_l2, &err),
                   "verify_superposition_consistency failed: " + err);
        std::cout << "[INFO] Multi-LoRA Superposition Consistency (alpha + diff): relL2=" << sup_rel_l2 << "\n";
        CHECK_TRUE(sup_rel_l2 < 1e-6, "superposition consistency relL2 >= 1e-6");
        std::cout << "[PASS 4] MultiLoraComposer Real + Alpha/Diff Superposition Equivalence PASSED!\n";
    }

    std::cout << "=== ALL P2_MODEL_MODES CPU TESTS & PYTORCH PARITY GATES PASSED ===\n";
    return 0;
}
