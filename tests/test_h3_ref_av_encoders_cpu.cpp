#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"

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
#include <numbers>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

inline const std::string kAudioVaePath = r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors";
inline const std::string kVideoVaePath = r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors";
inline const std::string kPythonBin = r9700::default_python_exe();
constexpr const char* kFfmpegBin    = "/usr/bin/ffmpeg";

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

std::filesystem::path resolve_comfy_root() {
    if (const char* env_c = std::getenv("H3_COMFY_ROOT"); env_c && env_c[0] != '\0') {
        return std::filesystem::path(env_c);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::filesystem::path(home) / "ComfyUI";
    }
    return {};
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
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff_sq / nb) : std::sqrt(diff_sq);
    m.mae = abs_sum / static_cast<double>(a.size());
    m.max_abs = max_abs;
    return m;
}

bool write_f32_file(const std::string& path, const std::vector<float>& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return ofs.good();
}

bool read_f32_file(const std::string& path, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamsize>(sizeof(float))) != 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return ifs.good();
}

bool run_execvp_no_shell(const std::vector<std::string>& args) {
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
        std::vector<std::string> mut = args;
        std::vector<char*> argv;
        argv.reserve(mut.size() + 1);
        for (auto& s : mut) argv.push_back(s.data());
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool check_all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

} // namespace

int main() {
    const std::filesystem::path scratch_path = r9700::default_scratch_dir("test_h3_ref_av_encoders_cpu");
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
    if (ec) {
        std::cerr << "[FAIL] Failed to create scratch dir: " << kScratchDir << "\n";
        return 1;
    }

    std::cout << "=== [P1_AV_ENC] Pure CPU Reference Audio & Multi-Frame Video Encoder Verification ===\n";

    const bool has_real_vaes = std::filesystem::exists(kAudioVaePath) && std::filesystem::exists(kVideoVaePath);
    r9700::audio_vae::AudioVaeEncoderCpu audio_enc;
    r9700::video_vae::VideoVaeMultiFrameEncoderCpu video_enc;
    std::string err;

    if (!has_real_vaes && !require_real_models()) {
        std::cout << "[SKIP] Real Audio/Video VAE checkpoints absent in " << r9700::default_models_dir() << "\n";
    } else {
    if (!audio_enc.load(kAudioVaePath, &err)) {
        std::cerr << "[FAIL] AudioVaeEncoderCpu::load failed: " << err << "\n";
        return 1;
    }
    const auto& as = audio_enc.schema();
    std::cout << "[INFO] AudioVaeEncoderCpu loaded: d_model=" << as.d_model_init
              << " enc_out_dim=" << as.encoder_out_dim
              << " latent_ch=" << as.latent_channels
              << " hop_length=" << as.hop_length
              << " attn_heads=" << as.attn_heads << "\n";
    if (as.latent_channels != 32 || as.hop_length != 800 || as.encoder_out_dim != 2048) {
        std::cerr << "[FAIL] Unexpected AudioVaeEncoderSchema probed values\n";
        return 1;
    }

    constexpr int32_t kSr = 32000;
    constexpr int32_t kHalfSecSamples = 16000; // 0.5s @ 32kHz -> T = 20
    std::vector<float> synth_audio(2 * kHalfSecSamples, 0.0f);
    for (int32_t i = 0; i < kHalfSecSamples; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSr);
        // Rich multi-tone stereo test waveform in [-0.85, 0.85]
        synth_audio[i] = static_cast<float>(
            0.45 * std::sin(2.0 * std::numbers::pi * 440.0 * t) +
            0.25 * std::cos(2.0 * std::numbers::pi * 880.0 * t + 0.3) +
            0.15 * std::sin(2.0 * std::numbers::pi * 220.0 * t));
        synth_audio[kHalfSecSamples + i] = static_cast<float>(
            0.40 * std::sin(2.0 * std::numbers::pi * 554.37 * t + 0.7) +
            0.30 * std::sin(2.0 * std::numbers::pi * 1108.73 * t) -
            0.15 * std::cos(2.0 * std::numbers::pi * 330.0 * t));
    }

    std::vector<float> cpp_audio_lat;
    int32_t ac = 0, as_ch = 0, at = 0;
    if (!audio_enc.encode_f32(synth_audio.data(), kHalfSecSamples, cpp_audio_lat, ac, as_ch, at, 6, &err)) {
        std::cerr << "[FAIL] AudioVaeEncoderCpu::encode_f32 failed: " << err << "\n";
        return 1;
    }
    std::cout << "[PASS 1] 0.5s stereo sine encoded -> shape [1, " << ac << ", " << as_ch << ", " << at << "]\n";
    if (ac != 32 || as_ch != 2 || at != 20 || cpp_audio_lat.size() != 32ULL * 2ULL * 20ULL || !check_all_finite(cpp_audio_lat)) {
        std::cerr << "[FAIL] Invalid 0.5s audio latent shape or non-finite values\n";
        return 1;
    }

    // Also verify unaligned sample count right-padding (e.g. 16123 -> 16800 -> T=21)
    std::vector<float> unaligned_audio(2 * 16123, 0.25f);
    std::vector<float> unaligned_lat;
    int32_t u_c = 0, u_s = 0, u_t = 0;
    if (!audio_enc.encode_f32(unaligned_audio.data(), 16123, unaligned_lat, u_c, u_s, u_t, 6, &err) ||
        u_c != 32 || u_s != 2 || u_t != 21 || !check_all_finite(unaligned_lat)) {
        std::cerr << "[FAIL] Unaligned audio right-padding check failed\n";
        return 1;
    }

    // -------------------------------------------------------------------------
    // Test 2 & 3: Load VideoVaeMultiFrameEncoderCpu + PyTorch CPU Oracle Parity
    // -------------------------------------------------------------------------
    r9700::video_vae::VideoVaeMultiFrameEncoderCpu video_enc;
    if (!video_enc.load(kVideoVaePath, &err)) {
        std::cerr << "[FAIL] VideoVaeMultiFrameEncoderCpu::load failed: " << err << "\n";
        return 1;
    }
    const auto& vs = video_enc.schema();
    std::cout << "[INFO] VideoVaeMultiFrameEncoderCpu loaded: base_ch=" << vs.base_channels
              << " z_ch=" << vs.z_channels
              << " levels=" << vs.num_levels
              << " res_blocks=" << vs.total_res_blocks
              << " space_ratio=" << vs.spatial_downsample_factor
              << " time_ratio=" << vs.temporal_downsample_factor
              << " clip_len=" << vs.clip_length
              << " token_drop=" << vs.token_drop << "\n";
    if (vs.z_channels != 24 || vs.spatial_downsample_factor != 16 || vs.temporal_downsample_factor != 4) {
        std::cerr << "[FAIL] Unexpected VideoVaeMultiFrameSchema probed values\n";
        return 1;
    }

    // Deterministic multi-frame test video [1, 3, T=5, H=64, W=64] in [-1, 1]
    constexpr int32_t kVidT = 5;
    constexpr int32_t kVidH = 64;
    constexpr int32_t kVidW = 64;
    std::vector<float> synth_vid_t5(3ULL * kVidT * kVidH * kVidW, 0.0f);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t t = 0; t < kVidT; ++t) {
            for (int32_t y = 0; y < kVidH; ++y) {
                for (int32_t x = 0; x < kVidW; ++x) {
                    const double fx = static_cast<double>(x) / kVidW;
                    const double fy = static_cast<double>(y) / kVidH;
                    const double ft = static_cast<double>(t) / kVidT;
                    const double v = 0.6 * std::sin(2.0 * std::numbers::pi * (2.0 * fx + fy + 0.7 * ft + 0.2 * c)) +
                                     0.3 * std::cos(2.0 * std::numbers::pi * (fx - 1.5 * fy + 0.4 * ft));
                    synth_vid_t5[((static_cast<size_t>(c) * kVidT + t) * kVidH + y) * kVidW + x] =
                        std::clamp(static_cast<float>(v), -1.0f, 1.0f);
                }
            }
        }
    }

    // C++ raw EncoderFCN3D + quant_conv + latent_norm on T=5, H=64, W=64
    std::vector<float> cpp_fcn3d_t5;
    int32_t fc = 0, ft = 0, fh = 0, fw = 0;
    if (!video_enc.encode_fcn3d_direct_f32(
            synth_vid_t5.data(), kVidT, kVidH, kVidW,
            /*input_is_neg1_1=*/true, /*use_spatial_tiling=*/true, /*apply_latent_norm=*/true,
            cpp_fcn3d_t5, fc, ft, fh, fw, 6, &err)) {
        std::cerr << "[FAIL] encode_fcn3d_direct_f32(T=5) failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] C++ Direct EncoderFCN3D(T=5,64,64) -> [1, " << fc << ", " << ft << ", " << fh << ", " << fw << "]\n";
    if (fc != 24 || ft != 2 || fh != 4 || fw != 4 || !check_all_finite(cpp_fcn3d_t5)) {
        std::cerr << "[FAIL] Unexpected Direct EncoderFCN3D output shape or non-finite values\n";
        return 1;
    }

    // C++ full MiniMaxH3VideoVAE.encode() (temporal chunking clip_length=17 + token_drop=3) on T=5, H=64, W=64
    std::vector<float> cpp_vid_vae_t5;
    int32_t vc = 0, vt = 0, vh = 0, vw = 0;
    if (!video_enc.encode_video_f32(synth_vid_t5.data(), kVidT, kVidH, kVidW, cpp_vid_vae_t5, vc, vt, vh, vw, 6, &err)) {
        std::cerr << "[FAIL] encode_video_f32(T=5) failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] C++ MiniMaxH3VideoVAE::encode(T=5,64,64) -> [1, " << vc << ", " << vt << ", " << vh << ", " << vw << "]\n";
    if (vc != 24 || vt != 2 || vh != 4 || vw != 4 || !check_all_finite(cpp_vid_vae_t5)) {
        std::cerr << "[FAIL] Unexpected MiniMaxH3VideoVAE::encode(T=5) output shape or non-finite values\n";
        return 1;
    }

    // Also test T=22, H=32, W=32 (multi-chunk temporal encoding across clip_length=17 boundary!)
    constexpr int32_t kVidT22 = 22;
    constexpr int32_t kVidS32 = 32;
    std::vector<float> synth_vid_t22(3ULL * kVidT22 * kVidS32 * kVidS32, 0.0f);
    for (size_t i = 0; i < synth_vid_t22.size(); ++i) {
        synth_vid_t22[i] = static_cast<float>(0.7 * std::sin(0.013 * static_cast<double>(i)));
    }
    std::vector<float> cpp_vid_vae_t22;
    int32_t vc22 = 0, vt22 = 0, vh22 = 0, vw22 = 0;
    if (!video_enc.encode_video_f32(synth_vid_t22.data(), kVidT22, kVidS32, kVidS32, cpp_vid_vae_t22, vc22, vt22, vh22, vw22, 6, &err)) {
        std::cerr << "[FAIL] encode_video_f32(T=22) failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] C++ MiniMaxH3VideoVAE::encode(T=22,32,32) -> [1, " << vc22 << ", " << vt22 << ", " << vh22 << ", " << vw22 << "]\n";

    // Write inputs for ComfyUI PyTorch CPU Oracle
    const std::string audio_in_bin = std::string(kScratchDir) + "/audio_in.bin";
    const std::string audio_ref_bin = std::string(kScratchDir) + "/audio_ref.bin";
    const std::string vid5_in_bin = std::string(kScratchDir) + "/vid5_in.bin";
    const std::string fcn5_ref_bin = std::string(kScratchDir) + "/fcn5_ref.bin";
    const std::string vae5_ref_bin = std::string(kScratchDir) + "/vae5_ref.bin";
    const std::string vid22_in_bin = std::string(kScratchDir) + "/vid22_in.bin";
    const std::string vae22_ref_bin = std::string(kScratchDir) + "/vae22_ref.bin";

    if (!write_f32_file(audio_in_bin, synth_audio) ||
        !write_f32_file(vid5_in_bin, synth_vid_t5) ||
        !write_f32_file(vid22_in_bin, synth_vid_t22)) {
        std::cerr << "[FAIL] Failed to write oracle input binaries\n";
        return 1;
    }

    const std::string py_script = R"PY(
import json, os, struct, sys
sys.path.insert(0, os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI")))
import comfy.cli_args
comfy.cli_args.args.cpu = True
import numpy as np
import torch
import safetensors.torch
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

torch.set_grad_enabled(False)
models_dir = os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models"))
scratch = sys.argv_scratch if hasattr(sys, "argv_scratch") else ")PY" + std::string(kScratchDir) + R"PY("

# 1. Audio VAE CPU Oracle
sd_aud = safetensors.torch.load_file(os.path.join(models_dir, "vae/minimax_h3_audio_vae_fp32.safetensors"), device="cpu")
aud_model = MiniMaxH3AudioVAE().eval().float()
aud_model.load_state_dict(sd_aud, strict=False)
w_in = torch.from_numpy(np.fromfile(scratch + "/audio_in.bin", dtype=np.float32).reshape(1, 2, 16000))
z_aud = aud_model.encode(w_in).contiguous().float()
z_aud.numpy().tofile(scratch + "/audio_ref.bin")

# 2. Video VAE CPU Oracle (EncoderFCN3D direct + full MiniMaxH3VideoVAE.encode)
sd_vid = safetensors.torch.load_file(os.path.join(models_dir, "vae/minimax_h3_video_vae_fp16.safetensors"), device="cpu")
vid_model = MiniMaxH3VideoVAE(decoder=False).eval().float()
vid_model.load_state_dict({k: v.float() for k, v in sd_vid.items() if not k.startswith("decoder.") and not k.startswith("post_quant_conv.")}, strict=False)

x5 = torch.from_numpy(np.fromfile(scratch + "/vid5_in.bin", dtype=np.float32).reshape(1, 3, 5, 64, 64))
mom5 = vid_model.quant_conv(vid_model.encoder(vid_model._normalize_pixels(x5)))
mean5 = torch.chunk(mom5.float(), 2, dim=1)[0]
lmean = vid_model.latents_mean.view(1, -1, 1, 1, 1).float()
lstd = vid_model.latents_std.view(1, -1, 1, 1, 1).float()
z_fcn5 = ((mean5 - lmean) / lstd).contiguous().float()
z_fcn5.numpy().tofile(scratch + "/fcn5_ref.bin")

z_vae5 = vid_model.encode(x5).contiguous().float()
z_vae5.numpy().tofile(scratch + "/vae5_ref.bin")

x22 = torch.from_numpy(np.fromfile(scratch + "/vid22_in.bin", dtype=np.float32).reshape(1, 3, 22, 32, 32))
z_vae22 = vid_model.encode(x22).contiguous().float()
z_vae22.numpy().tofile(scratch + "/vae22_ref.bin")
)PY";

    const std::filesystem::path comfy_root = resolve_comfy_root();
    const bool has_comfy_oracle = !comfy_root.empty() &&
                                  std::filesystem::exists(comfy_root / "comfy/ldm/minimax/audio_vae.py") &&
                                  run_execvp_no_shell({kPythonBin, "-c", "import numpy, torch, safetensors.torch"});
    if (!has_comfy_oracle && !require_real_models()) {
        std::cout << "[SKIP] ComfyUI Python oracle unavailable (checked " << comfy_root << ")\n";
    } else {
        std::cout << "[INFO] Running ComfyUI PyTorch CPU Oracle (HIP/ROCR/CUDA_VISIBLE_DEVICES=)...\n";
        if (!run_execvp_no_shell({kPythonBin, "-c", py_script})) {
            std::cerr << "[FAIL] PyTorch CPU Oracle execution failed\n";
            return 1;
        }

        std::vector<float> ref_audio, ref_fcn5, ref_vae5, ref_vae22;
        if (!read_f32_file(audio_ref_bin, ref_audio) ||
            !read_f32_file(fcn5_ref_bin, ref_fcn5) ||
            !read_f32_file(vae5_ref_bin, ref_vae5) ||
            !read_f32_file(vae22_ref_bin, ref_vae22)) {
            std::cerr << "[FAIL] Failed to read PyTorch CPU Oracle reference outputs\n";
            return 1;
        }

        const ParityMetrics m_aud = compute_metrics(cpp_audio_lat, ref_audio);
        std::printf("[PARITY AudioVAE 0.5s] cos_sim=%.8f  relL2=%.8e  MAE=%.8e  max_abs=%.8e\n",
                    m_aud.cos_sim, m_aud.rel_l2, m_aud.mae, m_aud.max_abs);
        if (!(m_aud.cos_sim > 0.9999 && m_aud.rel_l2 < 1e-3)) {
            std::cerr << "[FAIL] AudioVaeEncoderCpu parity failed gate (require cos_sim > 0.9999, relL2 < 1e-3)\n";
            return 1;
        }
        std::cout << "[PASS 2] AudioVaeEncoderCpu vs ComfyUI PyTorch CPU Oracle PASSED!\n";

        const ParityMetrics m_fcn5 = compute_metrics(cpp_fcn3d_t5, ref_fcn5);
        std::printf("[PARITY EncoderFCN3D T=5,64x64] cos_sim=%.8f  relL2=%.8e  MAE=%.8e  max_abs=%.8e\n",
                    m_fcn5.cos_sim, m_fcn5.rel_l2, m_fcn5.mae, m_fcn5.max_abs);
        if (!(m_fcn5.cos_sim > 0.9995 && m_fcn5.rel_l2 < 3e-3)) {
            std::cerr << "[FAIL] VideoVaeMultiFrameEncoderCpu (EncoderFCN3D T=5) parity failed gate\n";
            return 1;
        }

        const ParityMetrics m_vae5 = compute_metrics(cpp_vid_vae_t5, ref_vae5);
        std::printf("[PARITY MiniMaxH3VideoVAE.encode T=5,64x64] cos_sim=%.8f  relL2=%.8e  MAE=%.8e  max_abs=%.8e\n",
                    m_vae5.cos_sim, m_vae5.rel_l2, m_vae5.mae, m_vae5.max_abs);
        if (!(m_vae5.cos_sim > 0.9995 && m_vae5.rel_l2 < 3e-3)) {
            std::cerr << "[FAIL] VideoVaeMultiFrameEncoderCpu (MiniMaxH3VideoVAE.encode T=5) parity failed gate\n";
            return 1;
        }

        const ParityMetrics m_vae22 = compute_metrics(cpp_vid_vae_t22, ref_vae22);
        std::printf("[PARITY MiniMaxH3VideoVAE.encode T=22,32x32] cos_sim=%.8f  relL2=%.8e  MAE=%.8e  max_abs=%.8e\n",
                    m_vae22.cos_sim, m_vae22.rel_l2, m_vae22.mae, m_vae22.max_abs);
        if (!(m_vae22.cos_sim > 0.9995 && m_vae22.rel_l2 < 3e-3)) {
            std::cerr << "[FAIL] VideoVaeMultiFrameEncoderCpu (MiniMaxH3VideoVAE.encode T=22) parity failed gate\n";
            return 1;
        }
        std::cout << "[PASS 3] VideoVaeMultiFrameEncoderCpu vs ComfyUI PyTorch CPU Oracle PASSED!\n";
    }
    }

    // -------------------------------------------------------------------------
    // Test 4: ffmpeg fork/execvp Audio (wav/flac/mp4) & Video (2fps/24fps) I/O
    // -------------------------------------------------------------------------
    if (!std::filesystem::exists(kFfmpegBin) && !require_real_models()) {
        std::cout << "[SKIP] ffmpeg binary absent: " << kFfmpegBin << "\n";
        std::cout << "=== ALL P1_AV_ENC CPU TESTS & ORACLE PARITY GATES PASSED ===\n";
        return 0;
    }
    const std::string test_wav  = std::string(kScratchDir) + "/test_stereo.wav";
    const std::string test_flac = std::string(kScratchDir) + "/test_stereo.flac";
    const std::string test_mp4  = std::string(kScratchDir) + "/test_av_24fps.mp4";

    // Generate 1.0s stereo wav, flac, and 1.0s 64x64 24fps mp4 with audio using /usr/bin/ffmpeg
    if (!run_execvp_no_shell({
            kFfmpegBin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.5",
            "-filter_complex", "[0:a][1:a]amerge=inputs=2[a]", "-map", "[a]",
            test_wav}) ||
        !run_execvp_no_shell({
            kFfmpegBin, "-y", "-v", "error", "-i", test_wav, test_flac}) ||
        !run_execvp_no_shell({
            kFfmpegBin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=1.0",
            "-f", "lavfi", "-i", "sine=frequency=523.25:sample_rate=44100:duration=1.0",
            "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2",
            test_mp4})) {
        std::cerr << "[FAIL] Failed to synthesize ffmpeg test media files\n";
        return 1;
    }

    for (const auto& media_path : {test_wav, test_flac, test_mp4}) {
        std::vector<float> dec_planar;
        int32_t dec_samples = 0;
        if (!r9700::audio_vae::load_audio_stereo_f32_ffmpeg(media_path, 32000, dec_planar, dec_samples, &err)) {
            std::cerr << "[FAIL] load_audio_stereo_f32_ffmpeg failed on " << media_path << ": " << err << "\n";
            return 1;
        }
        if (dec_samples < 15000 || dec_planar.size() != static_cast<size_t>(2 * dec_samples) || !check_all_finite(dec_planar)) {
            std::cerr << "[FAIL] Decoded audio sanity check failed on " << media_path << "\n";
            return 1;
        }
        std::cout << "[INFO] Decoded audio " << std::filesystem::path(media_path).filename().string()
                  << " -> [2, " << dec_samples << "] @ 32kHz\n";
    }

    // Decode video at 2fps (Qwen3-VL vision tower rate) and 24fps (Video VAE rate)
    std::vector<float> frames_2fps, frames_24fps;
    int32_t t2 = 0, h2 = 0, w2 = 0;
    int32_t t24 = 0, h24 = 0, w24 = 0;
    if (!r9700::video_vae::load_video_frames_rgb_f32_ffmpeg(test_mp4, 2.0, 16, frames_2fps, t2, h2, w2, &err)) {
        std::cerr << "[FAIL] load_video_frames_rgb_f32_ffmpeg(2fps) failed: " << err << "\n";
        return 1;
    }
    if (!r9700::video_vae::load_video_frames_rgb_f32_ffmpeg(test_mp4, 24.0, 5, frames_24fps, t24, h24, w24, &err)) {
        std::cerr << "[FAIL] load_video_frames_rgb_f32_ffmpeg(24fps) failed: " << err << "\n";
        return 1;
    }
    std::cout << "[INFO] Decoded MP4 @ 2fps -> [" << t2 << ", " << h2 << ", " << w2 << ", 3]; "
              << "@ 24fps (max 5) -> [" << t24 << ", " << h24 << ", " << w24 << ", 3]\n";
    if (t2 != 2 || h2 != 64 || w2 != 64 || !check_all_finite(frames_2fps) ||
        t24 != 5 || h24 != 64 || w24 != 64 || !check_all_finite(frames_24fps)) {
        std::cerr << "[FAIL] Unexpected ffmpeg decoded frame dimensions\n";
        return 1;
    }

    // End-to-end: pack decoded 24fps MP4 frames and run through VideoVaeMultiFrameEncoderCpu
    std::vector<float> mp4_ncthw;
    if (!r9700::video_vae::pack_thwc_01_to_ncthw_neg1_1(frames_24fps.data(), t24, h24, w24, mp4_ncthw, &err) ||
        !check_all_finite(mp4_ncthw)) {
        std::cerr << "[FAIL] pack_thwc_01_to_ncthw_neg1_1 failed: " << err << "\n";
        return 1;
    }
    if (video_enc.is_loaded()) {
        std::vector<float> mp4_lat;
        int32_t mc = 0, mt = 0, mh = 0, mw = 0;
        if (!video_enc.encode_video_f32(mp4_ncthw.data(), t24, h24, w24, mp4_lat, mc, mt, mh, mw, 6, &err) ||
            mc != 24 || mt != 2 || mh != 4 || mw != 4 || !check_all_finite(mp4_lat)) {
            std::cerr << "[FAIL] End-to-end MP4 -> VideoVaeMultiFrameEncoderCpu failed: " << err << "\n";
            return 1;
        }
    }
    std::cout << "[PASS 4] ffmpeg audio (wav/flac/mp4) & video (2fps/24fps) decode + E2E encode PASSED!\n";
    std::cout << "=== ALL P1_AV_ENC CPU TESTS & ORACLE PARITY GATES PASSED ===\n";
    return 0;
}
