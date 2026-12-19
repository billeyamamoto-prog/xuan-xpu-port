#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/safetensors_writer.hpp"
#include "models/h3/h3_config.hpp"
#include "codecs/qwen3vl/qwen3vl_config.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "codecs/video_vae/video_vae.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

// Pure CPU link stubs so standalone clang++ build never links or loads libamdhip64 / KFD.
extern "C" {
hipError_t hipFree(void*) { return hipErrorNoDevice; }
hipError_t hipMalloc(void**, size_t) { return hipErrorNoDevice; }
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorNoDevice; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipErrorNoDevice; }
}

namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

#define ASSERT_TRUE(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " | " << (msg)      \
                      << "\n";                                                           \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int test_real_lossless_models(const fs::path& models_dir) {
    std::string err;

    // 1. H3 DiT Unpruned 34GB INT8 + Pruned 21GB INT8
    {
        const fs::path p_full = models_dir / "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
        const fs::path p_pruned = models_dir / "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors";
        if ((!fs::exists(p_full) || !fs::exists(p_pruned)) && !require_real_models()) {
            std::cout << "[SKIP] Real H3 DiT checkpoints not present in " << models_dir << "\n";
        } else {
            r9700::SafetensorsMmap st_full, st_pruned;
            ASSERT_TRUE(st_full.open(p_full.string(), &err), "open H3 34GB unpruned: " + err);
            r9700::models::h3::H3Config cfg_full{};
            ASSERT_TRUE(r9700::models::h3::detect_h3_config(st_full, cfg_full, &err), "detect H3 34GB: " + err);
            ASSERT_TRUE(!cfg_full.adaln_is_pruned && cfg_full.num_layers == 50 && cfg_full.hidden_size == 5376 &&
                        cfg_full.num_heads == 56 && cfg_full.head_dim == 128 && cfg_full.adaln_in_dim == 2688,
                        "H3 34GB unpruned config mismatch");

            ASSERT_TRUE(st_pruned.open(p_pruned.string(), &err), "open H3 21GB pruned: " + err);
            r9700::models::h3::H3Config cfg_pruned{};
            ASSERT_TRUE(r9700::models::h3::detect_h3_config(st_pruned, cfg_pruned, &err), "detect H3 21GB: " + err);
            ASSERT_TRUE(cfg_pruned.adaln_is_pruned && cfg_pruned.num_layers == 50 && cfg_pruned.hidden_size == 5376,
                        "H3 21GB pruned config mismatch");
            std::cout << "[PASS] Real H3 DiT dynamic probe: unpruned_34GB(in_dim=" << cfg_full.adaln_in_dim
                      << ") & pruned_21GB(in_dim=" << cfg_pruned.adaln_in_dim << ") layers=" << cfg_full.num_layers << "\n";
        }
    }

    // 2. Qwen3-VL 32B INT8 lossless (and real INT4 rejection if file exists on host)
    {
        const fs::path p_q8 = models_dir / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
        if (!fs::exists(p_q8) && !require_real_models()) {
            std::cout << "[SKIP] Real Qwen3-VL 32B INT8 checkpoint not present: " << p_q8 << "\n";
        } else {
            r9700::SafetensorsMmap st_q8;
            ASSERT_TRUE(st_q8.open(p_q8.string(), &err), "open Qwen3-VL 32B INT8: " + err);
            r9700::codecs::qwen3vl::Qwen3VLConfig qcfg{};
            ASSERT_TRUE(r9700::codecs::qwen3vl::probe_and_validate_qwen3vl(st_q8, qcfg, &err), "probe Qwen3-VL INT8: " + err);
            ASSERT_TRUE(qcfg.num_hidden_layers == 50 && qcfg.hidden_size == 5120 && qcfg.quant.format == "int8_tensorwise" && qcfg.quant.convrot,
                        "Qwen3-VL 32B INT8 schema mismatch");

            const fs::path real_i4 = models_dir / "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors";
            if (fs::exists(real_i4)) {
                r9700::SafetensorsMmap st_q4;
                ASSERT_TRUE(st_q4.open(real_i4.string(), &err), "open real Qwen3-VL INT4 header");
                r9700::codecs::qwen3vl::Qwen3VLConfig bad_cfg{};
                std::string i4_err;
                ASSERT_TRUE(!r9700::codecs::qwen3vl::probe_and_validate_qwen3vl(st_q4, bad_cfg, &i4_err),
                            "Real Qwen3-VL INT4 must be rejected by lossless defense");
            }
            std::cout << "[PASS] Real Qwen3-VL 32B INT8 lossless probe: tensors=" << qcfg.total_tensors
                      << " layers=" << qcfg.num_hidden_layers << " vision_depth=" << qcfg.vision.depth << "\n";
        }
    }

    // 3. Audio VAE FP32
    {
        const fs::path p_aud = models_dir / "vae/minimax_h3_audio_vae_fp32.safetensors";
        if (!fs::exists(p_aud) && !require_real_models()) {
            std::cout << "[SKIP] Real Audio VAE FP32 checkpoint not present: " << p_aud << "\n";
        } else {
            r9700::audio_vae::MiniMaxAudioVAE avae;
            ASSERT_TRUE(avae.probe_safetensors(p_aud.string(), &err), "probe Audio VAE FP32: " + err);
            const auto& s = avae.schema();
            ASSERT_TRUE(s.total_tensors == 917 && s.sample_rate == 32000 && s.hop_length == 800 && s.num_upsamples == 7,
                        "Audio VAE FP32 schema mismatch");
            std::cout << "[PASS] Real Audio VAE FP32 lossless probe: tensors=" << s.total_tensors
                      << " hop=" << s.hop_length << " sr=" << s.sample_rate << "\n";
        }
    }

    // 4. Video VAE FP16 & INT8_CONVROT
    {
        const fs::path p_v16 = models_dir / "vae/minimax_h3_video_vae_fp16.safetensors";
        const fs::path p_vi8 = models_dir / "vae/minimax_h3_video_vae_int8_convrot.safetensors";
        if ((!fs::exists(p_v16) || !fs::exists(p_vi8)) && !require_real_models()) {
            std::cout << "[SKIP] Real Video VAE checkpoints not present in " << models_dir << "\n";
        } else {
            r9700::video_vae::VideoVAE v16, vi8;
            ASSERT_TRUE(v16.load_and_probe(p_v16.string(), &err), "probe Video VAE FP16: " + err);
            ASSERT_TRUE(vi8.load_and_probe(p_vi8.string(), &err), "probe Video VAE INT8: " + err);
            ASSERT_TRUE(v16.config().format == r9700::video_vae::VideoVaeWeightFormat::FP16 &&
                        v16.config().decoder_layers == 36 && v16.unmapped_keys().empty(), "Video VAE FP16 mismatch");
            ASSERT_TRUE(vi8.config().format == r9700::video_vae::VideoVaeWeightFormat::INT8_CONVROT &&
                        vi8.config().decoder_layers == 36 && vi8.unmapped_keys().empty(), "Video VAE INT8 mismatch");
            std::cout << "[PASS] Real Video VAE lossless probe: FP16(tensors=" << v16.config().total_tensors
                      << ") & INT8_CONVROT(tensors=" << vi8.config().total_tensors << ")\n";
        }
    }

    // 5. 3D Latent Upscaler BF16
    {
        const fs::path p_up = models_dir / "latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors";
        if (!fs::exists(p_up) && !require_real_models()) {
            std::cout << "[SKIP] Real 3D Latent Upscaler BF16 checkpoint not present: " << p_up << "\n";
        } else {
            r9700::upscaler_3d::LatentUpscaler3D up;
            ASSERT_TRUE(up.load_and_probe(p_up.string(), &err), "probe 3D Upscaler BF16: " + err);
            ASSERT_TRUE(up.config().total_tensors == 322 && up.config().model_channels == 512 && up.unmapped_keys().empty(),
                        "3D Upscaler BF16 mismatch");
            std::cout << "[PASS] Real 3D Latent Upscaler BF16 probe: tensors=" << up.config().total_tensors
                      << " model_ch=" << up.config().model_channels << "\n";
        }
    }
    return 0;
}

// Write sparse safetensors header for synthetic H3.1 (60 layers, hidden=6144, heads=64, head_dim=128).
bool write_sparse_h3_1_safetensors(const fs::path& path) {
    std::string hdr = "{\"__metadata__\":{\"config\":\"{\\\"norm_eps\\\":1e-6,\\\"qk_norm_eps\\\":1e-6}\"}";
    auto add_entry = [&](const std::string& k, const char* dt, const std::string& shape, uint64_t bytes) {
        hdr += ",\"" + k + "\":{\"dtype\":\"" + dt + "\",\"shape\":[" + shape +
               "],\"data_offsets\":[0," + std::to_string(bytes) + "]}";
    };
    const auto k0 = r9700::models::h3::block_keys(0);
    add_entry(k0.q_norm_weight, "BF16", "128", 256);
    add_entry(k0.qkv_weight, "I8", "24576,6144", 24576ULL * 6144ULL);
    add_entry(k0.out_weight, "I8", "6144,8192", 6144ULL * 8192ULL);
    add_entry(k0.fc1_weight, "I8", "32768,6144", 32768ULL * 6144ULL);
    add_entry(k0.fc2_weight, "I8", "6144,16384", 6144ULL * 16384ULL);
    add_entry(k0.adaln_weight, "I8", "36864,6144", 36864ULL * 6144ULL);
    add_entry("rope.inv_freq", "F32", "18", 72); // 18 * 6 = 108 rot_dim (<= 128)
    for (int l = 0; l < 60; ++l) {
        add_entry("blocks." + std::to_string(l) + ".norm1.weight", "BF16", "6144", 12288);
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return false;
    uint64_t hlen = hdr.size();
    bool ok = (::write(fd, &hlen, 8) == 8) &&
              (::write(fd, hdr.data(), hdr.size()) == static_cast<ssize_t>(hdr.size())) &&
              (::ftruncate(fd, static_cast<off_t>(8 + hdr.size() + 36864ULL * 6144ULL)) == 0);
    ::close(fd);
    return ok;
}

int test_synthetic_h3_1_and_int4_defense(const fs::path& scratch_dir) {
    std::error_code ec;
    fs::create_directories(scratch_dir, ec);
    const fs::path h31_path = scratch_dir / "test_synth_h3_1_60l.safetensors";
    const fs::path qwen_i4_path = scratch_dir / "test_synth_qwen3vl_int4.safetensors";
    const fs::path vae_i4_path = scratch_dir / "test_synth_vvae_int4.safetensors";

    // A. Synthetic H3.1 dynamic schema probe (60 layers, hidden=6144, heads=64)
    ASSERT_TRUE(write_sparse_h3_1_safetensors(h31_path), "write synthetic H3.1 sparse safetensors");
    {
        r9700::SafetensorsMmap st;
        std::string err;
        ASSERT_TRUE(st.open(h31_path.string(), &err), "open synthetic H3.1: " + err);
        r9700::models::h3::H3Config cfg{};
        ASSERT_TRUE(r9700::models::h3::detect_h3_config(st, cfg, &err), "detect synthetic H3.1: " + err);
        ASSERT_TRUE(cfg.num_layers == 60 && cfg.hidden_size == 6144 && cfg.num_heads == 64 &&
                    cfg.head_dim == 128 && cfg.ffn_size == 16384 && cfg.rot_dim == 108 &&
                    !cfg.adaln_is_pruned && cfg.adaln_in_dim == 6144,
                    "Synthetic H3.1 dynamic dimension probe mismatch");
        std::cout << "[PASS] Synthetic H3.1 dynamic probe: layers=" << cfg.num_layers
                  << " hidden=" << cfg.hidden_size << " heads=" << cfg.num_heads
                  << " ffn=" << cfg.ffn_size << " rot_dim=" << cfg.rot_dim << "\n";
    }
    fs::remove(h31_path, ec);

    // B. Synthetic Qwen3-VL INT4 safetensors rejection
    {
        r9700::SafetensorsWriter w;
        w.add_metadata("minimax_h3_te", "{\"num_hidden_layers\":1,\"output\":\"penultimate\"}");
        std::vector<uint16_t> bf(64 * 16, 0);
        std::vector<int8_t> i8(64 * 64, 0);
        std::vector<float> sc(64, 1.0f);
        const std::string q4 = "{\"format\":\"int4_tensorwise\",\"convrot\":true,\"convrot_groupsize\":64}";
        const auto gk = r9700::codecs::qwen3vl::global_keys();
        const auto l0 = r9700::codecs::qwen3vl::lm_layer_keys(0);
        w.add_tensor(gk.embed_tokens_weight, r9700::DType::BF16, {16, 64}, bf.data(), true);
        w.add_tensor(l0.input_layernorm_weight, r9700::DType::BF16, {64}, bf.data(), true);
        w.add_tensor(l0.q_norm_weight, r9700::DType::BF16, {32}, bf.data(), true);
        w.add_tensor(l0.k_norm_weight, r9700::DType::BF16, {32}, bf.data(), true);
        auto add_ql = [&](const r9700::codecs::qwen3vl::Qwen3VLQuantLinearKeys& k) {
            w.add_tensor(k.weight, r9700::DType::I8, {64, 64}, i8.data(), true);
            w.add_tensor(k.weight_scale, r9700::DType::F32, {64}, sc.data(), true);
            w.add_tensor(k.comfy_quant, r9700::DType::U8, {static_cast<int64_t>(q4.size())}, q4.data(), true);
        };
        add_ql(l0.q_proj); add_ql(l0.k_proj); add_ql(l0.v_proj); add_ql(l0.o_proj);
        add_ql(l0.gate_proj); add_ql(l0.up_proj); add_ql(l0.down_proj);
        ASSERT_TRUE(w.write_to_file(qwen_i4_path.string()), "write synthetic Qwen3-VL INT4");

        r9700::SafetensorsMmap st;
        std::string err;
        ASSERT_TRUE(st.open(qwen_i4_path.string(), &err), "open synthetic Qwen3-VL INT4");
        r9700::codecs::qwen3vl::Qwen3VLConfig cfg{};
        ASSERT_TRUE(!r9700::codecs::qwen3vl::probe_and_validate_qwen3vl(st, cfg, &err),
                    "Synthetic Qwen3-VL INT4 must be rejected");
        ASSERT_TRUE(err.find("int4") != std::string::npos ||
                    err.find("INT4") != std::string::npos ||
                    err.find("non-INT8-ConvRot") != std::string::npos,
                    "Expected INT4/non-INT8-ConvRot error: " + err);
        std::cout << "[PASS] Synthetic Qwen3-VL INT4 rejected: " << err << "\n";
    }
    fs::remove(qwen_i4_path, ec);

    // C. Synthetic Video VAE INT4 safetensors rejection
    {
        r9700::SafetensorsWriter w;
        std::vector<float> f32(64, 1.0f);
        std::vector<int8_t> i8(64 * 12, 0);
        const std::string q4 = "{\"format\":\"int4_convrot\",\"convrot\":true,\"convrot_groupsize\":64}";
        w.add_tensor("latents_mean", r9700::DType::F32, {4}, f32.data(), true);
        w.add_tensor("latents_std", r9700::DType::F32, {4}, f32.data(), true);
        w.add_tensor("post_quant_conv.weight", r9700::DType::F32, {4, 4, 1, 1, 1}, f32.data(), true);
        w.add_tensor("decoder.register_tokens", r9700::DType::F32, {1, 4, 16}, f32.data(), true);
        w.add_tensor("decoder.x_embedder.weight", r9700::DType::I8, {16, 12}, i8.data(), true);
        w.add_tensor("decoder.x_embedder.weight_scale", r9700::DType::F32, {16, 1}, f32.data(), true);
        w.add_tensor("decoder.x_embedder.comfy_quant", r9700::DType::U8, {static_cast<int64_t>(q4.size())}, q4.data(), true);
        ASSERT_TRUE(w.write_to_file(vae_i4_path.string()), "write synthetic Video VAE INT4");

        r9700::video_vae::VideoVAE vae;
        std::string err;
        ASSERT_TRUE(!vae.load_and_probe(vae_i4_path.string(), &err), "Synthetic Video VAE INT4 must be rejected");
        ASSERT_TRUE(err.find("int4") != std::string::npos || err.find("INT4") != std::string::npos,
                    "Expected INT4 forbidden error: " + err);
        std::cout << "[PASS] Synthetic Video VAE INT4 rejected: " << err << "\n";
    }
    fs::remove(vae_i4_path, ec);
    return 0;
}

} // namespace

int main() {
    const fs::path scratch_path = r9700::default_scratch_dir("test_schema_compat_cpu");
    struct ScratchGuard {
        fs::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } guard{scratch_path};
    if (test_real_lossless_models(r9700::default_models_dir()) != 0) return 1;
    if (test_synthetic_h3_1_and_int4_defense(scratch_path) != 0) return 1;
    std::cout << "ALL_SCHEMA_COMPAT_TESTS_PASSED\n";
    return 0;
}
