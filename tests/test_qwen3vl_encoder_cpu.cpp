#include "r9700/paths.hpp"
#include "codecs/qwen3vl/qwen3vl_encoder.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace r9700;
using namespace r9700::codecs::qwen3vl;
namespace fs = std::filesystem;

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

std::string qwen_model_path() {
    return r9700::default_models_dir() + "/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
}

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __func__, __LINE__, (msg));      \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::vector<float> load_bf16_tensor_f32(const SafetensorsMmap& st, const std::string& key) {
    const auto& e = st.at(key);
    CHECK_TRUE(e.dtype == DType::BF16, "expected BF16 tensor");
    const size_t n = e.nbytes() / 2;
    const auto* u16 = static_cast<const uint16_t*>(e.host_ptr);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = cpu_ref::bf16_bits_to_f32(u16[i]);
    return out;
}

bool test_probe_and_stage_a_ledger(Qwen3VLEncoder& enc) {
    const std::string model_path = qwen_model_path();
    if (!fs::exists(model_path) && !require_real_models()) {
        std::printf("[SKIP] Qwen3-VL safetensors absent: %s\n", model_path.c_str());
        return false;
    }

    std::string err;
    Qwen3VLEncoderLimits limits{};
    CHECK_TRUE(enc.open_and_probe(model_path, limits, &err), err.c_str());

    const auto& cfg = enc.config();
    const auto& led = enc.ledger();
    std::printf("[INFO] Probed Qwen3-VL: tensors=%d, layers=%d, hidden=%d, q=%d, kv=%d, inter=%d, "
                "vis_depth=%d, mergers=%d, quant=%s(gs=%d)\n",
                cfg.total_tensors, cfg.num_hidden_layers, cfg.hidden_size, cfg.q_dim, cfg.kv_dim,
                cfg.intermediate_size, cfg.vision.depth, cfg.vision.num_deepstack_mergers,
                cfg.quant.format.c_str(), cfg.quant.convrot_groupsize);
    std::printf("[INFO] Stage A Ledger: weights=%.3f GiB, mapped=%.3f GiB (%zu bytes), bound=%d\n",
                led.total_weight_gib(), led.total_mapped_gib(), led.total_mapped_bytes, led.bound_tensor_count);

    CHECK_TRUE(cfg.total_tensors == 1602, "expected 1602 tensors");
    CHECK_TRUE(cfg.num_hidden_layers == 50, "expected 50 LM layers");
    CHECK_TRUE(cfg.vision.depth == 27 && cfg.vision.num_deepstack_mergers == 3, "expected 27 vision blocks + 3 mergers");
    CHECK_TRUE(cfg.quant.format == "int8_tensorwise" && cfg.quant.convrot, "expected int8_tensorwise convrot");
    CHECK_TRUE(led.bound_tensor_count == 1602, "expected 1602 bound tensors in ledger");
    CHECK_TRUE(led.within_budget, "Stage A must be within 29.0 GiB budget");
    CHECK_TRUE(led.total_mapped_gib() < 29.0, "total_mapped_gib must be < 29.0");
    CHECK_TRUE((led.total_mapped_bytes % VmmPool::kDefaultGranularity) == 0, "mapped bytes must be 2 MiB aligned");

    VmmPool dummy_pool;
    std::string gpu_err;
    CHECK_TRUE(!enc.load_stage_a(dummy_pool, nullptr, &gpu_err) && !gpu_err.empty(), "CPU-only load_stage_a must fail cleanly");
    Qwen3VLEncoderOutput dummy_out;
    H3EncodedPrompt dummy_prompt;
    gpu_err.clear();
    CHECK_TRUE(!enc.encode(dummy_prompt, dummy_out, nullptr, &gpu_err) && !gpu_err.empty(), "CPU-only encode must fail cleanly");
    std::printf("[PASS] test_probe_and_stage_a_ledger\n");
    return true;
}

void test_reject_int4(const Qwen3VLEncoder& enc, bool model_loaded, const fs::path& scratch_dir) {
    std::string err;
    if (model_loaded) {
        Qwen3VLStageALedger bad_ledger;
        for (const char* bad_fmt : {"int4", "int4_blockwise", "nf4", "fp4_e2m1", "fp8_e4m3"}) {
            Qwen3VLConfig bad_cfg = enc.config();
            bad_cfg.quant.format = bad_fmt;
            err.clear();
            CHECK_TRUE(!Qwen3VLEncoder::plan_stage_a_ledger(enc.safetensors(), bad_cfg, enc.limits(), bad_ledger, &err),
                       "must reject INT4 / non-INT8 format");
            CHECK_TRUE(!err.empty(), "rejection error message must be populated");
        }
    }

    const std::string scratch_st = (scratch_dir / "mock_int4_reject.safetensors").string();
    const std::string qjson = "{\"format\":\"int4_blockwise\",\"convrot\":true,\"convrot_groupsize\":256}";
    const std::string hdr =
        "{\"__metadata__\":{\"minimax_h3_te\":\"{\\\"num_hidden_layers\\\":1}\"},"
        "\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,512]},"
        "\"model.layers.0.input_layernorm.weight\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[512,640]},"
        "\"model.layers.0.self_attn.q_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[640,768]},"
        "\"model.layers.0.self_attn.k_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[768,896]},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.self_attn.q_proj.comfy_quant\":{\"dtype\":\"U8\",\"shape\":[" +
        std::to_string(qjson.size()) + "],\"data_offsets\":[4992," + std::to_string(4992 + qjson.size()) + "]},"
        "\"model.layers.0.self_attn.k_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.self_attn.v_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.self_attn.o_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.mlp.gate_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.mlp.up_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]},"
        "\"model.layers.0.mlp.down_proj.weight\":{\"dtype\":\"I8\",\"shape\":[64,64],\"data_offsets\":[896,4992]}}";
    {
        std::ofstream ofs(scratch_st, std::ios::binary);
        uint64_t hlen = hdr.size();
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<char> payload(4992, 0);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.write(qjson.data(), static_cast<std::streamsize>(qjson.size()));
    }
    Qwen3VLEncoder bad_enc;
    err.clear();
    CHECK_TRUE(!bad_enc.open_and_probe(scratch_st, Qwen3VLEncoderLimits{}, &err), "open_and_probe must reject INT4 safetensors");
    CHECK_TRUE(err.find("int4") != std::string::npos || err.find("INT4") != std::string::npos,
               "expected INT4 rejection message");
    std::remove(scratch_st.c_str());
    std::printf("[PASS] test_reject_int4 (msg: %s)\n", err.c_str());
}

void test_convrot_and_mrope_and_vision(const Qwen3VLEncoder& enc, bool model_loaded) {
    CHECK_TRUE(cpu_ref::f32_to_bf16_bits(1.0f) == 0x3f80u, "BF16 1.0f bits");
    CHECK_TRUE(std::fabs(cpu_ref::round_bf16(3.1415926f) - 3.140625f) < 1e-6f, "BF16 RNE rounding");
    {
        std::vector<float> gx = {-1.5f, -0.5f, 0.0f, 0.5f, 1.5f}, ge(5), gt(5), up = {1, 2, 3, 4, 5}, sw(5);
        cpu_ref::gelu_f32(gx.data(), ge.data(), gx.size(), false);
        cpu_ref::gelu_f32(gx.data(), gt.data(), gx.size(), true);
        cpu_ref::swiglu_f32(gx.data(), up.data(), sw.data(), gx.size());
        CHECK_TRUE(all_finite(ge) && all_finite(gt) && all_finite(sw), "gelu/swiglu finite");
        for (size_t i = 0; i < gx.size(); ++i) {
            CHECK_TRUE(std::fabs(ge[i] - gt[i]) < 2e-3f, "exact vs tanh gelu close");
        }
    }
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int32_t gs : {64, 256}) {
        std::vector<float> x(512), y(512);
        for (size_t i = 0; i < x.size(); ++i) { x[i] = dist(rng); y[i] = dist(rng); }
        std::vector<float> hx = x, hy = y;
        cpu_ref::hadamard_convrot_inplace(hx.data(), 512, gs);
        cpu_ref::hadamard_convrot_inplace(hy.data(), 512, gs);
        double dot_orig = 0.0, dot_rot = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            dot_orig += static_cast<double>(x[i]) * y[i];
            dot_rot += static_cast<double>(hx[i]) * hy[i];
        }
        CHECK_TRUE(std::fabs(dot_orig - dot_rot) < 1e-4, "ConvRot orthogonality violated");
        cpu_ref::hadamard_convrot_inplace(hx.data(), 512, gs);
        float max_err = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) max_err = std::max(max_err, std::fabs(hx[i] - x[i]));
        CHECK_TRUE(max_err < 1e-6f, "H(H(x)) involution error >= 1e-6");
    }

    Qwen3VLConfig fallback_cfg{};
    fallback_cfg.head_dim = 128;
    const auto& cfg = model_loaded ? enc.config() : fallback_cfg;
    const int32_t S = 6;
    std::vector<int64_t> pos3(3 * S);
    for (int32_t s = 0; s < S; ++s) { pos3[s] = s; pos3[S + s] = s * 2; pos3[2 * S + s] = s * 3; }
    std::vector<float> mcos, msin;
    cpu_ref::compute_mrope_cos_sin_f32(pos3.data(), S, cfg.head_dim, kQwen3VLMropeTheta, cfg.mrope_section, true, mcos, msin);
    CHECK_TRUE(mcos.size() == static_cast<size_t>(S * (cfg.head_dim / 2)) && all_finite(mcos) && all_finite(msin), "M-RoPE size/finite");
    for (size_t i = 0; i < mcos.size(); ++i) {
        CHECK_TRUE(std::fabs(mcos[i] * mcos[i] + msin[i] * msin[i] - 1.0f) < 1e-5f, "M-RoPE unit circle");
    }

    if (!model_loaded) {
        std::printf("[SKIP] real Qwen3-VL vision pos_embed/merger check skipped (checkpoint absent)\n");
        std::printf("[PASS] test_convrot_and_mrope (pure math)\n");
        return;
    }

    const auto& st = enc.safetensors();
    const auto gk = global_keys();
    const auto* pos_bf16 = static_cast<const uint16_t*>(st.at(gk.visual_pos_embed_weight).host_ptr);
    const std::vector<std::array<int32_t, 3>> grids = {{1, 4, 4}};
    std::vector<float> vpos, vcos, vsin;
    cpu_ref::vision_interpolate_pos_embed_f32(pos_bf16, cfg.vision.num_position_embeddings,
                                              cfg.vision.hidden_size, cfg.vision.spatial_merge_size, grids, vpos);
    CHECK_TRUE(vpos.size() == static_cast<size_t>(16 * cfg.vision.hidden_size) && all_finite(vpos), "vision pos embed finite");
    cpu_ref::vision_rotary_cos_sin_f32(cfg.vision.head_dim, cfg.vision.spatial_merge_size, cfg.vision.rope_theta, grids, vcos, vsin);
    CHECK_TRUE(vcos.size() == static_cast<size_t>(16 * (cfg.vision.head_dim / 2)) && all_finite(vcos) && all_finite(vsin), "vision rotary");

    auto run_merger_check = [&](const Qwen3VLMergerKeySet& mk, bool post_norm) {
        auto nw = load_bf16_tensor_f32(st, mk.norm_weight);
        auto nb = load_bf16_tensor_f32(st, mk.norm_bias);
        auto w1 = load_bf16_tensor_f32(st, mk.linear_fc1_weight);
        auto b1 = load_bf16_tensor_f32(st, mk.linear_fc1_bias);
        auto w2 = load_bf16_tensor_f32(st, mk.linear_fc2_weight);
        auto b2 = load_bf16_tensor_f32(st, mk.linear_fc2_bias);
        std::vector<float> merged;
        cpu_ref::vision_merger_forward_f32(
            vpos.data(), 16, cfg.vision.hidden_size, cfg.vision.merge_hidden_size, cfg.vision.out_hidden_size,
            post_norm, nw.data(), nb.data(), w1.data(), b1.data(), w2.data(), b2.data(), cfg.vision.norm_eps, merged);
        CHECK_TRUE(merged.size() == static_cast<size_t>(4 * cfg.vision.out_hidden_size) && all_finite(merged), "merger finite");
    };
    run_merger_check(gk.visual_merger, false);
    run_merger_check(deepstack_merger_keys(0), true);
    std::printf("[PASS] test_convrot_and_mrope_and_vision\n");
}

void test_real_layer0_cpu(const Qwen3VLEncoder& enc, bool model_loaded) {
    if (!model_loaded) {
        std::printf("[SKIP] test_real_layer0_cpu skipped (Qwen3-VL checkpoint absent)\n");
        return;
    }
    QwenBPETokenizer tok;
    std::string err;
    std::vector<int32_t> tids = {kImStartTokenId, 785, 4256, 198, kImEndTokenId};
    if (tok.load(r9700::default_tokenizer_dir(), true, &err)) {
        auto enc_p = tok.encode_h3("A cinematic sunset over ocean waves.");
        if (!enc_p.expanded_token_ids.empty()) {
            tids = enc_p.expanded_token_ids;
            if (tids.size() > 5) tids.resize(5);
        }
    }
    std::vector<float> out_i8, out_fp32;
    CHECK_TRUE(cpu_ref::run_real_weights_embed_and_layer_cpu(
                   enc.safetensors(), enc.config(), tids, nullptr, 0, true, kQwen3VLMropeTheta, out_i8, &err),
               err.c_str());
    CHECK_TRUE(cpu_ref::run_real_weights_embed_and_layer_cpu(
                   enc.safetensors(), enc.config(), tids, nullptr, 0, false, kQwen3VLMropeTheta, out_fp32, &err),
               err.c_str());
    CHECK_TRUE(all_finite(out_i8) && all_finite(out_fp32), "Layer 0 output contains NaN/Inf");
    const double csim = cosine_sim(out_i8, out_fp32);
    std::printf("[INFO] Real Layer 0 (S=%zu) INT8 ConvRot vs FP32 dequant cosine_sim = %.6f\n", tids.size(), csim);
    CHECK_TRUE(csim > 0.99, "Layer 0 cosine similarity must be > 0.99");
    std::vector<int64_t> mrope_pos(3 * tids.size(), 0);
    for (size_t s = 0; s < tids.size(); ++s) {
        mrope_pos[s] = static_cast<int64_t>(s);
        mrope_pos[tids.size() + s] = static_cast<int64_t>(s);
        mrope_pos[2 * tids.size() + s] = static_cast<int64_t>(s);
    }
    std::vector<float> out_mrope_i8;
    CHECK_TRUE(cpu_ref::run_real_weights_embed_and_layer_cpu(
                   enc.safetensors(), enc.config(), tids, mrope_pos.data(), 0, true, kQwen3VLMropeTheta, out_mrope_i8, &err),
               err.c_str());
    CHECK_TRUE(cosine_sim(out_i8, out_mrope_i8) > 0.999999, "1D vs diagonal 3D M-RoPE equivalence");
    std::printf("[PASS] test_real_layer0_cpu\n");
}

}  // namespace

int main() {
    const fs::path scratch_dir = r9700::default_scratch_dir("test_qwen3vl_encoder_cpu");
    std::error_code init_ec;
    fs::create_directories(scratch_dir, init_ec);
    struct ScratchGuard {
        fs::path dir;
        ~ScratchGuard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } guard{scratch_dir};

    Qwen3VLEncoder enc;
    const bool model_loaded = test_probe_and_stage_a_ledger(enc);
    test_reject_int4(enc, model_loaded, scratch_dir);
    test_convrot_and_mrope_and_vision(enc, model_loaded);
    test_real_layer0_cpu(enc, model_loaded);
    std::printf("ALL QWEN3VL CPU TESTS PASSED.\n");
    return 0;
}
