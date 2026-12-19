#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

bool verify_checkpoint(const std::string& path, bool expect_pruned) {
    r9700::SafetensorsMmap st;
    std::string err;
    if (!st.open(path, &err)) {
        std::cerr << "[FAIL] open(" << path << "): " << err << "\n";
        return false;
    }

    r9700::models::h3::H3Config cfg{};
    if (!r9700::models::h3::detect_h3_config(st, cfg, &err)) {
        std::cerr << "[FAIL] detect_h3_config(" << path << "): " << err << "\n";
        return false;
    }

    std::cout << "[INFO] Loaded " << path << "\n"
              << "       layers=" << cfg.num_layers
              << " hidden=" << cfg.hidden_size
              << " heads=" << cfg.num_heads
              << " head_dim=" << cfg.head_dim
              << " ffn=" << cfg.ffn_size
              << " rot_dim=" << cfg.rot_dim
              << " adaln_in=" << cfg.adaln_in_dim
              << " adaln_out=" << cfg.adaln_out_features
              << " adaln_pruned=" << (cfg.adaln_is_pruned ? "true" : "false")
              << " norm_eps=" << cfg.norm_eps
              << " qk_norm_eps=" << cfg.qk_norm_eps << "\n";

    if (cfg.num_layers != 50 || cfg.hidden_size != 5376 ||
        cfg.num_heads != 56 || cfg.head_dim != 128 ||
        cfg.ffn_size != 14336 || cfg.rot_dim != 96 ||
        cfg.adaln_out_features != 96768) {
        std::cerr << "[FAIL] Unexpected H3 model dimensions\n";
        return false;
    }
    if (cfg.adaln_is_pruned != expect_pruned) {
        std::cerr << "[FAIL] Expected adaln_is_pruned=" << expect_pruned
                  << " got " << cfg.adaln_is_pruned << "\n";
        return false;
    }
    if (!expect_pruned && cfg.adaln_in_dim != 2688) {
        std::cerr << "[FAIL] Expected unpruned adaln_in_dim=2688, got " << cfg.adaln_in_dim << "\n";
        return false;
    }
    if (expect_pruned && cfg.adaln_in_dim != 8) {
        std::cerr << "[FAIL] Expected pruned adaln_in_dim=8, got " << cfg.adaln_in_dim << "\n";
        return false;
    }

    const auto keys = r9700::models::h3::block_keys(0);
    const std::pair<std::string, int32_t> quant_checks[] = {
        {keys.qkv_quant, 256},
        {keys.out_quant, 256},
        {keys.fc1_quant, 256},
        {keys.fc2_quant, 256},
    };
    for (const auto& [qkey, expected_gs] : quant_checks) {
        if (!st.has(qkey)) {
            std::cerr << "[FAIL] Missing quant key: " << qkey << "\n";
            return false;
        }
        const std::string qjson = st.read_utf8_tensor(qkey);
        r9700::models::h3::ComfyQuantInfo qinfo{};
        if (!r9700::models::h3::parse_comfy_quant(qjson, qinfo) ||
            !qinfo.convrot || qinfo.convrot_groupsize != expected_gs) {
            std::cerr << "[FAIL] Unexpected comfy_quant for " << qkey << ": " << qjson << "\n";
            return false;
        }
    }

    if (!expect_pruned) {
        if (!st.has(keys.adaln_quant) || !st.has(keys.adaln_scale) || !st.has(keys.adaln_bias)) {
            std::cerr << "[FAIL] Missing unpruned adaln_proj quant/scale/bias tensors\n";
            return false;
        }
        const std::string aqjson = st.read_utf8_tensor(keys.adaln_quant);
        r9700::models::h3::ComfyQuantInfo aqinfo{};
        if (!r9700::models::h3::parse_comfy_quant(aqjson, aqinfo) ||
            !aqinfo.convrot || aqinfo.convrot_groupsize != 64) {
            std::cerr << "[FAIL] Unexpected adaln comfy_quant: " << aqjson << "\n";
            return false;
        }
        if (st.at(keys.adaln_weight).dtype != r9700::DType::I8 ||
            st.at(keys.adaln_bias).dtype != r9700::DType::BF16) {
            std::cerr << "[FAIL] Unexpected unpruned adaln dtypes\n";
            return false;
        }
    }

    return true;
}

} // namespace

int main() {
    const std::string unpruned_path =
        (r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors");
    const std::string pruned_path =
        (r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors");

    if (!std::filesystem::exists(unpruned_path) && !require_real_models()) {
        std::cout << "[SKIP] " << unpruned_path << "\n";
    } else if (!verify_checkpoint(unpruned_path, false)) {
        return 1;
    }
    if (!std::filesystem::exists(pruned_path) && !require_real_models()) {
        std::cout << "[SKIP] " << pruned_path << "\n";
    } else if (!verify_checkpoint(pruned_path, true)) {
        return 1;
    }

    std::cout << "[PASS] test_runtime_cpu all checks green.\n";
    return 0;
}
