#pragma once
#include "r9700/safetensors.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace r9700::models::h3 {

struct H3Config {
    bool adaln_is_pruned = false;
    int32_t adaln_in_dim = 0;
    int32_t adaln_out_features = 0;
    int32_t hidden_size = 0;
    int32_t num_layers = 0;
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t ffn_size = 0;
    int32_t rot_dim = 0;
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-5f;
};

struct ComfyQuantInfo {
    std::string format;
    bool convrot = false;
    int32_t convrot_groupsize = 0;
};

namespace detail {

inline bool extract_json_number(const std::string& json, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size()) return false;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != (json.c_str() + pos);
}

inline bool extract_json_bool(const std::string& json, const std::string& key, bool& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (json.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

inline bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    out = json.substr(pos + 1, end - (pos + 1));
    return true;
}

} // namespace detail

inline bool parse_comfy_quant(const std::string& json, ComfyQuantInfo& info) {
    info = ComfyQuantInfo{};
    (void)detail::extract_json_string(json, "format", info.format);
    (void)detail::extract_json_bool(json, "convrot", info.convrot);
    double gs = 0.0;
    if (detail::extract_json_number(json, "convrot_groupsize", gs)) {
        info.convrot_groupsize = static_cast<int32_t>(gs);
    }
    return !info.format.empty() || info.convrot;
}

inline bool detect_h3_config(const SafetensorsMmap& st, H3Config& cfg, std::string* err = nullptr) {
    cfg = H3Config{};

    const auto k0 = block_keys(0);
    if (!st.has(k0.norm1_weight) || !st.has(k0.q_norm_weight) ||
        !st.has(k0.qkv_weight) || !st.has(k0.out_weight) ||
        !st.has(k0.fc1_weight) || !st.has(k0.fc2_weight) ||
        !st.has(k0.adaln_weight)) {
        if (err) *err = "Missing mandatory blocks.0 tensors in safetensors";
        return false;
    }

    const auto& norm1 = st.at(k0.norm1_weight);
    const auto& q_norm = st.at(k0.q_norm_weight);
    const auto& out_proj = st.at(k0.out_weight);
    const auto& fc2 = st.at(k0.fc2_weight);
    const auto& adaln_w = st.at(k0.adaln_weight);

    if (norm1.shape.size() != 1 || q_norm.shape.size() != 1 ||
        out_proj.shape.size() != 2 || fc2.shape.size() != 2 ||
        adaln_w.shape.size() != 2) {
        if (err) *err = "Unexpected tensor ranks in blocks.0";
        return false;
    }

    cfg.hidden_size = static_cast<int32_t>(norm1.shape[0]);
    cfg.head_dim = static_cast<int32_t>(q_norm.shape[0]);
    const int32_t attn_inner = static_cast<int32_t>(out_proj.shape[1]);
    if (cfg.head_dim <= 0 || attn_inner % cfg.head_dim != 0) {
        if (err) *err = "Invalid attn_inner / head_dim ratio";
        return false;
    }
    cfg.num_heads = attn_inner / cfg.head_dim;
    cfg.ffn_size = static_cast<int32_t>(fc2.shape[1]);
    cfg.adaln_out_features = static_cast<int32_t>(adaln_w.shape[0]);
    cfg.adaln_in_dim = static_cast<int32_t>(adaln_w.shape[1]);
    cfg.adaln_is_pruned = st.has("adaln_t_table") || (cfg.adaln_in_dim <= 64);

    if (st.has("rope.inv_freq")) {
        const auto& inv = st.at("rope.inv_freq");
        if (!inv.shape.empty()) {
            // 3 axes (t, h, w) * 2 (cos/sin pair) * inv_freq_len
            cfg.rot_dim = static_cast<int32_t>(inv.shape[0]) * 6;
        }
    }

    int layers = 0;
    while (st.has("blocks." + std::to_string(layers) + ".norm1.weight")) {
        ++layers;
    }
    cfg.num_layers = layers;

    // Optional metadata override for epsilons & sanity check
    const auto& meta = st.metadata();
    auto it = meta.find("config");
    if (it != meta.end()) {
        double v = 0.0;
        if (detail::extract_json_number(it->second, "norm_eps", v)) {
            cfg.norm_eps = static_cast<float>(v);
        }
        if (detail::extract_json_number(it->second, "qk_norm_eps", v)) {
            cfg.qk_norm_eps = static_cast<float>(v);
        }
        if (cfg.rot_dim == 0 && detail::extract_json_number(it->second, "rope_inv_freq_len", v)) {
            cfg.rot_dim = static_cast<int32_t>(v) * 6;
        }
    }

    if (cfg.rot_dim <= 0 || cfg.rot_dim > cfg.head_dim) {
        if (err) *err = "Invalid detected rot_dim";
        return false;
    }
    return cfg.num_layers > 0 && cfg.hidden_size > 0 && cfg.num_heads > 0 && cfg.ffn_size > 0;
}

} // namespace r9700::models::h3
