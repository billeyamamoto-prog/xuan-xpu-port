#pragma once
#include "r9700/safetensors.hpp"
#include "codecs/qwen3vl/qwen3vl_weight_map.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace r9700::codecs::qwen3vl {

struct Qwen3VLQuantSpec {
    std::string format;
    bool convrot = false;
    int32_t convrot_groupsize = 0;
};

struct Qwen3VLVisionConfig {
    int32_t depth = 0;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t num_heads = 16;
    int32_t head_dim = 0;
    int32_t in_channels = 0;
    int32_t temporal_patch_size = 0;
    int32_t patch_size = 0;
    int32_t spatial_merge_size = 0;
    int32_t merge_hidden_size = 0;
    int32_t out_hidden_size = 0;
    int32_t num_position_embeddings = 0;
    int32_t num_deepstack_mergers = 0;
    std::vector<int32_t> deepstack_visual_indexes;
    float norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

struct Qwen3VLConfig {
    // Language model backbone (truncated at layer 50 for MiniMax-H3)
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_heads = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t q_dim = 0;
    int32_t kv_dim = 0;
    int32_t intermediate_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    std::vector<int32_t> mrope_section = {24, 20, 20};

    // Metadata & quantization
    std::string te_output_mode;
    bool has_final_norm = false;
    Qwen3VLQuantSpec quant;
    int32_t total_tensors = 0;

    // Vision tower
    Qwen3VLVisionConfig vision;
};

using Qwen3VLTextConfig = Qwen3VLConfig;

inline bool validate_lossless_quant_tag(std::string_view tag, std::string* err = nullptr) {
    std::string lower(tag.size(), '\0');
    for (size_t i = 0; i < tag.size(); ++i) {
        lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tag[i])));
    }
    constexpr std::string_view kForbidden[] = {
        "int4", "uint4", "w4a8", "w4a4", "w4a16",
        "fp4", "nf4", "nvfp4", "mxfp4", "4bit", "4-bit", "awq", "gptq"
    };
    for (std::string_view bad : kForbidden) {
        if (lower.find(bad) != std::string::npos) {
            if (err) {
                *err = "Rejected forbidden sub-8-bit quantization tag '" + std::string(bad) +
                       "' in '" + std::string(tag) + "'";
            }
            return false;
        }
    }
    return true;
}

namespace detail {

inline bool json_find_key(const std::string& json, const std::string& key, size_t& val_pos) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size()) return false;
    val_pos = pos;
    return true;
}

inline bool extract_json_number(const std::string& json, const std::string& key, double& out) {
    size_t pos = 0;
    if (!json_find_key(json, key, pos)) return false;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != (json.c_str() + pos);
}

inline bool extract_json_bool(const std::string& json, const std::string& key, bool& out) {
    size_t pos = 0;
    if (!json_find_key(json, key, pos)) return false;
    if (json.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (json.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

inline bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    size_t pos = 0;
    if (!json_find_key(json, key, pos)) return false;
    if (json[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < json.size()) {
        char c = json[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < json.size()) {
            out.push_back(json[pos++]);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool parse_comfy_quant_json(const std::string& json, Qwen3VLQuantSpec& out) {
    out = Qwen3VLQuantSpec{};
    if (!extract_json_string(json, "format", out.format)) return false;
    extract_json_bool(json, "convrot", out.convrot);
    double gs = 0.0;
    if (extract_json_number(json, "convrot_groupsize", gs)) {
        out.convrot_groupsize = static_cast<int32_t>(gs);
    }
    return true;
}

} // namespace detail

inline bool probe_and_validate_qwen3vl(
    const SafetensorsMmap& st,
    Qwen3VLConfig& cfg,
    std::string* err = nullptr) {
    cfg = Qwen3VLConfig{};

    // 1. Metadata inspection (__metadata__.minimax_h3_te)
    int32_t meta_layers = -1;
    const auto& meta = st.metadata();
    auto it_meta = meta.find("minimax_h3_te");
    if (it_meta == meta.end()) {
        if (err) *err = "Missing __metadata__.minimax_h3_te in safetensors header";
        return false;
    }
    double num_layers_d = 0.0;
    if (!detail::extract_json_number(it_meta->second, "num_hidden_layers", num_layers_d)) {
        if (err) *err = "Failed to parse num_hidden_layers from __metadata__.minimax_h3_te";
        return false;
    }
    meta_layers = static_cast<int32_t>(num_layers_d);
    detail::extract_json_string(it_meta->second, "output", cfg.te_output_mode);

    // 2. Probe layer/block counts dynamically from header keys
    const auto gk = global_keys();
    if (!st.has(gk.embed_tokens_weight)) {
        if (err) *err = "Missing " + gk.embed_tokens_weight;
        return false;
    }
    const auto& emb = st.at(gk.embed_tokens_weight);
    if (emb.dtype != DType::BF16 || emb.shape.size() != 2) {
        if (err) *err = "Invalid embed_tokens.weight dtype or rank";
        return false;
    }
    cfg.vocab_size = static_cast<int32_t>(emb.shape[0]);
    cfg.hidden_size = static_cast<int32_t>(emb.shape[1]);
    cfg.has_final_norm = st.has("model.norm.weight");

    int32_t layers = 0;
    while (st.has("model.layers." + std::to_string(layers) + ".input_layernorm.weight")) {
        ++layers;
    }
    if (layers <= 0) {
        if (err) *err = "No model.layers.* found in safetensors";
        return false;
    }
    if (meta_layers > 0 && layers != meta_layers) {
        if (err) {
            *err = "Layer count mismatch: header has " + std::to_string(layers) +
                   " layers vs metadata num_hidden_layers=" + std::to_string(meta_layers);
        }
        return false;
    }
    cfg.num_hidden_layers = layers;

    // Probe LM dimensions from layer 0
    const auto l0 = lm_layer_keys(0);
    for (const std::string& req : {
             l0.q_norm_weight, l0.k_norm_weight,
             l0.q_proj.weight, l0.k_proj.weight, l0.v_proj.weight, l0.o_proj.weight,
             l0.gate_proj.weight, l0.up_proj.weight, l0.down_proj.weight,
             l0.q_proj.comfy_quant}) {
        if (!st.has(req)) {
            if (err) *err = "Missing layer 0 key: " + req;
            return false;
        }
    }
    const auto& qn = st.at(l0.q_norm_weight);
    const auto& qp = st.at(l0.q_proj.weight);
    const auto& kp = st.at(l0.k_proj.weight);
    const auto& gp = st.at(l0.gate_proj.weight);
    if (qn.shape.size() != 1 || qp.shape.size() != 2 || kp.shape.size() != 2 || gp.shape.size() != 2) {
        if (err) *err = "Unexpected tensor rank in layer 0";
        return false;
    }
    cfg.head_dim = static_cast<int32_t>(qn.shape[0]);
    cfg.q_dim = static_cast<int32_t>(qp.shape[0]);
    cfg.kv_dim = static_cast<int32_t>(kp.shape[0]);
    cfg.intermediate_size = static_cast<int32_t>(gp.shape[0]);
    if (cfg.head_dim <= 0 || (cfg.q_dim % cfg.head_dim) != 0 || (cfg.kv_dim % cfg.head_dim) != 0) {
        if (err) *err = "q_dim / kv_dim not divisible by head_dim";
        return false;
    }
    cfg.num_heads = cfg.q_dim / cfg.head_dim;
    cfg.num_kv_heads = cfg.kv_dim / cfg.head_dim;

    // Probe quantization spec and lock against INT4
    const std::string qjson = st.read_utf8_tensor(l0.q_proj.comfy_quant);
    if (!detail::parse_comfy_quant_json(qjson, cfg.quant)) {
        if (err) *err = "Failed to parse comfy_quant JSON: " + qjson;
        return false;
    }
    if (!validate_lossless_quant_tag(qjson, err)) {
        return false;
    }
    if (cfg.quant.format != "int8_tensorwise" || !cfg.quant.convrot || cfg.quant.convrot_groupsize <= 0) {
        if (err) *err = "Unsupported or non-INT8-ConvRot format: " + qjson;
        return false;
    }

    // 3. Probe Vision Encoder parameters dynamically
    int32_t v_depth = 0;
    while (st.has("visual.blocks." + std::to_string(v_depth) + ".norm1.weight")) {
        ++v_depth;
    }
    if (v_depth <= 0) {
        if (err) *err = "No visual.blocks.* found in safetensors";
        return false;
    }
    cfg.vision.depth = v_depth;

    int32_t n_mergers = 0;
    while (st.has("visual.deepstack_merger_list." + std::to_string(n_mergers) + ".norm.weight")) {
        ++n_mergers;
    }
    cfg.vision.num_deepstack_mergers = n_mergers;
    if (v_depth == 27 && n_mergers == 3) {
        cfg.vision.deepstack_visual_indexes = {8, 16, 24};
    } else if (v_depth == 24 && n_mergers == 3) {
        cfg.vision.deepstack_visual_indexes = {5, 11, 17};
    }

    if (!st.has(gk.visual_patch_embed_proj_weight) || !st.has(gk.visual_pos_embed_weight) ||
        !st.has(gk.visual_merger.linear_fc1_weight) || !st.has(gk.visual_merger.linear_fc2_weight)) {
        if (err) *err = "Missing global visual encoder tensors";
        return false;
    }
    const auto& p_emb = st.at(gk.visual_patch_embed_proj_weight);
    const auto& pos_emb = st.at(gk.visual_pos_embed_weight);
    const auto& m_fc1 = st.at(gk.visual_merger.linear_fc1_weight);
    const auto& m_fc2 = st.at(gk.visual_merger.linear_fc2_weight);
    const auto vb0 = vision_block_keys(0);
    const auto& v_mlp1 = st.at(vb0.mlp_fc1_weight);
    if (p_emb.shape.size() != 5 || pos_emb.shape.size() != 2 ||
        m_fc1.shape.size() != 2 || m_fc2.shape.size() != 2 || v_mlp1.shape.size() != 2) {
        if (err) *err = "Unexpected tensor rank in visual encoder";
        return false;
    }
    cfg.vision.hidden_size = static_cast<int32_t>(p_emb.shape[0]);
    cfg.vision.in_channels = static_cast<int32_t>(p_emb.shape[1]);
    cfg.vision.temporal_patch_size = static_cast<int32_t>(p_emb.shape[2]);
    cfg.vision.patch_size = static_cast<int32_t>(p_emb.shape[3]);
    cfg.vision.num_position_embeddings = static_cast<int32_t>(pos_emb.shape[0]);
    cfg.vision.intermediate_size = static_cast<int32_t>(v_mlp1.shape[0]);
    cfg.vision.merge_hidden_size = static_cast<int32_t>(m_fc1.shape[1]);
    cfg.vision.out_hidden_size = static_cast<int32_t>(m_fc2.shape[0]);
    if (cfg.vision.hidden_size > 0 && cfg.vision.merge_hidden_size % cfg.vision.hidden_size == 0) {
        const int32_t ratio = cfg.vision.merge_hidden_size / cfg.vision.hidden_size;
        const int32_t sq = static_cast<int32_t>(std::round(std::sqrt(static_cast<double>(ratio))));
        if (sq * sq == ratio) {
            cfg.vision.spatial_merge_size = sq;
        }
    }
    cfg.vision.num_heads = 16;
    if (cfg.vision.hidden_size % cfg.vision.num_heads == 0) {
        cfg.vision.head_dim = cfg.vision.hidden_size / cfg.vision.num_heads;
    }

    // 4. Strict 1:1 key & shape/dtype completeness validation across all tensors
    const std::vector<std::string> expected = collect_expected_keys(
        cfg.num_hidden_layers, cfg.vision.depth, cfg.vision.num_deepstack_mergers);
    const std::vector<std::string> actual = st.keys();
    cfg.total_tensors = static_cast<int32_t>(actual.size());

    std::unordered_set<std::string> expected_set(expected.begin(), expected.end());
    for (const auto& k : expected) {
        if (!st.has(k)) {
            if (err) *err = "Missing expected tensor key: " + k;
            return false;
        }
    }
    for (const auto& k : actual) {
        if (expected_set.find(k) == expected_set.end()) {
            if (err) *err = "Unexpected extra tensor key in safetensors: " + k;
            return false;
        }
    }
    if (actual.size() != expected.size()) {
        if (err) {
            *err = "Tensor count mismatch: actual=" + std::to_string(actual.size()) +
                   " expected=" + std::to_string(expected.size());
        }
        return false;
    }

    // Validate every LM layer's quantized weights, scales, norms, and comfy_quant
    auto check_qlinear = [&](const Qwen3VLQuantLinearKeys& ql, int64_t exp_out, int64_t exp_in) -> bool {
        const auto& w = st.at(ql.weight);
        const auto& s = st.at(ql.weight_scale);
        const auto& q = st.at(ql.comfy_quant);
        if (w.dtype != DType::I8 || w.shape.size() != 2 || w.shape[0] != exp_out || w.shape[1] != exp_in) {
            if (err) *err = "Invalid weight shape/dtype for " + ql.weight;
            return false;
        }
        if (s.dtype != DType::F32 || s.shape.empty() || s.shape[0] != exp_out) {
            if (err) *err = "Invalid weight_scale shape/dtype for " + ql.weight_scale;
            return false;
        }
        if (q.dtype != DType::U8) {
            if (err) *err = "Invalid comfy_quant dtype for " + ql.comfy_quant;
            return false;
        }
        Qwen3VLQuantSpec spec;
        const std::string js = st.read_utf8_tensor(ql.comfy_quant);
        if (!detail::parse_comfy_quant_json(js, spec) ||
            spec.format != cfg.quant.format ||
            spec.convrot != cfg.quant.convrot ||
            spec.convrot_groupsize != cfg.quant.convrot_groupsize) {
            if (err) *err = "Inconsistent comfy_quant spec at " + ql.comfy_quant + ": " + js;
            return false;
        }
        return true;
    };

    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i);
        if (st.at(lk.input_layernorm_weight).dtype != DType::BF16 ||
            st.at(lk.input_layernorm_weight).shape != std::vector<int64_t>{cfg.hidden_size} ||
            st.at(lk.post_attention_layernorm_weight).dtype != DType::BF16 ||
            st.at(lk.post_attention_layernorm_weight).shape != std::vector<int64_t>{cfg.hidden_size} ||
            st.at(lk.q_norm_weight).dtype != DType::BF16 ||
            st.at(lk.q_norm_weight).shape != std::vector<int64_t>{cfg.head_dim} ||
            st.at(lk.k_norm_weight).dtype != DType::BF16 ||
            st.at(lk.k_norm_weight).shape != std::vector<int64_t>{cfg.head_dim}) {
            if (err) *err = "Norm shape/dtype mismatch at LM layer " + std::to_string(i);
            return false;
        }
        if (!check_qlinear(lk.q_proj, cfg.q_dim, cfg.hidden_size) ||
            !check_qlinear(lk.k_proj, cfg.kv_dim, cfg.hidden_size) ||
            !check_qlinear(lk.v_proj, cfg.kv_dim, cfg.hidden_size) ||
            !check_qlinear(lk.o_proj, cfg.hidden_size, cfg.q_dim) ||
            !check_qlinear(lk.gate_proj, cfg.intermediate_size, cfg.hidden_size) ||
            !check_qlinear(lk.up_proj, cfg.intermediate_size, cfg.hidden_size) ||
            !check_qlinear(lk.down_proj, cfg.hidden_size, cfg.intermediate_size)) {
            return false;
        }
    }

    return true;
}

} // namespace r9700::codecs::qwen3vl
