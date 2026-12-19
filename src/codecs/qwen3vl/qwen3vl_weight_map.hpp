#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::codecs::qwen3vl {

struct Qwen3VLQuantLinearKeys {
    std::string weight;
    std::string weight_scale;
    std::string comfy_quant;
};

struct Qwen3VLLayerKeySet {
    std::string input_layernorm_weight;
    std::string post_attention_layernorm_weight;

    Qwen3VLQuantLinearKeys q_proj;
    Qwen3VLQuantLinearKeys k_proj;
    Qwen3VLQuantLinearKeys v_proj;
    Qwen3VLQuantLinearKeys o_proj;
    std::string q_norm_weight;
    std::string k_norm_weight;

    Qwen3VLQuantLinearKeys gate_proj;
    Qwen3VLQuantLinearKeys up_proj;
    Qwen3VLQuantLinearKeys down_proj;
};

struct Qwen3VLVisionBlockKeySet {
    std::string norm1_weight;
    std::string norm1_bias;
    std::string norm2_weight;
    std::string norm2_bias;
    std::string attn_qkv_weight;
    std::string attn_qkv_bias;
    std::string attn_proj_weight;
    std::string attn_proj_bias;
    std::string mlp_fc1_weight;
    std::string mlp_fc1_bias;
    std::string mlp_fc2_weight;
    std::string mlp_fc2_bias;
};

struct Qwen3VLMergerKeySet {
    std::string norm_weight;
    std::string norm_bias;
    std::string linear_fc1_weight;
    std::string linear_fc1_bias;
    std::string linear_fc2_weight;
    std::string linear_fc2_bias;
};

struct Qwen3VLGlobalKeySet {
    std::string embed_tokens_weight;
    std::string visual_patch_embed_proj_weight;
    std::string visual_patch_embed_proj_bias;
    std::string visual_pos_embed_weight;
    Qwen3VLMergerKeySet visual_merger;
};

inline Qwen3VLQuantLinearKeys make_quant_linear_keys(const std::string& prefix) {
    return Qwen3VLQuantLinearKeys{
        prefix + ".weight",
        prefix + ".weight_scale",
        prefix + ".comfy_quant",
    };
}

inline Qwen3VLLayerKeySet lm_layer_keys(int32_t layer_idx) {
    const std::string p = "model.layers." + std::to_string(layer_idx) + ".";
    return Qwen3VLLayerKeySet{
        p + "input_layernorm.weight",
        p + "post_attention_layernorm.weight",
        make_quant_linear_keys(p + "self_attn.q_proj"),
        make_quant_linear_keys(p + "self_attn.k_proj"),
        make_quant_linear_keys(p + "self_attn.v_proj"),
        make_quant_linear_keys(p + "self_attn.o_proj"),
        p + "self_attn.q_norm.weight",
        p + "self_attn.k_norm.weight",
        make_quant_linear_keys(p + "mlp.gate_proj"),
        make_quant_linear_keys(p + "mlp.up_proj"),
        make_quant_linear_keys(p + "mlp.down_proj"),
    };
}

inline Qwen3VLVisionBlockKeySet vision_block_keys(int32_t block_idx) {
    const std::string p = "visual.blocks." + std::to_string(block_idx) + ".";
    return Qwen3VLVisionBlockKeySet{
        p + "norm1.weight",
        p + "norm1.bias",
        p + "norm2.weight",
        p + "norm2.bias",
        p + "attn.qkv.weight",
        p + "attn.qkv.bias",
        p + "attn.proj.weight",
        p + "attn.proj.bias",
        p + "mlp.linear_fc1.weight",
        p + "mlp.linear_fc1.bias",
        p + "mlp.linear_fc2.weight",
        p + "mlp.linear_fc2.bias",
    };
}

inline Qwen3VLMergerKeySet deepstack_merger_keys(int32_t merger_idx) {
    const std::string p = "visual.deepstack_merger_list." + std::to_string(merger_idx) + ".";
    return Qwen3VLMergerKeySet{
        p + "norm.weight",
        p + "norm.bias",
        p + "linear_fc1.weight",
        p + "linear_fc1.bias",
        p + "linear_fc2.weight",
        p + "linear_fc2.bias",
    };
}

inline Qwen3VLGlobalKeySet global_keys() {
    return Qwen3VLGlobalKeySet{
        "model.embed_tokens.weight",
        "visual.patch_embed.proj.weight",
        "visual.patch_embed.proj.bias",
        "visual.pos_embed.weight",
        Qwen3VLMergerKeySet{
            "visual.merger.norm.weight",
            "visual.merger.norm.bias",
            "visual.merger.linear_fc1.weight",
            "visual.merger.linear_fc1.bias",
            "visual.merger.linear_fc2.weight",
            "visual.merger.linear_fc2.bias",
        },
    };
}

inline std::vector<std::string> collect_expected_keys(
    int32_t num_hidden_layers,
    int32_t vision_depth,
    int32_t num_deepstack_mergers) {
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(1 + num_hidden_layers * 25 + vision_depth * 12 + num_deepstack_mergers * 6 + 9));

    const auto gk = global_keys();
    out.push_back(gk.embed_tokens_weight);
    out.push_back(gk.visual_patch_embed_proj_weight);
    out.push_back(gk.visual_patch_embed_proj_bias);
    out.push_back(gk.visual_pos_embed_weight);
    out.push_back(gk.visual_merger.norm_weight);
    out.push_back(gk.visual_merger.norm_bias);
    out.push_back(gk.visual_merger.linear_fc1_weight);
    out.push_back(gk.visual_merger.linear_fc1_bias);
    out.push_back(gk.visual_merger.linear_fc2_weight);
    out.push_back(gk.visual_merger.linear_fc2_bias);

    auto push_qlinear = [&](const Qwen3VLQuantLinearKeys& q) {
        out.push_back(q.weight);
        out.push_back(q.weight_scale);
        out.push_back(q.comfy_quant);
    };

    for (int32_t i = 0; i < num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i);
        out.push_back(lk.input_layernorm_weight);
        out.push_back(lk.post_attention_layernorm_weight);
        push_qlinear(lk.q_proj);
        push_qlinear(lk.k_proj);
        push_qlinear(lk.v_proj);
        push_qlinear(lk.o_proj);
        out.push_back(lk.q_norm_weight);
        out.push_back(lk.k_norm_weight);
        push_qlinear(lk.gate_proj);
        push_qlinear(lk.up_proj);
        push_qlinear(lk.down_proj);
    }

    for (int32_t b = 0; b < vision_depth; ++b) {
        const auto vk = vision_block_keys(b);
        out.push_back(vk.norm1_weight);
        out.push_back(vk.norm1_bias);
        out.push_back(vk.norm2_weight);
        out.push_back(vk.norm2_bias);
        out.push_back(vk.attn_qkv_weight);
        out.push_back(vk.attn_qkv_bias);
        out.push_back(vk.attn_proj_weight);
        out.push_back(vk.attn_proj_bias);
        out.push_back(vk.mlp_fc1_weight);
        out.push_back(vk.mlp_fc1_bias);
        out.push_back(vk.mlp_fc2_weight);
        out.push_back(vk.mlp_fc2_bias);
    }

    for (int32_t m = 0; m < num_deepstack_mergers; ++m) {
        const auto mk = deepstack_merger_keys(m);
        out.push_back(mk.norm_weight);
        out.push_back(mk.norm_bias);
        out.push_back(mk.linear_fc1_weight);
        out.push_back(mk.linear_fc1_bias);
        out.push_back(mk.linear_fc2_weight);
        out.push_back(mk.linear_fc2_bias);
    }

    return out;
}

} // namespace r9700::codecs::qwen3vl
