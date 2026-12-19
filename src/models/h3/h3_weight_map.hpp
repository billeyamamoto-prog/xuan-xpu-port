#pragma once
#include <string>

namespace r9700::models::h3 {

struct H3BlockKeySet {
    std::string norm1_weight;
    std::string norm2_weight;

    std::string adaln_weight;
    std::string adaln_scale;
    std::string adaln_bias;
    std::string adaln_quant;

    std::string qkv_weight;
    std::string qkv_scale;
    std::string qkv_bias;
    std::string qkv_quant;
    std::string q_norm_weight;
    std::string k_norm_weight;

    std::string out_weight;
    std::string out_scale;
    std::string out_bias;
    std::string out_quant;

    std::string fc1_weight;
    std::string fc1_scale;
    std::string fc1_bias;
    std::string fc1_quant;

    std::string fc2_weight;
    std::string fc2_scale;
    std::string fc2_bias;
    std::string fc2_quant;
};

inline H3BlockKeySet block_keys(int layer_idx) {
    const std::string p = "blocks." + std::to_string(layer_idx) + ".";
    return H3BlockKeySet{
        p + "norm1.weight",
        p + "norm2.weight",

        p + "adaln_proj.linear.weight",
        p + "adaln_proj.linear.weight_scale",
        p + "adaln_proj.linear.bias",
        p + "adaln_proj.linear.comfy_quant",

        p + "attn.qkv_proj.weight",
        p + "attn.qkv_proj.weight_scale",
        p + "attn.qkv_proj.bias",
        p + "attn.qkv_proj.comfy_quant",
        p + "attn.q_norm.weight",
        p + "attn.k_norm.weight",

        p + "attn.out_proj.weight",
        p + "attn.out_proj.weight_scale",
        p + "attn.out_proj.bias",
        p + "attn.out_proj.comfy_quant",

        p + "mlp.fc1.weight",
        p + "mlp.fc1.weight_scale",
        p + "mlp.fc1.bias",
        p + "mlp.fc1.comfy_quant",

        p + "mlp.fc2.weight",
        p + "mlp.fc2.weight_scale",
        p + "mlp.fc2.bias",
        p + "mlp.fc2.comfy_quant",
    };
}

} // namespace r9700::models::h3
