#include "codecs/video_vae/video_vae.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <numbers>
#include <set>

namespace r9700::video_vae {

namespace {

inline size_t align_up_bytes(size_t bytes, size_t align) {
    if (align <= 1) return bytes;
    return ((bytes + align - 1) / align) * align;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

std::vector<float> read_tensor_as_f32(const SafetensorEntry& e) {
    int64_t n = e.shape.empty() ? 0 : 1;
    for (int64_t d : e.shape) n *= d;
    std::vector<float> out(static_cast<size_t>(std::max<int64_t>(0, n)), 0.0f);
    if (n <= 0 || !e.host_ptr) return out;
    if (e.dtype == DType::F32) {
        std::memcpy(out.data(), e.host_ptr, static_cast<size_t>(n) * sizeof(float));
    } else if (e.dtype == DType::F16) {
        const auto* p = static_cast<const uint16_t*>(e.host_ptr);
        for (int64_t i = 0; i < n; ++i) {
            out[static_cast<size_t>(i)] = fp16_bits_to_f32(p[i]);
        }
    }
    return out;
}

// Minimal JSON value extractors for __metadata__.minimax_h3_video_vae and .comfy_quant
size_t find_json_key_colon(const std::string& js, const std::string& key, size_t start_pos = 0) {
    std::string needle = "\"" + key + "\"";
    size_t pos = js.find(needle, start_pos);
    if (pos == std::string::npos) return std::string::npos;
    size_t colon = js.find(':', pos + needle.size());
    if (colon == std::string::npos) return std::string::npos;
    size_t val = colon + 1;
    while (val < js.size() && std::isspace(static_cast<unsigned char>(js[val]))) ++val;
    return val;
}

bool extract_json_string(const std::string& js, const std::string& key, std::string& out) {
    size_t v = find_json_key_colon(js, key);
    if (v == std::string::npos || v >= js.size() || js[v] != '"') return false;
    ++v;
    size_t end = js.find('"', v);
    if (end == std::string::npos) return false;
    out = js.substr(v, end - v);
    return true;
}

bool extract_json_bool(const std::string& js, const std::string& key, bool& out) {
    size_t v = find_json_key_colon(js, key);
    if (v == std::string::npos) return false;
    if (js.compare(v, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (js.compare(v, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool extract_json_double(const std::string& js, const std::string& key, double& out) {
    size_t v = find_json_key_colon(js, key);
    if (v == std::string::npos) return false;
    const char* start = js.c_str() + v;
    char* endp = nullptr;
    double val = std::strtod(start, &endp);
    if (endp == start) return false;
    out = val;
    return true;
}

bool extract_json_int(const std::string& js, const std::string& key, int32_t& out) {
    double d = 0.0;
    if (!extract_json_double(js, key, d)) return false;
    out = static_cast<int32_t>(std::llround(d));
    return true;
}

bool extract_json_float_array(const std::string& js, const std::string& key, std::vector<float>& out) {
    size_t v = find_json_key_colon(js, key);
    if (v == std::string::npos || v >= js.size() || js[v] != '[') return false;
    size_t close = js.find(']', v + 1);
    if (close == std::string::npos) return false;
    out.clear();
    const char* p = js.c_str() + v + 1;
    const char* end = js.c_str() + close;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        double val = std::strtod(p, &next);
        if (next == p) return false;
        out.push_back(static_cast<float>(val));
        p = next;
    }
    return true;
}

bool extract_json_int_array(const std::string& js, const std::string& key, std::vector<int32_t>& out) {
    std::vector<float> fv;
    if (!extract_json_float_array(js, key, fv)) return false;
    out.resize(fv.size());
    for (size_t i = 0; i < fv.size(); ++i) {
        out[i] = static_cast<int32_t>(std::llround(fv[i]));
    }
    return true;
}

bool bind_vae_conv3d(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    VaeConv3dHostDesc& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    if (!mmap.has(wk)) {
        if (err) *err = "Missing VAE conv3d weight: " + wk;
        return false;
    }
    const auto& we = mmap.at(wk);
    if ((we.dtype != DType::F16 && we.dtype != DType::F32 && we.dtype != DType::BF16) || we.shape.size() != 5) {
        if (err) *err = "Invalid VAE conv3d weight shape/dtype: " + wk;
        return false;
    }
    consumed.insert(wk);
    out.weight = we.host_ptr;
    out.weight_dtype = we.dtype;
    out.out_channels = static_cast<int32_t>(we.shape[0]);
    out.in_channels = static_cast<int32_t>(we.shape[1]);
    out.k_t = static_cast<int32_t>(we.shape[2]);
    out.k_h = static_cast<int32_t>(we.shape[3]);
    out.k_w = static_cast<int32_t>(we.shape[4]);

    if (mmap.has(bk)) {
        const auto& be = mmap.at(bk);
        if ((be.dtype != DType::F16 && be.dtype != DType::F32 && be.dtype != DType::BF16) ||
            be.shape.size() != 1 || be.shape[0] != we.shape[0]) {
            if (err) *err = "Invalid VAE conv3d bias: " + bk;
            return false;
        }
        out.bias = be.host_ptr;
        out.bias_dtype = be.dtype;
        consumed.insert(bk);
    } else {
        out.bias = nullptr;
    }
    return true;
}

bool bind_vae_norm(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    bool allow_no_bias,
    int32_t num_groups,
    float eps,
    VaeNormHostDesc& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    if (!mmap.has(wk)) {
        if (err) *err = "Missing VAE norm weight: " + wk;
        return false;
    }
    const auto& we = mmap.at(wk);
    if ((we.dtype != DType::F16 && we.dtype != DType::F32 && we.dtype != DType::BF16) || we.shape.size() != 1) {
        if (err) *err = "Invalid VAE norm weight: " + wk;
        return false;
    }
    consumed.insert(wk);
    out.weight = we.host_ptr;
    out.weight_dtype = we.dtype;
    out.dim = static_cast<int32_t>(we.shape[0]);
    out.num_groups = num_groups;
    out.eps = eps;

    if (mmap.has(bk)) {
        const auto& be = mmap.at(bk);
        if ((be.dtype != DType::F16 && be.dtype != DType::F32 && be.dtype != DType::BF16) ||
            be.shape.size() != 1 || be.shape[0] != we.shape[0]) {
            if (err) *err = "Invalid VAE norm bias: " + bk;
            return false;
        }
        out.bias = be.host_ptr;
        out.bias_dtype = be.dtype;
        consumed.insert(bk);
    } else if (allow_no_bias) {
        out.bias = nullptr;
    } else {
        if (err) *err = "Missing required VAE norm bias: " + bk;
        return false;
    }
    return true;
}

bool bind_vae_linear(
    const SafetensorsMmap& mmap,
    const std::string& prefix,
    VaeLinearHostDesc& out,
    std::set<std::string>& consumed,
    std::string* err)
{
    std::string wk = prefix + ".weight";
    std::string bk = prefix + ".bias";
    std::string sk = prefix + ".weight_scale";
    std::string qk = prefix + ".comfy_quant";
    if (!mmap.has(wk)) {
        if (err) *err = "Missing VAE linear weight: " + wk;
        return false;
    }
    const auto& we = mmap.at(wk);
    if (we.shape.size() != 2) {
        if (err) *err = "Invalid VAE linear weight ndim: " + wk;
        return false;
    }
    consumed.insert(wk);
    out.weight = we.host_ptr;
    out.weight_dtype = we.dtype;
    out.out_features = static_cast<int32_t>(we.shape[0]);
    out.in_features = static_cast<int32_t>(we.shape[1]);

    if (mmap.has(bk)) {
        const auto& be = mmap.at(bk);
        if ((be.dtype != DType::F16 && be.dtype != DType::F32 && be.dtype != DType::BF16) ||
            be.shape.size() != 1 || be.shape[0] != we.shape[0]) {
            if (err) *err = "Invalid VAE linear bias: " + bk;
            return false;
        }
        out.bias = be.host_ptr;
        out.bias_dtype = be.dtype;
        consumed.insert(bk);
    } else {
        out.bias = nullptr;
    }

    if (we.dtype == DType::I8) {
        out.is_quantized = true;
        if (!mmap.has(sk) || !mmap.has(qk)) {
            if (err) *err = "INT8 VAE linear missing weight_scale or comfy_quant: " + prefix;
            return false;
        }
        const auto& se = mmap.at(sk);
        if (se.dtype != DType::F32 ||
            !((se.shape.size() == 2 && se.shape[0] == we.shape[0] && se.shape[1] == 1) ||
              (se.shape.size() == 1 && se.shape[0] == we.shape[0]))) {
            if (err) *err = "Invalid weight_scale shape/dtype for: " + sk;
            return false;
        }
        out.weight_scale = static_cast<const float*>(se.host_ptr);
        consumed.insert(sk);

        std::string qjson = mmap.read_utf8_tensor(qk);
        consumed.insert(qk);
        extract_json_string(qjson, "format", out.quant_format);
        extract_json_bool(qjson, "convrot", out.convrot);
        extract_json_int(qjson, "convrot_groupsize", out.convrot_groupsize);
        if (out.quant_format.find("int4") != std::string::npos) {
            if (err) *err = "INT4 quantization is strictly forbidden by PHASE2_CONTRACT: " + prefix;
            return false;
        }
    } else if (we.dtype == DType::F16 || we.dtype == DType::F32 || we.dtype == DType::BF16) {
        out.is_quantized = false;
        out.weight_scale = nullptr;
        out.convrot = false;
        out.convrot_groupsize = 0;
    } else {
        if (err) *err = "Unsupported VAE linear weight dtype for: " + wk;
        return false;
    }
    return true;
}

int32_t py_mod_pos(int32_t a, int32_t m) {
    int32_t r = a % m;
    return r < 0 ? (r + m) : r;
}

int32_t ceil_div_i32(int32_t a, int32_t b) {
    return (a + b - 1) / b;
}

} // namespace

bool VideoVAE::load_and_probe(const std::string& safetensors_path, std::string* err) {
    if (!mmap_.open(safetensors_path, err)) {
        return false;
    }

    cfg_ = VideoVaeConfig{};
    std::set<std::string> consumed;

    // 1. Parse __metadata__.minimax_h3_video_vae if present
    int32_t meta_heads = 0;
    int32_t meta_dim_head = 0;
    int32_t meta_vae_ratio = 0;
    int32_t meta_vae_ratio_t = 0;
    int32_t meta_out_ch = 0;
    double meta_rope_ratio = 0.75;
    double meta_rope_theta = 100.0;
    std::vector<int32_t> meta_space_down;
    std::vector<int32_t> meta_time_down;

    const auto& meta_map = mmap_.metadata();
    auto mit = meta_map.find("minimax_h3_video_vae");
    if (mit != meta_map.end()) {
        const std::string& mjs = mit->second;
        std::vector<float> m_mean, m_std;
        if (extract_json_float_array(mjs, "latents_mean", m_mean) &&
            extract_json_float_array(mjs, "latents_std", m_std) &&
            m_mean.size() == m_std.size() && !m_mean.empty()) {
            cfg_.has_metadata_stats = true;
            cfg_.latents_mean = m_mean;
            cfg_.latents_std = m_std;
        }
        extract_json_int(mjs, "vae_clip_length", cfg_.clip_length);
        extract_json_int(mjs, "vae_token_drop", cfg_.token_drop);
        extract_json_int(mjs, "vae_ratio", meta_vae_ratio);
        extract_json_int(mjs, "vae_ratio_t", meta_vae_ratio_t);
        extract_json_int(mjs, "out_ch", meta_out_ch);
        extract_json_int(mjs, "heads", meta_heads);
        extract_json_int(mjs, "dim_head", meta_dim_head);
        extract_json_double(mjs, "rope_dim_ratio", meta_rope_ratio);
        extract_json_double(mjs, "rope_theta", meta_rope_theta);
        extract_json_int_array(mjs, "space_down", meta_space_down);
        extract_json_int_array(mjs, "time_down", meta_time_down);
    }
    cfg_.rope_theta = static_cast<float>(meta_rope_theta);

    // 2. Top-level latent stats & convs
    if (mmap_.has("latents_mean") && mmap_.has("latents_std")) {
        const auto& me = mmap_.at("latents_mean");
        const auto& se = mmap_.at("latents_std");
        if (me.shape.size() != 1 || se.shape.size() != 1 || me.shape[0] != se.shape[0]) {
            if (err) *err = "Invalid latents_mean / latents_std tensor shape";
            return false;
        }
        consumed.insert("latents_mean");
        consumed.insert("latents_std");
        cfg_.has_tensor_stats = true;
        std::vector<float> t_mean = read_tensor_as_f32(me);
        std::vector<float> t_std = read_tensor_as_f32(se);
        if (cfg_.has_metadata_stats) {
            if (t_mean.size() != cfg_.latents_mean.size()) {
                if (err) *err = "Mismatch between metadata and tensor latents_mean length";
                return false;
            }
            for (size_t i = 0; i < t_mean.size(); ++i) {
                if (std::fabs(t_mean[i] - cfg_.latents_mean[i]) > 5e-3f ||
                    std::fabs(t_std[i] - cfg_.latents_std[i]) > 5e-3f) {
                    if (err) *err = "Mismatch between metadata and tensor latents_mean/std values";
                    return false;
                }
            }
            if (me.dtype == DType::F32) {
                cfg_.latents_mean = std::move(t_mean);
                cfg_.latents_std = std::move(t_std);
            }
        } else {
            cfg_.latents_mean = std::move(t_mean);
            cfg_.latents_std = std::move(t_std);
        }
    }
    if (cfg_.latents_mean.empty()) {
        if (err) *err = "Missing latents_mean/std in both metadata and tensors";
        return false;
    }

    if (!bind_vae_conv3d(mmap_, "post_quant_conv", post_quant_conv_, consumed, err)) return false;
    cfg_.embed_dim = post_quant_conv_.in_channels;
    cfg_.z_channels = post_quant_conv_.out_channels;

    if (mmap_.has("quant_conv.weight")) {
        if (!bind_vae_conv3d(mmap_, "quant_conv", quant_conv_, consumed, err)) return false;
    }

    // 3. ViT3D Decoder header / footer
    if (!mmap_.has("decoder.register_tokens")) {
        if (err) *err = "Missing decoder.register_tokens";
        return false;
    }
    {
        const auto& re = mmap_.at("decoder.register_tokens");
        if (re.shape.size() != 3 || re.shape[0] != 1) {
            if (err) *err = "Invalid decoder.register_tokens shape";
            return false;
        }
        consumed.insert("decoder.register_tokens");
        dec_register_tokens_ = re.host_ptr;
        dec_register_dtype_ = re.dtype;
        cfg_.num_register_tokens = static_cast<int32_t>(re.shape[1]);
        cfg_.decoder_dim = static_cast<int32_t>(re.shape[2]);
    }

    if (mmap_.has("decoder.mask_token")) {
        const auto& me = mmap_.at("decoder.mask_token");
        if (me.shape.size() != 3 || me.shape[0] != 1 || me.shape[2] != cfg_.decoder_dim) {
            if (err) *err = "Invalid decoder.mask_token shape";
            return false;
        }
        consumed.insert("decoder.mask_token");
        dec_mask_token_ = me.host_ptr;
        dec_mask_dtype_ = me.dtype;
        cfg_.num_mask_tokens = static_cast<int32_t>(me.shape[1]);
    }

    if (!bind_vae_linear(mmap_, "decoder.x_embedder", dec_x_embedder_, consumed, err)) return false;
    if (!bind_vae_norm(mmap_, "decoder.norm_out", false, 1, cfg_.norm_eps, dec_norm_out_, consumed, err)) return false;
    if (!bind_vae_linear(mmap_, "decoder.proj_out", dec_proj_out_, consumed, err)) return false;

    // 4. Dynamically discover all decoder.transformer_blocks.{i}
    std::set<int32_t> dec_layer_ids;
    const std::string dec_blk_prefix = "decoder.transformer_blocks.";
    const auto all_keys = mmap_.keys();
    for (const auto& k : all_keys) {
        if (k.rfind(dec_blk_prefix, 0) == 0) {
            size_t dot = k.find('.', dec_blk_prefix.size());
            if (dot != std::string::npos) {
                dec_layer_ids.insert(std::stoi(k.substr(dec_blk_prefix.size(), dot - dec_blk_prefix.size())));
            }
        }
    }
    if (dec_layer_ids.empty()) {
        if (err) *err = "No decoder.transformer_blocks found in Video VAE checkpoint";
        return false;
    }

    dec_blocks_.clear();
    dec_blocks_.reserve(dec_layer_ids.size());
    bool any_quantized = false;
    bool all_quantized = true;

    for (int32_t lid : dec_layer_ids) {
        std::string bpref = dec_blk_prefix + std::to_string(lid);
        Vit3dBlockDesc blk{};
        blk.layer_index = lid;
        if (!bind_vae_norm(mmap_, bpref + ".norm1", true, 1, cfg_.norm_eps, blk.norm1, consumed, err)) return false;
        if (!bind_vae_linear(mmap_, bpref + ".attn.to_qkv", blk.attn_to_qkv, consumed, err)) return false;
        if (!bind_vae_linear(mmap_, bpref + ".attn.to_out", blk.attn_to_out, consumed, err)) return false;
        if (!bind_vae_norm(mmap_, bpref + ".norm2", true, 1, cfg_.norm_eps, blk.norm2, consumed, err)) return false;
        if (!bind_vae_linear(mmap_, bpref + ".ff.w1", blk.ff_w1, consumed, err)) return false;
        if (!bind_vae_linear(mmap_, bpref + ".ff.w2", blk.ff_w2, consumed, err)) return false;

        std::string s1k = bpref + ".scale1";
        std::string s2k = bpref + ".scale2";
        if (!mmap_.has(s1k) || !mmap_.has(s2k)) {
            if (err) *err = "Missing scale1/scale2 in " + bpref;
            return false;
        }
        const auto& s1e = mmap_.at(s1k);
        const auto& s2e = mmap_.at(s2k);
        if (s1e.shape.size() != 1 || s2e.shape.size() != 1 ||
            s1e.shape[0] != cfg_.decoder_dim || s2e.shape[0] != cfg_.decoder_dim) {
            if (err) *err = "Invalid scale1/scale2 shape in " + bpref;
            return false;
        }
        consumed.insert(s1k);
        consumed.insert(s2k);
        blk.scale1 = s1e.host_ptr;
        blk.scale1_dtype = s1e.dtype;
        blk.scale2 = s2e.host_ptr;
        blk.scale2_dtype = s2e.dtype;

        bool blk_q = blk.attn_to_qkv.is_quantized && blk.attn_to_out.is_quantized &&
                     blk.ff_w1.is_quantized && blk.ff_w2.is_quantized;
        any_quantized = any_quantized || blk_q;
        all_quantized = all_quantized && blk_q;
        if (blk_q && cfg_.convrot_groupsize == 0) {
            cfg_.convrot_groupsize = blk.attn_to_qkv.convrot_groupsize;
        }
        dec_blocks_.push_back(blk);
    }

    cfg_.format = all_quantized ? VideoVaeWeightFormat::INT8_CONVROT : VideoVaeWeightFormat::FP16;
    cfg_.decoder_layers = static_cast<int32_t>(dec_blocks_.size());
    cfg_.decoder_ffn_inner = dec_blocks_[0].ff_w2.in_features;

    // 5. Dynamically probe 3D Causal CNN Encoder if present
    if (mmap_.has("encoder.conv_in.weight")) {
        if (!bind_vae_conv3d(mmap_, "encoder.conv_in", enc_conv_in_, consumed, err)) return false;
        if (!bind_vae_norm(mmap_, "encoder.norm_out", false, 32, 1e-6f, enc_norm_out_, consumed, err)) return false;
        if (!bind_vae_conv3d(mmap_, "encoder.conv_out", enc_conv_out_, consumed, err)) return false;

        cfg_.encoder_in_channels = enc_conv_in_.in_channels;
        cfg_.encoder_base_ch = enc_conv_in_.out_channels;
        cfg_.encoder_out_ch = enc_conv_out_.out_channels;

        std::map<int32_t, std::set<int32_t>> level_blocks;
        std::set<int32_t> level_ids;
        const std::string enc_down_pref = "encoder.down.";
        for (const auto& k : all_keys) {
            if (k.rfind(enc_down_pref, 0) == 0) {
                size_t dot1 = k.find('.', enc_down_pref.size());
                if (dot1 == std::string::npos) continue;
                int32_t lvl = std::stoi(k.substr(enc_down_pref.size(), dot1 - enc_down_pref.size()));
                level_ids.insert(lvl);
                const std::string blk_tag = ".block.";
                if (k.compare(dot1, blk_tag.size(), blk_tag) == 0) {
                    size_t bstart = dot1 + blk_tag.size();
                    size_t dot2 = k.find('.', bstart);
                    if (dot2 != std::string::npos) {
                        int32_t bidx = std::stoi(k.substr(bstart, dot2 - bstart));
                        level_blocks[lvl].insert(bidx);
                    }
                }
            }
        }

        enc_levels_.clear();
        int32_t total_res = 0;
        int32_t total_down = 0;
        for (int32_t lvl : level_ids) {
            EncoderDownLevelDesc ldesc{};
            ldesc.level_index = lvl;
            std::string lpref = enc_down_pref + std::to_string(lvl);
            for (int32_t bidx : level_blocks[lvl]) {
                std::string rpref = lpref + ".block." + std::to_string(bidx);
                EncoderResBlock3dDesc rdesc{};
                rdesc.level_index = lvl;
                rdesc.block_index = bidx;
                if (mmap_.has(rpref + ".conv1.weight")) {
                    rdesc.is_pruned_shortcut = false;
                    if (!bind_vae_norm(mmap_, rpref + ".norm1", false, 32, 1e-6f, rdesc.norm1, consumed, err)) return false;
                    if (!bind_vae_conv3d(mmap_, rpref + ".conv1", rdesc.conv1, consumed, err)) return false;
                    if (!bind_vae_norm(mmap_, rpref + ".norm2", false, 32, 1e-6f, rdesc.norm2, consumed, err)) return false;
                    if (!bind_vae_conv3d(mmap_, rpref + ".conv2", rdesc.conv2, consumed, err)) return false;
                    if (mmap_.has(rpref + ".nin_shortcut.weight")) {
                        rdesc.has_nin_shortcut = true;
                        if (!bind_vae_conv3d(mmap_, rpref + ".nin_shortcut", rdesc.nin_shortcut, consumed, err)) return false;
                    }
                } else if (mmap_.has(rpref + ".nin_shortcut.weight")) {
                    rdesc.is_pruned_shortcut = true;
                    rdesc.has_nin_shortcut = true;
                    if (!bind_vae_conv3d(mmap_, rpref + ".nin_shortcut", rdesc.nin_shortcut, consumed, err)) return false;
                } else {
                    if (err) *err = "Unrecognized encoder block at " + rpref;
                    return false;
                }
                ldesc.blocks.push_back(rdesc);
                ++total_res;
            }
            if (mmap_.has(lpref + ".downsample.conv.weight")) {
                ldesc.has_downsample = true;
                if (!bind_vae_conv3d(mmap_, lpref + ".downsample.conv", ldesc.downsample_conv, consumed, err)) return false;
                if (lvl >= 0 && static_cast<size_t>(lvl) < meta_time_down.size()) {
                    ldesc.downsample_conv.stride_t = meta_time_down[static_cast<size_t>(lvl)];
                }
                if (lvl >= 0 && static_cast<size_t>(lvl) < meta_space_down.size()) {
                    ldesc.downsample_conv.stride_h = meta_space_down[static_cast<size_t>(lvl)];
                    ldesc.downsample_conv.stride_w = meta_space_down[static_cast<size_t>(lvl)];
                }
                ++total_down;
            }
            enc_levels_.push_back(ldesc);
        }
        cfg_.encoder_num_levels = static_cast<int32_t>(enc_levels_.size());
        cfg_.encoder_total_res_blocks = total_res;
        cfg_.encoder_num_downsamples = total_down;
    }

    // 6. Dynamically resolve patch_size, patch_size_t, out_channels, heads, head_dim, rope_rot_dim
    cfg_.out_channels = meta_out_ch > 0 ? meta_out_ch : (cfg_.encoder_in_channels > 0 ? cfg_.encoder_in_channels : 3);
    if (meta_vae_ratio > 0 && meta_vae_ratio_t > 0) {
        cfg_.patch_size = meta_vae_ratio;
        cfg_.patch_size_t = meta_vae_ratio_t;
    } else if (!meta_space_down.empty() && !meta_time_down.empty()) {
        int32_t sr = 1, tr = 1;
        for (int32_t v : meta_space_down) sr *= v;
        for (int32_t v : meta_time_down) tr *= v;
        cfg_.patch_size = sr;
        cfg_.patch_size_t = tr;
    } else {
        // Deduce from proj_out.out_features == out_channels * patch_size_t * patch_size^2
        int32_t patch_vol = dec_proj_out_.out_features / std::max(1, cfg_.out_channels);
        int32_t inferred_p = 16;
        while (inferred_p > 1 && (patch_vol % (inferred_p * inferred_p)) != 0) {
            inferred_p >>= 1;
        }
        cfg_.patch_size = inferred_p;
        cfg_.patch_size_t = patch_vol / (inferred_p * inferred_p);
    }

    if (dec_proj_out_.out_features != cfg_.out_channels * cfg_.patch_size_t * cfg_.patch_size * cfg_.patch_size) {
        if (err) *err = "decoder.proj_out out_features does not match out_channels * pt * p * p";
        return false;
    }

    if (meta_heads > 0 && meta_dim_head > 0 && meta_heads * meta_dim_head == cfg_.decoder_dim) {
        cfg_.decoder_heads = meta_heads;
        cfg_.decoder_head_dim = meta_dim_head;
    } else {
        cfg_.decoder_head_dim = 64;
        cfg_.decoder_heads = cfg_.decoder_dim / cfg_.decoder_head_dim;
    }
    cfg_.rope_rot_dim = static_cast<int32_t>(cfg_.decoder_head_dim * meta_rope_ratio);

    // 7. Verify 100% key coverage
    cfg_.total_tensors = all_keys.size();
    cfg_.mapped_tensors = consumed.size();
    cfg_.total_weight_bytes = 0;
    unmapped_keys_.clear();
    for (const auto& k : all_keys) {
        cfg_.total_weight_bytes += mmap_.at(k).nbytes();
        if (consumed.find(k) == consumed.end()) {
            unmapped_keys_.push_back(k);
        }
    }
    if (!unmapped_keys_.empty()) {
        if (err) {
            *err = "Unmapped tensors in Video VAE (" + std::to_string(unmapped_keys_.size()) +
                   "), first: " + unmapped_keys_[0];
        }
        return false;
    }
    return true;
}

VideoVaeVramBudget VideoVAE::estimate_vram_budget(
    int32_t max_tile_batch,
    int32_t chunk_latent_t,
    int32_t tile_pixel_h,
    int32_t tile_pixel_w,
    bool include_encoder_weights,
    size_t audio_vae_reserve_bytes) const
{
    VideoVaeVramBudget b{};
    size_t dec_w = 0;
    size_t enc_w = 0;
    for (const auto& k : mmap_.keys()) {
        const auto& e = mmap_.at(k);
        if (e.dtype == DType::U8) continue; // comfy_quant JSON stays on host
        size_t nb = align_up_bytes(e.nbytes(), 256);
        // F32 norms/biases/x_embedder/proj_out converted to BF16 on device save half, or kept at native size:
        // budget conservatively at full stored size + B-tiling padding headroom.
        if (k.rfind("encoder.", 0) == 0 || k.rfind("quant_conv.", 0) == 0) {
            enc_w += nb;
        } else {
            dec_w += nb;
        }
    }
    b.decoder_weights_bytes = align_up_bytes(dec_w + (8ULL << 20), 256);
    b.encoder_weights_bytes = include_encoder_weights ? align_up_bytes(enc_w + (4ULL << 20), 256) : 0;

    const int32_t p = std::max(1, cfg_.patch_size);
    const int32_t pt = std::max(1, cfg_.patch_size_t);
    const int32_t lat_h = ceil_div_i32(tile_pixel_h, p);
    const int32_t lat_w = ceil_div_i32(tile_pixel_w, p);
    const int32_t num_patches = chunk_latent_t * lat_h * lat_w;
    const int32_t num_suffix = cfg_.num_register_tokens + 1;
    const int32_t seq_per_tile = num_patches + num_suffix;
    const int32_t total_seq = std::max(1, max_tile_batch) * seq_per_tile;
    const int32_t s_pad = ((total_seq + 127) / 128) * 128;
    const int32_t D = std::max(1, cfg_.decoder_dim);
    const int32_t F = std::max(1, cfg_.decoder_ffn_inner);

    // Residual stream x_seq + norm_buf + proj_out_buf: 3 * [total_seq, D] BF16 + RoPE tables
    b.tile_token_act_bytes = align_up_bytes(
        3ULL * static_cast<size_t>(s_pad) * D * sizeof(__hip_bfloat16) +
        2ULL * static_cast<size_t>(s_pad) * static_cast<size_t>(cfg_.rope_rot_dim) * sizeof(float),
        256);

    // QKV [total_seq, 3*D] BF16 + attn_out [total_seq, D] BF16 + WMMA workspace
    b.attn_qkv_workspace_bytes = align_up_bytes(
        4ULL * static_cast<size_t>(s_pad) * D * sizeof(__hip_bfloat16) + (16ULL << 20),
        256);

    // FFN w1 [total_seq, 2*F] BF16 + SwiGLU mid [total_seq, F] BF16 + proj_out [total_seq, 3072]
    b.ffn_workspace_bytes = align_up_bytes(
        3ULL * static_cast<size_t>(s_pad) * F * sizeof(__hip_bfloat16) +
        static_cast<size_t>(s_pad) * static_cast<size_t>(dec_proj_out_.out_features) * sizeof(__hip_bfloat16),
        256);

    if (cfg_.format == VideoVaeWeightFormat::INT8_CONVROT) {
        b.convrot_quant_scratch_bytes = align_up_bytes(
            static_cast<size_t>(s_pad) * static_cast<size_t>(F) * sizeof(int8_t) +
            static_cast<size_t>(s_pad) * sizeof(float),
            256);
    }

    // Decoded RGB chunk buffer for active spatial tiles + temporal overlap blend buffer
    size_t chunk_frames = static_cast<size_t>(chunk_latent_t * pt);
    b.decoded_chunk_rgb_bytes = align_up_bytes(
        2ULL * static_cast<size_t>(max_tile_batch) * chunk_frames *
        static_cast<size_t>(tile_pixel_h) * static_cast<size_t>(tile_pixel_w) *
        static_cast<size_t>(std::max(3, cfg_.out_channels)) * sizeof(float),
        256);

    b.blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;

    b.total_stage_d_bytes = b.decoder_weights_bytes +
                            b.encoder_weights_bytes +
                            b.tile_token_act_bytes +
                            b.attn_qkv_workspace_bytes +
                            b.ffn_workspace_bytes +
                            b.convrot_quant_scratch_bytes +
                            b.decoded_chunk_rgb_bytes +
                            b.blas_workspace_bytes +
                            audio_vae_reserve_bytes;
    b.vmm_aligned_bytes = align_up_bytes(b.total_stage_d_bytes, VmmPool::kDefaultGranularity);
    return b;
}

std::vector<float> VideoVAE::host_post_quant_weight_f32() const {
    if (!mmap_.has("post_quant_conv.weight")) return {};
    return read_tensor_as_f32(mmap_.at("post_quant_conv.weight"));
}

std::vector<float> VideoVAE::host_post_quant_bias_f32() const {
    if (!mmap_.has("post_quant_conv.bias")) return {};
    return read_tensor_as_f32(mmap_.at("post_quant_conv.bias"));
}

std::vector<float> VideoVAE::host_register_tokens_f32() const {
    if (!mmap_.has("decoder.register_tokens")) return {};
    return read_tensor_as_f32(mmap_.at("decoder.register_tokens"));
}

// --- Pure CPU Reference Math & Layout Utilities ---

void cpu_denormalize_latents_ncthw(
    const float* z_norm,
    const float* latents_mean,
    const float* latents_std,
    float* z_out,
    int32_t batch, int32_t channels, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t c = 0; c < channels; ++c) {
            float m = latents_mean[c];
            float s = latents_std[c];
            const float* src = z_norm + (static_cast<int64_t>(b) * channels + c) * thw;
            float* dst = z_out + (static_cast<int64_t>(b) * channels + c) * thw;
            for (int64_t i = 0; i < thw; ++i) {
                dst[i] = src[i] * s + m;
            }
        }
    }
}

void cpu_post_quant_conv_to_tokens(
    const float* z_ncthw,
    const float* conv_w_f32,
    const float* conv_b_f32,
    float* tokens_out,
    int32_t batch, int32_t c_in, int32_t c_out, int32_t t, int32_t h, int32_t w)
{
    int64_t thw = static_cast<int64_t>(t) * h * w;
    for (int32_t b = 0; b < batch; ++b) {
        const float* b_src = z_ncthw + static_cast<int64_t>(b) * c_in * thw;
        float* b_dst = tokens_out + static_cast<int64_t>(b) * thw * c_out;
        for (int64_t sp = 0; sp < thw; ++sp) {
            float* row_out = b_dst + sp * c_out;
            for (int32_t co = 0; co < c_out; ++co) {
                double acc = conv_b_f32 ? static_cast<double>(conv_b_f32[co]) : 0.0;
                const float* w_row = conv_w_f32 + static_cast<int64_t>(co) * c_in;
                for (int32_t ci = 0; ci < c_in; ++ci) {
                    acc += static_cast<double>(b_src[static_cast<int64_t>(ci) * thw + sp]) *
                           static_cast<double>(w_row[ci]);
                }
                row_out[co] = static_cast<float>(acc);
            }
        }
    }
}

void cpu_assemble_vit3d_tokens(
    const float* patch_embeds,
    const float* register_tokens,
    float* seq_out,
    int32_t batch, int32_t num_patches, int32_t num_reg, int32_t dim)
{
    int32_t seq_len = num_patches + num_reg + 1;
    for (int32_t b = 0; b < batch; ++b) {
        float* dst = seq_out + static_cast<int64_t>(b) * seq_len * dim;
        const float* src_p = patch_embeds + static_cast<int64_t>(b) * num_patches * dim;
        std::memcpy(dst, src_p, static_cast<size_t>(num_patches) * dim * sizeof(float));
        if (num_reg > 0 && register_tokens != nullptr) {
            std::memcpy(dst + static_cast<int64_t>(num_patches) * dim,
                        register_tokens,
                        static_cast<size_t>(num_reg) * dim * sizeof(float));
        }
        std::memset(dst + static_cast<int64_t>(num_patches + num_reg) * dim,
                    0,
                    static_cast<size_t>(dim) * sizeof(float));
    }
}

void cpu_build_vit3d_rope_cos_sin(
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t num_suffix,
    int32_t rot_dim,
    float rotary_base,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin)
{
    constexpr int32_t kNDim = 3;
    int32_t half_rot = rot_dim / 2;
    int32_t freqs_per_axis = rot_dim / (2 * kNDim); // 48 / 6 = 8
    int32_t num_patches = latent_t * latent_h * latent_w;
    int32_t seq_len = num_patches + num_suffix;

    out_cos.assign(static_cast<size_t>(seq_len) * half_rot, 1.0f);
    out_sin.assign(static_cast<size_t>(seq_len) * half_rot, 0.0f);

    std::vector<float> inv_freq(static_cast<size_t>(freqs_per_axis));
    for (int32_t f = 0; f < freqs_per_axis; ++f) {
        float exponent = static_cast<float>(2 * kNDim * f) / static_cast<float>(rot_dim);
        inv_freq[static_cast<size_t>(f)] = 1.0f / std::pow(rotary_base, exponent);
    }

    const float two_pi = 2.0f * std::numbers::pi_v<float>;
    for (int32_t ti = 0; ti < latent_t; ++ti) {
        float ct = 2.0f * ((static_cast<float>(ti) + 0.5f) / static_cast<float>(latent_t)) - 1.0f;
        for (int32_t hi = 0; hi < latent_h; ++hi) {
            float ch = 2.0f * ((static_cast<float>(hi) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
            for (int32_t wi = 0; wi < latent_w; ++wi) {
                float cw = 2.0f * ((static_cast<float>(wi) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
                int32_t s = (ti * latent_h + hi) * latent_w + wi;
                float coords[3] = {ct, ch, cw};
                for (int32_t ax = 0; ax < kNDim; ++ax) {
                    for (int32_t f = 0; f < freqs_per_axis; ++f) {
                        float angle = two_pi * coords[ax] * inv_freq[static_cast<size_t>(f)];
                        int32_t idx = ax * freqs_per_axis + f;
                        out_cos[static_cast<size_t>(s) * half_rot + idx] = std::cos(angle);
                        out_sin[static_cast<size_t>(s) * half_rot + idx] = std::sin(angle);
                    }
                }
            }
        }
    }
    // Suffix rows [num_patches .. seq_len) have coords (0, 0, 0) -> angle = 0 -> cos = 1, sin = 0 (already initialized).
}

void cpu_unpatchify_to_thwc(
    const float* patch_tokens,
    float* out_bthwc,
    int32_t batch,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t out_channels,
    int32_t patch_size_t,
    int32_t patch_size,
    bool finalize_imagenet_rgb)
{
    int32_t out_t = latent_t * patch_size_t;
    int32_t out_h = latent_h * patch_size;
    int32_t out_w = latent_w * patch_size;
    int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    int64_t num_patches = static_cast<int64_t>(latent_t) * latent_h * latent_w;

    for (int32_t b = 0; b < batch; ++b) {
        const float* b_tok = patch_tokens + static_cast<int64_t>(b) * num_patches * patch_dim;
        float* b_out = out_bthwc + static_cast<int64_t>(b) * out_t * out_h * out_w * out_channels;
        for (int32_t lt = 0; lt < latent_t; ++lt) {
            for (int32_t lh = 0; lh < latent_h; ++lh) {
                for (int32_t lw = 0; lw < latent_w; ++lw) {
                    int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
                    const float* tok = b_tok + pidx * patch_dim;
                    // tok layout from vae.py unpatchify: [out_channels, patch_size_t, patch_size, patch_size]
                    for (int32_t c = 0; c < out_channels; ++c) {
                        float std_c = (finalize_imagenet_rgb && c < 3) ? kImagenetStd[static_cast<size_t>(c)] : 1.0f;
                        float mean_c = (finalize_imagenet_rgb && c < 3) ? kImagenetMean[static_cast<size_t>(c)] : 0.0f;
                        for (int32_t dt = 0; dt < patch_size_t; ++dt) {
                            int32_t ft = lt * patch_size_t + dt;
                            for (int32_t dh = 0; dh < patch_size; ++dh) {
                                int32_t fh = lh * patch_size + dh;
                                for (int32_t dw = 0; dw < patch_size; ++dw) {
                                    int32_t fw = lw * patch_size + dw;
                                    int32_t sub = (((c * patch_size_t + dt) * patch_size + dh) * patch_size) + dw;
                                    float v = tok[sub];
                                    if (finalize_imagenet_rgb) {
                                        v = std::clamp(v * std_c + mean_c, 0.0f, 1.0f);
                                    }
                                    int64_t out_idx = (((static_cast<int64_t>(ft) * out_h + fh) * out_w + fw) * out_channels) + c;
                                    b_out[out_idx] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void cpu_patchify_from_thwc(
    const float* in_bthwc,
    float* patch_tokens,
    int32_t batch,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    int32_t channels,
    int32_t patch_size_t,
    int32_t patch_size)
{
    int32_t in_t = latent_t * patch_size_t;
    int32_t in_h = latent_h * patch_size;
    int32_t in_w = latent_w * patch_size;
    int32_t patch_dim = channels * patch_size_t * patch_size * patch_size;
    int64_t num_patches = static_cast<int64_t>(latent_t) * latent_h * latent_w;

    for (int32_t b = 0; b < batch; ++b) {
        const float* b_in = in_bthwc + static_cast<int64_t>(b) * in_t * in_h * in_w * channels;
        float* b_tok = patch_tokens + static_cast<int64_t>(b) * num_patches * patch_dim;
        for (int32_t lt = 0; lt < latent_t; ++lt) {
            for (int32_t lh = 0; lh < latent_h; ++lh) {
                for (int32_t lw = 0; lw < latent_w; ++lw) {
                    int64_t pidx = (static_cast<int64_t>(lt) * latent_h + lh) * latent_w + lw;
                    float* tok = b_tok + pidx * patch_dim;
                    for (int32_t c = 0; c < channels; ++c) {
                        for (int32_t dt = 0; dt < patch_size_t; ++dt) {
                            int32_t ft = lt * patch_size_t + dt;
                            for (int32_t dh = 0; dh < patch_size; ++dh) {
                                int32_t fh = lh * patch_size + dh;
                                for (int32_t dw = 0; dw < patch_size; ++dw) {
                                    int32_t fw = lw * patch_size + dw;
                                    int32_t sub = (((c * patch_size_t + dt) * patch_size + dh) * patch_size) + dw;
                                    int64_t in_idx = (((static_cast<int64_t>(ft) * in_h + fh) * in_w + fw) * channels) + c;
                                    tok[sub] = b_in[in_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int32_t compute_decoded_frame_count(
    int32_t latent_t,
    int32_t vae_ratio_t,
    int32_t clip_length,
    int32_t token_drop,
    bool noncausal)
{
    if (latent_t <= 0) return 0;
    if (noncausal) {
        constexpr int32_t kBlock = 5;
        constexpr int32_t kFramesToTrim = 3;
        return latent_t * vae_ratio_t - kFramesToTrim * ceil_div_i32(latent_t, kBlock);
    }
    if (latent_t == 1) {
        return 1;
    }

    const int32_t frame_pre_padding = py_mod_pos(-clip_length, vae_ratio_t);
    const int32_t tokens_chunk_size = ceil_div_i32(clip_length, vae_ratio_t);
    const int32_t token_overlap = py_mod_pos(-token_drop, tokens_chunk_size);

    int32_t pseudo_total_tokens = latent_t + token_drop;
    int32_t pad_tokens = py_mod_pos(-pseudo_total_tokens, tokens_chunk_size);
    pseudo_total_tokens += pad_tokens;
    int32_t num_chunks = pseudo_total_tokens / tokens_chunk_size - (token_drop > 0 ? 1 : 0);
    if (num_chunks < 1) {
        pad_tokens += tokens_chunk_size;
        num_chunks += 1;
    }

    const int32_t z_len = latent_t + pad_tokens;
    const int32_t chunk_dec = tokens_chunk_size * vae_ratio_t;
    const int32_t split_count = (token_drop > 0 ? 1 : 0) + 1;
    int32_t total_frames = 0;
    int32_t final_overlap_frames = 0;

    for (int32_t i = 0; i < num_chunks; ++i) {
        int32_t t_start_idx = i * tokens_chunk_size;
        int32_t t_end_idx = t_start_idx + tokens_chunk_size + token_overlap;
        int32_t clip_token_len = std::max(0, std::min(t_end_idx, z_len) - std::min(t_start_idx, z_len));
        int32_t clip_frame_len = clip_token_len * vae_ratio_t;

        for (int32_t j = 0; j < split_count; ++j) {
            int32_t f_start_idx = j * chunk_dec;
            int32_t f_end_idx = std::min(f_start_idx + chunk_dec, clip_frame_len);
            int32_t chunk_frames = std::max(0, f_end_idx - f_start_idx - frame_pre_padding);
            if (j == 0) {
                total_frames += chunk_frames;
            } else {
                final_overlap_frames = chunk_frames;
            }
        }
    }
    total_frames += final_overlap_frames;

    int32_t pad_frames = 0;
    if (pad_tokens > 0) {
        int32_t intra_tail = clip_length % vae_ratio_t;
        if (intra_tail == 0) {
            pad_frames = pad_tokens * vae_ratio_t;
        } else {
            int32_t z_before_pad = z_len - pad_tokens;
            for (int32_t k = 0; k < pad_tokens; ++k) {
                pad_frames += (((z_before_pad + k) % tokens_chunk_size) == 0) ? intra_tail : vae_ratio_t;
            }
        }
    }
    return total_frames - pad_frames;
}

SpatialTilePlan plan_spatial_tiles(int32_t pixel_len, int32_t tile_size, int32_t min_overlap, int32_t vae_ratio) {
    SpatialTilePlan plan;
    if (pixel_len <= 0) return plan;
    if (tile_size >= pixel_len) {
        plan.starts = {0};
        plan.lengths = {pixel_len};
        return plan;
    }
    int32_t n = ceil_div_i32(pixel_len, tile_size);
    int32_t remaining = 0;
    while (true) {
        plan.overlaps.assign(static_cast<size_t>(n - 1), min_overlap);
        int32_t sum_ov = (n - 1) * min_overlap;
        remaining = tile_size * n - sum_ov - pixel_len;
        if (remaining < 0) {
            ++n;
        } else {
            break;
        }
    }
    int32_t rem_units = remaining / vae_ratio;
    for (int32_t i = 0; i < rem_units; ++i) {
        plan.overlaps[static_cast<size_t>(i % (n - 1))] += vae_ratio;
    }
    plan.starts.resize(static_cast<size_t>(n));
    plan.starts[0] = 0;
    for (int32_t i = 0; i < n - 1; ++i) {
        plan.starts[static_cast<size_t>(i + 1)] =
            plan.starts[static_cast<size_t>(i)] + tile_size - plan.overlaps[static_cast<size_t>(i)];
    }
    plan.lengths.assign(static_cast<size_t>(n), tile_size);
    return plan;
}

} // namespace r9700::video_vae
