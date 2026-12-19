#include "models/h3/h3_full_modes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <set>

namespace r9700::models::h3 {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

std::string lower_str(std::string_view sv) {
    std::string s;
    s.reserve(sv.size());
    for (char c : sv) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return s;
}

std::string strip_pfx(std::string_view k) {
    for (std::string_view p : {"model.diffusion_model.", "diffusion_model.", "transformer.", "model."}) {
        if (k.size() > p.size() && k.substr(0, p.size()) == p) return std::string(k.substr(p.size()));
    }
    return std::string(k);
}

bool parse_idx(std::string_view s, std::string_view pfx, int32_t& idx, std::string_view* rest = nullptr) {
    if (s.size() <= pfx.size() || s.substr(0, pfx.size()) != pfx) return false;
    size_t i = pfx.size();
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    int32_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) v = v * 10 + (s[i++] - '0');
    if (i >= s.size() || s[i] != '.') return false;
    idx = v;
    if (rest != nullptr) *rest = s.substr(i + 1);
    return true;
}

bool js_num(const std::string& js, std::string_view key, double& out) {
    std::string pat = "\"" + std::string(key) + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos || (p = js.find(':', p + pat.size())) == std::string::npos) return false;
    ++p;
    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
    char* ep = nullptr;
    double v = std::strtod(js.c_str() + p, &ep);
    if (ep == js.c_str() + p) return false;
    out = v;
    return true;
}

bool js_bool(const std::string& js, std::string_view key, bool& out) {
    std::string pat = "\"" + std::string(key) + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos || (p = js.find(':', p + pat.size())) == std::string::npos) return false;
    ++p;
    while (p < js.size() && (std::isspace(static_cast<unsigned char>(js[p])) || js[p] == '"')) ++p;
    if (js.compare(p, 4, "true") == 0) { out = true; return true; }
    if (js.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool parse_num_list(std::string_view raw, std::vector<double>& out) {
    size_t b = raw.find('['), e = raw.find(']', b == std::string_view::npos ? 0 : b + 1);
    if (b == std::string_view::npos || e == std::string_view::npos) return false;
    out.clear();
    std::string sub(raw.substr(b + 1, e - b - 1));
    const char* cur = sub.c_str();
    const char* lim = cur + sub.size();
    while (cur < lim) {
        while (cur < lim && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= lim) break;
        char* ep = nullptr;
        double v = std::strtod(cur, &ep);
        if (ep == cur) break;
        out.push_back(v);
        cur = ep;
    }
    return !out.empty();
}

bool js_arr(const std::string& js, std::string_view key, std::vector<double>& out) {
    std::string pat = "\"" + std::string(key) + "\"";
    size_t p = js.find(pat);
    return p != std::string::npos && parse_num_list(std::string_view(js).substr(p + pat.size()), out);
}

void read_convrot(const SafetensorsMmap& st, const std::string& k, bool& cr, int32_t& grp) {
    if (!st.has(k) || st.at(k).dtype != DType::U8) return;
    std::string js = st.read_utf8_tensor(k);
    bool b = false;
    if ((js_bool(js, "convrot", b) && b) || js.find("convrot") != std::string::npos) cr = true;
    double g = 0.0;
    if (js_num(js, "convrot_groupsize", g) || js_num(js, "group_size", g)) grp = static_cast<int32_t>(g);
}

} // namespace

bool contains_forbidden_quant_token(std::string_view text, std::string* out_matched_token) {
    const std::string low = lower_str(text);
    static constexpr std::string_view kBad[] = {
        "int4", "uint4", "w4a8", "w4a4", "w4a16", "awq", "gptq", "nf4", "nvfp4", "mxfp4", "fp4", "q4_0", "q4_k"
    };
    for (std::string_view t : kBad) {
        if (low.find(t) != std::string::npos) {
            if (out_matched_token != nullptr) *out_matched_token = std::string(t);
            return true;
        }
    }
    return false;
}

bool validate_lossless_quant_safetensors(const SafetensorsMmap& st, std::string_view source_path, std::string* err) {
    std::string tok;
    if (contains_forbidden_quant_token(source_path, &tok)) {
        set_err(err, "forbidden sub-8bit quant token '" + tok + "' in path"); return false;
    }
    for (const auto& [mk, mv] : st.metadata()) {
        if (contains_forbidden_quant_token(mk, &tok) || contains_forbidden_quant_token(mv, &tok)) {
            set_err(err, "forbidden sub-8bit metadata '" + tok + "'"); return false;
        }
    }
    for (const auto& k : st.keys()) {
        if (contains_forbidden_quant_token(k, &tok) || k.find(".qweight") != std::string::npos || k.find(".qzeros") != std::string::npos) {
            set_err(err, "forbidden sub-8bit tensor key '" + k + "'"); return false;
        }
        const auto& e = st.at(k);
        if (e.dtype == DType::U8 && k.find("quant") != std::string::npos && contains_forbidden_quant_token(st.read_utf8_tensor(k), &tok)) {
            set_err(err, "forbidden sub-8bit comfy_quant '" + tok + "' in " + k); return false;
        }
    }
    return true;
}

const char* to_string(H3DitVariantKind kind) {
    static constexpr const char* kN[] = {"ref2va", "fl2va", "h3_image", "generic_av"};
    uint8_t i = static_cast<uint8_t>(kind);
    return i < 4 ? kN[i] : "generic_av";
}

bool probe_h3_dit_variant(const std::string& safetensors_path, H3DitVariantInfo& out, std::string* err) {
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err) || !validate_lossless_quant_safetensors(st, safetensors_path, err)) return false;
    out = H3DitVariantInfo{};
    out.num_tensors = static_cast<int32_t>(st.keys().size());
    out.variant_tag = std::filesystem::path(safetensors_path).stem().string();
    int32_t max_blk = -1, max_ref = -1, attn_inner = 0;
    for (const auto& rk : st.keys()) {
        const auto& e = st.at(rk);
        if (e.dtype == DType::I8) out.is_int8_quantized = true;
        std::string k = strip_pfx(rk);
        if (k.find("audio") != std::string::npos) out.has_audio_stream = true;
        if (k == "adaln_t_table" && e.shape.size() == 2) {
            out.adaln_is_pruned = true;
            out.adaln_curve_grid = static_cast<int32_t>(e.shape[0]);
            out.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
        }
        int32_t idx = -1; std::string_view rest;
        if (parse_idx(k, "blocks.", idx, &rest)) {
            max_blk = std::max(max_blk, idx);
            if (idx == 0) {
                if ((rest == "mlp.fc2.weight" || rest == "ffn.fc2.weight") && e.shape.size() == 2) {
                    out.hidden_size = static_cast<int32_t>(e.shape[0]); out.ffn_hidden_size = static_cast<int32_t>(e.shape[1]);
                } else if (rest == "attn.out_proj.weight" && e.shape.size() == 2) {
                    attn_inner = static_cast<int32_t>(e.shape[1]);
                    if (out.hidden_size == 0) out.hidden_size = static_cast<int32_t>(e.shape[0]);
                } else if (rest == "attn.qkv_proj.weight" && e.shape.size() == 2 && attn_inner == 0) {
                    attn_inner = static_cast<int32_t>(e.shape[0] / 3);
                } else if ((rest == "attn.q_norm.weight" || rest == "attn.norm_q.weight") && e.shape.size() == 1) {
                    out.attention_head_dim = static_cast<int32_t>(e.shape[0]);
                } else if ((rest == "adaln_proj.linear.weight" || rest == "adaln_proj.weight") && e.shape.size() == 2) {
                    out.adaln_out_features = static_cast<int32_t>(e.shape[0]);
                    out.adaln_in_dim = static_cast<int32_t>(e.shape[1]);
                    if (out.adaln_in_dim <= 64) out.adaln_is_pruned = true;
                } else if (rest.find("adaln_curves") != std::string_view::npos && e.shape.size() >= 2) {
                    out.adaln_is_pruned = true;
                    out.adaln_curve_grid = static_cast<int32_t>(e.shape.size() == 3 ? e.shape[1] : e.shape[0]);
                    out.adaln_out_features = static_cast<int32_t>(e.shape.back());
                } else if (rest.find(".comfy_quant") != std::string_view::npos) {
                    if (rest.find("adaln_proj") != std::string_view::npos) read_convrot(st, rk, out.is_convrot, out.adaln_convrot_group);
                    else if (out.attn_mlp_convrot_group == 0) read_convrot(st, rk, out.is_convrot, out.attn_mlp_convrot_group);
                }
            }
        }
        if (parse_idx(k, "token_refiner.blocks.", idx) || parse_idx(k, "txt_in.individual_token_refiner.blocks.", idx)) max_ref = std::max(max_ref, idx);
        if ((k == "condition_proj.weight" || k == "text_proj.weight" || k == "txt_in.input_embedder.weight") && e.shape.size() == 2) out.text_dim = static_cast<int32_t>(e.shape[1]);
        if ((k == "video_patch_proj.weight" || k == "patch_embed.proj.weight" || k == "patch_embed.weight" || k == "img_in.weight") && e.shape.size() >= 2) {
            if (e.shape.size() == 5) {
                out.latents_dim = static_cast<int32_t>(e.shape[1]);
                out.patch_size = {static_cast<int32_t>(e.shape[2]), static_cast<int32_t>(e.shape[3]), static_cast<int32_t>(e.shape[4])};
                out.video_patch_dim = out.latents_dim * out.patch_size[0] * out.patch_size[1] * out.patch_size[2];
            } else {
                out.video_patch_dim = static_cast<int32_t>(e.shape[1]);
                if (out.latents_dim == 0) out.latents_dim = out.video_patch_dim / 4;
            }
        }
        if ((k == "audio_patch_proj.weight" || k == "audio_proj_in.weight" || k == "audio_in.weight") && e.shape.size() == 2) out.audio_latents_dim = static_cast<int32_t>(e.shape[1]);
        if ((k == "time_embedder.proj_in.weight" || k == "time_embed.0.weight") && e.shape.size() == 2) {
            out.time_embed_hidden_size = static_cast<int32_t>(e.shape[0]); out.timestep_input_dim = static_cast<int32_t>(e.shape[1]);
        }
        if ((k == "time_embedder.proj_out.weight" || k == "time_embed.2.weight") && e.shape.size() == 2) out.time_embed_dim = static_cast<int32_t>(e.shape[0]);
        if ((k == "final_layer.adaln_proj.linear.weight" || k == "final_adaln.weight") && e.shape.size() == 2) out.final_adaln_out_features = static_cast<int32_t>(e.shape[0]);
        if (k.find("rope") != std::string::npos && k.find("inv_freq") != std::string::npos && e.shape.size() == 1) out.rope_inv_freq_len = static_cast<int32_t>(e.shape[0]);
    }
    out.num_layers = max_blk + 1;
    out.token_refiner_num_layers = max_ref >= 0 ? (max_ref + 1) : 0;
    if (auto mit = st.metadata().find("config"); mit != st.metadata().end()) {
        const std::string& c = mit->second; double v = 0.0;
        if (js_num(c, "num_attention_heads", v) || js_num(c, "num_heads", v)) out.num_attention_heads = static_cast<int32_t>(v);
        if (out.latents_dim == 0 && js_num(c, "latents_dim", v)) out.latents_dim = static_cast<int32_t>(v);
        if (js_num(c, "pdd_steps", v)) out.pdd_steps = static_cast<int32_t>(v);
        js_bool(c, "gate_compress", out.gate_compress);
        js_arr(c, "pdd_sigmas", out.pdd_sigmas);
        std::vector<double> ps;
        if (js_arr(c, "patch_size", ps) && ps.size() == 3) out.patch_size = {static_cast<int32_t>(ps[0]), static_cast<int32_t>(ps[1]), static_cast<int32_t>(ps[2])};
    }
    if (out.attention_head_dim > 0 && out.num_attention_heads == 0) out.num_attention_heads = (attn_inner > 0 ? attn_inner : out.hidden_size) / out.attention_head_dim;
    if (out.num_attention_heads > 0 && out.attention_head_dim == 0) out.attention_head_dim = (attn_inner > 0 ? attn_inner : out.hidden_size) / out.num_attention_heads;
    out.rot_dim = out.rope_inv_freq_len > 0 ? out.rope_inv_freq_len * 6 : (out.attention_head_dim / 6) * 6;
    if (out.num_layers <= 0 || out.hidden_size <= 0 || out.num_attention_heads <= 0) { set_err(err, "failed to probe DiT dims"); return false; }
    std::string lt = lower_str(out.variant_tag);
    if (!out.has_audio_stream || lt.find("image") != std::string::npos) { out.kind = H3DitVariantKind::H3Image; out.supported_modes = {H3GenerationMode::H3Image}; }
    else if (lt.find("fl2va") != std::string::npos || lt.find("fl2v") != std::string::npos) { out.kind = H3DitVariantKind::FL2VA; out.supported_modes = {H3GenerationMode::T2VA, H3GenerationMode::FL2VA}; }
    else if (lt.find("ref2va") != std::string::npos || lt.find("ref2v") != std::string::npos) { out.kind = H3DitVariantKind::Ref2VA; out.supported_modes = {H3GenerationMode::T2VA, H3GenerationMode::Ref2VA, H3GenerationMode::FL2VA}; }
    else { out.kind = H3DitVariantKind::GenericAV; out.supported_modes = {H3GenerationMode::T2VA, H3GenerationMode::FL2VA, H3GenerationMode::Ref2VA}; }
    return true;
}

bool probe_h3_fun_controlnet(const std::string& safetensors_path, H3FunControlNetSchema& out, std::string* err) {
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err) || !validate_lossless_quant_safetensors(st, safetensors_path, err)) return false;
    out = H3FunControlNetSchema{}; out.num_tensors = static_cast<int32_t>(st.keys().size());
    std::set<int32_t> blks, afters; int32_t attn_inner = 0; bool dt_set = false;
    for (const auto& rk : st.keys()) {
        const auto& e = st.at(rk); std::string k = strip_pfx(rk);
        int32_t idx = -1; std::string_view rest;
        if (parse_idx(k, "control_blocks.", idx, &rest) || parse_idx(k, "blocks.", idx, &rest)) {
            blks.insert(idx);
            if (!dt_set && (e.dtype == DType::BF16 || e.dtype == DType::F16 || e.dtype == DType::I8 || e.dtype == DType::F32)) { out.weight_dtype = e.dtype; dt_set = true; }
            if (idx == *blks.begin() && rest.find("before_proj") != std::string_view::npos) out.first_block_has_before_proj = true;
            if (rest.find("after_proj") != std::string_view::npos) afters.insert(idx);
            if ((rest == "mlp.fc2.weight" || rest == "ffn.fc2.weight") && e.shape.size() == 2) { out.hidden_size = static_cast<int32_t>(e.shape[0]); out.ffn_hidden_size = static_cast<int32_t>(e.shape[1]); }
            else if (rest == "attn.out_proj.weight" && e.shape.size() == 2) attn_inner = static_cast<int32_t>(e.shape[1]);
            else if ((rest == "attn.q_norm.weight" || rest == "attn.norm_q.weight") && e.shape.size() == 1) out.attention_head_dim = static_cast<int32_t>(e.shape[0]);
            else if ((rest == "adaln_proj.linear.weight" || rest == "adaln_proj.weight") && e.shape.size() == 2) { out.adaln_out_features = static_cast<int32_t>(e.shape[0]); out.time_embed_dim = static_cast<int32_t>(e.shape[1]); }
            else if (rest.find("adaln_curves") != std::string_view::npos && !e.shape.empty()) { out.use_adaln_curves = true; out.adaln_out_features = static_cast<int32_t>(e.shape.back()); }
        }
        if ((k.find("control_proj_in") != std::string::npos || k.find("control_img_in") != std::string::npos) && k.find("weight") != std::string::npos && e.shape.size() >= 2) {
            out.has_control_proj_in = true;
            int64_t cin = 1; for (size_t d = 1; d < e.shape.size(); ++d) cin *= e.shape[d];
            out.control_in_dim = static_cast<int32_t>(cin);
            if (out.patch_dim == 0) out.patch_dim = out.control_in_dim / 2;
        }
    }
    out.num_control_blocks = static_cast<int32_t>(blks.size());
    if (out.num_control_blocks <= 0 || out.hidden_size <= 0) { set_err(err, "invalid Fun-ControlNet"); return false; }
    if (out.attention_head_dim > 0) out.num_attention_heads = (attn_inner > 0 ? attn_inner : out.hidden_size) / out.attention_head_dim;
    out.all_blocks_have_after_proj = static_cast<int32_t>(afters.size()) >= out.num_control_blocks;
    for (const auto& [mk, mv] : st.metadata()) {
        if (mk == "converted_from") out.converted_from = mv;
        if (mk == "inpaint_masked_pixel_mode" && mv.find("post_norm") != std::string::npos) out.inpaint_post_norm = true;
        if (mk == "fc1_swiglu_swapped" && mv == "true") out.fc1_swiglu_swapped = true;
        std::vector<double> il;
        if ((mk == "control_blocks_places" || mk == "injection_layers") && parse_num_list(mv, il)) {
            out.injection_layers.clear(); for (double v : il) out.injection_layers.push_back(static_cast<int32_t>(v));
        } else if (js_arr(mv, "injection_layers", il) || js_arr(mv, "control_blocks_places", il)) {
            out.injection_layers.clear(); for (double v : il) out.injection_layers.push_back(static_cast<int32_t>(v));
        }
    }
    if (out.injection_layers.empty()) {
        if (*blks.rbegin() >= out.num_control_blocks) out.injection_layers.assign(blks.begin(), blks.end());
        else { int32_t stp = std::max(1, 50 / out.num_control_blocks); for (int32_t i = 0; i < out.num_control_blocks; ++i) out.injection_layers.push_back(i * stp); }
    }
    out.contains_layers_0_10_20_30_40 = true;
    for (int32_t r : {0, 10, 20, 30, 40}) if (std::find(out.injection_layers.begin(), out.injection_layers.end(), r) == out.injection_layers.end()) out.contains_layers_0_10_20_30_40 = false;
    return true;
}

bool probe_h3_image_vae(const std::string& safetensors_path, H3ImageVaeSchema& out, std::string* err) {
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err) || !validate_lossless_quant_safetensors(st, safetensors_path, err)) return false;
    out = H3ImageVaeSchema{}; out.num_tensors = static_cast<int32_t>(st.keys().size());
    int32_t max_dec = -1; bool dt_set = false;
    for (const auto& k : st.keys()) {
        const auto& e = st.at(k);
        if (!dt_set && (e.dtype == DType::F16 || e.dtype == DType::BF16 || e.dtype == DType::F32 || e.dtype == DType::I8)) { out.weight_dtype = e.dtype; dt_set = true; }
        if (k.rfind("encoder.", 0) == 0) {
            out.has_encoder = true;
            if (k == "encoder.conv_in.weight" && e.shape.size() >= 2) { out.encoder_base_channels = static_cast<int32_t>(e.shape[0]); out.in_image_channels = static_cast<int32_t>(e.shape[1]); }
        }
        if (k.rfind("decoder.", 0) == 0) {
            out.has_decoder = true; int32_t idx = -1; std::string_view rest;
            if (parse_idx(k, "decoder.transformer_blocks.", idx, &rest) || parse_idx(k, "decoder.layers.", idx, &rest) || parse_idx(k, "decoder.blocks.", idx, &rest)) {
                max_dec = std::max(max_dec, idx);
                if (idx == 0 && (rest == "ff.w2.weight" || rest == "mlp.fc2.weight") && e.shape.size() == 2) { out.decoder_dim = static_cast<int32_t>(e.shape[0]); out.decoder_ffn_dim = static_cast<int32_t>(e.shape[1]); }
            }
            if (k == "decoder.proj_out.weight" && e.shape.size() >= 2) { out.decoder_proj_out_dim = static_cast<int32_t>(e.shape[0]); if (out.decoder_dim == 0) out.decoder_dim = static_cast<int32_t>(e.shape[1]); }
        }
        if (k == "quant_conv.weight" && e.shape.size() >= 2) { out.has_quant_conv = true; out.quant_conv_channels = static_cast<int32_t>(e.shape[0]); out.latent_channels = out.quant_conv_channels / 2; }
        if (k == "post_quant_conv.weight" && e.shape.size() >= 2) {
            out.has_post_quant_conv = true; out.post_quant_spatial_dims = static_cast<int32_t>(e.shape.size()) - 2;
            out.is_ph3_image_vae = (out.post_quant_spatial_dims == 3);
            if (out.latent_channels == 0) out.latent_channels = static_cast<int32_t>(e.shape[1]);
        }
        if (k.find("register_tokens") != std::string::npos) { out.has_register_tokens = true; for (int64_t d : e.shape) if (d > 1 && d < 64) out.num_register_tokens = static_cast<int32_t>(d); }
        if (k.find("mask_token") != std::string::npos) out.has_mask_token = true;
    }
    if (max_dec >= 0) out.decoder_num_layers = max_dec + 1;
    if (out.decoder_proj_out_dim > 0 && out.in_image_channels > 0) {
        int32_t area = out.decoder_proj_out_dim / out.in_image_channels, sc = static_cast<int32_t>(std::llround(std::sqrt(double(area))));
        if (sc * sc == area) out.spatial_compression = sc;
    }
    if (out.spatial_compression == 0 && (out.has_encoder || out.has_decoder)) out.spatial_compression = H3_SPATIAL_COMPRESSION;
    if (!out.has_encoder && !out.has_decoder) { set_err(err, "invalid Image VAE"); return false; }
    return true;
}

} // namespace r9700::models::h3
