#include "models/h3/h3_mode_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace r9700::models::h3 {

namespace {

void set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

bool has_forbidden_quant_substr(std::string_view raw, std::string* matched) {
    const std::string lower = to_lower_ascii(raw);
    static constexpr std::array<std::string_view, 14> kForbidden = {
        "int4", "uint4", "nf4", "fp4", "nvfp4", "mxfp4",
        "w4a8", "w4a4", "w4a16", "4bit", "4-bit", "awq", "gptq", "qweight"
    };
    for (std::string_view tok : kForbidden) {
        if (lower.find(tok) != std::string::npos) {
            if (matched != nullptr) {
                *matched = std::string(tok);
            }
            return true;
        }
    }
    return false;
}

float bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u32 = static_cast<uint32_t>(bits) << 16;
    float val = 0.0f;
    std::memcpy(&val, &u32, sizeof(float));
    return val;
}

uint16_t f32_to_bf16_bits_rne(float val) noexcept {
    uint32_t u32 = 0;
    std::memcpy(&u32, &val, sizeof(uint32_t));
    if ((u32 & 0x7f800000u) == 0x7f800000u && (u32 & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u32 >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u32 >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007fffu + lsb;
    return static_cast<uint16_t>((u32 + rounding_bias) >> 16);
}

float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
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
            mant &= 0x03ffu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

bool decode_safetensor_to_f32(
    const SafetensorEntry& entry,
    std::vector<float>& out,
    std::string* err) {
    size_t numel = 1;
    for (int64_t d : entry.shape) {
        if (d < 0) {
            set_err(err, "negative dimension in safetensor entry");
            return false;
        }
        numel *= static_cast<size_t>(d);
    }
    out.resize(numel);
    if (numel == 0) {
        return true;
    }
    if (entry.host_ptr == nullptr) {
        set_err(err, "null host_ptr in safetensor entry");
        return false;
    }
    if (entry.dtype == DType::F32) {
        if (entry.nbytes() < numel * sizeof(float)) {
            set_err(err, "truncated F32 tensor buffer");
            return false;
        }
        std::memcpy(out.data(), entry.host_ptr, numel * sizeof(float));
        return true;
    }
    if (entry.dtype == DType::BF16) {
        if (entry.nbytes() < numel * sizeof(uint16_t)) {
            set_err(err, "truncated BF16 tensor buffer");
            return false;
        }
        const auto* src = static_cast<const uint16_t*>(entry.host_ptr);
        for (size_t i = 0; i < numel; ++i) {
            out[i] = bf16_bits_to_f32(src[i]);
        }
        return true;
    }
    if (entry.dtype == DType::F16) {
        if (entry.nbytes() < numel * sizeof(uint16_t)) {
            set_err(err, "truncated F16 tensor buffer");
            return false;
        }
        const auto* src = static_cast<const uint16_t*>(entry.host_ptr);
        for (size_t i = 0; i < numel; ++i) {
            out[i] = fp16_bits_to_f32(src[i]);
        }
        return true;
    }
    set_err(err, "unsupported tensor dtype for lossless FP32 conversion (only F32/BF16/F16 allowed)");
    return false;
}

bool check_all_finite(const float* buf, size_t n, const char* label, std::string* err) {
    if (n > 0 && buf == nullptr) {
        set_err(err, std::string(label) + " buffer pointer is null");
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(buf[i])) {
            set_err(err, std::string(label) + " contains NaN or Inf at index " + std::to_string(i));
            return false;
        }
    }
    return true;
}

std::string normalize_module_prefix(std::string_view raw) {
    std::string s(raw);
    static constexpr std::array<std::string_view, 5> kPrefixes = {
        "diffusion_model.", "model.diffusion_model.", "transformer.", "dit.", "model."
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (std::string_view p : kPrefixes) {
            if (s.size() > p.size() && std::string_view(s).substr(0, p.size()) == p) {
                s.erase(0, p.size());
                changed = true;
                break;
            }
        }
    }
    if (s.rfind("lora_unet_", 0) == 0) {
        s.erase(0, 10);
    }
    return s;
}

bool parse_prefixed_index(std::string_view s, std::string_view prefix, int32_t& out_idx) {
    if (s.rfind(prefix, 0) != 0) {
        return false;
    }
    std::string_view rest = s.substr(prefix.size());
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    int32_t val = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (rest[i] < '0' || rest[i] > '9') {
            return false;
        }
        val = val * 10 + (rest[i] - '0');
    }
    out_idx = val;
    return true;
}

bool parse_main_block_index(std::string_view norm_key, int32_t& out_idx) {
    return parse_prefixed_index(norm_key, "blocks.", out_idx) ||
           parse_prefixed_index(norm_key, "double_blocks.", out_idx) ||
           parse_prefixed_index(norm_key, "layers.", out_idx);
}

} // namespace

// ============================================================================
// 1. Lossless DiT Variant & Dynamic Dimension Probe
// ============================================================================

const char* to_string(H3DitArchVariant variant) noexcept {
    switch (variant) {
        case H3DitArchVariant::T2VA_Ref2VA: return "T2VA/Ref2VA";
        case H3DitArchVariant::FL2VA:       return "FL2VA";
        case H3DitArchVariant::H3Image:     return "H3-Image";
        default:                            return "Unknown";
    }
}

bool validate_lossless_param_tag(std::string_view quant_or_dtype_tag, std::string* err) {
    std::string matched;
    if (has_forbidden_quant_substr(quant_or_dtype_tag, &matched)) {
        set_err(err, "lossless policy violation: forbidden low-bit quantization '" + matched +
                     "' in parameter '" + std::string(quant_or_dtype_tag) + "'");
        return false;
    }
    return true;
}

bool validate_lossless_quant_policy(const SafetensorsMmap& st, std::string* err) {
    std::string matched;
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden_quant_substr(mk, &matched) ||
            has_forbidden_quant_substr(mv, &matched)) {
            set_err(err, "lossless policy violation: safetensors metadata contains forbidden '" +
                         matched + "' (" + mk + ")");
            return false;
        }
    }

    const auto keys = st.keys();
    for (const std::string& k : keys) {
        if (has_forbidden_quant_substr(k, &matched)) {
            set_err(err, "lossless policy violation: forbidden INT4/AWQ/GPTQ tensor key '" + k +
                         "' (matched '" + matched + "')");
            return false;
        }
        const std::string lower_k = to_lower_ascii(k);
        if (lower_k.size() >= 6 && lower_k.substr(lower_k.size() - 6) == "qzeros") {
            set_err(err, "lossless policy violation: AWQ/GPTQ qzeros tensor detected: " + k);
            return false;
        }
        if (lower_k.size() >= 6 && lower_k.substr(lower_k.size() - 6) == ".g_idx") {
            set_err(err, "lossless policy violation: GPTQ g_idx tensor detected: " + k);
            return false;
        }
        const SafetensorEntry& e = st.at(k);
        if (lower_k.find("comfy_quant") != std::string::npos && e.dtype == DType::U8) {
            const std::string qjson = st.read_utf8_tensor(k);
            if (has_forbidden_quant_substr(qjson, &matched)) {
                set_err(err, "lossless policy violation: comfy_quant specifies forbidden '" +
                             matched + "' in " + k + ": " + qjson);
                return false;
            }
        }
        // Packed INT32 2D weight matrix check (AWQ/GPTQ packs 8x INT4 into I32)
        if (e.dtype == DType::I32 && e.shape.size() == 2 &&
            (lower_k.find("weight") != std::string::npos || lower_k.find("qdata") != std::string::npos)) {
            set_err(err, "lossless policy violation: packed I32 2D weight tensor (INT4/AWQ/GPTQ) rejected: " + k);
            return false;
        }
    }
    return true;
}

bool probe_h3_dit_entries(
    const SafetensorsMmap& st,
    H3DitProbeReport& out_report,
    std::string* err) {
    out_report = H3DitProbeReport{};
    if (!validate_lossless_quant_policy(st, err)) {
        return false;
    }

    const auto keys = st.keys();
    if (keys.empty()) {
        set_err(err, "safetensors file contains zero tensors");
        return false;
    }
    out_report.tensor_count = keys.size();

    int32_t max_block_idx = -1;
    int32_t max_refiner_idx = -1;
    int32_t probed_head_dim = 0;
    int32_t probed_hidden = 0;
    int32_t probed_qkv_out = 0;
    int32_t probed_attn_inner = 0;
    int32_t probed_fc1_out = 0;
    int32_t probed_fc2_in = 0;
    bool saw_audio_key = false;
    bool saw_fl2va_marker = false;
    bool saw_image_only_marker = false;

    for (const auto& [mk, mv] : st.metadata()) {
        const std::string lmv = to_lower_ascii(mv);
        const std::string lmk = to_lower_ascii(mk);
        if (lmv.find("fl2v") != std::string::npos || lmv.find("first_last") != std::string::npos ||
            lmk.find("fl2v") != std::string::npos) {
            saw_fl2va_marker = true;
        }
        if (lmv.find("h3_image") != std::string::npos || lmv.find("h3-image") != std::string::npos ||
            lmv.find("pdd_sigmas") != std::string::npos) {
            saw_image_only_marker = true;
        }
    }

    for (const std::string& raw_k : keys) {
        const SafetensorEntry& e = st.at(raw_k);
        const std::string k = normalize_module_prefix(raw_k);
        const std::string lk = to_lower_ascii(k);

        if (e.dtype == DType::I8) {
            out_report.has_int8_convrot = true;
        } else if (e.dtype == DType::BF16 || e.dtype == DType::F16 || e.dtype == DType::F32) {
            out_report.is_bf16_or_fp16_or_fp32 = true;
            if (out_report.primary_dtype.empty()) {
                out_report.primary_dtype = (e.dtype == DType::BF16) ? "bf16" :
                                           (e.dtype == DType::F16)  ? "fp16" : "fp32";
            }
        }

        if (lk == "adaln_t_table") {
            out_report.adaln_is_pruned = true;
        }

        int32_t bidx = -1;
        if (parse_main_block_index(k, bidx)) {
            max_block_idx = std::max(max_block_idx, bidx);
        }
        int32_t ridx = -1;
        if (parse_prefixed_index(k, "token_refiner.blocks.", ridx)) {
            max_refiner_idx = std::max(max_refiner_idx, ridx);
        }

        if (lk.find("audio") != std::string::npos) {
            saw_audio_key = true;
        }
        if (lk.find("fl2v") != std::string::npos ||
            lk.find("first_last") != std::string::npos ||
            lk.find("guide_embed") != std::string::npos ||
            lk.find("cond_patch_embed") != std::string::npos ||
            lk.find("keyframe_embed") != std::string::npos) {
            saw_fl2va_marker = true;
        }

        // Probe head_dim from QK norm weight [head_dim]
        if (probed_head_dim == 0 && e.shape.size() == 1 && e.shape[0] >= 32 && e.shape[0] <= 512) {
            if (lk.find("norm_q.weight") != std::string::npos ||
                lk.find("q_norm.weight") != std::string::npos ||
                lk.find("k_norm.weight") != std::string::npos) {
                probed_head_dim = static_cast<int32_t>(e.shape[0]);
            }
        }

        // Probe main block 0 linear dimensions (excluding token_refiner.blocks.0)
        const bool is_main_b0 =
            (lk.rfind("blocks.0.", 0) == 0) ||
            (lk.rfind("layers.0.", 0) == 0) ||
            (lk.rfind("double_blocks.0.", 0) == 0);
        if (is_main_b0 && e.shape.size() == 2) {
            const bool is_w = (lk.size() > 7 && lk.rfind(".weight") == lk.size() - 7) ||
                              (lk.size() > 6 && lk.rfind(".qdata") == lk.size() - 6);
            if (is_w) {
                const int32_t d0 = static_cast<int32_t>(e.shape[0]);
                const int32_t d1 = static_cast<int32_t>(e.shape[1]);
                if (lk.find("adaln_proj") != std::string::npos && d1 <= 32) {
                    out_report.adaln_is_pruned = true;
                } else if (lk.find("qkv") != std::string::npos) {
                    probed_qkv_out = d0;
                    probed_hidden = d1;
                } else if ((lk.find("out_proj") != std::string::npos ||
                            lk.find("o_proj") != std::string::npos ||
                            lk.find("attn.proj.") != std::string::npos) &&
                           lk.find("mlp") == std::string::npos &&
                           lk.find("ffn") == std::string::npos) {
                    probed_hidden = d0;
                    probed_attn_inner = d1;
                } else if (lk.find("q_proj") != std::string::npos) {
                    probed_attn_inner = d0;
                    if (probed_hidden == 0) probed_hidden = d1;
                } else if (lk.find("fc1") != std::string::npos ||
                           lk.find("mlp.0.") != std::string::npos ||
                           lk.find("ffn.w1") != std::string::npos ||
                           lk.find("gate_proj") != std::string::npos ||
                           lk.find("w13") != std::string::npos) {
                    probed_fc1_out = d0;
                    if (probed_hidden == 0) probed_hidden = d1;
                } else if (lk.find("fc2") != std::string::npos ||
                           lk.find("mlp.2.") != std::string::npos ||
                           lk.find("ffn.w2") != std::string::npos ||
                           lk.find("down_proj") != std::string::npos) {
                    probed_fc2_in = d1;
                    if (probed_hidden == 0) probed_hidden = d0;
                }
            }
        }

        // Probe video patch embedding input channels & patch_size
        const bool is_video_patch =
            (lk.find("video_patch_proj") != std::string::npos ||
             lk.find("patch_embed") != std::string::npos ||
             lk.find("video_in") != std::string::npos ||
             lk.find("x_embedder") != std::string::npos ||
             lk.find("img_in") != std::string::npos ||
             lk.find("vid_in") != std::string::npos) &&
            lk.find("audio") == std::string::npos &&
            ((lk.size() > 7 && lk.rfind(".weight") == lk.size() - 7) ||
             (lk.size() > 6 && lk.rfind(".qdata") == lk.size() - 6));
        if (is_video_patch) {
            if (e.shape.size() == 5) {
                if (probed_hidden == 0) probed_hidden = static_cast<int32_t>(e.shape[0]);
                out_report.video_in_channels = static_cast<int32_t>(e.shape[1]);
                out_report.patch_size = {
                    static_cast<int32_t>(e.shape[2]),
                    static_cast<int32_t>(e.shape[3]),
                    static_cast<int32_t>(e.shape[4])
                };
            } else if (e.shape.size() == 4) {
                if (probed_hidden == 0) probed_hidden = static_cast<int32_t>(e.shape[0]);
                out_report.video_in_channels = static_cast<int32_t>(e.shape[1]);
                out_report.patch_size = {
                    1,
                    static_cast<int32_t>(e.shape[2]),
                    static_cast<int32_t>(e.shape[3])
                };
                saw_image_only_marker = true;
            } else if (e.shape.size() == 2) {
                if (probed_hidden == 0) probed_hidden = static_cast<int32_t>(e.shape[0]);
                const int32_t in_dim = static_cast<int32_t>(e.shape[1]);
                const int32_t patch_vol = out_report.patch_size[0] *
                                          out_report.patch_size[1] *
                                          out_report.patch_size[2];
                out_report.video_in_channels = (in_dim % patch_vol == 0) ? (in_dim / patch_vol) : in_dim;
            }
        }

        // Probe audio patch/input projection
        if ((lk.find("audio_patch_proj") != std::string::npos ||
             (lk.find("audio") != std::string::npos &&
              (lk.find("in") != std::string::npos || lk.find("embed") != std::string::npos))) &&
            ((lk.size() > 7 && lk.rfind(".weight") == lk.size() - 7) ||
             (lk.size() > 6 && lk.rfind(".qdata") == lk.size() - 6)) &&
            e.shape.size() >= 2 && out_report.audio_in_channels == 0) {
            out_report.audio_in_channels = static_cast<int32_t>(e.shape[1]);
        }

        // Probe text/condition embedder input dim
        if ((lk.find("condition_proj") != std::string::npos ||
             lk.find("txt_in") != std::string::npos ||
             lk.find("text_embed") != std::string::npos ||
             lk.find("context_embedder") != std::string::npos) &&
            ((lk.size() > 7 && lk.rfind(".weight") == lk.size() - 7) ||
             (lk.size() > 6 && lk.rfind(".qdata") == lk.size() - 6)) &&
            e.shape.size() == 2 && out_report.text_in_dim == 0) {
            out_report.text_in_dim = static_cast<int32_t>(e.shape[1]);
        }

        // Probe final video output projection
        if ((lk.find("final_layer.video_out") != std::string::npos ||
             lk.find("proj_out") != std::string::npos ||
             lk.find("final_layer.linear") != std::string::npos ||
             lk.find("head.linear") != std::string::npos) &&
            lk.find("audio") == std::string::npos &&
            ((lk.size() > 7 && lk.rfind(".weight") == lk.size() - 7) ||
             (lk.size() > 6 && lk.rfind(".qdata") == lk.size() - 6)) &&
            e.shape.size() == 2 && out_report.video_out_channels == 0) {
            const int32_t out_dim = static_cast<int32_t>(e.shape[0]);
            const int32_t patch_vol = std::max(1, out_report.patch_size[0] *
                                                  out_report.patch_size[1] *
                                                  out_report.patch_size[2]);
            out_report.video_out_channels = (out_dim % patch_vol == 0) ? (out_dim / patch_vol) : out_dim;
        }
    }

    if (probed_hidden <= 0 || max_block_idx < 0) {
        set_err(err, "unable to dynamically probe DiT hidden_size / num_layers from safetensors header");
        return false;
    }

    out_report.hidden_size = probed_hidden;
    out_report.num_layers = max_block_idx + 1;
    out_report.token_refiner_layers = (max_refiner_idx >= 0) ? (max_refiner_idx + 1) : 0;
    out_report.head_dim = (probed_head_dim > 0) ? probed_head_dim : 128;

    if (probed_attn_inner <= 0) {
        probed_attn_inner = (probed_qkv_out > 0 && (probed_qkv_out % 3 == 0))
            ? (probed_qkv_out / 3)
            : probed_hidden;
    }
    if (probed_attn_inner % out_report.head_dim != 0) {
        set_err(err, "probed attn_inner_dim (" + std::to_string(probed_attn_inner) +
                     ") is not divisible by head_dim (" + std::to_string(out_report.head_dim) + ")");
        return false;
    }
    out_report.attn_inner_dim = probed_attn_inner;
    out_report.num_heads = probed_attn_inner / out_report.head_dim;

    if (probed_qkv_out > probed_attn_inner &&
        ((probed_qkv_out - probed_attn_inner) % (2 * out_report.head_dim) == 0)) {
        out_report.kv_heads = (probed_qkv_out - probed_attn_inner) / (2 * out_report.head_dim);
    } else {
        out_report.kv_heads = out_report.num_heads;
    }

    if (probed_fc2_in > 0) {
        out_report.ffn_hidden_size = probed_fc2_in;
    } else if (probed_fc1_out > 0) {
        out_report.ffn_hidden_size = (probed_fc1_out % 2 == 0) ? (probed_fc1_out / 2) : probed_fc1_out;
    }

    out_report.has_audio_branch = saw_audio_key;
    if (out_report.has_int8_convrot) {
        out_report.primary_dtype = "int8_convrot";
    }

    const bool extra_guide_in_channels =
        saw_audio_key &&
        ((out_report.video_in_channels > 0 && out_report.video_out_channels > 0 &&
          out_report.video_in_channels > out_report.video_out_channels) ||
         (out_report.video_in_channels >= 48));
    out_report.has_fl2va_guide = saw_fl2va_marker || extra_guide_in_channels;

    if (!saw_audio_key || saw_image_only_marker) {
        out_report.variant = H3DitArchVariant::H3Image;
        out_report.default_mode = H3GenerationMode::H3Image;
    } else if (out_report.has_fl2va_guide) {
        out_report.variant = H3DitArchVariant::FL2VA;
        out_report.default_mode = H3GenerationMode::FL2VA;
    } else {
        out_report.variant = H3DitArchVariant::T2VA_Ref2VA;
        out_report.default_mode = H3GenerationMode::T2VA;
    }

    return true;
}

bool probe_h3_dit_safetensors(
    const std::string& safetensors_path,
    H3DitProbeReport& out_report,
    std::string* err) {
    if (!validate_lossless_param_tag(safetensors_path, err)) {
        return false;
    }
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) {
        return false;
    }
    if (!probe_h3_dit_entries(st, out_report, err)) {
        return false;
    }
    const std::string lower_path = to_lower_ascii(safetensors_path);
    if (out_report.variant == H3DitArchVariant::T2VA_Ref2VA &&
        (lower_path.find("fl2v") != std::string::npos ||
         lower_path.find("first_last") != std::string::npos)) {
        out_report.variant = H3DitArchVariant::FL2VA;
        out_report.default_mode = H3GenerationMode::FL2VA;
        out_report.has_fl2va_guide = true;
    }
    return true;
}

// ============================================================================
// 2. FL2VA Keyframe & Arbitrary frame_idx Guide Reinjection Engine
// ============================================================================

bool KeyframeReinjectEngine::configure_video(
    int32_t channels,
    int32_t total_frames,
    int32_t height,
    int32_t width,
    std::span<const VideoGuideSpec> guides,
    std::string* err) {
    if (channels <= 0 || total_frames <= 0 || height <= 0 || width <= 0) {
        set_err(err, "KeyframeReinjectEngine::configure_video: invalid latent dimensions");
        return false;
    }
    c_v_ = channels;
    t_v_ = total_frames;
    h_v_ = height;
    w_v_ = width;

    const size_t frame_hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t total_numel = static_cast<size_t>(channels) * static_cast<size_t>(total_frames) * frame_hw;

    video_mask_t_.assign(static_cast<size_t>(total_frames), 0.0f);
    video_clean_.assign(total_numel, 0.0f);
    video_active_ = false;

    for (size_t gi = 0; gi < guides.size(); ++gi) {
        const VideoGuideSpec& g = guides[gi];
        if (!std::isfinite(g.strength) || g.strength < 0.0f || g.strength > 1.0f) {
            set_err(err, "VideoGuideSpec strength out of [0, 1] at index " + std::to_string(gi));
            return false;
        }
        if (g.num_frames <= 0) {
            set_err(err, "VideoGuideSpec num_frames must be >= 1 at index " + std::to_string(gi));
            return false;
        }
        const int32_t resolved_start = (g.frame_idx < 0) ? (total_frames + g.frame_idx) : g.frame_idx;
        if (resolved_start < 0 || resolved_start + g.num_frames > total_frames) {
            set_err(err, "VideoGuideSpec frame_idx out of bounds after resolving " +
                         std::to_string(g.frame_idx) + " against T=" + std::to_string(total_frames));
            return false;
        }
        const size_t expected = static_cast<size_t>(channels) * static_cast<size_t>(g.num_frames) * frame_hw;
        if (g.clean_latent.size() != expected) {
            set_err(err, "VideoGuideSpec clean_latent size mismatch: got " +
                         std::to_string(g.clean_latent.size()) + ", expected " + std::to_string(expected));
            return false;
        }
        if (!check_all_finite(g.clean_latent.data(), g.clean_latent.size(), "VideoGuideSpec.clean_latent", err)) {
            return false;
        }

        for (int32_t f = 0; f < g.num_frames; ++f) {
            const int32_t dst_t = resolved_start + f;
            video_mask_t_[static_cast<size_t>(dst_t)] = g.strength;
            if (g.strength > 0.0f) {
                video_active_ = true;
            }
            for (int32_t c = 0; c < channels; ++c) {
                const size_t src_off =
                    (static_cast<size_t>(c) * static_cast<size_t>(g.num_frames) + static_cast<size_t>(f)) * frame_hw;
                const size_t dst_off =
                    (static_cast<size_t>(c) * static_cast<size_t>(total_frames) + static_cast<size_t>(dst_t)) * frame_hw;
                std::memcpy(video_clean_.data() + dst_off, g.clean_latent.data() + src_off, frame_hw * sizeof(float));
            }
        }
    }

    video_configured_ = true;
    return true;
}

bool KeyframeReinjectEngine::configure_audio(
    int32_t channels,
    int32_t stereo_channels,
    int32_t latent_length,
    bool lock_audio,
    const float* full_track_clean_audio,
    std::span<const AudioGuideSpec> guides,
    std::string* err) {
    if (channels <= 0 || stereo_channels <= 0 || latent_length <= 0) {
        set_err(err, "KeyframeReinjectEngine::configure_audio: invalid audio latent dimensions");
        return false;
    }
    c_a_ = channels;
    s_a_ = stereo_channels;
    l_a_ = latent_length;
    lock_audio_ = lock_audio;

    const size_t total_numel =
        static_cast<size_t>(channels) * static_cast<size_t>(stereo_channels) * static_cast<size_t>(latent_length);
    audio_mask_l_.assign(static_cast<size_t>(latent_length), 0.0f);
    audio_clean_.assign(total_numel, 0.0f);
    audio_active_ = false;

    if (lock_audio) {
        if (full_track_clean_audio == nullptr) {
            set_err(err, "configure_audio: lock_audio=true requires non-null full_track_clean_audio");
            return false;
        }
        if (!check_all_finite(full_track_clean_audio, total_numel, "full_track_clean_audio", err)) {
            return false;
        }
        std::fill(audio_mask_l_.begin(), audio_mask_l_.end(), 1.0f);
        std::memcpy(audio_clean_.data(), full_track_clean_audio, total_numel * sizeof(float));
        audio_active_ = true;
    }

    for (size_t gi = 0; gi < guides.size(); ++gi) {
        const AudioGuideSpec& g = guides[gi];
        if (!std::isfinite(g.strength) || g.strength < 0.0f || g.strength > 1.0f) {
            set_err(err, "AudioGuideSpec strength out of [0, 1]");
            return false;
        }
        if (g.num_frames <= 0) {
            set_err(err, "AudioGuideSpec num_frames must be >= 1");
            return false;
        }
        const int32_t resolved_start = (g.start_frame < 0) ? (latent_length + g.start_frame) : g.start_frame;
        if (resolved_start < 0 || resolved_start + g.num_frames > latent_length) {
            set_err(err, "AudioGuideSpec start_frame out of bounds");
            return false;
        }
        const size_t expected =
            static_cast<size_t>(channels) * static_cast<size_t>(stereo_channels) * static_cast<size_t>(g.num_frames);
        if (g.clean_latent.size() != expected) {
            set_err(err, "AudioGuideSpec clean_latent size mismatch");
            return false;
        }
        if (!check_all_finite(g.clean_latent.data(), g.clean_latent.size(), "AudioGuideSpec.clean_latent", err)) {
            return false;
        }
        for (int32_t t = 0; t < g.num_frames; ++t) {
            const int32_t dst_t = resolved_start + t;
            audio_mask_l_[static_cast<size_t>(dst_t)] = lock_audio ? 1.0f : g.strength;
            if (audio_mask_l_[static_cast<size_t>(dst_t)] > 0.0f) {
                audio_active_ = true;
            }
            for (int32_t cs = 0; cs < channels * stereo_channels; ++cs) {
                audio_clean_[static_cast<size_t>(cs) * static_cast<size_t>(latent_length) + static_cast<size_t>(dst_t)] =
                    g.clean_latent[static_cast<size_t>(cs) * static_cast<size_t>(g.num_frames) + static_cast<size_t>(t)];
            }
        }
    }

    audio_configured_ = true;
    return true;
}

bool KeyframeReinjectEngine::reinject_video_forward(
    const float* x_t,
    const float* noise,
    float sigma,
    float* x_in_out,
    size_t numel,
    std::string* err) const {
    if (!video_configured_) {
        set_err(err, "reinject_video_forward called before configure_video");
        return false;
    }
    if (numel != video_clean_.size()) {
        set_err(err, "reinject_video_forward numel mismatch");
        return false;
    }
    if (x_t == nullptr || x_in_out == nullptr || !std::isfinite(sigma) || sigma < 0.0f || sigma > 1.0f) {
        set_err(err, "reinject_video_forward invalid pointers or sigma out of [0, 1]");
        return false;
    }
    if (!video_active_) {
        if (x_in_out != x_t) {
            std::memcpy(x_in_out, x_t, numel * sizeof(float));
        }
        return true;
    }
    if (noise == nullptr) {
        set_err(err, "reinject_video_forward requires non-null noise when video guides are active");
        return false;
    }

    const size_t frame_hw = static_cast<size_t>(h_v_) * static_cast<size_t>(w_v_);
    const double one_minus_sigma = 1.0 - static_cast<double>(sigma);
    const double sig = static_cast<double>(sigma);

    for (int32_t c = 0; c < c_v_; ++c) {
        for (int32_t t = 0; t < t_v_; ++t) {
            const double m = static_cast<double>(video_mask_t_[static_cast<size_t>(t)]);
            const size_t base =
                (static_cast<size_t>(c) * static_cast<size_t>(t_v_) + static_cast<size_t>(t)) * frame_hw;
            if (m <= 0.0) {
                if (x_in_out != x_t) {
                    std::memcpy(x_in_out + base, x_t + base, frame_hw * sizeof(float));
                }
                continue;
            }
            const double one_minus_m = 1.0 - m;
            for (size_t i = 0; i < frame_hw; ++i) {
                const size_t idx = base + i;
                const double x_ref_noised =
                    one_minus_sigma * static_cast<double>(video_clean_[idx]) +
                    sig * static_cast<double>(noise[idx]);
                x_in_out[idx] = static_cast<float>(
                    one_minus_m * static_cast<double>(x_t[idx]) + m * x_ref_noised);
            }
        }
    }
    return true;
}

bool KeyframeReinjectEngine::reinject_audio_forward(
    const float* x_t,
    const float* noise,
    float sigma,
    float* x_in_out,
    size_t numel,
    std::string* err) const {
    if (!audio_configured_) {
        set_err(err, "reinject_audio_forward called before configure_audio");
        return false;
    }
    if (numel != audio_clean_.size()) {
        set_err(err, "reinject_audio_forward numel mismatch");
        return false;
    }
    if (x_t == nullptr || x_in_out == nullptr || !std::isfinite(sigma) || sigma < 0.0f || sigma > 1.0f) {
        set_err(err, "reinject_audio_forward invalid pointers or sigma out of [0, 1]");
        return false;
    }
    if (!audio_active_) {
        if (x_in_out != x_t) {
            std::memcpy(x_in_out, x_t, numel * sizeof(float));
        }
        return true;
    }
    if (lock_audio_) {
        std::memcpy(x_in_out, audio_clean_.data(), numel * sizeof(float));
        return true;
    }
    if (noise == nullptr) {
        set_err(err, "reinject_audio_forward requires non-null noise when partial audio guides are active");
        return false;
    }

    const double one_minus_sigma = 1.0 - static_cast<double>(sigma);
    const double sig = static_cast<double>(sigma);
    const int32_t planes = c_a_ * s_a_;
    for (int32_t cs = 0; cs < planes; ++cs) {
        const size_t base = static_cast<size_t>(cs) * static_cast<size_t>(l_a_);
        for (int32_t l = 0; l < l_a_; ++l) {
            const double m = static_cast<double>(audio_mask_l_[static_cast<size_t>(l)]);
            const size_t idx = base + static_cast<size_t>(l);
            if (m <= 0.0) {
                x_in_out[idx] = x_t[idx];
            } else {
                const double x_ref_noised =
                    one_minus_sigma * static_cast<double>(audio_clean_[idx]) +
                    sig * static_cast<double>(noise[idx]);
                x_in_out[idx] = static_cast<float>(
                    (1.0 - m) * static_cast<double>(x_t[idx]) + m * x_ref_noised);
            }
        }
    }
    return true;
}

bool KeyframeReinjectEngine::writeback_video_post_step(
    float* x_next_inplace,
    size_t numel,
    std::string* err) const {
    if (!video_configured_) {
        set_err(err, "writeback_video_post_step called before configure_video");
        return false;
    }
    if (numel != video_clean_.size() || x_next_inplace == nullptr) {
        set_err(err, "writeback_video_post_step invalid buffer or size");
        return false;
    }
    if (!video_active_) {
        return true;
    }
    const size_t frame_hw = static_cast<size_t>(h_v_) * static_cast<size_t>(w_v_);
    for (int32_t c = 0; c < c_v_; ++c) {
        for (int32_t t = 0; t < t_v_; ++t) {
            const double m = static_cast<double>(video_mask_t_[static_cast<size_t>(t)]);
            if (m <= 0.0) continue;
            const double one_minus_m = 1.0 - m;
            const size_t base =
                (static_cast<size_t>(c) * static_cast<size_t>(t_v_) + static_cast<size_t>(t)) * frame_hw;
            for (size_t i = 0; i < frame_hw; ++i) {
                const size_t idx = base + i;
                x_next_inplace[idx] = static_cast<float>(
                    one_minus_m * static_cast<double>(x_next_inplace[idx]) +
                    m * static_cast<double>(video_clean_[idx]));
            }
        }
    }
    return true;
}

bool KeyframeReinjectEngine::writeback_audio_post_step(
    float* x_next_inplace,
    size_t numel,
    std::string* err) const {
    if (!audio_configured_) {
        set_err(err, "writeback_audio_post_step called before configure_audio");
        return false;
    }
    if (numel != audio_clean_.size() || x_next_inplace == nullptr) {
        set_err(err, "writeback_audio_post_step invalid buffer or size");
        return false;
    }
    if (!audio_active_) {
        return true;
    }
    if (lock_audio_) {
        std::memcpy(x_next_inplace, audio_clean_.data(), numel * sizeof(float));
        return true;
    }
    const int32_t planes = c_a_ * s_a_;
    for (int32_t cs = 0; cs < planes; ++cs) {
        const size_t base = static_cast<size_t>(cs) * static_cast<size_t>(l_a_);
        for (int32_t l = 0; l < l_a_; ++l) {
            const double m = static_cast<double>(audio_mask_l_[static_cast<size_t>(l)]);
            if (m <= 0.0) continue;
            const size_t idx = base + static_cast<size_t>(l);
            x_next_inplace[idx] = static_cast<float>(
                (1.0 - m) * static_cast<double>(x_next_inplace[idx]) +
                m * static_cast<double>(audio_clean_[idx]));
        }
    }
    return true;
}

// ============================================================================
// 3. Ref2VA Multimodal Reference Encoder & Flat Buffer Packer
// ============================================================================

std::vector<H3CondVideoView> MultimodalPackedCondBundle::make_video_views() const {
    std::vector<H3CondVideoView> views;
    views.reserve(video_metas.size());
    for (const PackedCondVideoMeta& m : video_metas) {
        H3CondVideoView v;
        v.key = m.key;
        v.shape = m.shape;
        v.data = cond_videos_flat.data() + m.offset;
        v.numel = m.numel;
        views.push_back(std::move(v));
    }
    return views;
}

bool MultimodalCondPacker::validate_canvas_and_frames(
    int32_t width,
    int32_t height,
    int32_t num_frames,
    bool allow_single_frame,
    std::string* err) {
    if (width <= 0 || height <= 0 || (width % H3_CANVAS_MULTIPLE) != 0 || (height % H3_CANVAS_MULTIPLE) != 0) {
        set_err(err, "canvas WxH (" + std::to_string(width) + "x" + std::to_string(height) +
                     ") must be positive and divisible by 32");
        return false;
    }
    if (num_frames == 1 && allow_single_frame) {
        return true;
    }
    if (num_frames >= 5 && ((num_frames - 5) % 17 == 0)) {
        return true;
    }
    set_err(err, "video reference frame count (" + std::to_string(num_frames) +
                 ") must follow 17k + 5 (e.g. 5, 22, 39, ...) or 1 for single-frame picture");
    return false;
}

bool MultimodalCondPacker::pack_encoded_latents(
    std::span<const std::pair<std::array<int64_t, 5>, std::vector<float>>> picture_latents,
    std::span<const std::pair<std::pair<std::array<int64_t, 4>, std::vector<float>>,
                              std::pair<std::array<int64_t, 5>, std::vector<float>>>> av_latents,
    std::span<const std::pair<std::array<int64_t, 4>, std::vector<float>>> standalone_audio_latents,
    MultimodalPackedCondBundle& out_bundle,
    std::array<int32_t, 3> patch_size,
    std::string* err) {
    out_bundle = MultimodalPackedCondBundle{};
    if (patch_size[0] <= 0 || patch_size[1] <= 0 || patch_size[2] <= 0) {
        set_err(err, "invalid patch_size in pack_encoded_latents");
        return false;
    }

    int32_t pic_counter = 1;
    int32_t aud_counter = 1;
    int32_t vid_counter = 1;

    auto append_video = [&](const std::array<int64_t, 5>& shp,
                            const std::vector<float>& buf,
                            H3ComfySegmentKind ckind,
                            const std::string& tag) -> bool {
        if (shp[0] != 1 || shp[1] != 24 || shp[2] <= 0 || shp[3] <= 0 || shp[4] <= 0) {
            set_err(err, "encoded video latent must have shape [1, 24, Tc, Hc, Wc]");
            return false;
        }
        if ((shp[2] % patch_size[0]) != 0 || (shp[3] % patch_size[1]) != 0 || (shp[4] % patch_size[2]) != 0) {
            set_err(err, "encoded video latent spatial/temporal dims not divisible by patch_size");
            return false;
        }
        const size_t expected = static_cast<size_t>(shp[0] * shp[1] * shp[2] * shp[3] * shp[4]);
        if (buf.size() != expected || !check_all_finite(buf.data(), buf.size(), "cond_video_latent", err)) {
            if (buf.size() != expected) {
                set_err(err, "encoded video latent size mismatch");
            }
            return false;
        }
        PackedCondVideoMeta meta;
        meta.key = "cond_video_" + std::to_string(out_bundle.video_metas.size());
        meta.prompt_tag = tag;
        meta.comfy_kind = ckind;
        meta.segment_kind = H3SegmentKind::CondVideo;
        meta.shape = shp;
        meta.offset = out_bundle.cond_videos_flat.size();
        meta.numel = expected;
        meta.token_len = static_cast<int32_t>(
            (shp[2] / patch_size[0]) * (shp[3] / patch_size[1]) * (shp[4] / patch_size[2]));

        out_bundle.cond_videos_flat.insert(out_bundle.cond_videos_flat.end(), buf.begin(), buf.end());
        const int32_t v_idx = static_cast<int32_t>(out_bundle.video_metas.size());
        out_bundle.video_metas.push_back(meta);

        MultimodalOrderedItem item;
        item.comfy_kind = ckind;
        item.segment_kind = H3SegmentKind::CondVideo;
        item.cond_video_index = v_idx;
        item.token_len = meta.token_len;
        item.tag = tag;
        out_bundle.ordered_items.push_back(std::move(item));
        return true;
    };

    auto append_audio = [&](const std::array<int64_t, 4>& shp,
                            const std::vector<float>& buf,
                            H3ComfySegmentKind ckind,
                            const std::string& tag) -> bool {
        if (shp[0] != 1 || shp[1] != 32 || shp[2] != 2 || shp[3] <= 0) {
            set_err(err, "encoded audio latent must have shape [1, 32, 2, L_a]");
            return false;
        }
        const size_t expected = static_cast<size_t>(shp[0] * shp[1] * shp[2] * shp[3]);
        if (buf.size() != expected || !check_all_finite(buf.data(), buf.size(), "cond_audio_latent", err)) {
            if (buf.size() != expected) {
                set_err(err, "encoded audio latent size mismatch");
            }
            return false;
        }
        PackedCondAudioMeta meta;
        meta.key = "cond_audio_" + std::to_string(out_bundle.audio_metas.size());
        meta.prompt_tag = tag;
        meta.comfy_kind = ckind;
        meta.segment_kind = H3SegmentKind::RefAudio;
        meta.shape = shp;
        meta.offset = out_bundle.cond_audios_flat.size();
        meta.numel = expected;
        meta.token_len = static_cast<int32_t>(shp[3]);

        out_bundle.cond_audios_flat.insert(out_bundle.cond_audios_flat.end(), buf.begin(), buf.end());
        const int32_t a_idx = static_cast<int32_t>(out_bundle.audio_metas.size());
        out_bundle.audio_metas.push_back(meta);

        MultimodalOrderedItem item;
        item.comfy_kind = ckind;
        item.segment_kind = H3SegmentKind::RefAudio;
        item.cond_audio_index = a_idx;
        item.token_len = meta.token_len;
        item.tag = tag;
        out_bundle.ordered_items.push_back(std::move(item));
        return true;
    };

    // 1. <Picture i>
    for (const auto& [shp, buf] : picture_latents) {
        const std::string tag = "<Picture " + std::to_string(pic_counter++) + ">";
        if (!append_video(shp, buf, H3ComfySegmentKind::RefImg, tag)) {
            return false;
        }
        out_bundle.canonical_tag_prefix += tag;
    }

    // 2. [<Audio j>]<Video k> (audio optional for silent reference videos)
    for (const auto& [aud_pair, vid_pair] : av_latents) {
        const bool has_aud = !aud_pair.second.empty() && aud_pair.first[3] > 0;
        if (has_aud) {
            const std::string atag = "<Audio " + std::to_string(aud_counter++) + ">";
            if (!append_audio(aud_pair.first, aud_pair.second, H3ComfySegmentKind::CondAudio, atag)) {
                return false;
            }
            out_bundle.canonical_tag_prefix += atag;
        }
        const std::string vtag = "<Video " + std::to_string(vid_counter++) + ">";
        if (!append_video(vid_pair.first, vid_pair.second, H3ComfySegmentKind::Cond, vtag)) {
            return false;
        }
        out_bundle.canonical_tag_prefix += vtag;
    }

    // 3. Standalone <Audio j>
    for (const auto& [shp, buf] : standalone_audio_latents) {
        const std::string atag = "<Audio " + std::to_string(aud_counter++) + ">";
        if (!append_audio(shp, buf, H3ComfySegmentKind::RefAudio, atag)) {
            return false;
        }
        out_bundle.canonical_tag_prefix += atag;
    }

    return true;
}

bool MultimodalCondPacker::encode_and_pack(
    const audio_vae::AudioVaeEncoderCpu* audio_encoder,
    const video_vae::VideoVaeMultiFrameEncoderCpu* video_encoder,
    std::span<const RawPictureRefInput> pictures,
    std::span<const RawAudioVideoRefInput> av_clips,
    std::span<const RawAudioRefInput> standalone_audios,
    MultimodalPackedCondBundle& out_bundle,
    int32_t max_threads,
    std::array<int32_t, 3> patch_size,
    std::string* err) {
    const bool need_video = !pictures.empty() || !av_clips.empty();
    bool any_av_audio = false;
    for (const auto& av : av_clips) {
        if (av.num_audio_samples > 0 || !av.stereo_planar_2xn.empty()) {
            any_av_audio = true;
            break;
        }
    }
    const bool need_audio = any_av_audio || !standalone_audios.empty();
    if (need_video && (video_encoder == nullptr || !video_encoder->is_loaded())) {
        set_err(err, "MultimodalCondPacker::encode_and_pack: VideoVaeMultiFrameEncoderCpu not loaded");
        return false;
    }
    if (need_audio && (audio_encoder == nullptr || !audio_encoder->is_loaded())) {
        set_err(err, "MultimodalCondPacker::encode_and_pack: AudioVaeEncoderCpu not loaded");
        return false;
    }

    std::vector<std::pair<std::array<int64_t, 5>, std::vector<float>>> encoded_pics;
    encoded_pics.reserve(pictures.size());
    for (size_t i = 0; i < pictures.size(); ++i) {
        const RawPictureRefInput& p = pictures[i];
        if (!validate_canvas_and_frames(p.width, p.height, 1, true, err)) {
            return false;
        }
        const size_t expected_rgb = 3u * static_cast<size_t>(p.height) * static_cast<size_t>(p.width);
        if (p.rgb_ncthw_neg1_1.size() != expected_rgb) {
            set_err(err, "RawPictureRefInput rgb_ncthw_neg1_1 size mismatch at index " + std::to_string(i));
            return false;
        }
        std::vector<float> lat;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        if (!video_encoder->encode_video_f32(
                p.rgb_ncthw_neg1_1.data(), 1, p.height, p.width,
                lat, oc, ot, oh, ow, max_threads, err)) {
            return false;
        }
        encoded_pics.push_back({{1, oc, ot, oh, ow}, std::move(lat)});
    }

    std::vector<std::pair<std::pair<std::array<int64_t, 4>, std::vector<float>>,
                          std::pair<std::array<int64_t, 5>, std::vector<float>>>> encoded_avs;
    encoded_avs.reserve(av_clips.size());
    for (size_t i = 0; i < av_clips.size(); ++i) {
        const RawAudioVideoRefInput& av = av_clips[i];
        if (!validate_canvas_and_frames(av.width, av.height, av.num_frames, true, err)) {
            return false;
        }
        const size_t expected_rgb =
            3u * static_cast<size_t>(av.num_frames) * static_cast<size_t>(av.height) * static_cast<size_t>(av.width);
        if (av.rgb_ncthw_neg1_1.size() != expected_rgb) {
            set_err(err, "RawAudioVideoRefInput video buffer size mismatch at index " + std::to_string(i));
            return false;
        }
        std::vector<float> alat;
        int32_t ac = 0, as = 0, at = 0;
        const bool has_clip_audio = (av.num_audio_samples > 0 || !av.stereo_planar_2xn.empty());
        if (has_clip_audio) {
            if (av.num_audio_samples <= 0 ||
                av.stereo_planar_2xn.size() != 2u * static_cast<size_t>(av.num_audio_samples)) {
                set_err(err, "RawAudioVideoRefInput audio buffer size mismatch at index " + std::to_string(i));
                return false;
            }
            if (!audio_encoder->encode_f32(
                    av.stereo_planar_2xn.data(), av.num_audio_samples,
                    alat, ac, as, at, max_threads, err)) {
                return false;
            }
        }

        std::vector<float> vlat;
        int32_t vc = 0, vt = 0, vh = 0, vw = 0;
        if (!video_encoder->encode_video_f32(
                av.rgb_ncthw_neg1_1.data(), av.num_frames, av.height, av.width,
                vlat, vc, vt, vh, vw, max_threads, err)) {
            return false;
        }
        encoded_avs.push_back({
            {{1, ac, as, at}, std::move(alat)},
            {{1, vc, vt, vh, vw}, std::move(vlat)}
        });
    }

    std::vector<std::pair<std::array<int64_t, 4>, std::vector<float>>> encoded_auds;
    encoded_auds.reserve(standalone_audios.size());
    for (size_t i = 0; i < standalone_audios.size(); ++i) {
        const RawAudioRefInput& a = standalone_audios[i];
        if (a.num_audio_samples <= 0 ||
            a.stereo_planar_2xn.size() != 2u * static_cast<size_t>(a.num_audio_samples)) {
            set_err(err, "RawAudioRefInput audio buffer size mismatch at index " + std::to_string(i));
            return false;
        }
        std::vector<float> alat;
        int32_t ac = 0, as = 0, at = 0;
        if (!audio_encoder->encode_f32(
                a.stereo_planar_2xn.data(), a.num_audio_samples,
                alat, ac, as, at, max_threads, err)) {
            return false;
        }
        encoded_auds.push_back({{1, ac, as, at}, std::move(alat)});
    }

    return pack_encoded_latents(encoded_pics, encoded_avs, encoded_auds, out_bundle, patch_size, err);
}

// ============================================================================
// 4. Multi-LoRA Sequential FP32 Lossless Composer
// ============================================================================

namespace {

bool strip_lora_suffix(
    const std::string& raw_key,
    std::string& out_module,
    std::string& out_role) {
    struct SuffixRule {
        std::string_view suffix;
        std::string_view role;
    };
    static constexpr std::array<SuffixRule, 9> kRules = {{
        {".lora_down.weight", "down"},
        {".lora_A.weight",    "down"},
        {".lora_a.weight",    "down"},
        {".lora_up.weight",   "up"},
        {".lora_B.weight",    "up"},
        {".lora_b.weight",    "up"},
        {".alpha",            "alpha"},
        {".diff",             "diff"},
        {".diff_weight",      "diff"},
    }};
    for (const auto& rule : kRules) {
        if (raw_key.size() > rule.suffix.size() &&
            std::string_view(raw_key).substr(raw_key.size() - rule.suffix.size()) == rule.suffix) {
            out_module = normalize_module_prefix(
                std::string_view(raw_key).substr(0, raw_key.size() - rule.suffix.size()));
            out_role = std::string(rule.role);
            return true;
        }
    }
    return false;
}

} // namespace

bool MultiLoraComposer::inspect_lora_safetensors(
    const SafetensorsMmap& lora_st,
    std::vector<LoraLayerEntry>& out_entries,
    std::string* err) {
    out_entries.clear();
    if (!validate_lossless_quant_policy(lora_st, err)) {
        return false;
    }

    std::unordered_map<std::string, LoraLayerEntry> by_mod;
    std::vector<std::string> order;

    for (const std::string& k : lora_st.keys()) {
        std::string mod, role;
        if (!strip_lora_suffix(k, mod, role)) {
            continue;
        }
        auto it = by_mod.find(mod);
        if (it == by_mod.end()) {
            LoraLayerEntry e;
            e.module_key = mod;
            it = by_mod.emplace(mod, std::move(e)).first;
            order.push_back(mod);
        }
        const SafetensorEntry& se = lora_st.at(k);
        if (role == "down") {
            if (se.shape.size() != 2) {
                set_err(err, "LoRA down tensor is not 2D: " + k);
                return false;
            }
            it->second.down_key = k;
            it->second.rank = static_cast<int32_t>(se.shape[0]);
            it->second.in_features = static_cast<int32_t>(se.shape[1]);
        } else if (role == "up") {
            if (se.shape.size() != 2) {
                set_err(err, "LoRA up tensor is not 2D: " + k);
                return false;
            }
            it->second.up_key = k;
            it->second.out_features = static_cast<int32_t>(se.shape[0]);
            it->second.rank = static_cast<int32_t>(se.shape[1]);
        } else if (role == "alpha") {
            it->second.alpha_key = k;
        } else if (role == "diff") {
            if (se.shape.size() != 2) {
                set_err(err, "LoRA diff tensor is not 2D: " + k);
                return false;
            }
            it->second.diff_key = k;
            it->second.out_features = static_cast<int32_t>(se.shape[0]);
            it->second.in_features = static_cast<int32_t>(se.shape[1]);
        }
    }

    out_entries.reserve(order.size());
    for (const std::string& mod : order) {
        LoraLayerEntry& e = by_mod[mod];
        if (!e.down_key.empty() || !e.up_key.empty()) {
            if (e.down_key.empty() || e.up_key.empty()) {
                set_err(err, "incomplete LoRA up/down pair for module: " + mod);
                return false;
            }
            const auto& down_se = lora_st.at(e.down_key);
            const auto& up_se = lora_st.at(e.up_key);
            if (down_se.shape[0] != up_se.shape[1]) {
                set_err(err, "LoRA rank mismatch between up and down for module: " + mod);
                return false;
            }
            e.alpha = static_cast<float>(e.rank);
            if (!e.alpha_key.empty()) {
                std::vector<float> alpha_buf;
                if (!decode_safetensor_to_f32(lora_st.at(e.alpha_key), alpha_buf, err) || alpha_buf.empty()) {
                    return false;
                }
                e.alpha = alpha_buf[0];
            }
        }
        out_entries.push_back(std::move(e));
    }
    return true;
}

bool MultiLoraComposer::fold_linear_f32(
    std::span<const H3LoraSpec> loras,
    std::string_view target_module_key,
    float* inout_weight_f32,
    int32_t N,
    int32_t K,
    MultiLoraFoldSummary* out_summary,
    std::string* err) {
    if (inout_weight_f32 == nullptr || N <= 0 || K <= 0) {
        set_err(err, "fold_linear_f32: invalid target buffer or dimensions");
        return false;
    }
    const size_t total_numel = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (!check_all_finite(inout_weight_f32, total_numel, "inout_weight_f32", err)) {
        return false;
    }

    MultiLoraFoldSummary sum{};
    const std::string norm_target = normalize_module_prefix(target_module_key);
    std::vector<double> accum_delta(total_numel, 0.0);

    for (size_t li = 0; li < loras.size(); ++li) {
        const H3LoraSpec& spec = loras[li];
        if (!std::isfinite(spec.strength)) {
            set_err(err, "LoRA strength is NaN/Inf at index " + std::to_string(li));
            return false;
        }
        if (!validate_lossless_param_tag(spec.path, err)) {
            return false;
        }
        SafetensorsMmap st;
        if (!st.open(spec.path, err)) {
            return false;
        }
        std::vector<LoraLayerEntry> entries;
        if (!inspect_lora_safetensors(st, entries, err)) {
            return false;
        }
        ++sum.loras_loaded;
        if (spec.strength == 0.0f) {
            continue;
        }
        ++sum.loras_applied;

        for (const LoraLayerEntry& e : entries) {
            if (e.module_key != norm_target) {
                continue;
            }
            if (e.out_features != N || e.in_features != K) {
                set_err(err, "LoRA shape [" + std::to_string(e.out_features) + ", " +
                             std::to_string(e.in_features) + "] mismatches target [" +
                             std::to_string(N) + ", " + std::to_string(K) + "] for " + norm_target);
                return false;
            }

            if (!e.up_key.empty() && !e.down_key.empty()) {
                std::vector<float> up_f32, down_f32;
                if (!decode_safetensor_to_f32(st.at(e.up_key), up_f32, err) ||
                    !decode_safetensor_to_f32(st.at(e.down_key), down_f32, err)) {
                    return false;
                }
                const int32_t r = e.rank;
                const double scale =
                    static_cast<double>(spec.strength) *
                    (static_cast<double>(e.alpha) / static_cast<double>(std::max(1, r)));
                for (int32_t row = 0; row < N; ++row) {
                    const float* up_row = up_f32.data() + static_cast<size_t>(row) * static_cast<size_t>(r);
                    double* dst_row = accum_delta.data() + static_cast<size_t>(row) * static_cast<size_t>(K);
                    for (int32_t rk = 0; rk < r; ++rk) {
                        const double u = scale * static_cast<double>(up_row[rk]);
                        const float* down_row = down_f32.data() + static_cast<size_t>(rk) * static_cast<size_t>(K);
                        for (int32_t col = 0; col < K; ++col) {
                            dst_row[col] += u * static_cast<double>(down_row[col]);
                        }
                    }
                }
                ++sum.matched_modules;
            }

            if (!e.diff_key.empty()) {
                std::vector<float> diff_f32;
                if (!decode_safetensor_to_f32(st.at(e.diff_key), diff_f32, err)) {
                    return false;
                }
                const double s = static_cast<double>(spec.strength);
                for (size_t i = 0; i < total_numel; ++i) {
                    accum_delta[i] += s * static_cast<double>(diff_f32[i]);
                }
                ++sum.matched_modules;
            }
        }
    }

    for (size_t i = 0; i < total_numel; ++i) {
        const double d = accum_delta[i];
        sum.max_abs_delta = std::max(sum.max_abs_delta, std::abs(d));
        const float merged = static_cast<float>(static_cast<double>(inout_weight_f32[i]) + d);
        if (!std::isfinite(merged)) {
            set_err(err, "fold_linear_f32 produced NaN/Inf");
            return false;
        }
        inout_weight_f32[i] = merged;
    }

    if (out_summary != nullptr) {
        *out_summary = sum;
    }
    return true;
}

bool MultiLoraComposer::fold_linear_bf16(
    std::span<const H3LoraSpec> loras,
    std::string_view target_module_key,
    __hip_bfloat16* inout_weight_bf16,
    int32_t N,
    int32_t K,
    MultiLoraFoldSummary* out_summary,
    std::string* err) {
    if (inout_weight_bf16 == nullptr || N <= 0 || K <= 0) {
        set_err(err, "fold_linear_bf16: invalid target buffer or dimensions");
        return false;
    }
    const size_t numel = static_cast<size_t>(N) * static_cast<size_t>(K);
    std::vector<float> w_f32(numel);
    auto* raw_u16 = reinterpret_cast<uint16_t*>(inout_weight_bf16);
    for (size_t i = 0; i < numel; ++i) {
        w_f32[i] = bf16_bits_to_f32(raw_u16[i]);
    }
    if (!fold_linear_f32(loras, target_module_key, w_f32.data(), N, K, out_summary, err)) {
        return false;
    }
    for (size_t i = 0; i < numel; ++i) {
        raw_u16[i] = f32_to_bf16_bits_rne(w_f32[i]);
    }
    return true;
}

bool MultiLoraComposer::verify_superposition_consistency(
    std::span<const H3LoraSpec> loras,
    std::string_view target_module_key,
    const float* base_weight_f32,
    int32_t N,
    int32_t K,
    double& out_rel_l2,
    std::string* err) {
    if (base_weight_f32 == nullptr || N <= 0 || K <= 0) {
        set_err(err, "verify_superposition_consistency: invalid inputs");
        return false;
    }
    const size_t numel = static_cast<size_t>(N) * static_cast<size_t>(K);

    // Path A: single multi-LoRA batch fold
    std::vector<float> batch_folded(base_weight_f32, base_weight_f32 + numel);
    if (!fold_linear_f32(loras, target_module_key, batch_folded.data(), N, K, nullptr, err)) {
        return false;
    }

    // Path B: sequential step-by-step fold one LoRA at a time
    std::vector<float> seq_folded(base_weight_f32, base_weight_f32 + numel);
    for (const H3LoraSpec& single : loras) {
        const std::array<H3LoraSpec, 1> one{single};
        if (!fold_linear_f32(one, target_module_key, seq_folded.data(), N, K, nullptr, err)) {
            return false;
        }
    }

    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < numel; ++i) {
        const double d = static_cast<double>(batch_folded[i]) - static_cast<double>(seq_folded[i]);
        diff_sq += d * d;
        ref_sq += static_cast<double>(seq_folded[i]) * static_cast<double>(seq_folded[i]);
    }
    out_rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return true;
}

// ============================================================================
// 5. CFG > 1 Dual-Pass Guidance + Stage B2 Scheduler
// ============================================================================

double H3DualPassScheduler::shift_sigma(double sigma, double from_shift, double to_shift) noexcept {
    if (sigma <= 0.0) return 0.0;
    if (sigma >= 1.0) return 1.0;
    const double denom = from_shift + (to_shift - from_shift) * sigma;
    if (denom <= 0.0) return sigma;
    return (to_shift * sigma) / denom;
}

H3DualPassScheduleConfig H3DualPassScheduler::make_stage_b2_config(
    int32_t steps,
    float denoise,
    float cfg_scale,
    bool lock_audio,
    float shift_v,
    float shift_a) noexcept {
    H3DualPassScheduleConfig cfg;
    cfg.steps = steps;
    cfg.denoise = denoise;
    cfg.cfg_scale = cfg_scale;
    cfg.shift_v = shift_v;
    cfg.shift_a = shift_a;
    cfg.dense_steps = std::min<int32_t>(1, std::max<int32_t>(1, steps));
    cfg.spark_topk = 0.20f;
    cfg.lock_audio = lock_audio;
    cfg.reuse_kv = false; // Experimental approximate KV reuse is off by default
    return cfg;
}

bool H3DualPassScheduler::build_schedule(
    const H3DualPassScheduleConfig& cfg,
    H3DualPassScheduleTable& out_table,
    std::string* err) {
    out_table = H3DualPassScheduleTable{};
    if (cfg.steps <= 0) {
        set_err(err, "H3DualPassScheduleConfig.steps must be >= 1");
        return false;
    }
    if (!std::isfinite(cfg.denoise) || cfg.denoise <= 0.0f || cfg.denoise > 1.0f) {
        set_err(err, "H3DualPassScheduleConfig.denoise must be in (0, 1]");
        return false;
    }
    if (!std::isfinite(cfg.cfg_scale) || cfg.cfg_scale < 0.0f) {
        set_err(err, "H3DualPassScheduleConfig.cfg_scale must be finite and >= 0");
        return false;
    }
    if (!std::isfinite(cfg.shift_v) || cfg.shift_v <= 0.0f ||
        !std::isfinite(cfg.shift_a) || cfg.shift_a <= 0.0f) {
        set_err(err, "H3DualPassScheduleConfig shift_v / shift_a must be > 0");
        return false;
    }
    if (cfg.dense_steps < 0) {
        set_err(err, "H3DualPassScheduleConfig.dense_steps must be >= 0");
        return false;
    }

    static constexpr int32_t kDiscreteTimesteps = 1000;
    std::array<double, kDiscreteTimesteps> table_sigmas{};
    for (int32_t i = 0; i < kDiscreteTimesteps; ++i) {
        const double raw_t = static_cast<double>(i + 1) / static_cast<double>(kDiscreteTimesteps);
        table_sigmas[static_cast<size_t>(i)] = shift_sigma(raw_t, 1.0, static_cast<double>(cfg.shift_v));
    }

    const int32_t expanded_steps = (cfg.denoise >= 0.9999f)
        ? cfg.steps
        : std::max<int32_t>(cfg.steps, static_cast<int32_t>(cfg.steps / cfg.denoise));

    std::vector<float> full_sigmas;
    full_sigmas.reserve(static_cast<size_t>(expanded_steps) + 1u);
    const double step_factor = static_cast<double>(kDiscreteTimesteps) / static_cast<double>(expanded_steps);
    for (int32_t s = 0; s < expanded_steps; ++s) {
        const int32_t table_idx = kDiscreteTimesteps - 1 - static_cast<int32_t>(s * step_factor);
        const int32_t clamped = std::clamp(table_idx, 0, kDiscreteTimesteps - 1);
        full_sigmas.push_back(static_cast<float>(table_sigmas[static_cast<size_t>(clamped)]));
    }
    full_sigmas.push_back(0.0f);

    const size_t start_offset = full_sigmas.size() - static_cast<size_t>(cfg.steps + 1);
    out_table.sigmas_v.assign(full_sigmas.begin() + static_cast<ptrdiff_t>(start_offset), full_sigmas.end());

    out_table.sigmas_a.resize(out_table.sigmas_v.size(), 0.0f);
    for (size_t i = 0; i < out_table.sigmas_v.size(); ++i) {
        if (cfg.lock_audio) {
            out_table.sigmas_a[i] = 0.0f;
        } else {
            out_table.sigmas_a[i] = static_cast<float>(
                shift_sigma(static_cast<double>(out_table.sigmas_v[i]),
                            static_cast<double>(cfg.shift_v),
                            static_cast<double>(cfg.shift_a)));
        }
    }

    const bool need_uncond = (cfg.cfg_scale > 1.0f);
    out_table.steps.resize(static_cast<size_t>(cfg.steps));
    for (int32_t s = 0; s < cfg.steps; ++s) {
        H3DualPassStepPlan p;
        p.step = s;
        p.total_steps = cfg.steps;
        p.sigma_v = out_table.sigmas_v[static_cast<size_t>(s)];
        p.sigma_v_next = out_table.sigmas_v[static_cast<size_t>(s + 1)];
        p.sigma_a = out_table.sigmas_a[static_cast<size_t>(s)];
        p.sigma_a_next = out_table.sigmas_a[static_cast<size_t>(s + 1)];
        p.need_uncond_pass = need_uncond;
        p.use_spark = (s >= cfg.dense_steps);
        p.lock_audio = cfg.lock_audio;
        out_table.steps[static_cast<size_t>(s)] = p;
    }
    return true;
}

bool H3DualPassScheduler::apply_cfg_guidance(
    const float* v_cond,
    const float* v_uncond,
    float* out_guided,
    size_t numel,
    float cfg_scale,
    std::string* err) {
    if (numel == 0) {
        return true;
    }
    if (v_cond == nullptr || out_guided == nullptr) {
        set_err(err, "apply_cfg_guidance: v_cond or out_guided is null");
        return false;
    }
    if (!std::isfinite(cfg_scale) || cfg_scale < 0.0f) {
        set_err(err, "apply_cfg_guidance: cfg_scale is NaN/Inf or negative");
        return false;
    }
    if (!check_all_finite(v_cond, numel, "v_cond", err)) {
        return false;
    }
    if (cfg_scale <= 1.0f) {
        if (out_guided != v_cond) {
            std::memcpy(out_guided, v_cond, numel * sizeof(float));
        }
        return true;
    }
    if (v_uncond == nullptr) {
        set_err(err, "apply_cfg_guidance: cfg_scale > 1.0 requires non-null v_uncond");
        return false;
    }
    if (!check_all_finite(v_uncond, numel, "v_uncond", err)) {
        return false;
    }

    const double scale = static_cast<double>(cfg_scale);
    for (size_t i = 0; i < numel; ++i) {
        const double vc = static_cast<double>(v_cond[i]);
        const double vu = static_cast<double>(v_uncond[i]);
        const float val = static_cast<float>(vu + scale * (vc - vu));
        if (!std::isfinite(val)) {
            set_err(err, "apply_cfg_guidance: guided output overflowed to NaN/Inf at index " + std::to_string(i));
            return false;
        }
        out_guided[i] = val;
    }
    return true;
}

bool H3DualPassScheduler::run_euler_loop(
    const H3DualPassScheduleConfig& cfg,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    size_t video_numel,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    size_t audio_numel,
    const DualPassVelocityCallback& model_fn,
    const KeyframeReinjectEngine* reinject_engine,
    int32_t* out_model_evals,
    std::string* err) {
    if (!model_fn) {
        set_err(err, "run_euler_loop: model_fn callback is empty");
        return false;
    }
    if (video_numel > 0 && (video_noise == nullptr || video_out == nullptr)) {
        set_err(err, "run_euler_loop: video_noise / video_out must be non-null");
        return false;
    }
    if (audio_numel > 0 && audio_out == nullptr) {
        set_err(err, "run_euler_loop: audio_out must be non-null");
        return false;
    }

    H3DualPassScheduleTable sched;
    if (!build_schedule(cfg, sched, err)) {
        return false;
    }

    const float sigma_v0 = sched.sigmas_v.front();
    const float sigma_a0 = sched.sigmas_a.front();
    const bool partial_denoise = (cfg.denoise < 0.9999f);

    if (partial_denoise && video_numel > 0 && video_init == nullptr) {
        set_err(err, "run_euler_loop: denoise < 1.0 requires non-null video_init");
        return false;
    }
    if ((partial_denoise || cfg.lock_audio) && audio_numel > 0 && audio_init == nullptr) {
        set_err(err, "run_euler_loop: denoise < 1.0 or lock_audio=true requires non-null audio_init");
        return false;
    }
    if (!cfg.lock_audio && audio_numel > 0 && audio_noise == nullptr) {
        set_err(err, "run_euler_loop: unlocked audio requires non-null audio_noise");
        return false;
    }

    for (size_t i = 0; i < video_numel; ++i) {
        if (video_init != nullptr && partial_denoise) {
            video_out[i] = static_cast<float>(
                (1.0 - static_cast<double>(sigma_v0)) * static_cast<double>(video_init[i]) +
                static_cast<double>(sigma_v0) * static_cast<double>(video_noise[i]));
        } else {
            video_out[i] = video_noise[i];
        }
    }
    for (size_t i = 0; i < audio_numel; ++i) {
        if (cfg.lock_audio) {
            audio_out[i] = audio_init[i];
        } else if (audio_init != nullptr && partial_denoise) {
            audio_out[i] = static_cast<float>(
                (1.0 - static_cast<double>(sigma_a0)) * static_cast<double>(audio_init[i]) +
                static_cast<double>(sigma_a0) * static_cast<double>(audio_noise[i]));
        } else {
            audio_out[i] = audio_noise[i];
        }
    }

    std::vector<float> v_in_buf(video_numel, 0.0f);
    std::vector<float> a_in_buf(audio_numel, 0.0f);
    std::vector<float> v_cond_v(video_numel, 0.0f);
    std::vector<float> v_cond_a(audio_numel, 0.0f);
    std::vector<float> v_uncond_v(cfg.cfg_scale > 1.0f ? video_numel : 0u, 0.0f);
    std::vector<float> v_uncond_a(cfg.cfg_scale > 1.0f ? audio_numel : 0u, 0.0f);
    std::vector<float> v_guided_v(video_numel, 0.0f);
    std::vector<float> v_guided_a(audio_numel, 0.0f);

    int32_t eval_count = 0;
    for (const H3DualPassStepPlan& sp : sched.steps) {
        const float* model_v_in = video_out;
        const float* model_a_in = audio_out;

        if (reinject_engine != nullptr && reinject_engine->has_video_guides() && video_numel > 0) {
            if (!reinject_engine->reinject_video_forward(
                    video_out, video_noise, sp.sigma_v, v_in_buf.data(), video_numel, err)) {
                return false;
            }
            model_v_in = v_in_buf.data();
        }
        if (reinject_engine != nullptr && reinject_engine->has_audio_guides() && audio_numel > 0) {
            if (!reinject_engine->reinject_audio_forward(
                    audio_out, audio_noise, sp.sigma_a, a_in_buf.data(), audio_numel, err)) {
                return false;
            }
            model_a_in = a_in_buf.data();
        }

        if (!model_fn(sp, false, model_v_in, model_a_in, v_cond_v.data(), v_cond_a.data(), err)) {
            return false;
        }
        ++eval_count;

        if (sp.need_uncond_pass) {
            if (!model_fn(sp, true, model_v_in, model_a_in, v_uncond_v.data(), v_uncond_a.data(), err)) {
                return false;
            }
            ++eval_count;
        }

        if (!apply_cfg_guidance(
                v_cond_v.data(),
                sp.need_uncond_pass ? v_uncond_v.data() : nullptr,
                v_guided_v.data(),
                video_numel,
                cfg.cfg_scale,
                err)) {
            return false;
        }
        if (!cfg.lock_audio && audio_numel > 0) {
            if (!apply_cfg_guidance(
                    v_cond_a.data(),
                    sp.need_uncond_pass ? v_uncond_a.data() : nullptr,
                    v_guided_a.data(),
                    audio_numel,
                    cfg.cfg_scale,
                    err)) {
                return false;
            }
        }

        const double dt_v = static_cast<double>(sp.sigma_v_next) - static_cast<double>(sp.sigma_v);
        for (size_t i = 0; i < video_numel; ++i) {
            video_out[i] = static_cast<float>(
                static_cast<double>(model_v_in[i]) + dt_v * static_cast<double>(v_guided_v[i]));
        }
        if (!cfg.lock_audio) {
            const double dt_a = static_cast<double>(sp.sigma_a_next) - static_cast<double>(sp.sigma_a);
            for (size_t i = 0; i < audio_numel; ++i) {
                audio_out[i] = static_cast<float>(
                    static_cast<double>(model_a_in[i]) + dt_a * static_cast<double>(v_guided_a[i]));
            }
        }

        if (reinject_engine != nullptr && reinject_engine->has_video_guides() && video_numel > 0) {
            if (!reinject_engine->writeback_video_post_step(video_out, video_numel, err)) {
                return false;
            }
        }
        if (reinject_engine != nullptr && reinject_engine->has_audio_guides() && audio_numel > 0) {
            if (!reinject_engine->writeback_audio_post_step(audio_out, audio_numel, err)) {
                return false;
            }
        }
    }

    if (out_model_evals != nullptr) {
        *out_model_evals = eval_count;
    }
    return true;
}

} // namespace r9700::models::h3
