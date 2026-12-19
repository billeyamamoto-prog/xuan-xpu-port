#include "codecs/image_vae/h3_image_vae.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace r9700::image_vae {
namespace detail {

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu, bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            bits = sign | ((exp + 112u) << 23) | ((mant & 0x03ffu) << 13);
        }
    } else if (exp == 0x1fu) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

float read_elem_f32(const void* data, DType dt, size_t idx) {
    if (!data) return 0.0f;
    if (dt == DType::F32) return static_cast<const float*>(data)[idx];
    if (dt == DType::F16) return fp16_bits_to_f32(static_cast<const uint16_t*>(data)[idx]);
    if (dt == DType::BF16) {
        const uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(data)[idx]) << 16;
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(float));
        return out;
    }
    if (dt == DType::F64) return static_cast<float>(static_cast<const double*>(data)[idx]);
    return 0.0f;
}

std::vector<float> unpack_tensor_f32(const void* data, DType dt, size_t count) {
    std::vector<float> out(count, 0.0f);
    for (size_t i = 0; i < count; ++i) out[i] = read_elem_f32(data, dt, i);
    return out;
}

static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

static bool parse_float_array_json(const std::string& raw, std::vector<float>& out) {
    out.clear();
    std::string s = raw;
    for (char& c : s) if (c == '[' || c == ']' || c == ',' || c == '"') c = ' ';
    std::istringstream iss(s);
    for (float v = 0.0f; iss >> v;) out.push_back(v);
    return !out.empty();
}

static void bind_linear(ImageLinearHostDesc& d, const SafetensorEntry& t, bool is_bias) {
    if (is_bias) {
        d.bias = t.host_ptr; d.bias_dtype = t.dtype;
        if (d.out_features == 0 && !t.shape.empty()) d.out_features = static_cast<int32_t>(t.shape[0]);
    } else {
        d.weight = t.host_ptr; d.weight_dtype = t.dtype;
        d.out_features = static_cast<int32_t>(t.shape[0]);
        int64_t in_f = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) in_f *= t.shape[i];
        d.in_features = static_cast<int32_t>(in_f);
    }
}

static void bind_norm(ImageNormHostDesc& d, const SafetensorEntry& t, bool is_bias, int32_t groups) {
    d.num_groups = groups;
    if (is_bias) { d.bias = t.host_ptr; d.bias_dtype = t.dtype; }
    else { d.weight = t.host_ptr; d.weight_dtype = t.dtype; d.dim = static_cast<int32_t>(t.shape.back()); }
}

static void bind_conv(ImageConvHostDesc& d, const SafetensorEntry& t, bool is_bias, int32_t sh = 1, int32_t sw = 1) {
    if (is_bias) {
        d.bias = t.host_ptr; d.bias_dtype = t.dtype;
        if (d.out_channels == 0 && !t.shape.empty()) d.out_channels = static_cast<int32_t>(t.shape[0]);
    } else {
        d.weight = t.host_ptr; d.weight_dtype = t.dtype;
        d.ndim = static_cast<int32_t>(t.shape.size());
        d.out_channels = static_cast<int32_t>(t.shape[0]);
        d.in_channels = static_cast<int32_t>(t.shape[1]);
        d.k_t = (d.ndim == 5) ? static_cast<int32_t>(t.shape[2]) : 1;
        d.k_h = static_cast<int32_t>(t.shape[d.ndim - 2]);
        d.k_w = static_cast<int32_t>(t.shape[d.ndim - 1]);
        d.stride_t = 1; d.stride_h = sh; d.stride_w = sw;
    }
}

} // namespace detail

TileAxisPlan split_spatial_tiles_1d(int32_t input_len, int32_t tile_size, int32_t tile_overlap_min, int32_t vae_ratio) {
    TileAxisPlan plan;
    if (input_len <= tile_size) { plan.start_idx.push_back(0); plan.tile_len.push_back(input_len); return plan; }
    const int32_t l_total = input_len / vae_ratio, l_tile = tile_size / vae_ratio, l_ov = tile_overlap_min / vae_ratio;
    const int32_t step = std::max(1, l_tile - l_ov);
    const int32_t n = 1 + (l_total - l_tile + step - 1) / step;
    plan.start_idx.resize(n);
    plan.tile_len.assign(n, tile_size);
    for (int32_t i = 0; i < n; ++i) plan.start_idx[i] = ((n > 1) ? ((i * (l_total - l_tile)) / (n - 1)) : 0) * vae_ratio;
    plan.start_idx.back() = input_len - tile_size;
    plan.overlaps.resize(n - 1);
    for (int32_t i = 0; i + 1 < n; ++i) plan.overlaps[i] = (plan.start_idx[i] + plan.tile_len[i]) - plan.start_idx[i + 1];
    return plan;
}

void build_2d_rope_cos_sin_cpu(
    std::vector<float>& out_cos, std::vector<float>& out_sin,
    int32_t latent_h, int32_t latent_w, int32_t num_suffix, int32_t rot_dim, float rotary_base) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    const int32_t half_rot = rot_dim / 2, axis_dim = rot_dim / 2, axis_pairs = axis_dim / 2;
    const int32_t seq_len = latent_h * latent_w + num_suffix;
    out_cos.assign(static_cast<size_t>(seq_len) * half_rot, 1.0f);
    out_sin.assign(static_cast<size_t>(seq_len) * half_rot, 0.0f);
    if (latent_h <= 0 || latent_w <= 0 || axis_pairs <= 0) return;
    for (int32_t y = 0; y < latent_h; ++y) {
        const float coord_y = 2.0f * ((static_cast<float>(y) + 0.5f) / static_cast<float>(latent_h)) - 1.0f;
        for (int32_t x = 0; x < latent_w; ++x) {
            const float coord_x = 2.0f * ((static_cast<float>(x) + 0.5f) / static_cast<float>(latent_w)) - 1.0f;
            const size_t base = static_cast<size_t>(y * latent_w + x) * half_rot;
            for (int32_t k = 0; k < axis_pairs; ++k) {
                const float inv_f = 1.0f / std::pow(rotary_base, static_cast<float>(2 * k) / static_cast<float>(axis_dim));
                const float ang_y = kTwoPi * coord_y * inv_f;
                const float ang_x = kTwoPi * coord_x * inv_f;
                out_cos[base + k] = std::cos(ang_y);
                out_sin[base + k] = std::sin(ang_y);
                out_cos[base + axis_pairs + k] = std::cos(ang_x);
                out_sin[base + axis_pairs + k] = std::sin(ang_x);
            }
        }
    }
}

void finalize_chw_to_rgb24_cpu(const float* chw_in, uint8_t* rgb24_out, int32_t height, int32_t width, bool apply_imagenet_denorm) {
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    for (size_t p = 0; p < hw; ++p) {
        for (int c = 0; c < 3; ++c) {
            float v = chw_in[static_cast<size_t>(c) * hw + p];
            if (apply_imagenet_denorm) v = v * kImagenetStd[c] + kImagenetMean[c];
            rgb24_out[p * 3 + c] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
        }
    }
}

bool H3ImageVAE::load_and_probe(const std::string& safetensors_path, std::string* err) {
    cfg_ = H3ImageVaeConfig{}; quant_conv_ = {}; post_quant_conv_ = {};
    dec_register_tokens_ = nullptr; dec_mask_token_ = nullptr;
    dec_x_embedder_ = {}; dec_blocks_.clear(); dec_norm_out_ = {}; dec_proj_out_ = {};
    enc_conv_in_ = {}; enc_levels_.clear(); enc_norm_out_ = {}; enc_conv_out_ = {}; unmapped_keys_.clear();
    if (!mmap_.open(safetensors_path, err)) return false;
    const auto all_keys = mmap_.keys();
    cfg_.total_tensors = all_keys.size();

    for (const std::string& name : all_keys) {
        const auto& t = mmap_.at(name);
        if ((t.dtype != DType::F16 && t.dtype != DType::BF16 && t.dtype != DType::F32 && t.dtype != DType::F64) ||
            name.find("comfy_quant") != std::string::npos || name.find("qweight") != std::string::npos) {
            if (err) *err = "Rejected quantized/non-float tensor in ImageVAE: " + name;
            return false;
        }
        if (cfg_.format == ImageVaeWeightFormat::Unknown && name.find("latents_") == std::string::npos)
            cfg_.format = (t.dtype == DType::F16) ? ImageVaeWeightFormat::FP16 : (t.dtype == DType::BF16) ? ImageVaeWeightFormat::BF16 : ImageVaeWeightFormat::FP32;
        cfg_.total_weight_bytes += t.nbytes();
        const bool is_bias = name.size() >= 5 && name.substr(name.size() - 5) == ".bias";
        bool mapped = true;
        size_t numel = 1;
        for (auto d : t.shape) numel *= static_cast<size_t>(d);

        if (name == "latents_mean") { cfg_.latents_mean = detail::unpack_tensor_f32(t.host_ptr, t.dtype, numel); cfg_.has_tensor_stats = true; }
        else if (name == "latents_std") { cfg_.latents_std = detail::unpack_tensor_f32(t.host_ptr, t.dtype, numel); cfg_.has_tensor_stats = true; }
        else if (name.rfind("quant_conv.", 0) == 0) detail::bind_conv(quant_conv_, t, is_bias);
        else if (name.rfind("post_quant_conv.", 0) == 0) { detail::bind_conv(post_quant_conv_, t, is_bias); if (!is_bias) cfg_.post_quant_is_2d = (t.shape.size() == 4); }
        else if (name == "decoder.register_tokens") {
            dec_register_tokens_ = t.host_ptr; dec_register_dtype_ = t.dtype;
            cfg_.num_register_tokens = static_cast<int32_t>(t.shape.empty() ? 0 : (numel / static_cast<size_t>(t.shape.back())));
        } else if (name == "decoder.mask_token") {
            dec_mask_token_ = t.host_ptr; dec_mask_dtype_ = t.dtype;
            cfg_.num_mask_tokens = static_cast<int32_t>(t.shape.empty() ? 0 : (numel / static_cast<size_t>(t.shape.back())));
        } else if (name.rfind("decoder.x_embedder.", 0) == 0) detail::bind_linear(dec_x_embedder_, t, is_bias);
        else if (name.rfind("decoder.norm_out.", 0) == 0) detail::bind_norm(dec_norm_out_, t, is_bias, 1);
        else if (name.rfind("decoder.proj_out.", 0) == 0) detail::bind_linear(dec_proj_out_, t, is_bias);
        else if (name.rfind("decoder.transformer_blocks.", 0) == 0 || name.rfind("decoder.blocks.", 0) == 0) {
            const size_t p0 = (name.rfind("decoder.transformer_blocks.", 0) == 0) ? 27 : 15;
            const size_t dot = name.find('.', p0);
            const int32_t idx = std::stoi(name.substr(p0, dot - p0));
            if (static_cast<int32_t>(dec_blocks_.size()) <= idx) dec_blocks_.resize(idx + 1);
            auto& blk = dec_blocks_[idx]; blk.layer_index = idx;
            const std::string sub = name.substr(dot + 1);
            if (sub.rfind("norm1.", 0) == 0) detail::bind_norm(blk.norm1, t, is_bias, 1);
            else if (sub.rfind("attn.to_qkv.", 0) == 0) detail::bind_linear(blk.attn_to_qkv, t, is_bias);
            else if (sub.rfind("attn.to_out.", 0) == 0) detail::bind_linear(blk.attn_to_out, t, is_bias);
            else if (sub == "scale1") { blk.scale1 = t.host_ptr; blk.scale1_dtype = t.dtype; }
            else if (sub.rfind("norm2.", 0) == 0) detail::bind_norm(blk.norm2, t, is_bias, 1);
            else if (sub.rfind("ff.w1.", 0) == 0) detail::bind_linear(blk.ff_w1, t, is_bias);
            else if (sub.rfind("ff.w2.", 0) == 0) detail::bind_linear(blk.ff_w2, t, is_bias);
            else if (sub == "scale2") { blk.scale2 = t.host_ptr; blk.scale2_dtype = t.dtype; }
            else mapped = false;
        } else if (name.rfind("encoder.conv_in.", 0) == 0) detail::bind_conv(enc_conv_in_, t, is_bias);
        else if (name.rfind("encoder.norm_out.", 0) == 0) detail::bind_norm(enc_norm_out_, t, is_bias, 32);
        else if (name.rfind("encoder.conv_out.", 0) == 0) detail::bind_conv(enc_conv_out_, t, is_bias);
        else if (name.rfind("encoder.down.", 0) == 0) {
            const size_t dot = name.find('.', 13);
            const int32_t lv = std::stoi(name.substr(13, dot - 13));
            if (static_cast<int32_t>(enc_levels_.size()) <= lv) enc_levels_.resize(lv + 1);
            auto& level = enc_levels_[lv]; level.level_index = lv;
            const std::string sub = name.substr(dot + 1);
            if (sub.rfind("downsample.", 0) == 0) { level.has_downsample = true; detail::bind_conv(level.downsample_conv, t, is_bias, 2, 2); }
            else if (sub.rfind("block.", 0) == 0) {
                const size_t bd = sub.find('.', 6);
                const int32_t bi = std::stoi(sub.substr(6, bd - 6));
                if (static_cast<int32_t>(level.blocks.size()) <= bi) level.blocks.resize(bi + 1);
                auto& rb = level.blocks[bi]; rb.level_index = lv; rb.block_index = bi;
                const std::string rsub = sub.substr(bd + 1);
                if (rsub.rfind("norm1.", 0) == 0) detail::bind_norm(rb.norm1, t, is_bias, 32);
                else if (rsub.rfind("conv1.", 0) == 0) detail::bind_conv(rb.conv1, t, is_bias);
                else if (rsub.rfind("norm2.", 0) == 0) detail::bind_norm(rb.norm2, t, is_bias, 32);
                else if (rsub.rfind("conv2.", 0) == 0) detail::bind_conv(rb.conv2, t, is_bias);
                else if (rsub.rfind("nin_shortcut.", 0) == 0) { rb.has_nin_shortcut = true; detail::bind_conv(rb.nin_shortcut, t, is_bias); }
                else mapped = false;
            } else mapped = false;
        } else mapped = false;
        if (mapped) ++cfg_.mapped_tensors; else unmapped_keys_.push_back(name);
    }

    cfg_.embed_dim = post_quant_conv_.in_channels; cfg_.z_channels = post_quant_conv_.out_channels;
    cfg_.decoder_layers = static_cast<int32_t>(dec_blocks_.size()); cfg_.decoder_dim = dec_x_embedder_.out_features;
    cfg_.decoder_head_dim = (cfg_.decoder_dim >= 64 && cfg_.decoder_dim % 64 == 0) ? 64 : std::max(1, cfg_.decoder_dim);
    cfg_.decoder_heads = (cfg_.decoder_head_dim > 0) ? (cfg_.decoder_dim / cfg_.decoder_head_dim) : 0;
    cfg_.rope_rot_dim = cfg_.decoder_head_dim / 2;
    cfg_.decoder_ffn_inner = dec_blocks_.empty() ? 0 : (dec_blocks_[0].ff_w1.out_features / 2);
    cfg_.out_channels = (enc_conv_in_.in_channels > 0) ? enc_conv_in_.in_channels : 3;
    cfg_.patch_size_t = (cfg_.z_channels > 0) ? std::max(1, dec_x_embedder_.in_features / cfg_.z_channels) : 1;
    const int32_t area = (cfg_.out_channels * cfg_.patch_size_t > 0) ? (dec_proj_out_.out_features / (cfg_.out_channels * cfg_.patch_size_t)) : 0;
    cfg_.patch_size = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(std::max(1, area)))));
    cfg_.encoder_in_channels = enc_conv_in_.in_channels; cfg_.encoder_base_ch = enc_conv_in_.out_channels;
    cfg_.encoder_out_ch = enc_conv_out_.out_channels; cfg_.encoder_num_levels = static_cast<int32_t>(enc_levels_.size());
    for (const auto& lv : enc_levels_) { cfg_.encoder_total_res_blocks += static_cast<int32_t>(lv.blocks.size()); if (lv.has_downsample) ++cfg_.encoder_num_downsamples; }
    if (!cfg_.has_tensor_stats) {
        const auto& meta = mmap_.metadata();
        auto im = meta.find("latents_mean"), is = meta.find("latents_std");
        if (im != meta.end() && is != meta.end() && detail::parse_float_array_json(im->second, cfg_.latents_mean) &&
            detail::parse_float_array_json(is->second, cfg_.latents_std)) cfg_.has_metadata_stats = true;
        else if (cfg_.embed_dim == 24) {
            cfg_.latents_mean.assign(kDefaultLatentsMean.begin(), kDefaultLatentsMean.end());
            cfg_.latents_std.assign(kDefaultLatentsStd.begin(), kDefaultLatentsStd.end());
        } else { cfg_.latents_mean.assign(cfg_.embed_dim, 0.0f); cfg_.latents_std.assign(cfg_.embed_dim, 1.0f); }
    }
    return cfg_.decoder_layers > 0 && cfg_.decoder_dim > 0 && cfg_.patch_size > 0;
}

H3ImageVaeVramBudget H3ImageVAE::estimate_vram_budget(int32_t max_pixel_h, int32_t max_pixel_w, int32_t max_tile_batch) const {
    H3ImageVaeVramBudget b{};
    const size_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, P = std::max(1, cfg_.patch_size);
    const size_t Z = cfg_.z_channels, E = cfg_.embed_dim, PO = dec_proj_out_.out_features;
    b.decoder_weights_bytes = detail::align256(E * 4) * 2 + detail::align256(Z * E * 4) + detail::align256(Z * 4)
        + detail::align256(cfg_.num_register_tokens * D * 2) + detail::align256(D * dec_x_embedder_.in_features * 2) + detail::align256(D * 2)
        + detail::align256(D * 2) * 2 + detail::align256(PO * D * 2) + detail::align256(PO * 2)
        + static_cast<size_t>(cfg_.decoder_layers) * (detail::align256(D * 2) * 4 + detail::align256(3 * D * D * 2) + detail::align256(3 * D * 2)
            + detail::align256(D * D * 2) + detail::align256(D * 2) + detail::align256(2 * F * D * 2) + detail::align256(2 * F * 2)
            + detail::align256(D * F * 2) + detail::align256(D * 2));
    const size_t tile_px_cap = static_cast<size_t>(
        std::clamp<int32_t>(std::max<int32_t>(cfg_.tile_size, 512), static_cast<int32_t>(P), 512));
    const size_t eff_h = static_cast<size_t>(std::max<int32_t>(max_pixel_h, static_cast<int32_t>(P)));
    const size_t eff_w = static_cast<size_t>(std::max<int32_t>(max_pixel_w, static_cast<int32_t>(P)));
    const size_t tlh = std::max<size_t>(1, std::min<size_t>(eff_h, tile_px_cap) / P);
    const size_t tlw = std::max<size_t>(1, std::min<size_t>(eff_w, tile_px_cap) / P);
    const size_t S = tlh * tlw + static_cast<size_t>(cfg_.num_register_tokens) + 1ULL;
    const size_t M = static_cast<size_t>(std::max<int32_t>(max_tile_batch, 1)) * S;
    b.activation_bytes = detail::align256((eff_h / P) * (eff_w / P) * E * 4) + detail::align256(M * Z * 2)
        + detail::align256(M * D * 2) * 5 + detail::align256(M * 3 * D * 2) + detail::align256(M * 2 * F * 2)
        + detail::align256(M * F * 2) + detail::align256(M * PO * 2) + detail::align256(S * (cfg_.rope_rot_dim / 2) * 4) * 2;
    const size_t tile_chw = 3ULL * (tlh * P) * (tlw * P);
    const size_t strip_chw = 3ULL * (tlh * P) * eff_w;
    const size_t full_px = 3ULL * eff_h * eff_w;
    b.tile_canvas_bytes = detail::align256(tile_chw * 4) + detail::align256(strip_chw * 4) * 2
        + detail::align256(full_px * 4) * 3 + detail::align256(full_px);
    b.blas_workspace_bytes = 32ULL * 1024ULL * 1024ULL;
    // Add 4 MiB sub-allocation alignment cushion so all sub_allocs fit strictly inside vmm_aligned_bytes.
    b.total_requested_bytes = b.decoder_weights_bytes + b.activation_bytes + b.tile_canvas_bytes
        + b.blas_workspace_bytes + (4ULL * 1024ULL * 1024ULL);
    constexpr size_t kGran = 2ULL * 1024ULL * 1024ULL;
    b.vmm_aligned_bytes = (b.total_requested_bytes + kGran - 1) & ~(kGran - 1);
    return b;
}

} // namespace r9700::image_vae
