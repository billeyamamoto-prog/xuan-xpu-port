#include "h3_controlnet.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <set>
#include <sstream>

namespace r9700::h3 {

namespace {

size_t align_up(size_t val, size_t alignment) {
    if (alignment == 0) {
        return val;
    }
    const size_t rem = val % alignment;
    return rem == 0 ? val : (val + (alignment - rem));
}

float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u32 = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u32, sizeof(float));
    return out;
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

int64_t shape_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return 0;
    }
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) {
            return 0;
        }
        n *= d;
    }
    return n;
}

size_t dtype_elem_bytes(DType dt) {
    switch (dt) {
        case DType::F32:
            return 4;
        case DType::BF16:
        case DType::F16:
            return 2;
        default:
            return 2;
    }
}

bool decode_tensor_to_f32(
    const SafetensorEntry& entry,
    const std::string& name,
    std::vector<float>* out,
    std::string* err) {
    const int64_t numel = shape_numel(entry.shape);
    if (numel <= 0 || entry.host_ptr == nullptr) {
        if (err) {
            *err = "Invalid or empty tensor entry: " + name;
        }
        return false;
    }
    const size_t count = static_cast<size_t>(numel);
    out->resize(count);

    if (entry.dtype == DType::F32) {
        if (entry.nbytes() < count * sizeof(float)) {
            if (err) *err = "Truncated F32 tensor: " + name;
            return false;
        }
        std::memcpy(out->data(), entry.host_ptr, count * sizeof(float));
        return true;
    }
    if (entry.dtype == DType::BF16) {
        if (entry.nbytes() < count * sizeof(uint16_t)) {
            if (err) *err = "Truncated BF16 tensor: " + name;
            return false;
        }
        const auto* src = static_cast<const uint16_t*>(entry.host_ptr);
        for (size_t i = 0; i < count; ++i) {
            (*out)[i] = bf16_bits_to_f32(src[i]);
        }
        return true;
    }
    if (entry.dtype == DType::F16) {
        if (entry.nbytes() < count * sizeof(uint16_t)) {
            if (err) *err = "Truncated F16 tensor: " + name;
            return false;
        }
        const auto* src = static_cast<const uint16_t*>(entry.host_ptr);
        for (size_t i = 0; i < count; ++i) {
            (*out)[i] = fp16_bits_to_f32(src[i]);
        }
        return true;
    }

    if (err) {
        *err = "Unsupported dtype for lossless ControlNet load on tensor: " + name;
    }
    return false;
}

std::string strip_known_model_prefix(const std::string& key) {
    static const char* kPrefixes[] = {
        "model.diffusion_model.",
        "diffusion_model.",
        "controlnet.",
        "model."
    };
    for (const char* p : kPrefixes) {
        const size_t plen = std::strlen(p);
        if (key.compare(0, plen, p) == 0) {
            return key.substr(plen);
        }
    }
    return key;
}

bool parse_prefixed_index(
    const std::string& norm_key,
    const std::string& prefix,
    int* out_idx,
    std::string* out_rest) {
    if (norm_key.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    const size_t start = prefix.size();
    const size_t dot = norm_key.find('.', start);
    if (dot == std::string::npos || dot == start) {
        return false;
    }
    int val = 0;
    for (size_t i = start; i < dot; ++i) {
        const unsigned char c = static_cast<unsigned char>(norm_key[i]);
        if (!std::isdigit(c)) {
            return false;
        }
        val = val * 10 + static_cast<int>(c - '0');
    }
    *out_idx = val;
    *out_rest = norm_key.substr(dot + 1);
    return true;
}

bool parse_int_list_metadata(const std::string& text, std::vector<int>* out) {
    out->clear();
    std::string cleaned;
    cleaned.reserve(text.size());
    for (char c : text) {
        if (c == '[' || c == ']' || c == ',') {
            cleaned.push_back(' ');
        } else {
            cleaned.push_back(c);
        }
    }
    std::istringstream iss(cleaned);
    int v = 0;
    while (iss >> v) {
        out->push_back(v);
    }
    return !out->empty();
}

int parse_positive_meta_int(
    const std::unordered_map<std::string, std::string>& meta,
    const std::string& key) {
    auto it = meta.find(key);
    if (it == meta.end() || it->second.empty()) {
        return 0;
    }
    char* endptr = nullptr;
    const long val = std::strtol(it->second.c_str(), &endptr, 10);
    if (endptr == it->second.c_str() || val <= 0) {
        return 0;
    }
    return static_cast<int>(val);
}

const SafetensorEntry* find_first_matching_key(
    const SafetensorsMmap& st,
    const std::unordered_map<std::string, std::string>& norm_to_raw,
    std::initializer_list<std::string> candidates,
    std::string* matched_raw = nullptr) {
    for (const std::string& cand : candidates) {
        auto it = norm_to_raw.find(cand);
        if (it != norm_to_raw.end() && st.has(it->second)) {
            if (matched_raw) *matched_raw = it->second;
            return &st.at(it->second);
        }
    }
    return nullptr;
}

float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

float gelu_exact_scalar(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

// y[m, n] = bias[n] + sum_k x[m, k] * w[n, k], where w is [N, K] row-major.
void linear_forward_cpu(
    const float* x,
    int64_t M,
    int K,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    int N,
    float* y) {
    const bool has_bias = (static_cast<int>(bias.size()) == N);
    for (int64_t m = 0; m < M; ++m) {
        const float* x_row = x + m * static_cast<int64_t>(K);
        float* y_row = y + m * static_cast<int64_t>(N);
        for (int n = 0; n < N; ++n) {
            const float* w_row = weight.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
            double acc = has_bias ? static_cast<double>(bias[static_cast<size_t>(n)]) : 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_row[k]) * static_cast<double>(w_row[k]);
            }
            y_row[n] = static_cast<float>(acc);
        }
    }
}

void layernorm_adaln_cpu(
    const float* x,
    int64_t seq_len,
    int hidden_dim,
    const std::vector<float>& shift,
    const std::vector<float>& scale,
    float* out,
    float eps = 1e-6f) {
    for (int64_t s = 0; s < seq_len; ++s) {
        const float* row = x + s * hidden_dim;
        float* out_row = out + s * hidden_dim;
        double mean = 0.0;
        for (int d = 0; d < hidden_dim; ++d) {
            mean += static_cast<double>(row[d]);
        }
        mean /= static_cast<double>(hidden_dim);

        double var = 0.0;
        for (int d = 0; d < hidden_dim; ++d) {
            const double diff = static_cast<double>(row[d]) - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(hidden_dim);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));

        for (int d = 0; d < hidden_dim; ++d) {
            const float normed = static_cast<float>((static_cast<double>(row[d]) - mean) * inv_std);
            const float sc = 1.0f + scale[static_cast<size_t>(d)];
            const float sh = shift[static_cast<size_t>(d)];
            out_row[d] = normed * sc + sh;
        }
    }
}

void apply_rmsnorm_cpu(
    float* vec,
    int64_t seq_len,
    int hidden_dim,
    int head_dim,
    const std::vector<float>& weight,
    float eps = 1e-6f) {
    if (weight.empty()) {
        return;
    }
    if (static_cast<int>(weight.size()) == hidden_dim) {
        for (int64_t s = 0; s < seq_len; ++s) {
            float* row = vec + s * hidden_dim;
            double ms = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                ms += static_cast<double>(row[d]) * static_cast<double>(row[d]);
            }
            ms /= static_cast<double>(hidden_dim);
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(ms + static_cast<double>(eps)));
            for (int d = 0; d < hidden_dim; ++d) {
                row[d] = row[d] * inv_rms * weight[static_cast<size_t>(d)];
            }
        }
    } else if (static_cast<int>(weight.size()) == head_dim && head_dim > 0) {
        const int num_heads = hidden_dim / head_dim;
        for (int64_t s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_heads; ++h) {
                float* hptr = vec + (s * num_heads + h) * head_dim;
                double ms = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    ms += static_cast<double>(hptr[d]) * static_cast<double>(hptr[d]);
                }
                ms /= static_cast<double>(head_dim);
                const float inv_rms = static_cast<float>(1.0 / std::sqrt(ms + static_cast<double>(eps)));
                for (int d = 0; d < head_dim; ++d) {
                    hptr[d] = hptr[d] * inv_rms * weight[static_cast<size_t>(d)];
                }
            }
        }
    }
}

void multihead_self_attention_cpu(
    const float* q,
    const float* k,
    const float* v,
    int64_t seq_len,
    int num_heads,
    int head_dim,
    float* attn_out) {
    const int hidden_dim = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<size_t>(seq_len));

    for (int h = 0; h < num_heads; ++h) {
        const int h_offset = h * head_dim;
        for (int64_t qi = 0; qi < seq_len; ++qi) {
            const float* q_vec = q + qi * hidden_dim + h_offset;
            float max_score = -1e30f;
            for (int64_t ki = 0; ki < seq_len; ++ki) {
                const float* k_vec = k + ki * hidden_dim + h_offset;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_vec[d]);
                }
                const float sc = static_cast<float>(dot) * scale;
                scores[static_cast<size_t>(ki)] = sc;
                if (sc > max_score) {
                    max_score = sc;
                }
            }

            double sum_exp = 0.0;
            for (int64_t ki = 0; ki < seq_len; ++ki) {
                const float p = std::exp(scores[static_cast<size_t>(ki)] - max_score);
                scores[static_cast<size_t>(ki)] = p;
                sum_exp += static_cast<double>(p);
            }
            const float inv_sum = static_cast<float>(1.0 / sum_exp);

            float* out_vec = attn_out + qi * hidden_dim + h_offset;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int64_t ki = 0; ki < seq_len; ++ki) {
                    const float prob = scores[static_cast<size_t>(ki)] * inv_sum;
                    const float* v_vec = v + ki * hidden_dim + h_offset;
                    acc += static_cast<double>(prob) * static_cast<double>(v_vec[d]);
                }
                out_vec[d] = static_cast<float>(acc);
            }
        }
    }
}

bool patchify_cthw_volume(
    const ControlBranchCondition& cond,
    const ControlNetProbedSpec& spec,
    int64_t expected_seq_len,
    std::vector<float>* out_tokens,
    std::string* err) {
    if (cond.t_dim <= 0 || cond.h_dim <= 0 || cond.w_dim <= 0) {
        if (err) *err = "Spatial conditioning dimensions (t_dim, h_dim, w_dim) must be > 0";
        return false;
    }
    if (cond.t_dim % spec.patch_t != 0 ||
        cond.h_dim % spec.patch_h != 0 ||
        cond.w_dim % spec.patch_w != 0) {
        if (err) *err = "Spatial conditioning volume not divisible by patch size";
        return false;
    }
    const int gt = cond.t_dim / spec.patch_t;
    const int gh = cond.h_dim / spec.patch_h;
    const int gw = cond.w_dim / spec.patch_w;
    const int64_t tokens = static_cast<int64_t>(gt) * gh * gw;
    if (tokens != expected_seq_len) {
        if (err) *err = "Patchified token count mismatch against seq_len";
        return false;
    }
    const size_t expected_elems =
        static_cast<size_t>(spec.in_channels) * cond.t_dim * cond.h_dim * cond.w_dim;
    if (cond.spatial_cthw.size() != expected_elems) {
        if (err) *err = "spatial_cthw size mismatch against [in_channels, T, H, W]";
        return false;
    }

    out_tokens->assign(static_cast<size_t>(expected_seq_len) * spec.patch_in_dim, 0.0f);
    for (int it = 0; it < gt; ++it) {
        for (int ih = 0; ih < gh; ++ih) {
            for (int iw = 0; iw < gw; ++iw) {
                const int64_t s = (static_cast<int64_t>(it) * gh + ih) * gw + iw;
                float* dst = out_tokens->data() + s * spec.patch_in_dim;
                int p_idx = 0;
                for (int c = 0; c < spec.in_channels; ++c) {
                    for (int dt = 0; dt < spec.patch_t; ++dt) {
                        const int t = it * spec.patch_t + dt;
                        for (int dh = 0; dh < spec.patch_h; ++dh) {
                            const int h = ih * spec.patch_h + dh;
                            for (int dw = 0; dw < spec.patch_w; ++dw) {
                                const int w = iw * spec.patch_w + dw;
                                const size_t src_idx =
                                    (((static_cast<size_t>(c) * cond.t_dim + t) * cond.h_dim + h) *
                                     cond.w_dim) +
                                    w;
                                dst[p_idx++] = cond.spatial_cthw[src_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

const char* control_mode_name(ControlMode mode) {
    switch (mode) {
        case ControlMode::Canny:
            return "canny";
        case ControlMode::Depth:
            return "depth";
        case ControlMode::Pose:
            return "pose";
        case ControlMode::Tile:
            return "tile";
        case ControlMode::Inpaint:
            return "inpaint";
        default:
            return "unknown";
    }
}

bool parse_control_mode(const std::string& name, ControlMode* out_mode) {
    std::string lower;
    lower.reserve(name.size());
    for (char c : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "canny") {
        if (out_mode) *out_mode = ControlMode::Canny;
        return true;
    }
    if (lower == "depth") {
        if (out_mode) *out_mode = ControlMode::Depth;
        return true;
    }
    if (lower == "pose" || lower == "openpose" || lower == "dwpose") {
        if (out_mode) *out_mode = ControlMode::Pose;
        return true;
    }
    if (lower == "tile" || lower == "upscale") {
        if (out_mode) *out_mode = ControlMode::Tile;
        return true;
    }
    if (lower == "inpaint" || lower == "mask") {
        if (out_mode) *out_mode = ControlMode::Inpaint;
        return true;
    }
    return false;
}

void ControlResidualTable::clear() {
    seq_len = 0;
    hidden_dim = 0;
    block_residuals.clear();
}

bool ControlResidualTable::has_block(int main_block_idx) const {
    return block_residuals.find(main_block_idx) != block_residuals.end();
}

const std::vector<float>* ControlResidualTable::find(int main_block_idx) const {
    auto it = block_residuals.find(main_block_idx);
    return it == block_residuals.end() ? nullptr : &it->second;
}

void ControlResidualTable::accumulate(
    int main_block_idx,
    std::span<const float> delta,
    float scale) {
    auto& dst = block_residuals[main_block_idx];
    if (dst.empty()) {
        dst.assign(delta.size(), 0.0f);
    }
    const size_t n = std::min(dst.size(), delta.size());
    for (size_t i = 0; i < n; ++i) {
        dst[i] += delta[i] * scale;
    }
}

bool ControlResidualTable::inject_into(
    int main_block_idx,
    std::span<float> main_hidden,
    float global_scale) const {
    const std::vector<float>* res = find(main_block_idx);
    if (res == nullptr) {
        return false;
    }
    if (res->size() != main_hidden.size()) {
        return false;
    }
    if (global_scale == 0.0f) {
        return true;
    }
    for (size_t i = 0; i < main_hidden.size(); ++i) {
        main_hidden[i] += (*res)[i] * global_scale;
    }
    return true;
}

float ControlResidualTable::max_abs_value() const {
    float max_v = 0.0f;
    for (const auto& kv : block_residuals) {
        for (float v : kv.second) {
            const float av = std::fabs(v);
            if (av > max_v) {
                max_v = av;
            }
        }
    }
    return max_v;
}

bool probe_controlnet_spec(
    const SafetensorsMmap& st,
    ControlNetProbedSpec* out_spec,
    int num_main_blocks,
    std::string* err) {
    if (out_spec == nullptr) {
        if (err) *err = "out_spec is null";
        return false;
    }
    ControlNetProbedSpec spec{};

    const auto all_keys = st.keys();
    if (all_keys.empty()) {
        if (err) *err = "Safetensors archive contains no keys";
        return false;
    }

    std::unordered_map<std::string, std::string> norm_to_raw;
    std::set<int> block_set;
    bool elem_bytes_set = false;

    for (const std::string& raw_key : all_keys) {
        const SafetensorEntry& e = st.at(raw_key);
        if (!elem_bytes_set && (e.dtype == DType::F32 || e.dtype == DType::BF16 || e.dtype == DType::F16)) {
            spec.weight_elem_bytes = dtype_elem_bytes(e.dtype);
            elem_bytes_set = true;
        }
        const std::string norm = strip_known_model_prefix(raw_key);
        norm_to_raw[norm] = raw_key;

        int bidx = -1;
        std::string rest;
        if (parse_prefixed_index(norm, "control_blocks.", &bidx, &rest)) {
            block_set.insert(bidx);
        }
    }

    if (block_set.empty()) {
        if (err) *err = "No control_blocks.<idx>.* tensors found in safetensors header";
        return false;
    }

    spec.block_indices.assign(block_set.begin(), block_set.end());
    spec.num_control_blocks = static_cast<int>(spec.block_indices.size());

    const auto& meta = st.metadata();

    // 1. Probe control_patch_embed.*
    const SafetensorEntry* patch_w = find_first_matching_key(
        st,
        norm_to_raw,
        {"control_patch_embed.weight",
         "control_patch_embed.proj.weight",
         "patch_embed_control.weight"});
    if (patch_w == nullptr) {
        if (err) *err = "Missing control_patch_embed weight tensor";
        return false;
    }

    if (patch_w->shape.size() == 5) {
        spec.hidden_dim = static_cast<int>(patch_w->shape[0]);
        spec.in_channels = static_cast<int>(patch_w->shape[1]);
        spec.patch_t = static_cast<int>(patch_w->shape[2]);
        spec.patch_h = static_cast<int>(patch_w->shape[3]);
        spec.patch_w = static_cast<int>(patch_w->shape[4]);
        spec.patch_in_dim = spec.in_channels * spec.patch_t * spec.patch_h * spec.patch_w;
    } else if (patch_w->shape.size() == 4) {
        spec.hidden_dim = static_cast<int>(patch_w->shape[0]);
        spec.in_channels = static_cast<int>(patch_w->shape[1]);
        spec.patch_t = 1;
        spec.patch_h = static_cast<int>(patch_w->shape[2]);
        spec.patch_w = static_cast<int>(patch_w->shape[3]);
        spec.patch_in_dim = spec.in_channels * spec.patch_h * spec.patch_w;
    } else if (patch_w->shape.size() == 2) {
        spec.hidden_dim = static_cast<int>(patch_w->shape[0]);
        spec.patch_in_dim = static_cast<int>(patch_w->shape[1]);
        const int meta_pt = parse_positive_meta_int(meta, "patch_t");
        const int meta_ph = parse_positive_meta_int(meta, "patch_h");
        const int meta_pw = parse_positive_meta_int(meta, "patch_w");
        const int meta_ic = parse_positive_meta_int(meta, "in_channels");
        if (meta_ic > 0 && spec.patch_in_dim % meta_ic == 0) {
            spec.in_channels = meta_ic;
            spec.patch_t = meta_pt > 0 ? meta_pt : 1;
            const int rem = spec.patch_in_dim / (spec.in_channels * spec.patch_t);
            if (meta_ph > 0 && meta_pw > 0 && meta_ph * meta_pw == rem) {
                spec.patch_h = meta_ph;
                spec.patch_w = meta_pw;
            } else {
                const int sq = static_cast<int>(std::round(std::sqrt(static_cast<double>(rem))));
                if (sq > 0 && sq * sq == rem) {
                    spec.patch_h = sq;
                    spec.patch_w = sq;
                } else {
                    spec.patch_h = 1;
                    spec.patch_w = rem;
                }
            }
        } else if (meta_pt > 0 && meta_ph > 0 && meta_pw > 0 &&
                   spec.patch_in_dim % (meta_pt * meta_ph * meta_pw) == 0) {
            spec.patch_t = meta_pt;
            spec.patch_h = meta_ph;
            spec.patch_w = meta_pw;
            spec.in_channels = spec.patch_in_dim / (meta_pt * meta_ph * meta_pw);
        } else {
            spec.patch_t = 1;
            spec.patch_h = 1;
            spec.patch_w = 1;
            spec.in_channels = spec.patch_in_dim;
        }
    } else {
        if (err) *err = "Unsupported control_patch_embed.weight rank";
        return false;
    }

    // 2. Probe before_proj.*
    const SafetensorEntry* before_w = find_first_matching_key(
        st, norm_to_raw, {"before_proj.weight", "control_before_proj.weight"});
    if (before_w != nullptr) {
        if (before_w->shape.size() != 2 || static_cast<int>(before_w->shape[0]) != spec.hidden_dim) {
            if (err) *err = "before_proj.weight shape incompatible with hidden_dim";
            return false;
        }
        spec.has_before_proj = true;
    }

    // 3. Probe Union conditioning embedding (Canny/Depth/Pose/Tile/Inpaint)
    const SafetensorEntry* union_w = find_first_matching_key(
        st,
        norm_to_raw,
        {"control_union_embed.weight",
         "union_cond_embed.weight",
         "control_type_embed.weight",
         "control_patch_embed.union_embed.weight"});
    if (union_w != nullptr) {
        if (union_w->shape.size() != 2 || static_cast<int>(union_w->shape[1]) != spec.hidden_dim) {
            if (err) *err = "Union embedding shape must be [num_modes, hidden_dim]";
            return false;
        }
        spec.has_union_embed = true;
        spec.num_union_modes = static_cast<int>(union_w->shape[0]);
        uint32_t mask = 0;
        const int capped = std::min(spec.num_union_modes, 31);
        for (int m = 0; m < capped; ++m) {
            mask |= (1u << static_cast<uint32_t>(m));
        }
        spec.supported_union_mask = mask;
    } else {
        spec.has_union_embed = false;
        spec.num_union_modes = static_cast<int>(ControlMode::Count);
        spec.supported_union_mask = 0x1Fu;
    }

    // 4. Probe first control block internal dimensions (unpruned 6-way AdaLN, QKV, FFN)
    const std::string b0 = "control_blocks." + std::to_string(spec.block_indices[0]) + ".";
    const SafetensorEntry* adaln_w = find_first_matching_key(
        st,
        norm_to_raw,
        {b0 + "adaln.weight",
         b0 + "adaln_modulation.1.weight",
         b0 + "adaLN_modulation.1.weight"});
    const SafetensorEntry* sst = find_first_matching_key(
        st, norm_to_raw, {b0 + "scale_shift_table", b0 + "modulation"});

    if (adaln_w == nullptr && sst == nullptr) {
        if (err) *err = "Missing unpruned AdaLN weights in " + b0;
        return false;
    }
    if (adaln_w != nullptr) {
        if (adaln_w->shape.size() != 2 ||
            static_cast<int>(adaln_w->shape[0]) != 6 * spec.hidden_dim) {
            if (err) {
                *err = "AdaLN weight must be unpruned [6 * hidden_dim, cond_dim] in " + b0;
            }
            return false;
        }
        spec.cond_dim = static_cast<int>(adaln_w->shape[1]);
    } else {
        const int64_t sst_numel = shape_numel(sst->shape);
        if (sst_numel != static_cast<int64_t>(6) * spec.hidden_dim) {
            if (err) {
                *err = "scale_shift_table must have unpruned 6 * hidden_dim elements in " + b0;
            }
            return false;
        }
        spec.cond_dim = 6 * spec.hidden_dim;
    }

    const SafetensorEntry* norm_q = find_first_matching_key(
        st,
        norm_to_raw,
        {b0 + "attn.norm_q.weight", b0 + "self_attn.q_norm.weight", b0 + "norm_q.weight"});
    if (norm_q != nullptr) {
        spec.has_qk_norm = true;
    }

    const int meta_heads = parse_positive_meta_int(meta, "num_heads");
    const int meta_head_dim = parse_positive_meta_int(meta, "head_dim");
    if (meta_heads > 0 && spec.hidden_dim % meta_heads == 0) {
        spec.num_heads = meta_heads;
        spec.head_dim = spec.hidden_dim / meta_heads;
    } else if (meta_head_dim > 0 && spec.hidden_dim % meta_head_dim == 0) {
        spec.head_dim = meta_head_dim;
        spec.num_heads = spec.hidden_dim / meta_head_dim;
    } else if (norm_q != nullptr && norm_q->shape.size() == 1 &&
               norm_q->shape[0] > 0 && norm_q->shape[0] < spec.hidden_dim &&
               spec.hidden_dim % static_cast<int>(norm_q->shape[0]) == 0) {
        spec.head_dim = static_cast<int>(norm_q->shape[0]);
        spec.num_heads = spec.hidden_dim / spec.head_dim;
    } else {
        static const int kPreferredHeadDims[] = {128, 64, 32, 16, 8, 4};
        spec.head_dim = spec.hidden_dim;
        spec.num_heads = 1;
        for (int hd : kPreferredHeadDims) {
            if (spec.hidden_dim >= hd && spec.hidden_dim % hd == 0) {
                spec.head_dim = hd;
                spec.num_heads = spec.hidden_dim / hd;
                break;
            }
        }
    }

    const SafetensorEntry* ffn_gate = find_first_matching_key(
        st,
        norm_to_raw,
        {b0 + "ffn.gate.weight", b0 + "mlp.gate_proj.weight", b0 + "ffn.w1.weight"});
    const SafetensorEntry* ffn_up = find_first_matching_key(
        st,
        norm_to_raw,
        {b0 + "ffn.up.weight",
         b0 + "mlp.up_proj.weight",
         b0 + "ffn.w3.weight",
         b0 + "ffn.fc1.weight",
         b0 + "mlp.0.weight"});
    if (ffn_up == nullptr || ffn_up->shape.size() != 2) {
        if (err) *err = "Missing FFN up projection weight in " + b0;
        return false;
    }
    spec.ffn_is_swiglu = (ffn_gate != nullptr);
    spec.ffn_dim = static_cast<int>(ffn_up->shape[0]);

    // 5. Probe after_proj.*
    const std::string i0_str = "0";
    const std::string b0_idx_str = std::to_string(spec.block_indices[0]);
    const SafetensorEntry* after_w = find_first_matching_key(
        st,
        norm_to_raw,
        {"after_proj." + i0_str + ".weight",
         "after_proj." + b0_idx_str + ".weight",
         b0 + "after_proj.weight",
         "control_after_proj." + i0_str + ".weight"});
    if (after_w == nullptr || after_w->shape.size() != 2 ||
        static_cast<int>(after_w->shape[1]) != spec.hidden_dim) {
        if (err) *err = "Missing or invalid after_proj weight for first control block";
        return false;
    }
    spec.out_hidden_dim = static_cast<int>(after_w->shape[0]);

    // 6. Build injection_block_map
    std::vector<int> parsed_map;
    auto meta_map_it = meta.find("control_injection_map");
    if (meta_map_it == meta.end()) {
        meta_map_it = meta.find("control_layers");
    }
    if (meta_map_it != meta.end() &&
        parse_int_list_metadata(meta_map_it->second, &parsed_map) &&
        static_cast<int>(parsed_map.size()) == spec.num_control_blocks) {
        spec.injection_block_map = std::move(parsed_map);
    } else if (num_main_blocks > 0 && num_main_blocks >= spec.num_control_blocks) {
        const int stride = std::max(1, num_main_blocks / spec.num_control_blocks);
        spec.injection_block_map.resize(static_cast<size_t>(spec.num_control_blocks));
        for (int i = 0; i < spec.num_control_blocks; ++i) {
            spec.injection_block_map[static_cast<size_t>(i)] = i * stride;
        }
    } else {
        spec.injection_block_map = spec.block_indices;
    }

    *out_spec = std::move(spec);
    return true;
}

bool probe_controlnet_spec_from_file(
    const std::string& path,
    ControlNetProbedSpec* out_spec,
    int num_main_blocks,
    std::string* err) {
    SafetensorsMmap st;
    if (!st.open(path, err)) {
        return false;
    }
    return probe_controlnet_spec(st, out_spec, num_main_blocks, err);
}

Vmm1BlockBudgetPlan plan_1block_vmm_budget(
    const ControlNetProbedSpec& spec,
    const VmmBudgetConfig& cfg) {
    Vmm1BlockBudgetPlan plan{};
    const size_t page = cfg.vmm_page_bytes > 0 ? cfg.vmm_page_bytes : (2ULL * 1024ULL * 1024ULL);
    const size_t wb = spec.weight_elem_bytes > 0 ? spec.weight_elem_bytes : 2;
    const size_t ab = cfg.activation_elem_bytes > 0 ? cfg.activation_elem_bytes : 2;
    const size_t D = static_cast<size_t>(std::max(spec.hidden_dim, 1));
    const size_t D_out = static_cast<size_t>(std::max(spec.out_hidden_dim, spec.hidden_dim));
    const size_t P = static_cast<size_t>(std::max(spec.patch_in_dim, 1));
    const size_t F = static_cast<size_t>(std::max(spec.ffn_dim, spec.hidden_dim));
    const size_t C_cond = static_cast<size_t>(std::max(spec.cond_dim, 1));
    const size_t S = static_cast<size_t>(std::max<int64_t>(cfg.seq_len, 1));

    // Resident stem: control_patch_embed + optional union_embed + optional before_proj
    size_t stem_elems = D * P + D;
    if (spec.has_union_embed) {
        stem_elems += static_cast<size_t>(std::max(spec.num_union_modes, 1)) * D;
    }
    if (spec.has_before_proj) {
        stem_elems += D * D_out + D;
    }
    plan.resident_stem_bytes = align_up(stem_elems * wb, page);

    // Single control block weights (unpruned 6-way AdaLN + QKVO + QK norm + FFN + after_proj)
    const size_t adaln_elems = 6 * D * C_cond + 12 * D;
    const size_t attn_elems = 4 * (D * D + D) + (spec.has_qk_norm ? 2 * D : 0);
    const size_t ffn_elems = spec.ffn_is_swiglu
                                 ? (3 * D * F + 2 * F + D)
                                 : (2 * D * F + F + D);
    const size_t after_elems = D_out * D + D_out;
    const size_t one_block_raw_bytes = (adaln_elems + attn_elems + ffn_elems + after_elems) * wb;
    plan.single_block_slot_bytes = align_up(one_block_raw_bytes, page);

    const int num_slots = cfg.prefetch_double_buffer ? 2 : 1;
    const int effective_slots = std::min(std::max(spec.num_control_blocks, 1), num_slots);
    plan.rotating_vmm_pool_bytes = static_cast<size_t>(effective_slots) * plan.single_block_slot_bytes;

    // Single-block reusable activation workspace (stream h + norm + QKV + attn_out + SwiGLU buffers)
    const size_t act_elems = S * (6 * D + (spec.ffn_is_swiglu ? 2 * F : F));
    plan.activation_scratch_bytes = align_up(act_elems * ab, page);

    // Residual injection table across unique mapped main blocks
    std::set<int> unique_targets(spec.injection_block_map.begin(), spec.injection_block_map.end());
    const size_t num_targets = unique_targets.empty()
                                   ? static_cast<size_t>(std::max(spec.num_control_blocks, 1))
                                   : unique_targets.size();
    plan.residual_table_bytes = align_up(num_targets * S * D_out * ab, page);

    plan.peak_controlnet_vram_bytes =
        plan.resident_stem_bytes +
        plan.rotating_vmm_pool_bytes +
        plan.activation_scratch_bytes +
        plan.residual_table_bytes;

    const size_t all_blocks_bytes =
        static_cast<size_t>(std::max(spec.num_control_blocks, 1)) * plan.single_block_slot_bytes;
    plan.naive_all_blocks_vram_bytes =
        plan.resident_stem_bytes +
        all_blocks_bytes +
        plan.activation_scratch_bytes +
        plan.residual_table_bytes;

    plan.saved_vram_bytes =
        plan.naive_all_blocks_vram_bytes > plan.peak_controlnet_vram_bytes
            ? (plan.naive_all_blocks_vram_bytes - plan.peak_controlnet_vram_bytes)
            : 0;

    plan.available_after_main_bytes =
        cfg.total_vram_bytes > cfg.main_model_vram_bytes
            ? (cfg.total_vram_bytes - cfg.main_model_vram_bytes)
            : 0;

    plan.safety_margin_after_peak_bytes =
        plan.available_after_main_bytes > plan.peak_controlnet_vram_bytes
            ? (plan.available_after_main_bytes - plan.peak_controlnet_vram_bytes)
            : 0;

    plan.fits_r9700_budget =
        (cfg.main_model_vram_bytes + plan.peak_controlnet_vram_bytes + cfg.min_safety_headroom_bytes <=
         cfg.total_vram_bytes);

    plan.rotation_schedule.reserve(static_cast<size_t>(spec.num_control_blocks));
    for (int i = 0; i < spec.num_control_blocks; ++i) {
        VmmBlockRotationStep step{};
        step.step_index = i;
        step.control_block_idx = spec.block_indices[static_cast<size_t>(i)];
        step.target_main_block_idx =
            i < static_cast<int>(spec.injection_block_map.size())
                ? spec.injection_block_map[static_cast<size_t>(i)]
                : step.control_block_idx;
        step.vmm_slot_id = i % effective_slots;
        step.evicted_control_block_idx =
            (i >= effective_slots)
                ? spec.block_indices[static_cast<size_t>(i - effective_slots)]
                : -1;
        step.vmm_slot_offset_bytes =
            static_cast<size_t>(step.vmm_slot_id) * plan.single_block_slot_bytes;
        step.mapped_bytes = plan.single_block_slot_bytes;
        plan.rotation_schedule.push_back(step);
    }

    return plan;
}

bool H3ControlNetEngine::load_from_mmap(
    const SafetensorsMmap& st,
    int num_main_blocks,
    std::string* err) {
    ControlNetProbedSpec probed{};
    if (!probe_controlnet_spec(st, &probed, num_main_blocks, err)) {
        return false;
    }

    std::unordered_map<std::string, std::string> norm_to_raw;
    for (const std::string& raw_key : st.keys()) {
        norm_to_raw[strip_known_model_prefix(raw_key)] = raw_key;
    }

    auto load_req = [&](std::initializer_list<std::string> cands,
                        std::vector<float>* dst,
                        const char* desc) -> bool {
        std::string raw_name;
        const SafetensorEntry* e = find_first_matching_key(st, norm_to_raw, cands, &raw_name);
        if (e == nullptr) {
            if (err) *err = std::string("Missing required tensor (") + desc + ")";
            return false;
        }
        return decode_tensor_to_f32(*e, raw_name, dst, err);
    };

    auto load_opt = [&](std::initializer_list<std::string> cands,
                        std::vector<float>* dst) -> bool {
        std::string raw_name;
        const SafetensorEntry* e = find_first_matching_key(st, norm_to_raw, cands, &raw_name);
        if (e == nullptr) {
            dst->clear();
            return true;
        }
        return decode_tensor_to_f32(*e, raw_name, dst, err);
    };

    if (!load_req(
            {"control_patch_embed.weight",
             "control_patch_embed.proj.weight",
             "patch_embed_control.weight"},
            &patch_embed_weight_,
            "control_patch_embed.weight")) {
        return false;
    }
    if (!load_opt(
            {"control_patch_embed.bias",
             "control_patch_embed.proj.bias",
             "patch_embed_control.bias"},
            &patch_embed_bias_)) {
        return false;
    }

    if (!load_opt(
            {"control_union_embed.weight",
             "union_cond_embed.weight",
             "control_type_embed.weight",
             "control_patch_embed.union_embed.weight"},
            &union_embed_weight_)) {
        return false;
    }

    if (!load_opt(
            {"before_proj.weight", "control_before_proj.weight"},
            &before_proj_weight_)) {
        return false;
    }
    if (!load_opt(
            {"before_proj.bias", "control_before_proj.bias"},
            &before_proj_bias_)) {
        return false;
    }

    std::vector<H3ControlBlockWeights> loaded_blocks;
    loaded_blocks.resize(static_cast<size_t>(probed.num_control_blocks));

    const int D = probed.hidden_dim;
    for (int i = 0; i < probed.num_control_blocks; ++i) {
        const int bidx = probed.block_indices[static_cast<size_t>(i)];
        const std::string bp = "control_blocks." + std::to_string(bidx) + ".";
        const std::string li_str = std::to_string(i);
        const std::string bi_str = std::to_string(bidx);
        H3ControlBlockWeights& blk = loaded_blocks[static_cast<size_t>(i)];
        blk.block_idx = bidx;

        // Unpruned 6-way AdaLN
        if (!load_opt(
                {bp + "adaln.weight",
                 bp + "adaln_modulation.1.weight",
                 bp + "adaLN_modulation.1.weight"},
                &blk.adaln_weight)) {
            return false;
        }
        if (!load_opt(
                {bp + "adaln.bias",
                 bp + "adaln_modulation.1.bias",
                 bp + "adaLN_modulation.1.bias"},
                &blk.adaln_bias)) {
            return false;
        }
        if (!load_opt(
                {bp + "scale_shift_table", bp + "modulation"},
                &blk.scale_shift_table)) {
            return false;
        }
        if (blk.adaln_weight.empty() && blk.scale_shift_table.empty()) {
            if (err) *err = "Block " + bi_str + " missing unpruned AdaLN parameters";
            return false;
        }
        if (!blk.adaln_weight.empty() &&
            blk.adaln_weight.size() != static_cast<size_t>(6 * D * probed.cond_dim)) {
            if (err) *err = "Block " + bi_str + " adaln_weight size mismatch";
            return false;
        }
        if (!blk.scale_shift_table.empty() &&
            blk.scale_shift_table.size() != static_cast<size_t>(6 * D)) {
            if (err) *err = "Block " + bi_str + " scale_shift_table must be 6 * hidden_dim";
            return false;
        }

        // QKV (either separate Q/K/V or fused QKV)
        std::vector<float> fused_qkv_w;
        std::vector<float> fused_qkv_b;
        if (!load_opt({bp + "attn.qkv.weight", bp + "self_attn.qkv.weight"}, &fused_qkv_w)) {
            return false;
        }
        if (!fused_qkv_w.empty()) {
            if (fused_qkv_w.size() != static_cast<size_t>(3 * D * D)) {
                if (err) *err = "Block " + bi_str + " fused qkv.weight shape mismatch";
                return false;
            }
            const size_t chunk = static_cast<size_t>(D * D);
            blk.q_weight.assign(fused_qkv_w.begin(), fused_qkv_w.begin() + chunk);
            blk.k_weight.assign(fused_qkv_w.begin() + chunk, fused_qkv_w.begin() + 2 * chunk);
            blk.v_weight.assign(fused_qkv_w.begin() + 2 * chunk, fused_qkv_w.end());
            if (!load_opt({bp + "attn.qkv.bias", bp + "self_attn.qkv.bias"}, &fused_qkv_b)) {
                return false;
            }
            if (fused_qkv_b.size() == static_cast<size_t>(3 * D)) {
                blk.q_bias.assign(fused_qkv_b.begin(), fused_qkv_b.begin() + D);
                blk.k_bias.assign(fused_qkv_b.begin() + D, fused_qkv_b.begin() + 2 * D);
                blk.v_bias.assign(fused_qkv_b.begin() + 2 * D, fused_qkv_b.end());
            }
        } else {
            if (!load_req(
                    {bp + "attn.q.weight", bp + "attn.to_q.weight", bp + "self_attn.q_proj.weight"},
                    &blk.q_weight,
                    "attn.q.weight")) {
                return false;
            }
            if (!load_opt(
                    {bp + "attn.q.bias", bp + "attn.to_q.bias", bp + "self_attn.q_proj.bias"},
                    &blk.q_bias)) {
                return false;
            }
            if (!load_req(
                    {bp + "attn.k.weight", bp + "attn.to_k.weight", bp + "self_attn.k_proj.weight"},
                    &blk.k_weight,
                    "attn.k.weight")) {
                return false;
            }
            if (!load_opt(
                    {bp + "attn.k.bias", bp + "attn.to_k.bias", bp + "self_attn.k_proj.bias"},
                    &blk.k_bias)) {
                return false;
            }
            if (!load_req(
                    {bp + "attn.v.weight", bp + "attn.to_v.weight", bp + "self_attn.v_proj.weight"},
                    &blk.v_weight,
                    "attn.v.weight")) {
                return false;
            }
            if (!load_opt(
                    {bp + "attn.v.bias", bp + "attn.to_v.bias", bp + "self_attn.v_proj.bias"},
                    &blk.v_bias)) {
                return false;
            }
        }

        if (!load_req(
                {bp + "attn.out.weight",
                 bp + "attn.proj.weight",
                 bp + "attn.to_out.0.weight",
                 bp + "self_attn.o_proj.weight"},
                &blk.out_weight,
                "attn.out.weight")) {
            return false;
        }
        if (!load_opt(
                {bp + "attn.out.bias",
                 bp + "attn.proj.bias",
                 bp + "attn.to_out.0.bias",
                 bp + "self_attn.o_proj.bias"},
                &blk.out_bias)) {
            return false;
        }

        if (!load_opt(
                {bp + "attn.norm_q.weight", bp + "self_attn.q_norm.weight", bp + "norm_q.weight"},
                &blk.norm_q_weight)) {
            return false;
        }
        if (!load_opt(
                {bp + "attn.norm_k.weight", bp + "self_attn.k_norm.weight", bp + "norm_k.weight"},
                &blk.norm_k_weight)) {
            return false;
        }

        // FFN
        if (probed.ffn_is_swiglu) {
            if (!load_req(
                    {bp + "ffn.gate.weight", bp + "mlp.gate_proj.weight", bp + "ffn.w1.weight"},
                    &blk.ffn_gate_weight,
                    "ffn.gate.weight")) {
                return false;
            }
            if (!load_opt(
                    {bp + "ffn.gate.bias", bp + "mlp.gate_proj.bias", bp + "ffn.w1.bias"},
                    &blk.ffn_gate_bias)) {
                return false;
            }
        }
        if (!load_req(
                {bp + "ffn.up.weight",
                 bp + "mlp.up_proj.weight",
                 bp + "ffn.w3.weight",
                 bp + "ffn.fc1.weight",
                 bp + "mlp.0.weight"},
                &blk.ffn_up_weight,
                "ffn.up.weight")) {
            return false;
        }
        if (!load_opt(
                {bp + "ffn.up.bias",
                 bp + "mlp.up_proj.bias",
                 bp + "ffn.w3.bias",
                 bp + "ffn.fc1.bias",
                 bp + "mlp.0.bias"},
                &blk.ffn_up_bias)) {
            return false;
        }
        if (!load_req(
                {bp + "ffn.down.weight",
                 bp + "mlp.down_proj.weight",
                 bp + "ffn.w2.weight",
                 bp + "ffn.fc2.weight",
                 bp + "mlp.2.weight"},
                &blk.ffn_down_weight,
                "ffn.down.weight")) {
            return false;
        }
        if (!load_opt(
                {bp + "ffn.down.bias",
                 bp + "mlp.down_proj.bias",
                 bp + "ffn.w2.bias",
                 bp + "ffn.fc2.bias",
                 bp + "mlp.2.bias"},
                &blk.ffn_down_bias)) {
            return false;
        }

        // Zero-init after_proj
        if (!load_req(
                {"after_proj." + li_str + ".weight",
                 "after_proj." + bi_str + ".weight",
                 bp + "after_proj.weight",
                 "control_after_proj." + li_str + ".weight"},
                &blk.after_proj_weight,
                "after_proj.weight")) {
            return false;
        }
        if (!load_opt(
                {"after_proj." + li_str + ".bias",
                 "after_proj." + bi_str + ".bias",
                 bp + "after_proj.bias",
                 "control_after_proj." + li_str + ".bias"},
                &blk.after_proj_bias)) {
            return false;
        }
    }

    spec_ = std::move(probed);
    blocks_ = std::move(loaded_blocks);
    return true;
}

bool H3ControlNetEngine::load_from_file(
    const std::string& path,
    int num_main_blocks,
    std::string* err) {
    SafetensorsMmap st;
    if (!st.open(path, err)) {
        return false;
    }
    return load_from_mmap(st, num_main_blocks, err);
}

void H3ControlNetEngine::set_injection_map(std::vector<int> main_block_indices) {
    if (static_cast<int>(main_block_indices.size()) == spec_.num_control_blocks) {
        spec_.injection_block_map = std::move(main_block_indices);
    }
}

bool H3ControlNetEngine::compute_unpruned_adaln(
    int local_idx,
    std::span<const float> temb,
    std::array<std::vector<float>, 6>* out_modulations,
    std::string* err) const {
    if (local_idx < 0 || local_idx >= spec_.num_control_blocks || out_modulations == nullptr) {
        if (err) *err = "Invalid block index or null output in compute_unpruned_adaln";
        return false;
    }
    const H3ControlBlockWeights& blk = blocks_[static_cast<size_t>(local_idx)];
    const int D = spec_.hidden_dim;
    std::vector<float> raw_mod(static_cast<size_t>(6 * D), 0.0f);

    if (!blk.adaln_weight.empty()) {
        if (static_cast<int>(temb.size()) != spec_.cond_dim) {
            if (err) *err = "temb length mismatch against probed cond_dim";
            return false;
        }
        std::vector<float> act_temb(temb.size());
        for (size_t i = 0; i < temb.size(); ++i) {
            act_temb[i] = silu_scalar(temb[i]);
        }
        linear_forward_cpu(
            act_temb.data(),
            1,
            spec_.cond_dim,
            blk.adaln_weight,
            blk.adaln_bias,
            6 * D,
            raw_mod.data());
        if (!blk.scale_shift_table.empty()) {
            for (int i = 0; i < 6 * D; ++i) {
                raw_mod[static_cast<size_t>(i)] += blk.scale_shift_table[static_cast<size_t>(i)];
            }
        }
    } else {
        if (static_cast<int>(temb.size()) != 6 * D) {
            if (err) *err = "Table-only AdaLN expects pre-projected 6 * hidden_dim temb";
            return false;
        }
        for (int i = 0; i < 6 * D; ++i) {
            raw_mod[static_cast<size_t>(i)] =
                blk.scale_shift_table[static_cast<size_t>(i)] + temb[static_cast<size_t>(i)];
        }
    }

    for (int m = 0; m < 6; ++m) {
        (*out_modulations)[static_cast<size_t>(m)].assign(
            raw_mod.begin() + m * D,
            raw_mod.begin() + (m + 1) * D);
    }
    return true;
}

bool H3ControlNetEngine::forward_cpu(
    std::span<const float> main_hidden,
    std::span<const float> temb,
    int64_t seq_len,
    const std::vector<ControlBranchCondition>& union_conditions,
    ControlResidualTable* out_residuals,
    float global_control_scale,
    std::string* err) const {
    if (out_residuals == nullptr) {
        if (err) *err = "out_residuals is null";
        return false;
    }
    if (seq_len <= 0 || spec_.num_control_blocks <= 0) {
        if (err) *err = "Invalid seq_len or unloaded H3ControlNetEngine";
        return false;
    }
    if (union_conditions.empty()) {
        if (err) *err = "At least one ControlBranchCondition is required";
        return false;
    }

    const int D = spec_.hidden_dim;
    const int D_out = spec_.out_hidden_dim;
    const int P = spec_.patch_in_dim;

    int main_in_dim = D;
    if (spec_.has_before_proj) {
        const int bp_in = static_cast<int>(before_proj_weight_.size() / static_cast<size_t>(D));
        if (bp_in != D) {
            main_in_dim = bp_in;
        }
    }
    if (main_hidden.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(main_in_dim)) {
        if (err) *err = "main_hidden size mismatch against [seq_len, main_in_dim]";
        return false;
    }

    // 1. Control PatchEmbed + Multi-branch Union Conditioning Fusion
    std::vector<float> c_fused(static_cast<size_t>(seq_len) * static_cast<size_t>(D), 0.0f);
    std::vector<float> branch_proj(static_cast<size_t>(seq_len) * static_cast<size_t>(D), 0.0f);
    std::vector<float> local_patch_tokens;

    for (const ControlBranchCondition& cond : union_conditions) {
        const uint32_t mbit = control_mode_bit(cond.mode);
        if ((spec_.supported_union_mask & mbit) == 0u) {
            if (err) {
                *err = std::string("Control mode not supported by probed checkpoint: ") +
                       control_mode_name(cond.mode);
            }
            return false;
        }

        const float* patch_src = nullptr;
        if (!cond.patch_tokens.empty()) {
            if (cond.patch_tokens.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(P)) {
                if (err) *err = "ControlBranchCondition::patch_tokens size mismatch";
                return false;
            }
            if (cond.mode == ControlMode::Inpaint && !cond.inpaint_mask.empty()) {
                if (cond.inpaint_mask.size() != static_cast<size_t>(seq_len)) {
                    if (err) *err = "inpaint_mask size must match seq_len";
                    return false;
                }
                local_patch_tokens = cond.patch_tokens;
                for (int64_t s = 0; s < seq_len; ++s) {
                    const float m = cond.inpaint_mask[static_cast<size_t>(s)];
                    for (int p = 0; p < P; ++p) {
                        local_patch_tokens[static_cast<size_t>(s * P + p)] *= m;
                    }
                }
                patch_src = local_patch_tokens.data();
            } else {
                patch_src = cond.patch_tokens.data();
            }
        } else if (!cond.spatial_cthw.empty()) {
            if (!patchify_cthw_volume(cond, spec_, seq_len, &local_patch_tokens, err)) {
                return false;
            }
            if (cond.mode == ControlMode::Inpaint && !cond.inpaint_mask.empty()) {
                if (cond.inpaint_mask.size() != static_cast<size_t>(seq_len)) {
                    if (err) *err = "inpaint_mask size must match seq_len";
                    return false;
                }
                for (int64_t s = 0; s < seq_len; ++s) {
                    const float m = cond.inpaint_mask[static_cast<size_t>(s)];
                    for (int p = 0; p < P; ++p) {
                        local_patch_tokens[static_cast<size_t>(s * P + p)] *= m;
                    }
                }
            }
            patch_src = local_patch_tokens.data();
        } else {
            if (err) *err = "ControlBranchCondition has neither patch_tokens nor spatial_cthw";
            return false;
        }

        linear_forward_cpu(
            patch_src,
            seq_len,
            P,
            patch_embed_weight_,
            patch_embed_bias_,
            D,
            branch_proj.data());

        const uint32_t mode_idx = static_cast<uint32_t>(cond.mode);
        const bool add_union_vec =
            spec_.has_union_embed &&
            (static_cast<size_t>(mode_idx + 1) * static_cast<size_t>(D) <= union_embed_weight_.size());

        for (int64_t s = 0; s < seq_len; ++s) {
            float* dst_row = c_fused.data() + s * D;
            const float* src_row = branch_proj.data() + s * D;
            const float* u_row =
                add_union_vec ? (union_embed_weight_.data() + static_cast<size_t>(mode_idx) * D) : nullptr;
            for (int d = 0; d < D; ++d) {
                const float v = src_row[d] + (u_row ? u_row[d] : 0.0f);
                dst_row[d] += cond.scale * v;
            }
        }
    }

    // 2. before_proj + main stream fusion
    std::vector<float> h(static_cast<size_t>(seq_len) * static_cast<size_t>(D), 0.0f);
    if (spec_.has_before_proj) {
        const int bp_in = static_cast<int>(before_proj_weight_.size() / static_cast<size_t>(D));
        if (bp_in == D && main_in_dim == D) {
            // Standard Fun-ControlNet 2.0: h = before_proj(c_fused) + main_hidden
            linear_forward_cpu(
                c_fused.data(),
                seq_len,
                D,
                before_proj_weight_,
                before_proj_bias_,
                D,
                h.data());
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] += main_hidden[i];
            }
        } else {
            // Bottleneck adapter: h = c_fused + before_proj(main_hidden)
            linear_forward_cpu(
                main_hidden.data(),
                seq_len,
                bp_in,
                before_proj_weight_,
                before_proj_bias_,
                D,
                h.data());
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] += c_fused[i];
            }
        }
    } else {
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] = c_fused[i] + main_hidden[i];
        }
    }

    // 3. Execute H3 Control Blocks with full unpruned AdaLN + zero-init after_proj
    out_residuals->clear();
    out_residuals->seq_len = seq_len;
    out_residuals->hidden_dim = D_out;

    const int F = spec_.ffn_dim;
    std::vector<float> norm_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> q_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> k_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> v_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> attn_ctx(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> attn_proj(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> ffn_gate_buf(
        spec_.ffn_is_swiglu ? static_cast<size_t>(seq_len) * static_cast<size_t>(F) : 0);
    std::vector<float> ffn_up_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(F));
    std::vector<float> ffn_out_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D));
    std::vector<float> after_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(D_out));

    for (int i = 0; i < spec_.num_control_blocks; ++i) {
        const H3ControlBlockWeights& blk = blocks_[static_cast<size_t>(i)];
        std::array<std::vector<float>, 6> mods;
        if (!compute_unpruned_adaln(i, temb, &mods, err)) {
            return false;
        }
        const auto& shift_msa = mods[0];
        const auto& scale_msa = mods[1];
        const auto& gate_msa = mods[2];
        const auto& shift_mlp = mods[3];
        const auto& scale_mlp = mods[4];
        const auto& gate_mlp = mods[5];

        // Pre-Attn LayerNorm + AdaLN
        layernorm_adaln_cpu(h.data(), seq_len, D, shift_msa, scale_msa, norm_buf.data());

        // Q, K, V projections
        linear_forward_cpu(norm_buf.data(), seq_len, D, blk.q_weight, blk.q_bias, D, q_buf.data());
        linear_forward_cpu(norm_buf.data(), seq_len, D, blk.k_weight, blk.k_bias, D, k_buf.data());
        linear_forward_cpu(norm_buf.data(), seq_len, D, blk.v_weight, blk.v_bias, D, v_buf.data());

        if (!blk.norm_q_weight.empty()) {
            apply_rmsnorm_cpu(q_buf.data(), seq_len, D, spec_.head_dim, blk.norm_q_weight);
        }
        if (!blk.norm_k_weight.empty()) {
            apply_rmsnorm_cpu(k_buf.data(), seq_len, D, spec_.head_dim, blk.norm_k_weight);
        }

        multihead_self_attention_cpu(
            q_buf.data(),
            k_buf.data(),
            v_buf.data(),
            seq_len,
            spec_.num_heads,
            spec_.head_dim,
            attn_ctx.data());

        linear_forward_cpu(
            attn_ctx.data(),
            seq_len,
            D,
            blk.out_weight,
            blk.out_bias,
            D,
            attn_proj.data());

        for (int64_t s = 0; s < seq_len; ++s) {
            float* h_row = h.data() + s * D;
            const float* a_row = attn_proj.data() + s * D;
            for (int d = 0; d < D; ++d) {
                h_row[d] += gate_msa[static_cast<size_t>(d)] * a_row[d];
            }
        }

        // Pre-FFN LayerNorm + AdaLN
        layernorm_adaln_cpu(h.data(), seq_len, D, shift_mlp, scale_mlp, norm_buf.data());

        if (spec_.ffn_is_swiglu) {
            linear_forward_cpu(
                norm_buf.data(),
                seq_len,
                D,
                blk.ffn_gate_weight,
                blk.ffn_gate_bias,
                F,
                ffn_gate_buf.data());
            linear_forward_cpu(
                norm_buf.data(),
                seq_len,
                D,
                blk.ffn_up_weight,
                blk.ffn_up_bias,
                F,
                ffn_up_buf.data());
            for (size_t idx = 0; idx < ffn_up_buf.size(); ++idx) {
                ffn_up_buf[idx] = silu_scalar(ffn_gate_buf[idx]) * ffn_up_buf[idx];
            }
        } else {
            linear_forward_cpu(
                norm_buf.data(),
                seq_len,
                D,
                blk.ffn_up_weight,
                blk.ffn_up_bias,
                F,
                ffn_up_buf.data());
            for (size_t idx = 0; idx < ffn_up_buf.size(); ++idx) {
                ffn_up_buf[idx] = gelu_exact_scalar(ffn_up_buf[idx]);
            }
        }

        linear_forward_cpu(
            ffn_up_buf.data(),
            seq_len,
            F,
            blk.ffn_down_weight,
            blk.ffn_down_bias,
            D,
            ffn_out_buf.data());

        for (int64_t s = 0; s < seq_len; ++s) {
            float* h_row = h.data() + s * D;
            const float* f_row = ffn_out_buf.data() + s * D;
            for (int d = 0; d < D; ++d) {
                h_row[d] += gate_mlp[static_cast<size_t>(d)] * f_row[d];
            }
        }

        // Zero-init after_proj -> residual injection table
        linear_forward_cpu(
            h.data(),
            seq_len,
            D,
            blk.after_proj_weight,
            blk.after_proj_bias,
            D_out,
            after_buf.data());

        const int target_main_block =
            i < static_cast<int>(spec_.injection_block_map.size())
                ? spec_.injection_block_map[static_cast<size_t>(i)]
                : blk.block_idx;
        out_residuals->accumulate(target_main_block, after_buf, global_control_scale);
    }

    return true;
}

} // namespace r9700::h3
