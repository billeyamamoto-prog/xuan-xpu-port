#include "codecs/audio_vae/audio_vae.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <numeric>

namespace r9700::audio_vae {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// Modified Bessel function of the first kind, order 0: I_0(x)
double bessel_i0(double x) {
    const double half_x = 0.5 * x;
    const double half_x_sq = half_x * half_x;
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 40; ++k) {
        term *= half_x_sq / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term <= sum * 1e-16) {
            break;
        }
    }
    return sum;
}

double sinc_pi(double u) {
    if (std::abs(u) < 1e-12) {
        return 1.0;
    }
    const double pix = kPi * u;
    return std::sin(pix) / pix;
}

size_t align_up_sz(size_t val, size_t align) {
    if (align <= 1) return val;
    const size_t rem = val % align;
    return rem == 0 ? val : (val + (align - rem));
}

struct MiniJsonCursor {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
            ++pos;
        }
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char esc = s[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_double(double& out) {
        skip_ws();
        if (pos >= len) return false;
        char* end_ptr = nullptr;
        out = std::strtod(s + pos, &end_ptr);
        if (end_ptr == s + pos) return false;
        pos = static_cast<size_t>(end_ptr - s);
        return true;
    }

    bool parse_float_array(std::vector<float>& out) {
        skip_ws();
        if (pos >= len || s[pos] != '[') return false;
        ++pos;
        out.clear();
        skip_ws();
        if (pos < len && s[pos] == ']') {
            ++pos;
            return true;
        }
        while (pos < len) {
            double v = 0.0;
            if (!parse_double(v)) return false;
            out.push_back(static_cast<float>(v));
            skip_ws();
            if (pos < len && s[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < len && s[pos] == ']') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_int_array(std::vector<int32_t>& out) {
        std::vector<float> tmp;
        if (!parse_float_array(tmp)) return false;
        out.clear();
        out.reserve(tmp.size());
        for (float v : tmp) {
            out.push_back(static_cast<int32_t>(std::llround(v)));
        }
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '[' || c == '{') {
            char open = c;
            char close = (c == '[') ? ']' : '}';
            int depth = 1;
            ++pos;
            while (pos < len && depth > 0) {
                if (s[pos] == '"') {
                    std::string dummy;
                    if (!parse_string(dummy)) return false;
                    continue;
                }
                if (s[pos] == open) ++depth;
                else if (s[pos] == close) --depth;
                ++pos;
            }
            return depth == 0;
        }
        while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
            ++pos;
        }
        return true;
    }
};

bool parse_audio_vae_metadata_json(const std::string& json_str,
                                   std::vector<float>& out_mean,
                                   std::vector<float>& out_std,
                                   int32_t& io_sample_rate,
                                   int32_t& io_stereo_channels,
                                   std::vector<int32_t>& out_decoder_rates) {
    MiniJsonCursor cur{json_str.data(), json_str.size(), 0};
    cur.skip_ws();
    if (cur.pos >= cur.len || cur.s[cur.pos] != '{') return false;
    ++cur.pos;

    while (cur.pos < cur.len) {
        cur.skip_ws();
        if (cur.pos < cur.len && cur.s[cur.pos] == '}') {
            ++cur.pos;
            return true;
        }
        std::string key;
        if (!cur.parse_string(key)) return false;
        cur.skip_ws();
        if (cur.pos >= cur.len || cur.s[cur.pos] != ':') return false;
        ++cur.pos;
        cur.skip_ws();

        if (key == "latents_mean") {
            if (!cur.parse_float_array(out_mean)) return false;
        } else if (key == "latents_std") {
            if (!cur.parse_float_array(out_std)) return false;
        } else if (key == "sample_rate") {
            double v = 0.0;
            if (!cur.parse_double(v)) return false;
            io_sample_rate = static_cast<int32_t>(std::llround(v));
        } else if (key == "output_channel") {
            double v = 0.0;
            if (!cur.parse_double(v)) return false;
            io_stereo_channels = static_cast<int32_t>(std::llround(v));
        } else if (key == "kwargs" && cur.pos < cur.len && cur.s[cur.pos] == '{') {
            ++cur.pos;
            while (cur.pos < cur.len) {
                cur.skip_ws();
                if (cur.pos < cur.len && cur.s[cur.pos] == '}') {
                    ++cur.pos;
                    break;
                }
                std::string kkey;
                if (!cur.parse_string(kkey)) return false;
                cur.skip_ws();
                if (cur.pos >= cur.len || cur.s[cur.pos] != ':') return false;
                ++cur.pos;
                if (kkey == "decoder_rates") {
                    if (!cur.parse_int_array(out_decoder_rates)) return false;
                } else {
                    if (!cur.skip_value()) return false;
                }
                cur.skip_ws();
                if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
            }
        } else {
            if (!cur.skip_value()) return false;
        }
        cur.skip_ws();
        if (cur.pos < cur.len && cur.s[cur.pos] == ',') {
            ++cur.pos;
        }
    }
    return false;
}

} // namespace

// Weak fallbacks so CPU-only test binaries link cleanly without audio_vae.hip.o.
// Overridden automatically by strong definitions when audio_vae.hip is linked.
__attribute__((weak)) bool audio_vae_hip_kernels_linked() { return false; }
__attribute__((weak)) void launch_denorm_stereo_f32(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_conv1d_f32(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_conv_transpose1d_f32(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_upsample1d_kaiser_f32(
    const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_snake_beta_f32(
    const float*, const float*, const float*, float*, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_downsample1d_kaiser_f32(
    const float*, const float*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, hipStream_t) {}
__attribute__((weak)) void launch_add_inplace_f32(float*, const float*, int64_t, hipStream_t) {}
__attribute__((weak)) void launch_scale_inplace_f32(float*, float, int64_t, hipStream_t) {}
__attribute__((weak)) void launch_clamp_f32(float*, float, float, int64_t, hipStream_t) {}

std::vector<float> compute_kaiser_sinc_filter1d(double cutoff, double half_width, int32_t kernel_size) {
    if (kernel_size <= 0) {
        return {};
    }
    const bool even = (kernel_size % 2 == 0);
    const int32_t half_size = kernel_size / 2;

    const double delta_f = 4.0 * half_width;
    const double A = 2.285 * static_cast<double>(half_size - 1) * kPi * delta_f + 7.95;
    double beta = 0.0;
    if (A > 50.0) {
        beta = 0.1102 * (A - 8.7);
    } else if (A >= 21.0) {
        beta = 0.5842 * std::pow(A - 21.0, 0.4) + 0.07886 * (A - 21.0);
    }

    const double denom_i0 = bessel_i0(beta);
    std::vector<double> raw(static_cast<size_t>(kernel_size), 0.0);
    double sum = 0.0;
    for (int32_t n = 0; n < kernel_size; ++n) {
        double window = 1.0;
        if (kernel_size > 1) {
            const double r = (2.0 * static_cast<double>(n)) / static_cast<double>(kernel_size - 1) - 1.0;
            const double arg = std::max(0.0, 1.0 - r * r);
            window = bessel_i0(beta * std::sqrt(arg)) / denom_i0;
        }
        const double t = even
            ? (static_cast<double>(n - half_size) + 0.5)
            : static_cast<double>(n - half_size);
        const double val = 2.0 * cutoff * window * sinc_pi(2.0 * cutoff * t);
        raw[static_cast<size_t>(n)] = val;
        sum += val;
    }

    std::vector<float> out(static_cast<size_t>(kernel_size), 0.0f);
    const double inv_sum = (std::abs(sum) > 0.0) ? (1.0 / sum) : 0.0;
    for (int32_t n = 0; n < kernel_size; ++n) {
        out[static_cast<size_t>(n)] = static_cast<float>(raw[static_cast<size_t>(n)] * inv_sum);
    }
    return out;
}

float snake_scalar(float x, float alpha, float beta) {
    const float s = std::sin(alpha * x);
    return x + (s * s) / (beta + 1e-9f);
}

float snake_beta_scalar(float x, float log_alpha, float log_beta) {
    const float alpha = std::exp(log_alpha);
    const float beta = std::exp(log_beta);
    return snake_scalar(x, alpha, beta);
}

void snake_beta_cpu(const float* x, const float* log_alpha, const float* log_beta,
                    float* y, int32_t batch, int32_t channels, int32_t length) {
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t c = 0; c < channels; ++c) {
            const float alpha = std::exp(log_alpha[c]);
            const float inv_beta = 1.0f / (std::exp(log_beta[c]) + 1e-9f);
            const size_t base = (static_cast<size_t>(b) * channels + c) * length;
            for (int32_t t = 0; t < length; ++t) {
                const float v = x[base + t];
                const float s = std::sin(alpha * v);
                y[base + t] = v + (s * s) * inv_beta;
            }
        }
    }
}

void upsample1d_cpu(const float* x, const float* filter, float* y,
                    int32_t batch, int32_t channels, int32_t length,
                    int32_t ratio, int32_t kernel_size) {
    const int32_t pad = kernel_size / ratio - 1;
    const int32_t pad_left = pad * ratio + (kernel_size - ratio) / 2;
    const int32_t out_len = length * ratio;
    const int32_t padded_in_len = length + 2 * pad;
    const int32_t total_bc = batch * channels;

    for (int32_t bc = 0; bc < total_bc; ++bc) {
        const float* x_row = x + static_cast<size_t>(bc) * length;
        float* y_row = y + static_cast<size_t>(bc) * out_len;
        for (int32_t t_out = 0; t_out < out_len; ++t_out) {
            const int32_t m = t_out + pad_left;
            float acc = 0.0f;
            for (int32_t k = m % ratio; k < kernel_size; k += ratio) {
                const int32_t p_idx = (m - k) / ratio;
                if (p_idx >= 0 && p_idx < padded_in_len) {
                    const int32_t src_t = std::clamp(p_idx - pad, 0, length - 1);
                    acc += x_row[src_t] * filter[k];
                }
            }
            y_row[t_out] = acc * static_cast<float>(ratio);
        }
    }
}

void downsample1d_cpu(const float* x, const float* filter, float* y,
                      int32_t batch, int32_t channels, int32_t length,
                      int32_t ratio, int32_t kernel_size) {
    const int32_t pad_left = kernel_size / 2 - ((kernel_size % 2 == 0) ? 1 : 0);
    const int32_t pad_right = kernel_size / 2;
    const int32_t out_len = (length + pad_left + pad_right - kernel_size) / ratio + 1;
    const int32_t total_bc = batch * channels;

    for (int32_t bc = 0; bc < total_bc; ++bc) {
        const float* x_row = x + static_cast<size_t>(bc) * length;
        float* y_row = y + static_cast<size_t>(bc) * out_len;
        for (int32_t t_out = 0; t_out < out_len; ++t_out) {
            const int32_t base_in = t_out * ratio - pad_left;
            float acc = 0.0f;
            for (int32_t k = 0; k < kernel_size; ++k) {
                const int32_t src_t = std::clamp(base_in + k, 0, length - 1);
                acc += x_row[src_t] * filter[k];
            }
            y_row[t_out] = acc;
        }
    }
}

MiniMaxAudioVAE::~MiniMaxAudioVAE() {
    release_gpu(nullptr);
}

void MiniMaxAudioVAE::release_gpu(VmmPool* pool) {
    if (owned_weight_mem_ != nullptr) {
        (void)hipFree(owned_weight_mem_);
        owned_weight_mem_ = nullptr;
    }
    if (pool != nullptr) {
        pool->release_stage();
    }
    weights_uploaded_ = false;
    staged_pool_ = nullptr;
    staged_base_ = nullptr;
    staged_bytes_ = 0;
    d_latents_mean_ = nullptr;
    d_latents_std_ = nullptr;
    d_dec_in_proj_ = DeviceConv1d{};
    d_conv_pre_ = DeviceConv1d{};
    d_conv_post_ = DeviceConv1d{};
    d_act_post_ = DeviceAct1d{};
    d_ups_.clear();
    d_resblocks_.clear();
}

void MiniMaxAudioVAE::release_device() {
    release_gpu(nullptr);
}

bool MiniMaxAudioVAE::probe_safetensors(const std::string& path, std::string* err) {
    release_device();
    schema_ = AudioVaeSchema{};
    ups_.clear();
    resblocks_.clear();
    required_weight_bytes_ = 0;

    if (!mmap_.open(path, err)) {
        return false;
    }

    const auto all_keys = mmap_.keys();
    schema_.total_tensors = all_keys.size();
    for (const auto& k : all_keys) {
        const auto& e = mmap_.at(k);
        const bool is_decoder_key =
            (k.rfind("dec_in_proj.", 0) == 0 || k.rfind("decoder.", 0) == 0 ||
             k == "latents_mean" || k == "latents_std");
        if (is_decoder_key) {
            if (e.dtype != DType::F32) {
                if (err) *err = "Expected F32 decoder tensor in Audio VAE, got non-F32 for key: " + k;
                return false;
            }
            ++schema_.decoder_tensors;
        } else {
            if (e.dtype != DType::F32 && e.dtype != DType::F16 && e.dtype != DType::BF16) {
                if (err) *err = "Unsupported dtype in Audio VAE encoder tensor key: " + k;
                return false;
            }
            ++schema_.encoder_tensors;
        }
    }

    std::vector<int32_t> meta_decoder_rates;
    const auto& meta_map = mmap_.metadata();
    auto meta_it = meta_map.find("minimax_h3_audio_vae");
    if (meta_it != meta_map.end()) {
        if (!parse_audio_vae_metadata_json(
                meta_it->second,
                schema_.meta_latents_mean,
                schema_.meta_latents_std,
                schema_.sample_rate,
                schema_.stereo_channels,
                meta_decoder_rates)) {
            if (err) *err = "Failed to parse __metadata__.minimax_h3_audio_vae JSON";
            return false;
        }
    }

    auto require_entry = [&](const std::string& key, size_t expected_ndim) -> const SafetensorEntry* {
        if (!mmap_.has(key)) {
            if (err) *err = "Missing required Audio VAE tensor: " + key;
            return nullptr;
        }
        const auto& e = mmap_.at(key);
        if (expected_ndim > 0 && e.shape.size() != expected_ndim) {
            if (err) *err = "Unexpected ndim for Audio VAE tensor: " + key;
            return nullptr;
        }
        return &e;
    };

    // Probe latents_mean / latents_std
    if (mmap_.has("latents_mean") && mmap_.has("latents_std")) {
        const auto* em = require_entry("latents_mean", 1);
        const auto* es = require_entry("latents_std", 1);
        if (!em || !es || em->shape[0] != es->shape[0]) {
            if (err && err->empty()) *err = "Invalid latents_mean / latents_std shapes";
            return false;
        }
        const size_t c_lat = static_cast<size_t>(em->shape[0]);
        const auto* pm = static_cast<const float*>(em->host_ptr);
        const auto* ps = static_cast<const float*>(es->host_ptr);
        schema_.latents_mean.assign(pm, pm + c_lat);
        schema_.latents_std.assign(ps, ps + c_lat);
    } else if (!schema_.meta_latents_mean.empty() && !schema_.meta_latents_std.empty()) {
        schema_.latents_mean = schema_.meta_latents_mean;
        schema_.latents_std = schema_.meta_latents_std;
    } else {
        if (err) *err = "Neither tensor nor metadata latents_mean/latents_std found";
        return false;
    }
    schema_.latent_channels = static_cast<int32_t>(schema_.latents_mean.size());

    // Probe dec_in_proj
    const auto* e_in_w = require_entry("dec_in_proj.weight", 3);
    if (!e_in_w) return false;
    const auto* e_in_b = mmap_.has("dec_in_proj.bias") ? require_entry("dec_in_proj.bias", 1) : nullptr;
    schema_.latent_dim = static_cast<int32_t>(e_in_w->shape[0]);
    if (static_cast<int32_t>(e_in_w->shape[1]) != schema_.latent_channels) {
        if (err) *err = "dec_in_proj.weight input channels mismatch latents_mean";
        return false;
    }
    dec_in_proj_ = Conv1dHostView{
        static_cast<const float*>(e_in_w->host_ptr),
        e_in_b ? static_cast<const float*>(e_in_b->host_ptr) : nullptr,
        static_cast<int32_t>(e_in_w->shape[1]),
        static_cast<int32_t>(e_in_w->shape[0]),
        static_cast<int32_t>(e_in_w->shape[2]),
        1,
        static_cast<int32_t>((e_in_w->shape[2] - 1) / 2),
        1,
        1
    };

    // Probe decoder.conv_pre
    const auto* e_pre_w = require_entry("decoder.conv_pre.weight", 3);
    if (!e_pre_w) return false;
    const auto* e_pre_b = mmap_.has("decoder.conv_pre.bias") ? require_entry("decoder.conv_pre.bias", 1) : nullptr;
    schema_.upsample_initial_ch = static_cast<int32_t>(e_pre_w->shape[0]);
    conv_pre_ = Conv1dHostView{
        static_cast<const float*>(e_pre_w->host_ptr),
        e_pre_b ? static_cast<const float*>(e_pre_b->host_ptr) : nullptr,
        static_cast<int32_t>(e_pre_w->shape[1]),
        static_cast<int32_t>(e_pre_w->shape[0]),
        static_cast<int32_t>(e_pre_w->shape[2]),
        1,
        static_cast<int32_t>((e_pre_w->shape[2] - 1) / 2),
        1,
        1
    };

    // Dynamically probe upsample stages
    for (int32_t i = 0;; ++i) {
        const std::string wkey = "decoder.ups." + std::to_string(i) + ".0.weight";
        if (!mmap_.has(wkey)) break;
        const auto* ew = require_entry(wkey, 3);
        if (!ew) return false;
        const std::string bkey = "decoder.ups." + std::to_string(i) + ".0.bias";
        const auto* eb = mmap_.has(bkey) ? require_entry(bkey, 1) : nullptr;

        const int32_t in_c = static_cast<int32_t>(ew->shape[0]);
        const int32_t out_c = static_cast<int32_t>(ew->shape[1]);
        const int32_t k = static_cast<int32_t>(ew->shape[2]);
        int32_t u = 0;
        if (static_cast<size_t>(i) < meta_decoder_rates.size()) {
            u = meta_decoder_rates[static_cast<size_t>(i)];
        } else {
            u = (k % 2 == 1) ? ((k + 1) / 2) : (k / 2);
        }
        const int32_t pad = (k - u) / 2;

        schema_.upsample_rates.push_back(u);
        schema_.upsample_kernel_sizes.push_back(k);
        schema_.stage_channels.push_back(out_c);
        schema_.hop_length *= u;

        ups_.push_back(ConvTranspose1dHostView{
            static_cast<const float*>(ew->host_ptr),
            eb ? static_cast<const float*>(eb->host_ptr) : nullptr,
            in_c, out_c, k, u, pad
        });
    }
    schema_.num_upsamples = static_cast<int32_t>(ups_.size());
    if (schema_.num_upsamples <= 0) {
        if (err) *err = "No decoder.ups stages found in Audio VAE";
        return false;
    }

    auto probe_activation1d = [&](const std::string& prefix, Activation1dHostView& out_act) -> bool {
        const auto* ea = require_entry(prefix + ".act.alpha", 1);
        const auto* eb = require_entry(prefix + ".act.beta", 1);
        const auto* eu = require_entry(prefix + ".upsample.filter", 3);
        const auto* ed = require_entry(prefix + ".downsample.lowpass.filter", 3);
        if (!ea || !eb || !eu || !ed) return false;
        out_act.log_alpha = static_cast<const float*>(ea->host_ptr);
        out_act.log_beta = static_cast<const float*>(eb->host_ptr);
        out_act.up_filter = static_cast<const float*>(eu->host_ptr);
        out_act.down_filter = static_cast<const float*>(ed->host_ptr);
        out_act.channels = static_cast<int32_t>(ea->shape[0]);
        out_act.up_ratio = 2;
        out_act.down_ratio = 2;
        out_act.up_kernel_size = static_cast<int32_t>(eu->shape[2]);
        out_act.down_kernel_size = static_cast<int32_t>(ed->shape[2]);
        if (out_act.up_kernel_size <= 0 || out_act.up_kernel_size > 64 ||
            out_act.down_kernel_size <= 0 || out_act.down_kernel_size > 64) {
            if (err) {
                *err = "Audio VAE Activation1d filter kernel_size exceeds max 64 in " + prefix;
            }
            return false;
        }
        return true;
    };

    // Dynamically probe AMPBlock1 resblocks
    for (int32_t rb = 0;; ++rb) {
        const std::string base = "decoder.resblocks." + std::to_string(rb);
        if (!mmap_.has(base + ".convs1.0.weight")) break;
        AMPBlock1HostView block{};

        for (int32_t d_idx = 0;; ++d_idx) {
            const std::string c1w_key = base + ".convs1." + std::to_string(d_idx) + ".weight";
            if (!mmap_.has(c1w_key)) break;
            const std::string c1b_key = base + ".convs1." + std::to_string(d_idx) + ".bias";
            const std::string c2w_key = base + ".convs2." + std::to_string(d_idx) + ".weight";
            const std::string c2b_key = base + ".convs2." + std::to_string(d_idx) + ".bias";

            const auto* ec1w = require_entry(c1w_key, 3);
            const auto* ec1b = mmap_.has(c1b_key) ? require_entry(c1b_key, 1) : nullptr;
            const auto* ec2w = require_entry(c2w_key, 3);
            const auto* ec2b = mmap_.has(c2b_key) ? require_entry(c2b_key, 1) : nullptr;
            if (!ec1w || !ec2w) return false;

            const int32_t ch = static_cast<int32_t>(ec1w->shape[0]);
            const int32_t k = static_cast<int32_t>(ec1w->shape[2]);
            // BigVGAN AMPBlock1 standard dilation progression (1, 3, 5)
            const int32_t dil = 1 + 2 * d_idx;
            const int32_t pad1 = (k * dil - dil) / 2;
            const int32_t pad2 = (k - 1) / 2;

            block.channels = ch;
            block.kernel_size = k;
            block.dilations.push_back(dil);
            block.convs1.push_back(Conv1dHostView{
                static_cast<const float*>(ec1w->host_ptr),
                ec1b ? static_cast<const float*>(ec1b->host_ptr) : nullptr,
                ch, ch, k, 1, pad1, dil, 1
            });
            block.convs2.push_back(Conv1dHostView{
                static_cast<const float*>(ec2w->host_ptr),
                ec2b ? static_cast<const float*>(ec2b->host_ptr) : nullptr,
                ch, ch, k, 1, pad2, 1, 1
            });

            Activation1dHostView act1{}, act2{};
            if (!probe_activation1d(base + ".activations." + std::to_string(2 * d_idx), act1)) return false;
            if (!probe_activation1d(base + ".activations." + std::to_string(2 * d_idx + 1), act2)) return false;
            block.activations.push_back(act1);
            block.activations.push_back(act2);
        }
        resblocks_.push_back(std::move(block));
    }

    if (resblocks_.empty() || (resblocks_.size() % static_cast<size_t>(schema_.num_upsamples) != 0)) {
        if (err) *err = "Invalid resblock count relative to upsample stages";
        return false;
    }
    schema_.num_kernels = static_cast<int32_t>(resblocks_.size()) / schema_.num_upsamples;
    for (int32_t j = 0; j < schema_.num_kernels; ++j) {
        schema_.resblock_kernel_sizes.push_back(resblocks_[static_cast<size_t>(j)].kernel_size);
        schema_.resblock_dilations.push_back(resblocks_[static_cast<size_t>(j)].dilations);
    }

    // Probe activation_post and conv_post
    if (!probe_activation1d("decoder.activation_post", activation_post_)) {
        return false;
    }
    const auto* e_post_w = require_entry("decoder.conv_post.weight", 3);
    if (!e_post_w) return false;
    const auto* e_post_b = mmap_.has("decoder.conv_post.bias") ? require_entry("decoder.conv_post.bias", 1) : nullptr;
    conv_post_ = Conv1dHostView{
        static_cast<const float*>(e_post_w->host_ptr),
        e_post_b ? static_cast<const float*>(e_post_b->host_ptr) : nullptr,
        static_cast<int32_t>(e_post_w->shape[1]),
        static_cast<int32_t>(e_post_w->shape[0]),
        static_cast<int32_t>(e_post_w->shape[2]),
        1,
        static_cast<int32_t>((e_post_w->shape[2] - 1) / 2),
        1,
        1
    };

    // Compute exact device memory footprint for decoder weights (256B sub-aligned)
    size_t total_w = 0;
    auto add_buf = [&](size_t elems) {
        if (elems == 0) return;
        total_w = align_up_sz(total_w, 256) + elems * sizeof(float);
    };
    auto add_conv1d = [&](const Conv1dHostView& c) {
        add_buf(static_cast<size_t>(c.out_channels) * c.in_channels * c.kernel_size);
        if (c.bias) add_buf(static_cast<size_t>(c.out_channels));
    };
    auto add_act1d = [&](const Activation1dHostView& a) {
        add_buf(static_cast<size_t>(a.channels)); // exp_alpha
        add_buf(static_cast<size_t>(a.channels)); // inv_exp_beta
        add_buf(static_cast<size_t>(a.up_kernel_size));
        add_buf(static_cast<size_t>(a.down_kernel_size));
    };

    add_buf(schema_.latents_mean.size());
    add_buf(schema_.latents_std.size());
    add_conv1d(dec_in_proj_);
    add_conv1d(conv_pre_);
    for (const auto& u : ups_) {
        add_buf(static_cast<size_t>(u.in_channels) * u.out_channels * u.kernel_size);
        if (u.bias) add_buf(static_cast<size_t>(u.out_channels));
    }
    for (const auto& rb : resblocks_) {
        for (const auto& c1 : rb.convs1) add_conv1d(c1);
        for (const auto& c2 : rb.convs2) add_conv1d(c2);
        for (const auto& a : rb.activations) add_act1d(a);
    }
    add_act1d(activation_post_);
    add_conv1d(conv_post_);
    required_weight_bytes_ = align_up_sz(total_w, 256);

    return true;
}

size_t MiniMaxAudioVAE::required_workspace_bytes(
    int32_t batch_size, int32_t stereo_ch, int32_t latent_frames) const {
    if (batch_size <= 0 || stereo_ch <= 0 || latent_frames <= 0 || schema_.num_upsamples <= 0) {
        return 0;
    }
    const size_t bs = static_cast<size_t>(batch_size) * static_cast<size_t>(stereo_ch);
    size_t max_stage_elems = bs * static_cast<size_t>(schema_.latent_dim) * static_cast<size_t>(latent_frames);
    size_t cur_len = static_cast<size_t>(latent_frames);
    for (int32_t i = 0; i < schema_.num_upsamples; ++i) {
        cur_len *= static_cast<size_t>(schema_.upsample_rates[static_cast<size_t>(i)]);
        const size_t ch = static_cast<size_t>(schema_.stage_channels[static_cast<size_t>(i)]);
        // Activation1d upsamples 2x temporarily inside AMPBlock1
        max_stage_elems = std::max(max_stage_elems, bs * ch * cur_len * static_cast<size_t>(2));
    }
    // 4 disjoint chunks, each >= 2 * stage_elems floats
    const size_t buf_bytes = align_up_sz(max_stage_elems * sizeof(float), 256);
    return buf_bytes * static_cast<size_t>(4);
}

bool MiniMaxAudioVAE::upload_weights(void* external_weight_buf,
                                     size_t external_weight_cap,
                                     hipStream_t stream,
                                     std::string* err) {
    if (schema_.num_upsamples <= 0 || required_weight_bytes_ == 0) {
        if (err) *err = "Audio VAE must be probed before upload_weights()";
        return false;
    }
    release_device();

    uint8_t* base = nullptr;
    size_t cap_bytes = required_weight_bytes_;
    if (external_weight_buf != nullptr) {
        if (external_weight_cap < required_weight_bytes_) {
            if (err) *err = "external_weight_cap smaller than required_weight_bytes()";
            return false;
        }
        base = static_cast<uint8_t*>(external_weight_buf);
        cap_bytes = external_weight_cap;
    } else {
        void* ptr = nullptr;
        if (hipMalloc(&ptr, required_weight_bytes_) != hipSuccess || ptr == nullptr) {
            if (err) *err = "hipMalloc failed in MiniMaxAudioVAE::upload_weights";
            return false;
        }
        owned_weight_mem_ = ptr;
        base = static_cast<uint8_t*>(ptr);
    }

    PinnedStagingBuffer h2d_stage;
    if (!h2d_stage.init()) {
        release_device();
        if (err) *err = "hipHostMalloc failed in MiniMaxAudioVAE::upload_weights";
        return false;
    }

    size_t cursor = 0;
    bool copy_ok = true;
    auto upload_f32 = [&](const float* src, size_t elems) -> const float* {
        if (!src || elems == 0 || !copy_ok) return nullptr;
        cursor = align_up_sz(cursor, 256);
        float* dst = reinterpret_cast<float*>(base + cursor);
        cursor += elems * sizeof(float);
        if (!h2d_stage.h2d(dst, src, elems * sizeof(float), stream)) {
            copy_ok = false;
            return nullptr;
        }
        return dst;
    };

    auto upload_conv1d = [&](const Conv1dHostView& h, DeviceConv1d& d) {
        const size_t w_elems = static_cast<size_t>(h.out_channels) * h.in_channels * h.kernel_size;
        d.weight = upload_f32(h.weight, w_elems);
        d.bias = h.bias ? upload_f32(h.bias, static_cast<size_t>(h.out_channels)) : nullptr;
        d.in_ch = h.in_channels;
        d.out_ch = h.out_channels;
        d.kernel_size = h.kernel_size;
        d.stride = h.stride;
        d.padding = h.padding;
        d.dilation = h.dilation;
    };

    std::vector<float> tmp_alpha, tmp_inv_beta;
    auto upload_act1d = [&](const Activation1dHostView& h, DeviceAct1d& d) {
        const size_t c = static_cast<size_t>(h.channels);
        tmp_alpha.resize(c);
        tmp_inv_beta.resize(c);
        for (size_t i = 0; i < c; ++i) {
            tmp_alpha[i] = std::exp(h.log_alpha[i]);
            tmp_inv_beta[i] = 1.0f / (std::exp(h.log_beta[i]) + 1e-9f);
        }
        d.exp_alpha = upload_f32(tmp_alpha.data(), c);
        d.inv_exp_beta = upload_f32(tmp_inv_beta.data(), c);
        d.up_filter = upload_f32(h.up_filter, static_cast<size_t>(h.up_kernel_size));
        d.down_filter = upload_f32(h.down_filter, static_cast<size_t>(h.down_kernel_size));
        d.channels = h.channels;
        d.up_ratio = h.up_ratio;
        d.down_ratio = h.down_ratio;
        d.up_kernel = h.up_kernel_size;
        d.down_kernel = h.down_kernel_size;
    };

    d_latents_mean_ = upload_f32(schema_.latents_mean.data(), schema_.latents_mean.size());
    d_latents_std_ = upload_f32(schema_.latents_std.data(), schema_.latents_std.size());
    upload_conv1d(dec_in_proj_, d_dec_in_proj_);
    upload_conv1d(conv_pre_, d_conv_pre_);

    d_ups_.resize(ups_.size());
    for (size_t i = 0; i < ups_.size(); ++i) {
        const auto& hu = ups_[i];
        auto& du = d_ups_[i];
        const size_t w_elems = static_cast<size_t>(hu.in_channels) * hu.out_channels * hu.kernel_size;
        du.weight = upload_f32(hu.weight, w_elems);
        du.bias = hu.bias ? upload_f32(hu.bias, static_cast<size_t>(hu.out_channels)) : nullptr;
        du.in_ch = hu.in_channels;
        du.out_ch = hu.out_channels;
        du.kernel_size = hu.kernel_size;
        du.stride = hu.stride;
        du.padding = hu.padding;
    }

    d_resblocks_.resize(resblocks_.size());
    for (size_t i = 0; i < resblocks_.size(); ++i) {
        const auto& hrb = resblocks_[i];
        auto& drb = d_resblocks_[i];
        drb.channels = hrb.channels;
        drb.convs1.resize(hrb.convs1.size());
        drb.convs2.resize(hrb.convs2.size());
        drb.acts.resize(hrb.activations.size());
        for (size_t j = 0; j < hrb.convs1.size(); ++j) {
            upload_conv1d(hrb.convs1[j], drb.convs1[j]);
            upload_conv1d(hrb.convs2[j], drb.convs2[j]);
        }
        for (size_t j = 0; j < hrb.activations.size(); ++j) {
            upload_act1d(hrb.activations[j], drb.acts[j]);
        }
    }

    upload_act1d(activation_post_, d_act_post_);
    upload_conv1d(conv_post_, d_conv_post_);

    if (!copy_ok || hipStreamSynchronize(stream) != hipSuccess) {
        release_device();
        if (err) *err = "Failed to upload Audio VAE weights to device";
        return false;
    }

    staged_base_ = base;
    staged_bytes_ = cap_bytes;
    weights_uploaded_ = true;
    return true;
}

bool MiniMaxAudioVAE::upload_weights(VmmPool& pool,
                                     hipStream_t stream,
                                     std::string* err) {
    if (schema_.num_upsamples <= 0 || required_weight_bytes_ == 0) {
        if (err) *err = "Audio VAE must be probed before upload_weights()";
        return false;
    }
    if (!pool.initialized()) {
        if (!pool.init(0, true, err)) return false;
    }
    if (!pool.has_active_stage()) {
        if (!pool.allocate_stage(required_weight_bytes_, err)) return false;
    }
    void* sub = pool.sub_alloc(required_weight_bytes_, 256);
    if (!sub) {
        if (err) *err = "VmmPool::sub_alloc failed in MiniMaxAudioVAE::upload_weights";
        return false;
    }
    if (!upload_weights(sub, required_weight_bytes_, stream, err)) {
        return false;
    }
    staged_pool_ = &pool;
    staged_base_ = pool.stage_base();
    staged_bytes_ = pool.stage_mapped_bytes();
    return true;
}

bool MiniMaxAudioVAE::decode_gpu(const VmmPool& pool,
                                 const float* d_latents,
                                 float* d_waveform_out,
                                 int32_t batch_size,
                                 int32_t stereo_ch,
                                 int32_t latent_frames,
                                 void* d_workspace,
                                 size_t workspace_bytes,
                                 hipStream_t stream,
                                 std::string* err) const {
    if (!weights_uploaded_ || staged_base_ == nullptr) {
        if (err) *err = "Audio VAE weights not uploaded";
        return false;
    }
    if (staged_pool_ != nullptr) {
        if (!pool.has_active_stage() || pool.stage_base() != staged_base_ ||
            pool.stage_mapped_bytes() < staged_bytes_) {
            if (err) *err = "Audio VAE VmmPool stage is inactive or remapped";
            return false;
        }
    } else {
        const auto* p_base = static_cast<const uint8_t*>(pool.stage_base());
        const auto* s_base = static_cast<const uint8_t*>(staged_base_);
        const size_t p_mapped = pool.stage_mapped_bytes();
        const bool in_stage = (p_base != nullptr && s_base >= p_base &&
                               static_cast<size_t>(s_base - p_base) + required_weight_bytes_ <= p_mapped);
        if (!pool.has_active_stage() || !(pool.stage_base() == staged_base_ || in_stage)) {
            if (err) *err = "Audio VAE VmmPool stage is inactive or mismatched";
            return false;
        }
    }
    return decode_gpu(d_latents, d_waveform_out, batch_size, stereo_ch, latent_frames,
                      d_workspace, workspace_bytes, stream, err);
}

bool MiniMaxAudioVAE::decode_gpu(const float* d_latents,
                                 float* d_waveform_out,
                                 int32_t batch_size,
                                 int32_t stereo_ch,
                                 int32_t latent_frames,
                                 void* d_workspace,
                                 size_t workspace_bytes,
                                 hipStream_t stream,
                                 std::string* err) const {
    if (!audio_vae_hip_kernels_linked()) {
        if (err) *err = "audio_vae.hip kernels are not linked in CPU-only binary";
        return false;
    }
    if (!weights_uploaded_ || staged_base_ == nullptr || staged_bytes_ < required_weight_bytes_) {
        if (err) *err = "Audio VAE weights not uploaded";
        return false;
    }
    if (staged_pool_ != nullptr) {
        if (!staged_pool_->has_active_stage() ||
            staged_pool_->stage_base() != staged_base_ ||
            staged_pool_->stage_mapped_bytes() < staged_bytes_) {
            if (err) *err = "Audio VAE VmmPool stage is inactive or remapped";
            return false;
        }
    }
    const size_t need_ws = required_workspace_bytes(batch_size, stereo_ch, latent_frames);
    if (!d_latents || !d_waveform_out || !d_workspace || workspace_bytes < need_ws) {
        if (err) *err = "Invalid pointers or insufficient workspace for decode_gpu";
        return false;
    }

    const int32_t bs = batch_size * stereo_ch;
    const size_t chunk_bytes = need_ws / 4ULL;
    auto* ws_base = static_cast<uint8_t*>(d_workspace);
    float* buf_a = reinterpret_cast<float*>(ws_base + 0ULL * chunk_bytes);
    float* buf_b = reinterpret_cast<float*>(ws_base + 1ULL * chunk_bytes);
    float* buf_c = reinterpret_cast<float*>(ws_base + 2ULL * chunk_bytes);
    float* buf_up = reinterpret_cast<float*>(ws_base + 3ULL * chunk_bytes);

    auto run_act1d = [&](const DeviceAct1d& act, const float* in_ptr, float* out_ptr, int32_t len) {
        launch_upsample1d_kaiser_f32(
            in_ptr, act.up_filter, buf_up, bs, act.channels, len, act.up_ratio, act.up_kernel, stream);
        launch_snake_beta_f32(
            buf_up, act.exp_alpha, act.inv_exp_beta, buf_up, bs, act.channels, len * act.up_ratio, stream);
        launch_downsample1d_kaiser_f32(
            buf_up, act.down_filter, out_ptr, bs, act.channels, len * act.up_ratio, act.down_ratio, act.down_kernel, stream);
    };

    auto run_conv1d = [&](const DeviceConv1d& c, const float* in_ptr, float* out_ptr, int32_t len) {
        launch_conv1d_f32(
            in_ptr, c.weight, c.bias, out_ptr,
            bs, c.in_ch, c.out_ch, len, c.kernel_size, c.stride, c.padding, c.dilation, stream);
    };

    // 1. Permute [B, C, S, T] -> [B*S, C, T] & denormalize: z * std + mean
    launch_denorm_stereo_f32(
        d_latents, d_latents_mean_, d_latents_std_, buf_a,
        batch_size, schema_.latent_channels, stereo_ch, latent_frames, stream);

    // 2. dec_in_proj: [B*S, 32, T] -> [B*S, 2048, T]
    int32_t cur_len = latent_frames;
    run_conv1d(d_dec_in_proj_, buf_a, buf_b, cur_len);

    // 3. decoder.conv_pre: [B*S, 2048, T] -> [B*S, 1024, T]
    run_conv1d(d_conv_pre_, buf_b, buf_a, cur_len);

    // 4. Upsample stages + parallel AMPBlock1 average
    for (int32_t i = 0; i < schema_.num_upsamples; ++i) {
        const auto& up = d_ups_[static_cast<size_t>(i)];
        launch_conv_transpose1d_f32(
            buf_a, up.weight, up.bias, buf_b,
            bs, up.in_ch, up.out_ch, cur_len, up.kernel_size, up.stride, up.padding, stream);
        cur_len *= up.stride;

        const int64_t stage_elems = static_cast<int64_t>(bs) * up.out_ch * cur_len;
        // buf_b holds stage upsampled x; accumulate sum of resblocks into buf_a
        for (int32_t j = 0; j < schema_.num_kernels; ++j) {
            const auto& rb = d_resblocks_[static_cast<size_t>(i * schema_.num_kernels + j)];
            // Copy x (buf_b) -> working residual state (buf_c or directly into buf_a on j==0)
            float* rb_state = (j == 0) ? buf_a : buf_c;
            (void)hipMemcpyAsync(
                rb_state, buf_b, static_cast<size_t>(stage_elems) * sizeof(float),
                hipMemcpyDeviceToDevice, stream);

            for (size_t d_idx = 0; d_idx < rb.convs1.size(); ++d_idx) {
                // Each chunk has >= 2 * stage_elems capacity, keeping rb_state, xt_buf, xt2_buf, buf_b, buf_up disjoint.
                float* xt_buf = (j == 0) ? buf_c : (buf_c + stage_elems);
                float* xt2_buf = buf_a + stage_elems;
                run_act1d(rb.acts[2 * d_idx], rb_state, xt_buf, cur_len);
                run_conv1d(rb.convs1[d_idx], xt_buf, xt2_buf, cur_len);
                run_act1d(rb.acts[2 * d_idx + 1], xt2_buf, xt_buf, cur_len);
                run_conv1d(rb.convs2[d_idx], xt_buf, xt2_buf, cur_len);
                launch_add_inplace_f32(rb_state, xt2_buf, stage_elems, stream);
            }

            if (j > 0) {
                launch_add_inplace_f32(buf_a, rb_state, stage_elems, stream);
            }
        }
        launch_scale_inplace_f32(buf_a, 1.0f / static_cast<float>(schema_.num_kernels), stage_elems, stream);
    }

    // 5. activation_post + conv_post + clamp[-1, 1] -> d_waveform_out [B, S, L_out]
    const int32_t final_ch = d_act_post_.channels;
    run_act1d(d_act_post_, buf_a, buf_b, cur_len);
    launch_conv1d_f32(
        buf_b, d_conv_post_.weight, d_conv_post_.bias, d_waveform_out,
        bs, final_ch, 1, cur_len, d_conv_post_.kernel_size,
        d_conv_post_.stride, d_conv_post_.padding, d_conv_post_.dilation, stream);
    const int64_t out_samples = static_cast<int64_t>(bs) * cur_len;
    launch_clamp_f32(d_waveform_out, -1.0f, 1.0f, out_samples, stream);

    return true;
}

} // namespace r9700::audio_vae
