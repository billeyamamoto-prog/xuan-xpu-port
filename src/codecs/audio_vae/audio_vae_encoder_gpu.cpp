#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace r9700::audio_vae {

namespace {

inline bool fail(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
    return false;
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13));
    }
    return std::bit_cast<float>(sign | (exp == 31u ? 0x7F800000u : ((exp + 112u) << 23)) | (mant << 13));
}

inline float read_elem_f32(const void* ptr, DType dt, size_t idx) noexcept {
    if (dt == DType::F32) return static_cast<const float*>(ptr)[idx];
    if (dt == DType::F16) return fp16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dt == DType::BF16) return std::bit_cast<float>(uint32_t(static_cast<const uint16_t*>(ptr)[idx]) << 16);
    return dt == DType::F64 ? static_cast<float>(static_cast<const double*>(ptr)[idx]) : 0.0f;
}

inline bool is_float_dtype(DType dt) noexcept {
    return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32 || dt == DType::F64;
}

inline bool has_forbidden_quant(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const char* tok : {"int4", "fp4", "nf4", "awq", "gptq"}) {
        if (s.find(tok) != std::string::npos) return true;
    }
    return false;
}

bool parse_json_floats(const std::string& json, const std::string& key, std::vector<float>& out) {
    const std::string needle = "\"" + key + "\"";
    const size_t kp = json.find(needle);
    if (kp == std::string::npos) return false;
    const size_t lb = json.find('[', kp + needle.size());
    if (lb == std::string::npos) return false;
    const size_t rb = json.find(']', lb + 1);
    if (rb == std::string::npos) return false;

    out.clear();
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        const float val = std::strtof(p, &next);
        if (next == p) return false;
        out.push_back(val);
        p = next;
    }
    return !out.empty();
}

bool load_tensor_flat_f32(
    const SafetensorsMmap& st,
    const std::string& key,
    std::vector<int64_t>& out_shape,
    std::vector<float>& out_vals,
    std::string* err)
{
    if (!st.has(key)) return fail(err, "Missing tensor: " + key);
    const auto& e = st.at(key);
    if (!is_float_dtype(e.dtype)) return fail(err, "Unsupported non-float dtype in tensor: " + key);
    size_t numel = 1;
    for (int64_t d : e.shape) {
        if (d <= 0) return fail(err, "Invalid non-positive shape in tensor: " + key);
        numel *= static_cast<size_t>(d);
    }
    out_shape = e.shape;
    out_vals.resize(numel);
    for (size_t i = 0; i < numel; ++i) {
        out_vals[i] = read_elem_f32(e.host_ptr, e.dtype, i);
    }
    return true;
}

struct HostConv1d {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t kernel_size = 0;
    int32_t stride = 1;
    int32_t padding = 0;
    int32_t dilation = 1;

    const float* d_weight = nullptr;
    const float* d_bias = nullptr;
};

struct HostSnake1d {
    std::vector<float> alpha;
    int32_t channels = 0;
    const float* d_alpha = nullptr;
};

struct HostResidualUnit {
    HostSnake1d snake1;
    HostConv1d conv1;
    HostSnake1d snake2;
    HostConv1d conv2;
};

struct HostEncoderBlock {
    std::vector<HostResidualUnit> res_units;
    HostSnake1d snake;
    HostConv1d down_conv;
};

struct HostLayerNorm1d {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t dim = 0;
    float eps = 1e-5f;
    const float* d_weight = nullptr;
    const float* d_bias = nullptr;
};

struct HostLinear {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    const float* d_weight = nullptr;
    const float* d_bias = nullptr;
};

inline int32_t conv1d_out_len(int32_t in_len, const HostConv1d& conv) noexcept {
    const int32_t eff_k = conv.dilation * (conv.kernel_size - 1) + 1;
    const int32_t num = in_len + 2 * conv.padding - eff_k;
    return (num >= 0) ? (num / conv.stride + 1) : 0;
}

bool staged_h2d_copy(
    void* dst_dev,
    const void* src_host,
    size_t nbytes,
    void* pinned_buf,
    size_t pinned_cap,
    hipStream_t stream,
    std::string* err)
{
    if (nbytes == 0) return true;
    if (!dst_dev || !src_host || !pinned_buf || pinned_cap == 0) {
        return fail(err, "Invalid pointers in staged_h2d_copy");
    }
    const auto* src_bytes = static_cast<const uint8_t*>(src_host);
    auto* dst_bytes = static_cast<uint8_t*>(dst_dev);
    size_t offset = 0;
    while (offset < nbytes) {
        const size_t chunk = std::min(pinned_cap, nbytes - offset);
        std::memcpy(pinned_buf, src_bytes + offset, chunk);
        hipError_t st = hipMemcpyAsync(dst_bytes + offset, pinned_buf, chunk, hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipMemcpyAsync H2D failed: ") + hipGetErrorString(st));
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipStreamSynchronize H2D failed: ") + hipGetErrorString(st));
        }
        offset += chunk;
    }
    return true;
}

bool staged_d2h_copy(
    void* dst_host,
    const void* src_dev,
    size_t nbytes,
    void* pinned_buf,
    size_t pinned_cap,
    hipStream_t stream,
    std::string* err)
{
    if (nbytes == 0) return true;
    if (!dst_host || !src_dev || !pinned_buf || pinned_cap == 0) {
        return fail(err, "Invalid pointers in staged_d2h_copy");
    }
    const auto* src_bytes = static_cast<const uint8_t*>(src_dev);
    auto* dst_bytes = static_cast<uint8_t*>(dst_host);
    size_t offset = 0;
    while (offset < nbytes) {
        const size_t chunk = std::min(pinned_cap, nbytes - offset);
        hipError_t st = hipMemcpyAsync(pinned_buf, src_bytes + offset, chunk, hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipMemcpyAsync D2H failed: ") + hipGetErrorString(st));
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipStreamSynchronize D2H failed: ") + hipGetErrorString(st));
        }
        std::memcpy(dst_bytes + offset, pinned_buf, chunk);
        offset += chunk;
    }
    return true;
}

} // namespace

struct AudioVaeEncoderGpu::Impl {
    static constexpr size_t kIm2ColTileBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kIm2ColOutTileBytes = 16ULL * 1024ULL * 1024ULL;

    bool loaded = false;
    AudioVaeEncoderSchema schema{};

    HostConv1d conv_in{};
    std::vector<HostEncoderBlock> blocks{};
    HostSnake1d snake_out{};
    HostConv1d conv_out{};

    HostLayerNorm1d norm1{};
    HostLayerNorm1d norm2{};
    HostLayerNorm1d norm3{};
    HostLinear proj{};
    HostLinear qkv{};
    HostLinear attn_proj{};
    HostLayerNorm1d mlp_norm{};
    HostLinear mlp_w0{};
    HostLinear mlp_w1{};
    HostLinear mlp_w2{};
    HostConv1d mean_proj{};

    size_t weight_bytes = 0;

    // GPU stage state
    bool staged = false;
    void* staged_pool_base = nullptr;
    int32_t staged_max_bs = 0;
    int32_t staged_max_padded_samples = 0;
    int32_t staged_max_tokens = 0;

    void* pinned_staging = nullptr;
    kernels::BlasLtContext blaslt{};

    const float* d_latents_mean = nullptr;
    const float* d_latents_std = nullptr;

    float* d_ping = nullptr;
    float* d_pong = nullptr;
    float* d_res = nullptr;
    float* d_im2col = nullptr;
    float* d_gemm_out = nullptr;
    float* d_attn_buf = nullptr;

    size_t ping_pong_each_bytes = 0;
    size_t res_bytes = 0;
    size_t attn_buf_bytes = 0;

    ~Impl() {
        release_gpu();
    }

    void clear_device_ptrs() noexcept {
        auto clear_conv = [](HostConv1d& c) { c.d_weight = nullptr; c.d_bias = nullptr; };
        auto clear_snake = [](HostSnake1d& s) { s.d_alpha = nullptr; };
        auto clear_ln = [](HostLayerNorm1d& ln) { ln.d_weight = nullptr; ln.d_bias = nullptr; };
        auto clear_lin = [](HostLinear& l) { l.d_weight = nullptr; l.d_bias = nullptr; };
        clear_conv(conv_in);
        for (auto& eb : blocks) {
            for (auto& ru : eb.res_units) {
                clear_snake(ru.snake1);
                clear_conv(ru.conv1);
                clear_snake(ru.snake2);
                clear_conv(ru.conv2);
            }
            clear_snake(eb.snake);
            clear_conv(eb.down_conv);
        }
        clear_snake(snake_out);
        clear_conv(conv_out);
        clear_ln(norm1);
        clear_ln(norm2);
        clear_ln(norm3);
        clear_lin(proj);
        clear_lin(qkv);
        clear_lin(attn_proj);
        clear_ln(mlp_norm);
        clear_lin(mlp_w0);
        clear_lin(mlp_w1);
        clear_lin(mlp_w2);
        clear_conv(mean_proj);
    }

    void init_host_view_from(const Impl& src) {
        loaded = src.loaded;
        schema = src.schema;
        conv_in = src.conv_in;
        blocks = src.blocks;
        snake_out = src.snake_out;
        conv_out = src.conv_out;
        norm1 = src.norm1;
        norm2 = src.norm2;
        norm3 = src.norm3;
        proj = src.proj;
        qkv = src.qkv;
        attn_proj = src.attn_proj;
        mlp_norm = src.mlp_norm;
        mlp_w0 = src.mlp_w0;
        mlp_w1 = src.mlp_w1;
        mlp_w2 = src.mlp_w2;
        mean_proj = src.mean_proj;
        weight_bytes = src.weight_bytes;
        clear_device_ptrs();
    }

    void release_gpu() {
        blaslt.release();
        if (pinned_staging != nullptr) {
            (void)hipHostFree(pinned_staging);
            pinned_staging = nullptr;
        }
        clear_device_ptrs();
        staged = false;
        staged_pool_base = nullptr;
        staged_max_bs = 0;
        staged_max_padded_samples = 0;
        staged_max_tokens = 0;
        d_latents_mean = nullptr;
        d_latents_std = nullptr;
        d_ping = nullptr;
        d_pong = nullptr;
        d_res = nullptr;
        d_im2col = nullptr;
        d_gemm_out = nullptr;
        d_attn_buf = nullptr;
        ping_pong_each_bytes = 0;
        res_bytes = 0;
        attn_buf_bytes = 0;
    }

    size_t compute_weight_bytes() const {
        size_t total = 0;
        auto add_vec = [&](const std::vector<float>& v) {
            total += align_up_256(v.size() * sizeof(float));
        };
        auto add_conv = [&](const HostConv1d& c) {
            add_vec(c.weight);
            add_vec(c.bias);
        };
        auto add_snake = [&](const HostSnake1d& s) {
            add_vec(s.alpha);
        };
        auto add_ln = [&](const HostLayerNorm1d& ln) {
            add_vec(ln.weight);
            add_vec(ln.bias);
        };
        auto add_lin = [&](const HostLinear& l) {
            add_vec(l.weight);
            add_vec(l.bias);
        };

        add_conv(conv_in);
        for (const auto& eb : blocks) {
            for (const auto& ru : eb.res_units) {
                add_snake(ru.snake1);
                add_conv(ru.conv1);
                add_snake(ru.snake2);
                add_conv(ru.conv2);
            }
            add_snake(eb.snake);
            add_conv(eb.down_conv);
        }
        add_snake(snake_out);
        add_conv(conv_out);
        add_ln(norm1);
        add_ln(norm2);
        add_ln(norm3);
        add_lin(proj);
        add_lin(qkv);
        add_lin(attn_proj);
        add_ln(mlp_norm);
        add_lin(mlp_w0);
        add_lin(mlp_w1);
        add_lin(mlp_w2);
        add_conv(mean_proj);
        add_vec(schema.latents_mean);
        add_vec(schema.latents_std);
        return total;
    }

    bool run_conv1d_gpu(
        const float* d_in,
        int32_t bs,
        int32_t in_len,
        const HostConv1d& conv,
        float* d_out,
        int32_t& out_len,
        hipStream_t stream,
        std::string* err)
    {
        out_len = conv1d_out_len(in_len, conv);
        if (out_len <= 0) {
            return fail(err, "AudioVaeEncoderGpu Conv1d produced non-positive length");
        }
        const int32_t k_dim = conv.in_ch * conv.kernel_size;
        if (conv.kernel_size == 1 && conv.stride == 1 && conv.padding == 0 && conv.dilation == 1 && k_dim <= 256) {
            gpu_enc_kernels::launch_audio_enc_conv1d_f32(
                d_in, conv.d_weight, conv.d_bias, d_out,
                bs, conv.in_ch, conv.out_ch, in_len, out_len,
                conv.kernel_size, conv.stride, conv.padding, conv.dilation, stream);
            return true;
        }
        if (k_dim <= 512) {
            gpu_enc_kernels::launch_audio_enc_conv1d_f32(
                d_in, conv.d_weight, conv.d_bias, d_out,
                bs, conv.in_ch, conv.out_ch, in_len, out_len,
                conv.kernel_size, conv.stride, conv.padding, conv.dilation, stream);
            return true;
        }

        const int32_t total_rows = bs * out_len;
        const size_t col_row_bytes = static_cast<size_t>(k_dim) * sizeof(float);
        const size_t out_row_bytes = static_cast<size_t>(conv.out_ch) * sizeof(float);
        int32_t tile_rows = static_cast<int32_t>(std::min(
            kIm2ColTileBytes / std::max<size_t>(col_row_bytes, 1),
            kIm2ColOutTileBytes / std::max<size_t>(out_row_bytes, 1)));
        if (tile_rows >= 64) tile_rows = (tile_rows / 64) * 64;
        if (tile_rows <= 0) tile_rows = 1;

        for (int32_t row0 = 0; row0 < total_rows; row0 += tile_rows) {
            const int32_t m_cur = std::min(tile_rows, total_rows - row0);
            gpu_enc_kernels::launch_audio_enc_im2col1d_f32(
                d_in, d_im2col, bs, conv.in_ch, in_len, out_len,
                row0, m_cur, conv.kernel_size, conv.stride, conv.padding, conv.dilation, stream);
            if (!blaslt.linear_f32(
                    d_im2col, conv.d_weight, conv.d_bias, d_gemm_out,
                    m_cur, conv.out_ch, k_dim, stream, err)) {
                return false;
            }
            gpu_enc_kernels::launch_audio_enc_col2ncl_f32(
                d_gemm_out, d_out, bs, conv.out_ch, out_len, row0, m_cur, stream);
        }
        return true;
    }
};

AudioVaeEncoderGpu::AudioVaeEncoderGpu() : impl_(std::make_unique<Impl>()) {}
AudioVaeEncoderGpu::~AudioVaeEncoderGpu() = default;
AudioVaeEncoderGpu::AudioVaeEncoderGpu(AudioVaeEncoderGpu&&) noexcept = default;
AudioVaeEncoderGpu& AudioVaeEncoderGpu::operator=(AudioVaeEncoderGpu&&) noexcept = default;

bool AudioVaeEncoderGpu::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

bool AudioVaeEncoderGpu::is_staged() const noexcept {
    return impl_ && impl_->staged;
}

const AudioVaeEncoderSchema& AudioVaeEncoderGpu::schema() const noexcept {
    return impl_->schema;
}

size_t AudioVaeEncoderGpu::required_weight_bytes() const noexcept {
    return impl_ ? impl_->weight_bytes : 0;
}

void AudioVaeEncoderGpu::release_gpu() {
    if (impl_) impl_->release_gpu();
}

bool AudioVaeEncoderGpu::load(const std::string& safetensors_path, std::string* err) {
    impl_->release_gpu();
    impl_->loaded = false;
    impl_->schema = {};
    impl_->blocks.clear();
    impl_->weight_bytes = 0;

    if (has_forbidden_quant(safetensors_path)) {
        return fail(err, "Forbidden quantization format rejected: " + safetensors_path);
    }
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) return false;
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden_quant(mk) || has_forbidden_quant(mv)) {
            return fail(err, "Forbidden quantization metadata in: " + safetensors_path);
        }
    }
    for (const auto& k : st.keys()) {
        if (has_forbidden_quant(k) || (k.ends_with(".comfy_quant") && has_forbidden_quant(st.read_utf8_tensor(k)))) {
            return fail(err, "Forbidden quantization tensor key: " + k);
        }
    }

    auto load_conv1d = [&](const std::string& pre, int32_t stride, int32_t padding, int32_t dilation, HostConv1d& out) -> bool {
        std::vector<int64_t> w_shape;
        if (!load_tensor_flat_f32(st, pre + ".weight", w_shape, out.weight, err)) return false;
        if (w_shape.size() != 3) return fail(err, "Expected 3D Conv1d weight for: " + pre);
        out.out_ch = static_cast<int32_t>(w_shape[0]);
        out.in_ch = static_cast<int32_t>(w_shape[1]);
        out.kernel_size = static_cast<int32_t>(w_shape[2]);
        out.stride = stride;
        out.padding = padding;
        out.dilation = dilation;
        if (st.has(pre + ".bias")) {
            std::vector<int64_t> b_shape;
            if (!load_tensor_flat_f32(st, pre + ".bias", b_shape, out.bias, err)) return false;
            if (b_shape.size() != 1 || static_cast<int32_t>(b_shape[0]) != out.out_ch) {
                return fail(err, "Mismatched Conv1d bias shape for: " + pre);
            }
        } else {
            out.bias.assign(static_cast<size_t>(out.out_ch), 0.0f);
        }
        return true;
    };

    auto load_snake1d = [&](const std::string& pre, HostSnake1d& out) -> bool {
        std::vector<int64_t> a_shape;
        if (!load_tensor_flat_f32(st, pre + ".alpha", a_shape, out.alpha, err)) return false;
        if (a_shape.size() == 3 && a_shape[0] == 1 && a_shape[2] == 1) {
            out.channels = static_cast<int32_t>(a_shape[1]);
        } else if (a_shape.size() == 1) {
            out.channels = static_cast<int32_t>(a_shape[0]);
        } else {
            return fail(err, "Unexpected Snake1d alpha shape for: " + pre);
        }
        return true;
    };

    auto load_ln = [&](const std::string& pre, HostLayerNorm1d& out) -> bool {
        std::vector<int64_t> ws, bs;
        if (!load_tensor_flat_f32(st, pre + ".weight", ws, out.weight, err) ||
            !load_tensor_flat_f32(st, pre + ".bias", bs, out.bias, err)) {
            return false;
        }
        if (ws.size() != 1 || bs.size() != 1 || ws[0] != bs[0]) {
            return fail(err, "Invalid LayerNorm1d shape for: " + pre);
        }
        out.dim = static_cast<int32_t>(ws[0]);
        out.eps = 1e-5f;
        return true;
    };

    auto load_linear = [&](const std::string& pre, bool require_bias, HostLinear& out) -> bool {
        std::vector<int64_t> ws;
        if (!load_tensor_flat_f32(st, pre + ".weight", ws, out.weight, err)) return false;
        if (ws.size() != 2) return fail(err, "Expected 2D Linear weight for: " + pre);
        out.out_dim = static_cast<int32_t>(ws[0]);
        out.in_dim = static_cast<int32_t>(ws[1]);
        if (st.has(pre + ".bias")) {
            std::vector<int64_t> bs;
            if (!load_tensor_flat_f32(st, pre + ".bias", bs, out.bias, err)) return false;
            if (bs.size() != 1 || static_cast<int32_t>(bs[0]) != out.out_dim) {
                return fail(err, "Mismatched Linear bias shape for: " + pre);
            }
        } else if (require_bias) {
            return fail(err, "Missing Linear bias for: " + pre);
        } else {
            out.bias.assign(static_cast<size_t>(out.out_dim), 0.0f);
        }
        return true;
    };

    if (!st.has("encoder.block.0.weight")) {
        return fail(err, "Missing encoder.block.0.weight");
    }
    const int32_t k0 = static_cast<int32_t>(st.at("encoder.block.0.weight").shape.at(2));
    if (!load_conv1d("encoder.block.0", 1, (k0 - 1) / 2, 1, impl_->conv_in)) return false;
    impl_->schema.in_channels = impl_->conv_in.in_ch;
    impl_->schema.d_model_init = impl_->conv_in.out_ch;

    int32_t blk_idx = 1;
    int32_t hop = 1;
    while (st.has("encoder.block." + std::to_string(blk_idx) + ".block.0.block.0.alpha")) {
        const std::string bpre = "encoder.block." + std::to_string(blk_idx) + ".block";
        HostEncoderBlock eb{};
        int32_t r_idx = 0;
        int32_t dilation = 1;
        while (st.has(bpre + "." + std::to_string(r_idx) + ".block.0.alpha")) {
            const std::string rpre = bpre + "." + std::to_string(r_idx) + ".block";
            HostResidualUnit ru{};
            if (!load_snake1d(rpre + ".0", ru.snake1)) return false;
            if (!st.has(rpre + ".1.weight")) return fail(err, "Missing " + rpre + ".1.weight");
            const int32_t rk = static_cast<int32_t>(st.at(rpre + ".1.weight").shape.at(2));
            const int32_t rpad = ((rk - 1) * dilation) / 2;
            if (!load_conv1d(rpre + ".1", 1, rpad, dilation, ru.conv1)) return false;
            if (!load_snake1d(rpre + ".2", ru.snake2)) return false;
            if (!load_conv1d(rpre + ".3", 1, 0, 1, ru.conv2)) return false;
            eb.res_units.push_back(std::move(ru));
            ++r_idx;
            dilation *= 3;
        }
        const std::string spre = bpre + "." + std::to_string(r_idx);
        const std::string cpre = bpre + "." + std::to_string(r_idx + 1);
        if (!load_snake1d(spre, eb.snake)) return false;
        if (!st.has(cpre + ".weight")) return fail(err, "Missing " + cpre + ".weight");
        const int32_t dk = static_cast<int32_t>(st.at(cpre + ".weight").shape.at(2));
        if (dk < 2 || dk % 2 != 0) {
            return fail(err, "Unexpected odd down_conv kernel_size in: " + cpre);
        }
        const int32_t stride = dk / 2;
        const int32_t pad = (stride + 1) / 2;
        if (!load_conv1d(cpre, stride, pad, 1, eb.down_conv)) return false;
        impl_->schema.strides.push_back(stride);
        hop *= stride;
        impl_->blocks.push_back(std::move(eb));
        ++blk_idx;
    }
    if (impl_->blocks.empty()) {
        return fail(err, "No EncoderBlocks discovered in audio VAE checkpoint");
    }
    impl_->schema.hop_length = hop;
    impl_->schema.sample_rate = 32000;

    const std::string sout_pre = "encoder.block." + std::to_string(blk_idx);
    const std::string cout_pre = "encoder.block." + std::to_string(blk_idx + 1);
    if (!load_snake1d(sout_pre, impl_->snake_out)) return false;
    if (!st.has(cout_pre + ".weight")) return fail(err, "Missing " + cout_pre + ".weight");
    const int32_t k_out = static_cast<int32_t>(st.at(cout_pre + ".weight").shape.at(2));
    if (!load_conv1d(cout_pre, 1, (k_out - 1) / 2, 1, impl_->conv_out)) return false;
    impl_->schema.encoder_out_dim = impl_->conv_out.out_ch;

    std::string attn_prefix = "pre_block";
    if (!st.has("pre_block.norm1.weight") && st.has("enc_out_proj.norm1.weight")) {
        attn_prefix = "enc_out_proj";
    }
    if (!load_ln(attn_prefix + ".norm1", impl_->norm1) ||
        !load_ln(attn_prefix + ".norm2", impl_->norm2) ||
        !load_ln(attn_prefix + ".norm3", impl_->norm3) ||
        !load_linear(attn_prefix + ".proj", true, impl_->proj) ||
        !load_linear(attn_prefix + ".attn.qkv", false, impl_->qkv) ||
        !load_linear(attn_prefix + ".attn.proj", true, impl_->attn_proj) ||
        !load_ln(attn_prefix + ".mlp.norm", impl_->mlp_norm) ||
        !load_linear(attn_prefix + ".mlp.w0", true, impl_->mlp_w0) ||
        !load_linear(attn_prefix + ".mlp.w1", true, impl_->mlp_w1) ||
        !load_linear(attn_prefix + ".mlp.w2", true, impl_->mlp_w2)) {
        return false;
    }

    std::vector<int64_t> qbs, kbs, vbs;
    std::vector<float> qb, kb, vb;
    if (!load_tensor_flat_f32(st, attn_prefix + ".attn.q_bias", qbs, qb, err) ||
        !load_tensor_flat_f32(st, attn_prefix + ".attn.zero_k_bias", kbs, kb, err) ||
        !load_tensor_flat_f32(st, attn_prefix + ".attn.v_bias", vbs, vb, err)) {
        return false;
    }
    const int32_t in_dim = impl_->norm1.dim;
    const int32_t out_dim = impl_->proj.out_dim;
    if (impl_->qkv.in_dim != in_dim || impl_->qkv.out_dim != 3 * in_dim ||
        static_cast<int32_t>(qb.size()) != in_dim ||
        static_cast<int32_t>(kb.size()) != in_dim ||
        static_cast<int32_t>(vb.size()) != in_dim) {
        return fail(err, "Invalid CausalAttention QKV dimensions");
    }
    impl_->qkv.bias.resize(static_cast<size_t>(3 * in_dim));
    std::memcpy(impl_->qkv.bias.data(), qb.data(), static_cast<size_t>(in_dim) * sizeof(float));
    std::memcpy(impl_->qkv.bias.data() + in_dim, kb.data(), static_cast<size_t>(in_dim) * sizeof(float));
    std::memcpy(impl_->qkv.bias.data() + 2 * in_dim, vb.data(), static_cast<size_t>(in_dim) * sizeof(float));

    int32_t num_heads = 8;
    if (in_dim % num_heads != 0) {
        return fail(err, "Attention in_dim not divisible by num_heads");
    }
    if ((in_dim / num_heads) > 1024) {
        return fail(err, "Attention head_dim exceeds kernel LDS bound (1024)");
    }
    impl_->schema.attn_dim = in_dim;
    impl_->schema.attn_heads = num_heads;
    impl_->schema.attn_head_dim = in_dim / num_heads;
    impl_->schema.attn_window_size = 0;
    impl_->schema.mlp_hidden_dim = impl_->mlp_w0.out_dim;

    std::string mean_prefix = "mean_proj";
    if (!st.has("mean_proj.weight") && st.has("enc_out_proj.weight")) {
        mean_prefix = "enc_out_proj";
    }
    if (!load_conv1d(mean_prefix, 1, 0, 1, impl_->mean_proj)) return false;
    if (impl_->mean_proj.in_ch != out_dim) {
        return fail(err, "mean_proj input channel mismatch");
    }
    impl_->schema.latent_channels = impl_->mean_proj.out_ch;

    if (st.has("latents_mean") && st.has("latents_std")) {
        std::vector<int64_t> ms, ss;
        if (!load_tensor_flat_f32(st, "latents_mean", ms, impl_->schema.latents_mean, err) ||
            !load_tensor_flat_f32(st, "latents_std", ss, impl_->schema.latents_std, err)) {
            return false;
        }
    } else {
        for (const auto& [mk, mv] : st.metadata()) {
            (void)mk;
            if (parse_json_floats(mv, "latents_mean", impl_->schema.latents_mean) &&
                parse_json_floats(mv, "latents_std", impl_->schema.latents_std)) {
                break;
            }
        }
    }
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.latent_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.latent_channels) {
        return fail(err, "latents_mean/latents_std size mismatch with latent_channels");
    }
    for (float s : impl_->schema.latents_std) {
        if (!(s > 0.0f) || !std::isfinite(s)) {
            return fail(err, "Invalid non-positive latents_std value");
        }
    }

    impl_->weight_bytes = impl_->compute_weight_bytes();
    impl_->loaded = true;
    return true;
}

bool AudioVaeEncoderGpu::plan_memory_budget(
    int32_t batch,
    int32_t stereo_channels,
    int32_t num_samples,
    AudioVaeEncoderMemoryBudget& out_budget,
    std::string* err) const
{
    out_budget = {};
    if (!is_loaded()) return fail(err, "AudioVaeEncoderGpu is not loaded");
    if (batch <= 0 || stereo_channels <= 0 || num_samples <= 0) {
        return fail(err, "Invalid audio dimensions in plan_memory_budget");
    }

    const int32_t hop = impl_->schema.hop_length;
    const int32_t padded_len = ((num_samples + hop - 1) / hop) * hop;
    const int32_t bs = batch * stereo_channels;

    int32_t cur_len = conv1d_out_len(padded_len, impl_->conv_in);
    int32_t cur_ch = impl_->conv_in.out_ch;
    size_t max_act_elems = static_cast<size_t>(bs) * static_cast<size_t>( std::max(1, cur_ch) ) * static_cast<size_t>(std::max(padded_len, cur_len));
    size_t max_res_elems = static_cast<size_t>(bs) * static_cast<size_t>(cur_ch) * static_cast<size_t>(cur_len);

    for (const auto& eb : impl_->blocks) {
        for (const auto& ru : eb.res_units) {
            const int32_t l1 = conv1d_out_len(cur_len, ru.conv1);
            const int32_t l2 = conv1d_out_len(l1, ru.conv2);
            max_act_elems = std::max(max_act_elems, static_cast<size_t>(bs) * static_cast<size_t>(cur_ch) * static_cast<size_t>(std::max(cur_len, std::max(l1, l2))));
            max_res_elems = std::max(max_res_elems, static_cast<size_t>(bs) * static_cast<size_t>(cur_ch) * static_cast<size_t>(cur_len));
            cur_len = l2;
        }
        const int32_t dl = conv1d_out_len(cur_len, eb.down_conv);
        cur_ch = eb.down_conv.out_ch;
        cur_len = dl;
        max_act_elems = std::max(max_act_elems, static_cast<size_t>(bs) * static_cast<size_t>(cur_ch) * static_cast<size_t>(cur_len));
    }

    cur_len = conv1d_out_len(cur_len, impl_->conv_out);
    cur_ch = impl_->conv_out.out_ch;
    if (cur_len <= 0) return fail(err, "AudioVaeEncoderGpu plan produced zero latent tokens");
    max_act_elems = std::max(max_act_elems, static_cast<size_t>(bs) * static_cast<size_t>(cur_ch) * static_cast<size_t>(cur_len));

    const size_t total_tok = static_cast<size_t>(bs) * static_cast<size_t>(cur_len);
    const size_t c_in = static_cast<size_t>(impl_->schema.attn_dim);
    const size_t c_out = static_cast<size_t>(impl_->proj.out_dim);
    const size_t mlp_h = static_cast<size_t>(impl_->schema.mlp_hidden_dim);

    // Attention/MLP sub-buffers:
    // x_btc [tok, C_in] + norm_tmp [tok, C_in] + qkv [tok, 3*C_in] + head_out [tok, C_in] +
    // proj_acc [tok, C_out] + pooled_or_mlp [tok, max(C_out, 2*mlp_h)]
    const size_t attn_bytes =
        align_up_256(total_tok * c_in * sizeof(float)) +
        align_up_256(total_tok * c_in * sizeof(float)) +
        align_up_256(total_tok * 3ULL * c_in * sizeof(float)) +
        align_up_256(total_tok * c_in * sizeof(float)) +
        align_up_256(total_tok * c_out * sizeof(float)) +
        align_up_256(total_tok * std::max<size_t>(c_out, 2ULL * mlp_h) * sizeof(float)) +
        align_up_256(total_tok * c_out * sizeof(float));

    const size_t each_ping = align_up_256(std::max(max_act_elems, max_res_elems) * sizeof(float));
    const size_t res_b = each_ping;
    const size_t im2col_b = Impl::kIm2ColTileBytes + Impl::kIm2ColOutTileBytes;

    std::vector<size_t> reqs = {
        impl_->weight_bytes,
        each_ping,
        each_ping,
        res_b,
        Impl::kIm2ColTileBytes,
        Impl::kIm2ColOutTileBytes,
        attn_bytes,
        kBlasLtWorkspaceBytes
    };
    std::vector<VmmSubRange> ranges;
    size_t mapped = 0;
    if (!vmm_plan_ranges(reqs, 256, VmmPool::kDefaultGranularity, ranges, mapped) ||
        !vmm_validate_ranges(ranges, 256, mapped)) {
        return fail(err, "vmm_plan_ranges failed in AudioVaeEncoderGpu::plan_memory_budget");
    }

    out_budget.batch = batch;
    out_budget.stereo_channels = stereo_channels;
    out_budget.num_samples = num_samples;
    out_budget.padded_samples = padded_len;
    out_budget.latent_frames = cur_len;
    out_budget.weight_bytes = impl_->weight_bytes;
    out_budget.ping_pong_bytes = 2ULL * each_ping;
    out_budget.residual_bytes = res_b;
    out_budget.im2col_workspace_bytes = im2col_b;
    out_budget.attn_mlp_bytes = attn_bytes;
    out_budget.blaslt_workspace_bytes = kBlasLtWorkspaceBytes;
    out_budget.total_requested_bytes = ranges.back().offset + ranges.back().size;
    out_budget.total_vmm_mapped_bytes = mapped;
    out_budget.pinned_staging_bytes = kPinnedStagingBytes;
    return true;
}

bool AudioVaeEncoderGpu::stage_to_vmm(
    VmmPool& pool,
    int32_t max_batch,
    int32_t max_stereo_channels,
    int32_t max_num_samples,
    hipStream_t stream,
    std::string* err)
{
    if (!is_loaded()) return fail(err, "AudioVaeEncoderGpu::stage_to_vmm called before load()");
    AudioVaeEncoderMemoryBudget budget{};
    if (!plan_memory_budget(max_batch, max_stereo_channels, max_num_samples, budget, err)) {
        return false;
    }

    impl_->release_gpu();
    if (!pool.initialized()) {
        if (!pool.init(0, true, err)) return false;
    }
    if (!pool.allocate_stage(budget.total_requested_bytes, err)) {
        return false;
    }

    hipError_t hst = hipHostMalloc(&impl_->pinned_staging, kPinnedStagingBytes, hipHostMallocDefault);
    if (hst != hipSuccess || !impl_->pinned_staging) {
        impl_->pinned_staging = nullptr;
        pool.release_stage();
        return fail(err, std::string("hipHostMalloc 32MiB staging failed: ") + hipGetErrorString(hst));
    }

    auto upload_vec = [&](const std::vector<float>& v, const float*& out_ptr) -> bool {
        const size_t nb = align_up_256(v.size() * sizeof(float));
        void* d = pool.sub_alloc(nb, 256);
        if (!d) return fail(err, "VmmPool::sub_alloc exhausted during AudioVAE weight upload");
        if (!staged_h2d_copy(d, v.data(), v.size() * sizeof(float), impl_->pinned_staging, kPinnedStagingBytes, stream, err)) {
            return false;
        }
        out_ptr = static_cast<const float*>(d);
        return true;
    };
    auto upload_conv = [&](HostConv1d& c) -> bool {
        return upload_vec(c.weight, c.d_weight) && upload_vec(c.bias, c.d_bias);
    };
    auto upload_snake = [&](HostSnake1d& s) -> bool {
        return upload_vec(s.alpha, s.d_alpha);
    };
    auto upload_ln = [&](HostLayerNorm1d& ln) -> bool {
        return upload_vec(ln.weight, ln.d_weight) && upload_vec(ln.bias, ln.d_bias);
    };
    auto upload_lin = [&](HostLinear& l) -> bool {
        return upload_vec(l.weight, l.d_weight) && upload_vec(l.bias, l.d_bias);
    };

    bool ok = upload_conv(impl_->conv_in);
    for (auto& eb : impl_->blocks) {
        for (auto& ru : eb.res_units) {
            ok = ok && upload_snake(ru.snake1) && upload_conv(ru.conv1) &&
                 upload_snake(ru.snake2) && upload_conv(ru.conv2);
        }
        ok = ok && upload_snake(eb.snake) && upload_conv(eb.down_conv);
    }
    ok = ok && upload_snake(impl_->snake_out) && upload_conv(impl_->conv_out);
    ok = ok && upload_ln(impl_->norm1) && upload_ln(impl_->norm2) && upload_ln(impl_->norm3);
    ok = ok && upload_lin(impl_->proj) && upload_lin(impl_->qkv) && upload_lin(impl_->attn_proj);
    ok = ok && upload_ln(impl_->mlp_norm) && upload_lin(impl_->mlp_w0) && upload_lin(impl_->mlp_w1) && upload_lin(impl_->mlp_w2);
    ok = ok && upload_conv(impl_->mean_proj);
    ok = ok && upload_vec(impl_->schema.latents_mean, impl_->d_latents_mean);
    ok = ok && upload_vec(impl_->schema.latents_std, impl_->d_latents_std);
    if (!ok) {
        impl_->release_gpu();
        pool.release_stage();
        return false;
    }

    const size_t each_ping = budget.ping_pong_bytes / 2ULL;
    impl_->d_ping = static_cast<float*>(pool.sub_alloc(each_ping, 256));
    impl_->d_pong = static_cast<float*>(pool.sub_alloc(each_ping, 256));
    impl_->d_res = static_cast<float*>(pool.sub_alloc(budget.residual_bytes, 256));
    impl_->d_im2col = static_cast<float*>(pool.sub_alloc(Impl::kIm2ColTileBytes, 256));
    impl_->d_gemm_out = static_cast<float*>(pool.sub_alloc(Impl::kIm2ColOutTileBytes, 256));
    impl_->d_attn_buf = static_cast<float*>(pool.sub_alloc(budget.attn_mlp_bytes, 256));
    void* blas_ws = pool.sub_alloc(kBlasLtWorkspaceBytes, 256);

    if (!impl_->d_ping || !impl_->d_pong || !impl_->d_res || !impl_->d_im2col ||
        !impl_->d_gemm_out || !impl_->d_attn_buf || !blas_ws) {
        impl_->release_gpu();
        pool.release_stage();
        return fail(err, "VmmPool::sub_alloc failed for AudioVaeEncoderGpu workspace");
    }

    if (!impl_->blaslt.init(kBlasLtWorkspaceBytes, blas_ws, err)) {
        impl_->release_gpu();
        pool.release_stage();
        return false;
    }

    impl_->ping_pong_each_bytes = each_ping;
    impl_->res_bytes = budget.residual_bytes;
    impl_->attn_buf_bytes = budget.attn_mlp_bytes;
    impl_->staged_pool_base = pool.stage_base();
    impl_->staged_max_bs = max_batch * max_stereo_channels;
    impl_->staged_max_padded_samples = budget.padded_samples;
    impl_->staged_max_tokens = max_batch * max_stereo_channels * budget.latent_frames;
    impl_->staged = true;
    return true;
}

bool AudioVaeEncoderGpu::encode_stereo_f32_vmm(
    VmmPool& pool,
    const float* waveform_bsl,
    int32_t batch,
    int32_t stereo_channels,
    int32_t num_samples,
    std::vector<float>& out_latent_bcst,
    int32_t& out_c,
    int32_t& out_s,
    int32_t& out_t,
    hipStream_t stream,
    std::string* err)
{
    out_latent_bcst.clear();
    out_c = 0;
    out_s = 0;
    out_t = 0;
    if (!is_loaded()) return fail(err, "AudioVaeEncoderGpu is not loaded");
    if (!waveform_bsl || batch <= 0 || stereo_channels <= 0 || num_samples <= 0) {
        return fail(err, "Invalid input dimensions for AudioVaeEncoderGpu::encode_stereo_f32_vmm");
    }

    const int32_t bs = batch * stereo_channels;
    const size_t in_total = static_cast<size_t>(bs) * static_cast<size_t>(num_samples);
    for (size_t i = 0; i < in_total; ++i) {
        if (!std::isfinite(waveform_bsl[i])) {
            return fail(err, "Non-finite audio input sample");
        }
    }

    const int32_t hop = impl_->schema.hop_length;
    const int32_t padded_len = ((num_samples + hop - 1) / hop) * hop;

    if (!impl_->staged || !pool.has_active_stage() || pool.stage_base() != impl_->staged_pool_base ||
        bs > impl_->staged_max_bs || padded_len > impl_->staged_max_padded_samples) {
        if (!stage_to_vmm(pool, batch, stereo_channels, num_samples, stream, err)) {
            return false;
        }
    }

    // Copy raw waveform [bs, num_samples] into d_pong, then pad on GPU into d_ping [bs, 1, padded_len].
    if (!staged_h2d_copy(
            impl_->d_pong, waveform_bsl, in_total * sizeof(float),
            impl_->pinned_staging, kPinnedStagingBytes, stream, err)) {
        return false;
    }
    gpu_enc_kernels::launch_audio_enc_pad_waveform_f32(
        impl_->d_pong, impl_->d_ping, bs, num_samples, padded_len, stream);

    float* d_cur = impl_->d_ping;
    float* d_next = impl_->d_pong;
    float* d_res_buf = impl_->d_res;
    int32_t cur_ch = 1;
    int32_t cur_len = padded_len;
    int32_t next_len = 0;

    // encoder.block.0
    if (!impl_->run_conv1d_gpu(d_cur, bs, cur_len, impl_->conv_in, d_next, next_len, stream, err)) {
        return false;
    }
    std::swap(d_cur, d_next);
    cur_ch = impl_->conv_in.out_ch;
    cur_len = next_len;

    // encoder.block.1 .. N
    for (const auto& eb : impl_->blocks) {
        for (const auto& ru : eb.res_units) {
            gpu_enc_kernels::launch_audio_enc_snake1d_f32(
                d_cur, ru.snake1.d_alpha, d_res_buf, bs, cur_ch, cur_len, stream);
            int32_t l1 = 0;
            if (!impl_->run_conv1d_gpu(d_res_buf, bs, cur_len, ru.conv1, d_next, l1, stream, err)) {
                return false;
            }
            gpu_enc_kernels::launch_audio_enc_snake1d_f32(
                d_next, ru.snake2.d_alpha, d_next, bs, cur_ch, l1, stream);
            int32_t l2 = 0;
            if (!impl_->run_conv1d_gpu(d_next, bs, l1, ru.conv2, d_res_buf, l2, stream, err)) {
                return false;
            }
            const int32_t pad_off = (cur_len - l2) / 2;
            gpu_enc_kernels::launch_audio_enc_residual_center_add_f32(
                d_cur, d_res_buf, bs * cur_ch, cur_len, l2, pad_off, stream);
            std::swap(d_cur, d_res_buf);
            cur_len = l2;
        }
        gpu_enc_kernels::launch_audio_enc_snake1d_f32(
            d_cur, eb.snake.d_alpha, d_cur, bs, cur_ch, cur_len, stream);
        if (!impl_->run_conv1d_gpu(d_cur, bs, cur_len, eb.down_conv, d_next, next_len, stream, err)) {
            return false;
        }
        std::swap(d_cur, d_next);
        cur_ch = eb.down_conv.out_ch;
        cur_len = next_len;
    }

    // Final Snake1d + Conv1d -> [bs, C_in(2048), T]
    gpu_enc_kernels::launch_audio_enc_snake1d_f32(
        d_cur, impl_->snake_out.d_alpha, d_cur, bs, cur_ch, cur_len, stream);
    if (!impl_->run_conv1d_gpu(d_cur, bs, cur_len, impl_->conv_out, d_next, next_len, stream, err)) {
        return false;
    }
    std::swap(d_cur, d_next);
    cur_ch = impl_->conv_out.out_ch;
    cur_len = next_len;
    if (cur_len <= 0) return fail(err, "AudioVaeEncoderGpu produced zero temporal tokens");

    const int32_t T = cur_len;
    const int32_t C_in = cur_ch;
    const int32_t C_out = impl_->proj.out_dim;
    const int32_t H = impl_->schema.attn_heads;
    const int32_t D = impl_->schema.attn_head_dim;
    const int32_t mlp_h = impl_->schema.mlp_hidden_dim;
    const int32_t total_tok = bs * T;

    // Carve sub-buffers inside d_attn_buf
    uint8_t* p = reinterpret_cast<uint8_t*>(impl_->d_attn_buf);
    auto carve = [&](size_t elems) -> float* {
        float* out = reinterpret_cast<float*>(p);
        p += align_up_256(elems * sizeof(float));
        return out;
    };
    float* d_x_btc = carve(static_cast<size_t>(total_tok) * C_in);
    float* d_norm_in = carve(static_cast<size_t>(total_tok) * C_in);
    float* d_qkv = carve(static_cast<size_t>(total_tok) * 3ULL * C_in);
    float* d_head_out = carve(static_cast<size_t>(total_tok) * C_in);
    float* d_proj_out = carve(static_cast<size_t>(total_tok) * C_out);
    float* d_work_a = carve(static_cast<size_t>(total_tok) * std::max<size_t>(C_out, 2ULL * mlp_h));
    float* d_work_b = carve(static_cast<size_t>(total_tok) * C_out);

    // Transpose [bs, C_in, T] -> [bs, T, C_in]
    gpu_enc_kernels::launch_audio_enc_ncl_to_nlc_f32(d_cur, d_x_btc, bs, C_in, T, stream);

    // proj(norm3(x))
    gpu_enc_kernels::launch_audio_enc_layernorm_f32(
        d_x_btc, impl_->norm3.d_weight, impl_->norm3.d_bias, d_norm_in, total_tok, C_in, impl_->norm3.eps, stream);
    if (!impl_->blaslt.linear_f32(
            d_norm_in, impl_->proj.d_weight, impl_->proj.d_bias, d_proj_out,
            total_tok, C_out, C_in, stream, err)) {
        return false;
    }

    // qkv(norm1(x)) + CausalAttention + adaptive_avg_pool1d + attn.proj
    gpu_enc_kernels::launch_audio_enc_layernorm_f32(
        d_x_btc, impl_->norm1.d_weight, impl_->norm1.d_bias, d_norm_in, total_tok, C_in, impl_->norm1.eps, stream);
    if (!impl_->blaslt.linear_f32(
            d_norm_in, impl_->qkv.d_weight, impl_->qkv.d_bias, d_qkv,
            total_tok, 3 * C_in, C_in, stream, err)) {
        return false;
    }
    gpu_enc_kernels::launch_audio_enc_causal_attn_f32(
        d_qkv, d_head_out, bs, T, H, D, impl_->schema.attn_window_size, stream);
    gpu_enc_kernels::launch_audio_enc_head_mean_adaptive_pool_f32(
        d_head_out, d_work_a, bs, T, H, D, C_out, stream);
    if (!impl_->blaslt.linear_f32(
            d_work_a, impl_->attn_proj.d_weight, impl_->attn_proj.d_bias, d_work_b,
            total_tok, C_out, C_out, stream, err)) {
        return false;
    }
    gpu_enc_kernels::launch_audio_enc_add_inplace_f32(
        d_work_b, d_proj_out, static_cast<int64_t>(total_tok) * C_out, stream);

    // GeGluMlp(norm2(x)): norm2 -> mlp.norm -> w0/w1 -> gelu_tanh(w0)*w1 -> w2 -> residual
    gpu_enc_kernels::launch_audio_enc_layernorm_f32(
        d_proj_out, impl_->norm2.d_weight, impl_->norm2.d_bias, d_work_b, total_tok, C_out, impl_->norm2.eps, stream);
    gpu_enc_kernels::launch_audio_enc_layernorm_f32(
        d_work_b, impl_->mlp_norm.d_weight, impl_->mlp_norm.d_bias, d_work_b, total_tok, C_out, impl_->mlp_norm.eps, stream);

    float* d_w0 = d_work_a;
    float* d_w1 = d_work_a + static_cast<size_t>(total_tok) * mlp_h;
    if (!impl_->blaslt.linear_f32(
            d_work_b, impl_->mlp_w0.d_weight, impl_->mlp_w0.d_bias, d_w0,
            total_tok, mlp_h, C_out, stream, err) ||
        !impl_->blaslt.linear_f32(
            d_work_b, impl_->mlp_w1.d_weight, impl_->mlp_w1.d_bias, d_w1,
            total_tok, mlp_h, C_out, stream, err)) {
        return false;
    }
    gpu_enc_kernels::launch_audio_enc_geglu_mul_f32(
        d_w0, d_w1, d_w0, static_cast<int64_t>(total_tok) * mlp_h, stream);
    if (!impl_->blaslt.linear_f32(
            d_w0, impl_->mlp_w2.d_weight, impl_->mlp_w2.d_bias, d_work_b,
            total_tok, C_out, mlp_h, stream, err)) {
        return false;
    }
    gpu_enc_kernels::launch_audio_enc_add_inplace_f32(
        d_work_b, d_proj_out, static_cast<int64_t>(total_tok) * C_out, stream);

    // Transpose [bs, T, C_out] -> [bs, C_out, T] into d_cur
    gpu_enc_kernels::launch_audio_enc_nlc_to_ncl_f32(d_proj_out, d_cur, bs, C_out, T, stream);

    // mean_proj -> [bs, C_lat, z_len]
    int32_t z_len = 0;
    if (!impl_->run_conv1d_gpu(d_cur, bs, T, impl_->mean_proj, d_next, z_len, stream, err)) {
        return false;
    }
    const int32_t C_lat = impl_->schema.latent_channels;

    // Normalize + permute [B, S, C_lat, z_len] -> [B, C_lat, S, z_len] into d_cur
    gpu_enc_kernels::launch_audio_enc_pack_norm_latents_f32(
        d_next, impl_->d_latents_mean, impl_->d_latents_std, d_cur,
        batch, stereo_channels, C_lat, z_len, stream);

    const size_t out_numel = static_cast<size_t>(batch) * static_cast<size_t>(C_lat) *
                             static_cast<size_t>(stereo_channels) * static_cast<size_t>(z_len);
    out_latent_bcst.resize(out_numel);
    if (!staged_d2h_copy(
            out_latent_bcst.data(), d_cur, out_numel * sizeof(float),
            impl_->pinned_staging, kPinnedStagingBytes, stream, err)) {
        out_latent_bcst.clear();
        return false;
    }

    for (float v : out_latent_bcst) {
        if (!std::isfinite(v)) {
            out_latent_bcst.clear();
            return fail(err, "Non-finite value produced in GPU audio VAE latent output");
        }
    }
    out_c = C_lat;
    out_s = stereo_channels;
    out_t = z_len;
    return true;
}

bool AudioVaeEncoderGpu::encode_stereo_f32(
    const float* waveform_bsl,
    int32_t batch,
    int32_t stereo_channels,
    int32_t num_samples,
    std::vector<float>& out_latent_bcst,
    int32_t& out_c,
    int32_t& out_s,
    int32_t& out_t,
    int32_t max_threads,
    std::string* err) const
{
    (void)max_threads;
    if (!is_loaded()) return fail(err, "AudioVaeEncoderGpu is not loaded");
    AudioVaeEncoderGpu tmp_enc;
    tmp_enc.impl_->init_host_view_from(*impl_);
    VmmPool transient_pool;
    if (!transient_pool.init(0, true, err)) {
        return false;
    }
    const bool ok = tmp_enc.encode_stereo_f32_vmm(
        transient_pool, waveform_bsl, batch, stereo_channels, num_samples,
        out_latent_bcst, out_c, out_s, out_t, nullptr, err);
    tmp_enc.release_gpu();
    transient_pool.release_stage();
    return ok;
}

bool AudioVaeEncoderGpu::encode_f32(
    const float* stereo_planar_2xn,
    int32_t num_samples,
    std::vector<float>& out_latent_1cst,
    int32_t& out_c,
    int32_t& out_s,
    int32_t& out_t,
    int32_t max_threads,
    std::string* err) const
{
    return encode_stereo_f32(
        stereo_planar_2xn, 1, 2, num_samples,
        out_latent_1cst, out_c, out_s, out_t, max_threads, err);
}

} // namespace r9700::audio_vae
