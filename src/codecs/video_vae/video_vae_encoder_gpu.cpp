#include "codecs/video_vae/video_vae_encoder_gpu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace r9700::video_vae {

namespace {

constexpr std::array<float, 3> kImgMean = {0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kImgStd = {0.229f, 0.224f, 0.225f};

struct SpatialPad2D {
    int32_t left = 0;
    int32_t right = 0;
    int32_t top = 0;
    int32_t bottom = 0;
};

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
    const auto kp = json.find("\"" + key + "\"");
    const auto lb = (kp == std::string::npos) ? std::string::npos : json.find('[', kp);
    const auto rb = (lb == std::string::npos) ? std::string::npos : json.find(']', lb);
    if (rb == std::string::npos) return false;
    out.clear();
    for (const char *cur = json.c_str() + lb + 1, *end = json.c_str() + rb; cur < end;) {
        while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        out.push_back(std::strtof(cur, &next));
        if (next == cur) return false;
        cur = next;
    }
    return !out.empty();
}

bool parse_json_ints(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto lb = (kp == std::string::npos) ? std::string::npos : json.find('[', kp);
    const auto rb = (lb == std::string::npos) ? std::string::npos : json.find(']', lb);
    if (rb == std::string::npos) return false;
    out.clear();
    for (const char *cur = json.c_str() + lb + 1, *end = json.c_str() + rb; cur < end;) {
        while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        const long v = std::strtol(cur, &next, 10);
        if (next == cur) return false;
        out.push_back(static_cast<int32_t>(v));
        cur = next;
    }
    return !out.empty();
}

bool parse_json_int_scalar(const std::string& json, const std::string& key, int32_t& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto colon = (kp == std::string::npos) ? std::string::npos : json.find(':', kp);
    if (colon == std::string::npos) return false;
    const char* cur = json.c_str() + colon + 1;
    while (*cur && std::isspace(static_cast<unsigned char>(*cur))) ++cur;
    char* next = nullptr;
    const long v = std::strtol(cur, &next, 10);
    if (next == cur) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool load_vec1d(const SafetensorsMmap& st, const std::string& key, std::vector<float>& out, std::string* err) {
    if (!st.has(key)) return fail(err, "Missing 1D tensor: " + key);
    const auto& e = st.at(key);
    if (e.shape.size() != 1 || e.shape[0] <= 0 || !is_float_dtype(e.dtype)) {
        return fail(err, "Invalid 1D float tensor: " + key);
    }
    out.resize(static_cast<size_t>(e.shape[0]));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = read_elem_f32(e.host_ptr, e.dtype, i);
    }
    return true;
}

struct HostNorm3D {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t channels = 0;
    const float* d_weight = nullptr;
    const float* d_bias = nullptr;
};

struct HostCausalConv3D {
    const void* raw_weight_ptr = nullptr;
    DType raw_weight_dtype = DType::F16;
    size_t raw_weight_bytes = 0;
    std::vector<float> bias;

    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;
    int32_t stride_t = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t pad_t = 0;
    SpatialPad2D spatial_pad{};

    const void* d_weight_ok = nullptr;
    const float* d_bias = nullptr;

    size_t numel() const noexcept {
        return static_cast<size_t>(out_ch) * static_cast<size_t>(in_ch) *
               static_cast<size_t>(k_t) * static_cast<size_t>(k_h) * static_cast<size_t>(k_w);
    }
};

struct HostResBlock3D {
    bool is_shortcut_only = false;
    bool has_nin_shortcut = false;
    HostNorm3D norm1;
    HostNorm3D norm2;
    HostCausalConv3D conv1;
    HostCausalConv3D conv2;
    HostCausalConv3D nin_shortcut;
};

struct HostDownLevel3D {
    std::vector<HostResBlock3D> blocks;
    bool has_downsample = false;
    HostCausalConv3D downsample;
};

inline bool causal_conv3d_out_dims(
    const HostCausalConv3D& cl,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w) noexcept
{
    const int32_t front_t = 2 * cl.pad_t;
    const int32_t t_num = in_t + front_t - cl.k_t;
    const int32_t h_num = in_h + cl.spatial_pad.top + cl.spatial_pad.bottom - cl.k_h;
    const int32_t w_num = in_w + cl.spatial_pad.left + cl.spatial_pad.right - cl.k_w;
    if (t_num < 0 || h_num < 0 || w_num < 0) return false;
    out_t = t_num / cl.stride_t + 1;
    out_h = h_num / cl.stride_h + 1;
    out_w = w_num / cl.stride_w + 1;
    return (out_t > 0 && out_h > 0 && out_w > 0);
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
        return fail(err, "Invalid pointers in VideoVAE staged_h2d_copy");
    }
    const auto* src_b = static_cast<const uint8_t*>(src_host);
    auto* dst_b = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(pinned_cap, nbytes - off);
        std::memcpy(pinned_buf, src_b + off, chunk);
        hipError_t st = hipMemcpyAsync(dst_b + off, pinned_buf, chunk, hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipMemcpyAsync H2D failed: ") + hipGetErrorString(st));
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipStreamSynchronize H2D failed: ") + hipGetErrorString(st));
        }
        off += chunk;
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
        return fail(err, "Invalid pointers in VideoVAE staged_d2h_copy");
    }
    const auto* src_b = static_cast<const uint8_t*>(src_dev);
    auto* dst_b = static_cast<uint8_t*>(dst_host);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(pinned_cap, nbytes - off);
        hipError_t st = hipMemcpyAsync(pinned_buf, src_b + off, chunk, hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipMemcpyAsync D2H failed: ") + hipGetErrorString(st));
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) {
            return fail(err, std::string("hipStreamSynchronize D2H failed: ") + hipGetErrorString(st));
        }
        std::memcpy(dst_b + off, pinned_buf, chunk);
        off += chunk;
    }
    return true;
}

} // namespace

SpatialTileAxisPlan plan_spatial_tile_axis(
    int32_t input_len,
    int32_t tile_size,
    int32_t tile_overlap_min,
    int32_t vae_ratio)
{
    SpatialTileAxisPlan plan;
    if (input_len <= 0 || tile_size <= 0 || vae_ratio <= 0) {
        return plan;
    }
    if (tile_size >= input_len) {
        plan.starts = {0};
        plan.lens = {input_len};
        plan.overlaps.clear();
        return plan;
    }
    int32_t n = (input_len + tile_size - 1) / tile_size;
    int32_t rem = 0;
    while (true) {
        plan.overlaps.assign(static_cast<size_t>(n - 1), tile_overlap_min);
        rem = tile_size * n - (n - 1) * tile_overlap_min - input_len;
        if (rem < 0) {
            ++n;
        } else {
            break;
        }
    }
    const int32_t rem_units = rem / vae_ratio;
    for (int32_t i = 0; i < rem_units; ++i) {
        plan.overlaps[static_cast<size_t>(i % (n - 1))] += vae_ratio;
    }
    plan.starts.assign(1, 0);
    for (int32_t i = 0; i < n - 1; ++i) {
        plan.starts.push_back(plan.starts.back() + tile_size - plan.overlaps[static_cast<size_t>(i)]);
    }
    plan.lens.assign(static_cast<size_t>(n), tile_size);
    return plan;
}

SpatialTileGridPlan plan_spatial_tile_grid(
    int32_t height,
    int32_t width,
    int32_t tile_size,
    int32_t tile_overlap_min,
    int32_t vae_ratio)
{
    SpatialTileGridPlan g;
    if (height <= 0 || width <= 0 || tile_size <= 0 || vae_ratio <= 0) {
        return g;
    }
    g.input_h = height;
    g.input_w = width;
    g.latent_h = height / vae_ratio;
    g.latent_w = width / vae_ratio;
    g.ratio = vae_ratio;
    g.tiled = (height > tile_size || width > tile_size);
    g.y_axis = plan_spatial_tile_axis(height, tile_size, tile_overlap_min, vae_ratio);
    g.x_axis = plan_spatial_tile_axis(width, tile_size, tile_overlap_min, vae_ratio);
    return g;
}

TemporalClipChunkPlan plan_temporal_clip_chunks(
    int32_t num_frames,
    int32_t clip_length,
    int32_t token_drop,
    int32_t temporal_downsample)
{
    TemporalClipChunkPlan p;
    if (num_frames <= 0 || clip_length <= 0 || temporal_downsample <= 0) {
        return p;
    }
    p.num_frames = num_frames;
    p.clip_length = clip_length;
    p.token_drop = token_drop;
    p.temporal_downsample = temporal_downsample;
    if (num_frames == 1) {
        p.single_frame_mode = true;
        p.num_chunks = 1;
        p.tokens_per_chunk = 1;
        p.raw_total_tokens = 1;
        p.kept_tokens = 1;
        p.chunk_start_frame = {0};
        p.chunk_valid_frames = {1};
        return p;
    }
    p.single_frame_mode = false;
    p.num_chunks = (num_frames + clip_length - 1) / clip_length;
    // Two 2x causal temporal downsamples on clip_length=17 -> ((17+2-3)/2+1)=9 -> ((9+2-3)/2+1)=5
    int32_t tok = clip_length;
    int32_t td = temporal_downsample;
    while (td >= 2) {
        tok = (tok + 2 - 3) / 2 + 1;
        td /= 2;
    }
    p.tokens_per_chunk = tok;
    p.raw_total_tokens = p.num_chunks * tok;
    p.kept_tokens = p.raw_total_tokens - ((token_drop > 0) ? token_drop : 0);
    p.chunk_start_frame.resize(static_cast<size_t>(p.num_chunks));
    p.chunk_valid_frames.resize(static_cast<size_t>(p.num_chunks));
    for (int32_t ci = 0; ci < p.num_chunks; ++ci) {
        const int32_t f0 = ci * clip_length;
        p.chunk_start_frame[static_cast<size_t>(ci)] = f0;
        p.chunk_valid_frames[static_cast<size_t>(ci)] = std::min(clip_length, num_frames - f0);
    }
    return p;
}

void compute_linear_feather_ramp(
    int32_t overlap_ext,
    std::vector<float>& out_prev_w,
    std::vector<float>& out_cur_w)
{
    out_prev_w.clear();
    out_cur_w.clear();
    if (overlap_ext <= 0) return;
    out_prev_w.resize(static_cast<size_t>(overlap_ext));
    out_cur_w.resize(static_cast<size_t>(overlap_ext));
    for (int32_t i = 0; i < overlap_ext; ++i) {
        const float wb = static_cast<float>(i) / static_cast<float>(overlap_ext);
        out_cur_w[static_cast<size_t>(i)] = wb;
        out_prev_w[static_cast<size_t>(i)] = 1.0f - wb;
    }
}

upscaler_3d::L3Conv3dTilePlan plan_video_enc_l3_conv3d_tiling(
    int32_t out_t,
    int32_t out_h,
    int32_t out_w,
    int32_t in_channels,
    int32_t out_channels,
    int32_t k_t,
    int32_t k_h,
    int32_t k_w,
    size_t elem_bytes,
    size_t max_col_bytes,
    size_t max_acc_bytes)
{
    upscaler_3d::L3Conv3dTilePlan plan;
    if (out_t <= 0 || out_h <= 0 || out_w <= 0 || in_channels <= 0 || out_channels <= 0 ||
        k_t <= 0 || k_h <= 0 || k_w <= 0 || elem_bytes == 0) {
        return plan;
    }
    const int64_t m_total = static_cast<int64_t>(out_t) * out_h * out_w;
    const int64_t k_dim = static_cast<int64_t>(in_channels) * k_t * k_h * k_w;
    plan.total_tokens = static_cast<int32_t>(m_total);
    plan.k_dim = static_cast<int32_t>(k_dim);
    plan.out_channels = out_channels;
    plan.weight_bytes = static_cast<size_t>(out_channels) * static_cast<size_t>(k_dim) * elem_bytes;

    const size_t bytes_per_col_row = static_cast<size_t>(k_dim) * elem_bytes;
    const size_t bytes_per_acc_row = static_cast<size_t>(out_channels) * sizeof(float);

    const size_t max_rows_col = bytes_per_col_row > 0 ? (max_col_bytes / bytes_per_col_row) : 1;
    const size_t max_rows_acc = bytes_per_acc_row > 0 ? (max_acc_bytes / bytes_per_acc_row) : 1;
    size_t max_rows = std::min(max_rows_col, max_rows_acc);
    if (max_rows >= 64) {
        max_rows = (max_rows / 64) * 64;
    }
    if (max_rows == 0) {
        max_rows = 1;
    }

    const int32_t tile_m = static_cast<int32_t>(std::min<int64_t>(m_total, static_cast<int64_t>(max_rows)));
    plan.tile_tokens = tile_m;
    plan.num_tiles = static_cast<int32_t>((m_total + tile_m - 1) / tile_m);
    plan.col_tile_bytes = static_cast<size_t>(tile_m) * bytes_per_col_row;
    plan.acc_tile_bytes = static_cast<size_t>(tile_m) * bytes_per_acc_row;
    return plan;
}

struct VideoVaeEncoderGpu::Impl {
    static constexpr int32_t kGroupNormGroups = 32;
    static constexpr float kGroupNormEps = 1e-6f;

    bool loaded = false;
    SafetensorsMmap mmap{};
    VideoVaeMultiFrameSchema schema{};
    DType comp_dtype = DType::F16;

    HostCausalConv3D conv_in{};
    std::vector<HostDownLevel3D> levels{};
    HostNorm3D norm_out{};
    HostCausalConv3D conv_out{};
    HostCausalConv3D quant_conv{};

    size_t weight_bytes = 0;
    size_t max_raw_weight_tensor_bytes = 0;

    // GPU stage state
    bool staged = false;
    void* staged_pool_base = nullptr;
    int32_t staged_max_t = 0;
    int32_t staged_max_h = 0;
    int32_t staged_max_w = 0;

    void* pinned_staging = nullptr;
    kernels::BlasLtContext blaslt{};

    void* d_act_a = nullptr;
    void* d_act_b = nullptr;
    void* d_act_c = nullptr;
    void* d_col = nullptr;
    float* d_acc_f32 = nullptr;
    float* d_gn_scratch = nullptr;
    float* d_gn_mean = nullptr;
    float* d_gn_rstd = nullptr;

    ~Impl() {
        release_gpu();
    }

    void clear_device_ptrs() noexcept {
        auto clear_norm = [](HostNorm3D& n) {
            n.d_weight = nullptr;
            n.d_bias = nullptr;
        };
        auto clear_conv = [](HostCausalConv3D& c) {
            c.d_weight_ok = nullptr;
            c.d_bias = nullptr;
        };
        clear_conv(conv_in);
        for (auto& dl : levels) {
            for (auto& rb : dl.blocks) {
                if (rb.has_nin_shortcut) clear_conv(rb.nin_shortcut);
                if (!rb.is_shortcut_only) {
                    clear_norm(rb.norm1);
                    clear_conv(rb.conv1);
                    clear_norm(rb.norm2);
                    clear_conv(rb.conv2);
                }
            }
            if (dl.has_downsample) clear_conv(dl.downsample);
        }
        clear_norm(norm_out);
        clear_conv(conv_out);
        clear_conv(quant_conv);
    }

    void init_host_view_from(const Impl& src) {
        loaded = src.loaded;
        schema = src.schema;
        comp_dtype = src.comp_dtype;
        conv_in = src.conv_in;
        levels = src.levels;
        norm_out = src.norm_out;
        conv_out = src.conv_out;
        quant_conv = src.quant_conv;
        weight_bytes = src.weight_bytes;
        max_raw_weight_tensor_bytes = src.max_raw_weight_tensor_bytes;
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
        staged_max_t = 0;
        staged_max_h = 0;
        staged_max_w = 0;
        d_act_a = nullptr;
        d_act_b = nullptr;
        d_act_c = nullptr;
        d_col = nullptr;
        d_acc_f32 = nullptr;
        d_gn_scratch = nullptr;
        d_gn_mean = nullptr;
        d_gn_rstd = nullptr;
    }

    size_t compute_weight_bytes() {
        const size_t eb = dtype_bytes(comp_dtype);
        size_t total = 0;
        max_raw_weight_tensor_bytes = 0;
        auto add_norm = [&](const HostNorm3D& n) {
            total += align_up_256(n.weight.size() * sizeof(float));
            total += align_up_256(n.bias.size() * sizeof(float));
        };
        auto add_conv = [&](const HostCausalConv3D& c) {
            total += align_up_256(c.numel() * eb);
            total += align_up_256(c.bias.size() * sizeof(float));
            max_raw_weight_tensor_bytes = std::max(max_raw_weight_tensor_bytes, c.raw_weight_bytes);
        };

        add_conv(conv_in);
        for (const auto& dl : levels) {
            for (const auto& rb : dl.blocks) {
                if (rb.has_nin_shortcut) add_conv(rb.nin_shortcut);
                if (!rb.is_shortcut_only) {
                    add_norm(rb.norm1);
                    add_conv(rb.conv1);
                    add_norm(rb.norm2);
                    add_conv(rb.conv2);
                }
            }
            if (dl.has_downsample) add_conv(dl.downsample);
        }
        add_norm(norm_out);
        add_conv(conv_out);
        if (schema.has_quant_conv) add_conv(quant_conv);
        return total;
    }

    bool run_gn_silu_gpu(
        const void* d_in,
        const HostNorm3D& norm,
        void* d_out,
        int32_t t,
        int32_t h,
        int32_t w,
        hipStream_t stream) const
    {
        gpu_enc_kernels::launch_video_enc_temporal_groupnorm_stats_ndhwc(
            d_in, comp_dtype, d_gn_scratch, d_gn_mean, d_gn_rstd,
            t, h, w, norm.channels, kGroupNormGroups, kGroupNormEps, stream);
        gpu_enc_kernels::launch_video_enc_temporal_groupnorm_silu_ndhwc(
            d_in, comp_dtype, norm.d_weight, norm.d_bias, d_gn_mean, d_gn_rstd,
            d_out, comp_dtype, t, h, w, norm.channels, kGroupNormGroups, stream);
        return true;
    }

    bool run_causal_conv3d_gpu(
        const HostCausalConv3D& cl,
        const void* d_in_ndhwc,
        int32_t in_t,
        int32_t in_h,
        int32_t in_w,
        const void* d_residual_ndhwc,
        void* d_out_ndhwc,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        hipStream_t stream,
        std::string* err)
    {
        if (!causal_conv3d_out_dims(cl, in_t, in_h, in_w, out_t, out_h, out_w)) {
            return fail(err, "CausalConv3D produced invalid output dimensions");
        }
        const size_t eb = dtype_bytes(comp_dtype);
        const auto plan = plan_video_enc_l3_conv3d_tiling(
            out_t, out_h, out_w, cl.in_ch, cl.out_ch, cl.k_t, cl.k_h, cl.k_w,
            eb, kL3MaxColBytes, kL3MaxAccBytes);
        if (plan.total_tokens <= 0 || plan.tile_tokens <= 0) {
            return fail(err, "Invalid L3 Conv3D tile plan");
        }

        const int32_t front_t = 2 * cl.pad_t;
        for (int32_t row0 = 0; row0 < plan.total_tokens; row0 += plan.tile_tokens) {
            const int32_t m_cur = std::min(plan.tile_tokens, plan.total_tokens - row0);
            gpu_enc_kernels::launch_video_enc_causal_im2col3d_ndhwc_tile(
                d_in_ndhwc, comp_dtype, d_col,
                in_t, in_h, in_w, cl.in_ch, out_h, out_w,
                cl.k_t, cl.k_h, cl.k_w,
                cl.stride_t, cl.stride_h, cl.stride_w,
                front_t, cl.spatial_pad.top, cl.spatial_pad.left,
                row0, m_cur, stream);

            if (!blaslt.gemm(
                    d_col, comp_dtype, cl.d_weight_ok, comp_dtype, /*b_transposed=*/true,
                    d_acc_f32, DType::F32,
                    m_cur, cl.out_ch, plan.k_dim, 1.0f, 0.0f, nullptr, stream, err)) {
                return false;
            }

            const size_t row_byte_off = static_cast<size_t>(row0) * static_cast<size_t>(cl.out_ch) * eb;
            const void* res_row = d_residual_ndhwc
                ? static_cast<const void*>(static_cast<const uint8_t*>(d_residual_ndhwc) + row_byte_off)
                : nullptr;
            void* out_row = static_cast<void*>(static_cast<uint8_t*>(d_out_ndhwc) + row_byte_off);
            gpu_enc_kernels::launch_video_enc_f32_bias_residual_to_ndhwc(
                d_acc_f32, cl.d_bias, res_row, comp_dtype, out_row, m_cur, cl.out_ch, stream);
        }
        return true;
    }

    bool encode_tile_moments_gpu(
        const float* host_tile_ncthw,
        int32_t in_t,
        int32_t in_h,
        int32_t in_w,
        bool apply_imagenet_norm,
        std::vector<float>& out_moments_ncthw,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        hipStream_t stream,
        std::string* err)
    {
        const size_t in_f32_bytes = static_cast<size_t>(schema.in_channels) *
                                    static_cast<size_t>(in_t) * static_cast<size_t>(in_h) *
                                    static_cast<size_t>(in_w) * sizeof(float);
        // Stage FP32 tile into d_act_b, then convert NCTHW -> NDHWC (comp_dtype) into d_act_a.
        if (!staged_h2d_copy(d_act_b, host_tile_ncthw, in_f32_bytes, pinned_staging, kPinnedStagingBytes, stream, err)) {
            return false;
        }
        gpu_enc_kernels::launch_video_enc_ncthw_to_ndhwc(
            static_cast<const float*>(d_act_b), d_act_a, comp_dtype,
            schema.in_channels, in_t, in_h, in_w, apply_imagenet_norm, stream);

        void* buf_cur = d_act_a;
        void* buf_tmp1 = d_act_b;
        void* buf_tmp2 = d_act_c;

        int32_t cur_c = schema.in_channels;
        int32_t cur_t = in_t;
        int32_t cur_h = in_h;
        int32_t cur_w = in_w;
        int32_t nt = 0, nh = 0, nw = 0;

        if (!run_causal_conv3d_gpu(conv_in, buf_cur, cur_t, cur_h, cur_w, nullptr, buf_tmp1, nt, nh, nw, stream, err)) {
            return false;
        }
        std::swap(buf_cur, buf_tmp1);
        cur_c = conv_in.out_ch;
        cur_t = nt;
        cur_h = nh;
        cur_w = nw;
        (void)cur_c;

        for (const auto& dl : levels) {
            for (const auto& rb : dl.blocks) {
                if (rb.is_shortcut_only) {
                    if (rb.has_nin_shortcut) {
                        if (!run_causal_conv3d_gpu(
                                rb.nin_shortcut, buf_cur, cur_t, cur_h, cur_w,
                                nullptr, buf_tmp1, nt, nh, nw, stream, err)) {
                            return false;
                        }
                        std::swap(buf_cur, buf_tmp1);
                        cur_c = rb.nin_shortcut.out_ch;
                        cur_t = nt;
                        cur_h = nh;
                        cur_w = nw;
                    }
                    continue;
                }

                run_gn_silu_gpu(buf_cur, rb.norm1, buf_tmp1, cur_t, cur_h, cur_w, stream);
                int32_t c1_t = 0, c1_h = 0, c1_w = 0;
                if (!run_causal_conv3d_gpu(
                        rb.conv1, buf_tmp1, cur_t, cur_h, cur_w,
                        nullptr, buf_tmp2, c1_t, c1_h, c1_w, stream, err)) {
                    return false;
                }

                if (rb.has_nin_shortcut) {
                    int32_t sc_t = 0, sc_h = 0, sc_w = 0;
                    if (!run_causal_conv3d_gpu(
                            rb.nin_shortcut, buf_cur, cur_t, cur_h, cur_w,
                            nullptr, buf_tmp1, sc_t, sc_h, sc_w, stream, err)) {
                        return false;
                    }
                }

                // In-place GroupNorm + SiLU on buf_tmp2 (stats finalized before elementwise pass)
                run_gn_silu_gpu(buf_tmp2, rb.norm2, buf_tmp2, c1_t, c1_h, c1_w, stream);

                const void* sc_ptr = rb.has_nin_shortcut ? buf_tmp1 : buf_cur;
                void* out_ptr = rb.has_nin_shortcut ? buf_cur : buf_tmp1;
                int32_t c2_t = 0, c2_h = 0, c2_w = 0;
                if (!run_causal_conv3d_gpu(
                        rb.conv2, buf_tmp2, c1_t, c1_h, c1_w,
                        sc_ptr, out_ptr, c2_t, c2_h, c2_w, stream, err)) {
                    return false;
                }
                if (!rb.has_nin_shortcut) {
                    std::swap(buf_cur, buf_tmp1);
                }
                cur_c = rb.conv2.out_ch;
                cur_t = c2_t;
                cur_h = c2_h;
                cur_w = c2_w;
            }

            if (dl.has_downsample) {
                if (!run_causal_conv3d_gpu(
                        dl.downsample, buf_cur, cur_t, cur_h, cur_w,
                        nullptr, buf_tmp1, nt, nh, nw, stream, err)) {
                    return false;
                }
                std::swap(buf_cur, buf_tmp1);
                cur_c = dl.downsample.out_ch;
                cur_t = nt;
                cur_h = nh;
                cur_w = nw;
            }
        }

        run_gn_silu_gpu(buf_cur, norm_out, buf_tmp1, cur_t, cur_h, cur_w, stream);
        if (!run_causal_conv3d_gpu(
                conv_out, buf_tmp1, cur_t, cur_h, cur_w,
                nullptr, buf_cur, nt, nh, nw, stream, err)) {
            return false;
        }
        cur_c = conv_out.out_ch;
        cur_t = nt;
        cur_h = nh;
        cur_w = nw;

        if (schema.has_quant_conv) {
            if (!run_causal_conv3d_gpu(
                    quant_conv, buf_cur, cur_t, cur_h, cur_w,
                    nullptr, buf_tmp1, nt, nh, nw, stream, err)) {
                return false;
            }
            std::swap(buf_cur, buf_tmp1);
            cur_c = quant_conv.out_ch;
            cur_t = nt;
            cur_h = nh;
            cur_w = nw;
        }

        out_c = cur_c;
        out_t = cur_t;
        out_h = cur_h;
        out_w = cur_w;
        const size_t out_numel = static_cast<size_t>(out_c) * static_cast<size_t>(out_t) *
                                 static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
        gpu_enc_kernels::launch_video_enc_ndhwc_to_ncthw_f32(
            buf_cur, comp_dtype, static_cast<float*>(buf_tmp1), out_c, out_t, out_h, out_w, stream);

        out_moments_ncthw.resize(out_numel);
        return staged_d2h_copy(
            out_moments_ncthw.data(), buf_tmp1, out_numel * sizeof(float),
            pinned_staging, kPinnedStagingBytes, stream, err);
    }

    bool adaptive_encode_clip_gpu(
        const float* input_ncthw,
        int32_t in_t,
        int32_t in_h,
        int32_t in_w,
        bool apply_imagenet_norm,
        bool use_tiling,
        std::vector<float>& out_moments,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w,
        hipStream_t stream,
        std::string* err)
    {
        const int32_t ratio = schema.spatial_downsample_factor;
        if (!use_tiling || (in_h <= schema.tile_size && in_w <= schema.tile_size)) {
            return encode_tile_moments_gpu(
                input_ncthw, in_t, in_h, in_w, apply_imagenet_norm,
                out_moments, out_c, out_t, out_h, out_w, stream, err);
        }

        const auto grid = plan_spatial_tile_grid(in_h, in_w, schema.tile_size, schema.tile_overlap_min, ratio);
        const auto& ys = grid.y_axis.starts;
        const auto& yl = grid.y_axis.lens;
        const auto& yo = grid.y_axis.overlaps;
        const auto& xs = grid.x_axis.starts;
        const auto& xl = grid.x_axis.lens;
        const auto& xo = grid.x_axis.overlaps;
        const int32_t ny = static_cast<int32_t>(ys.size());
        const int32_t nx = static_cast<int32_t>(xs.size());

        std::vector<std::vector<float>> tiles(static_cast<size_t>(ny * nx));
        std::vector<int32_t> tile_th(static_cast<size_t>(ny * nx), 0);
        std::vector<int32_t> tile_tw(static_cast<size_t>(ny * nx), 0);
        int32_t m_ch = 0;
        int32_t m_t = 0;

        const size_t in_hw = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        const size_t in_thw = static_cast<size_t>(in_t) * in_hw;
        std::vector<float> sub_in;

        for (int32_t iy = 0; iy < ny; ++iy) {
            for (int32_t ix = 0; ix < nx; ++ix) {
                const int32_t sub_h = yl[static_cast<size_t>(iy)];
                const int32_t sub_w = xl[static_cast<size_t>(ix)];
                sub_in.resize(static_cast<size_t>(schema.in_channels) * static_cast<size_t>(in_t) *
                              static_cast<size_t>(sub_h) * static_cast<size_t>(sub_w));
                for (int32_t c = 0; c < schema.in_channels; ++c) {
                    for (int32_t t = 0; t < in_t; ++t) {
                        const float* src_plane = input_ncthw + static_cast<size_t>(c) * in_thw + static_cast<size_t>(t) * in_hw;
                        float* dst_plane = sub_in.data() + (static_cast<size_t>(c) * static_cast<size_t>(in_t) + static_cast<size_t>(t)) * static_cast<size_t>(sub_h * sub_w);
                        for (int32_t r = 0; r < sub_h; ++r) {
                            std::memcpy(
                                dst_plane + static_cast<size_t>(r * sub_w),
                                src_plane + static_cast<size_t>((ys[static_cast<size_t>(iy)] + r) * in_w + xs[static_cast<size_t>(ix)]),
                                static_cast<size_t>(sub_w) * sizeof(float));
                        }
                    }
                }
                int32_t tc = 0, tt = 0, th = 0, tw = 0;
                const size_t idx = static_cast<size_t>(iy * nx + ix);
                if (!encode_tile_moments_gpu(
                        sub_in.data(), in_t, sub_h, sub_w, apply_imagenet_norm,
                        tiles[idx], tc, tt, th, tw, stream, err)) {
                    return false;
                }
                m_ch = tc;
                m_t = tt;
                tile_th[idx] = th;
                tile_tw[idx] = tw;
            }
        }

        const int32_t lh = grid.latent_h;
        const int32_t lw = grid.latent_w;
        out_c = m_ch;
        out_t = m_t;
        out_h = lh;
        out_w = lw;
        out_moments.assign(static_cast<size_t>(m_ch) * static_cast<size_t>(m_t) *
                           static_cast<size_t>(lh) * static_cast<size_t>(lw), 0.0f);

        const int32_t ct_planes = m_ch * m_t;
        std::vector<float> wa_vec, wb_vec;
        for (int32_t iy = 0; iy < ny; ++iy) {
            const int32_t ty0 = ys[static_cast<size_t>(iy)] / ratio;
            const int32_t o_top = (iy > 0) ? (yo[static_cast<size_t>(iy - 1)] / ratio) : 0;
            const int32_t o_bot = (iy + 1 < ny) ? (yo[static_cast<size_t>(iy)] / ratio) : 0;
            for (int32_t ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy * nx + ix);
                const int32_t th = tile_th[idx];
                const int32_t tw = tile_tw[idx];
                const int32_t tx0 = xs[static_cast<size_t>(ix)] / ratio;
                const int32_t o_left = (ix > 0) ? (xo[static_cast<size_t>(ix - 1)] / ratio) : 0;
                const int32_t o_right = (ix + 1 < nx) ? (xo[static_cast<size_t>(ix)] / ratio) : 0;
                std::vector<float> cur = tiles[idx];

                if (iy > 0 && o_top > 0) {
                    const size_t top_idx = static_cast<size_t>((iy - 1) * nx + ix);
                    const int32_t pth = tile_th[top_idx];
                    const int32_t ext = std::min({pth, th, o_top});
                    compute_linear_feather_ramp(ext, wa_vec, wb_vec);
                    for (int32_t ct = 0; ct < ct_planes; ++ct) {
                        const float* prev_p = tiles[top_idx].data() + static_cast<size_t>(ct) * static_cast<size_t>(pth * tw);
                        float* cur_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                        for (int32_t r = 0; r < ext; ++r) {
                            const float wa = wa_vec[static_cast<size_t>(r)];
                            const float wb = wb_vec[static_cast<size_t>(r)];
                            for (int32_t col = 0; col < tw; ++col) {
                                cur_p[r * tw + col] = prev_p[(pth - ext + r) * tw + col] * wa + cur_p[r * tw + col] * wb;
                            }
                        }
                    }
                }
                if (ix > 0 && o_left > 0) {
                    const size_t left_idx = static_cast<size_t>(iy * nx + (ix - 1));
                    const int32_t ptw = tile_tw[left_idx];
                    const int32_t ext = std::min({ptw, tw, o_left});
                    compute_linear_feather_ramp(ext, wa_vec, wb_vec);
                    for (int32_t ct = 0; ct < ct_planes; ++ct) {
                        const float* prev_p = tiles[left_idx].data() + static_cast<size_t>(ct) * static_cast<size_t>(th * ptw);
                        float* cur_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                        for (int32_t r = 0; r < th; ++r) {
                            for (int32_t col = 0; col < ext; ++col) {
                                const float wa = wa_vec[static_cast<size_t>(col)];
                                const float wb = wb_vec[static_cast<size_t>(col)];
                                cur_p[r * tw + col] = prev_p[r * ptw + (ptw - ext + col)] * wa + cur_p[r * tw + col] * wb;
                            }
                        }
                    }
                }

                const int32_t copy_h = th - o_bot;
                const int32_t copy_w = tw - o_right;
                for (int32_t ct = 0; ct < ct_planes; ++ct) {
                    const float* src_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                    float* dst_p = out_moments.data() + static_cast<size_t>(ct) * static_cast<size_t>(lh * lw);
                    for (int32_t r = 0; r < copy_h; ++r) {
                        std::memcpy(
                            dst_p + static_cast<size_t>((ty0 + r) * lw + tx0),
                            src_p + static_cast<size_t>(r * tw),
                            static_cast<size_t>(copy_w) * sizeof(float));
                    }
                }
            }
        }
        return true;
    }
};

VideoVaeEncoderGpu::VideoVaeEncoderGpu() : impl_(std::make_unique<Impl>()) {}
VideoVaeEncoderGpu::~VideoVaeEncoderGpu() = default;
VideoVaeEncoderGpu::VideoVaeEncoderGpu(VideoVaeEncoderGpu&&) noexcept = default;
VideoVaeEncoderGpu& VideoVaeEncoderGpu::operator=(VideoVaeEncoderGpu&&) noexcept = default;

bool VideoVaeEncoderGpu::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

bool VideoVaeEncoderGpu::is_staged() const noexcept {
    return impl_ && impl_->staged;
}

const VideoVaeMultiFrameSchema& VideoVaeEncoderGpu::schema() const noexcept {
    return impl_->schema;
}

DType VideoVaeEncoderGpu::compute_dtype() const noexcept {
    return impl_ ? impl_->comp_dtype : DType::F16;
}

size_t VideoVaeEncoderGpu::required_weight_bytes() const noexcept {
    return impl_ ? impl_->weight_bytes : 0;
}

void VideoVaeEncoderGpu::release_gpu() {
    if (impl_) impl_->release_gpu();
}

bool VideoVaeEncoderGpu::load(const std::string& safetensors_path, std::string* err) {
    impl_->release_gpu();
    impl_->loaded = false;
    impl_->mmap.close();
    impl_->schema = {};
    impl_->levels.clear();
    impl_->weight_bytes = 0;

    if (has_forbidden_quant(safetensors_path)) {
        return fail(err, "Forbidden quantization format rejected: " + safetensors_path);
    }
    if (!impl_->mmap.open(safetensors_path, err)) return false;
    const auto& st = impl_->mmap;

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

    for (const auto& [mk, mv] : st.metadata()) {
        (void)mk;
        parse_json_ints(mv, "space_down", impl_->schema.space_down);
        parse_json_ints(mv, "time_down", impl_->schema.time_down);
        parse_json_int_scalar(mv, "vae_clip_length", impl_->schema.clip_length);
        parse_json_int_scalar(mv, "vae_token_drop", impl_->schema.token_drop);
    }
    if (const char* env_ov = std::getenv("MINIMAX_VAE_OVERLAP")) {
        const int32_t ov = std::atoi(env_ov);
        if (ov > 0) impl_->schema.tile_overlap_min = ov;
    }

    auto load_norm = [&](const std::string& pre, HostNorm3D& nl) -> bool {
        if (!load_vec1d(st, pre + ".weight", nl.weight, err) ||
            !load_vec1d(st, pre + ".bias", nl.bias, err)) {
            return false;
        }
        if (nl.weight.size() != nl.bias.size() || (nl.weight.size() % 32) != 0) {
            return fail(err, "Invalid GroupNorm3D shape for: " + pre);
        }
        nl.channels = static_cast<int32_t>(nl.weight.size());
        return true;
    };

    auto load_conv3d = [&](
        const std::string& pre,
        int32_t st_t,
        int32_t st_h,
        int32_t st_w,
        int32_t pad_t,
        SpatialPad2D spad,
        bool symmetric_spatial,
        HostCausalConv3D& cl) -> bool
    {
        if (!st.has(pre + ".weight")) return fail(err, "Missing 3D conv weight: " + pre);
        const auto& we = st.at(pre + ".weight");
        if (we.shape.size() != 5 || (we.dtype != DType::F16 && we.dtype != DType::BF16 && we.dtype != DType::F32)) {
            return fail(err, "Expected 5D F16/BF16/F32 weight for: " + pre);
        }
        cl.raw_weight_ptr = we.host_ptr;
        cl.raw_weight_dtype = we.dtype;
        cl.raw_weight_bytes = we.nbytes();
        cl.out_ch = static_cast<int32_t>(we.shape[0]);
        cl.in_ch = static_cast<int32_t>(we.shape[1]);
        cl.k_t = static_cast<int32_t>(we.shape[2]);
        cl.k_h = static_cast<int32_t>(we.shape[3]);
        cl.k_w = static_cast<int32_t>(we.shape[4]);
        cl.stride_t = st_t;
        cl.stride_h = st_h;
        cl.stride_w = st_w;
        cl.pad_t = pad_t;
        cl.spatial_pad = symmetric_spatial
            ? SpatialPad2D{cl.k_w / 2, cl.k_w / 2, cl.k_h / 2, cl.k_h / 2}
            : spad;

        if (st.has(pre + ".bias")) {
            if (!load_vec1d(st, pre + ".bias", cl.bias, err) ||
                static_cast<int32_t>(cl.bias.size()) != cl.out_ch) {
                return fail(err, "Invalid bias shape for: " + pre);
            }
        } else {
            cl.bias.assign(static_cast<size_t>(cl.out_ch), 0.0f);
        }
        return true;
    };

    if (!st.has("encoder.conv_in.weight")) {
        return fail(err, "Missing encoder.conv_in.weight");
    }
    const auto& cin_entry = st.at("encoder.conv_in.weight");
    impl_->comp_dtype = (cin_entry.dtype == DType::BF16) ? DType::BF16 : DType::F16;

    const int32_t cin_kt = static_cast<int32_t>(cin_entry.shape.at(2));
    if (!load_conv3d("encoder.conv_in", 1, 1, 1, cin_kt / 2, {}, true, impl_->conv_in)) return false;
    impl_->schema.in_channels = impl_->conv_in.in_ch;
    impl_->schema.base_channels = impl_->conv_in.out_ch;

    auto max_idx = [&](const std::string& pfx) -> int32_t {
        int32_t mx = -1;
        for (const auto& k : st.keys()) {
            if (!k.starts_with(pfx)) continue;
            char* ep = nullptr;
            const long v = std::strtol(k.c_str() + pfx.size(), &ep, 10);
            if (ep != k.c_str() + pfx.size() && *ep == '.' && v >= 0) {
                mx = std::max(mx, static_cast<int32_t>(v));
            }
        }
        return mx;
    };

    const int32_t max_lv = max_idx("encoder.down.");
    if (max_lv < 0) return fail(err, "No encoder.down.* levels found");
    impl_->schema.num_levels = max_lv + 1;

    if (static_cast<int32_t>(impl_->schema.space_down.size()) != impl_->schema.num_levels) {
        impl_->schema.space_down.assign(static_cast<size_t>(impl_->schema.num_levels), 1);
        for (int32_t lv = 0; lv < impl_->schema.num_levels; ++lv) {
            if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight")) {
                impl_->schema.space_down[static_cast<size_t>(lv)] = 2;
            }
        }
    }
    if (static_cast<int32_t>(impl_->schema.time_down.size()) != impl_->schema.num_levels) {
        impl_->schema.time_down.assign(static_cast<size_t>(impl_->schema.num_levels), 1);
        if (impl_->schema.num_levels >= 3 &&
            st.has("encoder.down.1.downsample.conv.weight") &&
            st.has("encoder.down.2.downsample.conv.weight")) {
            impl_->schema.time_down[1] = 2;
            impl_->schema.time_down[2] = 2;
        }
    }

    impl_->levels.resize(static_cast<size_t>(impl_->schema.num_levels));
    impl_->schema.spatial_downsample_factor = 1;
    impl_->schema.temporal_downsample_factor = 1;
    impl_->schema.total_res_blocks = 0;
    impl_->schema.num_downsamples = 0;

    for (int32_t lv = 0; lv < impl_->schema.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv);
        const int32_t max_blk = max_idx(lpre + ".block.");
        if (max_blk < 0) return fail(err, "No blocks in " + lpre);
        auto& dl = impl_->levels[static_cast<size_t>(lv)];
        dl.blocks.resize(static_cast<size_t>(max_blk + 1));
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + ".block." + std::to_string(bi);
            auto& rb = dl.blocks[static_cast<size_t>(bi)];
            rb.has_nin_shortcut = st.has(bpre + ".nin_shortcut.weight");
            if (rb.has_nin_shortcut &&
                !load_conv3d(bpre + ".nin_shortcut", 1, 1, 1, 0, {}, false, rb.nin_shortcut)) {
                return false;
            }
            if (!st.has(bpre + ".conv1.weight")) {
                rb.is_shortcut_only = true;
            } else {
                const int32_t kt1 = static_cast<int32_t>(st.at(bpre + ".conv1.weight").shape.at(2));
                const int32_t kt2 = static_cast<int32_t>(st.at(bpre + ".conv2.weight").shape.at(2));
                if (!load_norm(bpre + ".norm1", rb.norm1) ||
                    !load_conv3d(bpre + ".conv1", 1, 1, 1, kt1 / 2, {}, true, rb.conv1) ||
                    !load_norm(bpre + ".norm2", rb.norm2) ||
                    !load_conv3d(bpre + ".conv2", 1, 1, 1, kt2 / 2, {}, true, rb.conv2)) {
                    return false;
                }
            }
            ++impl_->schema.total_res_blocks;
        }
        if (st.has(lpre + ".downsample.conv.weight")) {
            dl.has_downsample = true;
            const int32_t st_s = impl_->schema.space_down[static_cast<size_t>(lv)];
            const int32_t st_t = impl_->schema.time_down[static_cast<size_t>(lv)];
            const int32_t d_kt = static_cast<int32_t>(st.at(lpre + ".downsample.conv.weight").shape.at(2));
            const SpatialPad2D d_spad = (st_s == 2) ? SpatialPad2D{0, 1, 0, 1} : SpatialPad2D{0, 0, 0, 0};
            if (!load_conv3d(lpre + ".downsample.conv", st_t, st_s, st_s, d_kt / 2, d_spad, false, dl.downsample)) {
                return false;
            }
            ++impl_->schema.num_downsamples;
            impl_->schema.spatial_downsample_factor *= st_s;
            impl_->schema.temporal_downsample_factor *= st_t;
        }
    }

    if (!load_norm("encoder.norm_out", impl_->norm_out)) return false;
    if (!st.has("encoder.conv_out.weight")) return fail(err, "Missing encoder.conv_out.weight");
    const int32_t cout_kt = static_cast<int32_t>(st.at("encoder.conv_out.weight").shape.at(2));
    if (!load_conv3d("encoder.conv_out", 1, 1, 1, cout_kt / 2, {}, true, impl_->conv_out)) return false;
    impl_->schema.out_channels = impl_->conv_out.out_ch;

    impl_->schema.has_quant_conv = st.has("quant_conv.weight");
    if (impl_->schema.has_quant_conv) {
        if (!load_conv3d("quant_conv", 1, 1, 1, 0, {}, false, impl_->quant_conv)) return false;
    }

    const int32_t moments_ch = impl_->schema.has_quant_conv ? impl_->quant_conv.out_ch : impl_->conv_out.out_ch;
    if (moments_ch <= 0 || (moments_ch % 2) != 0) {
        return fail(err, "Invalid moments channel count");
    }
    impl_->schema.z_channels = moments_ch / 2;

    if (st.has("latents_mean") && st.has("latents_std")) {
        if (!load_vec1d(st, "latents_mean", impl_->schema.latents_mean, err) ||
            !load_vec1d(st, "latents_std", impl_->schema.latents_std, err)) {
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
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.z_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.z_channels) {
        return fail(err, "latents_mean/latents_std size mismatch with z_channels");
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

bool VideoVaeEncoderGpu::plan_memory_budget(
    int32_t max_clip_t,
    int32_t max_tile_h,
    int32_t max_tile_w,
    VideoVaeEncoderMemoryBudget& out_budget,
    std::string* err) const
{
    out_budget = {};
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu is not loaded");
    const int32_t ratio = impl_->schema.spatial_downsample_factor;
    if (max_clip_t <= 0 || max_tile_h < ratio || max_tile_w < ratio) {
        return fail(err, "Invalid tile dimensions in VideoVaeEncoderGpu::plan_memory_budget");
    }

    const size_t eb = dtype_bytes(impl_->comp_dtype);
    int32_t cur_t = max_clip_t;
    int32_t cur_h = max_tile_h;
    int32_t cur_w = max_tile_w;
    int32_t cur_c = impl_->schema.in_channels;

    size_t max_act_bytes = static_cast<size_t>(cur_t) * cur_h * cur_w * cur_c * eb;
    const size_t in_f32_bytes = static_cast<size_t>(cur_t) * cur_h * cur_w * cur_c * sizeof(float);
    int32_t max_t_seen = cur_t;

    auto step_conv = [&](const HostCausalConv3D& cl) -> bool {
        int32_t nt = 0, nh = 0, nw = 0;
        if (!causal_conv3d_out_dims(cl, cur_t, cur_h, cur_w, nt, nh, nw)) return false;
        cur_t = nt;
        cur_h = nh;
        cur_w = nw;
        cur_c = cl.out_ch;
        max_t_seen = std::max(max_t_seen, cur_t);
        max_act_bytes = std::max(max_act_bytes, static_cast<size_t>(cur_t) * cur_h * cur_w * cur_c * eb);
        return true;
    };

    if (!step_conv(impl_->conv_in)) return fail(err, "plan_memory_budget conv_in shape error");
    for (const auto& dl : impl_->levels) {
        for (const auto& rb : dl.blocks) {
            if (rb.is_shortcut_only) {
                if (rb.has_nin_shortcut && !step_conv(rb.nin_shortcut)) return false;
                continue;
            }
            if (!step_conv(rb.conv1)) return false;
            if (!step_conv(rb.conv2)) return false;
        }
        if (dl.has_downsample && !step_conv(dl.downsample)) return false;
    }
    if (!step_conv(impl_->conv_out)) return false;
    if (impl_->schema.has_quant_conv && !step_conv(impl_->quant_conv)) return false;

    const size_t out_f32_bytes = static_cast<size_t>(cur_t) * cur_h * cur_w * cur_c * sizeof(float);
    const size_t act_a_b = align_up_256(max_act_bytes);
    const size_t act_b_b = align_up_256(std::max({max_act_bytes, in_f32_bytes, out_f32_bytes, impl_->max_raw_weight_tensor_bytes}));
    const size_t act_c_b = align_up_256(max_act_bytes);

    const size_t max_tg = static_cast<size_t>(max_t_seen) * static_cast<size_t>(Impl::kGroupNormGroups);
    const size_t gn_scratch_b = align_up_256(2ULL * max_tg * static_cast<size_t>(gpu_enc_kernels::kMaxGnSpatialChunks) * sizeof(float));
    const size_t gn_stats_b = align_up_256(max_tg * sizeof(float));

    std::vector<size_t> reqs = {
        impl_->weight_bytes,
        act_a_b,
        act_b_b,
        act_c_b,
        kL3MaxColBytes,
        kL3MaxAccBytes,
        gn_scratch_b,
        gn_stats_b,
        gn_stats_b,
        kBlasLtWorkspaceBytes
    };
    std::vector<VmmSubRange> ranges;
    size_t mapped = 0;
    if (!vmm_plan_ranges(reqs, 256, VmmPool::kDefaultGranularity, ranges, mapped) ||
        !vmm_validate_ranges(ranges, 256, mapped)) {
        return fail(err, "vmm_plan_ranges failed in VideoVaeEncoderGpu::plan_memory_budget");
    }

    out_budget.max_clip_t = max_clip_t;
    out_budget.max_tile_h = max_tile_h;
    out_budget.max_tile_w = max_tile_w;
    out_budget.compute_dtype = impl_->comp_dtype;
    out_budget.weight_bytes = impl_->weight_bytes;
    out_budget.activation_a_bytes = act_a_b;
    out_budget.activation_b_bytes = act_b_b;
    out_budget.activation_c_bytes = act_c_b;
    out_budget.l3_col_tile_bytes = kL3MaxColBytes;
    out_budget.l3_acc_tile_bytes = kL3MaxAccBytes;
    out_budget.norm_stats_bytes = gn_scratch_b + 2ULL * gn_stats_b;
    out_budget.blaslt_workspace_bytes = kBlasLtWorkspaceBytes;
    out_budget.total_requested_bytes = ranges.back().offset + ranges.back().size;
    out_budget.total_vmm_mapped_bytes = mapped;
    out_budget.pinned_staging_bytes = kPinnedStagingBytes;
    return true;
}

bool VideoVaeEncoderGpu::stage_to_vmm(
    VmmPool& pool,
    int32_t max_clip_t,
    int32_t max_tile_h,
    int32_t max_tile_w,
    hipStream_t stream,
    std::string* err)
{
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu::stage_to_vmm called before load()");
    VideoVaeEncoderMemoryBudget budget{};
    if (!plan_memory_budget(max_clip_t, max_tile_h, max_tile_w, budget, err)) {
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

    // Reserve weight region first, then workspace buffers so d_act_b is available for GPU weight repacking.
    void* weight_region = pool.sub_alloc(budget.weight_bytes, 256);
    impl_->d_act_a = pool.sub_alloc(budget.activation_a_bytes, 256);
    impl_->d_act_b = pool.sub_alloc(budget.activation_b_bytes, 256);
    impl_->d_act_c = pool.sub_alloc(budget.activation_c_bytes, 256);
    impl_->d_col = pool.sub_alloc(kL3MaxColBytes, 256);
    impl_->d_acc_f32 = static_cast<float*>(pool.sub_alloc(kL3MaxAccBytes, 256));

    const size_t max_tg = static_cast<size_t>(max_clip_t) * static_cast<size_t>(Impl::kGroupNormGroups);
    const size_t gn_scratch_b = align_up_256(2ULL * max_tg * static_cast<size_t>(gpu_enc_kernels::kMaxGnSpatialChunks) * sizeof(float));
    const size_t gn_stats_b = align_up_256(max_tg * sizeof(float));
    impl_->d_gn_scratch = static_cast<float*>(pool.sub_alloc(gn_scratch_b, 256));
    impl_->d_gn_mean = static_cast<float*>(pool.sub_alloc(gn_stats_b, 256));
    impl_->d_gn_rstd = static_cast<float*>(pool.sub_alloc(gn_stats_b, 256));
    void* blas_ws = pool.sub_alloc(kBlasLtWorkspaceBytes, 256);

    if (!weight_region || !impl_->d_act_a || !impl_->d_act_b || !impl_->d_act_c ||
        !impl_->d_col || !impl_->d_acc_f32 || !impl_->d_gn_scratch ||
        !impl_->d_gn_mean || !impl_->d_gn_rstd || !blas_ws) {
        impl_->release_gpu();
        pool.release_stage();
        return fail(err, "VmmPool::sub_alloc failed in VideoVaeEncoderGpu::stage_to_vmm");
    }

    uint8_t* w_cursor = static_cast<uint8_t*>(weight_region);
    const size_t eb = dtype_bytes(impl_->comp_dtype);

    auto carve_w = [&](size_t bytes) -> void* {
        void* out = w_cursor;
        w_cursor += align_up_256(bytes);
        return out;
    };
    auto upload_f32_vec = [&](const std::vector<float>& v, const float*& out_d) -> bool {
        void* d = carve_w(v.size() * sizeof(float));
        if (!staged_h2d_copy(d, v.data(), v.size() * sizeof(float), impl_->pinned_staging, kPinnedStagingBytes, stream, err)) {
            return false;
        }
        out_d = static_cast<const float*>(d);
        return true;
    };
    auto upload_norm = [&](HostNorm3D& n) -> bool {
        return upload_f32_vec(n.weight, n.d_weight) && upload_f32_vec(n.bias, n.d_bias);
    };
    auto upload_conv = [&](HostCausalConv3D& c) -> bool {
        void* d_w = carve_w(c.numel() * eb);
        if (!staged_h2d_copy(impl_->d_act_b, c.raw_weight_ptr, c.raw_weight_bytes, impl_->pinned_staging, kPinnedStagingBytes, stream, err)) {
            return false;
        }
        gpu_enc_kernels::launch_video_enc_repack_weight_oikdhw_to_ok(
            impl_->d_act_b, c.raw_weight_dtype, d_w, impl_->comp_dtype,
            c.out_ch, c.in_ch, c.k_t, c.k_h, c.k_w, stream);
        hipError_t st = hipStreamSynchronize(stream);
        if (st != hipSuccess) {
            return fail(err, std::string("Weight repack sync failed: ") + hipGetErrorString(st));
        }
        c.d_weight_ok = d_w;
        return upload_f32_vec(c.bias, c.d_bias);
    };

    bool ok = upload_conv(impl_->conv_in);
    for (auto& dl : impl_->levels) {
        for (auto& rb : dl.blocks) {
            if (rb.has_nin_shortcut) ok = ok && upload_conv(rb.nin_shortcut);
            if (!rb.is_shortcut_only) {
                ok = ok && upload_norm(rb.norm1) && upload_conv(rb.conv1) &&
                     upload_norm(rb.norm2) && upload_conv(rb.conv2);
            }
        }
        if (dl.has_downsample) ok = ok && upload_conv(dl.downsample);
    }
    ok = ok && upload_norm(impl_->norm_out) && upload_conv(impl_->conv_out);
    if (impl_->schema.has_quant_conv) {
        ok = ok && upload_conv(impl_->quant_conv);
    }
    if (!ok) {
        impl_->release_gpu();
        pool.release_stage();
        return false;
    }

    if (!impl_->blaslt.init(kBlasLtWorkspaceBytes, blas_ws, err)) {
        impl_->release_gpu();
        pool.release_stage();
        return false;
    }

    impl_->staged_pool_base = pool.stage_base();
    impl_->staged_max_t = max_clip_t;
    impl_->staged_max_h = max_tile_h;
    impl_->staged_max_w = max_tile_w;
    impl_->staged = true;
    return true;
}

bool VideoVaeEncoderGpu::encode_fcn3d_direct_f32_vmm(
    VmmPool& pool,
    const float* input_ncthw,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    bool input_is_neg1_1,
    bool use_spatial_tiling,
    bool apply_latent_norm,
    std::vector<float>& out_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    hipStream_t stream,
    std::string* err)
{
    out_ncthw.clear();
    out_c = 0;
    out_t = 0;
    out_h = 0;
    out_w = 0;
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu is not loaded");
    const int32_t ratio = impl_->schema.spatial_downsample_factor;
    if (!input_ncthw || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "Invalid video dimensions for VideoVaeEncoderGpu::encode_fcn3d_direct_f32_vmm");
    }

    const size_t total_in = static_cast<size_t>(impl_->schema.in_channels) *
                            static_cast<size_t>(num_frames) * static_cast<size_t>(height) * static_cast<size_t>(width);
    for (size_t i = 0; i < total_in; ++i) {
        if (!std::isfinite(input_ncthw[i])) {
            return fail(err, "Non-finite value in video input");
        }
    }

    const int32_t need_tile_h = use_spatial_tiling ? std::min(height, impl_->schema.tile_size) : height;
    const int32_t need_tile_w = use_spatial_tiling ? std::min(width, impl_->schema.tile_size) : width;
    if (!impl_->staged || !pool.has_active_stage() || pool.stage_base() != impl_->staged_pool_base ||
        num_frames > impl_->staged_max_t || need_tile_h > impl_->staged_max_h || need_tile_w > impl_->staged_max_w) {
        if (!stage_to_vmm(pool, num_frames, need_tile_h, need_tile_w, stream, err)) {
            return false;
        }
    }

    std::vector<float> moments;
    int32_t mc = 0, mt = 0, mh = 0, mw = 0;
    if (!impl_->adaptive_encode_clip_gpu(
            input_ncthw, num_frames, height, width,
            input_is_neg1_1, use_spatial_tiling,
            moments, mc, mt, mh, mw, stream, err)) {
        return false;
    }

    if (!apply_latent_norm) {
        for (float v : moments) {
            if (!std::isfinite(v)) return fail(err, "Non-finite value in GPU raw moments output");
        }
        out_c = mc;
        out_t = mt;
        out_h = mh;
        out_w = mw;
        out_ncthw.swap(moments);
        return true;
    }

    out_c = impl_->schema.z_channels;
    out_t = mt;
    out_h = mh;
    out_w = mw;
    const size_t l_thw = static_cast<size_t>(mt) * static_cast<size_t>(mh) * static_cast<size_t>(mw);
    out_ncthw.resize(static_cast<size_t>(out_c) * l_thw);
    for (int32_t c = 0; c < out_c; ++c) {
        const float m = impl_->schema.latents_mean[static_cast<size_t>(c)];
        const float inv_s = 1.0f / impl_->schema.latents_std[static_cast<size_t>(c)];
        const float* src = moments.data() + static_cast<size_t>(c) * l_thw;
        float* dst = out_ncthw.data() + static_cast<size_t>(c) * l_thw;
        for (size_t i = 0; i < l_thw; ++i) {
            const float val = (src[i] - m) * inv_s;
            if (!std::isfinite(val)) {
                out_ncthw.clear();
                return fail(err, "Non-finite value in normalized GPU video latent output");
            }
            dst[i] = val;
        }
    }
    return true;
}

bool VideoVaeEncoderGpu::encode_video_f32_vmm(
    VmmPool& pool,
    const float* rgb_ncthw_neg1_1,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latent_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    hipStream_t stream,
    std::string* err)
{
    out_latent_ncthw.clear();
    out_c = 0;
    out_t = 0;
    out_h = 0;
    out_w = 0;
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu is not loaded");
    const int32_t ratio = impl_->schema.spatial_downsample_factor;
    if (!rgb_ncthw_neg1_1 || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "Invalid video dimensions for VideoVaeEncoderGpu::encode_video_f32_vmm");
    }

    if (num_frames == 1) {
        return encode_fcn3d_direct_f32_vmm(
            pool, rgb_ncthw_neg1_1, 1, height, width,
            /*input_is_neg1_1=*/true,
            /*use_spatial_tiling=*/true,
            /*apply_latent_norm=*/true,
            out_latent_ncthw, out_c, out_t, out_h, out_w, stream, err);
    }

    const int32_t clip_len = impl_->schema.clip_length;
    const int32_t tok_drop = impl_->schema.token_drop;
    const int32_t in_ch = impl_->schema.in_channels;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t in_thw = static_cast<size_t>(num_frames) * hw;

    for (size_t i = 0; i < static_cast<size_t>(in_ch) * in_thw; ++i) {
        if (!std::isfinite(rgb_ncthw_neg1_1[i])) {
            return fail(err, "Non-finite pixel in rgb_ncthw_neg1_1");
        }
    }

    const int32_t need_tile_h = std::min(height, impl_->schema.tile_size);
    const int32_t need_tile_w = std::min(width, impl_->schema.tile_size);
    if (!impl_->staged || !pool.has_active_stage() || pool.stage_base() != impl_->staged_pool_base ||
        clip_len > impl_->staged_max_t || need_tile_h > impl_->staged_max_h || need_tile_w > impl_->staged_max_w) {
        if (!stage_to_vmm(pool, clip_len, need_tile_h, need_tile_w, stream, err)) {
            return false;
        }
    }

    const auto chunk_plan = plan_temporal_clip_chunks(
        num_frames, clip_len, tok_drop, impl_->schema.temporal_downsample_factor);
    const int32_t num_chunks = chunk_plan.num_chunks;
    std::vector<std::vector<float>> chunk_moments(static_cast<size_t>(num_chunks));
    std::vector<int32_t> chunk_mt(static_cast<size_t>(num_chunks), 0);
    int32_t mh = 0;
    int32_t mw = 0;
    int32_t total_mt = 0;

    std::vector<float> clip_norm(static_cast<size_t>(in_ch) * static_cast<size_t>(clip_len) * hw);
    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t f_start = chunk_plan.chunk_start_frame[static_cast<size_t>(ci)];
        const int32_t f_valid = chunk_plan.chunk_valid_frames[static_cast<size_t>(ci)];
        for (int32_t c = 0; c < in_ch; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* src_c = rgb_ncthw_neg1_1 + static_cast<size_t>(c) * in_thw;
            float* dst_c = clip_norm.data() + static_cast<size_t>(c) * static_cast<size_t>(clip_len) * hw;
            for (int32_t f = 0; f < clip_len; ++f) {
                const int32_t src_f = f_start + std::min(f, f_valid - 1);
                const float* sf = src_c + static_cast<size_t>(src_f) * hw;
                float* df = dst_c + static_cast<size_t>(f) * hw;
                for (size_t p = 0; p < hw; ++p) {
                    df[p] = ((sf[p] + 1.0f) * 0.5f - mean_c) * inv_std_c;
                }
            }
        }
        int32_t c_mc = 0, c_mt = 0, c_mh = 0, c_mw = 0;
        if (!impl_->adaptive_encode_clip_gpu(
                clip_norm.data(), clip_len, height, width,
                /*apply_imagenet_norm=*/false,
                /*use_tiling=*/true,
                chunk_moments[static_cast<size_t>(ci)], c_mc, c_mt, c_mh, c_mw, stream, err)) {
            return false;
        }
        (void)c_mc;
        mh = c_mh;
        mw = c_mw;
        chunk_mt[static_cast<size_t>(ci)] = c_mt;
        total_mt += c_mt;
    }

    const int32_t kept_t = total_mt - ((tok_drop > 0) ? tok_drop : 0);
    if (kept_t <= 0) {
        return fail(err, "Temporal token count <= 0 after token_drop");
    }

    out_c = impl_->schema.z_channels;
    out_t = kept_t;
    out_h = mh;
    out_w = mw;
    const size_t lhw = static_cast<size_t>(mh) * static_cast<size_t>(mw);
    out_latent_ncthw.resize(static_cast<size_t>(out_c) * static_cast<size_t>(kept_t) * lhw);

    for (int32_t c = 0; c < out_c; ++c) {
        const float m = impl_->schema.latents_mean[static_cast<size_t>(c)];
        const float inv_s = 1.0f / impl_->schema.latents_std[static_cast<size_t>(c)];
        float* dst_c = out_latent_ncthw.data() + static_cast<size_t>(c) * static_cast<size_t>(kept_t) * lhw;
        int32_t t_cursor = 0;
        for (int32_t ci = 0; ci < num_chunks && t_cursor < kept_t; ++ci) {
            const int32_t c_mt = chunk_mt[static_cast<size_t>(ci)];
            const int32_t copy_t = std::min(c_mt, kept_t - t_cursor);
            const float* src_c = chunk_moments[static_cast<size_t>(ci)].data() + static_cast<size_t>(c) * static_cast<size_t>(c_mt) * lhw;
            for (size_t i = 0; i < static_cast<size_t>(copy_t) * lhw; ++i) {
                const float val = (src_c[i] - m) * inv_s;
                if (!std::isfinite(val)) {
                    out_latent_ncthw.clear();
                    return fail(err, "Non-finite value in normalized GPU video latent output");
                }
                dst_c[static_cast<size_t>(t_cursor) * lhw + i] = val;
            }
            t_cursor += copy_t;
        }
    }
    return true;
}

bool VideoVaeEncoderGpu::encode_video_f32(
    const float* rgb_ncthw_neg1_1,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latent_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    int32_t max_threads,
    std::string* err) const
{
    (void)max_threads;
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu is not loaded");
    VideoVaeEncoderGpu tmp_enc;
    tmp_enc.impl_->init_host_view_from(*impl_);
    VmmPool transient_pool;
    if (!transient_pool.init(0, true, err)) {
        return false;
    }
    const bool ok = tmp_enc.encode_video_f32_vmm(
        transient_pool, rgb_ncthw_neg1_1, num_frames, height, width,
        out_latent_ncthw, out_c, out_t, out_h, out_w, nullptr, err);
    tmp_enc.release_gpu();
    transient_pool.release_stage();
    return ok;
}

bool VideoVaeEncoderGpu::encode_fcn3d_direct_f32(
    const float* input_ncthw,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    bool input_is_neg1_1,
    bool use_spatial_tiling,
    bool apply_latent_norm,
    std::vector<float>& out_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    int32_t max_threads,
    std::string* err) const
{
    (void)max_threads;
    if (!is_loaded()) return fail(err, "VideoVaeEncoderGpu is not loaded");
    VideoVaeEncoderGpu tmp_enc;
    tmp_enc.impl_->init_host_view_from(*impl_);
    VmmPool transient_pool;
    if (!transient_pool.init(0, true, err)) {
        return false;
    }
    const bool ok = tmp_enc.encode_fcn3d_direct_f32_vmm(
        transient_pool, input_ncthw, num_frames, height, width,
        input_is_neg1_1, use_spatial_tiling, apply_latent_norm,
        out_ncthw, out_c, out_t, out_h, out_w, nullptr, err);
    tmp_enc.release_gpu();
    transient_pool.release_stage();
    return ok;
}

} // namespace r9700::video_vae
