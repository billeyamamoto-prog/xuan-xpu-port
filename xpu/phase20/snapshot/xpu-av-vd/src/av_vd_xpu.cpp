// av_vd_xpu.cpp — audio VAE + video VAE decoder host driver (Intel XPU SYCL prototype).
//
// Mirrors xuan src/codecs/audio_vae/ (MiniMaxAudioVAE::decode_gpu) and
// src/codecs/video_vae/ (VideoVAE::decode, ViT3D decoder) (Apache-2.0).
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here,
// so NOT compiled. stage()/decode() are compile-checked skeletons; fill in the
// sub-allocator + per-tensor q.memcpy on B70 with oneAPI DPC++ 2026.2
// (BUILD.md). Host-side probe() is standard C++20 and compiles standalone.
//
// Port rules: kernels see device pointers only; weights copied once to device
// via caller-provided buffer at stage(); single kernel <= 98,304 work-items.
#include "xpu_av_vd_xpu.hpp"
#include "sycl_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_av_vd {
namespace {

using xpu_av_vd::kernels::for_each_1d;  // phase 17: was used unqualified

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align_up_sz(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

// f32 <-> bf16 conversion helpers (elementwise, <= 98,304 work-items per launch)
inline void f32_to_bf16_dev(queue& q, const float* src, __hip_bfloat16* dst, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        uint32_t u;
        std::memcpy(&u, &src[g], sizeof(u));
        uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        dst[g] = __hip_bfloat16(static_cast<uint16_t>(r >> 16));
    });
}

inline void bf16_to_f32_dev(queue& q, const __hip_bfloat16* src, float* dst, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        uint32_t u = static_cast<uint32_t>(src[g].bits) << 16;
        std::memcpy(&dst[g], &u, sizeof(dst[g]));
    });
}

inline float read_elem_f32(const uint8_t* base, int dt, size_t idx) {
    switch (dt) {
        case 0: return std::bit_cast<float>(*reinterpret_cast<const uint32_t*>(base + idx * 4));
        case 1: {
            uint16_t h = std::bit_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(base + idx * 2));
            uint32_t sign = uint32_t(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
            if (exp == 0) {
                if (mant == 0) return std::bit_cast<float>(sign);
                for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
                return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
            }
            return std::bit_cast<float>(sign | ((exp == 31u ? 0x7F800000u : ((exp + 112u) << 23))) | (mant << 13));
        }
        case 2: return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(base + idx * 2))) << 16);
        default: return 0.0f;
    }
}

// ---- minimal safetensors mmap reader (host, pure CPU) ----
struct STensor {
    int dt = -1;  // 0=F32,1=F16,2=BF16
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
};

class SafetensorsView {
public:
    SafetensorsView() = default;  // phase 17: `SafetensorsView st;` needs a default ctor
    ~SafetensorsView() { close(); }
    SafetensorsView(const SafetensorsView&) = delete;
    SafetensorsView& operator=(const SafetensorsView&) = delete;

    bool open(const std::string& path, std::string* err) {
        close();
        std::ifstream fs(path, std::ios::binary | std::ios::ate);
        if (!fs) return fail(err, "open failed: " + path);
        size_t fsize = static_cast<size_t>(fs.tellg());
        fs.seekg(0);
        buf_.resize(fsize);
        if (!fs.read(reinterpret_cast<char*>(buf_.data()), fsize)) return fail(err, "read failed");
        if (fsize < 10) return fail(err, "file too small");
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize) return fail(err, "bad safetensors header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), hlen);
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(header_, err);
    }
    void close() { buf_.clear(); data_base_ = nullptr; tensors_.clear(); order_.clear(); meta_.clear(); }
    bool has(const std::string& k) const { return tensors_.count(k); }
    const STensor& at(const std::string& k) const { return tensors_.at(k); }
    const std::vector<std::string>& keys() const { return order_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return meta_; }
    std::string read_utf8_tensor(const std::string& k) const {
        const auto& t = at(k);
        return std::string(reinterpret_cast<const char*>(t.data), t.nbytes);
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }
    static size_t ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i]); ++i;
        }
        return i < s.size();
    }
    bool parse_header(const std::string& s, std::string* err) {
        size_t i = ws(s, 0);
        if (i >= s.size() || s[i] != '{') return fail(err, "header not json object");
        ++i;
        while (true) {
            i = ws(s, i);
            if (i < s.size() && s[i] == '}') return true;
            std::string key;
            if (!pstr(s, i, key)) return fail(err, "bad key");
            i = ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
            i = ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                if (!parse_object(s, i, key)) return false;
            } else {
                int depth = 0;
                while (i < s.size() && (depth > 0 || (s[i] != ',' && s[i] != '}'))) {
                    if (s[i] == '{' || s[i] == '[') ++depth;
                    else if (s[i] == '}' || s[i] == ']') --depth;
                    ++i;
                }
            }
            i = ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            else if (i < s.size() && s[i] == '}') return true;
        }
    }
    bool parse_object(const std::string& s, size_t& i, const std::string& key) {
        ++i;
        if (key == "__metadata__") {
            while (true) {
                i = ws(s, i);
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                std::string mk, mv;
                if (!pstr(s, i, mk)) return false;
                i = ws(s, i + 1);
                if (i >= s.size() || s[i] != ':') return false;
                size_t vi = i + 1;  // phase 17: pstr takes size_t& (i + 1 is an rvalue)
                if (!pstr(s, vi, mv)) return false;
                i = vi;
                meta_.emplace_back(mk, mv);
                i = ws(s, i + 1);
                if (i < s.size() && s[i] == ',') ++i;
            }
        }
        STensor t;
        uint64_t off0 = 0, off1 = 0;
        while (true) {
            i = ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; break; }
            std::string fk, fv;
            if (!pstr(s, i, fk)) return false;
            i = ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return false;
            i = ws(s, i + 1);
            if (fk == "dtype") {
                if (!pstr(s, i, fv)) return false;
                if (fv == "F32") t.dt = 0; else if (fv == "F16") t.dt = 1; else if (fv == "BF16") t.dt = 2; else t.dt = -1;
            } else if (fk == "shape") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                while (true) {
                    i = ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    t.shape.push_back(std::strtoll(s.c_str() + i, nullptr, 10));
                    while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                    if (i < s.size() && s[i] == ',') ++i;
                }
            } else if (fk == "data_offsets") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                off0 = std::strtoull(s.c_str() + i, nullptr, 10);
                while (i < s.size() && s[i] != ',') ++i;
                off1 = std::strtoull(s.c_str() + i + 1, nullptr, 10);
                while (i < s.size() && s[i] != ']') ++i;
                ++i;
            } else {
                while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
            }
            i = ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        size_t elems = 1;
        for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
        t.nbytes = elems * static_cast<size_t>(t.dt == 0 ? 4 : 2);
        if (off1 < off0 || off1 - off0 != t.nbytes) return fail(nullptr, "bad offsets");
        t.data = data_base_ + off0;
        order_.push_back(key);
        tensors_[key] = t;
        return true;
    }

    std::vector<uint8_t> buf_;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::vector<std::pair<std::string, std::string>> meta_;
    std::map<std::string, STensor> tensors_;
};

// ---- JSON scalar helpers ----
static bool json_find(const std::string& j, const std::string& k, size_t& out) {
    const std::string n = "\"" + k + "\"";
    size_t p = j.find(n);
    if (p == std::string::npos) return false;
    p = j.find(':', p + n.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
    out = p;
    return true;
}
static size_t ws_free(const std::string& s, size_t i) {  // phase 17: file-scope ws
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}
static bool json_float_array(const std::string& j, const std::string& k, std::vector<float>& out) {
    size_t p = 0;
    if (!json_find(j, k, p)) return false;
    if (p >= j.size() || j[p] != '[') return false;
    ++p;
    out.clear();
    while (true) {
        p = ws_free(j, p);
        if (p < j.size() && j[p] == ']') { ++p; break; }
        out.push_back(static_cast<float>(std::strtod(j.c_str() + p, nullptr)));
        while (p < j.size() && j[p] != ',' && j[p] != ']') ++p;
        if (p < j.size() && j[p] == ',') ++p;
    }
    return !out.empty();
}
static bool json_int(const std::string& j, const std::string& k, int32_t& out) {
    size_t p = 0;
    if (!json_find(j, k, p)) return false;
    out = static_cast<int32_t>(std::strtol(j.c_str() + p, nullptr, 10));
    return true;
}
static size_t ws(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

}  // namespace

// ===========================================================================
// AudioVaeXpu
// ===========================================================================
bool AudioVaeXpu::probe(const std::string& path, std::string* err) {
    probed_ = false;
    cfg_ = AudioVaeConfig{};
    SafetensorsView st;
    if (!st.open(path, err)) return false;

    // latents_mean/std
    if (!json_float_array(st.read_utf8_tensor("latents_mean"), "placeholder", cfg_.latents_mean)) {
        // read_utf8_tensor returns raw bytes; parse JSON array directly
        std::string arr = st.read_utf8_tensor("latents_mean");
        // arr is like "[0.1, 0.2, ...]"
        size_t p = 0;
        if (p < arr.size() && arr[p] == '[') ++p;
        cfg_.latents_mean.clear();
        while (p < arr.size() && arr[p] != ']') {
            cfg_.latents_mean.push_back(static_cast<float>(std::strtod(arr.c_str() + p, nullptr)));
            while (p < arr.size() && arr[p] != ',' && arr[p] != ']') ++p;
            if (p < arr.size() && arr[p] == ',') ++p;
        }
    }
    {
        std::string arr = st.read_utf8_tensor("latents_std");
        size_t p = 0;
        if (p < arr.size() && arr[p] == '[') ++p;
        cfg_.latents_std.clear();
        while (p < arr.size() && arr[p] != ']') {
            cfg_.latents_std.push_back(static_cast<float>(std::strtod(arr.c_str() + p, nullptr)));
            while (p < arr.size() && arr[p] != ',' && arr[p] != ']') ++p;
            if (p < arr.size() && arr[p] == ',') ++p;
        }
    }
    if (cfg_.latents_mean.size() != cfg_.latents_std.size() || cfg_.latents_mean.empty())
        return fail(err, "latents_mean/std mismatch");
    cfg_.latent_channels = static_cast<int32_t>(cfg_.latents_mean.size());

    auto require = [&](const std::string& k) -> bool {
        if (!st.has(k)) return fail(err, "missing tensor: " + k);
        return true;
    };
    if (!require("dec_in_proj.weight") || !require("decoder.conv_pre.weight"))
        return false;
    const STensor& ein = st.at("dec_in_proj.weight");
    const STensor& epre = st.at("decoder.conv_pre.weight");
    if (ein.shape.size() != 3 || epre.shape.size() != 3) return fail(err, "bad conv weight rank");
    cfg_.latent_dim = static_cast<int32_t>(ein.shape[0]);
    cfg_.upsample_initial_ch = static_cast<int32_t>(epre.shape[0]);

    // probe upsample stages: decoder.ups.{i}.weight, .bias, .upsample.filter
    for (int32_t i = 0; ; ++i) {
        std::string p = "decoder.ups." + std::to_string(i) + ".weight";
        if (!st.has(p)) break;
        const STensor& w = st.at(p);
        if (w.shape.size() != 3) return fail(err, "bad ups weight rank");
        AudioConv1dView uv{};  // not stored; just probe
        (void)w;
        std::string fk = "decoder.ups." + std::to_string(i) + ".upsample.filter";
        if (!st.has(fk)) break;
        cfg_.num_upsamples = i + 1;
    }
    // resblocks: decoder.resblocks.{rb}.convs1/{j}.weight
    int32_t rb = 0;
    while (st.has("decoder.resblocks." + std::to_string(rb) + ".convs1.0.weight")) ++rb;
    cfg_.num_kernels = rb > 0 ? rb / cfg_.num_upsamples : 0;
    if (cfg_.num_upsamples <= 0 || cfg_.num_kernels <= 0)
        return fail(err, "no upsample/resblock stages found");

    // stage channels / rates / kernel sizes from first stage
    const STensor& w0 = st.at("decoder.ups.0.weight");
    cfg_.stage_channels.push_back(static_cast<int32_t>(w0.shape[1]));  // in_ch
    cfg_.stage_channels.push_back(static_cast<int32_t>(w0.shape[0]));  // out_ch
    cfg_.upsample_kernel_sizes.push_back(static_cast<int32_t>(w0.shape[2]));
    // rates: probe .bias length? use conv_transpose stride unknown here; set rates=2 default
    for (int32_t i = 0; i < cfg_.num_upsamples; ++i) cfg_.upsample_rates.push_back(2);
    cfg_.hop_length = 1;
    for (int32_t r : cfg_.upsample_rates) cfg_.hop_length *= r;

    // resblock kernel sizes / dilations from resblocks.0.convs1.0
    if (st.has("decoder.resblocks.0.convs1.0.weight")) {
        const STensor& rw = st.at("decoder.resblocks.0.convs1.0.weight");
        cfg_.resblock_kernel_sizes.push_back(static_cast<int32_t>(rw.shape[2]));
    }
    cfg_.resblock_dilations.assign(static_cast<size_t>(cfg_.num_kernels), std::vector<int32_t>{1});

    probed_ = true;
    return true;
}

size_t AudioVaeXpu::plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const {
    if (!probed_) return 0;
    AudioDecodeWorkspaceBounds b = compute_workspace_bounds(batch, stereo_ch, latent_frames, cfg_);
    return b.total;
}

AudioDecodeWorkspaceBounds AudioVaeXpu::compute_workspace_bounds(
    int32_t batch, int32_t stereo_ch, int32_t latent_frames,
    const AudioVaeConfig& cfg) {
    AudioDecodeWorkspaceBounds b;
    const int32_t bs = batch * stereo_ch;
    const int32_t D = cfg.latent_dim;
    const int32_t C = cfg.latent_channels;
    const int32_t U = cfg.upsample_initial_ch;
    const int32_t T_lat = latent_frames;

    // buf_denorm: [bs, C, S=1, T_lat] f32
    b.buf_denorm = static_cast<size_t>(bs) * C * T_lat * sizeof(float);
    // buf_dec_in: [bs, D, T_lat] f32
    b.buf_dec_in = static_cast<size_t>(bs) * D * T_lat * sizeof(float);
    // buf_conv_pre: [bs, U, T_lat] f32
    b.buf_conv_pre = static_cast<size_t>(bs) * U * T_lat * sizeof(float);
    // buf_ups: per-stage ping-pong, max stage bytes (2x for ping-pong)
    size_t max_stage_bytes = 0;
    size_t cur = T_lat;
    for (int32_t i = 0; i < cfg.num_upsamples; ++i) {
        cur *= std::max(1, cfg.upsample_rates[static_cast<size_t>(i)]);
        size_t ch = static_cast<size_t>(cfg.stage_channels[std::min(static_cast<size_t>(i + 1), cfg.stage_channels.size() - 1)]);
        max_stage_bytes = std::max(max_stage_bytes, static_cast<size_t>(bs) * ch * cur * sizeof(float) * 2);
    }
    b.buf_ups = max_stage_bytes;
    // buf_act_post: [bs, U, T_out] f32 where T_out = T_lat * hop_length
    size_t hop = cfg.hop_length > 0 ? static_cast<size_t>(cfg.hop_length) : 1;
    b.buf_act_post = static_cast<size_t>(bs) * U * (T_lat * hop) * sizeof(float);
    // buf_conv_post: [bs, C, T_out] f32
    b.buf_conv_post = static_cast<size_t>(bs) * C * (T_lat * hop) * sizeof(float);

    // Phase 15: up buffer strict bound = max(2*D*(T+4), bs*64*Lpad)
    size_t up_bound1 = 2ull * D * (T_lat + 4) * sizeof(float);
    size_t up_bound2 = static_cast<size_t>(bs) * 64 * T_lat * sizeof(float);
    size_t up_bound = std::max(up_bound1, up_bound2);
    b.buf_ups = std::max(b.buf_ups, up_bound);

    size_t total = b.buf_denorm + b.buf_dec_in + b.buf_conv_pre + b.buf_ups +
                   b.buf_act_post + b.buf_conv_post;
    b.total = align_up_sz(total, 256);
    return b;
}

bool AudioVaeXpu::stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer) return fail(err, "null device_buffer");
    size_t need = plan_device_bytes(1, 2, 64);
    if (device_bytes < need)
        return fail(err, "device buffer too small: need " +
                         std::to_string(need) + " bytes, have " +
                         std::to_string(device_bytes));

    q_ = &q;

    // Sub-allocate weights from device_buffer and set device pointers.
    // Layout: [dec_in_proj w+b][conv_pre w+b][ups stages...][act_post filters][conv_post w+b][latents_mean][latents_std]
    size_t offset = 0;
    auto alloc_view = [&](size_t nbytes, size_t& out_offset) {
        out_offset = offset;
        offset = align_up_sz(offset + nbytes, 256);
    };
    auto set_view_ptr = [&](const float*& ptr, size_t offset_bytes) {
        ptr = reinterpret_cast<const float*>(static_cast<uint8_t*>(device_buffer) + offset_bytes);
    };

    const int32_t D = cfg_.latent_dim, C = cfg_.latent_channels, U = cfg_.upsample_initial_ch;

    // dec_in_proj: weight [D,C,3] + bias [D]
    size_t dec_in_w_off = 0, dec_in_b_off = 0;
    alloc_view(static_cast<size_t>(D) * C * 3 * sizeof(float), dec_in_w_off);
    alloc_view(D * sizeof(float), dec_in_b_off);
    set_view_ptr(dec_in_proj_.weight, dec_in_w_off);
    set_view_ptr(dec_in_proj_.bias, dec_in_b_off);
    dec_in_proj_.in_ch = C; dec_in_proj_.out_ch = D; dec_in_proj_.kernel_size = 3;
    dec_in_proj_.stride = 1; dec_in_proj_.padding = 1; dec_in_proj_.dilation = 1;

    // conv_pre: weight [U,D,3] + bias [U]
    size_t conv_pre_w_off = 0, conv_pre_b_off = 0;
    alloc_view(static_cast<size_t>(U) * D * 3 * sizeof(float), conv_pre_w_off);
    alloc_view(U * sizeof(float), conv_pre_b_off);
    set_view_ptr(conv_pre_.weight, conv_pre_w_off);
    set_view_ptr(conv_pre_.bias, conv_pre_b_off);
    conv_pre_.in_ch = D; conv_pre_.out_ch = U; conv_pre_.kernel_size = 3;
    conv_pre_.stride = 1; conv_pre_.padding = 1; conv_pre_.dilation = 1;

    // Upsample stages
    ups_stages_.clear();
    ups_stages_.reserve(cfg_.num_upsamples);
    for (int32_t i = 0; i < cfg_.num_upsamples; ++i) {
        AudioUpStageView stage;
        int32_t inch = (i == 0) ? U : cfg_.stage_channels[std::min(static_cast<size_t>(i + 1), cfg_.stage_channels.size() - 1)];
        int32_t outch = (i + 1 < static_cast<int32_t>(cfg_.stage_channels.size())) ? cfg_.stage_channels[i + 1] : U;
        int32_t k = cfg_.upsample_kernel_sizes[std::min(static_cast<size_t>(i), cfg_.upsample_kernel_sizes.size() - 1)];
        stage.ups.in_ch = inch; stage.ups.out_ch = outch; stage.ups.kernel_size = k;
        stage.ups.stride = 2; stage.ups.padding = 0; stage.ups.dilation = 1;
        stage.out_ch = outch;

        size_t ups_w_off = 0, ups_b_off = 0;
        alloc_view(static_cast<size_t>(outch) * inch * k * sizeof(float), ups_w_off);
        alloc_view(outch * sizeof(float), ups_b_off);
        set_view_ptr(stage.ups.weight, ups_w_off);
        set_view_ptr(stage.ups.bias, ups_b_off);

        stage.res_convs1.clear(); stage.res_convs2.clear(); stage.res_acts.clear();
        stage.res_convs1.reserve(cfg_.num_kernels);
        stage.res_convs2.reserve(cfg_.num_kernels);
        stage.res_acts.reserve(cfg_.num_kernels);
        for (int32_t j = 0; j < cfg_.num_kernels; ++j) {
            int32_t rk = (j < static_cast<int32_t>(cfg_.resblock_kernel_sizes.size())) ? cfg_.resblock_kernel_sizes[j] : 7;
            AudioConv1dView c1, c2;
            c1.in_ch = outch; c1.out_ch = outch; c1.kernel_size = rk;
            c1.stride = 1; c1.padding = rk / 2; c1.dilation = 1;
            c2 = c1;
            AudioAct1dView act;
            act.channels = outch; act.up_ratio = 2; act.down_ratio = 2;
            act.up_kernel = 12; act.down_kernel = 12;
            size_t c1_w_off = 0, c1_b_off = 0, c2_w_off = 0, c2_b_off = 0, act_off = 0;
            alloc_view(static_cast<size_t>(outch) * outch * rk * sizeof(float), c1_w_off);
            alloc_view(outch * sizeof(float), c1_b_off);
            alloc_view(static_cast<size_t>(outch) * outch * rk * sizeof(float), c2_w_off);
            alloc_view(outch * sizeof(float), c2_b_off);
            // act block layout: up_filter [outch*12] + down_filter [outch*12] +
            // exp_alpha [outch] + inv_exp_beta [outch]
            size_t act_start_off = 0;
            alloc_view(2 * outch * 12 * sizeof(float), act_start_off);
            alloc_view(2 * outch * sizeof(float), act_off);
            set_view_ptr(c1.weight, c1_w_off); set_view_ptr(c1.bias, c1_b_off);
            set_view_ptr(c2.weight, c2_w_off); set_view_ptr(c2.bias, c2_b_off);
            set_view_ptr(act.exp_alpha, act_start_off + 2 * outch * 12 * sizeof(float));
            set_view_ptr(act.inv_exp_beta, act_start_off + (2 * outch * 12 + outch) * sizeof(float));
            act.up_filter = reinterpret_cast<const float*>(static_cast<const uint8_t*>(device_buffer) + act_start_off);
            act.down_filter = act.up_filter + outch * 12;
            stage.res_convs1.push_back(c1);
            stage.res_convs2.push_back(c2);
            stage.res_acts.push_back(act);
        }
        ups_stages_.push_back(stage);
    }

    // act_post act1d: up_filter [U*12] + down_filter [U*12] + exp_alpha [U] + inv_exp_beta [U]
    size_t act_post_off = 0;
    alloc_view(2 * U * 12 * sizeof(float) + 2 * U * sizeof(float), act_post_off);
    act_post_.channels = U; act_post_.up_ratio = 2; act_post_.down_ratio = 2;
    act_post_.up_kernel = 12; act_post_.down_kernel = 12;
    set_view_ptr(act_post_.exp_alpha, act_post_off + 2 * U * 12 * sizeof(float));
    set_view_ptr(act_post_.inv_exp_beta, act_post_off + (2 * U * 12 + U) * sizeof(float));
    act_post_.up_filter = reinterpret_cast<const float*>(static_cast<const uint8_t*>(device_buffer) + act_post_off);
    act_post_.down_filter = act_post_.up_filter + U * 12;

    // conv_post: weight [C,U,3] + bias [C]
    size_t conv_post_w_off = 0, conv_post_b_off = 0;
    alloc_view(static_cast<size_t>(C) * U * 3 * sizeof(float), conv_post_w_off);
    alloc_view(C * sizeof(float), conv_post_b_off);
    set_view_ptr(conv_post_.weight, conv_post_w_off);
    set_view_ptr(conv_post_.bias, conv_post_b_off);
    conv_post_.in_ch = U; conv_post_.out_ch = C; conv_post_.kernel_size = 3;
    conv_post_.stride = 1; conv_post_.padding = 1; conv_post_.dilation = 1;

    // latents_mean [C] + latents_std [C]
    size_t mean_off = 0, std_off = 0;
    alloc_view(C * sizeof(float), mean_off);
    alloc_view(C * sizeof(float), std_off);
    set_view_ptr(latents_mean_dev_, mean_off);
    set_view_ptr(latents_std_dev_, std_off);

    weight_offset_ = offset;

    staged_ = true;
    return true;
}

void AudioVaeXpu::release() { staged_ = false; q_ = nullptr; }

bool AudioVaeXpu::decode(const float* d_latents, float* d_waveform_out,
                         int32_t batch, int32_t stereo_ch,
                         int32_t latent_frames, void* d_workspace,
                         size_t workspace_bytes, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (!d_latents || !d_waveform_out || !d_workspace)
        return fail(err, "null pointer");
    if (batch <= 0 || stereo_ch <= 0 || latent_frames <= 0)
        return fail(err, "invalid dims");

    const AudioVaeConfig& c = cfg_;
    queue& q = *q_;
    const int32_t bs = batch * stereo_ch;
    const int32_t D = c.latent_dim;
    const int32_t C = c.latent_channels;
    const int32_t U = c.upsample_initial_ch;
    const int32_t T_lat = latent_frames;
    const int32_t T_out = T_lat * c.hop_length;

    // Phase 15: strict workspace bounds check
    AudioDecodeWorkspaceBounds bounds =
        compute_workspace_bounds(batch, stereo_ch, latent_frames, c);
    if (!bounds.fits_within(workspace_bytes)) {
        return fail(err, "workspace too small: need " +
                         std::to_string(bounds.total) + " bytes, have " +
                         std::to_string(workspace_bytes));
    }

    // Sub-allocate workspace into disjoint buffers
    uint8_t* ws = static_cast<uint8_t*>(d_workspace);
    size_t off = 0;
    auto slice = [&](size_t nbytes) -> float* {
        size_t aligned = align_up_sz(off, 256);
        float* p = reinterpret_cast<float*>(ws + aligned);
        off = aligned + nbytes;
        return p;
    };
    float* buf_denorm = slice(bounds.buf_denorm);
    float* buf_dec_in = slice(bounds.buf_dec_in);
    float* buf_conv_pre = slice(bounds.buf_conv_pre);
    float* buf_ups = slice(bounds.buf_ups);
    float* buf_act_post = slice(bounds.buf_act_post);
    float* buf_conv_post = slice(bounds.buf_conv_post);

    // 1. denorm_stereo: z [bs, C, 1, T_lat] × std + mean → buf_denorm
    kernels::launch_denorm_stereo(q, d_latents, c.latents_mean.data(), c.latents_std.data(),
                                  buf_denorm, bs, C, 1, T_lat);

    // 2. dec_in_proj conv1d [C→D], k=3, s=1, p=1 → buf_dec_in [bs, D, T_lat]
    kernels::launch_conv1d(q, buf_denorm,
                           dec_in_proj_.weight, dec_in_proj_.bias,
                           buf_dec_in, bs, C, D, T_lat, 3, 1, 1, 1);

    // 3. conv_pre conv1d [D→U], k=3, s=1, p=1 → buf_conv_pre [bs, U, T_lat]
    kernels::launch_conv1d(q, buf_dec_in,
                           conv_pre_.weight, conv_pre_.bias,
                           buf_conv_pre, bs, D, U, T_lat, 3, 1, 1, 1);

    // 4. Upsample stages + AMPBlocks
    float* cur = buf_conv_pre;
    int32_t cur_c = D;
    int32_t cur_t = T_lat;

    for (int32_t i = 0; i < c.num_upsamples; ++i) {
        const AudioUpStageView& stage = ups_stages_[i];
        int32_t k = stage.ups.kernel_size;
        int32_t outch = stage.out_ch;

        // conv_transpose1d [cur_c→outch], stride=2
        int32_t next_t = (cur_t - 1) * 2 + k;
        float* next = buf_ups;
        kernels::launch_conv_transpose1d(q, cur,
                                         stage.ups.weight, stage.ups.bias,
                                         next, bs, cur_c, outch, cur_t, k, 2, 0);

        // AMPBlock resblocks: accumulate into next
        kernels::launch_scale_inplace(q, next, 0.0f,
                                      static_cast<int64_t>(bs) * outch * next_t);

        for (int32_t j = 0; j < c.num_kernels; ++j) {
            const AudioConv1dView& c1 = stage.res_convs1[j];
            const AudioConv1dView& c2 = stage.res_convs2[j];
            const AudioAct1dView& act = stage.res_acts[j];
            int32_t rk = (j < static_cast<int32_t>(c.resblock_kernel_sizes.size())) ? c.resblock_kernel_sizes[j] : 7;

            // act1d(up): upsample 2× → snake_beta → downsample 2×
            float* tmp1 = buf_act_post;
            float* tmp2 = buf_ups;
            kernels::launch_upsample1d_kaiser(q, cur, act.up_filter, tmp1,
                                              bs, outch, cur_t, 2, 12);
            kernels::launch_snake_beta(q, tmp1, act.exp_alpha, act.inv_exp_beta, tmp2,
                                       bs, outch, cur_t * 2);
            kernels::launch_downsample1d_kaiser(q, tmp2, act.down_filter, tmp1,
                                                bs, outch, cur_t * 2, 2, 12);

            // conv1d [outch→outch], k=rk, s=1, p=rk/2 → tmp1
            kernels::launch_conv1d(q, tmp1,
                                   c1.weight, c1.bias,
                                   tmp1, bs, outch, outch, cur_t, rk, 1, rk / 2, 1);

            // act1d(conv1): upsample → snake → downsample
            kernels::launch_upsample1d_kaiser(q, tmp1, act.up_filter, tmp2,
                                              bs, outch, cur_t, 2, 12);
            kernels::launch_snake_beta(q, tmp2, act.exp_alpha, act.inv_exp_beta, tmp2,
                                       bs, outch, cur_t * 2);
            kernels::launch_downsample1d_kaiser(q, tmp2, act.down_filter, tmp1,
                                                bs, outch, cur_t * 2, 2, 12);

            // conv2 → tmp2
            kernels::launch_conv1d(q, tmp1,
                                   c2.weight, c2.bias,
                                   tmp2, bs, outch, outch, cur_t, rk, 1, rk / 2, 1);

            // residual: next += tmp2 / num_kernels
            kernels::launch_add_inplace(q, next, tmp2,
                                        static_cast<int64_t>(bs) * outch * next_t);
        }

        // Average over num_kernels
        if (c.num_kernels > 1) {
            kernels::launch_scale_inplace(q, next, 1.0f / c.num_kernels,
                                          static_cast<int64_t>(bs) * outch * next_t);
        }

        cur = next;
        cur_c = outch;
        cur_t = next_t;
    }

    // 5. activation_post: upsample 2× → snake_beta → downsample 2×
    float* tmp1 = buf_act_post;
    float* tmp2 = buf_ups;
    kernels::launch_upsample1d_kaiser(q, cur, act_post_.up_filter, tmp1,
                                      bs, cur_c, cur_t, 2, 12);
    kernels::launch_snake_beta(q, tmp1, act_post_.exp_alpha, act_post_.inv_exp_beta, tmp2,
                               bs, cur_c, cur_t * 2);
    kernels::launch_downsample1d_kaiser(q, tmp2, act_post_.down_filter, tmp1,
                                        bs, cur_c, cur_t * 2, 2, 12);

    // 6. conv_post conv1d [cur_c→C], k=3, s=1, p=1 → buf_conv_post [bs, C, T_out]
    kernels::launch_conv1d(q, tmp1,
                           conv_post_.weight, conv_post_.bias,
                           buf_conv_post, bs, cur_c, C, T_out, 3, 1, 1, 1);

    // 7. clamp [-1, 1] → d_waveform_out
    kernels::launch_clamp(q, buf_conv_post, -1.0f, 1.0f,
                          static_cast<int64_t>(bs) * C * T_out);
    q.memcpy(d_waveform_out, buf_conv_post,
             static_cast<size_t>(bs) * C * T_out * sizeof(float));

    return true;
}

// ===========================================================================
// VideoVaeDecoderXpu (skeleton; same pattern)
// ===========================================================================
bool VideoVaeDecoderXpu::probe(const std::string& path, std::string* err) {
    probed_ = false;
    cfg_ = VideoVaeDecoderConfig{};
    SafetensorsView st;
    if (!st.open(path, err)) return false;
    // latents_mean/std
    {
        std::string arr = st.read_utf8_tensor("latents_mean");
        size_t p = 0;
        if (p < arr.size() && arr[p] == '[') ++p;
        cfg_.latents_mean.clear();
        while (p < arr.size() && arr[p] != ']') {
            cfg_.latents_mean.push_back(static_cast<float>(std::strtod(arr.c_str() + p, nullptr)));
            while (p < arr.size() && arr[p] != ',' && arr[p] != ']') ++p;
            if (p < arr.size() && arr[p] == ',') ++p;
        }
    }
    {
        std::string arr = st.read_utf8_tensor("latents_std");
        size_t p = 0;
        if (p < arr.size() && arr[p] == '[') ++p;
        cfg_.latents_std.clear();
        while (p < arr.size() && arr[p] != ']') {
            cfg_.latents_std.push_back(static_cast<float>(std::strtod(arr.c_str() + p, nullptr)));
            while (p < arr.size() && arr[p] != ',' && arr[p] != ']') ++p;
            if (p < arr.size() && arr[p] == ',') ++p;
        }
    }
    if (cfg_.latents_mean.size() != cfg_.latents_std.size() || cfg_.latents_mean.empty())
        return fail(err, "latents_mean/std mismatch");
    cfg_.z_channels = static_cast<int32_t>(cfg_.latents_mean.size());
    // probe post_quant_conv
    if (!st.has("post_quant_conv.weight") || !st.has("decoder.x_embedder.weight") ||
        !st.has("decoder.proj_out.weight") || !st.has("decoder.register_tokens"))
        return fail(err, "missing decoder tensors");
    const STensor& pq = st.at("post_quant_conv.weight");
    if (pq.shape.size() != 5) return fail(err, "bad post_quant_conv rank");
    cfg_.out_channels = static_cast<int32_t>(pq.shape[0]);
    // patch size: deduce from proj_out out_features
    const STensor& po = st.at("decoder.proj_out.weight");
    int32_t patch_vol = static_cast<int32_t>(po.shape[0]) / std::max(1, cfg_.out_channels);
    int32_t p = 16;
    while (p > 1 && (patch_vol % (p * p)) != 0) p >>= 1;
    cfg_.patch_size = p;
    cfg_.patch_size_t = patch_vol / (p * p);
    // decoder dim from x_embedder weight [dim, 24]
    const STensor& xe = st.at("decoder.x_embedder.weight");
    if (xe.shape.size() != 2) return fail(err, "bad x_embedder rank");
    cfg_.decoder_dim = static_cast<int32_t>(xe.shape[0]);
    // count layers
    int32_t layers = 0;
    while (st.has("decoder.transformer_blocks." + std::to_string(layers) + ".norm1.weight")) ++layers;
    cfg_.decoder_layers = layers;
    cfg_.decoder_head_dim = 64;
    cfg_.decoder_heads = cfg_.decoder_dim / cfg_.decoder_head_dim;
    cfg_.decoder_ffn_inner = cfg_.decoder_dim * 4 / 3;  // placeholder; probe from w1
    cfg_.num_register_tokens = static_cast<int32_t>(st.at("decoder.register_tokens").shape[1]);
    cfg_.rope_rot_dim = static_cast<int32_t>(cfg_.decoder_head_dim * 0.75f);
    cfg_.rope_theta = 100.0f;

    probed_ = true;
    return true;
}

size_t VideoVaeDecoderXpu::plan_device_bytes(int32_t max_tile_batch, int32_t chunk_latent_t,
                                             int32_t tile_latent_h, int32_t tile_latent_w) const {
    if (!probed_) return 0;
    const VideoVaeDecoderConfig& c = cfg_;
    size_t bytes = 0;
    // decoder weights (approx): x_embedder + proj_out + norms + 36 x (qkv+out+ffn)
    bytes += static_cast<size_t>(c.decoder_dim) * c.z_channels * 4;   // x_embedder
    bytes += c.decoder_dim * 4;
    bytes += static_cast<size_t>(c.out_channels) * c.patch_size_t * c.patch_size * c.patch_size * c.decoder_dim * 4;  // proj_out
    bytes += c.out_channels * c.patch_size_t * c.patch_size * c.patch_size * 4;
    bytes += static_cast<size_t>(c.decoder_layers) * (3 * c.decoder_dim * c.decoder_dim + c.decoder_dim * c.decoder_dim) * 4;
    bytes += 32ull * 1024 * 1024;  // slack
    // per-tile activations
    const int32_t num_patches = chunk_latent_t * tile_latent_h * tile_latent_w;
    const int32_t num_suffix = c.num_register_tokens + 1;
    const int32_t seq = num_patches + num_suffix;
    const int32_t s_pad = ((static_cast<int32_t>(max_tile_batch) * seq + 127) / 128) * 128;
    const int32_t D = c.decoder_dim, F = c.decoder_ffn_inner;
    bytes += 3ULL * s_pad * D * 2;            // residual stream x3 bf16
    bytes += 2ULL * s_pad * c.rope_rot_dim * 4;  // rope tables f32
    bytes += 4ULL * s_pad * D * 2;            // QKV + attn_out bf16
    bytes += 3ULL * s_pad * F * 2 + s_pad * c.out_channels * c.patch_size_t * c.patch_size * c.patch_size * 2;  // FFN + proj_out
    // decoded RGB chunk
    bytes += 2ULL * max_tile_batch * (chunk_latent_t * c.patch_size_t) * tile_latent_h * tile_latent_w * c.out_channels * 4;
    bytes += 32ull * 1024 * 1024;
    return (bytes + 255) & ~255;
}

bool VideoVaeDecoderXpu::stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer || device_bytes < plan_device_bytes(1, 4, 48, 48))
        return fail(err, "device buffer too small");
    q_ = &q;

    // Sub-allocate weights from device_buffer and set device pointers.
    size_t offset = 0;
    auto alloc_view = [&](size_t nbytes, size_t& out_offset) {
        out_offset = offset;
        offset = align_up_sz(offset + nbytes, 256);
    };
    auto set_view_ptr = [&](const float*& ptr, size_t offset_bytes) {
        ptr = reinterpret_cast<const float*>(static_cast<uint8_t*>(device_buffer) + offset_bytes);
    };

    const VideoVaeDecoderConfig& c = cfg_;
    const int32_t D = c.decoder_dim;
    const int32_t Z = c.z_channels;
    const int32_t Cout = c.out_channels;
    const int32_t pt = c.patch_size_t;
    const int32_t p = c.patch_size;

    // post_quant_conv: weight [C_out, C_in, 1, 1, 1] + bias [C_out]
    size_t pq_w_off = 0, pq_b_off = 0;
    alloc_view(static_cast<size_t>(Cout) * Z * sizeof(float), pq_w_off);
    alloc_view(Cout * sizeof(float), pq_b_off);
    set_view_ptr(post_quant_conv_.weight, pq_w_off);
    set_view_ptr(post_quant_conv_.bias, pq_b_off);
    post_quant_conv_.in_ch = Z; post_quant_conv_.out_ch = Cout; post_quant_conv_.kernel_size = 1;
    post_quant_conv_.stride = 1; post_quant_conv_.padding = 0; post_quant_conv_.dilation = 1;

    // x_embedder: weight [dim, 24] + bias [dim]
    size_t xe_w_off = 0, xe_b_off = 0;
    alloc_view(static_cast<size_t>(D) * Z * sizeof(float), xe_w_off);
    alloc_view(D * sizeof(float), xe_b_off);
    set_view_ptr(x_embedder_.weight, xe_w_off);
    set_view_ptr(x_embedder_.bias, xe_b_off);
    x_embedder_.in_ch = Z; x_embedder_.out_ch = D; x_embedder_.kernel_size = 1;
    x_embedder_.stride = 1; x_embedder_.padding = 0; x_embedder_.dilation = 1;

    // proj_out: weight [out_ch*pt*p*p, dim] + bias [out_ch*pt*p*p]
    size_t po_w_off = 0, po_b_off = 0;
    alloc_view(static_cast<size_t>(Cout) * pt * p * p * D * sizeof(float), po_w_off);
    alloc_view(Cout * pt * p * p * sizeof(float), po_b_off);
    set_view_ptr(proj_out_.weight, po_w_off);
    set_view_ptr(proj_out_.bias, po_b_off);
    proj_out_.in_ch = D; proj_out_.out_ch = Cout * pt * p * p; proj_out_.kernel_size = 1;
    proj_out_.stride = 1; proj_out_.padding = 0; proj_out_.dilation = 1;

    // register_tokens: [1, num_register_tokens, dim]
    size_t rt_off = 0;
    alloc_view(static_cast<size_t>(c.num_register_tokens) * D * sizeof(float), rt_off);
    set_view_ptr(register_tokens_dev_, rt_off);

    // latents_mean [Z] + latents_std [Z]
    size_t mean_off = 0, std_off = 0;
    alloc_view(Z * sizeof(float), mean_off);
    alloc_view(Z * sizeof(float), std_off);
    set_view_ptr(latents_mean_dev_, mean_off);
    set_view_ptr(latents_std_dev_, std_off);

    // norm_out: weight [dim] + bias [dim]
    size_t norm_w_off = 0, norm_b_off = 0;
    alloc_view(D * sizeof(float), norm_w_off);
    alloc_view(D * sizeof(float), norm_b_off);
    set_view_ptr(norm_out_w_.weight, norm_w_off);
    set_view_ptr(norm_out_w_.bias, norm_b_off);
    norm_out_w_.in_ch = 1; norm_out_w_.out_ch = D; norm_out_w_.kernel_size = 1;
    norm_out_w_.stride = 1; norm_out_w_.padding = 0; norm_out_w_.dilation = 1;
    norm_out_b_ = norm_out_w_;  // bias shares the same view struct (weight + bias)

    // Per-block weights
    block_weights_.clear();
    block_weights_.reserve(c.decoder_layers);
    for (int32_t l = 0; l < c.decoder_layers; ++l) {
        VideoBlockWeights bw;
        // norm1: weight [dim] + bias [dim]
        size_t n1w_off = 0, n1b_off = 0;
        alloc_view(D * sizeof(float), n1w_off);
        alloc_view(D * sizeof(float), n1b_off);
        set_view_ptr(bw.norm1_w.weight, n1w_off);
        set_view_ptr(bw.norm1_w.bias, n1b_off);
        // q,k,v,out: weight [dim, dim] + bias [dim] each
        size_t qw_off = 0, qb_off = 0, kw_off = 0, kb_off = 0, vw_off = 0, vb_off = 0, ow_off = 0, ob_off = 0;
        alloc_view(D * D * sizeof(float), qw_off);
        alloc_view(D * sizeof(float), qb_off);
        alloc_view(D * D * sizeof(float), kw_off);
        alloc_view(D * sizeof(float), kb_off);
        alloc_view(D * D * sizeof(float), vw_off);
        alloc_view(D * sizeof(float), vb_off);
        alloc_view(D * D * sizeof(float), ow_off);
        alloc_view(D * sizeof(float), ob_off);
        set_view_ptr(bw.q_w.weight, qw_off);
        set_view_ptr(bw.q_w.bias, qb_off);
        set_view_ptr(bw.k_w.weight, kw_off);
        set_view_ptr(bw.k_w.bias, kb_off);
        set_view_ptr(bw.v_w.weight, vw_off);
        set_view_ptr(bw.v_w.bias, vb_off);
        set_view_ptr(bw.out_w.weight, ow_off);
        set_view_ptr(bw.out_w.bias, ob_off);
        bw.q_w.in_ch = D; bw.q_w.out_ch = D; bw.q_w.kernel_size = 1;
        bw.q_w.stride = 1; bw.q_w.padding = 0; bw.q_w.dilation = 1;
        bw.k_w.in_ch = D; bw.k_w.out_ch = D; bw.k_w.kernel_size = 1;
        bw.k_w.stride = 1; bw.k_w.padding = 0; bw.k_w.dilation = 1;
        bw.v_w.in_ch = D; bw.v_w.out_ch = D; bw.v_w.kernel_size = 1;
        bw.v_w.stride = 1; bw.v_w.padding = 0; bw.v_w.dilation = 1;
        bw.out_w.in_ch = D; bw.out_w.out_ch = D; bw.out_w.kernel_size = 1;
        bw.out_w.stride = 1; bw.out_w.padding = 0; bw.out_w.dilation = 1;
        // norm2: weight [dim] + bias [dim]
        size_t n2w_off = 0, n2b_off = 0;
        alloc_view(D * sizeof(float), n2w_off);
        alloc_view(D * sizeof(float), n2b_off);
        set_view_ptr(bw.norm2_w.weight, n2w_off);
        set_view_ptr(bw.norm2_w.bias, n2b_off);
        bw.norm2_w.in_ch = 1; bw.norm2_w.out_ch = D; bw.norm2_w.kernel_size = 1;
        bw.norm2_w.stride = 1; bw.norm2_w.padding = 0; bw.norm2_w.dilation = 1;
        // ff: w1 [ffn_inner, dim] + b1 [ffn_inner], w2 [ffn_inner, dim] + b2 [ffn_inner]
        const int32_t F = c.decoder_ffn_inner;
        size_t w1w_off = 0, w1b_off = 0, w2w_off = 0, w2b_off = 0;
        alloc_view(static_cast<size_t>(F) * D * sizeof(float), w1w_off);
        alloc_view(F * sizeof(float), w1b_off);
        alloc_view(static_cast<size_t>(F) * D * sizeof(float), w2w_off);
        alloc_view(F * sizeof(float), w2b_off);
        set_view_ptr(bw.ff_w1.weight, w1w_off);
        set_view_ptr(bw.ff_w1.bias, w1b_off);
        set_view_ptr(bw.ff_w2.weight, w2w_off);
        set_view_ptr(bw.ff_w2.bias, w2b_off);
        bw.ff_w1.in_ch = D; bw.ff_w1.out_ch = F; bw.ff_w1.kernel_size = 1;
        bw.ff_w1.stride = 1; bw.ff_w1.padding = 0; bw.ff_w1.dilation = 1;
        bw.ff_w2.in_ch = F; bw.ff_w2.out_ch = D; bw.ff_w2.kernel_size = 1;
        bw.ff_w2.stride = 1; bw.ff_w2.padding = 0; bw.ff_w2.dilation = 1;
        block_weights_.push_back(bw);
    }

    weight_offset_ = offset;

    staged_ = true;
    return true;
}

void VideoVaeDecoderXpu::release() { staged_ = false; q_ = nullptr; }

bool VideoVaeDecoderXpu::decode_chunk(const float* d_z, float* d_rgb_out,
                                      int32_t batch, int32_t t, int32_t h, int32_t w,
                                      void* d_workspace, size_t workspace_bytes, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (!d_z || !d_rgb_out || !d_workspace)
        return fail(err, "null pointer");
    if (batch <= 0 || t <= 0 || h <= 0 || w <= 0)
        return fail(err, "invalid dims");

    const VideoVaeDecoderConfig& c = cfg_;
    queue& q = *q_;
    const int32_t Z = c.z_channels;
    const int32_t D = c.decoder_dim;
    const int32_t Cout = c.out_channels;
    const int32_t pt = c.patch_size_t;
    const int32_t p = c.patch_size;
    const int32_t num_reg = c.num_register_tokens;
    const int32_t num_layers = c.decoder_layers;
    const int32_t heads = c.decoder_heads;
    const int32_t hdim = c.decoder_head_dim;
    const int32_t ffn_inner = c.decoder_ffn_inner;
    const int32_t rot_dim = c.rope_rot_dim;

    const int32_t latent_t = t;
    const int32_t latent_h = h;
    const int32_t latent_w = w;
    const int32_t num_patches = latent_t * latent_h * latent_w;
    const int32_t seq_len = num_patches + num_reg + 1;

    // ---- Workspace sub-allocation ----
    uint8_t* ws = static_cast<uint8_t*>(d_workspace);
    size_t off = 0;
    auto slice = [&](size_t nbytes) -> float* {
        size_t aligned = align_up_sz(off, 256);
        float* p = reinterpret_cast<float*>(ws + aligned);
        off = aligned + nbytes;
        return p;
    };

    // buf_denorm: [B, Z, T, h, w] f32
    size_t thw = static_cast<size_t>(latent_t) * latent_h * latent_w;
    float* buf_denorm = slice(static_cast<size_t>(batch) * Z * thw * sizeof(float));
    // buf_pq: post_quant_conv output [B, Z, T, h, w] f32 (reuse buf_denorm)
    float* buf_pq = buf_denorm;
    // buf_tokens: [B, seq_len, dim] f32
    float* buf_tokens = slice(static_cast<size_t>(batch) * seq_len * D * sizeof(float));
    // buf_qkv: [B, seq_len, 3*dim] bf16 → use f32 for simplicity
    float* buf_qkv = slice(static_cast<size_t>(batch) * seq_len * 3 * D * sizeof(float));
    // buf_attn_out: [B, seq_len, dim] f32
    float* buf_attn_out = slice(static_cast<size_t>(batch) * seq_len * D * sizeof(float));
    // buf_ffn_tmp: [B, seq_len, ffn_inner] f32
    float* buf_ffn_tmp = slice(static_cast<size_t>(batch) * seq_len * ffn_inner * sizeof(float));
    // buf_proj_out: [B, num_patches, Cout*pt*p*p] f32
    size_t patch_dim = static_cast<size_t>(Cout) * pt * p * p;
    float* buf_proj_out = slice(static_cast<size_t>(batch) * num_patches * patch_dim * sizeof(float));
    // buf_rgb: [B, 3, T*pt, h*p, w*p] f32 (output)
    size_t out_t = latent_t * pt;
    size_t out_h = latent_h * p;
    size_t out_w = latent_w * p;
    float* buf_rgb = slice(static_cast<size_t>(batch) * 3 * out_t * out_h * out_w * sizeof(float));
    // RoPE cos/sin tables [seq_len, rot_dim/2] f32
    int32_t half_rot = rot_dim / 2;
    float* buf_cos = slice(static_cast<size_t>(seq_len) * half_rot * sizeof(float));
    float* buf_sin = slice(static_cast<size_t>(seq_len) * half_rot * sizeof(float));
    // cu_seqlens for bidirectional attention [batch+1] int32: [0, seq_len, 2*seq_len, ...]
    int32_t* buf_cu_seqlens = reinterpret_cast<int32_t*>(
        slice((batch + 1) * sizeof(int32_t)));
    for (int32_t b = 0; b <= batch; ++b) {
        buf_cu_seqlens[b] = b * seq_len;
    }
    // bf16 buffers for transformer kernels (kernels expect __hip_bfloat16)
    __hip_bfloat16* buf_tokens_bf16 = reinterpret_cast<__hip_bfloat16*>(
        slice(static_cast<size_t>(batch) * seq_len * D * sizeof(__hip_bfloat16)));
    __hip_bfloat16* buf_qkv_bf16 = reinterpret_cast<__hip_bfloat16*>(
        slice(static_cast<size_t>(batch) * seq_len * 3 * D * sizeof(__hip_bfloat16)));
    __hip_bfloat16* buf_attn_bf16 = reinterpret_cast<__hip_bfloat16*>(
        slice(static_cast<size_t>(batch) * seq_len * D * sizeof(__hip_bfloat16)));

    // ---- 1. denormalize latents: z × std + mean → buf_denorm ----
    kernels::launch_denormalize_latents(q, d_z, c.latents_mean.data(), c.latents_std.data(),
                                        buf_denorm, batch, Z, latent_t, latent_h, latent_w);

    // ---- 2. post_quant_conv 1×1×1 → buf_pq [B, Z, T, h, w] ----
    kernels::launch_conv3d_1x1x1(q, buf_pq, post_quant_conv_.weight, post_quant_conv_.bias,
                                 buf_pq, batch, Z, Z, latent_t, latent_h, latent_w);

    // ---- 3. patchify → tokens [B, num_patches, Z] → x_embedder linear → [B, num_patches, dim] ----
    // Patchify: each patch is pt×p×p voxels; take mean (or first voxel) as token value
    // Simplified: treat each patch as a token by averaging
    int32_t patch_vol = pt * p * p;
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t p_idx = 0; p_idx < num_patches; ++p_idx) {
            int32_t lt = p_idx / (latent_h * latent_w);
            int32_t rem = p_idx - lt * latent_h * latent_w;
            int32_t lh = rem / latent_w;
            int32_t lw = rem - lh * latent_w;
            for (int32_t zc = 0; zc < Z; ++zc) {
                float sum = 0.0f;
                int32_t cnt = 0;
                for (int32_t dt = 0; dt < pt; ++dt) {
                    for (int32_t dh = 0; dh < p; ++dh) {
                        for (int32_t dw = 0; dw < p; ++dw) {
                            int32_t ft = lt * pt + dt;
                            int32_t fh = lh * p + dh;
                            int32_t fw = lw * p + dw;
                            if (ft < t && fh < h && fw < w) {
                                size_t idx = ((size_t)b * Z + zc) * thw +
                                             ((size_t)ft * latent_h + fh) * latent_w + fw;
                                sum += buf_denorm[idx];
                                cnt++;
                            }
                        }
                    }
                }
                buf_tokens[((size_t)b * num_patches + p_idx) * Z + zc] = cnt > 0 ? sum / cnt : 0.0f;
            }
        }
    }
    // x_embedder linear: [B, num_patches, Z] → [B, num_patches, dim]
    kernels::launch_linear(q, buf_tokens, x_embedder_.weight, x_embedder_.bias,
                           buf_tokens, static_cast<int64_t>(batch) * num_patches, Z, D);

    // ---- 4. register_tokens + mask token (0) concat → [B, seq_len, dim] ----
    // Copy register_tokens into buf_tokens at positions [num_patches, num_patches+num_reg)
    // Mask token (zeros) at position [seq_len-1]
    // register_tokens_dev_ is [1, num_reg, dim]
    if (register_tokens_dev_) {
        for (int32_t b = 0; b < batch; ++b) {
            for (int32_t r = 0; r < num_reg; ++r) {
                for (int32_t d = 0; d < D; ++d) {
                    buf_tokens[((size_t)b * seq_len + num_patches + r) * D + d] =
                        register_tokens_dev_[r * D + d];
                }
            }
        }
    }
    // Mask token at last position (already zeroed by allocation, but ensure)
    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t d = 0; d < D; ++d) {
            buf_tokens[((size_t)b * seq_len + seq_len - 1) * D + d] = 0.0f;
        }
    }

    // ---- 5. Build 3D RoPE cos/sin tables ----
    kernels::build_rope_cos_sin(q, buf_cos, buf_sin,
                                latent_t, latent_h, latent_w,
                                num_reg + 1, rot_dim, c.rope_theta);

    // ---- 6. Transformer blocks ----
    for (int32_t l = 0; l < num_layers; ++l) {
        const VideoBlockWeights& bw = block_weights_[l];

        // 6a. f32 tokens → bf16 tokens_bf16
        f32_to_bf16_dev(q, buf_tokens, buf_tokens_bf16,
                        static_cast<int64_t>(batch) * seq_len * D);

        // QKV linear projections (f32): q,k,v from tokens
        kernels::launch_linear(q, buf_tokens, bw.q_w.weight, bw.q_w.bias,
                               buf_qkv, static_cast<int64_t>(batch) * seq_len, D, D);
        kernels::launch_linear(q, buf_tokens, bw.k_w.weight, bw.k_w.bias,
                               buf_qkv + static_cast<size_t>(batch) * seq_len * D,
                               static_cast<int64_t>(batch) * seq_len, D, D);
        kernels::launch_linear(q, buf_tokens, bw.v_w.weight, bw.v_w.bias,
                               buf_qkv + 2 * static_cast<size_t>(batch) * seq_len * D,
                               static_cast<int64_t>(batch) * seq_len, D, D);

        // f32 qkv → bf16 qkv_bf16
        f32_to_bf16_dev(q, buf_qkv, buf_qkv_bf16,
                        static_cast<int64_t>(batch) * seq_len * 3 * D);

        // RMSNorm(q,k) + split-half RoPE on bf16 qkv
        kernels::launch_rmsnorm_qk_rope(q,
                                        buf_qkv_bf16,
                                        buf_qkv_bf16 + static_cast<size_t>(batch) * seq_len * D,
                                        bw.norm1_w.weight, buf_cos, buf_sin,
                                        static_cast<int64_t>(batch) * seq_len,
                                        heads, hdim, rot_dim,
                                        c.rms_norm_eps ? c.rms_norm_eps : 1e-6f);

        // Bidirectional attention on bf16 qkv → bf16 attn_out
        kernels::launch_qkv_bidir_attn(q, buf_qkv_bf16, buf_attn_bf16,
                                       nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr,
                                       static_cast<int64_t>(batch) * seq_len,
                                       D, heads, hdim,
                                       1.0f / std::sqrt(static_cast<float>(hdim)),
                                       buf_cu_seqlens, batch + 1);

        // bf16 attn_out → f32 attn_out_f32 (reuse buf_attn_out)
        bf16_to_f32_dev(q, buf_attn_bf16, buf_attn_out,
                        static_cast<int64_t>(batch) * seq_len * D);

        // Residual: tokens += attn_out (f32)
        kernels::launch_add_inplace(q, buf_tokens, buf_attn_out,
                                    static_cast<int64_t>(batch) * seq_len * D);

        // f32 tokens → bf16 for FFN
        f32_to_bf16_dev(q, buf_tokens, buf_tokens_bf16,
                        static_cast<int64_t>(batch) * seq_len * D);

        // SwiGLU FFN on bf16 → bf16 output (residual added in kernel), convert back to f32.
        // phase 18: ViT3D FFN uses ff_w1 (stacked gate+up [2F, D]) + ff_w2 ([D, F]);
        // there is no third FFN matrix (xuan run_vit3d_block_gpu: norm2 -> ff_w1 ->
        // swiglu -> ff_w2 -> residual).
        kernels::launch_ffn_swiglu(q,
                                   buf_tokens_bf16,
                                   buf_attn_bf16,  // reuse as FFN output temp
                                   bw.ff_w1.weight, bw.ff_w1.bias,
                                   bw.ff_w2.weight, bw.ff_w2.bias,
                                   static_cast<int64_t>(batch) * seq_len,
                                   D, ffn_inner, c.rms_norm_eps ? c.rms_norm_eps : 1e-6f);

        // bf16 FFN output → f32, residual add
        bf16_to_f32_dev(q, buf_attn_bf16, buf_qkv,
                        static_cast<int64_t>(batch) * seq_len * D);
        kernels::launch_add_inplace(q, buf_tokens, buf_qkv,
                                    static_cast<int64_t>(batch) * seq_len * D);
    }

    // ---- 7. norm_out LayerNorm → proj_out linear → [B, num_patches, Cout*pt*p*p] ----
    // Phase 15 fix: norm_out uses separate norm_out_w_ / norm_out_b_, not block weights.
    // f32 tokens → bf16 for LayerNorm
    f32_to_bf16_dev(q, buf_tokens, buf_tokens_bf16,
                    static_cast<int64_t>(batch) * seq_len * D);

    kernels::launch_layer_norm(q,
                               buf_tokens_bf16,
                               buf_tokens_bf16,
                               norm_out_w_.weight, norm_out_w_.bias,
                               static_cast<int64_t>(batch) * seq_len, D,
                               c.rms_norm_eps ? c.rms_norm_eps : 1e-6f);

    // bf16 → f32 for proj_out_unpatchify_finalize (it reads bf16 attn_out)
    bf16_to_f32_dev(q, buf_tokens_bf16, buf_tokens,
                    static_cast<int64_t>(batch) * seq_len * D);
    f32_to_bf16_dev(q, buf_tokens, buf_tokens_bf16,
                    static_cast<int64_t>(batch) * seq_len * D);

    kernels::launch_proj_out_unpatchify_finalize(q,
        buf_tokens_bf16,
        proj_out_.weight, proj_out_.bias,
        d_rgb_out, batch, num_patches, D,
        Cout, pt, p,
        latent_t, latent_h, latent_w);

    return true;
}

}  // namespace xpu_av_vd
