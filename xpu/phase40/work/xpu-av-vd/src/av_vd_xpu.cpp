// av_vd_xpu.cpp — audio VAE (BigVGAN decode + DAC encode) and video VAE decoder
// (ViT3D) host driver for Intel XPU / SYCL.
// Original code, Apache-2.0 (xuan-xpu-port phase 15).
//
// Semantics follow xuan src/codecs/audio_vae/ and src/codecs/video_vae/ and were
// validated against the vendor ComfyUI/torch reference (comfy.ldm.minimax.vae /
// comfy.ldm.minimax.audio_vae) on B70; see XPU_PORT_PHASE15.md.
//
// Phase-15 B70 hardening:
//   * stage(): weights uploaded once through a pinned staging buffer
//     (sycl::malloc_host) with q.memcpy + q.wait() per chunk; the caller device
//     buffer is sub-allocated (256 B aligned) into per-tensor device pointers.
//   * decode(): host skeleton completed; every activation lives in a device USM
//     workspace (caller-provided); kernels only ever receive device USM pointers.
//   * optional oneDNN f32 matmul fast path (SYCL interop, USM) for large linear
//     layers; scalar SYCL kernels remain the parity reference / fallback
//     (P15_NO_ONEDNN=1).  P15_VERBOSE=1 prints per-stage timing on stderr.
//   * single process / single queue / single handle; every kernel launch <= 98304.
#include "xpu_av_vd_xpu.hpp"
#include "sycl_kernels.hpp"

// phase 40: the oneDNN f32 gemm path is opt-in on host builds; with
// XPU_AV_VD_USE_ONEDNN undefined the dnnl_* helpers below compile to the
// scalar fallback, so no oneDNN header/target is required to build the module.
#if defined(XPU_AV_VD_USE_ONEDNN) || defined(XPU_USE_ONEDNN)
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#define XPU_AV_VD_DNNL 1
#else
#define XPU_AV_VD_DNNL 0
#endif

// Phase 28 (item 102): optional BF16 fast path through xpu-vae-perf-opt.
// Opt-in: the module is only referenced when XPU_AV_VD_USE_VAE_FASTPATH is
// defined (B70 build) AND VideoVaeDecoderConfig::use_vae_fastpath is set.
// The scalar / oneDNN-f32 path remains the baseline and the fallback.
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
#include "vae_perf_opt.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace xpu_av_vd {

struct AudioEncBlock {
    const float *alpha0 = nullptr;  // Snake1d alpha [dim//2] (c_prev x 1)
    struct RU {
        const float *alpha0 = nullptr, *w1 = nullptr, *b1 = nullptr, *alpha1 = nullptr, *w2 = nullptr, *b2 = nullptr;
        int32_t dilation = 1;
    };
    RU ru[3];
    const float *alpha_out = nullptr, *w_out = nullptr, *b_out = nullptr;
    int32_t c_in = 0, c_out = 0, stride = 0;
};
struct AudioEnc {
    bool ok = false;
    const float *conv_in_w = nullptr, *conv_in_b = nullptr;  // [64,1,7]
    std::vector<AudioEncBlock> blocks;                        // 5 EncoderBlocks
    const float *final_alpha = nullptr, *final_w = nullptr, *final_b = nullptr;  // Snake1d 2048 + conv 2048->2048 k3
    int32_t d_latent = 2048;
    // pre_block (AttnProjection): in_dim=2048, out_dim=32, num_heads=8, hidden=64
    const float *n1w = nullptr, *n1b = nullptr, *n3w = nullptr, *n3b = nullptr;  // norm1/norm3 [2048]
    const float *qkv_w = nullptr, *q_bias = nullptr, *v_bias = nullptr;  // [6144,2048], [2048], [2048]
    const float *attn_proj_w = nullptr, *attn_proj_b = nullptr;  // [32,32],[32]
    const float *proj_w = nullptr, *proj_b = nullptr;            // [32,2048],[32]
    const float *n2w = nullptr, *n2b = nullptr;                  // [32]
    const float *mlp_norm_w = nullptr, *mlp_norm_b = nullptr;    // [32]
    const float *w0 = nullptr, *b0 = nullptr, *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr;
    const float *mean_proj_w = nullptr, *mean_proj_b = nullptr;  // [32,32,1]
    const float *lat_mean = nullptr, *lat_std = nullptr;
    int32_t n_heads = 8, head_dim = 256, out_dim = 32, hidden = 64;
};


using namespace sycl;

namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}
inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }
inline size_t align_up_f32(size_t numel) { return align_up(numel * sizeof(float), 256); }

constexpr size_t kWeightAlign = 256;
constexpr size_t kStageChunk = 64ull * 1024 * 1024;  // pinned staging chunk (bytes)
constexpr float kRmsEps = 1e-5f;
constexpr float kLnEps = 1e-5f;
constexpr float kQkNormEps = 1e-5f;
constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return dflt;
    return std::atoi(e);
}
bool onednn_enabled() {
    static int v = env_int("P15_NO_ONEDNN", 0) ? 0 : 1;
    return v == 1;
}
bool verbose_enabled() {
    static int v = env_int("P15_VERBOSE", 0);
    return v == 1;
}
std::chrono::steady_clock::time_point g_t0 = std::chrono::steady_clock::now();
double elapsed_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_t0).count();
}
void vlog(const char* fmt, ...) {
    if (!verbose_enabled()) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "  [+%.1f ms]\n", elapsed_ms());
}
inline void reset_clock() { g_t0 = std::chrono::steady_clock::now(); }

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ---- minimal safetensors reader (host, pure CPU; loads the file into RAM) ----
struct STensor {
    int dt = -1;  // 0=F32, 1=F16, 2=BF16, 3=F64
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
    float at_f32(size_t idx) const {
        switch (dt) {
            case 0: { float f; std::memcpy(&f, data + idx * 4, 4); return f; }
            case 1: { uint16_t h; std::memcpy(&h, data + idx * 2, 2); return f16_to_f32(h); }
            case 2: { uint16_t h; std::memcpy(&h, data + idx * 2, 2); return bf16_to_f32(h); }
            case 3: { double d; std::memcpy(&d, data + idx * 8, 8); return static_cast<float>(d); }
            default: return 0.0f;
        }
    }
};

class SafetensorsView {
public:
    SafetensorsView() = default;
    ~SafetensorsView() { close(); }
    SafetensorsView(const SafetensorsView&) = delete;
    SafetensorsView& operator=(const SafetensorsView&) = delete;

    bool open(const std::string& path, std::string* err) {
        close();
        std::ifstream fs(path, std::ios::binary | std::ios::ate);
        if (!fs) return fail(err, "open failed: " + path);
        const std::streamoff sz = fs.tellg();
        if (sz <= 0) return fail(err, "empty file: " + path);
        const size_t fsize = static_cast<size_t>(sz);
        fs.seekg(0);
        buf_.resize(fsize);
        if (!fs.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(fsize)))
            return fail(err, "read failed: " + path);
        if (fsize < 10) return fail(err, "file too small");
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize) return fail(err, "bad safetensors header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), static_cast<size_t>(hlen));
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(header_, err);
    }
    void close() {
        buf_.clear(); buf_.shrink_to_fit();
        data_base_ = nullptr;
        tensors_.clear(); order_.clear(); meta_.clear();
    }
    bool has(const std::string& k) const { return tensors_.count(k) != 0; }
    const STensor& at(const std::string& k) const { return tensors_.at(k); }
    const std::vector<std::string>& keys() const { return order_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return meta_; }

    // f32 read (converts F32/F16/BF16/F64 -> f32)
    bool read_f32(const std::string& k, std::vector<float>& out) const {
        auto it = tensors_.find(k);
        if (it == tensors_.end()) return false;
        const STensor& t = it->second;
        out.resize(t.numel());
        for (size_t i = 0; i < out.size(); ++i) out[i] = t.at_f32(i);
        return true;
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
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i]);
            ++i;
        }
        if (i >= s.size()) return false;
        ++i;  // closing quote
        return true;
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
            i = ws(s, i);
            if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
            i = ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                if (!parse_object(s, i, key)) return fail(err, "bad object " + key);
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
                i = ws(s, i);
                if (i >= s.size() || s[i] != ':') return false;
                i = ws(s, i + 1);
                if (!pstr(s, i, mv)) return false;
                meta_.emplace_back(mk, mv);
                i = ws(s, i);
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
            i = ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            i = ws(s, i + 1);
            if (fk == "dtype") {
                if (!pstr(s, i, fv)) return false;
                if (fv == "F32") t.dt = 0;
                else if (fv == "F16") t.dt = 1;
                else if (fv == "BF16") t.dt = 2;
                else if (fv == "F64") t.dt = 3;
                else t.dt = -1;
            } else if (fk == "shape") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                while (true) {
                    i = ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    char* endp = nullptr;
                    t.shape.push_back(std::strtoll(s.c_str() + i, &endp, 10));
                    while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                    if (i < s.size() && s[i] == ',') ++i;
                }
            } else if (fk == "data_offsets") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                char* endp = nullptr;
                off0 = std::strtoull(s.c_str() + i, &endp, 10);
                while (i < s.size() && s[i] != ',') ++i;
                ++i;
                off1 = std::strtoull(s.c_str() + i, &endp, 10);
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
        const size_t esz = t.dt == 0 ? 4 : (t.dt == 3 ? 8 : 2);
        t.nbytes = elems * esz;
        if (off1 < off0 || off1 - off0 != t.nbytes) return fail(nullptr, "bad offsets for " + key);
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

// ---- device weight arena: caller-provided buffer sub-allocated per tensor ----
struct DevSpan {
    const float* ptr = nullptr;
    size_t numel = 0;
};

// A device weight table: names -> device spans inside one caller-provided buffer.
// plan() reserves names (host); upload() copies through pinned staging (device).
struct WeightTable {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    size_t used = 0;
    std::map<std::string, DevSpan> t;
    std::map<std::string, std::vector<float>> host;  // staging source (probe-time read)

    void reset() { base = nullptr; bytes = 0; used = 0; t.clear(); host.clear(); }

    void set_arena(void* b, size_t n) { base = static_cast<uint8_t*>(b); bytes = n; }

    // Load the host source from the checkpoint (must be called before plan()).
    bool load_host(const SafetensorsView& st, const std::string& key, const std::string& name,
                   std::string* err) {
        std::vector<float> h;
        if (!st.read_f32(key, h)) return fail(err, "missing tensor: " + key);
        host[name] = std::move(h);
        return true;
    }
    // Reserve the tensor; fails if the arena is too small.
    bool plan(const std::string& name, size_t numel, std::string* err) {
        const size_t nb = align_up(std::max<size_t>(1, numel) * sizeof(float), kWeightAlign);
        if (used + nb > bytes) return fail(err, "weight arena too small while planning " + name);
        t[name] = DevSpan{reinterpret_cast<const float*>(base + used), numel};
        used += nb;
        return true;
    }
    const float* get(const std::string& name) const {
        auto it = t.find(name);
        return it == t.end() ? nullptr : it->second.ptr;
    }
    bool has(const std::string& name) const { return t.count(name) != 0; }
};

// Upload host f32 -> device through a pinned staging buffer (chunked, q.wait each chunk).
bool upload_pinned(queue& q, uint8_t* dst_device, const float* src_host, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    float* pinned = sycl::malloc_host<float>(kStageChunk, q);
    if (!pinned) return fail(err, "malloc_host staging failed");
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(kStageChunk, bytes - done);
        std::memcpy(pinned, reinterpret_cast<const uint8_t*>(src_host) + done, chunk);
        q.memcpy(dst_device + done, pinned, chunk);
        q.wait();
        done += chunk;
    }
    sycl::free(pinned, q);
    return true;
}

// Upload every planned tensor in the table from its host staging vector.
bool upload_all(queue& q, WeightTable& wt, std::string* err) {
    for (auto& kv : wt.t) {
        auto it = wt.host.find(kv.first);
        if (it == wt.host.end()) return fail(err, "no host source for " + kv.first);
        const std::vector<float>& h = it->second;
        if (h.size() != kv.second.numel) return fail(err, "host size mismatch " + kv.first);
        if (!upload_pinned(q, const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(kv.second.ptr)),
                           h.data(), h.size() * sizeof(float), err))
            return false;
    }
    return true;
}

double elapsed_ms_from(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ===========================================================================
// oneDNN f32 matmul (SYCL interop, device USM): C[M,N] = A[M,K] @ W^T + bias
// (W is [N,K] row-major).  Returns false if oneDNN is unavailable/fails.
// ===========================================================================
#if XPU_AV_VD_DNNL
struct DnnlEngine {
    dnnl::engine eng{dnnl::engine::kind::gpu, 0};
    bool ok = false;
};
DnnlEngine* get_dnnl_engine(queue& q) {
    static DnnlEngine* cache = nullptr;
    if (!cache) {
        cache = new DnnlEngine();
        try {
            cache->eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
            cache->ok = true;
        } catch (...) {
            cache->ok = false;
        }
    }
    return cache;
}

bool dnnl_gemm_nt(queue& q, const float* A, const float* W, const float* bias, float* C,
                  int64_t M, int32_t K, int32_t N) {
    if (!onednn_enabled()) return false;
    DnnlEngine* ec = get_dnnl_engine(q);
    if (!ec->ok) return false;
    try {
        using dt = dnnl::memory::data_type;
        auto md_a = dnnl::memory::desc({M, K}, dt::f32, dnnl::memory::format_tag::ab);
        // oneDNN matmul weights are logical [K, N]; our W is [N, K] row-major, i.e. element
        // (k, n) = W[n*K + k] -> strides {1, K} = format_tag "ba"
        auto md_w = dnnl::memory::desc({K, N}, dt::f32, dnnl::memory::format_tag::ba);
        auto md_c = dnnl::memory::desc({M, N}, dt::f32, dnnl::memory::format_tag::ab);
        dnnl::matmul::primitive_desc pd;
        if (bias) {
            auto md_b = dnnl::memory::desc({1, N}, dt::f32, dnnl::memory::format_tag::ab);
            pd = dnnl::matmul::primitive_desc(ec->eng, md_a, md_w, md_b, md_c);
        } else {
            pd = dnnl::matmul::primitive_desc(ec->eng, md_a, md_w, md_c);
        }
        auto m_a = dnnl::sycl_interop::make_memory(pd.src_desc(), ec->eng,
                                                   dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(A));
        auto m_w = dnnl::sycl_interop::make_memory(pd.weights_desc(), ec->eng,
                                                   dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(W));
        auto m_c = dnnl::sycl_interop::make_memory(pd.dst_desc(), ec->eng,
                                                   dnnl::sycl_interop::memory_kind::usm, C);
        dnnl::stream strm = dnnl::sycl_interop::make_stream(ec->eng, q);
        dnnl::matmul prim(pd);
        if (bias) {
            auto m_b = dnnl::sycl_interop::make_memory(pd.bias_desc(), ec->eng,
                                                       dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(bias));
            prim.execute(strm, {{DNNL_ARG_SRC, m_a}, {DNNL_ARG_WEIGHTS, m_w},
                                {DNNL_ARG_BIAS, m_b}, {DNNL_ARG_DST, m_c}});
        } else {
            prim.execute(strm, {{DNNL_ARG_SRC, m_a}, {DNNL_ARG_WEIGHTS, m_w}, {DNNL_ARG_DST, m_c}});
        }
        // oneDNN SYCL stream wait does not order against subsequent in-order queue
        // ops on some M (observed in phase 13): enqueue a trivial task to serialize.
        q.single_task([=]() {});
        return true;
    } catch (const std::exception& e) {
        if (verbose_enabled()) std::fprintf(stderr, "dnnl matmul failed: %s\n", e.what());
        return false;
    }
}

// Batched (heads) attention matmuls with oneDNN using explicit strides.
//   scores: S[h, m, n] = sum_d Q[m, h, d] * K[n, h, d]     (Q,K are [seq, heads*hd] rows)
//   pv:     O[m, h, d] = sum_n P[h, m, n] * V[n, h, d]     (V [seq, dim]; O written to [seq, dim])
// Returns false if oneDNN is unavailable / fails (caller falls back to the scalar kernel).
bool dnnl_attn_scores(queue& q, const float* Q, const float* K, float* S,
                      int64_t seq, int32_t heads, int32_t hd, float scale) {
    if (!onednn_enabled()) return false;
    DnnlEngine* ec = get_dnnl_engine(q);
    if (!ec->ok) return false;
    try {
        using dt = dnnl::memory::data_type;
        const int64_t dim = static_cast<int64_t>(heads) * hd;
        // explicit strides: element (h, t, d) at t*dim + h*hd + d
        dnnl::memory::desc md_a({heads, seq, hd}, dt::f32, {hd, dim, 1});             // [b, M, K]
        // weights are logical [b, K, N] = [heads, hd, seq]: (h, d, j) = K[j*dim + h*hd + d]
        dnnl::memory::desc md_w({heads, hd, seq}, dt::f32, {hd, 1, dim});
        dnnl::memory::desc md_c({heads, seq, seq}, dt::f32, {seq * seq, seq, 1});     // [b, M, N]
        dnnl::matmul::primitive_desc pd(ec->eng, md_a, md_w, md_c);
        auto m_a = dnnl::sycl_interop::make_memory(pd.src_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(Q));
        auto m_w = dnnl::sycl_interop::make_memory(pd.weights_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(K));
        auto m_c = dnnl::sycl_interop::make_memory(pd.dst_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, S);
        dnnl::stream strm = dnnl::sycl_interop::make_stream(ec->eng, q);
        dnnl::matmul prim(pd);
        prim.execute(strm, {{DNNL_ARG_SRC, m_a}, {DNNL_ARG_WEIGHTS, m_w}, {DNNL_ARG_DST, m_c}});
        q.single_task([=]() {});
        return true;
    } catch (const std::exception& e) {
        if (verbose_enabled()) std::fprintf(stderr, "dnnl attn_scores failed: %s\n", e.what());
        return false;
    }
}

bool dnnl_attn_pv(queue& q, const float* P, const float* V, float* O,
                  int64_t seq, int32_t heads, int32_t hd) {
    if (!onednn_enabled()) return false;
    DnnlEngine* ec = get_dnnl_engine(q);
    if (!ec->ok) return false;
    try {
        using dt = dnnl::memory::data_type;
        const int64_t dim = static_cast<int64_t>(heads) * hd;
        dnnl::memory::desc md_a({heads, seq, seq}, dt::f32, {seq * seq, seq, 1});
        dnnl::memory::desc md_w({heads, seq, hd}, dt::f32, {hd, dim, 1});  // B [b, K, N] = V
        dnnl::memory::desc md_c({heads, seq, hd}, dt::f32, {hd, dim, 1});  // O written as [seq, dim]
        dnnl::matmul::primitive_desc pd(ec->eng, md_a, md_w, md_c);
        auto m_a = dnnl::sycl_interop::make_memory(pd.src_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(P));
        auto m_w = dnnl::sycl_interop::make_memory(pd.weights_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, const_cast<float*>(V));
        auto m_c = dnnl::sycl_interop::make_memory(pd.dst_desc(), ec->eng, dnnl::sycl_interop::memory_kind::usm, O);
        dnnl::stream strm = dnnl::sycl_interop::make_stream(ec->eng, q);
        dnnl::matmul prim(pd);
        prim.execute(strm, {{DNNL_ARG_SRC, m_a}, {DNNL_ARG_WEIGHTS, m_w}, {DNNL_ARG_DST, m_c}});
        q.single_task([=]() {});
        return true;
    } catch (const std::exception& e) {
        if (verbose_enabled()) std::fprintf(stderr, "dnnl attn_pv failed: %s\n", e.what());
        return false;
    }
}

#else  // !XPU_AV_VD_DNNL: oneDNN not compiled in (host build) — always fall back.
struct DnnlEngine {
    bool ok = false;
};
inline bool dnnl_gemm_nt(queue&, const float*, const float*, const float*, float*,
                         int64_t, int32_t, int32_t) { return false; }
inline bool dnnl_attn_scores(queue&, const float*, const float*, float*,
                             int64_t, int32_t, int32_t, float) { return false; }
inline bool dnnl_attn_pv(queue&, const float*, const float*, float*,
                         int64_t, int32_t, int32_t) { return false; }
#endif  // XPU_AV_VD_DNNL

// C[M,N] = A[M,K] @ W^T[N,K] (+bias[N]) — device only; oneDNN or tiled kernel.
void gemm_nt(queue& q, const float* A, const float* W, const float* bias, float* C,
             int64_t M, int32_t K, int32_t N) {
    if (M <= 0 || N <= 0) return;
    if (!dnnl_gemm_nt(q, A, W, bias, C, M, K, N))
        kernels::launch_gemm(q, A, W, bias, C, M, K, N);
}

// ===========================================================================
// Phase 28 (item 102): BF16 fast-path adapter for the ViT3D decoder linear
// GEMMs via xpu-vae-perf-opt (oneDNN bf16 matmul, f32 accumulation).
//
// The decoder is f32 end-to-end.  The perf-opt linear API takes bf16 device
// buffers, so the adapter converts the activation (f32 -> bf16), calls the
// fast path, and converts back (bf16 -> f32).  The weight is converted once
// per call into the caller-provided scratch (or the weight itself is kept in
// a bf16 copy staged in the decoder's weight arena by stage_bf16()).
//
// All three buffers are device USM pointers; conversions are chunked kernels
// from the perf-opt module (<= 98,304 work-items per launch).  Every call
// falls back to the f32 gemm_nt() if the fast path returns false (queue not
// in-order, workspace too small, pointer not device-USM, oneDNN rejects).
// ===========================================================================
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
namespace vpo = xpu_vae_perf_opt;

// Per-call scratch for the BF16 linear bridge: [bf16 activation | bf16 weight |
// bf16 output | oneDNN scratchpad].  Never smaller than the perf-opt
// linear_workspace_bytes() requirement; the module validates it again.
struct Bf16LinearScratch {
    void* base = nullptr;
    size_t bytes = 0;
    static size_t plan_bytes(int32_t M, int32_t K, int32_t N) {
        size_t a = align_up(static_cast<size_t>(M) * K * 2, 256);
        size_t w = align_up(static_cast<size_t>(N) * K * 2, 256);
        size_t o = align_up(static_cast<size_t>(M) * N * 2, 256);
        size_t ws = align_up(vpo::VaePerfOptXpu::linear_workspace_bytes(M, K, N), 256);
        return a + w + o + ws + 256;
    }
};

// f32 [M,K] @ W^T ([N,K] f32) + bias -> f32 [M,N] via the BF16 fast path.
// Returns true when the fast path ran (and produced the result); false means
// the caller must use the f32 path (gemm_nt).  `err` is informational only.
inline bool gemm_nt_bf16_fastpath(vpo::VaePerfOptXpu& vpo_mgr, queue& q,
                                  const float* A, const float* W, const float* bias,
                                  float* C, int64_t M, int32_t K, int32_t N,
                                  void* scratch, size_t scratch_bytes,
                                  std::string* err) {
    if (!vpo_mgr.fast_path_enabled()) return false;
    if (M <= 0 || K <= 0 || N <= 0 || M > INT32_MAX) return false;
    if (scratch_bytes < Bf16LinearScratch::plan_bytes(static_cast<int32_t>(M), K, N))
        return false;
    uint8_t* b = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* {
        off = align_up(off, 256);
        void* p = b + off;
        off += n;
        return p;
    };
    __hip_bfloat16* a_bf = static_cast<__hip_bfloat16*>(
        take(static_cast<size_t>(M) * K * sizeof(__hip_bfloat16)));
    __hip_bfloat16* w_bf = static_cast<__hip_bfloat16*>(
        take(static_cast<size_t>(N) * K * sizeof(__hip_bfloat16)));
    __hip_bfloat16* o_bf = static_cast<__hip_bfloat16*>(
        take(static_cast<size_t>(M) * N * sizeof(__hip_bfloat16)));
    size_t ws_off = align_up(off, 256);
    void* ws = b + ws_off;
    size_t ws_bytes = scratch_bytes > ws_off ? scratch_bytes - ws_off : 0;

    if (!vpo_mgr.f32_to_bf16_dev(q, A, a_bf, M * K, err)) return false;
    if (!vpo_mgr.f32_to_bf16_dev(q, W, w_bf, static_cast<int64_t>(N) * K, err)) return false;
    __hip_bfloat16* b_bf = nullptr;
    if (bias) {
        // bias is a tiny [N] buffer; stage it in the scratch tail (bf16).
        b_bf = static_cast<__hip_bfloat16*>(
            take(static_cast<size_t>(N) * sizeof(__hip_bfloat16)));
        // Recompute ws after this allocation: the module needs ws after b_bf.
        size_t ws2_off = align_up(off, 256);
        ws = b + ws2_off;
        ws_bytes = scratch_bytes > ws2_off ? scratch_bytes - ws2_off : 0;
        if (!vpo_mgr.f32_to_bf16_dev(q, bias, b_bf, N, err)) return false;
    }
    if (!vpo_mgr.linear_bf16(q, a_bf, static_cast<int32_t>(M), K, w_bf, N, b_bf,
                             o_bf, err, ws, ws_bytes))
        return false;
    if (!vpo_mgr.bf16_to_f32_dev(q, o_bf, C, M * N, err)) return false;
    return true;
}

// Cached-weight variant: the weight [N,K] and bias [N] are already bf16
// (converted once at fastpath_prepare time).  Only the activation and the
// output are converted per call; this removes the per-call weight conversion
// that dominates the bridge cost at small/medium M (see XPU_PORT_PHASE28.md).
//   scratch layout: [bf16 activation M*K | bf16 output M*N | scratchpad]
// Returns false when the fast path cannot run (caller falls back to f32).
inline bool gemm_nt_bf16_cached(vpo::VaePerfOptXpu& vpo_mgr, queue& q,
                                const float* A, const __hip_bfloat16* W_bf,
                                const __hip_bfloat16* b_bf,
                                float* C, int64_t M, int32_t K, int32_t N,
                                void* scratch, size_t scratch_bytes,
                                std::string* err) {
    if (!vpo_mgr.fast_path_enabled()) return false;
    if (M <= 0 || K <= 0 || N <= 0 || M > INT32_MAX) return false;
    if (!W_bf) return false;
    const size_t need = align_up(static_cast<size_t>(M) * K * 2, 256) +
                        align_up(static_cast<size_t>(M) * N * 2, 256) +
                        align_up(vpo::VaePerfOptXpu::linear_workspace_bytes(
                                     static_cast<int32_t>(M), K, N), 256) + 256;
    if (scratch_bytes < need) return false;
    uint8_t* b = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* {
        off = align_up(off, 256);
        void* p = b + off;
        off += n;
        return p;
    };
    __hip_bfloat16* a_bf = static_cast<__hip_bfloat16*>(
        take(static_cast<size_t>(M) * K * sizeof(__hip_bfloat16)));
    __hip_bfloat16* o_bf = static_cast<__hip_bfloat16*>(
        take(static_cast<size_t>(M) * N * sizeof(__hip_bfloat16)));
    size_t ws_off = align_up(off, 256);
    void* ws = b + ws_off;
    size_t ws_bytes = scratch_bytes > ws_off ? scratch_bytes - ws_off : 0;
    if (!vpo_mgr.f32_to_bf16_dev(q, A, a_bf, M * K, err)) return false;
    if (!vpo_mgr.linear_bf16(q, a_bf, static_cast<int32_t>(M), K, W_bf, N, b_bf,
                             o_bf, err, ws, ws_bytes))
        return false;
    if (!vpo_mgr.bf16_to_f32_dev(q, o_bf, C, M * N, err)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Phase 29 (item 103): audio VAE fast-path adapter (conv1d / conv_transpose1d /
// AttnProjection linear / RVQ).  The audio VAE is f32 end-to-end; the perf-opt
// API takes bf16 device buffers, so each call converts the activation (f32 ->
// bf16), runs the primitive, and converts back.  Weights are converted per
// call from f32 into the caller-provided scratch (no persistent bf16 weight
// cache for audio: the tensors are small compared to the video decoder).
// Any failure (no oneDNN, workspace too small, bad shape, non-device pointer,
// non-in-order queue) returns false and the caller keeps its scalar kernel.
// ---------------------------------------------------------------------------
struct Bf16AudioScratch {
    // [bf16 activation | bf16 weight | bf16 bias | bf16 output | oneDNN scratch]
    static size_t conv1d_plan(int32_t N, int32_t C, int32_t L, int32_t Cout, int32_t Kw) {
        const size_t a = align_up(static_cast<size_t>(N) * C * L * 2, 256);
        const size_t w = align_up(static_cast<size_t>(Cout) * C * Kw * 2, 256);
        const size_t b = align_up(static_cast<size_t>(Cout) * 2, 256);
        const size_t o = align_up(static_cast<size_t>(N) * Cout * (L - Kw + 1) * 2, 256);
        const size_t ws = align_up(vpo::VaePerfOptXpu::conv1d_workspace_bytes(N, C, L, Cout, Kw), 256);
        return a + w + b + o + ws + 512;
    }
    static size_t convT1d_plan(int32_t N, int32_t C, int32_t L, int32_t Cout, int32_t Kw,
                               int32_t stride = 2) {
        const size_t oL = static_cast<size_t>(stride) * (L - 1) + Kw;
        const size_t a = align_up(static_cast<size_t>(N) * C * L * 2, 256);
        const size_t w = align_up(static_cast<size_t>(C) * Cout * Kw * 2, 256);
        const size_t b = align_up(static_cast<size_t>(Cout) * 2, 256);
        const size_t o = align_up(static_cast<size_t>(N) * Cout * oL * 2, 256);
        const size_t ws = align_up(vpo::VaePerfOptXpu::conv_transpose1d_workspace_bytes(N, C, L, Cout, Kw), 256);
        return a + w + b + o + ws + 512;
    }
    static size_t linear_plan(int32_t M, int32_t K, int32_t N) {
        const size_t a = align_up(static_cast<size_t>(M) * K * 2, 256);
        const size_t w = align_up(static_cast<size_t>(N) * K * 2, 256);
        const size_t b = align_up(static_cast<size_t>(N) * 2, 256);
        const size_t o = align_up(static_cast<size_t>(M) * N * 2, 256);
        const size_t ws = align_up(vpo::VaePerfOptXpu::linear_workspace_bytes(M, K, N), 256);
        return a + w + b + o + ws + 512;
    }
    static size_t attnp_plan(int32_t B, int32_t D, int32_t C, int32_t Ta) {
        const size_t a = align_up(static_cast<size_t>(B) * D * Ta * 2, 256);
        const size_t w = align_up(static_cast<size_t>(C) * D * 2, 256);
        const size_t b = align_up(static_cast<size_t>(C) * 2, 256);
        const size_t o = align_up(static_cast<size_t>(B) * C * Ta * 2, 256);
        const size_t ws = align_up(vpo::VaePerfOptXpu::linear_workspace_bytes(Ta, D, C), 256);
        return a + w + b + o + ws + 512;
    }
    static size_t rvq_plan(int32_t B, int32_t latent_dim, int32_t Ta, int32_t nq, int32_t cs, int32_t cd) {
        (void)cs; (void)cd;
        const size_t a = align_up(static_cast<size_t>(B) * latent_dim * Ta * 2, 256);
        const size_t cb = align_up(static_cast<size_t>(nq) * cs * cd * 2, 256);
        const size_t o = a;
        return a + cb + o + 1024;
    }
};

// f32 conv1d [N,C,L] -> [N,Cout,L-Kw+1] via bf16 oneDNN conv1d (stride 1, pad 0,
// dilation 1 only; anything else returns false so the scalar kernel runs).
inline bool conv1d_bf16_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                               const float* in, const float* w, const float* b,
                               float* out, int32_t N, int32_t C, int32_t Cout,
                               int32_t L, int32_t kw, int32_t stride, int32_t pad,
                               int32_t dilation, void* scratch, size_t scratch_bytes,
                               std::string* err) {
    if (!mgr.fast_path_enabled() || !mgr.config().use_xmx_conv1d) return false;
    if (stride != 1 || pad != 0 || dilation != 1 || L - kw + 1 <= 0) return false;
    const int32_t oL = L - kw + 1;
    const size_t need = Bf16AudioScratch::conv1d_plan(N, C, L, Cout, kw);
    if (scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * C * L * 2));
    __hip_bfloat16* wb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(Cout) * C * kw * 2));
    __hip_bfloat16* bb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(Cout) * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * Cout * oL * 2));
    off = align_up(off, 256);
    void* ws = base + off;
    const size_t ws_bytes = scratch_bytes > off ? scratch_bytes - off : 0;
    if (!mgr.f32_to_bf16_dev(q, in, a, static_cast<int64_t>(N) * C * L, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, w, wb, static_cast<int64_t>(Cout) * C * kw, err)) return false;
    if (b && !mgr.f32_to_bf16_dev(q, b, bb, Cout, err)) return false;
    int32_t oL2 = 0;
    if (!mgr.conv1d_bf16(q, a, N, C, L, wb, Cout, kw, b ? bb : nullptr, o, oL2, err, ws, ws_bytes))
        return false;
    if (oL2 != oL) return false;
    if (!mgr.bf16_to_f32_dev(q, o, out, static_cast<int64_t>(N) * Cout * oL, err)) return false;
    return true;
}

// f32 conv_transpose1d [N,C,L] -> [N,Cout,oL] (stride S; oL = S(L-1)+Kw-2*pad).
// The perf-opt primitive is stride S / pad 0 (output length S(L-1)+Kw); for a
// padded ConvTranspose1d (BigVGAN upsample: pad = (k - stride)/2) the primitive
// runs into a temp bf16 buffer and only the valid slice [pad, oL+pad) is
// converted to f32 and stored per channel (output rows are [Cout, oL_full]).
// Phase 37: stride-general (BigVGAN's first two stages are stride 5).
inline bool convt1d_bf16_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                                const float* in, const float* w, const float* b,
                                float* out, int32_t N, int32_t C, int32_t Cout,
                                int32_t L, int32_t kw, int32_t stride, int32_t pad,
                                void* scratch, size_t scratch_bytes, std::string* err) {
    if (!mgr.fast_path_enabled() || !mgr.config().use_xmx_conv1d) return false;
    if (stride != 2 && stride != 5) return false;
    const int32_t oFull = stride * (L - 1) + kw;
    const int32_t oL = oFull - 2 * pad;
    if (oL <= 0) return false;
    const size_t need = Bf16AudioScratch::convT1d_plan(N, C, L, Cout, kw, stride) +
                        static_cast<size_t>(N) * Cout * oFull * sizeof(float) + 2048;
    if (scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * C * L * 2));
    // perf-opt conv_transpose1d weight layout is [C, Cout, Kw] (torch ConvTranspose1d).
    __hip_bfloat16* wb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(C) * Cout * kw * 2));
    __hip_bfloat16* bb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(Cout) * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * Cout * oFull * 2));
    off = align_up(off, 256);
    void* ws = base + off;
    const size_t ws_bytes = scratch_bytes > off ? scratch_bytes - off : 0;
    if (!mgr.f32_to_bf16_dev(q, in, a, static_cast<int64_t>(N) * C * L, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, w, wb, static_cast<int64_t>(C) * Cout * kw, err)) return false;
    if (b && !mgr.f32_to_bf16_dev(q, b, bb, Cout, err)) return false;
    // phase 29 BUG FIX (found by smoke_audio_op_check): the perf-opt convT1d
    // puts the bias only on the k=0 positions (i*2), not on every output
    // position (its oneDNN bias memory rides the k=0 tap; phase 23's smoke used
    // a reference that encoded this convention).  The scalar kernel adds the
    // bias to every output element, so we call the primitive with bias=nullptr
    // and add the f32 bias ourselves on the converted output.
    int32_t oL2 = 0;
    if (!mgr.conv_transpose1d_bf16(q, a, N, C, L, wb, Cout, kw, nullptr, o, oL2, err,
                                   ws, ws_bytes, stride))
        return false;
    if (oL2 != oFull) return false;
    if (pad == 0) {
        if (!mgr.bf16_to_f32_dev(q, o, out, static_cast<int64_t>(N) * Cout * oFull, err)) return false;
        if (b) {
            const int64_t n_out = static_cast<int64_t>(N) * Cout * oFull;
            kernels::for_each_1d(q, n_out, [=](int64_t g, int64_t) {
                out[g] += b[static_cast<size_t>(g / oFull) % Cout];
            });
        }
        return true;
    }
    // padded: convert the full bf16 output into a float temp (tail of scratch),
    // then compact the valid slice [pad, pad+oL) per (n,c) row into out [N,Cout,oL].
    float* tmp = reinterpret_cast<float*>(base + off);
    const int64_t oFullNum = static_cast<int64_t>(N) * Cout * oFull;
    if (scratch_bytes < off + static_cast<size_t>(oFullNum) * sizeof(float)) return false;
    if (!mgr.bf16_to_f32_dev(q, o, tmp, oFullNum, err)) return false;
    const int64_t rows = static_cast<int64_t>(N) * Cout;
    kernels::for_each_1d(q, rows * oL, [=](int64_t g, int64_t) {
        const int64_t r = g / oL;
        const int64_t i = g - r * oL;
        out[r * oL + i] = tmp[r * oFull + i + pad];
        if (b) out[r * oL + i] += b[static_cast<size_t>(r) % Cout];
    });
    return true;
}

// f32 linear: out[M,N] = in[M,K] @ W[N,K]^T + bias[N].
inline bool linear_bf16_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                               const float* in, const float* w, const float* b,
                               float* out, int64_t M, int32_t K, int32_t N,
                               void* scratch, size_t scratch_bytes, std::string* err) {
    if (!mgr.fast_path_enabled() || !mgr.config().use_xmx_linear) return false;
    if (M <= 0 || M > INT32_MAX) return false;
    const size_t need = Bf16AudioScratch::linear_plan(static_cast<int32_t>(M), K, N);
    if (scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(M) * K * 2));
    __hip_bfloat16* wb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * K * 2));
    __hip_bfloat16* bb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(M) * N * 2));
    off = align_up(off, 256);
    void* ws = base + off;
    const size_t ws_bytes = scratch_bytes > off ? scratch_bytes - off : 0;
    if (!mgr.f32_to_bf16_dev(q, in, a, M * K, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, w, wb, static_cast<int64_t>(N) * K, err)) return false;
    if (b && !mgr.f32_to_bf16_dev(q, b, bb, N, err)) return false;
    if (!mgr.linear_bf16(q, a, static_cast<int32_t>(M), K, wb, N, b ? bb : nullptr, o, err, ws, ws_bytes))
        return false;
    if (!mgr.bf16_to_f32_dev(q, o, out, M * N, err)) return false;
    return true;
}

// f32 AttNProjection: y[b,c,t] = sum_d x[b,d,t] * W[c,d] + bias[c].
inline bool attnp_bf16_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                              const float* x, const float* w, const float* b, float* y,
                              int32_t B, int32_t D, int32_t C, int32_t Ta,
                              void* scratch, size_t scratch_bytes, std::string* err) {
    if (!mgr.fast_path_enabled() || !mgr.config().use_xmx_linear) return false;
    const size_t need = Bf16AudioScratch::attnp_plan(B, D, C, Ta);
    if (scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * D * Ta * 2));
    __hip_bfloat16* wb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(C) * D * 2));
    __hip_bfloat16* bb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(C) * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * C * Ta * 2));
    off = align_up(off, 256);
    void* ws = base + off;
    const size_t ws_bytes = scratch_bytes > off ? scratch_bytes - off : 0;
    if (!mgr.f32_to_bf16_dev(q, x, a, static_cast<int64_t>(B) * D * Ta, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, w, wb, static_cast<int64_t>(C) * D, err)) return false;
    if (b && !mgr.f32_to_bf16_dev(q, b, bb, C, err)) return false;
    if (!mgr.attn_projection_bf16(q, a, B, D, C, Ta, wb, b ? bb : nullptr, o, err, ws, ws_bytes))
        return false;
    if (!mgr.bf16_to_f32_dev(q, o, y, static_cast<int64_t>(B) * C * Ta, err)) return false;
    return true;
}

// f32 RVQ quantize: codes [B,nq,Ta] int32 + dequantized quant_out [B,latent_dim,Ta] f32.
inline bool rvq_bf16_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                            const float* quant_in, const float* codebook, int32_t* codes,
                            float* quant_out, int32_t B, int32_t latent_dim, int32_t Ta,
                            int32_t nq, int32_t cs, int32_t cd,
                            void* scratch, size_t scratch_bytes, std::string* err) {
    if (!mgr.fast_path_enabled()) return false;
    if (latent_dim % nq != 0 || latent_dim / nq != cd) return false;
    const size_t need = Bf16AudioScratch::rvq_plan(B, latent_dim, Ta, nq, cs, cd);
    if (scratch_bytes < need) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * latent_dim * Ta * 2));
    __hip_bfloat16* cb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(nq) * cs * cd * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * latent_dim * Ta * 2));
    if (!mgr.f32_to_bf16_dev(q, quant_in, a, static_cast<int64_t>(B) * latent_dim * Ta, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, codebook, cb, static_cast<int64_t>(nq) * cs * cd, err)) return false;
    if (!mgr.rvq_quantize_bf16(q, a, cb, codes, o, B, latent_dim, Ta, nq, cs, cd, err)) return false;
    if (!mgr.bf16_to_f32_dev(q, o, quant_out, static_cast<int64_t>(B) * latent_dim * Ta, err)) return false;
    return true;
}
#endif  // XPU_AV_VD_USE_VAE_FASTPATH

// ===========================================================================
// Audio VAE
// ===========================================================================
// Named device tensors of the BigVGAN decoder.
struct AudioTables {
    WeightTable w;  // every tensor lives here, names listed below
    // names (all f32 unless said)
    //   lat_mean [C], lat_std [C]
    //   dec_in_proj.w [D, C, 1], dec_in_proj.b [D]
    //   conv_pre.w [U, D, 7], conv_pre.b [U]
    //   ups.{i}.w [ch_in, ch_out, k]
    //   rb.{i}.{j}.c1w [ch,ch,kd], c1b [ch], c2w [ch,ch,kd], c2b [ch]
    //   rb.{i}.{j}.a{k}.alpha [ch], a{k}.beta [ch], a{k}.up [12], a{k}.down [12]
    //   post.alpha [ch], post.beta [ch], post.up [12], post.down [12]
    //   conv_post.w [1, ch, 7]
    struct RB {
        const float *c1w[3] = {}, *c1b[3] = {}, *c2w[3] = {}, *c2b[3] = {};
        const float *alpha[3] = {}, *beta[3] = {}, *up[3] = {}, *down[3] = {};
        const float *alpha2[3] = {}, *beta2[3] = {}, *up2[3] = {}, *down2[3] = {};
        int32_t k = 0, ch = 0, dilation[3] = {1, 3, 5};
    };
    struct Up { const float* w = nullptr; const float* b = nullptr; int32_t in_ch = 0, out_ch = 0, k = 0, stride = 0, padding = 0; };
    std::vector<Up> ups;
    std::vector<std::vector<RB>> rb;  // [stage][kernel]
    const float *lat_mean = nullptr, *lat_std = nullptr;
    const float *dec_in_w = nullptr, *dec_in_b = nullptr;
    const float *conv_pre_w = nullptr, *conv_pre_b = nullptr;
    const float *conv_post_w = nullptr;
    const float *post_alpha = nullptr, *post_beta = nullptr, *post_up = nullptr, *post_down = nullptr;
    int32_t post_ch = 0;
};

// Audio decode plan (data-driven): validate the config and compute exact weight bytes.
bool audio_setup_weight_plan(const SafetensorsView& st, const AudioVaeConfig& cfg,
                             WeightTable& wt, AudioTables& at, std::string* err) {
    wt.reset();
    at = AudioTables{};
    wt.set_arena(nullptr, 0);
    // We stage the host copies first, then allocate exactly (callers pass their arena after).
    auto load = [&](const std::string& key, const std::string& name) -> bool {
        return wt.load_host(st, key, name, err);
    };
    if (!load("latents_mean", "lat_mean") || !load("latents_std", "lat_std")) return false;
    if (!load("dec_in_proj.weight", "dec_in.w") || !load("dec_in_proj.bias", "dec_in.b")) return false;
    if (!load("decoder.conv_pre.weight", "conv_pre.w") || !load("decoder.conv_pre.bias", "conv_pre.b")) return false;
    if (!load("decoder.conv_post.weight", "conv_post.w")) return false;
    at.ups.resize(static_cast<size_t>(cfg.num_upsamples));
    at.rb.resize(static_cast<size_t>(cfg.num_upsamples));
    for (int32_t i = 0; i < cfg.num_upsamples; ++i) {
        const std::string upk = "decoder.ups." + std::to_string(i) + ".0";
        if (!load(upk + ".weight", "ups." + std::to_string(i) + ".w")) return false;
        if (!load(upk + ".bias", "ups." + std::to_string(i) + ".b")) return false;
        at.rb[static_cast<size_t>(i)].resize(static_cast<size_t>(cfg.num_kernels));
        for (int32_t j = 0; j < cfg.num_kernels; ++j) {
            const int32_t idx = i * cfg.num_kernels + j;
            const std::string p = "decoder.resblocks." + std::to_string(idx);
            const std::string n = "rb." + std::to_string(i) + "." + std::to_string(j);
            // convs1/convs2 hold one conv per dilation k (different weights/bias)
            for (int32_t k = 0; k < 3; ++k) {
                const std::string c1 = p + ".convs1." + std::to_string(k);
                const std::string c2 = p + ".convs2." + std::to_string(k);
                const std::string cn = n + ".d" + std::to_string(k);
                if (!load(c1 + ".weight", cn + ".c1w")) return false;
                if (!load(c1 + ".bias", cn + ".c1b")) return false;
                if (!load(c2 + ".weight", cn + ".c2w")) return false;
                if (!load(c2 + ".bias", cn + ".c2b")) return false;
            }
            for (int32_t k = 0; k < 3; ++k) {
                // AMPBlock1: acts1 = activations[::2] (before convs1), acts2 = activations[1::2]
                // (before convs2).  Both are loaded per dilation k.
                const std::string ap = p + ".activations." + std::to_string(2 * k);
                const std::string an = n + ".a" + std::to_string(k);
                if (!load(ap + ".act.alpha", an + ".alpha")) return false;
                if (!load(ap + ".act.beta", an + ".beta")) return false;
                if (!load(ap + ".upsample.filter", an + ".up")) return false;
                if (!load(ap + ".downsample.lowpass.filter", an + ".down")) return false;
                const std::string bp = p + ".activations." + std::to_string(2 * k + 1);
                const std::string bn = n + ".b" + std::to_string(k);
                if (!load(bp + ".act.alpha", bn + ".alpha")) return false;
                if (!load(bp + ".act.beta", bn + ".beta")) return false;
                if (!load(bp + ".upsample.filter", bn + ".up")) return false;
                if (!load(bp + ".downsample.lowpass.filter", bn + ".down")) return false;
            }
        }
    }
    {
        const std::string p = "decoder.activation_post";
        if (!load(p + ".act.alpha", "post.alpha")) return false;
        if (!load(p + ".act.beta", "post.beta")) return false;
        if (!load(p + ".upsample.filter", "post.up")) return false;
        if (!load(p + ".downsample.lowpass.filter", "post.down")) return false;
    }
    // ---- audio VAE encoder (DAC encoder + AttnProjection) if the checkpoint has it ----
    // Encoder tensors: encoder.block.{0..5}.block.{0..3}.* plus pre_block.* and mean_proj.*
    // (see DESIGN + vendor comfy/ldm/minimax/audio_vae.py).  Absent -> encode() fails later.
    bool has_enc = st.has("encoder.block.0.weight") && st.has("pre_block.attn.qkv.weight");
    if (has_enc) {
        if (!load("encoder.block.0.weight", "enc.conv_in.w") || !load("encoder.block.0.bias", "enc.conv_in.b")) return false;
        // EncoderBlock i (i=0..4) has stride [2,4,4,5,5]: block.N.block.{0..2} residual
        // units + Snake1d + Conv1d (kernel=2*stride). Block index in the checkpoint:
        //   encoder.block.{1 + i}.block.{0..3}
        // ResidualUnit j: block = [Snake1d, Conv1d k=7 dil=d, Snake1d, Conv1d k=1]
        //   -> .block.{j}.block.{0..3}
        for (int32_t ib = 0; ib < 5; ++ib) {
            const std::string base = "encoder.block." + std::to_string(1 + ib) + ".block.";
            const std::string n = "enc.b" + std::to_string(ib);
            // 3 residual units (j=0..2)
            for (int32_t j = 0; j < 3; ++j) {
                const std::string rp = base + std::to_string(j) + ".block.";
                const std::string rn = n + ".ru" + std::to_string(j);
                if (!load(rp + "0.alpha", rn + ".alpha0")) return false;
                if (!load(rp + "1.weight", rn + ".w1") || !load(rp + "1.bias", rn + ".b1")) return false;
                if (!load(rp + "2.alpha", rn + ".alpha1")) return false;
                if (!load(rp + "3.weight", rn + ".w2")) return false;
                if (!load(rp + "3.bias", rn + ".b2")) return false;
            }
            // block-level Snake1d + Conv1d (stride)
            if (!load(base + "3.alpha", n + ".alpha_out")) return false;
            if (!load(base + "4.weight", n + ".w_out") || !load(base + "4.bias", n + ".b_out")) return false;
        }
        if (!load("encoder.block.6.alpha", "enc.final_alpha")) return false;
        if (!load("encoder.block.7.weight", "enc.final_w") || !load("encoder.block.7.bias", "enc.final_b")) return false;
        // pre_block (AttnProjection): norm1/norm3 [2048], attn.qkv [6144,2048] + q_bias/v_bias,
        // attn.proj [32,32], proj [32,2048], norm2 [32], mlp.norm [32], w0/w1 [64,32], w2 [32,64]
        if (!load("pre_block.norm1.weight", "enc.n1w") || !load("pre_block.norm1.bias", "enc.n1b")) return false;
        if (!load("pre_block.norm3.weight", "enc.n3w") || !load("pre_block.norm3.bias", "enc.n3b")) return false;
        if (!load("pre_block.attn.qkv.weight", "enc.qkv_w")) return false;
        if (!load("pre_block.attn.q_bias", "enc.q_bias")) return false;
        if (!load("pre_block.attn.v_bias", "enc.v_bias")) return false;
        if (!load("pre_block.attn.proj.weight", "enc.ap_w") || !load("pre_block.attn.proj.bias", "enc.ap_b")) return false;
        if (!load("pre_block.proj.weight", "enc.proj_w") || !load("pre_block.proj.bias", "enc.proj_b")) return false;
        if (!load("pre_block.norm2.weight", "enc.n2w") || !load("pre_block.norm2.bias", "enc.n2b")) return false;
        if (!load("pre_block.mlp.norm.weight", "enc.mnw") || !load("pre_block.mlp.norm.bias", "enc.mnb")) return false;
        if (!load("pre_block.mlp.w0.weight", "enc.w0")) return false;
        if (!load("pre_block.mlp.w0.bias", "enc.b0")) return false;
        if (!load("pre_block.mlp.w1.weight", "enc.w1")) return false;
        if (!load("pre_block.mlp.w1.bias", "enc.b1")) return false;
        if (!load("pre_block.mlp.w2.weight", "enc.w2")) return false;
        if (!load("pre_block.mlp.w2.bias", "enc.b2")) return false;
        if (!load("mean_proj.weight", "enc.mp_w") || !load("mean_proj.bias", "enc.mp_b")) return false;
    }
    // exact bytes
    size_t total = 0;
    for (auto& kv : wt.host) total += align_up(std::max<size_t>(1, kv.second.size()) * sizeof(float), kWeightAlign);
    wt.bytes = total;
    // check shapes against the config
    if (wt.host["dec_in.w"].size() != static_cast<size_t>(cfg.latent_dim) * cfg.latent_channels * cfg.dec_in_proj_kernel)
        return fail(err, "dec_in_proj shape mismatch");
    if (wt.host["conv_pre.w"].size() != static_cast<size_t>(cfg.upsample_initial_ch) * cfg.latent_dim * 7)
        return fail(err, "conv_pre shape mismatch");
    (void)at;
    return true;
}

// Lay the planned tensors out in the arena (device base must be set) and resolve the
// named pointers into `at`.  Called after set_arena(base, bytes).
// Resolve the encoder pointers (if the encoder plan is present).
bool audio_resolve_enc(const WeightTable& wt, AudioEnc& enc, std::string* err) {
    auto get = [&](const std::string& n) -> const float* {
        const float* p = wt.get(n);
        if (!p) fail(err, "audio encoder pointer missing: " + n);
        return p;
    };
    enc.ok = false;
    if (!wt.has("enc.conv_in.w")) return true;  // decoder-only checkpoint: encode() unavailable
    enc.conv_in_w = get("enc.conv_in.w");
    enc.conv_in_b = get("enc.conv_in.b");
    enc.blocks.resize(5);
    int32_t c_in = 64;  // encoder_dim
    static const int32_t kStrides[5] = {2, 4, 4, 5, 5};
    for (int32_t ib = 0; ib < 5; ++ib) {
        AudioEncBlock& b = enc.blocks[static_cast<size_t>(ib)];
        const std::string n = "enc.b" + std::to_string(ib);
        b.c_in = c_in;
        b.c_out = c_in * 2;
        b.stride = kStrides[ib];
        for (int32_t j = 0; j < 3; ++j) {
            const std::string rn = n + ".ru" + std::to_string(j);
            b.ru[j].alpha0 = get(rn + ".alpha0");
            b.ru[j].w1 = get(rn + ".w1"); b.ru[j].b1 = get(rn + ".b1");
            b.ru[j].alpha1 = get(rn + ".alpha1");
            b.ru[j].w2 = get(rn + ".w2");
            b.ru[j].b2 = get(rn + ".b2");
            b.ru[j].dilation = (j == 0) ? 1 : (j == 1) ? 3 : 9;
        }
        b.alpha_out = get(n + ".alpha_out");
        b.w_out = get(n + ".w_out"); b.b_out = get(n + ".b_out");
        c_in = b.c_out;
    }
    enc.final_alpha = get("enc.final_alpha");
    enc.final_w = get("enc.final_w"); enc.final_b = get("enc.final_b");
    enc.n1w = get("enc.n1w"); enc.n1b = get("enc.n1b");
    enc.n3w = get("enc.n3w"); enc.n3b = get("enc.n3b");
    enc.qkv_w = get("enc.qkv_w"); enc.q_bias = get("enc.q_bias"); enc.v_bias = get("enc.v_bias");
    enc.attn_proj_w = get("enc.ap_w"); enc.attn_proj_b = get("enc.ap_b");
    enc.proj_w = get("enc.proj_w"); enc.proj_b = get("enc.proj_b");
    enc.n2w = get("enc.n2w"); enc.n2b = get("enc.n2b");
    enc.mlp_norm_w = get("enc.mnw"); enc.mlp_norm_b = get("enc.mnb");
    enc.w0 = get("enc.w0"); enc.b0 = get("enc.b0");
    enc.w1 = get("enc.w1"); enc.b1 = get("enc.b1");
    enc.w2 = get("enc.w2"); enc.b2 = get("enc.b2");
    enc.mean_proj_w = get("enc.mp_w"); enc.mean_proj_b = get("enc.mp_b");
    enc.ok = (err == nullptr || err->empty());
    return enc.ok;
}

bool audio_resolve(const WeightTable& wt, const AudioVaeConfig& cfg, AudioTables& at, std::string* err) {
    auto get = [&](const std::string& n) -> const float* {
        const float* p = wt.get(n);
        if (!p) { fail(err, "audio pointer missing: " + n); }
        return p;
    };
    at.lat_mean = get("lat_mean");
    at.lat_std = get("lat_std");
    at.dec_in_w = get("dec_in.w");
    at.dec_in_b = get("dec_in.b");
    at.conv_pre_w = get("conv_pre.w");
    at.conv_pre_b = get("conv_pre.b");
    at.conv_post_w = get("conv_post.w");
    at.post_alpha = get("post.alpha");
    at.post_beta = get("post.beta");
    at.post_up = get("post.up");
    at.post_down = get("post.down");
    at.post_ch = cfg.stage_channels.back();
    at.ups.resize(static_cast<size_t>(cfg.num_upsamples));
    at.rb.resize(static_cast<size_t>(cfg.num_upsamples));
    int32_t ch_in = cfg.upsample_initial_ch;
    for (int32_t i = 0; i < cfg.num_upsamples; ++i) {
        const std::string ui = "ups." + std::to_string(i);
        at.ups[static_cast<size_t>(i)].w = get(ui + ".w");
        at.ups[static_cast<size_t>(i)].b = get(ui + ".b");
        at.ups[static_cast<size_t>(i)].in_ch = ch_in;
        at.ups[static_cast<size_t>(i)].out_ch = cfg.stage_channels[static_cast<size_t>(i + 1)];
        at.ups[static_cast<size_t>(i)].k = cfg.upsample_kernel_sizes[static_cast<size_t>(i)];
        at.ups[static_cast<size_t>(i)].stride = cfg.upsample_rates[static_cast<size_t>(i)];
        at.ups[static_cast<size_t>(i)].padding = (at.ups[static_cast<size_t>(i)].k -
                                                   at.ups[static_cast<size_t>(i)].stride) / 2;
        ch_in = at.ups[static_cast<size_t>(i)].out_ch;
        at.rb[static_cast<size_t>(i)].resize(static_cast<size_t>(cfg.num_kernels));
        for (int32_t j = 0; j < cfg.num_kernels; ++j) {
            const std::string n = "rb." + std::to_string(i) + "." + std::to_string(j);
            AudioTables::RB& b = at.rb[static_cast<size_t>(i)][static_cast<size_t>(j)];
            for (int32_t k = 0; k < 3; ++k) {
                const std::string cn = n + ".d" + std::to_string(k);
                b.c1w[k] = get(cn + ".c1w"); b.c1b[k] = get(cn + ".c1b");
                b.c2w[k] = get(cn + ".c2w"); b.c2b[k] = get(cn + ".c2b");
            }
            b.k = cfg.resblock_kernel_sizes[static_cast<size_t>(j)];
            b.ch = ch_in;
            for (int32_t k = 0; k < 3; ++k) {
                const std::string an = n + ".a" + std::to_string(k);
                b.alpha[k] = get(an + ".alpha");
                b.beta[k] = get(an + ".beta");
                b.up[k] = get(an + ".up");
                b.down[k] = get(an + ".down");
                const std::string bn = n + ".b" + std::to_string(k);
                b.alpha2[k] = get(bn + ".alpha");
                b.beta2[k] = get(bn + ".beta");
                b.up2[k] = get(bn + ".up");
                b.down2[k] = get(bn + ".down");
                b.dilation[k] = cfg.resblock_dilations[static_cast<size_t>(j)][static_cast<size_t>(k)];
            }
        }
    }
    return err ? err->empty() : true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Audio VAE class implementation
// ---------------------------------------------------------------------------
struct AudioVaeXpu::Impl {
    AudioTables at;
    WeightTable wt;  // arena + host sources
    size_t weight_bytes = 0;
    size_t act_bytes = 0;   // activation arena bytes (after weights in caller buffer)
    uint8_t* act_base = nullptr;
    AudioEnc enc;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    // phase 29 (item 103): opt-in BF16 fast path state (see AudioVaeConfig::
    // use_vae_fastpath).  One VaePerfOptXpu manager + one device scratch arena
    // (shared by the conv1d/convT1d/linear/RVQ bridges; sized for the largest
    // audio op at the configured maxima).  null -> pure f32 scalar path.
    bool fastpath_ready = false;
    xpu_vae_perf_opt::VaePerfOptXpu vpo;
    void* fp_scratch = nullptr;
    size_t fp_scratch_bytes = 0;
    static constexpr size_t kAudioFpScratch = 64ull * 1024 * 1024;  // phase 37: stride-5 convT1d stage-0 at T=124 needs ~17.2 MiB (was 16 MiB -> fallback)
    bool fastpath_prepare(queue& q, const AudioVaeConfig& cfg, std::string* err);
#endif
};

#ifdef XPU_AV_VD_USE_VAE_FASTPATH
bool AudioVaeXpu::Impl::fastpath_prepare(queue& q, const AudioVaeConfig& cfg, std::string* err) {
    (void)cfg;
    if (fastpath_ready) return true;
    xpu_vae_perf_opt::VaePerfOptConfig vc;  // BF16 defaults; conv1d/convT1d/linear/rvq on
    if (!vpo.configure(vc, err)) return false;
    void* sc = sycl::malloc_device(kAudioFpScratch, q);
    if (!sc) return fail(err, "audio fastpath scratch malloc_device failed");
    fp_scratch = sc;
    fp_scratch_bytes = kAudioFpScratch;
    fastpath_ready = true;
    return true;
}
#endif

AudioVaeXpu::AudioVaeXpu() : state_(std::make_shared<Impl>()) {}
AudioVaeXpu::~AudioVaeXpu() = default;


namespace {
// device buffer sub-arena helper: bump allocator over a device byte range
struct Arena {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    size_t used = 0;
    Arena() = default;
    Arena(void* b, size_t n) : base(static_cast<uint8_t*>(b)), bytes(n) {}
    void* alloc(size_t n, size_t align = 256) {
        n = align_up(n, align);
        if (used + n > bytes) return nullptr;
        void* p = base + used;
        used += n;
        return p;
    }
    template <typename T> T* allocT(size_t count) { return static_cast<T*>(alloc(count * sizeof(T))); }
};
}  // namespace

bool AudioVaeXpu::probe(const std::string& path, std::string* err) {
    probed_ = false;
    cfg_ = AudioVaeConfig{};
    ckpt_path_ = path;
    SafetensorsView st;
    if (!st.open(path, err)) return false;
    if (!st.read_f32("latents_mean", cfg_.latents_mean) || !st.read_f32("latents_std", cfg_.latents_std))
        return fail(err, "missing latents_mean/std");
    if (cfg_.latents_mean.size() != cfg_.latents_std.size() || cfg_.latents_mean.empty())
        return fail(err, "latents_mean/std mismatch");
    cfg_.latent_channels = static_cast<int32_t>(cfg_.latents_mean.size());
    if (!st.has("dec_in_proj.weight") || !st.has("decoder.conv_pre.weight") ||
        !st.has("decoder.conv_post.weight") || !st.has("decoder.ups.0.0.weight") ||
        !st.has("decoder.resblocks.0.convs1.0.weight"))
        return fail(err, "missing audio VAE decoder tensors");
    const STensor& ein = st.at("dec_in_proj.weight");
    const STensor& epre = st.at("decoder.conv_pre.weight");
    if (ein.shape.size() != 3 || epre.shape.size() != 3) return fail(err, "bad conv weight rank");
    cfg_.latent_dim = static_cast<int32_t>(ein.shape[0]);
    cfg_.upsample_initial_ch = static_cast<int32_t>(epre.shape[0]);
    cfg_.dec_in_proj_kernel = static_cast<int32_t>(ein.shape[2]);

    static const int32_t kRates[7] = {5, 5, 2, 2, 2, 2, 2};
    cfg_.upsample_rates.clear();
    cfg_.upsample_kernel_sizes.clear();
    int32_t n_up = 0;
    for (int32_t i = 0; ; ++i) {
        const std::string p = "decoder.ups." + std::to_string(i) + ".0.weight";
        if (!st.has(p)) break;
        if (i >= 7) return fail(err, "too many upsample stages");
        const STensor& w = st.at(p);
        if (w.shape.size() != 3) return fail(err, "bad ups weight rank");
        cfg_.upsample_kernel_sizes.push_back(static_cast<int32_t>(w.shape[2]));
        cfg_.upsample_rates.push_back(kRates[i]);
        ++n_up;
    }
    if (n_up == 0) return fail(err, "no upsample stages");
    cfg_.num_upsamples = n_up;
    cfg_.hop_length = 1;
    for (int32_t r : cfg_.upsample_rates) cfg_.hop_length *= r;
    cfg_.sample_rate = 32000;

    int32_t rb = 0;
    while (st.has("decoder.resblocks." + std::to_string(rb) + ".convs1.0.weight")) ++rb;
    if (rb == 0 || rb % cfg_.num_upsamples != 0) return fail(err, "resblock/upsample mismatch");
    cfg_.num_kernels = rb / cfg_.num_upsamples;
    cfg_.resblock_kernel_sizes.clear();
    cfg_.resblock_dilations.clear();
    for (int32_t j = 0; j < cfg_.num_kernels; ++j) {
        // resblocks.{stage*num_kernels + j}: the kernel size is per AMPBlock1 (resblocks.{j}
        // of the first stage: j=0 -> kernel 3, j=1 -> 7, j=2 -> 11).
        const STensor& rw = st.at("decoder.resblocks." + std::to_string(j) + ".convs1.0.weight");
        cfg_.resblock_kernel_sizes.push_back(static_cast<int32_t>(rw.shape[2]));
        cfg_.resblock_dilations.push_back({1, 3, 5});
    }
    cfg_.stage_channels.clear();
    int32_t ch = cfg_.upsample_initial_ch;
    cfg_.stage_channels.push_back(ch);
    for (int32_t i = 0; i < cfg_.num_upsamples; ++i) {
        const STensor& w = st.at("decoder.ups." + std::to_string(i) + ".0.weight");
        ch = static_cast<int32_t>(w.shape[1]);
        cfg_.stage_channels.push_back(ch);
    }
    // Validate the weight plan (also loads host staging copies into Impl).
    if (env_int("P15_VERBOSE", 0))
        std::fprintf(stderr, "audio probe: resblock kernels %zu [%d %d %d]\n", cfg_.resblock_kernel_sizes.size(),
                     cfg_.resblock_kernel_sizes.size() > 0 ? cfg_.resblock_kernel_sizes[0] : -1,
                     cfg_.resblock_kernel_sizes.size() > 1 ? cfg_.resblock_kernel_sizes[1] : -1,
                     cfg_.resblock_kernel_sizes.size() > 2 ? cfg_.resblock_kernel_sizes[2] : -1);
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    if (!audio_setup_weight_plan(st, cfg_, im->wt, im->at, err)) return false;
    im->weight_bytes = im->wt.bytes;
    if (env_int("P15_VERBOSE", 0)) std::fprintf(stderr, "audio plan: %zu tensors, %zu bytes, enc=%d\n", im->wt.host.size(), im->wt.bytes, im->wt.has("enc.conv_in.w")?1:0);
    probed_ = true;
    return true;
}

size_t AudioVaeXpu::weight_bytes() const noexcept {
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    return im->weight_bytes;
}

size_t AudioVaeXpu::plan_workspace_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const {
    if (!probed_) return 0;
    const size_t bs = static_cast<size_t>(batch) * stereo_ch;
    // max stage size (x2 for upsampled activation buffer in activation1d)
    size_t max_elems = bs * cfg_.latent_dim * static_cast<size_t>(std::max(1, latent_frames));
    int32_t cur = latent_frames;
    for (int32_t i = 0; i < cfg_.num_upsamples; ++i) {
        cur *= cfg_.upsample_rates[static_cast<size_t>(i)];
        max_elems = std::max(max_elems, bs * cfg_.stage_channels[static_cast<size_t>(i + 1)] * cur);
    }
    // 4 chunks (buf_a, buf_b, buf_c, buf_up), each >= 2*max_elems (residual state + temp)
    const size_t chunk = align_up(max_elems * 2 * sizeof(float), 256);
    return chunk * 4;
}

size_t AudioVaeXpu::plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const {
    if (!probed_) return 0;
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    const size_t wb = im->wt.bytes;
    return wb + plan_workspace_bytes(batch, stereo_ch, latent_frames);
}

bool AudioVaeXpu::stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer) return fail(err, "null device buffer");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    // (1) host -> device staging copies were loaded in probe(); lay out in the arena.
    im->wt.set_arena(device_buffer, device_bytes);
    im->wt.used = 0;
    im->wt.t.clear();
    for (auto& kv : im->wt.host) {
        if (!im->wt.plan(kv.first, kv.second.size(), err)) { im->wt.set_arena(nullptr, 0); return false; }
    }
    im->weight_bytes = im->wt.used;
    if (!audio_resolve(im->wt, cfg_, im->at, err)) return false;
    if (!audio_resolve_enc(im->wt, im->enc, err)) return false;
    if (!upload_all(q, im->wt, err)) return false;
    q.wait();
    if (env_int("P15_VERBOSE", 0)) {
        // debug: show "rb.0.1.d0.c1w" first values and rb.0.0.d0.c1w
        for (const char* nm : {"rb.0.0.d0.c1w", "rb.0.1.d0.c1w"}) {
            const float* p = im->wt.get(nm);
            if (!p) { std::fprintf(stderr, "%s: missing\n", nm); continue; }
            float tmp[4];
            q.memcpy(tmp, p, 16).wait();
            std::fprintf(stderr, "%s @%p: %g %g %g %g\n", nm, (const void*)p, tmp[0], tmp[1], tmp[2], tmp[3]);
        }
    }
    warena_ = device_buffer;
    q_ = &q;
    staged_ = true;
    return true;
}

void AudioVaeXpu::release() {
    staged_ = false;
    q_ = nullptr;
    warena_ = nullptr;
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    im->wt.t.clear();
    im->wt.used = 0;
}

// ---------------------------------------------------------------------------
// Audio VAE decode: the 4-chunk activation workspace mirrors xuan
// (buf_a, buf_b, buf_c, buf_up) with each chunk >= 2 * max_stage_elems.
// ---------------------------------------------------------------------------
bool AudioVaeXpu::decode(const float* d_latents, float* d_waveform_out,
                         int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                         void* d_workspace, size_t workspace_bytes, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (batch <= 0 || stereo_ch <= 0 || latent_frames <= 0) return fail(err, "bad shape");
    const size_t need = plan_workspace_bytes(batch, stereo_ch, latent_frames);
    if (!d_workspace || workspace_bytes < need)
        return fail(err, "insufficient workspace (need " + std::to_string(need) + ")");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    const AudioVaeConfig& c = cfg_;
    const AudioTables& at = im->at;
    queue& q = *q_;
    const int32_t bs = batch * stereo_ch;
    const int64_t total_out = static_cast<int64_t>(bs) * latent_frames * c.hop_length;

    // phase 29 (item 103): opt-in BF16 fast path; failure is non-fatal (per-op fallback).
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    if (c.use_vae_fastpath) {
        std::string ferr;
        if (!im->fastpath_prepare(q, c, &ferr) && verbose_enabled())
            std::fprintf(stderr, "audio fastpath prepare failed: %s\n", ferr.c_str());
    }
#endif

    // workspace split (4 chunks of need/4 each; each chunk has >= 2*max_stage_elems floats)
    const size_t chunk = need / 4;
    uint8_t* ws = static_cast<uint8_t*>(d_workspace);
    float* buf_a = reinterpret_cast<float*>(ws + 0 * chunk);
    float* buf_b = reinterpret_cast<float*>(ws + 1 * chunk);
    float* buf_c = reinterpret_cast<float*>(ws + 2 * chunk);
    float* buf_up = reinterpret_cast<float*>(ws + 3 * chunk);

    // -- helper: activation1d: up -> snake_beta -> down (in-place through buf_up) --
    auto act1d = [&](const float* in, float* out, int32_t len, int32_t ch,
                     const float* alpha, const float* beta,
                     const float* up_filter, const float* down_filter) {
        kernels::launch_kaiser_upsample(q, in, up_filter, buf_up, bs, ch, len, 2, 12);
        const int32_t upled = len * 2;
        // snake_beta on buf_up (f32, in-place): per-channel log-scale alpha/beta
        kernels::launch_snake_beta(q, buf_up, alpha, beta, buf_up, bs, ch, upled);
        kernels::launch_kaiser_lowpass(q, buf_up, down_filter, out, bs, ch, upled, 2, 12);
    };
    auto conv1d = [&](const float* in, const float* w, const float* b, float* out,
                      int32_t cin, int32_t cout, int32_t len, int32_t k, int32_t pad,
                      int32_t dilation = 1) {
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        // phase 29 (item 103): BF16 fast path (oneDNN conv1d, stride 1/pad 0/dil 1
        // only; padded/dilated convs keep the scalar kernel).  On any failure the
        // scalar kernel below is used (automatic fallback).
        if (c.use_vae_fastpath && im->fastpath_ready && dilation == 1 && pad == 0) {
            std::string ferr;
            if (conv1d_bf16_bridge(im->vpo, q, in, w, b, out, bs, cin, cout, len, k, 1, pad,
                                   dilation, im->fp_scratch, im->fp_scratch_bytes, &ferr))
                return;
            if (verbose_enabled()) {
                static bool warned = false;
                if (!warned) { warned = true;
                    std::fprintf(stderr, "audio conv1d fastpath fallback: %s\n", ferr.c_str()); }
            }
        }
#endif
        kernels::launch_conv1d(q, in, w, b, out, bs, cin, cout, len, k, 1, pad, dilation);
    };

    reset_clock();
    // optional per-stage debug dump (env P15_AUDIO_DUMP=<dir>): dump f32 buffers via pinned staging
    const char* dump_dir = std::getenv("P15_AUDIO_DUMP");
    auto dump = [&](const char* name, const float* dev, int32_t nch, int32_t len) {
        if (!dump_dir) return;
        const size_t nn = static_cast<size_t>(bs) * nch * len;
        float* pinned = sycl::malloc_host<float>(nn, q);
        q.memcpy(pinned, dev, nn * sizeof(float));
        q.wait();
        const std::string path = std::string(dump_dir) + "/" + name + ".bin";
        std::ofstream f(path, std::ios::binary);
        const int64_t dims[3] = {bs, nch, len};
        char hdr[96];
        int hn = std::snprintf(hdr, sizeof(hdr), "%lld %lld %lld\n", (long long)dims[0], (long long)dims[1], (long long)dims[2]);
        f.write(hdr, hn);
        f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
        sycl::free(pinned, q);
    };
    // 1. denorm: z [B*S, C, T] -> buf_a
    kernels::launch_denorm_c_t(q, d_latents, at.lat_mean, at.lat_std, buf_a, bs, c.latent_channels, latent_frames);
    vlog("audio denorm [%d,%d,%d]", bs, c.latent_channels, latent_frames);
    q.wait();
    dump("a_denorm", buf_a, c.latent_channels, latent_frames);

    // 2. dec_in_proj [C -> D] (k=1)
    conv1d(buf_a, at.dec_in_w, at.dec_in_b, buf_b, c.latent_channels, c.latent_dim, latent_frames, 1, 0);
    // 3. conv_pre [D -> U] (k=7, pad=3)
    conv1d(buf_b, at.conv_pre_w, at.conv_pre_b, buf_a, c.latent_dim, c.upsample_initial_ch, latent_frames, 7, 3);
    int32_t cur_len = latent_frames;
    vlog("audio dec_in_proj+conv_pre len=%d", cur_len);
    q.wait();
    dump("a_conv_pre", buf_a, c.upsample_initial_ch, cur_len);

    // 4. upsample stages + AMPBlock1 resblocks (average over num_kernels)
    for (int32_t i = 0; i < c.num_upsamples; ++i) {
        const AudioTables::Up& up = at.ups[static_cast<size_t>(i)];
        bool ct_fast = false;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        // phase 29 (item 103): BF16 fast path for stride-2/pad-0 upsample convT1d.
        if (c.use_vae_fastpath && im->fastpath_ready) {
            std::string ferr;
            ct_fast = convt1d_bf16_bridge(im->vpo, q, buf_a, up.w, up.b, buf_b, bs, up.in_ch,
                                          up.out_ch, cur_len, up.k, up.stride, up.padding,
                                          im->fp_scratch, im->fp_scratch_bytes, &ferr);
            if (!ct_fast && verbose_enabled()) {
                static bool warned = false;
                if (!warned) { warned = true;
                    std::fprintf(stderr, "audio convT1d fastpath fallback: %s\n", ferr.c_str()); }
            }
        }
#endif
        if (!ct_fast)
            kernels::launch_conv_transpose1d(q, buf_a, up.w, up.b, buf_b,
                                             bs, up.in_ch, up.out_ch, cur_len, up.k, up.stride, up.padding);
        cur_len *= up.stride;
        q.wait();
        dump(("a_ups" + std::to_string(i)).c_str(), buf_b, up.out_ch, cur_len);
        const int64_t stage_elems = static_cast<int64_t>(bs) * up.out_ch * cur_len;
        // buf_b holds stage upsampled x; accumulate resblocks sum into buf_a
        for (int32_t j = 0; j < c.num_kernels; ++j) {
            const AudioTables::RB& rb = at.rb[static_cast<size_t>(i)][static_cast<size_t>(j)];
            float* rb_state = (j == 0) ? buf_a : buf_c;
            // copy x (buf_b) -> rb_state
            q.memcpy(rb_state, buf_b, static_cast<size_t>(stage_elems) * sizeof(float));
            float* xt = (j == 0) ? buf_c : (buf_c + stage_elems);
            float* xt2 = buf_a + stage_elems;
            if (env_int("P15_VERBOSE", 0) && i == 0)
                std::fprintf(stderr, "dbg j=%d ch=%d k=%d c1w0=%p c1b0=%p c2w0=%p c1w1=%p xt=%p xt2=%p buf_a=%p buf_c=%p\n",
                             j, rb.ch, rb.k, (const void*)rb.c1w[0], (const void*)rb.c1b[0], (const void*)rb.c2w[0],
                             (const void*)rb.c1w[1], (const void*)xt, (const void*)xt2, (const void*)buf_a, (const void*)buf_c);
            for (int32_t d = 0; d < 3; ++d) {
                const int32_t kd = rb.k;
                const int32_t pd = (kd - 1) * rb.dilation[d] / 2;  // get_padding(k, d)
                act1d(rb_state, xt, cur_len, rb.ch, rb.alpha[d], rb.beta[d], rb.up[d], rb.down[d]);
                if (i == 0 && j == 0 && d == 0) { q.wait(); dump("a_rb_act", xt, rb.ch, cur_len); }
                if (i == 0 && j == 1 && d == 0) { q.wait(); dump("a_rb1_act", xt, rb.ch, cur_len); }
                conv1d(xt, rb.c1w[d], rb.c1b[d], xt2, rb.ch, rb.ch, cur_len, kd, pd, rb.dilation[d]);
                if (i == 0 && j == 0 && d == 0) { q.wait(); dump("a_rb_conv1", xt2, rb.ch, cur_len); }
                if (i == 0 && j == 1 && d == 0) { q.wait(); dump("a_rb1_conv1", xt2, rb.ch, cur_len); }
                act1d(xt2, xt, cur_len, rb.ch, rb.alpha2[d], rb.beta2[d], rb.up2[d], rb.down2[d]);
                if (i == 0 && j == 0 && d == 0) { q.wait(); dump("a_rb_act2", xt, rb.ch, cur_len); }
                conv1d(xt, rb.c2w[d], rb.c2b[d], xt2, rb.ch, rb.ch, cur_len, kd, kd / 2, 1);
                if (i == 0 && j == 0 && d == 0) { q.wait(); dump("a_rb_c2", xt2, rb.ch, cur_len); }
                kernels::launch_add_inplace(q, rb_state, xt2, stage_elems);
                if (i == 0 && j == 0 && d == 0) { q.wait(); dump("a_rb_after_add", rb_state, rb.ch, cur_len); }
                if (i == 0 && j == 0) { q.wait(); dump(("a_rb_d" + std::to_string(d)).c_str(), rb_state, rb.ch, cur_len); }
            }
            if (i == 0 && j == 0) { q.wait(); dump("a_rb0_out", rb_state, rb.ch, cur_len); }
            if (i == 0) { q.wait(); dump(("a_rbj" + std::to_string(j)).c_str(), rb_state, rb.ch, cur_len); }
            if (j > 0) kernels::launch_add_inplace(q, buf_a, rb_state, stage_elems);
        }
        kernels::launch_scale_inplace(q, buf_a, 1.0f / static_cast<float>(c.num_kernels), stage_elems);
        vlog("audio stage %d ch=%d len=%d", i, up.out_ch, cur_len);
        q.wait();
        dump(("a_stage" + std::to_string(i)).c_str(), buf_a, up.out_ch, cur_len);
    }

    // 5. activation_post + conv_post (k=7, pad=3, no bias) + clamp[-1,1]
    act1d(buf_a, buf_b, cur_len, at.post_ch, at.post_alpha, at.post_beta, at.post_up, at.post_down);
    kernels::launch_conv1d(q, buf_b, at.conv_post_w, nullptr, d_waveform_out, bs, at.post_ch, 1,
                           cur_len, 7, 1, 3, 1);
    kernels::launch_clamp_inplace(q, d_waveform_out, -1.0f, 1.0f, total_out);
    q.wait();
    dump("a_wave", d_waveform_out, 1, bs * cur_len);
    vlog("audio conv_post+clamp total_out=%lld", static_cast<long long>(total_out));
    return true;
}

bool AudioVaeXpu::decode_comfy(const float* d_latents, float* d_waveform_out,
                               int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                               void* d_workspace, size_t workspace_bytes, std::string* err) {
    // ComfyUI layout [B, C(32), S(2), T] -> xuan layout [B, S, C, T] on device via a
    // small staging copy (uses pinned staging; device->device copy then kernel).
    if (!staged_) return fail(err, "not staged");
    queue& q = *q_;
    const size_t numel = static_cast<size_t>(batch) * cfg_.latent_channels * stereo_ch * latent_frames;
    if (!d_latents || !d_waveform_out) return fail(err, "null pointers");
    float* perm = static_cast<float*>(sycl::malloc_device<float>(numel, q));
    if (!perm) return fail(err, "malloc_device failed");
    // permute on host via pinned staging: D2H into pinned, H2D back is costly but the
    // tensor is tiny (32*2*T floats).  Use host staging with pinned memory.
    float* pinned = sycl::malloc_host<float>(numel, q);
    if (!pinned) { sycl::free(perm, q); return fail(err, "malloc_host failed"); }
    q.memcpy(pinned, d_latents, numel * sizeof(float));
    q.wait();
    // pinned layout: out index ((b*S + s)*C + c)*T + t = in index ((b*C + c)*S + s)*T + t
    // (separate destination buffer: in-place aliasing would corrupt the data)
    float* pinned2 = sycl::malloc_host<float>(numel, q);
    if (!pinned2) { sycl::free(pinned, q); sycl::free(perm, q); return fail(err, "malloc_host failed"); }
    for (int32_t b = 0; b < batch; ++b)
        for (int32_t s = 0; s < stereo_ch; ++s)
            for (int32_t c2 = 0; c2 < cfg_.latent_channels; ++c2)
                for (int32_t t = 0; t < latent_frames; ++t) {
                    const size_t src = ((static_cast<size_t>(b) * cfg_.latent_channels + c2) * stereo_ch + s) * latent_frames + t;
                    const size_t dst = ((static_cast<size_t>(b) * stereo_ch + s) * cfg_.latent_channels + c2) * latent_frames + t;
                    pinned2[dst] = pinned[src];
                }
    q.memcpy(perm, pinned2, numel * sizeof(float));
    q.wait();
    sycl::free(pinned, q);
    sycl::free(pinned2, q);
    const bool ok = decode(perm, d_waveform_out, batch, stereo_ch, latent_frames, d_workspace, workspace_bytes, err);
    sycl::free(perm, q);
    return ok;
}

// ===========================================================================
// Video VAE decoder (ViT3D)
// ===========================================================================
namespace {

// Per-block device tensor names and resolved pointers.
struct VideoBlock {
    const float *norm1 = nullptr;       // [dim]
    const float *qkv_w = nullptr, *qkv_b = nullptr;  // [3*dim, dim], [3*dim]
    const float *out_w = nullptr, *out_b = nullptr;  // [dim, dim], [dim]
    const float *norm2 = nullptr;       // [dim]
    const float *w1 = nullptr, *b1 = nullptr;        // [2*inner, dim], [2*inner]
    const float *w2 = nullptr, *b2 = nullptr;        // [dim, inner], [dim]
    const float *scale1 = nullptr, *scale2 = nullptr;  // [dim]
};

struct VideoTables {
    WeightTable w;  // all decoder tensors
    std::vector<VideoBlock> blocks;
    const float *lat_mean = nullptr, *lat_std = nullptr;        // [z]
    const float *post_qc_w = nullptr, *post_qc_b = nullptr;     // [z, z, 1,1,1] -> [z, z], [z]
    const float *x_emb_w = nullptr, *x_emb_b = nullptr;         // [dim, z], [dim]
    const float *reg_tok = nullptr;                              // [num_reg, dim]
    const float *norm_out_w = nullptr, *norm_out_b = nullptr;   // [dim]
    const float *proj_w = nullptr, *proj_b = nullptr;           // [patch_dim, dim], [patch_dim]
    const float *qk_norm_scale = nullptr;                        // [head_dim] ones
    int32_t patch_dim = 0;
};

// A fixed qk_norm_scale (ones) lives in the arena under this name.
constexpr const char* kQkNormName = "qk_norm_scale";

bool video_setup_weight_plan(const SafetensorsView& st, const VideoVaeDecoderConfig& cfg,
                             WeightTable& wt, std::string* err) {
    wt.reset();
    wt.set_arena(nullptr, 0);
    auto load = [&](const std::string& key, const std::string& name) -> bool {
        return wt.load_host(st, key, name, err);
    };
    if (!load("latents_mean", "lat_mean") || !load("latents_std", "lat_std")) return false;
    if (!st.has("post_quant_conv.weight") || !st.has("post_quant_conv.bias")) return fail(err, "missing post_quant_conv");
    if (!load("post_quant_conv.weight", "post_qc.w")) return false;
    if (!load("post_quant_conv.bias", "post_qc.b")) return false;
    if (!load("decoder.x_embedder.weight", "x_emb.w") || !load("decoder.x_embedder.bias", "x_emb.b")) return false;
    if (!load("decoder.register_tokens", "reg_tok")) return false;
    if (!load("decoder.norm_out.weight", "norm_out.w") || !load("decoder.norm_out.bias", "norm_out.b")) return false;
    if (!load("decoder.proj_out.weight", "proj.w") || !load("decoder.proj_out.bias", "proj.b")) return false;
    // qk_norm_scale: the vendor module registers ones([dim_head]) as a non-persistent buffer
    {
        std::vector<float> ones(static_cast<size_t>(cfg.decoder_head_dim), 1.0f);
        wt.host[kQkNormName] = std::move(ones);
    }
    const int32_t L = cfg.decoder_layers;
    for (int32_t l = 0; l < L; ++l) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(l);
        const std::string n = "b" + std::to_string(l);
        if (!load(p + ".norm1.weight", n + ".n1")) return false;
        if (!load(p + ".norm2.weight", n + ".n2")) return false;
        if (!load(p + ".attn.to_qkv.weight", n + ".qkv.w") || !load(p + ".attn.to_qkv.bias", n + ".qkv.b")) return false;
        if (!load(p + ".attn.to_out.weight", n + ".out.w") || !load(p + ".attn.to_out.bias", n + ".out.b")) return false;
        if (!load(p + ".ff.w1.weight", n + ".w1") || !load(p + ".ff.w1.bias", n + ".b1")) return false;
        if (!load(p + ".ff.w2.weight", n + ".w2") || !load(p + ".ff.w2.bias", n + ".b2")) return false;
        if (!load(p + ".scale1", n + ".s1") || !load(p + ".scale2", n + ".s2")) return false;
    }
    size_t total = 0;
    for (auto& kv : wt.host) total += align_up(std::max<size_t>(1, kv.second.size()) * sizeof(float), kWeightAlign);
    wt.bytes = total;
    // sanity: dimensions
    const size_t D = static_cast<size_t>(cfg.decoder_dim);
    const size_t F = static_cast<size_t>(cfg.decoder_ffn_inner);
    const size_t patch_dim = static_cast<size_t>(cfg.out_channels) * cfg.patch_size_t * cfg.patch_size * cfg.patch_size;
    if (wt.host["x_emb.w"].size() != D * cfg.z_channels) return fail(err, "x_embedder shape mismatch");
    if (wt.host["proj.w"].size() != patch_dim * D) return fail(err, "proj_out shape mismatch");
    if (wt.host["reg_tok"].size() != static_cast<size_t>(cfg.num_register_tokens) * D) return fail(err, "register_tokens shape mismatch");
    for (int32_t l = 0; l < L; ++l) {
        const std::string n = "b" + std::to_string(l);
        if (wt.host[n + ".qkv.w"].size() != 3 * D * D) return fail(err, "to_qkv shape mismatch");
        if (wt.host[n + ".out.w"].size() != D * D) return fail(err, "to_out shape mismatch");
        if (wt.host[n + ".w1"].size() != 2 * F * D) return fail(err, "ff.w1 shape mismatch");
        if (wt.host[n + ".w2"].size() != D * F) return fail(err, "ff.w2 shape mismatch");
    }
    return true;
}

bool video_resolve(const WeightTable& wt, const VideoVaeDecoderConfig& cfg, VideoTables& vt, std::string* err) {
    auto get = [&](const std::string& n) -> const float* {
        const float* p = wt.get(n);
        if (!p) fail(err, "video pointer missing: " + n);
        return p;
    };
    vt.lat_mean = get("lat_mean");
    vt.lat_std = get("lat_std");
    vt.post_qc_w = get("post_qc.w");
    vt.post_qc_b = get("post_qc.b");
    vt.x_emb_w = get("x_emb.w");
    vt.x_emb_b = get("x_emb.b");
    vt.reg_tok = get("reg_tok");
    vt.norm_out_w = get("norm_out.w");
    vt.norm_out_b = get("norm_out.b");
    vt.proj_w = get("proj.w");
    vt.proj_b = get("proj.b");
    vt.qk_norm_scale = get(kQkNormName);
    vt.patch_dim = cfg.out_channels * cfg.patch_size_t * cfg.patch_size * cfg.patch_size;
    vt.blocks.resize(static_cast<size_t>(cfg.decoder_layers));
    for (int32_t l = 0; l < cfg.decoder_layers; ++l) {
        const std::string n = "b" + std::to_string(l);
        VideoBlock& b = vt.blocks[static_cast<size_t>(l)];
        b.norm1 = get(n + ".n1");
        b.norm2 = get(n + ".n2");
        b.qkv_w = get(n + ".qkv.w"); b.qkv_b = get(n + ".qkv.b");
        b.out_w = get(n + ".out.w"); b.out_b = get(n + ".out.b");
        b.w1 = get(n + ".w1"); b.b1 = get(n + ".b1");
        b.w2 = get(n + ".w2"); b.b2 = get(n + ".b2");
        b.scale1 = get(n + ".s1"); b.scale2 = get(n + ".s2");
    }
    return err ? err->empty() : true;
}

// Temporal plan helpers mirroring MiniMaxH3VideoVAE (vendor comfy/ldm/minimax/vae.py).
struct TemporalPlan {
    int32_t tokens_chunk_size, token_overlap, frame_pre_padding, frame_overlap;
    int32_t vae_ratio_t, token_drop, clip_length;
};
inline TemporalPlan make_temporal_plan(const VideoVaeDecoderConfig& c) {
    TemporalPlan p;
    p.vae_ratio_t = c.vae_ratio_t;
    p.token_drop = c.token_drop;
    p.clip_length = c.clip_length;
    p.tokens_chunk_size = (c.clip_length + c.vae_ratio_t - 1) / c.vae_ratio_t;
    p.token_overlap = ((c.token_drop % p.tokens_chunk_size) == 0) ? 0 : (p.tokens_chunk_size - (c.token_drop % p.tokens_chunk_size));
    p.frame_pre_padding = ((-c.clip_length) % c.vae_ratio_t + c.vae_ratio_t) % c.vae_ratio_t;
    p.frame_overlap = std::max(p.token_overlap * c.vae_ratio_t - p.frame_pre_padding, 0);
    return p;
}

// vendor _decode_temporal_chunks: pad_tokens, num_chunks
void decode_temporal_chunks(int32_t z_len, const VideoVaeDecoderConfig& c, TemporalPlan& p,
                            int32_t& pad_tokens, int32_t& num_chunks) {
    int32_t pseudo = z_len + c.token_drop;
    pad_tokens = ((p.tokens_chunk_size - (pseudo % p.tokens_chunk_size)) % p.tokens_chunk_size);
    pseudo += pad_tokens;
    num_chunks = pseudo / p.tokens_chunk_size - (c.token_drop > 0 ? 1 : 0);
    if (num_chunks < 1) {
        pad_tokens += p.tokens_chunk_size;
        num_chunks += 1;
    }
}

int32_t decode_temporal_pad_frames(int32_t z_len, int32_t pad_tokens, const VideoVaeDecoderConfig& c,
                                   const TemporalPlan& p) {
    if (pad_tokens <= 0) return 0;
    const int32_t intra_tail = c.clip_length % c.vae_ratio_t;
    if (intra_tail == 0) return pad_tokens * c.vae_ratio_t;
    const int32_t z_len_before_pad = z_len - pad_tokens;
    int32_t sum = 0;
    for (int32_t k = 0; k < pad_tokens; ++k) {
        sum += ((z_len_before_pad + k) % p.tokens_chunk_size == 0) ? intra_tail : c.vae_ratio_t;
    }
    return sum;
}

int32_t decode_temporal_frame_plan(int32_t z_len, int32_t num_chunks, int32_t pad_tokens,
                                   const VideoVaeDecoderConfig& c, const TemporalPlan& p) {
    const int32_t chunk_dec = p.tokens_chunk_size * c.vae_ratio_t;
    const int32_t split_count = (c.token_drop > 0 ? 1 : 0) + 1;
    int32_t total_frames = 0, final_overlap_frames = 0;
    for (int32_t i = 0; i < num_chunks; ++i) {
        const int32_t t_start = i * p.tokens_chunk_size;
        const int32_t t_end = t_start + p.tokens_chunk_size + p.token_overlap;
        const int32_t clip_token_len = std::max(0, std::min(t_end, z_len) - std::min(t_start, z_len));
        const int32_t clip_frame_len = clip_token_len * c.vae_ratio_t;
        for (int32_t j = 0; j < split_count; ++j) {
            const int32_t f_start = j * chunk_dec;
            const int32_t f_end = std::min(f_start + chunk_dec, clip_frame_len);
            const int32_t chunk_frames = std::max(0, f_end - f_start - p.frame_pre_padding);
            if (j == 0) total_frames += chunk_frames; else final_overlap_frames = chunk_frames;
        }
    }
    total_frames += final_overlap_frames;
    return total_frames - decode_temporal_pad_frames(z_len, pad_tokens, c, p);
}

// vendor split_tiles: returns per-tile (start, len) in pixels + overlaps
void split_tiles(int32_t input_len, int32_t tile_size, int32_t overlap_min, int32_t vae_ratio,
                 std::vector<int32_t>& starts, std::vector<int32_t>& lens, std::vector<int32_t>& overlaps) {
    starts.clear(); lens.clear(); overlaps.clear();
    if (tile_size >= input_len) { starts = {0}; lens = {input_len}; return; }
    int32_t N = (input_len + tile_size - 1) / tile_size;
    int32_t remaining = 0;
    while (true) {
        std::vector<int32_t> ov(N - 1, overlap_min);
        remaining = tile_size * N - overlap_min * (N - 1) - input_len;
        if (remaining < 0) { ++N; continue; }
        overlaps = ov;
        break;
    }
    const int32_t units = remaining / vae_ratio;
    for (int32_t i = 0; i < units; ++i) overlaps[static_cast<size_t>(i % (N - 1))] += vae_ratio;
    starts.push_back(0);
    for (int32_t i = 0; i < N - 1; ++i) starts.push_back(starts.back() + tile_size - overlaps[static_cast<size_t>(i)]);
    lens = std::vector<int32_t>(static_cast<size_t>(N), tile_size);
}

}  // namespace

// ---------------------------------------------------------------------------
// Video VAE decoder class implementation
// ---------------------------------------------------------------------------
struct VideoVaeDecoderXpu::Impl {
    VideoTables vt;
    WeightTable wt;     // arena + host sources
    size_t weight_bytes = 0;
    int32_t patch_dim = 0;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    // phase 28: opt-in BF16 fast path (see VideoVaeDecoderConfig::use_vae_fastpath)
    bool fastpath_ready = false;
    xpu_vae_perf_opt::VaePerfOptXpu vpo;
    void* fp_scratch = nullptr;      // device USM scratch for the BF16 bridge
    size_t fp_scratch_bytes = 0;
    // Cached BF16 copies of every decoder linear weight + bias (converted once
    // at fastpath_prepare time; ~4.8 GB for the real 36-layer decoder).  One
    // entry per transformer block + x_embedder / proj_out are not routed here.
    struct FpBlock {
        __hip_bfloat16 *qkv_w = nullptr, *qkv_b = nullptr;
        __hip_bfloat16 *out_w = nullptr, *out_b = nullptr;
        __hip_bfloat16 *w1 = nullptr, *b1 = nullptr;
        __hip_bfloat16 *w2 = nullptr, *b2 = nullptr;
    };
    std::vector<FpBlock> fp_blocks;
    void* fp_wbuf = nullptr;         // one device allocation holding all fp_blocks
    size_t fp_wbuf_bytes = 0;

    // Lazily configure the BF16 fast-path manager, allocate the bridge scratch
    // and convert the block weights to bf16 once.  Scratch size covers the
    // worst linear shape the decoder runs at this tile size (qkv 3*dim, out
    // dim, w1 2*F, w2 F->dim) with up to kFpRows rows.  A larger runtime seq
    // simply fails the per-call plan check and falls back to the f32 path.
    static constexpr int64_t kFpRows = 4096;
    bool fastpath_prepare(queue& q, const VideoVaeDecoderConfig& cfg, std::string* err);
    // Fill a VideoFpCtx (defined later in this file) from the prepared state.
    bool fastpath_ctx(queue& q, const VideoVaeDecoderConfig& cfg, std::string* err,
                      void* fp_ctx_out);
    bool fastpath_prepare_impl(queue& q, const VideoVaeDecoderConfig& cfg, std::string* err) {
        if (fastpath_ready) return true;
        xpu_vae_perf_opt::VaePerfOptConfig vc;  // BF16 defaults; all ops on
        if (!vpo.configure(vc, err)) return false;
        const int32_t dim = cfg.decoder_dim;
        const int32_t F = cfg.decoder_ffn_inner;
        size_t need = 0;
        need = std::max(need, Bf16LinearScratch::plan_bytes(static_cast<int32_t>(kFpRows), dim, 3 * dim));
        need = std::max(need, Bf16LinearScratch::plan_bytes(static_cast<int32_t>(kFpRows), dim, dim));
        need = std::max(need, Bf16LinearScratch::plan_bytes(static_cast<int32_t>(kFpRows), dim, 2 * F));
        need = std::max(need, Bf16LinearScratch::plan_bytes(static_cast<int32_t>(kFpRows), F, dim));
        need += 256;
        void* sc = sycl::malloc_device(need, q);
        if (!sc) return fail(err, "fastpath scratch malloc_device failed");
        fp_scratch = sc;
        fp_scratch_bytes = need;

        // --- convert every block linear weight + bias to bf16 once ---
        const int32_t L = cfg.decoder_layers;
        auto nbytes = [](size_t elems) { return align_up(elems * sizeof(__hip_bfloat16), 256); };
        const size_t qkv_w_n = static_cast<size_t>(3) * dim * dim;
        const size_t out_w_n = static_cast<size_t>(dim) * dim;
        const size_t w1_n = static_cast<size_t>(2) * F * dim;
        const size_t w2_n = static_cast<size_t>(dim) * F;
        size_t total = 0;
        total += nbytes(qkv_w_n) + nbytes(static_cast<size_t>(3) * dim);
        total += nbytes(out_w_n) + nbytes(static_cast<size_t>(dim));
        total += nbytes(w1_n) + nbytes(static_cast<size_t>(2) * F);
        total += nbytes(w2_n) + nbytes(static_cast<size_t>(dim));
        total *= static_cast<size_t>(L);
        uint8_t* wb = static_cast<uint8_t*>(sycl::malloc_device(total, q));
        if (!wb) { return fail(err, "fastpath weight cache malloc_device failed"); }
        fp_wbuf = wb; fp_wbuf_bytes = total;
        fp_blocks.resize(static_cast<size_t>(L));
        size_t off = 0;
        auto bump = [&](size_t bytes) -> __hip_bfloat16* {
            off = align_up(off, 256);
            __hip_bfloat16* p = reinterpret_cast<__hip_bfloat16*>(wb + off);
            off += bytes;
            return p;
        };
        bool conv_ok = true;
        for (int32_t l = 0; l < L && conv_ok; ++l) {
            FpBlock& fb = fp_blocks[static_cast<size_t>(l)];
            const VideoBlock& b = vt.blocks[static_cast<size_t>(l)];
            fb.qkv_w = bump(nbytes(qkv_w_n)); fb.qkv_b = bump(nbytes(static_cast<size_t>(3) * dim));
            fb.out_w = bump(nbytes(out_w_n)); fb.out_b = bump(nbytes(static_cast<size_t>(dim)));
            fb.w1 = bump(nbytes(w1_n)); fb.b1 = bump(nbytes(static_cast<size_t>(2) * F));
            fb.w2 = bump(nbytes(w2_n)); fb.b2 = bump(nbytes(static_cast<size_t>(dim)));
            conv_ok = vpo.f32_to_bf16_dev(q, b.qkv_w, fb.qkv_w, static_cast<int64_t>(qkv_w_n), err) &&
                      vpo.f32_to_bf16_dev(q, b.qkv_b, fb.qkv_b, 3 * dim, err) &&
                      vpo.f32_to_bf16_dev(q, b.out_w, fb.out_w, static_cast<int64_t>(out_w_n), err) &&
                      vpo.f32_to_bf16_dev(q, b.out_b, fb.out_b, dim, err) &&
                      vpo.f32_to_bf16_dev(q, b.w1, fb.w1, static_cast<int64_t>(w1_n), err) &&
                      vpo.f32_to_bf16_dev(q, b.b1, fb.b1, 2 * F, err) &&
                      vpo.f32_to_bf16_dev(q, b.w2, fb.w2, static_cast<int64_t>(w2_n), err) &&
                      vpo.f32_to_bf16_dev(q, b.b2, fb.b2, dim, err);
        }
        if (!conv_ok) {
            sycl::free(wb, q); fp_wbuf = nullptr; fp_wbuf_bytes = 0; fp_blocks.clear();
            return false;
        }
        q.wait();
        fastpath_ready = true;
        return true;
    }
#endif
};

VideoVaeDecoderXpu::VideoVaeDecoderXpu() : state_(std::make_shared<Impl>()) {}
VideoVaeDecoderXpu::~VideoVaeDecoderXpu() = default;

bool VideoVaeDecoderXpu::probe(const std::string& path, std::string* err) {
    probed_ = false;
    cfg_ = VideoVaeDecoderConfig{};
    ckpt_path_ = path;
    SafetensorsView st;
    if (!st.open(path, err)) return false;
    if (!st.read_f32("latents_mean", cfg_.latents_mean) || !st.read_f32("latents_std", cfg_.latents_std))
        return fail(err, "missing latents_mean/std");
    if (cfg_.latents_mean.size() != cfg_.latents_std.size() || cfg_.latents_mean.empty())
        return fail(err, "latents_mean/std mismatch");
    cfg_.z_channels = static_cast<int32_t>(cfg_.latents_mean.size());
    if (!st.has("post_quant_conv.weight") || !st.has("decoder.x_embedder.weight") ||
        !st.has("decoder.proj_out.weight") || !st.has("decoder.register_tokens") ||
        !st.has("decoder.norm_out.weight"))
        return fail(err, "missing video decoder tensors");
    const STensor& pq = st.at("post_quant_conv.weight");
    if (pq.shape.size() != 5) return fail(err, "bad post_quant_conv rank");
    // out_channels = 3 (RGB); proj_out rows = out_channels * patch_t * patch^2.
    // Infer the patch geometry from proj_out + the known H3 ViT3D config (patch 16, patch_t 4):
    const STensor& po = st.at("decoder.proj_out.weight");
    if (po.shape.size() != 2) return fail(err, "bad proj_out rank");
    cfg_.out_channels = 3;
    cfg_.patch_size = 16;
    cfg_.patch_size_t = 4;
    const int64_t rows = po.shape[0];
    if (rows != static_cast<int64_t>(cfg_.out_channels) * cfg_.patch_size_t * cfg_.patch_size * cfg_.patch_size) {
        // fall back: divide by 3, choose p as the largest power-of-two factor
        int64_t vol = rows / cfg_.out_channels;
        int32_t p = 16;
        while (p > 1 && (vol % (static_cast<int64_t>(p) * p) != 0)) p >>= 1;
        cfg_.patch_size = p;
        cfg_.patch_size_t = static_cast<int32_t>(vol / (static_cast<int64_t>(p) * p));
        if (static_cast<int64_t>(cfg_.out_channels) * cfg_.patch_size_t * cfg_.patch_size * cfg_.patch_size != rows)
            return fail(err, "cannot infer patch geometry from proj_out");
    }
    const STensor& xe = st.at("decoder.x_embedder.weight");
    if (xe.shape.size() != 2) return fail(err, "bad x_embedder rank");
    cfg_.decoder_dim = static_cast<int32_t>(xe.shape[0]);
    // probe ffn inner from w1 weight [2F, dim]
    int32_t layers = 0;
    while (st.has("decoder.transformer_blocks." + std::to_string(layers) + ".norm1.weight")) ++layers;
    if (layers <= 0) return fail(err, "no transformer blocks");
    cfg_.decoder_layers = layers;
    const STensor& w1 = st.at("decoder.transformer_blocks.0.ff.w1.weight");
    if (w1.shape.size() != 2) return fail(err, "bad ff.w1 rank");
    cfg_.decoder_ffn_inner = static_cast<int32_t>(w1.shape[0] / 2);
    const STensor& qk = st.at("decoder.transformer_blocks.0.attn.to_qkv.weight");
    if (qk.shape.size() != 2) return fail(err, "bad to_qkv rank");
    cfg_.decoder_head_dim = 64;
    cfg_.decoder_heads = cfg_.decoder_dim / cfg_.decoder_head_dim;
    cfg_.num_register_tokens = static_cast<int32_t>(st.at("decoder.register_tokens").shape[1]);
    cfg_.rope_theta = 100.0f;
    cfg_.rope_ratio = 0.75f;
    cfg_.rope_rot_dim = static_cast<int32_t>(cfg_.decoder_head_dim * cfg_.rope_ratio);  // 48
    cfg_.rope_freqs_per_axis = cfg_.rope_rot_dim / (2 * 3);  // 8
    cfg_.rms_eps = kRmsEps;
    cfg_.qk_norm_eps = kQkNormEps;
    cfg_.ln_eps = kLnEps;
    cfg_.clip_length = 17;
    cfg_.token_drop = 3;
    cfg_.vae_ratio = cfg_.patch_size;      // 16
    cfg_.vae_ratio_t = cfg_.patch_size_t;  // 4
    cfg_.tile_size = 256;
    cfg_.tile_overlap_min = 64;
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    if (!video_setup_weight_plan(st, cfg_, im->wt, err)) return false;
    im->weight_bytes = im->wt.bytes;
    im->patch_dim = cfg_.out_channels * cfg_.patch_size_t * cfg_.patch_size * cfg_.patch_size;
    probed_ = true;
    return true;
}

size_t VideoVaeDecoderXpu::weight_bytes() const noexcept {
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    return im->weight_bytes;
}

int32_t VideoVaeDecoderXpu::clip_latent_t() const {
    TemporalPlan p = make_temporal_plan(cfg_);
    return p.tokens_chunk_size + p.token_overlap;  // 5 + 2 = 7
}

int32_t VideoVaeDecoderXpu::decode_output_frames(int32_t t_lat) const {
    if (t_lat <= 0) return 0;
    if (t_lat == 1) return 1;
    TemporalPlan p = make_temporal_plan(cfg_);
    int32_t pad_tokens = 0, num_chunks = 0;
    decode_temporal_chunks(t_lat, cfg_, p, pad_tokens, num_chunks);
    return decode_temporal_frame_plan(t_lat + pad_tokens, num_chunks, pad_tokens, cfg_, p);
}

// Worst-case workspace layout for the video decoder (single tile, one clip decode):
//   token stream (seq * dim) f32 x2 (x, xnext), qkv (seq*3*dim), q,k,v splits are views
//   into qkv (contiguous per-row [3*dim] is not compatible with per-head [dim] layout),
//   so we materialise q,k,v buffers: 3 * seq*dim; attn_out seq*dim; ffn tmp seq*inner;
//   proj_out rows seq*patch_dim; rope cos/sin seq*rot_dim/2 x2; rgb tile out
//   t*pt, h*p, w*p.
// Plus a small per-tile z denorm + post_quant_conv result [z, t, h, w].
namespace {
// The full decode() arena need for a given latent shape (shared with plan_workspace_bytes).
size_t video_decode_arena_bytes(const VideoVaeDecoderConfig& cfg, int32_t t_lat, int32_t h_lat,
                                int32_t w_lat) {
    TemporalPlan tp = make_temporal_plan(cfg);
    const int32_t H = h_lat * cfg.vae_ratio, W = w_lat * cfg.vae_ratio;
    const int32_t clip_t = tp.tokens_chunk_size + tp.token_overlap;
    const int32_t F_raw = clip_t * cfg.vae_ratio_t;
    const int32_t chunk_dec = tp.tokens_chunk_size * cfg.vae_ratio_t;
    std::vector<int32_t> ys, yl, yov, xs, xl, xov;
    split_tiles(H, cfg.tile_size, cfg.tile_overlap_min, cfg.vae_ratio, ys, yl, yov);
    split_tiles(W, cfg.tile_size, cfg.tile_overlap_min, cfg.vae_ratio, xs, xl, xov);
    const int32_t yov_max = yov.empty() ? 0 : *std::max_element(yov.begin(), yov.end());
    const int32_t xov_max = xov.empty() ? 0 : *std::max_element(xov.begin(), xov.end());
    int32_t th_max = 0, tw_max = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(ys.size()); ++i) th_max = std::max(th_max, yl[static_cast<size_t>(i)]);
    for (int32_t j = 0; j < static_cast<int32_t>(xs.size()); ++j) tw_max = std::max(tw_max, xl[static_cast<size_t>(j)]);
    th_max = std::min(th_max, H); tw_max = std::min(tw_max, W);
    const int32_t thl_max = th_max / cfg.vae_ratio, twl_max = tw_max / cfg.vae_ratio;
    size_t need = 0;
    auto take = [&](size_t nb) -> size_t {
        need = align_up(need, 256);
        const size_t o = need;
        need += align_up(nb, 256);
        return o;
    };
    take(static_cast<size_t>(3) * F_raw * yov_max * W * sizeof(float));
    take(static_cast<size_t>(3) * F_raw * yov_max * W * sizeof(float));  // strip ping-pong
    take(static_cast<size_t>(3) * F_raw * th_max * xov_max * sizeof(float));
    take(static_cast<size_t>(3) * F_raw * th_max * tw_max * sizeof(float));
    take(static_cast<size_t>(3) * clip_t * cfg.vae_ratio_t * th_max * tw_max * sizeof(float));
    take(static_cast<size_t>(cfg.z_channels) * clip_t * h_lat * w_lat * sizeof(float));
    take(static_cast<size_t>(cfg.z_channels) * clip_t * thl_max * twl_max * sizeof(float));
    auto tile_scratch = [&](int32_t t_l, int32_t h_l, int32_t w_l) -> size_t {
        const int64_t np = static_cast<int64_t>(t_l) * h_l * w_l;
        const int64_t seq = np + cfg.num_register_tokens + 1;
        const int64_t D = cfg.decoder_dim, F = cfg.decoder_ffn_inner, rot = cfg.rope_rot_dim / 2;
        const int64_t rgb = static_cast<int64_t>(cfg.out_channels) * (static_cast<int64_t>(t_l) * cfg.patch_size_t) *
                            (h_l * cfg.patch_size) * (w_l * cfg.patch_size);
        // must mirror video_scratch_init(): x, xnext, qkv, q, k, v, attn, tmp, ffn, mid, cos, sin, rgb, rgbf
        size_t n = 0;
        n += align_up(static_cast<size_t>(seq) * D * sizeof(float), 256) * 2;        // x, xnext
        n += align_up(static_cast<size_t>(seq) * 3 * D * sizeof(float), 256);        // qkv
        n += align_up(static_cast<size_t>(seq) * D * sizeof(float), 256) * 5;        // q, k, v, attn, tmp
        n += align_up(static_cast<size_t>(seq) * 2 * F * sizeof(float), 256);        // ffn
        n += align_up(static_cast<size_t>(seq) * F * sizeof(float), 256);            // mid
        n += align_up(static_cast<size_t>(seq) * rot * sizeof(float), 256) * 2;      // cos/sin
        n += align_up(static_cast<size_t>(rgb) * sizeof(float), 256) * 2;            // rgb raw/final
        n += align_up(static_cast<size_t>(cfg.z_channels) * t_l * h_l * w_l * sizeof(float), 256) * 2;
        n += align_up(static_cast<size_t>(cfg.decoder_heads) * seq * seq * sizeof(float), 256);  // scores
        return n + 8192;
    };
    // decode_tile_core splits its workspace into [z_denorm][z_post][scratch]; so the
    // scratch region must hold 2*zbytes(tile) + video_scratch_init need.
    take(tile_scratch(clip_t, thl_max, twl_max));
    take(static_cast<size_t>(3) * F_raw * static_cast<size_t>(H) * W * sizeof(float));
    take(static_cast<size_t>(3) * chunk_dec * static_cast<size_t>(H) * W * sizeof(float));
    if (t_lat == 1) {
        // still path: decode z.repeat(tokens_chunk_size) as a whole tile + 2*z buffers
        const int32_t tc = tp.tokens_chunk_size;  // 5
        const size_t zbytes = align_up(static_cast<size_t>(cfg.z_channels) * tc * h_lat * w_lat * sizeof(float), 256);
        need = std::max(need, 2 * zbytes + tile_scratch(tc, h_lat, w_lat) + 4096);
    }
    return need;
}
}  // namespace

size_t VideoVaeDecoderXpu::plan_workspace_bytes(int32_t t_lat, int32_t h_lat, int32_t w_lat) const {
    if (!probed_) return 0;
    return video_decode_arena_bytes(cfg_, t_lat, h_lat, w_lat);
}

size_t VideoVaeDecoderXpu::plan_device_bytes(int32_t max_tile_batch, int32_t chunk_latent_t,
                                             int32_t tile_latent_h, int32_t tile_latent_w) const {
    if (!probed_) return 0;
    // weights (from the plan, computed in probe) + one tile's workspace
    const size_t wb = (state_ ? std::static_pointer_cast<Impl>(state_)->weight_bytes : 0);
    return wb + plan_workspace_bytes_tile(max_tile_batch, chunk_latent_t, tile_latent_h, tile_latent_w) + 4096;
}

size_t VideoVaeDecoderXpu::plan_workspace_bytes_tile(int32_t batch, int32_t t_lat, int32_t h_lat,
                                                     int32_t w_lat) const {
    const int64_t num_patches = static_cast<int64_t>(batch) * t_lat * h_lat * w_lat;
    const int32_t suffix = cfg_.num_register_tokens + 1;
    const int64_t seq = num_patches + suffix;
    const int32_t D = cfg_.decoder_dim;
    const int32_t F = cfg_.decoder_ffn_inner;
    const int32_t rot = cfg_.rope_rot_dim / 2;
    const int64_t rgb = static_cast<int64_t>(batch) * cfg_.out_channels *
                        (static_cast<int64_t>(t_lat) * cfg_.patch_size_t) * (h_lat * cfg_.patch_size) *
                        (w_lat * cfg_.patch_size);
    // exact mirror of video_scratch_init ()
    size_t bytes = 0;
    bytes += align_up(static_cast<size_t>(seq) * D * sizeof(float), 256) * 2;        // x, xnext
    bytes += align_up(static_cast<size_t>(seq) * 3 * D * sizeof(float), 256);        // qkv
    bytes += align_up(static_cast<size_t>(seq) * D * sizeof(float), 256) * 5;        // q, k, v, attn, tmp
    bytes += align_up(static_cast<size_t>(seq) * 2 * F * sizeof(float), 256);        // ffn
    bytes += align_up(static_cast<size_t>(seq) * F * sizeof(float), 256);            // mid
    bytes += align_up(static_cast<size_t>(seq) * rot * sizeof(float), 256) * 2;      // cos/sin
    bytes += align_up(static_cast<size_t>(rgb) * sizeof(float), 256) * 2;            // rgb raw/final
    // decode_tile_core uses [z_denorm][z_post][scratch] inside this region: reserve 2*zbytes
    bytes += align_up(static_cast<size_t>(cfg_.z_channels) * t_lat * h_lat * w_lat * sizeof(float), 256) * 2;
    bytes += align_up(static_cast<size_t>(cfg_.decoder_heads) * seq * seq * sizeof(float), 256);  // scores
    return bytes + 8192;
}

bool VideoVaeDecoderXpu::stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer) return fail(err, "null device buffer");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    im->wt.set_arena(device_buffer, device_bytes);
    im->wt.used = 0;
    im->wt.t.clear();
    for (auto& kv : im->wt.host) {
        if (!im->wt.plan(kv.first, kv.second.size(), err)) { im->wt.set_arena(nullptr, 0); return false; }
    }
    im->weight_bytes = im->wt.used;
    if (im->wt.used > device_bytes) return fail(err, "device buffer smaller than weights");
    if (!video_resolve(im->wt, cfg_, im->vt, err)) return false;
    if (!upload_all(q, im->wt, err)) return false;
    q.wait();
    if (env_int("P15_VERBOSE", 0)) {
        // debug: show "rb.0.1.d0.c1w" first values and rb.0.0.d0.c1w
        for (const char* nm : {"rb.0.0.d0.c1w", "rb.0.1.d0.c1w"}) {
            const float* p = im->wt.get(nm);
            if (!p) { std::fprintf(stderr, "%s: missing\n", nm); continue; }
            float tmp[4];
            q.memcpy(tmp, p, 16).wait();
            std::fprintf(stderr, "%s @%p: %g %g %g %g\n", nm, (const void*)p, tmp[0], tmp[1], tmp[2], tmp[3]);
        }
    }
    warena_ = device_buffer;
    q_ = &q;
    staged_ = true;
    return true;
}

void VideoVaeDecoderXpu::release() {
    staged_ = false;
    q_ = nullptr;
    warena_ = nullptr;
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    im->wt.t.clear();
    im->wt.used = 0;
}

// ---------------------------------------------------------------------------
// Video decoder kernel orchestration (single tile, single temporal clip).
// ---------------------------------------------------------------------------
namespace {

struct VideoScratch {
    float* x = nullptr;        // [seq, dim]
    float* xnext = nullptr;    // [seq, dim]
    float* qkv = nullptr;      // [seq, 3*dim] raw proj; q/k/v are views into qkv rows
    float* q = nullptr;        // [seq, dim]
    float* k = nullptr;        // [seq, dim]
    float* v = nullptr;        // [seq, dim]
    float* attn = nullptr;     // [seq, dim]
    float* tmp = nullptr;      // [seq, dim]
    float* ffn = nullptr;      // [seq, 2*inner] (w1 out)
    float* mid = nullptr;      // [seq, inner]
    float* cos = nullptr;      // [seq, rot/2]
    float* sin = nullptr;      // [seq, rot/2]
    float* head = nullptr;     // [seq, dim] per-head qk norm scratch (unused if in-place)
    float* rgb_raw = nullptr;  // [1, 3, t*pt, h*p, w*p]
    float* qk_scale = nullptr; // [head_dim] ones
    float* scores = nullptr;   // [heads, seq, seq] attention scores (oneDNN fast path)
    int64_t seq = 0;
    int64_t bytes = 0;
};

// Allocate the scratch from a device byte range of `bytes`.
bool video_scratch_init(VideoScratch& s, void* base, size_t bytes,
                        int32_t t_lat, int32_t h_lat, int32_t w_lat,
                        const VideoVaeDecoderConfig& cfg, std::string* err) {
    const int64_t kd = cfg.decoder_dim;
    const int32_t suffix = cfg.num_register_tokens + 1;
    const int64_t npatch = static_cast<int64_t>(t_lat) * h_lat * w_lat;
    s.seq = npatch + suffix;
    const int64_t seq = s.seq;
    const int64_t F = cfg.decoder_ffn_inner;
    const int64_t rot = cfg.rope_rot_dim / 2;
    const int64_t rgb = static_cast<int64_t>(cfg.out_channels) * (t_lat * cfg.patch_size_t) *
                        (h_lat * cfg.patch_size) * (w_lat * cfg.patch_size);
    size_t need = 0;
    auto take = [&](size_t nbytes) -> size_t {
        need = align_up(need, 256);
        const size_t off = need;
        need += align_up(nbytes, 256);
        return off;
    };
    const size_t o_x = take(seq * kd * sizeof(float));
    const size_t o_xn = take(seq * kd * sizeof(float));
    const size_t o_qkv = take(seq * 3 * kd * sizeof(float));
    const size_t o_q = take(seq * kd * sizeof(float));
    const size_t o_k = take(seq * kd * sizeof(float));
    const size_t o_v = take(seq * kd * sizeof(float));
    const size_t o_attn = take(seq * kd * sizeof(float));
    const size_t o_tmp = take(seq * kd * sizeof(float));
    const size_t o_ffn = take(seq * 2 * F * sizeof(float));
    const size_t o_mid = take(seq * F * sizeof(float));
    const size_t o_cos = take(seq * rot * sizeof(float));
    const size_t o_sin = take(seq * rot * sizeof(float));
    const size_t o_rgb = take(rgb * sizeof(float));
    const size_t o_rgbf = take(rgb * sizeof(float));
    const size_t o_scores = take(static_cast<size_t>(cfg.decoder_heads) * seq * seq * sizeof(float));
    if (need > bytes) {
        return fail(err, "video workspace too small (need " + std::to_string(need) + " have " + std::to_string(bytes) + ")");
    }
    uint8_t* b = static_cast<uint8_t*>(base);
    s.x = reinterpret_cast<float*>(b + o_x);
    s.xnext = reinterpret_cast<float*>(b + o_xn);
    s.qkv = reinterpret_cast<float*>(b + o_qkv);
    s.q = reinterpret_cast<float*>(b + o_q);
    s.k = reinterpret_cast<float*>(b + o_k);
    s.v = reinterpret_cast<float*>(b + o_v);
    s.attn = reinterpret_cast<float*>(b + o_attn);
    s.tmp = reinterpret_cast<float*>(b + o_tmp);
    s.ffn = reinterpret_cast<float*>(b + o_ffn);
    s.mid = reinterpret_cast<float*>(b + o_mid);
    s.cos = reinterpret_cast<float*>(b + o_cos);
    s.sin = reinterpret_cast<float*>(b + o_sin);
    s.rgb_raw = reinterpret_cast<float*>(b + o_rgb);
    s.scores = reinterpret_cast<float*>(b + o_scores);
    s.bytes = need;
    return true;
}

// q/k/v are stored per-token as [seq, num_heads, head_dim] = [seq, dim] (contiguous).
// The projection qkv_out is [seq, 3*dim] with row layout [q(dim) | k(dim) | v(dim)].
// Split the rows into s.q / s.k / s.v with a simple kernel (copies).
void split_qkv(queue& qsy, const float* qkv, float* q, float* k, float* v,
               int64_t seq, int32_t dim) {
    kernels::for_each_1d(qsy, seq * static_cast<int64_t>(dim) * 3, [=](int64_t g, int64_t) {
        const int64_t r = g / (3 * static_cast<int64_t>(dim));
        const int32_t c = static_cast<int32_t>(g - r * 3 * static_cast<int64_t>(dim));
        const int32_t which = c / dim;
        const int32_t cc = c - which * dim;
        const float val = qkv[g];
        if (which == 0) q[r * dim + cc] = val;
        else if (which == 1) k[r * dim + cc] = val;
        else v[r * dim + cc] = val;
    });
}

// x_embedder: h [seq, dim] from z, then register tokens + zero mask token.
void embed_video_tokens(queue& qsy, const float* z,  // [z_channels, t*h*w] channel-first
                        const VideoTables& vt, const VideoVaeDecoderConfig& cfg,
                        int32_t t, int32_t h, int32_t w, float* out) {
    const int64_t npatch = static_cast<int64_t>(t) * h * w;
    const int32_t dim = cfg.decoder_dim;
    const int32_t C = cfg.z_channels;
    // x [npatch, C] is a transposed view of z [C, npatch] (caller passes x_embedder on
    // transposed rows); we use a dedicated linear over columns: out[p,:] = z[:,p] @ W^T + b
    // Implemented directly via the generic GEMM with a transposed source copy:
    //   rows = npatch, K = C, N = dim; A[p, c] = z[c*npatch + p]
    // We materialise A into `qk` style scratch: use a small kernel that reads transposed.
    // Simplest: use `kernels::launch_x_embedder`-like kernel with transposed source via
    // a generic gather kernel.
    (void)z; (void)out; (void)npatch;
    (void)vt; (void)dim; (void)C;
}

// Generic elementwise (in-place) helpers implemented in kernels header.
}  // namespace

// ---------------------------------------------------------------------------
// Video decoder: per-tile (single spatial tile, single temporal clip) decode.
// ---------------------------------------------------------------------------
namespace {

struct TileCtx {
    queue* q = nullptr;
    const VideoTables* vt = nullptr;
    const VideoVaeDecoderConfig* cfg = nullptr;
    VideoScratch s;
    int32_t t = 0, h = 0, w = 0;
    int64_t npatch = 0;
    int64_t seq = 0;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    xpu_vae_perf_opt::VaePerfOptXpu* vpo = nullptr;  // nullptr -> f32 path only
    void* fp_scratch = nullptr;                     // device USM scratch (BF16 bridge)
    size_t fp_scratch_bytes = 0;
    bool fp_attention = false;                      // use attention_bf16 (flash tiling)
    // Cached bf16 copies of the per-block weights (converted once at prepare),
    // indexed by block.  nullptr -> fall back to the per-call conversion path.
    const __hip_bfloat16* const* fp_qkv_w = nullptr;
    const __hip_bfloat16* const* fp_qkv_b = nullptr;
    const __hip_bfloat16* const* fp_out_w = nullptr;
    const __hip_bfloat16* const* fp_out_b = nullptr;
    const __hip_bfloat16* const* fp_w1 = nullptr;
    const __hip_bfloat16* const* fp_b1 = nullptr;
    const __hip_bfloat16* const* fp_w2 = nullptr;
    const __hip_bfloat16* const* fp_b2 = nullptr;
#endif
};

// gemm_nt() with the optional phase-28 BF16 fast path.
// Tries xpu-vae-perf-opt linear_bf16 when enabled; falls back to the f32
// gemm_nt (oneDNN f32 matmul / scalar kernel) on any failure.
void gemm_nt_fp(TileCtx& c, const float* A, const float* W, const float* bias, float* C,
                int64_t M, int32_t K, int32_t N,
                const __hip_bfloat16* W_bf = nullptr, const __hip_bfloat16* b_bf = nullptr) {
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    if (c.vpo && c.vpo->fast_path_enabled() && c.fp_scratch) {
        std::string ferr;
        bool ran = false;
        if (W_bf && b_bf)
            ran = gemm_nt_bf16_cached(*c.vpo, *c.q, A, W_bf, b_bf, C, M, K, N,
                                      c.fp_scratch, c.fp_scratch_bytes, &ferr);
        else
            ran = gemm_nt_bf16_fastpath(*c.vpo, *c.q, A, W, bias, C, M, K, N,
                                        c.fp_scratch, c.fp_scratch_bytes, &ferr);
        if (ran) {
            if (verbose_enabled()) {
                static long hits = 0; ++hits;
                if (hits == 1 || (hits % 100) == 0)
                    std::fprintf(stderr, "vae fastpath taken (hit %ld M=%lld K=%d N=%d)\n",
                                 hits, (long long)M, K, N);
            }
            return;
        }
        if (verbose_enabled()) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "vae fastpath fallback: %s\n", ferr.c_str());
            }
        }
    }
#endif
    gemm_nt(*c.q, A, W, bias, C, M, K, N);
}

// Run the 36-block transformer on s.x [seq, dim] in place.
void run_video_blocks(TileCtx& c) {
    queue& q = *c.q;
    const VideoVaeDecoderConfig& cfg = *c.cfg;
    const VideoTables& vt = *c.vt;
    const int32_t dim = cfg.decoder_dim, heads = cfg.decoder_heads, hd = cfg.decoder_head_dim;
    const int32_t F = cfg.decoder_ffn_inner, rot = cfg.rope_rot_dim;
    const int64_t seq = c.seq;
    const int32_t num_patches = static_cast<int32_t>(c.npatch);
    const int32_t suffix = cfg.num_register_tokens + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // phase 28 debug: optional per-stage wall timing (block 0 only; serialises).
    const bool st_timing = env_int("P15_STAGE_TIMING", 0) != 0;
    double st_prev = 0;
    auto st_mark = [&](const char* nm, int32_t l) {
        if (!st_timing || (l != 0 && l != 1)) return;
        q.wait();
        const double e = elapsed_ms();
        std::fprintf(stderr, "  stage l=%d %-18s %8.2f ms\n", l, nm, e - st_prev);
        st_prev = e;
    };

    // 3D RoPE cos/sin for the tile sequence
    kernels::build_rope_cos_sin(q, c.s.cos, c.s.sin, c.t, c.h, c.w, suffix, rot, cfg.rope_theta);
    vlog("rope built seq=%lld", static_cast<long long>(seq));
    st_prev = elapsed_ms();

    for (int32_t l = 0; l < cfg.decoder_layers; ++l) {
        const VideoBlock& b = vt.blocks[static_cast<size_t>(l)];
        // (1) qkv = rmsnorm(x, norm1, eps) @ to_qkv^T + b   -> s.qkv [seq, 3*dim]
        // phase 28 fix: the scalar launch_rmsnorm_linear reference (rows*3*dim
        // work-items, each looping 2*dim -> ~390 ms per block at seq=1797) was
        // run unconditionally and then recomputed via the fast path.  When the
        // oneDNN path is on, skip the scalar reference entirely; it is only the
        // fallback for P15_NO_ONEDNN / oneDNN failure.
        if (!onednn_enabled()) {
            kernels::launch_rmsnorm_linear(q, c.s.x, b.norm1, cfg.rms_eps, b.qkv_w, b.qkv_b,
                                           c.s.qkv, seq, dim, 3 * dim);
        }
        // fallback path when oneDNN is off: launch_rmsnorm_linear is the reference (slow but correct).
        // If oneDNN is on, replace with rmsnorm (into tmp) + gemm_nt (fast).
        if (onednn_enabled()) {
            // recompute via fast path: RMSNorm (no mean centering) into tmp, then GEMM
            kernels::launch_rms_norm(q, c.s.x, b.norm1, c.s.tmp, seq, dim, cfg.rms_eps);
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
            gemm_nt_fp(c, c.s.tmp, b.qkv_w, b.qkv_b, c.s.qkv, seq, dim, 3 * dim,
                       c.fp_qkv_w ? c.fp_qkv_w[l] : nullptr, c.fp_qkv_b ? c.fp_qkv_b[l] : nullptr);
#else
            gemm_nt_fp(c, c.s.tmp, b.qkv_w, b.qkv_b, c.s.qkv, seq, dim, 3 * dim);
#endif
        }
        st_mark("qkv_gemm", l);
        // split into q, k, v [seq, dim]: vendor layout is view(seq, heads, 3*head_dim) then
        // chunk(3, dim=-1) -> per-head interleaved [q64 | k64 | v64]
        kernels::launch_split_qkv_interleaved(q, c.s.qkv, c.s.q, c.s.k, c.s.v, seq, heads, hd);
        st_mark("split_qkv", l);
        if (const char* vd = std::getenv("P15_VID_DUMP")) {
            if (l == 0) {
                auto dmp = [&](const char* nm, const float* dv, int32_t n1, int32_t n2) {
                    const size_t nn = static_cast<size_t>(n1) * n2;
                    float* pinned = sycl::malloc_host<float>(nn, q);
                    q.memcpy(pinned, dv, nn * sizeof(float)); q.wait();
                    std::ofstream f(std::string(vd) + "/" + nm + ".bin", std::ios::binary);
                    char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d\n", n1, n2);
                    f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
                    sycl::free(pinned, q);
                };
                dmp("v_qkv0", c.s.qkv, static_cast<int32_t>(seq), 3 * dim);
                dmp("v_q0", c.s.q, static_cast<int32_t>(seq), dim);
                dmp("v_k0", c.s.k, static_cast<int32_t>(seq), dim);
            }
        }
        // (2) per-head RMSNorm + split-half 3D RoPE in place on q and k
        kernels::launch_rmsnorm_qk_rope(q, c.s.q, c.s.k, vt.qk_norm_scale, c.s.cos, c.s.sin,
                                        seq, heads, hd, rot, cfg.qk_norm_eps);
        st_mark("qk_rope", l);
        if (const char* vd = std::getenv("P15_VID_DUMP")) {
            if (l == 0) {
                auto dmp = [&](const char* nm, const float* dv, int32_t n1, int32_t n2) {
                    const size_t nn = static_cast<size_t>(n1) * n2;
                    float* pinned = sycl::malloc_host<float>(nn, q);
                    q.memcpy(pinned, dv, nn * sizeof(float)); q.wait();
                    std::ofstream f(std::string(vd) + "/" + nm + ".bin", std::ios::binary);
                    char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d\n", n1, n2);
                    f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
                    sycl::free(pinned, q);
                };
                dmp("v_qr0", c.s.q, static_cast<int32_t>(seq), dim);
                dmp("v_kr0", c.s.k, static_cast<int32_t>(seq), dim);
            }
        }
        // (3) bidirectional attention (no causal mask) -> s.attn [seq, dim]
        //     phase 28: if enabled, first try the xpu-vae-perf-opt
        //     attention_bf16 (flash-style tiling; avoids the 413 MB f32 scores
        //     buffer that makes the f32 path memory-bound).  Falls back to the
        //     Phase-15 oneDNN batched matmul + softmax rows, then scalar.
        bool fast_attn = false;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        if (c.fp_attention && c.vpo && c.vpo->fast_path_enabled() && c.fp_scratch) {
            // bf16 conversion buffers: [q | k | v | out] each seq*dim bf16
            const size_t n_qkv = static_cast<size_t>(seq) * dim;
            const size_t per = align_up(n_qkv * sizeof(__hip_bfloat16), 256);
            const size_t need = per * 4 + align_up(vpo::VaePerfOptXpu::attention_workspace_bytes(
                                                      static_cast<int32_t>(seq), static_cast<int32_t>(seq),
                                                      heads, hd), 256) + 256;
            if (c.fp_scratch_bytes >= need) {
                uint8_t* b = static_cast<uint8_t*>(c.fp_scratch);
                __hip_bfloat16* q_bf = reinterpret_cast<__hip_bfloat16*>(b);
                __hip_bfloat16* k_bf = reinterpret_cast<__hip_bfloat16*>(b + per);
                __hip_bfloat16* v_bf = reinterpret_cast<__hip_bfloat16*>(b + 2 * per);
                __hip_bfloat16* o_bf = reinterpret_cast<__hip_bfloat16*>(b + 3 * per);
                size_t ws_off = 4 * per;
                ws_off = align_up(ws_off, 256);
                void* aws = b + ws_off;
                size_t aws_bytes = c.fp_scratch_bytes - ws_off;
                std::string aerr;
                if (c.vpo->f32_to_bf16_dev(q, c.s.q, q_bf, static_cast<int64_t>(n_qkv), &aerr) &&
                    c.vpo->f32_to_bf16_dev(q, c.s.k, k_bf, static_cast<int64_t>(n_qkv), &aerr) &&
                    c.vpo->f32_to_bf16_dev(q, c.s.v, v_bf, static_cast<int64_t>(n_qkv), &aerr) &&
                    c.vpo->attention_bf16(q, q_bf, k_bf, v_bf, o_bf,
                                          static_cast<int32_t>(seq), static_cast<int32_t>(seq),
                                          heads, hd, /*causal=*/false, &aerr, aws, aws_bytes) &&
                    c.vpo->bf16_to_f32_dev(q, o_bf, c.s.attn, static_cast<int64_t>(n_qkv), &aerr)) {
                    fast_attn = true;
                } else if (verbose_enabled()) {
                    static bool warned = false;
                    if (!warned) { warned = true;
                        std::fprintf(stderr, "attention_bf16 fastpath fallback: %s\n", aerr.c_str()); }
                }
            }
        }
#endif
        if (!fast_attn && dnnl_attn_scores(q, c.s.q, c.s.k, c.s.scores, seq, heads, hd, scale)) {
            kernels::launch_softmax_rows(q, c.s.scores, static_cast<int64_t>(heads) * seq,
                                         static_cast<int32_t>(seq), scale);
            fast_attn = dnnl_attn_pv(q, c.s.scores, c.s.v, c.s.attn, seq, heads, hd);
        }
        if (!fast_attn)
            kernels::launch_attn_bidir(q, c.s.q, c.s.k, c.s.v, c.s.attn, seq, heads, hd, scale);
        st_mark("attention", l);
        if (const char* vd = std::getenv("P15_VID_DUMP")) {
            if (l == 0) {
                const size_t nn = static_cast<size_t>(seq) * dim;
                float* pinned = sycl::malloc_host<float>(nn, q);
                q.memcpy(pinned, c.s.attn, nn * sizeof(float)); q.wait();
                std::ofstream f(std::string(vd) + "/v_attn0.bin", std::ios::binary);
                char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%lld %d\n", (long long)seq, dim);
                f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
                sycl::free(pinned, q);
            }
        }
        // (4) out-proj with scaled residual: x = x + scale1 * (attn @ out_w^T + out_b)
        //     compute out-proj into s.tmp, then residual addcmul into s.xnext.
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        gemm_nt_fp(c, c.s.attn, b.out_w, b.out_b, c.s.tmp, seq, dim, dim,
                   c.fp_out_w ? c.fp_out_w[l] : nullptr, c.fp_out_b ? c.fp_out_b[l] : nullptr);
#else
        gemm_nt_fp(c, c.s.attn, b.out_w, b.out_b, c.s.tmp, seq, dim, dim);
#endif
        kernels::launch_residual_scaled(q, c.s.x, c.s.tmp, b.scale1, c.s.xnext, seq, dim);
        st_mark("out_gemm_resid", l);
        // (5) FFN: pre-norm rmsnorm(xnext, norm2) -> w1 -> swiglu -> w2 -> residual scale2
        kernels::launch_rms_norm(q, c.s.xnext, b.norm2, c.s.tmp, seq, dim, cfg.rms_eps);
        st_mark("rms_norm2", l);
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        gemm_nt_fp(c, c.s.tmp, b.w1, b.b1, c.s.ffn, seq, dim, 2 * F,
                   c.fp_w1 ? c.fp_w1[l] : nullptr, c.fp_b1 ? c.fp_b1[l] : nullptr);
#else
        gemm_nt_fp(c, c.s.tmp, b.w1, b.b1, c.s.ffn, seq, dim, 2 * F);
#endif
        st_mark("w1_gemm", l);
        kernels::launch_swiglu_act(q, c.s.ffn, c.s.mid, seq, F);
        st_mark("swiglu_act", l);
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
        gemm_nt_fp(c, c.s.mid, b.w2, b.b2, c.s.ffn, seq, F, dim,
                   c.fp_w2 ? c.fp_w2[l] : nullptr, c.fp_b2 ? c.fp_b2[l] : nullptr);  // reuse ffn[0:seq*dim] as w2 out
#else
        gemm_nt_fp(c, c.s.mid, b.w2, b.b2, c.s.ffn, seq, F, dim);  // reuse ffn[0:seq*dim] as w2 out
#endif
        st_mark("w2_gemm", l);
        kernels::launch_residual_scaled(q, c.s.xnext, c.s.ffn, b.scale2, c.s.x, seq, dim);
        st_mark("resid2", l);
        if (const char* vd = std::getenv("P15_VID_DUMP")) {
            if (l == 0 || l == 1 || l == 35) {
                const size_t nn = static_cast<size_t>(seq) * dim;
                float* pinned = sycl::malloc_host<float>(nn, q);
                q.memcpy(pinned, c.s.x, nn * sizeof(float));
                q.wait();
                std::ofstream f(std::string(vd) + "/v_blk" + std::to_string(l) + ".bin", std::ios::binary);
                char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%lld %d\n", (long long)seq, dim);
                f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
                sycl::free(pinned, q);
            }
        }
        if (verbose_enabled() && (l % 6 == 5 || l == cfg.decoder_layers - 1))
            vlog("video block %d done", l);
        // phase 28 debug: per-block wall timing (serialises the queue; opt-in)
        if (env_int("P15_BLOCK_WAIT", 0)) q.wait();
    }
    // norm_out LayerNorm (affine weight+bias) into s.tmp, then proj_out into s.ffn (reuse)
    q.wait(); vlog("pre norm_out wait");
    kernels::launch_layer_norm(q, c.s.x, vt.norm_out_w, vt.norm_out_b, c.s.tmp, seq, dim, cfg.ln_eps);
    q.wait(); vlog("norm_out done");
    (void)num_patches;
}

// Build RGB [1,3,t*pt,h*p,w*p] raw (pre-Imagenet) from s.tmp [seq, dim] with proj_out.
void run_video_proj_out(TileCtx& c, float* rgb_raw) {
    queue& q = *c.q;
    const VideoVaeDecoderConfig& cfg = *c.cfg;
    const VideoTables& vt = *c.vt;
    const int32_t dim = cfg.decoder_dim;
    const int32_t pd = vt.patch_dim;
    // proj_out linear on the first num_patches rows only: [npatch, dim] -> [npatch, pd]
    // into s.ffn (reused as a flat buffer; needs npatch*pd floats -- not in scratch, so
    // do the linear and unpatchify in one kernel).
    kernels::launch_proj_out_unpatchify_finalize(q, c.s.tmp, vt.proj_w, vt.proj_b, rgb_raw,
                                                 1, static_cast<int32_t>(c.npatch), dim,
                                                 cfg.out_channels, cfg.patch_size_t, cfg.patch_size,
                                                 c.t, c.h, c.w, /*finalize=*/false);
    q.wait(); vlog("proj_out written");
}

// Fill the token sequence s.x from the normalized+post_quant_conv z tile:
//   z_in [z_channels, t*h*w] channel-first f32 already denormalized+convolved ->
//   transpose -> [npatch, z] -> x_embedder -> rows [0,npatch); register tokens; zero row.
void fill_tokens(TileCtx& c, const float* z_post) {
    queue& q = *c.q;
    const VideoVaeDecoderConfig& cfg = *c.cfg;
    const VideoTables& vt = *c.vt;
    const int32_t dim = cfg.decoder_dim;
    const int32_t npatch = static_cast<int32_t>(c.npatch);
    // transpose [z, npatch] -> s.tmp [npatch, z]  (tmp is [seq,dim], big enough)
    kernels::launch_transpose_cn(q, z_post, c.s.tmp, cfg.z_channels, c.npatch);
    // x_embedder: rows [0,npatch) = tmp @ x_emb_w^T + x_emb_b ; register tokens; zero row.
    kernels::launch_x_embedder(q, c.s.tmp, vt.x_emb_w, vt.x_emb_b, vt.reg_tok, c.s.x,
                               npatch, cfg.z_channels, dim, cfg.num_register_tokens);
    vlog("x_embedder tokens=%d dim=%d", npatch, dim);
}

}  // namespace

// Decode one tile, one temporal clip (NO spatial tiling, NO temporal chunk plan):
//   d_z: [1, z_channels, t_lat, h_lat, w_lat] normalized latents (f32, NCHW).
//   d_rgb_raw: [1, 3, t_lat*4, h_lat*16, w_lat*16] raw (pre-Imagenet) f32.
namespace {
// Core tile decode: [1, z, t, h, w] normalized latents -> raw [3, t*4, h*16, w*16].
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
// phase 28: optional BF16 fast-path context (nullptr -> pure f32 baseline).
struct VideoFpCtx {
    xpu_vae_perf_opt::VaePerfOptXpu* vpo = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    bool fp_attention = false;
    // Cached bf16 per-block weights (nullptr arrays -> per-call conversion).
    std::vector<const __hip_bfloat16*> qkv_w, qkv_b, out_w, out_b, w1, b1, w2, b2;
};
#else
struct VideoFpCtx {};
#endif

bool decode_tile_core(queue& q, const VideoTables& vt, const VideoVaeDecoderConfig& cfg,
                      const float* d_z, float* d_rgb_raw, int32_t t_lat, int32_t h_lat,
                      int32_t w_lat, void* d_workspace, size_t workspace_bytes,
                      std::string* err, const VideoFpCtx* fp = nullptr) {
    if (t_lat <= 0 || h_lat <= 0 || w_lat <= 0) return fail(err, "bad shape");
    const int64_t thw = static_cast<int64_t>(t_lat) * h_lat * w_lat;
    const int64_t z_elems = static_cast<int64_t>(cfg.z_channels) * thw;
    const int32_t npatch = static_cast<int32_t>(thw);
    const int32_t suffix = cfg.num_register_tokens + 1;
    const int64_t seq = npatch + suffix;

    // workspaces: a persistent "prefix" arena for z intermediates + the video scratch.
    // The caller workspace is split: [z_denorm z_elems][z_post z_elems][scratch...]
    const size_t zbytes = align_up(static_cast<size_t>(z_elems) * sizeof(float), 256);
    uint8_t* ws = static_cast<uint8_t*>(d_workspace);
    float* z_denorm = reinterpret_cast<float*>(ws + 0 * zbytes);
    float* z_post = reinterpret_cast<float*>(ws + 1 * zbytes);
    uint8_t* scratch_base = ws + 2 * zbytes;
    if (workspace_bytes < 2 * zbytes) return fail(err, "workspace too small for z buffers");
    const size_t scratch_bytes = workspace_bytes - 2 * zbytes;

    TileCtx c;
    c.q = &q; c.vt = &vt; c.cfg = &cfg;
    c.t = t_lat; c.h = h_lat; c.w = w_lat; c.npatch = thw; c.seq = seq;
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    if (fp) {
        c.vpo = fp->vpo; c.fp_scratch = fp->scratch; c.fp_scratch_bytes = fp->scratch_bytes;
        c.fp_attention = fp->fp_attention;
        if (!fp->qkv_w.empty()) {
            c.fp_qkv_w = fp->qkv_w.data(); c.fp_qkv_b = fp->qkv_b.data();
            c.fp_out_w = fp->out_w.data(); c.fp_out_b = fp->out_b.data();
            c.fp_w1 = fp->w1.data(); c.fp_b1 = fp->b1.data();
            c.fp_w2 = fp->w2.data(); c.fp_b2 = fp->b2.data();
        }
    }
#endif
    (void)fp;
    if (!video_scratch_init(c.s, scratch_base, scratch_bytes, t_lat, h_lat, w_lat, cfg, err))
        return false;

    const char* vdump = std::getenv("P15_VID_DUMP");
    auto vdumpf = [&](const char* name, const float* dev, int32_t nch, int32_t len) {
        if (!vdump) return;
        const size_t nn = static_cast<size_t>(nch) * len;
        float* pinned = sycl::malloc_host<float>(nn, q);
        q.memcpy(pinned, dev, nn * sizeof(float));
        q.wait();
        std::ofstream f(std::string(vdump) + "/" + name + ".bin", std::ios::binary);
        char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d\n", nch, len);
        f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
        sycl::free(pinned, q);
    };
    reset_clock();
    // (1) denormalize: z * std[c] + mean[c]  (channel-first [z, thw])
    kernels::launch_denormalize_latents(q, d_z, vt.lat_mean, vt.lat_std, z_denorm,
                                        1, cfg.z_channels, static_cast<int32_t>(thw));
    vlog("video denormalize z=%d thw=%lld", cfg.z_channels, static_cast<long long>(thw));
    // (2) post_quant_conv 1x1x1: [B, z_in, thw] -> [B, z_out, thw]
    //     Weight shape [z_out, z_in, 1,1,1] = [z, z] row-major.
    kernels::launch_conv3d_1x1x1(q, z_denorm, vt.post_qc_w, vt.post_qc_b, z_post,
                                 1, cfg.z_channels, cfg.z_channels, static_cast<int32_t>(thw));
    vlog("post_quant_conv");
    q.wait();
    vdumpf("v_zpost", z_post, cfg.z_channels, static_cast<int32_t>(thw));
    // (3) tokens: transpose + x_embedder + register tokens + zero mask token
    fill_tokens(c, z_post);
    q.wait();
    vdumpf("v_embed", c.s.x, static_cast<int32_t>(seq), cfg.decoder_dim);
    // (4) 36 transformer blocks
    run_video_blocks(c);
    q.wait();
    vdumpf("v_out", c.s.x, static_cast<int32_t>(seq), cfg.decoder_dim);
    // (5) proj_out + unpatchify -> rgb_raw (pre-Imagenet)
    run_video_proj_out(c, d_rgb_raw);
    q.wait();
    vlog("video tile done t=%d h=%d w=%d seq=%lld", t_lat, h_lat, w_lat, static_cast<long long>(seq));
    return true;
}
}  // namespace

#ifdef XPU_AV_VD_USE_VAE_FASTPATH
bool VideoVaeDecoderXpu::Impl::fastpath_prepare(queue& q, const VideoVaeDecoderConfig& cfg,
                                                std::string* err) {
    return fastpath_prepare_impl(q, cfg, err);
}
bool VideoVaeDecoderXpu::Impl::fastpath_ctx(queue& q, const VideoVaeDecoderConfig& cfg,
                                            std::string* err, void* fp_ctx_out) {
    VideoFpCtx* out = static_cast<VideoFpCtx*>(fp_ctx_out);
    if (!fastpath_prepare(q, cfg, err)) return false;
    out->vpo = &vpo;
    out->scratch = fp_scratch;
    out->scratch_bytes = fp_scratch_bytes;
    out->fp_attention = true;  // attention_bf16 flash tiling enabled with the fast path
    const size_t L = fp_blocks.size();
    out->qkv_w.resize(L); out->qkv_b.resize(L);
    out->out_w.resize(L); out->out_b.resize(L);
    out->w1.resize(L); out->b1.resize(L);
    out->w2.resize(L); out->b2.resize(L);
    for (size_t i = 0; i < L; ++i) {
        const FpBlock& fb = fp_blocks[i];
        out->qkv_w[i] = fb.qkv_w; out->qkv_b[i] = fb.qkv_b;
        out->out_w[i] = fb.out_w; out->out_b[i] = fb.out_b;
        out->w1[i] = fb.w1; out->b1[i] = fb.b1;
        out->w2[i] = fb.w2; out->b2[i] = fb.b2;
    }
    return true;
}
#endif

bool VideoVaeDecoderXpu::decode_tile_raw(const float* d_z, float* d_rgb_raw,
                                         int32_t t_lat, int32_t h_lat, int32_t w_lat,
                                         void* d_workspace, size_t workspace_bytes,
                                         std::string* err) {
    if (!staged_) return fail(err, "not staged");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    VideoFpCtx fp{};
    if (cfg_.use_vae_fastpath) {
        if (!im->fastpath_ctx(*q_, cfg_, err, &fp)) return false;
        return decode_tile_core(*q_, im->vt, cfg_, d_z, d_rgb_raw, t_lat, h_lat, w_lat,
                                d_workspace, workspace_bytes, err, &fp);
    }
#endif
    return decode_tile_core(*q_, im->vt, cfg_, d_z, d_rgb_raw, t_lat, h_lat, w_lat,
                            d_workspace, workspace_bytes, err);
}

// ---------------------------------------------------------------------------
// decode_chunk / decode_chunk_final: single tile, single clip, no tiling.
//   d_z [1, 24, t, h_lat, w_lat] -> rgb [1, 3, t*4, h_lat*16, w_lat*16]
// ---------------------------------------------------------------------------
bool VideoVaeDecoderXpu::decode_chunk(const float* d_z, float* d_rgb_raw, int32_t t, int32_t h_lat,
                                      int32_t w_lat, void* d_workspace, size_t workspace_bytes,
                                      std::string* err) {
    return decode_tile_raw(d_z, d_rgb_raw, t, h_lat, w_lat, d_workspace, workspace_bytes, err);
}

bool VideoVaeDecoderXpu::decode_chunk_final(const float* d_z, float* d_rgb_out, int32_t t,
                                            int32_t h_lat, int32_t w_lat, void* d_workspace,
                                            size_t workspace_bytes, std::string* err) {
    // raw in a temporary device buffer, then finalize into d_rgb_out
    if (!staged_) return fail(err, "not staged");
    queue& q = *q_;
    const int64_t n = static_cast<int64_t>(3) * (static_cast<int64_t>(t) * cfg_.patch_size_t) *
                      (h_lat * cfg_.patch_size) * (w_lat * cfg_.patch_size);
    float* raw = static_cast<float*>(sycl::malloc_device<float>(static_cast<size_t>(n), q));
    if (!raw) return fail(err, "malloc_device raw failed");
    const bool ok = decode_tile_raw(d_z, raw, t, h_lat, w_lat, d_workspace, workspace_bytes, err);
    if (ok) {
        const int64_t chan = n / 3;
        kernels::launch_finalize_rgb(q, raw, d_rgb_out, n, 0, chan);
        q.wait();
    }
    sycl::free(raw, q);
    return ok;
}

// ---------------------------------------------------------------------------
// decode(): vendor-faithful full decode (spatial tiling + temporal chunking).
// Mirrors MiniMaxH3VideoVAE.tiled_decode() per chunk + decode_temporal().
// ---------------------------------------------------------------------------
namespace {

// copy frame range [src_f0, src_f0+nframes) from src [C, src_stride_frames, hw] to dst
// [C, nframes_max, hw] at dst_f0.
void copy_frames(queue& q, const float* src, int32_t src_f0, float* dst, int32_t dst_f0,
                 int32_t C, int32_t nframes, int64_t hw, int32_t src_stride_frames,
                 int32_t dst_stride_frames) {
    kernels::for_each_1d(q, static_cast<int64_t>(C) * nframes * hw, [=](int64_t g, int64_t) {
        const int64_t f = (g / hw) % nframes;
        const int64_t c = g / (static_cast<int64_t>(nframes) * hw);
        const int64_t rem = g - (c * nframes + f) * hw;
        dst[(c * dst_stride_frames + dst_f0 + f) * hw + rem] =
            src[(c * src_stride_frames + src_f0 + f) * hw + rem];
    });
}

// blend frame axis: for f in [0,E): b[c, b_f0+f, :] = a[c, a_f0 + f, :]*(1-f/E) + b[...]*(f/E)
void blend_frames(queue& q, float* b, int32_t b_f0, int32_t b_stride, const float* a, int32_t a_f0,
                  int32_t a_stride, int32_t C, int64_t hw, int32_t E) {
    const float invE = 1.0f / static_cast<float>(std::max(1, E));
    kernels::for_each_1d(q, static_cast<int64_t>(C) * E * hw, [=](int64_t g, int64_t) {
        const int64_t c = g / (static_cast<int64_t>(E) * hw);
        const int64_t rem = g - c * static_cast<int64_t>(E) * hw;
        const int64_t f = rem / hw;
        const int64_t i = rem - f * hw;
        const float wa = 1.0f - static_cast<float>(f) * invE;
        const float wb = static_cast<float>(f) * invE;
        const float av = a[(c * a_stride + a_f0 + f) * hw + i];
        float& bv = b[(c * b_stride + b_f0 + f) * hw + i];
        bv = av * wa + bv * wb;
    });
}

}  // namespace

bool VideoVaeDecoderXpu::decode(const float* d_z, float* d_rgb_out, int32_t t_lat, int32_t h_lat,
                                int32_t w_lat, void* d_workspace, size_t workspace_bytes,
                                std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (t_lat <= 0 || h_lat <= 0 || w_lat <= 0) return fail(err, "bad shape");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    const VideoVaeDecoderConfig& cfg = cfg_;
    const VideoTables& vt = im->vt;
    queue& q = *q_;
    TemporalPlan tp = make_temporal_plan(cfg);
    const int32_t frames = decode_output_frames(t_lat);
    const int32_t H = h_lat * cfg.vae_ratio, W = w_lat * cfg.vae_ratio;
    const int64_t hw = static_cast<int64_t>(H) * W;
    const int64_t yx = static_cast<int64_t>(h_lat) * w_lat;
    const int32_t clip_t = tp.tokens_chunk_size + tp.token_overlap;  // 7
    const int32_t F_raw = clip_t * cfg.vae_ratio_t;                  // 28
    const int32_t split_count = (cfg.token_drop > 0 ? 1 : 0) + 1;   // 2
    const int32_t chunk_dec = tp.tokens_chunk_size * cfg.vae_ratio_t;  // 20
    reset_clock();

#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    // phase 28: if the BF16 fast path is requested, prepare the manager + bridge
    // scratch once.  Failure is non-fatal here: the per-op helper falls back to
    // the f32 path when the manager is not ready.
    VideoFpCtx fp{};
    const VideoFpCtx* fpp = nullptr;
    if (cfg.use_vae_fastpath) {
        if (im->fastpath_ctx(q, cfg, err, &fp)) fpp = &fp;
    }
#endif

    // ---------------- still path (t_lat == 1) -----------------------------------------
    if (t_lat == 1) {
        // vendor: decode z.repeat(tokens_chunk_size) and keep frame_pre_padding only.
        const int32_t tc = tp.tokens_chunk_size;
        const int32_t fpk = tp.frame_pre_padding;  // 3
        float* zrep = static_cast<float*>(sycl::malloc_device<float>(
            static_cast<size_t>(cfg.z_channels) * tc * yx, q));
        kernels::launch_repeat_frames(q, d_z, zrep, cfg.z_channels, 1, tc, yx);
        q.wait();
        const size_t tscratch = plan_workspace_bytes_tile(1, tc, h_lat, w_lat);
        float* tscratch_buf = reinterpret_cast<float*>(sycl::malloc_device<uint8_t>(tscratch, q));
        const int64_t raw_n = static_cast<int64_t>(3) * tc * cfg.patch_size_t *
                              (h_lat * cfg.patch_size) * (w_lat * cfg.patch_size);
        float* raw = static_cast<float*>(sycl::malloc_device<float>(static_cast<size_t>(raw_n), q));
        bool ok = decode_tile_core(q, vt, cfg, zrep, raw, tc, h_lat, w_lat, tscratch_buf, tscratch, err
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
                                   , fpp
#endif
        );
        if (ok) {
            const int64_t th = static_cast<int64_t>(h_lat) * cfg.patch_size;
            const int64_t tw = static_cast<int64_t>(w_lat) * cfg.patch_size;
            const int64_t src_hw = th * tw;
            for (int32_t c = 0; c < 3; ++c) {
                const float* s = raw + (static_cast<int64_t>(c) * tc * cfg.vae_ratio_t + fpk) * src_hw;
                kernels::launch_finalize_channel(q, s, d_rgb_out + static_cast<int64_t>(c) * hw, c, hw);
            }
            q.wait();
            vlog("still decode frames=1 H=%d W=%d", H, W);
        }
        sycl::free(zrep, q);
        sycl::free(tscratch_buf, q);
        sycl::free(raw, q);
        return ok;
    }

    // ---------------- multi-frame: temporal chunk plan --------------------------------
    int32_t pad_tokens = 0, num_chunks = 0;
    decode_temporal_chunks(t_lat, cfg, tp, pad_tokens, num_chunks);
    const int32_t zt = t_lat + pad_tokens;
    float* d_zpad = nullptr;
    if (pad_tokens > 0) {
        d_zpad = static_cast<float*>(sycl::malloc_device<float>(
            static_cast<size_t>(cfg.z_channels) * zt * yx, q));
        kernels::launch_slice_frames(q, d_z, d_zpad, cfg.z_channels, 0, t_lat, t_lat, zt, yx);
        kernels::for_each_1d(q, static_cast<int64_t>(cfg.z_channels) * pad_tokens * yx, [=](int64_t g, int64_t) {
            const int64_t t = (g / yx) % pad_tokens;
            const int64_t c = g / (static_cast<int64_t>(pad_tokens) * yx);
            const int64_t rem = g - (c * pad_tokens + t) * yx;
            d_zpad[(c * zt + t_lat + t) * yx + rem] = d_z[(c * t_lat + (t_lat - 1)) * yx + rem];
        });
        q.wait();
    } else {
        d_zpad = const_cast<float*>(d_z);
    }

    if (const char* vd = std::getenv("P15_VID_DUMP")) {
        q.wait();
        const size_t nn = static_cast<size_t>(cfg.z_channels) * zt * yx;
        float* pinned = sycl::malloc_host<float>(nn, q);
        q.memcpy(pinned, d_zpad, nn * sizeof(float)); q.wait();
        std::ofstream f(std::string(vd) + "/v_dbg_zpad.bin", std::ios::binary);
        char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d %lld\n", cfg.z_channels, zt, (long long)yx);
        f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
        sycl::free(pinned, q);
    }
    // ---- spatial tile plan ----
    std::vector<int32_t> ys, yl, yov, xs, xl, xov;
    split_tiles(H, cfg.tile_size, cfg.tile_overlap_min, cfg.vae_ratio, ys, yl, yov);
    split_tiles(W, cfg.tile_size, cfg.tile_overlap_min, cfg.vae_ratio, xs, xl, xov);
    const int32_t ny = static_cast<int32_t>(ys.size()), nx = static_cast<int32_t>(xs.size());
    const int32_t yov_max = yov.empty() ? 0 : *std::max_element(yov.begin(), yov.end());
    const int32_t xov_max = xov.empty() ? 0 : *std::max_element(xov.begin(), xov.end());
    int32_t th_max = 0, tw_max = 0;
    for (int32_t i = 0; i < ny; ++i) th_max = std::max(th_max, yl[static_cast<size_t>(i)]);
    for (int32_t j = 0; j < nx; ++j) tw_max = std::max(tw_max, xl[static_cast<size_t>(j)]);
    th_max = std::min(th_max, H); tw_max = std::min(tw_max, W);
    const int32_t thl_max = th_max / cfg.vae_ratio, twl_max = tw_max / cfg.vae_ratio;

    // ---- workspace layout (bump arena) ----
    size_t need = 0;
    auto take = [&](size_t nb) -> size_t {
        need = align_up(need, 256);
        const size_t o = need;
        need += align_up(nb, 256);
        return o;
    };
    const size_t o_strip = take(static_cast<size_t>(3) * F_raw * yov_max * W * sizeof(float));
    const size_t o_strip2 = take(static_cast<size_t>(3) * F_raw * yov_max * W * sizeof(float));  // ping-pong
    const size_t o_left = take(static_cast<size_t>(3) * F_raw * th_max * xov_max * sizeof(float));
    const size_t o_tile = take(static_cast<size_t>(3) * F_raw * th_max * tw_max * sizeof(float));
    const size_t o_raw = take(static_cast<size_t>(3) * clip_t * cfg.vae_ratio_t * th_max * tw_max * sizeof(float));
    const size_t o_zclip = take(static_cast<size_t>(cfg.z_channels) * clip_t * h_lat * w_lat * sizeof(float));
    const size_t o_ztile = take(static_cast<size_t>(cfg.z_channels) * clip_t * thl_max * twl_max * sizeof(float));
    const size_t o_scratch = take(plan_workspace_bytes_tile(1, clip_t, thl_max, twl_max));
    const size_t o_chunk = take(static_cast<size_t>(3) * F_raw * hw * sizeof(float));
    const size_t o_overlap = take(static_cast<size_t>(3) * chunk_dec * hw * sizeof(float));
    if (workspace_bytes < need)
        return fail(err, "workspace too small: need " + std::to_string(need) + " have " + std::to_string(workspace_bytes) +
                          " plan=" + std::to_string(video_decode_arena_bytes(cfg_, t_lat, h_lat, w_lat)) +
                          " tileplan=" + std::to_string(plan_workspace_bytes_tile(1, clip_t, thl_max, twl_max)) +
                          " helper_scratch=" + std::to_string([&]() { return video_decode_arena_bytes(cfg_, t_lat, h_lat, w_lat); }()));
    uint8_t* ws = static_cast<uint8_t*>(d_workspace);
    float* strip = reinterpret_cast<float*>(ws + o_strip);
    float* strip_next = reinterpret_cast<float*>(ws + o_strip2);
    float* left_tail = reinterpret_cast<float*>(ws + o_left);
    float* tile = reinterpret_cast<float*>(ws + o_tile);
    float* raw = reinterpret_cast<float*>(ws + o_raw);
    float* zclip = reinterpret_cast<float*>(ws + o_zclip);
    float* ztile = reinterpret_cast<float*>(ws + o_ztile);
    float* tscratch = reinterpret_cast<float*>(ws + o_scratch);
    const size_t tscratch_bytes = (o_chunk - o_scratch);
    float* chunk_canvas = reinterpret_cast<float*>(ws + o_chunk);
    float* overlap_buf = reinterpret_cast<float*>(ws + o_overlap);

    int32_t write_pos = 0;
    bool has_overlap = false;
    int32_t overlap_frames = 0;  // frames stored in overlap_buf (j==1 chunk frames)

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t t_start = ci * tp.tokens_chunk_size;
        const int32_t t_end = t_start + tp.tokens_chunk_size + tp.token_overlap;
        const int32_t clip_t0 = std::min(t_start, zt);
        const int32_t clip_t1 = std::min(t_end, zt);
        const int32_t ct = std::max(0, std::min(clip_t, clip_t1 - clip_t0));
        if (ct <= 0) continue;
        kernels::launch_slice_frames(q, d_zpad, zclip, cfg.z_channels, clip_t0, ct, zt, ct, yx);
        q.wait();
        const int32_t Fraw_c = ct * cfg.vae_ratio_t;  // frames in this chunk
        reset_clock();
        // ---- tiled decode of this chunk (one tile at a time) ----
        for (int32_t i = 0; i < ny; ++i) {
            const int32_t ysi = ys[static_cast<size_t>(i)];
            const int32_t yi_lat = ysi / cfg.vae_ratio;
            const int32_t yl_lat = yl[static_cast<size_t>(i)] / cfg.vae_ratio;
            for (int32_t j = 0; j < nx; ++j) {
                const int32_t xsj = xs[static_cast<size_t>(j)];
                const int32_t xj_lat = xsj / cfg.vae_ratio;
                const int32_t xl_lat = xl[static_cast<size_t>(j)] / cfg.vae_ratio;
                const int32_t th = yl_lat * cfg.patch_size, tw = xl_lat * cfg.patch_size;
                // z tile copy (channel-first [z, ct, yl_lat, xl_lat])
                for (int32_t c = 0; c < cfg.z_channels; ++c)
                    for (int32_t tt = 0; tt < ct; ++tt)
                        for (int32_t yy = 0; yy < yl_lat; ++yy)
                            q.memcpy(ztile + ((static_cast<size_t>(c) * ct + tt) * yl_lat + yy) * xl_lat,
                                     zclip + ((static_cast<size_t>(c) * ct + tt) * h_lat + (yi_lat + yy)) * w_lat + xj_lat,
                                     static_cast<size_t>(xl_lat) * sizeof(float));
                q.wait();
                if (const char* vd = std::getenv("P15_VID_DUMP")) {
                    if (ci == 0 && i == 0 && j == 0) {
                        q.wait();
                        const size_t nn = static_cast<size_t>(cfg.z_channels) * ct * yl_lat * xl_lat;
                        float* pinned = sycl::malloc_host<float>(nn, q);
                        q.memcpy(pinned, ztile, nn * sizeof(float)); q.wait();
                        std::ofstream f(std::string(vd) + "/v_dbg_ztile.bin", std::ios::binary);
                        char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d %d %d\n", cfg.z_channels, ct, yl_lat, xl_lat);
                        f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
                        sycl::free(pinned, q);
                        float* pinned2 = sycl::malloc_host<float>(nn, q);
                        q.memcpy(pinned2, zclip, nn * sizeof(float)); q.wait();
                        std::ofstream f2(std::string(vd) + "/v_dbg_zclip.bin", std::ios::binary);
                        f2.write(hdr, hn); f2.write(reinterpret_cast<const char*>(pinned2), static_cast<std::streamsize>(nn * sizeof(float)));
                        sycl::free(pinned2, q);
                    }
                }
                if (!decode_tile_core(q, vt, cfg, ztile, raw, ct, yl_lat, xl_lat, tscratch, tscratch_bytes, err
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
                                      , fpp
#endif
                    )) {
                    return false;
                }
                // copy the raw (pre-Imagenet) tile into `tile` [3, Fraw_c, th, tw]; blending is
                // done on raw values (the vendor finalizes only after blending, at write_part)
                const int64_t thw = static_cast<int64_t>(th) * tw;
                kernels::launch_copy(q, tile, raw, static_cast<int64_t>(3) * Fraw_c * thw);
                q.wait();
                // blend y (dim -2) with previous strip: tile rows [0,E) <- strip rows ...
                if (i > 0) {
                    const int32_t E = std::min({yov[static_cast<size_t>(i - 1)], th, th_max});
                    const float invE = 1.0f / static_cast<float>(std::max(1, E));
                    kernels::for_each_1d(q, static_cast<int64_t>(3) * Fraw_c * E * tw, [=](int64_t g, int64_t) {
                        const int64_t r = g / (static_cast<int64_t>(E) * tw);
                        const int64_t rem = g - r * static_cast<int64_t>(E) * tw;
                        const int64_t rr = rem / tw;
                        const int64_t cc = rem - rr * tw;
                        const int64_t c = r / Fraw_c;
                        const int64_t f = r - c * Fraw_c;
                        const float wa = 1.0f - static_cast<float>(rr) * invE;
                        const float wb = static_cast<float>(rr) * invE;
                        const float av = strip[((c * F_raw + f) * yov_max + rr) * W + xsj + cc];
                        const int64_t ti = ((c * Fraw_c + f) * th + rr) * tw + cc;
                        tile[ti] = av * wa + tile[ti] * wb;
                    });
                }
                // blend x (dim -1) with left_tail (previous blended tile's rightmost columns)
                if (j > 0) {
                    const int32_t E = std::min({xov[static_cast<size_t>(j - 1)], tw, xov_max});
                    const float invE = 1.0f / static_cast<float>(std::max(1, E));
                    kernels::for_each_1d(q, static_cast<int64_t>(3) * Fraw_c * th * E, [=](int64_t g, int64_t) {
                        const int64_t r = g / (static_cast<int64_t>(th) * E);
                        const int64_t rem = g - r * static_cast<int64_t>(th) * E;
                        const int64_t rr = rem / E;
                        const int64_t cc = rem - rr * E;
                        const int64_t c = r / Fraw_c;
                        const int64_t f = r - c * Fraw_c;
                        const float wb = static_cast<float>(cc) * invE;
                        const float wa = 1.0f - wb;
                        const float av = left_tail[((c * F_raw + f) * th_max + rr) * xov_max + (xov_max - E + cc)];
                        const int64_t ti = ((c * Fraw_c + f) * th + rr) * tw + cc;
                        tile[ti] = av * wa + tile[ti] * wb;
                    });
                }
                // save left_tail = tile's rightmost x_overlap[j] columns for the next column
                if (j < nx - 1) {
                    const int32_t E = std::min(xov[static_cast<size_t>(j)], tw);
                    kernels::for_each_1d(q, static_cast<int64_t>(3) * Fraw_c * th * E, [=](int64_t g, int64_t) {
                        const int64_t r = g / (static_cast<int64_t>(th) * E);
                        const int64_t rem = g - r * static_cast<int64_t>(th) * E;
                        const int64_t rr = rem / E;
                        const int64_t cc = rem - rr * E;
                        const int64_t c = r / Fraw_c;
                        const int64_t f = r - c * Fraw_c;
                        left_tail[((c * F_raw + f) * th_max + rr) * xov_max + (xov_max - E + cc)] =
                            tile[((c * Fraw_c + f) * th + rr) * tw + (tw - E + cc)];
                    });
                }
                // write tile into chunk_canvas (trimmed) and bottom y_overlap rows into strip
                const int32_t xkeep = (j < nx - 1) ? (tw - xov[static_cast<size_t>(j)]) : tw;
                const int32_t ykeep = (i < ny - 1) ? (th - yov[static_cast<size_t>(i)]) : th;
                for (int32_t c = 0; c < 3; ++c)
                    for (int32_t f = 0; f < Fraw_c; ++f)
                        for (int32_t yy = 0; yy < ykeep; ++yy)
                            q.memcpy(chunk_canvas + ((static_cast<int64_t>(c) * F_raw + f) * H + (ysi + yy)) * W + xsj,
                                     tile + ((static_cast<int64_t>(c) * Fraw_c + f) * th + yy) * tw,
                                     static_cast<size_t>(xkeep) * sizeof(float));
                if (i < ny - 1) {
                    const int32_t E = yov[static_cast<size_t>(i)];
                    for (int32_t c = 0; c < 3; ++c)
                        for (int32_t f = 0; f < Fraw_c; ++f)
                            for (int32_t rr = 0; rr < E; ++rr)
                                q.memcpy(strip_next + ((static_cast<int64_t>(c) * F_raw + f) * yov_max + rr) * W + xsj,
                                         tile + ((static_cast<int64_t>(c) * Fraw_c + f) * th + (th - E + rr)) * tw,
                                         static_cast<size_t>(tw) * sizeof(float));
                }
                q.wait();
            }  // j
            // swap the strip buffers: `strip` always holds the previous row's overlap rows
            std::swap(strip, strip_next);
        }  // i
        vlog("chunk %d tiled decode done (ct=%d Fraw=%d)", ci, ct, Fraw_c);
        if (const char* vd = std::getenv("P15_VID_DUMP")) {
            q.wait();
            const size_t nn = static_cast<size_t>(3) * Fraw_c * hw;
            float* pinned = sycl::malloc_host<float>(nn, q);
            q.memcpy(pinned, chunk_canvas, nn * sizeof(float)); q.wait();
            std::ofstream f(std::string(vd) + "/v_chunk" + std::to_string(ci) + ".bin", std::ios::binary);
            char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d %lld\n", 3, Fraw_c, (long long)hw);
            f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
            sycl::free(pinned, q);
        }
        // ---- temporal plan: split j=0 -> write; j=1 -> dec_overlap ----
        const int32_t clip_frame_len = ct * cfg.vae_ratio_t;
        for (int32_t j = 0; j < split_count; ++j) {
            const int32_t f_start = j * chunk_dec;
            const int32_t f_end = std::min(f_start + chunk_dec, clip_frame_len);
            const int32_t chunk_frames = std::max(0, f_end - f_start - tp.frame_pre_padding);
            if (chunk_frames <= 0) continue;
            const int32_t src_f0 = f_start + tp.frame_pre_padding;
            if (j == 0) {
                if (has_overlap) {
                    const int32_t E = std::min({tp.frame_overlap, chunk_frames, overlap_frames});
                    // vendor: clip_dec_chunk = blend(dec_overlap, clip_dec_chunk, frame_overlap)
                    // -> b (clip_dec_chunk, chunk_frames frames) rows [0,E) blended with a's
                    //    (dec_overlap) last E frames; a has overlap_frames frames.
                    blend_frames(q, chunk_canvas, src_f0, F_raw, overlap_buf,
                                 overlap_frames - E, chunk_dec, 3, hw, E);
                    q.wait();
                }
                const int32_t copy_frames_n = std::min(chunk_frames, std::max(0, frames - write_pos));
                if (copy_frames_n > 0) {
                    // finalize (Imagenet mean/std + clamp) at write time
                    for (int32_t c = 0; c < 3; ++c) {
                        kernels::launch_finalize_channel(q,
                            chunk_canvas + (static_cast<int64_t>(c) * F_raw + src_f0) * hw,
                            d_rgb_out + (static_cast<int64_t>(c) * frames + write_pos) * hw,
                            c, static_cast<int64_t>(copy_frames_n) * hw);
                    }
                    q.wait();
                    write_pos += copy_frames_n;
                }
            } else {
                copy_frames(q, chunk_canvas, src_f0, overlap_buf, 0, 3, chunk_frames, hw, F_raw, chunk_dec);
                overlap_frames = chunk_frames;
                has_overlap = true;
                q.wait();
            }
        }
    }
    // tail: write the last dec_overlap frames
    if (has_overlap) {
        const int32_t n = std::min(overlap_frames, std::max(0, frames - write_pos));
        if (n > 0) {
            for (int32_t c = 0; c < 3; ++c)
                kernels::launch_finalize_channel(q, overlap_buf + static_cast<int64_t>(c) * chunk_dec * hw,
                                                 d_rgb_out + (static_cast<int64_t>(c) * frames + write_pos) * hw,
                                                 c, static_cast<int64_t>(n) * hw);
            q.wait();
        }
    }
    if (d_zpad != d_z) sycl::free(d_zpad, q);
    vlog("decode done frames=%d (wrote %d)", frames, write_pos);
    return true;
}

// ---------------------------------------------------------------------------
// Audio VAE encode: DAC encoder + AttnProjection posterior head.
//   input:  d_waveform [B, S, L] f32 in [-1,1] with L padded to a multiple of 800
//           (zeros on the right, exactly like MiniMaxH3AudioVAE.encode).
//   output: d_latents [B, S, 32, T_lat] normalized latents (xuan layout).
// Workspace: channel-last? No — xuan/encoder uses [bs, C, L] contiguous (bs = B*S).
// Encoder block layout (vendor comfy/ldm/minimax/audio_vae.py):
//   block[0]   Conv1d(1 -> 64, k=7, pad=3)
//   for stride in (2,4,4,5,5): EncoderBlock(dim=64->..., stride)
//       ResidualUnit(dim//2, dilation=1)  : Snake1d, Conv1d k=7 dil=1 pad=3
//                                           (= (7-1)*1/2), Snake1d, Conv1d k=1
//       ResidualUnit(dim//2, dilation=3)  : pad = (7-1)*3/2 = 9
//       ResidualUnit(dim//2, dilation=9)  : pad = (7-1)*9/2 = 27
//       Snake1d(dim//2), Conv1d(dim//2 -> dim, k=2*stride, stride=stride,
//                               pad=ceil(stride/2))
//   block[-2] Snake1d(dim), Conv1d(dim -> latent_dim=2048, k=3, pad=1)
// then pre_block (AttnProjection): norm1 -> causal attention (8 heads) -> mean over
//   heads -> adaptive_avg_pool1d(2048 -> 32) -> proj(32->32); plus norm3 -> proj
//   (2048->32) residual + norm2 -> mlp (GeGlu) residual; then mean_proj (32->32 conv1d)
//   then (z - latents_mean)/latents_std.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Audio VAE encode: DAC encoder + AttnProjection posterior head.
//   input:  d_waveform [B, S, L] f32 in [-1,1]; L is zero-padded to T_lat*800
//           (T_lat = ceil(L/800), same as MiniMaxH3AudioVAE.encode).
//   output: d_latents [B, S, 32, T_lat] normalized latents (xuan layout).
// Layout: all encoder activations are [bs, C, L] contiguous (bs = B*S), like xuan.
// ---------------------------------------------------------------------------
namespace {

struct EncArena {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    size_t used = 0;
    void* take(size_t n) {
        n = align_up(n, 256);
        if (used + n > bytes) return nullptr;
        void* p = base + used;
        used += n;
        return p;
    }
};

// Encoder forward on device.  `pad_l`: zero-pad the last axis from L to Lpad first.
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
// phase 29: audio encoder BF16 fast-path context (nullptr -> scalar f32 path).
struct AudioFpArg {
    xpu_vae_perf_opt::VaePerfOptXpu* vpo = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
};
#endif
bool audio_encode_run(queue& q, const AudioEnc& enc, const AudioVaeConfig& cfg,
                      const AudioTables& at, const float* wave_in, float* lat_out,
                      int32_t bs, int32_t L_in, int32_t T_lat, void* d_workspace,
                      size_t workspace_bytes, std::string* err
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
                      , const AudioFpArg* fp = nullptr
#endif
                      ) {
    const int32_t Lpad = T_lat * cfg.hop_length;
    // -------- workspace: bump arena --------
    EncArena ar;
    ar.base = static_cast<uint8_t*>(d_workspace);
    ar.bytes = workspace_bytes;
    // max stage: the stage before the last conv: ch=512, len ~ Lpad/2 = T_lat*400
    // plus intermediates up to 2x (conv outputs), and the pre-block sequence length T_lat.
    // largest activation anywhere in the encoder is at stage 0 (rch=64, len ~ Lpad):
    // bs * 64 * Lpad; then subsequent stages (128 ch at Lpad/2, ...) are equal or smaller.
    // Use a generous bound: bs * 128 * (Lpad/2 + 2) == bs*64*Lpad.
    const size_t stage_max = static_cast<size_t>(bs) * 64 * static_cast<size_t>(Lpad + 2) +
                             static_cast<size_t>(bs) * 2048 * static_cast<size_t>(T_lat + 2);
    float* a = static_cast<float*>(ar.take(stage_max * sizeof(float)));
    float* b = static_cast<float*>(ar.take(stage_max * sizeof(float)));
    float* up = static_cast<float*>(ar.take(stage_max * sizeof(float)));
    // small scratch for pre_block (length T_lat, dim 2048 / 32)
    const int64_t pre_max = static_cast<int64_t>(bs) * 3 * 2048 * std::max<int32_t>(T_lat, 1);
    float* pre_qkv = static_cast<float*>(ar.take(static_cast<size_t>(pre_max) * sizeof(float)));
    float* pre_tmp = static_cast<float*>(ar.take(static_cast<size_t>(bs) * 2048 * (T_lat + 4) * sizeof(float)));
    float* pre_x = static_cast<float*>(ar.take(static_cast<size_t>(bs) * 2048 * (T_lat + 4) * sizeof(float)));
    float* pre_in = static_cast<float*>(ar.take(static_cast<size_t>(bs) * 32 * (T_lat + 4) * sizeof(float)));
    float* pre_head = static_cast<float*>(ar.take(static_cast<size_t>(bs) * 8 * 256 * (T_lat + 4) * sizeof(float)));
    if (!a || !b || !up || !pre_qkv || !pre_tmp || !pre_x || !pre_in || !pre_head)
        return fail(err, "audio encode workspace too small");
    (void)at;

#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    // phase 29 (item 103): BF16 fast-path conv1d (k=1 pad=0 only: the perf-opt
    // oneDNN conv1d is stride 1/pad 0/dilation 1).  Any failure falls back to
    // the scalar kernel.
    auto conv1d = [&](const float* in, const float* w, const float* b_, float* out,
                      int32_t cin, int32_t cout, int32_t len, int32_t k, int32_t stride,
                      int32_t pad, int32_t dil) {
        if (fp && fp->vpo && k == 1 && pad == 0 && stride == 1 && dil == 1) {
            std::string ferr;
            if (conv1d_bf16_bridge(*fp->vpo, q, in, w, b_, out, bs, cin, cout, len, k, stride,
                                   pad, dil, fp->scratch, fp->scratch_bytes, &ferr))
                return;
        }
        kernels::launch_conv1d(q, in, w, b_, out, bs, cin, cout, len, k, stride, pad, dil);
    };
    // phase 29: BF16 linear bridge for the pre-block projections (small but run on
    // every encode; M = bs*T rows).
    auto gemm = [&](const float* A, const float* W, const float* bias, float* C,
                    int64_t M, int32_t K, int32_t N) {
        if (fp && fp->vpo && M > 0 && M <= INT32_MAX) {
            std::string ferr;
            if (linear_bf16_bridge(*fp->vpo, q, A, W, bias, C, M, K, N, fp->scratch,
                                   fp->scratch_bytes, &ferr))
                return;
        }
        gemm_nt(q, A, W, bias, C, M, K, N);
    };
#else
    auto conv1d = [&](const float* in, const float* w, const float* b_, float* out,
                      int32_t cin, int32_t cout, int32_t len, int32_t k, int32_t stride,
                      int32_t pad, int32_t dil) {
        kernels::launch_conv1d(q, in, w, b_, out, bs, cin, cout, len, k, stride, pad, dil);
    };
    auto gemm = [&](const float* A, const float* W, const float* bias, float* C,
                    int64_t M, int32_t K, int32_t N) { gemm_nt(q, A, W, bias, C, M, K, N); };
#endif

    // 1) pad waveform [bs, 1, L_in] -> [bs, 1, Lpad] in `up`; then conv_in k=7 pad=3
    kernels::for_each_1d(q, static_cast<int64_t>(bs) * Lpad, [=](int64_t g, int64_t) {
        const int64_t r = g / Lpad;
        const int64_t t = g - r * Lpad;
        up[g] = (t < L_in) ? wave_in[r * L_in + t] : 0.0f;
    });
    conv1d(up, enc.conv_in_w, enc.conv_in_b, a, 1, 64, Lpad, 7, 1, 3, 1);
    int32_t cur_len = Lpad;
    int32_t cur_ch = 64;
    q.wait();
    vlog("enc conv_in: ch=64 len=%d", cur_len);
    const char* edump = std::getenv("P15_ENC_DUMP");
    auto edumpf = [&](const char* name, const float* dev, int32_t nch, int32_t len) {
        if (!edump) return;
        const size_t nn = static_cast<size_t>(bs) * nch * len;
        float* pinned = sycl::malloc_host<float>(nn, q);
        q.memcpy(pinned, dev, nn * sizeof(float));
        q.wait();
        std::ofstream f(std::string(edump) + "/" + name + ".bin", std::ios::binary);
        char hdr[64]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d %d\n", bs, nch, len);
        f.write(hdr, hn); f.write(reinterpret_cast<const char*>(pinned), static_cast<std::streamsize>(nn * sizeof(float)));
        sycl::free(pinned, q);
    };
    edumpf("e_conv_in", a, 64, cur_len);

    // 2) EncoderBlocks: each has 3 ResidualUnits at dim/2 (= cur_ch/2 after the first
    //    block: block dim = cur_ch*2; residual unit dim = (cur_ch*2)/2 = cur_ch)
    //    Wait: EncoderBlock(dim) is constructed with dim = d_model*2; ResidualUnit(dim//2).
    //    From checkpoint: block 0 in: 64 ch, the residual units are 64 ch (dim//2=64),
    //    then Conv1d(64 -> 128, k=2*stride).  So residual ch = cur_ch; out ch = 2*cur_ch.
    for (int32_t ib = 0; ib < 5; ++ib) {
        const AudioEncBlock& blk = enc.blocks[static_cast<size_t>(ib)];
        const int32_t rch = blk.c_in;  // residual unit channels == current channels
        // Snake1d alpha [1, rch, 1] -> device alpha is flat [rch]
        float* state = a;   // [bs, rch, cur_len]  (residual stream, preserved during the unit)
        float* tmp = b;
        for (int32_t j = 0; j < 3; ++j) {
            const AudioEncBlock::RU& ru = blk.ru[j];
            const int32_t k = 7, dil = ru.dilation, pad = ((k - 1) * dil) / 2;
            // vendor ResidualUnit: xt = Snake1d(x); xt = conv1(xt); xt = Snake1d(xt);
            //                      xt = conv2(xt); out = xt + x  (x preserved!)
            kernels::launch_snake_alpha(q, state, ru.alpha0, tmp, bs, rch, cur_len);
            conv1d(tmp, ru.w1, ru.b1, up, rch, rch, cur_len, k, 1, pad, dil);
            kernels::launch_snake_alpha(q, up, ru.alpha1, tmp, bs, rch, cur_len);
            conv1d(tmp, ru.w2, ru.b2, up, rch, rch, cur_len, 1, 1, 0, 1);
            kernels::launch_add_inplace(q, state, up, static_cast<int64_t>(bs) * rch * cur_len);
        }
        // Snake1d(rch) then Conv1d(rch -> blk.c_out, k=2*stride, stride=stride, pad=ceil(stride/2))
        const int32_t stride = blk.stride;
        const int32_t k = 2 * stride;
        const int32_t pad = (stride + 1) / 2;  // ceil(stride/2)
        kernels::launch_snake_alpha(q, state, blk.alpha_out, tmp, bs, rch, cur_len);
        const int32_t new_len = (cur_len + 2 * pad - k) / stride + 1;
        conv1d(tmp, blk.w_out, blk.b_out, a, rch, blk.c_out, cur_len, k, stride, pad, 1);
        // a now holds [bs, blk.c_out, new_len] (we alternate a<->b; use `state` pointer swap)
        (void)state;
        cur_len = new_len;
        cur_ch = blk.c_out;
        q.wait();
        edumpf(("e_block" + std::to_string(ib)).c_str(), a, cur_ch, cur_len);
        // After writing to `a`, the next block's residual reads from `a`.  But `tmp = b`
        // is overwritten; the conv above wrote to `a`.  Fine, the loop invariant is
        // "state == a".
        vlog("enc block %d: ch=%d len=%d", ib, cur_ch, cur_len);
        q.wait();
    }
    // 3) final Snake1d(cur_ch) + Conv1d(cur_ch -> 2048, k=3, pad=1) -> a [bs, 2048, T]
    kernels::launch_snake_alpha(q, a, enc.final_alpha, b, bs, cur_ch, cur_len);
    conv1d(b, enc.final_w, enc.final_b, a, cur_ch, 2048, cur_len, 3, 1, 1, 1);
    cur_ch = 2048;
    q.wait();
    edumpf("e_final", a, 2048, cur_len);
    vlog("enc final conv: ch=2048 len=%d", cur_len);

    // 4) pre_block (AttnProjection) on x == a [bs, 2048, T] (T = cur_len == T_lat).
    //    Vendor: x = x.transpose(1,2) -> [bs, T, 2048]; proj(norm3(x)) + attn(norm1(x));
    //    then x += mlp(norm2(x)).
    //    Attention: qkv = linear(norm1(x)) with bias (q_bias, 0, v_bias); heads 8, head_dim 256;
    //    causal attention; mean over heads; adaptive_avg_pool1d(2048 -> 32);
    //    proj (32 -> 32).
    const int32_t T = cur_len;
    const int64_t row = static_cast<int64_t>(2048);
    // transpose a [bs, 2048, T] -> pre_x [bs, T, 2048] on device (no host pointer deref)
    kernels::launch_transpose_sdt(q, a, pre_x, bs, 2048, T);
    // qkv per token: [bs*T, 3*2048] with bias = cat(q_bias, 0, v_bias)
    // norm1: LayerNorm over 2048 (affine w/b)
    kernels::launch_ln_affine(q, pre_x, enc.n1w, enc.n1b, pre_tmp, static_cast<int64_t>(bs) * T, 2048, kLnEps);
    // GEMM: qkv = pre_tmp @ qkv_w^T  [bs*T, 6144]
    gemm(pre_tmp, enc.qkv_w, nullptr, pre_qkv, static_cast<int64_t>(bs) * T, 2048, 6144);
    // add biases (q_bias in [0,2048), v_bias in [4096,6144))
    // causal attention per sample: heads=8, head_dim=256; qkv layout [bs*T, 3*2048]
    const float* q_bias = enc.q_bias;
    const float* v_bias = enc.v_bias;
    for (int32_t r = 0; r < bs; ++r) {
        // add bias into the qkv rows for this sample
        kernels::for_each_1d(q, static_cast<int64_t>(T) * 2048, [=](int64_t g, int64_t) {
            const int64_t t = g / 2048;
            const int32_t d = static_cast<int32_t>(g - t * 2048);
            pre_qkv[(r * T + t) * 6144 + d] += q_bias[d];
            pre_qkv[(r * T + t) * 6144 + 4096 + d] += v_bias[d];
        });
    }
    // attention: per sample causal; write head_out [bs*T, 2048] into pre_head
    for (int32_t r = 0; r < bs; ++r) {
        kernels::launch_attn_causal(q, pre_qkv + static_cast<int64_t>(r) * T * 6144,
                                    pre_head + static_cast<int64_t>(r) * T * 2048, T, 8, 256);
    }
    // mean over heads -> pre_tmp [bs*T, 256]? no: mean over heads gives [bs*T, 256] per head
    // dim.  Then adaptive avg pool over the 256 dims?  Wait: vendor: x = mean(x, dim=1) where
    // x is [B, heads, T, D]; mean over heads -> [B, T, D]; adaptive_avg_pool1d(D=256? no)
    // Let's re-check: head_dim = in_dim // num_heads = 2048/8 = 256; after attention
    // (B,H,T,D) mean over heads -> (B,T,D=256); adaptive_avg_pool1d(out_dim=32) ->
    // (B, 32, T)?  The vendor code: F.adaptive_avg_pool1d(torch.mean(x, dim=1), self.out_dim)
    // where x = attn output (B, H, T, D) -> mean over dim=1 -> (B, T, D); adaptive_avg_pool1d
    // expects (N, C, L) -> treats (B, T, D) as (N=B, C=T, L=D) -> output (B, T, 32).
    // Then self.proj(x) is Linear(out_dim=32, out_dim=32) applied on last dim -> (B,T,32).
    q.wait(); edumpf("e_attn", pre_head, 2048, T);
    kernels::launch_mean_heads(q, pre_head, pre_tmp, static_cast<int64_t>(bs) * T, 8, 256);
    kernels::launch_adaptive_pool_c(q, pre_tmp, pre_in, static_cast<int64_t>(bs) * T, 256, 32);
    // proj (32 -> 32) linear: pre_in @ proj_w^T + proj_b  -> pre_tmp [bs*T, 32]
    gemm(pre_in, enc.attn_proj_w, enc.attn_proj_b, pre_tmp, static_cast<int64_t>(bs) * T, 32, 32);
    // res = proj(norm3(x)): norm3 [bs*T,2048] -> pre_tmp2 (reuse pre_head) @ proj_w^T+b -> [bs*T, 32]
    kernels::launch_ln_affine(q, pre_x, enc.n3w, enc.n3b, pre_head, static_cast<int64_t>(bs) * T, 2048, kLnEps);
    gemm(pre_head, enc.proj_w, enc.proj_b, pre_in, static_cast<int64_t>(bs) * T, 2048, 32);
    // x = pre_in + pre_tmp  -> pre_tmp (the residual stream, width 32)
    kernels::for_each_1d(q, static_cast<int64_t>(bs) * T * 32, [=](int64_t g, int64_t) {
        pre_tmp[g] = pre_in[g] + pre_tmp[g];
    });
    // mlp(norm2(x)): norm2 [32] -> w0 (64) w1 (64) -> gelu(w0) * w1 -> w2 (32) -> add
    kernels::launch_ln_affine(q, pre_tmp, enc.n2w, enc.n2b, pre_in, static_cast<int64_t>(bs) * T, 32, kLnEps);
    // GeGluMlp has its own LayerNorm (`mlp.norm`) applied after norm2
    kernels::launch_ln_affine(q, pre_in, enc.mlp_norm_w, enc.mlp_norm_b, pre_in, static_cast<int64_t>(bs) * T, 32, kLnEps);
    // w0 out [bs*T, 64], w1 out [bs*T, 64]
    gemm(pre_in, enc.w0, enc.b0, pre_head, static_cast<int64_t>(bs) * T, 32, 64);   // gate
    float* mlp_up = pre_head + static_cast<int64_t>(bs) * T * 64;  // need extra room: pre_head is big enough?
    // pre_head size: bs*8*256*(T+4) >= bs*T*2048; we need bs*T*64*2 = bs*T*128. OK.
    gemm(pre_in, enc.w1, enc.b1, mlp_up, static_cast<int64_t>(bs) * T, 32, 64);
    kernels::launch_gelu_tanh(q, pre_head, mlp_up, pre_head, static_cast<int64_t>(bs) * T * 64);
    gemm(pre_head, enc.w2, enc.b2, pre_in, static_cast<int64_t>(bs) * T, 64, 32);
    kernels::for_each_1d(q, static_cast<int64_t>(bs) * T * 32, [=](int64_t g, int64_t) {
        pre_tmp[g] += pre_in[g];
    });
    // mean_proj conv1d(32->32, k=1) on the xuan layout [bs, 32, T]: pre_tmp is [bs*T, 32]
    // (token-major); we need [bs, 32, T].  Transpose into pre_in [bs, 32, T]:
    kernels::launch_transpose_std(q, pre_tmp, pre_in, bs, 32, T);
    // mean_proj: [32,32,1] conv1d -> out [bs, 32, T]
    conv1d(pre_in, enc.mean_proj_w, enc.mean_proj_b, a, 32, 32, T, 1, 1, 0, 1);
    q.wait();
    edumpf("e_pb_s", pre_tmp, 32, T);
    edumpf("e_mean_proj", a, 32, T);
    // normalize: (z - mean[c]) / std[c]  (per channel), write d_latents [B, S, 32, T]
    const float* lat_mean = at.lat_mean;
    const float* lat_std = at.lat_std;
    kernels::for_each_1d(q, static_cast<int64_t>(bs) * 32 * T, [=](int64_t g, int64_t) {
        const int32_t ch = static_cast<int32_t>((g / T) % 32);
        lat_out[g] = (a[g] - lat_mean[ch]) / lat_std[ch];
    });
    q.wait();
    return true;
}

}  // namespace

size_t AudioVaeXpu::plan_encode_workspace_bytes(int32_t batch, int32_t stereo_ch, int32_t num_samples) const {
    if (!probed_) return 0;
    const int32_t T_lat = (num_samples + cfg_.hop_length - 1) / cfg_.hop_length;
    const int32_t Lpad = T_lat * cfg_.hop_length;
    const size_t bs = static_cast<size_t>(batch) * stereo_ch;
    const size_t stage_max = bs * 64ull * (static_cast<size_t>(Lpad) + 2) +
                             bs * 2048ull * (static_cast<size_t>(T_lat) + 2);
    size_t n = stage_max * sizeof(float) * 3;                                            // a, b, up
    n += bs * 2048ull * (static_cast<size_t>(T_lat) + 4) * sizeof(float) * 3;           // pre_tmp, pre_x, pre_in
    n += bs * 3 * 2048ull * T_lat * sizeof(float);                                       // pre_qkv
    n += bs * 8 * 256ull * (static_cast<size_t>(T_lat) + 4) * sizeof(float);            // pre_head
    return n + 16384;
}

bool AudioVaeXpu::encode(const float* d_waveform, float* d_latents_out,
                         int32_t batch, int32_t stereo_ch, int32_t num_samples,
                         void* d_workspace, size_t workspace_bytes, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    std::shared_ptr<Impl> im = std::static_pointer_cast<Impl>(state_);
    if (!im->enc.ok) return fail(err, "audio encoder weights not in this checkpoint");
    const AudioVaeConfig& c = cfg_;
    const int32_t T_lat = (num_samples + c.hop_length - 1) / c.hop_length;
    const size_t need = plan_encode_workspace_bytes(batch, stereo_ch, num_samples);
    if (!d_workspace || workspace_bytes < need)
        return fail(err, "insufficient encode workspace (need " + std::to_string(need) + ")");
#ifdef XPU_AV_VD_USE_VAE_FASTPATH
    AudioFpArg fp{};
    const AudioFpArg* fpp = nullptr;
    if (c.use_vae_fastpath) {
        std::string ferr;
        if (im->fastpath_prepare(*q_, c, &ferr)) {
            fp.vpo = &im->vpo;
            fp.scratch = im->fp_scratch;
            fp.scratch_bytes = im->fp_scratch_bytes;
            fpp = &fp;
        } else if (verbose_enabled()) {
            std::fprintf(stderr, "audio encode fastpath prepare failed: %s\n", ferr.c_str());
        }
    }
    return audio_encode_run(*q_, im->enc, c, im->at, d_waveform, d_latents_out,
                            batch * stereo_ch, num_samples, T_lat, d_workspace, workspace_bytes, err, fpp);
#else
    return audio_encode_run(*q_, im->enc, c, im->at, d_waveform, d_latents_out,
                            batch * stereo_ch, num_samples, T_lat, d_workspace, workspace_bytes, err);
#endif
}

}  // namespace xpu_av_vd
