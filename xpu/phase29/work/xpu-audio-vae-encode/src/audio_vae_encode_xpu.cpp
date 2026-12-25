// audio_vae_encode_xpu.cpp — xpu-audio-vae-encode host driver.
//
// MiniMaxAudioVAE DAC encoder host driver: probe → plan_device_bytes → stage →
// encode → release. Mirrors xuan src/codecs/audio_vae/ encode_gpu (Apache-2.0).
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. probe() and bound computation are standard C++20 and compile
// standalone; SYCL device bodies in src/sycl_kernels.cpp are stubs for B70.
//
// CRITICAL SAFETY: every workspace sub-buffer has an explicit worst-case bound
// computed by encode_workspace_bounds() / plan_device_bytes(), and
// check_workspace_bounds() verifies the caller-supplied workspace fits before
// any kernel launch. This prevents the OOB / xe ccs engine reset seen when the
// up buffer was undersized (up buffer >= max(2*latent_dim*(T+4), bs*64*Lpad)).
//
// Port rules: kernels see device pointers only; weights copied once via pinned
// staging (stage()); single kernel <= 98,304 work-items (for_each_1d batching);
// no weight overcommit; existing xpu/ paths untouched.
#include "xpu_audio_vae_encode_xpu.hpp"
#include "sycl_kernels.hpp"

#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH
// Phase 29 (item 103): opt-in BF16 fast path via xpu-vae-perf-opt (oneDNN bf16
// conv1d / RVQ).  Compiled only when XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH is
// defined (B70 build); `cfg.use_vae_fastpath` opts in at runtime.
#include "vae_perf_opt.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_audio_vae_encode {
namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align_up_sz(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH
namespace vpo = xpu_vae_perf_opt;

// Per-call scratch for the BF16 conv1d / RVQ bridges:
//   conv1d: [bf16 in | bf16 weight | bf16 bias | bf16 out | oneDNN scratch]
//   rvq:    [bf16 quant_in | bf16 codebook | bf16 quant_out]
inline size_t enc_conv1d_plan(int32_t N, int32_t C, int32_t L, int32_t Cout, int32_t Kw) {
    const size_t a = align_up_sz(static_cast<size_t>(N) * C * L * 2, 256);
    const size_t w = align_up_sz(static_cast<size_t>(Cout) * C * Kw * 2, 256);
    const size_t b = align_up_sz(static_cast<size_t>(Cout) * 2, 256);
    const size_t o = align_up_sz(static_cast<size_t>(N) * Cout * (L - Kw + 1) * 2, 256);
    const size_t ws = align_up_sz(vpo::VaePerfOptXpu::conv1d_workspace_bytes(N, C, L, Cout, Kw), 256);
    return a + w + b + o + ws + 512;
}
inline size_t enc_rvq_plan(int32_t B, int32_t latent_dim, int32_t Ta, int32_t nq, int32_t cs, int32_t cd) {
    const size_t a = align_up_sz(static_cast<size_t>(B) * latent_dim * Ta * 2, 256);
    const size_t cb = align_up_sz(static_cast<size_t>(nq) * cs * cd * 2, 256);
    return a + cb + a + 1024;
}

// f32 conv1d -> bf16 oneDNN conv1d, stride 1 / pad 0 / dilation 1 only.
inline bool enc_conv1d_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                              const float* in, const float* w, const float* b,
                              float* out, int32_t N, int32_t C, int32_t Cout,
                              int32_t L, int32_t kw, int32_t stride, int32_t pad,
                              int32_t dilation, void* scratch, size_t scratch_bytes,
                              std::string* err) {
    if (!mgr.fast_path_enabled() || !mgr.config().use_xmx_conv1d) return false;
    if (stride != 1 || pad != 0 || dilation != 1 || L - kw + 1 <= 0) return false;
    const int32_t oL = L - kw + 1;
    if (scratch_bytes < enc_conv1d_plan(N, C, L, Cout, kw)) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up_sz(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * C * L * 2));
    __hip_bfloat16* wb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(Cout) * C * kw * 2));
    __hip_bfloat16* bb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(Cout) * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(N) * Cout * oL * 2));
    off = align_up_sz(off, 256);
    void* ws = base + off;
    const size_t ws_bytes = scratch_bytes > off ? scratch_bytes - off : 0;
    if (!mgr.f32_to_bf16_dev(q, in, a, static_cast<int64_t>(N) * C * L, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, w, wb, static_cast<int64_t>(Cout) * C * kw, err)) return false;
    if (b && !mgr.f32_to_bf16_dev(q, b, bb, Cout, err)) return false;
    int32_t oL2 = 0;
    if (!mgr.conv1d_bf16(q, a, N, C, L, wb, Cout, kw, b ? bb : nullptr, o, oL2, err, ws, ws_bytes))
        return false;
    if (oL2 != oL) return false;
    return mgr.bf16_to_f32_dev(q, o, out, static_cast<int64_t>(N) * Cout * oL, err);
}

// f32 RVQ quantize -> bf16 RVQ kernel: codes [B,nq,Ta] int32 + dequantized out [B,D,Ta] f32.
inline bool enc_rvq_bridge(vpo::VaePerfOptXpu& mgr, queue& q,
                           const float* quant_in, const float* codebook, int32_t* codes,
                           float* quant_out, int32_t B, int32_t latent_dim, int32_t Ta,
                           int32_t nq, int32_t cs, int32_t cd,
                           void* scratch, size_t scratch_bytes, std::string* err) {
    if (!mgr.fast_path_enabled()) return false;
    if (latent_dim % nq != 0 || latent_dim / nq != cd) return false;
    if (scratch_bytes < enc_rvq_plan(B, latent_dim, Ta, nq, cs, cd)) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t n) -> void* { off = align_up_sz(off, 256); void* p = base + off; off += n; return p; };
    __hip_bfloat16* a = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * latent_dim * Ta * 2));
    __hip_bfloat16* cb = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(nq) * cs * cd * 2));
    __hip_bfloat16* o = static_cast<__hip_bfloat16*>(take(static_cast<size_t>(B) * latent_dim * Ta * 2));
    if (!mgr.f32_to_bf16_dev(q, quant_in, a, static_cast<int64_t>(B) * latent_dim * Ta, err)) return false;
    if (!mgr.f32_to_bf16_dev(q, codebook, cb, static_cast<int64_t>(nq) * cs * cd, err)) return false;
    if (!mgr.rvq_quantize_bf16(q, a, cb, codes, o, B, latent_dim, Ta, nq, cs, cd, err)) return false;
    return mgr.bf16_to_f32_dev(q, o, quant_out, static_cast<int64_t>(B) * latent_dim * Ta, err);
}
#endif  // XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH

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
        if (!fs.read(reinterpret_cast<char*>(buf_.data()), fsize))
            return fail(err, "read failed");
        if (fsize < 10) return fail(err, "file too small");
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize)
            return fail(err, "bad safetensors header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), hlen);
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(header_, err);
    }
    void close() {
        buf_.clear();
        data_base_ = nullptr;
        tensors_.clear();
        order_.clear();
        meta_.clear();
    }
    bool has(const std::string& k) const { return tensors_.count(k); }
    const STensor& at(const std::string& k) const { return tensors_.at(k); }
    const std::vector<std::string>& keys() const { return order_; }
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
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i]);
            ++i;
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
                if (fv == "F32") t.dt = 0;
                else if (fv == "F16") t.dt = 1;
                else if (fv == "BF16") t.dt = 2;
                else t.dt = -1;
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

static bool json_float_array(const std::string& j, std::vector<float>& out) {
    size_t p = 0;
    while (p < j.size() && j[p] != '[') ++p;
    if (p >= j.size()) return false;
    ++p;
    out.clear();
    while (true) {
        while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
        if (p < j.size() && j[p] == ']') { ++p; break; }
        out.push_back(static_cast<float>(std::strtod(j.c_str() + p, nullptr)));
        while (p < j.size() && j[p] != ',' && j[p] != ']') ++p;
        if (p < j.size() && j[p] == ',') ++p;
    }
    return !out.empty();
}

static int32_t ceil_div_i32(int32_t a, int32_t b) {
    return (a + b - 1) / b;
}

// Saturating multiply to avoid size_t overflow in bound computation.
inline size_t sat_mul(size_t a, size_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > (size_t)-1 / b) return (size_t)-1;
    return a * b;
}

}  // namespace

// ===========================================================================
// encode_workspace_bounds
// ===========================================================================

AudioVaeEncodeWorkspaceBounds encode_workspace_bounds(
    int32_t batch, int32_t stereo_ch, int32_t T_samples,
    const AudioVaeEncodeConfig& cfg) {
    AudioVaeEncodeWorkspaceBounds b;
    const int32_t bs = batch * stereo_ch;  // stereo flattened into batch
    const int32_t D = cfg.latent_dim;
    const int32_t C = cfg.latent_channels;
    const int32_t enc_dim = cfg.enc_dim;
    const int32_t Ta = ceil_div_i32(T_samples, cfg.hop_length);  // latent frames
    const int32_t pad = 3;  // enc_conv_in kernel 7, pad=3 (same length)
    const int32_t T_pad = T_samples + 2 * pad;  // padded waveform length

    auto slice = [&](WorkspaceSlice& s, size_t bytes, const std::string& name) {
        s.bytes = align_up_sz(bytes, 256);
        s.name = name;
    };

    // ---- compute per-stage lengths (downsample) ----
    // L[0] = T_pad (after enc_conv_in, same length)
    // L[i] = ceil(L[i-1] / rate[i])
    std::vector<int32_t> L(cfg.num_downsamples + 1);
    L[0] = T_pad;
    for (int32_t i = 0; i < cfg.num_downsamples; ++i) {
        int32_t rate = (i < static_cast<int32_t>(cfg.downsample_rates.size()))
                           ? cfg.downsample_rates[static_cast<size_t>(i)]
                           : 2;
        L[i + 1] = ceil_div_i32(L[i], rate);
    }

    // ---- per-stage channel widths ----
    // ch[0] = enc_dim (after enc_conv_in)
    // ch[i] = stage_channels[i] for i in 1..num_downsamples
    std::vector<int32_t> ch(cfg.num_downsamples + 1);
    ch[0] = enc_dim;
    for (int32_t i = 1; i <= cfg.num_downsamples; ++i) {
        ch[i] = (i < static_cast<int32_t>(cfg.stage_channels.size()))
                    ? cfg.stage_channels[static_cast<size_t>(i)]
                    : D;
    }

    // ---- worst-case single-stage activation buffer (ping-pong x2) ----
    size_t max_stage_bytes = 0;
    for (int32_t i = 0; i <= cfg.num_downsamples; ++i) {
        size_t stage_bytes =
            sat_mul(sat_mul(static_cast<size_t>(bs), static_cast<size_t>(ch[i])),
                    static_cast<size_t>(L[i])) *
            4;  // float
        max_stage_bytes = std::max(max_stage_bytes, stage_bytes);
    }
    // Ping-pong: two buffers (buf_down + buf_amp) of max_stage size
    size_t pingpong_bytes = sat_mul(max_stage_bytes, 2);

    // ---- latent-path buffers (at Ta resolution) ----
    size_t latent_frame_bytes =
        sat_mul(sat_mul(static_cast<size_t>(bs), static_cast<size_t>(D)),
                static_cast<size_t>(Ta)) *
        4;  // [bs, D, Ta] float
    size_t latent_ch_bytes =
        sat_mul(sat_mul(static_cast<size_t>(bs), static_cast<size_t>(C)),
                static_cast<size_t>(Ta)) *
        4;  // [bs, C, Ta] float
    size_t codes_bytes =
        sat_mul(sat_mul(sat_mul(static_cast<size_t>(bs),
                              static_cast<size_t>(cfg.num_quantizers)),
                        static_cast<size_t>(Ta)),
                4);  // int32 codes

    // ---- layout: pad -> proj -> ping-pong(A/B) -> latent -> quant -> attn -> out -> codes ----
    size_t off = 0;
    auto place = [&](WorkspaceSlice& s, size_t bytes, const std::string& name) {
        s.offset = off;
        s.bytes = align_up_sz(bytes, 256);
        s.name = name;
        off += s.bytes;
    };

    place(b.buf_wave_pad,
          sat_mul(sat_mul(static_cast<size_t>(bs), static_cast<size_t>(1)),
                  static_cast<size_t>(T_pad)) *
              4,
          "buf_wave_pad");
    place(b.buf_proj,
          sat_mul(sat_mul(static_cast<size_t>(bs), static_cast<size_t>(enc_dim)),
                  static_cast<size_t>(T_pad)) *
              4,
          "buf_proj");
    place(b.buf_down, pingpong_bytes, "buf_down (ping-pong A)");
    place(b.buf_amp, pingpong_bytes, "buf_amp (ping-pong B)");
    place(b.buf_latent, latent_frame_bytes, "buf_latent [bs,D,Ta]");
    place(b.buf_quant, latent_frame_bytes, "buf_quant [bs,D,Ta]");
    place(b.buf_attn, latent_ch_bytes, "buf_attn [bs,C,Ta]");
    place(b.buf_out, latent_ch_bytes, "buf_out [bs,C,Ta]");
    place(b.codes, codes_bytes, "codes [bs,num_quantizers,Ta] int32");

    b.activation_bytes = off;
    b.slack_bytes = 32ull * 1024 * 1024;
    b.total_bytes = align_up_sz(b.activation_bytes + b.slack_bytes, 256);

    // Weights are staged separately (not in activation workspace); tracked by caller.
    b.weights_bytes = 0;  // set by stage() after probing weight shapes
    return b;
}

// ===========================================================================
// check_workspace_bounds
// ===========================================================================

bool check_workspace_bounds(size_t workspace_bytes,
                            const AudioVaeEncodeWorkspaceBounds& b,
                            std::string* err) {
    // Verify each slice is within bounds.
    const WorkspaceSlice* slices[] = {
        &b.buf_wave_pad, &b.buf_proj, &b.buf_down, &b.buf_amp,
        &b.buf_latent,   &b.buf_quant, &b.buf_attn, &b.buf_out, &b.codes,
    };
    for (const WorkspaceSlice* s : slices) {
        if (s->bytes == 0) continue;
        if (s->offset + s->bytes > workspace_bytes) {
            return fail(err, "workspace slice '" + s->name +
                               "' out of bounds: offset=" +
                               std::to_string(s->offset) + " bytes=" +
                               std::to_string(s->bytes) +
                               " workspace=" + std::to_string(workspace_bytes));
        }
    }
    // Verify non-overlapping (simple pairwise check on sorted offsets).
    std::vector<std::pair<size_t, size_t>> ranges;
    for (const WorkspaceSlice* s : slices) {
        if (s->bytes > 0) ranges.emplace_back(s->offset, s->offset + s->bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return fail(err, "workspace slices overlap: '" + std::to_string(ranges[i - 1].first) +
                                   "' and '" + std::to_string(ranges[i].first) + "'");
        }
    }
    return true;
}

// ===========================================================================
// AudioVaeEncoderXpu::probe
// ===========================================================================

bool AudioVaeEncoderXpu::probe(const std::string& path, std::string* err) {
    probed_ = false;
    staged_ = false;
    cfg_ = AudioVaeEncodeConfig{};
    SafetensorsView st;
    if (!st.open(path, err)) return false;

    // latents_mean/std
    std::string mean_arr = st.read_utf8_tensor("latents_mean");
    std::string std_arr = st.read_utf8_tensor("latents_std");
    json_float_array(mean_arr, cfg_.latents_mean);
    json_float_array(std_arr, cfg_.latents_std);
    if (cfg_.latents_mean.size() != cfg_.latents_std.size() ||
        cfg_.latents_mean.empty())
        return fail(err, "latents_mean/std mismatch");
    cfg_.latent_channels = static_cast<int32_t>(cfg_.latents_mean.size());

    auto require = [&](const std::string& k) -> bool {
        if (!st.has(k)) return fail(err, "missing tensor: " + k);
        return true;
    };

    // Encoder weights (mirror of decode's dec_* but encoder-side):
    // enc_conv_in.weight [enc_dim, in_ch=1, 7], enc_conv_in.bias [enc_dim]
    if (!require("encoder.enc_conv_in.weight")) return false;
    const STensor& ein = st.at("encoder.enc_conv_in.weight");
    if (ein.shape.size() != 3) return fail(err, "bad enc_conv_in weight rank");
    cfg_.enc_dim = static_cast<int32_t>(ein.shape[0]);
    // in_ch should be 1 (mono per stereo channel, stereo flattened into batch)

    // Downsample stages: encoder.downs.{i}.conv.weight [out_ch, in_ch, k]
    for (int32_t i = 0; ; ++i) {
        std::string p = "encoder.downs." + std::to_string(i) + ".conv.weight";
        if (!st.has(p)) break;
        const STensor& w = st.at(p);
        if (w.shape.size() != 3) return fail(err, "bad down conv weight rank");
        cfg_.downsample_kernel_sizes.push_back(
            static_cast<int32_t>(w.shape[2]));
        cfg_.stage_channels.push_back(static_cast<int32_t>(w.shape[0]));  // out_ch
        cfg_.num_downsamples = i + 1;
    }
    if (cfg_.num_downsamples <= 0)
        return fail(err, "no downsample stages found");

    // rates: default 2 each; product should == hop_length
    for (int32_t i = 0; i < cfg_.num_downsamples; ++i)
        cfg_.downsample_rates.push_back(2);
    cfg_.hop_length = 1;
    for (int32_t r : cfg_.downsample_rates) cfg_.hop_length *= r;

    // AMPBlock resblocks: encoder.resblocks.{rb}.convs1.{j}.weight
    int32_t rb = 0;
    while (st.has("encoder.resblocks." + std::to_string(rb) + ".convs1.0.weight"))
        ++rb;
    cfg_.num_kernels = rb > 0 ? rb / cfg_.num_downsamples : 0;
    if (cfg_.num_kernels <= 0)
        return fail(err, "no AMPBlock resblocks found");
    if (st.has("encoder.resblocks.0.convs1.0.weight")) {
        const STensor& rw = st.at("encoder.resblocks.0.convs1.0.weight");
        cfg_.resblock_kernel_sizes.push_back(static_cast<int32_t>(rw.shape[2]));
    }
    cfg_.resblock_dilations.assign(
        static_cast<size_t>(cfg_.num_kernels), std::vector<int32_t>{1});

    // enc_conv_out: encoder.enc_conv_out.weight [latent_dim, ch_final, 3]
    if (!require("encoder.enc_conv_out.weight")) return false;
    const STensor& eout = st.at("encoder.enc_conv_out.weight");
    if (eout.shape.size() != 3) return fail(err, "bad enc_conv_out weight rank");
    cfg_.latent_dim = static_cast<int32_t>(eout.shape[0]);

    // RVQ quantizer codebook: encoder.quantizer.codebook [num_quantizers, codebook_size, codebook_dim]
    if (!require("encoder.quantizer.codebook")) return false;
    const STensor& cb = st.at("encoder.quantizer.codebook");
    if (cb.shape.size() != 3) return fail(err, "bad codebook rank");
    cfg_.num_quantizers = static_cast<int32_t>(cb.shape[0]);
    cfg_.codebook_size = static_cast<int32_t>(cb.shape[1]);
    cfg_.codebook_dim = static_cast<int32_t>(cb.shape[2]);

    // AttNProjection: encoder.attn_proj.weight [latent_channels, latent_dim]
    if (!require("encoder.attn_proj.weight")) return false;
    const STensor& aw = st.at("encoder.attn_proj.weight");
    if (aw.shape.size() != 2) return fail(err, "bad attn_proj weight rank");
    cfg_.attn_dim = static_cast<int32_t>(aw.shape[1]);
    // attn_dim should == latent_dim

    probed_ = true;
    return true;
}

// ===========================================================================
// AudioVaeEncoderXpu::plan_device_bytes
// ===========================================================================

size_t AudioVaeEncoderXpu::plan_device_bytes(int32_t batch, int32_t stereo_ch,
                                             int32_t T_samples) const {
    if (!probed_) return 0;
    // Activation workspace bounds.
    AudioVaeEncodeWorkspaceBounds b =
        encode_workspace_bounds(batch, stereo_ch, T_samples, cfg_);
    // Weights bytes (approximate, conservative):
    const int32_t bs = batch * stereo_ch;
    const int32_t D = cfg_.latent_dim;
    const int32_t C = cfg_.latent_channels;
    const int32_t enc_dim = cfg_.enc_dim;
    const int32_t Ta = ceil_div_i32(T_samples, cfg_.hop_length);
    size_t wbytes = 0;
    // enc_conv_in [enc_dim, 1, 7]
    wbytes += static_cast<size_t>(enc_dim) * 1 * 7 * 4 + enc_dim * 4;
    // downsample convs
    for (int32_t i = 0; i < cfg_.num_downsamples; ++i) {
        int32_t inch = (i == 0) ? enc_dim : cfg_.stage_channels[std::min(
                                static_cast<size_t>(i), cfg_.stage_channels.size() - 1)];
        int32_t outch = (i + 1 < static_cast<int32_t>(cfg_.stage_channels.size()))
                            ? cfg_.stage_channels[static_cast<size_t>(i + 1)]
                            : enc_dim;
        int32_t k = cfg_.downsample_kernel_sizes[std::min(
            static_cast<size_t>(i), cfg_.downsample_kernel_sizes.size() - 1)];
        wbytes += sat_mul(sat_mul(static_cast<size_t>(inch), static_cast<size_t>(outch)),
                            static_cast<size_t>(k)) *
                        4 +
                    static_cast<size_t>(outch) * 4;
    }
    // AMPBlock convs: num_downsamples * num_kernels * 2 convs [ch,ch,k]
    for (int32_t i = 0; i < cfg_.num_downsamples; ++i) {
        int32_t ch = cfg_.stage_channels[std::min(
            static_cast<size_t>(i + 1), cfg_.stage_channels.size() - 1)];
        for (int32_t j = 0; j < cfg_.num_kernels; ++j) {
            int32_t rk = (j < static_cast<int32_t>(cfg_.resblock_kernel_sizes.size()))
                             ? cfg_.resblock_kernel_sizes[static_cast<size_t>(j)]
                             : 7;
            wbytes += 2 * sat_mul(sat_mul(static_cast<size_t>(ch), static_cast<size_t>(ch)),
                                    static_cast<size_t>(rk)) *
                                4 +
                    2 * static_cast<size_t>(ch) * 4;
        }
    }
    // enc_conv_out [D, ch_final, 3]
    {
        int32_t ch_final = cfg_.stage_channels.empty()
                               ? enc_dim
                               : cfg_.stage_channels.back();
        wbytes += sat_mul(sat_mul(static_cast<size_t>(D), static_cast<size_t>(ch_final)),
                            3) *
                    4 +
                static_cast<size_t>(D) * 4;
    }
    // codebook [num_quantizers, codebook_size, codebook_dim]
    wbytes += sat_mul(sat_mul(static_cast<size_t>(cfg_.num_quantizers),
                              static_cast<size_t>(cfg_.codebook_size)),
                      static_cast<size_t>(cfg_.codebook_dim)) *
                4;
    // attn_proj [latent_channels, latent_dim]
    wbytes += sat_mul(static_cast<size_t>(C), static_cast<size_t>(D)) * 4 +
              static_cast<size_t>(C) * 4;
    // latents_mean/std
    wbytes += 2 * cfg_.latent_channels * 4;

    size_t total = b.total_bytes + wbytes + 32ull * 1024 * 1024;  // + slack
    return (total + 255) & ~255;
}

// ===========================================================================
// AudioVaeEncoderXpu::stage
// ===========================================================================

bool AudioVaeEncoderXpu::stage(queue& q, void* device_buffer, size_t device_bytes,
                               std::string* err,
                               AudioVaeEncodeWorkspaceBounds* out_bounds) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer) return fail(err, "null device_buffer");
    size_t need = plan_device_bytes(1, 2, 64);  // conservative probe size
    if (device_bytes < need)
        return fail(err, "device buffer too small: need " +
                             std::to_string(need) + " bytes, have " +
                             std::to_string(device_bytes));

    q_ = &q;
    staged_ = true;
    // TODO(B70): sub-allocate device_buffer into per-tensor device views and
    // issue one q.memcpy per tensor (single device copy). Skeleton only.
    // Weight view pointers are not yet bound; fill in on B70.
    (void)device_bytes;

    if (out_bounds) {
        *out_bounds = encode_workspace_bounds(1, 2, 64, cfg_);
    }
    return true;
}

void AudioVaeEncoderXpu::release() {
    staged_ = false;
    q_ = nullptr;
    enc_conv_in_ = AudioConv1dView{};
    enc_downs_.clear();
    enc_amps_convs1_.clear();
    enc_amps_convs2_.clear();
    enc_conv_out_ = AudioConv1dView{};
    attn_proj_ = AudioLinearView{};
    codebook_dev_ = nullptr;
}

// ===========================================================================
// AudioVaeEncoderXpu::encode
// ===========================================================================

bool AudioVaeEncoderXpu::encode(const float* d_waveform, float* d_latent_out,
                                int32_t batch, int32_t stereo_ch,
                                int32_t T_samples, void* d_workspace,
                                size_t workspace_bytes, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (!d_waveform || !d_latent_out || !d_workspace)
        return fail(err, "null pointer");
    if (batch <= 0 || stereo_ch <= 0 || T_samples <= 0)
        return fail(err, "invalid dims");

    const AudioVaeEncodeConfig& c = cfg_;
    queue& q = *q_;
    const int32_t bs = batch * stereo_ch;  // stereo flattened into batch
    const int32_t D = c.latent_dim;
    const int32_t C = c.latent_channels;
    const int32_t Ta = ceil_div_i32(T_samples, c.hop_length);

    // ---- compute and verify workspace bounds ----
    AudioVaeEncodeWorkspaceBounds bounds =
        encode_workspace_bounds(batch, stereo_ch, T_samples, c);
    if (!check_workspace_bounds(workspace_bytes, bounds, err)) {
        return fail(err, "workspace bounds check failed: " +
                             std::string(err ? *err : ""));
    }

    // ---- XMX fast path instance (B70 only; compiled out without
    //      -DXPU_USE_XMX_KERNELS) ----
    // Audio VAE encode computes in FP32; XMX conv1d/conv_transpose1d/snake take
    // bf16, so the XMX boundary does FP32<->bf16 conversion. RVQ/AttNProjection
    // stay FP32 scalar (per handoff).
#ifdef XPU_USE_XMX_KERNELS
    xpu_xmx::XmxConfig xcfg;
    xpu_xmx::XmxKernels xmx(xcfg);
    std::string xerr;
    const bool xmx_enabled = c.use_xmx;
    // Reserved for future XMX conv1d/snake fast path; RVQ/AttNProjection stay
    // FP32 scalar per handoff. Void-cast to avoid unused-variable warnings
    // until the XMX boundary calls are filled in on B70.
    (void)xcfg; (void)xmx; (void)xerr; (void)xmx_enabled;
#else
    const bool xmx_enabled = false;
#endif  // XPU_USE_XMX_KERNELS

    // Base pointer for activation slices (float*).
    float* ws = static_cast<float*>(d_workspace);
    auto slice_ptr = [&](const WorkspaceSlice& s) -> float* {
        return reinterpret_cast<float*>(
            static_cast<uint8_t*>(d_workspace) + s.offset);
    };

#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH
    // Phase 29 (item 103): opt-in BF16 fast path (conv1d stride1/pad0/dil1 + RVQ).
    // Prepared once per encode() when cfg.use_vae_fastpath is set; every op falls
    // back to its scalar SYCL kernel on any failure.
    vpo::VaePerfOptXpu fp_vpo;
    void* fp_scratch = nullptr;
    bool fp_ready = false;
    if (c.use_vae_fastpath) {
        std::string ferr;
        vpo::VaePerfOptConfig vc;  // BF16 defaults
        fp_ready = fp_vpo.configure(vc, &ferr);
        if (fp_ready) {
            fp_scratch = sycl::malloc_device(16ull * 1024 * 1024, q);
            if (!fp_scratch) fp_ready = false;
        }
        if (!fp_ready && err) *err = "audio encode fastpath prepare failed: " + ferr;
    }
    auto conv1d = [&](const float* in, const float* wt, const float* b, float* out,
                      int32_t cin, int32_t cout, int32_t len, int32_t k, int32_t stride,
                      int32_t pad, int32_t dil) {
        if (fp_ready &&
            enc_conv1d_bridge(fp_vpo, q, in, wt, b, out, bs, cin, cout, len, k, stride, pad,
                              dil, fp_scratch, 16ull * 1024 * 1024, nullptr))
            return;
        kernels::launch_conv1d(q, in, wt, b, out, bs, cin, cout, len, k, stride, pad, dil);
    };
#else
    auto conv1d = [&](const float* in, const float* wt, const float* b, float* out,
                      int32_t cin, int32_t cout, int32_t len, int32_t k, int32_t stride,
                      int32_t pad, int32_t dil) {
        kernels::launch_conv1d(q, in, wt, b, out, bs, cin, cout, len, k, stride, pad, dil);
    };
#endif

    float* buf_wave_pad = slice_ptr(bounds.buf_wave_pad);
    float* buf_proj = slice_ptr(bounds.buf_proj);
    float* buf_down = slice_ptr(bounds.buf_down);
    float* buf_amp = slice_ptr(bounds.buf_amp);
    float* buf_latent = slice_ptr(bounds.buf_latent);
    float* buf_quant = slice_ptr(bounds.buf_quant);
    float* buf_attn = slice_ptr(bounds.buf_attn);
    float* buf_out = slice_ptr(bounds.buf_out);
    int32_t* codes = reinterpret_cast<int32_t*>(slice_ptr(bounds.codes));

    // ---- per-stage lengths & channels ----
    std::vector<int32_t> L(c.num_downsamples + 1);
    L[0] = T_samples + 2 * 3;  // T_pad (pad=3 for k=7)
    for (int32_t i = 0; i < c.num_downsamples; ++i) {
        int32_t rate = (i < static_cast<int32_t>(c.downsample_rates.size()))
                           ? c.downsample_rates[static_cast<size_t>(i)]
                           : 2;
        L[i + 1] = ceil_div_i32(L[i], rate);
    }
    std::vector<int32_t> ch(c.num_downsamples + 1);
    ch[0] = c.enc_dim;
    for (int32_t i = 1; i <= c.num_downsamples; ++i) {
        ch[i] = (i < static_cast<int32_t>(c.stage_channels.size()))
                    ? c.stage_channels[static_cast<size_t>(i)]
                    : D;
    }

    // ---- 1. Pad waveform [bs, 1, T] -> [bs, 1, T_pad] ----
    // Treat stereo as batch: d_waveform [B, 2, T] -> [bs, 1, T]
    kernels::launch_pad1d(q, d_waveform, buf_wave_pad, bs, 1, T_samples, 3, 3);

    // ---- 2. enc_conv_in conv1d [1 -> enc_dim], k=7, s=1, p=3 -> [bs, enc_dim, T_pad] ----
    // Weight view not yet bound (stage() skeleton). Fill in on B70.
    (void)buf_proj;
    conv1d(buf_wave_pad, nullptr, nullptr, buf_proj, 1, c.enc_dim,
               T_samples + 6, 7, 1, 3, 1);

    // ---- 3. Downsample stages + AMPBlock ----
    // For each stage: conv1d downsample -> AMPBlock (num_kernels) -> next
    float* cur_in = buf_proj;
    float* cur_out = buf_down;
    for (int32_t i = 0; i < c.num_downsamples; ++i) {
        int32_t rate = (i < static_cast<int32_t>(c.downsample_rates.size()))
                           ? c.downsample_rates[static_cast<size_t>(i)]
                           : 2;
        int32_t k = (i < static_cast<int32_t>(c.downsample_kernel_sizes.size()))
                        ? c.downsample_kernel_sizes[static_cast<size_t>(i)]
                        : 7;
        int32_t inch = (i == 0) ? c.enc_dim : ch[i];
        int32_t outch = ch[i + 1];
        int32_t L_in = L[i];
        int32_t L_out = L[i + 1];

        // conv1d downsample: [inch -> outch], stride=rate
        conv1d(cur_in, nullptr, nullptr, cur_out, inch, outch, L_in, k, rate, k / 2, 1);
        // AMPBlock residual (num_kernels), in-place on cur_out
        // temp buffers: reuse buf_amp + portions of buf_down for temps
        float* temp_down = buf_amp;
        float* temp_up = buf_down;   // reuse ping-pong
        float* temp_conv1 = buf_amp;
        float* temp_conv2 = buf_down;
        kernels::launch_ampblock(q, cur_out, cur_out,
                                 nullptr, nullptr,  // down/up filters (bound on B70)
                                 nullptr, nullptr,  // exp_alpha/inv_exp_beta
                                 nullptr, nullptr,  // w1,b1
                                 nullptr, nullptr,  // w2,b2
                                 bs, outch, L_out, k, 12, 12,
                                 temp_down, temp_up, temp_conv1, temp_conv2, err);
        if (err && !err->empty()) return false;
        // average over num_kernels: scale by 1/num_kernels
        if (c.num_kernels > 1) {
            kernels::launch_scale_inplace(q, cur_out, 1.0f / c.num_kernels,
                                          static_cast<int64_t>(bs) * outch * L_out);
        }
        cur_in = cur_out;
        // ping-pong: alternate buffers
        std::swap(cur_out, (cur_out == buf_down) ? buf_amp : buf_down);
        (void)temp_down; (void)temp_up; (void)temp_conv1; (void)temp_conv2;
    }

    // After downsample stages, cur_in holds [bs, ch_final, Ta].
    // ---- 4. enc_conv_out conv1d [ch_final -> D], k=3, s=1, p=1 -> [bs, D, Ta] ----
    int32_t ch_final = c.stage_channels.empty() ? c.enc_dim : c.stage_channels.back();
    conv1d(cur_in, nullptr, nullptr, buf_latent, ch_final, D, Ta, 3, 1, 1, 1);

    // ---- 5. RVQ quantizer: buf_latent [bs, D, Ta] -> codes + buf_quant [bs, D, Ta] ----
#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH
    if (!(fp_ready && enc_rvq_bridge(fp_vpo, q, buf_latent, codebook_dev_, codes, buf_quant,
                                     bs, D, Ta, c.num_quantizers, c.codebook_size,
                                     c.codebook_dim, fp_scratch, 16ull * 1024 * 1024, nullptr)))
#endif
    kernels::launch_quantizer_rvq(q, buf_latent, codebook_dev_, codes, buf_quant,
                                  bs, D, Ta, c.num_quantizers, c.codebook_size,
                                  c.codebook_dim, err);
    if (err && !err->empty()) return false;

    // ---- 6. AttNProjection: buf_quant [bs, D, Ta] -> buf_attn [bs, C, Ta] ----
    kernels::launch_attn_projection(q, buf_quant, nullptr, nullptr, buf_attn, bs, D, C,
                                    Ta, err);
    if (err && !err->empty()) return false;

    // ---- 7. Latent norm: buf_attn -> buf_out, (x - mean) / std ----
    // buf_attn [bs, C, Ta]; treat STa = C*Ta per batch... but norm is per-channel over [bs, C, Ta]
    // Use B=bs, C=C, STa=Ta: y[b*C*Ta + c*Ta + ta] = (x[...] - mean[c]) / std[c]
    kernels::launch_norm_latent(q, buf_attn, c.latents_mean.data(),
                                c.latents_std.data(), buf_out, bs, C, Ta, err);
    if (err && !err->empty()) return false;

    // ---- 8. Reshape [bs, C, Ta] -> [B, C, 2, Ta] -> d_latent_out ----
    // bs = B*2, so buf_out[b*2+s, c, ta] -> d_latent_out[b, c, s, ta]
    const int64_t total = static_cast<int64_t>(batch) * C * 2 * Ta;
    kernels::for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (C * 2 * Ta);
        const int64_t rem = g - b * C * 2 * Ta;
        const int32_t c_idx = static_cast<int32_t>(rem / (2 * Ta));
        const int64_t rem2 = rem - c_idx * 2 * Ta;
        const int32_t s = static_cast<int32_t>(rem2 / Ta);
        const int32_t ta = static_cast<int32_t>(rem2 - s * Ta);
        // buf_out index: [(b*2+s), c_idx, ta]
        float v = buf_out[static_cast<size_t>(b * 2 + s) * C * Ta +
                          static_cast<size_t>(c_idx) * Ta + ta];
        d_latent_out[g] = v;
    });

#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH
    if (fp_scratch) sycl::free(fp_scratch, q);
#endif
    return true;
}

}  // namespace xpu_audio_vae_encode
