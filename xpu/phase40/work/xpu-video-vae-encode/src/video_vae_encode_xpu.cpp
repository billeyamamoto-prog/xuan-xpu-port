// video_vae_encode_xpu.cpp — MiniMax-H3 video VAE encoder on Intel XPU (SYCL).
//
// Ports xuan's VideoVaeMultiFrameEncoderCpu / EncoderFCN3D causal 3D CNN encoder
// (Apache-2.0, src/codecs/video_vae/) to SYCL + USM. Prototype: every conv /
// groupnorm is a SYCL kernel (see sycl_kernels.hpp); a production build can swap
// the conv kernels for oneDNN dnnl::convolution_forward and GroupNorm for an
// ESIMD/oneDNN fused op (see DESIGN.md).
//
// Compiles against oneAPI DPC++ (sycl/sycl.hpp). No GPU is required to compile;
// run requires a level_zero/opencl GPU queue.
#include "video_vae_encode_xpu.hpp"
#include "sycl_compat.hpp"
#include "detail_safetensors.hpp"
#include "sycl_kernels.hpp"

#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

#ifdef XPU_VO_USE_VAE_FASTPATH
// Phase 29 (item 103): opt-in BF16 fast path via xpu-vae-perf-opt conv3d_bf16
// (oneDNN bf16 convolution).  The perf-opt conv3d handles stride 1 / pad 0 /
// dilation 1 only, so a causal front-pad + reflect spatial pad is materialised
// first as a padded f32 tile; the conv then runs bf16 with f32 accumulation.
#include "vae_perf_opt.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>

namespace xpu_vae {

namespace {

// phase 17: the driver uses HostTensor (host-side weight copy) but the module
// never defined it.  Minimal definition: shape + f32 data.
struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// Impl
// ===========================================================================
struct VideoVaeEncoderXpu::Impl {
    sycl::queue* q = nullptr;          // not owned; caller keeps lifetime
    ComputeDType compute = ComputeDType::F32;
    bool loaded = false;
    bool staged = false;
    EncoderSchema schema;

    // Host weight copies (loaded by load()), then device USM copies (staged()).
    // Pure tensor data only; bias lives under "<prefix>.bias".
    std::map<std::string, HostTensor> host_weights;
    std::map<std::string, float*> dev_weights;

    // Pinned H2D staging (one max tile), per the port's memory-safety rule.
    float* pinned_staging = nullptr;
    size_t pinned_bytes = 0;

    ~Impl() { release(); }
    // phase 18: the .cpp defines Impl::encode_tile_moments_device out-of-line and
    // the public methods call impl_->is_staged(); neither was declared.
    bool is_staged() const noexcept { return staged; }
    bool encode_tile_moments_device(const float* norm_in, int32_t in_t, int32_t in_h,
                                    int32_t in_w, std::vector<float>& out_moments,
                                    int32_t& out_c, int32_t& out_t, int32_t& out_h,
                                    int32_t& out_w, std::string* err);
    void release() {
        for (auto& kv : dev_weights) {
            if (kv.second && q) sycl::free(kv.second, *q);
        }
        dev_weights.clear();
        if (pinned_staging && q) sycl::free(pinned_staging, *q);
        pinned_staging = nullptr;
        pinned_bytes = 0;
        staged = false;
        loaded = false;
        q = nullptr;
    }
};

// ===========================================================================
// VideoVaeEncoderXpu
// ===========================================================================
VideoVaeEncoderXpu::VideoVaeEncoderXpu() : impl_(std::make_unique<Impl>()) {}
VideoVaeEncoderXpu::~VideoVaeEncoderXpu() = default;
VideoVaeEncoderXpu::VideoVaeEncoderXpu(VideoVaeEncoderXpu&&) noexcept = default;
VideoVaeEncoderXpu& VideoVaeEncoderXpu::operator=(VideoVaeEncoderXpu&&) noexcept = default;

bool VideoVaeEncoderXpu::is_loaded() const noexcept { return impl_->loaded; }
bool VideoVaeEncoderXpu::is_staged() const noexcept { return impl_->staged; }
const EncoderSchema& VideoVaeEncoderXpu::schema() const noexcept { return impl_->schema; }

bool VideoVaeEncoderXpu::load(const std::string& path, std::string* err) {
    impl_->release();
    impl_->schema = EncoderSchema{};
    impl_->host_weights.clear();

    SafetensorsMmap st;
    if (!st.open(path, err)) return false;

    // Reject forbidden quantization (same policy as xuan).
    for (const auto& k : st.keys()) {
        std::string lk = k;
        for (auto& c : lk) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char* tok : {"int4", "fp4", "nf4", "awq", "gptq"}) {
            if (lk.find(tok) != std::string::npos) {
                return fail(err, "forbidden quantization key: " + k);
            }
        }
    }

    auto load_vec1d = [&](const std::string& key) -> bool {
        if (!st.has(key)) return fail(err, "missing tensor: " + key);
        const auto& e = st.at(key);
        if (e.shape.size() != 1 || e.shape[0] <= 0) return fail(err, "bad 1D tensor: " + key);
        std::vector<float>& out = impl_->host_weights[key].data;
        out.resize(static_cast<size_t>(e.shape[0]));
        impl_->host_weights[key].shape = {e.shape[0]};
        for (size_t i = 0; i < out.size(); ++i) out[i] = read_f32(e.data, e.dtype, i);
        return true;
    };
    auto load_conv = [&](const std::string& prefix) -> bool {
        if (!st.has(prefix + ".weight")) return fail(err, "missing conv weight: " + prefix);
        const auto& e = st.at(prefix + ".weight");
        if (e.shape.size() != 5) return fail(err, "bad 5D conv weight: " + prefix);
        HostTensor& hw = impl_->host_weights[prefix + ".weight"];
        hw.shape.assign(e.shape.begin(), e.shape.end());
        const size_t numel = static_cast<size_t>(e.shape[0]) * e.shape[1] * e.shape[2] *
                             e.shape[3] * e.shape[4];
        hw.data.resize(numel);
        for (size_t i = 0; i < numel; ++i) hw.data[i] = read_f32(e.data, e.dtype, i);
        if (st.has(prefix + ".bias")) {
            const auto& be = st.at(prefix + ".bias");
            if (be.shape.size() != 1 || static_cast<int64_t>(be.shape[0]) != e.shape[0]) {
                return fail(err, "bad conv bias: " + prefix);
            }
            auto& hb = impl_->host_weights[prefix + ".bias"];
            hb.shape = {e.shape[0]};
            hb.data.resize(static_cast<size_t>(be.shape[0]));
            for (size_t i = 0; i < hb.data.size(); ++i)
                hb.data[i] = read_f32(be.data, be.dtype, i);
        }
        return true;
    };
    auto load_norm = [&](const std::string& prefix) -> bool {
        if (!st.has(prefix + ".weight") || !st.has(prefix + ".bias")) {
            return fail(err, "missing norm: " + prefix);
        }
        const auto& we = st.at(prefix + ".weight");
        const auto& be = st.at(prefix + ".bias");
        if (we.shape.size() != 1 || be.shape.size() != 1 || we.shape[0] != be.shape[0] ||
            (we.shape[0] % 32) != 0) {
            return fail(err, "bad norm: " + prefix);
        }
        auto& hw = impl_->host_weights[prefix + ".weight"];
        hw.shape = {we.shape[0]};
        hw.data.resize(static_cast<size_t>(we.shape[0]));
        for (size_t i = 0; i < hw.data.size(); ++i) hw.data[i] = read_f32(we.data, we.dtype, i);
        auto& hb = impl_->host_weights[prefix + ".bias"];
        hb.shape = {be.shape[0]};
        hb.data.resize(static_cast<size_t>(be.shape[0]));
        for (size_t i = 0; i < hb.data.size(); ++i) hb.data[i] = read_f32(be.data, be.dtype, i);
        return true;
    };

    // conv_in
    if (!load_conv("encoder.conv_in")) return false;
    impl_->schema.in_channels =
        static_cast<int32_t>(impl_->host_weights.at("encoder.conv_in.weight").shape[1]);
    impl_->schema.base_channels =
        static_cast<int32_t>(impl_->host_weights.at("encoder.conv_in.weight").shape[0]);

    // Levels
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
    const int32_t num_levels = max_idx("encoder.down.") + 1;
    if (num_levels <= 0) return fail(err, "no encoder.down.* levels");
    impl_->schema.num_levels = num_levels;
    impl_->schema.level_max_blk.assign(static_cast<size_t>(num_levels), -1);
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        impl_->schema.level_max_blk[static_cast<size_t>(lv)] =
            max_idx("encoder.down." + std::to_string(lv) + ".block.");
    }

    for (int32_t lv = 0; lv < num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = max_idx(lpre + "block.");
        if (max_blk < 0) return fail(err, "empty level: " + lpre);
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            const bool has_conv1 = st.has(bpre + ".conv1.weight");
            const bool has_nin = st.has(bpre + ".nin_shortcut.weight");
            if (!has_conv1) continue;  // shortcut-only: identity handled by layout
            if (!load_norm(bpre + ".norm1") || !load_norm(bpre + ".norm2")) return false;
            if (!load_conv(bpre + ".conv1")) return false;
            if (!load_conv(bpre + ".conv2")) return false;
            if (has_nin && !load_conv(bpre + ".nin_shortcut")) return false;
            ++impl_->schema.total_res_blocks;
        }
        if (st.has(lpre + "downsample.conv.weight")) {
            if (!load_conv(lpre + "downsample.conv")) return false;
            ++impl_->schema.num_downsamples;
        }
    }
    if (!load_norm("encoder.norm_out")) return false;
    if (!load_conv("encoder.conv_out")) return false;

    impl_->schema.has_quant_conv = st.has("quant_conv.weight");
    if (impl_->schema.has_quant_conv && !load_conv("quant_conv")) return false;

    // space_down / time_down (mirror xuan metadata probing)
    impl_->schema.space_down.assign(static_cast<size_t>(num_levels), 1);
    impl_->schema.time_down.assign(static_cast<size_t>(num_levels), 1);
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight")) {
            impl_->schema.space_down[static_cast<size_t>(lv)] = 2;
        }
    }
    if (num_levels >= 3 && st.has("encoder.down.1.downsample.conv.weight") &&
        st.has("encoder.down.2.downsample.conv.weight")) {
        impl_->schema.time_down[1] = 2;
        impl_->schema.time_down[2] = 2;
    }

    impl_->schema.spatial_downsample_factor = 1;
    impl_->schema.temporal_downsample_factor = 1;
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight")) {
            impl_->schema.spatial_downsample_factor *=
                impl_->schema.space_down[static_cast<size_t>(lv)];
            impl_->schema.temporal_downsample_factor *=
                impl_->schema.time_down[static_cast<size_t>(lv)];
        }
    }

    // conv_out out_ch -> moments channels
    const auto& co_w = impl_->host_weights.at("encoder.conv_out.weight");
    impl_->schema.out_channels = static_cast<int32_t>(co_w.shape[0]);
    const int32_t moments_ch =
        impl_->schema.has_quant_conv
            ? static_cast<int32_t>(impl_->host_weights.at("quant_conv.weight").shape[0])
            : impl_->schema.out_channels;
    if (moments_ch <= 0 || (moments_ch % 2) != 0) return fail(err, "invalid moments channels");
    impl_->schema.moments_channels = moments_ch;
    impl_->schema.z_channels = moments_ch / 2;

    if (!load_vec1d("latents_mean") || !load_vec1d("latents_std")) {
        return fail(err, "missing latents_mean/std");
    }
    // phase 31: the schema vectors were never populated from host_weights (load
    // copy) so the check below could never pass.  Copy the loaded values.
    impl_->schema.latents_mean = impl_->host_weights.at("latents_mean").data;
    impl_->schema.latents_std = impl_->host_weights.at("latents_std").data;
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.z_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.z_channels) {
        return fail(err, "latents_mean/std size mismatch");
    }

    impl_->loaded = true;
    return true;
}

bool VideoVaeEncoderXpu::stage(sycl::queue& q, ComputeDType compute, std::string* err) {
    if (!impl_->loaded) return fail(err, "encoder not loaded");
    impl_->q = &q;
    impl_->compute = compute;

    impl_->pinned_bytes = kPinnedStagingBytes;
    impl_->pinned_staging = static_cast<float*>(sycl::malloc_host(impl_->pinned_bytes, q));
    if (!impl_->pinned_staging) return fail(err, "malloc_host staging failed");

    // Upload weights through pinned staging (host -> pinned staging -> device),
    // chaining events so each upload completes before the next starts. This avoids
    // the race where the host vector could be modified while an async memcpy is
    // still in flight, and guarantees all weights are staged before stage()
    // returns. The pinned buffer is reused in chunks for weights larger than 32 MiB.
    // phase 18: sycl::event is not contextually convertible to bool (it has no
    // operator bool); track "have a pending upload" with an explicit flag, and
    // address the USM buffers as byte pointers via reinterpret_cast (a
    // static_cast between float* and char* is ill-formed).  Chaining is done
    // with the previous event (in-order queue: all queued memcpys already run
    // in submission order).
    sycl::event upload_event;
    bool have_upload = false;
    for (auto& kv : impl_->host_weights) {
        const std::vector<float>& data = kv.second.data;
        if (data.empty()) continue;
        const size_t nbytes = data.size() * sizeof(float);
        float* dev = static_cast<float*>(sycl::malloc_device(nbytes, q));
        if (!dev) return fail(err, "malloc_device weight failed: " + kv.first);
        size_t offset = 0;
        while (offset < nbytes) {
            const size_t chunk = std::min(nbytes - offset, impl_->pinned_bytes);
            // host -> pinned staging (synchronous host memcpy into pinned memory)
            std::memcpy(impl_->pinned_staging,
                        reinterpret_cast<const char*>(data.data()) + offset,
                        chunk);
            // pinned staging -> device.  phase 31 fix: the pinned buffer is
            // reused for the next chunk, so the async memcpy MUST complete
            // before the host overwrites it (the old event-chained version
            // raced: weights could be uploaded from a partially-overwritten
            // staging buffer -> nondeterministic weights; phase 14 waited per
            // chunk).  The queue is in-order anyway.
            if (have_upload) {
                upload_event = q.memcpy(reinterpret_cast<char*>(dev) + offset,
                                        impl_->pinned_staging, chunk, upload_event);
            } else {
                upload_event = q.memcpy(reinterpret_cast<char*>(dev) + offset,
                                        impl_->pinned_staging, chunk);
            }
            upload_event.wait();  // chunk copy landed before the host reuses pinned
            have_upload = true;
            offset += chunk;
        }
        impl_->dev_weights[kv.first] = dev;
    }
    if (have_upload) upload_event.wait();
    impl_->staged = true;
    return true;
}

void VideoVaeEncoderXpu::release() { impl_->release(); }

size_t VideoVaeEncoderXpu::plan_memory_bytes(int32_t max_clip_t, int32_t max_tile_h,
                                             int32_t max_tile_w) const {
    if (!impl_) return 0;
    const EncoderSchema& s = impl_->schema;
    size_t weight_bytes = 0;
    for (const auto& kv : impl_->host_weights)
        weight_bytes += kv.second.data.size() * sizeof(float);
    const int32_t ratio = s.spatial_downsample_factor ? s.spatial_downsample_factor : 16;
    const int32_t tr = s.temporal_downsample_factor ? s.temporal_downsample_factor : 4;
    const int32_t tpk = (s.clip_length + tr - 1) / tr;
    size_t act_bytes = static_cast<size_t>(3) * max_clip_t * max_tile_h * max_tile_w *
                       sizeof(float);  // input tile
    act_bytes += static_cast<size_t>(s.moments_channels) * tpk * (max_tile_h / ratio) *
                 (max_tile_w / ratio) * sizeof(float);  // moments tile
    act_bytes += static_cast<size_t>(s.base_channels) * max_clip_t * max_tile_h * max_tile_w *
                 sizeof(float);  // one conv activation buffer
    return weight_bytes + act_bytes + kPinnedStagingBytes;
}

// ---------------------------------------------------------------------------
// Small device helpers
// ---------------------------------------------------------------------------
namespace {

float* device_alloc(sycl::queue& q, size_t nfloats, std::string* err) {
    float* p = static_cast<float*>(sycl::malloc_device(nfloats * sizeof(float), q));
    if (!p && err) *err = "malloc_device failed";
    return p;
}
void device_free(sycl::queue& q, float* p) {
    if (p) sycl::free(p, q);
}

const float* dev_ptr_or_null(const std::map<std::string, float*>& dw,
                             const std::string& key) {
    auto it = dw.find(key);
    return it == dw.end() ? nullptr : it->second;
}

}  // namespace

#ifdef XPU_VO_USE_VAE_FASTPATH
namespace {
namespace vpo = xpu_vae_perf_opt;

// f32 -> bf16 device conversion (RNE) for the bridge boundary.
inline void enc_f32_to_bf16(sycl::queue& q, const float* src, __hip_bfloat16* dst, int64_t n) {
    xpu_vae::sycl_kernels::for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        dst[g] = __hip_bfloat16(vpo::f32_to_bf16_rne(src[g]));
    });
}
inline void enc_bf16_to_f32(sycl::queue& q, const __hip_bfloat16* src, float* dst, int64_t n) {
    xpu_vae::sycl_kernels::for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        dst[g] = vpo::bf16_to_f32(src[g].bits);
    });
}

// Materialise the padded input [C, T+front_t, H+top+bottom, W+left+right] f32:
//   temporal: front zeros (causal) and zero tail pad (only front_t used by the
//   stride-1 conv with pad 0: we pad exactly front_t in front; no tail pad needed
//   because out_t = in_t + front_t - kt + 1), spatial: reflect padding.
inline void enc_pad_input(sycl::queue& q, const float* in, int32_t C, int32_t T, int32_t H, int32_t W,
                          int32_t front_t, int32_t ptop, int32_t pbottom, int32_t pleft,
                          int32_t pright, float* out) {
    const int32_t Tp = T + front_t;
    const int32_t Hp = H + ptop + pbottom;
    const int32_t Wp = W + pleft + pright;
    const int64_t total = static_cast<int64_t>(C) * Tp * Hp * Wp;
    auto reflect = [](int32_t idx, int32_t len) {
        if (len <= 1) return 0;
        while (idx < 0 || idx >= len) idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
        return idx;
    };
    xpu_vae::sycl_kernels::for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t w_idx = g % Wp;
        int64_t rem = g / Wp;
        const int64_t h_idx = rem % Hp;
        rem /= Hp;
        const int64_t t_idx = rem % Tp;
        const int64_t c = rem / Tp;
        float v = 0.0f;
        if (t_idx >= front_t) {
            const int32_t ti = static_cast<int32_t>(t_idx - front_t);
            const int32_t hi = reflect(static_cast<int32_t>(h_idx) - ptop, H);
            const int32_t wi = reflect(static_cast<int32_t>(w_idx) - pleft, W);
            v = in[((c * T + ti) * H + hi) * W + wi];
        }
        out[g] = v;
    });
}
}  // namespace
#endif  // XPU_VO_USE_VAE_FASTPATH

// ===========================================================================
// Impl::encode_tile_moments_device  (device forward of EncoderFCN3D + quant_conv)
// ===========================================================================
bool VideoVaeEncoderXpu::Impl::encode_tile_moments_device(
    const float* norm_in, int32_t in_t, int32_t in_h, int32_t in_w,
    std::vector<float>& out_moments, int32_t& out_c, int32_t& out_t, int32_t& out_h,
    int32_t& out_w, std::string* err) {
    if (!q || !loaded) return fail(err, "encoder not staged");
    sycl::queue& q = *this->q;
    const EncoderSchema& s = schema;

    // ---- XMX fast path instance (B70 only; compiled out without
    //      -DXPU_USE_XMX_KERNELS) ----
    // Video VAE encode is FP32 throughout; XMX conv3d_bf16 takes bf16, so we
    // convert FP32<->bf16 at the XMX boundary. This is safe (bf16 has enough
    // range for VAE activations) but adds conversion overhead; verify on B70.
#ifdef XPU_USE_XMX_KERNELS
    xpu_xmx::XmxConfig xcfg;
    xpu_xmx::XmxKernels xmx(xcfg);
    std::string xerr;
    const bool xmx_enabled = s.use_xmx;
#else
    const bool xmx_enabled = false;
#endif  // XPU_USE_XMX_KERNELS

#ifdef XPU_VO_USE_VAE_FASTPATH
    // phase 29 (item 103): opt-in BF16 conv3d fast path (xpu-vae-perf-opt).
    // One manager per tile forward; the conv bridge materialises the causal
    // front-pad/reflect pad and calls oneDNN bf16 conv3d (stride 1, pad 0).
    vpo::VaePerfOptXpu fp_vpo;
    bool fp_ready = false;
    bool want_fp = s.use_vae_fastpath;
    if (!want_fp) {
        const char* e = std::getenv("P31_VIDEO_FAST");
        if (e && e[0] && e[0] != '0') want_fp = true;
    }
    if (want_fp) {
        std::string ferr;
        vpo::VaePerfOptConfig vc;
        fp_ready = fp_vpo.configure(vc, &ferr);
        if (!fp_ready) { if (err) *err = "video encode fastpath configure failed: " + ferr; }
    }
    auto fp_conv3d = [&](int32_t cin, const float* in_ptr, int32_t in_t_, int32_t in_h_, int32_t in_w_,
                         float* out_dev, int32_t och, int32_t kt, int32_t kh, int32_t kw,
                         int32_t out_t, int32_t out_h, int32_t out_w, int32_t front_t,
                         int32_t ptop, int32_t pbottom, int32_t pleft, int32_t pright,
                         int32_t stride_t, int32_t stride_h, int32_t stride_w,
                         bool fuse_silu, const float* wdev, const float* bdev) -> bool {
        if (!fp_ready || stride_t != 1 || stride_h != 1 || stride_w != 1) return false;
        if (fuse_silu) return false;  // the conv3d_bf16 has no SiLU epilogue; scalar fuses it
        const int32_t Tp = in_t_ + front_t;
        const int32_t Hp = in_h_ + ptop + pbottom;
        const int32_t Wp = in_w_ + pleft + pright;
        const int64_t in_numel = static_cast<int64_t>(cin) * Tp * Hp * Wp;
        const int64_t w_numel = static_cast<int64_t>(och) * cin * kt * kh * kw;
        const int64_t onum = static_cast<int64_t>(och) * out_t * out_h * out_w;
        float* pad_f32 = static_cast<float*>(sycl::malloc_device(in_numel * sizeof(float), q));
        __hip_bfloat16* pad_bf = static_cast<__hip_bfloat16*>(sycl::malloc_device(in_numel * sizeof(__hip_bfloat16), q));
        __hip_bfloat16* w_bf = static_cast<__hip_bfloat16*>(sycl::malloc_device(w_numel * sizeof(__hip_bfloat16), q));
        __hip_bfloat16* b_bf = bdev ? static_cast<__hip_bfloat16*>(sycl::malloc_device(static_cast<size_t>(och) * sizeof(__hip_bfloat16), q)) : nullptr;
        __hip_bfloat16* out_bf = static_cast<__hip_bfloat16*>(sycl::malloc_device(onum * sizeof(__hip_bfloat16), q));
        const size_t wsb = ((static_cast<size_t>(vpo::VaePerfOptXpu::conv3d_workspace_bytes(
            1, cin, Tp, Hp, Wp, och, kt, kh, kw)) + 255) & ~size_t(255));
        void* wsbuf = sycl::malloc_device(wsb, q);
        bool ok = pad_f32 && pad_bf && w_bf && (!bdev || b_bf) && out_bf && wsbuf;
        if (ok) {
            enc_pad_input(q, in_ptr, cin, in_t_, in_h_, in_w_, front_t, ptop, pbottom,
                          pleft, pright, pad_f32);
            enc_f32_to_bf16(q, pad_f32, pad_bf, in_numel);
            enc_f32_to_bf16(q, wdev, w_bf, w_numel);
            if (bdev) enc_f32_to_bf16(q, bdev, b_bf, och);
            int32_t oT = 0, oH = 0, oW = 0;
            std::string ferr;
            ok = fp_vpo.conv3d_bf16(q, pad_bf, 1, cin, Tp, Hp, Wp, w_bf, och, kt, kh, kw,
                                    bdev ? b_bf : nullptr, out_bf, oT, oH, oW, &ferr, wsbuf, wsb);
            if (ok && (oT != out_t || oH != out_h || oW != out_w)) ok = false;
            if (ok) enc_bf16_to_f32(q, out_bf, out_dev, onum);
        }
        sycl::free(pad_f32, q); sycl::free(pad_bf, q); sycl::free(w_bf, q);
        if (b_bf) sycl::free(b_bf, q);
        sycl::free(out_bf, q); sycl::free(wsbuf, q);
        return ok;
    };
#else
    auto fp_conv3d = [](auto&&... ) -> bool { return false; };
#endif  // XPU_VO_USE_VAE_FASTPATH

#if defined(XPU_USE_XMX_KERNELS) || defined(XPU_VO_USE_VAE_FASTPATH)
    // FP32 <-> bf16 conversion helpers (elementwise, <= 98,304 work-items).
    // Only used by the XMX / perf-opt BF16 fast paths (both take bf16 buffers).
    auto f32_to_bf16_dev = [&](const float* src, __hip_bfloat16* dst, int64_t n) {
        xpu_vae::sycl_kernels::for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
            uint32_t u;
            std::memcpy(&u, &src[g], sizeof(u));
            uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            dst[g] = __hip_bfloat16(static_cast<uint16_t>(r >> 16));
        });
    };
    auto bf16_to_f32_dev = [&](const __hip_bfloat16* src, float* dst, int64_t n) {
        xpu_vae::sycl_kernels::for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
            uint32_t u = static_cast<uint32_t>(src[g].bits) << 16;
            std::memcpy(&dst[g], &u, sizeof(dst[g]));
        });
    };
#endif

    std::vector<float*> bufs;  // all device allocs made here; freed at the end
    auto add_buf = [&](float* p) { if (p) bufs.push_back(p); };
    auto free_all = [&]() {
        for (float* p : bufs) device_free(q, p);
        bufs.clear();
    };
    // phase 34 (item 112): per-layer lifetime free (the phase-14 verified TileCtx::free_ptr
    // design).  The phase-29..33 tree keeps EVERY intermediate device buffer alive until the
    // tile forward ends; for a 256x256 tile at T=17 that is ~18.5 GiB (phase 14 measured
    // before-lifetime-free 18,512 MiB for 512x768), which leaves no headroom under the 24 GiB
    // VRAM target for the larger shapes.  free_ptr drops one buffer from the owned list and
    // frees it immediately (all kernels are on one in-order queue: no in-flight references).
    auto free_ptr = [&](float* p) {
        if (!p) return;
        for (size_t i = 0; i < bufs.size(); ++i) {
            if (bufs[i] == p) {
                device_free(q, p);
                bufs[i] = bufs.back();
                bufs.pop_back();
                return;
            }
        }
    };

    const int64_t in_numel = static_cast<int64_t>(s.in_channels) * in_t * in_h * in_w;
    float* cur = device_alloc(q, in_numel, err);
    if (!cur) { free_all(); return false; }
    q.memcpy(cur, norm_in, in_numel * sizeof(float));
    add_buf(cur);

    int32_t cur_c = s.in_channels, cur_t = in_t, cur_h = in_h, cur_w = in_w;

    auto gn_silu = [&](float* in_ptr, int32_t c_, int32_t t_, int32_t h_, int32_t w_,
                       const std::string& nwk, const std::string& nbk,
                       float*& out_ptr) -> bool {
        if (std::getenv("P31_VDBG")) std::fprintf(stderr, "[gn] %s c=%d t=%d h=%d w=%d\n", nwk.c_str(), c_, t_, h_, w_);
        const float* gamma = dev_weights.at(nwk);
        const float* beta = dev_weights.at(nbk);
        const int64_t ng = static_cast<int64_t>(t_) * 32;
        float* mean_dev = device_alloc(q, ng, err);
        float* rstd_dev = device_alloc(q, ng, err);
        if (!mean_dev || !rstd_dev) {
            device_free(q, mean_dev);
            device_free(q, rstd_dev);
            return false;
        }
        xpu_vae::sycl_kernels::launch_groupnorm_stats(q, in_ptr, mean_dev, rstd_dev,
                                                      c_, t_, h_, w_, 32, 1e-6f);
        int64_t out_numel = static_cast<int64_t>(c_) * t_ * h_ * w_;
        float* out_dev = device_alloc(q, out_numel, err);
        if (!out_dev) {
            device_free(q, mean_dev);
            device_free(q, rstd_dev);
            return false;
        }
        add_buf(out_dev);
        xpu_vae::sycl_kernels::launch_groupnorm_silu(q, in_ptr, gamma, beta, mean_dev, rstd_dev,
                                                     out_dev, c_, t_, h_, w_, 32);
        device_free(q, mean_dev);
        device_free(q, rstd_dev);
        out_ptr = out_dev;
        return true;
    };

    // phase 33 (item 111): `front_t` is the CAUSAL FRONT-ONLY temporal pad
    // (k_t - 1 zeros in front, none at the back) — the reference CausalConv3d
    // semantics, the same convention as Conv3dSpec.front_t / the kernel body /
    // phase-14 verified.  The phase-31 `2 * pad_t` double-counted the front pad
    // (stride-1 layer out_t = in_t + 2: the time chain 17 -> 43 tokens instead
    // of 17 -> 5) and made the caller dims disagree with the kernel's front-only
    // out_t by one frame, so the caller must use `in_t + front_t - k_t`.
    auto run_conv = [&](const std::string& wkey, const std::string& bkey,
                        int32_t stride_t, int32_t stride_h, int32_t stride_w,
                        int32_t front_t, int32_t pad_top, int32_t pad_bottom,
                        int32_t pad_left, int32_t pad_right, bool fuse_silu,
                        float* in_ptr, int32_t in_t_, int32_t in_h_, int32_t in_w_,
                        float*& out_ptr, int32_t& ot, int32_t& oh, int32_t& ow) -> bool {
        const HostTensor& hw = host_weights.at(wkey);
        const float* wdev = dev_weights.at(wkey);
        const float* bdev = dev_ptr_or_null(dev_weights, bkey);
        int32_t kt = static_cast<int32_t>(hw.shape[2]);
        int32_t kh = static_cast<int32_t>(hw.shape[3]);
        int32_t kw = static_cast<int32_t>(hw.shape[4]);
        int32_t och = static_cast<int32_t>(hw.shape[0]);
        // phase 33 (item 111): the conv's input-channel count must come from the
        // WEIGHT (hw.shape[1]), not from the mutable `cur_c` tracker.  `cur_c` is
        // updated by the previous run_conv to that conv's OUTPUT channels, so the
        // nin_shortcut branch (which runs AFTER conv1 on the same block input
        // `cur`) was using conv1's out_ch as the shortcut's in_ch: e.g. at
        // down.1.block.0 the 1x1x1 shortcut weight [256,128,1,1,1] was applied
        // with in_ch=256 instead of 128 -> wrong values (P33_DBG_ABS: the GPU
        // 1x16x16 diverged from the CPU harness/oracle exactly at .nin) and OOB
        // weight-row reads.  The harness (which uses hw.shape[1]) matched torch.
        int32_t ich = static_cast<int32_t>(hw.shape[1]);
        if (ich <= 0) return false;
        if (front_t < 0 || front_t >= kt) return false;  // causal front-only pad: 0..k_t-1
        int32_t t_num = in_t_ + front_t - kt;
        int32_t h_num = in_h_ + pad_top + pad_bottom - kh;
        int32_t w_num = in_w_ + pad_left + pad_right - kw;
        if (t_num < 0 || h_num < 0 || w_num < 0) return false;
        ot = t_num / stride_t + 1;
        oh = h_num / stride_h + 1;
        ow = w_num / stride_w + 1;
        int64_t onum = static_cast<int64_t>(och) * ot * oh * ow;
        if (std::getenv("P31_VDBG")) std::fprintf(stderr, "[conv] %s in[%d,%d,%d,%d] -> k[%d,%d,%d] st[%d,%d,%d] front[%d|%d,%d,%d,%d] out[%d,%d,%d,%d]\n", wkey.c_str(), ich, in_t_, in_h_, in_w_, kt, kh, kw, stride_t, stride_h, stride_w, front_t, pad_top, pad_bottom, pad_left, pad_right, ot, oh, ow, 0);
        float* out_dev = device_alloc(q, onum, err);
        if (!out_dev) return false;
        add_buf(out_dev);
        xpu_vae::sycl_kernels::Conv3dSpec spec{wdev, bdev, ich, och, kt, kh, kw, stride_t, stride_h, stride_w,
                        front_t, pad_top, pad_bottom, pad_left, pad_right, fuse_silu};
        // ---- Fast path: oneDNN conv3d -> XMX conv3d_bf16 -> scalar SYCL fallback.
        // oneDNN works in native FP32 (best parity); XMX converts FP32<->bf16 at the
        // boundary (acceptable range, verify relL2 on B70).
        bool conv_ok = false;
        // phase 29 (item 103): opt-in BF16 fast path first.
        if (!conv_ok) {
            conv_ok = fp_conv3d(ich, in_ptr, in_t_, in_h_, in_w_, out_dev, och, kt, kh, kw,
                                ot, oh, ow, front_t, pad_top, pad_bottom, pad_left, pad_right,
                                stride_t, stride_h, stride_w, fuse_silu, wdev, bdev);
        }
#ifdef XPU_VAE_USE_ONEDNN
        if (!conv_ok) {
            conv_ok = xpu_vae::sycl_kernels::launch_onednn_conv3d(
                q, in_ptr, in_t_, in_h_, in_w_,
                out_dev, ot, oh, ow, spec);
        }
#endif  // XPU_VAE_USE_ONEDNN
#ifdef XPU_USE_XMX_KERNELS
        if (!conv_ok && xmx_enabled) {
            int64_t in_numel = static_cast<int64_t>(ich) * in_t_ * in_h_ * in_w_;
            int64_t w_numel = static_cast<int64_t>(och) * ich * kt * kh * kw;
            __hip_bfloat16* in_bf16 = static_cast<__hip_bfloat16*>(
                sycl::malloc_device(in_numel * sizeof(__hip_bfloat16), q));
            __hip_bfloat16* w_bf16 = static_cast<__hip_bfloat16*>(
                sycl::malloc_device(w_numel * sizeof(__hip_bfloat16), q));
            __hip_bfloat16* out_bf16 = static_cast<__hip_bfloat16*>(
                sycl::malloc_device(onum * sizeof(__hip_bfloat16), q));
            if (in_bf16 && w_bf16 && out_bf16) {
                f32_to_bf16_dev(in_ptr, in_bf16, in_numel);
                f32_to_bf16_dev(wdev, w_bf16, w_numel);
                int32_t xot = 0, xoh = 0, xow = 0;
                bool xmx_ok = xmx.conv3d_bf16(
                    in_bf16, 1, ich, in_t_, in_h_, in_w_,
                    w_bf16, och, kt, kh, kw,
                    nullptr,          // bf16 bias: convert on B70 (nullptr -> zero bias)
                    out_bf16, xot, xoh, xow,
                    q, &xerr);
                if (xmx_ok && xot == ot && xoh == oh && xow == ow) {
                    bf16_to_f32_dev(out_bf16, out_dev, onum);
                    conv_ok = true;
                }
                sycl::free(out_bf16, q);
            }
            if (w_bf16) sycl::free(w_bf16, q);
            if (in_bf16) sycl::free(in_bf16, q);
        }
#endif  // XPU_USE_XMX_KERNELS
        if (!conv_ok) {
            xpu_vae::sycl_kernels::launch_causal_conv3d(q, in_ptr, in_t_, in_h_, in_w_,
                                                        out_dev, ot, oh, ow, spec);
        }
        cur_c = och;
        out_ptr = out_dev;
        return true;
    };

    auto res_add = [&](float* io_ptr, const float* residual, int64_t numel) {
        xpu_vae::sycl_kernels::launch_add_residual(q, io_ptr, residual, numel);
    };

    // phase 33 debug hook: P33_DBG_ABS=1 prints the absmax (and mean of the
    // first few values) of the current tensor after each stage.  Uses a pinned
    // staging copy (host data only via pinned staging).  No-op unless set.
    auto dbg_abs = [&](const char* tag, const float* p, int64_t n) {
        if (!std::getenv("P33_DBG_ABS")) return;
        n = std::min<int64_t>(n, 1 << 22);
        std::vector<float> h(static_cast<size_t>(n));
        q.memcpy(h.data(), p, n * sizeof(float));
        q.wait();
        float am = 0.0f, mn = 1e30f;
        bool fin = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(h[i])) fin = false;
            am = std::fmax(am, std::fabs(h[i]));
        }
        std::fprintf(stderr, "[dbg] %-34s n=%lld absmax=%.6f finite=%d first=%.6f\n", tag,
                     static_cast<long long>(n), am, fin ? 1 : 0, h.empty() ? 0.0f : h[0]);
    };

    // ---- conv_in ----
    {
        const HostTensor& hw = host_weights.at("encoder.conv_in.weight");
        int32_t kt = static_cast<int32_t>(hw.shape[2]);
        int32_t sp = static_cast<int32_t>(hw.shape[3]) / 2;
        int32_t front_t = kt - 1;  // causal front pad: k_t-1 zeros (xuan CausalConv3d)
        float* nxt = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv("encoder.conv_in.weight", "encoder.conv_in.bias", 1, 1, 1,
                      front_t, sp, sp, sp, sp, false, cur, cur_t, cur_h, cur_w,
                      nxt, ot, oh, ow)) {
            free_all();
            return false;
        }
        cur = nxt;
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("conv_in", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }

    for (int32_t lv = 0; lv < s.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = s.level_max_blk[static_cast<size_t>(lv)];
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (host_weights.count(bpre + ".conv1.weight") == 0) {
                // shortcut-only / identity block: apply nin shortcut if present, else identity
                if (host_weights.count(bpre + ".nin_shortcut.weight")) {
                    const HostTensor& hw = host_weights.at(bpre + ".nin_shortcut.weight");
                    int32_t kt = static_cast<int32_t>(hw.shape[2]);
                    int32_t front_t = kt / 2;  // identity-block nin_shortcut: kt/2 (1x1x1 -> 0)
                    int32_t ot = 0, oh = 0, ow = 0;
                    float* nxt = nullptr;
                    if (!run_conv(bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1, 1,
                                  front_t, 0, 0, 0, 0, false, cur, cur_t, cur_h, cur_w,
                                  nxt, ot, oh, ow)) {
                        free_all();
                        return false;
                    }
                    cur = nxt;
                    cur_t = ot;
                    cur_h = oh;
                    cur_w = ow;
                }
                continue;
            }
            float* t1 = nullptr;
            float* t2 = nullptr;
            float* sc = nullptr;
            // norm1 + silu
            if (!gn_silu(cur, cur_c, cur_t, cur_h, cur_w,
                         bpre + ".norm1.weight", bpre + ".norm1.bias", t1)) {
                free_all();
                return false;
            }
            // conv1
            {
                const HostTensor& hw = host_weights.at(bpre + ".conv1.weight");
                int32_t kt = static_cast<int32_t>(hw.shape[2]);
                int32_t sp = static_cast<int32_t>(hw.shape[3]) / 2;
                int32_t front_t = kt - 1;  // causal front pad
                int32_t ot = 0, oh = 0, ow = 0;
                if (!run_conv(bpre + ".conv1.weight", bpre + ".conv1.bias", 1, 1, 1,
                              front_t, sp, sp, sp, sp, false, t1, cur_t, cur_h, cur_w,
                              t2, ot, oh, ow)) {
                    free_all();
                    return false;
                }
                dbg_abs((bpre + ".conv1").c_str(), t2, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
            }
            // nin shortcut (on cur)
            bool has_nin = host_weights.count(bpre + ".nin_shortcut.weight") != 0;
            if (has_nin) {
                const HostTensor& hw = host_weights.at(bpre + ".nin_shortcut.weight");
                int32_t kt = static_cast<int32_t>(hw.shape[2]);
                int32_t front_t = kt - 1;  // causal front pad
                int32_t ot = 0, oh = 0, ow = 0;
                if (!run_conv(bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1, 1,
                              front_t, 0, 0, 0, 0, false, cur, cur_t, cur_h, cur_w,
                              sc, ot, oh, ow)) {
                    free_all();
                    return false;
                }
                dbg_abs((bpre + ".nin").c_str(), sc, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
            }
            // phase 34: t1 (norm1+silu of cur) was only read by conv1 -> dead now;
            // the block's input `cur` is still needed as the residual when there is no
            // nin_shortcut (sc == nullptr), so it stays alive until after res_add.
            free_ptr(t1);
            // norm2 + silu on t2 (in-place)
            if (!gn_silu(t2, cur_c, cur_t, cur_h, cur_w,
                         bpre + ".norm2.weight", bpre + ".norm2.bias", t2)) {
                free_all();
                return false;
            }
            // conv2 on t2
            float* t3 = nullptr;
            {
                const HostTensor& hw = host_weights.at(bpre + ".conv2.weight");
                int32_t kt = static_cast<int32_t>(hw.shape[2]);
                int32_t sp = static_cast<int32_t>(hw.shape[3]) / 2;
                int32_t front_t = kt - 1;  // causal front pad
                int32_t ot = 0, oh = 0, ow = 0;
                if (!run_conv(bpre + ".conv2.weight", bpre + ".conv2.bias", 1, 1, 1,
                              front_t, sp, sp, sp, sp, false, t2, cur_t, cur_h, cur_w,
                              t3, ot, oh, ow)) {
                    free_all();
                    return false;
                }
            }
            // t3 = conv2_out + (sc or cur) ; cur = t3
            int64_t out_numel = static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w;
            res_add(t3, sc ? sc : cur, out_numel);
            // phase 34: t2 (input of conv2) is dead after conv2; the block's input
            // `cur` (residual) and the separately allocated nin_shortcut `sc` are dead
            // after the add.
            free_ptr(t2);
            free_ptr(cur);
            if (sc) free_ptr(sc);
            cur = t3;
            dbg_abs(bpre.c_str(), cur, out_numel);
            // cur_t/h/w already updated by run_conv (conv2 out dims == cur_t/h/w for 3x3 stride1 pad)
        }
        // downsample (if this level has one)
        if (s.space_down[static_cast<size_t>(lv)] == 2 ||
            s.time_down[static_cast<size_t>(lv)] > 1) {
            const std::string dpre = lpre + "downsample.conv.";
            if (host_weights.count(dpre + "weight")) {
                const HostTensor& hw = host_weights.at(dpre + "weight");
                int32_t st_t = s.time_down[static_cast<size_t>(lv)];
                int32_t st_s = s.space_down[static_cast<size_t>(lv)];
                int32_t kt = static_cast<int32_t>(hw.shape[2]);
                int32_t front_t = kt - 1;  // causal front pad: k_t-1 zeros
                int32_t ot = 0, oh = 0, ow = 0;
                bool space2 = (st_s == 2);
                // phase 33 (item 111): reference Downsample3D is
                // CausalConv3d(k=3, padding=(1,0,0), stride=(t,2,2)) -> spatial pad
                // (top,bottom,left,right) = (0,1,0,1) reflect when space_stride==2,
                // else none (phase-14 verified F4).  Phase 31 mistakenly passed a
                // symmetric 1/1/1/1 (sp_pad x4) -> every downsample spatial edge
                // frame differed from the reference (CPU harness/oracle use 0/1/0/1;
                // first divergence found by P33_DBG_ABS at down.0.downsample).
                const int32_t pt = 0, pb = space2 ? 1 : 0, pl = 0, pr = space2 ? 1 : 0;
                float* nxt = nullptr;
                if (!run_conv(dpre + "weight", dpre + "bias", st_t, st_s, st_s,
                              front_t, pt, pb, pl, pr, false,
                              cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow)) {
                    free_all();
                    return false;
                }
                free_ptr(cur);  // phase 34: downsample input is dead
                cur = nxt;
                cur_t = ot;
                cur_h = oh;
                cur_w = ow;
                dbg_abs(dpre.c_str(), cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
            }
        }
    }

    // norm_out + conv_out
    {
        float* norm_in = cur;
        if (!gn_silu(cur, cur_c, cur_t, cur_h, cur_w,
                     "encoder.norm_out.weight", "encoder.norm_out.bias", cur)) {
            free_all();
            return false;
        }
        free_ptr(norm_in);  // phase 34: norm_out input is dead
        const HostTensor& hw = host_weights.at("encoder.conv_out.weight");
        int32_t kt = static_cast<int32_t>(hw.shape[2]);
        int32_t sp = static_cast<int32_t>(hw.shape[3]) / 2;
        int32_t front_t = kt - 1;  // causal front pad
        float* nxt = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv("encoder.conv_out.weight", "encoder.conv_out.bias", 1, 1, 1,
                      front_t, sp, sp, sp, sp, false, cur, cur_t, cur_h, cur_w,
                      nxt, ot, oh, ow)) {
            free_all();
            return false;
        }
        free_ptr(cur);  // phase 34: conv_out input is dead
        cur = nxt;
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("conv_out", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }

    // quant_conv (1x1x1, no pad)
    if (s.has_quant_conv) {
        float* nxt = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv("quant_conv.weight", "quant_conv.bias", 1, 1, 1,
                      0, 0, 0, 0, 0, false, cur, cur_t, cur_h, cur_w,
                      nxt, ot, oh, ow)) {
            free_all();
            return false;
        }
        free_ptr(cur);  // phase 34: quant_conv input is dead
        cur = nxt;
        cur_t = ot;
        cur_h = oh;
        cur_w = ow;
        dbg_abs("quant_conv", cur, static_cast<int64_t>(cur_c) * cur_t * cur_h * cur_w);
    }

    // D2H moments
    out_c = s.moments_channels;
    out_t = cur_t;
    out_h = cur_h;
    out_w = cur_w;
    int64_t out_numel = static_cast<int64_t>(out_c) * out_t * out_h * out_w;
    out_moments.resize(static_cast<size_t>(out_numel));
    q.memcpy(out_moments.data(), cur, out_numel * sizeof(float));
    q.wait();
    free_all();
    return true;
}

bool VideoVaeEncoderXpu::encode_fcn3d_direct_f32(
    const float* input_ncthw, int32_t num_frames, int32_t height, int32_t width,
    bool input_is_neg1_1, bool use_spatial_tiling, bool apply_latent_norm,
    std::vector<float>& out_ncthw, int32_t& out_c, int32_t& out_t, int32_t& out_h,
    int32_t& out_w, std::string* err) {
    if (!impl_->is_staged()) return fail(err, "encoder not staged");
    const EncoderSchema& s = impl_->schema;
    const int32_t ratio = s.spatial_downsample_factor ? s.spatial_downsample_factor : 16;
    if (!input_ncthw || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "invalid video dimensions for encode_fcn3d_direct_f32");
    }

    const size_t hw = static_cast<size_t>(height) * width;
    const size_t thw = static_cast<size_t>(num_frames) * hw;
    std::vector<float> norm_in;
    if (input_is_neg1_1) {
        norm_in.resize(static_cast<size_t>(s.in_channels) * thw);
        for (int32_t c = 0; c < s.in_channels; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* src = input_ncthw + static_cast<size_t>(c) * thw;
            float* dst = norm_in.data() + static_cast<size_t>(c) * thw;
            for (size_t i = 0; i < thw; ++i) {
                if (!std::isfinite(src[i])) return fail(err, "non-finite pixel input");
                dst[i] = ((src[i] + 1.0f) * 0.5f - mean_c) * inv_std_c;
            }
        }
    } else {
        norm_in.assign(input_ncthw, input_ncthw + s.in_channels * thw);
    }

    const int32_t lh = height / ratio, lw = width / ratio;
    std::vector<float> moments;
    int32_t mc = 0, mt = 0, mh = 0, mw = 0;

    if (use_spatial_tiling && (height > s.tile_size || width > s.tile_size)) {
        TileGridPlan grid = plan_tile_grid(height, width, s.tile_size, s.tile_overlap_min, ratio);
        if (!grid.tiled) {
            if (!impl_->encode_tile_moments_device(norm_in.data(), num_frames, height, width,
                                                   moments, mc, mt, mh, mw, err)) {
                return false;
            }
        } else {
            const int32_t ny = static_cast<int32_t>(grid.y_axis.starts.size());
            const int32_t nx = static_cast<int32_t>(grid.x_axis.starts.size());
            std::vector<std::vector<float>> tiles(static_cast<size_t>(ny) * nx);
            std::vector<int32_t> tile_th(static_cast<size_t>(ny) * nx, 0);
            std::vector<int32_t> tile_tw(static_cast<size_t>(ny) * nx, 0);
            // Pass 1: encode every tile raw.
            for (int32_t iy = 0; iy < ny; ++iy) {
                const int32_t sub_h = grid.y_axis.lens[static_cast<size_t>(iy)];
                for (int32_t ix = 0; ix < nx; ++ix) {
                    const int32_t sub_w = grid.x_axis.lens[static_cast<size_t>(ix)];
                    const size_t idx = static_cast<size_t>(iy) * nx + ix;
                    std::vector<float> tile(static_cast<size_t>(s.in_channels) * num_frames *
                                            sub_h * sub_w);
                    for (int32_t c = 0; c < s.in_channels; ++c)
                        for (int32_t t = 0; t < num_frames; ++t)
                            for (int32_t r = 0; r < sub_h; ++r)
                                std::memcpy(tile.data() +
                                                ((size_t)c * num_frames + t) * sub_h * sub_w +
                                                (size_t)r * sub_w,
                                            norm_in.data() + ((size_t)c * thw + (size_t)t * hw +
                                                              (grid.y_axis.starts[static_cast<size_t>(iy)] + r) * width +
                                                              grid.x_axis.starts[static_cast<size_t>(ix)]),
                                            sub_w * sizeof(float));
                    int32_t tc = 0, tt = 0, tht = 0, twt = 0;
                    if (!impl_->encode_tile_moments_device(tile.data(), num_frames, sub_h, sub_w,
                                                           tiles[idx], tc, tt, tht, twt, err)) {
                        return false;
                    }
                    tile_th[idx] = tht;
                    tile_tw[idx] = twt;
                    mc = tc;
                    mt = tt;
                }
            }
            mh = lh;
            mw = lw;
            moments.assign(static_cast<size_t>(mc) * mt * lh * lw, 0.0f);
            const size_t ct_planes = static_cast<size_t>(mc) * mt;
            const size_t lhw = static_cast<size_t>(lh) * lw;
            // Keep raw (unblended) tile moments for feather blending. Pass 2
            // blends against raw neighbour tiles, not already-blended ones.
            std::vector<std::vector<float>> raw_tiles = tiles;
            // Pass 2: feathered blend into output (latent domain).
            for (int32_t iy = 0; iy < ny; ++iy) {
                const int32_t ty0 = grid.y_axis.starts[static_cast<size_t>(iy)] / ratio;
                const int32_t thl = grid.y_axis.lens[static_cast<size_t>(iy)] / ratio;
                const int32_t o_top = iy > 0 ? grid.y_axis.overlaps[static_cast<size_t>(iy - 1)] / ratio : 0;
                const int32_t o_bot = iy + 1 < ny ? grid.y_axis.overlaps[static_cast<size_t>(iy)] / ratio : 0;
                for (int32_t ix = 0; ix < nx; ++ix) {
                    const int32_t tx0 = grid.x_axis.starts[static_cast<size_t>(ix)] / ratio;
                    const int32_t twl = grid.x_axis.lens[static_cast<size_t>(ix)] / ratio;
                    const int32_t o_left = ix > 0 ? grid.x_axis.overlaps[static_cast<size_t>(ix - 1)] / ratio : 0;
                    const int32_t o_right = ix + 1 < nx ? grid.x_axis.overlaps[static_cast<size_t>(ix)] / ratio : 0;
                    const size_t idx = static_cast<size_t>(iy) * nx + ix;
                    const int32_t tht = tile_th[idx];
                    const int32_t twt = tile_tw[idx];
                    std::vector<float>& cur = tiles[idx];
                    // top blend against raw tile above
                    if (iy > 0 && o_top > 0) {
                        const size_t top_idx = static_cast<size_t>(iy - 1) * nx + ix;
                        const int32_t pth = tile_th[top_idx];
                        const int32_t ext = std::min({pth, tht, o_top});
                        for (size_t ct = 0; ct < ct_planes; ++ct) {
                            for (int32_t r = 0; r < ext; ++r) {
                                const float wb = static_cast<float>(r) / ext;
                                const float wa = 1.0f - wb;
                                for (int32_t col = 0; col < twt; ++col) {
                                    cur[ct * (size_t)tht * twt + (size_t)r * twt + col] =
                                        raw_tiles[top_idx][ct * (size_t)pth * twt +
                                                           (size_t)(pth - ext + r) * twt + col] * wa +
                                        cur[ct * (size_t)tht * twt + (size_t)r * twt + col] * wb;
                                }
                            }
                        }
                    }
                    // left blend against raw tile to the left
                    if (ix > 0 && o_left > 0) {
                        const size_t left_idx = static_cast<size_t>(iy) * nx + (ix - 1);
                        const int32_t ptw = tile_tw[left_idx];
                        const int32_t ext = std::min({ptw, twt, o_left});
                        for (size_t ct = 0; ct < ct_planes; ++ct) {
                            for (int32_t r = 0; r < tht; ++r) {
                                for (int32_t col = 0; col < ext; ++col) {
                                    const float wb = static_cast<float>(col) / ext;
                                    const float wa = 1.0f - wb;
                                    cur[ct * (size_t)tht * twt + (size_t)r * twt + col] =
                                        raw_tiles[left_idx][ct * (size_t)tht * ptw +
                                                            (size_t)r * ptw + (ptw - ext + col)] * wa +
                                        cur[ct * (size_t)tht * twt + (size_t)r * twt + col] * wb;
                                }
                            }
                        }
                    }
                    const int32_t copy_h = tht - o_bot;
                    const int32_t copy_w = twt - o_right;
                    for (size_t ct = 0; ct < ct_planes; ++ct) {
                        const float* src_p = cur.data() + (size_t)ct * tht * twt;
                        float* dst_p = moments.data() + (size_t)ct * lhw +
                                       (size_t)ty0 * lw + tx0;
                        for (int32_t r = 0; r < copy_h; ++r) {
                            std::memcpy(dst_p + (size_t)r * lw, src_p + (size_t)r * twt,
                                        (size_t)copy_w * sizeof(float));
                        }
                    }
                }
            }
        }
    } else {
        if (!impl_->encode_tile_moments_device(norm_in.data(), num_frames, height, width,
                                               moments, mc, mt, mh, mw, err)) {
            return false;
        }
    }

    out_h = mh;
    out_w = mw;
    if (apply_latent_norm) {
        out_c = s.z_channels;
        out_t = mt;
        const size_t l_thw = static_cast<size_t>(mt) * mh * mw;
        out_ncthw.resize(static_cast<size_t>(out_c) * l_thw);
        for (int32_t c = 0; c < out_c; ++c) {
            const float m = s.latents_mean[static_cast<size_t>(c)];
            const float inv_s = 1.0f / s.latents_std[static_cast<size_t>(c)];
            const float* src = moments.data() + (size_t)c * l_thw;
            float* dst = out_ncthw.data() + (size_t)c * l_thw;
            for (size_t i = 0; i < l_thw; ++i) {
                float val = (src[i] - m) * inv_s;
                if (!std::isfinite(val)) return fail(err, "non-finite normalized latent");
                dst[i] = val;
            }
        }
    } else {
        out_c = mc;
        out_t = mt;
        out_ncthw = std::move(moments);
    }
    return true;
}

bool VideoVaeEncoderXpu::encode_video_f32(
    const float* rgb_ncthw_neg1_1, int32_t num_frames, int32_t height, int32_t width,
    std::vector<float>& out_latent_ncthw, int32_t& out_c, int32_t& out_t, int32_t& out_h,
    int32_t& out_w, std::string* err) {
    if (!impl_->is_staged()) return fail(err, "encoder not staged");
    const EncoderSchema& s = impl_->schema;
    const int32_t ratio = s.spatial_downsample_factor ? s.spatial_downsample_factor : 16;
    if (!rgb_ncthw_neg1_1 || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "invalid video dimensions for encode_video_f32");
    }
    const size_t hw = static_cast<size_t>(height) * width;
    const size_t in_thw = static_cast<size_t>(num_frames) * hw;
    for (size_t i = 0; i < static_cast<size_t>(s.in_channels) * in_thw; ++i) {
        if (!std::isfinite(rgb_ncthw_neg1_1[i]))
            return fail(err, "non-finite pixel in rgb_ncthw_neg1_1");
    }

    const int32_t clip_len = s.clip_length;
    const int32_t tok_drop = s.token_drop;

    // Single-frame path
    if (num_frames == 1) {
        return encode_fcn3d_direct_f32(
            rgb_ncthw_neg1_1, 1, height, width,
            /*input_is_neg1_1=*/true, /*use_spatial_tiling=*/true,
            /*apply_latent_norm=*/true, out_latent_ncthw, out_c, out_t, out_h, out_w, err);
    }

    // Multi-frame path: MiniMaxH3VideoVAE.encode_temporal() semantics.
    const int32_t num_chunks = (num_frames + clip_len - 1) / clip_len;
    int32_t total_mt = 0;
    std::vector<std::vector<float>> chunk_means(static_cast<size_t>(num_chunks));
    std::vector<int32_t> chunk_ct(static_cast<size_t>(num_chunks), 0);
    int32_t mh = 0, mw = 0;
    const int32_t zc = s.z_channels;

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t f_start = ci * clip_len;
        const int32_t f_valid = std::min(clip_len, num_frames - f_start);
        // Normalized clip [in_channels, clip_len, H, W]; pad short clips with last frame.
        std::vector<float> clip_norm(static_cast<size_t>(s.in_channels) * clip_len * hw);
        for (int32_t c = 0; c < s.in_channels; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* src_c = rgb_ncthw_neg1_1 + static_cast<size_t>(c) * in_thw;
            float* dst_c = clip_norm.data() + static_cast<size_t>(c) * clip_len * hw;
            for (int32_t f = 0; f < clip_len; ++f) {
                const int32_t src_f = f_start + std::min(f, f_valid - 1);
                const float* sf = src_c + static_cast<size_t>(src_f) * hw;
                float* df = dst_c + static_cast<size_t>(f) * hw;
                for (size_t p = 0; p < hw; ++p)
                    df[p] = ((sf[p] + 1.0f) * 0.5f - mean_c) * inv_std_c;
            }
        }
        std::vector<float> chunk_moments;
        int32_t cc = 0, ct = 0, ch = 0, cw = 0;
        // phase 34 (item 112): the multi-frame path must use the SAME spatial tiling
        // + feathered blend as the reference MiniMaxH3VideoVAE.tiled_encode() and the
        // phase-14 verified encode_video_f32: `encode_normalized_impl(..., tiling=true)`
        // -> per chunk encode each tile then blend.  The phase-29..33 tree called
        // encode_tile_moments_device() directly here (NO tiling): for 512x768 that is
        // one untiled 512x768x17 forward (6x the 256x256 tile activations -> >50 GiB
        // device memory, far above the 24 GiB target).  encode_fcn3d_direct_f32 with
        // input_is_neg1_1=false (already normalized clip) + use_spatial_tiling=true
        // + apply_latent_norm=false returns the raw 48-ch moments via the tiled path.
        if (!encode_fcn3d_direct_f32(clip_norm.data(), clip_len, height, width,
                                     /*input_is_neg1_1=*/false, /*use_spatial_tiling=*/true,
                                     /*apply_latent_norm=*/false, chunk_moments, cc, ct, ch,
                                     cw, err)) {
            return false;
        }
        // Mean half -> normalize per chunk.
        const size_t l_thw = static_cast<size_t>(ct) * ch * cw;
        std::vector<float> cm(static_cast<size_t>(zc) * l_thw);
        for (int32_t c = 0; c < zc; ++c) {
            const float* src = chunk_moments.data() + (size_t)c * l_thw;
            float* dst = cm.data() + (size_t)c * l_thw;
            const float m = s.latents_mean[static_cast<size_t>(c)];
            const float inv_s = 1.0f / s.latents_std[static_cast<size_t>(c)];
            for (size_t i = 0; i < l_thw; ++i) dst[i] = (src[i] - m) * inv_s;
        }
        chunk_means[static_cast<size_t>(ci)] = std::move(cm);
        chunk_ct[static_cast<size_t>(ci)] = ct;
        total_mt += ct;
        mh = ch;
        mw = cw;
    }

    int32_t kept_t = total_mt - ((tok_drop > 0) ? tok_drop : 0);
    if (kept_t <= 0) kept_t = 1;
    out_c = zc;
    out_t = kept_t;
    out_h = mh;
    out_w = mw;
    const size_t lhw = static_cast<size_t>(mh) * mw;
    out_latent_ncthw.resize(static_cast<size_t>(zc) * kept_t * lhw, 0.0f);
    int32_t t_cursor = 0;
    for (int32_t ci = 0; ci < num_chunks && t_cursor < kept_t; ++ci) {
        const int32_t ct = chunk_ct[static_cast<size_t>(ci)];
        const int32_t copy_t = std::min(ct, kept_t - t_cursor);
        if (copy_t > 0) {
            const size_t l_thw = static_cast<size_t>(ct) * mh * mw;
            for (int32_t c = 0; c < zc; ++c) {
                const float* src = chunk_means[static_cast<size_t>(ci)].data() +
                                   (size_t)c * l_thw;
                float* dst = out_latent_ncthw.data() + (size_t)c * kept_t * lhw +
                             (size_t)t_cursor * lhw;
                for (size_t i = 0; i < static_cast<size_t>(copy_t) * lhw; ++i) dst[i] = src[i];
            }
        }
        t_cursor += copy_t;
    }
    return true;
}

}  // namespace xpu_vae

