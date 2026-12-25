// video_vae_encode_xpu.cpp — MiniMax-H3 video VAE encoder on Intel XPU (SYCL).
//
// Ports xuan's VideoVaeMultiFrameEncoderCpu / EncoderFCN3D causal 3D CNN encoder
// (Apache-2.0, src/codecs/video_vae/) to SYCL + USM. v0.2.0 = completed prototype for
// xuan-xpu-port phase 14: all kernels get DEVICE pointers only; host->device copies go
// through the pinned staging allocation; per-tile intermediate device buffers are a
// simple trampoline (allocated at tile start, freed at tile end); exact ComfyUI/xuan
// reference semantics.
#include "video_vae_encode_xpu.hpp"
#include "detail_safetensors.hpp"
#include "sycl_kernels.hpp"
#include "enc_onednn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <vector>

namespace xpu_vae {

namespace {

constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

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
    std::vector<int32_t> level_max_blk;  // per-level last block index (loaded)

    // Host weight copies (loaded by load()), then device USM copies (staged()).
    // Pure tensor data only; bias lives under "<prefix>.bias".
    std::map<std::string, HostTensor> host_weights;
    std::map<std::string, float*> dev_weights;
    size_t dev_weight_bytes = 0;
    size_t dev_arena_bytes = 0;        // peak verified in-flight activation bytes

    // Pinned H2D staging (32 MiB, one max input tile), per the port's memory-safety rule.
    float* pinned_staging = nullptr;
    size_t pinned_bytes = 0;

    // Per-call plan for current encode (tiles/chunk), keeps the arena accounting simple.
    void release() {
        if (q) {
            for (auto& kv : dev_weights) {
                if (kv.second) sycl::free(kv.second, *q);
            }
            if (pinned_staging) sycl::free(pinned_staging, *q);
        }
        dev_weights.clear();
        pinned_staging = nullptr;
        pinned_bytes = 0;
        dev_weight_bytes = 0;
        dev_arena_bytes = 0;
        staged = false;
        q = nullptr;
        loaded = false;
    }
    ~Impl() { release(); }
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
size_t VideoVaeEncoderXpu::device_weights_bytes() const noexcept { return impl_->dev_weight_bytes; }
size_t VideoVaeEncoderXpu::device_bytes_in_use() const noexcept {
    return impl_->dev_weight_bytes + impl_->dev_arena_bytes +
           (impl_->pinned_staging ? impl_->pinned_bytes : 0);
}

bool VideoVaeEncoderXpu::load(const std::string& path, std::string* err) {
    impl_->release();
    impl_->schema = EncoderSchema{};
    impl_->host_weights.clear();
    impl_->level_max_blk.clear();

    SafetensorsMmap st;
    if (!st.open(path, err)) return false;

    for (const auto& k : st.keys()) {
        std::string lk = k;
        for (auto& c : lk) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char* tok : {"int4", "fp4", "nf4", "awq", "gptq"}) {
            if (lk.find(tok) != std::string::npos) return fail(err, "forbidden quantization key: " + k);
        }
    }

    auto load_vec1d = [&](const std::string& key) -> bool {
        if (!st.has(key)) return fail(err, "missing tensor: " + key);
        const auto& e = st.at(key);
        if (e.shape.size() != 1 || e.shape[0] <= 0) return fail(err, "bad 1D tensor: " + key);
        HostTensor& ht = impl_->host_weights[key];
        ht.shape = {e.shape[0]};
        ht.data.resize(static_cast<size_t>(e.shape[0]));
        for (size_t i = 0; i < ht.data.size(); ++i) ht.data[i] = read_f32(e.data, e.dtype, i);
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
            if (be.shape.size() != 1 || static_cast<int64_t>(be.shape[0]) != e.shape[0])
                return fail(err, "bad conv bias: " + prefix);
            HostTensor& hb = impl_->host_weights[prefix + ".bias"];
            hb.shape = {e.shape[0]};
            hb.data.resize(static_cast<size_t>(be.shape[0]));
            for (size_t i = 0; i < hb.data.size(); ++i) hb.data[i] = read_f32(be.data, be.dtype, i);
        }
        return true;
    };
    auto load_norm = [&](const std::string& prefix) -> bool {
        if (!st.has(prefix + ".weight") || !st.has(prefix + ".bias"))
            return fail(err, "missing norm: " + prefix);
        const auto& we = st.at(prefix + ".weight");
        const auto& be = st.at(prefix + ".bias");
        if (we.shape.size() != 1 || be.shape.size() != 1 || we.shape[0] != be.shape[0] ||
            (we.shape[0] % 32) != 0)
            return fail(err, "bad norm: " + prefix);
        HostTensor& hw = impl_->host_weights[prefix + ".weight"];
        hw.shape = {we.shape[0]};
        hw.data.resize(static_cast<size_t>(we.shape[0]));
        for (size_t i = 0; i < hw.data.size(); ++i) hw.data[i] = read_f32(we.data, we.dtype, i);
        HostTensor& hb = impl_->host_weights[prefix + ".bias"];
        hb.shape = {be.shape[0]};
        hb.data.resize(static_cast<size_t>(be.shape[0]));
        for (size_t i = 0; i < hb.data.size(); ++i) hb.data[i] = read_f32(be.data, be.dtype, i);
        return true;
    };

    if (!load_conv("encoder.conv_in")) return false;
    impl_->schema.in_channels = static_cast<int32_t>(impl_->host_weights.at("encoder.conv_in.weight").shape[1]);
    impl_->schema.base_channels = static_cast<int32_t>(impl_->host_weights.at("encoder.conv_in.weight").shape[0]);

    auto max_idx = [&](const std::string& pfx) -> int32_t {
        int32_t mx = -1;
        for (const auto& k : st.keys()) {
            if (k.compare(0, pfx.size(), pfx) != 0) continue;
            char* ep = nullptr;
            const long v = std::strtol(k.c_str() + pfx.size(), &ep, 10);
            if (ep != k.c_str() + pfx.size() && *ep == '.' && v >= 0 && v > mx) mx = static_cast<int32_t>(v);
        }
        return mx;
    };
    const int32_t num_levels = max_idx("encoder.down.") + 1;
    if (num_levels <= 0) return fail(err, "no encoder.down.* levels");
    impl_->schema.num_levels = num_levels;
    impl_->level_max_blk.assign(static_cast<size_t>(num_levels), -1);
    for (int32_t lv = 0; lv < num_levels; ++lv)
        impl_->level_max_blk[static_cast<size_t>(lv)] = max_idx("encoder.down." + std::to_string(lv) + ".block.");

    for (int32_t lv = 0; lv < num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = max_idx(lpre + "block.");
        if (max_blk < 0) return fail(err, "empty level: " + lpre);
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (!st.has(bpre + ".conv1.weight")) {
                // shortcut-only (ResnetShortcut3D): optional nin_shortcut (or identity)
                if (st.has(bpre + ".nin_shortcut.weight") && !load_conv(bpre + ".nin_shortcut")) return false;
                continue;
            }
            if (!load_norm(bpre + ".norm1") || !load_norm(bpre + ".norm2")) return false;
            if (!load_conv(bpre + ".conv1") || !load_conv(bpre + ".conv2")) return false;
            if (st.has(bpre + ".nin_shortcut.weight") && !load_conv(bpre + ".nin_shortcut")) return false;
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

    // space_down / time_down. H3 architecture facts (also in the safetensors metadata):
    // space_down = (2,2,2,2,1,1), time_down = (1,2,2,1,1,1). A level with a downsample conv
    // strides space by 2; temporal stride 2 only on levels 1 and 2 (detected from key layout
    // as in the original prototype: num_levels>=3 and levels 1,2 have downsamples).
    impl_->schema.space_down.assign(static_cast<size_t>(num_levels), 1);
    impl_->schema.time_down.assign(static_cast<size_t>(num_levels), 1);
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight"))
            impl_->schema.space_down[static_cast<size_t>(lv)] = 2;
    }
    if (num_levels >= 3 && st.has("encoder.down.1.downsample.conv.weight") &&
        st.has("encoder.down.2.downsample.conv.weight")) {
        impl_->schema.time_down[1] = 2;
        impl_->schema.time_down[2] = 2;
    }
    // experience: the downsample conv is k_t=3 with front pad 1 (causal). A stride-2 time
    // downsample produces ceil(in_t/2) frames: (in_t + 1 - 3)/2 + 1 = (in_t-2)/2 + 1 = floor((in_t)/2)
    // for even in_t. H3 uses clip_length 17 -> ceil(17/4)=5 tokens (17 -> 9 -> 5).
    int32_t sd = 1, td = 1;
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight")) {
            sd *= impl_->schema.space_down[static_cast<size_t>(lv)];
            td *= impl_->schema.time_down[static_cast<size_t>(lv)];
        }
    }
    impl_->schema.spatial_ratio = sd;
    impl_->schema.temporal_ratio = td;
    impl_->schema.spatial_downsample_factor = sd;
    impl_->schema.temporal_downsample_factor = td;
    impl_->schema.level_max_blk = impl_->level_max_blk;

    const auto& co_w = impl_->host_weights.at("encoder.conv_out.weight");
    impl_->schema.out_channels = static_cast<int32_t>(co_w.shape[0]);
    const int32_t moments_ch =
        impl_->schema.has_quant_conv ? static_cast<int32_t>(impl_->host_weights.at("quant_conv.weight").shape[0])
                                     : impl_->schema.out_channels;
    if (moments_ch <= 0 || (moments_ch % 2) != 0) return fail(err, "invalid moments channels");
    impl_->schema.moments_channels = moments_ch;
    impl_->schema.z_channels = moments_ch / 2;

    if (!load_vec1d("latents_mean") || !load_vec1d("latents_std"))
        return fail(err, "missing latents_mean/std");
    impl_->schema.latents_mean = impl_->host_weights.at("latents_mean").data;
    impl_->schema.latents_std = impl_->host_weights.at("latents_std").data;
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.z_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.z_channels)
        return fail(err, "latents_mean/std size mismatch");

    // fixed H3 encoder semantics (from the checkpoint metadata / architecture facts)
    impl_->schema.clip_length = 17;
    impl_->schema.token_drop = 3;
    impl_->schema.tile_size = 256;
    impl_->schema.tile_overlap_min = 64;
    impl_->schema.group_norm_groups = 32;
    impl_->schema.group_norm_eps = 1e-6f;

    impl_->loaded = true;
    return true;
}

bool VideoVaeEncoderXpu::stage(sycl::queue& q, ComputeDType compute, std::string* err) {
    if (!impl_->loaded) return fail(err, "encoder not loaded");
    if (impl_->staged) return fail(err, "encoder already staged");
    impl_->q = &q;
    impl_->compute = compute;

    impl_->pinned_bytes = kPinnedStagingBytes;
    impl_->pinned_staging = static_cast<float*>(sycl::malloc_host(impl_->pinned_bytes, q));
    if (!impl_->pinned_staging) return fail(err, "malloc_host staging failed");

    // Upload each weight tensor once, through the pinned staging buffer (copy to pinned,
    // then a single device memcpy per tensor). Never pass host vectors to kernels.
    const size_t stage_floats = impl_->pinned_bytes / sizeof(float);
    for (auto& kv : impl_->host_weights) {
        const std::vector<float>& data = kv.second.data;
        if (data.empty()) continue;
        float* dev = static_cast<float*>(sycl::malloc_device(data.size() * sizeof(float), q));
        if (!dev) {
            if (err) *err = "malloc_device weight failed: " + kv.first;
            return false;
        }
        // stage in chunks that fit the pinned buffer. q.memcpy from the pinned buffer is
        // asynchronous: wait for each chunk's copy before the host overwrites the staging
        // buffer with the next chunk/tensor (otherwise the queued copy would read the
        // overwritten contents).
        size_t off = 0;
        while (off < data.size()) {
            const size_t n = std::min(stage_floats, data.size() - off);
            std::memcpy(impl_->pinned_staging, data.data() + off, n * sizeof(float));
            q.memcpy(dev + off, impl_->pinned_staging, n * sizeof(float));
            q.wait();
            off += n;
        }
        impl_->dev_weights[kv.first] = dev;
        impl_->dev_weight_bytes += data.size() * sizeof(float);
    }
    q.wait();
    impl_->staged = true;
    return true;
}

void VideoVaeEncoderXpu::release() { impl_->release(); }

size_t VideoVaeEncoderXpu::plan_memory_bytes(int32_t max_clip_t, int32_t max_tile_h,
                                             int32_t max_tile_w) const {
    if (!impl_) return 0;
    const EncoderSchema& s = impl_->schema;
    size_t weight_bytes = 0;
    for (const auto& kv : impl_->host_weights) weight_bytes += kv.second.data.size() * sizeof(float);
    // activation accounting: the encoder forward allocates per-stage buffers (freed per tile).
    // At any point the peak is bounded by the largest single activation buffer plus one in/out.
    const int32_t ratio = s.spatial_ratio ? s.spatial_ratio : 16;
    const int32_t tr = s.temporal_ratio ? s.temporal_ratio : 4;
    const int32_t tpk = (max_clip_t + tr - 1) / tr;
    const size_t in_tile = static_cast<size_t>(s.in_channels) * max_clip_t * max_tile_h * max_tile_w * sizeof(float);
    const size_t conv_a = static_cast<size_t>(s.base_channels) * max_clip_t * max_tile_h * max_tile_w * sizeof(float);
    const size_t down_a = static_cast<size_t>(s.base_channels * 2) * ((max_clip_t + 1) / 2) *
                          ((max_tile_h + 1) / 2) * ((max_tile_w + 1) / 2) * sizeof(float);  // worst-level
    const size_t moments = static_cast<size_t>(s.moments_channels) * tpk * (max_tile_h / ratio) *
                           (max_tile_w / ratio) * sizeof(float);
    // safety factor 2.5 accounts for the transient (input, norm out, residual, output) set
    const size_t act_bytes = std::max({in_tile, conv_a, down_a, moments}) * 5 / 2;
    return weight_bytes + act_bytes + kPinnedStagingBytes;
}

// ---------------------------------------------------------------------------
// Device helpers (device USM only; host data only via q.memcpy from pinned staging)
// ---------------------------------------------------------------------------
namespace {

float* device_alloc(sycl::queue& q, size_t nfloats, std::string* err) {
    if (nfloats == 0) nfloats = 1;
    float* p = static_cast<float*>(sycl::malloc_device(nfloats * sizeof(float), q));
    if (!p && err) *err = "malloc_device failed (" + std::to_string(nfloats) + " floats)";
    return p;
}
void device_free(sycl::queue& q, float* p) {
    if (p) sycl::free(p, q);
}
const float* dev_ptr_or_null(const std::map<std::string, float*>& dw, const std::string& key) {
    auto it = dw.find(key);
    return it == dw.end() ? nullptr : it->second;
}

// Device->device row copy is done with q.memcpy on device pointers (no host staging).
// Host input -> device: copy into pinned staging first, then one q.memcpy to device.
bool host_to_device(sycl::queue& q, float* dev, const float* host, size_t nfloats,
                    float* pinned, size_t pinned_capacity_floats) {
    size_t off = 0;
    while (off < nfloats) {
        const size_t n = std::min(pinned_capacity_floats, nfloats - off);
        std::memcpy(pinned, host + off, n * sizeof(float));
        q.memcpy(dev + off, pinned, n * sizeof(float));
        off += n;
    }
    return true;
}
bool device_to_host(sycl::queue& q, float* host, const float* dev, size_t nfloats,
                    float* pinned, size_t pinned_capacity_floats) {
    size_t off = 0;
    while (off < nfloats) {
        const size_t n = std::min(pinned_capacity_floats, nfloats - off);
        q.memcpy(pinned, dev + off, n * sizeof(float));
        q.wait();  // must complete before reading the pinned buffer on the host
        std::memcpy(host + off, pinned, n * sizeof(float));
        off += n;
    }
    return true;
}

inline int32_t reflect_coord_host(int32_t idx, int32_t len) {
    if (len <= 1) return 0;
    const int32_t period = 2 * (len - 1);
    idx %= period;
    if (idx < 0) idx += period;
    if (idx >= len) idx = period - idx;
    return idx;
}

}  // namespace

// ===========================================================================
// Encoder forward (device only): one tile [in_ch, T, H, W] normalized input
//   -> moments [48, T_lat, H_lat, W_lat]
// All intermediate buffers are device USM; the caller supplies the host input via the
// pinned staging path. Statistics/gamma/beta/weight pointers are device USM.
// ===========================================================================
namespace {

struct TileCtx {
    sycl::queue& q;
    const std::map<std::string, float*>& dev;  // device weights
    const std::map<std::string, HostTensor>& host;  // only shapes are read (no host data to kernels)
    const EncoderSchema& s;
    float* pinned = nullptr;
    size_t pinned_floats = 0;
    std::string* err = nullptr;
    std::vector<float*> owned;  // device buffers to free on exit

    float* alloc(size_t n) {
        float* p = device_alloc(q, n, err);
        if (p) owned.push_back(p);
        return p;
    }
    void free_all() {
        for (float* p : owned) device_free(q, p);
        owned.clear();
    }
    // Free one buffer that is no longer referenced (per-layer lifetime management keeps the
    // tile's device footprint near the minimum; without it every intermediate of the tile
    // stays alive until the tile ends).
    void free_ptr(float* p) {
        if (!p) return;
        for (size_t i = 0; i < owned.size(); ++i) {
            if (owned[i] == p) {
                device_free(q, p);
                owned[i] = owned.back();
                owned.pop_back();
                return;
            }
        }
    }
    ~TileCtx() { free_all(); }
};


namespace {
void dbg_dump(TileCtx& c, const char* name, const float* dev, size_t n) {
    const char* dir = getenv("P14_DUMP_DIR");
    if (!dir) return;
    std::vector<float> h(n);
    device_to_host(c.q, h.data(), dev, n, c.pinned, c.pinned_floats);
    std::string path = std::string(dir) + "/" + name + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f) { std::fwrite(h.data(), sizeof(float), n, f); std::fclose(f); }
}
}  // namespace

// out dims for a padded conv (reference: floor((in + pad - k)/stride) + 1)
bool conv_out_dims(const HostTensor& hw, int32_t in_t, int32_t in_h, int32_t in_w, int32_t st_t,
                   int32_t st_h, int32_t st_w, int32_t front_t, int32_t pt, int32_t pb, int32_t pl,
                   int32_t pr, int32_t& ot, int32_t& oh, int32_t& ow) {
    const int32_t kt = static_cast<int32_t>(hw.shape[2]);
    const int32_t kh = static_cast<int32_t>(hw.shape[3]);
    const int32_t kw = static_cast<int32_t>(hw.shape[4]);
    const int32_t t_pad = front_t;  // k_t - 1 causal front zeros (single frame: only last tap valid)
    const int32_t tn = in_t + t_pad - kt;
    const int32_t hn = in_h + pt + pb - kh;
    const int32_t wn = in_w + pl + pr - kw;
    if (tn < 0 || hn < 0 || wn < 0) return false;
    ot = tn / st_t + 1;
    oh = hn / st_h + 1;
    ow = wn / st_w + 1;
    return true;
}

// Run one Conv3d on device pointers. weight/bias device; in/out device.
bool run_conv(TileCtx& c, const std::string& wkey, const std::string& bkey, int32_t st_t,
              int32_t st_h, int32_t st_w, int32_t front_t, int32_t pt, int32_t pb, int32_t pl,
              int32_t pr, float* in_ptr, int32_t in_t, int32_t in_h, int32_t in_w, float*& out_ptr,
              int32_t& ot, int32_t& oh, int32_t& ow, bool fuse_silu = false) {
    const HostTensor& hw = c.host.at(wkey);
    const float* wdev = c.dev.at(wkey);
    const float* bdev = dev_ptr_or_null(c.dev, bkey);
    int32_t kt = static_cast<int32_t>(hw.shape[2]);
    int32_t kh = static_cast<int32_t>(hw.shape[3]);
    int32_t kw = static_cast<int32_t>(hw.shape[4]);
    int32_t och = static_cast<int32_t>(hw.shape[0]);
    int32_t ich = static_cast<int32_t>(hw.shape[1]);
    if (!conv_out_dims(hw, in_t, in_h, in_w, st_t, st_h, st_w, front_t, pt, pb, pl, pr, ot, oh, ow))
        return fail(c.err, "conv dims negative: " + wkey);
    const int64_t onum = static_cast<int64_t>(och) * ot * oh * ow;
    // ---- oneDNN fast path (unless disabled): materialise the reflect spatial pad + causal
    // front zero pad into a padded device buffer, then dnnl::convolution_forward with pad 0.
    static const bool use_onednn = [] { const char* e = getenv("P14_NO_ONEDNN"); return e == nullptr || e[0] != '1'; }();
    if (use_onednn && !fuse_silu) {
        const int32_t t_pad = in_t + front_t, h_pad = in_h + pt + pb, w_pad = in_w + pl + pr;
        float* pin = c.alloc(static_cast<size_t>(ich) * t_pad * h_pad * w_pad);
        if (!pin) return false;
        xpu_vae::sycl_kernels::launch_pad_reflect_causal(c.q, in_ptr, pin, ich, in_t, in_h, in_w,
                                                         front_t, pt, pb, pl, pr);
        float* o = c.alloc(static_cast<size_t>(onum));
        if (!o) return false;
        OnednnConvSpec ospec{wdev, bdev, ich, och, kt, kh, kw, st_t, st_h, st_w, front_t, pt, pb, pl, pr};
        int32_t o1 = ot, o2 = oh, o3 = ow;
        if (conv3d_onednn(c.q, pin, t_pad, h_pad, w_pad, o, o1, o2, o3, ospec, c.err)) {
            // the padded buffer is no longer needed (owned by ctx until the tile ends)
            out_ptr = o;
            return true;
        }
        // oneDNN primitive not available for this shape -> fall through to the SYCL kernel
    }
    float* o = c.alloc(static_cast<size_t>(onum));
    if (!o) return false;
    xpu_vae::sycl_kernels::Conv3dSpec spec{wdev, bdev, ich, och, kt, kh, kw,
                                           st_t, st_h, st_w, front_t, pt, pb, pl, pr, fuse_silu};
    int32_t ot2 = ot, oh2 = oh, ow2 = ow;
    xpu_vae::sycl_kernels::launch_causal_conv3d(c.q, in_ptr, in_t, in_h, in_w, o, ot2, oh2, ow2, spec);
    out_ptr = o;
    return true;
}

// GroupNorm(32, eps 1e-6) per frame + SiLU, on device.
bool gn_silu(TileCtx& c, float* in_ptr, int32_t ch, int32_t tt, int32_t hh, int32_t ww,
             const std::string& gkey, const std::string& bkey, float*& out_ptr) {
    const float* gamma = c.dev.at(gkey);
    const float* beta = c.dev.at(bkey);
    const int32_t ngroups = c.s.group_norm_groups;
    const int64_t jobs = static_cast<int64_t>(tt) * ngroups;
    float* mean_d = c.alloc(static_cast<size_t>(jobs));
    float* rstd_d = c.alloc(static_cast<size_t>(jobs));
    if (!mean_d || !rstd_d) return false;
    xpu_vae::sycl_kernels::launch_groupnorm_stats(c.q, in_ptr, mean_d, rstd_d, ch, tt, hh, ww,
                                                  ngroups, c.s.group_norm_eps);
    const int64_t out_numel = static_cast<int64_t>(ch) * tt * hh * ww;
    float* o = c.alloc(static_cast<size_t>(out_numel));
    if (!o) return false;
    xpu_vae::sycl_kernels::launch_groupnorm_silu(c.q, in_ptr, gamma, beta, mean_d, rstd_d, o, ch,
                                                 tt, hh, ww, ngroups);
    c.free_ptr(mean_d);
    c.free_ptr(rstd_d);
    out_ptr = o;
    return true;
}

// Full EncoderFCN3D + quant_conv on device; in_ptr: device [in_ch, T, H, W] normalized.
// Returns a device pointer for the moments [moments_ch, T_lat, H_lat, W_lat] which is owned
// by ctx (freed on ctx destruction).
bool encode_tile_device(TileCtx& c, float* in_ptr, int32_t in_t, int32_t in_h, int32_t in_w,
                        float*& out_moments, int32_t& mc, int32_t& mt, int32_t& mh, int32_t& mw) {
    const EncoderSchema& s = c.s;
    int32_t cur_t = in_t, cur_h = in_h, cur_w = in_w;
    int32_t cur_c = s.in_channels;
    float* cur = in_ptr;

    dbg_dump(c, "input0", in_ptr, (size_t)cur_c * cur_t * cur_h * cur_w);
    // ---- conv_in: 3x3x3, pad 1 all sides (reflect spatial), causal front pad 1
    {
        float* nxt = nullptr;
        int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv(c, "encoder.conv_in.weight", "encoder.conv_in.bias", 1, 1, 1, 2, 1, 1, 1, 1, cur,
                      cur_t, cur_h, cur_w, nxt, ot, oh, ow))
            return false;
        c.free_ptr(cur);
        cur = nxt; cur_c = s.base_channels; cur_t = ot; cur_h = oh; cur_w = ow;
        dbg_dump(c, "conv_in", cur, (size_t)cur_c * cur_t * cur_h * cur_w);
    }

    for (int32_t lv = 0; lv < s.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv) + ".";
        const int32_t max_blk = (lv < static_cast<int32_t>(s.level_max_blk.size()))
                                    ? s.level_max_blk[static_cast<size_t>(lv)] : -1;
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + "block." + std::to_string(bi);
            if (c.host.count(bpre + ".conv1.weight") == 0) {
                // ResnetShortcut3D: nin_shortcut (1x1x1) or identity
                if (c.host.count(bpre + ".nin_shortcut.weight")) {
                    float* nxt = nullptr; int32_t ot = 0, oh = 0, ow = 0;
                    if (!run_conv(c, bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1,
                                  1, 0, 0, 0, 0, 0, cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow))
                        return false;
                    cur = nxt; cur_c = static_cast<int32_t>(c.host.at(bpre + ".nin_shortcut.weight").shape[0]);
                    cur_t = ot; cur_h = oh; cur_w = ow;
                }
                continue;
            }
            const HostTensor& c1w = c.host.at(bpre + ".conv1.weight");
            const int32_t out_c = static_cast<int32_t>(c1w.shape[0]);

            // h = conv1(silu(norm1(x)))
            float* h1 = nullptr;
            if (!gn_silu(c, cur, cur_c, cur_t, cur_h, cur_w, bpre + ".norm1.weight",
                         bpre + ".norm1.bias", h1))
                return false;
            dbg_dump(c, (bpre + ".norm1_silu").c_str(), h1, (size_t)cur_c * cur_t * cur_h * cur_w);
            float* h2 = nullptr; int32_t ot = 0, oh = 0, ow = 0;
            if (!run_conv(c, bpre + ".conv1.weight", bpre + ".conv1.bias", 1, 1, 1, 2, 1, 1, 1, 1, h1,
                          cur_t, cur_h, cur_w, h2, ot, oh, ow))
                return false;
            dbg_dump(c, (bpre + ".conv1").c_str(), h2, (size_t)out_c * ot * oh * ow);
            const int32_t t2 = ot, h2d = oh, w2d = ow;

            // residual: nin_shortcut(x) if in_ch != out_ch, else x
            float* shortcut = cur;
            int32_t st_t = cur_t, st_h = cur_h, st_w = cur_w;
            if (c.host.count(bpre + ".nin_shortcut.weight")) {
                float* sc = nullptr; int32_t o1 = 0, o2 = 0, o3 = 0;
                if (!run_conv(c, bpre + ".nin_shortcut.weight", bpre + ".nin_shortcut.bias", 1, 1, 1,
                              0, 0, 0, 0, 0, cur, cur_t, cur_h, cur_w, sc, o1, o2, o3))
                    return false;
                shortcut = sc; st_t = o1; st_h = o2; st_w = o3;
            }
            // h = conv2(silu(norm2(h2))) + shortcut
            float* h3 = nullptr;
            if (!gn_silu(c, h2, out_c, t2, h2d, w2d, bpre + ".norm2.weight", bpre + ".norm2.bias", h3))
                return false;
            dbg_dump(c, (bpre + ".norm2_silu").c_str(), h3, (size_t)out_c * t2 * h2d * w2d);
            float* h4 = nullptr; int32_t q1 = 0, q2 = 0, q3 = 0;
            if (!run_conv(c, bpre + ".conv2.weight", bpre + ".conv2.bias", 1, 1, 1, 2, 1, 1, 1, 1, h3,
                          t2, h2d, w2d, h4, q1, q2, q3))
                return false;
            dbg_dump(c, (bpre + ".conv2").c_str(), h4, (size_t)out_c * q1 * q2 * q3);
            // h1 (norm1+silu), h2 (conv1 out) and h3 (norm2+silu) are dead after conv2
            c.free_ptr(h1); c.free_ptr(h2); c.free_ptr(h3);
            // add residual in place on h4: h4 += shortcut (sizes must match; nin_shortcut 1x1 keeps dims)
            const int64_t numel = static_cast<int64_t>(out_c) * q1 * q2 * q3;
            if (shortcut == cur && st_t == q1 && st_h == q2 && st_w == q3) {
                xpu_vae::sycl_kernels::launch_add_residual(c.q, h4, shortcut, numel);
            } else {
                // fallback: compute out = h4 + shortcut into a new buffer (only when sizes differ,
                // e.g. artifact of an exotic checkpoint); shapes should match for H3.
                if (st_t * st_h * st_w != q1 * q2 * q3) return fail(c.err, "shortcut shape mismatch " + bpre);
                float* sum = c.alloc(static_cast<size_t>(numel));
                if (!sum) return false;
                xpu_vae::sycl_kernels::launch_add(c.q, h4, shortcut, sum, numel);
                h4 = sum;
            }
            dbg_dump(c, (bpre + ".out").c_str(), h4, (size_t)out_c * q1 * q2 * q3);
            // the block's input `cur` and the separately allocated shortcut are dead now
            if (shortcut != cur) c.free_ptr(shortcut);
            c.free_ptr(cur);
            cur = h4; cur_c = out_c; cur_t = q1; cur_h = q2; cur_w = q3;
            if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] %s out [%d,%d,%d,%d]\n", bpre.c_str(), cur_c, cur_t, cur_h, cur_w);
        }
        // ---- downsample (if present)
        if (s.space_down[static_cast<size_t>(lv)] >= 2 || s.time_down[static_cast<size_t>(lv)] > 1) {
            const std::string dpre = lpre + "downsample.conv.";
            if (c.host.count(dpre + "weight")) {
                const int32_t st_t = s.time_down[static_cast<size_t>(lv)];
                const int32_t st_s = s.space_down[static_cast<size_t>(lv)];
                const bool space2 = (st_s >= 2);
                const int32_t kt = static_cast<int32_t>(c.host.at(dpre + "weight").shape[2]);
                const int32_t front_t = kt - 1;  // causal front zeros (2 for 3x3x3), reference front=pad_t*2
                // reference Downsample3D: CausalConv3d(k=3, padding=(1,0,0), stride=(t, 2, 2)):
                // spatial pad (0,1,0,1) reflect when space_stride==2, else none;
                // temporal front pad = 2 for multi-frame (causal), truncated for single frame.
                const int32_t pt = 0, pb = space2 ? 1 : 0, pl = 0, pr = space2 ? 1 : 0;
                float* nxt = nullptr; int32_t ot = 0, oh = 0, ow = 0;
                if (!run_conv(c, dpre + "weight", dpre + "bias", st_t, st_s, st_s, front_t,
                              pt, pb, pl, pr, cur, cur_t, cur_h, cur_w, nxt, ot, oh, ow))
                    return false;
                c.free_ptr(cur);
                cur = nxt;
                cur_c = static_cast<int32_t>(c.host.at(dpre + "weight").shape[0]);
                cur_t = ot; cur_h = oh; cur_w = ow;
                if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] downsample lv%d out [%d,%d,%d,%d] (st %d %d, front %d, pad l/r/b %d/%d/%d)\n", lv, cur_c, cur_t, cur_h, cur_w, st_t, st_s, front_t, pl, pr, pb);
            }
        }
    }

    // norm_out + silu, conv_out
    {
        float* n1 = nullptr;
        float* norm_in_ptr = cur;
        if (!gn_silu(c, cur, cur_c, cur_t, cur_h, cur_w, "encoder.norm_out.weight",
                     "encoder.norm_out.bias", n1))
            return false;
        c.free_ptr(norm_in_ptr);
        float* n2 = nullptr; int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv(c, "encoder.conv_out.weight", "encoder.conv_out.bias", 1, 1, 1, 2, 1, 1, 1, 1, n1,
                      cur_t, cur_h, cur_w, n2, ot, oh, ow))
            return false;
        dbg_dump(c, "norm_out_silu", n1, (size_t)cur_c * cur_t * cur_h * cur_w);
        c.free_ptr(n1);
        cur = n2; cur_c = static_cast<int32_t>(c.host.at("encoder.conv_out.weight").shape[0]);
        cur_t = ot; cur_h = oh; cur_w = ow;
        dbg_dump(c, "conv_out", cur, (size_t)cur_c * cur_t * cur_h * cur_w);
        if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] conv_out out [%d,%d,%d,%d]\n", cur_c, cur_t, cur_h, cur_w);
    }
    if (s.has_quant_conv) {
        float* n3 = nullptr; int32_t ot = 0, oh = 0, ow = 0;
        if (!run_conv(c, "quant_conv.weight", "quant_conv.bias", 1, 1, 1, 0, 0, 0, 0, 0, cur, cur_t,
                      cur_h, cur_w, n3, ot, oh, ow))
            return false;
        c.free_ptr(cur);
        cur = n3; cur_c = static_cast<int32_t>(c.host.at("quant_conv.weight").shape[0]);
        cur_t = ot; cur_h = oh; cur_w = ow;
        if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] quant_conv out [%d,%d,%d,%d]\n", cur_c, cur_t, cur_h, cur_w);
    }

    out_moments = cur;
    mc = cur_c; mt = cur_t; mh = cur_h; mw = cur_w;
    return true;
}

}  // namespace

// ===========================================================================
// Public API
// ===========================================================================
bool VideoVaeEncoderXpu::encode_fcn3d_direct_f32(
    const float* input_ncthw, int32_t num_frames, int32_t height, int32_t width,
    bool input_is_neg1_1, bool use_spatial_tiling, bool apply_latent_norm,
    std::vector<float>& out_ncthw, int32_t& out_c, int32_t& out_t, int32_t& out_h,
    int32_t& out_w, std::string* err) {
    if (!impl_->staged) return fail(err, "encoder not staged");
    const EncoderSchema& s = impl_->schema;
    const int32_t ratio = s.spatial_ratio ? s.spatial_ratio : 16;
    if (!input_ncthw || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0)
        return fail(err, "invalid video dimensions for encode_fcn3d_direct_f32");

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
        norm_in.assign(input_ncthw, input_ncthw + static_cast<size_t>(s.in_channels) * thw);
    }
    return encode_normalized_impl(norm_in.data(), num_frames, height, width, use_spatial_tiling,
                                  apply_latent_norm, out_ncthw, out_c, out_t, out_h, out_w, err);
}

bool VideoVaeEncoderXpu::encode_video_f32(
    const float* rgb_ncthw_neg1_1, int32_t num_frames, int32_t height, int32_t width,
    std::vector<float>& out_latent_ncthw, int32_t& out_c, int32_t& out_t, int32_t& out_h,
    int32_t& out_w, std::string* err) {
    if (!impl_->staged) return fail(err, "encoder not staged");
    const EncoderSchema& s = impl_->schema;
    const int32_t ratio = s.spatial_ratio ? s.spatial_ratio : 16;
    if (!rgb_ncthw_neg1_1 || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0)
        return fail(err, "invalid video dimensions for encode_video_f32");
    const size_t hw = static_cast<size_t>(height) * width;
    const size_t in_thw = static_cast<size_t>(num_frames) * hw;
    for (size_t i = 0; i < static_cast<size_t>(s.in_channels) * in_thw; ++i)
        if (!std::isfinite(rgb_ncthw_neg1_1[i])) return fail(err, "non-finite pixel in rgb_ncthw_neg1_1");

    const int32_t clip_len = s.clip_length;
    const int32_t tok_drop = s.token_drop;

    // Single-frame path: reference encode() -> _adaptive_encode(_normalize_pixels(x)) -> last frame
    if (num_frames == 1) {
        std::vector<float> norm1(static_cast<size_t>(s.in_channels) * hw);
        for (int32_t c = 0; c < s.in_channels; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* sf = rgb_ncthw_neg1_1 + static_cast<size_t>(c) * hw;
            float* df = norm1.data() + static_cast<size_t>(c) * hw;
            for (size_t p = 0; p < hw; ++p) df[p] = ((sf[p] + 1.0f) * 0.5f - mean_c) * inv_std_c;
        }
        std::vector<float> raw;   // raw moments [moments_ch,1,...]
        int32_t cc = 0, ct = 0, ch = 0, cw = 0;
        if (!encode_normalized_impl(norm1.data(), 1, height, width, /*tiling=*/true,
                                    /*apply_latent_norm=*/false, raw, cc, ct, ch, cw, err))
            return false;
        // reference takes only the LAST temporal frame of moments; for T==1 ct==1 already
        const size_t l_thw = static_cast<size_t>(ct) * ch * cw;
        if (ct != 1) {
            // slice last frame
            std::vector<float> last(static_cast<size_t>(cc) * ch * cw);
            for (int32_t c = 0; c < cc; ++c)
                std::memcpy(last.data() + static_cast<size_t>(c) * ch * cw,
                            raw.data() + static_cast<size_t>(c) * l_thw + static_cast<size_t>(ct - 1) * ch * cw,
                            static_cast<size_t>(ch) * cw * sizeof(float));
            raw = std::move(last);
            ct = 1;
        }
        out_c = s.z_channels; out_t = ct; out_h = ch; out_w = cw;
        out_latent_ncthw.resize(static_cast<size_t>(out_c) * out_t * out_h * out_w);
        for (int32_t c = 0; c < out_c; ++c) {
            const float m = s.latents_mean[static_cast<size_t>(c)];
            const float inv_s = 1.0f / s.latents_std[static_cast<size_t>(c)];
            const float* src = raw.data() + static_cast<size_t>(c) * out_t * out_h * out_w;
            float* dst = out_latent_ncthw.data() + static_cast<size_t>(c) * out_t * out_h * out_w;
            for (size_t i = 0; i < static_cast<size_t>(out_t) * out_h * out_w; ++i) {
                dst[i] = (src[i] - m) * inv_s;
                if (!std::isfinite(dst[i])) return fail(err, "non-finite normalized latent");
            }
        }
        return true;
    }

    // Multi-frame: encode_temporal(): chunk into clip_len, pad short clips with last frame,
    // encode each chunk (tiling on), concat, then drop the last token_drop tokens.
    const int32_t num_chunks = (num_frames + clip_len - 1) / clip_len;
    std::vector<std::vector<float>> chunk_moments(static_cast<size_t>(num_chunks));
    std::vector<int32_t> chunk_ct(static_cast<size_t>(num_chunks), 0);
    int32_t mh = 0, mw = 0;
    const int32_t zc = s.z_channels;

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t f_start = ci * clip_len;
        const int32_t f_valid = std::min(clip_len, num_frames - f_start);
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
                for (size_t p = 0; p < hw; ++p) df[p] = ((sf[p] + 1.0f) * 0.5f - mean_c) * inv_std_c;
            }
        }
        std::vector<float> cm;
        int32_t cc = 0, ct = 0, ch = 0, cw = 0;
        const bool tiling_on = getenv("P14_NO_TILING") == nullptr;
        if (!encode_normalized_impl(clip_norm.data(), clip_len, height, width,
                                    tiling_on, /*apply_latent_norm=*/false,
                                    cm, cc, ct, ch, cw, err))
            return false;
        // keep mean half (first zc channels) raw; normalize at the end
        const size_t l_thw = static_cast<size_t>(ct) * ch * cw;
        chunk_moments[static_cast<size_t>(ci)].resize(static_cast<size_t>(zc) * l_thw);
        for (int32_t c = 0; c < zc; ++c)
            std::memcpy(chunk_moments[static_cast<size_t>(ci)].data() + static_cast<size_t>(c) * l_thw,
                        cm.data() + static_cast<size_t>(c) * l_thw, l_thw * sizeof(float));
        chunk_ct[static_cast<size_t>(ci)] = ct;
        mh = ch; mw = cw;
    }

    int32_t total_mt = 0;
    for (int32_t ct : chunk_ct) total_mt += ct;
    if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] encode_video: chunks=%d total_mt=%d first ct=%d\n", num_chunks, total_mt, chunk_ct.empty()?0:chunk_ct[0]);
    int32_t kept_t = total_mt - ((tok_drop > 0) ? tok_drop : 0);
    if (kept_t <= 0) kept_t = 1;
    out_c = zc; out_t = kept_t; out_h = mh; out_w = mw;
    const size_t lhw = static_cast<size_t>(mh) * mw;
    out_latent_ncthw.resize(static_cast<size_t>(zc) * kept_t * lhw, 0.0f);
    int32_t t_cursor = 0;
    for (int32_t ci = 0; ci < num_chunks && t_cursor < kept_t; ++ci) {
        const int32_t ct = chunk_ct[static_cast<size_t>(ci)];
        const int32_t copy_t = std::min(ct, kept_t - t_cursor);
        if (copy_t > 0) {
            const size_t l_thw = static_cast<size_t>(ct) * lhw;
            for (int32_t c = 0; c < zc; ++c) {
                const float* src = chunk_moments[static_cast<size_t>(ci)].data() + static_cast<size_t>(c) * l_thw;
                float* dst = out_latent_ncthw.data() + static_cast<size_t>(c) * kept_t * lhw +
                             static_cast<size_t>(t_cursor) * lhw;
                std::memcpy(dst, src, static_cast<size_t>(copy_t) * lhw * sizeof(float));
            }
        }
        t_cursor += copy_t;
    }
    // normalize (mean - latents_mean) / latents_std
    for (int32_t c = 0; c < zc; ++c) {
        const float m = s.latents_mean[static_cast<size_t>(c)];
        const float inv_s = 1.0f / s.latents_std[static_cast<size_t>(c)];
        float* p = out_latent_ncthw.data() + static_cast<size_t>(c) * kept_t * lhw;
        for (size_t i = 0; i < static_cast<size_t>(kept_t) * lhw; ++i) {
            p[i] = (p[i] - m) * inv_s;
            if (!std::isfinite(p[i])) return fail(err, "non-finite normalized latent");
        }
    }
    return true;
}


// ===========================================================================
// encode_normalized_impl: normalized host input [in_ch,T,H,W]
//   -> raw moments (48ch) or normalized latent (24ch) according to flags.
// Spatial tiling uses the plan of plan_tile_grid() and the ComfyUI blend/feather rule
// applied in the latent (moments) domain, exactly like tiled_encode().
// All kernel inputs are device pointers; host data reaches the device only through the
// pinned staging buffer.
// ===========================================================================
bool VideoVaeEncoderXpu::encode_normalized_impl(const float* norm_in, int32_t num_frames,
                                                int32_t height, int32_t width,
                                                bool use_spatial_tiling, bool apply_latent_norm,
                                                std::vector<float>& out, int32_t& out_c,
                                                int32_t& out_t, int32_t& out_h, int32_t& out_w,
                                                std::string* err) {
    if (!impl_->staged) return fail(err, "encoder not staged");
    Impl& im = *impl_;
    sycl::queue& q = *im.q;
    const EncoderSchema& s = im.schema;
    const int32_t ratio = s.spatial_ratio ? s.spatial_ratio : 16;

    auto encode_one = [&](const std::vector<float>& tile_in, int32_t th, int32_t tw,
                          std::vector<float>& raw_out, int32_t& rc, int32_t& rt, int32_t& rh,
                          int32_t& rw) -> bool {
        // stage the normalized tile through pinned staging into a device buffer
        const size_t nfloats = tile_in.size();
        float* din = static_cast<float*>(sycl::malloc_device(nfloats * sizeof(float), q));
        if (!din) return fail(err, "malloc_device input tile failed");
        host_to_device(q, din, tile_in.data(), nfloats, im.pinned_staging,
                       kPinnedStagingBytes / sizeof(float));
        bool ok = false;
        {
            TileCtx ctx{q, im.dev_weights, im.host_weights, s, im.pinned_staging,
                        kPinnedStagingBytes / sizeof(float), err, {}};
            float* mom = nullptr;
            int32_t mc = 0, mt = 0, mh = 0, mw = 0;
            ok = encode_tile_device(ctx, din, num_frames, th, tw, mom, mc, mt, mh, mw);
            if (ok) {
                const size_t on = static_cast<size_t>(mc) * mt * mh * mw;
                raw_out.resize(on);
                device_to_host(q, raw_out.data(), mom, on, im.pinned_staging,
                               kPinnedStagingBytes / sizeof(float));
                rc = mc; rt = mt; rh = mh; rw = mw;
            }
        }  // ctx destructor frees the tile's device buffers after q.wait() inside device_to_host
        q.wait();
        sycl::free(din, q);
        return ok;
    };

    std::vector<float> moments;  // [moments_ch, T_lat, H_lat, W_lat]
    int32_t mc = 0, mt = 0, mh = 0, mw = 0;

    const bool tiled = use_spatial_tiling && (height > s.tile_size || width > s.tile_size);
    if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] normalized_impl num_frames=%d h=%d w=%d tiled=%d\n", num_frames, height, width, (int)tiled);
    if (!tiled) {
        if (!encode_one(std::vector<float>(norm_in, norm_in + static_cast<size_t>(s.in_channels) *
                                                               num_frames * height * width),
                        height, width, moments, mc, mt, mh, mw))
            return false;
    } else {
        TileGridPlan grid = plan_tile_grid(height, width, s.tile_size, s.tile_overlap_min, ratio);
        const int32_t ny = static_cast<int32_t>(grid.y_axis.starts.size());
        const int32_t nx = static_cast<int32_t>(grid.x_axis.starts.size());
        std::vector<std::vector<float>> tiles(static_cast<size_t>(ny) * nx);
        std::vector<int32_t> tile_th(static_cast<size_t>(ny) * nx, 0);
        std::vector<int32_t> tile_tw(static_cast<size_t>(ny) * nx, 0);
        const size_t hw = static_cast<size_t>(height) * width;
        // Pass 1: encode every tile raw (moments domain).
        for (int32_t iy = 0; iy < ny; ++iy) {
            const int32_t sub_h = grid.y_axis.lens[static_cast<size_t>(iy)];
            for (int32_t ix = 0; ix < nx; ++ix) {
                const int32_t sub_w = grid.x_axis.lens[static_cast<size_t>(ix)];
                const size_t idx = static_cast<size_t>(iy) * nx + ix;
                std::vector<float> tile(static_cast<size_t>(s.in_channels) * num_frames * sub_h * sub_w);
                for (int32_t c = 0; c < s.in_channels; ++c)
                    for (int32_t t = 0; t < num_frames; ++t)
                        for (int32_t r = 0; r < sub_h; ++r)
                            std::memcpy(tile.data() + ((size_t)c * num_frames + t) * sub_h * sub_w + (size_t)r * sub_w,
                                        norm_in + ((size_t)c * num_frames + t) * hw +
                                            (size_t)(grid.y_axis.starts[static_cast<size_t>(iy)] + r) * width +
                                            grid.x_axis.starts[static_cast<size_t>(ix)],
                                        static_cast<size_t>(sub_w) * sizeof(float));
                int32_t tc = 0, tt = 0, tht = 0, twt = 0;
                if (!encode_one(tile, sub_h, sub_w, tiles[idx], tc, tt, tht, twt)) return false;
                tile_th[idx] = tht;
                tile_tw[idx] = twt;
                mc = tc; mt = tt;
            }
        }
        mh = grid.latent_h; mw = grid.latent_w;
        // Pass 2: feather blend exactly like ComfyUI MiniMaxH3VideoVAE.tiled_encode():
        //   rows[i][j] is the tile after blending with the PREVIOUS ROW's trimmed tile (i-1, j)
        //   at the top (dim -2) and the same-row left neighbour's trimmed tile (i, j-1) at the
        //   left (dim -1); then the tile is trimmed by latent_y_overlap[i] bottom rows and
        //   latent_x_overlap[j] right columns (except the last row/column). Blend order:
        //   row-major; weights wa = 1 - pos/ext, wb = pos/ext over the overlap extent.
        auto blend_axis = [&](std::vector<float>& dst, int32_t d_th, int32_t d_tw,
                              const std::vector<float>& src, int32_t s_th, int32_t s_tw,
                              int32_t C, int32_t T, int32_t ext, int32_t dim,
                              bool src_from_start) {
            // dst += src * weight on the overlap extent along `dim`; the overlap is the last
            // `ext` positions of src and the first `ext` positions of dst, or the last ext of
            // both (dim == -2 like torch's slice(-ext) on a and slice(0, ext) on b).
            if (ext <= 0) return;
            if (dim == -2) {
                const int32_t rows = std::min({s_th, d_th, ext});
                const int32_t cols = std::min(s_tw, d_tw);
                for (int32_t c = 0; c < C; ++c)
                    for (int32_t t = 0; t < T; ++t) {
                        const float* a = src.data() + ((size_t)c * T + t) * s_th * s_tw;
                        float* b = dst.data() + ((size_t)c * T + t) * d_th * d_tw;
                        for (int32_t r = 0; r < rows; ++r) {
                            const float wb = static_cast<float>(r) / static_cast<float>(rows);
                            const float wa = 1.0f - wb;
                            for (int32_t col = 0; col < cols; ++col) {
                                const float av = a[(size_t)(s_th - rows + r) * s_tw + col];
                                b[(size_t)r * d_tw + col] = av * wa + b[(size_t)r * d_tw + col] * wb;
                            }
                        }
                    }
            } else {
                const int32_t rows = std::min(s_th, d_th);
                const int32_t cols = std::min({s_tw, d_tw, ext});
                for (int32_t c = 0; c < C; ++c)
                    for (int32_t t = 0; t < T; ++t) {
                        const float* a = src.data() + ((size_t)c * T + t) * s_th * s_tw;
                        float* b = dst.data() + ((size_t)c * T + t) * d_th * d_tw;
                        for (int32_t r = 0; r < rows; ++r) {
                            for (int32_t col = 0; col < cols; ++col) {
                                const float wb = static_cast<float>(col) / static_cast<float>(cols);
                                const float wa = 1.0f - wb;
                                const float av = a[(size_t)r * s_tw + (s_tw - cols + col)];
                                b[(size_t)r * d_tw + col] = av * wa + b[(size_t)r * d_tw + col] * wb;
                            }
                        }
                    }
            }
            (void)src_from_start;
        };

        std::vector<std::vector<float>> prev_row(nx);   // trimmed tiles of the previous row
        std::vector<int32_t> prev_h(nx, 0), prev_w(nx, 0);
        std::vector<std::vector<float>> row_out(nx);
        std::vector<int32_t> row_h(nx, 0), row_w(nx, 0);
        std::vector<std::vector<float>> final_rows(ny);
        std::vector<int32_t> final_h(ny, 0), final_w(ny, 0);
        for (int32_t iy = 0; iy < ny; ++iy) {
            for (int32_t ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy) * nx + ix;
                std::vector<float> tile = tiles[idx];   // copy (raw tiles are kept for blending)
                int32_t tht = tile_th[idx], twt = tile_tw[idx];
                const int32_t C = mc, T = mt;
                // top blend with previous row's (trimmed) tile
                if (iy > 0) {
                    const int32_t ext = std::min({prev_h[ix], tht, grid.y_axis.overlaps[static_cast<size_t>(iy - 1)] / ratio});
                    blend_axis(tile, tht, twt, prev_row[ix], prev_h[ix], prev_w[ix], C, T, ext, -2, true);
                }
                // left blend with the same row's RAW (untrimmed) left tile, like the reference
                // (ComfyUI blends against `row[j-1]` = the raw encoded tile).
                if (ix > 0) {
                    const size_t lidx = static_cast<size_t>(iy) * nx + (ix - 1);
                    const int32_t ext = std::min({tile_tw[lidx], twt, grid.x_axis.overlaps[static_cast<size_t>(ix - 1)] / ratio});
                    blend_axis(tile, tht, twt, tiles[lidx], tile_th[lidx], tile_tw[lidx], C, T, ext, -1, true);
                }
                // trim: bottom rows (if not last row) and right columns (if not last column)
                int32_t keep_h = tht - ((iy < ny - 1) ? grid.y_axis.overlaps[static_cast<size_t>(iy)] / ratio : 0);
                int32_t keep_w = twt - ((ix < nx - 1) ? grid.x_axis.overlaps[static_cast<size_t>(ix)] / ratio : 0);
                std::vector<float> trimmed(static_cast<size_t>(C) * T * keep_h * keep_w);
                for (int32_t c = 0; c < C; ++c)
                    for (int32_t t = 0; t < T; ++t) {
                        const float* src = tile.data() + ((size_t)c * T + t) * tht * twt;
                        float* dst = trimmed.data() + ((size_t)c * T + t) * keep_h * keep_w;
                        for (int32_t r = 0; r < keep_h; ++r)
                            std::memcpy(dst + (size_t)r * keep_w, src + (size_t)r * twt, (size_t)keep_w * sizeof(float));
                    }
                row_out[ix] = std::move(trimmed);
                row_h[ix] = keep_h; row_w[ix] = keep_w;
            }
            // concatenate this row along W
            int32_t full_w = 0;
            for (int32_t ix = 0; ix < nx; ++ix) full_w += row_w[ix];
            const int32_t full_h = row_h[0];
            final_rows[iy].assign(static_cast<size_t>(mc) * mt * full_h * full_w, 0.0f);
            int32_t off = 0;
            for (int32_t ix = 0; ix < nx; ++ix) {
                for (int32_t c = 0; c < mc; ++c)
                    for (int32_t t = 0; t < mt; ++t) {
                        const float* src = row_out[ix].data() + ((size_t)c * mt + t) * row_h[ix] * row_w[ix];
                        float* dst = final_rows[iy].data() + ((size_t)c * mt + t) * full_h * full_w;
                        for (int32_t r = 0; r < row_h[ix]; ++r)
                            std::memcpy(dst + (size_t)r * full_w + off, src + (size_t)r * row_w[ix],
                                        (size_t)row_w[ix] * sizeof(float));
                    }
                off += row_w[ix];
            }
            final_h[iy] = full_h; final_w[iy] = full_w;
            // remember the RAW tiles of this row for the next row's top blend
            prev_row.assign(static_cast<size_t>(nx), {});
            prev_h.assign(static_cast<size_t>(nx), 0); prev_w.assign(static_cast<size_t>(nx), 0);
            for (int32_t ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy) * nx + ix;
                prev_row[ix] = tiles[idx]; prev_h[ix] = tile_th[idx]; prev_w[ix] = tile_tw[idx];
            }
        }
        // stack rows along H
        int32_t total_h = 0, total_w = final_w.empty() ? 0 : final_w[0];
        for (int32_t iy = 0; iy < ny; ++iy) total_h += final_h[iy];
        moments.assign(static_cast<size_t>(mc) * mt * total_h * total_w, 0.0f);
        int32_t y_off = 0;
        for (int32_t iy = 0; iy < ny; ++iy) {
            for (int32_t c = 0; c < mc; ++c)
                for (int32_t t = 0; t < mt; ++t) {
                    const float* src = final_rows[iy].data() + ((size_t)c * mt + t) * final_h[iy] * total_w;
                    float* dst = moments.data() + ((size_t)c * mt + t) * total_h * total_w;
                    for (int32_t r = 0; r < final_h[iy]; ++r)
                        std::memcpy(dst + (size_t)(y_off + r) * total_w, src + (size_t)r * total_w,
                                    (size_t)total_w * sizeof(float));
                }
            y_off += final_h[iy];
        }
        mw = total_w; mh = total_h;
    }

    // ---- latent finalize or raw moments
    if (getenv("P14_DEBUG")) fprintf(stderr, "[dbg] normalized_impl done mc=%d mt=%d mh=%d mw=%d\n", mc, mt, mh, mw);
    out_h = mh; out_w = mw;
    if (apply_latent_norm) {
        out_c = s.z_channels; out_t = mt;
        const size_t l_thw = static_cast<size_t>(mt) * mh * mw;
        out.resize(static_cast<size_t>(out_c) * l_thw);
        for (int32_t c = 0; c < out_c; ++c) {
            const float m = s.latents_mean[static_cast<size_t>(c)];
            const float inv_s = 1.0f / s.latents_std[static_cast<size_t>(c)];
            const float* src = moments.data() + static_cast<size_t>(c) * l_thw;
            float* dst = out.data() + static_cast<size_t>(c) * l_thw;
            for (size_t i = 0; i < l_thw; ++i) {
                const float val = (src[i] - m) * inv_s;
                if (!std::isfinite(val)) return fail(err, "non-finite normalized latent");
                dst[i] = val;
            }
        }
    } else {
        out_c = mc; out_t = mt;
        out = std::move(moments);
    }
    return true;
}

}  // namespace xpu_vae
