// onednn_conv3d.cpp — oneDNN conv3d fast path for the MiniMax-H3 video VAE encoder.
// Original code, Apache-2.0 (xuan-xpu-port phase 31; semantics = Phase 14's
// verified enc_onednn conv3d path).
//
// Phase 31 fix (incident analysis, see XPU_PORT_PHASE31.md §incident):
//  * the phase-18 version created the oneDNN destination in `ndhwc` layout
//    while the caller's buffer is ncdhw (wrong output values) and passed the
//    pads into oneDNN (zero padding, not reflect) — never validated on B70;
//  * on B70 a 17x64x64 run through that path hung: xe reported
//    "Timedout job ... ccs guc_id=6" + Xe device coredump (no engine reset);
//  * this rewrite restores the Phase-14 validated design: materialise the
//    causal front pad + reflect spatial pad into a padded device buffer
//    (launch_pad_reflect_causal), then dnnl::convolution_forward f32 with
//    explicit ncdhw / oidhw layouts and pad 0, one cached engine bound to the
//    queue's device AND context, layout-plainness checks (fallback otherwise).
//
// Compiled only when -DXPU_VAE_USE_ONEDNN=1.  Falls back to scalar SYCL
// (launch_causal_conv3d) on any error (returns false).
#include "video_vae_encode_xpu.hpp"
#include "sycl_kernels.hpp"

// phase 18: oneDNN 2026.1 C++ API — convolution_forward::primitive_desc
// (engine + prop_kind + algorithm + memory descriptors).  The SYCL interop
// <dnnl_sycl.hpp> is required for engine/stream construction from a sycl::queue.
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>

#include <memory>
#include <mutex>
#include <unordered_map>

namespace xpu_vae {
namespace sycl_kernels {

namespace {

struct OneDnnEngineCache {
    dnnl::engine eng;
    bool ok = false;
    sycl::device dev;
    sycl::context ctx;
    bool has_dev = false;
};

// One engine per process, bound to the first queue's device AND context
// (debug1 DEBUG 1b: a same-device different-context queue must not reuse the
// engine — that is the ze GPF / copy-engine reset class).
OneDnnEngineCache* get_engine(sycl::queue& q) {
    static std::mutex mu;
    static OneDnnEngineCache* cache = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (!cache) {
        cache = new OneDnnEngineCache();
        try {
            cache->eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
            cache->dev = q.get_device();
            cache->ctx = q.get_context();
            cache->has_dev = true;
            cache->ok = true;
        } catch (...) {
            cache->ok = false;
        }
        return cache;
    }
    if (cache->ok && cache->has_dev &&
        (cache->dev != q.get_device() || cache->ctx != q.get_context())) {
        // context mismatch: the caller must fall back to the scalar path
        cache->ok = false;
    }
    return cache;
}

}  // namespace

// oneDNN conv3d f32 fast path.  `in` is [in_ch, in_t, in_h, in_w] NCDHW-like
// (N=1 folded out); `spec` carries the pad/stride/kernel/bias description.
// The causal front pad + reflect spatial pad are materialised into a padded
// device buffer first (pad 0 for oneDNN); oneDNN runs ncdhw src/dst with oidhw
// weights, f32 accumulate, bias (optional).  Returns true on success.
bool launch_onednn_conv3d(
    sycl::queue& q,
    const float* in, int32_t in_t, int32_t in_h, int32_t in_w,
    float* out, int32_t& out_t, int32_t& out_h, int32_t& out_w,
    const Conv3dSpec& spec) {
    OneDnnEngineCache* ec = get_engine(q);
    if (!ec || !ec->ok) return false;
    float* pin = nullptr;
    void* scratch = nullptr;
    try {
        using namespace dnnl;
        const int32_t IC = spec.in_ch, OC = spec.out_ch;
        const int32_t KT = spec.k_t, KH = spec.k_h, KW = spec.k_w;
        const int32_t front = spec.front_t;  // causal front zeros
        const int32_t pt = spec.pad_top, pb = spec.pad_bottom, pl = spec.pad_left,
                      pr = spec.pad_right;
        const int32_t t_pad = in_t + front, h_pad = in_h + pt + pb, w_pad = in_w + pl + pr;
        out_t = (t_pad - KT) / spec.stride_t + 1;
        out_h = (h_pad - KH) / spec.stride_h + 1;
        out_w = (w_pad - KW) / spec.stride_w + 1;
        if (out_t <= 0 || out_h <= 0 || out_w <= 0) return false;

        // 1) materialise the padded input (causal front zeros, reflect spatial)
        const size_t pad_numel = static_cast<size_t>(IC) * t_pad * h_pad * w_pad;
        pin = sycl::malloc_device<float>(pad_numel, q);
        if (!pin) return false;
        sycl_kernels::launch_pad_reflect_causal(q, in, pin, IC, in_t, in_h, in_w, front,
                                                 pt, pb, pl, pr);
        q.wait();

        const memory::dims in_dims = {1, IC, t_pad, h_pad, w_pad};
        const memory::dims w_dims = {OC, IC, KT, KH, KW};
        const memory::dims dst_dims = {1, OC, out_t, out_h, out_w};
        const memory::dims strides = {spec.stride_t, spec.stride_h, spec.stride_w};
        const memory::dims pads = {0, 0, 0};
        auto src_md = memory::desc(in_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        auto w_md = memory::desc(w_dims, memory::data_type::f32, memory::format_tag::oidhw);
        auto dst_md = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::ncdhw);
        auto b_md = memory::desc({OC}, memory::data_type::f32, memory::format_tag::a);
        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        convolution_forward::primitive_desc pd;
        if (spec.bias) {
            pd = convolution_forward::primitive_desc(ec->eng, prop_kind::forward_inference,
                                                     algorithm::convolution_direct, src_md,
                                                     w_md, b_md, dst_md, strides, pads, pads,
                                                     attr);
        } else {
            pd = convolution_forward::primitive_desc(ec->eng, prop_kind::forward_inference,
                                                     algorithm::convolution_direct, src_md,
                                                     w_md, dst_md, strides, pads, pads, attr);
        }
        // oneDNN may pick a blocked layout for src/dst/weights; we bind plain
        // USM pointers directly, so require plain (non-blocked) descriptors
        // with the ncdhw / oidhw strides we passed in (else fall back).
        auto plain = [](const memory::desc& d) { return d.get_inner_nblks() == 0; };
        const auto src_ud = pd.src_desc(), dst_ud = pd.dst_desc(), w_ud = pd.weights_desc();
        if (!plain(src_ud) || !plain(dst_ud) || !plain(w_ud)) {
            sycl::free(pin, q);
            return false;
        }
        {
            const auto ss = src_ud.get_strides(), ds = dst_ud.get_strides(),
                       ws = w_ud.get_strides();
            const int64_t esrc = static_cast<int64_t>(w_pad) * h_pad;
            const int64_t edst = static_cast<int64_t>(out_w) * out_h;
            const int64_t ew = static_cast<int64_t>(KW) * KH;
            if (ss[4] != 1 || ss[3] != w_pad || ss[2] != esrc ||
                ss[1] != static_cast<int64_t>(t_pad) * esrc) { sycl::free(pin, q); return false; }
            if (ds[4] != 1 || ds[3] != out_w || ds[2] != edst ||
                ds[1] != static_cast<int64_t>(out_t) * edst) { sycl::free(pin, q); return false; }
            if (ws[4] != 1 || ws[3] != KW || ws[2] != ew ||
                ws[1] != static_cast<int64_t>(KT) * ew) { sycl::free(pin, q); return false; }
        }
        // scratchpad is required because of scratchpad_mode(user); allocate it
        // for this op (freed before return).
        size_t sp_bytes = pd.scratchpad_desc().get_size();
        if (sp_bytes) {
            scratch = sycl::malloc_device(sp_bytes, q);
            if (!scratch) { sycl::free(pin, q); return false; }
        }
        auto src_mem = sycl_interop::make_memory(src_ud, ec->eng, sycl_interop::memory_kind::usm,
                                                 pin);
        auto w_mem = sycl_interop::make_memory(w_ud, ec->eng, sycl_interop::memory_kind::usm,
                                               const_cast<float*>(spec.weight));
        auto dst_mem = sycl_interop::make_memory(dst_ud, ec->eng, sycl_interop::memory_kind::usm,
                                                 out);
        dnnl::stream strm = sycl_interop::make_stream(ec->eng, q);
        convolution_forward prim(pd);
        std::unordered_map<int, memory> args = {{DNNL_ARG_SRC, src_mem},
                                                {DNNL_ARG_WEIGHTS, w_mem},
                                                {DNNL_ARG_DST, dst_mem}};
        if (spec.bias) {
            auto b_ud = pd.bias_desc();
            auto b_mem = sycl_interop::make_memory(b_ud, ec->eng, sycl_interop::memory_kind::usm,
                                                   const_cast<float*>(spec.bias));
            args.emplace(DNNL_ARG_BIAS, b_mem);
        }
        if (sp_bytes) {
            auto sp_md = pd.scratchpad_desc();
            auto sp_mem = sycl_interop::make_memory(sp_md, ec->eng,
                                                    sycl_interop::memory_kind::usm, scratch);
            args.emplace(DNNL_ARG_SCRATCHPAD, sp_mem);
        }
        prim.execute(strm, args);
        strm.wait();
        if (scratch) sycl::free(scratch, q);
        sycl::free(pin, q);
        return true;
    } catch (const std::exception& e) {
        if (scratch) sycl::free(scratch, q);
        if (pin) sycl::free(pin, q);
        return false;
    } catch (...) {
        if (scratch) sycl::free(scratch, q);
        if (pin) sycl::free(pin, q);
        return false;
    }
}

}  // namespace sycl_kernels
}  // namespace xpu_vae
