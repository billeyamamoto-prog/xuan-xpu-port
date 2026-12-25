// enc_onednn.cpp — oneDNN (dnnl) convolution fast path for the XPU VAE encoder.
// Original code, Apache-2.0 (xuan-xpu-port phase 14).
#include "enc_onednn.hpp"

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <memory>
#include <mutex>

namespace xpu_vae {

using namespace dnnl;

namespace {
struct EngineCache {
    engine eng{engine::kind::gpu, 0};
    bool ok = false;
};
EngineCache* get_engine(sycl::queue& q) {
    // one engine per process (oneDNN SYCL engine bound to device/context); created lazily.
    static EngineCache* cache = nullptr;
    if (!cache) {
        auto* c = new EngineCache();
        try {
            c->eng = sycl_interop::make_engine(q.get_device(), q.get_context());
            c->ok = true;
        } catch (...) {
            c->ok = false;
        }
        cache = c;
    }
    return cache;
}
}  // namespace

bool onednn_available(sycl::queue& q) { return get_engine(q)->ok; }

bool conv3d_onednn(sycl::queue& q, const float* padded_in, int32_t t_pad, int32_t h_pad,
                   int32_t w_pad, float* out, int32_t& ot, int32_t& oh, int32_t& ow,
                   const OnednnConvSpec& spec, std::string* err) {
    EngineCache* ec = get_engine(q);
    if (!ec->ok) return false;
    try {
        const int32_t N = 1;
        const int32_t IC = spec.ic, OC = spec.oc;
        const int32_t KT = spec.kt, KH = spec.kh, KW = spec.kw;
        ot = (t_pad - KT) / spec.stride_t + 1;
        oh = (h_pad - KH) / spec.stride_h + 1;
        ow = (w_pad - KW) / spec.stride_w + 1;
        if (ot <= 0 || oh <= 0 || ow <= 0) return false;
        auto src_md = memory::desc({N, IC, t_pad, h_pad, w_pad}, memory::data_type::f32,
                                   memory::format_tag::ncdhw);
        auto w_md = memory::desc({OC, IC, KT, KH, KW}, memory::data_type::f32,
                                 memory::format_tag::oidhw);
        auto dst_md = memory::desc({N, OC, ot, oh, ow}, memory::data_type::f32,
                                   memory::format_tag::ncdhw);
        memory::desc b_md = memory::desc({OC}, memory::data_type::f32, memory::format_tag::a);
        memory::dims strides{1, 1, spec.stride_t, spec.stride_h, spec.stride_w};
        memory::dims pdl{0, 0, 0, 0, 0}, pdr{0, 0, 0, 0, 0};
        convolution_forward::primitive_desc pd;
        if (spec.bias) {
            pd = convolution_forward::primitive_desc(ec->eng, prop_kind::forward_inference,
                                                     algorithm::convolution_direct, src_md, w_md,
                                                     b_md, dst_md, strides, pdl, pdr);
        } else {
            pd = convolution_forward::primitive_desc(ec->eng, prop_kind::forward_inference,
                                                     algorithm::convolution_direct, src_md, w_md,
                                                     dst_md, strides, pdl, pdr);
        }
        // oneDNN may pick a blocked layout for src/dst; we only bind plain (no blocks)
        // contiguous layouts to USM memory directly, otherwise the caller falls back to the
        // SYCL reference kernel.
        auto plain = [](const memory::desc& d) { return d.get_inner_nblks() == 0; };
        const auto src_ud_md = pd.src_desc();
        const auto dst_ud_md = pd.dst_desc();
        const auto w_ud_md = pd.weights_desc();
        if (!plain(src_ud_md) || !plain(dst_ud_md) || !plain(w_ud_md)) return false;
        // Verify the layouts are the plain ncdhw / oidhw we bind (same strides).
        auto strides_of = [](const memory::desc& d) { return d.get_strides(); };
        const auto ss = strides_of(src_ud_md), ds = strides_of(dst_ud_md), ws = strides_of(w_ud_md);
        const int64_t esrc = (int64_t)w_pad * h_pad;
        const int64_t edst = (int64_t)ow * oh;
        const int64_t ew = (int64_t)KW * KH;
        if (ss[4] != 1 || ss[3] != w_pad || ss[2] != esrc || ss[1] != (int64_t)t_pad * esrc) {
            return false;  // not ncdhw contiguous
        }
        if (ds[4] != 1 || ds[3] != ow || ds[2] != edst || ds[1] != (int64_t)ot * edst) return false;
        if (ws[4] != 1 || ws[3] != KW || ws[2] != ew || ws[1] != (int64_t)KT * ew) return false;
        auto src_mem = sycl_interop::make_memory(src_ud_md, ec->eng, sycl_interop::memory_kind::usm,
                                                 const_cast<float*>(padded_in));
        auto w_mem = sycl_interop::make_memory(w_ud_md, ec->eng, sycl_interop::memory_kind::usm,
                                               const_cast<float*>(spec.weight));
        auto dst_mem = sycl_interop::make_memory(dst_ud_md, ec->eng, sycl_interop::memory_kind::usm,
                                                 out);
        stream strm = sycl_interop::make_stream(ec->eng, q);
        convolution_forward prim(pd);
        if (spec.bias) {
            auto b_md2 = pd.bias_desc();
            auto b_mem = sycl_interop::make_memory(b_md2, ec->eng, sycl_interop::memory_kind::usm,
                                                   const_cast<float*>(spec.bias));
            prim.execute(strm, {{DNNL_ARG_SRC, src_mem},
                                {DNNL_ARG_WEIGHTS, w_mem},
                                {DNNL_ARG_BIAS, b_mem},
                                {DNNL_ARG_DST, dst_mem}});
        } else {
            prim.execute(strm, {{DNNL_ARG_SRC, src_mem},
                                {DNNL_ARG_WEIGHTS, w_mem},
                                {DNNL_ARG_DST, dst_mem}});
        }
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("onednn conv3d failed: ") + e.what();
        return false;
    }
}

}  // namespace xpu_vae
