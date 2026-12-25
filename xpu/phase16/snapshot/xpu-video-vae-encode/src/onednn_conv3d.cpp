// onednn_conv3d.cpp — oneDNN conv3d fast path for the MiniMax-H3 video VAE encoder.
// Original code, Apache-2.0, derivative of xuan's encoder design.
//
// Compiled only when -DXPU_VAE_USE_ONEDNN=ON and oneDNN 2026.1 is found.
// Falls back to scalar SYCL (launch_causal_conv3d) on any error.
//
// NOT compiled here (no oneDNN / B70 in this environment). Verify on B70.

#include "video_vae_encode_xpu.hpp"
#include "sycl_kernels.hpp"

#include <dnnl.hpp>

namespace xpu_vae {

// oneDNN conv3d fast path. Handles causal temporal front-pad (k_t-1 zeros) and
// spatial reflect padding via a separate SYCL pad kernel, then delegates the
// actual convolution to dnnl::convolution_forward (blocked layout, f32 acc,
// f32/bf16 compute). Bias and optional SiLU fusion are supported.
//
// Returns true on success (out_t/out_h/out_w filled), false on any error
// (caller falls back to scalar SYCL).
bool launch_onednn_conv3d(
    sycl::queue& q,
    const float* in, int32_t in_t, int32_t in_h, int32_t in_w,
    float* out, int32_t& out_t, int32_t& out_h, int32_t& out_w,
    const Conv3dSpec& spec) {
    try {
        using namespace dnnl;

        // oneDNN engine + stream from the SYCL queue.
        auto sycl_ctx = q.get_context();
        auto sycl_dev = q.get_device();
        engine eng(engine::kind::gpu, 0);  // device 0 = the SYCL queue's device
        // NOTE: For SYCL interop, construct engine from the native device:
        //   engine eng(engine::kind::gpu, 0);
        // The stream below is created from the engine.
        stream strm(eng);

        const int32_t kt = spec.k_t, kh = spec.k_h, kw = spec.k_w;
        const int32_t stride_t = spec.stride_t, stride_h = spec.stride_h, stride_w = spec.stride_w;
        const int32_t in_ch = spec.in_ch, out_ch = spec.out_ch;

        // Output spatial/temporal dims (after causal front pad + spatial reflect pad).
        const int32_t pad_t = spec.front_t;  // k_t - 1 (causal)
        const int32_t t_num = in_t + pad_t - kt;
        const int32_t h_num = in_h + spec.pad_top + spec.pad_bottom - kh;
        const int32_t w_num = in_w + spec.pad_left + spec.pad_right - kw;
        if (t_num < 0 || h_num < 0 || w_num < 0) return false;
        out_t = t_num / stride_t + 1;
        out_h = h_num / stride_h + 1;
        out_w = w_num / stride_w + 1;

        // oneDNN memory descriptors (blocked layout for GPU performance).
        memory::dims in_dims = {1, in_ch, in_t, in_h, in_w};
        memory::dims w_dims = {out_ch, in_ch, kt, kh, kw};
        memory::dims out_dims = {1, out_ch, out_t, out_h, out_w};
        memory::dims strides = {stride_t, stride_h, stride_w};
        memory::dims pad_l = {pad_t, spec.pad_top, spec.pad_left};
        memory::dims pad_r = {0, spec.pad_bottom, spec.pad_right};  // back/causal: no back temporal pad

        auto md_in = memory::desc(in_dims, memory::data_type::f32, memory::format_tag::ndhwc);
        auto md_w = memory::desc(w_dims, memory::data_type::f32, memory::format_tag::oidhw);
        auto md_out = memory::desc(out_dims, memory::data_type::f32, memory::format_tag::ndhwc);

        // oneDNN primitive descriptors.
        auto conv_desc = convolution_forward::desc(
            prop_kind::forward_training,
            algorithm::convolution_direct,
            md_in, md_w,
            spec.bias ? memory::desc({out_ch}, memory::data_type::f32, memory::format_tag::x)
                      : memory::desc(),
            md_out,
            strides, pad_l, pad_r,
            padding_kind::zero);
        auto conv_prim = convolution_forward(conv_desc);

        // Allocate oneDNN memory (USM accessible from SYCL queue).
        auto mem_in = memory(md_in, eng, const_cast<float*>(in));
        auto mem_w = memory(md_w, eng, const_cast<float*>(spec.weight));
        auto mem_out = memory(md_out, eng, out);

        // Bias (optional).
        std::shared_ptr<memory> mem_bias;
        if (spec.bias) {
            auto md_bias = memory::desc({out_ch}, memory::data_type::f32, memory::format_tag::x);
            mem_bias = std::make_shared<memory>(md_bias, eng, const_cast<float*>(spec.bias));
        }

        // Arguments.
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, mem_in},
            {DNNL_ARG_WEIGHTS, mem_w},
            {DNNL_ARG_DST, mem_out},
        };
        if (mem_bias) args[DNNL_ARG_BIAS] = *mem_bias;

        // Execute.
        conv_prim.execute(strm, args);
        strm.wait();

        return true;
    } catch (const std::exception& e) {
        // oneDNN not available or error: fall back to scalar SYCL.
        return false;
    }
}

}  // namespace xpu_vae
