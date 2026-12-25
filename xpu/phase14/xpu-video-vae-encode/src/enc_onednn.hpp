// enc_onednn.hpp — optional oneDNN (dnnl 2026.1) convolution fast path for the XPU VAE encoder.
// Original code, Apache-2.0 (xuan-xpu-port phase 14).
//
// The SYCL reference kernels are the parity path; this fast path replaces the 3x3x3/1x1x1
// convolutions with dnnl::convolution_forward on the same in-order SYCL queue (USM memory).
// Reflect spatial padding and the causal temporal front pad are materialised by a SYCL pad
// kernel first (oneDNN only expresses zero padding).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

namespace xpu_vae {

namespace sycl_kernels {
// Reflect spatial pad + causal front zero pad: [C,T,H,W] -> [C, T+front_t, H+pt+pb, W+pl+pr].
void launch_pad_reflect_causal(sycl::queue& q, const float* in, float* out, int32_t c, int32_t t,
                               int32_t h, int32_t w, int32_t front_t, int32_t pt, int32_t pb,
                               int32_t pl, int32_t pr, size_t local_size = 256);
}  // namespace sycl_kernels

struct OnednnConvSpec {
    const float* weight;   // device [oc, ic, kt, kh, kw]
    const float* bias;     // device [oc] or nullptr
    int32_t ic, oc;
    int32_t kt, kh, kw;
    int32_t stride_t, stride_h, stride_w;
    int32_t front_t;       // causal front zeros (applied via padding_l in the pad kernel)
    int32_t pad_top, pad_bottom, pad_left, pad_right;
};

// Executes a single convolution (pad already materialised into `padded_in` with dims
// [ic, T+front_t, H+pt+pb, W+pl+pr], stride applied by oneDNN, pad = 0).
// Returns false if oneDNN cannot build the primitive (caller falls back to the SYCL kernel).
bool conv3d_onednn(sycl::queue& q, const float* padded_in, int32_t t_pad, int32_t h_pad,
                   int32_t w_pad, float* out, int32_t& ot, int32_t& oh, int32_t& ow,
                   const OnednnConvSpec& spec, std::string* err = nullptr);

// True if the oneDNN engine for this queue was created successfully.
bool onednn_available(sycl::queue& q);

}  // namespace xpu_vae
