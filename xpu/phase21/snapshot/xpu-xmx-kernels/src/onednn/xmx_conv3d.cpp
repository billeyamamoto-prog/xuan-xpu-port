// xmx_conv3d.cpp — oneDNN-backed conv3d kernel (video VAE encoder/decoder).
// BF16 dot + FP32 accumulation, BF16 RNE output. SYCL stub for B70.
//
// Original code, Apache-2.0, derivative of public Intel oneDNN conv3d usage.
//
// PROTOTYPE: host C++20 reference; SYCL stub for B70.
//
// Safety rules: device pointers only; single kernel <= 98,304 work-items.
#include "xmx_kernels.hpp"
#include "xmx_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xpu_xmx {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

// Host reference: direct conv3d (N,C,T,H,W) with BF16 inputs/weights, FP32
// accumulation, BF16 RNE output.
void ref_conv3d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
    int32_t H, int32_t W,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
    int32_t Kh, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_T, int32_t& out_H, int32_t& out_W) {
    // Assume stride=1, padding=0, dilation=1 (match xuan VAE conv layout).
    out_T = T - Kt + 1;
    out_H = H - Kh + 1;
    out_W = W - Kw + 1;
    if (out_T <= 0 || out_H <= 0 || out_W <= 0) return;
    const int32_t out_plane = out_H * out_W;
    const int32_t out_vol = out_T * out_plane;
    const int32_t kernel_vol = Kt * Kh * Kw;
    const int32_t in_plane = H * W;
    const int32_t in_vol = T * in_plane;
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t oc = 0; oc < Cout; ++oc) {
            float bias_v = bias ? bf16_to_f32(bias[oc].bits) : 0.0f;
            for (int32_t t = 0; t < out_T; ++t) {
                for (int32_t y = 0; y < out_H; ++y) {
                    for (int32_t x = 0; x < out_W; ++x) {
                        float acc = bias_v;
                        for (int32_t ic = 0; ic < C; ++ic) {
                            for (int32_t kt = 0; kt < Kt; ++kt) {
                                for (int32_t kh = 0; kh < Kh; ++kh) {
                                    for (int32_t kw = 0; kw < Kw; ++kw) {
                                        const int32_t it = t + kt;
                                        const int32_t iy = y + kh;
                                        const int32_t ix = x + kw;
                                        const size_t iidx =
                                            ((static_cast<size_t>(n) * C + ic) * T + it) * in_plane +
                                            iy * W + ix;
                                        const size_t widx =
                                            ((static_cast<size_t>(oc) * C + ic) * Kt + kt) * Kh * Kw +
                                            kh * Kw + kw;
                                        acc += bf16_to_f32(input[iidx].bits) *
                                               bf16_to_f32(weight[widx].bits);
                                    }
                                }
                            }
                        }
                        const size_t oidx =
                            ((static_cast<size_t>(n) * Cout + oc) * out_T + t) * out_plane +
                            y * out_W + x;
                        output[oidx] = f32_to_bf16(acc);  // single BF16 RNE cast
                    }
                }
            }
        }
    }
}

}  // namespace

bool XmxKernels::conv3d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
    int32_t H, int32_t W,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
    int32_t Kh, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_T, int32_t& out_H, int32_t& out_W,
    queue& /*q*/, std::string* err) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || T <= 0 || H <= 0 ||
        W <= 0 || Cout <= 0 || Kt <= 0 || Kh <= 0 || Kw <= 0) {
        return fail(err, "conv3d_bf16: invalid args");
    }
    ref_conv3d_bf16(input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw, bias,
                    output, out_T, out_H, out_W);
    return true;
}

}  // namespace xpu_xmx
