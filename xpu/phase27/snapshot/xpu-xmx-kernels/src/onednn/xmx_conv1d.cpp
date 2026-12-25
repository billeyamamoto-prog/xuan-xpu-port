// xmx_conv1d.cpp — oneDNN-backed conv1d / conv_transpose1d kernels (audio VAE).
// BF16 dot + FP32 accumulation, BF16 RNE output. SYCL stub for B70.
//
// Original code, Apache-2.0, derivative of public Intel oneDNN conv1d usage.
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

}  // namespace

bool XmxKernels::conv1d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L,
    queue& /*q*/, std::string* err) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || L <= 0 ||
        Cout <= 0 || Kw <= 0) {
        return fail(err, "conv1d_bf16: invalid args");
    }
    out_L = L - Kw + 1;
    if (out_L <= 0) return fail(err, "conv1d_bf16: output length <= 0");
    const int32_t kernel_vol = Kw;
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t oc = 0; oc < Cout; ++oc) {
            float bias_v = bias ? bf16_to_f32(bias[oc].bits) : 0.0f;
            for (int32_t l = 0; l < out_L; ++l) {
                float acc = bias_v;
                for (int32_t ic = 0; ic < C; ++ic) {
                    for (int32_t k = 0; k < Kw; ++k) {
                        const size_t iidx =
                            (static_cast<size_t>(n) * C + ic) * L + (l + k);
                        const size_t widx =
                            (static_cast<size_t>(oc) * C + ic) * Kw + k;
                        acc += bf16_to_f32(input[iidx].bits) *
                               bf16_to_f32(weight[widx].bits);
                    }
                }
                output[(static_cast<size_t>(n) * Cout + oc) * out_L + l] =
                    f32_to_bf16(acc);  // single BF16 RNE cast
            }
        }
    }
    return true;
}

bool XmxKernels::conv_transpose1d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L,
    queue& /*q*/, std::string* err) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || L <= 0 ||
        Cout <= 0 || Kw <= 0) {
        return fail(err, "conv_transpose1d_bf16: invalid args");
    }
    // conv_transpose1d stride=1, padding=0: out_L = L + Kw - 1
    out_L = L + Kw - 1;
    // zero-init output
    const size_t total = static_cast<size_t>(N) * Cout * out_L;
    for (size_t i = 0; i < total; ++i) output[i] = __hip_bfloat16{static_cast<uint16_t>(0)};
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t oc = 0; oc < Cout; ++oc) {
            float bias_v = bias ? bf16_to_f32(bias[oc].bits) : 0.0f;
            for (int32_t ic = 0; ic < C; ++ic) {
                for (int32_t l = 0; l < L; ++l) {
                    float ival = bf16_to_f32(input[(static_cast<size_t>(n) * C + ic) * L + l].bits);
                    for (int32_t k = 0; k < Kw; ++k) {
                        const size_t widx =
                            (static_cast<size_t>(oc) * C + ic) * Kw + k;
                        float wval = bf16_to_f32(weight[widx].bits);
                        size_t oidx =
                            ((static_cast<size_t>(n) * Cout + oc) * out_L + l + k);
                        float cur = bf16_to_f32(output[oidx].bits);
                        cur += ival * wval;  // FP32 accum
                        output[oidx] = f32_to_bf16(cur);  // BF16 RNE each accumulate
                    }
                }
            }
            // add bias once per output position
            for (int32_t l = 0; l < out_L; ++l) {
                size_t oidx = ((static_cast<size_t>(n) * Cout + oc) * out_L + l);
                float cur = bf16_to_f32(output[oidx].bits) + bias_v;
                output[oidx] = f32_to_bf16(cur);
            }
        }
    }
    return true;
}

}  // namespace xpu_xmx
