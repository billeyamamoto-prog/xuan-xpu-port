// xmx_swiglu.cpp — SwiGLU + gated residual kernel (XMX stub).
//
// out[i] = bf16_rne( x[i] + silu(gate[i]) * up[i] )   (f32 silu, f32 mul/add,
// single bf16 RNE cast). Optional gated add: out[i] = bf16_rne( x[i] +
// gate_res[i] * value[i] ).
//
// Original code, Apache-2.0, derivative of xuan SwiGLU + gated residual design.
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

bool XmxKernels::swiglu_gated_residual(
    const __hip_bfloat16* gate, const __hip_bfloat16* up,
    const __hip_bfloat16* x, const __hip_bfloat16* gate_res,
    const __hip_bfloat16* value, __hip_bfloat16* out,
    int64_t n, queue& /*q*/, std::string* err) {
    if (!gate || !up || !x || !out || n <= 0) {
        return fail(err, "swiglu_gated_residual: invalid args");
    }
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float g = bf16_to_f32(gate[i0 + i].bits);
            float u = bf16_to_f32(up[i0 + i].bits);
            float silu = g / (1.0f + std::exp(-g));  // f32 sigmoid
            float v = bf16_to_f32(x[i0 + i].bits) + silu * u;  // f32 add
            if (gate_res && value) {
                v += bf16_to_f32(gate_res[i0 + i].bits) *
                     bf16_to_f32(value[i0 + i].bits);  // gated add
            }
            out[i0 + i] = f32_to_bf16(v);  // single bf16 RNE cast
        }
    }
    return true;
}

}  // namespace xpu_xmx
