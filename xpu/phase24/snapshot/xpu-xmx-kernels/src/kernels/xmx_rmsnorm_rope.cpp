// xmx_rmsnorm_rope.cpp — fused RMSNorm + split-half RoPE kernel (XMX stub).
//
// qkv[S, 3*H*D] in place: RMSNorm over D (f32) then split-half rotation on
// [0, rot_dim): x'[d]   = bf16_rne(x0*c - x1*s), x'[d+h] = bf16_rne(x0*s + x1*c).
// Matches comfy_kitchen rms_rope_split_half_ bf16 rounding.
//
// Original code, Apache-2.0, derivative of xuan rmsnorm_rope.hip + public Intel
// XMX guidance.
//
// PROTOTYPE: host C++20 reference compiles standalone; SYCL device body is a
// stub for fill-in on B70.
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

bool XmxKernels::rmsnorm_rope_inplace(
    __hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D, int32_t rot_dim,
    const __hip_bfloat16* norm_w, const float* cos, const float* sin,
    float eps, queue& /*q*/, std::string* err) {
    if (!qkv || S <= 0 || H <= 0 || D <= 0 || !norm_w || !cos || !sin) {
        return fail(err, "rmsnorm_rope_inplace: invalid args");
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) {
        return fail(err, "rmsnorm_rope_inplace: rot_dim must be even, 0 <= rot_dim <= D");
    }
    const int32_t half_rot = rot_dim / 2;
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    const auto chunks = rows_per_launch(S);
    for (int32_t s0 = 0; s0 < S; s0 += chunks) {
        const int32_t c_len = std::min(chunks, S - s0);
        for (int32_t s = 0; s < c_len; ++s) {
            __hip_bfloat16* row = qkv + static_cast<size_t>(s0 + s) * row_stride;
            const float* cos_row = cos + static_cast<size_t>(s0 + s) * half_rot;
            const float* sin_row = sin + static_cast<size_t>(s0 + s) * half_rot;
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t qk = 0; qk < 2; ++qk) {
                    __hip_bfloat16* hd = (qk == 0) ? (row + static_cast<size_t>(h) * D)
                                                   : (row + static_cast<size_t>(H + h) * D);
                    // RMSNorm over D (f32 accumulation)
                    double sq = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        float v = bf16_to_f32(hd[d].bits);
                        sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    float rstd = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                    for (int32_t d = 0; d < D; ++d) {
                        float v = bf16_to_f32(hd[d].bits) * rstd *
                                  bf16_to_f32(norm_w[d].bits);
                        hd[d] = f32_to_bf16(v);  // bf16 RNE after norm
                    }
                    // Split-half RoPE on [0, rot_dim)
                    for (int32_t d = 0; d < half_rot; ++d) {
                        float x0 = bf16_to_f32(hd[d].bits);
                        float x1 = bf16_to_f32(hd[d + half_rot].bits);
                        float c = cos_row[d];
                        float sn = sin_row[d];
                        hd[d] = f32_to_bf16(x0 * c - x1 * sn);
                        hd[d + half_rot] = f32_to_bf16(x0 * sn + x1 * c);
                    }
                    // [rot_dim, D): already bf16 from RMSNorm
                }
            }
        }
    }
    return true;
}

}  // namespace xpu_xmx
