// xmx_snake_attn.cpp — snake activation + XMX attention kernels.
// BF16 dot + FP32 accumulation, BF16 RNE output. SYCL stub for B70.
//
// Original code, Apache-2.0, derivative of xuan audio VAE + attention designs
// and public Intel XMX guidance.
//
// PROTOTYPE: host C++20 reference; SYCL stub for B70.
//
// Safety rules: device pointers only; single kernel <= 98,304 work-items.
#include "xmx_kernels.hpp"
#include "xmx_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace xpu_xmx {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

bool XmxKernels::snake_bf16(
    const __hip_bfloat16* input,
    __hip_bfloat16* output,
    int64_t n,
    float alpha,
    queue& /*q*/, std::string* err) {
    if (!input || !output || n <= 0) return fail(err, "snake_bf16: invalid args");
    const int64_t chunks = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    for (int64_t i0 = 0; i0 < n; i0 += chunks) {
        const int64_t c_len = std::min(chunks, n - i0);
        for (int64_t i = 0; i < c_len; ++i) {
            float x = bf16_to_f32(input[i0 + i].bits);
            float v = x + (1.0f / alpha) * std::sin(alpha * x);  // f32
            output[i0 + i] = f32_to_bf16(v);  // single BF16 RNE cast
        }
    }
    return true;
}

bool XmxKernels::attention_bf16(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* K,
    const __hip_bfloat16* V,
    __hip_bfloat16* out,
    int32_t Sq, int32_t Sk, int32_t H, int32_t D,
    bool causal,
    queue& /*q*/, std::string* err) {
    if (!Q || !K || !V || !out || Sq <= 0 || Sk <= 0 || H <= 0 || D <= 0) {
        return fail(err, "attention_bf16: invalid args");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int64_t q_stride = static_cast<int64_t>(H) * D;
    const int64_t kv_stride = q_stride;
    // One work-item per query row; chunk Sq to keep launch <= 98,304 work-items.
    const auto chunks = rows_per_launch(Sq);
    for (int32_t s0 = 0; s0 < Sq; s0 += chunks) {
        const int32_t c_len = std::min(chunks, Sq - s0);
        for (int32_t s = 0; s < c_len; ++s) {
            const int32_t qi = s0 + s;
            for (int32_t h = 0; h < H; ++h) {
                const __hip_bfloat16* qh = Q + static_cast<size_t>(qi) * q_stride +
                                           static_cast<size_t>(h) * D;
                // scores[Sk]
                float max_score = -std::numeric_limits<float>::infinity();
                std::vector<float> scores(Sk);
                for (int32_t k = 0; k < Sk; ++k) {
                    const __hip_bfloat16* kh = K + static_cast<size_t>(k) * kv_stride +
                                               static_cast<size_t>(h) * D;
                    float s = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        s += bf16_to_f32(qh[d].bits) * bf16_to_f32(kh[d].bits);
                    }
                    s *= scale;
                    if (causal && k > qi) s = -std::numeric_limits<float>::infinity();
                    scores[k] = s;
                    max_score = std::max(max_score, s);
                }
                // online softmax (numerically stable)
                float sum = 0.0f;
                for (int32_t k = 0; k < Sk; ++k) {
                    scores[k] = std::exp(scores[k] - max_score);
                    sum += scores[k];
                }
                const float inv_sum = 1.0f / sum;
                // weighted sum over V
                __hip_bfloat16* oh = out + static_cast<size_t>(qi) * q_stride +
                                     static_cast<size_t>(h) * D;
                for (int32_t d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int32_t k = 0; k < Sk; ++k) {
                        const __hip_bfloat16* vh =
                            V + static_cast<size_t>(k) * kv_stride +
                              static_cast<size_t>(h) * D;
                        acc += scores[k] * inv_sum * bf16_to_f32(vh[d].bits);
                    }
                    oh[d] = f32_to_bf16(acc);  // single BF16 RNE cast
                }
            }
        }
    }
    return true;
}

}  // namespace xpu_xmx
