// sycl_kernels.cpp — Cross-attention / grounding SYCL kernel bodies.
//
// Cross-attention with online softmax, KV cache store, residual add.
// Scalar correctness-first; on B70 replace QK/attention inner loops with
// XMX joint_matrix or oneDNN matmul.
//
// Original code, Apache-2.0, derivative of xuan's attention design and public
// ComfyUI attention semantics.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled.
// Safety rules: device pointers only; single kernel <= 98,304 work-items.
#include "sycl_kernels.hpp"

#include <cmath>
#include <limits>

namespace xpu_cross_attn_grounding {
namespace kernels {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

using namespace sycl;

namespace {
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
}  // namespace

// ===========================================================================
// Cross-attention (online softmax, two-pass)
// ===========================================================================
void launch_cross_attention(queue& q,
    const float* q_ptr, const float* k, const float* v,
    float* out,
    int32_t S, int32_t S_ref, int32_t D,
    int32_t num_heads, int32_t head_dim,
    float attn_scale, std::string* err) {
    if (!q_ptr || !k || !v || !out) {
        fail(err, "launch_cross_attention: null pointer");
        return;
    }
    if (S <= 0 || S_ref <= 0 || D <= 0 || num_heads <= 0 || head_dim <= 0) {
        fail(err, "launch_cross_attention: invalid dims");
        return;
    }
    if (attn_scale == 0.0f) {
        attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    }

    // One job per (s, head): loop over S_ref keys in both passes.
    const int64_t jobs = static_cast<int64_t>(S) * num_heads;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(g / num_heads);
        const int32_t h = static_cast<int32_t>(g - s * num_heads);

        const float* q_row = q_ptr + static_cast<size_t>(s) * num_heads * head_dim +
                             static_cast<size_t>(h) * head_dim;
        float* out_row = out + static_cast<size_t>(s) * num_heads * head_dim +
                         static_cast<size_t>(h) * head_dim;

        // Pass 1: online softmax statistics (m, d)
        float m = kNegInf;
        float d = 0.0f;
        for (int32_t s_ref = 0; s_ref < S_ref; ++s_ref) {
            const float* k_row = k + static_cast<size_t>(s_ref) * num_heads * head_dim +
                                 static_cast<size_t>(h) * head_dim;
            float qk = 0.0f;
            for (int32_t dd = 0; dd < head_dim; ++dd) {
                qk += q_row[dd] * k_row[dd];
            }
            qk *= attn_scale;
            float m_new = fmaxf(m, qk);
            d = d * expf(m - m_new) + expf(qk - m_new);
            m = m_new;
        }
        float d_inv = (d > 0.0f) ? (1.0f / d) : 0.0f;

        // Pass 2: weighted sum of V
        for (int32_t dd = 0; dd < head_dim; ++dd) {
            float acc = 0.0f;
            for (int32_t s_ref = 0; s_ref < S_ref; ++s_ref) {
                const float* k_row = k + static_cast<size_t>(s_ref) * num_heads * head_dim +
                                     static_cast<size_t>(h) * head_dim;
                const float* v_row = v + static_cast<size_t>(s_ref) * num_heads * head_dim +
                                     static_cast<size_t>(h) * head_dim;
                float qk = 0.0f;
                for (int32_t d2 = 0; d2 < head_dim; ++d2) {
                    qk += q_row[d2] * k_row[d2];
                }
                qk *= attn_scale;
                float w = expf(qk - m) * d_inv;
                acc += w * v_row[dd];
            }
            out_row[dd] = acc;
        }
    });
}

// ===========================================================================
// KV cache store
// ===========================================================================
void launch_kv_cache_store(queue& q,
    const float* k, const float* v,
    float* out_k, float* out_v,
    int64_t numel, std::string* err) {
    if (!k || !v || !out_k || !out_v) {
        fail(err, "launch_kv_cache_store: null pointer");
        return;
    }
    if (numel <= 0) return;

    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        out_k[g] = k[g];
        out_v[g] = v[g];
    });
}

// ===========================================================================
// Residual add: out += alpha * delta
// ===========================================================================
void launch_residual_add(queue& q,
    float* out, const float* delta, float alpha,
    int64_t numel, std::string* err) {
    if (!out || !delta) {
        fail(err, "launch_residual_add: null pointer");
        return;
    }
    if (numel <= 0) return;

    for_each_1d(q, numel, [=](int64_t g, int64_t /*total*/) {
        out[g] += alpha * delta[g];
    });
}


}  // namespace kernels
}  // namespace xpu_cross_attn_grounding
