// cross_attn_grounding_xpu.cpp — Cross-attention / grounding host driver.
//
// Cross-attention (CR): Q from DiT hidden, K/V from reference latent (VAE encode
// output), output added to DiT hidden via residual. Optional KV sharing with
// DiT self-attention. Mirrors xuan's grounding / cross-attention design
// (Apache-2.0, src/models/h3/ cross-attention patterns).
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. configure()/plan_device_bytes() are standard C++20 and compile
// standalone; SYCL device bodies in src/sycl_kernels.cpp are stubs for B70.
//
// Port rules: kernels see device pointers only; Q/K/V pointers borrowed from
// TE/VAE encode outputs (no weight staging needed for pure cross-attn);
// single kernel <= 98,304 work-items; no weight overcommit; existing xpu/
// paths untouched.
#include "cross_attn_grounding_xpu.hpp"
#include "sycl_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace xpu_cross_attn_grounding {
namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align_up_sz(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

}  // namespace

// ===========================================================================
// CrossAttnGroundingXpu::configure
// ===========================================================================
bool CrossAttnGroundingXpu::configure(const CrossAttnConfig& cfg, std::string* err) {
    if (cfg.hidden_size <= 0 || cfg.ref_hidden_size <= 0 ||
        cfg.num_heads <= 0 || cfg.head_dim <= 0) {
        return fail(err, "CrossAttnGroundingXpu: invalid config dims");
    }
    if (cfg.hidden_size % cfg.num_heads != 0) {
        return fail(err, "CrossAttnGroundingXpu: hidden_size not divisible by num_heads");
    }
    if (cfg.head_dim * cfg.num_heads != cfg.hidden_size) {
        return fail(err, "CrossAttnGroundingXpu: num_heads * head_dim != hidden_size");
    }
    cfg_ = cfg;
    configured_ = true;
    staged_ = false;
    kv_cached_ = false;
    q_ = nullptr;
    qk_scratch_dev_ = nullptr;
    out_dev_ = nullptr;
    cached_k_dev_ = nullptr;
    cached_v_dev_ = nullptr;
    qk_scratch_bytes_ = 0;
    out_bytes_ = 0;
    cached_kv_bytes_ = 0;
    return true;
}

// ===========================================================================
// CrossAttnGroundingXpu::plan_device_bytes
// ===========================================================================
size_t CrossAttnGroundingXpu::plan_device_bytes(int32_t S, int32_t S_ref) const {
    if (!configured_) return 0;
    const CrossAttnConfig& c = cfg_;
    // phase 19: plan_device_bytes()/stage() use ONE layout convention: the
    // caller passes the seq lengths it will actually stage (stage() clamps to
    // max_seq_len / max_ref_len and sizes the buffer for the configured maxima).
    // Keep the member scratch-size fields in sync with the plan so stage() no
    // longer depends on a previous plan_device_bytes() call (the old code mixed
    // plan(S, S_ref) sizes with stage()'s plan(max_seq_len, max_ref_len) and
    // incremented cached_kv_bytes_ without resetting -> wrong offsets/need).
    const int32_t s_len = (S > 0) ? std::min(S, c.max_seq_len) : c.max_seq_len;
    const int32_t s_ref_len = (S_ref > 0) ? std::min(S_ref, c.max_ref_len) : c.max_ref_len;
    // Cross-attention output: [S, hidden] FP32, 256-byte aligned slice.
    out_bytes_ = static_cast<size_t>(s_len) * c.hidden_size * sizeof(float);
    // Cached K and V: [S_ref, ref_hidden] FP32 each.
    cached_kv_bytes_ = 2 * static_cast<size_t>(s_ref_len) * c.ref_hidden_size * sizeof(float);
    // QK scratch not needed (two-pass online softmax recomputes QK).
    qk_scratch_bytes_ = 0;
    return align_up_sz(out_bytes_, 256) + align_up_sz(cached_kv_bytes_ / 2, 256) * 2;
}

// ===========================================================================
// CrossAttnGroundingXpu::stage
// ===========================================================================
bool CrossAttnGroundingXpu::stage(queue& q, void* device_buffer, size_t device_bytes,
                                  std::string* err) {
    if (!configured_) return fail(err, "CrossAttnGroundingXpu: not configured");
    if (!device_buffer) return fail(err, "CrossAttnGroundingXpu: null device_buffer");
    // phase 19: the sub-allocation is sized for the seq lengths of the last
    // plan_device_bytes(S, S_ref) call (or, if the caller never planned for a
    // concrete shape, the configured maxima).  The old code always re-planned
    // for (max_seq_len, max_ref_len) inside stage(), so a caller that staged a
    // buffer planned for (S=16, S_ref=8) was rejected with "device buffer too
    // small" even though cross_attend(S=16, S_ref=8) only touches that range.
    // The sizes member fields already hold are the last plan's sizes (clamped
    // to the configured maxima), so stage() reuses them and only re-plans if
    // no plan was made yet.
    if (out_bytes_ == 0 && cached_kv_bytes_ == 0) {
        (void)plan_device_bytes(cfg_.max_seq_len, cfg_.max_ref_len);
    }
    const size_t out_slice = align_up_sz(out_bytes_, 256);
    const size_t kv_slice = align_up_sz(cached_kv_bytes_ / 2, 256);
    const size_t need = out_slice + kv_slice * 2;
    if (device_bytes < need) {
        return fail(err, "CrossAttnGroundingXpu: device buffer too small: need " +
                         std::to_string(need) + " bytes, have " +
                         std::to_string(device_bytes));
    }
    q_ = &q;
    uint8_t* base = static_cast<uint8_t*>(device_buffer);
    size_t offset = 0;
    // Output buffer: [S_max, hidden], 256-byte aligned slice
    out_dev_ = reinterpret_cast<float*>(base + offset);
    offset += out_slice;
    // Cached K: [S_ref_max, ref_hidden]
    cached_k_dev_ = reinterpret_cast<float*>(base + offset);
    offset += kv_slice;
    // Cached V: [S_ref_max, ref_hidden]
    cached_v_dev_ = reinterpret_cast<float*>(base + offset);
    offset += kv_slice;
    staged_ = true;
    return true;
}

void CrossAttnGroundingXpu::release() {
    staged_ = false;
    kv_cached_ = false;
    q_ = nullptr;
    qk_scratch_dev_ = nullptr;
    out_dev_ = nullptr;
    cached_k_dev_ = nullptr;
    cached_v_dev_ = nullptr;
}

// ===========================================================================
// CrossAttnGroundingXpu::cross_attend
// ===========================================================================
bool CrossAttnGroundingXpu::cross_attend(const float* q_dev, const float* k_dev,
                                         const float* v_dev, float* out_dev,
                                         int32_t S, int32_t S_ref,
                                         std::string* err) {
    if (!staged_) return fail(err, "CrossAttnGroundingXpu: not staged");
    if (!q_dev || !k_dev || !v_dev || !out_dev) {
        return fail(err, "CrossAttnGroundingXpu: null pointer");
    }
    if (S <= 0 || S_ref <= 0) return fail(err, "CrossAttnGroundingXpu: invalid dims");
    if (S > cfg_.max_seq_len || S_ref > cfg_.max_ref_len) {
        return fail(err, "CrossAttnGroundingXpu: S or S_ref exceeds max configured");
    }
    queue& q = *q_;

    // Use provided out_dev or internal buffer
    float* out = out_dev;
    if (out == nullptr) out = out_dev_;

    // Launch cross-attention kernel (one job per (s, head)).
    const float attn_scale = (cfg_.attn_scale == 0.0f)
        ? (1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)))
        : cfg_.attn_scale;
    kernels::launch_cross_attention(q, q_dev, k_dev, v_dev, out,
                                    S, S_ref, cfg_.hidden_size,
                                    cfg_.num_heads, cfg_.head_dim,
                                    attn_scale, err);
    if (err && !err->empty()) return false;
    return true;
}

// ===========================================================================
// CrossAttnGroundingXpu::cache_kv_for_self_attn
// ===========================================================================
bool CrossAttnGroundingXpu::cache_kv_for_self_attn(const float* k_dev,
                                                  const float* v_dev,
                                                  int32_t S_ref,
                                                  float** out_k_dev,
                                                  float** out_v_dev,
                                                  std::string* err) {
    if (!staged_) return fail(err, "CrossAttnGroundingXpu: not staged");
    if (!k_dev || !v_dev || !out_k_dev || !out_v_dev) {
        return fail(err, "CrossAttnGroundingXpu: null pointer");
    }
    if (S_ref <= 0 || S_ref > cfg_.max_ref_len) {
        return fail(err, "CrossAttnGroundingXpu: invalid S_ref");
    }
    if (!cfg_.share_kv_with_self_attn) {
        return fail(err, "CrossAttnGroundingXpu: share_kv_with_self_attn is false");
    }
    queue& q = *q_;

    const int64_t numel = static_cast<int64_t>(S_ref) * cfg_.ref_hidden_size;
    kernels::launch_kv_cache_store(q, k_dev, v_dev,
                                   cached_k_dev_, cached_v_dev_,
                                   numel, err);
    if (err && !err->empty()) return false;

    *out_k_dev = cached_k_dev_;
    *out_v_dev = cached_v_dev_;
    kv_cached_ = true;
    return true;
}

}  // namespace xpu_cross_attn_grounding
