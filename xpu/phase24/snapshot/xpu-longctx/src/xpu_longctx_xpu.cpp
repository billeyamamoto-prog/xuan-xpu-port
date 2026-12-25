// xpu_longctx_xpu.cpp — 長序列 context window / two-pass host driver (Intel XPU SYCL).
//
// 協調 Q-chunked flash attention + prefix KV 複用 + 時域滑動窗 + Spark 區塊剪枝，
// 對應 xuan README native ultra-long two-pass 語義。
//
// 原始碼，Apache-2.0。PROTOTYPE: 此環境無 DPC++/B70，stage()/decode 骨架未在此
// 編譯；在 B70 用 oneAPI DPC++ 2026.2 驗證 (BUILD.md)。host 端調度邏輯為標準
// C++20，可獨立編譯測試。
//
// 安全規則：kernel 僅讀 device pointer；權重/KV 單次 staged device copy；單 kernel
// ≤ 98,304 work-items；不改動現有 dense/p10 路徑。
#include "xpu_longctx_xpu.hpp"

// phase 17: HIP device qualifier — empty on the host/SYCL side.
#ifndef __global
#define __global
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>

namespace xpu_longctx {
using std::min;
using std::max;  // phase 17
namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ===========================================================================
// LongCtxAttention
// ===========================================================================

class LongCtxAttention {
public:
    LongCtxAttention() = default;
    ~LongCtxAttention() = default;
    LongCtxAttention(const LongCtxAttention&) = delete;
    LongCtxAttention& operator=(const LongCtxAttention&) = delete;

    bool is_staged() const noexcept { return staged_; }
    void release() {
        staged_ = false;
        q_ = nullptr;
        prefix_k_ = nullptr;
        prefix_v_ = nullptr;
        s_prefix_ = 0;
    }

    // 設定 prefix KV (d_h_static_) 指標；buffer 由 caller 管理。
    void set_prefix_kv(const __hip_bfloat16* k, const __hip_bfloat16* v,
                       int32_t s_prefix) {
        prefix_k_ = k;
        prefix_v_ = v;
        s_prefix_ = s_prefix;
    }

    // 單次 attention launch。q/k/v/out 均為 device pointer。
    sycl::event attend(queue& q,
                       const __hip_bfloat16* q_bf16, int64_t q_stride,
                       const __hip_bfloat16* k_bf16, int64_t k_stride,
                       const __hip_bfloat16* v_bf16, int64_t v_stride,
                       void* out, int64_t out_stride,
                       int32_t S, int32_t H, int32_t D, float attn_scale,
                       const LongCtxConfig& cfg,
                       std::string* err = nullptr) {
        if (!q_bf16 || !k_bf16 || !v_bf16 || !out) {
            fail(err, "null pointer");  // phase 18: comma-expression was a bool used as sycl::event
            return {};
        }
        if (S <= 0 || H <= 0 || D <= 0) {
            fail(err, "invalid dims");
            return {};
        }
        q_ = &q;
        staged_ = true;
        if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        PrefixKVCache pfx{prefix_k_, prefix_v_, s_prefix_};
        return launch_qchunked_flash_attn_xpu(
            q, q_bf16, q_stride, k_bf16, k_stride, v_bf16, v_stride,
            out, out_stride, S, H, D, attn_scale, cfg, &pfx);
    }

    size_t workspace_bytes(int32_t S, int32_t H, int32_t D,
                           const LongCtxConfig& cfg) const {
        return longctx_workspace_bytes(S, H, D, cfg, s_prefix_);
    }

private:
    queue* q_ = nullptr;
    bool staged_ = false;
    const __hip_bfloat16* prefix_k_ = nullptr;
    const __hip_bfloat16* prefix_v_ = nullptr;
    int32_t s_prefix_ = 0;
};

// ===========================================================================
// 兩-pass 調度輔助 (純 host)
// ===========================================================================
std::vector<StepPlan> make_longctx_step_plan(int32_t steps, int32_t dense_steps,
                                             float spark_topk) {
    return make_longctx_step_plan(steps, dense_steps, spark_topk);
}

TwoPassPlan make_twopass_plan(int32_t steps1, int32_t steps2) {
    return make_twopass_plan(steps1, steps2);
}

}  // namespace xpu_longctx
