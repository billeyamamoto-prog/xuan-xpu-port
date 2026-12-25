// xpu_longctx_xpu.hpp — 長序列 context window / two-pass attention 加速 (Intel XPU, SYCL).
//
// Q-chunked flash attention + prefix KV 複用 (d_h_static_) + 時域滑動窗 + Spark 區塊級
// top-k 剪枝 + chunked FinalLayer，對應 xuan README 的 native ultra-long two-pass
// (Q-chunked long-seq attention S>96K、prefix-only d_h_static_、chunked FinalLayer;
// kMaxSparkBlocks 2048→65535; Spark topk=0.20) 與 src/models/h3/ chunked_attn
// (forward_body_chunked, attn_chunk_tokens, stage_k_bf16) 語義。
//
// 適用於 S=37,740 (544p) 與 S=149,184+ (1088p/124f) 級長序列 DiT attention。
//
// 原始碼，Apache-2.0，衍生自 xuan 長序列/兩-pass 設計。PROTOTYPE: 此環境無 DPC++/
// Arc B70，未在此編譯；在 B70 用 oneAPI DPC++ 2026.2 驗證 (BUILD.md)。
//
// 安全規則：kernel 僅讀 device pointer；權重/KV 單次透過 caller-staged device buffer
// 上傳；單 kernel launch ≤ 98,304 work-items (WG 數上鎖 384 @ 256 thread)；不改動
// 現有 dense/p10 路徑，此模組作為 use_longctx 開關下的替代 attention dispatcher。
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_longctx {

using namespace sycl;

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------

struct LongCtxConfig {
    int32_t D = 128;                 // head dimension
    int32_t block_q = 256;           // Q-chunk tokens (xuan: attn_chunk_tokens, 256-aligned)
    int32_t block_kv = 64;           // KV-block tokens
    int32_t max_chunks_per_wg = 8;   // 每 WG 循環的 Q-chunk 數 (tune on B70)
    float topk_ratio = 0.20f;        // Spark 區塊級 exact 比例 (0 = 純 dense flash)
    int32_t topk_min = 4;
    int32_t topk_cap = 64;
    int32_t sink_kv0 = 0;            // sink KV 範圍 [sink0, sink1) 永遠精確
    int32_t sink_kv1 = 4;
    bool diagonal = true;            // |kb - qb_diag| <= 1 永遠精確
    bool sliding_window = false;     // 時域滑動窗 (context window)
    // phase 19: the XMX fast path (and the scalar kernel's mask) use a causal
    // mask (keys with t > query row are skipped); the config struct was missing
    // this flag, so the XMX call referenced an undeclared cfg.causal once
    // XPU_USE_XMX_KERNELS was actually defined/set.
    bool causal = true;              // causal mask (tt > my_q skipped)
    int32_t window_frames = 16;      // 最近幾個 latent frame 參與注意
    bool prefix_reuse = true;        // 複用 static prefix KV (d_h_static_)
    bool chunked_final = true;       // chunked FinalLayer 投影
    bool output_bf16 = true;         // false -> _Float16 輸出
    float attn_scale = 0.0f;         // 0 -> 1/sqrt(D)
    bool use_xmx = false;            // XMX joint_matrix fast path (B70 only);
                                     // falls back to scalar Q-chunked SYCL when
                                     // false or when XMX is unavailable / fails
                                     // (prefix_reuse + sliding_window also force
                                     // scalar fallback)
};

// ---------------------------------------------------------------------------
// Prefix KV cache (d_h_static_): static context/keyframe K/V, per head, bf16
// ---------------------------------------------------------------------------

struct PrefixKVCache {
    const __hip_bfloat16* k = nullptr;   // [H, S_prefix, D]
    const __hip_bfloat16* v = nullptr;   // [H, S_prefix, D]
    int32_t s_prefix = 0;                // prefix token 長度
};

// ---------------------------------------------------------------------------
// 公開 API
// ---------------------------------------------------------------------------

// 單次 Q-chunked flash attention launch。
//
//   q,k,v : [S, H, D] bf16, row-major, device pointer
//   out   : [S, H, D] bf16 (或 _Float16 當 output_bf16=false), device pointer
//   prefix: static prefix KV (d_h_static_)，可為 nullptr
//
// 回傳 SYCL event；caller 自行 wait/sync。host pointer 只用來算 offset，kernel
// 內僅見 device pointer。per-launch work-items ≤ 98,304。
sycl::event launch_qchunked_flash_attn_xpu(
    queue& q,
    const __hip_bfloat16* q_bf16, int64_t q_stride,
    const __hip_bfloat16* k_bf16, int64_t k_stride,
    const __hip_bfloat16* v_bf16, int64_t v_stride,
    void* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale,
    const LongCtxConfig& cfg,
    const PrefixKVCache* prefix = nullptr);

// 建立 / 刷新 prefix KV cache (每 sampling step 呼叫一次；條件不變時複用)。
// prefix_src [H, S_prefix, D] bf16 device -> 複製到 caller 提供的 device buffer
// (buffer 由 caller 管理，這裡只記錄指標)。
sycl::event build_prefix_kv_cache(
    queue& q,
    const __hip_bfloat16* k_src, int64_t k_stride,
    const __hip_bfloat16* v_src, int64_t v_stride,
    __hip_bfloat16* k_dst, __hip_bfloat16* v_dst,
    int32_t H, int32_t D, int32_t s_prefix);

// 最糟設備 bytes（KV cache + prefix + 殘差緩衝，不含 S×S attention matrix)。
size_t longctx_workspace_bytes(int32_t S, int32_t H, int32_t D,
                               const LongCtxConfig& cfg,
                               int32_t s_prefix = 0);

// ---------------------------------------------------------------------------
// 兩-pass 調度輔助 (純 host，無 GPU)：給出 (S, steps, dense_steps) 後，回傳
// 每個 step 應使用 dense 還是 spark，以及該 step 的 spark_topk，對照 xuan
// H3SampleConfig (dense 前 k 步 dense，其餘 spark)。
// ---------------------------------------------------------------------------

struct StepPlan {
    int32_t step = 0;
    bool use_spark = false;
    float spark_topk = 0.20f;
};

std::vector<StepPlan> make_longctx_step_plan(int32_t steps, int32_t dense_steps,
                                             float spark_topk);

// 兩-pass stage 建議 (mirror xuan Stage A→B1→C→B2→D)：
//   pass1: 544p, S1, steps1, dense_steps1
//   pass2: 1088p, S2, steps2=4 (Turbo LoRA), audio locked (bit-exact 與 pass1 相同)
struct TwoPassPlan {
    int32_t pass1_steps = 16;
    int32_t pass1_dense_steps = 4;
    float pass1_spark_topk = 0.20f;
    int32_t pass2_steps = 4;
    int32_t pass2_dense_steps = 1;
    float pass2_spark_topk = 0.20f;
    bool lock_audio = true;
};

TwoPassPlan make_twopass_plan(int32_t steps1, int32_t steps2 = 4);

}  // namespace xpu_longctx
