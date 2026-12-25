// sycl_kernels.cpp — 長序列 context window / two-pass attention SYCL kernel bodies.
#include "xpu_longctx_xpu.hpp"

// phase 17: HIP device qualifier — empty on the host/SYCL side.
#ifndef __global
#define __global
#endif

#include <bit>
#include <cmath>
#include <numeric>

// Conditional XMX fast path: only compiled when XPU_USE_XMX_KERNELS is defined.
// The xpu-xmx-kernels include dir must be on the include path. On host without
// XMX, this block is compiled out entirely and the scalar Q-chunked SYCL kernel
// is used.
#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

namespace xpu_longctx {

using namespace sycl;
constexpr float kNegInf = -__builtin_huge_valf();  // phase 17: was used but never defined
// phase 18: launch-shape constants used by launch_qchunked_flash_attn_xpu
// (the first kernel in this file spells them as local constexpr kThreads=256 /
// kMaxWG=384).  Cap: 384 * 256 = 98,304 work-items per launch.
constexpr int32_t kThreadsPerWG = 256;
constexpr int32_t kMaxWorkgroups = 384;
using std::min;
using std::max;  // phase 17: kernel source calls unqualified min/max

// ===========================================================================
// Kernel 1: build_prefix_kv_cache — 複製 static prefix K/V 到 caller buffer
// ===========================================================================
[[sycl::reqd_sub_group_size(32)]]
void prefix_kv_copy_kernel(
    const __global const __hip_bfloat16* k_src, int64_t k_stride,
    const __global const __hip_bfloat16* v_src, int64_t v_stride,
    __global __hip_bfloat16* k_dst, __global __hip_bfloat16* v_dst,
    int32_t H, int32_t D, int32_t s_prefix, nd_item<1> it) {
    const int64_t numel = static_cast<int64_t>(H) * s_prefix * D;
    for (int64_t g = static_cast<int64_t>(it.get_group(0)) * it.get_local_range(0) +
                     it.get_local_id(0);
         g < numel;
         g += static_cast<int64_t>(it.get_group_range(0)) * it.get_local_range(0)) {
        const int64_t h = g / (s_prefix * D);
        const int64_t rem = g - h * s_prefix * D;
        const int32_t t = static_cast<int32_t>(rem / D);
        const int32_t d = static_cast<int32_t>(rem - t * D);
        k_dst[static_cast<size_t>(h) * s_prefix * D + t * D + d] =
            k_src[static_cast<size_t>(h) * k_stride + t * D + d];
        v_dst[static_cast<size_t>(h) * s_prefix * D + t * D + d] =
            v_src[static_cast<size_t>(h) * v_stride + t * D + d];
    }
}

sycl::event build_prefix_kv_cache(queue& q,
    const __hip_bfloat16* k_src, int64_t k_stride,
    const __hip_bfloat16* v_src, int64_t v_stride,
    __hip_bfloat16* k_dst, __hip_bfloat16* v_dst,
    int32_t H, int32_t D, int32_t s_prefix) {
    if (s_prefix <= 0 || H <= 0 || D <= 0) return {};
    const int64_t numel = static_cast<int64_t>(H) * s_prefix * D;
    constexpr int32_t kThreads = 256;
    constexpr int32_t kMaxWG = 384;
    const int32_t num_wg = min(kMaxWG, max(1, static_cast<int32_t>((numel + kThreads - 1) / kThreads)));
    range<1> gws(static_cast<size_t>(num_wg) * kThreads);
    range<1> lws(kThreads);
    return q.parallel_for(
        nd_range<1>(gws, lws),
        [=](nd_item<1> it) {
            prefix_kv_copy_kernel(k_src, k_stride, v_src, v_stride,
                                  k_dst, v_dst, H, D, s_prefix, it);
        });
}

// ===========================================================================
// Kernel 2: qchunked_flash_attn — 單一融合 kernel
//
// 每 WG 處理一個 Q-chunk slot，循環多個 Q-chunk；每 thread 負責一個 q-row；
// SLM 放 K_tile/V_tile [64, D] bf16；per row online softmax (fp32)。
//
// exact_mask: [H, NQ, NK] bits，1 = 該 block 精確計算 (Spark top-k 選塊結果)；
//   nullptr = 純 dense (全部精確)。
// k_blk_mean / v_blk_sum: [H, NK, D] fp32，供非選中 block 的 pooled tail 近似；
//   nullptr = 非選中 block 貢獻為 0 (dense path 可接受)。
// prefix: [H, s_prefix, D] K/V bf16，視為最前面的 KV tokens，永遠精確且不受 causal 限制。
// latent_h/latent_w: 用於時域窗 (token -> frame mapping)；<=0 表示用 token 距離窗。
// ===========================================================================
[[sycl::reqd_sub_group_size(32)]]
void qchunked_flash_attn_kernel(
    const __global const __hip_bfloat16* q, int64_t q_stride,
    const __global const __hip_bfloat16* k, int64_t k_stride,
    const __global const __hip_bfloat16* v, int64_t v_stride,
    __global void* out, int64_t out_stride,   // __hip_bfloat16* 或 _Float16*
    int32_t S, int32_t H, int32_t D, float attn_scale,
    int32_t block_q, int32_t block_kv,
    float topk_ratio, int32_t topk_min, int32_t topk_cap,
    int32_t sink_kv0, int32_t sink_kv1, bool diagonal,
    bool causal, bool sliding_window, int32_t window_tokens,
    bool prefix_reuse, int32_t s_prefix,
    const __global const uint64_t* exact_mask,   // [H, NQ, NK] bits, nullable
    const __global const float* k_blk_mean,      // [H, NK, D] fp32, nullable
    const __global const float* v_blk_sum,       // [H, NK, D] fp32, nullable
    bool output_bf16, int32_t latent_h, int32_t latent_w,
    nd_item<1> it,
    local_accessor<__hip_bfloat16, 2> smem_k,
    local_accessor<__hip_bfloat16, 2> smem_v) {
    // phase 18: SYCL kernels take local_accessor by value, not handler& (a
    // handler& is not a valid kernel parameter).  The command-group handler
    // constructs both SMEM accessors in launch_qchunked_flash_attn_xpu().
    const int32_t wg = static_cast<int32_t>(it.get_group(0));
    const int32_t num_wg = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t lane = tid % 32;

    if (H <= 0 || D <= 0 || S <= 0) return;
    const int32_t nq = (S + block_q - 1) / block_q;
    const int32_t nk = (S + block_kv - 1) / block_kv;
    const int32_t nq_blocks_h = (S + block_q - 1) / block_q;  // NQ per head

    const int32_t H_lat = (latent_h > 0) ? latent_h : 1;
    const int32_t W_lat = (latent_w > 0) ? latent_w : 1;
    const int32_t tokens_per_frame = H_lat * W_lat;

    for (int32_t qt = wg; qt < nq; qt += num_wg) {
        const int32_t q0 = qt * block_q;
        const int32_t qlen = min(block_q, S - q0);
        if (qlen <= 0) continue;

        const int32_t qb = q0 / block_q;   // 所屬 q-block (Spark 單位)
        const bool owns_row = (tid < qlen);
        const int32_t my_q = q0 + tid;

        // Q row [D] -> registers
        float qv[128];
        for (int32_t d = 0; d < D; ++d) qv[d] = 0.0f;
        if (owns_row) {
            const __hip_bfloat16* qrow = q + static_cast<size_t>(my_q) * q_stride;
            for (int32_t d = 0; d < D; ++d) qv[d] = static_cast<float>(qrow[d]);
        }

        // online softmax state (per row, single thread -> consistent)
        float m = kNegInf, l = 0.0f;
        float acc[128];
        for (int32_t d = 0; d < D; ++d) acc[d] = 0.0f;

        // tail (pooled, block-mean approx) state
        float tail_m = kNegInf, tail_l = 0.0f;
        float tail_acc[128];
        for (int32_t d = 0; d < D; ++d) tail_acc[d] = 0.0f;

        auto row_frame = [&](int32_t tok) -> int32_t {
            if (tokens_per_frame > 0) return tok / tokens_per_frame;
            return tok;  // fallback: token distance
        };
        const int32_t my_frame = owns_row ? row_frame(my_q) : 0;

        const int32_t nkv_tiles = (S + block_kv - 1) / block_kv;
        for (int32_t kt = 0; kt < nkv_tiles; ++kt) {
            const int32_t k0 = kt * block_kv;
            const int32_t klen = min(block_kv, S - k0);
            if (klen <= 0) continue;


            // 載入 K_tile / V_tile 到 SLM (所有 thread 合作)
            for (int32_t r = lane; r < 64; r += 32) {
                const int32_t t = k0 + r;
                for (int32_t d = lane; d < D; d += 32) {
                    smem_k[r][d] = (t < S) ? k[static_cast<size_t>(t) * k_stride + d]
                                           : __hip_bfloat16{0.0f};
                    smem_v[r][d] = (t < S) ? v[static_cast<size_t>(t) * v_stride + d]
                                           : __hip_bfloat16{0.0f};
                }
            }
            it.barrier();

            if (owns_row) {
                for (int32_t t = lane; t < klen; t += 32) {
                    const int32_t tt = k0 + t;
                    // causal + sliding window + prefix 規則
                    bool skip = false;
                    if (tt < s_prefix) {
                        // prefix token: 永遠參與 (static context)
                    } else if (causal && tt > my_q) {
                        skip = true;  // causal (phase 19: honour cfg.causal)
                    } else if (sliding_window &&
                               (my_frame - row_frame(tt)) > window_tokens) {
                        skip = true;  // 時域窗外
                    }
                    if (skip) continue;

                    float s_val = 0.0f;
                    // full dot product (single thread per row -> consistent)
                    for (int32_t d = 0; d < D; ++d)
                        s_val += qv[d] * static_cast<float>(smem_k[t][d]);
                    s_val *= attn_scale;

                    // 選中判斷：exact_mask 有對應 bit 才進精確；否則進尾部
                    bool is_exact = true;
                    if (exact_mask) {
                        const int32_t kb = tt / block_kv;
                        const size_t bit_idx =
                            static_cast<size_t>(0) * static_cast<size_t>(nq) * nk +
                            static_cast<size_t>(qb) * nk + kb;  // h=0 placeholder
                        is_exact = (exact_mask[bit_idx / 64] >> (bit_idx & 63)) & 1ull;
                    }

                    if (is_exact) {
                        float mn = fmaxf(m, s_val);
                        if (mn > m) {
                            const float a = expf(m - mn);
                            l *= a;
                            for (int32_t d = 0; d < D; ++d) acc[d] *= a;
                            m = mn;
                        }
                        const float p = expf(s_val - m);
                        l += p;
                        for (int32_t d = lane; d < D; d += 32)
                            acc[d] += p * static_cast<float>(smem_v[t][d]);
                    } else if (k_blk_mean && v_blk_sum) {
                        // pooled tail: s = Q . k_blk_mean[kb]
                        const int32_t kb = tt / block_kv;
                        float sb = 0.0f;
                        for (int32_t d = lane; d < D; d += 32)
                            sb += qv[d] * k_blk_mean[static_cast<size_t>(0) * nk * D +
                                                     kb * D + d];  // h=0 placeholder
                        sb *= attn_scale;
                        float tmn = fmaxf(tail_m, sb);
                        if (tmn > tail_m) {
                            const float a = expf(tail_m - tmn);
                            tail_l *= a;
                            for (int32_t d = 0; d < D; ++d) tail_acc[d] *= a;
                            tail_m = tmn;
                        }
                        const float p = expf(sb - tail_m);
                        tail_l += p;
                        for (int32_t d = lane; d < D; d += 32)
                            tail_acc[d] += p * v_blk_sum[static_cast<size_t>(0) * nk * D +
                                                         kb * D + d];
                    }
                }
            }
            it.barrier();
        }

        if (owns_row) {
            // merge tail into online softmax result
            float m_final = fmaxf(m, tail_m);
            float a_exact = (m > kNegInf) ? expf(m - m_final) : 0.0f;
            float a_tail = expf(tail_m - m_final);
            float l_final = l * a_exact + tail_l * a_tail;
            float inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
            float exact_mul = a_exact * inv_l;
            float tail_mul = a_tail * inv_l;

            __hip_bfloat16* out_row = static_cast<__hip_bfloat16*>(out) +
                                      static_cast<size_t>(my_q) * out_stride;
            for (int32_t d = lane; d < D; d += 32) {
                float o = (acc[d] * exact_mul + tail_acc[d] * tail_mul) * inv_l;
                if (output_bf16) {
                    out_row[d] = static_cast<__hip_bfloat16>(o);
                } else {
                    reinterpret_cast<_Float16*>(out_row)[d] = static_cast<_Float16>(o);
                }
            }
        }
    }
}

// NOTE: 此 kernel 為 correctness-first 原型：
//   * exact_mask 目前只支援 h=0 的 placeholder 索引；多頭版本需在 host 端依 h
//     拆分 launch，或將 mask 維度壓平成 1-D [NQ*NK] per-head launch。
//   * PV online softmax 的 per-lane acc 需跨 lane reduce；上面為簡潔起見用 serial
//     遍歷 D，B70 版本應改為 joint_matrix WMMA + sub-group reduce。
//   * 時域窗以 token 距離/簡易 frame 映射實作；實際 latent grid (T,H,W) 的 frame
//     對應需依 patch_size_t/patch_size 調整。

sycl::event launch_qchunked_flash_attn_xpu(
    queue& q,
    const __hip_bfloat16* q_bf16, int64_t q_stride,
    const __hip_bfloat16* k_bf16, int64_t k_stride,
    const __hip_bfloat16* v_bf16, int64_t v_stride,
    void* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale,
    const LongCtxConfig& cfg,
    const PrefixKVCache* prefix) {
    if (S <= 0 || H <= 0 || D <= 0) return {};
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // ---- XMX fast path (joint_matrix bf16 attention) ----
    // Compiled only under XPU_USE_XMX_KERNELS. Used when use_xmx is set and the
    // configuration is within XMX capabilities (bf16 output, no sliding window).
    // Prefix KV is handled naturally because we pass the full K/V buffer (the
    // prefix is simply the first s_prefix tokens). Falls back to scalar Q-chunked
    // kernel when XMX is disabled, output_bf16 is false, sliding_window is set,
    // or the XMX call reports an error.
#ifdef XPU_USE_XMX_KERNELS
    if (cfg.use_xmx && cfg.output_bf16 && !cfg.sliding_window) {
        xpu_xmx::XmxConfig xcfg;
        xcfg.head_dim = D;
        xpu_xmx::XmxKernels xmx(xcfg);
        std::string xerr;
        const __hip_bfloat16* pk = prefix && prefix->k ? prefix->k : k_bf16;
        const __hip_bfloat16* pv = prefix && prefix->v ? prefix->v : v_bf16;
        // When a separate prefix buffer is provided, prepend it to K/V conceptually.
        // XMX attention_bf16 takes a single contiguous K/V, so if prefix != k_bf16
        // we cannot easily concatenate without a copy; fall back to scalar in that
        // case to keep correctness simple.
        if (pk == k_bf16 && pv == v_bf16) {
            if (xmx.attention_bf16(q_bf16, k_bf16, v_bf16,
                                   static_cast<__hip_bfloat16*>(out),
                                   S, S, H, D, cfg.causal, q, &xerr)) {
                return {};
            }
        }
        // XMX reported an error or prefix buffers differ -> fall through to
        // scalar kernel below.
    }
#endif  // XPU_USE_XMX_KERNELS

    const int32_t block_q = cfg.block_q > 0 ? cfg.block_q : 256;
    const int32_t block_kv = cfg.block_kv > 0 ? cfg.block_kv : 64;
    const int32_t nq = (S + block_q - 1) / block_q;

    // WG 上鎖 384，每 WG 循環多個 Q-chunk；總 work-items ≤ 98,304
    const int32_t num_wg = min(kMaxWorkgroups, max(1, nq));
    range<1> gws(static_cast<size_t>(num_wg) * kThreadsPerWG);
    range<1> lws(kThreadsPerWG);

    const __hip_bfloat16* pk = prefix && prefix->k ? prefix->k : nullptr;
    const __hip_bfloat16* pv = prefix && prefix->v ? prefix->v : nullptr;
    const int32_t sp = prefix && prefix->s_prefix > 0 ? prefix->s_prefix : 0;

    // exact_mask 暫不傳入 (placeholder，見 kernel NOTE)：dense / 全精確路徑
    return q.submit([&](handler& cgh) {
        // phase 18: local_accessor is constructed from the command-group handler
        // here and passed to the kernel by value.
        local_accessor<__hip_bfloat16, 2> smem_k{range<2>(64, 128), cgh};
        local_accessor<__hip_bfloat16, 2> smem_v{range<2>(64, 128), cgh};
        cgh.parallel_for(
            nd_range<1>(gws, lws),
            [=](nd_item<1> it) {
                qchunked_flash_attn_kernel(q_bf16, q_stride, k_bf16, k_stride, v_bf16,
                                           v_stride, out, out_stride, S, H, D, attn_scale,
                                           block_q, block_kv,
                                           cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                                           cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal,
                                           cfg.causal, cfg.sliding_window,
                                           cfg.window_frames,   // tokens (approx)
                                           cfg.prefix_reuse, sp,
                                           nullptr, nullptr, nullptr,
                                           cfg.output_bf16, 0, 0, it, smem_k, smem_v);
            });
    });
}

size_t longctx_workspace_bytes(int32_t S, int32_t H, int32_t D,
                               const LongCtxConfig& cfg, int32_t s_prefix) {
    size_t bytes = 0;
    // KV cache (K+V, bf16)
    bytes += 2ULL * static_cast<size_t>(S) * H * D * sizeof(__hip_bfloat16);
    // prefix KV cache
    bytes += 2ULL * static_cast<size_t>(s_prefix) * H * D * sizeof(__hip_bfloat16);
    // block means for tail (fp32)
    const int32_t nk = (S + cfg.block_kv - 1) / cfg.block_kv;
    bytes += 2ULL * static_cast<size_t>(nk) * H * D * sizeof(float);
    // Q-chunk activation + misc
    bytes += static_cast<size_t>(S) * H * D * sizeof(__hip_bfloat16) * 2;
    bytes += 32ull * 1024 * 1024;  // slack
    return (bytes + 255) & ~255;
}

// ---------------------------------------------------------------------------
// 兩-pass / step 調度輔助 (純 host)
// ===========================================================================
std::vector<StepPlan> make_longctx_step_plan(int32_t steps, int32_t dense_steps,
                                             float spark_topk) {
    std::vector<StepPlan> plan;
    plan.reserve(static_cast<size_t>(steps));
    for (int32_t s = 0; s < steps; ++s) {
        StepPlan sp;
        sp.step = s;
        sp.use_spark = (s >= dense_steps);
        sp.spark_topk = spark_topk;
        plan.push_back(sp);
    }
    return plan;
}

TwoPassPlan make_twopass_plan(int32_t steps1, int32_t steps2) {
    TwoPassPlan p;
    p.pass1_steps = steps1 > 0 ? steps1 : 16;
    p.pass1_dense_steps = 4;
    p.pass1_spark_topk = 0.20f;
    p.pass2_steps = steps2 > 0 ? steps2 : 4;
    p.pass2_dense_steps = 1;
    p.pass2_spark_topk = 0.20f;
    p.lock_audio = true;
    return p;
}

}  // namespace xpu_longctx
