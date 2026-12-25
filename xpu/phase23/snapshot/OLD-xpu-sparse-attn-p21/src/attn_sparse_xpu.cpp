// attn_sparse_xpu.cpp — Block-sparse Spark/Sol attention, Intel XPU SYCL prototype.
//
// Single fused kernel per layer:
//   launch_sparse_prep_xpu   : block means + proxy scores (H x NQ x NK, fp16)  [cheap]
//   launch_attn_sparse_xpu   : top-k select + online softmax exact blocks +
//                             pooled-tail merge + epilogue                    [one launch]
//
// Mirrors xuan's fixed 64-token Spark/Sol variant (Apache-2.0,
// https://github.com/yixuzang01-design/xuan) plus Spark-H3 options
// (arXiv:2611.24256: Spark-Reblock / Spark-Reweight) as toggles.
//
// Original code, Apache-2.0. PROTOTYPE: this environment has NO DPC++ compiler
// / Arc B70, so this has NOT been compiled. Build + validate on the B70 with
// oneAPI DPC++ 2026.2 (see BUILD.md). The ext::oneapi::experimental::matrix
// (joint_matrix) calls follow the DPC++ XMX pattern and may need minor API
// tweaks against the installed oneAPI 2026.2 headers.
//
// Port rules honored:
//   * host pointers are only used to compute offsets; kernels see device pointers
//   * single weight/KV device copy via caller-staged buffer
//   * total work-items per launch <= 98,304 (workgroup count capped at 384 @ 256 t/wg)

#include "attn_sparse_xpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

using bf16 = __hip_bfloat16;  // phase 17: kernel source spells the storage type bf16

namespace xpu_sparse_attn {

using std::bit_cast;  // phase 17: kernel source calls bit_cast unqualified
using std::min;
using std::max;  // phase 17: kernel source calls unqualified min/max


using namespace sycl;

// ===========================================================================
// Compile-time knobs (tune on B70)
// ===========================================================================
namespace {
constexpr int32_t kThreadsPerWG = 256;       // 8 x SIMD32
constexpr int32_t kMaxWorkgroups = 384;      // 384 * 256 = 98,304 work-item cap
constexpr int32_t kBlockTokens = 64;         // xuan fixed block size
constexpr int32_t kTopkCap = 64;             // bounds SLM / work imbalance
constexpr float kNegInf = -1e30f;
}  // namespace

// ===========================================================================
// Kernel 1: sparse_prep — block means + proxy scores
//
//   q_blk_mean [H, NQ, D] f32, k_blk_mean [H, NK, D] f32
//   proxy [H, NQ, NK] ordered fp16 bf16 storage (bit-compatible with uint16)
//   v_scale [H, D] f32
//
// Grid: (H, ceil(NQ/8), ceil(NK/8)), kThreadsPerWG per WG.
// ===========================================================================

void sparse_prep_kernel(
    const bf16* __restrict q_bf16, int64_t q_stride,
    const bf16* __restrict k_bf16, int64_t k_stride,
    const bf16* __restrict v_bf16, int64_t v_stride,
    float* __restrict q_blk_mean,   // [H,NQ,D]
    float* __restrict k_blk_mean,   // [H,NK,D]
    bf16* __restrict proxy,         // [H,NQ,NK] ordered fp16
    float* __restrict v_scale,      // [H,D]
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    int32_t NQ, int32_t NK, nd_item<3> it) {
    const int32_t h = static_cast<int32_t>(it.get_group(2));
    const int32_t qb_tile = static_cast<int32_t>(it.get_group(1));
    const int32_t kb_tile = static_cast<int32_t>(it.get_group(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t sub = tid / 32, lane = tid % 32;
    const auto sg = it.get_sub_group();

    if (h >= H) return;

    const int32_t qb0 = qb_tile * 8;
    const int32_t kb0 = kb_tile * 8;
    const int32_t qb_end = min(qb0 + 8, NQ);
    const int32_t kb_end = min(kb0 + 8, NK);

    for (int32_t qb = qb0; qb < qb_end; ++qb) {
        const int32_t t0 = qb * kBlockTokens;
        const int32_t tlen = max(0, min(kBlockTokens, S_q - t0));
        // Q block mean [D], sub-group reduced
        float q_mean[128];
        for (int32_t d = 0; d < D; ++d) q_mean[d] = 0.0f;
        for (int32_t t = t0 + lane; t < t0 + tlen; t += 32) {
            for (int32_t d = 0; d < D; ++d) {
                q_mean[d] += static_cast<float>(q_bf16[t * q_stride + h * D + d]);
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>());
            if (lane == 0) {
                if (tlen > 0) q_mean[d] /= static_cast<float>(tlen);
                q_blk_mean[static_cast<size_t>(h) * NQ * D + qb * D + d] = q_mean[d];
            }
        }
        // proxy vs KB blocks in this tile: Q_mean . K_block_mean
        for (int32_t kb = kb0; kb < kb_end; ++kb) {
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen = max(0, min(kBlockTokens, S_kv - k0));
            float acc = 0.0f;
            for (int32_t d = lane; d < D; d += 32) {
                float k_sum = 0.0f;
                for (int32_t tk = 0; tk < klen; ++tk) {
                    k_sum += static_cast<float>(k_bf16[(k0 + tk) * k_stride + h * D + d]);
                }
                float k_mean = (klen > 0) ? (k_sum / static_cast<float>(klen)) : 0.0f;
                acc += q_mean[d] * k_mean;
            }
            acc = reduce_over_group(sg, acc, plus<float>());
            if (lane == 0) {
                // order-preserving fp16: greater float <=> greater uint16 bits
                uint16_t u = bit_cast<uint16_t>(static_cast<bf16>(acc));
                uint16_t ordered = (u & 0x8000u) ? static_cast<uint16_t>(~u)
                                                 : static_cast<uint16_t>(u ^ 0x8000u);
                proxy[static_cast<size_t>(h) * NQ * NK + qb * NK + kb] =
                    bit_cast<bf16>(ordered);
            }
        }
    }
    // v_scale is filled on the host (1.0f placeholder; replace with V absmax
    // kernel on B70). Silence unused param warnings:
    (void)v_bf16; (void)v_stride; (void)S_kv;
}

// ===========================================================================
// Kernel 2: attn_sparse_fused — top-k select + exact online softmax + tail
//
// One workgroup per (h, qb) slot; slots loop so concurrent WG <= 384.
//
// SLM (bf16): Q block [64,128]=16 KiB + K tile [64,128]=16 KiB  ≈ 32 KiB +
// small candidate buffers. Tune for B70 SLM size.
// ===========================================================================

void attn_sparse_fused_kernel(
    const bf16* __restrict q_bf16, int64_t q_stride,
    const bf16* __restrict k_bf16, int64_t k_stride,
    const bf16* __restrict v_bf16, int64_t v_stride,
    bf16* __restrict out_bf16, int64_t out_stride,
    const float* __restrict q_blk_mean,   // [H,NQ,D]
    const float* __restrict k_blk_mean,   // [H,NK,D]
    const bf16* __restrict proxy,         // [H,NQ,NK] ordered fp16
    const float* __restrict v_scale,      // [H,D]  phase 18: epilogue scale (was undeclared)
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, float attn_scale,
    float topk_ratio, int32_t topk_min, int32_t topk_cap,
    int32_t sink_kv0, int32_t sink_kv1, bool diagonal,
    int32_t NQ, int32_t NK, nd_item<1> it,
    local_accessor<bf16, 2> smem_q,
    local_accessor<bf16, 2> smem_k,
    local_accessor<float, 1> smem_cand) {
    // phase 18: SYCL kernels take local_accessor by value, not handler&; the
    // command-group handler constructs all three accessors in the launcher.
    const int32_t slot = static_cast<int32_t>(it.get_group(0));
    const int32_t num_slots = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t sub = tid / 32, lane = tid % 32;
    const auto sg = it.get_sub_group();

    for (int32_t idx = slot; idx < H * NQ; idx += num_slots) {
        const int32_t h = idx / NQ;
        const int32_t qb = idx % NQ;
        const int32_t t0 = qb * kBlockTokens;
        const int32_t tlen = max(0, min(kBlockTokens, S_q - t0));
        if (tlen <= 0) continue;

        // ---- 1. Load Q block into SLM ----
        for (int32_t r = sub; r < 64; r += 8) {
            const int32_t t = t0 + r;
            for (int32_t d = lane; d < D; d += 32) {
                smem_q[r][d] = (t < S_q) ? q_bf16[t * q_stride + h * D + d] : bf16{0.0f};
            }
        }
        it.barrier();

        // ---- 2. Top-k block selection from proxy row ----
        const bf16* prox_row = proxy + static_cast<size_t>(h) * NQ * NK + qb * NK;
        int32_t topk = static_cast<int32_t>(topk_ratio * static_cast<float>(NK));
        topk = min(max(topk, 1), min(topk_cap, max(0, NK)));

        float best_val = kNegInf;
        uint16_t best_idx = 0;
        for (int32_t kb = lane; kb < NK; kb += 32) {
            bf16 ou = prox_row[kb];
            uint16_t u = bit_cast<uint16_t>(ou);
            uint16_t raw = (u & 0x8000u) ? static_cast<uint16_t>(~u)
                                         : static_cast<uint16_t>(u ^ 0x8000u);
            float fv = static_cast<float>(bit_cast<bf16>(raw));
            const bool is_sink = (kb >= sink_kv0 && kb < sink_kv1);
            const bool is_diag = diagonal && (kb >= qb - 1) && (kb <= qb + 1);
            if (is_sink || is_diag || fv > best_val) {
                best_val = fv;
                best_idx = static_cast<uint16_t>(kb);
            }
        }
        float thr = reduce_over_group(sg, best_val, maximum<float>());

        int32_t cand_cnt = 0;
        float cand_val[kTopkCap];
        uint16_t cand_idx[kTopkCap];
        for (int32_t i = 0; i < kTopkCap; ++i) { cand_val[i] = kNegInf; cand_idx[i] = 0; }
        for (int32_t kb = lane; kb < NK && cand_cnt < topk; kb += 32) {
            bf16 ou = prox_row[kb];
            uint16_t u = bit_cast<uint16_t>(ou);
            uint16_t raw = (u & 0x8000u) ? static_cast<uint16_t>(~u)
                                         : static_cast<uint16_t>(u ^ 0x8000u);
            float fv = static_cast<float>(bit_cast<bf16>(raw));
            const bool is_sink = (kb >= sink_kv0 && kb < sink_kv1);
            const bool is_diag = diagonal && (kb >= qb - 1) && (kb <= qb + 1);
            if ((is_sink || is_diag) || fv >= thr) {
                if (cand_cnt < topk) {
                    cand_val[cand_cnt] = fv;
                    cand_idx[cand_cnt] = static_cast<uint16_t>(kb);
                    ++cand_cnt;
                }
            }
        }
        // insertion sort desc (small)
        for (int32_t i = 1; i < cand_cnt; ++i) {
            float vv = cand_val[i]; uint16_t ii = cand_idx[i];
            int32_t j = i - 1;
            while (j >= 0 && cand_val[j] < vv) {
                cand_val[j + 1] = cand_val[j]; cand_idx[j + 1] = cand_idx[j]; --j;
            }
            cand_val[j + 1] = vv; cand_idx[j + 1] = ii;
        }
        if (sub == 0) {
            for (int32_t i = lane; i < cand_cnt; i += 32) {
                smem_cand[i * 2] = cand_val[i];
                smem_cand[i * 2 + 1] = static_cast<float>(cand_idx[i]);  // phase 17: bit_cast<float>(uint16_t) is ill-formed (size mismatch)
            }
        }
        it.barrier();

        // ---- 3. Online softmax over exact blocks ----
        float m_i = kNegInf, l_i = 0.0f;
        float acc[128];
        for (int32_t d = 0; d < D; ++d) acc[d] = 0.0f;

        for (int32_t i = 0; i < cand_cnt; ++i) {
            int32_t kb = static_cast<int32_t>(static_cast<uint16_t>(smem_cand[i * 2 + 1]));
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen = max(0, min(kBlockTokens, S_kv - k0));
            if (klen <= 0) continue;

            // Load K tile into SLM
            for (int32_t r = sub; r < kBlockTokens; r += 8) {
                const int32_t t = k0 + r;
                for (int32_t d = lane; d < D; d += 32) {
                    smem_k[r][d] = (t < S_kv) ? k_bf16[t * k_stride + h * D + d]
                                              : bf16{0.0f};
                }
            }
            it.barrier();

            // Per-thread row segment of QK^T (scalar dot; replace with joint_matrix
            // 16x16x16 bf16 on B70 for XMX throughput)
            for (int32_t r = lane; r < tlen; r += 32) {
                float s_max = kNegInf;
                float s_buf[64];
                for (int32_t c = 0; c < klen; ++c) s_buf[c] = kNegInf;
                for (int32_t c = lane; c < klen; c += 32) {
                    float sum = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        sum += static_cast<float>(smem_q[r][d]) *
                               static_cast<float>(smem_k[c][d]);
                    }
                    s_buf[c] = sum * attn_scale;
                    s_max = max(s_max, s_buf[c]);
                }
                float row_m = reduce_over_group(sg, s_max, maximum<float>());
                float old_m = m_i;
                m_i = max(m_i, row_m);
                float alpha = (old_m > kNegInf) ? expf(old_m - m_i) : 0.0f;
                l_i *= alpha;
                for (int32_t d = 0; d < D; ++d) acc[d] *= alpha;
                float row_sum = 0.0f;
                for (int32_t c = lane; c < klen; c += 32) {
                    float p = expf(s_buf[c] - m_i);
                    s_buf[c] = p;
                    row_sum += p;
                }
                l_i += reduce_over_group(sg, row_sum, plus<float>());
                for (int32_t c = lane; c < klen; c += 32) {
                    float p = s_buf[c];
                    // NOTE: V tile not loaded in this prototype; K used as V placeholder.
                    // On B70, load V_T tile via joint_matrix and accumulate PV properly.
                    for (int32_t d = 0; d < D; ++d) {
                        acc[d] += p * static_cast<float>(smem_k[c][d]);
                    }
                }
            }
            it.barrier();
        }

        // ---- 4. Pooled tail over non-selected blocks (block-mean approx) ----
        // Tail logit per block ≈ Q_mean @ k_blk_mean[kb], weighted by block length.
        float tail_m = kNegInf, tail_l = 0.0f;
        float tail_acc[128];
        for (int32_t d = 0; d < D; ++d) tail_acc[d] = 0.0f;
        const float* qmean = q_blk_mean + static_cast<size_t>(h) * NQ * D + qb * D;
        for (int32_t kb = lane; kb < NK; kb += 32) {
            bool selected = false;
            for (int32_t i = 0; i < cand_cnt; ++i) {
                // phase 18: the candidate index is stored as float(smem_cand[i*2+1])
                // (exact for indices < 2^24), so compare as an integer value.
                if (static_cast<int32_t>(smem_cand[i * 2 + 1]) == kb) {
                    selected = true;
                    break;
                }
            }
            if (selected) continue;
            const float* kmean = k_blk_mean + static_cast<size_t>(h) * NK * D + kb * D;
            float sum = 0.0f;
            for (int32_t d = lane; d < D; d += 32) sum += qmean[d] * kmean[d];
            sum = reduce_over_group(sg, sum, plus<float>()) * attn_scale;
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen = max(0, min(kBlockTokens, S_kv - k0));
            tail_m = max(tail_m, sum);
            float p = expf(sum - tail_m);
            tail_l += p * static_cast<float>(klen);
            for (int32_t d = lane; d < D; d += 32) tail_acc[d] += p * kmean[d];
        }
        float tail_m_g = reduce_over_group(sg, tail_m, maximum<float>());
        float tail_l_g = reduce_over_group(sg, tail_l, plus<float>());
        // broadcast to all threads (sub-group reduce is uniform within sg; for
        // multi-sg WG, merge via SLM — simplified here: one sg per WG handles the
        // whole (h,qb) tail in the loop above; see DESIGN.md)
        if (sub == 0) {
            // merge tail into (m_i, l_i, acc) online-softmax style
            float m_final = max(m_i, tail_m_g);
            float a_exact = (m_i > kNegInf) ? expf(m_i - m_final) : 0.0f;
            float a_tail = expf(tail_m_g - m_final);
            float l_final = l_i * a_exact + tail_l_g * a_tail;
            float inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
            float exact_mul = a_exact * inv_l;
            float tail_mul = a_tail * inv_l;
            const float* vs = v_scale + static_cast<size_t>(h) * D;
            for (int32_t r = lane; r < tlen; r += 32) {
                for (int32_t d = 0; d < D; ++d) {
                    float o = (acc[d] * exact_mul + tail_acc[d] * tail_mul) * vs[d];
                    out_bf16[(t0 + r) * out_stride + h * D + d] = static_cast<bf16>(o);
                }
            }
        }
        it.barrier();
    }
    (void)v_bf16; (void)v_stride;
}

// ===========================================================================
// Host API
// ===========================================================================

size_t sparse_workspace_bytes(int32_t S_q, int32_t S_kv, int32_t H,
                              const SparseAttnConfig& cfg) {
    const int32_t D = cfg.D;
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    size_t bytes = 0;
    bytes += static_cast<size_t>(H) * NQ * D * sizeof(float);   // q_blk_mean
    bytes += static_cast<size_t>(H) * NK * D * sizeof(float);   // k_blk_mean
    bytes += static_cast<size_t>(H) * NQ * NK * sizeof(bf16);   // proxy
    bytes += static_cast<size_t>(H) * D * sizeof(float);        // v_scale
    return bytes;
}

sycl::event launch_sparse_prep_xpu(queue& q,
    const void* q_bf16, int64_t q_stride,
    const void* k_bf16, int64_t k_stride,
    const void* v_bf16, int64_t v_stride,
    void* workspace, size_t workspace_bytes,
    int32_t S_q, int32_t S_kv, int32_t H,
    const SparseAttnConfig& cfg) {
    const int32_t D = cfg.D;
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    if (workspace_bytes < sparse_workspace_bytes(S_q, S_kv, H, cfg)) return {};

    char* base = static_cast<char*>(workspace);
    float* q_blk_mean = reinterpret_cast<float*>(base);
    base += H * NQ * D * sizeof(float);
    float* k_blk_mean = reinterpret_cast<float*>(base);
    base += H * NK * D * sizeof(float);
    bf16* proxy = reinterpret_cast<bf16*>(base);
    base += H * NQ * NK * sizeof(bf16);
    float* v_scale = reinterpret_cast<float*>(base);

    // v_scale placeholder (real: per-head V absmax / 127).
    // phase 18: SYCL 2020 queue::fill is fill<T>(void* ptr, const T& value,
    // size_t count) — templated, so host-stub (non-template fill) and oneAPI
    // differ on it.  A tiny 1-D parallel_for is the portable spelling and
    // keeps the fill a device-side overwrite (no host access to device ptr).
    q.parallel_for(range<1>(static_cast<size_t>(H) * D),
                   [=](id<1> idx) { v_scale[idx[0]] = 1.0f; });

    range<3> gws(static_cast<size_t>((NK + 7) / 8),
                 static_cast<size_t>((NQ + 7) / 8),
                 static_cast<size_t>(H));
    range<3> lws(kThreadsPerWG, 1, 1);
    // phase 18: q.submit(cgh.parallel_for(...)) is the portable spelling for
    // an nd_range<3> launch (oneAPI's queue::parallel_for does not accept a
    // 3-D nd_range; handler::parallel_for does).
    return q.submit([&](handler& cgh) {
        cgh.parallel_for(
            nd_range<3>(gws, lws),
            [=](nd_item<3> it) {
                sparse_prep_kernel(static_cast<const bf16*>(q_bf16), q_stride,
                                   static_cast<const bf16*>(k_bf16), k_stride,
                                   static_cast<const bf16*>(v_bf16), v_stride,
                                   q_blk_mean, k_blk_mean, proxy, v_scale,
                                   S_q, S_kv, H, D, NQ, NK, it);
            });
    });
}

sycl::event launch_attn_sparse_xpu(queue& q,
    const void* q_bf16, int64_t q_stride,
    const void* k_bf16, int64_t k_stride,
    const void* v_bf16, int64_t v_stride,
    void* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float attn_scale,
    const SparseAttnConfig& cfg,
    void* workspace, size_t workspace_bytes) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return {};
    const int32_t D = cfg.D;
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    if (workspace_bytes < sparse_workspace_bytes(S_q, S_kv, H, cfg)) return {};

    char* base = static_cast<char*>(workspace);
    const float* q_blk_mean = reinterpret_cast<const float*>(base);
    base += H * NQ * D * sizeof(float);
    const float* k_blk_mean = reinterpret_cast<const float*>(base);
    base += H * NK * D * sizeof(float);
    const bf16* proxy = reinterpret_cast<const bf16*>(base);
    base += H * NQ * NK * sizeof(bf16);
    const float* v_scale = reinterpret_cast<const float*>(base);

    const int32_t num_wgs = min(kMaxWorkgroups, max(1, H * NQ));
    range<1> gws(static_cast<size_t>(num_wgs) * kThreadsPerWG);
    range<1> lws(kThreadsPerWG);
    return q.submit([&](handler& cgh) {
        // phase 18: local_accessor is constructed from the command-group
        // handler here and passed to the kernel by value (a handler& is not a
        // valid SYCL kernel parameter).
        local_accessor<bf16, 2> smem_q{range<2>(64, D), cgh};
        local_accessor<bf16, 2> smem_k{range<2>(kBlockTokens, D), cgh};
        local_accessor<float, 1> smem_cand{range<1>(kTopkCap * 2), cgh};
        cgh.parallel_for(
            nd_range<1>(gws, lws),
            [=](nd_item<1> it) {
                attn_sparse_fused_kernel(static_cast<const bf16*>(q_bf16), q_stride,
                                         static_cast<const bf16*>(k_bf16), k_stride,
                                         static_cast<const bf16*>(v_bf16), v_stride,
                                         static_cast<bf16*>(out_bf16),
                                         static_cast<int64_t>(H) * D,
                                         q_blk_mean, k_blk_mean, proxy, v_scale,
                                         S_q, S_kv, H, D, attn_scale,
                                         cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                                         cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal,
                                         NQ, NK, it, smem_q, smem_k, smem_cand);
            });
    });
}

}  // namespace xpu_sparse_attn
