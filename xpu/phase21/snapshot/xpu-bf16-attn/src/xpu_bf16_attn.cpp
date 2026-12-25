// xpu_bf16_attn.cpp — Ref2VA 高精度 bf16 flash attention, Intel XPU SYCL.
//
// Phase 21 (item 91): rewritten device path.
//
// WHY (phase-20 incident, XPU_PORT_PHASE20.md §4):
//   The phase-20 bf16_flash_kernel was launched as nd_range<1>(gws=S*H, lws=64)
//   with TWO 64x128 bf16 local_accessors (2 x 16 KiB = 32 KiB of SLM per
//   work-group).  In that kernel every work-item read/wrote smem_k[r][dd] /
//   smem_v[r][dd] at the SAME local offset with NO barrier and NO partition by
//   local id — i.e. all 64 work-items of a work-group aliased the same SLM
//   bytes.  On B70 that produced a host-user SIGSEGV (smoke_attn, exit 139)
//   and two xe BCS "Engine reset" events (Faulted Address 0x...ff8e0000 /
//   0x...ffd40000).  Root cause (static audit, phase 21 report §2):
//     1. broken SLM ownership: per-work-item private SLM tile without any
//        work-item partition / barrier (data race, and the SLM lifetime follows
//        the whole work-group, not the work-item);
//     2. no cooperative-wait on the launch: the process waited at exit, so a
//        failing kernel surfaced as SIGSEGV rather than a SYCL exception;
//     3. gws = S*H was not capped at 98,304; lws=64 was fixed regardless of
//        the device's max_work_group_size;
//     4. no D % 32 / D<=128 guard for the phase-13e joint_matrix path.
//
// The phase-21 kernel is a plain scalar kernel with NO SLM and NO barrier:
//   * 1 work-item = 1 output element of one (q-row, head) row: a work-group
//     spans `lws` consecutive d-elements (lws = min(32, round_up(D, 32)) for
//     the cooperative pass, lws = 64 for a single work-item when D <= 64 and
//     the device max_work_group_size is unknown).  Every work-item re-reads
//     the K/V rows it needs from global memory and does its own online softmax
//     — O(S*H*D) work, exactly the host reference math (f32 dot, f32 online
//     softmax, f32 PV accumulation, one bf16 RNE store).
//   * gws = S*H*D_chunk <= 98,304 enforced on the host side before any submit;
//     when the device limits are known the launch re-checks the device
//     max_work_group_size / max_work_item_sizes and returns an error instead
//     of submitting an invalid nd_range.
//   * `XPU_BF16_ATTN_USE_XMX_FASTPATH` (opt-in) restores the phase-13e
//     B70-validated 32x64x32 joint_matrix kernel (xpu/phase13/xpu_bf16_attn)
//     for D == 128, non-causal, bf16 output.  It is a separate kernel with a
//     ~112 KiB SLM struct and is NOT enabled by default; the phase-21 smoke
//     validated the scalar kernel first (see XPU_PORT_PHASE21.md).
//
// Port rules honoured: device pointers only inside kernels; host pointers only
// compute offsets; single launch <= 98,304 work-items; no SxS attention matrix
// (online softmax, O(S) memory); one queue.
#include "xpu_bf16_attn.hpp"

// phase 17: HIP device-function qualifier; empty on the host/SYCL side.
#ifndef __global
#define __global
#endif

#include <bit>
#include <cmath>
#include <numeric>

// phase 21: the phase-13e joint_matrix fast path is opt-in (separate kernel
// + SLM struct).  See the file comment above.
#if defined(XPU_BF16_ATTN_USE_XMX_FASTPATH) && XPU_BF16_ATTN_USE_XMX_FASTPATH
#define XPU_BF16_ATTN_XMX_ENABLED 1
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#endif

// Conditional XMX kernels dependency (xpu-xmx-kernels common path): kept for
// source compatibility with the phase-19 build options; the dependency's
// attention_bf16 is a host reference (not a device kernel), so on the device
// side the scalar kernel below is always the one that runs.
#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

namespace xpu_bf16_attn {

using std::min;
using std::max;  // phase 17: kernel source calls unqualified min/max

using namespace sycl;

namespace {
constexpr int32_t kThreadsPerWG = 256;   // 8 x SIMD32 (legacy comments only)
constexpr int32_t kMaxWorkgroups = 384;  // 384 * 256 = 98,304 work-item cap
constexpr int32_t kMaxWorkItems = 98304;  // single-launch work-item cap
constexpr float kNegInf = -1e30f;

// phase 21: f32 -> bf16 bits, RNE (same rounding as the host reference's
// __hip_bfloat16(float) constructor and xuan bf16_round_f32).
inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u))
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
}  // namespace

// ===========================================================================
// Kernel: bf16 flash attention (phase 21: scalar, NO SLM, NO barrier)
// ===========================================================================
// Layout: a work-group has lws consecutive work-items that together own ONE
// (q-row, head) output row.  Each work-item owns the d-elements d0 = lid,
// lid + lws, ... (< D).  Every work-item runs its own online softmax over all
// K/V rows it is allowed to see (causal: t <= s), keeping only its own
// per-d accumulator; there is no cross-work-item communication, no SLM and no
// barrier.  The same reduction order as bf16_flash_reference_f32 is used, so
// the result is bit-identical up to the final bf16 RNE rounding.
void bf16_flash_kernel_scalar(
    const __hip_bfloat16* q, int64_t q_stride,
    const __hip_bfloat16* k, int64_t k_stride,
    const __hip_bfloat16* v, int64_t v_stride,
    __hip_bfloat16* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale, bool causal,
    bool output_f16, int32_t lws, nd_item<1> it) {
    const int32_t gid = static_cast<int32_t>(it.get_global_id(0));
    const int32_t lid = static_cast<int32_t>(it.get_local_id(0));
    if (gid < 0 || lws <= 0 || lid < 0 || lid >= lws) return;
    const int32_t wg = gid / lws;           // which (q-row, head) row
    const int32_t gh = wg;                  // row id
    const int32_t s = gh / H;               // q-row
    const int32_t h = gh - s * H;           // head
    if (s >= S) return;
    const int32_t dq = h * D;
    const int32_t d0 = lid;
    if (d0 >= D) return;                    // idle lane (padding)

    const size_t qrow_base = static_cast<size_t>(s) * q_stride + dq;
    const size_t orow_base = static_cast<size_t>(s) * out_stride + dq;

    float m = kNegInf, l = 0.0f;
    // per-d accumulator for this work-item's d-elements (strided by lws)
    // D <= 128 and lws >= 8 -> at most 16 owned d-elements per work-item.
    float acc[16];
    const int32_t nd = (D + lws - 1) / lws; // number of owned d per work-item
    if (nd > 16 || nd < 1) return;          // defensive: host plan guarantees this
    for (int32_t i = 0; i < nd; ++i) acc[i] = 0.0f;

    // online softmax over all allowed K/V rows (t <= s when causal)
    const int32_t t_end = causal ? (s + 1) : S;
    for (int32_t t = 0; t < t_end; ++t) {
        const size_t krow = static_cast<size_t>(t) * k_stride + dq;
        float sv = 0.0f;
        for (int32_t d = 0; d < D; ++d)
            sv += static_cast<float>(q[qrow_base + d]) *
                  static_cast<float>(k[krow + d]);
        sv *= attn_scale;
        const float m_new = fmaxf(m, sv);
        if (m_new > m) {
            const float alpha = expf(m - m_new);
            l *= alpha;
            for (int32_t i = 0; i < nd; ++i) acc[i] *= alpha;
            m = m_new;
        }
        const float p = expf(sv - m);
        l += p;
        const size_t vrow = static_cast<size_t>(t) * v_stride + dq;
        for (int32_t i = 0; i < nd; ++i)
            acc[i] += p * static_cast<float>(v[vrow + (d0 + i * lws)]);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int32_t i = 0; i < nd; ++i) {
        const int32_t d = d0 + i * lws;
        const float val = acc[i] * inv_l;
        if (output_f16) {
            reinterpret_cast<_Float16*>(out + orow_base)[d] =
                static_cast<_Float16>(val);
        } else {
            out[orow_base + d] = __hip_bfloat16(f32_to_bf16_bits(val));
        }
    }
}

// ===========================================================================
// Host reference (pure C++20, no GPU) for parity testing
// ===========================================================================
void bf16_flash_reference_f32(
    const __hip_bfloat16* q, const __hip_bfloat16* k, const __hip_bfloat16* v,
    float* out, int32_t S, int32_t H, int32_t D, float attn_scale, bool causal) {
    for (int32_t s = 0; s < S; ++s) {
        for (int32_t h = 0; h < H; ++h) {
            const __hip_bfloat16* qrow = q + static_cast<size_t>(s) * H * D + h * D;
            float m = kNegInf, l = 0.0f;
            float acc[128];
            for (int32_t d = 0; d < D; ++d) acc[d] = 0.0f;
            // phase 21 bug fix: the phase-19/20 bound `t <= s || !causal` is
            // an infinite loop for non-causal (always true) and OOB for causal
            // (t runs to S, reading past K/V).  Correct: causal -> t in [0, s];
            // non-causal -> t in [0, S).
            const int32_t t_end = causal ? (s + 1) : S;
            for (int32_t t = 0; t < t_end; ++t) {
                const __hip_bfloat16* krow = k + static_cast<size_t>(t) * H * D + h * D;
                float sv = 0.0f;
                for (int32_t d = 0; d < D; ++d)
                    sv += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
                sv *= attn_scale;
                float mn = fmaxf(m, sv);
                if (mn > m) {
                    float a = expf(m - mn);
                    l *= a;
                    for (int32_t d = 0; d < D; ++d) acc[d] *= a;
                    m = mn;
                }
                float p = expf(sv - m);
                l += p;
                const __hip_bfloat16* vrow = v + static_cast<size_t>(t) * H * D + h * D;
                for (int32_t d = 0; d < D; ++d)
                    acc[d] += p * static_cast<float>(vrow[d]);
            }
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            // phase 18: this reference writes f32 (bf16_flash_reference_f32).
            float* orow = out + static_cast<size_t>(s) * H * D + h * D;
            for (int32_t d = 0; d < D; ++d) orow[d] = acc[d] * inv;
        }
    }
}

// ===========================================================================
// Phase 21 launch plan (host side, no device touch)
// ===========================================================================
// Returns a plan for the scalar kernel: work-group size lws (>= 8, multiple
// of sub-group 8/16/32, <= max_wg), number of work-groups, global work-items
// = S*H*lws (must be <= 98,304).  Returns false (and fills *err) when the
// shape cannot be launched inside the cap / device limits.
bool bf16_flash_launch_plan(int32_t S, int32_t H, int32_t D, bool causal,
                            bool output_f16, float attn_scale,
                            LaunchPlan* plan, std::string* err) {
    if (!plan) return false;
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        plan->ok = false;
        return false;
    };
    plan->ok = false;
    if (S <= 0 || H <= 0 || D <= 0) return fail("invalid shape");
    if (D > 128) return fail("D > 128 not supported by the scalar kernel");
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    // lws: one work-item per d-element, rounded up to a full sub-group (8)
    // and capped at 64.  D <= 64 -> lws 64 (one work-group per row, each
    // thread owns one d).  D = 128 -> lws 64 (each thread owns two d-elements,
    // strided by 64).
    int32_t lws = 64;
    if (D <= 8) lws = 8;
    else if (D <= 16) lws = 16;
    else if (D <= 32) lws = 32;
    if (lws < 1) lws = 1;
    const int64_t nrows = static_cast<int64_t>(S) * H;
    int64_t gws = nrows * lws;
    if (gws > kMaxWorkItems) {
        // Reduce lws (never below 8); if still over the cap, fail — the cap is
        // a hard port rule (no multi-launch loop in this prototype).
        lws = static_cast<int32_t>(kMaxWorkItems / nrows);
        lws = (lws / 8) * 8;
        if (lws < 8) lws = 8;
        gws = nrows * lws;
    }
    if (gws <= 0 || gws > kMaxWorkItems || lws < 8 || lws > 64) {
        return fail("work-items exceed 98,304 cap");
    }
    plan->lws = lws;
    plan->gws = gws;
    plan->rows = nrows;
    plan->work_items = gws;
    plan->slm_bytes = 0;   // no SLM in the phase-21 scalar kernel
    plan->shared_wg = 1;   // one output row per work-group
    plan->causal = causal;
    plan->output_f16 = output_f16;
    plan->attn_scale = attn_scale;
    plan->ok = true;
    return true;
}

// Public wrapper (same plan, no exception text needed).
bool bf16_flash_launch_plan(int32_t S, int32_t H, int32_t D, bool causal,
                            bool output_f16, float attn_scale, LaunchPlan* plan) {
    return bf16_flash_launch_plan(S, H, D, causal, output_f16, attn_scale, plan, nullptr);
}

// ===========================================================================
// Host API
// ===========================================================================
size_t bf16_flash_workspace_bytes(int32_t S, int32_t H, int32_t D,
                                  const Bf16AttnConfig& /*cfg*/) {
    // Q + K + V + output, bf16; no SxS matrix.
    const size_t per = static_cast<size_t>(S) * H * D * sizeof(__hip_bfloat16);
    return per * 4 + 32ull * 1024 * 1024;  // + 32 MiB slack
}

#ifdef XPU_BF16_ATTN_XMX_ENABLED
// ===========================================================================
// Phase 13e fast path (opt-in): 32x64x32 joint_matrix bf16 flash attention.
// Copied from xpu/phase13/xpu_bf16_attn/src/xpu_bf16_attn.cpp (B70-validated):
// D == 128 only, non-causal, bf16 output, separate q/k/v pointers + strides.
// It uses a ~112 KiB SLM struct (AttnFast32Slm) per work-group and 64 threads
// per work-group (2 sub-groups).  The phase-21 fixes to that code:
//   * the launch is capped at 1536 groups/wave (<= 98,304 work-items);
//   * it is only used when D == 128 and cfg.causal == false;
//   * an invalid shape returns false (falls back to the scalar kernel).
// ===========================================================================
namespace v2_detail {
using bf16x = sycl::ext::oneapi::bfloat16;
constexpr int kD = 128;
constexpr int kBK = 64;
constexpr int kSG = 32;
constexpr int kBQ2 = 64;
constexpr int kSubs2 = kBQ2 / 32;
constexpr int kThreads2 = kSG * kSubs2;
constexpr int kMaxGroupsPerWave2 = kMaxWorkItems / kThreads2;
namespace sm = sycl::ext::oneapi::experimental::matrix;

struct AttnFast32Slm {
    alignas(64) bf16x q[kSubs2][32 * kD];
    alignas(64) bf16x kt[4 * 32 * 64];
    alignas(64) bf16x v[kBK * kD];
    alignas(64) float sc[kSubs2][32 * kBK];
    alignas(64) bf16x p[kSubs2][32 * kBK];
    alignas(64) float o[kSubs2][32 * kD];
    float m[kSubs2][32];
    float l[kSubs2][32];
};
template <typename T>
inline auto make_local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::yes>(p);
}
static void attn_fast32_wave(const bf16x* __restrict__ qptr, int64_t q_stride,
                             const bf16x* __restrict__ kptr, int64_t k_stride,
                             const bf16x* __restrict__ vptr, int64_t v_stride,
                             bf16x* __restrict__ out, int64_t out_stride,
                             int32_t S, int32_t H, int32_t n_qb,
                             float scale_log2, int32_t g0, int32_t gn, sycl::queue& q) {
    if (gn <= 0) return;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<AttnFast32Slm, 1> slm(sycl::range<1>(1), h);
        h.parallel_for<std::integral_constant<int, 7717>>(
            sycl::nd_range<1>(sycl::range<1>((size_t)gn * kThreads2), sycl::range<1>(kThreads2)),
            [=](sycl::nd_item<1> it) {
                auto& sl = slm[0];
                auto qsub = it.get_sub_group();
                const int32_t tid = (int32_t)it.get_local_id(0);
                const int32_t sg = tid / kSG;
                const int32_t lane = tid % kSG;
                const int32_t gidx = g0 + (int32_t)it.get_group(0);
                const int32_t head = gidx / n_qb;
                const int32_t qb = gidx % n_qb;
                const int32_t q0 = qb * kBQ2;
                const int32_t my_q0 = q0 + sg * 32;
                bf16x* q_stage = &sl.q[sg][0];
                for (int32_t i = lane; i < 32 * kD; i += kSG) {
                    const int32_t r = i / kD, d = i % kD;
                    const int32_t qi = my_q0 + r;
                    bf16x val = bf16x(0.0f);
                    if (qi < S) val = qptr[(int64_t)qi * q_stride + head * kD + d];
                    q_stage[i] = val;
                }
                sycl::group_barrier(it.get_group());
                for (int32_t i = lane; i < 32; i += kSG) {
                    sl.m[sg][i] = -1e30f;
                    sl.l[sg][i] = 0.0f;
                }
                for (int32_t i = lane; i < 32 * kD; i += kSG) sl.o[sg][i] = 0.0f;
                sycl::group_barrier(it.get_group());
                const int32_t koff = head * kD;
                for (int32_t t0 = 0; t0 < S; t0 += kBK) {
                    const int32_t tn = (t0 + kBK <= S) ? kBK : (S - t0);
                    for (int32_t i = tid; i < kBK * kD; i += kThreads2) {
                        const int32_t tt = i / kD, dd = i % kD;
                        const int32_t dc = dd / 32, d32 = dd % 32;
                        bf16x kv = bf16x(0.0f), vv = bf16x(0.0f);
                        if (tt < tn) {
                            kv = kptr[(int64_t)(t0 + tt) * k_stride + koff + dd];
                            vv = vptr[(int64_t)(t0 + tt) * v_stride + koff + dd];
                        }
                        sl.kt[(size_t)dc * 32 * 64 + (size_t)d32 * 64 + tt] = kv;
                        sl.v[i] = vv;
                    }
                    sycl::group_barrier(it.get_group());
                    sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 32, 64,
                                     sm::layout::dynamic> sacc;
                    sm::joint_matrix_fill(qsub, sacc, 0.0f);
                    for (int dc = 0; dc < 4; ++dc) {
                        sm::joint_matrix<sycl::sub_group, bf16x, sm::use::a, 32, 32,
                                         sm::layout::row_major> qA;
                        sm::joint_matrix<sycl::sub_group, bf16x, sm::use::b, 32, 64,
                                         sm::layout::row_major> kB;
                        bf16x* kbase = &sl.kt[(size_t)dc * 32 * 64];
                        sm::joint_matrix_load(qsub, qA, make_local_ptr(q_stage + dc * 32), (size_t)kD);
                        sm::joint_matrix_load(qsub, kB, make_local_ptr(kbase), (size_t)64);
                        sm::joint_matrix_mad(qsub, sacc, qA, kB, sacc);
                    }
                    sm::joint_matrix_store(qsub, sacc, make_local_ptr(&sl.sc[sg][0]), (size_t)kBK,
                                           sm::layout::row_major);
                    sycl::group_barrier(it.get_group());
                    {
                        const int32_t r = lane;
                        float* scrow = &sl.sc[sg][r * kBK];
                        float vmax = -1e30f;
                        for (int32_t t = 0; t < kBK; ++t) {
                            const float sv = (t < tn) ? scrow[t] * scale_log2 : -1e30f;
                            scrow[t] = sv;
                            vmax = sv > vmax ? sv : vmax;
                        }
                        const float m_old = sl.m[sg][r];
                        const float m_new = vmax > m_old ? vmax : m_old;
                        const float alpha = sycl::exp2(m_old - m_new);
                        float psum = 0.0f;
                        for (int32_t t = 0; t < kBK; ++t) {
                            const float e = (t < tn) ? sycl::exp2(scrow[t] - m_new) : 0.0f;
                            psum += e;
                            sl.p[sg][r * kBK + t] = (bf16x)e;
                        }
                        sl.l[sg][r] = sl.l[sg][r] * alpha + psum;
                        sl.m[sg][r] = m_new;
                        for (int32_t d = 0; d < kD; ++d) sl.o[sg][r * kD + d] *= alpha;
                    }
                    sycl::group_barrier(it.get_group());
                    for (int nc = 0; nc < 2; ++nc) {
                        sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, 32, 64,
                                         sm::layout::dynamic> oacc;
                        sm::joint_matrix_load(qsub, oacc,
                                              make_local_ptr(&sl.o[sg][0] + nc * 64),
                                              (size_t)kD, sm::layout::row_major);
                        for (int kc = 0; kc < 2; ++kc) {
                            sm::joint_matrix<sycl::sub_group, bf16x, sm::use::a, 32, 32,
                                             sm::layout::row_major> pA;
                            sm::joint_matrix_load(qsub, pA,
                                                  make_local_ptr(&sl.p[sg][0] + kc * 32),
                                                  (size_t)kBK);
                            sm::joint_matrix<sycl::sub_group, bf16x, sm::use::b, 32, 64,
                                             sm::layout::row_major> vB;
                            bf16x* vbase = &sl.v[(size_t)(kc * 32) * kD + nc * 64];
                            sm::joint_matrix_load(qsub, vB, make_local_ptr(vbase), (size_t)kD);
                            sm::joint_matrix_mad(qsub, oacc, pA, vB, oacc);
                        }
                        sm::joint_matrix_store(qsub, oacc,
                                               make_local_ptr(&sl.o[sg][0] + nc * 64),
                                               (size_t)kD, sm::layout::row_major);
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int32_t i = lane; i < 32 * kD; i += kSG) {
                    const int32_t r = i / kD, d = i % kD;
                    const int32_t qi = my_q0 + r;
                    if (qi < S) {
                        const float lv = sl.l[sg][r];
                        const float inv = lv > 0.0f ? 1.0f / lv : 0.0f;
                        out[(int64_t)qi * out_stride + head * kD + d] = (bf16x)(sl.o[sg][i] * inv);
                    }
                }
            });
    });
}
}  // namespace v2_detail

static bool launch_xmx_fastpath(queue& qu, const __hip_bfloat16* q, int64_t q_stride,
                                const __hip_bfloat16* k, int64_t k_stride,
                                const __hip_bfloat16* v, int64_t v_stride,
                                __hip_bfloat16* out, int64_t out_stride,
                                int32_t S, int32_t H, int32_t D, float attn_scale) {
    using namespace v2_detail;
    if (D != kD || S <= 0 || H <= 0) return false;
    const int32_t n_qb = (S + kBQ2 - 1) / kBQ2;
    const int32_t total = H * n_qb;
    const float scale_log2 = (attn_scale == 0.0f ? 1.0f / std::sqrt((float)D) : attn_scale) *
                             1.44269504088896340736f;
    const auto* qb = reinterpret_cast<const bf16x*>(q);
    const auto* kb = reinterpret_cast<const bf16x*>(k);
    const auto* vb = reinterpret_cast<const bf16x*>(v);
    auto* ob = reinterpret_cast<bf16x*>(out);
    for (int32_t g0 = 0; g0 < total; g0 += kMaxGroupsPerWave2) {
        const int32_t gn = std::min(kMaxGroupsPerWave2, total - g0);
        attn_fast32_wave(qb, q_stride, kb, k_stride, vb, v_stride, ob, out_stride,
                         S, H, n_qb, scale_log2, g0, gn, qu);
    }
    return true;
}
#endif  // XPU_BF16_ATTN_XMX_ENABLED

sycl::event launch_attn_bf16_flash_xpu(
    queue& q,
    const __hip_bfloat16* q_bf16, int64_t q_stride,
    const __hip_bfloat16* k_bf16, int64_t k_stride,
    const __hip_bfloat16* v_bf16, int64_t v_stride,
    void* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale,
    const Bf16AttnConfig& cfg) {
    if (S <= 0 || H <= 0 || D <= 0 || D > 128) return {};
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

#ifdef XPU_BF16_ATTN_XMX_ENABLED
    // phase 21: opt-in phase-13e joint_matrix fast path (D == 128, non-causal,
    // bf16 output only).  Not the default; see file header.
    if (cfg.use_xmx && !cfg.output_f16 && !cfg.causal && D == 128) {
        if (launch_xmx_fastpath(q, q_bf16, q_stride, k_bf16, k_stride, v_bf16, v_stride,
                                static_cast<__hip_bfloat16*>(out), out_stride,
                                S, H, D, attn_scale)) {
            return {};
        }
    }
#endif

    // phase 21 scalar kernel: one work-group per (q-row, head); lws d-elements
    // per group; no SLM.  Plan is computed on the host and re-validated against
    // the real device limits before submitting.
    LaunchPlan plan;
    std::string plan_err;
    if (!bf16_flash_launch_plan(S, H, D, cfg.causal, cfg.output_f16, attn_scale,
                                &plan, &plan_err)) {
        return {};
    }
    int32_t lws = plan.lws;
    {
        const auto dev = q.get_device();
        const size_t max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
        if (static_cast<size_t>(lws) > max_wg) {
            lws = static_cast<int32_t>(max_wg < 64 ? max_wg : 64);
            lws = (lws / 8) * 8;
            if (lws < 8) lws = 8;
            if (static_cast<int64_t>(S) * H * lws > kMaxWorkItems) lws = 8;
        }
        if (static_cast<int64_t>(S) * H * lws > kMaxWorkItems) return {};
    }
    const int64_t gws = static_cast<int64_t>(S) * H * lws;
    if (gws <= 0 || gws > kMaxWorkItems) return {};
    const bool causal = cfg.causal;
    const bool output_f16 = cfg.output_f16;
    __hip_bfloat16* outp = static_cast<__hip_bfloat16*>(out);
    return q.submit([&](handler& cgh) {
        cgh.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(gws)), range<1>(static_cast<size_t>(lws))),
            [=](nd_item<1> it) {
                bf16_flash_kernel_scalar(q_bf16, q_stride, k_bf16, k_stride,
                                         v_bf16, v_stride, outp, out_stride,
                                         S, H, D, attn_scale, causal, output_f16,
                                         lws, it);
            });
    });
}

}  // namespace xpu_bf16_attn
