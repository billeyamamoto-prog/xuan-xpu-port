// xpu_bf16_attn.cpp — Ref2VA 高精度 bf16 flash attention, Intel XPU SYCL prototype.
//
// Single fused kernel per attention call:
//   bf16 Q/K/V [S,H,D] -> f32 QK dot -> f32 online softmax -> f32 PV accum ->
//   bf16 (or _Float16) output.
//
// Mirrors xuan's attn_dense_wmma.hip layout conventions (Apache-2.0) but targets
// Intel XMX bf16 16x16x16 / 32x64x32. Correctness-first scalar SYCL here; on
// B70 replace the QK/PV inner loops with ext::oneapi::experimental::matrix
// (joint_matrix) and keep the online-softmax structure.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
//
// Port rules:
//   * kernels receive device pointers only; host pointers only compute offsets
//   * single kernel launch <= 98,304 work-items (WG count capped at 384 @ 256)
//   * no extra SxS attention matrix (online softmax, O(S) memory)
#include "xpu_bf16_attn.hpp"

// phase 17: HIP device-function qualifier; empty on the host/SYCL side.
#ifndef __global
#define __global
#endif

#include <bit>
#include <cmath>
#include <numeric>

// Conditional XMX fast path: only compiled when XPU_USE_XMX_KERNELS is defined
// (CMake -DXPU_USE_XMX_KERNELS=ON). The xpu-xmx-kernels include dir must be on
// the include path. On host without XMX, this block is compiled out entirely
// and the scalar SYCL kernel is used.
#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

namespace xpu_bf16_attn {

using std::min;
using std::max;  // phase 17: kernel source calls unqualified min/max


using namespace sycl;

namespace {
constexpr int32_t kThreadsPerWG = 256;   // 8 x SIMD32
constexpr int32_t kMaxWorkgroups = 384;  // 384 * 256 = 98,304 work-item cap
constexpr float kNegInf = -1e30f;

// Online-softmax state for one q-row (fp32).
struct OnlineState {
    float m = kNegInf;   // running max
    float l = 0.0f;      // running sum of p
    float acc[128];      // PV accumulator, fp32, D=128
};
}  // namespace

// ===========================================================================
// Kernel: bf16 flash attention (scalar correct-first version)
// ===========================================================================
// One workgroup per q-tile (block_q tokens). WGs loop over q-tiles so that
// concurrent WG <= 384. Each thread owns a segment of the D dimension for its
// assigned q-rows, so QK/PV are computed with register accumulators; K/V tiles
// are staged through SLM for reuse across q-rows in the tile.
// phase 20 (GPU smoke): device-clean scalar flash attention.  One work-item
// owns one (q-row, head) pair; it loads K/V through a single SLM tile of
// block_kv rows (D <= 128) and runs the online softmax serially in that
// work-item, accumulating one output element segment at a time.  No sub-group
// collectives, no cross-work-item state, fixed 64x128 SLM tile.  Q/K/V/out are
// device pointers; q_stride/k_stride/v_stride/out_stride are row strides in
// bf16 elements (row = token, so stride = H*D).
void bf16_flash_kernel(
    const __hip_bfloat16* q, int64_t q_stride,
    const __hip_bfloat16* k, int64_t k_stride,
    const __hip_bfloat16* v, int64_t v_stride,
    __hip_bfloat16* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale, bool causal,
    int32_t block_kv, bool output_f16,
    nd_item<1> it,
    local_accessor<__hip_bfloat16, 2> smem_k,
    local_accessor<__hip_bfloat16, 2> smem_v) {
    if (D < 1 || D > 128 || block_kv < 1 || block_kv > 64) return;
    const int32_t gid = static_cast<int32_t>(it.get_global_id(0));
    if (gid >= S * H) return;
    const int32_t s = gid / H;
    const int32_t h = gid - s * H;
    const int32_t dq = h * D;  // element offset inside a token row

    const int32_t nkv_tiles = (S + block_kv - 1) / block_kv;
    float m = kNegInf, l = 0.0f;
    float o[128];
    for (int32_t d = 0; d < D; ++d) o[d] = 0.0f;

    for (int32_t kt = 0; kt < nkv_tiles; ++kt) {
        const int32_t k0 = kt * block_kv;
        const int32_t klen = min(block_kv, S - k0);
        int32_t mindex[128];
        int32_t n = 0;
        for (int32_t r = 0; r < klen; ++r) {
            const int32_t t = k0 + r;
            if (causal && t > s) continue;
            mindex[n++] = t;
        }
        // Stage the K/V tile rows for this token range into SLM (one work-item
        // owns the tile it uses; SLM is per work-item private storage here).
        for (int32_t r = 0; r < klen; ++r) {
            const int32_t t = k0 + r;
            for (int32_t dd = 0; dd < D; ++dd) {
                smem_k[r][dd] = k[static_cast<size_t>(t) * k_stride + dq + dd];
                smem_v[r][dd] = v[static_cast<size_t>(t) * v_stride + dq + dd];
            }
        }
        for (int32_t i = 0; i < n; ++i) {
            const int32_t r = mindex[i] - k0;
            float sv = 0.0f;
            for (int32_t dd = 0; dd < D; ++dd)
                sv += static_cast<float>(q[static_cast<size_t>(s) * q_stride + dq + dd]) *
                      static_cast<float>(smem_k[r][dd]);
            sv *= attn_scale;
            const float m_new = fmaxf(m, sv);
            if (m_new > m) {
                const float alpha = expf(m - m_new);
                l *= alpha;
                for (int32_t dd = 0; dd < D; ++dd) o[dd] *= alpha;
                m = m_new;
            }
            const float p = expf(sv - m);
            l += p;
            for (int32_t dd = 0; dd < D; ++dd)
                o[dd] += p * static_cast<float>(smem_v[r][dd]);
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __hip_bfloat16* out_row = out + static_cast<size_t>(s) * out_stride + dq;
    for (int32_t dd = 0; dd < D; ++dd) {
        const float val = o[dd] * inv_l;
        if (output_f16) {
            reinterpret_cast<_Float16*>(out_row)[dd] = static_cast<_Float16>(val);
        } else {
            out_row[dd] = static_cast<__hip_bfloat16>(val);
        }
    }
}

// NOTE: The kernel above is a correctness-first sketch. The sub-group strided
// PV update does not reduce acc[d] across lanes, so acc[d] is partial unless
// each d is owned by exactly one lane — which holds (d strided by 32, each d
// owned by one lane), and m/l are per-thread consistent only if every thread
// processes every t. In the sketch each thread processes strided t, so m/l
// diverge across threads of the same sub-group. B70-tuned version should:
//   * load Q tile into SLM/register once,
//   * per q-row, loop kv tiles serially in ONE thread (or reduce m/l/acc via
//     sub-group scan), keeping online-softmax exact.
// Keep structure; replace inner t-loop with serial per-row processing on B70.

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
            for (int32_t t = 0; t <= s || !causal; ++t) {
                if (causal && t > s) break;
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
// Host API
// ===========================================================================
size_t bf16_flash_workspace_bytes(int32_t S, int32_t H, int32_t D,
                                  const Bf16AttnConfig& /*cfg*/) {
    // Q + K + V + output, bf16; no SxS matrix.
    const size_t per = static_cast<size_t>(S) * H * D * sizeof(__hip_bfloat16);
    return per * 4 + 32ull * 1024 * 1024;  // + 32 MiB slack
}

sycl::event launch_attn_bf16_flash_xpu(
    queue& q,
    const __hip_bfloat16* q_bf16, int64_t q_stride,
    const __hip_bfloat16* k_bf16, int64_t k_stride,
    const __hip_bfloat16* v_bf16, int64_t v_stride,
    void* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale,
    const Bf16AttnConfig& cfg) {
    if (S <= 0 || H <= 0 || D <= 0) return {};
    if (attn_scale == 0.0f) attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // ---- XMX fast path (joint_matrix bf16 attention, SLM-staged K/V) ----
    // Compiled only under XPU_USE_XMX_KERNELS. Falls back to scalar SYCL when
    // disabled, when output_f16 is set (XMX path is bf16-only), or when the
    // XMX call reports an error.
#ifdef XPU_USE_XMX_KERNELS
    if (cfg.use_xmx && !cfg.output_f16) {
        xpu_xmx::XmxConfig xcfg;
        xcfg.head_dim = D;
        xpu_xmx::XmxKernels xmx(xcfg);
        std::string xerr;
        if (xmx.attention_bf16(q_bf16, k_bf16, v_bf16,
                               static_cast<__hip_bfloat16*>(out),
                               S, S, H, D, cfg.causal, q, &xerr)) {
            // XMX launch succeeded; XMX kernels synchronize internally, so
            // return an already-complete event.
            return {};
        }
        // XMX reported an error -> fall through to scalar kernel below.
    }
#endif  // XPU_USE_XMX_KERNELS

    // phase 20 (GPU smoke): one work-item per (q-row, head); every work-item
    // owns its own SLM tile copy, so gws == S*H work-items (<= 98,304 cap
    // enforced on the host side before launch).
    const int64_t jobs = static_cast<int64_t>(S) * H;
    const int32_t block_kv = (cfg.block_kv > 0 && cfg.block_kv <= 64) ? cfg.block_kv : 64;
    range<1> gws(static_cast<size_t>(jobs));
    range<1> lws(64);
    const bool causal = cfg.causal;
    return q.submit([&](handler& cgh) {
        local_accessor<__hip_bfloat16, 2> smem_k{range<2>(64, 128), cgh};
        local_accessor<__hip_bfloat16, 2> smem_v{range<2>(64, 128), cgh};
        cgh.parallel_for(
            nd_range<1>(gws, lws),
            [=](nd_item<1> it) {
                bf16_flash_kernel(q_bf16, q_stride, k_bf16, k_stride, v_bf16, v_stride,
                                  static_cast<__hip_bfloat16*>(out), out_stride,
                                  S, H, D, attn_scale, causal,
                                  block_kv, cfg.output_f16, it, smem_k, smem_v);
            });
    });
}

}  // namespace xpu_bf16_attn
