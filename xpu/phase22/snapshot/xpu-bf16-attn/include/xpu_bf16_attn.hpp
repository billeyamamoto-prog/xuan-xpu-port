// xpu_bf16_attn.hpp — Ref2VA 高精度 bf16 attention for Intel XPU (SYCL).
//
// Flash attention: bf16 Q/K/V input, f32 QK dot + f32 online softmax + f32 PV
// accumulation, bf16 (optionally f16) output. Designed to replace the f16 omni
// sidecar (relL2 ~8.2e-3) and the slow dense_fast v1 (255 s/forward) with a
// numerically stable, tiled kernel (no NaN like dense_fast32 v2).
//
// Design mirrors xuan's attn_dense_wmma.hip (Apache-2.0) layout conventions
// (bf16 [S, H, D] row-major) but targets Intel XMX bf16 16x16x16 / 32x64x32.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_bf16_attn {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Bf16AttnConfig {
    int32_t D = 128;                 // head dimension
    int32_t block_q = 64;            // Q tile tokens (tune on B70: 64/128)
    int32_t block_kv = 64;           // KV tile tokens
    bool causal = true;              // DiT self-attention is causal
    bool output_f16 = false;         // false -> bf16 output, true -> _Float16 output
    float attn_scale = 0.0f;         // if 0, use 1/sqrt(D)
    bool use_xmx = false;            // use XMX joint_matrix fast path (B70 only);
                                     // falls back to scalar SYCL when false or
                                     // when XMX is unavailable / fails
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// Single fused flash-attention launch per attention call.
//
//   q,k,v : [S, H, D] bf16, row-major, device pointers
//   out   : [S, H, D] bf16 (or _Float16 if output_f16), device pointer
//
// Returns a SYCL event; caller waits/syncs. All host pointers are only used to
// compute offsets — kernels see device pointers only.
//
// Total work-items per launch <= 98,304 (workgroup count capped at 384 @ 256
// thread/WG); each workgroup loops over multiple q-tiles.
sycl::event launch_attn_bf16_flash_xpu(
    queue& q,
    const __hip_bfloat16* q_bf16, int64_t q_stride,
    const __hip_bfloat16* k_bf16, int64_t k_stride,
    const __hip_bfloat16* v_bf16, int64_t v_stride,
    void* out, int64_t out_stride,          // __hip_bfloat16* or _Float16*
    int32_t S, int32_t H, int32_t D,
    float attn_scale,
    const Bf16AttnConfig& cfg = Bf16AttnConfig{});

// ---------------------------------------------------------------------------
// Phase 21: host-side launch plan (no device touch, CPU-auditable).
// ---------------------------------------------------------------------------
// The scalar flash kernel is a plain nd_range<1> with NO SLM and NO barrier:
// one work-group per (q-row, head) output row, lws work-items per group (each
// work-item owns the d-elements d0, d0+lws, ...; D <= 128).  `slm_bytes` is 0.
// `ok` is false (and err, if given, explains) when the shape cannot be launched
// inside the 98,304 work-item cap or the D <= 128 scalar limit.
struct LaunchPlan {
    bool ok = false;
    int32_t lws = 0;          // work-group size actually planned
    int32_t rows = 0;         // S * H  (one work-group per row)
    int64_t gws = 0;          // lws * rows  (<= 98,304)
    int64_t work_items = 0;   // == gws
    int64_t slm_bytes = 0;    // 0 for the scalar kernel
    int32_t shared_wg = 1;    // work-groups share one output row
    bool causal = false;
    bool output_f16 = false;
    float attn_scale = 0.0f;
};

bool bf16_flash_launch_plan(int32_t S, int32_t H, int32_t D, bool causal,
                            bool output_f16, float attn_scale,
                            LaunchPlan* plan, std::string* err);

bool bf16_flash_launch_plan(int32_t S, int32_t H, int32_t D, bool causal,
                            bool output_f16, float attn_scale, LaunchPlan* plan);

// Worst-case device bytes for (S, H, D) — activation input+output only; no
// extra SxS matrix. Caller can size its VMM pool with this.
size_t bf16_flash_workspace_bytes(int32_t S, int32_t H, int32_t D,
                                  const Bf16AttnConfig& cfg);

// ---------------------------------------------------------------------------
// Unit-testable host math (pure C++20, no GPU): reference online softmax for
// parity comparison on the host.
// ---------------------------------------------------------------------------
void bf16_flash_reference_f32(
    const __hip_bfloat16* q, const __hip_bfloat16* k, const __hip_bfloat16* v,
    float* out, int32_t S, int32_t H, int32_t D, float attn_scale, bool causal);

}  // namespace xpu_bf16_attn
