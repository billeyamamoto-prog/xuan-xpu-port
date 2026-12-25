// dit_perf_opt.hpp — DiT KV/MLP/other-op + weight-resident performance optimization
// (Intel XPU / Arc B70, oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL).
//
// Targets the Phase-52 measured per-step forward split (S=37,740, 1344×768 124f,
// 8-step res_multistep, warm):
//   attention 16.947s (64.7%) — out of scope (xpu-bf16-attn / attention work)
//   kv          3.526s (13.5%)  — IN SCOPE: fused KV projection
//   mlp         3.432s (13.1%)  — IN SCOPE: fused MLP SwiGLU
//   embed       0.177s (0.7%)   — IN SCOPE: embed/final optimization (minor)
//   upload      0.039s (0.1%)   — IN SCOPE: pinned staging reuse (minor)
//   final       0.082s (0.3%)   — IN SCOPE: final layer optimization (minor)
//   other        ~2s (7.6%)     — IN SCOPE: chunk-loop + sync reduction
//   weight load  9.2s / run     — IN SCOPE: weight-resident / preload / stage reuse
//
// Mirrors xuan src/models/h3/h3_block.cpp (KV pass, MLP pass, FinalLayer) and
// src/kernels/ (qkv GEMM, SwiGLU, ConvRot, gated residual) as our own SYCL
// kernels + host C++20 reference. Additive only: existing dense/p10 DiT path,
// tokenizer/TE/VAE/CFG/ABI/LoRA untouched. Fused kernels selected via runtime
// toggle (use_fused_kv / use_fused_mlp / weight_resident); fail-closed fallback
// to the validated path when XMX/dnnl unavailable or validation fails.
//
// Public information only; Apache-2.0; derivative of xuan's DiT design facts.
// No ComfyUI code copied; no private files/keys/personal data.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here; NOT compiled here. SYCL device
// bodies are parallel work-group + SLM reduction prototypes for fill-in on B70.
// Host C++20 reference compiles standalone with g++ -std=c++20. Label:
// "not compiled here".
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel launch <= 98,304 work-items; SLM <= 131072 bytes per
// workgroup; workspace bounds checked before allocation; VRAM < 28 GiB target
// (weight-resident budget counted); fail-closed on any violation.
// Fused toggles (use_fused_kv/use_mlp/use_final) default OFF: validated path
// bit-identical. Enable only after B70 device-body compile + relL2 gate passes.
//
// H3 checkpoint constants (from src/p5_dit_run.cpp, public architecture facts):
//   HIDDEN=5376, HEADS=56, HDIM=128, INNER=HEADS*HDIM=7168,
//   QKV_COMBINED=3*INNER=21504, FFN=14336, FC1_COMBINED=2*FFN=28672,
//   NLAYERS=50, ADALN_N=96768 (6*3*HIDDEN), ROT_DIM=96 (half_rot=48).
// NOTE: INNER/FFN here are the per-projection dims; qkv/fc1 checkpoint tensors
// store the combined 3x/2x form (21504 / 28672 rows).

#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_dit_perf_opt {

using namespace sycl;

// ---------------------------------------------------------------------------
// SYCL bfloat16 / f16 types (oneAPI). On B70 these map to XMX-native types.
// Aliases match the p10_long_dit.cpp / p5_dit_run.cpp convention:
//   sycl::ext::oneapi::bfloat16  and  sycl::half
// ---------------------------------------------------------------------------
using __hip_bfloat16 = sycl::ext::oneapi::bfloat16;
using __hip_half = sycl::half;

// ---------------------------------------------------------------------------
// Safety constants
// ---------------------------------------------------------------------------

static constexpr int32_t kMaxWorkItemsPerLaunch = 98304;   // port work-item cap
static constexpr size_t kMaxSlmBytes = 131072;             // SLM per workgroup
static constexpr size_t kVramBudgetBytes = 28ULL * 1024 * 1024 * 1024;  // 28 GiB

// ---------------------------------------------------------------------------
// oneDNN/XMX int8 GEMM (validated p10/p5 dense path).
//
// Declared extern "C" so the fused module can call the oneDNN-backed
// `xpu_i8_gemm_bf16` from `xpu/src/xpu_i8_gemm.cpp` WITHOUT modifying any
// xpu/ file.  The definition lives in p10/p5 build (oneAPI oneDNN); this
// module only provides the declaration.  On hosts without oneDNN the symbol
// is unresolved but never referenced (fused toggles default off, and the
// host preflight runs ref_* on host arrays only).
//
//   out[M,N] = bf16_rne( (a[M,K] int8  @  w[N,K] int8^T) * a_scale[M] * w_scale[N] )
//   FP32 accumulation via XMX dot; single bf16 RNE output cast.
//   w_scale_scalar==0 => w_scale is per-row [N]; !=0 => single f32 scalar.
//   bias/res_scale optional (nullptr OK).
// ---------------------------------------------------------------------------
// PHASE66: a C linkage declaration cannot carry a SYCL type (it has no C
// language linkage); the extern "C" is on the symbol itself, declared inside
// namespace xpu_dit_perf_opt with C language linkage, exactly matching
// xpu/src/xpu_i8_gemm.cpp's definition.
extern "C" int xpu_i8_gemm_bf16(
    const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
    const float* w_scale, int w_scale_scalar, const float* bias,
    const float* res_scale, void* out_bf16,
    int64_t M, int64_t K, int64_t N,
    sycl::queue* q, const char** impl_out);

// PHASE67: f32-output variant of the same oneDNN/XMX int8 GEMM (s8 x s8 ->
// f32, FP32 accumulation via XMX dot, per-row/per-col scales).  Same symbol
// signature as the definition in xpu/src/xpu_i8_gemm.cpp (which also carries
// the bf16/f16 entry points); C linkage is on the symbol itself, declared here
// inside namespace xpu_dit_perf_opt.  The fused MLP fc1 GEMM uses this (see
// DitPerfOptConfig::f32_fc1_output) so the SwiGLU epilogue sees the unrounded
// f32 fc1 result, matching the f32 host reference; fc2 keeps the bf16 output.
//   out[M,N] = (a[M,K] int8 @ w[N,K] int8^T) * a_scale[M] * w_scale[N]
extern "C" int xpu_i8_gemm_f32(
    const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
    const float* w_scale, int w_scale_scalar, const float* bias,
    float* out_f32, int64_t M, int64_t K, int64_t N,
    sycl::queue* q, const char** impl_out);

// PHASE68 (profiling only): oneDNN primitive-cache counters of xpu_i8_gemm.cpp
// (hit/miss/entries).  Used by the opt-in P66_PROFILE_VERBOSE=1 per-call log
// to attribute each xpu_i8_gemm_* call wall ms to primitive creation (miss,
// JIT compile jit:gemm:any) vs cached execute; definition in xpu_i8_gemm.cpp
// (symbol xpu_i8_gemm_stats; unchanged file).
extern "C" void xpu_i8_gemm_stats(int64_t* hits, int64_t* misses, int64_t* entries);

// ---------------------------------------------------------------------------
// H3 / MiniMax-H3 DiT dimension constants (public architecture facts, p5/p10)
// ---------------------------------------------------------------------------

static constexpr int32_t kHidden = 5376;     // DiT hidden dim
static constexpr int32_t kHeads = 56;        // attention heads
static constexpr int32_t kHeadDim = 128;     // head dim
static constexpr int32_t kInner = 7168;      // per-q/k/v proj dim = HEADS*HDIM
static constexpr int32_t kQkvCombined = 21504; // 3*kInner (qkv checkpoint tensor rows)
static constexpr int32_t kFfn = 14336;       // fc1 intermediate dim
static constexpr int32_t kFc1Combined = 28672; // 2*kFfn (fc1 gate+up checkpoint rows)
static constexpr int32_t kNlayers = 50;      // DiT block count
static constexpr int32_t kAdalnN = 96768;    // 6*3*HIDDEN adaln GEMV rows
static constexpr int32_t kRotDim = 96;       // RoPE rot dim (half_rot=48)
static constexpr int32_t kConvrotGroup = 256; // ConvRot group (64 or 256)

// ---------------------------------------------------------------------------
// Configuration (runtime toggles, all additive / opt-in)
// ---------------------------------------------------------------------------

struct DitPerfOptConfig {
    int32_t hidden = kHidden;
    int32_t heads = kHeads;
    int32_t head_dim = kHeadDim;
    int32_t inner = kInner;
    int32_t ffn = kFfn;
    int32_t convrot_group = kConvrotGroup;   // 64 or 256

    // Runtime toggles (opt-in; default false => validated path untouched).
    bool use_fused_kv = false;               // fused KV projection (prologue+GEMM+QK)
    bool use_fused_mlp = false;              // fused MLP SwiGLU (fc1+SwiGLU+fc2+res)
    bool use_fused_final = false;            // fused final layer (modulate+proj)
    bool weight_resident = false;            // keep weights on device across runs
    bool use_xmx_gemm = true;                // use oneDNN/XMX int8 GEMM for fused GEMM
                                             // (fast hardware path; requires oneDNN lib).
                                             // false => scalar SYCL GEMM (slow, ref only).
    // PHASE67: fc1 GEMM f32 output (xpu_i8_gemm_f32, dst f32) -> the MLP
    // epilogue reads f32 fc1 values (no intermediate bf16 cast), matching the
    // f32 host reference (ref_mlp_swiglu).  Only consulted when
    // use_xmx_gemm == true; the fc2 GEMM keeps the bf16 output (the delta is
    // bf16 in both the device path and the host reference).  Default true;
    // P67_F32_FC1_OUT=0 (or --bf16-fc1) reverts to the p66 bf16 fc1 output.
    bool f32_fc1_output = true;
    bool pinned_staging_reuse = false;       // reuse pinned staging buffer across runs

    int32_t chunk_rows = 8192;               // row chunk for long sequences (S=37,740)

    // Fail-closed: if true, any validation failure aborts instead of falling
    // back to the validated path. Recommended true for production.
    bool fail_closed = true;
};

// ---------------------------------------------------------------------------
// Per-layer weight views (INT8 ConvRot, same layout as p5 BlockWeights)
//   wqkv [QKV_COMBINED, hidden] int8  + scale [QKV_COMBINED] f32   (combined q+k+v)
//   wo   [hidden, kInner] int8        + scale [kInner] f32         (out_proj)
//   wfc1 [FC1_COMBINED, hidden] int8  + scale [FC1_COMBINED] f32   (combined gate+up)
//   wfc2 [hidden, kFfn] int8          + scale [kFfn] f32           (down_proj)
//   norms: n1,n2 [hidden] bf16; qn,kn [kHeadDim] bf16
//   adaln: aw [kAdalnN,8] f16, ab [kAdalnN] f16  (per block)
// ---------------------------------------------------------------------------

struct ConvRotWeight {
    const int8_t* weight = nullptr;   // device INT8 [N, K] (ConvRot basis)
    const float* scale = nullptr;     // device f32 [N] per-row scale
    int32_t N = 0, K = 0;
};

struct DitLayerWeights {
    ConvRotWeight wqkv;   // qkv_proj  [QKV_COMBINED, hidden]
    ConvRotWeight wo;     // out_proj  [hidden, kInner]
    ConvRotWeight wfc1;   // fc1       [FC1_COMBINED, hidden]
    ConvRotWeight wfc2;   // fc2       [hidden, kFfn]
    // FIX 2: the fused KV/MLP wrappers reproduce the validated prologue, which
    // needs the norm weights (BlockWeights n1/n2 [hidden] bf16) and the QK
    // norm weights (qn/kn [head_dim] bf16). All null-able; launch_* fail
    // closed when a needed one is missing.
    const __hip_bfloat16* n1 = nullptr;   // [hidden] bf16 (pre-attn RMSNorm)
    const __hip_bfloat16* n2 = nullptr;   // [hidden] bf16 (pre-MLP RMSNorm)
    const __hip_bfloat16* qn = nullptr;   // [head_dim] bf16 (QK norm, Q)
    const __hip_bfloat16* kn = nullptr;   // [head_dim] bf16 (QK norm, K)
};

// ---------------------------------------------------------------------------
// Top-level (non-per-block) DiT weights (DitWeights in p5_dit_run.cpp)
// ---------------------------------------------------------------------------

struct DitTopLevelWeights {
    const float* ttable = nullptr;             // [1025, 8] f32
    const __hip_bfloat16* final_norm = nullptr;// [hidden] bf16
    const __hip_half* final_aw = nullptr;      // [FINAL_N, 8] f16  (FINAL_N=2*HIDDEN=10752)
    const __hip_half* final_ab = nullptr;      // [FINAL_N] f16
    const float* video_out_w = nullptr;        // [VIDEO_OUT, hidden] f32  (VIDEO_OUT=96)
    const float* video_out_b = nullptr;        // [VIDEO_OUT] f32
    const float* audio_out_w = nullptr;        // [AUDIO_OUT, hidden] f32  (AUDIO_OUT=32)
    const float* audio_out_b = nullptr;        // [AUDIO_OUT] f32
};

// ---------------------------------------------------------------------------
// WeightResident — load DiT block weights once to device, keep resident across
// runs (avoids the ~9.2 s / run re-open measured in Phase 52).
//
// stage_once(queue, layers, device_buffer, bytes): single pinned-staging H2D
// copy of all layer weights into caller's device buffer; subsequent runs reuse
// the resident buffer (no reload). release() frees the device buffer.
//
// estimate_weights_bytes() returns DiT block-weight bytes (INT8 weights +
// per-row f32 scales + bf16 norms + f16 adaln aw/ab) for nlayers blocks.
//   layer_only   = 50 blocks only              (~18.0 GiB)
//   inclusive    = layer-only + top-level      (~18.0 GiB + ~3 MiB)
// Activation workspace (ActWs in p5) is caller-managed and NOT included here;
// call check_workspace_budget(weights + workspace + headroom, budget) before
// allocation. Fail-closed on null buffer / insufficient bytes / missing weights.
// NOTE (review3 FIX6): p6 weights are already resident (view-only; no copy,
// no allocation). stage_once here validates the ~18 GiB budget against
// kVramBudgetBytes (28 GiB); it does NOT allocate a second buffer.
// ---------------------------------------------------------------------------

class WeightResident {
public:
    WeightResident() = default;
    ~WeightResident() = default;
    WeightResident(const WeightResident&) = delete;
    WeightResident& operator=(const WeightResident&) = delete;

    // Load all layer weights into device_buffer (single H2D via pinned staging).
    // device_buffer must be >= estimate_weights_bytes(nlayers). Fail-closed on
    // null buffer / insufficient bytes.
    bool stage_once(queue& q, const std::vector<DitLayerWeights>& layers,
                    void* device_buffer, size_t device_bytes, std::string* err = nullptr);

    bool is_resident() const noexcept { return resident_; }
    void release();

    // DiT block-weight bytes for nlayers blocks (INT8 weights + scales +
    // bf16 norms + f16 adaln aw/ab per block). layer_only=true excludes the
    // ~3 MiB top-level (ttable/final_norm/final_aw/ab/video_out/audio_out).
    static size_t estimate_weights_bytes(int32_t nlayers, bool layer_only = true);

    // Top-level (non-block) DiT weight bytes (~3 MiB).
    static size_t estimate_top_level_weights_bytes();

private:
    bool resident_ = false;
    void* resident_buffer_ = nullptr;
    size_t resident_bytes_ = 0;
    int32_t nlayers_ = 0;
};

// Per-block DiT weight bytes (INT8 weights + scales + norms + adaln).
static inline size_t per_block_weights_bytes() {
    size_t b = 0;
    // INT8 weights
    b += static_cast<size_t>(kQkvCombined) * kHidden;     // wqkv [21504,5376]
    b += static_cast<size_t>(kHidden) * kInner;           // wo   [5376,7168]
    b += static_cast<size_t>(kFc1Combined) * kHidden;     // wfc1 [28672,5376]
    b += static_cast<size_t>(kHidden) * kFfn;             // wfc2 [5376,14336]
    // per-row f32 scales (conservative: count the larger dim per matrix)
    b += static_cast<size_t>(kQkvCombined) * 4;           // wqkv scale
    b += static_cast<size_t>(kInner) * 4;                 // wo scale
    b += static_cast<size_t>(kFc1Combined) * 4;           // wfc1 scale
    b += static_cast<size_t>(kFfn) * 4;                   // wfc2 scale
    // bf16 norms
    b += 2ULL * kHidden * 2;                              // n1,n2 [hidden] bf16
    b += 2ULL * kHeadDim * 2;                             // qn,kn [head_dim] bf16
    // f16 adaln aw [AdalnN,8] + ab [AdalnN]
    b += static_cast<size_t>(kAdalnN) * 8 * 2;
    b += static_cast<size_t>(kAdalnN) * 2;
    return (b + 4095) & ~4095ULL;
}

// ---------------------------------------------------------------------------
// Fused KV projection (per row chunk).
//
// Replaces the separate sequence:
//   prologue(RMSNorm+AdaLN+ConvRot+quant) -> qkv GEMM -> QK RMSNorm+RoPE ->
//   gather q/k/v to f16 KV buffers
// with fewer kernel launches and less activation DRAM traffic.
//
// CONTRACT (review3): mod tables are PER-UNIQUE-T tables [M*3, hidden]; row r
// uses row mod_row[row_offset + r] of each table; mod_row < 0 -> quantized
// zeros (validated ref convention). gate_msa is NOT applied here — the
// validated path applies the gate to the attention output
// (gated_residual_p5), never to the GEMM input. K gets QK-RMSNorm (kn) +
// RoPE exactly like Q. V is pre-scaled by vscale (P10_VSCALE). eps is the
// p10 EPS (1e-5).
//
// Input : x_chunk [R, hidden] bf16 (device), layer weights, mod params
// Output: q [R, QKV_COMBINED/3] f16 (device) [actually q rows only],
//         k/v appended to persistent KV [Sp, kInner] f16
// ---------------------------------------------------------------------------

struct FusedKvResult {
    bool ok = false;
    std::string err;
    int64_t kernel_launches = 0;
    double elapsed_ms = 0.0;
    // PHASE66: count of SYCL-row launcher entries (prologue + RoPE launches;
    // the oneDNN GEMM path is one xpu_i8_gemm_bf16 call per row tile and
    // kMaxLaunchesGuard chunks per call, see xmx_rc) and the first non-zero
    // xpu_i8_gemm_bf16 return code (0 = all GEMM calls succeeded).
    int64_t rope_launches = 0;
    int64_t xmx_gemm_calls = 0;
    int xmx_rc = 0;
    // PHASE66 (opt-in, P66_PROFILE=1 env): accumulated ms of the row-level
    // stages (prologue SYCL / xmx GEMM / RoPE SYCL).  Zero when profiling off.
    double prof_prologue_ms = 0.0;
    double prof_gemm_ms = 0.0;
    double prof_rope_ms = 0.0;
    // PHASE66: oneDNN impl_info_str of the last GEMM primitive (for the log).
    std::string gemm_impl;
};

bool launch_fused_kv_projection(
    queue& q,
    const __hip_bfloat16* x_chunk,        // [R, hidden] bf16 device
    const DitLayerWeights& w,             // layer weights incl. n1/qn/kn
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    // [M*3, hidden] AdaLN tables (device)
    const int32_t* mod_row,               // [S] per-row table index (device)
    const float* cosf, const float* sinf, // [R, rot_dim/2] RoPE tables
    __hip_half* q_out,                    // [R, kInner] f16 device (q rows)
    __hip_half* k_persistent,             // [Sp, kInner] f16 device (KV buffer)
    __hip_half* v_persistent,             // [Sp, kInner] f16 device (KV buffer)
    int32_t R, int32_t S, int32_t Sp,     // chunk rows, total seq, padded seq
    int32_t row_offset,                   // global row base for this chunk
    float vscale,                         // V pre-scale (P10_VSCALE)
    const DitPerfOptConfig& cfg,
    FusedKvResult* result = nullptr);

// ---------------------------------------------------------------------------
// Fused MLP SwiGLU (per row chunk).
//
// Replaces the separate sequence:
//   prologue(RMSNorm+AdaLN+ConvRot+quant) -> fc1 GEMM -> SwiGLU+ConvRot+quant ->
//   fc2 GEMM -> gated residual
// with fused gate/up GEMM + SwiGLU epilogue + down_proj GEMM + residual.
//
// CONTRACT (review3): delta_out is the PURE MLP delta (fc2 output) WITHOUT
// the gated residual — the caller applies the validated per-row gated
// residual (x[m] += delta[m] * gate_table[mod_row[m]]) exactly like
// gated_residual_p5. mod tables are per-row [M*3, hidden], indexed by
// mod_row[row_offset + r]; mod_row < 0 -> quantized zeros. gate_mlp is
// passed as the per-row table + mod_row.
//
// Input : x_chunk [R, hidden] bf16 (device), layer weights, mod params
// Output: delta [R, hidden] bf16 (device) — added to x via gated residual
// ---------------------------------------------------------------------------

struct FusedMlpResult {
    bool ok = false;
    std::string err;
    int64_t kernel_launches = 0;
    double elapsed_ms = 0.0;
    // PHASE66: see FusedKvResult (prologue/epilogue SYCL launches; xmx GEMM
    // calls and first rc; optional stage profile ms; last GEMM impl string).
    int64_t epilogue_launches = 0;
    int64_t xmx_gemm_calls = 0;
    int xmx_rc = 0;
    double prof_prologue_ms = 0.0;
    double prof_gemm_ms = 0.0;
    double prof_epilogue_ms = 0.0;
    std::string gemm_impl;
};

bool launch_fused_mlp_swiglu(
    queue& q,
    const __hip_bfloat16* x_chunk,        // [R, hidden] bf16 device
    const DitLayerWeights& w,             // layer weights incl. n2
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    // [M*3, hidden] AdaLN tables (device)
    const int32_t* mod_row,               // [S] per-row table index (device)
    __hip_bfloat16* delta_out,            // [R, hidden] bf16 device (pure delta)
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg,
    FusedMlpResult* result = nullptr);

// ---------------------------------------------------------------------------
// Fused final layer (per chunk).
//
// Replaces: modulate(fp32) -> 96/32-wide fp32 linear per chunk -> output.
//
// Input : x_chunk [R, hidden] f32 (device, post-residual)
// Output: out [R, out_dim] f32 (device)
// ---------------------------------------------------------------------------

struct FusedFinalResult {
    bool ok = false;
    std::string err;
    int64_t kernel_launches = 0;
    double elapsed_ms = 0.0;
};

bool launch_fused_final_layer(
    queue& q,
    const float* x_chunk_f32,             // [R, hidden] f32 device
    const float* final_mod_w, const float* final_mod_b,  // [hidden]
    const float* proj_w, const float* proj_b,            // [out_dim, hidden]
    float* out_f32,                       // [R, out_dim] f32 device
    int32_t R, int32_t hidden, int32_t out_dim,
    const DitPerfOptConfig& cfg,
    FusedFinalResult* result = nullptr);

// ---------------------------------------------------------------------------
// Fused final layer for p10: exact bf16 modulate + per-target-row fp32 linear.
//
// Replaces p10_final_layer's two launches per chunk:
//   launch_final_modulate(x, norm_w, raw_adaln, final_mod_row, mod_buf, ...)
//   gather mod_buf rows -> [n, hidden] f32
//   launch_final_linear(h, video_out_w/audio_out_w, bias, out, n, HIDDEN, OUT)
// with the exact same math/rounding (bit-aligned with launch_final_modulate /
// launch_final_linear):
//   modulate: norm_bf16 = bf16(bf16(v*rstd)*bf16(wf)); sc_bf16 = bf16(1+scale);
//             prod = bf16(norm_bf16*sc_bf16); res = bf16(prod+shift)   [f32 out]
//   linear:   out[n] = bias[n] + sum_k h[k]*w[n,k]   (f32 accumulate)
// ---------------------------------------------------------------------------

struct FusedFinalModulateResult {
    bool ok = false;
    std::string err;
    int64_t kernel_launches = 0;
    double elapsed_ms = 0.0;
};

bool launch_fused_final_modulate_linear(
    queue& q,
    const __hip_bfloat16* x,               // [rows, hidden] bf16 device
    const __hip_bfloat16* norm_w,          // [hidden] bf16 device (final_norm)
    const float* raw_adaln,                // [M, 2*hidden] f32 device (= shift|scale per unique t)
    const int32_t* final_mod_row,          // [rows] i32 device (-1 => text row, zeroed)
    float* mod_out,                        // [rows, hidden] f32 device
    int32_t rows, int32_t hidden, float eps,
    const DitPerfOptConfig& cfg,
    FusedFinalModulateResult* result = nullptr);

bool launch_fused_final_gather_linear(
    queue& q,
    const float* mod_buf,                  // [rows, hidden] f32 device (modulate output)
    const int32_t* dlist,                  // [n] i32 device target row indices (device copy)
    int32_t base,                          // offset into dlist for this chunk
    int32_t n,                             // number of target rows in this chunk
    int32_t hidden,
    const float* wt,                       // [OUT, hidden] f32 device (video_out_w/audio_out_w)
    const float* bt,                       // [OUT] f32 device (bias, may be nullptr)
    float* out,                            // [n, OUT] f32 device
    int32_t OUT,
    const DitPerfOptConfig& cfg,
    FusedFinalResult* result = nullptr);

// ---------------------------------------------------------------------------
// Host C++20 reference implementations (parity oracle, no GPU).
// Same contracts as the device functions; used for validation and as the
// fallback body when SYCL is unavailable. Bit-aligned with xuan semantics.
// ---------------------------------------------------------------------------

bool ref_kv_projection(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    const float* cosf, const float* sinf,
    __hip_half* q_out, __hip_half* k_persistent, __hip_half* v_persistent,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset,
    float vscale,
    const DitPerfOptConfig& cfg, std::string* err = nullptr);

bool ref_mlp_swiglu(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    __hip_bfloat16* delta_out,            // PURE delta (no residual)
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg, std::string* err = nullptr);

bool ref_final_layer(
    const float* x_chunk_f32,
    const float* final_mod_w, const float* final_mod_b,
    const float* proj_w, const float* proj_b,
    float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim,
    std::string* err = nullptr);

bool ref_final_modulate_linear(
    const __hip_bfloat16* x,               // [rows, hidden] bf16
    const __hip_bfloat16* norm_w,          // [hidden] bf16
    const float* raw_adaln,                // [M, 2*hidden] f32
    const int32_t* final_mod_row,          // [rows] i32
    float* mod_out,                        // [rows, hidden] f32
    int32_t rows, int32_t hidden, float eps,
    std::string* err = nullptr);

bool ref_final_gather_linear(
    const float* mod_buf,                  // [rows, hidden] f32
    const int32_t* dlist,                  // [n] i32 target row indices
    int32_t base,                          // offset into dlist
    int32_t n,                             // number of target rows
    int32_t hidden,
    const float* wt,                       // [OUT, hidden] f32
    const float* bt,                       // [OUT] f32 (may be nullptr)
    float* out,                            // [n, OUT] f32
    int32_t OUT,
    std::string* err = nullptr);

// ---------------------------------------------------------------------------
// Workspace bounds (host, pure C++20). Report worst-case bytes BEFORE allocation
// so the caller can check VRAM < 28 GiB and fail-closed on overflow.
// ---------------------------------------------------------------------------

size_t kv_workspace_bytes(int32_t R, int32_t hidden, int32_t inner);
size_t mlp_workspace_bytes(int32_t R, int32_t hidden, int32_t ffn);
size_t final_workspace_bytes(int32_t R, int32_t hidden, int32_t out_dim);

// Validate that a proposed workspace fits within the budget (fail-closed).
bool check_workspace_budget(size_t needed_bytes, size_t budget_bytes,
                            std::string* err = nullptr);

// ---------------------------------------------------------------------------
// SYCL device kernel declarations (stubs; fill-in on B70). Each launch <=
// kMaxWorkItemsPerLaunch enforced by the chunk planner. SLM <= kMaxSlmBytes.
// ---------------------------------------------------------------------------

namespace detail_kernels {
namespace {

// Fused prologue: RMSNorm + per-row AdaLN modulation + ConvRot + rowwise
// int8 quant. REVIEW3 FIX (C5): the AdaLN tables are PER-ROW
// ([M,K], row = mod_row[row_offset + r]; mod_row < 0 -> quantized zeros),
// matching ref_kv_projection / ref_mlp_swiglu.
//
// Parallelization: one work-group per row, WG_SIZE=256 work-items
// parallelizing over K. RMSNorm sum-of-squares uses WG SLM reduce.
// ConvRot butterfly runs in SLM per group. Quant is per-WI over its K chunk.
//
// WI = R * 256 (enforced <= 98,304 => R <= 384 per launch).
// SLM per WG: reduce[256] + rowbuf[K] + groupbuf[g] f32.
//   K=5376,g=256 => ~23.5 KB per WG <= 131,072.
// gate param retained for signature compatibility but unused (validated
// path applies the gate to the attention output, not here).
sycl::event launch_fused_prologue_tile(
    queue& q, const __hip_bfloat16* x, int8_t* qi8, float* qscale,
    const __hip_bfloat16* norm_w, const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table, const int32_t* mod_row,
    int32_t row_offset, const __hip_bfloat16* /*gate*/,
    int32_t R, int32_t K, int32_t group_size, float eps);

// Fused qkv GEMM: int8 act [R,hidden] × int8 w [QKV_COMBINED,hidden] ->
// bf16 [R,QKV_COMBINED] (int64 accumulator, per-row/col scale).
//
// Parallelization: one work-group per output element [r,n], WG of 64
// work-items parallel-reduces over hidden via sub_group. Each WI handles
// ceil(hidden/64) elements, then sub_group reduce.
//
// WI = R * QKV_COMBINED (enforced <= 98,304 => R <= 4 at default dims).
// SLM: none (sub_group reduce uses registers/hardware).

sycl::event launch_fused_qkv_gemm_tile(
    queue& q, const int8_t* qi8, const float* qscale,
    const int8_t* w_i8, const float* w_scale,
    __hip_bfloat16* qkv_out, int32_t R, int32_t hidden, int32_t qkv_combined);

// QK RMSNorm + RoPE + gather to f16 K/V buffers (per chunk).
// WI = R * heads (for R=4, heads=56 => 224 WIs; well under cap).
// For large R, cap chunk_rows so R*heads <= 98,304.
// SLM: none (cos/sin read from global). Head_dim must be >= kRotDim.
// qn/kn are the per-head QK norm weights ([head_dim] bf16 each).
// PHASE66: q_out restored (the bot-2 header lost the q output parameter;
// the wrapper call, the kernel and the harness all write q_out [R,inner]).
sycl::event launch_qk_rmsnorm_rope_gather_tile(
    queue& q, const __hip_bfloat16* qkv, const float* cosf, const float* sinf,
    const __hip_bfloat16* qn, const __hip_bfloat16* kn,
    __hip_half* q_out, __hip_half* k_out, __hip_half* v_out, float vscale,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset, int32_t inner);

// Fused SwiGLU: gate/up GEMM (shared act) -> silo(gate)*up -> ConvRot+quant
// (rowwise: scale=max/127, round-half-even, clamp +/-127) -> down_proj GEMM
// -> PURE delta (caller applies the gated residual).
//
// FALLBACK / REFERENCE ONLY.  The fused MLP wrapper now uses the split
// oneDNN/XMX path: fc1 GEMM via xpu_i8_gemm_bf16 + launch_fused_mlp_epilogue_tile
// (SwiGLU+ConvRot+quant) + fc2 GEMM via xpu_i8_gemm_bf16.  This kernel keeps
// the validated scalar semantics for parity comparison and is not called by
// the wrapper when use_xmx_gemm=true.
// Parallelization: one work-group per row, WG_SIZE=256 work-items
// parallelizing over ffn (gate/up) and hidden (down).
// WI = R * 256 (enforced <= 98,304 => R <= 384 per launch).
// SLM per WG: swbuf[ffn] + swq8[ffn] + groupbuf[g] (~=115.7 KB at default
// ffn=14336,g=256 <= 131,072).
sycl::event launch_fused_mlp_swiglu_tile(
    queue& q, const int8_t* act_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up,   const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* /*x_residual*/, __hip_bfloat16* out,
    int32_t R, int32_t hidden, int32_t ffn, int32_t group_size);

// Fused MLP epilogue: SwiGLU + ConvRot + rowwise int8 quant.
// Input:  fc1_out [rows, 2*ffn] bf16  (gate=[0,ffn), up=[ffn,2*ffn))
// Output: sq8   [rows, ffn]   int8   (quantized SwiGLU+ConvRot)
//         sq_scale [rows]     f32    (rowwise quant scale)
// Called after fc1 GEMM (oneDNN/XMX) and before fc2 GEMM.
// Parallelization: 1 WG per row, WG_SIZE=256 parallelizing over ffn.
// WI = rows * 256 (enforced <= 98,304 => rows <= 384 per launch).
// SLM per WG: swbuf[ffn] f32 + sqbuf[ffn] f32 + groupbuf[g] f32
//   ffn=14336,g=256 => ~115.7 KB <= 131,072.
sycl::event launch_fused_mlp_epilogue_tile(
    queue& q, const __hip_bfloat16* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);

// PHASE67: same epilogue kernel with an f32 fc1 input (from xpu_i8_gemm_f32;
// no intermediate bf16 rounding).  fc1_f32 [rows, 2*ffn] f32, gate=[0,ffn),
// up=[ffn,2*ffn).  SLM/WI/wrapper caps are identical to the bf16-input
// variant.  Used by launch_fused_mlp_swiglu when cfg.f32_fc1_output is true.
sycl::event launch_fused_mlp_epilogue_tile_f32in(
    queue& q, const float* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);

// PHASE68 (P68_OPT_TILE=1, default OFF): compact MLP epilogue — in-place
// ConvRot, SLM (ffn+g)*4 = 58,368 B/WG (p67: (2*ffn+g)*4 = 115,712 B) =>
// R_t = 2 at default dims.  f32 and bf16 fc1-input variants.  NOT GPU-
// validated in Phase 68 (compile/link only); p67 path is unchanged.
sycl::event launch_fused_mlp_epilogue_tile_f32in_compact(
    queue& q, const float* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);
sycl::event launch_fused_mlp_epilogue_tile_bf16in_compact(
    queue& q, const __hip_bfloat16* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);

// PHASE68 (P68_OPT_TILE=1, default OFF): compact prologue — no hidden-sized
// SLM rowbuf; SLM (wg_size + g)*4 = 2,048 B/WG at default dims => KV R_t = 64
// (whole R=64 KV chunk in one tile).  Same arithmetic as
// launch_fused_prologue_tile (RMSNorm + AdaLN + ConvRot + rowwise int8 quant).
// Uses a tiny device slot per row for the rowwise max (atomic_ref fetch_max).
// NOT GPU-validated in Phase 68 (compile/link only).
sycl::event launch_fused_prologue_tile_compact(
    queue& q, const __hip_bfloat16* x, int8_t* qi8, float* qscale,
    const __hip_bfloat16* norm_w, const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table, const int32_t* mod_row,
    int32_t row_offset, const __hip_bfloat16* /*gate*/,
    int32_t R, int32_t K, int32_t group_size, float eps);

// PHASE68c (P68_OPT_FAST=1, default OFF; reconcile bot-2 PHASE68-NOTES): "fast
// epilogue" — SwiGLU row goes to caller-provided f32 sw_temp[rows, ffn] (global
// USM), ConvRot uses only groupbuf[g] f32 SLM (~1 KB/WG at g=256), rowwise
// max/quant read sw_temp.  Same arithmetic as the p68b compact / p67 epilogue.
// SLM/row = g*4 = 1,024 B => MLP R_t limited by the prologue SLM only
// (compact prologue: R_t=64).  NOT GPU-validated in Phase 68.
sycl::event launch_fused_mlp_epilogue_tile_fast_f32in(
    queue& q, const float* fc1_out, float* sw_temp,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);
sycl::event launch_fused_mlp_epilogue_tile_fast_bf16in(
    queue& q, const __hip_bfloat16* fc1_out, float* sw_temp,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size);

// Fused final: modulate fp32 + linear proj [R,hidden]x[out_dim,hidden]
// -> f32 out [R,out_dim]. One work-item per output element.
// WI = R * out_dim (enforced <= 98,304).
sycl::event launch_fused_final_tile(
    queue& q, const float* x_f32, const float* mod_w, const float* mod_b,
    const float* proj_w, const float* proj_b, float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim);

// Fused final modulate+linear: bf16 x [rows,hidden] -> f32 mod_out [rows,
// hidden] via exact bf16 RMSNorm+AdaLN modulate (matches
// launch_final_modulate / ref_final_modulate_linear).
//
// Parallelization: one work-group per row, WG_SIZE=256. RMSNorm
// sum-of-squares parallel-reduced over hidden via WG SLM.
// WI = rows * 256 (enforced <= 98,304 => rows <= 384).
// SLM per WG: reduce[256] f32 = 1 KB.
sycl::event launch_fused_final_modulate_linear(
    queue& q, const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
    const float* raw_adaln, const int32_t* final_mod_row,
    float* mod_out, int32_t rows, int32_t hidden, float eps);

// Fused final gather+linear: gather mod_buf rows via dlist -> fp32 linear
// [n, hidden] x [OUT, hidden] -> [n, OUT]. One work-item per output element.
// WI = n * OUT (enforced <= 98,304).
sycl::event launch_fused_final_gather_linear(
    queue& q, const float* mod_buf, const int32_t* dlist,
    int32_t base, int32_t n, int32_t hidden, const float* wt,
    const float* bt, float* out, int32_t OUT);

}  // namespace (anonymous detail_kernels)
}  // namespace detail_kernels

// ---------------------------------------------------------------------------
// Batch a 1-D index space [0, total) into launches of <= 98,304 work-items
// (port cap). local_size default 256 (8 x SIMD32 on XPU). Defined inline in
// the header so it is usable from any translation unit. Uses unnamed kernels
// (no name-collision class). REVIEW3 fix for the delivered named-kernel
// collision bug.
// ---------------------------------------------------------------------------

template <typename Fn>
inline void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = 256) {
    if (total <= 0) return;
    const int64_t kMaxWI = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    const int64_t ls = static_cast<int64_t>(local_size > 0 ? local_size : 256);
    // number of work-items per launch must be a multiple of local_size and
    // <= kMaxWI; pick the largest such count.
    int64_t per_launch = (kMaxWI / ls) * ls;
    if (per_launch <= 0) per_launch = ls;
    for (int64_t off = 0; off < total; off += per_launch) {
        int64_t n = std::min<int64_t>(per_launch, total - off);
        q.submit([&](handler& h) {
            h.parallel_for(range<1>((size_t)n), [=](id<1> id) {
                body(static_cast<int64_t>(id[0]) + off);
            });
        });
    }
}

}  // namespace xpu_dit_perf_opt
