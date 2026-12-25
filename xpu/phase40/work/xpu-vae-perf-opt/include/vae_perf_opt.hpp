// vae_perf_opt.hpp — VAE performance optimization for Intel XPU (bf16/f16 fast
// paths, oneDNN/XMX acceleration, batched/fused kernels).
//
// Provides:
//   * VaePerfOptConfig — precision mode (FP32/BF16/F16), XMX enable flags,
//     batched/fused kernel toggles.
//   * VaePerfOptXpu — host-callable manager for conv3d/conv1d/
//     conv_transpose1d/linear/attention/SwiGLU/RVQ fast paths:
//       - oneDNN 2026.1 conv/deconv/matmul primitives on a SYCL GPU engine
//         (compile-time gate XPU_USE_ONEDNN),
//       - module SYCL helper kernels (attention online-softmax epilogue,
//         SwiGLU silu-mul epilogue, RVQ distance, bf16/f16 boundary checks)
//         (compile-time gate XPU_USE_XMX_KERNELS),
//       - graceful `return false` whenever a fast path is unavailable so the
//         caller's existing scalar SYCL kernels stay the bit-exact baseline.
//   * Host-side pure-C++20 reference implementations (parity oracle).
//
// Mirrors xuan MiniMax-H3 VAE design (src/codecs/video_vae/, src/codecs/audio_vae/,
// Apache-2.0) and public Intel oneAPI 2026.2 / oneDNN 2026.1 programming guidance.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 in this
// environment, so NOT compiled here. On a host build without oneDNN, fast-path
// methods validate args and return false (scalar fallback preserved); see
// BUILD.md and NOTES-IMPL.md.
//
// Safety rules: kernels see device pointers only (USM device/shared pointers
// are validated with sycl::get_pointer_type before use); weights reach the
// device once via the caller's pinned staging; every custom launch is chunked
// to <= 98,304 work-items; no hidden device allocations (scratchpad comes from
// the caller-provided workspace, size checked strictly); no VRAM overcommit;
// existing xpu/ paths untouched (additive only).
//
// Workspace protocol (fast-path methods):
//   Each fast-path method takes optional trailing parameters
//     std::string* err, void* workspace, size_t workspace_bytes
//   (defaults keep old call sites source-compatible). If the selected fast
//   path needs scratchpad, `workspace` must be a 64-byte-aligned device (USM)
//   buffer of at least `workspace_bytes` bytes; the method fails (returns
//   false) otherwise. The static *_workspace_bytes() helpers return a
//   conservative requirement; the real primitive scratchpad requirement is
//   checked strictly at runtime.
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

// __hip_bfloat16 fallback for host compilation without SYCL/HIP headers.
// On B70 with DPC++, the SYCL/HIP interop headers provide the real type; this
// stub lets the prototype parse with plain C++20. Guarded to avoid redefinition
// when other xpu modules that define the same shim are included too.
//
// phase 22: the prototype also excluded the definition under
// __SYCL_DEVICE_ONLY__ ("SYCL/HIP interop headers provide the real type"),
// but oneAPI 2026.2's <sycl/sycl.hpp> has NO __hip_bfloat16 — so the device
// pass failed with "unknown type name '__hip_bfloat16'" on every signature
// and kernel parameter.  The guard now matches xpu-sparse-attn: the struct
// is defined on device passes too (unless a real HIP/oneAPI bf16 type macro
// says otherwise).
#if !defined(__hip_bfloat16__) && !defined(XPU_BF16_HOST_SHIM)
#define XPU_BF16_HOST_SHIM
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
};
#endif
#endif

namespace xpu_vae_perf_opt {

using namespace sycl;

// phase 22: portable f32 <-> bf16 helpers (round-to-nearest-even, matches
// xuan bf16_round_f32).  The prototype defined them only inside the .cpp's
// anonymous namespace, so the host test (which includes this header only)
// could not see the names it calls (f32_to_bf16_rne / bf16_to_f32).  They are
// now inline in the header (host+device callable, same bit behavior).
inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// phase 24 (item 93): F16 fast-path fail-closed policy + F16 output check.
// These are the pure-C++ predicates the device check and the host tests use;
// the .cpp keeps the SYCL/device versions (same thresholds).
// ---------------------------------------------------------------------------
// F16 fast path is disabled until the Phase 25 isolated investigation (Phase
// 23: oneDNN 2026.1 f16 conv3d on B70 -> relL2 2.5e3, NaN/Inf, then a
// libze_intel_gpu.so GPF + 2 xe engine resets).  BF16 (default) is unaffected.
inline constexpr bool kF16FastPathEnabled = false;
inline constexpr float kF16MaxAbs = 65504.0f;   // largest finite IEEE half
inline constexpr float kF16MaxRelL2 = 5.0e-2f;  // output sanity ceiling vs f32 ref

// IEEE half bit pattern -> float (NaN/Inf/subnormal/zero handled).
inline float f16_decode(uint16_t b) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 10) & 0x1Fu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1Fu) {
        bits = (man == 0) ? 0x7F800000u : 0x7FC00000u;  // Inf / quiet NaN
    } else if (exp == 0) {
        // subnormal: value = man * 2^-24
        if (man == 0) {
            bits = 0u;
        } else {
            const float v = std::ldexp(static_cast<float>(man), -24);
            std::memcpy(&bits, &v, sizeof(bits));
        }
    } else {
        const float v = std::ldexp(static_cast<float>(man | 0x400u),
                                   static_cast<int>(exp) - 25);
        std::memcpy(&bits, &v, sizeof(bits));
    }
    bits |= sign;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// True iff every one of the n f16 bit patterns is finite AND |v| <= 65504.
// NaN, +Inf, -Inf and overflow magnitudes all return false.
inline bool f16_output_bits_ok(const uint16_t* bits, int64_t n) noexcept {
    if (n <= 0) return true;
    if (!bits) return false;
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t b = bits[i];
        if (((b >> 10) & 0x1Fu) == 0x1Fu) return false;   // NaN / Inf
        if ((b & 0x7FFFu) > 0x7BFFu) return false;        // |v| > 65504
    }
    return true;
}

// Relative L2 error of f16 output vs an f32 reference (double precision).
// Non-finite output -> false (rejected).  Non-finite reference entries are
// skipped.  RelL2 <= kF16MaxRelL2 -> true.
inline bool f16_output_relL2_ok(const uint16_t* out_bits, const float* ref,
                                int64_t n) noexcept {
    if (n <= 0) return true;
    if (!out_bits || !ref) return false;
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = f16_decode(out_bits[i]);
        const float r = ref[i];
        if (!std::isfinite(v)) return false;
        if (!std::isfinite(r)) continue;
        const double d = static_cast<double>(v) - static_cast<double>(r);
        num += d * d;
        den += static_cast<double>(r) * static_cast<double>(r);
    }
    const double relL2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return relL2 <= static_cast<double>(kF16MaxRelL2);
}

// ---------------------------------------------------------------------------
// Precision mode
// ---------------------------------------------------------------------------

enum class VaePrecision : int32_t {
    FP32 = 0,   // full FP32 (baseline, exact) — fast paths disabled
    BF16 = 1,   // bf16 weights/activations, f32 accumulation, bf16 RNE output
    F16 = 2,    // f16 weights/activations, f32 accumulation (oneDNN only;
                // buffers are interpreted as IEEE half; outputs isfinite-checked)
                // phase 24 (item 93): FAIL-CLOSED.  Every F16 fast-path call
                // now returns false before any oneDNN engine/primitive/kernel
                // is created (kF16FastPathEnabled == false in the .cpp), so
                // callers fall back to scalar SYCL kernels.  Reason: Phase 23
                // GPU smoke showed oneDNN 2026.1 f16 conv3d on B70 gives
                // relL2 2.5e3 / non-finite output and a second run tripped a
                // libze_intel_gpu.so GPF + 2 xe engine resets.  Use BF16
                // (default) or FP32.  Re-enabled only after an isolated
                // Phase 25 investigation.
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct VaePerfOptConfig {
    VaePrecision precision = VaePrecision::BF16;  // compute precision for fast path
    bool use_xmx_conv3d = true;   // delegate conv3d to oneDNN conv primitive
    bool use_xmx_conv1d = true;   // delegate conv1d/conv_transpose1d to oneDNN
    bool use_xmx_linear = true;   // delegate linear (x_embedder/proj_out/AttNProjection) to oneDNN matmul
    bool use_xmx_attention = true;// delegate attention to oneDNN matmul + softmax kernel
    bool use_xmx_swiglu = true;   // delegate SwiGLU FFN to oneDNN matmul + epilogue kernel
    bool batched_kernels = true;  // fuse batched launches to reduce overhead
    int32_t max_batch_items = 98304;  // work-item cap per launch (safety rule)
    // bf16/f16 conversion: f32 -> bf16/f16 -> f32 at XMX boundary
    bool convert_input_to_bf16 = true;
    bool convert_output_to_f32 = true;

    bool is_fast_path_enabled() const noexcept {
        // phase 24 (item 93): F16 is fail-closed (see VaePrecision::F16), so
        // an F16 config requests no fast path at all; callers take the
        // scalar fallback.  BF16 still reports enabled (unchanged).
        if (precision == VaePrecision::F16) return false;
        return precision != VaePrecision::FP32 &&
            (use_xmx_conv3d || use_xmx_conv1d || use_xmx_linear ||
             use_xmx_attention || use_xmx_swiglu);
    }
};

// ---------------------------------------------------------------------------
// Public API — VaePerfOptXpu
// ---------------------------------------------------------------------------

// Host-callable manager for VAE performance-optimized kernels. Does not own
// device memory; all device pointers are passed in by the caller (staged via
// pinned H2D) and scratchpad comes from the caller's workspace buffer. On
// host-only builds (no XPU_USE_ONEDNN / XPU_USE_XMX_KERNELS), fast-path methods
// return false and the caller falls back to existing scalar SYCL kernels
// (xpu-av-vd, xpu-video-vae-encode, xpu-audio-vae-encode).
class VaePerfOptXpu {
public:
    VaePerfOptXpu() = default;
    ~VaePerfOptXpu() = default;
    VaePerfOptXpu(const VaePerfOptXpu&) = delete;
    VaePerfOptXpu& operator=(const VaePerfOptXpu&) = delete;

    // Validate and store config. Returns false (sets err) on invalid args.
    bool configure(const VaePerfOptConfig& in, std::string* err = nullptr);
    const VaePerfOptConfig& config() const noexcept { return cfg_; }
    bool fast_path_enabled() const noexcept { return cfg_.is_fast_path_enabled(); }

    // ------------------------------------------------------------------
    // conv3d (video VAE encoder/decoder): [N, C, T, H, W] x [Cout, C, Kt, Kh, Kw]
    // oneDNN convolution_direct primitive (bf16/f16, f32 accumulation, RNE
    // output). stride 1, pad 0, dilation 1 (caller keeps causal front pad).
    // Returns false if oneDNN unavailable/disabled or shape unsupported.
    // Workspace: primitive scratchpad (see conv3d_workspace_bytes).
    // ------------------------------------------------------------------
    bool conv3d_bf16(
        queue& q,
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
        int32_t H, int32_t W,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
        int32_t Kh, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_T, int32_t& out_H, int32_t& out_W,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // conv1d (audio VAE encode/decode): [N, C, L] x [Cout, C, Kw], stride 1, pad 0
    // ------------------------------------------------------------------
    bool conv1d_bf16(
        queue& q,
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_L,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // conv_transpose1d (audio VAE decode upsample): [N, C, L] x [C, Cout, Kw]
    // stride default 2 (audio VAE upsample semantics), pad 0.  Phase 37:
    // stride is a parameter (scatter primitive stores at i*stride + k).
    // ------------------------------------------------------------------
    bool conv_transpose1d_bf16(
        queue& q,
        const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
        const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        int32_t& out_L,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0,
        int32_t stride = 2);

    // ------------------------------------------------------------------
    // linear (x_embedder / proj_out / AttNProjection): out[M, N] = input[M, K] x
    // weight[N, K]^T (+ bias[N]) — oneDNN matmul, explicit stride descriptors.
    // ------------------------------------------------------------------
    bool linear_bf16(
        queue& q,
        const __hip_bfloat16* input, int32_t M, int32_t K,
        const __hip_bfloat16* weight, int32_t N,
        const __hip_bfloat16* bias,
        __hip_bfloat16* output,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // attention (video VAE decoder ViT3D): Q [Sq,H,D], K,V [Sk,H,D] -> out [Sq,H,D]
    // Flash-style tiling: per (query-block, key-tile): oneDNN batched matmul
    // QK^T (f32) -> fused scale/mask/online-softmax + accumulator-rescale
    // kernel (P bf16) -> oneDNN batched matmul P@V with sum post-op into the
    // f32 accumulator -> final normalize + bf16 RNE cast kernel. Chosen over a
    // single joint_matrix kernel because it reuses well-tested matmul
    // primitives and small bounded elementwise kernels (see NOTES-IMPL.md).
    // Requires an in-order queue and a workspace (see attention_workspace_bytes).
    // ------------------------------------------------------------------
    bool attention_bf16(
        queue& q,
        const __hip_bfloat16* Q,
        const __hip_bfloat16* K,
        const __hip_bfloat16* V,
        __hip_bfloat16* out,
        int32_t Sq, int32_t Sk, int32_t H, int32_t D,
        bool causal,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // SwiGLU FFN: out = (silu(x@w1^T+b1) * (x@w2^T+b2)) @ w3^T + b3
    //   x [seq, dim] bf16; w1, w2 [ffn_inner, dim] (torch nn.Linear layout,
    //   y = x@W^T); w3 [dim, ffn_inner]; out [seq, dim] bf16.
    //   Weight layouts match linear_bf16 (weight [N, K], row-major).
    //   Rows are chunked so the fused silu-mul epilogue kernel stays
    //   <= 98,304 work-items per launch and the workspace stays bounded.
    //   Residual add is the caller's job (out is write-only here; `eps` is
    //   reserved and unused).
    // ------------------------------------------------------------------
    bool swiglu_ffn_bf16(
        queue& q,
        const __hip_bfloat16* x, __hip_bfloat16* out,
        const __hip_bfloat16* w1, const __hip_bfloat16* b1,
        const __hip_bfloat16* w2, const __hip_bfloat16* b2,
        const __hip_bfloat16* w3, const __hip_bfloat16* b3,
        int64_t seq, int32_t dim, int32_t ffn_inner, float eps,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // RVQ quantizer encode (audio VAE encode): per-(b,q,t) nearest codebook entry.
    // Own SYCL kernel (bf16 distance, f32 accumulation) batched over
    // B*num_quantizers*Ta, chunked to <= 98,304 work-items per launch.
    // Needs no extra workspace (operates on the caller's buffers directly).
    // ------------------------------------------------------------------
    bool rvq_quantize_bf16(
        queue& q,
        const __hip_bfloat16* quant_in,   // [B, latent_dim, Ta] bf16
        const __hip_bfloat16* codebook,   // [num_quantizers, codebook_size, codebook_dim] bf16
        int32_t* codes,                   // [B, num_quantizers, Ta] int32 out
        __hip_bfloat16* quant_out,        // [B, latent_dim, Ta] bf16 out
        int32_t B, int32_t latent_dim, int32_t Ta,
        int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim,
        std::string* err = nullptr);

    // ------------------------------------------------------------------
    // AttNProjection linear (audio VAE encode): [B, D, Ta] -> [B, C, Ta]
    // Routes through the linear (matmul) GEMM path per batch element:
    //   y_b = W[C, D] x x_b^T, x_b = x[b] as [Ta, D] with row stride 1 (column
    //   view of [D, Ta]); equivalently out[b,c,t] = sum_d x[b,d,t] W[c,d].
    // ------------------------------------------------------------------
    bool attn_projection_bf16(
        queue& q,
        const __hip_bfloat16* x, int32_t B, int32_t D, int32_t C, int32_t Ta,
        const __hip_bfloat16* weight, const __hip_bfloat16* bias,
        __hip_bfloat16* y,
        std::string* err = nullptr,
        void* workspace = nullptr, size_t workspace_bytes = 0);

    // ------------------------------------------------------------------
    // FP32 <-> bf16 conversion helpers (elementwise, chunked to <= 98,304
    // work-items per launch). Used at the XMX boundary when input/output are
    // FP32. Device pointers only.
    // ------------------------------------------------------------------
    bool f32_to_bf16_dev(queue& q, const float* src, __hip_bfloat16* dst, int64_t n,
                         std::string* err = nullptr);
    bool bf16_to_f32_dev(queue& q, const __hip_bfloat16* src, float* dst, int64_t n,
                         std::string* err = nullptr);

    // ------------------------------------------------------------------
    // Workspace bounds: conservative bytes for one fast-path op. Call before
    // allocating device workspace. Formulas (documented in NOTES-IMPL.md):
    //   * conv/deconv/linear: oneDNN primitive scratchpad allowance only
    //     (input/weight/output are caller tensors, not workspace); the real
    //     primitive requirement is enforced at runtime.
    //   * attention: online-softmax tiles (default BQ=64, BK=512) + f32
    //     accumulator + f32 scale; runtime grows tiles to fit a larger budget.
    //   * rvq: worst-case including the I/O tensors (the kernel itself needs
    //     no extra workspace; value kept conservative for budgeting).
    //   * swiglu: row-chunk tiles (<= 512 rows) for gate/up (f32), h (bf16).
    // All values are 256-byte aligned; invalid dims return 0.
    // ------------------------------------------------------------------
    static size_t conv3d_workspace_bytes(int32_t N, int32_t C, int32_t T,
                                         int32_t H, int32_t W,
                                         int32_t Cout, int32_t Kt,
                                         int32_t Kh, int32_t Kw);
    static size_t conv1d_workspace_bytes(int32_t N, int32_t C, int32_t L,
                                         int32_t Cout, int32_t Kw);
    static size_t conv_transpose1d_workspace_bytes(int32_t N, int32_t C,
                                                   int32_t L, int32_t Cout,
                                                   int32_t Kw);
    static size_t linear_workspace_bytes(int32_t M, int32_t K, int32_t N);
    static size_t attention_workspace_bytes(int32_t Sq, int32_t Sk, int32_t H,
                                            int32_t D);
    static size_t swiglu_workspace_bytes(int64_t seq, int32_t dim,
                                         int32_t ffn_inner);
    static size_t rvq_workspace_bytes(int32_t B, int32_t latent_dim, int32_t Ta,
                                      int32_t num_quantizers,
                                      int32_t codebook_size,
                                      int32_t codebook_dim);

private:
    VaePerfOptConfig cfg_;
};

// ---------------------------------------------------------------------------
// Host-side pure-C++20 reference implementations (parity oracle, no GPU).
// ---------------------------------------------------------------------------

// conv3d reference: BF16 input/weight, FP32 accumulation, BF16 RNE output.
// Weight layout [Cout, C, Kt, Kh, Kw] row-major; input [N, C, T, H, W].
void ref_conv3d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
    int32_t H, int32_t W,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
    int32_t Kh, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_T, int32_t& out_H, int32_t& out_W);

// conv1d reference. Weight [Cout, C, Kw]; input [N, C, L].
void ref_conv1d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L);

// attention reference (bf16 QK, f32 softmax, f32 PV acc, bf16 out).
// Q [Sq, H, D], K/V [Sk, H, D], out [Sq, H, D]; scale applied to QK logits.
// causal=true masks j > i (decoder); matches the device fast path.
void ref_attention_bf16(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out,
    int32_t Sq, int32_t Sk, int32_t H, int32_t D, float attn_scale,
    bool causal = false);

// RVQ reference. quant_in [B, latent_dim, Ta] (latent_dim = num_quantizers *
// codebook_dim, quantizer q owns channels [q*codebook_dim, (q+1)*codebook_dim));
// codebook [num_quantizers, codebook_size, codebook_dim]; codes [B, num_quantizers, Ta].
void ref_rvq_quantize_bf16(
    const __hip_bfloat16* quant_in, const __hip_bfloat16* codebook,
    int32_t* codes, __hip_bfloat16* quant_out,
    int32_t B, int32_t latent_dim, int32_t Ta,
    int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim);

// relL2 between two bf16 buffers.
float rel_l2_bf16(const __hip_bfloat16* a, const __hip_bfloat16* b, size_t n);

}  // namespace xpu_vae_perf_opt
