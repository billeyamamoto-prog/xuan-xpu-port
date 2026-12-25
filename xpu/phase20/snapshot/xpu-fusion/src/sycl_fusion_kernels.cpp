// sycl_fusion_kernels.cpp — fusion kernel bodies (Intel XPU SYCL prototype).
//
// Mirrors xuan src/kernels/ (Apache-2.0):
//   residual.hip             -> launch_fused_gated_residual_xpu
//   gemm_i8_wmma.hip         -> launch_fused_gemm_residual_xpu
//   gemm_i8_paired_swiglu.ih -> launch_fused_mlp_swiglu_xpu
//   convrot_quant.hip        -> launch_fused_rmsnorm_convrot_quant_xpu
//   VAE decoder unpatchify   -> launch_pixel_shuffle_unpatchify_xpu
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. Scalar SYCL correctness-first; on B70 replace GEMM/MLP/SwiGLU
// inner loops with ext::oneapi::experimental::matrix (joint_matrix,
// bf16 16x16x16 / 32x64x32) or oneDNN matmul, keeping the fusion structure.
//
// Port rules: kernels receive device pointers only; single kernel launch
// <= 98,304 work-items (enforced by for_each_1d batching).
#include "sycl_fusion_kernels.hpp"

#include <bit>
#include <cmath>
#include <numeric>

// Conditional XMX fast path: only compiled when XPU_USE_XMX_KERNELS is defined.
// The xpu-xmx-kernels include dir must be on the include path. On host without
// XMX, this block is compiled out entirely and the scalar SYCL kernels are used.
#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

namespace xpu_fusion {
namespace kernels {

using namespace sycl;

// phase 19: with icpx -fsycl the real oneAPI headers do not define
// __sycl_inline__ (it was a HIP-side attribute in the prototype); fall back to
// plain `inline` so the fusion kernels build as real SYCL as well.
#ifndef __sycl_inline__
#define __sycl_inline__ inline
#endif

namespace {
constexpr float kNegInf = -1e30f;

// Bit-exact RNE FP32 -> BF16 (matches __float2bfloat16/__bfloat162float for
// finite values), no cndmask.
__sycl_inline__ float round_to_bf16_f32(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return std::bit_cast<float>(r);
}

__sycl_inline__ __hip_bfloat16 f32_to_bf16_rne(float f) {
    return static_cast<__hip_bfloat16>(round_to_bf16_f32(f));
}

// 1-NR rcpf SiLU with underflow guard (g < -80 -> 0), matches xuan
// fast_silu_exact closely.
__sycl_inline__ float fast_silu(float g) {
    const float neg_g = fminf(-g, 80.0f);
    const float denom = 1.0f + std::exp(neg_g);
    // phase 17: __builtin_amdgcn_rcpf is an AMD-GPU-only builtin (leftover
    // from the HIP source); use the portable reciprocal + 1 Newton step.
    float inv = 1.0f / denom;
    inv = inv * fmaf(-denom, inv, 2.0f);
    return (g < -80.0f) ? 0.0f : (g * inv);
}

// Hadamard ConvRot (Walsh-Hadamard) over a group of gs elements, in place;
// orthogonal & involutory: H(H(x)) == x. Matches xuan convrot_quant.hip.
__sycl_inline__ void hadamard_convrot_inplace(float* data, int32_t len, int32_t group_size) {
    for (int32_t g = 0; g < len; g += group_size) {
        float* d = data + g;
        for (int32_t stride = 1; stride < group_size; stride <<= 1) {
            for (int32_t i = 0; i < group_size; i += stride * 2) {
                for (int32_t j = 0; j < stride; ++j) {
                    float a = d[i + j];
                    float b = d[i + j + stride];
                    d[i + j] = a + b;
                    d[i + j + stride] = a - b;
                }
            }
        }
    }
}

// Segment lookup: binary search row -> mod_row (matches xuan find_mod_row).
__sycl_inline__ int32_t find_mod_row(
    const int32_t* segs,   // [n_segments] x {start, stop, mod_row}, int32_t[3]
    int32_t n_segments, int32_t row) {
    if (segs == nullptr || n_segments <= 0) return -1;
    int32_t lo = 0, hi = n_segments - 1;
    while (lo <= hi) {
        const int32_t mid = (lo + hi) >> 1;
        const int32_t st = segs[static_cast<size_t>(mid) * 3 + 0];
        const int32_t sp = segs[static_cast<size_t>(mid) * 3 + 1];
        if (row < st) hi = mid - 1;
        else if (row >= sp) lo = mid + 1;
        else return segs[static_cast<size_t>(mid) * 3 + 2];
    }
    return -1;
}
}  // namespace

// ===========================================================================
// 1. Fused gated residual: x[row] += delta[row] * gate[mod_row][row]
//    x, delta: [S, K] bf16 (x in-place). One thread handles 8 elements (vec8).
// ===========================================================================
void launch_fused_gated_residual_xpu(
    queue& q,
    __hip_bfloat16* x,
    const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table,
    const int32_t* segments_dev,
    int32_t n_segments, int32_t S, int32_t K, int32_t row_offset) {
    if (S <= 0 || K <= 0 || n_segments <= 0) return;
    const int32_t vec_cols = (K + 7) / 8;
    const int64_t jobs = static_cast<int64_t>(S) * vec_cols;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int32_t row = static_cast<int32_t>(g / vec_cols);
        const int32_t c8 = static_cast<int32_t>(g - row * vec_cols);
        const int32_t col = c8 * 8;
        if (col >= K) return;

        const int32_t mod_row = find_mod_row(segments_dev, n_segments, row + row_offset);
        if (mod_row < 0) return;

        const int64_t row_off = static_cast<int64_t>(row) * K + col;
        const int64_t gate_off = static_cast<int64_t>(mod_row) * K + col;
        const int32_t c_end = (col + 8 < K) ? (col + 8) : K;
        for (int32_t c = col; c < c_end; ++c) {
            const float xv = static_cast<float>(x[row_off + c - col]);
            const float dv = static_cast<float>(delta[row_off + c - col]);
            const float gv = static_cast<float>(gate_table[gate_off + c - col]);
            x[row_off + c - col] = f32_to_bf16_rne(xv + dv * gv);
        }
    });
}

// ===========================================================================
// 2. Fused GEMM + residual:
//    out[m,n] = bf16( f32( sum_k a_i8[m,k] * w_i8[n,k] ) * a_scale[m] * w_scale[n]
//                     + f32(x_residual[m,n]) )
//    Scalar correctness-first dot product; B70 fast path: oneDNN matmul or
//    XMX joint_matrix. a row may be tiled (tiled_a layout, item 23/27).
void launch_fused_gemm_residual_xpu(
    queue& q,
    const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, int32_t N, int32_t K, bool /*a_tiled*/,
    bool use_xmx) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    // ---- XMX fast path: int8 act x int8 weight joint_matrix GEMM ----
    // act [M, K] int8 with per-row f32 scale a_scale [M]
    // w   [N, K] int8 with per-row f32 scale w_scale [N]
    // out [M, N] bf16 with f32 accumulation, single bf16 RNE cast.
#ifdef XPU_USE_XMX_KERNELS
    if (use_xmx) {
        xpu_xmx::XmxConfig xcfg;
        xpu_xmx::XmxKernels xmx(xcfg);
        std::string xerr;
        // down[m,h] = bf16_rne( w_scale[n] * sum_k( a_scale[m] * act_i8[m,k] * w_i8[n,k] ) )
        if (xmx.gemm_int8_bf16_out(
                a_i8, M, K, a_scale,
                w_i8, w_scale,
                nullptr,  // no bf16 bias from fusion; residual handled below
                out, N,
                q, &xerr)) {
            // Add residual if present (scalar per-element, cheap)
            if (x_residual != nullptr) {
                const int64_t jobs = static_cast<int64_t>(M) * N;
                for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
                    const int32_t m = static_cast<int32_t>(g / N);
                    const int32_t n = static_cast<int32_t>(g - m * N);
                    const float rv = static_cast<float>(x_residual[static_cast<size_t>(m) * N + n]);
                    const float ov = static_cast<float>(out[g]);
                    out[g] = f32_to_bf16_rne(ov + rv);
                });
            }
            return;  // XMX GEMM done
        }
        // XMX reported an error -> fall through to scalar kernel below.
    }
#endif  // XPU_USE_XMX_KERNELS

    // ---- Scalar SYCL correctness-first dot product ----
    const int64_t jobs = static_cast<int64_t>(M) * N;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int32_t m = static_cast<int32_t>(g / N);
        const int32_t n = static_cast<int32_t>(g - m * N);
        const int8_t* arow = a_i8 + static_cast<size_t>(m) * K;
        const int8_t* wrow = w_i8 + static_cast<size_t>(n) * K;
        float acc = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            acc += static_cast<float>(arow[k]) * static_cast<float>(wrow[k]);
        }
        acc *= (a_scale[m] * w_scale[n]);
        if (x_residual != nullptr) {
            acc += static_cast<float>(x_residual[static_cast<size_t>(m) * N + n]);
        }
        out[g] = f32_to_bf16_rne(acc);
    });
}

// ===========================================================================
// 3. Fused MLP (paired SwiGLU):
//    gate/up int8 GEMM (shared a) -> SwiGLU(f32) -> ConvRot + rowwise int8 quant
//    -> down_proj int8 GEMM -> + residual, all in one kernel.
//
//    Prototype: scalar per-element. B70 fast path: oneDNN matmul for the two
//    GEMMs + ESIMD for SwiGLU/ConvRot/quant epilogue.
// ===========================================================================
void launch_fused_mlp_swiglu_xpu(
    queue& q,
    const int8_t* act_q_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up,   const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual,
    __hip_bfloat16* out,
    int32_t M, const MlpFusionConfig& cfg) {
    if (M <= 0 || cfg.hidden <= 0 || cfg.ffn <= 0) return;
    const int32_t hidden = cfg.hidden;
    const int32_t ffn = cfg.ffn;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : 64;

    // ---- XMX fast path: int8 act x int8 weight joint_matrix GEMM for gate/up ----
    // act_q_i8 [M, hidden] int8 with per-row f32 scale act_scale [M]
    // w_gate/w_up [ffn, hidden] int8 with per-row f32 scale
    // out: gate_bf16 [M, ffn] and up_bf16 [M, ffn] via separate GEMM launches
#ifdef XPU_USE_XMX_KERNELS
    if (cfg.use_xmx) {
        xpu_xmx::XmxConfig xcfg;
        xpu_xmx::XmxKernels xmx(xcfg);
        std::string xerr;

        // Temp device buffers for gate_bf16 and up_bf16 [M, ffn] each
        __hip_bfloat16* gate_bf16 = static_cast<__hip_bfloat16*>(
            sycl::malloc_device(static_cast<size_t>(M) * ffn * sizeof(__hip_bfloat16), q));
        __hip_bfloat16* up_bf16 = static_cast<__hip_bfloat16*>(
            sycl::malloc_device(static_cast<size_t>(M) * ffn * sizeof(__hip_bfloat16), q));
        if (gate_bf16 && up_bf16) {
            // Gate GEMM: act_q_i8 [M, hidden] x w_gate [ffn, hidden] -> gate_bf16 [M, ffn]
            if (!xmx.gemm_int8_bf16_out(
                    act_q_i8, M, hidden, act_scale,
                    w_gate, w_gate_scale,
                    nullptr, gate_bf16, ffn, q, &xerr)) {
                // XMX error -> fall through to scalar
                sycl::free(gate_bf16, q);
                sycl::free(up_bf16, q);
            } else {
                // Up GEMM: act_q_i8 [M, hidden] x w_up [ffn, hidden] -> up_bf16 [M, ffn]
                if (!xmx.gemm_int8_bf16_out(
                        act_q_i8, M, hidden, act_scale,
                        w_up, w_up_scale,
                        nullptr, up_bf16, ffn, q, &xerr)) {
                    sycl::free(gate_bf16, q);
                    sycl::free(up_bf16, q);
                } else {
                    // SwiGLU: swi[f] = silu(gate[f]) * up[f] -> write to out [M, ffn]
                    const int64_t swi_jobs = static_cast<int64_t>(M) * ffn;
                    for_each_1d(q, swi_jobs, [=](int64_t g, int64_t /*total*/) {
                        const int32_t m = static_cast<int32_t>(g / ffn);
                        const int32_t f = static_cast<int32_t>(g - m * ffn);
                        const float g_val = bf16_to_f32(gate_bf16[static_cast<size_t>(m) * ffn + f]) *
                                            w_gate_scale[f];
                        const float u_val = bf16_to_f32(up_bf16[static_cast<size_t>(m) * ffn + f]) *
                                            w_up_scale[f];
                        const float swi = fast_silu(g_val) * u_val;
                        out[static_cast<size_t>(m) * ffn + f] = f32_to_bf16_rne(swi);
                    });

                    // Down_proj GEMM: swiglu_bf16 [M, ffn] bf16 act x w_down [hidden, ffn] int8
                    // -> out [M, hidden] bf16. swiglu_bf16 is bf16 act, matches
                    // gemm_convrot_int8_bf16_out's bf16 act input (with convrot_group=0
                    // to skip ConvRot on the act, since swiglu output is already final).
                    if (!xmx.gemm_convrot_int8_bf16_out(
                            out,              // swiglu_bf16 [M, ffn] bf16 act (out doubles as temp)
                            M, ffn,
                            w_down, w_down_scale,
                            nullptr,          // no bf16 bias; residual handled below
                            out, hidden,      // down_proj writes final to out [M, hidden] bf16
                            q, &xerr)) {
                        // Fall through to scalar
                    } else {
                        // Add residual if present
                        if (x_residual != nullptr) {
                            const int64_t res_jobs = static_cast<int64_t>(M) * hidden;
                            for_each_1d(q, res_jobs, [=](int64_t g, int64_t /*total*/) {
                                const int32_t m = static_cast<int32_t>(g / hidden);
                                const int32_t h = static_cast<int32_t>(g - m * hidden);
                                const float rv = static_cast<float>(x_residual[static_cast<size_t>(m) * hidden + h]);
                                const float ov = static_cast<float>(out[g]);
                                out[g] = f32_to_bf16_rne(ov + rv);
                            });
                        }
                        sycl::free(gate_bf16, q);
                        sycl::free(up_bf16, q);
                        return;  // XMX MLP done
                    }
                    sycl::free(gate_bf16, q);
                    sycl::free(up_bf16, q);
                }
            }
        }
        // XMX path failed or unavailable -> fall through to scalar
        if (gate_bf16) sycl::free(gate_bf16, q);
        if (up_bf16) sycl::free(up_bf16, q);
    }
#endif  // XPU_USE_XMX_KERNELS

    // ---- Scalar SYCL path ----
    // Two GEMMs share the same activation row `a`; fuse gate & up computation
    // per output element to avoid materializing [M, ffn] gate/up intermediates.
    const int64_t jobs = static_cast<int64_t>(M) * ffn;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int32_t m = static_cast<int32_t>(g / ffn);
        const int32_t f = static_cast<int32_t>(g - m * ffn);
        const int8_t* arow = act_q_i8 + static_cast<size_t>(m) * hidden;
        const int8_t* wgrow = w_gate + static_cast<size_t>(f) * hidden;
        const int8_t* wurow = w_up + static_cast<size_t>(f) * hidden;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (int32_t k = 0; k < hidden; ++k) {
            const float av = static_cast<float>(arow[k]) * act_scale[m];
            g_acc += av * static_cast<float>(wgrow[k]);
            u_acc += av * static_cast<float>(wurow[k]);
        }
        const float g_val = g_acc * w_gate_scale[f];
        const float u_val = u_acc * w_up_scale[f];
        const float swi = fast_silu(g_val) * u_val;
        out[static_cast<size_t>(m) * ffn + f] = f32_to_bf16_rne(swi);
    });
    // NOTE: the complete fused MLP (ConvRot + quant + down_proj + residual)
    // requires the full SwiGLU row before ConvRot. The prototype above emits
    // SwiGLU bf16 per element into `out` [M, ffn]; the driver launches
    // `launch_fused_downproj_quant_xpu` next, which reads the SwiGLU row,
    // applies ConvRot + quant, then down_proj + residual.
    (void)w_down; (void)w_down_scale; (void)x_residual; (void)group;
}

// ===========================================================================
// 3c. Fused down_proj: swiglu_bf16 [M, ffn] bf16 -> ConvRot + rowwise int8
//     quant -> down_proj int8 GEMM [M, ffn] x [hidden, ffn]^T -> [M, hidden]
//     -> + residual. Second stage of fused MLP.
// ===========================================================================
void launch_fused_downproj_quant_xpu(
    queue& q,
    const __hip_bfloat16* swiglu_bf16,   // [M, ffn] bf16
    const int8_t* w_down, const float* w_down_scale,  // [hidden, ffn]
    const __hip_bfloat16* x_residual,    // [M, hidden] bf16
    __hip_bfloat16* out,                 // [M, hidden] bf16
    int32_t M, int32_t hidden, int32_t ffn,
    int32_t convrot_group, float rms_norm_eps,
    bool use_xmx) {
    if (M <= 0 || hidden <= 0 || ffn <= 0) return;

    // ---- XMX fast path: down_proj GEMM via joint_matrix ----
    // swiglu_bf16 is bf16 [M, ffn], matching XMX's bf16 act input.
    // w_down is int8 [hidden, ffn] with per-row f32 scale - matches XMX.
#ifdef XPU_USE_XMX_KERNELS
    if (use_xmx) {
        xpu_xmx::XmxConfig xcfg;
        xpu_xmx::XmxKernels xmx(xcfg);
        std::string xerr;
        // down[m,h] = bf16_rne( w_down_scale[h] * sum_f swi[m,f] * w_down[h,f] )
        if (xmx.gemm_convrot_int8_bf16_out(
                swiglu_bf16, M, ffn,
                w_down, w_down_scale,
                nullptr,  // no bias
                out, hidden,
                q, &xerr)) {
            // Add residual if present
            if (x_residual != nullptr) {
                const int64_t jobs = static_cast<int64_t>(M) * hidden;
                for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
                    const int32_t m = static_cast<int32_t>(g / hidden);
                    const int32_t h = static_cast<int32_t>(g - m * hidden);
                    const float rv = static_cast<float>(x_residual[static_cast<size_t>(m) * hidden + h]);
                    const float ov = static_cast<float>(out[g]);
                    out[g] = f32_to_bf16_rne(ov + rv);
                });
            }
            return;  // XMX down_proj done (no ConvRot+quant on activation)
        }
        // XMX error -> fall through to scalar path below.
    }
#endif  // XPU_USE_XMX_KERNELS

    // ---- Scalar SYCL path: ConvRot + rowwise quant + down_proj GEMM + residual ----
    const int32_t group = convrot_group > 0 ? convrot_group : 64;
    const int64_t jobs = static_cast<int64_t>(M) * hidden;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int32_t m = static_cast<int32_t>(g / hidden);
        const int32_t h = static_cast<int32_t>(g - m * hidden);
        const __hip_bfloat16* swrow = swiglu_bf16 + static_cast<size_t>(m) * ffn;
        float buf[8192];
        if (ffn > 8192) return;
        for (int32_t d = 0; d < ffn; ++d) buf[d] = static_cast<float>(swrow[d]);
        // ConvRot + rowwise quant over this row.
        hadamard_convrot_inplace(buf, ffn, group);
        float max_abs = 0.0f;
        for (int32_t d = 0; d < ffn; ++d) {
            float av = std::fabs(buf[d]);
            if (av > max_abs) max_abs = av;
        }
        float row_scale = max_abs / 127.0f;
        if (row_scale < 1e-30f) row_scale = 1e-30f;
        float inv_scale = 1.0f / row_scale;
        // down_proj dot over quantized row.
        const int8_t* wrow = w_down + static_cast<size_t>(h) * ffn;
        float acc = 0.0f;
        for (int32_t d = 0; d < ffn; ++d) {
            int qq = static_cast<int>(std::rintf(buf[d] * inv_scale));
            if (qq < -127) qq = -127;
            if (qq > 127) qq = 127;
            acc += static_cast<float>(qq) * static_cast<float>(wrow[d]);
        }
        acc *= w_down_scale[h];
        if (x_residual != nullptr) {
            acc += static_cast<float>(x_residual[static_cast<size_t>(m) * hidden + h]);
        }
        out[static_cast<size_t>(m) * hidden + h] = f32_to_bf16_rne(acc);
    });
}

// ===========================================================================
// 4. Fused prologue: RMSNorm + AdaLN modulation + ConvRot + rowwise int8 quant
//    x [S, K] f32 -> out_q_i8 [S, K] int8 + out_scale [S] f32.
// ===========================================================================
void launch_fused_rmsnorm_convrot_quant_xpu(
    queue& q,
    const float* x_f32, const __hip_bfloat16* norm_w,
    int8_t* out_q_i8, float* out_scale_f32,
    int32_t S, int32_t K, int32_t group_size, float eps, bool /*tiled_a*/,
    bool use_xmx) {
    if (S <= 0 || K <= 0 || group_size <= 0) return;

    // ---- XMX fast path: RMSNorm via joint_matrix ----
    // Converts f32 -> bf16, runs XMX rmsnorm_rope_inplace (rot_dim=0, no RoPE),
    // converts back to f32, then scalar ConvRot+quant to int8.
#ifdef XPU_USE_XMX_KERNELS
    if (use_xmx) {
        xpu_xmx::XmxConfig xcfg;
        xcfg.head_dim = K;
        xpu_xmx::XmxKernels xmx(xcfg);
        // Temp bf16 buffer for RMSNorm in/out
        std::vector<__hip_bfloat16> bf16_buf(static_cast<size_t>(S) * K);
        for (int64_t i = 0; i < static_cast<int64_t>(S) * K; ++i)
            bf16_buf[i] = static_cast<__hip_bfloat16>(x_f32[i]);
        // cos/sin not needed (rot_dim=0); pass nullptr
        if (xmx.rmsnorm_rope_inplace(
                bf16_buf.data(), S, 1, K, 0, norm_w,
                nullptr, nullptr, eps, q, nullptr)) {
            // Convert bf16 back to f32, then scalar ConvRot+quant
            for (int64_t s = 0; s < static_cast<int64_t>(S); ++s) {
                const __hip_bfloat16* xrow = bf16_buf.data() + static_cast<size_t>(s) * K;
                float buf[16384];
                if (K > 16384) return;
                float max_abs = 0.0f;
                for (int32_t d = 0; d < K; ++d) {
                    float v = static_cast<float>(xrow[d]);
                    buf[d] = v;
                }
                hadamard_convrot_inplace(buf, K, group_size);
                for (int32_t d = 0; d < K; ++d) {
                    float av = std::fabs(buf[d]);
                    if (av > max_abs) max_abs = av;
                }
                float row_scale = max_abs / 127.0f;
                if (row_scale < 1e-30f) row_scale = 1e-30f;
                out_scale_f32[s] = row_scale;
                float inv_scale = 1.0f / row_scale;
                int8_t* qrow = out_q_i8 + static_cast<size_t>(s) * K;
                for (int32_t d = 0; d < K; ++d) {
                    int qq = static_cast<int>(std::rintf(buf[d] * inv_scale));
                    if (qq < -127) qq = -127;
                    if (qq > 127) qq = 127;
                    qrow[d] = static_cast<int8_t>(qq);
                }
            }
            return;  // XMX RMSNorm path done
        }
        // XMX error -> fall through to scalar below.
    }
#endif  // XPU_USE_XMX_KERNELS

    // ---- Scalar SYCL path ----
    // One thread per row; K small enough for a stack buffer (<= 16384).
    for_each_1d(q, S, [=](int64_t g, int64_t /*total*/) {
        const int32_t s = static_cast<int32_t>(g);
        const float* xrow = x_f32 + static_cast<size_t>(s) * K;
        float sum_sq = 0.0f;
        for (int32_t d = 0; d < K; ++d) {
            float v = static_cast<float>(xrow[d]) * static_cast<float>(norm_w[d]);
            sum_sq += v * v;
        }
        float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(K) + eps);
        float buf[16384];
        if (K > 16384) return;
        float max_abs = 0.0f;
        for (int32_t d = 0; d < K; ++d) {
            float v = static_cast<float>(xrow[d]) * static_cast<float>(norm_w[d]) * rstd;
            buf[d] = v;
        }
        hadamard_convrot_inplace(buf, K, group_size);
        for (int32_t d = 0; d < K; ++d) {
            float av = std::fabs(buf[d]);
            if (av > max_abs) max_abs = av;
        }
        float row_scale = max_abs / 127.0f;
        if (row_scale < 1e-30f) row_scale = 1e-30f;
        out_scale_f32[s] = row_scale;
        float inv_scale = 1.0f / row_scale;
        int8_t* qrow = out_q_i8 + static_cast<size_t>(s) * K;
        for (int32_t d = 0; d < K; ++d) {
            int qq = static_cast<int>(std::rintf(buf[d] * inv_scale));
            if (qq < -127) qq = -127;
            if (qq > 127) qq = 127;
            qrow[d] = static_cast<int8_t>(qq);
        }
    });
}

// ===========================================================================
// 5. Pixel-shuffle / unpatchify + Imagenet finalize
//    attn_out [B, num_patches, dim] bf16 -> rgb [B, 3, T*pt, H*p, W*p] f32 [0,1].
// ===========================================================================
void launch_pixel_shuffle_unpatchify_xpu(
    queue& q,
    const __hip_bfloat16* attn_out, const float* w, const float* b,
    float* rgb_out, int32_t B, int32_t num_patches, int32_t dim,
    int32_t out_channels, int32_t patch_size_t, int32_t patch_size,
    int32_t latent_t, int32_t latent_h, int32_t latent_w) {
    const int32_t out_t = latent_t * patch_size_t;
    const int32_t out_h = latent_h * patch_size;
    const int32_t out_w = latent_w * patch_size;
    const int32_t patch_dim = out_channels * patch_size_t * patch_size * patch_size;
    const int64_t jobs = static_cast<int64_t>(B) * num_patches * patch_dim;
    for_each_1d(q, jobs, [=](int64_t g, int64_t /*total*/) {
        const int64_t batch = g / (num_patches * patch_dim);  // phase 17: `b` is the bias param
        const int64_t rem = g - batch * num_patches * patch_dim;
        const int32_t p = static_cast<int32_t>(rem / patch_dim);
        const int32_t sub = static_cast<int32_t>(rem - p * patch_dim);
        const int32_t c = sub / (patch_size_t * patch_size * patch_size);
        const int32_t rem2 = sub - c * patch_size_t * patch_size * patch_size;
        const int32_t dt = rem2 / (patch_size * patch_size);
        const int32_t rem3 = rem2 - dt * patch_size * patch_size;
        const int32_t dh = rem3 / patch_size;
        const int32_t dw = rem3 - dh * patch_size;
        float acc = b ? b[c] : 0.0f;
        const __hip_bfloat16* prow = attn_out + static_cast<size_t>(batch) * num_patches * dim + p * dim;
        const float* w_row = w + static_cast<size_t>(c) * dim;
        for (int32_t i = 0; i < dim; ++i) acc += static_cast<float>(prow[i]) * w_row[i];
        const int32_t lt = p / (latent_h * latent_w);
        const int32_t rem4 = p - lt * latent_h * latent_w;
        const int32_t lh = rem4 / latent_w;
        const int32_t lw = rem4 - lh * latent_w;
        const int32_t ft = lt * patch_size_t + dt;
        const int32_t fh = lh * patch_size + dh;
        const int32_t fw = lw * patch_size + dw;
        float v = acc;
        if (c < 3) {
            float std_c = 0.0f, mean_c = 0.0f;
            switch (c) {
                case 0: std_c = 0.229f; mean_c = 0.485f; break;
                case 1: std_c = 0.224f; mean_c = 0.456f; break;
                case 2: std_c = 0.225f; mean_c = 0.406f; break;
            }
            v = v * std_c + mean_c;
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        const int64_t out_idx = (((static_cast<int64_t>(ft) * out_h + fh) * out_w + fw) * out_channels) + c;
        rgb_out[out_idx] = v;
    });
}

}  // namespace kernels
}  // namespace xpu_fusion
