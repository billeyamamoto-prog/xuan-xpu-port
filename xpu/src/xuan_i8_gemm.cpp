// xuan XPU PoC — INT8 ConvRot GEMM path on Intel Arc B70 via SYCL (oneAPI DPC++ 2026.2.1).
//
// Scope (first-stage proof of concept; stage-1 kernel of the porting plan in docs/PORTING_XPU.md):
//   * correctness: xuan's INT8 GEMM semantics (int8 x int8 -> int32, rowwise activation scale *
//     per-channel weight scale + optional bias, bf16 output) via SYCL joint_matrix (XMX DPAS);
//   * ConvRot activation prologue: power-of-four Regular Hadamard rotation (group=256, 1/sqrt(G)
//     normalized) + rowwise absmax/127 INT8 quantization, matching xuan convrot_quant.hip;
//   * weight repack: xuan's [N,K] row-major INT8 is repacked to DPAS-friendly [N/16][K/32][32][16]
//     K-major blocks (the B operand must be [K,N] row-major for the only int8 shape this driver
//     accepts: 8x16x32).
//
// Hardware constraints discovered by probing (compiler 2026.2.1, Xe driver 26.40.40196.15, BMG G31):
//   * SYCL joint_matrix signed int8 accepts only M=1..8, N=16, K=32, row_major loads; N=32/64 and
//     the 2P/4P int8 shapes (16x32x32, 32x64x32) are rejected. bf16 accepts only 16x16x16 and
//     32x64x32 (the 16x64x16 / 32x64x16 combinations listed in the spec fail to compile).
//   * DPAS-only ceiling measured by STS probes: ~150 TOPS int8 8x16x32, ~50-70 TOPS bf16 32x64x32
//     on B70. torch._int_mm (oneDNN) reaches ~300 TOPS on the same shapes; the gap is oneDNN's
//     multi-DPAS blocking which SYCL joint_matrix cannot express with these shapes.
//
// License note: original code, Apache-2.0, no code copied from omni_xpu_kernel or comfy-kitchen.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace sm = sycl::ext::oneapi::experimental::matrix;

constexpr int kSubG = 16;   // sub-group size for the 8x16x32 DPAS
constexpr int kM = 8;       // DPAS M (signed int8 max on this driver)
constexpr int kN = 16;      // DPAS N
constexpr int kK = 32;      // DPAS K for 8-bit inputs
constexpr int kGroup = 256; // ConvRot group size (H3 hidden linears)

// ------------------------------------------------------------------------------------------
// Host-side reference helpers (same math as xuan's CPU reference in benches/bench_gemm_i8.hip).
// ------------------------------------------------------------------------------------------
inline void convrot_inplace(float* grp, int group) {
    int stride = 1;
    while (stride < group) {
        for (int base = 0; base < group; base += 4 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float a = grp[base + j];
                const float b = grp[base + j + stride];
                const float c = grp[base + j + 2 * stride];
                const float d = grp[base + j + 3 * stride];
                grp[base + j] = a + b + c - d;
                grp[base + j + stride] = a + b - c + d;
                grp[base + j + 2 * stride] = a - b + c + d;
                grp[base + j + 3 * stride] = -a + b + c + d;
            }
        }
        stride *= 4;
    }
    const float inv = 1.0f / std::sqrt((float)group);
    for (int i = 0; i < group; ++i) grp[i] *= inv;
}

inline float quantize_row(const float* row, int8_t* q, int K) {
    float mx = 0.f;
    for (int i = 0; i < K; ++i) mx = std::max(mx, std::fabs(row[i]));
    const float s = std::max(mx / 127.0f, 1e-30f);
    for (int i = 0; i < K; ++i) {
        float v = std::nearbyint(row[i] / s);
        v = std::min(std::max(v, -127.0f), 127.0f);
        q[i] = (int8_t)(int)v;
    }
    return s;
}

// Repack [N,K] row-major INT8 weight into K-major 32x16 tiles: [nt][kt][32][16].
inline void repack_weight(const int8_t* w, int8_t* out, int N, int K) {
    const int kt = (K + kK - 1) / kK;
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const long off = ((long)(n / kN) * kt + (k / kK)) * (kK * kN) + (k % kK) * kN + (n % kN);
            out[off] = w[(long)n * K + k];
        }
    }
}

inline size_t repacked_bytes(int N, int K) {
    return (size_t)((N + kN - 1) / kN) * ((K + kK - 1) / kK) * kK * kN;
}

// ------------------------------------------------------------------------------------------
// Correctness kernel: one sub-group per (8 x 16) output tile; K loop over 32-wide DPAS steps.
// out_i32[m,n] = sum_k a_i8[m,k] * w_i8[n,k]  (exact integer; no scale/bias here).
// ------------------------------------------------------------------------------------------
class GemmI8TilesKernel;

void launch_gemm_i8_tiles(sycl::queue& q, const int8_t* a, const int8_t* w_t,
                          int32_t* out_i32, int M, int N, int K) {
    const int grid_m = (M + kM - 1) / kM;
    const int grid_n = (N + kN - 1) / kN;
    const int num_k_tiles = (K + kK - 1) / kK;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<GemmI8TilesKernel>(
            sycl::nd_range<1>((size_t)grid_m * grid_n * kSubG, kSubG), [=](sycl::nd_item<1> it) {
                const int pid = it.get_group(0);
                const int pm = pid % grid_m;
                const int pn = pid / grid_m;
                auto sg = it.get_sub_group();
                auto ap = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto wp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(w_t);
                auto op = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(out_i32);
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, kM, kN, sm::layout::dynamic> acc;
                sm::joint_matrix_fill(sg, acc, 0);
                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, kM, kK, sm::layout::row_major> am;
                    sm::joint_matrix_load(sg, am, ap + (long)pm * kM * K + kt * kK, K);
                    sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, kK, kN, sm::layout::row_major> bm;
                    const long boff = ((long)pn * num_k_tiles + kt) * (kK * kN);
                    sm::joint_matrix_load(sg, bm, wp + boff, kN);
                    sm::joint_matrix_mad(sg, acc, am, bm, acc);
                }
                sm::joint_matrix_store(sg, acc, op + (long)pm * kM * N + pn * kN, N, sm::layout::row_major);
            });
    });
}

// ------------------------------------------------------------------------------------------
// BF16 epilogue (reference, standalone): out[m,n] = float(i32[m,n]) * a_scale[m] * w_scale[n]
// + bias[n]. xuan fuses this into the WMMA epilogue; on XPU we keep it a separate stage here.
// ------------------------------------------------------------------------------------------
class ScaleBf16Kernel;
void launch_scale_bf16(sycl::queue& q, const int32_t* c_i32, const float* a_scale,
                       const float* w_scale, const bf16* bias, bf16* out, int M, int N) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<ScaleBf16Kernel>(sycl::range<1>((size_t)M * N), [=](sycl::id<1> idx) {
            const int n = (int)(idx[0] % N);
            const int m = (int)(idx[0] / N);
            const float v = (float)c_i32[idx[0]] * (a_scale[m] * w_scale[n]) + (bias ? (float)bias[n] : 0.0f);
            out[idx[0]] = (bf16)v;
        });
    });
}

// ------------------------------------------------------------------------------------------
// ConvRot activation rotation + rowwise quantization: x_bf16[M,K] -> q_i8[M,K], scale[M].
// Mirrors xuan launch_convrot_quant_i8(plain): per group of 256, regular Hadamard (radix-4 FWHT,
// 1/sqrt(256) normalized), rowwise absmax/127, round-to-nearest-even. One work-group per row,
// row staged in local memory (max 14336 f32 = 56 KiB < 128 KiB LDS on B70).
// ------------------------------------------------------------------------------------------
class ConvRotQuantKernel;
void launch_convrot_quant(sycl::queue& q, const bf16* x, int8_t* out_q, float* out_scale,
                          int M, int K, int group) {
    constexpr size_t lsize = 256;
    const size_t gsize = (size_t)M * lsize;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> row(sycl::range<1>(K), h);
        h.parallel_for<ConvRotQuantKernel>(sycl::nd_range<1>(gsize, lsize), [=](sycl::nd_item<1> it) {
            const int m = it.get_group(0);
            const int tid = it.get_local_id(0);
            for (int i = tid; i < K; i += lsize) row[i] = (float)x[(long)m * K + i];
            sycl::group_barrier(it.get_group());
            const int ngroups = K / group;
            for (int g = tid; g < ngroups; g += lsize) convrot_inplace(&row[g * group], group);
            sycl::group_barrier(it.get_group());
            float lmax = 0.f;
            for (int i = tid; i < K; i += lsize) lmax = std::max(lmax, std::fabs(row[i]));
            const float wgmax = sycl::reduce_over_group(it.get_group(), lmax, sycl::maximum<float>());
            const float s = std::max(wgmax / 127.0f, 1e-30f);
            if (tid == 0) out_scale[m] = s;
            for (int i = tid; i < K; i += lsize) {
                float v = std::nearbyint(row[i] / s);
                v = std::min(std::max(v, -127.0f), 127.0f);
                out_q[(long)m * K + i] = (int8_t)(int)v;
            }
        });
    });
}

// ------------------------------------------------------------------------------------------
// Stacked-accumulator throughput kernel (STS = independent (8x16) int32 accumulators per SG).
// This is the complete data path (repacked weight + DPAS K-loop + scale/bias -> bf16 out) used
// for the performance numbers. It shows the *structural* ceiling of the joint_matrix route:
// even with STS=4 accumulators live, per-K-tile staging via local memory plus 2 sub-group
// barriers leaves the kernel at ~1.3 TOPS (STS=4) because the DPAS is only 8x16x32 per issue.
// ------------------------------------------------------------------------------------------
template <int STS>
class GemmI8StackKernel;

template <int STS>
void launch_gemm_i8_stack(sycl::queue& q, const int8_t* a, const int8_t* w_t,
                          const float* a_scale, const float* w_scale, const bf16* bias,
                          bf16* out, int M, int N, int K) {
    const int grid_m = (M + kM - 1) / kM;
    const int grid_n = (N + kN * STS - 1) / (kN * STS);
    const int num_k_tiles = (K + kK - 1) / kK;
    constexpr int WG = 128;          // 8 sub-groups of 16
    constexpr int SGS = WG / kSubG;
    const long ntiles = (long)grid_m * grid_n;
    const long nwg = (ntiles + SGS - 1) / SGS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> sA(sycl::range<1>(SGS * kM * kK), h);
        sycl::local_accessor<int8_t, 1> sB(sycl::range<1>(SGS * STS * kK * kN), h);
        sycl::local_accessor<int32_t, 1> sC(sycl::range<1>(SGS * STS * kM * kN), h);
        h.parallel_for<GemmI8StackKernel<STS>>(
            sycl::nd_range<1>((size_t)nwg * WG, WG), [=](sycl::nd_item<1> it) {
                const int tid = it.get_local_id(0);
                const int sg_local = tid / kSubG;
                const int lane = tid % kSubG;
                auto sg = it.get_sub_group();
                const long tile = (long)it.get_group(0) * SGS + sg_local;
                if (tile >= ntiles) return;
                const int pm = (int)(tile % grid_m);
                const int pn = (int)(tile / grid_m);
                const int n_base = pn * (kN * STS);
                int8_t* la = sA.get_multi_ptr<sycl::access::decorated::no>().get() + sg_local * kM * kK;
                int8_t* lb = sB.get_multi_ptr<sycl::access::decorated::no>().get() + sg_local * STS * kK * kN;
                int32_t* lc = sC.get_multi_ptr<sycl::access::decorated::no>().get() + sg_local * STS * kM * kN;
                auto a_lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(la);
                auto b_lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(lb);
                auto c_lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(lc);

                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, kM, kN, sm::layout::dynamic> acc[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) sm::joint_matrix_fill(sg, acc[i], 0);

                for (int kt = 0; kt < num_k_tiles; ++kt) {
                    const int gk0 = kt * kK;
                    #pragma unroll
                    for (int idx = lane; idx < kM * kK; idx += kSubG) {
                        const int r = idx / kK, kk = idx % kK;
                        const int gm = pm * kM + r, gk = gk0 + kk;
                        la[idx] = (gm < M && gk < K) ? a[(long)gm * K + gk] : int8_t(0);
                    }
                    #pragma unroll
                    for (int idx = lane; idx < STS * kK * kN; idx += kSubG) {
                        const int i = idx / (kK * kN), rem = idx % (kK * kN);
                        const int kk = rem / kN, c = rem % kN;
                        const int ntile = pn * STS + i;
                        const int gn = ntile * kN + c, gk = gk0 + kk;
                        const long off = ((long)ntile * num_k_tiles + kt) * (kK * kN) + kk * kN + c;
                        lb[idx] = (gn < N && gk < K) ? w_t[off] : int8_t(0);
                    }
                    sycl::group_barrier(sg);
                    sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, kM, kK, sm::layout::row_major> am;
                    sm::joint_matrix_load(sg, am, a_lp, kK);
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) {
                        sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, kK, kN, sm::layout::row_major> bm;
                        sm::joint_matrix_load(sg, bm, b_lp + i * kK * kN, kN);
                        sm::joint_matrix_mad(sg, acc[i], am, bm, acc[i]);
                    }
                    sycl::group_barrier(sg);
                }
                #pragma unroll
                for (int i = 0; i < STS; ++i)
                    sm::joint_matrix_store(sg, acc[i], c_lp + i * kM * kN, kN, sm::layout::row_major);
                sycl::group_barrier(sg);
                for (int idx = lane; idx < STS * kM * kN; idx += kSubG) {
                    const int i = idx / (kM * kN), rem = idx % (kM * kN);
                    const int r = rem / kN, c = rem % kN;
                    const int gm = pm * kM + r, gn = n_base + i * kN + c;
                    if (gm < M && gn < N) {
                        const float v = (float)lc[idx] * (a_scale[gm] * w_scale[gn]) +
                                        (bias ? (float)bias[gn] : 0.0f);
                        out[(long)gm * N + gn] = (bf16)v;
                    }
                }
            });
    });
}

// Explicit instantiations used by the host benchmark.
template void launch_gemm_i8_stack<4>(sycl::queue&, const int8_t*, const int8_t*, const float*,
                                     const float*, const bf16*, bf16*, int, int, int);
template void launch_gemm_i8_stack<8>(sycl::queue&, const int8_t*, const int8_t*, const float*,
                                     const float*, const bf16*, bf16*, int, int, int);

} // namespace xuan_xpu
