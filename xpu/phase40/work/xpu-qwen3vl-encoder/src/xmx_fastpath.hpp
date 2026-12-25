// xmx_fastpath.hpp — XMX (joint_matrix) fast paths for the TE GEMMs.
//
// phase 37 (NIMNIM, task: XMX/oneDNN evaluation + implementation). EXPERIMENTAL:
// default OFF (TE_GEMM_MODE=scalar); every entry point fail-closes to the
// scalar kernels on any gate failure (caps query, tile shapes, buffers).
//
// Two paths, both driven by the tile plans in xmx_tiling.hpp:
//
//  1. i8_gemm — int8 joint_matrix, IN-SPEC tiles only (a 8x32 sint8, b 32x16
//     sint8 transposed, accumulator 8x16 sint32). Accumulation is EXACT integer
//     math (|sum| <= K*127*127 < 2^31, see xmx_tiling.hpp); the only rounding
//     vs the module's w8a8 scalar kernel (launch_gemm_i8_f32) is one final
//     sint32->f32 convert (~1e-7 relative). Semantics vs GOLD still differ by
//     the int8 ACTIVATION quantisation (predicted full-model relL2 ~2.6e-3 x
//     kappa; kappa is measured on B70 with TE_GEMM_MODE=i8scalar — see
//     NOTES-IMPL.md); NOT gold-faithful, ship gated.
//
//  2. f32i8w_bf16_gemm — bf16 joint_matrix tiles (16x16x16, or 32x64x32 when
//     the device query confirms it): activations are rounded fp32->bf16 (RNE,
//     exact on the weight side: int8 -> bf16 is exact for all 256 values),
//     fp32 accumulation, per-output-row weight scale applied in fp32 in the
//     unpack (the same single multiply as the scalar kernel). Weights stay
//     int8 in VRAM; the caller keeps per-GEMM bf16 mirrors (see
//     plan_device_bytes). Predicted full-model relL2 ~1.1-1.6e-3 x kappa
//     (vs 5e-3: fails only if kappa > ~3); gold-faithful modulo the
//     activation rounding.
//
// Both paths require the B70 matrix_combinations query to report the exact
// tile combos (query_caps()); compile-gated by TE_ENABLE_XMX_FASTPATH. Without
// that macro (host builds, or if the device query fails) the entry points
// return false and the caller falls back — no device joint_matrix code runs.
//
// Raw tile accumulators are stored to a small per-launch scratch
// (kAccScratchBytes, reserved in plan_device_bytes) and a plain elementwise
// kernel applies the scales + row masking — the joint_matrix API surface is
// limited to load / fill / mad / store.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>

namespace xpu_qwen3vl {
using namespace sycl;   // phase 39 fix: matches the module headers (queue/sycl types unqualified)
namespace xmx {

// Device matrix-engine capabilities, queried once per process (one
// engine/device per process per the port rules; the query is cached).
struct Caps {
    bool queried = false;         // matrix_combinations query attempted
    bool i8_8x16x32 = false;      // sint8 x sint8 -> sint32, M<=8, N=16, K=32
    bool bf16_16x16x16 = false;   // bf16 x bf16 -> f32, 16x16x16
    bool bf16_32x64x32 = false;   // bf16 x bf16 -> f32, 32x64x32
};

// Query (and cache) the device's joint_matrix combinations. Never throws:
// on any failure returns a Caps with every path false (fail-closed).
const Caps& query_caps(queue& q);

// Diagnostic: print the raw device combos + the parsed caps (used by
// tests/xmx_inspec_probe.cpp before any gated B70 run).
void print_combinations(queue& q, std::ostream& os);

// True when the int8 path may run this shape on this device.
bool i8_supported(const Caps& c, int64_t M, int64_t N, int64_t K);
// True when the bf16 path may run this shape (tile chosen by the caps).
bool bf16_supported(const Caps& c, int64_t M, int64_t N, int64_t K);

// int8 XMX GEMM: y[M,N] f32 = (sum_k a_i8[m,k] * w_i8[n,k]) * a_scale[m] * w_scale[n].
//   a_i8    [a_rows_padded, K] int8, row stride K (compact w8a8 layout in
//           rb_.quant_a; rows >= M may hold garbage — reads of those rows are
//           bounded (int8) and the unpack masks stores to m < M).
//   w_i8    [N, K] int8 row-major (the staged ConvRot weight, not modified).
// Requires i8_supported(); a_rows_padded >= ceil(M/8)*8; N % 16 == 0;
// K % 32 == 0; K <= 25600 (sint32 overflow bound). acc_scratch must be at
// least kAccScratchBytes (xmx_tiling.hpp). Returns false (no device work) on
// any gate failure — the caller must then fall back to launch_gemm_i8_f32.
bool i8_gemm(queue& q, const int8_t* a_i8, const float* a_scale,
             const int8_t* w_i8, const float* w_scale,
             float* y_f32, int32_t M, int32_t N, int32_t K,
             int32_t a_rows_padded, void* acc_scratch, size_t scratch_bytes,
             std::string* err = nullptr);

// bf16 XMX GEMM: y[M,N] f32 = (sum_k bf16(a_f32[m,k]) * bf16(w_i8[n,k])) * w_scale[n].
//   a_bf16  [a_rows_padded, K] bf16 mirror of the fp32 activations (RNE), row
//           stride K; rows >= M must be zero-filled by the caller (the module
//           zeroes them after launch_f32_to_bf16).
//   w_bf16  [N, K] bf16 mirror of the int8 weight (exact int8 -> bf16), row
//           stride K; written by launch_i8_to_bf16_mirror before this call.
// Requires bf16_supported(); N % 16 == 0; K % 16 == 0. Returns false (no
// device work) on any gate failure — fall back to launch_gemm_f32_i8w.
bool f32i8w_bf16_gemm(queue& q, const void* a_bf16, const void* w_bf16,
                      const float* w_scale, float* y_f32,
                      int32_t M, int32_t N, int32_t K,
                      int32_t a_rows_padded, void* acc_scratch,
                      size_t scratch_bytes, std::string* err = nullptr);

}  // namespace xmx
}  // namespace xpu_qwen3vl
