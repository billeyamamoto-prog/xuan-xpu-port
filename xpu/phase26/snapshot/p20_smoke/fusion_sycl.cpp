// fusion_sycl.cpp — phase 20 GPU smoke: device-side launchers for xpu-fusion
// kernels that the prototype only implements as host references.
// These are real SYCL submissions over device pointers (small shapes only).
//   * fused gated residual: x[row,c] = bf16(x + delta * gate_table[mod_row][c])
//   * fused GEMM + residual (int8 x int8, per-row scales, f32 acc)
//   * fused MLP SwiGLU (gate/up int8 GEMM -> SwiGLU -> bf16 out) [scalar]
//   * fused down_proj + residual: swiglu bf16 [M,ffn] -> ConvRot+quant ->
//     down_proj int8 GEMM -> + residual
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "sycl_fusion_kernels.hpp"

namespace xpu_fusion {
namespace kernels {

namespace {
constexpr int64_t kMaxWI = 98304;
inline float f32_of_bf16(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline uint16_t bf16_bits_of_f32(float f) {
    uint32_t u; std::memcpy(&u, &f, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u))
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
// bf16 storage struct used by the kernels (__hip_bfloat16 below already is).
}  // namespace

// ---------------------------------------------------------------------------
// 1. Fused gated residual (device)
// ---------------------------------------------------------------------------
void launch_fused_gated_residual_device(
    queue& q, __hip_bfloat16* x, const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table, const int32_t* segments_dev,
    int32_t n_segments, int32_t S, int32_t K, int32_t row_offset) {
    if (S <= 0 || K <= 0 || n_segments <= 0) return;
    const int64_t jobs = static_cast<int64_t>(S) * K;
    if (jobs > kMaxWI) return;
    q.submit([&](handler& h) {
        h.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t row = static_cast<int32_t>(g / K);
            const int32_t col = static_cast<int32_t>(g - static_cast<int64_t>(row) * K);
            // binary search row+row_offset -> mod_row (segments: {start,stop,mod_row})
            int32_t lo = 0, hi = n_segments - 1, mod_row = -1;
            const int32_t rr = row + row_offset;
            while (lo <= hi) {
                const int32_t mid = (lo + hi) >> 1;
                const int32_t st = segments_dev[mid * 3 + 0];
                const int32_t sp = segments_dev[mid * 3 + 1];
                if (rr < st) hi = mid - 1;
                else if (rr >= sp) lo = mid + 1;
                else { mod_row = segments_dev[mid * 3 + 2]; break; }
            }
            if (mod_row < 0) return;
            const int64_t off = static_cast<int64_t>(row) * K + col;
            const int64_t goff = static_cast<int64_t>(mod_row) * K + col;
            const float xv = f32_of_bf16(x[off].bits);
            const float dv = f32_of_bf16(delta[off].bits);
            const float gv = f32_of_bf16(gate_table[goff].bits);
            x[off].bits = bf16_bits_of_f32(xv + dv * gv);
        });
    }).wait();
}

// ---------------------------------------------------------------------------
// 2. Fused GEMM + residual (int8 act x int8 w, f32 acc, scales, bf16 out)
// ---------------------------------------------------------------------------
void launch_fused_gemm_residual_device(
    queue& q, const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale, const __hip_bfloat16* x_residual,
    __hip_bfloat16* out, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int64_t jobs = static_cast<int64_t>(M) * N;
    if (jobs > kMaxWI) return;
    q.submit([&](handler& h) {
        h.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t m = static_cast<int32_t>(g / N);
            const int32_t n = static_cast<int32_t>(g - static_cast<int64_t>(m) * N);
            const int8_t* ar = a_i8 + static_cast<size_t>(m) * K;
            const int8_t* wr = w_i8 + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k)
                acc += static_cast<float>(ar[k]) * static_cast<float>(wr[k]);
            acc *= a_scale[m] * w_scale[n];
            if (x_residual) acc += f32_of_bf16(x_residual[static_cast<size_t>(m) * N + n].bits);
            out[g].bits = bf16_bits_of_f32(acc);
        });
    }).wait();
}

// ---------------------------------------------------------------------------
// 3. Fused MLP SwiGLU (paired gate/up int8 GEMM -> SwiGLU bf16) (scalar path)
//    out[M, ffn] = bf16_rne( silu(gate) * up ) with per-row act scale and
//    per-row weight scales; f32 accumulation.
// ---------------------------------------------------------------------------
void launch_fused_mlp_swiglu_device(
    queue& q, const int8_t* act_q_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up, const float* w_up_scale,
    __hip_bfloat16* out, int32_t M, int32_t hidden, int32_t ffn) {
    if (M <= 0 || hidden <= 0 || ffn <= 0) return;
    const int64_t jobs = static_cast<int64_t>(M) * ffn;
    if (jobs > kMaxWI) return;
    q.submit([&](handler& h) {
        h.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t m = static_cast<int32_t>(g / ffn);
            const int32_t f = static_cast<int32_t>(g - static_cast<int64_t>(m) * ffn);
            const int8_t* ar = act_q_i8 + static_cast<size_t>(m) * hidden;
            const int8_t* wg = w_gate + static_cast<size_t>(f) * hidden;
            const int8_t* wu = w_up + static_cast<size_t>(f) * hidden;
            float g_acc = 0.0f, u_acc = 0.0f;
            for (int32_t k = 0; k < hidden; ++k) {
                const float av = static_cast<float>(ar[k]) * act_scale[m];
                g_acc += av * static_cast<float>(wg[k]);
                u_acc += av * static_cast<float>(wu[k]);
            }
            const float g_val = g_acc * w_gate_scale[f];
            const float u_val = u_acc * w_up_scale[f];
            const float silu = g_val / (1.0f + exp(-g_val));
            out[static_cast<size_t>(m) * ffn + f].bits = bf16_bits_of_f32(silu * u_val);
        });
    }).wait();
}

// ---------------------------------------------------------------------------
// 4. Fused down_proj + residual: swiglu bf16 [M, ffn] -> ConvRot(Hadamard) +
//    rowwise int8 quant -> int8 dot with w_down [hidden, ffn] * w_down_scale ->
//    + residual -> bf16 out [M, hidden].
// ---------------------------------------------------------------------------
void launch_fused_downproj_quant_device(
    queue& q, const __hip_bfloat16* swiglu_bf16,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* x_residual, __hip_bfloat16* out,
    int32_t M, int32_t hidden, int32_t ffn, int32_t convrot_group) {
    if (M <= 0 || hidden <= 0 || ffn <= 0 || convrot_group <= 0 ||
        (ffn % convrot_group) != 0) return;
    const int64_t jobs = static_cast<int64_t>(M) * hidden;
    if (jobs > kMaxWI) return;
    const int32_t group = convrot_group;
    const float inv_scale = 1.0f;  // row scale recomputed below (kept local)
    (void)inv_scale;
    q.submit([&](handler& h) {
        h.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t m = static_cast<int32_t>(g / hidden);
            const int32_t hh = static_cast<int32_t>(g - static_cast<int64_t>(m) * hidden);
            const __hip_bfloat16* swrow = swiglu_bf16 + static_cast<size_t>(m) * ffn;
            // per-row ConvRot+quant (recompute per output element; small ffn)
            float buf[512];
            if (ffn > 512) return;
            float max_abs = 0.0f;
            for (int32_t d = 0; d < ffn; ++d) buf[d] = f32_of_bf16(swrow[d].bits);
            for (int32_t base = 0; base < ffn; base += group) {
                float* dd = buf + base;
                for (int32_t stride = 1; stride < group; stride <<= 1) {
                    for (int32_t i = 0; i < group; i += stride * 2) {
                        for (int32_t j = 0; j < stride; ++j) {
                            const float a = dd[i + j], b = dd[i + j + stride];
                            dd[i + j] = a + b;
                            dd[i + j + stride] = a - b;
                        }
                    }
                }
            }
            max_abs = 0.0f;
            for (int32_t d = 0; d < ffn; ++d) {
                const float av = buf[d] < 0 ? -buf[d] : buf[d];
                if (av > max_abs) max_abs = av;
            }
            float row_scale = max_abs / 127.0f;
            if (row_scale < 1e-30f) row_scale = 1e-30f;
            const float isc = 1.0f / row_scale;
            const int8_t* wr = w_down + static_cast<size_t>(hh) * ffn;
            float acc = 0.0f;
            for (int32_t d = 0; d < ffn; ++d) {
                int qq = static_cast<int>(std::rint(buf[d] * isc));
                if (qq < -127) qq = -127;
                if (qq > 127) qq = 127;
                acc += static_cast<float>(qq) * static_cast<float>(wr[d]);
            }
            acc *= w_down_scale[hh];
            if (x_residual) acc += f32_of_bf16(x_residual[static_cast<size_t>(m) * hidden + hh].bits);
            out[static_cast<size_t>(m) * hidden + hh].bits = bf16_bits_of_f32(acc);
        });
    }).wait();
}

}  // namespace kernels
}  // namespace xpu_fusion
