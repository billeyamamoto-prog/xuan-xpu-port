// elementwise_xpu_sycl.cpp — phase 20 GPU smoke: real SYCL device kernels for
// the item-44 elementwise ops (RMSNorm, QK RMSNorm+RoPE, SwiGLU, residual,
// gated residual, bf16 GEMM).  These are the device counterparts of the
// host-stub `ElementwiseXpu` methods in elementwise_xpu.cpp; they are compiled
// ONLY for the phase-20 GPU smoke target (icpx -fsycl) and never linked into
// the host test binaries.
//
// Rules: kernels see device pointers only; one launch <= 98,304 work-items;
// f32 accumulation, single bf16 RNE output cast (same rounding as the host
// reference).
#include "elementwise_xpu.hpp"
#include "bf16_rne.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace xpu_elementwise {
namespace sycl_smoke {

using namespace sycl;

namespace {
constexpr int32_t kMaxWI = 98304;

// Portable bf16 bits -> f32 (device + host).
inline float to_f32(__hip_bfloat16 v) {
    const uint32_t u = static_cast<uint32_t>(v.bits) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}
// f32 -> bf16 RNE storage (same rounding as bf16_rne.hpp f32_to_bf16_rne).
inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline __hip_bfloat16 bf16_from_f32(float f) { return __hip_bfloat16(f32_to_bf16_bits(f)); }
}  // namespace

bool rmsnorm_bf16_device(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* w,
                         __hip_bfloat16* y, int32_t rows, int32_t dims, float eps,
                         std::string* err) {
    if (!x || !w || !y || rows <= 0 || dims <= 0) {
        if (err) *err = "rmsnorm: invalid args";
        return false;
    }
    const int64_t total = static_cast<int64_t>(rows) * dims;
    if (total > kMaxWI) {
        if (err) *err = "rmsnorm: work-items exceed cap";
        return false;
    }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(total)), [=](id<1> idx) {
            const int64_t t = static_cast<int64_t>(idx[0]);
            const int32_t r = static_cast<int32_t>(t / dims);
            const int32_t d = static_cast<int32_t>(t - static_cast<int64_t>(r) * dims);
            const __hip_bfloat16* xr = x + static_cast<size_t>(r) * dims;
            float ss = 0.0f;
            for (int32_t k = 0; k < dims; ++k) {
                const float v = to_f32(xr[k]);
                ss += v * v;
            }
            const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(dims) + eps);
            const float v = to_f32(xr[d]) * rstd * to_f32(w[d]);
            y[t] = bf16_from_f32(v);
        });
    }).wait();
    return true;
}

bool swiglu_bf16_device(queue& q, const __hip_bfloat16* gate, const __hip_bfloat16* up,
                        __hip_bfloat16* out, int32_t rows, int32_t ffn, std::string* err) {
    if (!gate || !up || !out || rows <= 0 || ffn <= 0) {
        if (err) *err = "swiglu: invalid args";
        return false;
    }
    const int64_t total = static_cast<int64_t>(rows) * ffn;
    if (total > kMaxWI) { if (err) *err = "swiglu: work-items exceed cap"; return false; }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(total)), [=](id<1> idx) {
            const int64_t t = static_cast<int64_t>(idx[0]);
            const float g = to_f32(gate[t]);
            const float u = to_f32(up[t]);
            const float silu = g / (1.0f + std::exp(-g));
            out[t] = bf16_from_f32(silu * u);
        });
    }).wait();
    return true;
}

bool residual_add_bf16_device(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* delta,
                              __hip_bfloat16* out, int64_t n, std::string* err) {
    if (!x || !delta || !out || n <= 0 || n > kMaxWI) {
        if (err) *err = "residual_add: invalid args";
        return false;
    }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(n)), [=](id<1> idx) {
            const int64_t i = static_cast<int64_t>(idx[0]);
            out[i] = bf16_from_f32(to_f32(x[i]) + to_f32(delta[i]));
        });
    }).wait();
    return true;
}

bool gated_residual_bf16_device(queue& q, const __hip_bfloat16* x, const __hip_bfloat16* gate,
                                const __hip_bfloat16* value, __hip_bfloat16* out, int64_t n,
                                std::string* err) {
    if (!x || !gate || !value || !out || n <= 0 || n > kMaxWI) {
        if (err) *err = "gated_residual: invalid args";
        return false;
    }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(n)), [=](id<1> idx) {
            const int64_t i = static_cast<int64_t>(idx[0]);
            out[i] = bf16_from_f32(to_f32(x[i]) + to_f32(gate[i]) * to_f32(value[i]));
        });
    }).wait();
    return true;
}

bool qk_rmsnorm_rope_device(queue& q, __hip_bfloat16* qkv, int32_t S, int32_t H, int32_t D,
                            int32_t rot_dim, const float* cos_f32, const float* sin_f32,
                            float eps, std::string* err) {
    if (!qkv || S <= 0 || H <= 0 || D <= 0 || !cos_f32 || !sin_f32) {
        if (err) *err = "qk_rmsnorm_rope: invalid args";
        return false;
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) {
        if (err) *err = "qk_rmsnorm_rope: bad rot_dim";
        return false;
    }
    const int32_t half = rot_dim / 2;
    const int64_t row_stride = 3LL * H * D;
    const int64_t jobs = static_cast<int64_t>(S) * H * 2;  // q or k per head
    if (jobs > kMaxWI) { if (err) *err = "qk_rmsnorm_rope: work-items exceed cap"; return false; }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t s = static_cast<int32_t>(g / (H * 2));
            const int32_t rem = static_cast<int32_t>(g - static_cast<int64_t>(s) * H * 2);
            const int32_t h = rem / 2;
            const int32_t qk = rem - h * 2;
            __hip_bfloat16* hd = qkv + static_cast<size_t>(s) * row_stride +
                                 static_cast<size_t>((qk == 0) ? h : (H + h)) * D;
            float ss = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float v = to_f32(hd[d]);
                ss += v * v;
            }
            const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
            for (int32_t d = 0; d < D; ++d) hd[d] = bf16_from_f32(to_f32(hd[d]) * rstd);
            const float* cos_row = cos_f32 + static_cast<size_t>(s) * half;
            const float* sin_row = sin_f32 + static_cast<size_t>(s) * half;
            for (int32_t d = 0; d < half; ++d) {
                const float x0 = to_f32(hd[d]);
                const float x1 = to_f32(hd[d + half]);
                const float c = cos_row[d], sn = sin_row[d];
                hd[d] = bf16_from_f32(x0 * c - x1 * sn);
                hd[d + half] = bf16_from_f32(x0 * sn + x1 * c);
            }
        });
    }).wait();
    return true;
}

bool gemm_bf16_f32acc_bias_bf16out_device(queue& q,
                                          const __hip_bfloat16* A, const __hip_bfloat16* W,
                                          const float* bias, __hip_bfloat16* C,
                                          int32_t M, int32_t N, int32_t K,
                                          std::string* err) {
    if (!A || !W || !C || M <= 0 || N <= 0 || K <= 0) {
        if (err) *err = "gemm: invalid args";
        return false;
    }
    const int64_t jobs = static_cast<int64_t>(M) * N;
    if (jobs > kMaxWI) { if (err) *err = "gemm: work-items exceed cap"; return false; }
    q.submit([&](handler& cgh) {
        cgh.parallel_for(range<1>(static_cast<size_t>(jobs)), [=](id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            const int32_t m = static_cast<int32_t>(g / N);
            const int32_t n = static_cast<int32_t>(g - static_cast<int64_t>(m) * N);
            const __hip_bfloat16* Ar = A + static_cast<size_t>(m) * K;
            const __hip_bfloat16* Wr = W + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) acc += to_f32(Ar[k]) * to_f32(Wr[k]);
            if (bias) acc += bias[n];
            C[g] = bf16_from_f32(acc);
        });
    }).wait();
    return true;
}

}  // namespace sycl_smoke
}  // namespace xpu_elementwise
