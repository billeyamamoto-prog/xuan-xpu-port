// xuan → Intel XPU phase 2 driver (standalone, no torch):
//   - oneDNN scaled INT8 GEMM (xpu_i8_gemm.cpp)
//   - ESIMD ConvRot rotate+quant (convrot_quant_esimd.cpp)
//   - CPU reference + timing + correctness vs CPU + dump for torch comparison
//
// Usage:
//   p2_bench gemm-check | gemm-bench | convrot-check | convrot-bench | e2e |
//            dump-gemm | dump-convrot | all
// Optional env: P2_S = 1024 (default) or 21504 for bench shapes; P2_ITERS (default 20);
//               P2_WARMUP (default 5); P2_DUMP=/tmp/xuan-xpu-p2/dump
//
// SPDX-License-Identifier: Apache-2.0

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Implementations are compiled in the same TU via include (single-TU build keeps
// the build script trivial).
#include "xpu_i8_gemm.cpp"
#include "convrot_quant_esimd.cpp"

using namespace xuan_xpu;

// ============================ gated residual epilogue ============================
// xuan's GemmFusedGatedResidualDesc: x[m,n] (bf16) = bf16(x[m,n] + bf16(gemm_out[m,n]) * gate[mod_row(m), n])
// `mod_row` is given per row (host-built segments expanded to a per-row int32 array for this prototype).
static void launch_gated_residual(const bf16* gemm_bf16, const bf16* gate_table,
                                  const int32_t* mod_row, bf16* x_inout, int64_t M, int64_t N,
                                  sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 9001>>(
            sycl::range<2>((size_t)M, (size_t)((N + 7) / 8)),
            [=](sycl::id<2> id) {
                const int64_t m = id[0], nb = id[1];
                const int64_t n0 = nb * 8;
                const int64_t mr = mod_row[m];
                if (mr < 0) return;
                for (int64_t i = 0; i < 8 && n0 + i < N; ++i) {
                    float dv = static_cast<float>(gemm_bf16[m * N + n0 + i]);
                    float gv = static_cast<float>(gate_table[mr * N + n0 + i]);
                    float xv = static_cast<float>(x_inout[m * N + n0 + i]);
                    x_inout[m * N + n0 + i] = static_cast<bf16>(xv + dv * gv);
                }
            });
    });
}

using bf16 = sycl::ext::oneapi::bfloat16;
using namespace sycl;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Rng {
    std::mt19937 rng;
    explicit Rng(uint32_t seed) : rng(seed) {}
    float unif(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }
    int i8() { return std::uniform_int_distribution<int>(-127, 127)(rng); }
};

static std::vector<uint16_t> f32_to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        uint32_t r = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
        o[i] = (uint16_t)r;
    }
    return o;
}
static std::vector<float> bf16_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u = (uint32_t)v[i] << 16;
        std::memcpy(&o[i], &u, 4);
    }
    return o;
}

// simple fp32 silu and rne int8 quant emulation (matches xuan quant_i8_elem)
static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline int8_t q_i8_elem(float v, float scale) {
    float q = std::nearbyint(v / scale);
    q = std::fmin(std::fmax(q, -127.0f), 127.0f);
    return (int8_t)(int32_t)q;
}

// ============================ CPU references ============================

// CPU reference for the HW scaled linear: out[m,n] = sum_k a[m,k]*w[n,k]*a_scale[m]*w_scale[n] + bias[n]
// (computed in fp64 for reference). a_i8 and w_i8 are int8; a_scale/w_scale f32.
static void cpu_scaled_gemm_ref(const int8_t* a, const int8_t* w, const float* as,
                                const float* ws, const float* bias, double* out, int64_t M,
                                int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int64_t k = 0; k < K; ++k)
                acc += (int64_t)a[m * K + k] * (int64_t)w[n * K + k];
            double v = (double)acc * (double)as[m] * (double)ws[n];
            if (bias) v += (double)bias[n];
            out[m * N + n] = v;
        }
    }
}

// CPU ConvRot quant (matches xuan's radix-4 hadamard, G=256/64) on an f32 row.
static void cpu_convrot_quant(const float* x, int K, int G, int8_t* out_q, float* out_scale) {
    // copy + sqrt(1/G)
    std::vector<float> v(x, x + K);
    const float s = 1.0f / std::sqrt((float)G);
    for (int g = 0; g < K; g += G) {
        // radix-4 FWHT in-place, stages stride 1,4,16,64 (G=256)
        for (int st = 1; st < G; st *= 4) {
            for (int base = 0; base < G; base += 4 * st) {
                for (int j = 0; j < st; ++j) {
                    float a0 = v[g + base + j], a1 = v[g + base + st + j],
                          a2 = v[g + base + 2 * st + j], a3 = v[g + base + 3 * st + j];
                    v[g + base + j] = a0 + a1 + a2 - a3;
                    v[g + base + st + j] = a0 + a1 - a2 + a3;
                    v[g + base + 2 * st + j] = a0 - a1 + a2 + a3;
                    v[g + base + 3 * st + j] = -a0 + a1 + a2 + a3;
                }
            }
        }
    }
    float mx = 0.0f;
    for (int i = 0; i < K; ++i) {
        v[i] *= s;
        mx = std::fmax(mx, std::fabs(v[i]));
    }
    float scale = std::fmax(mx / 127.0f, 1e-30f);
    if (out_scale) *out_scale = scale;
    for (int i = 0; i < K; ++i) out_q[i] = q_i8_elem(v[i], scale);
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)a[i] * (double)a[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}
static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// ============================ device helpers ============================

template <typename T>
static T* d_malloc(sycl::queue& q, size_t n) {
    return sycl::malloc_device<T>(n, q);
}
static void h2d(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    q.memcpy(dst, src, bytes).wait();
}
static void d2h(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    q.memcpy(dst, src, bytes).wait();
}


// ============================ QK RMSNorm + split-half RoPE (port of xuan's general kernel) ============================
// xuan's launch_qk_rmsnorm_rope_split_half_inplace semantics:
//   for each token s and each Q/K head (first 2*H heads of the packed qkv row, stride 3*H*D):
//     v = bf16(qkv[s, head, :D]) -> normalize: x * rstd * norm_w  (rms over D, eps)
//     split-half RoPE with rot_dim: for j in [0, rot_dim/2): (x0,x1)=(v[j],v[j+half]) rotated by (cos,sin)
//     v[j] = x0*cos[j] - x1*sin[j]; v[j+half] = x0*sin[j] + x1*cos[j]; rest unchanged
//     write back bf16.  Q uses q_norm_w, K uses k_norm_w.
static void launch_qk_rmsnorm_rope_bf16(bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                        const float* cos_f, const float* sin_f, int64_t S, int64_t H,
                                        int64_t D, int64_t rot_dim, float eps, sycl::queue& q) {
    const int64_t total = S * 2 * H;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 9101>>(
            sycl::range<1>(total), [=](sycl::id<1> id) {
                const int64_t gidx = id[0];
                const int64_t s = gidx / (2 * H);
                const int64_t qk_h = gidx % (2 * H);
                const bf16* nw = (qk_h >= H) ? k_norm_w : q_norm_w;
                bf16* head = qkv + s * (3 * H * D) + qk_h * D;
                float sq = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    float v = static_cast<float>(head[d]);
                    sq += v * v;
                }
                float rstd = 1.0f / sycl::sqrt(sq / (float)D + eps);
                // normalize into registers (D<=128 typical; use stack array of up to 2048)
                float buf[2048];
                for (int64_t d = 0; d < D; ++d) buf[d] = (static_cast<float>(head[d]) * rstd) * static_cast<float>(nw[d]);
                const int64_t half_rot = rot_dim >> 1;
                const float* crow = cos_f + s * half_rot;
                const float* srow = sin_f + s * half_rot;
                for (int64_t j = 0; j < half_rot; ++j) {
                    float x0 = buf[j], x1 = buf[j + half_rot];
                    float c = crow[j], sn = srow[j];
                    head[j] = static_cast<bf16>(x0 * c - x1 * sn);
                    head[j + half_rot] = static_cast<bf16>(x0 * sn + x1 * c);
                }
                for (int64_t d = rot_dim; d < D; ++d) head[d] = static_cast<bf16>(buf[d]);
            });
    });
}

// ============================ tests for GEMM ============================
// We test the *scaled* GEMM exactly as xuan uses it: a_i8 [M,K], w_i8 [N,K], as[M],
// ws[N], bias[N] -> bf16 [M,N]. Compare vs CPU fp64 reference.
static int test_gemm_correctness(int64_t M, int64_t K, int64_t N, bool scalar_w_scale,
                                 bool with_bias, int iters, double* ms_out) {
    sycl::queue q{sycl::property::queue::in_order()};
    Rng rng(1234 + (uint32_t)(M * 7 + K * 13 + N * 17));
    std::vector<int8_t> a((size_t)M * K), w((size_t)N * K);
    for (auto& x : a) x = (int8_t)rng.i8();
    for (auto& x : w) x = (int8_t)rng.i8();
    std::vector<float> as(M), ws(N), bias(N);
    for (auto& x : as) x = rng.unif(0.002f, 0.02f);
    for (auto& x : ws) x = rng.unif(0.002f, 0.02f) * (scalar_w_scale ? 0 : 1.0f);
    if (scalar_w_scale)
        for (auto& x : ws) x = 0.01f;
    for (auto& x : bias) x = rng.unif(-0.05f, 0.05f);
    // w_scale scalar: pass single value
    float scalar_ws = 0.01f;

    int8_t* da = d_malloc<int8_t>(q, (size_t)M * K);
    int8_t* dw = d_malloc<int8_t>(q, (size_t)N * K);
    float *das = d_malloc<float>(q, M), *dws = d_malloc<float>(q, N), *dbias = d_malloc<float>(q, N);
    bf16* dout = d_malloc<bf16>(q, (size_t)M * N);
    float* doutf = d_malloc<float>(q, (size_t)M * N);
    h2d(q, da, a.data(), a.size());
    h2d(q, dw, w.data(), w.size());
    h2d(q, das, as.data(), M * 4);
    if (scalar_w_scale) h2d(q, dws, &scalar_ws, 4);
    else h2d(q, dws, ws.data(), N * 4);
    if (with_bias) h2d(q, dbias, bias.data(), N * 4);

    const float* ws_ptr = scalar_w_scale ? dws : dws;

    // probe impl
    const char* impl = xpu_i8_gemm_probe(M, K, N, 0, with_bias, scalar_w_scale, 0, &q);
    printf("[gemm] M=%ld N=%ld K=%ld impl(f32,no-bias)=%s\n", (long)M, (long)N, (long)K, impl);

    // correctness in f32 output (compare vs fp64 ref on a slice to keep CPU cost sane)
    int rc = xpu_i8_gemm_f32(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0,
                             with_bias ? dbias : nullptr, doutf, M, K, N, &q, &impl);
    if (rc != 0) { printf("[gemm] FAIL rc=%d\n", rc); return 1; }
    std::vector<float> hout((size_t)M * N);
    d2h(q, hout.data(), doutf, (size_t)M * N * 4);
    // reference on first min(M,8) rows, all N cols
    int64_t mchk = std::min<int64_t>(M, 8);
    std::vector<double> ref((size_t)mchk * N);
    std::vector<int8_t> arow((size_t)mchk * K);
    for (int64_t m = 0; m < mchk; ++m) std::memcpy(&arow[m * K], &a[m * K], K);
    std::vector<float> ws_for_ref = scalar_w_scale ? std::vector<float>(N, scalar_ws) : ws;
    cpu_scaled_gemm_ref(arow.data(), w.data(), as.data(), ws_for_ref.data(),
                        with_bias ? bias.data() : nullptr, ref.data(), mchk, N, K);
    std::vector<float> reff(ref.begin(), ref.end());
    std::vector<float> got(hout.begin(), hout.begin() + (size_t)mchk * N);
    printf("[gemm-check] M=%ld N=%ld K=%ld rows=%ld: relL2=%.3e maxabs=%.3e\n", (long)M, (long)N,
           (long)K, (long)mchk, rel_l2(reff, got), max_abs_diff(reff, got));

    // bf16 output check (compare vs f32 out cast bf16)
    rc = xpu_i8_gemm_bf16(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0,
                          with_bias ? dbias : nullptr, nullptr, dout, M, K, N, &q, &impl);
    if (rc != 0) { printf("[gemm] FAIL rc=%d\n", rc); return 1; }
    std::vector<uint16_t> hbf((size_t)M * N);
    d2h(q, hbf.data(), dout, (size_t)M * N * 2);
    std::vector<float> hbf_f = bf16_to_f32(hbf);
    printf("[gemm-check-bf16] relL2(vs fp64 ref)=%.3e (half-rounded loss expected)\n",
           rel_l2(reff, std::vector<float>(hbf_f.begin(), hbf_f.begin() + (size_t)mchk * N)));

    // timing (f32 out, includes scale+bias primitive; no separate epilogue)
    if (iters > 0) {
        int warm = 5;
        for (int i = 0; i < warm; ++i)
            xpu_i8_gemm_f32(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0, with_bias ? dbias : nullptr,
                            doutf, M, K, N, &q, &impl);
        q.wait();
        std::vector<double> ts;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            xpu_i8_gemm_f32(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0,
                            with_bias ? dbias : nullptr, doutf, M, K, N, &q, &impl);
            q.wait();
            ts.push_back(now_ms() - t0);
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size() / 2];
        double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("[gemm-bench f32+bias] M=%ld N=%ld K=%ld median=%.4f ms  %.1f TOPS\n", (long)M,
               (long)N, (long)K, med, flops / (med * 1e9));
        if (ms_out) *ms_out = med;

        // also time bf16 output
        for (int i = 0; i < warm; ++i)
            xpu_i8_gemm_bf16(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0,
                             with_bias ? dbias : nullptr, nullptr, dout, M, K, N, &q, &impl);
        q.wait();
        ts.clear();
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            xpu_i8_gemm_bf16(da, dw, das, ws_ptr, scalar_w_scale ? 1 : 0,
                             with_bias ? dbias : nullptr, nullptr, dout, M, K, N, &q, &impl);
            q.wait();
            ts.push_back(now_ms() - t0);
        }
        std::sort(ts.begin(), ts.end());
        double med2 = ts[ts.size() / 2];
        printf("[gemm-bench bf16+bias] M=%ld N=%ld K=%ld median=%.4f ms  %.1f TOPS\n", (long)M,
               (long)N, (long)K, med2, flops / (med2 * 1e9));
        if (ms_out) *ms_out = med2;
    }
    sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q); sycl::free(dws, q);
    sycl::free(dbias, q); sycl::free(dout, q); sycl::free(doutf, q);
    return 0;
}

// ============================ ConvRot checks ============================
static int test_convrot_correctness(int64_t M, int64_t K, int G) {
    sycl::queue q{sycl::property::queue::in_order()};
    Rng rng(4242 + (uint32_t)(M * 3 + K * 5 + G));
    std::vector<float> x((size_t)M * K);
    for (auto& v : x) v = rng.unif(-1.0f, 1.0f);
    // round through bf16 to mimic activation input
    std::vector<uint16_t> xbf = f32_to_bf16(x);
    std::vector<float> xb = bf16_to_f32(xbf);

    bf16* dx = d_malloc<bf16>(q, (size_t)M * K);
    int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
    float* ds = d_malloc<float>(q, M);
    h2d(q, dx, xbf.data(), xbf.size() * 2);

    auto get_impl = [&](long long* out) {
        // just a marker: return kernel name string
        return (const char*)"xuan_xpu::launch_convrot_quant_esimd";
    };
    (void)get_impl;
    int rc = launch_convrot_quant_i8(dx, dq, ds, (int)M, (int)K, G, /*apply_silu=*/false, &q);
    if (rc != 0) { printf("[convrot] FAIL rc=%d\n", rc); return 1; }
    std::vector<int8_t> hq((size_t)M * K);
    std::vector<float> hs(M);
    d2h(q, hq.data(), dq, hq.size());
    d2h(q, hs.data(), ds, M * 4);

    int diff = 0;
    double srel = 0;
    int64_t nchk = std::min<int64_t>(M, 16);
    for (int64_t m = 0; m < nchk; ++m) {
        std::vector<int8_t> rq(K);
        float rs;
        cpu_convrot_quant(&xb[m * K], (int)K, G, rq.data(), &rs);
        srel = std::max(srel, (double)std::fabs(hs[m] - rs) / std::max(1e-30, (double)rs));
        for (int k = 0; k < K; ++k) diff += (rq[k] != hq[m * K + k]);
    }
    printf("[convrot-check] M=%ld K=%ld G=%d rows=%ld: scale max rel err=%.3e, quantized elements differing=%d/%ld\n",
           (long)M, (long)K, G, (long)nchk, srel, diff, (long)nchk * K);
    sycl::free(dx, q); sycl::free(dq, q); sycl::free(ds, q);
    return diff == 0 ? 0 : 1;
}

// ConvRot bench: full [M,K] matrix rotate+quant.
static double bench_convrot(int64_t M, int64_t K, int G, int iters) {
    sycl::queue q{sycl::property::queue::in_order()};
    Rng rng(99);
    std::vector<uint16_t> xbf((size_t)M * K);
    {
        std::vector<float> xf((size_t)M * K);
        for (auto& v : xf) v = rng.unif(-1, 1);
        xbf = f32_to_bf16(xf);
    }
    bf16* dx = d_malloc<bf16>(q, (size_t)M * K);
    int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
    int* dsc = d_malloc<int>(q, 0);
    float* ds = d_malloc<float>(q, M);
    h2d(q, dx, xbf.data(), xbf.size() * 2);
    (void)dsc;
    for (int i = 0; i < 3; ++i)
        launch_convrot_quant_i8(dx, dq, ds, (int)M, (int)K, G, false, &q);
    q.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        launch_convrot_quant_i8(dx, dq, ds, (int)M, (int)K, G, false, &q);
        q.wait();
        ts.push_back(now_ms() - t0);
    }
    std::sort(ts.begin(), ts.end());
    double med = ts[ts.size() / 2];
    // bytes: read 2*M*K + write M*K + scales
    double gbytes = ((double)M * K * 3 + M * 4) / 1e9;
    printf("[convrot-bench] M=%ld K=%ld G=%d median=%.4f ms  %.1f GB/s  %.3f T elems/s\n", (long)M,
           (long)K, G, med, gbytes / (med / 1e3), (double)M * K / (med * 1e6));
    sycl::free(dx, q); sycl::free(dq, q); sycl::free(ds, q);
    return med;
}

// ============================ e2e: rotate+quant -> GEMM ============================
// Full H3 linear path: x_bf16[M,K] -> ConvRot quant (x_scale[M], a_i8) -> GEMM (w_i8[N,K],
// w_scale[N], bias[N]) -> out_bf16[M,N]. Compare vs fp32 (bf16 x * fp32-ish dequant W).
static void e2e_path(int64_t M, int64_t N, int64_t K, int G, int iters, bool bench) {
    sycl::queue q{sycl::property::queue::in_order()};
    Rng rng(777 + (uint32_t)(M + N + K));
    // activation: bf16
    std::vector<float> xf((size_t)M * K);
    for (auto& v : xf) v = rng.unif(-1.0f, 1.0f) * 1.5f;
    std::vector<uint16_t> xbf = f32_to_bf16(xf);
    std::vector<float> xb = bf16_to_f32(xbf);
    // weight: quantised via CPU ConvRot (N rows, K cols; no activation rotation on W
    // here because w_i8 is the "already ConvRot'd" stored weight, same as xuan w.qdata
    // which is rotated during model conversion; values random i8 for timing/correctness)
    std::vector<int8_t> wq((size_t)N * K);
    for (auto& v : wq) v = (int8_t)rng.i8();
    std::vector<float> ws(N), bias(N);
    for (auto& v : ws) v = rng.unif(0.001f, 0.01f);
    for (auto& v : bias) v = rng.unif(-0.01f, 0.01f);

    bf16* dx = d_malloc<bf16>(q, (size_t)M * K);
    int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
    float* das = d_malloc<float>(q, M);
    int8_t* dw = d_malloc<int8_t>(q, (size_t)N * K);
    float* dws = d_malloc<float>(q, N);
    float* dbias = d_malloc<float>(q, N);
    bf16* dout = d_malloc<bf16>(q, (size_t)M * N);
    h2d(q, dx, xbf.data(), xbf.size() * 2);
    h2d(q, dw, wq.data(), wq.size());
    h2d(q, dws, ws.data(), N * 4);
    h2d(q, dbias, bias.data(), N * 4);

    auto run_once = [&]() {
        launch_convrot_quant_i8(dx, dq, das, (int)M, (int)K, G, false, &q);
        const char* impl = nullptr;
        xpu_i8_gemm_bf16(dq, dw, das, dws, 0, dbias, nullptr, dout, M, K, N, &q, &impl);
    };
    run_once();
    q.wait();

    // correctness: fp32 reference of linear on the original (unrotated) x and dequant W
    // Weight is random i8 with scale, so fp32 reference is: xb @ (wq * ws)^T + bias.
    int64_t mchk = std::min<int64_t>(M, 16);
    std::vector<double> ref((size_t)mchk * N, 0.0);
    std::vector<int8_t> hq((size_t)mchk * K);
    std::vector<float> hsc(mchk);
    d2h(q, hq.data(), dq, hq.size());
    d2h(q, hsc.data(), das, mchk * 4);
    // quantised path value using device quant result (to isolate GEMM scale path)
    std::vector<double> ref_q((size_t)mchk * N, 0.0);
    for (int64_t m = 0; m < mchk; ++m)
        for (int64_t n = 0; n < N; ++n) {
            int64_t accq = 0;
            for (int64_t k = 0; k < K; ++k) accq += (int64_t)hq[m * K + k] * (int64_t)wq[n * K + k];
            ref_q[m * N + n] = (double)accq * hsc[m] * ws[n] + bias[n];
            double acc = 0;
            for (int64_t k = 0; k < K; ++k) acc += (double)xb[m * K + k] * (double)wq[n * K + k] * ws[n];
            ref[m * N + n] = acc + bias[n];
        }
    std::vector<uint16_t> hbf((size_t)M * N);
    d2h(q, hbf.data(), dout, hbf.size() * 2);
    std::vector<float> hbff = bf16_to_f32(hbf);
    std::vector<float> got(hbff.begin(), hbff.begin() + (size_t)mchk * N);
    std::vector<float> rqf(ref_q.begin(), ref_q.end());
    std::vector<float> rf(ref.begin(), ref.end());
    printf("[e2e] M=%ld N=%ld K=%ld G=%d: relL2(vs exact int8-scaled ref)=%.3e  relL2(vs fp32 x@W)=%.3e  maxabs(fp32)=%.3e\n",
           (long)M, (long)N, (long)K, G, rel_l2(rqf, got), rel_l2(rf, got),
           max_abs_diff(rf, got));

    if (bench) {
        for (int i = 0; i < 3; ++i) run_once();
        q.wait();
        std::vector<double> ts;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            run_once();
            q.wait();
            ts.push_back(now_ms() - t0);
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size() / 2];
        double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("[e2e-bench] M=%ld N=%ld K=%ld G=%d median=%.4f ms  %.1f TOPS (rotate+quant+GEMM+bias)\n",
               (long)M, (long)N, (long)K, G, med, flops / (med * 1e9));
    }
    sycl::free(dx, q); sycl::free(dq, q); sycl::free(das, q); sycl::free(dw, q);
    sycl::free(dws, q); sycl::free(dbias, q); sycl::free(dout, q);
}

// ============================ main ============================
int main(int argc, char** argv) {
    std::string cmd = argc > 1 ? argv[1] : "all";
    printf("device: %s\n",
           sycl::queue{sycl::property::queue::in_order()}.get_device()
               .get_info<sycl::info::device::name>()
               .c_str());

    if (cmd == "gemm-check") {
        test_gemm_correctness(64, 512, 256, false, false, 0, nullptr);
        test_gemm_correctness(64, 512, 256, false, true, 0, nullptr);
        test_gemm_correctness(64, 512, 256, true, true, 0, nullptr);
        test_gemm_correctness(1024, 1024, 2048, false, true, 0, nullptr);
        return 0;
    }
    if (cmd == "gemm-bench") {
        const char* S = getenv("P2_S");
        int s = S ? atoi(S) : 1024;
        int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 20;
        struct Shape { const char* name; int64_t N, K; };
        Shape shapes[4] = {{"qkv", 21504, 5376}, {"out", 5376, 7168},
                           {"fc1", 28672, 5376}, {"fc2", 5376, 14336}};
        double total = 0;
        for (auto& sh : shapes) {
            double ms = 0;
            test_gemm_correctness(s, sh.K, sh.N, false, true, iters, &ms);
            total += ms;
            printf("[gemm-bench] %s S=%d: %.4f ms\n", sh.name, s, ms);
        }
        printf("[gemm-bench] 4-GEMM total (bf16+bias+scales, oneDNN only, no quant): %.3f ms\n",
               total);
        return 0;
    }
    if (cmd == "convrot-check") {
        int rc = 0;
        rc |= test_convrot_correctness(16, 1024, 256);
        rc |= test_convrot_correctness(16, 5376, 256);
        rc |= test_convrot_correctness(16, 1024, 64);
        rc |= test_convrot_correctness(8, 7168, 256);
        return rc;
    }
    if (cmd == "convrot-bench") {
        int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 20;
        bench_convrot(1024, 5376, 256, iters);
        bench_convrot(1024, 21504, 256, iters);
        bench_convrot(21504, 5376, 256, iters);
        bench_convrot(21504, 28672, 256, iters);
        bench_convrot(21504, 5376, 64, iters);
        return 0;
    }
    if (cmd == "e2e") {
        int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 20;
        // full H3 linear shapes, S=1024 and S=21504
        struct Shape { const char* name; int64_t N, K; };
        Shape shapes[4] = {{"qkv", 21504, 5376}, {"out", 5376, 7168},
                           {"fc1", 28672, 5376}, {"fc2", 5376, 14336}};
        for (int s : {1024, 21504}) {
            double total = 0;
            for (auto& sh : shapes) {
                e2e_path(s, sh.N, sh.K, 256, iters, true);
            }
        }
        return 0;
    }
    if (cmd == "e2e-gated") {
        // H3 out_proj / fc2 style: x_inout[M,N] += bf16(gemm) * gate[mod_row, N]
        sycl::queue q{sycl::property::queue::in_order()};
        int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 10;
        for (int64_t M : {(int64_t)1024, (int64_t)21504}) {
            int64_t N = 5376, K = 7168;
            Rng rng(555);
            std::vector<int8_t> wq((size_t)N * K);
            for (auto& v : wq) v = (int8_t)rng.i8();
            std::vector<float> ws(N), xf((size_t)M * N);
            for (auto& v : ws) v = rng.unif(0.001f, 0.01f);
            for (auto& v : xf) v = rng.unif(-1, 1);
            auto xbf = f32_to_bf16(xf);
            std::vector<float> gf((size_t)4 * N);
            for (auto& v : gf) v = rng.unif(0.5f, 1.5f);
            auto gbf = f32_to_bf16(gf);
            std::vector<int32_t> mrow((size_t)M);
            for (int64_t m = 0; m < M; ++m) mrow[m] = (int32_t)((m / (M / 4)) % 4);
            bf16 *dx = d_malloc<bf16>(q, (size_t)M * N), *dg = d_malloc<bf16>(q, 4 * N),
                 *dgemm = d_malloc<bf16>(q, (size_t)M * N);
            int32_t* dmr = d_malloc<int32_t>(q, M);
            h2d(q, dx, xbf.data(), xbf.size() * 2); h2d(q, dg, gbf.data(), gbf.size() * 2);
            h2d(q, dmr, mrow.data(), M * 4);
            for (int i = 0; i < 3; ++i) launch_gated_residual(dgemm, dg, dmr, dx, M, N, q);
            q.wait();
            std::vector<double> ts;
            for (int i = 0; i < iters; ++i) {
                double t0 = now_ms();
                launch_gated_residual(dgemm, dg, dmr, dx, M, N, q);
                q.wait();
                ts.push_back(now_ms() - t0);
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[ts.size() / 2];
            printf("[e2e-gated-bench] epilogue only M=%ld N=%ld: %.4f ms\n", (long)M, (long)N, med);
            sycl::free(dx, q); sycl::free(dg, q); sycl::free(dgemm, q); sycl::free(dmr, q);
        }
        return 0;
    }
    if (cmd == "block0-mlp") {
        // Real block-0 MLP path with ConvRot int8: x bf16[S,5376] ->
        //   fc1: ConvRot-quant x (ESIMD) -> oneDNN scaled GEMM (rotated weight q1) -> bf16 y [S,28672]
        //   swiglu: silu(gate)*up in f32 -> bf16 -> ConvRot quant -> GEMM fc2 -> bf16 z [S,5376]
        // Compare vs fp32 reference (original dequantised weights).
        const char* dir = getenv("P2_DIR");
        if (!dir) { printf("P2_DIR required\n"); return 2; }
        std::string D(dir);
        int64_t S = getenv("P2_S") ? atoll(getenv("P2_S")) : 64;
        int64_t H = 5376, FFN = 14336;
        auto readfile = [&](const std::string& p, void* dst, size_t n) {
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) { printf("cannot open %s\n", p.c_str()); exit(3); }
            size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
        };
        sycl::queue q{sycl::property::queue::in_order()};
        std::vector<uint16_t> xbf((size_t)S * H);
        readfile(D + "/b0_x.bf16", xbf.data(), xbf.size() * 2);
        std::vector<int8_t> w1((size_t)28672 * H), w2((size_t)5376 * (2 * FFN));
        readfile(D + "/b0_fc1_rot.i8", w1.data(), w1.size());
        readfile(D + "/b0_fc2_rot.i8", w2.data(), w2.size());
        std::vector<float> ws1(28672), ws2(5376);
        readfile(D + "/b0_fc1_rot_ws.f32", ws1.data(), ws1.size() * 4);
        readfile(D + "/b0_fc2_rot_ws.f32", ws2.data(), ws2.size() * 4);
        bf16* dx = d_malloc<bf16>(q, (size_t)S * H);
        int8_t* dq = d_malloc<int8_t>(q, (size_t)S * H);
        float* dsc = d_malloc<float>(q, S);
        int8_t* dw1 = d_malloc<int8_t>(q, w1.size());
        int8_t* dw2 = d_malloc<int8_t>(q, w2.size());
        float* dws1 = d_malloc<float>(q, 28672);
        float* dws2 = d_malloc<float>(q, 5376);
        bf16* dy = d_malloc<bf16>(q, (size_t)S * 28672);
        bf16* dz = d_malloc<bf16>(q, (size_t)S * H);
        int8_t* dq2 = d_malloc<int8_t>(q, (size_t)S * FFN);
        float* dsc2 = d_malloc<float>(q, S);
        h2d(q, dx, xbf.data(), xbf.size() * 2);
        h2d(q, dw1, w1.data(), w1.size());
        h2d(q, dw2, w2.data(), w2.size());
        h2d(q, dws1, ws1.data(), ws1.size() * 4);
        h2d(q, dws2, ws2.data(), ws2.size() * 4);
        launch_convrot_quant_i8(dx, dq, dsc, (int)S, (int)H, 256, false, &q);
        const char* impl = nullptr;
        xpu_i8_gemm_bf16(dq, dw1, dsc, dws1, 0, nullptr, nullptr, dy, S, H, 28672, &q, &impl);
        q.wait();
        std::vector<uint16_t> hy((size_t)S * 28672);
        d2h(q, hy.data(), dy, hy.size() * 2);
        std::vector<uint16_t> hs((size_t)S * FFN);
        for (int64_t i = 0; i < (int64_t)S * FFN; ++i) {
            int64_t row = i / FFN, j = i % FFN;
            float g = bf16_to_f32(std::vector<uint16_t>{hy[row * 28672 + j]})[0];
            float u = bf16_to_f32(std::vector<uint16_t>{hy[row * 28672 + FFN + j]})[0];
            float sv = g / (1.0f + std::exp(-g)) * u;
            hs[i] = f32_to_bf16(std::vector<float>{sv})[0];
        }
        bf16* ds = d_malloc<bf16>(q, hs.size());
        h2d(q, ds, hs.data(), hs.size() * 2);
        launch_convrot_quant_i8(ds, dq2, dsc2, (int)S, (int)FFN, 256, false, &q);
        xpu_i8_gemm_bf16(dq2, dw2, dsc2, dws2, 0, nullptr, nullptr, dz, S, FFN, 5376, &q, &impl);
        q.wait();
        std::vector<uint16_t> hz((size_t)S * H);
        d2h(q, hz.data(), dz, hz.size() * 2);
        auto got = bf16_to_f32(hz);
        std::vector<float> ref((size_t)S * H);
        readfile(D + "/b0_ref_mlp.f32", ref.data(), ref.size() * 4);
        printf("[block0-mlp] S=%ld H=%ld FFN=%ld impl=%s\n", (long)S, (long)H, (long)FFN, impl ? impl : "?");
        printf("[block0-mlp] ConvRot int8 MLP (fc1->swiglu->fc2) vs fp32 relL2=%.4e maxabs=%.4e\n",
               rel_l2(ref, got), max_abs_diff(ref, got));
        {
            int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 5;
            for (int it = 0; it < 2; ++it) {
                launch_convrot_quant_i8(dx, dq, dsc, (int)S, (int)H, 256, false, &q);
                xpu_i8_gemm_bf16(dq, dw1, dsc, dws1, 0, nullptr, nullptr, dy, S, H, 28672, &q, &impl);
                launch_convrot_quant_i8(ds, dq2, dsc2, (int)S, (int)FFN, 256, false, &q);
                xpu_i8_gemm_bf16(dq2, dw2, dsc2, dws2, 0, nullptr, nullptr, dz, S, FFN, 5376, &q, &impl);
                q.wait();
            }
            std::vector<double> ts;
            for (int it = 0; it < iters; ++it) {
                double t0 = now_ms();
                launch_convrot_quant_i8(dx, dq, dsc, (int)S, (int)H, 256, false, &q);
                xpu_i8_gemm_bf16(dq, dw1, dsc, dws1, 0, nullptr, nullptr, dy, S, H, 28672, &q, &impl);
                launch_convrot_quant_i8(ds, dq2, dsc2, (int)S, (int)FFN, 256, false, &q);
                xpu_i8_gemm_bf16(dq2, dw2, dsc2, dws2, 0, nullptr, nullptr, dz, S, FFN, 5376, &q, &impl);
                q.wait();
                ts.push_back(now_ms() - t0);
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[ts.size() / 2];
            double flops = 2.0 * S * (28672.0 * 5376.0 + 5376.0 * 14336.0);
            printf("[block0-mlp-bench] S=%ld full MLP path (ConvRot quant + GEMM x2 + host swiglu) median=%.4f ms %.1f TOPS\n",
                   (long)S, med, flops / (med * 1e9));
        }
        sycl::free(dx, q); sycl::free(dq, q); sycl::free(dsc, q); sycl::free(dw1, q);
        sycl::free(dw2, q); sycl::free(dws1, q); sycl::free(dws2, q); sycl::free(dy, q);
        sycl::free(dz, q); sycl::free(dq2, q); sycl::free(dsc2, q); sycl::free(ds, q);
        return 0;
    }
    if (cmd == "dump-gemm") {
        int64_t M = getenv("P2_M") ? atoll(getenv("P2_M")) : 64;
        int64_t K = getenv("P2_K") ? atoll(getenv("P2_K")) : 5376;
        int64_t N = getenv("P2_N") ? atoll(getenv("P2_N")) : 21504;
        int G = getenv("P2_G") ? atoi(getenv("P2_G")) : 256;
        const char* xpath = getenv("P2_X");
        const char* wqpath = getenv("P2_WQ");
        const char* wspath = getenv("P2_WS");
        const char* bpath = getenv("P2_BIAS");
        const char* opath = getenv("P2_OUT");
        auto readfile = [&](const char* p, void* dst, size_t n) {
            FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(3); }
            size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
        };
        std::vector<uint16_t> xbf((size_t)M * K);
        readfile(xpath, xbf.data(), xbf.size() * 2);
        std::vector<int8_t> wq((size_t)N * K);
        readfile(wqpath, wq.data(), wq.size());
        std::vector<float> ws(N), bias(N);
        readfile(wspath, ws.data(), N * 4);
        if (bpath) readfile(bpath, bias.data(), N * 4);
        sycl::queue q{sycl::property::queue::in_order()};
        bf16* dx = d_malloc<bf16>(q, xbf.size());
        int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
        int8_t* dw = d_malloc<int8_t>(q, wq.size());
        float *ds = d_malloc<float>(q, M), *dws = d_malloc<float>(q, N), *db = d_malloc<float>(q, N);
        bf16* dout = d_malloc<bf16>(q, (size_t)M * N);
        h2d(q, dx, xbf.data(), xbf.size() * 2);
        h2d(q, dw, wq.data(), wq.size());
        h2d(q, dws, ws.data(), N * 4);
        h2d(q, db, bias.data(), N * 4);
        launch_convrot_quant_i8(dx, dq, ds, (int)M, (int)K, G, false, &q);
        const char* impl = nullptr;
        xpu_i8_gemm_bf16(dq, dw, ds, dws, 0, bpath ? db : nullptr, nullptr, dout, M, K, N, &q, &impl);
        q.wait();
        std::vector<uint16_t> hbf((size_t)M * N);
        d2h(q, hbf.data(), dout, hbf.size() * 2);
        if (opath) { FILE* f = fopen(opath, "wb"); fwrite(hbf.data(), 2, hbf.size(), f); fclose(f); }
        printf("[dump-gemm] M=%ld K=%ld N=%ld G=%d impl=%s out=%s\n", (long)M, (long)K, (long)N, G, impl, opath ? opath : "-");
        return 0;
    }
    if (cmd == "dump-convrot") {
        int64_t M = getenv("P2_M") ? atoll(getenv("P2_M")) : 64;
        int64_t K = getenv("P2_K") ? atoll(getenv("P2_K")) : 5376;
        int G = getenv("P2_G") ? atoi(getenv("P2_G")) : 256;
        const char* xpath = getenv("P2_X");
        const char* qpath = getenv("P2_OUTQ");
        const char* spath = getenv("P2_OUTS");
        auto readfile = [&](const char* p, void* dst, size_t n) {
            FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(3); }
            size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
        };
        std::vector<uint16_t> xbf((size_t)M * K);
        readfile(xpath, xbf.data(), xbf.size() * 2);
        sycl::queue q{sycl::property::queue::in_order()};
        bf16* dx = d_malloc<bf16>(q, xbf.size());
        int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
        float* ds = d_malloc<float>(q, M);
        h2d(q, dx, xbf.data(), xbf.size() * 2);
        launch_convrot_quant_i8(dx, dq, ds, (int)M, (int)K, G, false, &q);
        q.wait();
        std::vector<int8_t> hq((size_t)M * K); std::vector<float> hs(M);
        d2h(q, hq.data(), dq, hq.size()); d2h(q, hs.data(), ds, M * 4);
        FILE* f = fopen(qpath, "wb"); fwrite(hq.data(), 1, hq.size(), f); fclose(f);
        f = fopen(spath, "wb"); fwrite(hs.data(), 4, hs.size(), f); fclose(f);
        printf("[dump-convrot] M=%ld K=%ld G=%d done\n", (long)M, (long)K, G);
        return 0;
    }
    if (cmd == "qkv-rope") {
        // Single-block partial parity: ConvRot qkv GEMM (ESIMD quant + oneDNN GEMM) -> QK RMSNorm + RoPE,
        // compared against torch reference on real block-0 weights (dumped by make_real3.py).
        const char* dir = getenv("P2_DIR");
        if (!dir) { printf("P2_DIR required\n"); return 2; }
        std::string D(dir);
        int64_t S = getenv("P2_S") ? atoll(getenv("P2_S")) : 64;
        int64_t HID = 5376, NQKV = 21504, HEADS = 56, DH = 128, ROT = 96;
        auto readfile = [&](const std::string& p, void* dst, size_t n) {
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) { printf("cannot open %s\n", p.c_str()); exit(3); }
            size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
        };
        sycl::queue q{sycl::property::queue::in_order()};
        std::vector<uint16_t> xbf((size_t)S * HID);
        readfile(D + "/b0_x.bf16", xbf.data(), xbf.size() * 2);
        std::vector<int8_t> wq((size_t)NQKV * HID);
        readfile(D + "/b0_wqkv_rot.i8", wq.data(), wq.size());
        std::vector<float> ws(NQKV);
        readfile(D + "/b0_wqkv_rot_ws.f32", ws.data(), ws.size() * 4);
        std::vector<uint16_t> qn(128), kn(128);
        readfile(D + "/b0_qnorm.bf16", qn.data(), qn.size() * 2);
        readfile(D + "/b0_knorm.bf16", kn.data(), kn.size() * 2);
        std::vector<float> cosf((size_t)S * (ROT / 2)), sinf((size_t)S * (ROT / 2));
        readfile(D + "/b0_cos.f32", cosf.data(), cosf.size() * 4);
        readfile(D + "/b0_sin.f32", sinf.data(), sinf.size() * 4);

        bf16* dx = d_malloc<bf16>(q, xbf.size());
        int8_t* dq = d_malloc<int8_t>(q, (size_t)S * HID);
        float* dsc = d_malloc<float>(q, S);
        int8_t* dw = d_malloc<int8_t>(q, wq.size());
        float* dws = d_malloc<float>(q, NQKV);
        bf16* dqkv = d_malloc<bf16>(q, (size_t)S * NQKV);
        bf16* dqn = d_malloc<bf16>(q, 128);
        bf16* dkn = d_malloc<bf16>(q, 128);
        float *dc = d_malloc<float>(q, cosf.size()), *ds = d_malloc<float>(q, sinf.size());
        h2d(q, dx, xbf.data(), xbf.size() * 2);
        h2d(q, dw, wq.data(), wq.size());
        h2d(q, dws, ws.data(), ws.size() * 4);
        h2d(q, dqn, qn.data(), qn.size() * 2);
        h2d(q, dkn, kn.data(), kn.size() * 2);
        h2d(q, dc, cosf.data(), cosf.size() * 4);
        h2d(q, ds, sinf.data(), sinf.size() * 4);
        // step 1: convrot quant + oneDNN GEMM
        launch_convrot_quant_i8(dx, dq, dsc, (int)S, (int)HID, 256, false, &q);
        const char* impl = nullptr;
        xpu_i8_gemm_bf16(dq, dw, dsc, dws, 0, nullptr, nullptr, dqkv, S, HID, NQKV, &q, &impl);
        q.wait();
        // step 2: QK rmsnorm+rope in place
        launch_qk_rmsnorm_rope_bf16(dqkv, dqn, dkn, dc, ds, S, HEADS, DH, ROT, 1e-5f, q);
        q.wait();
        std::vector<uint16_t> hqkv((size_t)S * NQKV);
        d2h(q, hqkv.data(), dqkv, hqkv.size() * 2);
        const char* opath = getenv("P2_OUT");
        if (opath) { FILE* f = fopen(opath, "wb"); fwrite(hqkv.data(), 2, hqkv.size(), f); fclose(f); }
        printf("[qkv-rope] S=%ld impl=%s out=%s\n", (long)S, impl ? impl : "?", opath ? opath : "-");
        return 0;
    }
    if (cmd == "block0-attn-out") {
        // Final piece of the single-block partial parity: attention output (torch reference, f32) ->
        // ConvRot quant -> out_proj ConvRot int8 GEMM (rotated weight) -> bf16 delta; then gated residual
        // x_inout += bf16(delta) * gate[mod_row] (xuan's GemmFusedGatedResidualDesc). Compare vs fp32.
        const char* dir = getenv("P2_DIR");
        if (!dir) { printf("P2_DIR required\n"); return 2; }
        std::string D(dir);
        int64_t S = getenv("P2_S") ? atoll(getenv("P2_S")) : 64;
        int64_t HID = 5376, INNER = 7168;
        auto readfile = [&](const std::string& p, void* dst, size_t n) {
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) { printf("cannot open %s\n", p.c_str()); exit(3); }
            size_t r = fread(dst, 1, n, f); (void)r; fclose(f);
        };
        sycl::queue q{sycl::property::queue::in_order()};
        std::vector<float> attn((size_t)S * INNER);
        readfile(D + "/b0_attn_ref.f32", attn.data(), attn.size() * 4);
        auto attn_bf = f32_to_bf16(attn);  // the model would have bf16 attention output
        std::vector<int8_t> wo((size_t)HID * INNER);
        readfile(D + "/b0_wo_rot.i8", wo.data(), wo.size());
        std::vector<float> wso(HID);
        readfile(D + "/b0_wo_rot_ws.f32", wso.data(), wso.size() * 4);
        std::vector<uint16_t> xbf((size_t)S * HID);
        readfile(D + "/b0_x.bf16", xbf.data(), xbf.size() * 2);
        bf16* datt = d_malloc<bf16>(q, attn_bf.size());
        int8_t* dq = d_malloc<int8_t>(q, (size_t)S * INNER);
        float* dsc = d_malloc<float>(q, S);
        int8_t* dw = d_malloc<int8_t>(q, wo.size());
        float* dws = d_malloc<float>(q, HID);
        bf16* dout = d_malloc<bf16>(q, (size_t)S * HID);
        h2d(q, datt, attn_bf.data(), attn_bf.size() * 2);
        h2d(q, dw, wo.data(), wo.size());
        h2d(q, dws, wso.data(), wso.size() * 4);
        launch_convrot_quant_i8(datt, dq, dsc, (int)S, (int)INNER, 256, false, &q);
        const char* impl = nullptr;
        xpu_i8_gemm_bf16(dq, dw, dsc, dws, 0, nullptr, nullptr, dout, S, INNER, HID, &q, &impl);
        q.wait();
        std::vector<uint16_t> hout((size_t)S * HID);
        d2h(q, hout.data(), dout, hout.size() * 2);
        // gated residual in SYCL: x += bf16(delta) * gate
        std::vector<int32_t> mrow((size_t)S, 0);
        std::vector<float> gate((size_t)HID);
        for (auto& v : gate) v = 1.0f;  // gate=1 placeholder (mod tables not dumped); full path needs AdaLN
        auto gbf = f32_to_bf16(gate);
        bf16* dx = d_malloc<bf16>(q, xbf.size());
        bf16* dg = d_malloc<bf16>(q, HID);
        int32_t* dmr = d_malloc<int32_t>(q, S);
        h2d(q, dx, xbf.data(), xbf.size() * 2);
        h2d(q, dg, gbf.data(), gbf.size() * 2);
        h2d(q, dmr, mrow.data(), S * 4);
        launch_gated_residual(dout, dg, dmr, dx, S, HID, q);
        q.wait();
        std::vector<uint16_t> hx((size_t)S * HID);
        d2h(q, hx.data(), dx, hx.size() * 2);
        const char* opath = getenv("P2_OUT");
        if (opath) { FILE* f = fopen(opath, "wb"); fwrite(hx.data(), 2, hx.size(), f); fclose(f); }
        printf("[block0-attn-out] S=%ld impl=%s out=%s\n", (long)S, impl ? impl : "?", opath ? opath : "-");
        return 0;
    }
    if (cmd == "e2e-bench4") {
        // Breakdown of the full H3 linear path per shape: ConvRot quant (ESIMD), oneDNN GEMM(bf16+bias),
        // and sum (rotate+quant+GEMM). No host round trip: synchronous queue per step for honest timings.
        int iters = getenv("P2_ITERS") ? atoi(getenv("P2_ITERS")) : 20;
        struct Shape { const char* name; int64_t N, K; };
        Shape shapes[4] = {{"qkv", 21504, 5376}, {"out", 5376, 7168},
                           {"fc1", 28672, 5376}, {"fc2", 5376, 14336}};
        for (int s : {1024, 21504}) {
            sycl::queue q{sycl::property::queue::in_order()};
            double tot_all = 0, tot_q = 0, tot_g = 0;
            for (auto& sh : shapes) {
                int64_t M = s, N = sh.N, K = sh.K;
                Rng rng(31337 + (uint32_t)(M + N + K));
                std::vector<uint16_t> xbf((size_t)M * K);
                {
                    std::vector<float> xf((size_t)M * K);
                    for (auto& v : xf) v = rng.unif(-1.5f, 1.5f);
                    xbf = f32_to_bf16(xf);
                }
                std::vector<int8_t> wq((size_t)N * K);
                for (auto& v : wq) v = (int8_t)rng.i8();
                std::vector<float> ws(N), bias(N);
                for (auto& v : ws) v = rng.unif(0.001f, 0.01f);
                for (auto& v : bias) v = rng.unif(-0.01f, 0.01f);
                bf16* dx = d_malloc<bf16>(q, (size_t)M * K);
                int8_t* dq = d_malloc<int8_t>(q, (size_t)M * K);
                float* das = d_malloc<float>(q, M);
                int8_t* dw = d_malloc<int8_t>(q, (size_t)N * K);
                float *dws = d_malloc<float>(q, N), *dbias = d_malloc<float>(q, N);
                bf16* dout = d_malloc<bf16>(q, (size_t)M * N);
                h2d(q, dx, xbf.data(), xbf.size() * 2);
                h2d(q, dw, wq.data(), wq.size());
                h2d(q, dws, ws.data(), N * 4);
                h2d(q, dbias, bias.data(), N * 4);
                const char* impl = nullptr;
                for (int i = 0; i < 3; ++i) {
                    launch_convrot_quant_i8(dx, dq, das, (int)M, (int)K, 256, false, &q);
                    xpu_i8_gemm_bf16(dq, dw, das, dws, 0, dbias, nullptr, dout, M, K, N, &q, &impl);
                }
                q.wait();
                std::vector<double> tq, tg;
                for (int i = 0; i < iters; ++i) {
                    double t0 = now_ms();
                    launch_convrot_quant_i8(dx, dq, das, (int)M, (int)K, 256, false, &q);
                    q.wait();
                    double t1 = now_ms();
                    xpu_i8_gemm_bf16(dq, dw, das, dws, 0, dbias, nullptr, dout, M, K, N, &q, &impl);
                    q.wait();
                    double t2 = now_ms();
                    tq.push_back(t1 - t0); tg.push_back(t2 - t1);
                }
                std::sort(tq.begin(), tq.end()); std::sort(tg.begin(), tg.end());
                double mq = tq[iters / 2], mg = tg[iters / 2];
                double flops = 2.0 * M * N * K;
                printf("[e2e-bench4] S=%d %s M=%ld N=%ld K=%ld: quant=%.4f ms gemm=%.4f ms sum=%.4f ms -> %.1f TOPS\n",
                       s, sh.name, (long)M, (long)N, (long)K, mq, mg, mq + mg, flops / ((mq + mg) * 1e9));
                tot_q += mq; tot_g += mg; tot_all += mq + mg;
                sycl::free(dx, q); sycl::free(dq, q); sycl::free(das, q); sycl::free(dw, q);
                sycl::free(dws, q); sycl::free(dbias, q); sycl::free(dout, q);
            }
            double flops = 2.0 * s * (21504.0 * 5376 + 5376.0 * 7168 + 28672.0 * 5376 + 5376.0 * 14336);
            printf("[e2e-bench4] S=%d TOTAL: quant=%.4f ms gemm=%.4f ms sum=%.4f ms -> %.1f TOPS (4 H3 linears)\n",
                   s, tot_q, tot_g, tot_all, flops / (tot_all * 1e9));
        }
        return 0;
    }
    if (cmd == "all") {
        test_gemm_correctness(64, 512, 256, false, true, 0, nullptr);
        test_convrot_correctness(16, 1024, 256);
        return 0;
    }
    printf("unknown command\n");
    return 2;
}
