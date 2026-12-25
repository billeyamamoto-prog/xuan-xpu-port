// xmx_inspec_probe.cpp — STANDALONE B70 probe for the phase 37 XMX fast paths.
//
// RUN THIS FIRST on the B70 (after the Phase 36 incident: out-of-spec
// joint_matrix tiles reset a bcs engine; see XPU_PORT_PHASE36.md §5). It does,
// in order:
//   1. prints the device + full matrix_combinations list + parsed caps;
//   2. checks __hip_bfloat16 (superbuild stub) vs sycl::ext::oneapi::bfloat16
//      bit-identity for a sweep of floats (the bf16 mirror cast assumption);
//   3. runs ONE in-spec int8 joint_matrix GEMM (8x16x32 tiles, M=8, N=16,
//      K=32 — the smallest legal shape) and verifies against a CPU reference;
//   4. repeats with M=7 (tail masking: rows 7..15 must not be written);
//   5. runs ONE in-spec bf16 16x16x16 GEMM and verifies vs CPU.
// Exit code 0 = all green (safe to run the TE fast-path parity matrix);
// anything else = STOP (record the failing step; do NOT retry with different
// tile sizes — that is exactly what caused the Phase 36 reset).
//
// Build (B70):
//   icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
//     -I include -I src \
//     tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp \
//     -o bins/xmx_inspec_probe
// (include the superbuild common/ dir first if the module's sycl.hpp guard
//  is needed, as with te_parity_p36 builds)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <vector>

#include "xmx_fastpath.hpp"
#include "sycl_kernels.hpp"
#include "xmx_tiling.hpp"

using namespace xpu_qwen3vl;   // kernels:: access (module namespace)

namespace {

// phase 39 fix: the superbuild common/sycl stub (oneAPI path) defines
// ::__hip_bfloat16 globally (sycl::ext::oneapi::bfloat16 comes from the real
// oneAPI header); accept either spelling.
#if defined(SYCL_LANGUAGE_VERSION) || defined(__INTEL_LLVM_COMPILER) || defined(__INTEL_CLANG_COMPILER)
using bf16 = ::__hip_bfloat16;
#else
using bf16 = ::__hip_bfloat16;
#endif
using sycl_bf16 = sycl::ext::oneapi::bfloat16;

uint64_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
float rnd(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(lcg(s) % 1000000u) / 1000000.0f;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int check_bf16_type_identity() {
    // bit-identity of the two bf16 types across a float sweep
    for (int i = -65536; i <= 65536; ++i) {
        const float f = float(i) * (1.0f / 512.0f);
        const float a = static_cast<float>(bf16(f));
        const float b = static_cast<float>(sycl_bf16(f));
        if (a != b) {
            std::printf("  FAIL bf16 identity at f=%.9g: hip=%.9g sycl=%.9g\n",
                        double(f), double(a), double(b));
            return 1;
        }
    }
    // a rounding-direction check (RNE, not truncation)
    const float half = 1.0f + (1.0f / 256.0f);   // exactly halfway in bf16
    if (static_cast<float>(sycl_bf16(half)) != 1.0f) {
        std::printf("  FAIL bf16 RNE: half-way value did not round to even\n");
        return 1;
    }
    std::printf("  bf16 type identity hip==sycl for 131073 floats + RNE: OK\n");
    return 0;
}

// CPU reference for the int8 path (exact integer accumulation)
void ref_i8(const std::vector<int8_t>& a, const std::vector<float>& as,
            const std::vector<int8_t>& w, const std::vector<float>& ws,
            std::vector<float>& y, int64_t M, int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int64_t k = 0; k < K; ++k)
                acc += int64_t(a[size_t(m * K + k)]) * int64_t(w[size_t(n * K + k)]);
            y[size_t(m * N + n)] = float(acc) * (as[size_t(m)] * ws[size_t(n)]);
        }
}

// CPU reference for the bf16 path (fp32 acc over bf16-rounded values)
void ref_bf16(const std::vector<float>& a, const std::vector<int8_t>& w,
              const std::vector<float>& ws, std::vector<float>& y,
              int64_t M, int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const float av = static_cast<float>(bf16(a[size_t(m * K + k)]));
                const float wv = static_cast<float>(w[size_t(n * K + k)]);  // exact
                acc += av * wv;
            }
            y[size_t(m * N + n)] = acc * ws[size_t(n)];
        }
}

int run_i8_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 16, K = 32;
    const int64_t rows = 128;   // like rb_.quant_a (128-padded)
    uint64_t seed = 7u + M;
    std::vector<int8_t> a(static_cast<size_t>(rows * K), 0), w(static_cast<size_t>(N * K));
    std::vector<float> as(static_cast<size_t>(M));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : as) v = rnd(seed, 0.01f, 0.05f);
    for (auto& v : ws) v = rnd(seed, 0.01f, 0.05f);
    ref_i8(a, as, w, ws, y_ref, M, N, K);

    int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
    int8_t* dw = static_cast<int8_t*>(sycl::malloc_device(w.size(), q));
    float* das = static_cast<float*>(sycl::malloc_device(as.size(), q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size(), q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size(), q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !das || !dws || !dy || !scr) {
        std::printf("  FAIL device allocations\n");
        return 1;
    }
    q.memcpy(da, a.data(), a.size()).wait();
    q.memcpy(dw, w.data(), w.size()).wait();
    q.memcpy(das, as.data(), as.size() * 4).wait();
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    // canary: fill y with NaN so any out-of-bounds/masked write shows up
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();

    std::string err;
    const bool ok = xmx::i8_gemm(q, da, das, dw, dws, dy, int32_t(M), int32_t(N),
                                 int32_t(K), int32_t(rows), scr,
                                 size_t(xmx::kAccScratchBytes), &err);
    if (!ok) {
        std::printf("  FAIL i8_gemm M=%zu refused: %s\n", size_t(M), err.c_str());
        return 1;
    }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  i8_gemm M=%zu N=16 K=32: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-6 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q);
    sycl::free(dws, q); sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-6) ? 0 : 1;
}

int run_bf16_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 16, K = 16;
    const int64_t rows = 32;
    uint64_t seed = 11u + M;
    std::vector<float> a(size_t(rows * K), 0.0f), w_bf(size_t(N * K));
    std::vector<int8_t> w(size_t(N * K));
    std::vector<float> ws(N), y_ref(size_t(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_bf[size_t(n * K + k)] = static_cast<float>(w[size_t(n * K + k)]);
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);
    ref_bf16(a, w, ws, y_ref, M, N, K);

    bf16* da = static_cast<bf16*>(sycl::malloc_device(a.size() * 2, q));
    bf16* dw = static_cast<bf16*>(sycl::malloc_device(w_bf.size() * 2, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !dws || !dy || !scr) {
        std::printf("  FAIL device allocations\n");
        return 1;
    }
    {
        // host -> bf16 mirror bytes (RNE on host, matching the device convert)
        std::vector<bf16> ah(size_t(rows * K)), wh(size_t(N * K));
        for (size_t i = 0; i < ah.size(); ++i) ah[i] = bf16(a[i]);
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = bf16(w_bf[i]);
        q.memcpy(da, ah.data(), ah.size() * 2).wait();
        q.memcpy(dw, wh.data(), wh.size() * 2).wait();
    }
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();

    std::string err;
    const bool ok = xmx::f32i8w_bf16_gemm(q, da, dw, dws, dy, int32_t(M),
                                          int32_t(N), int32_t(K), int32_t(rows),
                                          scr, size_t(xmx::kAccScratchBytes), &err);
    if (!ok) {
        std::printf("  FAIL bf16 gemm M=%zu refused: %s\n", size_t(M), err.c_str());
        return 1;
    }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  bf16 gemm M=%zu N=16 K=16: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-5 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
    sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-5) ? 0 : 1;
}


// phase 39: exercise the bf16 32x64x32 tile (device query reports it; the
// 16x16x16 probe above does NOT exercise it because N=16 selects 16x16x16).
// Small shapes only: M=32 (full tile) and M=7 (tail), N=64, K=32.
int run_bf16_tile32_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 64, K = 32;
    const int64_t rows = 32;   // module pads activation rows to 32
    uint64_t seed = 251u + M;
    std::vector<float> a(size_t(rows * K), 0.0f), w_bf(size_t(N * K));
    std::vector<int8_t> w(size_t(N * K));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_bf[size_t(n * K + k)] = static_cast<float>(w[size_t(n * K + k)]);
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);
    ref_bf16(a, w, ws, y_ref, M, N, K);

    bf16* da = static_cast<bf16*>(sycl::malloc_device(a.size() * 2, q));
    bf16* dw = static_cast<bf16*>(sycl::malloc_device(w_bf.size() * 2, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !dws || !dy || !scr) { std::printf("  FAIL device allocations\n"); return 1; }
    {
        std::vector<bf16> ah(size_t(rows * K)), wh(size_t(N * K));
        for (size_t i = 0; i < ah.size(); ++i) ah[i] = bf16(a[i]);
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = bf16(w_bf[i]);
        q.memcpy(da, ah.data(), ah.size() * 2).wait();
        q.memcpy(dw, wh.data(), wh.size() * 2).wait();
    }
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();
    std::string err;
    const bool ok = xmx::f32i8w_bf16_gemm(q, da, dw, dws, dy, int32_t(M),
                                          int32_t(N), int32_t(K), int32_t(rows),
                                          scr, size_t(xmx::kAccScratchBytes), &err);
    if (!ok) { std::printf("  FAIL bf16 32x64x32 gemm M=%zu refused: %s\n", size_t(M), err.c_str()); return 1; }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  bf16 32x64x32 gemm M=%zu N=64 K=32: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-5 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
    sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-5) ? 0 : 1;
}

// phase 39: exercise the int8 batched multi-launch path: M=8, N=16*k, K=32 with
// k = 6200 -> 6200 blocks -> 6144 + 56 (2 launches).  Tiny weights (3.2 MB).
int run_i8_multilaunch_probe(sycl::queue& q) {
    const int64_t M = 8, K = 32, N = 16 * 6200;
    const int64_t rows = 128;
    uint64_t seed = 77u;
    std::vector<int8_t> a(size_t(rows * K), 0), w(size_t(N * K));
    std::vector<float> as(static_cast<size_t>(M));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m) a[size_t(m * K + k)] = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : as) v = rnd(seed, 0.01f, 0.05f);
    for (auto& v : ws) v = rnd(seed, 0.01f, 0.05f);
    ref_i8(a, as, w, ws, y_ref, M, N, K);
    int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
    int8_t* dw = static_cast<int8_t*>(sycl::malloc_device(w.size(), q));
    float* das = static_cast<float*>(sycl::malloc_device(as.size(), q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size(), q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size(), q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !das || !dws || !dy || !scr) { std::printf("  FAIL device allocations\n"); return 1; }
    q.memcpy(da, a.data(), a.size()).wait();
    q.memcpy(dw, w.data(), w.size()).wait();
    q.memcpy(das, as.data(), as.size() * 4).wait();
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();
    std::string err;
    const bool ok = xmx::i8_gemm(q, da, das, dw, dws, dy, int32_t(M), int32_t(N),
                                 int32_t(K), int32_t(rows), scr,
                                 size_t(xmx::kAccScratchBytes), &err);
    if (!ok) { std::printf("  FAIL i8 multi-launch refused: %s\n", err.c_str()); return 1; }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  i8_gemm M=8 N=%zu K=32 (6200 blocks, 2 launches): relL2 vs CPU = %.3e %s\n",
                size_t(N), e, e < 1e-6 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q);
    sycl::free(dws, q); sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-6) ? 0 : 1;
}

}  // namespace

int main() {
    sycl::queue q;
    std::printf("[xmx_inspec_probe] in-spec tiles only (int8 8x16x32; bf16 16x16x16/32x64x32)\n");
    xmx::print_combinations(q, std::cout);

    int rc = check_bf16_type_identity();
    if (rc) return rc;

    const xmx::Caps& caps = xmx::query_caps(q);
    if (!caps.i8_8x16x32) {
        std::printf("  FAIL int8 8x16x32 combo not reported by the device — "
                    "STOP (do not try other tiles; see Phase 36 incident)\n");
        return 1;
    }
    if (!caps.bf16_16x16x16 && !caps.bf16_32x64x32) {
        std::printf("  NOTE no bf16 tile combo reported — int8 path only\n");
    }

    rc |= run_i8_probe(q, 8);
    if (rc == 0) rc |= run_i8_probe(q, 7);          // tail-masking case
    if (rc == 0 && caps.bf16_16x16x16) rc |= run_bf16_probe(q, 16);
    if (rc == 0 && caps.bf16_16x16x16) rc |= run_bf16_probe(q, 7);  // tail
    // phase 39: the probes above never exercise the 32x64x32 bf16 tile (N=16
    // selects 16x16x16) nor the int8 batched multi-launch path; both are
    // reachable from the real shapes (q_proj N=8192, gate/up S=30 -> 6400
    // blocks / 2 launches).  Tiny shapes, same in-spec tiles only.
    if (rc == 0 && caps.bf16_32x64x32) rc |= run_bf16_tile32_probe(q, 32);
    if (rc == 0 && caps.bf16_32x64x32) rc |= run_bf16_tile32_probe(q, 7);   // tail
    if (rc == 0) rc |= run_i8_multilaunch_probe(q);

    std::printf(rc ? "[xmx_inspec_probe] FAIL\n" : "[xmx_inspec_probe] PASS\n");
    return rc;
}
