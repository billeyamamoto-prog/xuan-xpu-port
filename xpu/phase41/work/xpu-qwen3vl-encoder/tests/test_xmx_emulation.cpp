// test_xmx_emulation.cpp — host parity of the two XMX reference emulations
// (tests/xmx_reference.hpp) against the module's scalar kernels:
//
//  1. int8 XMX emulation vs launch_gemm_i8_f32 (the w8a8 scalar kernel):
//     predicted ~1e-7 relative (exact integer accumulation + ONE final
//     sint32->f32 rounding vs K fp32 additions). This pins the claim that the
//     int8 XMX path adds no numerical noise over the module's w8a8 path.
//  2. bf16 XMX emulation vs launch_gemm_f32_i8w (the gold-faithful oracle):
//     predicted ~1.1-1.6e-3 relative (activation bf16 rounding; weights exact).
//     This is the parity MODEL for TE_GEMM_MODE=xmxbf16 (per-GEMM eps_G).
//  3. w8a8 end-to-end-relevant quant step (quant_rowwise_i8) error magnitude
//     on synthetic data — the eps_G for the int8 path (Phase 26 measured
//     2.6e-3 on real weights; synthetic gaussian here runs higher).
//
// The device kernels implement exactly these semantics (same tile decode, same
// rounding); what CANNOT be checked here is the hardware accumulator's exact
// reassociation (fp32 add order inside the tile) — bounded ~1e-7, far below
// both effects above. See NOTES-IMPL.md.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include "../src/sycl_kernels.hpp"
#include "xmx_reference.hpp"

using namespace xpu_qwen3vl;   // kernels:: access (module namespace)

namespace {

int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); \
    std::printf("\n"); ++g_fail; } } while (0)

void test_i8_to_bf16_exact() {
    CHECK(xmxref::check_i8_to_bf16_exact(),
          "int8 -> bf16 must be exact for all 256 values");
    std::printf("  int8 -> bf16 exact for all 256 values: OK\n");
}

void test_ref_i8_vs_module_w8a8() {
    sycl::queue q;
    struct Shape { int64_t M, N, K; };
    // {8, 99200, 32} = the Phase 39 incident shape: 6200 blocks -> 2 launches,
    // pins the GLOBAL block decode (blkbase) in the kernel AND the unpack.
    const Shape shapes[] = {{7, 64, 512}, {16, 128, 512}, {7, 96, 1024}, {8, 64, 256},
                            {8, 99200, 32}};
    double worst = 0.0;
    for (const Shape& sh : shapes) {
        uint64_t seed = 4242u + sh.M + sh.N;
        std::vector<int8_t> a(size_t(sh.M * sh.K)), w(size_t(sh.N * sh.K));
        std::vector<float> as(sh.M), ws(sh.N);
        for (auto& v : a) v = xmxref::rnd_int8_w(seed);
        for (auto& v : w) v = xmxref::rnd_int8_w(seed);
        for (auto& v : as) v = 0.01f + xmxref::rnd_uniform(seed, 0.0f, 0.05f);
        for (auto& v : ws) v = 0.01f + xmxref::rnd_uniform(seed, 0.0f, 0.05f);

        std::vector<float> y_mod(size_t(sh.M * sh.N)), y_ref(size_t(sh.M * sh.N));
        kernels::launch_gemm_i8_f32(q, a.data(), as.data(), w.data(), ws.data(),
                                    y_mod.data(), int32_t(sh.M), int32_t(sh.N),
                                    int32_t(sh.K));
        q.wait();
        xmxref::ref_gemm_i8_xmx(a.data(), as.data(), w.data(), ws.data(),
                                y_ref.data(), sh.M, sh.N, sh.K, 8, 16, 32);
        const double e = xmxref::rel_l2(y_ref, y_mod);
        worst = (e > worst) ? e : worst;
        CHECK(e < 1e-6, "ref_i8 vs launch_gemm_i8_f32 relL2 = %.3e (%zux%zux%zu)",
              e, size_t(sh.M), size_t(sh.N), size_t(sh.K));
    }
    std::printf("  int8 XMX emulation vs w8a8 scalar kernel: worst relL2 %.2e "
                "(theory ~1e-7: exact integer acc, one final rounding)\n", worst);
}

void test_ref_bf16_vs_gold_oracle() {
    sycl::queue q;
    struct Shape { int64_t M, N, K; };
    // The real TE shapes at M=S=7/16 are too big for serial host emulation
    // (~2e9 FLOP each); these use the same K regime with smaller N.
    // {32, 99200, 32} = multi-launch bf16 (12400 blocks -> 3 launches), the
    // Phase 39 multi-block decode regression.
    const Shape shapes[] = {{7, 64, 512}, {16, 64, 512}, {7, 32, 1024}, {16, 32, 1024},
                            {32, 99200, 32}};
    double worst = 0.0;
    for (const Shape& sh : shapes) {
        uint64_t seed = 909u + sh.M;
        std::vector<float> a(size_t(sh.M * sh.K));
        std::vector<int8_t> w(size_t(sh.N * sh.K));
        std::vector<float> ws(sh.N);
        for (auto& v : a) v = xmxref::rnd_uniform(seed, -3.0f, 3.0f);
        for (auto& v : w) v = xmxref::rnd_int8_w(seed);
        for (auto& v : ws) v = 0.001f + xmxref::rnd_uniform(seed, 0.0f, 0.02f);

        std::vector<float> y_scalar(size_t(sh.M * sh.N)), y_bf16(size_t(sh.M * sh.N));
        kernels::launch_gemm_f32_i8w(q, a.data(), w.data(), ws.data(),
                                     y_scalar.data(), int32_t(sh.M), int32_t(sh.N),
                                     int32_t(sh.K));
        q.wait();
        xmxref::ref_gemm_f32i8w_bf16(a.data(), w.data(), ws.data(), y_bf16.data(),
                                     sh.M, sh.N, sh.K, 16, 16, 16);
        const double e = xmxref::rel_l2(y_bf16, y_scalar);
        worst = (e > worst) ? e : worst;
        CHECK(e < 4e-3, "ref_bf16 vs gold oracle relL2 = %.3e (%zux%zux%zu); "
                        "theory ~1.1-1.6e-3, bound 4e-3",
              e, size_t(sh.M), size_t(sh.N), size_t(sh.K));
    }
    std::printf("  bf16 XMX emulation vs gold-faithful oracle: worst relL2 %.2e "
                "(per-GEMM eps_G; NOT depth-accumulated)\n", worst);
}

void test_w8a8_eps_g() {
    // eps_G of the int8-activation path on synthetic gaussian activations +
    // uniform int8 weights (Phase 26 measured 2.6e-3 on REAL q_proj data;
    // synthetic gaussian runs higher — recorded, not gated hard).
    const int64_t M = 4, K = 512;
    uint64_t seed = 31337u;
    std::vector<float> x(size_t(M * K));
    for (auto& v : x) v = xmxref::rnd_uniform(seed, -3.0f, 3.0f);
    std::vector<int8_t> q8(size_t(M * K));
    std::vector<float> qs(M);
    xmxref::quant_rowwise_i8(x.data(), q8.data(), qs.data(), M, K);
    double err2 = 0.0, sig2 = 0.0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) {
            const double d = static_cast<double>(q8[m * K + k]) * qs[m] - x[m * K + k];
            err2 += d * d;
            sig2 += static_cast<double>(x[m * K + k]) * x[m * K + k];
        }
    const double eps = std::sqrt(err2 / sig2);
    std::printf("  w8a8 rowwise int8 act-quant relative error (synthetic): %.2e "
                "(Phase 26 real-weights measurement: 2.6e-3)\n", eps);
    CHECK(eps > 0 && eps < 0.05, "w8a8 eps_G sanity");
}

}  // namespace

int main() {
    std::printf("[test_xmx_emulation]\n");
    test_i8_to_bf16_exact();
    test_ref_i8_vs_module_w8a8();
    test_ref_bf16_vs_gold_oracle();
    test_w8a8_eps_g();
    if (g_fail) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
