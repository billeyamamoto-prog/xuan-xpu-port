// test_kernels_oracle.cpp — host parity for the gold-faithful GEMM family and
// the w8a8 int8 GEMM (stub SYCL, serial CPU execution):
//   * launch_gemm_f32_i8w (scalar oracle of the module) vs a double-precision
//     CPU reference;
//   * ilp / ilp2 variants vs scalar (reassociation only, relL2 ~1e-7);
//   * vec vs scalar (module claims bit-identical — verify);
//   * launch_gemm_i8_f32 (w8a8) vs a double reference of the quantized math;
//   * ConvRot involution (rotate twice == identity) for gs=64 and 256.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include "../src/sycl_kernels.hpp"

using namespace xpu_qwen3vl;   // kernels:: access (module namespace)

namespace {

int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); \
    std::printf("\n"); ++g_fail; } } while (0)

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}
double rel_l2f(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

uint64_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
float rnd(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(lcg(s) % 1000000u) / 1000000.0f;
}

void test_gemm_family() {
    sycl::queue q;
    struct Shape { int32_t M, N, K; };
    // moderate sizes: host serial CPU, keep the whole suite < ~1 min
    const Shape shapes[] = {{7, 64, 512}, {16, 128, 512}, {7, 256, 1024}};

    for (const Shape& sh : shapes) {
        const int64_t M = sh.M, N = sh.N, K = sh.K;
        uint64_t seed = 12345u + static_cast<uint64_t>(M) * 7u + N;
        std::vector<float> a(size_t(M * K));
        std::vector<int8_t> w(size_t(N * K));
        std::vector<float> ws(N);
        for (auto& v : a) v = rnd(seed, -3.0f, 3.0f);
        for (auto& v : w) v = static_cast<int8_t>(static_cast<int>(lcg(seed) % 255u) - 127);
        for (auto& v : ws) v = rnd(seed, 0.001f, 0.05f);

        std::vector<double> ref(size_t(M * N));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k)
                    acc += static_cast<double>(a[m * K + k]) *
                           static_cast<double>(w[n * K + k]);
                ref[m * N + n] = acc * ws[n];
            }

        std::vector<float> y(size_t(M * N)), y2(size_t(M * N));
        kernels::launch_gemm_f32_i8w(q, a.data(), w.data(), ws.data(), y.data(), M, N, K);
        q.wait();
        const double e_scalar = rel_l2(y, ref);
        CHECK(e_scalar < 5e-5, "scalar vs double relL2 = %.3e (M=%d N=%d K=%d)",
              e_scalar, M, N, K);

        kernels::launch_gemm_f32_i8w_vec(q, a.data(), w.data(), ws.data(), y2.data(), M, N, K);
        q.wait();
        CHECK(std::memcmp(y.data(), y2.data(), y.size() * 4) == 0,
              "vec must be bit-identical to scalar (M=%d N=%d K=%d)", M, N, K);

        kernels::launch_gemm_f32_i8w_ilp(q, a.data(), w.data(), ws.data(), y2.data(), M, N, K);
        q.wait();
        const double e_ilp = rel_l2f(y2, y);
        CHECK(e_ilp < 1e-6, "ilp vs scalar relL2 = %.3e", e_ilp);

        kernels::launch_gemm_f32_i8w_ilp2(q, a.data(), w.data(), ws.data(), y2.data(), M, N, K);
        q.wait();
        const double e_ilp2 = rel_l2f(y2, y);
        CHECK(e_ilp2 < 1e-6, "ilp2 vs scalar relL2 = %.3e", e_ilp2);

        std::printf("  gemm %dx%dx%d: scalar-vs-double %.2e, ilp %.2e, ilp2 %.2e, vec bit-identical\n",
                    M, N, K, e_scalar, e_ilp, e_ilp2);
    }
}

void test_gemm_i8_w8a8() {
    sycl::queue q;
    const int64_t M = 7, N = 96, K = 512;
    uint64_t seed = 777u;
    std::vector<int8_t> a(size_t(M * K)), w(size_t(N * K));
    std::vector<float> as(M), ws(N);
    for (auto& v : a) v = static_cast<int8_t>(static_cast<int>(lcg(seed) % 255u) - 127);
    for (auto& v : w) v = static_cast<int8_t>(static_cast<int>(lcg(seed) % 255u) - 127);
    for (auto& v : as) v = 0.01f + rnd(seed, 0.0f, 0.05f);
    for (auto& v : ws) v = 0.01f + rnd(seed, 0.0f, 0.05f);

    std::vector<double> ref(size_t(M * N));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k)
                acc += static_cast<double>(a[m * K + k]) * static_cast<double>(w[n * K + k]);
            ref[m * N + n] = acc * (as[m] * ws[n]);
        }
    std::vector<float> y(size_t(M * N));
    kernels::launch_gemm_i8_f32(q, a.data(), as.data(), w.data(), ws.data(), y.data(), M, N, K);
    q.wait();
    const double e = rel_l2(y, ref);
    CHECK(e < 1e-6, "w8a8 scalar vs double relL2 = %.3e", e);
    std::printf("  gemm_i8_f32 %dx%dx%d vs double: %.2e\n", int(M), int(N), int(K), e);
}

void test_convrot_involution() {
    // rotate twice == identity (regular Hadamard is symmetric orthogonal)
    sycl::queue q;
    for (int gs : {64, 256}) {
        const int32_t S = 3, K = gs * 3;   // K must be a multiple of gs
        uint64_t seed = 99u;
        std::vector<float> x(size_t(S) * K), xt(size_t(S) * K), x2(size_t(S) * K);
        for (auto& v : x) v = rnd(seed, -2.0f, 2.0f);
        kernels::launch_convrot_rotate_f32(q, x.data(), xt.data(), S, K, gs);
        kernels::launch_convrot_rotate_f32(q, xt.data(), x2.data(), S, K, gs);
        q.wait();
        const double e = rel_l2f(x2, x);
        CHECK(e < 1e-5, "convrot involution gs=%d relL2 = %.3e", gs, e);
        std::printf("  convrot gs=%d involution: %.2e\n", gs, e);
    }
}

}  // namespace

int main() {
    std::printf("[test_kernels_oracle]\n");
    test_gemm_family();
    test_gemm_i8_w8a8();
    test_convrot_involution();
    if (g_fail) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
