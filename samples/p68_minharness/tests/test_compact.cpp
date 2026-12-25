// PHASE68 CPU-only (SYCL host device) test of the P68 compact kernels:
//   - launch_fused_prologue_tile_compact vs the p67 prologue kernel
//     (launch_fused_prologue_tile) on the same input -> exact-ish compare
//     (f32 arithmetic, wg reduction order differs -> tolerance ~1e-5 relL2
//     expected, report exact relL2/maxabs and int8 mismatch count).
//   - launch_fused_mlp_epilogue_tile_f32in_compact vs
//     launch_fused_mlp_epilogue_tile_f32in on the same f32 input.
// Host device: no XPU, no GPU. Runs under ASan (--no-gpu rule).
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
using namespace sycl;
using namespace xpu_dit_perf_opt;
static float bf(float x){ return (float)(__hip_bfloat16)x; }
int main(int argc, char** argv) {
    int R = (argc > 1) ? atoi(argv[1]) : 3;
    int K = (argc > 2) ? atoi(argv[2]) : 5376;
    int G = 256;
    int ffn = 14336;
    int64_t M = 0;
    try {
        for (auto& d : device::get_devices()) {
            std::printf("device: %s (cpu=%d gpu=%d)\n", d.get_info<info::device::name>().c_str(),
                        (int)d.is_cpu(), (int)d.is_gpu());
        }
        // host device: pure CPU, no XPU access (no DeviceSanitizer/USM path)
        queue q{aspect_selector(aspect::cpu)};
        // ---- prologue test ----
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<__hip_bfloat16> hx((size_t)R * K), hw(K), hshift(2 * K), hscale(2 * K);
        std::vector<int32_t> hmod(R);
        for (auto& v : hx) v = (__hip_bfloat16)ud(rng);
        for (auto& v : hw) v = (__hip_bfloat16)(0.5f + ud(rng) * 0.2f);
        for (auto& v : hshift) v = (__hip_bfloat16)(ud(rng) * 0.1f);
        for (auto& v : hscale) v = (__hip_bfloat16)(ud(rng) * 0.1f);
        for (int r = 0; r < R; ++r) hmod[r] = (r == 1) ? 1 : 0;
        auto* dx = malloc_device<__hip_bfloat16>((size_t)R * K, q);
        auto* dw = malloc_device<__hip_bfloat16>(K, q);
        auto* dsh = malloc_device<__hip_bfloat16>(2 * K, q);
        auto* dsc = malloc_device<__hip_bfloat16>(2 * K, q);
        auto* dmod = malloc_device<int32_t>(R, q);
        auto* dq8a = malloc_device<int8_t>((size_t)R * K, q);
        auto* dq8b = malloc_device<int8_t>((size_t)R * K, q);
        auto* dsa = malloc_device<float>(R, q);
        auto* dsb = malloc_device<float>(R, q);
        q.memcpy(dx, hx.data(), (size_t)R * K * 2).wait();
        q.memcpy(dw, hw.data(), K * 2).wait();
        q.memcpy(dsh, hshift.data(), 2 * K * 2).wait();
        q.memcpy(dsc, hscale.data(), 2 * K * 2).wait();
        q.memcpy(dmod, hmod.data(), R * 4).wait();
        auto eva = detail_kernels::launch_fused_prologue_tile(q, dx, dq8a, dsa, dw, dsh, dsc, dmod, 0, nullptr, R, K, G, 1e-5f);
        eva.wait();
        auto evb = detail_kernels::launch_fused_prologue_tile_compact(q, dx, dq8b, dsb, dw, dsh, dsc, dmod, 0, nullptr, R, K, G, 1e-5f);
        evb.wait();
        q.wait();
        std::vector<int8_t> a((size_t)R * K), b((size_t)R * K);
        std::vector<float> sa(R), sb(R);
        q.memcpy(a.data(), dq8a, a.size()).wait();
        q.memcpy(b.data(), dq8b, b.size()).wait();
        q.memcpy(sa.data(), dsa, R * 4).wait();
        q.memcpy(sb.data(), dsb, R * 4).wait();
        long long mism = 0; int maxd = 0; int mism_row0 = 0;
        for (size_t i = 0; i < a.size(); ++i) { int d = std::abs((int)a[i] - (int)b[i]); if (d) { ++mism; if (i < K) ++mism_row0; maxd = std::max(maxd, d); } }
        std::printf("PROLOGUE R=%d K=%d: scale_a[0]=%.8g scale_b[0]=%.8g  int8 mismatches=%lld / %zu (row0 %d) maxdiff=%d\n",
                    R, K, sa[0], sb[0], mism, a.size(), mism_row0, maxd);
        // ---- epilogue compact test ----
        free(dx, q); free(dw, q); free(dsh, q); free(dsc, q); free(dmod, q);
        free(dq8a, q); free(dq8b, q); free(dsa, q); free(dsb, q);
        std::vector<float> hfc((size_t)R * 2 * ffn);
        for (auto& v : hfc) v = ud(rng) * 3.0f;
        auto* dfc = malloc_device<float>((size_t)R * 2 * ffn, q);
        auto* dq1 = malloc_device<int8_t>((size_t)R * ffn, q);
        auto* dq2 = malloc_device<int8_t>((size_t)R * ffn, q);
        auto* ds1 = malloc_device<float>(R, q);
        auto* ds2 = malloc_device<float>(R, q);
        q.memcpy(dfc, hfc.data(), hfc.size() * 4).wait();
        auto e1 = detail_kernels::launch_fused_mlp_epilogue_tile_f32in(q, dfc, dq1, ds1, R, K, ffn, G);
        e1.wait();
        auto e2 = detail_kernels::launch_fused_mlp_epilogue_tile_f32in_compact(q, dfc, dq2, ds2, R, K, ffn, G);
        e2.wait();
        q.wait();
        std::vector<int8_t> p1((size_t)R * ffn), p2((size_t)R * ffn);
        std::vector<float> s1(R), s2(R);
        q.memcpy(p1.data(), dq1, p1.size()).wait();
        q.memcpy(p2.data(), dq2, p2.size()).wait();
        q.memcpy(s1.data(), ds1, R * 4).wait();
        q.memcpy(s2.data(), ds2, R * 4).wait();
        mism = 0; maxd = 0;
        for (size_t i = 0; i < p1.size(); ++i) { int d = std::abs((int)p1[i] - (int)p2[i]); if (d) { ++mism; maxd = std::max(maxd, d); } }
        std::printf("EPILOGUE R=%d: scale1[0]=%.8g scale2[0]=%.8g  int8 mismatches=%lld / %zu maxdiff=%d\n", R, s1[0], s2[0], mism, p1.size(), maxd);
        free(dfc, q); free(dq1, q); free(dq2, q); free(ds1, q); free(ds2, q);
        return (mism == 0) ? 0 : 1;
    } catch (std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
