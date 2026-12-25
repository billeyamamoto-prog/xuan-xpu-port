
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
int main(int argc, char** argv) {
    int R = (argc > 1) ? atoi(argv[1]) : 2;
    int K = (argc > 2) ? atoi(argv[2]) : 5376;
    int G = 256, ffn = 14336;
    try {
        queue q{aspect_selector(aspect::cpu)};
        std::printf("device: %s\n", q.get_device().get_info<info::device::name>().c_str());
        std::mt19937 rng(7); std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        std::vector<float> hfc((size_t)R * 2 * ffn);
        for (auto& v : hfc) v = ud(rng) * 3.0f;
        auto* dfc = malloc_device<float>((size_t)R * 2 * ffn, q);
        auto* dq1 = malloc_device<int8_t>((size_t)R * ffn, q);
        auto* dq2 = malloc_device<int8_t>((size_t)R * ffn, q);
        auto* ds1 = malloc_device<float>(R, q);
        auto* ds2 = malloc_device<float>(R, q);
        auto* dsw = malloc_device<float>((size_t)R * ffn, q);
        q.memcpy(dfc, hfc.data(), hfc.size() * 4).wait();
        auto e1 = detail_kernels::launch_fused_mlp_epilogue_tile_f32in(q, dfc, dq1, ds1, R, K, ffn, G);
        e1.wait();
        auto e2 = detail_kernels::launch_fused_mlp_epilogue_tile_fast_f32in(q, dfc, dsw, dq2, ds2, R, K, ffn, G);
        e2.wait();
        q.wait();
        std::vector<int8_t> p1((size_t)R * ffn), p2((size_t)R * ffn);
        std::vector<float> s1(R), s2(R);
        q.memcpy(p1.data(), dq1, p1.size()).wait();
        q.memcpy(p2.data(), dq2, p2.size()).wait();
        q.memcpy(s1.data(), ds1, R * 4).wait();
        q.memcpy(s2.data(), ds2, R * 4).wait();
        long long mism = 0; int maxd = 0;
        for (size_t i = 0; i < p1.size(); ++i) { int d = std::abs((int)p1[i] - (int)p2[i]); if (d) { ++mism; maxd = std::max(maxd, d); } }
        std::printf("FAST-EPILOGUE R=%d: scale1[0]=%.8g scale2[0]=%.8g int8 mismatches=%lld / %zu maxdiff=%d\n",
                    R, s1[0], s2[0], mism, p1.size(), maxd);
        free(dfc, q); free(dq1, q); free(dq2, q); free(ds1, q); free(ds2, q); free(dsw, q);
        return (mism == 0) ? 0 : 1;
    } catch (std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
