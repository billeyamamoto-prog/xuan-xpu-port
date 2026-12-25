// Peak probe: many independent joint_matrix tiles per sub-group to expose throughput of the 8x16x32 int8 DPAS shape.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;

template <int NT>
void bench(sycl::queue& q) {
    constexpr int M = 8, N = 16, K = 32;
    constexpr int WG = 1024;
    constexpr int NSUB = WG / 16;
    int8_t* a = sycl::malloc_device<int8_t>(M * K, q);
    int8_t* b = sycl::malloc_device<int8_t>(K * N, q);
    int32_t* c = sycl::malloc_device<int32_t>(M * N, q);
    q.memset(a, 1, M * K); q.memset(b, 1, K * N);
    const int nwg = 140;
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c);
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix_fill(sg, am, int8_t(1));
                sm::joint_matrix_fill(sg, bm, int8_t(1));
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm[NT];
                #pragma unroll
                for (int i = 0; i < NT; ++i) sm::joint_matrix_fill(sg, cm[i], 0);
                #pragma unroll
                for (int r = 0; r < 200; ++r) {
                    #pragma unroll
                    for (int i = 0; i < NT; ++i) sm::joint_matrix_mad(sg, cm[i], am, bm, cm[i]);
                }
                sm::joint_matrix_store(sg, cm[0], cs, N, sm::layout::row_major);
            });
        }).wait();
    };
    run();
    auto t0 = std::chrono::high_resolution_clock::now();
    run();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ops = 2.0 * M * N * K * (double)nwg * NSUB * 200 * NT;
    std::printf("int8 8x16x32 NT=%d: %.2f ms  %.1f TOPS\n", NT, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    bench<4>(q);
    bench<8>(q);
    return 0;
}
