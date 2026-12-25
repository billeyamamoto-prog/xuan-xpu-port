// Test int8 with M=16 by composing? joint_matrix M up to 8 for int8 on XMX16; but we can do N=16 x M=8 blocks and stack 2 along M (two 8-row tiles).
// Also probe whether the compiler accepts int8 (16,16,32) with row-major dynamic when using joint_matrix<...,16,32>? (already failed).
// This file: measure peak int8 8x16x32 with WG=256 (8 sub-groups) and NT=1..2 to see per-subgroup throughput scaling.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;
template <int WG, int NT, int REPS>
void bench(sycl::queue& q) {
    constexpr int M = 8, N = 16, K = 32, NSUB = WG / 16;
    int8_t* a = sycl::malloc_device<int8_t>(M * K, q);
    int8_t* b = sycl::malloc_device<int8_t>(K * N, q);
    int32_t* c = sycl::malloc_device<int32_t>(M * N, q);
    q.memset(a, 1, M * K); q.memset(b, 1, K * N);
    const int nwg = 256 / (WG / 64);
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix_fill(sg, am, int8_t(1));
                sm::joint_matrix_fill(sg, bm, int8_t(1));
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm[NT];
                #pragma unroll
                for (int i = 0; i < NT; ++i) sm::joint_matrix_fill(sg, cm[i], 0);
                #pragma unroll
                for (int r = 0; r < REPS; ++r)
                    #pragma unroll
                    for (int i = 0; i < NT; ++i) sm::joint_matrix_mad(sg, cm[i], am, bm, cm[i]);
                auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c);
                sm::joint_matrix_store(sg, cm[0], cs, N, sm::layout::row_major);
            });
        }).wait();
    };
    run();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 5; ++i) run();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
    double ops = 2.0 * M * N * K * (double)nwg * NSUB * REPS * NT;
    std::printf("WG=%d NT=%d REPS=%d: %.3f ms  %.1f TOPS\n", WG, NT, REPS, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    bench<256, 1, 4000>(q);
    bench<1024, 1, 4000>(q);
    bench<1024, 4, 4000>(q);
    return 0;
}
