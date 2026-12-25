// Microbenchmark: raw joint_matrix throughput on B70 for (a) int8 8x16x32 and (b) bf16 32x64x32,
// using many independent tiles in registers to hide latency. Reports TOPS. Diagnostic only.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int M, int N, int K, typename TA, typename TC, int ITER>
void bench(sycl::queue& q, const char* name) {
    constexpr int WG = 1024; // 32 sub-groups of 16
    constexpr int NSUB = WG / 16;
    TA* a = sycl::malloc_device<TA>(M * K, q);
    TA* b = sycl::malloc_device<TA>(K * N, q);
    TC* c = sycl::malloc_device<TC>(M * N * NSUB, q);
    q.memset(a, 1, M * K * sizeof(TA)); q.memset(b, 1, K * N * sizeof(TA));
    const int nwg = 140;
    auto e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
            auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
            sm::joint_matrix<sycl::sub_group, TA, sm::use::a, M, K, sm::layout::row_major> am;
            sm::joint_matrix<sycl::sub_group, TA, sm::use::b, K, N, sm::layout::row_major> bm;
            sm::joint_matrix<sycl::sub_group, TC, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
            sm::joint_matrix_fill(sg, cm, TC(0));
            sm::joint_matrix_load(sg, am, as, K);
            sm::joint_matrix_load(sg, bm, bs, N);
            for (int i = 0; i < ITER; ++i) sm::joint_matrix_mad(sg, cm, am, bm, cm);
            auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c + (it.get_local_id(0) / 16) * M * N);
            sm::joint_matrix_store(sg, cm, cs, N, sm::layout::row_major);
        });
    });
    e.wait();
    auto t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
            auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
            sm::joint_matrix<sycl::sub_group, TA, sm::use::a, M, K, sm::layout::row_major> am;
            sm::joint_matrix<sycl::sub_group, TA, sm::use::b, K, N, sm::layout::row_major> bm;
            sm::joint_matrix<sycl::sub_group, TC, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
            sm::joint_matrix_fill(sg, cm, TC(0));
            sm::joint_matrix_load(sg, am, as, K);
            sm::joint_matrix_load(sg, bm, bs, N);
            for (int i = 0; i < ITER; ++i) sm::joint_matrix_mad(sg, cm, am, bm, cm);
            auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c + (it.get_local_id(0) / 16) * M * N);
            sm::joint_matrix_store(sg, cm, cs, N, sm::layout::row_major);
        });
    }).wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ops = 2.0 * M * N * K * (double)nwg * NSUB * ITER;
    std::printf("%s %dx%dx%d: %.2f ms  %.1f TOPS (incl launch)\n", name, M, N, K, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    bench<8, 16, 32, int8_t, int32_t, 5000>(q, "int8");
    bench<32, 64, 32, bf16, float, 5000>(q, "bf16");
    return 0;
}
