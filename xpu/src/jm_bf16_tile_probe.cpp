// bf16 joint_matrix 32x64x32 DPAS: peak probe with several live accumulators (independent tiles)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;
template <int M, int N, int K, int STS>
void probe(sycl::queue& q, const char* tag) {
    constexpr int WG = 1024, NSUB = WG / 16;
    const int nwg = 140;
    bf16* a = sycl::malloc_device<bf16>(M * K, q);
    bf16* b = sycl::malloc_device<bf16>(K * N, q);
    float* c = sycl::malloc_device<float>(M * N * NSUB, q);
    q.memset(a, 1, M * K * 2); q.memset(b, 1, K * N * 2);
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)nwg * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c + (it.get_local_id(0) / 16) * M * N);
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix_fill(sg, am, bf16(1));
                sm::joint_matrix_fill(sg, bm, bf16(1));
                sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, M, N, sm::layout::dynamic> cm[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) sm::joint_matrix_fill(sg, cm[i], 0.f);
                #pragma unroll
                for (int r = 0; r < 1000; ++r)
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) sm::joint_matrix_mad(sg, cm[i], am, bm, cm[i]);
                sm::joint_matrix_store(sg, cm[0], cs, N, sm::layout::row_major);
            });
        });
    };
    run(); q.wait();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 3; ++i) run();
    q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
    double ops = 2.0 * M * N * K * (double)nwg * NSUB * 1000 * STS;
    std::printf("[peak %s %dx%dx%d STS=%d] %.2f ms  %.1f TOPS\n", tag, M, N, K, STS, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<32, 64, 32, 1>(q, "bf16");
    probe<32, 64, 32, 2>(q, "bf16");
    probe<32, 64, 32, 4>(q, "bf16");
    probe<32, 64, 32, 8>(q, "bf16");
    return 0;
}
