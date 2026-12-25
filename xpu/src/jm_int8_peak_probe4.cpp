// int8 8x16x32 DPAS peak probe. A/B unique per STS slot; 200 mad iterations, SYCL queue.wait timing.
// Observed: STS=1 27 TOPS, STS>=2 ~150 TOPS on B70 -> indicates ~150 TOPS per the 1-SG-per-16-lane
// DPAS issue scheme; close to the 300 TOPS oneDNN/torch._int_mm ceiling (2 SG per EU? 2 accumulators).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;
template <int STS, int WG, int NWG>
void probe(sycl::queue& q) {
    constexpr int M = 8, N = 16, K = 32, NSUB = WG / 16, REPS = 200;
    int8_t* a = sycl::malloc_device<int8_t>((size_t)M * K * STS, q);
    int8_t* b = sycl::malloc_device<int8_t>((size_t)K * N * STS, q);
    int32_t* c = sycl::malloc_device<int32_t>((size_t)NWG * NSUB * STS * M * N, q);
    q.memset(a, 1, (size_t)M * K * STS); q.memset(b, 2, (size_t)K * N * STS);
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)NWG * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                int32_t* cbase = c + ((size_t)it.get_group(0) * NSUB + it.get_local_id(0) / 16) * STS * M * N;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am[STS];
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm[STS];
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) {
                    sm::joint_matrix_load(sg, am[i], as + i * M * K, K);
                    sm::joint_matrix_load(sg, bm[i], bs + i * K * N, N);
                    sm::joint_matrix_fill(sg, cm[i], 0);
                }
                #pragma unroll
                for (int r = 0; r < REPS; ++r) {
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) sm::joint_matrix_mad(sg, cm[i], am[i], bm[i], cm[i]);
                }
                #pragma unroll
                for (int i = 0; i < STS; ++i) {
                    auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(cbase + i * M * N);
                    sm::joint_matrix_store(sg, cm[i], cs, N, sm::layout::row_major);
                }
            });
        });
    };
    run(); q.wait();
    auto t0 = std::chrono::high_resolution_clock::now();
    run(); q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ops = 2.0 * M * N * K * (double)NWG * NSUB * REPS * STS;
    std::printf("[peak int8 STS=%2d WG=%4d NWG=%3d REPS=%d] %.2f ms  %.1f TOPS\n", STS, WG, NWG, REPS, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    for (int i = 0; i < 3; ++i) {
        probe<1, 1024, 128>(q);
        probe<2, 1024, 128>(q);
        probe<4, 1024, 128>(q);
        probe<8, 1024, 128>(q);
    }
    return 0;
}
