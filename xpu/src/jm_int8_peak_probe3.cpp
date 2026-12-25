// int8 8x16x32 DPAS peak — use SYCL events and long kernels to avoid timing noise (2x previous REPS).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;
template <int STS, int WG, int NWG>
void probe(sycl::queue& q) {
    constexpr int M = 8, N = 16, K = 32, NSUB = WG / 16;
    constexpr int REPS = 20000;
    int8_t* a = sycl::malloc_device<int8_t>(M * K, q);
    int8_t* b = sycl::malloc_device<int8_t>(K * N, q);
    int32_t* c = sycl::malloc_device<int32_t>(M * N * NSUB * STS, q);
    q.memset(a, 1, M * K); q.memset(b, 1, K * N);
    auto run = [&]() {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)NWG * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c + (it.get_local_id(0) / 16) * M * N);
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix_fill(sg, am, int8_t(1));
                sm::joint_matrix_fill(sg, bm, int8_t(1));
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) sm::joint_matrix_fill(sg, cm[i], 0);
                #pragma unroll
                for (int r = 0; r < REPS; ++r) {
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) {
                        sm::joint_matrix_mad(sg, cm[i], am, bm, cm[i]);
                        if (STS > 1) sm::joint_matrix_mad(sg, cm[(i + 1) % STS], am, bm, cm[(i + 1) % STS]);
                    }
                }
                // store all accumulators to keep everything live
                #pragma unroll
                for (int i = 0; i < STS; ++i)
                    sm::joint_matrix_store(sg, cm[i], cs + i * N, N, sm::layout::row_major);
            });
        });
    };
    run().wait(); run().wait();
    run().wait();
    // get timing from host using queue events with profiling disabled: use wall clock around a second launch
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 3; ++i) run().wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double wms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
    double ops = 2.0 * M * N * K * (double)NWG * NSUB * REPS * STS;
    std::printf("[peak int8 STS=%2d WG=%4d NWG=%3d] %.2f ms  %.1f TOPS\n", STS, WG, NWG, wms, ops / (wms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::enable_profiling()};
    probe<1, 1024, 128>(q); probe<4, 1024, 128>(q); probe<8, 1024, 128>(q); probe<16, 1024, 128>(q);
    probe<8, 512, 256>(q);
    probe<8, 256, 512>(q);
    return 0;
}
