// Test more int8 shapes systematically (each shape in its own TU is slow; instead use one TU per shape via -DPROBE=N).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
namespace sm = sycl::ext::oneapi::experimental::matrix;
int main(){
    sycl::queue q{sycl::gpu_selector_v};
    constexpr int M = PROBE_M, N = PROBE_N, K = PROBE_K;
    int8_t* a = sycl::malloc_shared<int8_t>(M*K, q);
    int8_t* b = sycl::malloc_shared<int8_t>(K*N, q);
    int32_t* c = sycl::malloc_shared<int32_t>(M*N, q);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0);
                auto ap = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                auto cp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c);
                sm::joint_matrix_load(sg, am, ap, K);
                sm::joint_matrix_load(sg, bm, bp, N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, cp, N, sm::layout::row_major);
            });
        }).wait();
        std::printf("int8 %dx%dx%d OK\n", M, N, K);
    } catch (std::exception& e) { std::printf("int8 %dx%dx%d FAIL\n", M, N, K); }
    return 0;
}
