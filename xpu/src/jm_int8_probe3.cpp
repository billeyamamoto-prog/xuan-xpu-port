// int8 joint_matrix probes: dynamic layouts and other shapes: (8,32,32), (8,64,32), (16,16,32), (16,64,32), (8,16,64).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <cstdint>
namespace sm = sycl::ext::oneapi::experimental::matrix;

template <int M, int N, int K>
void probe(sycl::queue& q) {
    int8_t* da = sycl::malloc_shared<int8_t>(M * K * 2 + 64, q);
    int8_t* db = sycl::malloc_shared<int8_t>(K * N * 2 + 64, q);
    int32_t* dc = sycl::malloc_shared<int32_t>(M * N * 2 + 64, q);
    for (int i = 0; i < M * K * 2; ++i) da[i] = (int8_t)((i % 5) - 2);
    for (int i = 0; i < K * N * 2; ++i) db[i] = (int8_t)(3 - (i % 7));
    for (int i = 0; i < M * N * 2; ++i) dc[i] = 0;
    std::printf("try int8 dyn M=%d N=%d K=%d\n", M, N, K); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0);
                sm::joint_matrix_load(sg, am, a_s, K);
                sm::joint_matrix_load(sg, bm, b_s, N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, c_s, N, sm::layout::row_major);
            });
        }).wait();
        std::printf("  OK c[0]=%d\n", dc[0]);
    } catch (std::exception& e) { std::printf("  FAIL: %s\n", (const char*)e.what()); }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<8, 32, 32>(q);
    probe<8, 64, 32>(q);
    probe<16, 16, 32>(q);
    probe<16, 64, 32>(q);
    probe<8, 16, 64>(q);
    return 0;
}
