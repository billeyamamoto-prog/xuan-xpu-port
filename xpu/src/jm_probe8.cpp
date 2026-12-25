// Try loading A with a linear pointer (layout row_major, stride K) and B via column-major pointer (transposed weight [N,K] rows K)
// using shape (16,64,16)/(32,64,32) with layouts row_major/col_major; plus (16,16,16) fallback sanity.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <cmath>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int M, int N, int K, sm::layout LB>
void probe(sycl::queue& q) {
    bf16* da = sycl::malloc_shared<bf16>(M * K + 64, q);
    bf16* db = sycl::malloc_shared<bf16>(K * N + 64, q);
    float* dc = sycl::malloc_shared<float>(M * N + 64, q);
    for (int i = 0; i < M * K; ++i) da[i] = bf16(0.25f);
    for (int i = 0; i < K * N; ++i) db[i] = bf16(0.5f);
    for (int i = 0; i < M * N; ++i) dc[i] = 0.f;
    std::printf("try M=%d N=%d K=%d LB=%d\n", M, N, K, (int)LB); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, K, N, LB> bm;
                sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0.0f);
                sm::joint_matrix_load(sg, am, a_s, K);
                sm::joint_matrix_load(sg, bm, b_s, N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, c_s, N, sm::layout::row_major);
            });
        }).wait();
        std::printf("  OK c[0]=%g\n", dc[0]);
    } catch (std::exception& e) { std::printf("  FAIL: %s\n", (const char*)e.what()); }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<16, 64, 16, sm::layout::row_major>(q);
    probe<16, 64, 32, sm::layout::row_major>(q);
    probe<32, 64, 32, sm::layout::row_major>(q);
    probe<32, 64, 16, sm::layout::row_major>(q);
    return 0;
}
