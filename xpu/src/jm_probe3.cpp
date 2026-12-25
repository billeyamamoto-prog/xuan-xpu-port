// Try shapes advertised by the device's matrix_combinations (bf16: m=1,n=64,k=16 / 16x16x16 / 32x64x32 with dtypes) and int8 m=0,n=16,k=32.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int M, int N, int K, typename TOut>
void probe(sycl::queue& q) {
    bf16* da = sycl::malloc_shared<bf16>(M * K, q);
    bf16* db = sycl::malloc_shared<bf16>(K * N, q);
    float* dc = sycl::malloc_shared<float>(M * N, q);
    for (int i = 0; i < M * K; ++i) da[i] = bf16(0.25f);
    for (int i = 0; i < K * N; ++i) db[i] = bf16(0.5f);
    for (int i = 0; i < M * N; ++i) dc[i] = 0.f;
    std::printf("compiling bf16 M=%d N=%d K=%d\n", M, N, K); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, M, K> am;
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, K, N> bm;
                sm::joint_matrix<sycl::sub_group, TOut, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, TOut(0));
                sm::joint_matrix_load(sg, am, a_s, K);
                sm::joint_matrix_load(sg, bm, b_s, N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, c_s, N, sm::layout::row_major);
            });
        }).wait();
        std::printf("  OK c[0]=%g (expect %g)\n", dc[0], 0.25f * 0.5f * K);
    } catch (std::exception& e) { std::printf("  UNSUPPORTED: %s\n", (const char*)e.what()); }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<1, 64, 16, float>(q);
    probe<32, 64, 32, float>(q);
    return 0;
}
