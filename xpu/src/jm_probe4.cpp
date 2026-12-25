// Try bf16 joint_matrix with explicit packed layout (ext_intel_packed) and row_major layouts for the advertised shapes.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int M, int N, int K, sm::layout LA, sm::layout LB>
void probe(sycl::queue& q, const char* tag) {
    bf16* da = sycl::malloc_shared<bf16>(M * K * 4, q);
    bf16* db = sycl::malloc_shared<bf16>(K * N * 4, q);
    float* dc = sycl::malloc_shared<float>(M * N * 4, q);
    for (int i = 0; i < M * K * 4; ++i) da[i] = bf16(0.25f);
    for (int i = 0; i < K * N * 4; ++i) db[i] = bf16(0.5f);
    for (int i = 0; i < M * N * 4; ++i) dc[i] = 0.f;
    std::printf("[%s] bf16->f32 M=%d N=%d K=%d\n", tag, M, N, K); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, M, K, LA> am;
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, K, N, LB> bm;
                sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0.0f);
                sm::joint_matrix_load(sg, am, a_s, K == 0 ? 1 : K);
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
    probe<16, 16, 16, sm::layout::row_major, sm::layout::col_major>(q, "rm/cm");
    probe<16, 16, 16, sm::layout::row_major, sm::layout::row_major>(q, "rm/rm");
    probe<16, 64, 16, sm::layout::row_major, sm::layout::col_major>(q, "rm/cm");
    probe<32, 64, 32, sm::layout::row_major, sm::layout::col_major>(q, "rm/cm");
    return 0;
}
