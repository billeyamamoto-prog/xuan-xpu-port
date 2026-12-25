// Try the legacy sycl::ext::intel::experimental::matrix API (joint_matrix_mad) with bf16 -> bf16/f32 accum 16x64x32.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
using bf16 = sycl::ext::oneapi::bfloat16;
namespace im = sycl::ext::intel::experimental::matrix;

template <int M, int N, int K>
void probe(sycl::queue& q) {
    bf16* da = sycl::malloc_shared<bf16>(M * K, q);
    bf16* db = sycl::malloc_shared<bf16>(K * N, q);
    float* dc = sycl::malloc_shared<float>(M * N, q);
    for (int i = 0; i < M * K; ++i) da[i] = bf16(0.25f);
    for (int i = 0; i < K * N; ++i) db[i] = bf16(0.5f);
    for (int i = 0; i < M * N; ++i) dc[i] = 0.f;
    std::printf("compiling M=%d N=%d K=%d\n", M, N, K); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                im::joint_matrix<sycl::sub_group, bf16, im::use::a, M, K> am;
                im::joint_matrix<sycl::sub_group, bf16, im::use::b, K, N> bm;
                im::joint_matrix<sycl::sub_group, float, im::use::accumulator, M, N> cm;
                im::joint_matrix_fill(sg, cm, 0.0f);
                im::joint_matrix_load(sg, am, da, K);
                im::joint_matrix_load(sg, bm, db, N);
                im::joint_matrix_mad(sg, cm, am, bm, cm);
                im::joint_matrix_store(sg, cm, dc, N);
            });
        }).wait();
        std::printf("  OK c[0]=%g (expect %g)\n", dc[0], 0.25f * 0.5f * K);
    } catch (std::exception& e) { std::printf("  UNSUPPORTED: %s\n", e.what()); }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<16, 64, 32>(q);
    return 0;
}
