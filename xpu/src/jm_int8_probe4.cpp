// Check int8 joint_matrix with A/B loaded from LOCAL memory (holding tiles in local memory like xuan's 16 KiB LDS staging) and global.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <cstdint>
namespace sm = sycl::ext::oneapi::experimental::matrix;

template <int M, int N, int K, bool LOCAL>
void probe(sycl::queue& q) {
    int8_t* da = sycl::malloc_shared<int8_t>(M * K + 64, q);
    int8_t* db = sycl::malloc_shared<int8_t>(K * N + 64, q);
    int32_t* dc = sycl::malloc_shared<int32_t>(M * N + 64, q);
    for (int i = 0; i < M * K; ++i) da[i] = (int8_t)((i % 5) - 2);
    for (int i = 0; i < K * N; ++i) db[i] = (int8_t)(3 - (i % 7));
    for (int i = 0; i < M * N; ++i) dc[i] = 0;
    std::printf("try int8 M=%d N=%d K=%d LOCAL=%d\n", M, N, K, (int)LOCAL); std::fflush(stdout);
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1> la(sycl::range<1>(M * K), h);
            sycl::local_accessor<int8_t, 1> lb(sycl::range<1>(K * N), h);
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                int tid = it.get_local_id(0);
                for (int i = tid; i < M * K; i += 16) la[i] = da[i];
                for (int i = tid; i < K * N; i += 16) lb[i] = db[i];
                sycl::group_barrier(sg);
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0);
                if constexpr (LOCAL) {
                    auto ap = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(la.get_multi_ptr<sycl::access::decorated::no>().get());
                    auto bp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(lb.get_multi_ptr<sycl::access::decorated::no>().get());
                    sm::joint_matrix_load(sg, am, ap, K);
                    sm::joint_matrix_load(sg, bm, bp, N);
                } else {
                    auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                    auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                    sm::joint_matrix_load(sg, am, a_s, K);
                    sm::joint_matrix_load(sg, bm, b_s, N);
                }
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix_store(sg, cm, c_s, N, sm::layout::row_major);
            });
        }).wait();
        std::printf("  OK c[0]=%d\n", dc[0]);
    } catch (std::exception& e) { std::printf("  FAIL: %s\n", (const char*)e.what()); }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    probe<8, 16, 32, true>(q);
    probe<8, 16, 32, false>(q);
    return 0;
}
