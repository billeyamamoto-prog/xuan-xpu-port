// Probe: bf16 joint_matrix (dpas.bf16) on B70 — supported shape M=16,N=32,K=16 etc.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <vector>
namespace sm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

template <int M, int N, int K>
void run(sycl::queue& q) {
    std::vector<float> af(M * K), bf(K * N);
    std::vector<bf16> a(M * K), b(K * N);
    for (int i = 0; i < M * K; ++i) { af[i] = ((i % 5) - 2) * 0.25f; a[i] = bf16(af[i]); }
    for (int i = 0; i < K * N; ++i) { bf[i] = (3 - (i % 7)) * 0.25f; b[i] = bf16(bf[i]); }
    std::vector<float> c(M * N, 0);
    std::vector<float> ref(M * N, 0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float s = 0.f;
            for (int k = 0; k < K; ++k) s += (float)bf16(af[m * K + k]) * (float)bf16(bf[k * N + n]);
            ref[m * N + n] = s;
        }
    bf16* da = sycl::malloc_device<bf16>(a.size(), q);
    bf16* db = sycl::malloc_device<bf16>(b.size(), q);
    float* dc = sycl::malloc_device<float>(c.size(), q);
    q.memcpy(da, a.data(), a.size() * sizeof(bf16));
    q.memcpy(db, b.data(), b.size() * sizeof(bf16));
    q.memcpy(dc, c.data(), c.size() * sizeof(float));
    try {
        q.submit([&](sycl::handler& h) {
            auto acc = sycl::local_accessor<bf16, 1>(sycl::range<1>(M * K + K * N), h);
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto a_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
                auto b_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
                auto c_s = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::a, M, K> am;
                sm::joint_matrix<sycl::sub_group, bf16, sm::use::b, K, N> bm;
                sm::joint_matrix<sycl::sub_group, float, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, 0.0f);
                sm::joint_matrix_load(sg, am, a_s, K);
                sm::joint_matrix_load(sg, bm, b_s, N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, c_s, N, sm::layout::row_major);
            });
        });
        q.wait();
        q.memcpy(c.data(), dc, c.size() * sizeof(float));
        q.wait();
        float maxerr = 0;
        for (int i = 0; i < M * N; ++i) maxerr = std::max(maxerr, std::fabs(c[i] - ref[i]));
        std::printf("bf16->f32 M=%d N=%d K=%d : %s maxerr=%g c[0]=%g ref[0]=%g\n", M, N, K, maxerr < 1e-3f ? "OK" : "MISMATCH", maxerr, c[0], ref[0]);
    } catch (std::exception& e) {
        std::printf("bf16->f32 M=%d N=%d K=%d : UNSUPPORTED (%s)\n", M, N, K, e.what());
    }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    run<16, 32, 16>(q);
    run<16, 64, 32>(q);
    run<32, 64, 32>(q);
    return 0;
}
