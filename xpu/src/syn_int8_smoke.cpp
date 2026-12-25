// SYN's int8 tensor core on Intel Xe: probe which signed-int8 joint_matrix shapes are accepted.
// Intel Xe DPAS int8 supports 1P (M=8, N in {8,16,32}), 2P (M=16, N in {32,64}), 4P (M=32, N in {64,128}).
// Build: icpx -fsycl -O2 -std=c++20 xpu/src/syn_int8_smoke.cpp -o /tmp/xuan-xpu-poc/syn_int8_smoke
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace sm = sycl::ext::oneapi::experimental::matrix;

template <int M, int N, int K>
void run(sycl::queue& q) {
    std::vector<int8_t> a(M * K), b(K * N);
    for (int i = 0; i < M * K; ++i) a[i] = (int8_t)((i % 5) - 2);
    for (int i = 0; i < K * N; ++i) b[i] = (int8_t)(3 - (i % 7));
    std::vector<int32_t> c(M * N, 0), ref(M * N, 0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)a[m * K + k] * (int32_t)b[k * N + n];
            ref[m * N + n] = s;
        }
    int8_t* da = sycl::malloc_device<int8_t>(a.size(), q);
    int8_t* db = sycl::malloc_device<int8_t>(b.size(), q);
    int32_t* dc = sycl::malloc_device<int32_t>(c.size(), q);
    q.memcpy(da, a.data(), a.size());
    q.memcpy(db, b.data(), b.size());
    q.memcpy(dc, c.data(), c.size() * sizeof(int32_t));
    try {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K> am;
                sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N> bm;
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N,
                                 sm::layout::dynamic> cm;
                sm::joint_matrix_fill(sg, cm, int32_t(0));
                sm::joint_matrix_load(sg, am, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da), K);
                sm::joint_matrix_load(sg, bm, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db), N);
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
                sm::joint_matrix_store(sg, cm, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc), N,
                                       sm::layout::row_major);
            });
        });
        q.wait();
        q.memcpy(c.data(), dc, c.size() * sizeof(int32_t));
        q.wait();
        int bad = 0;
        for (int i = 0; i < M * N; ++i) if (c[i] != ref[i]) ++bad;
        std::printf("int8 s8xs8->s32 M=%d N=%d K=%d : %s (bad=%d) c[0]=%d ref[0]=%d\n", M, N, K,
                    bad ? "MISMATCH" : "OK", bad, c[0], ref[0]);
    } catch (std::exception& e) {
        std::printf("int8 s8xs8->s32 M=%d N=%d K=%d : UNSUPPORTED (%s)\n", M, N, K, e.what());
    }
    sycl::free(da, q); sycl::free(db, q); sycl::free(dc, q);
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    auto d = q.get_device();
    std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
    run<8, 16, 16>(q);
    run<8, 32, 16>(q);
    run<8, 64, 16>(q);
    run<16, 32, 32>(q);
    run<16, 64, 64>(q);
    run<32, 64, 64>(q);
    run<32, 128, 128>(q);
    run<16, 16, 16>(q);
    return 0;
}
