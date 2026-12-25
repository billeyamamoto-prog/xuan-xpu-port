// Validate int8 joint_matrix 8x16x32 with K-loop over 32-wide tiles, weight stored [N,K] (B col-major semantics via
// loading B as [K,N] row-major from a [N,K] row-major weight: B_t load at (weight + n0*K + k0) with stride K).
// Intel DPAS int8 A/B: A [M,K] row-major, B [K,N] must be col-major (i.e. physical [N,K] row-major).
// But joint_matrix requires layout::row_major for loads on this compiler -> load B as row_major [K,N] means physical
// memory is [K,N] row major; so for a [N,K] row-major weight we must pre-transpose into [K,N] blocks.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <cstdint>
namespace sm = sycl::ext::oneapi::experimental::matrix;

constexpr int M = 8, N = 16, K = 64;
void test(sycl::queue& q) {
    std::vector<int8_t> a(M * K), b(K * N), bt(K * N), wref(N * K);
    for (int i = 0; i < M * K; ++i) a[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) { wref[n*K+k] = (int8_t)(((n * 13 + k * 5) % 17) - 8); }
    for (int k = 0; k < K; ++k) for (int n = 0; n < N; ++n) b[k*N+n] = wref[n*K+k];
    int8_t *da = sycl::malloc_device<int8_t>(M*K, q), *db = sycl::malloc_device<int8_t>(K*N, q);
    int32_t* dc = sycl::malloc_device<int32_t>(M*N, q);
    q.memcpy(da, a.data(), M*K); q.memcpy(db, b.data(), K*N);
    q.submit([&](sycl::handler& h){
        h.parallel_for(sycl::nd_range<1>(16,16), [=](sycl::nd_item<1> it){
            auto sg = it.get_sub_group();
            auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(da);
            auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(db);
            auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(dc);
            sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, 32, sm::layout::row_major> am;
            sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, 32, N, sm::layout::row_major> bm;
            sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> cm;
            sm::joint_matrix_fill(sg, cm, 0);
            for (int k0 = 0; k0 < K; k0 += 32) {
                sm::joint_matrix_load(sg, am, as + k0, K);        // A: row-major [M,K], row stride K
                sm::joint_matrix_load(sg, bm, bs + k0 * N, N);     // B: row-major [K,N], row stride N
                sm::joint_matrix_mad(sg, cm, am, bm, cm);
            }
            sm::joint_matrix_store(sg, cm, cs, N, sm::layout::row_major);
        });
    }).wait();
    std::vector<int32_t> c(M*N); q.memcpy(c.data(), dc, M*N*4).wait();
    int bad = 0, maxdiff = 0;
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
        int32_t acc = 0; for (int k = 0; k < K; ++k) acc += (int32_t)a[m*K+k] * (int32_t)wref[n*K+k];
        int d = c[m*N+n] - acc; if (d) { ++bad; if (abs(d) > abs(maxdiff)) maxdiff = d; }
        if (m < 2 && n < 4) std::printf("c[%d,%d]=%d ref=%d\n", m, n, c[m*N+n], acc);
    }
    std::printf("K-loop 8x16x32 int8: bad=%d maxdiff=%d\n", bad, maxdiff);
    sycl::free(da,q); sycl::free(db,q); sycl::free(dc,q);
}
int main(){ sycl::queue q{sycl::gpu_selector_v}; test(q); return 0; }
