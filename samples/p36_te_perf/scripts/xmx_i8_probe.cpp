// xmx_i8_probe.cpp — Phase 36 standalone prototype: int8 x int8 -> int32
// joint_matrix GEMM (XMX) on B70, for the TE gemm_f32_i8w replacement
//   y[m,n] = sum_k a_i8[m,k] * w_i8[n,k]   (int32 acc)
// compared against a scalar reference.
//
// Build: icpx -fsycl -O3 -std=c++20 xmx_i8_probe.cpp -o xmx_i8_probe
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace sycl;
namespace jm = ext::oneapi::experimental::matrix;

// B70 int8 joint_matrix: m=1(?), n=64, k=32 per the query (a=9 sint8).
// Use 16x64x32: A [16,32] int8 row-major, B [32,64] int8 col-major (= W^T
// where W is [64,32] row-major), C [16,64] int32.
constexpr int kM = 16, kN = 64, kK = 32;
using I8A = jm::joint_matrix<sub_group, uint8_t, jm::use::a, kM, kK, jm::layout::row_major>;
using I8B = jm::joint_matrix<sub_group, uint8_t, jm::use::b, kK, kN, jm::layout::col_major>;
using I32C = jm::joint_matrix<sub_group, int32_t, jm::use::accumulator, kM, kN>;

template <typename T, access::address_space AS>
inline multi_ptr<T, AS> jm_ptr(T* p) {
    return address_space_cast<AS, access::decorated::legacy>(p);
}

int main(int argc, char** argv) {
    const int M = 16, N = 64, K = 64;
    std::vector<uint8_t> A(M * K), W(N * K);
    for (int i = 0; i < M * K; ++i) A[i] = static_cast<uint8_t>((i * 7 + 3) % 61 + 1);
    for (int i = 0; i < N * K; ++i) W[i] = static_cast<uint8_t>((i * 13 + 5) % 61 + 1);

    queue q{default_selector_v, property::queue::in_order()};
    uint8_t* dA = malloc_device<uint8_t>(M * K, q);
    uint8_t* dW = malloc_device<uint8_t>(N * K, q);
    int32_t* dC = malloc_device<int32_t>(M * N, q);
    q.memcpy(dA, A.data(), M * K); q.memcpy(dW, W.data(), N * K); q.wait();

    const int n_tiles_m = M / kM, n_tiles_n = N / kN, k_chunks = K / kK;
    q.submit([&](handler& h) {
        local_accessor<uint8_t, 1> slmA(kM * kK, h);
        local_accessor<uint8_t, 1> slmB(kN * kK, h);
        local_accessor<int32_t, 1> slmC(kM * kN, h);
        h.parallel_for(nd_range<1>(range<1>(32), range<1>(32)), [=](nd_item<1> it) {
            auto sg = it.get_sub_group();
            if (it.get_local_id(0) >= 32) return;
            for (int tm = 0; tm < n_tiles_m; ++tm) {
                for (int tn = 0; tn < n_tiles_n; ++tn) {
                    I32C acc;
                    jm::joint_matrix_fill(sg, acc, 0);
                    for (int kc = 0; kc < k_chunks; ++kc) {
                        // load A tile [tm*16..+16, kc*32..+32] -> slm (row-major)
                        for (int i = it.get_local_id(0); i < kM * kK; i += 32) {
                            int r = i / kK, c = i % kK;
                            slmA[i] = dA[(tm * kM + r) * K + kc * kK + c];
                        }
                        // load W tile [tn*64..+64, kc*32..+32] -> slm (store transposed: B is [32,64] col-major = W^T)
                        for (int i = it.get_local_id(0); i < kN * kK; i += 32) {
                            int r = i / kK, c = i % kK;
                            slmB[c * kN + r] = dW[(tn * kN + r) * K + kc * kK + c];
                        }
                        it.barrier();
                        I8A a_tile; I8B b_tile;
                        jm::joint_matrix_load(sg, a_tile,
                            jm_ptr<uint8_t, access::address_space::local_space>(&slmA[0]), (size_t)kK);
                        jm::joint_matrix_load(sg, b_tile,
                            jm_ptr<uint8_t, access::address_space::local_space>(&slmB[0]), (size_t)kN);
                        jm::joint_matrix_mad(sg, acc, a_tile, b_tile, acc);
                        it.barrier();
                    }
                    jm::joint_matrix_store(sg, acc,
                        jm_ptr<int32_t, access::address_space::local_space>(&slmC[0]), (size_t)kN, jm::layout::row_major);
                    it.barrier();
                    for (int i = it.get_local_id(0); i < kM * kN; i += 32) {
                        int r = i / kN, c = i % kN;
                        dC[(tm * kM + r) * N + tn * kN + c] = slmC[i];
                    }
                    it.barrier();
                }
            }
        });
    });
    q.wait();

    std::vector<int32_t> C(M * N);
    q.memcpy(C.data(), dC, M * N * 4).wait();
    long bad = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            long ref = 0;
            for (int k = 0; k < K; ++k) ref += (long)A[m * K + k] * (long)W[n * K + k];
            if (C[m * N + n] != ref) { ++bad; if (bad < 5) printf("MISMATCH m=%d n=%d got=%d ref=%ld\n", m, n, C[m * N + n], ref); }
        }
    printf("i8 GEMM M=%d N=%d K=%d bad=%ld / %d\n", M, N, K, bad, M * N);
    return bad == 0 ? 0 : 1;
}
