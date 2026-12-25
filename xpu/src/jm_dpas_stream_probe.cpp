// Realistic DPAS-stream probe: each sub-group owns one (8 x 16*STS) tile and streams K tiles from
// global memory -> LDS -> joint_matrix. Measures what a production xuan-style XPU kernel can reach
// (DPAS + LDS loads, no epilogue). STS in {1,2,4}. Also variant with K-major A (row stride = 32).
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <cstdio>
#include <chrono>
namespace sm = sycl::ext::oneapi::experimental::matrix;

template <int STS>
void stream_probe(sycl::queue& q, const char* tag, int iters = 5) {
    constexpr int M = 8, N = 16, K = 32, KT = 512;  // K steps of 32 => K=16384
    constexpr int WG = 256, SGS = WG / 16;
    constexpr int TILE_N = N * STS;
    const long total_tiles = 256 * 8;  // e.g. 2048 tiles
    const long nwg = total_tiles / SGS;
    int8_t* a = sycl::malloc_device<int8_t>((size_t)M * K * KT + 1024, q);
    int8_t* b = sycl::malloc_device<int8_t>((size_t)K * TILE_N * KT + 1024, q);
    int32_t* c = sycl::malloc_device<int32_t>((size_t)nwg * WG * M * N + 1024, q);
    q.memset(a, 1, (size_t)M * K * KT); q.memset(b, 2, (size_t)K * TILE_N * KT);
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1> sA(sycl::range<1>(SGS * M * K), h);
            sycl::local_accessor<int8_t, 1> sB(sycl::range<1>(SGS * STS * K * N), h);
            h.parallel_for(sycl::nd_range<1>((size_t)nwg * WG, WG), [=](sycl::nd_item<1> it) {
                const int tid = it.get_local_id(0);
                const int sg_local = tid / 16, lane = tid % 16;
                auto sg = it.get_sub_group();
                const long tile = (long)it.get_group(0) * SGS + sg_local;
                const long tmod = tile % 2048;
                const int pm = (int)(tmod % 64), pn = (int)(tmod / 64);
                int8_t* la = sA.get_multi_ptr<sycl::access::decorated::no>().get() + sg_local * M * K;
                int8_t* lb = sB.get_multi_ptr<sycl::access::decorated::no>().get() + sg_local * STS * K * N;
                auto a_lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(la);
                auto b_lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(lb);
                sm::joint_matrix<sycl::sub_group, int32_t, sm::use::accumulator, M, N, sm::layout::dynamic> acc[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) sm::joint_matrix_fill(sg, acc[i], 0);
                for (int kt = 0; kt < KT; ++kt) {
                    const int gk0 = kt * K;
                    for (int idx = lane; idx < M * K; idx += 16) {
                        const int r = idx / K, kk = idx % K;
                        la[idx] = a[(long)(pm * M + r) * (K * KT) + gk0 + kk];
                    }
                    for (int idx = lane; idx < STS * K * N; idx += 16) {
                        const int i = idx / (K * N), rem = idx % (K * N);
                        const int kk = rem / N, c = rem % N;
                        const long off = ((long)(pn * STS + i) * KT + kt) * (K * N) + kk * N + c;
                        lb[idx] = b[off];
                    }
                    sycl::group_barrier(sg);
                    sm::joint_matrix<sycl::sub_group, int8_t, sm::use::a, M, K, sm::layout::row_major> am;
                    sm::joint_matrix_load(sg, am, a_lp, K);
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) {
                        sm::joint_matrix<sycl::sub_group, int8_t, sm::use::b, K, N, sm::layout::row_major> bm;
                        sm::joint_matrix_load(sg, bm, b_lp + i * K * N, N);
                        sm::joint_matrix_mad(sg, acc[i], am, bm, acc[i]);
                    }
                    sycl::group_barrier(sg);
                }
                auto c_lp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(c + tile * STS * M * N);
                #pragma unroll
                for (int i = 0; i < STS; ++i) sm::joint_matrix_store(sg, acc[i], c_lp + i * M * N, N, sm::layout::row_major);
            });
        });
    };
    run(); q.wait();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) run();
    q.wait();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    double ops = 2.0 * M * N * K * KT * total_tiles * STS / STS;  // tiles each cover STS N blocks
    ops = 2.0 * M * N * K * KT * (double)nwg * SGS * STS;
    std::printf("[stream %s STS=%d] %.2f ms  %.1f TOPS  (nwg=%ld)\n", tag, STS, ms, ops / (ms * 1e9), nwg);
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}
int main() {
    sycl::queue q{sycl::gpu_selector_v};
    stream_probe<1>(q, "int8-lds");
    stream_probe<2>(q, "int8-lds");
    stream_probe<4>(q, "int8-lds");
    return 0;
}
