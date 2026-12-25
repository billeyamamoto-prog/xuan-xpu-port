// gemm_bench.cpp — Phase 28: measure oneDNN f32 vs bf16 matmul at the decoder's
// real linear shapes (M=1797, K=2048, N=6144/2048/16384/8192->2048).  One
// process, one in-order queue, device USM only.
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double bench(sycl::queue& q, dnnl::engine& eng, int64_t M, int64_t K, int64_t N,
                    dnnl::memory::data_type dt, int reps) {
    using dt_t = dnnl::memory::data_type;
    const size_t es = (dt == dt_t::f32) ? 4 : 2;
    auto md_a = dnnl::memory::desc({M, K}, dt, dnnl::memory::format_tag::ab);
    auto md_b = dnnl::memory::desc({K, N}, dt, dnnl::memory::format_tag::ba);  // W [N,K] row-major
    auto md_c = dnnl::memory::desc({M, N}, dt_t::f32, dnnl::memory::format_tag::ab);
    dnnl::matmul::primitive_desc pd(eng, md_a, md_b, md_c);
    void* a = sycl::malloc_device(static_cast<size_t>(M) * K * es, q);
    void* b = sycl::malloc_device(static_cast<size_t>(N) * K * es, q);
    void* c = sycl::malloc_device(static_cast<size_t>(M) * N * 4, q);
    auto ma = dnnl::sycl_interop::make_memory(pd.src_desc(), eng, dnnl::sycl_interop::memory_kind::usm, a);
    auto mb = dnnl::sycl_interop::make_memory(pd.weights_desc(), eng, dnnl::sycl_interop::memory_kind::usm, b);
    auto mc = dnnl::sycl_interop::make_memory(pd.dst_desc(), eng, dnnl::sycl_interop::memory_kind::usm, c);
    dnnl::matmul prim(pd);
    auto strm = dnnl::sycl_interop::make_stream(eng, q);
    double best = 1e9;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_s();
        prim.execute(strm, {{DNNL_ARG_SRC, ma}, {DNNL_ARG_WEIGHTS, mb}, {DNNL_ARG_DST, mc}});
        strm.wait();
        best = std::min(best, now_s() - t0);
    }
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
    return best * 1e3;
}

int main(int argc, char** argv) {
    const int64_t M = argc > 1 ? atoll(argv[1]) : 1797;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
    struct Shape { int64_t K, N; const char* name; };
    Shape shapes[] = {{2048, 6144, "qkv"}, {2048, 2048, "out"}, {2048, 16384, "w1"}, {8192, 2048, "w2"}};
    for (auto& s : shapes) {
        const double f32 = bench(q, eng, M, s.K, s.N, dnnl::memory::data_type::f32, 3);
        const double bf16 = bench(q, eng, M, s.K, s.N, dnnl::memory::data_type::bf16, 3);
        std::printf("GEMM %s M=%lld K=%lld N=%lld  f32=%.1f ms  bf16=%.1f ms  speedup=%.2fx\n",
                    s.name, (long long)M, (long long)s.K, (long long)s.N, f32, bf16, f32 / bf16);
    }
    return 0;
}
