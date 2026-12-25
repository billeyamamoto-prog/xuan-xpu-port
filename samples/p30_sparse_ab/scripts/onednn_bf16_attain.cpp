// onednn_bf16_attain.cpp — Phase 30: oneDNN bf16 GEMM attainable-peak
// reference for the sparse-attn A/B (NOTES-IMPL §11.5: "time a oneDNN bf16
// GEMM shaped like the QK/PV workload → T_attain").
// One process, one in-order queue, device USM only. Shapes:
//   attn-like  M=10240 K=128 N=10240   (K=128 = head dim: QK/PV-like)
//   batched    32 x (590 x 590 x 128)  (per-head dense QK shape, looped)
//   peak       M=8192 K=1024 N=8192    (compute-bound bf16 peak reference)
// Prints TFLOP/s and ms per shape; T_attain = best TFLOP/s observed.
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double bench(sycl::queue& q, dnnl::engine& eng, int64_t M, int64_t K, int64_t N,
                    dnnl::memory::data_type dt, int reps, int batch = 1) {
    using dt_t = dnnl::memory::data_type;
    const size_t es = (dt == dt_t::f32) ? 4 : 2;
    auto md_a = dnnl::memory::desc({M, K}, dt, dnnl::memory::format_tag::ab);
    auto md_b = dnnl::memory::desc({K, N}, dt, dnnl::memory::format_tag::ba);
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
        for (int bb = 0; bb < batch; ++bb) {
            prim.execute(strm, {{DNNL_ARG_SRC, ma}, {DNNL_ARG_WEIGHTS, mb}, {DNNL_ARG_DST, mc}});
        }
        strm.wait();
        best = std::min(best, now_s() - t0);
    }
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
    return best * 1e3;
}

int main() {
    sycl::queue q{sycl::property::queue::in_order()};
    dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
    struct Shape { int64_t M, K, N; int batch; const char* name; };
    Shape shapes[] = {
        {10240, 128, 10240, 1, "attn-like M10240 K128 N10240"},
        {590, 128, 590, 32, "batched 32 x (590x590x128)"},
        {8192, 1024, 8192, 1, "peak M8192 K1024 N8192"},
    };
    for (auto& s : shapes) {
        const double f32 = bench(q, eng, s.M, s.K, s.N, dnnl::memory::data_type::f32, 3, s.batch);
        const double bf16 = bench(q, eng, s.M, s.K, s.N, dnnl::memory::data_type::bf16, 3, s.batch);
        const double flops = 2.0 * s.M * s.K * s.N * s.batch;
        std::printf("GEMM %s  f32=%.3f ms  bf16=%.3f ms  speedup=%.2fx  bf16_TFLOP/s=%.3f  f32_TFLOP/s=%.3f\n",
                    s.name, f32, bf16, f32 / bf16, flops / (bf16 * 1e-3) / 1e12,
                    flops / (f32 * 1e-3) / 1e12);
    }
    return 0;
}
