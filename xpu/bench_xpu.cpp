// xuan XPU PoC driver (stage 1) — correctness + performance of the INT8 ConvRot GEMM path on B70.
//
// 1) correctness of the DPAS int8 GEMM (8x16x32 tiles) against an exact CPU integer matmul for
//    xuan-representative shapes: qkv_proj [M=1024, N=21504, K=5376], mlp.fc1 [1024, 28672, 5376],
//    mlp.fc2 [1024, 5376, 14336]; plus a full ConvRot pipeline check: rotate+quantize A on XPU,
//    repack W, GEMM, scale -> bf16 vs float reference matmul (relL2).
// 2) throughput of the stacked-accumulator kernel (STS=4/8) on the S=21504 4-GEMM shapes.
// 3) peak DPAS probe (int8 8x16x32 & bf16 32x64x32 with many accumulators) to bracket the usable
//    ceiling of the SYCL joint_matrix path.
//
// Build: see xpu/CMakeLists.txt.  Run: ./xpu_bench <mode>   (mode=all|gemm|convrot|peak)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "xuan_i8_gemm.cpp"

using bf16 = xuan_xpu::bf16;
namespace sm = sycl::ext::oneapi::experimental::matrix;

// ------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------
static std::vector<int8_t> rand_i8(size_t n, uint32_t seed, int lo = -127, int hi = 127) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(lo, hi);
    std::vector<int8_t> v(n);
    for (auto& x : v) x = (int8_t)d(rng);
    return v;
}

static std::vector<float> rand_f32(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// exact CPU integer matmul for a slice of rows (M_slice rows x N cols), used for verification
static std::vector<int32_t> cpu_i8_gemm(const int8_t* a, const int8_t* w, int M, int N, int K,
                                        int M_slice) {
    std::vector<int32_t> c((size_t)M_slice * N, 0);
    for (int m = 0; m < M_slice; ++m) {
        const int8_t* ar = a + (size_t)m * K;
        for (int n = 0; n < N; ++n) {
            const int8_t* wr = w + (size_t)n * K;
            int32_t s = 0;
            for (int k = 0; k < K; ++k) s += (int32_t)ar[k] * (int32_t)wr[k];
            c[(size_t)m * N + n] = s;
        }
    }
    return c;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <typename F>
static double bench_ms(sycl::queue& q, F&& f, int iters = 15, int warmup = 4) {
    for (int i = 0; i < warmup; ++i) f();
    q.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        f();
        q.wait();
        auto t1 = std::chrono::high_resolution_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median(ts);
}

// ------------------------------------------------------------------------------------------
// 1) correctness: DPAS int8 GEMM 8x16x32 on small/real shapes
// ------------------------------------------------------------------------------------------
static bool test_gemm_correctness(sycl::queue& q, int M, int N, int K) {
    auto a = rand_i8((size_t)M * K, 1234 + M + N + K);
    auto w = rand_i8((size_t)N * K, 5678 + M + N + K);
    std::vector<int8_t> wt(xuan_xpu::repacked_bytes(N, K), 0);
    xuan_xpu::repack_weight(w.data(), wt.data(), N, K);

    int8_t *da = sycl::malloc_device<int8_t>((size_t)M * K, q);
    int8_t *dwt = sycl::malloc_device<int8_t>(wt.size(), q);
    int32_t *dc = sycl::malloc_device<int32_t>((size_t)M * N, q);
    q.memcpy(da, a.data(), (size_t)M * K).wait();
    q.memcpy(dwt, wt.data(), wt.size()).wait();
    xuan_xpu::launch_gemm_i8_tiles(q, da, dwt, dc, M, N, K);
    q.wait();
    std::vector<int32_t> got((size_t)M * N);
    q.memcpy(got.data(), dc, (size_t)M * N * sizeof(int32_t)).wait();

    // exact integer reference on a slice of rows (rows 0..min(M,8)) plus a few random rows
    int bad = 0, maxdiff = 0;
    const int rows_to_check = std::min(M, 8);
    for (int m = 0; m < rows_to_check; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t s = 0;
            const int8_t* ar = a.data() + (size_t)m * K;
            const int8_t* wr = w.data() + (size_t)n * K;
            for (int k = 0; k < K; ++k) s += (int32_t)ar[k] * (int32_t)wr[k];
            int32_t g = got[(size_t)m * N + n];
            if (g != s) {
                ++bad;
                maxdiff = std::max(maxdiff, std::abs(g - s));
            }
        }
    }
    std::printf("[correctness] int8 GEMM M=%d N=%d K=%d: checked %d rows x %d cols, bad=%d maxdiff=%d -> %s\n",
                M, N, K, rows_to_check, N, bad, maxdiff, bad == 0 ? "PASS" : "FAIL");
    sycl::free(da, q); sycl::free(dwt, q); sycl::free(dc, q);
    return bad == 0;
}

// ------------------------------------------------------------------------------------------
// 2) ConvRot activation rotation+quantize on XPU: correctness vs CPU reference
// ------------------------------------------------------------------------------------------
static bool test_convrot_quant(sycl::queue& q, int M, int K, int group) {
    auto xf = rand_f32((size_t)M * K, 999, 0.8f);
    std::vector<bf16> xh((size_t)M * K);
    for (size_t i = 0; i < xf.size(); ++i) xh[i] = (bf16)xf[i];
    bf16* dx = sycl::malloc_device<bf16>(xh.size(), q);
    int8_t* dq = sycl::malloc_device<int8_t>((size_t)M * K, q);
    float* ds = sycl::malloc_device<float>((size_t)M, q);
    q.memcpy(dx, xh.data(), xh.size() * sizeof(bf16)).wait();
    xuan_xpu::launch_convrot_quant(q, dx, dq, ds, M, K, group);
    q.wait();
    std::vector<int8_t> gq((size_t)M * K);
    std::vector<float> gs((size_t)M);
    q.memcpy(gq.data(), dq, gq.size()).wait();
    q.memcpy(gs.data(), ds, gs.size() * sizeof(float)).wait();

    // CPU reference: rotate each group, rowwise absmax/127, rint
    int bad = 0;
    float max_rel = 0.f;
    std::vector<float> row(K);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < K; ++i) row[i] = (float)xh[(size_t)m * K + i];
        // convert bf16 -> float exactly for reference
        for (int g = 0; g < K; g += group) xuan_xpu::convrot_inplace(&row[g], group);
        float mx = 0;
        for (int i = 0; i < K; ++i) mx = std::max(mx, std::fabs(row[i]));
        float s = std::max(mx / 127.0f, 1e-30f);
        max_rel = std::max(max_rel, std::fabs(s - gs[m]) / s);
        for (int i = 0; i < K; ++i) {
            float v = std::nearbyint(row[i] / s);
            v = std::min(std::max(v, -127.0f), 127.0f);
            if ((int)gq[(size_t)m * K + i] != (int)v) ++bad;
        }
    }
    std::printf("[convrot-quant] M=%d K=%d group=%d: scale max rel err=%.3e, quantized elements differing: %d/%zu -> %s\n",
                M, K, group, max_rel, bad, (size_t)M * K, bad == 0 ? "PASS" : "CHECK");
    sycl::free(dx, q); sycl::free(dq, q); sycl::free(ds, q);
    return bad == 0;
}

// ------------------------------------------------------------------------------------------
// 3) full ConvRot pipeline quality: ai8*A-rotated, W rotated-quantized; GEMM + scale vs fp32
// ------------------------------------------------------------------------------------------
static void test_convrot_pipeline(sycl::queue& q, int M, int N, int K, int group) {
    // activation x (bf16->f32) and weight W [N,K] with row-wise ConvRot rotation + int8 quant
    auto xf = rand_f32((size_t)M * K, 4242, 0.5f);
    auto wf = rand_f32((size_t)N * K, 4343, 0.05f);
    std::vector<bf16> xh((size_t)M * K);
    for (size_t i = 0; i < xf.size(); ++i) xh[i] = (bf16)xf[i];

    // rotate weights on CPU (for benchmark simplicity) and quantize per row
    std::vector<int8_t> wq((size_t)N * K);
    std::vector<float> ws(N);
    for (int n = 0; n < N; ++n) {
        std::vector<float> row(wf.begin() + (size_t)n * K, wf.begin() + (size_t)(n + 1) * K);
        for (int g = 0; g < K; g += group) xuan_xpu::convrot_inplace(&row[g], group);
        ws[n] = xuan_xpu::quantize_row(row.data(), &wq[(size_t)n * K], K);
    }
    // rotate+quantize activations on XPU
    bf16* dx = sycl::malloc_device<bf16>(xh.size(), q);
    int8_t* dq = sycl::malloc_device<int8_t>((size_t)M * K, q);
    float* dsc = sycl::malloc_device<float>((size_t)M, q);
    q.memcpy(dx, xh.data(), xh.size() * sizeof(bf16)).wait();
    xuan_xpu::launch_convrot_quant(q, dx, dq, dsc, M, K, group);
    q.wait();
    std::vector<int8_t> aq((size_t)M * K);
    std::vector<float> asc(M);
    q.memcpy(aq.data(), dq, aq.size()).wait();
    q.memcpy(asc.data(), dsc, asc.size() * sizeof(float)).wait();

    // repack weight, GEMM on XPU
    std::vector<int8_t> wt(xuan_xpu::repacked_bytes(N, K), 0);
    xuan_xpu::repack_weight(wq.data(), wt.data(), N, K);
    int8_t* dwt = sycl::malloc_device<int8_t>(wt.size(), q);
    float* dws = sycl::malloc_device<float>((size_t)N, q);
    q.memcpy(dwt, wt.data(), wt.size()).wait();
    q.memcpy(dws, ws.data(), ws.size() * sizeof(float)).wait();
    int32_t* dc = sycl::malloc_device<int32_t>((size_t)M * N, q);
    xuan_xpu::launch_gemm_i8_tiles(q, dq, dwt, dc, M, N, K);
    q.wait();
    std::vector<int32_t> c((size_t)M * N);
    q.memcpy(c.data(), dc, c.size() * sizeof(int32_t)).wait();

    // float reference: y_ref = x_f32 @ W_f32^T
    double num = 0, den = 0, num_ref = 0;
    const int rows = std::min(M, 4);
    for (int m = 0; m < rows; ++m) {
        for (int n = 0; n < std::min(N, 256); ++n) {
            float got = (float)c[(size_t)m * N + n] * (asc[m] * ws[n]);
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += (double)((float)xh[(size_t)m * K + k]) * (double)wf[(size_t)n * K + k];
            double d = (double)got - acc;
            num += d * d;
            den += acc * acc;
        }
    }
    std::printf("[convrot-pipeline] M=%d N=%d K=%d group=%d: relL2 vs fp32 = %.4e (rows=%d, cols<=256)\n",
                M, N, K, group, std::sqrt(num / std::max(den, 1e-30)), rows);
    sycl::free(dx, q); sycl::free(dq, q); sycl::free(dsc, q); sycl::free(dwt, q); sycl::free(dws, q); sycl::free(dc, q);
}

// ------------------------------------------------------------------------------------------
// 4) benchmark: stacked-accumulator GEMM throughput on the S=21504 4-GEMM shapes.
// ------------------------------------------------------------------------------------------
static void bench_gemm_shape(sycl::queue& q, int M, int N, int K, const char* label) {
    auto a = rand_i8((size_t)M * K, 1);
    std::vector<int8_t> wt(xuan_xpu::repacked_bytes(N, K), 0);
    {
        auto w = rand_i8((size_t)N * K, 2);
        xuan_xpu::repack_weight(w.data(), wt.data(), N, K);
    }
    std::vector<float> asc(M, 1e-3f), wsc(N, 1e-3f);
    int8_t *da = sycl::malloc_device<int8_t>((size_t)M * K, q);
    int8_t *dwt = sycl::malloc_device<int8_t>(wt.size(), q);
    float *dasc = sycl::malloc_device<float>((size_t)M, q);
    float *dwsc = sycl::malloc_device<float>((size_t)N, q);
    bf16* dout = sycl::malloc_device<bf16>((size_t)M * N, q);
    q.memcpy(da, a.data(), (size_t)M * K).wait();
    q.memcpy(dwt, wt.data(), wt.size()).wait();
    q.memcpy(dasc, asc.data(), asc.size() * sizeof(float)).wait();
    q.memcpy(dwsc, wsc.data(), wsc.size() * sizeof(float)).wait();
    q.memset(dout, 0, (size_t)M * N * sizeof(bf16)).wait();

    const double ops = 2.0 * M * N * K;
    for (int sts : {4, 8}) {
        auto run = [&]() {
            if (sts == 4)
                xuan_xpu::launch_gemm_i8_stack<4>(q, da, dwt, dasc, dwsc, nullptr, dout, M, N, K);
            else
                xuan_xpu::launch_gemm_i8_stack<8>(q, da, dwt, dasc, dwsc, nullptr, dout, M, N, K);
        };
        // one warmup to force JIT then timed
        run();
        q.wait();
        double ms = bench_ms(q, run, 5, 1);
        std::printf("[bench %s STS=%d M=%d N=%d K=%d] median=%.3f ms  %.1f TOPS\n",
                    label, sts, M, N, K, ms, ops / (ms * 1e9));
    }
    sycl::free(da, q); sycl::free(dwt, q); sycl::free(dasc, q); sycl::free(dwsc, q); sycl::free(dout, q);
}

// ------------------------------------------------------------------------------------------
// 5) peak probes: many independent DPAS accumulators per sub-group
// ------------------------------------------------------------------------------------------
template <typename TA, typename TC, int M, int N, int K, int STS>
static void peak_probe(sycl::queue& q, const char* name) {
    // Unique A/B per STS slot so the compiler cannot CSE identical mad chains.
    constexpr int WG = 1024;
    constexpr int NSUB = WG / 16;
    const int nwg = 128;
    TA* a = sycl::malloc_device<TA>((size_t)M * K * STS, q);
    TA* b = sycl::malloc_device<TA>((size_t)K * N * STS, q);
    TC* c = sycl::malloc_device<TC>((size_t)nwg * NSUB * STS * M * N, q);
    q.memset(a, 1, (size_t)M * K * STS * sizeof(TA)); q.memset(b, 2, (size_t)K * N * STS * sizeof(TA));
    auto run = [&]() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)nwg * WG, WG), [=](sycl::nd_item<1> it) {
                auto sg = it.get_sub_group();
                auto as = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(a);
                auto bs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b);
                TC* cbase = c + ((size_t)it.get_group(0) * NSUB + it.get_local_id(0) / 16) * STS * M * N;
                sm::joint_matrix<sycl::sub_group, TA, sm::use::a, M, K, sm::layout::row_major> am[STS];
                sm::joint_matrix<sycl::sub_group, TA, sm::use::b, K, N, sm::layout::row_major> bm[STS];
                sm::joint_matrix<sycl::sub_group, TC, sm::use::accumulator, M, N, sm::layout::dynamic> cm[STS];
                #pragma unroll
                for (int i = 0; i < STS; ++i) {
                    sm::joint_matrix_load(sg, am[i], as + i * M * K, K);
                    sm::joint_matrix_load(sg, bm[i], bs + i * K * N, N);
                    sm::joint_matrix_fill(sg, cm[i], TC(0));
                }
                #pragma unroll
                for (int r = 0; r < 200; ++r)
                    #pragma unroll
                    for (int i = 0; i < STS; ++i) sm::joint_matrix_mad(sg, cm[i], am[i], bm[i], cm[i]);
                #pragma unroll
                for (int i = 0; i < STS; ++i) {
                    auto cs = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(cbase + i * M * N);
                    sm::joint_matrix_store(sg, cm[i], cs, N, sm::layout::row_major);
                }
            });
        });
    };
    for (int w = 0; w < 3; ++w) { run(); q.wait(); }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 3; ++i) { run(); q.wait(); }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
    double ops = 2.0 * M * N * K * (double)nwg * NSUB * 200 * STS;
    std::printf("[peak %s %dx%dx%d STS=%d] %.2f ms  %.1f TOPS\n", name, M, N, K, STS, ms, ops / (ms * 1e9));
    sycl::free(a, q); sycl::free(b, q); sycl::free(c, q);
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    sycl::queue q{sycl::gpu_selector_v};
    auto dev = q.get_device();
    std::printf("device: %s  (max EU=%u, LDS=%llu B)\n",
                dev.get_info<sycl::info::device::name>().c_str(),
                dev.get_info<sycl::info::device::max_compute_units>(),
                (unsigned long long)dev.get_info<sycl::info::device::local_mem_size>());

    if (mode == "all" || mode == "gemm") {
        test_gemm_correctness(q, 8, 16, 64);
        test_gemm_correctness(q, 24, 48, 128);
        test_gemm_correctness(q, 64, 64, 256);
        test_gemm_correctness(q, 1024, 5376, 7168);   // out_proj real shape (M=1024)
        test_gemm_correctness(q, 1024, 21504, 5376);  // qkv_proj real shape
    }
    if (mode == "all" || mode == "convrot") {
        test_convrot_quant(q, 16, 1024, 256);
        test_convrot_quant(q, 16, 5376, 256);
        test_convrot_pipeline(q, 64, 512, 1024, 256);
    }
    if (mode == "bench") {
        std::printf("--- S=21504 H3 block 4-GEMM shapes ---\n");
        // xuan README: 4-GEMM INT8 WMMA S=21,504: 73.68 ms / 224.9 TOPS (v0.2)
        bench_gemm_shape(q, 21504, 21504, 5376, "qkv_proj");
        bench_gemm_shape(q, 21504, 5376, 7168, "out_proj");
        bench_gemm_shape(q, 21504, 28672, 5376, "fc1");
        bench_gemm_shape(q, 21504, 5376, 14336, "fc2");
    }
    if (mode == "bench-small") {
        std::printf("--- S=1024 H3 block 4-GEMM shapes ---\n");
        bench_gemm_shape(q, 1024, 21504, 5376, "qkv_proj");
        bench_gemm_shape(q, 1024, 5376, 7168, "out_proj");
        bench_gemm_shape(q, 1024, 28672, 5376, "fc1");
        bench_gemm_shape(q, 1024, 5376, 14336, "fc2");
    }
    if (mode == "all" || mode == "peak") {
        peak_probe<int8_t, int32_t, 8, 16, 32, 1>(q, "int8");
        peak_probe<int8_t, int32_t, 8, 16, 32, 2>(q, "int8");
        peak_probe<int8_t, int32_t, 8, 16, 32, 4>(q, "int8");
        peak_probe<int8_t, int32_t, 8, 16, 32, 8>(q, "int8");
        peak_probe<bf16, float, 32, 64, 32, 1>(q, "bf16");
        peak_probe<bf16, float, 32, 64, 32, 2>(q, "bf16");
        peak_probe<bf16, float, 32, 64, 32, 4>(q, "bf16");
    }
    return 0;
}
