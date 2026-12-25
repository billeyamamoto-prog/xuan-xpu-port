// Phase-13c: which oneDNN matmul configuration reproduces torch's
// F.linear(x, w, bias) bit-exactly on the XPU (gold's condition_proj path)?
// Reads cond (bf16 [1231,5120]), w (bf16 [5376,5120]), bias (bf16 [5376]) and
// the gold expected output; tries:
//   (a) bf16 GEMM + f32 bias add + bf16 cast
//   (b) bias as f32 bias_desc + bf16 dst (oneDNN bias primitive)
//   (c) bias as bf16 bias_desc + bf16 dst (may fail to construct)
// Prints relL2 for each.
// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <cstdio>
#include <vector>
#include <cmath>
using bf16 = sycl::ext::oneapi::bfloat16;
static std::vector<bf16> rd(const char* p, size_t n) { std::vector<bf16> v(n); FILE* f = fopen(p, "rb"); fread(v.data(), 2, n, f); fclose(f); return v; }
static double rel(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)(float)a[i] - (double)(float)b[i]; num += d * d; den += (double)(float)b[i] * (double)(float)b[i]; }
    return std::sqrt(num / den);
}
int main(int argc, char** argv) {
    sycl::queue q{sycl::property::queue::in_order()};
    const int64_t M = 1231, K = 5120, N = 5376;
    auto hx = rd(argv[1], (size_t)M * K);
    auto hw = rd(argv[2], (size_t)N * K);
    auto hb = rd(argv[3], (size_t)N);
    auto hg = rd(argv[4], (size_t)M * N);
    bf16 *dx = sycl::malloc_device<bf16>((size_t)M * K, q), *dw = sycl::malloc_device<bf16>((size_t)N * K, q),
         *db = sycl::malloc_device<bf16>((size_t)N, q), *dc = sycl::malloc_device<bf16>((size_t)M * N, q);
    q.memcpy(dx, hx.data(), hx.size() * 2).wait(); q.memcpy(dw, hw.data(), hw.size() * 2).wait(); q.memcpy(db, hb.data(), hb.size() * 2).wait();
    dnnl::engine eng{dnnl::engine::kind::gpu, 0};
    // (a) bf16 GEMM (bf16 dst) -> then f32 add + cast
    {
        dnnl::memory::desc a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::memory::desc b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba);
        dnnl::memory::desc c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::matmul::primitive_desc pd(eng, a_md, b_md, c_md, dnnl::primitive_attr());
        dnnl::matmul prim(pd);
        dnnl::memory am(a_md, eng, dx), bm(b_md, eng, dw), cm(c_md, eng, dc);
        prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
        dnnl::stream(eng).wait();
        q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
        std::vector<bf16> out((size_t)M * N); q.memcpy(out.data(), dc, out.size() * 2).wait();
        printf("(a) bf16 GEMM only vs gold: %.4e\n", rel(out, hg));
        std::vector<float> og((size_t)M * N); q.memcpy(og.data(), dc, og.size() * 2); // dummy
        // f32 add + cast
        for (int64_t r = 0; r < M; ++r) for (int64_t c2 = 0; c2 < N; ++c2) out[(size_t)r * N + c2] = (bf16)((float)out[(size_t)r * N + c2] + (float)hb[c2]);
        printf("(a2) bf16 GEMM + bf16 bias add (our old path) vs gold: %.4e\n", rel(out, hg));
    }
    // (a3) f32-dst GEMM + f32 bias add + bf16 cast
    {
        dnnl::memory::desc a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::memory::desc b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba);
        dnnl::memory::desc c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
        dnnl::matmul::primitive_desc pd(eng, a_md, b_md, c_md, dnnl::primitive_attr());
        dnnl::matmul prim(pd);
        float* dc32 = sycl::malloc_device<float>((size_t)M * N, q);
        dnnl::memory am(a_md, eng, dx), bm(b_md, eng, dw), cm(c_md, eng, dc32);
        prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
        dnnl::stream(eng).wait();
        q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
        std::vector<float> out32((size_t)M * N); q.memcpy(out32.data(), dc32, out32.size() * 4).wait();
        std::vector<bf16> out((size_t)M * N);
        for (int64_t r = 0; r < M; ++r) for (int64_t c2 = 0; c2 < N; ++c2) out[(size_t)r * N + c2] = (bf16)(out32[(size_t)r * N + c2] + (float)hb[c2]);
        printf("(a3) f32-dst GEMM + f32 bias + cast vs gold: %.4e\n", rel(out, hg));
        sycl::free(dc32, q);
    }
    // (a4) bf16 GEMM (bf16 dst) + f32 bias via post-op: emulate with a kernel adding bias in f32 to the bf16 acc
    {
        // bf16 GEMM dst bf16 = dummytest; compare (float)bf16_acc + bias cast vs gold
        dnnl::memory::desc a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::memory::desc b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba);
        dnnl::memory::desc c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
        dnnl::matmul::primitive_desc pd(eng, a_md, b_md, c_md, dnnl::primitive_attr());
        dnnl::matmul prim(pd);
        dnnl::memory am(a_md, eng, dx), bm(b_md, eng, dw), cm(c_md, eng, dc);
        prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
        dnnl::stream(eng).wait();
        q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
        std::vector<bf16> out((size_t)M * N); q.memcpy(out.data(), dc, out.size() * 2).wait();
        for (int64_t r = 0; r < M; ++r) for (int64_t c2 = 0; c2 < N; ++c2) out[(size_t)r * N + c2] = (bf16)((float)out[(size_t)r * N + c2] + (float)hb[c2]);
        printf("(a4) bf16 GEMM+bias cast (== a2) vs gold: %.4e\n", rel(out, hg));
    }
    // (b) bias f32 desc + bf16 dst
    {
        try {
            dnnl::memory::desc a_md({(dnnl_dim_t)M, (dnnl_dim_t)K}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
            dnnl::memory::desc b_md({(dnnl_dim_t)K, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ba);
            dnnl::memory::desc bias_md({(dnnl_dim_t)N}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::a);
            dnnl::memory::desc c_md({(dnnl_dim_t)M, (dnnl_dim_t)N}, dnnl::memory::data_type::bf16, dnnl::memory::format_tag::ab);
            dnnl::matmul::primitive_desc pd(eng, a_md, b_md, bias_md, c_md, dnnl::primitive_attr());
            dnnl::matmul prim(pd);
            std::vector<float> hbiasf((size_t)N); for (int64_t i = 0; i < N; ++i) hbiasf[i] = (float)hb[i];
            float* dbias = sycl::malloc_device<float>((size_t)N, q); q.memcpy(dbias, hbiasf.data(), hbiasf.size() * 4).wait();
            dnnl::memory am(a_md, eng, dx), bm(b_md, eng, dw), bsm(bias_md, eng, dbias), cm(c_md, eng, dc);
            prim.execute(dnnl::stream(eng), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_BIAS, bsm}, {DNNL_ARG_DST, cm}});
            dnnl::stream(eng).wait();
            q.submit([&](sycl::handler& h) { h.single_task([=]() {}); }).wait();
            std::vector<bf16> out((size_t)M * N); q.memcpy(out.data(), dc, out.size() * 2).wait();
            printf("(b) bias-f32 oneDNN bias matmul vs gold: %.4e\n", rel(out, hg));
        } catch (std::exception& e) { printf("(b) err: %s\n", e.what()); }
    }
    return 0;
}
