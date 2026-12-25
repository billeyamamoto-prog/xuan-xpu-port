// smoke_audio_op_check.cpp — Phase 29 (item 103): isolated conv_transpose1d
// bridge validation: perf-opt conv_transpose1d_bf16 (stride 2 / pad 0 full
// output) + padded crop vs the scalar launch_conv_transpose1d, on the same
// synthetic tensors (padded case: pad = (k - stride)/2 as BigVGAN upsample).
#include "sycl_kernels.hpp"
#include "vae_perf_opt.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace sycl;
static std::vector<float> synth(size_t n, uint32_t seed) {
    std::vector<float> v(n); uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u;
        v[i] = 0.5f * (2.0f * (static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f) - 1.0f); }
    return v;
}
int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    xpu_vae_perf_opt::VaePerfOptXpu mgr; std::string err;
    xpu_vae_perf_opt::VaePerfOptConfig vc; std::string cerr;
    if (!mgr.configure(vc, &cerr)) { std::printf("configure fail %s\n", cerr.c_str()); return 2; }
    const int N = 2, C = 32, Cout = 48, L = 5, Kw = 8, pad = 3;
    const int oFull = 2 * (L - 1) + Kw, oL = oFull - 2 * pad;
    auto h_in = synth((size_t)N * C * L, 1);
    auto h_w = synth((size_t)C * Cout * Kw, 2);
    auto h_b = synth((size_t)Cout, 3);
    float *d_in = malloc_device<float>((size_t)N*C*L, q);
    float *d_w = malloc_device<float>((size_t)C*Cout*Kw, q);
    float *d_b = malloc_device<float>((size_t)Cout, q);
    float *d_out = malloc_device<float>((size_t)N*Cout*oL, q);
    q.memcpy(d_in, h_in.data(), h_in.size()*4).wait();
    q.memcpy(d_w, h_w.data(), h_w.size()*4).wait();
    q.memcpy(d_b, h_b.data(), h_b.size()*4).wait();
    xpu_av_vd::kernels::launch_conv_transpose1d(q, d_in, d_w, d_b, d_out, N, C, Cout, L, Kw, 2, pad);
    q.wait();
    std::vector<float> ref((size_t)N*Cout*oL);
    q.memcpy(ref.data(), d_out, ref.size()*4).wait();

    // bridge: f32 -> bf16 boundary, perf-opt convT1d (stride2 pad0 full out), crop [pad, pad+oL)
    __hip_bfloat16 *bi = malloc_device<__hip_bfloat16>((size_t)N*C*L, q);
    __hip_bfloat16 *bw = malloc_device<__hip_bfloat16>((size_t)C*Cout*Kw, q);
    __hip_bfloat16 *bb = malloc_device<__hip_bfloat16>((size_t)Cout, q);
    __hip_bfloat16 *bo = malloc_device<__hip_bfloat16>((size_t)N*Cout*oFull, q);
    float *tmp = malloc_device<float>((size_t)N*Cout*oFull, q);
    float *fast = malloc_device<float>((size_t)N*Cout*oL, q);
    mgr.f32_to_bf16_dev(q, d_in, bi, (int64_t)N*C*L, &err);
    mgr.f32_to_bf16_dev(q, d_w, bw, (int64_t)C*Cout*Kw, &err);
    mgr.f32_to_bf16_dev(q, d_b, bb, (int64_t)Cout, &err);
    const size_t wsb = (xpu_vae_perf_opt::VaePerfOptXpu::conv_transpose1d_workspace_bytes(N, C, L, Cout, Kw) + 255) & ~size_t(255);
    void* ws = malloc_device(wsb, q);
    int oL2 = 0;
    bool ok = mgr.conv_transpose1d_bf16(q, bi, N, C, L, bw, Cout, Kw, bb, bo, oL2, &err, ws, wsb);
    std::printf("convT1d_bf16 ok=%d oL2=%d (expect %d) err=%s\n", (int)ok, oL2, oFull, err.c_str());
    mgr.bf16_to_f32_dev(q, bo, tmp, (int64_t)N*Cout*oFull, &err);
    const int64_t rows = (int64_t)N*Cout;
    xpu_av_vd::kernels::for_each_1d(q, rows * oL, [=](int64_t g, int64_t) {
        const int64_t r = g / oL; const int64_t i = g - r * oL;
        fast[r * oL + i] = tmp[r * oFull + i + pad];
    });
    q.wait();
    std::vector<float> hf((size_t)N*Cout*oL);
    q.memcpy(hf.data(), fast, hf.size()*4).wait();
    double num=0,den=0,mx=0;
    for (size_t i=0;i<ref.size();++i){ double d=(double)hf[i]-ref[i]; num+=d*d; den+=(double)ref[i]*ref[i]; mx=std::fmax(mx,std::fabs(d)); }
    std::printf("bridge(padded) vs scalar relL2=%.4e maxabs=%.3e\n", std::sqrt(num/den), mx);
    // also verify that the un-cropped slice [0,oL) differs (crop is needed):
    // copy the device temp to the host first (NEVER dereference a device USM
    // pointer on the host — that is a segfault + xe engine reset, phase 15 lesson).
    std::vector<float> htmp((size_t)N*Cout*oFull);
    q.memcpy(htmp.data(), tmp, htmp.size()*4).wait();
    double num2=0;
    for (size_t i=0;i<ref.size();++i){ double d=(double)htmp[(i/oL)*oFull + (i%oL)]-ref[i]; num2+=d*d; }
    std::printf("no-crop vs scalar relL2=%.4e (expect large)\n", std::sqrt(num2/den));

    // pad=0 check of the same primitive (Kw=8, stride 2, no padding), WITH bias
    {
        float *d_out0 = malloc_device<float>((size_t)N*Cout*oFull, q);
        xpu_av_vd::kernels::launch_conv_transpose1d(q, d_in, d_w, d_b, d_out0, N, C, Cout, L, Kw, 2, 0);
        q.wait();
        std::vector<float> ref0((size_t)N*Cout*oFull);
        q.memcpy(ref0.data(), d_out0, ref0.size()*4).wait();
        double n0=0,d0=0;
        for (size_t i=0;i<ref0.size();++i){ double d=(double)htmp[i]-ref0[i]; n0+=d*d; d0+=(double)ref0[i]*ref0[i]; }
        std::printf("perf-opt convT1d pad=0 WITH bias vs scalar relL2=%.4e\n", std::sqrt(n0/d0));
        free(d_out0, q);
    }
    // bias = nullptr: isolate the bias convention (module puts bias only on k=0 positions)
    {
        float *d_out0 = malloc_device<float>((size_t)N*Cout*oFull, q);
        xpu_av_vd::kernels::launch_conv_transpose1d(q, d_in, d_w, nullptr, d_out0, N, C, Cout, L, Kw, 2, 0);
        q.wait();
        std::vector<float> ref0((size_t)N*Cout*oFull);
        q.memcpy(ref0.data(), d_out0, ref0.size()*4).wait();
        __hip_bfloat16 *bo0 = malloc_device<__hip_bfloat16>((size_t)N*Cout*oFull, q);
        float *tmp0 = malloc_device<float>((size_t)N*Cout*oFull, q);
        int oL3 = 0;
        bool ok3 = mgr.conv_transpose1d_bf16(q, bi, N, C, L, bw, Cout, Kw, nullptr, bo0, oL3, &err, ws, wsb);
        mgr.bf16_to_f32_dev(q, bo0, tmp0, (int64_t)N*Cout*oFull, &err);
        std::vector<float> h0((size_t)N*Cout*oFull);
        q.memcpy(h0.data(), tmp0, h0.size()*4).wait();
        double n0=0,d0=0,mx0=0;
        for (size_t i=0;i<ref0.size();++i){ double d=(double)h0[i]-ref0[i]; n0+=d*d; d0+=(double)ref0[i]*ref0[i]; mx0=std::fmax(mx0,std::fabs(d)); }
        std::printf("perf-opt convT1d pad=0 NO bias vs scalar relL2=%.4e maxabs=%.3e (ok=%d)\n", std::sqrt(n0/d0), mx0, (int)ok3);
        free(d_out0, q); free(bo0, q); free(tmp0, q);
    }
    return 0;
}
