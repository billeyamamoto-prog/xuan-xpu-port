// p37_op_check_s5.cpp — Phase 37: isolated stride-5 conv_transpose1d check:
// perf-opt conv_transpose1d_bf16 (stride=5, pad 0 full output) + crop [pad, pad+oL)
// + f32 bias vs the scalar launch_conv_transpose1d (BigVGAN upsample semantics,
// kw=9, pad=2).  Also re-runs the stride-2 case as regression.
#include "sycl_kernels.hpp"
#include "vae_perf_opt.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace sycl;
using namespace xpu_vae_perf_opt;
static std::vector<float> synth(size_t n, uint32_t seed) {
    std::vector<float> v(n); uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u;
        v[i] = 0.5f * (2.0f * (static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f) - 1.0f); }
    return v;
}
static int one_case(sycl::queue& q, VaePerfOptXpu& mgr, int N, int C, int Cout, int L, int Kw, int stride, int seed) {
    std::string err;
    const int pad = (Kw - stride) / 2;
    const int oFull = stride * (L - 1) + Kw;
    const int oL = oFull - 2 * pad;
    auto h_in = synth((size_t)N * C * L, seed + 1);
    auto h_w = synth((size_t)C * Cout * Kw, seed + 2);
    auto h_b = synth((size_t)Cout, seed + 3);
    float *d_in = malloc_device<float>((size_t)N * C * L, q), *d_w = malloc_device<float>((size_t)C * Cout * Kw, q);
    float *d_b = malloc_device<float>((size_t)Cout, q), *d_out = malloc_device<float>((size_t)N * Cout * oL, q);
    q.memcpy(d_in, h_in.data(), h_in.size() * 4).wait();
    q.memcpy(d_w, h_w.data(), h_w.size() * 4).wait();
    q.memcpy(d_b, h_b.data(), h_b.size() * 4).wait();
    xpu_av_vd::kernels::launch_conv_transpose1d(q, d_in, d_w, d_b, d_out, N, C, Cout, L, Kw, stride, pad);
    q.wait();
    std::vector<float> ref((size_t)N * Cout * oL);
    q.memcpy(ref.data(), d_out, ref.size() * 4).wait();
    // bridge equivalent: bf16 conversion, perf-opt stride-general full output, crop + f32 bias
    __hip_bfloat16 *bi = malloc_device<__hip_bfloat16>((size_t)N * C * L, q);
    __hip_bfloat16 *bw = malloc_device<__hip_bfloat16>((size_t)C * Cout * Kw, q);
    __hip_bfloat16 *bb = malloc_device<__hip_bfloat16>((size_t)Cout, q);
    __hip_bfloat16 *bo = malloc_device<__hip_bfloat16>((size_t)N * Cout * oFull, q);
    float *tmp = malloc_device<float>((size_t)N * Cout * oFull, q);
    mgr.f32_to_bf16_dev(q, d_in, bi, (int64_t)N * C * L, &err);
    mgr.f32_to_bf16_dev(q, d_w, bw, (int64_t)C * Cout * Kw, &err);
    mgr.f32_to_bf16_dev(q, d_b, bb, (int64_t)Cout, &err);
    const size_t wsb = (VaePerfOptXpu::conv_transpose1d_workspace_bytes(N, C, L, Cout, Kw) + 255) & ~size_t(255);
    void *ws = malloc_device(wsb, q);
    int oL2 = 0;
    bool ok = mgr.conv_transpose1d_bf16(q, bi, N, C, L, bw, Cout, Kw, nullptr, bo, oL2, &err, ws, wsb, stride);
    printf("stride=%d kw=%d pad=%d L=%d ok=%d oL2=%d (expect %d) err=%s\n", stride, Kw, pad, L, (int)ok, oL2, oFull, err.c_str());
    if (!ok) return 1;
    mgr.bf16_to_f32_dev(q, bo, tmp, (int64_t)N * Cout * oFull, &err);
    std::vector<float> htmp((size_t)N * Cout * oFull);
    q.memcpy(htmp.data(), tmp, htmp.size() * 4).wait();
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        size_t r = i / oL, j = i % oL;
        double v = (double)htmp[r * oFull + j + pad] + (double)h_b[r % Cout];
        double d = v - ref[i]; num += d * d; den += (double)ref[i] * ref[i]; mx = std::fmax(mx, std::fabs(d));
    }
    printf("bridge vs scalar (bf16 boundary) relL2=%.4e maxabs=%.3e\n", std::sqrt(num / (den + 1e-30)), mx);
    // dump first few mismatches for diagnosis
    for (int k = 0; k < 8; ++k) {
        size_t r = 0, j = k; double v = (double)htmp[r * oFull + j + pad] + (double)h_b[0];
        printf("  j=%d ref=%.6f fast=%.6f\n", k, ref[k], v);
    }
    free(d_in, q); free(d_w, q); free(d_b, q); free(d_out, q); free(bi, q); free(bw, q); free(bb, q); free(bo, q); free(tmp, q); free(ws, q);
    return 0;
}
int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    VaePerfOptXpu mgr; std::string err;
    VaePerfOptConfig vc;
    if (!mgr.configure(vc, &err)) { printf("configure fail %s\n", err.c_str()); return 2; }
    one_case(q, mgr, 2, 32, 48, 5, 8, 2, 100);
    one_case(q, mgr, 2, 512, 256, 20, 9, 5, 200);
    one_case(q, mgr, 2, 64, 32, 13, 9, 5, 300);
    // actual audio stage-1 shape (T=2: L=10*5=50...) and T=124 (L=620) variants
    one_case(q, mgr, 2, 512, 256, 50, 9, 5, 400);
    one_case(q, mgr, 2, 512, 256, 620, 9, 5, 500);
    one_case(q, mgr, 2, 1024, 512, 124, 9, 5, 600);
    return 0;
}
