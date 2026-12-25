// standalone test of xpu_vae::sycl_kernels::launch_onednn_conv3d
#include "video_vae_encode_xpu.hpp"
#include "sycl_kernels.hpp"
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cmath>
using namespace xpu_vae;
int main(int argc, char** argv) {
    int C = argc > 1 ? atoi(argv[1]) : 128;
    int T = argc > 2 ? atoi(argv[2]) : 17, H = argc > 3 ? atoi(argv[3]) : 32, W = argc > 4 ? atoi(argv[4]) : 32;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    const size_t in_n = (size_t)C * T * H * W, w_n = (size_t)C * C * 27;
    std::vector<float> hin(in_n, 0.01f), hw(w_n, 0.001f), hb(C, 0.5f);
    float *d_in = (float*)sycl::malloc_device(in_n * 4, q), *d_w = (float*)sycl::malloc_device(w_n * 4, q), *d_b = (float*)sycl::malloc_device(C * 4, q), *d_o = (float*)sycl::malloc_device(in_n * 4, q);
    q.memcpy(d_in, hin.data(), in_n * 4); q.memcpy(d_w, hw.data(), w_n * 4); q.memcpy(d_b, hb.data(), C * 4); q.wait();
    xpu_vae::sycl_kernels::Conv3dSpec spec{d_w, d_b, C, C, 3, 3, 3, 1, 1, 1, 2, 1, 1, 1, 1, false};
    int32_t ot = 0, oh = 0, ow = 0;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = xpu_vae::sycl_kernels::launch_onednn_conv3d(q, d_in, T, H, W, d_o, ot, oh, ow, spec);
    q.wait();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> ho((size_t)C * ot * oh * ow);
    q.memcpy(ho.data(), d_o, ho.size() * 4).wait();
    double s = 0; bool fin = true; float mx = 0;
    for (float v : ho) { if (!std::isfinite(v)) fin = false; s += v; mx = fmaxf(mx, fabsf(v)); }
    std::printf("launch_onednn_conv3d C=%d T=%d H=%d W=%d ok=%d out[%d,%d,%d,%d] ms=%.1f mean=%.4f absmax=%.4f finite=%d\n", C, T, H, W, (int)ok, C, ot, oh, ow, ms, s / ho.size(), mx, (int)fin);
    return 0;
}
