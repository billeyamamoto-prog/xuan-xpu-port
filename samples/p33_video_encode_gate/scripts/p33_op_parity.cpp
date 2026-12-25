// p33_op_parity.cpp — Phase 33 debugging helper: run a single op through the
// module's real kernel launcher (GPU or CPU SYCL stub) and dump the output
// for a GPU-vs-CPU comparison.  Tiny shapes only; one process, one queue.
#include "video_vae_encode_xpu.hpp"
#include "sycl_kernels.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace xpu_vae;
int main(int argc, char** argv) {
    // args: op C T H W  (op = conv | gn)
    const char* op = argc > 1 ? argv[1] : "conv";
    int C = argc > 2 ? atoi(argv[2]) : 4, T = argc > 3 ? atoi(argv[3]) : 2,
        H = argc > 4 ? atoi(argv[4]) : 4, W = argc > 5 ? atoi(argv[5]) : 4;
    const char* outc = argc > 6 ? argv[6] : "/tmp/p33_op_out.bin";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    const size_t in_n = (size_t)C * T * H * W;
    float* in = (float*)sycl::malloc_device(in_n * 4, q);
    std::vector<float> hin(in_n);
    for (size_t i = 0; i < in_n; ++i) hin[i] = (float)((i * 7 + 1) % 101) / 101.0f - 0.5f;
    q.memcpy(in, hin.data(), in_n * 4);
    q.wait();
    if (op[0] == 'c') {  // conv C->C, k3, front 2, sp1
        const size_t w_n = (size_t)C * C * 27;
        float* w = (float*)sycl::malloc_device(w_n * 4, q);
        std::vector<float> hw(w_n);
        for (size_t i = 0; i < w_n; ++i) hw[i] = (float)((i * 13 + 5) % 17) / (17.0f * 27.0f) * 0.1f;
        q.memcpy(w, hw.data(), w_n * 4);
        float* b = (float*)sycl::malloc_device(C * 4, q);
        std::vector<float> hb(C, 0.01f);
        q.memcpy(b, hb.data(), C * 4);
        float* out = (float*)sycl::malloc_device(in_n * 4, q);
        q.wait();
        sycl_kernels::Conv3dSpec spec{w, b, C, C, 3, 3, 3, 1, 1, 1, 2, 1, 1, 1, 1, false};
        int32_t ot = 0, oh = 0, ow = 0;
        sycl_kernels::launch_causal_conv3d(q, in, T, H, W, out, ot, oh, ow, spec);
        q.wait();
        std::vector<float> ho(in_n);
        q.memcpy(ho.data(), out, in_n * 4);
        q.wait();
        std::printf("conv out[%d,%d,%d] \n", ot, oh, ow);
        FILE* f = fopen(outc, "wb"); fwrite(ho.data(), 4, ho.size(), f); fclose(f);
    } else {  // gn: stats + silu
        float* gamma = (float*)sycl::malloc_device(C * 4, q);
        float* beta = (float*)sycl::malloc_device(C * 4, q);
        float* mean = (float*)sycl::malloc_device((size_t)T * 32 * 4, q);
        float* rstd = (float*)sycl::malloc_device((size_t)T * 32 * 4, q);
        float* out = (float*)sycl::malloc_device(in_n * 4, q);
        std::vector<float> hg(C), hbe(C);
        for (int i = 0; i < C; ++i) { hg[i] = 1.0f + 0.01f * i; hbe[i] = -0.1f + 0.003f * i; }
        q.memcpy(gamma, hg.data(), C * 4); q.memcpy(beta, hbe.data(), C * 4);
        q.wait();
        sycl_kernels::launch_groupnorm_stats(q, in, mean, rstd, C, T, H, W, 32, 1e-6f);
        sycl_kernels::launch_groupnorm_silu(q, in, gamma, beta, mean, rstd, out, C, T, H, W, 32);
        q.wait();
        std::vector<float> ho(in_n), hm(T * 32), hr(T * 32);
        q.memcpy(ho.data(), out, in_n * 4);
        q.memcpy(hm.data(), mean, T * 32 * 4);
        q.memcpy(hr.data(), rstd, T * 32 * 4);
        q.wait();
        FILE* f = fopen(outc, "wb"); fwrite(ho.data(), 4, ho.size(), f); fclose(f);
        std::string path = std::string(outc) + ".stats";
        FILE* g = fopen(path.c_str(), "wb"); fwrite(hm.data(), 4, hm.size(), g);
        fwrite(hr.data(), 4, hr.size(), g); fclose(g);
    }
    return 0;
}
