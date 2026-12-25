// attn_bench.cpp — Phase 28: time the perf-opt attention_bf16 and the decoder's
// f32 path-equivalent (dnnl batched + softmax rows) at seq=1797 H=32 D=64.
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "vae_perf_opt.hpp"
namespace vpo = xpu_vae_perf_opt;
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char** argv) {
    const int seq = argc > 1 ? atoi(argv[1]) : 1797;
    const int H = 32, D = 64;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    vpo::VaePerfOptConfig cfg;
    vpo::VaePerfOptXpu mgr; std::string err;
    if (!mgr.configure(cfg, &err)) { std::printf("configure failed %s\n", err.c_str()); return 2; }
    const size_t n = static_cast<size_t>(seq) * H * D;
    __hip_bfloat16 *Q = (__hip_bfloat16*)sycl::malloc_device(n * 2, q);
    __hip_bfloat16 *K = (__hip_bfloat16*)sycl::malloc_device(n * 2, q);
    __hip_bfloat16 *V = (__hip_bfloat16*)sycl::malloc_device(n * 2, q);
    __hip_bfloat16 *O = (__hip_bfloat16*)sycl::malloc_device(n * 2, q);
    // attention workspace
    size_t ws_bytes = vpo::VaePerfOptXpu::attention_workspace_bytes(seq, seq, H, D);
    // enlarge: give 200MB so tile picker uses bigger tiles
    ws_bytes = std::max<size_t>(ws_bytes, 200u * 1024 * 1024);
    void* ws = sycl::malloc_device(ws_bytes, q);
    q.memset(Q, 0, n * 2).wait();
    mgr.attention_bf16(q, Q, K, V, O, seq, seq, H, D, false, &err, ws, ws_bytes);
    double best = 1e9;
    for (int i = 0; i < 3; ++i) {
        const double t0 = now_s();
        const bool ok = mgr.attention_bf16(q, Q, K, V, O, seq, seq, H, D, false, &err, ws, ws_bytes);
        q.wait();
        if (!ok) { std::printf("attention_bf16 failed: %s\n", err.c_str()); return 3; }
        best = std::min(best, now_s() - t0);
    }
    std::printf("attention_bf16 seq=%d H=%d D=%d  best=%.1f ms  ws=%zu MB\n", seq, H, D, best * 1e3, ws_bytes / (1024 * 1024));
    return 0;
}
