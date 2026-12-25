// Phase-12 probe: call the omni lgrf_sdp fp16 sidecar (owner venv artifact,
// runtime dlopen, Apache-2.0) with a sycl::queue on device pointers to time
// per-call overhead for small (q_len, kv_len) shapes (Spark compacted-KV
// design sizing).  Original code, Apache-2.0.
#include <sycl/sycl.hpp>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
static sycl::queue* gq = nullptr;
static sycl::queue& qq() { if (!gq) gq = new sycl::queue(sycl::gpu_selector_v, sycl::property::queue::in_order()); return *gq; }
using sdp_fn = void (*)(void*, void*, void*, void*, void*, int, int, int, int, void*);
static double wall() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
extern "C" double p12_sdp_probe(int q_len, int kv_len, int Hq, int Hkv, int iters) {
    void* h = dlopen("/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) return -1.0;
    auto fn = reinterpret_cast<sdp_fn>(dlsym(h, "sdp_fp16"));
    if (!fn) return -2.0;
    sycl::queue& qu = qq();
    const size_t nq = (size_t)q_len * Hq * 128, nk = (size_t)kv_len * Hkv * 128;
    auto* Q = sycl::malloc_device<sycl::half>(nq, qu);
    auto* K = sycl::malloc_device<sycl::half>(nk, qu);
    auto* V = sycl::malloc_device<sycl::half>(nk, qu);
    auto* O = sycl::malloc_device<sycl::half>(nq, qu);
    auto* a = sycl::malloc_device<float>((size_t)Hq * 128, qu);
    qu.fill(a, 1.0f, (size_t)Hq * 128);
    qu.fill(Q, (sycl::half)0.0f, nq); qu.fill(K, (sycl::half)0.0f, nk); qu.fill(V, (sycl::half)0.0f, nk);
    qu.wait();
    fn(Q, K, V, a, O, q_len, kv_len, Hq, Hkv, (void*)&qu);
    qu.wait();
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        double t = wall();
        fn(Q, K, V, a, O, q_len, kv_len, Hq, Hkv, (void*)&qu);
        qu.wait();
        ts.push_back(wall() - t);
    }
    std::sort(ts.begin(), ts.end());
    sycl::free(Q, qu); sycl::free(K, qu); sycl::free(V, qu); sycl::free(O, qu); sycl::free(a, qu);
    return ts[ts.size() / 2];
}
