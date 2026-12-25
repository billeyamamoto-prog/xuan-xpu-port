// B70 bench/check driver for the completed xpu_bf16_attn bf16 flash attention.
//   bench check [S]   : random bf16 q/k/v -> kernel vs host f32 reference (first 8 rows)
//                       + dump q/k/v/out to P13E_ATTN_DUMP for a torch-SDPA comparison
//   bench time  [S]   : median latency
// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "xpu_bf16_attn.hpp"

using bf16 = sycl::ext::oneapi::bfloat16;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}
static std::vector<bf16> rand_bf16(size_t n, uint32_t seed) {
    std::vector<bf16> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float f = ((float)(s >> 8) / 16777216.0f - 0.5f) * 6.0f;
        v[i] = bf16(f);
    }
    return v;
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { double d = (double)a[i] - (double)b[i]; num += d * d; den += (double)b[i] * (double)b[i]; }
    return std::sqrt(num / (den > 0 ? den : 1));
}
int main(int argc, char** argv) {
    const char* cmd = argc > 1 ? argv[1] : "check";
    const int S = argc > 2 ? std::atoi(argv[2]) : (std::getenv("P13E_S") ? std::atoi(std::getenv("P13E_S")) : 11221);
    const int H = 56, D = 128;
    const float scale = 1.0f / std::sqrt((float)D);
    sycl::queue q{sycl::gpu_selector_v};
    const size_t nq = (size_t)S * H * D;
    auto hq = rand_bf16(nq, 1), hk = rand_bf16(nq, 2), hv = rand_bf16(nq, 3);
    bf16 *dq = sycl::malloc_device<bf16>(nq, q), *dk = sycl::malloc_device<bf16>(nq, q),
         *dv = sycl::malloc_device<bf16>(nq, q), *dout = sycl::malloc_device<bf16>(nq, q);
    q.memcpy(dq, hq.data(), nq * 2).wait();
    q.memcpy(dk, hk.data(), nq * 2).wait();
    q.memcpy(dv, hv.data(), nq * 2).wait();
    xpu_bf16_attn::Bf16AttnConfig cfg;
    if (std::strcmp(cmd, "check") == 0) {
        xpu_bf16_attn::launch_attn_bf16_flash_xpu(q, dq, H * D, dk, H * D, dv, H * D, dout, H * D, S, H, D, scale, cfg);
        q.wait();
        std::vector<bf16> ho(nq);
        q.memcpy(ho.data(), dout, nq * 2).wait();
        // host f32 reference for the first 8 rows
        std::vector<bf16> ref(nq);
        xpu_bf16_attn::bf16_flash_reference_f32(hq.data(), H * D, hk.data(), H * D, hv.data(), H * D,
                                               ref.data(), H * D, S, H, D, scale, std::min(S, 8));
        size_t n = (size_t)std::min(S, 8) * H * D;
        std::vector<float> a(n), b(n);
        for (size_t i = 0; i < n; ++i) { a[i] = (float)ho[i]; b[i] = (float)ref[i]; }
        bool fin = true;
        for (size_t i = 0; i < nq; ++i) { float f = (float)ho[i]; if (!std::isfinite(f)) { fin = false; break; } }
        std::printf("[proto-check] S=%d H=%d D=%d relL2(first 8 rows vs host f32 ref)=%.4e finite=%d\n",
                    S, H, D, rel_l2(a, b, n), (int)fin);
        std::FILE* f = std::fopen("/tmp/p13e_proto_q.bf16", "wb"); std::fwrite(hq.data(), 2, nq, f); std::fclose(f);
        f = std::fopen("/tmp/p13e_proto_k.bf16", "wb"); std::fwrite(hk.data(), 2, nq, f); std::fclose(f);
        f = std::fopen("/tmp/p13e_proto_v.bf16", "wb"); std::fwrite(hv.data(), 2, nq, f); std::fclose(f);
        f = std::fopen("/tmp/p13e_proto_out.bf16", "wb"); std::fwrite(ho.data(), 2, nq, f); std::fclose(f);
    } else {
        for (int i = 0; i < 2; ++i)
            xpu_bf16_attn::launch_attn_bf16_flash_xpu(q, dq, H * D, dk, H * D, dv, H * D, dout, H * D, S, H, D, scale, cfg);
        q.wait();
        const int iters = 3;
        std::vector<double> ts;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            xpu_bf16_attn::launch_attn_bf16_flash_xpu(q, dq, H * D, dk, H * D, dv, H * D, dout, H * D, S, H, D, scale, cfg);
            q.wait();
            ts.push_back(now_ms() - t0);
        }
        std::sort(ts.begin(), ts.end());
        const double flops = 2.0 * (double)H * S * S * (double)D * 2.0;
        std::printf("[proto-time] S=%d median=%.1f ms (%.3f TOPS)\n", S, ts[ts.size() / 2], flops / (ts[ts.size() / 2] * 1e9));
    }
    sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(dout, q);
    return 0;
}
