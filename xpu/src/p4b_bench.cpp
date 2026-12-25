// xuan → Intel XPU phase-4b driver: fast dense attention via omni lgrf_sdp
// sidecar (runtime dlopen; packed-qkv layout) + comparison with our v1 XMX
// kernel and (with P4B_IMPL) the block path hook.
//
//   P4B_IMPL=omni   : launch_attn_omni (sidecar + gather)
//   P4B_IMPL=v1     : launch_attn_dense_fast (16x16x16 XMX, phase 4)
//   default         : omni
//
// Commands: attn-fast-check | attn-fast-bench
// Env: P4B_S, P4B_IMPL, P4B_DUMP (path for out dump), P4B_ITERS.
//
// Build: icpx -fsycl -O3 -std=c++20 -I src src/p4b_bench.cpp -o build/p4b_bench -ldl
// (no torch needed; the sidecar is dlopen'd at runtime from the owner venv).
//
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
#include <string>
#include <vector>

#include "attn_dense_fast.cpp"
#include "attn_omni_bridge.cpp"

using namespace xuan_xpu;
using bf16 = sycl::ext::oneapi::bfloat16;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}
static std::vector<uint16_t> f32_to_bf16v(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        o[i] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    return o;
}
static std::vector<float> bf16_to_f32v(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u = (uint32_t)v[i] << 16;
        std::memcpy(&o[i], &u, 4);
    }
    return o;
}
static float bf16_to_f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)a[i] * (double)a[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}
static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}
// deterministic random bf16 qkv in [-1,1) approx N(0,1)
static void fill_random_qkv(std::vector<uint16_t>& qkv) {
    uint64_t s = 0x123456789abcdefULL;
    auto rnd = [&]() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (float)((int64_t)(s & 0xffffff) - 0x800000) / 8388608.0f;
    };
    for (auto& v : qkv) {
        float x = (rnd() + rnd() + rnd()) * 0.6f;
        v = f32_to_bf16v({x})[0];
    }
}
// CPU fp32 reference for the first nr rows: o[q,h,d] = softmax(scale q.k) v
static void cpu_ref_rows(const std::vector<float>& qf, std::vector<float>& ref,
                         int64_t S, int64_t H, int64_t D, float scale, int64_t nr) {
    const int64_t inner = H * D;
    ref.assign((size_t)nr * inner, 0.0f);
    for (int64_t q = 0; q < nr; ++q) {
        for (int64_t h = 0; h < H; ++h) {
            std::vector<float> sc((size_t)S);
            float m = -1e30f;
            for (int64_t t = 0; t < S; ++t) {
                float dot = 0;
                const float* qr = &qf[(size_t)q * 3 * inner + h * D];
                const float* kr = &qf[(size_t)t * 3 * inner + inner + h * D];
                for (int64_t d = 0; d < D; ++d) dot += qr[d] * kr[d];
                sc[(size_t)t] = dot * scale;
                m = std::max(m, sc[(size_t)t]);
            }
            float sum = 0;
            for (int64_t t = 0; t < S; ++t) { sc[(size_t)t] = std::exp(sc[(size_t)t] - m); sum += sc[(size_t)t]; }
            for (int64_t d = 0; d < D; ++d) {
                float a = 0;
                for (int64_t t = 0; t < S; ++t)
                    a += sc[(size_t)t] * qf[(size_t)t * 3 * inner + 2 * inner + h * D + d];
                ref[(size_t)q * inner + h * D + d] = a / sum;
            }
        }
    }
}

static int run_impl(const char* impl, const bf16* dqkv, bf16* dout, int64_t S, int64_t H,
                    int64_t D, float scale, sycl::queue& q) {
    if (strcmp(impl, "v1") == 0) return launch_attn_dense_fast(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, &q);
    return launch_attn_omni(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, &q);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s attn-fast-check|attn-fast-bench\n", argv[0]); return 2; }
    const std::string cmd = argv[1];
    const int64_t S = std::getenv("P4B_S") ? std::atoll(std::getenv("P4B_S")) : 64;
    const char* impl = std::getenv("P4B_IMPL") ? std::getenv("P4B_IMPL") : "omni";
    const int64_t H = 56, D = 128, INNER = H * D;
    const float scale = 1.0f / std::sqrt((float)D);
    try {
        sycl::queue q{sycl::gpu_selector_v};
        std::printf("[p4b] device: %s impl=%s S=%ld\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                    impl, (long)S);
        std::vector<uint16_t> qkv((size_t)S * 3 * INNER);
        fill_random_qkv(qkv);
        bf16* dqkv = sycl::malloc_device<bf16>(qkv.size(), q);
        bf16* dout = sycl::malloc_device<bf16>((size_t)S * INNER, q);
        q.memcpy(dqkv, qkv.data(), qkv.size() * 2).wait();
        q.memset(dout, 0, (size_t)S * INNER * 2).wait();

        if (cmd == "attn-fast-check") {
            int rc = run_impl(impl, dqkv, dout, S, H, D, scale, q);
            q.wait();
            if (rc) { std::printf("run failed rc=%d (%s)\n", rc, omni_sdp_error()); return 1; }
            std::vector<uint16_t> ho((size_t)S * INNER);
            q.memcpy(ho.data(), dout, ho.size() * 2).wait();
            const size_t nrows = ((size_t)S < 8 ? (size_t)S : 8);
            const size_t n = nrows * INNER;
            auto qf = bf16_to_f32v(qkv);
            std::vector<float> ref;
            cpu_ref_rows(qf, ref, S, H, D, scale, (int64_t)nrows);
            auto of = bf16_to_f32v(ho);
            std::vector<float> got(of.begin(), of.begin() + n);
            std::printf("[attn-fast-check] S=%ld H=%ld D=%ld impl=%s relL2=%.4e maxabs=%.3e (first %ld rows)\n",
                        (long)S, (long)H, (long)D, impl, rel_l2(ref, got), max_abs_diff(ref, got), (long)nrows);
            bool fin = true;
            for (size_t i = 0; i < (size_t)S * INNER; ++i)
                if (!std::isfinite(bf16_to_f(ho[i]))) { fin = false; break; }
            std::printf("[attn-fast-check] finite=%d\n", (int)fin);
            const char* dp = std::getenv("P4B_DUMP") ? std::getenv("P4B_DUMP") : "/tmp/xuan-xpu-p4b/out_attn.bf16";
            FILE* f = std::fopen(dp, "wb");
            if (f) { std::fwrite(ho.data(), 2, ho.size(), f); std::fclose(f); }
            FILE* f2 = std::fopen("/tmp/xuan-xpu-p4b/in_attn_qkv.bf16", "wb");
            if (f2) { std::fwrite(qkv.data(), 2, qkv.size(), f2); std::fclose(f2); }
        } else if (cmd == "attn-fast-bench") {
            // warmup
            for (int i = 0; i < 2; ++i) run_impl(impl, dqkv, dout, S, H, D, scale, q);
            q.wait();
            const int iters = std::getenv("P4B_ITERS") ? std::atoi(std::getenv("P4B_ITERS"))
                                                       : (S > 2048 ? 5 : (S > 256 ? 20 : 100));
            std::vector<double> ts;
            for (int i = 0; i < iters; ++i) {
                const double t0 = now_ms();
                run_impl(impl, dqkv, dout, S, H, D, scale, q);
                q.wait();
                ts.push_back(now_ms() - t0);
            }
            std::sort(ts.begin(), ts.end());
            const double med = ts[ts.size() / 2];
            const double flops = 2.0 * (double)H * S * S * (double)D * 2.0;  // QK + PV
            std::printf("[attn-fast-bench] S=%ld H=%ld D=%ld impl=%s median=%.4f ms (%.2f TOPS of 4*H*S^2*D)\n",
                        (long)S, (long)H, (long)D, impl, med, flops / (med * 1e9));
        } else {
            std::printf("unknown cmd %s\n", cmd.c_str());
            return 2;
        }
        sycl::free(dqkv, q);
        sycl::free(dout, q);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
    return 0;
}
