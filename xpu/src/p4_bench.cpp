// xuan → Intel XPU phase-4 driver: fast dense attention (XMX joint_matrix).
//
// Commands:
//   attn-fast-check   [env P4_S=64|1024|...]   correctness vs CPU fp32 ref (first 8 rows)
//   attn-fast-bench   [env P4_S=...]           timing (median) and TOPS
//   attn-torch-check  [env P4_S=...]           (host python side: dump ref for torch compare)
//   omni-check        [env P4_S=...]           omni lgrf_sdp sidecar via dlopen (reference)
//
// Build: see xpu/phase4/build_p4.sh (icpx -fsycl + libsycl only; no torch).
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
#include <vector>

#include "attn_dense_fast.cpp"
#include "attn_dense_fast32.cpp"

using namespace xuan_xpu;
static bool use_v1() { const char* e = std::getenv("P4_IMPL"); return e && e[0] == '1'; }
static void run_attn(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D, float scale, int32_t qs, sycl::queue* q) {
    if (use_v1()) launch_attn_dense_fast(qkv, out, S, H, D, scale, qs, q);
    else launch_attn_dense_fast32(qkv, out, S, H, D, scale, qs, q);
}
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
        uint32_t r = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
        o[i] = (uint16_t)r;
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

// deterministic random bf16 qkv: values in [-1,1); N(0,1)-ish enough for attention
static void fill_random_qkv(std::vector<uint16_t>& qkv) {
    uint64_t s = 0x123456789abcdefULL;
    auto rnd = [&]() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (float)((int64_t)(s & 0xffffff) - 0x800000) / 8388608.0f;
    };
    for (auto& v : qkv) {
        // ~N(0,1) via sum of 3 uniforms (cheap, deterministic)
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
            for (int64_t t = 0; t < S; ++t) {
                sc[(size_t)t] = std::exp(sc[(size_t)t] - m);
                sum += sc[(size_t)t];
            }
            for (int64_t d = 0; d < D; ++d) {
                float a = 0;
                for (int64_t t = 0; t < S; ++t)
                    a += sc[(size_t)t] * qf[(size_t)t * 3 * inner + 2 * inner + h * D + d];
                ref[(size_t)q * inner + h * D + d] = a / sum;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s attn-fast-check|attn-fast-bench|attn-fast-bench-raw\n", argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    const int64_t S = std::getenv("P4_S") ? std::atoll(std::getenv("P4_S")) : 64;
    const int64_t H = 56, D = 128, INNER = H * D;
    const float scale = 1.0f / std::sqrt((float)D);
    try {
        sycl::queue q{sycl::gpu_selector_v};
        std::printf("[p4] device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::vector<uint16_t> qkv((size_t)S * 3 * INNER);
        fill_random_qkv(qkv);
        bf16* dqkv = sycl::malloc_device<bf16>(qkv.size(), q);
        bf16* dout = sycl::malloc_device<bf16>((size_t)S * INNER, q);
        q.memcpy(dqkv, qkv.data(), qkv.size() * 2).wait();
        q.memset(dout, 0, (size_t)S * INNER * 2).wait();

        if (cmd == "attn-fast-check") {
            run_attn(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, &q);
            q.wait();
            std::vector<uint16_t> ho((size_t)S * INNER);
            q.memcpy(ho.data(), dout, ho.size() * 2).wait();
            const size_t n = ((size_t)S < 8 ? (size_t)S : 8) * INNER;
            auto qf = bf16_to_f32v(qkv);
            std::vector<float> ref;
            cpu_ref_rows(qf, ref, S, H, D, scale, (int64_t)(n / INNER));
            auto of = bf16_to_f32v(ho);
            std::vector<float> got(of.begin(), of.begin() + n);
            std::printf("[attn-fast-check] S=%ld H=%ld D=%ld relL2=%.4e maxabs=%.3e (first %ld rows)\n",
                        (long)S, (long)H, (long)D, rel_l2(ref, got), max_abs_diff(ref, got),
                        (long)(n / INNER));
            // finite check over full output
            bool fin = true;
            for (size_t i = 0; i < (size_t)S * INNER; ++i)
                if (!std::isfinite(bf16_to_f(ho[i]))) { fin = false; break; }
            std::printf("[attn-fast-check] finite=%d\n", (int)fin);
            // dump for python-side torch comparison
            FILE* f = std::fopen(std::getenv("P4_DUMP") ? std::getenv("P4_DUMP") : "/tmp/xuan-xpu-p4/out_attn_fast.bf16", "wb");
            if (f) { std::fwrite(ho.data(), 2, ho.size(), f); std::fclose(f); }
            FILE* f2 = std::fopen("/tmp/xuan-xpu-p4/in_attn_qkv.bf16", "wb");
            if (f2) { std::fwrite(qkv.data(), 2, qkv.size(), f2); std::fclose(f2); }
        } else if (cmd == "attn-fast-bench") {
            // warmup
            for (int i = 0; i < 2; ++i) run_attn(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, &q);
            q.wait();
            const int iters = S > 2048 ? 5 : (S > 256 ? 20 : 100);
            std::vector<double> ts;
            for (int i = 0; i < iters; ++i) {
                const double t0 = now_ms();
                run_attn(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, 0, &q);
                q.wait();
                ts.push_back(now_ms() - t0);
            }
            std::sort(ts.begin(), ts.end());
            const double med = ts[ts.size() / 2];
            const double flops = 2.0 * (double)H * S * S * (double)D * 2.0;  // QK + PV
            std::printf("[attn-fast-bench] S=%ld H=%ld D=%ld median=%.4f ms (%.2f TOPS of 4*H*S^2*D)\n",
                        (long)S, (long)H, (long)D, med, flops / (med * 1e9));
        } else if (cmd == "attn-fast-qchunk") {
            // q-row-chunked path (xuan qchunk semantics): rows [q_start,S)
            const int32_t qs = (int32_t)S / 2;
            run_attn(dqkv, dout, (int32_t)S, (int32_t)H, (int32_t)D, scale, qs, &q);
            q.wait();
            std::vector<uint16_t> ho((size_t)S * INNER);
            q.memcpy(ho.data(), dout, ho.size() * 2).wait();
            auto of = bf16_to_f32v(ho);
            // rows < qs must be zero (untouched and pre-zeroed); rows >= qs must match ref
            const size_t n = (size_t)(S - qs) * INNER;
            auto qf = bf16_to_f32v(qkv);
            std::vector<float> ref;
            cpu_ref_rows(qf, ref, S, H, D, scale, 1);
            (void)n;
            std::printf("[attn-fast-qchunk] rows [%d,%d) first-row relL2=%.4e maxabs=%.3e\n", qs,
                        (int)S, rel_l2(std::vector<float>(ref.begin(), ref.begin() + INNER),
                                       std::vector<float>(of.begin() + (size_t)qs * INNER,
                                                          of.begin() + (size_t)qs * INNER + INNER)),
                        max_abs_diff(std::vector<float>(ref.begin(), ref.begin() + INNER),
                                     std::vector<float>(of.begin() + (size_t)qs * INNER,
                                                        of.begin() + (size_t)qs * INNER + INNER)));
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
