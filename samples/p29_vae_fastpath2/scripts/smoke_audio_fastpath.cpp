// smoke_audio_fastpath.cpp — Phase 29 (item 103): small-shape GPU parity for the
// audio VAE BF16 fast path (xpu-av-vd AudioVaeXpu decode/encode with
// use_vae_fastpath on vs off) on the real ComfyUI MiniMax-H3 audio VAE ckpt.
// One process, one in-order queue, one staged decoder/encoder; the fast path
// config is toggled between runs.  Prints relL2 / maxabs / nonfinite and ms.
// Usage: smoke_audio_fastpath <audio_ckpt> <mode:decode|encode> <t_lat_or_samples> [seed]
#include "xpu_av_vd_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xpu_av_vd;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<float> synth(size_t n, uint32_t seed, float amp) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f;
        v[i] = amp * (2.0f * u - 1.0f);
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s ckpt decode|encode t[,samples] [seed]\n", argv[0]); return 2; }
    const char* ckpt = argv[1];
    const std::string mode = argv[2];
    const int t = std::atoi(argv[3]);
    const uint32_t seed = argc > 4 ? static_cast<uint32_t>(std::atoi(argv[4])) : 1u;
    std::string err;
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        AudioVaeXpu av;
        const double t0 = now_s();
        if (!av.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 2; }
        const double t_probe = now_s() - t0;
        const AudioVaeConfig& c = av.config();
        std::printf("probe %.2fs C_lat=%d latent_dim=%d init_ch=%d ups=%d kernels=%d hop=%d\n",
                    t_probe, c.latent_channels, c.latent_dim, c.upsample_initial_ch,
                    c.num_upsamples, c.num_kernels, c.hop_length);
        const int32_t bs = 2;  // stereo flattened: B=1, S=2
        if (mode == "decode") {
            const int32_t T = t;
            const size_t nz = static_cast<size_t>(bs) * c.latent_channels * T;
            std::vector<float> hz = synth(nz, seed, 1.0f);
            const size_t wbytes = av.weight_bytes();
            const size_t ws = av.plan_workspace_bytes(1, 2, T);
            const size_t n_out = static_cast<size_t>(bs) * T * c.hop_length;
            std::printf("plan: weight_bytes=%zu ws=%zu out=%zu\n", wbytes, ws, n_out);
            void* dbuf = sycl::malloc_device(wbytes + 1024, q);
            if (!dbuf) { std::fprintf(stderr, "malloc weights failed\n"); return 3; }
            const double ts0 = now_s();
            if (!av.stage(q, dbuf, wbytes + 1024, &err)) { std::fprintf(stderr, "stage: %s\n", err.c_str()); return 4; }
            const double t_stage = now_s() - ts0;
            float* d_z = sycl::malloc_device<float>(nz, q);
            q.memcpy(d_z, hz.data(), nz * sizeof(float)).wait();
            void* wbuf = sycl::malloc_device(ws, q);
            float* d_out = sycl::malloc_device<float>(n_out, q);
            auto run = [&](bool fp) -> double {
                av.set_use_vae_fastpath(fp);
                const double a = now_s();
                if (!av.decode(d_z, d_out, 1, 2, T, wbuf, ws, &err)) {
                    std::fprintf(stderr, "decode fp=%d failed: %s\n", (int)fp, err.c_str());
                    return -1;
                }
                q.wait();
                return now_s() - a;
            };
            const double tb = run(false);
            std::vector<float> ob(n_out);
            q.memcpy(ob.data(), d_out, n_out * sizeof(float)).wait();
            const double tf = run(true);
            std::vector<float> of(n_out);
            q.memcpy(of.data(), d_out, n_out * sizeof(float)).wait();
            double num = 0, den = 0, maxabs = 0; size_t nonfinite = 0;
            for (size_t i = 0; i < n_out; ++i) {
                const float a = ob[i], b = of[i];
                if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
                const double d = (double)b - (double)a;
                num += d * d; den += (double)a * (double)a;
                maxabs = std::fmax(maxabs, std::fabs(d));
            }
            const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
            std::printf("RESULT mode=decode t=%d base_ms=%.1f fast_ms=%.1f relL2=%.6e maxabs=%.3e nonfinite=%zu stage_s=%.2f %s\n",
                        T, tb * 1e3, tf * 1e3, relL2, maxabs, nonfinite, t_stage,
                        (tb > 0 && tf > 0 && nonfinite == 0 && relL2 < 5e-2) ? "PASS" : "FAIL");
            sycl::free(d_z, q); sycl::free(dbuf, q); sycl::free(wbuf, q); sycl::free(d_out, q);
            return 0;
        } else if (mode == "encode") {
            const int32_t n_samples = t;
            const int32_t T = (n_samples + c.hop_length - 1) / c.hop_length;
            const size_t nw = static_cast<size_t>(bs) * static_cast<size_t>(n_samples);
            std::vector<float> hw = synth(nw, seed, 0.5f);
            const size_t wbytes = av.weight_bytes();
            const size_t ws = av.plan_encode_workspace_bytes(1, 2, n_samples);
            const size_t n_out = static_cast<size_t>(bs) * c.latent_channels * T;
            std::printf("plan: weight_bytes=%zu encode_ws=%zu out=%zu T=%d\n", wbytes, ws, n_out, T);
            void* dbuf = sycl::malloc_device(wbytes + 1024, q);
            if (!dbuf) { std::fprintf(stderr, "malloc weights failed\n"); return 3; }
            if (!av.stage(q, dbuf, wbytes + 1024, &err)) { std::fprintf(stderr, "stage: %s\n", err.c_str()); return 4; }
            float* d_wav = sycl::malloc_device<float>(nw, q);
            q.memcpy(d_wav, hw.data(), nw * sizeof(float)).wait();
            void* wbuf = sycl::malloc_device(ws, q);
            float* d_out = sycl::malloc_device<float>(n_out, q);
            auto run = [&](bool fp) -> double {
                av.set_use_vae_fastpath(fp);
                const double a = now_s();
                if (!av.encode(d_wav, d_out, 1, 2, n_samples, wbuf, ws, &err)) {
                    std::fprintf(stderr, "encode fp=%d failed: %s\n", (int)fp, err.c_str());
                    return -1;
                }
                q.wait();
                return now_s() - a;
            };
            const double tb = run(false);
            std::vector<float> ob(n_out);
            q.memcpy(ob.data(), d_out, n_out * sizeof(float)).wait();
            const double tf = run(true);
            std::vector<float> of(n_out);
            q.memcpy(of.data(), d_out, n_out * sizeof(float)).wait();
            double num = 0, den = 0, maxabs = 0; size_t nonfinite = 0;
            for (size_t i = 0; i < n_out; ++i) {
                const float a = ob[i], b = of[i];
                if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
                const double d = (double)b - (double)a;
                num += d * d; den += (double)a * (double)a;
                maxabs = std::fmax(maxabs, std::fabs(d));
            }
            const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
            std::printf("RESULT mode=encode samples=%d T=%d base_ms=%.1f fast_ms=%.1f relL2=%.6e maxabs=%.3e nonfinite=%zu %s\n",
                        n_samples, T, tb * 1e3, tf * 1e3, relL2, maxabs, nonfinite,
                        (tb > 0 && tf > 0 && nonfinite == 0 && relL2 < 5e-2) ? "PASS" : "FAIL");
            sycl::free(d_wav, q); sycl::free(dbuf, q); sycl::free(wbuf, q); sycl::free(d_out, q);
            return 0;
        }
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 3;
    }
}
