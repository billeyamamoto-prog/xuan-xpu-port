// smoke_audio_encode_p31.cpp — Phase 31 (item 108): GPU parity/timing smoke for
// the xpu-audio-vae-encode lineage driver (real MiniMax-H3 audio VAE DAC
// encoder weights, real ckpt).
//
// One process, one in-order queue, one staged encoder. Modes:
//   probe <ckpt>                     host-only probe (no GPU)
//   run <ckpt> <samples> [fast] [seed]  → encode_lineage f32 (scalar kernels) and,
//                                       if "fast": use_vae_fastpath=true; prints
//                                       relL2 fast-vs-base, finite, absmax, ms.
// Output: prints JSON-ish lines; optional --out <bin> dumps latents (f32) for
// gold comparison (p31_compare_audio.py).
#include "xpu_audio_vae_encode_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xpu_audio_vae_encode;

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
static void metrics(const std::vector<float>& a, const std::vector<float>& b, double& relL2,
                    float& maxabs, bool& finite, float& amax, bool& nonzero) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f, am = 0.0f;
    finite = true;
    nonzero = false;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) finite = false;
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        mx = std::fmax(mx, static_cast<float>(std::fabs(d)));
        am = std::fmax(am, std::fabs(a[i]));
        if (a[i] != 0.0f) nonzero = true;
    }
    relL2 = den > 0 ? std::sqrt(num / den) : 0.0;
    maxabs = mx;
    amax = am;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <ckpt> <samples> [fast] [seed] [dump.bin]\n", argv[0]);
        return 2;
    }
    const char* ckpt = argv[1];
    const int32_t samples = std::atoi(argv[2]);
    bool fast = false;
    uint32_t seed = 1u;
    const char* dump = nullptr;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "fast") fast = true;
        else if (a.rfind("--out=", 0) == 0) dump = argv[i] + 6;
        else seed = static_cast<uint32_t>(std::atoi(argv[i]));
    }
    std::string err;
    try {
        AudioVaeEncoderXpu enc;
        const double t0 = now_s();
        if (!enc.probe_lineage(ckpt, &err)) {
            std::fprintf(stderr, "probe_lineage failed: %s\n", err.c_str());
            return 3;
        }
        const AudioEncLayout& L = enc.layout();
        std::printf("probe_lineage %.2fs: blocks=%d d_model=%d latent_dim=%d C_lat=%d hop=%d nq=%d cs=%d cd=%d weight_bytes=%zu\n",
                    now_s() - t0, L.num_blocks, L.d_model_init, L.latent_dim, L.latent_channels,
                    L.hop_length, L.num_quantizers, L.codebook_size, L.codebook_dim,
                    enc.required_weight_bytes());
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const size_t wb = enc.required_weight_bytes() + 4096;
        void* dbuf = sycl::malloc_device(wb, q);
        if (!dbuf) { std::fprintf(stderr, "malloc_device weights failed\n"); return 4; }
        const double t1 = now_s();
        if (!enc.stage_lineage(q, dbuf, wb, &err)) {
            std::fprintf(stderr, "stage_lineage failed: %s\n", err.c_str());
            return 5;
        }
        q.wait();
        const double t_stage = now_s() - t1;

        const int32_t B = 1, S = 2;
        const size_t n_in = static_cast<size_t>(B) * S * samples;
        std::vector<float> hw = synth(n_in, seed, 1.0f);
        float* d_in = sycl::malloc_device<float>(n_in, q);
        q.memcpy(d_in, hw.data(), n_in * sizeof(float)).wait();
        const int32_t T_lat = (samples + L.hop_length - 1) / L.hop_length;
        const size_t n_out = static_cast<size_t>(B) * S * L.latent_channels * T_lat;
        float* d_out = sycl::malloc_device<float>(n_out, q);
        const AudioVaeEncodeWorkspaceBounds bounds = enc.encode_lineage_workspace_bounds(B, S, samples);
        void* ws = sycl::malloc_device(bounds.total_bytes, q);
        std::printf("plan: T_lat=%d out_numel=%zu ws_bytes=%zu (act=%zu + slack + weights=%zu)\n",
                    T_lat, n_out, bounds.total_bytes, bounds.activation_bytes, bounds.weights_bytes);

        // f32 scalar baseline first (fast path explicitly OFF for this A/B)
        AudioVaeEncoderXpu* pe = &enc;
        pe->set_use_vae_fastpath(false);
        const double t2 = now_s();
        if (!pe->encode_lineage(d_in, d_out, nullptr, B, S, samples, ws, bounds.total_bytes, &err)) {
            std::fprintf(stderr, "encode_lineage (base) failed: %s\n", err.c_str());
            return 6;
        }
        q.wait();
        const double t_base = now_s() - t2;
        std::vector<float> base(n_out);
        q.memcpy(base.data(), d_out, n_out * sizeof(float)).wait();

        std::vector<float> fastv = base;
        double t_fast = 0.0;
        if (fast) {
            pe->set_use_vae_fastpath(true);
            const double t3 = now_s();
            if (!pe->encode_lineage(d_in, d_out, nullptr, B, S, samples, ws, bounds.total_bytes, &err)) {
                std::fprintf(stderr, "encode_lineage (fast) failed: %s\n", err.c_str());
                return 7;
            }
            q.wait();
            t_fast = now_s() - t3;
            q.memcpy(fastv.data(), d_out, n_out * sizeof(float)).wait();
        }
        double rel = 0; float mx = 0, amax = 0; bool fin = true, nz = true;
        if (fast) metrics(fastv, base, rel, mx, fin, amax, nz);
        else metrics(base, base, rel, mx, fin, amax, nz);
        std::printf("RESULT samples=%d T_lat=%d base_ms=%.1f fast_ms=%.1f relL2_vs_base=%.3e maxabs=%.3e finite=%s nonzero=%s absmax=%.4f stage_s=%.2f\n",
                    samples, T_lat, t_base * 1e3, t_fast * 1e3, rel, mx, fin ? "yes" : "NO",
                    nz ? "yes" : "NO", amax, t_stage);
        if (dump) {
            FILE* f = std::fopen(dump, "wb");
            std::fprintf(f, "%d %d %d %d\n", B, S, L.latent_channels, T_lat);
            std::fwrite((fast ? fastv : base).data(), sizeof(float), n_out, f);
            std::fclose(f);
        }
        sycl::free(d_in, q); sycl::free(d_out, q); sycl::free(ws, q); sycl::free(dbuf, q);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 8;
    }
}
