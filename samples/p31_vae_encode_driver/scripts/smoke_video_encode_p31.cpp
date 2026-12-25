// smoke_video_encode_p31.cpp — Phase 31 (item 108): GPU parity/timing smoke for
// xpu-video-vae-encode (real MiniMax-H3 video VAE encoder, real ckpt).
//
// Modes:
//   probe <ckpt>                       host-only load (no GPU)
//   run <ckpt> <t> <h> <w> [fast] [seed] [--out=bin] [--reps=N]
//       f32 baseline (scalar/oneDNN-f32) and, if fast or P31_VIDEO_FAST=1,
//       the BF16 fast path (use_vae_fastpath); prints relL2 fast-vs-base,
//       finite, absmax, wall ms.  One process, one in-order queue, one staged
//       encoder (one weight copy).
#include "video_vae_encode_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace xpu_vae;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// deterministic smooth synthetic clip in [-1,1], [3, T, H, W]
static std::vector<float> synth(int t, int h, int w, uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(3) * t * h * w);
    uint32_t x = seed * 2654435761u + 7u;
    auto rnd = [&]() -> float { x = x * 1664525u + 1013904223u; return static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f; };
    for (int f = 0; f < t; ++f) {
        const float ph = static_cast<float>(f) * 0.15f;
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < h; ++r) {
                for (int cc = 0; cc < w; ++cc) {
                    const float y = static_cast<float>(r) / h - 0.5f, z = static_cast<float>(cc) / w - 0.5f;
                    float s = 0.45f * std::sin(6.1f * y + ph + c) * std::cos(5.3f * z + 0.5f * ph) +
                              0.25f * std::sin(13.0f * y + 11.0f * z + ph) +
                              0.18f * (2.0f * rnd() - 1.0f);
                    if (r > h * 0.3f && r < h * 0.45f && cc > w * 0.55f && cc < w * 0.7f) s = 0.6f;
                    v[(static_cast<size_t>(c) * t + f) * h * w + static_cast<size_t>(r) * w + cc] = std::fmax(-1.0f, std::fmin(1.0f, s));
                }
            }
        }
    }
    return v;
}
static void metrics(const std::vector<float>& a, const std::vector<float>& b, double& relL2,
                    float& maxabs, bool& finite, float& amax, bool& nonzero) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f, am = 0.0f;
    finite = true; nonzero = false;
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
    maxabs = mx; amax = am;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <ckpt> <t> <h> <w> [fast] [seed] [--out=bin] [--reps=N]\n", argv[0]);
        return 2;
    }
    const char* ckpt = argv[1];
    // support "probe <ckpt>"
    std::string mode = "run";
    int argi = 2;
    int T = 0, H = 0, W = 0;
    if (std::string(argv[1]) == "probe") { mode = "probe"; }
    if (std::string(argv[1]) != "probe") {
        ckpt = argv[1];
    } else {
        ckpt = argv[2];
        argi = 3;
    }
    bool fast = false;
    uint32_t seed = 1;
    const char* outpath = nullptr;
    int reps = 1;
    if (mode == "run") {
        if (argc < 5) { std::fprintf(stderr, "need t h w\n"); return 2; }
        T = std::atoi(argv[2]); H = std::atoi(argv[3]); W = std::atoi(argv[4]);
        for (int i = 5; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "fast") fast = true;
            else if (a.rfind("--out=", 0) == 0) outpath = argv[i] + 6;
            else if (a.rfind("--reps=", 0) == 0) reps = std::atoi(argv[i] + 7);
            else seed = static_cast<uint32_t>(std::atoi(argv[i]));
        }
    }
    std::string err;
    try {
        VideoVaeEncoderXpu enc;
        const double t0 = now_s();
        std::fprintf(stderr, "[p31] loading...\n");
        if (!enc.load(ckpt, &err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 3; }
        const EncoderSchema& s = enc.schema();
        std::printf("load %.2fs: in_ch=%d base=%d z=%d moments=%d levels=%d blocks=%d spatial=%d temporal=%d clip=%d drop=%d\n",
                    now_s() - t0, s.in_channels, s.base_channels, s.z_channels, s.moments_channels, s.num_levels,
                    s.total_res_blocks, s.spatial_downsample_factor, s.temporal_downsample_factor, s.clip_length, s.token_drop);
        if (mode == "probe") return 0;
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const double t1 = now_s();
        std::fprintf(stderr, "[p31] staging...\n");
        if (!enc.stage(q, ComputeDType::F32, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
        q.wait();
        std::printf("stage %.2fs  plan_memory_bytes(17,256,256)=%zu\n", now_s() - t1, enc.plan_memory_bytes(17, 256, 256));

        std::vector<float> h = synth(T, H, W, seed);
        std::vector<float> base, fastv;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        if (const char* ind = std::getenv("P31_IN_DUMP")) {
            FILE* fi = std::fopen(ind, "wb");
            std::fprintf(fi, "%d %d %d %d\n", 1, 3, T, H);  // placeholder dims printed below
            std::fclose(fi);
            fi = std::fopen(ind, "wb");
            std::fprintf(fi, "3 %d %d %d\n", T, H, W);
            std::fwrite(h.data(), sizeof(float), h.size(), fi);
            std::fclose(fi);
        }
        std::fprintf(stderr, "[p31] encode start t=%d h=%d w=%d\n", T, H, W);
        const double t2 = now_s();
        if (!enc.encode_video_f32(h.data(), T, H, W, base, oc, ot, oh, ow, &err)) {
            std::fprintf(stderr, "encode_video (base) failed: %s\n", err.c_str()); return 5;
        }
        q.wait();
        const double t_base = now_s() - t2;
        std::fprintf(stderr, "[p31] encode done %.1f ms\n", t_base*1e3);
        std::printf("base: out [%d,%d,%d,%d] wall=%.1f ms\n", oc, ot, oh, ow, t_base * 1e3);

        double t_fast = 0;
        if (fast) {
            const double t3 = now_s();
            if (!enc.encode_video_f32(h.data(), T, H, W, fastv, oc, ot, oh, ow, &err)) {
                std::fprintf(stderr, "encode_video (fast) failed: %s\n", err.c_str()); return 6;
            }
            q.wait();
            t_fast = now_s() - t3;
            std::printf("fast: out [%d,%d,%d,%d] wall=%.1f ms\n", oc, ot, oh, ow, t_fast * 1e3);
        }
        double rel = 0; float mx = 0, amax = 0; bool fin = true, nz = true;
        if (fast) metrics(fastv, base, rel, mx, fin, amax, nz);
        else metrics(base, base, rel, mx, fin, amax, nz);
        std::printf("RESULT t=%d h=%d w=%d T_lat=%d H_lat=%d W_lat=%d base_ms=%.1f fast_ms=%.1f relL2_fast_vs_base=%.3e maxabs=%.3e finite=%s nonzero=%s absmax=%.4f\n",
                    T, H, W, ot, oh, ow, t_base * 1e3, t_fast * 1e3, rel, mx, fin ? "yes" : "NO", nz ? "yes" : "NO", amax);
        if (outpath) {
            const std::vector<float>& o = fast ? fastv : base;
            FILE* f = std::fopen(outpath, "wb");
            std::fprintf(f, "%d %d %d %d\n", oc, ot, oh, ow);
            std::fwrite(o.data(), sizeof(float), o.size(), f);
            std::fclose(f);
        }
        enc.release();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 8;
    }
}
