// smoke_video_encode_p33.cpp — Phase 33 (item 111): gated GPU smoke for the
// xpu-video-vae-encode module AFTER the pad_t and oneDNN-scratchpad fixes.
//
// Modes:
//   <ckpt> <t> <h> <w> [--reps=N] [--out=<bin>] [--raw] [--oracle-input] [--seed=N]
//       --raw : encode_fcn3d_direct_f32(input, input_is_neg1_1=true,
//               apply_latent_norm=false) -> raw 48-channel moments (for the
//               CPU torch oracle --oracle-input comparison; the CPU harness
//               expects the same -2+4*frac((i*7+1)/101) input).
//       default: encode_video_f32 -> [24, kept_t, H/16, W/16] normalized latent.
//       --reps=N: run the same forward N times in this process and print the
//                 per-rep absmax + relL2(rep i vs rep 0) -> determinism check.
//   probe <ckpt>   host-only load (no GPU).
//
// One process, one in-order queue, one staged encoder (one weight copy).
// Always wrapped by run_gated_p33.sh (timeout + pre/post dmesg/xpu-smi/zombie).
#include "video_vae_encode_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace xpu_vae;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// deterministic smooth synthetic clip in [-1,1], [3, T, H, W] (phase 31 driver)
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
// The CPU torch oracle (p32_oracle.py) / CPU harness input:
//   x[i] = -2 + 4 * ((i*7 + 1) % 101) / 101   over the [3,T,H,W] flat buffer.
static std::vector<float> oracle_input(int t, int h, int w) {
    std::vector<float> v(static_cast<size_t>(3) * t * h * w);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = static_cast<float>(-2.0 + 4.0 * (static_cast<double>((i * 7 + 1) % 101) / 101.0));
    return v;
}

struct Metrics {
    double relL2 = 0;
    float maxabs = 0;
    bool finite = true;
    float absmax = 0;
    bool nonzero = false;
    size_t n = 0;
};
static Metrics metrics2(const std::vector<float>& a, const std::vector<float>& b) {
    Metrics m;
    double num = 0.0, den = 0.0;
    const size_t n = std::min(a.size(), b.size());
    m.n = n;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) m.finite = false;
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        m.maxabs = std::fmax(m.maxabs, static_cast<float>(std::fabs(d)));
        m.absmax = std::fmax(m.absmax, std::fabs(a[i]));
        if (a[i] != 0.0f) m.nonzero = true;
    }
    m.relL2 = den > 0 ? std::sqrt(num / den) : 0.0;
    return m;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <ckpt> <t> <h> <w> [--raw] [--raw-unnorm] [--oracle-input] [--reps=N] [--out=<bin>] [--seed=N]\n"
                     "       %s probe <ckpt>\n",
                     argv[0], argv[0]);
        return 2;
    }
    std::string mode = "run";
    const char* ckpt = nullptr;
    int T = 0, H = 0, W = 0, argi = 0;
    if (std::string(argv[1]) == "probe") {
        ckpt = argv[2];
        mode = "probe";
    } else {
        ckpt = argv[1];
        T = std::atoi(argv[2]);
        H = std::atoi(argv[3]);
        W = std::atoi(argv[4]);
        argi = 5;
    }
    bool raw = false, oracle_in = false, raw_unnorm = false;
    uint32_t seed = 1;
    const char* outpath = nullptr;
    int reps = 1;
    for (int i = argi; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--raw") raw = true;
        else if (a == "--raw-unnorm") { raw = true; raw_unnorm = true; }
        else if (a == "--oracle-input") oracle_in = true;
        else if (a.rfind("--out=", 0) == 0) outpath = argv[i] + 6;
        else if (a.rfind("--reps=", 0) == 0) reps = std::atoi(argv[i] + 7);
        else if (a.rfind("--seed=", 0) == 0) seed = static_cast<uint32_t>(std::atoi(argv[i] + 7));
    }
    std::string err;
    try {
        VideoVaeEncoderXpu enc;
        const double t0 = now_s();
        std::fprintf(stderr, "[p33] loading...\n");
        if (!enc.load(ckpt, &err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 3; }
        const EncoderSchema& s = enc.schema();
        std::printf("load %.2fs: in_ch=%d base=%d z=%d moments=%d levels=%d blocks=%d spatial=%d temporal=%d clip=%d drop=%d\n",
                    now_s() - t0, s.in_channels, s.base_channels, s.z_channels, s.moments_channels, s.num_levels,
                    s.total_res_blocks, s.spatial_downsample_factor, s.temporal_downsample_factor, s.clip_length, s.token_drop);
        if (mode == "probe") return 0;
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const double t1 = now_s();
        std::fprintf(stderr, "[p33] staging...\n");
        if (!enc.stage(q, ComputeDType::F32, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
        q.wait();
        std::printf("stage %.2fs  plan_memory_bytes(17,256,256)=%zu\n", now_s() - t1, enc.plan_memory_bytes(17, 256, 256));

        std::vector<float> h = oracle_in ? oracle_input(T, H, W) : synth(T, H, W, seed);
        std::vector<std::vector<float>> outs;
        std::vector<double> ms;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        for (int r = 0; r < reps; ++r) {
            std::vector<float> o;
            const double t2 = now_s();
            std::fprintf(stderr, "[p33] encode start (rep %d) t=%d h=%d w=%d raw=%d unnorm=%d\n", r, T, H, W, raw ? 1 : 0, raw_unnorm ? 1 : 0);
            bool ok;
            if (raw) {
                ok = enc.encode_fcn3d_direct_f32(h.data(), T, H, W, /*input_is_neg1_1=*/!raw_unnorm,
                                                 /*use_spatial_tiling=*/true, /*apply_latent_norm=*/false,
                                                 o, oc, ot, oh, ow, &err);
            } else {
                ok = enc.encode_video_f32(h.data(), T, H, W, o, oc, ot, oh, ow, &err);
            }
            if (!ok) { std::fprintf(stderr, "encode failed: %s\n", err.c_str()); return 5; }
            q.wait();
            ms.push_back((now_s() - t2) * 1e3);
            std::printf("rep %d: out [%d,%d,%d,%d] wall=%.1f ms\n", r, oc, ot, oh, ow, ms.back());
            outs.push_back(std::move(o));
        }
        // Per-rep absmax, finite, and (for rep>0) relL2 vs rep 0 = determinism.
        for (int r = 0; r < reps; ++r) {
            Metrics mv = metrics2(outs[r], outs[0]);
            std::printf("rep %d: absmax=%.6f finite=%s nonzero=%s relL2_vs_rep0=%.6e maxabs_vs_rep0=%.6e\n",
                        r, mv.absmax, mv.finite ? "yes" : "NO", mv.nonzero ? "yes" : "NO", mv.relL2, mv.maxabs);
        }
        const Metrics m0 = metrics2(outs[0], std::vector<float>(outs[0].size(), 0.0f));
        std::printf("RESULT t=%d h=%d w=%d out_c=%d out_t=%d out_h=%d out_w=%d raw=%d unnorm=%d reps=%d ms=%.1f finite=%s nonzero=%s absmax=%.4f n=%zu\n",
                    T, H, W, oc, ot, oh, ow, raw ? 1 : 0, raw_unnorm ? 1 : 0, reps, ms[0], m0.finite ? "yes" : "NO",
                    m0.nonzero ? "yes" : "NO", m0.absmax, outs[0].size());
        if (outpath) {
            FILE* f = std::fopen(outpath, "wb");
            std::fprintf(f, "%d %d %d %d\n", oc, ot, oh, ow);
            std::fwrite(outs[0].data(), sizeof(float), outs[0].size(), f);
            std::fclose(f);
        }
        enc.release();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 8;
    }
}
