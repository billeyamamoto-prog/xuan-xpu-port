// smoke_vd_fastpath.cpp — Phase 28 (item 102) small-shape synthetic GPU smoke:
// run the video VAE decoder on a synthetic checkpoint twice — f32 baseline
// (use_vae_fastpath=false) and BF16 fast path (use_vae_fastpath=true) — and
// compare outputs (relL2, maxabs, finite).  One process, one in-order queue.
//
// Usage: smoke_vd_fastpath <ckpt.safetensors> <t> <h> <w>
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

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s ckpt t h w\n", argv[0]); return 2; }
    const char* ckpt = argv[1];
    const int t = std::atoi(argv[2]), h = std::atoi(argv[3]), w = std::atoi(argv[4]);
    std::string err;
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};

        // --- random synthetic latents [1,24,t,h,w] (device) ---
        const int32_t Z = 24;
        const size_t nz = static_cast<size_t>(Z) * t * h * w;
        std::vector<float> hz(nz);
        for (size_t i = 0; i < nz; ++i) hz[i] = std::sin(0.007f * static_cast<float>(i)) * 0.5f;
        float* d_z = sycl::malloc_device<float>(nz, q);
        q.memcpy(d_z, hz.data(), nz * sizeof(float));

        auto run = [&](bool fastpath, std::vector<float>& out, double& t_dec,
                       size_t& ws_used) -> bool {
            VideoVaeDecoderXpu vd;
            if (!vd.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return false; }
            vd.set_use_vae_fastpath(fastpath);
            const VideoVaeDecoderConfig& c = vd.config();
            const int32_t frames = t * c.vae_ratio_t;
            const size_t n_out = static_cast<size_t>(3) * frames *
                                 (h * c.patch_size) * (w * c.patch_size);
            const size_t ws = vd.plan_workspace_bytes_tile(1, t, h, w);
            ws_used = ws;
            void* dbuf = sycl::malloc_device(vd.weight_bytes() + 1024, q);
            if (!vd.stage(q, dbuf, vd.weight_bytes() + 1024, &err)) {
                std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return false;
            }
            void* wbuf = sycl::malloc_device(ws, q);
            float* d_out = sycl::malloc_device<float>(n_out, q);
            const double t0 = now_s();
            const bool ok = vd.decode_tile_raw(d_z, d_out, t, h, w, wbuf, ws, &err);
            const double t1 = now_s();
            if (!ok) { std::fprintf(stderr, "decode_tile_raw failed: %s\n", err.c_str()); return false; }
            q.wait();
            t_dec = t1 - t0;
            out.resize(n_out);
            q.memcpy(out.data(), d_out, n_out * sizeof(float)).wait();
            sycl::free(d_out, q); sycl::free(wbuf, q); sycl::free(dbuf, q);
            return true;
        };

        std::vector<float> o_base, o_fast;
        double t_base = 0, t_fast = 0;
        size_t ws_base = 0, ws_fast = 0;
        if (!run(false, o_base, t_base, ws_base)) return 4;
        if (!run(true, o_fast, t_fast, ws_fast)) return 5;
        sycl::free(d_z, q);

        // relL2 / maxabs / finite
        double num = 0, den = 0, maxabs = 0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < o_base.size(); ++i) {
            const float a = o_base[i], b = o_fast[i];
            if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
            const double d = static_cast<double>(b) - static_cast<double>(a);
            num += d * d; den += static_cast<double>(a) * static_cast<double>(a);
            maxabs = std::fmax(maxabs, std::fabs(d));
        }
        const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        std::printf("RESULT t=%d h=%d w=%d n=%zu base_ms=%.1f fast_ms=%.1f "
                    "relL2=%.6e maxabs=%.3e nonfinite=%zu ws_base=%zu ws_fast=%zu %s\n",
                    t, h, w, o_base.size(), t_base * 1e3, t_fast * 1e3,
                    relL2, maxabs, nonfinite, ws_base, ws_fast,
                    (nonfinite == 0 && relL2 < 5e-2) ? "PASS" : "FAIL");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 3;
    }
}
