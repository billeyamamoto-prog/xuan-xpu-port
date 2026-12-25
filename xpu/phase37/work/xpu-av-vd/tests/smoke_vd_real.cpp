// smoke_vd_real.cpp — Phase 28 (item 102) real-weights small-tile decode:
//   probe the public ComfyUI MiniMax-H3 video VAE fp16 checkpoint (read-only,
//   ~9.69GB f32 after upcast), stage once, decode ONE small tile twice
//   (f32 baseline vs BF16 fast path), compare relL2/maxabs/finite and time.
// Single process, single in-order queue, one decoder at a time (VRAM < 24GiB).
//
// Usage: smoke_vd_real <ckpt.safetensors> <t> <h> <w> <mode:both|base|fast>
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
    if (argc < 6) { std::fprintf(stderr, "usage: %s ckpt t h w mode\n", argv[0]); return 2; }
    const char* ckpt = argv[1];
    const int t = std::atoi(argv[2]), h = std::atoi(argv[3]), w = std::atoi(argv[4]);
    const std::string mode = argv[5];
    std::string err;
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        VideoVaeDecoderXpu vd;
        const double t0 = now_s();
        if (!vd.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 2; }
        const double t_probe = now_s() - t0;
        const VideoVaeDecoderConfig& c = vd.config();
        std::printf("probe %.2fs dim=%d layers=%d F=%d heads=%d z=%d\n",
                    t_probe, c.decoder_dim, c.decoder_layers, c.decoder_ffn_inner,
                    c.decoder_heads, c.z_channels);
        const int32_t Z = c.z_channels;
        const size_t nz = static_cast<size_t>(Z) * t * h * w;
        std::vector<float> hz(nz);
        for (size_t i = 0; i < nz; ++i) hz[i] = std::sin(0.007f * static_cast<float>(i)) * 0.5f;
        float* d_z = sycl::malloc_device<float>(nz, q);
        q.memcpy(d_z, hz.data(), nz * sizeof(float)).wait();

        const size_t n_out = static_cast<size_t>(3) * (t * c.vae_ratio_t) *
                             (h * c.patch_size) * (w * c.patch_size);
        const size_t ws = vd.plan_workspace_bytes_tile(1, t, h, w);
        const size_t wbytes = vd.weight_bytes();
        std::printf("plan: weight_bytes=%zu ws_tile=%zu out_elems=%zu\n", wbytes, ws, n_out);
        void* dbuf = sycl::malloc_device(wbytes + 1024, q);
        if (!dbuf) { std::fprintf(stderr, "malloc_device weights failed\n"); return 3; }
        const double ts0 = now_s();
        if (!vd.stage(q, dbuf, wbytes + 1024, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
        const double t_stage = now_s() - ts0;
        void* wbuf = sycl::malloc_device(ws, q);
        float* d_out = sycl::malloc_device<float>(n_out, q);
        float* d_base = nullptr;
        const bool do_base = (mode == "both" || mode == "base");
        const bool do_fast = (mode == "both" || mode == "fast");
        if (do_base) d_base = sycl::malloc_device<float>(n_out, q);

        std::vector<float> o_base(n_out), o_fast(n_out);
        double t_base = 0, t_fast = 0;
        if (do_base) {
            vd.set_use_vae_fastpath(false);
            const double a = now_s();
            if (!vd.decode_tile_raw(d_z, d_base, t, h, w, wbuf, ws, &err)) {
                std::fprintf(stderr, "decode base failed: %s\n", err.c_str()); return 5; }
            q.wait();
            t_base = now_s() - a;
            q.memcpy(o_base.data(), d_base, n_out * sizeof(float)).wait();
        }
        if (do_fast) {
            vd.set_use_vae_fastpath(true);
            const double a = now_s();
            if (!vd.decode_tile_raw(d_z, d_out, t, h, w, wbuf, ws, &err)) {
                std::fprintf(stderr, "decode fast failed: %s\n", err.c_str()); return 6; }
            q.wait();
            t_fast = now_s() - a;
            q.memcpy(o_fast.data(), d_out, n_out * sizeof(float)).wait();
        }
        const std::vector<float>& ref = do_base ? o_base : o_fast;
        const std::vector<float>& tgt = do_fast ? o_fast : o_base;
        double num = 0, den = 0, maxabs = 0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < n_out; ++i) {
            const float a = ref[i], b = tgt[i];
            if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
            const double d = static_cast<double>(b) - static_cast<double>(a);
            num += d * d; den += static_cast<double>(a) * static_cast<double>(a);
            maxabs = std::fmax(maxabs, std::fabs(d));
        }
        const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        std::printf("RESULT t=%d h=%d w=%d mode=%s probe_s=%.2f stage_s=%.2f base_ms=%.0f fast_ms=%.0f "
                    "relL2=%.6e maxabs=%.3e nonfinite=%zu %s\n",
                    t, h, w, mode.c_str(), t_probe, t_stage, t_base * 1e3, t_fast * 1e3,
                    relL2, maxabs, nonfinite,
                    (nonfinite == 0 && relL2 < 5e-2) ? "PASS" : "FAIL");
        sycl::free(d_z, q); sycl::free(dbuf, q); sycl::free(wbuf, q); sycl::free(d_out, q);
        if (d_base) sycl::free(d_base, q);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 3;
    }
}
