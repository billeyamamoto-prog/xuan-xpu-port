// smoke_vd_full.cpp — Phase 28: full decode timing (decode() tiled path) on the
// real checkpoint at 512x768 39f (t_lat=12).  Measures f32 baseline vs fast path.
// Usage: smoke_vd_full <ckpt> <t_lat> <h_lat> <w_lat> <mode:base|fast|both>
#include "xpu_av_vd_xpu.hpp"
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace xpu_av_vd;
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char** argv) {
    const char* ckpt = argv[1];
    const int t = atoi(argv[2]), h = atoi(argv[3]), w = atoi(argv[4]);
    const std::string mode = argv[5];
    std::string err;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    VideoVaeDecoderXpu vd;
    const double t0 = now_s();
    if (!vd.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 2; }
    const double t_probe = now_s() - t0;
    const VideoVaeDecoderConfig& c = vd.config();
    const int32_t frames = vd.decode_output_frames(t);
    const size_t n_out = (size_t)3 * frames * (h * 16) * (w * 16);
    const size_t ws = vd.plan_workspace_bytes(t, h, w);
    std::printf("probe %.2fs frames=%d ws=%zu weight_bytes=%zu\n", t_probe, frames, ws, vd.weight_bytes());
    void* dbuf = sycl::malloc_device(vd.weight_bytes() + 1024, q);
    const double ts = now_s();
    if (!vd.stage(q, dbuf, vd.weight_bytes() + 1024, &err)) { std::fprintf(stderr, "stage: %s\n", err.c_str()); return 3; }
    const double t_stage = now_s() - ts;
    const size_t nz = (size_t)c.z_channels * t * h * w;
    std::vector<float> hz(nz);
    for (size_t i = 0; i < nz; ++i) hz[i] = std::sin(0.007f * (float)i) * 0.5f;
    float* d_z = sycl::malloc_device<float>(nz, q);
    q.memcpy(d_z, hz.data(), nz * sizeof(float)).wait();
    void* wbuf = sycl::malloc_device(ws, q);
    float* d_out = sycl::malloc_device<float>(n_out, q);
    auto run = [&](bool fp) -> double {
        vd.set_use_vae_fastpath(fp);
        const double a = now_s();
        const bool ok = vd.decode(d_z, d_out, t, h, w, wbuf, ws, &err);
        const double e = now_s() - a;
        if (!ok) { std::fprintf(stderr, "decode failed: %s\n", err.c_str()); return -1; }
        q.wait();
        return e;
    };
    double tb = 0, tf = 0;
    if (mode == "base" || mode == "both") tb = run(false);
    if (mode == "fast" || mode == "both") tf = run(true);
    // finite check on the last output
    std::vector<float> ho(n_out);
    q.memcpy(ho.data(), d_out, n_out * sizeof(float)).wait();
    size_t nonfinite = 0; double mn = 1e30, mx = -1e30;
    for (float v : ho) { if (!std::isfinite(v)) ++nonfinite; mn = std::fmin(mn, v); mx = std::fmax(mx, v); }
    std::printf("RESULT t_lat=%d h=%d w=%d frames=%d mode=%s probe_s=%.2f stage_s=%.2f base_s=%.2f fast_s=%.2f nonfinite=%zu min=%.4f max=%.4f %s\n",
                t, h, w, frames, mode.c_str(), t_probe, t_stage, tb, tf, nonfinite, mn, mx,
                nonfinite == 0 ? "PASS" : "FAIL");
    return 0;
}
