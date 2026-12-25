// p14_driver.cpp — xuan-xpu-port phase 14 driver for the XPU video VAE encoder prototype.
// Apache-2.0. Usage:
//   p14_driver encode --ckpt C --in pixels.bin --t T --h H --w W --out out.bin [--mode video|direct|moments]
//   p14_driver layers --ckpt C --in pixels.bin --t T --h H --w W --out out.bin   (per-stage dump in raw moments)
//   p14_driver plan --ckpt C
// Inputs: raw float32 [3,T,H,W] in [-1,1] (video mode) or normalized [3,T,H,W] (direct).
// Outputs: raw float32 with a small text header line "<c> <t> <h> <w>\n" then data.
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

static bool read_f32(const std::string& p, float* dst, size_t n) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); return false; }
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) { std::fprintf(stderr, "short read %s\n", p.c_str()); return false; }
    return true;
}
static bool read_f32_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    return true;
}

int main(int argc, char** argv) {
    std::string cmd = argv[1];
    std::string ckpt, in, out;
    int T = 0, H = 0, W = 0;
    std::string mode = "video";
    bool tiling = true;
    double t0, t1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt") ckpt = argv[++i];
        else if (a == "--in") in = argv[++i];
        else if (a == "--out") out = argv[++i];
        else if (a == "--t") T = atoi(argv[++i]);
        else if (a == "--h") H = atoi(argv[++i]);
        else if (a == "--w") W = atoi(argv[++i]);
        else if (a == "--mode") mode = argv[++i];
        else if (a == "--no-tiling") tiling = false;
    }
    auto tstart = std::chrono::steady_clock::now();
    VideoVaeEncoderXpu enc;
    std::string err;
    if (!enc.load(ckpt, &err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }
    auto tload = std::chrono::steady_clock::now();

    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    if (!enc.stage(q, ComputeDType::F32, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 3; }
    q.wait();
    auto tstage = std::chrono::steady_clock::now();

    const EncoderSchema& s = enc.schema();
    std::printf("schema: in_ch=%d base=%d moments=%d z=%d levels=%d blocks=%d down=%d ratio=%d/%d\n",
                s.in_channels, s.base_channels, s.moments_channels, s.z_channels, s.num_levels,
                s.total_res_blocks, s.num_downsamples, s.spatial_ratio, s.temporal_ratio);
    std::printf("load %.2fs  stage %.2fs  weights_device_bytes=%zu  plan_memory_bytes(17,256,256)=%zu  dev_in_use=%zu\n",
                std::chrono::duration<double>(tload - tstart).count(),
                std::chrono::duration<double>(tstage - tload).count(),
                enc.device_weights_bytes(), enc.plan_memory_bytes(17, 256, 256), enc.device_bytes_in_use());
    if (cmd == "plan") { enc.release(); return 0; }

    const size_t n_in = (size_t)3 * T * H * W;
    std::vector<float> input(n_in);
    if (!read_f32(in, input.data(), n_in)) return 4;
    std::vector<float> outp;
    int32_t oc = 0, ot = 0, oh = 0, ow = 0;
    if (mode == "direct_moments") {
        if (!enc.encode_fcn3d_direct_f32(input.data(), T, H, W, false, tiling, false, outp, oc, ot, oh, ow, &err)) {
            std::fprintf(stderr, "direct failed: %s\n", err.c_str()); return 5; }
    } else if (mode == "direct") {
        if (!enc.encode_fcn3d_direct_f32(input.data(), T, H, W, true, tiling, true, outp, oc, ot, oh, ow, &err)) {
            std::fprintf(stderr, "direct failed: %s\n", err.c_str()); return 5; }
    } else if (mode == "moments") {
        // raw moments of the normalized clip, chunked exactly like encode_video but without drop/norm:
        // here we only call encode_video_f32 for the canonical path; moments mode uses direct with norm
        if (!enc.encode_fcn3d_direct_f32(input.data(), T, H, W, true, tiling, false, outp, oc, ot, oh, ow, &err)) {
            std::fprintf(stderr, "moments failed: %s\n", err.c_str()); return 5; }
    } else {
        if (!enc.encode_video_f32(input.data(), T, H, W, outp, oc, ot, oh, ow, &err)) {
            std::fprintf(stderr, "encode_video failed: %s\n", err.c_str()); return 5; }
    }
    auto tenc = std::chrono::steady_clock::now();
    std::printf("encode %.3fs  out [%d,%d,%d,%d]\n", std::chrono::duration<double>(tenc - tstage).count(), oc, ot, oh, ow);
    std::ofstream f(out, std::ios::binary);
    char hdr[128]; int hn = std::snprintf(hdr, sizeof(hdr), "%d %d %d %d\n", oc, ot, oh, ow);
    f.write(hdr, hn);
    f.write(reinterpret_cast<const char*>(outp.data()), (std::streamsize)outp.size() * sizeof(float));
    std::fflush(stdout);
    enc.release();
    return 0;
}
