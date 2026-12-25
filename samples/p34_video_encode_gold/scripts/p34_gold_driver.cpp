// p34_gold_driver.cpp — Phase 34 (item 112): gated GPU gold-parity driver.
// Feeds the SAME synthetic clip x that p14_gold.py encoded (saved in the gold npz
// as `x` [1,3,T,H,W] in [-1,1]) to the XPU encoder (encode_video_f32 semantics:
// chunking, token_drop, spatial tiling, latent mean/std normalization).
// Writes raw f32 with text header "<c> <t> <h> <w>\n" (same as p14_compare.py).
//
// Usage:
//   p34_gold_driver <ckpt> <in.f32 [3,T,H,W] raw float32 neg1_1> <t> <h> <w> <out.bin>
//                   [--reps=N] [--mode=video|moments] [--no-tiling]
//   --mode=video  : encode_video_f32 -> [24, kept_t, H/16, W/16] normalized latent
//   --mode=moments: encode_fcn3d_direct_f32(input_is_neg1_1=true, tiling,
//                   apply_latent_norm=false) -> raw 48ch moments of the whole clip
//                   (only valid for T<=17 single-chunk clips; used for the raw moments
//                   comparison of the gold raw_moments).
// One process / one in-order queue / one staged encoder / one weights copy.
#include "video_vae_encode_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace xpu_vae;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool read_n(const std::string& p, float* dst, size_t n, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot open " + p; return false; }
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) { err = "short read " + p; return false; }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <ckpt> <in.f32> <t> <h> <w> <out.bin> [--reps=N] [--mode=video|moments] [--no-tiling]\n", argv[0]);
        return 2;
    }
    const char* ckpt = argv[1];
    const std::string inpath = argv[2];
    const int T = std::atoi(argv[3]), H = std::atoi(argv[4]), W = std::atoi(argv[5]);
    const std::string outpath = argv[6];
    int reps = 1;
    std::string mode = "video";
    bool tiling = true;
    for (int i = 7; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--reps=", 0) == 0) reps = std::atoi(a.c_str() + 7);
        else if (a.rfind("--mode=", 0) == 0) mode = a.substr(7);
        else if (a == "--no-tiling") tiling = false;
    }
    const size_t n_in = static_cast<size_t>(3) * T * H * W;
    std::vector<float> input(n_in);
    std::string err;
    if (!read_n(inpath, input.data(), n_in, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 4; }
    std::string e2;
    VideoVaeEncoderXpu enc;
    const double t0 = now_s();
    if (!enc.load(ckpt, &e2)) { std::fprintf(stderr, "load failed: %s\n", e2.c_str()); return 3; }
    const EncoderSchema& s = enc.schema();
    std::printf("load %.2fs: in_ch=%d base=%d z=%d moments=%d levels=%d blocks=%d spatial=%d temporal=%d clip=%d drop=%d\n",
                now_s() - t0, s.in_channels, s.base_channels, s.z_channels, s.moments_channels, s.num_levels,
                s.total_res_blocks, s.spatial_downsample_factor, s.temporal_downsample_factor, s.clip_length, s.token_drop);
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const double t1 = now_s();
        if (!enc.stage(q, ComputeDType::F32, &e2)) { std::fprintf(stderr, "stage failed: %s\n", e2.c_str()); return 4; }
        q.wait();
        std::printf("stage %.2fs  plan_memory_bytes(17,256,256)=%zu\n", now_s() - t1, enc.plan_memory_bytes(17, 256, 256));
        std::vector<std::vector<float>> outs;
        std::vector<double> ms;
        int32_t oc = 0, ot = 0, oh = 0, ow = 0;
        for (int r = 0; r < reps; ++r) {
            std::vector<float> o;
            const double t2 = now_s();
            bool ok;
            if (mode == "moments") {
                ok = enc.encode_fcn3d_direct_f32(input.data(), T, H, W, /*neg1_1*/ true, tiling,
                                                 /*latent_norm*/ false, o, oc, ot, oh, ow, &e2);
            } else {
                ok = enc.encode_video_f32(input.data(), T, H, W, o, oc, ot, oh, ow, &e2);
            }
            if (!ok) { std::fprintf(stderr, "encode failed: %s\n", e2.c_str()); return 5; }
            q.wait();
            ms.push_back((now_s() - t2) * 1e3);
            std::printf("rep %d: out [%d,%d,%d,%d] wall=%.1f ms\n", r, oc, ot, oh, ow, ms.back());
            outs.push_back(std::move(o));
        }
        auto rel2 = [](const std::vector<float>& a, const std::vector<float>& b, float& mx, bool& fin) {
            double num = 0, den = 0; mx = 0; fin = true;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) fin = false;
                const double d = (double)a[i] - (double)b[i];
                num += d * d; den += (double)b[i] * (double)b[i];
                mx = std::fmax(mx, (float)std::fabs(d));
            }
            return den > 0 ? std::sqrt(num / den) : 0.0;
        };
        const std::vector<float> z(outs[0].size(), 0.0f);
        for (int r = 0; r < reps; ++r) {
            float mx = 0; bool fin = true;
            double rl = rel2(outs[r], outs[0], mx, fin);
            float am = 0; bool nz = false;
            for (float v : outs[r]) { am = std::fmax(am, std::fabs(v)); if (v != 0.0f) nz = true; }
            std::printf("rep %d: absmax=%.6f finite=%s nonzero=%s relL2_vs_rep0=%.6e maxabs_vs_rep0=%.6e\n",
                        r, am, fin ? "yes" : "NO", nz ? "yes" : "NO", rl, mx);
        }
        float dummy_mx; bool dummy_fin;
        rel2(outs[0], z, dummy_mx, dummy_fin);
        std::printf("RESULT t=%d h=%d w=%d mode=%s out_c=%d out_t=%d out_h=%d out_w=%d reps=%d ms_first=%.1f ms_rep_last=%.1f finite=%s n=%zu\n",
                    T, H, W, mode.c_str(), oc, ot, oh, ow, reps, ms[0], ms.back(), dummy_fin ? "yes" : "NO", outs[0].size());
        FILE* f = std::fopen(outpath.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", outpath.c_str()); return 6; }
        std::fprintf(f, "%d %d %d %d\n", oc, ot, oh, ow);
        std::fwrite(outs[0].data(), sizeof(float), outs[0].size(), f);
        std::fclose(f);
        enc.release();
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 8;
    }
}
