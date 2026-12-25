// p37_vd_gold.cpp — Phase 37 (item 116): gold-parity driver for the video VAE
// decoder (tile_raw / full tiled / finalize) and the audio VAE decoder, with
// explicit --fast/--base modes.  Reads a raw "<dims>\n"+f32 input, writes the raw
// output (same format), prints timing / numeric summary.  One process, one
// in-order queue, one staged decoder (VRAM < 24 GiB).
//
// Usage:
//   p37_vd_gold video <ckpt> tile_raw|tile_final|full <in.bin> <out.bin> <t> <h> <w> <fast:0|1>
//   p37_vd_gold audio <ckpt> <in.bin> <out.bin> <t> <fast:0|1> [--comfy]
//
// Input layouts (same as the Phase 15 driver):
//   video in  : [1, 24, t_lat, h_lat, w_lat] normalized latent
//   audio in  : [1, 32, 2, T] comfy layout (--comfy) or [1, 2, 32, T] xuan layout
// Output:
//   video full: [1, 3, frames, h*16, w*16] finalized [0,1]       (vendor decode)
//   video tile_raw : [1, 3, t*4, h*16, w*16] raw (pre-ImageNet)  (decode_tile_raw)
//   audio     : [1, 2, T*800] clamp(-1,1)
#include "xpu_av_vd_xpu.hpp"

#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace xpu_av_vd;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Shape {
    std::vector<int64_t> dims;
    std::vector<float> data;
    bool read(const std::string& p, std::string* err) {
        std::ifstream f(p, std::ios::binary);
        if (!f) { if (err) *err = "cannot open " + p; return false; }
        std::string line;
        if (!std::getline(f, line)) { if (err) *err = "no header in " + p; return false; }
        dims.clear();
        const char* s = line.c_str();
        char* endp = nullptr;
        while (*s) {
            long long v = std::strtoll(s, &endp, 10);
            if (endp == s) break;
            dims.push_back(v);
            s = endp;
        }
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        data.resize(n);
        f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(n * sizeof(float)));
        if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) { if (err) *err = "short read " + p; return false; }
        return true;
    }
    bool write(const std::string& p) const {
        std::ofstream f(p, std::ios::binary);
        if (!f) return false;
        char hdr[256];
        int n = 0;
        for (size_t i = 0; i < dims.size(); ++i) n += std::snprintf(hdr + n, sizeof(hdr) - n, "%s%lld", i ? " " : "", (long long)dims[i]);
        hdr[n++] = '\n';
        f.write(hdr, n);
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
        return !!f;
    }
};

static float* upload_host(sycl::queue& q, const std::vector<float>& h) {
    const size_t bytes = h.size() * sizeof(float);
    float* pinned = sycl::malloc_host<float>(h.size() ? h.size() : 1, q);
    float* dev = sycl::malloc_device<float>(h.size() ? h.size() : 1, q);
    std::memcpy(pinned, h.data(), bytes);
    q.memcpy(dev, pinned, bytes);
    q.wait();
    sycl::free(pinned, q);
    return dev;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s video|audio ...\n", argv[0]); return 1; }
    const std::string kind = argv[1];
    std::string err;
    try {
        if (kind == "video") {
            // video <ckpt> mode in out t h w fast
            if (argc < 10) { std::fprintf(stderr, "usage: video ckpt tile_raw|tile_final|full in out t h w fast\n"); return 2; }
            const char* ckpt = argv[2];
            const std::string mode = argv[3];
            const std::string inp = argv[4], outp = argv[5];
            const int32_t t = std::atoi(argv[6]), h = std::atoi(argv[7]), w = std::atoi(argv[8]);
            const int fast = std::atoi(argv[9]);
            Shape shp;
            if (!shp.read(inp, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
            sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
            VideoVaeDecoderXpu vd;
            const double tp0 = now_s();
            if (!vd.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 2; }
            const double t_probe = now_s() - tp0;
            const VideoVaeDecoderConfig& c = vd.config();
            vd.set_use_vae_fastpath(fast != 0);
            const int32_t Z = c.z_channels;
            const size_t nz = static_cast<size_t>(Z) * t * h * w;
            if (shp.data.size() != nz) { std::fprintf(stderr, "input size %zu != %zu\n", shp.data.size(), nz); return 3; }
            const size_t wbytes = vd.weight_bytes();
            void* dbuf = sycl::malloc_device(wbytes + 1024, q);
            if (!dbuf) { std::fprintf(stderr, "malloc weights failed\n"); return 3; }
            const double ts0 = now_s();
            if (!vd.stage(q, dbuf, wbytes + 1024, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
            const double t_stage = now_s() - ts0;
            float* d_z = upload_host(q, shp.data);
            Shape o;
            double t_dec = 0;
            size_t ws = 0;
            if (mode == "full") {
                const int32_t frames = vd.decode_output_frames(t);
                const size_t n_out = static_cast<size_t>(3) * frames * (h * c.vae_ratio) * (w * c.vae_ratio);
                ws = vd.plan_workspace_bytes(t, h, w);
                void* wbuf = sycl::malloc_device(ws, q);
                float* d_out = sycl::malloc_device<float>(n_out, q);
                const int repeats = []() { const char* r = std::getenv("P37_REPEAT"); return r ? std::atoi(r) : 1; }();
                for (int rep = 0; rep < repeats; ++rep) {
                    const double a = now_s();
                    if (!vd.decode(d_z, d_out, t, h, w, wbuf, ws, &err)) { std::fprintf(stderr, "decode failed: %s\n", err.c_str()); return 5; }
                    q.wait();
                    t_dec = now_s() - a;
                }
                o.dims = {1, 3, frames, h * c.vae_ratio, w * c.vae_ratio};
                o.data.resize(n_out);
                q.memcpy(o.data.data(), d_out, n_out * sizeof(float)).wait();
                sycl::free(d_out, q); sycl::free(wbuf, q);
            } else {
                const bool finalize = (mode == "tile_final");
                const int32_t frames = t * c.vae_ratio_t;
                const size_t n_out = static_cast<size_t>(3) * frames * (h * c.vae_ratio) * (w * c.vae_ratio);
                ws = vd.plan_workspace_bytes_tile(1, t, h, w);
                void* wbuf = sycl::malloc_device(ws, q);
                float* d_out = sycl::malloc_device<float>(n_out, q);
                const double a = now_s();
                bool ok;
                if (finalize) ok = vd.decode_chunk_final(d_z, d_out, t, h, w, wbuf, ws, &err);
                else ok = vd.decode_tile_raw(d_z, d_out, t, h, w, wbuf, ws, &err);
                if (!ok) { std::fprintf(stderr, "decode tile failed: %s\n", err.c_str()); return 5; }
                q.wait();
                t_dec = now_s() - a;
                o.dims = {1, 3, frames, h * c.vae_ratio, w * c.vae_ratio};
                o.data.resize(n_out);
                q.memcpy(o.data.data(), d_out, n_out * sizeof(float)).wait();
                sycl::free(d_out, q); sycl::free(wbuf, q);
            }
            o.write(outp);
            double mn = 1e30, mx = -1e30;
            size_t nonfinite = 0;
            for (float v : o.data) { if (!std::isfinite(v)) ++nonfinite; mn = std::fmin(mn, v); mx = std::fmax(mx, v); }
            std::printf("RESULT kind=video mode=%s fast=%d probe_s=%.2f stage_s=%.2f decode_s=%.3f ws=%zu "
                        "shape=[1,3,%lld,%lld,%lld] nonfinite=%zu min=%.4f max=%.4f %s\n",
                        mode.c_str(), fast, t_probe, t_stage, t_dec, ws, (long long)o.dims[2], (long long)o.dims[3],
                        (long long)o.dims[4], nonfinite, mn, mx, nonfinite == 0 ? "PASS" : "FAIL");
            sycl::free(d_z, q); sycl::free(dbuf, q);
            return 0;
        }
        if (kind == "audio") {
            // audio <ckpt> <in> <out> <t> <fast> [--comfy]
            if (argc < 7) { std::fprintf(stderr, "usage: audio ckpt in out t fast [--comfy]\n"); return 2; }
            const char* ckpt = argv[2];
            const std::string inp = argv[3], outp = argv[4];
            const int32_t T = std::atoi(argv[5]);
            const int fast = std::atoi(argv[6]);
            bool comfy = false;
            for (int i = 7; i < argc; ++i) if (std::string(argv[i]) == "--comfy") comfy = true;
            Shape shp;
            if (!shp.read(inp, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
            sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
            AudioVaeXpu av;
            const double tp0 = now_s();
            if (!av.probe(ckpt, &err)) { std::fprintf(stderr, "probe failed: %s\n", err.c_str()); return 2; }
            const double t_probe = now_s() - tp0;
            const AudioVaeConfig& c = av.config();
            av.set_use_vae_fastpath(fast != 0);
            const int32_t S = 2;
            const size_t nz = static_cast<size_t>(S) * c.latent_channels * T;
            if (shp.data.size() != nz) { std::fprintf(stderr, "input size %zu != %zu\n", shp.data.size(), nz); return 3; }
            const size_t wbytes = av.weight_bytes();
            const size_t ws = av.plan_workspace_bytes(1, S, T);
            void* dbuf = sycl::malloc_device(wbytes + 1024, q);
            if (!dbuf) { std::fprintf(stderr, "malloc weights failed\n"); return 3; }
            const double ts0 = now_s();
            if (!av.stage(q, dbuf, wbytes + 1024, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
            const double t_stage = now_s() - ts0;
            float* d_z = upload_host(q, shp.data);
            void* wbuf = sycl::malloc_device(ws, q);
            const size_t n_out = static_cast<size_t>(S) * T * c.hop_length;
            float* d_out = sycl::malloc_device<float>(n_out, q);
            const int repeats = []() { const char* r = std::getenv("P37_REPEAT"); return r ? std::atoi(r) : 1; }();
            double t_dec = 0;
            for (int rep = 0; rep < repeats; ++rep) {
                const double a = now_s();
                bool ok;
                if (comfy) ok = av.decode_comfy(d_z, d_out, 1, S, T, wbuf, ws, &err);
                else ok = av.decode(d_z, d_out, 1, S, T, wbuf, ws, &err);
                if (!ok) { std::fprintf(stderr, "decode failed: %s\n", err.c_str()); return 5; }
                q.wait();
                t_dec = now_s() - a;
            }
            Shape o;
            o.dims = {1, S, T * c.hop_length};
            o.data.resize(n_out);
            q.memcpy(o.data.data(), d_out, n_out * sizeof(float)).wait();
            o.write(outp);
            double mn = 1e30, mx = -1e30;
            size_t nonfinite = 0;
            for (float v : o.data) { if (!std::isfinite(v)) ++nonfinite; mn = std::fmin(mn, v); mx = std::fmax(mx, v); }
            std::printf("RESULT kind=audio fast=%d probe_s=%.2f stage_s=%.2f decode_s=%.3f ws=%zu shape=[1,2,%lld] "
                        "nonfinite=%zu min=%.4f max=%.4f %s\n",
                        fast, t_probe, t_stage, t_dec, ws, (long long)o.dims[2], nonfinite, mn, mx,
                        nonfinite == 0 ? "PASS" : "FAIL");
            sycl::free(d_z, q); sycl::free(dbuf, q); sycl::free(wbuf, q); sycl::free(d_out, q);
            return 0;
        }
        std::fprintf(stderr, "unknown kind\n");
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 3;
    }
}
