// p15_driver.cpp — xuan-xpu-port phase 15 driver for the XPU audio VAE
// (decode / encode) and video VAE decoder (ViT3D) prototypes.
// Apache-2.0.  B70 / oneAPI 2026.2 DPC++ + oneDNN 2026.1.
//
// Commands:
//   audio-plan   --ckpt C                                   (probe only, 0 GPU)
//   audio-decode --ckpt C --in latents.bin --b B --s 2 --t T --out wav.bin [--layout xuan|comfy]
//   audio-encode --ckpt C --in wav.bin --b B --s 2 --n N --out lat.bin
//   video-plan   --ckpt C
//   video-decode --ckpt C --in z.bin --t T --h H --w W --out rgb.bin [--mode full|tile|tile_raw]
//              [--tile-t 7 --tile-h 16 --tile-w 16]
//
// Raw file format: text header line "<dims...>\n" (e.g. "1 2 32 130") then f32 data.
// Inputs are created by the python harness (p15_gold.py / p15_compare.py in xpu/phase15).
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
namespace {
double now_s() {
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

// host -> device via pinned staging (same rule the library follows)
float* upload_host(queue& q, const std::vector<float>& h) {
    const size_t bytes = h.size() * sizeof(float);
    float* pinned = sycl::malloc_host<float>(h.size() ? h.size() : 1, q);
    float* dev = sycl::malloc_device<float>(h.size() ? h.size() : 1, q);
    std::memcpy(pinned, h.data(), bytes);
    q.memcpy(dev, pinned, bytes);
    q.wait();
    sycl::free(pinned, q);
    return dev;
}
std::vector<float> download_host(queue& q, const float* dev, size_t n) {
    std::vector<float> h(n);
    float* pinned = sycl::malloc_host<float>(n ? n : 1, q);
    q.memcpy(pinned, dev, n * sizeof(float));
    q.wait();
    std::memcpy(h.data(), pinned, n * sizeof(float));
    sycl::free(pinned, q);
    return h;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: p15_driver <audio-plan|audio-decode|audio-encode|video-plan|video-decode> ...\n"); return 1; }
    const std::string cmd = argv[1];
    std::string ckpt, in, out, mode = "full", layout = "xuan";
    int B = 1, S = 2, T = 0, H = 0, W = 0, N = 0, tile_t = 7, tile_h = 16, tile_w = 16;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--ckpt") ckpt = nx();
        else if (a == "--in") in = nx();
        else if (a == "--out") out = nx();
        else if (a == "--mode") mode = nx();
        else if (a == "--layout") layout = nx();
        else if (a == "--b") B = std::atoi(nx());
        else if (a == "--s") S = std::atoi(nx());
        else if (a == "--t") T = std::atoi(nx());
        else if (a == "--h") H = std::atoi(nx());
        else if (a == "--w") W = std::atoi(nx());
        else if (a == "--n") N = std::atoi(nx());
        else if (a == "--tile-t") tile_t = std::atoi(nx());
        else if (a == "--tile-h") tile_h = std::atoi(nx());
        else if (a == "--tile-w") tile_w = std::atoi(nx());
    }
    std::string err;
    const bool is_audio = cmd.rfind("audio", 0) == 0;
    const bool is_video = cmd.rfind("video", 0) == 0;
    if (!is_audio && !is_video) { std::fprintf(stderr, "unknown command %s\n", cmd.c_str()); return 1; }

    const double t_probe0 = now_s();
    if (is_audio) {
        AudioVaeXpu av;
        if (!av.probe(ckpt, &err)) { std::fprintf(stderr, "audio probe failed: %s\n", err.c_str()); return 2; }
        const AudioVaeConfig& c = av.config();
        std::printf("audio cfg: C_lat=%d latent_dim=%d init_ch=%d ups=%d kernels=%d hop=%d rates[0]=%d\n",
                    c.latent_channels, c.latent_dim, c.upsample_initial_ch, c.num_upsamples, c.num_kernels,
                    c.hop_length, c.upsample_rates.empty() ? 0 : c.upsample_rates[0]);
        std::printf("audio probe %.3fs\n", now_s() - t_probe0);
        if (cmd == "audio-plan") {
            const int t = T > 0 ? T : 130;
            std::printf("plan_device_bytes(1,2,%d) = %zu  (weights=%zu, ws=%zu)\n", t,
                        av.plan_device_bytes(1, 2, t), av.weight_bytes(), av.plan_workspace_bytes(1, 2, t));
            if (N > 0) std::printf("plan_encode_workspace_bytes(1,2,%d) = %zu\n", N, av.plan_encode_workspace_bytes(1, 2, N));
            return 0;
        }
        auto qptr = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order());
        sycl::queue& q = *qptr;

        if (cmd == "audio-decode") {
            Shape shp;
            if (!shp.read(in, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
            const int32_t t_lat = T > 0 ? T : (shp.dims.size() >= 4 ? static_cast<int32_t>(shp.dims[shp.dims.size() - 1]) : (shp.dims.size() == 3 ? static_cast<int32_t>(shp.dims[2]) : 1));
            const size_t dev_bytes = av.plan_device_bytes(B, S, t_lat);
            void* dbuf = sycl::malloc_device(dev_bytes, q);
            void* wbuf = sycl::malloc_device(av.plan_workspace_bytes(B, S, t_lat), q);
            const double t0 = now_s();
            if (!av.stage(q, dbuf, dev_bytes, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
            const double t_stage = now_s() - t0;
            float* d_z = upload_host(q, shp.data);
            float* d_wav = sycl::malloc_device<float>(static_cast<size_t>(B) * S * t_lat * c.hop_length, q);
            const double t1 = now_s();
            const bool ok = (layout == "comfy")
                                ? av.decode_comfy(d_z, d_wav, B, S, t_lat, wbuf,
                                                  av.plan_workspace_bytes(B, S, t_lat), &err)
                                : av.decode(d_z, d_wav, B, S, t_lat, wbuf,
                                            av.plan_workspace_bytes(B, S, t_lat), &err);
            const double t_decode = now_s() - t1;
            if (!ok) { std::fprintf(stderr, "decode failed: %s\n", err.c_str()); return 5; }
            std::vector<float> hw = download_host(q, d_wav, static_cast<size_t>(B) * S * t_lat * c.hop_length);
            Shape o;
            o.dims = {B, S, static_cast<int64_t>(t_lat) * c.hop_length};
            o.data = std::move(hw);
            o.write(out);
            double mn = 1e30, mx = -1e30, absmax = 0;
            for (float v : o.data) { mn = std::fmin(mn, v); mx = std::fmax(mx, v); absmax = std::fmax(absmax, std::fabs(v)); }
            std::printf("audio decode: out [%d,%d,%lld]  stage %.3fs  decode %.3fs  min %.4f max %.4f absmax %.4f  ws=%zu dev=%zu\n",
                        B, S, (long long)t_lat * c.hop_length, t_stage, t_decode, mn, mx, absmax,
                        av.plan_workspace_bytes(B, S, t_lat), dev_bytes);
            sycl::free(d_z, q); sycl::free(d_wav, q); sycl::free(wbuf, q); sycl::free(dbuf, q);
            return 0;
        }
        if (cmd == "audio-encode") {
            Shape shp;
            if (!shp.read(in, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
            const int32_t n = N > 0 ? N : static_cast<int32_t>(shp.dims.back());
            const size_t dev_bytes = av.plan_device_bytes(B, S, 1);
            void* dbuf = sycl::malloc_device(dev_bytes, q);
            const double t0 = now_s();
            if (!av.stage(q, dbuf, dev_bytes, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
            const double t_stage = now_s() - t0;
            float* d_wav = upload_host(q, shp.data);
            const int32_t t_lat = (n + c.hop_length - 1) / c.hop_length;
            float* d_lat = sycl::malloc_device<float>(static_cast<size_t>(B) * S * c.latent_channels * t_lat, q);
            const size_t ws = av.plan_encode_workspace_bytes(B, S, n);
            void* wbuf = sycl::malloc_device(ws, q);
            const double t1 = now_s();
            if (!av.encode(d_wav, d_lat, B, S, n, wbuf, ws, &err)) { std::fprintf(stderr, "encode failed: %s\n", err.c_str()); return 5; }
            const double t_enc = now_s() - t1;
            std::vector<float> hl = download_host(q, d_lat, static_cast<size_t>(B) * S * c.latent_channels * t_lat);
            Shape o; o.dims = {B, S, c.latent_channels, t_lat}; o.data = std::move(hl); o.write(out);
            double absmax = 0;
            for (float v : o.data) absmax = std::fmax(absmax, std::fabs(v));
            std::printf("audio encode: out [%d,%d,%d,%d]  stage %.3fs  encode %.3fs  absmax %.4f  ws=%zu\n",
                        B, S, c.latent_channels, t_lat, t_stage, t_enc, absmax, ws);
            sycl::free(d_wav, q); sycl::free(d_lat, q); sycl::free(wbuf, q); sycl::free(dbuf, q);
            return 0;
        }
        std::fprintf(stderr, "unknown audio command\n");
        return 1;
    }

    // ---- video ----
    VideoVaeDecoderXpu vd;
    if (!vd.probe(ckpt, &err)) { std::fprintf(stderr, "video probe failed: %s\n", err.c_str()); return 2; }
    const VideoVaeDecoderConfig& c = vd.config();
    std::printf("video cfg: z=%d out=%d patch=%dx%d dim=%d heads=%d head_dim=%d ffn=%d layers=%d reg=%d rot=%d layers clip=%d drop=%d\n",
                c.z_channels, c.out_channels, c.patch_size_t, c.patch_size, c.decoder_dim, c.decoder_heads,
                c.decoder_head_dim, c.decoder_ffn_inner, c.decoder_layers, c.num_register_tokens, c.rope_rot_dim,
                c.clip_length, c.token_drop);
    std::printf("video probe %.3fs\n", now_s() - t_probe0);
    auto qptr = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order());
    sycl::queue& q = *qptr;
    if (cmd == "video-plan") {
        const int hl = H > 0 ? H : 4, wl = W > 0 ? W : 4;
        std::printf("plan_device_bytes(1,%d,%d,%d) = %zu (weights=%zu)\n", tile_t, tile_h, tile_w,
                    vd.plan_device_bytes(1, tile_t, tile_h, tile_w), vd.weight_bytes());
        std::printf("plan_workspace_bytes(%d,%d,%d) = %zu\n", tile_t, hl, wl, vd.plan_workspace_bytes(tile_t, hl, wl));
        std::printf("plan_workspace_bytes_tile(1,%d,%d,%d) = %zu\n", tile_t, tile_h, tile_w, vd.plan_workspace_bytes_tile(1, tile_t, tile_h, tile_w));
        std::printf("clip_latent_t=%d decode_output_frames(1)=%d (2)=%d (5)=%d (7)=%d (12)=%d (37)=%d\n",
                    vd.clip_latent_t(), vd.decode_output_frames(1), vd.decode_output_frames(2),
                    vd.decode_output_frames(5), vd.decode_output_frames(7), vd.decode_output_frames(12),
                    vd.decode_output_frames(37));
        // weights need an arena to be staged; plan_device_bytes includes them.
        return 0;
    }
    Shape shp;
    if (!shp.read(in, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    int32_t t_lat = T > 0 ? T : static_cast<int32_t>(shp.dims[2]);
    int32_t h_lat = H > 0 ? H : static_cast<int32_t>(shp.dims[3]);
    int32_t w_lat = W > 0 ? W : static_cast<int32_t>(shp.dims[4]);
    const size_t ws = vd.plan_workspace_bytes(t_lat, h_lat, w_lat);
    const size_t dev_bytes = vd.weight_bytes() + 1024;
    void* dbuf = sycl::malloc_device(dev_bytes, q);
    const double t0 = now_s();
    if (!vd.stage(q, dbuf, dev_bytes, &err)) { std::fprintf(stderr, "stage failed: %s\n", err.c_str()); return 4; }
    const double t_stage = now_s() - t0;
    float* d_z = upload_host(q, shp.data);
    void* wbuf = sycl::malloc_device(ws, q);

    if (cmd == "video-decode" && mode == "full") {
        const int32_t frames = vd.decode_output_frames(t_lat);
        const size_t n_out = static_cast<size_t>(3) * frames * h_lat * c.vae_ratio * w_lat * c.vae_ratio;
        float* d_out = sycl::malloc_device<float>(n_out, q);
        const double t1 = now_s();
        if (!vd.decode(d_z, d_out, t_lat, h_lat, w_lat, wbuf, ws, &err)) { std::fprintf(stderr, "decode failed: %s\n", err.c_str()); return 5; }
        const double t_dec = now_s() - t1;
        Shape o; o.dims = {1, 3, frames, h_lat * c.vae_ratio, w_lat * c.vae_ratio};
        o.data = download_host(q, d_out, n_out);
        o.write(out);
        double mn = 1e30, mx = -1e30, absmax = 0;
        for (float v : o.data) { mn = std::fmin(mn, v); mx = std::fmax(mx, v); absmax = std::fmax(absmax, std::fabs(v)); }
        std::printf("video decode(full): out [1,3,%d,%d,%d]  stage %.3fs  decode %.3fs  min %.4f max %.4f absmax %.4f  ws=%zu\n",
                    frames, h_lat * c.vae_ratio, w_lat * c.vae_ratio, t_stage, t_dec, mn, mx, absmax, ws);
        sycl::free(d_out, q);
        sycl::free(d_z, q); sycl::free(wbuf, q); sycl::free(dbuf, q);
        return 0;
    }
    // tile mode: single tile, single clip (no tiling/blending).  --tile-t/h/w are latent sizes.
    if (cmd == "video-decode") {
        const int32_t tl = T > 0 ? T : std::min(tile_t, t_lat);
        const int32_t hl = H > 0 ? H : std::min(tile_h, h_lat);
        const int32_t wl = W > 0 ? W : std::min(tile_w, w_lat);
        const bool finalize = (mode != "tile_raw");
        const int32_t frames = tl * c.vae_ratio_t;
        const size_t n_out = static_cast<size_t>(3) * frames * hl * c.vae_ratio * wl * c.vae_ratio;
        float* d_out = sycl::malloc_device<float>(n_out, q);
        const double t1 = now_s();
        bool ok;
        if (finalize) ok = vd.decode_chunk_final(d_z, d_out, tl, hl, wl, wbuf, ws, &err);
        else ok = vd.decode_tile_raw(d_z, d_out, tl, hl, wl, wbuf, ws, &err);
        const double t_dec = now_s() - t1;
        if (!ok) { std::fprintf(stderr, "decode tile failed: %s\n", err.c_str()); return 5; }
        Shape o; o.dims = {1, 3, frames, hl * c.vae_ratio, wl * c.vae_ratio};
        o.data = download_host(q, d_out, n_out);
        o.write(out);
        double mn = 1e30, mx = -1e30, absmax = 0;
        for (float v : o.data) { mn = std::fmin(mn, v); mx = std::fmax(mx, v); absmax = std::fmax(absmax, std::fabs(v)); }
        std::printf("video decode(%s): out [1,3,%d,%d,%d]  stage %.3fs  decode %.3fs  min %.4f max %.4f absmax %.4f  ws=%zu\n",
                    mode.c_str(), frames, hl * c.vae_ratio, wl * c.vae_ratio, t_stage, t_dec, mn, mx, absmax, ws);
        sycl::free(d_out, q);
    }
    sycl::free(d_z, q); sycl::free(wbuf, q); sycl::free(dbuf, q);
    return 0;
}
// (kernel unit-probe for debugging: not reachable from main; see tools/p15_kunit.cpp)
