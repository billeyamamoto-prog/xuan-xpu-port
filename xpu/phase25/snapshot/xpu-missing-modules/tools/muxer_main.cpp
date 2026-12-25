// muxer_main.cpp — MP4 muxer CLI (ffmpeg subprocess wrapper), pure host C++20.
//
// Usage: muxer <video_rawvideo.rgb24> <W> <H> <T> [audio_pcm.f32le] <out.mp4>
//
// Original code, Apache-2.0.
#include "muxer.hpp"

#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: muxer <video.rgb24> <W> <H> <T> [audio.f32le] <out.mp4>\n";
        return 2;
    }
    int argi = 1;
    const char* video_path = argv[argi++];
    int32_t W = std::atoi(argv[argi++]);
    int32_t H = std::atoi(argv[argi++]);
    int32_t T = std::atoi(argv[argi++]);
    const char* audio_path = nullptr;
    const char* out_path = nullptr;
    // phase 16 fix: argv[argi] is either the output .mp4 (no audio) or the
    // audio .f32le followed by the output .mp4. The delivered version tested
    // argv[argi+1] for ".mp4" and then took argv[argi] as the output path.
    if (std::string(argv[argi]).rfind(".mp4") != std::string::npos) {
        out_path = argv[argi++];
    } else {
        audio_path = argv[argi++];
        if (argi >= argc) { std::cerr << "missing output path\n"; return 2; }
        out_path = argv[argi++];
    }

    // read video rawvideo (rgb24)
    std::ifstream vfs(video_path, std::ios::binary);
    if (!vfs) { std::cerr << "cannot open " << video_path << "\n"; return 1; }
    size_t frame_bytes = static_cast<size_t>(W) * H * 3;
    std::vector<float> rgb(frame_bytes * T);
    for (int32_t t = 0; t < T; ++t) {
        vfs.read(reinterpret_cast<char*>(rgb.data() + t * frame_bytes / sizeof(float)),
                 static_cast<std::streamsize>(frame_bytes));
    }
    // convert u8->f32
    std::vector<unsigned char> raw(frame_bytes);
    vfs.clear(); vfs.seekg(0);
    for (int32_t t = 0; t < T; ++t) {
        vfs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(frame_bytes));
        for (size_t i = 0; i < frame_bytes; ++i) rgb[t * frame_bytes / sizeof(float) + i] = raw[i] / 255.0f;
    }

    const float* audio_pcm = nullptr;
    std::vector<float> audio;
    int32_t audio_channels = 2, audio_samples = 0;
    if (audio_path) {
        std::ifstream afs(audio_path, std::ios::binary);
        if (!afs) { std::cerr << "cannot open " << audio_path << "\n"; return 1; }
        afs.seekg(0, std::ios::end);
        size_t nbytes = afs.tellg();
        afs.seekg(0);
        audio_samples = static_cast<int32_t>(nbytes / sizeof(float));
        audio.resize(audio_samples);
        afs.read(reinterpret_cast<char*>(audio.data()), static_cast<std::streamsize>(nbytes));
        audio_pcm = audio.data();
    }

    xpu_missing::MuxConfig cfg;
    xpu_missing::Muxer muxer;
    std::string err;
    if (!muxer.mux(rgb.data(), 1, T, H, W, audio_pcm, audio_channels, audio_samples,
                 out_path, cfg, &err)) {
        std::cerr << "mux failed: " << err << "\n";
        return 1;
    }
    std::cout << "wrote " << out_path << "\n";
    return 0;
}
