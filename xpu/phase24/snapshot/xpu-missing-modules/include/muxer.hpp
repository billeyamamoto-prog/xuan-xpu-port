// muxer.hpp — MP4 muxer (ffmpeg subprocess wrapper), pure host C++20.
//
// Muxes video pixels [B,3,T,H,W] f32 [0,1] + audio PCM [B,2,N] f32 [-1,1] into
// an MP4 (H.264 + AAC) by calling the system ffmpeg binary with rawvideo /
// f32le pipes. B70 typically has ffmpeg; owner venv not required.
//
// Original code, Apache-2.0. No GPU required.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_missing {

struct MuxConfig {
    std::string ffmpeg_bin = "ffmpeg";   // system ffmpeg path
    int32_t fps = 24;
    std::string vcodec = "libx264";
    std::string acodec = "aac";
    std::string pix_fmt = "yuv420p";
    int32_t audio_sample_rate = 32000;
    std::string preset = "medium";
    std::string crf = "18";
    std::string extra_args;   // extra ffmpeg args appended before output
};

class Muxer {
public:
    Muxer() = default;
    ~Muxer() = default;
    Muxer(const Muxer&) = delete;
    Muxer& operator=(const Muxer&) = delete;

    // Check whether ffmpeg is available on PATH (or at ffmpeg_bin).
    static bool ffmpeg_available(const std::string& ffmpeg_bin = "ffmpeg",
                                 std::string* err = nullptr);

    // Mux video + audio into MP4.
    //   video_rgb  : [B, 3, T, H, W] f32 [0,1]  (host, contiguous)
    //   audio_pcm  : [B, 2, N] f32 [-1,1]       (host, contiguous); may be
    //                nullptr if no audio
    //   audio_channels : 2 (stereo)
    //   audio_samples  : N samples per channel
    bool mux(const float* video_rgb,
             int32_t B, int32_t T, int32_t H, int32_t W,
             const float* audio_pcm,
             int32_t audio_channels, int32_t audio_samples,
             const std::string& out_path,
             const MuxConfig& cfg = MuxConfig{},
             std::string* err = nullptr);

private:
    bool write_rawvideo_pipe(int ffmpeg_stdin_fd,
                             const float* video_rgb,
                             int32_t B, int32_t T, int32_t H, int32_t W,
                             std::string* err);
    bool write_pcm_pipe(int ffmpeg_stdin_fd,
                        const float* audio_pcm,
                        int32_t channels, int32_t samples,
                        std::string* err);
    bool run_ffmpeg(const std::vector<std::string>& args,
                    int ffmpeg_stdin_fd,
                    std::string* err);
};

}  // namespace xpu_missing
