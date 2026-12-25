// muxer.cpp — MP4 muxer via ffmpeg subprocess (pure host C++20).
//
// Muxes video pixels [B,3,T,H,W] f32 [0,1] + audio PCM [B,2,N] f32 [-1,1] into
// an MP4 (H.264 + AAC) by calling the system ffmpeg binary with rawvideo /
// f32le pipes. No GPU required; B70 typically has ffmpeg installed.
//
// Original code, Apache-2.0.
#include "muxer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace xpu_missing {
namespace {

bool run_ffmpeg_sync(const std::vector<std::string>& args,
                     int stdin_fd,
                     std::string* err) {
    // We already have stdin_fd open; ffmpeg inherits it.
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    pid_t pid = fork();
    if (pid < 0) {
        if (err) *err = "fork failed";
        return false;
    }
    if (pid == 0) {
        // child: exec ffmpeg, stdin already wired
        execvp(argv[0], argv.data());
        _exit(127);
    }
    // parent: wait
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        if (err) *err = "waitpid failed";
        return false;
    }
    if (!WIFEXITED(status)) {
        if (err) *err = "ffmpeg terminated by signal";
        return false;
    }
    int code = WEXITSTATUS(status);
    if (code != 0) {
        if (err) *err = "ffmpeg exited with code " + std::to_string(code);
        return false;
    }
    return true;
}

bool write_all(int fd, const void* buf, size_t n, std::string* err) {
    const char* p = static_cast<const char*>(buf);
    size_t written = 0;
    while (written < n) {
        ssize_t nw = write(fd, p + written, n - written);
        if (nw < 0) {
            if (errno == EINTR) continue;
            if (err) *err = "write to ffmpeg stdin failed";
            return false;
        }
        written += static_cast<size_t>(nw);
    }
    return true;
}

bool f32_to_s16_le(const float* src, int32_t n, std::vector<char>& out) {
    out.resize(static_cast<size_t>(n) * 2);
    int16_t* dst = reinterpret_cast<int16_t*>(out.data());
    for (int32_t i = 0; i < n; ++i) {
        float v = src[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        dst[i] = static_cast<int16_t>(v * 32767.0f);
    }
    return true;
}

}  // namespace

bool Muxer::ffmpeg_available(const std::string& ffmpeg_bin, std::string* err) {
    std::vector<std::string> args = {ffmpeg_bin, "-version"};
    // We can't easily capture stdout without pipes; try running with stdin
    // closed and check exit code. A missing binary gives exit 127.
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(ffmpeg_bin.c_str()));
    argv.push_back(const_cast<char*>("-version"));
    argv.push_back(nullptr);
    pid_t pid = fork();
    if (pid < 0) {
        if (err) *err = "fork failed";
        return false;
    }
    if (pid == 0) {
        // suppress stdout/stderr
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        if (err) *err = "waitpid failed";
        return false;
    }
    if (!WIFEXITED(status)) {
        if (err) *err = "ffmpeg terminated by signal";
        return false;
    }
    return WEXITSTATUS(status) == 0;
}

bool Muxer::mux(const float* video_rgb,
                int32_t B, int32_t T, int32_t H, int32_t W,
                const float* audio_pcm,
                int32_t audio_channels, int32_t audio_samples,
                const std::string& out_path,
                const MuxConfig& cfg,
                std::string* err) {
    if (video_rgb == nullptr || B <= 0 || T <= 0 || H <= 0 || W <= 0) {
        if (err) *err = "mux: invalid video dimensions";
        return false;
    }
    if (!ffmpeg_available(cfg.ffmpeg_bin, err)) {
        if (err) {
            *err = "mux: ffmpeg not found at '" + cfg.ffmpeg_bin +
                   "'; install ffmpeg or set MuxConfig::ffmpeg_bin";
        }
        return false;
    }

    // Build ffmpeg args: rawvideo in -> libx264 + aac -> mp4
    std::vector<std::string> args = {
        cfg.ffmpeg_bin,
        "-y",  // overwrite output
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", std::to_string(W) + "x" + std::to_string(H),
        "-pix_fmt", "rgb24",
        "-r", std::to_string(cfg.fps),
        "-i", "-",  // video from stdin
    };
    bool has_audio = (audio_pcm != nullptr && audio_samples > 0 &&
                      audio_channels > 0);
    if (has_audio) {
        args.push_back("-f");
        args.push_back("f32le");
        args.push_back("-ar");
        args.push_back(std::to_string(cfg.audio_sample_rate));
        args.push_back("-ac");
        args.push_back(std::to_string(audio_channels));
        args.push_back("-i");
        args.push_back("-");  // audio from stdin (second input)
    }
    // output
    args.push_back("-map");
    args.push_back("0:v");
    args.push_back("-c:v");
    args.push_back(cfg.vcodec);
    args.push_back("-preset");
    args.push_back(cfg.preset);
    args.push_back("-crf");
    args.push_back(cfg.crf);
    args.push_back("-pix_fmt");
    args.push_back(cfg.pix_fmt);
    if (has_audio) {
        args.push_back("-map");
        args.push_back("1:a");
        args.push_back("-c:a");
        args.push_back(cfg.acodec);
        args.push_back("-ar");
        args.push_back(std::to_string(cfg.audio_sample_rate));
    }
    if (!cfg.extra_args.empty()) {
        // naive split by space
        std::istringstream iss(cfg.extra_args);
        std::string tok;
        while (iss >> tok) args.push_back(tok);
    }
    args.push_back(out_path);

    // Create two pipes: one for video stdin, one for audio stdin.
    // ffmpeg reads stdin for the first -i, then the second -i from stdin too?
    // Actually ffmpeg reads from stdin only once for multiple -i - inputs;
    // to send separate streams we need to use separate file descriptors via
    // "pipe:N" syntax or use a single combined approach. Simpler: encode video
    // and audio separately then mux. But that needs two passes.
    //
    // Simpler robust approach: use ffmpeg with two stdin pipes via
    // "-i pipe:0" and "-i pipe:1" with dup2. But fork/exec only inherits one
    // stdin. Alternative: write video to a temp rawvideo file, audio to temp
    // pcm file, then ffmpeg reads both files. That's simplest and robust.
    //
    // We'll write temp files in /tmp.
    const std::string tmp_video = out_path + ".tmp.video.rawvideo";
    const std::string tmp_audio = out_path + ".tmp.audio.f32le";

    // Write video rawvideo (rgb24)
    {
        std::ofstream ofs(tmp_video, std::ios::binary);
        if (!ofs) {
            if (err) *err = "mux: cannot write temp video file";
            return false;
        }
        const size_t frame_bytes =
            static_cast<size_t>(W) * H * 3;
        std::vector<unsigned char> rgb(frame_bytes);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t y = 0; y < H; ++y) {
                for (int32_t x = 0; x < W; ++x) {
                    for (int32_t c = 0; c < 3; ++c) {
                        float v = video_rgb[static_cast<size_t>(c) * T * H * W +
                                            t * H * W + y * W + x];
                        if (v < 0.0f) v = 0.0f;
                        if (v > 1.0f) v = 1.0f;
                        rgb[static_cast<size_t>(y) * W * 3 + x * 3 + c] =
                            static_cast<unsigned char>(v * 255.0f);
                    }
                }
            }
            ofs.write(reinterpret_cast<const char*>(rgb.data()),
                      static_cast<std::streamsize>(frame_bytes));
        }
        ofs.close();
    }

    // Write audio f32le
    std::string tmp_audio_path;
    bool have_audio_tmp = false;
    if (has_audio) {
        tmp_audio_path = out_path + ".tmp.audio.f32le";
        std::ofstream ao(tmp_audio_path, std::ios::binary);
        if (!ao) {
            if (err) *err = "mux: cannot write temp audio file";
            return false;
        }
        const size_t n = static_cast<size_t>(audio_samples) *
                         audio_channels;
        ao.write(reinterpret_cast<const char*>(audio_pcm),
                 static_cast<std::streamsize>(n * sizeof(float)));
        ao.close();
        have_audio_tmp = true;
    }

    // Rebuild args to read from files instead of stdin
    std::vector<std::string> args2 = {
        cfg.ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", std::to_string(W) + "x" + std::to_string(H),
        "-pix_fmt", "rgb24",
        "-r", std::to_string(cfg.fps),
        "-i", tmp_video,
    };
    if (have_audio_tmp) {
        args2.push_back("-f");
        args2.push_back("f32le");
        args2.push_back("-ar");
        args2.push_back(std::to_string(cfg.audio_sample_rate));
        args2.push_back("-ac");
        args2.push_back(std::to_string(audio_channels));
        args2.push_back("-i");
        args2.push_back(tmp_audio_path);
    }
    args2.push_back("-map");
    args2.push_back("0:v");
    args2.push_back("-c:v");
    args2.push_back(cfg.vcodec);
    args2.push_back("-preset");
    args2.push_back(cfg.preset);
    args2.push_back("-crf");
    args2.push_back(cfg.crf);
    args2.push_back("-pix_fmt");
    args2.push_back(cfg.pix_fmt);
    if (have_audio_tmp) {
        args2.push_back("-map");
        args2.push_back("1:a");
        args2.push_back("-c:a");
        args2.push_back(cfg.acodec);
        args2.push_back("-ar");
        args2.push_back(std::to_string(cfg.audio_sample_rate));
    }
    if (!cfg.extra_args.empty()) {
        std::istringstream iss(cfg.extra_args);
        std::string tok;
        while (iss >> tok) args2.push_back(tok);
    }
    args2.push_back(out_path);

    bool ok = run_ffmpeg_sync(args2, -1, err);

    // cleanup temp files
    unlink(tmp_video.c_str());
    if (have_audio_tmp) unlink(tmp_audio_path.c_str());

    return ok;
}

bool Muxer::write_rawvideo_pipe(int /*ffmpeg_stdin_fd*/,
                                const float* /*video_rgb*/,
                                int32_t /*B*/, int32_t /*T*/,
                                int32_t /*H*/, int32_t /*W*/,
                                std::string* err) {
    if (err) *err = "pipe-based mux not implemented; using temp files";
    return false;
}

bool Muxer::write_pcm_pipe(int /*ffmpeg_stdin_fd*/,
                           const float* /*audio_pcm*/,
                           int32_t /*channels*/, int32_t /*samples*/,
                           std::string* err) {
    if (err) *err = "pipe-based mux not implemented; using temp files";
    return false;
}

}  // namespace xpu_missing
