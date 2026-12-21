#include "codecs/video_vae/av_mux_io.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <pthread.h>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace r9700::video_vae {
namespace {

constexpr const char* kFfmpegBin = "/usr/bin/ffmpeg";

inline uint8_t f32_unit_to_u8(float v) {
    if (!(v >= 0.0f)) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

bool ensure_parent_dir(const std::string& file_path, std::string* err) {
    if (file_path.empty() || file_path.find('\0') != std::string::npos) {
        if (err) *err = "invalid empty or NUL-containing output path";
        return false;
    }
    std::error_code ec;
    std::filesystem::path p(file_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            if (err) *err = "create_directories failed for " + p.parent_path().string() + ": " + ec.message();
            return false;
        }
    }
    return true;
}

// Thread-local SIGPIPE blocker so broken-pipe writes return EPIPE instead of
// terminating multi-threaded daemon processes (e.g. h3_server).
class ThreadSigpipeGuard {
public:
    ThreadSigpipeGuard() {
        sigemptyset(&pipe_set_);
        sigaddset(&pipe_set_, SIGPIPE);
        sigemptyset(&old_set_);
        if (pthread_sigmask(SIG_BLOCK, &pipe_set_, &old_set_) == 0) {
            active_ = true;
            was_blocked_ = (sigismember(&old_set_, SIGPIPE) == 1);
        }
    }

    ~ThreadSigpipeGuard() {
        if (!active_ || was_blocked_) return;
        timespec zero_ts{0, 0};
        while (sigtimedwait(&pipe_set_, nullptr, &zero_ts) < 0 && errno == EINTR) {
        }
        (void)pthread_sigmask(SIG_SETMASK, &old_set_, nullptr);
    }

    ThreadSigpipeGuard(const ThreadSigpipeGuard&) = delete;
    ThreadSigpipeGuard& operator=(const ThreadSigpipeGuard&) = delete;

private:
    sigset_t pipe_set_{};
    sigset_t old_set_{};
    bool active_ = false;
    bool was_blocked_ = false;
};

void set_nonblocking(int fd) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

// Safe fork + execv subprocess runner streaming raw bytes into stdin and capturing stderr.
// Zero shell invocation, zero fixed command buffer truncation, clean EPIPE handling.
bool run_ffmpeg_with_stdin(
    const std::vector<std::string>& args,
    const uint8_t* stdin_bytes,
    size_t stdin_len,
    std::string* err,
    const std::string& context_desc)
{
    if (args.empty()) {
        if (err) *err = "empty argv in run_ffmpeg_with_stdin";
        return false;
    }
    for (const auto& a : args) {
        if (a.find('\0') != std::string::npos) {
            if (err) *err = "NUL byte in ffmpeg argument for " + context_desc;
            return false;
        }
    }

    int in_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (pipe2(in_pipe, O_CLOEXEC) != 0) {
        if (err) *err = std::string("pipe2(stdin) failed: ") + std::strerror(errno);
        return false;
    }
    if (pipe2(err_pipe, O_CLOEXEC) != 0) {
        close(in_pipe[0]);
        close(in_pipe[1]);
        if (err) *err = std::string("pipe2(stderr) failed: ") + std::strerror(errno);
        return false;
    }

    const pid_t pid = fork();
    if (pid < 0) {
        const int saved_err = errno;
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        if (err) *err = std::string("fork() failed: ") + std::strerror(saved_err);
        return false;
    }

    if (pid == 0) {
        // Reset SIGPIPE to default in child before execv.
        sigset_t empty_mask;
        sigemptyset(&empty_mask);
        (void)pthread_sigmask(SIG_SETMASK, &empty_mask, nullptr);
        (void)std::signal(SIGPIPE, SIG_DFL);

        if (dup2(in_pipe[0], STDIN_FILENO) < 0) _exit(126);
        if (const int dn = open("/dev/null", O_WRONLY | O_CLOEXEC); dn >= 0) {
            (void)dup2(dn, STDOUT_FILENO);
            close(dn);
        }
        if (dup2(err_pipe[1], STDERR_FILENO) < 0) _exit(126);

        close(in_pipe[0]);
        close(in_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);

        std::vector<std::string> mut_args = args;
        std::vector<char*> argv;
        argv.reserve(mut_args.size() + 1);
        for (auto& s : mut_args) argv.push_back(s.data());
        argv.push_back(nullptr);

        execv(kFfmpegBin, argv.data());
        _exit(127);
    }

    close(in_pipe[0]);
    close(err_pipe[1]);
    set_nonblocking(in_pipe[1]);
    set_nonblocking(err_pipe[0]);

    ThreadSigpipeGuard sigpipe_guard;

    size_t written = 0;
    bool in_open = true;
    bool err_open = true;
    bool write_ok = true;
    int write_errno = 0;
    std::string stderr_msg;
    std::array<char, 8192> ebuf{};

    if (stdin_len == 0) {
        close(in_pipe[1]);
        in_open = false;
    }

    while (in_open || err_open) {
        std::array<pollfd, 2> pfds{{{
            in_open ? in_pipe[1] : -1,
            POLLOUT,
            0
        }, {
            err_open ? err_pipe[0] : -1,
            POLLIN,
            0
        }}};

        if (poll(pfds.data(), pfds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            write_ok = false;
            write_errno = errno;
            break;
        }

        if (err_open && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                const ssize_t nr = ::read(err_pipe[0], ebuf.data(), ebuf.size());
                if (nr > 0) {
                    if (stderr_msg.size() < 8192) {
                        const size_t keep = std::min<size_t>(static_cast<size_t>(nr), 8192 - stderr_msg.size());
                        stderr_msg.append(ebuf.data(), keep);
                    }
                } else if (nr == 0) {
                    close(err_pipe[0]);
                    err_open = false;
                    break;
                } else {
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close(err_pipe[0]);
                    err_open = false;
                    break;
                }
            }
        }

        if (in_open && (pfds[0].revents & (POLLOUT | POLLERR | POLLHUP))) {
            while (written < stdin_len) {
                const size_t chunk = std::min<size_t>(stdin_len - written, 1ULL << 20);
                const ssize_t nw = ::write(in_pipe[1], stdin_bytes + written, chunk);
                if (nw > 0) {
                    written += static_cast<size_t>(nw);
                } else if (nw < 0 && errno == EINTR) {
                    continue;
                } else if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;
                } else {
                    // EPIPE or other write failure: close pipe cleanly without crashing and reap child.
                    write_ok = false;
                    write_errno = (nw < 0) ? errno : EIO;
                    close(in_pipe[1]);
                    in_open = false;
                    break;
                }
            }
            if (in_open && written >= stdin_len) {
                close(in_pipe[1]);
                in_open = false;
            }
        }
    }

    if (in_open) close(in_pipe[1]);
    if (err_open) close(err_pipe[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            if (err) *err = std::string("waitpid() failed for ") + context_desc + ": " + std::strerror(errno);
            return false;
        }
    }

    while (!stderr_msg.empty() && (stderr_msg.back() == '\n' || stderr_msg.back() == '\r')) {
        stderr_msg.pop_back();
    }

    const int rc = WIFEXITED(status) ? WEXITSTATUS(status)
                 : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
    if (!write_ok || rc != 0) {
        if (err) {
            std::string msg = context_desc + " failed (rc=" + std::to_string(rc);
            if (!write_ok && write_errno != 0) {
                msg += std::string(", write_err=") + std::strerror(write_errno);
            }
            msg += ")";
            if (!stderr_msg.empty()) {
                msg += ": " + stderr_msg;
            }
            *err = std::move(msg);
        }
        return false;
    }
    return true;
}

} // namespace

void convert_rgb_f32_to_u8(const float* src_f32, uint8_t* dst_u8, size_t numel) {
    for (size_t i = 0; i < numel; ++i) {
        dst_u8[i] = f32_unit_to_u8(src_f32[i]);
    }
}

bool write_rgb24_png_ffmpeg(
    const uint8_t* rgb24,
    int32_t width,
    int32_t height,
    const std::string& out_png_path,
    std::string* err)
{
    if (!rgb24 || width <= 0 || height <= 0) {
        if (err) *err = "invalid arguments to write_rgb24_png_ffmpeg";
        return false;
    }
    if (!ensure_parent_dir(out_png_path, err)) return false;

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string out_file_arg = "file:" + out_png_path;
    const std::vector<std::string> args = {
        kFfmpegBin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", size_arg,
        "-i", "pipe:0",
        "-frames:v", "1",
        "-c:v", "png",
        "-compression_level", "6",
        "-f", "image2",
        out_file_arg
    };

    const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    return run_ffmpeg_with_stdin(
        args, rgb24, frame_bytes, err, "ffmpeg PNG encode for " + out_png_path);
}

bool write_stage_d_keyframe_pngs(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    const std::vector<int32_t>& indices_1based,
    const std::string& out_dir,
    std::string* err)
{
    if (!frames_rgb24 || num_frames <= 0 || height <= 0 || width <= 0) {
        if (err) *err = "invalid frame buffer for write_stage_d_keyframe_pngs";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        if (err) *err = "create_directories failed for " + out_dir + ": " + ec.message();
        return false;
    }

    const size_t frame_stride = static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL;
    for (int32_t idx1 : indices_1based) {
        if (idx1 < 1 || idx1 > num_frames) {
            if (err) *err = "keyframe 1-based index out of range: " + std::to_string(idx1);
            return false;
        }
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "f_%03d.png", idx1);
        const std::string png_path = (std::filesystem::path(out_dir) / name_buf).string();
        const uint8_t* frame_ptr = frames_rgb24 + static_cast<size_t>(idx1 - 1) * frame_stride;
        if (!write_rgb24_png_ffmpeg(frame_ptr, width, height, png_path, err)) {
            return false;
        }
    }
    return true;
}

bool mux_rgb24_and_planar_f32_audio_mp4(
    const uint8_t* frames_rgb24,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t fps,
    const float* planar_stereo_f32,
    int32_t stereo_channels,
    int32_t audio_samples_per_ch,
    int32_t audio_sample_rate,
    const std::string& out_mp4_path,
    std::string* err)
{
    if (!frames_rgb24 || num_frames <= 0 || height <= 0 || width <= 0 || fps <= 0) {
        if (err) *err = "invalid video parameters for mux_rgb24_and_planar_f32_audio_mp4";
        return false;
    }
    if (!planar_stereo_f32 || stereo_channels != 2 || audio_samples_per_ch <= 0 || audio_sample_rate <= 0) {
        if (err) *err = "invalid audio parameters for mux_rgb24_and_planar_f32_audio_mp4";
        return false;
    }
    if (!ensure_parent_dir(out_mp4_path, err)) return false;

    const int32_t target_samples = std::max<int32_t>(
        1,
        static_cast<int32_t>(
            std::llround(static_cast<double>(num_frames) * static_cast<double>(audio_sample_rate) /
                         static_cast<double>(fps))));
    const int32_t copy_samples = std::min(audio_samples_per_ch, target_samples);

    // Zero-pad short audio up to target_samples and trim excess so audio duration matches video.
    std::vector<float> interleaved(static_cast<size_t>(target_samples) * 2ULL, 0.0f);
    const float* ch0 = planar_stereo_f32;
    const float* ch1 = planar_stereo_f32 + audio_samples_per_ch;
    for (int32_t s = 0; s < copy_samples; ++s) {
        interleaved[static_cast<size_t>(s) * 2ULL + 0ULL] = std::clamp(ch0[s], -1.0f, 1.0f);
        interleaved[static_cast<size_t>(s) * 2ULL + 1ULL] = std::clamp(ch1[s], -1.0f, 1.0f);
    }

    const std::string tmp_pcm_path =
        out_mp4_path + ".tmp_audio_" + std::to_string(::getpid()) + "_32k_s2.f32le";
    {
        const int pcm_fd = ::open(tmp_pcm_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (pcm_fd < 0) {
            if (err) *err = "failed to open temp PCM file: " + tmp_pcm_path;
            return false;
        }
        const auto* pcm_bytes = reinterpret_cast<const uint8_t*>(interleaved.data());
        const size_t total_pcm_bytes = interleaved.size() * sizeof(float);
        size_t off = 0;
        bool pcm_ok = true;
        while (off < total_pcm_bytes) {
            const ssize_t nw = ::write(pcm_fd, pcm_bytes + off, total_pcm_bytes - off);
            if (nw > 0) {
                off += static_cast<size_t>(nw);
            } else if (nw < 0 && errno == EINTR) {
                continue;
            } else {
                pcm_ok = false;
                break;
            }
        }
        ::close(pcm_fd);
        if (!pcm_ok) {
            std::error_code ec;
            std::filesystem::remove(tmp_pcm_path, ec);
            if (err) *err = "short write on temp PCM file: " + tmp_pcm_path;
            return false;
        }
    }

    const std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
    const std::string fps_arg = std::to_string(fps);
    const std::string ar_arg = std::to_string(audio_sample_rate);
    const std::string frames_arg = std::to_string(num_frames);
    const std::string in_pcm_arg = "file:" + tmp_pcm_path;
    const std::string out_file_arg = "file:" + out_mp4_path;

    const std::vector<std::string> args = {
        kFfmpegBin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", size_arg,
        "-r", fps_arg,
        "-i", "pipe:0",
        "-f", "f32le",
        "-ar", ar_arg,
        "-ac", "2",
        "-i", in_pcm_arg,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", ar_arg,
        "-ac", "2",
        "-frames:v", frames_arg,
        "-f", "mp4",
        "-movflags", "+faststart",
        out_file_arg
    };

    const size_t total_video_bytes =
        static_cast<size_t>(num_frames) * static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    const bool mux_ok = run_ffmpeg_with_stdin(
        args, frames_rgb24, total_video_bytes, err, "ffmpeg MP4 mux for " + out_mp4_path);

    {
        std::error_code ec;
        std::filesystem::remove(tmp_pcm_path, ec);
    }
    return mux_ok;
}

} // namespace r9700::video_vae
