#include "codecs/video_vae/ref_media_io.hpp"
#include "models/h3/h3_cond_builder.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <sstream>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace r9700::video_vae {
namespace {

constexpr const char* kFfprobeBin = "/usr/bin/ffprobe";
constexpr const char* kFfmpegBin  = "/usr/bin/ffmpeg";

inline void set_err(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
}

bool validate_regular_image_path(const std::string& img_path, std::string& out_abs, std::string* err) {
    if (img_path.empty() || img_path.find('\0') != std::string::npos) {
        set_err(err, "Image path is empty or contains NUL byte");
        return false;
    }
    std::error_code ec;
    const std::filesystem::path p(img_path);
    if (!std::filesystem::exists(p, ec) || ec || !std::filesystem::is_regular_file(p, ec) || ec) {
        set_err(err, "Regular image file not found: " + img_path);
        return false;
    }
    const auto abs_p = std::filesystem::absolute(p, ec);
    out_abs = ec ? img_path : abs_p.string();
    return true;
}

bool run_process_capture(
    const std::vector<std::string>& args, std::vector<uint8_t>& out_stdout,
    std::string& out_stderr, size_t max_stdout_bytes, int& out_exit_code, std::string* err) {
    out_stdout.clear();
    out_stderr.clear();
    out_exit_code = -1;

    int out_pipe[2] = {-1, -1}, err_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) {
        set_err(err, std::string("pipe(stdout) failed: ") + std::strerror(errno));
        return false;
    }
    if (pipe(err_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        set_err(err, std::string("pipe(stderr) failed: ") + std::strerror(errno));
        return false;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]); close(err_pipe[0]); close(err_pipe[1]);
        set_err(err, std::string("fork() failed: ") + std::strerror(errno));
        return false;
    }
    if (pid == 0) {
        if (const int dn = open("/dev/null", O_RDONLY); dn >= 0) { dup2(dn, STDIN_FILENO); close(dn); }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]); close(out_pipe[1]); close(err_pipe[0]); close(err_pipe[1]);
        std::vector<std::string> mut = args;
        std::vector<char*> argv;
        argv.reserve(mut.size() + 1);
        for (auto& s : mut) argv.push_back(s.data());
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(out_pipe[1]);
    close(err_pipe[1]);
    bool out_open = true, err_open = true, overflow = false;
    std::array<uint8_t, 16384> buf{};
    while (out_open || err_open) {
        std::array<pollfd, 2> pfds{{{out_open ? out_pipe[0] : -1, POLLIN, 0},
                                    {err_open ? err_pipe[0] : -1, POLLIN, 0}}};
        if (poll(pfds.data(), pfds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_open && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = read(out_pipe[0], buf.data(), buf.size());
            if (n > 0) {
                const size_t un = static_cast<size_t>(n);
                if (out_stdout.size() + un <= max_stdout_bytes) out_stdout.insert(out_stdout.end(), buf.data(), buf.data() + un);
                else overflow = true;
            } else if (n == 0 || errno != EINTR) out_open = false;
        }
        if (err_open && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = read(err_pipe[0], buf.data(), buf.size());
            if (n > 0 && out_stderr.size() < 8192) out_stderr.append(reinterpret_cast<const char*>(buf.data()), static_cast<size_t>(n));
            else if (n == 0 || errno != EINTR) err_open = false;
        }
    }
    close(out_pipe[0]);
    close(err_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) { set_err(err, std::string("waitpid() failed: ") + std::strerror(errno)); return false; }
    }
    if (overflow) { set_err(err, "Subprocess stdout exceeded maximum byte budget"); return false; }
    if (!WIFEXITED(status)) { set_err(err, "Subprocess terminated by signal"); return false; }
    out_exit_code = WEXITSTATUS(status);
    return true;
}

bool is_pseudo_text_codec(const std::string& fmt, const std::string& codec) {
    return fmt == "tty" || codec == "ansi" || codec == "bintext" || codec == "xbin" || codec == "idf";
}

bool validate_loaded_img(const LoadedRgbImage& img, std::string* err) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb_hwc.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3ULL) {
        set_err(err, "Invalid LoadedRgbImage dimensions or buffer length");
        return false;
    }
    for (float v : img.rgb_hwc) {
        if (!std::isfinite(v)) { set_err(err, "Non-finite pixel value in LoadedRgbImage"); return false; }
    }
    return true;
}

} // namespace

bool probe_image_dimensions_ffprobe(const std::string& img_path, int32_t& out_w, int32_t& out_h, std::string* err) {
    out_w = 0; out_h = 0;
    std::string input_arg;
    if (!validate_regular_image_path(img_path, input_arg, err)) return false;
    const std::vector<std::string> args = {
        kFfprobeBin, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
        "-show_entries",
        "format=format_name:stream=codec_name,codec_type,width,height:"
        "stream_tags=rotate:stream_side_data=rotation:frame_side_data=rotation",
        "-of", "default=noprint_wrappers=1", "-i", input_arg
    };
    std::vector<uint8_t> raw_out;
    std::string raw_err;
    int rc = -1;
    if (!run_process_capture(args, raw_out, raw_err, 65536, rc, err)) return false;
    if (rc != 0) {
        set_err(err, "ffprobe failed for '" + img_path + "': " + (raw_err.empty() ? "exit!=0" : raw_err));
        return false;
    }
    std::istringstream iss(std::string(reinterpret_cast<const char*>(raw_out.data()), raw_out.size()));
    std::string line, codec_type, codec_name, format_name;
    int64_t width = 0, height = 0;
    double rotation_deg = 0.0;
    bool has_rot = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        char* endp = nullptr;
        if (k == "width" && width <= 0) {
            if (const long long x = std::strtoll(v.c_str(), &endp, 10); endp != v.c_str() && x > 0) width = x;
        } else if (k == "height" && height <= 0) {
            if (const long long x = std::strtoll(v.c_str(), &endp, 10); endp != v.c_str() && x > 0) height = x;
        } else if ((k == "rotation" || k == "TAG:rotate") && !has_rot) {
            if (const double d = std::strtod(v.c_str(), &endp); endp != v.c_str() && std::isfinite(d)) {
                rotation_deg = d;
                has_rot = true;
            }
        } else if (k == "codec_type" && codec_type.empty()) codec_type = v;
        else if (k == "codec_name" && codec_name.empty()) codec_name = v;
        else if (k == "format_name" && format_name.empty()) format_name = v;
    }
    if (codec_type != "video" || is_pseudo_text_codec(format_name, codec_name) ||
        width <= 0 || height <= 0 || width > 32768 || height > 32768) {
        set_err(err, "File is not a valid raster image: " + img_path);
        return false;
    }
    if (has_rot && (std::llround(std::fabs(rotation_deg)) % 180 == 90)) std::swap(width, height);
    out_w = static_cast<int32_t>(width);
    out_h = static_cast<int32_t>(height);
    return true;
}

bool load_image_rgb_f32_ffmpeg(const std::string& img_path, LoadedRgbImage& out_img, std::string* err) {
    out_img = LoadedRgbImage{};
    int32_t w = 0, h = 0;
    if (!probe_image_dimensions_ffprobe(img_path, w, h, err)) return false;
    std::string input_arg;
    if (!validate_regular_image_path(img_path, input_arg, err)) return false;

    const size_t expected = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
    const std::vector<std::string> args = {
        kFfmpegBin, "-v", "error", "-i", input_arg,
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    };
    std::vector<uint8_t> raw_rgb;
    raw_rgb.reserve(expected);
    std::string raw_err;
    int rc = -1;
    if (!run_process_capture(args, raw_rgb, raw_err, expected + 64, rc, err)) return false;
    if (rc != 0) {
        set_err(err, "ffmpeg decode failed for '" + img_path + "': " + (raw_err.empty() ? "exit!=0" : raw_err));
        return false;
    }
    if (raw_rgb.size() != expected) {
        set_err(err, "RGB24 byte count mismatch: got " + std::to_string(raw_rgb.size()) +
                         ", expected " + std::to_string(expected));
        return false;
    }
    out_img.width = w;
    out_img.height = h;
    out_img.rgb_hwc.resize(expected);
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < expected; ++i) out_img.rgb_hwc[i] = static_cast<float>(raw_rgb[i]) * kInv255;
    return true;
}

bool resize_rgb_hwc_bilinear_f32(
    const float* src_hwc, int32_t src_w, int32_t src_h,
    int32_t dst_w, int32_t dst_h, std::vector<float>& out_hwc, std::string* err) {
    if (!src_hwc || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        set_err(err, "Invalid source or destination dimensions for bilinear resize");
        return false;
    }
    const size_t src_n = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL;
    for (size_t i = 0; i < src_n; ++i) {
        if (!std::isfinite(src_hwc[i])) { set_err(err, "Non-finite pixel in source RGB image"); return false; }
    }
    out_hwc.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3ULL);
    if (src_w == dst_w && src_h == dst_h) {
        std::copy(src_hwc, src_hwc + src_n, out_hwc.begin());
        return true;
    }
    struct Tap { int32_t i0, i1; float w0, w1; };
    auto make_taps = [](int32_t in_len, int32_t out_len) {
        std::vector<Tap> taps(static_cast<size_t>(out_len));
        const double sc = static_cast<double>(in_len) / static_cast<double>(out_len);
        for (int32_t o = 0; o < out_len; ++o) {
            const double idx = std::clamp(sc * (o + 0.5) - 0.5, 0.0, static_cast<double>(in_len - 1));
            const int32_t i0 = static_cast<int32_t>(std::floor(idx));
            const float w1 = static_cast<float>(idx - i0);
            taps[static_cast<size_t>(o)] = Tap{i0, std::min(i0 + 1, in_len - 1), 1.0f - w1, w1};
        }
        return taps;
    };
    const auto yt = make_taps(src_h, dst_h), xt = make_taps(src_w, dst_w);
    const size_t stride = static_cast<size_t>(src_w) * 3ULL;
    for (int32_t dy = 0; dy < dst_h; ++dy) {
        const auto& y = yt[static_cast<size_t>(dy)];
        const float *r0 = src_hwc + static_cast<size_t>(y.i0) * stride, *r1 = src_hwc + static_cast<size_t>(y.i1) * stride;
        float* dst = out_hwc.data() + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3ULL;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            const auto& x = xt[static_cast<size_t>(dx)];
            const float *p00 = r0 + x.i0 * 3, *p01 = r0 + x.i1 * 3, *p10 = r1 + x.i0 * 3, *p11 = r1 + x.i1 * 3;
            for (int c = 0; c < 3; ++c) {
                dst[dx * 3 + c] = y.w0 * (x.w0 * p00[c] + x.w1 * p01[c]) + y.w1 * (x.w0 * p10[c] + x.w1 * p11[c]);
            }
        }
    }
    return true;
}

bool resize_rgb_hwc_bilinear_f32(
    const LoadedRgbImage& src, int32_t dst_w, int32_t dst_h, LoadedRgbImage& out_img, std::string* err) {
    out_img = LoadedRgbImage{};
    if (!validate_loaded_img(src, err)) return false;
    if (!resize_rgb_hwc_bilinear_f32(src.rgb_hwc.data(), src.width, src.height, dst_w, dst_h, out_img.rgb_hwc, err)) return false;
    out_img.width = dst_w;
    out_img.height = dst_h;
    return true;
}

bool resize_rgb_hwc_lanczos_f32(
    const float* src_hwc, int32_t src_w, int32_t src_h,
    int32_t dst_w, int32_t dst_h, std::vector<float>& out_hwc, std::string* err) {
    if (!src_hwc || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        set_err(err, "Invalid source or destination dimensions for Lanczos resize");
        return false;
    }
    const size_t src_n = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL;
    for (size_t i = 0; i < src_n; ++i) {
        if (!std::isfinite(src_hwc[i])) { set_err(err, "Non-finite pixel in source RGB image"); return false; }
    }
    out_hwc.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3ULL);
    if (src_w == dst_w && src_h == dst_h) {
        std::copy(src_hwc, src_hwc + src_n, out_hwc.begin());
        return true;
    }

    struct LanczosSpan {
        int32_t k0 = 0;
        int32_t count = 0;
        size_t w_off = 0;
    };
    auto lanczos3 = [](double x) -> double {
        const double ax = std::fabs(x);
        if (ax < 1e-9) return 1.0;
        if (ax >= 3.0) return 0.0;
        constexpr double kPi = 3.14159265358979323846;
        const double px = kPi * x;
        return 3.0 * std::sin(px) * std::sin(px / 3.0) / (px * px);
    };
    auto build_axis_kernel = [&](int32_t in_len, int32_t out_len,
                                 std::vector<LanczosSpan>& spans,
                                 std::vector<float>& weights) {
        spans.resize(static_cast<size_t>(out_len));
        weights.clear();
        const double ratio = static_cast<double>(in_len) / static_cast<double>(out_len);
        const double fscale = std::max(1.0, ratio);
        const double inv_fscale = 1.0 / fscale;
        const double support = 3.0 * fscale;
        weights.reserve(static_cast<size_t>(out_len) * static_cast<size_t>(std::ceil(2.0 * support) + 3));
        for (int32_t o = 0; o < out_len; ++o) {
            const double center = (static_cast<double>(o) + 0.5) * ratio - 0.5;
            int32_t kmin = static_cast<int32_t>(std::floor(center - support + 1e-9));
            int32_t kmax = static_cast<int32_t>(std::ceil(center + support - 1e-9));
            if (kmax < kmin) kmin = kmax = static_cast<int32_t>(std::llround(center));
            const size_t w_start = weights.size();
            double wsum = 0.0;
            for (int32_t k = kmin; k <= kmax; ++k) {
                const double w = lanczos3((static_cast<double>(k) - center) * inv_fscale);
                weights.push_back(static_cast<float>(w));
                wsum += w;
            }
            const int32_t cnt = kmax - kmin + 1;
            if (std::fabs(wsum) > 1e-12) {
                const float inv_sum = static_cast<float>(1.0 / wsum);
                for (int32_t j = 0; j < cnt; ++j) {
                    weights[w_start + static_cast<size_t>(j)] *= inv_sum;
                }
            } else {
                weights.resize(w_start);
                kmin = std::clamp(static_cast<int32_t>(std::llround(center)), 0, in_len - 1);
                weights.push_back(1.0f);
                spans[static_cast<size_t>(o)] = LanczosSpan{kmin, 1, w_start};
                continue;
            }
            spans[static_cast<size_t>(o)] = LanczosSpan{kmin, cnt, w_start};
        }
    };

    std::vector<LanczosSpan> x_spans, y_spans;
    std::vector<float> x_weights, y_weights;
    build_axis_kernel(src_w, dst_w, x_spans, x_weights);
    build_axis_kernel(src_h, dst_h, y_spans, y_weights);

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3ULL, 0.0f);
    for (int32_t sy = 0; sy < src_h; ++sy) {
        const float* srow = src_hwc + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3ULL;
        float* trow = tmp.data() + static_cast<size_t>(sy) * static_cast<size_t>(dst_w) * 3ULL;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            const auto& sp = x_spans[static_cast<size_t>(dx)];
            const float* wp = x_weights.data() + sp.w_off;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
            for (int32_t j = 0; j < sp.count; ++j) {
                const int32_t sx = std::clamp(sp.k0 + j, 0, src_w - 1);
                const float w = wp[j];
                const float* p = srow + static_cast<size_t>(sx) * 3ULL;
                acc0 += w * p[0];
                acc1 += w * p[1];
                acc2 += w * p[2];
            }
            trow[dx * 3 + 0] = acc0;
            trow[dx * 3 + 1] = acc1;
            trow[dx * 3 + 2] = acc2;
        }
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3] clamped to [0, 1]
    const size_t tmp_stride = static_cast<size_t>(dst_w) * 3ULL;
    for (int32_t dy = 0; dy < dst_h; ++dy) {
        const auto& sp = y_spans[static_cast<size_t>(dy)];
        const float* wp = y_weights.data() + sp.w_off;
        float* drow = out_hwc.data() + static_cast<size_t>(dy) * tmp_stride;
        std::fill(drow, drow + tmp_stride, 0.0f);
        for (int32_t j = 0; j < sp.count; ++j) {
            const int32_t sy = std::clamp(sp.k0 + j, 0, src_h - 1);
            const float w = wp[j];
            const float* srow = tmp.data() + static_cast<size_t>(sy) * tmp_stride;
            for (size_t i = 0; i < tmp_stride; ++i) {
                drow[i] += w * srow[i];
            }
        }
        for (size_t i = 0; i < tmp_stride; ++i) {
            drow[i] = std::clamp(drow[i], 0.0f, 1.0f);
        }
    }
    return true;
}

bool resize_rgb_hwc_lanczos_f32(
    const LoadedRgbImage& src, int32_t dst_w, int32_t dst_h, LoadedRgbImage& out_img, std::string* err) {
    out_img = LoadedRgbImage{};
    if (!validate_loaded_img(src, err)) return false;
    if (!resize_rgb_hwc_lanczos_f32(src.rgb_hwc.data(), src.width, src.height, dst_w, dst_h, out_img.rgb_hwc, err)) return false;
    out_img.width = dst_w;
    out_img.height = dst_h;
    return true;
}

bool prepare_ref_image_for_video_vae(
    const LoadedRgbImage& img, int32_t target_w, int32_t target_h,
    std::vector<float>& out_nchw_neg1_1, int32_t& out_tw, int32_t& out_th, std::string* err) {
    out_nchw_neg1_1.clear(); out_tw = 0; out_th = 0;
    if (!validate_loaded_img(img, err)) return false;
    if (target_w <= 0 || target_h <= 0) { set_err(err, "Target resolution must be positive"); return false; }
    const auto [tw, th] = r9700::models::h3::compute_match_ref_size(img.width, img.height, target_w, target_h, 32);
    if (tw <= 0 || th <= 0) { set_err(err, "compute_match_ref_size returned non-positive dimensions"); return false; }
    std::vector<float> hwc;
    if (!resize_rgb_hwc_lanczos_f32(img.rgb_hwc.data(), img.width, img.height, tw, th, hwc, err)) return false;
    const size_t plane = static_cast<size_t>(tw) * static_cast<size_t>(th);
    out_nchw_neg1_1.resize(plane * 3ULL);
    for (size_t i = 0; i < plane; ++i) {
        const float r = hwc[i * 3 + 0] * 2.0f - 1.0f;
        const float g = hwc[i * 3 + 1] * 2.0f - 1.0f;
        const float b = hwc[i * 3 + 2] * 2.0f - 1.0f;
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
            out_nchw_neg1_1.clear();
            set_err(err, "Non-finite value produced in Video VAE normalized tensor");
            return false;
        }
        out_nchw_neg1_1[i] = r;
        out_nchw_neg1_1[plane + i] = g;
        out_nchw_neg1_1[2ULL * plane + i] = b;
    }
    out_tw = tw;
    out_th = th;
    return true;
}

bool prepare_ref_image_for_qwen3vl(
    const LoadedRgbImage& img, r9700::codecs::qwen3vl::QwenVisionPatchOutput& out_patch, std::string* err) {
    out_patch = {};
    if (!validate_loaded_img(img, err)) return false;
    try {
        out_patch = r9700::codecs::qwen3vl::preprocess_qwen3vl_image(img.rgb_hwc.data(), img.height, img.width, 3);
    } catch (const std::exception& e) {
        set_err(err, std::string("preprocess_qwen3vl_image threw: ") + e.what());
        return false;
    }
    if (out_patch.merged_tokens <= 0 || out_patch.grid_t <= 0 ||
        out_patch.grid_h <= 0 || out_patch.grid_w <= 0 || out_patch.flatten_patches.empty()) {
        set_err(err, "preprocess_qwen3vl_image returned empty or non-positive grid");
        return false;
    }
    for (float v : out_patch.flatten_patches) {
        if (!std::isfinite(v)) { set_err(err, "Non-finite value in Qwen3-VL flatten_patches"); return false; }
    }
    return true;
}

} // namespace r9700::video_vae
