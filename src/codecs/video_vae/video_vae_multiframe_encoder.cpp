#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <sstream>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace r9700::video_vae {
namespace {

constexpr const char* kFfprobeBin = "/usr/bin/ffprobe";
constexpr const char* kFfmpegBin = "/usr/bin/ffmpeg";
constexpr size_t kMaxDecodedVideoBytes = 1024ULL * 1024ULL * 1024ULL; // 1 GB raw RGB24 cap
constexpr std::array<float, 3> kImgMean = {0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kImgStd = {0.229f, 0.224f, 0.225f};

struct SpatialPad2D {
    int32_t left = 0;
    int32_t right = 0;
    int32_t top = 0;
    int32_t bottom = 0;
};

inline bool fail(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
    return false;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | ((mant & 0x03FFu) << 13));
    }
    return std::bit_cast<float>(sign | (exp == 31u ? 0x7F800000u : ((exp + 112u) << 23)) | (mant << 13));
}

inline float read_elem_f32(const void* ptr, DType dt, size_t idx) noexcept {
    if (dt == DType::F32) return static_cast<const float*>(ptr)[idx];
    if (dt == DType::F16) return fp16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dt == DType::BF16) return std::bit_cast<float>(uint32_t(static_cast<const uint16_t*>(ptr)[idx]) << 16);
    return dt == DType::F64 ? static_cast<float>(static_cast<const double*>(ptr)[idx]) : 0.0f;
}

inline bool is_float_dtype(DType dt) noexcept {
    return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32 || dt == DType::F64;
}

inline bool has_forbidden_quant(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const char* tok : {"int4", "fp4", "nf4", "awq", "gptq"}) {
        if (s.find(tok) != std::string::npos) return true;
    }
    return false;
}

inline int32_t reflect_coord(int32_t idx, int32_t len) noexcept {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        idx = (idx < 0) ? -idx : (2 * (len - 1) - idx);
    }
    return idx;
}

template <typename Fn>
void parallel_for_1d(int32_t total, int32_t num_threads, Fn&& fn) {
    if (total <= 0) return;
    const int32_t nt = std::clamp(num_threads, 1, std::max(1, std::min(12, total)));
    const int32_t chunk = (total + nt - 1) / nt;
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int32_t t = 1; t < nt; ++t) {
        const int32_t b = t * chunk;
        if (b < total) {
            const int32_t e = std::min(total, (t + 1) * chunk);
            pool.emplace_back([&, b, e]() { fn(b, e); });
        }
    }
    fn(0, std::min(total, chunk));
    for (auto& th : pool) th.join();
}

bool validate_regular_video_path(const std::string& path, std::string& out_abs, std::string* err) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        return fail(err, "Video path is empty or contains NUL byte");
    }
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!std::filesystem::exists(p, ec) || ec || !std::filesystem::is_regular_file(p, ec) || ec) {
        return fail(err, "Regular video file not found: " + path);
    }
    const auto abs_p = std::filesystem::absolute(p, ec);
    out_abs = ec ? path : abs_p.string();
    return true;
}

bool run_process_capture(
    const std::vector<std::string>& args,
    std::vector<uint8_t>& out_stdout,
    std::string& out_stderr,
    size_t max_stdout_bytes,
    int& out_exit_code,
    std::string* err) {
    out_stdout.clear();
    out_stderr.clear();
    out_exit_code = -1;

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) {
        return fail(err, std::string("pipe(stdout) failed: ") + std::strerror(errno));
    }
    if (pipe(err_pipe) != 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        return fail(err, std::string("pipe(stderr) failed: ") + std::strerror(errno));
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        return fail(err, std::string("fork() failed: ") + std::strerror(errno));
    }
    if (pid == 0) {
        if (const int dn = open("/dev/null", O_RDONLY); dn >= 0) {
            dup2(dn, STDIN_FILENO);
            close(dn);
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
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

    bool out_open = true;
    bool err_open = true;
    bool overflow = false;
    std::array<uint8_t, 32768> buf{};
    while (out_open || err_open) {
        std::array<pollfd, 2> pfds{{{
            out_open ? out_pipe[0] : -1, POLLIN, 0
        }, {
            err_open ? err_pipe[0] : -1, POLLIN, 0
        }}};
        if (poll(pfds.data(), pfds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_open && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = read(out_pipe[0], buf.data(), buf.size());
            if (n > 0) {
                const size_t un = static_cast<size_t>(n);
                if (out_stdout.size() + un <= max_stdout_bytes) {
                    out_stdout.insert(out_stdout.end(), buf.data(), buf.data() + un);
                } else {
                    overflow = true;
                }
            } else if (n == 0 || errno != EINTR) {
                out_open = false;
            }
        }
        if (err_open && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = read(err_pipe[0], buf.data(), buf.size());
            if (n > 0) {
                if (out_stderr.size() < 8192) {
                    out_stderr.append(reinterpret_cast<const char*>(buf.data()), static_cast<size_t>(n));
                }
            } else if (n == 0 || errno != EINTR) {
                err_open = false;
            }
        }
    }
    close(out_pipe[0]);
    close(err_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return fail(err, std::string("waitpid() failed: ") + std::strerror(errno));
    }
    if (overflow) return fail(err, "Decoded video stream exceeded maximum byte budget");
    if (!WIFEXITED(status)) return fail(err, "Subprocess terminated by signal");
    out_exit_code = WEXITSTATUS(status);
    return true;
}

bool is_pseudo_text_codec(const std::string& fmt, const std::string& codec) {
    return fmt == "tty" || codec == "ansi" || codec == "bintext" || codec == "xbin" || codec == "idf";
}

bool probe_video_dimensions_ffprobe(const std::string& abs_path, int32_t& out_w, int32_t& out_h, std::string* err) {
    out_w = 0;
    out_h = 0;
    const std::vector<std::string> args = {
        kFfprobeBin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "format=format_name:stream=codec_name,width,height:stream_tags=rotate:stream_side_data=rotation",
        "-of", "default=noprint_wrappers=1",
        abs_path
    };
    std::vector<uint8_t> out_bytes;
    std::string err_str;
    int exit_code = -1;
    if (!run_process_capture(args, out_bytes, err_str, 65536, exit_code, err)) return false;
    if (exit_code != 0) {
        return fail(err, "ffprobe failed on video (exit " + std::to_string(exit_code) + "): " + err_str);
    }
    const std::string text(reinterpret_cast<const char*>(out_bytes.data()), out_bytes.size());
    std::istringstream iss(text);
    std::string line;
    std::string fmt_name;
    std::string codec_name;
    int32_t w = 0;
    int32_t h = 0;
    int32_t rotation = 0;
    bool has_side_rot = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq);
        const std::string v = line.substr(eq + 1);
        if (k == "format_name") fmt_name = v;
        else if (k == "codec_name") codec_name = v;
        else if (k == "width") w = std::atoi(v.c_str());
        else if (k == "height") h = std::atoi(v.c_str());
        else if (k == "rotation") {
            char* endp = nullptr;
            const double d = std::strtod(v.c_str(), &endp);
            if (endp != v.c_str() && std::isfinite(d)) {
                rotation = static_cast<int32_t>(std::lround(d));
                has_side_rot = true;
            }
        } else if (k == "TAG:rotate" && !has_side_rot) {
            char* endp = nullptr;
            const double d = std::strtod(v.c_str(), &endp);
            if (endp != v.c_str() && std::isfinite(d)) {
                rotation = static_cast<int32_t>(std::lround(d));
            }
        }
    }
    if (is_pseudo_text_codec(fmt_name, codec_name)) {
        return fail(err, "Rejected non-video text stream format/codec: " + fmt_name + "/" + codec_name);
    }
    if (w <= 0 || h <= 0) {
        return fail(err, "ffprobe could not determine valid positive video dimensions");
    }
    const int32_t rot_mod = ((rotation % 360) + 360) % 360;
    if (rot_mod == 90 || rot_mod == 270) std::swap(w, h);
    out_w = w;
    out_h = h;
    return true;
}

bool parse_json_floats(const std::string& json, const std::string& key, std::vector<float>& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto lb = (kp == std::string::npos) ? std::string::npos : json.find('[', kp);
    const auto rb = (lb == std::string::npos) ? std::string::npos : json.find(']', lb);
    if (rb == std::string::npos) return false;
    out.clear();
    for (const char *cur = json.c_str() + lb + 1, *end = json.c_str() + rb; cur < end;) {
        while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        out.push_back(std::strtof(cur, &next));
        if (next == cur) return false;
        cur = next;
    }
    return !out.empty();
}

bool parse_json_ints(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto lb = (kp == std::string::npos) ? std::string::npos : json.find('[', kp);
    const auto rb = (lb == std::string::npos) ? std::string::npos : json.find(']', lb);
    if (rb == std::string::npos) return false;
    out.clear();
    for (const char *cur = json.c_str() + lb + 1, *end = json.c_str() + rb; cur < end;) {
        while (cur < end && (std::isspace(static_cast<unsigned char>(*cur)) || *cur == ',')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        const long v = std::strtol(cur, &next, 10);
        if (next == cur) return false;
        out.push_back(static_cast<int32_t>(v));
        cur = next;
    }
    return !out.empty();
}

bool parse_json_int_scalar(const std::string& json, const std::string& key, int32_t& out) {
    const auto kp = json.find("\"" + key + "\"");
    const auto colon = (kp == std::string::npos) ? std::string::npos : json.find(':', kp);
    if (colon == std::string::npos) return false;
    const char* cur = json.c_str() + colon + 1;
    while (*cur && std::isspace(static_cast<unsigned char>(*cur))) ++cur;
    char* next = nullptr;
    const long v = std::strtol(cur, &next, 10);
    if (next == cur) return false;
    out = static_cast<int32_t>(v);
    return true;
}

bool load_vec1d(const SafetensorsMmap& st, const std::string& key, std::vector<float>& out, std::string* err) {
    if (!st.has(key)) return fail(err, "Missing 1D tensor: " + key);
    const auto& e = st.at(key);
    if (e.shape.size() != 1 || e.shape[0] <= 0 || !is_float_dtype(e.dtype)) {
        return fail(err, "Invalid 1D float tensor: " + key);
    }
    out.resize(static_cast<size_t>(e.shape[0]));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = read_elem_f32(e.host_ptr, e.dtype, i);
    }
    return true;
}

// TemporalIsolatedGroupNorm(num_groups=32, eps=1e-6) + SiLU on [C, T, H, W]:
// statistics are computed independently per frame t in [0, T) and group g in [0, 32).
bool temporal_isolated_group_norm_silu_f32(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int32_t channels,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    int32_t num_groups,
    float eps,
    int32_t num_threads) {
    if (!input || !gamma || !beta || !output || channels <= 0 || num_frames <= 0 ||
        height <= 0 || width <= 0 || num_groups <= 0 || (channels % num_groups) != 0) {
        return false;
    }
    const int32_t cpg = channels / num_groups;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t thw = static_cast<size_t>(num_frames) * hw;
    const double inv_n = 1.0 / static_cast<double>(static_cast<size_t>(cpg) * hw);
    const int32_t total_jobs = num_frames * num_groups;

    parallel_for_1d(total_jobs, num_threads, [&](int32_t j0, int32_t j1) {
        for (int32_t j = j0; j < j1; ++j) {
            const int32_t t = j / num_groups;
            const int32_t g = j % num_groups;
            const int32_t cb = g * cpg;
            double sum = 0.0;
            double sq = 0.0;
            for (int32_t c = 0; c < cpg; ++c) {
                const float* sp = input + static_cast<size_t>(cb + c) * thw + static_cast<size_t>(t) * hw;
                for (size_t i = 0; i < hw; ++i) {
                    const double v = static_cast<double>(sp[i]);
                    sum += v;
                    sq += v * v;
                }
            }
            const double mean = sum * inv_n;
            const double var = std::max(0.0, sq * inv_n - mean * mean);
            const float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
            const float mean_f = static_cast<float>(mean);
            for (int32_t c = 0; c < cpg; ++c) {
                const int32_t ch = cb + c;
                const float sc = gamma[ch] * inv_std;
                const float sh = beta[ch] - mean_f * sc;
                const float* sp = input + static_cast<size_t>(ch) * thw + static_cast<size_t>(t) * hw;
                float* dp = output + static_cast<size_t>(ch) * thw + static_cast<size_t>(t) * hw;
                for (size_t i = 0; i < hw; ++i) {
                    const float nv = sp[i] * sc + sh;
                    dp[i] = nv / (1.0f + std::exp(-nv));
                }
            }
        }
    });
    return true;
}

struct NormLayer3D {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t channels = 0;
};

struct CausalConv3dLayer {
    std::vector<float> weight; // [out_ch, in_ch * k_t * k_h * k_w]
    std::vector<float> bias;   // [out_ch]
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t k_t = 1;
    int32_t k_h = 1;
    int32_t k_w = 1;
    int32_t stride_t = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t pad_t = 0;
    SpatialPad2D spatial_pad{};
};

struct ResBlock3D {
    bool is_shortcut_only = false;
    bool has_nin_shortcut = false;
    NormLayer3D norm1;
    NormLayer3D norm2;
    CausalConv3dLayer conv1;
    CausalConv3dLayer conv2;
    CausalConv3dLayer nin_shortcut;
};

struct DownLevel3D {
    std::vector<ResBlock3D> blocks;
    bool has_downsample = false;
    CausalConv3dLayer downsample;
};

// Multi-frame CausalConv3d on [in_ch, in_t, in_h, in_w] -> [out_ch, out_t, out_h, out_w]
// - Spatial padding: reflect mode with spatial_pad (left, right, top, bottom)
// - Temporal padding: front-only causal zeros (2 * pad_t on front, 0 on back).
//   Note: for in_t == 1 and k_t == 3 (pad_t == 1), front = 2 zeros gives T_padded = 3,
//   so out_t = (3 - 3)/stride_t + 1 = 1 and only tap kt = 2 contributes, matching autopad="causal_zero".
bool run_causal_conv3d_f32(
    const CausalConv3dLayer& cl,
    const float* input,
    int32_t in_t,
    int32_t in_h,
    int32_t in_w,
    std::vector<float>& output,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    int32_t num_threads) {
    if (!input || in_t <= 0 || in_h <= 0 || in_w <= 0) return false;
    const int32_t front_t = 2 * cl.pad_t;
    const int32_t t_num = in_t + front_t - cl.k_t;
    const int32_t h_num = in_h + cl.spatial_pad.top + cl.spatial_pad.bottom - cl.k_h;
    const int32_t w_num = in_w + cl.spatial_pad.left + cl.spatial_pad.right - cl.k_w;
    if (t_num < 0 || h_num < 0 || w_num < 0) return false;

    out_t = t_num / cl.stride_t + 1;
    out_h = h_num / cl.stride_h + 1;
    out_w = w_num / cl.stride_w + 1;
    const int32_t out_hw = out_h * out_w;
    const int32_t out_thw = out_t * out_hw;
    output.resize(static_cast<size_t>(cl.out_ch) * static_cast<size_t>(out_thw));

    const int32_t K = cl.in_ch * cl.k_t * cl.k_h * cl.k_w;
    constexpr int32_t kTN = 32;
    constexpr int32_t kBatchTiles = 8; // 256 output voxels per batch -> bounded ~28MB im2col buffer
    constexpr int32_t kBatchVoxels = kBatchTiles * kTN;

    // Precompute reflected spatial coordinate lookup tables
    std::vector<int32_t> y_lut(static_cast<size_t>(out_h) * static_cast<size_t>(cl.k_h));
    for (int32_t oh = 0; oh < out_h; ++oh) {
        for (int32_t kh = 0; kh < cl.k_h; ++kh) {
            y_lut[static_cast<size_t>(oh * cl.k_h + kh)] =
                reflect_coord(oh * cl.stride_h - cl.spatial_pad.top + kh, in_h);
        }
    }
    std::vector<int32_t> x_lut(static_cast<size_t>(out_w) * static_cast<size_t>(cl.k_w));
    for (int32_t ow = 0; ow < out_w; ++ow) {
        for (int32_t kw = 0; kw < cl.k_w; ++kw) {
            x_lut[static_cast<size_t>(ow * cl.k_w + kw)] =
                reflect_coord(ow * cl.stride_w - cl.spatial_pad.left + kw, in_w);
        }
    }

    const size_t in_hw = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    const size_t in_thw = static_cast<size_t>(in_t) * in_hw;
    const int32_t khw = cl.k_h * cl.k_w;
    const int32_t kthw = cl.k_t * khw;

    std::vector<float> col_batch(static_cast<size_t>(kBatchTiles) * static_cast<size_t>(K) * static_cast<size_t>(kTN), 0.0f);

    for (int32_t v_base = 0; v_base < out_thw; v_base += kBatchVoxels) {
        const int32_t v_count = std::min(kBatchVoxels, out_thw - v_base);
        const int32_t cur_tiles = (v_count + kTN - 1) / kTN;

        // 1. Pack im2col for [v_base, v_base + v_count) in layout [cur_tiles, K, kTN]
        parallel_for_1d(cl.in_ch, num_threads, [&](int32_t ic0, int32_t ic1) {
            for (int32_t ti = 0; ti < cur_tiles; ++ti) {
                const int32_t tile_v0 = v_base + ti * kTN;
                const int32_t valid_s = std::min(kTN, out_thw - tile_v0);
                int32_t ot_s[kTN], oh_s[kTN], ow_s[kTN];
                for (int32_t s = 0; s < valid_s; ++s) {
                    const int32_t idx = tile_v0 + s;
                    ot_s[s] = idx / out_hw;
                    const int32_t rem = idx % out_hw;
                    oh_s[s] = rem / out_w;
                    ow_s[s] = rem % out_w;
                }
                float* tile_col = col_batch.data() + static_cast<size_t>(ti) * static_cast<size_t>(K) * static_cast<size_t>(kTN);
                for (int32_t ic = ic0; ic < ic1; ++ic) {
                    const float* in_ic = input + static_cast<size_t>(ic) * in_thw;
                    for (int32_t kt = 0; kt < cl.k_t; ++kt) {
                        for (int32_t kh = 0; kh < cl.k_h; ++kh) {
                            for (int32_t kw = 0; kw < cl.k_w; ++kw) {
                                const int32_t k_idx = ic * kthw + kt * khw + kh * cl.k_w + kw;
                                float* dst = tile_col + static_cast<size_t>(k_idx) * static_cast<size_t>(kTN);
                                for (int32_t s = 0; s < valid_s; ++s) {
                                    const int32_t it = ot_s[s] * cl.stride_t - front_t + kt;
                                    if (it < 0 || it >= in_t) {
                                        dst[s] = 0.0f;
                                    } else {
                                        const int32_t iy = y_lut[static_cast<size_t>(oh_s[s] * cl.k_h + kh)];
                                        const int32_t ix = x_lut[static_cast<size_t>(ow_s[s] * cl.k_w + kw)];
                                        dst[s] = in_ic[static_cast<size_t>(it) * in_hw + static_cast<size_t>(iy) * static_cast<size_t>(in_w) + static_cast<size_t>(ix)];
                                    }
                                }
                                for (int32_t s = valid_s; s < kTN; ++s) dst[s] = 0.0f;
                            }
                        }
                    }
                }
            }
        });

        // 2. Register-blocked GEMM over output channels
        parallel_for_1d(cl.out_ch, num_threads, [&](int32_t oc0, int32_t oc1) {
            for (int32_t oc = oc0; oc < oc1; ++oc) {
                const float* w_row = cl.weight.data() + static_cast<size_t>(oc) * static_cast<size_t>(K);
                const float b0 = cl.bias[static_cast<size_t>(oc)];
                float* out_oc = output.data() + static_cast<size_t>(oc) * static_cast<size_t>(out_thw);
                for (int32_t ti = 0; ti < cur_tiles; ++ti) {
                    alignas(32) float acc[kTN];
                    std::fill_n(acc, kTN, b0);
                    const float* col = col_batch.data() + static_cast<size_t>(ti) * static_cast<size_t>(K) * static_cast<size_t>(kTN);
                    for (int32_t k = 0; k < K; ++k) {
                        const float wk = w_row[k];
                        const float* ck = col + static_cast<size_t>(k) * static_cast<size_t>(kTN);
                        for (int32_t s = 0; s < kTN; ++s) {
                            acc[s] += wk * ck[s];
                        }
                    }
                    const int32_t tile_v0 = v_base + ti * kTN;
                    const int32_t valid_s = std::min(kTN, out_thw - tile_v0);
                    std::memcpy(out_oc + tile_v0, acc, static_cast<size_t>(valid_s) * sizeof(float));
                }
            }
        });
    }
    return true;
}

void split_spatial_tiles(
    int32_t input_len,
    int32_t tile_size,
    int32_t tile_overlap_min,
    int32_t vae_ratio,
    std::vector<int32_t>& starts,
    std::vector<int32_t>& lens,
    std::vector<int32_t>& overlaps) {
    if (tile_size >= input_len) {
        starts = {0};
        lens = {input_len};
        overlaps.clear();
        return;
    }
    int32_t n = (input_len + tile_size - 1) / tile_size;
    int32_t rem = 0;
    while (true) {
        overlaps.assign(static_cast<size_t>(n - 1), tile_overlap_min);
        rem = tile_size * n - (n - 1) * tile_overlap_min - input_len;
        if (rem < 0) ++n;
        else break;
    }
    const int32_t rem_units = rem / vae_ratio;
    for (int32_t i = 0; i < rem_units; ++i) {
        overlaps[static_cast<size_t>(i % (n - 1))] += vae_ratio;
    }
    starts.assign(1, 0);
    for (int32_t i = 0; i < n - 1; ++i) {
        starts.push_back(starts.back() + tile_size - overlaps[static_cast<size_t>(i)]);
    }
    lens.assign(static_cast<size_t>(n), tile_size);
}

} // namespace

bool load_video_frames_rgb_f32_ffmpeg(
    const std::string& path,
    double target_fps,
    int32_t max_frames,
    std::vector<float>& out_frames_thwc,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    std::string* err) {
    out_frames_thwc.clear();
    out_t = 0;
    out_h = 0;
    out_w = 0;
    if (!(target_fps > 0.0) || !std::isfinite(target_fps)) {
        return fail(err, "target_fps must be finite and > 0");
    }
    if (max_frames <= 0) {
        return fail(err, "max_frames must be > 0");
    }
    std::string abs_path;
    if (!validate_regular_video_path(path, abs_path, err)) return false;

    int32_t w = 0;
    int32_t h = 0;
    if (!probe_video_dimensions_ffprobe(abs_path, w, h, err)) return false;

    char fps_buf[64];
    std::snprintf(fps_buf, sizeof(fps_buf), "fps=%.8g", target_fps);

    const size_t frame_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
    const size_t max_bytes = std::min(kMaxDecodedVideoBytes, frame_bytes * static_cast<size_t>(max_frames));
    if (max_bytes < frame_bytes) {
        return fail(err, "Single video frame exceeds maximum byte budget");
    }

    const std::vector<std::string> args = {
        kFfmpegBin,
        "-nostdin",
        "-v", "error",
        "-i", abs_path,
        "-an",
        "-sn",
        "-dn",
        "-vf", std::string(fps_buf),
        "-frames:v", std::to_string(max_frames),
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1"
    };
    std::vector<uint8_t> raw_bytes;
    std::string stderr_str;
    int exit_code = -1;
    if (!run_process_capture(args, raw_bytes, stderr_str, max_bytes, exit_code, err)) return false;
    if (exit_code != 0) {
        return fail(err, "ffmpeg video decode failed (exit " + std::to_string(exit_code) + "): " + stderr_str);
    }
    if (raw_bytes.empty() || (raw_bytes.size() % frame_bytes) != 0) {
        return fail(err, "ffmpeg produced empty or misaligned RGB24 video byte stream");
    }
    const int32_t decoded_frames = static_cast<int32_t>(raw_bytes.size() / frame_bytes);
    out_t = decoded_frames;
    out_h = h;
    out_w = w;
    out_frames_thwc.resize(raw_bytes.size());
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < raw_bytes.size(); ++i) {
        out_frames_thwc[i] = static_cast<float>(raw_bytes[i]) * kInv255;
    }
    return true;
}

bool pack_thwc_01_to_ncthw_neg1_1(
    const float* frames_thwc_01,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<float>& out_ncthw_neg1_1,
    std::string* err) {
    out_ncthw_neg1_1.clear();
    if (!frames_thwc_01 || num_frames <= 0 || height <= 0 || width <= 0) {
        return fail(err, "Invalid dimensions for pack_thwc_01_to_ncthw_neg1_1");
    }
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t thw = static_cast<size_t>(num_frames) * hw;
    out_ncthw_neg1_1.resize(3ULL * thw);
    for (int32_t t = 0; t < num_frames; ++t) {
        const float* src_t = frames_thwc_01 + static_cast<size_t>(t) * hw * 3ULL;
        for (size_t p = 0; p < hw; ++p) {
            for (int32_t c = 0; c < 3; ++c) {
                const float v = src_t[p * 3ULL + static_cast<size_t>(c)];
                if (!std::isfinite(v)) {
                    out_ncthw_neg1_1.clear();
                    return fail(err, "Non-finite pixel in frames_thwc_01");
                }
                out_ncthw_neg1_1[static_cast<size_t>(c) * thw + static_cast<size_t>(t) * hw + p] = v * 2.0f - 1.0f;
            }
        }
    }
    return true;
}

struct VideoVaeMultiFrameEncoderCpu::Impl {
    bool loaded = false;
    VideoVaeMultiFrameSchema schema{};
    CausalConv3dLayer conv_in{};
    std::vector<DownLevel3D> levels{};
    NormLayer3D norm_out{};
    CausalConv3dLayer conv_out{};
    CausalConv3dLayer quant_conv{};

    bool encode_tile_moments(
        const float* norm_ncthw,
        int32_t in_t,
        int32_t in_h,
        int32_t in_w,
        int32_t threads,
        std::vector<float>& out_moments,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w) const {
        int32_t cur_c = schema.in_channels;
        int32_t cur_t = in_t;
        int32_t cur_h = in_h;
        int32_t cur_w = in_w;
        std::vector<float> cur, tmp1, tmp2, sc;
        int32_t nt = 0, nh = 0, nw = 0;

        if (!run_causal_conv3d_f32(conv_in, norm_ncthw, cur_t, cur_h, cur_w, cur, nt, nh, nw, threads)) {
            return false;
        }
        cur_c = conv_in.out_ch;
        cur_t = nt;
        cur_h = nh;
        cur_w = nw;

        for (const auto& dl : levels) {
            for (const auto& rb : dl.blocks) {
                if (rb.is_shortcut_only) {
                    if (rb.has_nin_shortcut) {
                        if (!run_causal_conv3d_f32(rb.nin_shortcut, cur.data(), cur_t, cur_h, cur_w, tmp1, nt, nh, nw, threads)) {
                            return false;
                        }
                        cur.swap(tmp1);
                        cur_c = rb.nin_shortcut.out_ch;
                        cur_t = nt;
                        cur_h = nh;
                        cur_w = nw;
                    }
                    continue;
                }
                tmp1.resize(cur.size());
                if (!temporal_isolated_group_norm_silu_f32(
                        cur.data(), rb.norm1.weight.data(), rb.norm1.bias.data(), tmp1.data(),
                        cur_c, cur_t, cur_h, cur_w, 32, 1e-6f, threads)) {
                    return false;
                }
                int32_t c1_t = 0, c1_h = 0, c1_w = 0;
                if (!run_causal_conv3d_f32(rb.conv1, tmp1.data(), cur_t, cur_h, cur_w, tmp2, c1_t, c1_h, c1_w, threads)) {
                    return false;
                }
                const int32_t mid_c = rb.conv1.out_ch;
                if (rb.has_nin_shortcut) {
                    int32_t sc_t = 0, sc_h = 0, sc_w = 0;
                    if (!run_causal_conv3d_f32(rb.nin_shortcut, cur.data(), cur_t, cur_h, cur_w, sc, sc_t, sc_h, sc_w, threads)) {
                        return false;
                    }
                }
                if (!temporal_isolated_group_norm_silu_f32(
                        tmp2.data(), rb.norm2.weight.data(), rb.norm2.bias.data(), tmp2.data(),
                        mid_c, c1_t, c1_h, c1_w, 32, 1e-6f, threads)) {
                    return false;
                }
                int32_t c2_t = 0, c2_h = 0, c2_w = 0;
                if (!run_causal_conv3d_f32(rb.conv2, tmp2.data(), c1_t, c1_h, c1_w, tmp1, c2_t, c2_h, c2_w, threads)) {
                    return false;
                }
                const float* sc_ptr = rb.has_nin_shortcut ? sc.data() : cur.data();
                for (size_t i = 0; i < tmp1.size(); ++i) {
                    tmp1[i] += sc_ptr[i];
                }
                cur.swap(tmp1);
                cur_c = rb.conv2.out_ch;
                cur_t = c2_t;
                cur_h = c2_h;
                cur_w = c2_w;
            }
            if (dl.has_downsample) {
                if (!run_causal_conv3d_f32(dl.downsample, cur.data(), cur_t, cur_h, cur_w, tmp1, nt, nh, nw, threads)) {
                    return false;
                }
                cur.swap(tmp1);
                cur_c = dl.downsample.out_ch;
                cur_t = nt;
                cur_h = nh;
                cur_w = nw;
            }
        }

        tmp1.resize(cur.size());
        if (!temporal_isolated_group_norm_silu_f32(
                cur.data(), norm_out.weight.data(), norm_out.bias.data(), tmp1.data(),
                cur_c, cur_t, cur_h, cur_w, 32, 1e-6f, threads)) {
            return false;
        }
        if (!run_causal_conv3d_f32(conv_out, tmp1.data(), cur_t, cur_h, cur_w, cur, nt, nh, nw, threads)) {
            return false;
        }
        cur_c = conv_out.out_ch;
        cur_t = nt;
        cur_h = nh;
        cur_w = nw;

        if (schema.has_quant_conv) {
            if (!run_causal_conv3d_f32(quant_conv, cur.data(), cur_t, cur_h, cur_w, out_moments, nt, nh, nw, threads)) {
                return false;
            }
            out_c = quant_conv.out_ch;
            out_t = nt;
            out_h = nh;
            out_w = nw;
        } else {
            out_moments.swap(cur);
            out_c = cur_c;
            out_t = cur_t;
            out_h = cur_h;
            out_w = cur_w;
        }
        return true;
    }

    bool adaptive_encode_clip(
        const float* norm_ncthw,
        int32_t in_t,
        int32_t in_h,
        int32_t in_w,
        bool use_tiling,
        int32_t threads,
        std::vector<float>& out_moments,
        int32_t& out_c,
        int32_t& out_t,
        int32_t& out_h,
        int32_t& out_w) const {
        const int32_t ratio = schema.spatial_downsample_factor;
        if (!use_tiling || (in_h <= schema.tile_size && in_w <= schema.tile_size)) {
            return encode_tile_moments(norm_ncthw, in_t, in_h, in_w, threads, out_moments, out_c, out_t, out_h, out_w);
        }

        std::vector<int32_t> ys, yl, yo, xs, xl, xo;
        split_spatial_tiles(in_h, schema.tile_size, schema.tile_overlap_min, ratio, ys, yl, yo);
        split_spatial_tiles(in_w, schema.tile_size, schema.tile_overlap_min, ratio, xs, xl, xo);
        const int32_t ny = static_cast<int32_t>(ys.size());
        const int32_t nx = static_cast<int32_t>(xs.size());

        std::vector<std::vector<float>> tiles(static_cast<size_t>(ny * nx));
        std::vector<int32_t> tile_th(static_cast<size_t>(ny * nx), 0);
        std::vector<int32_t> tile_tw(static_cast<size_t>(ny * nx), 0);
        int32_t m_ch = 0;
        int32_t m_t = 0;

        const size_t in_hw = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        const size_t in_thw = static_cast<size_t>(in_t) * in_hw;

        for (int32_t iy = 0; iy < ny; ++iy) {
            for (int32_t ix = 0; ix < nx; ++ix) {
                const int32_t sub_h = yl[static_cast<size_t>(iy)];
                const int32_t sub_w = xl[static_cast<size_t>(ix)];
                std::vector<float> sub_in(static_cast<size_t>(schema.in_channels) * static_cast<size_t>(in_t) * static_cast<size_t>(sub_h) * static_cast<size_t>(sub_w));
                for (int32_t c = 0; c < schema.in_channels; ++c) {
                    for (int32_t t = 0; t < in_t; ++t) {
                        const float* src_plane = norm_ncthw + static_cast<size_t>(c) * in_thw + static_cast<size_t>(t) * in_hw;
                        float* dst_plane = sub_in.data() + (static_cast<size_t>(c) * static_cast<size_t>(in_t) + static_cast<size_t>(t)) * static_cast<size_t>(sub_h * sub_w);
                        for (int32_t r = 0; r < sub_h; ++r) {
                            std::memcpy(
                                dst_plane + static_cast<size_t>(r * sub_w),
                                src_plane + static_cast<size_t>((ys[static_cast<size_t>(iy)] + r) * in_w + xs[static_cast<size_t>(ix)]),
                                static_cast<size_t>(sub_w) * sizeof(float));
                        }
                    }
                }
                int32_t tc = 0, tt = 0, th = 0, tw = 0;
                const size_t idx = static_cast<size_t>(iy * nx + ix);
                if (!encode_tile_moments(sub_in.data(), in_t, sub_h, sub_w, threads, tiles[idx], tc, tt, th, tw)) {
                    return false;
                }
                m_ch = tc;
                m_t = tt;
                tile_th[idx] = th;
                tile_tw[idx] = tw;
            }
        }

        const int32_t lh = in_h / ratio;
        const int32_t lw = in_w / ratio;
        out_c = m_ch;
        out_t = m_t;
        out_h = lh;
        out_w = lw;
        out_moments.assign(static_cast<size_t>(m_ch) * static_cast<size_t>(m_t) * static_cast<size_t>(lh) * static_cast<size_t>(lw), 0.0f);

        const int32_t ct_planes = m_ch * m_t;
        for (int32_t iy = 0; iy < ny; ++iy) {
            const int32_t ty0 = ys[static_cast<size_t>(iy)] / ratio;
            const int32_t o_top = (iy > 0) ? (yo[static_cast<size_t>(iy - 1)] / ratio) : 0;
            const int32_t o_bot = (iy + 1 < ny) ? (yo[static_cast<size_t>(iy)] / ratio) : 0;
            for (int32_t ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(iy * nx + ix);
                const int32_t th = tile_th[idx];
                const int32_t tw = tile_tw[idx];
                const int32_t tx0 = xs[static_cast<size_t>(ix)] / ratio;
                const int32_t o_left = (ix > 0) ? (xo[static_cast<size_t>(ix - 1)] / ratio) : 0;
                const int32_t o_right = (ix + 1 < nx) ? (xo[static_cast<size_t>(ix)] / ratio) : 0;
                std::vector<float> cur = tiles[idx];

                if (iy > 0 && o_top > 0) {
                    const size_t top_idx = static_cast<size_t>((iy - 1) * nx + ix);
                    const int32_t pth = tile_th[top_idx];
                    const int32_t ext = std::min({pth, th, o_top});
                    for (int32_t ct = 0; ct < ct_planes; ++ct) {
                        const float* prev_p = tiles[top_idx].data() + static_cast<size_t>(ct) * static_cast<size_t>(pth * tw);
                        float* cur_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                        for (int32_t r = 0; r < ext; ++r) {
                            const float wb = static_cast<float>(r) / static_cast<float>(ext);
                            const float wa = 1.0f - wb;
                            for (int32_t col = 0; col < tw; ++col) {
                                cur_p[r * tw + col] = prev_p[(pth - ext + r) * tw + col] * wa + cur_p[r * tw + col] * wb;
                            }
                        }
                    }
                }
                if (ix > 0 && o_left > 0) {
                    const size_t left_idx = static_cast<size_t>(iy * nx + (ix - 1));
                    const int32_t ptw = tile_tw[left_idx];
                    const int32_t ext = std::min({ptw, tw, o_left});
                    for (int32_t ct = 0; ct < ct_planes; ++ct) {
                        const float* prev_p = tiles[left_idx].data() + static_cast<size_t>(ct) * static_cast<size_t>(th * ptw);
                        float* cur_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                        for (int32_t r = 0; r < th; ++r) {
                            for (int32_t col = 0; col < ext; ++col) {
                                const float wb = static_cast<float>(col) / static_cast<float>(ext);
                                const float wa = 1.0f - wb;
                                cur_p[r * tw + col] = prev_p[r * ptw + (ptw - ext + col)] * wa + cur_p[r * tw + col] * wb;
                            }
                        }
                    }
                }

                const int32_t copy_h = th - o_bot;
                const int32_t copy_w = tw - o_right;
                for (int32_t ct = 0; ct < ct_planes; ++ct) {
                    const float* src_p = cur.data() + static_cast<size_t>(ct) * static_cast<size_t>(th * tw);
                    float* dst_p = out_moments.data() + static_cast<size_t>(ct) * static_cast<size_t>(lh * lw);
                    for (int32_t r = 0; r < copy_h; ++r) {
                        std::memcpy(
                            dst_p + static_cast<size_t>((ty0 + r) * lw + tx0),
                            src_p + static_cast<size_t>(r * tw),
                            static_cast<size_t>(copy_w) * sizeof(float));
                    }
                }
            }
        }
        return true;
    }
};

VideoVaeMultiFrameEncoderCpu::VideoVaeMultiFrameEncoderCpu() : impl_(std::make_unique<Impl>()) {}
VideoVaeMultiFrameEncoderCpu::~VideoVaeMultiFrameEncoderCpu() = default;
VideoVaeMultiFrameEncoderCpu::VideoVaeMultiFrameEncoderCpu(VideoVaeMultiFrameEncoderCpu&&) noexcept = default;
VideoVaeMultiFrameEncoderCpu& VideoVaeMultiFrameEncoderCpu::operator=(VideoVaeMultiFrameEncoderCpu&&) noexcept = default;

bool VideoVaeMultiFrameEncoderCpu::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

const VideoVaeMultiFrameSchema& VideoVaeMultiFrameEncoderCpu::schema() const noexcept {
    return impl_->schema;
}

bool VideoVaeMultiFrameEncoderCpu::load(const std::string& safetensors_path, std::string* err) {
    impl_->loaded = false;
    impl_->schema = {};
    impl_->levels.clear();

    if (has_forbidden_quant(safetensors_path)) {
        return fail(err, "Forbidden quantization format rejected: " + safetensors_path);
    }
    SafetensorsMmap st;
    if (!st.open(safetensors_path, err)) return false;
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden_quant(mk) || has_forbidden_quant(mv)) {
            return fail(err, "Forbidden quantization metadata in: " + safetensors_path);
        }
    }
    for (const auto& k : st.keys()) {
        if (has_forbidden_quant(k) || (k.ends_with(".comfy_quant") && has_forbidden_quant(st.read_utf8_tensor(k)))) {
            return fail(err, "Forbidden quantization tensor key: " + k);
        }
    }

    // Parse dynamic metadata if present
    for (const auto& [mk, mv] : st.metadata()) {
        (void)mk;
        parse_json_ints(mv, "space_down", impl_->schema.space_down);
        parse_json_ints(mv, "time_down", impl_->schema.time_down);
        parse_json_int_scalar(mv, "vae_clip_length", impl_->schema.clip_length);
        parse_json_int_scalar(mv, "vae_token_drop", impl_->schema.token_drop);
    }
    if (const char* env_ov = std::getenv("MINIMAX_VAE_OVERLAP")) {
        const int32_t ov = std::atoi(env_ov);
        if (ov > 0) impl_->schema.tile_overlap_min = ov;
    }

    auto load_norm = [&](const std::string& pre, NormLayer3D& nl) -> bool {
        if (!load_vec1d(st, pre + ".weight", nl.weight, err) ||
            !load_vec1d(st, pre + ".bias", nl.bias, err)) {
            return false;
        }
        if (nl.weight.size() != nl.bias.size() || (nl.weight.size() % 32) != 0) {
            return fail(err, "Invalid GroupNorm3D shape for: " + pre);
        }
        nl.channels = static_cast<int32_t>(nl.weight.size());
        return true;
    };

    auto load_conv3d = [&](
        const std::string& pre,
        int32_t st_t,
        int32_t st_h,
        int32_t st_w,
        int32_t pad_t,
        SpatialPad2D spad,
        bool symmetric_spatial,
        CausalConv3dLayer& cl) -> bool {
        if (!st.has(pre + ".weight")) return fail(err, "Missing 3D conv weight: " + pre);
        const auto& we = st.at(pre + ".weight");
        if (we.shape.size() != 5 || !is_float_dtype(we.dtype)) {
            return fail(err, "Expected 5D float weight for: " + pre);
        }
        cl.out_ch = static_cast<int32_t>(we.shape[0]);
        cl.in_ch = static_cast<int32_t>(we.shape[1]);
        cl.k_t = static_cast<int32_t>(we.shape[2]);
        cl.k_h = static_cast<int32_t>(we.shape[3]);
        cl.k_w = static_cast<int32_t>(we.shape[4]);
        cl.stride_t = st_t;
        cl.stride_h = st_h;
        cl.stride_w = st_w;
        cl.pad_t = pad_t;
        cl.spatial_pad = symmetric_spatial
            ? SpatialPad2D{cl.k_w / 2, cl.k_w / 2, cl.k_h / 2, cl.k_h / 2}
            : spad;

        const size_t numel = static_cast<size_t>(cl.out_ch) * static_cast<size_t>(cl.in_ch) *
                             static_cast<size_t>(cl.k_t) * static_cast<size_t>(cl.k_h) * static_cast<size_t>(cl.k_w);
        cl.weight.resize(numel);
        for (size_t i = 0; i < numel; ++i) {
            cl.weight[i] = read_elem_f32(we.host_ptr, we.dtype, i);
        }
        if (st.has(pre + ".bias")) {
            if (!load_vec1d(st, pre + ".bias", cl.bias, err) ||
                static_cast<int32_t>(cl.bias.size()) != cl.out_ch) {
                return fail(err, "Invalid bias shape for: " + pre);
            }
        } else {
            cl.bias.assign(static_cast<size_t>(cl.out_ch), 0.0f);
        }
        return true;
    };

    if (!st.has("encoder.conv_in.weight")) {
        return fail(err, "Missing encoder.conv_in.weight");
    }
    const int32_t cin_kt = static_cast<int32_t>(st.at("encoder.conv_in.weight").shape.at(2));
    if (!load_conv3d("encoder.conv_in", 1, 1, 1, cin_kt / 2, {}, true, impl_->conv_in)) return false;
    impl_->schema.in_channels = impl_->conv_in.in_ch;
    impl_->schema.base_channels = impl_->conv_in.out_ch;

    auto max_idx = [&](const std::string& pfx) -> int32_t {
        int32_t mx = -1;
        for (const auto& k : st.keys()) {
            if (!k.starts_with(pfx)) continue;
            char* ep = nullptr;
            const long v = std::strtol(k.c_str() + pfx.size(), &ep, 10);
            if (ep != k.c_str() + pfx.size() && *ep == '.' && v >= 0) {
                mx = std::max(mx, static_cast<int32_t>(v));
            }
        }
        return mx;
    };

    const int32_t max_lv = max_idx("encoder.down.");
    if (max_lv < 0) return fail(err, "No encoder.down.* levels found");
    impl_->schema.num_levels = max_lv + 1;

    if (static_cast<int32_t>(impl_->schema.space_down.size()) != impl_->schema.num_levels) {
        impl_->schema.space_down.assign(static_cast<size_t>(impl_->schema.num_levels), 1);
        for (int32_t lv = 0; lv < impl_->schema.num_levels; ++lv) {
            if (st.has("encoder.down." + std::to_string(lv) + ".downsample.conv.weight")) {
                impl_->schema.space_down[static_cast<size_t>(lv)] = 2;
            }
        }
    }
    if (static_cast<int32_t>(impl_->schema.time_down.size()) != impl_->schema.num_levels) {
        impl_->schema.time_down.assign(static_cast<size_t>(impl_->schema.num_levels), 1);
        // Standard causal 4x temporal downsample on levels 1 and 2 when metadata is absent
        if (impl_->schema.num_levels >= 3 &&
            st.has("encoder.down.1.downsample.conv.weight") &&
            st.has("encoder.down.2.downsample.conv.weight")) {
            impl_->schema.time_down[1] = 2;
            impl_->schema.time_down[2] = 2;
        }
    }

    impl_->levels.resize(static_cast<size_t>(impl_->schema.num_levels));
    impl_->schema.spatial_downsample_factor = 1;
    impl_->schema.temporal_downsample_factor = 1;
    impl_->schema.total_res_blocks = 0;
    impl_->schema.num_downsamples = 0;

    for (int32_t lv = 0; lv < impl_->schema.num_levels; ++lv) {
        const std::string lpre = "encoder.down." + std::to_string(lv);
        const int32_t max_blk = max_idx(lpre + ".block.");
        if (max_blk < 0) return fail(err, "No blocks in " + lpre);
        auto& dl = impl_->levels[static_cast<size_t>(lv)];
        dl.blocks.resize(static_cast<size_t>(max_blk + 1));
        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            const std::string bpre = lpre + ".block." + std::to_string(bi);
            auto& rb = dl.blocks[static_cast<size_t>(bi)];
            rb.has_nin_shortcut = st.has(bpre + ".nin_shortcut.weight");
            if (rb.has_nin_shortcut &&
                !load_conv3d(bpre + ".nin_shortcut", 1, 1, 1, 0, {}, false, rb.nin_shortcut)) {
                return false;
            }
            if (!st.has(bpre + ".conv1.weight")) {
                rb.is_shortcut_only = true;
            } else {
                const int32_t kt1 = static_cast<int32_t>(st.at(bpre + ".conv1.weight").shape.at(2));
                const int32_t kt2 = static_cast<int32_t>(st.at(bpre + ".conv2.weight").shape.at(2));
                if (!load_norm(bpre + ".norm1", rb.norm1) ||
                    !load_conv3d(bpre + ".conv1", 1, 1, 1, kt1 / 2, {}, true, rb.conv1) ||
                    !load_norm(bpre + ".norm2", rb.norm2) ||
                    !load_conv3d(bpre + ".conv2", 1, 1, 1, kt2 / 2, {}, true, rb.conv2)) {
                    return false;
                }
            }
            ++impl_->schema.total_res_blocks;
        }
        if (st.has(lpre + ".downsample.conv.weight")) {
            dl.has_downsample = true;
            const int32_t st_s = impl_->schema.space_down[static_cast<size_t>(lv)];
            const int32_t st_t = impl_->schema.time_down[static_cast<size_t>(lv)];
            const int32_t d_kt = static_cast<int32_t>(st.at(lpre + ".downsample.conv.weight").shape.at(2));
            const SpatialPad2D d_spad = (st_s == 2) ? SpatialPad2D{0, 1, 0, 1} : SpatialPad2D{0, 0, 0, 0};
            if (!load_conv3d(lpre + ".downsample.conv", st_t, st_s, st_s, d_kt / 2, d_spad, false, dl.downsample)) {
                return false;
            }
            ++impl_->schema.num_downsamples;
            impl_->schema.spatial_downsample_factor *= st_s;
            impl_->schema.temporal_downsample_factor *= st_t;
        }
    }

    if (!load_norm("encoder.norm_out", impl_->norm_out)) return false;
    if (!st.has("encoder.conv_out.weight")) return fail(err, "Missing encoder.conv_out.weight");
    const int32_t cout_kt = static_cast<int32_t>(st.at("encoder.conv_out.weight").shape.at(2));
    if (!load_conv3d("encoder.conv_out", 1, 1, 1, cout_kt / 2, {}, true, impl_->conv_out)) return false;
    impl_->schema.out_channels = impl_->conv_out.out_ch;

    impl_->schema.has_quant_conv = st.has("quant_conv.weight");
    if (impl_->schema.has_quant_conv) {
        if (!load_conv3d("quant_conv", 1, 1, 1, 0, {}, false, impl_->quant_conv)) return false;
    }

    const int32_t moments_ch = impl_->schema.has_quant_conv ? impl_->quant_conv.out_ch : impl_->conv_out.out_ch;
    if (moments_ch <= 0 || (moments_ch % 2) != 0) {
        return fail(err, "Invalid moments channel count");
    }
    impl_->schema.z_channels = moments_ch / 2;

    if (st.has("latents_mean") && st.has("latents_std")) {
        if (!load_vec1d(st, "latents_mean", impl_->schema.latents_mean, err) ||
            !load_vec1d(st, "latents_std", impl_->schema.latents_std, err)) {
            return false;
        }
    } else {
        for (const auto& [mk, mv] : st.metadata()) {
            (void)mk;
            if (parse_json_floats(mv, "latents_mean", impl_->schema.latents_mean) &&
                parse_json_floats(mv, "latents_std", impl_->schema.latents_std)) {
                break;
            }
        }
    }
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.z_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.z_channels) {
        return fail(err, "latents_mean/latents_std size mismatch with z_channels");
    }
    for (float s : impl_->schema.latents_std) {
        if (!(s > 0.0f) || !std::isfinite(s)) {
            return fail(err, "Invalid non-positive latents_std value");
        }
    }

    impl_->loaded = true;
    return true;
}

bool VideoVaeMultiFrameEncoderCpu::encode_fcn3d_direct_f32(
    const float* input_ncthw,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    bool input_is_neg1_1,
    bool use_spatial_tiling,
    bool apply_latent_norm,
    std::vector<float>& out_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    int32_t max_threads,
    std::string* err) const {
    out_ncthw.clear();
    out_c = 0;
    out_t = 0;
    out_h = 0;
    out_w = 0;
    if (!is_loaded()) return fail(err, "VideoVaeMultiFrameEncoderCpu is not loaded");
    const int32_t ratio = impl_->schema.spatial_downsample_factor;
    if (!input_ncthw || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "Invalid video dimensions for encode_fcn3d_direct_f32");
    }

    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t thw = static_cast<size_t>(num_frames) * hw;
    std::vector<float> norm_in;
    const float* feed_ptr = input_ncthw;

    if (input_is_neg1_1) {
        norm_in.resize(static_cast<size_t>(impl_->schema.in_channels) * thw);
        for (int32_t c = 0; c < impl_->schema.in_channels; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* src = input_ncthw + static_cast<size_t>(c) * thw;
            float* dst = norm_in.data() + static_cast<size_t>(c) * thw;
            for (size_t i = 0; i < thw; ++i) {
                if (!std::isfinite(src[i])) return fail(err, "Non-finite pixel in video input");
                dst[i] = ((src[i] + 1.0f) * 0.5f - mean_c) * inv_std_c;
            }
        }
        feed_ptr = norm_in.data();
    } else {
        const size_t total_in = static_cast<size_t>(impl_->schema.in_channels) * thw;
        for (size_t i = 0; i < total_in; ++i) {
            if (!std::isfinite(input_ncthw[i])) return fail(err, "Non-finite value in video input");
        }
    }

    std::vector<float> moments;
    int32_t mc = 0, mt = 0, mh = 0, mw = 0;
    if (!impl_->adaptive_encode_clip(feed_ptr, num_frames, height, width, use_spatial_tiling, max_threads, moments, mc, mt, mh, mw)) {
        return fail(err, "Causal 3D encoder forward failed");
    }

    if (!apply_latent_norm) {
        out_c = mc;
        out_t = mt;
        out_h = mh;
        out_w = mw;
        for (float v : moments) {
            if (!std::isfinite(v)) return fail(err, "Non-finite value in raw moments output");
        }
        out_ncthw.swap(moments);
        return true;
    }

    out_c = impl_->schema.z_channels;
    out_t = mt;
    out_h = mh;
    out_w = mw;
    const size_t l_thw = static_cast<size_t>(mt) * static_cast<size_t>(mh) * static_cast<size_t>(mw);
    out_ncthw.resize(static_cast<size_t>(out_c) * l_thw);
    for (int32_t c = 0; c < out_c; ++c) {
        const float m = impl_->schema.latents_mean[static_cast<size_t>(c)];
        const float inv_s = 1.0f / impl_->schema.latents_std[static_cast<size_t>(c)];
        const float* src = moments.data() + static_cast<size_t>(c) * l_thw;
        float* dst = out_ncthw.data() + static_cast<size_t>(c) * l_thw;
        for (size_t i = 0; i < l_thw; ++i) {
            const float val = (src[i] - m) * inv_s;
            if (!std::isfinite(val)) {
                out_ncthw.clear();
                return fail(err, "Non-finite value in normalized video latent output");
            }
            dst[i] = val;
        }
    }
    return true;
}

bool VideoVaeMultiFrameEncoderCpu::encode_video_f32(
    const float* rgb_ncthw_neg1_1,
    int32_t num_frames,
    int32_t height,
    int32_t width,
    std::vector<float>& out_latent_ncthw,
    int32_t& out_c,
    int32_t& out_t,
    int32_t& out_h,
    int32_t& out_w,
    int32_t max_threads,
    std::string* err) const {
    out_latent_ncthw.clear();
    out_c = 0;
    out_t = 0;
    out_h = 0;
    out_w = 0;
    if (!is_loaded()) return fail(err, "VideoVaeMultiFrameEncoderCpu is not loaded");
    const int32_t ratio = impl_->schema.spatial_downsample_factor;
    if (!rgb_ncthw_neg1_1 || num_frames <= 0 || height < ratio || width < ratio ||
        (height % ratio) != 0 || (width % ratio) != 0) {
        return fail(err, "Invalid video dimensions for encode_video_f32");
    }

    // Single-frame path (x.shape[2] == 1)
    if (num_frames == 1) {
        return encode_fcn3d_direct_f32(
            rgb_ncthw_neg1_1, 1, height, width,
            /*input_is_neg1_1=*/true,
            /*use_spatial_tiling=*/true,
            /*apply_latent_norm=*/true,
            out_latent_ncthw, out_c, out_t, out_h, out_w, max_threads, err);
    }

    // Multi-frame path: exact MiniMaxH3VideoVAE.encode_temporal()
    const int32_t clip_len = impl_->schema.clip_length;
    const int32_t tok_drop = impl_->schema.token_drop;
    const int32_t in_ch = impl_->schema.in_channels;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t in_thw = static_cast<size_t>(num_frames) * hw;

    for (size_t i = 0; i < static_cast<size_t>(in_ch) * in_thw; ++i) {
        if (!std::isfinite(rgb_ncthw_neg1_1[i])) {
            return fail(err, "Non-finite pixel in rgb_ncthw_neg1_1");
        }
    }

    const int32_t num_chunks = (num_frames + clip_len - 1) / clip_len;
    std::vector<std::vector<float>> chunk_moments(static_cast<size_t>(num_chunks));
    std::vector<int32_t> chunk_mt(static_cast<size_t>(num_chunks), 0);
    int32_t mc = 0;
    int32_t mh = 0;
    int32_t mw = 0;
    int32_t total_mt = 0;

    std::vector<float> clip_norm(static_cast<size_t>(in_ch) * static_cast<size_t>(clip_len) * hw);
    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t f_start = ci * clip_len;
        const int32_t f_valid = std::min(clip_len, num_frames - f_start);
        for (int32_t c = 0; c < in_ch; ++c) {
            const float mean_c = kImgMean[static_cast<size_t>(c % 3)];
            const float inv_std_c = 1.0f / kImgStd[static_cast<size_t>(c % 3)];
            const float* src_c = rgb_ncthw_neg1_1 + static_cast<size_t>(c) * in_thw;
            float* dst_c = clip_norm.data() + static_cast<size_t>(c) * static_cast<size_t>(clip_len) * hw;
            for (int32_t f = 0; f < clip_len; ++f) {
                const int32_t src_f = f_start + std::min(f, f_valid - 1); // repeat last frame if < clip_len
                const float* sf = src_c + static_cast<size_t>(src_f) * hw;
                float* df = dst_c + static_cast<size_t>(f) * hw;
                for (size_t p = 0; p < hw; ++p) {
                    df[p] = ((sf[p] + 1.0f) * 0.5f - mean_c) * inv_std_c;
                }
            }
        }
        int32_t c_mc = 0, c_mt = 0, c_mh = 0, c_mw = 0;
        if (!impl_->adaptive_encode_clip(
                clip_norm.data(), clip_len, height, width,
                /*use_tiling=*/true, max_threads,
                chunk_moments[static_cast<size_t>(ci)], c_mc, c_mt, c_mh, c_mw)) {
            return fail(err, "encode_temporal chunk failed");
        }
        mc = c_mc;
        mh = c_mh;
        mw = c_mw;
        chunk_mt[static_cast<size_t>(ci)] = c_mt;
        total_mt += c_mt;
    }
    (void)mc;

    const int32_t kept_t = total_mt - ((tok_drop > 0) ? tok_drop : 0);
    if (kept_t <= 0) {
        return fail(err, "Temporal token count <= 0 after token_drop");
    }

    out_c = impl_->schema.z_channels;
    out_t = kept_t;
    out_h = mh;
    out_w = mw;
    const size_t lhw = static_cast<size_t>(mh) * static_cast<size_t>(mw);
    out_latent_ncthw.resize(static_cast<size_t>(out_c) * static_cast<size_t>(kept_t) * lhw);

    for (int32_t c = 0; c < out_c; ++c) {
        const float m = impl_->schema.latents_mean[static_cast<size_t>(c)];
        const float inv_s = 1.0f / impl_->schema.latents_std[static_cast<size_t>(c)];
        float* dst_c = out_latent_ncthw.data() + static_cast<size_t>(c) * static_cast<size_t>(kept_t) * lhw;
        int32_t t_cursor = 0;
        for (int32_t ci = 0; ci < num_chunks && t_cursor < kept_t; ++ci) {
            const int32_t c_mt = chunk_mt[static_cast<size_t>(ci)];
            const int32_t copy_t = std::min(c_mt, kept_t - t_cursor);
            const float* src_c = chunk_moments[static_cast<size_t>(ci)].data() + static_cast<size_t>(c) * static_cast<size_t>(c_mt) * lhw;
            for (size_t i = 0; i < static_cast<size_t>(copy_t) * lhw; ++i) {
                const float val = (src_c[i] - m) * inv_s;
                if (!std::isfinite(val)) {
                    out_latent_ncthw.clear();
                    return fail(err, "Non-finite value in normalized video latent output");
                }
                dst_c[static_cast<size_t>(t_cursor) * lhw + i] = val;
            }
            t_cursor += copy_t;
        }
    }
    return true;
}

} // namespace r9700::video_vae
