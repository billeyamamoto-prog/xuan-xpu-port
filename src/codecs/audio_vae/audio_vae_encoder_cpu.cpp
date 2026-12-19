#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <numbers>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace r9700::audio_vae {
namespace {

constexpr const char* kFfmpegBin = "/usr/bin/ffmpeg";
constexpr size_t kMaxDecodedAudioBytes = 512ULL * 1024ULL * 1024ULL; // 512 MB cap (~22 min stereo f32 @ 32kHz)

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

bool validate_regular_media_path(const std::string& path, std::string& out_abs, std::string* err) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        return fail(err, "Audio media path is empty or contains NUL byte");
    }
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!std::filesystem::exists(p, ec) || ec || !std::filesystem::is_regular_file(p, ec) || ec) {
        return fail(err, "Regular audio media file not found: " + path);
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
    if (overflow) return fail(err, "Decoded audio stream exceeded maximum byte budget");
    if (!WIFEXITED(status)) return fail(err, "ffmpeg subprocess terminated by signal");
    out_exit_code = WEXITSTATUS(status);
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

bool load_tensor_flat_f32(
    const SafetensorsMmap& st,
    const std::string& key,
    std::vector<int64_t>& out_shape,
    std::vector<float>& out_vals,
    std::string* err) {
    if (!st.has(key)) return fail(err, "Missing tensor: " + key);
    const auto& e = st.at(key);
    if (e.shape.empty() || !is_float_dtype(e.dtype)) return fail(err, "Invalid tensor dtype/shape: " + key);
    size_t numel = 1;
    for (int64_t d : e.shape) {
        if (d <= 0) return fail(err, "Non-positive tensor dimension in: " + key);
        numel *= static_cast<size_t>(d);
    }
    out_shape = e.shape;
    out_vals.resize(numel);
    for (size_t i = 0; i < numel; ++i) {
        out_vals[i] = read_elem_f32(e.host_ptr, e.dtype, i);
    }
    return true;
}

struct Conv1dLayer {
    std::vector<float> weight; // [out_ch, in_ch, kernel_size]
    std::vector<float> bias;   // [out_ch]
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t kernel_size = 0;
    int32_t stride = 1;
    int32_t padding = 0;
    int32_t dilation = 1;
};

struct Snake1dLayer {
    std::vector<float> alpha; // [channels]
    int32_t channels = 0;
};

struct ResidualUnitLayer {
    Snake1dLayer snake1;
    Conv1dLayer conv1;
    Snake1dLayer snake2;
    Conv1dLayer conv2;
};

struct EncoderBlockLayer {
    std::vector<ResidualUnitLayer> res_units;
    Snake1dLayer snake;
    Conv1dLayer down_conv;
};

struct LayerNorm1d {
    std::vector<float> weight;
    std::vector<float> bias;
    int32_t dim = 0;
    float eps = 1e-5f;
};

struct LinearLayer {
    std::vector<float> weight; // [out_dim, in_dim]
    std::vector<float> bias;   // [out_dim]
    int32_t in_dim = 0;
    int32_t out_dim = 0;
};

inline void apply_snake1d_inplace(float* x, int32_t batch_ch, int32_t channels, int32_t length, const Snake1dLayer& s, int32_t threads) {
    parallel_for_1d(batch_ch, threads, [&](int32_t bc0, int32_t bc1) {
        for (int32_t bc = bc0; bc < bc1; ++bc) {
            const int32_t c = bc % channels;
            const float a = s.alpha[static_cast<size_t>(c)];
            const float inv_beta = 1.0f / (a + 1e-9f);
            float* row = x + static_cast<size_t>(bc) * static_cast<size_t>(length);
            for (int32_t t = 0; t < length; ++t) {
                const float v = row[t];
                const float st = std::sin(a * v);
                row[t] = v + (st * st) * inv_beta;
            }
        }
    });
}

inline int32_t conv1d_out_len(int32_t in_len, const Conv1dLayer& conv) {
    const int32_t eff_k = conv.dilation * (conv.kernel_size - 1) + 1;
    const int32_t num = in_len + 2 * conv.padding - eff_k;
    return (num >= 0) ? (num / conv.stride + 1) : 0;
}

void run_conv1d(
    const float* input,
    int32_t batch,
    int32_t in_len,
    const Conv1dLayer& conv,
    std::vector<float>& output,
    int32_t& out_len,
    int32_t threads) {
    out_len = conv1d_out_len(in_len, conv);
    output.resize(static_cast<size_t>(batch) * static_cast<size_t>(conv.out_ch) * static_cast<size_t>(out_len));
    if (out_len <= 0) return;

    const int32_t total_rows = batch * conv.out_ch;
    if (conv.kernel_size == 1 && conv.stride == 1 && conv.padding == 0 && conv.dilation == 1) {
        parallel_for_1d(total_rows, threads, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                const int32_t b = r / conv.out_ch;
                const int32_t oc = r % conv.out_ch;
                const float* w_row = conv.weight.data() + static_cast<size_t>(oc) * static_cast<size_t>(conv.in_ch);
                const float* in_b = input + static_cast<size_t>(b) * static_cast<size_t>(conv.in_ch) * static_cast<size_t>(in_len);
                float* out_row = output.data() + static_cast<size_t>(r) * static_cast<size_t>(out_len);
                std::fill_n(out_row, out_len, conv.bias[static_cast<size_t>(oc)]);
                for (int32_t ic = 0; ic < conv.in_ch; ++ic) {
                    const float w = w_row[ic];
                    const float* src = in_b + static_cast<size_t>(ic) * static_cast<size_t>(in_len);
                    for (int32_t t = 0; t < out_len; ++t) {
                        out_row[t] += w * src[t];
                    }
                }
            }
        });
        return;
    }

    parallel_for_1d(total_rows, threads, [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const int32_t b = r / conv.out_ch;
            const int32_t oc = r % conv.out_ch;
            const float* w_oc = conv.weight.data() + static_cast<size_t>(oc) * static_cast<size_t>(conv.in_ch) * static_cast<size_t>(conv.kernel_size);
            const float* in_b = input + static_cast<size_t>(b) * static_cast<size_t>(conv.in_ch) * static_cast<size_t>(in_len);
            float* out_row = output.data() + static_cast<size_t>(r) * static_cast<size_t>(out_len);
            std::fill_n(out_row, out_len, conv.bias[static_cast<size_t>(oc)]);
            for (int32_t ic = 0; ic < conv.in_ch; ++ic) {
                const float* src = in_b + static_cast<size_t>(ic) * static_cast<size_t>(in_len);
                const float* w_ic = w_oc + static_cast<size_t>(ic) * static_cast<size_t>(conv.kernel_size);
                for (int32_t k = 0; k < conv.kernel_size; ++k) {
                    const float wk = w_ic[k];
                    const int32_t k_off = k * conv.dilation - conv.padding;
                    int32_t t_start = 0;
                    if (k_off < 0) {
                        t_start = (-k_off + conv.stride - 1) / conv.stride;
                    }
                    int32_t t_end = out_len;
                    if (in_len - 1 - k_off < 0) {
                        t_end = 0;
                    } else {
                        t_end = std::min(out_len, (in_len - 1 - k_off) / conv.stride + 1);
                    }
                    for (int32_t t = t_start; t < t_end; ++t) {
                        out_row[t] += wk * src[t * conv.stride + k_off];
                    }
                }
            }
        }
    });
}

void apply_layernorm_rows(
    const float* input,
    int32_t num_rows,
    const LayerNorm1d& ln,
    std::vector<float>& output,
    int32_t threads) {
    output.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(ln.dim));
    const double inv_d = 1.0 / static_cast<double>(ln.dim);
    parallel_for_1d(num_rows, threads, [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const float* src = input + static_cast<size_t>(r) * static_cast<size_t>(ln.dim);
            float* dst = output.data() + static_cast<size_t>(r) * static_cast<size_t>(ln.dim);
            double sum = 0.0;
            for (int32_t i = 0; i < ln.dim; ++i) sum += static_cast<double>(src[i]);
            const double mean = sum * inv_d;
            double var_sum = 0.0;
            for (int32_t i = 0; i < ln.dim; ++i) {
                const double diff = static_cast<double>(src[i]) - mean;
                var_sum += diff * diff;
            }
            const float inv_std = static_cast<float>(1.0 / std::sqrt(var_sum * inv_d + static_cast<double>(ln.eps)));
            const float mean_f = static_cast<float>(mean);
            for (int32_t i = 0; i < ln.dim; ++i) {
                dst[i] = (src[i] - mean_f) * inv_std * ln.weight[static_cast<size_t>(i)] + ln.bias[static_cast<size_t>(i)];
            }
        }
    });
}

void apply_linear_rows(
    const float* input,
    int32_t num_rows,
    const LinearLayer& lin,
    std::vector<float>& output,
    int32_t threads) {
    output.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(lin.out_dim));
    parallel_for_1d(num_rows, threads, [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const float* src = input + static_cast<size_t>(r) * static_cast<size_t>(lin.in_dim);
            float* dst = output.data() + static_cast<size_t>(r) * static_cast<size_t>(lin.out_dim);
            for (int32_t o = 0; o < lin.out_dim; ++o) {
                const float* w_row = lin.weight.data() + static_cast<size_t>(o) * static_cast<size_t>(lin.in_dim);
                double acc = static_cast<double>(lin.bias[static_cast<size_t>(o)]);
                for (int32_t i = 0; i < lin.in_dim; ++i) {
                    acc += static_cast<double>(w_row[i]) * static_cast<double>(src[i]);
                }
                dst[o] = static_cast<float>(acc);
            }
        }
    });
}

inline float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    constexpr float kCoeff = 0.044715f;
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x3)));
}

} // namespace

bool load_audio_stereo_f32_ffmpeg(
    const std::string& path,
    int32_t sample_rate,
    std::vector<float>& out_planar_f32,
    int32_t& out_samples,
    std::string* err) {
    out_planar_f32.clear();
    out_samples = 0;
    if (sample_rate <= 0) {
        return fail(err, "sample_rate must be positive");
    }
    std::string abs_path;
    if (!validate_regular_media_path(path, abs_path, err)) return false;

    const std::vector<std::string> args = {
        kFfmpegBin,
        "-nostdin",
        "-v", "error",
        "-i", abs_path,
        "-vn",
        "-ac", "2",
        "-ar", std::to_string(sample_rate),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1"
    };
    std::vector<uint8_t> raw_bytes;
    std::string stderr_str;
    int exit_code = -1;
    if (!run_process_capture(args, raw_bytes, stderr_str, kMaxDecodedAudioBytes, exit_code, err)) {
        return false;
    }
    if (exit_code != 0) {
        return fail(err, "ffmpeg audio decode failed (exit " + std::to_string(exit_code) + "): " + stderr_str);
    }
    if (raw_bytes.empty() || (raw_bytes.size() % (2 * sizeof(float))) != 0) {
        return fail(err, "ffmpeg produced empty or misaligned stereo f32le byte stream");
    }
    const size_t total_frames = raw_bytes.size() / (2 * sizeof(float));
    if (total_frames > static_cast<size_t>(INT32_MAX / 2)) {
        return fail(err, "Decoded audio frame count exceeds int32 limit");
    }
    out_samples = static_cast<int32_t>(total_frames);
    out_planar_f32.resize(2ULL * total_frames);
    const float* interleaved = reinterpret_cast<const float*>(raw_bytes.data());
    float* left = out_planar_f32.data();
    float* right = out_planar_f32.data() + total_frames;
    for (size_t i = 0; i < total_frames; ++i) {
        const float l = interleaved[2 * i];
        const float r = interleaved[2 * i + 1];
        if (!std::isfinite(l) || !std::isfinite(r)) {
            out_planar_f32.clear();
            out_samples = 0;
            return fail(err, "Non-finite sample decoded from audio file");
        }
        left[i] = l;
        right[i] = r;
    }
    return true;
}

struct AudioVaeEncoderCpu::Impl {
    bool loaded = false;
    AudioVaeEncoderSchema schema{};
    Conv1dLayer conv_in{};
    std::vector<EncoderBlockLayer> blocks{};
    Snake1dLayer snake_out{};
    Conv1dLayer conv_out{};

    // AttnProjection (pre_block / enc_out_proj)
    LayerNorm1d norm1{};
    LayerNorm1d norm2{};
    LayerNorm1d norm3{};
    LinearLayer proj{};
    LinearLayer qkv{}; // weight [3*in_dim, in_dim], bias [3*in_dim] = cat(q_bias, zero_k_bias, v_bias)
    LinearLayer attn_proj{};
    LayerNorm1d mlp_norm{};
    LinearLayer mlp_w0{};
    LinearLayer mlp_w1{};
    LinearLayer mlp_w2{};

    Conv1dLayer mean_proj{};
};

AudioVaeEncoderCpu::AudioVaeEncoderCpu() : impl_(std::make_unique<Impl>()) {}
AudioVaeEncoderCpu::~AudioVaeEncoderCpu() = default;
AudioVaeEncoderCpu::AudioVaeEncoderCpu(AudioVaeEncoderCpu&&) noexcept = default;
AudioVaeEncoderCpu& AudioVaeEncoderCpu::operator=(AudioVaeEncoderCpu&&) noexcept = default;

bool AudioVaeEncoderCpu::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

const AudioVaeEncoderSchema& AudioVaeEncoderCpu::schema() const noexcept {
    return impl_->schema;
}

bool AudioVaeEncoderCpu::load(const std::string& safetensors_path, std::string* err) {
    impl_->loaded = false;
    impl_->schema = {};
    impl_->blocks.clear();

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

    auto load_conv1d = [&](const std::string& pre, int32_t stride, int32_t padding, int32_t dilation, Conv1dLayer& out) -> bool {
        std::vector<int64_t> w_shape;
        if (!load_tensor_flat_f32(st, pre + ".weight", w_shape, out.weight, err)) return false;
        if (w_shape.size() != 3) return fail(err, "Expected 3D Conv1d weight for: " + pre);
        out.out_ch = static_cast<int32_t>(w_shape[0]);
        out.in_ch = static_cast<int32_t>(w_shape[1]);
        out.kernel_size = static_cast<int32_t>(w_shape[2]);
        out.stride = stride;
        out.padding = padding;
        out.dilation = dilation;
        if (st.has(pre + ".bias")) {
            std::vector<int64_t> b_shape;
            if (!load_tensor_flat_f32(st, pre + ".bias", b_shape, out.bias, err)) return false;
            if (b_shape.size() != 1 || static_cast<int32_t>(b_shape[0]) != out.out_ch) {
                return fail(err, "Mismatched Conv1d bias shape for: " + pre);
            }
        } else {
            out.bias.assign(static_cast<size_t>(out.out_ch), 0.0f);
        }
        return true;
    };

    auto load_snake1d = [&](const std::string& pre, Snake1dLayer& out) -> bool {
        std::vector<int64_t> a_shape;
        if (!load_tensor_flat_f32(st, pre + ".alpha", a_shape, out.alpha, err)) return false;
        if (a_shape.size() == 3 && a_shape[0] == 1 && a_shape[2] == 1) {
            out.channels = static_cast<int32_t>(a_shape[1]);
        } else if (a_shape.size() == 1) {
            out.channels = static_cast<int32_t>(a_shape[0]);
        } else {
            return fail(err, "Unexpected Snake1d alpha shape for: " + pre);
        }
        return true;
    };

    auto load_ln = [&](const std::string& pre, LayerNorm1d& out) -> bool {
        std::vector<int64_t> ws, bs;
        if (!load_tensor_flat_f32(st, pre + ".weight", ws, out.weight, err) ||
            !load_tensor_flat_f32(st, pre + ".bias", bs, out.bias, err)) {
            return false;
        }
        if (ws.size() != 1 || bs.size() != 1 || ws[0] != bs[0]) {
            return fail(err, "Invalid LayerNorm1d shape for: " + pre);
        }
        out.dim = static_cast<int32_t>(ws[0]);
        out.eps = 1e-5f;
        return true;
    };

    auto load_linear = [&](const std::string& pre, bool require_bias, LinearLayer& out) -> bool {
        std::vector<int64_t> ws;
        if (!load_tensor_flat_f32(st, pre + ".weight", ws, out.weight, err)) return false;
        if (ws.size() != 2) return fail(err, "Expected 2D Linear weight for: " + pre);
        out.out_dim = static_cast<int32_t>(ws[0]);
        out.in_dim = static_cast<int32_t>(ws[1]);
        if (st.has(pre + ".bias")) {
            std::vector<int64_t> bs;
            if (!load_tensor_flat_f32(st, pre + ".bias", bs, out.bias, err)) return false;
            if (bs.size() != 1 || static_cast<int32_t>(bs[0]) != out.out_dim) {
                return fail(err, "Mismatched Linear bias shape for: " + pre);
            }
        } else if (require_bias) {
            return fail(err, "Missing Linear bias for: " + pre);
        } else {
            out.bias.assign(static_cast<size_t>(out.out_dim), 0.0f);
        }
        return true;
    };

    // 1. encoder.block.0: initial Conv1d
    if (!st.has("encoder.block.0.weight")) {
        return fail(err, "Missing encoder.block.0.weight");
    }
    const int32_t k0 = static_cast<int32_t>(st.at("encoder.block.0.weight").shape.at(2));
    if (!load_conv1d("encoder.block.0", 1, (k0 - 1) / 2, 1, impl_->conv_in)) return false;
    impl_->schema.in_channels = impl_->conv_in.in_ch;
    impl_->schema.d_model_init = impl_->conv_in.out_ch;

    // 2. Dynamically discover EncoderBlocks: encoder.block.1 .. encoder.block.N
    int32_t blk_idx = 1;
    int32_t hop = 1;
    while (st.has("encoder.block." + std::to_string(blk_idx) + ".block.0.block.0.alpha")) {
        const std::string bpre = "encoder.block." + std::to_string(blk_idx) + ".block";
        EncoderBlockLayer eb{};
        int32_t r_idx = 0;
        int32_t dilation = 1;
        while (st.has(bpre + "." + std::to_string(r_idx) + ".block.0.alpha")) {
            const std::string rpre = bpre + "." + std::to_string(r_idx) + ".block";
            ResidualUnitLayer ru{};
            if (!load_snake1d(rpre + ".0", ru.snake1)) return false;
            if (!st.has(rpre + ".1.weight")) return fail(err, "Missing " + rpre + ".1.weight");
            const int32_t rk = static_cast<int32_t>(st.at(rpre + ".1.weight").shape.at(2));
            const int32_t rpad = ((rk - 1) * dilation) / 2;
            if (!load_conv1d(rpre + ".1", 1, rpad, dilation, ru.conv1)) return false;
            if (!load_snake1d(rpre + ".2", ru.snake2)) return false;
            if (!load_conv1d(rpre + ".3", 1, 0, 1, ru.conv2)) return false;
            eb.res_units.push_back(std::move(ru));
            ++r_idx;
            dilation *= 3;
        }
        const std::string spre = bpre + "." + std::to_string(r_idx);
        const std::string cpre = bpre + "." + std::to_string(r_idx + 1);
        if (!load_snake1d(spre, eb.snake)) return false;
        if (!st.has(cpre + ".weight")) return fail(err, "Missing " + cpre + ".weight");
        const int32_t dk = static_cast<int32_t>(st.at(cpre + ".weight").shape.at(2));
        if (dk < 2 || dk % 2 != 0) {
            return fail(err, "Unexpected odd down_conv kernel_size in: " + cpre);
        }
        const int32_t stride = dk / 2;
        const int32_t pad = (stride + 1) / 2; // math.ceil(stride / 2)
        if (!load_conv1d(cpre, stride, pad, 1, eb.down_conv)) return false;
        impl_->schema.strides.push_back(stride);
        hop *= stride;
        impl_->blocks.push_back(std::move(eb));
        ++blk_idx;
    }
    if (impl_->blocks.empty()) {
        return fail(err, "No EncoderBlocks discovered in audio VAE checkpoint");
    }
    impl_->schema.hop_length = hop;
    impl_->schema.sample_rate = 32000;

    // 3. Final Snake1d + Conv1d in Encoder
    const std::string sout_pre = "encoder.block." + std::to_string(blk_idx);
    const std::string cout_pre = "encoder.block." + std::to_string(blk_idx + 1);
    if (!load_snake1d(sout_pre, impl_->snake_out)) return false;
    if (!st.has(cout_pre + ".weight")) return fail(err, "Missing " + cout_pre + ".weight");
    const int32_t k_out = static_cast<int32_t>(st.at(cout_pre + ".weight").shape.at(2));
    if (!load_conv1d(cout_pre, 1, (k_out - 1) / 2, 1, impl_->conv_out)) return false;
    impl_->schema.encoder_out_dim = impl_->conv_out.out_ch;

    // 4. AttnProjection: support both ComfyUI's pre_block.* and potential enc_out_proj.* alias
    std::string attn_prefix = "pre_block";
    if (!st.has("pre_block.norm1.weight") && st.has("enc_out_proj.norm1.weight")) {
        attn_prefix = "enc_out_proj";
    }
    if (!load_ln(attn_prefix + ".norm1", impl_->norm1) ||
        !load_ln(attn_prefix + ".norm2", impl_->norm2) ||
        !load_ln(attn_prefix + ".norm3", impl_->norm3) ||
        !load_linear(attn_prefix + ".proj", true, impl_->proj) ||
        !load_linear(attn_prefix + ".attn.qkv", false, impl_->qkv) ||
        !load_linear(attn_prefix + ".attn.proj", true, impl_->attn_proj) ||
        !load_ln(attn_prefix + ".mlp.norm", impl_->mlp_norm) ||
        !load_linear(attn_prefix + ".mlp.w0", true, impl_->mlp_w0) ||
        !load_linear(attn_prefix + ".mlp.w1", true, impl_->mlp_w1) ||
        !load_linear(attn_prefix + ".mlp.w2", true, impl_->mlp_w2)) {
        return false;
    }

    // Assemble qkv bias = cat(q_bias, zero_k_bias, v_bias)
    std::vector<int64_t> qbs, kbs, vbs;
    std::vector<float> qb, kb, vb;
    if (!load_tensor_flat_f32(st, attn_prefix + ".attn.q_bias", qbs, qb, err) ||
        !load_tensor_flat_f32(st, attn_prefix + ".attn.zero_k_bias", kbs, kb, err) ||
        !load_tensor_flat_f32(st, attn_prefix + ".attn.v_bias", vbs, vb, err)) {
        return false;
    }
    const int32_t in_dim = impl_->norm1.dim;
    const int32_t out_dim = impl_->proj.out_dim;
    if (impl_->qkv.in_dim != in_dim || impl_->qkv.out_dim != 3 * in_dim ||
        static_cast<int32_t>(qb.size()) != in_dim ||
        static_cast<int32_t>(kb.size()) != in_dim ||
        static_cast<int32_t>(vb.size()) != in_dim) {
        return fail(err, "Invalid CausalAttention QKV dimensions");
    }
    impl_->qkv.bias.resize(static_cast<size_t>(3 * in_dim));
    std::memcpy(impl_->qkv.bias.data(), qb.data(), static_cast<size_t>(in_dim) * sizeof(float));
    std::memcpy(impl_->qkv.bias.data() + in_dim, kb.data(), static_cast<size_t>(in_dim) * sizeof(float));
    std::memcpy(impl_->qkv.bias.data() + 2 * in_dim, vb.data(), static_cast<size_t>(in_dim) * sizeof(float));

    // Probe num_heads (8 in MiniMaxH3AudioVAE: head_dim = 256 for in_dim = 2048)
    int32_t num_heads = 8;
    if (in_dim % num_heads != 0) {
        return fail(err, "Attention in_dim not divisible by num_heads");
    }
    impl_->schema.attn_dim = in_dim;
    impl_->schema.attn_heads = num_heads;
    impl_->schema.attn_head_dim = in_dim / num_heads;
    impl_->schema.attn_window_size = 0; // Full causal attention (is_causal=True, unbounded)
    impl_->schema.mlp_hidden_dim = impl_->mlp_w0.out_dim;

    // 5. Posterior mean projection: mean_proj.* (or enc_out_proj.mean_proj.* fallback)
    std::string mean_prefix = "mean_proj";
    if (!st.has("mean_proj.weight") && st.has("enc_out_proj.weight")) {
        mean_prefix = "enc_out_proj";
    }
    if (!load_conv1d(mean_prefix, 1, 0, 1, impl_->mean_proj)) return false;
    if (impl_->mean_proj.in_ch != out_dim) {
        return fail(err, "mean_proj input channel mismatch");
    }
    impl_->schema.latent_channels = impl_->mean_proj.out_ch;

    // 6. latents_mean / latents_std
    if (st.has("latents_mean") && st.has("latents_std")) {
        std::vector<int64_t> ms, ss;
        if (!load_tensor_flat_f32(st, "latents_mean", ms, impl_->schema.latents_mean, err) ||
            !load_tensor_flat_f32(st, "latents_std", ss, impl_->schema.latents_std, err)) {
            return false;
        }
    } else {
        for (const auto& [mk, mv] : st.metadata()) {
            if (parse_json_floats(mv, "latents_mean", impl_->schema.latents_mean) &&
                parse_json_floats(mv, "latents_std", impl_->schema.latents_std)) {
                break;
            }
        }
    }
    if (static_cast<int32_t>(impl_->schema.latents_mean.size()) != impl_->schema.latent_channels ||
        static_cast<int32_t>(impl_->schema.latents_std.size()) != impl_->schema.latent_channels) {
        return fail(err, "latents_mean/latents_std size mismatch with latent_channels");
    }
    for (float s : impl_->schema.latents_std) {
        if (!(s > 0.0f) || !std::isfinite(s)) {
            return fail(err, "Invalid non-positive latents_std value");
        }
    }

    impl_->loaded = true;
    return true;
}

bool AudioVaeEncoderCpu::encode_stereo_f32(
    const float* waveform_bsl,
    int32_t batch,
    int32_t stereo_channels,
    int32_t num_samples,
    std::vector<float>& out_latent_bcst,
    int32_t& out_c,
    int32_t& out_s,
    int32_t& out_t,
    int32_t max_threads,
    std::string* err) const {
    out_latent_bcst.clear();
    out_c = 0;
    out_s = 0;
    out_t = 0;
    if (!is_loaded()) return fail(err, "AudioVaeEncoderCpu is not loaded");
    if (!waveform_bsl || batch <= 0 || stereo_channels <= 0 || num_samples <= 0) {
        return fail(err, "Invalid input dimensions for AudioVaeEncoderCpu::encode_stereo_f32");
    }

    const int32_t hop = impl_->schema.hop_length;
    const int32_t padded_len = ((num_samples + hop - 1) / hop) * hop;
    const int32_t bs = batch * stereo_channels;

    // Right-pad each channel to multiple of hop_length -> [bs, 1, padded_len]
    std::vector<float> cur(static_cast<size_t>(bs) * static_cast<size_t>(padded_len), 0.0f);
    for (int32_t i = 0; i < bs; ++i) {
        const float* src = waveform_bsl + static_cast<size_t>(i) * static_cast<size_t>(num_samples);
        float* dst = cur.data() + static_cast<size_t>(i) * static_cast<size_t>(padded_len);
        for (int32_t n = 0; n < num_samples; ++n) {
            if (!std::isfinite(src[n])) return fail(err, "Non-finite audio input sample");
            dst[n] = src[n];
        }
    }

    int32_t cur_ch = 1;
    int32_t cur_len = padded_len;
    std::vector<float> next_buf;
    std::vector<float> res_buf;
    int32_t next_len = 0;

    // encoder.block.0
    run_conv1d(cur.data(), bs, cur_len, impl_->conv_in, next_buf, next_len, max_threads);
    cur.swap(next_buf);
    cur_ch = impl_->conv_in.out_ch;
    cur_len = next_len;

    // encoder.block.1 .. N
    for (const auto& eb : impl_->blocks) {
        for (const auto& ru : eb.res_units) {
            res_buf = cur;
            apply_snake1d_inplace(res_buf.data(), bs * cur_ch, cur_ch, cur_len, ru.snake1, max_threads);
            int32_t l1 = 0;
            run_conv1d(res_buf.data(), bs, cur_len, ru.conv1, next_buf, l1, max_threads);
            apply_snake1d_inplace(next_buf.data(), bs * cur_ch, cur_ch, l1, ru.snake2, max_threads);
            int32_t l2 = 0;
            run_conv1d(next_buf.data(), bs, l1, ru.conv2, res_buf, l2, max_threads);
            const int32_t pad = (cur_len - l2) / 2;
            parallel_for_1d(bs * cur_ch, max_threads, [&](int32_t bc0, int32_t bc1) {
                for (int32_t bc = bc0; bc < bc1; ++bc) {
                    const float* x_row = cur.data() + static_cast<size_t>(bc) * static_cast<size_t>(cur_len) + pad;
                    float* y_row = res_buf.data() + static_cast<size_t>(bc) * static_cast<size_t>(l2);
                    for (int32_t t = 0; t < l2; ++t) y_row[t] += x_row[t];
                }
            });
            cur.swap(res_buf);
            cur_len = l2;
        }
        apply_snake1d_inplace(cur.data(), bs * cur_ch, cur_ch, cur_len, eb.snake, max_threads);
        run_conv1d(cur.data(), bs, cur_len, eb.down_conv, next_buf, next_len, max_threads);
        cur.swap(next_buf);
        cur_ch = eb.down_conv.out_ch;
        cur_len = next_len;
    }

    // Final Snake1d + Conv1d -> [bs, 2048, T]
    apply_snake1d_inplace(cur.data(), bs * cur_ch, cur_ch, cur_len, impl_->snake_out, max_threads);
    run_conv1d(cur.data(), bs, cur_len, impl_->conv_out, next_buf, next_len, max_threads);
    cur.swap(next_buf);
    cur_ch = impl_->conv_out.out_ch;
    cur_len = next_len;
    if (cur_len <= 0) return fail(err, "Encoder produced zero temporal tokens");

    // Transpose [bs, C_in(2048), T] -> [bs, T, C_in]
    const int32_t T = cur_len;
    const int32_t C_in = cur_ch;
    const int32_t C_out = impl_->proj.out_dim;
    const int32_t total_tok = bs * T;
    std::vector<float> x_btc(static_cast<size_t>(total_tok) * static_cast<size_t>(C_in));
    for (int32_t m = 0; m < bs; ++m) {
        const float* src_m = cur.data() + static_cast<size_t>(m) * static_cast<size_t>(C_in) * static_cast<size_t>(T);
        float* dst_m = x_btc.data() + static_cast<size_t>(m) * static_cast<size_t>(T) * static_cast<size_t>(C_in);
        for (int32_t c = 0; c < C_in; ++c) {
            const float* sc = src_m + static_cast<size_t>(c) * static_cast<size_t>(T);
            for (int32_t t = 0; t < T; ++t) {
                dst_m[static_cast<size_t>(t) * static_cast<size_t>(C_in) + static_cast<size_t>(c)] = sc[t];
            }
        }
    }

    // AttnProjection: proj(norm3(x)) + attn(norm1(x))
    std::vector<float> n3_out, proj_out, n1_out, qkv_out;
    apply_layernorm_rows(x_btc.data(), total_tok, impl_->norm3, n3_out, max_threads);
    apply_linear_rows(n3_out.data(), total_tok, impl_->proj, proj_out, max_threads);
    apply_layernorm_rows(x_btc.data(), total_tok, impl_->norm1, n1_out, max_threads);
    apply_linear_rows(n1_out.data(), total_tok, impl_->qkv, qkv_out, max_threads);

    // CausalAttention: qkv [bs, T, 3, H, D] -> causal SDPA -> mean over heads [bs, T, D] -> adaptive_avg_pool1d(C_out)
    const int32_t H = impl_->schema.attn_heads;
    const int32_t D = impl_->schema.attn_head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> pooled_attn(static_cast<size_t>(total_tok) * static_cast<size_t>(C_out), 0.0f);

    std::vector<float> head_attn(static_cast<size_t>(bs) * static_cast<size_t>(H) * static_cast<size_t>(T) * static_cast<size_t>(D), 0.0f);
    parallel_for_1d(bs * H, max_threads, [&](int32_t mh0, int32_t mh1) {
        std::vector<float> scores(static_cast<size_t>(T));
        for (int32_t mh = mh0; mh < mh1; ++mh) {
            const int32_t m = mh / H;
            const int32_t h = mh % H;
            const float* qkv_m = qkv_out.data() + static_cast<size_t>(m) * static_cast<size_t>(T) * static_cast<size_t>(3 * C_in);
            float* out_mh = head_attn.data() + static_cast<size_t>(mh) * static_cast<size_t>(T) * static_cast<size_t>(D);
            for (int32_t qi = 0; qi < T; ++qi) {
                const float* q_ptr = qkv_m + static_cast<size_t>(qi) * static_cast<size_t>(3 * C_in) + static_cast<size_t>(h * D);
                float max_s = -1e30f;
                for (int32_t kj = 0; kj <= qi; ++kj) {
                    const float* k_ptr = qkv_m + static_cast<size_t>(kj) * static_cast<size_t>(3 * C_in) + static_cast<size_t>(C_in + h * D);
                    double dot = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                    }
                    const float s = static_cast<float>(dot) * scale;
                    scores[static_cast<size_t>(kj)] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_exp = 0.0;
                for (int32_t kj = 0; kj <= qi; ++kj) {
                    const float w = std::exp(scores[static_cast<size_t>(kj)] - max_s);
                    scores[static_cast<size_t>(kj)] = w;
                    sum_exp += static_cast<double>(w);
                }
                const float inv_sum = static_cast<float>(1.0 / sum_exp);
                float* dst_row = out_mh + static_cast<size_t>(qi) * static_cast<size_t>(D);
                std::fill_n(dst_row, D, 0.0f);
                for (int32_t kj = 0; kj <= qi; ++kj) {
                    const float w = scores[static_cast<size_t>(kj)] * inv_sum;
                    const float* v_ptr = qkv_m + static_cast<size_t>(kj) * static_cast<size_t>(3 * C_in) + static_cast<size_t>(2 * C_in + h * D);
                    for (int32_t d = 0; d < D; ++d) {
                        dst_row[d] += w * v_ptr[d];
                    }
                }
            }
        }
    });

    // Mean over heads -> [bs, T, D], then adaptive_avg_pool1d along D -> [bs, T, C_out]
    const float inv_heads = 1.0f / static_cast<float>(H);
    for (int32_t m = 0; m < bs; ++m) {
        for (int32_t t = 0; t < T; ++t) {
            float* dst = pooled_attn.data() + static_cast<size_t>(m * T + t) * static_cast<size_t>(C_out);
            for (int32_t o = 0; o < C_out; ++o) {
                const int32_t d_start = (o * D) / C_out;
                const int32_t d_end = ((o + 1) * D + C_out - 1) / C_out;
                double acc = 0.0;
                for (int32_t d = d_start; d < d_end; ++d) {
                    double h_sum = 0.0;
                    for (int32_t h = 0; h < H; ++h) {
                        h_sum += static_cast<double>(head_attn[(static_cast<size_t>(m * H + h) * static_cast<size_t>(T) + static_cast<size_t>(t)) * static_cast<size_t>(D) + static_cast<size_t>(d)]);
                    }
                    acc += h_sum * static_cast<double>(inv_heads);
                }
                dst[o] = static_cast<float>(acc / static_cast<double>(d_end - d_start));
            }
        }
    }

    std::vector<float> attn_out;
    apply_linear_rows(pooled_attn.data(), total_tok, impl_->attn_proj, attn_out, max_threads);
    for (size_t i = 0; i < proj_out.size(); ++i) {
        proj_out[i] += attn_out[i];
    }

    // GeGluMlp(norm2(x)): mlp itself begins with mlp.norm!
    std::vector<float> n2_out, mn_out, w0_out, w1_out, mlp_out;
    apply_layernorm_rows(proj_out.data(), total_tok, impl_->norm2, n2_out, max_threads);
    apply_layernorm_rows(n2_out.data(), total_tok, impl_->mlp_norm, mn_out, max_threads);
    apply_linear_rows(mn_out.data(), total_tok, impl_->mlp_w0, w0_out, max_threads);
    apply_linear_rows(mn_out.data(), total_tok, impl_->mlp_w1, w1_out, max_threads);
    for (size_t i = 0; i < w0_out.size(); ++i) {
        w0_out[i] = gelu_tanh_f32(w0_out[i]) * w1_out[i];
    }
    apply_linear_rows(w0_out.data(), total_tok, impl_->mlp_w2, mlp_out, max_threads);
    for (size_t i = 0; i < proj_out.size(); ++i) {
        proj_out[i] += mlp_out[i];
    }

    // Transpose [bs, T, C_out] -> [bs, C_out, T]
    std::vector<float> pre_bct(static_cast<size_t>(bs) * static_cast<size_t>(C_out) * static_cast<size_t>(T));
    for (int32_t m = 0; m < bs; ++m) {
        const float* src_m = proj_out.data() + static_cast<size_t>(m) * static_cast<size_t>(T) * static_cast<size_t>(C_out);
        float* dst_m = pre_bct.data() + static_cast<size_t>(m) * static_cast<size_t>(C_out) * static_cast<size_t>(T);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t c = 0; c < C_out; ++c) {
                dst_m[static_cast<size_t>(c) * static_cast<size_t>(T) + static_cast<size_t>(t)] =
                    src_m[static_cast<size_t>(t) * static_cast<size_t>(C_out) + static_cast<size_t>(c)];
            }
        }
    }

    // mean_proj [bs, C_lat, T]
    std::vector<float> z_bsct;
    int32_t z_len = 0;
    run_conv1d(pre_bct.data(), bs, T, impl_->mean_proj, z_bsct, z_len, max_threads);
    const int32_t C_lat = impl_->schema.latent_channels;

    // Normalize (z - mean) / std and permute [B, S, C_lat, T] -> [B, C_lat, S, T]
    out_c = C_lat;
    out_s = stereo_channels;
    out_t = z_len;
    out_latent_bcst.resize(static_cast<size_t>(batch) * static_cast<size_t>(C_lat) * static_cast<size_t>(stereo_channels) * static_cast<size_t>(z_len));

    for (int32_t b = 0; b < batch; ++b) {
        for (int32_t s = 0; s < stereo_channels; ++s) {
            const int32_t m = b * stereo_channels + s;
            for (int32_t c = 0; c < C_lat; ++c) {
                const float mean_c = impl_->schema.latents_mean[static_cast<size_t>(c)];
                const float inv_std_c = 1.0f / impl_->schema.latents_std[static_cast<size_t>(c)];
                const float* src_row = z_bsct.data() + (static_cast<size_t>(m) * static_cast<size_t>(C_lat) + static_cast<size_t>(c)) * static_cast<size_t>(z_len);
                float* dst_row = out_latent_bcst.data() + ((static_cast<size_t>(b) * static_cast<size_t>(C_lat) + static_cast<size_t>(c)) * static_cast<size_t>(stereo_channels) + static_cast<size_t>(s)) * static_cast<size_t>(z_len);
                for (int32_t t = 0; t < z_len; ++t) {
                    const float val = (src_row[t] - mean_c) * inv_std_c;
                    if (!std::isfinite(val)) {
                        out_latent_bcst.clear();
                        return fail(err, "Non-finite value produced in audio VAE latent output");
                    }
                    dst_row[t] = val;
                }
            }
        }
    }
    return true;
}

bool AudioVaeEncoderCpu::encode_f32(
    const float* stereo_planar_2xn,
    int32_t num_samples,
    std::vector<float>& out_latent_1cst,
    int32_t& out_c,
    int32_t& out_s,
    int32_t& out_t,
    int32_t max_threads,
    std::string* err) const {
    return encode_stereo_f32(stereo_planar_2xn, 1, 2, num_samples, out_latent_1cst, out_c, out_s, out_t, max_threads, err);
}

} // namespace r9700::audio_vae
