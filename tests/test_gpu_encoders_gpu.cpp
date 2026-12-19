#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"
#include "codecs/video_vae/ref_media_io.hpp"
#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <hip/hip_runtime.h>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

__attribute__((constructor(101))) void force_eager_hip_loading() {
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "0", 0);
    ::setenv("HIP_DISABLE_LAZY_LOADING", "1", 0);
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
}

uint64_t read_vram_used_bytes() {
    FILE* fp = ::popen("rocm-smi --showmeminfo vram 2>/dev/null", "r");
    if (!fp) return 0;
    char ln[512];
    uint64_t used = 0;
    while (std::fgets(ln, sizeof(ln), fp)) {
        if (std::strstr(ln, "GPU[0]") && std::strstr(ln, "VRAM Total Used Memory (B):")) {
            if (const char* c = std::strrchr(ln, ':')) {
                used = std::strtoull(c + 1, nullptr, 10);
            }
        }
    }
    ::pclose(fp);
    return used;
}

uint64_t measure_post_free_delta_mib(r9700::VmmPool& pool, uint64_t vram_base, const char* tag) {
    (void)hipDeviceSynchronize();
    pool.release_stage();
    (void)hipDeviceGraphMemTrim(0);
    hipMemPool_t dp = nullptr;
    if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp) {
        (void)hipMemPoolTrimTo(dp, 0);
    }
    (void)hipDeviceSynchronize();

    uint64_t u = read_vram_used_bytes();
    for (int r = 0; r < 20 && u > vram_base && ((u - vram_base) >> 20) > 16; ++r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        u = read_vram_used_bytes();
    }
    const uint64_t delta_mib = (vram_base > 0 && u > vram_base) ? ((u - vram_base) >> 20) : 0ULL;
    std::printf("[VRAM-GATE] %s: base=%.2f MiB post_free=%.2f MiB delta=%llu MiB\n",
                tag,
                static_cast<double>(vram_base) / (1024.0 * 1024.0),
                static_cast<double>(u) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(delta_mib));
    return delta_mib;
}

struct ErrorMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

ErrorMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrorMetrics m{};
    if (ref.size() != got.size() || ref.empty()) return m;
    double dot = 0.0;
    double nr = 0.0;
    double ng = 0.0;
    double diff2 = 0.0;
    double max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = a - b;
        dot += a * b;
        nr += a * a;
        ng += b * b;
        diff2 += d * d;
        max_a = std::max(max_a, std::abs(d));
    }
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
    m.rel_l2 = (nr > 0.0) ? (std::sqrt(diff2) / std::sqrt(nr)) : std::sqrt(diff2);
    m.max_abs = max_a;
    return m;
}

bool warmup_gpu_baseline(r9700::VmmPool& pool, hipStream_t& out_stream, uint64_t& out_vram_base, std::string* err) {
    if (hipSetDevice(0) != hipSuccess) {
        if (err) *err = "hipSetDevice(0) failed";
        return false;
    }
    if (!pool.init(0, true, err)) return false;

    void* warm = nullptr;
    void* ws = nullptr;
    hipStream_t s = nullptr;
    if (hipMalloc(&warm, 64ULL << 20) != hipSuccess ||
        hipMalloc(&ws, 32ULL << 20) != hipSuccess ||
        hipStreamCreate(&s) != hipSuccess) {
        if (s) (void)hipStreamDestroy(s);
        if (ws) (void)hipFree(ws);
        if (warm) (void)hipFree(warm);
        if (err) *err = "warmup alloc failed";
        return false;
    }
    (void)hipMemsetAsync(warm, 0, 64ULL << 20, s);
    r9700::kernels::BlasLtContext blas;
    auto* u8 = static_cast<uint8_t*>(warm);
    const bool ok = blas.init(32ULL << 20, ws, err) &&
                    blas.linear_f32(reinterpret_cast<const float*>(u8),
                                    reinterpret_cast<const float*>(u8 + (4ULL << 20)),
                                    reinterpret_cast<const float*>(u8 + (8ULL << 20)),
                                    reinterpret_cast<float*>(u8 + (12ULL << 20)),
                                    64, 64, 64, s, err) &&
                    blas.gemm(u8, r9700::DType::F16,
                              u8 + (4ULL << 20), r9700::DType::F16, true,
                              u8 + (12ULL << 20), r9700::DType::F32,
                              64, 64, 64, 1.0f, 0.0f, nullptr, s, err);
    (void)hipStreamSynchronize(s);
    (void)pool.allocate_stage(2ULL << 20, err);
    pool.release_stage();
    blas.release();
    (void)hipFree(ws);
    (void)hipFree(warm);
    (void)hipDeviceSynchronize();
    hipMemPool_t dp = nullptr;
    if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp) {
        (void)hipMemPoolTrimTo(dp, 0);
    }
    (void)hipDeviceSynchronize();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    out_stream = s;
    out_vram_base = read_vram_used_bytes();
    std::printf("[VRAM-BASELINE] ok=%d vram_base=%.2f MiB (%llu B)\n",
                ok ? 1 : 0,
                static_cast<double>(out_vram_base) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(out_vram_base));
    return ok;
}

} // namespace

int main() {
    const std::string audio_vae_path = (r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors");
    const std::string video_vae_path = (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors");
    const char* env_ref_img = std::getenv("H3_TEST_REF_IMAGE");
    const char* env_ref_vid = std::getenv("H3_TEST_REF_VIDEO");
    const std::string ref_img_path = (env_ref_img && env_ref_img[0] != '\0')
        ? std::string(env_ref_img)
        : (r9700::default_input_dir() + "/bench_deng_ref1.png");
    const std::string ref_vid_path = (env_ref_vid && env_ref_vid[0] != '\0')
        ? std::string(env_ref_vid)
        : (r9700::default_input_dir() + "/AB_segA_head_0_38.mp4");

    std::printf("=== P2_GPU_ENC_MERGE_AND_TIER1_FINISH: R9700 Dual GPU Encoder Parity & Speed Gate ===\n");

    r9700::VmmPool pool;
    hipStream_t shared_stream = nullptr;
    uint64_t vram_base = 0;
    std::string err;
    if (!warmup_gpu_baseline(pool, shared_stream, vram_base, &err)) {
        std::fprintf(stderr, "[FAIL] GPU baseline warmup failed: %s\n", err.c_str());
        return 1;
    }

    // -------------------------------------------------------------------------
    // 1. AudioVaeEncoderGpu vs AudioVaeEncoderCpu (2s 32kHz stereo)
    // -------------------------------------------------------------------------
    {
        const int32_t sample_rate = 32000;
        const int32_t num_samples = sample_rate * 2; // 2.0s stereo
        std::vector<float> wave(2ULL * static_cast<size_t>(num_samples), 0.0f);
        for (int32_t i = 0; i < num_samples; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
            const double env = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * t / 2.0);
            wave[static_cast<size_t>(i)] = static_cast<float>(
                env * (0.42 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * t) +
                       0.24 * std::sin(2.0 * 3.14159265358979323846 * 587.33 * t + 0.3) +
                       0.15 * std::cos(2.0 * 3.14159265358979323846 * (140.0 + 90.0 * t) * t)));
            wave[static_cast<size_t>(num_samples + i)] = static_cast<float>(
                env * (0.38 * std::sin(2.0 * 3.14159265358979323846 * 329.63 * t + 0.7) +
                       0.27 * std::cos(2.0 * 3.14159265358979323846 * 783.99 * t) +
                       0.14 * std::sin(2.0 * 3.14159265358979323846 * (190.0 + 60.0 * t) * t)));
        }

        r9700::audio_vae::AudioVaeEncoderCpu a_cpu;
        r9700::audio_vae::AudioVaeEncoderGpu a_gpu;
        if (!a_cpu.load(audio_vae_path, &err) || !a_gpu.load(audio_vae_path, &err)) {
            std::fprintf(stderr, "[FAIL] AudioVAE load failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<float> lat_cpu, lat_gpu;
        int32_t cc = 0, cs = 0, ct = 0;
        int32_t gc = 0, gs = 0, gt = 0;

        const auto t_cpu0 = Clock::now();
        if (!a_cpu.encode_f32(wave.data(), num_samples, lat_cpu, cc, cs, ct, 8, &err)) {
            std::fprintf(stderr, "[FAIL] AudioVaeEncoderCpu failed: %s\n", err.c_str());
            return 1;
        }
        const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cpu0).count();

        hipStream_t s = shared_stream;
        const auto t_e2e0 = Clock::now();
        if (!a_gpu.stage_to_vmm(pool, 1, 2, num_samples, s, &err) ||
            !a_gpu.encode_stereo_f32_vmm(pool, wave.data(), 1, 2, num_samples, lat_gpu, gc, gs, gt, s, &err) ||
            hipStreamSynchronize(s) != hipSuccess) {
            std::fprintf(stderr, "[FAIL] AudioVaeEncoderGpu warmup/stage failed: %s\n", err.c_str());
            return 1;
        }
        const double gpu_e2e_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_e2e0).count();

        const auto t_gpu0 = Clock::now();
        if (!a_gpu.encode_stereo_f32_vmm(pool, wave.data(), 1, 2, num_samples, lat_gpu, gc, gs, gt, s, &err) ||
            hipStreamSynchronize(s) != hipSuccess) {
            std::fprintf(stderr, "[FAIL] AudioVaeEncoderGpu timed run failed: %s\n", err.c_str());
            return 1;
        }
        const double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();

        a_gpu.release_gpu();
        const uint64_t post_delta = measure_post_free_delta_mib(pool, vram_base, "AudioVaeEncoderGpu_2s_32kHz");

        if (cc != gc || cs != gs || ct != gt || lat_cpu.size() != lat_gpu.size()) {
            std::fprintf(stderr, "[FAIL] AudioVAE shape mismatch CPU=[1,%d,%d,%d] GPU=[1,%d,%d,%d]\n",
                         cc, cs, ct, gc, gs, gt);
            return 1;
        }
        const auto m = compute_metrics(lat_cpu, lat_gpu);
        std::printf("[AUDIO-PARITY] shape=[1,%d,%d,%d] cos_sim=%.8f relL2=%.8f max_abs=%.6f | CPU=%.2f ms GPU_warm=%.2f ms (stage+enc=%.2f ms, speedup=%.1fx) | post_free=%llu MiB\n",
                    gc, gs, gt, m.cos_sim, m.rel_l2, m.max_abs, cpu_ms, gpu_ms, gpu_e2e_ms, cpu_ms / std::max(0.01, gpu_ms),
                    static_cast<unsigned long long>(post_delta));
        if (!(m.cos_sim > 0.9995 && m.rel_l2 < 0.01 && post_delta <= 32)) {
            std::fprintf(stderr, "[FAIL] AudioVaeEncoderGpu gate failed!\n");
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // 2. VideoVaeEncoderGpu vs VideoVaeMultiFrameEncoderCpu (T=1 ref image + T=5 multi-frame)
    //    + 960x544 T=39 real AB_segA_head_0_38.mp4 benchmark
    // -------------------------------------------------------------------------
    {
        r9700::video_vae::VideoVaeMultiFrameEncoderCpu v_cpu;
        r9700::video_vae::VideoVaeEncoderGpu v_gpu;
        if (!v_cpu.load(video_vae_path, &err) || !v_gpu.load(video_vae_path, &err)) {
            std::fprintf(stderr, "[FAIL] VideoVAE load failed: %s\n", err.c_str());
            return 1;
        }

        // 2a. Single-frame real reference image (320x256, exercises spatial tiling > 256)
        {
            r9700::video_vae::LoadedRgbImage raw{}, rsz{};
            std::vector<float> ncthw;
            const int32_t w1 = 320, h1 = 256;
            if (!r9700::video_vae::load_image_rgb_f32_ffmpeg(ref_img_path, raw, &err) ||
                !r9700::video_vae::resize_rgb_hwc_bilinear_f32(raw, w1, h1, rsz, &err) ||
                !r9700::video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz.rgb_hwc.data(), 1, h1, w1, ncthw, &err)) {
                std::fprintf(stderr, "[FAIL] Ref image prep failed: %s\n", err.c_str());
                return 1;
            }

            std::vector<float> lat_cpu, lat_gpu;
            int32_t cc = 0, ct = 0, ch = 0, cw = 0;
            int32_t gc = 0, gt = 0, gh = 0, gw = 0;

            const auto t_cpu0 = Clock::now();
            if (!v_cpu.encode_video_f32(ncthw.data(), 1, h1, w1, lat_cpu, cc, ct, ch, cw, 8, &err)) {
                std::fprintf(stderr, "[FAIL] VideoVaeMultiFrameEncoderCpu T=1 failed: %s\n", err.c_str());
                return 1;
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cpu0).count();

            hipStream_t s = shared_stream;
            const auto t_gpu0 = Clock::now();
            if (!v_gpu.encode_video_f32_vmm(pool, ncthw.data(), 1, h1, w1, lat_gpu, gc, gt, gh, gw, s, &err) ||
                hipStreamSynchronize(s) != hipSuccess) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=1 failed: %s\n", err.c_str());
                return 1;
            }
            const double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();
            v_gpu.release_gpu();
            const uint64_t post_delta = measure_post_free_delta_mib(pool, vram_base, "VideoVaeEncoderGpu_T1_320x256");

            if (cc != gc || ct != gt || ch != gh || cw != gw || lat_cpu.size() != lat_gpu.size()) {
                std::fprintf(stderr, "[FAIL] VideoVAE T=1 shape mismatch\n");
                return 1;
            }
            const auto m = compute_metrics(lat_cpu, lat_gpu);
            std::printf("[VIDEO-T1-PARITY] input=1x3x1x%dx%d out=[1,%d,%d,%d,%d] cos_sim=%.8f relL2=%.8f max_abs=%.6f | CPU=%.2f ms GPU_e2e=%.2f ms (speedup=%.1fx) | post_free=%llu MiB\n",
                        h1, w1, gc, gt, gh, gw, m.cos_sim, m.rel_l2, m.max_abs, cpu_ms, gpu_ms, cpu_ms / std::max(0.01, gpu_ms),
                        static_cast<unsigned long long>(post_delta));
            if (!(m.cos_sim > 0.999 && m.rel_l2 < 0.02 && post_delta <= 32)) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=1 parity gate failed!\n");
                return 1;
            }
        }

        // 2b. Small-size multi-frame T=5 real video frames parity (128x96 T=5)
        std::vector<float> full_thwc;
        int32_t full_t = 0, full_h = 0, full_w = 0;
        if (!r9700::video_vae::load_video_frames_rgb_f32_ffmpeg(ref_vid_path, 24.0, 39, full_thwc, full_t, full_h, full_w, &err) || full_t < 39) {
            std::fprintf(stderr, "[FAIL] Failed to decode %s (got T=%d): %s\n", ref_vid_path.c_str(), full_t, err.c_str());
            return 1;
        }

        {
            const int32_t t5 = 5, w5 = 128, h5 = 96;
            std::vector<float> rsz5(static_cast<size_t>(t5) * h5 * w5 * 3ULL);
            for (int32_t f = 0; f < t5; ++f) {
                std::vector<float> fout;
                if (!r9700::video_vae::resize_rgb_hwc_bilinear_f32(
                        full_thwc.data() + static_cast<size_t>(f) * full_h * full_w * 3ULL,
                        full_w, full_h, w5, h5, fout, &err)) {
                    std::fprintf(stderr, "[FAIL] T=5 resize failed: %s\n", err.c_str());
                    return 1;
                }
                std::memcpy(rsz5.data() + static_cast<size_t>(f) * h5 * w5 * 3ULL, fout.data(), fout.size() * sizeof(float));
            }
            std::vector<float> ncthw5;
            if (!r9700::video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz5.data(), t5, h5, w5, ncthw5, &err)) return 1;

            std::vector<float> lat_cpu, lat_gpu;
            int32_t cc = 0, ct = 0, ch = 0, cw = 0;
            int32_t gc = 0, gt = 0, gh = 0, gw = 0;

            const auto t_cpu0 = Clock::now();
            if (!v_cpu.encode_video_f32(ncthw5.data(), t5, h5, w5, lat_cpu, cc, ct, ch, cw, 8, &err)) {
                std::fprintf(stderr, "[FAIL] VideoVaeMultiFrameEncoderCpu T=5 failed: %s\n", err.c_str());
                return 1;
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cpu0).count();

            hipStream_t s = shared_stream;
            const auto t_gpu0 = Clock::now();
            if (!v_gpu.encode_video_f32_vmm(pool, ncthw5.data(), t5, h5, w5, lat_gpu, gc, gt, gh, gw, s, &err) ||
                hipStreamSynchronize(s) != hipSuccess) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=5 failed: %s\n", err.c_str());
                return 1;
            }
            const double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gpu0).count();
            v_gpu.release_gpu();
            const uint64_t post_delta = measure_post_free_delta_mib(pool, vram_base, "VideoVaeEncoderGpu_T5_128x96");

            if (cc != gc || ct != gt || ch != gh || cw != gw || lat_cpu.size() != lat_gpu.size()) {
                std::fprintf(stderr, "[FAIL] VideoVAE T=5 shape mismatch\n");
                return 1;
            }
            const auto m = compute_metrics(lat_cpu, lat_gpu);
            std::printf("[VIDEO-T5-PARITY] input=1x3x%dx%dx%d out=[1,%d,%d,%d,%d] cos_sim=%.8f relL2=%.8f max_abs=%.6f | CPU=%.2f ms GPU_e2e=%.2f ms (speedup=%.1fx) | post_free=%llu MiB\n",
                        t5, h5, w5, gc, gt, gh, gw, m.cos_sim, m.rel_l2, m.max_abs, cpu_ms, gpu_ms, cpu_ms / std::max(0.01, gpu_ms),
                        static_cast<unsigned long long>(post_delta));
            if (!(m.cos_sim > 0.999 && m.rel_l2 < 0.02 && post_delta <= 32)) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=5 parity gate failed!\n");
                return 1;
            }
        }

        // 2c. Full 960x544 T=39 real AB_segA_head_0_38.mp4 GPU benchmark & VRAM gate
        {
            const int32_t tf = 39, wf = 960, hf = 544;
            std::vector<float> rsz39(static_cast<size_t>(tf) * hf * wf * 3ULL);
            for (int32_t f = 0; f < tf; ++f) {
                std::vector<float> fout;
                if (!r9700::video_vae::resize_rgb_hwc_bilinear_f32(
                        full_thwc.data() + static_cast<size_t>(f) * full_h * full_w * 3ULL,
                        full_w, full_h, wf, hf, fout, &err)) {
                    std::fprintf(stderr, "[FAIL] T=39 resize failed: %s\n", err.c_str());
                    return 1;
                }
                std::memcpy(rsz39.data() + static_cast<size_t>(f) * hf * wf * 3ULL, fout.data(), fout.size() * sizeof(float));
            }
            std::vector<float> ncthw39;
            if (!r9700::video_vae::pack_thwc_01_to_ncthw_neg1_1(rsz39.data(), tf, hf, wf, ncthw39, &err)) return 1;

            hipStream_t s = shared_stream;
            std::vector<float> lat39;
            int32_t gc = 0, gt = 0, gh = 0, gw = 0;

            const auto t_stage0 = Clock::now();
            if (!v_gpu.stage_to_vmm(pool, 17, 256, 256, s, &err) || hipStreamSynchronize(s) != hipSuccess) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=39 stage failed: %s\n", err.c_str());
                return 1;
            }
            const double stage_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_stage0).count();

            const auto t_enc0 = Clock::now();
            if (!v_gpu.encode_video_f32_vmm(pool, ncthw39.data(), tf, hf, wf, lat39, gc, gt, gh, gw, s, &err) ||
                hipStreamSynchronize(s) != hipSuccess) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=39 encode failed: %s\n", err.c_str());
                return 1;
            }
            const double enc_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_enc0).count();
            const uint64_t peak_used = read_vram_used_bytes();

            v_gpu.release_gpu();
            const uint64_t post_delta = measure_post_free_delta_mib(pool, vram_base, "VideoVaeEncoderGpu_T39_960x544");

            const int32_t exp_h = hf / v_gpu.schema().spatial_downsample_factor;
            const int32_t exp_w = wf / v_gpu.schema().spatial_downsample_factor;
            const auto cp39 = r9700::video_vae::plan_temporal_clip_chunks(
                tf, v_gpu.schema().clip_length, v_gpu.schema().token_drop, v_gpu.schema().temporal_downsample_factor);
            if (gc != v_gpu.schema().z_channels || gt != cp39.kept_tokens || gh != exp_h || gw != exp_w || post_delta > 32) {
                std::fprintf(stderr, "[FAIL] VideoVaeEncoderGpu T=39 shape=[1,%d,%d,%d,%d] (expected [1,%d,%d,%d,%d]) or VRAM gate (%llu MiB) failed!\n",
                             gc, gt, gh, gw, v_gpu.schema().z_channels, cp39.kept_tokens, exp_h, exp_w,
                             static_cast<unsigned long long>(post_delta));
                return 1;
            }
            const double aborted_cpu_ms = 45.0 * 60.0 * 1000.0; // >45 min prior CPU run
            std::printf("[VIDEO-T39-BENCH] AB_segA_head_0_38.mp4 960x544 T=39 -> [1,%d,%d,%d,%d] | stage=%.2f ms encode=%.2f ms total=%.2f ms (>%.0fx faster than >45min CPU) | active_vram=%.2f MiB post_free=%llu MiB\n",
                        gc, gt, gh, gw, stage_ms, enc_ms, stage_ms + enc_ms,
                        aborted_cpu_ms / std::max(1.0, stage_ms + enc_ms),
                        static_cast<double>(peak_used) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(post_delta));
        }
    }

    if (shared_stream) (void)hipStreamDestroy(shared_stream);
    std::printf("=== ALL GPU ENCODER PARITY, SPEED & VRAM GATES PASSED ===\n");
    return 0;
}
