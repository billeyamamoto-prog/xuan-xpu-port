#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <string>
#include <thread>
#include <vector>

namespace {

#define HIP_CHECK(expr)                                                                        \
    do {                                                                                       \
        hipError_t _st = (expr);                                                               \
        if (_st != hipSuccess) {                                                               \
            std::fprintf(stderr, "[HIP FAIL] %s -> %s (%s:%d)\n",                              \
                         #expr, hipGetErrorString(_st), __FILE__, __LINE__);                   \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

#define CHECK_GATE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[GATE FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);       \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

uint64_t query_rocm_smi_vram_used_bytes() {
    FILE* fp = popen("rocm-smi --showmeminfo vram 2>/dev/null", "r");
    if (!fp) {
        return 0;
    }
    char line[512];
    uint64_t used_bytes = 0;
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (std::strstr(line, "GPU[0]") != nullptr &&
            std::strstr(line, "VRAM Total Used Memory (B):") != nullptr) {
            const char* colon = std::strrchr(line, ':');
            if (colon != nullptr) {
                used_bytes = std::strtoull(colon + 1, nullptr, 10);
                break;
            }
        }
    }
    pclose(fp);
    return used_bytes;
}

struct WaveMetrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    double psnr_db = 0.0;
    size_t nan_inf = 0;
};

WaveMetrics compute_wave_metrics(const float* pred, const float* ref, size_t n) {
    double dot = 0.0;
    double pred_sq = 0.0;
    double ref_sq = 0.0;
    double diff_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    double ref_peak = 0.0;
    size_t nan_inf = 0;

    for (size_t i = 0; i < n; ++i) {
        const float pf = pred[i];
        const float rf = ref[i];
        if (!std::isfinite(pf)) {
            ++nan_inf;
            continue;
        }
        const double p = static_cast<double>(pf);
        const double r = static_cast<double>(rf);
        const double d = p - r;
        const double ad = std::abs(d);
        dot += p * r;
        pred_sq += p * p;
        ref_sq += r * r;
        diff_sq += d * d;
        abs_sum += ad;
        if (ad > max_abs) max_abs = ad;
        if (std::abs(r) > ref_peak) ref_peak = std::abs(r);
    }

    WaveMetrics m{};
    m.nan_inf = nan_inf;
    const double denom = std::sqrt(pred_sq) * std::sqrt(ref_sq);
    m.cos_sim = (denom > 0.0) ? (dot / denom) : 0.0;
    m.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    m.mae = (n > 0) ? (abs_sum / static_cast<double>(n)) : 0.0;
    m.max_abs = max_abs;
    const double rmse = (n > 0) ? std::sqrt(diff_sq / static_cast<double>(n)) : 0.0;
    m.psnr_db = (rmse > 0.0) ? (20.0 * std::log10(std::max(ref_peak, 1e-12) / rmse)) : 999.0;
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string vae_path = (r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors");
    std::string ref_path = "build/ref_audio_vae_544p.safetensors";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--vae") == 0) {
            vae_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0) {
            ref_path = argv[++i];
        }
    }

    const uint64_t vram_cold = query_rocm_smi_vram_used_bytes();
    HIP_CHECK(hipSetDevice(0));
    {
        // Eagerly initialize HIP runtime & blit kernel queue before sampling baseline VRAM
        void* warm = nullptr;
        HIP_CHECK(hipMalloc(&warm, 4096));
        HIP_CHECK(hipMemset(warm, 0, 4096));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(warm));
        hipMemPool_t def_pool = nullptr;
        if (hipDeviceGetDefaultMemPool(&def_pool, 0) == hipSuccess && def_pool != nullptr) {
            (void)hipMemPoolTrimTo(def_pool, 0);
        }
        HIP_CHECK(hipDeviceSynchronize());
    }
    const uint64_t vram_baseline = query_rocm_smi_vram_used_bytes();
    CHECK_GATE(vram_baseline > 0, "rocm-smi VRAM query must succeed on GPU[0]");

    std::printf("=== [1/2] VmmPool 4 GiB Stage Allocate -> Touch -> Release Hard Gate ===\n");
    r9700::VmmPool pool;
    std::string err;
    CHECK_GATE(pool.init(0, /*allow_fallback=*/true, &err),
               (std::string("VmmPool::init failed: ") + err).c_str());

    constexpr size_t kFourGiB = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    void* stage4g = pool.allocate_stage(kFourGiB, &err);
    CHECK_GATE(stage4g != nullptr, (std::string("allocate_stage(4 GiB) failed: ") + err).c_str());

    // Touch all physical pages so KFD/AMDGPU backs the full 4 GiB allocation
    HIP_CHECK(hipMemset(stage4g, 0x5A, kFourGiB));
    HIP_CHECK(hipDeviceSynchronize());
    const uint64_t vram_active_4g = query_rocm_smi_vram_used_bytes();

    pool.release_stage();
    HIP_CHECK(hipDeviceSynchronize());
    // Allow Linux amdgpu TTM delayed-delete workqueue (~50-150ms) to reap physical BO pages in sysfs
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const uint64_t vram_after_rel = query_rocm_smi_vram_used_bytes();

    const double mib = 1024.0 * 1024.0;
    const int64_t active_delta_b = static_cast<int64_t>(vram_active_4g) - static_cast<int64_t>(vram_baseline);
    const int64_t rel_delta_b = static_cast<int64_t>(vram_after_rel) - static_cast<int64_t>(vram_baseline);
    std::printf("  Mode             : %s (status=%s, granularity=%.2f MiB)\n",
                pool.using_vmm() ? "VMM (hipMemCreate/hipMemMap)" : "fallback (hipMalloc/hipFree)",
                pool.last_status().c_str(),
                static_cast<double>(pool.granularity()) / mib);
    std::printf("  VRAM cold        : %.2f MiB (%llu B)\n", static_cast<double>(vram_cold) / mib,
                static_cast<unsigned long long>(vram_cold));
    std::printf("  VRAM baseline    : %.2f MiB (%llu B)\n", static_cast<double>(vram_baseline) / mib,
                static_cast<unsigned long long>(vram_baseline));
    std::printf("  VRAM @ 4GiB stage: %.2f MiB (delta = %+.2f MiB)\n",
                static_cast<double>(vram_active_4g) / mib,
                static_cast<double>(active_delta_b) / mib);
    std::printf("  VRAM post-release: %.2f MiB (delta vs baseline = %+.2f MiB, gate <= +32.00 MiB)\n",
                static_cast<double>(vram_after_rel) / mib,
                static_cast<double>(rel_delta_b) / mib);

    CHECK_GATE(active_delta_b >= static_cast<int64_t>(3800ULL * 1024ULL * 1024ULL),
               "Active 4 GiB stage must reflect ~4 GiB physical VRAM usage in rocm-smi");
    CHECK_GATE(rel_delta_b <= static_cast<int64_t>(32ULL * 1024ULL * 1024ULL),
               "Post-release VRAM must return to baseline + <= 32 MiB");
    std::printf("  -> VmmPool 4 GiB Release Gate: PASS\n\n");

    std::printf("=== [2/2] MiniMax Audio VAE FP32 BigVGAN GPU Parity & Latency Gate ===\n");
    CHECK_GATE(r9700::audio_vae::audio_vae_hip_kernels_linked(),
               "audio_vae.hip kernels must be linked");

    r9700::SafetensorsMmap ref_st;
    CHECK_GATE(ref_st.open(ref_path, &err),
               (std::string("Failed to open reference safetensors: ") + err).c_str());
    CHECK_GATE(ref_st.has("audio_latent") && ref_st.has("ref_waveform"),
               "ref safetensors must contain audio_latent and ref_waveform");

    const auto& lat_e = ref_st.at("audio_latent");
    const auto& wav_e = ref_st.at("ref_waveform");
    CHECK_GATE(lat_e.dtype == r9700::DType::F32 && lat_e.shape.size() == 4,
               "audio_latent must be 4D F32 [B, 32, 2, T]");
    CHECK_GATE(wav_e.dtype == r9700::DType::F32 && wav_e.shape.size() == 3,
               "ref_waveform must be 3D F32 [B, 2, L]");

    const int32_t B = static_cast<int32_t>(lat_e.shape[0]);
    const int32_t C_lat = static_cast<int32_t>(lat_e.shape[1]);
    const int32_t S_ch = static_cast<int32_t>(lat_e.shape[2]);
    const int32_t T_lat = static_cast<int32_t>(lat_e.shape[3]);
    const int64_t L_out = wav_e.shape[2];

    r9700::audio_vae::MiniMaxAudioVAE vae;
    CHECK_GATE(vae.probe_safetensors(vae_path, &err),
               (std::string("probe_safetensors failed: ") + err).c_str());
    const auto& sc = vae.schema();
    CHECK_GATE(C_lat == sc.latent_channels && S_ch == sc.stereo_channels,
               "Latent shape mismatch against probed Audio VAE schema");
    CHECK_GATE(L_out == static_cast<int64_t>(T_lat) * sc.hop_length,
               "Output waveform length mismatch against T_lat * hop_length");

    const size_t weight_bytes = vae.required_weight_bytes();
    const size_t ws_bytes = vae.required_workspace_bytes(B, S_ch, T_lat);
    const size_t in_bytes = lat_e.nbytes();
    const size_t out_bytes = wav_e.nbytes();
    const size_t total_stage_req = weight_bytes + ws_bytes + in_bytes + out_bytes + (4ULL << 20);

    void* stage_mem = pool.allocate_stage(total_stage_req, &err);
    CHECK_GATE(stage_mem != nullptr,
               (std::string("allocate_stage for Audio VAE failed: ") + err).c_str());

    void* d_weight_buf = pool.sub_alloc(weight_bytes, 256);
    void* d_ws_buf = pool.sub_alloc(ws_bytes, 256);
    auto* d_latents = static_cast<float*>(pool.sub_alloc(in_bytes, 256));
    auto* d_wave_out = static_cast<float*>(pool.sub_alloc(out_bytes, 256));
    CHECK_GATE(d_weight_buf && d_ws_buf && d_latents && d_wave_out,
               "VmmPool::sub_alloc failed for Audio VAE buffers");

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    CHECK_GATE(vae.upload_weights(d_weight_buf, weight_bytes, stream, &err),
               (std::string("upload_weights failed: ") + err).c_str());
    HIP_CHECK(hipMemcpyAsync(d_latents, lat_e.host_ptr, in_bytes, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemsetAsync(d_wave_out, 0, out_bytes, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // Cold run + numerical verification
    CHECK_GATE(vae.decode_gpu(d_latents, d_wave_out, B, S_ch, T_lat, d_ws_buf, ws_bytes, stream, &err),
               (std::string("decode_gpu failed: ") + err).c_str());
    HIP_CHECK(hipStreamSynchronize(stream));
    const uint64_t vram_peak_decode = query_rocm_smi_vram_used_bytes();

    const size_t num_samples_total = out_bytes / sizeof(float);
    std::vector<float> h_wave(num_samples_total, 0.0f);
    HIP_CHECK(hipMemcpy(h_wave.data(), d_wave_out, out_bytes, hipMemcpyDeviceToHost));

    const auto metrics = compute_wave_metrics(
        h_wave.data(), static_cast<const float*>(wav_e.host_ptr), num_samples_total);

    // Warm latency benchmark (5 warmup + 20 timed iterations)
    constexpr int kWarmup = 5;
    constexpr int kIters = 20;
    for (int i = 0; i < kWarmup; ++i) {
        CHECK_GATE(vae.decode_gpu(d_latents, d_wave_out, B, S_ch, T_lat, d_ws_buf, ws_bytes, stream, &err),
                   "decode_gpu warmup failed");
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));
    std::vector<float> times_ms(kIters, 0.0f);
    for (int i = 0; i < kIters; ++i) {
        HIP_CHECK(hipEventRecord(ev_start, stream));
        CHECK_GATE(vae.decode_gpu(d_latents, d_wave_out, B, S_ch, T_lat, d_ws_buf, ws_bytes, stream, &err),
                   "decode_gpu timed iter failed");
        HIP_CHECK(hipEventRecord(ev_stop, stream));
        HIP_CHECK(hipEventSynchronize(ev_stop));
        HIP_CHECK(hipEventElapsedTime(&times_ms[i], ev_start, ev_stop));
    }
    std::sort(times_ms.begin(), times_ms.end());
    const float min_ms = times_ms.front();
    const float median_ms = 0.5f * (times_ms[kIters / 2 - 1] + times_ms[kIters / 2]);
    const float p90_ms = times_ms[static_cast<size_t>(0.9 * kIters)];

    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipStreamDestroy(stream));

    vae.release_device();
    pool.release_stage();
    HIP_CHECK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const uint64_t vram_final = query_rocm_smi_vram_used_bytes();
    const int64_t final_delta_b = static_cast<int64_t>(vram_final) - static_cast<int64_t>(vram_baseline);

    std::printf("  Latent Shape     : [%d, %d, %d, %d] -> Waveform [%d, %d, %lld] @ %d Hz\n",
                B, C_lat, S_ch, T_lat, B, S_ch, static_cast<long long>(L_out), sc.sample_rate);
    std::printf("  Stage Footprint  : weights=%.2f MiB, workspace=%.2f MiB, mapped=%.2f MiB, peak_rocm_smi=%.2f MiB\n",
                static_cast<double>(weight_bytes) / mib,
                static_cast<double>(ws_bytes) / mib,
                static_cast<double>(total_stage_req) / mib,
                static_cast<double>(vram_peak_decode) / mib);
    std::printf("  Parity vs PyTorch: cos_sim=%.7f (gate >0.9999), relL2=%.6e (gate <1e-3), "
                "MAE=%.6e, max_abs=%.6e, PSNR=%.2f dB, NaN/Inf=%zu\n",
                metrics.cos_sim, metrics.rel_l2, metrics.mae, metrics.max_abs,
                metrics.psnr_db, metrics.nan_inf);
    std::printf("  Warm Latency     : median=%.3f ms, P90=%.3f ms, min=%.3f ms (N=%d)\n",
                median_ms, p90_ms, min_ms, kIters);
    std::printf("  Post-VAE Release : %.2f MiB (delta vs baseline = %+.2f MiB)\n",
                static_cast<double>(vram_final) / mib,
                static_cast<double>(final_delta_b) / mib);

    CHECK_GATE(metrics.nan_inf == 0, "Audio VAE output contains NaN/Inf");
    CHECK_GATE(metrics.cos_sim > 0.9999, "Audio VAE cos_sim must exceed 0.9999");
    CHECK_GATE(metrics.rel_l2 < 1e-3, "Audio VAE relL2 must be < 1e-3");
    CHECK_GATE(final_delta_b <= static_cast<int64_t>(32ULL * 1024ULL * 1024ULL),
               "Post-VAE VmmPool release must return VRAM within +32 MiB of baseline");

    std::printf("\n[ALL GATES PASSED] VmmPool + MiniMax Audio VAE GPU verification succeeded!\n");
    return 0;
}
