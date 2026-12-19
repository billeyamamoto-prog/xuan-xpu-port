#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae.hpp"
#include "r9700/vmm_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);     \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

int test_vmm_helpers() {
    using namespace r9700;
    constexpr size_t k2MiB = 2ULL * 1024ULL * 1024ULL;

    CHECK_TRUE(vmm_align_up(0, k2MiB) == 0, "vmm_align_up(0) == 0");
    CHECK_TRUE(vmm_align_up(1, k2MiB) == k2MiB, "vmm_align_up(1) == 2MiB");
    CHECK_TRUE(vmm_align_up(k2MiB, k2MiB) == k2MiB, "vmm_align_up(2MiB) == 2MiB");
    CHECK_TRUE(vmm_align_up(k2MiB + 256, k2MiB) == 2 * k2MiB, "vmm_align_up(2MiB+256) == 4MiB");

    std::vector<VmmSubRange> ranges;
    size_t mapped = 0;
    CHECK_TRUE(vmm_plan_ranges({1000, 4096, 3ULL * 1024ULL * 1024ULL}, 256, k2MiB, ranges, mapped),
               "vmm_plan_ranges ok");
    CHECK_TRUE(vmm_validate_ranges(ranges, 256, mapped), "vmm_validate_ranges ok");

    VmmPool pool;
    CHECK_TRUE(!pool.has_active_stage(), "initial VmmPool has no active stage");
    CHECK_TRUE(pool.stage_mapped_bytes() == 0, "initial stage_mapped_bytes == 0");
    pool.release_stage();

    std::printf("[PASS] VmmPool alignment, range layout, and CPU fallback state (%s)\n",
                pool.last_status().c_str());
    return 0;
}

int test_pure_math_filters_and_snake() {
    using namespace r9700::audio_vae;

    const auto computed_filter = compute_kaiser_sinc_filter1d(0.5 / 2.0, 0.6 / 2.0, 12);
    CHECK_TRUE(computed_filter.size() == 12, "Kaiser-sinc filter length == 12");

    float filter_sum = 0.0f;
    for (float v : computed_filter) filter_sum += v;
    CHECK_TRUE(std::abs(filter_sum - 1.0f) < 1e-6f, "Kaiser-sinc filter normalized sum == 1");

    std::vector<float> dc_in(32, 0.75f), dc_up(64, 0.0f), dc_down(32, 0.0f);
    upsample1d_cpu(dc_in.data(), computed_filter.data(), dc_up.data(), 1, 1, 32, 2, 12);
    downsample1d_cpu(dc_up.data(), computed_filter.data(), dc_down.data(), 1, 1, 64, 2, 12);
    for (int i = 0; i < 32; ++i) {
        CHECK_TRUE(std::abs(dc_up[2 * i] - 0.75f) < 1e-5f, "UpSample1d preserves DC");
        CHECK_TRUE(std::abs(dc_down[i] - 0.75f) < 1e-5f, "DownSample1d preserves DC");
    }

    constexpr int kCh = 8;
    constexpr int kT = 17;
    std::vector<float> log_alpha(kCh), log_beta(kCh);
    for (int c = 0; c < kCh; ++c) {
        log_alpha[c] = -0.5f + 0.2f * static_cast<float>(c);
        log_beta[c] = -0.3f + 0.15f * static_cast<float>(c);
    }
    std::vector<float> test_x(kCh * kT), test_y(kCh * kT, 0.0f);
    for (size_t i = 0; i < test_x.size(); ++i) {
        test_x[i] = -2.5f + 0.05f * static_cast<float>(i);
    }
    snake_beta_cpu(test_x.data(), log_alpha.data(), log_beta.data(), test_y.data(), 1, kCh, kT);
    float max_snake_err = 0.0f;
    for (int c = 0; c < kCh; ++c) {
        const double a = std::exp(static_cast<double>(log_alpha[c]));
        const double b = std::exp(static_cast<double>(log_beta[c]));
        CHECK_TRUE(std::abs(snake_beta_scalar(0.0f, log_alpha[c], log_beta[c])) == 0.0f,
                   "SnakeBeta(0) == 0");
        for (int t = 0; t < kT; ++t) {
            const size_t idx = static_cast<size_t>(c) * kT + static_cast<size_t>(t);
            const double xv = static_cast<double>(test_x[idx]);
            const double s = std::sin(a * xv);
            const double ref = xv + (s * s) / (b + 1e-9);
            const float got = test_y[idx];
            CHECK_TRUE(got >= test_x[idx] - 1e-7f, "SnakeBeta(x) >= x");
            max_snake_err = std::max(max_snake_err, static_cast<float>(std::abs(static_cast<double>(got) - ref)));
        }
    }
    CHECK_TRUE(max_snake_err < 1e-6f, "Synthetic SnakeBeta matches exact formula");
    std::printf("[PASS] Pure-math Kaiser-sinc DC preservation and SnakeBeta verified (max_err=%.3e)\n",
                static_cast<double>(max_snake_err));
    return 0;
}

int test_safetensors_and_math() {
    using namespace r9700::audio_vae;

    const std::string model_path = (r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors");
    if (!std::filesystem::exists(model_path) && !require_real_models()) {
        std::printf("[SKIP] real Audio VAE checkpoint not present: %s\n", model_path.c_str());
        return 0;
    }

    MiniMaxAudioVAE vae;
    std::string err;
    CHECK_TRUE(vae.probe_safetensors(model_path, &err),
               (std::string("probe_safetensors failed: ") + err).c_str());

    const auto& sc = vae.schema();
    std::printf("[INFO] Probed Audio VAE: total_tensors=%zu (decoder=%zu, encoder=%zu), "
                "sample_rate=%d, C_lat=%d, latent_dim=%d, init_ch=%d, ups=%d, hop=%d, "
                "decoder_weight_mib=%.2f\n",
                sc.total_tensors, sc.decoder_tensors, sc.encoder_tensors,
                sc.sample_rate, sc.latent_channels, sc.latent_dim, sc.upsample_initial_ch,
                sc.num_upsamples, sc.hop_length,
                static_cast<double>(vae.required_weight_bytes()) / (1024.0 * 1024.0));

    CHECK_TRUE(sc.total_tensors == 917, "Expected exactly 917 tensors in minimax_h3_audio_vae_fp32");
    CHECK_TRUE(sc.decoder_tensors == 781 && sc.encoder_tensors == 136, "Expected 781 decoder + 136 encoder tensors");
    CHECK_TRUE(sc.sample_rate == 32000, "Expected 32kHz sample rate");
    CHECK_TRUE(sc.latent_channels == 32, "Expected 32 latent channels");
    CHECK_TRUE(sc.stereo_channels == 2, "Expected 2 stereo channels");
    CHECK_TRUE(sc.latent_dim == 2048, "Expected latent_dim == 2048");
    CHECK_TRUE(sc.upsample_initial_ch == 1024, "Expected upsample_initial_ch == 1024");
    CHECK_TRUE(sc.hop_length == 800, "Expected hop_length == 800");
    CHECK_TRUE(sc.meta_latents_mean.size() == 32 && sc.meta_latents_std.size() == 32,
               "Parsed 32-dim latents_mean/latents_std from __metadata__");

    float max_meta_diff = 0.0f;
    for (size_t i = 0; i < 32; ++i) {
        max_meta_diff = std::max(max_meta_diff, std::abs(sc.latents_mean[i] - sc.meta_latents_mean[i]));
        max_meta_diff = std::max(max_meta_diff, std::abs(sc.latents_std[i] - sc.meta_latents_std[i]));
        CHECK_TRUE(std::isfinite(sc.latents_mean[i]) && std::isfinite(sc.latents_std[i]) && sc.latents_std[i] > 0.0f,
                   "latents_mean / latents_std finite and positive std");
    }
    CHECK_TRUE(max_meta_diff < 1e-6f, "Tensor latents_mean/std matches __metadata__ JSON < 1e-6");

    const auto computed_filter = compute_kaiser_sinc_filter1d(0.5 / 2.0, 0.6 / 2.0, 12);
    float max_filter_err = 0.0f;
    auto check_filter_ptr = [&](const float* ckpt_f) {
        for (int i = 0; i < 12; ++i) {
            max_filter_err = std::max(max_filter_err, std::abs(computed_filter[static_cast<size_t>(i)] - ckpt_f[i]));
        }
    };
    check_filter_ptr(vae.activation_post().up_filter);
    check_filter_ptr(vae.activation_post().down_filter);
    for (const auto& rb : vae.resblocks()) {
        for (const auto& act : rb.activations) {
            check_filter_ptr(act.up_filter);
            check_filter_ptr(act.down_filter);
        }
    }
    std::printf("[INFO] Kaiser-sinc max error vs all %zu checkpoint filters: %.3e\n",
                vae.resblocks().size() * 6 * 2 + 2, static_cast<double>(max_filter_err));
    CHECK_TRUE(max_filter_err < 1e-6f, "Kaiser-sinc filter matches audio_vae.py / safetensors < 1e-6");

    const auto& post_act = vae.activation_post();
    std::vector<float> test_x(static_cast<size_t>(post_act.channels) * 17);
    std::vector<float> test_y(test_x.size(), 0.0f);
    for (size_t i = 0; i < test_x.size(); ++i) {
        test_x[i] = -2.5f + 0.05f * static_cast<float>(i);
    }
    snake_beta_cpu(test_x.data(), post_act.log_alpha, post_act.log_beta,
                   test_y.data(), 1, post_act.channels, 17);

    float max_snake_err = 0.0f;
    for (int c = 0; c < post_act.channels; ++c) {
        const double a = std::exp(static_cast<double>(post_act.log_alpha[c]));
        const double b = std::exp(static_cast<double>(post_act.log_beta[c]));
        CHECK_TRUE(std::abs(snake_beta_scalar(0.0f, post_act.log_alpha[c], post_act.log_beta[c])) == 0.0f,
                   "SnakeBeta(0) == 0");
        for (int t = 0; t < 17; ++t) {
            const size_t idx = static_cast<size_t>(c) * 17 + static_cast<size_t>(t);
            const double xv = static_cast<double>(test_x[idx]);
            const double s = std::sin(a * xv);
            const double ref = xv + (s * s) / (b + 1e-9);
            const float got = test_y[idx];
            CHECK_TRUE(got >= test_x[idx] - 1e-7f, "SnakeBeta(x) >= x");
            max_snake_err = std::max(max_snake_err, static_cast<float>(std::abs(static_cast<double>(got) - ref)));
        }
    }
    std::printf("[INFO] SnakeBeta max error vs FP64 reference: %.3e\n", static_cast<double>(max_snake_err));
    CHECK_TRUE(max_snake_err < 1e-6f, "SnakeBeta matches exact formula x + 1/(exp(beta)+1e-9)*sin^2(exp(alpha)*x)");

    const size_t ws_bytes = vae.required_workspace_bytes(1, 2, 124);
    CHECK_TRUE(ws_bytes > 0 && (ws_bytes % 256) == 0, "Workspace calculation valid");
    std::printf("[PASS] Safetensors 917-tensor dynamic probe, Kaiser-sinc, and SnakeBeta verified (ws_124=%.2f MiB)\n",
                static_cast<double>(ws_bytes) / (1024.0 * 1024.0));
    return 0;
}

} // namespace

int main() {
    if (test_vmm_helpers() != 0) return 1;
    if (test_pure_math_filters_and_snake() != 0) return 1;
    if (test_safetensors_and_math() != 0) return 1;
    std::printf("ALL_AUDIO_VAE_CPU_TESTS_PASSED\n");
    return 0;
}
