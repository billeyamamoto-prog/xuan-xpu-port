#include "r9700/paths.hpp"
#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "codecs/audio_vae/audio_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_encoder_gpu.hpp"
#include "codecs/video_vae/video_vae_multiframe_encoder.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

bool check_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        return false;
    }
    return true;
}

#define CHECK(expr) \
    do { \
        if (!check_true((expr), #expr, __LINE__)) return false; \
    } while (0)

bool verify_kernel_symbol_table() {
    // Force linker resolution of every HIP kernel launcher across both .hip translation units
    // without invoking any GPU runtime or launching any kernel.
    volatile uintptr_t sym_acc = 0;
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_pad_waveform_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_snake1d_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_conv1d_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_im2col1d_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_col2ncl_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_residual_center_add_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_ncl_to_nlc_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_nlc_to_ncl_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_layernorm_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_causal_attn_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_head_mean_adaptive_pool_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_geglu_mul_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_add_inplace_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::audio_vae::gpu_enc_kernels::launch_audio_enc_pack_norm_latents_f32);

    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_repack_weight_oikdhw_to_ok);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_ncthw_to_ndhwc);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_ndhwc_to_ncthw_f32);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_temporal_groupnorm_stats_ndhwc);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_temporal_groupnorm_silu_ndhwc);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_causal_im2col3d_ndhwc_tile);
    sym_acc ^= reinterpret_cast<uintptr_t>(&r9700::video_vae::gpu_enc_kernels::launch_video_enc_f32_bias_residual_to_ndhwc);

    CHECK(sym_acc != 0);
    std::printf("[PASS] Linked 21 GPU encoder kernel launchers cleanly (acc=0x%zx)\n", static_cast<size_t>(sym_acc));
    return true;
}

bool verify_audio_encoder_offline(const std::string& audio_st_path) {
    r9700::audio_vae::AudioVaeEncoderGpu gpu_enc;
    r9700::audio_vae::AudioVaeEncoderCpu cpu_enc;
    std::string err;

    // Forbidden INT4 path must be rejected immediately.
    CHECK(!gpu_enc.load("forbidden_audio_int4.safetensors", &err));

    err.clear();
    CHECK(gpu_enc.load(audio_st_path, &err));
    CHECK(gpu_enc.is_loaded());
    CHECK(!gpu_enc.is_staged());

    CHECK(cpu_enc.load(audio_st_path, &err));
    const auto& gs = gpu_enc.schema();
    const auto& cs = cpu_enc.schema();

    CHECK(gs.in_channels == cs.in_channels && gs.in_channels > 0);
    CHECK(gs.d_model_init == cs.d_model_init && gs.d_model_init > 0);
    CHECK(gs.encoder_out_dim == cs.encoder_out_dim && gs.encoder_out_dim > 0);
    CHECK(gs.latent_channels == cs.latent_channels && gs.latent_channels > 0);
    CHECK(gs.hop_length == cs.hop_length && gs.hop_length > 0);
    CHECK(gs.sample_rate == cs.sample_rate);
    CHECK(gs.attn_dim == cs.attn_dim);
    CHECK(gs.attn_heads == cs.attn_heads);
    CHECK(gs.attn_head_dim == cs.attn_head_dim);
    CHECK(gs.mlp_hidden_dim == cs.mlp_hidden_dim);
    CHECK(gs.strides == cs.strides);
    CHECK(gs.latents_mean.size() == cs.latents_mean.size());
    CHECK(gs.latents_std.size() == cs.latents_std.size());
    for (size_t i = 0; i < gs.latents_mean.size(); ++i) {
        CHECK(std::fabs(gs.latents_mean[i] - cs.latents_mean[i]) <= 1e-7f);
        CHECK(std::fabs(gs.latents_std[i] - cs.latents_std[i]) <= 1e-7f);
    }
    CHECK(gpu_enc.required_weight_bytes() > 0);

    // Verify memory budgets for 5s (160,000 samples) and 30s (960,000 samples) stereo @ 32 kHz.
    for (int32_t secs : {5, 30}) {
        const int32_t samples = gs.sample_rate * secs;
        r9700::audio_vae::AudioVaeEncoderMemoryBudget b{};
        CHECK(gpu_enc.plan_memory_budget(1, 2, samples, b, &err));
        CHECK(b.latent_frames == samples / gs.hop_length);
        CHECK(b.pinned_staging_bytes == (32ULL << 20));
        CHECK(b.blaslt_workspace_bytes == (32ULL << 20));
        CHECK((b.total_vmm_mapped_bytes % (2ULL << 20)) == 0);
        CHECK(b.total_vmm_mapped_bytes >= b.total_requested_bytes);
        CHECK(b.total_vmm_mapped_bytes < (2ULL << 30)); // well under 2 GiB
        std::printf(
            "[PASS] AudioVaeEncoderGpu %2ds stereo budget: latent_T=%d weights=%.2f MiB ping_pong=%.2f MiB attn=%.2f MiB VMM_mapped=%.2f MiB pinned=%.0f MiB\n",
            secs, b.latent_frames,
            double(b.weight_bytes) / (1024.0 * 1024.0),
            double(b.ping_pong_bytes) / (1024.0 * 1024.0),
            double(b.attn_mlp_bytes) / (1024.0 * 1024.0),
            double(b.total_vmm_mapped_bytes) / (1024.0 * 1024.0),
            double(b.pinned_staging_bytes) / (1024.0 * 1024.0));
    }
    return true;
}

bool verify_video_encoder_offline(const std::string& video_st_path) {
    r9700::video_vae::VideoVaeEncoderGpu gpu_enc;
    r9700::video_vae::VideoVaeMultiFrameEncoderCpu cpu_enc;
    std::string err;

    CHECK(!gpu_enc.load("forbidden_video_nf4.safetensors", &err));

    err.clear();
    CHECK(gpu_enc.load(video_st_path, &err));
    CHECK(gpu_enc.is_loaded());
    CHECK(!gpu_enc.is_staged());

    CHECK(cpu_enc.load(video_st_path, &err));
    const auto& gs = gpu_enc.schema();
    const auto& cs = cpu_enc.schema();

    CHECK(gs.in_channels == cs.in_channels && gs.in_channels > 0);
    CHECK(gs.base_channels == cs.base_channels && gs.base_channels > 0);
    CHECK(gs.out_channels == cs.out_channels && gs.out_channels > 0);
    CHECK(gs.z_channels == cs.z_channels && gs.z_channels > 0);
    CHECK(gs.num_levels == cs.num_levels && gs.num_levels > 0);
    CHECK(gs.total_res_blocks == cs.total_res_blocks && gs.total_res_blocks > 0);
    CHECK(gs.num_downsamples == cs.num_downsamples);
    CHECK(gs.spatial_downsample_factor == cs.spatial_downsample_factor);
    CHECK(gs.temporal_downsample_factor == cs.temporal_downsample_factor);
    CHECK(gs.clip_length == cs.clip_length);
    CHECK(gs.token_drop == cs.token_drop);
    CHECK(gs.tile_size == cs.tile_size);
    CHECK(gs.tile_overlap_min == cs.tile_overlap_min);
    CHECK(gs.has_quant_conv == cs.has_quant_conv);
    CHECK(gs.space_down == cs.space_down);
    CHECK(gs.time_down == cs.time_down);
    CHECK(gs.latents_mean.size() == cs.latents_mean.size());
    CHECK(gs.latents_std.size() == cs.latents_std.size());
    for (size_t i = 0; i < gs.latents_mean.size(); ++i) {
        CHECK(std::fabs(gs.latents_mean[i] - cs.latents_mean[i]) <= 1e-6f);
        CHECK(std::fabs(gs.latents_std[i] - cs.latents_std[i]) <= 1e-6f);
    }
    CHECK(gpu_enc.compute_dtype() == r9700::DType::F16);
    CHECK(gpu_enc.required_weight_bytes() > 0);

    std::printf(
        "[PASS] VideoVaeEncoderGpu probed: in=%d base=%d z=%d levels=%d res_blocks=%d down=(%dx spatial, %dx temporal) clip=%d drop=%d weights=%.2f MiB\n",
        gs.in_channels, gs.base_channels, gs.z_channels, gs.num_levels, gs.total_res_blocks,
        gs.spatial_downsample_factor, gs.temporal_downsample_factor,
        gs.clip_length, gs.token_drop,
        double(gpu_enc.required_weight_bytes()) / (1024.0 * 1024.0));

    // Memory budget ledger for T=1 (image) and T=17 (causal video clip) at 256x256 tile.
    for (int32_t clip_t : {1, gs.clip_length}) {
        r9700::video_vae::VideoVaeEncoderMemoryBudget b{};
        CHECK(gpu_enc.plan_memory_budget(clip_t, gs.tile_size, gs.tile_size, b, &err));
        CHECK(b.l3_col_tile_bytes == (36ULL << 20));
        CHECK(b.l3_acc_tile_bytes == (16ULL << 20));
        CHECK(b.pinned_staging_bytes == (32ULL << 20));
        CHECK((b.total_vmm_mapped_bytes % (2ULL << 20)) == 0);
        CHECK(b.total_vmm_mapped_bytes >= b.total_requested_bytes);
        CHECK(b.total_vmm_mapped_bytes < (8ULL << 30)); // well within 32 GiB R9700 budget
        std::printf(
            "[PASS] VideoVaeEncoderGpu budget (clip_t=%2d, tile=%dx%d): act=(%.1f, %.1f, %.1f) MiB L3_col=%.0f MiB L3_acc=%.0f MiB VMM_mapped=%.2f MiB\n",
            clip_t, gs.tile_size, gs.tile_size,
            double(b.activation_a_bytes) / (1024.0 * 1024.0),
            double(b.activation_b_bytes) / (1024.0 * 1024.0),
            double(b.activation_c_bytes) / (1024.0 * 1024.0),
            double(b.l3_col_tile_bytes) / (1024.0 * 1024.0),
            double(b.l3_acc_tile_bytes) / (1024.0 * 1024.0),
            double(b.total_vmm_mapped_bytes) / (1024.0 * 1024.0));
    }

    // Verify L3 64MiB resident 3D im2col tiling across heaviest bottleneck layers.
    struct ConvCase {
        int32_t t, h, w, ci, co, kt, kh, kw;
    };
    const std::vector<ConvCase> cases = {
        {17, 256, 256, 3, 128, 3, 3, 3},
        {17, 256, 256, 128, 128, 3, 3, 3},
        {9, 64, 64, 256, 512, 3, 3, 3},
        {5, 32, 32, 1024, 1024, 3, 3, 3},
    };
    for (const auto& c : cases) {
        const auto lp = r9700::video_vae::plan_video_enc_l3_conv3d_tiling(
            c.t, c.h, c.w, c.ci, c.co, c.kt, c.kh, c.kw, 2);
        CHECK(lp.total_tokens == c.t * c.h * c.w);
        CHECK(lp.tile_tokens > 0 && lp.tile_tokens <= lp.total_tokens);
        CHECK(lp.col_tile_bytes <= (36ULL << 20));
        CHECK(lp.acc_tile_bytes <= (16ULL << 20));
        CHECK(lp.col_tile_bytes + lp.acc_tile_bytes <= (52ULL << 20)); // < 64 MiB L3 Infinity Cache
    }
    std::printf("[PASS] L3 64MiB Infinity Cache 3D im2col tile plans verified (col<=36MiB, acc<=16MiB)\n");

    // Verify temporal chunking plans (T=1, T=17, T=81, T=121).
    {
        const auto p1 = r9700::video_vae::plan_temporal_clip_chunks(1, gs.clip_length, gs.token_drop, gs.temporal_downsample_factor);
        CHECK(p1.single_frame_mode && p1.num_chunks == 1 && p1.kept_tokens == 1);

        const auto p17 = r9700::video_vae::plan_temporal_clip_chunks(17, gs.clip_length, gs.token_drop, gs.temporal_downsample_factor);
        CHECK(!p17.single_frame_mode && p17.num_chunks == 1 && p17.tokens_per_chunk == 5 && p17.kept_tokens == 2);

        const auto p81 = r9700::video_vae::plan_temporal_clip_chunks(81, gs.clip_length, gs.token_drop, gs.temporal_downsample_factor);
        CHECK(!p81.single_frame_mode && p81.num_chunks == 5 && p81.raw_total_tokens == 25 && p81.kept_tokens == 22);
        CHECK(p81.chunk_start_frame.back() == 68 && p81.chunk_valid_frames.back() == 13);

        const auto p121 = r9700::video_vae::plan_temporal_clip_chunks(121, gs.clip_length, gs.token_drop, gs.temporal_downsample_factor);
        CHECK(!p121.single_frame_mode && p121.num_chunks == 8 && p121.raw_total_tokens == 40 && p121.kept_tokens == 37);
    }
    std::printf("[PASS] Temporal clip chunking & token_drop plans verified (T=1, 17, 81, 121)\n");

    // Verify spatial tiling plans & feathering boundary invariants.
    const std::vector<std::pair<int32_t, int32_t>> resolutions = {
        {256, 256},
        {480, 832},
        {720, 1280},
        {1088, 1920},
    };
    for (auto [h, w] : resolutions) {
        const auto gp = r9700::video_vae::plan_spatial_tile_grid(
            h, w, gs.tile_size, gs.tile_overlap_min, gs.spatial_downsample_factor);
        CHECK(gp.latent_h == h / gs.spatial_downsample_factor);
        CHECK(gp.latent_w == w / gs.spatial_downsample_factor);
        auto check_axis = [&](const r9700::video_vae::SpatialTileAxisPlan& ax, int32_t full_len) -> bool {
            CHECK(!ax.starts.empty() && ax.starts.size() == ax.lens.size());
            CHECK(ax.starts.front() == 0);
            CHECK(ax.starts.back() + ax.lens.back() == full_len);
            for (size_t i = 0; i < ax.starts.size(); ++i) {
                CHECK((ax.starts[i] % gs.spatial_downsample_factor) == 0);
                CHECK((ax.lens[i] % gs.spatial_downsample_factor) == 0);
                if (i > 0) {
                    const int32_t ov = ax.overlaps[i - 1];
                    CHECK(ov >= gs.tile_overlap_min);
                    CHECK((ov % gs.spatial_downsample_factor) == 0);
                    CHECK(ax.starts[i] == ax.starts[i - 1] + ax.lens[i - 1] - ov);

                    const int32_t lat_ov = ov / gs.spatial_downsample_factor;
                    std::vector<float> wa, wb;
                    r9700::video_vae::compute_linear_feather_ramp(lat_ov, wa, wb);
                    CHECK(static_cast<int32_t>(wa.size()) == lat_ov);
                    CHECK(std::fabs(wa.front() - 1.0f) <= 1e-7f && std::fabs(wb.front() - 0.0f) <= 1e-7f);
                    for (int32_t k = 0; k < lat_ov; ++k) {
                        CHECK(wa[static_cast<size_t>(k)] >= 0.0f && wa[static_cast<size_t>(k)] <= 1.0f);
                        CHECK(wb[static_cast<size_t>(k)] >= 0.0f && wb[static_cast<size_t>(k)] <= 1.0f);
                        CHECK(std::fabs((wa[static_cast<size_t>(k)] + wb[static_cast<size_t>(k)]) - 1.0f) <= 1e-6f);
                        if (k > 0) {
                            CHECK(wb[static_cast<size_t>(k)] > wb[static_cast<size_t>(k - 1)]);
                        }
                    }
                }
            }
            return true;
        };
        CHECK(check_axis(gp.y_axis, h));
        CHECK(check_axis(gp.x_axis, w));
    }
    std::printf("[PASS] Spatial tile grids (tile=256, overlap>=64) & linear feathering boundaries verified\n");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string audio_path = (r9700::default_models_dir() + "/vae/minimax_h3_audio_vae_fp32.safetensors");
    std::string video_path = (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors");
    if (argc >= 2) audio_path = argv[1];
    if (argc >= 3) video_path = argv[2];

    std::printf("=== P2_GPU_ENC_PREP Offline Verification (Zero GPU Touch) ===\n");
    if (!verify_kernel_symbol_table()) return 1;
    if (!verify_audio_encoder_offline(audio_path)) return 1;
    if (!verify_video_encoder_offline(video_path)) return 1;
    std::printf("=== ALL P2_GPU_ENC_PREP OFFLINE CHECKS PASSED ===\n");
    return 0;
}
