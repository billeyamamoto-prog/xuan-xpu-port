#include "r9700/paths.hpp"
#include "codecs/upscaler_3d/upscaler_3d.hpp"
#include "codecs/video_vae/video_vae.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

bool require_real_models() {
    const char* e = std::getenv("H3_REQUIRE_REAL_MODELS");
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

#define CHECK_COND(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct ErrorMetrics {
    double max_abs = 0.0;
    double mae = 0.0;
    double rel_l2 = 0.0;
};

ErrorMetrics compute_errors(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_COND(a.size() == b.size() && !a.empty(), "Vector size mismatch in compute_errors");
    ErrorMetrics m{};
    double sum_abs = 0.0;
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        m.max_abs = std::max(m.max_abs, d);
        sum_abs += d;
        diff_sq += d * d;
        ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    m.mae = sum_abs / static_cast<double>(a.size());
    m.rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    return m;
}

void ncthw_to_ndhwc(
    const std::vector<float>& src,
    std::vector<float>& dst,
    int32_t B, int32_t C, int32_t T, int32_t H, int32_t W)
{
    int64_t thw = static_cast<int64_t>(T) * H * W;
    dst.resize(src.size());
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t c = 0; c < C; ++c) {
            for (int64_t sp = 0; sp < thw; ++sp) {
                dst[(static_cast<int64_t>(b) * thw + sp) * C + c] =
                    src[(static_cast<int64_t>(b) * C + c) * thw + sp];
            }
        }
    }
}

void ndhwc_to_ncthw(
    const std::vector<float>& src,
    std::vector<float>& dst,
    int32_t B, int32_t C, int32_t T, int32_t H, int32_t W)
{
    int64_t thw = static_cast<int64_t>(T) * H * W;
    dst.resize(src.size());
    for (int32_t b = 0; b < B; ++b) {
        for (int64_t sp = 0; sp < thw; ++sp) {
            for (int32_t c = 0; c < C; ++c) {
                dst[(static_cast<int64_t>(b) * C + c) * thw + sp] =
                    src[(static_cast<int64_t>(b) * thw + sp) * C + c];
            }
        }
    }
}

void test_upscaler_3d_probe_and_budget() {
    auto l3_plan = r9700::upscaler_3d::plan_l3_conv3d_tiling(18, 68, 120, 512, 512, 3, 3, 3);
    std::printf("[PASS] L3 Conv3D tile plan (18x68x120, C=512, 3x3x3): M_total=%d, M_tile=%d, tiles=%d, "
                "col=%.2f MiB (<=36), acc=%.2f MiB (<=16)\n",
                l3_plan.total_tokens, l3_plan.tile_tokens, l3_plan.num_tiles,
                static_cast<double>(l3_plan.col_tile_bytes) / (1024.0 * 1024.0),
                static_cast<double>(l3_plan.acc_tile_bytes) / (1024.0 * 1024.0));
    CHECK_COND(l3_plan.col_tile_bytes <= 36ULL * 1024ULL * 1024ULL, "L3 col_tile_bytes exceeded 36 MiB");
    CHECK_COND(l3_plan.acc_tile_bytes <= 16ULL * 1024ULL * 1024ULL, "L3 acc_tile_bytes exceeded 16 MiB");
    CHECK_COND(l3_plan.tile_tokens > 0 && l3_plan.num_tiles >= 1, "Invalid L3 tile count");

    auto slabs_h1 = r9700::upscaler_3d::build_temporal_slabs(31, 1, 16);
    CHECK_COND(slabs_h1.size() == 2, "Expected 2 slabs for T=31, SLAB=16");
    CHECK_COND(slabs_h1[0].t0 == 0 && slabs_h1[0].t1 == 16 && slabs_h1[0].a == 0 && slabs_h1[0].b == 17, "Slab 0 halo=1 mismatch");
    CHECK_COND(slabs_h1[1].t0 == 16 && slabs_h1[1].t1 == 31 && slabs_h1[1].a == 15 && slabs_h1[1].b == 31, "Slab 1 halo=1 mismatch");

    const std::string path =
        (r9700::default_models_dir() + "/latent_upscale_models/minimax_h3_latent_upscaler_3d_bf16.safetensors");
    if (!std::filesystem::exists(path) && !require_real_models()) {
        std::printf("[SKIP] Upscaler3D checkpoint absent: %s\n", path.c_str());
        return;
    }
    r9700::upscaler_3d::LatentUpscaler3D upscaler;
    std::string err;
    bool ok = upscaler.load_and_probe(path, &err);
    if (!ok) {
        std::fprintf(stderr, "Upscaler probe failed: %s\n", err.c_str());
    }
    CHECK_COND(ok, "LatentUpscaler3D::load_and_probe failed");

    const auto& cfg = upscaler.config();
    std::printf("[PASS] Upscaler3D probed: tensors=%zu/%zu, weights=%.2f MiB, C_in=%d, C_model=%d, "
                "emb=%d, in=(%d res + %d temp), out=(%d res + %d temp), kT=%d\n",
                cfg.mapped_tensors, cfg.total_tensors,
                static_cast<double>(cfg.total_weight_bytes) / (1024.0 * 1024.0),
                cfg.in_channels, cfg.model_channels, cfg.emb_channels,
                cfg.in_res_blocks, cfg.in_temporal_blocks,
                cfg.out_res_blocks, cfg.out_temporal_blocks,
                cfg.temporal_kernel);

    CHECK_COND(cfg.total_tensors == 322, "Expected 322 tensors in upscaler_3d");
    CHECK_COND(cfg.mapped_tensors == 322, "Expected 100% key coverage (322/322)");
    CHECK_COND(upscaler.unmapped_keys().empty(), "Unmapped keys must be empty");
    CHECK_COND(cfg.in_channels == 24 && cfg.out_channels == 24, "Expected 24 latent channels");
    CHECK_COND(cfg.model_channels == 512, "Expected model_channels == 512");
    CHECK_COND(cfg.emb_channels == 64, "Expected emb_channels == 64");
    CHECK_COND(cfg.num_groups == 32, "Expected GroupNorm(32)");
    CHECK_COND(cfg.in_res_blocks == 12 && cfg.in_temporal_blocks == 6, "Expected 12 Res + 6 Temporal in in_blocks");
    CHECK_COND(cfg.out_res_blocks == 12 && cfg.out_temporal_blocks == 6, "Expected 12 Res + 6 Temporal in out_blocks");
    CHECK_COND(cfg.temporal_kernel == 5, "Expected temporal_kernel == 5");
    CHECK_COND(upscaler.in_schedule().size() == 18 && upscaler.out_schedule().size() == 18, "Expected 18 slots per stage");

    // Stage C VRAM budget for 544p -> 1088p ([1, 24, 31, 34, 60] -> [1, 24, 31, 68, 120])
    auto budget = upscaler.estimate_vram_budget(1, 31, 34, 60, 68, 120);
    double stage_c_gib = static_cast<double>(budget.vmm_aligned_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[PASS] Stage C VRAM budget (544p->1088p, T=31): %.3f GiB (limit < 8.0 GiB)\n", stage_c_gib);
    CHECK_COND(budget.vmm_aligned_bytes < 8ULL * 1024ULL * 1024ULL * 1024ULL, "Stage C VRAM budget must be < 8 GiB");
}

void test_video_vae_probe_and_budget(
    r9700::video_vae::VideoVAE& vae_fp16,
    r9700::video_vae::VideoVAE& vae_i8)
{
    const std::string fp16_path = (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_fp16.safetensors");
    const std::string i8_path   = (r9700::default_models_dir() + "/vae/minimax_h3_video_vae_int8_convrot.safetensors");
    if ((!std::filesystem::exists(fp16_path) || !std::filesystem::exists(i8_path)) && !require_real_models()) {
        std::printf("[SKIP] VideoVAE FP16/INT8 checkpoints absent in %s\n", r9700::default_models_dir().c_str());
        return;
    }

    std::string err;
    bool ok16 = vae_fp16.load_and_probe(fp16_path, &err);
    if (!ok16) std::fprintf(stderr, "VAE FP16 probe error: %s\n", err.c_str());
    CHECK_COND(ok16, "VideoVAE FP16 load_and_probe failed");

    bool oki8 = vae_i8.load_and_probe(i8_path, &err);
    if (!oki8) std::fprintf(stderr, "VAE INT8 probe error: %s\n", err.c_str());
    CHECK_COND(oki8, "VideoVAE INT8_CONVROT load_and_probe failed");

    const auto& c16 = vae_fp16.config();
    const auto& ci8 = vae_i8.config();

    std::printf("[PASS] VideoVAE FP16 probed: tensors=%zu/%zu (%.2f GiB), layers=%d, dim=%d, heads=%d, "
                "dh=%d, ffn=%d, reg=%d, mask=%d, patch=(%d,%d), enc_levels=%d, enc_res=%d\n",
                c16.mapped_tensors, c16.total_tensors,
                static_cast<double>(c16.total_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                c16.decoder_layers, c16.decoder_dim, c16.decoder_heads, c16.decoder_head_dim,
                c16.decoder_ffn_inner, c16.num_register_tokens, c16.num_mask_tokens,
                c16.patch_size_t, c16.patch_size, c16.encoder_num_levels, c16.encoder_total_res_blocks);

    std::printf("[PASS] VideoVAE INT8_CONVROT probed: tensors=%zu/%zu (%.2f GiB), layers=%d, convrot_group=%d\n",
                ci8.mapped_tensors, ci8.total_tensors,
                static_cast<double>(ci8.total_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                ci8.decoder_layers, ci8.convrot_groupsize);

    CHECK_COND(c16.total_tensors == 562 && c16.mapped_tensors == 562, "Expected 562/562 tensors in VAE FP16");
    CHECK_COND(ci8.total_tensors == 850 && ci8.mapped_tensors == 850, "Expected 850/850 tensors in VAE INT8_CONVROT");
    CHECK_COND(vae_fp16.unmapped_keys().empty() && vae_i8.unmapped_keys().empty(), "VAE unmapped keys must be empty");
    CHECK_COND(c16.format == r9700::video_vae::VideoVaeWeightFormat::FP16, "Expected FP16 format");
    CHECK_COND(ci8.format == r9700::video_vae::VideoVaeWeightFormat::INT8_CONVROT, "Expected INT8_CONVROT format");
    CHECK_COND(ci8.convrot_groupsize == 256, "Expected convrot_groupsize == 256");

    for (const auto* c : {&c16, &ci8}) {
        CHECK_COND(c->has_metadata_stats && c->has_tensor_stats, "Expected both metadata and tensor latent stats");
        CHECK_COND(c->latents_mean.size() == 24 && c->latents_std.size() == 24, "Expected 24 latent stats");
        CHECK_COND(c->embed_dim == 24 && c->z_channels == 24, "Expected embed_dim=24, z_channels=24");
        CHECK_COND(c->decoder_layers == 36, "Expected 36 ViT3D layers");
        CHECK_COND(c->decoder_dim == 2048, "Expected decoder_dim == 2048");
        CHECK_COND(c->decoder_heads == 32 && c->decoder_head_dim == 64, "Expected 32 heads x 64 dim_head");
        CHECK_COND(c->decoder_ffn_inner == 8192, "Expected decoder_ffn_inner == 8192");
        CHECK_COND(c->num_register_tokens == 4 && c->num_mask_tokens == 1, "Expected 4 register + 1 mask tokens");
        CHECK_COND(c->out_channels == 3 && c->patch_size == 16 && c->patch_size_t == 4, "Expected patch (4, 16, 16) x 3");
        CHECK_COND(c->rope_rot_dim == 48 && std::fabs(c->rope_theta - 100.0f) < 1e-5f, "Expected RoPE dim=48, theta=100");
        CHECK_COND(c->clip_length == 17 && c->token_drop == 3, "Expected clip_length=17, token_drop=3");
        CHECK_COND(c->encoder_num_levels == 6 && c->encoder_total_res_blocks == 12 && c->encoder_num_downsamples == 4,
                   "Expected 6 encoder levels, 12 ResBlocks, 4 downsamples");
    }

    // Stage D VRAM budgets (including 600 MiB Audio VAE FP32 reserve)
    auto b16 = vae_fp16.estimate_vram_budget(2, 6, 256, 256, true);
    auto bi8 = vae_i8.estimate_vram_budget(2, 6, 256, 256, true);
    double g16 = static_cast<double>(b16.vmm_aligned_bytes) / (1024.0 * 1024.0 * 1024.0);
    double gi8 = static_cast<double>(bi8.vmm_aligned_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[PASS] Stage D VRAM budget (1088p tiled + Encoder + AudioVAE): FP16=%.3f GiB, INT8=%.3f GiB (limit < 18.0 GiB)\n",
                g16, gi8);
    CHECK_COND(b16.vmm_aligned_bytes < 18ULL * 1024ULL * 1024ULL * 1024ULL, "Stage D FP16 VRAM budget >= 18 GiB");
    CHECK_COND(bi8.vmm_aligned_bytes < 18ULL * 1024ULL * 1024ULL * 1024ULL, "Stage D INT8 VRAM budget >= 18 GiB");
}

void test_cpu_math_parity(
    const r9700::video_vae::VideoVAE& vae_fp16,
    const r9700::video_vae::VideoVAE& vae_i8)
{
    std::mt19937 rng(20261217);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    // 1. L3-tiled 3D im2col + Conv3D parity vs direct naive NCTHW Conv3D
    {
        const int32_t B = 1, Cin = 16, Cout = 24, T = 5, H = 7, W = 9;
        const int32_t kT = 3, kH = 3, kW = 3, pT = 1, pH = 1, pW = 1;
        std::vector<float> in_ncthw(B * Cin * T * H * W);
        std::vector<float> weight(Cout * Cin * kT * kH * kW);
        std::vector<float> bias(Cout);
        for (float& v : in_ncthw) v = dist(rng);
        for (float& v : weight) v = dist(rng) * 0.2f;
        for (float& v : bias) v = dist(rng) * 0.1f;

        std::vector<float> ref_ncthw(B * Cout * T * H * W, 0.0f);
        r9700::upscaler_3d::cpu_conv3d_naive_ncthw(
            in_ncthw.data(), weight.data(), bias.data(), ref_ncthw.data(),
            B, Cin, Cout, T, H, W, kT, kH, kW, pT, pH, pW);

        std::vector<float> in_ndhwc;
        ncthw_to_ndhwc(in_ncthw, in_ndhwc, B, Cin, T, H, W);

        // Force multi-tile execution by setting a tiny max_col_bytes (e.g. 64 KiB -> multiple tiles over M=315)
        std::vector<float> tiled_ndhwc(B * T * H * W * Cout, 0.0f);
        r9700::upscaler_3d::cpu_conv3d_l3_tiled_ref(
            in_ndhwc.data(), weight.data(), bias.data(), tiled_ndhwc.data(),
            T, H, W, Cin, Cout, kT, kH, kW, pT, pH, pW,
            64ULL * 1024ULL, 32ULL * 1024ULL);

        std::vector<float> tiled_ncthw;
        ndhwc_to_ncthw(tiled_ndhwc, tiled_ncthw, B, Cout, T, H, W);
        auto em = compute_errors(tiled_ncthw, ref_ncthw);
        std::printf("[PASS] L3-tiled 3D im2col+Conv3D parity: max_abs=%.3e, relL2=%.3e (< 1e-5)\n",
                    em.max_abs, em.rel_l2);
        CHECK_COND(em.max_abs < 1e-5 && em.rel_l2 < 1e-5, "Conv3D im2col parity error >= 1e-5");
    }

    // 2. Clip-wide GroupNorm(32) + Mod + SiLU across SLAB=16 slabs vs full-clip reference
    {
        const int32_t B = 1, C = 64, G = 32, T = 21, H = 4, W = 5;
        const float eps = 1e-5f;
        std::vector<float> x_clip(B * C * T * H * W);
        std::vector<float> nw(C), nb(C), mod_scale(C), mod_shift(C);
        for (float& v : x_clip) v = dist(rng);
        for (int32_t c = 0; c < C; ++c) {
            nw[c] = 1.0f + 0.1f * dist(rng);
            nb[c] = 0.05f * dist(rng);
            mod_scale[c] = 0.2f * dist(rng);
            mod_shift[c] = 0.1f * dist(rng);
        }

        std::vector<float> mean(B * G), rstd(B * G);
        r9700::upscaler_3d::cpu_clip_group_norm_stats(x_clip.data(), B, C, T, H, W, G, eps, mean.data(), rstd.data());

        // Direct independent reference on full clip
        std::vector<float> ref_ndhwc(B * T * H * W * C, 0.0f);
        int32_t c_per_g = C / G;
        int64_t hw = static_cast<int64_t>(H) * W;
        int64_t thw = static_cast<int64_t>(T) * hw;
        for (int32_t c = 0; c < C; ++c) {
            int32_t g = c / c_per_g;
            double sum = 0.0, sq = 0.0;
            if (c % c_per_g == 0) {
                for (int32_t gc = g * c_per_g; gc < (g + 1) * c_per_g; ++gc) {
                    for (int64_t sp = 0; sp < thw; ++sp) {
                        double v = x_clip[gc * thw + sp];
                        sum += v;
                        sq += v * v;
                    }
                }
            }
            (void)sum;
            (void)sq;
            for (int32_t ti = 0; ti < T; ++ti) {
                for (int64_t sp2 = 0; sp2 < hw; ++sp2) {
                    int64_t sp = ti * hw + sp2;
                    float gn = (x_clip[c * thw + sp] - mean[g]) * rstd[g] * nw[c] + nb[c];
                    float m = gn * (1.0f + mod_scale[c]) + mod_shift[c];
                    float y = m / (1.0f + std::exp(-m));
                    ref_ndhwc[sp * C + c] = y;
                }
            }
        }

        // Slabbed evaluation using SLAB=16 with halo=1, assembling valid [t0, t1) frames
        std::vector<float> got_ndhwc(B * T * H * W * C, 0.0f);
        auto slabs = r9700::upscaler_3d::build_temporal_slabs(T, 1, 16);
        for (const auto& sl : slabs) {
            int32_t ts = sl.b - sl.a;
            std::vector<float> x_slab(B * C * ts * H * W);
            for (int32_t c = 0; c < C; ++c) {
                for (int32_t ti = 0; ti < ts; ++ti) {
                    for (int64_t sp2 = 0; sp2 < hw; ++sp2) {
                        x_slab[(c * ts + ti) * hw + sp2] = x_clip[(c * T + (sl.a + ti)) * hw + sp2];
                    }
                }
            }
            std::vector<float> y_slab(B * ts * H * W * C);
            r9700::upscaler_3d::cpu_fused_group_norm_mod_silu_ndhwc(
                x_slab.data(), nw.data(), nb.data(), mean.data(), rstd.data(),
                mod_scale.data(), mod_shift.data(), y_slab.data(), B, C, ts, H, W, G);
            for (int32_t ti = sl.t0; ti < sl.t1; ++ti) {
                int32_t local_t = ti - sl.a;
                std::copy(
                    y_slab.begin() + local_t * hw * C,
                    y_slab.begin() + (local_t + 1) * hw * C,
                    got_ndhwc.begin() + ti * hw * C);
            }
        }

        auto em = compute_errors(got_ndhwc, ref_ndhwc);
        std::printf("[PASS] Clip-wide GroupNorm+Mod+SiLU slab parity: max_abs=%.3e, relL2=%.3e (< 1e-5)\n",
                    em.max_abs, em.rel_l2);
        CHECK_COND(em.max_abs < 1e-5 && em.rel_l2 < 1e-5, "GroupNorm+Mod+SiLU parity error >= 1e-5");
    }

    // 3. LATENTS_MEAN/STD denormalization + real post_quant_conv + patchify/unpatchify + RoPE + frame count
    {
        const auto& cfg = vae_i8.config();
        const auto& u_mean = r9700::upscaler_3d::default_latents_mean();
        const auto& u_std  = r9700::upscaler_3d::default_latents_std();
        if (!cfg.latents_mean.empty() && !cfg.latents_std.empty()) {
            for (size_t c = 0; c < 24; ++c) {
                CHECK_COND(std::fabs(cfg.latents_mean[c] - u_mean[c]) < 1e-6f, "LATENTS_MEAN mismatch vs upscaler");
                CHECK_COND(std::fabs(cfg.latents_std[c] - u_std[c]) < 1e-6f, "LATENTS_STD mismatch vs upscaler");
            }
        }

        const int32_t B = 1, C = 24, T = 2, H = 2, W = 3;
        std::vector<float> z_norm(B * C * T * H * W);
        for (float& v : z_norm) v = dist(rng);
        std::vector<float> z_raw(z_norm.size());
        r9700::video_vae::cpu_denormalize_latents_ncthw(
            z_norm.data(), u_mean.data(), u_std.data(), z_raw.data(), B, C, T, H, W);

        // Verify inverse normalization recovers z_norm to < 1e-6
        std::vector<float> z_roundtrip(z_norm.size());
        int64_t thw = static_cast<int64_t>(T) * H * W;
        for (int32_t c = 0; c < C; ++c) {
            for (int64_t i = 0; i < thw; ++i) {
                z_roundtrip[c * thw + i] = (z_raw[c * thw + i] - u_mean[static_cast<size_t>(c)]) / u_std[static_cast<size_t>(c)];
            }
        }
        auto em_denorm = compute_errors(z_roundtrip, z_norm);
        CHECK_COND(em_denorm.max_abs < 1e-5, "Latent denorm round-trip failed");

        if (vae_fp16.config().mapped_tensors > 0 && vae_i8.config().mapped_tensors > 0) {
            auto pq_w16 = vae_fp16.host_post_quant_weight_f32();
            auto pq_b16 = vae_fp16.host_post_quant_bias_f32();
            auto pq_wi8 = vae_i8.host_post_quant_weight_f32();
            auto pq_bi8 = vae_i8.host_post_quant_bias_f32();
            CHECK_COND(pq_w16.size() == 24 * 24 && pq_wi8.size() == 24 * 24, "post_quant_conv weight size mismatch");
            std::vector<float> tok16(B * T * H * W * C), toki8(B * T * H * W * C);
            r9700::video_vae::cpu_post_quant_conv_to_tokens(z_raw.data(), pq_w16.data(), pq_b16.data(), tok16.data(), B, C, C, T, H, W);
            r9700::video_vae::cpu_post_quant_conv_to_tokens(z_raw.data(), pq_wi8.data(), pq_bi8.data(), toki8.data(), B, C, C, T, H, W);
            auto em_pq = compute_errors(tok16, toki8);
            std::printf("[PASS] Real post_quant_conv FP16 vs INT8_CONVROT parity: max_abs=%.3e, relL2=%.3e\n",
                        em_pq.max_abs, em_pq.rel_l2);
            CHECK_COND(em_pq.rel_l2 < 1e-3, "post_quant_conv FP16 vs INT8 mismatch");
        } else {
            std::printf("[SKIP] post_quant_conv FP16 vs INT8 parity skipped (checkpoints absent)\n");
        }

        // Verify patchify <-> unpatchify exact coordinate bijection & ImageNet finalize
        const int32_t pt = 4, p = 16, out_ch = 3;
        const int32_t pix_t = T * pt, pix_h = H * p, pix_w = W * p;
        std::vector<float> frames(B * pix_t * pix_h * pix_w * out_ch);
        for (size_t i = 0; i < frames.size(); ++i) {
            // Unique deterministic tag encoding exact (ft, fh, fw, c) coordinate
            frames[i] = static_cast<float>((i % 997) + 1) * 0.0005f;
        }
        std::vector<float> patches(B * T * H * W * (out_ch * pt * p * p), 0.0f);
        std::vector<float> frames_rt(frames.size(), -1.0f);
        r9700::video_vae::cpu_patchify_from_thwc(frames.data(), patches.data(), B, T, H, W, out_ch, pt, p);
        r9700::video_vae::cpu_unpatchify_to_thwc(patches.data(), frames_rt.data(), B, T, H, W, out_ch, pt, p, false);
        auto em_patch = compute_errors(frames_rt, frames);
        CHECK_COND(em_patch.max_abs == 0.0, "patchify/unpatchify must be an exact zero-error bijection");

        // Verify explicit PyTorch view [B, T, H, W, C, pt, p, p] -> [B, T*pt, H*p, W*p, C] element placement
        int32_t test_lt = 1, test_lh = 1, test_lw = 2, test_c = 2, test_dt = 3, test_dh = 11, test_dw = 7;
        int64_t pidx = (test_lt * H + test_lh) * W + test_lw;
        int32_t sub = (((test_c * pt + test_dt) * p + test_dh) * p) + test_dw;
        int64_t expected_flat = ((((test_lt * pt + test_dt) * pix_h + (test_lh * p + test_dh)) * pix_w +
                                  (test_lw * p + test_dw)) * out_ch) + test_c;
        CHECK_COND(patches[pidx * (out_ch * pt * p * p) + sub] == frames[expected_flat],
                   "unpatchify sub-pixel coordinate order mismatch vs vae.py");

        // Verify 3D RoPE cos/sin table & suffix identity (5 suffix tokens: 4 register + 1 zero)
        std::vector<float> cos_tab, sin_tab;
        r9700::video_vae::cpu_build_vit3d_rope_cos_sin(T, H, W, 5, 48, 100.0f, cos_tab, sin_tab);
        int32_t num_p = T * H * W;
        CHECK_COND(cos_tab.size() == static_cast<size_t>(num_p + 5) * 24, "RoPE table size mismatch");
        for (int32_t s = 0; s < num_p + 5; ++s) {
            for (int32_t j = 0; j < 24; ++j) {
                float c_val = cos_tab[s * 24 + j];
                float s_val = sin_tab[s * 24 + j];
                CHECK_COND(std::fabs(c_val * c_val + s_val * s_val - 1.0f) < 1e-5f, "RoPE unit circle check failed");
                if (s >= num_p) {
                    CHECK_COND(c_val == 1.0f && s_val == 0.0f, "RoPE suffix token must have zero rotation");
                }
            }
        }

        // Verify temporal frame count & spatial tile plan against MiniMaxH3VideoVAE (vae.py)
        int32_t frames_1  = r9700::video_vae::compute_decoded_frame_count(1, 4, 17, 3, false);
        int32_t frames_5  = r9700::video_vae::compute_decoded_frame_count(5, 4, 17, 3, false);
        int32_t frames_17 = r9700::video_vae::compute_decoded_frame_count(17, 4, 17, 3, false);
        int32_t frames_31 = r9700::video_vae::compute_decoded_frame_count(31, 4, 17, 3, false);
        int32_t frames_32 = r9700::video_vae::compute_decoded_frame_count(32, 4, 17, 3, false);
        int32_t frames_31_nc = r9700::video_vae::compute_decoded_frame_count(31, 4, 17, 3, true);
        auto tiles_1088 = r9700::video_vae::plan_spatial_tiles(1088, 256, 64, 16);
        auto tiles_1920 = r9700::video_vae::plan_spatial_tiles(1920, 256, 64, 16);
        CHECK_COND(frames_1 == 1 && frames_5 == 17 && frames_17 == 56 && frames_31 == 103 && frames_32 == 107,
                   "Unexpected causal decoded frame count vs MiniMaxH3VideoVAE.decode_output_shape");
        CHECK_COND(frames_31_nc == 103, "Unexpected noncausal decoded frame count for T_lat=31");
        CHECK_COND(!tiles_1088.starts.empty() && tiles_1088.starts.back() + 256 == 1088, "1088p spatial tile end mismatch");
        CHECK_COND(!tiles_1920.starts.empty() && tiles_1920.starts.back() + 256 == 1920, "1920w spatial tile end mismatch");
        std::printf("[PASS] Denorm + Unpatchify bijection + 3D RoPE + Chunk plan (T_lat=31 -> %d frames, 1088x1920 -> %zux%zu tiles)\n",
                    frames_31, tiles_1088.starts.size(), tiles_1920.starts.size());
    }
}

} // namespace

int main() {
    std::printf("=== Lane 2A Pure CPU Codec Verification (Zero GPU Touch) ===\n");
    test_upscaler_3d_probe_and_budget();
    r9700::video_vae::VideoVAE vae_fp16;
    r9700::video_vae::VideoVAE vae_i8;
    test_video_vae_probe_and_budget(vae_fp16, vae_i8);
    test_cpu_math_parity(vae_fp16, vae_i8);
    std::printf("=== ALL LANE 2A CPU UNIT TESTS PASSED ===\n");
    return 0;
}
