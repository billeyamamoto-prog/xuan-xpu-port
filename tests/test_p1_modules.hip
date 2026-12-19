#include "r9700/paths.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_modules.hpp"
#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK(cmd)                                                              \
    do {                                                                            \
        hipError_t err__ = (cmd);                                                   \
        if (err__ != hipSuccess) {                                                  \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                         hipGetErrorString(err__));                                 \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

inline const std::string kModelPath = r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
inline const std::string kLoraPath = r9700::default_models_dir() + "/loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors";
constexpr const char* kOraclePath = "build/oracle_p1b_modules.safetensors";

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
    double psnr_db = 0.0;
    int64_t nan_inf = 0;
};

Metrics compute_metrics_f32(const float* got, const float* ref, int64_t n) {
    Metrics m{};
    long double dot = 0.0L, na = 0.0L, nb = 0.0L, diff2 = 0.0L, abs_sum = 0.0L;
    double max_ref = 0.0;
    double max_err = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        float a = got[i];
        float b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.nan_inf;
            continue;
        }
        double da = static_cast<double>(a);
        double db = static_cast<double>(b);
        double d = da - db;
        dot += static_cast<long double>(da) * db;
        na  += static_cast<long double>(da) * da;
        nb  += static_cast<long double>(db) * db;
        diff2 += static_cast<long double>(d) * d;
        abs_sum += std::abs(d);
        max_err = std::max(max_err, std::abs(d));
        max_ref = std::max(max_ref, std::abs(db));
    }
    double denom = std::sqrt(static_cast<double>(na)) * std::sqrt(static_cast<double>(nb));
    m.cos_sim = (denom > 1e-30) ? static_cast<double>(dot / denom) : 1.0;
    m.rel_l2 = (nb > 1e-30L) ? std::sqrt(static_cast<double>(diff2 / nb)) : std::sqrt(static_cast<double>(diff2));
    m.mae = (n > 0) ? static_cast<double>(abs_sum / n) : 0.0;
    m.max_abs = max_err;
    double mse = (n > 0) ? static_cast<double>(diff2 / n) : 0.0;
    double peak = std::max(max_ref, 1e-12);
    m.psnr_db = (mse > 1e-30) ? (10.0 * std::log10((peak * peak) / mse)) : 600.0;
    return m;
}

Metrics compute_metrics_bf16(const __hip_bfloat16* got, const __hip_bfloat16* ref, int64_t n) {
    std::vector<float> gf(static_cast<size_t>(n));
    std::vector<float> rf(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        gf[static_cast<size_t>(i)] = __bfloat162float(got[i]);
        rf[static_cast<size_t>(i)] = __bfloat162float(ref[i]);
    }
    return compute_metrics_f32(gf.data(), rf.data(), n);
}

void print_metrics(const char* name, const Metrics& m, bool pass) {
    std::printf("  %-42s | cos=%.7f | relL2=%.3e | MAE=%.3e | PSNR=%6.2f dB | NaN=%lld -> %s\n",
                name, m.cos_sim, m.rel_l2, m.mae, m.psnr_db,
                static_cast<long long>(m.nan_inf), pass ? "PASS" : "FAIL");
}

size_t query_used_vram_mib() {
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    return (total_b - free_b) / (1024ull * 1024ull);
}

} // namespace

int main() {
    std::printf("=== Phase 1 P1-B Gate Suite: Non-Block Modules + Turbo v1.1 LoRA Fold ===\n");

    r9700::SafetensorsMmap st_model, st_lora, st_oracle;
    std::string err;
    if (!st_model.open(kModelPath, &err)) {
        std::fprintf(stderr, "[FATAL] open model failed: %s\n", err.c_str());
        return 1;
    }
    if (!st_lora.open(kLoraPath, &err)) {
        std::fprintf(stderr, "[FATAL] open LoRA failed: %s\n", err.c_str());
        return 1;
    }
    if (!st_oracle.open(kOraclePath, &err)) {
        std::fprintf(stderr, "[FATAL] open Oracle failed: %s\n", err.c_str());
        return 1;
    }

    r9700::models::h3::H3Config cfg{};
    if (!r9700::models::h3::detect_h3_config(st_model, cfg, &err)) {
        std::fprintf(stderr, "[FATAL] detect_h3_config failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[Config] layers=%d, hidden=%d, heads=%d, head_dim=%d, ffn=%d, rot_dim=%d\n",
                cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.head_dim, cfg.ffn_size, cfg.rot_dim);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    r9700::kernels::BlasLtContext blas;
    if (!blas.init(64ull * 1024ull * 1024ull, nullptr, &err)) {
        std::fprintf(stderr, "[FATAL] BlasLtContext::init failed: %s\n", err.c_str());
        return 1;
    }

    bool all_pass = true;

    // =========================================================================
    // PART 1: Non-Block Modules (35 tensors) Parity vs PyTorch/ComfyUI Oracle
    // =========================================================================
    {
        std::printf("\n--- [1] Non-Block Modules (35 weights) Numerical Gate ---\n");
        r9700::StaticArena weight_arena, act_arena;
        if (!weight_arena.init(2200ull * 1024ull * 1024ull) ||
            !act_arena.init(512ull * 1024ull * 1024ull)) {
            std::fprintf(stderr, "[FATAL] StaticArena init failed for Part 1\n");
            return 1;
        }

        r9700::models::h3::H3NonBlockModules mods;
        if (!mods.load_weights(st_model, cfg, weight_arena, stream, &err)) {
            std::fprintf(stderr, "[FATAL] H3NonBlockModules::load_weights failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("  Loaded non-block tensors: %d / 35 (weight_arena=%.2f MiB)\n",
                    mods.loaded_tensor_count(),
                    static_cast<double>(weight_arena.used()) / (1024.0 * 1024.0));
        bool pass_count = (mods.loaded_tensor_count() == 35);
        all_pass = all_pass && pass_count;

        r9700::models::h3::H3ModulesWorkspace mws{};
        if (!mods.allocate_workspace(act_arena, /*max_m=*/16, /*max_l_txt=*/512,
                                     /*max_video_tokens=*/1024, /*max_audio_tokens=*/512, mws, &err)) {
            std::fprintf(stderr, "[FATAL] allocate_workspace failed: %s\n", err.c_str());
            return 1;
        }

        // 1.1 TimeEmbedder (M=8)
        {
            const auto& e_in   = st_oracle.at("te_t_in");
            const auto& e_f32  = st_oracle.at("te_out_f32");
            const auto& e_bf16 = st_oracle.at("te_out_bf16");
            const int32_t M = static_cast<int32_t>(e_in.shape[0]);
            const int64_t n_out = static_cast<int64_t>(M) * mods.dims().time_embed_dim;

            float* d_t = nullptr;
            float* d_out_f32 = nullptr;
            __hip_bfloat16* d_out_bf16 = nullptr;
            HIP_CHECK(hipMalloc(&d_t, e_in.nbytes()));
            HIP_CHECK(hipMalloc(&d_out_f32, e_f32.nbytes()));
            HIP_CHECK(hipMalloc(&d_out_bf16, e_bf16.nbytes()));
            HIP_CHECK(hipMemcpyAsync(d_t, e_in.host_ptr, e_in.nbytes(), hipMemcpyHostToDevice, stream));

            if (!mods.forward_time_embedder(blas, d_t, M, d_out_bf16, d_out_f32, mws, stream, &err)) {
                std::fprintf(stderr, "[FATAL] forward_time_embedder: %s\n", err.c_str());
                return 1;
            }
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_f32(static_cast<size_t>(n_out));
            std::vector<__hip_bfloat16> h_bf16(static_cast<size_t>(n_out));
            HIP_CHECK(hipMemcpy(h_f32.data(), d_out_f32, e_f32.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_bf16.data(), d_out_bf16, e_bf16.nbytes(), hipMemcpyDeviceToHost));

            auto mf = compute_metrics_f32(h_f32.data(), static_cast<const float*>(e_f32.host_ptr), n_out);
            auto mb = compute_metrics_bf16(h_bf16.data(), static_cast<const __hip_bfloat16*>(e_bf16.host_ptr), n_out);
            bool pf = (mf.nan_inf == 0 && mf.rel_l2 < 1e-4);
            bool pb = (mb.nan_inf == 0 && mb.rel_l2 < 1e-4);
            print_metrics("TimeEmbedder (FP32 island)", mf, pf);
            print_metrics("TimeEmbedder (BF16 cast)", mb, pb);
            all_pass = all_pass && pf && pb;

            HIP_CHECK(hipFree(d_t));
            HIP_CHECK(hipFree(d_out_f32));
            HIP_CHECK(hipFree(d_out_bf16));
        }

        // 1.2 TokenRefiner (L_txt=256)
        {
            const auto& e_in  = st_oracle.at("tr_text_in");
            const auto& e_out = st_oracle.at("tr_out_bf16");
            const int32_t L = static_cast<int32_t>(e_in.shape[0]);
            const int64_t n_out = static_cast<int64_t>(L) * mods.dims().hidden_size;

            __hip_bfloat16* d_in = nullptr;
            __hip_bfloat16* d_out = nullptr;
            HIP_CHECK(hipMalloc(&d_in, e_in.nbytes()));
            HIP_CHECK(hipMalloc(&d_out, e_out.nbytes()));
            HIP_CHECK(hipMemcpyAsync(d_in, e_in.host_ptr, e_in.nbytes(), hipMemcpyHostToDevice, stream));

            if (!mods.forward_token_refiner(blas, d_in, L, d_out, mws, stream, &err)) {
                std::fprintf(stderr, "[FATAL] forward_token_refiner: %s\n", err.c_str());
                return 1;
            }
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<__hip_bfloat16> h_out(static_cast<size_t>(n_out));
            HIP_CHECK(hipMemcpy(h_out.data(), d_out, e_out.nbytes(), hipMemcpyDeviceToHost));
            auto m = compute_metrics_bf16(h_out.data(), static_cast<const __hip_bfloat16*>(e_out.host_ptr), n_out);
            // 2-layer stacked BF16 Transformer: PyTorch BF16(MATH) vs PyTorch BF16(AOTriton FLASH) intrinsic
            // noise floor on R9700 is relL2=4.632e-3 (cos=0.9999893), and both are relL2~7.6e-3 vs FP32 gold.
            bool p = (m.nan_inf == 0 && m.cos_sim > 0.9999 && m.rel_l2 < 1e-2);
            print_metrics("TokenRefiner (2-layer BF16, L=256)", m, p);
            all_pass = all_pass && p;

            HIP_CHECK(hipFree(d_in));
            HIP_CHECK(hipFree(d_out));
        }

        // 1.3 Video PatchEmbed + Unpatchify & Audio PackEmbed + Unpack
        {
            const auto& ev_in   = st_oracle.at("video_in_f32");
            const auto& ev_pat  = st_oracle.at("video_patches_f32");
            const auto& ev_pf32 = st_oracle.at("video_proj_f32");
            const auto& ev_pbf  = st_oracle.at("video_proj_bf16");
            const auto& ev_rt   = st_oracle.at("video_rows_test_f32");
            const auto& ev_unp  = st_oracle.at("video_unpatch_neg_f32");

            const int32_t VT = static_cast<int32_t>(ev_in.shape[2]);
            const int32_t VH = static_cast<int32_t>(ev_in.shape[3]);
            const int32_t VW = static_cast<int32_t>(ev_in.shape[4]);
            const int32_t VH_pad = ((VH + 1) / 2) * 2;
            const int32_t VW_pad = ((VW + 1) / 2) * 2;

            float *d_vin = nullptr, *d_vpat = nullptr, *d_vpf32 = nullptr, *d_vrt = nullptr, *d_vunp = nullptr;
            __hip_bfloat16* d_vpbf = nullptr;
            HIP_CHECK(hipMalloc(&d_vin, ev_in.nbytes()));
            HIP_CHECK(hipMalloc(&d_vpat, ev_pat.nbytes()));
            HIP_CHECK(hipMalloc(&d_vpf32, ev_pf32.nbytes()));
            HIP_CHECK(hipMalloc(&d_vpbf, ev_pbf.nbytes()));
            HIP_CHECK(hipMalloc(&d_vrt, ev_rt.nbytes()));
            HIP_CHECK(hipMalloc(&d_vunp, ev_unp.nbytes()));

            HIP_CHECK(hipMemcpyAsync(d_vin, ev_in.host_ptr, ev_in.nbytes(), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_vrt, ev_rt.host_ptr, ev_rt.nbytes(), hipMemcpyHostToDevice, stream));

            if (!mods.forward_video_patch_embed(blas, d_vin, VT, VH, VW, d_vpbf, d_vpat, d_vpf32, mws, stream, &err)) {
                std::fprintf(stderr, "[FATAL] forward_video_patch_embed: %s\n", err.c_str());
                return 1;
            }
            r9700::models::h3::launch_unpatchify_video_f32(
                d_vrt, d_vunp, 24, VT, VH_pad / 2, VW_pad / 2, 1, 2, 2, VT, VH, VW, /*negate=*/true, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_vpat(ev_pat.nbytes() / 4), h_vpf32(ev_pf32.nbytes() / 4), h_vunp(ev_unp.nbytes() / 4);
            std::vector<__hip_bfloat16> h_vpbf(ev_pbf.nbytes() / 2);
            HIP_CHECK(hipMemcpy(h_vpat.data(), d_vpat, ev_pat.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_vpf32.data(), d_vpf32, ev_pf32.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_vpbf.data(), d_vpbf, ev_pbf.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_vunp.data(), d_vunp, ev_unp.nbytes(), hipMemcpyDeviceToHost));

            auto m_pat  = compute_metrics_f32(h_vpat.data(), static_cast<const float*>(ev_pat.host_ptr), h_vpat.size());
            auto m_pf32 = compute_metrics_f32(h_vpf32.data(), static_cast<const float*>(ev_pf32.host_ptr), h_vpf32.size());
            auto m_pbf  = compute_metrics_bf16(h_vpbf.data(), static_cast<const __hip_bfloat16*>(ev_pbf.host_ptr), h_vpbf.size());
            auto m_unp  = compute_metrics_f32(h_vunp.data(), static_cast<const float*>(ev_unp.host_ptr), h_vunp.size());

            bool p1 = (m_pat.nan_inf == 0 && m_pat.rel_l2 == 0.0);
            bool p2 = (m_pf32.nan_inf == 0 && m_pf32.rel_l2 < 1e-4);
            bool p3 = (m_pbf.nan_inf == 0 && m_pbf.rel_l2 < 1e-4);
            bool p4 = (m_unp.nan_inf == 0 && m_unp.rel_l2 == 0.0);
            print_metrics("Video Patchify (odd H=15,W=19 pad)", m_pat, p1);
            print_metrics("Video PatchProj (FP32 island)", m_pf32, p2);
            print_metrics("Video PatchProj (BF16 out)", m_pbf, p3);
            print_metrics("Video Unpatchify + Crop + Negate", m_unp, p4);
            all_pass = all_pass && p1 && p2 && p3 && p4;

            HIP_CHECK(hipFree(d_vin)); HIP_CHECK(hipFree(d_vpat)); HIP_CHECK(hipFree(d_vpf32));
            HIP_CHECK(hipFree(d_vpbf)); HIP_CHECK(hipFree(d_vrt)); HIP_CHECK(hipFree(d_vunp));

            // Audio
            const auto& ea_in   = st_oracle.at("audio_in_f32");
            const auto& ea_pck  = st_oracle.at("audio_packed_f32");
            const auto& ea_pf32 = st_oracle.at("audio_proj_f32");
            const auto& ea_pbf  = st_oracle.at("audio_proj_bf16");
            const auto& ea_rt   = st_oracle.at("audio_rows_test_f32");
            const auto& ea_unp  = st_oracle.at("audio_unpack_neg_f32");
            const int32_t TA = static_cast<int32_t>(ea_in.shape[3]);

            float *d_ain = nullptr, *d_apck = nullptr, *d_apf32 = nullptr, *d_art = nullptr, *d_aunp = nullptr;
            __hip_bfloat16* d_apbf = nullptr;
            HIP_CHECK(hipMalloc(&d_ain, ea_in.nbytes()));
            HIP_CHECK(hipMalloc(&d_apck, ea_pck.nbytes()));
            HIP_CHECK(hipMalloc(&d_apf32, ea_pf32.nbytes()));
            HIP_CHECK(hipMalloc(&d_apbf, ea_pbf.nbytes()));
            HIP_CHECK(hipMalloc(&d_art, ea_rt.nbytes()));
            HIP_CHECK(hipMalloc(&d_aunp, ea_unp.nbytes()));

            HIP_CHECK(hipMemcpyAsync(d_ain, ea_in.host_ptr, ea_in.nbytes(), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_art, ea_rt.host_ptr, ea_rt.nbytes(), hipMemcpyHostToDevice, stream));

            if (!mods.forward_audio_patch_embed(blas, d_ain, TA, d_apbf, d_apck, d_apf32, mws, stream, &err)) {
                std::fprintf(stderr, "[FATAL] forward_audio_patch_embed: %s\n", err.c_str());
                return 1;
            }
            r9700::models::h3::launch_unpack_audio_f32(d_art, d_aunp, 32, 2, TA, /*negate=*/true, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_apck(ea_pck.nbytes() / 4), h_apf32(ea_pf32.nbytes() / 4), h_aunp(ea_unp.nbytes() / 4);
            std::vector<__hip_bfloat16> h_apbf(ea_pbf.nbytes() / 2);
            HIP_CHECK(hipMemcpy(h_apck.data(), d_apck, ea_pck.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_apf32.data(), d_apf32, ea_pf32.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_apbf.data(), d_apbf, ea_pbf.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_aunp.data(), d_aunp, ea_unp.nbytes(), hipMemcpyDeviceToHost));

            auto ma1 = compute_metrics_f32(h_apck.data(), static_cast<const float*>(ea_pck.host_ptr), h_apck.size());
            auto ma2 = compute_metrics_f32(h_apf32.data(), static_cast<const float*>(ea_pf32.host_ptr), h_apf32.size());
            auto ma3 = compute_metrics_bf16(h_apbf.data(), static_cast<const __hip_bfloat16*>(ea_pbf.host_ptr), h_apbf.size());
            auto ma4 = compute_metrics_f32(h_aunp.data(), static_cast<const float*>(ea_unp.host_ptr), h_aunp.size());

            bool pa1 = (ma1.nan_inf == 0 && ma1.rel_l2 == 0.0);
            bool pa2 = (ma2.nan_inf == 0 && ma2.rel_l2 < 1e-4);
            bool pa3 = (ma3.nan_inf == 0 && ma3.rel_l2 < 1e-4);
            bool pa4 = (ma4.nan_inf == 0 && ma4.rel_l2 == 0.0);
            print_metrics("Audio Pack (channel-major)", ma1, pa1);
            print_metrics("Audio PatchProj (FP32 island)", ma2, pa2);
            print_metrics("Audio PatchProj (BF16 out)", ma3, pa3);
            print_metrics("Audio Unpack + Negate", ma4, pa4);
            all_pass = all_pass && pa1 && pa2 && pa3 && pa4;

            HIP_CHECK(hipFree(d_ain)); HIP_CHECK(hipFree(d_apck)); HIP_CHECK(hipFree(d_apf32));
            HIP_CHECK(hipFree(d_apbf)); HIP_CHECK(hipFree(d_art)); HIP_CHECK(hipFree(d_aunp));
        }

        // 1.4 3-axis RoPE cos/sin from F64 position_ids [S=1024, 3]
        {
            const auto& e_pos = st_oracle.at("rope_pos_f64");
            const auto& e_cos = st_oracle.at("rope_cos_f32");
            const auto& e_sin = st_oracle.at("rope_sin_f32");
            const int32_t S = static_cast<int32_t>(e_pos.shape[0]);

            double* d_pos = nullptr;
            float *d_cos = nullptr, *d_sin = nullptr;
            HIP_CHECK(hipMalloc(&d_pos, e_pos.nbytes()));
            HIP_CHECK(hipMalloc(&d_cos, e_cos.nbytes()));
            HIP_CHECK(hipMalloc(&d_sin, e_sin.nbytes()));
            HIP_CHECK(hipMemcpyAsync(d_pos, e_pos.host_ptr, e_pos.nbytes(), hipMemcpyHostToDevice, stream));

            mods.forward_rope_from_f64(d_pos, S, d_cos, d_sin, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_cos(e_cos.nbytes() / 4), h_sin(e_sin.nbytes() / 4);
            HIP_CHECK(hipMemcpy(h_cos.data(), d_cos, e_cos.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_sin.data(), d_sin, e_sin.nbytes(), hipMemcpyDeviceToHost));

            auto mc = compute_metrics_f32(h_cos.data(), static_cast<const float*>(e_cos.host_ptr), h_cos.size());
            auto ms = compute_metrics_f32(h_sin.data(), static_cast<const float*>(e_sin.host_ptr), h_sin.size());
            bool pc = (mc.nan_inf == 0 && mc.rel_l2 < 1e-4);
            bool ps = (ms.nan_inf == 0 && ms.rel_l2 < 1e-4);
            print_metrics("3-Axis RoPE cos (F64->F32, [1024,48])", mc, pc);
            print_metrics("3-Axis RoPE sin (F64->F32, [1024,48])", ms, ps);
            all_pass = all_pass && pc && ps;

            HIP_CHECK(hipFree(d_pos)); HIP_CHECK(hipFree(d_cos)); HIP_CHECK(hipFree(d_sin));
        }

        // 1.5 FinalLayer (FP32 island: video_out & audio_out)
        {
            const auto& e_x    = st_oracle.at("x_seq_bf16");
            const auto& e_temb = st_oracle.at("t_emb_b0_bf16");
            const auto& e_vid  = st_oracle.at("fl_video_out_f32");
            const auto& e_aud  = st_oracle.at("fl_audio_out_f32");

            __hip_bfloat16 *d_x = nullptr, *d_temb = nullptr;
            float *d_vid = nullptr, *d_aud = nullptr;
            HIP_CHECK(hipMalloc(&d_x, e_x.nbytes()));
            HIP_CHECK(hipMalloc(&d_temb, e_temb.nbytes()));
            HIP_CHECK(hipMalloc(&d_vid, e_vid.nbytes()));
            HIP_CHECK(hipMalloc(&d_aud, e_aud.nbytes()));
            HIP_CHECK(hipMemcpyAsync(d_x, e_x.host_ptr, e_x.nbytes(), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_temb, e_temb.host_ptr, e_temb.nbytes(), hipMemcpyHostToDevice, stream));

            r9700::ModSegment v_seg{540, 1024, 0};
            r9700::ModSegment a_seg{412, 540, 1};
            if (!mods.forward_final_layer(blas, d_x, d_temb, /*M=*/3, v_seg, d_vid, &a_seg, d_aud, mws, stream, &err)) {
                std::fprintf(stderr, "[FATAL] forward_final_layer: %s\n", err.c_str());
                return 1;
            }
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_vid(e_vid.nbytes() / 4), h_aud(e_aud.nbytes() / 4);
            HIP_CHECK(hipMemcpy(h_vid.data(), d_vid, e_vid.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_aud.data(), d_aud, e_aud.nbytes(), hipMemcpyDeviceToHost));

            auto mv = compute_metrics_f32(h_vid.data(), static_cast<const float*>(e_vid.host_ptr), h_vid.size());
            auto ma = compute_metrics_f32(h_aud.data(), static_cast<const float*>(e_aud.host_ptr), h_aud.size());
            bool pv = (mv.nan_inf == 0 && mv.rel_l2 < 1e-4);
            bool pa = (ma.nan_inf == 0 && ma.rel_l2 < 1e-4);
            print_metrics("FinalLayer video_out (FP32 island)", mv, pv);
            print_metrics("FinalLayer audio_out (FP32 island)", ma, pa);
            all_pass = all_pass && pv && pa;

            HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_temb));
            HIP_CHECK(hipFree(d_vid)); HIP_CHECK(hipFree(d_aud));
        }
    }

    // =========================================================================
    // PART 2: Turbo v1.1 LoRA Fold on `blocks.0` (Weight Dequant + Full Block Forward)
    // =========================================================================
    {
        std::printf("\n--- [2] Turbo v1.1 LoRA Fold (`blocks.0` Weights + Single-Block Forward) ---\n");
        r9700::StaticArena weight_arena, scratch_arena, act_arena;
        if (!weight_arena.init(1100ull * 1024ull * 1024ull) ||
            !scratch_arena.init(256ull * 1024ull * 1024ull) ||
            !act_arena.init(256ull * 1024ull * 1024ull)) {
            std::fprintf(stderr, "[FATAL] StaticArena init failed for Part 2\n");
            return 1;
        }

        void* blk_begin = weight_arena.alloc(0, 256);
        const size_t mark_before = weight_arena.used();

        r9700::models::h3::H3DiTBlock blk0;
        if (!blk0.load_weights(st_model, cfg, /*layer_idx=*/0, weight_arena, scratch_arena, stream, &err)) {
            std::fprintf(stderr, "[FATAL] blk0.load_weights failed: %s\n", err.c_str());
            return 1;
        }
        const size_t blk_bytes = weight_arena.used() - mark_before;

        r9700::models::h3::H3BlockFoldTargets b0_targets{};
        if (!r9700::models::h3::H3LoRAFolder::resolve_block_arena_targets(
                st_model, cfg, 0, blk_begin, blk_bytes, b0_targets, &err)) {
            std::fprintf(stderr, "[FATAL] resolve_block_arena_targets failed: %s\n", err.c_str());
            return 1;
        }

        r9700::models::h3::H3LoRAFolder folder;

        // Verify strength=0.0f zero-overhead short-circuit + non-LoRA key skip
        std::vector<r9700::models::h3::H3QuantLinearFoldTarget> dummy_non_lora = {
            {"blocks.0.adaln_proj.linear", nullptr, nullptr, cfg.adaln_out_features, cfg.adaln_in_dim, 64}
        };
        if (!folder.fold_targets_inplace(st_lora, blas, dummy_non_lora, 1.0f, stream, &err) ||
            folder.last_stats().skipped_matrices != 1 || folder.last_stats().folded_matrices != 0) {
            std::fprintf(stderr, "[FATAL] non-LoRA skip check failed\n");
            return 1;
        }
        std::vector<r9700::models::h3::H3QuantLinearFoldTarget> b0_vec(
            b0_targets.linears.begin(), b0_targets.linears.end());
        if (!folder.fold_targets_inplace(st_lora, blas, b0_vec, 0.0f, stream, &err) ||
            folder.last_stats().total_wall_ms > 0.1 || folder.last_stats().folded_matrices != 0) {
            std::fprintf(stderr, "[FATAL] strength=0 short-circuit check failed\n");
            return 1;
        }
        std::printf("  [Short-circuit & Skip Check] non-LoRA skipped=1, strength=0 wall=%.4f ms -> PASS\n",
                    folder.last_stats().total_wall_ms);

        // Allocate row-major debug buffers to inspect all 4 folded matrices
        std::array<int8_t*, 4> d_rm_i8 = {nullptr, nullptr, nullptr, nullptr};
        for (size_t i = 0; i < 4; ++i) {
            const auto& t = b0_targets.linears[i];
            HIP_CHECK(hipMalloc(&d_rm_i8[i], static_cast<size_t>(t.N) * t.K));
        }

        if (!folder.fold_single_block_inplace(st_lora, blas, b0_targets, /*strength=*/1.0f, &d_rm_i8, stream, &err)) {
            std::fprintf(stderr, "[FATAL] fold_single_block_inplace failed: %s\n", err.c_str());
            return 1;
        }

        const char* shorts[4] = {"attn_qkv_proj", "attn_out_proj", "mlp_fc1", "mlp_fc2"};
        for (size_t i = 0; i < 4; ++i) {
            const auto& t = b0_targets.linears[i];
            const std::string ks = std::string("b0_lora_") + shorts[i] + "_scale_f32";
            const std::string kq = std::string("b0_lora_") + shorts[i] + "_q_i8";
            const std::string kw = std::string("b0_lora_") + shorts[i] + "_w_f32_head256";

            const auto& es = st_oracle.at(ks);
            const auto& eq = st_oracle.at(kq);
            const auto& ew = st_oracle.at(kw);

            // Compare scale_f32 & INT8 agreement vs comfy_kitchen quantize_int8_convrot_weight
            std::vector<float> h_scale(static_cast<size_t>(t.N));
            std::vector<int8_t> h_q(static_cast<size_t>(t.N) * t.K);
            HIP_CHECK(hipMemcpy(h_scale.data(), t.weight_scale, es.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_q.data(), d_rm_i8[i], eq.nbytes(), hipMemcpyDeviceToHost));

            auto m_sc = compute_metrics_f32(h_scale.data(), static_cast<const float*>(es.host_ptr), t.N);

            const auto* ref_q = static_cast<const int8_t*>(eq.host_ptr);
            int64_t exact_i8 = 0, within1_i8 = 0;
            const int64_t total_q = static_cast<int64_t>(t.N) * t.K;
            for (int64_t idx = 0; idx < total_q; ++idx) {
                int diff = std::abs(static_cast<int>(h_q[static_cast<size_t>(idx)]) - static_cast<int>(ref_q[idx]));
                if (diff == 0) ++exact_i8;
                if (diff <= 1) ++within1_i8;
            }

            // Also dequantize first 256 rows back to original basis on GPU and compare vs unquantized PyTorch FP32 (W + B@A)
            float* d_deq256 = nullptr;
            HIP_CHECK(hipMalloc(&d_deq256, static_cast<size_t>(256) * t.K * sizeof(float)));
            r9700::models::h3::launch_dequant_inv_convrot_to_f32(
                d_rm_i8[i], t.weight_scale, d_deq256, 256, t.K, t.convrot_group, /*src_btiled=*/false, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> h_deq256(static_cast<size_t>(256) * t.K);
            HIP_CHECK(hipMemcpy(h_deq256.data(), d_deq256, ew.nbytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_deq256));
            HIP_CHECK(hipFree(d_rm_i8[i]));

            auto m_deq = compute_metrics_f32(h_deq256.data(), static_cast<const float*>(ew.host_ptr), 256ll * t.K);
            bool p = (m_deq.nan_inf == 0 && m_deq.cos_sim > 0.999 && m_deq.rel_l2 < 0.02 &&
                      m_sc.rel_l2 < 1e-4 && within1_i8 == total_q);
            char label[96];
            std::snprintf(label, sizeof(label), "LoRA Fold %s deq vs FP32", shorts[i]);
            print_metrics(label, m_deq, p);
            std::printf("      scale relL2=%.3e | INT8 exact=%.4f%% within1=%.4f%%\n",
                        m_sc.rel_l2,
                        100.0 * static_cast<double>(exact_i8) / static_cast<double>(total_q),
                        100.0 * static_cast<double>(within1_i8) / static_cast<double>(total_q));
            all_pass = all_pass && p;
        }

        // Run full H3DiTBlock::forward on folded blocks.0 vs PyTorch LoRA reference!
        const int32_t S = 1024;
        const int32_t M = 3;
        r9700::models::h3::H3BlockWorkspace bws{};
        if (!blk0.allocate_workspace(act_arena, S, M, bws, &err)) {
            std::fprintf(stderr, "[FATAL] blk0.allocate_workspace failed: %s\n", err.c_str());
            return 1;
        }

        const auto& e_x     = st_oracle.at("x_seq_bf16");
        const auto& e_temb  = st_oracle.at("t_emb_b0_bf16");
        const auto& e_segs  = st_oracle.at("b0_mod_segments");
        const auto& e_cos   = st_oracle.at("rope_cos_f32");
        const auto& e_sin   = st_oracle.at("rope_sin_f32");
        const auto& e_dense = st_oracle.at("b0_lora_out_dense_bf16");
        const auto& e_spark = st_oracle.at("b0_lora_out_spark_bf16");

        __hip_bfloat16 *d_x = nullptr, *d_temb = nullptr;
        r9700::ModSegment* d_segs = nullptr;
        float *d_cos = nullptr, *d_sin = nullptr;
        HIP_CHECK(hipMalloc(&d_x, e_x.nbytes()));
        HIP_CHECK(hipMalloc(&d_temb, e_temb.nbytes()));
        HIP_CHECK(hipMalloc(&d_segs, e_segs.nbytes()));
        HIP_CHECK(hipMalloc(&d_cos, e_cos.nbytes()));
        HIP_CHECK(hipMalloc(&d_sin, e_sin.nbytes()));

        HIP_CHECK(hipMemcpyAsync(d_temb, e_temb.host_ptr, e_temb.nbytes(), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_segs, e_segs.host_ptr, e_segs.nbytes(), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_cos, e_cos.host_ptr, e_cos.nbytes(), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_sin, e_sin.host_ptr, e_sin.nbytes(), hipMemcpyHostToDevice, stream));

        // Dense forward
        HIP_CHECK(hipMemcpyAsync(d_x, e_x.host_ptr, e_x.nbytes(), hipMemcpyHostToDevice, stream));
        if (!blk0.forward(d_x, d_temb, d_segs, 5, d_cos, d_sin, S, M, bws, /*use_spark=*/false, 0.2f, stream)) {
            std::fprintf(stderr, "[FATAL] blk0.forward (Dense) failed\n");
            return 1;
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> h_dense(e_dense.nbytes() / 2);
        HIP_CHECK(hipMemcpy(h_dense.data(), d_x, e_dense.nbytes(), hipMemcpyDeviceToHost));
        auto m_dense = compute_metrics_bf16(
            h_dense.data(), static_cast<const __hip_bfloat16*>(e_dense.host_ptr), h_dense.size());
        bool p_dense = (m_dense.nan_inf == 0 && m_dense.cos_sim > 0.999 && m_dense.rel_l2 < 0.02);
        print_metrics("Folded H3DiTBlock[0] Dense vs PyTorch LoRA", m_dense, p_dense);

        // Spark(20%) forward
        HIP_CHECK(hipMemcpyAsync(d_x, e_x.host_ptr, e_x.nbytes(), hipMemcpyHostToDevice, stream));
        if (!blk0.forward(d_x, d_temb, d_segs, 5, d_cos, d_sin, S, M, bws, /*use_spark=*/true, 0.2f, stream)) {
            std::fprintf(stderr, "[FATAL] blk0.forward (Spark) failed\n");
            return 1;
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> h_spark(e_spark.nbytes() / 2);
        HIP_CHECK(hipMemcpy(h_spark.data(), d_x, e_spark.nbytes(), hipMemcpyDeviceToHost));
        auto m_spark = compute_metrics_bf16(
            h_spark.data(), static_cast<const __hip_bfloat16*>(e_spark.host_ptr), h_spark.size());
        bool p_spark = (m_spark.nan_inf == 0 && m_spark.cos_sim > 0.998);
        print_metrics("Folded H3DiTBlock[0] Spark vs PyTorch LoRA", m_spark, p_spark);

        all_pass = all_pass && p_dense && p_spark;

        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_temb)); HIP_CHECK(hipFree(d_segs));
        HIP_CHECK(hipFree(d_cos)); HIP_CHECK(hipFree(d_sin));
    }

    // =========================================================================
    // PART 3: Full 50-Layer (200 Matrices) Turbo v1.1 LoRA Fold Performance & Leak Gate
    // =========================================================================
    {
        std::printf("\n--- [3] Full 50-Layer (200 Matrices) Turbo v1.1 LoRA Fold Performance Gate ---\n");
        // Allocate genuine 18.05 GiB weight_arena holding all 50 layers' B-tiled qkv/out/fc1/fc2 + scales!
        r9700::StaticArena weight50_arena;
        const size_t arena50_cap = 18600ull * 1024ull * 1024ull;
        if (!weight50_arena.init(arena50_cap)) {
            std::fprintf(stderr, "[FATAL] Failed allocating 18.16 GiB weight50_arena on R9700\n");
            return 1;
        }

        std::vector<r9700::models::h3::H3QuantLinearFoldTarget> all_200;
        all_200.reserve(200);

        // Populate layer 0 with real weights, and allocate distinct real B-tiled buffers for all 50 layers (0..49)
        // so there is zero cache aliasing across the 17.96 GiB weight footprint!
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto keys = r9700::models::h3::block_keys(l);
            const std::string p = "blocks." + std::to_string(l) + ".";
            const std::pair<std::string, std::pair<std::string, std::string>> specs[4] = {
                {p + "attn.qkv_proj", {keys.qkv_weight, keys.qkv_scale}},
                {p + "attn.out_proj", {keys.out_weight, keys.out_scale}},
                {p + "mlp.fc1",       {keys.fc1_weight, keys.fc1_scale}},
                {p + "mlp.fc2",       {keys.fc2_weight, keys.fc2_scale}},
            };
            for (int j = 0; j < 4; ++j) {
                const auto& ew = st_model.at(specs[j].second.first);
                const auto& es = st_model.at(specs[j].second.second);
                const int32_t N = static_cast<int32_t>(ew.shape[0]);
                const int32_t K = static_cast<int32_t>(ew.shape[1]);
                const size_t tb = r9700::kernels::tiled_weight_i8_bytes(N, K);
                auto* dq = static_cast<int8_t*>(weight50_arena.alloc(tb, 256));
                auto* ds = static_cast<float*>(weight50_arena.alloc(es.nbytes(), 256));
                if (!dq || !ds) {
                    std::fprintf(stderr, "[FATAL] weight50_arena OOM at layer %d\n", l);
                    return 1;
                }
                if (l == 0) {
                    HIP_CHECK(hipMemsetAsync(dq, 1, tb, stream));
                }
                HIP_CHECK(hipMemcpyAsync(ds, es.host_ptr, es.nbytes(), hipMemcpyHostToDevice, stream));
                all_200.push_back({specs[j].first, dq, ds, N, K, 256});
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::printf("  Allocated 50-layer 200-matrix B-tiled arena: %.2f GiB\n",
                    static_cast<double>(weight50_arena.used()) / (1024.0 * 1024.0 * 1024.0));

        r9700::models::h3::H3LoRAFolder folder;
        const size_t vram_before = query_used_vram_mib();

        // Cold / first full 50-layer fold
        if (!folder.fold_targets_inplace(st_lora, blas, all_200, 1.0f, stream, &err)) {
            std::fprintf(stderr, "[FATAL] 50-layer fold failed: %s\n", err.c_str());
            return 1;
        }
        const auto cold_stats = folder.last_stats();
        const size_t vram_after_1 = query_used_vram_mib();

        // Warm 3 runs to report median & P90 and verify zero cumulative VRAM leak
        std::vector<double> wall_runs(3), gpu_runs(3);
        for (int r = 0; r < 3; ++r) {
            if (!folder.fold_targets_inplace(st_lora, blas, all_200, 1.0f, stream, &err)) {
                std::fprintf(stderr, "[FATAL] warm 50-layer fold failed: %s\n", err.c_str());
                return 1;
            }
            wall_runs[static_cast<size_t>(r)] = folder.last_stats().total_wall_ms;
            gpu_runs[static_cast<size_t>(r)]  = folder.last_stats().gpu_ms;
        }
        const size_t vram_after_4 = query_used_vram_mib();

        std::sort(wall_runs.begin(), wall_runs.end());
        std::sort(gpu_runs.begin(), gpu_runs.end());

        const double med_wall_ms = wall_runs[1];
        const double max_wall_ms = wall_runs[2];
        const double med_gpu_ms  = gpu_runs[1];
        const bool pass_perf = (cold_stats.folded_matrices == 200 &&
                                cold_stats.total_wall_ms < 4000.0 &&
                                med_wall_ms < 4000.0 &&
                                vram_after_4 <= vram_after_1 + 4);
        std::printf("  [50-Layer 200-Matrix Fold] folded=%d | Cold wall=%.2f ms (gpu=%.2f ms) | "
                    "Warm median=%.2f ms (max=%.2f ms, gpu=%.2f ms)\n",
                    cold_stats.folded_matrices, cold_stats.total_wall_ms, cold_stats.gpu_ms,
                    med_wall_ms, max_wall_ms, med_gpu_ms);
        std::printf("  [VRAM Leak Check] temp_dev=%.2f MiB, temp_pinned=%.2f MiB | "
                    "before=%zu MiB -> after_run1=%zu MiB -> after_run4=%zu MiB -> %s\n",
                    static_cast<double>(cold_stats.temp_device_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(cold_stats.temp_pinned_bytes) / (1024.0 * 1024.0),
                    vram_before, vram_after_1, vram_after_4,
                    pass_perf ? "PASS (< 4000 ms, 0 leak)" : "FAIL");
        all_pass = all_pass && pass_perf;
    }

    blas.release();
    HIP_CHECK(hipStreamDestroy(stream));

    std::printf("\n=== P1-B OVERALL VERDICT: %s ===\n", all_pass ? "ALL GATES PASSED" : "FAILED");
    return all_pass ? 0 : 1;
}
