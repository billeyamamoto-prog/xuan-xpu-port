#include "r9700/paths.hpp"
#include "models/h3/h3_model.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

inline const std::string kDefaultModelPath = r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
constexpr const char* kDefaultOraclePath = "build/oracle_50layer_s1024.safetensors";

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double mae     = 0.0;
    double psnr    = 0.0;
    size_t nan_inf = 0;
};

Metrics compute_metrics_bf16(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double dot = 0.0, pred_sq = 0.0, ref_sq = 0.0, diff_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        const double p = static_cast<double>(__bfloat162float(pred[i]));
        const double r = static_cast<double>(__bfloat162float(ref[i]));
        if (!std::isfinite(p)) {
            ++nan_inf;
            continue;
        }
        const double d = p - r;
        dot     += p * r;
        pred_sq += p * p;
        ref_sq  += r * r;
        diff_sq += d * d;
        sum_abs += std::abs(d);
        ref_max  = std::max(ref_max, std::abs(r));
    }
    Metrics m;
    m.nan_inf = nan_inf;
    m.cos_sim = dot / std::max(std::sqrt(pred_sq) * std::sqrt(ref_sq), 1e-30);
    m.rel_l2  = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae     = sum_abs / static_cast<double>(std::max<size_t>(n, 1));
    const double rmse = std::sqrt(diff_sq / static_cast<double>(std::max<size_t>(n, 1)));
    m.psnr    = (rmse <= 0.0) ? 999.0 : (20.0 * std::log10(std::max(ref_max, 1e-30) / rmse));
    return m;
}

Metrics compute_metrics_f32(const float* pred, const float* ref, size_t n) {
    double dot = 0.0, pred_sq = 0.0, ref_sq = 0.0, diff_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        const double p = static_cast<double>(pred[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(p)) {
            ++nan_inf;
            continue;
        }
        const double d = p - r;
        dot     += p * r;
        pred_sq += p * p;
        ref_sq  += r * r;
        diff_sq += d * d;
        sum_abs += std::abs(d);
        ref_max  = std::max(ref_max, std::abs(r));
    }
    Metrics m;
    m.nan_inf = nan_inf;
    m.cos_sim = dot / std::max(std::sqrt(pred_sq) * std::sqrt(ref_sq), 1e-30);
    m.rel_l2  = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
    m.mae     = sum_abs / static_cast<double>(std::max<size_t>(n, 1));
    const double rmse = std::sqrt(diff_sq / static_cast<double>(std::max<size_t>(n, 1)));
    m.psnr    = (rmse <= 0.0) ? 999.0 : (20.0 * std::log10(std::max(ref_max, 1e-30) / rmse));
    return m;
}

void print_gate(const char* label, const Metrics& m, bool pass) {
    std::printf("  [%-34s] cos=%.7f | relL2=%.6e | MAE=%.4e | PSNR=%6.2f dB | NaN=%zu -> %s\n",
                label, m.cos_sim, m.rel_l2, m.mae, m.psnr, m.nan_inf,
                pass ? "PASS" : "FAIL");
}

int32_t find_closest_idx(const float* arr, int32_t n, float target) {
    int32_t best = 0;
    float best_diff = std::abs(arr[0] - target);
    for (int32_t i = 1; i < n; ++i) {
        const float d = std::abs(arr[i] - target);
        if (d < best_diff) {
            best_diff = d;
            best = i;
        }
    }
    return best;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = kDefaultModelPath;
    std::string oracle_path = kDefaultOraclePath;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            oracle_path = argv[++i];
        }
    }

    std::printf("=== Phase 1 (P1-C) 50-Layer Resident H3Model Numerical & HIP Graph Parity Gate ===\n");
    std::printf("  Model : %s\n", model_path.c_str());
    std::printf("  Oracle: %s\n", oracle_path.c_str());

    using namespace r9700;
    using namespace r9700::models::h3;

    SafetensorsMmap st_oracle;
    std::string err;
    if (!st_oracle.open(oracle_path, &err)) {
        std::fprintf(stderr, "[FATAL] Failed to open Oracle '%s': %s\n", oracle_path.c_str(), err.c_str());
        return 1;
    }

    const auto& e_txt    = st_oracle.at("text_embeds");
    const auto& e_vid    = st_oracle.at("x_video");
    const auto& e_aud    = st_oracle.at("x_audio");
    const auto& e_pos    = st_oracle.at("position_ids");
    const auto& e_segs   = st_oracle.at("segments");
    const auto& e_msegs  = st_oracle.at("mod_segments");
    const auto& e_ut     = st_oracle.at("unique_t");
    const auto& e_tv     = st_oracle.at("t_v");
    const auto& e_ta     = st_oracle.at("t_a");

    const auto& ref_temb = st_oracle.at("t_emb");
    const auto& ref_href = st_oracle.at("h_after_refiner");
    const auto& ref_hin  = st_oracle.at("h_packed_in");
    const auto& ref_b0   = st_oracle.at("h_after_b0");
    const auto& ref_b24  = st_oracle.at("h_after_b24");
    const auto& ref_b49  = st_oracle.at("h_after_b49");
    const auto& ref_b0s  = st_oracle.at("h_after_b0_spark");
    const auto& ref_b24s = st_oracle.at("h_after_b24_spark");
    const auto& ref_yd   = st_oracle.at("y_dense_ref");
    const auto& ref_ys   = st_oracle.at("y_spark_ref");
    const auto& ref_vd   = st_oracle.at("out_video_dense");
    const auto& ref_ad   = st_oracle.at("out_audio_dense");
    const auto& ref_vs   = st_oracle.at("out_video_spark");
    const auto& ref_as   = st_oracle.at("out_audio_spark");

    const int32_t n_seg = static_cast<int32_t>(e_segs.shape[0]);
    const auto* raw_segs = static_cast<const int32_t*>(e_segs.host_ptr);
    std::vector<H3SegmentDesc> seg_descs(static_cast<size_t>(n_seg));
    for (int32_t i = 0; i < n_seg; ++i) {
        seg_descs[static_cast<size_t>(i)] = H3SegmentDesc{
            raw_segs[i * 4 + 0],
            raw_segs[i * 4 + 1],
            raw_segs[i * 4 + 2],
            raw_segs[i * 4 + 3]
        };
    }

    const int32_t m_all = static_cast<int32_t>(e_ut.shape[0]);
    const auto* ut_ptr = static_cast<const float*>(e_ut.host_ptr);
    const float t_v_val = *static_cast<const float*>(e_tv.host_ptr);
    const float t_a_val = *static_cast<const float*>(e_ta.host_ptr);
    const int32_t idx_v = find_closest_idx(ut_ptr, m_all, t_v_val);
    const int32_t idx_a = find_closest_idx(ut_ptr, m_all, t_a_val);

    // Verify ModSegment mod_row encoding matches Oracle mod_segments exactly
    const auto* oracle_mseg = static_cast<const int32_t*>(e_msegs.host_ptr);
    bool mod_row_exact = (static_cast<int32_t>(e_msegs.shape[0]) == n_seg);
    for (int32_t i = 0; i < n_seg && mod_row_exact; ++i) {
        const auto kind = static_cast<H3SegmentKind>(seg_descs[static_cast<size_t>(i)].kind_code);
        int32_t expected_row = 0;
        if (kind == H3SegmentKind::Text)  expected_row = idx_v * 3 + 1;
        if (kind == H3SegmentKind::Audio) expected_row = idx_a * 3 + 2;
        if (kind == H3SegmentKind::Video) expected_row = idx_v * 3 + 0;
        if (oracle_mseg[i * 3 + 0] != seg_descs[static_cast<size_t>(i)].start ||
            oracle_mseg[i * 3 + 1] != seg_descs[static_cast<size_t>(i)].stop ||
            oracle_mseg[i * 3 + 2] != expected_row) {
            mod_row_exact = false;
        }
    }
    std::printf("  [ModSegment mod_row alignment      ] exact_match=%s (idx_v=%d, idx_a=%d)\n",
                mod_row_exact ? "PASS" : "FAIL", idx_v, idx_a);

    H3OracleStepInputs in;
    in.text_embeds   = static_cast<const __hip_bfloat16*>(e_txt.host_ptr);
    in.text_len      = static_cast<int32_t>(e_txt.shape[0]);
    in.text_dim      = static_cast<int32_t>(e_txt.shape[1]);
    in.x_video       = static_cast<const float*>(e_vid.host_ptr);
    in.vid_t         = static_cast<int32_t>(e_vid.shape[2]);
    in.vid_h         = static_cast<int32_t>(e_vid.shape[3]);
    in.vid_w         = static_cast<int32_t>(e_vid.shape[4]);
    in.x_audio       = static_cast<const float*>(e_aud.host_ptr);
    in.aud_t         = static_cast<int32_t>(e_aud.shape[3]);
    in.position_ids  = static_cast<const double*>(e_pos.host_ptr);
    in.seq_len       = static_cast<int32_t>(e_pos.shape[0]);
    in.segments      = seg_descs.data();
    in.num_segments  = n_seg;
    in.unique_t      = ut_ptr;
    in.num_unique_t  = m_all;
    in.idx_v         = idx_v;
    in.idx_a         = idx_a;

    H3Model model;
    H3ModelLoadOptions opts;
    opts.model_path = model_path;
    if (!model.init_weights_only(opts, &err)) {
        std::fprintf(stderr, "[FATAL] model.init_weights_only failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("  Loaded 50-layer resident H3Model (peak_vram_after_weights=%.2f MiB = %.2f GiB)\n",
                model.peak_vram_mib(), model.peak_vram_mib() / 1024.0);

    H3OracleStepOutputs out_dense_eager, out_dense_graph, out_spark_eager, out_spark_graph;
    if (!model.run_single_step_oracle(in, /*use_spark=*/false, 0.20f, /*use_hip_graph=*/false, out_dense_eager, &err)) {
        std::fprintf(stderr, "[FATAL] Dense Eager failed: %s\n", err.c_str());
        return 1;
    }
    if (!model.run_single_step_oracle(in, /*use_spark=*/false, 0.20f, /*use_hip_graph=*/true, out_dense_graph, &err)) {
        std::fprintf(stderr, "[FATAL] Dense HIP Graph failed: %s\n", err.c_str());
        return 1;
    }
    if (!model.run_single_step_oracle(in, /*use_spark=*/true, 0.20f, /*use_hip_graph=*/false, out_spark_eager, &err)) {
        std::fprintf(stderr, "[FATAL] Spark Eager failed: %s\n", err.c_str());
        return 1;
    }
    if (!model.run_single_step_oracle(in, /*use_spark=*/true, 0.20f, /*use_hip_graph=*/true, out_spark_graph, &err)) {
        std::fprintf(stderr, "[FATAL] Spark HIP Graph failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("  AdaLN 50L Precompute: %.2f ms | Peak VRAM: %.2f MiB (%.2f GiB)\n",
                model.adaln_precomp_ms(), model.peak_vram_mib(), model.peak_vram_mib() / 1024.0);

    bool all_pass = mod_row_exact && (model.peak_vram_mib() < 26.0 * 1024.0);

    const auto m_temb = compute_metrics_bf16(
        out_dense_graph.t_emb.data(), static_cast<const __hip_bfloat16*>(ref_temb.host_ptr), out_dense_graph.t_emb.size());
    const bool p_temb = (m_temb.nan_inf == 0 && m_temb.cos_sim > 0.9999 && m_temb.rel_l2 < 1e-3);
    print_gate("TimeEmbedder (BF16)", m_temb, p_temb);
    all_pass = all_pass && p_temb;

    const auto m_href = compute_metrics_bf16(
        out_dense_graph.h_after_refiner.data(), static_cast<const __hip_bfloat16*>(ref_href.host_ptr), out_dense_graph.h_after_refiner.size());
    const bool p_href = (m_href.nan_inf == 0 && m_href.cos_sim > 0.9999 && m_href.rel_l2 < 1e-2);
    print_gate("TokenRefiner (2L BF16)", m_href, p_href);
    all_pass = all_pass && p_href;

    const auto m_hin = compute_metrics_bf16(
        out_dense_graph.h_packed_in.data(), static_cast<const __hip_bfloat16*>(ref_hin.host_ptr), out_dense_graph.h_packed_in.size());
    const bool p_hin = (m_hin.nan_inf == 0 && m_hin.cos_sim > 0.9999 && m_hin.rel_l2 < 1e-2);
    print_gate("Packed Input h_packed_in", m_hin, p_hin);
    all_pass = all_pass && p_hin;

    const int32_t hidden = static_cast<int32_t>(ref_hin.shape[1]);
    auto print_layer_segs = [&](const char* tag, const __hip_bfloat16* pred, const __hip_bfloat16* ref) {
        const char* seg_names[3] = {"text", "audio", "video"};
        for (int s = 0; s < n_seg && s < 3; ++s) {
            const size_t st = static_cast<size_t>(seg_descs[s].start) * hidden;
            const size_t n  = static_cast<size_t>(seg_descs[s].stop - seg_descs[s].start) * hidden;
            const auto ms = compute_metrics_bf16(pred + st, ref + st, n);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s.%s[%d:%d]", tag, seg_names[s], seg_descs[s].start, seg_descs[s].stop);
            print_gate(lbl, ms, ms.cos_sim > 0.995);
        }
        const auto mall = compute_metrics_bf16(pred, ref, static_cast<size_t>(in.seq_len) * hidden);
        char lbl_all[64];
        std::snprintf(lbl_all, sizeof(lbl_all), "%s.ALL[0:%d]", tag, in.seq_len);
        print_gate(lbl_all, mall, mall.cos_sim > 0.995);
    };
    std::printf("  --- Layer-by-Layer Per-Segment Diagnostics (Dense & Spark) ---\n");
    print_layer_segs("in_pack", out_dense_eager.h_packed_in.data(), static_cast<const __hip_bfloat16*>(ref_hin.host_ptr));
    print_layer_segs("D_L00",   out_dense_eager.h_after_b0.data(),  static_cast<const __hip_bfloat16*>(ref_b0.host_ptr));
    print_layer_segs("D_L24",   out_dense_eager.h_after_b24.data(), static_cast<const __hip_bfloat16*>(ref_b24.host_ptr));
    print_layer_segs("D_L49",   out_dense_eager.h_final.data(),     static_cast<const __hip_bfloat16*>(ref_b49.host_ptr));
    print_layer_segs("S_L00",   out_spark_eager.h_after_b0.data(),  static_cast<const __hip_bfloat16*>(ref_b0s.host_ptr));
    print_layer_segs("S_L24",   out_spark_eager.h_after_b24.data(), static_cast<const __hip_bfloat16*>(ref_b24s.host_ptr));
    print_layer_segs("S_L49",   out_spark_eager.h_final.data(),     static_cast<const __hip_bfloat16*>(ref_ys.host_ptr));
    std::printf("  --------------------------------------------------------------\n");
    for (int l = 0; l < 50; ++l) {
        const size_t base = static_cast<size_t>(l) * in.seq_len * hidden;
        auto norm_seg = [&](const std::vector<__hip_bfloat16>& v, int a, int b) {
            double s = 0.0, mx = 0.0;
            for (int r = a; r < b; ++r) {
                for (int c = 0; c < hidden; ++c) {
                    double x = __bfloat162float(v[base + static_cast<size_t>(r) * hidden + c]);
                    s += x * x;
                    mx = std::max(mx, std::abs(x));
                }
            }
            return std::pair<double,double>{std::sqrt(s / ((b - a) * hidden)), mx};
        };
        auto [dt, dtm] = norm_seg(out_dense_eager.h_layers, 0, 192);
        auto [da, dam] = norm_seg(out_dense_eager.h_layers, 192, 448);
        auto [dv, dvm] = norm_seg(out_dense_eager.h_layers, 448, 1024);
        const auto m_ds = compute_metrics_bf16(
            out_spark_eager.h_layers.data() + base, out_dense_eager.h_layers.data() + base,
            static_cast<size_t>(in.seq_len) * hidden);
        if (l < 5 || l >= 23) {
            std::printf("  [L%02d] D_rms(txt=%.1f,aud=%.1f,vid=%.1f) max_txt=%.1f | S_vs_D cos=%.6f relL2=%.5f\n",
                        l, dt, da, dv, dtm, m_ds.cos_sim, m_ds.rel_l2);
        }
    }

    // P1-C Dense 50-layer gates: cos_sim > 0.995, relL2 < 0.08, NaN=0
    const auto m_yd = compute_metrics_bf16(
        out_dense_graph.h_final.data(), static_cast<const __hip_bfloat16*>(ref_yd.host_ptr), out_dense_graph.h_final.size());
    const bool p_yd = (m_yd.nan_inf == 0 && m_yd.cos_sim > 0.995 && m_yd.rel_l2 < 0.08);
    print_gate("50L Dense Hidden y_dense", m_yd, p_yd);
    all_pass = all_pass && p_yd;

    const auto m_vd = compute_metrics_f32(
        out_dense_graph.out_video.data(), static_cast<const float*>(ref_vd.host_ptr), out_dense_graph.out_video.size());
    const bool p_vd = (m_vd.nan_inf == 0 && m_vd.cos_sim > 0.995 && m_vd.rel_l2 < 0.08);
    print_gate("50L Dense Final out_video", m_vd, p_vd);
    all_pass = all_pass && p_vd;

    const auto m_ad = compute_metrics_f32(
        out_dense_graph.out_audio.data(), static_cast<const float*>(ref_ad.host_ptr), out_dense_graph.out_audio.size());
    const bool p_ad = (m_ad.nan_inf == 0 && m_ad.cos_sim > 0.995 && m_ad.rel_l2 < 0.08);
    print_gate("50L Dense Final out_audio", m_ad, p_ad);
    all_pass = all_pass && p_ad;

    // P1-C Spark(20%) 50-layer gates: cos_sim > 0.990, NaN=0
    const auto m_ys = compute_metrics_bf16(
        out_spark_graph.h_final.data(), static_cast<const __hip_bfloat16*>(ref_ys.host_ptr), out_spark_graph.h_final.size());
    const bool p_ys = (m_ys.nan_inf == 0 && m_ys.cos_sim > 0.990);
    print_gate("50L Spark(20%) Hidden y_spark", m_ys, p_ys);
    all_pass = all_pass && p_ys;

    const auto m_vs = compute_metrics_f32(
        out_spark_graph.out_video.data(), static_cast<const float*>(ref_vs.host_ptr), out_spark_graph.out_video.size());
    const bool p_vs = (m_vs.nan_inf == 0 && m_vs.cos_sim > 0.990);
    print_gate("50L Spark(20%) Final out_video", m_vs, p_vs);
    all_pass = all_pass && p_vs;

    const auto m_as = compute_metrics_f32(
        out_spark_graph.out_audio.data(), static_cast<const float*>(ref_as.host_ptr), out_spark_graph.out_audio.size());
    const bool p_as = (m_as.nan_inf == 0 && m_as.cos_sim > 0.990);
    print_gate("50L Spark(20%) Final out_audio", m_as, p_as);
    all_pass = all_pass && p_as;

    // HIP Graph vs Eager bit-exact gates: cos_sim == 1.000000, relL2 == 0
    const auto m_gd_y = compute_metrics_bf16(
        out_dense_graph.h_final.data(), out_dense_eager.h_final.data(), out_dense_graph.h_final.size());
    const auto m_gd_v = compute_metrics_f32(
        out_dense_graph.out_video.data(), out_dense_eager.out_video.data(), out_dense_graph.out_video.size());
    const bool p_gd = (m_gd_y.nan_inf == 0 && m_gd_y.rel_l2 == 0.0 && m_gd_v.rel_l2 == 0.0);
    print_gate("Dense HIP Graph vs Eager (50L)", m_gd_v, p_gd);
    all_pass = all_pass && p_gd;

    const auto m_gs_y = compute_metrics_bf16(
        out_spark_graph.h_final.data(), out_spark_eager.h_final.data(), out_spark_graph.h_final.size());
    const auto m_gs_v = compute_metrics_f32(
        out_spark_graph.out_video.data(), out_spark_eager.out_video.data(), out_spark_graph.out_video.size());
    const bool p_gs = (m_gs_y.nan_inf == 0 && m_gs_y.rel_l2 == 0.0 && m_gs_v.rel_l2 == 0.0);
    print_gate("Spark HIP Graph vs Eager (50L)", m_gs_v, p_gs);
    all_pass = all_pass && p_gs;

    std::printf("\n=== P1-C 50-LAYER VERDICT: %s ===\n", all_pass ? "ALL GATES PASSED" : "FAILED");
    return all_pass ? 0 : 1;
}
