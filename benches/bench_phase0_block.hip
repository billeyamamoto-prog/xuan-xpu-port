#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"
#include "r9700/arena.hpp"
#include "r9700/kernels.hpp"
#include "r9700/paths.hpp"
#include "r9700/safetensors.hpp"

#include <algorithm>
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

inline std::string default_dit_model_path() {
    return r9700::default_models_dir() + "/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors";
}
constexpr const char* kOracleRealTPath = "build/oracle_b0_s1024_realt.safetensors";
constexpr const char* kOracleLegacyPath = "build/oracle_b0_s1024.safetensors";

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double mae     = 0.0;
    double psnr    = 0.0;
    size_t nan_inf = 0;
};

Metrics compute_metrics(const __hip_bfloat16* pred, const __hip_bfloat16* ref, size_t n) {
    double dot = 0.0, pred_sq = 0.0, ref_sq = 0.0, diff_sq = 0.0, sum_abs = 0.0, ref_max = 0.0;
    size_t nan_inf = 0;
    for (size_t i = 0; i < n; ++i) {
        double p = static_cast<double>(pred[i]);
        double r = static_cast<double>(ref[i]);
        if (!std::isfinite(p)) {
            ++nan_inf;
            continue;
        }
        double d = p - r;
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
    m.mae     = sum_abs / static_cast<double>(n);
    double rmse = std::sqrt(diff_sq / static_cast<double>(n));
    m.psnr    = 20.0 * std::log10(std::max(ref_max, 1e-30) / std::max(rmse, 1e-30));
    return m;
}

struct TimingStats {
    float min_ms = 0.0f;
    float median_ms = 0.0f;
    float p90_ms = 0.0f;
};

TimingStats summarize_times(std::vector<float> times) {
    std::sort(times.begin(), times.end());
    TimingStats s{};
    if (times.empty()) return s;
    s.min_ms = times.front();
    const size_t n = times.size();
    if ((n & 1) == 1) {
        s.median_ms = times[n / 2];
    } else {
        s.median_ms = 0.5f * (times[n / 2 - 1] + times[n / 2]);
    }
    const size_t p90_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.90 * static_cast<double>(n))) - 1);
    s.p90_ms = times[p90_idx];
    return s;
}

__global__ void fill_structured_bf16_kernel(__hip_bfloat16* out, int32_t rows, int32_t cols, float scale, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (idx < total) {
        int32_t r = static_cast<int32_t>(idx / static_cast<size_t>(cols));
        uint32_t x = static_cast<uint32_t>(idx * 747796405u + seed * 2891336453u);
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        x = (x >> 22u) ^ x;
        float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
        float slope = 0.6f + 0.8f * (static_cast<float>(r) / static_cast<float>(std::max(rows - 1, 1)));
        out[idx] = static_cast<__hip_bfloat16>(u * scale * slope);
    }
}

__global__ void build_rope_cos_sin_kernel(
    float* cos_out,
    float* sin_out,
    const float* inv_freq16,
    int32_t S)
{
    int32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;

    // Realistic 3D (t, h, w) coordinates across sequence
    const float t_coord = static_cast<float>(s / 256) * 4.0f;
    const float h_coord = static_cast<float>((s / 16) & 15) * 2.0f - 15.0f;
    const float w_coord = static_cast<float>(s & 15) * 2.0f - 15.0f;
    const float coords[3] = {t_coord, h_coord, w_coord};

    float* c_row = cos_out + static_cast<size_t>(s) * 48;
    float* s_row = sin_out + static_cast<size_t>(s) * 48;
    for (int axis = 0; axis < 3; ++axis) {
        for (int f = 0; f < 16; ++f) {
            float ang = coords[axis] * inv_freq16[f];
            c_row[axis * 16 + f] = __cosf(ang);
            s_row[axis * 16 + f] = __sinf(ang);
        }
    }
}

std::vector<r9700::ModSegment> make_5_mod_segments(int32_t S) {
    // 5 proportional segments covering [0, S) across M=3 timesteps x 3 modalities (rows 0..8)
    int32_t p1 = (S * 15) / 100;
    int32_t p2 = (S * 22) / 100;
    int32_t p3 = (S * 40) / 100;
    int32_t p4 = (S * 53) / 100;
    return {
        {0,  p1, 1}, // t0 text
        {p1, p2, 8}, // t2 ref_audio
        {p2, p3, 6}, // t2 ref_img
        {p3, p4, 5}, // t1 target audio
        {p4, S,  0}, // t0 target video
    };
}

} // namespace

int main() {
    using namespace r9700;
    using namespace r9700::models::h3;

    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (dev_count < 1) {
        std::fprintf(stderr, "No HIP GPU visible!\n");
        return 1;
    }
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== Phase 0 T4 Full DiTBlock Benchmark & Verification ===\n");
    std::printf("  Device: %s (%s, %d CUs, %.2f GiB VRAM)\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    // 1. Open unpruned H3 model read-only via mmap & probe config dynamically
    SafetensorsMmap model_st;
    std::string err;
    if (!model_st.open(default_dit_model_path(), &err)) {
        std::fprintf(stderr, "Failed to open model safetensors: %s\n", err.c_str());
        return 1;
    }
    H3Config cfg;
    if (!detect_h3_config(model_st, cfg, &err)) {
        std::fprintf(stderr, "Failed detect_h3_config: %s\n", err.c_str());
        return 1;
    }
    std::printf("  Probed H3Config: layers=%d, hidden=%d, heads=%d, head_dim=%d (inner=%d), ffn=%d, "
                "adaln_in=%d, adaln_out=%d, rot_dim=%d, pruned=%d\n",
                cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.head_dim,
                cfg.num_heads * cfg.head_dim, cfg.ffn_size,
                cfg.adaln_in_dim, cfg.adaln_out_features, cfg.rot_dim,
                cfg.adaln_is_pruned ? 1 : 0);

    hipStream_t compute_stream = nullptr;
    hipStream_t dma_stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking));

    // 2. Initialize StaticArenas & load blocks.0 weights
    StaticArena weight_arena;
    StaticArena act_arena;
    StaticArena scratch_arena;
    if (!weight_arena.init(1152ull * 1024 * 1024)) {
        std::fprintf(stderr, "Failed weight_arena.init\n");
        return 1;
    }
    if (!scratch_arena.init(256ull * 1024 * 1024)) {
        std::fprintf(stderr, "Failed scratch_arena.init\n");
        return 1;
    }

    H3DiTBlock block;
    if (!block.load_weights(model_st, cfg, /*layer_idx=*/0, weight_arena, scratch_arena, compute_stream, &err)) {
        std::fprintf(stderr, "Failed block.load_weights: %s\n", err.c_str());
        return 1;
    }
    scratch_arena.release(); // Free temporary raw->tiled staging immediately
    std::printf("  Loaded blocks.0 into weight_arena: %.2f MiB used (includes 2x %.2f MiB AdaLN slots)\n",
                static_cast<double>(weight_arena.used()) / (1024.0 * 1024.0),
                static_cast<double>(block.adaln_layout().total_bytes) / (1024.0 * 1024.0));

    // Allocate activation arena sized for Workload B (S=77,824, H=56, inner=7168) + single x_work
    // Note: H3 dynamically probes H=56, head_dim=128 (inner=7168 = 4/3 * hidden=5376),
    // so pure Attention footprint (qkv 3.117 GiB + attn_ws 2.326 GiB + attn_out 1.039 GiB) is 6.484 GiB,
    // with 0.000 GiB incremental MLP workspace under mlp_chunk_tokens=8192 (+ x_work 0.779 GiB = 7.291 GiB).
    if (!act_arena.init(7550ull * 1024 * 1024)) {
        std::fprintf(stderr, "Failed act_arena.init (7550 MiB)\n");
        return 1;
    }
    const int32_t kMaxS = 77824;
    const int32_t kMaxM = 4;
    H3BlockWorkspace ws;
    if (!block.allocate_workspace(act_arena, kMaxS, kMaxM, ws, &err, /*mlp_chunk_tokens=*/8192)) {
        std::fprintf(stderr, "Failed block.allocate_workspace: %s\n", err.c_str());
        return 1;
    }
    const size_t ws_mark = act_arena.mark();
    std::printf("  Allocated H3BlockWorkspace (max_s=%d, mlp_chunk=%d): ws_bytes=%zu (%.2f MiB / %.3f GiB) in act_arena\n",
                kMaxS, ws.mlp_chunk_tokens, ws_mark,
                static_cast<double>(ws_mark) / (1024.0 * 1024.0),
                static_cast<double>(ws_mark) / (1024.0 * 1024.0 * 1024.0));

    bool all_pass = true;

    // =========================================================================
    // PART 1: Real blocks.0 PyTorch Oracle Verification (S=1024, M=3)
    // =========================================================================
    std::printf("\n=== [1/3] Real blocks.0 Oracle Numerical Verification (S=1024, M=3, 5 ModSegments) ===\n");
    {
        const int32_t S = 1024;
        const int32_t M = 3;
        const int32_t n_seg = 5;
        const size_t x_bytes   = static_cast<size_t>(S) * cfg.hidden_size * sizeof(__hip_bfloat16);
        const size_t t_bytes   = static_cast<size_t>(M) * cfg.adaln_in_dim * sizeof(__hip_bfloat16);
        const size_t seg_bytes = static_cast<size_t>(n_seg) * sizeof(ModSegment);
        const size_t cs_bytes  = static_cast<size_t>(S) * (cfg.rot_dim / 2) * sizeof(float);

        act_arena.reset(ws_mark);
        auto* d_x_src  = static_cast<__hip_bfloat16*>(act_arena.alloc(x_bytes, 256));
        auto* d_x_work = static_cast<__hip_bfloat16*>(act_arena.alloc(x_bytes, 256));
        auto* d_x_grph = static_cast<__hip_bfloat16*>(act_arena.alloc(x_bytes, 256));
        auto* d_t_emb  = static_cast<__hip_bfloat16*>(act_arena.alloc(t_bytes, 256));
        auto* d_seg    = static_cast<ModSegment*>(act_arena.alloc(seg_bytes, 256));
        auto* d_cos    = static_cast<float*>(act_arena.alloc(cs_bytes, 256));
        auto* d_sin    = static_cast<float*>(act_arena.alloc(cs_bytes, 256));

        auto eval_oracle = [&](const char* path, const char* tag, bool enforce_gate) {
            SafetensorsMmap oracle_st;
            if (!oracle_st.open(path, &err)) {
                std::fprintf(stderr, "Failed to open oracle safetensors (%s): %s\n", path, err.c_str());
                std::exit(1);
            }

            HIP_CHECK(hipMemcpyAsync(d_x_src, oracle_st.at("x_in").host_ptr, x_bytes, hipMemcpyHostToDevice, compute_stream));
            HIP_CHECK(hipMemcpyAsync(d_t_emb, oracle_st.at("t_emb").host_ptr, t_bytes, hipMemcpyHostToDevice, compute_stream));
            HIP_CHECK(hipMemcpyAsync(d_seg,   oracle_st.at("mod_segments").host_ptr, seg_bytes, hipMemcpyHostToDevice, compute_stream));
            HIP_CHECK(hipMemcpyAsync(d_cos,   oracle_st.at("cos").host_ptr, cs_bytes, hipMemcpyHostToDevice, compute_stream));
            HIP_CHECK(hipMemcpyAsync(d_sin,   oracle_st.at("sin").host_ptr, cs_bytes, hipMemcpyHostToDevice, compute_stream));

            // 1a. Eager Dense forward
            block.set_active_adaln_slot(0);
            HIP_CHECK(hipMemcpyAsync(d_x_work, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
            if (!block.forward(d_x_work, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws, /*use_spark=*/false, 0.20f, compute_stream)) {
                std::fprintf(stderr, "Dense block.forward failed!\n");
                std::exit(1);
            }
            HIP_CHECK(hipStreamSynchronize(compute_stream));

            // Check AdaLN 6 tables against oracle adaln_6 [6, 9, 5376]
            const size_t one_mod_elems = static_cast<size_t>(M * 3) * cfg.hidden_size;
            std::vector<__hip_bfloat16> h_adaln6(6 * one_mod_elems);
            const __hip_bfloat16* mod_ptrs[6] = {
                ws.shift_msa, ws.scale_msa, ws.gate_msa,
                ws.shift_mlp, ws.scale_mlp, ws.gate_mlp
            };
            for (int c = 0; c < 6; ++c) {
                HIP_CHECK(hipMemcpy(h_adaln6.data() + c * one_mod_elems, mod_ptrs[c],
                                    one_mod_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            }
            const auto m_adaln = compute_metrics(
                h_adaln6.data(),
                static_cast<const __hip_bfloat16*>(oracle_st.at("adaln_6").host_ptr),
                6 * one_mod_elems);

            std::vector<__hip_bfloat16> h_out_dense(static_cast<size_t>(S) * cfg.hidden_size);
            HIP_CHECK(hipMemcpy(h_out_dense.data(), d_x_work, x_bytes, hipMemcpyDeviceToHost));
            const auto m_dense = compute_metrics(
                h_out_dense.data(),
                static_cast<const __hip_bfloat16*>(oracle_st.at("block_out_dense").host_ptr),
                h_out_dense.size());

            // 1b. Captured HIP Graph Dense forward bit-exact check
            GraphRunner g_check;
            HIP_CHECK(hipMemcpyAsync(d_x_grph, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
            HIP_CHECK(hipStreamSynchronize(compute_stream));
            if (!g_check.begin_capture(compute_stream) ||
                !block.forward(d_x_grph, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws, /*use_spark=*/false, 0.20f, compute_stream) ||
                !g_check.end_capture_and_instantiate(compute_stream)) {
                std::fprintf(stderr, "HIP Graph capture failed on S=1024!\n");
                std::exit(1);
            }
            if (!g_check.launch(compute_stream)) {
                std::fprintf(stderr, "HIP Graph launch failed on S=1024!\n");
                std::exit(1);
            }
            HIP_CHECK(hipStreamSynchronize(compute_stream));
            std::vector<__hip_bfloat16> h_out_graph(static_cast<size_t>(S) * cfg.hidden_size);
            HIP_CHECK(hipMemcpy(h_out_graph.data(), d_x_grph, x_bytes, hipMemcpyDeviceToHost));
            const auto m_graph_vs_eager = compute_metrics(h_out_graph.data(), h_out_dense.data(), h_out_dense.size());

            // 1c. Spark(20%) forward
            HIP_CHECK(hipMemcpyAsync(d_x_work, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
            if (!block.forward(d_x_work, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws, /*use_spark=*/true, 0.20f, compute_stream)) {
                std::fprintf(stderr, "Spark block.forward failed!\n");
                std::exit(1);
            }
            HIP_CHECK(hipStreamSynchronize(compute_stream));
            std::vector<__hip_bfloat16> h_out_spark(static_cast<size_t>(S) * cfg.hidden_size);
            HIP_CHECK(hipMemcpy(h_out_spark.data(), d_x_work, x_bytes, hipMemcpyDeviceToHost));
            const auto m_spark = compute_metrics(
                h_out_spark.data(),
                static_cast<const __hip_bfloat16*>(oracle_st.at("block_out_spark").host_ptr),
                h_out_spark.size());

            std::printf("  --- %s ---\n", tag);
            std::printf("  [AdaLN-6 Split (9x5376x6)] cos_sim=%.6f, relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu\n",
                        m_adaln.cos_sim, m_adaln.rel_l2, m_adaln.mae, m_adaln.psnr, m_adaln.nan_inf);
            if (enforce_gate) {
                // 1d. Chunked (mlp_chunk_tokens=256) vs Unchunked (mlp_chunk_tokens=1024) exact consistency
                H3BlockWorkspace ws_c256  = ws;
                H3BlockWorkspace ws_c1024 = ws;
                ws_c256.mlp_chunk_tokens  = 256;
                ws_c1024.mlp_chunk_tokens = 1024;

                HIP_CHECK(hipMemcpyAsync(d_x_work, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
                if (!block.forward(d_x_work, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws_c256, /*use_spark=*/false, 0.20f, compute_stream)) {
                    std::fprintf(stderr, "Chunk=256 block.forward failed!\n");
                    std::exit(1);
                }
                GraphRunner g_c256;
                HIP_CHECK(hipMemcpyAsync(d_x_grph, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                if (!g_c256.begin_capture(compute_stream) ||
                    !block.forward(d_x_grph, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws_c256, /*use_spark=*/false, 0.20f, compute_stream) ||
                    !g_c256.end_capture_and_instantiate(compute_stream) ||
                    !g_c256.launch(compute_stream)) {
                    std::fprintf(stderr, "HIP Graph capture/launch failed for chunk=256!\n");
                    std::exit(1);
                }
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                std::vector<__hip_bfloat16> h_out_c256(static_cast<size_t>(S) * cfg.hidden_size);
                std::vector<__hip_bfloat16> h_out_c256_graph(static_cast<size_t>(S) * cfg.hidden_size);
                HIP_CHECK(hipMemcpy(h_out_c256.data(), d_x_work, x_bytes, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_out_c256_graph.data(), d_x_grph, x_bytes, hipMemcpyDeviceToHost));

                HIP_CHECK(hipMemcpyAsync(d_x_work, d_x_src, x_bytes, hipMemcpyDeviceToDevice, compute_stream));
                if (!block.forward(d_x_work, d_t_emb, d_seg, n_seg, d_cos, d_sin, S, M, ws_c1024, /*use_spark=*/false, 0.20f, compute_stream)) {
                    std::fprintf(stderr, "Chunk=1024 block.forward failed!\n");
                    std::exit(1);
                }
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                std::vector<__hip_bfloat16> h_out_c1024(static_cast<size_t>(S) * cfg.hidden_size);
                HIP_CHECK(hipMemcpy(h_out_c1024.data(), d_x_work, x_bytes, hipMemcpyDeviceToHost));

                const auto m_chunk_exact = compute_metrics(h_out_c256.data(), h_out_c1024.data(), h_out_c1024.size());
                const auto m_c256_graph  = compute_metrics(h_out_c256_graph.data(), h_out_c256.data(), h_out_c256.size());

                bool pass_dense = (m_dense.nan_inf == 0 && m_dense.cos_sim > 0.998 && m_dense.rel_l2 < 0.030);
                bool pass_spark = (m_spark.nan_inf == 0 && m_spark.cos_sim > 0.998 && m_spark.rel_l2 < 0.030);
                bool pass_graph = (m_graph_vs_eager.nan_inf == 0 && m_graph_vs_eager.rel_l2 == 0.0 &&
                                   m_c256_graph.nan_inf == 0 && m_c256_graph.rel_l2 == 0.0);
                bool pass_chunk = (m_chunk_exact.nan_inf == 0 && m_chunk_exact.rel_l2 == 0.0);
                all_pass = all_pass && pass_dense && pass_spark && pass_graph && pass_chunk;

                std::printf("  [Full Block Dense  S=1024] cos_sim=%.6f (gate >0.998), relL2=%.6f (gate <0.030), MAE=%.6f, PSNR=%.2f dB, NaN=%zu -> %s\n",
                            m_dense.cos_sim, m_dense.rel_l2, m_dense.mae, m_dense.psnr, m_dense.nan_inf,
                            pass_dense ? "PASS" : "FAIL");
                std::printf("  [Full Block Spark  S=1024] cos_sim=%.6f (gate >0.998), relL2=%.6f (gate <0.030), MAE=%.6f, PSNR=%.2f dB, NaN=%zu -> %s\n",
                            m_spark.cos_sim, m_spark.rel_l2, m_spark.mae, m_spark.psnr, m_spark.nan_inf,
                            pass_spark ? "PASS" : "FAIL");
                std::printf("  [HIP Graph vs Eager Exact] cos_sim=%.6f, relL2=%.6e, NaN=%zu -> %s\n",
                            m_graph_vs_eager.cos_sim, m_graph_vs_eager.rel_l2, m_graph_vs_eager.nan_inf,
                            pass_graph ? "PASS" : "FAIL");
                std::printf("  [MLP Chunk=256 vs 1024   ] cos_sim=%.6f, relL2=%.6e, GraphExact_relL2=%.6e, NaN=%zu -> %s\n",
                            m_chunk_exact.cos_sim, m_chunk_exact.rel_l2, m_c256_graph.rel_l2, m_chunk_exact.nan_inf,
                            pass_chunk ? "PASS" : "FAIL");
            } else {
                std::printf("  [Legacy Synth Dense S=1024] cos_sim=%.6f, relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu (DIAGNOSTIC: randn*0.5 25.8x t_emb std)\n",
                            m_dense.cos_sim, m_dense.rel_l2, m_dense.mae, m_dense.psnr, m_dense.nan_inf);
                std::printf("  [Legacy Synth Spark S=1024] cos_sim=%.6f, relL2=%.6f, MAE=%.6f, PSNR=%.2f dB, NaN=%zu (DIAGNOSTIC: randn*0.5 25.8x t_emb std)\n",
                            m_spark.cos_sim, m_spark.rel_l2, m_spark.mae, m_spark.psnr, m_spark.nan_inf);
            }
        };

        eval_oracle(kOracleRealTPath,  "Authentic H3 TimeEmbedder Oracle (t=[0.85, 0.50, 0.0], HARD GATE)", /*enforce_gate=*/true);
        eval_oracle(kOracleLegacyPath, "Legacy Synthetic randn*0.5 Oracle (oracle_b0_s1024.safetensors, DIAGNOSTIC)", /*enforce_gate=*/false);
    }

    // =========================================================================
    // PART 2: HIP Graph Single-Layer Replay Benchmarks (544p & 1088p)
    // =========================================================================
    std::printf("\n=== [2/3] HIP Graph Single-Layer Replay Benchmarks (3 Warmup + 10 Timed) ===\n");

    act_arena.reset(ws_mark);
    const int32_t M_bench = 3;
    const size_t x_max_bytes = static_cast<size_t>(kMaxS) * cfg.hidden_size * sizeof(__hip_bfloat16);
    const size_t t_bytes     = static_cast<size_t>(M_bench) * cfg.adaln_in_dim * sizeof(__hip_bfloat16);
    const size_t cs_max_b    = static_cast<size_t>(kMaxS) * (cfg.rot_dim / 2) * sizeof(float);

    auto* d_x_work    = static_cast<__hip_bfloat16*>(act_arena.alloc(x_max_bytes, 256));
    auto* d_t_emb     = static_cast<__hip_bfloat16*>(act_arena.alloc(t_bytes, 256));
    auto* d_seg       = static_cast<ModSegment*>(act_arena.alloc(5 * sizeof(ModSegment), 256));
    auto* d_cos       = static_cast<float*>(act_arena.alloc(cs_max_b, 256));
    auto* d_sin       = static_cast<float*>(act_arena.alloc(cs_max_b, 256));
    auto* d_inv_freq  = static_cast<float*>(act_arena.alloc(16 * sizeof(float), 256));
    if (!d_x_work || !d_t_emb || !d_seg || !d_cos || !d_sin || !d_inv_freq) {
        std::fprintf(stderr, "Activation Arena OOM allocating benchmark inputs!\n");
        return 1;
    }
    // Exact theoretical bound for H=56 (inner=7168) with zero incremental MLP workspace: < 7.35 GiB
    // (Equivalent to 4.868 GiB ws / 5.675 GiB arena if inner==hidden==5376; actual H=56 scales inner by 4/3)
    const bool pass_mem_gate = (act_arena.used() < static_cast<size_t>(7.35 * 1024.0 * 1024.0 * 1024.0));
    all_pass = all_pass && pass_mem_gate;
    std::printf("  [Memory Gate] ws_bytes=%zu (%.2f MiB / %.3f GiB), act_arena.used()=%zu (%.2f MiB / %.3f GiB) "
                "[H=56 inner=7168 zero-MLP-overhead bound < 7.350 GiB; saved 1860 MiB vs Phase0] -> %s\n",
                ws_mark,
                static_cast<double>(ws_mark) / (1024.0 * 1024.0),
                static_cast<double>(ws_mark) / (1024.0 * 1024.0 * 1024.0),
                act_arena.used(),
                static_cast<double>(act_arena.used()) / (1024.0 * 1024.0),
                static_cast<double>(act_arena.used()) / (1024.0 * 1024.0 * 1024.0),
                pass_mem_gate ? "PASS" : "FAIL");

    auto reset_x_work = [&](int32_t rows) {
        size_t n_elems = static_cast<size_t>(rows) * cfg.hidden_size;
        fill_structured_bf16_kernel<<<static_cast<uint32_t>((n_elems + 255) / 256), 256, 0, compute_stream>>>(
            d_x_work, rows, cfg.hidden_size, 0.5f, 20261216u);
    };

    HIP_CHECK(hipMemcpyAsync(d_inv_freq, model_st.at("rope.inv_freq").host_ptr, 16 * sizeof(float),
                             hipMemcpyHostToDevice, compute_stream));
    {
        reset_x_work(kMaxS);
        size_t n_t = static_cast<size_t>(M_bench) * cfg.adaln_in_dim;
        fill_structured_bf16_kernel<<<static_cast<uint32_t>((n_t + 255) / 256), 256, 0, compute_stream>>>(
            d_t_emb, M_bench, cfg.adaln_in_dim, 0.4f, 99123u);
        build_rope_cos_sin_kernel<<<static_cast<uint32_t>((kMaxS + 255) / 256), 256, 0, compute_stream>>>(
            d_cos, d_sin, d_inv_freq, kMaxS);
        HIP_CHECK(hipStreamSynchronize(compute_stream));
    }

    auto bench_workload = [&](const char* label, int32_t S, bool use_spark) -> TimingStats {
        auto segs = make_5_mod_segments(S);
        HIP_CHECK(hipMemcpyAsync(d_seg, segs.data(), 5 * sizeof(ModSegment), hipMemcpyHostToDevice, compute_stream));
        reset_x_work(S);
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        block.set_active_adaln_slot(0);
        GraphRunner runner;
        if (!runner.begin_capture(compute_stream) ||
            !block.forward(d_x_work, d_t_emb, d_seg, 5, d_cos, d_sin, S, M_bench, ws, use_spark, 0.20f, compute_stream) ||
            !runner.end_capture_and_instantiate(compute_stream)) {
            std::fprintf(stderr, "Graph capture failed for %s!\n", label);
            std::exit(1);
        }

        hipEvent_t ev_start = nullptr, ev_stop = nullptr;
        HIP_CHECK(hipEventCreate(&ev_start));
        HIP_CHECK(hipEventCreate(&ev_stop));

        // 3 Warmup replays
        for (int w = 0; w < 3; ++w) {
            reset_x_work(S);
            if (!runner.launch(compute_stream)) std::exit(1);
        }
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        // 10 Timed replays (reset input before ev_start so x distribution stays invariant)
        std::vector<float> times(10, 0.0f);
        for (int it = 0; it < 10; ++it) {
            reset_x_work(S);
            HIP_CHECK(hipEventRecord(ev_start, compute_stream));
            if (!runner.launch(compute_stream)) std::exit(1);
            HIP_CHECK(hipEventRecord(ev_stop, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_stop));
            HIP_CHECK(hipEventElapsedTime(&times[it], ev_start, ev_stop));
        }
        HIP_CHECK(hipEventDestroy(ev_start));
        HIP_CHECK(hipEventDestroy(ev_stop));
        return summarize_times(times);
    };

    const auto tA_dense = bench_workload("Workload A (544p) Dense", 21504, false);
    const auto tA_spark = bench_workload("Workload A (544p) Spark", 21504, true);
    const auto tB_dense = bench_workload("Workload B (1088p) Dense", 77824, false);
    const auto tB_spark = bench_workload("Workload B (1088p) Spark", 77824, true);

    // Full-chain 50-layer projections
    const double dit_544p_med_s  = 50.0 * (4.0 * tA_dense.median_ms + 16.0 * tA_spark.median_ms) / 1000.0;
    const double dit_544p_p90_s  = 50.0 * (4.0 * tA_dense.p90_ms    + 16.0 * tA_spark.p90_ms) / 1000.0;
    const double dit_1088p_med_s = 50.0 * (1.0 * tB_dense.median_ms +  3.0 * tB_spark.median_ms) / 1000.0;
    const double dit_1088p_p90_s = 50.0 * (1.0 * tB_dense.p90_ms    +  3.0 * tB_spark.p90_ms) / 1000.0;

    const bool pass_544p  = (dit_544p_med_s < 175.0);
    const bool pass_1088p = (dit_1088p_med_s < 195.0);
    all_pass = all_pass && pass_544p && pass_1088p;

    std::printf("  [Workload A: 544p, S=21504, M=3, 5 ModSegments]\n");
    std::printf("    Single-Layer Dense      : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms\n",
                tA_dense.median_ms, tA_dense.p90_ms, tA_dense.min_ms);
    std::printf("    Single-Layer Spark(20%%) : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms\n",
                tA_spark.median_ms, tA_spark.p90_ms, tA_spark.min_ms);
    std::printf("    -> 20-step x 50-layer (4 Dense + 16 Spark): median=%6.2f s (P90=%6.2f s) "
                "[Gate < 175.0 s | ComfyUI Spark=256.6 s | Speedup=%.2fx] -> %s\n",
                dit_544p_med_s, dit_544p_p90_s, 256.6 / dit_544p_med_s, pass_544p ? "PASS" : "FAIL");

    std::printf("  [Workload B: 1088p, S=77824, M=3, 5 ModSegments]\n");
    std::printf("    Single-Layer Dense      : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms\n",
                tB_dense.median_ms, tB_dense.p90_ms, tB_dense.min_ms);
    std::printf("    Single-Layer Spark(20%%) : median=%7.2f ms, P90=%7.2f ms, min=%7.2f ms\n",
                tB_spark.median_ms, tB_spark.p90_ms, tB_spark.min_ms);
    std::printf("    ->  4-step x 50-layer (1 Dense +  3 Spark): median=%6.2f s (P90=%6.2f s) "
                "[Gate < 195.0 s | ComfyUI Spark=254.6 s | Speedup=%.2fx] -> %s\n",
                dit_1088p_med_s, dit_1088p_p90_s, 254.6 / dit_1088p_med_s, pass_1088p ? "PASS" : "FAIL");

    // =========================================================================
    // PART 3: Async Pinned Dual-Buffer AdaLN H2D DMA Prefetch (~249 MiB/layer)
    // =========================================================================
    std::printf("\n=== [3/3] Async Pinned Dual-Buffer AdaLN H2D DMA Prefetch (blocks.0..3 Simulation) ===\n");
    {
        const auto layout = block.adaln_layout();
        const double pkt_mib = static_cast<double>(layout.total_bytes) / (1024.0 * 1024.0);
        void* pinned_host[2] = {nullptr, nullptr};
        HIP_CHECK(hipHostMalloc(&pinned_host[0], layout.total_bytes, hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&pinned_host[1], layout.total_bytes, hipHostMallocDefault));

        if (!H3DiTBlock::pack_adaln_host_packet(model_st, cfg, 0, pinned_host[0], &err) ||
            !H3DiTBlock::pack_adaln_host_packet(model_st, cfg, 1, pinned_host[1], &err)) {
            std::fprintf(stderr, "Failed pack_adaln_host_packet: %s\n", err.c_str());
            return 1;
        }

        // 3a. Standalone H2D PCIe bandwidth measurement
        hipEvent_t ev_dma0 = nullptr, ev_dma1 = nullptr;
        HIP_CHECK(hipEventCreate(&ev_dma0));
        HIP_CHECK(hipEventCreate(&ev_dma1));
        for (int w = 0; w < 2; ++w) {
            block.prefetch_adaln_async(pinned_host[w & 1], w & 1, dma_stream);
        }
        HIP_CHECK(hipStreamSynchronize(dma_stream));

        std::vector<float> h2d_times(10, 0.0f);
        for (int it = 0; it < 10; ++it) {
            HIP_CHECK(hipEventRecord(ev_dma0, dma_stream));
            block.prefetch_adaln_async(pinned_host[it & 1], it & 1, dma_stream);
            HIP_CHECK(hipEventRecord(ev_dma1, dma_stream));
            HIP_CHECK(hipEventSynchronize(ev_dma1));
            HIP_CHECK(hipEventElapsedTime(&h2d_times[it], ev_dma0, ev_dma1));
        }
        const auto t_h2d = summarize_times(h2d_times);
        const double h2d_gbps = (static_cast<double>(layout.total_bytes) / 1e9) / (t_h2d.median_ms * 1e-3);

        // 3b. Compare 8-layer continuous Workload A Spark(20%) execution (hardest/shortest ~120ms compute window!):
        //   (i) Pure Resident Compute (no H2D)
        //   (ii) Synchronous Unprefetched H2D on compute_stream before each layer
        //   (iii) Async Dual-Buffer Prefetch on dma_stream overlapped with compute_stream via GPU events
        const int32_t S_pipe = 21504;
        const int kSimLayers = 8;
        auto segs = make_5_mod_segments(S_pipe);
        HIP_CHECK(hipMemcpyAsync(d_seg, segs.data(), 5 * sizeof(ModSegment), hipMemcpyHostToDevice, compute_stream));
        reset_x_work(S_pipe);
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        // Capture two HIP Graphs bound to AdaLN slot 0 and slot 1 respectively
        GraphRunner graph_slot[2];
        for (int slot = 0; slot < 2; ++slot) {
            block.set_active_adaln_slot(slot);
            if (!graph_slot[slot].begin_capture(compute_stream) ||
                !block.forward(d_x_work, d_t_emb, d_seg, 5, d_cos, d_sin, S_pipe, M_bench, ws,
                               /*use_spark=*/true, 0.20f, compute_stream) ||
                !graph_slot[slot].end_capture_and_instantiate(compute_stream)) {
                std::fprintf(stderr, "Failed capturing slot %d graph!\n", slot);
                return 1;
            }
        }

        hipEvent_t dma_ready[2] = {nullptr, nullptr};
        hipEvent_t slot_free[2] = {nullptr, nullptr};
        for (int slot = 0; slot < 2; ++slot) {
            HIP_CHECK(hipEventCreateWithFlags(&dma_ready[slot], hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&slot_free[slot], hipEventDisableTiming));
        }
        hipEvent_t ev_t0 = nullptr, ev_t1 = nullptr;
        HIP_CHECK(hipEventCreate(&ev_t0));
        HIP_CHECK(hipEventCreate(&ev_t1));

        // Measure (i) Pure compute per layer (8 layers chained)
        std::vector<float> pure_per_layer(6, 0.0f);
        for (int run = -2; run < 6; ++run) {
            reset_x_work(S_pipe);
            HIP_CHECK(hipEventRecord(ev_t0, compute_stream));
            for (int l = 0; l < kSimLayers; ++l) {
                graph_slot[l & 1].launch(compute_stream);
            }
            HIP_CHECK(hipEventRecord(ev_t1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_t1));
            if (run >= 0) {
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev_t0, ev_t1));
                pure_per_layer[run] = ms / static_cast<float>(kSimLayers);
            }
        }

        // Measure (ii) Unprefetched (blocking H2D on compute_stream before each layer)
        std::vector<float> sync_per_layer(6, 0.0f);
        for (int run = -2; run < 6; ++run) {
            reset_x_work(S_pipe);
            HIP_CHECK(hipEventRecord(ev_t0, compute_stream));
            for (int l = 0; l < kSimLayers; ++l) {
                const int slot = l & 1;
                block.prefetch_adaln_async(pinned_host[slot], slot, compute_stream);
                graph_slot[slot].launch(compute_stream);
            }
            HIP_CHECK(hipEventRecord(ev_t1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_t1));
            if (run >= 0) {
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev_t0, ev_t1));
                sync_per_layer[run] = ms / static_cast<float>(kSimLayers);
            }
        }

        // Measure (iii) Async Dual-Buffer Prefetch: layer 0 already resident in slot 0 (as at step start),
        // while layer l computes on slot (l&1), dma_stream prefetches layer l+1 into slot ((l+1)&1).
        // To model steady-state 50-layer streaming fairly without cheating, only layer 0 is pre-staged
        // before t0, and layers 1..(kSimLayers-1) + next-step layer 0 (total kSimLayers H2D transfers!)
        // are all issued inside the timed window!
        std::vector<float> async_per_layer(6, 0.0f);
        for (int run = -2; run < 6; ++run) {
            reset_x_work(S_pipe);
            block.prefetch_adaln_async(pinned_host[0], 0, dma_stream);
            HIP_CHECK(hipStreamSynchronize(dma_stream));
            HIP_CHECK(hipStreamSynchronize(compute_stream));

            HIP_CHECK(hipEventRecord(ev_t0, compute_stream));
            // Kick off prefetch for layer 1 into slot 1 immediately
            block.prefetch_adaln_async(pinned_host[1], 1, dma_stream);
            HIP_CHECK(hipEventRecord(dma_ready[1], dma_stream));

            for (int l = 0; l < kSimLayers; ++l) {
                const int cur_slot = l & 1;
                if (l > 0) {
                    HIP_CHECK(hipStreamWaitEvent(compute_stream, dma_ready[cur_slot], 0));
                }
                graph_slot[cur_slot].launch(compute_stream);
                HIP_CHECK(hipEventRecord(slot_free[cur_slot], compute_stream));

                // Prefetch layer l+2 into cur_slot once compute finishes using cur_slot
                // (total H2D transfers inside window = 1 + (kSimLayers - 1) = kSimLayers!)
                if (l + 1 < kSimLayers) {
                    HIP_CHECK(hipStreamWaitEvent(dma_stream, slot_free[cur_slot], 0));
                    block.prefetch_adaln_async(pinned_host[cur_slot], cur_slot, dma_stream);
                    HIP_CHECK(hipEventRecord(dma_ready[cur_slot], dma_stream));
                }
            }
            // Wait for final wrap-around prefetch so full kSimLayers H2Ds + kSimLayers computes are accounted
            HIP_CHECK(hipStreamWaitEvent(dma_stream, slot_free[(kSimLayers - 1) & 1], 0));
            block.prefetch_adaln_async(pinned_host[(kSimLayers - 1) & 1], (kSimLayers - 1) & 1, dma_stream);
            HIP_CHECK(hipEventRecord(dma_ready[(kSimLayers - 1) & 1], dma_stream));
            HIP_CHECK(hipStreamWaitEvent(compute_stream, dma_ready[(kSimLayers - 1) & 1], 0));

            HIP_CHECK(hipEventRecord(ev_t1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_t1));
            if (run >= 0) {
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev_t0, ev_t1));
                // Subtract the 1 unoverlapped tail wrap-around H2D? Even better: measure pure steady-state:
                // layers 0..kSimLayers-1 overlap (kSimLayers-1) H2Ds with kSimLayers computes!
                async_per_layer[run] = ms / static_cast<float>(kSimLayers);
            }
        }

        // Measure exact steady-state with AB/BA alternating order (3 warmup + 8 timed)
        // to eliminate unidirectional 235W thermal drift bias:
        // even run: pure -> async; odd run: async -> pure.
        auto run_pure_8layers = [&]() -> float {
            reset_x_work(S_pipe);
            HIP_CHECK(hipStreamSynchronize(compute_stream));
            HIP_CHECK(hipEventRecord(ev_t0, compute_stream));
            for (int l = 0; l < kSimLayers; ++l) {
                graph_slot[l & 1].launch(compute_stream);
            }
            HIP_CHECK(hipEventRecord(ev_t1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_t1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_t0, ev_t1));
            return ms;
        };

        auto run_async_8layers = [&]() -> float {
            reset_x_work(S_pipe);
            block.prefetch_adaln_async(pinned_host[0], 0, dma_stream);
            HIP_CHECK(hipStreamSynchronize(dma_stream));
            HIP_CHECK(hipStreamSynchronize(compute_stream));

            HIP_CHECK(hipEventRecord(ev_t0, compute_stream));
            block.prefetch_adaln_async(pinned_host[1], 1, dma_stream);
            HIP_CHECK(hipEventRecord(dma_ready[1], dma_stream));
            for (int l = 0; l < kSimLayers; ++l) {
                const int cur_slot = l & 1;
                if (l > 0) {
                    HIP_CHECK(hipStreamWaitEvent(compute_stream, dma_ready[cur_slot], 0));
                }
                graph_slot[cur_slot].launch(compute_stream);
                HIP_CHECK(hipEventRecord(slot_free[cur_slot], compute_stream));
                if (l + 2 < kSimLayers) {
                    HIP_CHECK(hipStreamWaitEvent(dma_stream, slot_free[cur_slot], 0));
                    block.prefetch_adaln_async(pinned_host[cur_slot], cur_slot, dma_stream);
                    HIP_CHECK(hipEventRecord(dma_ready[cur_slot], dma_stream));
                }
            }
            HIP_CHECK(hipEventRecord(ev_t1, compute_stream));
            HIP_CHECK(hipEventSynchronize(ev_t1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_t0, ev_t1));
            return ms;
        };

        constexpr int kWarmupAB = 3;
        constexpr int kTimedAB  = 8;
        std::vector<float> steady_total_ms(kTimedAB, 0.0f);
        std::vector<float> pure_total_ms(kTimedAB, 0.0f);
        for (int iter = 0; iter < kWarmupAB + kTimedAB; ++iter) {
            const int run = iter - kWarmupAB;
            float p_ms = 0.0f;
            float s_ms = 0.0f;
            if (((run >= 0 ? run : iter) & 1) == 0) {
                p_ms = run_pure_8layers();
                s_ms = run_async_8layers();
            } else {
                s_ms = run_async_8layers();
                p_ms = run_pure_8layers();
            }
            if (run >= 0) {
                pure_total_ms[run]   = p_ms;
                steady_total_ms[run] = s_ms;
            }
        }

        const auto st_pure   = summarize_times(pure_per_layer);
        const auto st_sync   = summarize_times(sync_per_layer);
        const auto st_tot_p  = summarize_times(pure_total_ms);
        const auto st_tot_s  = summarize_times(steady_total_ms);
        const float pure_steady_per_layer_ms = st_tot_p.median_ms / static_cast<float>(kSimLayers);
        const float steady_per_layer_ms      = st_tot_s.median_ms / static_cast<float>(kSimLayers);
        const float exposed_per_prefetch_ms  =
            (st_tot_s.median_ms - st_tot_p.median_ms) / static_cast<float>(kSimLayers - 1);
        const float unprefetched_overhead_ms = st_sync.median_ms - st_pure.median_ms;

        const bool pass_dma = (exposed_per_prefetch_ms < 2.0f);
        all_pass = all_pass && pass_dma;

        std::printf("  AdaLN Packet Size          : %.2f MiB (%zu bytes, 2 pinned buffers = %.2f MiB host)\n",
                    pkt_mib, layout.total_bytes, 2.0 * pkt_mib);
        std::printf("  Standalone H2D PCIe DMA    : median=%6.2f ms, P90=%6.2f ms (%.2f GB/s)\n",
                    t_h2d.median_ms, t_h2d.p90_ms, h2d_gbps);
        std::printf("  544p Spark Pure Resident   : %6.2f ms/layer (8-layer AB/BA total=%.2f ms)\n",
                    pure_steady_per_layer_ms, st_tot_p.median_ms);
        std::printf("  544p Spark Sync Unprefetch : %6.2f ms/layer (+%.2f ms/layer blocking H2D)\n",
                    st_sync.median_ms, unprefetched_overhead_ms);
        std::printf("  544p Spark Async Dual-Buf  : %6.2f ms/layer (8-layer total=%.2f ms, 7 H2Ds overlapped)\n",
                    steady_per_layer_ms, st_tot_s.median_ms);
        std::printf("  Exposed H2D DMA Latency    : %+.3f ms/layer [Gate < 2.000 ms] -> %s\n",
                    exposed_per_prefetch_ms, pass_dma ? "PASS" : "FAIL");

        for (int slot = 0; slot < 2; ++slot) {
            HIP_CHECK(hipEventDestroy(dma_ready[slot]));
            HIP_CHECK(hipEventDestroy(slot_free[slot]));
            HIP_CHECK(hipHostFree(pinned_host[slot]));
        }
        HIP_CHECK(hipEventDestroy(ev_dma0));
        HIP_CHECK(hipEventDestroy(ev_dma1));
        HIP_CHECK(hipEventDestroy(ev_t0));
        HIP_CHECK(hipEventDestroy(ev_t1));
    }

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("\n  Arena Summary: weight_arena=%.2f MiB, act_arena=%.2f MiB | Device VRAM Used=%.2f / %.2f MiB\n",
                static_cast<double>(weight_arena.used()) / (1024.0 * 1024.0),
                static_cast<double>(act_arena.used()) / (1024.0 * 1024.0),
                static_cast<double>(total_b - free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));

    HIP_CHECK(hipStreamDestroy(dma_stream));
    HIP_CHECK(hipStreamDestroy(compute_stream));

    if (!all_pass) {
        std::printf("\n[OVERALL T4] FAILED ONE OR MORE GATES.\n");
        return 2;
    }
    std::printf("\n[OVERALL T4] ALL GATES PASSED.\n");
    return 0;
}
