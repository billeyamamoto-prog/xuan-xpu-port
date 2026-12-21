#pragma once

#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_adaln_precompute.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_cond_io.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_mode_runtime.hpp"
#include "models/h3/h3_modules.hpp"
#include "models/h3/h3_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::models::h3 {

struct H3ModelLoadOptions {
    std::string model_path;
    std::string lora_path;
    float lora_strength = 1.0f;
    bool reuse_kv = false; // Experimental approximate KV reuse (off by default; disabled when uncond CFG > 1 branch is active)
    bool lock_audio = false;
    int32_t mlp_chunk_tokens = 0; // 0 = auto (unchunked <= 84K tokens, 16384 for ultra-long sequences)
    std::vector<H3LoraSpec> loras = {};
    int32_t max_seq_len_hint = 0;
    int32_t max_text_len_hint = 0;
};

struct H3OracleStepInputs {
    const __hip_bfloat16* text_embeds = nullptr; // [L_txt, text_dim] or [L_txt, hidden_size] on host
    int32_t text_len = 0;
    int32_t text_dim = 0;
    const int32_t* text_token_tags = nullptr;    // optional [L_txt] on host

    const float* x_video = nullptr;              // [1, 24, T, H, W] F32 on host
    int32_t vid_t = 0;
    int32_t vid_h = 0;
    int32_t vid_w = 0;

    const float* x_audio = nullptr;              // [1, 32, 2, Ta] F32 on host
    int32_t aud_t = 0;

    const double* position_ids = nullptr;        // [S, 3] F64 on host
    int32_t seq_len = 0;

    const H3SegmentDesc* segments = nullptr;     // [n_seg]
    int32_t num_segments = 0;

    const float* unique_t = nullptr;             // [M_all] sorted ascending F32 on host
    int32_t num_unique_t = 0;
    int32_t idx_v = 0;
    int32_t idx_a = 0;
    int32_t idx_vcond = -1;
    int32_t idx_acond = -1;
};

struct H3OracleStepOutputs {
    std::vector<__hip_bfloat16> t_emb;           // [M_all, time_embed_dim]
    std::vector<__hip_bfloat16> h_after_refiner; // [L_txt, hidden_size]
    std::vector<__hip_bfloat16> h_packed_in;     // [S, hidden_size]
    std::vector<__hip_bfloat16> h_after_b0;      // [S, hidden_size] eager checkpoint
    std::vector<__hip_bfloat16> h_after_b24;     // [S, hidden_size] eager checkpoint
    std::vector<__hip_bfloat16> h_layers;        // optional [50 * S * hidden_size]
    std::vector<__hip_bfloat16> h_final;         // [S, hidden_size] after all 50 blocks
    std::vector<float> out_video;                // [1, 24, T, H, W] F32 (-out velocity)
    std::vector<float> out_audio;                // [1, 32, 2, Ta] F32 (-out velocity)
};

class H3Model {
public:
    H3Model() = default;
    ~H3Model();

    H3Model(const H3Model&) = delete;
    H3Model& operator=(const H3Model&) = delete;

    // Full initialization for end-to-end sampling (used by h3_dit_run).
    bool init(
        const H3ModelLoadOptions& opts,
        const H3CondPackage& pkg,
        const H3TimestepSchedule& sched,
        std::string* err = nullptr);

    // Execute one Dual-Clock DiT forward step predicting (-out) velocities on host buffers.
    bool run_step(
        const H3StepContext& ctx,
        const float* video_x_host,
        const float* audio_x_host,
        float* v_pred_video_host,
        float* v_pred_audio_host,
        std::string* err = nullptr);

    // Bind unconditional condition package for CFG > 1 dual-pass sampling.
    bool init_uncond_branch(
        const H3CondPackage& uncond_pkg,
        std::string* err = nullptr);

    // Execute conditional or unconditional Dual-Clock DiT forward step.
    bool run_step_branch(
        const H3StepContext& ctx,
        bool is_uncond,
        const float* video_x_host,
        const float* audio_x_host,
        float* v_pred_video_host,
        float* v_pred_audio_host,
        std::string* err = nullptr);

    // Run full Flow-Matching Euler loop with CFG > 1 dual-pass & keyframe/guide reinjection.
    // Note: reuse_kv is an experimental approximate mode (off by default) and is forced false when cfg_scale > 1.0f.
    bool sample_mode_runtime(
        const H3DualPassScheduleConfig& sched_cfg,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        const KeyframeReinjectEngine* reinject_engine = nullptr,
        int32_t* out_model_evals = nullptr,
        int32_t* out_cond_evals = nullptr,
        int32_t* out_uncond_evals = nullptr,
        std::string* err = nullptr);

    // End-to-end Flow-Matching Euler sampler entrypoints (enforcing sample_cfg.reuse_kv = false when cfg_scale > 1.0f).
    bool sample_e2e(
        H3DualPassScheduleConfig sample_cfg,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        const KeyframeReinjectEngine* reinject_engine = nullptr,
        int32_t* out_model_evals = nullptr,
        std::string* err = nullptr);

    bool sample_e2e(
        H3SampleConfig sample_cfg,
        float cfg_scale,
        const H3TimestepSchedule& t_sched,
        const float* video_noise,
        const float* video_init,
        float* video_out,
        const float* audio_noise,
        const float* audio_init,
        float* audio_out,
        std::string* err = nullptr);

    // Lightweight weight-only loader + single-step Oracle runner for test_50layer_parity.
    bool init_weights_only(
        const H3ModelLoadOptions& opts,
        std::string* err = nullptr);

    bool run_single_step_oracle(
        const H3OracleStepInputs& in,
        bool use_spark,
        float spark_topk,
        bool use_hip_graph,
        H3OracleStepOutputs& out,
        std::string* err = nullptr);

    void release();

    double adaln_precomp_ms() const { return adaln_precomp_ms_; }
    double lora_fold_ms() const { return lora_fold_ms_; }
    double peak_vram_mib() const { return peak_vram_mib_; }

    const H3Config& config() const { return cfg_; }
    const H3NonBlockDims& non_block_dims() const { return non_block_.dims(); }
    const H3DitProbeReport& dit_probe() const { return dit_probe_; }

private:
    struct ExpandedModSpan {
        int32_t start = 0;
        int32_t stop = 0;
        H3SegmentKind kind = H3SegmentKind::Text;
        int32_t tag = 0; // 0=visual, 1=text, 2=audio
    };

    bool load_all_weights(
        const H3ModelLoadOptions& opts,
        std::string* err);

    bool build_expanded_mod_spans(
        const std::vector<H3SegmentDesc>& segs,
        const int32_t* text_token_tags,
        int32_t text_len,
        int32_t seq_len,
        std::string* err);

    void fill_step_mod_segments(
        int32_t idx_v,
        int32_t idx_a,
        int32_t idx_vcond,
        int32_t idx_acond,
        ModSegment* dst_segments) const;

    bool capture_backbone_graph(
        GraphRunner& runner,
        bool use_spark,
        float spark_topk,
        std::string* err);

    void update_peak_vram();
    void release_uncond_branch();

    struct UncondSessionState {
        bool ready = false;
        int32_t seq_len = 0;
        int32_t text_len = 0;
        int32_t static_end_row = 0;
        H3SegmentDesc audio_seg{};
        bool has_audio_seg = false;
        H3SegmentDesc video_seg{};
        bool has_video_seg = false;
        std::vector<ExpandedModSpan> expanded_spans;
        ModSegment* h_mod_segments_pinned = nullptr;
        StaticArena arena;
        float* d_cos = nullptr;
        float* d_sin = nullptr;
        __hip_bfloat16* d_h_static = nullptr;
        __hip_bfloat16* d_h_work = nullptr;
        ModSegment* d_mod_segments = nullptr;
        H3BlockWorkspace custom_bws{};
        bool use_custom_bws = false;
    };

    SafetensorsMmap model_mmap_;
    H3Config cfg_{};
    H3DitProbeReport dit_probe_{};
    H3ModelLoadOptions opts_{};

    hipStream_t stream_ = nullptr;
    kernels::BlasLtContext blas_;

    StaticArena weight_arena_;
    StaticArena adaln_arena_;
    StaticArena act_arena_;

    H3NonBlockModules non_block_;
    std::vector<H3DiTBlock> blocks_;
    H3AdalnTable adaln_table_;
    std::vector<H3BlockWorkspace> block_ws_;
    H3ModulesWorkspace mod_ws_{};

    // Sequence & target geometry for active session
    int32_t seq_len_ = 0;
    int32_t unique_t_count_ = 0;
    int32_t text_len_ = 0;
    int32_t vid_t_ = 0;
    int32_t vid_h_ = 0;
    int32_t vid_w_ = 0;
    int32_t vid_h_pad_ = 0;
    int32_t vid_w_pad_ = 0;
    int32_t vid_tokens_ = 0;
    int32_t aud_t_ = 0;
    int32_t aud_tokens_ = 0;
    size_t video_numel_ = 0;
    size_t audio_numel_ = 0;

    H3SegmentDesc audio_seg_desc_{};
    bool has_audio_seg_ = false;
    H3SegmentDesc video_seg_desc_{};
    bool has_video_seg_ = false;

    std::vector<ExpandedModSpan> expanded_spans_;
    ModSegment* h_mod_segments_pinned_ = nullptr;
    PinnedStagingBuffer io_stage_;

    // Persistent device buffers inside act_arena_
    __hip_bfloat16* d_t_emb_all_ = nullptr;   // [M_all, time_embed_dim]
    float* d_cos_ = nullptr;                  // [S, rot_dim / 2]
    float* d_sin_ = nullptr;                  // [S, rot_dim / 2]
    __hip_bfloat16* d_h_static_ = nullptr;    // [static_end_row, hidden_size] pre-populated static conditioning prefix
    __hip_bfloat16* d_h_work_ = nullptr;      // [S, hidden_size] in-place 50-block buffer
    ModSegment* d_mod_segments_ = nullptr;    // [num_mod_segments]

    float* d_video_in_ = nullptr;             // [1, 24, T, H, W]
    float* d_audio_in_ = nullptr;             // [1, 32, 2, Ta]
    float* d_video_rows_out_ = nullptr;       // [vid_tokens, 96]
    float* d_audio_rows_out_ = nullptr;       // [aud_tokens, 32]
    float* d_video_out_ = nullptr;            // [1, 24, T, H, W]
    float* d_audio_out_ = nullptr;            // [1, 32, 2, Ta]

    GraphRunner graph_dense_;
    GraphRunner graph_spark_;
    float captured_spark_topk_ = -1.0f;

    // P1-E static-prefix KV reuse (50-layer pinned host cache + dual-buffer async DMA)
    int32_t reuse_rows_ = 0;
    bool kv_cache_valid_ = false;
    size_t kv_layer_elems_ = 0;
    size_t kv_layer_bytes_ = 0;
    __hip_bfloat16* h_static_kv_ = nullptr;
    __hip_bfloat16* d_kv_stage_[2] = {nullptr, nullptr};
    hipStream_t kv_dma_stream_ = nullptr;
    hipEvent_t kv_event_a_[2] = {nullptr, nullptr};
    hipEvent_t kv_event_b_[2] = {nullptr, nullptr};

    double adaln_precomp_ms_ = 0.0;
    double lora_fold_ms_ = 0.0;
    double peak_vram_mib_ = 0.0;
    bool weights_loaded_ = false;
    bool session_ready_ = false;
    UncondSessionState uncond_{};
};

} // namespace r9700::models::h3
