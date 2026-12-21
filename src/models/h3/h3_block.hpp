#pragma once

#include "r9700/arena.hpp"
#include "r9700/kernels.hpp"
#include "r9700/pinned_copy.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace r9700::models::h3 {

// Contiguous host/device packet layout for async dual-buffer AdaLN H2D DMA prefetch
struct H3AdaLNPacketLayout {
    size_t qdata_off = 0;
    size_t qdata_bytes = 0;
    size_t scale_off = 0;
    size_t scale_bytes = 0;
    size_t bias_off = 0;
    size_t bias_bytes = 0;
    size_t total_bytes = 0;
};

// Pre-bound StaticArena activation workspace for zero-alloc, HIP-Graph-capturable forward
struct H3BlockWorkspace {
    int32_t max_s = 0;
    int32_t max_m = 0;
    int32_t mlp_chunk_tokens = 0;
    bool    chunked_attn = false;

    int8_t*         t_q_i8         = nullptr; // [max_m, adaln_in_dim]
    float*          t_scale_f32    = nullptr; // [max_m]
    __hip_bfloat16* adaln_raw_bf16 = nullptr; // [max_m, adaln_out_features]
    __hip_bfloat16* shift_msa      = nullptr; // [max_m * n_mod, hidden]
    __hip_bfloat16* scale_msa      = nullptr;
    __hip_bfloat16* gate_msa       = nullptr;
    __hip_bfloat16* shift_mlp      = nullptr;
    __hip_bfloat16* scale_mlp      = nullptr;
    __hip_bfloat16* gate_mlp       = nullptr;

    int8_t*         act_q_i8       = nullptr; // [tiled_a_padded_rows(max_s), max(hidden, inner, ffn)]
    float*          act_scale_f32  = nullptr; // [max_s]

    __hip_bfloat16* qkv_bf16       = nullptr; // [max_s, 3 * inner] (aliased with fc1_bf16)
    void*           attn_workspace = nullptr; // attn_workspace_bytes(max_s, H, D, true)
    __hip_bfloat16* fc1_bf16       = nullptr; // [max_s, 2 * ffn]
    __hip_bfloat16* proj_out_bf16  = nullptr; // [max_s, hidden]

    __hip_bfloat16* attn_out_bf16  = nullptr; // [max_s, max(inner, hidden)]
    __hip_bfloat16* mlp_out_bf16   = nullptr; // aliases attn_out_bf16
};

// Pure compute BF16 6-way AdaLN split (replaces 6x hipMemcpy2DAsync to eliminate SDMA contention)
void launch_split_adaln_6_bf16(
    const __hip_bfloat16* adaln_raw_bf16,
    __hip_bfloat16* shift_msa,
    __hip_bfloat16* scale_msa,
    __hip_bfloat16* gate_msa,
    __hip_bfloat16* shift_mlp,
    __hip_bfloat16* scale_mlp,
    __hip_bfloat16* gate_mlp,
    int32_t mod_rows,
    int32_t hidden,
    hipStream_t stream);

// Pure compute BF16 static-prefix KV pack/unpack between qkv_bf16 [S, 3*inner] and compact [rows, 2*inner]
void launch_pack_kv_prefix_bf16(
    const __hip_bfloat16* qkv_bf16,
    __hip_bfloat16* dst_kv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream);

void launch_unpack_kv_prefix_bf16(
    const __hip_bfloat16* src_kv_bf16,
    __hip_bfloat16* qkv_bf16,
    int32_t rows,
    int32_t inner,
    hipStream_t stream);

class H3DiTBlock {
public:
    static constexpr int32_t kLongSeqAttnThreshold = 96000;
    static constexpr int32_t kLongSeqAttnChunkRows = 16384;

    H3DiTBlock() = default;

    static int32_t resolve_mlp_chunk_tokens(int32_t max_s, int32_t mlp_chunk_tokens) noexcept;

    static size_t workspace_bytes(
        const H3Config& cfg,
        int32_t max_s,
        int32_t max_m,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true,
        int32_t n_modalities = 3);

    size_t workspace_bytes(
        int32_t max_s,
        int32_t max_m,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true) const;

    static H3AdaLNPacketLayout compute_adaln_packet_layout(const H3Config& cfg);

    // Pack layer's AdaLN (weight + scale + bias) from mmap into a contiguous host buffer
    // (e.g. hipHostMalloc pinned memory) for single-burst async H2D DMA.
    static bool pack_adaln_host_packet(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        void* dst_host_buf,
        std::string* err = nullptr);

    // Load block weights into weight_arena (using scratch_arena for temporary raw->tiled repack).
    // Allocates dual AdaLN device slots (0 and 1) for async H2D prefetch.
    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        StaticArena& weight_arena,
        StaticArena& scratch_arena,
        hipStream_t init_stream,
        std::string* err = nullptr) {
        return load_weights(st, cfg, layer_idx, weight_arena, scratch_arena, init_stream, err, true);
    }

    bool load_weights(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        int layer_idx,
        StaticArena& weight_arena,
        StaticArena& scratch_arena,
        hipStream_t init_stream,
        std::string* err,
        bool alloc_adaln_slots,
        PinnedStagingBuffer* h2d_stage = nullptr);

    // Allocate reusable activation workspace for up to (max_s, max_m) inside act_arena.
    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err = nullptr,
        int32_t mlp_chunk_tokens = 0) const {
        return allocate_workspace(act_arena, max_s, max_m, out_ws, err, mlp_chunk_tokens, true);
    }

    bool allocate_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err,
        int32_t mlp_chunk_tokens,
        bool alloc_adaln_ws) const;

    bool init_workspace(
        StaticArena& act_arena,
        int32_t max_s,
        int32_t max_m,
        H3BlockWorkspace& out_ws,
        std::string* err = nullptr,
        int32_t mlp_chunk_tokens = 0,
        bool alloc_adaln_ws = true) const {
        return allocate_workspace(act_arena, max_s, max_m, out_ws, err, mlp_chunk_tokens, alloc_adaln_ws);
    }

    // Async H2D prefetch of a packed pinned AdaLN host buffer into device slot (0 or 1).
    bool prefetch_adaln_async(
        const void* pinned_host_packet,
        int slot_idx,
        hipStream_t dma_stream);

    void set_active_adaln_slot(int slot_idx) {
        active_adaln_slot_ = (slot_idx & 1);
    }
    int active_adaln_slot() const { return active_adaln_slot_; }

    const H3Config& config() const { return cfg_; }
    const H3AdaLNPacketLayout& adaln_layout() const { return adaln_layout_; }
    const QuantWeightView& qkv_weight() const { return qkv_w_; }
    const QuantWeightView& out_weight() const { return out_w_; }
    const QuantWeightView& fc1_weight() const { return fc1_w_; }
    const QuantWeightView& fc2_weight() const { return fc2_w_; }

    // Stage 1: Unpruned AdaLN projection + 6-way BF16 split into ws modulation tables.
    // Reads active_adaln_slot_ only; once complete, active_adaln_slot_ can be immediately overwritten by async H2D DMA.
    bool forward_adaln(
        const __hip_bfloat16* t_emb_bf16,
        int32_t M,
        const H3BlockWorkspace& ws,
        hipStream_t compute_stream) const;

    // Stage 2a: Norm1 + Mod + ConvRot + QKV GEMM + QK-RoPE on [q_row_start, S).
    bool forward_qkv_rope(
        const __hip_bfloat16* x_in_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        hipStream_t compute_stream,
        int32_t q_row_start = 0) const;

    // Stage 2b: Dense/Spark Attn (Q on [q_row_start, S), KV on [0, S)) + OutProj + Res1 + Chunked MLP on [q_row_start, S).
    bool forward_attn_mlp(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start = 0,
        int32_t spark_sink_kv0 = 0,
        int32_t spark_sink_kv1 = 0) const;

    // Stage 2: Main DiTBlock body (Norm1 -> QKV -> QK-RoPE -> Dense/Spark Attn -> Out -> Res1 -> Norm2 -> FC1 -> SwiGLU -> FC2 -> Res2).
    // Consumes ws modulation tables; independent of adaln_slots_.
    bool forward_body(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start = 0,
        int32_t spark_sink_kv0 = 0,
        int32_t spark_sink_kv1 = 0) const;

    // Execute full unpruned DiTBlock forward in-place on x_inout_bf16 [S, hidden].
    // Zero allocations and zero host synchronizations (100% HIP-Graph-capturable).
    bool forward(
        __hip_bfloat16* x_inout_bf16,
        const __hip_bfloat16* t_emb_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        int32_t M,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream) const;

private:
    bool forward_body_chunked(
        __hip_bfloat16* x_inout_bf16,
        const ModSegment* segments_dev,
        int32_t n_segments,
        const float* cos_f32,
        const float* sin_f32,
        int32_t S,
        const H3BlockWorkspace& ws,
        bool use_spark,
        float spark_topk,
        hipStream_t compute_stream,
        int32_t q_row_start,
        int32_t spark_sink_kv0,
        int32_t spark_sink_kv1) const;

    H3Config cfg_{};
    int layer_idx_ = 0;
    int32_t n_modalities_ = 3;

    const __hip_bfloat16* norm1_w_  = nullptr;
    const __hip_bfloat16* norm2_w_  = nullptr;
    const __hip_bfloat16* q_norm_w_ = nullptr;
    const __hip_bfloat16* k_norm_w_ = nullptr;

    QuantWeightView qkv_w_{};
    QuantWeightView out_w_{};
    QuantWeightView fc1_w_{};
    QuantWeightView fc2_w_{};

    H3AdaLNPacketLayout adaln_layout_{};
    uint8_t* adaln_slot_base_[2] = {nullptr, nullptr};
    QuantWeightView adaln_slots_[2]{};
    int active_adaln_slot_ = 0;
};

} // namespace r9700::models::h3
