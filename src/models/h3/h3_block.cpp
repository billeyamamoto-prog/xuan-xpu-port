#include "models/h3/h3_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace r9700::models::h3 {

namespace {

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

int16_t detect_convrot_group(const SafetensorsMmap& st, const std::string& quant_key, int16_t fallback) {
    if (!quant_key.empty() && st.has(quant_key)) {
        ComfyQuantInfo qi{};
        if (parse_comfy_quant(st.read_utf8_tensor(quant_key), qi)) {
            if (qi.convrot && qi.convrot_groupsize > 0) {
                return static_cast<int16_t>(qi.convrot_groupsize);
            }
            if (!qi.convrot) {
                return 0;
            }
        }
    }
    return fallback;
}

bool copy_entry_to_arena(
    const SafetensorsMmap& st,
    const std::string& key,
    StaticArena& arena,
    PinnedStagingBuffer& h2d_stage,
    void** out_dev_ptr,
    hipStream_t stream,
    std::string* err)
{
    if (!st.has(key)) {
        if (err) *err = "Missing safetensors key: " + key;
        return false;
    }
    const auto& e = st.at(key);
    void* d_ptr = arena.alloc(e.nbytes(), 256);
    if (!d_ptr) {
        if (err) *err = "StaticArena OOM allocating " + key;
        return false;
    }
    if (!h2d_stage.h2d(d_ptr, e.host_ptr, e.nbytes(), stream)) {
        if (err) *err = "Pinned H2D failed for " + key;
        return false;
    }
    *out_dev_ptr = d_ptr;
    return true;
}

bool load_tiled_i8_linear(
    const SafetensorsMmap& st,
    const std::string& w_key,
    const std::string& s_key,
    const std::string& b_key,
    const std::string& q_key,
    int16_t default_group,
    StaticArena& weight_arena,
    StaticArena& scratch_arena,
    PinnedStagingBuffer& h2d_stage,
    hipStream_t stream,
    QuantWeightView& out_view,
    std::string* err)
{
    if (!st.has(w_key) || !st.has(s_key)) {
        if (err) *err = "Missing linear weight/scale key: " + w_key;
        return false;
    }
    const auto& ew = st.at(w_key);
    if (ew.shape.size() != 2) {
        if (err) *err = "Invalid 2D weight shape for " + w_key;
        return false;
    }
    const int32_t N = static_cast<int32_t>(ew.shape[0]);
    const int32_t K = static_cast<int32_t>(ew.shape[1]);

    const size_t saved_scratch = scratch_arena.mark();
    auto* d_raw = static_cast<int8_t*>(scratch_arena.alloc(ew.nbytes(), 256));
    if (!d_raw) {
        if (err) *err = "Scratch StaticArena OOM staging raw weight: " + w_key;
        return false;
    }
    if (!h2d_stage.h2d(d_raw, ew.host_ptr, ew.nbytes(), stream)) {
        if (err) *err = "Pinned H2D failed for raw weight: " + w_key;
        return false;
    }

    const size_t tiled_bytes = kernels::tiled_weight_i8_bytes(N, K);
    auto* d_tiled = static_cast<int8_t*>(weight_arena.alloc(tiled_bytes, 256));
    if (!d_tiled) {
        if (err) *err = "Weight StaticArena OOM for tiled weight: " + w_key;
        return false;
    }
    kernels::launch_repack_weight_i8_tiled(d_raw, d_tiled, N, K, stream);
    if (hipStreamSynchronize(stream) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed repacking " + w_key;
        return false;
    }
    scratch_arena.reset(saved_scratch);

    void* d_scale = nullptr;
    if (!copy_entry_to_arena(st, s_key, weight_arena, h2d_stage, &d_scale, stream, err)) {
        return false;
    }

    void* d_bias = nullptr;
    if (!b_key.empty() && st.has(b_key)) {
        if (!copy_entry_to_arena(st, b_key, weight_arena, h2d_stage, &d_bias, stream, err)) {
            return false;
        }
    }

    const int16_t group = detect_convrot_group(st, q_key, default_group);
    out_view = QuantWeightView{
        d_tiled,
        static_cast<const float*>(d_scale),
        static_cast<const __hip_bfloat16*>(d_bias),
        N,
        K,
        group,
        true
    };
    return true;
}

} // namespace

H3AdaLNPacketLayout H3DiTBlock::compute_adaln_packet_layout(const H3Config& cfg) {
    H3AdaLNPacketLayout l{};
    const size_t n = static_cast<size_t>(cfg.adaln_out_features);
    const size_t k = static_cast<size_t>(cfg.adaln_in_dim);
    size_t off = 0;
    l.qdata_off   = off;
    l.qdata_bytes = n * k * sizeof(int8_t);
    off += align256(l.qdata_bytes);

    l.scale_off   = off;
    l.scale_bytes = n * sizeof(float);
    off += align256(l.scale_bytes);

    l.bias_off    = off;
    l.bias_bytes  = n * sizeof(__hip_bfloat16);
    off += align256(l.bias_bytes);

    l.total_bytes = off;
    return l;
}

bool H3DiTBlock::pack_adaln_host_packet(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    int layer_idx,
    void* dst_host_buf,
    std::string* err)
{
    if (cfg.adaln_is_pruned) {
        if (err) *err = "pack_adaln_host_packet requires unpruned adaln_proj.linear";
        return false;
    }
    const auto keys = block_keys(layer_idx);
    if (!st.has(keys.adaln_weight) || !st.has(keys.adaln_scale) || !st.has(keys.adaln_bias)) {
        if (err) *err = "Missing adaln_proj tensor keys for layer " + std::to_string(layer_idx);
        return false;
    }
    const auto layout = compute_adaln_packet_layout(cfg);
    const auto& ew = st.at(keys.adaln_weight);
    const auto& es = st.at(keys.adaln_scale);
    const auto& eb = st.at(keys.adaln_bias);
    if (ew.nbytes() != layout.qdata_bytes || es.nbytes() != layout.scale_bytes || eb.nbytes() != layout.bias_bytes) {
        if (err) *err = "AdaLN tensor byte size mismatch against H3Config";
        return false;
    }
    auto* dst = static_cast<uint8_t*>(dst_host_buf);
    std::memset(dst, 0, layout.total_bytes);
    std::memcpy(dst + layout.qdata_off, ew.host_ptr, layout.qdata_bytes);
    std::memcpy(dst + layout.scale_off, es.host_ptr, layout.scale_bytes);
    std::memcpy(dst + layout.bias_off,  eb.host_ptr, layout.bias_bytes);
    return true;
}

bool H3DiTBlock::load_weights(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    int layer_idx,
    StaticArena& weight_arena,
    StaticArena& scratch_arena,
    hipStream_t init_stream,
    std::string* err,
    bool alloc_adaln_slots,
    PinnedStagingBuffer* h2d_stage)
{
    if (cfg.adaln_is_pruned && alloc_adaln_slots) {
        if (err) *err = "Phase 0 H3DiTBlock requires unpruned AdaLN model";
        return false;
    }
    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer& stage = h2d_stage ? *h2d_stage : local_stage;
    if (!stage.init()) {
        if (err) *err = "hipHostMalloc failed for H3DiTBlock H2D staging";
        return false;
    }
    cfg_ = cfg;
    layer_idx_ = layer_idx;
    const int32_t denom = 6 * cfg.hidden_size;
    if (!cfg.adaln_is_pruned) {
        if (denom <= 0 || (cfg.adaln_out_features % denom) != 0) {
            if (err) *err = "Invalid adaln_out_features / hidden_size ratio";
            return false;
        }
        n_modalities_ = cfg.adaln_out_features / denom;
    } else {
        n_modalities_ = 3;
    }

    const auto keys = block_keys(layer_idx);

    void* p_norm1 = nullptr;
    void* p_norm2 = nullptr;
    void* p_qnorm = nullptr;
    void* p_knorm = nullptr;
    if (!copy_entry_to_arena(st, keys.norm1_weight,  weight_arena, stage, &p_norm1, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.norm2_weight,  weight_arena, stage, &p_norm2, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.q_norm_weight, weight_arena, stage, &p_qnorm, init_stream, err)) return false;
    if (!copy_entry_to_arena(st, keys.k_norm_weight, weight_arena, stage, &p_knorm, init_stream, err)) return false;
    norm1_w_  = static_cast<const __hip_bfloat16*>(p_norm1);
    norm2_w_  = static_cast<const __hip_bfloat16*>(p_norm2);
    q_norm_w_ = static_cast<const __hip_bfloat16*>(p_qnorm);
    k_norm_w_ = static_cast<const __hip_bfloat16*>(p_knorm);

    if (!load_tiled_i8_linear(st, keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, keys.qkv_quant, 256,
                              weight_arena, scratch_arena, stage, init_stream, qkv_w_, err)) return false;
    if (!load_tiled_i8_linear(st, keys.out_weight, keys.out_scale, keys.out_bias, keys.out_quant, 256,
                              weight_arena, scratch_arena, stage, init_stream, out_w_, err)) return false;
    if (!load_tiled_i8_linear(st, keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, keys.fc1_quant, 256,
                              weight_arena, scratch_arena, stage, init_stream, fc1_w_, err)) return false;
    if (!load_tiled_i8_linear(st, keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, keys.fc2_quant, 256,
                              weight_arena, scratch_arena, stage, init_stream, fc2_w_, err)) return false;

    if (alloc_adaln_slots) {
        // Dual-buffer row-major AdaLN slots (0 and 1) for high-BW GEMV + async H2D DMA
        adaln_layout_ = compute_adaln_packet_layout(cfg);
        const int16_t adaln_group = detect_convrot_group(st, keys.adaln_quant, 64);
        const auto& ew = st.at(keys.adaln_weight);
        const auto& es = st.at(keys.adaln_scale);
        const auto& eb = st.at(keys.adaln_bias);

        for (int slot = 0; slot < 2; ++slot) {
            auto* base = static_cast<uint8_t*>(weight_arena.alloc(adaln_layout_.total_bytes, 256));
            if (!base) {
                if (err) *err = "Weight StaticArena OOM allocating AdaLN dual-buffer slot";
                return false;
            }
            adaln_slot_base_[slot] = base;
            if (slot == 0) {
                if (!stage.h2d(base + adaln_layout_.qdata_off, ew.host_ptr, adaln_layout_.qdata_bytes, init_stream) ||
                    !stage.h2d(base + adaln_layout_.scale_off, es.host_ptr, adaln_layout_.scale_bytes, init_stream) ||
                    !stage.h2d(base + adaln_layout_.bias_off,  eb.host_ptr, adaln_layout_.bias_bytes,  init_stream)) {
                    if (err) *err = "Pinned H2D failed initializing AdaLN slot 0";
                    return false;
                }
            }
            adaln_slots_[slot] = QuantWeightView{
                reinterpret_cast<const int8_t*>(base + adaln_layout_.qdata_off),
                reinterpret_cast<const float*>(base + adaln_layout_.scale_off),
                reinterpret_cast<const __hip_bfloat16*>(base + adaln_layout_.bias_off),
                cfg.adaln_out_features,
                cfg.adaln_in_dim,
                adaln_group,
                false
            };
        }
    } else {
        adaln_layout_ = H3AdaLNPacketLayout{};
        adaln_slot_base_[0] = nullptr;
        adaln_slot_base_[1] = nullptr;
        adaln_slots_[0] = QuantWeightView{};
        adaln_slots_[1] = QuantWeightView{};
    }
    active_adaln_slot_ = 0;

    if (hipStreamSynchronize(init_stream) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of H3DiTBlock::load_weights";
        return false;
    }
    return true;
}

bool H3DiTBlock::allocate_workspace(
    StaticArena& act_arena,
    int32_t max_s,
    int32_t max_m,
    H3BlockWorkspace& ws,
    std::string* err,
    int32_t mlp_chunk_tokens,
    bool alloc_adaln_ws) const
{
    if (max_s <= 0 || (alloc_adaln_ws && max_m <= 0)) {
        if (err) *err = "Invalid max_s or max_m for allocate_workspace";
        return false;
    }
    const int32_t chunk_s = (mlp_chunk_tokens <= 0 || mlp_chunk_tokens >= max_s)
                                ? max_s
                                : mlp_chunk_tokens;
    ws = H3BlockWorkspace{};
    ws.max_s = max_s;
    ws.max_m = max_m;
    ws.mlp_chunk_tokens = chunk_s;

    const size_t hidden = static_cast<size_t>(cfg_.hidden_size);
    const size_t inner  = static_cast<size_t>(cfg_.num_heads) * static_cast<size_t>(cfg_.head_dim);
    const size_t ffn    = static_cast<size_t>(cfg_.ffn_size);
    const size_t mod_rows = static_cast<size_t>(std::max<int32_t>(max_m, 1)) * static_cast<size_t>(n_modalities_);

    uint8_t* mod_base = nullptr;
    if (alloc_adaln_ws) {
        ws.t_q_i8         = static_cast<int8_t*>(act_arena.alloc(static_cast<size_t>(max_m) * cfg_.adaln_in_dim, 256));
        ws.t_scale_f32    = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * sizeof(float), 256));
        ws.adaln_raw_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * cfg_.adaln_out_features * sizeof(__hip_bfloat16), 256));

        const size_t one_mod_bytes = align256(mod_rows * hidden * sizeof(__hip_bfloat16));
        mod_base = static_cast<uint8_t*>(act_arena.alloc(6 * one_mod_bytes, 256));
        if (mod_base) {
            ws.shift_msa = reinterpret_cast<__hip_bfloat16*>(mod_base + 0 * one_mod_bytes);
            ws.scale_msa = reinterpret_cast<__hip_bfloat16*>(mod_base + 1 * one_mod_bytes);
            ws.gate_msa  = reinterpret_cast<__hip_bfloat16*>(mod_base + 2 * one_mod_bytes);
            ws.shift_mlp = reinterpret_cast<__hip_bfloat16*>(mod_base + 3 * one_mod_bytes);
            ws.scale_mlp = reinterpret_cast<__hip_bfloat16*>(mod_base + 4 * one_mod_bytes);
            ws.gate_mlp  = reinterpret_cast<__hip_bfloat16*>(mod_base + 5 * one_mod_bytes);
        }
    }

    ws.act_scale_f32 = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_s) * sizeof(float), 256));

    // Shared large activation slab: [qkv_bf16 + max(attn_workspace, act_q_i8)] aliases [fc1_bf16 + act_q_i8] and [proj_out_bf16 + act_q_i8]
    const size_t act_q_bytes = align256(std::max(
        static_cast<size_t>(kernels::tiled_a_padded_rows(max_s)) * std::max(hidden, inner),
        static_cast<size_t>(kernels::tiled_a_padded_rows(chunk_s)) * ffn));
    const size_t qkv_bytes     = align256(static_cast<size_t>(max_s) * 3 * inner * sizeof(__hip_bfloat16));
    const size_t attn_ws_bytes = align256(kernels::attn_workspace_bytes(max_s, cfg_.num_heads, cfg_.head_dim, true));
    const size_t fc1_bytes     = align256(static_cast<size_t>(chunk_s) * 2 * ffn * sizeof(__hip_bfloat16));
    const size_t proj_bytes    = align256(static_cast<size_t>(max_s) * hidden * sizeof(__hip_bfloat16));
    const size_t slab0_bytes   = std::max({
        qkv_bytes + std::max(attn_ws_bytes, act_q_bytes),
        fc1_bytes + act_q_bytes,
        proj_bytes + act_q_bytes
    });

    auto* slab0 = static_cast<uint8_t*>(act_arena.alloc(slab0_bytes, 256));
    if (slab0) {
        ws.qkv_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0);
        ws.attn_workspace = slab0 + qkv_bytes;
        ws.proj_out_bf16  = reinterpret_cast<__hip_bfloat16*>(slab0);
        ws.fc1_bf16       = reinterpret_cast<__hip_bfloat16*>(slab0);
        ws.act_q_i8       = reinterpret_cast<int8_t*>(slab0 + slab0_bytes - act_q_bytes);
    }

    const size_t slab1_bytes = static_cast<size_t>(max_s) * std::max(inner, hidden) * sizeof(__hip_bfloat16);
    ws.attn_out_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(slab1_bytes, 256));
    ws.mlp_out_bf16  = ws.attn_out_bf16;

    if (alloc_adaln_ws && (!ws.t_q_i8 || !ws.t_scale_f32 || !ws.adaln_raw_bf16 || !mod_base)) {
        if (err) *err = "Activation StaticArena OOM in H3DiTBlock::allocate_workspace (adaln)";
        return false;
    }
    if (!ws.act_q_i8 || !ws.act_scale_f32 || !slab0 || !ws.attn_out_bf16) {
        if (err) *err = "Activation StaticArena OOM in H3DiTBlock::allocate_workspace";
        return false;
    }
    return true;
}

bool H3DiTBlock::prefetch_adaln_async(
    const void* pinned_host_packet,
    int slot_idx,
    hipStream_t dma_stream)
{
    const int slot = slot_idx & 1;
    if (!adaln_slot_base_[slot] || !pinned_host_packet) return false;
    return hipMemcpyAsync(
               adaln_slot_base_[slot],
               pinned_host_packet,
               adaln_layout_.total_bytes,
               hipMemcpyHostToDevice,
               dma_stream) == hipSuccess;
}

bool H3DiTBlock::forward_adaln(
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    const H3BlockWorkspace& ws,
    hipStream_t compute_stream) const
{
    if (M <= 0 || M > ws.max_m) {
        return false;
    }
    const int32_t hidden = cfg_.hidden_size;
    const auto& adaln_w  = adaln_slots_[active_adaln_slot_];

    // 1. Unpruned AdaLN projection: SiLU(t_emb) -> ConvRot(G=64) + Quant -> High-BW INT8 GEMV
    kernels::launch_convrot_quant_i8(
        t_emb_bf16, ws.t_q_i8, ws.t_scale_f32,
        M, cfg_.adaln_in_dim, adaln_w.convrot_group,
        /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);
    kernels::launch_gemm_i8_bf16(
        ws.t_q_i8, adaln_w, ws.t_scale_f32, ws.adaln_raw_bf16,
        M, /*a_tiled=*/false, compute_stream);

    // Split [M * n_mod, 6 * hidden] into 6 contiguous [M * n_mod, hidden] modulation tables
    // via pure BF16 compute kernel (zero SDMA contention with async H2D DMA stream)
    const int32_t mod_rows = M * n_modalities_;
    launch_split_adaln_6_bf16(
        ws.adaln_raw_bf16,
        ws.shift_msa, ws.scale_msa, ws.gate_msa,
        ws.shift_mlp, ws.scale_mlp, ws.gate_mlp,
        mod_rows, hidden, compute_stream);
    return true;
}

bool H3DiTBlock::forward_qkv_rope(
    const __hip_bfloat16* x_in_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    const float* cos_f32,
    const float* sin_f32,
    int32_t S,
    const H3BlockWorkspace& ws,
    hipStream_t compute_stream,
    int32_t q_row_start) const
{
    if (S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S || (q_row_start & 127) != 0) {
        return false;
    }
    const int32_t S_act    = S - q_row_start;
    const int32_t hidden   = cfg_.hidden_size;
    const int32_t H        = cfg_.num_heads;
    const int32_t D        = cfg_.head_dim;
    const int32_t inner    = H * D;
    const int32_t half_rot = cfg_.rot_dim / 2;

    const __hip_bfloat16* x_act = x_in_bf16 + static_cast<int64_t>(q_row_start) * hidden;
    __hip_bfloat16* qkv_act     = ws.qkv_bf16 + static_cast<int64_t>(q_row_start) * 3 * inner;
    const float* cos_act        = cos_f32 + static_cast<int64_t>(q_row_start) * half_rot;
    const float* sin_act        = sin_f32 + static_cast<int64_t>(q_row_start) * half_rot;

    // 2. Norm1 + Segmented AdaLN Modulation + ConvRot(G=256) + Rowwise INT8 Quant -> QKV GEMM
    kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
        x_act, norm1_w_, ws.shift_msa, ws.scale_msa,
        segments_dev, n_segments,
        ws.act_q_i8, ws.act_scale_f32,
        S_act, hidden, qkv_w_.convrot_group, cfg_.norm_eps,
        /*tiled_a=*/true, compute_stream, /*row_offset=*/q_row_start);
    kernels::launch_gemm_i8_bf16(
        ws.act_q_i8, qkv_w_, ws.act_scale_f32, qkv_act,
        S_act, /*a_tiled=*/true, compute_stream);

    // 3. Fused Per-Head QK RMSNorm + Partial Split-Half RoPE (in-place on packed QKV)
    kernels::launch_qk_rmsnorm_rope_split_half_inplace(
        qkv_act, q_norm_w_, k_norm_w_, cos_act, sin_act,
        S_act, H, D, cfg_.rot_dim, cfg_.qk_norm_eps, compute_stream);
    return true;
}

bool H3DiTBlock::forward_attn_mlp(
    __hip_bfloat16* x_inout_bf16,
    const ModSegment* segments_dev,
    int32_t n_segments,
    int32_t S,
    const H3BlockWorkspace& ws,
    bool use_spark,
    float spark_topk,
    hipStream_t compute_stream,
    int32_t q_row_start,
    int32_t spark_sink_kv0,
    int32_t spark_sink_kv1) const
{
    if (S <= 0 || S > ws.max_s || q_row_start < 0 || q_row_start >= S || (q_row_start & 127) != 0) {
        return false;
    }
    const int32_t S_act  = S - q_row_start;
    const int32_t hidden = cfg_.hidden_size;
    const int32_t H      = cfg_.num_heads;
    const int32_t D      = cfg_.head_dim;
    const int32_t inner  = H * D;
    const int32_t ffn    = cfg_.ffn_size;

    // 4. Native gfx1201 Wave32 WMMA Attention (Dense or Spark/Sol)
    const kernels::AttnQKVDesc qkv_desc{
        ws.qkv_bf16,
        ws.qkv_bf16 + inner,
        ws.qkv_bf16 + 2 * inner,
        3 * static_cast<int64_t>(inner)
    };
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (use_spark) {
        kernels::launch_attn_spark_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, H, D, attn_scale, spark_topk, spark_sink_kv0, spark_sink_kv1,
            /*include_tail=*/true, compute_stream, q_row_start);
    } else {
        kernels::launch_attn_dense_wmma(
            qkv_desc, ws.attn_out_bf16, ws.attn_workspace,
            S, H, D, attn_scale, compute_stream, q_row_start);
    }

    // 5. Out Projection + Segmented Gated Residual 1 (on [q_row_start, S))
    const __hip_bfloat16* attn_out_act = ws.attn_out_bf16 + static_cast<int64_t>(q_row_start) * inner;
    __hip_bfloat16* x_act = x_inout_bf16 + static_cast<int64_t>(q_row_start) * hidden;

    kernels::launch_convrot_quant_i8(
        attn_out_act, ws.act_q_i8, ws.act_scale_f32,
        S_act, inner, out_w_.convrot_group,
        /*apply_silu=*/false, /*tiled_a=*/true, compute_stream);
    kernels::launch_gemm_i8_bf16(
        ws.act_q_i8, out_w_, ws.act_scale_f32, ws.proj_out_bf16,
        S_act, /*a_tiled=*/true, compute_stream);
    kernels::launch_segmented_gated_residual_inplace(
        x_act, ws.proj_out_bf16, ws.gate_msa,
        segments_dev, n_segments, S_act, hidden, compute_stream, /*row_offset=*/q_row_start);

    // 6-7. Row-chunked MLP: Norm2 + Mod + ConvRot(G=256) + Quant -> FC1 -> SwiGLU + ConvRot -> FC2 -> Gated Residual 2
    const int32_t chunk_s = (ws.mlp_chunk_tokens <= 0 || ws.mlp_chunk_tokens >= S_act)
                                ? S_act
                                : ws.mlp_chunk_tokens;
    for (int32_t r0 = q_row_start; r0 < S; r0 += chunk_s) {
        const int32_t c_len = std::min(chunk_s, S - r0);
        __hip_bfloat16* x_chunk = x_inout_bf16 + static_cast<int64_t>(r0) * hidden;

        kernels::launch_fused_rmsnorm_mod_convrot_quant_i8(
            x_chunk, norm2_w_, ws.shift_mlp, ws.scale_mlp,
            segments_dev, n_segments,
            ws.act_q_i8, ws.act_scale_f32,
            c_len, hidden, fc1_w_.convrot_group, cfg_.norm_eps,
            /*tiled_a=*/true, compute_stream, /*row_offset=*/r0);
        kernels::launch_gemm_i8_bf16(
            ws.act_q_i8, fc1_w_, ws.act_scale_f32, ws.fc1_bf16,
            c_len, /*a_tiled=*/true, compute_stream);

        kernels::launch_fused_swiglu_convrot_quant_i8(
            ws.fc1_bf16, ws.act_q_i8, ws.act_scale_f32,
            c_len, ffn, fc2_w_.convrot_group,
            /*tiled_a=*/true, compute_stream);
        kernels::launch_gemm_i8_bf16(
            ws.act_q_i8, fc2_w_, ws.act_scale_f32, ws.mlp_out_bf16,
            c_len, /*a_tiled=*/true, compute_stream);
        kernels::launch_segmented_gated_residual_inplace(
            x_chunk, ws.mlp_out_bf16, ws.gate_mlp,
            segments_dev, n_segments, c_len, hidden, compute_stream, /*row_offset=*/r0);
    }

    return true;
}

bool H3DiTBlock::forward_body(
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
    int32_t spark_sink_kv1) const
{
    if (!forward_qkv_rope(x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32, S, ws, compute_stream, q_row_start)) {
        return false;
    }
    return forward_attn_mlp(
        x_inout_bf16, segments_dev, n_segments, S, ws, use_spark, spark_topk,
        compute_stream, q_row_start, spark_sink_kv0, spark_sink_kv1);
}

bool H3DiTBlock::forward(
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
    hipStream_t compute_stream) const
{
    if (!forward_adaln(t_emb_bf16, M, ws, compute_stream)) {
        return false;
    }
    return forward_body(
        x_inout_bf16, segments_dev, n_segments, cos_f32, sin_f32,
        S, ws, use_spark, spark_topk, compute_stream);
}

} // namespace r9700::models::h3
