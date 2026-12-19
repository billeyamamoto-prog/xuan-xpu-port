#include "codecs/qwen3vl/qwen3vl_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace r9700::codecs::qwen3vl {
#ifndef R9700_QWEN3VL_CPU_ONLY
namespace kernels_qwen3vl {
void launch_ab_requant_tensorwise_untiled(int8_t* q_i8, float* row_scales, float* scratch_max_f32, int32_t S, int32_t K, hipStream_t stream);
void launch_ab_convrot_bf16(const __hip_bfloat16* x_in, __hip_bfloat16* x_out, int32_t S, int32_t K, int32_t gs, hipStream_t stream);
void launch_ab_dequant_i8_to_bf16(const int8_t* w_i8, const float* w_scale, __hip_bfloat16* w_bf16, int32_t N, int32_t K, bool per_chan, hipStream_t stream);
void launch_ab_vis_varlen_attn_f32(const __hip_bfloat16* qkv_bf16, __hip_bfloat16* out_bf16, const int32_t* cu_seqlens_dev, int32_t num_seqs, int32_t max_seq_len, int32_t num_heads, int32_t head_dim, float scale, hipStream_t stream);
void launch_ab_gqa_causal_attn_f32(const __hip_bfloat16* q_bf16, const __hip_bfloat16* k_bf16, const __hip_bfloat16* v_bf16, __hip_bfloat16* out_bf16, int32_t S, int32_t num_heads, int32_t num_kv_heads, float scale, hipStream_t stream);
void launch_ab_layernorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b, __hip_bfloat16* out, int32_t N, int32_t D, float eps, hipStream_t stream);
void launch_ab_gelu_bf16(const __hip_bfloat16* x, __hip_bfloat16* out, int64_t n_elems, bool approx, hipStream_t stream);
void launch_ab_vis_qkv_rope_bf16(__hip_bfloat16* qkv_bf16, const float* cos_f32, const float* sin_f32, int32_t N, int32_t num_heads, int32_t head_dim, hipStream_t stream);
}
#endif
namespace {
inline size_t align_up_sz(size_t v, size_t a) { return (v == 0 || a <= 1) ? v : ((v + a - 1) / a) * a; }
inline size_t calc_tiled_i8_bytes(int32_t N, int32_t K, bool tiled) {
    return (N <= 0 || K <= 0) ? 0 : (tiled ? align_up_sz(N, 128) * align_up_sz(K, 64) : static_cast<size_t>(N) * K);
}
inline bool is_forbidden_quant(const Qwen3VLQuantSpec& q) {
    if (!validate_lossless_quant_tag(q.format, nullptr)) return true;
    return (q.format != "int8_tensorwise" || !q.convrot || (q.convrot_groupsize != 64 && q.convrot_groupsize != 256));
}
#ifndef R9700_QWEN3VL_CPU_ONLY
inline bool hip_ok(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) return true;
    if (err) *err = std::string(what) + ": " + hipGetErrorString(st);
    return false;
}
#endif
} // namespace

bool Qwen3VLEncoder::open_and_probe(
    const std::string& safetensors_path, const Qwen3VLEncoderLimits& limits, std::string* err) {
    probed_ = false; limits_ = limits;
    if (std::getenv("H3_AB_BF16_GEMM") != nullptr) limits_.tile_int8_weights = false;
    if (!st_.open(safetensors_path, err) || !probe_and_validate_qwen3vl(st_, cfg_, err)) return false;
    if (is_forbidden_quant(cfg_.quant)) { if (err) *err = "INT4 / non-int8_tensorwise ConvRot forbidden"; return false; }
    if (!plan_stage_a_ledger(st_, cfg_, limits_, ledger_, err)) return false;
    h_vis_pos_embed_bf16_ = static_cast<const uint16_t*>(st_.at(global_keys().visual_pos_embed_weight).host_ptr);
    return (probed_ = true);
}

bool Qwen3VLEncoder::plan_stage_a_ledger(
    const SafetensorsMmap& st, const Qwen3VLConfig& cfg, const Qwen3VLEncoderLimits& limits,
    Qwen3VLStageALedger& out_ledger, std::string* err) {
    out_ledger = Qwen3VLStageALedger{};
    if (is_forbidden_quant(cfg.quant)) { if (err) *err = "Rejected forbidden quant format: " + cfg.quant.format; return false; }
    if (limits.max_seq_len <= 0 || limits.max_vision_patches <= 0 || (limits.max_vision_patches % 4) != 0) {
        if (err) *err = "Invalid Qwen3VLEncoderLimits"; return false;
    }
    const auto gk = global_keys();
    if (!st.has(gk.embed_tokens_weight)) { if (err) *err = "Missing embed_tokens.weight"; return false; }
    for (const auto& k : st.keys()) out_ledger.safetensors_raw_bytes += st.at(k).nbytes();
    out_ledger.embed_tokens_bytes = align_up_sz(st.at(gk.embed_tokens_weight).nbytes(), 256);
    int32_t bound_cnt = 1;

    auto add_vis = [&](const std::string& key) { out_ledger.vision_weight_bytes += align_up_sz(st.at(key).nbytes(), 256); ++bound_cnt; };
    add_vis(gk.visual_patch_embed_proj_weight); add_vis(gk.visual_patch_embed_proj_bias); add_vis(gk.visual_pos_embed_weight);
    auto add_merger = [&](const Qwen3VLMergerKeySet& mk) {
        for (const auto* k : {&mk.norm_weight, &mk.norm_bias, &mk.linear_fc1_weight, &mk.linear_fc1_bias, &mk.linear_fc2_weight, &mk.linear_fc2_bias}) add_vis(*k);
    };
    add_merger(gk.visual_merger);
    for (int32_t b = 0; b < cfg.vision.depth; ++b) {
        const auto vk = vision_block_keys(b);
        for (const auto* k : {&vk.norm1_weight, &vk.norm1_bias, &vk.norm2_weight, &vk.norm2_bias, &vk.attn_qkv_weight, &vk.attn_qkv_bias,
                              &vk.attn_proj_weight, &vk.attn_proj_bias, &vk.mlp_fc1_weight, &vk.mlp_fc1_bias, &vk.mlp_fc2_weight, &vk.mlp_fc2_bias}) add_vis(*k);
    }
    for (int32_t m = 0; m < cfg.vision.num_deepstack_mergers; ++m) add_merger(deepstack_merger_keys(m));

    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i);
        for (const auto* nk : {&lk.input_layernorm_weight, &lk.post_attention_layernorm_weight, &lk.q_norm_weight, &lk.k_norm_weight}) {
            out_ledger.lm_scale_and_norm_bytes += align_up_sz(st.at(*nk).nbytes(), 256); ++bound_cnt;
        }
        for (const auto* ql : {&lk.q_proj, &lk.k_proj, &lk.v_proj, &lk.o_proj, &lk.gate_proj, &lk.up_proj, &lk.down_proj}) {
            const auto& we = st.at(ql->weight);
            if (st.read_utf8_tensor(ql->comfy_quant).find("int4") != std::string::npos || we.dtype != DType::I8) {
                if (err) *err = "INT4 or non-I8 tensor rejected in ledger: " + ql->weight;
                return false;
            }
            out_ledger.lm_int8_weight_bytes += align_up_sz(calc_tiled_i8_bytes(we.shape[0], we.shape[1], limits.tile_int8_weights), 256);
            out_ledger.repack_staging_bytes = std::max(out_ledger.repack_staging_bytes, align_up_sz(we.nbytes(), 256));
            out_ledger.lm_scale_and_norm_bytes += align_up_sz(st.at(ql->weight_scale).nbytes(), 256);
            bound_cnt += 3;
        }
    }
    out_ledger.bound_tensor_count = bound_cnt;
    out_ledger.total_weight_bytes = out_ledger.embed_tokens_bytes + out_ledger.lm_int8_weight_bytes +
                                    out_ledger.lm_scale_and_norm_bytes + out_ledger.vision_weight_bytes;

    const size_t S = static_cast<size_t>(limits.max_seq_len), M_pad = align_up_sz(S, 128);
    const size_t max_k = static_cast<size_t>(std::max({cfg.hidden_size, cfg.q_dim, cfg.intermediate_size}));
    const size_t P = static_cast<size_t>(limits.max_vision_patches);
    const size_t ms = static_cast<size_t>(std::max(1, cfg.vision.spatial_merge_size)), P_merged = P / (ms * ms);
    const size_t patch_dim = static_cast<size_t>(cfg.vision.in_channels * cfg.vision.temporal_patch_size * cfg.vision.patch_size * cfg.vision.patch_size);
    const size_t vis_vh = static_cast<size_t>(cfg.vision.hidden_size), vis_vi = static_cast<size_t>(cfg.vision.intermediate_size);
    const size_t vis_md = static_cast<size_t>(cfg.vision.merge_hidden_size), vis_oh = static_cast<size_t>(cfg.vision.out_hidden_size);
    const size_t max_vis_w_elems = std::max({vis_vh * patch_dim, 3 * vis_vh * vis_vh, vis_vi * vis_vh, vis_md * vis_md, vis_oh * vis_md});
    const size_t max_vis_b_elems = std::max({3 * vis_vh, vis_vi, vis_md, vis_oh});
    auto sum256 = [](std::initializer_list<size_t> xs) { size_t s = 0; for (size_t x : xs) s += align_up_sz(x, 256); return s; };

    out_ledger.lm_activation_bytes = std::max(out_ledger.repack_staging_bytes, sum256({
        S * cfg.hidden_size * 4, S * cfg.hidden_size * 2, M_pad * max_k, M_pad * 4,
        S * cfg.q_dim * 2, S * cfg.kv_dim * 2, S * cfg.kv_dim * 2, S * cfg.q_dim * 2, S * cfg.hidden_size * 2,
        S * cfg.intermediate_size * 2, S * cfg.intermediate_size * 2, S * cfg.intermediate_size * 2,
        S * 4, S * 4, 3 * S * 8, S * (cfg.head_dim / 2) * 4, S * (cfg.head_dim / 2) * 4}));
    out_ledger.lm_attn_workspace_bytes = align_up_sz(S * static_cast<size_t>(cfg.num_heads) * 8, 256);
    out_ledger.vision_activation_bytes = sum256({
        max_vis_w_elems * 4,
        max_vis_b_elems * 4,
        P * patch_dim * 4,
        P * vis_vh * 4,
        std::max(P * vis_vh, P_merged * vis_md) * 4,
        std::max(P * 3 * vis_vh, P_merged * vis_oh) * 4,
        std::max({P * vis_vi, P_merged * vis_md, (P * 3 * vis_vh + 1) / 2}) * 4,
        P * vis_vh * 2,
        P_merged * vis_oh * 4,
        P * static_cast<size_t>(cfg.vision.head_dim / 2) * 4,
        P * static_cast<size_t>(cfg.vision.head_dim / 2) * 4,
        (S + 1) * 4})
        + static_cast<size_t>(cfg.vision.num_deepstack_mergers) * align_up_sz(P_merged * vis_oh * 4, 256);
    out_ledger.blas_workspace_bytes = align_up_sz(limits.blas_workspace_bytes, 256);

    size_t cursor = 0;
    for (size_t r : {out_ledger.embed_tokens_bytes, out_ledger.lm_int8_weight_bytes, out_ledger.lm_scale_and_norm_bytes,
                     out_ledger.vision_weight_bytes, out_ledger.lm_activation_bytes, out_ledger.lm_attn_workspace_bytes,
                     out_ledger.vision_activation_bytes, out_ledger.blas_workspace_bytes}) {
        if (r == 0) continue;
        cursor = align_up_sz(cursor, 256);
        out_ledger.sub_ranges.push_back(VmmSubRange{cursor, r});
        cursor += r;
    }
    out_ledger.total_requested_bytes = cursor;
    out_ledger.total_mapped_bytes = align_up_sz(cursor, VmmPool::kDefaultGranularity);
    out_ledger.within_budget = (out_ledger.total_mapped_bytes > 0 && out_ledger.total_mapped_bytes < out_ledger.budget_limit_bytes &&
                                (out_ledger.total_mapped_bytes % VmmPool::kDefaultGranularity) == 0);
    if (!out_ledger.within_budget && err) *err = "Stage A VRAM exceeds 29.0 GiB ceiling";
    return out_ledger.within_budget;
}

void Qwen3VLEncoder::release_stage_a(VmmPool& pool) {
#ifndef R9700_QWEN3VL_CPU_ONLY
    blas_.release();
    pool.release_stage();
#else
    (void)pool;
#endif
    d_embed_tokens_ = d_vis_patch_w_ = d_vis_patch_b_ = d_vis_pos_w_ = nullptr;
    d_vis_merger_ = {}; d_deepstack_mergers_.clear(); d_vis_blocks_.clear(); d_lm_layers_.clear(); d_deepstack_feats_.clear();
    d_hidden_f32_ = nullptr;
    d_norm_buf_ = d_q_ = d_k_ = d_v_ = d_attn_out_ = d_proj_out_ = d_mlp_gate_ = d_mlp_up_ = d_mlp_act_ = nullptr;
    d_quant_a_ = nullptr; d_quant_scale_ = d_rope_cos_ = d_rope_sin_ = d_vis_cos_ = d_vis_sin_ = nullptr;
    d_token_ids_ = d_vis_positions_ = d_vis_cu_seqlens_ = nullptr; d_pos_ids_3xs_ = nullptr; d_attn_workspace_ = nullptr;
    d_vis_w_f32_ = d_vis_b_f32_ = d_vis_in_f32_ = d_vis_x_f32_ = d_vis_norm_f32_ = d_vis_qkv_f32_ = d_vis_mlp_mid_f32_ = d_vis_merged_ = nullptr;
    d_vis_qkv_bf16_ = d_vis_attn_out_ = nullptr;
    stage_loaded_ = false;
}

bool Qwen3VLEncoder::load_stage_a(VmmPool& pool, hipStream_t stream, std::string* err) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    if (err) *err = "load_stage_a unavailable in R9700_QWEN3VL_CPU_ONLY build";
    return false;
#else
    if (!probed_) { if (err) *err = "open_and_probe must succeed before load_stage_a"; return false; }
    release_stage_a(pool);
    if (!pool.allocate_stage(ledger_.total_requested_bytes, err)) return false;
    auto sub_raw = [&](size_t nb) -> void* { return pool.sub_alloc(align_up_sz(nb, 256), 256); };
    constexpr size_t kH2DChunk = 32ULL << 20;
    void* h2d_pinned = nullptr;
    if (hipHostMalloc(&h2d_pinned, kH2DChunk, hipHostMallocDefault) != hipSuccess || !h2d_pinned) {
        if (err) *err = "hipHostMalloc 32MiB H2D staging failed";
        return false;
    }
    struct H2DPinnedGuard { void* p; ~H2DPinnedGuard() { if (p) (void)hipHostFree(p); } } h2d_guard{h2d_pinned};
    auto h2d_copy = [&](void* dst, const void* src, size_t nb) -> bool {
        const auto* s = static_cast<const uint8_t*>(src);
        auto* d = static_cast<uint8_t*>(dst);
        for (size_t off = 0; off < nb; off += kH2DChunk) {
            const size_t n = std::min(kH2DChunk, nb - off);
            std::memcpy(h2d_pinned, s + off, n);
            if (!hip_ok(hipMemcpyAsync(d + off, h2d_pinned, n, hipMemcpyHostToDevice, stream), "h2d_pinned", err)) return false;
            if (!hip_ok(hipStreamSynchronize(stream), "h2d_pinned sync", err)) return false;
        }
        return true;
    };
    auto up_raw = [&](const std::string& k) -> const void* {
        const auto& e = st_.at(k); void* d = sub_raw(e.nbytes());
        return (d && h2d_copy(d, e.host_ptr, e.nbytes())) ? d : nullptr;
    };
    auto up_bf16 = [&](const std::string& k) { return static_cast<const __hip_bfloat16*>(up_raw(k)); };
    auto up_f32 = [&](const std::string& k) { return static_cast<const float*>(up_raw(k)); };
    const auto gk = global_keys();
    if (!(d_embed_tokens_ = up_bf16(gk.embed_tokens_weight))) return false;
    d_lm_layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    struct PendingRepack { std::string w_key; int8_t* d_dst; int32_t N; int32_t K; };
    std::vector<PendingRepack> repacks;
    repacks.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 7);
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i); auto& ly = d_lm_layers_[i];
        auto alloc_qw = [&](const Qwen3VLQuantLinearKeys& ql, QuantWeightView& qv) {
            const auto& we = st_.at(ql.weight);
            qv.N = static_cast<int32_t>(we.shape[0]); qv.K = static_cast<int32_t>(we.shape[1]);
            qv.convrot_group = static_cast<int16_t>(cfg_.quant.convrot_groupsize); qv.weight_tiled = limits_.tile_int8_weights;
            qv.qdata = static_cast<int8_t*>(sub_raw(calc_tiled_i8_bytes(qv.N, qv.K, qv.weight_tiled)));
            repacks.push_back({ql.weight, const_cast<int8_t*>(qv.qdata), qv.N, qv.K});
        };
        alloc_qw(lk.q_proj, ly.q_proj); alloc_qw(lk.k_proj, ly.k_proj); alloc_qw(lk.v_proj, ly.v_proj);
        alloc_qw(lk.o_proj, ly.o_proj); alloc_qw(lk.gate_proj, ly.gate_proj); alloc_qw(lk.up_proj, ly.up_proj); alloc_qw(lk.down_proj, ly.down_proj);
    }
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto lk = lm_layer_keys(i); auto& ly = d_lm_layers_[i];
        ly.input_layernorm_w = up_bf16(lk.input_layernorm_weight); ly.post_attention_layernorm_w = up_bf16(lk.post_attention_layernorm_weight);
        ly.q_norm_w = up_bf16(lk.q_norm_weight); ly.k_norm_w = up_bf16(lk.k_norm_weight);
        ly.q_proj.scale = up_f32(lk.q_proj.weight_scale); ly.k_proj.scale = up_f32(lk.k_proj.weight_scale); ly.v_proj.scale = up_f32(lk.v_proj.weight_scale);
        ly.o_proj.scale = up_f32(lk.o_proj.weight_scale); ly.gate_proj.scale = up_f32(lk.gate_proj.weight_scale); ly.up_proj.scale = up_f32(lk.up_proj.weight_scale); ly.down_proj.scale = up_f32(lk.down_proj.weight_scale);
    }
    d_vis_patch_w_ = up_bf16(gk.visual_patch_embed_proj_weight); d_vis_patch_b_ = up_bf16(gk.visual_patch_embed_proj_bias); d_vis_pos_w_ = up_bf16(gk.visual_pos_embed_weight);
    auto load_merger = [&](const Qwen3VLMergerKeySet& mk, Qwen3VLMergerDeviceViews& mv) {
        mv.norm_w = up_bf16(mk.norm_weight); mv.norm_b = up_bf16(mk.norm_bias); mv.fc1_w = up_bf16(mk.linear_fc1_weight);
        mv.fc1_b = up_bf16(mk.linear_fc1_bias); mv.fc2_w = up_bf16(mk.linear_fc2_weight); mv.fc2_b = up_bf16(mk.linear_fc2_bias);
    };
    load_merger(gk.visual_merger, d_vis_merger_);
    d_vis_blocks_.resize(static_cast<size_t>(cfg_.vision.depth));
    for (int32_t b = 0; b < cfg_.vision.depth; ++b) {
        const auto vk = vision_block_keys(b); auto& vb = d_vis_blocks_[b];
        vb.norm1_w = up_bf16(vk.norm1_weight); vb.norm1_b = up_bf16(vk.norm1_bias); vb.norm2_w = up_bf16(vk.norm2_weight); vb.norm2_b = up_bf16(vk.norm2_bias);
        vb.attn_qkv_w = up_bf16(vk.attn_qkv_weight); vb.attn_qkv_b = up_bf16(vk.attn_qkv_bias); vb.attn_proj_w = up_bf16(vk.attn_proj_weight); vb.attn_proj_b = up_bf16(vk.attn_proj_bias);
        vb.mlp_fc1_w = up_bf16(vk.mlp_fc1_weight); vb.mlp_fc1_b = up_bf16(vk.mlp_fc1_bias); vb.mlp_fc2_w = up_bf16(vk.mlp_fc2_weight); vb.mlp_fc2_b = up_bf16(vk.mlp_fc2_bias);
    }
    d_deepstack_mergers_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
    for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) load_merger(deepstack_merger_keys(m), d_deepstack_mergers_[m]);

    const size_t S = static_cast<size_t>(limits_.max_seq_len), M_pad = align_up_sz(S, 128);
    const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.q_dim, cfg_.intermediate_size}));
    const size_t P = static_cast<size_t>(limits_.max_vision_patches);
    const size_t ms = static_cast<size_t>(std::max(1, cfg_.vision.spatial_merge_size)), P_merged = P / (ms * ms);
    const size_t patch_dim = static_cast<size_t>(cfg_.vision.in_channels * cfg_.vision.temporal_patch_size * cfg_.vision.patch_size * cfg_.vision.patch_size);
    const size_t vis_vh = static_cast<size_t>(cfg_.vision.hidden_size), vis_vi = static_cast<size_t>(cfg_.vision.intermediate_size);
    const size_t vis_md = static_cast<size_t>(cfg_.vision.merge_hidden_size), vis_oh = static_cast<size_t>(cfg_.vision.out_hidden_size);
    const size_t max_vis_w_elems = std::max({vis_vh * patch_dim, 3 * vis_vh * vis_vh, vis_vi * vis_vh, vis_md * vis_md, vis_oh * vis_md});
    const size_t max_vis_b_elems = std::max({3 * vis_vh, vis_vi, vis_md, vis_oh});

    uint8_t* act_base = static_cast<uint8_t*>(sub_raw(ledger_.lm_activation_bytes));
    size_t ac = 0;
    auto bump = [&](size_t nb) -> void* { ac = align_up_sz(ac, 256); void* p = act_base + ac; ac += nb; return p; };
    d_hidden_f32_ = static_cast<float*>(bump(S * cfg_.hidden_size * 4)); d_norm_buf_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
    d_quant_a_ = static_cast<int8_t*>(bump(M_pad * max_k)); d_quant_scale_ = static_cast<float*>(bump(M_pad * 4));
    d_q_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_k_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2)); d_v_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.kv_dim * 2));
    d_attn_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.q_dim * 2)); d_proj_out_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.hidden_size * 2));
    d_mlp_gate_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.intermediate_size * 2)); d_mlp_up_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.intermediate_size * 2)); d_mlp_act_ = static_cast<__hip_bfloat16*>(bump(S * cfg_.intermediate_size * 2));
    d_token_ids_ = static_cast<int32_t*>(bump(S * 4)); d_vis_positions_ = static_cast<int32_t*>(bump(S * 4)); d_pos_ids_3xs_ = static_cast<int64_t*>(bump(3 * S * 8));
    d_rope_cos_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4)); d_rope_sin_ = static_cast<float*>(bump(S * (cfg_.head_dim / 2) * 4));

    d_attn_workspace_ = sub_raw(ledger_.lm_attn_workspace_bytes);
    d_vis_w_f32_ = static_cast<float*>(sub_raw(max_vis_w_elems * 4));
    d_vis_b_f32_ = static_cast<float*>(sub_raw(max_vis_b_elems * 4));
    d_vis_in_f32_ = static_cast<float*>(sub_raw(P * patch_dim * 4));
    d_vis_x_f32_ = static_cast<float*>(sub_raw(P * vis_vh * 4));
    d_vis_norm_f32_ = static_cast<float*>(sub_raw(std::max(P * vis_vh, P_merged * vis_md) * 4));
    d_vis_qkv_f32_ = static_cast<float*>(sub_raw(std::max(P * 3 * vis_vh, P_merged * vis_oh) * 4));
    d_vis_mlp_mid_f32_ = static_cast<float*>(sub_raw(std::max({P * vis_vi, P_merged * vis_md, (P * 3 * vis_vh + 1) / 2}) * 4));
    d_vis_qkv_bf16_ = reinterpret_cast<__hip_bfloat16*>(d_vis_mlp_mid_f32_);
    d_vis_attn_out_ = static_cast<__hip_bfloat16*>(sub_raw(P * vis_vh * 2));
    d_vis_merged_ = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
    d_vis_cos_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
    d_vis_sin_ = static_cast<float*>(sub_raw(P * static_cast<size_t>(cfg_.vision.head_dim / 2) * 4));
    d_vis_cu_seqlens_ = static_cast<int32_t*>(sub_raw((S + 1) * 4));
    d_deepstack_feats_.resize(static_cast<size_t>(cfg_.vision.num_deepstack_mergers));
    for (int32_t m = 0; m < cfg_.vision.num_deepstack_mergers; ++m) d_deepstack_feats_[m] = static_cast<float*>(sub_raw(P_merged * vis_oh * 4));
    if (!blas_.init(ledger_.blas_workspace_bytes, ledger_.blas_workspace_bytes ? sub_raw(ledger_.blas_workspace_bytes) : nullptr, err)) return false;

    int8_t* stage_buf = reinterpret_cast<int8_t*>(act_base);
    for (const auto& rp : repacks) {
        const auto& we = st_.at(rp.w_key);
        if (limits_.tile_int8_weights) {
            if (!h2d_copy(stage_buf, we.host_ptr, we.nbytes())) return false;
            kernels::launch_repack_weight_i8_tiled(stage_buf, rp.d_dst, rp.N, rp.K, stream);
        } else if (!h2d_copy(rp.d_dst, we.host_ptr, we.nbytes())) return false;
    }
    if (!hip_ok(hipStreamSynchronize(stream), "load_stage_a sync", err)) return false;
    return (stage_loaded_ = true);
#endif
}

bool Qwen3VLEncoder::run_vision_tower_gpu(
    const std::vector<H3VisionSpanInfo>& spans, int32_t& out_total_merged_tokens, hipStream_t stream, std::string* err) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    if (err) *err = "run_vision_tower_gpu unavailable in R9700_QWEN3VL_CPU_ONLY build";
    return false;
#else
    out_total_merged_tokens = 0;
    if (spans.empty()) return true;
    const int32_t vh = cfg_.vision.hidden_size, vi = cfg_.vision.intermediate_size, md = cfg_.vision.merge_hidden_size, oh = cfg_.vision.out_hidden_size;
    const int32_t patch_dim = cfg_.vision.in_channels * cfg_.vision.temporal_patch_size * cfg_.vision.patch_size * cfg_.vision.patch_size;
    std::vector<std::array<int32_t, 3>> grids;
    std::vector<int32_t> cu_seqlens = {0};
    int32_t total_patches = 0, max_vis_seq = 0;
    for (const auto& sp : spans) {
        const auto& pd = sp.patch_data; const int32_t flen = pd.grid_h * pd.grid_w;
        grids.push_back({pd.grid_t, pd.grid_h, pd.grid_w}); max_vis_seq = std::max(max_vis_seq, flen);
        for (int32_t t = 0; t < pd.grid_t; ++t) cu_seqlens.push_back(cu_seqlens.back() + flen);
        total_patches += pd.grid_t * flen;
    }
    if (total_patches <= 0 || total_patches > limits_.max_vision_patches) { if (err) *err = "Vision patches exceed Stage A limit"; return false; }
    std::vector<float> h_patches, h_pos_f32, h_cos, h_sin;
    h_patches.reserve(static_cast<size_t>(total_patches) * patch_dim);
    for (const auto& sp : spans) h_patches.insert(h_patches.end(), sp.patch_data.flatten_patches.begin(), sp.patch_data.flatten_patches.end());
    cpu_ref::vision_interpolate_pos_embed_f32(h_vis_pos_embed_bf16_, cfg_.vision.num_position_embeddings, vh, cfg_.vision.spatial_merge_size, grids, h_pos_f32);
    cpu_ref::vision_rotary_cos_sin_f32(cfg_.vision.head_dim, cfg_.vision.spatial_merge_size, cfg_.vision.rope_theta, grids, h_cos, h_sin);
    if (!hip_ok(hipMemcpyAsync(d_vis_in_f32_, h_patches.data(), h_patches.size() * 4, hipMemcpyHostToDevice, stream), "vis_patch", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_norm_f32_, h_pos_f32.data(), h_pos_f32.size() * 4, hipMemcpyHostToDevice, stream), "vis_pos", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_cos_, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice, stream), "vis_cos", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_sin_, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice, stream), "vis_sin", err) ||
        !hip_ok(hipMemcpyAsync(d_vis_cu_seqlens_, cu_seqlens.data(), cu_seqlens.size() * 4, hipMemcpyHostToDevice, stream), "vis_cu", err) ||
        !hip_ok(hipStreamSynchronize(stream), "vis_h2d_sync", err)) return false;

    const bool ab_bf16_vis = (std::getenv("H3_AB_BF16_VIS") != nullptr);
    const bool ab_f32_vis_attn = (std::getenv("H3_AB_FP32_ATTN") != nullptr);
    __hip_bfloat16* ab_vis_x_bf = nullptr;
    __hip_bfloat16* ab_vis_o_bf = nullptr;
    struct AbVisGuard {
        __hip_bfloat16*& x; __hip_bfloat16*& o;
        ~AbVisGuard() { if (x) (void)hipFree(x); if (o) (void)hipFree(o); }
    } ab_vis_guard{ab_vis_x_bf, ab_vis_o_bf};
    if (ab_bf16_vis) {
        const size_t max_io = static_cast<size_t>(total_patches) * static_cast<size_t>(std::max({patch_dim, 3 * vh, vi, md, oh}));
        if (!hip_ok(hipMalloc(&ab_vis_x_bf, max_io * 2), "ab_vis_x", err) ||
            !hip_ok(hipMalloc(&ab_vis_o_bf, max_io * 2), "ab_vis_o", err)) return false;
    }
    auto round_vis_bf16 = [&](float* buf, int64_t n_el) {
        if (!ab_bf16_vis) return;
        kernels_qwen3vl::launch_f32_to_bf16(buf, ab_vis_x_bf, n_el, stream);
        kernels_qwen3vl::launch_bf16_to_f32(ab_vis_x_bf, buf, n_el, stream);
    };
    auto linear_f32_from_bf16_wb = [&](const float* x_f32, const __hip_bfloat16* w_bf16, const __hip_bfloat16* b_bf16,
                                       float* out_f32, int32_t M, int32_t N, int32_t K) -> bool {
        if (ab_bf16_vis) {
            kernels_qwen3vl::launch_f32_to_bf16(x_f32, ab_vis_x_bf, static_cast<int64_t>(M) * K, stream);
            if (!blas_.linear_bf16(ab_vis_x_bf, w_bf16, b_bf16, ab_vis_o_bf, M, N, K, stream, err)) return false;
            kernels_qwen3vl::launch_bf16_to_f32(ab_vis_o_bf, out_f32, static_cast<int64_t>(M) * N, stream);
            return true;
        }
        kernels_qwen3vl::launch_bf16_to_f32(w_bf16, d_vis_w_f32_, static_cast<int64_t>(N) * K, stream);
        if (b_bf16) {
            kernels_qwen3vl::launch_bf16_to_f32(b_bf16, d_vis_b_f32_, static_cast<int64_t>(N), stream);
        }
        return blas_.linear_f32(x_f32, d_vis_w_f32_, b_bf16 ? d_vis_b_f32_ : nullptr, out_f32, M, N, K, stream, err);
    };

    round_vis_bf16(d_vis_norm_f32_, static_cast<int64_t>(total_patches) * vh);
    if (!linear_f32_from_bf16_wb(d_vis_in_f32_, d_vis_patch_w_, d_vis_patch_b_, d_vis_x_f32_, total_patches, vh, patch_dim)) return false;
    kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_norm_f32_, total_patches, vh, stream);
    round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);

    const int32_t num_seqs = static_cast<int32_t>(cu_seqlens.size()) - 1, n_merged = total_patches / (md / vh);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.vision.head_dim));
    auto vis_ln = [&](const float* x_in, const __hip_bfloat16* nw, const __hip_bfloat16* nb, float* y_out, int32_t nrows, int32_t ndim) {
        kernels_qwen3vl::launch_layernorm_f32(x_in, nw, nb, y_out, nrows, ndim, cfg_.vision.norm_eps, stream);
        round_vis_bf16(y_out, static_cast<int64_t>(nrows) * ndim);
    };
    auto run_merger_gpu = [&](const Qwen3VLMergerDeviceViews& mv, int32_t norm_rows, int32_t norm_dim, float* dst_f32) -> bool {
        vis_ln(d_vis_x_f32_, mv.norm_w, mv.norm_b, d_vis_norm_f32_, norm_rows, norm_dim);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, mv.fc1_w, mv.fc1_b, d_vis_mlp_mid_f32_, n_merged, md, md)) return false;
        kernels_qwen3vl::launch_gelu_f32(d_vis_mlp_mid_f32_, d_vis_mlp_mid_f32_, static_cast<int64_t>(n_merged) * md, false, stream);
        round_vis_bf16(d_vis_mlp_mid_f32_, static_cast<int64_t>(n_merged) * md);
        if (!linear_f32_from_bf16_wb(d_vis_mlp_mid_f32_, mv.fc2_w, mv.fc2_b, dst_f32, n_merged, oh, md)) return false;
        return true;
    };
    for (int32_t b = 0; b < cfg_.vision.depth; ++b) {
        const auto& vb = d_vis_blocks_[b];
        vis_ln(d_vis_x_f32_, vb.norm1_w, vb.norm1_b, d_vis_norm_f32_, total_patches, vh);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.attn_qkv_w, vb.attn_qkv_b, d_vis_qkv_f32_, total_patches, 3 * vh, vh)) return false;
        if (ab_f32_vis_attn) {
            kernels_qwen3vl::launch_vis_qkv_rope_f32_to_bf16(d_vis_qkv_f32_, d_vis_cos_, d_vis_sin_, d_vis_qkv_bf16_, total_patches, cfg_.vision.num_heads, cfg_.vision.head_dim, stream);
            kernels_qwen3vl::launch_ab_vis_varlen_attn_f32(d_vis_qkv_bf16_, d_vis_attn_out_, d_vis_cu_seqlens_, num_seqs, max_vis_seq, cfg_.vision.num_heads, cfg_.vision.head_dim, attn_scale, stream);
            kernels_qwen3vl::launch_bf16_to_f32(d_vis_attn_out_, d_vis_norm_f32_, static_cast<int64_t>(total_patches) * vh, stream);
        } else {
            kernels_qwen3vl::launch_vis_qkv_rope_f32_to_f16(d_vis_qkv_f32_, d_vis_cos_, d_vis_sin_, d_vis_qkv_bf16_, total_patches, cfg_.vision.num_heads, cfg_.vision.head_dim, stream);
            kernels_qwen3vl::launch_vis_varlen_attn_wmma_f16_to_f32(d_vis_qkv_bf16_, d_vis_norm_f32_, d_vis_cu_seqlens_, num_seqs, max_vis_seq, cfg_.vision.num_heads, cfg_.vision.head_dim, attn_scale, stream);
        }
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.attn_proj_w, vb.attn_proj_b, d_vis_qkv_f32_, total_patches, vh, vh)) return false;
        kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_qkv_f32_, total_patches, vh, stream);
        round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);
        vis_ln(d_vis_x_f32_, vb.norm2_w, vb.norm2_b, d_vis_norm_f32_, total_patches, vh);
        if (!linear_f32_from_bf16_wb(d_vis_norm_f32_, vb.mlp_fc1_w, vb.mlp_fc1_b, d_vis_mlp_mid_f32_, total_patches, vi, vh)) return false;
        kernels_qwen3vl::launch_gelu_f32(d_vis_mlp_mid_f32_, d_vis_mlp_mid_f32_, static_cast<int64_t>(total_patches) * vi, true, stream);
        round_vis_bf16(d_vis_mlp_mid_f32_, static_cast<int64_t>(total_patches) * vi);
        if (!linear_f32_from_bf16_wb(d_vis_mlp_mid_f32_, vb.mlp_fc2_w, vb.mlp_fc2_b, d_vis_norm_f32_, total_patches, vh, vi)) return false;
        kernels_qwen3vl::launch_residual_add_f32(d_vis_x_f32_, d_vis_norm_f32_, total_patches, vh, stream);
        round_vis_bf16(d_vis_x_f32_, static_cast<int64_t>(total_patches) * vh);
        for (size_t ds = 0; ds < cfg_.vision.deepstack_visual_indexes.size() && ds < d_deepstack_mergers_.size(); ++ds) {
            if (cfg_.vision.deepstack_visual_indexes[ds] == b && !run_merger_gpu(d_deepstack_mergers_[ds], n_merged, md, d_deepstack_feats_[ds])) return false;
        }
    }
    if (!run_merger_gpu(d_vis_merger_, total_patches, vh, d_vis_merged_)) return false;
    out_total_merged_tokens = n_merged;
    return true;
#endif
}

bool Qwen3VLEncoder::encode(
    const H3EncodedPrompt& prompt, Qwen3VLEncoderOutput& out, hipStream_t stream, std::string* err) {
#ifdef R9700_QWEN3VL_CPU_ONLY
    (void)lm_rope_theta_; if (err) *err = "encode unavailable in R9700_QWEN3VL_CPU_ONLY build"; return false;
#else
    if (!stage_loaded_) { if (err) *err = "Stage A not loaded"; return false; }
    const int32_t S = static_cast<int32_t>(prompt.expanded_token_ids.size());
    if (S <= 0 || S > limits_.max_seq_len) { if (err) *err = "Sequence length out of Stage A bounds"; return false; }
    const bool do_prof = (std::getenv("R9700_QWEN_PROFILE") != nullptr);
    enum ProfCat : int { kProfVis = 0, kProfGemm = 1, kProfConvRot = 2, kProfAttn = 3, kProfNormRope = 4, kProfOther = 5, kProfCount = 6 };
    struct ProfSpan { hipEvent_t e0; hipEvent_t e1; ProfCat cat; };
    std::vector<ProfSpan> prof_spans;
    if (do_prof) prof_spans.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 14 + 8);
    auto prof_begin = [&](ProfCat c) {
        if (!do_prof) return;
        ProfSpan sp{nullptr, nullptr, c};
        (void)hipEventCreate(&sp.e0); (void)hipEventCreate(&sp.e1);
        (void)hipEventRecord(sp.e0, stream);
        prof_spans.push_back(sp);
    };
    auto prof_end = [&]() {
        if (!do_prof || prof_spans.empty()) return;
        (void)hipEventRecord(prof_spans.back().e1, stream);
    };
    struct ProfCleanup {
        std::vector<ProfSpan>& spans;
        ~ProfCleanup() { for (auto& s : spans) { if (s.e0) (void)hipEventDestroy(s.e0); if (s.e1) (void)hipEventDestroy(s.e1); } }
    } prof_guard{prof_spans};

    prof_begin(kProfOther);
    if (!hip_ok(hipMemcpyAsync(d_token_ids_, prompt.expanded_token_ids.data(), S * 4, hipMemcpyHostToDevice, stream), "tok_h2d", err)) return false;
    kernels_qwen3vl::launch_embed_lookup_bf16_to_f32(d_embed_tokens_, d_token_ids_, d_hidden_f32_, S, cfg_.vocab_size, cfg_.hidden_size, stream);
    prof_end();
    int32_t total_vis_merged = 0;
    if (!prompt.vision_spans.empty()) {
        prof_begin(kProfVis);
        if (!run_vision_tower_gpu(prompt.vision_spans, total_vis_merged, stream, err)) return false;
        prof_end();
        std::vector<int32_t> vis_pos; vis_pos.reserve(static_cast<size_t>(total_vis_merged));
        for (const auto& sp : prompt.vision_spans) for (int32_t k = 0; k < sp.embed_size; ++k) vis_pos.push_back(sp.embed_start + k);
        prof_begin(kProfOther);
        if (!hip_ok(hipMemcpyAsync(d_vis_positions_, vis_pos.data(), vis_pos.size() * 4, hipMemcpyHostToDevice, stream), "vpos_h2d", err) ||
            !hip_ok(hipStreamSynchronize(stream), "vpos_h2d_sync", err)) return false;
        kernels_qwen3vl::launch_vision_scatter_or_inject_f32(d_hidden_f32_, d_vis_merged_, d_vis_positions_, total_vis_merged, S, cfg_.hidden_size, false, stream);
        prof_end();
    }
    const int64_t* d_pos_ptr = nullptr;
    prof_begin(kProfNormRope);
    if (prompt.mrope_position_ids.size() == static_cast<size_t>(3 * S)) {
        if (!hip_ok(hipMemcpyAsync(d_pos_ids_3xs_, prompt.mrope_position_ids.data(), 3 * S * 8, hipMemcpyHostToDevice, stream), "mrope_h2d", err)) return false;
        d_pos_ptr = d_pos_ids_3xs_;
    }
    const int32_t sec0 = cfg_.mrope_section.size() > 0 ? cfg_.mrope_section[0] : (cfg_.head_dim / 2);
    const int32_t sec1 = cfg_.mrope_section.size() > 1 ? cfg_.mrope_section[1] : 0;
    const int32_t sec2 = cfg_.mrope_section.size() > 2 ? cfg_.mrope_section[2] : 0;
    kernels_qwen3vl::launch_build_mrope_cos_sin_f32(d_pos_ptr, d_rope_cos_, d_rope_sin_, S, cfg_.head_dim, lm_rope_theta_, sec0, sec1, sec2, true, stream);
    prof_end();
    const int32_t gs = cfg_.quant.convrot_groupsize;
    const bool ab_tensorwise = (std::getenv("H3_AB_TENSORWISE_ACT") != nullptr);
    const bool ab_untiled_a = ab_tensorwise || (std::getenv("H3_AB_UNTILED_A") != nullptr);
    const bool ab_bf16_res = (std::getenv("H3_AB_BF16_RES") != nullptr);
    const bool ab_bf16_gemm = (std::getenv("H3_AB_BF16_GEMM") != nullptr);
    const bool ab_f32_lm_attn = (std::getenv("H3_AB_FP32_ATTN") != nullptr);
    const bool w_per_chan = (st_.at(lm_layer_keys(0).q_proj.weight_scale).nbytes() > 4);
    const bool a_tiled = (!ab_untiled_a) && (S > 8);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    __hip_bfloat16* ab_w_bf16 = nullptr;
    __hip_bfloat16* ab_x_bf16 = nullptr;
    struct AbScratchGuard {
        __hip_bfloat16*& w; __hip_bfloat16*& x;
        ~AbScratchGuard() { if (w) (void)hipFree(w); if (x) (void)hipFree(x); }
    } ab_guard{ab_w_bf16, ab_x_bf16};
    if (ab_bf16_gemm) {
        const size_t max_k = static_cast<size_t>(std::max({cfg_.hidden_size, cfg_.q_dim, cfg_.intermediate_size}));
        const size_t max_wk = static_cast<size_t>(cfg_.intermediate_size) * cfg_.hidden_size;
        if (!hip_ok(hipMalloc(&ab_w_bf16, max_wk * 2), "ab_w_bf16", err) ||
            !hip_ok(hipMalloc(&ab_x_bf16, static_cast<size_t>(S) * max_k * 2), "ab_x_bf16", err)) return false;
        std::printf("[AB] BF16_GEMM enabled (w_scale_per_chan=%d, gs=%d)\n", w_per_chan ? 1 : 0, gs);
    }
    auto round_hidden_bf16 = [&]() {
        if (!ab_bf16_res) return;
        const int64_t n_el = static_cast<int64_t>(S) * cfg_.hidden_size;
        kernels_qwen3vl::launch_f32_to_bf16(d_hidden_f32_, d_proj_out_, n_el, stream);
        kernels_qwen3vl::launch_bf16_to_f32(d_proj_out_, d_hidden_f32_, n_el, stream);
    };
    round_hidden_bf16();
    auto quant_act = [&](const __hip_bfloat16* x_in, int32_t K) {
        if (ab_bf16_gemm) {
            kernels_qwen3vl::launch_ab_convrot_bf16(x_in, ab_x_bf16, S, K, gs, stream);
            return;
        }
        kernels::launch_convrot_quant_i8(x_in, d_quant_a_, d_quant_scale_, S, K, gs, false, a_tiled, stream);
        if (ab_tensorwise) kernels_qwen3vl::launch_ab_requant_tensorwise_untiled(d_quant_a_, d_quant_scale_, d_vis_in_f32_, S, K, stream);
    };
    auto run_qw_gemm = [&](const QuantWeightView& w, __hip_bfloat16* y_out) {
        if (ab_bf16_gemm) {
            kernels_qwen3vl::launch_ab_dequant_i8_to_bf16(w.qdata, w.scale, ab_w_bf16, w.N, w.K, w_per_chan, stream);
            (void)blas_.linear_bf16(ab_x_bf16, ab_w_bf16, nullptr, y_out, S, w.N, w.K, stream, err);
            return;
        }
        kernels::launch_gemm_i8_bf16(d_quant_a_, w, d_quant_scale_, y_out, S, a_tiled, stream);
    };
    auto q_gemm = [&](const __hip_bfloat16* x_in, int32_t K, const QuantWeightView& w, __hip_bfloat16* y_out) {
        prof_begin(kProfConvRot);
        quant_act(x_in, K);
        prof_end();
        prof_begin(kProfGemm);
        run_qw_gemm(w, y_out);
        prof_end();
    };
    for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& ly = d_lm_layers_[l];
        if (ab_bf16_gemm || ab_tensorwise) {
            prof_begin(kProfNormRope);
            kernels_qwen3vl::launch_rmsnorm_f32_to_bf16(d_hidden_f32_, ly.input_layernorm_w, d_norm_buf_, S, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
            prof_end();
            prof_begin(kProfConvRot);
            quant_act(d_norm_buf_, cfg_.hidden_size);
            prof_end();
        } else {
            prof_begin(kProfConvRot);
            kernels_qwen3vl::launch_rmsnorm_f32_convrot_quant_i8(d_hidden_f32_, ly.input_layernorm_w, d_quant_a_, d_quant_scale_, S, cfg_.hidden_size, gs, cfg_.rms_norm_eps, a_tiled, stream);
            prof_end();
        }
        prof_begin(kProfGemm);
        run_qw_gemm(ly.q_proj, d_q_);
        run_qw_gemm(ly.k_proj, d_k_);
        run_qw_gemm(ly.v_proj, d_v_);
        prof_end();
        prof_begin(kProfNormRope);
        kernels_qwen3vl::launch_qk_rmsnorm_mrope_bf16(d_q_, d_k_, ly.q_norm_w, ly.k_norm_w, d_rope_cos_, d_rope_sin_, S, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, stream);
        prof_end();
        prof_begin(kProfAttn);
        if (ab_f32_lm_attn)
            kernels_qwen3vl::launch_ab_gqa_causal_attn_f32(d_q_, d_k_, d_v_, d_attn_out_, S, cfg_.num_heads, cfg_.num_kv_heads, attn_scale, stream);
        else
            kernels_qwen3vl::launch_gqa_causal_attn_wmma_bf16(d_q_, d_k_, d_v_, d_attn_out_, S, cfg_.num_heads, cfg_.num_kv_heads, attn_scale, true, stream);
        prof_end();
        q_gemm(d_attn_out_, cfg_.q_dim, ly.o_proj, d_proj_out_);
        prof_begin(kProfOther);
        kernels_qwen3vl::launch_residual_add_bf16_to_f32(d_hidden_f32_, d_proj_out_, S, cfg_.hidden_size, stream);
        round_hidden_bf16();
        prof_end();
        if (ab_bf16_gemm || ab_tensorwise) {
            prof_begin(kProfNormRope);
            kernels_qwen3vl::launch_rmsnorm_f32_to_bf16(d_hidden_f32_, ly.post_attention_layernorm_w, d_norm_buf_, S, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
            prof_end();
            prof_begin(kProfConvRot);
            quant_act(d_norm_buf_, cfg_.hidden_size);
            prof_end();
        } else {
            prof_begin(kProfConvRot);
            kernels_qwen3vl::launch_rmsnorm_f32_convrot_quant_i8(d_hidden_f32_, ly.post_attention_layernorm_w, d_quant_a_, d_quant_scale_, S, cfg_.hidden_size, gs, cfg_.rms_norm_eps, a_tiled, stream);
            prof_end();
        }
        prof_begin(kProfGemm);
        run_qw_gemm(ly.gate_proj, d_mlp_gate_);
        run_qw_gemm(ly.up_proj, d_mlp_up_);
        prof_end();
        if (ab_bf16_gemm || ab_tensorwise) {
            prof_begin(kProfOther);
            kernels_qwen3vl::launch_swiglu_bf16(d_mlp_gate_, d_mlp_up_, d_mlp_act_, S, cfg_.intermediate_size, stream);
            prof_end();
            q_gemm(d_mlp_act_, cfg_.intermediate_size, ly.down_proj, d_proj_out_);
        } else {
            prof_begin(kProfConvRot);
            kernels_qwen3vl::launch_swiglu_convrot_quant_i8(d_mlp_gate_, d_mlp_up_, d_quant_a_, d_quant_scale_, S, cfg_.intermediate_size, gs, a_tiled, stream);
            prof_end();
            prof_begin(kProfGemm);
            run_qw_gemm(ly.down_proj, d_proj_out_);
            prof_end();
        }
        prof_begin(kProfOther);
        kernels_qwen3vl::launch_residual_add_bf16_to_f32(d_hidden_f32_, d_proj_out_, S, cfg_.hidden_size, stream);
        round_hidden_bf16();
        if (total_vis_merged > 0 && static_cast<size_t>(l) < d_deepstack_feats_.size()) {
            kernels_qwen3vl::launch_vision_scatter_or_inject_f32(d_hidden_f32_, d_deepstack_feats_[l], d_vis_positions_, total_vis_merged, S, cfg_.hidden_size, true, stream);
            round_hidden_bf16();
        }
        prof_end();
    }
    const size_t total_out = static_cast<size_t>(S) * cfg_.hidden_size;
    out.hidden_bf16.resize(total_out);
    prof_begin(kProfOther);
    kernels_qwen3vl::launch_f32_to_bf16(d_hidden_f32_, d_proj_out_, static_cast<int64_t>(total_out), stream);
    if (!hip_ok(hipMemcpyAsync(out.hidden_bf16.data(), d_proj_out_, total_out * 2, hipMemcpyDeviceToHost, stream), "out_d2h", err)) return false;
    prof_end();
    if (!hip_ok(hipStreamSynchronize(stream), "encode sync", err)) return false;
    if (do_prof) {
        double t_ms[kProfCount] = {};
        for (const auto& sp : prof_spans) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, sp.e0, sp.e1) == hipSuccess) t_ms[sp.cat] += ms;
        }
        std::printf("[QwenProf] vision=%.1f ms | lm_gemm=%.1f ms | lm_convrot=%.1f ms | lm_attn=%.1f ms | lm_other=%.1f ms (lm_rmsnorm_rope=%.1f ms)\n",
                    t_ms[kProfVis], t_ms[kProfGemm], t_ms[kProfConvRot], t_ms[kProfAttn],
                    t_ms[kProfNormRope] + t_ms[kProfOther], t_ms[kProfNormRope]);
        std::fflush(stdout);
    }
    out.hidden_f32.resize(total_out);
    const auto* u16 = reinterpret_cast<const uint16_t*>(out.hidden_bf16.data());
    for (size_t i = 0; i < total_out; ++i) out.hidden_f32[i] = cpu_ref::bf16_bits_to_f32(u16[i]);
    out.token_tags = prompt.token_tags.empty() ? build_minimax_token_tags(S, prompt.vision_spans) : prompt.token_tags;
    out.seq_len = S; out.hidden_size = cfg_.hidden_size;
    return true;
#endif
}

} // namespace r9700::codecs::qwen3vl
