#include "models/h3/h3_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace r9700::models::h3 {

namespace {

constexpr int32_t kModTagVisual = 0;
constexpr int32_t kModTagText   = 1;
constexpr int32_t kModTagAudio  = 2;

size_t align256_modes(size_t x) {
    return (x + 255ull) & ~255ull;
}

void fill_mod_segments_from_spans(
    const std::vector<H3SegmentDesc>& raw_segs,
    const int32_t* text_token_tags,
    int32_t text_len,
    int32_t seq_len,
    std::vector<int32_t>& out_starts,
    std::vector<int32_t>& out_stops,
    std::vector<H3SegmentKind>& out_kinds,
    std::vector<int32_t>& out_tags,
    H3SegmentDesc& out_aud_seg,
    bool& out_has_aud,
    H3SegmentDesc& out_vid_seg,
    bool& out_has_vid,
    bool& ok,
    std::string* err)
{
    ok = false;
    out_starts.clear();
    out_stops.clear();
    out_kinds.clear();
    out_tags.clear();
    out_has_aud = false;
    out_has_vid = false;
    if (raw_segs.empty()) {
        if (err) *err = "Empty segment table in uncond package";
        return;
    }
    int32_t expected = 0;
    for (const auto& s : raw_segs) {
        if (s.start != expected || s.stop <= s.start || s.stop > seq_len) {
            if (err) *err = "Non-contiguous or out-of-bounds segment in uncond package";
            return;
        }
        expected = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio) {
            out_aud_seg = s;
            out_has_aud = true;
        } else if (kind == H3SegmentKind::Video) {
            out_vid_seg = s;
            out_has_vid = true;
        }
        if (kind == H3SegmentKind::Text && text_token_tags != nullptr) {
            const int32_t len = s.stop - s.start;
            if (len != text_len) {
                if (err) *err = "Uncond text segment length mismatch against text_token_tags";
                return;
            }
            int32_t run_start = 0;
            for (int32_t i = 1; i <= len; ++i) {
                if (i == len || text_token_tags[i] != text_token_tags[run_start]) {
                    const int32_t tag = text_token_tags[run_start];
                    if (tag < 0 || tag > 2) {
                        if (err) *err = "Invalid modality tag in uncond text_token_tags";
                        return;
                    }
                    out_starts.push_back(s.start + run_start);
                    out_stops.push_back(s.start + i);
                    out_kinds.push_back(H3SegmentKind::Text);
                    out_tags.push_back(tag);
                    run_start = i;
                }
            }
        } else {
            int32_t tag = kModTagVisual;
            switch (kind) {
                case H3SegmentKind::Text:      tag = kModTagText; break;
                case H3SegmentKind::CondVideo: tag = kModTagVisual; break;
                case H3SegmentKind::RefAudio:  tag = kModTagAudio; break;
                case H3SegmentKind::Audio:     tag = kModTagAudio; break;
                case H3SegmentKind::Video:     tag = kModTagVisual; break;
            }
            out_starts.push_back(s.start);
            out_stops.push_back(s.stop);
            out_kinds.push_back(kind);
            out_tags.push_back(tag);
        }
    }
    if (expected != seq_len || !out_has_vid) {
        if (err) *err = "Uncond segments do not cover seq_len or missing target Video segment";
        return;
    }
    ok = true;
}

} // namespace

void H3Model::release_uncond_branch() {
    if (uncond_.h_mod_segments_pinned != nullptr) {
        (void)hipHostFree(uncond_.h_mod_segments_pinned);
        uncond_.h_mod_segments_pinned = nullptr;
    }
    uncond_.arena.release();
    uncond_.expanded_spans.clear();
    uncond_.expanded_spans.shrink_to_fit();
    uncond_ = UncondSessionState{};
}

bool H3Model::init_uncond_branch(const H3CondPackage& uncond_pkg, std::string* err) {
    if (!session_ready_) {
        if (err) *err = "init_uncond_branch requires H3Model::init() first";
        return false;
    }
    release_uncond_branch();

    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const int32_t half_rot = cfg_.rot_dim / 2;

    if (uncond_pkg.seq_len <= 0 ||
        static_cast<int32_t>(uncond_pkg.video_shape[2]) != vid_t_ ||
        static_cast<int32_t>(uncond_pkg.video_shape[3]) != vid_h_ ||
        static_cast<int32_t>(uncond_pkg.video_shape[4]) != vid_w_ ||
        static_cast<int32_t>(uncond_pkg.audio_shape[3]) != aud_t_) {
        if (err) *err = "Uncond package target latent geometry mismatch vs cond session";
        return false;
    }

    std::vector<int32_t> starts, stops, tags;
    std::vector<H3SegmentKind> kinds;
    bool spans_ok = false;
    fill_mod_segments_from_spans(
        uncond_pkg.segments, uncond_pkg.text_token_tags, uncond_pkg.text_len, uncond_pkg.seq_len,
        starts, stops, kinds, tags,
        uncond_.audio_seg, uncond_.has_audio_seg, uncond_.video_seg, uncond_.has_video_seg,
        spans_ok, err);
    if (!spans_ok) return false;

    uncond_.seq_len = uncond_pkg.seq_len;
    uncond_.text_len = uncond_pkg.text_len;
    uncond_.expanded_spans.resize(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
        uncond_.expanded_spans[i] = ExpandedModSpan{starts[i], stops[i], kinds[i], tags[i]};
    }
    if ((uncond_.video_seg.stop - uncond_.video_seg.start) != vid_tokens_ ||
        (uncond_.has_audio_seg && (uncond_.audio_seg.stop - uncond_.audio_seg.start) != aud_tokens_)) {
        if (err) *err = "Uncond target video/audio segment token length mismatch";
        return false;
    }

    uncond_.static_end_row = 0;
    for (const auto& s : uncond_pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) break;
        uncond_.static_end_row = s.stop;
    }

    const int32_t shared_max_s = block_ws_.empty() ? 0 : block_ws_[0].max_s;
    uncond_.use_custom_bws = (uncond_.seq_len > shared_max_s);
    const size_t n_mod_segs = uncond_.expanded_spans.size();

    size_t arena_cap =
        2ull * align256_modes(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float)) +
        align256_modes(static_cast<size_t>(std::max<int32_t>(uncond_.static_end_row, 1)) * hidden * sizeof(__hip_bfloat16)) +
        align256_modes(n_mod_segs * sizeof(ModSegment)) +
        (4ull * 1024ull * 1024ull);

    if (uncond_.use_custom_bws) {
        const int32_t chunk_s = (opts_.mlp_chunk_tokens <= 0 || opts_.mlp_chunk_tokens >= uncond_.seq_len)
                                    ? uncond_.seq_len
                                    : opts_.mlp_chunk_tokens;
        const size_t inner = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim;
        const size_t ffn = static_cast<size_t>(cfg_.ffn_size);
        const size_t act_q = align256_modes(std::max(
            static_cast<size_t>(kernels::tiled_a_padded_rows(uncond_.seq_len)) * std::max<size_t>(hidden, inner),
            static_cast<size_t>(kernels::tiled_a_padded_rows(chunk_s)) * ffn));
        const size_t qkv_b = align256_modes(static_cast<size_t>(uncond_.seq_len) * 3 * inner * sizeof(__hip_bfloat16));
        const size_t aws_b = align256_modes(kernels::attn_workspace_bytes(uncond_.seq_len, cfg_.num_heads, cfg_.head_dim, true));
        const size_t fc1_b = align256_modes(static_cast<size_t>(chunk_s) * 2 * ffn * sizeof(__hip_bfloat16));
        const size_t prj_b = align256_modes(static_cast<size_t>(uncond_.seq_len) * hidden * sizeof(__hip_bfloat16));
        const size_t slab0 = std::max({qkv_b + std::max(aws_b, act_q), fc1_b + act_q, prj_b + act_q});
        const size_t slab1 = align256_modes(static_cast<size_t>(uncond_.seq_len) * std::max<size_t>(inner, hidden) * sizeof(__hip_bfloat16));
        arena_cap += align256_modes(static_cast<size_t>(uncond_.seq_len) * hidden * sizeof(__hip_bfloat16)) +
                     align256_modes(static_cast<size_t>(uncond_.seq_len) * sizeof(float)) + slab0 + slab1 + (8ull * 1024ull * 1024ull);
    }

    if (!uncond_.arena.init(arena_cap)) {
        if (err) *err = "Failed allocating uncond_.arena";
        return false;
    }
    uncond_.d_cos = static_cast<float*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
    uncond_.d_sin = static_cast<float*>(uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * half_rot * sizeof(float), 256));
    uncond_.d_h_static = static_cast<__hip_bfloat16*>(
        uncond_.arena.alloc(static_cast<size_t>(std::max<int32_t>(uncond_.static_end_row, 1)) * hidden * sizeof(__hip_bfloat16), 256));
    uncond_.d_mod_segments = static_cast<ModSegment*>(uncond_.arena.alloc(n_mod_segs * sizeof(ModSegment), 256));
    if (uncond_.use_custom_bws) {
        uncond_.d_h_work = static_cast<__hip_bfloat16*>(
            uncond_.arena.alloc(static_cast<size_t>(uncond_.seq_len) * hidden * sizeof(__hip_bfloat16), 256));
        if (!blocks_[0].allocate_workspace(uncond_.arena, uncond_.seq_len, unique_t_count_, uncond_.custom_bws, err,
                                           opts_.mlp_chunk_tokens, /*alloc_adaln_ws=*/false)) {
            return false;
        }
    } else {
        uncond_.d_h_work = d_h_work_;
    }
    if (!uncond_.d_cos || !uncond_.d_sin || !uncond_.d_h_static || !uncond_.d_mod_segments || !uncond_.d_h_work) {
        if (err) *err = "uncond_.arena OOM carving persistent buffers";
        return false;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&uncond_.h_mod_segments_pinned),
                      n_mod_segs * sizeof(ModSegment)) != hipSuccess) {
        if (err) *err = "hipHostMalloc failed for uncond_.h_mod_segments_pinned";
        return false;
    }

    // Transient staging arena for RoPE + TokenRefiner + CondVideo/RefAudio PatchEmbed
    int32_t max_vid_tok = vid_tokens_;
    for (const auto& cv : uncond_pkg.cond_videos) {
        const int32_t hc = ((static_cast<int32_t>(cv.shape[3]) + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
        const int32_t wc = ((static_cast<int32_t>(cv.shape[4]) + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
        max_vid_tok = std::max(max_vid_tok, (static_cast<int32_t>(cv.shape[2]) / dims.patch_t) * (hc / dims.patch_h) * (wc / dims.patch_w));
    }
    int32_t max_aud_tok = std::max<int32_t>(aud_tokens_, 1);
    for (const auto& ca : uncond_pkg.cond_audios) {
        max_aud_tok = std::max<int32_t>(max_aud_tok, dims.audio_channels * static_cast<int32_t>(ca.shape[3]));
    }
    const size_t l_txt_sz = static_cast<size_t>(std::max<int32_t>(uncond_.text_len, 1));
    const size_t inner = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim;
    const size_t ffn = static_cast<size_t>(cfg_.ffn_size);
    const size_t max_ptok = static_cast<size_t>(std::max(max_vid_tok, max_aud_tok));
    size_t max_stage = std::max(
        align256_modes(static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double)),
        align256_modes(l_txt_sz * static_cast<size_t>(std::max(dims.text_dim, dims.hidden_size)) * sizeof(__hip_bfloat16)));
    for (const auto& cv : uncond_pkg.cond_videos) max_stage = std::max(max_stage, align256_modes(cv.numel * sizeof(float)));
    for (const auto& ca : uncond_pkg.cond_audios) max_stage = std::max(max_stage, align256_modes(ca.numel * sizeof(float)));

    const size_t tmp_cap =
        align256_modes(static_cast<size_t>(unique_t_count_) * (dims.time_freq_dim + dims.time_hidden_dim + dims.time_embed_dim) * sizeof(float)) +
        align256_modes(l_txt_sz * (2 * hidden + 4 * inner + 3 * ffn) * sizeof(__hip_bfloat16)) +
        align256_modes(max_ptok * static_cast<size_t>(std::max(dims.video_patch_dim, dims.audio_patch_dim)) * sizeof(float)) +
        align256_modes(max_ptok * hidden * sizeof(float)) +
        align256_modes(static_cast<size_t>(unique_t_count_) * (dims.time_embed_dim + dims.final_modalities * 2 * hidden) * sizeof(__hip_bfloat16)) +
        max_stage + (16ull * 1024ull * 1024ull);

    StaticArena tmp_arena;
    if (!tmp_arena.init(tmp_cap)) {
        if (err) *err = "Failed allocating transient tmp_arena in init_uncond_branch";
        return false;
    }
    H3ModulesWorkspace tmp_mws{};
    if (!non_block_.allocate_workspace(tmp_arena, unique_t_count_, std::max<int32_t>(uncond_.text_len, 1),
                                       max_vid_tok, max_aud_tok, tmp_mws, err)) {
        return false;
    }
    const size_t stage_mark = tmp_arena.mark();
    {
        auto* d_pos = static_cast<double*>(tmp_arena.alloc(static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double), 256));
        if (!d_pos || !io_stage_.h2d(d_pos, uncond_pkg.position_ids, static_cast<size_t>(uncond_.seq_len) * 3 * sizeof(double), stream_) ||
            !non_block_.forward_rope_from_f64(d_pos, uncond_.seq_len, uncond_.d_cos, uncond_.d_sin, stream_) ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "Failed precomputing uncond 3-axis RoPE";
            return false;
        }
    }
    for (const auto& s : uncond_pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) continue;
        __hip_bfloat16* dst_seg = uncond_.d_h_static + static_cast<size_t>(s.start) * hidden;
        tmp_arena.reset(stage_mark);
        if (kind == H3SegmentKind::Text) {
            const int32_t seg_len = s.stop - s.start;
            if (uncond_pkg.text_dim == dims.text_dim) {
                auto* d_txt = static_cast<__hip_bfloat16*>(tmp_arena.alloc(static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), 256));
                if (!d_txt || !io_stage_.h2d(d_txt, uncond_pkg.text_embeds, static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), stream_) ||
                    !non_block_.forward_token_refiner(blas_, d_txt, seg_len, dst_seg, tmp_mws, stream_, err)) return false;
            } else if (uncond_pkg.text_dim == hidden) {
                if (!io_stage_.h2d(dst_seg, uncond_pkg.text_embeds, static_cast<size_t>(seg_len) * hidden * sizeof(__hip_bfloat16), stream_)) return false;
            } else {
                if (err) *err = "Unsupported uncond text_dim";
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) return false;
        } else if (kind == H3SegmentKind::CondVideo) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= uncond_pkg.cond_videos.size()) {
                if (err) *err = "Uncond CondVideo sub_index out of range";
                return false;
            }
            const auto& cv = uncond_pkg.cond_videos[static_cast<size_t>(s.sub_index)];
            std::mt19937_64 rng(static_cast<uint64_t>(uncond_pkg.meta.seed));
            std::normal_distribution<float> ndist(0.0f, 1.0f);
            std::vector<float> aug_cv(cv.numel);
            constexpr float kAug = VISUAL_COND_TIMESTEP;
            constexpr float kNoiseScale = 1.0f - kAug;
            for (size_t i = 0; i < cv.numel; ++i) {
                aug_cv[i] = kAug * cv.data[i] + kNoiseScale * ndist(rng);
            }
            auto* d_cv = static_cast<float*>(tmp_arena.alloc(cv.numel * sizeof(float), 256));
            if (!d_cv || !io_stage_.h2d(d_cv, aug_cv.data(), cv.numel * sizeof(float), stream_) ||
                !non_block_.forward_video_patch_embed(blas_, d_cv, static_cast<int32_t>(cv.shape[2]),
                    static_cast<int32_t>(cv.shape[3]), static_cast<int32_t>(cv.shape[4]),
                    dst_seg, nullptr, nullptr, tmp_mws, stream_, err) ||
                hipStreamSynchronize(stream_) != hipSuccess) return false;
        } else if (kind == H3SegmentKind::RefAudio) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= uncond_pkg.cond_audios.size()) {
                if (err) *err = "Uncond RefAudio sub_index out of range";
                return false;
            }
            const auto& ca = uncond_pkg.cond_audios[static_cast<size_t>(s.sub_index)];
            auto* d_ca = static_cast<float*>(tmp_arena.alloc(ca.numel * sizeof(float), 256));
            if (!d_ca || !io_stage_.h2d(d_ca, ca.data, ca.numel * sizeof(float), stream_) ||
                !non_block_.forward_audio_patch_embed(blas_, d_ca, static_cast<int32_t>(ca.shape[3]),
                    dst_seg, nullptr, nullptr, tmp_mws, stream_, err) ||
                hipStreamSynchronize(stream_) != hipSuccess) return false;
        }
    }
    // Experimental approximate KV reuse is incompatible with CFG > 1 dual-pass sampling.
    if (reuse_rows_ > 0) {
        reuse_rows_ = 0;
        kv_cache_valid_ = false;
        const float init_topk = (captured_spark_topk_ > 0.0f && captured_spark_topk_ <= 1.0f)
                                    ? captured_spark_topk_
                                    : 0.20f;
        if (!capture_backbone_graph(graph_dense_, /*use_spark=*/false, init_topk, err)) return false;
        if (!capture_backbone_graph(graph_spark_, /*use_spark=*/true, init_topk, err)) return false;
        captured_spark_topk_ = init_topk;
    }
    update_peak_vram();
    uncond_.ready = true;
    return true;
}

bool H3Model::run_step_branch(
    const H3StepContext& ctx,
    bool is_uncond,
    const float* video_x_host,
    const float* audio_x_host,
    float* v_pred_video_host,
    float* v_pred_audio_host,
    std::string* err)
{
    if (!is_uncond) {
        return run_step(ctx, video_x_host, audio_x_host, v_pred_video_host, v_pred_audio_host, err);
    }
    if (!session_ready_ || !uncond_.ready) {
        if (err) *err = "run_step_branch(uncond) called before init_uncond_branch()";
        return false;
    }
    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const size_t n_mod_segs = uncond_.expanded_spans.size();

    if (uncond_.static_end_row > 0) {
        if (hipMemcpyAsync(uncond_.d_h_work, uncond_.d_h_static,
                           static_cast<size_t>(uncond_.static_end_row) * hidden * sizeof(__hip_bfloat16),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            if (err) *err = "Uncond static prefix D2D copy failed";
            return false;
        }
    }
    if (uncond_.has_audio_seg && audio_numel_ > 0 && audio_x_host != nullptr) {
        if (!io_stage_.h2d(d_audio_in_, audio_x_host, audio_numel_ * sizeof(float), stream_)) return false;
        __hip_bfloat16* dst_aud = uncond_.d_h_work + static_cast<size_t>(uncond_.audio_seg.start) * hidden;
        if (!non_block_.forward_audio_patch_embed(blas_, d_audio_in_, aud_t_, dst_aud, nullptr, nullptr, mod_ws_, stream_, err)) return false;
    }
    if (!io_stage_.h2d(d_video_in_, video_x_host, video_numel_ * sizeof(float), stream_)) return false;
    __hip_bfloat16* dst_vid = uncond_.d_h_work + static_cast<size_t>(uncond_.video_seg.start) * hidden;
    if (!non_block_.forward_video_patch_embed(blas_, d_video_in_, vid_t_, vid_h_, vid_w_, dst_vid, nullptr, nullptr, mod_ws_, stream_, err)) return false;

    for (size_t i = 0; i < n_mod_segs; ++i) {
        const auto& sp = uncond_.expanded_spans[i];
        int32_t t_idx = ctx.tmap.idx_v;
        switch (sp.kind) {
            case H3SegmentKind::Text:      t_idx = ctx.tmap.idx_v; break;
            case H3SegmentKind::Video:     t_idx = ctx.tmap.idx_v; break;
            case H3SegmentKind::Audio:     t_idx = ctx.tmap.idx_a; break;
            case H3SegmentKind::CondVideo: t_idx = (ctx.tmap.idx_vcond >= 0) ? ctx.tmap.idx_vcond : ctx.tmap.idx_v; break;
            case H3SegmentKind::RefAudio:  t_idx = (ctx.tmap.idx_acond >= 0) ? ctx.tmap.idx_acond : ctx.tmap.idx_a; break;
        }
        uncond_.h_mod_segments_pinned[i] = ModSegment{sp.start, sp.stop, t_idx * 3 + sp.tag};
    }
    if (hipMemcpyAsync(uncond_.d_mod_segments, uncond_.h_mod_segments_pinned,
                       n_mod_segs * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) != hipSuccess) {
        if (err) *err = "Uncond ModSegment H2D failed";
        return false;
    }

    const int32_t spark_sink_kv1 = uncond_.has_video_seg ? ((uncond_.video_seg.start + 63) / 64) : 0;
    const int32_t n_segs_i32 = static_cast<int32_t>(n_mod_segs);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        H3BlockWorkspace bws = uncond_.use_custom_bws ? uncond_.custom_bws : block_ws_[static_cast<size_t>(l)];
        if (uncond_.use_custom_bws) adaln_table_.bind_layer_to_workspace(l, bws);
        if (!blocks_[static_cast<size_t>(l)].forward_body(
                uncond_.d_h_work, uncond_.d_mod_segments, n_segs_i32,
                uncond_.d_cos, uncond_.d_sin, uncond_.seq_len, bws,
                ctx.use_spark, ctx.spark_topk, stream_, /*q_row_start=*/0,
                /*spark_sink_kv0=*/0, spark_sink_kv1)) {
            if (err) *err = "Uncond forward_body failed at layer " + std::to_string(l);
            return false;
        }
    }

    const ModSegment final_vid_seg{uncond_.video_seg.start, uncond_.video_seg.stop, ctx.tmap.idx_v};
    const bool need_audio_vel = uncond_.has_audio_seg && !ctx.lock_audio && v_pred_audio_host != nullptr && audio_numel_ > 0;
    const ModSegment final_aud_seg{uncond_.audio_seg.start, uncond_.audio_seg.stop, ctx.tmap.idx_a};
    if (!non_block_.forward_final_layer(blas_, uncond_.d_h_work, d_t_emb_all_, unique_t_count_,
            final_vid_seg, d_video_rows_out_,
            need_audio_vel ? &final_aud_seg : nullptr,
            need_audio_vel ? d_audio_rows_out_ : nullptr, mod_ws_, stream_, err)) return false;

    launch_unpatchify_video_f32(
        d_video_rows_out_, d_video_out_, dims.video_channels,
        vid_t_ / dims.patch_t, vid_h_pad_ / dims.patch_h, vid_w_pad_ / dims.patch_w,
        dims.patch_t, dims.patch_h, dims.patch_w, vid_t_, vid_h_, vid_w_, true, stream_);
    if (!io_stage_.d2h(v_pred_video_host, d_video_out_, video_numel_ * sizeof(float), stream_)) return false;

    if (need_audio_vel) {
        launch_unpack_audio_f32(d_audio_rows_out_, d_audio_out_, dims.audio_patch_dim, dims.audio_channels, aud_t_, true, stream_);
        if (!io_stage_.d2h(v_pred_audio_host, d_audio_out_, audio_numel_ * sizeof(float), stream_)) return false;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of run_step_branch(uncond)";
        return false;
    }
    update_peak_vram();
    return true;
}

bool H3Model::sample_mode_runtime(
    const H3DualPassScheduleConfig& sched_cfg,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    const KeyframeReinjectEngine* reinject_engine,
    int32_t* out_model_evals,
    int32_t* out_cond_evals,
    int32_t* out_uncond_evals,
    std::string* err)
{
    H3DualPassScheduleConfig sample_cfg = sched_cfg;
    if (sample_cfg.cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
    }
    if (static_cast<int32_t>(t_sched.step_maps.size()) != sample_cfg.steps) {
        if (err) *err = "sample_mode_runtime: t_sched.step_maps size mismatch vs sched_cfg.steps";
        return false;
    }
    if (sample_cfg.cfg_scale > 1.0f && !uncond_.ready) {
        if (err) *err = "sample_mode_runtime: cfg_scale > 1.0 requires init_uncond_branch()";
        return false;
    }
    int32_t cond_n = 0;
    int32_t uncond_n = 0;
    auto vel_cb = [&](const H3DualPassStepPlan& sp, bool is_uncond,
                      const float* vx, const float* ax,
                      float* out_vv, float* out_va, std::string* cb_err) -> bool {
        if (sp.step < 0 || sp.step >= static_cast<int32_t>(t_sched.step_maps.size())) {
            if (cb_err) *cb_err = "Step index out of range in sample_mode_runtime";
            return false;
        }
        H3StepContext sctx{};
        sctx.step = sp.step;
        sctx.total_steps = sp.total_steps;
        sctx.use_spark = sp.use_spark;
        sctx.spark_topk = sample_cfg.spark_topk;
        sctx.lock_audio = sp.lock_audio;
        sctx.reuse_kv = (!is_uncond) && sample_cfg.reuse_kv;
        sctx.tmap = t_sched.step_maps[static_cast<size_t>(sp.step)];
        if (is_uncond) ++uncond_n;
        else ++cond_n;
        return run_step_branch(sctx, is_uncond, vx, ax, out_vv, out_va, cb_err);
    };
    const bool ok = H3DualPassScheduler::run_euler_loop(
        sample_cfg,
        video_noise, video_init, video_out, video_numel_,
        audio_noise, audio_init, audio_out, audio_numel_,
        vel_cb, reinject_engine, out_model_evals, err);
    if (out_cond_evals) *out_cond_evals = cond_n;
    if (out_uncond_evals) *out_uncond_evals = uncond_n;
    return ok;
}

} // namespace r9700::models::h3
