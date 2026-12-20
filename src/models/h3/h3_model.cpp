#include "models/h3/h3_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace r9700::models::h3 {

namespace {

constexpr int32_t kModTagVisual = 0;
constexpr int32_t kModTagText   = 1;
constexpr int32_t kModTagAudio  = 2;

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

size_t compute_exact_weight_arena_bytes(const SafetensorsMmap& st, const H3Config& cfg, std::string* err) {
    size_t total = 0;

    // 1. Non-block tensors (all tensors not starting with "blocks.")
    for (const auto& name : st.keys()) {
        if (name.rfind("blocks.", 0) == 0) {
            continue;
        }
        total += align256(st.at(name).nbytes());
    }

    // 2. 50x DiTBlock body weights (norms + B-tiled qkv/out/fc1/fc2 + scales + optional biases)
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto keys = block_keys(l);
        const std::string norm_keys[4] = {
            keys.norm1_weight, keys.norm2_weight, keys.q_norm_weight, keys.k_norm_weight
        };
        for (const auto& nk : norm_keys) {
            if (!st.has(nk)) {
                if (err) *err = "Missing block norm tensor: " + nk;
                return 0;
            }
            total += align256(st.at(nk).nbytes());
        }

        struct LinSpec {
            std::string w, s, b;
        };
        const LinSpec lins[4] = {
            {keys.qkv_weight, keys.qkv_scale, keys.qkv_bias},
            {keys.out_weight, keys.out_scale, keys.out_bias},
            {keys.fc1_weight, keys.fc1_scale, keys.fc1_bias},
            {keys.fc2_weight, keys.fc2_scale, keys.fc2_bias},
        };
        for (const auto& ls : lins) {
            if (!st.has(ls.w) || !st.has(ls.s)) {
                if (err) *err = "Missing block linear tensor: " + ls.w;
                return 0;
            }
            const auto& ew = st.at(ls.w);
            if (ew.shape.size() != 2) {
                if (err) *err = "Invalid 2D shape for " + ls.w;
                return 0;
            }
            const int32_t N = static_cast<int32_t>(ew.shape[0]);
            const int32_t K = static_cast<int32_t>(ew.shape[1]);
            total += align256(kernels::tiled_weight_i8_bytes(N, K));
            total += align256(st.at(ls.s).nbytes());
            if (!ls.b.empty() && st.has(ls.b)) {
                total += align256(st.at(ls.b).nbytes());
            }
        }
    }

    // Add 16 MiB alignment/safety cushion
    return total + (16ull * 1024ull * 1024ull);
}

size_t compute_max_raw_linear_bytes(const SafetensorsMmap& st, const H3Config& cfg) {
    size_t max_b = 64ull * 1024ull * 1024ull;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto keys = block_keys(l);
        for (const auto& wk : {keys.qkv_weight, keys.out_weight, keys.fc1_weight, keys.fc2_weight}) {
            if (st.has(wk)) {
                max_b = std::max(max_b, align256(st.at(wk).nbytes()));
            }
        }
    }
    return max_b + (4ull * 1024ull * 1024ull);
}

} // namespace

H3Model::~H3Model() {
    release();
}

void H3Model::release() {
    if (stream_ != nullptr) {
        (void)hipStreamSynchronize(stream_);
    }
    if (kv_dma_stream_ != nullptr) {
        (void)hipStreamSynchronize(kv_dma_stream_);
    }
    release_uncond_branch();
    graph_dense_.reset();
    graph_spark_.reset();
    captured_spark_topk_ = -1.0f;

    if (h_mod_segments_pinned_ != nullptr) {
        (void)hipHostFree(h_mod_segments_pinned_);
        h_mod_segments_pinned_ = nullptr;
    }
    io_stage_.release();
    if (h_static_kv_ != nullptr) {
        (void)hipHostFree(h_static_kv_);
        h_static_kv_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (kv_event_a_[i] != nullptr) {
            (void)hipEventDestroy(kv_event_a_[i]);
            kv_event_a_[i] = nullptr;
        }
        if (kv_event_b_[i] != nullptr) {
            (void)hipEventDestroy(kv_event_b_[i]);
            kv_event_b_[i] = nullptr;
        }
        d_kv_stage_[i] = nullptr;
    }
    if (kv_dma_stream_ != nullptr) {
        (void)hipStreamDestroy(kv_dma_stream_);
        kv_dma_stream_ = nullptr;
    }
    reuse_rows_ = 0;
    kv_cache_valid_ = false;
    kv_layer_elems_ = 0;
    kv_layer_bytes_ = 0;

    d_t_emb_all_ = nullptr;
    d_cos_ = nullptr;
    d_sin_ = nullptr;
    d_h_static_ = nullptr;
    d_h_work_ = nullptr;
    d_mod_segments_ = nullptr;
    d_video_in_ = nullptr;
    d_audio_in_ = nullptr;
    d_video_rows_out_ = nullptr;
    d_audio_rows_out_ = nullptr;
    d_video_out_ = nullptr;
    d_audio_out_ = nullptr;

    act_arena_.release();
    adaln_arena_.release();
    weight_arena_.release();
    blas_.release();

    if (stream_ != nullptr) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
    (void)hipDeviceSynchronize();
    (void)hipDeviceGraphMemTrim(0);
    hipMemPool_t dp = nullptr;
    if (hipDeviceGetDefaultMemPool(&dp, 0) == hipSuccess && dp != nullptr) {
        (void)hipMemPoolTrimTo(dp, 0);
    }
    (void)hipDeviceSynchronize();

    non_block_ = H3NonBlockModules{};
    blocks_.clear();
    blocks_.shrink_to_fit();
    block_ws_.clear();
    block_ws_.shrink_to_fit();
    adaln_table_ = H3AdalnTable{};
    mod_ws_ = H3ModulesWorkspace{};
    expanded_spans_.clear();
    expanded_spans_.shrink_to_fit();
    model_mmap_.close();

    weights_loaded_ = false;
    session_ready_ = false;
}

void H3Model::update_peak_vram() {
    size_t free_b = 0;
    size_t total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
        const double used_mib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
        if (used_mib > peak_vram_mib_) {
            peak_vram_mib_ = used_mib;
        }
    }
}

bool H3Model::load_all_weights(const H3ModelLoadOptions& opts, std::string* err) {
    release();
    opts_ = opts;
    adaln_precomp_ms_ = 0.0;
    lora_fold_ms_ = 0.0;
    peak_vram_mib_ = 0.0;

    if (hipSetDevice(0) != hipSuccess) {
        if (err) *err = "hipSetDevice(0) failed";
        return false;
    }
    if (hipStreamCreate(&stream_) != hipSuccess) {
        if (err) *err = "hipStreamCreate failed";
        return false;
    }
    if (!blas_.init(32ull * 1024ull * 1024ull, nullptr, err)) {
        return false;
    }

    if (!model_mmap_.open(opts.model_path, err)) {
        return false;
    }
    if (!validate_lossless_quant_policy(model_mmap_, err)) {
        return false;
    }
    if (!probe_h3_dit_entries(model_mmap_, dit_probe_, err)) {
        return false;
    }
    if (dit_probe_.variant == H3DitArchVariant::T2VA_Ref2VA &&
        (opts.model_path.find("fl2v") != std::string::npos ||
         opts.model_path.find("FL2V") != std::string::npos ||
         opts.model_path.find("first_last") != std::string::npos)) {
        dit_probe_.variant = H3DitArchVariant::FL2VA;
        dit_probe_.default_mode = H3GenerationMode::FL2VA;
        dit_probe_.has_fl2va_guide = true;
    }
    if (!detect_h3_config(model_mmap_, cfg_, err)) {
        return false;
    }

    const size_t weight_cap = compute_exact_weight_arena_bytes(model_mmap_, cfg_, err);
    if (weight_cap == 0) {
        return false;
    }
    if (!weight_arena_.init(weight_cap)) {
        if (err) {
            *err = "Failed allocating weight_arena (" +
                   std::to_string(weight_cap / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
    }

    // Temporary scratch arena for raw->B-tiled INT8 repacking (freed immediately after loading)
    {
        StaticArena repack_scratch;
        const size_t scratch_cap = compute_max_raw_linear_bytes(model_mmap_, cfg_);
        if (!repack_scratch.init(scratch_cap)) {
            if (err) *err = "Failed allocating temporary repack_scratch arena";
            return false;
        }
        PinnedStagingBuffer h2d_stage;
        if (!h2d_stage.init()) {
            if (err) *err = "Failed allocating 32MiB pinned H2D staging buffer";
            return false;
        }

        if (!non_block_.load_weights(model_mmap_, cfg_, weight_arena_, stream_, err, &h2d_stage)) {
            return false;
        }

        blocks_.resize(static_cast<size_t>(cfg_.num_layers));
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (!blocks_[static_cast<size_t>(l)].load_weights(
                    model_mmap_, cfg_, l, weight_arena_, repack_scratch, stream_, err,
                    /*alloc_adaln_slots=*/false, &h2d_stage)) {
                return false;
            }
        }
    }
    update_peak_vram();

    // Optional sequential in-place Multi-LoRA fold across all 50 blocks + TokenRefiner BF16 weights
    std::vector<H3LoraSpec> active_loras = opts.loras;
    if (active_loras.empty() && !opts.lora_path.empty() && opts.lora_strength != 0.0f) {
        active_loras.push_back(H3LoraSpec{opts.lora_path, opts.lora_strength, false});
    }
    if (!active_loras.empty()) {
        const auto t0 = std::chrono::steady_clock::now();

        std::vector<H3QuantLinearFoldTarget> targets;
        targets.reserve(static_cast<size_t>(cfg_.num_layers) * 4);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& blk = blocks_[static_cast<size_t>(l)];
            const std::string p = "blocks." + std::to_string(l) + ".";
            const std::pair<std::string, const QuantWeightView*> views[4] = {
                {p + "attn.qkv_proj", &blk.qkv_weight()},
                {p + "attn.out_proj", &blk.out_weight()},
                {p + "mlp.fc1",       &blk.fc1_weight()},
                {p + "mlp.fc2",       &blk.fc2_weight()},
            };
            for (const auto& kv : views) {
                H3QuantLinearFoldTarget tgt;
                tgt.model_prefix = kv.first;
                tgt.qdata_btiled = const_cast<int8_t*>(kv.second->qdata);
                tgt.weight_scale = const_cast<float*>(kv.second->scale);
                tgt.N = kv.second->N;
                tgt.K = kv.second->K;
                tgt.convrot_group = kv.second->convrot_group;
                targets.push_back(std::move(tgt));
            }
        }

        H3LoRAFolder folder;
        const auto& dims = non_block_.dims();
        const int32_t inner = dims.num_heads * dims.head_dim;
        const auto& ref_layers = non_block_.refiner_layers();

        std::vector<std::string> refiner_prefixes;
        refiner_prefixes.reserve(ref_layers.size() * 4);
        for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
            const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
            refiner_prefixes.push_back(rp + "attn.qkv_proj");
            refiner_prefixes.push_back(rp + "attn.out_proj");
            refiner_prefixes.push_back(rp + "mlp.fc1");
            refiner_prefixes.push_back(rp + "mlp.fc2");
        }

        if (!folder.fold_targets_inplace(active_loras, blas_, targets, stream_, err, refiner_prefixes)) {
            return false;
        }
        for (size_t rl = 0; rl < ref_layers.size(); ++rl) {
            const std::string rp = "token_refiner.blocks." + std::to_string(rl) + ".";
            const auto& rw = ref_layers[rl];
            if (!H3LoRAFolder::fold_bf16_weight_inplace(
                    active_loras, blas_, rp + "attn.qkv_proj",
                    const_cast<__hip_bfloat16*>(rw.qkv_w), 3 * inner, dims.hidden_size,
                    stream_, err)) return false;
            if (!H3LoRAFolder::fold_bf16_weight_inplace(
                    active_loras, blas_, rp + "attn.out_proj",
                    const_cast<__hip_bfloat16*>(rw.out_w), dims.hidden_size, inner,
                    stream_, err)) return false;
            if (!H3LoRAFolder::fold_bf16_weight_inplace(
                    active_loras, blas_, rp + "mlp.fc1",
                    const_cast<__hip_bfloat16*>(rw.fc1_w), 2 * dims.ffn_size, dims.hidden_size,
                    stream_, err)) return false;
            if (!H3LoRAFolder::fold_bf16_weight_inplace(
                    active_loras, blas_, rp + "mlp.fc2",
                    const_cast<__hip_bfloat16*>(rw.fc2_w), dims.hidden_size, dims.ffn_size,
                    stream_, err)) return false;
        }

        const auto t1 = std::chrono::steady_clock::now();
        lora_fold_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        update_peak_vram();
    }

    weights_loaded_ = true;
    return true;
}

bool H3Model::init_weights_only(const H3ModelLoadOptions& opts, std::string* err) {
    return load_all_weights(opts, err);
}

bool H3Model::build_expanded_mod_spans(
    const std::vector<H3SegmentDesc>& segs,
    const int32_t* text_token_tags,
    int32_t text_len,
    int32_t seq_len,
    std::string* err)
{
    expanded_spans_.clear();
    has_audio_seg_ = false;
    has_video_seg_ = false;
    if (segs.empty()) {
        if (err) *err = "Empty segment table";
        return false;
    }

    int32_t expected_start = 0;
    for (const auto& s : segs) {
        if (s.start != expected_start || s.stop <= s.start || s.stop > seq_len) {
            if (err) *err = "Non-contiguous or out-of-bounds segment in build_expanded_mod_spans";
            return false;
        }
        expected_start = s.stop;
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);

        if (kind == H3SegmentKind::Audio) {
            audio_seg_desc_ = s;
            has_audio_seg_ = true;
        } else if (kind == H3SegmentKind::Video) {
            video_seg_desc_ = s;
            has_video_seg_ = true;
        }

        if (kind == H3SegmentKind::Text && text_token_tags != nullptr) {
            const int32_t len = s.stop - s.start;
            if (len != text_len) {
                if (err) *err = "Text segment length mismatch against text_token_tags";
                return false;
            }
            int32_t run_start = 0;
            for (int32_t i = 1; i <= len; ++i) {
                if (i == len || text_token_tags[i] != text_token_tags[run_start]) {
                    const int32_t tag = text_token_tags[run_start];
                    if (tag < 0 || tag > 2) {
                        if (err) *err = "Invalid modality tag in text_token_tags (expected 0..2)";
                        return false;
                    }
                    expanded_spans_.push_back(ExpandedModSpan{
                        s.start + run_start,
                        s.start + i,
                        H3SegmentKind::Text,
                        tag
                    });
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
            expanded_spans_.push_back(ExpandedModSpan{s.start, s.stop, kind, tag});
        }
    }

    if (expected_start != seq_len) {
        if (err) *err = "Segments do not cover full seq_len";
        return false;
    }
    if (!has_video_seg_) {
        if (err) *err = "Segment list missing target Video segment";
        return false;
    }
    return true;
}

void H3Model::fill_step_mod_segments(
    int32_t idx_v,
    int32_t idx_a,
    int32_t idx_vcond,
    int32_t idx_acond,
    ModSegment* dst_segments) const
{
    for (size_t i = 0; i < expanded_spans_.size(); ++i) {
        const auto& sp = expanded_spans_[i];
        int32_t t_idx = idx_v;
        switch (sp.kind) {
            case H3SegmentKind::Text:      t_idx = idx_v; break;
            case H3SegmentKind::Video:     t_idx = idx_v; break;
            case H3SegmentKind::Audio:     t_idx = idx_a; break;
            case H3SegmentKind::CondVideo: t_idx = (idx_vcond >= 0) ? idx_vcond : idx_v; break;
            case H3SegmentKind::RefAudio:  t_idx = (idx_acond >= 0) ? idx_acond : idx_a; break;
        }
        dst_segments[i] = ModSegment{
            sp.start,
            sp.stop,
            t_idx * 3 + sp.tag
        };
    }
}

bool H3Model::capture_backbone_graph(
    GraphRunner& runner,
    bool use_spark,
    float spark_topk,
    std::string* err)
{
    const int32_t n_mod_segs = static_cast<int32_t>(expanded_spans_.size());
    const int32_t spark_sink_kv1 = has_video_seg_ ? ((video_seg_desc_.start + 63) / 64) : 0;
    if (!runner.begin_capture(stream_)) {
        if (err) *err = "GraphRunner::begin_capture failed";
        return false;
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (!blocks_[static_cast<size_t>(l)].forward_body(
                d_h_work_,
                d_mod_segments_,
                n_mod_segs,
                d_cos_,
                d_sin_,
                seq_len_,
                block_ws_[static_cast<size_t>(l)],
                use_spark,
                spark_topk,
                stream_,
                /*q_row_start=*/0,
                /*spark_sink_kv0=*/0,
                spark_sink_kv1)) {
            (void)runner.end_capture_and_instantiate(stream_);
            runner.reset();
            if (err) *err = "H3DiTBlock::forward_body failed during graph capture at layer " + std::to_string(l);
            return false;
        }
    }
    if (!runner.end_capture_and_instantiate(stream_)) {
        if (err) *err = "GraphRunner::end_capture_and_instantiate failed";
        return false;
    }
    return true;
}

bool H3Model::init(
    const H3ModelLoadOptions& opts,
    const H3CondPackage& pkg,
    const H3TimestepSchedule& sched,
    std::string* err)
{
    if (!load_all_weights(opts, err)) {
        return false;
    }

    const auto& dims = non_block_.dims();
    seq_len_ = pkg.seq_len;
    unique_t_count_ = static_cast<int32_t>(sched.unique_t.size());
    text_len_ = pkg.text_len;
    vid_t_ = static_cast<int32_t>(pkg.video_shape[2]);
    vid_h_ = static_cast<int32_t>(pkg.video_shape[3]);
    vid_w_ = static_cast<int32_t>(pkg.video_shape[4]);
    vid_h_pad_ = ((vid_h_ + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
    vid_w_pad_ = ((vid_w_ + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
    vid_tokens_ = (vid_t_ / dims.patch_t) * (vid_h_pad_ / dims.patch_h) * (vid_w_pad_ / dims.patch_w);
    aud_t_ = static_cast<int32_t>(pkg.audio_shape[3]);
    aud_tokens_ = dims.audio_channels * aud_t_;
    video_numel_ = pkg.video_numel;
    audio_numel_ = pkg.audio_numel;

    if (seq_len_ <= 0 || unique_t_count_ <= 0 || sched.step_maps.empty()) {
        if (err) *err = "Invalid seq_len or empty schedule in H3Model::init";
        return false;
    }
    if (!build_expanded_mod_spans(pkg.segments, pkg.text_token_tags, text_len_, seq_len_, err)) {
        return false;
    }
    if ((video_seg_desc_.stop - video_seg_desc_.start) != vid_tokens_) {
        if (err) *err = "Target video segment token length mismatch against video_shape";
        return false;
    }
    if (has_audio_seg_ && (audio_seg_desc_.stop - audio_seg_desc_.start) != aud_tokens_) {
        if (err) *err = "Target audio segment token length mismatch against audio_shape";
        return false;
    }

    // -------------------------------------------------------------------------
    // Step 1: Precompute TimeEmbedder(unique_t) + 50-layer H3AdalnTable BEFORE
    // allocating act_arena_, so the 505 MiB temporary AdaLN DMA buffers never
    // overlap with the multi-GiB 1088p activation arena!
    // -------------------------------------------------------------------------
    const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
    const size_t adaln_bytes = H3AdalnTable::required_bytes(
        cfg_.num_layers, unique_t_count_, n_mod, cfg_.hidden_size) + 4096ull;
    if (!adaln_arena_.init(adaln_bytes)) {
        if (err) *err = "Failed allocating adaln_arena";
        return false;
    }

    if (!io_stage_.init()) {
        if (err) *err = "hipHostMalloc failed for H3Model io_stage_";
        return false;
    }

    std::vector<__hip_bfloat16> h_t_emb_saved(static_cast<size_t>(unique_t_count_) * dims.time_embed_dim);
    {
        const auto t_pre0 = std::chrono::steady_clock::now();
        StaticArena te_temp_arena;
        const size_t te_temp_cap = 32ull * 1024ull * 1024ull;
        if (!te_temp_arena.init(te_temp_cap)) {
            if (err) *err = "Failed allocating te_temp_arena";
            return false;
        }
        auto* d_ut = static_cast<float*>(te_temp_arena.alloc(static_cast<size_t>(unique_t_count_) * sizeof(float), 256));
        auto* d_temb = static_cast<__hip_bfloat16*>(
            te_temp_arena.alloc(static_cast<size_t>(unique_t_count_) * dims.time_embed_dim * sizeof(__hip_bfloat16), 256));
        H3ModulesWorkspace te_ws{};
        if (!non_block_.allocate_workspace(te_temp_arena, unique_t_count_, 1, 1, 1, te_ws, err)) {
            return false;
        }
        if (!io_stage_.h2d(d_ut, sched.unique_t.data(),
                           static_cast<size_t>(unique_t_count_) * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D unique_t failed";
            return false;
        }
        if (!non_block_.forward_time_embedder(blas_, d_ut, unique_t_count_, d_temb, nullptr, te_ws, stream_, err)) {
            return false;
        }
        if (!io_stage_.d2h(h_t_emb_saved.data(), d_temb,
                           h_t_emb_saved.size() * sizeof(__hip_bfloat16), stream_)) {
            if (err) *err = "Failed saving t_emb_all";
            return false;
        }

        H3AdalnPrecomputer precomp;
        precomp.set_pack_threads(4);
        if (!precomp.precompute(model_mmap_, cfg_, d_temb, unique_t_count_,
                                adaln_arena_, adaln_table_, stream_, err)) {
            return false;
        }
        const auto t_pre1 = std::chrono::steady_clock::now();
        adaln_precomp_ms_ = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        update_peak_vram();
    }

    // -------------------------------------------------------------------------
    // Step 2: Compute exact act_arena_ capacity (with union between 50-block
    // workspace and pre/post non-block workspace) and allocate once.
    // -------------------------------------------------------------------------
    int32_t max_vid_patch_tok = vid_tokens_;
    for (const auto& cv : pkg.cond_videos) {
        const int32_t tc = static_cast<int32_t>(cv.shape[2]);
        const int32_t hc = ((static_cast<int32_t>(cv.shape[3]) + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
        const int32_t wc = ((static_cast<int32_t>(cv.shape[4]) + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
        const int32_t nt = (tc / dims.patch_t) * (hc / dims.patch_h) * (wc / dims.patch_w);
        max_vid_patch_tok = std::max(max_vid_patch_tok, nt);
    }
    int32_t max_aud_patch_tok = std::max<int32_t>(aud_tokens_, 1);
    for (const auto& ca : pkg.cond_audios) {
        max_aud_patch_tok = std::max<int32_t>(
            max_aud_patch_tok, dims.audio_channels * static_cast<int32_t>(ca.shape[3]));
    }
    const int32_t alloc_seq_len = std::max(seq_len_, opts.max_seq_len_hint);
    const int32_t alloc_text_len = std::max<int32_t>(std::max(text_len_, opts.max_text_len_hint), 1);

    // Determine static prefix end (all segments before Audio/Video)
    int32_t static_end_row = 0;
    int32_t kv_static_end_row = 0;
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) {
            break;
        }
        static_end_row = s.stop;
    }
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Video) {
            break;
        }
        if (kind == H3SegmentKind::Audio && !opts.lock_audio) {
            break;
        }
        kv_static_end_row = s.stop;
    }
    reuse_rows_ = opts.reuse_kv ? ((kv_static_end_row / 128) * 128) : 0;
    if (reuse_rows_ >= seq_len_) {
        reuse_rows_ = 0;
    }
    kv_cache_valid_ = false;
    kv_layer_elems_ = static_cast<size_t>(reuse_rows_) * 2ull * static_cast<size_t>(cfg_.num_heads) * static_cast<size_t>(cfg_.head_dim);
    kv_layer_bytes_ = kv_layer_elems_ * sizeof(__hip_bfloat16);

    const int32_t half_rot = cfg_.rot_dim / 2;
    const size_t n_mod_segs = expanded_spans_.size();

    const size_t persistent_bytes =
        align256(h_t_emb_saved.size() * sizeof(__hip_bfloat16)) +                       // d_t_emb_all_
        2ull * align256(static_cast<size_t>(seq_len_) * half_rot * sizeof(float)) +     // d_cos_, d_sin_
        align256(static_cast<size_t>(std::max<int32_t>(static_end_row, 1)) * cfg_.hidden_size * sizeof(__hip_bfloat16)) + // d_h_static_
        align256(static_cast<size_t>(alloc_seq_len) * cfg_.hidden_size * sizeof(__hip_bfloat16)) + // d_h_work_
        align256(n_mod_segs * sizeof(ModSegment)) +                                     // d_mod_segments_
        2ull * align256(std::max<size_t>(video_numel_, 1) * sizeof(float)) +            // d_video_in_, d_video_out_
        2ull * align256(std::max<size_t>(audio_numel_, 1) * sizeof(float)) +            // d_audio_in_, d_audio_out_
        (reuse_rows_ > 0 ? (2ull * align256(kv_layer_bytes_)) : 0ull);                  // d_kv_stage_[2]

    // Branch A size (H3BlockWorkspace without adaln_ws)
    const int32_t chunk_s = (opts.mlp_chunk_tokens <= 0 || opts.mlp_chunk_tokens >= alloc_seq_len)
                                ? alloc_seq_len
                                : opts.mlp_chunk_tokens;
    const size_t inner = static_cast<size_t>(cfg_.num_heads) * cfg_.head_dim;
    const size_t ffn = static_cast<size_t>(cfg_.ffn_size);
    const size_t hidden = static_cast<size_t>(cfg_.hidden_size);
    const size_t act_q_bytes = align256(std::max(
        static_cast<size_t>(kernels::tiled_a_padded_rows(alloc_seq_len)) * std::max(hidden, inner),
        static_cast<size_t>(kernels::tiled_a_padded_rows(chunk_s)) * ffn));
    const size_t qkv_bytes     = align256(static_cast<size_t>(alloc_seq_len) * 3 * inner * sizeof(__hip_bfloat16));
    const size_t attn_ws_bytes = align256(kernels::attn_workspace_bytes(alloc_seq_len, cfg_.num_heads, cfg_.head_dim, true));
    const size_t fc1_bytes     = align256(static_cast<size_t>(chunk_s) * 2 * ffn * sizeof(__hip_bfloat16));
    const size_t proj_bytes    = align256(static_cast<size_t>(alloc_seq_len) * hidden * sizeof(__hip_bfloat16));
    const size_t slab0_bytes   = std::max({
        qkv_bytes + std::max(attn_ws_bytes, act_q_bytes),
        fc1_bytes + act_q_bytes,
        proj_bytes + act_q_bytes
    });
    const size_t slab1_bytes   = align256(static_cast<size_t>(alloc_seq_len) * std::max(inner, hidden) * sizeof(__hip_bfloat16));
    const size_t branch_a_bytes = align256(static_cast<size_t>(alloc_seq_len) * sizeof(float)) + slab0_bytes + slab1_bytes + 4096ull;

    // Branch B size (H3ModulesWorkspace + d_video_rows_out_ + d_audio_rows_out_ + init staging)
    const size_t max_patch_tok = static_cast<size_t>(std::max(max_vid_patch_tok, max_aud_patch_tok));
    const size_t l_txt_sz = static_cast<size_t>(alloc_text_len);
    size_t max_init_stage_bytes = align256(static_cast<size_t>(alloc_seq_len) * 3 * sizeof(double));
    max_init_stage_bytes = std::max(max_init_stage_bytes,
        align256(l_txt_sz * static_cast<size_t>(std::max(dims.text_dim, dims.hidden_size)) * sizeof(__hip_bfloat16)));
    for (const auto& cv : pkg.cond_videos) {
        max_init_stage_bytes = std::max(max_init_stage_bytes, align256(cv.numel * sizeof(float)));
    }
    for (const auto& ca : pkg.cond_audios) {
        max_init_stage_bytes = std::max(max_init_stage_bytes, align256(ca.numel * sizeof(float)));
    }
    const size_t branch_b_bytes =
        align256(static_cast<size_t>(unique_t_count_) * (dims.time_freq_dim + dims.time_hidden_dim + dims.time_embed_dim) * sizeof(float)) +
        align256(l_txt_sz * (2 * hidden + 4 * inner + 3 * ffn) * sizeof(__hip_bfloat16)) +
        align256(max_patch_tok * static_cast<size_t>(std::max(dims.video_patch_dim, dims.audio_patch_dim)) * sizeof(float)) +
        align256(max_patch_tok * hidden * sizeof(float)) +
        align256(static_cast<size_t>(unique_t_count_) * (dims.time_embed_dim + dims.final_modalities * 2 * hidden) * sizeof(__hip_bfloat16)) +
        align256(static_cast<size_t>(vid_tokens_) * dims.video_patch_dim * sizeof(float)) +
        align256(static_cast<size_t>(max_aud_patch_tok) * std::max(1, dims.audio_patch_dim) * sizeof(float)) +
        max_init_stage_bytes +
        (8ull * 1024ull * 1024ull);

    const size_t act_cap = persistent_bytes + std::max(branch_a_bytes, branch_b_bytes) + (16ull * 1024ull * 1024ull);
    if (!act_arena_.init(act_cap)) {
        if (err) {
            *err = "Failed allocating act_arena (" +
                   std::to_string(act_cap / (1024ull * 1024ull)) + " MiB)";
        }
        return false;
    }

    // Carve persistent buffers
    d_t_emb_all_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(h_t_emb_saved.size() * sizeof(__hip_bfloat16), 256));
    d_cos_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
    d_sin_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * half_rot * sizeof(float), 256));
    d_h_static_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(std::max<int32_t>(static_end_row, 1)) * hidden * sizeof(__hip_bfloat16), 256));
    d_h_work_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(alloc_seq_len) * hidden * sizeof(__hip_bfloat16), 256));
    d_mod_segments_ = static_cast<ModSegment*>(
        act_arena_.alloc(n_mod_segs * sizeof(ModSegment), 256));
    d_video_in_  = static_cast<float*>(act_arena_.alloc(std::max<size_t>(video_numel_, 1) * sizeof(float), 256));
    d_video_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(video_numel_, 1) * sizeof(float), 256));
    d_audio_in_  = static_cast<float*>(act_arena_.alloc(std::max<size_t>(audio_numel_, 1) * sizeof(float), 256));
    d_audio_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(audio_numel_, 1) * sizeof(float), 256));

    if (!d_t_emb_all_ || !d_cos_ || !d_sin_ || !d_h_static_ || !d_h_work_ ||
        !d_mod_segments_ || !d_video_in_ || !d_video_out_ || !d_audio_in_ || !d_audio_out_) {
        if (err) *err = "act_arena OOM carving persistent session buffers";
        return false;
    }
    if (reuse_rows_ > 0) {
        d_kv_stage_[0] = static_cast<__hip_bfloat16*>(act_arena_.alloc(kv_layer_bytes_, 256));
        d_kv_stage_[1] = static_cast<__hip_bfloat16*>(act_arena_.alloc(kv_layer_bytes_, 256));
        if (!d_kv_stage_[0] || !d_kv_stage_[1]) {
            if (err) *err = "act_arena OOM carving d_kv_stage_[2]";
            return false;
        }
        const size_t total_host_kv_bytes = static_cast<size_t>(cfg_.num_layers) * kv_layer_bytes_;
        if (hipHostMalloc(reinterpret_cast<void**>(&h_static_kv_), total_host_kv_bytes) != hipSuccess) {
            if (err) *err = "hipHostMalloc failed for h_static_kv_";
            return false;
        }
        if (hipStreamCreateWithFlags(&kv_dma_stream_, hipStreamNonBlocking) != hipSuccess) {
            if (err) *err = "hipStreamCreateWithFlags failed for kv_dma_stream_";
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (hipEventCreateWithFlags(&kv_event_a_[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&kv_event_b_[i], hipEventDisableTiming) != hipSuccess) {
                if (err) *err = "hipEventCreateWithFlags failed for static KV events";
                return false;
            }
        }
        std::printf("[H3Model] P1-E Static KV Reuse enabled: static_end=%d, reuse_rows=%d (%.2f%% of S=%d), "
                    "host_pinned=%.2f MiB, dev_stage=2x%.2f MiB\n",
                    kv_static_end_row, reuse_rows_,
                    100.0 * static_cast<double>(reuse_rows_) / static_cast<double>(seq_len_), seq_len_,
                    static_cast<double>(total_host_kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(kv_layer_bytes_) / (1024.0 * 1024.0));
    }

    // Union Branch A (H3BlockWorkspace) and Branch B (H3ModulesWorkspace + rows_out)
    const size_t union_mark = act_arena_.mark();
    H3BlockWorkspace shared_bws{};
    if (!blocks_[0].allocate_workspace(
            act_arena_, alloc_seq_len, unique_t_count_, shared_bws, err,
            opts.mlp_chunk_tokens, /*alloc_adaln_ws=*/false)) {
        return false;
    }
    const size_t end_branch_a = act_arena_.mark();

    act_arena_.reset(union_mark);
    if (!non_block_.allocate_workspace(
            act_arena_, unique_t_count_, alloc_text_len,
            max_vid_patch_tok, max_aud_patch_tok, mod_ws_, err)) {
        return false;
    }
    d_video_rows_out_ = static_cast<float*>(
        act_arena_.alloc(static_cast<size_t>(vid_tokens_) * dims.video_patch_dim * sizeof(float), 256));
    d_audio_rows_out_ = static_cast<float*>(
        act_arena_.alloc(static_cast<size_t>(max_aud_patch_tok) * std::max(1, dims.audio_patch_dim) * sizeof(float), 256));
    if (!d_video_rows_out_ || !d_audio_rows_out_) {
        if (err) *err = "act_arena OOM carving FinalLayer row output buffers";
        return false;
    }
    const size_t stage_mark = act_arena_.mark();

    // Bind each layer's precomputed AdaLN modulation pointers
    block_ws_.assign(static_cast<size_t>(cfg_.num_layers), shared_bws);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        adaln_table_.bind_layer_to_workspace(l, block_ws_[static_cast<size_t>(l)]);
    }

    if (hipHostMalloc(reinterpret_cast<void**>(&h_mod_segments_pinned_),
                      n_mod_segs * sizeof(ModSegment)) != hipSuccess) {
        if (err) *err = "hipHostMalloc failed for h_mod_segments_pinned_";
        return false;
    }

    // -------------------------------------------------------------------------
    // Step 3: One-time precompute of t_emb upload, 3-axis RoPE cos/sin,
    // TokenRefiner(text_embeds), and cond_videos PatchEmbed into d_h_static_.
    // -------------------------------------------------------------------------
    if (!io_stage_.h2d(d_t_emb_all_, h_t_emb_saved.data(),
                       h_t_emb_saved.size() * sizeof(__hip_bfloat16), stream_)) {
        if (err) *err = "Pinned H2D d_t_emb_all_ failed";
        return false;
    }

    // 3a. 3-axis RoPE cos/sin from position_ids [S, 3] F64
    {
        act_arena_.reset(stage_mark);
        auto* d_pos = static_cast<double*>(act_arena_.alloc(static_cast<size_t>(seq_len_) * 3 * sizeof(double), 256));
        if (!d_pos) {
            if (err) *err = "act_arena OOM staging position_ids";
            return false;
        }
        if (!io_stage_.h2d(d_pos, pkg.position_ids, static_cast<size_t>(seq_len_) * 3 * sizeof(double), stream_)) {
            if (err) *err = "Pinned H2D position_ids failed";
            return false;
        }
        if (!non_block_.forward_rope_from_f64(d_pos, seq_len_, d_cos_, d_sin_, stream_)) {
            if (err) *err = "forward_rope_from_f64 failed";
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize after RoPE failed";
            return false;
        }
    }

    // 3b. Populate static prefix segments (Text + CondVideo)
    for (const auto& s : pkg.segments) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        if (kind == H3SegmentKind::Audio || kind == H3SegmentKind::Video) {
            continue;
        }
        __hip_bfloat16* dst_seg = d_h_static_ + static_cast<size_t>(s.start) * hidden;
        act_arena_.reset(stage_mark);

        if (kind == H3SegmentKind::Text) {
            const int32_t seg_len = s.stop - s.start;
            if (pkg.text_dim == dims.text_dim) {
                auto* d_txt_in = static_cast<__hip_bfloat16*>(
                    act_arena_.alloc(static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), 256));
                if (!d_txt_in) {
                    if (err) *err = "act_arena OOM staging text_embeds";
                    return false;
                }
                if (!io_stage_.h2d(d_txt_in, pkg.text_embeds,
                                   static_cast<size_t>(seg_len) * dims.text_dim * sizeof(__hip_bfloat16), stream_)) {
                    if (err) *err = "Pinned H2D text_embeds failed";
                    return false;
                }
                if (!non_block_.forward_token_refiner(blas_, d_txt_in, seg_len, dst_seg, mod_ws_, stream_, err)) {
                    return false;
                }
            } else if (pkg.text_dim == dims.hidden_size) {
                if (!io_stage_.h2d(dst_seg, pkg.text_embeds,
                                   static_cast<size_t>(seg_len) * hidden * sizeof(__hip_bfloat16), stream_)) {
                    if (err) *err = "Pinned H2D pre-refined text_embeds failed";
                    return false;
                }
            } else {
                if (err) *err = "Unsupported pkg.text_dim";
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after TokenRefiner failed";
                return false;
            }
        } else if (kind == H3SegmentKind::CondVideo) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= pkg.cond_videos.size()) {
                if (err) *err = "CondVideo sub_index out of range";
                return false;
            }
            const auto& cv = pkg.cond_videos[static_cast<size_t>(s.sub_index)];
            // ComfyUI model.py:575-601 visual_cond_noise_aug = 0.999f (restarting RNG per cond_video)
            std::mt19937_64 rng(static_cast<uint64_t>(pkg.meta.seed));
            std::normal_distribution<float> ndist(0.0f, 1.0f);
            std::vector<float> aug_cv(cv.numel);
            constexpr float kAug = VISUAL_COND_TIMESTEP; // 0.999f
            constexpr float kNoiseScale = 1.0f - kAug;   // 0.001f
            for (size_t i = 0; i < cv.numel; ++i) {
                aug_cv[i] = kAug * cv.data[i] + kNoiseScale * ndist(rng);
            }
            auto* d_cv = static_cast<float*>(act_arena_.alloc(cv.numel * sizeof(float), 256));
            if (!d_cv) {
                if (err) *err = "act_arena OOM staging cond_video";
                return false;
            }
            if (!io_stage_.h2d(d_cv, aug_cv.data(), cv.numel * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D cond_video failed";
                return false;
            }
            if (!non_block_.forward_video_patch_embed(
                    blas_, d_cv,
                    static_cast<int32_t>(cv.shape[2]),
                    static_cast<int32_t>(cv.shape[3]),
                    static_cast<int32_t>(cv.shape[4]),
                    dst_seg, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after CondVideo PatchEmbed failed";
                return false;
            }
        } else if (kind == H3SegmentKind::RefAudio) {
            if (s.sub_index < 0 || static_cast<size_t>(s.sub_index) >= pkg.cond_audios.size()) {
                if (err) *err = "RefAudio segment sub_index out of range";
                return false;
            }
            const auto& ca = pkg.cond_audios[static_cast<size_t>(s.sub_index)];
            auto* d_ca = static_cast<float*>(act_arena_.alloc(ca.numel * sizeof(float), 256));
            if (!d_ca) {
                if (err) *err = "act_arena OOM staging cond_audio";
                return false;
            }
            if (!io_stage_.h2d(d_ca, ca.data, ca.numel * sizeof(float), stream_)) {
                if (err) *err = "Pinned H2D cond_audio failed";
                return false;
            }
            if (!non_block_.forward_audio_patch_embed(
                    blas_, d_ca,
                    static_cast<int32_t>(ca.shape[3]),
                    dst_seg, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                if (err) *err = "hipStreamSynchronize after RefAudio PatchEmbed failed";
                return false;
            }
        } else {
            if (err) *err = "Unsupported static segment kind in H3Model::init";
            return false;
        }
    }

    // Finalize act_arena_ high-water mark across both branches
    act_arena_.reset(std::max(end_branch_a, stage_mark));

    // Seed d_mod_segments_ with step 0 mapping and capture Dense + Spark 50-layer HIP Graphs
    {
        const auto& m0 = sched.step_maps[0];
        fill_step_mod_segments(m0.idx_v, m0.idx_a, m0.idx_vcond, m0.idx_acond, h_mod_segments_pinned_);
        if (hipMemcpyAsync(d_mod_segments_, h_mod_segments_pinned_,
                           n_mod_segs * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemsetAsync(d_h_work_, 0, static_cast<size_t>(seq_len_) * hidden * sizeof(__hip_bfloat16), stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            if (err) *err = "Failed initializing buffers prior to HIP Graph capture";
            return false;
        }
    }

    const float init_topk = (pkg.meta.spark_topk > 0.0f && pkg.meta.spark_topk <= 1.0f)
                                ? pkg.meta.spark_topk
                                : 0.20f;
    if (reuse_rows_ == 0) {
        if (!capture_backbone_graph(graph_dense_, /*use_spark=*/false, init_topk, err)) {
            return false;
        }
        if (!capture_backbone_graph(graph_spark_, /*use_spark=*/true, init_topk, err)) {
            return false;
        }
        captured_spark_topk_ = init_topk;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize after H3Model::init failed";
        return false;
    }

    update_peak_vram();
    session_ready_ = true;
    return true;
}

bool H3Model::run_step(
    const H3StepContext& ctx,
    const float* video_x_host,
    const float* audio_x_host,
    float* v_pred_video_host,
    float* v_pred_audio_host,
    std::string* err)
{
    if (!session_ready_) {
        if (err) *err = "H3Model::run_step called before init()";
        return false;
    }
    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const size_t n_mod_segs = expanded_spans_.size();

    const bool allow_kv_reuse = !uncond_.ready;
    const bool use_kv_reuse_step = allow_kv_reuse && (reuse_rows_ > 0) && kv_cache_valid_ && ctx.reuse_kv;
    const bool populate_kv_cache_step = allow_kv_reuse && (reuse_rows_ > 0) && !kv_cache_valid_;

    // If CLI overrode spark_topk to a different value than captured in init, re-instantiate once
    if (reuse_rows_ == 0 && ctx.use_spark && std::abs(ctx.spark_topk - captured_spark_topk_) > 1e-6f) {
        if (!capture_backbone_graph(graph_spark_, /*use_spark=*/true, ctx.spark_topk, err)) {
            return false;
        }
        captured_spark_topk_ = ctx.spark_topk;
    }

    // Pre-kick async H2D prefetch for layers 0 & 1 on kv_dma_stream_ so layer 0 has zero cold-start DMA stall
    if (use_kv_reuse_step) {
        const int init_prefetch = std::min(2, cfg_.num_layers);
        for (int p = 0; p < init_prefetch; ++p) {
            if (hipMemcpyAsync(d_kv_stage_[p],
                               h_static_kv_ + static_cast<size_t>(p) * kv_layer_elems_,
                               kv_layer_bytes_,
                               hipMemcpyHostToDevice,
                               kv_dma_stream_) != hipSuccess ||
                hipEventRecord(kv_event_a_[p], kv_dma_stream_) != hipSuccess) {
                if (err) *err = "Initial async static KV H2D prefetch failed";
                return false;
            }
        }
    }

    // 1. Restore static prefix segments (text + cond_videos) into d_h_work_
    int32_t static_end_row = 0;
    for (const auto& sp : expanded_spans_) {
        if (sp.kind == H3SegmentKind::Audio || sp.kind == H3SegmentKind::Video) {
            break;
        }
        static_end_row = sp.stop;
    }
    const int32_t copy_start = use_kv_reuse_step ? std::min(reuse_rows_, static_end_row) : 0;
    if (static_end_row > copy_start) {
        if (hipMemcpyAsync(d_h_work_ + static_cast<size_t>(copy_start) * hidden,
                           d_h_static_ + static_cast<size_t>(copy_start) * hidden,
                           static_cast<size_t>(static_end_row - copy_start) * hidden * sizeof(__hip_bfloat16),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            if (err) *err = "hipMemcpyAsync static prefix D2D failed";
            return false;
        }
    }

    // 2. Dynamic Audio PatchEmbed -> d_h_work_[audio_seg]
    if (has_audio_seg_ && audio_numel_ > 0 && audio_x_host != nullptr) {
        if (!io_stage_.h2d(d_audio_in_, audio_x_host, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned H2D audio_x failed";
            return false;
        }
        __hip_bfloat16* dst_aud = d_h_work_ + static_cast<size_t>(audio_seg_desc_.start) * hidden;
        if (!non_block_.forward_audio_patch_embed(
                blas_, d_audio_in_, aud_t_, dst_aud, nullptr, nullptr, mod_ws_, stream_, err)) {
            return false;
        }
    }

    // 3. Dynamic Video PatchEmbed -> d_h_work_[video_seg]
    if (!io_stage_.h2d(d_video_in_, video_x_host, video_numel_ * sizeof(float), stream_)) {
        if (err) *err = "Pinned H2D video_x failed";
        return false;
    }
    __hip_bfloat16* dst_vid = d_h_work_ + static_cast<size_t>(video_seg_desc_.start) * hidden;
    if (!non_block_.forward_video_patch_embed(
            blas_, d_video_in_, vid_t_, vid_h_, vid_w_, dst_vid, nullptr, nullptr, mod_ws_, stream_, err)) {
        return false;
    }

    // 4. Update per-step ModSegment mod_row table on device
    fill_step_mod_segments(ctx.tmap.idx_v, ctx.tmap.idx_a, ctx.tmap.idx_vcond, ctx.tmap.idx_acond, h_mod_segments_pinned_);
    if (hipMemcpyAsync(d_mod_segments_, h_mod_segments_pinned_,
                       n_mod_segs * sizeof(ModSegment), hipMemcpyHostToDevice, stream_) != hipSuccess) {
        if (err) *err = "hipMemcpyAsync ModSegment table failed";
        return false;
    }

    // 5. Execute 50-layer DiTBlock backbone
    const int32_t spark_sink_kv1 = has_video_seg_ ? ((video_seg_desc_.start + 63) / 64) : 0;
    if (populate_kv_cache_step) {
        const int32_t n_mod_segs_i32 = static_cast<int32_t>(n_mod_segs);
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const int slot = l & 1;
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work_, d_mod_segments_, n_mod_segs_i32,
                    d_cos_, d_sin_, seq_len_, ws, stream_, /*q_row_start=*/0)) {
                if (err) *err = "forward_qkv_rope failed at step 0 layer " + std::to_string(l);
                return false;
            }
            if (l >= 2) {
                if (hipStreamWaitEvent(stream_, kv_event_b_[slot], 0) != hipSuccess) {
                    if (err) *err = "hipStreamWaitEvent kv_event_b_ failed in step 0";
                    return false;
                }
            }
            launch_pack_kv_prefix_bf16(ws.qkv_bf16, d_kv_stage_[slot], reuse_rows_, inner, stream_);
            if (hipEventRecord(kv_event_a_[slot], stream_) != hipSuccess ||
                hipStreamWaitEvent(kv_dma_stream_, kv_event_a_[slot], 0) != hipSuccess ||
                hipMemcpyAsync(h_static_kv_ + static_cast<size_t>(l) * kv_layer_elems_,
                               d_kv_stage_[slot],
                               kv_layer_bytes_,
                               hipMemcpyDeviceToHost,
                               kv_dma_stream_) != hipSuccess ||
                hipEventRecord(kv_event_b_[slot], kv_dma_stream_) != hipSuccess) {
                if (err) *err = "Async static KV D2H cache population failed at layer " + std::to_string(l);
                return false;
            }
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work_, d_mod_segments_, n_mod_segs_i32,
                    seq_len_, ws, ctx.use_spark, ctx.spark_topk, stream_, /*q_row_start=*/0,
                    /*spark_sink_kv0=*/0, spark_sink_kv1)) {
                if (err) *err = "forward_attn_mlp failed at step 0 layer " + std::to_string(l);
                return false;
            }
        }
        for (int s = 0; s < std::min(2, cfg_.num_layers); ++s) {
            if (hipStreamWaitEvent(stream_, kv_event_b_[s], 0) != hipSuccess) {
                if (err) *err = "hipStreamWaitEvent final D2H join failed at step 0";
                return false;
            }
        }
        kv_cache_valid_ = true;
    } else if (use_kv_reuse_step) {
        const int32_t n_mod_segs_i32 = static_cast<int32_t>(n_mod_segs);
        const int32_t inner = cfg_.num_heads * cfg_.head_dim;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const int slot = l & 1;
            const auto& ws = block_ws_[static_cast<size_t>(l)];
            if (!blocks_[static_cast<size_t>(l)].forward_qkv_rope(
                    d_h_work_, d_mod_segments_, n_mod_segs_i32,
                    d_cos_, d_sin_, seq_len_, ws, stream_, reuse_rows_)) {
                if (err) *err = "forward_qkv_rope failed at layer " + std::to_string(l);
                return false;
            }
            if (hipStreamWaitEvent(stream_, kv_event_a_[slot], 0) != hipSuccess) {
                if (err) *err = "hipStreamWaitEvent kv_event_a_ failed at layer " + std::to_string(l);
                return false;
            }
            launch_unpack_kv_prefix_bf16(d_kv_stage_[slot], ws.qkv_bf16, reuse_rows_, inner, stream_);
            if (l + 2 < cfg_.num_layers) {
                if (hipEventRecord(kv_event_b_[slot], stream_) != hipSuccess ||
                    hipStreamWaitEvent(kv_dma_stream_, kv_event_b_[slot], 0) != hipSuccess ||
                    hipMemcpyAsync(d_kv_stage_[slot],
                                   h_static_kv_ + static_cast<size_t>(l + 2) * kv_layer_elems_,
                                   kv_layer_bytes_,
                                   hipMemcpyHostToDevice,
                                   kv_dma_stream_) != hipSuccess ||
                    hipEventRecord(kv_event_a_[slot], kv_dma_stream_) != hipSuccess) {
                    if (err) *err = "Async static KV H2D prefetch failed for layer " + std::to_string(l + 2);
                    return false;
                }
            }
            if (!blocks_[static_cast<size_t>(l)].forward_attn_mlp(
                    d_h_work_, d_mod_segments_, n_mod_segs_i32,
                    seq_len_, ws, ctx.use_spark, ctx.spark_topk, stream_, reuse_rows_,
                    /*spark_sink_kv0=*/0, spark_sink_kv1)) {
                if (err) *err = "forward_attn_mlp failed at layer " + std::to_string(l);
                return false;
            }
        }
    } else if (reuse_rows_ > 0) {
        const int32_t n_mod_segs_i32 = static_cast<int32_t>(n_mod_segs);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (!blocks_[static_cast<size_t>(l)].forward_body(
                    d_h_work_, d_mod_segments_, n_mod_segs_i32,
                    d_cos_, d_sin_, seq_len_, block_ws_[static_cast<size_t>(l)],
                    ctx.use_spark, ctx.spark_topk, stream_, /*q_row_start=*/0,
                    /*spark_sink_kv0=*/0, spark_sink_kv1)) {
                if (err) *err = "forward_body failed at layer " + std::to_string(l);
                return false;
            }
        }
    } else {
        const GraphRunner& active_graph = ctx.use_spark ? graph_spark_ : graph_dense_;
        if (!active_graph.launch(stream_)) {
            if (err) *err = "HIP Graph launch failed in H3Model::run_step";
            return false;
        }
    }

    // 6. FinalLayer (FP32 island) + unpatchify/unpack (-out velocity convention)
    const ModSegment final_vid_seg{video_seg_desc_.start, video_seg_desc_.stop, ctx.tmap.idx_v};
    const bool need_audio_vel = has_audio_seg_ && !ctx.lock_audio && v_pred_audio_host != nullptr && audio_numel_ > 0;
    const ModSegment final_aud_seg{audio_seg_desc_.start, audio_seg_desc_.stop, ctx.tmap.idx_a};

    if (!non_block_.forward_final_layer(
            blas_,
            d_h_work_,
            d_t_emb_all_,
            unique_t_count_,
            final_vid_seg,
            d_video_rows_out_,
            need_audio_vel ? &final_aud_seg : nullptr,
            need_audio_vel ? d_audio_rows_out_ : nullptr,
            mod_ws_,
            stream_,
            err)) {
        return false;
    }

    launch_unpatchify_video_f32(
        d_video_rows_out_,
        d_video_out_,
        dims.video_channels,
        vid_t_ / dims.patch_t,
        vid_h_pad_ / dims.patch_h,
        vid_w_pad_ / dims.patch_w,
        dims.patch_t,
        dims.patch_h,
        dims.patch_w,
        vid_t_,
        vid_h_,
        vid_w_,
        /*negate_output=*/true,
        stream_);

    if (!io_stage_.d2h(v_pred_video_host, d_video_out_, video_numel_ * sizeof(float), stream_)) {
        if (err) *err = "Pinned D2H v_pred_video failed";
        return false;
    }

    if (need_audio_vel) {
        launch_unpack_audio_f32(
            d_audio_rows_out_,
            d_audio_out_,
            dims.audio_patch_dim,
            dims.audio_channels,
            aud_t_,
            /*negate_output=*/true,
            stream_);
        if (!io_stage_.d2h(v_pred_audio_host, d_audio_out_, audio_numel_ * sizeof(float), stream_)) {
            if (err) *err = "Pinned D2H v_pred_audio failed";
            return false;
        }
    }

    if (hipStreamSynchronize(stream_) != hipSuccess) {
        if (err) *err = "hipStreamSynchronize failed at end of H3Model::run_step";
        return false;
    }
    update_peak_vram();
    return true;
}

bool H3Model::sample_e2e(
    H3DualPassScheduleConfig sample_cfg,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    const KeyframeReinjectEngine* reinject_engine,
    int32_t* out_model_evals,
    std::string* err)
{
    if (sample_cfg.cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
    }
    return sample_mode_runtime(
        sample_cfg, t_sched,
        video_noise, video_init, video_out,
        audio_noise, audio_init, audio_out,
        reinject_engine, out_model_evals, nullptr, nullptr, err);
}

bool H3Model::sample_e2e(
    H3SampleConfig sample_cfg,
    float cfg_scale,
    const H3TimestepSchedule& t_sched,
    const float* video_noise,
    const float* video_init,
    float* video_out,
    const float* audio_noise,
    const float* audio_init,
    float* audio_out,
    std::string* err)
{
    if (cfg_scale > 1.0f) {
        sample_cfg.reuse_kv = false;
    }
    H3DualPassScheduleConfig dual_cfg{};
    dual_cfg.steps = sample_cfg.steps;
    dual_cfg.denoise = sample_cfg.denoise;
    dual_cfg.cfg_scale = cfg_scale;
    dual_cfg.shift_v = sample_cfg.shift_v;
    dual_cfg.shift_a = sample_cfg.shift_a;
    dual_cfg.dense_steps = sample_cfg.dense_steps;
    dual_cfg.spark_topk = sample_cfg.spark_topk;
    dual_cfg.lock_audio = sample_cfg.lock_audio;
    dual_cfg.reuse_kv = sample_cfg.reuse_kv;
    if (dual_cfg.cfg_scale > 1.0f) {
        dual_cfg.reuse_kv = false;
    }
    return sample_mode_runtime(
        dual_cfg, t_sched,
        video_noise, video_init, video_out,
        audio_noise, audio_init, audio_out,
        nullptr, nullptr, nullptr, nullptr, err);
}

bool H3Model::run_single_step_oracle(
    const H3OracleStepInputs& in,
    bool use_spark,
    float spark_topk,
    bool use_hip_graph,
    H3OracleStepOutputs& out,
    std::string* err)
{
    if (!weights_loaded_) {
        if (err) *err = "run_single_step_oracle requires init_weights_only() first";
        return false;
    }
    const auto& dims = non_block_.dims();
    const int32_t hidden = dims.hidden_size;
    const int32_t half_rot = cfg_.rot_dim / 2;
    const int32_t vid_h_pad = ((in.vid_h + dims.patch_h - 1) / dims.patch_h) * dims.patch_h;
    const int32_t vid_w_pad = ((in.vid_w + dims.patch_w - 1) / dims.patch_w) * dims.patch_w;
    const int32_t vid_tokens = (in.vid_t / dims.patch_t) * (vid_h_pad / dims.patch_h) * (vid_w_pad / dims.patch_w);
    const int32_t aud_tokens = dims.audio_channels * in.aud_t;
    const size_t vid_numel = static_cast<size_t>(dims.video_channels) * in.vid_t * in.vid_h * in.vid_w;
    const size_t aud_numel = static_cast<size_t>(dims.audio_patch_dim) * dims.audio_channels * in.aud_t;

    std::vector<H3SegmentDesc> seg_vec(in.segments, in.segments + in.num_segments);
    if (!build_expanded_mod_spans(seg_vec, in.text_token_tags, in.text_len, in.seq_len, err)) {
        return false;
    }
    seq_len_ = in.seq_len;
    unique_t_count_ = in.num_unique_t;

    // Allocate adaln_arena_ & precompute 50-layer table if not already computed for these unique_t
    adaln_arena_.release();
    adaln_table_ = H3AdalnTable{};
    const int32_t n_mod = cfg_.adaln_is_pruned ? 3 : (cfg_.adaln_out_features / (6 * cfg_.hidden_size));
    if (!adaln_arena_.init(H3AdalnTable::required_bytes(cfg_.num_layers, in.num_unique_t, n_mod, hidden) + 4096ull)) {
        if (err) *err = "Failed allocating adaln_arena in run_single_step_oracle";
        return false;
    }

    act_arena_.release();
    if (!act_arena_.init(1024ull * 1024ull * 1024ull)) {
        if (err) *err = "Failed allocating 1 GiB act_arena in run_single_step_oracle";
        return false;
    }

    auto* d_ut = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.num_unique_t) * sizeof(float), 256));
    d_t_emb_all_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.num_unique_t) * dims.time_embed_dim * sizeof(__hip_bfloat16), 256));
    d_cos_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * half_rot * sizeof(float), 256));
    d_sin_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * half_rot * sizeof(float), 256));
    d_h_work_ = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.seq_len) * hidden * sizeof(__hip_bfloat16), 256));
    d_mod_segments_ = static_cast<ModSegment*>(
        act_arena_.alloc(expanded_spans_.size() * sizeof(ModSegment), 256));
    auto* d_pos = static_cast<double*>(act_arena_.alloc(static_cast<size_t>(in.seq_len) * 3 * sizeof(double), 256));
    auto* d_txt_in = static_cast<__hip_bfloat16*>(
        act_arena_.alloc(static_cast<size_t>(in.text_len) * in.text_dim * sizeof(__hip_bfloat16), 256));
    d_video_in_ = static_cast<float*>(act_arena_.alloc(vid_numel * sizeof(float), 256));
    d_audio_in_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(aud_numel, 1) * sizeof(float), 256));
    d_video_rows_out_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>(vid_tokens) * dims.video_patch_dim * sizeof(float), 256));
    d_audio_rows_out_ = static_cast<float*>(act_arena_.alloc(static_cast<size_t>( std::max<int32_t>(aud_tokens, 1) ) * dims.audio_patch_dim * sizeof(float), 256));
    d_video_out_ = static_cast<float*>(act_arena_.alloc(vid_numel * sizeof(float), 256));
    d_audio_out_ = static_cast<float*>(act_arena_.alloc(std::max<size_t>(aud_numel, 1) * sizeof(float), 256));

    if (!non_block_.allocate_workspace(
            act_arena_, in.num_unique_t, in.text_len, vid_tokens, std::max<int32_t>(aud_tokens, 1), mod_ws_, err)) {
        return false;
    }
    H3BlockWorkspace shared_bws{};
    if (!blocks_[0].allocate_workspace(
            act_arena_, in.seq_len, in.num_unique_t, shared_bws, err,
            opts_.mlp_chunk_tokens, /*alloc_adaln_ws=*/false)) {
        return false;
    }

    // 1. TimeEmbedder + 50-layer AdaLN Precompute
    (void)hipMemcpyAsync(d_ut, in.unique_t, static_cast<size_t>(in.num_unique_t) * sizeof(float), hipMemcpyHostToDevice, stream_);
    if (!non_block_.forward_time_embedder(blas_, d_ut, in.num_unique_t, d_t_emb_all_, nullptr, mod_ws_, stream_, err)) {
        return false;
    }
    (void)hipStreamSynchronize(stream_);

    out.t_emb.resize(static_cast<size_t>(in.num_unique_t) * dims.time_embed_dim);
    (void)hipMemcpy(out.t_emb.data(), d_t_emb_all_, out.t_emb.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    H3AdalnPrecomputer precomp;
    precomp.set_pack_threads(4);
    if (!precomp.precompute(model_mmap_, cfg_, d_t_emb_all_, in.num_unique_t, adaln_arena_, adaln_table_, stream_, err)) {
        return false;
    }
    adaln_precomp_ms_ = precomp.last_stats().total_wall_ms;

    block_ws_.assign(static_cast<size_t>(cfg_.num_layers), shared_bws);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        adaln_table_.bind_layer_to_workspace(l, block_ws_[static_cast<size_t>(l)]);
    }

    // 2. TokenRefiner + PatchEmbed + RoPE
    (void)hipMemcpyAsync(d_pos, in.position_ids, static_cast<size_t>(in.seq_len) * 3 * sizeof(double), hipMemcpyHostToDevice, stream_);
    if (!non_block_.forward_rope_from_f64(d_pos, in.seq_len, d_cos_, d_sin_, stream_)) {
        if (err) *err = "forward_rope_from_f64 failed";
        return false;
    }

    for (const auto& s : seg_vec) {
        const auto kind = static_cast<H3SegmentKind>(s.kind_code);
        __hip_bfloat16* dst = d_h_work_ + static_cast<size_t>(s.start) * hidden;
        if (kind == H3SegmentKind::Text) {
            (void)hipMemcpyAsync(d_txt_in, in.text_embeds,
                                 static_cast<size_t>(in.text_len) * in.text_dim * sizeof(__hip_bfloat16),
                                 hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_token_refiner(blas_, d_txt_in, in.text_len, dst, mod_ws_, stream_, err)) {
                return false;
            }
            out.h_after_refiner.resize(static_cast<size_t>(in.text_len) * hidden);
            (void)hipMemcpyAsync(out.h_after_refiner.data(), dst,
                                 out.h_after_refiner.size() * sizeof(__hip_bfloat16),
                                 hipMemcpyDeviceToHost, stream_);
        } else if (kind == H3SegmentKind::Audio) {
            (void)hipMemcpyAsync(d_audio_in_, in.x_audio, aud_numel * sizeof(float), hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_audio_patch_embed(blas_, d_audio_in_, in.aud_t, dst, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
        } else if (kind == H3SegmentKind::Video) {
            (void)hipMemcpyAsync(d_video_in_, in.x_video, vid_numel * sizeof(float), hipMemcpyHostToDevice, stream_);
            if (!non_block_.forward_video_patch_embed(
                    blas_, d_video_in_, in.vid_t, in.vid_h, in.vid_w, dst, nullptr, nullptr, mod_ws_, stream_, err)) {
                return false;
            }
        }
    }

    std::vector<ModSegment> h_mod_segs(expanded_spans_.size());
    fill_step_mod_segments(in.idx_v, in.idx_a, in.idx_vcond, in.idx_acond, h_mod_segs.data());
    (void)hipMemcpyAsync(d_mod_segments_, h_mod_segs.data(), h_mod_segs.size() * sizeof(ModSegment), hipMemcpyHostToDevice, stream_);
    (void)hipStreamSynchronize(stream_);

    out.h_packed_in.resize(static_cast<size_t>(in.seq_len) * hidden);
    (void)hipMemcpy(out.h_packed_in.data(), d_h_work_, out.h_packed_in.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    // 3. 50-layer DiTBlock forward (Eager or HIP Graph)
    if (use_hip_graph) {
        GraphRunner g;
        // Save packed_in first because capture does not execute, only launch executes
        if (!capture_backbone_graph(g, use_spark, spark_topk, err)) {
            return false;
        }
        if (!g.launch(stream_)) {
            if (err) *err = "GraphRunner::launch failed in run_single_step_oracle";
            return false;
        }
    } else {
        const int32_t n_mod_segs = static_cast<int32_t>(expanded_spans_.size());
        const int32_t spark_sink_kv1 = has_video_seg_ ? ((video_seg_desc_.start + 63) / 64) : 0;
        const size_t layer_elems = static_cast<size_t>(in.seq_len) * hidden;
        out.h_layers.resize(static_cast<size_t>(cfg_.num_layers) * layer_elems);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (!blocks_[static_cast<size_t>(l)].forward_body(
                    d_h_work_, d_mod_segments_, n_mod_segs, d_cos_, d_sin_,
                    in.seq_len, block_ws_[static_cast<size_t>(l)], use_spark, spark_topk, stream_,
                    /*q_row_start=*/0, /*spark_sink_kv0=*/0, spark_sink_kv1)) {
                if (err) *err = "Eager forward_body failed at layer " + std::to_string(l);
                return false;
            }
            (void)hipStreamSynchronize(stream_);
            (void)hipMemcpy(out.h_layers.data() + static_cast<size_t>(l) * layer_elems,
                            d_h_work_, layer_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);
            if (l == 0) {
                out.h_after_b0.assign(out.h_layers.begin(), out.h_layers.begin() + layer_elems);
            } else if (l == 24) {
                out.h_after_b24.assign(out.h_layers.begin() + 24 * layer_elems,
                                       out.h_layers.begin() + 25 * layer_elems);
            }
        }
    }
    (void)hipStreamSynchronize(stream_);

    out.h_final.resize(static_cast<size_t>(in.seq_len) * hidden);
    (void)hipMemcpy(out.h_final.data(), d_h_work_, out.h_final.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost);

    // 4. FinalLayer + unpatchify/unpack (-out)
    const ModSegment final_vid_seg{video_seg_desc_.start, video_seg_desc_.stop, in.idx_v};
    const ModSegment final_aud_seg{audio_seg_desc_.start, audio_seg_desc_.stop, in.idx_a};
    if (!non_block_.forward_final_layer(
            blas_, d_h_work_, d_t_emb_all_, in.num_unique_t,
            final_vid_seg, d_video_rows_out_,
            has_audio_seg_ ? &final_aud_seg : nullptr,
            has_audio_seg_ ? d_audio_rows_out_ : nullptr,
            mod_ws_, stream_, err)) {
        return false;
    }

    launch_unpatchify_video_f32(
        d_video_rows_out_, d_video_out_,
        dims.video_channels, in.vid_t / dims.patch_t, vid_h_pad / dims.patch_h, vid_w_pad / dims.patch_w,
        dims.patch_t, dims.patch_h, dims.patch_w, in.vid_t, in.vid_h, in.vid_w,
        /*negate_output=*/true, stream_);
    if (has_audio_seg_) {
        launch_unpack_audio_f32(
            d_audio_rows_out_, d_audio_out_,
            dims.audio_patch_dim, dims.audio_channels, in.aud_t,
            /*negate_output=*/true, stream_);
    }
    (void)hipStreamSynchronize(stream_);

    out.out_video.resize(vid_numel);
    (void)hipMemcpy(out.out_video.data(), d_video_out_, vid_numel * sizeof(float), hipMemcpyDeviceToHost);
    if (has_audio_seg_) {
        out.out_audio.resize(aud_numel);
        (void)hipMemcpy(out.out_audio.data(), d_audio_out_, aud_numel * sizeof(float), hipMemcpyDeviceToHost);
    }

    update_peak_vram();
    return true;
}

} // namespace r9700::models::h3
