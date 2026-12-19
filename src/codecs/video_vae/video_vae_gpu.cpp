#include "codecs/video_vae/video_vae_gpu.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace r9700::video_vae {
namespace {

inline size_t align256(size_t n) { return ((n + 255ULL) / 256ULL) * 256ULL; }
inline int32_t ceil_div(int32_t a, int32_t b) { return (a + b - 1) / b; }
inline int32_t py_mod_pos(int32_t a, int32_t m) {
    int32_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

inline bool check_hip(hipError_t st, const char* what, std::string* err) {
    if (st == hipSuccess) return true;
    if (err) {
        const char* msg = hipGetErrorString(st);
        *err = std::string(what) + ": " + (msg ? msg : "hipError");
    }
    return false;
}

bool upload_as_bf16(
    VmmPool& pool, void* scratch, size_t scratch_cap, PinnedStagingBuffer& h2d_stage,
    const void* host_ptr, DType src_dtype, size_t numel,
    const __hip_bfloat16*& out_dev, hipStream_t stream, std::string* err)
{
    if (!host_ptr || numel == 0) { out_dev = nullptr; return true; }
    auto* dst = static_cast<__hip_bfloat16*>(pool.sub_alloc(numel * 2ULL, 256));
    if (!dst) { if (err) *err = "sub_alloc BF16 failed"; return false; }
    out_dev = dst;
    if (src_dtype == DType::BF16) {
        if (!h2d_stage.h2d(dst, host_ptr, numel * 2ULL, stream)) {
            if (err) *err = "up_bf16: pinned H2D failed";
            return false;
        }
        return true;
    }
    const size_t src_b = numel * dtype_bytes(src_dtype);
    if (src_b > scratch_cap) { if (err) *err = "upload scratch overflow"; return false; }
    if (!h2d_stage.h2d(scratch, host_ptr, src_b, stream)) {
        if (err) *err = "up_scr: pinned H2D failed";
        return false;
    }
    if (src_dtype == DType::F16) {
        kernels::launch_convert_f16_to_bf16(static_cast<const __half*>(scratch), dst, static_cast<int64_t>(numel), stream);
    } else if (src_dtype == DType::F32) {
        kernels::launch_convert_f32_to_bf16(static_cast<const float*>(scratch), dst, static_cast<int64_t>(numel), stream);
    } else {
        if (err) *err = "unsupported dtype";
        return false;
    }
    return true;
}

bool upload_linear(
    VmmPool& pool, void* scratch, size_t scratch_cap, PinnedStagingBuffer& h2d_stage,
    const VaeLinearHostDesc& h,
    const __hip_bfloat16*& d_w, const __hip_bfloat16*& d_b, QuantWeightView& qv,
    hipStream_t stream, std::string* err)
{
    const size_t n_elem = static_cast<size_t>(h.out_features) * static_cast<size_t>(h.in_features);
    if (!upload_as_bf16(pool, scratch, scratch_cap, h2d_stage, h.bias, h.bias_dtype,
                        static_cast<size_t>(h.out_features), d_b, stream, err)) return false;
    if (h.is_quantized) {
        const size_t raw_b = n_elem * sizeof(int8_t);
        const size_t tiled_b = r9700::kernels::tiled_weight_i8_bytes(h.out_features, h.in_features);
        if (raw_b > scratch_cap) { if (err) *err = "i8 scratch overflow"; return false; }
        auto* d_q = static_cast<int8_t*>(pool.sub_alloc(tiled_b, 256));
        auto* d_s = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(h.out_features) * 4ULL, 256));
        if (!d_q || !d_s) { if (err) *err = "sub_alloc i8 failed"; return false; }
        if (!h2d_stage.h2d(scratch, h.weight, raw_b, stream) ||
            !h2d_stage.h2d(d_s, h.weight_scale, static_cast<size_t>(h.out_features) * 4ULL, stream)) {
            if (err) *err = "i8.w/s: pinned H2D failed";
            return false;
        }
        r9700::kernels::launch_repack_weight_i8_tiled(
            static_cast<const int8_t*>(scratch), d_q, h.out_features, h.in_features, stream);
        qv = QuantWeightView{d_q, d_s, d_b, h.out_features, h.in_features, static_cast<int16_t>(h.convrot_groupsize), true};
        d_w = nullptr;
        return true;
    }
    qv = QuantWeightView{};
    return upload_as_bf16(pool, scratch, scratch_cap, h2d_stage, h.weight, h.weight_dtype, n_elem, d_w, stream, err);
}

} // namespace

bool stage_video_vae_decoder_gpu(
    VideoVAE& vae, VmmPool& pool, VideoVaeGpuSession& sess,
    int32_t max_chunk_t, int32_t tile_pixel_h, int32_t tile_pixel_w,
    hipStream_t stream, std::string* err)
{
    sess.vae = &vae;
    sess.pool = &pool;
    const auto& cfg = vae.config();
    int32_t tile_batch = 15;
    if (const char* env_tb = std::getenv("R9700_VAE_TILE_BATCH")) {
        int v = std::atoi(env_tb);
        if (v >= 1 && v <= 30) tile_batch = v;
    }
    sess.max_tile_batch = tile_batch;
    sess.max_chunk_t = max_chunk_t;
    sess.max_lat_h = ceil_div(tile_pixel_h, cfg.patch_size);
    sess.max_lat_w = ceil_div(tile_pixel_w, cfg.patch_size);
    sess.max_seq = sess.max_chunk_t * sess.max_lat_h * sess.max_lat_w + cfg.num_register_tokens + 1;
    const int32_t max_batch_seq = sess.max_tile_batch * sess.max_seq;
    sess.max_seq_pad = std::max(((max_batch_seq + 255) / 256) * 256,
                                r9700::kernels::tiled_a_padded_rows(max_batch_seq));

    VideoVaeVramBudget budget = vae.estimate_vram_budget(
        sess.max_tile_batch, max_chunk_t, tile_pixel_h, tile_pixel_w, false, 96ULL << 20);

    const int32_t D = cfg.decoder_dim, F = cfg.decoder_ffn_inner;
    const int32_t P_out = vae.decoder_proj_out().out_features;
    const size_t s_pad = static_cast<size_t>(sess.max_seq_pad);
    const size_t b_tiles = static_cast<size_t>(sess.max_tile_batch);
    const size_t scratch_cap = std::max<size_t>(96ULL << 20, static_cast<size_t>(2 * F) * D * 2ULL);
    const size_t tile_rgb_elems = static_cast<size_t>(max_chunk_t * cfg.patch_size_t) * tile_pixel_h * tile_pixel_w * cfg.out_channels;
    const size_t act_needed =
        align256(b_tiles * static_cast<size_t>(cfg.embed_dim) * max_chunk_t * sess.max_lat_h * sess.max_lat_w * 4ULL) +
        align256(s_pad * cfg.z_channels * 2ULL) +
        5ULL * align256(s_pad * D * 2ULL) +
        align256(s_pad * 3ULL * D * 2ULL) +
        align256(s_pad * 2ULL * F * 2ULL) +
        align256(s_pad * F * 2ULL) +
        align256(s_pad * P_out * 2ULL) +
        align256(s_pad * std::max(D, F)) + align256(s_pad * 4ULL) +
        2ULL * align256(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL) +
        align256(b_tiles * tile_rgb_elems * 4ULL);
    const size_t blend_arena_cap = 1536ULL << 20; // 1.5 GiB for GPU spatial blend + temporal finalize up to 1088p
    const size_t kGran = 2ULL << 20;
    const size_t min_stage_bytes = ((budget.decoder_weights_bytes + act_needed + blend_arena_cap + budget.blas_workspace_bytes + scratch_cap + (64ULL << 20) + kGran - 1ULL) / kGran) * kGran;
    if (!pool.allocate_stage(std::max(budget.vmm_aligned_bytes + blend_arena_cap, min_stage_bytes), err)) return false;

    sess.d_z_tile = static_cast<float*>(pool.sub_alloc(
        b_tiles * static_cast<size_t>(cfg.embed_dim) * max_chunk_t * sess.max_lat_h * sess.max_lat_w * 4ULL, 256));
    sess.d_patch_in = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * cfg.z_channels * 2ULL, 256));
    sess.d_patch_emb = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_x_seq = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_norm_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_qkv_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * 3ULL * D * 2ULL, 256));
    sess.d_attn_out = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_ff1_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * 2ULL * F * 2ULL, 256));
    sess.d_ff_mid = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * F * 2ULL, 256));
    sess.d_proj_buf = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * D * 2ULL, 256));
    sess.d_rgb_tokens = static_cast<__hip_bfloat16*>(pool.sub_alloc(s_pad * P_out * 2ULL, 256));
    if (cfg.format == VideoVaeWeightFormat::INT8_CONVROT) {
        sess.d_act_q_i8 = static_cast<int8_t*>(pool.sub_alloc(s_pad * std::max(D, F), 256));
        sess.d_act_scale = static_cast<float*>(pool.sub_alloc(s_pad * 4ULL, 256));
    }
    sess.d_rope_cos = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL, 256));
    sess.d_rope_sin = static_cast<float*>(pool.sub_alloc(static_cast<size_t>(sess.max_seq) * (cfg.rope_rot_dim / 2) * 4ULL, 256));
    sess.d_tile_rgb = static_cast<float*>(pool.sub_alloc(b_tiles * tile_rgb_elems * 4ULL, 256));
    sess.blend_arena_bytes = blend_arena_cap;
    sess.d_blend_arena = static_cast<uint8_t*>(pool.sub_alloc(blend_arena_cap, 256));

    void* blas_ws = pool.sub_alloc(budget.blas_workspace_bytes, 256);
    if (!sess.d_tile_rgb || !sess.d_blend_arena || !blas_ws || !sess.blas.init(budget.blas_workspace_bytes, blas_ws, err)) return false;

    auto pq_w = vae.host_post_quant_weight_f32();
    auto pq_b = vae.host_post_quant_bias_f32();
    auto reg_f32 = vae.host_register_tokens_f32();
    sess.d_latents_mean = static_cast<float*>(pool.sub_alloc(cfg.latents_mean.size() * 4ULL, 256));
    sess.d_latents_std = static_cast<float*>(pool.sub_alloc(cfg.latents_std.size() * 4ULL, 256));
    sess.d_post_quant_w = static_cast<float*>(pool.sub_alloc(pq_w.size() * 4ULL, 256));
    sess.d_post_quant_b = pq_b.empty() ? nullptr : static_cast<float*>(pool.sub_alloc(pq_b.size() * 4ULL, 256));
    PinnedStagingBuffer h2d_stage;
    if (!h2d_stage.init()) {
        if (err) *err = "hipHostMalloc failed for VideoVAE H2D staging";
        return false;
    }
    if (!h2d_stage.h2d(sess.d_latents_mean, cfg.latents_mean.data(), cfg.latents_mean.size() * 4ULL, stream) ||
        !h2d_stage.h2d(sess.d_latents_std, cfg.latents_std.data(), cfg.latents_std.size() * 4ULL, stream) ||
        !h2d_stage.h2d(sess.d_post_quant_w, pq_w.data(), pq_w.size() * 4ULL, stream)) {
        if (err) *err = "VideoVAE mean/std/pq_w pinned H2D failed";
        return false;
    }
    if (sess.d_post_quant_b && !h2d_stage.h2d(sess.d_post_quant_b, pq_b.data(), pq_b.size() * 4ULL, stream)) {
        if (err) *err = "VideoVAE pq_b pinned H2D failed";
        return false;
    }

    void* sc = pool.sub_alloc(align256(scratch_cap), 256);
    if (!sc) { if (err) *err = "sub_alloc scratch failed"; return false; }
    QuantWeightView dq{};
    const auto& n_out = vae.decoder_norm_out();
    if (!upload_as_bf16(pool, sc, scratch_cap, h2d_stage, reg_f32.data(), DType::F32, reg_f32.size(), sess.d_reg_tokens, stream, err) ||
        !upload_linear(pool, sc, scratch_cap, h2d_stage, vae.decoder_x_embedder(), sess.d_x_emb_w, sess.d_x_emb_b, dq, stream, err) ||
        !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, n_out.weight, n_out.weight_dtype, static_cast<size_t>(n_out.dim), sess.d_norm_out_w, stream, err) ||
        !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, n_out.bias, n_out.bias_dtype, static_cast<size_t>(n_out.dim), sess.d_norm_out_b, stream, err) ||
        !upload_linear(pool, sc, scratch_cap, h2d_stage, vae.decoder_proj_out(), sess.d_proj_out_w, sess.d_proj_out_b, dq, stream, err)) return false;

    const auto& blocks = vae.decoder_blocks();
    sess.layers.assign(blocks.size(), Vit3dDeviceLayerBindings{});
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& hs = blocks[i];
        auto& dv = sess.layers[i];
        if (!upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.norm1.weight, hs.norm1.weight_dtype, static_cast<size_t>(hs.norm1.dim), dv.norm1_w, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.attn_to_qkv, dv.qkv_bf16_w, dv.qkv_bf16_b, dv.qkv_i8, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.attn_to_out, dv.out_bf16_w, dv.out_bf16_b, dv.out_i8, stream, err) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.scale1, hs.scale1_dtype, static_cast<size_t>(D), dv.scale1_bf16, stream, err) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.norm2.weight, hs.norm2.weight_dtype, static_cast<size_t>(hs.norm2.dim), dv.norm2_w, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.ff_w1, dv.ff_w1_bf16_w, dv.ff_w1_bf16_b, dv.ff_w1_i8, stream, err) ||
            !upload_linear(pool, sc, scratch_cap, h2d_stage, hs.ff_w2, dv.ff_w2_bf16_w, dv.ff_w2_bf16_b, dv.ff_w2_i8, stream, err) ||
            !upload_as_bf16(pool, sc, scratch_cap, h2d_stage, hs.scale2, hs.scale2_dtype, static_cast<size_t>(D), dv.scale2_bf16, stream, err)) return false;
    }
    return check_hip(hipStreamSynchronize(stream), "stage_sync", err);
}

void release_video_vae_decoder_gpu(VideoVaeGpuSession& sess) {
    sess.blas.release();
    sess.layers.clear();
    if (sess.pool) sess.pool->release_stage();
    sess.vae = nullptr;
    sess.pool = nullptr;
    sess.d_latents_mean = nullptr;
    sess.d_latents_std = nullptr;
    sess.d_post_quant_w = nullptr;
    sess.d_post_quant_b = nullptr;
    sess.d_reg_tokens = nullptr;
    sess.d_x_emb_w = nullptr;
    sess.d_x_emb_b = nullptr;
    sess.d_norm_out_w = nullptr;
    sess.d_norm_out_b = nullptr;
    sess.d_proj_out_w = nullptr;
    sess.d_proj_out_b = nullptr;
    sess.max_tile_batch = 5;
    sess.max_chunk_t = 0;
    sess.max_lat_h = 0;
    sess.max_lat_w = 0;
    sess.max_seq = 0;
    sess.max_seq_pad = 0;
    sess.d_z_tile = nullptr;
    sess.d_patch_in = nullptr;
    sess.d_patch_emb = nullptr;
    sess.d_x_seq = nullptr;
    sess.d_norm_buf = nullptr;
    sess.d_qkv_buf = nullptr;
    sess.d_attn_out = nullptr;
    sess.d_ff1_buf = nullptr;
    sess.d_ff_mid = nullptr;
    sess.d_proj_buf = nullptr;
    sess.d_rgb_tokens = nullptr;
    sess.d_act_q_i8 = nullptr;
    sess.d_act_scale = nullptr;
    sess.d_rope_cos = nullptr;
    sess.d_rope_sin = nullptr;
    sess.d_tile_rgb = nullptr;
    sess.d_blend_arena = nullptr;
    sess.blend_arena_bytes = 0;
}

bool decode_video_vae_latents_gpu(
    VideoVaeGpuSession& sess, const float* h_z_ncthw,
    int32_t batch, int32_t channels, int32_t latent_t, int32_t latent_h, int32_t latent_w,
    std::vector<float>& out_frames_thwc_f32,
    int32_t& out_num_frames, int32_t& out_height, int32_t& out_width,
    hipStream_t stream, std::string* err)
{
    if (!sess.vae || !sess.pool || !sess.pool->has_active_stage() || !h_z_ncthw || batch != 1 || latent_t <= 0) {
        if (err) *err = "invalid decode_video_vae_latents_gpu args or inactive VmmPool stage";
        return false;
    }
    const auto& cfg = sess.vae->config();
    const int32_t p = cfg.patch_size, pt = cfg.patch_size_t;
    out_height = latent_h * p;
    out_width = latent_w * p;
    out_num_frames = compute_decoded_frame_count(latent_t, pt, cfg.clip_length, cfg.token_drop, false);

    const bool single_frame = (latent_t == 1);
    const int32_t frame_pre_pad = py_mod_pos(-cfg.clip_length, pt);
    const int32_t tok_chunk = ceil_div(cfg.clip_length, pt);
    int32_t tok_overlap = 0;
    int32_t num_chunks = 1;
    int32_t z_len = tok_chunk;
    if (!single_frame) {
        tok_overlap = py_mod_pos(-cfg.token_drop, tok_chunk);
        int32_t pseudo_tot = latent_t + cfg.token_drop;
        int32_t pad_tokens = py_mod_pos(-pseudo_tot, tok_chunk);
        pseudo_tot += pad_tokens;
        num_chunks = pseudo_tot / tok_chunk - (cfg.token_drop > 0 ? 1 : 0);
        if (num_chunks < 1) { pad_tokens += tok_chunk; num_chunks += 1; }
        z_len = latent_t + pad_tokens;
    }
    const int32_t chunk_dec = tok_chunk * pt;

    const SpatialTilePlan tiles_h = plan_spatial_tiles(out_height, cfg.tile_size, cfg.tile_overlap_min, p);
    const SpatialTilePlan tiles_w = plan_spatial_tiles(out_width, cfg.tile_size, cfg.tile_overlap_min, p);
    const int32_t nh = static_cast<int32_t>(tiles_h.starts.size());
    const int32_t nw = static_cast<int32_t>(tiles_w.starts.size());
    const size_t frame_elems = static_cast<size_t>(out_height) * out_width * cfg.out_channels;
    out_frames_thwc_f32.assign(static_cast<size_t>(out_num_frames) * frame_elems, 0.0f);

    std::vector<float> h_z_sub, h_tile_rgb, prev_tail;
    int32_t prev_tail_frames = 0, write_cursor = 0;
    int32_t rope_t = -1, rope_h = -1, rope_w = -1;
    double t_h2d = 0.0, t_vit = 0.0, t_d2h = 0.0, t_blend = 0.0, t_fin = 0.0;

    struct TileJob {
        int32_t py0, py_len, ly0, ly_len;
        int32_t px0, px_len, lx0, lx_len;
        std::vector<float> w_yx;
    };
    std::vector<TileJob> tile_jobs;
    tile_jobs.reserve(static_cast<size_t>(nh) * nw);
    std::vector<float> inv_wsum(static_cast<size_t>(out_height) * out_width, 0.0f);
    for (int32_t ih = 0; ih < nh; ++ih) {
        const int32_t py0 = tiles_h.starts[ih], py_len = tiles_h.lengths[ih];
        const int32_t ov_top = (ih > 0) ? tiles_h.overlaps[ih - 1] : 0;
        const int32_t ov_bot = (ih + 1 < nh) ? tiles_h.overlaps[ih] : 0;
        std::vector<float> wy(py_len, 1.0f);
        for (int32_t y = 0; y < ov_top; ++y) wy[y] = static_cast<float>(y + 1) / static_cast<float>(ov_top + 1);
        for (int32_t y = 0; y < ov_bot; ++y) wy[py_len - 1 - y] = static_cast<float>(y + 1) / static_cast<float>(ov_bot + 1);
        for (int32_t iw = 0; iw < nw; ++iw) {
            const int32_t px0 = tiles_w.starts[iw], px_len = tiles_w.lengths[iw];
            const int32_t ov_left = (iw > 0) ? tiles_w.overlaps[iw - 1] : 0;
            const int32_t ov_right = (iw + 1 < nw) ? tiles_w.overlaps[iw] : 0;
            std::vector<float> wx(px_len, 1.0f);
            for (int32_t x = 0; x < ov_left; ++x) wx[x] = static_cast<float>(x + 1) / static_cast<float>(ov_left + 1);
            for (int32_t x = 0; x < ov_right; ++x) wx[px_len - 1 - x] = static_cast<float>(x + 1) / static_cast<float>(ov_right + 1);
            TileJob job{py0, py_len, py0 / p, py_len / p, px0, px_len, px0 / p, px_len / p, {}};
            job.w_yx.resize(static_cast<size_t>(py_len) * px_len);
            for (int32_t dy = 0; dy < py_len; ++dy) {
                for (int32_t dx = 0; dx < px_len; ++dx) {
                    const float w = wy[dy] * wx[dx];
                    job.w_yx[static_cast<size_t>(dy) * px_len + dx] = w;
                    inv_wsum[static_cast<size_t>(py0 + dy) * out_width + (px0 + dx)] += w;
                }
            }
            tile_jobs.push_back(std::move(job));
        }
    }
    for (float& ws : inv_wsum) ws = 1.0f / std::max(ws, 1e-8f);

    std::vector<SpatialTileGpuDesc> h_descs(tile_jobs.size());
    std::vector<float> h_all_tile_w;
    h_all_tile_w.reserve(tile_jobs.size() * static_cast<size_t>(cfg.tile_size) * cfg.tile_size);
    for (size_t ti = 0; ti < tile_jobs.size(); ++ti) {
        h_descs[ti].py0 = tile_jobs[ti].py0;
        h_descs[ti].px0 = tile_jobs[ti].px0;
        h_descs[ti].w_offset = static_cast<int32_t>(h_all_tile_w.size());
        h_all_tile_w.insert(h_all_tile_w.end(), tile_jobs[ti].w_yx.begin(), tile_jobs[ti].w_yx.end());
    }

    const int32_t max_clip_frames = sess.max_chunk_t * pt;
    const int32_t max_tail_frames = std::max(1, max_clip_frames - chunk_dec);
    size_t ba_off = 0;
    auto ba_alloc = [&](size_t bytes) -> void* {
        size_t al = align256(bytes);
        if (ba_off + al > sess.blend_arena_bytes) return nullptr;
        void* p = sess.d_blend_arena + ba_off;
        ba_off += al;
        return p;
    };
    auto* d_descs = static_cast<SpatialTileGpuDesc*>(ba_alloc(h_descs.size() * sizeof(SpatialTileGpuDesc)));
    auto* d_tile_w = static_cast<float*>(ba_alloc(h_all_tile_w.size() * 4ULL));
    auto* d_inv_wsum = static_cast<float*>(ba_alloc(inv_wsum.size() * 4ULL));
    auto* d_chunk_acc = static_cast<float*>(ba_alloc(static_cast<size_t>(max_clip_frames) * frame_elems * 4ULL));
    auto* d_prev_tail = static_cast<float*>(ba_alloc(static_cast<size_t>(max_tail_frames) * frame_elems * 4ULL));
    auto* d_out_chunk = static_cast<float*>(ba_alloc(static_cast<size_t>(chunk_dec) * frame_elems * 4ULL));
    if (!d_descs || !d_tile_w || !d_inv_wsum || !d_chunk_acc || !d_prev_tail || !d_out_chunk) {
        if (err) *err = "blend_arena sub_alloc overflow";
        return false;
    }
    PinnedStagingBuffer io_stage;
    if (!io_stage.init()) {
        if (err) *err = "hipHostMalloc failed for VideoVAE decode IO staging";
        return false;
    }
    if (!io_stage.h2d(d_descs, h_descs.data(), h_descs.size() * sizeof(SpatialTileGpuDesc), stream) ||
        !io_stage.h2d(d_tile_w, h_all_tile_w.data(), h_all_tile_w.size() * 4ULL, stream) ||
        !io_stage.h2d(d_inv_wsum, inv_wsum.data(), inv_wsum.size() * 4ULL, stream)) {
        if (err) *err = "h2d_descs/tw/iw: pinned H2D failed";
        return false;
    }

    const int32_t D = cfg.decoder_dim, P_out = sess.vae->decoder_proj_out().out_features;
    const int32_t max_b = std::max(1, sess.max_tile_batch);
    const bool prof = (std::getenv("R9700_VAE_PROFILE") != nullptr);

    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        const int32_t t0 = ci * tok_chunk;
        const int32_t clip_t = single_frame ? tok_chunk : (std::min(t0 + tok_chunk + tok_overlap, z_len) - t0);
        if (clip_t > sess.max_chunk_t) {
            if (err) *err = "decode_video_vae_latents_gpu: clip_t exceeds staged max_chunk_t";
            return false;
        }
        const int32_t clip_frames = clip_t * pt;

        size_t t_cursor = 0;
        while (t_cursor < tile_jobs.size()) {
            const int32_t ly_len = tile_jobs[t_cursor].ly_len;
            const int32_t lx_len = tile_jobs[t_cursor].lx_len;
            const int32_t py_len = tile_jobs[t_cursor].py_len;
            const int32_t px_len = tile_jobs[t_cursor].px_len;
            int32_t b_cur = 1;
            while (b_cur < max_b && (t_cursor + static_cast<size_t>(b_cur)) < tile_jobs.size()) {
                const auto& nxt = tile_jobs[t_cursor + static_cast<size_t>(b_cur)];
                if (nxt.ly_len != ly_len || nxt.lx_len != lx_len) break;
                ++b_cur;
            }

            auto ts0 = std::chrono::steady_clock::now();
            const size_t one_z_elems = static_cast<size_t>(channels) * clip_t * ly_len * lx_len;
            h_z_sub.resize(static_cast<size_t>(b_cur) * one_z_elems);
            for (int32_t bi = 0; bi < b_cur; ++bi) {
                const auto& jb = tile_jobs[t_cursor + static_cast<size_t>(bi)];
                float* dst_b = h_z_sub.data() + static_cast<size_t>(bi) * one_z_elems;
                for (int32_t c = 0; c < channels; ++c) {
                    for (int32_t dt = 0; dt < clip_t; ++dt) {
                        const int32_t src_t = std::min(t0 + dt, latent_t - 1);
                        for (int32_t dy = 0; dy < ly_len; ++dy) {
                            const float* sr = h_z_ncthw + (((static_cast<size_t>(c) * latent_t + src_t) * latent_h + (jb.ly0 + dy)) * latent_w + jb.lx0);
                            float* dr = dst_b + (((static_cast<size_t>(c) * clip_t + dt) * ly_len + dy) * lx_len);
                            std::memcpy(dr, sr, static_cast<size_t>(lx_len) * 4ULL);
                        }
                    }
                }
            }
            if (!io_stage.h2d(sess.d_z_tile, h_z_sub.data(), h_z_sub.size() * 4ULL, stream)) {
                if (err) *err = "h2d_z: pinned H2D failed";
                return false;
            }
            auto ts1 = std::chrono::steady_clock::now();
            t_h2d += std::chrono::duration<double>(ts1 - ts0).count();

            const int32_t np = clip_t * ly_len * lx_len;
            const int32_t seq_len = np + cfg.num_register_tokens + 1;
            const int32_t b_seq = b_cur * seq_len;
            kernels::launch_denorm_post_quant_to_tokens_bf16(
                sess.d_z_tile, sess.d_latents_mean, sess.d_latents_std,
                sess.d_post_quant_w, sess.d_post_quant_b,
                sess.d_patch_in, b_cur, cfg.embed_dim, cfg.z_channels, clip_t, ly_len, lx_len, stream);
            if (!sess.blas.linear_bf16(sess.d_patch_in, sess.d_x_emb_w, sess.d_x_emb_b, sess.d_patch_emb, b_cur * np, D, cfg.z_channels, stream, err)) return false;
            kernels::launch_append_register_and_zero_tokens_bf16(sess.d_patch_emb, sess.d_reg_tokens, sess.d_x_seq, b_cur, np, cfg.num_register_tokens, D, stream);

            if (rope_t != clip_t || rope_h != ly_len || rope_w != lx_len) {
                kernels::launch_build_3d_rope_cos_sin(sess.d_rope_cos, sess.d_rope_sin, clip_t, ly_len, lx_len, cfg.num_register_tokens + 1, cfg.rope_rot_dim, cfg.rope_theta, stream);
                rope_t = clip_t; rope_h = ly_len; rope_w = lx_len;
            }
            const __hip_bfloat16 *prev_res_delta = nullptr, *prev_res_scale = nullptr;
            for (int32_t l = 0; l < cfg.decoder_layers; ++l) {
                if (!sess.vae->run_vit3d_block_gpu(l, sess.layers[static_cast<size_t>(l)],
                        sess.d_x_seq, sess.d_norm_buf, sess.d_qkv_buf, sess.d_attn_out,
                        sess.d_ff1_buf, sess.d_ff_mid, sess.d_proj_buf,
                        sess.d_act_q_i8, sess.d_act_scale, nullptr,
                        sess.d_rope_cos, sess.d_rope_sin, seq_len, &sess.blas, stream, err, b_cur,
                        prev_res_delta, prev_res_scale)) return false;
                if (cfg.format == VideoVaeWeightFormat::INT8_CONVROT) {
                    prev_res_delta = sess.d_proj_buf;
                    prev_res_scale = sess.layers[static_cast<size_t>(l)].scale2_bf16;
                }
            }
            if (sess.d_norm_out_b) {
                kernels::launch_layernorm_bf16(sess.d_x_seq, sess.d_norm_out_w, sess.d_norm_out_b, sess.d_norm_buf, b_seq, D, cfg.norm_eps, stream);
            } else {
                kernels::launch_rmsnorm_bf16(sess.d_x_seq, sess.d_norm_out_w, sess.d_norm_buf, b_seq, D, cfg.norm_eps, stream);
            }
            if (!sess.blas.linear_bf16(sess.d_norm_buf, sess.d_proj_out_w, sess.d_proj_out_b, sess.d_rgb_tokens, b_seq, P_out, D, stream, err)) return false;
            kernels::launch_unpatchify_finalize_rgb_thwc(sess.d_rgb_tokens, sess.d_tile_rgb, b_cur, seq_len, clip_t, ly_len, lx_len, cfg.out_channels, pt, p, false, stream);
            if (prof && !check_hip(hipStreamSynchronize(stream), "sync_vit", err)) return false;
            auto ts2 = std::chrono::steady_clock::now();
            t_vit += std::chrono::duration<double>(ts2 - ts1).count();

            const bool first_batch = (t_cursor == 0);
            const bool last_batch = (t_cursor + static_cast<size_t>(b_cur) >= tile_jobs.size());
            kernels::launch_blend_spatial_tiles_rgb_f32(
                sess.d_tile_rgb, d_descs + t_cursor, d_tile_w, d_inv_wsum, d_chunk_acc,
                b_cur, clip_frames, py_len, px_len, out_height, out_width, first_batch, last_batch, stream);
            if (prof && !check_hip(hipStreamSynchronize(stream), "sync_blend", err)) return false;
            auto ts4 = std::chrono::steady_clock::now();
            t_blend += std::chrono::duration<double>(ts4 - ts2).count();
            t_cursor += static_cast<size_t>(b_cur);
        }
        auto tf0 = std::chrono::steady_clock::now();
        int32_t emit_len = 0;
        if (single_frame) {
            // ComfyUI MiniMaxH3VideoVAE.decode (vae.py:1005-1008): repeat z 5x (tokens_chunk_size)
            // and slice the first real frame after frame_pre_padding (last frame of latent 0).
            emit_len = 1;
            kernels::launch_finalize_chunk_rgb_f32(
                d_chunk_acc, nullptr, d_out_chunk, out_height, out_width, 1, frame_pre_pad, 0, stream);
            prev_tail_frames = 0;
        } else {
            const int32_t f0_len = std::max(0, std::min(chunk_dec, clip_frames) - frame_pre_pad);
            emit_len = std::max(0, std::min(f0_len, out_num_frames - write_cursor));
            if (emit_len > 0) {
                kernels::launch_finalize_chunk_rgb_f32(
                    d_chunk_acc, d_prev_tail, d_out_chunk, out_height, out_width, emit_len, frame_pre_pad, prev_tail_frames, stream);
            }
            const int32_t f1_start = chunk_dec + frame_pre_pad;
            prev_tail_frames = std::max(0, clip_frames - f1_start);
            if (prev_tail_frames > 0) {
                if (!check_hip(hipMemcpyAsync(
                        d_prev_tail, d_chunk_acc + static_cast<size_t>(f1_start) * frame_elems,
                        static_cast<size_t>(prev_tail_frames) * frame_elems * 4ULL,
                        hipMemcpyDeviceToDevice, stream), "d2d_tail", err)) return false;
            }
        }
        if (prof && !check_hip(hipStreamSynchronize(stream), "sync_fin", err)) return false;
        auto tf1 = std::chrono::steady_clock::now();
        t_fin += std::chrono::duration<double>(tf1 - tf0).count();
        if (emit_len > 0) {
            float* dst_f = out_frames_thwc_f32.data() + static_cast<size_t>(write_cursor) * frame_elems;
            if (!io_stage.d2h(dst_f, d_out_chunk, static_cast<size_t>(emit_len) * frame_elems * 4ULL, stream)) {
                if (err) *err = "d2h_out: pinned D2H failed";
                return false;
            }
            write_cursor += emit_len;
        }
        if (prof && !check_hip(hipStreamSynchronize(stream), "sync_d2h", err)) return false;
        auto tf2 = std::chrono::steady_clock::now();
        t_d2h += std::chrono::duration<double>(tf2 - tf1).count();
    }
    const int32_t rem_tail = std::max(0, std::min(prev_tail_frames, out_num_frames - write_cursor));
    if (rem_tail > 0) {
        auto tf0 = std::chrono::steady_clock::now();
        kernels::launch_finalize_chunk_rgb_f32(
            d_prev_tail, nullptr, d_out_chunk, out_height, out_width, rem_tail, 0, 0, stream);
        float* dst_f = out_frames_thwc_f32.data() + static_cast<size_t>(write_cursor) * frame_elems;
        if (!io_stage.d2h(dst_f, d_out_chunk, static_cast<size_t>(rem_tail) * frame_elems * 4ULL, stream)) {
            if (err) *err = "d2h_tail: pinned D2H failed";
            return false;
        }
        write_cursor += rem_tail;
        auto tf1 = std::chrono::steady_clock::now();
        t_d2h += std::chrono::duration<double>(tf1 - tf0).count();
    }
    if (!check_hip(hipStreamSynchronize(stream), "sync_final", err)) return false;
    std::printf("    [Profile] H2D=%.3fs | ViT+Unpatch=%.3fs | D2H=%.3fs | TileBlendCPU=%.3fs | FinalizeCPU=%.3fs (nh=%d, nw=%d, chunks=%d)\n",
                t_h2d, t_vit, t_d2h, t_blend, t_fin, nh, nw, num_chunks);
    return true;
}

} // namespace r9700::video_vae
