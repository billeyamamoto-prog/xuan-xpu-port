#include "codecs/image_vae/h3_image_vae.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace r9700::image_vae {

H3ImageVAE::~H3ImageVAE() { release_gpu(nullptr); }

void H3ImageVAE::release_gpu(VmmPool* pool) {
#ifndef R9700_H3_IMAGE_VAE_CPU_ONLY
    blas_ctx_.release();
    if (pinned_staging_) {
        (void)hipHostFree(pinned_staging_);
        pinned_staging_ = nullptr;
        pinned_staging_bytes_ = 0;
    }
    if (pool) pool->release_stage();
#else
    (void)pool;
#endif
    gpu_staged_ = false;
    staged_pool_base_ = nullptr;
    staged_max_h_ = staged_max_w_ = staged_max_s_ = 0;
    d_blocks_.clear();
    d_latents_mean_ = d_latents_std_ = d_post_quant_w_ = d_post_quant_b_ = nullptr;
    d_register_tokens_ = d_x_embed_w_ = d_x_embed_b_ = nullptr;
    d_norm_out_w_ = d_norm_out_b_ = d_proj_out_w_ = d_proj_out_b_ = nullptr;
    d_z_in_ = d_rope_cos_ = d_rope_sin_ = d_tile_raw_ = nullptr;
    d_blend_tmp_a_ = d_blend_tmp_b_ = d_left_tail_ = d_strip_ = d_new_strip_ = d_canvas_ = d_out_chw_01_ = nullptr;
    d_patch_in_ = d_patch_emb_ = d_x_seq_ = d_norm_buf_ = d_qkv_buf_ = nullptr;
    d_attn_out_ = d_ff1_buf_ = d_ff_mid_buf_ = d_proj_buf_ = d_unpatch_tok_ = nullptr;
    d_out_rgb24_ = nullptr;
}

#ifdef R9700_H3_IMAGE_VAE_CPU_ONLY

bool H3ImageVAE::stage_to_vmm(VmmPool&, int32_t, int32_t, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU staging disabled.";
    return false;
}
bool H3ImageVAE::decode_single_tile_gpu(int32_t, int32_t, int32_t, int32_t, const float*, int32_t, int32_t, float*, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU decode disabled.";
    return false;
}
bool H3ImageVAE::decode_gpu(const float*, bool, int32_t, int32_t, std::vector<uint8_t>*, std::vector<float>*, bool, hipStream_t, std::string* err) {
    if (err) *err = "H3ImageVAE compiled with R9700_H3_IMAGE_VAE_CPU_ONLY; GPU decode disabled.";
    return false;
}

#else

namespace detail {
std::vector<float> unpack_tensor_f32(const void* data, DType dt, size_t count);
} // namespace detail

bool H3ImageVAE::stage_to_vmm(VmmPool& pool, int32_t max_pixel_h, int32_t max_pixel_w, hipStream_t stream, std::string* err) {
    if (cfg_.decoder_layers <= 0 || cfg_.patch_size <= 0 || max_pixel_h <= 0 || max_pixel_w <= 0 ||
        (max_pixel_h % cfg_.patch_size) != 0 || (max_pixel_w % cfg_.patch_size) != 0) {
        if (err) *err = "H3ImageVAE not loaded or invalid max_pixel dimensions before stage_to_vmm.";
        return false;
    }
    release_gpu(&pool);

    const auto budget = estimate_vram_budget(max_pixel_h, max_pixel_w, 1);
    if (!pool.allocate_stage(budget.vmm_aligned_bytes, err)) return false;
    if (hipHostMalloc(&pinned_staging_, kPinnedStagingBytes, hipHostMallocDefault) != hipSuccess || !pinned_staging_) {
        pinned_staging_ = nullptr;
        release_gpu(&pool);
        if (err) *err = "hipHostMalloc failed for 32 MiB pinned staging.";
        return false;
    }
    pinned_staging_bytes_ = kPinnedStagingBytes;

    auto fail_stage = [&](const std::string& msg) -> bool {
        release_gpu(&pool);
        if (err) *err = msg;
        return false;
    };

    // Sub-allocate BLAS workspace up front and reuse it as bounded conversion scratch during weight staging.
    void* blas_ws = pool.sub_alloc(budget.blas_workspace_bytes, 256);
    if (!blas_ws || budget.blas_workspace_bytes == 0) {
        return fail_stage("VmmPool::sub_alloc failed for H3ImageVAE BLAS workspace.");
    }

    auto upload_raw = [&](const void* src, void* dst, size_t nbytes) -> bool {
        if (!src || !dst) return false;
        for (size_t off = 0; off < nbytes;) {
            const size_t chunk = std::min(nbytes - off, pinned_staging_bytes_);
            std::memcpy(pinned_staging_, static_cast<const uint8_t*>(src) + off, chunk);
            if (hipMemcpyAsync(static_cast<uint8_t*>(dst) + off, pinned_staging_, chunk, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
            if (hipStreamSynchronize(stream) != hipSuccess) return false;
            off += chunk;
        }
        return true;
    };

    bool stage_ok = true;
    auto stage_f32 = [&](const std::vector<float>& v, const char* name) -> float* {
        if (!stage_ok || v.empty()) {
            if (v.empty()) stage_ok = false;
            return nullptr;
        }
        float* p = static_cast<float*>(pool.sub_alloc(v.size() * sizeof(float), 256));
        if (!p || !upload_raw(v.data(), p, v.size() * sizeof(float))) {
            if (stage_ok && err) *err = std::string("Failed staging F32 tensor: ") + name;
            stage_ok = false;
            return nullptr;
        }
        return p;
    };

    auto stage_bf16 = [&](const void* src, DType dt, size_t count, bool optional_tensor, const char* name) -> __hip_bfloat16* {
        if (!stage_ok) return nullptr;
        if (!src || count == 0) {
            if (!optional_tensor) {
                if (err) *err = std::string("Missing required weight tensor: ") + name;
                stage_ok = false;
            }
            return nullptr;
        }
        auto* dst = static_cast<__hip_bfloat16*>(pool.sub_alloc(count * sizeof(__hip_bfloat16), 256));
        if (!dst) {
            if (err) *err = std::string("VmmPool::sub_alloc exhausted staging tensor: ") + name;
            stage_ok = false;
            return nullptr;
        }
        if (dt == DType::BF16) {
            if (!upload_raw(src, dst, count * sizeof(__hip_bfloat16))) {
                if (err) *err = std::string("H2D failed for BF16 tensor: ") + name;
                stage_ok = false;
                return nullptr;
            }
        } else if (dt == DType::F16) {
            const size_t max_elems = budget.blas_workspace_bytes / sizeof(__half);
            for (size_t off = 0; off < count; off += max_elems) {
                const size_t cur = std::min(count - off, max_elems);
                if (!upload_raw(static_cast<const uint16_t*>(src) + off, blas_ws, cur * sizeof(__half))) {
                    if (err) *err = std::string("H2D failed for F16 tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
                kernels::launch_convert_f16_to_bf16(
                    static_cast<const __half*>(blas_ws), dst + off, static_cast<int64_t>(cur), stream);
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    if (err) *err = std::string("F16->BF16 kernel failed for tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
            }
        } else {
            auto f32 = detail::unpack_tensor_f32(src, dt, count);
            const size_t max_elems = budget.blas_workspace_bytes / sizeof(float);
            for (size_t off = 0; off < count; off += max_elems) {
                const size_t cur = std::min(count - off, max_elems);
                if (!upload_raw(f32.data() + off, blas_ws, cur * sizeof(float))) {
                    if (err) *err = std::string("H2D failed for unpacked F32 tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
                kernels::launch_convert_f32_to_bf16(
                    static_cast<const float*>(blas_ws), dst + off, static_cast<int64_t>(cur), stream);
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    if (err) *err = std::string("F32->BF16 kernel failed for tensor: ") + name;
                    stage_ok = false;
                    return nullptr;
                }
            }
        }
        return dst;
    };

    d_latents_mean_ = stage_f32(cfg_.latents_mean, "latents_mean");
    d_latents_std_ = stage_f32(cfg_.latents_std, "latents_std");
    d_post_quant_w_ = stage_f32(
        detail::unpack_tensor_f32(post_quant_conv_.weight, post_quant_conv_.weight_dtype,
                                  static_cast<size_t>(cfg_.z_channels) * cfg_.embed_dim),
        "post_quant_conv.weight");
    d_post_quant_b_ = stage_f32(
        post_quant_conv_.bias
            ? detail::unpack_tensor_f32(post_quant_conv_.bias, post_quant_conv_.bias_dtype, cfg_.z_channels)
            : std::vector<float>(cfg_.z_channels, 0.0f),
        "post_quant_conv.bias");

    const size_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, PO = dec_proj_out_.out_features;
    d_register_tokens_ = stage_bf16(
        dec_register_tokens_, dec_register_dtype_,
        static_cast<size_t>(cfg_.num_register_tokens) * D,
        cfg_.num_register_tokens == 0, "decoder.register_tokens");
    d_x_embed_w_ = stage_bf16(
        dec_x_embedder_.weight, dec_x_embedder_.weight_dtype,
        D * dec_x_embedder_.in_features, false, "decoder.x_embedder.weight");
    d_x_embed_b_ = stage_bf16(
        dec_x_embedder_.bias, dec_x_embedder_.bias_dtype, D, true, "decoder.x_embedder.bias");

    d_blocks_.resize(cfg_.decoder_layers);
    for (int32_t i = 0; i < cfg_.decoder_layers && stage_ok; ++i) {
        const auto& src = dec_blocks_[i];
        auto& dst = d_blocks_[i];
        dst.norm1_w = stage_bf16(src.norm1.weight, src.norm1.weight_dtype, D, false, "block.norm1.weight");
        dst.qkv_w = stage_bf16(src.attn_to_qkv.weight, src.attn_to_qkv.weight_dtype, 3 * D * D, false, "block.qkv.weight");
        dst.qkv_b = stage_bf16(src.attn_to_qkv.bias, src.attn_to_qkv.bias_dtype, 3 * D, true, "block.qkv.bias");
        dst.out_w = stage_bf16(src.attn_to_out.weight, src.attn_to_out.weight_dtype, D * D, false, "block.out.weight");
        dst.out_b = stage_bf16(src.attn_to_out.bias, src.attn_to_out.bias_dtype, D, true, "block.out.bias");
        dst.scale1 = stage_bf16(src.scale1, src.scale1_dtype, D, true, "block.scale1");
        dst.norm2_w = stage_bf16(src.norm2.weight, src.norm2.weight_dtype, D, false, "block.norm2.weight");
        dst.ff_w1_w = stage_bf16(src.ff_w1.weight, src.ff_w1.weight_dtype, 2 * F * D, false, "block.ff_w1.weight");
        dst.ff_w1_b = stage_bf16(src.ff_w1.bias, src.ff_w1.bias_dtype, 2 * F, true, "block.ff_w1.bias");
        dst.ff_w2_w = stage_bf16(src.ff_w2.weight, src.ff_w2.weight_dtype, D * F, false, "block.ff_w2.weight");
        dst.ff_w2_b = stage_bf16(src.ff_w2.bias, src.ff_w2.bias_dtype, D, true, "block.ff_w2.bias");
        dst.scale2 = stage_bf16(src.scale2, src.scale2_dtype, D, true, "block.scale2");
    }
    d_norm_out_w_ = stage_bf16(dec_norm_out_.weight, dec_norm_out_.weight_dtype, D, false, "decoder.norm_out.weight");
    d_norm_out_b_ = stage_bf16(dec_norm_out_.bias, dec_norm_out_.bias_dtype, D, true, "decoder.norm_out.bias");
    d_proj_out_w_ = stage_bf16(dec_proj_out_.weight, dec_proj_out_.weight_dtype, PO * D, false, "decoder.proj_out.weight");
    d_proj_out_b_ = stage_bf16(dec_proj_out_.bias, dec_proj_out_.bias_dtype, PO, true, "decoder.proj_out.bias");
    if (!stage_ok) {
        std::string saved = err ? *err : std::string();
        release_gpu(&pool);
        if (err) *err = saved.empty() ? "Failed staging H3ImageVAE weights." : saved;
        return false;
    }

    // Bound ViT activation sequence length strictly to tile size (<= 1029 tokens at 512px/16 + 5 suffix).
    const size_t P = static_cast<size_t>(std::max<int32_t>(1, cfg_.patch_size));
    const size_t max_lh = static_cast<size_t>(max_pixel_h) / P;
    const size_t max_lw = static_cast<size_t>(max_pixel_w) / P;
    const size_t tile_px_cap = static_cast<size_t>(
        std::clamp<int32_t>(std::max<int32_t>(cfg_.tile_size, 512), static_cast<int32_t>(P), 512));
    const size_t tlh = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(max_pixel_h), tile_px_cap) / P);
    const size_t tlw = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(max_pixel_w), tile_px_cap) / P);
    const size_t S = tlh * tlw + static_cast<size_t>(cfg_.num_register_tokens) + 1ULL;

    auto sub_checked = [&](size_t nbytes, const char* label) -> void* {
        if (!stage_ok) return nullptr;
        void* ptr = pool.sub_alloc(std::max<size_t>(nbytes, 16), 256);
        if (!ptr) {
            if (err) *err = std::string("VmmPool::sub_alloc returned nullptr for ") + label;
            stage_ok = false;
        }
        return ptr;
    };

    d_z_in_ = static_cast<float*>(sub_checked(max_lh * max_lw * cfg_.embed_dim * sizeof(float), "d_z_in_"));
    d_patch_in_ = static_cast<__hip_bfloat16*>(sub_checked(S * cfg_.z_channels * sizeof(__hip_bfloat16), "d_patch_in_"));
    d_patch_emb_ = static_cast<__hip_bfloat16*>(sub_checked(S * D * sizeof(__hip_bfloat16), "d_patch_emb_"));
    d_x_seq_ = static_cast<__hip_bfloat16*>(sub_checked(S * D * sizeof(__hip_bfloat16), "d_x_seq_"));
    d_norm_buf_ = static_cast<__hip_bfloat16*>(sub_checked(S * D * sizeof(__hip_bfloat16), "d_norm_buf_"));
    d_qkv_buf_ = static_cast<__hip_bfloat16*>(sub_checked(S * 3 * D * sizeof(__hip_bfloat16), "d_qkv_buf_"));
    d_attn_out_ = static_cast<__hip_bfloat16*>(sub_checked(S * D * sizeof(__hip_bfloat16), "d_attn_out_"));
    d_ff1_buf_ = static_cast<__hip_bfloat16*>(sub_checked(S * 2 * F * sizeof(__hip_bfloat16), "d_ff1_buf_"));
    d_ff_mid_buf_ = static_cast<__hip_bfloat16*>(sub_checked(S * F * sizeof(__hip_bfloat16), "d_ff_mid_buf_"));
    d_proj_buf_ = static_cast<__hip_bfloat16*>(sub_checked(S * D * sizeof(__hip_bfloat16), "d_proj_buf_"));
    d_unpatch_tok_ = static_cast<__hip_bfloat16*>(sub_checked(S * PO * sizeof(__hip_bfloat16), "d_unpatch_tok_"));
    d_rope_cos_ = static_cast<float*>(sub_checked(S * (cfg_.rope_rot_dim / 2) * sizeof(float), "d_rope_cos_"));
    d_rope_sin_ = static_cast<float*>(sub_checked(S * (cfg_.rope_rot_dim / 2) * sizeof(float), "d_rope_sin_"));

    // Reconciled canvas buffers matching estimate_vram_budget:
    // 1x tile [3, tile_px_cap, tile_px_cap], 2x strip [3, tile_px_cap, max_w], 3x full [3, max_h, max_w], 1x RGB24.
    const size_t tile_chw = 3ULL * (tlh * P) * (tlw * P);
    const size_t strip_chw = 3ULL * (tlh * P) * static_cast<size_t>(max_pixel_w);
    const size_t full_chw = 3ULL * static_cast<size_t>(max_pixel_h) * static_cast<size_t>(max_pixel_w);
    d_tile_raw_ = static_cast<float*>(sub_checked(tile_chw * sizeof(float), "d_tile_raw_"));
    d_strip_ = static_cast<float*>(sub_checked(strip_chw * sizeof(float), "d_strip_"));
    d_new_strip_ = static_cast<float*>(sub_checked(strip_chw * sizeof(float), "d_new_strip_"));
    d_canvas_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_canvas_"));
    d_blend_tmp_a_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_blend_tmp_a_"));
    d_out_chw_01_ = static_cast<float*>(sub_checked(full_chw * sizeof(float), "d_out_chw_01_"));
    d_out_rgb24_ = static_cast<uint8_t*>(sub_checked(full_chw, "d_out_rgb24_"));

    if (!stage_ok) {
        std::string saved = err ? *err : std::string();
        release_gpu(&pool);
        if (err) *err = saved.empty() ? "VmmPool::sub_alloc failed during H3ImageVAE stage_to_vmm." : saved;
        return false;
    }

    if (!blas_ctx_.init(budget.blas_workspace_bytes, blas_ws, err)) {
        std::string saved = err ? *err : std::string();
        release_gpu(&pool);
        if (err && !saved.empty()) *err = saved;
        return false;
    }
    staged_pool_base_ = pool.stage_base();
    staged_max_h_ = max_pixel_h;
    staged_max_w_ = max_pixel_w;
    staged_max_s_ = static_cast<int32_t>(S);
    gpu_staged_ = true;
    return true;
}

bool H3ImageVAE::decode_single_tile_gpu(
    int32_t y0_lh, int32_t x0_lw, int32_t tile_lh, int32_t tile_lw,
    const float* d_z_full, int32_t full_lh, int32_t full_lw,
    float* d_tile_raw_chw, hipStream_t stream, std::string* err) {
    const int32_t D = cfg_.decoder_dim, F = cfg_.decoder_ffn_inner, H = cfg_.decoder_heads;
    const int32_t np = tile_lh * tile_lw, n_suf = cfg_.num_register_tokens + 1, S = np + n_suf;
    if (S > staged_max_s_) {
        if (err) *err = "H3ImageVAE tile sequence length exceeds bounded S_max.";
        return false;
    }
    kernels::launch_extract_denorm_post_quant_2d_bf16(
        d_z_full, d_latents_mean_, d_latents_std_, d_post_quant_w_, d_post_quant_b_,
        d_patch_in_, 1, cfg_.embed_dim, cfg_.z_channels, full_lh, full_lw, y0_lh, x0_lw, tile_lh, tile_lw, stream);
    if (!blas_ctx_.linear_bf16(d_patch_in_, d_x_embed_w_, d_x_embed_b_, d_patch_emb_, np, D, dec_x_embedder_.in_features, stream, err)) return false;
    kernels::launch_append_register_and_zero_tokens_bf16(d_patch_emb_, d_register_tokens_, d_x_seq_, 1, np, cfg_.num_register_tokens, D, stream);
    kernels::launch_build_2d_rope_cos_sin(d_rope_cos_, d_rope_sin_, tile_lh, tile_lw, n_suf, cfg_.rope_rot_dim, cfg_.rope_theta, stream);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.decoder_head_dim));
    for (const auto& b : d_blocks_) {
        kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm1_w, d_norm_buf_, S, D, cfg_.norm_eps, stream);
        if (!blas_ctx_.linear_bf16(d_norm_buf_, b.qkv_w, b.qkv_b, d_qkv_buf_, S, 3 * D, D, stream, err)) return false;
        kernels::launch_qk_unit_rmsnorm_2d_rope_bf16(d_qkv_buf_, d_rope_cos_, d_rope_sin_, 1, S, H, cfg_.decoder_head_dim, cfg_.rope_rot_dim, cfg_.norm_eps, stream);
        kernels::launch_image_vit_flash_attn_d64_wmma_bf16(d_qkv_buf_, d_attn_out_, 1, S, H, scale, stream);
        if (!blas_ctx_.linear_bf16(d_attn_out_, b.out_w, b.out_b, d_proj_buf_, S, D, D, stream, err)) return false;
        kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale1, S, D, stream);
        kernels::launch_rmsnorm_bf16(d_x_seq_, b.norm2_w, d_norm_buf_, S, D, cfg_.norm_eps, stream);
        if (!blas_ctx_.linear_bf16(d_norm_buf_, b.ff_w1_w, b.ff_w1_b, d_ff1_buf_, S, 2 * F, D, stream, err)) return false;
        kernels::launch_swiglu_bf16(d_ff1_buf_, d_ff_mid_buf_, S, F, stream);
        if (!blas_ctx_.linear_bf16(d_ff_mid_buf_, b.ff_w2_w, b.ff_w2_b, d_proj_buf_, S, D, F, stream, err)) return false;
        kernels::launch_scaled_residual_add_bf16(d_x_seq_, d_proj_buf_, b.scale2, S, D, stream);
    }
    kernels::launch_layernorm_bf16(d_x_seq_, d_norm_out_w_, d_norm_out_b_, d_norm_buf_, np, D, cfg_.norm_eps, stream);
    if (!blas_ctx_.linear_bf16(d_norm_buf_, d_proj_out_w_, d_proj_out_b_, d_unpatch_tok_, np, dec_proj_out_.out_features, D, stream, err)) return false;
    kernels::launch_unpatchify_2d_chw_f32(d_unpatch_tok_, d_tile_raw_chw, 1, np, tile_lh, tile_lw, cfg_.out_channels, cfg_.patch_size, stream);
    return true;
}

bool H3ImageVAE::decode_gpu(
    const float* host_or_dev_latents_nchw, bool latents_on_device, int32_t latent_h, int32_t latent_w,
    std::vector<uint8_t>* out_rgb24_hwc, std::vector<float>* out_float_chw_01,
    bool enable_tiling, hipStream_t stream, std::string* err) {
    const int32_t P = cfg_.patch_size, full_h = latent_h * P, full_w = latent_w * P;
    if (!gpu_staged_ || !host_or_dev_latents_nchw || latent_h <= 0 || latent_w <= 0 ||
        full_h > staged_max_h_ || full_w > staged_max_w_) {
        if (err) *err = "GPU workspace not staged or resolution exceeds staged bounds.";
        return false;
    }
    const float* d_z = latents_on_device ? host_or_dev_latents_nchw : d_z_in_;
    if (!latents_on_device) {
        const size_t zb = static_cast<size_t>(cfg_.embed_dim) * latent_h * latent_w * sizeof(float);
        if (hipMemcpyAsync(d_z_in_, host_or_dev_latents_nchw, zb, hipMemcpyHostToDevice, stream) != hipSuccess) return false;
    }
    const int32_t full_seq = latent_h * latent_w + cfg_.num_register_tokens + 1;
    const bool can_untiled = (full_seq <= staged_max_s_);
    if ((!enable_tiling && can_untiled) || (full_h <= cfg_.tile_size && full_w <= cfg_.tile_size && can_untiled)) {
        if (!decode_single_tile_gpu(0, 0, latent_h, latent_w, d_z, latent_h, latent_w, d_canvas_, stream, err)) return false;
    } else {
        const auto yp = split_spatial_tiles_1d(full_h, cfg_.tile_size, cfg_.tile_overlap_min, P);
        const auto xp = split_spatial_tiles_1d(full_w, cfg_.tile_size, cfg_.tile_overlap_min, P);
        int32_t canvas_h = 0;
        for (size_t iy = 0; iy < yp.start_idx.size(); ++iy) {
            const int32_t th = yp.tile_len[iy], y0_l = yp.start_idx[iy] / P;
            int32_t cur_w = 0;
            for (size_t ix = 0; ix < xp.start_idx.size(); ++ix) {
                const int32_t tw = xp.tile_len[ix], x0_l = xp.start_idx[ix] / P;
                if (!decode_single_tile_gpu(y0_l, x0_l, th / P, tw / P, d_z, latent_h, latent_w, d_tile_raw_, stream, err)) return false;
                if (ix == 0) {
                    kernels::launch_copy_subrect_chw_f32(d_tile_raw_, d_strip_, 3, th, tw, 0, 0, th, tw, 0, 0, th, tw, stream);
                    cur_w = tw;
                } else {
                    const int32_t ov = xp.overlaps[ix - 1], nw = cur_w + tw - ov;
                    kernels::launch_feather_blend_2d_chw_f32(d_strip_, d_tile_raw_, d_new_strip_, 3, th, cur_w, th, tw, th, nw, ov, 1, stream);
                    std::swap(d_strip_, d_new_strip_);
                    cur_w = nw;
                }
            }
            if (iy == 0) {
                kernels::launch_copy_subrect_chw_f32(d_strip_, d_canvas_, 3, th, full_w, 0, 0, th, full_w, 0, 0, th, full_w, stream);
                canvas_h = th;
            } else {
                const int32_t ov = yp.overlaps[iy - 1], nh = canvas_h + th - ov;
                kernels::launch_feather_blend_2d_chw_f32(d_canvas_, d_strip_, d_blend_tmp_a_, 3, canvas_h, full_w, th, full_w, nh, full_w, ov, 0, stream);
                std::swap(d_canvas_, d_blend_tmp_a_);
                canvas_h = nh;
            }
        }
    }
    kernels::launch_finalize_imagenet_to_rgb24(d_canvas_, out_float_chw_01 ? d_out_chw_01_ : nullptr, out_rgb24_hwc ? d_out_rgb24_ : nullptr, 1, full_h, full_w, stream);
    const size_t n_px = static_cast<size_t>(full_h) * full_w * 3;
    if (out_float_chw_01) { out_float_chw_01->resize(n_px); (void)hipMemcpyAsync(out_float_chw_01->data(), d_out_chw_01_, n_px * 4, hipMemcpyDeviceToHost, stream); }
    if (out_rgb24_hwc) { out_rgb24_hwc->resize(n_px); (void)hipMemcpyAsync(out_rgb24_hwc->data(), d_out_rgb24_, n_px, hipMemcpyDeviceToHost, stream); }
    return hipStreamSynchronize(stream) == hipSuccess;
}

#endif
} // namespace r9700::image_vae
