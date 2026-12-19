#pragma once

#include "codecs/video_vae/video_vae.hpp"

namespace r9700::video_vae {

struct VideoVaeGpuSession {
    VideoVAE* vae = nullptr;
    VmmPool* pool = nullptr;
    r9700::kernels::BlasLtContext blas;

    float* d_latents_mean = nullptr;
    float* d_latents_std = nullptr;
    float* d_post_quant_w = nullptr;
    float* d_post_quant_b = nullptr;
    const __hip_bfloat16* d_reg_tokens = nullptr;

    const __hip_bfloat16* d_x_emb_w = nullptr;
    const __hip_bfloat16* d_x_emb_b = nullptr;
    const __hip_bfloat16* d_norm_out_w = nullptr;
    const __hip_bfloat16* d_norm_out_b = nullptr;
    const __hip_bfloat16* d_proj_out_w = nullptr;
    const __hip_bfloat16* d_proj_out_b = nullptr;

    std::vector<Vit3dDeviceLayerBindings> layers;

    int32_t max_tile_batch = 5;
    int32_t max_chunk_t = 0;
    int32_t max_lat_h = 0;
    int32_t max_lat_w = 0;
    int32_t max_seq = 0;
    int32_t max_seq_pad = 0;

    float* d_z_tile = nullptr;
    __hip_bfloat16* d_patch_in = nullptr;
    __hip_bfloat16* d_patch_emb = nullptr;
    __hip_bfloat16* d_x_seq = nullptr;
    __hip_bfloat16* d_norm_buf = nullptr;
    __hip_bfloat16* d_qkv_buf = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    __hip_bfloat16* d_ff1_buf = nullptr;
    __hip_bfloat16* d_ff_mid = nullptr;
    __hip_bfloat16* d_proj_buf = nullptr;
    __hip_bfloat16* d_rgb_tokens = nullptr;
    int8_t* d_act_q_i8 = nullptr;
    float* d_act_scale = nullptr;
    float* d_rope_cos = nullptr;
    float* d_rope_sin = nullptr;
    float* d_tile_rgb = nullptr;
    uint8_t* d_blend_arena = nullptr;
    size_t blend_arena_bytes = 0;
};

bool stage_video_vae_decoder_gpu(
    VideoVAE& vae,
    VmmPool& pool,
    VideoVaeGpuSession& sess,
    int32_t max_chunk_t,
    int32_t tile_pixel_h,
    int32_t tile_pixel_w,
    hipStream_t stream,
    std::string* err = nullptr);

void release_video_vae_decoder_gpu(VideoVaeGpuSession& sess);

bool decode_video_vae_latents_gpu(
    VideoVaeGpuSession& sess,
    const float* h_z_ncthw,
    int32_t batch,
    int32_t channels,
    int32_t latent_t,
    int32_t latent_h,
    int32_t latent_w,
    std::vector<float>& out_frames_thwc_f32,
    int32_t& out_num_frames,
    int32_t& out_height,
    int32_t& out_width,
    hipStream_t stream,
    std::string* err = nullptr);

} // namespace r9700::video_vae
