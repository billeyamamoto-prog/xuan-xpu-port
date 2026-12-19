#pragma once

#include "codecs/audio_vae/audio_vae_encoder_cpu.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace r9700::audio_vae {

struct AudioVaeEncoderMemoryBudget {
    int32_t batch = 0;
    int32_t stereo_channels = 0;
    int32_t num_samples = 0;
    int32_t padded_samples = 0;
    int32_t latent_frames = 0;
    size_t weight_bytes = 0;
    size_t ping_pong_bytes = 0;
    size_t residual_bytes = 0;
    size_t im2col_workspace_bytes = 0;
    size_t attn_mlp_bytes = 0;
    size_t blaslt_workspace_bytes = 0;
    size_t total_requested_bytes = 0;
    size_t total_vmm_mapped_bytes = 0;
    size_t pinned_staging_bytes = 0;
};

namespace gpu_enc_kernels {

void launch_audio_enc_pad_waveform_f32(
    const float* src_bsl,
    float* dst_b1l,
    int32_t bs,
    int32_t num_samples,
    int32_t padded_len,
    hipStream_t stream);

void launch_audio_enc_snake1d_f32(
    const float* x,
    const float* alpha,
    float* y,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream);

void launch_audio_enc_conv1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int32_t bs,
    int32_t in_ch,
    int32_t out_ch,
    int32_t in_len,
    int32_t out_len,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    hipStream_t stream);

void launch_audio_enc_im2col1d_f32(
    const float* x,
    float* col_mk,
    int32_t bs,
    int32_t in_ch,
    int32_t in_len,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows,
    int32_t kernel_size,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    hipStream_t stream);

void launch_audio_enc_col2ncl_f32(
    const float* gemm_mn,
    float* y_ncl,
    int32_t bs,
    int32_t out_ch,
    int32_t out_len,
    int32_t row_start,
    int32_t num_rows,
    hipStream_t stream);

void launch_audio_enc_residual_center_add_f32(
    const float* skip_x,
    float* y,
    int32_t bs_ch,
    int32_t skip_len,
    int32_t y_len,
    int32_t pad_offset,
    hipStream_t stream);

void launch_audio_enc_ncl_to_nlc_f32(
    const float* x_ncl,
    float* y_nlc,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream);

void launch_audio_enc_nlc_to_ncl_f32(
    const float* x_nlc,
    float* y_ncl,
    int32_t bs,
    int32_t channels,
    int32_t length,
    hipStream_t stream);

void launch_audio_enc_layernorm_f32(
    const float* x_nlc,
    const float* weight,
    const float* bias,
    float* y_nlc,
    int32_t rows,
    int32_t dim,
    float eps,
    hipStream_t stream);

void launch_audio_enc_causal_attn_f32(
    const float* qkv_nl3c,
    float* head_out_bhtd,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t window_size,
    hipStream_t stream);

void launch_audio_enc_head_mean_adaptive_pool_f32(
    const float* head_out_bhtd,
    float* pooled_bt_cout,
    int32_t bs,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t c_out,
    hipStream_t stream);

void launch_audio_enc_geglu_mul_f32(
    const float* w0_gate,
    const float* w1_up,
    float* out_hidden,
    int64_t numel,
    hipStream_t stream);

void launch_audio_enc_add_inplace_f32(
    const float* src,
    float* dst,
    int64_t numel,
    hipStream_t stream);

void launch_audio_enc_pack_norm_latents_f32(
    const float* z_bsct,
    const float* latents_mean,
    const float* latents_std,
    float* out_bcst,
    int32_t batch,
    int32_t stereo_channels,
    int32_t latent_channels,
    int32_t latent_len,
    hipStream_t stream);

} // namespace gpu_enc_kernels

class AudioVaeEncoderGpu {
public:
    static constexpr size_t kPinnedStagingBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kBlasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

    AudioVaeEncoderGpu();
    ~AudioVaeEncoderGpu();
    AudioVaeEncoderGpu(const AudioVaeEncoderGpu&) = delete;
    AudioVaeEncoderGpu& operator=(const AudioVaeEncoderGpu&) = delete;
    AudioVaeEncoderGpu(AudioVaeEncoderGpu&&) noexcept;
    AudioVaeEncoderGpu& operator=(AudioVaeEncoderGpu&&) noexcept;

    // Pure CPU safetensors mmap + dynamic architecture probing (zero GPU calls).
    bool load(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept;
    const AudioVaeEncoderSchema& schema() const noexcept;
    size_t required_weight_bytes() const noexcept;

    // Pure CPU memory & VMM sub-range planner (callable with zero GPUs visible).
    bool plan_memory_budget(
        int32_t batch,
        int32_t stereo_channels,
        int32_t num_samples,
        AudioVaeEncoderMemoryBudget& out_budget,
        std::string* err = nullptr) const;

    // Stage weights + workspace into caller's VmmPool via 32 MiB pinned H2D staging.
    bool stage_to_vmm(
        VmmPool& pool,
        int32_t max_batch = 1,
        int32_t max_stereo_channels = 2,
        int32_t max_num_samples = 32000 * 30,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Release GPU handles/staging cleanly (caller's VmmPool::release_stage unmaps physical pages).
    void release_gpu();
    bool is_staged() const noexcept;

    // Encode using caller-supplied VmmPool (stages automatically if needed or re-stages if input exceeds capacity).
    bool encode_stereo_f32_vmm(
        VmmPool& pool,
        const float* waveform_bsl,
        int32_t batch,
        int32_t stereo_channels,
        int32_t num_samples,
        std::vector<float>& out_latent_bcst,
        int32_t& out_c,
        int32_t& out_s,
        int32_t& out_t,
        hipStream_t stream = nullptr,
        std::string* err = nullptr);

    // Drop-in signature parity with AudioVaeEncoderCpu::encode_stereo_f32.
    // Uses staged VmmPool if active; otherwise allocates a transient VmmPool stage and releases all GPU memory before return.
    bool encode_stereo_f32(
        const float* waveform_bsl,
        int32_t batch,
        int32_t stereo_channels,
        int32_t num_samples,
        std::vector<float>& out_latent_bcst,
        int32_t& out_c,
        int32_t& out_s,
        int32_t& out_t,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

    // Drop-in signature parity with AudioVaeEncoderCpu::encode_f32 ([2, num_samples] -> [1, 32, 2, out_t_40hz]).
    bool encode_f32(
        const float* stereo_planar_2xn,
        int32_t num_samples,
        std::vector<float>& out_latent_1cst,
        int32_t& out_c,
        int32_t& out_s,
        int32_t& out_t,
        int32_t max_threads = 8,
        std::string* err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace r9700::audio_vae
