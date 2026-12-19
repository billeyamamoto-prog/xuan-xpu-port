#pragma once
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "r9700/vmm_pool.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace r9700::audio_vae {

// Pure CPU reference math functions aligned with ComfyUI audio_vae.py
std::vector<float> compute_kaiser_sinc_filter1d(double cutoff, double half_width, int32_t kernel_size);
float snake_scalar(float x, float alpha, float beta);
float snake_beta_scalar(float x, float log_alpha, float log_beta);
void snake_beta_cpu(const float* x, const float* log_alpha, const float* log_beta,
                    float* y, int32_t batch, int32_t channels, int32_t length);
void upsample1d_cpu(const float* x, const float* filter12, float* y,
                    int32_t batch, int32_t channels, int32_t length,
                    int32_t ratio = 2, int32_t kernel_size = 12);
void downsample1d_cpu(const float* x, const float* filter12, float* y,
                      int32_t batch, int32_t channels, int32_t length,
                      int32_t ratio = 2, int32_t kernel_size = 12);

struct Conv1dHostView {
    const float* weight = nullptr; // [out_ch, in_ch / groups, kernel_size]
    const float* bias = nullptr;   // [out_ch] or nullptr
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t kernel_size = 0;
    int32_t stride = 1;
    int32_t padding = 0;
    int32_t dilation = 1;
    int32_t groups = 1;
};

struct ConvTranspose1dHostView {
    const float* weight = nullptr; // [in_ch, out_ch / groups, kernel_size]
    const float* bias = nullptr;   // [out_ch] or nullptr
    int32_t in_channels = 0;
    int32_t out_channels = 0;
    int32_t kernel_size = 0;
    int32_t stride = 1;
    int32_t padding = 0;
};

struct Activation1dHostView {
    const float* log_alpha = nullptr;   // [channels]
    const float* log_beta = nullptr;    // [channels]
    const float* up_filter = nullptr;   // [1, 1, up_kernel_size]
    const float* down_filter = nullptr; // [1, 1, down_kernel_size]
    int32_t channels = 0;
    int32_t up_ratio = 2;
    int32_t down_ratio = 2;
    int32_t up_kernel_size = 12;
    int32_t down_kernel_size = 12;
};

struct AMPBlock1HostView {
    int32_t channels = 0;
    int32_t kernel_size = 0;
    std::vector<int32_t> dilations;
    std::vector<Conv1dHostView> convs1;
    std::vector<Conv1dHostView> convs2;
    std::vector<Activation1dHostView> activations; // interleaved: [act1_0, act2_0, act1_1, act2_1, ...]
};

struct AudioVaeSchema {
    size_t total_tensors = 0;
    size_t decoder_tensors = 0;
    size_t encoder_tensors = 0;
    int32_t sample_rate = 32000;
    int32_t latent_channels = 0;       // probed from dec_in_proj.weight[1] / latents_mean[0]
    int32_t stereo_channels = 2;       // probed from metadata output_channel (default 2)
    int32_t latent_dim = 0;            // probed from dec_in_proj.weight[0] (e.g. 2048)
    int32_t upsample_initial_ch = 0;   // probed from decoder.conv_pre.weight[0] (e.g. 1024)
    int32_t num_upsamples = 0;         // probed dynamically (e.g. 7: 5,5,2,2,2,2,2 -> 800x)
    int32_t num_kernels = 0;           // resblocks per upsample stage (e.g. 3: k=3,7,11)
    int32_t hop_length = 1;            // product of upsample_rates (e.g. 800)
    std::vector<int32_t> upsample_rates;
    std::vector<int32_t> upsample_kernel_sizes;
    std::vector<int32_t> stage_channels;
    std::vector<int32_t> resblock_kernel_sizes;
    std::vector<std::vector<int32_t>> resblock_dilations;
    std::vector<float> latents_mean;   // [latent_channels]
    std::vector<float> latents_std;    // [latent_channels]
    std::vector<float> meta_latents_mean;
    std::vector<float> meta_latents_std;
};

// HIP Kernel launchers implemented in audio_vae.hip (pure gfx1201 Wave32)
bool audio_vae_hip_kernels_linked();

void launch_denorm_stereo_f32(const float* z_bcst, const float* mean, const float* std_dev,
                              float* out_bsct, int32_t B, int32_t C, int32_t S, int32_t T,
                              hipStream_t stream);

void launch_conv1d_f32(const float* x, const float* weight, const float* bias,
                       float* y, int32_t B, int32_t C_in, int32_t C_out,
                       int32_t L_in, int32_t kernel_size, int32_t stride,
                       int32_t padding, int32_t dilation,
                       hipStream_t stream);

void launch_conv_transpose1d_f32(const float* x, const float* weight, const float* bias,
                                 float* y, int32_t B, int32_t C_in, int32_t C_out,
                                 int32_t L_in, int32_t kernel_size, int32_t stride,
                                 int32_t padding, hipStream_t stream);

void launch_upsample1d_kaiser_f32(const float* x, const float* filter, float* y,
                                  int32_t B, int32_t C, int32_t L_in,
                                  int32_t ratio, int32_t kernel_size,
                                  hipStream_t stream);

void launch_snake_beta_f32(const float* x, const float* exp_alpha, const float* inv_exp_beta,
                           float* y, int32_t B, int32_t C, int32_t L,
                           hipStream_t stream);

void launch_downsample1d_kaiser_f32(const float* x, const float* filter, float* y,
                                    int32_t B, int32_t C, int32_t L_in,
                                    int32_t ratio, int32_t kernel_size,
                                    hipStream_t stream);

void launch_add_inplace_f32(float* dst, const float* src, int64_t n, hipStream_t stream);
void launch_scale_inplace_f32(float* dst, float scale, int64_t n, hipStream_t stream);
void launch_clamp_f32(float* dst, float lo, float hi, int64_t n, hipStream_t stream);

class MiniMaxAudioVAE {
public:
    MiniMaxAudioVAE() = default;
    ~MiniMaxAudioVAE();

    MiniMaxAudioVAE(const MiniMaxAudioVAE&) = delete;
    MiniMaxAudioVAE& operator=(const MiniMaxAudioVAE&) = delete;

    // CPU-only header & metadata probing (zero GPU calls, safe when GPU is locked).
    bool probe_safetensors(const std::string& path, std::string* err = nullptr);

    // Upload decoder FP32 weights + pre-exponentiated SnakeBeta params to GPU.
    // If external_weight_buf is provided, sub-allocates from it (e.g. VmmPool stage);
    // otherwise allocates via hipMalloc.
    bool upload_weights(void* external_weight_buf = nullptr,
                        size_t external_weight_cap = 0,
                        hipStream_t stream = nullptr,
                        std::string* err = nullptr);
    bool upload_weights(VmmPool& pool,
                        hipStream_t stream = nullptr,
                        std::string* err = nullptr);
    bool stage_to_vmm(VmmPool& pool,
                      hipStream_t stream = nullptr,
                      std::string* err = nullptr) {
        return upload_weights(pool, stream, err);
    }

    void release_gpu(VmmPool* pool = nullptr);
    void release_device();

    // Required bytes on device for decoder weights and for activation workspace.
    size_t required_weight_bytes() const { return required_weight_bytes_; }
    size_t required_workspace_bytes(int32_t batch_size, int32_t stereo_ch, int32_t latent_frames) const;

    // Execute BigVGAN FP32 decode on GPU:
    // d_latents: [B, C_lat(32), S(2), T_lat] FP32
    // d_waveform_out: [B, S(2), T_lat * hop_length(800)] FP32 in [-1, 1]
    bool decode_gpu(const float* d_latents,
                    float* d_waveform_out,
                    int32_t batch_size,
                    int32_t stereo_ch,
                    int32_t latent_frames,
                    void* d_workspace,
                    size_t workspace_bytes,
                    hipStream_t stream = nullptr,
                    std::string* err = nullptr) const;
    bool decode_gpu(const VmmPool& pool,
                    const float* d_latents,
                    float* d_waveform_out,
                    int32_t batch_size,
                    int32_t stereo_ch,
                    int32_t latent_frames,
                    void* d_workspace,
                    size_t workspace_bytes,
                    hipStream_t stream = nullptr,
                    std::string* err = nullptr) const;

    const AudioVaeSchema& schema() const { return schema_; }
    const Conv1dHostView& dec_in_proj() const { return dec_in_proj_; }
    const Conv1dHostView& conv_pre() const { return conv_pre_; }
    const Conv1dHostView& conv_post() const { return conv_post_; }
    const Activation1dHostView& activation_post() const { return activation_post_; }
    const std::vector<ConvTranspose1dHostView>& ups() const { return ups_; }
    const std::vector<AMPBlock1HostView>& resblocks() const { return resblocks_; }

private:
    struct DeviceConv1d {
        const float* weight = nullptr;
        const float* bias = nullptr;
        int32_t in_ch = 0;
        int32_t out_ch = 0;
        int32_t kernel_size = 0;
        int32_t stride = 1;
        int32_t padding = 0;
        int32_t dilation = 1;
    };
    struct DeviceConvT1d {
        const float* weight = nullptr;
        const float* bias = nullptr;
        int32_t in_ch = 0;
        int32_t out_ch = 0;
        int32_t kernel_size = 0;
        int32_t stride = 1;
        int32_t padding = 0;
    };
    struct DeviceAct1d {
        const float* exp_alpha = nullptr;
        const float* inv_exp_beta = nullptr;
        const float* up_filter = nullptr;
        const float* down_filter = nullptr;
        int32_t channels = 0;
        int32_t up_ratio = 2;
        int32_t down_ratio = 2;
        int32_t up_kernel = 12;
        int32_t down_kernel = 12;
    };
    struct DeviceAMPBlock1 {
        int32_t channels = 0;
        std::vector<DeviceConv1d> convs1;
        std::vector<DeviceConv1d> convs2;
        std::vector<DeviceAct1d> acts;
    };

    SafetensorsMmap mmap_;
    AudioVaeSchema schema_;
    Conv1dHostView dec_in_proj_;
    Conv1dHostView conv_pre_;
    Conv1dHostView conv_post_;
    Activation1dHostView activation_post_;
    std::vector<ConvTranspose1dHostView> ups_;
    std::vector<AMPBlock1HostView> resblocks_;
    size_t required_weight_bytes_ = 0;

    void* owned_weight_mem_ = nullptr;
    const VmmPool* staged_pool_ = nullptr;
    void* staged_base_ = nullptr;
    size_t staged_bytes_ = 0;
    bool weights_uploaded_ = false;
    const float* d_latents_mean_ = nullptr;
    const float* d_latents_std_ = nullptr;
    DeviceConv1d d_dec_in_proj_;
    DeviceConv1d d_conv_pre_;
    DeviceConv1d d_conv_post_;
    DeviceAct1d d_act_post_;
    std::vector<DeviceConvT1d> d_ups_;
    std::vector<DeviceAMPBlock1> d_resblocks_;
};

} // namespace r9700::audio_vae
