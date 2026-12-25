// stage_runtime.hpp — xuan-XPU TE / VAE stage() host runtime completion (SYCL).
//
// Completes stage() for:
//   * Qwen3VLEncoderXpu  (item 23, xpu-qwen3vl-encoder)
//   * VideoVaeEncoderXpu (item 17, xpu-video-vae-encode)
//   * AudioVaeXpu        (item 27, xpu-av-vd)
//   * VideoVaeDecoderXpu (item 27, xpu-av-vd)
//
// stage() sub-allocates the caller-provided device buffer into per-tensor device
// views, issues one pinned-staging H2D q.memcpy per weight tensor, and sets up
// activation workspace from plan_device_bytes(). All kernels see device pointers
// only; weights copied once via pinned staging; single kernel launch ≤ 98,304
// work-items (enforced by existing for_each_1d batching); no weight overcommit.
//
// Original code, Apache-2.0, derivative of xuan's TE/VAE codec designs.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 /
// SYCL headers compile standalone. Device kernel bodies already exist in the
// existing per-module src/sycl_kernels.cpp files (correctness-first scalar SYCL,
// to be replaced with XMX joint_matrix / oneDNN on B70).
//
// Safety rules: independent module (xpu-te-vae-stage-runtime/ only); no edits to
// existing xpu/ paths; no private files/keys/personal data; device pointers only
// in kernels; pinned staging once per tensor; single kernel ≤ 98,304 work-items;
// no weight overcommit.
//
// Build: g++ -O2 -std=c++20 -I include ... -o stage_runtime_test  (host only)
//        icpx -fsycl -O3 -std=c++20 ... (B70, full SYCL)
// See BUILD.md for details.
//
// —— 外鄉人 (Orca), item 60.

#pragma once

#include "sycl_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sycl {
class queue;
}

// ============================================================================
// Weight tensor descriptor: caller provides host pointer + shape + dtype.
// stage() sub-allocates device memory for each tensor and copies via pinned
// staging, returning device pointers in dev_ptr.
// ============================================================================

namespace xpu_te_vae_stage {

enum class DType : int8_t {
    F32 = 0, F16 = 1, BF16 = 2, F64 = 3, I8 = 4, U8 = 5,
};

struct WeightTensor {
    const void* host_ptr = nullptr;   // host pointer to weight data
    std::vector<int64_t> shape;       // tensor shape
    DType dtype = DType::F32;         // data type
    std::string name;                 // name for error messages
    void* dev_ptr = nullptr;          // OUTPUT: device pointer after stage()
};

// dtype_size / tensor_nbytes helpers (defined in src/stage_runtime.cpp).
size_t dtype_size(DType dt);
size_t tensor_nbytes(const WeightTensor& w);

// ============================================================================
// StageContext — sub-allocator + pinned staging for a single device buffer
// ============================================================================

class StageContext {
public:
    StageContext(void* device_buffer, size_t device_bytes)
        : base_(static_cast<uint8_t*>(device_buffer)),
          total_(device_bytes), offset_(0) {}

    // Allocate nbytes (256-byte aligned) from device buffer.
    // Returns device pointer or nullptr if out of space.
    uint8_t* alloc_weights(size_t nbytes);

    // Allocate activation workspace (same as alloc_weights).
    uint8_t* alloc_activations(size_t nbytes) { return alloc_weights(nbytes); }

    size_t used() const { return offset_; }
    size_t remaining() const { return total_ - offset_; }
    size_t total() const { return total_; }

private:
    uint8_t* base_ = nullptr;
    size_t total_ = 0;
    size_t offset_ = 0;
};

// ============================================================================
// PinnedStaging — single pinned host buffer for H2D copies
// ============================================================================

class PinnedStaging {
public:
    PinnedStaging() = default;
    ~PinnedStaging();

    bool init(sycl::queue& q, size_t nbytes, std::string* err = nullptr);
    void release(sycl::queue& q);

    // Copy host->device via pinned staging: host_ptr -> pinned -> dev_ptr.
    bool h2d(sycl::queue& q, void* dev_ptr, const void* host_ptr,
        size_t nbytes, std::string* err = nullptr);

    uint8_t* host_ptr() const { return host_ptr_; }
    size_t size() const { return size_; }

private:
    uint8_t* host_ptr_ = nullptr;
    size_t size_ = 0;
    sycl::queue* q_ = nullptr;
};

// ============================================================================
// Stage all weights: sub-allocate device_buffer, copy each weight via pinned
// staging, fill in dev_ptr for each WeightTensor.
// ============================================================================

bool stage_weights(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    std::vector<WeightTensor>& weights,
    std::string* err = nullptr);

// ============================================================================
// Qwen3VL Encoder stage()
// Mirrors xpu-qwen3vl-encoder include/qwen3vl_encoder_xpu.hpp
// ============================================================================

struct Qwen3VLConfig {
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_heads = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t q_dim = 0;
    int32_t kv_dim = 0;
    int32_t intermediate_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    std::vector<int32_t> mrope_section = {24, 20, 20};
    bool has_final_norm = false;
    int32_t convrot_groupsize = 64;
    int32_t max_seq_len = 6144;
};

struct Qwen3VLWeightViews {
    const __hip_bfloat16* embed_tokens = nullptr;
    std::vector<const __hip_bfloat16*> input_ln_w;
    std::vector<const __hip_bfloat16*> post_attn_ln_w;
    std::vector<const __hip_bfloat16*> q_norm_w;
    std::vector<const __hip_bfloat16*> k_norm_w;
    struct QWeightView {
        const int8_t* qweight = nullptr;
        const float* w_scale = nullptr;
        int32_t N = 0, K = 0;
    };
    std::vector<QWeightView> q_proj, k_proj, v_proj, o_proj;
    std::vector<QWeightView> gate_proj, up_proj, down_proj;
};

struct Qwen3VLActViews {
    __hip_bfloat16* hidden_f32 = nullptr;
    __hip_bfloat16* norm_buf = nullptr;
    int8_t* quant_a = nullptr;
    float* quant_scale = nullptr;
    __hip_bfloat16* q = nullptr;
    __hip_bfloat16* k = nullptr;
    __hip_bfloat16* v = nullptr;
    __hip_bfloat16* attn_out = nullptr;
    __hip_bfloat16* proj_out = nullptr;
    __hip_bfloat16* mlp_gate = nullptr;
    __hip_bfloat16* mlp_up = nullptr;
    __hip_bfloat16* mlp_act = nullptr;
    int32_t* token_ids = nullptr;
    int64_t* pos_ids_3xs = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    void* attn_workspace = nullptr;
};

bool stage_qwen3vl_encoder(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    const Qwen3VLConfig& cfg,
    const __hip_bfloat16* embed_tokens,
    const std::vector<const __hip_bfloat16*>& input_ln_w,
    const std::vector<const __hip_bfloat16*>& post_attn_ln_w,
    const std::vector<const __hip_bfloat16*>& q_norm_w,
    const std::vector<const __hip_bfloat16*>& k_norm_w,
    const std::vector<const int8_t*>& q_proj_qweight,
    const std::vector<const float*>& q_proj_w_scale,
    const std::vector<const int8_t*>& k_proj_qweight,
    const std::vector<const float*>& k_proj_w_scale,
    const std::vector<const int8_t*>& v_proj_qweight,
    const std::vector<const float*>& v_proj_w_scale,
    const std::vector<const int8_t*>& o_proj_qweight,
    const std::vector<const float*>& o_proj_w_scale,
    const std::vector<const int8_t*>& gate_proj_qweight,
    const std::vector<const float*>& gate_proj_w_scale,
    const std::vector<const int8_t*>& up_proj_qweight,
    const std::vector<const float*>& up_proj_w_scale,
    const std::vector<const int8_t*>& down_proj_qweight,
    const std::vector<const float*>& down_proj_w_scale,
    Qwen3VLWeightViews& w_views,
    Qwen3VLActViews& a_views,
    std::string* err = nullptr);

// ============================================================================
// Video VAE Encoder stage()
// Mirrors xpu-video-vae-encode include/video_vae_encode_xpu.hpp
// ============================================================================

struct EncoderSchema {
    int32_t in_channels = 0;
    int32_t base_channels = 0;
    int32_t out_channels = 3;
    int32_t moments_channels = 0;
    int32_t z_channels = 0;
    int32_t num_levels = 0;
    int32_t total_res_blocks = 0;
    int32_t num_downsamples = 0;
    int32_t spatial_ratio = 16;
    int32_t temporal_ratio = 4;
    int32_t clip_length = 17;
    int32_t token_drop = 3;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;
    bool has_quant_conv = false;
    std::vector<int32_t> space_down;
    std::vector<int32_t> time_down;
    // level_max_blk[lv] = highest block index (inclusive) at downsample level lv.
    std::vector<int32_t> level_max_blk;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

struct VideoVaeWeightViews {
    const float* conv_in_w = nullptr;
    const float* conv_in_b = nullptr;
    std::vector<const float*> norm1_w, norm1_b;
    std::vector<const float*> norm2_w, norm2_b;
    std::vector<const float*> conv1_w, conv1_b;
    std::vector<const float*> conv2_w, conv2_b;
    std::vector<const float*> nin_w, nin_b;
    const float* norm_out_w = nullptr;
    const float* norm_out_b = nullptr;
    const float* conv_out_w = nullptr;
    const float* conv_out_b = nullptr;
    const float* quant_conv_w = nullptr;
    const float* quant_conv_b = nullptr;
    const float* latents_mean = nullptr;
    const float* latents_b = nullptr;
};

bool stage_video_vae_encoder(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    const EncoderSchema& schema,
    const float* conv_in_w, const float* conv_in_b,
    const std::vector<const float*>& norm1_w, const std::vector<const float*>& norm1_b,
    const std::vector<const float*>& norm2_w, const std::vector<const float*>& norm2_b,
    const std::vector<const float*>& conv1_w, const std::vector<const float*>& conv1_b,
    const std::vector<const float*>& conv2_w, const std::vector<const float*>& conv2_b,
    const std::vector<const float*>& nin_w, const std::vector<const float*>& nin_b,
    const float* norm_out_w, const float* norm_out_b,
    const float* conv_out_w, const float* conv_out_b,
    const float* quant_conv_w, const float* quant_conv_b,
    const float* latents_mean, const float* latents_std,
    VideoVaeWeightViews& w_views,
    std::string* err = nullptr);

// ============================================================================
// Audio VAE stage()
// Mirrors xpu-av-vd include/xpu_av_vd_xpu.hpp
// ============================================================================

struct AudioVaeConfig {
    int32_t sample_rate = 32000;
    int32_t latent_channels = 32;
    int32_t latent_dim = 2048;
    int32_t upsample_initial_ch = 1024;
    int32_t num_upsamples = 7;
    int32_t num_kernels = 3;
    int32_t hop_length = 800;
    std::vector<int32_t> upsample_rates;
    std::vector<int32_t> upsample_kernel_sizes;
    std::vector<int32_t> stage_channels;
    std::vector<int32_t> resblock_kernel_sizes;
    std::vector<std::vector<int32_t>> resblock_dilations;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

struct AudioVaeWeightViews {
    const float* dec_in_proj_w = nullptr;
    const float* dec_in_proj_b = nullptr;
    const float* conv_pre_w = nullptr;
    const float* conv_pre_b = nullptr;
    std::vector<const float*> up_w;
    std::vector<const float*> up_b;
    std::vector<std::vector<const float*>> res_conv1_w;
    std::vector<std::vector<const float*>> res_conv1_b;
    std::vector<std::vector<const float*>> res_conv2_w;
    std::vector<std::vector<const float*>> res_conv2_b;
    std::vector<const float*> up_filter;
    std::vector<const float*> down_filter;
};

bool stage_audio_vae(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    const AudioVaeConfig& cfg,
    const float* dec_in_proj_w, const float* dec_in_proj_b,
    const float* conv_pre_w, const float* conv_pre_b,
    const std::vector<const float*>& up_w,
    const std::vector<const float*>& up_b,
    const std::vector<std::vector<const float*>>& res_conv1_w,
    const std::vector<std::vector<const float*>>& res_conv1_b,
    const std::vector<std::vector<const float*>>& res_conv2_w,
    const std::vector<std::vector<const float*>>& res_conv2_b,
    const std::vector<const float*>& up_filter,
    const std::vector<const float*>& down_filter,
    AudioVaeWeightViews& w_views,
    std::string* err = nullptr);

// ============================================================================
// Video VAE Decoder stage()
// Mirrors xpu-av-vd include/xpu_av_vd_xpu.hpp
// ============================================================================

struct VideoVaeDecoderConfig {
    int32_t z_channels = 24, out_channels = 3;
    int32_t patch_size = 16, patch_size_t = 4;
    int32_t decoder_dim = 3072, decoder_heads = 32, decoder_head_dim = 64;
    int32_t decoder_ffn_inner = 4096, decoder_layers = 36;
    int32_t num_register_tokens = 4;
    float rope_theta = 100.0f, rope_ratio = 0.75f;
    int32_t rope_rot_dim = 48;
    int32_t clip_length = 17, token_drop = 3;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
};

struct VideoVaeDecoderWeightViews {
    const float* post_quant_conv_w = nullptr;
    const float* post_quant_conv_b = nullptr;
    const float* x_embedder_w = nullptr;
    const float* x_embedder_b = nullptr;
    const float* register_tokens = nullptr;
    std::vector<const float*> norm1_w;
    std::vector<const float*> qkv_w, qkv_b;
    std::vector<const float*> out_w, out_b;
    std::vector<const float*> ffn1_w, ffn1_b;
    std::vector<const float*> ffn2_w, ffn2_b;
    const float* final_norm_w = nullptr;
    const float* final_norm_b = nullptr;
    const float* proj_out_w = nullptr;
    const float* proj_out_b = nullptr;
};

bool stage_video_vae_decoder(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    const VideoVaeDecoderConfig& cfg,
    const float* post_quant_conv_w, const float* post_quant_conv_b,
    const float* x_embedder_w, const float* x_embedder_b,
    const float* register_tokens,
    const std::vector<const float*>& norm1_w,
    const std::vector<const float*>& qkv_w, const std::vector<const float*>& qkv_b,
    const std::vector<const float*>& out_w, const std::vector<const float*>& out_b,
    const std::vector<const float*>& ffn1_w, const std::vector<const float*>& ffn1_b,
    const std::vector<const float*>& ffn2_w, const std::vector<const float*>& ffn2_b,
    const float* final_norm_w, const float* final_norm_b,
    const float* proj_out_w, const float* proj_out_b,
    VideoVaeDecoderWeightViews& w_views,
    std::string* err = nullptr);

}  // namespace xpu_te_vae_stage
