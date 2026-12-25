// qwen3vl_encoder_xpu.hpp — Qwen3-VL *text encoder* standalone for Intel XPU (SYCL + oneDNN).
//
// Ports xuan's Qwen3-VL text encoder (Apache-2.0, src/codecs/qwen3vl/) to SYCL.
// Text-only; vision tower handled by the caller's existing module if needed.
//
//   input  : token ids [S] (int32) + mrope position_ids [3, S] (int64)
//   output : hidden states [S, hidden] bf16 (host)
//
// Per layer:
//   input_layernorm (bf16 rmsnorm, fp32 acc)
//   RMSNorm + Hadamard ConvRot + rowwise INT8 dynamic activation quant  (x -> H(x) -> int8)
//   Q/K/V proj : int8 ConvRot linear (w8 a8, per-row f32 scale, weight already rotated)
//   QK RMSNorm (per-head) + 3D M-RoPE (section 24/20/20, theta 5e6, interleaved)
//   GQA causal attention (bf16 WMMA)
//   o_proj (int8 ConvRot linear)  + residual add (fp32 acc)
//   post_attn_layernorm  -> RMSNorm + ConvRot + quant
//   gate_proj + up_proj  (int8 ConvRot linear)
//   SwiGLU -> down_proj (int8 ConvRot linear) + residual add
//
// Original code, Apache-2.0, derivative of xuan's Qwen3-VL encoder design.
//
// PROTOTYPE: this environment has NO DPC++ compiler / Arc B70, so it has NOT
// been compiled. Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_qwen3vl {

using namespace sycl;

// ---------------------------------------------------------------------------
// Model configuration (probed from safetensors, mirrors xuan Qwen3VLConfig)
// ---------------------------------------------------------------------------

struct Qwen3VLConfig {
    std::string te_output_mode;  // phase 17: driver sets cfg_.te_output_mode (metadata "output")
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
    float rope_theta = 5000000.0f;   // Qwen3-VL rope_theta = 5,000,000
    std::vector<int32_t> mrope_section = {24, 20, 20};   // 3D M-RoPE sections
    bool has_final_norm = false;
    // Quantisation (INT8 tensorwise ConvRot, per ComfyUI comfy_quant metadata)
    int32_t convrot_groupsize = 64;   // 64 or 256
    // Workspace
    int32_t max_seq_len = 6144;
    // XMX fast path (B70 only; requires -DXPU_USE_XMX_KERNELS + xpu-xmx-kernels)
    bool use_xmx = false;             // delegate QKV/gate/up/down/o_proj GEMMs +
                                       // RMSNorm+RoPE to XmxKernels; scalar SYCL
                                       // fallback when false or XMX reports error
};

// Weight view for one int8 ConvRot linear layer. All pointers are DEVICE
// pointers; the host only stages them once at load().
struct QuantWeightView {
    const int8_t* qweight = nullptr;   // [N, K] int8, already Hadamard-rotated
    const float*  w_scale = nullptr;   // [N]  f32 per output row
    int32_t N = 0, K = 0;
};

// Runtime buffers owned by the caller (device, single copy). Layout is fixed by
// allocate_workspace(); the encoder only computes offsets.
struct RuntimeBuffers {
    // Weights (device, staged once)
    const __hip_bfloat16* embed_tokens = nullptr;   // [vocab, hidden] bf16
    // per layer
    std::vector<const __hip_bfloat16*> input_ln_w;   // [hidden]
    std::vector<const __hip_bfloat16*> post_attn_ln_w; // [hidden]
    std::vector<const __hip_bfloat16*> q_norm_w;     // [head_dim]
    std::vector<const __hip_bfloat16*> k_norm_w;     // [head_dim]
    std::vector<QuantWeightView> q_proj, k_proj, v_proj, o_proj;
    std::vector<QuantWeightView> gate_proj, up_proj, down_proj;

    // Activations / workspace (device)
    float* hidden_f32 = nullptr;            // [max_seq, hidden]  (fp32 residual stream; kernels take float*)
    __hip_bfloat16* norm_buf = nullptr;     // [max_seq, hidden]
    int8_t* quant_a = nullptr;              // [pad(S), max(hidden,q_dim,inter)]
    float* quant_scale = nullptr;           // [pad(S)]
    __hip_bfloat16* q = nullptr;            // [max_seq, q_dim]
    __hip_bfloat16* k = nullptr;            // [max_seq, kv_dim]
    __hip_bfloat16* v = nullptr;            // [max_seq, kv_dim]
    __hip_bfloat16* attn_out = nullptr;     // [max_seq, q_dim]
    __hip_bfloat16* proj_out = nullptr;     // [max_seq, hidden]
    __hip_bfloat16* mlp_gate = nullptr;     // [max_seq, intermediate]
    __hip_bfloat16* mlp_up = nullptr;       // [max_seq, intermediate]
    __hip_bfloat16* mlp_act = nullptr;      // [max_seq, intermediate]
    int32_t* token_ids = nullptr;           // [max_seq]
    int64_t* pos_ids_3xs = nullptr;         // [3, max_seq]
    float* rope_cos = nullptr;              // [max_seq, head_dim/2]
    float* rope_sin = nullptr;              // [max_seq, head_dim/2]
    void* attn_workspace = nullptr;         // attention scratch
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

struct EncodeResult {
    std::vector<__hip_bfloat16> hidden_bf16;   // [S, hidden] on host
    std::vector<float> hidden_f32;             // [S, hidden] on host (optional)
    int32_t seq_len = 0;
    int32_t hidden_size = 0;
};

class Qwen3VLEncoderXpu {
public:
    Qwen3VLEncoderXpu() = default;
    ~Qwen3VLEncoderXpu() = default;
    Qwen3VLEncoderXpu(const Qwen3VLEncoderXpu&) = delete;
    Qwen3VLEncoderXpu& operator=(const Qwen3VLEncoderXpu&) = delete;

    // Probe safetensors (host mmap, zero GPU calls): validate architecture,
    // reject INT4/NF4/AWQ/GPTQ, fill config. Pure CPU.
    bool open_and_probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_probed() const noexcept { return probed_; }
    const Qwen3VLConfig& config() const noexcept { return cfg_; }

    // Worst-case device bytes for (max_seq_len). Caller allocates one device
    // buffer and passes it to stage(). Includes weights + activations.
    size_t plan_device_bytes(int32_t max_seq_len) const;

    // Stage weights + build kernels. Single device copy of weights through
    // caller-provided pinned staging (see BUILD.md). queue must be in-order GPU.
    bool stage(queue& q, void* device_buffer, size_t device_bytes,
               std::string* err = nullptr);
    bool is_staged() const noexcept { return staged_; }
    void release();  // frees device sub-allocations inside the caller's buffer

    // Full forward: embed -> 50 LM layers -> hidden [S, hidden] bf16 on host.
    // token_ids [S] host, mrope_pos [3, S] host (or nullptr for 0..S-1).
    bool encode(const int32_t* token_ids, int32_t S,
                const int64_t* mrope_pos_3xs,
                EncodeResult& out, std::string* err = nullptr);

private:
    Qwen3VLConfig cfg_{};
    bool probed_ = false;
    bool staged_ = false;
    queue* q_ = nullptr;

    // Sub-ranges inside the caller's device buffer (computed by stage()).
    RuntimeBuffers rb_;
};

}  // namespace xpu_qwen3vl
