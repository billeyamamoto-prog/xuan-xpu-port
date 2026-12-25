// xpu_bf16_attn.hpp — bf16 flash attention for the Ref2VA DiT (B70).
// Completed from the delivered prototype (xpu-bf16-attn): bf16 Q/K/V, f32 QK
// dot + f32 online softmax (max-subtract) + f32 PV accumulation -> bf16 out,
// non-causal full attention, separate q/k/v pointers with strides.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstddef>
#include <cmath>

namespace xpu_bf16_attn {
using bf16 = sycl::ext::oneapi::bfloat16;
using namespace sycl;

struct Bf16AttnConfig {
    int32_t D = 128;
    int32_t block_q = 64;
    int32_t block_kv = 64;
    bool causal = false;           // the DiT attention is non-causal (full)
    bool output_f16 = false;       // bf16 only in this completion
    float attn_scale = 0.0f;       // 0 -> 1/sqrt(D)
};

// Launch bf16 flash attention: q/k/v [S, H, D] with q_stride/k_stride/v_stride
// (elements, row stride), out [S, H*D] with out_stride.  Returns a SYCL event.
sycl::event launch_attn_bf16_flash_xpu(
    queue& qu,
    const bf16* q, int64_t q_stride,
    const bf16* k, int64_t k_stride,
    const bf16* v, int64_t v_stride,
    bf16* out, int64_t out_stride,
    int32_t S, int32_t H, int32_t D, float attn_scale,
    const Bf16AttnConfig& cfg = Bf16AttnConfig{});

void bf16_flash_reference_f32(const bf16* q, int64_t q_stride,
                              const bf16* k, int64_t k_stride,
                              const bf16* v, int64_t v_stride,
                              bf16* out, int64_t out_stride,
                              int32_t S, int32_t H, int32_t D, float attn_scale,
                              int32_t n_rows = -1);

}  // namespace xpu_bf16_attn
