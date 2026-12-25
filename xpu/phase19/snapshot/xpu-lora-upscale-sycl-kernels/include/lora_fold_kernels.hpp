// lora_fold_kernels.hpp — xuan-XPU LoRA / Turbo 4-step fold SYCL device kernels.
//
// Mirrors xuan src/models/h3/h3_lora_fold.* (H3LoRAFolder::fold_targets_inplace):
//   dequant INT8 ConvRot W [N,K] (btiled, per-row scale, already Hadamard-rotated)
//   -> FP32 -> inverse-Hadamard ConvRot (unrotate) -> add (alpha/rank)*(B@A)
//   LoRA delta (BF16 lora_A [rank,K] / lora_B [N,rank]) -> Hadamard ConvRot
//   (re-rotate) -> quant -> pack btiled INT8, all in-place on GPU.
//   Multi-LoRA: dequant once, accumulate all deltas in FP32, requant once.
//   strength == 0 short-circuits (0 ms).
//
// Original code, Apache-2.0, derivative of xuan's LoRA fold design. Extends
// item 37 (xpu-lora-upscale host driver) with SYCL device kernels.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Device kernels
// written for icpx -fsycl on B70; host wrapper compiles standalone with C++20.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// xpu/ paths untouched (fallback only).
#pragma once

#include "sycl_compat.hpp"
#include "bf16_rne.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_lora_fold_kernels {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration (mirrors item 37 LoRASpec / LoRALinearTarget)
// ---------------------------------------------------------------------------

struct LoRASpec {
    std::string path;          // LoRA safetensors path (public)
    float strength = 1.0f;     // fold strength; 0.0f short-circuits (0 ms)
    bool is_turbo = false;     // Turbo LoRA 4-step (metadata only)
    float alpha = 1.0f;        // LoRA alpha
    int32_t rank = 8;          // LoRA rank
};

struct LoRALinearTarget {
    std::string model_prefix;      // e.g. "blocks.0.attn.qkv_proj"
    const int8_t* qdata_device = nullptr;   // [tiled_weight_i8_bytes(N,K)] device
    const float* weight_scale_device = nullptr; // [N] f32, device
    int32_t N = 0, K = 0, convrot_group = 256;
    bool weight_preswizzled = false;
};

struct H3BlockFoldTargets {
    int32_t layer_idx = 0;
    // 0: qkv_proj, 1: out_proj, 2: fc1, 3: fc2
    std::vector<LoRALinearTarget> linears;
};

// ---------------------------------------------------------------------------
// Host wrapper — LoRAFolderKernels
//
// Delegates to SYCL device kernels on B70. On this host, the wrapper compiles
// standalone (device pointers treated as host-accessible for validation) but
// the device bodies are stubs returning "needs B70/SYCL".
// ---------------------------------------------------------------------------

class LoRAFolderKernels {
public:
    LoRAFolderKernels() = default;
    ~LoRAFolderKernels() = default;
    LoRAFolderKernels(const LoRAFolderKernels&) = delete;
    LoRAFolderKernels& operator=(const LoRAFolderKernels&) = delete;

    // Single target fold: dequant -> unrotate -> accumulate LoRA delta ->
    // re-rotate -> quant -> pack btiled INT8, in-place on GPU.
    // strength == 0 short-circuits (0 ms).
    bool fold_target_inplace(queue& q,
                             const LoRALinearTarget& target,
                             float strength,
                             const __hip_bfloat16* lora_A_dev,  // [rank, K] bf16
                             const __hip_bfloat16* lora_B_dev,  // [N, rank] bf16
                             int32_t rank, float alpha,
                             std::string* err = nullptr);

    // Multi-LoRA: dequant once, accumulate all deltas in FP32, requant once.
    // targets[i] shares the same base weight; loras applied cumulatively.
    bool fold_multi_lora_inplace(queue& q,
                                 const std::vector<LoRALinearTarget>& targets,
                                 const std::vector<LoRASpec>& loras,
                                 std::string* err = nullptr);

    // Convenience: fold a single block (4 projections).
    bool fold_single_block(queue& q,
                           const H3BlockFoldTargets& block,
                           float strength,
                           const __hip_bfloat16* lora_A_dev,
                           const __hip_bfloat16* lora_B_dev,
                           int32_t rank, float alpha,
                           std::string* err = nullptr);

private:
    // Device kernel launchers (SYCL stubs on this host; real on B70).
    bool launch_dequant_int8_rot(queue& q,
                                 const int8_t* qdata, float* w_rot_f32,
                                 const float* scale, int32_t N, int32_t K,
                                 std::string* err);
    bool launch_hadamard_convrot_f32(queue& q,
                                     float* w, int32_t N, int32_t K,
                                     int32_t group, std::string* err);
    bool launch_gemm_delta_bf16(queue& q,
                                const __hip_bfloat16* A,  // [rank, K]
                                const __hip_bfloat16* B,  // [N, rank]
                                float* delta,             // [N, K] output
                                int32_t N, int32_t K, int32_t rank,
                                float alpha_over_rank, std::string* err);
    bool launch_add_delta_inplace(queue& q, float* w, const float* delta,
                                  int32_t N, int32_t K, std::string* err);
    bool launch_quant_pack_int8(queue& q,
                                int8_t* qdata, const float* w_rot_f32,
                                int32_t N, int32_t K, std::string* err);
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

}  // namespace xpu_lora_fold_kernels
