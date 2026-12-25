// lora_fold_xpu.hpp — xuan-XPU LoRA / Turbo 4-step fold (Intel XPU, SYCL).
//
// Mirrors xuan src/models/h3/h3_lora_fold.* (Apache-2.0):
//   H3LoRAFolder::fold_targets_inplace: dequant INT8 ConvRot W [N,K] (btiled,
//   per-row scale, already Hadamard-rotated) -> FP32 -> add (alpha/rank)*(B@A)
//   LoRA delta -> Hadamard ConvRot -> quant -> pack btiled INT8, all in-place on
//   GPU. Multi-LoRA: dequant once, accumulate all deltas in FP32, requant once.
//   strength == 0 short-circuits (0 ms). BF16 weights (token_refiner.*) also
//   supported via fold_bf16_weight_inplace.
//
// Original code, Apache-2.0, derivative of xuan's Qwen3-VL/DiT LoRA fold design.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Build +
// validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no overcommit; existing DiT /
// dense/p10 paths untouched (fallback only).
#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace xpu_lora_upscale {

using namespace sycl;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct LoRASpec {
    std::string path;          // LoRA safetensors path (public)
    float strength = 1.0f;     // fold strength; 0.0f short-circuits (0 ms)
    bool is_turbo = false;     // Turbo LoRA 4-step (metadata only, no runtime diff)
};

struct LoRALinearTarget {
    std::string model_prefix;      // e.g. "blocks.0.attn.qkv_proj"
    const int8_t* qdata_device = nullptr;   // [tiled_weight_i8_bytes(N,K)] device
    const float*  weight_scale_device = nullptr; // [N] f32, device
    int32_t N = 0, K = 0, convrot_group = 256;
    bool weight_preswizzled = false; // true when B-tile preswizzle baked in
};

struct H3BlockFoldTargets {
    int32_t layer_idx = 0;
    std::array<LoRALinearTarget, 4> linears; // 0: qkv_proj, 1: out_proj, 2: fc1, 3: fc2
};

struct LoRAFoldConfig {
    std::vector<LoRASpec> loras;           // multi-LoRA, merged in one fold
    int32_t convrot_group = 256;           // 64 or 256
    bool preswizzle = true;                // target tiled layout preswizzled
    bool debug_rowmajor = false;           // optional row-major INT8 debug output
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

class LoRAFolderXpu {
public:
    LoRAFolderXpu() = default;
    ~LoRAFolderXpu() = default;
    LoRAFolderXpu(const LoRAFolderXpu&) = delete;
    LoRAFolderXpu& operator=(const LoRAFolderXpu&) = delete;

    // Probe DiT safetensors (host mmap, 0 GPU): resolve the 4 linear targets per
    // layer (qkv_proj, out_proj, fc1, fc2) into device pointers inside the
    // caller's weight arena (sub-allocated by the caller's VmmPool).
    bool probe_dit_targets(const std::string& dit_safetensors,
                           int32_t num_layers,
                           std::vector<H3BlockFoldTargets>& blocks,
                           std::string* err = nullptr);
    bool is_probed() const noexcept { return probed_; }

    // Single fold: dequant -> unrotate -> accumulate LoRA delta -> requant ->
    // pack btiled INT8, in-place on GPU. Multi-LoRA: dequant once, accumulate
    // all deltas in FP32, requant once. strength == 0 short-circuits (0 ms).
    bool fold_inplace(queue& q,
                      const std::vector<LoRALinearTarget>& targets,
                      float strength,
                      queue& stream,
                      std::string* err = nullptr);

    // Convenience: fold a single block (4 projections), optional debug row-major
    // INT8 output for direct numerical inspection in unit tests.
    bool fold_single_block(queue& q,
                           const H3BlockFoldTargets& block,
                           float strength,
                           queue& stream,
                           std::string* err = nullptr);

    bool is_probed_and_ready() const noexcept { return probed_; }
    void release();

private:
    bool probed_ = false;
};

// Convenience: is Turbo/Lora enabled?
inline bool lora_enabled(const std::vector<LoRASpec>& loras) {
    for (const auto& l : loras) {
        if (l.strength > 0.0f && !l.path.empty()) return true;
    }
    return false;
}

}  // namespace xpu_lora_upscale
