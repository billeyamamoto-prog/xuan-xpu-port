#pragma once

#include "r9700/arena.hpp"
#include "r9700/bf16_gemm.hpp"
#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_config.hpp"
#include "models/h3/h3_full_modes.hpp"
#include "models/h3/h3_weight_map.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace r9700::models::h3 {

using H3LoRASpec = H3LoraSpec;

// Describes one quantized ConvRot INT8 linear weight on GPU to be folded in-place.
struct H3QuantLinearFoldTarget {
    std::string model_prefix;      // e.g. "blocks.0.attn.qkv_proj"
    int8_t* qdata_btiled = nullptr;// [tiled_weight_i8_bytes(N, K)] in weight_arena (in-place read/write)
    float* weight_scale = nullptr; // [N] FP32 scale in weight_arena (in-place read/write)
    int32_t N = 0;
    int32_t K = 0;
    int32_t convrot_group = 256;   // 256 (or 64)
};

struct H3BlockFoldTargets {
    int32_t layer_idx = 0;
    std::array<H3QuantLinearFoldTarget, 4> linears; // 0: qkv_proj, 1: out_proj, 2: fc1, 3: fc2
};

struct H3LoRAFoldStats {
    int32_t folded_matrices = 0;
    int32_t skipped_matrices = 0;
    double total_wall_ms = 0.0;
    double gpu_ms = 0.0;
    size_t temp_device_bytes = 0;
    size_t temp_pinned_bytes = 0;
};

// Device kernel launchers in h3_lora_fold.hip (0-spill, 0-scratch, 0-ds_bpermute)
void launch_dequant_inv_convrot_to_f32(
    const int8_t* qdata,
    const float* scale,
    float* out_w_f32,
    int32_t N,
    int32_t K,
    int32_t group_size,
    bool src_btiled,
    hipStream_t stream);

void launch_convrot_requant_pack_btiled(
    float* w_f32_scratch,
    int8_t* out_btiled_i8,
    float* out_scale_f32,
    int8_t* out_rowmajor_i8_opt,
    int32_t N,
    int32_t K,
    int32_t group_size,
    hipStream_t stream,
    uint32_t sr_seed = 0);

void launch_unpack_btiled_i8_to_rowmajor(
    const int8_t* btiled_i8,
    int8_t* out_rowmajor_i8,
    int32_t N,
    int32_t K,
    hipStream_t stream);

void launch_f32_add_to_bf16_inplace(
    __hip_bfloat16* dst_bf16,
    const float* delta_f32,
    int64_t n,
    hipStream_t stream);

class H3LoRAFolder {
public:
    H3LoRAFolder() = default;

    const H3LoRAFoldStats& last_stats() const { return stats_; }

    // Deterministically resolve the exact B-tiled weight & scale pointers allocated inside
    // weight_arena by H3DiTBlock::load_weights (without modifying locked h3_block.{hpp,cpp}).
    static bool resolve_block_arena_targets(
        const SafetensorsMmap& model_st,
        const H3Config& cfg,
        int32_t layer_idx,
        void* block_arena_begin,
        size_t block_arena_bytes,
        H3BlockFoldTargets& out_targets,
        std::string* err = nullptr);

    // Fold a list of quantized linear targets (e.g., 1 block = 4 matrices, or 50 blocks = 200 matrices)
    // in-place on GPU using reusable single-matrix temporary buffers (freed before returning).
    // Short-circuits in 0.00 ms when strength == 0.0f.
    bool fold_targets_inplace(
        const SafetensorsMmap& lora_st,
        const kernels::BlasLtContext& blas,
        const std::vector<H3QuantLinearFoldTarget>& targets,
        float strength,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Multi-LoRA single-quantization fold: dequantizes + unrotates each target matrix once,
    // accumulates all matching LoRA deltas in FP32, and rotates + quantizes to INT8 once.
    // Logs a stderr warning (count + first unmatched key) if any LoRA module is skipped.
    bool fold_targets_inplace(
        std::span<const H3LoRASpec> loras,
        const kernels::BlasLtContext& blas,
        const std::vector<H3QuantLinearFoldTarget>& targets,
        hipStream_t compute_stream,
        std::string* err = nullptr,
        std::span<const std::string> extra_known_prefixes = {});

    // Convenience wrapper for folding all 4 projections of a single block (with optional row-major
    // INT8 output buffers for direct numerical inspection in unit tests).
    bool fold_single_block_inplace(
        const SafetensorsMmap& lora_st,
        const kernels::BlasLtContext& blas,
        const H3BlockFoldTargets& block_targets,
        float strength,
        const std::array<int8_t*, 4>* debug_rowmajor_out,
        hipStream_t compute_stream,
        std::string* err = nullptr);

    // Optional helper to also fold BF16 weights in-place (e.g. token_refiner.* if present in LoRA).
    static bool fold_bf16_weight_inplace(
        const SafetensorsMmap& lora_st,
        const kernels::BlasLtContext& blas,
        const std::string& model_prefix,
        __hip_bfloat16* weight_bf16_dev,
        int32_t N,
        int32_t K,
        float strength,
        hipStream_t stream,
        std::string* err = nullptr);

    static bool fold_bf16_weight_inplace(
        std::span<const H3LoRASpec> loras,
        const kernels::BlasLtContext& blas,
        const std::string& model_prefix,
        __hip_bfloat16* weight_bf16_dev,
        int32_t N,
        int32_t K,
        hipStream_t stream,
        std::string* err = nullptr);

private:
    H3LoRAFoldStats stats_{};
};

} // namespace r9700::models::h3
