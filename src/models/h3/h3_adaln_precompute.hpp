#pragma once

#include "r9700/arena.hpp"
#include "r9700/kernels.hpp"
#include "r9700/safetensors.hpp"
#include "r9700/types.hpp"
#include "models/h3/h3_block.hpp"
#include "models/h3/h3_config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace r9700::models::h3 {

struct H3AdalnTable {
    int32_t num_layers = 0;
    int32_t M_all = 0;
    int32_t n_mod = 3;
    int32_t hidden = 0;

    // Base device pointer in StaticArena: layout [num_layers, 6, M_all * n_mod, hidden]
    __hip_bfloat16* base_ptr = nullptr;
    size_t per_tensor_elems = 0; // M_all * n_mod * hidden
    size_t per_layer_elems  = 0; // 6 * per_tensor_elems
    size_t total_bytes      = 0;

    static size_t required_bytes(int32_t num_layers, int32_t M_all, int32_t n_mod, int32_t hidden) {
        const size_t elems = static_cast<size_t>(num_layers) * 6ULL *
                             static_cast<size_t>(M_all) * static_cast<size_t>(n_mod) *
                             static_cast<size_t>(hidden);
        return (elems * sizeof(__hip_bfloat16) + 255ULL) & ~255ULL;
    }

    bool allocate(StaticArena& arena, int32_t layers, int32_t m_all, int32_t n_modalities, int32_t hidden_size);

    std::array<__hip_bfloat16*, 6> layer_ptrs(int layer) const {
        __hip_bfloat16* lbase = base_ptr + static_cast<size_t>(layer) * per_layer_elems;
        return {
            lbase + 0 * per_tensor_elems, // shift_msa
            lbase + 1 * per_tensor_elems, // scale_msa
            lbase + 2 * per_tensor_elems, // gate_msa
            lbase + 3 * per_tensor_elems, // shift_mlp
            lbase + 4 * per_tensor_elems, // scale_mlp
            lbase + 5 * per_tensor_elems  // gate_mlp
        };
    }

    void bind_layer_to_workspace(int layer, H3BlockWorkspace& ws) const {
        const auto ptrs = layer_ptrs(layer);
        ws.shift_msa = ptrs[0];
        ws.scale_msa = ptrs[1];
        ws.gate_msa  = ptrs[2];
        ws.shift_mlp = ptrs[3];
        ws.scale_mlp = ptrs[4];
        ws.gate_mlp  = ptrs[5];
    }
};

struct H3AdalnPrecomputeStats {
    double total_wall_ms = 0.0;
    double pipeline_wall_ms = 0.0;
    double alloc_free_ms = 0.0;
    double gpu_dma_ms = 0.0;
    size_t table_bytes = 0;
    size_t temp_pinned_bytes = 0;
    size_t temp_device_bytes = 0;
    int pack_threads = 1;
};

class H3AdalnPrecomputer {
public:
    H3AdalnPrecomputer() = default;

    void set_pack_threads(int threads) { pack_threads_ = (threads > 0) ? threads : 1; }
    int pack_threads() const { return pack_threads_; }
    const H3AdalnPrecomputeStats& last_stats() const { return stats_; }

    bool precompute(
        const SafetensorsMmap& st,
        const H3Config& cfg,
        const __hip_bfloat16* t_emb_all_dev,
        int32_t M_all,
        StaticArena& table_arena,
        H3AdalnTable& out_table,
        hipStream_t compute_stream,
        std::string* err = nullptr);

private:
    int pack_threads_ = 4;
    H3AdalnPrecomputeStats stats_{};
};

// Pruned AdaLN small-dim projection kernel: out[m, n] = silu(t_emb[m, :]) @ W[n, :]^T + bias[n]
// Supports W/bias in BF16, F16, or F32 (DType enum from r9700/types.hpp).
hipError_t launch_pruned_adaln_linear_bf16(
    const __hip_bfloat16* t_emb_dev, // [M_all, in_dim]
    const void* weight_dev,          // [out_features, in_dim]
    DType weight_dtype,
    const void* bias_dev,            // [out_features] or nullptr
    DType bias_dtype,
    __hip_bfloat16* out_raw_bf16,    // [M_all, out_features]
    int32_t M_all,
    int32_t in_dim,
    int32_t out_features,
    hipStream_t stream);

} // namespace r9700::models::h3
