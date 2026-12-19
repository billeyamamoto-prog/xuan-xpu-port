#pragma once

#include "r9700/safetensors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace r9700::h3 {

// Fun-ControlNet Union 2.0 supported conditioning modes.
enum class ControlMode : uint32_t {
    Canny = 0,
    Depth = 1,
    Pose = 2,
    Tile = 3,
    Inpaint = 4,
    Count = 5
};

constexpr uint32_t control_mode_bit(ControlMode m) {
    return 1u << static_cast<uint32_t>(m);
}

const char* control_mode_name(ControlMode mode);
bool parse_control_mode(const std::string& name, ControlMode* out_mode);

// Dynamically probed architecture specification from safetensors header.
struct ControlNetProbedSpec {
    int num_control_blocks = 0;
    std::vector<int> block_indices;       // Sorted control_blocks.<idx> indices
    std::vector<int> injection_block_map; // Maps local block i -> main DiT block_idx

    int hidden_dim = 0;
    int out_hidden_dim = 0;
    int in_channels = 0;
    int patch_t = 1;
    int patch_h = 1;
    int patch_w = 1;
    int patch_in_dim = 0;

    int num_heads = 0;
    int head_dim = 0;
    int ffn_dim = 0;
    int cond_dim = 0;

    int num_union_modes = static_cast<int>(ControlMode::Count);
    uint32_t supported_union_mask = 0x1Fu; // Canny | Depth | Pose | Tile | Inpaint

    bool has_union_embed = false;
    bool has_before_proj = false;
    bool has_qk_norm = false;
    bool ffn_is_swiglu = true;

    size_t weight_elem_bytes = 2;
};

// Single Union control branch input (supports pre-patchified tokens or 3D [C, T, H, W] volume).
struct ControlBranchCondition {
    ControlMode mode = ControlMode::Canny;
    float scale = 1.0f;

    // Option A: Pre-patchified tokens [seq_len, patch_in_dim]
    std::vector<float> patch_tokens;

    // Option B: Raw 3D conditioning tensor [in_channels, t_dim, h_dim, w_dim] in CTHW order
    std::vector<float> spatial_cthw;
    int t_dim = 0;
    int h_dim = 0;
    int w_dim = 0;

    // Optional per-token [seq_len] known-region mask for Inpaint Union conditioning (1=keep, 0=fill)
    std::vector<float> inpaint_mask;
};

// Residual injection table mapping main DiT block_idx -> [seq_len * out_hidden_dim] residual.
struct ControlResidualTable {
    int64_t seq_len = 0;
    int hidden_dim = 0;
    std::unordered_map<int, std::vector<float>> block_residuals;

    void clear();
    bool has_block(int main_block_idx) const;
    const std::vector<float>* find(int main_block_idx) const;
    void accumulate(int main_block_idx, std::span<const float> delta, float scale = 1.0f);
    bool inject_into(int main_block_idx, std::span<float> main_hidden, float global_scale = 1.0f) const;
    float max_abs_value() const;
};

// Configuration for 1-block VmmPool VRAM budget planner on 32GB R9700.
struct VmmBudgetConfig {
    int64_t seq_len = 32760;
    size_t total_vram_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;        // 32 GiB R9700
    size_t main_model_vram_bytes = 22ULL * 1024ULL * 1024ULL * 1024ULL;   // Main H3 DiT + KV/workspace
    size_t min_safety_headroom_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;// >= 2 GiB safety margin
    size_t vmm_page_bytes = 2ULL * 1024ULL * 1024ULL;                     // 2 MiB VMM granularity
    size_t activation_elem_bytes = 2;                                     // BF16 runtime activations
    bool prefetch_double_buffer = false;                                  // Strict 1-block slot by default
};

struct VmmBlockRotationStep {
    int step_index = 0;
    int control_block_idx = 0;
    int target_main_block_idx = 0;
    int vmm_slot_id = 0;
    int evicted_control_block_idx = -1;
    size_t vmm_slot_offset_bytes = 0;
    size_t mapped_bytes = 0;
};

struct Vmm1BlockBudgetPlan {
    size_t resident_stem_bytes = 0;
    size_t single_block_slot_bytes = 0;
    size_t rotating_vmm_pool_bytes = 0;
    size_t activation_scratch_bytes = 0;
    size_t residual_table_bytes = 0;
    size_t peak_controlnet_vram_bytes = 0;
    size_t naive_all_blocks_vram_bytes = 0;
    size_t saved_vram_bytes = 0;
    size_t available_after_main_bytes = 0;
    size_t safety_margin_after_peak_bytes = 0;
    bool fits_r9700_budget = false;
    std::vector<VmmBlockRotationStep> rotation_schedule;
};

bool probe_controlnet_spec(
    const SafetensorsMmap& st,
    ControlNetProbedSpec* out_spec,
    int num_main_blocks = 0,
    std::string* err = nullptr);

bool probe_controlnet_spec_from_file(
    const std::string& path,
    ControlNetProbedSpec* out_spec,
    int num_main_blocks = 0,
    std::string* err = nullptr);

Vmm1BlockBudgetPlan plan_1block_vmm_budget(
    const ControlNetProbedSpec& spec,
    const VmmBudgetConfig& cfg = {});

// Complete unpruned 6-way AdaLN-Zero H3 Control Block weights.
struct H3ControlBlockWeights {
    int block_idx = 0;

    // Full unpruned AdaLN-Zero: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
    std::vector<float> adaln_weight;       // [6 * hidden_dim, cond_dim] (optional if table-only)
    std::vector<float> adaln_bias;         // [6 * hidden_dim]
    std::vector<float> scale_shift_table;  // [6 * hidden_dim] additive base modulation

    // Self-Attention projections
    std::vector<float> q_weight;           // [hidden_dim, hidden_dim]
    std::vector<float> q_bias;             // [hidden_dim]
    std::vector<float> k_weight;           // [hidden_dim, hidden_dim]
    std::vector<float> k_bias;             // [hidden_dim]
    std::vector<float> v_weight;           // [hidden_dim, hidden_dim]
    std::vector<float> v_bias;             // [hidden_dim]
    std::vector<float> out_weight;         // [hidden_dim, hidden_dim]
    std::vector<float> out_bias;           // [hidden_dim]

    // Optional per-head/full QK RMSNorm
    std::vector<float> norm_q_weight;      // [hidden_dim] or [head_dim]
    std::vector<float> norm_k_weight;      // [hidden_dim] or [head_dim]

    // FFN (SwiGLU: gate/up/down, or GELU: up/down)
    std::vector<float> ffn_gate_weight;    // [ffn_dim, hidden_dim]
    std::vector<float> ffn_gate_bias;      // [ffn_dim]
    std::vector<float> ffn_up_weight;      // [ffn_dim, hidden_dim]
    std::vector<float> ffn_up_bias;        // [ffn_dim]
    std::vector<float> ffn_down_weight;    // [hidden_dim, ffn_dim]
    std::vector<float> ffn_down_bias;      // [hidden_dim]

    // Zero-initialized residual output projection for this control block
    std::vector<float> after_proj_weight;  // [out_hidden_dim, hidden_dim]
    std::vector<float> after_proj_bias;    // [out_hidden_dim]
};

class H3ControlNetEngine {
public:
    H3ControlNetEngine() = default;

    bool load_from_mmap(
        const SafetensorsMmap& st,
        int num_main_blocks = 0,
        std::string* err = nullptr);

    bool load_from_file(
        const std::string& path,
        int num_main_blocks = 0,
        std::string* err = nullptr);

    const ControlNetProbedSpec& spec() const { return spec_; }
    const std::vector<H3ControlBlockWeights>& blocks() const { return blocks_; }

    void set_injection_map(std::vector<int> main_block_indices);

    // Evaluates all 6 unpruned AdaLN modulation vectors for block `local_idx`:
    // [0]=shift_msa, [1]=scale_msa, [2]=gate_msa, [3]=shift_mlp, [4]=scale_mlp, [5]=gate_mlp.
    bool compute_unpruned_adaln(
        int local_idx,
        std::span<const float> temb,
        std::array<std::vector<float>, 6>* out_modulations,
        std::string* err = nullptr) const;

    // Native CPU forward of Fun-ControlNet Union 2.0:
    // Control PatchEmbed + Union Condition Fusion + before_proj + N x H3ControlBlock (unpruned AdaLN)
    // + zero-init after_proj -> ControlResidualTable.
    bool forward_cpu(
        std::span<const float> main_hidden,
        std::span<const float> temb,
        int64_t seq_len,
        const std::vector<ControlBranchCondition>& union_conditions,
        ControlResidualTable* out_residuals,
        float global_control_scale = 1.0f,
        std::string* err = nullptr) const;

private:
    ControlNetProbedSpec spec_;

    // Control PatchEmbed
    std::vector<float> patch_embed_weight_; // [hidden_dim, patch_in_dim]
    std::vector<float> patch_embed_bias_;   // [hidden_dim]

    // Union mode conditioning embedding [num_union_modes, hidden_dim]
    std::vector<float> union_embed_weight_;

    // before_proj [hidden_dim, hidden_dim]
    std::vector<float> before_proj_weight_;
    std::vector<float> before_proj_bias_;

    std::vector<H3ControlBlockWeights> blocks_;
};

} // namespace r9700::h3
