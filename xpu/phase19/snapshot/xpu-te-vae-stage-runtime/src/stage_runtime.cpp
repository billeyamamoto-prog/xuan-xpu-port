// stage_runtime.cpp — xuan-XPU TE / VAE stage() host runtime completion (SYCL).
//
// Completes stage() for:
//   * Qwen3VLEncoderXpu  (item 23, xpu-qwen3vl-encoder)
//   * VideoVaeEncoderXpu (item 17, xpu-video-vae-encode)
//   * AudioVaeXpu        (item 27, xpu-av-vd)
//   * VideoVaeDecoderXpu (item 27, xpu-av-vd)
//
// stage() sub-allocates the caller-provided device buffer into per-tensor device
// views via VmmStagingAllocator (VmmArena bump sub-allocator + PinnedStaging
// H2D + MemoryBudgetTracker), issues one pinned-staging H2D q.memcpy per weight
// tensor, and sets up activation workspace. All kernels see device pointers
// only; weights copied once via pinned staging; single kernel launch ≤ 98,304
// work-items (enforced by existing for_each_1d batching); no weight overcommit.
//
// The caller (e.g. item 33/45 pipeline) allocates ONE device buffer sized by the
// sum of plan_device_bytes() + headroom, checks it against the < 29 GiB budget
// via check_memory_budget(), and passes it (or a sub-region) to each stage_*()
// call. Each stage_*() builds its own VmmStagingAllocator on the passed buffer
// region, so standalone use (whole buffer) and pipeline use (sub-region) both
// work without overlap.
//
// Original code, Apache-2.0, derivative of xuan's TE/VAE codec designs.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 /
// SYCL headers compile standalone. Device kernel bodies exist in the existing
// per-module src/sycl_kernels.cpp files; link against those on B70.
//
// Build: g++ -O2 -std=c++20 -I include -I <vmm-staging-allocator>/include \
//            ... -o stage_runtime_test  (host only)
//        icpx -fsycl -O3 -std=c++20 ... (B70, full SYCL)
// See BUILD.md for details.
//
// —— 外鄉人 (Orca), item 60 (P1: VmmStagingAllocator wired in).

#include "stage_runtime.hpp"
#include "vmm_staging_allocator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace xpu_te_vae_stage {

using namespace sycl;
using namespace xpu_vmm_staging;

namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align256(size_t x) { return (x + 255) & ~255; }

}  // namespace

// ============================================================================
// StageContext — sub-allocator (kept for API compatibility; thin wrapper over a
// bump allocator. VmmStagingAllocator is the preferred combined allocator.)
// ============================================================================

// NOTE (phase 16): StageContext ctor / alloc_activations / used / remaining are
// defined inline in include/stage_runtime.hpp; only alloc_weights lives here.
uint8_t* StageContext::alloc_weights(size_t nbytes) {
    nbytes = align256(nbytes);
    if (offset_ + nbytes > total_) return nullptr;
    uint8_t* p = base_ + offset_;
    offset_ += nbytes;
    return p;
}

// ============================================================================
// PinnedStaging — pinned host buffer for H2D copies (API compatibility;
// VmmStagingAllocator is the preferred combined allocator.)
// ============================================================================

PinnedStaging::~PinnedStaging() {}

bool PinnedStaging::init(sycl::queue& q, size_t nbytes, std::string* err) {
    release(q);
    q_ = &q;
    size_ = nbytes;
    host_ptr_ = static_cast<uint8_t*>(sycl::malloc_host(nbytes, q));
    if (!host_ptr_) return fail(err, "malloc_host staging failed (" +
        std::to_string(nbytes) + " bytes)");
    return true;
}

void PinnedStaging::release(sycl::queue& q) {
    if (host_ptr_ && q_) sycl::free(host_ptr_, *q_);
    host_ptr_ = nullptr;
    size_ = 0;
    q_ = nullptr;
}

bool PinnedStaging::h2d(sycl::queue& q, void* dev_ptr, const void* host_ptr,
    size_t nbytes, std::string* err) {
    if (!host_ptr_ || nbytes > size_) return fail(err, "pinned staging not initialized or too small");
    std::memcpy(host_ptr_, host_ptr, nbytes);
    q.memcpy(dev_ptr, host_ptr_, nbytes);
    return true;
}

// ============================================================================
// dtype_size / tensor_nbytes helpers
// ============================================================================

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::F64: return 8;
        case DType::I8:  return 1;
        case DType::U8:  return 1;
    }
    return 1;
}

size_t tensor_nbytes(const WeightTensor& w) {
    size_t n = 1;
    for (int64_t d : w.shape) {
        if (d < 0) return 0;
        n *= static_cast<size_t>(d);
    }
    return n * dtype_size(w.dtype);
}

// ============================================================================
// stage_weights — sub-allocate device_buffer for all weight tensors via
// VmmStagingAllocator (arena sub-alloc + pinned-staging H2D), fill in dev_ptr.
// ============================================================================

bool stage_weights(sycl::queue& q,
    void* device_buffer, size_t device_bytes,
    std::vector<WeightTensor>& weights,
    std::string* err) {

    if (!device_buffer || device_bytes == 0) return fail(err, "device_buffer null or zero");

    VmmStagingAllocator alloc;
    VmmArenaConfig cfg;
    cfg.alignment = 256;
    if (!alloc.init(q, device_buffer, device_bytes, device_bytes, cfg, err))
        return false;

    // First pass: sub-allocate + H2D copy each weight via pinned staging.
    for (auto& w : weights) {
        if (!w.host_ptr) return fail(err, "null host pointer for weight: " + w.name);
        size_t nbytes = tensor_nbytes(w);
        AllocResult r = alloc.alloc_and_stage(w.host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "weight stage failed: " + w.name +
            " (needs " + std::to_string(nbytes) + " bytes)");
        w.dev_ptr = r.dev_ptr;
    }

    q.wait();
    return true;
}

// ============================================================================
// Qwen3VLEncoderXpu stage()
// ============================================================================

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
    std::string* err) {

    if (!device_buffer || device_bytes == 0) return fail(err, "device_buffer null or zero");
    if (cfg.vocab_size <= 0 || cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0 ||
        cfg.q_dim <= 0 || cfg.kv_dim <= 0 || cfg.intermediate_size <= 0)
        return fail(err, "invalid config dimensions");

    VmmStagingAllocator alloc;
    VmmArenaConfig cfg_a;
    cfg_a.alignment = 256;
    if (!alloc.init(q, device_buffer, device_bytes, device_bytes, cfg_a, err))
        return false;

    int32_t L = cfg.num_hidden_layers;
    w_views.input_ln_w.resize(L);
    w_views.post_attn_ln_w.resize(L);
    w_views.q_norm_w.resize(L);
    w_views.k_norm_w.resize(L);
    w_views.q_proj.resize(L);
    w_views.k_proj.resize(L);
    w_views.v_proj.resize(L);
    w_views.o_proj.resize(L);
    w_views.gate_proj.resize(L);
    w_views.up_proj.resize(L);
    w_views.down_proj.resize(L);

    auto stage_bf16_view = [&](const __hip_bfloat16* host_ptr, size_t nbytes,
                               const __hip_bfloat16** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer for weight: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<__hip_bfloat16*>(r.dev_ptr);
        return true;
    };

    auto stage_int8_view = [&](const int8_t* host_ptr, size_t nbytes,
                               const int8_t** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer for weight: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<const int8_t*>(r.dev_ptr);
        return true;
    };

    auto stage_float_view = [&](const float* host_ptr, size_t nbytes,
                                const float** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer for weight: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<const float*>(r.dev_ptr);
        return true;
    };

    // embed_tokens [vocab_size, hidden_size] bf16
    {
        size_t nb = static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size) * 2;
        if (!stage_bf16_view(embed_tokens, nb, &w_views.embed_tokens, "embed_tokens"))
            return false;
    }

    for (int32_t l = 0; l < L; ++l) {
        size_t nb = static_cast<size_t>(cfg.hidden_size) * 2;
        std::string ln = "input_ln_w[" + std::to_string(l) + "]";
        if (!stage_bf16_view(input_ln_w[l], nb, &w_views.input_ln_w[l], ln)) return false;
        ln = "post_attn_ln_w[" + std::to_string(l) + "]";
        if (!stage_bf16_view(post_attn_ln_w[l], nb, &w_views.post_attn_ln_w[l], ln)) return false;

        size_t hd_nb = static_cast<size_t>(cfg.head_dim) * 2;
        ln = "q_norm_w[" + std::to_string(l) + "]";
        if (!stage_bf16_view(q_norm_w[l], hd_nb, &w_views.q_norm_w[l], ln)) return false;
        ln = "k_norm_w[" + std::to_string(l) + "]";
        if (!stage_bf16_view(k_norm_w[l], hd_nb, &w_views.k_norm_w[l], ln)) return false;

        auto add_qw = [&](Qwen3VLWeightViews::QWeightView& view,
            const int8_t* qw, const float* ws,
            int32_t N, int32_t K, const std::string& name) -> bool {
            size_t qw_nb = static_cast<size_t>(N) * static_cast<size_t>(K);
            size_t ws_nb = static_cast<size_t>(N) * 4;
            if (!stage_int8_view(qw, qw_nb, &view.qweight, name + "_qweight")) return false;
            if (!stage_float_view(ws, ws_nb, &view.w_scale, name + "_w_scale")) return false;
            view.N = N; view.K = K;
            return true;
        };

        if (!add_qw(w_views.q_proj[l], q_proj_qweight[l], q_proj_w_scale[l],
            cfg.q_dim, cfg.hidden_size, "q_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.k_proj[l], k_proj_qweight[l], k_proj_w_scale[l],
            cfg.kv_dim, cfg.hidden_size, "k_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.v_proj[l], v_proj_qweight[l], v_proj_w_scale[l],
            cfg.kv_dim, cfg.hidden_size, "v_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.o_proj[l], o_proj_qweight[l], o_proj_w_scale[l],
            cfg.hidden_size, cfg.q_dim, "o_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.gate_proj[l], gate_proj_qweight[l], gate_proj_w_scale[l],
            cfg.intermediate_size, cfg.hidden_size, "gate_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.up_proj[l], up_proj_qweight[l], up_proj_w_scale[l],
            cfg.intermediate_size, cfg.hidden_size, "up_proj[" + std::to_string(l) + "]")) return false;
        if (!add_qw(w_views.down_proj[l], down_proj_qweight[l], down_proj_w_scale[l],
            cfg.hidden_size, cfg.intermediate_size, "down_proj[" + std::to_string(l) + "]")) return false;
    }

    q.wait();

    // ---- Activation workspace (arena sub-alloc, no H2D) ----

    int32_t S = cfg.max_seq_len;
    int32_t hidden = cfg.hidden_size;
    int32_t q_dim = cfg.q_dim;
    int32_t kv_dim = cfg.kv_dim;
    int32_t inter = cfg.intermediate_size;
    size_t pad_S = ((static_cast<size_t>(S) + 127) / 128) * 128;
    size_t maxK = std::max({static_cast<size_t>(hidden), static_cast<size_t>(q_dim), static_cast<size_t>(inter)});

    auto alloc_act = [&](size_t nbytes, void** out, const std::string& name) -> bool {
        void* p = alloc.alloc_arena(nbytes, 256, err);
        if (!p) return fail(err, "activation alloc failed: " + name +
            " (" + std::to_string(nbytes) + " bytes)");
        *out = p;
        return true;
    };

    if (!alloc_act(static_cast<size_t>(S) * hidden * 2, (void**)&a_views.hidden_f32, "hidden_f32")) return false;
    if (!alloc_act(static_cast<size_t>(S) * hidden * 2, (void**)&a_views.norm_buf, "norm_buf")) return false;
    if (!alloc_act(pad_S * maxK, (void**)&a_views.quant_a, "quant_a")) return false;
    if (!alloc_act(pad_S * 4, (void**)&a_views.quant_scale, "quant_scale")) return false;
    if (!alloc_act(static_cast<size_t>(S) * q_dim * 2, (void**)&a_views.q, "q")) return false;
    if (!alloc_act(static_cast<size_t>(S) * kv_dim * 2, (void**)&a_views.k, "k")) return false;
    if (!alloc_act(static_cast<size_t>(S) * kv_dim * 2, (void**)&a_views.v, "v")) return false;
    if (!alloc_act(static_cast<size_t>(S) * q_dim * 2, (void**)&a_views.attn_out, "attn_out")) return false;
    if (!alloc_act(static_cast<size_t>(S) * hidden * 2, (void**)&a_views.proj_out, "proj_out")) return false;
    if (!alloc_act(static_cast<size_t>(S) * inter * 2, (void**)&a_views.mlp_gate, "mlp_gate")) return false;
    if (!alloc_act(static_cast<size_t>(S) * inter * 2, (void**)&a_views.mlp_up, "mlp_up")) return false;
    if (!alloc_act(static_cast<size_t>(S) * inter * 2, (void**)&a_views.mlp_act, "mlp_act")) return false;
    if (!alloc_act(static_cast<size_t>(S) * 4, (void**)&a_views.token_ids, "token_ids")) return false;
    if (!alloc_act(3ULL * static_cast<size_t>(S) * 8, (void**)&a_views.pos_ids_3xs, "pos_ids_3xs")) return false;
    size_t rope_nb = static_cast<size_t>(S) * (static_cast<size_t>(cfg.head_dim) / 2) * 4;
    if (!alloc_act(rope_nb, (void**)&a_views.rope_cos, "rope_cos")) return false;
    if (!alloc_act(rope_nb, (void**)&a_views.rope_sin, "rope_sin")) return false;
    if (!alloc_act(32ull * 1024 * 1024, &a_views.attn_workspace, "attn_workspace")) return false;

    if (alloc.arena_used() > device_bytes) return fail(err, "activations exceed device buffer");

    return true;
}

// ============================================================================
// Video VAE Encoder stage()
// ============================================================================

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
    std::string* err) {

    if (!device_buffer || device_bytes == 0) return fail(err, "device_buffer null or zero");

    VmmStagingAllocator alloc;
    VmmArenaConfig cfg_a;
    cfg_a.alignment = 256;
    if (!alloc.init(q, device_buffer, device_bytes, device_bytes, cfg_a, err))
        return false;

    auto stage_f32 = [&](const float* host_ptr, size_t nbytes,
                         const float** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<const float*>(r.dev_ptr);
        return true;
    };

    int32_t C = schema.in_channels;
    int32_t base_ch = schema.base_channels;
    int32_t out_ch = schema.out_channels;
    int32_t num_levels = schema.num_levels;

    if (num_levels <= 0) return fail(err, "invalid num_levels");

    // conv_in weight [base_ch, in_channels, 1, 3, 3] f32
    const int32_t conv_in_kt = 1, conv_in_kh = 3, conv_in_kw = 3;
    size_t conv_in_w_nb = static_cast<size_t>(base_ch) * static_cast<size_t>(C) *
        conv_in_kt * conv_in_kh * conv_in_kw * 4;
    w_views.conv_in_w = nullptr;
    if (!stage_f32(conv_in_w, conv_in_w_nb, &w_views.conv_in_w, "conv_in_w")) return false;

    // conv_in bias [base_ch] f32
    size_t conv_in_b_nb = static_cast<size_t>(base_ch) * 4;
    w_views.conv_in_b = nullptr;
    if (!stage_f32(conv_in_b, conv_in_b_nb, &w_views.conv_in_b, "conv_in_b")) return false;

    // Resize per-level vectors once (num_levels * 16 slots, index lv*16+bi)
    size_t slots = static_cast<size_t>(num_levels) * 16;
    w_views.norm1_w.resize(slots);
    w_views.norm1_b.resize(slots);
    w_views.norm2_w.resize(slots);
    w_views.norm2_b.resize(slots);
    w_views.conv1_w.resize(slots);
    w_views.conv1_b.resize(slots);
    w_views.conv2_w.resize(slots);
    w_views.conv2_b.resize(slots);
    w_views.nin_w.resize(slots);
    w_views.nin_b.resize(slots);

    // Per level blocks
    for (int32_t lv = 0; lv < num_levels; ++lv) {
        const int32_t max_blk = schema.level_max_blk[static_cast<size_t>(lv)];
        int32_t ch = base_ch * (1 << lv);
        size_t ch_nb = static_cast<size_t>(ch) * 4;

        for (int32_t bi = 0; bi <= max_blk; ++bi) {
            size_t slot = static_cast<size_t>(lv) * 16 + static_cast<size_t>(bi);

            // norm1_w [ch], norm1_b [ch]
            w_views.norm1_w[slot] = nullptr;
            if (!stage_f32(norm1_w[slot], ch_nb, &w_views.norm1_w[slot],
                "norm1_w[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;
            w_views.norm1_b[slot] = nullptr;
            if (!stage_f32(norm1_b[slot], ch_nb, &w_views.norm1_b[slot],
                "norm1_b[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // norm2_w [ch], norm2_b [ch]
            w_views.norm2_w[slot] = nullptr;
            if (!stage_f32(norm2_w[slot], ch_nb, &w_views.norm2_w[slot],
                "norm2_w[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;
            w_views.norm2_b[slot] = nullptr;
            if (!stage_f32(norm2_b[slot], ch_nb, &w_views.norm2_b[slot],
                "norm2_b[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // conv1 weight [ch, ch, 3, 3, 3] f32
            size_t conv1_w_nb = static_cast<size_t>(ch) * ch * 3 * 3 * 3 * 4;
            w_views.conv1_w[slot] = nullptr;
            if (!stage_f32(conv1_w[slot], conv1_w_nb, &w_views.conv1_w[slot],
                "conv1_w[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // conv1_b [ch]
            size_t conv1_b_nb = static_cast<size_t>(ch) * 4;
            w_views.conv1_b[slot] = nullptr;
            if (!stage_f32(conv1_b[slot], conv1_b_nb, &w_views.conv1_b[slot],
                "conv1_b[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // conv2 weight [ch, ch, 3, 3, 3] f32
            size_t conv2_w_nb = static_cast<size_t>(ch) * ch * 3 * 3 * 3 * 4;
            w_views.conv2_w[slot] = nullptr;
            if (!stage_f32(conv2_w[slot], conv2_w_nb, &w_views.conv2_w[slot],
                "conv2_w[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // conv2_b [ch]
            size_t conv2_b_nb = static_cast<size_t>(ch) * 4;
            w_views.conv2_b[slot] = nullptr;
            if (!stage_f32(conv2_b[slot], conv2_b_nb, &w_views.conv2_b[slot],
                "conv2_b[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;

            // nin_shortcut weight/bias (optional)
            if (nin_w[slot]) {
                size_t nin_w_nb = static_cast<size_t>(ch) * ch * 3 * 3 * 3 * 4;
                w_views.nin_w[slot] = nullptr;
                if (!stage_f32(nin_w[slot], nin_w_nb, &w_views.nin_w[slot],
                    "nin_w[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;
            }
            if (nin_b[slot]) {
                size_t nin_b_nb = static_cast<size_t>(ch) * 4;
                w_views.nin_b[slot] = nullptr;
                if (!stage_f32(nin_b[slot], nin_b_nb, &w_views.nin_b[slot],
                    "nin_b[" + std::to_string(lv) + "][" + std::to_string(bi) + "]")) return false;
            }
        }
    }

    // norm_out weight/bias [out_ch_last] f32
    int32_t norm_out_ch = base_ch * (1 << (num_levels - 1));
    size_t norm_out_w_nb = static_cast<size_t>(norm_out_ch) * 4;
    w_views.norm_out_w = nullptr;
    if (!stage_f32(norm_out_w, norm_out_w_nb, &w_views.norm_out_w, "norm_out_w")) return false;
    size_t norm_out_b_nb = static_cast<size_t>(norm_out_ch) * 4;
    w_views.norm_out_b = nullptr;
    if (!stage_f32(norm_out_b, norm_out_b_nb, &w_views.norm_out_b, "norm_out_b")) return false;

    // conv_out weight [out_channels, out_ch_last, 3, 3, 3] f32
    size_t conv_out_w_nb = static_cast<size_t>(out_ch) * static_cast<size_t>(norm_out_ch) *
        3 * 3 * 3 * 4;
    w_views.conv_out_w = nullptr;
    if (!stage_f32(conv_out_w, conv_out_w_nb, &w_views.conv_out_w, "conv_out_w")) return false;

    // conv_out bias [out_channels] f32
    size_t conv_out_b_nb = static_cast<size_t>(out_ch) * 4;
    w_views.conv_out_b = nullptr;
    if (!stage_f32(conv_out_b, conv_out_b_nb, &w_views.conv_out_b, "conv_out_b")) return false;

    // quant_conv weight/bias (optional)
    if (schema.has_quant_conv) {
        int32_t qc_ch = schema.moments_channels;
        size_t qc_w_nb = static_cast<size_t>(qc_ch) * static_cast<size_t>(norm_out_ch) * 4;
        w_views.quant_conv_w = nullptr;
        if (!stage_f32(quant_conv_w, qc_w_nb, &w_views.quant_conv_w, "quant_conv.w")) return false;
        size_t qc_b_nb = static_cast<size_t>(qc_ch) * 4;
        w_views.quant_conv_b = nullptr;
        if (!stage_f32(quant_conv_b, qc_b_nb, &w_views.quant_conv_b, "quant_conv.b")) return false;
    }

    // latents_mean [z_channels] f32
    size_t latents_mean_nb = static_cast<size_t>(schema.z_channels) * 4;
    w_views.latents_mean = nullptr;
    if (!stage_f32(latents_mean, latents_mean_nb, &w_views.latents_mean, "latents_mean")) return false;

    // latents_std [z_channels] f32
    size_t latents_std_nb = static_cast<size_t>(schema.z_channels) * 4;
    w_views.latents_b = nullptr;
    if (!stage_f32(latents_std, latents_std_nb, &w_views.latents_b, "latents_std")) return false;

    q.wait();
    return true;
}

// ============================================================================
// Audio VAE stage()
// ============================================================================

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
    std::string* err) {

    if (!device_buffer || device_bytes == 0) return fail(err, "device_buffer null or zero");

    VmmStagingAllocator alloc;
    VmmArenaConfig cfg_a;
    cfg_a.alignment = 256;
    if (!alloc.init(q, device_buffer, device_bytes, device_bytes, cfg_a, err))
        return false;

    auto stage_f32 = [&](const float* host_ptr, size_t nbytes,
                         const float** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<const float*>(r.dev_ptr);
        return true;
    };

    int32_t in_ch = cfg.latent_channels;
    int32_t emb_ch = cfg.latent_dim;
    int32_t up_ch = cfg.upsample_initial_ch;
    int32_t num_ups = cfg.num_upsamples;
    int32_t num_kernels = cfg.num_kernels;

    if (num_ups <= 0 || num_kernels <= 0) return fail(err, "invalid audio VAE upsample config");

    // Pre-size output views so &w_views.xxx[i] stays stable.
    w_views.up_w.reserve(static_cast<size_t>(num_ups));
    w_views.up_b.reserve(static_cast<size_t>(num_ups));
    w_views.res_conv1_w.reserve(static_cast<size_t>(num_ups));
    w_views.res_conv1_b.reserve(static_cast<size_t>(num_ups));
    w_views.res_conv2_w.reserve(static_cast<size_t>(num_ups));
    w_views.res_conv2_b.reserve(static_cast<size_t>(num_ups));
    w_views.up_filter.reserve(static_cast<size_t>(num_ups));
    w_views.down_filter.reserve(static_cast<size_t>(num_ups));

    // dec_in_proj_w [latent_dim, latent_channels, 3] f32
    size_t dec_in_w_nb = static_cast<size_t>(emb_ch) * static_cast<size_t>(in_ch) * 3 * 4;
    w_views.dec_in_proj_w = nullptr;
    if (!stage_f32(dec_in_proj_w, dec_in_w_nb, &w_views.dec_in_proj_w, "dec_in_proj.w")) return false;

    // dec_in_proj_b [latent_dim] f32
    size_t dec_in_b_nb = static_cast<size_t>(emb_ch) * 4;
    w_views.dec_in_proj_b = nullptr;
    if (!stage_f32(dec_in_proj_b, dec_in_b_nb, &w_views.dec_in_proj_b, "dec_in_proj.b")) return false;

    // conv_pre_w [upsample_initial_ch, latent_channels, 3] f32
    size_t conv_pre_w_nb = static_cast<size_t>(up_ch) * static_cast<size_t>(in_ch) * 3 * 4;
    w_views.conv_pre_w = nullptr;
    if (!stage_f32(conv_pre_w, conv_pre_w_nb, &w_views.conv_pre_w, "conv_pre.w")) return false;

    // conv_pre_b [upsample_initial_ch] f32
    size_t conv_pre_b_nb = static_cast<size_t>(up_ch) * 4;
    w_views.conv_pre_b = nullptr;
    if (!stage_f32(conv_pre_b, conv_pre_b_nb, &w_views.conv_pre_b, "conv_pre.b")) return false;

    // Per upsample stage
    for (int32_t i = 0; i < num_ups; ++i) {
        int32_t in_ch_up = (i == 0) ? up_ch :
            cfg.stage_channels[std::min(static_cast<size_t>(i), cfg.stage_channels.size() - 1)];
        int32_t out_ch_up = (i + 1 < static_cast<int32_t>(cfg.stage_channels.size())) ?
            cfg.stage_channels[static_cast<size_t>(i + 1)] : up_ch;
        int32_t k = (i < static_cast<int32_t>(cfg.upsample_kernel_sizes.size())) ?
            cfg.upsample_kernel_sizes[static_cast<size_t>(i)] : 7;

        // up_w [out_ch_up, in_ch_up, k] f32
        size_t up_w_nb = static_cast<size_t>(out_ch_up) * static_cast<size_t>(in_ch_up) *
            static_cast<size_t>(k) * 4;
        w_views.up_w.push_back(nullptr);
        if (!stage_f32(up_w[static_cast<size_t>(i)], up_w_nb, &w_views.up_w[i],
            "up_w[" + std::to_string(i) + "]")) return false;

        // up_b [out_ch_up] f32
        size_t up_b_nb = static_cast<size_t>(out_ch_up) * 4;
        w_views.up_b.push_back(nullptr);
        if (!stage_f32(up_b[static_cast<size_t>(i)], up_b_nb, &w_views.up_b[i],
            "up_b[" + std::to_string(i) + "]")) return false;

        // Per resblock
        w_views.res_conv1_w.emplace_back();
        w_views.res_conv1_b.emplace_back();
        w_views.res_conv2_w.emplace_back();
        w_views.res_conv2_b.emplace_back();

        for (int32_t j = 0; j < num_kernels; ++j) {
            int32_t rk = (j < static_cast<int32_t>(cfg.resblock_kernel_sizes.size())) ?
                cfg.resblock_kernel_sizes[static_cast<size_t>(j)] : 7;

            // res_conv1_w [out_ch_up, out_ch_up, rk] f32
            size_t rc1_w_nb = static_cast<size_t>(out_ch_up) * out_ch_up *
                static_cast<size_t>(rk) * 4;
            w_views.res_conv1_w[i].push_back(nullptr);
            if (!stage_f32(res_conv1_w[static_cast<size_t>(i)][static_cast<size_t>(j)],
                rc1_w_nb, &w_views.res_conv1_w[i][j],
                "res_conv1_w[" + std::to_string(i) + "][" + std::to_string(j) + "]")) return false;

            // res_conv1_b [out_ch_up] f32
            size_t rc1_b_nb = static_cast<size_t>(out_ch_up) * 4;
            w_views.res_conv1_b[i].push_back(nullptr);
            if (!stage_f32(res_conv1_b[static_cast<size_t>(i)][static_cast<size_t>(j)],
                rc1_b_nb, &w_views.res_conv1_b[i][j],
                "res_conv1_b[" + std::to_string(i) + "][" + std::to_string(j) + "]")) return false;

            // res_conv2_w [out_ch_up, out_ch_up, rk] f32
            size_t rc2_w_nb = static_cast<size_t>(out_ch_up) * out_ch_up *
                static_cast<size_t>(rk) * 4;
            w_views.res_conv2_w[i].push_back(nullptr);
            if (!stage_f32(res_conv2_w[static_cast<size_t>(i)][static_cast<size_t>(j)],
                rc2_w_nb, &w_views.res_conv2_w[i][j],
                "res_conv2_w[" + std::to_string(i) + "][" + std::to_string(j) + "]")) return false;

            // res_conv2_b [out_ch_up] f32
            size_t rc2_b_nb = static_cast<size_t>(out_ch_up) * 4;
            w_views.res_conv2_b[i].push_back(nullptr);
            if (!stage_f32(res_conv2_b[static_cast<size_t>(i)][static_cast<size_t>(j)],
                rc2_b_nb, &w_views.res_conv2_b[i][j],
                "res_conv2_b[" + std::to_string(i) + "][" + std::to_string(j) + "]")) return false;
        }

        // up_filter [k] f32
        size_t up_f_nb = static_cast<size_t>(k) * 4;
        w_views.up_filter.push_back(nullptr);
        if (!stage_f32(up_filter[static_cast<size_t>(i)], up_f_nb, &w_views.up_filter[i],
            "up_filter[" + std::to_string(i) + "]")) return false;

        // down_filter [k] f32
        size_t down_f_nb = static_cast<size_t>(k) * 4;
        w_views.down_filter.push_back(nullptr);
        if (!stage_f32(down_filter[static_cast<size_t>(i)], down_f_nb, &w_views.down_filter[i],
            "down_filter[" + std::to_string(i) + "]")) return false;
    }

    q.wait();
    return true;
}

// ============================================================================
// Video VAE Decoder stage()
// ============================================================================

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
    std::string* err) {

    if (!device_buffer || device_bytes == 0) return fail(err, "device_buffer null or zero");

    VmmStagingAllocator alloc;
    VmmArenaConfig cfg_a;
    cfg_a.alignment = 256;
    if (!alloc.init(q, device_buffer, device_bytes, device_bytes, cfg_a, err))
        return false;

    auto stage_f32 = [&](const float* host_ptr, size_t nbytes,
                         const float** view_ptr, const std::string& name) -> bool {
        if (!host_ptr) return fail(err, "null host pointer: " + name);
        AllocResult r = alloc.alloc_and_stage(host_ptr, nbytes, 256, err);
        if (!r.staged) return fail(err, "alloc_and_stage failed: " + name);
        *view_ptr = static_cast<const float*>(r.dev_ptr);
        return true;
    };

    int32_t hidden = cfg.decoder_dim;
    int32_t z_ch = cfg.z_channels;
    int32_t out_ch = cfg.out_channels;
    int32_t layers = cfg.decoder_layers;
    size_t patch_vol = static_cast<size_t>(cfg.patch_size_t) *
        static_cast<size_t>(cfg.patch_size) * static_cast<size_t>(cfg.patch_size);

    if (layers <= 0 || hidden <= 0 || z_ch <= 0) return fail(err, "invalid decoder config");

    // Resize per-layer vectors once so &w_views.xxx[l] stays stable.
    w_views.norm1_w.resize(static_cast<size_t>(layers));
    w_views.qkv_w.resize(static_cast<size_t>(layers));
    w_views.qkv_b.resize(static_cast<size_t>(layers));
    w_views.out_w.resize(static_cast<size_t>(layers));
    w_views.out_b.resize(static_cast<size_t>(layers));
    w_views.ffn1_w.resize(static_cast<size_t>(layers));
    w_views.ffn1_b.resize(static_cast<size_t>(layers));
    w_views.ffn2_w.resize(static_cast<size_t>(layers));
    w_views.ffn2_b.resize(static_cast<size_t>(layers));

    // post_quant_conv_w [z_ch, z_ch, 1, 1, 1] f32
    size_t pq_w_nb = static_cast<size_t>(z_ch) * z_ch * 1 * 1 * 1 * 4;
    w_views.post_quant_conv_w = nullptr;
    if (!stage_f32(post_quant_conv_w, pq_w_nb, &w_views.post_quant_conv_w, "post_quant_conv.w")) return false;

    // post_quant_conv_b [z_ch] f32
    size_t pq_b_nb = static_cast<size_t>(z_ch) * 4;
    w_views.post_quant_conv_b = nullptr;
    if (!stage_f32(post_quant_conv_b, pq_b_nb, &w_views.post_quant_conv_b, "post_quant_conv.b")) return false;

    // x_embedder_w [hidden, z_ch * patch_vol] f32
    size_t x_emb_w_nb = static_cast<size_t>(hidden) * static_cast<size_t>(z_ch) *
        patch_vol * 4;
    w_views.x_embedder_w = nullptr;
    if (!stage_f32(x_embedder_w, x_emb_w_nb, &w_views.x_embedder_w, "x_embedder.w")) return false;

    // x_embedder_b [hidden] f32
    size_t x_emb_b_nb = static_cast<size_t>(hidden) * 4;
    w_views.x_embedder_b = nullptr;
    if (!stage_f32(x_embedder_b, x_emb_b_nb, &w_views.x_embedder_b, "x_embedder.b")) return false;

    // register_tokens [1, num_register_tokens, hidden] f32
    size_t reg_tok_nb = static_cast<size_t>(cfg.num_register_tokens) * hidden * 4;
    w_views.register_tokens = nullptr;
    if (!stage_f32(register_tokens, reg_tok_nb, &w_views.register_tokens, "register_tokens")) return false;

    // Per layer
    for (int32_t l = 0; l < layers; ++l) {
        size_t nw_nb = static_cast<size_t>(hidden) * 4;
        w_views.norm1_w[l] = nullptr;
        if (!stage_f32(norm1_w[l], nw_nb, &w_views.norm1_w[l], "norm1.w[" + std::to_string(l) + "]")) return false;

        size_t qkv_w_nb = static_cast<size_t>(3 * hidden) * hidden * 4;
        w_views.qkv_w[l] = nullptr;
        if (!stage_f32(qkv_w[l], qkv_w_nb, &w_views.qkv_w[l], "qkv.w[" + std::to_string(l) + "]")) return false;
        size_t qkv_b_nb = static_cast<size_t>(3 * hidden) * 4;
        w_views.qkv_b[l] = nullptr;
        if (!stage_f32(qkv_b[l], qkv_b_nb, &w_views.qkv_b[l], "qkv.b[" + std::to_string(l) + "]")) return false;

        size_t out_w_nb = static_cast<size_t>(hidden) * hidden * 4;
        w_views.out_w[l] = nullptr;
        if (!stage_f32(out_w[l], out_w_nb, &w_views.out_w[l], "out.w[" + std::to_string(l) + "]")) return false;
        size_t out_b_nb = static_cast<size_t>(hidden) * 4;
        w_views.out_b[l] = nullptr;
        if (!stage_f32(out_b[l], out_b_nb, &w_views.out_b[l], "out.b[" + std::to_string(l) + "]")) return false;

        size_t ffn1_w_nb = static_cast<size_t>(cfg.decoder_ffn_inner) * hidden * 4;
        w_views.ffn1_w[l] = nullptr;
        if (!stage_f32(ffn1_w[l], ffn1_w_nb, &w_views.ffn1_w[l], "ffn1.w[" + std::to_string(l) + "]")) return false;
        size_t ffn1_b_nb = static_cast<size_t>(cfg.decoder_ffn_inner) * 4;
        w_views.ffn1_b[l] = nullptr;
        if (!stage_f32(ffn1_b[l], ffn1_b_nb, &w_views.ffn1_b[l], "ffn1.b[" + std::to_string(l) + "]")) return false;

        size_t ffn2_w_nb = static_cast<size_t>(hidden) * cfg.decoder_ffn_inner * 4;
        w_views.ffn2_w[l] = nullptr;
        if (!stage_f32(ffn2_w[l], ffn2_w_nb, &w_views.ffn2_w[l], "ffn2.w[" + std::to_string(l) + "]")) return false;
        size_t ffn2_b_nb = static_cast<size_t>(hidden) * 4;
        w_views.ffn2_b[l] = nullptr;
        if (!stage_f32(ffn2_b[l], ffn2_b_nb, &w_views.ffn2_b[l], "ffn2.b[" + std::to_string(l) + "]")) return false;
    }

    // final_norm_w/b [hidden] f32
    size_t fn_w_nb = static_cast<size_t>(hidden) * 4;
    w_views.final_norm_w = nullptr;
    if (!stage_f32(final_norm_w, fn_w_nb, &w_views.final_norm_w, "final_norm.w")) return false;
    size_t fn_b_nb = static_cast<size_t>(hidden) * 4;
    w_views.final_norm_b = nullptr;
    if (!stage_f32(final_norm_b, fn_b_nb, &w_views.final_norm_b, "final_norm.b")) return false;

    // proj_out_w [patch_vol * out_channels, hidden] f32
    size_t proj_out_w_nb = patch_vol * static_cast<size_t>(out_ch) * hidden * 4;
    w_views.proj_out_w = nullptr;
    if (!stage_f32(proj_out_w, proj_out_w_nb, &w_views.proj_out_w, "proj_out.w")) return false;

    // proj_out_b [patch_vol * out_channels] f32
    size_t proj_out_b_nb = patch_vol * static_cast<size_t>(out_ch) * 4;
    w_views.proj_out_b = nullptr;
    if (!stage_f32(proj_out_b, proj_out_b_nb, &w_views.proj_out_b, "proj_out.b")) return false;

    q.wait();
    return true;
}

}  // namespace xpu_te_vae_stage
