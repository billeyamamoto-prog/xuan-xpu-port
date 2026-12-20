#include "models/h3/h3_lora_fold.hpp"
#include "models/h3/h3_block.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <unordered_set>

namespace r9700::models::h3 {

namespace {

size_t align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

uint32_t crc32_ieee(std::string_view s) {
    uint32_t crc = 0xffffffffu;
    for (unsigned char ch : s) {
        crc ^= static_cast<uint32_t>(ch);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

bool check_lora_lossless_quant_policy(const SafetensorsMmap& st, std::string* err) {
    auto to_lower = [](std::string_view sv) {
        std::string out(sv.size(), '\0');
        for (size_t i = 0; i < sv.size(); ++i) {
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
        }
        return out;
    };
    auto has_forbidden = [&](std::string_view raw, std::string* matched) -> bool {
        const std::string lower = to_lower(raw);
        static constexpr std::array<std::string_view, 14> kForbidden = {
            "int4", "uint4", "nf4", "fp4", "nvfp4", "mxfp4",
            "w4a8", "w4a4", "w4a16", "4bit", "4-bit", "awq", "gptq", "qweight"
        };
        for (std::string_view tok : kForbidden) {
            if (lower.find(tok) != std::string::npos) {
                if (matched) *matched = std::string(tok);
                return true;
            }
        }
        return false;
    };
    std::string matched;
    for (const auto& [mk, mv] : st.metadata()) {
        if (has_forbidden(mk, &matched) || has_forbidden(mv, &matched)) {
            if (err) *err = "lossless policy violation in LoRA metadata: forbidden '" + matched + "'";
            return false;
        }
    }
    for (const std::string& k : st.keys()) {
        if (has_forbidden(k, &matched)) {
            if (err) *err = "lossless policy violation in LoRA key '" + k + "': forbidden '" + matched + "'";
            return false;
        }
        const std::string lk = to_lower(k);
        if ((lk.size() >= 6 && lk.substr(lk.size() - 6) == "qzeros") ||
            (lk.size() >= 6 && lk.substr(lk.size() - 6) == ".g_idx")) {
            if (err) *err = "lossless policy violation in LoRA key: " + k;
            return false;
        }
        const SafetensorEntry& e = st.at(k);
        if (lk.find("comfy_quant") != std::string::npos && e.dtype == DType::U8) {
            const std::string qjson = st.read_utf8_tensor(k);
            if (has_forbidden(qjson, &matched)) {
                if (err) *err = "lossless policy violation in LoRA comfy_quant: " + k;
                return false;
            }
        }
        if (e.dtype == DType::I32 && e.shape.size() == 2 &&
            (lk.find("weight") != std::string::npos || lk.find("qdata") != std::string::npos)) {
            if (err) *err = "lossless policy violation: packed I32 2D weight rejected in LoRA: " + k;
            return false;
        }
    }
    return true;
}

int32_t detect_convrot_group(const SafetensorsMmap& st, const std::string& quant_key, int32_t fallback) {
    if (!quant_key.empty() && st.has(quant_key)) {
        ComfyQuantInfo qi{};
        if (parse_comfy_quant(st.read_utf8_tensor(quant_key), qi)) {
            if (qi.convrot && qi.convrot_groupsize > 0) {
                return qi.convrot_groupsize;
            }
            if (!qi.convrot) {
                return 0;
            }
        }
    }
    return fallback;
}

struct LoRAKeyMatch {
    const SafetensorEntry* lora_a = nullptr;
    const SafetensorEntry* lora_b = nullptr;
    float alpha = 0.0f;
    int32_t rank = 0;
};

// Resolves either "diffusion_model.<prefix>", "model.diffusion_model.<prefix>", "transformer.<prefix>", or "<prefix>" in lora_st.
// Gracefully returns false if this linear has no LoRA entry (skips non-LoRA keys).
bool find_lora_pair(
    const SafetensorsMmap& lora_st,
    const std::string& model_prefix,
    int32_t expected_n,
    int32_t expected_k,
    LoRAKeyMatch& out,
    std::string* err)
{
    const std::string prefixes[4] = {
        "diffusion_model." + model_prefix,
        "model.diffusion_model." + model_prefix,
        "transformer." + model_prefix,
        model_prefix
    };
    for (const auto& p : prefixes) {
        const std::string ka = p + ".lora_A.weight";
        const std::string kb = p + ".lora_B.weight";
        const std::string k_down = p + ".lora_down.weight";
        const std::string k_up   = p + ".lora_up.weight";

        std::string found_a, found_b;
        if (lora_st.has(ka) && lora_st.has(kb)) {
            found_a = ka;
            found_b = kb;
        } else if (lora_st.has(k_down) && lora_st.has(k_up)) {
            found_a = k_down;
            found_b = k_up;
        } else {
            continue;
        }

        const auto& ea = lora_st.at(found_a);
        const auto& eb = lora_st.at(found_b);
        if (ea.dtype != DType::BF16 || eb.dtype != DType::BF16) {
            if (err) *err = "LoRA A/B weights must be BF16 for " + p;
            return false;
        }
        if (ea.shape.size() != 2 || eb.shape.size() != 2) {
            if (err) *err = "LoRA A/B weights must be 2D for " + p;
            return false;
        }
        const int32_t rank = static_cast<int32_t>(ea.shape[0]);
        const int32_t k_dim = static_cast<int32_t>(ea.shape[1]);
        const int32_t n_dim = static_cast<int32_t>(eb.shape[0]);
        const int32_t rank_b = static_cast<int32_t>(eb.shape[1]);
        if (rank <= 0 || rank != rank_b || n_dim != expected_n || k_dim != expected_k) {
            if (err) *err = "LoRA shape mismatch for " + p;
            return false;
        }

        float alpha_val = static_cast<float>(rank);
        const std::string kalpha = p + ".alpha";
        if (lora_st.has(kalpha)) {
            const auto& eal = lora_st.at(kalpha);
            if (eal.dtype == DType::F32 && eal.nbytes() >= sizeof(float)) {
                std::memcpy(&alpha_val, eal.host_ptr, sizeof(float));
            } else if (eal.dtype == DType::BF16 && eal.nbytes() >= sizeof(__hip_bfloat16)) {
                __hip_bfloat16 bf{};
                std::memcpy(&bf, eal.host_ptr, sizeof(__hip_bfloat16));
                alpha_val = __bfloat162float(bf);
            }
        }

        out.lora_a = &ea;
        out.lora_b = &eb;
        out.alpha = alpha_val;
        out.rank = rank;
        return true;
    }
    return false;
}

std::string strip_lora_key_to_module_prefix(std::string_view key) {
    constexpr std::string_view kSuffixes[] = {
        ".lora_A.weight",
        ".lora_B.weight",
        ".lora_down.weight",
        ".lora_up.weight",
        ".alpha"
    };
    bool matched_suffix = false;
    for (std::string_view suf : kSuffixes) {
        if (key.size() > suf.size() && key.substr(key.size() - suf.size()) == suf) {
            key.remove_suffix(suf.size());
            matched_suffix = true;
            break;
        }
    }
    if (!matched_suffix) {
        return {};
    }
    constexpr std::string_view kPrefixes[] = {
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer."
    };
    for (std::string_view pre : kPrefixes) {
        if (key.size() > pre.size() && key.substr(0, pre.size()) == pre) {
            key.remove_prefix(pre.size());
            break;
        }
    }
    return std::string(key);
}

void warn_unmatched_lora_modules(
    const SafetensorsMmap& lora_st,
    const std::string& label,
    const std::unordered_set<std::string>& known_prefixes)
{
    size_t unmatched_count = 0;
    std::string first_unmatched;
    std::unordered_set<std::string> seen_unmatched;
    for (const auto& k : lora_st.keys()) {
        const std::string mod = strip_lora_key_to_module_prefix(k);
        if (mod.empty() || known_prefixes.find(mod) != known_prefixes.end()) {
            continue;
        }
        if (seen_unmatched.insert(mod).second) {
            if (unmatched_count == 0) {
                first_unmatched = mod;
            }
            ++unmatched_count;
        }
    }
    if (unmatched_count > 0) {
        std::fprintf(
            stderr,
            "[WARN] H3LoRAFolder: skipped %zu unmatched LoRA module(s) in '%s' (first: %s)\n",
            unmatched_count,
            label.empty() ? "<in-memory-lora>" : label.c_str(),
            first_unmatched.c_str());
    }
}

struct OpenedLoRAView {
    const SafetensorsMmap* st = nullptr;
    float strength = 1.0f;
    std::string label;
};

bool fold_opened_loras_targets_inplace(
    std::span<const OpenedLoRAView> loras,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    hipStream_t compute_stream,
    std::span<const std::string> extra_known_prefixes,
    H3LoRAFoldStats& stats,
    std::string* err)
{
    stats = H3LoRAFoldStats{};
    if (targets.empty() || loras.empty()) {
        stats.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    bool any_nonzero = false;
    for (const auto& lv : loras) {
        if (lv.st != nullptr && lv.strength != 0.0f) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) {
        stats.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    if (!blas.valid()) {
        if (err) *err = "BlasLtContext is not initialized in H3LoRAFolder::fold_targets_inplace";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::unordered_set<std::string> known_prefixes;
    known_prefixes.reserve(targets.size() + extra_known_prefixes.size());
    for (const auto& t : targets) {
        known_prefixes.insert(t.model_prefix);
    }
    for (const auto& ep : extra_known_prefixes) {
        known_prefixes.insert(ep);
    }
    for (const auto& lv : loras) {
        if (lv.st != nullptr && lv.strength != 0.0f) {
            warn_unmatched_lora_modules(*lv.st, lv.label, known_prefixes);
        }
    }

    struct PacketStep {
        LoRAKeyMatch match{};
        float strength = 0.0f;
        size_t a_bytes = 0;
        size_t b_bytes = 0;
        size_t b_off = 0;
        size_t packet_bytes = 0;
    };
    struct TargetFoldPlan {
        const H3QuantLinearFoldTarget* target = nullptr;
        size_t first_step = 0;
        size_t step_count = 0;
    };

    std::vector<PacketStep> steps;
    std::vector<TargetFoldPlan> plans;
    plans.reserve(targets.size());
    size_t max_w_f32_bytes = 0;
    size_t max_lora_packet_bytes = 0;

    for (const auto& t : targets) {
        const size_t step0 = steps.size();
        for (const auto& lv : loras) {
            if (lv.st == nullptr || lv.strength == 0.0f) continue;
            std::string match_err;
            LoRAKeyMatch m{};
            if (!find_lora_pair(*lv.st, t.model_prefix, t.N, t.K, m, &match_err)) {
                if (!match_err.empty()) {
                    if (err) *err = match_err;
                    return false;
                }
                continue;
            }
            PacketStep ps{};
            ps.match = m;
            ps.strength = lv.strength;
            ps.a_bytes = m.lora_a->nbytes();
            ps.b_bytes = m.lora_b->nbytes();
            ps.b_off = align256(ps.a_bytes);
            ps.packet_bytes = ps.b_off + align256(ps.b_bytes);
            max_lora_packet_bytes = std::max(max_lora_packet_bytes, ps.packet_bytes);
            steps.push_back(ps);
        }
        const size_t n_steps = steps.size() - step0;
        if (n_steps == 0) {
            ++stats.skipped_matrices;
            continue;
        }
        plans.push_back(TargetFoldPlan{&t, step0, n_steps});
        max_w_f32_bytes = std::max(max_w_f32_bytes, static_cast<size_t>(t.N) * t.K * sizeof(float));
    }

    if (plans.empty()) {
        return true;
    }

    float* d_w_f32 = nullptr;
    uint8_t* d_lora_slots[2] = {nullptr, nullptr};
    uint8_t* h_pinned_slots[2] = {nullptr, nullptr};
    hipStream_t dma_stream = nullptr;
    hipEvent_t h2d_ready[2] = {nullptr, nullptr};
    hipEvent_t slot_free[2] = {nullptr, nullptr};
    hipEvent_t ev_gpu_start = nullptr;
    hipEvent_t ev_gpu_stop = nullptr;

    auto cleanup = [&]() {
        if (ev_gpu_start) (void)hipEventDestroy(ev_gpu_start);
        if (ev_gpu_stop)  (void)hipEventDestroy(ev_gpu_stop);
        for (int s = 0; s < 2; ++s) {
            if (h2d_ready[s]) (void)hipEventDestroy(h2d_ready[s]);
            if (slot_free[s]) (void)hipEventDestroy(slot_free[s]);
            if (h_pinned_slots[s]) (void)hipHostFree(h_pinned_slots[s]);
            if (d_lora_slots[s])   (void)hipFree(d_lora_slots[s]);
        }
        if (dma_stream) (void)hipStreamDestroy(dma_stream);
        if (d_w_f32)    (void)hipFree(d_w_f32);
    };

    if (hipMalloc(&d_w_f32, max_w_f32_bytes) != hipSuccess ||
        hipMalloc(&d_lora_slots[0], max_lora_packet_bytes) != hipSuccess ||
        hipMalloc(&d_lora_slots[1], max_lora_packet_bytes) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_pinned_slots[0]), max_lora_packet_bytes, hipHostMallocDefault) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_pinned_slots[1]), max_lora_packet_bytes, hipHostMallocDefault) != hipSuccess ||
        hipStreamCreateWithFlags(&dma_stream, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&h2d_ready[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&h2d_ready[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_free[0], hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&slot_free[1], hipEventDisableTiming) != hipSuccess ||
        hipEventCreate(&ev_gpu_start) != hipSuccess ||
        hipEventCreate(&ev_gpu_stop) != hipSuccess)
    {
        cleanup();
        if (err) *err = "Failed allocating temporary buffers/events in H3LoRAFolder";
        return false;
    }

    stats.temp_device_bytes = max_w_f32_bytes + 2 * max_lora_packet_bytes;
    stats.temp_pinned_bytes = 2 * max_lora_packet_bytes;

    auto stage_h2d = [&](size_t step_idx, int slot) -> bool {
        const auto& ps = steps[step_idx];
        if (step_idx >= 2) {
            if (hipEventSynchronize(slot_free[slot]) != hipSuccess) return false;
        }
        std::memcpy(h_pinned_slots[slot], ps.match.lora_a->host_ptr, ps.a_bytes);
        std::memcpy(h_pinned_slots[slot] + ps.b_off, ps.match.lora_b->host_ptr, ps.b_bytes);
        if (hipMemcpyAsync(d_lora_slots[slot], h_pinned_slots[slot], ps.packet_bytes,
                           hipMemcpyHostToDevice, dma_stream) != hipSuccess) {
            return false;
        }
        if (hipEventRecord(h2d_ready[slot], dma_stream) != hipSuccess) {
            return false;
        }
        return true;
    };

    (void)hipEventRecord(ev_gpu_start, compute_stream);

    if (!stage_h2d(0, 0)) {
        cleanup();
        if (err) *err = "Failed staging initial LoRA packet";
        return false;
    }

    for (const auto& plan : plans) {
        const auto& t = *plan.target;

        // 1. Dequantize old B-tiled INT8 + inverse Regular Hadamard -> d_w_f32 ONCE per target
        launch_dequant_inv_convrot_to_f32(
            t.qdata_btiled, t.weight_scale, d_w_f32,
            t.N, t.K, t.convrot_group, /*src_btiled=*/true, compute_stream);

        // 2. Accumulate all matching LoRA deltas in FP32
        for (size_t k = 0; k < plan.step_count; ++k) {
            const size_t step_idx = plan.first_step + k;
            const int cur_slot = static_cast<int>(step_idx & 1);
            const int nxt_slot = cur_slot ^ 1;

            if (step_idx + 1 < steps.size()) {
                if (!stage_h2d(step_idx + 1, nxt_slot)) {
                    cleanup();
                    if (err) *err = "Failed staging overlapped LoRA packet";
                    return false;
                }
            }

            const auto& ps = steps[step_idx];
            (void)hipStreamWaitEvent(compute_stream, h2d_ready[cur_slot], 0);

            const auto* d_lora_a = reinterpret_cast<const __hip_bfloat16*>(d_lora_slots[cur_slot]);
            const auto* d_lora_b = reinterpret_cast<const __hip_bfloat16*>(d_lora_slots[cur_slot] + ps.b_off);
            const float scale_factor = (ps.match.alpha / static_cast<float>(ps.match.rank)) * ps.strength;

            if (!blas.gemm_bf16_to_f32(
                    d_lora_b, d_lora_a, /*b_transposed=*/false,
                    d_w_f32, t.N, t.K, ps.match.rank,
                    scale_factor, /*beta=*/1.0f, compute_stream, err)) {
                cleanup();
                return false;
            }

            (void)hipEventRecord(slot_free[cur_slot], compute_stream);
        }

        // 3 & 4. Forward Regular Hadamard + per-row absmax/127 unbiased stochastic requant + B-tiled pack ONCE per target.
        // Deterministic per-tensor CRC32 seed matches ComfyUI stochastic_rounding semantics so sub-LSB LoRA deltas
        // (e.g. alpha/rank = 0.0625 turbo LoRAs) survive INT8 requantization unbiased across K.
        const uint32_t raw_crc = crc32_ieee("diffusion_model." + t.model_prefix + ".weight");
        const uint32_t sr_seed = (raw_crc != 0u) ? raw_crc : 1u;
        launch_convrot_requant_pack_btiled(
            d_w_f32, t.qdata_btiled, t.weight_scale, /*out_rowmajor_i8_opt=*/nullptr,
            t.N, t.K, t.convrot_group, compute_stream, sr_seed);

        ++stats.folded_matrices;
    }

    (void)hipEventRecord(ev_gpu_stop, compute_stream);
    if (hipEventSynchronize(ev_gpu_stop) != hipSuccess ||
        hipStreamSynchronize(dma_stream) != hipSuccess) {
        cleanup();
        if (err) *err = "Synchronization failed at end of H3LoRAFolder::fold_targets_inplace";
        return false;
    }

    float gpu_ms = 0.0f;
    (void)hipEventElapsedTime(&gpu_ms, ev_gpu_start, ev_gpu_stop);
    stats.gpu_ms = static_cast<double>(gpu_ms);

    cleanup();
    const auto t1 = std::chrono::steady_clock::now();
    stats.total_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool fold_opened_loras_bf16_inplace(
    std::span<const OpenedLoRAView> loras,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    hipStream_t stream,
    std::string* err)
{
    struct MatchedBF16 {
        LoRAKeyMatch match{};
        float strength = 0.0f;
    };
    std::vector<MatchedBF16> matches;
    size_t max_a_bytes = 0;
    size_t max_b_bytes = 0;
    for (const auto& lv : loras) {
        if (lv.st == nullptr || lv.strength == 0.0f) continue;
        LoRAKeyMatch m{};
        std::string match_err;
        if (!find_lora_pair(*lv.st, model_prefix, N, K, m, &match_err)) {
            if (!match_err.empty()) {
                if (err) *err = match_err;
                return false;
            }
            continue;
        }
        max_a_bytes = std::max(max_a_bytes, m.lora_a->nbytes());
        max_b_bytes = std::max(max_b_bytes, m.lora_b->nbytes());
        matches.push_back(MatchedBF16{m, lv.strength});
    }
    if (matches.empty()) return true;

    __hip_bfloat16* d_a = nullptr;
    __hip_bfloat16* d_b = nullptr;
    float* d_delta = nullptr;
    const size_t delta_bytes = static_cast<size_t>(N) * K * sizeof(float);
    if (hipMalloc(&d_a, max_a_bytes) != hipSuccess ||
        hipMalloc(&d_b, max_b_bytes) != hipSuccess ||
        hipMalloc(&d_delta, delta_bytes) != hipSuccess)
    {
        if (d_a) (void)hipFree(d_a);
        if (d_b) (void)hipFree(d_b);
        if (d_delta) (void)hipFree(d_delta);
        if (err) *err = "hipMalloc failed in fold_bf16_weight_inplace";
        return false;
    }

    PinnedStagingBuffer stage;
    bool ok = stage.init();
    if (!ok && err) *err = "hipHostMalloc failed in fold_bf16_weight_inplace";
    for (size_t idx = 0; ok && idx < matches.size(); ++idx) {
        const auto& item = matches[idx];
        ok = stage.h2d(d_a, item.match.lora_a->host_ptr, item.match.lora_a->nbytes(), stream) &&
             stage.h2d(d_b, item.match.lora_b->host_ptr, item.match.lora_b->nbytes(), stream);
        if (ok) {
            const float scale_factor = (item.match.alpha / static_cast<float>(item.match.rank)) * item.strength;
            const float beta = (idx == 0) ? 0.0f : 1.0f;
            ok = blas.gemm_bf16_to_f32(d_b, d_a, false, d_delta, N, K, item.match.rank, scale_factor, beta, stream, err);
        }
    }
    if (ok) {
        launch_f32_add_to_bf16_inplace(weight_bf16_dev, d_delta, static_cast<int64_t>(N) * K, stream);
        ok = (hipStreamSynchronize(stream) == hipSuccess);
        if (!ok && err) *err = "hipStreamSynchronize failed in fold_bf16_weight_inplace";
    }

    (void)hipFree(d_delta);
    (void)hipFree(d_b);
    (void)hipFree(d_a);
    return ok;
}

} // namespace

bool H3LoRAFolder::resolve_block_arena_targets(
    const SafetensorsMmap& model_st,
    const H3Config& cfg,
    int32_t layer_idx,
    void* block_arena_begin,
    size_t block_arena_bytes,
    H3BlockFoldTargets& out_targets,
    std::string* err)
{
    if (!block_arena_begin) {
        if (err) *err = "Null block_arena_begin in resolve_block_arena_targets";
        return false;
    }
    const auto keys = block_keys(layer_idx);
    size_t off = 0;

    auto step_entry = [&](const std::string& k) -> bool {
        if (!model_st.has(k)) {
            if (err) *err = "Missing model key in resolve_block_arena_targets: " + k;
            return false;
        }
        off += align256(model_st.at(k).nbytes());
        return true;
    };

    if (!step_entry(keys.norm1_weight)) return false;
    if (!step_entry(keys.norm2_weight)) return false;
    if (!step_entry(keys.q_norm_weight)) return false;
    if (!step_entry(keys.k_norm_weight)) return false;

    uint8_t* base = static_cast<uint8_t*>(block_arena_begin);
    const std::string p = "blocks." + std::to_string(layer_idx) + ".";

    auto step_linear = [&](const std::string& prefix,
                           const std::string& wk,
                           const std::string& sk,
                           const std::string& bk,
                           const std::string& qk,
                           H3QuantLinearFoldTarget& dst) -> bool {
        if (!model_st.has(wk) || !model_st.has(sk)) {
            if (err) *err = "Missing linear weight/scale in resolve_block_arena_targets: " + wk;
            return false;
        }
        const auto& ew = model_st.at(wk);
        const auto& es = model_st.at(sk);
        const int32_t N = static_cast<int32_t>(ew.shape[0]);
        const int32_t K = static_cast<int32_t>(ew.shape[1]);
        const size_t tiled_bytes = kernels::tiled_weight_i8_bytes(N, K);

        dst.model_prefix = prefix;
        dst.qdata_btiled = reinterpret_cast<int8_t*>(base + off);
        off += align256(tiled_bytes);

        dst.weight_scale = reinterpret_cast<float*>(base + off);
        off += align256(es.nbytes());

        if (!bk.empty() && model_st.has(bk)) {
            off += align256(model_st.at(bk).nbytes());
        }
        dst.N = N;
        dst.K = K;
        dst.convrot_group = detect_convrot_group(model_st, qk, 256);
        return true;
    };

    out_targets.layer_idx = layer_idx;
    if (!step_linear(p + "attn.qkv_proj", keys.qkv_weight, keys.qkv_scale, keys.qkv_bias, keys.qkv_quant, out_targets.linears[0])) return false;
    if (!step_linear(p + "attn.out_proj", keys.out_weight, keys.out_scale, keys.out_bias, keys.out_quant, out_targets.linears[1])) return false;
    if (!step_linear(p + "mlp.fc1",       keys.fc1_weight, keys.fc1_scale, keys.fc1_bias, keys.fc1_quant, out_targets.linears[2])) return false;
    if (!step_linear(p + "mlp.fc2",       keys.fc2_weight, keys.fc2_scale, keys.fc2_bias, keys.fc2_quant, out_targets.linears[3])) return false;

    const auto adaln_layout = H3DiTBlock::compute_adaln_packet_layout(cfg);
    off += 2 * align256(adaln_layout.total_bytes);

    if (block_arena_bytes != 0 && off != block_arena_bytes) {
        if (err) {
            *err = "Arena offset mismatch in resolve_block_arena_targets: computed=" +
                   std::to_string(off) + " actual=" + std::to_string(block_arena_bytes);
        }
        return false;
    }
    return true;
}

bool H3LoRAFolder::fold_targets_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    float strength,
    hipStream_t compute_stream,
    std::string* err)
{
    if (strength == 0.0f || targets.empty()) {
        stats_ = H3LoRAFoldStats{};
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    const OpenedLoRAView view{&lora_st, strength, ""};
    return fold_opened_loras_targets_inplace(
        std::span<const OpenedLoRAView>(&view, 1),
        blas, targets, compute_stream, {}, stats_, err);
}

bool H3LoRAFolder::fold_targets_inplace(
    std::span<const H3LoRASpec> loras,
    const kernels::BlasLtContext& blas,
    const std::vector<H3QuantLinearFoldTarget>& targets,
    hipStream_t compute_stream,
    std::string* err,
    std::span<const std::string> extra_known_prefixes)
{
    stats_ = H3LoRAFoldStats{};
    if (targets.empty() || loras.empty()) {
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    std::vector<std::unique_ptr<SafetensorsMmap>> mmaps;
    std::vector<OpenedLoRAView> views;
    mmaps.reserve(loras.size());
    views.reserve(loras.size());
    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        auto st = std::make_unique<SafetensorsMmap>();
        if (!st->open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(*st, err)) {
            return false;
        }
        views.push_back(OpenedLoRAView{st.get(), spec.strength, spec.path});
        mmaps.push_back(std::move(st));
    }
    if (views.empty()) {
        stats_.skipped_matrices = static_cast<int32_t>(targets.size());
        return true;
    }
    return fold_opened_loras_targets_inplace(
        views, blas, targets, compute_stream, extra_known_prefixes, stats_, err);
}

bool H3LoRAFolder::fold_single_block_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const H3BlockFoldTargets& block_targets,
    float strength,
    const std::array<int8_t*, 4>* debug_rowmajor_out,
    hipStream_t compute_stream,
    std::string* err)
{
    std::vector<H3QuantLinearFoldTarget> vec(block_targets.linears.begin(), block_targets.linears.end());
    if (!fold_targets_inplace(lora_st, blas, vec, strength, compute_stream, err)) {
        return false;
    }
    if (debug_rowmajor_out != nullptr) {
        for (size_t i = 0; i < 4; ++i) {
            int8_t* dst = (*debug_rowmajor_out)[i];
            if (dst != nullptr) {
                const auto& t = block_targets.linears[i];
                launch_unpack_btiled_i8_to_rowmajor(t.qdata_btiled, dst, t.N, t.K, compute_stream);
            }
        }
        if (hipStreamSynchronize(compute_stream) != hipSuccess) {
            if (err) *err = "hipStreamSynchronize failed unpacking debug rowmajor weights";
            return false;
        }
    }
    return true;
}

bool H3LoRAFolder::fold_bf16_weight_inplace(
    const SafetensorsMmap& lora_st,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    float strength,
    hipStream_t stream,
    std::string* err)
{
    if (strength == 0.0f) return true;
    const OpenedLoRAView view{&lora_st, strength, ""};
    return fold_opened_loras_bf16_inplace(
        std::span<const OpenedLoRAView>(&view, 1),
        blas, model_prefix, weight_bf16_dev, N, K, stream, err);
}

bool H3LoRAFolder::fold_bf16_weight_inplace(
    std::span<const H3LoRASpec> loras,
    const kernels::BlasLtContext& blas,
    const std::string& model_prefix,
    __hip_bfloat16* weight_bf16_dev,
    int32_t N,
    int32_t K,
    hipStream_t stream,
    std::string* err)
{
    if (loras.empty()) return true;
    std::vector<std::unique_ptr<SafetensorsMmap>> mmaps;
    std::vector<OpenedLoRAView> views;
    mmaps.reserve(loras.size());
    views.reserve(loras.size());
    for (const auto& spec : loras) {
        if (spec.path.empty() || spec.strength == 0.0f) continue;
        auto st = std::make_unique<SafetensorsMmap>();
        if (!st->open(spec.path, err)) {
            return false;
        }
        if (!check_lora_lossless_quant_policy(*st, err)) {
            return false;
        }
        views.push_back(OpenedLoRAView{st.get(), spec.strength, spec.path});
        mmaps.push_back(std::move(st));
    }
    if (views.empty()) return true;
    return fold_opened_loras_bf16_inplace(
        views, blas, model_prefix, weight_bf16_dev, N, K, stream, err);
}

} // namespace r9700::models::h3
