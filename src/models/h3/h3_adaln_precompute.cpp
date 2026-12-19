#include "models/h3/h3_adaln_precompute.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace r9700::models::h3 {

namespace {

size_t align256(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

int16_t detect_adaln_convrot_group(const SafetensorsMmap& st, const std::string& quant_key, int16_t fallback) {
    if (!quant_key.empty() && st.has(quant_key)) {
        ComfyQuantInfo qi{};
        if (parse_comfy_quant(st.read_utf8_tensor(quant_key), qi)) {
            if (qi.convrot && qi.convrot_groupsize > 0) {
                return static_cast<int16_t>(qi.convrot_groupsize);
            }
            if (!qi.convrot) {
                return 0;
            }
        }
    }
    return fallback;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
inline void stream_copy_avx2(uint8_t* dst, const uint8_t* src, size_t len) {
    if ((reinterpret_cast<uintptr_t>(dst) & 31ULL) == 0ULL && len >= 128ULL) {
        const size_t vec_bytes = len & ~127ULL;
        for (size_t off = 0; off < vec_bytes; off += 128ULL) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 0));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 0),  v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 96), v3);
        }
        _mm_sfence();
        dst += vec_bytes;
        src += vec_bytes;
        len -= vec_bytes;
    }
    if (len > 0) {
        std::memcpy(dst, src, len);
    }
}
#endif

// Persistent lightweight thread pool for parallel memcpy into pinned memory (zero per-layer thread spawn overhead)
class ParallelMemcpyPool {
public:
    explicit ParallelMemcpyPool(int num_threads)
        : num_threads_(std::max(1, num_threads))
    {
        if (num_threads_ <= 1) return;
        workers_.reserve(static_cast<size_t>(num_threads_ - 1));
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ParallelMemcpyPool() {
        if (num_threads_ <= 1) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void copy(void* dst, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
        if (num_threads_ <= 1 || nbytes < (1ULL << 20)) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            dst_ = static_cast<uint8_t*>(dst);
            src_ = static_cast<const uint8_t*>(src);
            nbytes_ = nbytes;
            remaining_ = num_threads_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();
        copy_slice(0);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        }
    }

private:
    void copy_slice(int tid) {
        const size_t chunk = ((nbytes_ + static_cast<size_t>(num_threads_) - 1ULL) /
                              static_cast<size_t>(num_threads_) + 4095ULL) & ~4095ULL;
        const size_t begin = static_cast<size_t>(tid) * chunk;
        if (begin >= nbytes_) return;
        const size_t end = std::min(nbytes_, begin + chunk);
        uint8_t* d = dst_ + begin;
        const uint8_t* s = src_ + begin;
        size_t len = end - begin;
#if defined(__x86_64__) || defined(_M_X64)
        stream_copy_avx2(d, s, len);
#else
        std::memcpy(d, s, len);
#endif
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            copy_slice(tid);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint8_t* dst_ = nullptr;
    const uint8_t* src_ = nullptr;
    size_t nbytes_ = 0;
    int remaining_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

bool pack_adaln_packet_fast(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    const H3AdaLNPacketLayout& layout,
    int layer_idx,
    void* dst_host_buf,
    ParallelMemcpyPool& pool,
    int pack_threads,
    std::string* err)
{
    if (pack_threads == 1) {
        // Exact baseline path delegating to H3DiTBlock::pack_adaln_host_packet
        return H3DiTBlock::pack_adaln_host_packet(st, cfg, layer_idx, dst_host_buf, err);
    }

    const auto keys = block_keys(layer_idx);
    if (!st.has(keys.adaln_weight) || !st.has(keys.adaln_scale) || !st.has(keys.adaln_bias)) {
        if (err) *err = "Missing adaln_proj tensor keys for layer " + std::to_string(layer_idx);
        return false;
    }
    const auto& ew = st.at(keys.adaln_weight);
    const auto& es = st.at(keys.adaln_scale);
    const auto& eb = st.at(keys.adaln_bias);
    if (ew.nbytes() != layout.qdata_bytes || es.nbytes() != layout.scale_bytes || eb.nbytes() != layout.bias_bytes) {
        if (err) *err = "AdaLN tensor byte size mismatch against H3Config";
        return false;
    }

    auto* dst = static_cast<uint8_t*>(dst_host_buf);
    // Parallel copy 248 MiB qdata without redundant full-buffer memset
    pool.copy(dst + layout.qdata_off, ew.host_ptr, layout.qdata_bytes);
    if (layout.scale_off > layout.qdata_off + layout.qdata_bytes) {
        std::memset(dst + layout.qdata_off + layout.qdata_bytes, 0,
                    layout.scale_off - (layout.qdata_off + layout.qdata_bytes));
    }
    std::memcpy(dst + layout.scale_off, es.host_ptr, layout.scale_bytes);
    if (layout.bias_off > layout.scale_off + layout.scale_bytes) {
        std::memset(dst + layout.scale_off + layout.scale_bytes, 0,
                    layout.bias_off - (layout.scale_off + layout.scale_bytes));
    }
    std::memcpy(dst + layout.bias_off, eb.host_ptr, layout.bias_bytes);
    if (layout.total_bytes > layout.bias_off + layout.bias_bytes) {
        std::memset(dst + layout.bias_off + layout.bias_bytes, 0,
                    layout.total_bytes - (layout.bias_off + layout.bias_bytes));
    }
    return true;
}

struct ScopedUnprunedTemp {
    void* host_buf[2] = {nullptr, nullptr};
    uint8_t* dev_slot[2] = {nullptr, nullptr};
    uint8_t* dev_work = nullptr;
    hipStream_t dma_stream = nullptr;
    hipEvent_t h2d_done[2] = {nullptr, nullptr};
    hipEvent_t compute_done[2] = {nullptr, nullptr};
    hipEvent_t ev_gpu_start = nullptr;
    hipEvent_t ev_gpu_stop = nullptr;

    ~ScopedUnprunedTemp() {
        if (ev_gpu_start) (void)hipEventDestroy(ev_gpu_start);
        if (ev_gpu_stop)  (void)hipEventDestroy(ev_gpu_stop);
        for (int i = 0; i < 2; ++i) {
            if (h2d_done[i])     (void)hipEventDestroy(h2d_done[i]);
            if (compute_done[i]) (void)hipEventDestroy(compute_done[i]);
        }
        if (dma_stream) (void)hipStreamDestroy(dma_stream);
        if (dev_work)   (void)hipFree(dev_work);
        for (int i = 0; i < 2; ++i) {
            if (dev_slot[i]) (void)hipFree(dev_slot[i]);
            if (host_buf[i]) (void)hipHostFree(host_buf[i]);
        }
    }
};

struct ScopedPrunedTemp {
    void* host_buf[2] = {nullptr, nullptr};
    uint8_t* dev_slot[2] = {nullptr, nullptr};
    __hip_bfloat16* dev_adaln_raw = nullptr;
    hipStream_t dma_stream = nullptr;
    hipEvent_t h2d_done[2] = {nullptr, nullptr};
    hipEvent_t compute_done[2] = {nullptr, nullptr};
    hipEvent_t ev_gpu_start = nullptr;
    hipEvent_t ev_gpu_stop = nullptr;

    ~ScopedPrunedTemp() {
        if (ev_gpu_start) (void)hipEventDestroy(ev_gpu_start);
        if (ev_gpu_stop)  (void)hipEventDestroy(ev_gpu_stop);
        for (int i = 0; i < 2; ++i) {
            if (h2d_done[i])     (void)hipEventDestroy(h2d_done[i]);
            if (compute_done[i]) (void)hipEventDestroy(compute_done[i]);
        }
        if (dma_stream)    (void)hipStreamDestroy(dma_stream);
        if (dev_adaln_raw) (void)hipFree(dev_adaln_raw);
        for (int i = 0; i < 2; ++i) {
            if (dev_slot[i]) (void)hipFree(dev_slot[i]);
            if (host_buf[i]) (void)hipHostFree(host_buf[i]);
        }
    }
};

} // namespace

bool H3AdalnTable::allocate(
    StaticArena& arena,
    int32_t layers,
    int32_t m_all,
    int32_t n_modalities,
    int32_t hidden_size)
{
    if (layers <= 0 || m_all <= 0 || n_modalities <= 0 || hidden_size <= 0) {
        return false;
    }
    num_layers = layers;
    M_all = m_all;
    n_mod = n_modalities;
    hidden = hidden_size;
    per_tensor_elems = static_cast<size_t>(m_all) * static_cast<size_t>(n_modalities) *
                       static_cast<size_t>(hidden_size);
    per_layer_elems = 6ULL * per_tensor_elems;
    const size_t raw_bytes = static_cast<size_t>(layers) * per_layer_elems * sizeof(__hip_bfloat16);
    total_bytes = align256(raw_bytes);
    base_ptr = static_cast<__hip_bfloat16*>(arena.alloc(total_bytes, 256));
    return base_ptr != nullptr;
}

bool H3AdalnPrecomputer::precompute(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    const __hip_bfloat16* t_emb_all_dev,
    int32_t M_all,
    StaticArena& table_arena,
    H3AdalnTable& out_table,
    hipStream_t compute_stream,
    std::string* err)
{
    const auto t_wall_begin = std::chrono::steady_clock::now();
    stats_ = H3AdalnPrecomputeStats{};
    stats_.pack_threads = pack_threads_;

    if (!t_emb_all_dev || M_all <= 0 || cfg.num_layers <= 0 || cfg.hidden_size <= 0 ||
        cfg.adaln_in_dim <= 0 || cfg.adaln_out_features <= 0) {
        if (err) *err = "Invalid arguments or H3Config in H3AdalnPrecomputer::precompute";
        return false;
    }

    const int32_t denom = 6 * cfg.hidden_size;
    if (cfg.adaln_out_features % denom != 0) {
        if (err) *err = "adaln_out_features is not divisible by 6 * hidden_size";
        return false;
    }
    const int32_t n_mod = cfg.adaln_out_features / denom;
    const int32_t mod_rows = M_all * n_mod;

    // Allocate output table in table_arena if not already matching
    if (!out_table.base_ptr ||
        out_table.num_layers != cfg.num_layers ||
        out_table.M_all != M_all ||
        out_table.n_mod != n_mod ||
        out_table.hidden != cfg.hidden_size) {
        if (!out_table.allocate(table_arena, cfg.num_layers, M_all, n_mod, cfg.hidden_size)) {
            if (err) *err = "table_arena OOM allocating H3AdalnTable";
            return false;
        }
    }
    stats_.table_bytes = out_table.total_bytes;

    if (!cfg.adaln_is_pruned) {
        // ================= Unpruned INT8 ConvRot + Wave32 WMMA Dual-Buffer Path =================
        const H3AdaLNPacketLayout layout = H3DiTBlock::compute_adaln_packet_layout(cfg);
        const size_t t_q_bytes = align256(static_cast<size_t>(M_all) * static_cast<size_t>(cfg.adaln_in_dim) * sizeof(int8_t));
        const size_t t_scale_bytes = align256(static_cast<size_t>(M_all) * sizeof(float));
        const size_t raw_bf16_bytes = align256(static_cast<size_t>(M_all) * static_cast<size_t>(cfg.adaln_out_features) * sizeof(__hip_bfloat16));
        const size_t work_bytes = t_q_bytes + t_scale_bytes + raw_bf16_bytes;

        ScopedUnprunedTemp tmp;
        for (int s = 0; s < 2; ++s) {
            if (hipHostMalloc(&tmp.host_buf[s], layout.total_bytes, hipHostMallocDefault) != hipSuccess) {
                if (err) *err = "hipHostMalloc failed for AdaLN dual-buffer pinned packet";
                return false;
            }
            if (hipMalloc(&tmp.dev_slot[s], layout.total_bytes) != hipSuccess) {
                if (err) *err = "hipMalloc failed for AdaLN dual-buffer device slot";
                return false;
            }
            if (hipEventCreateWithFlags(&tmp.h2d_done[s], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&tmp.compute_done[s], hipEventDisableTiming) != hipSuccess) {
                if (err) *err = "hipEventCreateWithFlags failed";
                return false;
            }
        }
        if (hipMalloc(&tmp.dev_work, work_bytes) != hipSuccess) {
            if (err) *err = "hipMalloc failed for temporary AdaLN work buffer";
            return false;
        }
        if (hipStreamCreateWithFlags(&tmp.dma_stream, hipStreamNonBlocking) != hipSuccess) {
            if (err) *err = "hipStreamCreateWithFlags failed for AdaLN dma_stream";
            return false;
        }
        if (hipEventCreate(&tmp.ev_gpu_start) != hipSuccess ||
            hipEventCreate(&tmp.ev_gpu_stop) != hipSuccess) {
            if (err) *err = "hipEventCreate failed for timing";
            return false;
        }

        stats_.temp_pinned_bytes = 2ULL * layout.total_bytes;
        stats_.temp_device_bytes = 2ULL * layout.total_bytes + work_bytes;

        auto* d_t_q = reinterpret_cast<int8_t*>(tmp.dev_work);
        auto* d_t_scale = reinterpret_cast<float*>(tmp.dev_work + t_q_bytes);
        auto* d_adaln_raw = reinterpret_cast<__hip_bfloat16*>(tmp.dev_work + t_q_bytes + t_scale_bytes);

        std::vector<int16_t> layer_groups(static_cast<size_t>(cfg.num_layers), 64);
        for (int L = 0; L < cfg.num_layers; ++L) {
            layer_groups[static_cast<size_t>(L)] = detect_adaln_convrot_group(st, block_keys(L).adaln_quant, 64);
        }

        ParallelMemcpyPool pool(pack_threads_);
        const auto t_pipe_begin = std::chrono::steady_clock::now();

        // 1) Quantize SiLU(t_emb_all_dev) -> ConvRot(G=64) + INT8 once for all 50 layers
        int16_t active_group = layer_groups[0];
        (void)hipEventRecord(tmp.ev_gpu_start, compute_stream);
        kernels::launch_convrot_quant_i8(
            t_emb_all_dev, d_t_q, d_t_scale,
            M_all, cfg.adaln_in_dim, active_group,
            /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);

        // Prologue: pack layer 0 & enqueue H2D DMA into slot 0
        if (!pack_adaln_packet_fast(st, cfg, layout, 0, tmp.host_buf[0], pool, pack_threads_, err)) {
            return false;
        }
        if (hipMemcpyAsync(tmp.dev_slot[0], tmp.host_buf[0], layout.total_bytes,
                           hipMemcpyHostToDevice, tmp.dma_stream) != hipSuccess) {
            if (err) *err = "hipMemcpyAsync failed for layer 0 AdaLN packet";
            return false;
        }
        (void)hipEventRecord(tmp.h2d_done[0], tmp.dma_stream);

        // 3) Dual-buffer async pipeline across all layers
        for (int L = 0; L < cfg.num_layers; ++L) {
            const int cur = L & 1;
            const int nxt = (L + 1) & 1;

            if (layer_groups[static_cast<size_t>(L)] != active_group) {
                active_group = layer_groups[static_cast<size_t>(L)];
                kernels::launch_convrot_quant_i8(
                    t_emb_all_dev, d_t_q, d_t_scale,
                    M_all, cfg.adaln_in_dim, active_group,
                    /*apply_silu=*/true, /*tiled_a=*/false, compute_stream);
            }

            QuantWeightView adaln_w_view{
                reinterpret_cast<const int8_t*>(tmp.dev_slot[cur] + layout.qdata_off),
                reinterpret_cast<const float*>(tmp.dev_slot[cur] + layout.scale_off),
                reinterpret_cast<const __hip_bfloat16*>(tmp.dev_slot[cur] + layout.bias_off),
                cfg.adaln_out_features,
                cfg.adaln_in_dim,
                active_group,
                /*weight_tiled=*/false
            };

            // Wait for layer L's H2D DMA on compute_stream, then launch GEMM + Split
            (void)hipStreamWaitEvent(compute_stream, tmp.h2d_done[cur], 0);
            kernels::launch_gemm_i8_bf16(
                d_t_q, adaln_w_view, d_t_scale, d_adaln_raw,
                M_all, /*a_tiled=*/false, compute_stream);
            (void)hipEventRecord(tmp.compute_done[cur], compute_stream);

            const auto ptrs = out_table.layer_ptrs(L);
            launch_split_adaln_6_bf16(
                d_adaln_raw,
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                mod_rows, cfg.hidden_size, compute_stream);

            // Overlap CPU host pack + H2D DMA for layer L+1 while GPU runs layer L
            if (L + 1 < cfg.num_layers) {
                if (L + 1 >= 2) {
                    if (hipEventSynchronize(tmp.h2d_done[nxt]) != hipSuccess) {
                        if (err) *err = "hipEventSynchronize(h2d_done) failed";
                        return false;
                    }
                }
                if (!pack_adaln_packet_fast(st, cfg, layout, L + 1, tmp.host_buf[nxt], pool, pack_threads_, err)) {
                    return false;
                }
                if (L + 1 >= 2) {
                    (void)hipStreamWaitEvent(tmp.dma_stream, tmp.compute_done[nxt], 0);
                }
                if (hipMemcpyAsync(tmp.dev_slot[nxt], tmp.host_buf[nxt], layout.total_bytes,
                                   hipMemcpyHostToDevice, tmp.dma_stream) != hipSuccess) {
                    if (err) *err = "hipMemcpyAsync failed for AdaLN packet";
                    return false;
                }
                (void)hipEventRecord(tmp.h2d_done[nxt], tmp.dma_stream);
            }
        }

        (void)hipEventRecord(tmp.ev_gpu_stop, compute_stream);
        if (hipStreamSynchronize(tmp.dma_stream) != hipSuccess ||
            hipStreamSynchronize(compute_stream) != hipSuccess) {
            if (err) *err = "Stream synchronization failed at end of AdaLN precompute";
            return false;
        }
        float gpu_ms = 0.0f;
        (void)hipEventElapsedTime(&gpu_ms, tmp.ev_gpu_start, tmp.ev_gpu_stop);
        stats_.gpu_dma_ms = static_cast<double>(gpu_ms);
        const auto t_pipe_end = std::chrono::steady_clock::now();
        stats_.pipeline_wall_ms = std::chrono::duration<double, std::milli>(t_pipe_end - t_pipe_begin).count();
    } else {
        // ================= Pruned Small-Dim Compatibility Path (BF16 / F16 / F32) =================
        if (cfg.adaln_in_dim > 64) {
            if (err) *err = "Pruned AdaLN path requires adaln_in_dim <= 64";
            return false;
        }
        const auto k0 = block_keys(0);
        if (!st.has(k0.adaln_weight)) {
            if (err) *err = "Missing blocks.0.adaln_proj.linear.weight in pruned model";
            return false;
        }
        const DType w_dtype = st.at(k0.adaln_weight).dtype;
        const bool has_bias = st.has(k0.adaln_bias);
        const DType b_dtype = has_bias ? st.at(k0.adaln_bias).dtype : DType::BF16;
        if ((w_dtype != DType::BF16 && w_dtype != DType::F16 && w_dtype != DType::F32) ||
            (has_bias && b_dtype != DType::BF16 && b_dtype != DType::F16 && b_dtype != DType::F32)) {
            if (err) *err = "Unsupported pruned AdaLN weight/bias dtype (expected BF16/F16/F32)";
            return false;
        }

        const size_t w_bytes = static_cast<size_t>(cfg.adaln_out_features) *
                               static_cast<size_t>(cfg.adaln_in_dim) * dtype_bytes(w_dtype);
        const size_t w_off_end = align256(w_bytes);
        const size_t b_bytes = has_bias
            ? (static_cast<size_t>(cfg.adaln_out_features) * dtype_bytes(b_dtype))
            : 0ULL;
        const size_t pkt_bytes = align256(w_off_end + b_bytes);
        const size_t raw_bf16_bytes = align256(static_cast<size_t>(M_all) *
                                               static_cast<size_t>(cfg.adaln_out_features) *
                                               sizeof(__hip_bfloat16));

        ScopedPrunedTemp tmp;
        for (int s = 0; s < 2; ++s) {
            if (hipHostMalloc(&tmp.host_buf[s], pkt_bytes, hipHostMallocDefault) != hipSuccess ||
                hipMalloc(&tmp.dev_slot[s], pkt_bytes) != hipSuccess ||
                hipEventCreateWithFlags(&tmp.h2d_done[s], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&tmp.compute_done[s], hipEventDisableTiming) != hipSuccess) {
                if (err) *err = "Failed allocating pruned AdaLN dual-buffer resources";
                return false;
            }
        }
        if (hipMalloc(&tmp.dev_adaln_raw, raw_bf16_bytes) != hipSuccess ||
            hipStreamCreateWithFlags(&tmp.dma_stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreate(&tmp.ev_gpu_start) != hipSuccess ||
            hipEventCreate(&tmp.ev_gpu_stop) != hipSuccess) {
            if (err) *err = "Failed allocating pruned AdaLN work buffer / stream";
            return false;
        }

        stats_.temp_pinned_bytes = 2ULL * pkt_bytes;
        stats_.temp_device_bytes = 2ULL * pkt_bytes + raw_bf16_bytes;

        auto pack_pruned = [&](int layer_idx, void* dst_buf) -> bool {
            const auto keys = block_keys(layer_idx);
            if (!st.has(keys.adaln_weight) || (has_bias && !st.has(keys.adaln_bias))) {
                if (err) *err = "Missing pruned adaln_proj keys at layer " + std::to_string(layer_idx);
                return false;
            }
            const auto& ew = st.at(keys.adaln_weight);
            if (ew.dtype != w_dtype || ew.nbytes() != w_bytes) {
                if (err) *err = "Pruned adaln weight dtype/size mismatch at layer " + std::to_string(layer_idx);
                return false;
            }
            auto* dst = static_cast<uint8_t*>(dst_buf);
            std::memcpy(dst, ew.host_ptr, w_bytes);
            if (has_bias) {
                const auto& eb = st.at(keys.adaln_bias);
                if (eb.dtype != b_dtype || eb.nbytes() != b_bytes) {
                    if (err) *err = "Pruned adaln bias dtype/size mismatch at layer " + std::to_string(layer_idx);
                    return false;
                }
                std::memcpy(dst + w_off_end, eb.host_ptr, b_bytes);
            }
            return true;
        };

        const auto t_pipe_begin = std::chrono::steady_clock::now();
        (void)hipEventRecord(tmp.ev_gpu_start, compute_stream);
        if (!pack_pruned(0, tmp.host_buf[0])) return false;
        if (hipMemcpyAsync(tmp.dev_slot[0], tmp.host_buf[0], pkt_bytes,
                           hipMemcpyHostToDevice, tmp.dma_stream) != hipSuccess) {
            if (err) *err = "hipMemcpyAsync failed on pruned AdaLN layer 0";
            return false;
        }
        (void)hipEventRecord(tmp.h2d_done[0], tmp.dma_stream);

        for (int L = 0; L < cfg.num_layers; ++L) {
            const int cur = L & 1;
            const int nxt = (L + 1) & 1;

            (void)hipStreamWaitEvent(compute_stream, tmp.h2d_done[cur], 0);
            const void* d_w = tmp.dev_slot[cur];
            const void* d_b = has_bias ? (tmp.dev_slot[cur] + w_off_end) : nullptr;
            if (launch_pruned_adaln_linear_bf16(
                    t_emb_all_dev, d_w, w_dtype, d_b, b_dtype,
                    tmp.dev_adaln_raw, M_all, cfg.adaln_in_dim, cfg.adaln_out_features,
                    compute_stream) != hipSuccess) {
                if (err) *err = "launch_pruned_adaln_linear_bf16 failed";
                return false;
            }
            (void)hipEventRecord(tmp.compute_done[cur], compute_stream);

            const auto ptrs = out_table.layer_ptrs(L);
            launch_split_adaln_6_bf16(
                tmp.dev_adaln_raw,
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                mod_rows, cfg.hidden_size, compute_stream);

            if (L + 1 < cfg.num_layers) {
                if (L + 1 >= 2) {
                    if (hipEventSynchronize(tmp.h2d_done[nxt]) != hipSuccess) {
                        if (err) *err = "hipEventSynchronize failed on pruned AdaLN";
                        return false;
                    }
                }
                if (!pack_pruned(L + 1, tmp.host_buf[nxt])) return false;
                if (L + 1 >= 2) {
                    (void)hipStreamWaitEvent(tmp.dma_stream, tmp.compute_done[nxt], 0);
                }
                if (hipMemcpyAsync(tmp.dev_slot[nxt], tmp.host_buf[nxt], pkt_bytes,
                                   hipMemcpyHostToDevice, tmp.dma_stream) != hipSuccess) {
                    if (err) *err = "hipMemcpyAsync failed on pruned AdaLN";
                    return false;
                }
                (void)hipEventRecord(tmp.h2d_done[nxt], tmp.dma_stream);
            }
        }

        (void)hipEventRecord(tmp.ev_gpu_stop, compute_stream);
        if (hipStreamSynchronize(tmp.dma_stream) != hipSuccess ||
            hipStreamSynchronize(compute_stream) != hipSuccess) {
            if (err) *err = "Stream synchronization failed at end of pruned AdaLN precompute";
            return false;
        }
        float gpu_ms = 0.0f;
        (void)hipEventElapsedTime(&gpu_ms, tmp.ev_gpu_start, tmp.ev_gpu_stop);
        stats_.gpu_dma_ms = static_cast<double>(gpu_ms);
        const auto t_pipe_end = std::chrono::steady_clock::now();
        stats_.pipeline_wall_ms = std::chrono::duration<double, std::milli>(t_pipe_end - t_pipe_begin).count();
    }

    // ScopedUnprunedTemp / ScopedPrunedTemp destructor frees all temporary pinned & device buffers here
    const auto t_wall_end = std::chrono::steady_clock::now();
    stats_.total_wall_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_begin).count();
    stats_.alloc_free_ms = std::max(0.0, stats_.total_wall_ms - stats_.pipeline_wall_ms);
    return true;
}

} // namespace r9700::models::h3
