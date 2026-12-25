// bench_sparse_p35.cpp — Phase 35 benchmark driver: NIMNIM perf3 (block_kv /
// spark_reblock knobs) on the Phase-30 driver base (bench_sparse_p30.cpp).
// xpu-sparse-attn (cooperative top-k + K/V SLM staging on the B70 128 KiB
// local_mem_size, two-kernel prep, SparseAttnStats counters).
//
// ONE shape per process, ONE in-order queue, device USM + pinned host staging,
// synthetic data only (no owner weights / no gold).  The scalar binary is
// built with -DXPU_SPARSE_FORCE_SCALAR (the production gate is overridden in
// launch_attn_sparse_xpu; see the p27 patch).
//
// Phase 30: same driver as phase 27 + the perf2 runtime knobs:
// Usage: bench_sparse_p30 <xmx|scalar|prep> <S> <H> <D> <topk> [iter]
//                 [kv_mode] [sel_mode] [slot_grouping] [slots_per_wg]
//   kv_mode       0 auto / 1 unstaged-64KiB / 2 staged-128KiB
//   sel_mode      0 cooperative / 1 legacy
//   slot_grouping 0 strided / 1 same-head runs
//   slots_per_wg  1 / 2 (pair; requires staged)
// (defaults 0 0 0 1 = perf2 auto defaults)
// Env:   REF_ROWS=N  dense reference over the first N query rows of every head
//                    (bounded; default 0 = none)
//        XPU_DEBUG=1 extra device diagnostics (local_mem_size etc.)
//
// Prints (per run): device info, CPU-side VRAM budget before any allocation,
// warm-up ms (first launch incl. JIT), per-iteration prep/fused/total ms
// (host wall around q.wait()), exact_cnt distribution, SparseAttnStats
// counters read via sparse_read_stats(), finite/NaN/zero/nonzero/rms, optional
// dense-ref relL2, and a final RESULT line.
#include <sycl/sycl.hpp>

#include "attn_sparse_xpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace sycl;
using namespace xpu_sparse_attn;

static std::vector<float> synth_f32(size_t n, uint32_t seed, float amp = 1.0f) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f;
        v[i] = amp * (2.0f * u - 1.0f);
    }
    return v;
}
static std::vector<__hip_bfloat16> to_bf16(const std::vector<float>& f) {
    std::vector<__hip_bfloat16> out(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        out[i] = __hip_bfloat16(f32_to_bf16_rne(f[i]));
    return out;
}
static float fb(const __hip_bfloat16& b) { return bf16_bits_to_f32(b.bits); }

template <typename T>
struct DevBuf {
    queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(queue& qq, size_t n_) : q(&qq), n(n_) {
        p = static_cast<T*>(malloc_device<T>(n_ ? n_ : 1, qq));
        if (!p) { std::printf("FATAL malloc_device(%zu) failed\n", n_ * sizeof(T)); std::exit(3); }
    }
    ~DevBuf() { if (p) free(p, *q); }
    T* data() { return p; }
};

template <typename T>
static void h2d(queue& q, T* dst, const std::vector<T>& src) {
    if (src.empty()) return;
    T* pin = static_cast<T*>(malloc_host<T>(src.size(), q));
    std::memcpy(pin, src.data(), src.size() * sizeof(T));
    q.memcpy(dst, pin, src.size() * sizeof(T)).wait();
    free(pin, q);
}
template <typename T>
static void d2h(queue& q, std::vector<T>& dst, const T* src) {
    if (dst.empty()) return;
    T* pin = static_cast<T*>(malloc_host<T>(dst.size(), q));
    q.memcpy(pin, src, dst.size() * sizeof(T)).wait();
    std::memcpy(dst.data(), pin, dst.size() * sizeof(T));
    free(pin, q);
}

// Dense bf16 attention reference over the first R query rows of every head.
// Layout [S,H,D]; f32 accumulation, bf16 RNE output.
static void ref_dense_window(const std::vector<__hip_bfloat16>& qb,
                             const std::vector<__hip_bfloat16>& kb,
                             const std::vector<__hip_bfloat16>& vb,
                             std::vector<__hip_bfloat16>& out, int32_t R_rows,
                             int32_t S, int32_t H, int32_t D, float scale) {
    out.assign(static_cast<size_t>(R_rows) * H * D, __hip_bfloat16{});
    std::vector<float> s(S);
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t r = 0; r < R_rows; ++r) {
            float mx = -1e30f;
            for (int32_t c = 0; c < S; ++c) {
                float dot = 0.0f;
                for (int32_t d = 0; d < D; ++d)
                    dot += fb(qb[(size_t(r) * H + h) * D + d]) *
                           fb(kb[(size_t(c) * H + h) * D + d]);
                s[c] = dot * scale;
                if (s[c] > mx) mx = s[c];
            }
            float sum = 0.0f;
            for (int32_t c = 0; c < S; ++c) { s[c] = std::exp(s[c] - mx); sum += s[c]; }
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int32_t c = 0; c < S; ++c)
                    acc += s[c] * inv * fb(vb[(size_t(c) * H + h) * D + d]);
                out[(size_t(r) * H + h) * D + d] =
                    __hip_bfloat16(f32_to_bf16_rne(acc));
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::printf("usage: bench_sparse_p35 <xmx|scalar|prep> <S> <H> <D> <topk> [iter] [kv_mode] [sel_mode] [slot_grouping] [slots_per_wg] [block_kv] [reblock]\n");
        return 2;
    }
    const std::string mode = argv[1];
    int32_t S = std::atoi(argv[2]);
    int32_t H = std::atoi(argv[3]);
    int32_t D = std::atoi(argv[4]);
    float topk = std::atof(argv[5]);
    int iter = argc > 6 ? std::atoi(argv[6]) : 1;
    if (iter < 1) iter = 1;
    if (iter > 20) iter = 20;
    const int kv_mode = argc > 7 ? std::atoi(argv[7]) : 0;
    const int sel_mode = argc > 8 ? std::atoi(argv[8]) : 0;
    const int slot_grouping = argc > 9 ? std::atoi(argv[9]) : 0;
    const int slots_per_wg = argc > 10 ? std::atoi(argv[10]) : 1;
    const int32_t block_kv_req = argc > 11 ? std::atoi(argv[11]) : 64;   // 64 | 128 (gate may fall back)
    const int reblock_req = argc > 12 ? std::atoi(argv[12]) : 0;         // Spark-Reblock off/on
    const int32_t ref_rows = std::getenv("REF_ROWS") ? std::atoi(std::getenv("REF_ROWS")) : 0;

    queue q{property::queue::in_order{}};
    const auto dev = q.get_device();
    const size_t gmem = dev.get_info<info::device::global_mem_size>();
    const size_t slm = dev.get_info<info::device::local_mem_size>();
    const size_t maxwg = dev.get_info<info::device::max_work_group_size>();
    std::printf("device=%s\n", dev.get_info<info::device::name>().c_str());
    std::printf("device global_mem=%.2f GiB local_mem_size=%zu max_wg=%zu\n",
                gmem / (1024.0 * 1024.0 * 1024.0), slm, maxwg);
    std::printf("shape mode=%s S=%d H=%d D=%d topk=%.3f iter=%d\n",
                mode.c_str(), S, H, D, topk, iter);

    SparseAttnConfig cfg;
    cfg.block_q = 64;
    cfg.block_kv = block_kv_req;
    cfg.spark_reblock = reblock_req != 0;
    cfg.D = D;
    cfg.topk_ratio = topk;
    cfg.topk_min = 4;
    cfg.topk_cap = 64;
    cfg.sink_kv0 = 0;
    cfg.sink_kv1 = 4;
    cfg.diagonal = true;
    cfg.reweight_tail = false;
    cfg.force_dense_fallback = false;
    cfg.kv_mode = kv_mode;
    cfg.sel_mode = sel_mode;
    cfg.slot_grouping = slot_grouping;
    cfg.slots_per_wg = slots_per_wg;
    std::printf("knobs req: kv_mode=%d sel_mode=%d slot_grouping=%d slots_per_wg=%d block_kv=%d reblock=%d\n",
                kv_mode, sel_mode, slot_grouping, slots_per_wg, block_kv_req, reblock_req);

    const int32_t NQ = (S + cfg.block_q - 1) / cfg.block_q;
    const int32_t bkv_eff = sparse_effective_block_kv(cfg);  // Phase 33/35 gate
    const int32_t NK = (S + bkv_eff - 1) / bkv_eff;
    std::printf("effective block_kv=%d (requested %d)%s\n", bkv_eff, block_kv_req,
                (block_kv_req == 128 && bkv_eff == 64) ? "  [gate: fallback 128->64]" : "");
    const size_t wsb = sparse_workspace_bytes(S, S, H, cfg);
    const int32_t topk_eff = std::min(std::min(std::max((int)(topk * NK), cfg.topk_min), cfg.topk_cap),
                                      std::max(0, NK));

    // ---- CPU-side budget check BEFORE any allocation (prod safety rule) ----
    const size_t qkv_bytes = (size_t)S * H * D * 2;  // bf16 each
    const size_t total_dev = 3 * qkv_bytes + qkv_bytes /*out*/ + wsb;
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("budget NQ=%d NK=%d topk_eff=%d qkv_each=%.3f GiB (x4=QKV+out) ws=%.4f GiB total=%.3f GiB (%.1f%% of %.2f GiB)\n",
                NQ, NK, topk_eff, qkv_bytes / gib, wsb / gib, total_dev / gib,
                100.0 * total_dev / gmem, gmem / gib);
    if (total_dev > gmem * 0.80) {
        std::printf("REFUSE: estimated device footprint %.3f GiB > 80%% of %.2f GiB global mem\n",
                    total_dev / gib, gmem / gib);
        return 4;
    }
    const size_t host_bytes = 3 * (size_t)S * H * D * 2;  // bf16 host copies
    if (host_bytes > 40ULL * 1024 * 1024 * 1024) {
        std::printf("REFUSE: host input staging %.2f GiB > 40 GiB\n", host_bytes / gib);
        return 4;
    }
    std::printf("cfg: xmx_available=%d kv_staged_expected=%d slm_needed_staged=131072 version=%d\n",
                (int)sparse_xmx_available(q), (int)(slm >= 131072), (int)0);

    auto qf = synth_f32((size_t)S * H * D, 7, 1.0f);
    auto kf = synth_f32((size_t)S * H * D, 8, 1.0f);
    auto vf = synth_f32((size_t)S * H * D, 9, 1.0f);
    auto qb = to_bf16(qf), kb = to_bf16(kf), vb = to_bf16(vf);
    qf.clear(); qf.shrink_to_fit(); kf.clear(); kf.shrink_to_fit(); vf.clear(); vf.shrink_to_fit();

    DevBuf<__hip_bfloat16> dq(q, qb.size()), dk(q, kb.size()), dv(q, vb.size());
    DevBuf<__hip_bfloat16> dout(q, (size_t)S * H * D);
    DevBuf<char> dws(q, wsb ? wsb : 256);
    h2d(q, dq.data(), qb);
    h2d(q, dk.data(), kb);
    h2d(q, dv.data(), vb);
    q.memset(dout.data(), 0, (size_t)S * H * D * 2).wait();
    q.memset(dws.data(), 0, wsb ? wsb : 256).wait();

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int64_t stride = (int64_t)H * D;

    auto launch_prep = [&]() {
        return launch_sparse_prep_xpu(q, dq.data(), stride, dk.data(), stride, dv.data(), stride,
                                      dws.data(), wsb, S, S, H, cfg);
    };
    auto launch_fused = [&]() {
        return launch_attn_sparse_xpu(q, dq.data(), stride, dk.data(), dv.data(), stride,
                                      dout.data(), S, S, H, scale, cfg, dws.data(), wsb, nullptr);
    };

    // RB_DUMP=1: run prep once, dump the reblock region (k', v', means', perm, orig_of)
    if (std::getenv("RB_DUMP")) {
        launch_prep(); q.wait();
        const int32_t bkv_e = sparse_effective_block_kv(cfg);
        char* wsb_base = static_cast<char*>(dws.data());
        size_t boff = (size_t)H * NQ * D * 4 + (size_t)H * NK * D * 4 +
                      (size_t)H * NQ * NK * 2 + (size_t)H * D * 4 +
                      (size_t)H * NQ * cfg.topk_cap * 2 + (size_t)H * NQ * 4;
        size_t rb_off = (boff + 255) & ~size_t(255);
        const size_t kv_copy = (size_t)H * S * D * 2;
        std::vector<uint16_t> perm((size_t)H * NK), orig((size_t)H * NK);
        std::vector<float> means((size_t)H * NK * D);
        std::vector<__hip_bfloat16> kp(kv_copy / 2), vp(kv_copy / 2);
        d2h(q, kp, reinterpret_cast<const __hip_bfloat16*>(wsb_base + rb_off));
        d2h(q, vp, reinterpret_cast<const __hip_bfloat16*>(wsb_base + rb_off + kv_copy));
        d2h(q, means, reinterpret_cast<const float*>(wsb_base + rb_off + 2 * kv_copy));
        d2h(q, perm, reinterpret_cast<const uint16_t*>(wsb_base + rb_off + 2 * kv_copy + (size_t)H * NK * D * 4));
        d2h(q, orig, reinterpret_cast<const uint16_t*>(wsb_base + rb_off + 2 * kv_copy + (size_t)H * NK * D * 4 + (size_t)H * NK * 2));
        std::printf("RB_DUMP rb_off=%zu kv_copy=%zu perm:", rb_off, kv_copy);
        for (auto p : perm) std::printf(" %u", p);
        std::printf(" orig:");
        for (auto p : orig) std::printf(" %u", p);
        std::printf("\nRB_DUMP kprime head t0..t1:");
        for (int t = 0; t < 8; ++t) std::printf(" %.4f", fb(kp[t]));
        std::printf("\nRB_DUMP korig   t0..t1:");
        for (int t = 0; t < 8; ++t) std::printf(" %.4f", fb(kb[t]));
        std::printf("\nRB_DUMP kprime t64..71:");
        for (int t = 64; t < 72 && t < S; ++t) std::printf(" %.4f", fb(kp[t]));
        std::printf("\nRB_DUMP korig  t64..71:");
        for (int t = 64; t < 72 && t < S; ++t) std::printf(" %.4f", fb(kb[t]));
        std::printf("\nRB_DUMP means[0..3]: %.5f %.5f %.5f %.5f\n", means[0], means[1], means[2], means[3]);
        return 0;
    }

    // warm-up (JIT / scheduling): one full layer, timed separately
    auto t0 = std::chrono::steady_clock::now();
    if (mode == "prep") {
        launch_prep(); q.wait();
    } else {
        launch_prep(); q.wait();
        launch_fused(); q.wait();
    }
    const double warm_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("warmup_ms=%.3f (first launch incl. JIT)\n", warm_ms);

    // timed iterations: prep and fused separately (host wall around q.wait())
    std::vector<double> prep_ms, fused_ms, total_ms;
    for (int i = 0; i < iter; ++i) {
        q.wait();
        auto a = std::chrono::steady_clock::now();
        sycl::event ep = launch_prep();
        q.wait();
        auto b = std::chrono::steady_clock::now();
        double pm = std::chrono::duration<double, std::milli>(b - a).count();
        prep_ms.push_back(pm);
        if (mode == "prep") { total_ms.push_back(pm); continue; }
        auto c = std::chrono::steady_clock::now();
        sycl::event ef = launch_fused();
        q.wait();
        auto d = std::chrono::steady_clock::now();
        double fm = std::chrono::duration<double, std::milli>(d - c).count();
        fused_ms.push_back(fm);
        total_ms.push_back(pm + fm);
    }
    auto stats = [](std::vector<double>& v, double& mn, double& med, double& mean) {
        std::sort(v.begin(), v.end());
        mn = v.empty() ? 0 : v.front();
        med = v.empty() ? 0 : v[v.size() / 2];
        mean = 0; for (double x : v) mean += x; if (!v.empty()) mean /= v.size();
    };
    double pmn = 0, pmed = 0, pmean = 0, fmn = 0, fmed = 0, fmean = 0, tmn = 0, tmed = 0, tmean = 0;
    stats(prep_ms, pmn, pmed, pmean);
    stats(fused_ms, fmn, fmed, fmean);
    stats(total_ms, tmn, tmed, tmean);
    std::printf("TIMING prep_ms min=%.3f med=%.3f mean=%.3f | fused_ms min=%.3f med=%.3f mean=%.3f | total_ms min=%.3f med=%.3f mean=%.3f n=%zu\n",
                pmn, pmed, pmean, fmn, fmed, fmean, tmn, tmed, tmean, total_ms.size());

    // ---- Phase 27: SparseAttnStats counters (workspace tail, 256 B) ----
    // Device USM workspace: a plain host memcpy of the tail would be the
    // host-accessible route; use sparse_read_stats (SYCL memcpy) so the
    // reader path is the one being validated too.
    if (mode != "prep") {
        SparseAttnStats st{};
        const bool ok = sparse_read_stats(q, dws.data(), wsb, &st);
        std::printf("stats ok=%d magic=0x%08x xmx_blocks=%u scalar_blocks=%u slots_done=%u tail_blocks=%u kv_staged=%u prep_mode=%u\n",
                    (int)ok, st.magic, st.xmx_blocks, st.scalar_blocks, st.slots_done,
                    st.tail_blocks, st.kv_staged, st.prep_mode);
        std::printf("stats2 kv_mode_used=%u sel_mode_used=%u grouping_used=%u slots_per_wg_used=%u kv_fresh_stages=%u kv_reuse_blocks=%u block_iters=%u\n",
                    st.kv_mode_used, st.sel_mode_used, st.grouping_used,
                    st.slots_per_wg_used, st.kv_fresh_stages, st.kv_reuse_blocks,
                    st.block_iters);
        // phase 35: perf3 counters + port extensions
        const double ovl = st.overlap_samples ? (double)st.overlap_sum_pm / st.overlap_samples : 0.0;
        const double spn = st.overlap_samples ? (double)st.span_sum_pm / st.overlap_samples : 0.0;
        const double ospan = st.overlap_samples && st.reblock_on
                                 ? (double)st.span_orig_sum_pm / st.overlap_samples
                                 : 0.0;
        std::printf("stats3 block_kv_used=%u reblock_on=%u overlap_pm=%u samples=%u (overlap=%.2f%%) span_pm=%u (avg=%.1f%% of NK) span_orig_pm=%u (avg=%.1f%%) selected_tokens=%u tail_tokens=%u\n",
                    st.block_kv_used, st.reblock_on, st.overlap_sum_pm, st.overlap_samples,
                    100.0 * ovl / 1000.0, st.span_sum_pm, 100.0 * spn / 1000.0,
                    st.span_orig_sum_pm, 100.0 * ospan / 1000.0,
                    st.selected_tokens, st.tail_tokens);
        // phase 35 gate: xmx+scalar == selected tokens (ragged edge blocks are
        // scalar); for block 64 this equals slots_done*topk_eff*64.
        std::printf("stats_expect35 xmx+scalar=%llu selected_tokens=%u block_iters=%u (single-slot: ==xmx+scalar)\n",
                    (unsigned long long)st.xmx_blocks + st.scalar_blocks,
                    st.selected_tokens, st.block_iters);
        // Sanity expectations printed for the gate (not enforced here).
        std::printf("stats_expect xmx+scalar=%llu vs slots*topk_eff=%lld; slots_done=%u vs H*NQ=%lld\n",
                    (unsigned long long)st.xmx_blocks + st.scalar_blocks,
                    (long long)st.slots_done * topk_eff, st.slots_done,
                    (long long)H * NQ);
    } else {
        SparseAttnStats st{};
        const bool ok = sparse_read_stats(q, dws.data(), wsb, &st);
        std::printf("stats(prep-only) ok=%d magic=0x%08x prep_mode=%u\n", (int)ok, st.magic, st.prep_mode);
    }

    // exact_cnt distribution (fused runs write it via thread 0 of each slot)
    if (mode != "prep") {
        size_t off = 0;
        off += (size_t)H * NQ * D * sizeof(float);
        off += (size_t)H * NK * D * sizeof(float);
        off += (size_t)H * NQ * NK * sizeof(__hip_bfloat16);
        off += (size_t)H * D * sizeof(float);
        if (cfg.reweight_tail) off += (size_t)H * D * sizeof(float);
        off += (size_t)H * NQ * cfg.topk_cap * sizeof(uint16_t);
        std::vector<int32_t> tmp((size_t)H * NQ);
        d2h(q, tmp, reinterpret_cast<const int32_t*>(dws.data() + off));
        int64_t sum = 0; int32_t mn = 1 << 30, mx = 0; int64_t nz = 0;
        for (int32_t c : tmp) { sum += c; mn = std::min(mn, c); mx = std::max(mx, c); if (c > 0) ++nz; }
        std::printf("exact_cnt n=%zu sum=%lld min=%d max=%d nonzero=%lld arg_topk_eff=%d\n",
                    tmp.size(), (long long)sum, mn, mx, (long long)nz, topk_eff);

        // ---- Phase 30 gate: exact_idx set check + forced-list membership ----
        // Compare the kernel-published exact_idx sets against the host
        // select_topk_blocks mirror computed from the workspace proxy
        // (pure host logic from the header). EXACT_SET_CHECK=1 (small shapes
        // only: the proxy slice is H*NQ*NK bf16 and is copied back to host).
        const char* es = std::getenv("EXACT_SET_CHECK");
        if (es && std::atoi(es) != 0 && reblock_req != 0) {
            std::printf("GATE exact_set_check skipped (reblock on: proxy is in permuted space; diag test uses orig_of LUT)\n");
        } else if (es && std::atoi(es) != 0) {
            // exact_idx starts right before the exact_cnt slice
            const size_t off_idx = off - (size_t)H * NQ * cfg.topk_cap * sizeof(uint16_t);
            std::vector<uint16_t> eidx((size_t)H * NQ * cfg.topk_cap);
            d2h(q, eidx, reinterpret_cast<const uint16_t*>(dws.data() + off_idx));
            const size_t proxy_off = (size_t)H * NQ * D * sizeof(float) +
                                     (size_t)H * NK * D * sizeof(float);
            std::vector<__hip_bfloat16> prox((size_t)H * NQ * NK);
            d2h(q, prox, reinterpret_cast<const __hip_bfloat16*>(dws.data() + proxy_off));
            int64_t sets_ok = 0, sets_bad = 0;
            int64_t forced_missing = 0, forced_total = 0;
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t qb = 0; qb < NQ; ++qb) {
                    const size_t slot = (size_t)h * NQ + qb;
                    const int32_t ccnt = tmp[slot];
                    // forced prefix: sink [sink_kv0, sink_kv1) + diag
                    // [qb-1, qb+1], enumerated ascending in kb and capped at
                    // topk (the host mirror select_topk_blocks and
                    // coop_select_blocks both stop at topk).
                    std::vector<int> forced;
                    for (int32_t kb = 0; kb < NK && (int)forced.size() < topk_eff; ++kb) {
                        const bool is_sink = (kb >= cfg.sink_kv0) && (kb < cfg.sink_kv1);
                        const bool is_diag = cfg.diagonal && (kb >= qb - 1) && (kb <= qb + 1);
                        if (is_sink || is_diag) forced.push_back(kb);
                    }
                    for (int kb : forced) {
                        ++forced_total;
                        bool found = false;
                        for (int32_t i = 0; i < ccnt && i < cfg.topk_cap; ++i) {
                            if ((int)eidx[slot * cfg.topk_cap + i] == kb) { found = true; break; }
                        }
                        if (!found) ++forced_missing;
                    }
                    // host mirror (sorted vector compare, order-insensitive)
                    std::vector<uint16_t> hidx(cfg.topk_cap), hval(0);
                    std::vector<float> hsel(cfg.topk_cap);
                    std::vector<uint16_t> eix(cfg.topk_cap);
                    int32_t hcnt = select_topk_blocks(
                        &prox[slot * NK], NK, cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                        cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal, qb,
                        hidx.data(), hsel.data(), nullptr, nullptr);
                    std::vector<int> kv, he;
                    for (int32_t i = 0; i < ccnt && i < cfg.topk_cap; ++i) kv.push_back(eidx[slot * cfg.topk_cap + i]);
                    for (int32_t i = 0; i < hcnt && i < cfg.topk_cap; ++i) he.push_back(hidx[i]);
                    std::sort(kv.begin(), kv.end());
                    std::sort(he.begin(), he.end());
                    if (kv == he) ++sets_ok; else ++sets_bad;
                }
            }
            std::printf("GATE exact_set_check: ok=%lld bad=%lld forced_missing=%lld/%lld\n",
                        (long long)sets_ok, (long long)sets_bad, (long long)forced_missing, (long long)forced_total);
        }
    }

    // finite check on the whole output (host scan after D2H)
    std::vector<__hip_bfloat16> got((size_t)S * H * D);
    d2h(q, got, dout.data());
    size_t nonfinite = 0, zeros = 0, nonzero = 0;
    double g2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = fb(got[i]);
        if (!std::isfinite(g)) ++nonfinite;
        else if (g == 0.0f) ++zeros; else ++nonzero;
        g2 += (double)g * g;
    }
    std::printf("finite=%s nonfinite=%zu zero=%zu nonzero=%zu rms=%.4e\n",
                nonfinite == 0 ? "yes" : "NO", nonfinite, zeros, nonzero,
                got.empty() ? 0.0 : std::sqrt(g2 / got.size()));

    if (mode != "prep" && ref_rows > 0) {
        const int32_t R = std::min(ref_rows, S);
        std::vector<__hip_bfloat16> ref;
        auto ra = std::chrono::steady_clock::now();
        ref_dense_window(qb, kb, vb, ref, R, S, H, D, scale);
        double rms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ra).count();
        double num = 0.0, den = 0.0, mabs = 0.0; size_t n = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float r = fb(ref[i]);
            const size_t ri = i / D; const int32_t d = (int32_t)(i % D);
            const int32_t r_row = (int32_t)(ri / H); const int32_t h = (int32_t)(ri % H);
            const float g = fb(got[(size_t(r_row) * H + h) * D + d]);
            if (!std::isfinite(g)) continue;
            const double e = (double)g - (double)r;
            num += e * e; den += (double)r * (double)r; mabs = std::max(mabs, std::fabs(e)); ++n;
        }
        const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        std::printf("REF rows=%d relL2=%.4e maxabs=%.4e n=%zu ref_ms=%.1f\n", R, relL2, mabs, n, rms);
    }

    std::printf("RESULT mode=%s S=%d H=%d D=%d topk=%.3f kv=%d sel=%d grp=%d spw=%d bkv_req=%d bkv_eff=%d reblock=%d total_ms(med)=%.3f prep_ms(med)=%.3f fused_ms(med)=%.3f finite=%s\n",
                mode.c_str(), S, H, D, topk, kv_mode, sel_mode, slot_grouping,
                slots_per_wg, block_kv_req, bkv_eff, reblock_req,
                tmed, pmed, fmed, nonfinite == 0 ? "yes" : "NO");
    return nonfinite == 0 ? 0 : 1;
}
