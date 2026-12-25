// bench_sparse_p27.cpp — Phase 27 benchmark driver for NIMNIM's perf1
// xpu-sparse-attn (cooperative top-k + K/V SLM staging on the B70 128 KiB
// local_mem_size, two-kernel prep, SparseAttnStats counters).
//
// ONE shape per process, ONE in-order queue, device USM + pinned host staging,
// synthetic data only (no owner weights / no gold).  The scalar binary is
// built with -DXPU_SPARSE_FORCE_SCALAR (the production gate is overridden in
// launch_attn_sparse_xpu; see the p27 patch).
//
// Usage: bench_sparse_p27 <xmx|scalar|prep> <S> <H> <D> <topk> [iter]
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
        std::printf("usage: bench_sparse_p27 <xmx|scalar|prep> <S> <H> <D> <topk> [iter]\n");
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
    cfg.block_kv = 64;
    cfg.D = D;
    cfg.topk_ratio = topk;
    cfg.topk_min = 4;
    cfg.topk_cap = 64;
    cfg.sink_kv0 = 0;
    cfg.sink_kv1 = 4;
    cfg.diagonal = true;
    cfg.reweight_tail = false;
    cfg.force_dense_fallback = false;

    const int32_t NQ = (S + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S + cfg.block_kv - 1) / cfg.block_kv;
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

    std::printf("RESULT mode=%s S=%d H=%d D=%d topk=%.3f total_ms(med)=%.3f prep_ms(med)=%.3f fused_ms(med)=%.3f finite=%s\n",
                mode.c_str(), S, H, D, topk, tmed, pmed, fmed, nonfinite == 0 ? "yes" : "NO");
    return nonfinite == 0 ? 0 : 1;
}
