// smoke_sparse_attn.cpp — Phase 24 gated GPU smoke for xpu-sparse-attn.
//
// ONE small shape per process (argv[1] = mode), ONE in-order queue, USM device
// allocations, pinned host staging through queue::memcpy.  Synthetic data only
// (no owner weights / no gold).
//
// Modes:
//   prep          — launch_sparse_prep_xpu only (block means + proxy; no SLM)
//   scalar        — launch_attn_sparse_xpu with use_xmx forced off (compile-time
//                   override via sparse_xmx_available wrapper: the scalar path
//                   in the same fused kernel, SLM 64 KiB still allocated)
//   xmx           — launch_attn_sparse_xpu with the normal sparse_xmx_available
//                   gate (XMX joint_matrix path if the device reports SLM)
//   dense         — host dense attention reference (no GPU) for the compare
//
// Shape: S_q = S_kv = 128 (NQ = NK = 2 blocks of 64), H = 1, D = 128,
// topk_ratio = 1.0 (all blocks exact => deterministic full attention; no
// tail), attn_scale = 1/sqrt(D).
//
// Prints: RESULT mode=<m> relL2=<..> maxabs=<..> finite=<yes|NO> PASS|FAIL ms
// Usage: smoke_sparse_attn <prep|scalar|xmx> [S H D topk]
#include <sycl/sycl.hpp>

#include "attn_sparse_xpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace sycl;
using namespace xpu_sparse_attn;

static int g_fail = 0;

// Deterministic synthetic f32 data.
static std::vector<float> synth_f32(size_t n, uint32_t seed, float amp = 0.5f) {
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
    }
    ~DevBuf() { if (p) free(p, *q); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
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

// Dense bf16 attention reference (softmax over all S_kv for each row), f32
// accumulation, bf16 RNE output. Layout [S,H,D].
static void ref_dense_attention(const std::vector<__hip_bfloat16>& qb,
                                const std::vector<__hip_bfloat16>& kb,
                                const std::vector<__hip_bfloat16>& vb,
                                std::vector<__hip_bfloat16>& out,
                                int32_t S, int32_t H, int32_t D, float scale) {
    out.assign(static_cast<size_t>(S) * H * D, __hip_bfloat16(0));
    std::vector<float> s(S);
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t r = 0; r < S; ++r) {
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
    if (argc < 2) {
        std::printf("usage: smoke_sparse_attn <prep|scalar|xmx> [S H D topk] [iter]\n");
        return 2;
    }
    const std::string mode = argv[1];
    int32_t S = 128, H = 1, D = 128;
    float topk = 1.0f;
    if (argc > 4) { S = std::atoi(argv[2]); H = std::atoi(argv[3]); D = std::atoi(argv[4]); }
    if (argc > 5) topk = std::atof(argv[5]);

    // Phase 24: XPU_SPARSE_CPU=1 selects the CPU SYCL device for a
    // no-GPU dry run of the same kernel logic (scalar path only).
    const bool cpu = std::getenv("XPU_SPARSE_CPU") != nullptr;
    queue q = cpu ? queue{cpu_selector_v, property::queue::in_order{}}
                  : queue{property::queue::in_order{}};
    std::printf("device=%s mode=%s S=%d H=%d D=%d topk=%.3f\n",
                q.get_device().get_info<info::device::name>().c_str(), mode.c_str(),
                S, H, D, topk);
    std::printf("device local_mem_size=%zu max_wg=%zu\n",
                q.get_device().get_info<info::device::local_mem_size>(),
                q.get_device().get_info<info::device::max_work_group_size>());

    SparseAttnConfig cfg;
    cfg.block_q = 64;
    cfg.block_kv = 64;
    cfg.D = D;
    cfg.topk_ratio = topk;
    cfg.topk_min = 0;   // let topk_ratio decide
    cfg.topk_cap = 64;
    cfg.sink_kv0 = 0;
    cfg.sink_kv1 = 0;   // no forced sink
    cfg.diagonal = false;
    cfg.reweight_tail = false;
    cfg.force_dense_fallback = false;

    const int32_t NQ = (S + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S + cfg.block_kv - 1) / cfg.block_kv;
    const size_t wsb = sparse_workspace_bytes(S, S, H, cfg);
    std::printf("NQ=%d NK=%d workspace_bytes=%zu xmx_available=%d\n", NQ, NK, wsb,
                (int)sparse_xmx_available(q));

    auto qf = synth_f32((size_t)S * H * D, 7);
    auto kf = synth_f32((size_t)S * H * D, 8);
    auto vf = synth_f32((size_t)S * H * D, 9);
    auto qb = to_bf16(qf), kb = to_bf16(kf), vb = to_bf16(vf);

    DevBuf<__hip_bfloat16> dq(q, qb.size()), dk(q, kb.size()), dv(q, vb.size());
    DevBuf<__hip_bfloat16> dout(q, (size_t)S * H * D);
    DevBuf<char> dws(q, wsb ? wsb : 256);
    h2d(q, dq.data(), qb);
    h2d(q, dk.data(), kb);
    h2d(q, dv.data(), vb);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto t0 = std::chrono::steady_clock::now();
    if (mode == "prep") {
        auto ev = launch_sparse_prep_xpu(q, dq.data(), (int64_t)H * D, dk.data(), (int64_t)H * D,
                                         dv.data(), (int64_t)H * D, dws.data(), wsb, S, S, H, cfg);
        q.wait();
    } else if (mode == "scalar" || mode == "xmx") {
        // The scalar/xmx choice is compile-time in this driver: the scalar
        // binary is built with -DXPU_SPARSE_FORCE_SCALAR which makes the
        // driver wrap sparse_xmx_available to return false (the fused kernel
        // then takes the in-kernel scalar sub-group path).  The xmx binary
        // uses the production gate (true when device SLM >= 64 KiB).
        // prep first (block means + proxy) -- the fused kernel reads those
        // from the workspace; skipping it leaves the workspace uninitialized.
        launch_sparse_prep_xpu(q, dq.data(), (int64_t)H * D, dk.data(), (int64_t)H * D,
                               dv.data(), (int64_t)H * D, dws.data(), wsb, S, S, H, cfg);
        auto ev = launch_attn_sparse_xpu(q, dq.data(), (int64_t)H * D, dk.data(), dv.data(),
                                         (int64_t)H * D, dout.data(), S, S, H, scale, cfg,
                                         dws.data(), wsb, nullptr);
        q.wait();
    } else {
        std::printf("unknown mode %s\n", mode.c_str());
        return 2;
    }
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();

    if (mode == "prep") {
        // dump the workspace: q_blk_mean [H,NQ,D] f32, k_blk_mean [H,NK,D]
        // f32, proxy [H,NQ,NK] bf16, v_scale [H,D] f32
        std::vector<float> ws(wsb / sizeof(float));
        d2h(q, ws, reinterpret_cast<const float*>(dws.data()));
        std::printf("DIAG ws q_blk_mean[0..4]=");
        for (int i = 0; i < 4; ++i) std::printf(" %.5f", ws[i]);
        std::printf("\n");
        const size_t proxy_off = (size_t)H * NQ * D + (size_t)H * NK * D;
        const uint16_t* proxy = reinterpret_cast<const uint16_t*>(dws.data() + proxy_off * 4);
        std::vector<uint16_t> ph((size_t)H * NQ * NK);
        d2h(q, ph, proxy);
        std::printf("DIAG proxy bits:");
        for (size_t i = 0; i < ph.size() && i < 8; ++i)
            std::printf(" %.4f", bf16_bits_to_f32(ph[i] ? ordered_fp16_decode(ph[i]) : 0));
        std::printf("\n");
        std::printf("RESULT mode=prep ms=%.3f (no output to compare)\n", ms);
        return 0;
    }

    std::vector<__hip_bfloat16> got((size_t)S * H * D);
    d2h(q, got, dout.data());
    std::vector<__hip_bfloat16> ref;
    ref_dense_attention(qb, kb, vb, ref, S, H, D, scale);
    double num = 0.0, den = 0.0, maxabs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = fb(got[i]);
        const float r = fb(ref[i]);
        if (!std::isfinite(g)) { finite = false; continue; }
        const double e = (double)g - (double)r;
        num += e * e; den += (double)r * (double)r;
        if (std::fabs(e) > maxabs) maxabs = std::fabs(e);
    }
    const double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    // diagnostics: got/ref amplitude (zeros vs nonzero) and first values
    {
        double g2 = 0.0, r2 = 0.0; size_t gnz = 0, rnz = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const float g = fb(got[i]), r = fb(ref[i]);
            g2 += (double)g * g; r2 += (double)r * r;
            if (g != 0.0f) ++gnz;
            if (r != 0.0f) ++rnz;
        }
        std::printf("DIAG got_rms=%.4e ref_rms=%.4e got_nonzero=%zu/%zu ref_nonzero=%zu/%zu\n",
                    std::sqrt(g2 / got.size()), std::sqrt(r2 / got.size()), gnz, got.size(),
                    rnz, ref.size());
        for (size_t i = 0; i < 4; ++i)
            std::printf("DIAG got[%zu]=%.6f ref[%zu]=%.6f\n", i, fb(got[i]), i, fb(ref[i]));
    }
    const bool pass = finite && relL2 <= 5e-2;
    std::printf("RESULT mode=%s relL2=%.4e maxabs=%.4e finite=%s %s %.3f ms\n",
                mode.c_str(), relL2, maxabs, finite ? "yes" : "NO",
                pass ? "PASS" : "FAIL", ms);
    if (!pass) ++g_fail;
    return g_fail ? 1 : 0;
}
