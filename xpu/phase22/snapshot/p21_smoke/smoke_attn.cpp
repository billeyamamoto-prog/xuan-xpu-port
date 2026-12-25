// smoke_attn.cpp — phase 21 GPU smoke: xpu-bf16-attn scalar kernel
// (bf16_flash_kernel_scalar via launch_attn_bf16_flash_xpu) vs the f32 host
// reference bf16_flash_reference_f32.  Synthetic bf16 data only; small shapes.
//
// Tiered driver (phase-21 stop rules):
//   tier 1 : S=16 H=1 D=16 non-causal + causal            (tiny)
//   tier 2 : S=32 H=1 D=32 non-causal + causal
//   tier 3 : S=64 H=1 D=64 non-causal
//   tier 4 : S=64 H=2 D=64 non-causal  (phase-20 crash shape, now no-SLM)
//   tier 5 : S=256 H=2 D=64 non-causal (max one or two cases)
//   --tier N        run tiers 1..N
//   --only Ti       run one tier (e.g. --only 4)
//   --plan          CPU-only: print the launch plan for every tier, no device
// Each run: one process, one queue, one handle; cooperative launch +
// wait_and_throw so a failing kernel surfaces as a SYCL exception rather than
// a segfault at exit.
#include "smoke_common.hpp"
#include "xpu_bf16_attn.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>

using namespace p21;
using xpu_bf16_attn::Bf16AttnConfig;
using xpu_bf16_attn::LaunchPlan;

namespace {

int g_pass = 0, g_fail = 0;

struct Case {
    int tier;
    int S, H, D;
    bool causal;
    const char* tag;
};

// Tier table (small shapes only; no owner weights, no large shapes).
static const Case kCases[] = {
    {1, 16, 1, 16, false, "tiny"},
    {1, 16, 1, 16, true, "tiny"},
    {2, 32, 1, 32, false, "small"},
    {2, 32, 1, 32, true, "small"},
    {3, 64, 1, 64, false, "small"},
    {4, 64, 2, 64, false, "p20-crash-shape"},
    {5, 256, 2, 64, false, "phase21-max"},
    {6, 32, 1, 128, false, "d128"},
    {6, 64, 2, 128, true, "d128-causal"},
    {7, 128, 2, 128, false, "d128-s128"},
};

void report(const char* op, const char* shape, double relL2, double maxabs, bool finite,
            bool pass, double ms) {
    std::printf("%-22s %-30s relL2=%.3e maxabs=%.3e finite=%s %s %.3f ms\n", op, shape,
                relL2, maxabs, finite ? "yes" : "NO", pass ? "PASS" : "FAIL", ms);
    std::fflush(stdout);
    if (pass) ++g_pass; else ++g_fail;
}

int plan_only() {
    std::printf("CPU-only launch plan audit (no device touch)\n");
    for (const auto& c : kCases) {
        LaunchPlan p;
        std::string err;
        const bool ok = xpu_bf16_attn::bf16_flash_launch_plan(c.S, c.H, c.D, c.causal,
                                                              false, 0.0f, &p, &err);
        std::printf("tier=%d S=%d H=%d D=%d causal=%d -> %s lws=%d rows=%d gws=%lld "
                    "work_items=%lld slm_bytes=%lld%s%s\n",
                    c.tier, c.S, c.H, c.D, (int)c.causal, ok ? "OK" : "REJECT", p.lws, p.rows,
                    (long long)p.gws, (long long)p.work_items, (long long)p.slm_bytes,
                    ok ? "" : " err=", ok ? "" : err.c_str());
        // extra CPU sanity: gws <= 98304, lws divides gws, rows*D*H fits int64
        if (p.work_items > 98304 || p.work_items <= 0) return 1;
        if (p.lws <= 0 || p.lws > 1024 || (p.work_items % p.lws) != 0) return 1;
        if (p.rows != (int64_t)c.S * c.H) return 1;
    }
    // A shape that must be rejected on the host (cap): S=4096,H=8,D=64 -> 32768 rows * 64
    // = 2,097,152 > 98,304, and even lws=8 -> 262,144 > cap.
    {
        LaunchPlan p;
        std::string err;
        const bool ok = xpu_bf16_attn::bf16_flash_launch_plan(4096, 8, 64, false, false, 0.0f,
                                                              &p, &err);
        std::printf("cap-probe S=4096 H=8 D=64 -> %s (%s)\n", ok ? "OK" : "REJECT",
                    ok ? "" : err.c_str());
        if (ok) return 1;
    }
    // D > 128 must be rejected
    {
        LaunchPlan p;
        std::string err;
        const bool ok = xpu_bf16_attn::bf16_flash_launch_plan(8, 1, 256, false, false, 0.0f,
                                                              &p, &err);
        std::printf("d-probe S=8 H=1 D=256 -> %s (%s)\n", ok ? "OK" : "REJECT",
                    ok ? "" : err.c_str());
        if (ok) return 1;
    }
    std::printf("plan audit: OK\n");
    return 0;
}

// Run one case: build synthetic bf16 q/k/v, device pointers, launch, wait,
// copy back, compare with the host f32 reference.  Returns true on PASS.
void run_case(sycl::queue& q, const Case& c) {
    const int S = c.S, H = c.H, D = c.D;
    const size_t n = static_cast<size_t>(S) * H * D;
    const int64_t row_stride = static_cast<int64_t>(H) * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    LaunchPlan plan;
    std::string perr;
    if (!xpu_bf16_attn::bf16_flash_launch_plan(S, H, D, c.causal, false, scale, &plan, &perr)) {
        char shape[80];
        std::snprintf(shape, sizeof(shape), "S=%d H=%d D=%d causal=%d", S, H, D, c.causal ? 1 : 0);
        report("bf16_flash_attn", shape, 0, 0, false, false, 0);
        std::printf("  plan rejected: %s\n", perr.c_str());
        return;
    }
    std::printf("plan: S=%d H=%d D=%d causal=%d lws=%d rows=%d gws=%lld slm_bytes=%lld\n",
                S, H, D, (int)c.causal, plan.lws, plan.rows, (long long)plan.gws,
                (long long)plan.slm_bytes);

    // synthetic inputs (identical seeds to the phase-20 smoke: same data)
    auto qf = synth_f32(n, 1001 + S, 1.0f);
    auto kf = synth_f32(n, 1011 + S, 1.0f);
    auto vf = synth_f32(n, 1021 + S, 1.0f);
    auto qb = to_bf16_bits(qf), kb = to_bf16_bits(kf), vb = to_bf16_bits(vf);

    // host reference (f32 out [S,H,D])
    std::vector<__hip_bfloat16> hq(n), hk(n), hv(n);
    for (size_t i = 0; i < n; ++i) {
        hq[i] = __hip_bfloat16(qb[i]);
        hk[i] = __hip_bfloat16(kb[i]);
        hv[i] = __hip_bfloat16(vb[i]);
    }
    std::vector<float> ref(n);
    xpu_bf16_attn::bf16_flash_reference_f32(hq.data(), hk.data(), hv.data(), ref.data(),
                                            S, H, D, scale, c.causal);

    // device buffers: separate malloc_device per tensor, filled through pinned staging
    auto* dq = static_cast<__hip_bfloat16*>(sycl::malloc_device(n * sizeof(__hip_bfloat16), q));
    auto* dk = static_cast<__hip_bfloat16*>(sycl::malloc_device(n * sizeof(__hip_bfloat16), q));
    auto* dv = static_cast<__hip_bfloat16*>(sycl::malloc_device(n * sizeof(__hip_bfloat16), q));
    auto* dout = static_cast<__hip_bfloat16*>(sycl::malloc_device(n * sizeof(__hip_bfloat16), q));
    if (!dq || !dk || !dv || !dout) {
        std::printf("  malloc_device failed\n");
        ++g_fail;
        return;
    }
    h2d(q, reinterpret_cast<uint16_t*>(dq), qb);
    h2d(q, reinterpret_cast<uint16_t*>(dk), kb);
    h2d(q, reinterpret_cast<uint16_t*>(dv), vb);

    Bf16AttnConfig cfg;
    cfg.D = D; cfg.block_q = 64; cfg.block_kv = 64; cfg.causal = c.causal;
    cfg.output_f16 = false; cfg.attn_scale = scale; cfg.use_xmx = false;

    double ms = -1.0;
    bool launched = false;
    try {
        Timer t;
        auto ev = xpu_bf16_attn::launch_attn_bf16_flash_xpu(q, dq, row_stride, dk, row_stride,
                                                            dv, row_stride, dout, row_stride,
                                                            S, H, D, scale, cfg);
        ev.wait_and_throw();   // cooperative wait: kernel errors surface as exceptions
        q.wait_and_throw();
        ms = t.ms();
        launched = true;
    } catch (const std::exception& e) {
        std::printf("  SYCL EXCEPTION: %s\n", e.what());
    }

    // copy back and compare (only when the launch completed; a failed
    // wait_and_throw may have left the device in an error state)
    std::vector<uint16_t> got(n, 0);
    if (launched) {
        try {
            d2h(q, got, reinterpret_cast<const uint16_t*>(dout));
        } catch (const std::exception& e) {
            std::printf("  d2h EXCEPTION: %s\n", e.what());
        }
    }
    sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(dout, q);

    double relL2 = 0, maxabs = 0; bool finite = true;
    {
        double num = 0, den = 0;
        for (size_t i = 0; i < n; ++i) {
            float g = bf16_bits_to_f32(got[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(ref[i]);
            num += e * e; den += double(ref[i]) * double(ref[i]);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    }
    char shape[80];
    std::snprintf(shape, sizeof(shape), "S=%d H=%d D=%d causal=%d", S, H, D, c.causal ? 1 : 0);
    // tolerance: bf16 output rounding ~ 4e-3 relative; expect relL2 ~ 0 (bit-exact math)
    const bool pass = launched && finite && relL2 < 1.5e-2;
    report("bf16_flash_attn", shape, relL2, maxabs, finite, pass, ms < 0 ? 0.0 : ms);
    if (!launched) {
        std::printf("  (launch failed on tier %d)\n", c.tier);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int max_tier = 0;
    int only_tier = 0;
    bool plan = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan") == 0) plan = true;
        else if (std::strcmp(argv[i], "--tier") == 0 && i + 1 < argc) max_tier = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only_tier = std::atoi(argv[++i]);
    }
    if (plan) return plan_only();

    try {
        sycl::queue q;
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::printf("max_work_group_size=%zu local_mem=%zu\n",
                    q.get_device().get_info<sycl::info::device::max_work_group_size>(),
                    q.get_device().get_info<sycl::info::device::local_mem_size>());
        std::fflush(stdout);
        if (only_tier > 0) {
            for (const auto& c : kCases)
                if (c.tier == only_tier) run_case(q, c);
        } else {
            for (const auto& c : kCases)
                if (c.tier <= max_tier) run_case(q, c);
        }
        std::printf("SUMMARY attn: %d PASS / %d FAIL\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
