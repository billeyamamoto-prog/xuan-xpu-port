// Phase-57 corrected small-scale device parity harness for the xpu-dit-perf-opt
// fused wrappers (B13 wiring check) — replaces the Phase-56 v1 harness whose
// host-reference call received the DEVICE-USM DitLayerWeights (host SIGSEGV ->
// xe bcs engine reset).
//
// Compiles with icpx -fsycl.  Designed to be built with `-fsanitize=address`
// (-O0) so any host dereference of a device-USM pointer faults deterministically
// (ASan) instead of depending on the device USM address.
//
//   fused KV  (device kernels) vs ref_kv_projection  (host reference)
//   fused MLP (device kernels) vs ref_mlp_swiglu     (host reference)
//
// PHASE-57 MINIMAL-HARNESS REDESIGN (review, 2026-12-25) — why:
//   The 240 s gated run used the ASan/-O0 preflight binary ON THE GPU:
//   DeviceSanitizer instruments every kernel global access (10-1000x
//   slowdown) and stdout was fully buffered, so harness.log held only the
//   DeviceSanitizer banner when the SIGKILL landed (in-flight kernels ->
//   xe ccs engine reset 2->3).  This revision:
//     A) REFUSES to run the device path under AddressSanitizer (fail-closed);
//        ASan is for --no-gpu host preflight only.
//     B) is KV-ONLY by default (--mlp opts in) — the fused-KV kernels are
//        O(R*qkv*hidden) ~1e8 MACs at R=1 and finish in <<1 s native; the
//        MLP device kernel is minutes-to-hours class and is measured only
//        after the per-row kernel-4 rewrite is in the tree.
//     C) prints UNBUFFERED per-stage START/END lines with explicit budgets
//        (setvbuf _IONBF) — the next run shows exactly where time goes.
//     D) exits GRACEFULLY: on over-budget stage or SIGINT it drains the
//        queue (q.wait()) BEFORE exiting — never die with kernels in flight
//        (the SIGKILL-with-in-flight-kernels is what caused the engine
//        reset).  External timeout must be INT-then-KILL (see runner).
//     E) uses a cheap deterministic LCG fill (the mt19937/uniform_int
//        per-element fill of 347 MB was ~80 s of the 240 s wall under
//        ASan/-O0).  Data changed, but fused and ref consume the SAME data,
//        so the parity semantics are unchanged.
//   Expected wall on B70 (native binary, R=1, kv-only): <= 5 s total.
//
// Pointer ownership contract (asserted before any wrapper call):
//   * everything passed to the *device* wrappers is a sycl::malloc_device
//     allocation (device USM), checked with sycl::get_pointer_type;
//   * everything passed to the *host* reference is host std::vector storage
//     (same check: must NOT be USM device);
//   * the host reference receives a SEPARATE host-side DitLayerWeights built
//     from host vectors (h_dlw); the device wrappers receive the device copy
//     (d_dlw).  No DitLayerWeights object is shared between the two.
//   * a registry of every device allocation is kept (dev_alloc_insert); the
//     --no-gpu CPU preflight uses it to assert that no host code path ever
//     receives such a pointer.
//
// Synthetic data (deterministic); real model dims (HIDDEN/INNER/FFN), small R.
// Single process, single queue, single handle.
//   --no-gpu : host-only preflight (no SYCL queue / no device): runs the real
//              xpu_dit_perf_opt::ref_* host references on host arrays.
//   --suite  : also run a few extra tiny cases (R=1, row_offset>0, row_offset
//              near Sp-R, mod_row=-1) and print timing for each.
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

using namespace xpu_dit_perf_opt;

// ---------------------------------------------------------------------------
// Deterministic conversion helpers
// ---------------------------------------------------------------------------
static inline float bf16_to_f32(__hip_bfloat16 v) { return static_cast<float>(v); }
static inline float f16_to_f32(__hip_half v) { return static_cast<float>(v); }

// ---------------------------------------------------------------------------
// Pointer ownership / residency registry (host only)
// ---------------------------------------------------------------------------
struct DeviceAlloc { const void* ptr; std::string name; };
static std::vector<DeviceAlloc> g_dev_allocs;
static bool g_has_queue = false;
static int g_fail = 0;
static sycl::queue* g_q = nullptr;  // single queue for the whole process (GPU mode only)

// ---------------------------------------------------------------------------
// Unbuffered progress + graceful-abort infrastructure (redesign C/D)
// ---------------------------------------------------------------------------
#if defined(__SANITIZE_ADDRESS__) || (defined(__has_feature) && __has_feature(address_sanitizer))
static const bool g_asan_build = true;
#else
static const bool g_asan_build = false;
#endif

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}
static const char* g_stage_name = "";
static double g_stage_t0 = 0.0, g_stage_budget = 0.0;
static bool g_over = false;
#define STAGE_BEGIN(name, budget_ms) \
    do { g_stage_name = (name); g_stage_t0 = now_ms(); g_stage_budget = (budget_ms); g_over = false; \
         std::printf("[STAGE] %s BEGIN (budget %.0f ms)\n", g_stage_name, g_stage_budget); } while (0)
#define STAGE_END() \
    do { double el_ = now_ms() - g_stage_t0; \
         std::printf("[STAGE] %s END %.1f ms%s\n", g_stage_name, el_, \
                     el_ > g_stage_budget ? "  *** OVER BUDGET ***" : ""); \
         if (el_ > g_stage_budget) g_over = true; } while (0)

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }
static void graceful_exit_drain(int code) {
    if (g_q) {
        std::printf("[ABORT] draining queue before exit (never die with kernels in flight)\n");
        std::fflush(stdout);
        g_q->wait();
    }
    std::printf("[ABORT] exit code=%d\n", code);
    std::fflush(stdout);
    std::exit(code);
}
static void stop_or_over_check() {
    if (g_stop) graceful_exit_drain(130);
    if (g_over) graceful_exit_drain(5);
}

// ---------------------------------------------------------------------------
// Cheap deterministic fill (redesign E): replaces per-element
// uniform_int_distribution (the ASan/-O0 fill of ~347 MB was ~80 s).
// Fused and reference consume the SAME data -> parity semantics unchanged.
// ---------------------------------------------------------------------------
static uint64_t g_lcg = 0x9E3779B97F4A7C15ull;
static inline uint32_t lcg_next() {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_lcg >> 33);
}
static inline float lcg_uniform(float lo, float hi) {
    return lo + (hi - lo) * ((float)(lcg_next() >> 8) / 16777216.0f);
}


static void dev_alloc_insert(const void* p, const char* name) { g_dev_allocs.push_back({p, name}); }

static bool is_dev_ptr(const void* p) {
    if (!p || !g_q) return false;
    // oneAPI 2026.2: sycl::get_pointer_type(const void*, const context&) -> sycl::usm::alloc
    // (host = 0, device = 1, shared = 2, unknown = 3).
    return sycl::get_pointer_type(p, g_q->get_context()) == sycl::usm::alloc::device;
}
// would the host reference blow up (or be wrong) if it received this pointer?
static bool host_ref_bad_ptr(const void* p) {
    if (!p) return false;  // null is "missing" -> ref fails closed with an error string
    if (g_has_queue) return is_dev_ptr(p);             // device USM -> host deref faults
    for (const auto& a : g_dev_allocs) if (a.ptr == p) return true;  // recorded device alloc
    return false;
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------
struct Stats { double relL2 = 0, maxAbs = 0, cos = 0; bool finite = true; size_t n = 0; };
static Stats compare(const std::vector<float>& a, const std::vector<float>& b) {
    Stats s; double num = 0, den = 0, dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) s.finite = false;
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
        s.maxAbs = std::max(s.maxAbs, std::fabs(d));
        dot += (double)a[i] * (double)b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
    }
    s.n = a.size(); s.relL2 = den > 0 ? std::sqrt(num / den) : 0.0;
    s.cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
    return s;
}
static int check_gate(const char* name, const Stats& s, double gate) {
    const bool pass = s.finite && s.relL2 <= gate;
    std::printf("%-16s relL2=%.6e maxabs=%.6e cos=%.8f finite=%d n=%zu gate=%s\n",
                name, s.relL2, s.maxAbs, s.cos, (int)s.finite, s.n, pass ? "PASS" : "FAIL");
    if (!pass) ++g_fail;
    return pass ? 0 : 1;
}
static std::vector<float> f32_of_half(const std::vector<__hip_half>& v) { std::vector<float> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = f16_to_f32(v[i]); return o; }
static std::vector<float> f32_of_bf16(const std::vector<__hip_bfloat16>& v) { std::vector<float> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]); return o; }

// ---------------------------------------------------------------------------
// Case runner.  Returns 0 = ran (parity gate may still have FAILed -> g_fail),
// 3 = wrapper/ref error, 4 = pointer-audit failure, 2 = alloc failure.
// ---------------------------------------------------------------------------
struct CaseCfg {
    int32_t R = 1, S = 8, Sp = 64, row_offset = 0;
    bool no_gpu = false, run_mlp = false;  // KV-only by default (redesign B)
    int32_t neg_mod_row = -1;
    bool dump_stages = false;  // PHASE62: per-segment stage summary (nonzero/max/norm)
};

static int run_case(const CaseCfg& cc) {
    const int32_t h = kHidden, inner = kInner, ffn = kFfn, qkv = 3 * inner;
    const int32_t R = cc.R, S = cc.S, Sp = cc.Sp, row_offset = cc.row_offset;
    const float vscale = 0.125f;
    std::printf("\n===== case R=%d S=%d Sp=%d row_offset=%d (hidden=%d inner=%d ffn=%d) =====\n",
                R, S, Sp, row_offset, h, inner, ffn);
    if (R < 1 || S < 1 || Sp < S || row_offset < 0 || row_offset + R > Sp) {
        std::printf("bad case dims\n"); return 3;
    }

    // ---- host synthetic data (host-owned vectors; ref + H2D source) ----
    // Cheap deterministic LCG fill (redesign E; mt19937/uniform_int removed).
    auto fill_bf16 = [&](std::vector<__hip_bfloat16>& v, size_t n, float lo, float hi) {
        v.resize(n); for (size_t i = 0; i < n; ++i) v[i] = (__hip_bfloat16)lcg_uniform(lo, hi);
    };
    auto fill_i8 = [&](std::vector<int8_t>& v, size_t n) {
        v.resize(n); for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(lcg_next() % 121u) - 60);
    };
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float lo, float hi) {
        v.resize(n); for (size_t i = 0; i < n; ++i) v[i] = lcg_uniform(lo, hi);
    };

    std::vector<__hip_bfloat16> h_x((size_t)R * h), h_n1(h), h_n2(h), h_qn(kHeadDim), h_kn(kHeadDim), h_shift(h), h_scale(h);
    fill_bf16(h_x, (size_t)R * h, -2.f, 2.f);
    fill_bf16(h_n1, h, 0.5f, 1.5f); fill_bf16(h_n2, h, 0.5f, 1.5f);
    fill_bf16(h_qn, kHeadDim, 0.5f, 1.5f); fill_bf16(h_kn, kHeadDim, 0.5f, 1.5f);
    fill_bf16(h_shift, h, -1.f, 1.f); fill_bf16(h_scale, h, -0.5f, 0.5f);
    std::vector<int32_t> h_mod_row(R, 0);
    if (cc.neg_mod_row >= 0 && cc.neg_mod_row < R) h_mod_row[cc.neg_mod_row] = -1;  // text-row case
    std::vector<float> h_cos((size_t)R * 48), h_sin((size_t)R * 48);
    fill_f32(h_cos, (size_t)R * 48, -1.f, 1.f); fill_f32(h_sin, (size_t)R * 48, -1.f, 1.f);

    std::vector<int8_t> h_wqkv((size_t)qkv * h), h_wfc1((size_t)kFc1Combined * h), h_wfc2((size_t)h * ffn);
    fill_i8(h_wqkv, (size_t)qkv * h); fill_i8(h_wfc1, (size_t)kFc1Combined * h); fill_i8(h_wfc2, (size_t)h * ffn);
    std::vector<float> h_sqkv(qkv), h_sfc1(kFc1Combined), h_sfc2(h);
    fill_f32(h_sqkv, qkv, 0.001f, 0.01f); fill_f32(h_sfc1, kFc1Combined, 0.001f, 0.01f); fill_f32(h_sfc2, h, 0.001f, 0.01f);

    // ---- HOST DitLayerWeights: built from host vectors. NEVER passed to the
    // device wrappers. ----
    DitLayerWeights h_dlw;
    h_dlw.wqkv = {h_wqkv.data(), h_sqkv.data(), qkv, h};
    h_dlw.wfc1 = {h_wfc1.data(), h_sfc1.data(), kFc1Combined, h};
    h_dlw.wfc2 = {h_wfc2.data(), h_sfc2.data(), h, ffn};
    h_dlw.n1 = h_n1.data(); h_dlw.n2 = h_n2.data(); h_dlw.qn = h_qn.data(); h_dlw.kn = h_kn.data();

    DitPerfOptConfig cfg;
    cfg.use_fused_kv = true; cfg.use_fused_mlp = true; cfg.fail_closed = true; cfg.chunk_rows = R;

    // ---- pointer ownership assertions for HOST inputs to the host reference ----
    if (host_ref_bad_ptr(h_x.data()) || host_ref_bad_ptr(h_shift.data()) || host_ref_bad_ptr(h_scale.data()) ||
        host_ref_bad_ptr(h_mod_row.data()) || host_ref_bad_ptr(h_cos.data()) || host_ref_bad_ptr(h_sin.data()) ||
        host_ref_bad_ptr(h_n1.data()) || host_ref_bad_ptr(h_wqkv.data()) || host_ref_bad_ptr(h_sqkv.data()) ||
        host_ref_bad_ptr(h_wfc1.data()) || host_ref_bad_ptr(h_wfc2.data()) || host_ref_bad_ptr(h_sfc1.data()) ||
        host_ref_bad_ptr(h_sfc2.data())) {
        std::printf("FATAL: host-reference input pointer is not host memory\n"); return 4;
    }

    // ---- run the REAL host references on the host arrays (ref_kv_projection /
    // ref_mlp_swiglu are plain host C++).  In --no-gpu mode this IS the test:
    // the host reference runs on host-only pointers.  On GPU the results here
    // are only a sanity run (ok=1); the parity comparison below re-runs the
    // reference after the device kernels have completed.
    std::vector<__hip_half> rq((size_t)R * inner, 0), rk((size_t)Sp * inner, 0), rv((size_t)Sp * inner, 0);
    std::vector<__hip_bfloat16> rdelta;
    std::string rerr;
    STAGE_BEGIN("ref_kv host", 30000.0);
    auto tr0 = std::chrono::high_resolution_clock::now();
    bool rok = ref_kv_projection(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                                 h_cos.data(), h_sin.data(), rq.data(), rk.data(), rv.data(),
                                 R, S, Sp, row_offset, vscale, cfg, &rerr);
    double ref_kv_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();
    STAGE_END();
    std::printf("ref_kv(h_dlw) ok=%d err='%s' host_ms=%.3f\n", (int)rok, rerr.c_str(), ref_kv_ms);
    if (!rok) return 3;
    double ref_mlp_ms = -1.0;
    if (cc.run_mlp || cc.no_gpu) {  // MLP ref only when measuring MLP (or in preflight)
        rdelta.assign((size_t)R * h, (__hip_bfloat16)0.f);
        STAGE_BEGIN("ref_mlp host", 60000.0);
        tr0 = std::chrono::high_resolution_clock::now();
        rok = ref_mlp_swiglu(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                             rdelta.data(), R, row_offset, cfg, &rerr);
        ref_mlp_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();
        STAGE_END();
        std::printf("ref_mlp(h_dlw) ok=%d err='%s' host_ms=%.3f\n", (int)rok, rerr.c_str(), ref_mlp_ms);
        if (!rok) return 3;
    }
    stop_or_over_check();
    if (!cc.run_mlp) (void)ref_mlp_ms;  // unused in KV-only GPU mode
    if (cc.no_gpu) {
        std::printf("[no-gpu] host references ran on host-only data; no device pointer handed to host\n");
        return 0;
    }

    sycl::queue& q = *g_q;

    // ---- device copies: device USM only (sycl::malloc_device) ----
    STAGE_BEGIN("H2D copies", 10000.0);
    auto dm = [&](const void* p, size_t bytes, const char* what) -> void* {
        void* d = sycl::malloc_device(bytes, q);
        if (!d) { std::printf("alloc fail %s (%zu bytes)\n", what, bytes); std::exit(2); }
        q.memcpy(d, p, bytes).wait();
        dev_alloc_insert(d, what);
        return d;
    };
    __hip_bfloat16* d_x = (__hip_bfloat16*)dm(h_x.data(), h_x.size() * sizeof(__hip_bfloat16), "d_x");
    __hip_bfloat16* d_n1 = (__hip_bfloat16*)dm(h_n1.data(), h_n1.size() * sizeof(__hip_bfloat16), "d_n1");
    __hip_bfloat16* d_n2 = (__hip_bfloat16*)dm(h_n2.data(), h_n2.size() * sizeof(__hip_bfloat16), "d_n2");
    __hip_bfloat16* d_qn = (__hip_bfloat16*)dm(h_qn.data(), h_qn.size() * sizeof(__hip_bfloat16), "d_qn");
    __hip_bfloat16* d_kn = (__hip_bfloat16*)dm(h_kn.data(), h_kn.size() * sizeof(__hip_bfloat16), "d_kn");
    __hip_bfloat16* d_shift = (__hip_bfloat16*)dm(h_shift.data(), h_shift.size() * sizeof(__hip_bfloat16), "d_shift");
    __hip_bfloat16* d_scale = (__hip_bfloat16*)dm(h_scale.data(), h_scale.size() * sizeof(__hip_bfloat16), "d_scale");
    int32_t* d_mod = (int32_t*)dm(h_mod_row.data(), h_mod_row.size() * sizeof(int32_t), "d_mod");
    float* d_cos = (float*)dm(h_cos.data(), h_cos.size() * sizeof(float), "d_cos");
    float* d_sin = (float*)dm(h_sin.data(), h_sin.size() * sizeof(float), "d_sin");
    int8_t* d_wqkv = (int8_t*)dm(h_wqkv.data(), h_wqkv.size() * sizeof(int8_t), "d_wqkv");
    // KV-only: skip the 231 MB fc1/fc2 weight copies entirely (they are only
    // consumed by the fused-MLP stage; skipping 2/3 of the H2D time).
    int8_t* d_wfc1 = cc.run_mlp ? (int8_t*)dm(h_wfc1.data(), h_wfc1.size() * sizeof(int8_t), "d_wfc1") : nullptr;
    int8_t* d_wfc2 = cc.run_mlp ? (int8_t*)dm(h_wfc2.data(), h_wfc2.size() * sizeof(int8_t), "d_wfc2") : nullptr;
    float* d_sqkv = (float*)dm(h_sqkv.data(), h_sqkv.size() * sizeof(float), "d_sqkv");
    float* d_sfc1 = cc.run_mlp ? (float*)dm(h_sfc1.data(), h_sfc1.size() * sizeof(float), "d_sfc1") : nullptr;
    float* d_sfc2 = cc.run_mlp ? (float*)dm(h_sfc2.data(), h_sfc2.size() * sizeof(float), "d_sfc2") : nullptr;
    STAGE_END();
    stop_or_over_check();

    auto dalloc = [&](size_t bytes, const char* what) -> void* {
        void* d = sycl::malloc_device(bytes, q);
        if (!d) { std::printf("alloc fail %s (%zu bytes)\n", what, bytes); std::exit(2); }
        dev_alloc_insert(d, what); return d;
    };
    __hip_half* d_q = (__hip_half*)dalloc((size_t)R * inner * sizeof(__hip_half), "d_q");
    __hip_half* d_k = (__hip_half*)dalloc((size_t)Sp * inner * sizeof(__hip_half), "d_k");
    __hip_half* d_v = (__hip_half*)dalloc((size_t)Sp * inner * sizeof(__hip_half), "d_v");
    __hip_bfloat16* d_delta = cc.run_mlp
        ? (__hip_bfloat16*)dalloc((size_t)R * h * sizeof(__hip_bfloat16), "d_delta") : nullptr;
    STAGE_BEGIN("device memsets", 2000.0);
    q.memset(d_k, 0, (size_t)Sp * inner * sizeof(__hip_half)).wait();
    q.memset(d_v, 0, (size_t)Sp * inner * sizeof(__hip_half)).wait();
    if (d_delta) q.memset(d_delta, 0, (size_t)R * h * sizeof(__hip_bfloat16)).wait();
    q.memset(d_q, 0, (size_t)R * inner * sizeof(__hip_half)).wait();
    STAGE_END();
    stop_or_over_check();

    // ---- device DitLayerWeights: device-USM pointers ONLY. ----
    DitLayerWeights d_dlw;
    d_dlw.wqkv = {d_wqkv, d_sqkv, qkv, h};
    d_dlw.wfc1 = {d_wfc1, d_sfc1, cc.run_mlp ? kFc1Combined : 0, cc.run_mlp ? h : 0};
    d_dlw.wfc2 = {d_wfc2, d_sfc2, cc.run_mlp ? h : 0, cc.run_mlp ? ffn : 0};
    d_dlw.n1 = d_n1; d_dlw.n2 = d_n2; d_dlw.qn = d_qn; d_dlw.kn = d_kn;

    // ---- pointer-ownership assertions (before any wrapper call) ----
    auto dev_ok = [&](const void* p) { return is_dev_ptr(p); };
    bool bad = false;
    if (!(dev_ok(d_dlw.wqkv.weight) && dev_ok(d_dlw.wqkv.scale) && dev_ok(d_dlw.n1) && dev_ok(d_dlw.n2) && dev_ok(d_dlw.qn) && dev_ok(d_dlw.kn) &&
          (!cc.run_mlp || (dev_ok(d_dlw.wfc1.weight) && dev_ok(d_dlw.wfc1.scale) &&
                           dev_ok(d_dlw.wfc2.weight) && dev_ok(d_dlw.wfc2.scale))))) {
        std::printf("FATAL: device-wrapper DitLayerWeights contains a non-device pointer\n"); bad = true;
    }
    // P59 FIX: d_delta is allocated ONLY for the MLP stage (KV-only keeps it
    // nullptr, see above); audit it only when it is actually allocated, the
    // same guard shape as the wfc1/wfc2 audit just above.  The KV-only
    // wrapper launch_fused_kv_projection never receives d_delta.
    if (!(dev_ok(d_x) && dev_ok(d_shift) && dev_ok(d_scale) && dev_ok(d_mod) && dev_ok(d_cos) && dev_ok(d_sin) &&
          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && (!cc.run_mlp || dev_ok(d_delta)))) {
        std::printf("FATAL: device-wrapper input is not device USM\n"); bad = true;
    }
    // P59: consistency assert for the conditional allocations (no behavior
    // change): wfc1/wfc2/sfc1/sfc2/d_delta are all-or-nothing with run_mlp.
    if (cc.run_mlp && !(d_dlw.wfc1.weight && d_dlw.wfc1.scale && d_dlw.wfc2.weight && d_dlw.wfc2.scale && d_delta)) {
        std::printf("FATAL: run_mlp set but an MLP-only device buffer is missing\n"); bad = true;
    }
    if (bad) return 4;
    std::printf("pointer audit OK: host dlw=%p device dlw=%p (disjoint; host->ref, device->wrapper)\n",
                (void*)&h_dlw, (void*)&d_dlw);

    // ---- fused KV (device kernels; DEVICE pointers only) ----
    FusedKvResult kvr;
    STAGE_BEGIN("fused_kv device", 60000.0);
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = launch_fused_kv_projection(q, d_x, d_dlw, d_shift, d_scale, d_mod,
                                         d_cos, d_sin, d_q, d_k, d_v,
                                         R, S, Sp, row_offset, vscale, cfg, &kvr);
    double kv_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    STAGE_END();
    std::printf("fused_kv ok=%d err='%s' launches=%lld wall_ms=%.3f\n", (int)ok, kvr.err.c_str(),
                (long long)kvr.kernel_launches, kv_ms);
    if (!ok) return 3;
    stop_or_over_check();
    std::vector<__hip_half> hq((size_t)R * inner), hk((size_t)Sp * inner), hv((size_t)Sp * inner);
    STAGE_BEGIN("D2H q/k/v", 5000.0);
    q.memcpy(hq.data(), d_q, hq.size() * sizeof(__hip_half)).wait();
    q.memcpy(hk.data(), d_k, hk.size() * sizeof(__hip_half)).wait();
    q.memcpy(hv.data(), d_v, hv.size() * sizeof(__hip_half)).wait();
    STAGE_END();
    stop_or_over_check();

    std::vector<float> fq = f32_of_half(hq), rq32 = f32_of_half(rq);
    std::vector<float> fk, rk32, fv, rv32;
    for (int32_t i = 0; i < Sp; ++i) for (int32_t j = 0; j < inner; ++j) {
        fk.push_back(f16_to_f32(hk[(size_t)i * inner + j])); rk32.push_back(f16_to_f32(rk[(size_t)i * inner + j]));
        fv.push_back(f16_to_f32(hv[(size_t)i * inner + j])); rv32.push_back(f16_to_f32(rv[(size_t)i * inner + j]));
    }
    if (cc.dump_stages) {
        // PHASE62 stage-level summary (zero-extra-alloc; runs on the host
        // copies already fetched by D2H).  q row [len=inner] and the k/v rows
        // at row_offset are the only rows kernel-3 writes; report nonzero
        // count / maxabs / L2 norm for each segment and for the reference.
        auto seg = [](const std::vector<float>& v, size_t off, size_t n, const char* nm) {
            size_t nz = 0; double l2 = 0; float mx = 0;
            for (size_t i = 0; i < n; ++i) { float x = v[off + i]; if (x != 0.0f) ++nz; l2 += (double)x * x; mx = std::max(mx, std::fabs(x)); }
            std::printf("STAGE %s nz=%zu/%zu maxabs=%.6e l2=%.6e\n", nm, nz, n, mx, std::sqrt(l2));
        };
        seg(fq, 0, (size_t)inner, "q_out row0");
        seg(fk, (size_t)row_offset * inner, (size_t)inner, "k_out row_offset");
        seg(fv, (size_t)row_offset * inner, (size_t)inner, "v_out row_offset");
        seg(rq32, 0, (size_t)inner, "ref q row0");
        seg(rk32, (size_t)row_offset * inner, (size_t)inner, "ref k row_offset");
        seg(rv32, (size_t)row_offset * inner, (size_t)inner, "ref v row_offset");
    }
    STAGE_BEGIN("compare KV", 5000.0);
    Stats sq_kv = compare(fq, rq32), sk_kv = compare(fk, rk32), sv_kv = compare(fv, rv32);
    STAGE_END();
    stop_or_over_check();
    check_gate("KV q", sq_kv, 3e-3); check_gate("KV k", sk_kv, 3e-3); check_gate("KV v", sv_kv, 3e-3);

    if (!cc.run_mlp) {
        std::printf("RESULT R=%d [KV-ONLY]: kv[q k v] relL2 %.6e %.6e %.6e | model wall kv=%.1fms ref_kv=%.1fms | finite q=%d k=%d v=%d\n",
                    R, sq_kv.relL2, sk_kv.relL2, sv_kv.relL2, kv_ms, ref_kv_ms,
                    (int)sq_kv.finite, (int)sk_kv.finite, (int)sv_kv.finite);
        sycl::free(d_x, q); sycl::free(d_n1, q); sycl::free(d_n2, q); sycl::free(d_qn, q); sycl::free(d_kn, q);
        sycl::free(d_shift, q); sycl::free(d_scale, q); sycl::free(d_mod, q); sycl::free(d_cos, q); sycl::free(d_sin, q);
        sycl::free(d_wqkv, q); sycl::free(d_sqkv, q);
        sycl::free(d_q, q); sycl::free(d_k, q); sycl::free(d_v, q);
        return 0;
    }

    // ---- fused MLP (device kernels; DEVICE pointers only) ----
    FusedMlpResult mlpr;
    STAGE_BEGIN("fused_mlp device", 120000.0);
    t0 = std::chrono::high_resolution_clock::now();
    ok = launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mlpr);
    double mlp_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    STAGE_END();
    std::printf("fused_mlp ok=%d err='%s' launches=%lld wall_ms=%.3f\n", (int)ok, mlpr.err.c_str(),
                (long long)mlpr.kernel_launches, mlp_ms);
    if (!ok) return 3;
    stop_or_over_check();
    std::vector<__hip_bfloat16> hdelta((size_t)R * h);
    STAGE_BEGIN("D2H delta", 5000.0);
    q.memcpy(hdelta.data(), d_delta, hdelta.size() * sizeof(__hip_bfloat16)).wait();
    STAGE_END();
    stop_or_over_check();

    std::vector<float> fd = f32_of_bf16(hdelta), rd = f32_of_bf16(rdelta);
    STAGE_BEGIN("compare MLP", 5000.0);
    Stats sm = compare(fd, rd);
    STAGE_END();
    stop_or_over_check();
    check_gate("MLP delta", sm, 3e-3);

    std::printf("RESULT R=%d: kv[q k v] relL2 %.6e %.6e %.6e | mlp relL2 %.6e | model wall kv=%.1fms mlp=%.1fms ref_kv=%.1fms ref_mlp=%.1fms | finite q=%d k=%d v=%d mlp=%d\n",
                R, sq_kv.relL2, sk_kv.relL2, sv_kv.relL2, sm.relL2, kv_ms, mlp_ms, ref_kv_ms, ref_mlp_ms,
                (int)sq_kv.finite, (int)sk_kv.finite, (int)sv_kv.finite, (int)sm.finite);

    sycl::free(d_x, q); sycl::free(d_n1, q); sycl::free(d_n2, q); sycl::free(d_qn, q); sycl::free(d_kn, q);
    sycl::free(d_shift, q); sycl::free(d_scale, q); sycl::free(d_mod, q); sycl::free(d_cos, q); sycl::free(d_sin, q);
    sycl::free(d_wqkv, q); sycl::free(d_wfc1, q); sycl::free(d_wfc2, q); sycl::free(d_sqkv, q); sycl::free(d_sfc1, q); sycl::free(d_sfc2, q);
    sycl::free(d_q, q); sycl::free(d_k, q); sycl::free(d_v, q); sycl::free(d_delta, q);
    return 0;
}

int main(int argc, char** argv) {
    // Unbuffered stdout (redesign C): the 240 s run produced a 27-byte log
    // because std::printf output was fully buffered under `> file` and died
    // with the SIGKILL. Every stage line below must appear IMMEDIATELY.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGINT, on_sigint);   // graceful abort path (redesign D)
    std::signal(SIGTERM, on_sigint);

    CaseCfg cc;
    bool no_gpu = false, suite = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-gpu")) no_gpu = true;
        else if (!std::strcmp(argv[i], "--suite")) suite = true;
        else if (!std::strcmp(argv[i], "--mlp")) cc.run_mlp = true;   // opt-in (phase B)
        else if (!std::strcmp(argv[i], "--R")) cc.R = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump-stages")) cc.dump_stages = true;
    }
    cc.no_gpu = no_gpu;
    std::printf("[harness] asan_build=%d no_gpu=%d run_mlp=%d suite=%d R=%d\n",
                (int)g_asan_build, (int)no_gpu, (int)cc.run_mlp, (int)suite, cc.R);
    if (!no_gpu) {
        // Fail-closed (redesign A): never run the device path under ASan.
        // The 240 s incident ran the ASan/-O0 binary on the GPU; DeviceSanitizer
        // instruments every kernel global access (orders of magnitude slower)
        // and detects nothing that the pointer audit below does not.
        if (g_asan_build) {
            std::printf("REFUSING device run under AddressSanitizer: build the native "
                        "binary (-O2 -fsycl, no -fsanitize) for GPU; ASan is for --no-gpu preflight only.\n");
            return 6;
        }
        // PHASE62-F3: the fused-KV kernels communicate through USM pointers
        // with no buffer/accessor dependencies, so an OUT-OF-ORDER queue
        // (the SYCL default; B70 measured q.is_in_order()==0) gives NO
        // ordering guarantee between prologue -> GEMM -> RoPE.  The queue is
        // now explicitly IN-ORDER (single queue, single process, single
        // handle, unchanged otherwise).
        static sycl::queue q{sycl::property::queue::in_order()};  // single queue, single process, single handle
        g_q = &q; g_has_queue = true;
        std::printf("queue device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::printf("queue device type: %d, max work-group size: %zu\n",
                    (int)q.get_device().get_info<sycl::info::device::device_type>(),
                    q.get_device().get_info<sycl::info::device::max_work_group_size>());
    } else {
        std::printf("--no-gpu: host-only preflight (no SYCL queue, no device)\n");
    }
    int rc = run_case(cc);
    if (rc == 0 && suite && !no_gpu) {
        // Trimmed suite (redesign B): 2 tiny KV-only cases. The old 5-case
        // suite serialized 5x (fill + refs + device) inside one timeout;
        // the dropped cases (row_offset=2, neg_mod_row) return as separate
        // gated runs once phases A/B pass.
        CaseCfg c2 = cc; c2.R = 2; c2.Sp = 64; c2.row_offset = 62;  // last 2 rows of Sp
        if ((rc = run_case(c2)) != 0) { graceful_exit_drain(rc); }
        stop_or_over_check();
    }
    std::printf("\nSUMMARY: gate failures=%d\n", g_fail);
    std::fflush(stdout);
    return g_fail ? 1 : (rc ? rc : 0);
}
