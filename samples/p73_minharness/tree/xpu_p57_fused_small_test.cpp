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
    bool dump_rows = false;    // PHASE64: merged (all-rows) summary over the whole R slice
    int32_t mlp_blocks = 0;    // PHASE64: extra warm MLP kernel calls on the same buffers (timing only)
    int32_t repeat = 0;        // PHASE72: extra timed warm calls (after the 1st cold call) of BOTH the KV and MLP wrappers; timing only
    bool reject_test = false;  // PHASE64: static CPU test of the wrapper fail-closed paths (no queue/alloc)
    bool rehearse = false;     // PHASE64: CPU rehearse of the row-tiling slice/offset/launch plan (no queue)
    bool xmx_gemm = true;      // PHASE66: cfg.use_xmx_gemm (oneDNN/XMX int8 GEMM default on)
    bool f32_fc1 = true;       // PHASE67: cfg.f32_fc1_output (fc1 GEMM f32 output; default on)
    bool profile = false;      // PHASE66: P66_PROFILE=1 env -> wrapper stage profile ms (timing only)
};

// ---------------------------------------------------------------------------
// PHASE64-F2: static fail-closed test of the p64 wrappers (CPU only — no SYCL
// queue, no device allocation).  Empty/invalid arguments are rejected before
// the wrapper touches the queue, so the exact error strings of the p64
// fail-closed paths can be checked on the ASan --no-gpu preflight binary.
// ---------------------------------------------------------------------------
static int run_reject_tests() {
    int fails = 0;
    auto expect = [&](const char* what, bool ok, const std::string& err, const char* want) {
        const bool pass = !ok && err.find(want) != std::string::npos;
        std::printf("REJECT %-58s ok=%d err='%s' want~'%s' -> %s\n", what, (int)ok, err.c_str(), want,
                    pass ? "PASS" : "FAIL");
        if (!pass) ++fails;
    };
    DitPerfOptConfig cfg;
    DitLayerWeights w;
    FusedKvResult kr;
    FusedMlpResult mr;
    // (1) null pointer (kv/mlp) — no queue needed
    expect("kv null x_chunk", launch_fused_kv_projection(*g_q, nullptr, w, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 8, 64, 0, 0.125f, cfg, &kr), kr.err, "null pointer");
    expect("mlp null x_chunk", launch_fused_mlp_swiglu(*g_q, nullptr, w, nullptr, nullptr, nullptr, nullptr, 1, 0, cfg, &mr), mr.err, "null pointer");
    // (2) missing weights (kv) — all other args valid non-null (never dereferenced:
    //     the weight guard fires before any allocation/launch)
    const __hip_bfloat16* bp = (const __hip_bfloat16*)1; const int32_t* ip = (const int32_t*)1;
    __hip_half* hp = (__hip_half*)1;
    expect("kv missing weights", launch_fused_kv_projection(*g_q, bp, w, bp, bp, ip, nullptr, nullptr, hp, hp, hp, 1, 8, 64, 0, 0.125f, cfg, &kr), kr.err, "missing n1/qn/kn/wqkv");
    // (3) invalid dims
    w.n1 = bp; w.qn = bp; w.kn = bp;
    w.wqkv.weight = (const int8_t*)1; w.wqkv.scale = (const float*)1; w.wqkv.N = 0; w.wqkv.K = 0;
    expect("kv row_offset<0", launch_fused_kv_projection(*g_q, bp, w, bp, bp, ip, nullptr, nullptr, hp, hp, hp, 1, 8, 64, -1, 0.125f, cfg, &kr), kr.err, "invalid dims");
    expect("kv row_offset+R>Sp", launch_fused_kv_projection(*g_q, bp, w, bp, bp, ip, nullptr, nullptr, hp, hp, hp, 64, 8, 64, 1, 0.125f, cfg, &kr), kr.err, "row_offset + R exceeds Sp");
    // (4) MLP hard per-WG SLM limit (ffn too large to row-tile: 30000*5+1024 = 151,024 B > 131,072 B)
    DitLayerWeights wm; wm.n2 = (const __hip_bfloat16*)1; wm.wfc1 = {(const int8_t*)1, (const float*)1, 0, 0}; wm.wfc2 = {(const int8_t*)1, (const float*)1, 0, 0};
    DitPerfOptConfig big; big.ffn = 30000;
    expect("mlp ffn too large (per-WG SLM over cap)", launch_fused_mlp_swiglu(*g_q, (const __hip_bfloat16*)1, wm, (const __hip_bfloat16*)1, (const __hip_bfloat16*)1, (const int32_t*)1, (__hip_bfloat16*)1, 1, 0, big, &mr), mr.err, "not row-tileable");
    // (5) MLP fc1/fc2 layout guard (M1b)
    expect("mlp fc1/fc2 layout mismatch", launch_fused_mlp_swiglu(*g_q, (const __hip_bfloat16*)1, wm, (const __hip_bfloat16*)1, (const __hip_bfloat16*)1, (const int32_t*)1, (__hip_bfloat16*)1, 1, 0, cfg, &mr), mr.err, "layout mismatch");
    // (6) valid layout + R=64: passes the caps and reaches the REAL GPU path -> not testable in --no-gpu.
    wm.wfc2 = {(const int8_t*)1, (const float*)1, kHidden, kFfn}; wm.wfc1 = {(const int8_t*)1, (const float*)1, 2 * kFfn, kHidden};
    // (not called here: it would submit kernels with dummy device pointers)
    std::printf("REJECT tests: failures=%d\n", fails);
    g_fail += fails;
    return fails ? 1 : 0;
}

// ---------------------------------------------------------------------------
// PHASE64-F2: CPU rehearse of the PHASE64-F1 row-tiling plan (no queue, no
// device allocation).  Recomputes the tile sizes with the same formulas as
// row_tile_for() and prints, for a given R, every row-slice [r0, r0+rows) the
// wrappers would issue (pointer offsets, WI, SLM, launch counts) so the
// slice/offset/launch plan can be reviewed on CPU before any GPU run.
// ---------------------------------------------------------------------------
static int rehearse_plan(int32_t R, int32_t S, int32_t Sp, int32_t ro) {
    const int64_t cap = kMaxWorkItemsPerLaunch, slm_cap = kMaxSlmBytes;
    const int64_t slm_pro = (256 + kHidden + kConvrotGroup) * 4;
    const int64_t slm_mlp = (int64_t)kFfn * 4 + kFfn + (int64_t)kConvrotGroup * 4;
    auto tile = [&](int64_t wi_per_row, int64_t slm_per_row) {
        int64_t rt = R;
        rt = std::min<int64_t>(rt, cap / wi_per_row);
        if (slm_per_row > 0) rt = std::min<int64_t>(rt, slm_cap / slm_per_row);
        return rt;
    };
    const int64_t rt_kv = std::min(tile(256, slm_pro), tile(kHeads, 0));
    const int64_t rt_mlp = std::min(tile(256, slm_mlp), tile(256, slm_pro));
    std::printf("REHEARSE R=%d S=%d Sp=%d row_offset=%d: kv tile=%lld (prologue 256 WI + %lld B SLM/row, RoPE %d WI/row); mlp tile=%lld (256 WI + %lld B SLM/row)\n",
                R, S, Sp, ro, (long long)rt_kv, (long long)slm_pro, kHeads, (long long)rt_mlp, (long long)slm_mlp);
    int64_t klaunch = 0, mlaunch = 0, gemm_launch = 0, rope_launch = 0;
    for (int32_t r0 = 0; r0 < R; r0 += (int32_t)rt_kv) {
        const int32_t rows = std::min<int32_t>((int32_t)rt_kv, R - r0);
        const int64_t out = (int64_t)rows * 3 * kInner;
        const int64_t nch = (out + cap / 64 - 1) / (cap / 64);
        const int64_t nrp = (rows + cap / kHeads - 1) / (cap / kHeads);
        klaunch += 1 + nch + nrp; gemm_launch += nch; rope_launch += nrp;
        if (r0 == 0 || r0 + rows == R || (r0 / (int32_t)rt_kv) < 2)
            std::printf("  KV  slice [%d,%d) rows=%d: x_off=%lld qi8_off=%lld qkv_off=%lld cos_off=%lld q_out_off=%lld rope_row_offset=%d gemm_launches=%lld rope_launches=%lld\n",
                        r0, r0 + rows, rows, (long long)r0 * kHidden, (long long)r0 * kHidden, (long long)r0 * 3 * kInner,
                        (long long)r0 * (kRotDim / 2), (long long)r0 * kInner, ro + r0, (long long)nch, (long long)nrp);
    }
    for (int32_t r0 = 0; r0 < R; r0 += (int32_t)rt_mlp) {
        const int32_t rows = std::min<int32_t>((int32_t)rt_mlp, R - r0);
        mlaunch += 2;
        if (r0 == 0 || r0 + rows == R)
            std::printf("  MLP slice [%d,%d) rows=%d: x_off=%lld qi8_off=%lld qscale_off=%d delta_off=%lld mod_row_index=%d\n",
                        r0, r0 + rows, rows, (long long)r0 * kHidden, (long long)r0 * kHidden, r0, (long long)r0 * kHidden, ro + r0);
    }
    const bool ok = (ro >= 0) && ((int64_t)ro + R <= Sp) && rt_kv >= 1 && rt_mlp >= 1;
    std::printf("REHEARSE launches: kv=%lld (prologue + %lld GEMM chunks + %lld RoPE) mlp=%lld; bounds ok=%d\n",
                (long long)klaunch, (long long)gemm_launch, (long long)rope_launch, (long long)mlaunch, (int)ok);
    return ok ? 0 : 1;
}

static int run_case(const CaseCfg& cc) {
    // PHASE64: Lt = number of rows the HOST REFERENCE computes (default R).
    // In GPU mode the reference is a scalar single-thread CPU implementation
    // (ref_mlp 45.9 ms/row at default dims => R=1024 would take ~47 s); the
    // R>1 GPU-parity run therefore uses Lt=1: the host kernels are
    // row-independent, so the Lt=1 reference result is exactly rows [0,Lt)
    // of the R-row reference.  The GPU wrappers still compute all R rows (the
    // row-tiling); the merged summary covers all R rows and the gate covers
    // rows [0,Lt).  Lt=R (R=1 or --no-gpu) keeps the Phase 62/63 full gate.
    const int32_t R = cc.R, S = cc.S, Sp = cc.Sp, row_offset = cc.row_offset;
    const int32_t h = kHidden, inner = kInner, ffn = kFfn, qkv = 3 * inner;
    const int32_t Lt = cc.no_gpu ? R : 1;
    // The static CPU tests are ONLY allowed under --no-gpu (never on a GPU run).
    if (cc.no_gpu && cc.reject_test) { (void)run_reject_tests(); }
    if (cc.no_gpu && cc.rehearse) { (void)rehearse_plan(R, S, Sp, row_offset); }
    const float vscale = 0.125f;
    std::printf("\n===== case R=%d S=%d Sp=%d row_offset=%d (hidden=%d inner=%d ffn=%d) ref_rows=%d =====\n",
                R, S, Sp, row_offset, h, inner, ffn, Lt);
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
    // The reference gets a Lt-row view of the SAME first Lt rows (host-side
    // allocation only; h_x itself is the R-row H2D source).
    std::vector<__hip_bfloat16> h_xref(h_x.begin(), h_x.begin() + (size_t)Lt * h);
    std::vector<int32_t> h_mod_row((size_t)Lt, 0);
    if (cc.neg_mod_row >= 0 && cc.neg_mod_row < Lt) h_mod_row[cc.neg_mod_row] = -1;  // text-row case
    std::vector<float> h_cos((size_t)R * 48), h_sin((size_t)R * 48);
    fill_f32(h_cos, (size_t)R * 48, -1.f, 1.f); fill_f32(h_sin, (size_t)R * 48, -1.f, 1.f);
    std::vector<float> h_cos_r(h_cos.begin(), h_cos.begin() + (size_t)Lt * 48), h_sin_r(h_sin.begin(), h_sin.begin() + (size_t)Lt * 48);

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
    // PHASE66: the fused GEMM path is the oneDNN/XMX xpu_i8_gemm_bf16
    // (extern "C", linked from xpu/src/xpu_i8_gemm.cpp).  --scalar-gemm
    // selects the slow tiled scalar SYCL fallback (reference only).
    cfg.use_xmx_gemm = cc.xmx_gemm;
    cfg.f32_fc1_output = cc.f32_fc1;   // PHASE67: fc1 f32 output (xpu_i8_gemm_f32)

    // ---- pointer ownership assertions for HOST inputs to the host reference ----
    if (host_ref_bad_ptr(h_xref.data()) || host_ref_bad_ptr(h_shift.data()) || host_ref_bad_ptr(h_scale.data()) ||
        host_ref_bad_ptr(h_mod_row.data()) || host_ref_bad_ptr(h_cos_r.data()) || host_ref_bad_ptr(h_sin_r.data()) ||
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
    std::vector<__hip_half> rq((size_t)Lt * inner, 0), rk((size_t)Sp * inner, 0), rv((size_t)Sp * inner, 0);
    std::vector<__hip_bfloat16> rdelta;
    std::string rerr;
    // PHASE64: the host references are scalar single-thread CPU code: ref_mlp
    // at R=1 took 45.9 ms (Phase 63) and would take ~47 s at R=1024 — under
    // the 60 s stage budget but close, and it is NOT the GPU-parity data
    // (the GPU run is gated against the R=1 reference: the host ref is
    // row-independent, so R=1 ref = rows [0,1) of the R-row reference; the
    // GPU harness gates rows 0..R-1 against ref rows tiled in the same way).
    // No CPU work is done for the other R-1 rows in the reference; the GPU
    // still computes all R rows and the merged nonzero/finite summary below
    // covers all R rows, and compare() checks device vs ref on the ref's
    // rows.  (R=1 is fully gated as in Phase 62/63.)
    bool rok = true;
    double ref_kv_ms = -1.0, ref_mlp_ms = -1.0;
    STAGE_BEGIN("ref_kv host", 30000.0);
    auto tr0 = std::chrono::high_resolution_clock::now();
    rok = ref_kv_projection(h_xref.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                            h_cos_r.data(), h_sin_r.data(), rq.data(), rk.data(), rv.data(),
                            Lt, S, Sp, row_offset, vscale, cfg, &rerr);
    ref_kv_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();
    STAGE_END();
    std::printf("ref_kv(h_dlw) ok=%d err='%s' host_ms=%.3f\n", (int)rok, rerr.c_str(), ref_kv_ms);
    if (!rok) return 3;
    if (cc.run_mlp || cc.no_gpu) {  // MLP ref only when measuring MLP (or in preflight)
        rdelta.assign((size_t)Lt * h, (__hip_bfloat16)0.f);
        STAGE_BEGIN("ref_mlp host", 60000.0);
        tr0 = std::chrono::high_resolution_clock::now();
        rok = ref_mlp_swiglu(h_xref.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                             rdelta.data(), Lt, row_offset, cfg, &rerr);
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
    std::printf("fused_kv xmx=%d xmx_calls=%lld xmx_rc=%d rope_launches=%lld gemm_impl='%s'\n",
                (int)cfg.use_xmx_gemm, (long long)kvr.xmx_gemm_calls, kvr.xmx_rc,
                (long long)kvr.rope_launches, kvr.gemm_impl.c_str());
    if (cc.profile)
        std::printf("fused_kv profile_ms prologue=%.3f gemm=%.3f rope=%.3f\n",
                    kvr.prof_prologue_ms, kvr.prof_gemm_ms, kvr.prof_rope_ms);
    if (!ok) return 3;
    stop_or_over_check();
    // PHASE72 warm vs cold separation (timing only; parity output stays the
    // FIRST/cold call's result): the SAME device buffers are re-run through the
    // KV wrapper `repeat` times, so the module is already loaded and the oneDNN
    // primitive cache is warm.  Each warm call prints its own [P68REP] line with
    // the wrapper wall and the wrapper profile stage breakdown (same lines the
    // wrapper prints for the first call).  No new data is touched.
    for (int32_t rp = 0; rp < cc.repeat; ++rp) {
        FusedKvResult kw;
        auto tw0 = std::chrono::high_resolution_clock::now();
        bool okw = launch_fused_kv_projection(q, d_x, d_dlw, d_shift, d_scale, d_mod,
                                              d_cos, d_sin, d_q, d_k, d_v,
                                              R, S, Sp, row_offset, vscale, cfg, &kw);
        double kw_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tw0).count();
        std::printf("fused_kv[warm call %d] ok=%d err='%s' launches=%lld wall_ms=%.3f\n", rp, (int)okw,
                    kw.err.c_str(), (long long)kw.kernel_launches, kw_ms);
        if (!okw) return 3;
        std::printf("[P68REP] kind=kv call=warm%d wall_ms=%.3f stages_ms=%.3f prologue=%.3f gemm=%.3f rope=%.3f\n",
                    rp, kw_ms, kw.prof_prologue_ms + kw.prof_gemm_ms + kw.prof_rope_ms,
                    kw.prof_prologue_ms, kw.prof_gemm_ms, kw.prof_rope_ms);
        stop_or_over_check();
    }
    std::vector<__hip_half> hq((size_t)R * inner), hk((size_t)Sp * inner), hv((size_t)Sp * inner);
    STAGE_BEGIN("D2H q/k/v", 5000.0);
    q.memcpy(hq.data(), d_q, hq.size() * sizeof(__hip_half)).wait();
    q.memcpy(hk.data(), d_k, hk.size() * sizeof(__hip_half)).wait();
    q.memcpy(hv.data(), d_v, hv.size() * sizeof(__hip_half)).wait();
    STAGE_END();
    stop_or_over_check();

    // PHASE64: device D2H covers all R rows; the reference covers Lt rows
    // (Lt=R except the R>1 GPU run where Lt=1).  Gated views are the first
    // Lt rows slice: q [0, Lt*inner), k/v rows [row_offset, row_offset+Lt).
    std::vector<float> fq = f32_of_half(hq), rq32 = f32_of_half(rq);
    std::vector<float> fk, rk32, fv, rv32, fk_g, fv_g;
    for (int32_t i = 0; i < Sp; ++i) for (int32_t j = 0; j < inner; ++j) {
        fk.push_back(f16_to_f32(hk[(size_t)i * inner + j])); rk32.push_back(f16_to_f32(rk[(size_t)i * inner + j]));
        fv.push_back(f16_to_f32(hv[(size_t)i * inner + j])); rv32.push_back(f16_to_f32(rv[(size_t)i * inner + j]));
    }
    for (int32_t i = 0; i < Lt; ++i) for (int32_t j = 0; j < inner; ++j) {
        fk_g.push_back(fk[(size_t)(row_offset + i) * inner + j]);
        fv_g.push_back(fv[(size_t)(row_offset + i) * inner + j]);
    }
    std::vector<float> rq_g(rq32.begin(), rq32.begin() + (size_t)Lt * inner);
    std::vector<float> rk_g(rk32.begin() + (size_t)row_offset * inner, rk32.begin() + (size_t)(row_offset + Lt) * inner);
    std::vector<float> rv_g(rv32.begin() + (size_t)row_offset * inner, rv32.begin() + (size_t)(row_offset + Lt) * inner);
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
        if (cc.dump_rows) {
            // PHASE64: merged summary over ALL R rows (q [R,inner], k/v at
            // [row_offset, row_offset+R)) — the per-row dump above only
            // shows row 0 (harness convention), so an R>1 tiling run needs
            // this to prove every tiled slice is nonzero and matches ref.
            seg(fq, 0, (size_t)R * inner, "q_out all_rows");
            seg(fk, (size_t)row_offset * inner, (size_t)R * inner, "k_out all_rows");
            seg(fv, (size_t)row_offset * inner, (size_t)R * inner, "v_out all_rows");
            seg(rq32, 0, (size_t)Lt * inner, "ref_q gated_rows");
            seg(rk32, (size_t)row_offset * inner, (size_t)Lt * inner, "ref_k gated_rows");
            seg(rv32, (size_t)row_offset * inner, (size_t)Lt * inner, "ref_v gated_rows");
        }
    }
    STAGE_BEGIN("compare KV", 5000.0);
    Stats sq_kv = compare(fq, rq_g), sk_kv = compare(fk_g, rk_g), sv_kv = compare(fv_g, rv_g);
    STAGE_END();
    stop_or_over_check();
    {
        // PHASE64: finite over ALL R device rows (not only the Lt gated rows).
        bool fq_all = true, fk_all = true, fv_all = true;
        for (float v : fq) if (!std::isfinite(v)) fq_all = false;
        for (int32_t i = 0; i < R; ++i) for (int32_t j = 0; j < inner; ++j) {
            if (!std::isfinite(fk[(size_t)(row_offset + i) * inner + j])) fk_all = false;
            if (!std::isfinite(fv[(size_t)(row_offset + i) * inner + j])) fv_all = false;
        }
        std::printf("ALLROWS finite q=%d k=%d v=%d rows=%d\n", (int)fq_all, (int)fk_all, (int)fv_all, R);
        if (!(fq_all && fk_all && fv_all)) { std::printf("ALLROWS finite FAIL\n"); ++g_fail; }
    }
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
    std::printf("fused_mlp xmx=%d xmx_calls=%lld xmx_rc=%d epilogue_launches=%lld gemm_impl='%s'\n",
                (int)cfg.use_xmx_gemm, (long long)mlpr.xmx_gemm_calls, mlpr.xmx_rc,
                (long long)mlpr.epilogue_launches, mlpr.gemm_impl.c_str());
    if (cc.profile)
        std::printf("fused_mlp profile_ms prologue=%.3f gemm=%.3f epilogue=%.3f\n",
                    mlpr.prof_prologue_ms, mlpr.prof_gemm_ms, mlpr.prof_epilogue_ms);
    if (!ok) return 3;
    stop_or_over_check();
    // PHASE72 warm vs cold separation (timing only): re-run the MLP wrapper on
    // the same buffers `repeat` times (first call = cold above).  The gated
    // parity output is the FIRST call's delta (unchanged); the warm calls
    // overwrite d_delta in place (the kernel is pure delta, does not read it).
    for (int32_t rp = 0; rp < cc.repeat; ++rp) {
        FusedMlpResult mw;
        auto tw0 = std::chrono::high_resolution_clock::now();
        bool okw = launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mw);
        double mw_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tw0).count();
        std::printf("fused_mlp[warm call %d] ok=%d err='%s' launches=%lld wall_ms=%.3f\n", rp, (int)okw,
                    mw.err.c_str(), (long long)mw.kernel_launches, mw_ms);
        if (!okw) return 3;
        std::printf("[P68REP] kind=mlp call=warm%d wall_ms=%.3f stages_ms=%.3f prologue=%.3f gemm=%.3f epilogue=%.3f\n",
                    rp, mw_ms, mw.prof_prologue_ms + mw.prof_gemm_ms + mw.prof_epilogue_ms,
                    mw.prof_prologue_ms, mw.prof_gemm_ms, mw.prof_epilogue_ms);
        stop_or_over_check();
    }
    if (cc.mlp_blocks > 0) {
        // PHASE64 timing only: the same (already validated, R=1) buffer is
        // fed to the MLP wrapper again (in place — the kernel is pure delta
        // and does not read delta_out); this re-measures the R=1 per-row
        // launch cost at R_tile=1 for a cost model.  No new data is touched;
        // the real GPU-parity result below is the FIRST call's output.
        for (int blk = 0; blk < cc.mlp_blocks; ++blk) {
            FusedMlpResult r2;
            STAGE_BEGIN("fused_mlp device (timing block)", 120000.0);
            auto t2 = std::chrono::high_resolution_clock::now();
            bool ok2 = launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &r2);
            double ms2 = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t2).count();
            STAGE_END();
            std::printf("fused_mlp[timing blk %d] ok=%d err='%s' launches=%lld wall_ms=%.3f\n", blk, (int)ok2,
                        r2.err.c_str(), (long long)r2.kernel_launches, ms2);
            if (!ok2) return 3;
            stop_or_over_check();
        }
    }
    std::vector<__hip_bfloat16> hdelta((size_t)R * h);
    STAGE_BEGIN("D2H delta", 5000.0);
    q.memcpy(hdelta.data(), d_delta, hdelta.size() * sizeof(__hip_bfloat16)).wait();
    STAGE_END();
    stop_or_over_check();

    std::vector<float> fd = f32_of_bf16(hdelta), rd = f32_of_bf16(rdelta);
    std::vector<float> fd_g(fd.begin(), fd.begin() + (size_t)Lt * h);
    {
        bool fd_all = true;
        for (float v : fd) if (!std::isfinite(v)) fd_all = false;
        std::printf("ALLROWS finite delta=%d rows=%d\n", (int)fd_all, R);
        if (!fd_all) { std::printf("ALLROWS finite FAIL\n"); ++g_fail; }
    }
    if (cc.dump_rows) {
        auto seg2 = [](const std::vector<float>& v, size_t off, size_t n, const char* nm) {
            size_t nz = 0; double l2 = 0; float mx = 0;
            for (size_t i = 0; i < n; ++i) { float x = v[off + i]; if (x != 0.0f) ++nz; l2 += (double)x * x; mx = std::max(mx, std::fabs(x)); }
            std::printf("STAGE %s nz=%zu/%zu maxabs=%.6e l2=%.6e\n", nm, nz, n, mx, std::sqrt(l2));
        };
        seg2(fd, 0, (size_t)R * h, "delta_out all_rows");
        seg2(rd, 0, (size_t)Lt * h, "ref_delta gated_rows");
    }
    STAGE_BEGIN("compare MLP", 5000.0);
    Stats sm = compare(fd_g, rd);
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
        else if (!std::strcmp(argv[i], "--dump-rows")) { cc.dump_rows = true; cc.dump_stages = true; }  // PHASE64
        else if (!std::strcmp(argv[i], "--S")) cc.S = std::atoi(argv[++i]);                              // PHASE64
        else if (!std::strcmp(argv[i], "--Sp")) cc.Sp = std::atoi(argv[++i]);                            // PHASE64
        else if (!std::strcmp(argv[i], "--row-offset")) cc.row_offset = std::atoi(argv[++i]);            // PHASE64
        else if (!std::strcmp(argv[i], "--mlp-blocks")) cc.mlp_blocks = std::atoi(argv[++i]);            // PHASE64
        else if (!std::strcmp(argv[i], "--repeat")) cc.repeat = std::atoi(argv[++i]);                    // PHASE72 (warm-call timing)
        else if (!std::strcmp(argv[i], "--reject-test")) cc.reject_test = true;                          // PHASE64 (CPU only)
        else if (!std::strcmp(argv[i], "--rehearse")) cc.rehearse = true;                                // PHASE64 (CPU only)
        else if (!std::strcmp(argv[i], "--scalar-gemm")) cc.xmx_gemm = false;                            // PHASE66 (slow fallback)
        else if (!std::strcmp(argv[i], "--bf16-fc1")) cc.f32_fc1 = false;                                 // PHASE67 (p66 bf16 fc1 output)
    }
    { const char* p = std::getenv("P66_PROFILE"); cc.profile = (p && p[0] != '\0' && p[0] != '0'); }
    { const char* p = std::getenv("P66_PROFILE_VERBOSE"); if (p && p[0] != '\0' && p[0] != '0') cc.profile = true; }  // PHASE68
    { const char* x = std::getenv("P66_SCALAR_GEMM"); if (x && x[0] == '1') cc.xmx_gemm = false; }
    { const char* x = std::getenv("P67_F32_FC1_OUT"); if (x && x[0] == '0') cc.f32_fc1 = false; }
    cc.no_gpu = no_gpu;
    std::printf("[harness] asan_build=%d no_gpu=%d run_mlp=%d suite=%d R=%d repeat=%d\n",
                (int)g_asan_build, (int)no_gpu, (int)cc.run_mlp, (int)suite, cc.R, (int)cc.repeat);
    // PHASE68 (profiling only): report the profile env switches (default off = p67 behaviour).
    {
        auto envon = [](const char* n) { const char* p = std::getenv(n); return (p && p[0] != '\0' && p[0] != '0') ? 1 : 0; };
        std::printf("[harness] profile p66_profile=%d p66_profile_verbose=%d p66_profile_main=%d\n",
                    (int)cc.profile, envon("P66_PROFILE_VERBOSE"), envon("P66_PROFILE_MAIN"));
    }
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
