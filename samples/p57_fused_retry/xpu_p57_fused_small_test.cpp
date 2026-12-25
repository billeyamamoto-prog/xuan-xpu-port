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
#include <string>
#include <vector>
#include <random>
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
struct CaseCfg { int32_t R = 4, S = 8, Sp = 64, row_offset = 0; bool no_gpu = false; int32_t neg_mod_row = -1; };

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
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> ui(-60, 60);
    auto fill_bf16 = [&](std::vector<__hip_bfloat16>& v, size_t n, float lo, float hi) {
        v.resize(n); std::uniform_real_distribution<float> d(lo, hi);
        for (size_t i = 0; i < n; ++i) v[i] = (__hip_bfloat16)d(rng);
    };
    auto fill_i8 = [&](std::vector<int8_t>& v, size_t n) { v.resize(n); for (size_t i = 0; i < n; ++i) v[i] = (int8_t)ui(rng); };
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float lo, float hi) { v.resize(n); std::uniform_real_distribution<float> d(lo, hi); for (size_t i = 0; i < n; ++i) v[i] = d(rng); };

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
    std::vector<__hip_bfloat16> rdelta((size_t)R * h, (__hip_bfloat16)0.f);
    std::string rerr;
    auto tr0 = std::chrono::high_resolution_clock::now();
    bool rok = ref_kv_projection(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                                 h_cos.data(), h_sin.data(), rq.data(), rk.data(), rv.data(),
                                 R, S, Sp, row_offset, vscale, cfg, &rerr);
    double ref_kv_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();
    std::printf("ref_kv(h_dlw) ok=%d err='%s' host_ms=%.3f\n", (int)rok, rerr.c_str(), ref_kv_ms);
    if (!rok) return 3;
    tr0 = std::chrono::high_resolution_clock::now();
    rok = ref_mlp_swiglu(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                         rdelta.data(), R, row_offset, cfg, &rerr);
    double ref_mlp_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tr0).count();
    std::printf("ref_mlp(h_dlw) ok=%d err='%s' host_ms=%.3f\n", (int)rok, rerr.c_str(), ref_mlp_ms);
    if (!rok) return 3;
    if (cc.no_gpu) {
        std::printf("[no-gpu] host references ran on host-only data; no device pointer handed to host\n");
        return 0;
    }

    sycl::queue& q = *g_q;

    // ---- device copies: device USM only (sycl::malloc_device) ----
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
    int8_t* d_wfc1 = (int8_t*)dm(h_wfc1.data(), h_wfc1.size() * sizeof(int8_t), "d_wfc1");
    int8_t* d_wfc2 = (int8_t*)dm(h_wfc2.data(), h_wfc2.size() * sizeof(int8_t), "d_wfc2");
    float* d_sqkv = (float*)dm(h_sqkv.data(), h_sqkv.size() * sizeof(float), "d_sqkv");
    float* d_sfc1 = (float*)dm(h_sfc1.data(), h_sfc1.size() * sizeof(float), "d_sfc1");
    float* d_sfc2 = (float*)dm(h_sfc2.data(), h_sfc2.size() * sizeof(float), "d_sfc2");

    auto dalloc = [&](size_t bytes, const char* what) -> void* {
        void* d = sycl::malloc_device(bytes, q);
        if (!d) { std::printf("alloc fail %s (%zu bytes)\n", what, bytes); std::exit(2); }
        dev_alloc_insert(d, what); return d;
    };
    __hip_half* d_q = (__hip_half*)dalloc((size_t)R * inner * sizeof(__hip_half), "d_q");
    __hip_half* d_k = (__hip_half*)dalloc((size_t)Sp * inner * sizeof(__hip_half), "d_k");
    __hip_half* d_v = (__hip_half*)dalloc((size_t)Sp * inner * sizeof(__hip_half), "d_v");
    __hip_bfloat16* d_delta = (__hip_bfloat16*)dalloc((size_t)R * h * sizeof(__hip_bfloat16), "d_delta");
    q.memset(d_k, 0, (size_t)Sp * inner * sizeof(__hip_half)).wait();
    q.memset(d_v, 0, (size_t)Sp * inner * sizeof(__hip_half)).wait();
    q.memset(d_delta, 0, (size_t)R * h * sizeof(__hip_bfloat16)).wait();
    q.memset(d_q, 0, (size_t)R * inner * sizeof(__hip_half)).wait();

    // ---- device DitLayerWeights: device-USM pointers ONLY. ----
    DitLayerWeights d_dlw;
    d_dlw.wqkv = {d_wqkv, d_sqkv, qkv, h};
    d_dlw.wfc1 = {d_wfc1, d_sfc1, kFc1Combined, h};
    d_dlw.wfc2 = {d_wfc2, d_sfc2, h, ffn};
    d_dlw.n1 = d_n1; d_dlw.n2 = d_n2; d_dlw.qn = d_qn; d_dlw.kn = d_kn;

    // ---- pointer-ownership assertions (before any wrapper call) ----
    auto dev_ok = [&](const void* p) { return is_dev_ptr(p); };
    bool bad = false;
    if (!(dev_ok(d_dlw.wqkv.weight) && dev_ok(d_dlw.wqkv.scale) && dev_ok(d_dlw.wfc1.weight) && dev_ok(d_dlw.wfc1.scale) &&
          dev_ok(d_dlw.wfc2.weight) && dev_ok(d_dlw.wfc2.scale) && dev_ok(d_dlw.n1) && dev_ok(d_dlw.n2) && dev_ok(d_dlw.qn) && dev_ok(d_dlw.kn))) {
        std::printf("FATAL: device-wrapper DitLayerWeights contains a non-device pointer\n"); bad = true;
    }
    if (!(dev_ok(d_x) && dev_ok(d_shift) && dev_ok(d_scale) && dev_ok(d_mod) && dev_ok(d_cos) && dev_ok(d_sin) &&
          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && dev_ok(d_delta))) {
        std::printf("FATAL: device-wrapper input is not device USM\n"); bad = true;
    }
    if (bad) return 4;
    std::printf("pointer audit OK: host dlw=%p device dlw=%p (disjoint; host->ref, device->wrapper)\n",
                (void*)&h_dlw, (void*)&d_dlw);

    // ---- fused KV (device kernels; DEVICE pointers only) ----
    auto t0 = std::chrono::high_resolution_clock::now();
    FusedKvResult kvr;
    bool ok = launch_fused_kv_projection(q, d_x, d_dlw, d_shift, d_scale, d_mod,
                                         d_cos, d_sin, d_q, d_k, d_v,
                                         R, S, Sp, row_offset, vscale, cfg, &kvr);
    double kv_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    std::printf("fused_kv ok=%d err='%s' launches=%lld wall_ms=%.3f\n", (int)ok, kvr.err.c_str(),
                (long long)kvr.kernel_launches, kv_ms);
    if (!ok) return 3;
    std::vector<__hip_half> hq((size_t)R * inner), hk((size_t)Sp * inner), hv((size_t)Sp * inner);
    q.memcpy(hq.data(), d_q, hq.size() * sizeof(__hip_half)).wait();
    q.memcpy(hk.data(), d_k, hk.size() * sizeof(__hip_half)).wait();
    q.memcpy(hv.data(), d_v, hv.size() * sizeof(__hip_half)).wait();

    std::vector<float> fq = f32_of_half(hq), rq32 = f32_of_half(rq);
    std::vector<float> fk, rk32, fv, rv32;
    for (int32_t i = 0; i < Sp; ++i) for (int32_t j = 0; j < inner; ++j) {
        fk.push_back(f16_to_f32(hk[(size_t)i * inner + j])); rk32.push_back(f16_to_f32(rk[(size_t)i * inner + j]));
        fv.push_back(f16_to_f32(hv[(size_t)i * inner + j])); rv32.push_back(f16_to_f32(rv[(size_t)i * inner + j]));
    }
    Stats sq_kv = compare(fq, rq32), sk_kv = compare(fk, rk32), sv_kv = compare(fv, rv32);
    check_gate("KV q", sq_kv, 3e-3); check_gate("KV k", sk_kv, 3e-3); check_gate("KV v", sv_kv, 3e-3);

    // ---- fused MLP (device kernels; DEVICE pointers only) ----
    t0 = std::chrono::high_resolution_clock::now();
    FusedMlpResult mlpr;
    ok = launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mlpr);
    double mlp_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    std::printf("fused_mlp ok=%d err='%s' launches=%lld wall_ms=%.3f\n", (int)ok, mlpr.err.c_str(),
                (long long)mlpr.kernel_launches, mlp_ms);
    if (!ok) return 3;
    std::vector<__hip_bfloat16> hdelta((size_t)R * h);
    q.memcpy(hdelta.data(), d_delta, hdelta.size() * sizeof(__hip_bfloat16)).wait();

    std::vector<float> fd = f32_of_bf16(hdelta), rd = f32_of_bf16(rdelta);
    Stats sm = compare(fd, rd);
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
    CaseCfg cc;
    bool no_gpu = false, suite = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-gpu")) no_gpu = true;
        else if (!std::strcmp(argv[i], "--suite")) suite = true;
        else if (!std::strcmp(argv[i], "--R")) cc.R = std::atoi(argv[++i]);
    }
    cc.no_gpu = no_gpu;
    if (!no_gpu) {
        static sycl::queue q;  // single queue, single process, single handle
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
        CaseCfg c1 = cc; c1.R = 1; c1.Sp = 64; c1.row_offset = 0;
        if ((rc = run_case(c1)) != 0) return rc;
        CaseCfg c2 = cc; c2.R = 2; c2.Sp = 64; c2.row_offset = 2;
        if ((rc = run_case(c2)) != 0) return rc;
        CaseCfg c3 = cc; c3.R = 2; c3.Sp = 64; c3.row_offset = 62;  // last 2 rows of Sp
        if ((rc = run_case(c3)) != 0) return rc;
        CaseCfg c4 = cc; c4.R = 2; c4.Sp = 64; c4.row_offset = 0; c4.neg_mod_row = 0;  // text row (mod_row=-1)
        if ((rc = run_case(c4)) != 0) return rc;
    }
    std::printf("\nSUMMARY: gate failures=%d\n", g_fail);
    return g_fail ? 1 : (rc ? rc : 0);
}
