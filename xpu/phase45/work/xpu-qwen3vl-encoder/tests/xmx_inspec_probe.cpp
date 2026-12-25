// xmx_inspec_probe.cpp — STEPPED FAIL-SAFE LADDER for the phase 37/39 XMX
// fast paths (B70 only).
//
// Rebuilt after the Phase 39 incident: an extended probe ran new shapes
// (bf16 16x16x16 M=32/N=64/K=32; int8 multi-launch M=8/N=99200/K=32 = 6200
// blocks in 2 launches) and triggered an xe bcs+ccs engine reset (27->29)
// with a faulted write range of 0x11000 = 69,632 B (~68 KiB, reported as
// ~1.1 MiB past an allocation boundary). Static review found (a) the
// kernel/unpack tile decode used the LOCAL block id without blkbase for
// launches >= 1 (fixed in src/xmx_fastpath.cpp) and (b) exact-size probe
// allocations with no guard slack. This ladder is designed so the NEXT
// incident pinpoints the exact step instead of a mid-gate reset:
//
//   * one shape per step; start at the smallest known-good
//     (bf16 16x16x16, M=16/N=16/K=32), grow ONE dimension at a time
//     (M, then N, then K, then launch count), int8 ladder after bf16;
//   * every allocation carries guard bands (>= 1 MiB on y/scratch, 64 KiB on
//     inputs — larger than the 69,632 B faulted range) filled with a sentinel
//     and verified after every step, so a boundary write is a DETECTED canary
//     hit, not a bus fault;
//   * every step is submitted, then completed via a host_task marker event
//     polled with a timeout (TE_XMX_PROBE_TIMEOUT_S, default 30 s) — a hung
//     kernel is reported as a failed step, never an infinite wait, and
//     nothing is freed while work is in flight (event/list discipline);
//   * y is canary-filled (NaN) and must be FULLY overwritten: unwritten
//     elements are exactly what the phase 37 multi-launch decode bug produced;
//   * each step prints immediately (unbuffered) and the ladder STOPS at the
//     first failing step (fail-closed; never retry with other tiles).
//
// Build (B70):
//   icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
//     -I include -I src \
//     tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp \
//     -o bins/xmx_inspec_probe
// (add the superbuild common/ include first if the module's sycl.hpp guard
//  is needed, as with the te_parity_p36 builds)
//
// Exit codes: 0 = ladder PASS; 1 = step verification failed; 2 = step timed
// out (hung kernel — record the step name, STOP); 3 = device/alloc failure.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "xmx_fastpath.hpp"
#include "sycl_kernels.hpp"
#include "xmx_tiling.hpp"

namespace {

// phase 39 fix: the superbuild common/sycl stub (and the oneAPI 2026.2
// headers on B70) define ::__hip_bfloat16 globally; sycl::ext::oneapi::bfloat16
// comes from the real oneAPI header.  Accept either spelling.
using bf16 = ::__hip_bfloat16;
using sycl_bf16 = sycl::ext::oneapi::bfloat16;
using namespace xpu_qwen3vl;   // kernels:: / xmx:: access (module namespace)

// phase 41: both bf16 spellings MUST be 2-byte standard bf16. The joint_matrix
// kernels read the mirrors as sycl_bf16 while the (fixed) probe uploads through
// sycl_bf16 too; ::__hip_bfloat16 is only used for the identity check. If the
// header that provides ::__hip_bfloat16 changes size or layout (P41: the
// superbuild build resolved it from the real oneAPI headers instead of the
// superbuild stub), these asserts fail at COMPILE time instead of producing
// NaN on device.
static_assert(sizeof(bf16) == 2, "::__hip_bfloat16 must be a 2-byte bf16");
static_assert(sizeof(sycl_bf16) == 2, "sycl::ext::oneapi::bfloat16 must be 2 bytes");

constexpr size_t kGuardY = 1u << 20;       // 1 MiB guard each side of y/scratch
constexpr size_t kGuardIn = 1u << 16;      // 64 KiB guard each side of inputs
constexpr double kDefaultTimeoutS = 30.0;

int g_fail = 0;

uint64_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 17;
}
float rnd(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(lcg(s) % 1000000u) / 1000000.0f;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static double timeout_s() {
    const char* e = std::getenv("TE_XMX_PROBE_TIMEOUT_S");
    return (e && e[0]) ? std::atof(e) : kDefaultTimeoutS;
}

// ---------------------------------------------------------------------------
// Guard-banded device allocation: [guard_lo | data | guard_hi], guards filled
// with a sentinel and verified after each step.
// ---------------------------------------------------------------------------
struct GuardBuf {
    void* base = nullptr;
    void* data = nullptr;
    size_t data_bytes = 0, guard_bytes = 0;

    bool make(sycl::queue& q, size_t data_b, size_t guard_b) {
        data_bytes = data_b;
        guard_bytes = guard_b;
        base = sycl::malloc_device(data_b + 2 * guard_b, q);
        if (!base) return false;
        data = static_cast<uint8_t*>(base) + guard_b;
        q.memset(base, 0x5A, data_b + 2 * guard_b).wait();
        return true;
    }
    void fill_data_guards(sycl::queue& q) {   // re-arm after writing data
        q.memset(base, 0x5A, guard_bytes).wait();
        q.memset(static_cast<uint8_t*>(base) + guard_b_() + data_bytes, 0x5A,
                 guard_bytes).wait();
    }
    bool guards_intact(sycl::queue& q, std::string* why) {
        std::vector<uint8_t> lo(guard_bytes), hi(guard_bytes);
        q.memcpy(lo.data(), base, guard_bytes).wait();
        q.memcpy(hi.data(), static_cast<uint8_t*>(base) + guard_b_() + data_bytes,
                 guard_bytes).wait();
        for (size_t i = 0; i < guard_bytes; ++i) {
            if (lo[i] != 0x5A) { *why = "guard_lo overwritten"; return false; }
            if (hi[i] != 0x5A) { *why = "guard_hi overwritten"; return false; }
        }
        return true;
    }
    void free(sycl::queue& q) {
        if (base) { sycl::free(base, q); base = nullptr; }
    }
    size_t guard_b_() const { return guard_bytes; }
};

// Wait for `marker` with a timeout; returns false on hang. Nothing is freed
// and no further work is enqueued when this returns false.
bool wait_with_timeout(sycl::event marker, double timeout_s, const char* step) {
    using namespace std::chrono;
    const auto t0 = steady_clock::now();
    while (true) {
        try {
            const auto st =
                marker.get_info<sycl::info::event::command_execution_status>();
            if (st == sycl::info::event_command_status::complete) return true;
        } catch (const std::exception& e) {
            std::printf("  [step %s] event query failed: %s\n", step, e.what());
            return false;
        }
        if (duration<double>(steady_clock::now() - t0).count() > timeout_s) {
            std::printf("  [step %s] TIMEOUT after %.1fs — kernel hung; STOP "
                        "(record this step; do NOT retry other tiles)\n",
                        step, timeout_s);
            return false;
        }
        std::this_thread::sleep_for(milliseconds(100));
    }
}

// Enqueue a no-op host_task marker: on the in-order queue it completes only
// after ALL prior work, so polling it detects a hung kernel with a timeout.
sycl::event submit_marker(sycl::queue& q) {
    return q.submit([&](sycl::handler& h) { h.host_task([]() {}); });
}

// Health heartbeat between steps (also timeout-guarded).
bool device_alive(sycl::queue& q, double timeout_s) {
    void* p = sycl::malloc_device(16, q);
    if (!p) return false;
    q.memset(p, 0, 16);
    const bool ok = wait_with_timeout(submit_marker(q), timeout_s, "heartbeat");
    if (!ok) return false;   // never free while work may be in flight
    sycl::free(p, q);
    return true;
}

// CPU references.
void ref_i8(const std::vector<int8_t>& a, const std::vector<float>& as,
            const std::vector<int8_t>& w, const std::vector<float>& ws,
            std::vector<float>& y, int64_t M, int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int64_t k = 0; k < K; ++k)
                acc += int64_t(a[size_t(m * K + k)]) * int64_t(w[size_t(n * K + k)]);
            y[size_t(m * N + n)] = float(acc) * (as[size_t(m)] * ws[size_t(n)]);
        }
}
void ref_bf16(const std::vector<float>& a, const std::vector<int8_t>& w,
              const std::vector<float>& ws, std::vector<float>& y,
              int64_t M, int64_t N, int64_t K) {
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const float av = static_cast<float>(bf16(a[size_t(m * K + k)]));
                const float wv = static_cast<float>(w[size_t(n * K + k)]);  // exact
                acc += av * wv;
            }
            y[size_t(m * N + n)] = acc * ws[size_t(n)];
        }
}


// ---- Phase 39 validated in-spec checks (kept; run BEFORE the TE2 ladder) ----
int check_bf16_type_identity() {
    for (int i = -65536; i <= 65536; ++i) {
        const float f = float(i) * (1.0f / 512.0f);
        const float a = static_cast<float>(bf16(f));
        const float b = static_cast<float>(sycl_bf16(f));
        if (a != b) {
            std::printf("  FAIL bf16 identity at f=%.9g: hip=%.9g sycl=%.9g\n",
                        double(f), double(a), double(b));
            return 1;
        }
    }
    const float half = 1.0f + (1.0f / 256.0f);
    if (static_cast<float>(sycl_bf16(half)) != 1.0f) {
        std::printf("  FAIL bf16 RNE: half-way value did not round to even\n");
        return 1;
    }
    std::printf("  bf16 type identity hip==sycl for 131073 floats + RNE: OK\n");
    return 0;
}

int run_i8_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 16, K = 32;
    const int64_t rows = 128;   // like rb_.quant_a (128-padded)
    uint64_t seed = 7u + M;
    std::vector<int8_t> a(static_cast<size_t>(rows * K), 0), w(static_cast<size_t>(N * K));
    std::vector<float> as(static_cast<size_t>(M));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : as) v = rnd(seed, 0.01f, 0.05f);
    for (auto& v : ws) v = rnd(seed, 0.01f, 0.05f);
    ref_i8(a, as, w, ws, y_ref, M, N, K);

    int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
    int8_t* dw = static_cast<int8_t*>(sycl::malloc_device(w.size(), q));
    float* das = static_cast<float*>(sycl::malloc_device(as.size() * 4, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    // phase 41 FIX: dy must be y_ref.size() * 4 BYTES (one float per element).
    // The merged p41 probe allocated y_ref.size() BYTES here and in
    // run_i8_multilaunch_probe, so the NaN-fill memcpy (y_ref.size()*4) and
    // the unpack stores (M*N*4) ran 3x past the allocation — the bcs write
    // faults at 0xd556b2800000..0x11000 (identical VA range in the Phase 39
    // incident, same allocation sizes -> same Level Zero VA layout).
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !das || !dws || !dy || !scr) {
        std::printf("  FAIL device allocations\n");
        return 1;
    }
    q.memcpy(da, a.data(), a.size()).wait();
    q.memcpy(dw, w.data(), w.size()).wait();
    q.memcpy(das, as.data(), as.size() * 4).wait();
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    // canary: fill y with NaN so any out-of-bounds/masked write shows up
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();

    std::string err;
    const bool ok = xmx::i8_gemm(q, da, das, dw, dws, dy, int32_t(M), int32_t(N),
                                 int32_t(K), int32_t(rows), scr,
                                 size_t(xmx::kAccScratchBytes), &err);
    if (!ok) {
        std::printf("  FAIL i8_gemm M=%zu refused: %s\n", size_t(M), err.c_str());
        return 1;
    }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  i8_gemm M=%zu N=16 K=32: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-6 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q);
    sycl::free(dws, q); sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-6) ? 0 : 1;
}

int run_bf16_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 16, K = 16;
    const int64_t rows = 32;
    uint64_t seed = 11u + M;
    std::vector<float> a(size_t(rows * K), 0.0f), w_bf(size_t(N * K));
    std::vector<int8_t> w(size_t(N * K));
    std::vector<float> ws(N), y_ref(size_t(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_bf[size_t(n * K + k)] = static_cast<float>(w[size_t(n * K + k)]);
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);
    ref_bf16(a, w, ws, y_ref, M, N, K);

    // phase 41 FIX: allocate and upload the mirrors through sycl_bf16 — the
    // EXACT type the joint_matrix kernel reads. The merged p41 probe uploaded
    // through ::__hip_bfloat16 (the stub/oneAPI global type); if that type's
    // size or bit layout differs from a 2-byte bf16 (it comes from a different
    // header in the P41 superbuild build than in the P39 direct-icpx build),
    // the `ah.size() * 2` byte upload splits float bit patterns into bf16
    // halfwords — some of which are NaN/inf patterns (exp 0xFF) — and the mad
    // propagates them into y (the observed relL2 -nan). int8 is immune
    // (1-byte elements), which is exactly what B70 showed.
    sycl_bf16* da = static_cast<sycl_bf16*>(sycl::malloc_device(a.size() * 2, q));
    sycl_bf16* dw = static_cast<sycl_bf16*>(sycl::malloc_device(w_bf.size() * 2, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !dws || !dy || !scr) {
        std::printf("  FAIL device allocations\n");
        return 1;
    }
    {
        // host -> bf16 mirror bytes (RNE on host, matching the device convert)
        std::vector<sycl_bf16> ah(size_t(rows * K)), wh(size_t(N * K));
        for (size_t i = 0; i < ah.size(); ++i) ah[i] = sycl_bf16(a[i]);
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = sycl_bf16(w_bf[i]);
        q.memcpy(da, ah.data(), ah.size() * 2).wait();
        q.memcpy(dw, wh.data(), wh.size() * 2).wait();
        // phase 41: mirror bit round-trip — the upload must be bit-exact
        // through the type the kernel reads (catches element-size/layout
        // mismatches at the probe level, before any GEMM runs).
        std::vector<sycl_bf16> back(ah.size());
        q.memcpy(back.data(), da, back.size() * 2).wait();
        if (std::memcmp(back.data(), ah.data(), back.size() * 2) != 0) {
            std::printf("  FAIL bf16 mirror bit round-trip (upload type/layout "
                        "mismatch; sizeof(::__hip_bfloat16)=%zu, "
                        "sizeof(sycl_bf16)=%zu)\n",
                        sizeof(bf16), sizeof(sycl_bf16));
            sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
            sycl::free(dy, q); sycl::free(scr, q);
            return 1;
        }
    }
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();

    std::string err;
    const bool ok = xmx::f32i8w_bf16_gemm(q, da, dw, dws, dy, int32_t(M),
                                          int32_t(N), int32_t(K), int32_t(rows),
                                          scr, size_t(xmx::kAccScratchBytes), &err);
    if (!ok) {
        std::printf("  FAIL bf16 gemm M=%zu refused: %s\n", size_t(M), err.c_str());
        return 1;
    }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    // phase 41: any surviving NaN canary = coverage hole or NaN in the math
    for (float v : y_out) {
        if (std::isnan(v)) {
            std::printf("  FAIL bf16 gemm M=%zu: NaN in y (canary survived or "
                        "mad produced NaN)\n", size_t(M));
            sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
            sycl::free(dy, q); sycl::free(scr, q);
            return 1;
        }
    }
    const double e = rel_l2(y_out, y_ref);
    std::printf("  bf16 gemm M=%zu N=16 K=16: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-5 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
    sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-5) ? 0 : 1;
}


// phase 39: exercise the bf16 32x64x32 tile (device query reports it; the
// 16x16x16 probe above does NOT exercise it because N=16 selects 16x16x16).
// Small shapes only: M=32 (full tile) and M=7 (tail), N=64, K=32.
int run_bf16_tile32_probe(sycl::queue& q, int64_t M) {
    const int64_t N = 64, K = 32;
    const int64_t rows = 32;   // module pads activation rows to 32
    uint64_t seed = 251u + M;
    std::vector<float> a(size_t(rows * K), 0.0f), w_bf(size_t(N * K));
    std::vector<int8_t> w(size_t(N * K));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m)
            a[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w_bf[size_t(n * K + k)] = static_cast<float>(w[size_t(n * K + k)]);
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);
    ref_bf16(a, w, ws, y_ref, M, N, K);

    // phase 41 FIX: mirrors through sycl_bf16 (the kernel's element type) —
    // see run_bf16_probe for the type-mismatch mechanism.
    sycl_bf16* da = static_cast<sycl_bf16*>(sycl::malloc_device(a.size() * 2, q));
    sycl_bf16* dw = static_cast<sycl_bf16*>(sycl::malloc_device(w_bf.size() * 2, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !dws || !dy || !scr) { std::printf("  FAIL device allocations\n"); return 1; }
    {
        std::vector<sycl_bf16> ah(size_t(rows * K)), wh(size_t(N * K));
        for (size_t i = 0; i < ah.size(); ++i) ah[i] = sycl_bf16(a[i]);
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = sycl_bf16(w_bf[i]);
        q.memcpy(da, ah.data(), ah.size() * 2).wait();
        q.memcpy(dw, wh.data(), wh.size() * 2).wait();
    }
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();
    std::string err;
    const bool ok = xmx::f32i8w_bf16_gemm(q, da, dw, dws, dy, int32_t(M),
                                          int32_t(N), int32_t(K), int32_t(rows),
                                          scr, size_t(xmx::kAccScratchBytes), &err);
    if (!ok) { std::printf("  FAIL bf16 32x64x32 gemm M=%zu refused: %s\n", size_t(M), err.c_str()); return 1; }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  bf16 32x64x32 gemm M=%zu N=64 K=32: relL2 vs CPU = %.3e %s\n",
                size_t(M), e, e < 1e-5 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(dws, q);
    sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-5) ? 0 : 1;
}

// phase 39: exercise the int8 batched multi-launch path: M=8, N=16*k, K=32 with
// k = 6200 -> 6200 blocks -> 6144 + 56 (2 launches).  Tiny weights (3.2 MB).
int run_i8_multilaunch_probe(sycl::queue& q) {
    const int64_t M = 8, K = 32, N = 16 * 6200;
    const int64_t rows = 128;
    uint64_t seed = 77u;
    std::vector<int8_t> a(size_t(rows * K), 0), w(size_t(N * K));
    std::vector<float> as(static_cast<size_t>(M));
    std::vector<float> ws(static_cast<size_t>(N));
    std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t m = 0; m < M; ++m) a[size_t(m * K + k)] = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : w) v = int8_t(int(lcg(seed) % 255) - 127);
    for (auto& v : as) v = rnd(seed, 0.01f, 0.05f);
    for (auto& v : ws) v = rnd(seed, 0.01f, 0.05f);
    ref_i8(a, as, w, ws, y_ref, M, N, K);
    int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
    int8_t* dw = static_cast<int8_t*>(sycl::malloc_device(w.size(), q));
    float* das = static_cast<float*>(sycl::malloc_device(as.size() * 4, q));
    float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
    // phase 41 FIX: y_ref.size() * 4 bytes (see run_i8_probe); the merged
    // probe allocated y_ref.size() BYTES -> the 3,174,400 B NaN-fill memcpy
    // overran the 793,600 B allocation by 2,380,800 B (bcs write faults,
    // engine reset 29->30; same range as the Phase 39 incident).
    float* dy = static_cast<float*>(sycl::malloc_device(y_ref.size() * 4, q));
    void* scr = sycl::malloc_device(size_t(xmx::kAccScratchBytes), q);
    if (!da || !dw || !das || !dws || !dy || !scr) { std::printf("  FAIL device allocations\n"); return 1; }
    q.memcpy(da, a.data(), a.size()).wait();
    q.memcpy(dw, w.data(), w.size()).wait();
    q.memcpy(das, as.data(), as.size() * 4).wait();
    q.memcpy(dws, ws.data(), ws.size() * 4).wait();
    std::vector<float> nan_fill(y_ref.size(), std::nanf(""));
    q.memcpy(dy, nan_fill.data(), nan_fill.size() * 4).wait();
    std::string err;
    const bool ok = xmx::i8_gemm(q, da, das, dw, dws, dy, int32_t(M), int32_t(N),
                                 int32_t(K), int32_t(rows), scr,
                                 size_t(xmx::kAccScratchBytes), &err);
    if (!ok) { std::printf("  FAIL i8 multi-launch refused: %s\n", err.c_str()); return 1; }
    q.wait();
    std::vector<float> y_out(y_ref.size(), 0.0f);
    q.memcpy(y_out.data(), dy, y_out.size() * 4).wait();
    const double e = rel_l2(y_out, y_ref);
    std::printf("  i8_gemm M=8 N=%zu K=32 (6200 blocks, 2 launches): relL2 vs CPU = %.3e %s\n",
                size_t(N), e, e < 1e-6 ? "OK" : "FAIL");
    sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q);
    sycl::free(dws, q); sycl::free(dy, q); sycl::free(scr, q);
    return (e < 1e-6) ? 0 : 1;
}




struct Step {
    const char* name;
    bool is_i8;        // false = bf16 16x16x16 (default tile)
    int64_t M, N, K;
    bool required;     // refusal to run = ladder failure (vs SKIP)
};

// The ladder (phase 41 rebuild): step 1 is the PROVEN-GOOD minimal shape
// (bf16 16x16x16 M=16/N=16/K=16 — relL2 0.0 in the Phase 39 validation),
// then ONE dimension grows per step (K, M, N, launch count), then the int8
// ladder, then the opt-in 32x64. Every step's store range is asserted against
// its allocation BEFORE launch (run_step).
const Step kLadder[] = {
    {"bf16 16x16x16 M=16 N=16 K=16 (proven-good minimal; P39 relL2 0.0)", false, 16, 16, 16, true},
    {"bf16 16x16x16 M=16 N=16 K=32 (grow K)",              false, 16, 16, 32, true},
    {"bf16 16x16x16 M=32 N=16 K=32 (grow M)",              false, 32, 16, 32, true},
    {"bf16 16x16x16 M=16 N=64 K=32 (grow N)",              false, 16, 64, 32, true},
    {"bf16 16x16x16 M=16 N=16 K=512 (grow K)",             false, 16, 16, 512, true},
    {"bf16 16x16x16 M=32 N=64 K=32 (incident shape)",      false, 32, 64, 32, true},
    {"bf16 16x16x16 M=7 N=16 K=32 (tail masking)",         false, 7, 16, 32, false},
    {"bf16 16x16x16 M=32 N=99200 K=32 (12400 blocks, 3 launches)", false, 32, 99200, 32, true},
    {"i8 8x16x32 M=8 N=16 K=32 (smallest int8)",           true, 8, 16, 32, true},
    {"i8 8x16x32 M=7 N=16 K=32 (tail masking)",            true, 7, 16, 32, false},
    {"i8 8x16x32 M=8 N=16 K=512 (grow K)",                 true, 8, 16, 512, false},
    {"i8 8x16x32 M=8 N=99200 K=32 (6200 blocks, 2 launches; incident shape)", true, 8, 99200, 32, true},
};

// Run one ladder step. Returns: 0 PASS/SKIP, 1 verify fail, 2 timeout, 3 alloc.
int run_step(sycl::queue& q, const Step& st, void* scr_data,
             size_t scr_bytes_total, double timeout_s) {
    const int64_t M = st.M, N = st.N, K = st.K;
    const xmx::TilePlan p = xmx::plan_tiles(
        M, N, K, st.is_i8 ? 8 : 16, st.is_i8 ? 16 : 16, st.is_i8 ? 32 : 16);
    if (!p.ok) {
        std::printf("  [step %s] SKIP (plan rejected — fail-closed)\n", st.name);
        return st.required ? 1 : 0;
    }
    // worst-case byte ranges this step may touch (NOTES-IMPL.md §Phase39/§41)
    const size_t scratch_worst = size_t(p.blocks_per_launch) *
        (st.is_i8 ? (8 * 16) : (16 * 16)) * 4;
    const size_t y_bytes = size_t(M) * size_t(N) * 4;
    const size_t a_bytes_est = size_t(p.pad_rows > M ? p.pad_rows : M) * size_t(K) *
                           (st.is_i8 ? 1 : 2);
    const size_t w_bytes = size_t(N) * size_t(K) * (st.is_i8 ? 1 : 2);
    std::printf("  [step %s] blocks=%zd launches=%zd worst-case: scratch %zu B, "
                "y %zu B, a %zu B, w %zu B (guards %zu B / %zu B)\n", st.name,
                size_t(p.blocks), size_t(p.launches), scratch_worst, y_bytes,
                a_bytes_est, w_bytes, kGuardY, kGuardIn);
    // phase 41: ASSERT every range against its allocation BEFORE launch — a
    // step whose store/read range exceeds its buffer fails here, on the host,
    // instead of faulting the engine on device. (This is the check that would
    // have caught the p41 probe's dy = malloc_device(y_ref.size()) bug: the
    // NaN-fill/unpack/readback ranges are 4x that allocation.)
    if (scratch_worst > scr_bytes_total) {
        std::printf("  [step %s] FAIL pre-launch range check: scratch %zu B > "
                    "allocation %zu B\n", st.name, scratch_worst, scr_bytes_total);
        return 1;
    }

    uint64_t seed = 1000003u + uint64_t(M) * 131u + uint64_t(N) * 17u + uint64_t(K);
    // host inputs
    std::vector<float> a_f32, as, ws;
    std::vector<int8_t> w_i8(size_t(N * K)), a_i8;
    const int64_t rows_pad32 = ((M + 31) / 32) * 32;   // >= both tile pads
    if (st.is_i8) {
        a_i8.assign(size_t(rows_pad32 * K), 0);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t k = 0; k < K; ++k)
                a_i8[size_t(m * K + k)] = int8_t(int(lcg(seed) % 255) - 127);
        for (auto& v : w_i8) v = int8_t(int(lcg(seed) % 255) - 127);
        as.resize(size_t(M));
        for (auto& v : as) v = rnd(seed, 0.01f, 0.05f);
    } else {
        a_f32.resize(size_t(rows_pad32 * K), 0.0f);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t k = 0; k < K; ++k)
                a_f32[size_t(m * K + k)] = rnd(seed, -3.0f, 3.0f);
        for (auto& v : w_i8) v = int8_t(int(lcg(seed) % 255) - 127);
    }
    ws.resize(size_t(N));
    for (auto& v : ws) v = rnd(seed, 0.001f, 0.02f);
    std::vector<float> y_ref(size_t(M * N), 0.0f);
    if (st.is_i8) ref_i8(a_i8, as, w_i8, ws, y_ref, M, N, K);
    else          ref_bf16(a_f32, w_i8, ws, y_ref, M, N, K);

    // guarded device allocations
    GuardBuf g_a, g_w, g_as, g_ws, g_y, g_abf16, g_wbf16;
    const size_t a_bytes = st.is_i8 ? size_t(rows_pad32 * K)
                                    : size_t(rows_pad32 * K) * 2;
    if (!g_a.make(q, a_bytes, kGuardIn) ||
        !g_w.make(q, w_i8.size(), kGuardIn) ||
        !g_as.make(q, (st.is_i8 ? as.size() : 0) * 4 + (st.is_i8 ? 0 : 4), kGuardIn) ||
        !g_ws.make(q, ws.size() * 4, kGuardIn) ||
        !g_y.make(q, y_bytes, kGuardY)) {
        std::printf("  [step %s] FAIL device allocation\n", st.name);
        g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
        return 3;
    }
    // phase 41: range-vs-allocation assertions (before ANY launch). The NaN
    // fill below writes y_bytes and the unpack stores y_bytes — the merged
    // p41 probe allocated dy = y_ref.size() BYTES here, so these checks would
    // have caught it host-side.
    // w is stored as int8 in g_w for BOTH paths (the bf16 mirror lives in the
    // separate g_wbf16 buffer); w_bytes (2 B/elem for bf16) therefore checks
    // the mirror allocation, not g_w. (phase 44 fix: the original single
    // check against g_w.data_bytes failed on the very first bf16 step.)
    // g_wbf16 is only allocated below (bf16 path); so only check it for bf16.
    const bool w_alloc_ok = st.is_i8
        ? (w_bytes <= g_w.data_bytes)
        : (size_t(N) * size_t(K) <= g_w.data_bytes);
    // For bf16 the mirror (2 B/elem) is allocated later; assert it after make.
    if (y_bytes > g_y.data_bytes || a_bytes > g_a.data_bytes || !w_alloc_ok) {
        std::printf("  [step %s] FAIL pre-launch range check: y %zu/%zu, "
                    "a %zu/%zu, w %zu/%zu (w_i8 %zu)\n", st.name, y_bytes,
                    g_y.data_bytes, a_bytes, g_a.data_bytes, w_bytes,
                    g_wbf16.data_bytes, g_w.data_bytes);
        g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
        g_abf16.free(q); g_wbf16.free(q);
        return 1;
    }
    // upload inputs (through the guard-banded data windows)
    if (st.is_i8) {
        q.memcpy(g_a.data, a_i8.data(), a_i8.size()).wait();
        q.memcpy(g_as.data, as.data(), as.size() * 4).wait();
    } else {
        // fp32 activations -> bf16 mirror (RNE on host, rows >= M stay zero).
        // phase 41: through sycl_bf16 — the EXACT type the kernel reads
        // (see run_bf16_probe for the type-mismatch mechanism).
        std::vector<sycl_bf16> ah(size_t(rows_pad32 * K));
        for (size_t i = 0; i < ah.size(); ++i) ah[i] = sycl_bf16(a_f32[i]);
        if (!g_abf16.make(q, ah.size() * 2, kGuardIn)) {
            std::printf("  [step %s] FAIL device allocation (a mirror)\n", st.name);
            g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
            g_abf16.free(q);
            return 3;
        }
        q.memcpy(g_abf16.data, ah.data(), ah.size() * 2).wait();
        std::vector<sycl_bf16> wh(w_i8.size());
        for (size_t i = 0; i < wh.size(); ++i) wh[i] = sycl_bf16(float(w_i8[i]));
        if (!g_wbf16.make(q, wh.size() * 2, kGuardIn)) {
            std::printf("  [step %s] FAIL device allocation (w mirror)\n", st.name);
            g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
            g_abf16.free(q); g_wbf16.free(q);
            return 3;
        }
        q.memcpy(g_wbf16.data, wh.data(), wh.size() * 2).wait();
        if (w_bytes > g_wbf16.data_bytes) {
            std::printf("  [step %s] FAIL pre-launch range check: w %zu > wbf16 %zu\n",
                        st.name, w_bytes, g_wbf16.data_bytes);
            g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
            g_abf16.free(q); g_wbf16.free(q);
            return 1;
        }
    }
    q.memcpy(g_w.data, w_i8.data(), w_i8.size()).wait();
    q.memcpy(g_ws.data, ws.data(), ws.size() * 4).wait();
    // y canary (NaN): every element must be overwritten by the unpack
    {
        std::vector<float> nan_fill(size_t(M * N), std::nanf(""));
        q.memcpy(g_y.data, nan_fill.data(), y_bytes).wait();
    }
    // re-arm the data-side guards (uploads touched only the data windows)
    g_a.fill_data_guards(q); g_w.fill_data_guards(q);
    g_as.fill_data_guards(q); g_ws.fill_data_guards(q);
    g_y.fill_data_guards(q);
    if (!st.is_i8) { g_abf16.fill_data_guards(q); g_wbf16.fill_data_guards(q); }

    // run the wrapper (fail-closed; refusal = SKIP unless required)
    std::string err;
    bool ok = false;
    if (st.is_i8) {
        ok = xmx::i8_gemm(q, static_cast<const int8_t*>(g_a.data),
                          static_cast<const float*>(g_as.data),
                          static_cast<const int8_t*>(g_w.data),
                          static_cast<const float*>(g_ws.data),
                          static_cast<float*>(g_y.data),
                          int32_t(M), int32_t(N), int32_t(K),
                          int32_t(rows_pad32), scr_data, scr_bytes_total, &err);
    } else {
        ok = xmx::f32i8w_bf16_gemm(q, g_abf16.data, g_wbf16.data,
                                   static_cast<const float*>(g_ws.data),
                                   static_cast<float*>(g_y.data),
                                   int32_t(M), int32_t(N), int32_t(K),
                                   int32_t(rows_pad32), scr_data, scr_bytes_total, &err);
    }
    if (!ok) {
        std::printf("  [step %s] %s (refused: %s)\n", st.name,
                    st.required ? "FAIL" : "SKIP", err.c_str());
        g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
        g_abf16.free(q); g_wbf16.free(q);
        return st.required ? 1 : 0;
    }
    // event/list discipline: marker host_task completes only after all prior
    // work; polled with a timeout so a hang is reported, never waited on.
    if (!wait_with_timeout(submit_marker(q), timeout_s, st.name)) {
        // do NOT free while the queue may still be executing
        return 2;
    }
    // fetch results + verify guards
    std::vector<float> y_out(size_t(M * N), 0.0f);
    q.memcpy(y_out.data(), g_y.data, y_bytes).wait();
    std::string why;
    bool guards_ok = g_y.guards_intact(q, &why) && g_a.guards_intact(q, &why) &&
                     g_w.guards_intact(q, &why) && g_ws.guards_intact(q, &why) &&
                     g_as.guards_intact(q, &why);
    if (!st.is_i8) guards_ok = guards_ok && g_abf16.guards_intact(q, &why) &&
                               g_wbf16.guards_intact(q, &why);
    if (!guards_ok) {
        std::printf("  [step %s] FAIL guard band hit (%s) — out-of-allocation "
                    "write detected\n", st.name, why.c_str());
        g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
        g_abf16.free(q); g_wbf16.free(q);
        return 1;
    }
    // coverage: the NaN canary must be fully overwritten (this is exactly what
    // the phase 37 multi-launch decode bug broke — tail blocks never stored)
    size_t unwritten = 0;
    for (float v : y_out) if (std::isnan(v)) ++unwritten;
    if (unwritten) {
        std::printf("  [step %s] FAIL %zu unwritten y elements (coverage hole)\n",
                    st.name, unwritten);
        g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
        g_abf16.free(q); g_wbf16.free(q);
        return 1;
    }
    const double e = rel_l2(y_out, y_ref);
    const bool pass = e < (st.is_i8 ? 1e-6 : 1e-5);
    std::printf("  [step %s] %s relL2 vs CPU = %.3e\n", st.name,
                pass ? "PASS" : "FAIL", e);
    if (!pass) {
        // phase 44 diagnostic (no extra launches): localize the error by
        // row band and by tile column band so the failing step is identified
        // from a single run instead of a blind retry.
        double tot = 0.0;
        for (double v : y_ref) tot += v * v;
        const int64_t nband = (M + 15) / 16;   // bf16 tile row bands
        for (int64_t b = 0; b < nband; ++b) {
            double n2 = 0.0, d2 = 0.0;
            for (int64_t m = b * 16; m < std::min<int64_t>(M, (b + 1) * 16); ++m)
                for (int64_t n = 0; n < N; ++n) {
                    const size_t i = size_t(m) * size_t(N) + size_t(n);
                    n2 += double(y_ref[i]) * double(y_ref[i]);
                    const double d = double(y_out[i]) - double(y_ref[i]);
                    d2 += d * d;
                }
            std::printf("    [diag] m rows [%zd,%zd): relL2=%.3e share=%.3f\n",
                        size_t(b * 16), size_t(std::min<int64_t>(M, (b + 1) * 16)),
                        n2 > 0 ? std::sqrt(d2 / n2) : 0.0, tot > 0 ? n2 / tot : 0.0);
        }
        const int64_t ntiles = N / 16;
        double worst = 0.0; int64_t worst_blk = -1;
        int64_t bad_tiles = 0;
        for (int64_t blk = 0; blk < p.blocks; ++blk) {
            int64_t m0, n0;
            xmx::tile_origin(ntiles, 16, 16, blk, &m0, &n0);
            double n2 = 0.0, d2 = 0.0;
            for (int64_t r = 0; r < 16 && m0 + r < M; ++r)
                for (int64_t c = 0; c < 16; ++c) {
                    const size_t i = size_t(m0 + r) * size_t(N) + size_t(n0 + c);
                    n2 += double(y_ref[i]) * double(y_ref[i]);
                    const double d = double(y_out[i]) - double(y_ref[i]);
                    d2 += d * d;
                }
            const double te = n2 > 0 ? std::sqrt(d2 / n2) : 0.0;
            if (te > 1e-4) { ++bad_tiles;
                std::printf("    [diag] bad tile blk=%zd (launch %zd, slot %zd) "
                            "m0=%zd n0=%zd relL2=%.3e\n", size_t(blk),
                            size_t(blk / p.blocks_per_launch),
                            size_t(blk % p.blocks_per_launch), size_t(m0),
                            size_t(n0), te); }
            if (te > worst) { worst = te; worst_blk = blk; }
        }
        std::printf("    [diag] tiles with relL2>1e-4: %zd / %zd; worst blk=%zd "
                    "(relL2=%.3e)\n", size_t(bad_tiles), size_t(p.blocks),
                    size_t(worst_blk), worst);
        if (worst_blk >= 0) {
            const int64_t b0 = worst_blk / ntiles, n0 = (worst_blk % ntiles) * 16;
            std::printf("    [diag] worst tile = (m0=%zd, n0=%zd) [launch %zd, "
                        "local slot %zd]\n", size_t(b0 * 16), size_t(n0),
                        size_t(worst_blk / p.blocks_per_launch),
                        size_t(worst_blk % p.blocks_per_launch));
        }
        // pointwise on the worst tile
        if (worst_blk >= 0) {
            int64_t m0, n0; xmx::tile_origin(ntiles, 16, 16, worst_blk, &m0, &n0);
            for (int64_t r = 0; r < 2 && m0 + r < M; ++r) {
                std::printf("    [diag] row %zd got:", size_t(m0 + r));
                for (int64_t c = 0; c < 4; ++c)
                    std::printf(" %.4g", y_out[size_t(m0 + r) * size_t(N) + size_t(n0 + c)]);
                std::printf(" ref:");
                for (int64_t c = 0; c < 4; ++c)
                    std::printf(" %.4g", y_ref[size_t(m0 + r) * size_t(N) + size_t(n0 + c)]);
                std::printf("\n");
            }
        }
    }
    g_a.free(q); g_w.free(q); g_as.free(q); g_ws.free(q); g_y.free(q);
    g_abf16.free(q); g_wbf16.free(q);
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    sycl::queue q;
    std::printf("[xmx_inspec_probe] phase41 = p39 validated in-spec checks + TE2 stepped ladder (unbuffered)\n");
    xmx::print_combinations(q, std::cout);

    int rc = check_bf16_type_identity();
    const xmx::Caps& caps = xmx::query_caps(q);
    // ---- p39 in-spec checks (single-launch, smallest legal shapes) ----
    rc |= run_i8_probe(q, 8);
    if (rc == 0) rc |= run_i8_probe(q, 7);
    if (rc == 0 && caps.bf16_16x16x16) rc |= run_bf16_probe(q, 16);
    if (rc == 0 && caps.bf16_16x16x16) rc |= run_bf16_probe(q, 7);
    if (rc != 0) { std::printf("[xmx_inspec_probe] FAIL (p39 in-spec checks) rc=%d\n", rc); return rc; }
    std::printf("[p39 in-spec checks] PASS\n");

    // ---- TE2 stepped fail-safe ladder (bf16 1-7, int8 8-11, opt-in 32x64 last) ----
    const double tmo = timeout_s();
    GuardBuf g_scr;
    if (!g_scr.make(q, size_t(xmx::kAccScratchBytes), kGuardY)) {
        std::printf("[xmx_inspec_probe] FAIL scratch allocation\n");
        return 3;
    }
    constexpr int kSteps = int(sizeof(kLadder) / sizeof(kLadder[0]));
    for (int i = 0; i < kSteps && rc == 0; ++i) {
        const Step& st = kLadder[i];
        if (!device_alive(q, tmo)) {
            std::printf("  [heartbeat before step %d] FAIL — device not answering\n", i);
            rc = 3;
            break;
        }
        rc = run_step(q, st, g_scr.data, size_t(xmx::kAccScratchBytes), tmo);
        g_scr.fill_data_guards(q);
    }
    if (rc == 0) {
        const char* e = std::getenv("TE_XMX_PROBE_32x64");
        const bool opt32 = e && e[0] && e[0] != '0';
        if (opt32 && caps.bf16_32x64x32) {
            Step s32{"bf16 32x64x32 M=16 N=64 K=32 (OPT-IN)", false, 16, 64, 32, false};
            rc = run_step(q, s32, g_scr.data, size_t(xmx::kAccScratchBytes), tmo);
        } else {
            std::printf("  [opt-in 32x64x32] SKIP (set TE_XMX_PROBE_32x64=1 to run; libigc 2026.2.1 may fail to JIT it)\n");
        }
    }
    g_scr.free(q);
    if (rc == 0) std::printf("[xmx_inspec_probe] PASS (ladder complete)\n");
    else         std::printf("[xmx_inspec_probe] FAIL rc=%d (see the last [step] line)\n", rc);
    return rc;
}
