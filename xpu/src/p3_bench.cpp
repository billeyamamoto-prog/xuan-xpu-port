// xuan → Intel XPU phase-3 driver (standalone, no torch).
//   adaln-check   | adaln-bench
//   prologue-check| prologue-bench
//   attn-check    | attn-bench          (naive SYCL kernel: dense bf16 attention parity vs ref)
//   block-check   | block-bench         (complete single H3 block forward, real block-0 weights)
// SPDX-License-Identifier: Apache-2.0
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "xpu_i8_gemm.cpp"
#include "fused_prologue_esimd.cpp"
#include "adaln_xpu.cpp"
#include "attn_dense_sycl.cpp"
#include "attn_flash_sycl.cpp"
#include "attn_dense_fast.cpp"
#include "attn_dense_fast32.cpp"
#include "attn_omni_bridge.cpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace xuan_xpu;
using bf16 = sycl::ext::oneapi::bfloat16;

static int p3_attn_impl() {
    const char* e = std::getenv("P3_ATTN");
    if (!e) return 0;
    if (std::strcmp(e, "fast") == 0) return 1;
    if (std::strcmp(e, "fast32") == 0) return 2;
    if (std::strcmp(e, "omni") == 0) return 3;   // omni lgrf_sdp sidecar (dlopen runtime) + layout gather
    return 0;
}
static void launch_attn_dispatch(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D, float scale, int32_t qs, sycl::queue* q) {
    const int impl = p3_attn_impl();
    if (impl == 1) launch_attn_dense_fast(qkv, out, S, H, D, scale, qs, q);
    else if (impl == 2) launch_attn_dense_fast32(qkv, out, S, H, D, scale, qs, q);
    else if (impl == 3) {
        // omni sidecar only exact when S % 16 == 0 (its boundary mask is per-16
        // group); fall back to our native v1 kernel otherwise.
        if (((S % 16) == 0) && (D == 128) && (qs == 0 || qs < S)) {
            if (launch_attn_omni(qkv, out, S, H, D, scale, qs, q) == 0) return;
            std::fprintf(stderr, "[attn] omni sidecar failed (%s); fallback to v1\n", omni_sdp_error());
        }
        launch_attn_dense_fast(qkv, out, S, H, D, scale, qs, q);
    }
    else launch_attn_dense_wmma(qkv, out, S, H, D, scale, qs, q);
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void readfile(const std::string& p, void* dst, size_t n) { FILE* f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(3); } size_t r = fread(dst, 1, n, f); (void)r; fclose(f); }
static void writefile(const std::string& p, const void* src, size_t n) { FILE* f = fopen(p.c_str(), "wb"); fwrite(src, 1, n, f); fclose(f); }
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) { double num = 0, den = 0; for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - (double)b[i]; num += d * d; den += (double)a[i] * (double)a[i]; } return den > 0 ? std::sqrt(num / den) : 0.0; }
static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) { float m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i])); return m; }
template <typename T> static T* dmalloc(sycl::queue& q, size_t n) { return sycl::malloc_device<T>(n, q); }
static void h2d(sycl::queue& q, void* dst, const void* src, size_t bytes) { q.memcpy(dst, src, bytes).wait(); }
static void d2h(sycl::queue& q, void* dst, const void* src, size_t bytes) { q.memcpy(dst, src, bytes).wait(); }
static std::vector<uint16_t> load_bf16(const std::string& p, size_t n) { std::vector<uint16_t> h(n); readfile(p, h.data(), n * 2); return h; }
static std::vector<float> load_f32(const std::string& p, size_t n) { std::vector<float> h(n); readfile(p, h.data(), n * 4); return h; }
static std::vector<int8_t> load_i8(const std::string& p, size_t n) { std::vector<int8_t> h(n); readfile(p, h.data(), n); return h; }
static std::vector<float> bf16_to_f32v(const std::vector<uint16_t>& v) { std::vector<float> o(v.size()); for (size_t i = 0; i < v.size(); ++i) { uint32_t u = (uint32_t)v[i] << 16; float f; memcpy(&f, &u, 4); o[i] = f; } return o; }
static std::vector<uint16_t> f32_to_bf16v(const std::vector<float>& v) { std::vector<uint16_t> o(v.size()); for (size_t i = 0; i < v.size(); ++i) { uint32_t u; memcpy(&u, &v[i], 4); o[i] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); } return o; }
static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static float f16_to_f32_ref(uint16_t h) { const float sign = (h & 0x8000) ? -1.0f : 1.0f; const uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff; float v; if (exp == 0) v = (float)man * 5.960464477539063e-8f; else if (exp == 31) v = man ? NAN : INFINITY; else { uint32_t u = ((exp + 112) << 23) | (man << 13); memcpy(&v, &u, 4); } return sign * v; }

// ---------------------------------------------------------------------------
// AdaLN (curve-form): inline sequence of the 3 simple kernels (lookup / f16 GEMV /
// split6).  Called directly in this TU (found reliable on B70; the wrapper in
// adaln_xpu.cpp showed sporadic garbage at M=2,N=96768 with the same code).
// ---------------------------------------------------------------------------
static std::vector<int32_t> expand_mod_rows(const std::vector<int32_t>& seg, int64_t S) {
    std::vector<int32_t> r(S, -1);
    for (size_t i = 0; i + 2 < seg.size(); i += 3)
        for (int32_t j = seg[i]; j < seg[i + 1] && j < S; ++j) r[j] = seg[i + 2];
    return r;
}
static int cmd_adaln(const std::string& D, sycl::queue& q) {
    const int M = 2, KD = 8, GRID = 1025, N = 96768, HIDDEN = 5376;
    auto tvals = load_f32(D + "/b0_tvals.f32", M);
    auto ttable = load_f32(D + "/b0_ttable.f32", GRID * KD);
    std::vector<uint16_t> aw((size_t)N * KD), ab(N);
    readfile(D + "/b0_adaln_w.f16", aw.data(), aw.size() * 2); readfile(D + "/b0_adaln_b.f16", ab.data(), ab.size() * 2);
    float *dt = dmalloc<float>(q, M), *dtable = dmalloc<float>(q, GRID * KD), *draw = dmalloc<float>(q, M * N);
    uint16_t *dw = dmalloc<uint16_t>(q, (size_t)N * KD), *db = dmalloc<uint16_t>(q, N);
    h2d(q, dt, tvals.data(), M * 4); h2d(q, dtable, ttable.data(), GRID * KD * 4);
    h2d(q, dw, aw.data(), aw.size() * 2); h2d(q, db, ab.data(), ab.size() * 2);
    bf16* dm6[6]; for (int i = 0; i < 6; ++i) dm6[i] = dmalloc<bf16>(q, (size_t)M * 3 * HIDDEN);
    float* te = dmalloc<float>(q, M * KD);
    adaln_curve_lookup(dt, dtable, te, M, KD, GRID, q); q.wait();
    adaln_linear_f16(te, dw, db, draw, M, N, KD, q); q.wait();
    adaln_split6(draw, dm6, M * 3, HIDDEN, q); q.wait();
    std::vector<float> raw((size_t)M * N); d2h(q, raw.data(), draw, raw.size() * 4);
    std::vector<std::vector<float>> m6f(6);
    for (int i = 0; i < 6; ++i) { std::vector<uint16_t> hb((size_t)M * 3 * HIDDEN); d2h(q, hb.data(), dm6[i], hb.size() * 2); m6f[i] = bf16_to_f32v(hb); }
    std::vector<float> temb(M * KD);
    for (int m = 0; m < M; ++m) {
        float tv = std::fmin(std::fmax(tvals[m], 0.0f), 1.0f);
        float pos = tv * (GRID - 1); int i0 = (int)std::floor(pos); if (i0 > GRID - 2) i0 = GRID - 2; float fr = pos - i0;
        for (int k = 0; k < KD; ++k) temb[m * KD + k] = ttable[i0 * KD + k] + (ttable[(i0 + 1) * KD + k] - ttable[i0 * KD + k]) * fr;
    }
    std::vector<double> refraw((size_t)M * N);
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) { double a = f16_to_f32_ref(ab[n]); for (int k = 0; k < KD; ++k) a += (double)temb[m * KD + k] * f16_to_f32_ref(aw[(size_t)n * KD + k]); refraw[(size_t)m * N + n] = a; }
    std::vector<float> refrawf(refraw.begin(), refraw.end());
    printf("[adaln-check] curve lookup+linear (f32 out vs fp64 ref): relL2=%.4e maxabs=%.4e\n", rel_l2(refrawf, raw), max_abs_diff(refrawf, raw));
    double worst = 0;
    for (int c = 0; c < 6; ++c) {
        std::vector<float> ref6((size_t)M * 3 * HIDDEN);
        for (int r = 0; r < M * 3; ++r) for (int col = 0; col < HIDDEN; ++col) ref6[r * HIDDEN + col] = raw[(r * 6 + c) * HIDDEN + col];
        std::vector<uint16_t> ref6b = f32_to_bf16v(ref6);
        worst = std::max(worst, (double)rel_l2(bf16_to_f32v(ref6b), m6f[c]));
    }
    printf("[adaln-check] split6 -> bf16 tables relL2(max over 6) = %.4e\n", worst);
    // per-row modulation table for the block (mod_row r: m = r/3, tag = r%3)
    std::vector<double> ts;
    for (int i = 0; i < 20; ++i) { double t0 = now_ms();
        adaln_curve_lookup(dt, dtable, te, M, KD, GRID, q); q.wait();
        adaln_linear_f16(te, dw, db, draw, M, N, KD, q); q.wait();
        adaln_split6(draw, dm6, M * 3, HIDDEN, q); q.wait();
        ts.push_back(now_ms() - t0); }
    std::sort(ts.begin(), ts.end());
    printf("[adaln-bench] M=%d curve+GEMV+split median=%.4f ms\n", M, ts[ts.size() / 2]);
    return 0;
}

// ---------------------------------------------------------------------------
// fused prologue checks/bench (ESIMD kernels in fused_prologue_esimd.cpp)
// ---------------------------------------------------------------------------
static void cpu_convrot_rows(const std::vector<float>& v, int K, int G, std::vector<int8_t>& q, std::vector<float>& sc) {
    int M = v.size() / K; q.resize(v.size()); sc.resize(M);
    std::vector<float> tmp(K);
    const float s = 1.f / std::sqrt((float)G);
    for (int m = 0; m < M; ++m) {
        float mx = 0;
        for (int g = 0; g < K; g += G) {
            for (int i = 0; i < G; ++i) tmp[g + i] = v[m * K + g + i];
            for (int st = 1; st < G; st *= 4)
                for (int base = 0; base < G; base += 4 * st) for (int j = 0; j < st; ++j) {
                    float a0 = tmp[g+base+j], a1 = tmp[g+base+st+j], a2 = tmp[g+base+2*st+j], a3 = tmp[g+base+3*st+j];
                    tmp[g+base+j] = a0+a1+a2-a3; tmp[g+base+st+j] = a0+a1-a2+a3; tmp[g+base+2*st+j] = a0-a1+a2+a3; tmp[g+base+3*st+j] = -a0+a1+a2+a3;
                }
            for (int i = 0; i < G; ++i) { tmp[g+i] *= s; mx = std::fmax(mx, std::fabs(tmp[g+i])); }
        }
        float scale = std::fmax(mx / 127.f, 1e-30f); sc[m] = scale;
        for (int i = 0; i < K; ++i) { float x = std::nearbyint(tmp[i] / scale); x = std::fmin(std::fmax(x, -127.f), 127.f); q[m*K+i] = (int8_t)(int)x; }
    }
}
static int cmd_prologue_check(sycl::queue& q) {
    const int S = 8, K = 1024, G = 256;
    std::vector<uint16_t> xh(S * K), nwh(K), sh(3 * K), sch(3 * K);
    for (auto& v : xh) v = f32_to_bf16v({((rand() % 2000) - 1000) / 1000.0f})[0];
    for (auto& v : nwh) v = f32_to_bf16v({0.5f + (rand() % 1000) / 1000.0f})[0];
    for (auto& v : sh) v = f32_to_bf16v({((rand() % 1000) - 500) / 1000.0f})[0];
    for (auto& v : sch) v = f32_to_bf16v({((rand() % 1000) - 500) / 1000.0f})[0];
    std::vector<int32_t> mr(S); for (int i = 0; i < S; ++i) mr[i] = i % 3;
    bf16 *dx = dmalloc<bf16>(q, S * K), *dnw = dmalloc<bf16>(q, K), *dsh = dmalloc<bf16>(q, 3 * K), *dsc = dmalloc<bf16>(q, 3 * K);
    int8_t* dq = dmalloc<int8_t>(q, S * K); float* ds = dmalloc<float>(q, S); int32_t* dmr = dmalloc<int32_t>(q, S);
    h2d(q, dx, xh.data(), S * K * 2); h2d(q, dnw, nwh.data(), K * 2); h2d(q, dsh, sh.data(), 3 * K * 2); h2d(q, dsc, sch.data(), 3 * K * 2); h2d(q, dmr, mr.data(), S * 4);
    launch_fused_rmsnorm_mod_convrot_quant_i8(dx, dnw, dsh, dsc, dmr, dq, ds, S, K, G, 1e-5f, &q);
    std::vector<int8_t> hq(S * K); std::vector<float> hs(S); d2h(q, hq.data(), dq, S * K); d2h(q, hs.data(), ds, S * 4);
    auto xf = bf16_to_f32v(xh), nwf = bf16_to_f32v(nwh), shf = bf16_to_f32v(sh), scf = bf16_to_f32v(sch);
    std::vector<float> modv(S * K);
    for (int s = 0; s < S; ++s) {
        float sq = 0; for (int i = 0; i < K; ++i) sq += xf[s*K+i]*xf[s*K+i];
        float rstd = 1.f / std::sqrt(sq / K + 1e-5f);
        for (int i = 0; i < K; ++i) { float h = xf[s*K+i]*rstd*nwf[i]; h = h * (1.f + scf[mr[s]*K+i]) + shf[mr[s]*K+i]; modv[s*K+i] = h; }
    }
    std::vector<int8_t> rq; std::vector<float> rs; cpu_convrot_rows(modv, K, G, rq, rs);
    int diff = 0; double srel = 0; for (int i = 0; i < S * K; ++i) diff += (rq[i] != hq[i]);
    for (int i = 0; i < S; ++i) srel = std::max(srel, (double)std::fabs(hs[i] - rs[i]) / rs[i]);
    printf("[prologue-check rmsnorm+mod] S=%d K=%d G=%d differing=%d/%d scale max rel err=%.3e\n", S, K, G, diff, S * K, srel);
    const int FFN = 1024;
    std::vector<uint16_t> fh(S * 2 * FFN); for (auto& v : fh) v = f32_to_bf16v({((rand() % 2000) - 1000) / 1000.0f})[0];
    bf16* dfc = dmalloc<bf16>(q, S * 2 * FFN); int8_t* dq2 = dmalloc<int8_t>(q, S * FFN); float* ds2 = dmalloc<float>(q, S);
    h2d(q, dfc, fh.data(), S * 2 * FFN * 2);
    launch_fused_swiglu_convrot_quant_i8(dfc, dq2, ds2, S, FFN, 256, &q);
    std::vector<int8_t> hq2(S * FFN); std::vector<float> hs2(S); d2h(q, hq2.data(), dq2, S * FFN); d2h(q, hs2.data(), ds2, S * 4);
    std::vector<float> fhf = bf16_to_f32v(fh), swv(S * FFN);
    for (int s = 0; s < S; ++s) for (int i = 0; i < FFN; ++i) swv[s*FFN+i] = silu_f(fhf[s*2*FFN+i]) * fhf[s*2*FFN+FFN+i];
    std::vector<int8_t> rq2; std::vector<float> rs2; cpu_convrot_rows(swv, FFN, 256, rq2, rs2);
    int diff2 = 0; double srel2 = 0; for (int i = 0; i < S * FFN; ++i) diff2 += (rq2[i] != hq2[i]);
    for (int i = 0; i < S; ++i) srel2 = std::max(srel2, (double)std::fabs(hs2[i] - rs2[i]) / rs2[i]);
    printf("[prologue-check swiglu] S=%d K=%d G=256 differing=%d/%d scale max rel err=%.3e\n", FFN, FFN, diff2, S * FFN, srel2);
    // big swiglu check: S=2, K=14336 (the real FFN), G=256
    {
        const int S2 = 2, F2 = 14336;
        std::vector<uint16_t> fs(S2 * 2 * F2); for (auto& v : fs) v = f32_to_bf16v({((rand() % 2000) - 1000) / 1000.0f})[0];
        bf16* dfc3 = dmalloc<bf16>(q, S2 * 2 * F2); int8_t* dq3 = dmalloc<int8_t>(q, S2 * F2); float* ds3 = dmalloc<float>(q, S2);
        h2d(q, dfc3, fs.data(), fs.size() * 2);
        launch_fused_swiglu_convrot_quant_i8(dfc3, dq3, ds3, S2, F2, 256, &q);
        std::vector<int8_t> hq4(S2 * F2); std::vector<float> hs4(S2); d2h(q, hq4.data(), dq3, S2 * F2); d2h(q, hs4.data(), ds3, S2 * 4);
        std::vector<float> ff = bf16_to_f32v(fs), swv2(S2 * F2);
        for (int s = 0; s < S2; ++s) for (int i = 0; i < F2; ++i) swv2[s * F2 + i] = silu_f(ff[s * 2 * F2 + i]) * ff[s * 2 * F2 + F2 + i];
        std::vector<int8_t> rq4; std::vector<float> rs4; cpu_convrot_rows(swv2, F2, 256, rq4, rs4);
        int diff4 = 0; double srel4 = 0; for (int i = 0; i < S2 * F2; ++i) diff4 += (rq4[i] != hq4[i]);
        for (int i = 0; i < S2; ++i) srel4 = std::max(srel4, (double)std::fabs(hs4[i] - rs4[i]) / rs4[i]);
        printf("[prologue-check swiglu-big] S=%d K=%d G=256 differing=%d/%d scale max rel err=%.3e\n", S2, F2, diff4, S2 * F2, srel4);
    }
    // silu + convrot G=64 (AdaLN t-embedding path) with S=4, K=256: compare vs CPU
    {
        const int S4 = 4, K4 = 256;
        std::vector<uint16_t> xs(S4 * K4); for (auto& v : xs) v = f32_to_bf16v({((rand() % 2000) - 1000) / 1000.0f})[0];
        bf16* dxs = dmalloc<bf16>(q, S4 * K4); int8_t* dqs = dmalloc<int8_t>(q, S4 * K4); float* dss = dmalloc<float>(q, S4);
        h2d(q, dxs, xs.data(), S4 * K4 * 2);
        launch_convrot_quant_i8_fused(dxs, dqs, dss, S4, K4, 64, true, &q);
        std::vector<int8_t> hq3(S4 * K4); std::vector<float> hs3(S4); d2h(q, hq3.data(), dqs, S4 * K4); d2h(q, hs3.data(), dss, S4 * 4);
        auto xf3 = bf16_to_f32v(xs); for (auto& v : xf3) v = silu_f(v);
        std::vector<int8_t> rq3; std::vector<float> rs3; cpu_convrot_rows(xf3, K4, 64, rq3, rs3);
        int diff3 = 0; for (int i = 0; i < S4 * K4; ++i) diff3 += (rq3[i] != hq3[i]);
        printf("[prologue-check silu+convrot] S=%d K=%d G=64 differing=%d/%d\n", S4, K4, diff3, S4 * K4);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// dense attention check (naive SYCL kernel) vs CPU/torch reference
// ---------------------------------------------------------------------------
static int cmd_attn_check(const std::string& D, sycl::queue& q, int64_t S) {
    const int64_t HEADS = 56, DIM = 128, INNER = HEADS * DIM;
    // real qkv from the phase-2 dataset (b0_qkv_rope.bf16) if present; else random
    std::vector<uint16_t> qkv((size_t)S * 3 * INNER);
    {
        FILE* f = fopen((D + "/b0_qkv_rope.bf16").c_str(), "rb");
        if (f) { size_t r = fread(qkv.data(), 2, qkv.size(), f); (void)r; fclose(f); } else {
            printf("no b0_qkv_rope.bf16 in %s; using random\n", D.c_str());
            for (auto& v : qkv) v = f32_to_bf16v({((rand() % 2000) - 1000) / 100.0f})[0];
        }
    }
    bf16* dqkv = dmalloc<bf16>(q, qkv.size()); bf16* dout = dmalloc<bf16>(q, (size_t)S * INNER);
    h2d(q, dqkv, qkv.data(), qkv.size() * 2);
    const float scale = 1.0f / std::sqrt((float)DIM);
    launch_attn_dispatch(dqkv, dout, S, HEADS, DIM, scale, 0, &q); q.wait();
    std::vector<uint16_t> ho((size_t)S * INNER); d2h(q, ho.data(), dout, ho.size() * 2);
    writefile("/tmp/xuan-xpu-p3/out_attn.bf16", ho.data(), ho.size() * 2);
    // CPU fp32 reference (naive, O(S^2)): compare first row-block to keep it fast
    auto qf = bf16_to_f32v(qkv);
    auto of = bf16_to_f32v(ho);
    const int64_t nr = std::min<int64_t>(S, 8);
    std::vector<float> ref(nr * INNER), got(nr * INNER);
    for (int64_t s = 0; s < nr; ++s) {
        for (int64_t h = 0; h < HEADS; ++h) {
            std::vector<float> sc((size_t)S);
            float m = -1e30f;
            for (int64_t t = 0; t < S; ++t) {
                float dot = 0; const float* qr = &qf[(s * 3 * INNER) + h * DIM]; const float* kr = &qf[(t * 3 * INNER) + INNER + h * DIM];
                for (int64_t d = 0; d < DIM; ++d) dot += qr[d] * kr[d];
                sc[t] = dot * scale; m = std::max(m, sc[t]);
            }
            float sum = 0; for (int64_t t = 0; t < S; ++t) { sc[t] = std::exp(sc[t] - m); sum += sc[t]; }
            for (int64_t d = 0; d < DIM; ++d) {
                float a = 0; for (int64_t t = 0; t < S; ++t) a += sc[t] * qf[(t * 3 * INNER) + 2 * INNER + h * DIM + d];
                ref[s * INNER + h * DIM + d] = a / sum;
                got[s * INNER + h * DIM + d] = of[s * INNER + h * DIM + d];
            }
        }
    }
    printf("[attn-check] S=%ld heads=%ld D=%ld (naive SYCL dense kernel) vs CPU fp32 ref: relL2=%.4e maxabs=%.3e (first %ld rows)\n", (long)S, (long)HEADS, (long)DIM, rel_l2(ref, got), max_abs_diff(ref, got), (long)nr);
    return 0;
}

static int cmd_attn_bench(const std::string& D, sycl::queue& q, int64_t S) {
    const int64_t HEADS = 56, DIM = 128, INNER = HEADS * DIM;
    (void)D;
    bf16* dqkv = dmalloc<bf16>(q, (size_t)S * 3 * INNER); bf16* dout = dmalloc<bf16>(q, (size_t)S * INNER);
    q.fill(dqkv, (bf16)0.05f, (size_t)S * 3 * INNER); q.wait();
    const float scale = 1.0f / std::sqrt((float)DIM);
    for (int i = 0; i < 2; ++i) launch_attn_dispatch(dqkv, dout, S, HEADS, DIM, scale, 0, &q);
    q.wait();
    std::vector<double> ts;
    for (int i = 0; i < (S > 64 ? 5 : 20); ++i) { double t0 = now_ms(); launch_attn_dispatch(dqkv, dout, S, HEADS, DIM, scale, 0, &q); q.wait(); ts.push_back(now_ms() - t0); }
    std::sort(ts.begin(), ts.end());
    printf("[attn-bench] S=%ld H=%ld D=%ld naive SYCL kernel median=%.4f ms (%.3f TOPS of the S^2 D FLOPs)\n", (long)S, (long)HEADS, (long)DIM, ts[ts.size() / 2], (2.0 * 56.0 * S * S * 128.0 / (ts[ts.size() / 2] * 1e9)));
    return 0;
}

// ---------------------------------------------------------------------------
// QK RMSNorm + split-half RoPE in place on packed qkv [S, 3*inner] bf16 (phase 2 kernel)
// ---------------------------------------------------------------------------
static void launch_qk_rmsnorm_rope_bf16(bf16* qkv, const bf16* q_norm_w, const bf16* k_norm_w,
                                        const float* cos_f, const float* sin_f, int64_t S, int64_t H,
                                        int64_t D, int64_t rot_dim, float eps, sycl::queue& q) {
    const int64_t total = S * 2 * H, half_rot = rot_dim >> 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8873>>(sycl::range<1>((size_t)total), [=](sycl::id<1> id) {
            const int64_t gidx = id[0], s = gidx / (2 * H), qk_h = gidx % (2 * H);
            const bf16* nw = (qk_h >= H) ? k_norm_w : q_norm_w;
            bf16* head = qkv + s * (3 * H * D) + qk_h * D;
            float buf[256]; float sq = 0.0f;
            for (int64_t d = 0; d < D; ++d) { float v = (float)head[d]; buf[d] = v; sq += v * v; }
            const float rstd = 1.0f / sycl::sqrt(sq / (float)D + eps);
            for (int64_t d = 0; d < D; ++d) buf[d] = buf[d] * rstd * (float)nw[d];
            const float* crow = cos_f + s * half_rot; const float* srow = sin_f + s * half_rot;
            for (int64_t j = 0; j < half_rot; ++j) {
                const float x0 = buf[j], x1 = buf[j + half_rot];
                head[j] = (bf16)(x0 * crow[j] - x1 * srow[j]);
                head[j + half_rot] = (bf16)(x0 * srow[j] + x1 * crow[j]);
            }
            for (int64_t d = rot_dim; d < D; ++d) head[d] = (bf16)buf[d];
        });
    });
}
// gated residual: x[m,n] = bf16(x[m,n] + delta[m,n]*gate[mod_row[m], n])
static void gated_residual(const bf16* delta, const bf16* gate_table, const int32_t* mod_row, bf16* x, int64_t M, int64_t N, sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8874>>(sycl::range<2>((size_t)M, (size_t)((N + 7) / 8)), [=](sycl::id<2> id) {
            const int64_t m = id[0], n0 = (int64_t)id[1] * 8; const int32_t mr = mod_row[m]; if (mr < 0) return;
            for (int64_t i = 0; i < 8 && n0 + i < N; ++i) {
                float dv = (float)delta[m * N + n0 + i], gv = (float)gate_table[(int64_t)mr * N + n0 + i], xv = (float)x[m * N + n0 + i];
                x[m * N + n0 + i] = (bf16)(xv + dv * gv);
            }
        });
    });
}

// fp32 helper GEMM used only for the fp32 pipeline cross-check: out[m,n] = sum_k x[m,k]*W[n,k]
// (x bf16, W f32 [N,K]); work-group per (8 rows x 32 cols), tiled K.
static void fp32_gemm(const bf16* x, const float* w, bf16* out, int64_t M, int64_t K, int64_t N, sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8871>>(sycl::range<2>((size_t)M, (size_t)((N + 31) / 32)), [=](sycl::id<2> id) {
            const int64_t m = id[0], nb = id[1];
            float acc[32]; for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
            for (int64_t k = 0; k < K; ++k) { const float xv = (float)x[m * K + k]; for (int j = 0; j < 32 && nb * 32 + j < N; ++j) acc[j] += xv * w[(nb * 32 + j) * K + k]; }
            for (int j = 0; j < 32 && nb * 32 + j < N; ++j) out[m * N + nb * 32 + j] = (bf16)acc[j];
        });
    });
}

// ---------------------------------------------------------------------------
// Complete single H3 block forward.
//  weights: int8 ConvRot rotated (wqkv/wo/wfc1/wfc2 + scales) ; also fp32 dequant copies
//           used only when mode=fp32 (pipeline cross-check without int8 noise).
//  path:
//   AdaLN (curve) -> 6 tables
//   h1 = fused_rmsnorm_mod_convrot(x, n1, shift_msa, scale_msa) -> GEMM wqkv -> qkv
//   qkv = qk_rusnorm_rope_inplace -> dense attention -> attn_out
//   attn_out -> convrot quant -> GEMM wo -> delta -> x += delta*gate_msa
//   h2 = fused_rmsnorm_mod_convrot(x, n2, shift_mlp, scale_mlp) -> GEMM wfc1 -> fc1
//   fc1 -> fused_swiglu_convrot -> GEMM wfc2 -> delta -> x += delta*gate_mlp
// ---------------------------------------------------------------------------
struct BlockBuffers {
    // weights
    int8_t *wqkv, *wo, *wfc1, *wfc2; float *wsqkv, *wso, *wsfc1, *wsfc2;
    float *wqkv_f, *wo_f, *wfc1_f, *wfc2_f;
    bf16 *n1, *n2, *qn, *kn;
    uint16_t *aw, *ab; float *ttable, *tvals; int32_t *seg;
    bf16 *x; // inout [S, HIDDEN]
    float *cos, *sin;
    bf16 *mod6[6]; float *raw_adaln; // raw not needed after split
    int32_t *mod_row;
    bf16 *qkv, *attn, *fc1, *delta; int8_t *qi8; float *qscale; int8_t* qi8_dump; float* qscale_dump; bf16* hscratch;
    int64_t S;
};
static bool check_ok(const std::vector<float>& a) { double s = 0; for (float v : a) { if (!std::isfinite(v)) return false; } for (float v : a) s += v * v; return s > 0; }

static int cmd_block(const std::string& D, sycl::queue& q, int64_t S, const char* mode) {
    const int64_t HIDDEN = 5376, HEADS = 56, DIM = 128, INNER = HEADS * DIM, FFN = 14336;
    const float EPS = 1e-5f;
    BlockBuffers b{};
    b.S = S;
    auto wqkv = load_i8(D + "/b0_wqkv_rot.i8", (size_t)21504 * 5376); auto wsqkv = load_f32(D + "/b0_wqkv_rot_ws.f32", 21504);
    auto wo = load_i8(D + "/b0_wo_rot.i8", (size_t)5376 * 7168); auto wso = load_f32(D + "/b0_wo_rot_ws.f32", 5376);
    auto wfc1 = load_i8(D + "/b0_wfc1_rot.i8", (size_t)28672 * 5376); auto wsfc1 = load_f32(D + "/b0_wfc1_rot_ws.f32", 28672);
    auto wfc2 = load_i8(D + "/b0_wfc2_rot.i8", (size_t)5376 * 14336); auto wsfc2 = load_f32(D + "/b0_wfc2_rot_ws.f32", 5376);
    auto n1 = load_bf16(D + "/b0_norm1.bf16", 5376), n2 = load_bf16(D + "/b0_norm2.bf16", 5376);
    auto qn = load_bf16(D + "/b0_qnorm.bf16", 128), kn = load_bf16(D + "/b0_knorm.bf16", 128);
    std::vector<uint16_t> aw(96768 * 8), ab(96768);
    readfile(D + "/b0_adaln_w.f16", aw.data(), aw.size() * 2); readfile(D + "/b0_adaln_b.f16", ab.data(), ab.size() * 2);
    auto ttable = load_f32(D + "/b0_ttable.f32", 1025 * 8), tvals = load_f32(D + "/b0_tvals.f32", 2);
    auto cosf = load_f32(D + "/b0_cos.f32", S * 48), sinf = load_f32(D + "/b0_sin.f32", S * 48);
    std::vector<int32_t> seg(9); readfile(D + "/b0_seg.i32", seg.data(), (int)seg.size() * 4);
    auto xbf = load_bf16(D + "/b0_x.bf16", S * 5376);
    auto ref = load_f32(D + "/b0_ref_out.f32", S * 5376);

    b.wqkv = dmalloc<int8_t>(q, wqkv.size()); b.wo = dmalloc<int8_t>(q, wo.size()); b.wfc1 = dmalloc<int8_t>(q, wfc1.size()); b.wfc2 = dmalloc<int8_t>(q, wfc2.size());
    b.wsqkv = dmalloc<float>(q, 21504); b.wso = dmalloc<float>(q, 5376); b.wsfc1 = dmalloc<float>(q, 28672); b.wsfc2 = dmalloc<float>(q, 5376);
    h2d(q, b.wqkv, wqkv.data(), wqkv.size()); h2d(q, b.wo, wo.data(), wo.size()); h2d(q, b.wfc1, wfc1.data(), wfc1.size()); h2d(q, b.wfc2, wfc2.data(), wfc2.size());
    h2d(q, b.wsqkv, wsqkv.data(), wsqkv.size() * 4); h2d(q, b.wso, wso.data(), wso.size() * 4); h2d(q, b.wsfc1, wsfc1.data(), wsfc1.size() * 4); h2d(q, b.wsfc2, wsfc2.data(), wsfc2.size() * 4);
    bool fp32mode = (strcmp(mode, "fp32") == 0);
    if (fp32mode) {
        auto fq = load_f32(D + "/b0_wqkv_deq.f32", (size_t)21504 * 5376), fo = load_f32(D + "/b0_wo_deq.f32", (size_t)5376 * 7168);
        auto f1 = load_f32(D + "/b0_wfc1_deq.f32", (size_t)28672 * 5376), f2 = load_f32(D + "/b0_wfc2_deq.f32", (size_t)5376 * 14336);
        b.wqkv_f = dmalloc<float>(q, fq.size()); b.wo_f = dmalloc<float>(q, fo.size()); b.wfc1_f = dmalloc<float>(q, f1.size()); b.wfc2_f = dmalloc<float>(q, f2.size());
        h2d(q, b.wqkv_f, fq.data(), fq.size() * 4); h2d(q, b.wo_f, fo.data(), fo.size() * 4); h2d(q, b.wfc1_f, f1.data(), f1.size() * 4); h2d(q, b.wfc2_f, f2.data(), f2.size() * 4);
    }
    b.n1 = dmalloc<bf16>(q, 5376); b.n2 = dmalloc<bf16>(q, 5376); b.qn = dmalloc<bf16>(q, 128); b.kn = dmalloc<bf16>(q, 128);
    h2d(q, b.n1, n1.data(), n1.size() * 2); h2d(q, b.n2, n2.data(), n2.size() * 2); h2d(q, b.qn, qn.data(), qn.size() * 2); h2d(q, b.kn, kn.data(), kn.size() * 2);
    b.aw = dmalloc<uint16_t>(q, aw.size()); b.ab = dmalloc<uint16_t>(q, 96768); b.ttable = dmalloc<float>(q, 1025 * 8); b.tvals = dmalloc<float>(q, 2);
    h2d(q, b.aw, aw.data(), aw.size() * 2); h2d(q, b.ab, ab.data(), ab.size() * 2); h2d(q, b.ttable, ttable.data(), ttable.size() * 4); h2d(q, b.tvals, tvals.data(), tvals.size() * 4);
    b.cos = dmalloc<float>(q, S * 48); b.sin = dmalloc<float>(q, S * 48); h2d(q, b.cos, cosf.data(), cosf.size() * 4); h2d(q, b.sin, sinf.data(), sinf.size() * 4);
    b.x = dmalloc<bf16>(q, S * 5376); h2d(q, b.x, xbf.data(), xbf.size() * 2);
    for (int i = 0; i < 6; ++i) b.mod6[i] = dmalloc<bf16>(q, (size_t)6 * 5376);
    { auto mr = expand_mod_rows(seg, S); b.mod_row = dmalloc<int32_t>(q, S); h2d(q, b.mod_row, mr.data(), S * 4);
      printf("[block] mod_row: r0=%d r8=%d r32=%d r63=%d\n", mr.empty()?0:mr[0], mr.size()>8?mr[8]:-1, mr.size()>32?mr[32]:-1, mr.empty()?0:mr[S-1]); }
    b.qkv = dmalloc<bf16>(q, S * 3 * INNER); b.attn = dmalloc<bf16>(q, S * INNER); b.fc1 = dmalloc<bf16>(q, S * 2 * FFN);
    b.delta = dmalloc<bf16>(q, S * 5376); b.qi8 = dmalloc<int8_t>(q, S * 21504); b.qscale = dmalloc<float>(q, S); b.hscratch = dmalloc<bf16>(q, S * 14336);
    b.raw_adaln = dmalloc<float>(q, 2 * 96768);  // M * N f32 (M=2, N=96768)
    b.qi8_dump = dmalloc<int8_t>(q, S * 21504); b.qscale_dump = dmalloc<float>(q, S);

    // ---- AdaLN stage (inline, reliable path) ----
    float* te = dmalloc<float>(q, 2 * 8);
    auto run_adaln = [&]() {
        adaln_curve_lookup(b.tvals, b.ttable, te, 2, 8, 1025, q); q.wait();
        adaln_linear_f16(te, b.aw, b.ab, b.raw_adaln, 2, 96768, 8, q); q.wait();
        adaln_split6(b.raw_adaln, b.mod6, 6, 5376, q); q.wait();
    };
    run_adaln();
    bf16* dshift_msa = b.mod6[0]; bf16* dscale_msa = b.mod6[1]; bf16* dgate_msa = b.mod6[2];
    bf16* dshift_mlp = b.mod6[3]; bf16* dscale_mlp = b.mod6[4]; bf16* dgate_mlp = b.mod6[5];
    const float attn_scale = 1.0f / std::sqrt((float)DIM);
    const char* impl = nullptr;

    // one full block pass: fp32mode -> fp32 dequant weights + fp32 GEMMs, but all other
    // stages (RMSNorm/mod prologues, ConvRot quant, attention, QK RoPE, gated residual) XPU kernels.
    auto run_block = [&]() {
        if (!fp32mode) {
            launch_fused_rmsnorm_mod_convrot_quant_i8(b.x, b.n1, dshift_msa, dscale_msa, b.mod_row, b.qi8, b.qscale, S, HIDDEN, 256, EPS, &q);
            q.memcpy(b.qi8_dump, b.qi8, (size_t)S * HIDDEN * 1).wait(); q.memcpy(b.qscale_dump, b.qscale, (size_t)S * 4).wait();
            xpu_i8_gemm_bf16(b.qi8, b.wqkv, b.qscale, b.wsqkv, 0, nullptr, nullptr, b.qkv, S, HIDDEN, 21504, &q, &impl);
        } else {
            // fp32 reference cross-check path: RMSNorm+mod without ConvRot -> fp32 GEMM
            // (use fused kernel with group_size=256 but then no quant; here simply do
            //  fp32 via prologue output? We approximate: use naive RMSNorm+mod -> bf16 kernel.)
            q.submit([&](sycl::handler& h) {
                h.parallel_for<std::integral_constant<int, 8875>>(sycl::range<1>((size_t)S), [=](sycl::id<1> r) {
                    const int64_t s = r[0]; float sq = 0; for (int c = 0; c < HIDDEN; ++c) { float v = (float)b.x[s * HIDDEN + c]; sq += v * v; }
                    const float rstd = 1.0f / sycl::sqrt(sq / (float)HIDDEN + EPS);
                    const int32_t mr = b.mod_row[s];
                    for (int c = 0; c < HIDDEN; ++c) {
                        float v = (float)b.x[s * HIDDEN + c] * rstd * (float)b.n1[c];
                        if (mr >= 0) v = v * (1.0f + (float)dscale_msa[(int64_t)mr * HIDDEN + c]) + (float)dshift_msa[(int64_t)mr * HIDDEN + c];
                        b.hscratch[s * HIDDEN + c] = (bf16)v;  // scratch h1
                    }
                }); });
            fp32_gemm(b.hscratch, b.wqkv_f, b.qkv, S, HIDDEN, 21504, q);
        }
        if (strcmp(mode, "check") == 0) { q.wait(); std::vector<uint16_t> hq(S * 3 * INNER); d2h(q, hq.data(), b.qkv, hq.size() * 2); writefile("/tmp/xuan-xpu-p3/dump_qkv_prerope.bf16", hq.data(), hq.size() * 2); }
        if (strcmp(mode, "fp32") == 0) { q.wait(); std::vector<uint16_t> hq(S * 3 * INNER); d2h(q, hq.data(), b.qkv, hq.size() * 2); writefile("/tmp/xuan-xpu-p3/dump_qkv_prerope_fp32.bf16", hq.data(), hq.size() * 2); }
        launch_qk_rmsnorm_rope_bf16(b.qkv, b.qn, b.kn, b.cos, b.sin, S, HEADS, DIM, 96, EPS, q);
        if (strcmp(mode, "check") == 0) { q.wait(); std::vector<uint16_t> hq(S * 3 * INNER); d2h(q, hq.data(), b.qkv, hq.size() * 2); writefile("/tmp/xuan-xpu-p3/dump_qkv_postrope_afterwait.bf16", hq.data(), hq.size() * 2); }
        launch_attn_dispatch(b.qkv, b.attn, S, HEADS, DIM, attn_scale, 0, &q);
        if (!fp32mode) {
            launch_convrot_quant_i8_fused(b.attn, b.qi8, b.qscale, S, INNER, 256, false, &q);
            xpu_i8_gemm_bf16(b.qi8, b.wo, b.qscale, b.wso, 0, nullptr, nullptr, b.delta, S, INNER, HIDDEN, &q, &impl);
        } else {
            fp32_gemm(b.attn, b.wo_f, b.delta, S, INNER, HIDDEN, q);
        }
        gated_residual(b.delta, dgate_msa, b.mod_row, b.x, S, HIDDEN, q);
        if (strcmp(mode, "check") == 0) {
            q.wait();
            std::vector<uint16_t> hx(S * HIDDEN), hd(S * HIDDEN);
            d2h(q, hx.data(), b.x, hx.size() * 2); d2h(q, hd.data(), b.delta, hd.size() * 2);
            writefile("/tmp/xuan-xpu-p3/dump_x1.bf16", hx.data(), hx.size() * 2);
            writefile("/tmp/xuan-xpu-p3/dump_delta1.bf16", hd.data(), hd.size() * 2);
        }
        if (!fp32mode) {
            launch_fused_rmsnorm_mod_convrot_quant_i8(b.x, b.n2, dshift_mlp, dscale_mlp, b.mod_row, b.qi8, b.qscale, S, HIDDEN, 256, EPS, &q);
            xpu_i8_gemm_bf16(b.qi8, b.wfc1, b.qscale, b.wsfc1, 0, nullptr, nullptr, b.fc1, S, HIDDEN, 28672, &q, &impl);
            if (strcmp(mode, "check") == 0) { q.wait(); std::vector<uint16_t> hf(S * 28672); d2h(q, hf.data(), b.fc1, hf.size() * 2); writefile("/tmp/xuan-xpu-p3/dump_fc1.bf16", hf.data(), hf.size() * 2); }
            launch_fused_swiglu_convrot_quant_i8(b.fc1, b.qi8, b.qscale, S, FFN, 256, &q);
            if (strcmp(mode, "check") == 0) { q.wait(); std::vector<int8_t> hq2(S * FFN); std::vector<float> hq2s(S); d2h(q, hq2.data(), b.qi8, hq2.size()); d2h(q, hq2s.data(), b.qscale, S*4); writefile("/tmp/xuan-xpu-p3/dump_sw_i8.bin", hq2.data(), hq2.size()); writefile("/tmp/xuan-xpu-p3/dump_sw_scale.f32", hq2s.data(), hq2s.size()*4); }
            xpu_i8_gemm_bf16(b.qi8, b.wfc2, b.qscale, b.wsfc2, 0, nullptr, nullptr, b.delta, S, FFN, HIDDEN, &q, &impl);
        } else {
            q.submit([&](sycl::handler& h) {
                h.parallel_for<std::integral_constant<int, 8876>>(sycl::range<1>((size_t)S), [=](sycl::id<1> r) {
                    const int64_t s = r[0]; float sq = 0; for (int c = 0; c < HIDDEN; ++c) { float v = (float)b.x[s * HIDDEN + c]; sq += v * v; }
                    const float rstd = 1.0f / sycl::sqrt(sq / (float)HIDDEN + EPS);
                    const int32_t mr = b.mod_row[s];
                    for (int c = 0; c < HIDDEN; ++c) {
                        float v = (float)b.x[s * HIDDEN + c] * rstd * (float)b.n2[c];
                        if (mr >= 0) v = v * (1.0f + (float)dscale_mlp[(int64_t)mr * HIDDEN + c]) + (float)dshift_mlp[(int64_t)mr * HIDDEN + c];
                        b.hscratch[s * HIDDEN + c] = (bf16)v;  // scratch h2
                    }
                }); });
            fp32_gemm(b.hscratch, b.wfc1_f, b.delta, S, HIDDEN, 28672, q);
            q.submit([&](sycl::handler& h) {
                h.parallel_for<std::integral_constant<int, 8877>>(sycl::range<1>((size_t)S * FFN), [=](sycl::id<1> i) {
                    const int64_t r = i[0] / FFN, j = i[0] % FFN; float g = (float)b.delta[r * 28672 + j], u = (float)b.delta[r * 28672 + FFN + j];
                    b.hscratch[r * FFN + j] = (bf16)(silu_f(g) * u);   // swiglu scratch [S, FFN]
                }); });
            fp32_gemm(b.hscratch, b.wfc2_f, b.delta, S, FFN, HIDDEN, q);
        }
        gated_residual(b.delta, dgate_mlp, b.mod_row, b.x, S, HIDDEN, q);
        q.wait();
        if (strcmp(mode, "check") == 0) {
            std::vector<uint16_t> hx(S * HIDDEN), hd(S * HIDDEN);
            d2h(q, hx.data(), b.x, hx.size() * 2); d2h(q, hd.data(), b.delta, hd.size() * 2);
            writefile("/tmp/xuan-xpu-p3/dump_x2.bf16", hx.data(), hx.size() * 2);
            writefile("/tmp/xuan-xpu-p3/dump_delta2.bf16", hd.data(), hd.size() * 2);
        }
    };
    if (strcmp(mode, "check") == 0 || strcmp(mode, "dump") == 0) {
        run_block();
        std::vector<uint16_t> hx(S * HIDDEN); d2h(q, hx.data(), b.x, hx.size() * 2);
        auto got = bf16_to_f32v(hx);
        printf("[block-check] S=%ld mode=%s full XPU block vs fp32 reference (torch): relL2=%.4e maxabs=%.4e\n", (long)S, mode, rel_l2(ref, got), max_abs_diff(ref, got));
        writefile("/tmp/xuan-xpu-p3/out_block.bf16", hx.data(), hx.size() * 2);
        { std::vector<int8_t> hd(S * 21504); std::vector<float> hsd(S); d2h(q, hd.data(), b.qi8_dump, hd.size()); d2h(q, hsd.data(), b.qscale_dump, hsd.size()*4);
          writefile("/tmp/xuan-xpu-p3/dump_qi8.bin", hd.data(), hd.size()); writefile("/tmp/xuan-xpu-p3/dump_qscale.f32", hsd.data(), hsd.size()*4); }
        {
            std::vector<uint16_t> ha(S * INNER); d2h(q, ha.data(), b.attn, ha.size() * 2);
            writefile("/tmp/xuan-xpu-p3/out_attn.bf16", ha.data(), ha.size() * 2);
            std::vector<uint16_t> hq(S * 3 * INNER); d2h(q, hq.data(), b.qkv, hq.size() * 2);
            writefile("/tmp/xuan-xpu-p3/out_qkv.bf16", hq.data(), hq.size() * 2);
        }
        return 0;
    }
    if (strcmp(mode, "fp32") == 0) {
        run_block();
        { std::vector<uint16_t> ha(S * INNER); d2h(q, ha.data(), b.attn, ha.size() * 2); writefile("/tmp/xuan-xpu-p3/dump_attn_fp32.bf16", ha.data(), ha.size() * 2); }
        std::vector<uint16_t> hx(S * HIDDEN); d2h(q, hx.data(), b.x, hx.size() * 2);
        auto got = bf16_to_f32v(hx);
        printf("[block-check fp32-pipeline] S=%ld (fp32 dequant weights + fp32 GEMMs; other stages XPU kernels) vs fp32 reference: relL2=%.4e maxabs=%.4e\n", (long)S, rel_l2(ref, got), max_abs_diff(ref, got));
        writefile("/tmp/xuan-xpu-p3/out_block_fp32pipe.bf16", hx.data(), hx.size() * 2);
        return 0;
    }
    if (strcmp(mode, "bench") == 0) {
        for (int i = 0; i < 3; ++i) run_block();
        std::vector<double> ts;
        for (int i = 0; i < 10; ++i) { double t0 = now_ms(); run_block(); ts.push_back(now_ms() - t0); }
        std::sort(ts.begin(), ts.end());
        printf("[block-bench] S=%ld full XPU block (int8 ConvRot path) median=%.4f ms\n", (long)S, ts[ts.size() / 2]);
        // stage timings (synchronous, sum of per-stage medians)
        if (getenv("P3_STAGES")) {
            auto tm = [&](const char* nm, auto fn){ for (int i=0;i<2;++i){ fn(); q.wait(); } std::vector<double> t; for(int i=0;i<7;++i){ double a=now_ms(); fn(); q.wait(); t.push_back(now_ms()-a);} std::sort(t.begin(),t.end()); printf("[stage] %-28s %.4f ms\n", nm, t[t.size()/2]); };
            tm("rmsnorm+mod+qkv GEMM", [&]{ launch_fused_rmsnorm_mod_convrot_quant_i8(b.x, b.n1, dshift_msa, dscale_msa, b.mod_row, b.qi8, b.qscale, S, HIDDEN, 256, EPS, &q); xpu_i8_gemm_bf16(b.qi8, b.wqkv, b.qscale, b.wsqkv, 0, nullptr, nullptr, b.qkv, S, HIDDEN, 21504, &q, &impl); });
            tm("qk rmsnorm+rope", [&]{ launch_qk_rmsnorm_rope_bf16(b.qkv, b.qn, b.kn, b.cos, b.sin, S, HEADS, DIM, 96, EPS, q); });
            tm("dense attention (kernel)", [&]{ launch_attn_dispatch(b.qkv, b.attn, S, HEADS, DIM, attn_scale, 0, &q); });
            tm("attn_out quant+out_proj+res", [&]{ launch_convrot_quant_i8_fused(b.attn, b.qi8, b.qscale, S, INNER, 256, false, &q); xpu_i8_gemm_bf16(b.qi8, b.wo, b.qscale, b.wso, 0, nullptr, nullptr, b.delta, S, INNER, HIDDEN, &q, &impl); gated_residual(b.delta, dgate_msa, b.mod_row, b.x, S, HIDDEN, q); });
            tm("norm2+fc1", [&]{ launch_fused_rmsnorm_mod_convrot_quant_i8(b.x, b.n2, dshift_mlp, dscale_mlp, b.mod_row, b.qi8, b.qscale, S, HIDDEN, 256, EPS, &q); xpu_i8_gemm_bf16(b.qi8, b.wfc1, b.qscale, b.wsfc1, 0, nullptr, nullptr, b.fc1, S, HIDDEN, 28672, &q, &impl); });
            tm("swiglu+fc2+res2", [&]{ launch_fused_swiglu_convrot_quant_i8(b.fc1, b.qi8, b.qscale, S, FFN, 256, &q); xpu_i8_gemm_bf16(b.qi8, b.wfc2, b.qscale, b.wsfc2, 0, nullptr, nullptr, b.delta, S, FFN, HIDDEN, &q, &impl); gated_residual(b.delta, dgate_mlp, b.mod_row, b.x, S, HIDDEN, q); });
            tm("adaln (lookup+gemv+split)", [&]{ run_adaln(); });
        }
        return 0;
    }
    printf("unknown block mode %s\n", mode);
    return 1;
}

// prologue bench at the H3 shapes: rmsnorm+mod(+convrot) [S,5376] G256; swiglu+convrot [S,14336] G256;
// silu+convrot (AdaLN t_emb) [S,5376] G64; convrot (attn_out->out_proj) [S,7168] G256.
static int cmd_prologue_bench(sycl::queue& q, int64_t S) {
    const int64_t H = 5376, F = 14336, INNER = 7168;
    bf16 *dx = dmalloc<bf16>(q, S * H), *dnw = dmalloc<bf16>(q, H), *dsh = dmalloc<bf16>(q, 6 * H), *dsc = dmalloc<bf16>(q, 6 * H);
    int8_t *dq = dmalloc<int8_t>(q, S * F), *dq2 = dmalloc<int8_t>(q, S * INNER); float *ds = dmalloc<float>(q, S), *ds2 = dmalloc<float>(q, S);
    int32_t* dmr = dmalloc<int32_t>(q, S); bf16* dfc = dmalloc<bf16>(q, S * 2 * F); bf16* dattn = dmalloc<bf16>(q, S * INNER);
    q.fill(dx, (bf16)0.5f, S * H); q.fill(dnw, (bf16)1.0f, H); q.fill(dsh, (bf16)0.0f, 6 * H); q.fill(dsc, (bf16)0.0f, 6 * H); q.fill(dfc, (bf16)0.5f, S * 2 * F); q.fill(dattn, (bf16)0.5f, S * INNER);
    { std::vector<int32_t> mr(S); for (int64_t i = 0; i < S; ++i) mr[i] = (int32_t)(i % 6); h2d(q, dmr, mr.data(), S * 4); }
    auto bench = [&](const char* name, auto fn, double bytes) {
        for (int i = 0; i < 3; ++i) fn(); q.wait();
        std::vector<double> ts; for (int i = 0; i < 15; ++i) { double t0 = now_ms(); fn(); q.wait(); ts.push_back(now_ms() - t0); }
        std::sort(ts.begin(), ts.end()); double m = ts[ts.size() / 2];
        printf("[prologue-bench] %s S=%ld median=%.4f ms (%.1f GB/s)\n", name, (long)S, m, bytes / (m * 1e6));
    };
    bench("rmsnorm+mod+convrot [S,5376] G256", [&] { launch_fused_rmsnorm_mod_convrot_quant_i8(dx, dnw, dsh, dsc, dmr, dq, ds, S, H, 256, 1e-5f, &q); }, (double)S * H * 3.0);
    bench("swiglu+convrot [S,14336] G256", [&] { launch_fused_swiglu_convrot_quant_i8(dfc, dq, ds, S, F, 256, &q); }, (double)S * F * 4.0);
    bench("silu+convrot [S,5376] G64", [&] { launch_convrot_quant_i8_fused(dx, dq, ds, S, H, 64, true, &q); }, (double)S * H * 3.0);
    bench("convrot [S,7168] G256", [&] { launch_convrot_quant_i8_fused(dattn, dq2, ds2, S, INNER, 256, false, &q); }, (double)S * INNER * 3.0);
    return 0;
}

int main(int argc, char** argv) {
    sycl::queue q{sycl::property::queue::in_order()};
    std::string cmd = argc > 1 ? argv[1] : "help";
    std::string D = getenv("P3_DIR") ? getenv("P3_DIR") : "/tmp/xuan-xpu-p3/real";
    int64_t S = getenv("P3_S") ? atoll(getenv("P3_S")) : 64;
    if (cmd == "help" || cmd == "--help") {
        printf("cmds: adaln-check adaln-bench prologue-check prologue-bench attn-check attn-bench block-check block-fp32 block-bench\n");
        return 0;
    }
    if (cmd == "adaln-check" || cmd == "adaln-bench") return cmd_adaln(D, q);
    if (cmd == "prologue-check") return cmd_prologue_check(q);
    if (cmd == "prologue-bench") return cmd_prologue_bench(q, S);
    if (cmd == "attn-check") return cmd_attn_check(D, q, S);
    if (cmd == "attn-bench") return cmd_attn_bench(D, q, S);
    if (cmd == "block-check") return cmd_block(D, q, S, "check");
    if (cmd == "block-fp32") return cmd_block(D, q, S, "fp32");
    if (cmd == "block-bench") return cmd_block(D, q, S, "bench");
    printf("unknown cmd %s\n", cmd.c_str());
    return 1;
}
