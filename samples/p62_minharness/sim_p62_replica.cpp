// Phase62 CPU replica (B70 CPU, NO queue / NO GPU): scalar emulation of the
// p62 detail_kernels semantics, stage by stage, against ref_kv_projection.
// It exists to validate (a) the stage-level dump ranges the harness will
// print, and (b) the corrected barrier/ordering semantics, BEFORE any GPU run.
//
// Build (B70): g++ -O2 -std=c++20 -I <inc-with-dit_perf_opt.hpp> sim_p62_replica.cpp <host-only dit_perf_opt.cpp copy> -o sim_p62
// The host-only copy is the real src/dit_perf_opt.cpp behind a tiny stub
// sycl/sycl.hpp (no DPC++ required, see sim_p62_inc/).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
using namespace xpu_dit_perf_opt;

static uint64_t g_lcg = 0x9E3779B97F4A7C15ull;
static inline uint32_t lcg_next() {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_lcg >> 33);
}
static inline float lcg_uniform(float lo, float hi) {
    return lo + (hi - lo) * ((float)(lcg_next() >> 8) / 16777216.0f);
}
static float bf16f(__hip_bfloat16 v) { return (float)v; }
static float f16f(__hip_half v) { return (float)v; }
static inline __hip_half to_half(float f) { return (__hip_half)f; }
static inline __hip_bfloat16 to_bf16(float f) { return (__hip_bfloat16)f; }

struct St { double relL2 = 0, maxAbs = 0, cos = 0; bool finite = true; size_t n = 0; };
static St cmp(const std::vector<float>& a, const std::vector<float>& b) {
    St s; double num = 0, den = 0, dot = 0, na = 0, nb = 0;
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
static void pr(const char* nm, const St& s) {
    std::printf("%-44s relL2=%.6e maxabs=%.6e cos=%.8f finite=%d n=%zu\n", nm, s.relL2, s.maxAbs, s.cos, (int)s.finite, s.n);
}
static size_t nz_count(const std::vector<float>& v) { size_t c = 0; for (float x : v) if (x != 0.0f) ++c; return c; }
static float mxabs(const std::vector<float>& v) { float m = 0; for (float x : v) m = std::max(m, std::fabs(x)); return m; }

int main() {
    const int32_t h = kHidden, inner = kInner, ffn = kFfn, qkv = 3 * inner;
    const int32_t R = 1, S = 8, Sp = 64, row_offset = 0;
    const float vscale = 0.125f;
    (void)ffn; (void)S;
    std::vector<__hip_bfloat16> h_x((size_t)R * h), h_n1(h), h_n2(h), h_qn(kHeadDim), h_kn(kHeadDim), h_shift(h), h_scale(h);
    for (auto& v : h_x) v = (__hip_bfloat16)lcg_uniform(-2.f, 2.f);
    for (auto& v : h_n1) v = (__hip_bfloat16)lcg_uniform(0.5f, 1.5f);
    for (auto& v : h_n2) v = (__hip_bfloat16)lcg_uniform(0.5f, 1.5f);
    for (auto& v : h_qn) v = (__hip_bfloat16)lcg_uniform(0.5f, 1.5f);
    for (auto& v : h_kn) v = (__hip_bfloat16)lcg_uniform(0.5f, 1.5f);
    for (auto& v : h_shift) v = (__hip_bfloat16)lcg_uniform(-1.f, 1.f);
    for (auto& v : h_scale) v = (__hip_bfloat16)lcg_uniform(-0.5f, 0.5f);
    std::vector<int32_t> h_mod_row(R, 0);
    std::vector<float> h_cos((size_t)R * 48), h_sin((size_t)R * 48);
    for (auto& v : h_cos) v = lcg_uniform(-1.f, 1.f);
    for (auto& v : h_sin) v = lcg_uniform(-1.f, 1.f);
    std::vector<int8_t> h_wqkv((size_t)qkv * h);
    for (auto& v : h_wqkv) v = (int8_t)((int)(lcg_next() % 121u) - 60);
    std::vector<float> h_sqkv(qkv);
    for (auto& v : h_sqkv) v = lcg_uniform(0.001f, 0.01f);

    DitLayerWeights h_dlw;
    h_dlw.wqkv = {h_wqkv.data(), h_sqkv.data(), qkv, h};
    h_dlw.n1 = h_n1.data(); h_dlw.n2 = h_n2.data(); h_dlw.qn = h_qn.data(); h_dlw.kn = h_kn.data();
    DitPerfOptConfig cfg;
    cfg.hidden = h; cfg.inner = inner; cfg.heads = kHeads; cfg.head_dim = kHeadDim; cfg.ffn = ffn; cfg.convrot_group = kConvrotGroup;
    std::vector<__hip_half> rq((size_t)R * inner), rk((size_t)Sp * inner), rv((size_t)Sp * inner);
    std::string err;
    bool rok = ref_kv_projection(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                                 h_cos.data(), h_sin.data(), rq.data(), rk.data(), rv.data(),
                                 R, S, Sp, row_offset, vscale, cfg, &err);
    std::printf("ref_kv ok=%d err='%s'\n", (int)rok, err.c_str());

    // ---------------- stage 1: prologue (WG=256, SLM reduce + rowbuf + gbuf) ----------------
    std::vector<int8_t> qi8((size_t)R * h); std::vector<float> qsc(R);
    for (int32_t r = 0; r < R; ++r) {
        const __hip_bfloat16* xr = h_x.data() + (size_t)r * h;
        const int32_t mr = h_mod_row[row_offset + r];
        double sq = 0;
        for (int32_t c = 0; c < h; ++c) { float v = bf16f(xr[c]); sq += (double)v * v; }
        float inv = (float)(1.0 / std::sqrt((double)sq / h + 1e-5));
        std::vector<float> rowbuf(h);
        for (int32_t c = 0; c < h; ++c) {
            float v = bf16f(xr[c]);
            float nrm = (v * inv) * (float)h_n1[c];
            rowbuf[c] = nrm * (1.0f + (float)h_scale[mr * h + c]) + (float)h_shift[mr * h + c];
        }
        // ConvRot per group (same butterfly as host)
        const int g = kConvrotGroup;
        const float invg = 1.0f / std::sqrt((float)g);
        for (int32_t g0 = 0; g0 < h; g0 += g) {
            int32_t gn = std::min(g, h - g0);
            for (int32_t len = 1; len < gn; len *= 2)
                for (int32_t i = 0; i + 2 * len <= gn; i += 2 * len)
                    for (int32_t j = 0; j < len; ++j) {
                        float a = rowbuf[g0 + i + j], b = rowbuf[g0 + i + j + len];
                        rowbuf[g0 + i + j] = a + b; rowbuf[g0 + i + j + len] = a - b;
                    }
            for (int32_t j = 0; j < gn; ++j) rowbuf[g0 + j] *= invg;
        }
        float rmax = 0; for (int32_t c = 0; c < h; ++c) rmax = std::max(rmax, std::fabs(rowbuf[c]));
        float sc = rmax > 0 ? rmax / 127.0f : 1.0f;
        qsc[r] = sc;
        for (int32_t c = 0; c < h; ++c) {
            float qv = std::nearbyint(rowbuf[c] / sc);
            qv = std::max(-127.0f, std::min(127.0f, qv));
            qi8[(size_t)r * h + c] = (int8_t)qv;
        }
    }

    // ---------------- stage 2: qkv GEMM (1 WG per output, SLM int64 tree) ----------------
    std::vector<float> qkv_f((size_t)R * qkv);
    for (int32_t r = 0; r < R; ++r)
        for (int32_t n = 0; n < qkv; ++n) {
            int64_t acc = 0;
            for (int32_t k = 0; k < h; ++k)
                acc += (int64_t)qi8[(size_t)r * h + k] * (int64_t)h_wqkv[(size_t)n * h + k];
            qkv_f[(size_t)r * qkv + n] = (float)((__hip_bfloat16)((float)acc * qsc[r] * h_sqkv[n]));
        }

    // ---------------- stage 3: QK rope/gather (one WI per (row,head)) ----------------
    std::vector<float> qo((size_t)R * inner), ko((size_t)Sp * inner), vo((size_t)Sp * inner);
    const int32_t H = kHeads, D = kHeadDim, half_rot = kRotDim / 2;
    for (int32_t r = 0; r < R; ++r)
        for (int32_t hh = 0; hh < H; ++hh) {
            const float* qrow = qkv_f.data() + (size_t)r * qkv + (size_t)hh * D;
            const float* krow = qrow + inner; const float* vrow = qrow + 2 * inner;
            const size_t orow = (size_t)row_offset + r;
            double qsq = 0, ksq = 0;
            for (int32_t d = 0; d < D; ++d) { qsq += (double)qrow[d] * qrow[d]; ksq += (double)krow[d] * krow[d]; }
            float qi = (float)(1.0 / std::sqrt(qsq / D + 1e-5)), ki = (float)(1.0 / std::sqrt(ksq / D + 1e-5));
            for (int32_t d = 0; d < D; ++d) {
                float qv = qrow[d] * qi * (float)h_qn[d], kv = krow[d] * ki * (float)h_kn[d];
                if (d < half_rot) {
                    float c = h_cos[(size_t)r * half_rot + d], sn = h_sin[(size_t)r * half_rot + d];
                    float q0 = qv, q1 = qrow[d + half_rot] * qi * (float)h_qn[d + half_rot];
                    float k0 = kv, k1 = krow[d + half_rot] * ki * (float)h_kn[d + half_rot];
                    qo[(size_t)r * inner + hh * D + d] = f16f(to_half(q0 * c - q1 * sn));
                    ko[orow * inner + hh * D + d] = f16f(to_half(k0 * c - k1 * sn));
                    qo[(size_t)r * inner + hh * D + d + half_rot] = f16f(to_half(q0 * sn + q1 * c));
                    ko[orow * inner + hh * D + d + half_rot] = f16f(to_half(k0 * sn + k1 * c));
                } else if (d >= kRotDim) {
                    qo[(size_t)r * inner + hh * D + d] = f16f(to_half(qv));
                    ko[orow * inner + hh * D + d] = f16f(to_half(kv));
                }
                vo[orow * inner + hh * D + d] = f16f(to_half(vrow[d] * vscale));
            }
        }

    // ---------------- compare vs host ref (all rows; non-row rows are zero in both) ----------------
    std::vector<float> rq32(rq.size()), rk32(rk.size()), rv32(rv.size());
    for (size_t i = 0; i < rq.size(); ++i) rq32[i] = f16f(rq[i]);
    for (size_t i = 0; i < rk.size(); ++i) { rk32[i] = f16f(rk[i]); rv32[i] = f16f(rv[i]); }
    pr("KV q", cmp(qo, rq32)); pr("KV k", cmp(ko, rk32)); pr("KV v", cmp(vo, rv32));

    // ---------------- stage-level dumps (what the GPU harness will print) ----------------
    {
        std::vector<float> qseg(qkv_f.begin(), qkv_f.begin() + inner);
        std::vector<float> kseg(qkv_f.begin() + inner, qkv_f.begin() + 2 * inner);
        std::vector<float> vseg(qkv_f.begin() + 2 * inner, qkv_f.end());
        std::printf("STAGE qkv[q]  nz=%zu maxabs=%.6e\n", nz_count(qseg), mxabs(qseg));
        std::printf("STAGE qkv[k]  nz=%zu maxabs=%.6e\n", nz_count(kseg), mxabs(kseg));
        std::printf("STAGE qkv[v]  nz=%zu maxabs=%.6e\n", nz_count(vseg), mxabs(vseg));
        size_t qi8nz = 0; for (int8_t v : qi8) if (v != 0) ++qi8nz;
        std::printf("STAGE qi8 nz=%zu of %d qscale=%.6e\n", qi8nz, h, qsc[0]);
        double qn_ = 0, rn_ = 0;
        for (int32_t i = 0; i < inner; ++i) { qn_ += (double)qo[i] * qo[i]; rn_ += (double)rq32[i] * rq32[i]; }
        std::printf("STAGE q_out row0 norm=%.6e ref_norm=%.6e ratio=%.4f (sqrt(rho))\n", std::sqrt(qn_), std::sqrt(rn_), std::sqrt(qn_ / rn_));
        size_t kzn = 0, vzn = 0;
        for (int32_t i = 0; i < inner; ++i) { if (ko[i] != 0.0f) ++kzn; if (vo[i] != 0.0f) ++vzn; }
        std::printf("STAGE k_out row0 nz=%zu v_out row0 nz=%zu (of %d)\n", kzn, vzn, inner);
    }
    return 0;
}
