// Phase63 CPU replica for the MLP kernel-4 (B70 CPU, NO queue / NO GPU):
// scalar emulation of launch_fused_mlp_swiglu_tile's semantics + the
// ref_mlp_swiglu host reference on the SAME synthetic data the harness uses.
// Purpose: explain the observed MLP delta relL2 = 0.0 exactly (bit-identical
// to ref) by replicating the kernel steps (prologue -> gate/up GEMM+SwiGLU
// -> ConvRot -> wg_max_reduce max -> nearbyint quant -> down GEMM -> bf16).
// If the replica's output is nonzero and equals ref -> the relL2=0.0 GPU
// result is the expected bit-exact match (the kernel computes exactly the
// reference's arithmetic for this synthetic data).
//
// Build (B70):  g++ -O2 -std=c++20 -I <include> -I <include/xpu_dit_perf_opt>
//               -I <src> sim_p63_replica.cpp <host-only dit_perf_opt.cpp copy> -o sim_p63
// The host-only copy is the real src/dit_perf_opt.cpp behind a tiny stub
// sycl header (no device code is executed; the host ref is the real ref).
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
    const int32_t h = kHidden, ffn = kFfn;
    const int32_t R = 1, row_offset = 0;
    // same synthetic data order as the harness (fill order matters for the
    // LCG stream, but for the replica-vs-ref comparison only the SAME
    // vectors are shared between the two sides; the fill sequence below
    // mirrors the harness lines 206-229).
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
    std::vector<int8_t> h_wqkv((size_t)3 * kInner * h), h_wfc1((size_t)kFc1Combined * h), h_wfc2((size_t)h * ffn);
    for (auto& v : h_wqkv) v = (int8_t)((int)(lcg_next() % 121u) - 60);
    for (auto& v : h_wfc1) v = (int8_t)((int)(lcg_next() % 121u) - 60);
    for (auto& v : h_wfc2) v = (int8_t)((int)(lcg_next() % 121u) - 60);
    std::vector<float> h_sqkv(3 * kInner), h_sfc1(kFc1Combined), h_sfc2(h);
    for (auto& v : h_sqkv) v = lcg_uniform(0.001f, 0.01f);
    for (auto& v : h_sfc1) v = lcg_uniform(0.001f, 0.01f);
    for (auto& v : h_sfc2) v = lcg_uniform(0.001f, 0.01f);

    DitLayerWeights h_dlw;
    h_dlw.wqkv = {h_wqkv.data(), h_sqkv.data(), 3 * kInner, h};
    h_dlw.wfc1 = {h_wfc1.data(), h_sfc1.data(), kFc1Combined, h};
    h_dlw.wfc2 = {h_wfc2.data(), h_sfc2.data(), h, ffn};
    h_dlw.n1 = h_n1.data(); h_dlw.n2 = h_n2.data(); h_dlw.qn = h_qn.data(); h_dlw.kn = h_kn.data();
    DitPerfOptConfig cfg;
    cfg.hidden = h; cfg.ffn = ffn; cfg.convrot_group = kConvrotGroup;

    // ---- host reference ----
    std::vector<__hip_bfloat16> rdelta((size_t)R * h, (__hip_bfloat16)0.f);
    std::string err;
    bool rok = ref_mlp_swiglu(h_x.data(), h_dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                              rdelta.data(), R, row_offset, cfg, &err);
    std::printf("ref_mlp ok=%d err='%s'\n", (int)rok, err.c_str());
    std::vector<float> rd((size_t)R * h);
    for (size_t i = 0; i < rd.size(); ++i) rd[i] = bf16f(rdelta[i]);
    std::printf("REF delta nz=%zu/%zu maxabs=%.6e l2=%.6e\n", nz_count(rd), rd.size(), mxabs(rd),
                std::sqrt([&] { double s = 0; for (float x : rd) s += (double)x * x; return s; }()));

    // ---- kernel-4 replica: prologue (RMSNorm n2 + AdaLN + ConvRot + int8 quant) ----
    std::vector<float> rowbuf(h);
    {
        const __hip_bfloat16* xr = h_x.data();
        const int32_t mr = h_mod_row[row_offset];
        double sq = 0;
        for (int32_t c = 0; c < h; ++c) { float v = bf16f(xr[c]); sq += (double)v * v; }
        float inv = (float)(1.0 / std::sqrt(sq / h + 1e-5));
        for (int32_t c = 0; c < h; ++c) {
            float v = bf16f(xr[c]);
            float nrm = (v * inv) * (float)h_n2[c];
            rowbuf[c] = nrm * (1.0f + (float)h_scale[mr * h + c]) + (float)h_shift[mr * h + c];
        }
    }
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
    float qsc = rmax > 0 ? rmax / 127.0f : 1.0f;
    std::vector<int8_t> qi8(h);
    for (int32_t c = 0; c < h; ++c) {
        float qv = std::nearbyint(rowbuf[c] / qsc);
        qv = std::max(-127.0f, std::min(127.0f, qv));
        qi8[c] = (int8_t)qv;
    }
    std::printf("REPLICA prologue qi8 nz=%zu/%zu qscale=%.6e\n", nz_count([&] { std::vector<float> t(h); for (int i = 0; i < h; ++i) t[i] = (float)qi8[i]; return t; }()), h, qsc);

    // ---- gate/up GEMM + SwiGLU ----
    std::vector<float> sw(ffn);
    for (int32_t k = 0; k < ffn; ++k) {
        const int8_t* wg = h_wfc1.data() + (size_t)k * h;
        const int8_t* wu = h_wfc1.data() + (size_t)(ffn + k) * h;
        int64_t gacc = 0, uacc = 0;
        for (int32_t j = 0; j < h; ++j) {
            gacc += (int64_t)qi8[j] * (int64_t)wg[j];
            uacc += (int64_t)qi8[j] * (int64_t)wu[j];
        }
        float gv = (float)gacc * qsc * h_sfc1[k];
        float uv = (float)uacc * qsc * h_sfc1[ffn + k];
        sw[k] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    std::printf("REPLICA swiglu nz=%zu/%zu maxabs=%.6e\n", nz_count(sw), ffn, mxabs(sw));

    // ---- ConvRot on sw ----
    for (int32_t g0 = 0; g0 < ffn; g0 += g) {
        int32_t gn = std::min(g, ffn - g0);
        for (int32_t len = 1; len < gn; len *= 2)
            for (int32_t i = 0; i + 2 * len <= gn; i += 2 * len)
                for (int32_t j = 0; j < len; ++j) {
                    float a = sw[g0 + i + j], b = sw[g0 + i + j + len];
                    sw[g0 + i + j] = a + b; sw[g0 + i + j + len] = a - b;
                }
        for (int32_t j = 0; j < gn; ++j) sw[g0 + j] *= invg;
    }
    // ---- rowwise max (WG-parallel, same value as serial max) + quant ----
    float row_max = 0; for (int32_t k = 0; k < ffn; ++k) row_max = std::max(row_max, std::fabs(sw[k]));
    float sc = row_max > 0 ? row_max / 127.0f : 1.0f;
    std::vector<int8_t> sq(ffn);
    for (int32_t k = 0; k < ffn; ++k) {
        float qv = std::nearbyint(sw[k] / sc);
        qv = std::max(-127.0f, std::min(127.0f, qv));
        sq[k] = (int8_t)qv;
    }
    std::printf("REPLICA swq8 nz=%zu/%zu row_max=%.6e sc=%.6e\n", [&] { size_t c = 0; for (auto v : sq) if (v) ++c; return c; }(), (size_t)ffn, row_max, sc);

    // ---- down GEMM -> bf16 delta ----
    std::vector<float> dd((size_t)R * h);
    for (int32_t c = 0; c < h; ++c) {
        const int8_t* wr = h_wfc2.data() + (size_t)c * ffn;
        int64_t acc = 0;
        for (int32_t k = 0; k < ffn; ++k) acc += (int64_t)sq[k] * (int64_t)wr[k];
        dd[c] = bf16f(to_bf16((float)acc * sc * h_sfc2[c]));
    }
    std::printf("REPLICA delta nz=%zu/%zu maxabs=%.6e\n", nz_count(dd), dd.size(), mxabs(dd));
    St s = cmp(dd, rd);
    pr("REPLICA(kernel-4) vs ref_mlp", s);
    return 0;
}
