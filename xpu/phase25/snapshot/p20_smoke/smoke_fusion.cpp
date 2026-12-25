// smoke_fusion.cpp — phase 20 GPU smoke: xpu-fusion device kernels vs the
// host reference (xpu_fusion_xpu.cpp's host path).  Synthetic int8/bf16 data.
#include "smoke_common.hpp"

#include "xpu_fusion_xpu.hpp"
#include "sycl_fusion_kernels.hpp"

#include <cstdio>
#include <vector>
#include <cmath>

using namespace p20;
namespace fk = xpu_fusion::kernels;

// device launchers (fusion_sycl.cpp)
namespace xpu_fusion { namespace kernels {
void launch_fused_gated_residual_device(sycl::queue& q, __hip_bfloat16* x, const __hip_bfloat16* delta,
    const __hip_bfloat16* gate_table, const int32_t* segments_dev, int32_t n_segments,
    int32_t S, int32_t K, int32_t row_offset);
void launch_fused_gemm_residual_device(sycl::queue& q, const int8_t* a_i8, const float* a_scale,
    const int8_t* w_i8, const float* w_scale, const __hip_bfloat16* x_residual,
    __hip_bfloat16* out, int32_t M, int32_t N, int32_t K);
void launch_fused_mlp_swiglu_device(sycl::queue& q, const int8_t* act_q_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale, const int8_t* w_up, const float* w_up_scale,
    __hip_bfloat16* out, int32_t M, int32_t hidden, int32_t ffn);
void launch_fused_downproj_quant_device(sycl::queue& q, const __hip_bfloat16* swiglu_bf16,
    const int8_t* w_down, const float* w_down_scale, const __hip_bfloat16* x_residual,
    __hip_bfloat16* out, int32_t M, int32_t hidden, int32_t ffn, int32_t convrot_group);
}}

namespace {
int g_pass = 0, g_fail = 0;

void report(const char* op, const char* shape, double relL2, double maxabs, bool finite,
            bool pass, double ms) {
    std::printf("%-28s %-28s relL2=%.3e maxabs=%.3e finite=%s %s %.3f ms\n", op, shape,
                relL2, maxabs, finite ? "yes" : "NO", pass ? "PASS" : "FAIL", ms);
    if (pass) ++g_pass; else ++g_fail;
}

struct Metrics { double relL2 = 0, maxabs = 0; bool finite = true; };
Metrics compare_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    Metrics m;
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
        if (!std::isfinite(g)) m.finite = false;
        double e = double(g) - double(r);
        num += e * e; den += double(r) * double(r);
        m.maxabs = std::max(m.maxabs, std::fabs(e));
    }
    m.relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return m;
}

std::vector<int8_t> synth_i8(size_t n, uint32_t seed, int amp = 60) {
    std::vector<int8_t> v(n);
    uint32_t x = seed * 2654435761u + 7u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = static_cast<int8_t>(static_cast<int>((x >> 8) % (2u * amp + 1u)) - amp);
    }
    return v;
}
std::vector<float> synth_scale(size_t n, uint32_t seed, float base = 0.01f) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 3u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = base * (0.5f + static_cast<float>((x >> 8) & 0xffff) / 65536.0f);
    }
    return v;
}

void test_gated_residual(sycl::queue& q) {
    const int S = 16, K = 64, n_mod = 4;
    const int32_t segments[9] = {0, 4, 0, 4, 8, 1, 8, 12, 2, /* 4 segments */};
    const int n_segments = 3;
    const int32_t seg[9] = {0, 4, 0, 4, 8, 1, 8, 16, 2};
    auto xf = synth_f32(static_cast<size_t>(S) * K, 201, 0.5f);
    auto df = synth_f32(static_cast<size_t>(S) * K, 211, 0.5f);
    auto gf = synth_f32(static_cast<size_t>(n_mod) * K, 221, 0.5f);
    auto xb = to_bf16_bits(xf), db = to_bf16_bits(df), gb = to_bf16_bits(gf);
    // host reference
    std::vector<uint16_t> ref = xb;
    for (int r = 0; r < S; ++r) {
        int mod_row = -1;
        for (int s = 0; s < n_segments; ++s)
            if (r >= seg[s * 3] && r < seg[s * 3 + 1]) { mod_row = seg[s * 3 + 2]; break; }
        if (mod_row < 0) continue;
        for (int c = 0; c < K; ++c) {
            const size_t off = static_cast<size_t>(r) * K + c;
            float xv = bf16_bits_to_f32(xb[off]);
            float dv = bf16_bits_to_f32(db[off]);
            float gv = bf16_bits_to_f32(gb[static_cast<size_t>(mod_row) * K + c]);
            ref[off] = to_bf16_bits({xv + dv * gv})[0];
        }
    }
    uint16_t *dx = static_cast<uint16_t*>(sycl::malloc_device(xb.size() * 2, q));
    uint16_t *dd = static_cast<uint16_t*>(sycl::malloc_device(db.size() * 2, q));
    uint16_t *dg = static_cast<uint16_t*>(sycl::malloc_device(gb.size() * 2, q));
    int32_t *dseg = static_cast<int32_t*>(sycl::malloc_device(9 * 4, q));
    h2d(q, dx, xb.data(), xb.size());
    h2d(q, dd, db.data(), db.size());
    h2d(q, dg, gb.data(), gb.size());
    h2d(q, dseg, seg, 9);
    Timer t;
    fk::launch_fused_gated_residual_device(q, reinterpret_cast<__hip_bfloat16*>(dx),
        reinterpret_cast<const __hip_bfloat16*>(dd),
        reinterpret_cast<const __hip_bfloat16*>(dg), dseg, n_segments, S, K, 0);
    double ms = t.ms();
    std::vector<uint16_t> got(xb.size());
    d2h(q, got.data(), dx, xb.size());
    for (auto* p : {dx, dd, dg}) sycl::free(p, q);
    sycl::free(dseg, q);
    auto m = compare_bits(got, ref);
    char shape[64]; std::snprintf(shape, sizeof(shape), "S=%d K=%d segs=%d", S, K, n_segments);
    report("fused_gated_residual", shape, m.relL2, m.maxabs, m.finite, m.finite && m.relL2 < 5e-3, ms);
    (void)segments;
}

void test_gemm_residual(sycl::queue& q) {
    for (auto [M, N, K] : std::vector<std::tuple<int,int,int>>{{16, 32, 64}, {32, 64, 64}}) {
        auto a = synth_i8(static_cast<size_t>(M) * K, 231 + M, 60);
        auto w = synth_i8(static_cast<size_t>(N) * K, 241 + N, 60);
        auto as = synth_scale(M, 251, 0.01f), ws = synth_scale(N, 261, 0.01f);
        auto xf = synth_f32(static_cast<size_t>(M) * N, 271, 0.5f);
        auto xb = to_bf16_bits(xf);
        std::vector<uint16_t> ref(xb.size());
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0;
                for (int k = 0; k < K; ++k)
                    acc += float(a[static_cast<size_t>(m) * K + k]) * float(w[static_cast<size_t>(n) * K + k]);
                acc *= as[m] * ws[n];
                acc += bf16_bits_to_f32(xb[static_cast<size_t>(m) * N + n]);
                ref[static_cast<size_t>(m) * N + n] = to_bf16_bits({acc})[0];
            }
        int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
        int8_t* dw = static_cast<int8_t*>(sycl::malloc_device(w.size(), q));
        float* das = static_cast<float*>(sycl::malloc_device(as.size() * 4, q));
        float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
        uint16_t* dx = static_cast<uint16_t*>(sycl::malloc_device(xb.size() * 2, q));
        uint16_t* dout = static_cast<uint16_t*>(sycl::malloc_device(xb.size() * 2, q));
        h2d(q, da, a.data(), a.size()); h2d(q, dw, w.data(), w.size());
        h2d(q, das, as.data(), as.size()); h2d(q, dws, ws.data(), ws.size());
        h2d(q, dx, xb.data(), xb.size());
        Timer t;
        fk::launch_fused_gemm_residual_device(q, da, das, dw, dws,
            reinterpret_cast<const __hip_bfloat16*>(dx),
            reinterpret_cast<__hip_bfloat16*>(dout), M, N, K);
        double ms = t.ms();
        std::vector<uint16_t> got(xb.size());
        d2h(q, got.data(), dout, xb.size());
        sycl::free(da, q); sycl::free(dw, q); sycl::free(das, q); sycl::free(dws, q);
        sycl::free(dx, q); sycl::free(dout, q);
        auto m = compare_bits(got, ref);
        char shape[64]; std::snprintf(shape, sizeof(shape), "M=%d N=%d K=%d", M, N, K);
        report("fused_gemm_residual", shape, m.relL2, m.maxabs, m.finite, m.finite && m.relL2 < 5e-3, ms);
    }
}

void test_mlp_swiglu(sycl::queue& q) {
    for (auto [M, hidden, ffn] : std::vector<std::tuple<int,int,int>>{{16, 64, 64}, {8, 64, 128}}) {
        auto a = synth_i8(static_cast<size_t>(M) * hidden, 281 + M, 60);
        auto wg = synth_i8(static_cast<size_t>(ffn) * hidden, 291 + M, 60);
        auto wu = synth_i8(static_cast<size_t>(ffn) * hidden, 301 + M, 60);
        auto as = synth_scale(M, 311, 0.01f), gs = synth_scale(ffn, 321, 0.01f), us = synth_scale(ffn, 331, 0.01f);
        std::vector<uint16_t> ref(static_cast<size_t>(M) * ffn);
        for (int m = 0; m < M; ++m)
            for (int f = 0; f < ffn; ++f) {
                float ga = 0, ua = 0;
                for (int k = 0; k < hidden; ++k) {
                    float av = float(a[static_cast<size_t>(m) * hidden + k]) * as[m];
                    ga += av * float(wg[static_cast<size_t>(f) * hidden + k]);
                    ua += av * float(wu[static_cast<size_t>(f) * hidden + k]);
                }
                float gv = ga * gs[f], uv = ua * us[f];
                float silu = gv / (1.0f + std::exp(-gv));
                ref[static_cast<size_t>(m) * ffn + f] = to_bf16_bits({silu * uv})[0];
            }
        int8_t* da = static_cast<int8_t*>(sycl::malloc_device(a.size(), q));
        int8_t* dwg = static_cast<int8_t*>(sycl::malloc_device(wg.size(), q));
        int8_t* dwu = static_cast<int8_t*>(sycl::malloc_device(wu.size(), q));
        float* das = static_cast<float*>(sycl::malloc_device(as.size() * 4, q));
        float* dgs = static_cast<float*>(sycl::malloc_device(gs.size() * 4, q));
        float* dus = static_cast<float*>(sycl::malloc_device(us.size() * 4, q));
        uint16_t* dout = static_cast<uint16_t*>(sycl::malloc_device(ref.size() * 2, q));
        h2d(q, da, a.data(), a.size()); h2d(q, dwg, wg.data(), wg.size()); h2d(q, dwu, wu.data(), wu.size());
        h2d(q, das, as.data(), as.size()); h2d(q, dgs, gs.data(), gs.size()); h2d(q, dus, us.data(), us.size());
        Timer t;
        fk::launch_fused_mlp_swiglu_device(q, da, das, dwg, dgs, dwu, dus,
            reinterpret_cast<__hip_bfloat16*>(dout), M, hidden, ffn);
        double ms = t.ms();
        std::vector<uint16_t> got(ref.size());
        d2h(q, got.data(), dout, ref.size());
        for (auto* p : {da, dwg, dwu}) sycl::free(p, q);
        for (auto* p : {das, dgs, dus}) sycl::free(p, q);
        sycl::free(dout, q);
        auto m = compare_bits(got, ref);
        char shape[64]; std::snprintf(shape, sizeof(shape), "M=%d hidden=%d ffn=%d", M, hidden, ffn);
        report("fused_mlp_swiglu", shape, m.relL2, m.maxabs, m.finite, m.finite && m.relL2 < 5e-3, ms);
    }
}

void test_downproj(sycl::queue& q) {
    for (auto [M, hidden, ffn, group] : std::vector<std::tuple<int,int,int,int>>{{16, 64, 64, 64}, {8, 32, 128, 64}}) {
        auto swf = synth_f32(static_cast<size_t>(M) * ffn, 341, 0.5f);
        auto swb = to_bf16_bits(swf);
        auto wd = synth_i8(static_cast<size_t>(hidden) * ffn, 351, 60);
        auto ws = synth_scale(hidden, 361, 0.01f);
        auto xf = synth_f32(static_cast<size_t>(M) * hidden, 371, 0.5f);
        auto xb = to_bf16_bits(xf);
        // host reference: ConvRot + rowwise quant + dot + residual (same as fusion host stub)
        std::vector<uint16_t> ref(xb.size());
        for (int m = 0; m < M; ++m) {
            std::vector<float> buf(ffn);
            for (int d = 0; d < ffn; ++d) buf[d] = bf16_bits_to_f32(swb[static_cast<size_t>(m) * ffn + d]);
            for (int base = 0; base < ffn; base += group) {
                float* dd = buf.data() + base;
                for (int stride = 1; stride < group; stride <<= 1)
                    for (int i = 0; i < group; i += stride * 2)
                        for (int j = 0; j < stride; ++j) {
                            float aa = dd[i + j], bb = dd[i + j + stride];
                            dd[i + j] = aa + bb; dd[i + j + stride] = aa - bb;
                        }
            }
            float max_abs = 0;
            for (int d = 0; d < ffn; ++d) max_abs = std::max(max_abs, std::fabs(buf[d]));
            float row_scale = std::max(max_abs / 127.0f, 1e-30f);
            float isc = 1.0f / row_scale;
            for (int hh = 0; hh < hidden; ++hh) {
                float acc = 0;
                const int8_t* wr = wd.data() + static_cast<size_t>(hh) * ffn;
                for (int d = 0; d < ffn; ++d) {
                    int qq = static_cast<int>(std::rintf(buf[d] * isc));
                    qq = std::max(-127, std::min(127, qq));
                    acc += float(qq) * float(wr[d]);
                }
                acc *= ws[hh];
                acc += bf16_bits_to_f32(xb[static_cast<size_t>(m) * hidden + hh]);
                ref[static_cast<size_t>(m) * hidden + hh] = to_bf16_bits({acc})[0];
            }
        }
        uint16_t* dsw = static_cast<uint16_t*>(sycl::malloc_device(swb.size() * 2, q));
        int8_t* dwd = static_cast<int8_t*>(sycl::malloc_device(wd.size(), q));
        float* dws = static_cast<float*>(sycl::malloc_device(ws.size() * 4, q));
        uint16_t* dx = static_cast<uint16_t*>(sycl::malloc_device(xb.size() * 2, q));
        uint16_t* dout = static_cast<uint16_t*>(sycl::malloc_device(xb.size() * 2, q));
        h2d(q, dsw, swb.data(), swb.size()); h2d(q, dwd, wd.data(), wd.size());
        h2d(q, dws, ws.data(), ws.size()); h2d(q, dx, xb.data(), xb.size());
        Timer t;
        fk::launch_fused_downproj_quant_device(q, reinterpret_cast<const __hip_bfloat16*>(dsw),
            dwd, dws, reinterpret_cast<const __hip_bfloat16*>(dx),
            reinterpret_cast<__hip_bfloat16*>(dout), M, hidden, ffn, group);
        double ms = t.ms();
        std::vector<uint16_t> got(xb.size());
        d2h(q, got.data(), dout, xb.size());
        sycl::free(dsw, q); sycl::free(dwd, q); sycl::free(dws, q); sycl::free(dx, q); sycl::free(dout, q);
        auto m = compare_bits(got, ref);
        char shape[64]; std::snprintf(shape, sizeof(shape), "M=%d hidden=%d ffn=%d g=%d", M, hidden, ffn, group);
        report("fused_downproj_quant", shape, m.relL2, m.maxabs, m.finite, m.finite && m.relL2 < 5e-3, ms);
    }
}

}  // namespace

int main() {
    try {
        sycl::queue q;
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_gated_residual(q);
        test_gemm_residual(q);
        test_mlp_swiglu(q);
        test_downproj(q);
        std::printf("SUMMARY fusion: %d PASS / %d FAIL\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
