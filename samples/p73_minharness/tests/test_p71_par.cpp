// Phase 71 CPU (SYCL cpu aspect) parity test: p70 (lane0 serial) vs P71_OPT_PAR=1
// WG-parallel ConvRot butterfly / rowmax / RoPE.  No XPU queue: aspect::cpu only.
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
using namespace sycl;
using namespace xpu_dit_perf_opt;

static long long mism_i8(const std::vector<int8_t>& a, const std::vector<int8_t>& b, int* maxd) {
    long long m = 0; int md = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        int d = std::abs((int)a[i] - (int)b[i]);
        if (d) { ++m; md = std::max(md, d); }
    }
    if (maxd) *maxd = md;
    return m;
}
static long long mism_f32(const std::vector<float>& a, const std::vector<float>& b, float* maxd) {
    long long m = 0; float md = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > 0) ++m;
        if (d > md) md = d;
    }
    if (maxd) *maxd = md;
    return m;
}
static long long mism_h(const std::vector<__hip_half>& a, const std::vector<__hip_half>& b, float* maxd) {
    long long m = 0; float md = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        float fa = (float)a[i], fb = (float)b[i];
        float d = std::fabs(fa - fb);
        if (d > 0) ++m;
        if (d > md) md = d;
    }
    if (maxd) *maxd = md;
    return m;
}

int main(int argc, char** argv) {
    const int R = (argc > 1) ? atoi(argv[1]) : 2;
    const int K = 5376, G = 256, ffn = 14336, hidden = 5376, H = 56, D = 128, inner = 7168;
    try {
        queue q{aspect_selector(aspect::cpu)};
        std::printf("device: %s\n", q.get_device().get_info<info::device::name>().c_str());
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

        // ---------------- prologue (compact, the P68_OPT_TILE=1 path used at R=64)
        {
            std::vector<__hip_bfloat16> hx((size_t)R * K), hw(K), hs(K), hsc(K);
            for (auto& v : hx) v = (__hip_bfloat16)ud(rng);
            for (auto& v : hw) v = (__hip_bfloat16)(0.5f + ud(rng) * 0.1f);
            for (auto& v : hs) v = (__hip_bfloat16)ud(rng);
            for (auto& v : hsc) v = (__hip_bfloat16)(ud(rng));
            std::vector<int32_t> hmod(R);
            for (int r = 0; r < R; ++r) hmod[r] = (r % 5 == 4) ? -1 : r;  // include negative mod row
            auto* dx = malloc_device<__hip_bfloat16>((size_t)R * K, q);
            auto* dw = malloc_device<__hip_bfloat16>(K, q);
            auto* ds = malloc_device<__hip_bfloat16>(K, q);
            auto* dsc = malloc_device<__hip_bfloat16>(K, q);
            auto* dm = malloc_device<int32_t>(R, q);
            auto* q1 = malloc_device<int8_t>((size_t)R * K, q);
            auto* q2 = malloc_device<int8_t>((size_t)R * K, q);
            auto* s1 = malloc_device<float>(R, q);
            auto* s2 = malloc_device<float>(R, q);
            q.memcpy(dx, hx.data(), (size_t)R * K * 2).wait();
            q.memcpy(dw, hw.data(), K * 2).wait();
            q.memcpy(ds, hs.data(), K * 2).wait();
            q.memcpy(dsc, hsc.data(), K * 2).wait();
            q.memcpy(dm, hmod.data(), R * 4).wait();
            unsetenv("P71_OPT_PAR");
            auto e1 = detail_kernels::launch_fused_prologue_tile_compact(q, dx, q1, s1, dw, ds, ds, dm, 0, nullptr, R, K, G, 1e-5f);
            e1.wait();
            setenv("P71_OPT_PAR", "1", 1);
            auto e2 = detail_kernels::launch_fused_prologue_tile_compact(q, dx, q2, s2, dw, ds, ds, dm, 0, nullptr, R, K, G, 1e-5f);
            e2.wait(); q.wait();
            std::vector<int8_t> p1((size_t)R * K), p2((size_t)R * K);
            std::vector<float> a1(R), a2(R);
            q.memcpy(p1.data(), q1, p1.size()).wait();
            q.memcpy(p2.data(), q2, p2.size()).wait();
            q.memcpy(a1.data(), s1, R * 4).wait();
            q.memcpy(a2.data(), s2, R * 4).wait();
            int md = 0; long long mm = mism_i8(p1, p2, &md);
            float smd = 0; long long smm = mism_f32(a1, a2, &smd);
            std::printf("PROLOGUE-COMPACT R=%d: int8 mismatches=%lld / %zu maxdiff=%d | scale mismatches=%lld maxdiff=%.9g\n",
                        R, mm, p1.size(), md, smm, smd);
            unsetenv("P71_OPT_PAR");
            free(dx, q); free(dw, q); free(ds, q); free(dsc, q); free(dm, q);
            free(q1, q); free(q2, q); free(s1, q); free(s2, q);
        }

        // ---------------- fast epilogue f32in (P68_OPT_FAST=1 path)
        {
            std::vector<float> hfc((size_t)R * 2 * ffn);
            for (auto& v : hfc) v = ud(rng) * 3.0f;
            auto* dfc = malloc_device<float>((size_t)R * 2 * ffn, q);
            auto* dq1 = malloc_device<int8_t>((size_t)R * ffn, q);
            auto* dq2 = malloc_device<int8_t>((size_t)R * ffn, q);
            auto* ds1 = malloc_device<float>(R, q);
            auto* ds2 = malloc_device<float>(R, q);
            auto* dsw = malloc_device<float>((size_t)R * ffn, q);
            q.memcpy(dfc, hfc.data(), hfc.size() * 4).wait();
            unsetenv("P71_OPT_PAR");
            auto e1 = detail_kernels::launch_fused_mlp_epilogue_tile_fast_f32in(q, dfc, dsw, dq1, ds1, R, hidden, ffn, G);
            e1.wait();
            setenv("P71_OPT_PAR", "1", 1);
            auto e2 = detail_kernels::launch_fused_mlp_epilogue_tile_fast_f32in(q, dfc, dsw, dq2, ds2, R, hidden, ffn, G);
            e2.wait(); q.wait();
            std::vector<int8_t> p1((size_t)R * ffn), p2((size_t)R * ffn);
            std::vector<float> s1(R), s2(R);
            q.memcpy(p1.data(), dq1, p1.size()).wait();
            q.memcpy(p2.data(), dq2, p2.size()).wait();
            q.memcpy(s1.data(), ds1, R * 4).wait();
            q.memcpy(s2.data(), ds2, R * 4).wait();
            int md = 0; long long mm = mism_i8(p1, p2, &md);
            float smd = 0; long long smm = mism_f32(s1, s2, &smd);
            std::printf("EPILOGUE-FAST-f32in R=%d: int8 mismatches=%lld / %zu maxdiff=%d | scale mismatches=%lld maxdiff=%.9g\n",
                        R, mm, p1.size(), md, smm, smd);
            unsetenv("P71_OPT_PAR");
            free(dfc, q); free(dq1, q); free(dq2, q); free(ds1, q); free(ds2, q); free(dsw, q);
        }

        // ---------------- RoPE kernel parity (q/k/v f16 outputs)
        {
            const int qkv_combined = 3 * inner;
            std::vector<__hip_bfloat16> hqkv((size_t)R * qkv_combined);
            for (auto& v : hqkv) v = (__hip_bfloat16)ud(rng);
            std::vector<__hip_bfloat16> hqn(D), hkn(D);
            for (auto& v : hqn) v = (__hip_bfloat16)(0.7f + ud(rng) * 0.2f);
            for (auto& v : hkn) v = (__hip_bfloat16)(0.7f + ud(rng) * 0.2f);
            std::vector<float> hcos((size_t)R * (kRotDim / 2)), hsin((size_t)R * (kRotDim / 2));
            for (int r = 0; r < R; ++r)
                for (int d = 0; d < kRotDim / 2; ++d) {
                    float ang = 0.01f * (r * 48 + d);
                    hcos[r * 48 + d] = std::cos(ang);
                    hsin[r * 48 + d] = std::sin(ang);
                }
            auto* dqkv = malloc_device<__hip_bfloat16>((size_t)R * qkv_combined, q);
            auto* dqn = malloc_device<__hip_bfloat16>(D, q);
            auto* dkn = malloc_device<__hip_bfloat16>(D, q);
            auto* dcos = malloc_device<float>((size_t)R * 48, q);
            auto* dsin = malloc_device<float>((size_t)R * 48, q);
            auto* q1 = malloc_device<__hip_half>((size_t)R * inner, q);
            auto* q2 = malloc_device<__hip_half>((size_t)R * inner, q);
            const int SpT = 64;
            auto* k1 = malloc_device<__hip_half>((size_t)SpT * inner, q);
            auto* k2 = malloc_device<__hip_half>((size_t)SpT * inner, q);
            auto* v1 = malloc_device<__hip_half>((size_t)SpT * inner, q);
            auto* v2 = malloc_device<__hip_half>((size_t)SpT * inner, q);
            q.memcpy(dqkv, hqkv.data(), hqkv.size() * 2).wait();
            q.memcpy(dqn, hqn.data(), D * 2).wait();
            q.memcpy(dkn, hkn.data(), D * 2).wait();
            q.memcpy(dcos, hcos.data(), hcos.size() * 4).wait();
            q.memcpy(dsin, hsin.data(), hsin.size() * 4).wait();
                        unsetenv("P71_OPT_PAR");
            auto e1 = detail_kernels::launch_qk_rmsnorm_rope_gather_tile(q, dqkv, dcos, dsin, dqn, dkn, q1, k1, v1, 0.125f, R, R, SpT, 0, inner);
            e1.wait();
            setenv("P71_OPT_PAR", "1", 1);
            auto e2 = detail_kernels::launch_qk_rmsnorm_rope_gather_tile(q, dqkv, dcos, dsin, dqn, dkn, q2, k2, v2, 0.125f, R, R, SpT, 0, inner);
            e2.wait(); q.wait();
            std::vector<__hip_half> a1((size_t)R * inner), a2((size_t)R * inner);
            std::vector<__hip_half> b1((size_t)SpT * inner), b2((size_t)SpT * inner), c1((size_t)SpT * inner), c2((size_t)SpT * inner);
            q.memcpy(a1.data(), q1, a1.size() * 2).wait(); q.memcpy(a2.data(), q2, a2.size() * 2).wait();
            q.memcpy(b1.data(), k1, b1.size() * 2).wait(); q.memcpy(b2.data(), k2, b2.size() * 2).wait();
            q.memcpy(c1.data(), v1, c1.size() * 2).wait(); q.memcpy(c2.data(), v2, c2.size() * 2).wait();
            float dq = 0, dk = 0, dv = 0;
            long long mq = mism_h(a1, a2, &dq), mk = mism_h(b1, b2, &dk), mv = mism_h(c1, c2, &dv);
            std::printf("ROPE R=%d: q mismatches=%lld maxdiff=%.9g | k mismatches=%lld maxdiff=%.9g | v mismatches=%lld maxdiff=%.9g\n",
                        R, mq, dq, mk, dk, mv, dv);
            unsetenv("P71_OPT_PAR");
            free(dqkv, q); free(dqn, q); free(dkn, q); free(dcos, q); free(dsin, q);
            free(q1, q); free(q2, q); free(k1, q); free(k2, q); free(v1, q); free(v2, q);
        }
        return 0;
    } catch (std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
