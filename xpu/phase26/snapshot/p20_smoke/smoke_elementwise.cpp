// smoke_elementwise.cpp — phase 20 GPU smoke: xpu-elementwise device kernels
// vs the host C++20 reference (ElementwiseXpu host-stub methods, compiled on
// CPU).  Synthetic bf16 data, small shapes (rows <= 64, dims <= 128, GEMM
// M,N,K <= 64).  One process, one sycl::queue, device pointers only into kernels;
// pinned host staging via malloc_host + memcpy.
#include "smoke_common.hpp"

// deviceified kernels (xpu-elementwise/src/elementwise_xpu_sycl.cpp)
namespace xpu_elementwise {
namespace sycl_smoke {
bool rmsnorm_bf16_device(sycl::queue& q, const __hip_bfloat16* x, const __hip_bfloat16* w,
                         __hip_bfloat16* y, int32_t rows, int32_t dims, float eps,
                         std::string* err);
bool swiglu_bf16_device(sycl::queue& q, const __hip_bfloat16* gate, const __hip_bfloat16* up,
                        __hip_bfloat16* out, int32_t rows, int32_t ffn, std::string* err);
bool residual_add_bf16_device(sycl::queue& q, const __hip_bfloat16* x,
                              const __hip_bfloat16* delta, __hip_bfloat16* out, int64_t n,
                              std::string* err);
bool gated_residual_bf16_device(sycl::queue& q, const __hip_bfloat16* x,
                                const __hip_bfloat16* gate, const __hip_bfloat16* value,
                                __hip_bfloat16* out, int64_t n, std::string* err);
bool qk_rmsnorm_rope_device(sycl::queue& q, __hip_bfloat16* qkv, int32_t S, int32_t H,
                            int32_t D, int32_t rot_dim, const float* cos_f32,
                            const float* sin_f32, float eps, std::string* err);
bool gemm_bf16_f32acc_bias_bf16out_device(sycl::queue& q, const __hip_bfloat16* A,
                                          const __hip_bfloat16* W, const float* bias,
                                          __hip_bfloat16* C, int32_t M, int32_t N, int32_t K,
                                          std::string* err);
}  // namespace sycl_smoke
}  // namespace xpu_elementwise

// host reference (xpu-elementwise/src/elementwise_xpu.cpp)
#include "elementwise_xpu.hpp"

#include <cstdio>
#include <vector>

using namespace p20;

namespace {

int g_pass = 0, g_fail = 0;

void report(const char* op, const char* shape, double relL2, double maxabs, bool finite,
            bool pass, double ms) {
    std::printf("%-22s %-28s relL2=%.3e maxabs=%.3e finite=%s %s %.3f ms\n", op, shape,
                relL2, maxabs, finite ? "yes" : "NO", pass ? "PASS" : "FAIL", ms);
    if (pass) ++g_pass; else ++g_fail;
}

// Copy host bf16 bits vector to device, run, read back.
template <typename Fn>
std::vector<uint16_t> run_dev(sycl::queue& q, const std::vector<uint16_t>& in, Fn&& fn) {
    std::vector<uint16_t> out(in.size(), 0);
    uint16_t* din = static_cast<uint16_t*>(malloc_device(in.size() * 2, q));
    uint16_t* dout = static_cast<uint16_t*>(malloc_device(in.size() * 2, q));
    h2d(q, din, in.data(), in.size());
    fn(din, dout);
    d2h(q, out.data(), dout, in.size());
    free(din, q); free(dout, q);
    return out;
}

void test_rmsnorm(sycl::queue& q) {
    for (auto [rows, dims] : std::vector<std::pair<int,int>>{{4, 64}, {16, 128}, {32, 32}}) {
        auto xf = synth_f32(static_cast<size_t>(rows) * dims, 11 + rows);
        auto wf = synth_f32(static_cast<size_t>(dims), 77 + dims, 0.5f);
        for (float& v : wf) v += 1.0f;  // norm weight near 1
        auto xb = to_bf16_bits(xf), wb = to_bf16_bits(wf);
        const float eps = 1e-5f;
        // host reference
        std::vector<uint16_t> ref(static_cast<size_t>(rows) * dims);
        xpu_elementwise::ElementwiseXpu host;
        sycl::queue hq;
        std::vector<__hip_bfloat16> hx(xb.size()), hw(wb.size()), hy(xb.size());
        for (size_t i = 0; i < xb.size(); ++i) hx[i] = __hip_bfloat16(xb[i]);
        for (size_t i = 0; i < wb.size(); ++i) hw[i] = __hip_bfloat16(wb[i]);
        host.rmsnorm_bf16(hx.data(), hw.data(), hy.data(), rows, dims, eps, hq, nullptr);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = hy[i].bits;
        // device
        uint16_t *dx = static_cast<uint16_t*>(malloc_device(xb.size() * 2, q));
        uint16_t *dw = static_cast<uint16_t*>(malloc_device(wb.size() * 2, q));
        uint16_t *dy = static_cast<uint16_t*>(malloc_device(xb.size() * 2, q));
        h2d(q, dx, xb.data(), xb.size());
        h2d(q, dw, wb.data(), wb.size());
        std::string err;
        Timer t;
        bool ok = xpu_elementwise::sycl_smoke::rmsnorm_bf16_device(
            q, reinterpret_cast<const __hip_bfloat16*>(dx),
            reinterpret_cast<const __hip_bfloat16*>(dw),
            reinterpret_cast<__hip_bfloat16*>(dy), rows, dims, eps, &err);
        double ms = t.ms();
        std::vector<uint16_t> got(xb.size());
        d2h(q, got.data(), dy, xb.size());
        free(dx, q); free(dw, q); free(dy, q);
        // metrics vs host ref (bf16 arrays)
        double num = 0, den = 0, maxabs = 0; bool finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(r);
            num += e * e; den += double(r) * double(r);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        // bf16-level: identical is expected; allow 1 bf16 ulp tolerance -> relL2 ~ 4e-3
        bool pass = ok && finite && relL2 < 5e-3;
        char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d dims=%d", rows, dims);
        report("rmsnorm_bf16", shape, relL2, maxabs, finite, pass, ms);
    }
}

void test_swiglu(sycl::queue& q) {
    for (auto [rows, ffn] : std::vector<std::pair<int,int>>{{4, 64}, {16, 128}, {8, 32}}) {
        auto gf = synth_f32(static_cast<size_t>(rows) * ffn, 21 + rows);
        auto uf = synth_f32(static_cast<size_t>(rows) * ffn, 31 + rows);
        auto gb = to_bf16_bits(gf), ub = to_bf16_bits(uf);
        // host ref
        std::vector<uint16_t> ref(gb.size());
        xpu_elementwise::ElementwiseXpu host; sycl::queue hq;
        std::vector<__hip_bfloat16> hg(gb.size()), hu(ub.size()), ho(gb.size());
        for (size_t i = 0; i < gb.size(); ++i) { hg[i] = __hip_bfloat16(gb[i]); hu[i] = __hip_bfloat16(ub[i]); }
        host.swiglu_bf16(hg.data(), hu.data(), ho.data(), rows, ffn, hq, nullptr);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = ho[i].bits;
        uint16_t *dg = static_cast<uint16_t*>(malloc_device(gb.size() * 2, q));
        uint16_t *du = static_cast<uint16_t*>(malloc_device(ub.size() * 2, q));
        uint16_t *do_ = static_cast<uint16_t*>(malloc_device(gb.size() * 2, q));
        h2d(q, dg, gb.data(), gb.size()); h2d(q, du, ub.data(), ub.size());
        std::string err; Timer t;
        bool ok = xpu_elementwise::sycl_smoke::swiglu_bf16_device(
            q, reinterpret_cast<const __hip_bfloat16*>(dg),
            reinterpret_cast<const __hip_bfloat16*>(du),
            reinterpret_cast<__hip_bfloat16*>(do_), rows, ffn, &err);
        double ms = t.ms();
        std::vector<uint16_t> got(gb.size());
        d2h(q, got.data(), do_, gb.size());
        free(dg, q); free(du, q); free(do_, q);
        double num = 0, den = 0, maxabs = 0; bool finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(r);
            num += e * e; den += double(r) * double(r);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        bool pass = ok && finite && relL2 < 5e-3;
        char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d ffn=%d", rows, ffn);
        report("swiglu_bf16", shape, relL2, maxabs, finite, pass, ms);
    }
}

void test_residual(sycl::queue& q) {
    const int n = 1024;
    auto xf = synth_f32(n, 41), df = synth_f32(n, 51);
    auto xb = to_bf16_bits(xf), db = to_bf16_bits(df);
    std::vector<uint16_t> ref(n);
    xpu_elementwise::ElementwiseXpu host; sycl::queue hq;
    std::vector<__hip_bfloat16> hx(n), hd(n), ho(n);
    for (int i = 0; i < n; ++i) { hx[i] = __hip_bfloat16(xb[i]); hd[i] = __hip_bfloat16(db[i]); }
    host.residual_add_bf16(hx.data(), hd.data(), ho.data(), n, hq, nullptr);
    for (int i = 0; i < n; ++i) ref[i] = ho[i].bits;
    uint16_t *dx = static_cast<uint16_t*>(malloc_device(n * 2, q));
    uint16_t *dd = static_cast<uint16_t*>(malloc_device(n * 2, q));
    uint16_t *do_ = static_cast<uint16_t*>(malloc_device(n * 2, q));
    h2d(q, dx, xb.data(), n); h2d(q, dd, db.data(), n);
    std::string err; Timer t;
    bool ok = xpu_elementwise::sycl_smoke::residual_add_bf16_device(
        q, reinterpret_cast<const __hip_bfloat16*>(dx),
        reinterpret_cast<const __hip_bfloat16*>(dd),
        reinterpret_cast<__hip_bfloat16*>(do_), n, &err);
    double ms = t.ms();
    std::vector<uint16_t> got(n);
    d2h(q, got.data(), do_, n);
    free(dx, q); free(dd, q); free(do_, q);
    double num = 0, den = 0, maxabs = 0; bool finite = true;
    for (int i = 0; i < n; ++i) {
        float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
        if (!std::isfinite(g)) finite = false;
        double e = double(g) - double(r);
        num += e * e; den += double(r) * double(r);
        maxabs = std::max(maxabs, std::fabs(e));
    }
    double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    report("residual_add_bf16", "n=1024", relL2, maxabs, finite, ok && finite && relL2 < 5e-3, ms);
}

void test_gated_residual(sycl::queue& q) {
    const int n = 1024;
    auto xf = synth_f32(n, 61), gf = synth_f32(n, 71), vf = synth_f32(n, 81);
    auto xb = to_bf16_bits(xf), gb = to_bf16_bits(gf), vb = to_bf16_bits(vf);
    std::vector<uint16_t> ref(n);
    xpu_elementwise::ElementwiseXpu host; sycl::queue hq;
    std::vector<__hip_bfloat16> hx(n), hg(n), hv(n), ho(n);
    for (int i = 0; i < n; ++i) { hx[i] = __hip_bfloat16(xb[i]); hg[i] = __hip_bfloat16(gb[i]); hv[i] = __hip_bfloat16(vb[i]); }
    host.gated_residual_bf16(hx.data(), hg.data(), hv.data(), ho.data(), n, hq, nullptr);
    for (int i = 0; i < n; ++i) ref[i] = ho[i].bits;
    uint16_t *dx = static_cast<uint16_t*>(malloc_device(n * 2, q));
    uint16_t *dg = static_cast<uint16_t*>(malloc_device(n * 2, q));
    uint16_t *dv = static_cast<uint16_t*>(malloc_device(n * 2, q));
    uint16_t *do_ = static_cast<uint16_t*>(malloc_device(n * 2, q));
    h2d(q, dx, xb.data(), n); h2d(q, dg, gb.data(), n); h2d(q, dv, vb.data(), n);
    std::string err; Timer t;
    bool ok = xpu_elementwise::sycl_smoke::gated_residual_bf16_device(
        q, reinterpret_cast<const __hip_bfloat16*>(dx),
        reinterpret_cast<const __hip_bfloat16*>(dg),
        reinterpret_cast<const __hip_bfloat16*>(dv),
        reinterpret_cast<__hip_bfloat16*>(do_), n, &err);
    double ms = t.ms();
    std::vector<uint16_t> got(n);
    d2h(q, got.data(), do_, n);
    free(dx, q); free(dg, q); free(dv, q); free(do_, q);
    double num = 0, den = 0, maxabs = 0; bool finite = true;
    for (int i = 0; i < n; ++i) {
        float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
        if (!std::isfinite(g)) finite = false;
        double e = double(g) - double(r);
        num += e * e; den += double(r) * double(r);
        maxabs = std::max(maxabs, std::fabs(e));
    }
    double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    report("gated_residual_bf16", "n=1024", relL2, maxabs, finite, ok && finite && relL2 < 5e-3, ms);
}

void test_qk_rope(sycl::queue& q) {
    for (auto [S, H, D, rot] : std::vector<std::tuple<int,int,int,int>>{
             {16, 4, 64, 32}, {32, 8, 128, 96}, {8, 2, 64, 0}}) {
        const int64_t stride = 3LL * H * D;
        const int64_t total = S * stride;
        auto xf = synth_f32(total, 91 + S);
        auto xb = to_bf16_bits(xf);
        const int half = rot / 2;
        auto cosf = synth_f32(static_cast<size_t>(S) * std::max(1, half), 101 + S, 0.9f);
        auto sinf = synth_f32(static_cast<size_t>(S) * std::max(1, half), 111 + S, 0.9f);
        std::vector<uint16_t> ref = xb;
        xpu_elementwise::ElementwiseXpu host; sycl::queue hq;
        std::vector<__hip_bfloat16> hqkv(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) hqkv[i] = __hip_bfloat16(ref[i]);
        // host reference needs cos/sin rows of half_rot; for rot=0 pass dummy.
        std::vector<float> cz(static_cast<size_t>(S) * std::max(1, half), 1.0f), sz(static_cast<size_t>(S) * std::max(1, half), 0.0f);
        host.qk_rmsnorm_rope(hqkv.data(), S, H, D, rot, cz.data(), sz.data(), 1e-5f, hq, nullptr);
        // Use our cos/sin instead: rerun reference manually with cos/sin (host stub takes arrays)
        host.qk_rmsnorm_rope(hqkv.data(), S, H, D, rot, cosf.data(), sinf.data(), 1e-5f, hq, nullptr);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = hqkv[i].bits;

        uint16_t* dqkv = static_cast<uint16_t*>(malloc_device(total * 2, q));
        float* dcos = static_cast<float*>(malloc_device(cosf.size() * 4, q));
        float* dsin = static_cast<float*>(malloc_device(sinf.size() * 4, q));
        uint16_t* din = static_cast<uint16_t*>(malloc_device(total * 2, q));
        h2d(q, din, xb.data(), total);
        q.memcpy(dqkv, din, total * 2).wait();
        h2d(q, dcos, cosf.data(), cosf.size());
        h2d(q, dsin, sinf.data(), sinf.size());
        std::string err; Timer t;
        bool ok = xpu_elementwise::sycl_smoke::qk_rmsnorm_rope_device(
            q, reinterpret_cast<__hip_bfloat16*>(dqkv), S, H, D, rot, dcos, dsin, 1e-5f, &err);
        double ms = t.ms();
        std::vector<uint16_t> got(total);
        d2h(q, got.data(), dqkv, total);
        free(dqkv, q); free(dcos, q); free(dsin, q); free(din, q);
        double num = 0, den = 0, maxabs = 0; bool finite = true;
        for (size_t i = 0; i < total; ++i) {
            float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(r);
            num += e * e; den += double(r) * double(r);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        char shape[64]; std::snprintf(shape, sizeof(shape), "S=%d H=%d D=%d rot=%d", S, H, D, rot);
        report("qk_rmsnorm_rope", shape, relL2, maxabs, finite, ok && finite && relL2 < 5e-3, ms);
    }
}

void test_gemm(sycl::queue& q) {
    for (auto [M, N, K] : std::vector<std::tuple<int,int,int>>{{16, 32, 32}, {32, 64, 64}, {64, 64, 32}}) {
        auto af = synth_f32(static_cast<size_t>(M) * K, 121 + M, 0.5f);
        auto wf = synth_f32(static_cast<size_t>(N) * K, 131 + N, 0.5f);
        auto bf = synth_f32(static_cast<size_t>(N), 141 + N, 0.2f);
        auto ab = to_bf16_bits(af), wb = to_bf16_bits(wf);
        std::vector<uint16_t> ref(static_cast<size_t>(M) * N);
        xpu_elementwise::ElementwiseXpu host; sycl::queue hq;
        std::vector<__hip_bfloat16> ha(ab.size()), hw(wb.size()), hc(ref.size());
        for (size_t i = 0; i < ab.size(); ++i) ha[i] = __hip_bfloat16(ab[i]);
        for (size_t i = 0; i < wb.size(); ++i) hw[i] = __hip_bfloat16(wb[i]);
        host.gemm_bf16_f32acc_bias_bf16out(ha.data(), hw.data(), bf.data(), hc.data(), M, N, K,
                                          false, 0, hq, nullptr);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = hc[i].bits;
        uint16_t* da = static_cast<uint16_t*>(malloc_device(ab.size() * 2, q));
        uint16_t* dw = static_cast<uint16_t*>(malloc_device(wb.size() * 2, q));
        float* dbias = static_cast<float*>(malloc_device(bf.size() * 4, q));
        uint16_t* dc = static_cast<uint16_t*>(malloc_device(ref.size() * 2, q));
        h2d(q, da, ab.data(), ab.size()); h2d(q, dw, wb.data(), wb.size());
        h2d(q, dbias, bf.data(), bf.size());
        std::string err; Timer t;
        bool ok = xpu_elementwise::sycl_smoke::gemm_bf16_f32acc_bias_bf16out_device(
            q, reinterpret_cast<const __hip_bfloat16*>(da),
            reinterpret_cast<const __hip_bfloat16*>(dw), dbias,
            reinterpret_cast<__hip_bfloat16*>(dc), M, N, K, &err);
        double ms = t.ms();
        std::vector<uint16_t> got(ref.size());
        d2h(q, got.data(), dc, ref.size());
        free(da, q); free(dw, q); free(dbias, q); free(dc, q);
        double num = 0, den = 0, maxabs = 0; bool finite = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            float g = bf16_bits_to_f32(got[i]), r = bf16_bits_to_f32(ref[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(r);
            num += e * e; den += double(r) * double(r);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        double relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        char shape[64]; std::snprintf(shape, sizeof(shape), "M=%d N=%d K=%d", M, N, K);
        report("gemm_bf16_f32acc_bias", shape, relL2, maxabs, finite, ok && finite && relL2 < 5e-3, ms);
    }
}

}  // namespace

int main() {
    try {
        sycl::queue q;
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_rmsnorm(q);
        test_swiglu(q);
        test_residual(q);
        test_gated_residual(q);
        test_qk_rope(q);
        test_gemm(q);
        std::printf("SUMMARY elementwise: %d PASS / %d FAIL\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
