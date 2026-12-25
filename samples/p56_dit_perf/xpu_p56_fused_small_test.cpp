// Phase-56 small-scale device parity harness for the xpu-dit-perf-opt fused
// wrappers (B13 wiring check).  Compiles with icpx -fsycl.
//   fused KV  (device kernels) vs ref_kv_projection  (host reference)
//   fused MLP (device kernels) vs ref_mlp_swiglu    (host reference)
// Synthetic data (deterministic); real model dims (HIDDEN/INNER/FFN), small R.
// Single process, single queue; every launch <= 98,304 WI (enforced inside the
// wired wrapper by tiling).
#include "xpu_dit_perf_opt/dit_perf_opt.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

using namespace xpu_dit_perf_opt;

static double relL2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - (double)b[i]; num += d*d; den += (double)b[i]*(double)b[i]; }
    return den > 0 ? std::sqrt(num/den) : 0.0;
}

static std::vector<float> to_f32_half(const std::vector<__hip_half>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = (float)v[i];
    return o;
}
static std::vector<float> to_f32_bf16(const std::vector<__hip_bfloat16>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = (float)v[i];
    return o;
}

int main() {
    sycl::queue q;
    std::printf("queue device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const int32_t h = kHidden, inner = kInner, ffn = kFfn, qkv = 3 * inner;
    const int32_t R = 4, S = 8, Sp = 64, row_offset = 0;  // tiny chunk inside Sp
    const float vscale = 0.125f;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui(-60, 60);

    auto fill_bf16 = [&](std::vector<__hip_bfloat16>& v, size_t n, float lo, float hi) {
        v.resize(n); std::uniform_real_distribution<float> d(lo, hi);
        for (size_t i = 0; i < n; ++i) v[i] = (__hip_bfloat16)d(rng);
    };
    auto fill_i8 = [&](std::vector<int8_t>& v, size_t n) { v.resize(n); for (size_t i = 0; i < n; ++i) v[i] = (int8_t)ui(rng); };
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float lo, float hi) { v.resize(n); std::uniform_real_distribution<float> d(lo, hi); for (size_t i = 0; i < n; ++i) v[i] = d(rng); };

    // ---- synthetic data (host) ----
    std::vector<__hip_bfloat16> h_x(R * h), h_n1(h), h_n2(h), h_qn(kHeadDim), h_kn(kHeadDim), h_shift(h), h_scale(h);
    fill_bf16(h_x, R * h, -2.f, 2.f);
    fill_bf16(h_n1, h, 0.5f, 1.5f); fill_bf16(h_n2, h, 0.5f, 1.5f);
    fill_bf16(h_qn, kHeadDim, 0.5f, 1.5f); fill_bf16(h_kn, kHeadDim, 0.5f, 1.5f);
    fill_bf16(h_shift, h, -1.f, 1.f); fill_bf16(h_scale, h, -0.5f, 0.5f);
    std::vector<int32_t> h_mod_row(R, 0);
    std::vector<float> h_cos(R * 48), h_sin(R * 48);
    fill_f32(h_cos, R * 48, -1.f, 1.f); fill_f32(h_sin, R * 48, -1.f, 1.f);

    std::vector<int8_t> h_wqkv((size_t)qkv * h), h_wfc1((size_t)kFc1Combined * h), h_wfc2((size_t)h * ffn);
    fill_i8(h_wqkv, (size_t)qkv * h); fill_i8(h_wfc1, (size_t)kFc1Combined * h); fill_i8(h_wfc2, (size_t)h * ffn);
    std::vector<float> h_sqkv(qkv), h_sfc1(kFc1Combined), h_sfc2(h);
    fill_f32(h_sqkv, qkv, 0.001f, 0.01f); fill_f32(h_sfc1, kFc1Combined, 0.001f, 0.01f); fill_f32(h_sfc2, h, 0.001f, 0.01f);

    // ---- device copies ----
    auto dm = [&](auto* p, size_t n, const char* what) {
        using T = std::remove_pointer_t<decltype(p)>;
        T* d = sycl::malloc_device<T>(n, q);
        if (!d) { std::printf("alloc fail %s\n", what); std::exit(2); }
        q.memcpy(d, p, n * sizeof(T)).wait();
        return d;
    };
    __hip_bfloat16* d_x = dm(h_x.data(), h_x.size(), "x");
    __hip_bfloat16* d_n1 = dm(h_n1.data(), h_n1.size(), "n1");
    __hip_bfloat16* d_n2 = dm(h_n2.data(), h_n2.size(), "n2");
    __hip_bfloat16* d_qn = dm(h_qn.data(), h_qn.size(), "qn");
    __hip_bfloat16* d_kn = dm(h_kn.data(), h_kn.size(), "kn");
    __hip_bfloat16* d_shift = dm(h_shift.data(), h_shift.size(), "shift");
    __hip_bfloat16* d_scale = dm(h_scale.data(), h_scale.size(), "scale");
    int32_t* d_mod = dm(h_mod_row.data(), h_mod_row.size(), "modrow");
    float* d_cos = dm(h_cos.data(), h_cos.size(), "cos");
    float* d_sin = dm(h_sin.data(), h_sin.size(), "sin");
    int8_t* d_wqkv = dm(h_wqkv.data(), h_wqkv.size(), "wqkv");
    int8_t* d_wfc1 = dm(h_wfc1.data(), h_wfc1.size(), "wfc1");
    int8_t* d_wfc2 = dm(h_wfc2.data(), h_wfc2.size(), "wfc2");
    float* d_sqkv = dm(h_sqkv.data(), h_sqkv.size(), "sqkv");
    float* d_sfc1 = dm(h_sfc1.data(), h_sfc1.size(), "sfc1");
    float* d_sfc2 = dm(h_sfc2.data(), h_sfc2.size(), "sfc2");

    __hip_half *d_q = sycl::malloc_device<__hip_half>((size_t)R * inner, q);
    __hip_half *d_k = sycl::malloc_device<__hip_half>((size_t)Sp * inner, q);
    __hip_half *d_v = sycl::malloc_device<__hip_half>((size_t)Sp * inner, q);
    __hip_bfloat16 *d_delta = sycl::malloc_device<__hip_bfloat16>((size_t)R * h, q);
    if (!d_q || !d_k || !d_v || !d_delta) { std::printf("scratch alloc fail\n"); return 2; }
    q.memset(d_k, 0, (size_t)Sp * inner * 2).wait();
    q.memset(d_v, 0, (size_t)Sp * inner * 2).wait();

    DitLayerWeights dlw;
    dlw.wqkv = {d_wqkv, d_sqkv, qkv, h};
    dlw.wfc1 = {d_wfc1, d_sfc1, kFc1Combined, h};
    dlw.wfc2 = {d_wfc2, d_sfc2, h, ffn};
    dlw.n1 = d_n1; dlw.n2 = d_n2; dlw.qn = d_qn; dlw.kn = d_kn;

    DitPerfOptConfig cfg;  // real dims; toggles on for this call only
    cfg.use_fused_kv = true; cfg.use_fused_mlp = true; cfg.fail_closed = true;
    cfg.chunk_rows = R;

    // ---- fused KV (device kernels) ----
    FusedKvResult kvr;
    bool ok = launch_fused_kv_projection(q, d_x, dlw, d_shift, d_scale, d_mod,
                                         d_cos, d_sin, d_q, d_k, d_v,
                                         R, S, Sp, row_offset, vscale, cfg, &kvr);
    std::printf("fused_kv ok=%d err='%s' launches=%lld\n", (int)ok, kvr.err.c_str(), (long long)kvr.kernel_launches);
    if (!ok) return 3;
    std::vector<__hip_half> hq((size_t)R * inner), hk((size_t)Sp * inner), hv((size_t)Sp * inner);
    q.memcpy(hq.data(), d_q, hq.size() * 2).wait();
    q.memcpy(hk.data(), d_k, hk.size() * 2).wait();
    q.memcpy(hv.data(), d_v, hv.size() * 2).wait();

    // ---- host reference ----
    std::vector<__hip_half> rq((size_t)R * inner, 0), rk((size_t)Sp * inner, 0), rv((size_t)Sp * inner, 0);
    std::string rerr;
    bool rok = ref_kv_projection(h_x.data(), dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                                 h_cos.data(), h_sin.data(), rq.data(), rk.data(), rv.data(),
                                 R, S, Sp, row_offset, vscale, cfg, &rerr);
    std::printf("ref_kv ok=%d err='%s'\n", (int)rok, rerr.c_str());
    if (!rok) return 3;
    // compare only the rows the fused path wrote: q rows [0,R), k/v rows [row_offset, row_offset+R) -> and k/v zero rows beyond.
    std::vector<float> fq = to_f32_half(hq), rq32 = to_f32_half(rq);
    std::vector<float> fk, rk32, fv, rv32;
    for (int32_t i = 0; i < Sp; ++i) for (int32_t j = 0; j < inner; ++j) {
        fk.push_back((float)hk[(size_t)i * inner + j]); rk32.push_back((float)rk[(size_t)i * inner + j]);
        fv.push_back((float)hv[(size_t)i * inner + j]); rv32.push_back((float)rv[(size_t)i * inner + j]);
    }
    std::printf("KV relL2: q=%.3e k=%.3e v=%.3e\n", relL2(fq, rq32), relL2(fk, rk32), relL2(fv, rv32));
    // max abs on k/v and finite check
    auto finite = [](const std::vector<float>& v){ for (float x : v) if (!std::isfinite(x)) return false; return true; };
    std::printf("finite: q=%d k=%d v=%d\n", (int)finite(fq), (int)finite(fk), (int)finite(fv));

    // ---- fused MLP (device kernels) ----
    FusedMlpResult mlpr;
    ok = launch_fused_mlp_swiglu(q, d_x, dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mlpr);
    std::printf("fused_mlp ok=%d err='%s' launches=%lld\n", (int)ok, mlpr.err.c_str(), (long long)mlpr.kernel_launches);
    if (!ok) return 3;
    std::vector<__hip_bfloat16> hdelta((size_t)R * h);
    q.memcpy(hdelta.data(), d_delta, hdelta.size() * 2).wait();
    std::vector<__hip_bfloat16> rdelta((size_t)R * h, (__hip_bfloat16)0.f);
    rok = ref_mlp_swiglu(h_x.data(), dlw, h_shift.data(), h_scale.data(), h_mod_row.data(),
                         rdelta.data(), R, row_offset, cfg, &rerr);
    std::printf("ref_mlp ok=%d err='%s'\n", (int)rok, rerr.c_str());
    if (!rok) return 3;
    std::vector<float> fd = to_f32_bf16(hdelta), rd = to_f32_bf16(rdelta);
    std::printf("MLP relL2: delta=%.3e finite=%d\n", relL2(fd, rd), (int)finite(fd));
    return 0;
}
