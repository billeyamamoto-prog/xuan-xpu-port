// smoke_attn.cpp — phase 20 GPU smoke: xpu-bf16-attn device kernel
// (bf16_flash_kernel via launch_attn_bf16_flash_xpu) vs the host reference
// bf16_flash_reference_f32.  Small S (64/128/256), small H (2..8), D=64/128,
// causal and non-causal.  Synthetic bf16 data only.
#include "smoke_common.hpp"
#include "xpu_bf16_attn.hpp"

#include <cstdio>
#include <vector>
#include <cmath>

using namespace p20;

namespace {
int g_pass = 0, g_fail = 0;

void report(const char* op, const char* shape, double relL2, double maxabs, bool finite,
            bool pass, double ms) {
    std::printf("%-22s %-30s relL2=%.3e maxabs=%.3e finite=%s %s %.3f ms\n", op, shape,
                relL2, maxabs, finite ? "yes" : "NO", pass ? "PASS" : "FAIL", ms);
    if (pass) ++g_pass; else ++g_fail;
}

void run_case(sycl::queue& q, int S, int H, int D, bool causal) {
    const size_t n = static_cast<size_t>(S) * H * D;
    auto qf = synth_f32(n, 1001 + S, 1.0f);
    auto kf = synth_f32(n, 1011 + S, 1.0f);
    auto vf = synth_f32(n, 1021 + S, 1.0f);
    auto qb = to_bf16_bits(qf), kb = to_bf16_bits(kf), vb = to_bf16_bits(vf);

    // host reference (f32 out [S,H,D])
    std::vector<__hip_bfloat16> hq(n), hk(n), hv(n);
    for (size_t i = 0; i < n; ++i) {
        hq[i] = __hip_bfloat16(qb[i]);
        hk[i] = __hip_bfloat16(kb[i]);
        hv[i] = __hip_bfloat16(vb[i]);
    }
    std::vector<float> ref(n);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    xpu_bf16_attn::bf16_flash_reference_f32(hq.data(), hk.data(), hv.data(), ref.data(),
                                            S, H, D, scale, causal);

    // device
    uint16_t *dq = static_cast<uint16_t*>(sycl::malloc_device(n * 2, q));
    uint16_t *dk = static_cast<uint16_t*>(sycl::malloc_device(n * 2, q));
    uint16_t *dv = static_cast<uint16_t*>(sycl::malloc_device(n * 2, q));
    uint16_t *dout = static_cast<uint16_t*>(sycl::malloc_device(n * 2, q));
    h2d(q, dq, qb.data(), n); h2d(q, dk, kb.data(), n); h2d(q, dv, vb.data(), n);
    const int64_t row_stride = static_cast<int64_t>(H) * D;
    xpu_bf16_attn::Bf16AttnConfig cfg;
    cfg.D = D; cfg.block_q = 64; cfg.block_kv = 64; cfg.causal = causal;
    cfg.output_f16 = false; cfg.attn_scale = scale; cfg.use_xmx = false;
    Timer t;
    auto ev = xpu_bf16_attn::launch_attn_bf16_flash_xpu(
        q, reinterpret_cast<const __hip_bfloat16*>(dq), row_stride,
        reinterpret_cast<const __hip_bfloat16*>(dk), row_stride,
        reinterpret_cast<const __hip_bfloat16*>(dv), row_stride,
        dout, row_stride, S, H, D, scale, cfg);
    ev.wait_and_throw();
    double ms = t.ms();
    std::vector<uint16_t> got(n);
    d2h(q, got.data(), dout, n);
    sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(dout, q);

    double relL2 = 0, maxabs = 0; bool finite = true;
    {
        double num = 0, den = 0;
        for (size_t i = 0; i < n; ++i) {
            float g = bf16_bits_to_f32(got[i]);
            if (!std::isfinite(g)) finite = false;
            double e = double(g) - double(ref[i]);
            num += e * e; den += double(ref[i]) * double(ref[i]);
            maxabs = std::max(maxabs, std::fabs(e));
        }
        relL2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    }
    char shape[80];
    std::snprintf(shape, sizeof(shape), "S=%d H=%d D=%d causal=%d", S, H, D, causal ? 1 : 0);
    // tolerance: bf16 output rounding ~ 4e-3 relative; expect relL2 ~ 0
    report("bf16_flash_attn", shape, relL2, maxabs, finite, finite && relL2 < 1.5e-2, ms);
}

}  // namespace

int main() {
    try {
        sycl::queue q;
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        // basic shapes first (S=64, H=2, D=64) then larger
        run_case(q, 64, 2, 64, true);
        run_case(q, 64, 2, 64, false);
        run_case(q, 128, 4, 64, true);
        run_case(q, 128, 4, 128, false);
        run_case(q, 256, 2, 128, true);
        std::printf("SUMMARY attn: %d PASS / %d FAIL\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 2;
    }
}
