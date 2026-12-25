// test_av_vd_fastpath_wiring.cpp — Phase 28 (item 102) host test for the
// xpu-vae-perf-opt BF16 fast-path wiring in the video VAE decoder config.
//
// Pure host C++20, no GPU, no SYCL device code: it verifies the *wiring*
// contract rather than numerics (numerics are the GPU smoke's job):
//   1. VideoVaeDecoderConfig::use_vae_fastpath defaults to false, so the
//      Phase-15 f32 baseline behaviour is unchanged unless a caller opts in.
//   2. The BF16 fast-path config defaults are as expected (precision BF16,
//      linear enabled) and FP32 disables the fast path (scalar fallback).
//   3. The fallback contract: a fast-path method that cannot run (FP32 mode,
//      disabled op) returns false with an error (the caller then uses f32).
//   4. VaePrecision::F16 is fail-closed: is_fast_path_enabled() == false.
//
// Build (host):  g++ -std=c++20 -I include -I ../xpu-vae-perf-opt/include ...
#include "xpu_av_vd_xpu.hpp"
#include "vae_perf_opt.hpp"

#include <cstdio>
#include <string>

namespace vpo = xpu_vae_perf_opt;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

int main() {
    // 1. Decoder config default: fast path off.
    xpu_av_vd::VideoVaeDecoderConfig vc;
    CHECK(vc.use_vae_fastpath == false);
    // Decoder defaults used by the Phase-15 baseline remain intact.
    CHECK(vc.z_channels == 24);
    CHECK(vc.decoder_dim == 2048);
    CHECK(vc.decoder_layers == 36);
    CHECK(vc.decoder_ffn_inner == 8192);

    // 2. Fast-path config defaults: BF16 precision, linear/attention/swiglu on.
    vpo::VaePerfOptConfig cfg;
    CHECK(cfg.precision == vpo::VaePrecision::BF16);
    CHECK(cfg.use_xmx_linear == true);
    CHECK(cfg.use_xmx_attention == true);
    CHECK(cfg.use_xmx_swiglu == true);
    CHECK(cfg.max_batch_items <= 98304);  // safety cap
    CHECK(cfg.is_fast_path_enabled() == true);

    // 3. FP32 mode disables the fast path (scalar fallback).
    vpo::VaePerfOptConfig fp32;
    fp32.precision = vpo::VaePrecision::FP32;
    CHECK(fp32.is_fast_path_enabled() == false);
    // A disabled op (use_xmx_linear=false) still reports enabled if others on;
    // check the all-off case reports disabled.
    vpo::VaePerfOptConfig off;
    off.use_xmx_conv3d = off.use_xmx_conv1d = off.use_xmx_linear = false;
    off.use_xmx_attention = off.use_xmx_swiglu = false;
    CHECK(off.is_fast_path_enabled() == false);

    // 4. F16 is fail-closed (Phase 24): is_fast_path_enabled() returns false so
    //    callers take the scalar fallback; the F16 device path is not reopened.
    vpo::VaePerfOptConfig f16;
    f16.precision = vpo::VaePrecision::F16;
    CHECK(f16.is_fast_path_enabled() == false);
    CHECK(vpo::kF16FastPathEnabled == false);

    // 5. The fast-path manager: configure() succeeds with defaults on host.
    vpo::VaePerfOptXpu mgr;
    std::string err;
    CHECK(mgr.configure(vpo::VaePerfOptConfig{}, &err) == true);
    CHECK(mgr.fast_path_enabled() == true);
    // Workspace-bound helpers are callable on host and return sane sizes.
    const size_t lin_ws = vpo::VaePerfOptXpu::linear_workspace_bytes(4, 8, 6);
    CHECK(lin_ws >= 64);  // at least the flag region
    // On a host build (no XPU_USE_ONEDNN) the linear fast path returns false +
    // an error, proving the fallback contract is wired (the decoder then uses
    // its f32 gemm_nt).  On the B70 SYCL build this call requires a device
    // pointer; guarded so the host test stays device-free.
#ifndef XPU_USE_ONEDNN
    {
        err.clear();
        sycl::queue q;
        const bool ran = mgr.linear_bf16(q, nullptr, 1, 1, nullptr, 1, nullptr,
                                         nullptr, &err);
        CHECK(ran == false);
        CHECK(!err.empty());
    }
#endif

    std::printf("=== Results: passed=%d failed=%d ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
