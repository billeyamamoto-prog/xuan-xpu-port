// test_av_vd_audio_fastpath_wiring.cpp — Phase 29 (item 103) host test for the
// audio VAE BF16 fast-path wiring (xpu-av-vd AudioVaeConfig::use_vae_fastpath).
//
// Pure host C++20, no GPU: verifies the *wiring* contract:
//   1. AudioVaeConfig::use_vae_fastpath defaults to false (Phase-15 f32 path
//      unchanged unless opted in).
//   2. set_use_vae_fastpath(true/false) toggles the flag.
//   3. The perf-opt config still reports BF16 enabled, F16 fail-closed.
//   4. The fallback contract: in FP32 mode / host build (no XPU_USE_ONEDNN)
//      the conv1d/linear/rvq fast-path calls return false + err → the audio
//      VAE keeps its scalar SYCL kernels.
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
    // 1. Audio VAE config default: fast path off (Phase-15 f32 baseline intact).
    xpu_av_vd::AudioVaeConfig ac;
    CHECK(ac.use_vae_fastpath == false);
    CHECK(ac.latent_channels == 32);
    CHECK(ac.latent_dim == 2048);
    CHECK(ac.hop_length == 800);

    // 2. The config field is a plain bool a caller can flip (the class setter
    //    set_use_vae_fastpath() mirrors it; not instantiated here because the
    //    audio VAE class body lives in the SYCL translation unit).
    {
        xpu_av_vd::AudioVaeConfig c2;
        c2.use_vae_fastpath = true;
        CHECK(c2.use_vae_fastpath == true);
        c2.use_vae_fastpath = false;
        CHECK(c2.use_vae_fastpath == false);
    }

    // 3. Perf-opt config: BF16 default enabled; F16 fail-closed (phase 24/28).
    vpo::VaePerfOptConfig cfg;
    CHECK(cfg.precision == vpo::VaePrecision::BF16);
    CHECK(cfg.use_xmx_conv1d == true);
    CHECK(cfg.use_xmx_linear == true);
    CHECK(cfg.is_fast_path_enabled() == true);
    vpo::VaePerfOptConfig f16;
    f16.precision = vpo::VaePrecision::F16;
    CHECK(f16.is_fast_path_enabled() == false);
    CHECK(vpo::kF16FastPathEnabled == false);

    // 4. Fallback contract on a host build (no XPU_USE_ONEDNN): the fast-path
    //    calls the audio bridges make return false + an error → scalar fallback.
#ifndef XPU_USE_ONEDNN
    {
        vpo::VaePerfOptXpu mgr;
        std::string err;
        CHECK(mgr.configure(vpo::VaePerfOptConfig{}, &err) == true);
        sycl::queue q;
        err.clear();
        int32_t oL = 0;
        const bool r1 = mgr.conv1d_bf16(q, nullptr, 1, 1, 4, nullptr, 1, 1, nullptr,
                                        nullptr, oL, &err);
        CHECK(r1 == false);
        CHECK(!err.empty());
        err.clear();
        const bool r2 = mgr.linear_bf16(q, nullptr, 1, 1, nullptr, 1, nullptr, nullptr, &err);
        CHECK(r2 == false);
        CHECK(!err.empty());
        err.clear();
        const bool r3 = mgr.conv_transpose1d_bf16(q, nullptr, 1, 1, 4, nullptr, 1, 3,
                                                  nullptr, nullptr, oL, &err);
        CHECK(r3 == false);
        CHECK(!err.empty());
    }
#endif

    std::printf("=== Results: passed=%d failed=%d ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
