// Phase-7: high-precision attention fallback bridge (original code, Apache-2.0).
// The omni_xpu_kernel lgrf_sdp sidecar exposes two fp16-input kernels
// (sdp_fp16 / sdp_fp16_fast) next to the bf16 one.  Its bf16 kernel accumulates
// SxV in bf16 (7-bit mantissa, running sum) which costs ~3.7e-2 relL2 at
// S=4768; the fp16 kernels keep an fp16 accumulator (10-bit mantissa) and
// measured 2.9e-3 against an fp32 reference on the real q/k/v of layer 0.
// This bridge rides the same dlopen'd sidecar (runtime artifact, Apache-2.0)
// and only adds layout conversion kernels written here.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <cstdlib>

namespace xuan_xpu_p7 {
using bf16 = sycl::ext::oneapi::bfloat16;
using f16 = sycl::half;
// Phase-7: the sidecar's fp16 kernels accumulate SxV in an fp16 accumulator.  On
// H3's outlier-heavy late layers (layer 48-49, extreme logits: sum(exp(logit-max)) ~ 2e4,
// V absmax ~ 4e3) that accumulator overflows fp16 (65504) and the output becomes inf.
// Pre-scaling V by 2^-3 keeps every partial sum inside fp16; the exponent shift is
// lossless for normal values (V is bf16 -> f16, 8-bit mantissa either way).
static float g_vscale = 1.0f;
static float g_outscale = 1.0f;
extern "C" void p7_attn_fp16_set_vscale(float vscale) {
    if (vscale > 0.0f) { g_vscale = vscale; g_outscale = 1.0f / vscale; }
}
namespace {
using sdp_fn = void (*)(void*, void*, void*, void*, void*, int, int, int, int, void*);
struct Sidecar {
    void* h = nullptr;
    sdp_fn fp16 = nullptr, fp16_fast = nullptr;
    std::string err;
};
static Sidecar g_sc;

static const char* default_path() {
    return "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so";
}

// packed qkv [S,3*H*D] bf16 -> q/k/v [1,S,H,D] f16 (q exact: bf16 -> f16 is exact for normal range)
static void gather_qkv_f16(const bf16* __restrict__ qkv, f16* __restrict__ q, f16* __restrict__ k,
                           f16* __restrict__ v, int32_t S, int32_t Sp, int32_t H, int32_t D, sycl::queue& qu) {
    const int32_t inner = H * D;
    const float vsc = g_vscale;
    const int64_t total = (int64_t)S * inner;
    const int64_t per = inner / 8;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 8831>>(sycl::range<1>((size_t)(total / 8)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t)id[0];
            const int64_t row = i / per, col = i % per;
            const int64_t base = (row * 3 * inner) + col * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q[i * 8 + j] = (f16)(float)qkv[base + j];
                k[i * 8 + j] = (f16)(float)qkv[base + inner + j];
                v[i * 8 + j] = (f16)((float)qkv[base + 2 * inner + j] * vsc);
            }
        });
    });
    // zero-pad K/V rows [S, Sp)
    if (Sp > S) {
        const int64_t n = (int64_t)(Sp - S) * inner;
        qu.submit([&](sycl::handler& hd) {
            hd.parallel_for<std::integral_constant<int, 8832>>(sycl::range<1>((size_t)n), [=](sycl::id<1> id) {
                k[(int64_t)S * inner + id[0]] = (f16)0.0f;
                v[(int64_t)S * inner + id[0]] = (f16)0.0f;
            });
        });
    }
}

static void out_f16_to_bf16(const f16* __restrict__ src, bf16* __restrict__ dst, int64_t n, sycl::queue& qu) {
    const float osc = g_outscale;
    qu.submit([&](sycl::handler& hd) {
        hd.parallel_for<std::integral_constant<int, 8833>>(sycl::range<1>((size_t)(n / 8)), [=](sycl::id<1> id) {
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[(int64_t)id[0] * 8 + j] = (bf16)((float)src[(int64_t)id[0] * 8 + j] * osc);
        });
    });
}

struct Scratch {
    f16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
    float* alpha = nullptr;
    int64_t cap = 0; int64_t cap_h = 0; int64_t cap_sp = 0; sycl::queue* qy = nullptr;
};
static Scratch g_scr;
static bool ensure(sycl::queue* q, int64_t S, int64_t Sp, int64_t H, int64_t D) {
    const int64_t inner = H * D;
    if (g_scr.qy == q && g_scr.cap >= S && g_scr.cap_sp >= Sp && g_scr.cap_h >= H) return true;
    if (g_scr.qy && g_scr.qy != q) return false;
    auto fr = [&](void* p) { if (p) sycl::free(p, *q); };
    fr(g_scr.q); fr(g_scr.k); fr(g_scr.v); fr(g_scr.o); fr(g_scr.alpha);
    g_scr = Scratch{};
    g_scr.q = sycl::malloc_device<f16>((size_t)S * inner, *q);
    g_scr.k = sycl::malloc_device<f16>((size_t)Sp * inner, *q);
    g_scr.v = sycl::malloc_device<f16>((size_t)Sp * inner, *q);
    g_scr.o = sycl::malloc_device<f16>((size_t)S * inner, *q);
    g_scr.alpha = sycl::malloc_device<float>((size_t)H * D, *q);
    if (!g_scr.q || !g_scr.k || !g_scr.v || !g_scr.o || !g_scr.alpha) return false;
    q->fill(g_scr.alpha, 1.0f, (size_t)H * D);
    g_scr.cap = S; g_scr.cap_sp = Sp; g_scr.cap_h = H; g_scr.qy = q;
    return true;
}
}  // namespace

extern "C" const char* p7_attn_fp16_error() { return g_sc.err.c_str(); }

// qkv [S, 3*H*D] bf16 (H*D multiple of 8), out [S,H*D] bf16.  D must be 128.
// variant: 0 = sdp_fp16 (clamped compensation), 1 = sdp_fp16_fast
extern "C" int launch_attn_fp16(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                                float scale, int variant, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D != 128) return 1;
    const float exp_scale = 1.0f / std::sqrt((float)D);
    if (std::fabs(scale - exp_scale) > 1e-6f) return 2;
    if (!g_sc.h) {
        void* h = dlopen(default_path(), RTLD_NOW | RTLD_LOCAL);
        if (!h) { g_sc.err = dlerror() ? dlerror() : "dlopen failed"; return 3; }
        g_sc.fp16 = reinterpret_cast<sdp_fn>(dlsym(h, "sdp_fp16"));
        g_sc.fp16_fast = reinterpret_cast<sdp_fn>(dlsym(h, "sdp_fp16_fast"));
        if (!g_sc.fp16 || !g_sc.fp16_fast) { g_sc.err = "dlsym fp16 failed"; return 4; }
        g_sc.h = h;
    }
    const int32_t inner = H * D;
    const int32_t Sp = (S + 63) / 64 * 64;
    if (!ensure(q, S, Sp, H, D)) return 5;
    {
        float f = 0.125f;  // default V pre-scale (2^-3): keeps fp16 SxV accumulation inside range
        if (const char* ve = getenv("P7_ATTN_F16_VSCALE")) { float e = (float)atof(ve); if (e > 0.0f) f = e; }
        g_vscale = f; g_outscale = 1.0f / f;
    }
    gather_qkv_f16(qkv, g_scr.q, g_scr.k, g_scr.v, S, Sp, H, D, *q);
    sdp_fn fn = variant ? g_sc.fp16_fast : g_sc.fp16;
    fn(g_scr.q, g_scr.k, g_scr.v, g_scr.alpha, g_scr.o, S, S, H, H, (void*)q);
    out_f16_to_bf16(g_scr.o, out, (int64_t)S * inner, *q);
    return 0;
}

}  // namespace xuan_xpu_p7
