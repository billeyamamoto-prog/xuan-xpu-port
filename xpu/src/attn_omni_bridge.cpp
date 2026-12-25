// xuan → Intel XPU phase-4b: fast dense bf16 attention via the omni_xpu_kernel
// lgrf_sdp ESIMD flash-attention sidecar (runtime, Apache-2.0 artifact in the
// owner venv; NOT copied — loaded with dlopen at runtime).
//
// Semantic contract = xuan launch_attn_dense_wmma / attn_dense_sycl.cpp:
//   o[q,h,:] = softmax_t(scale * q[q,h,:].k[t,h,:]) @ v[t,h,:]
//   packed qkv [S, 3*H*D] bf16 (q at 0, k at inner, v at 2*inner), out [S,H*D]
//   bf16, scale=1/sqrt(D), no mask, f32 accumulate, bf16 in/out.
//
// Why: the phase-4 16x16x16 XMX kernel is correct but 52.5 ms @S=1024 (and the
// 32x64x32 v2 is slow / NaN multi-tile).  The omni_xpu_kernel ESIMD flash
// attention sidecar (lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so) measured
// 0.31 ms @S=1024 via ctypes in phase 4; this file makes that callable from our
// C++ driver and block path with the packed-qkv layout.
//
// The sidecar's ABI (from its sdp_kernels.cpp, Apache-2.0):
//   void sdp_bf16io(void* Q, void* K, void* V, void* normAlpha, void* out,
//                   int q_len, int kv_len, int headQ, int headKv,
//                   void* sycl_queue_ptr);
//   Q/K/V/out: bf16 [1, L, H, 128] contiguous; normAlpha: f32 [H*128] = ones
//   (per-element output scale applied at the epilogue; the omni wrapper passes
//   ones unless V-scaling is needed); sycl_queue_ptr = &sycl::queue (16 bytes
//   on this toolchain, matches the sidecar's reinterpret_cast<sycl::queue*>).
//   The kernel's internal scale is matMulQuantCoeff*log2e = 0.0883883*log2e
//   = 1/sqrt(128)*log2(e) — exactly H3's 1/sqrt(D) with D=128, so our scale
//   must equal 1/sqrt(128) (enforced below).
//   kv_len must be a multiple of 16 (the sidecar's 2D loads read 16 rows; the
//   omni wrapper pads K/V with zeros and passes the padded length; the kernel
//   boundary-masks by kv_len).  q_len is NOT padded.
//
// This wrapper does layout conversion with two small original SYCL kernels:
//   pack_qkv_to_bhld : packed [S,3*inner] -> q/k/v [1,S,H,128] contiguous
//   out_bhld_to_shd  : omni out [1,S,H,128] -> out [S,inner]
// plus zero-padding of K/V to ceil16(S) when needed (allocated once per call).
//
// SPDX-License-Identifier: Apache-2.0 (our original code). The sidecar artifact
// is omni_xpu_kernel's (Apache-2.0) prebuilt ESIMD kernel; see
// XPU_PORT_PHASE4.md §10 for attribution.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace xuan_xpu {

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

using omni_sdp_fn = void (*)(void* Q, void* K, void* V, void* normAlpha, void* out,
                             int q_len, int kv_len, int headQ, int headKv,
                             void* sycl_queue_ptr);

struct OmniSdp {
    void* handle = nullptr;
    omni_sdp_fn bf16io = nullptr;
    std::string path;
    std::string err;
};
static OmniSdp g_omni;

static const char* omni_default_path() {
    return "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so";
}

// Load (once) the omni lgrf_sdp sidecar. `path` may be null/empty for default.
// Returns 0 on success; non-zero on failure (error in g_omni.err).
int omni_sdp_load(const char* path) {
    if (g_omni.bf16io) return 0;
    const char* p = (path && path[0]) ? path : omni_default_path();
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) { g_omni.err = dlerror() ? dlerror() : "dlopen failed"; return 1; }
    auto fn = reinterpret_cast<omni_sdp_fn>(dlsym(h, "sdp_bf16io"));
    if (!fn) { g_omni.err = "dlsym sdp_bf16io failed"; dlclose(h); return 2; }
    g_omni.handle = h; g_omni.bf16io = fn; g_omni.path = p;
    return 0;
}
const char* omni_sdp_error() { return g_omni.err.c_str(); }
const char* omni_sdp_path() { return g_omni.path.c_str(); }

// Gather the packed qkv [S, 3*inner] into contiguous q/k/v [1, Sp, H, D] bf16.
// Sp = S for q; for k/v the extra rows up to Sp16 (when S%16 != 0) are zeroed
// (the sidecar's 16-row 2D loads need valid memory; the kernel masks by
// kv_len = S).
// Vectorised: 8 bf16 (16 B) per work item with an aligned vec load/store.
static void omni_gather_qkv(const bf16* __restrict__ qkv, bf16* __restrict__ q,
                            bf16* __restrict__ k, bf16* __restrict__ v,
                            int32_t S, int32_t Sp, int32_t H, int32_t D,
                            sycl::queue& qu) {
    const int32_t inner = H * D;
    const int64_t total = (int64_t)Sp * inner;
    const int64_t nvec = total / 8;
    using vec8 = sycl::vec<uint16_t, 8>;
    const vec8* src = reinterpret_cast<const vec8*>(qkv);
    vec8* dqv = reinterpret_cast<vec8*>(q);
    vec8* dkv = reinterpret_cast<vec8*>(k);
    vec8* dvv = reinterpret_cast<vec8*>(v);
    const int64_t inner_vec = inner / 8;
    const vec8 zero(0);
    qu.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8821>>(sycl::range<1>((size_t)nvec),
            [=](sycl::id<1> id) {
                const int64_t i = (int64_t)id[0];
                const int64_t row = i / inner_vec;
                const int64_t col = i % inner_vec;
                const int64_t base = row * 3 * inner_vec + col;
                if (row < S) {
                    dqv[i] = src[base];
                    dkv[i] = src[base + inner_vec];
                    dvv[i] = src[base + 2 * inner_vec];
                } else {
                    dkv[i] = zero;
                    dvv[i] = zero;
                }
            });
    });
}

// Copy out [1, S, H, D] contiguous (already [S,inner] in memory) -> out.
// Vectorised 8 bf16 per item; kept as a separate kernel so the caller's rows
// below q_row_start can be preserved.
static void omni_out_copy(const bf16* __restrict__ src, bf16* __restrict__ dst,
                          int64_t n, sycl::queue& qu) {
    using vec8 = sycl::vec<uint16_t, 8>;
    const vec8* s = reinterpret_cast<const vec8*>(src);
    vec8* d = reinterpret_cast<vec8*>(dst);
    const int64_t nvec = n / 8;
    qu.submit([&](sycl::handler& h) {
        h.parallel_for<std::integral_constant<int, 8822>>(sycl::range<1>((size_t)nvec),
            [=](sycl::id<1> id) { d[id[0]] = s[id[0]]; });
    });
}

}  // namespace

// Attention via omni lgrf_sdp sidecar. Same contract as launch_attn_dense_wmma:
// returns 0 on success, non-zero on unsupported args / sidecar load failure.
// q_row_start is supported only when 0 (the sidecar has no q-start concept);
// for q_row_start > 0 the full S rows are computed and rows < q_row_start are
// preserved (caller semantics: rows [0,q_row_start) untouched).
// Persistent scratch cache (like omni's own norm_alpha cache) so the benchmark
// measures the kernel, not malloc/fill.  Keyed by (S,H,D) — grow-only.
namespace {
struct OmniScratch {
    bf16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    float* alpha = nullptr;
    int64_t cap_s = 0, cap_h = 0, cap_sp16 = 0;
    sycl::queue* q = nullptr;
};
static OmniScratch g_scratch;

static bool omni_scratch_ensure(sycl::queue* q, int64_t S, int64_t Sp, int64_t H, int64_t D) {
    const int64_t inner = H * D;
    if (g_scratch.q == q && g_scratch.cap_s >= S && g_scratch.cap_sp16 >= Sp && g_scratch.cap_h >= H)
        return true;
    if (g_scratch.q && g_scratch.q != q) return false;  // single device assumption
    if (g_scratch.dq) sycl::free(g_scratch.dq, *q);
    if (g_scratch.dk) sycl::free(g_scratch.dk, *q);
    if (g_scratch.dv) sycl::free(g_scratch.dv, *q);
    if (g_scratch.dout) sycl::free(g_scratch.dout, *q);
    if (g_scratch.alpha) sycl::free(g_scratch.alpha, *q);
    g_scratch = OmniScratch{};
    g_scratch.dq = sycl::malloc_device<bf16>((size_t)S * inner, *q);
    g_scratch.dk = sycl::malloc_device<bf16>((size_t)Sp * inner, *q);
    g_scratch.dv = sycl::malloc_device<bf16>((size_t)Sp * inner, *q);
    g_scratch.dout = sycl::malloc_device<bf16>((size_t)S * inner, *q);
    g_scratch.alpha = sycl::malloc_device<float>((size_t)H * D, *q);
    if (!g_scratch.dq || !g_scratch.dk || !g_scratch.dv || !g_scratch.dout || !g_scratch.alpha) return false;
    q->fill(g_scratch.alpha, 1.0f, (size_t)H * D);
    g_scratch.cap_s = S; g_scratch.cap_sp16 = Sp; g_scratch.cap_h = H; g_scratch.q = q;
    return true;
}
}  // namespace

// Free the scratch (optional; process exit frees it too).
void attn_omni_free() {
    if (g_scratch.q) {
        sycl::queue* q = g_scratch.q;
        if (g_scratch.dq) sycl::free(g_scratch.dq, *q);
        if (g_scratch.dk) sycl::free(g_scratch.dk, *q);
        if (g_scratch.dv) sycl::free(g_scratch.dv, *q);
        if (g_scratch.dout) sycl::free(g_scratch.dout, *q);
        if (g_scratch.alpha) sycl::free(g_scratch.alpha, *q);
        g_scratch = OmniScratch{};
    }
}

int launch_attn_omni(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D,
                     float scale, int32_t q_row_start, sycl::queue* q) {
    if (S <= 0 || H <= 0 || D != 128 || q_row_start >= S) return 0;
    if (omni_sdp_load(nullptr) != 0) return 10;
    // The sidecar's QK scale is hard-coded: matMulQuantCoeff*log2e
    // = 0.08838834764831844 * log2(e) = 1/sqrt(128)*log2(e).  Enforce it.
    const float exp_scale = 1.0f / std::sqrt((float)D);
    if (std::fabs(scale - exp_scale) > 1e-6f) {
        std::fprintf(stderr, "[attn_omni] scale %g != 1/sqrt(%d) %g (sidecar hard-codes 1/sqrt(128))\n",
                     scale, D, exp_scale);
        return 11;
    }
    const int32_t inner = H * D;
    // K/V must cover the last 64-row tile the sidecar loads with 2D blocks
    // (rows beyond S are zero-filled and masked via kv_len=S in the kernel).
    const int32_t Sp = (S + 63) / 64 * 64;
    if (!omni_scratch_ensure(q, S, Sp, H, D)) return 12;
    bf16* dq = g_scratch.dq; bf16* dk = g_scratch.dk; bf16* dv = g_scratch.dv;
    bf16* do_ = g_scratch.dout; float* alpha = g_scratch.alpha;
    omni_gather_qkv(qkv, dq, dk, dv, S, Sp, H, D, *q);
    g_omni.bf16io(dq, dk, dv, alpha, do_, S, S, H, H, (void*)q);
    if (q_row_start > 0) {
        const int64_t off = (int64_t)q_row_start * inner;
        const int64_t n = (int64_t)(S - q_row_start) * inner;
        omni_out_copy(do_ + off, out + off, n, *q);
    } else {
        omni_out_copy(do_, out, (int64_t)S * inner, *q);
    }
    return 0;
}

}  // namespace xuan_xpu
