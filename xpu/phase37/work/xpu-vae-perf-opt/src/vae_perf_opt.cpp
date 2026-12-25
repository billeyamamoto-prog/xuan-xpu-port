// vae_perf_opt.cpp — VAE performance optimization implementation (Intel XPU).
//
// Fast-path structure (replaces the returning-false stubs):
//   * oneDNN 2026.1 tier (compile-time gate XPU_USE_ONEDNN): conv3d via the
//     convolution_direct primitive, conv1d likewise, conv_transpose1d via
//     batched matmul (scatter over the kernel taps), linear / attention /
//     SwiGLU GEMMs via matmul primitives on a SYCL GPU interop engine.
//     f32 accumulation, bf16/f16 storage with oneDNN RNE output cast,
//     explicit stride descriptors everywhere (no format_tag guesswork),
//     primitive cache keyed by shape, scratchpad_mode::user so every byte of
//     device scratchpad comes from the caller's checked workspace.
//   * Module SYCL helper kernels (compile-time gate XPU_USE_XMX_KERNELS):
//     attention online-softmax + accumulator-rescale epilogue, attention
//     normalize cast, SwiGLU silu-mul epilogue, RVQ batched bf16 distance,
//     f16 isfinite output check, f32<->bf16 boundary conversions. Every
//     launch is chunked to <= 98,304 work-items (for_each_1d).
//   * Without either gate (host build), fast-path methods validate args and
//     return false so the caller's existing scalar SYCL kernels stay the
//     bit-exact baseline (xpu-av-vd / xpu-video-vae-encode /
//     xpu-audio-vae-encode).
//
// Precision: FP32 -> fast paths disabled (baseline passthrough). BF16 ->
// oneDNN/helper kernels with f32 accumulators and bf16 round-to-nearest-even
// outputs. F16 -> oneDNN with f16 storage (buffers interpreted as IEEE half)
// plus an isfinite check on outputs (BF16-only ops: attention, SwiGLU, RVQ,
// conv_transpose1d return false in F16 mode).
//
// Original code, Apache-2.0. NOT compiled here (no DPC++/B70); see
// NOTES-IMPL.md for the B70 verification runbook and verify-points.
//
// Safety rules: device pointers only (USM device/shared validated via
// sycl::get_pointer_type before any launch); pinned staging for host->device
// stays the caller's job; single custom kernel <= 98,304 work-items; strict
// workspace bounds (scratchpad_mode::user + runtime size check); no hidden
// device allocation, no VRAM overcommit; one oneDNN engine/stream per process;
// any fast-path failure returns false -> scalar fallback.
#include "vae_perf_opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef XPU_USE_ONEDNN
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#endif

namespace xpu_vae_perf_opt {

using namespace sycl;

namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

constexpr int64_t kMaxWorkItems = 98304;  // work-item cap per launch (safety rule)
constexpr float kNegInf = -1e30f;         // online-softmax "no score yet" sentinel
constexpr size_t kWsAlign = 256;          // workspace sub-buffer alignment

inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Portable f32 <-> bf16 (round-to-nearest-even, matches xuan bf16_round_f32).
// phase 22: f32_to_bf16_rne / bf16_to_f32 now live inline in the header
// (vae_perf_opt.hpp) so the host test can call the same helpers; the
// prototypes here are gone (they were only visible in this TU).

// IEEE half (f16) finite check, bit-only (exp == 31 -> inf/nan).
inline bool f16_bits_finite(uint16_t h) noexcept {
    return ((h >> 10) & 0x1Fu) != 0x1Fu;
}

// phase 24 (item 93): F16 fast-path safety.
//
// Phase 23 GPU smoke showed the oneDNN 2026.1 f16 conv3d path on the B70 is
// NOT safe: first run relL2 2.5e3 / finite=NO but the old f16_output_check
// returned true (it only tested isfinite), and the second run tripped a
// libze_intel_gpu.so GPF + 2 xe engine resets.  Until that is investigated
// in isolation (Phase 25), the F16 fast path is FAIL-CLOSED: every F16
// request returns false BEFORE creating a oneDNN engine/primitive or
// launching any kernel, so callers fall back to their scalar SYCL kernels.
// BF16 (default) and FP32 paths are unchanged.
// phase 24 (item 93): fail-closed gate for the F16 fast path.  Must be the
// first precision check in every public fast-path entry point.  Returns true
// when the caller may proceed; otherwise fills err and returns false (the
// caller's scalar/torch fallback runs -- no device work is submitted).
inline bool f16_fast_path_gate(const VaePerfOptConfig& cfg, std::string* err,
                               const char* who) {
    if (cfg.precision != VaePrecision::F16) return true;
    if (!kF16FastPathEnabled) {
        return fail(err, std::string(who) +
                             ": F16 fast path is disabled (fail-closed, phase 24). "
                             "Phase 23 showed the oneDNN f16 conv3d path on B70 "
                             "produces non-finite output and can reset the xe "
                             "engine; use VaePrecision::BF16 (default) or FP32. "
                             "F16 is re-enabled only after an isolated Phase 25 "
                             "investigation.");
    }
    return true;
}

// for_each_1d: batch a 1-D index space into launches of <= kMaxWorkItems
// work-items. `body` must be device-copyable (capture by value only).
template <typename Fn>
void for_each_1d(queue& q, int64_t total, Fn&& body, size_t local_size = 256) {
    if (total <= 0) return;
    int64_t base = 0;
    while (base < total) {
        int64_t count = (total - base < kMaxWorkItems) ? (total - base)
                                                       : kMaxWorkItems;
        size_t global = static_cast<size_t>(((count + static_cast<int64_t>(local_size) - 1) /
                                             static_cast<int64_t>(local_size)) *
                                            static_cast<int64_t>(local_size));
        q.submit([&](handler& cgh) {
            cgh.parallel_for(range<1>(global), [=](id<1> idx) {
                int64_t g = static_cast<int64_t>(idx[0]) + base;
                if (g < total) body(g, total);
            });
        });
        base += count;
    }
}

// Device-pointer validation: kernels may only see USM device/shared memory
// from the queue's context. A host pointer passed into a kernel crashes the
// driver with an xe Oops — reject it up front.
inline bool is_device_visible(const void* p, queue& q) {
    if (!p) return false;
    const usm::alloc t = get_pointer_type(p, q.get_context());
    return t == usm::alloc::device || t == usm::alloc::shared;
}

inline bool check_device_ptrs(queue& q, std::string* err, const char* who,
                              const void* const* ptrs, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!is_device_visible(ptrs[i], q)) {
            return fail(err, std::string(who) +
                                 ": pointer " + std::to_string(i) +
                                 " is not device USM (host pointers crash the driver)");
        }
    }
    return true;
}

// Workspace contract: 64-byte aligned, big enough for `need` bytes.
inline bool workspace_ok(void* ws, size_t ws_bytes, size_t need,
                         std::string* err, const char* who) {
    if (need == 0) return true;
    if (!ws) {
        return fail(err, std::string(who) + ": workspace required (>= " +
                             std::to_string(need) + " bytes) but none provided");
    }
    if (ws_bytes < need) {
        return fail(err, std::string(who) + ": workspace too small (have " +
                             std::to_string(ws_bytes) + ", need >= " +
                             std::to_string(need) + ")");
    }
    if (reinterpret_cast<uintptr_t>(ws) % 64 != 0) {
        return fail(err, std::string(who) + ": workspace must be 64-byte aligned");
    }
    return true;
}

// ---------------------------------------------------------------------------
// oneDNN tier (XPU_USE_ONEDNN) — SYCL GPU interop engine, primitive cache,
// scratchpad-from-workspace execution.
// ---------------------------------------------------------------------------

#ifdef XPU_USE_ONEDNN

// One engine + stream per process (safety rule). The engine is created from
// the first SYCL queue seen and bound to its device; later calls on a
// different device fail (callers fall back to scalar kernels).
struct OneDnnRt {
    std::mutex mu;
    dnnl::engine eng;
    sycl::device dev;
    sycl::context ctx;   // phase 28: engine is bound to device AND context
    bool ready = false;
    // Shape-keyed primitive cache: type-erased executor + scratchpad factory.
    // (The scratchpad memory::desc is captured in the factory lambda so no
    // default-constructed dnnl::memory::desc is ever required.)
    struct CachedPrim {
        std::function<void(dnnl::stream&,
                           const std::unordered_map<int, dnnl::memory>&)> exec;
        std::function<dnnl::memory(const dnnl::engine&, void*)> make_scratch;
        size_t scratchpad_bytes = 0;
    };
    std::unordered_map<std::string, CachedPrim> cache;
};

OneDnnRt& onednn_rt() {
    static OneDnnRt rt;
    return rt;
}

bool onednn_engine_for(queue& q, dnnl::engine& out, std::string* err) {
    OneDnnRt& rt = onednn_rt();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (!rt.ready) {
        try {
            // phase 22: oneDNN 2026.1's sycl_interop::make_engine takes
            // (device, context), not a queue (NOTES-IMPL §6 verify-point 1).
            rt.eng = dnnl::sycl_interop::make_engine(q.get_device(),
                                                     q.get_context());
            rt.dev = q.get_device();
            rt.ctx = q.get_context();
            rt.ready = true;
        } catch (const std::exception& e) {
            return fail(err, std::string("oneDNN engine creation failed: ") + e.what());
        } catch (...) {
            return fail(err, "oneDNN engine creation failed (unknown error)");
        }
    }
    if (rt.dev != q.get_device() || rt.ctx != q.get_context()) {
        return fail(err, "oneDNN engine already bound to a different device or "
                         "SYCL context (one engine per process; cross-context "
                         "USM faults the driver, so scalar fallback applies)");
    }
    out = rt.eng;
    return true;
}

// Build-or-fetch a primitive. PrimT is the concrete primitive type
// (dnnl::matmul, dnnl::convolution_forward, ...); make_pd returns the matching
// primitive_desc. The cached executor carries its scratchpad descriptor so
// callers can bind the caller-provided workspace (scratchpad_mode::user).
template <typename PrimT, typename PdFactoryT>
bool cached_prim(const std::string& key, PdFactoryT&& make_pd,
                 OneDnnRt::CachedPrim& out, std::string* err) {
    OneDnnRt& rt = onednn_rt();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto it = rt.cache.find(key);
    if (it != rt.cache.end()) {
        out = it->second;
        return true;
    }
    try {
        auto pd = make_pd();
        PrimT prim(pd);
        out.exec = [prim](dnnl::stream& s,
                          const std::unordered_map<int, dnnl::memory>& args) {
            prim.execute(s, args);
        };
        const auto sp_desc = pd.scratchpad_desc();
        out.scratchpad_bytes = sp_desc.get_size();
        if (out.scratchpad_bytes > 0) {
            out.make_scratch = [sp_desc](const dnnl::engine& e, void* p) {
                return dnnl::memory(sp_desc, e, p);
            };
        }
    } catch (const std::exception& e) {
        return fail(err, std::string("oneDNN primitive creation failed: ") + e.what());
    } catch (...) {
        return fail(err, "oneDNN primitive creation failed (unknown error)");
    }
    if (rt.cache.size() > 256) rt.cache.clear();  // shape explosion guard
    rt.cache.emplace(key, out);
    return true;
}

// Common fast-path preamble: oneDNN engine/stream for q, in-order queue
// (multi-launch paths depend on submit ordering), device-pointer checks.
bool onednn_begin(queue& q, dnnl::engine& eng, dnnl::stream& strm,
                  std::string* err, const char* who,
                  const void* const* dev_ptrs, size_t n_ptrs) {
    if (!q.is_in_order()) {
        return fail(err, std::string(who) +
                             ": queue must be in-order (fast path chains several "
                             "launches and relies on submit ordering)");
    }
    if (!check_device_ptrs(q, err, who, dev_ptrs, n_ptrs)) return false;
    if (!onednn_engine_for(q, eng, err)) return false;
    try {
        strm = dnnl::sycl_interop::make_stream(eng, q);
    } catch (const std::exception& e) {
        return fail(err, std::string("oneDNN stream creation failed: ") + e.what());
    } catch (...) {
        return fail(err, "oneDNN stream creation failed (unknown error)");
    }
    return true;
}

inline dnnl::memory::data_type vae_dnnl_dt(const VaePerfOptConfig& cfg) {
    return cfg.precision == VaePrecision::F16
               ? dnnl::memory::data_type::f16
               : dnnl::memory::data_type::bf16;
}

dnnl::memory make_mem(const dnnl::memory::desc& md, const dnnl::engine& eng,
                      const void* p) {
    return dnnl::memory(md, eng, const_cast<void*>(p));
}

#endif  // XPU_USE_ONEDNN

// Scratchpad comes from the caller's workspace; the first 64 bytes are a
// flag region reserved for the F16 isfinite check (always reserved so the
// layout is uniform across ops).
constexpr size_t kFlagRegion = 64;

// Split the caller workspace into [flag region | scratchpad].
inline void ws_split(void* ws, size_t ws_bytes, void** scratch,
                     size_t* scratch_bytes) {
    if (!ws || ws_bytes <= kFlagRegion) {
        *scratch = ws;
        *scratch_bytes = 0;
        return;
    }
    *scratch = static_cast<char*>(ws) + kFlagRegion;
    *scratch_bytes = ws_bytes - kFlagRegion;
}

// Scratchpad contract (oneDNN): 64-byte aligned, at least `need` bytes.
inline bool scratch_ok(void* scratch, size_t scratch_bytes, size_t need,
                       std::string* err, const char* who) {
    if (need == 0) return true;
    if (!scratch || reinterpret_cast<uintptr_t>(scratch) % 64 != 0) {
        return fail(err, std::string(who) + ": scratchpad must be a 64-byte aligned device pointer");
    }
    if (scratch_bytes < need) {
        return fail(err, std::string(who) + ": workspace scratchpad too small (have " +
                             std::to_string(scratch_bytes) + ", need >= " +
                             std::to_string(need) + ")");
    }
    return true;
}

// phase 24 (item 93): f16 output check -- hardened.
//
// The Phase 23 version only tested isfinite (exp bits == 31) and returned
// true for any finite value, so a relL2 2.5e3 garbage output passed.  The
// new contract rejects, in this order:
//   1. NULL output / flag / non-positive n            -> false
//   2. any non-finite f16 bit pattern (NaN / Inf)     -> false
//   3. |value| > kF16MaxAbs (65504)                    -> false
//   4. relL2(out, ref_f32) > kF16MaxRelL2 (5e-2)      -> false  [only when
//      a reference is supplied; relL2 is computed in double on the host
//      from the read-back f16 values]
// On any failure the caller returns false -> scalar fallback (fail-closed).
//
// `ref_f32` is the caller-supplied f32 reference output (device pointer,
// n elements).  Pass nullptr when no reference is available: the check then
// still rejects NaN/Inf/overflow but cannot judge numeric accuracy.
//
// The pure predicates (f16_output_bits_ok / f16_output_relL2_ok / f16_decode)
// live in the header so the host tests exercise exactly the same thresholds
// and decoding the device check uses.
//
// Device side: single_task zeros the flag; for_each_1d (<= 98,304 WI per
// chunk) marks bit 0 for non-finite and bit 1 for |v| > 65504 with atomic_ref
// fetch_max (no lost-update race -- the old plain `flag[0] = 1u` store
// was a benign-looking race); a pinned memcpy reads the flag back.  If
// ref_f32 is non-null the output is copied back to pinned host memory and the
// host-side relL2 predicate is evaluated (no extra kernel).
#if defined(XPU_USE_XMX_KERNELS)
inline bool f16_output_check(queue& q, const void* out, int64_t n,
                             const void* ref_f32, void* ws_flag,
                             std::string* err, const char* who) {
    if (n <= 0) return true;
    if (!out || !ws_flag) {
        return fail(err, std::string(who) + ": f16 output check: null output/flag");
    }
    uint32_t* flag = static_cast<uint32_t*>(ws_flag);
    q.single_task([=]() { flag[0] = 0u; });
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        const uint16_t bits = static_cast<const uint16_t*>(out)[g];
        uint32_t bad = 0u;
        if (!f16_bits_finite(bits)) {
            bad = 1u;  // NaN / Inf
        } else if ((bits & 0x7FFFu) > 0x7BFFu) {
            bad = 2u;  // finite but |v| > 65504
        }
        if (bad != 0u) {
            atomic_ref<uint32_t, memory_order::relaxed, memory_scope::device,
                       access::address_space::global_space>(flag[0])
                .fetch_max(bad);
        }
    });
    uint32_t host_flag = 0;
    q.memcpy(&host_flag, flag, sizeof(host_flag)).wait();
    if (host_flag & 1u) {
        return fail(err, std::string(who) +
                             ": f16 output contains non-finite values (NaN/Inf)");
    }
    if (host_flag & 2u) {
        return fail(err, std::string(who) +
                             ": f16 output has |value| > 65504 (overflow)");
    }
    if (ref_f32 != nullptr) {
        // Read back (pinned staging) and apply the host-side relL2 gate.
        const size_t count = static_cast<size_t>(n);
        uint16_t* pin_out = malloc_host<uint16_t>(count, q);
        q.memcpy(pin_out, out, count * sizeof(uint16_t)).wait();
        float* pin_ref = malloc_host<float>(count, q);
        q.memcpy(pin_ref, ref_f32, count * sizeof(float)).wait();
        const bool ok = f16_output_relL2_ok(pin_out, pin_ref, n);
        free(pin_out, q);
        free(pin_ref, q);
        if (!ok) {
            return fail(err, std::string(who) +
                                 ": f16 output check failed: relL2 > 5.0e-02 vs reference");
        }
    }
    return true;
}
#else
inline bool f16_output_check(queue& q, const void* out, int64_t n,
                             const void* ref_f32, void* ws_flag,
                             std::string* err, const char* who) {
    (void)q; (void)out; (void)n; (void)ref_f32; (void)ws_flag;
    return fail(err, std::string(who) +
                         ": F16 output check requires the module SYCL "
                         "kernels (rebuild with -DXPU_USE_XMX_KERNELS)");
}
#endif

#ifdef XPU_USE_ONEDNN

// ---------------------------------------------------------------------------
// conv3d via oneDNN convolution_direct: [N,C,T,H,W] x [Cout,C,Kt,Kh,Kw]
// stride 1, pad 0, dilation 1; bf16/f16 storage, f32 accumulation, RNE output.
// ---------------------------------------------------------------------------
bool conv3d_onednn(queue& q, const __hip_bfloat16* input, int32_t N, int32_t C,
                   int32_t T, int32_t H, int32_t W, const __hip_bfloat16* weight,
                   int32_t Cout, int32_t Kt, int32_t Kh, int32_t Kw,
                   const __hip_bfloat16* bias, __hip_bfloat16* output,
                   int32_t oT, int32_t oH, int32_t oW, std::string* err,
                   void* workspace, size_t workspace_bytes,
                   const VaePerfOptConfig& cfg) {
    dnnl::engine eng;
    dnnl::stream strm;
    // phase 23 fix: the pointer list must not contain a null bias slot (the
    // old {input, weight, bias, output} + count 3 checked the null bias
    // instead of output => every bias==nullptr call failed the USM check and
    // silently fell back to scalar).
    const void* ptrs[4] = {input, weight, output, bias};
    if (!onednn_begin(q, eng, strm, err, "conv3d_bf16", ptrs, bias ? 4u : 3u)) {
        return false;
    }
    const auto dt = vae_dnnl_dt(cfg);
    const dnnl::memory::dims src_dims = {N, C, T, H, W};
    const dnnl::memory::dims wei_dims = {Cout, C, Kt, Kh, Kw};
    const dnnl::memory::dims dst_dims = {N, Cout, oT, oH, oW};
    const dnnl::memory::dims strides = {1, 1, 1};
    const dnnl::memory::dims pads = {0, 0, 0};
    // Explicit layout tags (user layouts): no stride guesswork by oneDNN.
    const auto src_md =
        dnnl::memory::desc(src_dims, dt, dnnl::memory::format_tag::ncdhw);
    const auto wei_md =
        dnnl::memory::desc(wei_dims, dt, dnnl::memory::format_tag::oidhw);
    const auto dst_md =
        dnnl::memory::desc(dst_dims, dt, dnnl::memory::format_tag::ncdhw);
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

    const std::string key =
        std::string("conv3d:") + std::to_string(static_cast<int>(dt)) + ":" +
        std::to_string(N) + ":" + std::to_string(C) + ":" + std::to_string(T) + ":" +
        std::to_string(H) + ":" + std::to_string(W) + ":" + std::to_string(Cout) + ":" +
        std::to_string(Kt) + ":" + std::to_string(Kh) + ":" + std::to_string(Kw) + ":" +
        (bias ? "b" : "n");
    OneDnnRt::CachedPrim cp;
    if (bias) {
        const auto bias_md =
            dnnl::memory::desc(dnnl::memory::dims{Cout}, dt,
                               dnnl::memory::format_tag::a);
        if (!cached_prim<dnnl::convolution_forward>(key, [&]() {
                return dnnl::convolution_forward::primitive_desc(
                    eng, dnnl::prop_kind::forward_inference,
                    dnnl::algorithm::convolution_direct, src_md, wei_md, bias_md,
                    dst_md, strides, pads, pads, attr);
            }, cp, err)) {
            return false;
        }
        if (!workspace_ok(workspace, workspace_bytes, kFlagRegion + cp.scratchpad_bytes,
                          err, "conv3d_bf16")) {
            return false;
        }
        void* scratch = static_cast<char*>(workspace) + kFlagRegion;
        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC, make_mem(src_md, eng, input));
        args.emplace(DNNL_ARG_WEIGHTS, make_mem(wei_md, eng, weight));
        args.emplace(DNNL_ARG_BIAS, make_mem(bias_md, eng, bias));
        args.emplace(DNNL_ARG_DST, make_mem(dst_md, eng, output));
        if (cp.scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         cp.make_scratch(eng, scratch));
        }
        cp.exec(strm, args);
    } else {
        if (!cached_prim<dnnl::convolution_forward>(key, [&]() {
                return dnnl::convolution_forward::primitive_desc(
                    eng, dnnl::prop_kind::forward_inference,
                    dnnl::algorithm::convolution_direct, src_md, wei_md, dst_md,
                    strides, pads, pads, attr);
            }, cp, err)) {
            return false;
        }
        if (!workspace_ok(workspace, workspace_bytes, kFlagRegion + cp.scratchpad_bytes,
                          err, "conv3d_bf16")) {
            return false;
        }
        void* scratch = static_cast<char*>(workspace) + kFlagRegion;
        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC, make_mem(src_md, eng, input));
        args.emplace(DNNL_ARG_WEIGHTS, make_mem(wei_md, eng, weight));
        args.emplace(DNNL_ARG_DST, make_mem(dst_md, eng, output));
        if (cp.scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         cp.make_scratch(eng, scratch));
        }
        cp.exec(strm, args);
    }

    if (cfg.precision == VaePrecision::F16) {
        // phase 24: kept for the fail-closed path only; F16 is normally
        // rejected earlier by f16_fast_path_gate (kF16FastPathEnabled=false).
        // ref_f32 = nullptr (no f32 reference in this API).
        const int64_t n_out = static_cast<int64_t>(N) * Cout * oT * oH * oW;
        if (!f16_output_check(q, output, n_out, nullptr, workspace, err, "conv3d_bf16")) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// conv1d via oneDNN convolution_direct: [N,C,L] x [Cout,C,Kw], stride 1, pad 0.
// ---------------------------------------------------------------------------
bool conv1d_onednn(queue& q, const __hip_bfloat16* input, int32_t N, int32_t C,
                   int32_t L, const __hip_bfloat16* weight, int32_t Cout,
                   int32_t Kw, const __hip_bfloat16* bias, __hip_bfloat16* output,
                   int32_t oL, std::string* err, void* workspace,
                   size_t workspace_bytes, const VaePerfOptConfig& cfg) {
    dnnl::engine eng;
    dnnl::stream strm;
    // phase 23 fix: null bias must not enter the USM check (see conv3d).
    const void* ptrs[4] = {input, weight, output, bias};
    if (!onednn_begin(q, eng, strm, err, "conv1d_bf16", ptrs, bias ? 4u : 3u)) {
        return false;
    }
    const auto dt = vae_dnnl_dt(cfg);
    const dnnl::memory::dims src_dims = {N, C, L};
    const dnnl::memory::dims wei_dims = {Cout, C, Kw};
    const dnnl::memory::dims dst_dims = {N, Cout, oL};
    const dnnl::memory::dims strides = {1};
    const dnnl::memory::dims pads = {0};
    const auto src_md =
        dnnl::memory::desc(src_dims, dt, dnnl::memory::format_tag::ncw);
    const auto wei_md =
        dnnl::memory::desc(wei_dims, dt, dnnl::memory::format_tag::oiw);
    const auto dst_md =
        dnnl::memory::desc(dst_dims, dt, dnnl::memory::format_tag::ncw);
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

    const std::string key =
        std::string("conv1d:") + std::to_string(static_cast<int>(dt)) + ":" +
        std::to_string(N) + ":" + std::to_string(C) + ":" + std::to_string(L) + ":" +
        std::to_string(Cout) + ":" + std::to_string(Kw) + ":" + (bias ? "b" : "n");
    OneDnnRt::CachedPrim cp;
    if (bias) {
        const auto bias_md =
            dnnl::memory::desc(dnnl::memory::dims{Cout}, dt,
                               dnnl::memory::format_tag::a);
        if (!cached_prim<dnnl::convolution_forward>(key, [&]() {
                return dnnl::convolution_forward::primitive_desc(
                    eng, dnnl::prop_kind::forward_inference,
                    dnnl::algorithm::convolution_direct, src_md, wei_md, bias_md,
                    dst_md, strides, pads, pads, attr);
            }, cp, err)) {
            return false;
        }
        if (!workspace_ok(workspace, workspace_bytes, kFlagRegion + cp.scratchpad_bytes,
                          err, "conv1d_bf16")) {
            return false;
        }
        void* scratch = static_cast<char*>(workspace) + kFlagRegion;
        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC, make_mem(src_md, eng, input));
        args.emplace(DNNL_ARG_WEIGHTS, make_mem(wei_md, eng, weight));
        args.emplace(DNNL_ARG_BIAS, make_mem(bias_md, eng, bias));
        args.emplace(DNNL_ARG_DST, make_mem(dst_md, eng, output));
        if (cp.scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         cp.make_scratch(eng, scratch));
        }
        cp.exec(strm, args);
    } else {
        if (!cached_prim<dnnl::convolution_forward>(key, [&]() {
                return dnnl::convolution_forward::primitive_desc(
                    eng, dnnl::prop_kind::forward_inference,
                    dnnl::algorithm::convolution_direct, src_md, wei_md, dst_md,
                    strides, pads, pads, attr);
            }, cp, err)) {
            return false;
        }
        if (!workspace_ok(workspace, workspace_bytes, kFlagRegion + cp.scratchpad_bytes,
                          err, "conv1d_bf16")) {
            return false;
        }
        void* scratch = static_cast<char*>(workspace) + kFlagRegion;
        std::unordered_map<int, dnnl::memory> args;
        args.emplace(DNNL_ARG_SRC, make_mem(src_md, eng, input));
        args.emplace(DNNL_ARG_WEIGHTS, make_mem(wei_md, eng, weight));
        args.emplace(DNNL_ARG_DST, make_mem(dst_md, eng, output));
        if (cp.scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         cp.make_scratch(eng, scratch));
        }
        cp.exec(strm, args);
    }

    if (cfg.precision == VaePrecision::F16) {
        // phase 24: fail-closed path only (see conv3d).
        const int64_t n_out = static_cast<int64_t>(N) * Cout * oL;
        if (!f16_output_check(q, output, n_out, nullptr, workspace, err, "conv1d_bf16")) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// conv_transpose1d via oneDNN matmul (scatter over kernel taps).
//
// out[n, oc, i*2 + k] = sum_ic in[n, ic, i] * W[ic, oc, k]   (stride 2, pad 0)
//
// Per (n, k): one batched-over-nothing GEMM
//   A {L, C}   strides {1, L}         base input  + n*C*L
//   B {C, Cout} strides {Cout*Kw, Kw} base weight + k
//   C {L, Cout} strides {2, 1}        base output + n*Cout*out_L + k
// The output plane is zero-initialized once (q.memset); the k=0 execution
// carries the bias (matmul bias memory, broadcast over rows); k > 0
// executions use a sum post-op to accumulate the overlapping taps
// (position i*2+2 from tap k=2 adds to position (i+1)*2 written by tap k=0).
// Chosen over dnnl::deconvolution_forward because the API stores weights as
// [C, Cout, Kw] (input-channels-major, torch ConvTranspose1d layout) while
// oneDNN deconvolution expects [Cout, C, Kw]; repacking would need an extra
// device copy per call. BF16 only.
// ---------------------------------------------------------------------------
bool conv_transpose1d_onednn(queue& q, const __hip_bfloat16* input, int32_t N,
                             int32_t C, int32_t L, const __hip_bfloat16* weight,
                             int32_t Cout, int32_t Kw, const __hip_bfloat16* bias,
                             __hip_bfloat16* output, int32_t oL, std::string* err,
                             void* workspace, size_t workspace_bytes,
                             const VaePerfOptConfig& cfg, int32_t stride = 2) {
    if (cfg.precision != VaePrecision::BF16) {
        return fail(err, "conv_transpose1d_bf16: only BF16 mode is supported "
                         "(F16 upsample path needs B70 validation)");
    }
    dnnl::engine eng;
    dnnl::stream strm;
    // phase 23 fix: null bias must not enter the USM check (see conv3d).
    const void* ptrs[4] = {input, weight, output, bias};
    if (!onednn_begin(q, eng, strm, err, "conv_transpose1d_bf16", ptrs,
                      bias ? 4u : 3u)) {
        return false;
    }
    const auto dt = vae_dnnl_dt(cfg);
    const auto src_md = dnnl::memory::desc(dnnl::memory::dims{L, C}, dt,
                                           dnnl::memory::dims{1, L});
    const auto wei_md = dnnl::memory::desc(dnnl::memory::dims{C, Cout}, dt,
                                           dnnl::memory::dims{static_cast<int64_t>(Cout) * Kw, Kw});
    // phase 23 fix: the destination plane is [Cout, oL] per batch (the caller
    // layout out[n, oc, i*2 + k]); oneDNN sees it as dims {L, Cout} with the
    // L-axis stride 2 (i*2) and the Cout-axis stride oL (oc*oL).  The
    // original {2, 1} wrote every channel at a consecutive element, so oc>0
    // overwrote the k=1 slots (and the k=1..Kw-1 sums collided).  See
    // XPU_PORT_PHASE23.md §2 (GPU smoke: relL2 1.24 -> 0).
    const auto dst_md = dnnl::memory::desc(dnnl::memory::dims{L, Cout}, dt,
                                           dnnl::memory::dims{stride, oL});
    const auto bias_md = dnnl::memory::desc(dnnl::memory::dims{1, Cout}, dt,
                                            dnnl::memory::dims{Cout, 1});

    dnnl::primitive_attr attr_plain;
    attr_plain.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    dnnl::primitive_attr attr_sum;
    attr_sum.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    {
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr_sum.set_post_ops(po);
    }

    // Zero-init the output once (fill kernel, not a bounded work-item launch).
    const size_t out_bytes = static_cast<size_t>(N) * Cout * oL * sizeof(__hip_bfloat16);
    q.memset(output, 0, out_bytes).wait();

    // Two cached primitives: first tap (with bias), later taps (with sum).
    const std::string key0 =
        std::string("deconv1d_tap0:") + std::to_string(N) + ":" + std::to_string(C) +
        ":" + std::to_string(L) + ":" + std::to_string(Cout) + ":" + std::to_string(Kw) +
        ":" + std::to_string(stride);
    const std::string keyK = key0 + ":sum";
    OneDnnRt::CachedPrim cp0, cpK;
    if (!cached_prim<dnnl::matmul>(key0, [&]() {
            return dnnl::matmul::primitive_desc(eng, src_md, wei_md, bias_md, dst_md,
                                                attr_plain);
        }, cp0, err)) {
        return false;
    }
    if (!cached_prim<dnnl::matmul>(keyK, [&]() {
            return dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr_sum);
        }, cpK, err)) {
        return false;
    }
    const size_t need = kFlagRegion + std::max(cp0.scratchpad_bytes, cpK.scratchpad_bytes);
    if (!workspace_ok(workspace, workspace_bytes, need, err, "conv_transpose1d_bf16")) {
        return false;
    }
    void* scratch = static_cast<char*>(workspace) + kFlagRegion;

    for (int32_t n = 0; n < N; ++n) {
        for (int32_t k = 0; k < Kw; ++k) {
            const __hip_bfloat16* a_p = input + static_cast<size_t>(n) * C * L;
            const __hip_bfloat16* b_p = weight + k;
            __hip_bfloat16* c_p =
                output + static_cast<size_t>(n) * Cout * oL + k;
            std::unordered_map<int, dnnl::memory> args;
            args.emplace(DNNL_ARG_SRC, make_mem(src_md, eng, a_p));
            args.emplace(DNNL_ARG_WEIGHTS, make_mem(wei_md, eng, b_p));
            args.emplace(DNNL_ARG_DST, make_mem(dst_md, eng, c_p));
            if (k == 0 && bias) {
                args.emplace(DNNL_ARG_BIAS, make_mem(bias_md, eng, bias));
            }
            const OneDnnRt::CachedPrim& cp = (k == 0 && bias) ? cp0 : cpK;
            if (cp.scratchpad_bytes > 0) {
                args.emplace(DNNL_ARG_SCRATCHPAD,
                             cp.make_scratch(eng, scratch));
            }
            cp.exec(strm, args);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// GEMM core: out[M, N] = A[M, K] (row-major, ld=lda) x B[K, N] (strides
// {sb_k, sb_n}) + optional bias[N] (+ optional sum into dst). Used by linear,
// attn_projection, SwiGLU. Explicit stride descriptors; scratchpad from the
// caller's workspace; primitive cached by full shape/layout key.
// ---------------------------------------------------------------------------
bool gemm_impl(queue& q, const void* a, int32_t M, int32_t K, int64_t lda,
               const void* b, int64_t sb_k, int64_t sb_n, int32_t N,
               const void* bias, void* dst, int64_t ldd,
               dnnl::memory::data_type dst_dt, bool accumulate, std::string* err,
               void* scratch, size_t scratch_bytes, const VaePerfOptConfig& cfg,
               const char* who, const std::string& key_extra,
               bool bias_over_m = false) {
    dnnl::engine eng;
    dnnl::stream strm;
    // phase 23 fix: null bias must not enter the USM check (see conv3d).
    const void* ptrs[4] = {a, b, dst, bias};
    if (!onednn_begin(q, eng, strm, err, who, ptrs, bias ? 4u : 3u)) return false;

    const auto src_dt = vae_dnnl_dt(cfg);
    const auto a_md = dnnl::memory::desc(dnnl::memory::dims{M, K}, src_dt,
                                         dnnl::memory::dims{lda, 1});
    const auto b_md = dnnl::memory::desc(dnnl::memory::dims{K, N}, src_dt,
                                         dnnl::memory::dims{sb_k, sb_n});
    const auto c_md = dnnl::memory::desc(dnnl::memory::dims{M, N}, dst_dt,
                                         dnnl::memory::dims{ldd, 1});
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    if (accumulate) {
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr.set_post_ops(po);
    }

    const std::string key =
        std::string("mm:") + key_extra + ":" + std::to_string(M) + ":" +
        std::to_string(K) + ":" + std::to_string(N) + ":" + std::to_string(lda) + ":" +
        std::to_string(sb_k) + ":" + std::to_string(sb_n) + ":" + std::to_string(ldd) +
        ":" + std::to_string(static_cast<int>(src_dt)) + ":" +
        std::to_string(static_cast<int>(dst_dt)) + ":" + (bias ? "b" : "n") +
        (accumulate ? "+sum" : "") + (bias_over_m ? "+bm" : "");

    OneDnnRt::CachedPrim cp;
    std::unordered_map<int, dnnl::memory> args;
    args.emplace(DNNL_ARG_SRC, make_mem(a_md, eng, a));
    args.emplace(DNNL_ARG_WEIGHTS, make_mem(b_md, eng, b));
    args.emplace(DNNL_ARG_DST, make_mem(c_md, eng, dst));
    if (bias) {
        // phase 23 fix: attn_projection has a per-output-channel bias over M
        // (bias[C], output [C, Ta]) while linear/SwiGLU have a per-column
        // bias[N].  oneDNN accepts {M,1} strides {1,0} (per-row broadcast);
        // the original code always used {1,N} => attn_projection read
        // bias[0..Ta-1] from a C-element buffer (wrong bias + OOB read).
        const auto bias_md =
            bias_over_m
                ? dnnl::memory::desc(dnnl::memory::dims{M, 1}, src_dt,
                                     dnnl::memory::dims{1, 0})
                : dnnl::memory::desc(dnnl::memory::dims{1, N}, src_dt,
                                     dnnl::memory::dims{N, 1});
        if (!cached_prim<dnnl::matmul>(key, [&]() {
                return dnnl::matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md, attr);
            }, cp, err)) {
            return false;
        }
        args.emplace(DNNL_ARG_BIAS, make_mem(bias_md, eng, bias));
    } else {
        if (!cached_prim<dnnl::matmul>(key, [&]() {
                return dnnl::matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
            }, cp, err)) {
            return false;
        }
    }

    if (!scratch_ok(scratch, scratch_bytes, cp.scratchpad_bytes, err, who)) {
        return false;
    }
    if (cp.scratchpad_bytes > 0) {
        args.emplace(DNNL_ARG_SCRATCHPAD, cp.make_scratch(eng, scratch));
    }
    cp.exec(strm, args);
    return true;
}

#endif  // XPU_USE_ONEDNN

// ---------------------------------------------------------------------------
// Module SYCL helper kernels (fast-path epilogues and RVQ). Plain SYCL only —
// no joint_matrix; every launch is chunked to <= 98,304 work-items.
// ---------------------------------------------------------------------------

#ifdef XPU_USE_XMX_KERNELS

// Online-softmax update over one (head, query) row of a [BQa, BKa] score tile:
//   m/l running stats update, accumulator rescale, P = exp(scale*S - m) (bf16).
// S/P rows use full-tile ld = BK; acc rows are [H*BQ, D] f32.
void softmax_update_rows(queue& q, float* S, __hip_bfloat16* P, float* m,
                         float* l, float* acc, int32_t H, int32_t BQa,
                         int32_t BQ, int32_t BK, int32_t BKa, int32_t D,
                         int32_t q0, int32_t k0, float scale, bool causal) {
    const int64_t total = static_cast<int64_t>(H) * BQa;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int32_t h = static_cast<int32_t>(g / BQa);
        const int32_t qi = static_cast<int32_t>(g - static_cast<int64_t>(h) * BQa);
        const int32_t qg = q0 + qi;
        const size_t row = (static_cast<size_t>(h) * BQ + qi);
        const float* srow = S + row * BK;
        __hip_bfloat16* prow = P + row * BK;
        const size_t mi = row;

        const float m_old = m[mi];
        float row_max = kNegInf;
        for (int32_t k = 0; k < BKa; ++k) {
            if (causal && (k0 + k) > qg) break;  // later keys are masked too
            row_max = sycl::fmax(row_max, srow[k]);
        }
        const float m_new = sycl::fmax(m_old, row_max);
        const bool any = (m_new > kNegInf);
        float rescale = 0.0f;
        if (any && m_old > kNegInf) rescale = sycl::exp(m_old - m_new);

        float l_new = l[mi];
        if (any) {
            l_new = l[mi] * rescale;
            float* arow = acc + row * D;
            for (int32_t d = 0; d < D; ++d) arow[d] *= rescale;
            for (int32_t k = 0; k < BKa; ++k) {
                float p = 0.0f;
                if (!causal || (k0 + k) <= qg) {
                    p = sycl::exp(srow[k] * scale - m_new);
                }
                prow[k] = __hip_bfloat16(f32_to_bf16_rne(p));
                l_new += p;
            }
        } else {
            // No valid key in this tile (or anywhere yet): P stays 0.
            for (int32_t k = 0; k < BKa; ++k) {
                prow[k] = __hip_bfloat16(static_cast<uint16_t>(0));
            }
        }
        m[mi] = m_new;
        l[mi] = l_new;
    });
}

// Initialize running max/sum for a query block.
void attention_init_ml(queue& q, float* m, float* l, int64_t total) {
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        m[g] = kNegInf;
        l[g] = 0.0f;
    });
}

// Final normalize + bf16 RNE cast: out[(q0+qi), h, d] = acc / l.
void attention_normalize(queue& q, const float* acc, const float* l,
                         __hip_bfloat16* out, int32_t H, int32_t BQ,
                         int32_t BQa, int32_t D, int32_t q0, int32_t Sq) {
    const int64_t total = static_cast<int64_t>(H) * BQa * D;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int32_t d = static_cast<int32_t>(g % D);
        const int64_t hq = g / D;
        const int32_t qi = static_cast<int32_t>(hq % BQa);
        const int32_t h = static_cast<int32_t>(hq / BQa);
        const int32_t qg = q0 + qi;
        if (qg >= Sq) return;
        const size_t aidx = (static_cast<size_t>(h) * BQ + qi) * D + d;
        const float lv = l[static_cast<size_t>(h) * BQ + qi];
        const float v = (lv > 0.0f) ? acc[aidx] / lv : 0.0f;
        out[static_cast<size_t>(qg) * H * D + static_cast<size_t>(h) * D + d] =
            __hip_bfloat16(f32_to_bf16_rne(v));
    });
}

// SwiGLU fused epilogue: h = silu(gate) * up (bf16 RNE).
void silu_mul_epilogue(queue& q, const float* gate, const float* up,
                       __hip_bfloat16* h, int64_t n) {
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        const float gv = gate[g];
        const float sig = 1.0f / (1.0f + sycl::exp(-gv));
        h[g] = __hip_bfloat16(f32_to_bf16_rne(gv * sig * up[g]));
    });
}

#endif  // XPU_USE_XMX_KERNELS

#ifdef XPU_USE_ONEDNN

// Pick online-softmax tiles (BQ, BK) that fit the workspace. Prefers a large
// BQ (fewer query blocks -> fewer launches) as long as BK >= 64.
bool pick_attention_tiles(size_t ws, int32_t H, int32_t D, int32_t& BQ,
                          int32_t& BK) {
    static const int32_t bq_opts[] = {512, 256, 128, 64, 32, 16};
    constexpr int32_t BK_MIN = 64;
    constexpr int32_t BK_MAX = 2048;
    for (int32_t bq : bq_opts) {
        const size_t fixed = static_cast<size_t>(H) * bq *
                             (static_cast<size_t>(D) * 4 + 8);  // acc + m + l
        const size_t tile_min =
            static_cast<size_t>(H) * bq * static_cast<size_t>(BK_MIN) * 6;  // S f32 + P bf16
        if (fixed + tile_min > ws) continue;
        BQ = bq;
        // Leave ~1/8 of what remains for oneDNN scratchpad.
        size_t avail = (ws - fixed) - (ws - fixed) / 8;
        int64_t bk = BK_MIN;
        while (bk < BK_MAX &&
               static_cast<size_t>(H) * bq * static_cast<size_t>(bk << 1) * 6 <= avail) {
            bk <<= 1;
        }
        BK = static_cast<int32_t>(bk);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// attention via oneDNN matmuls + online-softmax epilogue kernel (flash-style
// tiling; see NOTES-IMPL.md for the joint_matrix-vs-matmul decision).
//   per query block (BQa rows) and key tile (BKa cols):
//     S  = Q_blk x K_tile^T   (batched [H] matmul, f32 out)
//     fused scale/mask/online-softmax + acc rescale (SYCL kernel, P bf16)
//     acc += P_tile x V_tile   (batched [H] matmul, sum post-op, f32 out)
//   then out = bf16(acc / l).
// ---------------------------------------------------------------------------
bool attention_onednn(queue& q, const __hip_bfloat16* Q, const __hip_bfloat16* K,
                      const __hip_bfloat16* V, __hip_bfloat16* out,
                      int32_t Sq, int32_t Sk, int32_t H, int32_t D, bool causal,
                      std::string* err, void* workspace, size_t workspace_bytes,
                      const VaePerfOptConfig& cfg) {
    if (cfg.precision != VaePrecision::BF16) {
        return fail(err, "attention_bf16: only BF16 mode is supported "
                         "(f16 flash attention needs B70 validation)");
    }
    dnnl::engine eng;
    dnnl::stream strm;
    const void* ptrs[4] = {Q, K, V, out};
    if (!onednn_begin(q, eng, strm, err, "attention_bf16", ptrs, 4)) return false;

    int32_t BQ = 0, BK = 0;
    if (!pick_attention_tiles(workspace_bytes, H, D, BQ, BK)) {
        return fail(err, "attention_bf16: workspace too small for the minimum "
                         "online-softmax tile (need acc + S/P tile + scratch)");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    // Workspace layout (256-aligned sub-buffers):
    //   [S H*BQ*BK f32][P H*BQ*BK bf16][acc H*BQ*D f32][m H*BQ f32][l H*BQ f32]
    //   [oneDNN scratchpad: remainder]
    const size_t s_bytes = static_cast<size_t>(H) * BQ * BK * sizeof(float);
    const size_t p_bytes = static_cast<size_t>(H) * BQ * BK * sizeof(__hip_bfloat16);
    const size_t acc_bytes = static_cast<size_t>(H) * BQ * D * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(H) * BQ * sizeof(float);
    const size_t base_need = s_bytes + p_bytes + acc_bytes + 2 * ml_bytes;
    if (!workspace_ok(workspace, workspace_bytes, base_need, err, "attention_bf16")) {
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* p = static_cast<char*>(workspace) + off;
        off += align_up(bytes, kWsAlign);
        return p;
    };
    float* S = static_cast<float*>(take(s_bytes));
    __hip_bfloat16* P = static_cast<__hip_bfloat16*>(take(p_bytes));
    float* acc = static_cast<float*>(take(acc_bytes));
    float* mvec = static_cast<float*>(take(ml_bytes));
    float* lvec = static_cast<float*>(take(ml_bytes));
    void* scratch = static_cast<char*>(workspace) + off;
    const size_t scratch_bytes =
        (workspace_bytes > off) ? (workspace_bytes - off) : 0;

    dnnl::primitive_attr attr_plain;
    attr_plain.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    dnnl::primitive_attr attr_sum;
    attr_sum.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    {
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr_sum.set_post_ops(po);
    }

    for (int32_t q0 = 0; q0 < Sq; q0 += BQ) {
        const int32_t BQa = (std::min)(BQ, Sq - q0);
        // Init the full H*BQ m/l range: the kernels index (h*BQ + qi), so a
        // partial last block (BQa < BQ) would otherwise leave later heads'
        // rows uninitialized.
        attention_init_ml(q, mvec, lvec, static_cast<int64_t>(H) * BQ);
        const __hip_bfloat16* q_tile = Q + static_cast<int64_t>(q0) * H * D;
        for (int32_t k0 = 0; k0 < Sk; k0 += BK) {
            const int32_t BKa = (std::min)(BK, Sk - k0);
            const __hip_bfloat16* k_tile = K + static_cast<int64_t>(k0) * H * D;
            const __hip_bfloat16* v_tile = V + static_cast<int64_t>(k0) * H * D;

            // S = Q x K^T : A {H, BQa, D} bf16 {D, H*D, 1}; B {H, D, BKa} bf16
            // {D, 1, H*D}; C {H, BQa, BKa} f32 {BQ*BK, BK, 1}.
            const auto a_md = dnnl::memory::desc(
                dnnl::memory::dims{H, BQa, D}, dnnl::memory::data_type::bf16,
                dnnl::memory::dims{D, static_cast<int64_t>(H) * D, 1});
            const auto b_md = dnnl::memory::desc(
                dnnl::memory::dims{H, D, BKa}, dnnl::memory::data_type::bf16,
                dnnl::memory::dims{D, 1, static_cast<int64_t>(H) * D});
            const auto s_md = dnnl::memory::desc(
                dnnl::memory::dims{H, BQa, BKa}, dnnl::memory::data_type::f32,
                dnnl::memory::dims{static_cast<int64_t>(BQ) * BK, BK, 1});
            const std::string key_qk =
                std::string("attn_qk:") + std::to_string(H) + ":" +
                std::to_string(BQa) + ":" + std::to_string(BKa) + ":" +
                std::to_string(D);
            OneDnnRt::CachedPrim cp_qk;
            if (!cached_prim<dnnl::matmul>(key_qk, [&]() {
                    return dnnl::matmul::primitive_desc(eng, a_md, b_md, s_md,
                                                        attr_plain);
                }, cp_qk, err)) {
                return false;
            }
            if (!scratch_ok(scratch, scratch_bytes, cp_qk.scratchpad_bytes, err,
                            "attention_bf16")) {
                return false;
            }
            {
                std::unordered_map<int, dnnl::memory> args;
                args.emplace(DNNL_ARG_SRC, make_mem(a_md, eng, q_tile));
                args.emplace(DNNL_ARG_WEIGHTS, make_mem(b_md, eng, k_tile));
                args.emplace(DNNL_ARG_DST, make_mem(s_md, eng, S));
                if (cp_qk.scratchpad_bytes > 0) {
                    args.emplace(DNNL_ARG_SCRATCHPAD,
                                 cp_qk.make_scratch(eng, scratch));
                }
                cp_qk.exec(strm, args);
            }

#ifdef XPU_USE_XMX_KERNELS
            softmax_update_rows(q, S, P, mvec, lvec, acc, H, BQa, BQ, BK, BKa, D,
                                q0, k0, scale, causal);
#else
            (void)scale; (void)causal; (void)P; (void)acc; (void)mvec; (void)lvec;
            return fail(err, "attention_bf16: online-softmax epilogue requires "
                             "the module SYCL kernels (-DXPU_USE_XMX_KERNELS)");
#endif

            // acc += P x V : A {H, BQa, BKa} bf16 {BQ*BK, BK, 1};
            // B {H, BKa, D} bf16 {D, H*D, 1}; C {H, BQa, D} f32 {BQ*D, D, 1}.
            const auto p_md = dnnl::memory::desc(
                dnnl::memory::dims{H, BQa, BKa}, dnnl::memory::data_type::bf16,
                dnnl::memory::dims{static_cast<int64_t>(BQ) * BK, BK, 1});
            const auto v_md = dnnl::memory::desc(
                dnnl::memory::dims{H, BKa, D}, dnnl::memory::data_type::bf16,
                dnnl::memory::dims{D, static_cast<int64_t>(H) * D, 1});
            const auto acc_md = dnnl::memory::desc(
                dnnl::memory::dims{H, BQa, D}, dnnl::memory::data_type::f32,
                dnnl::memory::dims{static_cast<int64_t>(BQ) * D, D, 1});
            const std::string key_pv =
                std::string("attn_pv:") + std::to_string(H) + ":" +
                std::to_string(BQa) + ":" + std::to_string(BKa) + ":" +
                std::to_string(D);
            OneDnnRt::CachedPrim cp_pv;
            if (!cached_prim<dnnl::matmul>(key_pv, [&]() {
                    return dnnl::matmul::primitive_desc(eng, p_md, v_md, acc_md,
                                                        attr_sum);
                }, cp_pv, err)) {
                return false;
            }
            if (!scratch_ok(scratch, scratch_bytes, cp_pv.scratchpad_bytes, err,
                            "attention_bf16")) {
                return false;
            }
            std::unordered_map<int, dnnl::memory> args;
            args.emplace(DNNL_ARG_SRC, make_mem(p_md, eng, P));
            args.emplace(DNNL_ARG_WEIGHTS, make_mem(v_md, eng, v_tile));
            args.emplace(DNNL_ARG_DST, make_mem(acc_md, eng, acc));
            if (cp_pv.scratchpad_bytes > 0) {
                args.emplace(DNNL_ARG_SCRATCHPAD,
                             cp_pv.make_scratch(eng, scratch));
            }
            cp_pv.exec(strm, args);
        }
#ifdef XPU_USE_XMX_KERNELS
        attention_normalize(q, acc, lvec, out, H, BQ, BQa, D, q0, Sq);
#endif
    }
    return true;
}

// ---------------------------------------------------------------------------
// SwiGLU FFN via oneDNN matmuls + fused silu-mul epilogue kernel.
//   per row chunk (<= 512 rows, workspace-bounded):
//     gate = x @ w1^T + b1 (f32) ; up = x @ w2^T + b2 (f32)
//     h = silu(gate) * up (bf16, SYCL epilogue, chunked <= 98,304 WI)
//     out = h @ w3^T + b3 (bf16)
//   w1/w2 [ffn_inner, dim], w3 [dim, ffn_inner] (torch nn.Linear layout).
// ---------------------------------------------------------------------------
bool swiglu_onednn(queue& q, const __hip_bfloat16* x, __hip_bfloat16* out,
                   const __hip_bfloat16* w1, const __hip_bfloat16* b1,
                   const __hip_bfloat16* w2, const __hip_bfloat16* b2,
                   const __hip_bfloat16* w3, const __hip_bfloat16* b3,
                   int64_t seq, int32_t dim, int32_t ffn_inner, std::string* err,
                   void* workspace, size_t workspace_bytes,
                   const VaePerfOptConfig& cfg) {
    if (cfg.precision != VaePrecision::BF16) {
        return fail(err, "swiglu_ffn_bf16: only BF16 mode is supported "
                         "(f16 FFN path needs B70 validation)");
    }
    dnnl::engine eng;
    dnnl::stream strm;
    std::vector<const void*> ptrs = {x, out, w1, w2, w3};
    if (b1) ptrs.push_back(b1);
    if (b2) ptrs.push_back(b2);
    if (b3) ptrs.push_back(b3);
    if (!onednn_begin(q, eng, strm, err, "swiglu_ffn_bf16", ptrs.data(),
                      ptrs.size())) {
        return false;
    }

    // Row chunk: <= 512 rows and <= 7/8 of the workspace (rest = scratch).
    const size_t per_row = static_cast<size_t>(ffn_inner) * 10;  // 2x f32 + bf16
    int64_t rows = 512;
    if (rows > seq) rows = seq;
    const size_t budget = workspace_bytes - workspace_bytes / 8;
    while (rows > 1 && static_cast<size_t>(rows) * per_row > budget) rows >>= 1;
    if (rows < 1 || static_cast<size_t>(rows) * per_row > budget) {
        return fail(err, "swiglu_ffn_bf16: workspace too small for one row chunk "
                         "(need gate+up f32 and h bf16 for >= 1 row)");
    }

    const size_t tile_bytes = static_cast<size_t>(rows) * ffn_inner;
    const size_t g_bytes = tile_bytes * sizeof(float);
    const size_t u_bytes = tile_bytes * sizeof(float);
    const size_t h_bytes = tile_bytes * sizeof(__hip_bfloat16);
    if (!workspace_ok(workspace, workspace_bytes, g_bytes + u_bytes + h_bytes,
                      err, "swiglu_ffn_bf16")) {
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* p = static_cast<char*>(workspace) + off;
        off += align_up(bytes, kWsAlign);
        return p;
    };
    float* gate = static_cast<float*>(take(g_bytes));
    float* up = static_cast<float*>(take(u_bytes));
    __hip_bfloat16* hbuf = static_cast<__hip_bfloat16*>(take(h_bytes));
    void* scratch = static_cast<char*>(workspace) + off;
    const size_t scratch_bytes =
        (workspace_bytes > off) ? (workspace_bytes - off) : 0;

    for (int64_t s0 = 0; s0 < seq; s0 += rows) {
        const int32_t r = static_cast<int32_t>(
            (std::min)(rows, seq - s0));
        const __hip_bfloat16* x_rows = x + s0 * dim;
        __hip_bfloat16* out_rows = out + s0 * dim;

        // gate/up: A {r, dim} {dim, 1}; B = w^T {dim, F} {1, dim}; C f32 {F, 1}.
        if (!gemm_impl(q, x_rows, r, dim, dim, w1, 1, dim, ffn_inner, b1, gate,
                       ffn_inner, dnnl::memory::data_type::f32, false, err,
                       scratch, scratch_bytes, cfg, "swiglu_ffn_bf16", "gate")) {
            return false;
        }
        if (!gemm_impl(q, x_rows, r, dim, dim, w2, 1, dim, ffn_inner, b2, up,
                       ffn_inner, dnnl::memory::data_type::f32, false, err,
                       scratch, scratch_bytes, cfg, "swiglu_ffn_bf16", "up")) {
            return false;
        }
#ifdef XPU_USE_XMX_KERNELS
        silu_mul_epilogue(q, gate, up, hbuf, static_cast<int64_t>(r) * ffn_inner);
#else
        return fail(err, "swiglu_ffn_bf16: silu-mul epilogue requires the module "
                         "SYCL kernels (-DXPU_USE_XMX_KERNELS)");
#endif
        // down: A = h {r, F} {F, 1}; B = w3^T {F, dim} {1, F}; C bf16 {dim, 1}.
        if (!gemm_impl(q, hbuf, r, ffn_inner, ffn_inner, w3, 1, ffn_inner, dim, b3,
                       out_rows, dim, dnnl::memory::data_type::bf16, false, err,
                       scratch, scratch_bytes, cfg, "swiglu_ffn_bf16", "down")) {
            return false;
        }
    }
    return true;
}

#endif  // XPU_USE_ONEDNN

}  // namespace

// ===========================================================================
// Public API — VaePerfOptXpu
// ===========================================================================

bool VaePerfOptXpu::configure(const VaePerfOptConfig& in, std::string* err) {
    if (in.max_batch_items <= 0 || in.max_batch_items > kMaxWorkItems) {
        return fail(err, "max_batch_items must be in [1, 98304]");
    }
    cfg_ = in;
    return true;
}

// ------------------------------------------------------------------
// conv3d
// ------------------------------------------------------------------

bool VaePerfOptXpu::conv3d_bf16(
    queue& q,
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
    int32_t H, int32_t W,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
    int32_t Kh, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_T, int32_t& out_H, int32_t& out_W,
    std::string* err, void* workspace, size_t workspace_bytes) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || T <= 0 || H <= 0 ||
        W <= 0 || Cout <= 0 || Kt <= 0 || Kh <= 0 || Kw <= 0) {
        return fail(err, "conv3d_bf16: invalid args");
    }
    if (!cfg_.use_xmx_conv3d) {
        return fail(err, "conv3d_bf16: disabled by config (use_xmx_conv3d=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "conv3d_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "conv3d_bf16")) return false;
    out_T = T - Kt + 1;
    out_H = H - Kh + 1;
    out_W = W - Kw + 1;
    if (out_T <= 0 || out_H <= 0 || out_W <= 0) {
        return fail(err, "conv3d_bf16: output dims <= 0");
    }
#ifdef XPU_USE_ONEDNN
    return conv3d_onednn(q, input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw, bias,
                         output, out_T, out_H, out_W, err, workspace,
                         workspace_bytes, cfg_);
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "conv3d_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN on B70)");
#endif
}

// ------------------------------------------------------------------
// conv1d
// ------------------------------------------------------------------

bool VaePerfOptXpu::conv1d_bf16(
    queue& q,
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L,
    std::string* err, void* workspace, size_t workspace_bytes) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || L <= 0 ||
        Cout <= 0 || Kw <= 0) {
        return fail(err, "conv1d_bf16: invalid args");
    }
    if (!cfg_.use_xmx_conv1d) {
        return fail(err, "conv1d_bf16: disabled by config (use_xmx_conv1d=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "conv1d_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "conv1d_bf16")) return false;
    out_L = L - Kw + 1;
    if (out_L <= 0) return fail(err, "conv1d_bf16: output length <= 0");
#ifdef XPU_USE_ONEDNN
    return conv1d_onednn(q, input, N, C, L, weight, Cout, Kw, bias, output, out_L,
                         err, workspace, workspace_bytes, cfg_);
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "conv1d_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN on B70)");
#endif
}

// ------------------------------------------------------------------
// conv_transpose1d
// ------------------------------------------------------------------

bool VaePerfOptXpu::conv_transpose1d_bf16(
    queue& q,
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L,
    std::string* err, void* workspace, size_t workspace_bytes, int32_t stride) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || L <= 0 ||
        Cout <= 0 || Kw <= 0) {
        return fail(err, "conv_transpose1d_bf16: invalid args");
    }
    if (!cfg_.use_xmx_conv1d) {
        return fail(err, "conv_transpose1d_bf16: disabled by config (use_xmx_conv1d=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "conv_transpose1d_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "conv_transpose1d_bf16")) return false;
    // Audio VAE upsample: padding=0; stride defaults to 2 (BigVGAN) but the
    // scatter primitive is stride-general (store at i*stride + k), so callers
    // may pass other strides (e.g. 5) via the extra argument.
    if (stride <= 0) return fail(err, "conv_transpose1d_bf16: bad stride");
    const int32_t padding = 0;
    out_L = (L - 1) * stride - 2 * padding + Kw;
    if (out_L <= 0) return fail(err, "conv_transpose1d_bf16: output length <= 0");
#ifdef XPU_USE_ONEDNN
    return conv_transpose1d_onednn(q, input, N, C, L, weight, Cout, Kw, bias,
                                   output, out_L, err, workspace, workspace_bytes,
                                   cfg_, stride);
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "conv_transpose1d_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN on B70)");
#endif
}

// ------------------------------------------------------------------
// linear
// ------------------------------------------------------------------

bool VaePerfOptXpu::linear_bf16(
    queue& q,
    const __hip_bfloat16* input, int32_t M, int32_t K,
    const __hip_bfloat16* weight, int32_t N,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    std::string* err, void* workspace, size_t workspace_bytes) {
    if (!input || !weight || !output || M <= 0 || K <= 0 || N <= 0) {
        return fail(err, "linear_bf16: invalid args");
    }
    if (!cfg_.use_xmx_linear) {
        return fail(err, "linear_bf16: disabled by config (use_xmx_linear=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "linear_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "linear_bf16")) return false;
#ifdef XPU_USE_ONEDNN
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    ws_split(workspace, workspace_bytes, &scratch, &scratch_bytes);
    if (!gemm_impl(q, input, M, K, K, weight, 1, K, N, bias, output, N,
                   vae_dnnl_dt(cfg_), false, err, scratch, scratch_bytes, cfg_,
                   "linear_bf16", "lin")) {
        return false;
    }
    if (cfg_.precision == VaePrecision::F16) {
        // phase 24: fail-closed path only (see conv3d).
        if (!workspace) {
            return fail(err, "linear_bf16: F16 mode needs a workspace for the "
                             "output isfinite check (>= 64 bytes)");
        }
        if (!f16_output_check(q, output, static_cast<int64_t>(M) * N, nullptr,
                              workspace, err, "linear_bf16")) {
            return false;
        }
    }
    return true;
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "linear_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN on B70)");
#endif
}

// ------------------------------------------------------------------
// attention
// ------------------------------------------------------------------

bool VaePerfOptXpu::attention_bf16(
    queue& q,
    const __hip_bfloat16* Q,
    const __hip_bfloat16* K,
    const __hip_bfloat16* V,
    __hip_bfloat16* out,
    int32_t Sq, int32_t Sk, int32_t H, int32_t D,
    bool causal,
    std::string* err, void* workspace, size_t workspace_bytes) {
    if (!Q || !K || !V || !out || Sq <= 0 || Sk <= 0 || H <= 0 || D <= 0) {
        return fail(err, "attention_bf16: invalid args");
    }
    if (!cfg_.use_xmx_attention) {
        return fail(err, "attention_bf16: disabled by config (use_xmx_attention=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "attention_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "attention_bf16")) return false;
    if (D > 512) {
        return fail(err, "attention_bf16: head dim D > 512 unsupported");
    }
#ifdef XPU_USE_ONEDNN
    return attention_onednn(q, Q, K, V, out, Sq, Sk, H, D, causal, err, workspace,
                            workspace_bytes, cfg_);
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "attention_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN + -DXPU_USE_XMX_KERNELS on B70)");
#endif
}

// ------------------------------------------------------------------
// SwiGLU FFN
// ------------------------------------------------------------------

bool VaePerfOptXpu::swiglu_ffn_bf16(
    queue& q,
    const __hip_bfloat16* x, __hip_bfloat16* out,
    const __hip_bfloat16* w1, const __hip_bfloat16* b1,
    const __hip_bfloat16* w2, const __hip_bfloat16* b2,
    const __hip_bfloat16* w3, const __hip_bfloat16* b3,
    int64_t seq, int32_t dim, int32_t ffn_inner, float eps,
    std::string* err, void* workspace, size_t workspace_bytes) {
    (void)eps;  // reserved (kept for API compatibility; no norm in SwiGLU)
    if (!x || !out || !w1 || !w2 || !w3 || seq <= 0 || dim <= 0 || ffn_inner <= 0) {
        return fail(err, "swiglu_ffn_bf16: invalid args");
    }
    if (!cfg_.use_xmx_swiglu) {
        return fail(err, "swiglu_ffn_bf16: disabled by config (use_xmx_swiglu=false)");
    }
    if (cfg_.precision == VaePrecision::FP32) {
        return fail(err, "swiglu_ffn_bf16: FP32 mode uses the baseline scalar path");
    }
    // phase 24 (item 93): F16 is fail-closed -- return false before any
    // oneDNN engine / primitive / kernel is created.  See kF16FastPathEnabled.
    if (!f16_fast_path_gate(cfg_, err, "swiglu_ffn_bf16")) return false;
#ifdef XPU_USE_ONEDNN
    return swiglu_onednn(q, x, out, w1, b1, w2, b2, w3, b3, seq, dim, ffn_inner,
                         err, workspace, workspace_bytes, cfg_);
#else
    (void)q; (void)b1; (void)b2; (void)b3; (void)workspace; (void)workspace_bytes;
    return fail(err, "swiglu_ffn_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN + -DXPU_USE_XMX_KERNELS on B70)");
#endif
}

// ------------------------------------------------------------------
// RVQ quantizer (own SYCL kernel; bf16 distance, f32 accumulation,
// int32 codes + bf16 dequantized output). Chunked to <= 98,304 work-items
// per launch. Enabled whenever precision == BF16 (no separate config flag).
// ------------------------------------------------------------------

bool VaePerfOptXpu::rvq_quantize_bf16(
    queue& q,
    const __hip_bfloat16* quant_in, const __hip_bfloat16* codebook,
    int32_t* codes, __hip_bfloat16* quant_out,
    int32_t B, int32_t latent_dim, int32_t Ta,
    int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim,
    std::string* err) {
    if (!quant_in || !codebook || !codes || !quant_out ||
        B <= 0 || latent_dim <= 0 || Ta <= 0 || num_quantizers <= 0 ||
        codebook_size <= 0 || codebook_dim <= 0 ||
        latent_dim % num_quantizers != 0) {
        return fail(err, "rvq_quantize_bf16: invalid args");
    }
    const int32_t dim_per_q = latent_dim / num_quantizers;
    if (dim_per_q != codebook_dim) {
        return fail(err, "rvq_quantize_bf16: dim_per_q != codebook_dim");
    }
    // phase 24 (item 93): F16 fail-closed (see kF16FastPathEnabled).
    if (!f16_fast_path_gate(cfg_, err, "rvq_quantize_bf16")) return false;
    if (cfg_.precision != VaePrecision::BF16) {
        return fail(err, "rvq_quantize_bf16: requires BF16 mode (FP32 uses the "
                         "baseline; F16 RVQ needs B70 validation)");
    }
#ifdef XPU_USE_XMX_KERNELS
    {
        const void* ptrs[4] = {quant_in, codebook, codes, quant_out};
        if (!check_device_ptrs(q, err, "rvq_quantize_bf16", ptrs, 4)) return false;
    }
    const int64_t total = static_cast<int64_t>(B) * num_quantizers * Ta;
    for_each_1d(q, total, [=](int64_t g, int64_t /*total*/) {
        const int64_t b = g / (num_quantizers * Ta);
        const int64_t rem = g - b * num_quantizers * Ta;
        const int32_t qq = static_cast<int32_t>(rem / Ta);
        const int32_t t = static_cast<int32_t>(rem - qq * Ta);

        const __hip_bfloat16* qin = quant_in +
            static_cast<size_t>(b) * latent_dim * Ta +
            static_cast<size_t>(qq) * codebook_dim * Ta + t;
        const __hip_bfloat16* cb = codebook +
            static_cast<size_t>(qq) * codebook_size * codebook_dim;

        int32_t best_k = 0;
        float best_dist = 0.0f;
        bool first = true;
        for (int32_t k = 0; k < codebook_size; ++k) {
            float dist = 0.0f;
            for (int32_t d = 0; d < codebook_dim; ++d) {
                const float diff = bf16_to_f32(qin[static_cast<size_t>(d) * Ta].bits) -
                                   bf16_to_f32(cb[static_cast<size_t>(k) * codebook_dim + d].bits);
                dist += diff * diff;
            }
            if (first || dist < best_dist) {
                best_dist = dist;
                best_k = k;
                first = false;
            }
        }
        codes[static_cast<size_t>(b) * num_quantizers * Ta +
              static_cast<size_t>(qq) * Ta + t] = best_k;

        __hip_bfloat16* qout = quant_out +
            static_cast<size_t>(b) * latent_dim * Ta +
            static_cast<size_t>(qq) * codebook_dim * Ta;
        const __hip_bfloat16* cbk = cb + static_cast<size_t>(best_k) * codebook_dim;
        for (int32_t d = 0; d < codebook_dim; ++d) {
            qout[static_cast<size_t>(d) * Ta + t] = cbk[d];
        }
    });
    return true;
#else
    (void)q;
    return fail(err, "rvq_quantize_bf16: fast path not compiled "
                     "(build with -DXPU_USE_XMX_KERNELS on B70)");
#endif
}

// ------------------------------------------------------------------
// AttNProjection — routes through the linear (matmul) GEMM path per batch:
//   y_b [C, Ta] = W [C, D] x x_b [D, Ta],  x_b = x[b] (row-major [D, Ta]).
// ------------------------------------------------------------------

bool VaePerfOptXpu::attn_projection_bf16(
    queue& q,
    const __hip_bfloat16* x, int32_t B, int32_t D, int32_t C, int32_t Ta,
    const __hip_bfloat16* weight, const __hip_bfloat16* bias,
    __hip_bfloat16* y,
    std::string* err, void* workspace, size_t workspace_bytes) {
    if (!x || !weight || !y || B <= 0 || D <= 0 || C <= 0 || Ta <= 0) {
        return fail(err, "attn_projection_bf16: invalid args");
    }
    if (!cfg_.use_xmx_linear) {
        return fail(err, "attn_projection_bf16: disabled by config (use_xmx_linear=false)");
    }
    // phase 24 (item 93): F16 fail-closed (see kF16FastPathEnabled).
    if (!f16_fast_path_gate(cfg_, err, "attn_projection_bf16")) return false;
    if (cfg_.precision != VaePrecision::BF16) {
        return fail(err, "attn_projection_bf16: requires BF16 mode (FP32 uses the "
                         "baseline; F16 needs B70 validation)");
    }
#ifdef XPU_USE_ONEDNN
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    ws_split(workspace, workspace_bytes, &scratch, &scratch_bytes);
    for (int32_t b = 0; b < B; ++b) {
        const __hip_bfloat16* x_b = x + static_cast<size_t>(b) * D * Ta;
        __hip_bfloat16* y_b = y + static_cast<size_t>(b) * C * Ta;
        if (!gemm_impl(q, weight, C, D, D, x_b, Ta, 1, Ta, bias, y_b, Ta,
                       dnnl::memory::data_type::bf16, false, err, scratch,
                       scratch_bytes, cfg_, "attn_projection_bf16", "proj",
                       /*bias_over_m=*/true)) {
            return false;
        }
    }
    return true;
#else
    (void)q; (void)workspace; (void)workspace_bytes;
    return fail(err, "attn_projection_bf16: fast path not compiled "
                     "(build with -DXPU_USE_ONEDNN on B70)");
#endif
}

// ------------------------------------------------------------------
// f32 <-> bf16 boundary conversions (chunked, <= 98,304 work-items/launch)
// ------------------------------------------------------------------

bool VaePerfOptXpu::f32_to_bf16_dev(queue& q, const float* src, __hip_bfloat16* dst,
                                    int64_t n, std::string* err) {
    if (!src || !dst || n <= 0) return fail(err, "f32_to_bf16_dev: invalid args");
#ifdef XPU_USE_XMX_KERNELS
    {
        const void* ptrs[2] = {src, dst};
        if (!check_device_ptrs(q, err, "f32_to_bf16_dev", ptrs, 2)) return false;
    }
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        dst[g] = __hip_bfloat16(f32_to_bf16_rne(src[g]));
    });
    return true;
#else
    (void)q;
    return fail(err, "f32_to_bf16_dev: not compiled (no SYCL kernels)");
#endif
}

bool VaePerfOptXpu::bf16_to_f32_dev(queue& q, const __hip_bfloat16* src, float* dst,
                                    int64_t n, std::string* err) {
    if (!src || !dst || n <= 0) return fail(err, "bf16_to_f32_dev: invalid args");
#ifdef XPU_USE_XMX_KERNELS
    {
        const void* ptrs[2] = {src, dst};
        if (!check_device_ptrs(q, err, "bf16_to_f32_dev", ptrs, 2)) return false;
    }
    for_each_1d(q, n, [=](int64_t g, int64_t /*total*/) {
        dst[g] = bf16_to_f32(src[g].bits);
    });
    return true;
#else
    (void)q;
    return fail(err, "bf16_to_f32_dev: not compiled (no SYCL kernels)");
#endif
}

// ------------------------------------------------------------------
// Workspace bounds (conservative requirements; see header + NOTES-IMPL.md).
// ------------------------------------------------------------------

size_t VaePerfOptXpu::conv3d_workspace_bytes(int32_t N, int32_t C, int32_t T,
                                             int32_t H, int32_t W,
                                             int32_t Cout, int32_t Kt,
                                             int32_t Kh, int32_t Kw) {
    if (N <= 0 || C <= 0 || T <= 0 || H <= 0 || W <= 0 || Cout <= 0 ||
        Kt <= 0 || Kh <= 0 || Kw <= 0) {
        return 0;
    }
    const int64_t oT = static_cast<int64_t>(T) - Kt + 1;
    const int64_t oH = static_cast<int64_t>(H) - Kh + 1;
    const int64_t oW = static_cast<int64_t>(W) - Kw + 1;
    if (oT <= 0 || oH <= 0 || oW <= 0) return 0;
    // oneDNN convolution scratchpad allowance + F16 flag region. Input,
    // weight and output are caller tensors, not workspace. The primitive's
    // real scratchpad requirement is enforced at runtime.
    return align_up(static_cast<size_t>(8) * 1024 * 1024 + kFlagRegion, kWsAlign);
}

size_t VaePerfOptXpu::conv1d_workspace_bytes(int32_t N, int32_t C, int32_t L,
                                             int32_t Cout, int32_t Kw) {
    if (N <= 0 || C <= 0 || L <= 0 || Cout <= 0 || Kw <= 0) return 0;
    if (static_cast<int64_t>(L) - Kw + 1 <= 0) return 0;
    return align_up(static_cast<size_t>(4) * 1024 * 1024 + kFlagRegion, kWsAlign);
}

size_t VaePerfOptXpu::conv_transpose1d_workspace_bytes(int32_t N, int32_t C,
                                                       int32_t L, int32_t Cout,
                                                       int32_t Kw) {
    if (N <= 0 || C <= 0 || L <= 0 || Cout <= 0 || Kw <= 0) return 0;
    if (2 * (static_cast<int64_t>(L) - 1) + Kw <= 0) return 0;
    return align_up(static_cast<size_t>(4) * 1024 * 1024 + kFlagRegion, kWsAlign);
}

size_t VaePerfOptXpu::linear_workspace_bytes(int32_t M, int32_t K, int32_t N) {
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    return align_up(static_cast<size_t>(2) * 1024 * 1024 + kFlagRegion, kWsAlign);
}

size_t VaePerfOptXpu::attention_workspace_bytes(int32_t Sq, int32_t Sk, int32_t H,
                                                int32_t D) {
    if (Sq <= 0 || Sk <= 0 || H <= 0 || D <= 0) return 0;
    // Default online-softmax tile (BQ=64, BK=512) + f32 accumulator + 4 MiB
    // scratchpad allowance. The implementation adapts tiles (BQ up to 512,
    // BK up to 2048) to a larger budget at runtime.
    const int64_t bq = (std::min<int64_t>)(Sq, 64);
    const int64_t bk = (std::min<int64_t>)(Sk, 512);
    const size_t s_p = static_cast<size_t>(H) * bq * bk * 6;   // S f32 + P bf16
    const size_t acc = static_cast<size_t>(H) * bq * D * 4;
    const size_t ml = 2 * static_cast<size_t>(H) * bq * 4;
    const size_t scratch_allow = static_cast<size_t>(4) * 1024 * 1024;
    return align_up(s_p + acc + ml + scratch_allow + kFlagRegion, kWsAlign);
}

size_t VaePerfOptXpu::swiglu_workspace_bytes(int64_t seq, int32_t dim,
                                             int32_t ffn_inner) {
    if (seq <= 0 || dim <= 0 || ffn_inner <= 0) return 0;
    // Row-chunk tiles (<= 512 rows): gate f32 + up f32 + h bf16, plus a
    // 2 MiB scratchpad allowance.
    const int64_t rows = (std::min<int64_t>)(seq, 512);
    const size_t tile = static_cast<size_t>(rows) * ffn_inner * 10;
    return align_up(tile + static_cast<size_t>(2) * 1024 * 1024 + kFlagRegion,
                    kWsAlign);
}

size_t VaePerfOptXpu::rvq_workspace_bytes(int32_t B, int32_t latent_dim, int32_t Ta,
                                          int32_t num_quantizers,
                                          int32_t codebook_size,
                                          int32_t codebook_dim) {
    if (B <= 0 || latent_dim <= 0 || Ta <= 0 || num_quantizers <= 0 ||
        codebook_size <= 0 || codebook_dim <= 0) {
        return 0;
    }
    // Upper bound including the I/O tensors; the RVQ kernel itself needs no
    // extra workspace (kept conservative for caller budgeting).
    const size_t codes = static_cast<size_t>(B) * num_quantizers * Ta * sizeof(int32_t);
    const size_t qin = static_cast<size_t>(B) * latent_dim * Ta * sizeof(__hip_bfloat16);
    const size_t qout = qin;
    const size_t cb = static_cast<size_t>(num_quantizers) * codebook_size *
                      codebook_dim * sizeof(__hip_bfloat16);
    return align_up(codes + qin + qout + cb, kWsAlign);
}

// ===========================================================================
// Host reference implementations (parity oracle, no GPU)
// ===========================================================================

void ref_conv3d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t T,
    int32_t H, int32_t W,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kt,
    int32_t Kh, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_T, int32_t& out_H, int32_t& out_W) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || T <= 0 || H <= 0 ||
        W <= 0 || Cout <= 0 || Kt <= 0 || Kh <= 0 || Kw <= 0) {
        out_T = out_H = out_W = 0;
        return;
    }
    out_T = T - Kt + 1;
    out_H = H - Kh + 1;
    out_W = W - Kw + 1;
    if (out_T <= 0 || out_H <= 0 || out_W <= 0) {
        out_T = out_H = out_W = 0;
        return;
    }
    const int32_t out_plane = out_H * out_W;
    const int32_t out_vol = out_T * out_plane;
    const int32_t in_plane = H * W;
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t oc = 0; oc < Cout; ++oc) {
            const float b = bias ? bf16_to_f32(bias[oc].bits) : 0.0f;
            for (int32_t t = 0; t < out_T; ++t) {
                for (int32_t h = 0; h < out_H; ++h) {
                    for (int32_t w = 0; w < out_W; ++w) {
                        float acc = b;
                        for (int32_t ic = 0; ic < C; ++ic) {
                            for (int32_t kt = 0; kt < Kt; ++kt) {
                                for (int32_t kh = 0; kh < Kh; ++kh) {
                                    for (int32_t kw = 0; kw < Kw; ++kw) {
                                        const size_t iidx =
                                            static_cast<size_t>(n) * C * T * in_plane +
                                            static_cast<size_t>(ic) * T * in_plane +
                                            (static_cast<size_t>(t + kt) * H + h + kh) * W + w + kw;
                                        const size_t widx =
                                            static_cast<size_t>(oc) * C * Kt * Kh * Kw +
                                            static_cast<size_t>(ic) * Kt * Kh * Kw +
                                            static_cast<size_t>(kt) * Kh * Kw +
                                            static_cast<size_t>(kh) * Kw + kw;
                                        acc += bf16_to_f32(input[iidx].bits) *
                                               bf16_to_f32(weight[widx].bits);
                                    }
                                }
                            }
                        }
                        const size_t oidx =
                            static_cast<size_t>(n) * Cout * out_vol +
                            static_cast<size_t>(oc) * out_T * out_plane +
                            (static_cast<size_t>(t) * out_H + h) * out_W + w;
                        output[oidx] = __hip_bfloat16(f32_to_bf16_rne(acc));
                    }
                }
            }
        }
    }
}

void ref_conv1d_bf16(
    const __hip_bfloat16* input, int32_t N, int32_t C, int32_t L,
    const __hip_bfloat16* weight, int32_t Cout, int32_t Kw,
    const __hip_bfloat16* bias,
    __hip_bfloat16* output,
    int32_t& out_L) {
    if (!input || !weight || !output || N <= 0 || C <= 0 || L <= 0 ||
        Cout <= 0 || Kw <= 0) {
        out_L = 0;
        return;
    }
    out_L = L - Kw + 1;
    if (out_L <= 0) {
        out_L = 0;
        return;
    }
    for (int32_t n = 0; n < N; ++n) {
        for (int32_t oc = 0; oc < Cout; ++oc) {
            const float b = bias ? bf16_to_f32(bias[oc].bits) : 0.0f;
            for (int32_t l = 0; l < out_L; ++l) {
                float acc = b;
                for (int32_t ic = 0; ic < C; ++ic) {
                    for (int32_t k = 0; k < Kw; ++k) {
                        const size_t iidx = static_cast<size_t>(n) * C * L +
                                            static_cast<size_t>(ic) * L + l + k;
                        const size_t widx = static_cast<size_t>(oc) * C * Kw +
                                            static_cast<size_t>(ic) * Kw + k;
                        acc += bf16_to_f32(input[iidx].bits) *
                               bf16_to_f32(weight[widx].bits);
                    }
                }
                output[static_cast<size_t>(n) * Cout * out_L +
                       static_cast<size_t>(oc) * out_L + l] =
                    __hip_bfloat16(f32_to_bf16_rne(acc));
            }
        }
    }
}

void ref_attention_bf16(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out,
    int32_t Sq, int32_t Sk, int32_t H, int32_t D, float attn_scale,
    bool causal) {
    if (!Q || !K || !V || !out || Sq <= 0 || Sk <= 0 || H <= 0 || D <= 0) return;
    std::vector<float> acc(static_cast<size_t>(D), 0.0f);
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t i = 0; i < Sq; ++i) {
            float m_i = kNegInf;
            for (int32_t j = 0; j < Sk; ++j) {
                if (causal && j > i) continue;
                float s = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    s += bf16_to_f32(Q[static_cast<size_t>(i) * H * D +
                                       static_cast<size_t>(h) * D + d].bits) *
                         bf16_to_f32(K[static_cast<size_t>(j) * H * D +
                                       static_cast<size_t>(h) * D + d].bits);
                }
                m_i = (std::max)(m_i, s * attn_scale);
            }
            float l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int32_t j = 0; j < Sk; ++j) {
                if (causal && j > i) continue;
                float s = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    s += bf16_to_f32(Q[static_cast<size_t>(i) * H * D +
                                       static_cast<size_t>(h) * D + d].bits) *
                         bf16_to_f32(K[static_cast<size_t>(j) * H * D +
                                       static_cast<size_t>(h) * D + d].bits);
                }
                const float p = std::exp(s * attn_scale - m_i);
                l += p;
                for (int32_t d = 0; d < D; ++d) {
                    acc[d] += p * bf16_to_f32(
                        V[static_cast<size_t>(j) * H * D +
                          static_cast<size_t>(h) * D + d].bits);
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                out[static_cast<size_t>(i) * H * D +
                    static_cast<size_t>(h) * D + d] =
                    __hip_bfloat16(f32_to_bf16_rne(acc[d] * inv_l));
            }
        }
    }
}

void ref_rvq_quantize_bf16(
    const __hip_bfloat16* quant_in, const __hip_bfloat16* codebook,
    int32_t* codes, __hip_bfloat16* quant_out,
    int32_t B, int32_t latent_dim, int32_t Ta,
    int32_t num_quantizers, int32_t codebook_size, int32_t codebook_dim) {
    if (!quant_in || !codebook || !codes || !quant_out || B <= 0 || latent_dim <= 0 ||
        Ta <= 0 || num_quantizers <= 0 || codebook_size <= 0 || codebook_dim <= 0 ||
        latent_dim % num_quantizers != 0) {
        return;
    }
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t qq = 0; qq < num_quantizers; ++qq) {
            for (int32_t t = 0; t < Ta; ++t) {
                const __hip_bfloat16* qin = quant_in +
                    static_cast<size_t>(b) * latent_dim * Ta +
                    static_cast<size_t>(qq) * codebook_dim * Ta + t;
                const __hip_bfloat16* cb = codebook +
                    static_cast<size_t>(qq) * codebook_size * codebook_dim;
                int32_t best_k = 0;
                float best_dist = 0.0f;
                bool first = true;
                for (int32_t k = 0; k < codebook_size; ++k) {
                    float dist = 0.0f;
                    for (int32_t d = 0; d < codebook_dim; ++d) {
                        const float diff = bf16_to_f32(qin[static_cast<size_t>(d) * Ta].bits) -
                                           bf16_to_f32(cb[static_cast<size_t>(k) * codebook_dim + d].bits);
                        dist += diff * diff;
                    }
                    if (first || dist < best_dist) {
                        best_dist = dist;
                        best_k = k;
                        first = false;
                    }
                }
                codes[static_cast<size_t>(b) * num_quantizers * Ta +
                      static_cast<size_t>(qq) * Ta + t] = best_k;
                __hip_bfloat16* qout = quant_out +
                    static_cast<size_t>(b) * latent_dim * Ta +
                    static_cast<size_t>(qq) * codebook_dim * Ta;
                const __hip_bfloat16* cbk = cb + static_cast<size_t>(best_k) * codebook_dim;
                for (int32_t d = 0; d < codebook_dim; ++d) {
                    qout[static_cast<size_t>(d) * Ta + t] = cbk[d];
                }
            }
        }
    }
}

float rel_l2_bf16(const __hip_bfloat16* a, const __hip_bfloat16* b, size_t n) {
    if (!a || !b || n == 0) return 0.0f;
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = bf16_to_f32(a[i].bits);
        float bv = bf16_to_f32(b[i].bits);
        sa += av * av;
        sb += (av - bv) * (av - bv);
    }
    return sa > 0.0 ? static_cast<float>(std::sqrt(sb / sa)) : 0.0f;
}

}  // namespace xpu_vae_perf_opt
