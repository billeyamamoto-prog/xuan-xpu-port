// dit_perf_opt.cpp — DiT KV/MLP/other-op + weight-resident host driver +
// SYCL device kernel bodies + C++20 host reference (parity oracle).
//
// Mirrors xuan src/models/h3/h3_block.cpp (KV pass, MLP pass, FinalLayer) and
// src/kernels/ (qkv GEMM, SwiGLU, ConvRot, gated residual) as our own SYCL
// kernels + host reference. Additive only: existing dense/p10 DiT path,
// tokenizer/TE/VAE/CFG/ABI/LoRA untouched.
//
// Original code, Apache-2.0, derivative of xuan's DiT design facts.
// PROTOTYPE: no DPC++ compiler / Arc B70 here. NOT compiled here. Label:
// "not compiled here".
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel launch <= 98,304 work-items; SLM <= 131072 bytes;
// workspace bounds checked; VRAM < 28 GiB target; fail-closed; existing
// xpu/ paths untouched (additive only); don't touch validated
// tokenizer/TE/VAE/CFG/ABI/LoRA.
//
// B13 status (review3): the `detail_kernels` bodies below are REAL SYCL device
// kernel bodies (device pointers accessed inside the kernel, parallel_for +
// local_accessor for SLM), NOT the host reference run over device USM (which
// would page-fault on B70). They are prototype-level: scalar-dot GEMM
// parallelized over output elements, one work-group per row for
// reduction-heavy ops. The B70 fill-in should replace GEMM with XMX/
// oneDNN joint_matrix and tune tiling/SLM. Every launch is bounded by the
// wrapper's work-item cap (<= 98,304 WI) and SLM <= kMaxSlmBytes.
//
// REVIEW3 fixes applied (C1, C4, C5, H2, H3, M1, M2, M3, M6):
//   C1: kernel 3 V gather uses vrow[d] (qrow already head-offset).
//   C4: kernel 4 rewritten one-WG-per-row: swiglu row -> convrot butterfly ->
//       rowwise quant -> down GEMM -> pure delta.
//   C5: kernel 1 takes mod_row/row_offset, per-row AdaLN, mr<0 -> zeros.
//   H2: WI cap guard BEFORE weight guard in both fused wrappers.
//   H3: ref_kv_projection fail-closes when head_dim < kRotDim.
//   M1/M2/M3: final-* wrappers pass caller params through / call ref.
//   M6: stale WI-formula comments corrected.
//
// Compile-safety notes (off-B70 host, no DPC++ compiler):
//   * This file includes <sycl/sycl.hpp>. On a host without oneAPI it will NOT
//     compile standalone; the header is guarded so the pure-C++20 reference
//     functions and WeightResident::estimate_weights_bytes() are usable from a
//     pure host build that forward-declares sycl::queue
//     (see module_interfaces.hpp).
//   * for_each_1d is defined inline in the header (template) so no .cpp symbol
//     is needed.
//   * detail_kernels::* are real SYCL device kernel bodies for B70 fill-in;
//     they are NOT compiled here and need B70 verification before the fused
//     toggles (P10_USE_FUSED_KV/MLP) may be enabled (host-ref body cannot run
//     on device USM — see NOTES-DIT-PERF-REVIEW.md blocker B13).
// ---------------------------------------------------------------------------

#include "dit_perf_opt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <set>
#include <unordered_map>

// PHASE66: optional stage-profile switch (P66_PROFILE=1).  Timing is only
// collected when enabled; it never changes the arithmetic or the sync points
// (the wrapper already waits on every row-tile stage).
static bool p66_profile_enabled() {
    static const bool on = [] {
        const char* p = std::getenv("P66_PROFILE");
        return p && p[0] != '\0' && p[0] != '0';
    }();
    return on;
}
static inline double p66_now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}
// PHASE68: profiling detail (timing only; no arithmetic / sync-point change).
//   P66_PROFILE=1            -> the p66 stage timers (prologue / gemm / rope / epilogue)
//   P66_PROFILE_VERBOSE=1    -> additionally prints ONE line per GEMM call with its
//                               wall ms split into call_ms (get_state + execute +
//                               stream.wait) and hit/miss from the oneDNN primitive
//                               cache (xpu_i8_gemm_stats).  Verbose implies the
//                               stage timers are printed too (the harness checks
//                               either env var for the profile_ms lines).
//   P66_PROFILE_MAIN=1       -> prints the row-tile plan (R_t, #tiles, SLM/row, WI).
static bool p68_profile_verbose() {
    static const bool on = [] {
        const char* p = std::getenv("P66_PROFILE_VERBOSE");
        return p && p[0] != '\0' && p[0] != '0';
    }();
    return on;
}
static bool p68_profile_main() {
    static const bool on = [] {
        const char* p = std::getenv("P66_PROFILE_MAIN");
        return p && p[0] != '\0' && p[0] != '0';
    }();
    return on;
}
// PHASE68 static optimizations (compile/link + ASan --no-gpu only in Phase 68;
// NOT run on the GPU — default OFF => p67 behaviour when unset).  Read once.
//
//   P68_OPT_TILE=1   bigger row tile (P68 profile: 81% of fused MLP and 86% of
//                    fused KV wall is the SYCL prologue/RoPE/epilogue kernels
//                    at 1 WG/row, not the oneDNN GEMM):
//       * KV prologue + MLP prologue -> launch_fused_prologue_tile_compact:
//         SLM (wg 256 + g 256)*4 = 2,048 B/WG (p67: (256+5376+256)*4 = 23,552 B)
//         => KV R_t = min(98304/256, 98304/56, 131072/2048) = 64 = the whole
//         R=64 KV chunk in ONE tile (1 prologue, 1 qkv GEMM, 1 RoPE instead of
//         13 each).  Row values are recomputed per group from x instead of a
//         hidden-sized rowbuf; rowwise max uses atomic_ref<float> fetch_max.
//       * MLP epilogue -> *_compact: in-place ConvRot, SLM (ffn+g)*4 = 58,368 B
//         per WG (p67: (2*ffn+g)*4 = 115,712 B) => R_t = 2 (2 rows/tile: 32
//         tiles, 64 GEMM calls, 32 epilogue launches instead of 64/128/64).
//       WI caps: KV 64*256 = 16,384 WI prologue, 64*56 = 3,584 WI RoPE;
//       MLP 2*256 = 512 WI per prologue/epilogue launch; all <= 98,304.
//       SLM: 2*58,368 = 116,736 B <= 131,072 B (MLP) / 64*2,048 = 131,072 B
//       exactly (KV prologue; if the device reports a lower WG SLM limit the
//       wrapper still computes R_t from 131,072 and the launch would fail
//       closed -> Phase 69 must confirm the runtime SLM cap on B70).
//
//   P68_OPT_CACHE=1  oneDNN primitive cache key uses the ACTUAL GEMM M of the
//                    current call (= rows, the p67 behaviour already keys by
//                    rows; this option is a NO-OP kept for the Phase 69
//                    plan where the wrapper passes the full R).  The p68
//                    profile shows: oneDNN cache hits for every call after the
//                    first per M (KV: 2 misses of 13 calls = 28.8 ms of 31.3 ms
//                    GEMM time; MLP: 2 misses of 128 = 32.7 ms of 60.8 ms) —
//                    the JIT/primitive creation is paid twice (M=5, M=4 KV;
//                    M=1,2 MLP if R_t=2).  A smarter key (one M for all) would
//                    need oneDNN dynamic shapes; deferred to Phase 69.
//
//   NO scratch reuse / oneDNN stream reuse in Phase 68: profile shows
//   alloc+free = 0.12 ms KV / 0.50 ms MLP total, final q.wait 0.003 ms, i.e.
//   not worth the risk in this phase.
static bool p68_opt_tile() {
    static const bool on = [] {
        const char* p = std::getenv("P68_OPT_TILE");
        return p && p[0] != '\0' && p[0] != '0';
    }();
    return on;
}

// PHASE68c (reconcile bot-2 PHASE68-NOTES): P68_OPT_FAST=1 selects the
// "fast epilogue" design (bot-2): SwiGLU writes the row into a caller-provided
// f32 sw_temp[rows, ffn] (global USM) and ConvRot uses only groupbuf[g]
// (~1 KB) SLM, so epilogue SLM/row = g*4 = 1,024 B (vs 58,368 B p68b compact
// / 115,712 B p67) => epilogue no longer limits R_t (MLP R_t limited by the
// prologue SLM only: 131072/23552=5 with p67 prologue, 131072/2048=64 with
// P68_OPT_TILE compact prologue).  Implies P68_OPT_TILE (compact prologue).
// Default OFF => p67/p68b behaviour.  NOT GPU-validated in Phase 68.
static bool p68_opt_fast() {
    static const bool on = [] {
        const char* p = std::getenv("P68_OPT_FAST");
        return p && p[0] != '\0' && p[0] != '0';
    }();
    return on;
}

// PHASE69 (safety only; default = p68 behaviour): per-kernel SLM budget cap in
// BYTES, read once from the environment.  Used to pick a conservative row tile
// when the theoretical per-WG SLM equals the device local_mem_size exactly (no
// driver reserve margin).  Unset / 0 => the p68 formula (kMaxSlmBytes) is kept.
//   P69_KV_SLM_CAP=65536    => KV prologue R_t = 65536 / 2,048 = 32 (2 tiles at
//                              R=64; SLM 65,536 B, WI 32*256 = 8,192)
//   P69_MLP_SLM_CAP=131072  => MLP fast epilogue SLM only group*4 => R_t=64
//                              (1 tile at R=64; SLM 65,536 B)
static int64_t p69_env_slm_cap(const char* name) {
    const char* p = std::getenv(name);
    if (!p || p[0] == '\0') return 0;
    long long v = std::atoll(p);
    return v > 0 ? static_cast<int64_t>(v) : 0;
}
static inline int64_t p69_slm_budget(int64_t hw_cap, const char* env_name) {
    const int64_t e = p69_env_slm_cap(env_name);
    return (e > 0 && e < hw_cap) ? e : hw_cap;
}
// PHASE69: runtime per-WG SLM cap from the SYCL device (B70 = 131,072 B), capped
// by the port constant kMaxSlmBytes.  The no-gpu reject preflight passes a null
// queue reference (g_q == nullptr) on purpose: &q == nullptr -> do NOT touch the
// queue, fall back to the compile-time constant (same as p68 behaviour).
static inline int64_t p69_device_slm_cap(const sycl::queue& qref) {
    if (reinterpret_cast<const void*>(&qref) == nullptr) return static_cast<int64_t>(xpu_dit_perf_opt::kMaxSlmBytes);
    try {
        return static_cast<int64_t>(qref.get_device().get_info<sycl::info::device::local_mem_size>());
    } catch (...) {
        return static_cast<int64_t>(xpu_dit_perf_opt::kMaxSlmBytes);
    }
}

namespace xpu_dit_perf_opt {

// ---------------------------------------------------------------------------
// PHASE79 (RNE reconcile): bf16 intermediate rounding helper (p10 phase-13d
// vendor-matching arithmetic).  Simulate the bfloat16 RNE cast that the
// validated dense kernel performs with `(bf16)(float)` (SYCL
// ext::oneapi::bfloat16 conversion = round-to-nearest, ties-to-even) from f32:
// keep the top 16 bits (sign + 8 exponent + 7 mantissa) and round at bit 16
// with round-to-nearest-even:  u += 0x7FFF + ((u >> 16) & 1);  u &= 0xFFFF0000.
//  - ties (low 16 bits == 0x8000) round to the value whose bit 16 is even
//  - NaN / Inf (exponent 0xFF) are returned unchanged (no rounding)
//  - f32 subnormals (|v| < 2^-126) are below the bf16 normal range and flush
//    to +-0 exactly like the SYCL conversion of bf16 (the fused path feeds
//    bf16-sourced values, so they never occur as normalised outputs)
// Used in QK RMSNorm + RoPE so the fused kernel materialises bf16 at every
// step exactly like the validated dense path (norm output -> qkv bf16,
// cos/sin, product x*c, rope output -> bf16 qkv, V pre-scale -> bf16).
// (Phase 78 used the bot-2 half-up variant  bits + 0x8000; this replaces it
//  with the RNE variant that matches dense bit-for-bit on ties.)
// ---------------------------------------------------------------------------
static inline float bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0xFFu) return v;  // Inf / NaN: pass through unchanged
    // RNE at bit 16: 0x7FFF + lsb(bit16) added; 0x0000 (zero, f32 subnormal)
    // rounds to +-0 naturally because (bits + 0x7FFF + lsb) < 0x10000.
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

// ---------------------------------------------------------------------------
// PHASE79: single source of truth for the dense phase-13d QK RMSNorm + RoPE
// arithmetic (bfloat16-intermediate, RNE).  This is the elementwise formula
// written by the validated dense SYCL kernel launch_qk_rmsnorm_rope_chunked
// (p5_dit_run.cpp):
//     buf[d]  = (bf16)( (f32)qkv[d] * rstd * (f32)nw[d] )               // norm out
//     c, sn   = (bf16)cos[j], (bf16)sin[j]
//     p0, p1  = (bf16)(x0*c), (bf16)(x1*c)
//     out[j]  = (bf16)( p0 + x1*(-sn) );  out[j+half] = (bf16)( p1 + x0*sn )
//     out[d>=rot] = buf[d];  V = (bf16)( vrow[d] * vscale )
// (every (bf16) cast is the SYCL ext::oneapi::bfloat16 conversion = RNE).
// q_inv/k_inv are the RMSNorm rstd floats.  The host ref and the device
// kernels call this one function so the arithmetic cannot drift again: the
// Phase-78 device kernels rounded half-up, the host ref used RNE.
// ---------------------------------------------------------------------------
static inline void p10_dense_rope_out_f32(float qv, float kv, float q1, float k1,
                                   float& qo, float& ko, float& qo2, float& ko2,
                                   float c, float sn) {
    const float qp0 = bf16_round(qv * c);
    const float kp0 = bf16_round(kv * c);
    const float qp1 = bf16_round(q1 * c);
    const float kp1 = bf16_round(k1 * c);
    qo  = bf16_round(qp0 + q1 * (-sn));   // dense: (bf16)(p0 + x1*(-s))
    ko  = bf16_round(kp0 + k1 * (-sn));
    qo2 = bf16_round(qp1 + qv * sn);      // dense: (bf16)(p1 + x0*s)
    ko2 = bf16_round(kp1 + kv * sn);
}
// Gather a bf16 store as f16: the dense path stores the rope result as bf16
// (p5_dit_run head[j] = (bf16)(...)) and then gather_qkv_f16_rows converts
// that bf16 word to f16 with (f16)(float).  The bf16 value is exactly
// representable in f16 only when the exponent is not too small: converting
// directly keeps the correct f16 rounding.  NOTE: the Phase-78 device wrote
// (__hip_half)bf16_round(...) directly -- (bf16 -> f32 -> f16) == (f16)(float)
// of the bf16 value, which is identical; keep the explicit float round-trip
// to make the equivalence obvious.
static inline __hip_half bf16_to_f16(float bf16_value) {
    return static_cast<__hip_half>(static_cast<float>(bf16_value));
}

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

constexpr float kRmsEps = 1e-5f;  // FIX: p10/p5/dit.py EPS == 1e-5 (was 1e-6)
constexpr float kVscaleDefault = 1.0f / 8.0f;  // P7_ATTN_F16_VSCALE default

// PHASE71 (lane0 WG-parallel: bot-2 PHASE70-NOTES; default OFF):
//   P71_OPT_PAR=1 enables the WG-parallel ConvRot butterfly (log2(g) stages,
//   every lane handles assigned pairs), WG tree-reduce rowmax (max |x|) and
//   the WG-parallel RoPE kernel (one WG per (row,head), lanes over dims,
//   WG reduce for the RMSNorm sum-of-squares, SLM 2,048 B/WG).  Unset/0 =>
//   the p70 validated lane0-serial kernels are unchanged.
// PHASE71 (GEMM primitive warm-up; default OFF):
//   P68_OPT_WARMUP=1 makes the wrappers call ensure_gemm_warmed() once per
//   unique (M,K,N,dst_dt) shape BEFORE the timed tile loop so the oneDNN JIT
//   cost is paid outside the profiled stage timers.  (bot-2 default true;
//   here default OFF => p70 GEMM call sequence / timings identical.)
// NOTE (reconcile): the DPC++ device compiler rejects host getenv() calls and
// non-const globals from inside kernel lambdas.  So the flag is read on the
// HOST in each kernel launcher (p71_opt_par() is host-only, called outside
// q.submit) and captured by value into the kernel lambda as `p71_par`.
static inline bool p71_env_on(const char* name) {
    const char* p = std::getenv(name);
    return p && p[0] != 0 && p[0] != 48;
}
static inline bool p71_opt_par() { return p71_env_on("P71_OPT_PAR"); }
static inline bool p68_warmup_enabled() { return p71_env_on("P68_OPT_WARMUP"); }
static std::set<uint64_t> g_warmed_gemm_keys;
static inline uint64_t p68_gemm_key(int64_t M, int64_t K, int64_t N, int dst_dt) {
    return (static_cast<uint64_t>(M) << 40) | (static_cast<uint64_t>(K) << 20) |
           (static_cast<uint64_t>(N) & 0xfffff) | (static_cast<uint64_t>(dst_dt) << 56);
}

// oneDNN primitive warm-up: allocate zeroed dummy device buffers and call
// xpu_i8_gemm_{f32,bf16} once for this shape; the primitive is created/JIT-ed
// here (outside the timed tile loop) and discarded.  Results are discarded.
// Requires a live queue pointer (never called in --no-gpu mode).
static void ensure_gemm_warmed(sycl::queue* q, int64_t M, int64_t K, int64_t N,
                               int dst_dt) {
    if (!q || !p68_warmup_enabled()) return;
    uint64_t key = p68_gemm_key(M, K, N, dst_dt);
    if (g_warmed_gemm_keys.count(key)) return;
    int8_t* d_a = sycl::malloc_device<int8_t>(static_cast<size_t>(M) * K, *q);
    int8_t* d_w = sycl::malloc_device<int8_t>(static_cast<size_t>(N) * K, *q);
    float* d_as = sycl::malloc_device<float>(static_cast<size_t>(M), *q);
    float* d_ws = sycl::malloc_device<float>(static_cast<size_t>(N), *q);
    if (!d_a || !d_w || !d_as || !d_ws) {
        if (d_a) sycl::free(d_a, *q);
        if (d_w) sycl::free(d_w, *q);
        if (d_as) sycl::free(d_as, *q);
        if (d_ws) sycl::free(d_ws, *q);
        return;
    }
    q->memset(d_a, 0, static_cast<size_t>(M) * K).wait();
    q->memset(d_w, 0, static_cast<size_t>(N) * K).wait();
    q->memset(d_as, 0, static_cast<size_t>(M) * sizeof(float)).wait();
    q->memset(d_ws, 0, static_cast<size_t>(N) * sizeof(float)).wait();
    if (dst_dt == 0) {
        float* d_out = sycl::malloc_device<float>(static_cast<size_t>(M) * N, *q);
        if (d_out) {
            q->memset(d_out, 0, static_cast<size_t>(M) * N * sizeof(float)).wait();
            const char* impl = nullptr;
            xpu_i8_gemm_f32(d_a, d_w, d_as, d_ws, 0, nullptr, d_out,
                            M, K, N, q, &impl);
            sycl::free(d_out, *q);
        }
    } else {
        __hip_bfloat16* d_out = sycl::malloc_device<__hip_bfloat16>(
            static_cast<size_t>(M) * N, *q);
        if (d_out) {
            q->memset(d_out, 0, static_cast<size_t>(M) * N * sizeof(__hip_bfloat16)).wait();
            const char* impl = nullptr;
            xpu_i8_gemm_bf16(d_a, d_w, d_as, d_ws, 0, nullptr, nullptr, d_out,
                             M, K, N, q, &impl);
            sycl::free(d_out, *q);
        }
    }
    sycl::free(d_a, *q);
    sycl::free(d_w, *q);
    sycl::free(d_as, *q);
    sycl::free(d_ws, *q);
    g_warmed_gemm_keys.insert(key);
}


// PHASE71: forward decls of the helpers used by the kernel-parameter lambdas
// (env toggles are read ONCE on the host in nongpu mode; see p71_opt_par()).

// ---------- minimal safetensors mmap reader (host, pure CPU) ----------
struct STensor {
    int8_t dt = -1;            // 0=F32,1=F16,2=BF16,4=I8,5=U8
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
};

class SafetensorsView {
public:
    ~SafetensorsView() { close(); }
    SafetensorsView(const SafetensorsView&) = delete;
    SafetensorsView& operator=(const SafetensorsView&) = delete;

    bool open(const std::string& path, std::string* err) {
        close();
        std::ifstream fs(path, std::ios::binary | std::ios::ate);
        if (!fs) return fail(err, "cannot open: " + path);
        size_t fsize = static_cast<size_t>(fs.tellg());
        fs.seekg(0);
        buf_.resize(fsize);
        if (!fs.read(reinterpret_cast<char*>(buf_.data()), fsize)) {
            return fail(err, "read failed: " + path);
        }
        if (fsize < 10) return fail(err, "file too small: " + path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize) return fail(err, "bad header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), hlen);
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(header_, err);
    }
    void close() { buf_.clear(); data_base_ = nullptr; tensors_.clear(); order_.clear(); }
    bool has(const std::string& k) const { return tensors_.count(k) > 0; }
    const std::vector<std::string>& keys() const { return order_; }
    const STensor& at(const std::string& k) const {
        static const STensor empty;
        auto it = tensors_.find(k);
        return it == tensors_.end() ? empty : it->second;
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg; return false;
    }
    static size_t json_ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = json_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') { ++i; if (i < s.size()) out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        return i < s.size() && s[i] == '"';
    }
    bool parse_header(const std::string& s, std::string* err) {
        size_t i = json_ws(s, 0);
        if (i >= s.size() || s[i] != '{') return fail(err, "header not object");
        ++i;
        while (true) {
            i = json_ws(s, i);
            if (i < s.size() && s[i] == '}') return true;
            std::string key;
            if (!pstr(s, i, key)) return fail(err, "bad key");
            i = json_ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
            i = json_ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                ++i; int depth = 1;
                while (i < s.size() && depth > 0) {
                    if (s[i] == '{') ++depth; else if (s[i] == '}') --depth;
                    ++i;
                }
            } else {
                STensor t; int64_t off0 = 0, off1 = 0;
                while (true) {
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string fk, fv;
                    if (!pstr(s, i, fk)) return false;
                    i = json_ws(s, i + 1);
                    if (i >= s.size() || s[i] != ':') return false;
                    i = json_ws(s, i + 1);
                    if (fk == "dtype") {
                        if (!pstr(s, i, fv)) return false;
                        t.dt = dtype_code(fv);
                    } else if (fk == "shape") {
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        while (true) {
                            i = json_ws(s, i);
                            if (i < s.size() && s[i] == ']') { ++i; break; }
                            t.shape.push_back(static_cast<int64_t>(
                                std::strtoll(s.c_str() + i, nullptr, 10)));
                            while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        off0 = static_cast<int64_t>(std::strtoull(s.c_str() + i, nullptr, 10));
                        while (i < s.size() && s[i] != ',') ++i;
                        ++i;
                        off1 = static_cast<int64_t>(std::strtoull(s.c_str() + i, nullptr, 10));
                        while (i < s.size() && s[i] != ']') ++i;
                        ++i;
                    } else {
                        while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
                    }
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                    else if (i < s.size() && s[i] == '}') return true;
                }
                size_t elems = 1;
                for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
                t.nbytes = elems * dtype_size(t.dt);
                if (off1 < off0 || off1 - off0 != static_cast<int64_t>(t.nbytes)) {
                    return fail(err, "data_offsets mismatch for " + key);
                }
                t.data = data_base_ + off0;
                order_.push_back(key);
                tensors_.emplace(key, std::move(t));
            }
            i = json_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            else if (i < s.size() && s[i] == '}') return true;
        }
        return true;
    }

    static int8_t dtype_code(const std::string& dt) {
        if (dt == "F32") return 0; if (dt == "F16") return 1; if (dt == "BF16") return 2;
        if (dt == "I8") return 4; if (dt == "U8") return 5; return -1;
    }
    static size_t dtype_size(int8_t dt) {
        switch (dt) { case 0: return 4; case 1: return 2; case 2: return 2;
                      case 3: return 8; case 4: return 1; case 5: return 1;
                      default: return 0; }
    }

    std::vector<uint8_t> buf_;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::unordered_map<std::string, STensor> tensors_;
};

// PHASE66: explicit sub-group sum reduction for int64 (sycl::reduce is the
// ext::oneapi::reduce / permutation API and is not available as
// sycl::reduce(group, val, op) in this DPC++ release).
static inline int64_t p66_sg_reduce_i64(sub_group sg, int64_t v) {
    const size_t lsz = sg.get_local_range()[0];
    for (size_t off = lsz / 2; off > 0; off >>= 1) {
        v += sycl::shift_group_left(sg, v, off);
    }
    return v;
}

// ---------------------------------------------------------------------------
// 2a) PHASE66 scalar GEMM fallback, row-tiled: int8 act [rows,K] x int8 w
//     [N,K]^T -> bf16 [rows,N] with per-row/per-col scales (int64 accumulator,
//     same arithmetic as launch_fused_qkv_gemm_tile).  The unit launch is the
//     largest output block whose WI (block_elems * 64) fits 98,304 => 1,536
//     output elements per launch; tiles row-major over (r, n).  Only used
//     when cfg.use_xmx_gemm == false (default is the oneDNN/XMX path).
// ---------------------------------------------------------------------------
sycl::event launch_fused_gemm_scalar_tiled(
    queue& q, const int8_t* qi8, const float* qscale,
    const int8_t* w_i8, const float* w_scale,
    __hip_bfloat16* out, int32_t R, int32_t K, int32_t N) {
    const int64_t total = static_cast<int64_t>(R) * N;
    const int64_t block = kMaxWorkItemsPerLaunch / 64;  // 1536 output elements / launch
    sycl::event ev;
    for (int64_t base = 0; base < total; base += block) {
        const int64_t nb = std::min(block, total - base);
        ev = q.submit([&](handler& h) {
            h.parallel_for(
                nd_range<1>(range<1>(static_cast<size_t>(nb) * 64), range<1>(64)),
                [=](nd_item<1> item) {
                    auto sg = item.get_sub_group();
                    const size_t gid = item.get_global_id()[0];
                    const size_t e = gid / 64;             // output element in this block
                    const size_t lid = gid % 64;
                    if (e >= static_cast<size_t>(nb)) return;
                    const int64_t t = base + static_cast<int64_t>(e);
                    const int32_t r = static_cast<int32_t>(t / N);
                    const int32_t n = static_cast<int32_t>(t % N);
                    const float as = qscale ? qscale[r] : 1.0f;
                    const float bs = w_scale ? w_scale[n] : 1.0f;
                    int64_t acc = 0;
                    const int8_t* ar = qi8 + static_cast<size_t>(r) * K;
                    const int8_t* wr = w_i8 + static_cast<size_t>(n) * K;
                    for (int32_t k = static_cast<int32_t>(lid); k < K; k += 64) {
                        acc += static_cast<int64_t>(ar[k]) * static_cast<int64_t>(wr[k]);
                    }
                    const size_t sg_id = sg.get_local_id()[0];
                    acc = p66_sg_reduce_i64(sg, acc);
                    if (sg_id == 0)
                        out[static_cast<size_t>(r) * N + n] =
                            (__hip_bfloat16)(static_cast<float>(acc) * as * bs);
                });
        });
    }
    return ev;
}

}  // namespace




// ===========================================================================
// WeightResident
// ===========================================================================

size_t WeightResident::estimate_top_level_weights_bytes() {
    // Top-level (non-per-block) DiT weights from DitWeights (p5_dit_run.cpp):
    //   ttable [1025,8] f32; final_norm [5376] bf16;
    //   final_aw [10752,8] f16 + final_ab [10752] f16;
    //   video_out_w [96,5376] f32 + video_out_b [96] f32;
    //   audio_out_w [32,5376] f32 + audio_out_b [32] f32.
    size_t b = 0;
    b += 1025ULL * 8ULL * 4;                    // ttable f32
    b += static_cast<size_t>(kHidden) * 2;      // final_norm bf16
    b += static_cast<size_t>(2 * kHidden) * 8 * 2;  // final_aw f16 [10752,8]
    b += static_cast<size_t>(2 * kHidden) * 2;  // final_ab f16 [10752]
    b += 96ULL * static_cast<size_t>(kHidden) * 4;  // video_out_w f32
    b += 96ULL * 4;                             // video_out_b f32
    b += 32ULL * static_cast<size_t>(kHidden) * 4;  // audio_out_w f32
    b += 32ULL * 4;                             // audio_out_b f32
    return (b + 4095) & ~4095ULL;
}

size_t WeightResident::estimate_weights_bytes(int32_t nlayers, bool layer_only) {
    if (nlayers < 0) return 0;
    size_t total = static_cast<size_t>(nlayers) * per_block_weights_bytes();
    if (!layer_only) {
        total += estimate_top_level_weights_bytes();
    }
    return (total + 4095) & ~4095ULL;
}

bool WeightResident::stage_once(queue& /*q*/,
                                const std::vector<DitLayerWeights>& /*layers*/,
                                void* device_buffer,
                                size_t device_bytes,
                                std::string* err) {
    if (!device_buffer) return fail(err, "weight_resident: null device_buffer");
    size_t needed = estimate_weights_bytes(nlayers_, false);
    // If nlayers_ == 0 (first call before layers known), require the caller to
    // have provisioned at least one full 50-layer budget conservatively.
    if (nlayers_ == 0) {
        needed = estimate_weights_bytes(kNlayers, false);
    }
    if (device_bytes < needed) {
        return fail(err, "weight_resident: device buffer too small (" +
                         std::to_string(device_bytes) + " < " +
                         std::to_string(needed) + " bytes; DiT weights ~18 GiB)");
    }
    resident_buffer_ = device_buffer;
    resident_bytes_ = device_bytes;
    resident_ = true;
    return true;
}

void WeightResident::release() {
    resident_ = false;
    resident_buffer_ = nullptr;
    resident_bytes_ = 0;
    nlayers_ = 0;
}

// ===========================================================================
// Workspace bounds
// ===========================================================================

size_t kv_workspace_bytes(int32_t R, int32_t hidden, int32_t /*inner*/) {
    // qi8 [R,hidden] i8 + qscale [R] f32 + qkv [R,3*inner] bf16 +
    // q_f16 [R,3*inner] f16 + k/v slices [R,inner] f16 each + RoPE scratch
    size_t b = 0;
    b += static_cast<size_t>(R) * hidden;                 // qi8 i8
    b += static_cast<size_t>(R) * 4;                      // qscale f32
    b += static_cast<size_t>(R) * 3 * kInner * 2;         // qkv bf16 [R,21504]
    b += static_cast<size_t>(R) * 3 * kInner * 2;         // q_f16 f16
    b += static_cast<size_t>(R) * kInner * 2;             // k slice f16
    b += static_cast<size_t>(R) * kInner * 2;             // v slice f16
    b += 4096;                                            // RoPE scratch + pad
    return b;
}

size_t mlp_workspace_bytes(int32_t R, int32_t hidden, int32_t ffn) {
    // qi8 [R,hidden] i8 + qscale [R] f32 + fc1 [R,2*ffn] f32 (PHASE67: f32
    // fc1 output from xpu_i8_gemm_f32; was bf16 = 2x smaller) +
    // swiglu [R,ffn] bf16 + fc2 input [R,ffn] i8 + delta [R,hidden] bf16
    size_t b = 0;
    b += static_cast<size_t>(R) * hidden;                 // qi8 i8
    b += static_cast<size_t>(R) * 4;                      // qscale f32
    b += static_cast<size_t>(R) * 2 * ffn * 4;            // fc1 f32 [R,28672]
    b += static_cast<size_t>(R) * ffn * 2;                // swiglu bf16
    b += static_cast<size_t>(R) * ffn;                    // fc2 input i8
    b += static_cast<size_t>(R) * hidden * 2;             // delta bf16
    b += 4096;                                            // pad
    return b;
}

size_t final_workspace_bytes(int32_t R, int32_t hidden, int32_t out_dim) {
    // modulate [R,hidden] f32 + proj [R,out_dim] f32
    return static_cast<size_t>(R) * hidden * 4 +
           static_cast<size_t>(R) * out_dim * 4 + 4096;
}

bool check_workspace_budget(size_t needed_bytes, size_t budget_bytes,
                            std::string* err) {
    if (needed_bytes > budget_bytes) {
        return fail(err, "workspace " + std::to_string(needed_bytes) +
                         " exceeds budget " + std::to_string(budget_bytes));
    }
    return true;
}

// ===========================================================================
// Host C++20 reference implementations (parity oracle)
// ===========================================================================

static void rmsnorm_f32(float* out, const float* x, int32_t n,
                        const float* w, const float* b, float eps) {
    float sum_sq = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum_sq += x[i] * x[i];
    float mean_sq = sum_sq / static_cast<float>(n);
    float inv_std = 1.0f / std::sqrt(mean_sq + eps);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = (x[i] * inv_std) * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

// PHASE77: radix-4 Kronecker H4^d ConvRot, matching p10 validated dense
// ESIMD prologue (fused_prologue_esimd.cpp radix4_stage: a+b+c-d,
// a+b-c+d, a-b+c+d, -a+b+c+d; stride 1,4,16,64 for group=256; 1/sqrt(G)).
// The previous radix-2 in-place butterfly was NOT permutation-equivalent to
// this transform (Phase 76 parity gate FAIL k relL2 1.396 / v 1.308 /
// delta 1.562 vs dense).  Quant contract (p10 validated):
//   scale = max(row_absmax/127, 1e-30), q = clamp(rint(v/scale), -127, 127)
//   (round-half-EVEN, std::nearbyint).
static void radix4_convrot_f32(float* w, int32_t n, int32_t group) {
    if (group <= 1) return;
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(group));
    for (int32_t g0 = 0; g0 < n; g0 += group) {
        const int32_t gn = std::min(group, n - g0);
        if ((gn & (gn - 1)) != 0) return;  // fail: non-power-of-two group
        float* seg = w + g0;
        // PHASE78: radix-4 Kronecker H4^d WITH the inner m loop (bot-2 PHASE78
        // 2.1, matching ESIMD select<Stride,1>: every element of the Stride-wide
        // SIMD vector participates exactly once per stride).  The p77 scalar
        // host reference only touched 1 element of each 4*stride block for
        // stride>=4 (CPU relL2 0.981 vs ESIMD); with the inner m loop the host
        // reference is exact (relL2 0.0 vs ESIMD radix4_stage).
        for (int32_t stride = 1; stride < gn; stride *= 4) {
            const int32_t nquads = (gn / (4 * stride)) * stride;
            for (int32_t q = 0; q < nquads; ++q) {
                const int32_t b = (q / stride) * (4 * stride);
                const int32_t m = q % stride;
                const int32_t i0 = b + m;
                const float a = seg[i0 + 0 * stride];
                const float bb = seg[i0 + 1 * stride];
                const float c = seg[i0 + 2 * stride];
                const float d = seg[i0 + 3 * stride];
                seg[i0 + 0 * stride] = a + bb + c - d;
                seg[i0 + 1 * stride] = a + bb - c + d;
                seg[i0 + 2 * stride] = a - bb + c + d;
                seg[i0 + 3 * stride] = -a + bb + c + d;
            }
        }
        for (int32_t j = 0; j < gn; ++j) seg[j] *= inv_sqrt_g;
    }
}

static void rowwise_quant_i8(int8_t* out, float* scale_out, const float* in,
                             int32_t rows, int32_t cols) {
    for (int32_t r = 0; r < rows; ++r) {
        float mx = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            float v = std::abs(in[r * cols + c]);
            if (v > mx) mx = v;
        }
        float sc = mx / 127.0f;
        if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
        scale_out[r] = sc;
        const float* src = in + static_cast<size_t>(r) * cols;
        int8_t* dst = out + static_cast<size_t>(r) * cols;
        for (int32_t c = 0; c < cols; ++c) {
            // FIX: round-half-EVEN (torch.round / ck.quantize_int8_rowwise
            // semantics per weights.py quantize_rows); std::round is
            // half-away-from-zero and differs exactly at .5 ties.
            float q = std::nearbyint(src[c] / sc);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

static void gemm_i8_reference(float* C, const int8_t* A, const int8_t* B,
                              const float* a_scale, const float* b_scale,
                              int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        float as = a_scale ? a_scale[m] : 1.0f;
        for (int32_t n = 0; n < N; ++n) {
            float bs = b_scale ? b_scale[n] : 1.0f;
            // FIX: int64 accumulator (torch._int_mm / oneDNN s32 semantics).
            // The delivered f32 accumulator loses exactness at K=5376 (partial
            // sums up to ~8.7e7 > 2^24).
            int64_t acc = 0;
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(A[m * K + k]) *
                       static_cast<int64_t>(B[n * K + k]);
            }
            C[m * N + n] = static_cast<float>(acc) * as * bs;
        }
    }
}

static float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

bool ref_kv_projection(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    const float* cosf, const float* sinf,
    __hip_half* q_out, __hip_half* k_persistent, __hip_half* v_persistent,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset,
    float vscale,
    const DitPerfOptConfig& cfg, std::string* err) {
    if (!x_chunk || !q_out || !k_persistent || !v_persistent)
        return fail(err, "ref_kv_projection: null pointer");
    if (!shift_table || !scale_table || !mod_row)
        return fail(err, "ref_kv_projection: null mod tables/mod_row");
    if (!w.n1 || !w.qn || !w.kn || !w.wqkv.weight || !w.wqkv.scale)
        return fail(err, "ref_kv_projection: missing n1/qn/kn/wqkv weights");
    if (R < 1 || S < 1 || Sp < S) return fail(err, "ref_kv_projection: invalid dims");
    if (row_offset < 0 || row_offset + R > Sp)
        return fail(err, "ref_kv_projection: row_offset out of range");

    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t inner = cfg.inner > 0 ? cfg.inner : kInner;
    const int32_t H = cfg.heads > 0 ? cfg.heads : kHeads;
    const int32_t D = cfg.head_dim > 0 ? cfg.head_dim : kHeadDim;
    const int32_t qkv_combined = 3 * inner;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;

    // REVIEW3 FIX (H3): the split-half RoPE reads q/d + kRotDim/2 within the
    // head, so head_dim < kRotDim reads past the head (and past the row for
    // the last head). The validated model has head_dim=128 >= kRotDim=96;
    // anything smaller is unsupported -- fail closed instead of reading OOB.
    if (D < kRotDim)
        return fail(err, "ref_kv_projection: head_dim < kRotDim unsupported");

    std::vector<float> qi8_f32(static_cast<size_t>(R) * hidden);
    std::vector<int8_t> qi8(static_cast<size_t>(R) * hidden);
    std::vector<float> qscale(static_cast<size_t>(R));
    std::vector<float> qkv_f32(static_cast<size_t>(R) * qkv_combined);

    // 1) Prologue EXACTLY as the validated
    //    launch_fused_rmsnorm_mod_convrot_quant_i8: RMSNorm(n1, eps) ->
    //    per-row AdaLN mod (row = mod_row[row_offset + r], NO gate) ->
    //    ConvRot(256) -> rowwise int8 quant.
    for (int32_t r = 0; r < R; ++r) {
        const __hip_bfloat16* xr = x_chunk + static_cast<size_t>(r) * hidden;
        const int32_t mr = mod_row[row_offset + r];
        float* dst = qi8_f32.data() + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            // validated convention: mod_row < 0 (text row) -> quantized zeros
            // (the row contributes zeros to the GEMM; x itself is untouched)
            for (int32_t c = 0; c < hidden; ++c) dst[c] = 0.0f;
            qscale[r] = 1.0f;
            for (int32_t c = 0; c < hidden; ++c)
                qi8[static_cast<size_t>(r) * hidden + c] = 0;
            continue;
        }
        const __hip_bfloat16* sh_row = shift_table + static_cast<size_t>(mr) * hidden;
        const __hip_bfloat16* sc_row = scale_table + static_cast<size_t>(mr) * hidden;
        double sq = 0.0;
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            sq += static_cast<double>(v) * v;
        }
        const float inv_std = static_cast<float>(
            1.0 / std::sqrt(sq / hidden + kRmsEps));
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            const float nrm = (v * inv_std) * static_cast<float>(w.n1[c]);
            const float s = static_cast<float>(sc_row[c]);
            const float sh = static_cast<float>(sh_row[c]);
            dst[c] = nrm * (1.0f + s) + sh;   // NO gate here (validated order)
        }
        radix4_convrot_f32(dst, hidden, group);
        rowwise_quant_i8(qi8.data() + static_cast<size_t>(r) * hidden,
                         &qscale[r], dst, 1, hidden);
    }

    // 2) qkv GEMM (weights from THIS layer, not an empty view).
    gemm_i8_reference(qkv_f32.data(), qi8.data(),
                      w.wqkv.weight, qscale.data(), w.wqkv.scale,
                      R, qkv_combined, hidden);

    // 3) Per-head QK RMSNorm (qn/kn) + split-half RoPE (dims d, d+half within
    //    each head; dims >= rot unchanged) + gather, V pre-scaled by vscale.
    const int32_t half_rot = kRotDim / 2;
    for (int32_t r = 0; r < R; ++r) {
        const float* qrow = qkv_f32.data() + static_cast<size_t>(r) * qkv_combined;
        const float* krow = qrow + inner;
        const float* vrow = qrow + 2 * inner;
        const size_t orow = static_cast<size_t>(row_offset) + r;
        for (int32_t h = 0; h < H; ++h) {
            const float* qh = qrow + h * D;
            const float* kh = krow + h * D;
            double qsq = 0.0, ksq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                qsq += static_cast<double>(qh[d]) * qh[d];
                ksq += static_cast<double>(kh[d]) * kh[d];
            }
            const float q_inv = static_cast<float>(
                1.0 / std::sqrt(qsq / static_cast<double>(D) + kRmsEps));
            const float k_inv = static_cast<float>(
                1.0 / std::sqrt(ksq / static_cast<double>(D) + kRmsEps));
            for (int32_t d = 0; d < D; ++d) {
                // PHASE79: dense p13d RNE bf16-intermediate arithmetic -- the
                // SAME helper the device kernels call (bf16_round = the RNE
                // (bf16)(float) cast of the validated dense SYCL kernel).
                const float qv = bf16_round((qh[d] * q_inv) * static_cast<float>(w.qn[d]));
                const float kv = bf16_round((kh[d] * k_inv) * static_cast<float>(w.kn[d]));
                if (d < half_rot) {
                    const float c = cosf ? bf16_round(cosf[static_cast<size_t>(r) * half_rot + d]) : 1.0f;
                    const float sn = sinf ? bf16_round(sinf[static_cast<size_t>(r) * half_rot + d]) : 0.0f;
                    const float q1 = bf16_round((qh[d + half_rot] * q_inv) *
                                                static_cast<float>(w.qn[d + half_rot]));
                    const float k1 = bf16_round((kh[d + half_rot] * k_inv) *
                                                static_cast<float>(w.kn[d + half_rot]));
                    float qo, ko, qo2, ko2;
                    p10_dense_rope_out_f32(qv, kv, q1, k1, qo, ko, qo2, ko2, c, sn);
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = bf16_to_f16(qo);
                    k_persistent[orow * inner + h * D + d] = bf16_to_f16(ko);
                    q_out[static_cast<size_t>(r) * inner + h * D + d + half_rot] = bf16_to_f16(qo2);
                    k_persistent[orow * inner + h * D + d + half_rot] = bf16_to_f16(ko2);
                } else if (d >= kRotDim) {
                    // dims outside the rotation window: unchanged
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = bf16_to_f16(qv);
                    k_persistent[orow * inner + h * D + d] = bf16_to_f16(kv);
                }
                v_persistent[orow * inner + h * D + d] =
                    bf16_to_f16(bf16_round(vrow[h * D + d] * vscale));  // PHASE67: vrow[h*D+d]; PHASE79: RNE bf16 pre-scale
            }
        }
    }
    return true;
}

bool ref_mlp_swiglu(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    __hip_bfloat16* delta_out,            // PURE delta (no residual)
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg, std::string* err) {
    if (!x_chunk || !delta_out) return fail(err, "ref_mlp_swiglu: null pointer");
    if (!shift_table || !scale_table || !mod_row)
        return fail(err, "ref_mlp_swiglu: null mod tables/mod_row");
    if (!w.n2 || !w.wfc1.weight || !w.wfc1.scale || !w.wfc2.weight || !w.wfc2.scale)
        return fail(err, "ref_mlp_swiglu: missing n2/wfc1/wfc2 weights");
    if (R < 1) return fail(err, "ref_mlp_swiglu: invalid dims");

    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t ffn = cfg.ffn > 0 ? cfg.ffn : kFfn;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;

    std::vector<float> qi8_f32(static_cast<size_t>(R) * hidden);
    std::vector<int8_t> qi8(static_cast<size_t>(R) * hidden);
    std::vector<float> qscale(static_cast<size_t>(R));
    std::vector<float> fc1_f32(static_cast<size_t>(R) * 2 * ffn);
    std::vector<float> delta_f32(static_cast<size_t>(R) * hidden);

    // 1) Prologue (validated order: RMSNorm(n2) -> per-row AdaLN mod, NO gate
    //    -> ConvRot(256) -> int8 quant).
    for (int32_t r = 0; r < R; ++r) {
        const __hip_bfloat16* xr = x_chunk + static_cast<size_t>(r) * hidden;
        const int32_t mr = mod_row[row_offset + r];
        float* dst = qi8_f32.data() + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            for (int32_t c = 0; c < hidden; ++c) dst[c] = 0.0f;
            qscale[r] = 1.0f;
            for (int32_t c = 0; c < hidden; ++c)
                qi8[static_cast<size_t>(r) * hidden + c] = 0;
            continue;
        }
        const __hip_bfloat16* sh_row = shift_table + static_cast<size_t>(mr) * hidden;
        const __hip_bfloat16* sc_row = scale_table + static_cast<size_t>(mr) * hidden;
        double sq = 0.0;
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            sq += static_cast<double>(v) * v;
        }
        const float inv_std = static_cast<float>(
            1.0 / std::sqrt(sq / hidden + kRmsEps));
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            const float nrm = (v * inv_std) * static_cast<float>(w.n2[c]);
            dst[c] = nrm * (1.0f + static_cast<float>(sc_row[c])) +
                     static_cast<float>(sh_row[c]);
        }
        radix4_convrot_f32(dst, hidden, group);
        rowwise_quant_i8(qi8.data() + static_cast<size_t>(r) * hidden,
                         &qscale[r], dst, 1, hidden);
    }

    // 2) fc1 GEMM.
    gemm_i8_reference(fc1_f32.data(), qi8.data(),
                      w.wfc1.weight, qscale.data(), w.wfc1.scale,
                      R, 2 * ffn, hidden);

    // 3) SwiGLU: gate = fc1[0:ffn], up = fc1[ffn:2*ffn] (dit.py chunk(2) —
    //    this split is CORRECT in the delivered ref; kept).
    std::vector<float> swiglu_f32(static_cast<size_t>(R) * ffn);
    for (int32_t r = 0; r < R; ++r)
        for (int32_t i = 0; i < ffn; ++i)
            swiglu_f32[static_cast<size_t>(r) * ffn + i] =
                silu_f32(fc1_f32[static_cast<size_t>(r) * 2 * ffn + i]) *
                fc1_f32[static_cast<size_t>(r) * 2 * ffn + ffn + i];

    // 4) ConvRot + quant on the SwiGLU output -> fc2 int8 input.
    std::vector<int8_t> fc2_i8(static_cast<size_t>(R) * ffn);
    std::vector<float> fc2_scale(static_cast<size_t>(R));
    for (int32_t r = 0; r < R; ++r) {
        radix4_convrot_f32(swiglu_f32.data() + static_cast<size_t>(r) * ffn, ffn, group);
        rowwise_quant_i8(fc2_i8.data() + static_cast<size_t>(r) * ffn,
                         &fc2_scale[r],
                         swiglu_f32.data() + static_cast<size_t>(r) * ffn, 1, ffn);
    }

    // 5) fc2 GEMM -> PURE delta (the caller applies the validated per-row
    //    gated residual: x[m] += delta[m] * gate_table[mod_row[m]]).
    gemm_i8_reference(delta_f32.data(), fc2_i8.data(),
                      w.wfc2.weight, fc2_scale.data(), w.wfc2.scale,
                      R, hidden, ffn);

    for (int32_t r = 0; r < R; ++r)
        for (int32_t c = 0; c < hidden; ++c)
            delta_out[static_cast<size_t>(r) * hidden + c] =
                (__hip_bfloat16)delta_f32[static_cast<size_t>(r) * hidden + c];
    return true;
}

bool ref_final_layer(
    const float* x_chunk_f32,
    const float* final_mod_w, const float* final_mod_b,
    const float* proj_w, const float* proj_b,
    float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim,
    std::string* err) {
    if (!x_chunk_f32 || !out_f32) return fail(err, "ref_final_layer: null pointer");
    if (R < 1 || hidden < 1 || out_dim < 1) return fail(err, "ref_final_layer: invalid dims");

    std::vector<float> modulated(static_cast<size_t>(R) * hidden);
    for (int32_t r = 0; r < R; ++r) {
        for (int32_t c = 0; c < hidden; ++c) {
            float mw = final_mod_w ? final_mod_w[c] : 0.0f;
            float mb = final_mod_b ? final_mod_b[c] : 0.0f;
            modulated[static_cast<size_t>(r) * hidden + c] =
                x_chunk_f32[static_cast<size_t>(r) * hidden + c] * (1.0f + mw) + mb;
        }
    }

    std::memset(out_f32, 0, static_cast<size_t>(R) * out_dim * sizeof(float));
    for (int32_t r = 0; r < R; ++r) {
        for (int32_t n = 0; n < out_dim; ++n) {
            float acc = proj_b ? proj_b[n] : 0.0f;
            for (int32_t k = 0; k < hidden; ++k) {
                acc += modulated[static_cast<size_t>(r) * hidden + k] *
                       proj_w[static_cast<size_t>(n) * hidden + k];
            }
            out_f32[static_cast<size_t>(r) * out_dim + n] = acc;
        }
    }
    return true;
}

bool ref_final_modulate_linear(
    const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
    const float* raw_adaln, const int32_t* final_mod_row,
    float* mod_out, int32_t rows, int32_t hidden, float eps,
    std::string* err) {
    if (!x || !norm_w || !raw_adaln || !final_mod_row || !mod_out)
        return fail(err, "ref_final_modulate_linear: null pointer");
    if (rows < 1 || hidden < 1) return fail(err, "ref_final_modulate_linear: invalid dims");

    for (int32_t r = 0; r < rows; ++r) {
        const int32_t mr = final_mod_row[r];
        float* orow = mod_out + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            for (int32_t c = 0; c < hidden; ++c) orow[c] = 0.0f;
            continue;
        }
        const __hip_bfloat16* xr = x + static_cast<size_t>(r) * hidden;
        const float* shift_row = raw_adaln + static_cast<size_t>(mr) * (2 * hidden);
        const float* scale_row = shift_row + hidden;
        float sq = 0.0f;
        for (int32_t c = 0; c < hidden; ++c) {
            float v = (float)xr[c];
            sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sq / static_cast<float>(hidden) + eps);
        for (int32_t c = 0; c < hidden; ++c) {
            float v = (float)xr[c];
            float wf = (float)norm_w[c];
            // exact BF16 intermediate rounding (matches launch_final_modulate)
            float norm_bf16 = (float)(__hip_bfloat16)((v * rstd) * wf);
            float sc_bf16 = (float)(__hip_bfloat16)(1.0f + scale_row[c]);
            float prod_bf16 = (float)(__hip_bfloat16)(norm_bf16 * sc_bf16);
            float res_bf16 = (float)(__hip_bfloat16)(prod_bf16 + shift_row[c]);
            orow[c] = res_bf16;
        }
    }
    return true;
}

bool ref_final_gather_linear(
    const float* mod_buf, const int32_t* dlist, int32_t base,
    int32_t n, int32_t hidden, const float* wt, const float* bt,
    float* out, int32_t OUT, std::string* err) {
    if (!mod_buf || !dlist || !wt || !out)
        return fail(err, "ref_final_gather_linear: null pointer");
    if (n < 0 || hidden < 1 || OUT < 1)
        return fail(err, "ref_final_gather_linear: invalid dims");
    for (int32_t i = 0; i < n; ++i) {
        const int32_t grow = dlist[base + i];
        const float* hrow = mod_buf + static_cast<size_t>(grow) * hidden;
        float* orow = out + static_cast<size_t>(i) * OUT;
        for (int32_t ncol = 0; ncol < OUT; ++ncol) {
            float acc = bt ? bt[ncol] : 0.0f;
            const float* wr = wt + static_cast<size_t>(ncol) * hidden;
            for (int32_t k = 0; k < hidden; ++k)
                acc += hrow[k] * wr[k];
            orow[ncol] = acc;
        }
    }
    return true;
}

// ===========================================================================
// launch_* — device core (SYCL device kernel bodies + host ref fallback)
// ===========================================================================

bool launch_fused_kv_projection(
    queue& q, const __hip_bfloat16* x_chunk,
    const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    const float* cosf, const float* sinf,
    __hip_half* q_out, __hip_half* k_persistent, __hip_half* v_persistent,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset,
    float vscale,
    const DitPerfOptConfig& cfg, FusedKvResult* result) {
    if (result) {
        result->ok = false; result->err.clear();
        result->rope_launches = 0; result->xmx_gemm_calls = 0; result->xmx_rc = 0;
        result->prof_prologue_ms = 0.0; result->prof_gemm_ms = 0.0; result->prof_rope_ms = 0.0;
        result->gemm_impl.clear();
    }
    const bool prof = p66_profile_enabled();
    if (!x_chunk || !q_out || !k_persistent || !v_persistent ||
        !shift_table || !scale_table || !mod_row) {
        if (result) result->err = "null pointer";
        return false;
    }
    // FIX: the delivered wrapper DISCARDED w/shift/scale/cos/sin and called
    // the reference with DitLayerWeights{} + nullptrs — the reference GEMM
    // then dereferenced a null weight pointer, and the "fused" output was
    // computed without the layer's norms/modulation at all.
    if (!w.n1 || !w.qn || !w.kn || !w.wqkv.weight || !w.wqkv.scale) {
        if (result) result->err = "missing n1/qn/kn/wqkv weights in DitLayerWeights";
        return false;
    }
    if (R < 1 || S < 1 || Sp < S || row_offset < 0) {
        if (result) result->err = "invalid dims";
        return false;
    }
    // PHASE64-F1 row-tiling: wrapper is the gate for ANY chunk_rows R
    // (p10 default chunk_rows=8192 included).  Every launch issued below is
    // capped; the wrapper loops row slices internally.  Per-launch numbers:
    //   prologue    R_t * 256 WI (1 WG/row; per-WG SLM 23,552 B at default)
    //   qkv GEMM    xpu_i8_gemm_bf16 oneDNN/XMX — single fast call per tile
    //                (oneDNN manages its own threading; no SYCL WI cap)
    //   QK RoPE     R_t * heads WI (1 WI/(row,head); R_t <= 1755 at default)
    //   SLM         R_t * 23,552 B (prologue) <= 131,072 B => R_t <= 5
    const int32_t hidden = (cfg.hidden > 0) ? cfg.hidden : kHidden;
    const int32_t inner = (cfg.inner > 0) ? cfg.inner : kInner;
    const int32_t H = (cfg.heads > 0) ? cfg.heads : kHeads;
    const int32_t qkv_combined = 3 * inner;
    const int32_t group = (cfg.convrot_group > 0) ? cfg.convrot_group : kConvrotGroup;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    // PHASE69: query the runtime per-WG SLM cap from the device (B70 = 131,072 B)
    // and never exceed it; optionally tighten it per kernel via P69_*_SLM_CAP.
    const int64_t p69_hw_slm_cap = p69_device_slm_cap(q);
    const int64_t slm_cap_hw = std::min<int64_t>(static_cast<int64_t>(kMaxSlmBytes), p69_hw_slm_cap);
    const int64_t slm_cap = p69_slm_budget(slm_cap_hw, "P69_KV_SLM_CAP");
    // PHASE68 (P68_OPT_TILE, default off): the compact prologue kernel
    // (launch_fused_prologue_tile_compact) drops the rowbuf[hidden] f32 SLM and
    // needs only (wg_size + g) f32 = 2,048 B/WG => KV R_t = min(98304/256,
    // 98304/56, 131072/2048) = 64 at default dims.  Without the option the p67
    // prologue SLM formula ((256 + hidden + g)*4 = 23,552 B) stays in force.
    const bool opt_tile = p68_opt_tile();
    const int64_t slm_prologue_per_wg = opt_tile
        ? (256 + static_cast<int64_t>(group)) * 4
        : (256 + static_cast<int64_t>(hidden) + static_cast<int64_t>(group)) * 4;
    if (slm_prologue_per_wg > slm_cap) {
        if (result)
            result->err = "kv: prologue SLM " + std::to_string(slm_prologue_per_wg) +
                          " B exceeds 131,072 B per WG (not row-tileable)";
        return false;
    }
    if (256 > cap || H > cap) {
        if (result) result->err = "kv: per-row WI exceeds 98,304 cap; reduce chunk_rows";
        return false;
    }
    // row tile: largest R_t >= 1 satisfying prologue WI + SLM and RoPE WI caps
    auto row_tile_for = [](int64_t R_, int64_t wi_per_row, int64_t slm_per_row,
                           int64_t cap_wi, int64_t cap_slm) -> int64_t {
        if (wi_per_row <= 0 || slm_per_row < 0) return 0;
        if (wi_per_row > cap_wi || slm_per_row > cap_slm) return 0;
        int64_t rt = R_;
        rt = std::min(rt, cap_wi / wi_per_row);
        if (slm_per_row > 0) rt = std::min(rt, cap_slm / slm_per_row);
        return rt;  // >= 1 guaranteed by per-row checks
    };
    const int64_t rt_pro = row_tile_for(R, 256, slm_prologue_per_wg, cap, slm_cap);
    // PHASE71: with P71_OPT_PAR=1 the RoPE kernel is 1 WG of 32 WIs per
    // (row, head) => WI per row = H * 32 = 1,792 (not H); SLM 32*2*4 = 256 B
    // per WG (per row: 256 B, negligible).  rt_rope = 98304/1792 = 54, so the
    // KV rt stays prologue-bound (32 with P69_KV_SLM_CAP=65536; same as p70).
    // Default OFF => p70 WI per row = H (unchanged).
    const int64_t p71_rope_wi_per_row = p71_opt_par() ? (static_cast<int64_t>(H) * 32) : static_cast<int64_t>(H);
    const int64_t rt_rope = row_tile_for(R, p71_rope_wi_per_row, 0, cap, slm_cap);
    if (rt_pro == 0 || rt_rope == 0) {
        if (result) result->err = "kv: kernel not row-tileable (WI/SLM per row over cap)";
        return false;
    }
    const int64_t rt = std::min(rt_pro, rt_rope);
    // PHASE68 profiling (timing only): stage envelope = whole wrapper wall minus
    // the measured stages (alloc + frees + final q.wait + loop overhead);
    // prof_state_ms = the oneDNN side (get_state + execute + stream.wait).
    const bool p68v = p68_profile_verbose();
    const double p68_t_entry = p66_now_ms();
    double p68_alloc_ms = 0.0, p68_wait_ms = 0.0;
    if (p68_profile_main())
        std::printf("[P68PROF] kv tile plan: R=%d rt=%lld tiles=%lld prologue_slm=%lld B/row "
                    "prologue_wi=%lld rope_wi=%lld opt_tile=%d slm_cap_hw=%lld slm_cap_used=%lld "
                    "slm_total=%lld opt_par=%d warmup=%d\n", (int)R, (long long)rt,
                    (long long)((R + rt - 1) / rt), (long long)slm_prologue_per_wg,
                    (long long)(rt * 256), (long long)(rt * p71_rope_wi_per_row), (int)opt_tile,
                    (long long)slm_cap_hw, (long long)slm_cap,
                    (long long)(rt * slm_prologue_per_wg), (int)p71_opt_par(), (int)p68_warmup_enabled());
    if (static_cast<int64_t>(row_offset) + R > Sp) {
        if (result) result->err = "kv: row_offset + R exceeds Sp";
        return false;
    }

    // per-tile scratch (device USM; freed before return)
    int64_t p68_g_hits0 = 0, p68_g_misses0 = 0, p68_g_entries0 = 0;
    if (p68v) xpu_i8_gemm_stats(&p68_g_hits0, &p68_g_misses0, &p68_g_entries0);
    const double p68_a0 = p66_now_ms();
    int8_t* d_qi8 = sycl::malloc_device<int8_t>(static_cast<size_t>(R) * hidden, q);
    float* d_qscale = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    __hip_bfloat16* d_qkv = sycl::malloc_device<__hip_bfloat16>(
        static_cast<size_t>(R) * qkv_combined, q);
    if (!d_qi8 || !d_qscale || !d_qkv) {
        if (d_qi8) sycl::free(d_qi8, q);
        if (d_qscale) sycl::free(d_qscale, q);
        if (d_qkv) sycl::free(d_qkv, q);
        if (result) result->err = "kv: device scratch allocation failed";
        return false;
    }
    p68_alloc_ms += p66_now_ms() - p68_a0;
    // PHASE71: rope tile = cap / WI-per-row (H default; H*256 with P71_OPT_PAR).
    const int32_t rope_tile = static_cast<int32_t>(cap / p71_rope_wi_per_row >= 1 ? cap / p71_rope_wi_per_row : 1);
    int64_t launches = 0;
    const char* impl = nullptr;
    // PHASE71 (P68_OPT_WARMUP=1, default OFF): warm up the oneDNN primitive for
    // the first tile's GEMM shape BEFORE the timed tile loop (cold JIT is paid
    // here, outside the profiled stage timers).  Not inside the timed loop.
    if (cfg.use_xmx_gemm && p68_warmup_enabled()) {
        const int64_t first_rows = (rt <= R) ? rt : R;
        ensure_gemm_warmed(&q, first_rows, hidden, qkv_combined, 2);  // dst_dt=2=bf16
    }
    for (int64_t r0 = 0; r0 < R; r0 += rt) {
        const int64_t rows = (r0 + rt <= R) ? rt : (R - r0);
        // 1) prologue: RMSNorm + per-row AdaLN + ConvRot + rowwise int8 quant
        //    WI = rows (1 WG/row); SLM = per-WG.
        const double tp0 = prof ? p66_now_ms() : 0.0;
        // PHASE68 (P68_OPT_TILE, default off): compact prologue (SLM (wg+g)*4 =
        // 2,048 B/WG) => R_t up to 64 at default dims; else the p67 kernel.
        sycl::event ev_prologue = opt_tile
            ? detail_kernels::launch_fused_prologue_tile_compact(
                  q, x_chunk + static_cast<size_t>(r0) * hidden,
                  d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                  w.n1, shift_table, scale_table, mod_row,
                  row_offset + static_cast<int32_t>(r0), nullptr,
                  static_cast<int32_t>(rows), hidden, group, kRmsEps)
            : detail_kernels::launch_fused_prologue_tile(
                  q, x_chunk + static_cast<size_t>(r0) * hidden,
                  d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                  w.n1, shift_table, scale_table, mod_row,
                  row_offset + static_cast<int32_t>(r0), nullptr,
                  static_cast<int32_t>(rows), hidden, group, kRmsEps);
        ++launches;
        ev_prologue.wait();
        if (prof && result) result->prof_prologue_ms += p66_now_ms() - tp0;
        // 2) qkv GEMM via oneDNN/XMX int8 GEMM (fast hardware path).
        //    out = bf16_rne( qi8[rows,hidden] @ wqkv[qkv_combined,hidden]^T
        //                    * qscale[rows] * wqkv.scale[qkv_combined] )
        //    One call per tile; oneDNN manages threading internally.
        if (cfg.use_xmx_gemm) {
            const double tg0 = prof ? p66_now_ms() : 0.0;
            int rc = xpu_i8_gemm_bf16(
                d_qi8 + static_cast<size_t>(r0) * hidden,
                w.wqkv.weight, d_qscale + r0, w.wqkv.scale,
                0, nullptr, nullptr,
                d_qkv + static_cast<size_t>(r0) * qkv_combined,
                static_cast<int64_t>(rows), static_cast<int64_t>(hidden),
                static_cast<int64_t>(qkv_combined),
                &q, &impl);
            if (result) {
                result->xmx_gemm_calls += 1;
                if (rc != 0 && result->xmx_rc == 0) result->xmx_rc = rc;
                if (impl) result->gemm_impl = impl;
                if (prof) result->prof_gemm_ms += p66_now_ms() - tg0;
            }
            if (p68v) {
                const double gms = p66_now_ms() - tg0;
                int64_t hh = 0, mm = 0, ee = 0; xpu_i8_gemm_stats(&hh, &mm, &ee);
                std::printf("[P68PROF] kv gemm call tile=%lld rows=%d M=%lld K=%d N=%d call_ms=%.3f "
                            "cache_hit=%lld cache_miss=%lld rc=%d impl='%s'\n",
                            (long long)(r0 / rt), (int)rows, (long long)rows, (int)hidden,
                            (int)qkv_combined, gms, (long long)(hh - p68_g_hits0),
                            (long long)(mm - p68_g_misses0), rc, impl ? impl : "?");
                p68_g_hits0 = hh; p68_g_misses0 = mm; (void)ee;
            }
            if (rc != 0) {
                sycl::free(d_qi8, q); sycl::free(d_qscale, q); sycl::free(d_qkv, q);
                if (result) result->err = "kv: xpu_i8_gemm_bf16 failed rc=" + std::to_string(rc);
                return false;
            }
        } else {
            // scalar SYCL fallback (slow; reference only).  PHASE66: tiled so
            // every launch is <= kMaxWorkItemsPerLaunch (the old one-launch
            // 64-WI per output element needed rows*N*64 <= 98,304 WI).
            launch_fused_gemm_scalar_tiled(
                q, d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                w.wqkv.weight, w.wqkv.scale,
                d_qkv + static_cast<size_t>(r0) * qkv_combined,
                static_cast<int32_t>(rows), hidden, qkv_combined);
            ++launches;
        }
        // PHASE79 diagnostic hook (P10_FUSED_KV_DIAG=<dir>; default OFF):
        // dump the fused prologue quant rows + qkv GEMM rows (first tile) and
        // the fused rope output k/v rows to <dir>/*.bin for offline
        // comparison with the dense path.  Host memcpy only -- no new kernels,
        // no gate effect (the gate decision is made by p10_long_dit.cpp).
        {
            static bool diag_done = false;
            const char* ddir = std::getenv("P10_FUSED_KV_DIAG");
            if (!diag_done && ddir && ddir[0] && r0 == 0) {
                diag_done = true;
                const size_t nq = static_cast<size_t>(rows) * hidden;
                const size_t n1 = static_cast<size_t>(rows);
                const size_t n3 = static_cast<size_t>(rows) * qkv_combined;
                std::vector<int8_t> hq(nq);
                std::vector<float> hs(n1);
                std::vector<uint16_t> hb(n3);
                q.memcpy(hq.data(), d_qi8, nq).wait();
                q.memcpy(hs.data(), d_qscale, n1 * 4).wait();
                q.memcpy(hb.data(), d_qkv, n3 * 2).wait();
                char fn[1200];
                if (cosf && sinf) {
                    std::vector<float> hc(static_cast<size_t>(rows) * (kRotDim / 2)), hsn(static_cast<size_t>(rows) * (kRotDim / 2));
                    q.memcpy(hc.data(), cosf, hc.size() * 4).wait();
                    q.memcpy(hsn.data(), sinf, hsn.size() * 4).wait();
                    std::snprintf(fn, sizeof(fn), "%s/fused_cos_rows%zu.f32", ddir, (size_t)rows);
                    if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hc.data(), 4, hc.size(), f); std::fclose(f); }
                    std::snprintf(fn, sizeof(fn), "%s/fused_sin_rows%zu.f32", ddir, (size_t)rows);
                    if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hsn.data(), 4, hsn.size(), f); std::fclose(f); }
                }
                std::snprintf(fn, sizeof(fn), "%s/fused_prologue_qi8_rows%zu.bin", ddir, (size_t)rows);
                if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hq.data(), 1, nq, f); std::fclose(f); }
                std::snprintf(fn, sizeof(fn), "%s/fused_prologue_qscale.bin", ddir);
                if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hs.data(), 4, n1, f); std::fclose(f); }
                std::snprintf(fn, sizeof(fn), "%s/fused_qkv_gemm_rows%zu.bf16", ddir, (size_t)rows);
                if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hb.data(), 2, n3, f); std::fclose(f); }
                std::fprintf(stderr, "[p10][kv-diag] dumped fused prologue+gemm rows=%d -> %s\n", (int)rows, ddir);
            }
        }
        ++launches;
        // 3) QK RMSNorm + RoPE + gather (tiled; WI = rows*H <= cap)
        for (int64_t rs = 0; rs < rows; rs += rope_tile) {
            const int64_t rrows = (rs + rope_tile <= rows) ? rope_tile : (rows - rs);
            const double tr0 = prof ? p66_now_ms() : 0.0;
            sycl::event ev_rope = detail_kernels::launch_qk_rmsnorm_rope_gather_tile(
                q, d_qkv + static_cast<size_t>(r0 + rs) * qkv_combined,
                cosf ? cosf + static_cast<size_t>(r0 + rs) * (kRotDim / 2) : nullptr,
                sinf ? sinf + static_cast<size_t>(r0 + rs) * (kRotDim / 2) : nullptr,
                w.qn, w.kn,
                q_out + static_cast<size_t>(r0 + rs) * inner,
                k_persistent, v_persistent, vscale,
                static_cast<int32_t>(rrows), S, Sp,
                row_offset + static_cast<int32_t>(r0 + rs), inner);
            ++launches;
            ev_rope.wait();
            if (result) { result->rope_launches += 1; if (prof) result->prof_rope_ms += p66_now_ms() - tr0; }
        }
    }
    // PHASE79 diagnostic hook (P10_FUSED_KV_DIAG=<dir>; default OFF): dump
    // the fused KV rows (k_persistent/v_persistent, rows [row_offset,
    // row_offset+R)) so they can be compared offline with the dense path.
    {
        const char* ddir = std::getenv("P10_FUSED_KV_DIAG");
        static bool kvdiag_done = false;
        if (!kvdiag_done && ddir && ddir[0]) {
            kvdiag_done = true;
            const size_t n = static_cast<size_t>(R) * inner;
            std::vector<uint16_t> hk(n), hv(n);
            q.memcpy(hk.data(), k_persistent + static_cast<size_t>(row_offset) * inner, n * 2).wait();
            q.memcpy(hv.data(), v_persistent + static_cast<size_t>(row_offset) * inner, n * 2).wait();
            char fn[1200];
            std::snprintf(fn, sizeof(fn), "%s/fused_k_f16_rows%d.bin", ddir, (int)R);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hk.data(), 2, n, f); std::fclose(f); }
            std::snprintf(fn, sizeof(fn), "%s/fused_v_f16_rows%d.bin", ddir, (int)R);
            if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(hv.data(), 2, n, f); std::fclose(f); }
            std::fprintf(stderr, "[p10][kv-diag] dumped fused k/v rows=%d -> %s\n", (int)R, ddir);
        }
    }
    const double p68_ww0 = p66_now_ms();
    q.wait();
    p68_wait_ms += p66_now_ms() - p68_ww0;
    const double p68_a1 = p66_now_ms();
    sycl::free(d_qi8, q);
    sycl::free(d_qscale, q);
    sycl::free(d_qkv, q);
    p68_alloc_ms += p66_now_ms() - p68_a1;
    if (p68v) {
        // P66_PROFILE=1 is expected together with P66_PROFILE_VERBOSE=1; the
        // stage accumulators are zero when prof is off, so the residual 'other'
        // would then swallow the unmeasured stages.
        const double p68_wall = p66_now_ms() - p68_t_entry;
        const double p68_acc = (result ? result->prof_prologue_ms + result->prof_gemm_ms +
                                         result->prof_rope_ms : 0.0);
        std::printf("[P68PROF] kv wrapper_ms=%.3f stages_ms=%.3f prologue=%.3f gemm=%.3f rope=%.3f "
                    "alloc_free=%.3f final_wait=%.3f other=%.3f%s\n", p68_wall, p68_acc,
                    result ? result->prof_prologue_ms : 0.0, result ? result->prof_gemm_ms : 0.0,
                    result ? result->prof_rope_ms : 0.0, p68_alloc_ms, p68_wait_ms,
                    p68_wall - p68_acc - p68_alloc_ms - p68_wait_ms,
                    prof ? "" : " (P66_PROFILE off: residual includes unmeasured stages)");
    }

    if (result) {
        result->ok = true;
        result->kernel_launches = launches;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_mlp_swiglu(
    queue& q, const __hip_bfloat16* x_chunk,
    const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    __hip_bfloat16* delta_out,
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg, FusedMlpResult* result) {
    if (result) {
        result->ok = false; result->err.clear();
        result->epilogue_launches = 0; result->xmx_gemm_calls = 0; result->xmx_rc = 0;
        result->prof_prologue_ms = 0.0; result->prof_gemm_ms = 0.0; result->prof_epilogue_ms = 0.0;
        result->gemm_impl.clear();
    }
    const bool prof = p66_profile_enabled();
    if (!x_chunk || !delta_out || !shift_table || !scale_table || !mod_row) {
        if (result) result->err = "null pointer";
        return false;
    }
    if (!w.n2 || !w.wfc1.weight || !w.wfc1.scale || !w.wfc2.weight || !w.wfc2.scale) {
        if (result) result->err = "missing n2/wfc1/wfc2 weights in DitLayerWeights";
        return false;
    }
    if (R < 1 || row_offset < 0) {
        if (result) result->err = "invalid dims";
        return false;
    }
    // PHASE64-F1 row-tiling: wrapper is the gate for ANY chunk_rows R.
    // Per-launch numbers:
    //   prologue    R_t * 256 WI (1 WG/row; per-WG SLM 23,552 B at default)
    //   fc1 GEMM    xpu_i8_gemm_f32 (PHASE67 f32 output) or xpu_i8_gemm_bf16
    //               oneDNN/XMX — single fast call per tile
    //   mlp epilogue R_t * 256 WI (SwiGLU+ConvRot+quant, 1 WG/row over ffn)
    //   fc2 GEMM    xpu_i8_gemm_bf16 oneDNN/XMX — single fast call per tile
    //   SLM         max(prologue 23,552, epilogue 72,704) * R_t <= 131,072 => R_t <= 1
    //                at default dims (epilogue SLM 72,704 B per WG dominates)
    const int32_t hidden = (cfg.hidden > 0) ? cfg.hidden : kHidden;
    const int32_t ffn = (cfg.ffn > 0) ? cfg.ffn : kFfn;
    const int32_t fc1_combined = 2 * ffn;
    const int32_t group = (cfg.convrot_group > 0) ? cfg.convrot_group : kConvrotGroup;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    // PHASE69: runtime per-WG SLM cap from the device + optional P69_MLP_SLM_CAP.
    const int64_t p69_hw_slm_cap = p69_device_slm_cap(q);
    const int64_t slm_cap_hw = std::min<int64_t>(static_cast<int64_t>(kMaxSlmBytes), p69_hw_slm_cap);
    const int64_t slm_cap = p69_slm_budget(slm_cap_hw, "P69_MLP_SLM_CAP");
    // PHASE68 (P68_OPT_TILE, default off): compact prologue (SLM (wg+g)*4 =
    // 2,048 B/WG) and in-place-convrot epilogue (SLM (ffn+g)*4 = 58,368 B/WG,
    // no second ffn-sized buffer) => MLP R_t = min(98304/256, 131072/58368) = 2
    // (p67: 23,552 / 115,712 B => R_t = 1).  Without the option both p67
    // formulas are unchanged.
    const bool opt_fast = p68_opt_fast();
    const bool opt_tile = p68_opt_tile() || opt_fast;  // fast implies compact prologue
    const int64_t slm_prologue_per_wg = opt_tile
        ? (256 + static_cast<int64_t>(group)) * 4
        : (256 + static_cast<int64_t>(hidden) + static_cast<int64_t>(group)) * 4;
    // epilogue per-WG SLM: p67 swbuf[ffn] f32 + sqbuf[ffn] f32 + groupbuf[g] f32
    // (p68b opt: swbuf[ffn] f32 + groupbuf[g] f32 only = 58,368 B/WG)
    // (p68c fast epilogue: groupbuf[g] f32 only = 1,024 B/WG; sw_temp global)
    const int64_t slm_epilogue_per_wg = opt_fast
        ? static_cast<int64_t>(group) * 4
        : (opt_tile
               ? (static_cast<int64_t>(ffn) + static_cast<int64_t>(group)) * 4
               : (static_cast<int64_t>(ffn) * 2 + static_cast<int64_t>(group)) * 4);

    if (slm_prologue_per_wg > slm_cap || slm_epilogue_per_wg > slm_cap) {
        if (result)
            result->err = "mlp: per-WG SLM " +
                          std::to_string(std::max(slm_prologue_per_wg, slm_epilogue_per_wg)) +
                          " B exceeds 131,072 B (not row-tileable)";
        return false;
    }
    // PHASE63-M1b (restored from the validated p65 wrapper): the MLP kernel
    // reads w_gate/w_up as ffn rows of `hidden` (w_up = wfc1 + ffn*hidden,
    // w_up_scale = wfc1.scale + ffn) and w_down as `hidden` rows of `ffn`.
    // Fail-closed if the caller's DitLayerWeights does not match that layout
    // (the harness sets n=2*ffn for wfc1 and k=ffn for wfc2):
    //   w.wfc1.N == 2*ffn  (fc1 combined gate+up)   w.wfc1.K == hidden
    //   w.wfc2.N == hidden (down rows)              w.wfc2.K == ffn
    if (w.wfc1.N != 2 * ffn || w.wfc1.K != hidden || w.wfc1.N <= 0 || w.wfc1.K <= 0 ||
        w.wfc2.N != hidden || w.wfc2.K != ffn || w.wfc2.N <= 0 || w.wfc2.K <= 0) {
        if (result) result->err = "mlp: fc1/fc2 weight layout mismatch with kernel-4 mapping";
        return false;
    }
    if (256 > cap) {
        if (result) result->err = "mlp: per-row WI exceeds 98,304 cap; reduce chunk_rows";
        return false;
    }
    auto row_tile_for = [](int64_t R_, int64_t wi_per_row, int64_t slm_per_row,
                           int64_t cap_wi, int64_t cap_slm) -> int64_t {
        if (wi_per_row <= 0 || slm_per_row < 0) return 0;
        if (wi_per_row > cap_wi || slm_per_row > cap_slm) return 0;
        int64_t rt = R_;
        rt = std::min(rt, cap_wi / wi_per_row);
        if (slm_per_row > 0) rt = std::min(rt, cap_slm / slm_per_row);
        return rt;
    };
    const int64_t rt_pro = row_tile_for(R, 256, slm_prologue_per_wg, cap, slm_cap);
    const int64_t rt_epi = row_tile_for(R, 256, slm_epilogue_per_wg, cap, slm_cap);
    if (rt_pro == 0 || rt_epi == 0) {
        if (result) result->err = "mlp: kernel not row-tileable (WI/SLM per row over cap)";
        return false;
    }
    const int64_t rt = std::min(rt_pro, rt_epi);
    // MLP does not write k/v persistent; no Sp bound needed.

    // PHASE67: fc1 GEMM output dtype.  With cfg.use_xmx_gemm (oneDNN/XMX) and
    // cfg.f32_fc1_output the fc1 GEMM is xpu_i8_gemm_f32 -> f32 buffer (no
    // intermediate bf16 rounding; matches the f32 host reference).  Otherwise
    // (scalar fallback, or f32_fc1_output=false) the p66 path is unchanged:
    // bf16 fc1 output from xpu_i8_gemm_bf16 / scalar tiled GEMM.
    const bool fc1_f32 = cfg.use_xmx_gemm && cfg.f32_fc1_output;

    // PHASE68 profiling (timing only): stage envelope = whole wrapper wall minus
    // the measured stages (alloc + frees + final q.wait + loop overhead).
    const bool p68v = p68_profile_verbose();
    const double p68_t_entry = p66_now_ms();
    double p68_alloc_ms = 0.0, p68_wait_ms = 0.0;
    if (p68_profile_main())
        std::printf("[P68PROF] mlp tile plan: R=%d rt=%lld tiles=%lld prologue_slm=%lld B/row "
                    "epilogue_slm=%lld B/row fc1_f32=%d opt_tile=%d opt_fast=%d slm_cap_hw=%lld slm_cap_used=%lld "
                    "slm_total=%lld opt_par=%d warmup=%d\n", (int)R,
                    (long long)rt, (long long)((R + rt - 1) / rt),
                    (long long)slm_prologue_per_wg, (long long)slm_epilogue_per_wg,
                    (int)fc1_f32, (int)opt_tile, (int)opt_fast,
                    (long long)slm_cap_hw, (long long)slm_cap,
                    (long long)(rt * std::max(slm_prologue_per_wg, slm_epilogue_per_wg)),
                    (int)p71_opt_par(), (int)p68_warmup_enabled());
    int64_t p68_g_hits0 = 0, p68_g_misses0 = 0, p68_g_entries0 = 0;
    if (p68v) xpu_i8_gemm_stats(&p68_g_hits0, &p68_g_misses0, &p68_g_entries0);

    // per-tile scratch (device USM; freed before return)
    const double p68_a0 = p66_now_ms();
    int8_t* d_qi8 = sycl::malloc_device<int8_t>(static_cast<size_t>(R) * hidden, q);
    float* d_qscale = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    __hip_bfloat16* d_fc1 = fc1_f32 ? nullptr
        : sycl::malloc_device<__hip_bfloat16>(static_cast<size_t>(R) * fc1_combined, q);
    float* d_fc1_f32 = fc1_f32
        ? sycl::malloc_device<float>(static_cast<size_t>(R) * fc1_combined, q) : nullptr;
    int8_t* d_sq8 = sycl::malloc_device<int8_t>(static_cast<size_t>(R) * ffn, q);
    float* d_sq_scale = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    // PHASE68c (P68_OPT_FAST=1): SwiGLU row temp in global USM (R*ffn f32 =
    // 3.67 MB at R=64) so the epilogue needs only groupbuf[g] SLM (~1 KB/WG).
    float* d_sw_temp = opt_fast
        ? sycl::malloc_device<float>(static_cast<size_t>(R) * ffn, q) : nullptr;
    if (!d_qi8 || !d_qscale || (!d_fc1 && !d_fc1_f32) || !d_sq8 || !d_sq_scale ||
        (opt_fast && !d_sw_temp)) {
        if (d_qi8) sycl::free(d_qi8, q);
        if (d_qscale) sycl::free(d_qscale, q);
        if (d_fc1) sycl::free(d_fc1, q);
        if (d_fc1_f32) sycl::free(d_fc1_f32, q);
        if (d_sq8) sycl::free(d_sq8, q);
        if (d_sq_scale) sycl::free(d_sq_scale, q);
        if (d_sw_temp) sycl::free(d_sw_temp, q);
        if (result) result->err = "mlp: device scratch allocation failed";
        return false;
    }
    p68_alloc_ms += p66_now_ms() - p68_a0;
    int64_t launches = 0;
    const char* impl = nullptr;
    // PHASE71 (P68_OPT_WARMUP=1, default OFF): warm up the oneDNN primitives for
    // the first tile's GEMM shapes BEFORE the timed tile loop (fc1 f32 out
    // when fc1_f32, fc2 bf16 out); cold JIT is paid here, outside the timed
    // stage timers.  Never inside the timed tile loop.
    if (cfg.use_xmx_gemm && p68_warmup_enabled()) {
        const int64_t first_rows = (rt <= R) ? rt : R;
        ensure_gemm_warmed(&q, first_rows, hidden, fc1_combined, fc1_f32 ? 0 : 2);  // fc1
        ensure_gemm_warmed(&q, first_rows, ffn, hidden, 2);                        // fc2 bf16
    }
    for (int64_t r0 = 0; r0 < R; r0 += rt) {
        const int64_t rows = (r0 + rt <= R) ? rt : (R - r0);
        // 1) prologue: RMSNorm + per-row AdaLN + ConvRot + rowwise int8 quant
        const double tp0 = prof ? p66_now_ms() : 0.0;
        // PHASE68 (P68_OPT_TILE, default off): compact prologue; else p67 kernel.
        sycl::event ev_prologue = opt_tile
            ? detail_kernels::launch_fused_prologue_tile_compact(
                  q, x_chunk + static_cast<size_t>(r0) * hidden,
                  d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                  w.n2, shift_table, scale_table, mod_row,
                  row_offset + static_cast<int32_t>(r0), nullptr,
                  static_cast<int32_t>(rows), hidden, group, kRmsEps)
            : detail_kernels::launch_fused_prologue_tile(
                  q, x_chunk + static_cast<size_t>(r0) * hidden,
                  d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                  w.n2, shift_table, scale_table, mod_row,
                  row_offset + static_cast<int32_t>(r0), nullptr,
                  static_cast<int32_t>(rows), hidden, group, kRmsEps);
        ++launches;
        ev_prologue.wait();
        if (prof && result) result->prof_prologue_ms += p66_now_ms() - tp0;
        // 2) fc1 gate/up GEMM via oneDNN/XMX int8 GEMM:
        //    fc1[rows,2*ffn] = qi8[rows,hidden] @ wfc1[2*ffn,hidden]^T
        //                      * qscale[rows] * wfc1.scale[2*ffn]
        //    PHASE67: f32 output (xpu_i8_gemm_f32, no intermediate bf16 cast)
        //    when cfg.f32_fc1_output (default); else p66 bf16_rne output.
        if (cfg.use_xmx_gemm && fc1_f32) {
            // PHASE67: fc1 gate/up GEMM with f32 output (xpu_i8_gemm_f32):
            //    fc1[rows,2*ffn] = (qi8[rows,hidden] @ wfc1[2*ffn,hidden]^T
            //                       * qscale[rows] * wfc1.scale[2*ffn])   (f32, no bf16 cast)
            const double tg0 = prof ? p66_now_ms() : 0.0;
            int rc = xpu_i8_gemm_f32(
                d_qi8 + static_cast<size_t>(r0) * hidden,
                w.wfc1.weight, d_qscale + r0, w.wfc1.scale,
                0, nullptr,
                d_fc1_f32 + static_cast<size_t>(r0) * fc1_combined,
                static_cast<int64_t>(rows), static_cast<int64_t>(hidden),
                static_cast<int64_t>(fc1_combined),
                &q, &impl);
            if (result) {
                result->xmx_gemm_calls += 1;
                if (rc != 0 && result->xmx_rc == 0) result->xmx_rc = rc;
                if (impl) result->gemm_impl = impl;
                if (prof) result->prof_gemm_ms += p66_now_ms() - tg0;
            }
            if (p68v) {
                const double gms = p66_now_ms() - tg0;
                int64_t hh = 0, mm = 0, ee = 0; xpu_i8_gemm_stats(&hh, &mm, &ee);
                std::printf("[P68PROF] mlp gemm call tile=%lld kind=fc1 M=%lld K=%d N=%d call_ms=%.3f "
                            "cache_hit=%lld cache_miss=%lld rc=%d impl='%s'\n",
                            (long long)(r0 / rt), (long long)rows, (int)hidden, (int)fc1_combined,
                            gms, (long long)(hh - p68_g_hits0), (long long)(mm - p68_g_misses0),
                            rc, impl ? impl : "?");
                p68_g_hits0 = hh; p68_g_misses0 = mm; (void)ee;
            }
            if (rc != 0) {
                sycl::free(d_qi8, q); sycl::free(d_qscale, q); sycl::free(d_fc1_f32, q);
                sycl::free(d_sq8, q); sycl::free(d_sq_scale, q);
                if (d_sw_temp) sycl::free(d_sw_temp, q);
                if (result) result->err = "mlp: xpu_i8_gemm_f32 fc1 failed rc=" + std::to_string(rc);
                return false;
            }
        } else if (cfg.use_xmx_gemm) {
            const double tg0 = prof ? p66_now_ms() : 0.0;
            int rc = xpu_i8_gemm_bf16(
                d_qi8 + static_cast<size_t>(r0) * hidden,
                w.wfc1.weight, d_qscale + r0, w.wfc1.scale,
                0, nullptr, nullptr,
                d_fc1 + static_cast<size_t>(r0) * fc1_combined,
                static_cast<int64_t>(rows), static_cast<int64_t>(hidden),
                static_cast<int64_t>(fc1_combined),
                &q, &impl);
            if (result) {
                result->xmx_gemm_calls += 1;
                if (rc != 0 && result->xmx_rc == 0) result->xmx_rc = rc;
                if (impl) result->gemm_impl = impl;
                if (prof) result->prof_gemm_ms += p66_now_ms() - tg0;
            }
            if (rc != 0) {
                sycl::free(d_qi8, q); sycl::free(d_qscale, q); sycl::free(d_fc1, q);
                sycl::free(d_sq8, q); sycl::free(d_sq_scale, q);
                if (d_sw_temp) sycl::free(d_sw_temp, q);
                if (result) result->err = "mlp: xpu_i8_gemm_bf16 fc1 failed rc=" + std::to_string(rc);
                return false;
            }
        } else {
            launch_fused_gemm_scalar_tiled(
                q, d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
                w.wfc1.weight, w.wfc1.scale,
                d_fc1 + static_cast<size_t>(r0) * fc1_combined,
                static_cast<int32_t>(rows), hidden, fc1_combined);
            ++launches;
        }
        ++launches;
        // 3) MLP epilogue: SwiGLU + ConvRot + rowwise int8 quant -> sq8[rows,ffn]
        //    WI = rows (1 WG/row); SLM = per-WG.
        const double te0 = prof ? p66_now_ms() : 0.0;
        // PHASE68 (P68_OPT_TILE, default off): in-place ConvRot epilogue
        // (SLM (ffn+g)*4 = 58,368 B/WG => R_t = 2, 32 tiles instead of 64).
        sycl::event ev_epi = opt_fast
            ? (fc1_f32
                   ? detail_kernels::launch_fused_mlp_epilogue_tile_fast_f32in(
                         q, d_fc1_f32 + static_cast<size_t>(r0) * fc1_combined,
                         d_sw_temp + static_cast<size_t>(r0) * ffn,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group)
                   : detail_kernels::launch_fused_mlp_epilogue_tile_fast_bf16in(
                         q, d_fc1 + static_cast<size_t>(r0) * fc1_combined,
                         d_sw_temp + static_cast<size_t>(r0) * ffn,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group))
            : opt_tile
            ? (fc1_f32
                   ? detail_kernels::launch_fused_mlp_epilogue_tile_f32in_compact(
                         q, d_fc1_f32 + static_cast<size_t>(r0) * fc1_combined,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group)
                   : detail_kernels::launch_fused_mlp_epilogue_tile_bf16in_compact(
                         q, d_fc1 + static_cast<size_t>(r0) * fc1_combined,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group))
            : (fc1_f32
                   ? detail_kernels::launch_fused_mlp_epilogue_tile_f32in(
                         q, d_fc1_f32 + static_cast<size_t>(r0) * fc1_combined,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group)
                   : detail_kernels::launch_fused_mlp_epilogue_tile(
                         q, d_fc1 + static_cast<size_t>(r0) * fc1_combined,
                         d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                         static_cast<int32_t>(rows), hidden, ffn, group));
        ++launches;
        ev_epi.wait();
        if (result) { result->epilogue_launches += 1; if (prof) result->prof_epilogue_ms += p66_now_ms() - te0; }
        // 4) fc2 down GEMM via oneDNN/XMX int8 GEMM:
        //    delta[rows,hidden] = bf16_rne( sq8[rows,ffn] @ wfc2[hidden,ffn]^T
        //                                   * sq_scale[rows] * wfc2.scale[hidden] )
        if (cfg.use_xmx_gemm) {
            const double tg0 = prof ? p66_now_ms() : 0.0;
            int rc = xpu_i8_gemm_bf16(
                d_sq8 + static_cast<size_t>(r0) * ffn,
                w.wfc2.weight, d_sq_scale + r0, w.wfc2.scale,
                0, nullptr, nullptr,
                delta_out + static_cast<size_t>(r0) * hidden,
                static_cast<int64_t>(rows), static_cast<int64_t>(ffn),
                static_cast<int64_t>(hidden),
                &q, &impl);
            if (result) {
                result->xmx_gemm_calls += 1;
                if (rc != 0 && result->xmx_rc == 0) result->xmx_rc = rc;
                if (impl) result->gemm_impl = impl;
                if (prof) result->prof_gemm_ms += p66_now_ms() - tg0;
            }
            if (p68v) {
                const double gms = p66_now_ms() - tg0;
                int64_t hh = 0, mm = 0, ee = 0; xpu_i8_gemm_stats(&hh, &mm, &ee);
                std::printf("[P68PROF] mlp gemm call tile=%lld kind=fc2 M=%lld K=%d N=%d call_ms=%.3f "
                            "cache_hit=%lld cache_miss=%lld rc=%d impl='%s'\n",
                            (long long)(r0 / rt), (long long)rows, (int)ffn, (int)hidden,
                            gms, (long long)(hh - p68_g_hits0), (long long)(mm - p68_g_misses0),
                            rc, impl ? impl : "?");
                p68_g_hits0 = hh; p68_g_misses0 = mm; (void)ee;
            }
            if (rc != 0) {
                sycl::free(d_qi8, q); sycl::free(d_qscale, q);
                if (d_fc1) sycl::free(d_fc1, q);
                if (d_fc1_f32) sycl::free(d_fc1_f32, q);
                sycl::free(d_sq8, q); sycl::free(d_sq_scale, q);
                if (d_sw_temp) sycl::free(d_sw_temp, q);
                if (result) result->err = "mlp: xpu_i8_gemm_bf16 fc2 failed rc=" + std::to_string(rc);
                return false;
            }
        } else {
            launch_fused_gemm_scalar_tiled(
                q, d_sq8 + static_cast<size_t>(r0) * ffn, d_sq_scale + r0,
                w.wfc2.weight, w.wfc2.scale,
                delta_out + static_cast<size_t>(r0) * hidden,
                static_cast<int32_t>(rows), ffn, hidden);
            ++launches;
        }
        ++launches;
    }
    const double p68_ww0 = p66_now_ms();
    q.wait();
    p68_wait_ms += p66_now_ms() - p68_ww0;
    const double p68_a1 = p66_now_ms();
    sycl::free(d_qi8, q);
    sycl::free(d_qscale, q);
    if (d_fc1) sycl::free(d_fc1, q);
    if (d_fc1_f32) sycl::free(d_fc1_f32, q);
    sycl::free(d_sq8, q);
    sycl::free(d_sq_scale, q);
    if (d_sw_temp) sycl::free(d_sw_temp, q);
    p68_alloc_ms += p66_now_ms() - p68_a1;
    if (p68v) {
        const double p68_wall = p66_now_ms() - p68_t_entry;
        const double p68_acc = (result ? result->prof_prologue_ms + result->prof_gemm_ms +
                                         result->prof_epilogue_ms : 0.0);
        std::printf("[P68PROF] mlp wrapper_ms=%.3f stages_ms=%.3f prologue=%.3f gemm=%.3f "
                    "epilogue=%.3f alloc_free=%.3f final_wait=%.3f other=%.3f%s\n", p68_wall, p68_acc,
                    result ? result->prof_prologue_ms : 0.0, result ? result->prof_gemm_ms : 0.0,
                    result ? result->prof_epilogue_ms : 0.0, p68_alloc_ms, p68_wait_ms,
                    p68_wall - p68_acc - p68_alloc_ms - p68_wait_ms,
                    prof ? "" : " (P66_PROFILE off: residual includes unmeasured stages)");
    }

    if (result) {
        result->ok = true;
        result->kernel_launches = launches;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_final_layer(
    queue& q, const float* x_chunk_f32,
    const float* final_mod_w, const float* final_mod_b,
    const float* proj_w, const float* proj_b,
    float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim,
    const DitPerfOptConfig& /*cfg*/, FusedFinalResult* result) {
    if (!x_chunk_f32 || !out_f32) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    if (R < 1 || hidden < 1 || out_dim < 1) {
        if (result) { result->ok = false; result->err = "invalid dims"; }
        return false;
    }
    // REVIEW3 / Phase 58: launch detail_kernels::launch_fused_final_tile
    // (modulate + linear in one kernel). WI = R * out_dim.
    int64_t wi = static_cast<int64_t>(R) * out_dim;
    if (wi > kMaxWorkItemsPerLaunch) {
        if (result) { result->ok = false; result->err = "final: WI=" + std::to_string(wi) + " exceeds 98,304 cap; reduce chunk_rows"; return false; }
    }
    detail_kernels::launch_fused_final_tile(
        q, x_chunk_f32,
        final_mod_w, final_mod_b, proj_w, proj_b,
        out_f32, R, hidden, out_dim).wait();

    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_final_modulate_linear(
    queue& q, const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w, const float* raw_adaln,
    const int32_t* final_mod_row,
    float* mod_out,
    int32_t rows, int32_t hidden, float /*eps*/,
    const DitPerfOptConfig& /*cfg*/, FusedFinalModulateResult* result) {
    if (!x || !norm_w || !raw_adaln || !final_mod_row || !mod_out) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    if (rows < 1 || hidden < 1) {
        if (result) { result->ok = false; result->err = "invalid dims"; }
        return false;
    }
    // REVIEW3 / Phase 58: launch detail_kernels::launch_fused_final_modulate_linear
    // (parallel RMSNorm+AdaLN per row). WI = rows * 256.
    int64_t wi = static_cast<int64_t>(rows) * 256;
    if (wi > kMaxWorkItemsPerLaunch) {
        if (result) { result->ok = false; result->err = "final_modulate: WI=" + std::to_string(wi) + " exceeds 98,304 cap; reduce rows"; return false; }
    }
    detail_kernels::launch_fused_final_modulate_linear(
        q, x, norm_w, raw_adaln, final_mod_row,
        mod_out, rows, hidden, kRmsEps).wait();

    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_final_gather_linear(
    queue& q, const float* mod_buf, const int32_t* dlist,
    int32_t base, int32_t n, int32_t hidden, const float* wt,
    const float* bt, float* out, int32_t /*n*/, int32_t OUT,
    const DitPerfOptConfig& /*cfg*/, FusedFinalResult* result) {
    if (!out) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    // REVIEW3 / Phase 58: launch detail_kernels::launch_fused_final_gather_linear
    // (gather + linear). WI = n * OUT.
    if (!mod_buf || !dlist || !wt || n < 0 || OUT < 1) {
        if (result) { result->ok = false; result->err = "null pointer / invalid dims"; }
        return false;
    }
    int64_t wi = static_cast<int64_t>(n) * OUT;
    if (wi > kMaxWorkItemsPerLaunch) {
        if (result) { result->ok = false; result->err = "final_gather: WI=" + std::to_string(wi) + " exceeds 98,304 cap; reduce n"; return false; }
    }
    detail_kernels::launch_fused_final_gather_linear(
        q, mod_buf, dlist, base, n, hidden, wt, bt, out, OUT).wait();

    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

// ===========================================================================
// SYCL device kernel bodies (fill-in / refine on B70). Not compiled here.
//
// These are REAL SYCL device kernel bodies (device pointers accessed inside
// the kernel, parallel_for + local_accessor for SLM), NOT the host reference
// run over device USM (which would page-fault on B70). They are
// prototype-level: parallel work-group + SLM reduction for the hidden/ffn
// dot-product dimension, one work-group per output row (or per output element
// for small GEMM tiles). The B70 fill-in should replace GEMM with XMX/
// oneDNN joint_matrix and tune tiling/SLM. Every launch is bounded by the
// wrapper's work-item cap (<= 98,304 WI) and SLM <= kMaxSlmBytes.
//
// Label: "not compiled here".
// ===========================================================================


namespace detail_kernels {
namespace {



// ---------------------------------------------------------------------------
// Work-group sum reduction in SLM. Returns the sum in lane 0 of every WG;
// other lanes get 0. Caller broadcasts if needed.
// slm must point to at least local_range elements of scratch.
// ---------------------------------------------------------------------------
// PHASE77: radix-4 Kronecker H4^d ConvRot over SLM gbuf[0,gn) with every lane
// handling assigned quads per stage (stride 1,4,16,..., work-group barrier
// between stages).  Same transform as p10 validated dense ESIMD radix4_stage
// (a+b+c-d, a+b-c+d, a-b+c+d, -a+b+c+d) and same stride order as the lane-0
// serial loop; a non-power-of-2 gn stops at the same stride < gn bound.
// gbuf must hold gn floats; barriers included.  (PHASE71 version was the
// radix-2 butterfly; Phase 76 parity gate showed it is NOT equivalent to the
// model's ConvRot -> every WG-parallel ConvRot now uses this radix-4 helper.)
static inline void p71_butterfly_wg(nd_item<1> item, float* gbuf, int32_t gn,
                                    size_t lid, size_t wg_size) {
    auto wg = item.get_group();
    for (int32_t stride = 1; stride < gn; stride *= 4) {
        // flattened quad index: quad q belongs to block b = (q*4*stride),
        // member m = (q % stride).  Stage stride has (gn/(4*stride))*stride quads.
        const int32_t nquads = (gn / (4 * stride)) * stride;
        for (int32_t q = static_cast<int32_t>(lid); q < nquads; q += static_cast<int32_t>(wg_size)) {
            const int32_t b = (q / stride) * (4 * stride);
            const int32_t m = q - (b / (4 * stride)) * stride;
            const int32_t i0 = b + m;
            const float a = gbuf[i0 + 0 * stride];
            const float bb = gbuf[i0 + 1 * stride];
            const float c = gbuf[i0 + 2 * stride];
            const float d = gbuf[i0 + 3 * stride];
            gbuf[i0 + 0 * stride] = a + bb + c - d;
            gbuf[i0 + 1 * stride] = a + bb - c + d;
            gbuf[i0 + 2 * stride] = a - bb + c + d;
            gbuf[i0 + 3 * stride] = -a + bb + c + d;
        }
        sycl::group_barrier(wg, sycl::memory_scope::work_group);
    }
}

// PHASE71: WG max-reduce of a partial max held per lane, using reduce[wg_size]
// (caller-provided SLM scratch, wg_size == work-group local range, power of 2).
// Returns the row max in lane 0 (all lanes also read reduce[0] after the
// final barrier; caller broadcasts with reduce[0] as the p70 kernels do).
static inline float p71_rowmax_reduce(nd_item<1> item, float* reduce, float partial,
                                      size_t lid, size_t wg_size) {
    auto wg = item.get_group();
    reduce[lid] = partial;
    sycl::group_barrier(wg, sycl::memory_scope::work_group);
    for (size_t stride = wg_size / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            float o = reduce[lid + stride];
            if (o > reduce[lid]) reduce[lid] = o;
        }
        sycl::group_barrier(wg, sycl::memory_scope::work_group);
    }
    return reduce[0];
}

template <typename T>
static inline T wg_sum_reduce(nd_item<1> item, T* s, T val) {
    auto g = item.get_group();
    const size_t lid = g.get_local_id()[0];
    const size_t lsz = g.get_local_range()[0];
    s[lid] = val;
    sycl::group_barrier(g, sycl::memory_scope::work_group);
    for (size_t stride = lsz / 2; stride > 0; stride >>= 1) {
        if (lid < stride) s[lid] += s[lid + stride];
        sycl::group_barrier(g, sycl::memory_scope::work_group);
    }
    return (lid == 0) ? s[0] : static_cast<T>(0);
}

// ---------------------------------------------------------------------------
// 1) Fused prologue tile: RMSNorm(norm_w) + per-row AdaLN(shift_table/
//    scale_table, NO gate - gate belongs to the attention output residual) +
//    ConvRot(group) -> rowwise int8 quant.
//
//    Parallelization: one work-group per row, WG_SIZE=256 work-items
//    parallelizing over K. RMSNorm sum-of-squares uses WG SLM reduce.
//    ConvRot butterfly runs in SLM per group (lane 0 does log2 stages).
//    Quant is per-WI over its K chunk after row_max is final.
//
//    Row data lives in SLM rowbuf[K] so convrot+quant see final values.
//
//    WI = R * 256 (wrapper enforces <= 98,304 => R <= 384 per launch).
//    SLM per WG: reduce[256] + rowbuf[K] + groupbuf[g] f32.
//      K=5376,g=256 => (256+5376+256)*4 = 23,552 bytes per WG <= 131,072.
//    Total SLM request = R * per_WG (bounded by WI cap => R <= 384 rows).
//
//    REVIEW3 FIX (C5): per-row AdaLN via mod_row[row_offset + r]; mod_row < 0
//    -> quantized zeros. shift_table/scale_table are [M,K] per unique-t.
// ---------------------------------------------------------------------------
sycl::event launch_fused_prologue_tile(
    queue& q, const __hip_bfloat16* x, int8_t* qi8, float* qscale,
    const __hip_bfloat16* norm_w, const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table, const int32_t* mod_row,
    int32_t row_offset, const __hip_bfloat16* /*gate*/,
    int32_t R, int32_t K, int32_t group_size, float eps) {
    using T = __hip_bfloat16;
    const int32_t g = (group_size > 0) ? group_size : K;
    const size_t wg_size = 256;
    // SLM layout per WG: reduce[wg_size] + rowbuf[K] + groupbuf[g] (all f32)
    const size_t slm_per_wg = wg_size + static_cast<size_t>(K) + static_cast<size_t>(g);
    const bool p71_par_arg = p71_opt_par();  // host-side flag (captured by value)
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(R) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(R) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,R)
                if (wid >= static_cast<size_t>(R)) return;
                const T* xr = x + static_cast<size_t>(wid) * K;
                float* base = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                float* reduce = base;                       // [wg_size]
                float* rowbuf = reduce + wg_size;            // [K]
                float* gbuf = rowbuf + static_cast<size_t>(K);  // [g]

                // ---- pass 1: RMSNorm sum-of-squares, parallel over K ----
                double sq_partial = 0.0;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    float v = static_cast<float>(xr[c]);
                    sq_partial += static_cast<double>(v) * v;
                }
                float sq_total = wg_sum_reduce(item, reduce, static_cast<float>(sq_partial));
                float inv_std = 0.0f;
                if (lid == 0) {
                    inv_std = static_cast<float>(1.0 / std::sqrt(static_cast<double>(sq_total) / K + eps));
                    reduce[0] = inv_std;  // broadcast via SLM
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                inv_std = reduce[0];

                // ---- pass 2: normalize + per-row AdaLN mod -> rowbuf SLM ----
                const int32_t mr = mod_row[row_offset + static_cast<int32_t>(wid)];
                const bool use_zero_row = (mr < 0);
                const size_t tab = use_zero_row ? 0 : static_cast<size_t>(mr) * static_cast<size_t>(K);
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    float v = static_cast<float>(xr[c]);
                    float rb;
                    if (use_zero_row) {
                        rb = 0.0f;
                    } else {
                        float nrm = (v * inv_std) * static_cast<float>(norm_w[c]);
                        float s = static_cast<float>(scale_table[tab + c]);
                        float sh = static_cast<float>(shift_table[tab + c]);
                        rb = nrm * (1.0f + s) + sh;
                    }
                    rowbuf[c] = rb;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);

                // ---- pass 3: ConvRot per group on rowbuf (in SLM) ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                const bool p71_par = p71_par_arg;
                for (int32_t g0 = 0; g0 < K; g0 += g) {
                    int32_t gn = std::min(g, K - g0);
                    // each WI loads its chunk into gbuf
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = rowbuf[g0 + j];
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    // PHASE71 (P71_OPT_PAR=1): WG-parallel butterfly; else p70 lane0.
                    if (p71_par) {
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            rowbuf[g0 + j] = gbuf[j] * inv_sqrt_g;
                        sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) rowbuf[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }

                // ---- pass 4: rowwise max |rowbuf| ----
                float row_max = 0.0f;
                if (p71_par) {
                    // PHASE71: WG tree reduce (partial max per lane over its chunk)
                    float partial = 0.0f;
                    for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                        float m = std::fabs(rowbuf[c]);
                        if (m > partial) partial = m;
                    }
                    row_max = p71_rowmax_reduce(item, reduce, partial, lid, wg_size);
                } else if (lid == 0) {
                    float mmax = 0.0f;
                    for (int32_t c = 0; c < K; ++c) {
                        float m = std::fabs(rowbuf[c]);
                        if (m > mmax) mmax = m;
                    }
                    reduce[0] = mmax;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                if (!p71_par) row_max = reduce[0];

                // ---- pass 5: rowwise int8 quant (round-half-EVEN) -> qi8 ----
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                qscale[static_cast<size_t>(wid)] = sc;
                int8_t* qr = qi8 + static_cast<size_t>(wid) * K;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(rowbuf[c] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    qr[c] = static_cast<int8_t>(qv);
                }
            });
    });
}


// ---------------------------------------------------------------------------
// 2) Fused qkv GEMM tile: int8 act [R,hidden] x int8 w [qkv_combined,hidden]
//    -> bf16 out [R, qkv_combined], int64 accumulator, per-row/col scale.
//
//    Parallelization: one work-group per output element [r,n], WG of 64
//    work-items parallel-reduces over hidden via sub_group. Each WI handles
//    ceil(hidden/64) elements of the dot product, then sub_group reduce.
//
//    WI = R * qkv_combined (caller caps R so WI <= 98,304).
//    For default dims (qkv_combined=21504), R <= 4 fits the cap.
//    SLM: none (sub_group reduce uses registers/hardware).
// ---------------------------------------------------------------------------
sycl::event launch_fused_qkv_gemm_tile(
    queue& q, const int8_t* qi8, const float* qscale,
    const int8_t* w_i8, const float* w_scale,
    __hip_bfloat16* qkv_out, int32_t R, int32_t hidden, int32_t qkv_combined) {
    const int64_t total = static_cast<int64_t>(R) * qkv_combined;
    const size_t wg_size = 64;
    const size_t rounded = (static_cast<size_t>(total) + wg_size - 1) / wg_size * wg_size;
    return q.submit([&](handler& h) {
        h.parallel_for(
            nd_range<1>(range<1>(rounded), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto sg = item.get_sub_group();
                const size_t gid = item.get_global_id()[0];
                const size_t sg_id = sg.get_local_id()[0];
                const size_t sg_sz = sg.get_local_range()[0];
                if (gid >= static_cast<size_t>(total)) return;
                const int32_t r = (int32_t)(gid / qkv_combined);
                const int32_t n = (int32_t)(gid % qkv_combined);
                float as = qscale ? qscale[r] : 1.0f;
                float bs = w_scale ? w_scale[n] : 1.0f;
                int64_t acc = 0;
                const int8_t* ar = qi8 + static_cast<size_t>(r) * hidden;
                const int8_t* wr = w_i8 + static_cast<size_t>(n) * hidden;
                // sub_group strided reduction over hidden
                for (int32_t k = static_cast<int32_t>(sg_id); k < hidden; k += static_cast<int32_t>(sg_sz)) {
                    acc += static_cast<int64_t>(ar[k]) * static_cast<int64_t>(wr[k]);
                }
                acc = p66_sg_reduce_i64(sg, acc);
                if (sg_id == 0) {
                    qkv_out[static_cast<size_t>(r) * qkv_combined + n] =
                        (__hip_bfloat16)(static_cast<float>(acc) * as * bs);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 3) QK RMSNorm + RoPE + gather tile: per-head QK RMSNorm (qn/kn) + split-half
//    RoPE (dims d, d+half within each head; dims >= rot unchanged) + gather Q/K
//    to f16, V pre-scaled by vscale. One work-item per (row, head).
//    WI = R * heads (R=1 -> 56 WIs).  SLM: none.
//
//    REVIEW3 FIX (C1): qrow is ALREADY head-offset (+ h*D), so vrow must be
//    indexed [d] — the delivered [h*D+d] double-counted the head offset.
//    P60-F3: the rotation window is kRotDim=96, not D=128.  dims in
//    [kRotDim/2, kRotDim) are the second half of the rotation pair and are
//    written by the d<half_rot branch; dims >= kRotDim are unchanged; dims in
//    (half_rot, kRotDim) must NOT be written by the "unchanged" branch (the
//    host ref's `else if (d >= kRotDim)` writes only d>=96, so the
//    [48, 96) dims are covered by the pairing of d<half_rot).
// ---------------------------------------------------------------------------
sycl::event launch_qk_rmsnorm_rope_gather_tile(
    queue& q, const __hip_bfloat16* qkv, const float* cosf, const float* sinf,
    const __hip_bfloat16* qn, const __hip_bfloat16* kn,
    __hip_half* q_out, __hip_half* k_out, __hip_half* v_out, float vscale,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset, int32_t inner) {
    using T = __hip_bfloat16;
    const int32_t H = kHeads;
    const int32_t D = kHeadDim;
    const int32_t qkv_combined = 3 * inner;
    const int32_t half_rot = kRotDim / 2;
    const int64_t total = static_cast<int64_t>(R) * H;
    if (p71_opt_par()) {
        // PHASE71 (P71_OPT_PAR=1): one WG per (row, head) of 32 WIs (one
        // B70 sub-group); lanes parallelize over the D=128 dims (4 dims/lane);
        // WG tree reduce for qsq/ksq.  SLM per WG: reduce_q[32]+reduce_k[32]
        // = 256 B.  WI per row = H*32 = 1,792 (rt_rope = 98304/1792 = 54, so
        // the KV rt stays prologue-bound at 32; identical tile plan to p70).
        // NOTE: bot-2 used wg_size=256 (= 98,304/(H*256) = 6 rows -> 11 KV
        // tiles); 32 keeps KV rt=32 and is still fully lane-parallel.
        const size_t wg_size = 32;
        // SLM is per work-group: reduce_q[32]+reduce_k[32] = 64 floats = 256 B
        // per WG (NOT total*per-wg: local_accessor range = per-WG SLM, so a
        // total*per-wg range would blow the 131,072 B per-WG cap for R>1).
        return q.submit([&](handler& h) {
            local_accessor<float, 1> slm(range<1>(2 * wg_size), h);
            h.parallel_for(
                nd_range<1>(range<1>(static_cast<size_t>(total) * wg_size), range<1>(wg_size)),
                [=](nd_item<1> item) {
                    auto wg = item.get_group();
                    const size_t lid = wg.get_local_id()[0];
                    const size_t wid = wg.get_group_id()[0];  // (row,head) index [0,R*H)
                    if (wid >= static_cast<size_t>(total)) return;
                    const int32_t r = static_cast<int32_t>(wid / H);
                    const int32_t hh = static_cast<int32_t>(wid % H);
                    const T* qrow = qkv + static_cast<size_t>(r) * qkv_combined +
                                    static_cast<size_t>(hh) * D;
                    const T* krow = qrow + inner;
                    const T* vrow = qrow + 2 * inner;
                    const size_t orow = static_cast<size_t>(row_offset) + r;
                    float* reduce_q = slm.get_multi_ptr<sycl::access::decorated::no>().get();
                    float* reduce_k = reduce_q + wg_size;
                    // ---- parallel rmsnorm sum-of-squares over D ----
                    double qsq = 0.0, ksq = 0.0;
                    for (int32_t d = static_cast<int32_t>(lid); d < D; d += static_cast<int32_t>(wg_size)) {
                        qsq += static_cast<double>(qrow[d]) * qrow[d];
                        ksq += static_cast<double>(krow[d]) * krow[d];
                    }
                    // WG tree sum reduce (qsq in reduce_q; ksq in reduce_k)
                    reduce_q[lid] = static_cast<float>(qsq);
                    reduce_k[lid] = static_cast<float>(ksq);
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    for (size_t stride = wg_size / 2; stride > 0; stride >>= 1) {
                        if (lid < stride) {
                            reduce_q[lid] += reduce_q[lid + stride];
                            reduce_k[lid] += reduce_k[lid + stride];
                        }
                        sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    }
                    const double qsum = static_cast<double>(reduce_q[0]);
                    const double ksum = static_cast<double>(reduce_k[0]);
                    const float q_inv = static_cast<float>(
                        1.0 / std::sqrt(qsum / static_cast<double>(D) + kRmsEps));
                    const float k_inv = static_cast<float>(
                        1.0 / std::sqrt(ksum / static_cast<double>(D) + kRmsEps));
                    // ---- lanes over dims: rmsnorm + rope + gather ----
                    // PHASE79: every bf16 intermediate is the dense phase-13d
                    // RNE cast (bf16_round); the arithmetic itself is shared
                    // with the host ref via p10_dense_rope_out_f32.
                    for (int32_t d = static_cast<int32_t>(lid); d < D; d += static_cast<int32_t>(wg_size)) {
                        const float qv0 = bf16_round(static_cast<float>(qrow[d]) * q_inv * static_cast<float>(qn[d]));
                        const float kv0 = bf16_round(static_cast<float>(krow[d]) * k_inv * static_cast<float>(kn[d]));
                        if (d < half_rot) {
                            const float c = bf16_round(cosf ? cosf[static_cast<size_t>(r) * half_rot + d] : 1.0f);
                            const float sn = bf16_round(sinf ? sinf[static_cast<size_t>(r) * half_rot + d] : 0.0f);
                            const float q1 = bf16_round(static_cast<float>(qrow[d + half_rot]) * q_inv *
                                                        static_cast<float>(qn[d + half_rot]));
                            const float k1 = bf16_round(static_cast<float>(krow[d + half_rot]) * k_inv *
                                                        static_cast<float>(kn[d + half_rot]));
                            float qo, ko, qo2, ko2;
                            p10_dense_rope_out_f32(qv0, kv0, q1, k1, qo, ko, qo2, ko2, c, sn);
                            q_out[static_cast<size_t>(r) * inner + hh * D + d] = bf16_to_f16(qo);
                            k_out[orow * inner + hh * D + d] = bf16_to_f16(ko);
                            q_out[static_cast<size_t>(r) * inner + hh * D + d + half_rot] = bf16_to_f16(qo2);
                            k_out[orow * inner + hh * D + d + half_rot] = bf16_to_f16(ko2);
                        } else if (d >= kRotDim) {
                            q_out[static_cast<size_t>(r) * inner + hh * D + d] = bf16_to_f16(qv0);
                            k_out[orow * inner + hh * D + d] = bf16_to_f16(kv0);
                        }
                        v_out[orow * inner + hh * D + d] = bf16_to_f16(bf16_round(static_cast<float>(vrow[d]) * vscale));
                    }
                });
        });
    }
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t r = static_cast<int32_t>(t / H);
            const int32_t h = static_cast<int32_t>(t % H);
            const T* qrow = qkv + static_cast<size_t>(r) * qkv_combined +
                            static_cast<size_t>(h) * D;
            const T* krow = qrow + inner;
            const T* vrow = qrow + 2 * inner;
            const size_t orow = static_cast<size_t>(row_offset) + r;
            double qsq = 0.0, ksq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                qsq += static_cast<double>(qrow[d]) * qrow[d];
                ksq += static_cast<double>(krow[d]) * krow[d];
            }
            const float q_inv = static_cast<float>(
                1.0 / std::sqrt(qsq / static_cast<double>(D) + kRmsEps));
            const float k_inv = static_cast<float>(
                1.0 / std::sqrt(ksq / static_cast<double>(D) + kRmsEps));
            for (int32_t d = 0; d < D; ++d) {
                // PHASE79: dense p13d RNE bf16-intermediate arithmetic
                // (bf16_round) + bf16-rounded V pre-scale.
                const float qv = bf16_round(static_cast<float>(qrow[d]) * q_inv * static_cast<float>(qn[d]));
                const float kv = bf16_round(static_cast<float>(krow[d]) * k_inv * static_cast<float>(kn[d]));
                if (d < half_rot) {
                    const float c = bf16_round(cosf ? cosf[static_cast<size_t>(r) * half_rot + d] : 1.0f);
                    const float sn = bf16_round(sinf ? sinf[static_cast<size_t>(r) * half_rot + d] : 0.0f);
                    const float q1 = bf16_round(static_cast<float>(qrow[d + half_rot]) * q_inv *
                                                static_cast<float>(qn[d + half_rot]));
                    const float k1 = bf16_round(static_cast<float>(krow[d + half_rot]) * k_inv *
                                                static_cast<float>(kn[d + half_rot]));
                    float qo, ko, qo2, ko2;
                    p10_dense_rope_out_f32(qv, kv, q1, k1, qo, ko, qo2, ko2, c, sn);
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = bf16_to_f16(qo);
                    k_out[orow * inner + h * D + d] = bf16_to_f16(ko);
                    q_out[static_cast<size_t>(r) * inner + h * D + d + half_rot] = bf16_to_f16(qo2);
                    k_out[orow * inner + h * D + d + half_rot] = bf16_to_f16(ko2);
                } else if (d >= kRotDim) {
                    // dims outside the rotation window: unchanged
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = bf16_to_f16(qv);
                    k_out[orow * inner + h * D + d] = bf16_to_f16(kv);
                }
                v_out[orow * inner + h * D + d] = bf16_to_f16(bf16_round(static_cast<float>(vrow[d]) * vscale));  // FIX C1: vrow[d]
            }
        });
    });
}

// ---------------------------------------------------------------------------
// 4) Fused MLP SwiGLU tile: gate/up GEMM + SwiGLU + ConvRot + quant ->
//    down_proj GEMM -> PURE delta (caller applies gated residual).
//
//    Parallelization: one work-group per row, WG_SIZE=256 work-items
//    parallelizing over ffn (gate/up) and hidden (down).
//    Gate/up: each WI handles ceil(ffn/256) output elements, each reducing
//             over hidden serially (~21 MACs/element at hidden=5376).
//    ConvRot: parallel load into SLM, lane-0 butterfly, scatter back.
//    Quant: each WI quantizes its ffn chunk.
//    Down: each WI handles ceil(hidden/256) output elements, each reducing
//          over ffn serially (~56 MACs/element at ffn=14336).
//
//    WI = R * 256 (wrapper enforces <= 98,304 => R <= 384 per launch).
//    SLM per WG: swbuf[ffn] f32 + swq8[ffn] int8 + groupbuf[g] f32
//      ffn=14336,g=256 => (14336+14336+256)*4 = 115,712 bytes <= 131,072. OK.
//
//    REVIEW3 FIX (C4): SwiGLU row materialized, rotated + quantized with the
//    validated rowwise scheme (scale=max/127, round-half-even, clamp +/-127),
//    then down GEMM from the int8 row -> pure delta.
// ---------------------------------------------------------------------------
sycl::event launch_fused_mlp_swiglu_tile(
    queue& q, const int8_t* act_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up,   const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* /*x_residual*/, __hip_bfloat16* out,
    int32_t R, int32_t hidden, int32_t ffn, int32_t group_size) {
    const int32_t g = (group_size > 0) ? group_size : ffn;
    const size_t wg_size = 256;
    // SLM per WG: swbuf[ffn] f32 + swq8[ffn] int8 + groupbuf[g] f32
    const size_t slm_per_wg = static_cast<size_t>(ffn) * 2 + static_cast<size_t>(g);
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(R) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(R) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,R)
                if (wid >= static_cast<size_t>(R)) return;
                const int8_t* ar = act_i8 + static_cast<size_t>(wid) * hidden;
                const float as = act_scale ? act_scale[wid] : 1.0f;
                float* base = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                float* sw = base;                              // [ffn] f32
                int8_t* sq = reinterpret_cast<int8_t*>(sw + static_cast<size_t>(ffn));  // [ffn] i8
                float* gbuf = reinterpret_cast<float*>(sq + static_cast<size_t>(ffn));  // [g] f32

                // ---- 1) gate/up GEMM + SwiGLU -> sw[ffn] ----
                // Each WI handles ceil(ffn/wg_size) output elements.
                const int32_t ffn_per_wi = (ffn + static_cast<int32_t>(wg_size) - 1) / static_cast<int32_t>(wg_size);
                const int32_t ffn_start = static_cast<int32_t>(lid) * ffn_per_wi;
                const int32_t ffn_end = std::min(ffn_start + ffn_per_wi, ffn);
                for (int32_t k = ffn_start; k < ffn_end; ++k) {
                    const int8_t* wg_ = w_gate + static_cast<size_t>(k) * hidden;
                    const int8_t* wu = w_up   + static_cast<size_t>(k) * hidden;
                    int64_t gacc = 0, uacc = 0;
                    for (int32_t j = 0; j < hidden; ++j) {
                        gacc += static_cast<int64_t>(ar[j]) * static_cast<int64_t>(wg_[j]);
                        uacc += static_cast<int64_t>(ar[j]) * static_cast<int64_t>(wu[j]);
                    }
                    float gv = static_cast<float>(gacc) * as *
                               (w_gate_scale ? w_gate_scale[k] : 1.0f);
                    float uv = static_cast<float>(uacc) * as *
                               (w_up_scale ? w_up_scale[k] : 1.0f);
                    sw[k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);

                // ---- 2) ConvRot per group on sw (in SLM) ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                for (int32_t g0 = 0; g0 < ffn; g0 += g) {
                    int32_t gn = std::min(g, ffn - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = sw[g0 + j];
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) sw[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }

                // ---- 3) rowwise max |sw| (lane 0 serial scan) ----
                if (lid == 0) {
                    float mmax = 0.0f;
                    for (int32_t k = 0; k < ffn; ++k) {
                        float m = std::fabs(sw[k]);
                        if (m > mmax) mmax = m;
                    }
                    base[0] = mmax;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                float row_max = base[0];

                // ---- 4) rowwise int8 quant -> sq[ffn] ----
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(sw[k] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    sq[k] = static_cast<int8_t>(qv);
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);

                // ---- 5) down GEMM from sq[ffn] -> out[hidden] (PURE delta) ----
                // Each WI handles ceil(hidden/wg_size) output elements.
                const int32_t hidden_per_wi = (hidden + static_cast<int32_t>(wg_size) - 1) / static_cast<int32_t>(wg_size);
                const int32_t h_start = static_cast<int32_t>(lid) * hidden_per_wi;
                const int32_t h_end = std::min(h_start + hidden_per_wi, hidden);
                __hip_bfloat16* orow = out + static_cast<size_t>(wid) * hidden;
                for (int32_t c = h_start; c < h_end; ++c) {
                    const int8_t* wr = w_down + static_cast<size_t>(c) * ffn;
                    int64_t acc = 0;
                    for (int32_t k = 0; k < ffn; ++k)
                        acc += static_cast<int64_t>(sq[k]) * static_cast<int64_t>(wr[k]);
                    orow[c] = (__hip_bfloat16)(static_cast<float>(acc) * sc *
                                               (w_down_scale ? w_down_scale[c] : 1.0f));
                }
            });
    });
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 4b) Fused MLP epilogue tile: SwiGLU + ConvRot + rowwise int8 quant.
//    Input:  fc1_out [rows, 2*ffn] bf16 or f32 (PHASE67 f32 variant; gate=[0,ffn), up=[ffn,2*ffn))
//    Output: sq8   [rows, ffn]   int8   (quantized SwiGLU+ConvRot)
//            sq_scale [rows]     f32    (rowwise quant scale)
//    Called after fc1 GEMM (oneDNN/XMX) and before fc2 GEMM.
//    Parallelization: 1 WG per row, WG_SIZE=256 parallelizing over ffn.
//    WI = rows * 256 (enforced <= 98,304 => rows <= 384 per launch).
//    SLM per WG: swbuf[ffn] f32 + sqbuf[ffn] f32 + groupbuf[g] f32
//      ffn=14336,g=256 => (14336+14336+256)*4 = 115,712 bytes <= 131,072. OK.
// ---------------------------------------------------------------------------
namespace {
// PHASE67: the epilogue body is shared by the bf16-input (p66) and f32-input
// (xpu_i8_gemm_f32) variants; TIn = __hip_bfloat16 or float, read as float
// (static_cast<float>) exactly like the host reference.
template <typename TIn>
sycl::event launch_fused_mlp_epilogue_tile_impl(
    queue& q, const TIn* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    using T = TIn;
    const int32_t g = (group_size > 0) ? group_size : ffn;
    const size_t wg_size = 256;
    // SLM per WG: swbuf[ffn] f32 + sqbuf[ffn] f32 + groupbuf[g] f32
    const size_t slm_per_wg = static_cast<size_t>(ffn) * 2 + static_cast<size_t>(g);
    const bool p71_par_arg = p71_opt_par();  // host-side flag
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(rows) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(rows) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,rows)
                if (wid >= static_cast<size_t>(rows)) return;
                const T* fc1r = fc1_out + static_cast<size_t>(wid) * static_cast<size_t>(2 * ffn);
                float* base = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                float* sw = base;                              // [ffn] f32 (SwiGLU result)
                float* sq = sw + static_cast<size_t>(ffn);      // [ffn] f32 (after ConvRot)
                float* gbuf = sq + static_cast<size_t>(ffn);   // [g] f32 (ConvRot scratch)
                int8_t* sq8r = sq8_out + static_cast<size_t>(wid) * static_cast<size_t>(ffn);

                // ---- 1) SwiGLU: silu(gate[k]) * up[k] -> sw[k] ----
                // gate = fc1r[0:ffn], up = fc1r[ffn:2*ffn]
                const int32_t ffn_per_wi = (ffn + static_cast<int32_t>(wg_size) - 1) / static_cast<int32_t>(wg_size);
                const int32_t ffn_start = static_cast<int32_t>(lid) * ffn_per_wi;
                const int32_t ffn_end = std::min(ffn_start + ffn_per_wi, ffn);
                for (int32_t k = ffn_start; k < ffn_end; ++k) {
                    float gv = static_cast<float>(fc1r[k]);
                    float uv = static_cast<float>(fc1r[static_cast<size_t>(ffn) + k]);
                    sw[k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                // ---- 2) ConvRot per group on sw -> sq (in SLM) ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                const bool p71_par = p71_par_arg;
                for (int32_t g0 = 0; g0 < ffn; g0 += g) {
                    int32_t gn = std::min(g, ffn - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = sw[g0 + j];
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (p71_par) {
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            sq[g0 + j] = gbuf[j] * inv_sqrt_g;
                        sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) sq[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }
                // ---- 3) rowwise max |sq| ----
                float row_max = 0.0f;
                if (p71_par) {
                    float partial = 0.0f;
                    for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                        float m = std::fabs(sq[k]);
                        if (m > partial) partial = m;
                    }
                    row_max = p71_rowmax_reduce(item, base, partial, lid, wg_size);
                } else if (lid == 0) {
                    float mmax = 0.0f;
                    for (int32_t k = 0; k < ffn; ++k) {
                        float m = std::fabs(sq[k]);
                        if (m > mmax) mmax = m;
                    }
                    base[0] = mmax;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                if (!p71_par) row_max = base[0];
                // ---- 4) rowwise int8 quant -> sq8_out ----
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                sq_scale_out[static_cast<size_t>(wid)] = sc;
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(sq[k] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    sq8r[k] = static_cast<int8_t>(qv);
                }
            });
    });
}
}  // namespace (PHASE67 epilogue_impl)

// PHASE67: p66 entry point (bf16 fc1 input) — unchanged behaviour; named
// kernel instance for the bf16 TIn.
sycl::event launch_fused_mlp_epilogue_tile(
    queue& q, const __hip_bfloat16* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_impl<__hip_bfloat16>(
        q, fc1_out, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}

// PHASE67: f32 fc1 input variant (from xpu_i8_gemm_f32) — same epilogue
// arithmetic, now on the unrounded f32 fc1 values.
sycl::event launch_fused_mlp_epilogue_tile_f32in(
    queue& q, const float* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_impl<float>(
        q, fc1_out, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}

// ---------------------------------------------------------------------------
// PHASE68 (P68_OPT_TILE=1, default OFF):
//   (a) compact MLP epilogue (in-place ConvRot): SLM (ffn+g)*4 = 58,368 B/WG
//       (p67: (2*ffn+g)*4 = 115,712 B/WG) => R_t = 2 at default dims -> 2 rows
//       per tile (32 tiles / 64 GEMM calls / 32 epilogue launches instead of
//       64 / 128 / 64).  Same arithmetic and SLM layout as the p67 template,
//       except that the ConvRot output is written back into sw[] in place (the
//       group-wise butterfly only touches [g0, g0+gn)) and the quant pass reads
//       sw[] directly.  The rowwise max is stored in gbuf[0] (g >= 1; the
//       ConvRot scratch is dead at that point).
//   (b) compact prologue (KV + MLP): SLM (wg 256 + g 256)*4 = 2,048 B per WG
//       (p67: (wg + hidden + g)*4 = 23,552 B) => KV R_t = min(98304/256,
//       98304/56, 131072/2048) = 64 = whole R=64 KV (1 tile: 1 prologue +
//       1 qkv GEMM + 1 RoPE instead of 13 each); MLP prologue R_t = 2 only
//       (epilogue SLM dominates) so the prologue kernel itself stays small.
//       RMSNorm + AdaLN + ConvRot are recomputed group-by-group into gbuf[g]
//       (the row re-read from x bf16, so no hidden-sized SLM); the rowwise max
//       uses a relaxed atomic_ref<float>::fetch_max on a device slot.
//   Both paths are compile/link + ASan --no-gpu (host) validated in Phase 68
//   only; they are NOT enabled by default (P68_OPT_TILE unset = p67 behaviour).
// ---------------------------------------------------------------------------
namespace {
template <typename TIn>
sycl::event launch_fused_mlp_epilogue_tile_compact_impl(
    queue& q, const TIn* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    using T = TIn;
    const int32_t g = (group_size > 0) ? group_size : ffn;
    const size_t wg_size = 256;
    // SLM per WG: swbuf[ffn] f32 + groupbuf[g] f32  = (ffn+g)*4 = 58,368 B
    const size_t slm_per_wg = static_cast<size_t>(ffn) + static_cast<size_t>(g);
    const bool p71_par_arg = p71_opt_par();  // host-side flag
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(rows) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(rows) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,rows)
                if (wid >= static_cast<size_t>(rows)) return;
                const T* fc1r = fc1_out + static_cast<size_t>(wid) * static_cast<size_t>(2 * ffn);
                float* base = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                float* sw = base;                              // [ffn] f32 (SwiGLU)
                float* gbuf = sw + static_cast<size_t>(ffn);   // [g] f32 (ConvRot scratch)
                int8_t* sq8r = sq8_out + static_cast<size_t>(wid) * static_cast<size_t>(ffn);

                // ---- 1) SwiGLU: silu(gate[k]) * up[k] -> sw[k] ----
                const int32_t ffn_per_wi = (ffn + static_cast<int32_t>(wg_size) - 1) / static_cast<int32_t>(wg_size);
                const int32_t ffn_start = static_cast<int32_t>(lid) * ffn_per_wi;
                const int32_t ffn_end = std::min(ffn_start + ffn_per_wi, ffn);
                for (int32_t k = ffn_start; k < ffn_end; ++k) {
                    float gv = static_cast<float>(fc1r[k]);
                    float uv = static_cast<float>(fc1r[static_cast<size_t>(ffn) + k]);
                    sw[k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                // ---- 2) ConvRot per group on sw, IN PLACE ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                const bool p71_par = p71_par_arg;
                for (int32_t g0 = 0; g0 < ffn; g0 += g) {
                    int32_t gn = std::min(g, ffn - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = sw[g0 + j];
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (p71_par) {
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            sw[g0 + j] = gbuf[j] * inv_sqrt_g;
                        sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) sw[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }
                // ---- 3) rowwise max |sw| ----
                float row_max = 0.0f;
                if (p71_par) {
                    float partial = 0.0f;
                    for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                        float m = std::fabs(sw[k]);
                        if (m > partial) partial = m;
                    }
                    row_max = p71_rowmax_reduce(item, gbuf, partial, lid, wg_size);
                } else if (lid == 0) {
                    float mmax = 0.0f;
                    for (int32_t k = 0; k < ffn; ++k) {
                        float m = std::fabs(sw[k]);
                        if (m > mmax) mmax = m;
                    }
                    gbuf[0] = mmax;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                if (!p71_par) row_max = gbuf[0];
                // ---- 4) rowwise int8 quant from sw -> sq8_out ----
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                sq_scale_out[static_cast<size_t>(wid)] = sc;
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(sw[k] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    sq8r[k] = static_cast<int8_t>(qv);
                }
            });
    });
}
}  // namespace (PHASE68 epilogue compact)

// PHASE68 entry points (P68_OPT_TILE=1; default off).
sycl::event launch_fused_mlp_epilogue_tile_f32in_compact(
    queue& q, const float* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_compact_impl<float>(
        q, fc1_out, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}
sycl::event launch_fused_mlp_epilogue_tile_bf16in_compact(
    queue& q, const __hip_bfloat16* fc1_out,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_compact_impl<__hip_bfloat16>(
        q, fc1_out, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}

// ---------------------------------------------------------------------------
// PHASE68 compact prologue (P68_OPT_TILE=1; default off): SLM = (wg_size + g)
// floats per WG = 2,048 B at default dims (no hidden-sized rowbuf).  Arithmetic
// is the p67 prologue's: RMSNorm (double accum, wg reduction) + per-row AdaLN
// mod -> ConvRot per group (in gbuf[g]) -> rowwise max |convrot| -> int8 quant
// (nearbyint, clamp +-127).  The row values after AdaLN are recomputed from x
// (bf16) + norm_w + shift/scale per group pass instead of living in SLM.
// rowwise max: atomic_ref<float, relaxed, device, global>::fetch_max on a
// device slot (no fp atomic support macro needed for a plain max; the
// standard atomic_ref<float> is used as in the p68 trivial probe).
// ---------------------------------------------------------------------------
namespace {
static inline float p68_g_maxf(float a, float b) { return a > b ? a : b; }
}  // namespace
sycl::event launch_fused_prologue_tile_compact(
    queue& q, const __hip_bfloat16* x, int8_t* qi8, float* qscale,
    const __hip_bfloat16* norm_w, const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table, const int32_t* mod_row,
    int32_t row_offset, const __hip_bfloat16* /*gate*/,
    int32_t R, int32_t K, int32_t group_size, float eps) {
    using T = __hip_bfloat16;
    const int32_t g = (group_size > 0) ? group_size : K;
    const size_t wg_size = 256;
    // SLM per WG: reduce[wg_size] + gbuf[g] (f32) = (256 + g) * 4 = 2,048 B
    const size_t slm_per_wg = wg_size + static_cast<size_t>(g);
    const bool p71_par_arg = p71_opt_par();  // host-side flag (captured by value)
    // rowwise max slot(s): one float per row, caller-provided?  No: use a
    // local device scratch allocated per launch via malloc_device (tiny: R
    // floats) and freed after the submit; R*4 B = 256 B at R=64.
    // NOTE: malloc_device/free are host calls around the submit (event wait is
    // done by the wrapper after the kernel).
    float* d_rmax = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    if (!d_rmax) {
        // fall back to a no-op failure event (the wrapper treats a null slot as
        // no-op; allocations in the wrapper already succeeded so this is rare)
        return q.submit([&](handler&) {});
    }
    sycl::event ev = q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(R) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(R) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,R)
                if (wid >= static_cast<size_t>(R)) return;
                const T* xr = x + static_cast<size_t>(wid) * K;
                float* base = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                float* reduce = base;                          // [wg_size]
                float* gbuf = reduce + wg_size;                // [g]

                // ---- pass 1: RMSNorm sum-of-squares (double accum), wg reduce ----
                double sq_partial = 0.0;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    float v = static_cast<float>(xr[c]);
                    sq_partial += static_cast<double>(v) * v;
                }
                float sq_total = wg_sum_reduce(item, reduce, static_cast<float>(sq_partial));
                float inv_std = 0.0f;
                if (lid == 0) {
                    inv_std = static_cast<float>(1.0 / std::sqrt(static_cast<double>(sq_total) / K + eps));
                    reduce[0] = inv_std;
                    // init the rowwise max slot for this row (relaxed store)
                    auto am = atomic_ref<float, memory_order::relaxed,
                                          memory_scope::device,
                                          access::address_space::global_space>(d_rmax[wid]);
                    am.store(0.0f);
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                inv_std = reduce[0];

                const int32_t mr = mod_row[row_offset + static_cast<int32_t>(wid)];
                const bool use_zero_row = (mr < 0);
                const size_t tab = use_zero_row ? 0 : static_cast<size_t>(mr) * static_cast<size_t>(K);
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                // ---- pass 2+3: per group: AdaLN mod (recomputed from x) + ConvRot ----
                for (int32_t g0 = 0; g0 < K; g0 += g) {
                    int32_t gn = std::min(g, K - g0);
                    // each WI loads its chunk of modded values into gbuf
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        const int32_t c = g0 + j;
                        float rb;
                        if (use_zero_row) {
                            rb = 0.0f;
                        } else {
                            float v = static_cast<float>(xr[c]);
                            float nrm = (v * inv_std) * static_cast<float>(norm_w[c]);
                            float s = static_cast<float>(scale_table[tab + c]);
                            float sh = static_cast<float>(shift_table[tab + c]);
                            rb = nrm * (1.0f + s) + sh;
                        }
                        gbuf[j] = rb;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (p71_par_arg) {
                        // PHASE71: WG-parallel butterfly (in place) + normalize
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            gbuf[j] *= inv_sqrt_g;
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) gbuf[j] *= inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    // per-group max |convrot| -> global atomic max (relaxed)
                    float lmax = 0.0f;
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                        lmax = p68_g_maxf(lmax, std::fabs(gbuf[j]));
                    if (lmax > 0.0f) {
                        auto am = atomic_ref<float, memory_order::relaxed,
                                              memory_scope::device,
                                              access::address_space::global_space>(d_rmax[wid]);
                        am.fetch_max(lmax);
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                float row_max = 0.0f;
                {
                    auto am = atomic_ref<float, memory_order::relaxed,
                                          memory_scope::device,
                                          access::address_space::global_space>(d_rmax[wid]);
                    row_max = am.load();
                }
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                if (lid == 0) qscale[static_cast<size_t>(wid)] = sc;
                // ---- pass 4: re-run ConvRot group-by-group and quantize ----
                int8_t* qr = qi8 + static_cast<size_t>(wid) * K;
                for (int32_t g0 = 0; g0 < K; g0 += g) {
                    int32_t gn = std::min(g, K - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        const int32_t c = g0 + j;
                        float rb;
                        if (use_zero_row) {
                            rb = 0.0f;
                        } else {
                            float v = static_cast<float>(xr[c]);
                            float nrm = (v * inv_std) * static_cast<float>(norm_w[c]);
                            float s = static_cast<float>(scale_table[tab + c]);
                            float sh = static_cast<float>(shift_table[tab + c]);
                            rb = nrm * (1.0f + s) + sh;
                        }
                        gbuf[j] = rb;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (p71_par_arg) {
                        // PHASE71: WG-parallel butterfly (in place) + normalize
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            gbuf[j] *= inv_sqrt_g;
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) gbuf[j] *= inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        float qv = std::nearbyint(gbuf[j] / sc);
                        if (qv > 127.0f) qv = 127.0f;
                        if (qv < -127.0f) qv = -127.0f;
                        qr[g0 + j] = static_cast<int8_t>(qv);
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }
            });
    });
    // free the tiny max slot after the kernel completes (the wrapper waits on
    // the event via ev.wait() before returning, so this is safe).
    ev.wait();
    sycl::free(d_rmax, q);
    return ev;
}

// ---------------------------------------------------------------------------
// PHASE68c (P68_OPT_FAST=1, default OFF; reconcile bot-2 PHASE68-NOTES):
// "fast epilogue" — SwiGLU writes the row to caller-provided f32
// sw_temp[rows, ffn] (global USM; allocated by the wrapper), ConvRot uses only
// groupbuf[g] f32 SLM (~1 KB/WG at g=256), rowwise max/quant read sw_temp.
// Arithmetic is identical to the p68b compact epilogue / p67 epilogue (same
// silu*up, same butterfly order, same nearbyint/clamp/scale); the ONLY change
// is where the row lives (global sw_temp instead of ffn-sized SLM), so
// epilogue SLM/row = g*4 = 1,024 B => MLP R_t is limited by the prologue SLM
// only (with the compact prologue: R_t=64; with the p67 prologue: R_t=5).
// NOTE: bot-2's tarball version of this kernel has a lost q_out parameter
// in launch_qk_rmsnorm_rope_gather_tile (pre-p66 signature) — do NOT compile
// it directly; this is a clean port onto the p67-validated tree.
// ---------------------------------------------------------------------------
template <typename TIn>
sycl::event launch_fused_mlp_epilogue_tile_fast_impl(
    queue& q, const TIn* fc1_out, float* sw_temp,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    using T = TIn;
    const int32_t g = (group_size > 0) ? group_size : ffn;
    const size_t wg_size = 256;
    // SLM per WG: groupbuf[g] f32 only (ConvRot butterfly scratch) = g*4
    const size_t slm_per_wg = static_cast<size_t>(g);
    const bool p71_par_arg = p71_opt_par();  // host-side flag
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(rows) * slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(rows) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index [0,rows)
                if (wid >= static_cast<size_t>(rows)) return;
                const T* fc1r = fc1_out + static_cast<size_t>(wid) * static_cast<size_t>(2 * ffn);
                float* swr = sw_temp + static_cast<size_t>(wid) * static_cast<size_t>(ffn);
                float* gbuf = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * slm_per_wg;
                int8_t* sq8r = sq8_out + static_cast<size_t>(wid) * static_cast<size_t>(ffn);

                // ---- 1) SwiGLU: silu(gate[k]) * up[k] -> swr[k] (global) ----
                const int32_t ffn_per_wi = (ffn + static_cast<int32_t>(wg_size) - 1) / static_cast<int32_t>(wg_size);
                const int32_t ffn_start = static_cast<int32_t>(lid) * ffn_per_wi;
                const int32_t ffn_end = std::min(ffn_start + ffn_per_wi, ffn);
                for (int32_t k = ffn_start; k < ffn_end; ++k) {
                    float gv = static_cast<float>(fc1r[k]);
                    float uv = static_cast<float>(fc1r[static_cast<size_t>(ffn) + k]);
                    swr[k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                // ---- 2) ConvRot per group on swr (groupbuf[g] scratch, in place) ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                const bool p71_par = p71_par_arg;
                for (int32_t g0 = 0; g0 < ffn; g0 += g) {
                    int32_t gn = std::min(g, ffn - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = swr[g0 + j];
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    if (p71_par) {
                        p71_butterfly_wg(item, gbuf, gn, lid, wg_size);
                        for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size))
                            swr[g0 + j] = gbuf[j] * inv_sqrt_g;
                        sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    } else if (lid == 0) {
                        // PHASE77: radix-4 Kronecker H4^d (matches p10 validated ESIMD radix4_stage)
                        for (int32_t stride = 1; stride < gn; stride *= 4) {
                            const int32_t nquads = (gn / (4 * stride)) * stride;
                            for (int32_t q = 0; q < nquads; ++q) {
                                const int32_t b = (q / stride) * (4 * stride);
                                const int32_t m = q % stride;
                                const int32_t i0 = b + m;
                                const float a = gbuf[i0 + 0 * stride];
                                const float bb = gbuf[i0 + 1 * stride];
                                const float c = gbuf[i0 + 2 * stride];
                                const float d = gbuf[i0 + 3 * stride];
                                gbuf[i0 + 0 * stride] = a + bb + c - d;
                                gbuf[i0 + 1 * stride] = a + bb - c + d;
                                gbuf[i0 + 2 * stride] = a - bb + c + d;
                                gbuf[i0 + 3 * stride] = -a + bb + c + d;
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) swr[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                }
                // ---- 3) rowwise max |swr| ----
                float row_max = 0.0f;
                if (p71_par) {
                    float partial = 0.0f;
                    for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                        float m = std::fabs(swr[k]);
                        if (m > partial) partial = m;
                    }
                    row_max = p71_rowmax_reduce(item, gbuf, partial, lid, wg_size);
                } else if (lid == 0) {
                    float mmax = 0.0f;
                    for (int32_t k = 0; k < ffn; ++k) {
                        float m = std::fabs(swr[k]);
                        if (m > mmax) mmax = m;
                    }
                    gbuf[0] = mmax;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                if (!p71_par) row_max = gbuf[0];
                // ---- 4) rowwise int8 quant from swr -> sq8_out ----
                float sc = row_max / 127.0f;
                if (sc < 1e-30f) sc = 1e-30f;  // PHASE77: p10 validated quant contract
                sq_scale_out[static_cast<size_t>(wid)] = sc;
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(swr[k] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    sq8r[k] = static_cast<int8_t>(qv);
                }
            });
    });
}

// PHASE68c fast-epilogue entry points (P68_OPT_FAST=1; default off).
sycl::event launch_fused_mlp_epilogue_tile_fast_f32in(
    queue& q, const float* fc1_out, float* sw_temp,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_fast_impl<float>(
        q, fc1_out, sw_temp, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}
sycl::event launch_fused_mlp_epilogue_tile_fast_bf16in(
    queue& q, const __hip_bfloat16* fc1_out, float* sw_temp,
    int8_t* sq8_out, float* sq_scale_out,
    int32_t rows, int32_t hidden, int32_t ffn, int32_t group_size) {
    return launch_fused_mlp_epilogue_tile_fast_impl<__hip_bfloat16>(
        q, fc1_out, sw_temp, sq8_out, sq_scale_out, rows, hidden, ffn, group_size);
}

// 5) Fused final tile: modulate(fp32) + linear proj [R,hidden]x[out_dim,hidden]
//    -> f32 out [R,out_dim]. One work-item per output element.
//
//    Parallelization: each WI computes one output element [r,n], reducing
//    over hidden serially. WI = R * out_dim (caller caps so WI <= 98,304).
//    For hidden=5376, each WI does 5376 MACs. With R*out_dim WIs in parallel,
//    this is fast for small chunks.
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_tile(
    queue& q, const float* x_f32, const float* mod_w, const float* mod_b,
    const float* proj_w, const float* proj_b, float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim) {
    const int64_t total = static_cast<int64_t>(R) * out_dim;
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t r = (int32_t)(t / out_dim);
            const int32_t n = (int32_t)(t % out_dim);
            float acc = proj_b ? proj_b[n] : 0.0f;
            for (int32_t k = 0; k < hidden; ++k) {
                float mv = x_f32[static_cast<size_t>(r) * hidden + k];
                float mw = mod_w ? mod_w[k] : 0.0f;
                float mb = mod_b ? mod_b[k] : 0.0f;
                mv = mv * (1.0f + mw) + mb;
                acc += mv * proj_w[static_cast<size_t>(n) * hidden + k];
            }
            out_f32[static_cast<size_t>(r) * out_dim + n] = acc;
        });
    });
}

// ---------------------------------------------------------------------------
// 6) Fused final modulate+linear: bf16 x [rows,hidden] -> f32 mod_out [rows,
//    hidden] via exact bf16 RMSNorm+AdaLN modulate (matches
//    launch_final_modulate / ref_final_modulate_linear).
//
//    Parallelization: one work-group per row, WG_SIZE=256. RMSNorm
//    sum-of-squares parallel-reduced over hidden via WG SLM. Each WI then
//    computes its element using the shared rstd. Eliminates the redundant
//    per-WI rstd recompute of the scalar version.
//
//    WI = rows * 256 (wrapper enforces <= 98,304 => rows <= 384).
//    SLM per WG: reduce[256] f32 = 1 KB.
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_modulate_linear(
    queue& q, const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
    const float* raw_adaln, const int32_t* final_mod_row,
    float* mod_out, int32_t rows, int32_t hidden, float eps) {
    const size_t wg_size = 256;
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(static_cast<size_t>(rows) * wg_size), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(rows) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const size_t wid = wg.get_group_id()[0];  // row index
                if (wid >= static_cast<size_t>(rows)) return;
                const __hip_bfloat16* xr = x + static_cast<size_t>(wid) * hidden;
                float* reduce = slm.get_multi_ptr<sycl::access::decorated::no>().get() + wid * wg_size;
                const int32_t mr = final_mod_row[static_cast<int32_t>(wid)];
                float* orow = mod_out + static_cast<size_t>(wid) * hidden;
                if (mr < 0) {
                    if (lid < static_cast<size_t>(hidden)) orow[lid] = 0.0f;
                    sycl::group_barrier(wg, sycl::memory_scope::work_group);
                    return;
                }
                // ---- parallel sum-of-squares over hidden ----
                double sq_partial = 0.0;
                for (int32_t d = static_cast<int32_t>(lid); d < hidden; d += static_cast<int32_t>(wg_size)) {
                    float v = static_cast<float>(xr[d]);
                    sq_partial += static_cast<double>(v) * v;
                }
                float sq_total = wg_sum_reduce(item, reduce, static_cast<float>(sq_partial));
                float rstd = 0.0f;
                if (lid == 0) {
                    rstd = 1.0f / std::sqrt(static_cast<double>(sq_total) / hidden + eps);
                    reduce[0] = rstd;
                }
                sycl::group_barrier(wg, sycl::memory_scope::work_group);
                rstd = reduce[0];
                const float* shift_row = raw_adaln + static_cast<size_t>(mr) * (2 * static_cast<size_t>(hidden));
                const float* scale_row = shift_row + hidden;
                // ---- each WI computes its element ----
                for (int32_t c = static_cast<int32_t>(lid); c < hidden; c += static_cast<int32_t>(wg_size)) {
                    float v = static_cast<float>(xr[c]);
                    float wf = static_cast<float>(norm_w[c]);
                    float norm_bf16 = (float)(__hip_bfloat16)((v * rstd) * wf);
                    float sc_bf16 = (float)(__hip_bfloat16)(1.0f + scale_row[c]);
                    float prod_bf16 = (float)(__hip_bfloat16)(norm_bf16 * sc_bf16);
                    float res_bf16 = (float)(__hip_bfloat16)(prod_bf16 + shift_row[c]);
                    orow[c] = res_bf16;
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 7) Fused final gather+linear: gather mod_buf rows via dlist -> fp32 linear
//    [n, hidden] x [OUT, hidden] -> [n, OUT]. One work-item per output element.
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_gather_linear(
    queue& q, const float* mod_buf, const int32_t* dlist,
    int32_t base, int32_t n, int32_t hidden, const float* wt,
    const float* bt, float* out, int32_t OUT) {
    const int64_t total = static_cast<int64_t>(n) * OUT;
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t i = (int32_t)(t / OUT);
            const int32_t ncol = (int32_t)(t % OUT);
            const int32_t grow = dlist[base + i];
            const float* hrow = mod_buf + static_cast<size_t>(grow) * hidden;
            float acc = bt ? bt[ncol] : 0.0f;
            const float* wr = wt + static_cast<size_t>(ncol) * hidden;
            for (int32_t k = 0; k < hidden; ++k) {
                acc += hrow[k] * wr[k];
            }
            out[static_cast<size_t>(i) * OUT + ncol] = acc;
        });
    });
}

}  // namespace (anonymous detail_kernels)
}  // namespace detail_kernels

}  // namespace xpu_dit_perf_opt

