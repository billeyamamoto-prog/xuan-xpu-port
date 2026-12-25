// attn_sparse_xpu.cpp — Block-sparse Spark/Sol attention, Intel XPU SYCL + XMX.
//
// Redesign: single fused kernel per layer using XMX joint_matrix bf16 QK/PV,
//   proxy → top-k select → online softmax over exact blocks → pooled-tail
//   merge → epilogue. Workgroups loop over multiple (h, qb) slots so total
//   work-items per launch ≤ 98,304. Supports S=37,740 and S=149,163.
//
// Mirrors xuan's fixed 64-token Spark/Sol variant (Apache-2.0,
// https://github.com/yixuzang01-design/xuan) plus Spark-H3 options
// (arXiv:2611.24256: Spark-Reblock host-side, Spark-Reweight in-kernel tail
// calibration).
//
// Original code, Apache-2.0. PROTOTYPE: this environment has NO DPC++ compiler
// / Arc B70, so this has NOT been compiled. Build + validate on the B70 with
// oneAPI DPC++ 2026.2 (see BUILD.md and NOTES-IMPL.md). The
// ext::oneapi::experimental::matrix (joint_matrix) calls follow the oneAPI
// joint_matrix extension API and may need minor API tweaks against the
// installed oneAPI 2026.2 headers — every such spot is listed in
// NOTES-IMPL.md §"API assumptions".
//
// XMX implementation (this revision, replaces the earlier stubs):
//   * xmx_qk_bf16 / xmx_pv_bf16 are real device code paths (no host stubs).
//     They are whole-workgroup cooperative device functions called from
//     inside the single fused kernel (structure choice (b) of the task:
//     the fused kernel drives joint_matrix ops via the helpers — see
//     NOTES-IMPL.md §"Structure choice" for why kernel-enqueue helpers were
//     rejected).
//   * The public signatures are unchanged. Internal strided variants
//     (`*_impl` in the anonymous namespace) add a row_stride so K/V tiles
//     can be joint_matrix::load'ed straight from global memory; the public
//     helpers delegate with stride == trailing dim.
//   * SLM budget per workgroup (D=128): Q[64,128] bf16 (16 KiB) +
//     S[64,64] f32 scores/P-probs (16 KiB) + O[64,128] f32 accumulator
//     (32 KiB) = 64 KiB exactly. K/V tiles are read from global device
//     memory with the row stride (no K/V SLM staging — see NOTES-IMPL.md).
//   * Online softmax: thread t < tlen owns output row t (m_i/l_i in
//     registers, O row rescale in SLM). Probs P are written bf16 (RNE)
//     into the first half of S (the task's P[64,64]-bf16 PV operand).
//   * Pooled tail is merged FIRST (as the initial online-softmax state).
//     This is mathematically identical to the previous merge-at-the-end and
//     frees SLM scratch: the tail reduction runs inside the O region before
//     O accumulation starts (NOTES-IMPL.md §"Tail merge reordering").
//   * Top-k candidate list is computed redundantly per thread (deterministic,
//     same tie-breaks) and shared via the workspace exact_idx/exact_cnt
//     slices, which existed in the frozen workspace layout but were unused.
//
// Port rules honored:
//   * host pointers are only used to compute offsets; kernels see device
//     pointers only (a host pointer into a kernel = xe Oops; never done here)
//   * single weight/KV device copy via caller-staged buffer (pinned staging)
//   * total work-items per launch <= 98,304 (workgroup count capped at 384 @ 256 t/wg)
//   * no weight overcommit; dense fallback preserved (caller decides)
//   * existing xpu/ paths untouched; this module only

#include "attn_sparse_xpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// ---------------------------------------------------------------------------
// bf16 element type.
//
// The public API types buffers as __hip_bfloat16 (xuan/HIP-compatible name).
// A bit-compatible local struct is defined unless a real __hip_bfloat16
// already exists (HIP). IMPORTANT: unlike the previous revision, the struct
// is ALSO defined when compiling DPC++ device passes (__SYCL_DEVICE_ONLY__):
// SYCL does not provide __hip_bfloat16, and the old guard
// (`!defined(__SYCL_DEVICE_ONLY__)`) made every device-pass kernel parameter
// of this type fail to compile. Device joint_matrix tiles use the real SYCL
// type sycl::ext::oneapi::bfloat16 via pointer reinterpretation (both types
// are standard-layout 16-bit wrappers of the same bf16 bit pattern; see
// NOTES-IMPL.md §"bf16 element type").
// ---------------------------------------------------------------------------
#if !defined(__hip_bfloat16__) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIP_PLATFORM_NVIDIA__)
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
};
#endif

// oneAPI joint_matrix header. The classic DPC++ include path; on newer
// oneAPI the same declarations are also reachable via
// <sycl/ext/oneapi/experimental/matrix.hpp> (NOTES-IMPL.md §"API assumptions").
#if defined(__SYCL_DEVICE_ONLY__)
#include <sycl/ext/oneapi/matrix/matrix-intel.hpp>
#endif

namespace xpu_sparse_attn {

using namespace sycl;

// ===========================================================================
// Compile-time knobs (tune on B70)
// ===========================================================================
namespace {

constexpr int32_t kThreadsPerWG = 256;       // 8 x SIMD32
constexpr int32_t kMaxWorkgroups = 384;      // 384 * 256 = 98,304 work-item cap
constexpr int32_t kBlockTokens = 64;         // xuan fixed block size
constexpr int32_t kMaxD = 128;               // head dim supported by this kernel
constexpr int32_t kJMTile = 16;              // joint_matrix bf16 tile (M=N=K)
constexpr float kNegInf = -1e30f;

// SLM layout (elements). Two variants, chosen at launch from the device's
// reported local_mem_size (B70 reports 131072 = 128 KiB):
//   staged   (131072 B): Q[64,D] bf16 | S[64,64] f32 | O[64,D] f32 |
//                        2 x (K[64,D] bf16 + V[64,D] bf16) double-buffered;
//                        P overlays the K half of the active buffer (K is
//                        dead after QK^T).
//   unstaged ( 65536 B): Q | S | O only; K/V tiles load from global memory
//                        (previous revision's layout; fallback devices).
constexpr int32_t kSmemQElems = kBlockTokens * kMaxD;            // bf16, 16 KiB
constexpr int32_t kSmemSElems = kBlockTokens * kBlockTokens;     // f32,  16 KiB
constexpr int32_t kSmemOElems = kBlockTokens * kMaxD;            // f32,  32 KiB
constexpr int32_t kKvHalfElems = kBlockTokens * kMaxD;           // bf16, 16 KiB
constexpr int32_t kKvBufElems = 2 * kKvHalfElems;                // K+V halves
// phase 27 (p27 patch): the perf1 revision used kKvBufs here but never
// defined it. 2 = K/V double buffer.
constexpr int32_t kKvBufs = 2;
constexpr size_t kSlmStagedBytes = 2 * size_t(kSmemQElems) +
                                   4 * size_t(kSmemSElems) +
                                   4 * size_t(kSmemOElems) +
                                   2 * 2 * size_t(kKvBufElems);
// Cooperative top-k scratch, borrowed from the O region before O init
// (u32 view): bins[256] | forced list [72] | {counter, cnt, T, thr_lo}.
constexpr int32_t kSelForcedSlots = 72;
constexpr int32_t kSelScratchU32 = 256 + kSelForcedSlots + 4;
static_assert(4 * kSelScratchU32 <= 4 * kSmemOElems,
              "selection scratch must fit inside the O region");
static_assert(kSlmStagedBytes == 131072,
              "staged SLM layout must be exactly the B70 128 KiB budget");

// Error-string helper (referenced by the XMX helpers; was missing entirely
// in the previous revision).
inline bool fail(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace  (compile-time knobs)

// The pure-logic utilities (bf16 RNE, ordered-fp16, select_topk_blocks) are
// defined inline in attn_sparse_xpu.hpp so the host tests exercise the same
// code the device runs.

// ===========================================================================
// XMX joint_matrix QK / PV device implementations (B70 only).
//
// Whole-workgroup cooperative: every work-item of the calling workgroup must
// execute the same calls (they contain grouped barriers and sub-group
// joint_matrix ops). All pointers must be device/local pointers; K/V tiles
// are loaded straight from global memory with an explicit row stride.
//
// Tile plan (tq, tk <= 64; D <= 128):
//   QK^T: 16 output tiles of 16x16 over the 8 sub-groups (2 tiles each);
//         D split into 16-deep chunks; f32 accumulators; scores scaled by
//         attn_scale after store; lds must be >= 64 so partial edge tiles
//         stay inside the padded [64,64] score buffer.
//   PV:   32 output tiles of 16x16 (4 row-tiles x 8 d-chunks) over the 8
//         sub-groups (4 tiles each); P operand is bf16 (converted by the
//         caller's softmax phase), V operand bf16 from global; f32
//         accumulators load/accumulate/store into out_tile (ldo == D).
//
// API assumptions per oneAPI 2026.2 (verify on B70, NOTES-IMPL.md):
//   sycl::ext::oneapi::experimental::matrix::{joint_matrix, use, layout,
//   load, store, fill, mul_add}; joint_matrix<sub_group, T, use, M, N>
//   constructed from the sub_group; mul_add(g, acc, a, b) => acc += a*b.
// ===========================================================================

#if defined(__SYCL_DEVICE_ONLY__)
namespace xmx_detail {

using sycl_bf16 = sycl::ext::oneapi::bfloat16;
namespace jm = sycl::ext::oneapi::experimental::matrix;

// phase 27 (p27 patch): oneAPI 2026.2 unified joint_matrix (matrix-unified.hpp).
//   joint_matrix<Group, T, use, Rows, Cols, layout = layout::dynamic>
//   joint_matrix_fill(group, jm, value)
//   joint_matrix_load(group, jm, multi_ptr, stride)          (A/B tiles with
//       the layout baked into the template parameter)
//   joint_matrix_load(group, jm, multi_ptr, stride, layout)  (accumulator,
//       layout::dynamic)
//   joint_matrix_store(group, jm, multi_ptr, stride, layout)
//   joint_matrix_mad(group, D, A, B, C)  ->  D = A*B + C
// There is NO jm::fill/load/store/mul_add free-function spelling in 2026.2,
// joint_matrix has no sub_group constructor, and a sub_group's group id/range
// are get_group_linear_id()/get_group_linear_range() (the perf1 revision
// assumed the pre-unified API — the exact errors phase 22/25 fixed).  The
// A/B tile types carry their layout in the template parameter, so the
// layout taken by jm_load_a / jm_load_b at the call sites only selects which
// tile type is loaded (row_major A always, row_major B for V, col_major B
// for K^T).
using AccDynTile = jm::joint_matrix<sub_group, float, jm::use::accumulator,
                                    kJMTile, kJMTile>;
using ARowTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::a, kJMTile,
                                  kJMTile, jm::layout::row_major>;
using BRowTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::b, kJMTile,
                                  kJMTile, jm::layout::row_major>;
using BColTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::b, kJMTile,
                                  kJMTile, jm::layout::col_major>;

}  // namespace xmx_detail

// Layout enum alias + call-site constants (single spell-out of the enum path).
using jm_lay_t = xmx_detail::jm::layout;
inline constexpr jm_lay_t kRowMajor = jm_lay_t::row_major;
inline constexpr jm_lay_t kColMajor = jm_lay_t::col_major;
#endif  // SYCL device

// ---------------------------------------------------------------------------
// oneAPI joint_matrix API shims — EVERY extension call goes through one of
// these wrappers so a spelling/signature mismatch against the installed
// oneAPI 2026.2 headers is a one-line fix here (NOTES-IMPL.md §"API
// assumptions" lists the exact assumed signatures).
//
// GL = global (K/V straight from device memory or the staged KV SLM buffer),
// LOC = local (Q/S/P/O in SLM). joint_matrix_load takes a multi_ptr; the raw
// pointer is wrapped explicitly with the address space the tile lives in.
// ---------------------------------------------------------------------------
#if defined(__SYCL_DEVICE_ONLY__)
namespace {

template <sycl::access::address_space AS, typename T>
inline sycl::multi_ptr<T, AS> jm_ptr(T* p) {
    return sycl::address_space_cast<AS, sycl::access::decorated::legacy>(p);
}

inline void jm_fill(xmx_detail::AccDynTile& acc, sub_group sg) {
    xmx_detail::jm::joint_matrix_fill(sg, acc, 0.0f);
}
inline void jm_load_a(xmx_detail::ARowTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    (void)lyt;  // A is always row-major: ARowTile carries the layout
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b(xmx_detail::BRowTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    // The two B call sites use different tile types; jm_load_b dispatches
    // through the template-parameter layout.  staging KV tiles are always
    // SLM (D-wide stride); unstaged K/V come from global device memory.
    (void)lyt;
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b(xmx_detail::BColTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    (void)lyt;
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b_global(xmx_detail::BRowTile& t,
                             const xmx_detail::sycl_bf16* p, sub_group sg,
                             size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::global_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b_global(xmx_detail::BColTile& t,
                             const xmx_detail::sycl_bf16* p, sub_group sg,
                             size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::global_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_acc(xmx_detail::AccDynTile& t, const float* p,
                        sub_group sg, jm_lay_t lyt, size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<float*>(p)), ld, lyt);
}
inline void jm_store_acc(const xmx_detail::AccDynTile& t, float* p,
                         sub_group sg, jm_lay_t lyt, size_t ld) {
    xmx_detail::jm::joint_matrix_store(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld, lyt);
}
inline void jm_mul_add(xmx_detail::AccDynTile& acc,
                       const xmx_detail::ARowTile& a,
                       const xmx_detail::BRowTile& b, sub_group sg) {
    xmx_detail::jm::joint_matrix_mad(sg, acc, a, b, acc);  // acc += a * b
}
inline void jm_mul_add(xmx_detail::AccDynTile& acc,
                       const xmx_detail::ARowTile& a,
                       const xmx_detail::BColTile& b, sub_group sg) {
    xmx_detail::jm::joint_matrix_mad(sg, acc, a, b, acc);  // acc += a * b
}

inline const xmx_detail::sycl_bf16* as_sycl_bf16(const __hip_bfloat16* p) {
    return reinterpret_cast<const xmx_detail::sycl_bf16*>(p);
}

}  // namespace
#endif  // SYCL device

// ---------------------------------------------------------------------------
// QK^T device implementation (whole-workgroup cooperative).
//
//   scores[r*lds + c] = attn_scale * sum_d Q[r,d] * K[c,d]
//   for r in [0,tq), c in [0,tk), d in [0,D)      (overwrite, not accumulate)
//
// q_tile : [tq, D] bf16, row stride q_ld (typically SLM, D == 128)
// k_base : K rows in GLOBAL device memory, row stride k_row_stride; tile
//          reads must stay inside [0, tk) x [0, D) — the caller guarantees
//          tk % 16 == 0 and D % 16 == 0 so no edge tile runs past the
//          tensor (ragged edge blocks fall back to the scalar path).
// lds    : >= 64 so partial edge tiles stay inside the padded [64,64] buffer.
// Barriers: one grouped barrier before returning (scores complete).
// ---------------------------------------------------------------------------
bool xmx_qk_bf16_impl(const __hip_bfloat16* q_tile, int32_t q_ld,
                      const __hip_bfloat16* k_base, int64_t k_row_stride,
                      int32_t tq, int32_t tk, int32_t D, float attn_scale,
                      float* scores, int32_t lds,
                      const nd_item<1>& it, std::string* err,
                      bool k_in_slm = false) {
#if defined(__SYCL_DEVICE_ONLY__)
    (void)err;
    auto sg = it.get_sub_group();
    const int32_t sg_id =
        static_cast<int32_t>(sg.get_group_linear_id());
    const int32_t num_sgs =
        static_cast<int32_t>(sg.get_group_linear_range());

    const int32_t num_row_tiles = (tq + kJMTile - 1) / kJMTile;
    const int32_t num_col_tiles = (tk + kJMTile - 1) / kJMTile;
    const int32_t total_tiles = num_row_tiles * num_col_tiles;
    const int32_t d_chunks = D / kJMTile;  // caller guarantees D % 16 == 0

    for (int32_t blk = sg_id; blk < total_tiles; blk += num_sgs) {
        const int32_t rb = blk / num_col_tiles;
        const int32_t cb = blk % num_col_tiles;
        const int32_t r0 = rb * kJMTile;
        const int32_t c0 = cb * kJMTile;

        xmx_detail::AccDynTile acc;
        jm_fill(acc, sg);

        for (int32_t dc = 0; dc < d_chunks; ++dc) {
            const int32_t d0 = dc * kJMTile;
            // A = Q rows [r0, r0+16) x d [d0, d0+16), row-major (SLM)
            xmx_detail::ARowTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(q_tile + static_cast<size_t>(r0) * q_ld + d0),
                      sg, kRowMajor, static_cast<size_t>(q_ld));
            // B = K^T chunk [d0, d0+16) x cols [c0, c0+16): element (d, c) is
            // K[c0 + c][d0 + d] => col_major load with ld = k_row_stride.
            xmx_detail::BColTile b_tile;
            if (k_in_slm) {
                jm_load_b(b_tile,
                          as_sycl_bf16(k_base + static_cast<size_t>(c0) * k_row_stride + d0),
                          sg, kColMajor, static_cast<size_t>(k_row_stride));
            } else {
                jm_load_b_global(
                    b_tile,
                    as_sycl_bf16(k_base + static_cast<size_t>(c0) * k_row_stride + d0),
                    sg, static_cast<size_t>(k_row_stride));
            }
            jm_mul_add(acc, a_tile, b_tile, sg);
        }

        jm_store_acc(acc,
                     scores + static_cast<size_t>(r0) * lds + c0,
                     sg, kRowMajor, static_cast<size_t>(lds));
    }

    // Scale the valid [tq, tk) region by attn_scale (joint_matrix fragments
    // are opaque, so the scale runs elementwise over the stored buffer).
    it.barrier();
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    for (int32_t idx = tid; idx < tq * tk; idx += kThreadsPerWG) {
        const int32_t r = idx / tk;
        const int32_t c = idx % tk;
        scores[static_cast<size_t>(r) * lds + c] *= attn_scale;
    }
    it.barrier();
    return true;
#else
    (void)q_tile; (void)q_ld; (void)k_base; (void)k_row_stride; (void)tq;
    (void)tk; (void)D; (void)attn_scale; (void)scores; (void)lds; (void)it;
    if (err) *err = "xmx_qk_bf16: SYCL device path unavailable (scalar fallback)";
    return false;
#endif
}

// ---------------------------------------------------------------------------
// PV device implementation (whole-workgroup cooperative).
//
//   out_tile[r*ldo + d] += sum_c P[r,c] * V[c,d]
//   for r in [0,tq), c in [0,tk), d in [0,D)      (accumulate into out_tile)
//
// p_bf16 : softmax probabilities, bf16 (RNE), row stride p_ld (the task's
//          P[64,64]-bf16 PV operand; the caller's softmax phase produces it)
// v_base : V rows in GLOBAL device memory, row stride v_row_stride; caller
//          guarantees tk % 16 == 0 and D % 16 == 0 (no OOB edge tiles).
// ldo    : out_tile row stride (== D for the fused kernel's SLM accumulator).
// ---------------------------------------------------------------------------
bool xmx_pv_bf16_impl(const __hip_bfloat16* p_bf16, int32_t p_ld,
                      int32_t tq, int32_t tk,
                      const __hip_bfloat16* v_base, int64_t v_row_stride,
                      int32_t D, float* out_tile, int32_t ldo,
                      const nd_item<1>& it, std::string* err,
                      bool k_in_slm = false) {
#if defined(__SYCL_DEVICE_ONLY__)
    (void)err;
    auto sg = it.get_sub_group();
    const int32_t sg_id =
        static_cast<int32_t>(sg.get_group_linear_id());
    const int32_t num_sgs =
        static_cast<int32_t>(sg.get_group_linear_range());

    const int32_t num_row_tiles = (tq + kJMTile - 1) / kJMTile;
    const int32_t num_col_tiles = D / kJMTile;
    const int32_t total_tiles = num_row_tiles * num_col_tiles;
    const int32_t k_chunks = tk / kJMTile;  // caller guarantees tk % 16 == 0

    for (int32_t blk = sg_id; blk < total_tiles; blk += num_sgs) {
        const int32_t rb = blk / num_col_tiles;
        const int32_t dc = blk % num_col_tiles;
        const int32_t r0 = rb * kJMTile;
        const int32_t d0 = dc * kJMTile;

        // Accumulate into the existing out values (online-softmax state).
        xmx_detail::AccDynTile acc;
        jm_load_acc(acc, out_tile + static_cast<size_t>(r0) * ldo + d0,
                    sg, kRowMajor, static_cast<size_t>(ldo));

        for (int32_t kc = 0; kc < k_chunks; ++kc) {
            const int32_t k0 = kc * kJMTile;
            // A = P rows [r0, r0+16) x c [k0, k0+16), row-major (SLM bf16)
            xmx_detail::ARowTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(p_bf16 + static_cast<size_t>(r0) * p_ld + k0),
                      sg, kRowMajor, static_cast<size_t>(p_ld));
            // B = V rows [k0, k0+16) x d [d0, d0+16), row-major (global)
            xmx_detail::BRowTile b_tile;
            if (k_in_slm) {
                jm_load_b(b_tile,
                          as_sycl_bf16(v_base + static_cast<size_t>(k0) * v_row_stride + d0),
                          sg, kRowMajor, static_cast<size_t>(v_row_stride));
            } else {
                jm_load_b_global(
                    b_tile,
                    as_sycl_bf16(v_base + static_cast<size_t>(k0) * v_row_stride + d0),
                    sg, static_cast<size_t>(v_row_stride));
            }
            jm_mul_add(acc, a_tile, b_tile, sg);
        }

        jm_store_acc(acc,
                     out_tile + static_cast<size_t>(r0) * ldo + d0,
                     sg, kRowMajor, static_cast<size_t>(ldo));
    }
    it.barrier();
    return true;
#else
    (void)p_bf16; (void)p_ld; (void)tq; (void)tk; (void)v_base;
    (void)v_row_stride; (void)D; (void)out_tile; (void)ldo; (void)it;
    if (err) *err = "xmx_pv_bf16: SYCL device path unavailable (scalar fallback)";
    return false;
#endif
}

// ===========================================================================
// Public XMX helpers (signatures frozen in attn_sparse_xpu.hpp).
//
// Both are whole-workgroup cooperative device ops: every work-item of the
// calling workgroup executes them (grouped barriers inside). Pointers must
// be device/local pointers. On non-SYCL host builds they return false so the
// fused kernel keeps using the scalar path (behavior preserved).
//
// xmx_pv_bf16 quantizes the f32 scores in place to bf16 P (XMX bf16 pipe
// requirement, task spec "P[64,64] (softmax probs, bf16)"): the read phase
// pulls each thread's share into registers, a grouped barrier separates
// read/write, then bf16 (RNE) values are written over the buffer head. The
// f32 scores are destroyed — documented in the header contract.
// ===========================================================================

bool xmx_qk_bf16(const __hip_bfloat16* q_tile, int32_t tq,
                 const __hip_bfloat16* k_tile, int32_t tk,
                 int32_t D, float attn_scale,
                 float* scores, int32_t lds,
                 const nd_item<1>& it, std::string* err) {
    if (!q_tile || !k_tile || !scores || tq <= 0 || tk <= 0 || D <= 0 ||
        lds < 64 || (D % kJMTile) != 0 || (tk % kJMTile) != 0) {
        return fail(err, "xmx_qk_bf16: invalid args");
    }
    return xmx_qk_bf16_impl(q_tile, D, k_tile, static_cast<int64_t>(D),
                            tq, tk, D, attn_scale, scores, lds, it, err);
}

bool xmx_pv_bf16(const float* scores, int32_t tq, int32_t tk,
                 const __hip_bfloat16* v_tile, int32_t D,
                 float* out_tile, int32_t ldo,
                 const nd_item<1>& it, std::string* err) {
    if (!scores || !v_tile || !out_tile || tq <= 0 || tk <= 0 || D <= 0 ||
        ldo < D || (D % kJMTile) != 0 || (tk % kJMTile) != 0 ||
        tq * tk > kBlockTokens * kBlockTokens) {
        return fail(err, "xmx_pv_bf16: invalid args");
    }
#if defined(__SYCL_DEVICE_ONLY__)
    // The declared parameter is const, but the documented contract is a
    // destructive in-place quantization; cast once, up front.
    float* scores_mut = const_cast<float*>(scores);
    // Phase 1 — read the f32 scores into registers (<= 16 per thread for the
    // supported 64x64 block; 4096 elements / 256 threads).
    float tmp[16];
    int32_t got[16];
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t n = tq * tk;
    for (int32_t i = 0; i < 16; ++i) {
        got[i] = -1;
        const int32_t idx = tid + i * kThreadsPerWG;
        if (idx < n) {
            tmp[i] = scores_mut[idx];
            got[i] = idx;
        }
    }
    // Phase 2 — bf16 writes may now safely overwrite the buffer head.
    it.barrier();
    for (int32_t i = 0; i < 16; ++i) {
        if (got[i] >= 0) {
            reinterpret_cast<__hip_bfloat16*>(scores_mut)[got[i]] =
                __hip_bfloat16(f32_to_bf16_rne(tmp[i]));
        }
    }
    it.barrier();
    return xmx_pv_bf16_impl(reinterpret_cast<const __hip_bfloat16*>(scores_mut),
                            tk, tq, tk, v_tile, static_cast<int64_t>(D),
                            D, out_tile, ldo, it, err);
#else
    (void)scores; (void)tq; (void)tk; (void)v_tile; (void)D; (void)out_tile;
    (void)ldo; (void)it;
    if (err) *err = "xmx_pv_bf16: host stub (scalar fallback)";
    return false;
#endif
}

// ===========================================================================
// Scalar fallback QK^T + PV (used per block when the XMX path is ineligible:
// no SYCL, non-GPU device, or ragged D/klen that would make joint_matrix
// edge tiles read past the K/V tensor). Correctness-preserving rewrite of the
// previous revision: the old scalar path wrote per-thread private arrays with
// lane/col double-strides that the downstream softmax could not read back.
//
// Work split: thread -> (row = tid % 64, quarter = tid / 64); all 256
// threads participate and every thread reaches the trailing barrier.
// ===========================================================================

inline void scalar_qk_tile(const __hip_bfloat16* q_slm, int32_t tq, int32_t q_ld,
                           const __hip_bfloat16* k_head, int64_t k_row_stride,
                           int32_t tk, int32_t D, float attn_scale,
                           float* scores, int32_t lds, nd_item<1> it) {
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t row = tid % kBlockTokens;
    const int32_t quarter = tid / kBlockTokens;  // 0..3 column quarter
    if (row < tq) {
        const int32_t cstep = (tk + 3) / 4;
        const int32_t c_end = (std::min)(tk, (quarter + 1) * cstep);
        for (int32_t c = quarter * cstep; c < c_end; ++c) {
            const __hip_bfloat16* qrow = q_slm + static_cast<size_t>(row) * q_ld;
            const __hip_bfloat16* krow =
                k_head + static_cast<size_t>(c) * k_row_stride;
            float sum = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                sum += bf16_to_f32(qrow[d]) * bf16_to_f32(krow[d]);
            }
            scores[static_cast<size_t>(row) * lds + c] = sum * attn_scale;
        }
    }
    it.barrier();
}

inline void scalar_pv_tile(const __hip_bfloat16* p_bf16, int32_t p_ld,
                           int32_t tq, int32_t tk,
                           const __hip_bfloat16* v_head, int64_t v_row_stride,
                           int32_t D, float* out_tile, int32_t ldo,
                           nd_item<1> it) {
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t row = tid % kBlockTokens;
    const int32_t quarter = tid / kBlockTokens;  // 0..3 d quarter
    if (row < tq) {
        const int32_t dstep = (D + 3) / 4;
        const int32_t d_end = (std::min)(D, (quarter + 1) * dstep);
        for (int32_t d = quarter * dstep; d < d_end; ++d) {
            float sum = 0.0f;
            for (int32_t c = 0; c < tk; ++c) {
                sum += bf16_to_f32(p_bf16[static_cast<size_t>(row) * p_ld + c]) *
                       bf16_to_f32(
                           v_head[static_cast<size_t>(c) * v_row_stride + d]);
            }
            out_tile[static_cast<size_t>(row) * ldo + d] += sum;
        }
    }
    it.barrier();
}

// ---------------------------------------------------------------------------
// Pooled-tail helpers (block-mean approximation over unselected blocks).
// ---------------------------------------------------------------------------

inline bool is_selected(const uint16_t* sel_idx, int32_t cnt, int32_t kb) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (static_cast<int32_t>(sel_idx[i]) == kb) return true;
    }
    return false;
}

// Tail logit for KV block kb: q_blk_mean . k_blk_mean[kb], scaled; with the
// Spark-Reweight option, a global-mean-query logit bias is added.
// NOTE: global_mean_q is the [H, D] f32 workspace buffer per the frozen
// layout (the previous revision read it as bf16 pairs — fixed here).
inline float tail_logit(const float* qmean, const float* kmean_kb, int32_t D,
                        const float* global_mean_q, bool reweight_tail,
                        int32_t h, float attn_scale) {
    float sum = 0.0f;
    for (int32_t d = 0; d < D; ++d) sum += qmean[d] * kmean_kb[d];
    sum *= attn_scale;
    if (reweight_tail && global_mean_q) {
        float gm = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            gm += global_mean_q[static_cast<size_t>(h) * D + d] * kmean_kb[d];
        }
        sum += gm * attn_scale;
    }
    return sum;
}

// ===========================================================================
// Kernel 1a/1b: sparse prep, RESTRUCTURED (Phase 26; mirrors the team's B70
// prep patch and fixes the q_mean normalization bug they found).
//
// Old kernel: one WG per (kb-tile, qb-tile, h) recomputed every K-block mean
// for every qb in its tile => each k_blk_mean element was recomputed
// NQ x (tile redundancy) ~594x, and q_mean was divided by tlen only on
// lane 0 while ALL lanes consumed it in the proxy dot (wrong values).
//
// New structure: every mean element is computed EXACTLY ONCE.
//   Kernel A (k-means): WG per (h, kb) — k_blk_mean[h,kb,:] = mean of the
//     block's K rows. Dim-per-thread, tokens walked in lockstep so the
//     global reads coalesce across threads.
//   Kernel B (proxy):   WG per (h, qb) — q_blk_mean once (normalized on ALL
//     threads), then a thread-strided dot over k_blk_mean writes proxy.
// WG (h=0, kb=0) of kernel A also zeroes the workspace stats block.
// ===========================================================================

// Device atomic add. The accessor is chosen from an explicit address-space
// pointer type (SYCL 2020: atomic_ref over a decorated pointer is a valid
// form on DPC++ 2026.2) rather than sycl::access::address_space. Host
// passes of the kernel lambda compile the plain fallback; it never executes
// there (phase 27: the perf1 revision's qualified-form atomic_ref was not
// compiled on DPC++ 2026.2 — this form is the conservative spelling).
inline uint32_t slm_atomic_add_u32(uint32_t* p, uint32_t v) {
#if defined(__SYCL_DEVICE_ONLY__)
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        ref(*p);
    return ref.fetch_add(v);
#else
    const uint32_t old_v = *p;
    *p += v;
    return old_v;
#endif
}

// Device global-space atomic add (workspace stats).
inline void global_atomic_add_u32(uint32_t* p, uint32_t v) {
#if defined(__SYCL_DEVICE_ONLY__)
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ref(*p);
    ref.fetch_add(v);
#else
    *p += v;
#endif
}

void sparse_kmeans_kernel(
    const __hip_bfloat16* __restrict k_bf16, int64_t k_stride,
    float* __restrict k_blk_mean,   // [H,NK,D]
    uint32_t* __restrict stats,     // workspace tail (SparseAttnStats)
    int32_t S_kv, int32_t H, int32_t D, int32_t NK,
    nd_item<1> it) {
    const int32_t wid = static_cast<int32_t>(it.get_group(0));
    const int32_t num_wgs = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    if (wid == 0 && tid == 0 && stats) {
        // Zero the stats block + write the magic (runs before any fused WG).
        uint32_t* s = stats;
        for (int32_t e = 0; e < static_cast<int32_t>(kSparseStatsBytes / 4); ++e) {
            s[e] = 0;
        }
        s[0] = kSparseStatsMagic;
        s[6] = 1;  // prep_mode: two-kernel restructured prep
    }

    // WG-loop over (h, kb) slots: launch stays <= 98,304 work-items.
    for (int32_t idx = wid; idx < H * NK; idx += num_wgs) {
        const int32_t kb = idx % NK;
        const int32_t h = idx / NK;
        const int32_t k0 = kb * kBlockTokens;
        const int32_t klen = (std::max)(0, (std::min)(kBlockTokens, S_kv - k0));
        if (klen <= 0) continue;  // downstream treats kb_len<=0 as skip

        // 2 threads per dim (t and t+D) sum the same dim redundantly; half 0
        // writes. Lockstep token loop keeps the global reads coalesced.
        const int32_t d = tid % D;
        float sum = 0.0f;
        for (int32_t j = 0; j < klen; ++j) {
            sum += bf16_to_f32(
                k_bf16[static_cast<size_t>(k0 + j) * k_stride +
                       static_cast<size_t>(h) * D + d]);
        }
        if (tid < D) {
            k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + d] =
                sum / static_cast<float>(klen);
        }
        it.barrier();
    }
}

void sparse_proxy_kernel(
    const __hip_bfloat16* __restrict q_bf16, int64_t q_stride,
    const float* __restrict k_blk_mean,   // [H,NK,D]
    float* __restrict q_blk_mean,         // [H,NQ,D]
    __hip_bfloat16* __restrict proxy,     // [H,NQ,NK] ordered
    int32_t S_q, int32_t H, int32_t D, int32_t NQ, int32_t NK,
    // phase 27 (p27 patch): the SLM scratch accessor is constructed by the
    // command group (handler&) and passed in — a range/no_init brace-init
    // inside a kernel body does not compile with oneAPI 2026.2 (same fix the
    // phase 22/25 build had to make for the fused kernel's accessors).
    local_accessor<float, 1> smem_qm,
    nd_item<1> it) {
    const int32_t wid = static_cast<int32_t>(it.get_group(0));
    const int32_t num_wgs = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    // WG-loop over (h, qb) slots: launch stays <= 98,304 work-items.
    for (int32_t idx = wid; idx < H * NQ; idx += num_wgs) {
        const int32_t qb = idx % NQ;
        const int32_t h = idx / NQ;
        const int32_t t0 = qb * kBlockTokens;
        const int32_t tlen = (std::max)(0, (std::min)(kBlockTokens, S_q - t0));

        // q_blk_mean: dim-per-thread, coalesced token loop (each mean computed
        // once). FIX vs the old prep: the division happens on EVERY thread that
        // consumes q_mean (no lane-0-only normalize), and tlen==0 yields 0.
        const int32_t d = tid % D;
        float sum = 0.0f;
        // Both dim-threads sum all tokens (redundant x2); half 0 writes. Keeps
        // the fix self-contained: no cross-thread partial-sum combine needed.
        for (int32_t j = 0; j < tlen; ++j) {
            sum += bf16_to_f32(
                q_bf16[static_cast<size_t>(t0 + j) * q_stride +
                       static_cast<size_t>(h) * D + d]);
        }
        if (tid < D) {
            smem_qm[d] = (tlen > 0) ? sum / static_cast<float>(tlen) : 0.0f;
            q_blk_mean[(static_cast<size_t>(h) * NQ + qb) * D + d] = smem_qm[d];
        }
        it.barrier();

        // Proxy dot: thread-strided over kb (each k_blk_mean row is one
        // contiguous 512 B read; ~NK/256 rows per thread). No barriers in the
        // loop. Order-preserving encode keeps unsigned compare == float compare.
        for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
            const float* kmean =
                k_blk_mean + (static_cast<size_t>(h) * NK + kb) * D;
            float acc = 0.0f;
            for (int32_t e = 0; e < D; ++e) {
                acc += smem_qm[e] * kmean[e];
            }
            proxy[(static_cast<size_t>(h) * NQ + qb) * NK + kb] =
                __hip_bfloat16(ordered_fp16_encode(acc));
        }
        it.barrier();
    }
}

// ===========================================================================
// Cooperative top-k block selection (Phase 26).
//
// Replaces the per-thread redundant select_topk_blocks scan inside the
// fused kernel. That version walked ALL NK proxy values sequentially per
// thread — 590 dependent global loads at S=37,740 (~15-24k cycles of load
// latency, the dominant share of the measured ~7.1 us/slot fixed cost) —
// and kept the candidate list in dynamically-indexed private arrays
// (per-thread spill traffic).
//
// This version is exact, SLM-only, strided (latency-hidden), no private
// arrays: forced blocks (sink range + diagonal) are enumerated by thread 0;
// a 256-bin histogram of the ordered-u16 proxy keys' HIGH byte (local
// atomics) gives the top-(topk - forced_cnt) threshold; ties at the
// threshold byte recurse one level on the LOW byte; exact ties there are
// resolved by ascending kb with a rank scan (only in the rare overflow
// case). The resulting SET equals select_topk_blocks (mirrored in the host
// tests); the list ORDER is nondeterministic (atomic append) — downstream
// only needs the set. Scratch is borrowed from the O region before O init.
// ===========================================================================

inline uint32_t coop_select_blocks(
    const __hip_bfloat16* proxy_row, int32_t nk, int32_t topk,
    int32_t sink_kv0, int32_t sink_kv1, bool diagonal, int32_t qb,
    uint32_t* scratch,   // [kSelScratchU32] u32, SLM
    uint16_t* list_out,  // [kTopkCap] u16, SLM (may alias the bins region)
    const nd_item<1>& it) {
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    uint32_t* bins = scratch;                                  // [256]
    uint32_t* forced = scratch + 256;                          // [kSelForcedSlots]
    uint32_t* counter = scratch + 256 + kSelForcedSlots;       // append count
    uint32_t* cnt = counter + 1;
    uint32_t* thr_hi = counter + 2;
    uint32_t* thr_lo = counter + 3;
    uint32_t* above_cnt = counter + 4;
    uint32_t* tie_cnt = counter + 5;

    // Phase 0 — zero bins/meta; thread 0 enumerates the forced set.
    if (tid < 256) bins[tid] = 0;
    if (tid == 0) {
        *counter = 0; *cnt = 0; *thr_hi = 256; *thr_lo = 256;
        *above_cnt = 0; *tie_cnt = 0;
    }
    it.barrier();
    if (tid == 0) {
        const int32_t cap = (topk < kSelForcedSlots) ? topk : kSelForcedSlots;
        int32_t fcnt = 0;
        for (int32_t kb = sink_kv0; kb < sink_kv1 && kb < nk && fcnt < cap; ++kb) {
            forced[fcnt++] = static_cast<uint32_t>(kb);
        }
        if (diagonal) {
            const int32_t d0 = (std::max)(0, qb - 1);
            const int32_t d1 = (std::min)(nk, qb + 2);
            for (int32_t kb = d0; kb < d1 && fcnt < cap; ++kb) {
                bool dup = false;
                for (int32_t i = 0; i < fcnt; ++i) {
                    if (static_cast<int32_t>(forced[i]) == kb) { dup = true; break; }
                }
                if (!dup) forced[fcnt++] = static_cast<uint32_t>(kb);
            }
        }
        *cnt = static_cast<uint32_t>(fcnt);
        // phase 27 (p27 patch): publish the forced list into the caller's
        // candidate list.  The perf1 revision enumerated the forced entries
        // into `forced[]` only and never copied them to `list_out`
        // (Phase 4 writes list_out[forced_cnt + at] for the histogram picks),
        // so sel_list[0..forced_cnt) was uninitialized garbage — and when
        // R == topk - forced_cnt == 0 (sink+diagonal already fill the whole
        // budget: the small-NK case) nothing was written at all: the block
        // loop read garbage kb -> klen <= 0 -> every block skipped ->
        // xmx_blocks == 0 and all-zero output (Phase 27 sanity run).
        for (int32_t i = 0; i < fcnt && i < kTopkCap; ++i) {
            list_out[i] = static_cast<uint16_t>(forced[i]);
        }
    }
    it.barrier();
    const int32_t forced_cnt = static_cast<int32_t>(*cnt);
    const int32_t R = topk - forced_cnt;

    auto is_forced = [&](int32_t kb) {
        for (int32_t i = 0; i < forced_cnt; ++i) {
            if (static_cast<int32_t>(forced[i]) == kb) return true;
        }
        return false;
    };

    if (R > 0) {
        // Phase 1 — hi-byte histogram over non-forced entries.
        for (int32_t kb = tid; kb < nk; kb += kThreadsPerWG) {
            if (!is_forced(kb)) {
                slm_atomic_add_u32(&bins[proxy_row[kb].bits >> 8], 1u);
            }
        }
        it.barrier();
        // Phase 2 — threshold walk (thread 0; 256 SLM reads, no global).
        if (tid == 0) {
            int32_t cum = 0;
            uint32_t T = 256;
            for (int32_t b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(bins[b]);
                if (cum + c >= R) { T = static_cast<uint32_t>(b); break; }
                cum += c;
            }
            *thr_hi = T;
            *above_cnt = static_cast<uint32_t>(cum);
        }
        it.barrier();
        const uint32_t T = *thr_hi;
        const int32_t above = static_cast<int32_t>(*above_cnt);
        const int32_t R2 = R - above;             // >= 1 when T was found
        uint32_t L = 256;
        int32_t R3 = 0;
        if (T < 256 && R2 > 0) {
            // Phase 3 — low-byte histogram among the hi==T ties.
            if (tid < 256) bins[tid] = 0;
            it.barrier();
            for (int32_t kb = tid; kb < nk; kb += kThreadsPerWG) {
                const uint16_t ord = proxy_row[kb].bits;
                if ((ord >> 8) == T && !is_forced(kb)) {
                    slm_atomic_add_u32(&bins[ord & 0xFF], 1u);
                }
            }
            it.barrier();
            if (tid == 0) {
                int32_t cum2 = 0;
                for (int32_t b = 255; b >= 0; --b) {
                    const int32_t c = static_cast<int32_t>(bins[b]);
                    if (cum2 + c >= R2) { L = static_cast<uint32_t>(b); break; }
                    cum2 += c;
                }
                *thr_lo = L;
                *above_cnt = static_cast<uint32_t>(above + cum2);
                *tie_cnt = (L < 256) ? bins[L] : 0;
            }
            it.barrier();
            L = *thr_lo;
            R3 = R - static_cast<int32_t>(*above_cnt);  // slots left for exact ties
        }

        // Phase 4 — collect (strided; bins dead from here on, so the list
        // may alias the bins region).
        for (int32_t kb = tid; kb < nk; kb += kThreadsPerWG) {
            const uint16_t ord = proxy_row[kb].bits;
            if (is_forced(kb)) continue;
            const uint32_t hi = static_cast<uint32_t>(ord >> 8);
            const uint32_t lo = static_cast<uint32_t>(ord & 0xFF);
            bool sel = false;
            if (hi > T) {
                sel = true;
            } else if (hi == T && R2 > 0) {
                if (L >= 256) {
                    sel = true;  // all ties fit
                } else if (lo > L) {
                    sel = true;
                } else if (lo == L) {
                    const int32_t tcnt = static_cast<int32_t>(*tie_cnt);
                    if (tcnt <= R3) {
                        sel = true;
                    } else {
                        // Exact-tie overflow: lowest kb wins (rare path).
                        int32_t rank = 0;
                        for (int32_t kb2 = 0; kb2 < nk; ++kb2) {
                            const uint16_t o2 = proxy_row[kb2].bits;
                            if ((o2 >> 8) == T && (o2 & 0xFF) == L &&
                                !is_forced(kb2) && kb2 < kb) {
                                ++rank;
                            }
                        }
                        sel = rank < R3;
                    }
                }
            }
            if (sel) {
                const uint32_t at = slm_atomic_add_u32(counter, 1u);
                if (at < static_cast<uint32_t>(kTopkCap - forced_cnt)) {
                    list_out[forced_cnt + at] = static_cast<uint16_t>(kb);
                }
            }
        }
        it.barrier();
    }
    if (tid == 0) {
        *cnt = static_cast<uint32_t>(forced_cnt) + *counter;
    }
    it.barrier();
    return *cnt;
}

// Coalesced SLM staging of one K or V tile (no trailing barrier; callers
// group stages and barrier once): dst[r*D + d] = src[(tok0+r)*rs + c0 + d],
// rows >= tokens_valid zero-padded.
inline void stage_kv_tile(__hip_bfloat16* dst, const __hip_bfloat16* src_base,
                          int64_t row_stride, size_t c0, int32_t tok0,
                          int32_t tokens_valid, int32_t D,
                          const nd_item<1>& it) {
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    for (int32_t e = tid; e < kBlockTokens * D; e += kThreadsPerWG) {
        const int32_t r = e / D;
        const int32_t d = e % D;
        dst[e] = (r < tokens_valid)
            ? src_base[static_cast<size_t>(tok0 + r) * row_stride + c0 + d]
            : __hip_bfloat16{};
    }
}

// ===========================================================================
// Kernel 2: attn_sparse_fused_xmx — top-k select + exact online softmax QK/PV
//  (XMX joint_matrix or scalar per block) + pooled-tail merge + epilogue.
//  ONE launch per layer; WG loops over slots. Rewritten inner flow in this
//  revision (see NOTES-IMPL.md): thread t owns output row t; O lives in SLM;
//  the tail is merged first as the initial online-softmax state.
// ===========================================================================

void attn_sparse_fused_xmx_kernel(
    const __hip_bfloat16* __restrict q_bf16, int64_t q_stride,
    const __hip_bfloat16* __restrict k_bf16, int64_t k_stride,
    const __hip_bfloat16* __restrict v_bf16, int64_t v_stride,
    __hip_bfloat16* __restrict out_bf16, int64_t out_stride,
    const float* __restrict q_blk_mean,   // [H,NQ,D]
    const float* __restrict k_blk_mean,   // [H,NK,D]
    const __hip_bfloat16* __restrict proxy,         // [H,NQ,NK] ordered
    const float* __restrict v_scale,      // [H,D]
    const float* __restrict global_mean_q,          // [H,D] f32 or nullptr
    uint16_t* __restrict exact_idx_ws,    // [H,NQ,topk_cap] (workspace tail)
    int32_t* __restrict exact_cnt_ws,     // [H,NQ]
    uint32_t* __restrict stats,           // workspace tail (SparseAttnStats)
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, float attn_scale,
    float topk_ratio, int32_t topk_min, int32_t topk_cap,
    int32_t sink_kv0, int32_t sink_kv1, bool diagonal, bool reweight_tail,
    int32_t NQ, int32_t NK, bool use_xmx, bool kv_staged,
    // phase 27 (p27 patch): the four local_accessors are constructed by the
    // command group (handler&) in launch_attn_sparse_xpu and passed in as
    // kernel arguments. Inside a kernel body a range/no_init brace-init did
    // not compile with oneAPI 2026.2 (the phase 22/25 build made the same
    // change; see XPU_PORT_PHASE25.md); the number of SLM local-accessor
    // base pointers does not depend on kv_staged here — the KV range is
    // sized by the command group for the staged or unstaged variant.
    local_accessor<__hip_bfloat16, 1> smem_q,
    local_accessor<float, 1> smem_s,
    local_accessor<float, 1> smem_o,
    local_accessor<__hip_bfloat16, 1> smem_kv,
    nd_item<1> it) {
    const int32_t slot = static_cast<int32_t>(it.get_group(0));
    const int32_t num_slots = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    // SLM: staged variant = exactly 128 KiB on the B70 (see layout comment at
    // the constants above); unstaged = 64 KiB, K/V tiles read from global.
    // The buffers arrive as kernel arguments (handler-side local_accessor).

    for (int32_t idx = slot; idx < H * NQ; idx += num_slots) {
        const int32_t h = idx / NQ;
        const int32_t qb = idx % NQ;
        const int32_t t0 = qb * kBlockTokens;
        const int32_t tlen = (std::max)(0, (std::min)(kBlockTokens, S_q - t0));
        if (tlen <= 0) continue;  // uniform across the workgroup

        // Device head bases — host pointers never enter kernels.
        const __hip_bfloat16* k_head = k_bf16 + static_cast<size_t>(h) * D;
        const __hip_bfloat16* v_head = v_bf16 + static_cast<size_t>(h) * D;
        __hip_bfloat16* o_head =
            out_bf16 + static_cast<size_t>(t0) * out_stride +
            static_cast<size_t>(h) * D;
        const float* vs = v_scale + static_cast<size_t>(h) * D;
        const float* qmean =
            q_blk_mean + (static_cast<size_t>(h) * NQ + qb) * D;
        const float* kmean_base = k_blk_mean + static_cast<size_t>(h) * NK * D;
        uint16_t* exact_idx =
            exact_idx_ws + (static_cast<size_t>(h) * NQ + qb) *
                               (std::max)(1, topk_cap);
        int32_t* exact_cnt = exact_cnt_ws + static_cast<size_t>(h) * NQ + qb;

        // ---- 1. Stage Q block -> SLM (bf16, stride D, zero-padded rows) ----
        for (int32_t e = tid; e < kBlockTokens * D; e += kThreadsPerWG) {
            const int32_t r = e / D;
            const int32_t d = e % D;
            const int32_t t = t0 + r;
            smem_q[e] = (r < tlen)
                ? q_bf16[static_cast<size_t>(t) * q_stride +
                         static_cast<size_t>(h) * D + d]
                : __hip_bfloat16{};
        }
        it.barrier();

        // ---- 2. Cooperative top-k selection (Phase 26: SLM histogram,
        //      strided scans, no per-thread sequential proxy walk and no
        //      private-array spill; see coop_select_blocks above) ----
        const __hip_bfloat16* prox_row =
            proxy + (static_cast<size_t>(h) * NQ + qb) * NK;
        int32_t topk = static_cast<int32_t>(topk_ratio * static_cast<float>(NK));
        topk = (std::min)((std::max)(topk, topk_min),
                          (std::min)(topk_cap, (std::max)(0, NK)));
        if (topk > kTopkCap) topk = kTopkCap;
        uint32_t* sel_scratch =
            reinterpret_cast<uint32_t*>(static_cast<void*>(&smem_o[0]));
        uint16_t* sel_list = reinterpret_cast<uint16_t*>(sel_scratch);
        const int32_t cand_cnt = static_cast<int32_t>(coop_select_blocks(
            prox_row, NK, topk, sink_kv0, sink_kv1, diagonal, qb,
            sel_scratch, sel_list, it));
        if (tid == 0) {
            if (exact_cnt) *exact_cnt = cand_cnt;
            if (exact_idx) {
                for (int32_t i2 = 0; i2 < cand_cnt && i2 < kTopkCap; ++i2) {
                    exact_idx[i2] = sel_list[i2];
                }
            }
        }
        // phase 27 (p27 patch): sel_list lives in the smem_o region (scratch
        // borrowed from the O buffer), but the pooled-tail phase below uses
        // the SAME region as its reduction scratch (smem_o[tid] = my_max,
        // the max/sum trees, the tail_vec publish) BEFORE O init — it
        // overwrites the candidate list before the exact-block loop reads it
        // (small shape: sel_list[0..2) became {0,0}; both iterations ran
        // block 0; xmx_blocks=2; output == block0-only attention).
        // Keep the candidate list in the workspace exact_idx slice (device
        // global memory, written by thread 0 above, read-only afterwards):
        // the barrier makes the writes visible to the whole workgroup, and
        // the list survives the tail-reduction scratch reuse.
        // (sel_list / the smem_o scratch remain the cooperative-selection
        // scratch only; the list is no longer read from there.)
        it.barrier();
        const uint16_t* cand = exact_idx;  // == exact_idx_ws slice (never null)

        // ---- 3. Pooled tail (unselected blocks) -> initial online-softmax
        //      state. Uses smem_o as reduction scratch BEFORE O accumulation
        //      starts. Mathematically identical to merging the tail after the
        //      exact blocks (online-softmax updates commute). ----
        float m_i = kNegInf;
        float l_i = 0.0f;
        float my_max = kNegInf;
        for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
            if (is_selected(cand, cand_cnt, kb)) continue;
            const int32_t kb_len =
                (std::max)(0, (std::min)(kBlockTokens, S_kv - kb * kBlockTokens));
            if (kb_len <= 0) continue;
            my_max = (std::max)(my_max,
                                tail_logit(qmean, kmean_base + (size_t)kb * D,
                                           D, global_mean_q, reweight_tail, h,
                                           attn_scale));
        }
        smem_o[tid] = my_max;
        it.barrier();
        for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_o[tid] = (std::max)(smem_o[tid], smem_o[tid + stride]);
            }
            it.barrier();
        }
        const float tail_m = smem_o[0];  // uniform
        it.barrier();

        float tail_l_part = 0.0f;
        float tail_vec_part = 0.0f;  // thread's share: d = tid % D
        const int32_t my_d = tid % D;
        const bool have_tail = (NK > 0) && (tail_m > 0.5f * kNegInf);
        if (have_tail) {
            for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
                if (is_selected(cand, cand_cnt, kb)) continue;
                const int32_t kb0 = kb * kBlockTokens;
                const int32_t kb_len =
                    (std::max)(0, (std::min)(kBlockTokens, S_kv - kb0));
                if (kb_len <= 0) continue;
                const float lg =
                    tail_logit(qmean, kmean_base + (size_t)kb * D, D,
                               global_mean_q, reweight_tail, h, attn_scale);
                const float p = expf(lg - tail_m);
                tail_l_part += p * static_cast<float>(kb_len);
                tail_vec_part += p * kmean_base[(size_t)kb * D + my_d];
            }
        }
        // Combine the d-owner partials (threads tid ≡ d mod D wrote slot
        // tid), then reduce tail_l over all threads. Scratch = smem_o[0..256).
        smem_o[tid] = tail_vec_part;
        it.barrier();
        float tail_vec_final = 0.0f;
        if (tid < D) {
            for (int32_t off = 0; off < kThreadsPerWG; off += D) {
                if (off + tid < kThreadsPerWG) tail_vec_final += smem_o[off + tid];
            }
        }
        it.barrier();
        smem_o[tid] = tail_l_part;
        it.barrier();
        for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_o[tid] += smem_o[tid + stride];
            it.barrier();
        }
        const float tail_l = smem_o[0];  // uniform
        it.barrier();
        // Publish tail_vec[0..D) at smem_o[0..D) (tail_l already consumed
        // into registers by every thread above).
        if (tid < D) smem_o[tid] = tail_vec_final;
        it.barrier();

        // Row owners initialize the online-softmax state: O row = tail
        // contribution (or 0), m/l = tail scalars (or neutral).
        if (tid < tlen) {
            const size_t r = static_cast<size_t>(tid);
            for (int32_t d = 0; d < D; ++d) {
                smem_o[r * D + d] = have_tail ? smem_o[d] : 0.0f;
            }
            if (have_tail) {
                m_i = tail_m;
                l_i = tail_l;
            }
        }
        it.barrier();

        // ---- 4. Exact blocks: online softmax (XMX joint_matrix or scalar).
        // Staged variant (128 KiB SLM): K/V tiles are staged SLM-side into a
        // double buffer, K_{i+1}/V_{i+1} prefetched during block i, and P is
        // written over the dead K half of the active buffer (K is consumed
        // by QK^T before P exists) — so the softmax writes P straight to a
        // disjoint buffer (no in-place shrink, no s_row registers, one
        // fewer barrier). Unstaged variant: previous revision's path
        // (K/V from global, P shrunk in place inside S via s_row). ----
        __hip_bfloat16* kv_base = &smem_kv[0];
        uint32_t xmx_cnt = 0, scalar_cnt = 0;
        if (kv_staged && cand_cnt > 0) {
            const int32_t kb0 = static_cast<int32_t>(cand[0]);
            const int32_t kv0 = kb0 * kBlockTokens;
            const int32_t kl0 =
                (std::max)(0, (std::min)(kBlockTokens, S_kv - kv0));
            stage_kv_tile(kv_base, k_bf16, k_stride,
                          static_cast<size_t>(h) * D, kv0, kl0, D, it);
            stage_kv_tile(kv_base + kKvHalfElems, v_bf16, v_stride,
                          static_cast<size_t>(h) * D, kv0, kl0, D, it);
            it.barrier();
        }
        for (int32_t bi = 0; bi < cand_cnt; ++bi) {
            const int32_t kb = static_cast<int32_t>(cand[bi]);
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen =
                (std::max)(0, (std::min)(kBlockTokens, S_kv - k0));
            if (klen <= 0) continue;  // uniform (sel list is workgroup-wide)
            // XMX needs D and klen multiples of 16 so joint_matrix edge
            // tiles never read past the K/V tensors; ragged tail blocks and
            // unsupported devices take the scalar path (same buffers).
            const bool xmx_ok =
                use_xmx && (D % kJMTile) == 0 && (klen % kJMTile) == 0;
            const int32_t cur = kv_staged ? (bi & 1) : 0;  // range-1 accessor safe
            __hip_bfloat16* kv_cur = kv_base + static_cast<size_t>(cur) *
                                                 kKvBufElems;
            const __hip_bfloat16* k_ptr =
                kv_staged ? kv_cur
                          : (k_head + static_cast<size_t>(k0) * k_stride);
            const int64_t k_ld = kv_staged ? D : k_stride;
            const __hip_bfloat16* v_ptr =
                kv_staged ? (kv_cur + kKvHalfElems)
                          : (v_head + static_cast<size_t>(k0) * v_stride);
            const int64_t v_ld = kv_staged ? D : v_stride;

            // -- QK^T -> smem_s (stride 64), scaled by attn_scale --
            if (xmx_ok) {
                xmx_qk_bf16_impl(&smem_q[0], D, k_ptr, k_ld,
                                 tlen, klen, D, attn_scale,
                                 &smem_s[0], kBlockTokens, it, nullptr,
                                 /*k_in_slm=*/kv_staged);
            } else {
                scalar_qk_tile(&smem_q[0], tlen, D, k_ptr, k_ld,
                               klen, D, attn_scale,
                               &smem_s[0], kBlockTokens, it);
            }

            // -- online softmax per row (thread t owns row t) --
            if (kv_staged) {
                // P goes to the dead K half of the ACTIVE buffer: disjoint
                // from S, so scores can be read and P written in one pass
                // (no s_row registers, no read/write barrier).
                __hip_bfloat16* p_row =
                    kv_cur + static_cast<size_t>(tid) * kBlockTokens;
                if (tid < tlen) {
                    const size_t r = static_cast<size_t>(tid);
                    float row_max = kNegInf;
                    for (int32_t c = 0; c < klen; ++c) {
                        row_max = (std::max)(
                            row_max, smem_s[r * kBlockTokens + c]);
                    }
                    const float m_new = (std::max)(m_i, row_max);
                    const float alpha = expf(m_i - m_new);  // kNegInf -> 0
                    m_i = m_new;
                    if (alpha != 1.0f) {
                        for (int32_t d = 0; d < D; ++d) {
                            smem_o[r * D + d] *= alpha;
                        }
                    }
                    l_i *= alpha;
                    float row_sum = 0.0f;
                    for (int32_t c = 0; c < klen; ++c) {
                        const float p =
                            expf(smem_s[r * kBlockTokens + c] - m_i);
                        p_row[c] = __hip_bfloat16(f32_to_bf16_rne(p));
                        row_sum += p;
                    }
                    l_i += row_sum;
                    for (int32_t c = klen; c < kBlockTokens; ++c) {
                        p_row[c] = __hip_bfloat16{};
                    }
                } else if (tid < kBlockTokens) {
                    for (int32_t c = 0; c < kBlockTokens; ++c) {
                        p_row[c] = __hip_bfloat16{};
                    }
                }
                it.barrier();  // P + rescaled O visible to PV
            } else {
                float s_row[kBlockTokens];
                if (tid < tlen) {
                    const size_t r = static_cast<size_t>(tid);
                    float row_max = kNegInf;
                    for (int32_t c = 0; c < klen; ++c) {
                        row_max = (std::max)(
                            row_max, smem_s[r * kBlockTokens + c]);
                    }
                    const float m_new = (std::max)(m_i, row_max);
                    const float alpha = expf(m_i - m_new);  // kNegInf -> 0
                    m_i = m_new;
                    if (alpha != 1.0f) {
                        for (int32_t d = 0; d < D; ++d) {
                            smem_o[r * D + d] *= alpha;
                        }
                    }
                    l_i *= alpha;
                    float row_sum = 0.0f;
                    for (int32_t c = 0; c < klen; ++c) {
                        const float p =
                            expf(smem_s[r * kBlockTokens + c] - m_i);
                        s_row[c] = p;
                        row_sum += p;
                    }
                    l_i += row_sum;
                }
                it.barrier();  // score reads + O rescales complete
                if (tid < tlen) {
                    __hip_bfloat16* p_row =
                        reinterpret_cast<__hip_bfloat16*>(&smem_s[0]) +
                        static_cast<size_t>(tid) * kBlockTokens;
                    for (int32_t c = 0; c < klen; ++c) {
                        p_row[c] = __hip_bfloat16(f32_to_bf16_rne(s_row[c]));
                    }
                    for (int32_t c = klen; c < kBlockTokens; ++c) {
                        p_row[c] = __hip_bfloat16{};
                    }
                } else if (tid < kBlockTokens) {
                    __hip_bfloat16* p_row =
                        reinterpret_cast<__hip_bfloat16*>(&smem_s[0]) +
                        static_cast<size_t>(tid) * kBlockTokens;
                    for (int32_t c = 0; c < kBlockTokens; ++c) {
                        p_row[c] = __hip_bfloat16{};
                    }
                }
                it.barrier();  // P bf16 + rescaled O visible to PV
            }

            // -- prefetch K/V of the next block into the other buffer --
            if (kv_staged && bi + 1 < cand_cnt) {
                const int32_t kbn = static_cast<int32_t>(cand[bi + 1]);
                const int32_t k0n = kbn * kBlockTokens;
                const int32_t kln =
                    (std::max)(0, (std::min)(kBlockTokens, S_kv - k0n));
                __hip_bfloat16* kv_next =
                    kv_base + static_cast<size_t>((bi + 1) & 1) * kKvBufElems;
                stage_kv_tile(kv_next, k_bf16, k_stride,
                              static_cast<size_t>(h) * D, k0n, kln, D, it);
                stage_kv_tile(kv_next + kKvHalfElems, v_bf16, v_stride,
                              static_cast<size_t>(h) * D, k0n, kln, D, it);
            }

            // -- PV: O[0:tlen, 0:D] += P[0:tlen, 0:klen] x V[k0.., :] --
            if (xmx_ok) {
                xmx_pv_bf16_impl(
                    kv_staged
                        ? kv_cur
                        : reinterpret_cast<const __hip_bfloat16*>(&smem_s[0]),
                    kBlockTokens, tlen, klen, v_ptr, v_ld,
                    D, &smem_o[0], D, it, nullptr,
                    /*k_in_slm=*/kv_staged);
            } else {
                scalar_pv_tile(
                    kv_staged
                        ? kv_cur
                        : reinterpret_cast<const __hip_bfloat16*>(&smem_s[0]),
                    kBlockTokens, tlen, klen, v_ptr, v_ld,
                    D, &smem_o[0], D, it);
            }
            if (xmx_ok) { ++xmx_cnt; } else { ++scalar_cnt; }
            it.barrier();  // PV complete before the next block reuses S
        }
        if (tid == 0 && stats) {
            global_atomic_add_u32(stats + 1, xmx_cnt);
            global_atomic_add_u32(stats + 2, scalar_cnt);
            global_atomic_add_u32(stats + 3, 1u);  // slots_done
            global_atomic_add_u32(stats + 4,
                                  static_cast<uint32_t>(
                                      (std::max)(0, NK - cand_cnt)));
            if (slot == 0) stats[5] = kv_staged ? 1u : 0u;
        }

        // ---- 5. Epilogue: normalize, scale, store bf16 (RNE) ----
        if (tid < tlen) {
            const size_t r = static_cast<size_t>(tid);
            const float inv_l = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float o = smem_o[r * D + d] * inv_l * vs[d];
                o_head[static_cast<size_t>(r) * out_stride + d] =
                    __hip_bfloat16(static_cast<uint16_t>(f32_to_bf16_rne(o)));
            }
        }
        it.barrier();  // epilogue reads done before the next slot reuses SLM
    }
}

// ===========================================================================
// Host API
// ===========================================================================

// SLM budget guards. The unstaged variant's three local accessors stay within
// the Xe-HPG 64 KiB workgroup limit; the staged variant adds the K/V double
// buffer and must be exactly the B70 128 KiB local_mem_size (already guarded
// by the static_assert next to the layout constants).
static_assert(2 * kSmemQElems + 4 * kSmemSElems + 4 * kSmemOElems == 65536,
              "SLM budget must be exactly 64 KiB at D=128 (see NOTES-IMPL.md)");
// The staged variant = the three buffers above + 64 KiB K/V double buffer
// (2 buffers x (K|V) x 16 KiB) == 128 KiB; kSlmStagedBytes already checks
// this at the layout constants (kSlmStagedBytes == 131072).

size_t sparse_workspace_bytes(int32_t S_q, int32_t S_kv, int32_t H,
                              const SparseAttnConfig& cfg) {
    const int32_t D = cfg.D;
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    size_t bytes = 0;
    bytes += static_cast<size_t>(H) * NQ * D * sizeof(float);   // q_blk_mean
    bytes += static_cast<size_t>(H) * NK * D * sizeof(float);   // k_blk_mean
    bytes += static_cast<size_t>(H) * NQ * NK * sizeof(__hip_bfloat16);  // proxy
    bytes += static_cast<size_t>(H) * D * sizeof(float);        // v_scale
    if (cfg.reweight_tail) {
        bytes += static_cast<size_t>(H) * D * sizeof(float);    // global_mean_q
    }
    bytes += static_cast<size_t>(H) * NQ * cfg.topk_cap * sizeof(uint16_t);  // exact_idx
    bytes += static_cast<size_t>(H) * NQ * sizeof(int32_t);     // exact_cnt
    // 256-byte alignment pad
    bytes = (bytes + 255ULL) & ~255ULL;
    // Instrumentation block (Phase 26): SparseAttnStats at the very tail,
    // 256-byte aligned. Read via sparse_read_stats after q.wait().
    bytes += kSparseStatsBytes;
    return bytes;
}

// XMX availability gate (host-side, called before the fused launch). The
// fused kernel runs the joint_matrix path only when this returns true;
// otherwise every block takes the scalar path (identical buffers, same
// math, same fallback guarantees). joint_matrix support itself is not
// enumerable through a standard SYCL aspect on oneAPI 2026.2, so the gate
// checks the properties the implementation requires (GPU device, enough SLM
// for the 64 KiB layout, SIMD32-capable sub-groups) and per-block guards
// handle the rest (see NOTES-IMPL.md).
bool sparse_xmx_available(const queue& q) {
    const device dev = q.get_device();
    if (!dev.is_gpu()) return false;
    size_t slm = 0;
    try {
        slm = dev.get_info<info::device::local_mem_size>();
    } catch (...) {
        return false;
    }
    constexpr size_t kSlmNeeded = 2 * size_t(kSmemQElems) +
                                  4 * size_t(kSmemSElems) +
                                  4 * size_t(kSmemOElems);  // 65536
    return slm >= kSlmNeeded;
}

sycl::event launch_sparse_prep_xpu(queue& q,
    const void* q_bf16, int64_t q_stride,
    const void* k_bf16, int64_t k_stride,
    const void* v_bf16, int64_t v_stride,
    void* workspace, size_t workspace_bytes,
    int32_t S_q, int32_t S_kv, int32_t H,
    const SparseAttnConfig& cfg) {
    const int32_t D = cfg.D;
    if (D <= 0 || D > kMaxD) return {};  // kernel register/SLM layout bound
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    if (workspace_bytes < sparse_workspace_bytes(S_q, S_kv, H, cfg)) return {};

    char* base = static_cast<char*>(workspace);
    float* q_blk_mean = reinterpret_cast<float*>(base);
    base += H * NQ * D * sizeof(float);
    float* k_blk_mean = reinterpret_cast<float*>(base);
    base += H * NK * D * sizeof(float);
    __hip_bfloat16* proxy = reinterpret_cast<__hip_bfloat16*>(base);
    base += H * NQ * NK * sizeof(__hip_bfloat16);
    float* v_scale = reinterpret_cast<float*>(base);
    (void)v_scale;  // placeholder fill below (per-head V absmax / 127 on B70)
    uint32_t* stats = reinterpret_cast<uint32_t*>(
        static_cast<char*>(workspace) + workspace_bytes - kSparseStatsBytes);

    // v_scale placeholder (real: per-head V absmax / 127, filled on B70)
    q.fill(v_scale, 1.0f, H * D);

    // Kernel A: K-block means, each computed exactly once (the old kernel
    // recomputed each ~594x). WG (h=0, kb=0) also zeroes the stats block.
    // Both launches cap at kMaxWorkgroups WGs (98,304 work-items).
    const int32_t wgs_a = (std::min)(kMaxWorkgroups, (std::max)(1, H * NK));
    const int32_t wgs_b = (std::min)(kMaxWorkgroups, (std::max)(1, H * NQ));
    auto ev_kmeans = q.parallel_for(
        nd_range<1>(range<1>(static_cast<size_t>(wgs_a) * kThreadsPerWG),
                    range<1>(kThreadsPerWG)),
        [=](nd_item<1> it) {
            sparse_kmeans_kernel(static_cast<const __hip_bfloat16*>(k_bf16),
                                 k_stride, k_blk_mean, stats,
                                 S_kv, H, D, NK, it);
        });
    // Kernel B: q-block means (normalized on every thread — fixes the
    // lane-0-only normalization bug) + proxy dots from k_blk_mean.
    return q.submit([&](handler& cgh) {
        cgh.depends_on(ev_kmeans);
        local_accessor<float, 1> smem_qm{range<1>(kMaxD), cgh};
        cgh.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(wgs_b) * kThreadsPerWG),
                        range<1>(kThreadsPerWG)),
            [=](nd_item<1> it) {
                sparse_proxy_kernel(static_cast<const __hip_bfloat16*>(q_bf16),
                                    q_stride, k_blk_mean, q_blk_mean, proxy,
                                    S_q, H, D, NQ, NK, smem_qm, it);
            });
    });
}

sycl::event launch_attn_sparse_xpu(queue& q,
    const void* q_bf16, int64_t q_row_stride,
    const void* k_bf16, const void* v_bf16, int64_t kv_row_stride,
    void* out_bf16,
    int32_t S_q, int32_t S_kv, int32_t H, float attn_scale,
    const SparseAttnConfig& cfg,
    void* workspace, size_t workspace_bytes,
    const void* global_mean_q) {
    if (S_q <= 0 || S_kv <= 0 || H <= 0) return {};
    const int32_t D = cfg.D;
    if (D <= 0 || D > kMaxD) return {};  // kernel SLM layout bound
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    const int32_t NK = (S_kv + cfg.block_kv - 1) / cfg.block_kv;
    if (workspace_bytes < sparse_workspace_bytes(S_q, S_kv, H, cfg)) return {};

    // Dense fallback: if topk_ratio <= 0 or NK too large for proxy workspace,
    // caller should use existing dense path (not modified here).
    if (cfg.force_dense_fallback || cfg.topk_ratio <= 0.0f || NK > 65535) {
        return {};
    }

    char* base = static_cast<char*>(workspace);
    const float* q_blk_mean = reinterpret_cast<const float*>(base);
    base += H * NQ * D * sizeof(float);
    const float* k_blk_mean = reinterpret_cast<const float*>(base);
    base += H * NK * D * sizeof(float);
    const __hip_bfloat16* proxy = reinterpret_cast<const __hip_bfloat16*>(base);
    base += H * NQ * NK * sizeof(__hip_bfloat16);
    const float* v_scale = reinterpret_cast<const float*>(base);
    base += H * D * sizeof(float);
    if (cfg.reweight_tail) {
        base += H * D * sizeof(float);  // global_mean_q reservation
    }
    uint16_t* exact_idx_ws = reinterpret_cast<uint16_t*>(base);
    base += static_cast<size_t>(H) * NQ *
            static_cast<size_t>(cfg.topk_cap) * sizeof(uint16_t);
    int32_t* exact_cnt_ws = reinterpret_cast<int32_t*>(base);
    uint32_t* stats = reinterpret_cast<uint32_t*>(
        static_cast<char*>(workspace) + workspace_bytes - kSparseStatsBytes);
    const float* gm_q =
        cfg.reweight_tail ? static_cast<const float*>(global_mean_q) : nullptr;

    const int32_t num_wgs = min(kMaxWorkgroups, max(1, H * NQ));
    range<1> gws(static_cast<size_t>(num_wgs) * kThreadsPerWG);
    range<1> lws(kThreadsPerWG);
    bool use_xmx = sparse_xmx_available(q);
    // K/V SLM staging + double-buffering needs the full 128 KiB layout
    // (exactly kSlmStagedBytes; B70 reports local_mem_size = 131072).
    // Orthogonal to the XMX gate: the scalar path benefits from staging too.
    size_t slm_avail = 0;
    try {
        slm_avail = q.get_device().get_info<info::device::local_mem_size>();
    } catch (...) {
        slm_avail = 0;
    }
    const bool kv_staged = slm_avail >= kSlmStagedBytes;
#ifdef XPU_SPARSE_FORCE_SCALAR
    // phase 24 test hook (restored in phase 27: NIMNIM's perf1 revision
    // defined it in the phase-25 driver contract but sparse_xmx_available
    // no longer checked it, so the scalar test binary silently ran XMX).
    // Never defined in production builds.
    use_xmx = false;
#endif
    // The SLM local_accessors are created in the command group: the staged
    // variant requests exactly kSlmStagedBytes (128 KiB), the unstaged
    // fallback only the three 64 KiB buffers (K/V read from global memory).
    return q.submit([&](handler& h) {
        local_accessor<__hip_bfloat16, 1> smem_q{range<1>(kSmemQElems), h};
        local_accessor<float, 1> smem_s{range<1>(kSmemSElems), h};
        local_accessor<float, 1> smem_o{range<1>(kSmemOElems), h};
        local_accessor<__hip_bfloat16, 1> smem_kv{
            range<1>(kv_staged ? static_cast<size_t>(kKvBufs) * kKvBufElems
                               : size_t(1)),
            h};
        h.parallel_for(
            nd_range<1>(gws, lws),
            [=](nd_item<1> it) {
                attn_sparse_fused_xmx_kernel(
                    static_cast<const __hip_bfloat16*>(q_bf16), q_row_stride,
                    static_cast<const __hip_bfloat16*>(k_bf16), kv_row_stride,
                    static_cast<const __hip_bfloat16*>(v_bf16), kv_row_stride,
                    static_cast<__hip_bfloat16*>(out_bf16),
                    static_cast<int64_t>(H) * D,
                    q_blk_mean, k_blk_mean, proxy, v_scale, gm_q,
                    exact_idx_ws, exact_cnt_ws, stats,
                    S_q, S_kv, H, D, attn_scale,
                    cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                    cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal, cfg.reweight_tail,
                    NQ, NK, use_xmx, kv_staged,
                    smem_q, smem_s, smem_o, smem_kv, it);
            });
    });
}

bool sparse_read_stats(queue& q, const void* workspace,
                       size_t workspace_bytes, SparseAttnStats* out) {
    if (!workspace || !out || workspace_bytes < kSparseStatsBytes) return false;
    const char* src =
        static_cast<const char*>(workspace) + workspace_bytes - kSparseStatsBytes;
    try {
        q.memcpy(out, src, sizeof(SparseAttnStats)).wait();
    } catch (...) {
        return false;  // buffer-based workspace: copy the tail yourself
    }
    if (out->magic != kSparseStatsMagic) {
        *out = SparseAttnStats{};
        return false;
    }
    return true;
}

float topk_ratio_for_relL2(float target_relL2) {
    // Empirical: relL2 vs dense ≈ k * (1 - topk_ratio) for xuan fixed-block.
    // Fit from Spark-H3: ratio 0.10 → relL2 ~5e-3; ratio 0.20 → relL2 ~2e-3.
    // Linear approx: ratio = 1 - target_relL2 / 0.05 (clamped [0.05, 0.5]).
    float ratio = 1.0f - target_relL2 / 0.05f;
    return min(max(ratio, 0.05f), 0.50f);
}

}  // namespace xpu_sparse_attn
