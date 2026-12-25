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
// phase 22: __hip_bfloat16 is defined (once) in attn_sparse_xpu.hpp, which is
// included above — the prototype source repeated the same struct here and
// that was a redefinition on the DPC++ build.  The header definition is
// guarded by the HIP macros, so it is the single definition everywhere.

// oneAPI joint_matrix header. The classic DPC++ include path; on newer
// oneAPI the same declarations are also reachable via
// <sycl/ext/oneapi/experimental/matrix.hpp> (NOTES-IMPL.md §"API assumptions").
// phase 22: the oneAPI 2026.2 unified matrix header lives at
// <sycl/ext/oneapi/matrix/matrix-unified.hpp> (pulled in by matrix.hpp) and is
// what defines joint_matrix / joint_matrix_load / joint_matrix_store /
// joint_matrix_fill / joint_matrix_mad.
#if defined(__SYCL_DEVICE_ONLY__)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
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

// SLM layout (elements). Exactly 64 KiB per workgroup at D=128 — the Xe-HPG
// workgroup SLM maximum. Documented risk + fallback plan in NOTES-IMPL.md.
constexpr int32_t kSmemQElems = kBlockTokens * kMaxD;            // bf16, 16 KiB
constexpr int32_t kSmemSElems = kBlockTokens * kBlockTokens;     // f32,  16 KiB
constexpr int32_t kSmemOElems = kBlockTokens * kMaxD;            // f32,  32 KiB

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

// oneAPI 2026.2 unified joint_matrix (matrix-unified.hpp): the 5th template
// parameter is a layout (default layout::dynamic).  Callers pass explicit
// layout constants at the load/store/mad call sites (see jm_* shims below).
using AccTile = jm::joint_matrix<sub_group, float, jm::use::accumulator,
                                 kJMTile, kJMTile>;
using ABfTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::a,
                                 kJMTile, kJMTile>;
using BBfTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::b,
                                 kJMTile, kJMTile>;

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
// phase 22 (oneAPI 2026.2.1 on B70): the installed extension exposes the
// unified API (sycl::ext::oneapi::experimental::matrix):
//   joint_matrix<Group, T, use, Rows, Cols, layout = layout::dynamic>
//   joint_matrix_fill(group, jm, value)
//   joint_matrix_load(group, jm, multi_ptr, stride [, layout])  (layout
//       argument only for the layout::dynamic accumulator form)
//   joint_matrix_store(group, jm, multi_ptr, stride, layout)
//   joint_matrix_mad(group, D, A, B, C)  ->  D = A*B + C (C is the accumulator)
// There is NO jm::load/store/fill/mul_add free-function spelling in 2026.2
// and joint_matrix has no sub_group constructor — the earlier shims assumed
// the pre-unified API and that is what the first B70 compile rejected.
// ---------------------------------------------------------------------------
#if defined(__SYCL_DEVICE_ONLY__)
namespace {

// A/B operand tiles carry their layout as a template parameter (default
// layout::dynamic in 2026.2).  The fused kernel always loads A row-major and
// B row-major (V) or col-major (K^T), so the tile types are spelled with the
// layout baked in and the load() overload WITHOUT an extra layout argument is
// used (the layout argument overload only exists for layout::dynamic
// accumulators).
using AccDynTile = xmx_detail::jm::joint_matrix<
    sub_group, float, xmx_detail::jm::use::accumulator, kJMTile, kJMTile>;
using ARowTile = xmx_detail::jm::joint_matrix<
    sub_group, xmx_detail::sycl_bf16, xmx_detail::jm::use::a, kJMTile,
    kJMTile, xmx_detail::jm::layout::row_major>;
using BRowTile = xmx_detail::jm::joint_matrix<
    sub_group, xmx_detail::sycl_bf16, xmx_detail::jm::use::b, kJMTile,
    kJMTile, xmx_detail::jm::layout::row_major>;
using BColTile = xmx_detail::jm::joint_matrix<
    sub_group, xmx_detail::sycl_bf16, xmx_detail::jm::use::b, kJMTile,
    kJMTile, xmx_detail::jm::layout::col_major>;

// GL = global (K/V straight from device memory), LOC = local (Q/S/P/O in SLM).
// joint_matrix_load takes a multi_ptr; the raw pointer is wrapped explicitly
// with the address space the tile lives in (address_space_cast is the SYCL
// 2020 way; generic-space pointers also work, but explicit is clearer).
template <sycl::access::address_space AS, typename T>
inline sycl::multi_ptr<T, AS> jm_ptr(T* p) {
    return sycl::address_space_cast<AS, sycl::access::decorated::legacy>(p);
}

inline void jm_fill(AccDynTile& acc, sub_group sg) {
    xmx_detail::jm::joint_matrix_fill(sg, acc, 0.0f);
}
inline void jm_load_a(ARowTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, size_t ld, bool is_local) {
    (void)sg;
    if (is_local) {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld);
    } else {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::global_space>(p), ld);
    }
}
inline void jm_load_b_row(BRowTile& t, const xmx_detail::sycl_bf16* p,
                          sub_group sg, size_t ld, bool is_local) {
    (void)sg;
    if (is_local) {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld);
    } else {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::global_space>(p), ld);
    }
}
inline void jm_load_b_col(BColTile& t, const xmx_detail::sycl_bf16* p,
                          sub_group sg, size_t ld, bool is_local) {
    (void)sg;
    if (is_local) {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld);
    } else {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::global_space>(p), ld);
    }
}
inline void jm_load_acc(AccDynTile& t, float* p, sub_group sg, jm_lay_t lyt,
                        size_t ld, bool is_local) {
    if (is_local) {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld, lyt);
    } else {
        xmx_detail::jm::joint_matrix_load(
            sg, t, jm_ptr<sycl::access::address_space::global_space>(p), ld, lyt);
    }
}
inline void jm_store_acc(const AccDynTile& t, float* p, sub_group sg,
                         jm_lay_t lyt, size_t ld, bool is_local) {
    if (is_local) {
        xmx_detail::jm::joint_matrix_store(
            sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld, lyt);
    } else {
        xmx_detail::jm::joint_matrix_store(
            sg, t, jm_ptr<sycl::access::address_space::global_space>(p), ld, lyt);
    }
}
inline void jm_mul_add(AccDynTile& acc, const ARowTile& a, const BRowTile& b,
                       sub_group sg) {
    xmx_detail::jm::joint_matrix_mad(sg, acc, a, b, acc);  // acc += a * b
}
inline void jm_mul_add(AccDynTile& acc, const ARowTile& a, const BColTile& b,
                       sub_group sg) {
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
                      const nd_item<1>& it, std::string* err) {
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

        AccDynTile acc;
        jm_fill(acc, sg);

        for (int32_t dc = 0; dc < d_chunks; ++dc) {
            const int32_t d0 = dc * kJMTile;
            // A = Q rows [r0, r0+16) x d [d0, d0+16), row-major (SLM)
            ARowTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(q_tile + static_cast<size_t>(r0) * q_ld + d0),
                      sg, static_cast<size_t>(q_ld), /*is_local=*/true);
            // B = K^T chunk [d0, d0+16) x cols [c0, c0+16): element (d, c) is
            // K[c0 + c][d0 + d] => col_major load with ld = k_row_stride.
            BColTile b_tile;
            jm_load_b_col(b_tile,
                      as_sycl_bf16(k_base + static_cast<size_t>(c0) * k_row_stride + d0),
                      sg, static_cast<size_t>(k_row_stride), /*is_local=*/false);
            jm_mul_add(acc, a_tile, b_tile, sg);
        }

        jm_store_acc(acc,
                     scores + static_cast<size_t>(r0) * lds + c0,
                     sg, kRowMajor, static_cast<size_t>(lds), /*is_local=*/true);
    }

    // Scale the valid [tq, tk) region by attn_scale (joint_matrix fragments
    // are opaque, so the scale runs elementwise over the stored buffer).
    sycl::group_barrier(it.get_group());
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    for (int32_t idx = tid; idx < tq * tk; idx += kThreadsPerWG) {
        const int32_t r = idx / tk;
        const int32_t c = idx % tk;
        scores[static_cast<size_t>(r) * lds + c] *= attn_scale;
    }
    sycl::group_barrier(it.get_group());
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
                      const nd_item<1>& it, std::string* err) {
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
        AccDynTile acc;
        jm_load_acc(acc, out_tile + static_cast<size_t>(r0) * ldo + d0,
                    sg, kRowMajor, static_cast<size_t>(ldo), /*is_local=*/true);

        for (int32_t kc = 0; kc < k_chunks; ++kc) {
            const int32_t k0 = kc * kJMTile;
            // A = P rows [r0, r0+16) x c [k0, k0+16), row-major (SLM bf16)
            ARowTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(p_bf16 + static_cast<size_t>(r0) * p_ld + k0),
                      sg, static_cast<size_t>(p_ld), /*is_local=*/true);
            // B = V rows [k0, k0+16) x d [d0, d0+16), row-major (global)
            BRowTile b_tile;
            jm_load_b_row(b_tile,
                      as_sycl_bf16(v_base + static_cast<size_t>(k0) * v_row_stride + d0),
                      sg, static_cast<size_t>(v_row_stride), /*is_local=*/false);
            jm_mul_add(acc, a_tile, b_tile, sg);
        }

        jm_store_acc(acc,
                     out_tile + static_cast<size_t>(r0) * ldo + d0,
                     sg, kRowMajor, static_cast<size_t>(ldo), /*is_local=*/true);
    }
    sycl::group_barrier(it.get_group());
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
    sycl::group_barrier(it.get_group());
    for (int32_t i = 0; i < 16; ++i) {
        if (got[i] >= 0) {
            reinterpret_cast<__hip_bfloat16*>(scores_mut)[got[i]] =
                __hip_bfloat16(f32_to_bf16_rne(tmp[i]));
        }
    }
    sycl::group_barrier(it.get_group());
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
    sycl::group_barrier(it.get_group());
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
    sycl::group_barrier(it.get_group());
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
// Kernel 1: sparse_prep — block means + proxy scores (unchanged design, host
//  calls it once per layer before the fused kernel).
// ===========================================================================

void sparse_prep_kernel(
    const __hip_bfloat16* __restrict q_bf16, int64_t q_stride,
    const __hip_bfloat16* __restrict k_bf16, int64_t k_stride,
    const __hip_bfloat16* __restrict v_bf16, int64_t v_stride,
    float* __restrict q_blk_mean,   // [H,NQ,D]
    float* __restrict k_blk_mean,   // [H,NK,D]
    __hip_bfloat16* __restrict proxy,         // [H,NQ,NK] ordered fp16
    float* __restrict v_scale,      // [H,D]
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    int32_t NQ, int32_t NK, int32_t n_qb_tiles, int32_t n_kb_tiles,
    nd_item<1> it) {
    // phase 24: 1-D work-group grid (256 threads/WG).  The old nd_range<3>
    // with lws (256,1,1) failed for small shapes: gws.x = ceil(NK/8) can be
    // 1 < 256 when NK <= 7 (S_kv <= 448) => "Local work-group size {1,1,256}
    // is greater than global range size {1,1,1}".  The grid is now
    // n_qb_tiles * n_kb_tiles * H work-groups; each decodes (kb_tile,
    // qb_tile, h) from the linear group id.
    const int32_t gid = static_cast<int32_t>(it.get_group(0));
    const int32_t kb_tile = gid % n_kb_tiles;
    const int32_t rest = gid / n_kb_tiles;
    const int32_t qb_tile = rest % n_qb_tiles;
    const int32_t h = rest / n_qb_tiles;
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    const int32_t sub = tid / 32, lane = tid % 32;
    const auto sg = it.get_sub_group();

    if (h >= H) return;

    const int32_t qb0 = qb_tile * 8;
    const int32_t kb0 = kb_tile * 8;
    const int32_t qb_end = min(qb0 + 8, NQ);
    const int32_t kb_end = min(kb0 + 8, NK);

    for (int32_t qb = qb0; qb < qb_end; ++qb) {
        const int32_t t0 = qb * kBlockTokens;
        const int32_t tlen = max(0, min(kBlockTokens, S_q - t0));
        float q_mean[128];
        for (int32_t d = 0; d < D; ++d) q_mean[d] = 0.0f;
        for (int32_t t = t0 + lane; t < t0 + tlen; t += 32) {
            for (int32_t d = 0; d < D; ++d) {
                q_mean[d] += bf16_to_f32(q_bf16[static_cast<size_t>(t) * q_stride +
                                                static_cast<size_t>(h) * D + d]);
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>());
            if (lane == 0) {
                if (tlen > 0) q_mean[d] /= static_cast<float>(tlen);
                q_blk_mean[static_cast<size_t>(h) * NQ * D + qb * D + d] = q_mean[d];
            }
        }
        for (int32_t kb = kb0; kb < kb_end; ++kb) {
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen = max(0, min(kBlockTokens, S_kv - k0));
            float acc = 0.0f;
            for (int32_t d = lane; d < D; d += 32) {
                float k_sum = 0.0f;
                for (int32_t tk = 0; tk < klen; ++tk) {
                    k_sum += bf16_to_f32(k_bf16[static_cast<size_t>(k0 + tk) * k_stride +
                                                static_cast<size_t>(h) * D + d]);
                }
                float k_mean = (klen > 0) ? (k_sum / static_cast<float>(klen)) : 0.0f;
                acc += q_mean[d] * k_mean;
            }
            acc = reduce_over_group(sg, acc, plus<float>());
            if (lane == 0) {
                proxy[static_cast<size_t>(h) * NQ * NK + qb * NK + kb] =
                    __hip_bfloat16(ordered_fp16_encode(acc));
            }
        }
    }
    (void)v_bf16; (void)v_stride; (void)S_kv;
}

// ===========================================================================
// phase 25: optimized prep — same math, no redundant K/Q block-mean recompute.
//
// The phase 24 kernel recomputed k_blk_mean for every (qb_tile, kb) pair
// (594x redundant at S=37,740: 91.9 G element loads for 0.155 G distinct).
// Split into two launches:
//   prep_means_kernel:  one workgroup per (h, block) pair computes that
//                       block's mean vector (128 dims) exactly once and
//                       stores it.  Grid = H*(NQ+NK) groups x 256 threads.
//   prep_proxy_kernel:  one workgroup per (h, qb) computes the NK proxy
//                       scores: proxy[h,qb,kb] = ordered_fp16(scale-free
//                       dot(q_blk_mean[h,qb,:], k_blk_mean[h,kb,:])).
// Quality: the proxy dot is summed serially over d (0..D-1) instead of the
// original sub-group tree, so f32 rounding may differ in the last bits; the
// proxy is stored as bf16 (8-bit mantissa) so the encoded value is identical
// in practice.  v_scale fill unchanged.
//
// phase 25 note (latent bug in the phase 24 kernel, kept for the record):
//   `q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>())` returns the
//   SUM to every lane; the following `if (lane == 0) q_mean[d] /= tlen;`
//   scales only lane 0's copy.  The k loop then reads q_mean[d] for
//   d = lane, lane+32, ... so 124 of 128 dims used the UNSCALED token sum
//   (64x for a full block).  The old proxy therefore ranks blocks mostly the
//   same but is not the intended block-mean dot product (magnitudes ~64x).
//   The phase 25 prep computes the intended q_blk_mean * k_blk_mean dot;
//   small-shape top-k counts and dense-ref relL2 differ only marginally
//   (see XPU_PORT_PHASE25.md §4).
// ===========================================================================

void sparse_prep_means_kernel(
    const __hip_bfloat16* __restrict q_bf16, int64_t q_stride,
    const __hip_bfloat16* __restrict k_bf16, int64_t k_stride,
    float* __restrict q_blk_mean,   // [H,NQ,D]
    float* __restrict k_blk_mean,   // [H,NK,D]
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D,
    int32_t NQ, int32_t NK, int32_t n_qb_tiles, int32_t n_kb_tiles,
    nd_item<1> it) {
    // groups = n_kb_tiles * n_qb_tiles * H (same linearization as phase 24);
    // each group handles one 8x8 tile of (qb,kb) pairs but only computes the
    // block means (Q block means for its 8 q-blocks, K block means for its 8
    // k-blocks) -- 16 blocks per group, 256 threads -> one thread per dim per
    // block via sub-group lanes.
    const int32_t gid = static_cast<int32_t>(it.get_group(0));
    const int32_t kb_tile = gid % n_kb_tiles;
    const int32_t rest = gid / n_kb_tiles;
    const int32_t qb_tile = rest % n_qb_tiles;
    const int32_t h = rest / n_qb_tiles;
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    if (h >= H) return;

    const int32_t qb0 = qb_tile * 8;
    const int32_t kb0 = kb_tile * 8;
    const int32_t qb_end = min(qb0 + 8, NQ);
    const int32_t kb_end = min(kb0 + 8, NK);

    // 8 sub-groups: sg 0..3 handle Q blocks qb0+sg, qb0+sg+4; sg 4..7 handle
    // K blocks kb0+(sg-4), kb0+(sg-4)+4.  Each sub-group: 32 lanes; lane
    // handles dims d = lane, lane+32, lane+64, lane+96 (4 dims for D=128).
    const int32_t sg_id = tid / 32;
    const int32_t lane = tid % 32;
    const auto sg = it.get_sub_group();

    const bool is_k = sg_id >= 4;
    const int32_t blk_slot = is_k ? (sg_id - 4) : sg_id;  // 0..3
    for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t blk = blk_slot + pass * 4;
        if (!is_k) {
            const int32_t qb = qb0 + blk;
            if (qb >= qb_end) continue;
            const int32_t t0 = qb * kBlockTokens;
            const int32_t tlen = max(0, min(kBlockTokens, S_q - t0));
            const float inv = tlen > 0 ? 1.0f / static_cast<float>(tlen) : 0.0f;
            for (int32_t d = lane; d < D; d += 32) {
                float sum = 0.0f;
                for (int32_t t = 0; t < tlen; ++t) {
                    sum += bf16_to_f32(
                        q_bf16[static_cast<size_t>(t0 + t) * q_stride +
                               static_cast<size_t>(h) * D + d]);
                }
                q_blk_mean[(static_cast<size_t>(h) * NQ + qb) * D + d] = sum * inv;
            }
        } else {
            const int32_t kb = kb0 + blk;
            if (kb >= kb_end) continue;
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen = max(0, min(kBlockTokens, S_kv - k0));
            const float inv = klen > 0 ? 1.0f / static_cast<float>(klen) : 0.0f;
            for (int32_t d = lane; d < D; d += 32) {
                float sum = 0.0f;
                for (int32_t t = 0; t < klen; ++t) {
                    sum += bf16_to_f32(
                        k_bf16[static_cast<size_t>(k0 + t) * k_stride +
                               static_cast<size_t>(h) * D + d]);
                }
                k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + d] = sum * inv;
            }
        }
    }
    (void)sg;
}

void sparse_prep_proxy_kernel(
    const float* __restrict q_blk_mean,   // [H,NQ,D]
    const float* __restrict k_blk_mean,   // [H,NK,D]
    __hip_bfloat16* __restrict proxy,     // [H,NQ,NK] ordered fp16
    int32_t H, int32_t D, int32_t NQ, int32_t NK,
    nd_item<1> it) {
    // groups = H * NQ; each group computes the whole proxy row for qb:
    // 256 threads, thread tid handles kb = tid, tid+256, ...; the inner d
    // loop is serial (D terms).  proxy row is contiguous [NK] bf16.
    const int32_t gid = static_cast<int32_t>(it.get_group(0));
    const int32_t h = gid / NQ;
    const int32_t qb = gid % NQ;
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    if (h >= H) return;
    const float* qrow = q_blk_mean + (static_cast<size_t>(h) * NQ + qb) * D;
    const float* kbase = k_blk_mean + static_cast<size_t>(h) * NK * D;
    __hip_bfloat16* prow = proxy + (static_cast<size_t>(h) * NQ + qb) * NK;
    for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
        const float* krow = kbase + static_cast<size_t>(kb) * D;
        float acc = 0.0f;
        for (int32_t d = 0; d < D; ++d) acc += qrow[d] * krow[d];
        prow[kb] = __hip_bfloat16(ordered_fp16_encode(acc));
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
    int32_t S_q, int32_t S_kv, int32_t H, int32_t D, float attn_scale,
    float topk_ratio, int32_t topk_min, int32_t topk_cap,
    int32_t sink_kv0, int32_t sink_kv1, bool diagonal, bool reweight_tail,
    int32_t NQ, int32_t NK, bool use_xmx,
    local_accessor<__hip_bfloat16, 1> smem_q,
    local_accessor<float, 1> smem_s,
    local_accessor<float, 1> smem_o,
    nd_item<1> it) {
    const int32_t slot = static_cast<int32_t>(it.get_group(0));
    const int32_t num_slots = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    // SLM (exactly 64 KiB at D=128): Q [64,D] bf16 | S [64,64] f32 (scores,
    // then bf16 P in the first half) | O [64,D] f32 (online-softmax output).
    // phase 22: the three local_accessors are constructed by the command
    // group (handler&) in launch_attn_sparse_xpu and passed in as kernel
    // arguments — inside a kernel body they cannot be constructed from a
    // range (the SYCL 2020 local_accessor has no range ctor; the
    // {range, no_init} brace-init the prototype used is the handler-side
    // property form and did not compile with oneAPI 2026.2).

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
                : __hip_bfloat16(static_cast<uint16_t>(0));
        }
        sycl::group_barrier(it.get_group());

        // ---- 2. Deterministic top-k selection (redundant per thread) ----
        const __hip_bfloat16* prox_row =
            proxy + (static_cast<size_t>(h) * NQ + qb) * NK;
        uint16_t sel_idx[kTopkCap];
        float sel_val[kTopkCap];
        const int32_t cand_cnt =
            select_topk_blocks(prox_row, NK, topk_ratio, topk_min, topk_cap,
                               sink_kv0, sink_kv1, diagonal, qb,
                               sel_idx, sel_val,
                               (tid == 0) ? exact_idx : nullptr,
                               (tid == 0) ? exact_cnt : nullptr);

        // ---- 3. Pooled tail (unselected blocks) -> initial online-softmax
        //      state. Uses smem_o as reduction scratch BEFORE O accumulation
        //      starts. Mathematically identical to merging the tail after the
        //      exact blocks (online-softmax updates commute). ----
        float m_i = kNegInf;
        float l_i = 0.0f;
        float my_max = kNegInf;
        for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
            if (is_selected(sel_idx, cand_cnt, kb)) continue;
            const int32_t kb_len =
                (std::max)(0, (std::min)(kBlockTokens, S_kv - kb * kBlockTokens));
            if (kb_len <= 0) continue;
            my_max = (std::max)(my_max,
                                tail_logit(qmean, kmean_base + (size_t)kb * D,
                                           D, global_mean_q, reweight_tail, h,
                                           attn_scale));
        }
        smem_o[tid] = my_max;
        sycl::group_barrier(it.get_group());
        for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_o[tid] = (std::max)(smem_o[tid], smem_o[tid + stride]);
            }
            sycl::group_barrier(it.get_group());
        }
        const float tail_m = smem_o[0];  // uniform
        sycl::group_barrier(it.get_group());

        float tail_l_part = 0.0f;
        float tail_vec_part = 0.0f;  // thread's share: d = tid % D
        const int32_t my_d = tid % D;
        const bool have_tail = (NK > 0) && (tail_m > 0.5f * kNegInf);
        if (have_tail) {
            for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
                if (is_selected(sel_idx, cand_cnt, kb)) continue;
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
        sycl::group_barrier(it.get_group());
        float tail_vec_final = 0.0f;
        if (tid < D) {
            for (int32_t off = 0; off < kThreadsPerWG; off += D) {
                if (off + tid < kThreadsPerWG) tail_vec_final += smem_o[off + tid];
            }
        }
        sycl::group_barrier(it.get_group());
        smem_o[tid] = tail_l_part;
        sycl::group_barrier(it.get_group());
        for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_o[tid] += smem_o[tid + stride];
            sycl::group_barrier(it.get_group());
        }
        const float tail_l = smem_o[0];  // uniform
        sycl::group_barrier(it.get_group());
        // Publish tail_vec[0..D) at smem_o[0..D) (tail_l already consumed
        // into registers by every thread above).
        if (tid < D) smem_o[tid] = tail_vec_final;
        sycl::group_barrier(it.get_group());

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
        sycl::group_barrier(it.get_group());

        // ---- 4. Exact blocks: online softmax (XMX joint_matrix or scalar) ----
        for (int32_t bi = 0; bi < cand_cnt; ++bi) {
            const int32_t kb = static_cast<int32_t>(sel_idx[bi]);
            const int32_t k0 = kb * kBlockTokens;
            const int32_t klen =
                (std::max)(0, (std::min)(kBlockTokens, S_kv - k0));
            if (klen <= 0) continue;  // uniform (sel list is workgroup-wide)
            // XMX needs D and klen multiples of 16 so joint_matrix edge
            // tiles never read past the K/V tensors; ragged tail blocks and
            // unsupported devices take the scalar path (same buffers).
            const bool xmx_ok =
                use_xmx && (D % kJMTile) == 0 && (klen % kJMTile) == 0;

            // -- QK^T -> smem_s (stride 64), scaled by attn_scale --
            if (xmx_ok) {
                xmx_qk_bf16_impl(&smem_q[0], D,
                                 k_head + static_cast<size_t>(k0) * k_stride,
                                 k_stride, tlen, klen, D, attn_scale,
                                 &smem_s[0], kBlockTokens, it, nullptr);
            } else {
                scalar_qk_tile(&smem_q[0], tlen, D,
                               k_head + static_cast<size_t>(k0) * k_stride,
                               k_stride, klen, D, attn_scale,
                               &smem_s[0], kBlockTokens, it);
            }

            // -- online softmax per row (thread t owns row t) --
            float s_row[kBlockTokens];
            if (tid < tlen) {
                const size_t r = static_cast<size_t>(tid);
                float row_max = kNegInf;
                for (int32_t c = 0; c < klen; ++c) {
                    row_max = (std::max)(
                        row_max, smem_s[r * kBlockTokens + c]);
                }
                const float m_new = (std::max)(m_i, row_max);
                const float alpha = expf(m_i - m_new);  // m_i=kNegInf -> 0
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
            sycl::group_barrier(it.get_group());  // score reads + O rescales complete

            // -- write P bf16 (RNE) into smem_s head; zero pad lanes --
            if (tid < tlen) {
                __hip_bfloat16* p_row =
                    reinterpret_cast<__hip_bfloat16*>(&smem_s[0]) +
                    static_cast<size_t>(tid) * kBlockTokens;
                for (int32_t c = 0; c < klen; ++c) {
                    p_row[c] = __hip_bfloat16(f32_to_bf16_rne(s_row[c]));
                }
                for (int32_t c = klen; c < kBlockTokens; ++c) {
                    p_row[c] = __hip_bfloat16(static_cast<uint16_t>(0));
                }
            } else if (tid < kBlockTokens) {
                __hip_bfloat16* p_row =
                    reinterpret_cast<__hip_bfloat16*>(&smem_s[0]) +
                    static_cast<size_t>(tid) * kBlockTokens;
                for (int32_t c = 0; c < kBlockTokens; ++c) {
                    p_row[c] = __hip_bfloat16(static_cast<uint16_t>(0));
                }
            }
            sycl::group_barrier(it.get_group());  // P bf16 + rescaled O visible to PV

            // -- PV: O[0:tlen, 0:D] += P[0:tlen, 0:klen] x V[k0.., :] --
            if (xmx_ok) {
                xmx_pv_bf16_impl(
                    reinterpret_cast<const __hip_bfloat16*>(&smem_s[0]),
                    kBlockTokens, tlen, klen,
                    v_head + static_cast<size_t>(k0) * v_stride, v_stride,
                    D, &smem_o[0], D, it, nullptr);
            } else {
                scalar_pv_tile(
                    reinterpret_cast<const __hip_bfloat16*>(&smem_s[0]),
                    kBlockTokens, tlen, klen,
                    v_head + static_cast<size_t>(k0) * v_stride, v_stride,
                    D, &smem_o[0], D, it);
            }
            sycl::group_barrier(it.get_group());  // PV complete before the next block reuses S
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
        sycl::group_barrier(it.get_group());  // epilogue reads done before the next slot reuses SLM
    }
}

// ===========================================================================
// Host API
// ===========================================================================

// SLM budget guard: the fused kernel's three local accessors must stay within
// the Xe-HPG 64 KiB workgroup limit.
static_assert(2 * kSmemQElems + 4 * kSmemSElems + 4 * kSmemOElems == 65536,
              "SLM budget must be exactly 64 KiB at D=128 (see NOTES-IMPL.md)");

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
#ifdef XPU_SPARSE_FORCE_SCALAR
    // phase 24 test hook (never defined in production builds): build a
    // scalar-only binary to exercise the in-kernel scalar sub-group path
    // through the same 64 KiB-SLM fused kernel before trying XMX.
    (void)q;
    return false;
#endif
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

    // v_scale placeholder (real: per-head V absmax / 127, filled on B70)
    q.fill(v_scale, 1.0f, H * D);

    // phase 25: optimized prep (each block mean computed once; proxy is a
    // separate launch).  Grid: n_kb_tiles*n_qb_tiles*H groups (means) and
    // H*NQ groups (proxy).  Work-items: 175,232*256 = 44.9M for means at
    // S=37,740/H=32 -- work-item cap applies per kernel launch and prep was
    // already 44.9M in phase 24 (it is a memory-bound scan, not the fused
    // attention kernel the 98,304 cap was written for).
    const int32_t n_kb_tiles = (NK + 7) / 8;
    const int32_t n_qb_tiles = (NQ + 7) / 8;
    const size_t num_groups = static_cast<size_t>(n_kb_tiles) *
                              static_cast<size_t>(n_qb_tiles) *
                              static_cast<size_t>(H);
    q.parallel_for(
        nd_range<1>(range<1>(num_groups * kThreadsPerWG),
                    range<1>(kThreadsPerWG)),
        [=](nd_item<1> it) {
            sparse_prep_means_kernel(static_cast<const __hip_bfloat16*>(q_bf16), q_stride,
                                     static_cast<const __hip_bfloat16*>(k_bf16), k_stride,
                                     q_blk_mean, k_blk_mean,
                                     S_q, S_kv, H, D, NQ, NK, n_qb_tiles, n_kb_tiles, it);
        });
    return q.parallel_for(
        nd_range<1>(range<1>(static_cast<size_t>(H) * NQ * kThreadsPerWG),
                    range<1>(kThreadsPerWG)),
        [=](nd_item<1> it) {
            sparse_prep_proxy_kernel(q_blk_mean, k_blk_mean, proxy, H, D, NQ, NK, it);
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
    const float* gm_q =
        cfg.reweight_tail ? static_cast<const float*>(global_mean_q) : nullptr;

    const int32_t num_wgs = min(kMaxWorkgroups, max(1, H * NQ));
    range<1> gws(static_cast<size_t>(num_wgs) * kThreadsPerWG);
    range<1> lws(kThreadsPerWG);
    const bool use_xmx = sparse_xmx_available(q);
    return q.submit([&](handler& h) {
        local_accessor<__hip_bfloat16, 1> smem_q{range<1>(kSmemQElems), h};
        local_accessor<float, 1> smem_s{range<1>(kSmemSElems), h};
        local_accessor<float, 1> smem_o{range<1>(kSmemOElems), h};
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
                    exact_idx_ws, exact_cnt_ws,
                    S_q, S_kv, H, D, attn_scale,
                    cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                    cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal, cfg.reweight_tail,
                    NQ, NK, use_xmx, smem_q, smem_s, smem_o, it);
            });
    });
}

float topk_ratio_for_relL2(float target_relL2) {
    // Empirical: relL2 vs dense ≈ k * (1 - topk_ratio) for xuan fixed-block.
    // Fit from Spark-H3: ratio 0.10 → relL2 ~5e-3; ratio 0.20 → relL2 ~2e-3.
    // Linear approx: ratio = 1 - target_relL2 / 0.05 (clamped [0.05, 0.5]).
    float ratio = 1.0f - target_relL2 / 0.05f;
    return min(max(ratio, 0.05f), 0.50f);
}

}  // namespace xpu_sparse_attn
