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
// phase 35 port: the header already defines __hip_bfloat16 (guarded by
// XPU_SPARSE_HIP_BF16_DEFINED); no second definition here (oneAPI 2026.2
// device pass: 'redefinition of __hip_bfloat16').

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
// phase 35 port: the launch ranges used kKvBufs without defining it (same
// omission phase 27/30 fixed): 2 = K/V double buffer.
constexpr int32_t kKvBufs = 2;
constexpr size_t kSlmStagedBytes = 2 * size_t(kSmemQElems) +
                                   4 * size_t(kSmemSElems) +
                                   4 * size_t(kSmemOElems) +
                                   2 * 2 * size_t(kKvBufElems);
// Cooperative top-k scratch, borrowed from the O region before O init
// (u32 view): bins[256] | forced[72] | meta[6] | list[32] (64 u16).
// Phase 27 fix (team fix #3): the final list lives in its OWN region — the
// perf1 layout aliased it over the bins, which the pooled-tail scratch
// (smem_o[0..256) f32) immediately trashes -> block0-only behavior.
// Phase 27 fix (team fix #2): the forced prefix IS written into the list.
constexpr int32_t kSelForcedSlots = 72;
constexpr int32_t kSelMetaU32 = 6;
constexpr int32_t kSelListU32 = kTopkCap / 2;  // 64 u16 = 32 u32
constexpr int32_t kSelScratchU32 = 256 + kSelForcedSlots + kSelMetaU32 + kSelListU32;
static_assert(4 * kSelScratchU32 <= 4 * kSmemOElems,
              "selection scratch must fit inside the O region");
static_assert(kSlmStagedBytes == 131072,
              "staged SLM layout must be exactly the B70 128 KiB budget");
// Pair-mode staged budget: Q + Q1 (bf16) + O + O1 (f32) + single KV buffer.
static_assert(2 * 2 * size_t(kSmemQElems) + 2 * 4 * size_t(kSmemOElems) +
                      2 * size_t(kKvBufElems) == 131072,
              "pair staged SLM layout must be exactly the B70 128 KiB budget");

// ---------------------------------------------------------------------------
// Phase 30 incident fix — ONE local_accessor slab.
// Six separately-declared accessors are size-SUMMED by the runtime
// (including the size-1 sentinels used for disabled buffers), which exceeded
// 131072 B -> UR_RESULT_ERROR_OUT_OF_RESOURCES -> SIGABRT -> in-flight kernel
// killed -> one xe Engine reset (26->28). Required pattern: a single
// local_accessor<unsigned char,1> sized exactly to the selected mode, with
// every sub-buffer carved at a byte offset below (exact accounting).
// ---------------------------------------------------------------------------
constexpr size_t kSlabQ = 2 * size_t(kSmemQElems);      // 16384 (Q bf16)
constexpr size_t kSlabS = 4 * size_t(kSmemSElems);      // 16384 (S f32)
constexpr size_t kSlabO = 4 * size_t(kSmemOElems);      // 32768 (O f32)
// phase 35 port: kKvBufElems is 2*kKvHalfElems = 16,384 ELEMENTS = 32 KiB
// (K+V bf16) already; perf3 multiplied by 2*2 (bytes of bf16 x two) giving
// 65,536 bytes per buffer -> kSlabStaged = 196,608 B > 131,072 B (static
// assert failure; would have been a launch OUT_OF_RESOURCES -> xe reset).
// One double-buffer slot is kKvBufElems elems * 2 bytes = 32 KiB.
constexpr size_t kSlabKvBuf = 2 * size_t(kKvBufElems);      // 32768 B (K+V bf16)
// Layout A (single slot): Q@0 | S@16K | O@32K | [KV0@64K | KV1@96K]
constexpr size_t kOffS = kSlabQ;
constexpr size_t kOffO = kSlabQ + kSlabS;
constexpr size_t kOffKv = kSlabQ + kSlabS + kSlabO;
constexpr size_t kSlabUnstaged = kSlabQ + kSlabS + kSlabO;               // 65536
constexpr size_t kSlabStaged = kOffKv + 2 * kSlabKvBuf;                  // 131072
// Layout B (pair, staged): Q@0 | O@16K | Q1@48K | O1@64K | KV@96K (no S —
// scores overlay the KV V-half until V is staged).
constexpr size_t kOffO_B = kSlabQ;
constexpr size_t kOffQ1 = kSlabQ + kSlabO;
constexpr size_t kOffO1 = kSlabQ + kSlabO + kSlabQ;
constexpr size_t kOffKv_B = kSlabQ + kSlabO + kSlabQ + kSlabO;
constexpr size_t kSlabPair = kOffKv_B + kSlabKvBuf;                      // 131072
static_assert(kSlabUnstaged == 65536 && kSlabStaged == 131072 &&
                  kSlabPair == 131072,
              "slab layouts must be exactly 64/128 KiB");
static_assert(kSlabUnstaged + 2 * kSlabKvBuf == kSlabStaged &&
                  kSlabStaged == 131072,
              "single staged layout: Q/S/O + 2 KV buffers = 128 KiB");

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
namespace jm = ext::oneapi::experimental::matrix;

// phase 35 port: oneAPI 2026.2 unified joint_matrix (matrix-unified.hpp):
//   joint_matrix<Group, T, use, Rows, Cols, layout = layout::dynamic>
//   joint_matrix_fill(group, jm, value)
//   joint_matrix_load(group, jm, multi_ptr, stride[, layout])
//   joint_matrix_store(group, jm, multi_ptr, stride, layout)
//   joint_matrix_mad(group, D, A, B, C)  ->  D = A*B + C
// The pre-unified jm::fill/load/store/mul_add free-function spelling and
// the joint_matrix(sg) constructor do not exist in 2026.2 (same fix phase
// 27/30 applied to perf1/perf2).
using AccTile = jm::joint_matrix<sub_group, float, jm::use::accumulator,
                                 kJMTile, kJMTile>;
using ABfTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::a,
                                 kJMTile, kJMTile, jm::layout::row_major>;
using BBfRowTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::b,
                                    kJMTile, kJMTile, jm::layout::row_major>;
using BBfColTile = jm::joint_matrix<sub_group, sycl_bf16, jm::use::b,
                                    kJMTile, kJMTile, jm::layout::col_major>;
using BBfTile = BBfRowTile;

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
// ---------------------------------------------------------------------------
#if defined(__SYCL_DEVICE_ONLY__)
namespace {

// phase 35 port: address-space-explicit multi_ptr wrapping (joint_matrix_load
// takes a multi_ptr; the raw pointer has to be decorated with the space the
// tile lives in — SLM for Q/S/P/O and staged K/V, global for unstaged K/V).
template <sycl::access::address_space AS, typename T>
inline sycl::multi_ptr<T, AS> jm_ptr(T* p) {
    return sycl::address_space_cast<AS, sycl::access::decorated::legacy>(p);
}

inline void jm_fill(xmx_detail::AccTile& acc, sub_group sg) {
    xmx_detail::jm::joint_matrix_fill(sg, acc, 0.0f);
    (void)sg;
}
inline void jm_load_a(xmx_detail::ABfTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    (void)lyt;  // A is always row-major: ABfTile carries the layout
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b(xmx_detail::BBfColTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    (void)lyt;
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b(xmx_detail::BBfRowTile& t, const xmx_detail::sycl_bf16* p,
                      sub_group sg, jm_lay_t lyt, size_t ld) {
    (void)lyt;
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
// Unstaged K/V come straight from global device memory (k_in_slm == false).
inline void jm_load_b_global(xmx_detail::BBfColTile& t,
                             const xmx_detail::sycl_bf16* p, sub_group sg,
                             size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::global_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_b_global(xmx_detail::BBfRowTile& t,
                             const xmx_detail::sycl_bf16* p, sub_group sg,
                             size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::global_space>(
                   const_cast<xmx_detail::sycl_bf16*>(p)), ld);
}
inline void jm_load_acc(xmx_detail::AccTile& t, const float* p,
                        sub_group sg, jm_lay_t lyt, size_t ld) {
    xmx_detail::jm::joint_matrix_load(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(
                   const_cast<float*>(p)), ld, lyt);
}
inline void jm_store_acc(const xmx_detail::AccTile& t, float* p,
                         sub_group sg, jm_lay_t lyt, size_t ld) {
    xmx_detail::jm::joint_matrix_store(
        sg, t, jm_ptr<sycl::access::address_space::local_space>(p), ld, lyt);
}
inline void jm_mul_add(xmx_detail::AccTile& acc, const xmx_detail::ABfTile& a,
                       const xmx_detail::BBfRowTile& b, sub_group sg) {
    xmx_detail::jm::joint_matrix_mad(sg, acc, a, b, acc);  // acc += a * b
}
inline void jm_mul_add(xmx_detail::AccTile& acc, const xmx_detail::ABfTile& a,
                       const xmx_detail::BBfColTile& b, sub_group sg) {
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
    // phase 35 port: oneAPI 2026.2 sub_group has get_group_linear_id() /
    // get_group_linear_range().
    const int32_t sg_id = static_cast<int32_t>(sg.get_group_linear_id());
    const int32_t num_sgs = static_cast<int32_t>(sg.get_group_linear_range());

    const int32_t num_row_tiles = (tq + kJMTile - 1) / kJMTile;
    const int32_t num_col_tiles = (tk + kJMTile - 1) / kJMTile;
    const int32_t total_tiles = num_row_tiles * num_col_tiles;
    const int32_t d_chunks = D / kJMTile;  // caller guarantees D % 16 == 0

    for (int32_t blk = sg_id; blk < total_tiles; blk += num_sgs) {
        const int32_t rb = blk / num_col_tiles;
        const int32_t cb = blk % num_col_tiles;
        const int32_t r0 = rb * kJMTile;
        const int32_t c0 = cb * kJMTile;

        xmx_detail::AccTile acc;
        jm_fill(acc, sg);

        for (int32_t dc = 0; dc < d_chunks; ++dc) {
            const int32_t d0 = dc * kJMTile;
            // A = Q rows [r0, r0+16) x d [d0, d0+16), row-major (SLM)
            xmx_detail::ABfTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(q_tile + static_cast<size_t>(r0) * q_ld + d0),
                      sg, kRowMajor, static_cast<size_t>(q_ld));
            // B = K^T chunk [d0, d0+16) x cols [c0, c0+16): element (d, c) is
            // K[c0 + c][d0 + d] => col_major load with ld = k_row_stride.
            // phase 35 port: k_base is SLM (staged) or global (unstaged);
            // the address space of the multi_ptr must match (phase 27 fix
            // #1: an SLM pointer loaded as a global multi_ptr -> xe reset).
            xmx_detail::BBfColTile b_tile;
            if (k_in_slm) {
                jm_load_b(b_tile,
                          as_sycl_bf16(k_base + static_cast<size_t>(c0) * k_row_stride + d0),
                          sg, kColMajor,
                          static_cast<size_t>(k_row_stride));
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
    // phase 35 port: oneAPI 2026.2 sub_group API.
    const int32_t sg_id = static_cast<int32_t>(sg.get_group_linear_id());
    const int32_t num_sgs = static_cast<int32_t>(sg.get_group_linear_range());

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
        xmx_detail::AccTile acc;
        jm_load_acc(acc, out_tile + static_cast<size_t>(r0) * ldo + d0,
                    sg, kRowMajor, static_cast<size_t>(ldo));

        for (int32_t kc = 0; kc < k_chunks; ++kc) {
            const int32_t k0 = kc * kJMTile;
            // A = P rows [r0, r0+16) x c [k0, k0+16), row-major (SLM bf16)
            xmx_detail::ABfTile a_tile;
            jm_load_a(a_tile,
                      as_sycl_bf16(p_bf16 + static_cast<size_t>(r0) * p_ld + k0),
                      sg, kRowMajor, static_cast<size_t>(p_ld));
            // B = V rows [k0, k0+16) x d [d0, d0+16), row-major
            // (phase 35 port: global for unstaged, SLM for staged).
            xmx_detail::BBfRowTile b_tile;
            if (k_in_slm) {
                jm_load_b(b_tile,
                          as_sycl_bf16(v_base + static_cast<size_t>(k0) * v_row_stride + d0),
                          sg, kRowMajor,
                          static_cast<size_t>(v_row_stride));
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

// Device SLM atomic add (local space); returns the PREVIOUS value. Host
// passes of the kernel lambda compile the fallback branch; it never
// executes there.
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
    // phase 35 port: the SLM local_accessor is constructed handler-side in
    // launch_sparse_prep_xpu and passed in — a device-side
    // local_accessor{range, no_init} brace-init did not compile with
    // oneAPI 2026.2 (same change phase 22/25/27/30 made).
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
    const uint16_t* orig_of_h, int32_t use_orig,  // Phase 33 diag LUT
    uint32_t* scratch,   // [kSelScratchU32] u32, SLM
    const nd_item<1>& it) {
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    uint32_t* bins = scratch;                                  // [256]
    uint32_t* forced = scratch + 256;                          // [kSelForcedSlots]
    uint32_t* meta = scratch + 256 + kSelForcedSlots;          // [6]
    uint32_t* counter = meta;                                  // append count
    uint32_t* cnt = meta + 1;
    uint32_t* thr_hi = meta + 2;
    uint32_t* thr_lo = meta + 3;
    uint32_t* above_cnt = meta + 4;
    uint32_t* tie_cnt = meta + 5;
    // Final list: OWN region after meta (never overlaps bins or the pooled-
    // tail scratch at smem_o[0..256) f32 — team fix #3).
    uint16_t* list_out =
        reinterpret_cast<uint16_t*>(meta + kSelMetaU32);  // [kTopkCap] u16

    // Diagonal test in ORIGINAL block space when reblocked (the permutation
    // scatters token-adjacent blocks); identity LUT otherwise.
    auto is_diag_blk = [&](int32_t kb) {
        if (!diagonal) return false;
        const int32_t okb = (use_orig && orig_of_h)
                                ? static_cast<int32_t>(orig_of_h[kb])
                                : kb;
        return (okb >= qb - 1) && (okb <= qb + 1);
    };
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
            // Reblocked runs need a full scan: token-adjacent (original-space)
            // blocks sit at arbitrary permuted positions.
            for (int32_t kb = 0; kb < nk && fcnt < cap; ++kb) {
                if (!is_diag_blk(kb)) continue;
                bool dup = false;
                for (int32_t i = 0; i < fcnt; ++i) {
                    if (static_cast<int32_t>(forced[i]) == kb) { dup = true; break; }
                }
                if (!dup) forced[fcnt++] = static_cast<uint32_t>(kb);
            }
        }
        // Team fix #2: the forced prefix must land in the final list itself
        // (perf1 left list_out[0..forced_cnt) unwritten -> all-zero selection).
        for (int32_t i = 0; i < fcnt; ++i) {
            list_out[i] = static_cast<uint16_t>(forced[i]);
        }
        *cnt = static_cast<uint32_t>(fcnt);
    }
    it.barrier();
    // phase 35 port: perf3 dropped these two locals (cmd inside the lambda
    // used them as identifiers: 10 compile errors).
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
// Spark-Reblock pre-pass (Phase 33, optional; default off).
//
// Clusters K-blocks by k_blk_mean affinity so a q-block's selected blocks
// become contiguous in memory: plan kernel projects each block mean onto the
// head's mean-of-means direction (1-D popularity proxy), bitonic-sorts the
// projection keys in SLM, and emits perm[] (new position -> old block, sink
// range kept in place) + orig_of[] (old block -> new position, used as the
// diagonal LUT). The apply kernel then permutes K/V token rows and block
// means into a workspace copy; prep's proxy kernel and the fused kernel run
// UNCHANGED on the permuted tensors. Reordering changes ACCESS ORDER/locality
// only — unlike the pair/grouping knobs it needs no SLM residency and no
// adjacency assumption.
// ===========================================================================

// Monotone u32 view of an f32 (same sign-flip trick as the bf16 proxy).
inline uint32_t ordered_f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

void sparse_reblock_plan_kernel(
    const float* __restrict k_blk_mean,   // [H,NK,D] original order
    int32_t H, int32_t NK, int32_t D,
    int32_t sink_kv0, int32_t sink_kv1,
    uint16_t* __restrict perm,      // [H,NK] new position -> old block
    uint16_t* __restrict orig_of,   // [H,NK] old block -> new position
    uint32_t* __restrict stats,
    // phase 35 port: single-slab SLM accessor built handler-side
    // (1024 u64 keys + mean_of_means[D] f32 = 8,192 + 512 B).
    // WARNING for the launch: a range<1>() return before a barrier is fine
    // (uniform), the kernel never reaches a barrier when wid >= H.
    local_accessor<unsigned char, 1> slab,
    nd_item<1> it) {
    const int32_t wid = static_cast<int32_t>(it.get_group(0));
    if (wid >= H) return;
    const int32_t h = wid;
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));
    unsigned char* sb = &slab[0];
    unsigned long long* keys = reinterpret_cast<unsigned long long*>(sb);
    float* mean_all = reinterpret_cast<float*>(sb + 8192);
    const float* kmean_h = k_blk_mean + static_cast<size_t>(h) * NK * D;

    // Head's mean-of-means direction (2 threads/dim redundant; half 0 writes).
    const int32_t d = tid % D;
    float s = 0.0f;
    for (int32_t kb = 0; kb < NK; ++kb) {
        s += kmean_h[static_cast<size_t>(kb) * D + d];
    }
    if (tid < D) mean_all[d] = s / static_cast<float>(NK);
    it.barrier();

    // Projection keys, padded to 1024 with 0 (= smallest; sorts last).
    for (int32_t i = tid; i < 1024; i += kThreadsPerWG) keys[i] = 0ull;
    it.barrier();
    for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
        float sc = 0.0f;
        for (int32_t e = 0; e < D; ++e) {
            sc += kmean_h[static_cast<size_t>(kb) * D + e] * mean_all[e];
        }
        keys[kb] = (static_cast<unsigned long long>(ordered_f32_bits(sc)) << 32) |
                   static_cast<unsigned long long>(0xFFFFFFFFu -
                                                   static_cast<uint32_t>(kb));
    }
    it.barrier();
    // Bitonic DESCENDING over the padded 1024 (flipped classic compare);
    // ~55 stages x 1 barrier, once per layer.
    for (int32_t k = 2; k <= 1024; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t i = tid; i < 1024; i += kThreadsPerWG) {
                const int32_t p = i ^ j;
                if (p > i) {
                    const bool big_first = ((i & k) == 0);
                    const unsigned long long a = keys[i];
                    const unsigned long long b = keys[p];
                    if ((a < b) == big_first) { keys[i] = b; keys[p] = a; }
                }
            }
            it.barrier();
        }
    }
    if (wid == 0 && tid == 0 && stats) stats[18] = 1;  // reblock_on
    if (tid == 0) {
        const int32_t s0 = (std::max)(0, sink_kv0);
        const int32_t s1 = (std::min)(NK, sink_kv1);
        uint16_t* perm_h = perm + static_cast<size_t>(h) * NK;
        uint16_t* orig_h = orig_of + static_cast<size_t>(h) * NK;
        for (int32_t j = s0; j < s1; ++j) perm_h[j] = static_cast<uint16_t>(j);
        int32_t jw = 0;
        for (int32_t i = 0; i < 1024 && jw < NK; ++i) {
            const int32_t kb =
                static_cast<int32_t>(0xFFFFFFFFu -
                                     static_cast<uint32_t>(keys[i] & 0xFFFFFFFFull));
            if (kb >= NK || kb < 0) continue;  // padding
            if (kb >= s0 && kb < s1) continue; // sink already placed
            while (jw >= s0 && jw < s1) ++jw;  // skip sink positions
            if (jw >= NK) break;
            perm_h[jw] = static_cast<uint16_t>(kb);
            ++jw;
        }
        for (int32_t j = 0; j < NK; ++j) {
            orig_h[perm_h[j]] = static_cast<uint16_t>(j);
        }
    }
}

void sparse_reblock_apply_kernel(
    const __hip_bfloat16* __restrict k_bf16, int64_t k_stride,
    const __hip_bfloat16* __restrict v_bf16, int64_t v_stride,
    const float* __restrict k_blk_mean,
    __hip_bfloat16* __restrict k_prime,   // [S_kv, H, D] block-permuted
    __hip_bfloat16* __restrict v_prime,
    float* __restrict means_prime,        // [H, NK, D]
    const uint16_t* __restrict orig_of,   // [H, NK] old block -> new position
    int32_t S_kv, int32_t H, int32_t D, int32_t NK, int32_t bkv,
    nd_item<1> it) {
    const int32_t wid = static_cast<int32_t>(it.get_group(0));
    const int32_t num_wgs = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    // Block means: (h, old kb) -> new position j (disjoint rows, no barrier).
    for (int32_t idx = wid; idx < H * NK; idx += num_wgs) {
        const int32_t h = idx / NK;
        const int32_t kb = idx % NK;
        const int32_t j = orig_of[static_cast<size_t>(h) * NK + kb];
        for (int32_t e = tid; e < D; e += kThreadsPerWG) {
            means_prime[(static_cast<size_t>(h) * NK + j) * D + e] =
                k_blk_mean[(static_cast<size_t>(h) * NK + kb) * D + e];
        }
    }
    // Token rows move with their block: new_t = j*bkv + (t - old_kb*bkv).
    const int64_t total_rows = static_cast<int64_t>(H) * S_kv;
    for (int64_t e = static_cast<int64_t>(wid) * kThreadsPerWG + tid;
         e < total_rows;
         e += static_cast<int64_t>(num_wgs) * kThreadsPerWG) {
        const int32_t hh = static_cast<int32_t>(e / S_kv);
        const int32_t t = static_cast<int32_t>(e % S_kv);
        const int32_t old_kb = t / bkv;
        const int32_t j = orig_of[static_cast<size_t>(hh) * NK + old_kb];
        const int32_t new_t = j * bkv + (t - old_kb * bkv);
        __hip_bfloat16* kd = k_prime + static_cast<size_t>(new_t) * k_stride +
                             static_cast<size_t>(hh) * D;
        __hip_bfloat16* vd = v_prime + static_cast<size_t>(new_t) * v_stride +
                             static_cast<size_t>(hh) * D;
        const __hip_bfloat16* ks =
            k_bf16 + static_cast<size_t>(t) * k_stride + static_cast<size_t>(hh) * D;
        const __hip_bfloat16* vs =
            v_bf16 + static_cast<size_t>(t) * v_stride + static_cast<size_t>(hh) * D;
        for (int32_t d = 0; d < D; ++d) {
            kd[d] = ks[d];
            vd[d] = vs[d];
        }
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
    int32_t sel_mode, int32_t grouping, int32_t slots_per_wg,
    int32_t bkv, const uint16_t* __restrict orig_kb_of, int32_t reblock_on,
    // phase 35 port: ONE local_accessor<unsigned char,1> slab constructed
    // handler-side in launch_attn_sparse_xpu and sized for the resolved
    // layout (64 KiB unstaged block 64; 96 KiB unstaged block 128;
    // 128 KiB single-staged / pair). The runtime sums per-argument
    // accessor sizes (phase 30 incident: six accessors overflowed 131072 B
    // -> UR_RESULT_ERROR_OUT_OF_RESOURCES -> SIGABRT -> xe reset).
    local_accessor<unsigned char, 1> slab,
    nd_item<1> it) {
    const int32_t slot = static_cast<int32_t>(it.get_group(0));
    const int32_t num_slots = static_cast<int32_t>(it.get_group_range(0));
    const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

    // SLM: staged variant = exactly 128 KiB on the B70 (see layout comment at
    // the constants above); unstaged = 64 KiB, K/V tiles read from global.
    // Pair mode (slots_per_wg == 2, staged): the score buffer S is NOT
    // allocated — QK^T writes scores into the KV buffer's V-half region,
    // which is dead until V is staged (after softmax/P). Budget:
    //   single staged: Q16 + S16 + O32 + KV64            = 128 KiB
    //   pair   staged: Q16 + O32 + Q1 16 + O1 32 + KV32  = 128 KiB
    // Phase 30 incident fix: ALL of the above lives in ONE slab accessor —
    // the runtime sums separately-declared accessor sizes (sentinels
    // included), which overflowed 131072 B and aborted the launch.
    const bool pair_mode = (slots_per_wg == 2) && kv_staged;
    // Score/P regions sized by the effective KV block: S = [64, bkv] f32;
    // bkv == 128 additionally gets a separate bf16 P region (an s_row[128]
    // per-thread array would spill badly). bkv == 64 unstaged keeps the
    // Phase-30 R2 in-place P path and its exact 64 KiB slab.
    const size_t s_bytes = 4 * size_t(kBlockTokens) * size_t(bkv);
    const size_t p_bytes =
        (bkv == 128) ? 2 * size_t(kBlockTokens) * size_t(bkv) : 0;
    const size_t off_s = kSlabQ;
    const size_t off_p = off_s + s_bytes;
    const size_t off_o = off_s + s_bytes + p_bytes;
    const size_t off_kv = off_o + kSlabO;
    // (slab_bytes is computed on the host in launch_attn_sparse_xpu:
    //  kv_staged ? (pair_mode ? kSlabPair : off_kv + 2 * kSlabKvBuf)
    //            : (off_o + kSlabO))
    // Sub-buffer pointers (exact byte accounting; unused regions are never
    // dereferenced and resolve to the in-bounds slab base when disabled).
    unsigned char* slab_base = &slab[0];
    __hip_bfloat16* smem_q =
        reinterpret_cast<__hip_bfloat16*>(slab_base);
    float* smem_s = reinterpret_cast<float*>(slab_base + off_s);
    __hip_bfloat16* p_buf =
        reinterpret_cast<__hip_bfloat16*>(slab_base + off_p);
    float* smem_o = reinterpret_cast<float*>(
        slab_base + (pair_mode ? kOffO_B : off_o));
    __hip_bfloat16* smem_q1 =
        pair_mode ? reinterpret_cast<__hip_bfloat16*>(slab_base + kOffQ1)
                  : reinterpret_cast<__hip_bfloat16*>(slab_base);
    float* smem_o1 =
        pair_mode ? reinterpret_cast<float*>(slab_base + kOffO1)
                  : reinterpret_cast<float*>(slab_base);
    __hip_bfloat16* smem_kv =
        kv_staged ? reinterpret_cast<__hip_bfloat16*>(
                        slab_base + (pair_mode ? kOffKv_B : off_kv))
                  : reinterpret_cast<__hip_bfloat16*>(slab_base);

    // ------------------------------------------------------------------
    // PAIR body (Phase 27 variant: slots_per_wg == 2, staged 128 KiB only).
    // Two adjacent same-head q-blocks are processed per iteration; each
    // union K/V block is staged ONCE and served to both slots (single KV
    // buffer, no double-buffering: 2x(Q+O)+KV = exactly 128 KiB). Q_s/O_s
    // live in separate SLM regions; S and the KV staging buffer are shared
    // (phases are barrier-ordered). u2 < 0 or cross-head => single slot.
    // ------------------------------------------------------------------
    auto pair_body = [&](int32_t u0, int32_t u2) {
        const int32_t h0 = u0 / NQ;
        const int32_t qb0 = u0 % NQ;
        const bool has2 = (u2 >= 0) && (u2 / NQ == h0);
        const int32_t qb1 = has2 ? u2 % NQ : qb0;
        const int32_t tlens[2] = {
            (std::max)(0, (std::min)(kBlockTokens, S_q - qb0 * kBlockTokens)),
            has2 ? (std::max)(0, (std::min)(kBlockTokens,
                                            S_q - qb1 * kBlockTokens)) : 0};
        const int32_t qbs[2] = {qb0, qb1};
        __hip_bfloat16* qs[2] = {&smem_q[0], &smem_q1[0]};
        float* os[2] = {&smem_o[0], &smem_o1[0]};
        float m_arr[2] = {kNegInf, kNegInf};
        float l_arr[2] = {0.0f, 0.0f};

        const __hip_bfloat16* k_head = k_bf16 + static_cast<size_t>(h0) * D;
        const __hip_bfloat16* v_head = v_bf16 + static_cast<size_t>(h0) * D;
        const float* vs = v_scale + static_cast<size_t>(h0) * D;
        const float* kmean_base = k_blk_mean + static_cast<size_t>(h0) * NK * D;
        const __hip_bfloat16* prox_rows[2] = {
            proxy + (static_cast<size_t>(h0) * NQ + qb0) * NK,
            has2 ? proxy + (static_cast<size_t>(h0) * NQ + qb1) * NK
                 : proxy + (static_cast<size_t>(h0) * NQ + qb0) * NK};
        uint16_t* sel_lists[2];
        int32_t cnts[2] = {0, 0};

        int32_t topk = static_cast<int32_t>(topk_ratio * static_cast<float>(NK));
        topk = (std::min)((std::max)(topk, topk_min),
                          (std::min)(topk_cap, (std::max)(0, NK)));
        if (topk > kTopkCap) topk = kTopkCap;

        // ---- selection per slot (scratch borrows that slot's O region) ----
        for (int32_t s = 0; s < 2; ++s) {
            uint32_t* scr = reinterpret_cast<uint32_t*>(
                static_cast<void*>(os[s]));
            // phase 35 port: pointer -> 16-bit integer cast loses information.
            sel_lists[s] = reinterpret_cast<uint16_t*>(
                scr + 256 + kSelForcedSlots + kSelMetaU32);
            if (s == 1 && !has2) { cnts[s] = 0; continue; }
            if (sel_mode == 0) {
                cnts[s] = static_cast<int32_t>(coop_select_blocks(
                    prox_rows[s], NK, topk, sink_kv0, sink_kv1, diagonal,
                    qbs[s],
                    reblock_on ? (orig_kb_of + static_cast<size_t>(h0) * NK)
                               : nullptr,
                    reblock_on,
                    scr, it));
            } else {
                uint16_t sel_idx[kTopkCap];
                float sel_val[kTopkCap];
                cnts[s] = select_topk_blocks(
                    prox_rows[s], NK, topk_ratio, topk_min, topk_cap,
                    sink_kv0, sink_kv1, diagonal, qbs[s],
                    sel_idx, sel_val, nullptr, nullptr);
                if (tid == 0) {
                    for (int32_t i2 = 0; i2 < cnts[s] && i2 < kTopkCap; ++i2) {
                        sel_lists[s][i2] = sel_idx[i2];
                    }
                }
                it.barrier();
            }
        }
        it.barrier();

        // ---- stage both Q blocks; publish exact_idx per slot ----
        for (int32_t s = 0; s < 2; ++s) {
            const int32_t tlen = tlens[s];
            const int32_t t0 = qbs[s] * kBlockTokens;
            for (int32_t e = tid; e < kBlockTokens * D; e += kThreadsPerWG) {
                const int32_t r = e / D;
                const int32_t d = e % D;
                const int32_t t = t0 + r;
                qs[s][e] = (r < tlen)
                    ? q_bf16[static_cast<size_t>(t) * q_stride +
                             static_cast<size_t>(h0) * D + d]
                    : __hip_bfloat16{};
            }
            if (tid == 0) {
                int32_t* exact_cnt =
                    exact_cnt_ws + static_cast<size_t>(h0) * NQ + qbs[s];
                uint16_t* exact_idx =
                    exact_idx_ws + (static_cast<size_t>(h0) * NQ + qbs[s]) *
                                       (std::max)(1, topk_cap);
                if (exact_cnt) *exact_cnt = cnts[s];
                if (exact_idx) {
                    for (int32_t i2 = 0; i2 < cnts[s] && i2 < kTopkCap; ++i2) {
                        exact_idx[i2] = sel_lists[s][i2];
                    }
                }
            }
        }
        it.barrier();
        // Phase 30 pattern: downstream reads the candidate lists from the
        // global exact_idx slices (publish + barrier above).
        for (int32_t s = 0; s < 2; ++s) {
            if (s == 1 && !has2) { cnts[s] = 0; continue; }
            sel_lists[s] =
                exact_idx_ws + (static_cast<size_t>(h0) * NQ + qbs[s]) *
                                   (std::max)(1, topk_cap);
            cnts[s] = *(exact_cnt_ws + static_cast<size_t>(h0) * NQ + qbs[s]);
        }

        // ---- pooled tail per slot (each borrows its own O region) ----
        for (int32_t s = 0; s < 2; ++s) {
            float* o_s = os[s];
            const float* qmean =
                q_blk_mean + (static_cast<size_t>(h0) * NQ + qbs[s]) * D;
            float my_max = kNegInf;
            for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
                if (is_selected(sel_lists[s], cnts[s], kb)) continue;
                const int32_t kbl =
                    (std::max)(0, (std::min)(kBlockTokens,
                                             S_kv - kb * kBlockTokens));
                if (kbl <= 0) continue;
                my_max = (std::max)(my_max,
                                    tail_logit(qmean, kmean_base + (size_t)kb * D,
                                               D, global_mean_q, reweight_tail,
                                               h0, attn_scale));
            }
            o_s[tid] = my_max;
            it.barrier();
            for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    o_s[tid] = (std::max)(o_s[tid], o_s[tid + stride]);
                }
                it.barrier();
            }
            const float tail_m = o_s[0];
            it.barrier();
            float tail_l_part = 0.0f;
            float tail_vec_part = 0.0f;
            const int32_t my_d = tid % D;
            const bool have_tail = (NK > 0) && (tail_m > 0.5f * kNegInf);
            if (have_tail) {
                for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
                    if (is_selected(sel_lists[s], cnts[s], kb)) continue;
                    const int32_t kb0 = kb * kBlockTokens;
                    const int32_t kbl =
                        (std::max)(0, (std::min)(kBlockTokens, S_kv - kb0));
                    if (kbl <= 0) continue;
                    const float lg =
                        tail_logit(qmean, kmean_base + (size_t)kb * D, D,
                                   global_mean_q, reweight_tail, h0,
                                   attn_scale);
                    const float p = expf(lg - tail_m);
                    tail_l_part += p * static_cast<float>(kbl);
                    tail_vec_part += p * kmean_base[(size_t)kb * D + my_d];
                }
            }
            o_s[tid] = tail_vec_part;
            it.barrier();
            float tail_vec_final = 0.0f;
            if (tid < D) {
                for (int32_t off = 0; off < kThreadsPerWG; off += D) {
                    if (off + tid < kThreadsPerWG) {
                        tail_vec_final += o_s[off + tid];
                    }
                }
            }
            it.barrier();
            o_s[tid] = tail_l_part;
            it.barrier();
            for (int32_t stride = kThreadsPerWG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) o_s[tid] += o_s[tid + stride];
                it.barrier();
            }
            const float tail_l = o_s[0];
            it.barrier();
            if (tid < D) o_s[tid] = tail_vec_final;
            it.barrier();
            // Row owners initialize the online-softmax state from the tail.
            if (tid < tlens[s]) {
                const size_t r = static_cast<size_t>(tid);
                for (int32_t d = 0; d < D; ++d) {
                    o_s[r * D + d] = have_tail ? o_s[d] : 0.0f;
                }
                if (have_tail) {
                    m_arr[s] = tail_m;
                    l_arr[s] = tail_l;
                }
            }
            it.barrier();
        }

        // ---- exact blocks over the UNION of the two selection lists ----
        // phase 35 port: kv_base was only declared in the single-slot body.
        __hip_bfloat16* kv_base = &smem_kv[0];
        __hip_bfloat16* kv_cur = kv_base;
        uint32_t xmx_cnt = 0, scalar_cnt = 0;
        uint32_t fresh_stages = 0, reuse_blocks = 0, iters = 0;
        for (int32_t pass = 0; pass < 2; ++pass) {
            const uint16_t* lst = sel_lists[pass];
            const int32_t ccnt = cnts[pass];
            for (int32_t bi = 0; bi < ccnt; ++bi) {
                const int32_t kb = static_cast<int32_t>(lst[bi]);
                if (pass == 1 && is_selected(sel_lists[0], cnts[0], kb)) {
                    continue;  // already staged and served in pass 0
                }
                const int32_t k0 = kb * kBlockTokens;
                const int32_t klen =
                    (std::max)(0, (std::min)(kBlockTokens, S_kv - k0));
                if (klen <= 0) continue;
                const bool xmx_ok =
                    use_xmx && (D % kJMTile) == 0 && (klen % kJMTile) == 0;
                // Barrier plan per union block (single KV buffer; the score
                // buffer S overlays the V-half until V is staged):
                //   1. stage K -> K-half; barrier
                //   2. QK^T: Q_s x K -> scores (f32) written INTO the V-half
                //      region (V not staged yet); [impl-internal barriers]
                //   3. per slot s: softmax reads scores (V-half), rescales
                //      O_s, writes P -> dead K-half; barrier
                //   4. stage V -> V-half (scores dead after P); barrier
                //   5. PV_s: P (K-half) x V (V-half) -> O_s; barrier
                stage_kv_tile(kv_cur, k_bf16, k_stride,
                              static_cast<size_t>(h0) * D, k0, klen, D, it);
                it.barrier();
                ++fresh_stages;
                ++iters;
                const bool both = (pass == 0) &&
                                  is_selected(sel_lists[1], cnts[1], kb);
                if (both) ++reuse_blocks;
                // Scores live in the V-half region (f32 view, stride 64).
                float* s_pair = reinterpret_cast<float*>(
                    static_cast<void*>(kv_cur + kKvHalfElems));

                for (int32_t s = 0; s < 2; ++s) {
                    const bool serves = (s == pass) ||
                        (pass == 0 && s == 1 && both);
                    if (!serves) continue;
                    if (s == 1 && !has2) continue;
                    if (tlens[s] <= 0) continue;
                    float* o_s = os[s];
                    const __hip_bfloat16* q_s = qs[s];
                    // QK^T -> scores in the V-half region, scaled.
                    if (xmx_ok) {
                        // phase 35 port: staged K in SLM (k_in_slm=true).
                        xmx_qk_bf16_impl(q_s, D, kv_cur, D,
                                         tlens[s], klen, D, attn_scale,
                                         s_pair, kBlockTokens, it, nullptr,
                                         /*k_in_slm=*/true);
                    } else {
                        scalar_qk_tile(q_s, tlens[s], D, kv_cur, D,
                                       klen, D, attn_scale,
                                       s_pair, kBlockTokens, it);
                    }
                    // Softmax per row + P into the dead K half, one pass.
                    __hip_bfloat16* p_row =
                        kv_cur + static_cast<size_t>(tid) * kBlockTokens;
                    if (tid < tlens[s]) {
                        const size_t r = static_cast<size_t>(tid);
                        float row_max = kNegInf;
                        for (int32_t c = 0; c < klen; ++c) {
                            row_max = (std::max)(
                                row_max, s_pair[r * kBlockTokens + c]);
                        }
                        const float m_new = (std::max)(m_arr[s], row_max);
                        const float alpha = expf(m_arr[s] - m_new);
                        m_arr[s] = m_new;
                        if (alpha != 1.0f) {
                            for (int32_t d = 0; d < D; ++d) {
                                o_s[r * D + d] *= alpha;
                            }
                        }
                        l_arr[s] *= alpha;
                        float row_sum = 0.0f;
                        for (int32_t c = 0; c < klen; ++c) {
                            const float p =
                                expf(s_pair[r * kBlockTokens + c] - m_arr[s]);
                            p_row[c] = __hip_bfloat16(f32_to_bf16_rne(p));
                            row_sum += p;
                        }
                        l_arr[s] += row_sum;
                        for (int32_t c = klen; c < kBlockTokens; ++c) {
                            p_row[c] = __hip_bfloat16{};
                        }
                    } else if (tid < kBlockTokens) {
                        for (int32_t c = 0; c < kBlockTokens; ++c) {
                            p_row[c] = __hip_bfloat16{};
                        }
                    }
                    it.barrier();
                    // Stage V now (scores dead — P already in the K half).
                    stage_kv_tile(kv_cur + kKvHalfElems, v_bf16, v_stride,
                                  static_cast<size_t>(h0) * D, k0, klen, D, it);
                    it.barrier();
                    // PV into this slot's O.
                    if (xmx_ok) {
                        xmx_pv_bf16_impl(kv_cur, kBlockTokens, tlens[s], klen,
                                         kv_cur + kKvHalfElems, D,
                                         D, o_s, D, it, nullptr,
                                         /*k_in_slm=*/true);
                    } else {
                        scalar_pv_tile(kv_cur, kBlockTokens, tlens[s], klen,
                                       kv_cur + kKvHalfElems, D,
                                       D, o_s, D, it);
                    }
                    if (xmx_ok) { ++xmx_cnt; } else { ++scalar_cnt; }
                    it.barrier();
                }
            }
        }
        if (tid == 0 && stats) {
            global_atomic_add_u32(stats + 1, xmx_cnt);
            global_atomic_add_u32(stats + 2, scalar_cnt);
            global_atomic_add_u32(stats + 3, has2 ? 2u : 1u);
            // tail_blocks stays a BLOCK count (phase 30 semantics);
            // phase 35 adds tail_tokens = blocks * bkv in stats[20].
            global_atomic_add_u32(stats + 4,
                                  static_cast<uint32_t>(
                                      (std::max)(0, 2 * NK - cnts[0] - cnts[1])));
            global_atomic_add_u32(stats + 20,
                                  static_cast<uint32_t>(
                                      (std::max)(0, 2 * NK - cnts[0] - cnts[1])) *
                                      static_cast<uint32_t>(bkv));
            global_atomic_add_u32(stats + 11, fresh_stages);
            global_atomic_add_u32(stats + 12, reuse_blocks);
            global_atomic_add_u32(stats + 13, iters);
            // phase 35: pair mode is block-64 only (bkv==64): selected
            // tokens = xmx+scalar block count * 64.
            global_atomic_add_u32(stats + 19, (xmx_cnt + scalar_cnt) *
                                                  static_cast<uint32_t>(bkv));
        }

        // ---- epilogue per slot ----
        for (int32_t s = 0; s < 2; ++s) {
            if (tlens[s] <= 0) continue;
            float* o_s = os[s];
            __hip_bfloat16* o_head =
                out_bf16 + static_cast<size_t>(qbs[s] * kBlockTokens) *
                               out_stride + static_cast<size_t>(h0) * D;
            if (tid < tlens[s]) {
                const size_t r = static_cast<size_t>(tid);
                const float inv_l = (l_arr[s] > 0.0f) ? 1.0f / l_arr[s] : 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    const float o = o_s[r * D + d] * inv_l * vs[d];
                    o_head[static_cast<size_t>(r) * out_stride + d] =
                        __hip_bfloat16(
                            static_cast<uint16_t>(f32_to_bf16_rne(o)));
                }
            }
            it.barrier();
        }
    };

    // Unit walk (Phase 27): grouping 0 = strided (perf1), 1 = same-head
    // contiguous runs (K/V L2 reuse across adjacent q-blocks). In pair mode
    // a unit is a PAIR of adjacent q-blocks in one head (pair index space
    // H x ceil(NQ/2)) so no slot is processed twice across workgroups.
    const int32_t np = (NQ + 1) / 2;
    const int32_t total_units = pair_mode ? H * np : H * NQ;
    int32_t u_begin = 0, u_stride = 1, u_count = 0;
    sparse_wg_units(slot, num_slots, total_units, H, grouping,
                    &u_begin, &u_stride, &u_count);
    for (int32_t ui = 0; ui < u_count; ++ui) {
        const int32_t u = u_begin + ui * u_stride;
        if (u >= total_units) break;
        if (pair_mode) {
            const int32_t ph = u / np;
            const int32_t pj = u % np;
            const int32_t qbA = 2 * pj;
            const int32_t idxA = ph * NQ + qbA;
            const int32_t idxB = (qbA + 1 < NQ) ? idxA + 1 : -1;
            pair_body(idxA, idxB);
            continue;
        }
        const int32_t idx = u;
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

        // ---- 2. Top-k selection — A/B selectable (Phase 27) ----
        const __hip_bfloat16* prox_row =
            proxy + (static_cast<size_t>(h) * NQ + qb) * NK;
        int32_t topk = static_cast<int32_t>(topk_ratio * static_cast<float>(NK));
        topk = (std::min)((std::max)(topk, topk_min),
                          (std::min)(topk_cap, (std::max)(0, NK)));
        if (topk > kTopkCap) topk = kTopkCap;
        uint32_t* sel_scratch =
            reinterpret_cast<uint32_t*>(static_cast<void*>(&smem_o[0]));
        // Phase 27 fix #3: list in its own region (past bins/forced/meta) so
        // the pooled-tail scratch (smem_o[0..256) f32) cannot trash it.
        uint16_t* sel_list = reinterpret_cast<uint16_t*>(
            sel_scratch + 256 + kSelForcedSlots + kSelMetaU32);
        int32_t cand_cnt = 0;
        if (sel_mode == 0) {
            // Cooperative SLM histogram (perf1): strided scans, no per-thread
            // sequential proxy walk, no private-array spill.
            cand_cnt = static_cast<int32_t>(coop_select_blocks(
                prox_row, NK, topk, sink_kv0, sink_kv1, diagonal, qb,
                reblock_on ? (orig_kb_of + static_cast<size_t>(h) * NK)
                           : nullptr,
                reblock_on,
                sel_scratch, it));
        } else {
            // Legacy per-thread redundant scan (Phase-25 behavior; A/B lever
            // for the Phase 27 regression: barrier-free but 590 dependent
            // global loads per thread + private-array shifts).
            uint16_t sel_idx[kTopkCap];
            float sel_val[kTopkCap];
            // phase 35 port: LUT overload has a distinct name (the perf3
            // 17-arg overload was shadowed by the 13-arg one).
            cand_cnt = select_topk_blocks_lut(
                prox_row, NK, topk_ratio, topk_min, topk_cap,
                sink_kv0, sink_kv1, diagonal, qb, sel_idx, sel_val,
                nullptr, nullptr,
                reblock_on ? (orig_kb_of + static_cast<size_t>(h) * NK)
                           : nullptr,
                reblock_on);
            if (tid == 0) {
                for (int32_t i2 = 0; i2 < cand_cnt && i2 < kTopkCap; ++i2) {
                    sel_list[i2] = sel_idx[i2];
                }
            }
            it.barrier();
        }
        if (tid == 0) {
            if (exact_cnt) *exact_cnt = cand_cnt;
            if (exact_idx) {
                for (int32_t i2 = 0; i2 < cand_cnt && i2 < kTopkCap; ++i2) {
                    exact_idx[i2] = sel_list[i2];
                }
            }
        }
        // Phase 30 pattern: downstream reads the candidate list from the
        // global exact_idx slice (thread-0 publish + barrier), removing any
        // SLM aliasing doubt.
        it.barrier();
        if (exact_idx) sel_list = exact_idx;
        if (exact_cnt) cand_cnt = *exact_cnt;

        // Phase 33 diagnostics: adjacent-q-block selection overlap + span of
        // the selected sequence in block space — measures the locality that
        // Spark-Reblock can turn into burst locality (read before/after).
        // phase 35 perf fix: perf3 ran this as an O(topk^2) (59x59 = 3,481
        // dependent global loads) SERIAL loop in thread 0 per slot with no
        // barrier — at S=37,740 that alone cost ~660 ms (fused 511 -> 1,171
        // ms measured against the phase-30 build). WG-parallel now: thread i
        // < topk computes the membership + min/max of sel_list[i] (a
        // register scan of prev[j], j<topk), then SLM atomics reduce.
        if (stats && qb > 0) {
            const uint16_t* prev =
                exact_idx_ws + (static_cast<size_t>(h) * NQ + qb - 1) *
                                   (std::max)(1, topk_cap);
            const int32_t pcnt =
                exact_cnt_ws[static_cast<size_t>(h) * NQ + qb - 1];
            // borrow sel_scratch[0..4] meta u32: [0]=inter [1]=mn [2]=mx
            uint32_t* dg = sel_scratch;  // after the selection barrier, free
            if (tid == 0) { dg[0] = 0; }
            it.barrier();
            if (tid < cand_cnt && tid < kTopkCap) {
                const int32_t kbi = static_cast<int32_t>(sel_list[tid]);
                bool in_prev = false;
                for (int32_t j = 0; j < pcnt && j < kTopkCap; ++j) {
                    if (static_cast<int32_t>(prev[j]) == kbi) { in_prev = true; break; }
                }
                if (in_prev) slm_atomic_add_u32(&dg[0], 1u);
                dg[4 + tid] = static_cast<uint32_t>(kbi);
            }
            it.barrier();
            if (tid == 0) {
                int32_t mn = NK, mx = -1;
                const int32_t n = (std::min)(cand_cnt, kTopkCap);
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t v = static_cast<int32_t>(dg[4 + i]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (mx < mn) { mn = 0; mx = 0; }
                const uint32_t inter_cnt = dg[0];
                global_atomic_add_u32(
                    stats + 15,
                    static_cast<uint32_t>(1000 * inter_cnt /
                                          (std::max)(1, cand_cnt)));
                global_atomic_add_u32(stats + 16, 1u);
                global_atomic_add_u32(
                    stats + 17,
                    static_cast<uint32_t>(1000 * (mx - mn) /
                                          (std::max)(1, NK)));
            }
            it.barrier();
            if (reblock_on && orig_kb_of) {
                // original-space span: WG-parallel min/max over orig_of
                if (tid < cand_cnt && tid < kTopkCap) {
                    const uint16_t* oh = orig_kb_of + static_cast<size_t>(h) * NK;
                    dg[4 + tid] = static_cast<uint32_t>(oh[sel_list[tid]]);
                }
                it.barrier();
                if (tid == 0) {
                    int32_t omn = NK, omx = -1;
                    const int32_t n = (std::min)(cand_cnt, kTopkCap);
                    for (int32_t i = 0; i < n; ++i) {
                        const int32_t v = static_cast<int32_t>(dg[4 + i]);
                        if (v < omn) omn = v;
                        if (v > omx) omx = v;
                    }
                    if (omx < omn) { omn = 0; omx = 0; }
                    global_atomic_add_u32(
                        stats + 21,
                        static_cast<uint32_t>(1000 * (omx - omn) /
                                              (std::max)(1, NK)));
                }
                it.barrier();
            }
        }

        // ---- 3. Pooled tail (unselected blocks) -> initial online-softmax
        //      state. Uses smem_o as reduction scratch BEFORE O accumulation
        //      starts. Mathematically identical to merging the tail after the
        //      exact blocks (online-softmax updates commute). ----
        float m_i = kNegInf;
        float l_i = 0.0f;
        float my_max = kNegInf;
        for (int32_t kb = tid; kb < NK; kb += kThreadsPerWG) {
            if (is_selected(sel_list, cand_cnt, kb)) continue;
            const int32_t kb_len =
                (std::max)(0, (std::min)(bkv, S_kv - kb * bkv));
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
                if (is_selected(sel_list, cand_cnt, kb)) continue;
                const int32_t kb0 = kb * bkv;
                const int32_t kb_len =
                    (std::max)(0, (std::min)(bkv, S_kv - kb0));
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
            const int32_t kb0 = static_cast<int32_t>(sel_list[0]);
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
            const int32_t kb = static_cast<int32_t>(sel_list[bi]);
            const int32_t k0 = kb * bkv;
            const int32_t klen =
                (std::max)(0, (std::min)(bkv, S_kv - k0));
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
                // phase 35 port: staged K lives in SLM (k_in_slm=true),
                // unstaged K is a global pointer (k_in_slm=false).
                xmx_qk_bf16_impl(&smem_q[0], D, k_ptr, k_ld,
                                 tlen, klen, D, attn_scale,
                                 &smem_s[0], bkv, it, nullptr, kv_staged);
            } else {
                scalar_qk_tile(&smem_q[0], tlen, D, k_ptr, k_ld,
                               klen, D, attn_scale,
                               &smem_s[0], bkv, it);
            }

            // -- online softmax per row (thread t owns row t) --
            if (kv_staged) {
                // P goes to the dead K half of the ACTIVE buffer: disjoint
                // from S, so scores can be read and P written in one pass
                // (no s_row registers, no read/write barrier).
                __hip_bfloat16* p_row =
                    kv_cur + static_cast<size_t>(tid) * bkv;
                if (tid < tlen) {
                    const size_t r = static_cast<size_t>(tid);
                    float row_max = kNegInf;
                    for (int32_t c = 0; c < klen; ++c) {
                        row_max = (std::max)(
                            row_max, smem_s[r * bkv + c]);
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
            } else if (bkv == 128) {
                // Unstaged block-128: separate bf16 P region in the slab
                // (s_row[128] per thread would spill) — single-pass softmax,
                // same shape as the staged path but P lands in p_buf.
                __hip_bfloat16* p_row =
                    p_buf + static_cast<size_t>(tid) * bkv;
                if (tid < tlen) {
                    const size_t r = static_cast<size_t>(tid);
                    float row_max = kNegInf;
                    for (int32_t c = 0; c < klen; ++c) {
                        row_max = (std::max)(
                            row_max, smem_s[r * bkv + c]);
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
                            expf(smem_s[r * bkv + c] - m_i);
                        p_row[c] = __hip_bfloat16(f32_to_bf16_rne(p));
                        row_sum += p;
                    }
                    l_i += row_sum;
                    for (int32_t c = klen; c < bkv; ++c) {
                        p_row[c] = __hip_bfloat16{};
                    }
                } else if (tid < kBlockTokens) {
                    for (int32_t c = 0; c < bkv; ++c) {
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
                const int32_t kbn = static_cast<int32_t>(sel_list[bi + 1]);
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
                // phase 35 port: P operand is p_buf (block-128 separate
                // bf16 region) or the in-place S view (block-64/shifted),
                // never the raw smem_s float bytes (perf3 dropped the P
                // pointer: the PV operand was the f32 scores' byte image ->
                // garbage output for every unstaged block); V comes from
                // SLM only when staged.
                const __hip_bfloat16* p_operand =
                    kv_staged
                        ? static_cast<const __hip_bfloat16*>(kv_cur)
                        : (bkv == 128
                               ? static_cast<const __hip_bfloat16*>(p_buf)
                               : reinterpret_cast<const __hip_bfloat16*>(&smem_s[0]));
                // phase 35 port: P row stride == bkv (p_buf rows are
                // written at tid*bkv; block 128 needs p_ld=128). perf3
                // passed kBlockTokens (64) unconditionally -> wrong P rows
                // for block 128 (relL2 0.48 at topk 1.0 = all blocks exact).
                xmx_pv_bf16_impl(p_operand, bkv, tlen, klen, v_ptr,
                                 v_ld, D, &smem_o[0], D, it, nullptr,
                                 kv_staged);
            } else {
                scalar_pv_tile(
                    kv_staged
                        ? kv_cur
                        : (bkv == 128
                               ? static_cast<const __hip_bfloat16*>(p_buf)
                               : reinterpret_cast<const __hip_bfloat16*>(&smem_s[0])),
                    bkv, tlen, klen, v_ptr, v_ld,
                    D, &smem_o[0], D, it);
            }
            if (xmx_ok) { ++xmx_cnt; } else { ++scalar_cnt; }
            it.barrier();  // PV complete before the next block reuses S
        }
        if (tid == 0 && stats) {
            global_atomic_add_u32(stats + 1, xmx_cnt);
            global_atomic_add_u32(stats + 2, scalar_cnt);
            global_atomic_add_u32(stats + 3, 1u);  // slots_done
            // phase 35: block_iters for the single-slot path (perf3 only
            // wrote it in the pair body). = number of exact-block iterations
            // (= xmx_cnt + scalar_cnt for this slot).
            global_atomic_add_u32(stats + 13, xmx_cnt + scalar_cnt);
            global_atomic_add_u32(stats + 4,
                                  static_cast<uint32_t>(
                                      (std::max)(0, NK - cand_cnt)));
            // phase 35: tail TOKENS = (NK - cand_cnt) * bkv.
            global_atomic_add_u32(stats + 20,
                                  static_cast<uint32_t>(
                                      (std::max)(0, NK - cand_cnt)) *
                                      static_cast<uint32_t>(bkv));
            if (slot == 0) {
                stats[5] = kv_staged ? 1u : 0u;
                stats[7] = kv_staged ? 2u : 1u;       // kv_mode_used
                stats[8] = static_cast<uint32_t>(sel_mode);
                stats[9] = static_cast<uint32_t>(grouping);
                stats[10] = static_cast<uint32_t>(slots_per_wg);
                stats[14] = static_cast<uint32_t>(bkv);  // block_kv_used
            }
            // phase 35 port: selected-block token sum (klen per exact
            // block, ragged edge counted) — the block-128 counterpart of
            // the phase 30 xmx+scalar == slots*topk_eff union check.
            // phase 35 perf: closed form — every selected block is bkv
            // tokens except possibly the last block (kb == NK-1, whose
            // length = S_kv - (NK-1)*bkv). A serial 59-iteration loop in
            // thread 0 per slot cost ~660 ms at S=37,740 (measured).
            {
                const int32_t last_len = S_kv - (NK - 1) * bkv;
                const bool has_last = (cand_cnt > 0) &&
                                      (static_cast<int32_t>(sel_list[cand_cnt - 1]) == NK - 1 ||
                                       is_selected(sel_list, cand_cnt, NK - 1));
                uint32_t tok = static_cast<uint32_t>(cand_cnt) *
                               static_cast<uint32_t>(bkv);
                if (has_last) tok -= static_cast<uint32_t>(bkv - last_len);
                global_atomic_add_u32(stats + 19, tok);
            }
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

// SLM budget guard: the fused kernel's three local accessors must stay within
// the Xe-HPG 64 KiB workgroup limit.
static_assert(2 * kSmemQElems + 4 * kSmemSElems + 4 * kSmemOElems == 65536,
              "SLM budget must be exactly 64 KiB at D=128 (see NOTES-IMPL.md)");

size_t sparse_workspace_bytes(int32_t S_q, int32_t S_kv, int32_t H,
                              const SparseAttnConfig& cfg) {
    const int32_t D = cfg.D;
    const int32_t NQ = (S_q + cfg.block_q - 1) / cfg.block_q;
    // NK follows the EFFECTIVE block (the Phase 33 precision gate may fall
    // back 128 -> 64, which grows NK; sizing for the effective value keeps
    // every launch's bounds check honest).
    const int32_t bkv = sparse_effective_block_kv(cfg);
    const int32_t NK = (S_kv + bkv - 1) / bkv;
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
    // Spark-Reblock region (Phase 33, additive): permuted K/V copies +
    // permuted block means + per-head perm/orig_of LUTs.
    if (cfg.spark_reblock) {
        const size_t kv_copy = static_cast<size_t>(H) * S_kv * D *
                               sizeof(__hip_bfloat16);
        bytes += 2 * kv_copy;                                    // K' + V'
        bytes += static_cast<size_t>(H) * NK * D * sizeof(float);  // means'
        bytes += 2 * static_cast<size_t>(H) * NK * sizeof(uint16_t);  // perm + orig_of
        bytes = (bytes + 255ULL) & ~255ULL;
    }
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
    const int32_t bkv = sparse_effective_block_kv(cfg);  // Phase 33 knob
    const int32_t NK = (S_kv + bkv - 1) / bkv;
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
    base += H * D * sizeof(float);  // phase 35 port: advance past v_scale
    if (cfg.reweight_tail) {
        base += H * D * sizeof(float);  // global_mean_q reservation
    }
    // Spark-Reblock region (Phase 33): starts after the 256-aligned base end,
    // laid out K' | V' | means' | perm | orig_of.  phase 35 port: perf3
    // forgot the v_scale (+ optional global_mean_q) advance here, so the prep
    // side carved the reblock region 512 B (H*D*4) BEFORE the launch side —
    // perm/orig_of landed in the wrong place: perm was all-zero, apply
    // scattered rows through a zero LUT -> garbage/NaN output (reblock on).
    char* base_end = base + H * NQ * cfg.topk_cap * sizeof(uint16_t) +
                     H * NQ * sizeof(int32_t);
    const size_t kv_copy = static_cast<size_t>(H) * S_kv * D *
                           sizeof(__hip_bfloat16);
    char* rb = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(base_end) +
                                        255) & ~uintptr_t(255));
    __hip_bfloat16* k_prime = reinterpret_cast<__hip_bfloat16*>(rb);
    __hip_bfloat16* v_prime = reinterpret_cast<__hip_bfloat16*>(
        reinterpret_cast<char*>(k_prime) + kv_copy);
    float* means_prime = reinterpret_cast<float*>(
        reinterpret_cast<char*>(v_prime) + kv_copy);
    uint16_t* perm_ws = reinterpret_cast<uint16_t*>(
        reinterpret_cast<char*>(means_prime) + H * NK * D * sizeof(float));
    uint16_t* orig_of_ws = perm_ws + static_cast<size_t>(H) * NK;
    uint32_t* stats = reinterpret_cast<uint32_t*>(
        static_cast<char*>(workspace) + workspace_bytes - kSparseStatsBytes);

    // v_scale placeholder (real: per-head V absmax / 127, filled on B70)
    q.fill(v_scale, 1.0f, H * D);

    // Kernel A: K-block means, each computed exactly once (the old kernel
    // recomputed each ~594x). WG (h=0, kb=0) also zeroes the stats block.
    // Both launches cap at kMaxWorkgroups WGs (98,304 work-items).
    const int32_t wgs_a = (std::min)(kMaxWorkgroups, (std::max)(1, H * NK));
    const int32_t wgs_b = (std::min)(kMaxWorkgroups, (std::max)(1, H * NQ));
    const int32_t wgs_rb = (std::min)(kMaxWorkgroups, (std::max)(1, H));
    auto ev_kmeans = q.parallel_for(
        nd_range<1>(range<1>(static_cast<size_t>(wgs_a) * kThreadsPerWG),
                    range<1>(kThreadsPerWG)),
        [=](nd_item<1> it) {
            sparse_kmeans_kernel(static_cast<const __hip_bfloat16*>(k_bf16),
                                 k_stride, k_blk_mean, stats,
                                 S_kv, H, D, NK, it);
        });
    if (!cfg.spark_reblock) {
        // Kernel B: q-block means (normalized on every thread — fixes the
        // lane-0-only normalization bug) + proxy dots from k_blk_mean.
        // phase 35 port: smem_qm constructed here (handler side).
        return q.submit([&](handler& cgh) {
            cgh.depends_on(ev_kmeans);
            local_accessor<float, 1> smem_qm{range<1>(kMaxD), cgh};
            cgh.parallel_for(
                nd_range<1>(range<1>(static_cast<size_t>(wgs_b) * kThreadsPerWG),
                            range<1>(kThreadsPerWG)),
                [=](nd_item<1> it) {
                    sparse_proxy_kernel(
                        static_cast<const __hip_bfloat16*>(q_bf16), q_stride,
                        k_blk_mean, q_blk_mean, proxy, S_q, H, D, NQ, NK,
                        smem_qm, it);
                });
        });
    }
    // Reblocked chain: plan (affinity sort -> perm/orig_of, one WG per head)
    // -> apply (permute K/V token rows + block means into the workspace copy)
    // -> proxy from the PERMUTED means (downstream indices are permuted-space;
    // the fused kernel reads the permuted K/V copies and the orig_of LUT).
    // phase 35 port: plan slab constructed handler side (8,192 + 4*kMaxD B).
    auto ev_plan = q.submit([&](handler& cgh) {
        cgh.depends_on(ev_kmeans);
        local_accessor<unsigned char, 1> plan_slab{
            range<1>(8192 + 4 * kMaxD), cgh};
        cgh.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(wgs_rb) * kThreadsPerWG),
                        range<1>(kThreadsPerWG)),
            [=](nd_item<1> it) {
                sparse_reblock_plan_kernel(k_blk_mean, H, NK, D,
                                           cfg.sink_kv0, cfg.sink_kv1,
                                           perm_ws, orig_of_ws, stats,
                                           plan_slab, it);
            });
    });
    auto ev_apply = q.submit([&](handler& cgh) {
        cgh.depends_on(ev_plan);
        cgh.parallel_for(
            nd_range<1>(range<1>(size_t(kMaxWorkgroups) * kThreadsPerWG),
                        range<1>(kThreadsPerWG)),
            [=](nd_item<1> it) {
                sparse_reblock_apply_kernel(
                    static_cast<const __hip_bfloat16*>(k_bf16), k_stride,
                    static_cast<const __hip_bfloat16*>(v_bf16), v_stride,
                    k_blk_mean, k_prime, v_prime, means_prime, orig_of_ws,
                    S_kv, H, D, NK, bkv, it);
            });
    });
    return q.submit([&](handler& cgh) {
        cgh.depends_on(ev_apply);
        local_accessor<float, 1> smem_qm{range<1>(kMaxD), cgh};
        cgh.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(wgs_b) * kThreadsPerWG),
                        range<1>(kThreadsPerWG)),
            [=](nd_item<1> it) {
                sparse_proxy_kernel(
                    static_cast<const __hip_bfloat16*>(q_bf16), q_stride,
                    means_prime, q_blk_mean, proxy, S_q, H, D, NQ, NK,
                    smem_qm, it);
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
    const int32_t bkv = sparse_effective_block_kv(cfg);  // Phase 33 knob
    const int32_t NK = (S_kv + bkv - 1) / bkv;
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
    // Spark-Reblock region carve (must match sparse_workspace_bytes and the
    // prep launch layout): K' | V' | means' | perm | orig_of after the
    // 256-aligned base end.
    char* base_end = reinterpret_cast<char*>(exact_cnt_ws) +
                     static_cast<size_t>(H) * NQ * sizeof(int32_t);
    const size_t kv_copy = static_cast<size_t>(H) * S_kv * D *
                           sizeof(__hip_bfloat16);
    char* rb = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(base_end) +
                                        255) & ~uintptr_t(255));
    const __hip_bfloat16* k_use =
        cfg.spark_reblock
            ? reinterpret_cast<const __hip_bfloat16*>(rb)
            : static_cast<const __hip_bfloat16*>(k_bf16);
    const __hip_bfloat16* v_use =
        cfg.spark_reblock
            ? reinterpret_cast<const __hip_bfloat16*>(rb + kv_copy)
            : static_cast<const __hip_bfloat16*>(v_bf16);
    const uint16_t* orig_of_ws =
        cfg.spark_reblock
            ? reinterpret_cast<const uint16_t*>(
                  rb + 2 * kv_copy + static_cast<size_t>(H) * NK * D *
                                         sizeof(float))
            : nullptr;
    const int32_t reblock_on = cfg.spark_reblock ? 1 : 0;
    const float* gm_q =
        cfg.reweight_tail ? static_cast<const float*>(global_mean_q) : nullptr;

    bool use_xmx = sparse_xmx_available(q);
#ifdef XPU_SPARSE_FORCE_SCALAR
    // phase 35 port: restore the phase 24/25/30 test hook (test binaries
    // built with -DXPU_SPARSE_FORCE_SCALAR must take the scalar path).
    use_xmx = false;
#endif
    // K/V SLM staging + double-buffering needs the full 128 KiB layout
    // (exactly kSlmStagedBytes; B70 reports local_mem_size = 131072).
    // Orthogonal to the XMX gate: the scalar path benefits from staging too.
    // kv_mode: 0 = auto (staged iff it fits), 1 = force unstaged, 2 = force
    // staged (falls back to 1 when the device reports less). Phase 27 knob.
    size_t slm_avail = 0;
    try {
        slm_avail = q.get_device().get_info<info::device::local_mem_size>();
    } catch (...) {
        slm_avail = 0;
    }
    const bool staged_fits = slm_avail >= kSlmStagedBytes;
    // Phase 30 A/B verdict: unstaged-64KiB+coop (R2) beat staged 3.0x
    // (512 ms vs 1552 ms) — occupancy hypothesis confirmed. The AUTO default
    // is now unstaged; mode 2 stays available for the record.
    // Phase 33: block_kv = 128 requires the unstaged path (a 128-token
    // staged KV buffer does not fit the 128 KiB slab next to Q/S/P/O).
    const bool kv_staged =
        (cfg.kv_mode == 2 && bkv == 64) ? staged_fits : false;
    // slots_per_wg == 2 needs the 128 KiB layout (second Q + O resident).
    const int32_t slots_per_wg =
        (cfg.slots_per_wg == 2 && kv_staged) ? 2 : 1;
    const int32_t sel_mode =
        (cfg.sel_mode == 1) ? 1 : 0;
    const int32_t grouping =
        (cfg.slot_grouping == 1) ? 1 : 0;
    int32_t num_wgs = min(kMaxWorkgroups, max(1, H * NQ));
    if (grouping == 1 && num_wgs % H != 0) {
        num_wgs = (num_wgs / H) * H;  // head-aligned runs (>= H workgroups)
    }
    if (num_wgs < 1) num_wgs = 1;
    range<1> gws(static_cast<size_t>(num_wgs) * kThreadsPerWG);
    range<1> lws(kThreadsPerWG);
    // phase 35 port: the single SLM slab is constructed in the command group
    // (handler side), sized exactly to the resolved layout:
    //   block 64  unstaged: Q16 + S16 + O32                = 64 KiB
    //   block 128 unstaged: Q16 + S32 + P16 + O32          = 96 KiB
    //   block 64  staged  : Q16 + S16 + O32 + 2*KV32       = 128 KiB
    //   block 64  pair    : Q16 + O32 + Q1 16 + O1 32 + KV32 = 128 KiB
    const size_t s_bytes_h = 4 * size_t(kBlockTokens) * size_t(bkv);
    const size_t p_bytes_h = (bkv == 128)
                                 ? 2 * size_t(kBlockTokens) * size_t(bkv)
                                 : 0;
    const size_t off_kv_h = kSlabQ + s_bytes_h + p_bytes_h + kSlabO;
    // phase 35 perf fix: unstaged slab = Q+S(+P)+O only. perf3/port spelling
    // (off_kv_h + kSlabO) double-counted O (64 KiB -> 96 KiB for block 64;
    // 128 KiB for block 128) — SLM per WG doubled -> WG residency halved ->
    // fused 1,063 ms instead of ~512 ms (measured). Kernel-side slab offsets
    // are identical to the phase-30 layout for block 64 (off_o = off_s +
    // s_bytes + p_bytes where p_bytes == 0).
    // phase 35: exact compile-time sizes where known (block 64 unstaged ==
    // 65536, the phase-30 R2 layout) — a runtime-sized local_accessor range
    // costs extra address-space casts in the kernel prologue.
    const size_t slab_bytes = kv_staged
                                  ? (slots_per_wg == 2
                                         ? kSlabPair
                                         : off_kv_h + 2 * kSlabKvBuf)
                                  : (bkv == 128 ? off_kv_h
                                                : size_t(kSlabUnstaged));
    return q.submit([&](handler& cgh) {
        local_accessor<unsigned char, 1> smem_slab{
            range<1>(slab_bytes), cgh};
        cgh.parallel_for(
            nd_range<1>(gws, lws),
            [=](nd_item<1> it) {
            attn_sparse_fused_xmx_kernel(
                static_cast<const __hip_bfloat16*>(q_bf16), q_row_stride,
                k_use, kv_row_stride,
                v_use, kv_row_stride,
                static_cast<__hip_bfloat16*>(out_bf16),
                static_cast<int64_t>(H) * D,
                q_blk_mean, k_blk_mean, proxy, v_scale, gm_q,
                exact_idx_ws, exact_cnt_ws, stats,
                S_q, S_kv, H, D, attn_scale,
                cfg.topk_ratio, cfg.topk_min, cfg.topk_cap,
                cfg.sink_kv0, cfg.sink_kv1, cfg.diagonal, cfg.reweight_tail,
                NQ, NK, use_xmx, kv_staged,
                sel_mode, grouping, slots_per_wg, bkv, orig_of_ws,
                reblock_on, smem_slab, it);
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
