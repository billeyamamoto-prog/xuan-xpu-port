// xmx_fastpath.cpp — XMX joint_matrix fast paths for the TE GEMMs (phase 37).
//
// EXPERIMENTAL, default OFF. Compiled-in only with -DTE_ENABLE_XMX_FASTPATH
// (B70 / oneAPI 2026.2); without it every entry point fail-closes (returns
// false) and the callers use the gold-faithful scalar kernels.
//
// Safety notes (Phase 36 incident: an out-of-spec 16x64 sint32 joint_matrix
// tile threw a device-side exception and reset a bcs engine 26->27):
//   * Only IN-SPEC tiles are instantiated: int8 = 8x16x32 (the ONLY int8 combo
//     the B70 query reports: sint8/uint8 x sint8/uint8 -> sint32, N=16, K=32,
//     max M=8); bf16 = 16x16x16 and 32x64x32 (fp32 accumulator).
//   * The tile set is gated at runtime by the device matrix_combinations query
//     (query_caps) BEFORE any joint_matrix code is enqueued, and by shape
//     checks (N/TN, K/TK, buffer rows, scratch bytes) in the wrappers.
//   * The joint_matrix API surface is limited to load / fill / mad / store.
//     The scaled + row-masked write-back is done by a plain elementwise
//     "unpack" kernel (for_each_1d — same batching and work-item cap as every
//     other kernel in this module); no joint_matrix_apply dependence.
//   * Single-launch work-item cap 98,304 is honored by batched launches
//     (xmx_tiling.hpp plan); each launch's global size is rounded up to a
//     multiple of the 64-wide local size and out-of-range blocks return early.
//   * Accumulators: int8 path accumulates EXACTLY in sint32 (|sum| <=
//     K*127*127 < 2^31, xmx_tiling.hpp static_assert); bf16 path uses the
//     hardware fp32 accumulator.
//
// Header-path note: the joint_matrix types are aliased once below. If the
// installed oneAPI 2026.2 headers place them directly under
// sycl::ext::oneapi::experimental (without the matrix:: scope), change the
// single `namespace xmatrix` alias — that is a host-side compile-time fix,
// never a device-side risk.
//
// PROTOTYPE: this environment has no DPC++/B70, so this file has NOT been
// compiled. Run tests/xmx_inspec_probe.cpp on the B70 FIRST (it exercises
// exactly these code paths on tiny shapes, under the gated runner).

#include "xmx_fastpath.hpp"

#include "sycl_kernels.hpp"     // for_each_1d (unpack kernels, cap batching)
#include "xmx_tiling.hpp"

#include <algorithm>
#include <exception>
#include <cstdio>

namespace xpu_qwen3vl {
using namespace sycl;   // phase 39 fix: the stub build needs this (real oneAPI resolves ::sycl::queue from the global alias)
namespace xmx {

// ---------------------------------------------------------------------------
// Caps query (B70). Host builds without TE_ENABLE_XMX_FASTPATH never touch the
// device query and report "nothing supported" (fail-closed).
// ---------------------------------------------------------------------------
#ifndef TE_ENABLE_XMX_FASTPATH

const Caps& query_caps(queue&) {
    static Caps none;   // queried=true, every path false -> fail-closed
    none.queried = true;
    return none;
}

void print_combinations(queue&, std::ostream& os) {
    os << "xmx: TE_ENABLE_XMX_FASTPATH not defined; no device matrix query "
          "(build with -fsycl -DTE_ENABLE_XMX_FASTPATH on the B70)\n";
}

bool i8_supported(const Caps&, int64_t, int64_t, int64_t) { return false; }
bool bf16_supported(const Caps&, int64_t, int64_t, int64_t) { return false; }

bool i8_gemm(queue&, const int8_t*, const float*, const int8_t*, const float*,
             float*, int32_t, int32_t, int32_t, int32_t, void*, size_t,
             std::string* err) {
    if (err) *err = "xmx i8 gemm: not compiled (TE_ENABLE_XMX_FASTPATH undefined)";
    return false;
}

bool f32i8w_bf16_gemm(queue&, const void*, const void*, const float*, float*,
                      int32_t, int32_t, int32_t, int32_t, void*, size_t,
                      std::string* err) {
    if (err) *err = "xmx bf16 gemm: not compiled (TE_ENABLE_XMX_FASTPATH undefined)";
    return false;
}

#else  // TE_ENABLE_XMX_FASTPATH — real device implementation (B70 only)

namespace {

// oneAPI 2024..2026 headers: joint_matrix lives under
// sycl::ext::oneapi::experimental::matrix.
namespace xmatrix = sycl::ext::oneapi::experimental::matrix;

// sycl::ext::oneapi::bfloat16 and the module's __hip_bfloat16 (superbuild
// stub) are both 2-byte RNE brain-float bit layouts; the bf16 mirrors are
// written through __hip_bfloat16* (module kernels) and read through
// sycl::ext::oneapi::bfloat16* (joint_matrix_load). tests/xmx_inspec_probe.cpp
// verifies the bit-identity of both conversions once on the B70.
using sycl_bf16 = sycl::ext::oneapi::bfloat16;

// phase 39: oneAPI 2026.2 joint_matrix_load/store take a multi_ptr (not a raw
// pointer).  address_space_cast is the documented legacy-decorated spelling.
template <typename T, sycl::access::address_space AS>
inline sycl::multi_ptr<T, AS> jm_ptr(T* p) {
    return sycl::address_space_cast<AS, sycl::access::decorated::legacy>(p);
}

// matrix_type enum values as reported by the B70 query (Phase 36 report §5.1):
// 0=bf16 1=fp16 2=tf32 3=fp32 4=fp64 5=sint8 6=sint16 7=sint32 8=sint64
// 9=uint8 10=uint16 11=uint32 12=uint64.  We compare integer values so the
// matcher does not depend on the enum's C++ spelling.
constexpr int kMtBf16 = 0, kMtFp32 = 3, kMtSint8 = 5, kMtSint32 = 7, kMtUint8 = 9;

}  // namespace

const Caps& query_caps(queue& q) {
    static Caps cached;
    if (cached.queried) return cached;
    try {
        namespace xm = sycl::ext::oneapi::experimental;
        sycl::device dev = q.get_device();
        const auto combos = dev.get_info<xm::info::device::matrix_combinations>();
        for (const auto& cb : combos) {
            const int at = static_cast<int>(cb.atype);
            const int bt = static_cast<int>(cb.btype);
            const int ct = static_cast<int>(cb.ctype);
            const int ms = static_cast<int>(cb.msize);
            const int ns = static_cast<int>(cb.nsize);
            const int ks = static_cast<int>(cb.ksize);
            // int8: sint8/uint8 x sint8/uint8 -> sint32, N=16, K=32, M<=8.
            // (Phase 36 query: "a=9,b=9,c=7,d=7  n=16 k=32  max m=8" plus the
            // sint8 variant a=5,b=5.  msize==0 means m is not pinned by the
            // combo; the tile we use is m=8 either way.)
            const bool i8_ab = (at == kMtSint8 || at == kMtUint8) &&
                               (bt == kMtSint8 || bt == kMtUint8);
            if (i8_ab && ct == kMtSint32 && ns == 16 && ks == 32 &&
                (ms == 8 || ms == 0)) {
                cached.i8_8x16x32 = true;
            }
            // bf16: bf16 x bf16 -> fp32 accumulator.
            if (at == kMtBf16 && bt == kMtBf16 && ct == kMtFp32) {
                if (ms == 16 && ns == 16 && ks == 16) cached.bf16_16x16x16 = true;
                if (ms == 32 && ns == 64 && ks == 32) cached.bf16_32x64x32 = true;
            }
        }
        cached.queried = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[xmx] matrix_combinations query failed: %s "
                             "(fast paths disabled)\n", e.what());
        cached = Caps{};
        cached.queried = true;   // do not re-throw on every call
    }
    return cached;
}

void print_combinations(queue& q, std::ostream& os) {
    namespace xm = sycl::ext::oneapi::experimental;
    sycl::device dev = q.get_device();
    os << "[xmx] device: " << dev.get_info<sycl::info::device::name>().c_str() << "\n";
    try {
        const auto combos = dev.get_info<xm::info::device::matrix_combinations>();
        os << "[xmx] matrix_combinations: " << combos.size() << " entries\n";
        for (const auto& cb : combos) {
            os << "[xmx]   atype=" << static_cast<int>(cb.atype)
               << " btype=" << static_cast<int>(cb.btype)
               << " ctype=" << static_cast<int>(cb.ctype)
               << " dtype=" << static_cast<int>(cb.dtype)
               << " m=" << cb.msize << " n=" << cb.nsize << " k=" << cb.ksize << "\n";
        }
        const Caps& c = query_caps(q);
        os << "[xmx] caps: i8_8x16x32=" << c.i8_8x16x32
           << " bf16_16x16x16=" << c.bf16_16x16x16
           << " bf16_32x64x32=" << c.bf16_32x64x32 << "\n";
    } catch (const std::exception& e) {
        os << "[xmx] matrix_combinations query failed: " << e.what() << "\n";
    }
}

bool i8_supported(const Caps& c, int64_t M, int64_t N, int64_t K) {
    if (!c.i8_8x16x32) return false;
    if (M <= 0 || N <= 0 || K <= 0) return false;
    if (N % 16 != 0 || K % 32 != 0) return false;
    if (K > kMaxGemmK) return false;          // sint32 accumulator bound
    return plan_tiles(M, N, K, 8, 16, 32).ok;
}

bool bf16_supported(const Caps& c, int64_t M, int64_t N, int64_t K) {
    if (M <= 0 || N <= 0 || K <= 0) return false;
    if (c.bf16_32x64x32 && N % 64 == 0 && K % 32 == 0) return true;
    if (c.bf16_16x16x16 && N % 16 == 0 && K % 16 == 0) return true;
    return false;
}

// ---------------------------------------------------------------------------
// int8 XMX GEMM. One subgroup computes one 8x16 output tile:
//   acc(sint32) = sum over K/32 steps of joint_matrix_mad(a 8x32, b 32x16 trans)
//   y[m,n] = f32(acc[m,n]) * (a_scale[m] * w_scale[n])      (m < M only)
// The per-launch raw accumulators land in acc_scratch (sint32 view,
// [blocks_in_launch x 8 x 16]); the unpack kernel applies scales + masking.
// ---------------------------------------------------------------------------
bool i8_gemm(queue& q, const int8_t* a_i8, const float* a_scale,
             const int8_t* w_i8, const float* w_scale,
             float* y_f32, int32_t M, int32_t N, int32_t K,
             int32_t a_rows_padded, void* acc_scratch, size_t scratch_bytes,
             std::string* err) {
    const Caps& c = query_caps(q);
    if (!i8_supported(c, M, N, K)) {
        if (err) *err = "xmx i8 gemm: unsupported device/shape";
        return false;
    }
    const TilePlan p = plan_tiles(M, N, K, 8, 16, 32);
    if (static_cast<int64_t>(a_rows_padded) < p.pad_rows) {
        if (err) *err = "xmx i8 gemm: activation rows not padded for tiles";
        return false;
    }
    const size_t need = static_cast<size_t>(p.blocks_per_launch) * 8 * 16 * sizeof(int32_t);
    if (!acc_scratch || scratch_bytes < need) {
        if (err) *err = "xmx i8 gemm: accumulator scratch too small";
        return false;
    }
    int32_t* scr = static_cast<int32_t*>(acc_scratch);

    for (int64_t launch = 0; launch < p.launches; ++launch) {
        const int64_t base = launch * p.blocks_per_launch;
        const int64_t nblk = std::min<int64_t>(p.blocks_per_launch, p.blocks - base);
        const size_t global = static_cast<size_t>(
            ((nblk * kSubgroupSize + kLocalSize - 1) / kLocalSize) * kLocalSize);
        {
            const int8_t* a = a_i8;
            const int8_t* w = w_i8;
            int32_t* scrv = scr;
            const int64_t ntiles = p.ntiles;
            const int64_t K64 = K;
            const int64_t blkbase = base;
            const int64_t nblk64 = nblk;
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocalSize)),
                    [=](sycl::nd_item<1> it) [[intel::reqd_sub_group_size(16)]] {
                        const int64_t blk = blkbase +
                            static_cast<int64_t>(it.get_group_linear_id()) *
                                kSubgroupsPerWorkGroup +
                            it.get_sub_group().get_group_linear_id();
                        if (blk >= blkbase + nblk64) return;
                        int64_t m0, n0;
                        tile_origin(ntiles, 8, 16, blk - blkbase, &m0, &n0);
                        xmatrix::joint_matrix<sycl::sub_group, int8_t,
                                              xmatrix::use::a, 8, 32,
                                              xmatrix::layout::row_major> ma;
                        xmatrix::joint_matrix<sycl::sub_group, int8_t,
                                              xmatrix::use::b, 32, 16,
                                              xmatrix::layout::col_major> mb;
                        xmatrix::joint_matrix<sycl::sub_group, int32_t,
                                              xmatrix::use::accumulator, 8, 16> acc;
                        xmatrix::joint_matrix_fill(it.get_sub_group(), acc, int32_t(0));
                        const int8_t* abase = a + m0 * K64;
                        const int8_t* wbase = w + n0 * K64;
                        for (int64_t kt = 0; kt < K64 / 32; ++kt) {
                            xmatrix::joint_matrix_load(
                                it.get_sub_group(), ma,
                                jm_ptr<const int8_t, sycl::access::address_space::global_space>(
                                    abase + kt * 32),
                                static_cast<size_t>(K64));
                            xmatrix::joint_matrix_load(
                                it.get_sub_group(), mb,
                                jm_ptr<const int8_t, sycl::access::address_space::global_space>(
                                    wbase + kt * 32),
                                static_cast<size_t>(K64));
                            xmatrix::joint_matrix_mad(it.get_sub_group(), acc, ma, mb, acc);
                        }
                        // raw tile -> scratch[block][8][16], ld = 16
                        xmatrix::joint_matrix_store(
                            it.get_sub_group(), acc,
                            jm_ptr<int32_t, sycl::access::address_space::global_space>(
                                scrv + static_cast<size_t>(blk - blkbase) * (8 * 16)),
                            16, xmatrix::layout::row_major);
                    });
            });
        }
        // unpack: y[m,n] = f32(acc) * a_scale[m] * w_scale[n], rows m < M only.
        const int64_t elems = nblk * 8 * 16;
        const int64_t ntiles = p.ntiles;
        const int32_t* scrv = scr;
        const float* as = a_scale;
        const float* ws = w_scale;
        float* y = y_f32;
        const int64_t M64 = M, N64 = N;
        kernels::for_each_1d(q, elems, [=](int64_t g, int64_t /*total*/) {
            const int64_t blk = g / (8 * 16);
            const int64_t rc = g - blk * (8 * 16);
            const int64_t r = rc / 16;
            const int64_t cc = rc - r * 16;
            int64_t m0, n0;
            tile_origin(ntiles, 8, 16, blk, &m0, &n0);
            const int64_t m = m0 + r;
            if (m >= M64) return;
            const int64_t n = n0 + cc;
            y[m * N64 + n] = static_cast<float>(scrv[g]) * (as[m] * ws[n]);
        });
    }
    return true;
}

// ---------------------------------------------------------------------------
// bf16 XMX GEMM (gold-faithful modulo the fp32->bf16 activation rounding):
//   acc(f32) = sum over K/TK steps of joint_matrix_mad(a bf16, b bf16 trans)
//   y[m,n] = acc[m,n] * w_scale[n]                            (m < M only)
// Tiles: 32x64x32 when the device query confirms it (fewer subgroups),
// otherwise 16x16x16. Weights stay int8 in VRAM; the caller maintains the
// per-GEMM bf16 mirrors (a: RNE fp32->bf16, w: exact int8->bf16).
// ---------------------------------------------------------------------------
namespace {

template <int TM, int TN, int TK>
bool bf16_gemm_impl(queue& q, const sycl_bf16* a_bf16, const sycl_bf16* w_bf16,
                    const float* w_scale, float* y_f32,
                    int32_t M, int32_t N, int32_t K,
                    int32_t a_rows_padded, void* acc_scratch, size_t scratch_bytes,
                    std::string* err) {
    const TilePlan p = plan_tiles(M, N, K, TM, TN, TK);
    if (!p.ok) {
        if (err) *err = "xmx bf16 gemm: shape does not fit tile";
        return false;
    }
    if (static_cast<int64_t>(a_rows_padded) < p.pad_rows) {
        if (err) *err = "xmx bf16 gemm: activation rows not padded for tiles";
        return false;
    }
    const size_t need = static_cast<size_t>(p.blocks_per_launch) * TM * TN * sizeof(float);
    if (!acc_scratch || scratch_bytes < need) {
        if (err) *err = "xmx bf16 gemm: accumulator scratch too small";
        return false;
    }
    float* scr = static_cast<float*>(acc_scratch);

    for (int64_t launch = 0; launch < p.launches; ++launch) {
        const int64_t base = launch * p.blocks_per_launch;
        const int64_t nblk = std::min<int64_t>(p.blocks_per_launch, p.blocks - base);
        const size_t global = static_cast<size_t>(
            ((nblk * kSubgroupSize + kLocalSize - 1) / kLocalSize) * kLocalSize);
        {
            const sycl_bf16* a = a_bf16;
            const sycl_bf16* w = w_bf16;
            float* scrv = scr;
            const int64_t ntiles = p.ntiles;
            const int64_t K64 = K;
            const int64_t blkbase = base;
            const int64_t nblk64 = nblk;
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocalSize)),
                    [=](sycl::nd_item<1> it) [[intel::reqd_sub_group_size(16)]] {
                        const int64_t blk = blkbase +
                            static_cast<int64_t>(it.get_group_linear_id()) *
                                kSubgroupsPerWorkGroup +
                            it.get_sub_group().get_group_linear_id();
                        if (blk >= blkbase + nblk64) return;
                        int64_t m0, n0;
                        tile_origin(ntiles, TM, TN, blk - blkbase, &m0, &n0);
                        xmatrix::joint_matrix<sycl::sub_group, sycl_bf16,
                                              xmatrix::use::a, TM, TK,
                                              xmatrix::layout::row_major> ma;
                        xmatrix::joint_matrix<sycl::sub_group, sycl_bf16,
                                              xmatrix::use::b, TK, TN,
                                              xmatrix::layout::col_major> mb;
                        xmatrix::joint_matrix<sycl::sub_group, float,
                                              xmatrix::use::accumulator, TM, TN> acc;
                        xmatrix::joint_matrix_fill(it.get_sub_group(), acc, 0.0f);
                        const sycl_bf16* abase = a + m0 * K64;
                        const sycl_bf16* wbase = w + n0 * K64;
                        for (int64_t kt = 0; kt < K64 / TK; ++kt) {
                            xmatrix::joint_matrix_load(
                                it.get_sub_group(), ma,
                                jm_ptr<const sycl_bf16, sycl::access::address_space::global_space>(
                                    abase + kt * TK),
                                static_cast<size_t>(K64));
                            xmatrix::joint_matrix_load(
                                it.get_sub_group(), mb,
                                jm_ptr<const sycl_bf16, sycl::access::address_space::global_space>(
                                    wbase + kt * TK),
                                static_cast<size_t>(K64));
                            xmatrix::joint_matrix_mad(it.get_sub_group(), acc, ma, mb, acc);
                        }
                        xmatrix::joint_matrix_store(
                            it.get_sub_group(), acc,
                            jm_ptr<float, sycl::access::address_space::global_space>(
                                scrv + static_cast<size_t>(blk - blkbase) * (TM * TN)),
                            TN, xmatrix::layout::row_major);
                    });
            });
        }
        const int64_t elems = nblk * TM * TN;
        const int64_t ntiles = p.ntiles;
        const float* scrv = scr;
        const float* ws = w_scale;
        float* y = y_f32;
        const int64_t M64 = M, N64 = N;
        kernels::for_each_1d(q, elems, [=](int64_t g, int64_t /*total*/) {
            const int64_t blk = g / (TM * TN);
            const int64_t rc = g - blk * (TM * TN);
            const int64_t r = rc / TN;
            const int64_t cc = rc - r * TN;
            int64_t m0, n0;
            tile_origin(ntiles, TM, TN, blk, &m0, &n0);
            const int64_t m = m0 + r;
            if (m >= M64) return;
            const int64_t n = n0 + cc;
            y[m * N64 + n] = scrv[g] * ws[n];
        });
    }
    return true;
}

}  // namespace

bool f32i8w_bf16_gemm(queue& q, const void* a_bf16, const void* w_bf16,
                      const float* w_scale, float* y_f32,
                      int32_t M, int32_t N, int32_t K,
                      int32_t a_rows_padded, void* acc_scratch,
                      size_t scratch_bytes, std::string* err) {
    const Caps& c = query_caps(q);
    const sycl_bf16* a = static_cast<const sycl_bf16*>(a_bf16);
    const sycl_bf16* w = static_cast<const sycl_bf16*>(w_bf16);
    // phase 39 (B70, oneAPI 2026.2.1): the device query DOES list the bf16
    // 32x64x32 combo, but the compiler cannot build that tile: submitting it
    // fails at device JIT with `undefined reference to
    // __builtin_spriv_OpJointMatrixLoadINTEL_PackedB_ColumnMajor_SG16_32x64_
    // i16_64_...` (host-side sycl::exception from submit; no engine reset,
    // reset 27->27).  The 16x16x16 tile was verified bit-exact by
    // tests/xmx_inspec_probe.cpp (relL2 0.0, M=16 and M=7 tail).  So the
    // 16x16x16 tile is the default; 32x64x32 only via TE_XMX_BF16_TILE=32x64
    // (for a future compiler that has the builtin).
    const char* tile_env = std::getenv("TE_XMX_BF16_TILE");
    const bool want32 = tile_env && tile_env[0] && tile_env[0] == '3' &&
                        tile_env[1] == '2';
    if (want32 && c.bf16_32x64x32 && N % 64 == 0 && K % 32 == 0)
        return bf16_gemm_impl<32, 64, 32>(q, a, w, w_scale, y_f32, M, N, K,
                                          a_rows_padded, acc_scratch, scratch_bytes, err);
    if (c.bf16_16x16x16 && N % 16 == 0 && K % 16 == 0)
        return bf16_gemm_impl<16, 16, 16>(q, a, w, w_scale, y_f32, M, N, K,
                                          a_rows_padded, acc_scratch, scratch_bytes, err);
    if (c.bf16_32x64x32 && N % 64 == 0 && K % 32 == 0)
        return bf16_gemm_impl<32, 64, 32>(q, a, w, w_scale, y_f32, M, N, K,
                                          a_rows_padded, acc_scratch, scratch_bytes, err);
    if (err) *err = "xmx bf16 gemm: unsupported device/shape";
    return false;
}

#endif  // TE_ENABLE_XMX_FASTPATH

}  // namespace xmx
}  // namespace xpu_qwen3vl
