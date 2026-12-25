// xmx_tiling.hpp — tile-plan math shared by the XMX joint_matrix GEMM kernels
// (device) and the host parity tests (pure C++, no SYCL includes).
//
// phase 37: XMX fast-path work item (NIMNIM). The B70 int8 joint_matrix
// supports ONLY uint8/sint8 x uint8/sint8 -> sint32 with N=16, K=32, max M=8
// (device matrix_combinations query, Phase 36); the 16x64 sint32 probe that
// violated those limits threw a device-side exception and reset a bcs engine
// (26->27). Everything here is therefore written for IN-SPEC tiles only:
//   int8 : TM=8, TN=16, TK=32   (accumulator sint32, exact integer math)
//   bf16 : TM=16, TN=16, TK=16  and  TM=32, TN=64, TK=32  (fp32 accumulator)
// plus the 98,304 work-items-per-launch cap (batched launches, like for_each_1d).
//
// The host tests (tests/test_xmx_tiling.cpp) enumerate the SAME block decode
// the device kernel uses and assert exact [M x N] coverage with no double
// writes — the failure class that caused the Phase 36 incident is caught on
// the host, before any device run.
#pragma once

#include <cstdint>

namespace xpu_qwen3vl {
namespace xmx {

// Port cap: max work-items per single kernel launch (same constant the scalar
// kernels batch with in for_each_1d).
constexpr int64_t kMaxWorkItemsPerLaunch = 98304;
// joint_matrix kernels run one output tile per SUBGROUP. We pin
// [[intel::reqd_sub_group_size(16)]] and use local size 64 (4 subgroups/work-group).
constexpr int64_t kSubgroupSize = 16;
constexpr int64_t kSubgroupsPerWorkGroup = 4;
constexpr int64_t kLocalSize = kSubgroupSize * kSubgroupsPerWorkGroup;  // 64

// Worst-case sint32 accumulator load: the int8 XMX GEMM accumulates
// sum_k a_int8 * w_int8 exactly in sint32. |a|,|w| <= 127 (values are clamped
// to [-127,127] at quantisation; the K dimension maxes at intermediate_size
// = 25600), so the accumulator can never overflow int32. Garbage (unwritten)
// tail rows of the padded activation buffer are also int8 -> same bound.
constexpr int64_t kMaxGemmK = 25600;
constexpr int64_t kInt8AccMax = kMaxGemmK * 127 * 127;  // 412,902,400 < 2^31
static_assert(kInt8AccMax < 2147483647LL, "int8 XMX accumulator must fit sint32");

struct TilePlan {
    // problem
    int64_t M = 0, N = 0, K = 0;
    int64_t TM = 0, TN = 0, TK = 0;
    // derived
    int64_t mtiles = 0;    // ceil(M / TM)   (last tile covers rows M..mtiles*TM-1)
    int64_t ntiles = 0;    // N / TN         (gated: N % TN == 0)
    int64_t ksteps = 0;    // K / TK         (gated: K % TK == 0)
    int64_t blocks = 0;    // mtiles * ntiles output tiles (one subgroup each)
    int64_t blocks_per_launch = 0;
    int64_t launches = 0;
    int64_t work_items_per_launch = 0;
    int64_t pad_rows = 0;  // mtiles * TM (>= M); reads of rows >= M are masked
    bool ok = false;       // false => caller must fall back (fail-closed)
};

// Plan a tiled GEMM launch set. Returns ok=false when the shape does not fit
// the tile (N or K not a multiple) — the caller then uses the scalar kernel.
// The work-item cap is honored by splitting `blocks` into several launches of
// at most kMaxWorkItemsPerLaunch work-items each (blocks_per_launch is rounded
// down to a multiple of kSubgroupsPerWorkGroup so every launch is a whole
// number of work-groups of kLocalSize work-items).
inline TilePlan plan_tiles(int64_t M, int64_t N, int64_t K,
                           int64_t TM, int64_t TN, int64_t TK) {
    TilePlan p;
    p.M = M; p.N = N; p.K = K; p.TM = TM; p.TN = TN; p.TK = TK;
    if (M <= 0 || N <= 0 || K <= 0) return p;
    if (N % TN != 0 || K % TK != 0) return p;   // fail-closed: no partial tiles
    p.mtiles = (M + TM - 1) / TM;
    p.ntiles = N / TN;
    p.ksteps = K / TK;
    p.blocks = p.mtiles * p.ntiles;
    p.pad_rows = p.mtiles * TM;
    const int64_t sg_cap = kMaxWorkItemsPerLaunch / kSubgroupSize;              // 6144
    int64_t bpl = (sg_cap / kSubgroupsPerWorkGroup) * kSubgroupsPerWorkGroup;   // 6144
    p.blocks_per_launch = (p.blocks < bpl) ? p.blocks : bpl;
    p.launches = (p.blocks + p.blocks_per_launch - 1) / p.blocks_per_launch;
    p.work_items_per_launch = p.blocks_per_launch * kSubgroupSize;
    p.ok = true;
    return p;
}

// Block index -> output-tile origin. The device kernel decodes:
//   global block id = launch_base + work_group_linear_id * kSubgroupsPerWorkGroup
//                     + sub_group_linear_id;  block = mt * ntiles + nt.
// Host tests replay this exact decode and assert full [0,M) x [0,N) coverage.
inline void tile_origin(int64_t ntiles, int64_t TM, int64_t TN, int64_t block,
                        int64_t* m0, int64_t* n0) {
    const int64_t mt = block / ntiles;
    const int64_t nt = block - mt * ntiles;
    *m0 = mt * TM;
    *n0 = nt * TN;
}

inline void block_to_mn(const TilePlan& p, int64_t block, int64_t* m0, int64_t* n0) {
    tile_origin(p.ntiles, p.TM, p.TN, block, m0, n0);
}

// Raw per-launch accumulator scratch (fp32 / sint32 union): one entry per
// output element of every tile in a launch. Sized for the largest in-spec
// tile (32x64) at the full blocks-per-launch cap = 48 MiB. Reserved in
// plan_device_bytes(); only touched by the xmx fast paths.
constexpr int64_t kMaxBlocksPerLaunch =
    (kMaxWorkItemsPerLaunch / kSubgroupSize / kSubgroupsPerWorkGroup) * kSubgroupsPerWorkGroup;
constexpr int64_t kMaxTileElems = 32 * 64;
constexpr int64_t kAccScratchBytes = kMaxBlocksPerLaunch * kMaxTileElems * 4;  // 48 MiB

}  // namespace xmx
}  // namespace xpu_qwen3vl
