// test_xmx_tiling.cpp — replays the XMX kernel's block decode on the host and
// asserts exact [M x N] coverage, no double writes, cap-compliant launches.
// This is the host-side guard for the failure class that caused the Phase 36
// bcs engine reset (out-of-spec tile / decode errors): the decode here is the
// SAME code the device kernel uses (xmx_tiling.hpp).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/xmx_tiling.hpp"

using namespace xpu_qwen3vl;   // phase 39 fix: xmx:: lives in xpu_qwen3vl

namespace {

int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); \
    std::printf("\n"); ++g_fail; } } while (0)

// Real MiniMax-H3 TE GEMM shapes (Phase 36 report §5.1) + long-seq + mini-model.
struct Shape { int64_t M, N, K; };
const Shape kShapes[] = {
    {7, 8192, 5120}, {16, 8192, 5120}, {30, 8192, 5120},
    {7, 1024, 5120}, {16, 1024, 5120}, {30, 1024, 5120},
    {7, 5120, 8192}, {16, 5120, 8192}, {30, 5120, 8192},
    {7, 25600, 5120}, {16, 25600, 5120}, {30, 25600, 5120},
    {7, 5120, 25600}, {16, 5120, 25600}, {30, 5120, 25600},
    {512, 25600, 5120}, {1024, 25600, 5120}, {1024, 5120, 25600},
    // mini parity model (tests/test_end_to_end.cpp)
    {7, 256, 256}, {16, 128, 256}, {30, 256, 256},
};

struct TileSet { int64_t TM, TN, TK; const char* name; };
const TileSet kTiles[] = {
    {8, 16, 32, "int8 8x16x32"},
    {16, 16, 16, "bf16 16x16x16"},
    {32, 64, 32, "bf16 32x64x32"},
};

void test_coverage_and_cap() {
    for (const TileSet& t : kTiles) {
        for (const Shape& s : kShapes) {
            const xmx::TilePlan p = xmx::plan_tiles(s.M, s.N, s.K, t.TM, t.TN, t.TK);
            CHECK(p.ok, "%s %zux%zux%zu: plan rejected", t.name,
                  size_t(s.M), size_t(s.N), size_t(s.K));
            if (!p.ok) continue;
            CHECK(p.work_items_per_launch <= xmx::kMaxWorkItemsPerLaunch,
                  "%s %zux%zux%zu: work-items/launch %zu > cap %zu", t.name,
                  size_t(s.M), size_t(s.N), size_t(s.K),
                  size_t(p.work_items_per_launch), size_t(xmx::kMaxWorkItemsPerLaunch));
            CHECK(p.mtiles * t.TM >= s.M, "pad_rows must cover M");
            CHECK((s.N % t.TN) == 0 && p.ntiles == s.N / t.TN, "ntiles math");
            CHECK((s.K % t.TK) == 0 && p.ksteps == s.K / t.TK, "ksteps math");
            // replay the decode: every (m,n) written exactly once
            std::vector<uint8_t> seen(size_t(s.M) * size_t(s.N), 0);
            int64_t writes = 0;
            for (int64_t launch = 0; launch < p.launches; ++launch) {
                const int64_t base = launch * p.blocks_per_launch;
                const int64_t nblk = (p.blocks_per_launch < p.blocks - base)
                                         ? p.blocks_per_launch : (p.blocks - base);
                CHECK(nblk > 0, "empty launch");
                for (int64_t lb = 0; lb < nblk; ++lb) {
                    // phase 39 fix: the device kernel decodes the GLOBAL block id
                    // (blkbase + local); the original test replayed the local id
                    // for every launch -> every launch after the first double-wrote.
                    const int64_t blk = base + lb;
                    int64_t m0, n0;
                    xmx::tile_origin(p.ntiles, t.TM, t.TN, blk, &m0, &n0);
                    for (int64_t r = 0; r < t.TM; ++r) {
                        const int64_t m = m0 + r;
                        if (m >= s.M) continue;           // masked store
                        for (int64_t c = 0; c < t.TN; ++c) {
                            const int64_t n = n0 + c;
                            const size_t idx = size_t(m) * size_t(s.N) + size_t(n);
                            CHECK(seen[idx] == 0, "double write (%zu,%zu)",
                                  size_t(m), size_t(n));
                            seen[idx] = 1;
                            ++writes;
                        }
                    }
                }
            }
            CHECK(writes == s.M * s.N, "%s %zux%zux%zu: wrote %zu of %zu outputs",
                  t.name, size_t(s.M), size_t(s.N), size_t(s.K),
                  size_t(writes), size_t(s.M * s.N));
        }
    }
    std::printf("  coverage + cap across %zu shapes x %zu tile sets: OK\n",
                sizeof(kShapes) / sizeof(kShapes[0]), sizeof(kTiles) / sizeof(kTiles[0]));
}

void test_fail_closed_shapes() {
    // N or K not a multiple of the tile -> plan must reject (fail-closed).
    CHECK(!xmx::plan_tiles(8, 100, 5120, 8, 16, 32).ok, "N%16!=0 must reject");
    CHECK(!xmx::plan_tiles(8, 8192, 5122, 8, 16, 32).ok, "K%32!=0 must reject");
    CHECK(!xmx::plan_tiles(0, 8192, 5120, 8, 16, 32).ok, "M=0 must reject");
    CHECK(!xmx::plan_tiles(-3, 8192, 5120, 8, 16, 32).ok, "M<0 must reject");
    CHECK(xmx::plan_tiles(8, 8192, 5120, 8, 16, 32).ok, "in-spec must plan");
    std::printf("  fail-closed shape gates: OK\n");
}

void test_overflow_bound_and_scratch() {
    CHECK(xmx::kInt8AccMax == 25600LL * 127 * 127, "acc bound value");
    CHECK(xmx::kInt8AccMax < 2147483647LL, "sint32 bound");
    CHECK(xmx::kAccScratchBytes ==
          xmx::kMaxBlocksPerLaunch * 32 * 64 * 4, "scratch sizing");
    CHECK(xmx::kAccScratchBytes % (1024 * 1024) == 0, "scratch MiB-round");
    CHECK(xmx::kMaxBlocksPerLaunch * xmx::kSubgroupSize <= xmx::kMaxWorkItemsPerLaunch,
          "blocks/launch respects the cap");
    std::printf("  overflow bound (K_max*127*127 = %zu < 2^31) + scratch %zu MiB: OK\n",
                size_t(xmx::kInt8AccMax), size_t(xmx::kAccScratchBytes >> 20));
}

void test_reported_examples() {
    // Numbers quoted in NOTES-IMPL.md (keep them honest).
    const xmx::TilePlan a = xmx::plan_tiles(30, 25600, 5120, 8, 16, 32);
    CHECK(a.blocks == 6400 && a.launches == 2, "S=30 gate/up int8: 6400 blocks in 2 launches");
    const xmx::TilePlan b = xmx::plan_tiles(7, 8192, 5120, 8, 16, 32);
    CHECK(b.blocks == 512 && b.launches == 1, "S=7 q_proj int8: 512 blocks, 1 launch");
    const xmx::TilePlan c = xmx::plan_tiles(30, 25600, 5120, 32, 64, 32);
    CHECK(c.blocks == 400 && c.launches == 1, "S=30 gate/up bf16 32x64x32: 400 blocks");
    std::printf("  NOTES example numbers: OK\n");
}

}  // namespace

int main() {
    std::printf("[test_xmx_tiling]\n");
    test_coverage_and_cap();
    test_fail_closed_shapes();
    test_overflow_bound_and_scratch();
    test_reported_examples();
    if (g_fail) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("PASS\n");
    return 0;
}
