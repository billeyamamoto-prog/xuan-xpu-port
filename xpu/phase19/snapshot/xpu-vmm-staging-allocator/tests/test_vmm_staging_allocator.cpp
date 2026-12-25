// tests/test_vmm_staging_allocator.cpp — host unit test for
// xpu-vmm-staging-allocator.
//
// Compiles WITHOUT SYCL/DPC++ (uses sycl_compat.hpp stubs). Exercises:
//   * VmmArena: alignment, overflow, mark/reset, release, used/remaining
//   * PinnedStaging: init / h2d / release, size limits
//   * StageVmmScopeGuard: auto-reset on destruction, dismiss
//   * MemoryBudgetTracker: record_alloc / record_free / over-budget
//   * VmmStagingAllocator: alloc_and_stage, alloc_arena, stage,
//     budget enforcement, mark/reset
//   * check_memory_budget: sum, headroom, over-budget
//
// Build: g++ -O2 -std=c++20 -I include tests/test_vmm_staging_allocator.cpp \
//            src/vmm_staging_allocator.cpp -o test_vmm_staging_allocator
//
// PROTOTYPE: not compiled here (no DPC++ compiler / Arc B70). Host C++20 only.
//
// —— 外鄉人 (Orca), VMM/staging allocator module.

#include "vmm_staging_allocator.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace xpu_vmm_staging;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::cerr << "FAIL: " << msg << "  (line " << __LINE__   \
                      << ")\n";                                       \
            ++g_fail;                                                 \
        } else {                                                      \
            ++g_pass;                                                 \
        }                                                             \
    } while (0)

// ---------------------------------------------------------------------------
// VmmArena
// ---------------------------------------------------------------------------

static void test_vmmarena_basic() {
    std::printf("== VmmArena basic ==\n");

    alignas(256) uint8_t buf[4096];  // arena assumes an aligned base (xuan StaticArena)
    VmmArena arena;
    std::string err;
    CHECK(arena.init(buf, sizeof(buf), VmmArenaConfig{}, &err),
          "arena.init ok");
    CHECK(arena.capacity() == sizeof(buf), "arena capacity == 4096");
    CHECK(arena.used() == 0, "arena used == 0 initially");
    CHECK(arena.remaining() == sizeof(buf), "arena remaining == 4096");

    // Phase 16: DESIGN 2.1 = bump allocator with alignment padding only (no
    // size-class rounding). alloc(100) at offset 0 -> used = 100.
    void* p1 = arena.alloc(100, 0, &err);
    CHECK(p1 != nullptr, "arena.alloc(100) non-null");
    CHECK(p1 == buf, "arena.alloc(100) returns base");
    CHECK(arena.used() == 100, "arena used == 100 after alloc(100)");

    // Next alloc: offset 100 -> align 256 -> 256, +300 = 556.
    void* p2 = arena.alloc(300, 0, &err);
    CHECK(p2 != nullptr, "arena.alloc(300) non-null");
    CHECK(p2 == buf + 256, "arena.alloc(300) at offset 256");
    CHECK(arena.used() == 556, "arena used == 556 after alloc(300)");

    // Allocation that would overflow.
    void* p3 = arena.alloc(5000, 0, &err);
    CHECK(p3 == nullptr, "arena.alloc(5000) returns nullptr (OOM)");
    CHECK(!err.empty(), "arena.alloc(5000) sets error message");
}

// ---------------------------------------------------------------------------
// VmmArena alignment
// ---------------------------------------------------------------------------

static void test_vmmarena_alignment() {
    std::printf("== VmmArena alignment ==\n");

    alignas(256) uint8_t buf[8192];
    VmmArena arena;
    std::string err;
    CHECK(arena.init(buf, sizeof(buf), VmmArenaConfig{}, &err), "arena.init ok");

    // Explicit 64-byte alignment.
    void* p1 = arena.alloc(10, 64, &err);
    CHECK(p1 != nullptr, "arena.alloc(10, 64) non-null");
    uintptr_t addr1 = reinterpret_cast<uintptr_t>(p1);
    CHECK(addr1 % 64 == 0, "arena.alloc(10, 64) is 64-byte aligned");
    CHECK(arena.used() == 10, "arena used == 10 after alloc(10,64) (bump + offset align only)");

    // Next alloc at offset 64; 128-byte alignment -> pad to 128.
    void* p2 = arena.alloc(10, 128, &err);
    CHECK(p2 != nullptr, "arena.alloc(10, 128) non-null");
    uintptr_t addr2 = reinterpret_cast<uintptr_t>(p2);
    CHECK(addr2 % 128 == 0, "arena.alloc(10, 128) is 128-byte aligned");
    CHECK(arena.used() == 128 + 10, "arena used == 138 after alloc(10,128)");
}

// ---------------------------------------------------------------------------
// VmmArena mark / reset
// ---------------------------------------------------------------------------

static void test_vmmarena_mark_reset() {
    std::printf("== VmmArena mark/reset ==\n");

    alignas(256) uint8_t buf[4096];  // arena assumes an aligned base (xuan StaticArena)
    VmmArena arena;
    std::string err;
    CHECK(arena.init(buf, sizeof(buf), VmmArenaConfig{}, &err), "arena.init ok");

    void* p1 = arena.alloc(100, 0, &err);
    CHECK(p1 != nullptr, "alloc p1 ok");
    size_t mark1 = arena.mark();
    CHECK(mark1 == 100, "mark after alloc(100) == 100");

    void* p2 = arena.alloc(200, 0, &err);
    CHECK(p2 != nullptr, "alloc p2 ok");
    CHECK(arena.used() == 256 + 200, "used == 456 after alloc(200) at aligned offset 256");

    // Reset to mark1: frees p2.
    arena.reset(mark1);
    CHECK(arena.used() == 100, "used == 100 after reset to mark1");

    // Can re-allocate after reset.
    void* p3 = arena.alloc(50, 0, &err);
    CHECK(p3 != nullptr, "alloc p3 after reset ok");
    CHECK(p3 == buf + 256, "p3 at offset 256 after reset");
}

// ---------------------------------------------------------------------------
// PinnedStaging
// ---------------------------------------------------------------------------

static void test_pinned_staging() {
    std::printf("== PinnedStaging ==\n");

    sycl::queue q;
    PinnedStaging ps;
    std::string err;

    CHECK(ps.init(q, 256, &err), "PinnedStaging init(256) ok");
    CHECK(ps.size() == 256, "PinnedStaging size == 256");
    CHECK(ps.host_ptr() != nullptr, "PinnedStaging host_ptr non-null");

    // h2d copy.
    uint8_t dev_buf[256];
    uint8_t host_src[256];
    std::memset(host_src, 0xCD, 256);
    CHECK(ps.h2d(q, dev_buf, host_src, 256, &err), "PinnedStaging h2d ok");
    CHECK(std::memcmp(dev_buf, host_src, 256) == 0, "h2d copies data correctly");

    // h2d too large -> fail.
    CHECK(!ps.h2d(q, dev_buf, host_src, 512, &err),
          "h2d(512) on size-256 staging fails");

    // Null pointers -> fail.
    CHECK(!ps.h2d(q, nullptr, host_src, 16, &err), "h2d null dev_ptr fails");
    CHECK(!ps.h2d(q, dev_buf, nullptr, 16, &err), "h2d null host_ptr fails");

    // h2d_batch.
    std::vector<CopyOp> ops;
    ops.push_back({dev_buf, host_src, 32, "op0"});
    ops.push_back({dev_buf + 32, host_src + 32, 32, "op1"});
    CHECK(ps.h2d_batch(q, ops, &err), "PinnedStaging h2d_batch ok");

    // Release.
    ps.release(q);
    CHECK(ps.host_ptr() == nullptr, "after release host_ptr == nullptr");
    CHECK(ps.size() == 0, "after release size == 0");

    // Re-init after release.
    CHECK(ps.init(q, 512, &err), "re-init after release ok");
    ps.release(q);
}

// ---------------------------------------------------------------------------
// StageVmmScopeGuard
// ---------------------------------------------------------------------------

static void test_scope_guard() {
    std::printf("== StageVmmScopeGuard ==\n");

    alignas(256) uint8_t buf[4096];
    {
        VmmArena arena;
        std::string err;
        CHECK(arena.init(buf, sizeof(buf), VmmArenaConfig{}, &err), "arena.init ok");

        {
            StageVmmScopeGuard guard(arena);
            void* p = arena.alloc(100, 0, &err);
            CHECK(p != nullptr, "guard: alloc inside scope ok");
            CHECK(arena.used() == 100, "guard: used == 100 inside scope");
        }  // guard destroyed -> arena reset to mark (0)

        CHECK(arena.used() == 0, "guard: used == 0 after scope exit (auto-reset)");
    }

    {
        VmmArena arena;
        std::string err;
        CHECK(arena.init(buf, sizeof(buf), VmmArenaConfig{}, &err), "arena.init ok");
        void* p = arena.alloc(100, 0, &err);
        CHECK(p != nullptr, "pre-alloc ok");
        size_t mark = arena.mark();

        {
            StageVmmScopeGuard guard(arena);
            void* p2 = arena.alloc(200, 0, &err);
            CHECK(p2 != nullptr, "guard: alloc p2 ok");
            guard.dismiss();  // do NOT reset on destruction
        }  // guard dismissed -> no reset

        CHECK(arena.used() == 256 + 200, "guard dismissed: used unchanged after scope exit");
        arena.reset(mark);
        CHECK(arena.used() == 100, "manual reset to pre-alloc mark");
    }
}

// ---------------------------------------------------------------------------
// MemoryBudgetTracker
// ---------------------------------------------------------------------------

static void test_budget_tracker() {
    std::printf("== MemoryBudgetTracker ==\n");

    {
        MemoryBudgetTracker bt(1000);
        CHECK(bt.budget() == 1000, "budget == 1000");
        CHECK(!bt.over_budget(), "not over budget initially");
        CHECK(bt.remaining() == 1000, "remaining == 1000");

        CHECK(bt.record_alloc(300, nullptr), "record_alloc(300) ok");
        CHECK(bt.allocated() == 300, "allocated == 300");
        CHECK(bt.peak() == 300, "peak == 300");
        CHECK(bt.remaining() == 700, "remaining == 700");

        CHECK(bt.record_alloc(400, nullptr), "record_alloc(400) ok");
        CHECK(bt.allocated() == 700, "allocated == 700");
        CHECK(bt.peak() == 700, "peak == 700");

        // 400 more would exceed budget (700 + 400 = 1100 > 1000).
        std::string err;
        CHECK(!bt.record_alloc(400, &err), "record_alloc(400) over budget fails");
        CHECK(!err.empty(), "over-budget sets error message");
        CHECK(bt.allocated() == 700, "allocated unchanged on failed alloc");

        bt.record_free(300);
        CHECK(bt.allocated() == 400, "allocated == 400 after free(300)");
        CHECK(bt.peak() == 700, "peak unchanged after free");
    }

    {
        // Unlimited budget (0).
        MemoryBudgetTracker bt(0);
        CHECK(bt.unlimited(), "budget 0 == unlimited");
        CHECK(!bt.over_budget(), "unlimited never over budget");
        CHECK(bt.record_alloc(1000000, nullptr), "unlimited record_alloc ok");
    }
}

// ---------------------------------------------------------------------------
// VmmStagingAllocator
// ---------------------------------------------------------------------------

static void test_vmm_staging_allocator() {
    std::printf("== VmmStagingAllocator ==\n");

    alignas(256) uint8_t dev_buf[65536];
    sycl::queue q;
    VmmStagingAllocator alloc;
    std::string err;

    CHECK(alloc.init(q, dev_buf, sizeof(dev_buf), 0, VmmArenaConfig{}, &err),
          "alloc.init ok");
    CHECK(alloc.initialized(), "alloc initialized");
    CHECK(alloc.arena_capacity() == sizeof(dev_buf), "arena capacity set");

    // alloc_and_stage.
    uint8_t host_data[128];
    std::memset(host_data, 0x42, 128);
    AllocResult r = alloc.alloc_and_stage(host_data, 128, 256, &err);
    CHECK(r.dev_ptr != nullptr, "alloc_and_stage dev_ptr non-null");
    CHECK(r.staged, "alloc_and_stage staged == true");
    CHECK(r.nbytes == 128, "alloc_and_stage nbytes == 128");
    CHECK(std::memcmp(r.dev_ptr, host_data, 128) == 0,
          "alloc_and_stage data matches host");
    CHECK(alloc.used_bytes() == 128, "used_bytes == 128");
    CHECK(alloc.peak_bytes() == 128, "peak_bytes == 128");

    // alloc_arena only.
    void* p2 = alloc.alloc_arena(64, 0, &err);
    CHECK(p2 != nullptr, "alloc_arena non-null");
    CHECK(alloc.used_bytes() == 128 + 64, "used_bytes == 192 after alloc_arena");

    // stage an arena-allocated buffer.
    uint8_t host_data2[32];
    std::memset(host_data2, 0x99, 32);
    CHECK(alloc.stage(q, p2, host_data2, 32, &err), "alloc.stage ok");
    CHECK(std::memcmp(p2, host_data2, 32) == 0, "stage data matches host");

    // Budget enforcement.
    {
        uint8_t small_buf[256];
        VmmStagingAllocator alloc2;
        std::string err2;
        CHECK(alloc2.init(q, small_buf, sizeof(small_buf), 100,
                          VmmArenaConfig{}, &err2),
              "alloc2.init with budget 100 ok");
        // 150 > 100 budget -> fail.
        uint8_t hd[150];
        AllocResult r2 = alloc2.alloc_and_stage(hd, 150, 0, &err2);
        CHECK(!r2.staged, "alloc_and_stage over budget: not staged");
        CHECK(r2.dev_ptr == nullptr, "alloc_and_stage over budget: null dev_ptr");
        CHECK(!err2.empty(), "over budget sets error message");
        CHECK(alloc2.over_budget() == false,
              "alloc2 not over budget (failed alloc didn't mutate state)");
    }

    // mark/reset via allocator.
    size_t m = alloc.arena_mark();
    void* p3 = alloc.alloc_arena(1000, 0, &err);
    CHECK(p3 != nullptr, "alloc_arena(1000) ok");
    alloc.arena_reset(m);
    CHECK(alloc.arena_used() == m, "arena used == saved mark after arena_reset");

    alloc.release(q);
}

// ---------------------------------------------------------------------------
// check_memory_budget
// ---------------------------------------------------------------------------

static void test_check_memory_budget() {
    std::printf("== check_memory_budget ==\n");

    size_t total = 0;
    std::string err;

    CHECK(check_memory_budget({100, 200, 300}, 0, 1000, total, &err),
          "budget check within limit ok");
    CHECK(total == 600, "total == 600");

    CHECK(check_memory_budget({100, 200, 300}, 100, 700, total, &err),
          "budget check with headroom exactly at limit ok");
    CHECK(total == 700, "total == 700 with headroom");

    // Over budget.
    CHECK(!check_memory_budget({100, 200, 300}, 100, 500, total, &err),
          "budget check over limit fails");
    CHECK(!err.empty(), "over-budget sets error message");

    // Unlimited budget (0).
    CHECK(check_memory_budget({1000000, 2000000}, 0, 0, total, &err),
          "unlimited budget ok");
    CHECK(total == 3000000, "total == 3000000 for unlimited");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main() {
    test_vmmarena_basic();
    test_vmmarena_alignment();
    test_vmmarena_mark_reset();
    test_pinned_staging();
    test_scope_guard();
    test_budget_tracker();
    test_vmm_staging_allocator();
    test_check_memory_budget();

    std::printf("\n== Results: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
