// vmm_staging_allocator.hpp — xuan-XPU VMM/SVM memory arena + pinned staging
// allocator for Intel XPU / oneAPI SYCL.
//
// Manages large weights/activations on B70 (32 GB VRAM, 31 GB host RAM):
//   * device memory arena / sub-allocator (alignment, size classes,
//     sycl::malloc_device reservation + bump sub-allocation, mark/reset,
//     release/reuse, stage-boundary release, alignment-overflow protection,
//     error returns)
//   * pinned host staging buffer / H2D copy manager (sycl::malloc_host,
//     batched/aligned copies, avoids pageable pointers, lifecycle/sync)
//   * memory budget tracker (< 29 GiB), VRAM peak/alloc statistics,
//     integration with plan_device_bytes() and item 33/45 pipeline +
//     item 60 StageRuntime
//
// Original code, Apache-2.0, derivative of xuan src/runtime/vmm_pool.cpp,
// src/runtime/arena.cpp, src/runtime/pinned_copy.cpp design
// (https://github.com/yixuzang01-design/xuan).
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 /
// SYCL headers compile standalone via sycl_compat.hpp stubs. Label "not
// compiled here".
//
// Safety rules: device pointers only in kernels; single kernel launch ≤ 98,304
// work-items; no weight overcommit; independent module (xpu-vmm-staging-
// allocator/ only); existing xpu/ paths untouched.
//
// —— 外鄉人 (Orca), VMM/staging allocator module.

#pragma once

#include "sycl_compat.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpu_vmm_staging {

// ============================================================================
// Common types
// ============================================================================

// A single host->device copy operation for batched staging.
struct CopyOp {
    void* dev_ptr = nullptr;       // destination device pointer
    const void* host_ptr = nullptr;// source host pointer
    size_t nbytes = 0;             // copy size in bytes
    std::string name;              // name for error messages
};

// ============================================================================
// VmmArenaConfig — configuration for the device memory arena
// ============================================================================

struct VmmArenaConfig {
    size_t alignment = 256;        // sub-allocation alignment (bytes)
    bool use_malloc_device = true; // sycl::malloc_device (true) vs caller
                                   // provided buffer (false)
    size_t size_class_min = 64;    // smallest size class (bytes)
    size_t size_class_max = 1u << 20; // largest size class (1 MiB)
    int32_t num_size_classes = 16; // number of geometric size classes
};

// ============================================================================
// VmmArena — device memory arena / sub-allocator
//
// Bump allocator on top of a single device buffer (sycl::malloc_device or
// caller-provided). 256-byte aligned sub-allocations, mark/reset for
// stage-boundary reuse, release for full free. Tracks used/remaining/capacity.
// Never overcommits: alloc returns nullptr when remaining < nbytes + alignment
// pad.
// ============================================================================

class VmmArena {
public:
    VmmArena() = default;
    ~VmmArena();

    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;
    VmmArena(VmmArena&&) noexcept;
    VmmArena& operator=(VmmArena&&) noexcept;

    // Initialize with a caller-provided device buffer. Does NOT allocate the
    // underlying buffer — the caller owns it (from their VMM pool or
    // sycl::malloc_device). Returns false if buffer is null/zero.
    bool init(void* device_buffer, size_t device_bytes,
              const VmmArenaConfig& cfg = VmmArenaConfig{},
              std::string* err = nullptr);

    // Allocate nbytes (aligned) from the arena. Returns device pointer or
    // nullptr if out of space or alignment overflow.
    void* alloc(size_t nbytes, size_t alignment = 0,
                std::string* err = nullptr);

    // Mark current offset (for later reset). Returns the mark value.
    size_t mark() const noexcept { return offset_; }

    // Reset arena to a saved mark (frees all sub-allocations after mark).
    // Saved mark must be <= capacity_; otherwise no-op.
    void reset(size_t saved_mark) noexcept;

    // Release the entire arena (reset offset to 0, free underlying buffer if
    // we own it).
    void release() noexcept;

    size_t used() const noexcept { return offset_; }
    size_t remaining() const noexcept { return capacity_ - offset_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t alignment() const noexcept { return config_.alignment; }
    bool initialized() const noexcept { return initialized_; }

    // Underlying device buffer pointer (for passing to kernels).
    void* base() const noexcept { return base_; }

private:
    static size_t align_up(size_t x, size_t align) noexcept;

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t owned_ = 0;    // bytes we own via sycl::malloc_device (0 if caller-owned)
    VmmArenaConfig config_;
    bool initialized_ = false;
};

// ============================================================================
// PinnedStaging — pinned host staging buffer / H2D copy manager
//
// One sycl::malloc_host buffer (max single tensor size), reused per tensor.
// h2d() does host_ptr -> pinned -> dev_ptr (single q.memcpy after host memcpy).
// h2d_batch() copies multiple (dev_ptr, host_ptr, nbytes) tuples, each via its
// own pinned staging pass. Avoids pageable host pointers (always copies through
// the pinned buffer). Lifecycle: init / h2d* / release.
// ============================================================================

class PinnedStaging {
public:
    PinnedStaging();
    ~PinnedStaging();

    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;
    PinnedStaging(PinnedStaging&&) noexcept;
    PinnedStaging& operator=(PinnedStaging&&) noexcept;

    // Initialize with a max tensor size. One pinned buffer, reused per tensor.
    // Returns false if malloc_host fails.
    bool init(sycl::queue& q, size_t max_nbytes, std::string* err = nullptr);

    // Release the pinned buffer (sycl::free).
    void release(sycl::queue& q);

    // Copy host->device via pinned staging: host_ptr -> pinned -> dev_ptr.
    // Single q.memcpy per tensor. Returns false if not initialized, too large,
    // or null pointers.
    bool h2d(sycl::queue& q, void* dev_ptr, const void* host_ptr,
             size_t nbytes, std::string* err = nullptr);

    // Batched H2D: copy each op via pinned staging (reused buffer). Stops on
    // first failure. Returns false if any op fails.
    bool h2d_batch(sycl::queue& q,
                   const std::vector<CopyOp>& ops,
                   std::string* err = nullptr);

    uint8_t* host_ptr() const noexcept { return host_ptr_; }
    size_t size() const noexcept { return size_; }
    bool initialized() const noexcept { return initialized_; }

private:
    uint8_t* host_ptr_ = nullptr;
    size_t size_ = 0;
    sycl::queue* q_ = nullptr;
    bool initialized_ = false;
};

// ============================================================================
// StageVmmScopeGuard — RAII guard for stage boundaries
//
// On construction, records the arena mark. On destruction (unless dismissed),
// resets the arena to the mark, freeing all sub-allocations made during the
// guarded stage. Mirrors xuan's StageVmmScopeGuard concept.
// ============================================================================

class StageVmmScopeGuard {
public:
    explicit StageVmmScopeGuard(VmmArena& arena);
    ~StageVmmScopeGuard();

    StageVmmScopeGuard(const StageVmmScopeGuard&) = delete;
    StageVmmScopeGuard& operator=(const StageVmmScopeGuard&) = delete;

    // Dismiss the guard: do NOT reset the arena on destruction.
    void dismiss() noexcept { active_ = false; }

    size_t mark() const noexcept { return mark_; }
    bool active() const noexcept { return active_; }

private:
    VmmArena& arena_;
    size_t mark_ = 0;
    bool active_ = true;
};

// ============================================================================
// MemoryBudgetTracker — VRAM budget tracking (< 29 GiB default)
//
// Tracks allocated bytes, peak bytes, and enforces a budget. record_alloc
// returns false (without mutating state) if the allocation would exceed the
// budget. record_free decreases allocated (never below 0).
// ============================================================================

class MemoryBudgetTracker {
public:
    explicit MemoryBudgetTracker(size_t budget_bytes = 0);

    // Record an allocation of nbytes. Returns false if it would exceed the
    // budget (state unchanged on failure). budget_bytes == 0 means unlimited.
    bool record_alloc(size_t nbytes, std::string* err = nullptr);

    // Record a deallocation of nbytes. allocated_ never goes below 0.
    void record_free(size_t nbytes) noexcept;

    size_t budget() const noexcept { return budget_; }
    size_t allocated() const noexcept { return allocated_; }
    size_t peak() const noexcept { return peak_; }
    size_t remaining() const noexcept {
        return allocated_ >= budget_ ? 0 : budget_ - allocated_;
    }
    bool over_budget() const noexcept { return budget_ > 0 && allocated_ > budget_; }
    bool unlimited() const noexcept { return budget_ == 0; }

private:
    size_t budget_ = 0;
    size_t allocated_ = 0;
    size_t peak_ = 0;
};

// ============================================================================
// AllocResult — result of alloc_and_stage
// ============================================================================

struct AllocResult {
    void* dev_ptr = nullptr;     // device pointer (arena sub-allocation)
    size_t offset = 0;           // arena offset
    size_t nbytes = 0;           // allocated bytes
    bool staged = false;         // whether H2D copy completed
};

// ============================================================================
// VmmStagingAllocator — high-level combined allocator
//
// Ties together VmmArena + PinnedStaging + MemoryBudgetTracker. Allocates from
// the arena and (optionally) copies via pinned staging in one call. Designed
// to be used by item 33/45 pipeline and item 60 StageRuntime stage()
// implementations. The caller provides one device buffer sized by
// plan_device_bytes(); this allocator sub-allocates it and enforces the
// < 29 GiB budget.
// ============================================================================

class VmmStagingAllocator {
public:
    VmmStagingAllocator();
    ~VmmStagingAllocator();

    VmmStagingAllocator(const VmmStagingAllocator&) = delete;
    VmmStagingAllocator& operator=(const VmmStagingAllocator&) = delete;

    // Initialize with a caller-provided device buffer and a memory budget.
    // The device buffer is sub-allocated by the internal arena. budget_bytes
    // is the VRAM budget (e.g. 29 GiB for B70 32 GB with headroom); 0 = unlimited.
    // Returns false if buffer is null/zero or staging init fails.
    bool init(sycl::queue& q, void* device_buffer, size_t device_bytes,
              size_t budget_bytes = 0,
              const VmmArenaConfig& cfg = VmmArenaConfig{},
              std::string* err = nullptr);

    // Allocate nbytes from the arena AND copy host_ptr -> device via pinned
    // staging in one call. Returns AllocResult with dev_ptr/offset/nbytes and
    // staged flag. On failure, dev_ptr is nullptr and staged is false.
    AllocResult alloc_and_stage(const void* host_ptr, size_t nbytes,
                                size_t alignment = 0,
                                std::string* err = nullptr);

    // Allocate nbytes from the arena only (no H2D copy).
    void* alloc_arena(size_t nbytes, size_t alignment = 0,
                      std::string* err = nullptr);

    // Stage an already-arena-allocated buffer via pinned staging.
    bool stage(sycl::queue& q, void* dev_ptr, const void* host_ptr,
               size_t nbytes, std::string* err = nullptr);

    // Arena mark/reset for stage-boundary reuse.
    size_t arena_mark() noexcept { return arena_.mark(); }
    void arena_reset(size_t saved_mark) noexcept { arena_.reset(saved_mark); }

    // RAII scope guard for a stage boundary.
    StageVmmScopeGuard make_guard() { return StageVmmScopeGuard(arena_); }

    // Release everything (arena + pinned staging).
    void release(sycl::queue& q);

    // Budget info.
    size_t budget_bytes() const noexcept { return budget_.budget(); }
    size_t used_bytes() const noexcept { return budget_.allocated(); }
    size_t peak_bytes() const noexcept { return budget_.peak(); }
    size_t arena_used() const noexcept { return arena_.used(); }
    size_t arena_remaining() const noexcept { return arena_.remaining(); }
    size_t arena_capacity() const noexcept { return arena_.capacity(); }
    bool over_budget() const noexcept { return budget_.over_budget(); }
    bool initialized() const noexcept { return initialized_; }

    // Underlying queue (for kernels that need it).
    sycl::queue* queue() noexcept { return q_; }

private:
    sycl::queue* q_ = nullptr;
    VmmArena arena_;
    PinnedStaging staging_;
    MemoryBudgetTracker budget_;
    bool initialized_ = false;
};

// ============================================================================
// plan_device_bytes helper — sum module plan_device_bytes() + headroom,
//   compare against budget. Utility for pipeline prepare().
// ============================================================================

// Returns total = sum(module_bytes) + headroom, and whether total <= budget.
bool check_memory_budget(const std::vector<size_t>& module_bytes,
                         size_t headroom_bytes,
                         size_t budget_bytes,
                         size_t& out_total_bytes,
                         std::string* err = nullptr);

}  // namespace xpu_vmm_staging
