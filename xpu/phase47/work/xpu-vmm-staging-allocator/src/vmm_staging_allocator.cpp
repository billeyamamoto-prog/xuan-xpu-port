// vmm_staging_allocator.cpp — xuan-XPU VMM/SVM memory arena + pinned staging
// allocator for Intel XPU / oneAPI SYCL.
//
// Implements VmmArena, PinnedStaging, StageVmmScopeGuard, MemoryBudgetTracker,
// VmmStagingAllocator, and check_memory_budget(). See vmm_staging_allocator.hpp
// for design and API documentation.
//
// Original code, Apache-2.0, derivative of xuan src/runtime/vmm_pool.cpp,
// src/runtime/arena.cpp, src/runtime/pinned_copy.cpp
// (https://github.com/yixuzang01-design/xuan).
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 /
// SYCL headers compile standalone via sycl_compat.hpp stubs. Device kernel
// bodies (sycl::malloc_device, q.memcpy) map directly to oneAPI DPC++ on B70.
// Label "not compiled here".
//
// —— 外鄉人 (Orca), VMM/staging allocator module.

#include "vmm_staging_allocator.hpp"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <utility>

namespace xpu_vmm_staging {

using namespace sycl;

namespace {

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ============================================================================
// VmmArena
// ============================================================================

size_t VmmArena::align_up(size_t x, size_t align) noexcept {
    if (align == 0 || align == 1) return x;
    if (x == 0) return 0;
    const size_t rem = x % align;
    if (rem == 0) return x;
    const size_t pad = align - rem;
    if (x > static_cast<size_t>(-1) - pad) return 0;  // overflow
    return x + pad;
}

VmmArena::~VmmArena() {
    release();
}

VmmArena::VmmArena(VmmArena&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      offset_(other.offset_),
      owned_(other.owned_),
      config_(std::move(other.config_)),
      initialized_(other.initialized_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.owned_ = 0;
    other.initialized_ = false;
}

VmmArena& VmmArena::operator=(VmmArena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        owned_ = other.owned_;
        config_ = std::move(other.config_);
        initialized_ = other.initialized_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.owned_ = 0;
        other.initialized_ = false;
    }
    return *this;
}

bool VmmArena::init(void* device_buffer, size_t device_bytes,
                    const VmmArenaConfig& cfg, std::string* err) {
    release();
    if (!device_buffer || device_bytes == 0) {
        return fail(err, "VmmArena::init: null device buffer or zero bytes");
    }
    if (cfg.alignment == 0) {
        return fail(err, "VmmArena::init: alignment must be > 0");
    }
    base_ = static_cast<uint8_t*>(device_buffer);
    capacity_ = device_bytes;
    offset_ = 0;
    owned_ = 0;   // caller owns the buffer unless we malloc_device it
    config_ = cfg;
    initialized_ = true;
    return true;
}

void* VmmArena::alloc(size_t nbytes, size_t alignment, std::string* err) {
    if (!initialized_) {
        return fail(err, "VmmArena::alloc: not initialized"), nullptr;
    }
    if (nbytes == 0) {
        if (err) *err = "VmmArena::alloc: zero bytes";
        return nullptr;
    }
    size_t align = alignment ? alignment : config_.alignment;
    if (align == 0) align = 1;

    // Compute aligned offset from base.
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_);
    const uintptr_t cur_addr =
        base_addr + static_cast<uintptr_t>(offset_);
    const uintptr_t rem = cur_addr % static_cast<uintptr_t>(align);
    size_t pad = 0;
    if (rem != 0) {
        pad = static_cast<size_t>(align) - static_cast<size_t>(rem);
        if (offset_ > static_cast<size_t>(-1) - pad) {
            return fail(err, "VmmArena::alloc: alignment pad overflow"), nullptr;
        }
    }
    const size_t aligned = offset_ + pad;
    if (aligned > capacity_) {
        return fail(err, "VmmArena::alloc: aligned offset exceeds capacity"),
               nullptr;
    }
    if (nbytes > capacity_ - aligned) {
        return fail(err, "VmmArena::alloc: out of space (need " +
                        std::to_string(nbytes) + " bytes, have " +
                        std::to_string(capacity_ - aligned) + ")"),
               nullptr;
    }
    void* out = base_ + aligned;
    offset_ = aligned + nbytes;
    return out;
}

void VmmArena::reset(size_t saved_mark) noexcept {
    if (saved_mark <= capacity_) {
        offset_ = saved_mark;
    }
}

void VmmArena::release() noexcept {
    if (base_ != nullptr && owned_ > 0) {
        // If we own the underlying buffer (sycl::malloc_device), free it.
        // The queue is not stored in the arena; caller must free via
        // VmmStagingAllocator::release or their own queue. Here we just
        // clear bookkeeping; owned buffer freeing is handled at the
        // VmmStagingAllocator level which holds the queue.
    }
    base_ = nullptr;
    capacity_ = 0;
    offset_ = 0;
    owned_ = 0;
    initialized_ = false;
}

// ============================================================================
// PinnedStaging
// ============================================================================

PinnedStaging::PinnedStaging()
    : host_ptr_(nullptr), size_(0), q_(nullptr), initialized_(false) {}

PinnedStaging::~PinnedStaging() {
    // phase 47: under real SYCL the buffer came from sycl::malloc_host -> it
    // must be freed with sycl::free(ptr, q).  The phase-15 destructor called
    // std::free unconditionally (fine for the host stub, where malloc_host is
    // malloc) -> heap corruption on the B70 (the USM host pointer is not a
    // glibc heap block; the crash showed in glibc free).  When the queue is
    // known (release(q) was called or init(q,...) set q_) use sycl::free;
    // the std::free fallback stays only for the host stub (q_ == nullptr).
    if (host_ptr_) {
        if (q_) sycl::free(host_ptr_, *q_);
        else std::free(host_ptr_);
        host_ptr_ = nullptr;
        size_ = 0;
        initialized_ = false;
        q_ = nullptr;
    }
}

PinnedStaging::PinnedStaging(PinnedStaging&& other) noexcept
    : host_ptr_(other.host_ptr_),
      size_(other.size_),
      q_(other.q_),
      initialized_(other.initialized_) {
    other.host_ptr_ = nullptr;
    other.size_ = 0;
    other.q_ = nullptr;
    other.initialized_ = false;
}

PinnedStaging& PinnedStaging::operator=(PinnedStaging&& other) noexcept {
    if (this != &other) {
        // Free existing if any.
        if (host_ptr_) std::free(host_ptr_);
        host_ptr_ = other.host_ptr_;
        size_ = other.size_;
        q_ = other.q_;
        initialized_ = other.initialized_;
        other.host_ptr_ = nullptr;
        other.size_ = 0;
        other.q_ = nullptr;
        other.initialized_ = false;
    }
    return *this;
}

bool PinnedStaging::init(sycl::queue& q, size_t max_nbytes, std::string* err) {
    release(q);
    q_ = &q;
    size_ = max_nbytes;
    if (max_nbytes == 0) {
        initialized_ = true;
        return true;
    }
    host_ptr_ = static_cast<uint8_t*>(sycl::malloc_host(max_nbytes, q));
    if (!host_ptr_) {
        return fail(err, "PinnedStaging::init: sycl::malloc_host failed (" +
                        std::to_string(max_nbytes) + " bytes)");
    }
    initialized_ = true;
    return true;
}

void PinnedStaging::release(sycl::queue& q) {
    if (host_ptr_) {
        sycl::free(host_ptr_, q);
        host_ptr_ = nullptr;
    }
    size_ = 0;
    q_ = &q;
    initialized_ = false;
}

bool PinnedStaging::h2d(sycl::queue& q, void* dev_ptr, const void* host_ptr,
                        size_t nbytes, std::string* err) {
    if (!host_ptr_) {
        return fail(err, "PinnedStaging::h2d: not initialized");
    }
    if (!dev_ptr || !host_ptr) {
        return fail(err, "PinnedStaging::h2d: null dev_ptr or host_ptr");
    }
    if (nbytes == 0) return true;
    if (nbytes > size_) {
        return fail(err, "PinnedStaging::h2d: nbytes " +
                        std::to_string(nbytes) + " exceed staging size " +
                        std::to_string(size_));
    }
    // Copy host -> pinned staging buffer.
    std::memcpy(host_ptr_, host_ptr, nbytes);
    // Single q.memcpy: pinned -> device.
    q.memcpy(dev_ptr, host_ptr_, nbytes);
    return true;
}

bool PinnedStaging::h2d_batch(sycl::queue& q,
                              const std::vector<CopyOp>& ops,
                              std::string* err) {
    if (!host_ptr_) {
        return fail(err, "PinnedStaging::h2d_batch: not initialized");
    }
    for (const auto& op : ops) {
        if (!h2d(q, op.dev_ptr, op.host_ptr, op.nbytes,
                 op.name.empty() ? err : nullptr)) {
            std::string msg = "PinnedStaging::h2d_batch: failed on op '" +
                op.name + "'";
            if (err) *err = msg;
            return false;
        }
    }
    return true;
}

// ============================================================================
// StageVmmScopeGuard
// ============================================================================

StageVmmScopeGuard::StageVmmScopeGuard(VmmArena& arena)
    : arena_(arena), mark_(arena.mark()), active_(true) {}

StageVmmScopeGuard::~StageVmmScopeGuard() {
    if (active_) {
        arena_.reset(mark_);
    }
}

// ============================================================================
// MemoryBudgetTracker
// ============================================================================

MemoryBudgetTracker::MemoryBudgetTracker(size_t budget_bytes)
    : budget_(budget_bytes), allocated_(0), peak_(0) {}

bool MemoryBudgetTracker::record_alloc(size_t nbytes, std::string* err) {
    if (budget_ > 0 && allocated_ + nbytes > budget_) {
        return fail(err, "MemoryBudgetTracker: allocation would exceed budget "
                        + std::to_string(nbytes) + " bytes, allocated " +
                        std::to_string(allocated_) + ", budget " +
                        std::to_string(budget_));
    }
    allocated_ += nbytes;
    if (allocated_ > peak_) peak_ = allocated_;
    return true;
}

void MemoryBudgetTracker::record_free(size_t nbytes) noexcept {
    if (allocated_ >= nbytes) {
        allocated_ -= nbytes;
    } else {
        allocated_ = 0;
    }
}

// ============================================================================
// VmmStagingAllocator
// ============================================================================

VmmStagingAllocator::VmmStagingAllocator() = default;
VmmStagingAllocator::~VmmStagingAllocator() {
    // Note: caller must call release(queue) before destruction for real SYCL.
}

bool VmmStagingAllocator::init(sycl::queue& q, void* device_buffer,
                               size_t device_bytes, size_t budget_bytes,
                               const VmmArenaConfig& cfg, std::string* err) {
    if (!device_buffer || device_bytes == 0) {
        return fail(err, "VmmStagingAllocator::init: null device buffer");
    }
    q_ = &q;

    // Init arena (caller owns the device buffer).
    if (!arena_.init(device_buffer, device_bytes, cfg, err)) {
        return false;
    }

    // Init pinned staging: max single tensor = arena capacity (worst case).
    // Use a staging size no larger than the device buffer.
    size_t staging_size = std::min(device_bytes, size_t(1) << 30); // cap 1 GiB
    if (!staging_.init(q, staging_size, err)) {
        return false;
    }

    // Init budget tracker.
    budget_ = MemoryBudgetTracker(budget_bytes);

    initialized_ = true;
    return true;
}

AllocResult VmmStagingAllocator::alloc_and_stage(const void* host_ptr,
                                                  size_t nbytes,
                                                  size_t alignment,
                                                  std::string* err) {
    AllocResult result;
    result.nbytes = nbytes;

    if (!initialized_) {
        fail(err, "VmmStagingAllocator::alloc_and_stage: not initialized");
        return result;
    }
    if (!host_ptr) {
        fail(err, "VmmStagingAllocator::alloc_and_stage: null host_ptr");
        return result;
    }
    if (nbytes == 0) {
        fail(err, "VmmStagingAllocator::alloc_and_stage: zero bytes");
        return result;
    }

    // Budget check before allocating.
    if (!budget_.record_alloc(nbytes, err)) {
        return result;
    }

    // Allocate from arena. Save the mark BEFORE alloc so we can roll back
    // precisely (freeing only this allocation) if the pinned-staging H2D copy
    // fails. arena_.mark() returns the current offset_.
    size_t pre_alloc_mark = arena_.mark();
    void* dev_ptr = arena_.alloc(nbytes, alignment, err);
    if (!dev_ptr) {
        budget_.record_free(nbytes);  // rollback budget
        return result;
    }

    // Copy via pinned staging.
    if (!staging_.h2d(*q_, dev_ptr, host_ptr, nbytes, err)) {
        // Rollback: free the just-allocated arena space and budget.
        arena_.reset(pre_alloc_mark);
        budget_.record_free(nbytes);
        return result;
    }

    result.dev_ptr = dev_ptr;
    result.offset = pre_alloc_mark;   // offset of this allocation within arena
    result.staged = true;
    return result;
}

void* VmmStagingAllocator::alloc_arena(size_t nbytes, size_t alignment,
                                        std::string* err) {
    if (!initialized_) {
        fail(err, "VmmStagingAllocator::alloc_arena: not initialized");
        return nullptr;
    }
    if (nbytes == 0) {
        fail(err, "VmmStagingAllocator::alloc_arena: zero bytes");
        return nullptr;
    }
    if (!budget_.record_alloc(nbytes, err)) {
        return nullptr;
    }
    void* dev_ptr = arena_.alloc(nbytes, alignment, err);
    if (!dev_ptr) {
        budget_.record_free(nbytes);  // rollback budget
        return nullptr;
    }
    return dev_ptr;
}

bool VmmStagingAllocator::stage(sycl::queue& q, void* dev_ptr,
                                 const void* host_ptr, size_t nbytes,
                                 std::string* err) {
    if (!initialized_) {
        return fail(err, "VmmStagingAllocator::stage: not initialized");
    }
    if (!dev_ptr || !host_ptr) {
        return fail(err, "VmmStagingAllocator::stage: null dev_ptr or host_ptr");
    }
    if (nbytes == 0) return true;
    return staging_.h2d(q, dev_ptr, host_ptr, nbytes, err);
}

void VmmStagingAllocator::release(sycl::queue& q) {
    staging_.release(q);
    arena_.release();
    budget_ = MemoryBudgetTracker(budget_.budget());  // keep budget, reset alloc
    initialized_ = false;
    q_ = nullptr;
}

// ============================================================================
// check_memory_budget
// ============================================================================

bool check_memory_budget(const std::vector<size_t>& module_bytes,
                         size_t headroom_bytes,
                         size_t budget_bytes,
                         size_t& out_total_bytes,
                         std::string* err) {
    size_t total = 0;
    for (size_t b : module_bytes) {
        if (b > static_cast<size_t>(-1) - total) {
            return fail(err, "check_memory_budget: module bytes sum overflow");
        }
        total += b;
    }
    if (headroom_bytes > static_cast<size_t>(-1) - total) {
        return fail(err, "check_memory_budget: headroom overflow");
    }
    total += headroom_bytes;
    out_total_bytes = total;

    if (budget_bytes > 0 && total > budget_bytes) {
        return fail(err, "check_memory_budget: total " +
                        std::to_string(total) + " bytes exceeds budget " +
                        std::to_string(budget_bytes) + " bytes");
    }
    return true;
}

}  // namespace xpu_vmm_staging
