#include "r9700/vmm_pool.hpp"

#include <hip/hip_runtime_api.h>
#include <limits>
#include <utility>

namespace r9700 {

size_t vmm_align_up(size_t bytes, size_t granularity) {
    if (bytes == 0) {
        return 0;
    }
    if (granularity <= 1) {
        return bytes;
    }
    const size_t rem = bytes % granularity;
    if (rem == 0) {
        return bytes;
    }
    const size_t pad = granularity - rem;
    if (bytes > std::numeric_limits<size_t>::max() - pad) {
        return 0;
    }
    return bytes + pad;
}

bool vmm_plan_ranges(const std::vector<size_t>& request_sizes,
                     size_t sub_alignment,
                     size_t page_granularity,
                     std::vector<VmmSubRange>& out_ranges,
                     size_t& out_mapped_bytes) {
    out_ranges.clear();
    out_mapped_bytes = 0;
    if (sub_alignment == 0) {
        sub_alignment = 1;
    }
    if (page_granularity == 0) {
        page_granularity = VmmPool::kDefaultGranularity;
    }

    out_ranges.reserve(request_sizes.size());
    size_t cursor = 0;
    for (size_t req : request_sizes) {
        size_t aligned_offset = 0;
        if (cursor > 0) {
            aligned_offset = vmm_align_up(cursor, sub_alignment);
            if (aligned_offset == 0) {
                out_ranges.clear();
                return false;
            }
        }
        if (req > std::numeric_limits<size_t>::max() - aligned_offset) {
            out_ranges.clear();
            return false;
        }
        out_ranges.push_back(VmmSubRange{aligned_offset, req});
        cursor = aligned_offset + req;
    }

    if (cursor == 0) {
        out_mapped_bytes = 0;
        return true;
    }
    out_mapped_bytes = vmm_align_up(cursor, page_granularity);
    if (out_mapped_bytes == 0) {
        out_ranges.clear();
        return false;
    }
    return true;
}

bool vmm_validate_ranges(const std::vector<VmmSubRange>& ranges,
                         size_t sub_alignment,
                         size_t mapped_bytes) {
    if (sub_alignment == 0) {
        sub_alignment = 1;
    }
    size_t prev_end = 0;
    for (const auto& r : ranges) {
        if (r.offset % sub_alignment != 0) {
            return false;
        }
        if (r.offset < prev_end) {
            return false;
        }
        if (r.size > mapped_bytes || r.offset > mapped_bytes - r.size) {
            return false;
        }
        prev_end = r.offset + r.size;
    }
    return true;
}

namespace {

struct ScopedHipDevice {
    int prev_device = -1;
    bool restore = false;

    explicit ScopedHipDevice(int target_device) {
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            prev_device = cur;
            if (cur != target_device && hipSetDevice(target_device) == hipSuccess) {
                restore = true;
            }
        } else {
            (void)hipSetDevice(target_device);
        }
    }

    ~ScopedHipDevice() {
        if (restore && prev_device >= 0) {
            (void)hipSetDevice(prev_device);
        }
    }

    ScopedHipDevice(const ScopedHipDevice&) = delete;
    ScopedHipDevice& operator=(const ScopedHipDevice&) = delete;
};

hipMemAllocationProp make_vmm_prop(int device_id) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device_id;
    return prop;
}

} // namespace

VmmPool::~VmmPool() {
    release_stage();
}

VmmPool::VmmPool(VmmPool&& other) noexcept
    : device_id_(other.device_id_),
      allow_fallback_(other.allow_fallback_),
      initialized_(other.initialized_),
      using_vmm_(other.using_vmm_),
      stage_is_vmm_(other.stage_is_vmm_),
      granularity_(other.granularity_),
      stage_ptr_(other.stage_ptr_),
      mapped_bytes_(other.mapped_bytes_),
      requested_bytes_(other.requested_bytes_),
      sub_offset_(other.sub_offset_),
      alloc_handle_(other.alloc_handle_),
      last_status_(std::move(other.last_status_)) {
    other.initialized_ = false;
    other.using_vmm_ = false;
    other.stage_is_vmm_ = false;
    other.stage_ptr_ = nullptr;
    other.mapped_bytes_ = 0;
    other.requested_bytes_ = 0;
    other.sub_offset_ = 0;
    other.alloc_handle_ = hipMemGenericAllocationHandle_t{};
}

VmmPool& VmmPool::operator=(VmmPool&& other) noexcept {
    if (this != &other) {
        release_stage();
        device_id_ = other.device_id_;
        allow_fallback_ = other.allow_fallback_;
        initialized_ = other.initialized_;
        using_vmm_ = other.using_vmm_;
        stage_is_vmm_ = other.stage_is_vmm_;
        granularity_ = other.granularity_;
        stage_ptr_ = other.stage_ptr_;
        mapped_bytes_ = other.mapped_bytes_;
        requested_bytes_ = other.requested_bytes_;
        sub_offset_ = other.sub_offset_;
        alloc_handle_ = other.alloc_handle_;
        last_status_ = std::move(other.last_status_);

        other.initialized_ = false;
        other.using_vmm_ = false;
        other.stage_is_vmm_ = false;
        other.stage_ptr_ = nullptr;
        other.mapped_bytes_ = 0;
        other.requested_bytes_ = 0;
        other.sub_offset_ = 0;
        other.alloc_handle_ = hipMemGenericAllocationHandle_t{};
    }
    return *this;
}

bool VmmPool::init(int device_id, bool allow_fallback, std::string* err) {
    release_stage();
    device_id_ = device_id;
    allow_fallback_ = allow_fallback;
    granularity_ = kDefaultGranularity;

    const hipMemAllocationProp prop = make_vmm_prop(device_id_);
    size_t queried_gran = 0;
    hipError_t st = hipMemGetAllocationGranularity(
        &queried_gran, &prop, hipMemAllocationGranularityRecommended);
    if (st != hipSuccess || queried_gran == 0) {
        st = hipMemGetAllocationGranularity(
            &queried_gran, &prop, hipMemAllocationGranularityMinimum);
    }

    if (st == hipSuccess && queried_gran > 0) {
        if (queried_gran < kDefaultGranularity && (kDefaultGranularity % queried_gran == 0)) {
            granularity_ = kDefaultGranularity;
        } else {
            granularity_ = queried_gran;
        }
        using_vmm_ = true;
        initialized_ = true;
        last_status_ = "vmm_ready";
        return true;
    }

    using_vmm_ = false;
    const char* hip_msg = hipGetErrorString(st);
    last_status_ = std::string("vmm_granularity_unavailable: ") + (hip_msg ? hip_msg : "unknown");
    if (allow_fallback_) {
        initialized_ = true;
        return true;
    }
    initialized_ = false;
    if (err) {
        *err = last_status_;
    }
    return false;
}

void* VmmPool::allocate_stage(size_t bytes, std::string* err) {
    if (!initialized_) {
        if (!init(device_id_, allow_fallback_, err)) {
            return nullptr;
        }
    }

    release_stage();
    if (bytes == 0) {
        return nullptr;
    }

    const size_t aligned_bytes = vmm_align_up(bytes, granularity_);
    if (aligned_bytes == 0) {
        last_status_ = "vmm_align_overflow";
        if (err) *err = last_status_;
        return nullptr;
    }

    ScopedHipDevice dev_guard(device_id_);

    if (using_vmm_) {
        const hipMemAllocationProp prop = make_vmm_prop(device_id_);
        hipMemGenericAllocationHandle_t handle{};
        void* va_ptr = nullptr;
        bool created = false;
        bool reserved = false;
        bool mapped = false;

        hipError_t st = hipMemCreate(&handle, aligned_bytes, &prop, 0);
        if (st == hipSuccess) {
            created = true;
            st = hipMemAddressReserve(&va_ptr, aligned_bytes, granularity_, nullptr, 0);
        }
        if (st == hipSuccess) {
            reserved = true;
            st = hipMemMap(va_ptr, aligned_bytes, 0, handle, 0);
        }
        if (st == hipSuccess) {
            mapped = true;
            hipMemAccessDesc access_desc{};
            access_desc.location.type = hipMemLocationTypeDevice;
            access_desc.location.id = device_id_;
            access_desc.flags = hipMemAccessFlagsProtReadWrite;
            st = hipMemSetAccess(va_ptr, aligned_bytes, &access_desc, 1);
        }

        if (st == hipSuccess && va_ptr != nullptr) {
            stage_ptr_ = static_cast<uint8_t*>(va_ptr);
            alloc_handle_ = handle;
            mapped_bytes_ = aligned_bytes;
            requested_bytes_ = bytes;
            sub_offset_ = 0;
            stage_is_vmm_ = true;
            using_vmm_ = true;
            last_status_ = "vmm_mapped";
            return stage_ptr_;
        }

        if (mapped && va_ptr != nullptr) {
            (void)hipMemUnmap(va_ptr, aligned_bytes);
        }
        if (reserved && va_ptr != nullptr) {
            (void)hipMemAddressFree(va_ptr, aligned_bytes);
        }
        if (created) {
            (void)hipMemRelease(handle);
        }

        using_vmm_ = false;
        const char* hip_msg = hipGetErrorString(st);
        last_status_ = std::string("vmm_map_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (!allow_fallback_) {
            if (err) *err = last_status_;
            return nullptr;
        }
    }

    // Automatic fallback to hipMalloc
    void* fallback_ptr = nullptr;
    hipError_t mst = hipMalloc(&fallback_ptr, aligned_bytes);
    if (mst != hipSuccess || fallback_ptr == nullptr) {
        const char* hip_msg = hipGetErrorString(mst);
        last_status_ = std::string("fallback_hipMalloc_failed: ") + (hip_msg ? hip_msg : "unknown");
        if (err) *err = last_status_;
        return nullptr;
    }

    stage_ptr_ = static_cast<uint8_t*>(fallback_ptr);
    mapped_bytes_ = aligned_bytes;
    requested_bytes_ = bytes;
    sub_offset_ = 0;
    stage_is_vmm_ = false;
    using_vmm_ = false;
    last_status_ = "fallback_hipMalloc";
    return stage_ptr_;
}

void VmmPool::release_stage() {
    if (stage_ptr_ != nullptr) {
        ScopedHipDevice dev_guard(device_id_);
        (void)hipDeviceSynchronize();
        if (stage_is_vmm_) {
            (void)hipMemUnmap(stage_ptr_, mapped_bytes_);
            (void)hipMemRelease(alloc_handle_);
            (void)hipMemAddressFree(stage_ptr_, mapped_bytes_);
            (void)hipDeviceSynchronize();
        } else {
            (void)hipFree(stage_ptr_);
            hipMemPool_t def_pool = nullptr;
            if (hipDeviceGetDefaultMemPool(&def_pool, device_id_) == hipSuccess && def_pool != nullptr) {
                (void)hipMemPoolTrimTo(def_pool, 0);
            }
        }
    }
    stage_ptr_ = nullptr;
    mapped_bytes_ = 0;
    requested_bytes_ = 0;
    sub_offset_ = 0;
    stage_is_vmm_ = false;
    alloc_handle_ = hipMemGenericAllocationHandle_t{};
}

void* VmmPool::sub_alloc(size_t bytes, size_t alignment) {
    if (stage_ptr_ == nullptr) {
        return nullptr;
    }
    if (alignment == 0) {
        alignment = 1;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(stage_ptr_);
    if (sub_offset_ > std::numeric_limits<uintptr_t>::max() - base_addr) {
        return nullptr;
    }
    const uintptr_t cur_addr = base_addr + static_cast<uintptr_t>(sub_offset_);
    const uintptr_t rem = cur_addr % static_cast<uintptr_t>(alignment);
    size_t pad = 0;
    if (rem != 0) {
        pad = alignment - static_cast<size_t>(rem);
        if (sub_offset_ > std::numeric_limits<size_t>::max() - pad) {
            return nullptr;
        }
    }
    const size_t aligned = sub_offset_ + pad;
    if (aligned > mapped_bytes_ || bytes > mapped_bytes_ - aligned) {
        return nullptr;
    }
    void* out = stage_ptr_ + aligned;
    sub_offset_ = aligned + bytes;
    return out;
}

void VmmPool::sub_reset(size_t saved_mark) {
    if (saved_mark <= mapped_bytes_) {
        sub_offset_ = saved_mark;
    }
}

} // namespace r9700
