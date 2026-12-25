// sycl_compat.hpp — minimal SYCL subset for host-only compilation (no DPC++).
//
// When real SYCL headers are available (<sycl/sycl.hpp>), this header does
// nothing and the real oneAPI types/functions are used. When they are not
// available (this development machine), it provides stub declarations so the
// host C++20 prototype compiles standalone. NOT compiled on B70 — label "not
// compiled here".
//
// Provides: sycl::queue (memcpy/wait), sycl::malloc_device/malloc_host/free.
// The stub queue::memcpy performs a host memcpy (no real device), sufficient
// for host unit tests of the arena/staging logic.
//
// —— 外鄉人 (Orca), VMM/staging allocator module.

#pragma once

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include) && __has_include(<sycl/sycl.hpp>)
// Real oneAPI DPC++ path: use the real SYCL headers. Nothing to declare here.
#include <sycl/sycl.hpp>

#else
// ---------------- Host-only stub SYCL subset ----------------

namespace sycl {

class queue {
public:
    queue() = default;
    ~queue() = default;
    queue(const queue&) = default;
    queue& operator=(const queue&) = default;
    queue(queue&&) = default;
    queue& operator=(queue&&) = default;

    // Stub: host-only memcpy (no real device). Returns void; callers ignore the
    // event. On real SYCL this returns sycl::event.
    void memcpy(void* dest, const void* src, size_t nbytes) {
        if (dest && src && nbytes > 0) {
            std::memcpy(dest, src, nbytes);
        }
    }
    void wait() {}
};

inline void* malloc_device(size_t nbytes, const queue& /*q*/) {
    if (nbytes == 0) return nullptr;
    return std::malloc(nbytes);
}

inline void* malloc_host(size_t nbytes, const queue& /*q*/) {
    if (nbytes == 0) return nullptr;
    return std::malloc(nbytes);
}

inline void free(void* ptr, const queue& /*q*/) {
    std::free(ptr);
}

}  // namespace sycl

// Fallback bfloat16 storage type for host-only builds (16 bits, no arithmetic).
using __hip_bfloat16 = uint16_t;

#endif  // __has_include(<sycl/sycl.hpp>)
