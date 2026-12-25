// sycl_compat.hpp — minimal SYCL subset for host-only compilation (no DPC++).
//
// Provides sycl::queue, sycl::malloc_device, sycl::malloc_host, sycl::free
// stubs so xpu_pipeline.cpp compiles on hosts without oneAPI. On B70 with real
// <sycl/sycl.hpp>, this header is NOT used (the real header is found first
// via the compiler's system include path).
//
// Original code, Apache-2.0. Public information only.
// Label "not compiled here".
//
// —— 外鄉人 (Orca), xpu-pipeline.

#pragma once

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include) && __has_include(<sycl/sycl.hpp>)
// Real oneAPI DPC++ path: use the real SYCL headers.
#include <sycl/sycl.hpp>

#else
namespace sycl {

class queue {
public:
    queue() = default;
    ~queue() = default;
    queue(const queue&) = default;
    queue& operator=(const queue&) = default;
    queue(queue&&) = default;
    queue& operator=(queue&&) = default;

    void memcpy(void* dest, const void* src, size_t nbytes) {
        if (dest && src && nbytes > 0) {
            std::memcpy(dest, src, nbytes);
        }
    }
    void wait() {}
};

inline void* malloc_device(size_t nbytes, const queue& /*q*/) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}

inline void* malloc_host(size_t nbytes, const queue& /*q*/) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}

inline void free(void* ptr, const queue& /*q*/) {
    std::free(ptr);
}

}  // namespace sycl

using __hip_bfloat16 = uint16_t;

#endif  // __has_include(<sycl/sycl.hpp>)
