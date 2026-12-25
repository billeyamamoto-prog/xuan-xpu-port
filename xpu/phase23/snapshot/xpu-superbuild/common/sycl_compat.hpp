// sycl_compat.hpp — canonical shared SYCL stub for the xpu-superbuild.
//
// Provides a single, consistent sycl::queue / malloc_device / malloc_host /
// free stub used by all host-only builds of xpu-* modules. On B70 with real
// <sycl/sycl.hpp>, this header is a no-op passthrough.
//
// This is the DEFINITIVE copy. Each xpu-* module may carry its own local copy
// for independence, but the superbuild prefers this shared copy (one definition,
// no ODR risk, consistent behavior).
//
// Original code, Apache-2.0. Public information only.
// PROTOTYPE: not compiled on B70 here — host C++20 only in this environment.
// Label "not compiled here".
//
// —— 外鄉人 (Orca), xpu-superbuild.

#pragma once

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include) && __has_include(<sycl/sycl.hpp>)
// Real oneAPI DPC++ path: use the real SYCL headers. Nothing to declare here.
// (phase 17: common/sycl/sycl.hpp carries the oneAPI guard that forwards to
//  the compiler's own <sycl/sycl.hpp> via include_next when a DPC++ toolchain
//  is loaded; without that guard the superbuild's common/ include dir would
//  shadow the real header with the host stub.)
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

    // Stub: host-only memcpy (no real device). On real SYCL this returns
    // sycl::event.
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

// Host-only fallback bfloat16 storage type (struct convention, same as
// common/sycl/sycl.hpp and the module bf16_rne.hpp / bf16_compat.hpp headers).
#if !defined(__hip_bfloat16__)
#define __hip_bfloat16__ 1
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
    explicit __hip_bfloat16(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
            bits = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7fffu + ((u >> 16) & 1u);
            bits = static_cast<uint16_t>(u >> 16);
        }
    }
    explicit operator float() const {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }
};
#endif  // !defined(__hip_bfloat16__)

#endif  // __has_include(<sycl/sycl.hpp>)
