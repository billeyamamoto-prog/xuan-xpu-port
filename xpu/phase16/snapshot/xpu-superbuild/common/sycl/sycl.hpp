// sycl/sycl.hpp — self-contained minimal SYCL stub for host-only compilation.
//
// When the superbuild adds xpu-superbuild/common/ to the include path,
// `#include <sycl/sycl.hpp>` resolves here (common/sycl/sycl.hpp) instead of
// the real oneAPI header. Provides sycl::queue, sycl::malloc_device,
// sycl::malloc_host, sycl::free, and __hip_bfloat16 — enough for the host
// C++20 prototypes of xpu-* modules that include <sycl/sycl.hpp> directly.
//
// On B70 with real oneAPI, the compiler's system include path provides the
// real <sycl/sycl.hpp> first; this stub is not used.
//
// Original code, Apache-2.0. Public information only.
// Label "not compiled here".
//
// —— 外鄉人 (Orca), xpu-superbuild.

#pragma once

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sycl {

class queue {
public:
    queue() = default;
    ~queue() = default;
    queue(const queue&) = default;
    queue& operator=(const queue&) = default;
    queue(queue&&) = default;
    queue& operator=(queue&&) = default;

    // Host-only memcpy stub (no real device). On real SYCL this returns
    // sycl::event.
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

// Host-only fallback bfloat16 storage type.
//
// Matches the convention used by the xpu-* module headers (bf16_rne.hpp /
// bf16_compat.hpp / xmx_compat.hpp): `struct __hip_bfloat16 { uint16_t bits; }`
// guarded by the `__hip_bfloat16__` macro.  Defining the macro here as well
// keeps the module headers from re-defining the struct in the same TU
// (phase 16 fix: the previous `using __hip_bfloat16 = uint16_t;` conflicted
// with the module struct definitions).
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
