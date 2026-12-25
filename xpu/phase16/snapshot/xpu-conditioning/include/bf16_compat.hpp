// bf16_compat.hpp — portable bf16 type for host C++20 compilation.
// On B70 with DPC++/HIP, __hip_bfloat16 is provided by the toolchain.
// On this host (no DPC++ compiler), we define a minimal substitute so the
// prototype compiles standalone. All bf16 values are stored as raw uint16_t bits.
// Conversion uses round-to-nearest-even matching xuan bf16_round_f32.
#pragma once

#include <cstdint>
#include <cstring>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__) && \
    !defined(__SYCL_DEVICE_ONLY__) && !defined(__hip_bfloat16__)
// Host fallback: raw 16-bit bf16 storage.
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
};
#define __hip_bfloat16__ 1  // marks the host fallback type as defined (phase 16)
// Enable assignment from float via helper (not implicit to avoid silent casts).
#endif

// Portable conversions (work with both real __hip_bfloat16 and the host fallback).
inline float bf16_to_f32_portable(const __hip_bfloat16& v) noexcept {
    uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(v.bits)) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Overload for raw 16-bit bf16 bits (e.g. loaded from a safetensors F16/BF16
// buffer without constructing the fallback type first).
inline float bf16_to_f32_portable(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline __hip_bfloat16 f32_to_bf16_portable(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return __hip_bfloat16(static_cast<uint16_t>((u >> 16) | 0x0040u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return __hip_bfloat16(static_cast<uint16_t>(u >> 16));
}
