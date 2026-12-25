// bf16_rne.hpp — portable bf16 round-to-nearest-even (RNE) primitive.
//
// Matches xuan bf16_round_f32 / rms_rope_split_half_:
//   u = f32_bits(v);  if NaN -> (u>>16)|0x0040;
//   u += 0x7FFF + ((u>>16)&1);  result = (u>>16)   // top 16 bits = bf16
//
// Round-to-nearest-even: ties go to even mantissa. This is the exact torch/XPU
// bf16 cast semantics. Host C++20, compiles on any compiler (no GPU, no DPC++).
//
// On B70 with DPC++/HIP, __hip_bfloat16 and __float2bfloat16 are provided by the
// toolchain; here we supply a portable substitute so the reference compiles standalone.
#pragma once

#include <cstdint>
#include <cstring>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__) && \
    !defined(__SYCL_DEVICE_ONLY__) && !defined(__hip_bfloat16__)
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
};
#define __hip_bfloat16__ 1  // marks the host fallback type as defined (phase 16)
#endif

// Convert f32 -> bf16 bits with round-to-nearest-even.
inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    // Canonical bf16 NaN: quiet, top mantissa bit set.
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // RNE: add 0x7FFF + round bit (bit 16 of mantissa), then take top 16 bits.
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Convert bf16 bits -> f32 (lossless upcast).
inline float bf16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Round-trip through bf16 (exact torch bf16 cast semantics).
inline float bf16_rne(float v) noexcept {
    return bf16_to_f32(f32_to_bf16_rne(v));
}

inline float bf16_to_f32(const __hip_bfloat16& v) noexcept {
    return bf16_to_f32(static_cast<uint16_t>(v.bits));
}

inline __hip_bfloat16 f32_to_bf16_rne(float v, /*tag*/ int) noexcept {
    return __hip_bfloat16(f32_to_bf16_rne(v));
}
