// bf16_rne.hpp — portable bf16 round-to-nearest-even (RNE) primitive.
// Matches xuan bf16_round_f32 / rms_rope_split_half_:
//   u = f32_bits(v); if NaN -> (u>>16)|0x0040;
//   u += 0x7FFF + ((u>>16)&1); result = (u>>16)   // top 16 bits = bf16
// Host C++20, compiles on any compiler (no GPU, no DPC++).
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

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u)) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}
inline float bf16_to_f32(const __hip_bfloat16& v) noexcept {
    return bf16_to_f32(static_cast<uint16_t>(v.bits));
}
inline __hip_bfloat16 f32_to_bf16(float v) noexcept {
    return __hip_bfloat16(f32_to_bf16_rne(v));
}
