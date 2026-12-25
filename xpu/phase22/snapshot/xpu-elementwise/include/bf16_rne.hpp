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

#if !defined(__hip_bfloat16__)
#define __hip_bfloat16__ 1
// phase 17: keep ONE portable bf16 storage struct for every toolchain.  Under
// `icpx -fsycl` the DPC++ SYCL headers have no HIP-style __hip_bfloat16 — this
// type is the prototype's own storage convention (.bits, 16-bit raw).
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

// phase 17: raw-bits access helper (the host struct's .bits member).
// Guarded: several module headers define the same helpers and can be included
// in the same TU (they are identical).
#ifndef XPU_BF16_RAW_BITS_DEFINED
#define XPU_BF16_RAW_BITS_DEFINED 1
inline uint16_t bf16_raw_bits(__hip_bfloat16 v) noexcept { return v.bits; }
inline __hip_bfloat16 bf16_from_raw(uint16_t b) noexcept { return __hip_bfloat16(b); }
#endif  // XPU_BF16_RAW_BITS_DEFINED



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
    return bf16_to_f32(bf16_raw_bits(v));
}

inline __hip_bfloat16 f32_to_bf16_rne(float v, /*tag*/ int) noexcept {
    return bf16_from_raw(f32_to_bf16_rne(v));
}
