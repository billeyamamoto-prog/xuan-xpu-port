// xmx_compat.hpp — portable XMX / joint_matrix shim for host compilation.
//
// On B70 with DPC++ / SYCL (oneAPI 2026.2), the real <sycl/ext/intel/joint_matrix.hpp>
// exposes the XMX BF16/INT8 dot pipes (16x16x16 / 32x64x32 bf16, 8x16x32 int8).
// On this host (no DPC++ compiler), we provide a minimal substitute so the
// prototype compiles standalone with any C++20 compiler. Device kernels are
// stubs here; fill in on B70 with `icpx -fsycl`.
//
// Original code, Apache-2.0. Public information only.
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



// Portable f32 <-> bf16 (round-to-nearest-even, matches xuan bf16_round_f32).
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
    return bf16_to_f32(bf16_raw_bits(v));
}
inline __hip_bfloat16 f32_to_bf16(float v) noexcept {
    return bf16_from_raw(f32_to_bf16_rne(v));
}

// sycl::queue: use <sycl/sycl.hpp> when it is available (real oneAPI on B70,
// or the superbuild host stub xpu-superbuild/common/sycl/sycl.hpp); otherwise
// fall back to a minimal forward declaration.
#if defined(__has_include) && __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
#else
namespace sycl {
class queue {
public:
    queue() = default;
    ~queue() = default;
    queue(const queue&) = default;
    queue& operator=(const queue&) = default;
};
}  // namespace sycl
#endif

// Placeholder namespace for XMX joint_matrix intrinsics. On B70, replace with
// the real SYCL ext intel joint_matrix API; on this host these are stubs that
// compile standalone but perform no device work.
namespace xmx {
// XMX dot tile shapes (B70 Xe-LP+)
inline constexpr int32_t kXmxM = 32;
inline constexpr int32_t kXmxN = 64;
inline constexpr int32_t kXmxK = 32;

// BF16 dot: acc[m][n] += a[m][k] * b[k][n]  (fp32 accumulator). Stub on host.
inline void dot_bf16_acc_f32(const __hip_bfloat16* /*a*/,
                             const __hip_bfloat16* /*b*/,
                             float* /*acc*/,
                             int32_t /*m*/, int32_t /*n*/, int32_t /*k*/,
                             sycl::queue& /*q*/) {
    // stub: real implementation uses joint_matrix::mul_acc on B70
}
// INT8 weight x BF16 act dot: acc[m][n] += int8_w[m][k] * bf16_act[k][n].
inline void dot_i8_bf16_acc_f32(const int8_t* /*w*/,
                                const __hip_bfloat16* /*a*/,
                                float* /*acc*/,
                                int32_t /*m*/, int32_t /*n*/, int32_t /*k*/,
                                sycl::queue& /*q*/) {
    // stub
}
}  // namespace xmx
