// sycl_stub/sycl/sycl.hpp — MINIMAL host-only SYCL stand-in for the parity
// tests (phase 37). Executes every kernel SERIAL on the CPU; device pointers
// are plain host pointers; malloc_host/free host memory; memcpy/memset/wait
// are immediate (in-order trivially). Exactly enough surface for
// xpu-qwen3vl-encoder (include/ + src/, NOT the TE_ENABLE_XMX_FASTPATH parts).
//
// NOT a SYCL implementation — never used on the B70 (do NOT add
// tests/sycl_stub to the include path of device builds).
//
// The module gets <sycl/sycl.hpp> via -I tests/sycl_stub; the real SYCL
// headers win in every other build.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace sycl_stub_bf16 {

// Round-to-nearest-EVEN fp32 -> bf16 bits (the rounding the device uses).
inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0)
        return static_cast<uint16_t>(((b >> 16) | 0x0040u) & 0xFFFFu);  // NaN
    const uint32_t lsb = (b >> 16) & 1u;
    const uint32_t r = (b + 0x7FFFu + lsb) >> 16;
    return static_cast<uint16_t>(r & 0xFFFFu);
}
inline float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t b = static_cast<uint32_t>(bits) << 16;
    float v;
    std::memcpy(&v, &b, 4);
    return v;
}

}  // namespace sycl_stub_bf16

// The module refers to __hip_bfloat16 unqualified (it works with
// `using namespace sycl;` active in the module headers, so the type is found
// whether the real build defines it globally or inside namespace sycl; the
// stub provides both routes).
namespace sycl {

class __hip_bfloat16 {
public:
    __hip_bfloat16() = default;
    explicit __hip_bfloat16(float v) : bits_(sycl_stub_bf16::f32_to_bf16_rne(v)) {}
    explicit __hip_bfloat16(int v) : __hip_bfloat16(static_cast<float>(v)) {}
    operator float() const { return sycl_stub_bf16::bf16_bits_to_f32(bits_); }
private:
    uint16_t bits_ = 0;
};

template <int Dims> class id;
template <>
class id<1> {
public:
    explicit id(size_t v) : v_(v) {}
    size_t operator[](int) const { return v_; }
private:
    size_t v_;
};

template <int Dims> class range;
template <>
class range<1> {
public:
    explicit range(size_t v) : v_(v) {}
    size_t operator[](int) const { return v_; }
    size_t size() const { return v_; }
private:
    size_t v_;
};

class event {};   // phase 44: opaque stub (host replay is serial anyway)

class handler {
public:
    template <typename F>
    void parallel_for(range<1> r, F&& f) {
        for (size_t i = 0; i < r.size(); ++i) f(id<1>(i));
    }
    // phase 44: real SYCL handler has depends_on(event); the host stub runs
    // everything serially, so the dependency is a no-op here.
    void depends_on(event) {}
};

class queue {
public:
    queue() = default;
    template <typename F>
    event submit(F&& f) {
        handler h;
        f(h);
        return event{};
    }
    void memcpy(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
    void memset(void* dst, int v, size_t n) { std::memset(dst, v, n); }
    void wait() {}
};

inline void* malloc_host(size_t n, queue&) {
    // zero-filled so reruns are deterministic even if a kernel reads a byte it
    // never wrote (the tiling coverage tests are the real guard for that).
    void* p = std::calloc(n ? n : 1, 1);
    if (!p) std::abort();
    return p;
}
inline void free(void* p, queue&) { std::free(p); }

}  // namespace sycl

using ::sycl::__hip_bfloat16;  // global alias (module uses it unqualified)
