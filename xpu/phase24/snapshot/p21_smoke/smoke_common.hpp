// smoke_common.hpp — phase 21 GPU smoke harness helpers (synthetic data only).
// Phase-21 changes vs the phase-20 copy:
//   * one heap-allocated device buffer per tensor, filled through a pinned
//     host staging buffer (malloc_host + queue::memcpy) — no kernel ever sees
//     a host pointer.
//   * explicit cooperative launch <-> blocking wait, so a failing kernel shows
//     up as a catchable sycl::exception on the host instead of being reaped at
//     process exit (phase-20 segfaulted after the queue had been torn down).
//   * CPU-side launch-plan audit struct (work-items / SLM bytes / index
//     bounds) printed before anything is submitted to the device.
// No owner weights, no model files, small shapes, scratch-only on device.
#pragma once

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <limits>

namespace p21 {

struct ShapeCheck {
    int64_t bytes = 0;
    int64_t work_items = 0;
    bool ok = false;
    char detail[256] = {0};
};

inline bool check_bytes(const char* name, int64_t bytes, ShapeCheck& out) {
    if (bytes <= 0) {
        std::snprintf(out.detail, sizeof(out.detail), "%s: non-positive bytes %lld",
                      name, (long long)bytes);
        out.ok = false;
        return false;
    }
    if (bytes > (2LL << 30)) {
        std::snprintf(out.detail, sizeof(out.detail), "%s: %lld bytes exceeds 2 GiB cap",
                      name, (long long)bytes);
        out.ok = false;
        return false;
    }
    out.bytes = bytes;
    out.ok = true;
    return true;
}

inline bool check_work_items(int64_t wi, ShapeCheck& out) {
    out.work_items = wi;
    if (wi <= 0 || wi > 98304) {
        std::snprintf(out.detail, sizeof(out.detail), "work-items %lld out of [1, 98304]",
                      (long long)wi);
        out.ok = false;
        return false;
    }
    return true;
}

// Error metrics vs a f32 host reference.  Each input is a flat bf16 bit vector.
inline void metrics_bf16_vs_f32(const std::vector<uint16_t>& got,
                                const std::vector<float>& ref,
                                double& relL2, double& maxabs, bool& finite) {
    double num = 0.0, den = 0.0;
    maxabs = 0.0;
    finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t u = static_cast<uint32_t>(got[i]) << 16;
        float g; std::memcpy(&g, &u, sizeof(g));
        if (!std::isfinite(g)) { finite = false; g = 0.0f; }
        const double e = static_cast<double>(g) - static_cast<double>(ref[i]);
        num += e * e;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        maxabs = std::max(maxabs, std::fabs(e));
    }
    relL2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

inline std::vector<uint16_t> to_bf16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u; std::memcpy(&u, &v[i], sizeof(u));
        if (((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0)) {
            out[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7fffu + ((u >> 16) & 1u);
            out[i] = static_cast<uint16_t>(u >> 16);
        }
    }
    return out;
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Deterministic synthetic fill: small, zero-mean-ish, finite.
inline std::vector<float> synth_f32(size_t n, uint32_t seed, float amp = 1.0f) {
    std::vector<float> v(n);
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>((x >> 8) & 0xffffff) / 16777216.0f;
        v[i] = amp * (2.0f * u - 1.0f);
    }
    return v;
}

// Pinned host staging buffer (RAII).  H2D only through queue::memcpy from a
// malloc_host buffer; D2H only into one.
template <typename T>
class PinnedBuf {
public:
    PinnedBuf(sycl::queue& q, size_t n) : q_(q), n_(n), p_(nullptr) {
        if (n) p_ = static_cast<T*>(sycl::malloc_host(n * sizeof(T), q));
    }
    ~PinnedBuf() { if (p_) sycl::free(p_, q_); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    T* data() { return p_; }
    size_t size() const { return n_; }
private:
    sycl::queue& q_;
    size_t n_;
    T* p_;
};

template <typename T>
inline void h2d(sycl::queue& q, T* dev_dst, const std::vector<T>& src) {
    PinnedBuf<T> pin(q, src.size());
    std::memcpy(pin.data(), src.data(), src.size() * sizeof(T));
    q.memcpy(dev_dst, pin.data(), src.size() * sizeof(T)).wait();
}

template <typename T>
inline void d2h(sycl::queue& q, std::vector<T>& dst, const T* dev_src) {
    PinnedBuf<T> pin(q, dst.size());
    q.memcpy(pin.data(), dev_src, dst.size() * sizeof(T)).wait();
    std::memcpy(dst.data(), pin.data(), dst.size() * sizeof(T));
}

struct Timer {
    std::chrono::steady_clock::time_point t0;
    Timer() : t0(std::chrono::steady_clock::now()) {}
    double ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace p21
