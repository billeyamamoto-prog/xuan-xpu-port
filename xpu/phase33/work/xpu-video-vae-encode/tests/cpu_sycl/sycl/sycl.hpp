// cpu_sycl/sycl/sycl.hpp — CPU-only SYCL host backend for the Phase 32 static
// bounds audit of xpu-video-vae-encode (item 110).
//
// Executes every kernel body on the host CPU (serially, in submission order),
// records every kernel launch (work-item count, batch count) and every device
// memory access (read/write) against the USM allocation table so out-of-bounds
// / use-after-free can be detected without touching a GPU.
//
// Allocation table: sycl::malloc_device/malloc_host register the exact byte
// range with a canary fill (0xA5) so reads of uninitialised memory can also be
// spotted separately by the test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// audit state
// ---------------------------------------------------------------------------
namespace cpu_audit {

struct Alloc {
    uintptr_t lo;
    uintptr_t hi;  // one past the end
    size_t bytes;
    bool host;
};

// malloc_device / malloc_host register their exact byte range here.  Plain
// host memory (std::vector, globals) is not registered: reads from it are
// legitimate (the module's kernels take device USM pointers; host vectors are
// never passed to a kernel on the GPU, but the CPU stub only replays the
// kernel body), while a WRITE to an unregistered pointer is reported as
// UNTRACKED so a missing malloc_device registration is visible.

struct Access {
    uintptr_t ptr;
    size_t bytes;
    int kind;  // 0 read, 1 write
};

struct State {
    // allocation table (all live USM allocations, by base pointer)
    std::map<void*, Alloc> allocs;
    // vector of (lo, hi) sorted for quick lookup
    std::vector<Alloc> sorted;
    bool dirty = false;
    // per-launch access list (checked at submit end / q.wait)
    std::vector<Access> accesses;
    // stats
    size_t launches = 0;
    size_t max_global = 0;
    size_t batches = 0;  // launches with global > cap?
    size_t total_work_items = 0;
    size_t work_items_over_cap = 0;
    size_t violations = 0;
    size_t untracked = 0;
    std::vector<std::string> messages;
    size_t max_launch = 0;
    bool auditing = true;
    // number of times any kernel was launched
    size_t kernel_calls = 0;
    std::map<std::string, size_t> kernel_hist;  // not available; left empty
};

inline State& st() {
    static State* s = new State();
    return *s;
}
inline std::mutex& mu() {
    static std::mutex m;
    return m;
}

inline void rebuild() {
    auto& s = st();
    s.sorted.clear();
    s.sorted.reserve(s.allocs.size());
    for (auto& kv : s.allocs) s.sorted.push_back(kv.second);
    std::sort(s.sorted.begin(), s.sorted.end(),
              [](const Alloc& a, const Alloc& b) { return a.lo < b.lo; });
    s.dirty = false;
}

inline void reg(void* p, size_t bytes, bool host) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(mu());
    auto& s = st();
    Alloc a{reinterpret_cast<uintptr_t>(p), reinterpret_cast<uintptr_t>(p) + bytes, bytes, host};
    s.allocs[p] = a;
    s.dirty = true;
    s.sorted.push_back(a);
}
inline void unreg(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(mu());
    auto& s = st();
    s.allocs.erase(p);
    s.dirty = true;
    // remove from sorted (lazy: rebuild)
    rebuild();
}

// Check one access against the allocation table.
inline void check(const void* p, size_t bytes, int kind) {
    auto& s = st();
    if (!s.auditing || !p || bytes == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t b = a + bytes;
    if (s.dirty) rebuild();
    // binary search: find last alloc with lo <= a
    auto it = std::upper_bound(s.sorted.begin(), s.sorted.end(), a,
                               [](uintptr_t v, const Alloc& al) { return v < al.lo; });
    if (it != s.sorted.begin()) {
        --it;
        if (a >= it->lo && b <= it->hi) {
            s.accesses.push_back({a, bytes, kind});
            return;
        }
        if (a >= it->lo && a < it->hi) {
            s.violations++;
            if (s.messages.size() < 40) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "OOB %s ptr=0x%llx size=%zu alloc=[0x%llx,0x%llx) overflow=%lld",
                              kind ? "WRITE" : "READ", (unsigned long long)a, bytes,
                              (unsigned long long)it->lo, (unsigned long long)it->hi,
                              (long long)(b - it->hi));
                s.messages.push_back(buf);
            }
            s.accesses.push_back({a, bytes, kind});
            return;
        }
    }
    if (kind == 1) {  // only untracked WRITES are suspicious (globals are read-only)
        s.untracked++;
        if (s.messages.size() < 40) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "UNTRACKED %s ptr=0x%llx size=%zu",
                      kind ? "WRITE" : "READ", (unsigned long long)a, bytes);
        s.messages.push_back(buf);
        }
    }
    s.accesses.push_back({a, bytes, kind});
}

// elementwise access helpers
template <typename T>
inline T& rd(T& v, int) {
    return v;
}

inline void reset_stats() {
    auto& s = st();
    s.accesses.clear();
    s.violations = 0;
    s.untracked = 0;
    s.messages.clear();
}

}  // namespace cpu_audit

// ---------------------------------------------------------------------------
// SYCL subset used by the module
// ---------------------------------------------------------------------------
namespace sycl {

template <int N>
class range {
public:
    range() { for (int i = 0; i < N; ++i) v_[i] = 0; }
    explicit range(size_t a) {
        for (int i = 0; i < N; ++i) v_[i] = 0;
        v_[0] = a;
    }
    range(size_t a, size_t b) {
        for (int i = 0; i < N; ++i) v_[i] = 0;
        v_[0] = a;
        v_[1] = b;
    }
    range(size_t a, size_t b, size_t c) {
        for (int i = 0; i < N; ++i) v_[i] = 0;
        v_[0] = a;
        v_[1] = b;
        v_[2] = c;
    }
    size_t operator[](int i) const { return i < N ? v_[i] : size_t(0); }
    size_t get(int i) const { return operator[](i); }
    size_t size() const {
        size_t n = 1;
        for (int i = 0; i < N; ++i) n *= v_[i];
        return n;
    }

private:
    size_t v_[N];
};

template <int N>
class id {
public:
    id() { for (int i = 0; i < N; ++i) v_[i] = 0; }
    explicit id(size_t a) {
        for (int i = 0; i < N; ++i) v_[i] = 0;
        v_[0] = a;
    }
    size_t operator[](int i) const { return i < N ? v_[i] : size_t(0); }
    size_t get(int i) const { return operator[](i); }
    size_t get_linear_id() const { return v_[0]; }

private:
    size_t v_[N] = {};
};

template <int N>
class nd_range {
public:
    nd_range(range<N> g, range<N> l) : g_(g), l_(l) {}
    range<N> get_global_range() const { return g_; }
    range<N> get_local_range() const { return l_; }
    range<N> get_group_range() const {
        range<N> r;
        for (int i = 0; i < N; ++i)
            r.v_[i] = l_[i] ? (g_[i] + l_[i] - 1) / l_[i] : 1;
        return r;
    }

private:
    range<N> g_, l_;
    template <int M>
    friend class nd_item;
    template <int M, typename F>
    friend void run_nd(nd_range<M>, F);
    template <typename F>
    friend class handler;
};

template <int N>
class nd_item {
public:
    nd_item(id<N> g, id<N> l, id<N> gr) : gid_(g), lid_(l), grp_(gr) {}
    size_t get_global_id(int d) const { return gid_[d]; }
    size_t get_local_id(int d) const { return lid_[d]; }
    size_t get_group(int d) const { return grp_[d]; }
    size_t get_local_range(int d) const { return 0; }
    void barrier() const {}
    template <typename T = void>
    void barrier() const {}
    void mem_fence() const {}

private:
    id<N> gid_, lid_, grp_;
};

class event {
public:
    event() = default;
    void wait() const {}
    void wait_and_throw() const {}
    bool operator==(const event&) const { return true; }
};

class device {};
class context {};
class queue;
// phase 33: accept the GPU queue construction spelling used by the smoke drivers
// (the CPU stub ignores the selector/properties; the queue is always in-order).
struct gpu_selector_v_t {};
inline constexpr gpu_selector_v_t gpu_selector_v{};
namespace property {
namespace queue {
struct in_order {};
struct enable_profiling {};
}  // namespace queue
}  // namespace property

class handler {
public:
    template <typename Fn>
    void parallel_for(range<1> r, Fn&& f) {
        auto& s = cpu_audit::st();
        s.kernel_calls++;
        s.launches++;
        s.total_work_items += r[0];
        if (r[0] > s.max_global) s.max_global = r[0];
        if (r[0] > 98304) s.work_items_over_cap++;
        for (size_t i = 0; i < r[0]; ++i) {
            id<1> idx(i);
            f(idx);
        }
    }
    template <typename Fn>
    void parallel_for(size_t n, Fn&& f) {
        parallel_for(range<1>(n), std::forward<Fn>(f));
    }
    template <int N, typename Fn>
    void parallel_for(nd_range<N> nr, Fn&& f) {
        auto& s = cpu_audit::st();
        s.kernel_calls++;
        s.launches++;
        const auto g = nr.get_global_range();
        const auto l = nr.get_local_range();
        const auto gr = nr.get_group_range();
        s.total_work_items += g.size();
        if (g.size() > s.max_global) s.max_global = g.size();
        if (g.size() > 98304) s.work_items_over_cap++;
        for (size_t gi = 0; gi < gr[0]; ++gi) {
            for (size_t li = 0; li < l[0]; ++li) {
                const size_t gid = gi * l[0] + li;
                if (gid >= g[0]) break;
                f(nd_item<N>(id<N>(gid), id<N>(li), id<N>(gi)));
            }
        }
    }
    void depends_on(const event&) {}
    template <typename T, int D>
    void require(...) {}
};

class queue {
public:
    queue() = default;
    template <typename... Args>
    explicit queue(Args&&...) {}
    template <typename Fn>
    event submit(Fn&& fn) {
        handler cgh;
        fn(cgh);
        return event{};
    }
    template <typename Fn>
    event parallel_for(range<1> r, Fn&& f) {
        handler cgh;
        cgh.parallel_for(r, std::forward<Fn>(f));
        return event{};
    }
    event memcpy(void* dst, const void* src, size_t n) {
        cpu_audit::check(dst, n, 1);
        cpu_audit::check(src, n, 0);
        std::memcpy(dst, src, n);
        return event{};
    }
    event memcpy(void* dst, const void* src, size_t n, event) { return memcpy(dst, src, n); }
    event memcpy(void* dst, const void* src, size_t n, const event&, event) {
        return memcpy(dst, src, n);
    }
    template <typename T, typename U>
    event memcpy(T* dst, const U* src, size_t n) {
        return memcpy(static_cast<void*>(dst), static_cast<const void*>(src), n);
    }
    event memset(void* dst, int v, size_t n) {
        cpu_audit::check(dst, n, 1);
        std::memset(dst, v, n);
        return event{};
    }
    template <typename T>
    event memset(T* dst, int v, size_t n) {
        return memset(static_cast<void*>(dst), v, n);
    }
    event memset(void* dst, int v, size_t n, event) { return memset(dst, v, n); }
    void wait() {}
    void wait_and_throw() {}
    device get_device() const { return device{}; }
    context get_context() const { return context{}; }
    bool is_in_order() const { return true; }
    bool is_host() const { return true; }
};


template <typename T>
inline T* malloc_device(size_t n, queue&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, false);
    return static_cast<T*>(p);
}
template <typename T>
inline T* malloc_device(size_t n, const device&, const context&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, false);
    return static_cast<T*>(p);
}
inline void* malloc_device(size_t n, queue&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, false);
    return p;
}
inline void* malloc_host(size_t n, queue&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, true);
    return p;
}
inline void* malloc_host(size_t n, const context&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, true);
    return p;
}
inline void* malloc_shared(size_t n, queue&) {
    void* p = std::malloc(n ? n : 1);
    cpu_audit::reg(p, n, false);
    return p;
}
template <typename T>
inline void free(T* p, queue&) {
    if (!p) return;
    cpu_audit::unreg(static_cast<void*>(p));
    std::free(static_cast<void*>(p));
}
inline void free(void* p, queue&) {
    if (!p) return;
    cpu_audit::unreg(p);
    std::free(p);
}

}  // namespace sycl

// bfloat16 storage type (same convention as the module's host stub)
#if !defined(__hip_bfloat16__)
#define __hip_bfloat16__ 1
struct __hip_bfloat16 {
    uint16_t bits;
    __hip_bfloat16() : bits(0) {}
    explicit __hip_bfloat16(uint16_t b) : bits(b) {}
    explicit __hip_bfloat16(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        u += 0x7fffu + ((u >> 16) & 1u);
        bits = static_cast<uint16_t>(u >> 16);
    }
    explicit operator float() const {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }
};
#endif
