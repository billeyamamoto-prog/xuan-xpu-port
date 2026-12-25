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

// phase 17: `__has_include_next(<sycl/sycl.hpp>)` can also be true because a
// MODULE carries a stub mapping include/sycl/sycl.hpp (xpu-pipeline-integration)
// on the include path — not because oneAPI is installed.  `sycl/ext/oneapi/
// bfloat16.hpp` exists only in the real oneAPI SYCL headers, so it is the
// discriminator: require it.
#if defined(__has_include_next) && __has_include_next(<sycl/ext/oneapi/bfloat16.hpp>) && \
    (defined(__INTEL_LLVM_COMPILER) || defined(__INTEL_CLANG_COMPILER) || \
     defined(SYCL_LANGUAGE_VERSION))
// phase 17: a oneAPI DPC++ toolchain is in use (icpx -fsycl) AND the compiler's
// own system include path also carries <sycl/sycl.hpp>. This common/sycl/sycl.hpp
// sits EARLIER on the include path (superbuild adds common/ globally:
// `-I .../common`), so it would shadow the real oneAPI header with the host
// stub below. Defer to the real header instead.
#  include_next <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>
// phase 17: the prototype sources spell the storage type __hip_bfloat16 (.bits,
// 16-bit raw) everywhere; the real oneAPI headers have no such type.  Provide
// the same portable struct the host stub uses.
#  if !defined(__hip_bfloat16__)
#    define __hip_bfloat16__ 1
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
#  endif
#else
// NOTE: a plain `icpx` without -fsycl does NOT have a system <sycl/sycl.hpp>
// (__has_include_next is false), so it still gets the host stub below; g++ on
// a host without oneAPI does too.

#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <functional>
#include <type_traits>
#include <string>
#include <vector>
#include <cmath>

// phase 17: this host stub now models the SYCL subset that the xpu-* device
// kernel sources actually use (queue::submit / parallel_for / nd_range /
// handler / range / id / item / nd_item / event / local_accessor / no_init /
// reqd_sub_group_size).  The stub executes everything synchronously on the
// host (CPU) so the same translation units compile AND run for the host test
// targets without a SYCL runtime.  The real oneAPI headers are used instead
// whenever a DPC++ toolchain is active (see the guard at the top of the file).
namespace sycl {

// ---------------------------------------------------------------------------
// small value types
// ---------------------------------------------------------------------------
struct no_init_t {};
inline constexpr no_init_t no_init{};

// phase 22: SYCL 2020 math helpers used unqualified by the modules
// (`using namespace sycl;`).  The real oneAPI headers provide sycl::min/max.
template <typename T> inline T min(const T& a, const T& b) { return (b < a) ? b : a; }
template <typename T> inline T max(const T& a, const T& b) { return (a < b) ? b : a; }

// phase 40: SYCL 2020 math free functions (device-callable on B70; the host
// stub forwards them to <cmath>). Modules use sycl::exp/sqrt/sin/cos/pow/
// tanh/fmax/fmin/log with `using namespace sycl;` on host builds.
// Only defined for the host stub path (the real oneAPI header provides these).
template <typename T> inline auto exp(T x) { return std::exp(x); }
template <typename T> inline auto sqrt(T x) { return std::sqrt(x); }
template <typename T> inline auto sin(T x) { return std::sin(x); }
template <typename T> inline auto cos(T x) { return std::cos(x); }
template <typename T> inline auto tanh(T x) { return std::tanh(x); }
template <typename T> inline auto pow(T x, T y) { return std::pow(x, y); }
template <typename T> inline auto log(T x) { return std::log(x); }
template <typename T> inline T fmax(T a, T b) { return (a > b) ? a : b; }
template <typename T> inline T fmin(T a, T b) { return (a < b) ? a : b; }

// oneAPI DPC++ marks device-callable helpers with this attribute macro.
#ifndef __sycl_inline__
#define __sycl_inline__ inline
#endif
#ifndef SYCL_EXTERNAL
#define SYCL_EXTERNAL
#endif

template <int Dims>
class range {
public:
    range() { for (int i = 0; i < Dims; ++i) v_[i] = 0; }
    explicit range(size_t d0) { v_[0] = d0; for (int i = 1; i < Dims; ++i) v_[i] = 1; }
    range(size_t d0, size_t d1) { static_assert(Dims >= 2 || Dims == 2, "dim"); v_[0] = d0; v_[1] = d1; }
    range(size_t d0, size_t d1, size_t d2) { v_[0] = d0; v_[1] = d1; v_[2] = d2; }
    size_t operator[](int i) const { return (i < Dims) ? v_[i] : size_t(1); }
    size_t get(int i) const { return (i < Dims) ? v_[i] : size_t(1); }
    size_t size() const { size_t n = 1; for (int i = 0; i < Dims; ++i) n *= v_[i]; return n; }
    template <int D = Dims> size_t get_linear_size() const { return size(); }
private:
    size_t v_[Dims > 0 ? Dims : 1] = {};
};

template <int Dims>
class id {
public:
    id() { for (int i = 0; i < Dims; ++i) v_[i] = 0; }
    explicit id(size_t d0) { v_[0] = d0; for (int i = 1; i < Dims; ++i) v_[i] = 0; }
    id(size_t d0, size_t d1) { v_[0] = d0; v_[1] = d1; }
    id(size_t d0, size_t d1, size_t d2) { v_[0] = d0; v_[1] = d1; v_[2] = d2; }
    size_t operator[](int i) const { return (i < Dims) ? v_[i] : size_t(0); }
    size_t get(int i) const { return (i < Dims) ? v_[i] : size_t(0); }
    size_t get_linear_id() const { size_t n = v_[0]; for (int i = 1; i < Dims; ++i) n = n * 1 + v_[i]; return n; }
private:
    size_t v_[Dims > 0 ? Dims : 1] = {};
};

template <int Dims>
class nd_range {
public:
    nd_range(range<Dims> g, range<Dims> l) : g_(g), l_(l) {}
    range<Dims> get_global_range() const { return g_; }
    range<Dims> get_local_range() const { return l_; }
    range<Dims> get_group_range() const {
        // number of groups in dim 0: ceil(global[0] / local[0]) (1-D usage)
        const size_t l = l_[0];
        range<Dims> r((l ? (g_[0] + l - 1) / l : 1));
        return r;
    }
    size_t get_group_count() const { return (Dims >= 1 && l_[0]) ? (g_[0] + l_[0] - 1) / l_[0] : 1; }
private:
    range<Dims> g_;
    range<Dims> l_;
};

// ---------------------------------------------------------------------------
// sub_group / group algorithms (host stub: a work-group is executed serially,
// so a sub-group is modelled as a single-element view; reductions are the
// identity over it).
// ---------------------------------------------------------------------------
class sub_group {
public:
    sub_group() = default;
    explicit sub_group(int32_t id) : lid_(id) {}
    size_t get_local_linear_id() const { return static_cast<size_t>(lid_); }
    size_t get_local_id() const { return static_cast<size_t>(lid_); }
    size_t get_group_id() const { return 0; }
    size_t get_group_linear_id() const { return 0; }
    size_t get_group_linear_range() const { return 1; }
    size_t get_group_range() const { return 1; }
    size_t get_local_range() const { return 1; }
    size_t get_max_local_range() const { return 1; }
private:
    int32_t lid_ = 0;
};

template <typename T>
struct plus { T operator()(const T& a, const T& b) const { return a + b; } };
template <typename T>
struct maximum { T operator()(const T& a, const T& b) const { return a > b ? a : b; } };
template <typename T>
struct minimum { T operator()(const T& a, const T& b) const { return a < b ? a : b; } };
template <typename T>
struct logical_and { T operator()(const T& a, const T& b) const { return a && b; } };
template <typename T>
struct logical_or { T operator()(const T& a, const T& b) const { return a || b; } };

// SYCL 2020 group algorithms. On the serially-executed stub, a sub-group has
// one active item, so the reduction of a value over it is the value itself.
template <typename Group, typename T, typename BinaryOp>
inline T reduce_over_group(Group, T v, BinaryOp) { return v; }
template <typename Group, typename T>
inline T any_of_group(Group, T v) { return v; }
template <typename Group, typename T>
inline T all_of_group(Group, T v) { return v; }
template <typename Group, typename T>
inline T group_broadcast(Group, T v) { return v; }
template <typename Group>
inline void group_barrier(Group) {}
template <typename Group, typename T>
inline void group_barrier(Group, T) {}
template <typename T>
inline void group_barrier(T, T) {}
template <typename Group, typename T>
inline T shift_group_left(Group, T v, size_t = 1) { return v; }

template <int Dims>
class item {
public:
    item() = default;
    item(id<Dims> i, range<Dims> r) : id_(i), r_(r) {}
    size_t operator[](int d) const { return id_[d]; }
    size_t get(int d) const { return id_[d]; }
    size_t get_id(int d) const { return id_[d]; }
    size_t get_linear_id() const { return id_[0]; }
    range<Dims> get_range() const { return r_; }
    size_t get_range(int d) const { return r_[d]; }
    sub_group get_sub_group() const { return sub_group(static_cast<int32_t>(id_[0])); }
private:
    id<Dims> id_;
    range<Dims> r_{};
};

// nd_item: carries global id, local id, group id and group/local ranges.  The
// stub executes a work-group's items sequentially, so the kernel body can
// loop from get_group(0)*get_local_range(0)+get_local_id(0) with stride
// get_group_range(0)*get_local_range(0) (as the device kernels do).
template <int Dims>
class nd_item {
public:
    nd_item() = default;
    nd_item(id<Dims> gid, id<Dims> lid, id<Dims> grp, range<Dims> g, range<Dims> l)
        : gid_(gid), lid_(lid), grp_(grp), g_(g), l_(l) {}
    size_t get_global_id(int d) const { return gid_[d]; }
    size_t get_local_id(int d) const { return lid_[d]; }
    size_t get_group(int d) const { return grp_[d]; }
    size_t get_group_range(int d) const {
        // number of groups along d = ceil(global[d] / local[d])
        const size_t l = l_[d];
        return l ? (g_[d] + l - 1) / l : 1;
    }
    size_t get_local_range(int d) const { return l_[d]; }
    size_t get_global_range(int d) const { return g_[d]; }
    range<Dims> get_local_range() const { return l_; }
    range<Dims> get_global_range() const { return g_; }
    id<Dims> get_global_id() const { return gid_; }
    id<Dims> get_local_id() const { return lid_; }
    id<Dims> get_group() const { return grp_; }
    size_t get_group_linear_id() const { return grp_[0]; }
    size_t get_linear_id() const { return gid_[0]; }
    sub_group get_sub_group() const {
        // stub: sub-group = the single sub-group containing this item (size 1)
        return sub_group(static_cast<int32_t>(lid_[0]));
    }
    // sets a work-group barrier (stub: serial execution -> no-op)
    template <typename T = void>
    void barrier() const {}
    void barrier() const {}
private:
    id<Dims> gid_{}, lid_{}, grp_{};
    range<Dims> g_{}, l_{};
};

// ---------------------------------------------------------------------------
// local_accessor: host memory so the scalar kernel bodies can run on the CPU.
// ---------------------------------------------------------------------------
template <typename T, int Dims>
class local_accessor {
public:
    local_accessor(const range<Dims>& r, no_init_t) : r_(r) {
        data_.resize(r.size());
    }
    local_accessor(const range<Dims>& r) : r_(r) { data_.resize(r.size()); }
    // phase 17: SYCL 2020 form `local_accessor{range, cgh}` (handler& arg)
    template <typename H>
    local_accessor(const range<Dims>& r, H& /*cgh*/) : r_(r) { data_.resize(r.size()); }
    T& operator[](const id<Dims>& i) const { return data_[i[0]]; }
    // `smem[r][d]` for Dims==2 -> proxy; `smem[i]` for Dims==1 -> element.
    struct row_proxy {
        T* row;
        T& operator[](size_t d) const { return row[d]; }
    };
    template <int D = Dims, typename std::enable_if<D == 2, int>::type = 0>
    row_proxy operator[](size_t r) const { return row_proxy{data_.data() + r * r_[1]}; }
    template <int D = Dims, typename std::enable_if<D == 1, int>::type = 0>
    T& operator[](size_t i) const { return data_[i]; }
    T* get_pointer() const { return data_.data(); }
    size_t size() const { return data_.size(); }
    range<Dims> get_range() const { return r_; }
private:
    range<Dims> r_{};
    mutable std::vector<T> data_;
};


template <int N>
struct reqd_sub_group_size {
    static constexpr int value = N;
};

// ---------------------------------------------------------------------------
// event: trivial synchronous-event stand-in (has return types for chaining).
// ---------------------------------------------------------------------------
class event {
public:
    event() = default;
    void wait() {}
    bool operator==(const event&) const { return true; }
};

class handler {
public:
    // phase 27: command-group dependency hint (SYCL 2020). The host stub runs
    // every command group synchronously in submission order, so ordering is
    // already satisfied; the call is accepted and ignored.
    void depends_on(const event&) {}
    void depends_on(const std::vector<event>&) {}
    // 1-D parallel_for over a range with an id<1> item functor.
    template <typename Fn>
    void parallel_for(range<1> r, Fn&& fn) {
        for (size_t i = 0; i < r[0]; ++i) fn(id<1>(i));
    }
    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn) {
        for (size_t i = 0; i < n; ++i) fn(id<1>(i));
    }
    // nd_range parallel_for: one work-group at a time, items sequentially.
    template <typename Fn>
    void parallel_for(nd_range<1> nr, Fn&& fn) {
        const size_t g = nr.get_global_range()[0];
        const size_t l = nr.get_local_range()[0];
        if (l == 0) return;
        const size_t ngroups = (g + l - 1) / l;
        for (size_t grp = 0; grp < ngroups; ++grp) {
            for (size_t tid = 0; tid < l; ++tid) {
                const size_t gid = grp * l + tid;
                if (gid >= g) break;
                fn(nd_item<1>(id<1>(gid), id<1>(tid), id<1>(grp), range<1>(g), range<1>(l)));
            }
        }
    }
    // 2-D / 3-D forms (nd_item<Dims>): treat as flattened id over range.
    template <int Dims, typename Fn>
    void parallel_for(nd_range<Dims> nr, Fn&& fn) {
        const size_t g = nr.get_global_range().size();
        const size_t l = nr.get_local_range().size();
        if (l == 0) return;
        const size_t ngroups = (g + l - 1) / l;
        for (size_t grp = 0; grp < ngroups; ++grp) {
            for (size_t tid = 0; tid < l; ++tid) {
                const size_t gid = grp * l + tid;
                if (gid >= g) break;
                id<Dims> gi, li, gri;
                gi = id<Dims>(gid);
                li = id<Dims>(tid);
                gri = id<Dims>(grp);
                fn(nd_item<Dims>(gi, li, gri, nr.get_global_range(), nr.get_local_range()));
            }
        }
    }
};

// phase 22: minimal device/info stand-ins for the host build. The host
// profile is not a GPU; get_info returns value-initialised values (the
// module's sparse_xmx_available() returns false on is_gpu() before reading
// local_mem_size).
namespace info {
namespace device {
struct local_mem_size {
    using value_type = size_t;
};
struct max_work_group_size {
    using value_type = size_t;
};
struct name {
    using value_type = std::string;
};
}  // namespace device
}  // namespace info

class context {
public:
    context() = default;
};
class device {
public:
    bool is_gpu() const { return false; }
    bool is_cpu() const { return true; }
    bool is_host() const { return true; }
    template <typename T>
    typename T::value_type get_info() const { return typename T::value_type{}; }
};
class queue {
public:
    queue() = default;
    ~queue() = default;
    queue(const queue&) = default;
    queue& operator=(const queue&) = default;
    queue(queue&&) = default;
    queue& operator=(queue&&) = default;

    template <typename Fn>
    event submit(Fn&& fn) {
        handler cgh;
        fn(cgh);
        return event{};
    }
    event memcpy(void* dest, const void* src, size_t nbytes) {
        if (dest && src && nbytes > 0) std::memcpy(dest, src, nbytes);
        return event{};
    }
    event memcpy(void* dest, const void* src, size_t nbytes, event /*dep*/) {
        return memcpy(dest, src, nbytes);
    }
    event memset(void* dest, int value, size_t nbytes) {
        if (dest && nbytes > 0) std::memset(dest, value, nbytes);
        return event{};
    }
    event fill(void* dest, const void* src, size_t nbytes) {
        return memcpy(dest, src, nbytes);
    }
    event fill(void* dest, void* src, size_t nbytes) {
        return memcpy(dest, src, nbytes);
    }
    // phase 22: SYCL 2020 queue::fill(T*, const T&, size_t) (sycl::fill)
    template <typename T>
    event fill(T* dest, const T& value, size_t count) {
        for (size_t i = 0; i < count; ++i) dest[i] = value;
        return event{};
    }
    void wait() {}
    void wait_and_throw() {}
    bool is_host() const { return true; }
    bool is_in_order() const { return true; }
    device get_device() const { return device{}; }
    context get_context() const { return context{}; }

    // parallel_for directly on the queue (SYCL 2020 shorthand).
    template <typename Fn>
    event parallel_for(range<1> r, Fn&& fn) {
        handler cgh;
        cgh.parallel_for(r, std::forward<Fn>(fn));
        return event{};
    }
    template <typename Fn>
    event parallel_for(size_t n, Fn&& fn) {
        handler cgh;
        cgh.parallel_for(n, std::forward<Fn>(fn));
        return event{};
    }
    template <typename Fn>
    event parallel_for(nd_range<1> nr, Fn&& fn) {
        handler cgh;
        cgh.parallel_for(nr, std::forward<Fn>(fn));
        return event{};
    }
    template <int Dims, typename Fn>
    event parallel_for(nd_range<Dims> nr, Fn&& fn) {
        handler cgh;
        cgh.parallel_for(nr, std::forward<Fn>(fn));
        return event{};
    }
    template <int Dims, typename Fn>
    event parallel_for(range<Dims> r, Fn&& fn) {
        handler cgh;
        cgh.parallel_for(r, std::forward<Fn>(fn));
        return event{};
    }
};

inline void* malloc_device(size_t nbytes, const queue& /*q*/) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void* malloc_host(size_t nbytes, const queue& /*q*/) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void* malloc_shared(size_t nbytes, const queue& /*q*/) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void free(void* ptr, const queue& /*q*/) {
    std::free(ptr);
}

// phase 40: SYCL 2020 typed USM allocators (malloc_device<T>(count, q) ...).
// The real oneAPI headers provide these templates; the host stub forwards to
// the untyped allocators declared above.
template <typename T>
inline T* malloc_device(size_t n, const queue& q) {
    return static_cast<T*>(malloc_device(n * sizeof(T), q));
}
template <typename T>
inline T* malloc_host(size_t n, const queue& q) {
    return static_cast<T*>(malloc_host(n * sizeof(T), q));
}
template <typename T>
inline T* malloc_shared(size_t n, const queue& q) {
    return static_cast<T*>(malloc_shared(n * sizeof(T), q));
}

// phase 22: USM pointer queries (used by xpu-vae-perf-opt's device-pointer
// validation). The host stub has no USM allocator: every pointer is 'host'
// (never device/shared), so the module's fast paths correctly fall back.
namespace usm {
enum class alloc { host = 0, device = 1, shared = 2, unknown = 3 };
}  // namespace usm
inline usm::alloc get_pointer_type(const void* ptr, const context&) {
    return ptr ? usm::alloc::host : usm::alloc::unknown;
}
inline void* malloc_device(size_t nbytes, const device&, const context&) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void* malloc_host(size_t nbytes, const context&) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void* malloc_shared(size_t nbytes, const device&, const context&) {
    return nbytes == 0 ? nullptr : std::malloc(nbytes);
}
inline void free(void* ptr, const context&) {
    std::free(ptr);
}

}  // namespace sycl

// Host-only fallback bfloat16 storage type (same convention as common/sycl.hpp
// / the module bf16 headers) — see the original phase-16 comment below.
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

#endif  // oneAPI DPC++ toolchain (phase 17 guard)
