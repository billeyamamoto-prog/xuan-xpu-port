#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>

namespace r9700 {

// Reusable RAII pinned host staging buffer (default 32 MiB) to avoid ROCm/KFD
// retaining ~38 MiB of internal staging/PTE memory when hipMemcpyAsync is
// invoked directly on unpinned mmap / pageable host buffers.
// Note: h2d() and d2h() synchronize `stream` per chunk and must not be called
// while `stream` is capturing a HIP Graph.
class PinnedStagingBuffer {
public:
    static constexpr size_t kDefaultChunkBytes = 32ULL << 20; // 32 MiB

    PinnedStagingBuffer() = default;
    ~PinnedStagingBuffer() { release(); }

    PinnedStagingBuffer(const PinnedStagingBuffer&) = delete;
    PinnedStagingBuffer& operator=(const PinnedStagingBuffer&) = delete;

    bool init(size_t chunk_bytes = kDefaultChunkBytes) {
        if (ptr_ && cap_ >= chunk_bytes) {
            return true;
        }
        release();
        const size_t alloc_bytes = std::max<size_t>(chunk_bytes, 4096ULL);
        if (hipHostMalloc(&ptr_, alloc_bytes, hipHostMallocDefault) != hipSuccess || !ptr_) {
            ptr_ = nullptr;
            cap_ = 0;
            return false;
        }
        cap_ = alloc_bytes;
        return true;
    }

    void release() {
        if (ptr_) {
            (void)hipHostFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    bool h2d(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
        if (nbytes == 0) {
            return true;
        }
        if (!dst_dev || !src_host) {
            return false;
        }
        if (!ptr_ && !init(std::min<size_t>(kDefaultChunkBytes, std::max<size_t>(nbytes, 64ULL << 10)))) {
            return false;
        }
        const auto* s = static_cast<const uint8_t*>(src_host);
        auto* d = static_cast<uint8_t*>(dst_dev);
        for (size_t off = 0; off < nbytes; off += cap_) {
            const size_t chunk = std::min(cap_, nbytes - off);
            std::memcpy(ptr_, s + off, chunk);
            if (hipMemcpyAsync(d + off, ptr_, chunk, hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
        }
        return true;
    }

    bool d2h(void* dst_host, const void* src_dev, size_t nbytes, hipStream_t stream) {
        if (nbytes == 0) {
            return true;
        }
        if (!dst_host || !src_dev) {
            return false;
        }
        if (!ptr_ && !init(std::min<size_t>(kDefaultChunkBytes, std::max<size_t>(nbytes, 64ULL << 10)))) {
            return false;
        }
        auto* d = static_cast<uint8_t*>(dst_host);
        const auto* s = static_cast<const uint8_t*>(src_dev);
        for (size_t off = 0; off < nbytes; off += cap_) {
            const size_t chunk = std::min(cap_, nbytes - off);
            if (hipMemcpyAsync(ptr_, s + off, chunk, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                return false;
            }
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            std::memcpy(d + off, ptr_, chunk);
        }
        return true;
    }

    void* data() const { return ptr_; }
    size_t capacity() const { return cap_; }

private:
    void* ptr_ = nullptr;
    size_t cap_ = 0;
};

inline bool pinned_h2d_once(void* dst_dev, const void* src_host, size_t nbytes, hipStream_t stream) {
    PinnedStagingBuffer stage;
    return stage.h2d(dst_dev, src_host, nbytes, stream);
}

inline bool pinned_d2h_once(void* dst_host, const void* src_dev, size_t nbytes, hipStream_t stream) {
    PinnedStagingBuffer stage;
    return stage.d2h(dst_host, src_dev, nbytes, stream);
}

} // namespace r9700
