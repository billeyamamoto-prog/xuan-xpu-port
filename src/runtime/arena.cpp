#include "r9700/arena.hpp"

namespace r9700 {

StaticArena::~StaticArena() {
    release();
}

StaticArena::StaticArena(StaticArena&& other) noexcept
    : base_(other.base_), capacity_(other.capacity_), offset_(other.offset_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

StaticArena& StaticArena::operator=(StaticArena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

bool StaticArena::init(size_t capacity_bytes) {
    release();
    if (capacity_bytes == 0) {
        return true;
    }
    void* ptr = nullptr;
    if (hipMalloc(&ptr, capacity_bytes) != hipSuccess) {
        return false;
    }
    base_ = static_cast<uint8_t*>(ptr);
    capacity_ = capacity_bytes;
    offset_ = 0;
    return true;
}

void StaticArena::release() {
    if (base_ != nullptr) {
        (void)hipFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

void* StaticArena::alloc(size_t bytes, size_t alignment) {
    if (base_ == nullptr) {
        return nullptr;
    }
    if (alignment == 0) {
        alignment = 1;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_);
    if (offset_ > UINTPTR_MAX - base_addr) {
        return nullptr;
    }
    const uintptr_t cur_addr = base_addr + static_cast<uintptr_t>(offset_);
    const uintptr_t rem = cur_addr % static_cast<uintptr_t>(alignment);
    size_t pad = 0;
    if (rem != 0) {
        pad = alignment - static_cast<size_t>(rem);
        if (offset_ > SIZE_MAX - pad) {
            return nullptr;
        }
    }
    const size_t aligned = offset_ + pad;
    if (aligned > capacity_ || bytes > capacity_ - aligned) {
        return nullptr;
    }
    void* out = base_ + aligned;
    offset_ = aligned + bytes;
    return out;
}

size_t StaticArena::mark() const {
    return offset_;
}

void StaticArena::reset(size_t saved_mark) {
    if (saved_mark <= capacity_) {
        offset_ = saved_mark;
    }
}

size_t StaticArena::used() const {
    return offset_;
}

size_t StaticArena::capacity() const {
    return capacity_;
}

GraphRunner::~GraphRunner() {
    reset();
}

GraphRunner::GraphRunner(GraphRunner&& other) noexcept
    : graph_(other.graph_), exec_(other.exec_) {
    other.graph_ = nullptr;
    other.exec_ = nullptr;
}

GraphRunner& GraphRunner::operator=(GraphRunner&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = other.graph_;
        exec_ = other.exec_;
        other.graph_ = nullptr;
        other.exec_ = nullptr;
    }
    return *this;
}

bool GraphRunner::begin_capture(hipStream_t stream) {
    reset();
    return hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess;
}

bool GraphRunner::end_capture_and_instantiate(hipStream_t stream) {
    if (hipStreamEndCapture(stream, &graph_) != hipSuccess || graph_ == nullptr) {
        graph_ = nullptr;
        return false;
    }
    if (hipGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0) != hipSuccess || exec_ == nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
        exec_ = nullptr;
        return false;
    }
    return true;
}

bool GraphRunner::launch(hipStream_t stream) const {
    if (exec_ == nullptr) return false;
    return hipGraphLaunch(exec_, stream) == hipSuccess;
}

bool GraphRunner::valid() const {
    return exec_ != nullptr;
}

void GraphRunner::reset() {
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

} // namespace r9700
