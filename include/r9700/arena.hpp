#pragma once
#include "r9700/types.hpp"

namespace r9700 {

class StaticArena {
public:
    StaticArena() = default;
    ~StaticArena();
    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;
    StaticArena(StaticArena&& other) noexcept;
    StaticArena& operator=(StaticArena&& other) noexcept;

    bool init(size_t capacity_bytes);
    void release();

    void* alloc(size_t bytes, size_t alignment = 256);
    size_t mark() const;
    void reset(size_t saved_mark = 0);
    size_t used() const;
    size_t capacity() const;

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

class GraphRunner {
public:
    GraphRunner() = default;
    ~GraphRunner();
    GraphRunner(const GraphRunner&) = delete;
    GraphRunner& operator=(const GraphRunner&) = delete;
    GraphRunner(GraphRunner&& other) noexcept;
    GraphRunner& operator=(GraphRunner&& other) noexcept;

    bool begin_capture(hipStream_t stream);
    bool end_capture_and_instantiate(hipStream_t stream);
    bool launch(hipStream_t stream) const;
    bool valid() const;
    void reset();

private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
};

} // namespace r9700
