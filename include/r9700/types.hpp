#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace r9700 {

enum class DType : uint8_t {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    I8 = 3,
    FP8_E4M3 = 4,
    U8 = 5,
    I32 = 6,
    F64 = 7,
};

inline size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::F64: return 8;
        case DType::F32: case DType::I32: return 4;
        case DType::BF16: case DType::F16: return 2;
        case DType::I8: case DType::FP8_E4M3: case DType::U8: return 1;
    }
    return 0;
}

struct TensorView {
    void* data = nullptr;
    int64_t shape[4] = {0, 0, 0, 0};
    int64_t stride[4] = {0, 0, 0, 0};
    int32_t ndim = 0;
    DType dtype = DType::BF16;

    int64_t numel() const {
        if (ndim <= 0 || ndim > 4) {
            return 0;
        }
        int64_t n = 1;
        for (int32_t i = 0; i < ndim; ++i) {
            const int64_t d = shape[i];
            if (d <= 0) {
                return 0;
            }
            if (n > INT64_MAX / d) {
                return 0;
            }
            n *= d;
        }
        return n;
    }
    size_t nbytes() const {
        const int64_t n = numel();
        if (n <= 0) {
            return 0;
        }
        const size_t un = static_cast<size_t>(n);
        const size_t eb = dtype_bytes(dtype);
        if (eb == 0 || un > SIZE_MAX / eb) {
            return 0;
        }
        return un * eb;
    }
};

// Segmented modulation descriptor covering rows [start, stop) mapped to mod_table[mod_row].
struct ModSegment {
    int32_t start;
    int32_t stop;
    int32_t mod_row;
};

// INT8 linear weight view (supports standard row-major and pre-packed B-tiled layout).
struct QuantWeightView {
    const int8_t* qdata = nullptr;        // [N, K] row-major or pre-tiled layout
    const float*  scale = nullptr;        // [N] per-output-channel scale
    const __hip_bfloat16* bias = nullptr; // [N] optional bias (may be nullptr)
    int32_t N = 0;
    int32_t K = 0;
    int16_t convrot_group = 0;            // 0 = no rotation, 64 or 256
    bool    weight_tiled = false;
};

} // namespace r9700
