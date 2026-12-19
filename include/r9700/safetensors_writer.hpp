#pragma once

#include "r9700/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace r9700 {

// Model-agnostic minimal .safetensors writer.
// Header format: 8-byte little-endian uint64 header_len + compact UTF-8 JSON header
// (8-byte padded with spaces ' ') + tightly packed tensor payloads (8-byte aligned).
class SafetensorsWriter {
public:
    SafetensorsWriter() = default;

    void clear();

    // Set or overwrite a __metadata__ string entry (preserves insertion order).
    void add_metadata(const std::string& key, const std::string& value);

    // Register a tensor view whose host buffer remains valid until write_to_file(),
    // or pass copy_data=true to snapshot bytes internally.
    bool add_tensor(
        const std::string& name,
        DType dtype,
        const std::vector<int64_t>& shape,
        const void* data,
        size_t nbytes,
        bool copy_data = false,
        std::string* err = nullptr);

    // Convenience overload computing nbytes from shape and dtype.
    bool add_tensor(
        const std::string& name,
        DType dtype,
        const std::vector<int64_t>& shape,
        const void* data,
        bool copy_data = false,
        std::string* err = nullptr);

    // Write complete .safetensors file atomically/cleanly to disk.
    bool write_to_file(const std::string& path, std::string* err = nullptr) const;

    size_t num_tensors() const { return tensors_.size(); }

    static const char* dtype_to_string(DType dt);

private:
    struct PendingTensor {
        std::string name;
        DType dtype = DType::F32;
        std::vector<int64_t> shape;
        const void* external_ptr = nullptr;
        std::vector<uint8_t> owned_bytes;
        size_t nbytes = 0;
        size_t pad_after = 0;
        uint64_t offset_begin = 0;
        uint64_t offset_end = 0;
    };

    std::vector<std::pair<std::string, std::string>> metadata_;
    std::vector<PendingTensor> tensors_;
};

} // namespace r9700
