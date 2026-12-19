#pragma once
#include "r9700/types.hpp"
#include <string>
#include <unordered_map>
#include <vector>

namespace r9700 {

struct SafetensorEntry {
    DType dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset_begin;
    uint64_t data_offset_end;
    const void* host_ptr;
    size_t nbytes() const { return static_cast<size_t>(data_offset_end - data_offset_begin); }
};

class SafetensorsMmap {
public:
    SafetensorsMmap() = default;
    ~SafetensorsMmap();
    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    bool has(const std::string& key) const;
    const SafetensorEntry& at(const std::string& key) const;
    std::vector<std::string> keys() const;
    const std::unordered_map<std::string, std::string>& metadata() const;
    std::string read_utf8_tensor(const std::string& key) const; // Read U8 metadata tensor (e.g. comfy_quant JSON)

private:
    int fd_ = -1;
    const uint8_t* map_base_ = nullptr;
    size_t map_size_ = 0;
    uint64_t data_base_offset_ = 0;
    std::unordered_map<std::string, SafetensorEntry> entries_;
    std::vector<std::string> ordered_keys_;
    std::unordered_map<std::string, std::string> metadata_;
};

} // namespace r9700
