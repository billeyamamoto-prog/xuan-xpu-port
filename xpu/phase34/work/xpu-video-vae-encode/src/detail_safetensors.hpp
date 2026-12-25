// detail_safetensors.hpp — minimal mmap'd safetensors reader (host side only).
// Original code for the xuan-XPU port; reader semantics follow the safetensors
// file format (https://huggingface.co/docs/safetensors) as also used by xuan.
#pragma once

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <bit>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_vae {

enum class DType { F32, F16, BF16, F64, I64, I32, I8, U8, BOOL, UNKNOWN };

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F64: return "F64";
        case DType::I64: return "I64";
        case DType::I32: return "I32";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::BOOL: return "BOOL";
        default: return "UNKNOWN";
    }
}

inline size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::F32: case DType::I32: return 4;
        case DType::F16: case DType::BF16: case DType::I8: case DType::U8: case DType::BOOL: return 2;
        case DType::F64: case DType::I64: return 8;
        default: return 0;
    }
}

inline float bitcast_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline float read_f32(const void* base, DType dt, size_t idx) {
    switch (dt) {
        case DType::F32: return static_cast<const float*>(base)[idx];
        case DType::F64: return static_cast<float>(static_cast<const double*>(base)[idx]);
        case DType::F16: {
            const uint16_t h = static_cast<const uint16_t*>(base)[idx];
            const uint32_t sign = uint32_t(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03ffu;
            if (exp == 0) {
                if (mant == 0) return bitcast_f32(sign);
                for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
                return bitcast_f32(sign | ((exp + 112u) << 23) | ((mant & 0x03ffu) << 13));
            }
            return bitcast_f32(sign | ((exp + 112u) << 23) | (mant << 13));
        }
        case DType::BF16:
            return bitcast_f32(uint32_t(static_cast<const uint16_t*>(base)[idx]) << 16);
        default: return 0.0f;
    }
}

struct StTensor {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;  // pointer into the mmap region
    size_t nbytes = 0;
};

class SafetensorsMmap {
public:
    SafetensorsMmap() = default;
    ~SafetensorsMmap() { close(); }
    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail(err, "open failed: " + path + " (" + std::strerror(errno) + ")");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 10) {
            ::close(fd);
            return fail(err, "fstat failed or file too small: " + path);
        }
        void* map = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) return fail(err, "mmap failed: " + path);
        region_ = static_cast<uint8_t*>(map);
        region_bytes_ = static_cast<size_t>(st.st_size);

        // safetensors: u64 LE header length, JSON header, then data.
        uint64_t hlen = 0;
        std::memcpy(&hlen, region_, 8);
        if (hlen == 0 || 8 + hlen > region_bytes_) return fail(err, "bad safetensors header length");
        const std::string json(reinterpret_cast<const char*>(region_ + 8), static_cast<size_t>(hlen));
        data_base_ = region_ + 8 + hlen;
        if (!parse_header(json)) return fail(err, "failed to parse safetensors header JSON");
        return true;
    }

    void close() {
        if (region_) ::munmap(region_, region_bytes_);
        region_ = nullptr;
        region_bytes_ = 0;
        data_base_ = nullptr;
        tensors_.clear();
        order_.clear();
        metadata_.clear();
    }

    bool has(const std::string& key) const { return tensors_.count(key) != 0; }
    const StTensor& at(const std::string& key) const { return tensors_.at(key); }
    const std::vector<std::string>& keys() const { return order_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return metadata_; }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }

    static size_t find_ws(const std::string& s, size_t i) {
    // value-parameter helper: returns the first non-space index >= i
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    // Reads a JSON string starting at s[i] (must be '"'). Returns content; i moves past it.
    static bool parse_string(const std::string& s, size_t& i, std::string& out) {
        i = find_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;  // keep escaped char verbatim
            out.push_back(s[i]);
            ++i;
        }
        if (i >= s.size()) return false;
        ++i;  // consume the closing quote so callers land after the string
        return true;
    }
    static DType dtype_from(const std::string& s) {
        if (s == "F32") return DType::F32;
        if (s == "F16") return DType::F16;
        if (s == "BF16") return DType::BF16;
        if (s == "F64") return DType::F64;
        if (s == "I64") return DType::I64;
        if (s == "I32") return DType::I32;
        if (s == "I8") return DType::I8;
        if (s == "U8") return DType::U8;
        if (s == "BOOL") return DType::BOOL;
        return DType::UNKNOWN;
    }

    bool parse_header(const std::string& s) {
        size_t i = find_ws(s, 0);
        if (i >= s.size() || s[i] != '{') return false;
        ++i;
        while (true) {
            i = find_ws(s, i);
            if (i < s.size() && s[i] == '}') return true;
            std::string key;
            if (!parse_string(s, i, key)) return false;
            { size_t j = i; i = find_ws(s, j); }
            if (i >= s.size() || s[i] != ':') return false;
            i = find_ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                if (!parse_object(s, i, key)) return false;
            } else {
                // non-object value (metadata strings): skip to next comma at depth 0
                int depth = 0;
                while (i < s.size() && (depth > 0 || (s[i] != ',' && s[i] != '}'))) {
                    if (s[i] == '{' || s[i] == '[') ++depth;
                    else if (s[i] == '}' || s[i] == ']') --depth;
                    ++i;
                }
            }
            i = find_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            else if (i < s.size() && s[i] == '}') return true;
        }
    }

    bool parse_object(const std::string& s, size_t& i, const std::string& key) {
        ++i;  // consume '{'
        if (key == "__metadata__") {
            while (true) {
                i = find_ws(s, i);
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                std::string mk, mv;
                if (!parse_string(s, i, mk)) return false;
                { size_t j = i; i = find_ws(s, j); }
                if (i >= s.size() || s[i] != ':') return false;
                { size_t j = i + 1; i = find_ws(s, j); }
                { size_t j = i; if (!parse_string(s, j, mv)) return false; i = j; }
                metadata_.emplace_back(mk, mv);
                { size_t j = i; i = find_ws(s, j); }
                if (i < s.size() && s[i] != ',' && s[i] != '}') return false;
                if (i < s.size() && s[i] == ',') ++i;
            }
        }
        StTensor t;
        uint64_t off0 = 0, off1 = 0;
        while (true) {
            i = find_ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; break; }
            std::string fk, fv;
            if (!parse_string(s, i, fk)) return false;
            { size_t j = i; i = find_ws(s, j); }
            if (i >= s.size() || s[i] != ':') return false;
            i = find_ws(s, i + 1);
            if (fk == "dtype") {
                if (!parse_string(s, i, fv)) return false;
                t.dtype = dtype_from(fv);
            } else if (fk == "shape") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                while (true) {
                    i = find_ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    t.shape.push_back(std::strtol(s.c_str() + i, nullptr, 10));
                    while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                    if (i < s.size() && s[i] == ',') ++i;
                }
            } else if (fk == "data_offsets") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                char* e0 = nullptr;
                off0 = std::strtoull(s.c_str() + i, &e0, 10);
                while (i < s.size() && s[i] != ',') ++i;
                ++i;
                char* e1 = nullptr;
                off1 = std::strtoull(s.c_str() + i, &e1, 10);
                while (i < s.size() && s[i] != ']') ++i;
                ++i;
            } else {
                // unknown field: skip value
                while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
            }
            i = find_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        size_t elems = 1;
        for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
        t.nbytes = elems * dtype_bytes(t.dtype);
        if (off1 < off0 || 8 + (off1 - off0) < off1 - off0) return false;
        t.data = data_base_ + off0;
        if (off1 - off0 != t.nbytes) return false;
        order_.push_back(key);
        tensors_[key] = t;
        return true;
    }

    uint8_t* region_ = nullptr;
    size_t region_bytes_ = 0;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::vector<std::pair<std::string, std::string>> metadata_;
    std::map<std::string, StTensor> tensors_;
};

}  // namespace xpu_vae
