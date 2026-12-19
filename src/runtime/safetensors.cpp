#include "r9700/safetensors.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace r9700 {

namespace {

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
            ++pos;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (pos < len && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return pos < len ? s[pos] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char esc = s[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > len) return false;
                        unsigned int cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            pos + 6 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                            unsigned int low = 0;
                            bool ok_low = true;
                            for (int i = 0; i < 4; ++i) {
                                char h = s[pos + 2 + i];
                                low <<= 4;
                                if (h >= '0' && h <= '9') low |= static_cast<unsigned int>(h - '0');
                                else if (h >= 'a' && h <= 'f') low |= static_cast<unsigned int>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') low |= static_cast<unsigned int>(h - 'A' + 10);
                                else { ok_low = false; break; }
                            }
                            if (ok_low && low >= 0xDC00u && low <= 0xDFFFu) {
                                pos += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else if (cp < 0x10000u) {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static constexpr int kMaxJsonDepth = 64;

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos >= len || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
        uint64_t val = 0;
        while (pos < len && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            const uint64_t digit = static_cast<uint64_t>(s[pos] - '0');
            if (val > (UINT64_MAX - digit) / 10ULL) {
                return false;
            }
            val = val * 10ULL + digit;
            ++pos;
        }
        out = val;
        return true;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        bool neg = false;
        if (pos < len && s[pos] == '-') {
            neg = true;
            ++pos;
        }
        uint64_t u = 0;
        if (!parse_uint64(u)) return false;
        if (neg) {
            constexpr uint64_t kAbsInt64Min = static_cast<uint64_t>(INT64_MAX) + 1ULL;
            if (u > kAbsInt64Min) return false;
            out = (u == kAbsInt64Min) ? INT64_MIN : -static_cast<int64_t>(u);
        } else {
            if (u > static_cast<uint64_t>(INT64_MAX)) return false;
            out = static_cast<int64_t>(u);
        }
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > kMaxJsonDepth) return false;
        char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        // primitive token
        skip_ws();
        size_t start = pos;
        while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
            ++pos;
        }
        return pos > start;
    }
};

bool map_dtype(const std::string& s, DType& out) {
    if (s == "F64") { out = DType::F64; return true; }
    if (s == "F32") { out = DType::F32; return true; }
    if (s == "BF16") { out = DType::BF16; return true; }
    if (s == "F16") { out = DType::F16; return true; }
    if (s == "I8") { out = DType::I8; return true; }
    if (s == "F8_E4M3" || s == "FP8_E4M3") { out = DType::FP8_E4M3; return true; }
    if (s == "U8") { out = DType::U8; return true; }
    if (s == "I32") { out = DType::I32; return true; }
    return false;
}

} // namespace

SafetensorsMmap::~SafetensorsMmap() {
    close();
}

void SafetensorsMmap::close() {
    if (map_base_ != nullptr && map_size_ > 0) {
        ::munmap(const_cast<uint8_t*>(map_base_), map_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    fd_ = -1;
    map_base_ = nullptr;
    map_size_ = 0;
    data_base_offset_ = 0;
    entries_.clear();
    ordered_keys_.clear();
    metadata_.clear();
}

bool SafetensorsMmap::open(const std::string& path, std::string* err) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "Failed to open safetensors file: " + path;
        return false;
    }

    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
        if (err) *err = "Invalid safetensors file size: " + path;
        close();
        return false;
    }

    map_size_ = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        if (err) *err = "mmap failed for: " + path;
        close();
        return false;
    }
    map_base_ = static_cast<const uint8_t*>(mapped);

    uint64_t header_len = 0;
    std::memcpy(&header_len, map_base_, sizeof(uint64_t));
    if (header_len > map_size_ - 8) {
        if (err) *err = "Corrupt safetensors header length in: " + path;
        close();
        return false;
    }
    data_base_offset_ = 8 + header_len;

    JsonParser jp{reinterpret_cast<const char*>(map_base_ + 8), static_cast<size_t>(header_len), 0};
    if (!jp.consume('{')) {
        if (err) *err = "Expected JSON object at root of safetensors header";
        close();
        return false;
    }

    if (!jp.consume('}')) {
        while (true) {
            std::string top_key;
            if (!jp.parse_string(top_key) || !jp.consume(':')) {
                if (err) *err = "Malformed top-level key in safetensors header";
                close();
                return false;
            }

            if (top_key == "__metadata__") {
                if (jp.peek() == 'n') {
                    if (!jp.skip_value()) {
                        if (err) *err = "Invalid null __metadata__";
                        close();
                        return false;
                    }
                } else {
                    if (!jp.consume('{')) {
                        if (err) *err = "Expected object for __metadata__";
                        close();
                        return false;
                    }
                    if (!jp.consume('}')) {
                        while (true) {
                            std::string mk, mv;
                            if (!jp.parse_string(mk) || !jp.consume(':')) {
                                if (err) *err = "Malformed __metadata__ entry";
                                close();
                                return false;
                            }
                            if (jp.peek() == '"') {
                                if (!jp.parse_string(mv)) {
                                    if (err) *err = "Malformed __metadata__ string value";
                                    close();
                                    return false;
                                }
                                metadata_[mk] = std::move(mv);
                            } else {
                                if (!jp.skip_value()) {
                                    if (err) *err = "Malformed __metadata__ non-string value";
                                    close();
                                    return false;
                                }
                            }
                            if (jp.consume('}')) break;
                            if (!jp.consume(',')) {
                                if (err) *err = "Expected ',' or '}' in __metadata__";
                                close();
                                return false;
                            }
                        }
                    }
                }
            } else {
                if (!jp.consume('{')) {
                    if (err) *err = "Expected tensor descriptor object for key: " + top_key;
                    close();
                    return false;
                }
                SafetensorEntry entry{};
                bool has_dtype = false, has_shape = false, has_offsets = false;
                if (!jp.consume('}')) {
                    while (true) {
                        std::string fk;
                        if (!jp.parse_string(fk) || !jp.consume(':')) {
                            if (err) *err = "Malformed tensor field for key: " + top_key;
                            close();
                            return false;
                        }
                        if (fk == "dtype") {
                            std::string dt_str;
                            if (!jp.parse_string(dt_str) || !map_dtype(dt_str, entry.dtype)) {
                                if (err) *err = "Unsupported or invalid dtype '" + dt_str + "' for key: " + top_key;
                                close();
                                return false;
                            }
                            has_dtype = true;
                        } else if (fk == "shape") {
                            if (!jp.consume('[')) {
                                if (err) *err = "Expected shape array for key: " + top_key;
                                close();
                                return false;
                            }
                            if (!jp.consume(']')) {
                                while (true) {
                                    int64_t dim = 0;
                                    if (jp.peek() == '-' || !jp.parse_int64(dim) || dim < 0) {
                                        if (err) *err = "Invalid shape dim for key: " + top_key;
                                        close();
                                        return false;
                                    }
                                    entry.shape.push_back(dim);
                                    if (jp.consume(']')) break;
                                    if (!jp.consume(',')) {
                                        if (err) *err = "Expected ',' or ']' in shape for key: " + top_key;
                                        close();
                                        return false;
                                    }
                                }
                            }
                            has_shape = true;
                        } else if (fk == "data_offsets") {
                            if (!jp.consume('[') ||
                                !jp.parse_uint64(entry.data_offset_begin) ||
                                !jp.consume(',') ||
                                !jp.parse_uint64(entry.data_offset_end) ||
                                !jp.consume(']')) {
                                if (err) *err = "Invalid data_offsets for key: " + top_key;
                                close();
                                return false;
                            }
                            has_offsets = true;
                        } else {
                            if (!jp.skip_value()) {
                                if (err) *err = "Failed skipping extra field in key: " + top_key;
                                close();
                                return false;
                            }
                        }
                        if (jp.consume('}')) break;
                        if (!jp.consume(',')) {
                            if (err) *err = "Expected ',' or '}' in tensor entry: " + top_key;
                            close();
                            return false;
                        }
                    }
                }
                const uint64_t max_data_bytes = static_cast<uint64_t>(map_size_) - data_base_offset_;
                if (!has_dtype || !has_shape || !has_offsets ||
                    entry.data_offset_begin > entry.data_offset_end ||
                    entry.data_offset_end > max_data_bytes) {
                    if (err) *err = "Incomplete or out-of-bounds tensor entry: " + top_key;
                    close();
                    return false;
                }
                const uint64_t elem_bytes = static_cast<uint64_t>(dtype_bytes(entry.dtype));
                uint64_t numel = 1;
                bool shape_overflow = (elem_bytes == 0);
                for (int64_t d : entry.shape) {
                    if (d < 0) {
                        shape_overflow = true;
                        break;
                    }
                    if (d == 0) {
                        numel = 0;
                    } else if (numel > 0) {
                        const uint64_t ud = static_cast<uint64_t>(d);
                        if (numel > UINT64_MAX / ud) {
                            shape_overflow = true;
                            break;
                        }
                        numel *= ud;
                    }
                }
                if (!shape_overflow && elem_bytes > 0 && numel > UINT64_MAX / elem_bytes) {
                    shape_overflow = true;
                }
                const uint64_t actual_nbytes = entry.data_offset_end - entry.data_offset_begin;
                if (shape_overflow ||
                    actual_nbytes > static_cast<uint64_t>(SIZE_MAX) ||
                    (numel * elem_bytes) != actual_nbytes) {
                    if (err) *err = "Shape/byte-size mismatch in tensor entry: " + top_key;
                    close();
                    return false;
                }
                entry.host_ptr = map_base_ + data_base_offset_ + entry.data_offset_begin;
                ordered_keys_.push_back(top_key);
                entries_.emplace(std::move(top_key), std::move(entry));
            }

            if (jp.consume('}')) break;
            if (!jp.consume(',')) {
                if (err) *err = "Expected ',' or '}' at root of safetensors header";
                close();
                return false;
            }
        }
    }
    return true;
}

bool SafetensorsMmap::has(const std::string& key) const {
    return entries_.find(key) != entries_.end();
}

const SafetensorEntry& SafetensorsMmap::at(const std::string& key) const {
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        throw std::out_of_range("Safetensors key not found: " + key);
    }
    return it->second;
}

std::vector<std::string> SafetensorsMmap::keys() const {
    return ordered_keys_;
}

const std::unordered_map<std::string, std::string>& SafetensorsMmap::metadata() const {
    return metadata_;
}

std::string SafetensorsMmap::read_utf8_tensor(const std::string& key) const {
    const auto& e = at(key);
    return std::string(reinterpret_cast<const char*>(e.host_ptr), e.nbytes());
}

} // namespace r9700
