#include "r9700/safetensors_writer.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace r9700 {

namespace {

void append_escaped_json_string(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t remaining = len;
    while (remaining > 0) {
        ssize_t written = ::write(fd, p, remaining);
        if (written < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (written == 0) return false;
        p += static_cast<size_t>(written);
        remaining -= static_cast<size_t>(written);
    }
    return true;
}

bool compute_shape_nbytes(DType dtype, const std::vector<int64_t>& shape, size_t& out_bytes, std::string* err) {
    const size_t elem_sz = dtype_bytes(dtype);
    if (elem_sz == 0 || SafetensorsWriter::dtype_to_string(dtype) == nullptr) {
        if (err) *err = "Unsupported DType in SafetensorsWriter";
        return false;
    }
    uint64_t numel = 1;
    for (int64_t d : shape) {
        if (d < 0) {
            if (err) *err = "Negative tensor dimension in SafetensorsWriter";
            return false;
        }
        if (d == 0) {
            numel = 0;
            break;
        }
        const uint64_t ud = static_cast<uint64_t>(d);
        if (numel > std::numeric_limits<uint64_t>::max() / ud) {
            if (err) *err = "Tensor shape overflow in SafetensorsWriter";
            return false;
        }
        numel *= ud;
    }
    if (numel > std::numeric_limits<size_t>::max() / elem_sz) {
        if (err) *err = "Tensor byte size overflow in SafetensorsWriter";
        return false;
    }
    out_bytes = static_cast<size_t>(numel) * elem_sz;
    return true;
}

} // namespace

const char* SafetensorsWriter::dtype_to_string(DType dt) {
    switch (dt) {
        case DType::F32:      return "F32";
        case DType::BF16:     return "BF16";
        case DType::F16:      return "F16";
        case DType::I8:       return "I8";
        case DType::FP8_E4M3: return "F8_E4M3";
        case DType::U8:       return "U8";
        case DType::I32:      return "I32";
        case DType::F64:      return "F64";
    }
    return nullptr;
}

void SafetensorsWriter::clear() {
    metadata_.clear();
    tensors_.clear();
}

void SafetensorsWriter::add_metadata(const std::string& key, const std::string& value) {
    for (auto& kv : metadata_) {
        if (kv.first == key) {
            kv.second = value;
            return;
        }
    }
    metadata_.emplace_back(key, value);
}

bool SafetensorsWriter::add_tensor(
    const std::string& name,
    DType dtype,
    const std::vector<int64_t>& shape,
    const void* data,
    size_t nbytes,
    bool copy_data,
    std::string* err) {
    if (name.empty() || name == "__metadata__") {
        if (err) *err = "Invalid tensor name in SafetensorsWriter: '" + name + "'";
        return false;
    }
    for (const auto& t : tensors_) {
        if (t.name == name) {
            if (err) *err = "Duplicate tensor name in SafetensorsWriter: " + name;
            return false;
        }
    }

    size_t expected_bytes = 0;
    if (!compute_shape_nbytes(dtype, shape, expected_bytes, err)) {
        return false;
    }
    if (expected_bytes != nbytes) {
        if (err) {
            *err = "Byte size mismatch for tensor '" + name + "': expected " +
                   std::to_string(expected_bytes) + ", got " + std::to_string(nbytes);
        }
        return false;
    }
    if (nbytes > 0 && data == nullptr) {
        if (err) *err = "Null data pointer for non-empty tensor '" + name + "'";
        return false;
    }

    PendingTensor pt;
    pt.name = name;
    pt.dtype = dtype;
    pt.shape = shape;
    pt.nbytes = nbytes;
    if (copy_data && nbytes > 0) {
        const auto* src = static_cast<const uint8_t*>(data);
        pt.owned_bytes.assign(src, src + nbytes);
    } else {
        pt.external_ptr = data;
    }

    uint64_t cur_offset = 0;
    if (!tensors_.empty()) {
        cur_offset = tensors_.back().offset_end + tensors_.back().pad_after;
    }
    pt.offset_begin = cur_offset;
    pt.offset_end = cur_offset + static_cast<uint64_t>(nbytes);
    pt.pad_after = static_cast<size_t>((8ULL - (pt.offset_end % 8ULL)) % 8ULL);
    tensors_.push_back(std::move(pt));
    return true;
}

bool SafetensorsWriter::add_tensor(
    const std::string& name,
    DType dtype,
    const std::vector<int64_t>& shape,
    const void* data,
    bool copy_data,
    std::string* err) {
    size_t expected_bytes = 0;
    if (!compute_shape_nbytes(dtype, shape, expected_bytes, err)) {
        return false;
    }
    return add_tensor(name, dtype, shape, data, expected_bytes, copy_data, err);
}

bool SafetensorsWriter::write_to_file(const std::string& path, std::string* err) const {
    std::string header;
    header.reserve(256 + tensors_.size() * 128 + metadata_.size() * 64);
    header.push_back('{');

    bool first_entry = true;
    if (!metadata_.empty()) {
        first_entry = false;
        header += "\"__metadata__\":{";
        for (size_t i = 0; i < metadata_.size(); ++i) {
            if (i > 0) header.push_back(',');
            append_escaped_json_string(header, metadata_[i].first);
            header.push_back(':');
            append_escaped_json_string(header, metadata_[i].second);
        }
        header.push_back('}');
    }

    for (const auto& t : tensors_) {
        if (!first_entry) header.push_back(',');
        first_entry = false;
        append_escaped_json_string(header, t.name);
        header += ":{\"dtype\":";
        append_escaped_json_string(header, dtype_to_string(t.dtype));
        header += ",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) header.push_back(',');
            header += std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(t.offset_begin) + "," +
                  std::to_string(t.offset_end) + "]}";
    }
    header.push_back('}');

    // Pad JSON header to multiple of 8 bytes with ASCII spaces so tensor body starts 8-byte aligned.
    const size_t header_pad = (8ULL - (header.size() % 8ULL)) % 8ULL;
    header.append(header_pad, ' ');

    const std::string tmp_path = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        if (err) {
            *err = "Failed to open temporary safetensors file '" + tmp_path + "': " + std::strerror(errno);
        }
        return false;
    }

    const uint64_t header_len_le = static_cast<uint64_t>(header.size());
    uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
        len_bytes[i] = static_cast<uint8_t>((header_len_le >> (i * 8)) & 0xFFULL);
    }

    if (!write_all(fd, len_bytes, 8) || !write_all(fd, header.data(), header.size())) {
        if (err) *err = "Failed writing header to '" + tmp_path + "'";
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }

    static constexpr uint8_t kZeroPad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (const auto& t : tensors_) {
        if (t.nbytes > 0) {
            const void* src = t.owned_bytes.empty() ? t.external_ptr : t.owned_bytes.data();
            if (!write_all(fd, src, t.nbytes)) {
                if (err) *err = "Failed writing tensor '" + t.name + "' to '" + tmp_path + "'";
                ::close(fd);
                ::unlink(tmp_path.c_str());
                return false;
            }
        }
        if (t.pad_after > 0) {
            if (!write_all(fd, kZeroPad, t.pad_after)) {
                if (err) *err = "Failed writing alignment padding to '" + tmp_path + "'";
                ::close(fd);
                ::unlink(tmp_path.c_str());
                return false;
            }
        }
    }

    if (::close(fd) != 0) {
        const int close_err = errno;
        ::unlink(tmp_path.c_str());
        if (err) *err = "Failed closing temporary safetensors file '" + tmp_path + "': " + std::strerror(close_err);
        return false;
    }

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        const int rename_err = errno;
        ::unlink(tmp_path.c_str());
        if (err) {
            *err = "Failed renaming temporary safetensors file '" + tmp_path + "' to '" + path + "': " +
                   std::strerror(rename_err);
        }
        return false;
    }
    return true;
}

} // namespace r9700
