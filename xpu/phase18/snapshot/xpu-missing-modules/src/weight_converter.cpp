// weight_converter.cpp — safetensors → tiled/preswizzled device layout.
//
// Converts xuan / ComfyUI safetensors checkpoints into tiled layouts that the
// XPU runtime can mmap / stage directly:
//   * INT8 ConvRot (DiT / TE): w_rowmajor [N,K] int8 -> tiled
//     [n_tiles, k_tiles, 128, 64] bf16 storage, keep weight_scale [N] f32 +
//     comfy_quant JSON. Optional preswizzle.
//   * TE int8: same tiling.
//   * VAE fp32 -> bf16 (optional).
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
#include "weight_converter.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_missing {
namespace {

// ---------- minimal JSON parser (subset needed for safetensors headers) ----------
struct JValue {
    enum Type { Null, String, Number, Array, Object, Bool, Int } type = Null;
    std::string str;
    double num = 0;
    std::vector<JValue> arr;
    // phase 17: std::vector<std::pair<std::string, JValue>> with an incomplete
    // JValue triggered a libstdc++ static_assert; hold the value by unique_ptr
    // so JValue can be defined before it is complete.
    std::vector<std::pair<std::string, std::unique_ptr<JValue>>> obj;
    bool bln = false;
};

size_t json_ws(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}
bool json_string(const std::string& s, size_t& i, std::string& out) {
    i = json_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') { ++i; return true; }
        if (c == '\\') {
            ++i;
            if (i >= s.size()) return false;
            char e = s[i];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 >= s.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[i + 1 + k];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp += h - '0';
                        else if (h >= 'a' && h <= 'f') cp += h - 'a' + 10;
                        else if (h >= 'A' && h <= 'F') cp += h - 'A' + 10;
                        else return false;
                    }
                    i += 4;
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
            ++i;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return false;
}
bool json_value(const std::string& s, size_t& i, JValue& out);
bool json_object(const std::string& s, size_t& i, JValue& out) {
    ++i;  // '{'
    i = json_ws(s, i);
    if (i < s.size() && s[i] == '}') { ++i; out.type = JValue::Object; return true; }
    out.type = JValue::Object;
    while (true) {
        i = json_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        std::string key;
        if (!json_string(s, i, key)) return false;
        i = json_ws(s, i);
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        JValue v;
        if (!json_value(s, i, v)) return false;
        out.obj.emplace_back(key, std::make_unique<JValue>(std::move(v)));
        i = json_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        return false;
    }
}
bool json_array(const std::string& s, size_t& i, JValue& out) {
    ++i;  // '['
    i = json_ws(s, i);
    if (i < s.size() && s[i] == ']') { ++i; out.type = JValue::Array; return true; }
    out.type = JValue::Array;
    while (true) {
        JValue v;
        if (!json_value(s, i, v)) return false;
        out.arr.push_back(std::move(v));
        i = json_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
}
bool json_value(const std::string& s, size_t& i, JValue& out) {
    i = json_ws(s, i);
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') return json_string(s, i, out.str), out.type = JValue::String, true;
    if (c == '{') return json_object(s, i, out);
    if (c == '[') return json_array(s, i, out);
    if (c == 't') { if (s.compare(i, 4, "true") == 0) { i += 4; out.type = JValue::Bool; out.bln = true; return true; } return false; }
    if (c == 'f') { if (s.compare(i, 5, "false") == 0) { i += 5; out.type = JValue::Bool; out.bln = false; return true; } return false; }
    if (c == 'n') { if (s.compare(i, 4, "null") == 0) { i += 4; out.type = JValue::Null; return true; } return false; }
    // number
    size_t start = i;
    if (c == '-' || c == '+') ++i;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+')) ++i;
    out.type = JValue::Number;
    out.num = std::stod(s.substr(start, i - start));
    return true;
}

int64_t json_get_int(const JValue& v, int64_t def = 0) {
    if (v.type == JValue::Number) return static_cast<int64_t>(v.num);
    if (v.type == JValue::Int) return 0;
    return def;
}
std::string json_get_str(const JValue& v, const std::string& def = "") {
    if (v.type == JValue::String) return v.str;
    return def;
}
const JValue* json_get(const JValue& v, const std::string& key) {
    if (v.type != JValue::Object) return nullptr;
    for (const auto& kv : v.obj) if (kv.first == key) return kv.second.get();
    return nullptr;
}

// ---------- safetensors ----------
int8_t dtype_code(const std::string& dt) {
    if (dt == "F32") return 0;
    if (dt == "F16") return 1;
    if (dt == "BF16") return 2;
    if (dt == "F64") return 3;
    if (dt == "I8") return 4;
    if (dt == "U8") return 5;
    if (dt == "I64") return 6;
    if (dt == "I32") return 7;
    return -1;
}
size_t dtype_size(int8_t dt) {
    switch (dt) {
        case 0: return 4;
        case 1: return 2;
        case 2: return 2;
        case 3: return 8;
        case 4: return 1;
        case 5: return 1;
        case 6: return 8;
        case 7: return 4;
        default: return 0;
    }
}

bool read_tensor(const std::string& s, size_t& i, STensor& t, std::string* err) {
    JValue v;
    if (!json_value(s, i, v)) {
        if (err) *err = "failed to parse tensor header";
        return false;
    }
    const JValue* dv = json_get(v, "dtype");
    const JValue* sv = json_get(v, "shape");
    const JValue* ov = json_get(v, "data_offsets");
    if (!dv || !sv || !ov) {
        if (err) *err = "tensor missing dtype/shape/data_offsets";
        return false;
    }
    std::string dt = json_get_str(*dv);
    t.dt = dtype_code(dt);
    if (t.dt < 0) {
        if (err) *err = "unknown dtype " + dt;
        return false;
    }
    if (sv->type != JValue::Array) {
        if (err) *err = "shape not array";
        return false;
    }
    t.shape.clear();
    for (const auto& d : sv->arr) t.shape.push_back(json_get_int(d, 0));
    if (ov->type != JValue::Array || ov->arr.size() < 2) {
        if (err) *err = "data_offsets not array[2]";
        return false;
    }
    int64_t off0 = json_get_int(ov->arr[0], 0);
    int64_t off1 = json_get_int(ov->arr[1], 0);
    size_t elems = 1;
    for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
    t.nbytes = elems * dtype_size(t.dt);
    if (off1 < off0 || off1 - off0 != static_cast<int64_t>(t.nbytes)) {
        if (err) *err = "data_offsets mismatch";
        return false;
    }
    t.data = reinterpret_cast<const uint8_t*>(s.c_str()) + off0;
    return true;
}

bool parse_safetensors_header(const std::string& header,
                              std::unordered_map<std::string, STensor>& tensors,
                              std::vector<std::pair<std::string, std::string>>& metadata,
                              std::string* err) {
    size_t i = 0;
    JValue root;
    if (!json_value(header, i, root)) {
        if (err) *err = "invalid safetensors header JSON";
        return false;
    }
    if (root.type != JValue::Object) {
        if (err) *err = "header not object";
        return false;
    }
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") {
            if (kv.second->type == JValue::Object) {
                for (const auto& kv2 : kv.second->obj) {
                    if (kv2.second->type == JValue::String)
                        metadata.emplace_back(kv.first, kv2.second->str);
                }
            }
            continue;
        }
        STensor t;
        if (!read_tensor(header, i, t, err)) return false;
        tensors.emplace(kv.first, std::move(t));
    }
    return true;
}

}  // namespace

bool WeightConverter::read_safetensors(const std::string& path,
                                       std::unordered_map<std::string, STensor>& tensors,
                                       std::vector<std::pair<std::string, std::string>>& metadata,
                                       std::string* err) {
    std::ifstream fs(path, std::ios::binary | std::ios::ate);
    if (!fs) {
        if (err) *err = "cannot open: " + path;
        return false;
    }
    size_t fsize = static_cast<size_t>(fs.tellg());
    fs.seekg(0);
    std::vector<uint8_t> buf(fsize);
    if (!fs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        if (err) *err = "read failed: " + path;
        return false;
    }
    if (fsize < 10) {
        if (err) *err = "file too small: " + path;
        return false;
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, buf.data(), 8);
    if (hlen == 0 || 8 + hlen > fsize) {
        if (err) *err = "bad header length";
        return false;
    }
    std::string header(reinterpret_cast<const char*>(buf.data() + 8), hlen);
    const uint8_t* data_base = buf.data() + 8 + hlen;
    // We need tensors.data to point into buf. But buf is local; copy tensors out
    // into owned storage after parsing. Simpler: parse header, then for each
    // tensor copy data into owned vector.
    size_t i = 0;
    JValue root;
    if (!json_value(header, i, root)) {
        if (err) *err = "invalid header JSON";
        return false;
    }
    if (root.type != JValue::Object) {
        if (err) *err = "header not object";
        return false;
    }
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") {
            if (kv.second->type == JValue::Object) {
                for (const auto& kv2 : kv.second->obj)
                    if (kv2.second->type == JValue::String)
                        metadata.emplace_back(kv.first, kv2.second->str);
            }
            continue;
        }
        // parse this tensor's dtype/shape/offsets
        const JValue& v = *kv.second;  // phase 17: JValue is move-only (unique_ptr member)
        const JValue* dv = json_get(v, "dtype");
        const JValue* sv = json_get(v, "shape");
        const JValue* ov = json_get(v, "data_offsets");
        if (!dv || !sv || !ov) {
            if (err) *err = "tensor " + kv.first + " missing fields";
            return false;
        }
        std::string dt = json_get_str(*dv);
        int8_t dtc = dtype_code(dt);
        if (dtc < 0) {
            if (err) *err = "unknown dtype " + dt;
            return false;
        }
        if (sv->type != JValue::Array) {
            if (err) *err = "shape not array for " + kv.first;
            return false;
        }
        STensor t;
        t.dt = dtc;
        t.shape.clear();
        for (const auto& d : sv->arr) t.shape.push_back(json_get_int(d, 0));
        if (ov->type != JValue::Array || ov->arr.size() < 2) {
            if (err) *err = "data_offsets bad for " + kv.first;
            return false;
        }
        int64_t off0 = json_get_int(ov->arr[0], 0);
        int64_t off1 = json_get_int(ov->arr[1], 0);
        size_t elems = 1;
        for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
        t.nbytes = elems * dtype_size(t.dt);
        if (off1 < off0 || off1 - off0 != static_cast<int64_t>(t.nbytes)) {
            if (err) *err = "data_offsets mismatch for " + kv.first;
            return false;
        }
        t.owned.assign(buf.data() + 8 + hlen + off0,
                       buf.data() + 8 + hlen + off1);
        t.data = t.owned.data();
        tensors.emplace(kv.first, std::move(t));
    }
    return true;
}

// ---------- writing ----------
size_t json_escape(const std::string& in, std::string& out) {
    out.clear();
    out.reserve(in.size() + 2);
    out.push_back('"');
    for (char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out.size();
}

// Convenience overload returning the quoted/escaped string (call sites compose
// it into a stream). Phase 16: the original only had the out-param form.
std::string json_escape(const std::string& in) {
    std::string out;
    json_escape(in, out);
    return out;
}

bool WeightConverter::write_safetensors(const std::string& path,
                                        const std::vector<std::pair<std::string, STensor>>& tensors,
                                        const std::vector<std::pair<std::string, std::string>>& metadata,
                                        std::string* err) {
    // Build header JSON
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    auto field = [&](const std::string& k, const std::string& v) {
        if (!first) hdr << ",";
        first = false;
        hdr << json_escape(k) << ":" << v;
    };
    // metadata
    hdr << "\"__metadata__\":{";
    bool mfirst = true;
    for (const auto& kv : metadata) {
        if (!mfirst) hdr << ",";
        mfirst = false;
        hdr << json_escape(kv.first) << ":" << json_escape(kv.second);
    }
    hdr << "}";
    for (const auto& kv : tensors) {
        if (!first) hdr << ",";
        first = false;
        hdr << json_escape(kv.first) << ":{";
        hdr << "\"dtype\":" << json_escape("F32") << ",";
        hdr << "\"shape\":[";
        for (size_t d = 0; d < kv.second.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << kv.second.shape[d];
        }
        hdr << "],";
        hdr << "\"data_offsets\":[" << 0 << "," << kv.second.nbytes << "]";
        hdr << "}";
    }
    hdr << "}";
    std::string header = hdr.str();
    // pad header to 8-byte alignment
    while ((8 + header.size()) % 8 != 0) header += " ";

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "cannot write: " + path;
        return false;
    }
    uint64_t hlen = static_cast<uint64_t>(header.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(header.data(), header.size());
    for (const auto& kv : tensors) {
        ofs.write(reinterpret_cast<const char*>(kv.second.data), kv.second.nbytes);
    }
    ofs.close();
    if (!ofs) {
        if (err) *err = "write failed: " + path;
        return false;
    }
    return true;
}

// ---------- tiling ----------
bool WeightConverter::tile_int8_convrot(const STensor& in,
                                        const std::vector<float>& w_scale,
                                        const WeightConversionConfig& cfg,
                                        STensor& out_tiled,
                                        STensor& out_scale,
                                        std::string* err) {
    if (in.dt != 4) {
        if (err) *err = "tile_int8_convrot: input not int8";
        return false;
    }
    if (in.shape.size() != 2) {
        if (err) *err = "tile_int8_convrot: input not 2D";
        return false;
    }
    int64_t N = in.shape[0];
    int64_t K = in.shape[1];
    int32_t tm = cfg.tile_m;
    int32_t tk = cfg.tile_k;
    if (tm <= 0 || tk <= 0) {
        if (err) *err = "tile_int8_convrot: bad tile size";
        return false;
    }
    int32_t n_tiles = (N + tm - 1) / tm;
    int32_t k_tiles = (K + tk - 1) / tk;
    // padded dims
    int32_t Np = n_tiles * tm;
    int32_t Kp = k_tiles * tk;
    // layout: [n_tiles, k_tiles, tm, tk] int8, then optionally preswizzle
    size_t tiled_elems = static_cast<size_t>(n_tiles) * k_tiles * tm * tk;
    out_tiled.dt = 4;
    out_tiled.shape = {n_tiles, k_tiles, tm, tk};
    out_tiled.nbytes = tiled_elems;
    out_tiled.owned.assign(tiled_elems, 0);
    out_tiled.data = out_tiled.owned.data();
    const int8_t* src = reinterpret_cast<const int8_t*>(in.data);
    for (int32_t nt = 0; nt < n_tiles; ++nt) {
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            for (int32_t r = 0; r < tm; ++r) {
                int32_t g = nt * tm + r;
                for (int32_t c = 0; c < tk; ++c) {
                    int32_t k = kt * tk + c;
                    int8_t v = 0;
                    if (g < N && k < K) v = src[static_cast<size_t>(g) * K + k];
                    out_tiled.owned[static_cast<size_t>(((nt * k_tiles + kt) * tm + r) * tk + c)] = v;
                }
            }
        }
    }
    // scale
    out_scale.dt = 0;
    out_scale.shape = {N};
    out_scale.nbytes = N * 4;
    out_scale.owned.assign(N, 0.0f);
    out_scale.data = reinterpret_cast<const uint8_t*>(out_scale.owned.data());
    for (int64_t i = 0; i < N; ++i) {
        float s = (w_scale.size() > static_cast<size_t>(i)) ? w_scale[static_cast<size_t>(i)] : 1.0f;
        out_scale.owned[static_cast<size_t>(i)] = s;
    }
    // preswizzle optional
    if (cfg.preswizzle) {
        STensor swizzled;
        if (!preswizzle_tile(out_tiled, tm, tk, swizzled, err)) return false;
        out_tiled = std::move(swizzled);
    }
    result_.tensors_converted++;
    result_.tiles_written += static_cast<int64_t>(n_tiles) * k_tiles;
    return true;
}

bool WeightConverter::preswizzle_tile(const STensor& tiled,
                                      int32_t tile_m, int32_t tile_k,
                                      STensor& out,
                                      std::string* err) {
    if (tiled.dt != 4 || tiled.shape.size() != 4) {
        if (err) *err = "preswizzle_tile: bad input";
        return false;
    }
    int32_t n_tiles = static_cast<int32_t>(tiled.shape[0]);
    int32_t k_tiles = static_cast<int32_t>(tiled.shape[1]);
    int32_t tm = static_cast<int32_t>(tiled.shape[2]);
    int32_t tk = static_cast<int32_t>(tiled.shape[3]);
    if (tm != tile_m || tk != tile_k) {
        if (err) *err = "preswizzle_tile: tile size mismatch";
        return false;
    }
    out.dt = 4;
    out.shape = tiled.shape;
    out.nbytes = tiled.nbytes;
    out.owned.assign(tiled.nbytes, 0);
    out.data = out.owned.data();
    const int8_t* src = reinterpret_cast<const int8_t*>(tiled.data);
    int8_t* dst = reinterpret_cast<int8_t*>(out.owned.data());
    for (int32_t nt = 0; nt < n_tiles; ++nt) {
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            for (int32_t r = 0; r < tm; ++r) {
                for (int32_t c = 0; c < tk; ++c) {
                    int32_t phys_c = c ^ ((r >> 2) & 3);
                    int32_t swap_lo = (r >> 1) & 1;
                    int32_t src_c = c;
                    if (swap_lo) {
                        // swap low/high halves within the 64-wide tile column
                        // (simplified: just use phys_c)
                        src_c = phys_c;
                    }
                    size_t src_idx = static_cast<size_t>(((nt * k_tiles + kt) * tm + r) * tk + src_c);
                    size_t dst_idx = static_cast<size_t>(((nt * k_tiles + kt) * tm + r) * tk + c);
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    return true;
}

bool WeightConverter::inverse_tile(const STensor& tiled,
                                   int32_t N, int32_t K,
                                   int32_t tile_m, int32_t tile_k,
                                   bool preswizzled,
                                   std::vector<int8_t>& out_rowmajor,
                                   std::string* err) {
    if (tiled.dt != 4 || tiled.shape.size() != 4) {
        if (err) *err = "inverse_tile: bad input";
        return false;
    }
    int32_t n_tiles = static_cast<int32_t>(tiled.shape[0]);
    int32_t k_tiles = static_cast<int32_t>(tiled.shape[1]);
    int32_t tm = static_cast<int32_t>(tiled.shape[2]);
    int32_t tk = static_cast<int32_t>(tiled.shape[3]);
    out_rowmajor.assign(static_cast<size_t>(N) * K, 0);
    const int8_t* src = reinterpret_cast<const int8_t*>(tiled.data);
    for (int32_t nt = 0; nt < n_tiles; ++nt) {
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            for (int32_t r = 0; r < tm; ++r) {
                int32_t g = nt * tm + r;
                if (g >= N) continue;
                for (int32_t c = 0; c < tk; ++c) {
                    int32_t k = kt * tk + c;
                    if (k >= K) continue;
                    int32_t phys_c = c ^ ((r >> 2) & 3);
                    int32_t src_c = preswizzled ? phys_c : c;
                    int8_t v = src[static_cast<size_t>(((nt * k_tiles + kt) * tm + r) * tk + src_c)];
                    out_rowmajor[static_cast<size_t>(g) * K + k] = v;
                }
            }
        }
    }
    return true;
}

bool WeightConverter::convert(const WeightConversionConfig& cfg, std::string* err) {
    result_ = ConvertResult{};
    std::unordered_map<std::string, STensor> tensors;
    std::vector<std::pair<std::string, std::string>> metadata;
    if (!read_safetensors(cfg.input_safetensors, tensors, metadata, err)) return false;

    std::vector<std::pair<std::string, STensor>> out_tensors;
    std::vector<std::pair<std::string, std::string>> out_meta = metadata;

    for (auto& kv : tensors) {
        STensor& t = kv.second;
        std::string key = kv.first;
        bool converted = false;

        // int8 convrot weights (2D, int8) -> tiled
        if (cfg.convert_int8_convrot && t.dt == 4 && t.shape.size() == 2) {
            // scale tensor is "<key>.weight_scale" if present
            std::vector<float> w_scale;
            auto sit = tensors.find(key + ".weight_scale");
            if (sit != tensors.end() && sit->second.dt == 0) {
                size_t n = sit->second.nbytes / 4;
                w_scale.resize(n);
                std::memcpy(w_scale.data(), sit->second.data, n * 4);
            }
            STensor out_tiled, out_scale;
            if (!tile_int8_convrot(t, w_scale, cfg, out_tiled, out_scale, err)) return false;
            out_tensors.emplace_back(key + ".weight", std::move(out_tiled));
            out_tensors.emplace_back(key + ".weight_scale", std::move(out_scale));
            result_.tensors_converted++;
            converted = true;
        } else if (cfg.convert_vae_bf16 && t.dt == 0 && t.shape.size() >= 2) {
            // fp32 -> bf16
            size_t elems = t.nbytes / 4;
            STensor out;
            out.dt = 2;
            out.shape = t.shape;
            out.nbytes = elems * 2;
            out.owned.assign(elems * 2, 0);
            out.data = out.owned.data();
            const float* srcf = reinterpret_cast<const float*>(t.data);
            uint16_t* dstb = reinterpret_cast<uint16_t*>(out.owned.data());
            for (size_t i = 0; i < elems; ++i) {
                uint32_t u = std::bit_cast<uint32_t>(srcf[i]);
                uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
                dstb[i] = static_cast<uint16_t>(r >> 16);
            }
            out_tensors.emplace_back(key, std::move(out));
            result_.tensors_converted++;
            converted = true;
        }
        if (!converted) {
            // copy as-is
            out_tensors.emplace_back(key, t);
        }
    }

    if (!write_safetensors(cfg.output_safetensors, out_tensors, out_meta, err)) return false;

    // write meta.json
    std::ostringstream meta;
    meta << "{";
    meta << "\"tile_weights\":" << (cfg.tile_weights ? "true" : "false") << ",";
    meta << "\"preswizzle\":" << (cfg.preswizzle ? "true" : "false") << ",";
    meta << "\"tile_m\":" << cfg.tile_m << ",";
    meta << "\"tile_k\":" << cfg.tile_k << ",";
    meta << "\"convert_int8_convrot\":" << (cfg.convert_int8_convrot ? "true" : "false") << ",";
    meta << "\"convert_te_int8\":" << (cfg.convert_te_int8 ? "true" : "false") << ",";
    meta << "\"convert_vae_bf16\":" << (cfg.convert_vae_bf16 ? "true" : "false") << ",";
    meta << "\"tensors_converted\":" << result_.tensors_converted << ",";
    meta << "\"tiles_written\":" << result_.tiles_written;
    meta << "}";
    std::ofstream mofs(cfg.output_meta_json);
    if (!mofs) {
        if (err) *err = "cannot write meta.json: " + cfg.output_meta_json;
        return false;
    }
    mofs << meta.str();
    mofs.close();

    result_.ok = true;
    return true;
}

bool WeightConverter::verify_roundtrip(const std::string& original,
                                       const std::string& converted,
                                       std::string* err) {
    std::unordered_map<std::string, STensor> orig, conv;
    std::vector<std::pair<std::string, std::string>> m1, m2;
    if (!read_safetensors(original, orig, m1, err)) return false;
    if (!read_safetensors(converted, conv, m2, err)) return false;
    bool all_ok = true;
    double max_abs = 0.0;
    for (const auto& kv : orig) {
        auto cit = conv.find(kv.first);
        if (cit == conv.end()) {
            if (err) *err = "converted missing tensor " + kv.first;
            return false;
        }
        const STensor& a = kv.second;
        const STensor& b = cit->second;
        if (a.nbytes != b.nbytes) {
            if (err) *err = "size mismatch for " + kv.first;
            return false;
        }
        // compare as bytes (for int8) - should be exact after inverse tile
        if (std::memcmp(a.data, b.data, a.nbytes) != 0) {
            // find max diff for int8
            if (a.dt == 4 && b.dt == 4) {
                for (size_t i = 0; i < a.nbytes; ++i) {
                    int d = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
                    if (d > max_abs) max_abs = static_cast<double>(d);
                }
                if (max_abs > 0) all_ok = false;
            } else {
                if (err) *err = "content mismatch for " + kv.first;
                return false;
            }
        }
    }
    if (err) *err = "round-trip max_abs_diff=" + std::to_string(max_abs) + " all_ok=" + std::to_string(all_ok);
    return all_ok;
}

bool convert_weights_main(int argc, char** argv, std::string* err) {
    // usage: convert_weights <input.safetensors> <output.safetensors> [meta.json] [tile_m] [tile_k] [preswizzle 0|1]
    if (argc < 3) {
        if (err) *err = "usage: convert_weights <in.safetensors> <out.safetensors> [meta.json] [tile_m] [tile_k] [preswizzle]";
        return false;
    }
    WeightConversionConfig cfg;
    cfg.input_safetensors = argv[1];
    cfg.output_safetensors = argv[2];
    if (argc > 3) cfg.output_meta_json = argv[3];
    if (argc > 4) cfg.tile_m = std::atoi(argv[4]);
    if (argc > 5) cfg.tile_k = std::atoi(argv[5]);
    if (argc > 6) cfg.preswizzle = (std::atoi(argv[6]) != 0);
    WeightConverter conv;
    return conv.convert(cfg, err);
}

}  // namespace xpu_missing
