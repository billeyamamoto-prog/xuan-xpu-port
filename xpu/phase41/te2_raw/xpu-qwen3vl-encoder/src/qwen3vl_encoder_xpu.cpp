// qwen3vl_encoder_xpu.cpp — Qwen3-VL text encoder host driver (Intel XPU SYCL prototype).
//
// Mirrors xuan's Qwen3VLEncoder::encode (Apache-2.0, src/codecs/qwen3vl/):
// embed -> per layer [input_ln -> ConvRot-quant -> Q/K/V int8 gemm ->
//   QK RMSNorm + M-RoPE -> GQA attn -> o_proj + residual ->
//   post_attn_ln -> ConvRot-quant -> gate/up int8 gemm -> SwiGLU ->
//   down_proj int8 gemm + residual] x num_hidden_layers.
//
// Original code, Apache-2.0. PROTOTYPE: NOT compiled here (no DPC++/B70).
// Build + validate on B70 with oneAPI DPC++ 2026.2 (BUILD.md).
//
// Port rules: kernels see device pointers only; weights copied once to device
// via caller-provided buffer; single kernel <= 98,304 work-items.
#include "qwen3vl_encoder_xpu.hpp"
#include "sycl_kernels.hpp"
#include "xmx_fastpath.hpp"
#include "xmx_tiling.hpp"

#ifdef XPU_USE_XMX_KERNELS
#include "xmx_kernels.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_qwen3vl {
namespace {

using DType = int;  // 0=F32,1=F16,2=BF16,3=F64,4=I8,5=U8
constexpr int kDtF32 = 0, kDtF16 = 1, kDtBF16 = 2, kDtF64 = 3, kDtI8 = 4, kDtU8 = 5;
constexpr int kDtBytes[] = {4, 2, 2, 8, 1, 1};

// phase 17: the driver-level code calls fail() at namespace scope; the module
// only had SafetensorsView::fail (static member).  Add the free helper.
inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline int dtype_of(const std::string& s) {
    if (s == "F32") return kDtF32;
    if (s == "F16") return kDtF16;
    if (s == "BF16") return kDtBF16;
    if (s == "F64") return kDtF64;
    if (s == "I8") return kDtI8;
    if (s == "U8") return kDtU8;
    return -1;
}

inline float read_elem_f32(const uint8_t* base, int dt, size_t idx) {
    switch (dt) {
        case kDtF32: return std::bit_cast<float>(*reinterpret_cast<const uint32_t*>(base + idx * 4));
        case kDtF64: return static_cast<float>(std::bit_cast<double>(*reinterpret_cast<const uint64_t*>(base + idx * 8)));
        case kDtF16: {
            uint16_t h = std::bit_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(base + idx * 2));
            uint32_t sign = uint32_t(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
            if (exp == 0) {
                if (mant == 0) return std::bit_cast<float>(sign);
                for (exp = 1; (mant & 0x0400u) == 0; mant <<= 1) --exp;
                return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
            }
            return std::bit_cast<float>(sign | ((exp == 31u ? 0x7F800000u : ((exp + 112u) << 23))) | (mant << 13));
        }
        case kDtBF16: return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(*reinterpret_cast<const uint16_t*>(base + idx * 2))) << 16);
        default: return 0.0f;
    }
}

// ---- minimal safetensors mmap reader (host, pure CPU) ----
struct STensor {
    int dt = -1;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;  // mmap view (nullptr when pread-fallback)
    size_t nbytes = 0;
    uint64_t off = 0;               // phase 36: payload offset from data_base
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
};

// Phase 36: SafetensorsView reads the JSON header only (8-byte length + header
// block, ~1-2 MB) and exposes tensor payloads as read-only views into an
// mmap() of the original file (MAP_PRIVATE, PROT_READ).  The 27 GB weight
// file is never copied: host RSS stays at the touched pages (the header block
// + whatever stage() memcpy's through the 64 MiB pinned staging chunk).
//
// Fallback: if mmap() is unavailable/fails (e.g. ENODEV on a special file or
// RLIMIT_AS restrictions) it falls back to pread() per tensor through an
// explicit data() accessor: the payload is fetched on demand from the file
// descriptor (no full-file std::vector copy).  Both backends are checked
// against the file size so every [offset, offset+nbytes) range is in bounds.
class SafetensorsView {
public:
    SafetensorsView() = default;  // phase 17: `SafetensorsView st;` needs a default ctor
    ~SafetensorsView() { close(); }
    SafetensorsView(const SafetensorsView&) = delete;
    SafetensorsView& operator=(const SafetensorsView&) = delete;

    bool open(const std::string& path, std::string* err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return fail(err, "open failed: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd_); fd_ = -1;
            return fail(err, "not a regular file: " + path);
        }
        fsize_ = static_cast<size_t>(st.st_size);
        if (fsize_ < 10) { ::close(fd_); fd_ = -1; return fail(err, "file too small"); }
        // read header: 8-byte little-endian length prefix + JSON
        uint64_t hlen = 0;
        if (::pread(fd_, &hlen, 8, 0) != 8) { ::close(fd_); fd_ = -1; return fail(err, "read header length failed"); }
        if (hlen == 0 || hlen > fsize_ - 8 || hlen > (1ull << 31))
            { ::close(fd_); fd_ = -1; return fail(err, "bad safetensors header length"); }
        header_.resize(static_cast<size_t>(hlen));
        if (::pread(fd_, header_.data(), static_cast<size_t>(hlen), 8) != static_cast<ssize_t>(hlen))
            { ::close(fd_); fd_ = -1; return fail(err, "read header failed"); }
        data_base_off_ = 8 + static_cast<size_t>(hlen);
        // Phase 36: try read-only mmap of the whole file (no MAP_POPULATE: pages
        // are faulted in lazily as stage() reads them).  Fallback: pread.
        // TE_NO_MMAP=1 forces the pread backend (fallback test hook).
        const char* no_mmap = std::getenv("TE_NO_MMAP");
        void* m = MAP_FAILED;
        if (!no_mmap || std::atoi(no_mmap) == 0)
            m = ::mmap(nullptr, fsize_, PROT_READ, MAP_PRIVATE | MAP_NORESERVE, fd_, 0);
        if (m == MAP_FAILED) {
            mapped_ = false;
            map_ = nullptr;
        } else {
            mapped_ = true;
            map_ = static_cast<const uint8_t*>(m);
            data_base_ = map_ + data_base_off_;
        }
        if (!parse_header(header_, err)) { close(); return false; }
        finalize_views();
        return true;
    }
    void close() {
        if (map_) { ::munmap(const_cast<uint8_t*>(map_), fsize_); map_ = nullptr; }
        mapped_ = false;
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        data_base_ = nullptr;
        tensors_.clear(); order_.clear(); meta_.clear();
    }

    bool has(const std::string& k) const { return tensors_.count(k); }
    const STensor& at(const std::string& k) const { return tensors_.at(k); }
    const std::vector<std::string>& keys() const { return order_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return meta_; }
    std::string read_utf8_tensor(const std::string& k) const {
        const auto& t = at(k);
        std::string out;
        out.resize(t.nbytes);
        read_at(t.off, t.nbytes, &out[0]);
        return out;
    }
    // Phase 36: read nbytes of tensor payload at file offset into dst.
    // mmap path: memcpy from the mapped page(s).  pread fallback: bounded read
    // from the descriptor (loop on short reads).  Range is validated at parse
    // time; here we re-check defensively.
    bool read_at(uint64_t off, size_t nbytes, void* dst) const {
        if (off > fsize_ || nbytes > fsize_ - off) return false;
        if (mapped_) {
            std::memcpy(dst, data_base_ + off, nbytes);
            return true;
        }
        uint8_t* d = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd_, d + done, nbytes - done,
                                      static_cast<off_t>(data_base_off_ + off + done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }
    bool mapped() const { return mapped_; }
    size_t file_size() const { return fsize_; }
    size_t data_offset() const { return data_base_off_; }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }
    static size_t ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i]); ++i;
        }
        return i < s.size();
    }
    bool parse_header(const std::string& s, std::string* err) {
        size_t i = ws(s, 0);
        if (i >= s.size() || s[i] != '{') return fail(err, "header not json object");
        ++i;
        while (true) {
            i = ws(s, i);
            if (i < s.size() && s[i] == '}') return true;
            std::string key;
            if (!pstr(s, i, key)) return fail(err, "bad key");
            i = ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
            i = ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                if (!parse_object(s, i, key)) return false;
            } else {
                int depth = 0;
                while (i < s.size() && (depth > 0 || (s[i] != ',' && s[i] != '}'))) {
                    if (s[i] == '{' || s[i] == '[') ++depth;
                    else if (s[i] == '}' || s[i] == ']') --depth;
                    ++i;
                }
            }
            i = ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            else if (i < s.size() && s[i] == '}') return true;
        }
    }
    bool parse_object(const std::string& s, size_t& i, const std::string& key) {
        ++i;  // consume '{'
        if (key == "__metadata__") {
            while (true) {
                i = ws(s, i);
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                std::string mk, mv;
                if (!pstr(s, i, mk)) return false;
                i = ws(s, i + 1);
                if (i >= s.size() || s[i] != ':') return false;
                size_t vi = i + 1;  // phase 17: pstr takes size_t&
                if (!pstr(s, vi, mv)) return false;
                i = vi;
                meta_.emplace_back(mk, mv);
                i = ws(s, i + 1);
                if (i < s.size() && s[i] == ',') ++i;
            }
        }
        STensor t;
        uint64_t off0 = 0, off1 = 0;
        while (true) {
            i = ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; break; }
            std::string fk, fv;
            if (!pstr(s, i, fk)) return false;
            i = ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return false;
            i = ws(s, i + 1);
            if (fk == "dtype") {
                if (!pstr(s, i, fv)) return false;
                t.dt = dtype_of(fv);
                ++i;  // phase 26: pstr leaves i AT the closing quote; step past it
            } else if (fk == "shape") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                while (true) {
                    i = ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    t.shape.push_back(std::strtoll(s.c_str() + i, nullptr, 10));
                    while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                    if (i < s.size() && s[i] == ',') ++i;
                }
            } else if (fk == "data_offsets") {
                if (i >= s.size() || s[i] != '[') return false;
                ++i;
                off0 = std::strtoull(s.c_str() + i, nullptr, 10);
                while (i < s.size() && s[i] != ',') ++i;
                off1 = std::strtoull(s.c_str() + i + 1, nullptr, 10);
                while (i < s.size() && s[i] != ']') ++i;
                ++i;
            } else {
                while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
            }
            i = ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        size_t elems = 1;
        for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
        if (t.dt < 0) {
            // phase 26: the TE file also carries visual.* tensors in dtypes we do
            // not model (F8_E4M3 block scales, etc.).  Size them from the file
            // offsets instead of rejecting the whole header.
            t.nbytes = static_cast<size_t>(off1 - off0);
        } else {
            t.nbytes = elems * static_cast<size_t>(kDtBytes[t.dt]);
            if (off1 < off0 || off1 - off0 != t.nbytes) return fail(nullptr, "bad offsets");
        }
        // phase 36: validate the payload range against the file size.  mmap
        // views are materialised only after every tensor header has been
        // checked (earlier tensors get their pointer at the end of parse).
        if (off0 > off1 || off1 > fsize_ - data_base_off_ || t.nbytes > fsize_ - data_base_off_ - off0)
            return fail(nullptr, "tensor range outside file (bad offsets)");
        t.off = off0;
        // deferred: pointer filled by finalize_views() once the whole header parsed
        t.data = nullptr;
        order_.push_back(key);
        tensors_[key] = t;
        return true;
    }
    void finalize_views() {
        for (auto& kv : tensors_)
            kv.second.data = mapped_ ? (data_base_ + kv.second.off) : nullptr;
    }

    int fd_ = -1;
    size_t fsize_ = 0;
    size_t data_base_off_ = 0;
    const uint8_t* map_ = nullptr;
    bool mapped_ = false;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::vector<std::pair<std::string, std::string>> meta_;
    std::map<std::string, STensor> tensors_;
};

// ---- helpers ----
inline bool forbidden_quant(const std::string& s) {
    std::string l = s;
    for (auto& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const char* tok : {"int4", "uint4", "w4a8", "w4a4", "w4a16", "fp4", "nf4", "nvfp4", "mxfp4", "4bit", "4-bit", "awq", "gptq"})
        if (l.find(tok) != std::string::npos) return true;
    return false;
}

template <typename T>
T getenv_flag(const char* name, T def) {
    const char* v = std::getenv(name);
    return v ? static_cast<T>(std::atoi(v)) : def;
}

}  // namespace

// ===========================================================================
// Qwen3VLEncoderXpu
// ===========================================================================
bool Qwen3VLEncoderXpu::open_and_probe(const std::string& path, std::string* err) {
    probed_ = false;
    path_ = path;
    cfg_ = Qwen3VLConfig{};
    SafetensorsView st;
    if (!st.open(path, err)) return false;

    // Reject forbidden quant formats (xuan policy).
    for (const auto& k : st.keys()) {
        if (forbidden_quant(k)) return fail(err, "forbidden quant key: " + k);
    }

    // Metadata: __metadata__.minimax_h3_te
    const auto& meta = st.metadata();  // vector<pair<string,string>>
    bool meta_found = false;
    std::string mjson_storage;
    for (const auto& kv : meta) {
        if (kv.first == "minimax_h3_te") { mjson_storage = kv.second; meta_found = true; break; }
    }
    if (!meta_found) return fail(err, "Missing __metadata__.minimax_h3_te");
    const std::string& mjson = mjson_storage;
    double num_layers_d = 0.0;
    // parse num_hidden_layers from mjson (mini json)
    {
        size_t pos = 0;
        const std::string needle = "\"num_hidden_layers\"";
        pos = mjson.find(needle);
        if (pos == std::string::npos) return fail(err, "num_hidden_layers not in metadata");
        pos = mjson.find(':', pos + needle.size());
        if (pos == std::string::npos) return fail(err, "bad metadata");
        ++pos;
        while (pos < mjson.size() && std::isspace(static_cast<unsigned char>(mjson[pos]))) ++pos;
        num_layers_d = std::strtod(mjson.c_str() + pos, nullptr);
    }
    int32_t meta_layers = static_cast<int32_t>(num_layers_d);
    size_t spos = 0;
    auto find_key = [&](const std::string& j, const std::string& k, size_t& out) -> bool {
        const std::string n = "\"" + k + "\"";
        size_t p = j.find(n);
        if (p == std::string::npos) return false;
        p = j.find(':', p + n.size());
        if (p == std::string::npos) return false;
        ++p;
        while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
        out = p;
        return true;
    };
    find_key(mjson, "output", spos);
    std::string output_mode;
    if (spos < mjson.size() && mjson[spos] == '"') {
        ++spos;
        while (spos < mjson.size() && mjson[spos] != '"') { output_mode.push_back(mjson[spos]); ++spos; }
    }
    cfg_.te_output_mode = output_mode;

    // embed_tokens
    (void)output_mode;

    // phase 17: emb_key was never defined in this function.  Try the standard
    // Qwen3-VL embedding tensor names.
    const std::string emb_key = st.has("model.embed_tokens.weight")
                                    ? "model.embed_tokens.weight"
                                    : "embed_tokens.weight";
    if (!st.has(emb_key)) return fail(err, "missing " + emb_key);
    const STensor& emb = st.at(emb_key);
    if (emb.dt != kDtBF16 || emb.shape.size() != 2) return fail(err, "invalid embed_tokens");
    cfg_.vocab_size = static_cast<int32_t>(emb.shape[0]);
    cfg_.hidden_size = static_cast<int32_t>(emb.shape[1]);
    cfg_.has_final_norm = st.has("model.norm.weight");

    // count layers
    int32_t layers = 0;
    while (st.has("model.layers." + std::to_string(layers) + ".input_layernorm.weight")) ++layers;
    if (layers <= 0) return fail(err, "no model.layers.*");
    if (meta_layers > 0 && layers != meta_layers) return fail(err, "layer count mismatch");
    cfg_.num_hidden_layers = layers;

    // layer 0 dims
    auto lk = [&](int32_t i, const std::string& k) {
        return "model.layers." + std::to_string(i) + "." + k;
    };
    const std::string l0 = lk(0, "");
    const std::vector<std::string> req = {
        l0 + "self_attn.q_norm.weight", l0 + "self_attn.k_norm.weight",
        l0 + "self_attn.q_proj.weight", l0 + "self_attn.k_proj.weight",
        l0 + "self_attn.v_proj.weight", l0 + "self_attn.o_proj.weight",
        l0 + "mlp.gate_proj.weight", l0 + "mlp.up_proj.weight", l0 + "mlp.down_proj.weight",
        l0 + "self_attn.q_proj.comfy_quant",
    };
    for (const auto& r : req) if (!st.has(r)) return fail(err, "missing layer0 key: " + r);
    cfg_.head_dim = static_cast<int32_t>(st.at(l0 + "self_attn.q_norm.weight").shape[0]);
    cfg_.q_dim = static_cast<int32_t>(st.at(l0 + "self_attn.q_proj.weight").shape[0]);
    cfg_.kv_dim = static_cast<int32_t>(st.at(l0 + "self_attn.k_proj.weight").shape[0]);
    cfg_.intermediate_size = static_cast<int32_t>(st.at(l0 + "mlp.gate_proj.weight").shape[0]);
    if (cfg_.head_dim <= 0 || (cfg_.q_dim % cfg_.head_dim) != 0 || (cfg_.kv_dim % cfg_.head_dim) != 0)
        return fail(err, "q/kv_dim not divisible by head_dim");
    cfg_.num_heads = cfg_.q_dim / cfg_.head_dim;
    cfg_.num_kv_heads = cfg_.kv_dim / cfg_.head_dim;

    // quant spec from comfy_quant (uint8 JSON)
    {
        const std::string qjson = st.read_utf8_tensor(l0 + "self_attn.q_proj.comfy_quant");
        if (forbidden_quant(qjson)) return fail(err, "forbidden comfy_quant");
        size_t p = 0;
        if (find_key(qjson, "format", p) && p < qjson.size() && qjson[p] == '"') {
            ++p;
            while (p < qjson.size() && qjson[p] != '"') { p++; }  // value not needed beyond format check
        }
        // require int8_tensorwise convrot (xuan policy); parse groupsize from json
        if (qjson.find("int8_tensorwise") == std::string::npos ||
            qjson.find("convrot") == std::string::npos) {
            return fail(err, "expected int8_tensorwise convrot comfy_quant: " + qjson);
        }
        // phase 26: real MiniMax-H3 TE comfy_quant is
        //   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
        // The ConvRot rotation is the *regular* Hadamard matrix (comfy-kitchen
        // _build_hadamard: h4 kron h4 ... / sqrt(gs)), NOT the Sylvester/Walsh
        // butterfly the prototype used (fixed in sycl_kernels.cpp). Parse gs.
        double gsd = 256.0;
        size_t gp = 0;
        if (find_key(qjson, "convrot_groupsize", gp)) gsd = std::strtod(qjson.c_str() + gp, nullptr);
        cfg_.convrot_groupsize = static_cast<int32_t>(gsd);
        if (cfg_.convrot_groupsize != 64 && cfg_.convrot_groupsize != 256)
            return fail(err, "unsupported convrot_groupsize: " + std::to_string(cfg_.convrot_groupsize));
        // all layers must use the same quant spec / have their comfy_quant present
        for (int32_t i = 1; i < layers; ++i) {
            for (const char* qk : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                   "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
                const std::string kk = lk(i, std::string(qk) + ".comfy_quant");
                if (!st.has(kk)) return fail(err, "missing " + kk);
                const std::string qj = st.read_utf8_tensor(kk);
                if (qj.find("int8_tensorwise") == std::string::npos || qj.find("convrot") == std::string::npos ||
                    qj.find(std::to_string(cfg_.convrot_groupsize)) == std::string::npos)
                    return fail(err, "mixed/invalid comfy_quant at " + kk + ": " + qj);
            }
        }
        // q_proj.weight must be int8 [q_dim, hidden] (I8) and its weight_scale f32 [q_dim,1]
        const STensor& qw0 = st.at(l0 + "self_attn.q_proj.weight");
        if (qw0.dt != kDtI8 || qw0.shape.size() != 2 || qw0.shape[1] != cfg_.hidden_size)
            return fail(err, "q_proj.weight must be int8 [q_dim, hidden]");
        if (!st.has(l0 + "self_attn.q_proj.weight_scale")) return fail(err, "missing weight_scale");
    }
    cfg_.rope_theta = 5000000.0f;
    cfg_.mrope_section = {24, 20, 20};

    mmap_used_ = st.mapped();  // phase 36: true when read-only mmap is active
    probed_ = true;
    return true;
}

// phase 36: CPU-only validation helper — read a tensor payload via the same
// mmap/pread SafetensorsView used by open_and_probe().  Never used by encode().
bool Qwen3VLEncoderXpu::read_tensor_bytes(const std::string& key, std::vector<uint8_t>& out) const {
    out.clear();
    if (path_.empty()) return false;
    SafetensorsView st;
    std::string e;
    if (!st.open(path_, &e)) return false;
    if (!st.has(key)) return false;
    const STensor& t = st.at(key);
    out.resize(t.nbytes);
    if (t.nbytes && !st.read_at(t.off, t.nbytes, out.data())) { out.clear(); return false; }
    return true;
}

size_t Qwen3VLEncoderXpu::plan_device_bytes(int32_t max_seq_len) const {
    if (!probed_) return 0;
    const Qwen3VLConfig& c = cfg_;
    // phase 26: exact accounting of the stage() layout (every sub-allocation
    // 256-byte aligned inside ONE device buffer):
    //   embed [vocab,hidden] bf16
    //   per layer (x50): input_ln, post_attn_ln [hidden] bf16; q_norm, k_norm
    //     [head_dim] bf16; 7 x (int8 weight [N,K] + f32 weight_scale [N])
    //   activations (one reused fp32 set, max_seq): hidden_f32, norm_buf,
    //     quant_a, quant_scale, q/k/v/attn_out/proj_out/mlp_gate/mlp_up (fp32),
    //     mlp_act (bf16 legacy), token_ids, pos, rope cos/sin, attn workspace
    size_t bytes = 0;
    auto al = [&](size_t n) { bytes = (bytes + 255) & ~size_t(255); bytes += n; };
    // phase 37: largest single ConvRot matrix (xmx bf16 mirror scratch)
    const size_t max_nk = std::max({static_cast<size_t>(c.q_dim) * c.hidden_size,
                                    static_cast<size_t>(c.hidden_size) * c.q_dim,
                                    static_cast<size_t>(c.intermediate_size) * c.hidden_size,
                                    static_cast<size_t>(c.hidden_size) * c.intermediate_size});
    al(static_cast<size_t>(c.vocab_size) * c.hidden_size * 2);
    for (int32_t i = 0; i < c.num_hidden_layers; ++i) {
        al(static_cast<size_t>(c.hidden_size) * 2);          // input_ln
        al(static_cast<size_t>(c.hidden_size) * 2);          // post_attn_ln
        al(static_cast<size_t>(c.head_dim) * 2);             // q_norm
        al(static_cast<size_t>(c.head_dim) * 2);             // k_norm
        const size_t Ns[7] = {static_cast<size_t>(c.q_dim), static_cast<size_t>(c.kv_dim),
                              static_cast<size_t>(c.kv_dim), static_cast<size_t>(c.hidden_size),
                              static_cast<size_t>(c.intermediate_size),
                              static_cast<size_t>(c.intermediate_size),
                              static_cast<size_t>(c.hidden_size)};
        const size_t Ks[7] = {static_cast<size_t>(c.hidden_size), static_cast<size_t>(c.hidden_size),
                              static_cast<size_t>(c.hidden_size), static_cast<size_t>(c.q_dim),
                              static_cast<size_t>(c.hidden_size), static_cast<size_t>(c.hidden_size),
                              static_cast<size_t>(c.intermediate_size)};
        for (int k = 0; k < 7; ++k) {
            al(Ns[k] * Ks[k]);   // int8 weight
            al(Ns[k] * 4);       // f32 weight_scale
        }
    }
    const size_t S = static_cast<size_t>(max_seq_len);
    al(S * c.hidden_size * 4);                                // hidden_f32
    al(S * c.hidden_size * 2);                                // norm_buf (legacy bf16)
    const size_t maxK = std::max({static_cast<size_t>(c.hidden_size), static_cast<size_t>(c.q_dim),
                                  static_cast<size_t>(c.intermediate_size)});
    al(((S + 127) / 128) * 128 * maxK);                       // quant_a
    al(S * 4);                                                // quant_scale
    al(S * maxK * 4);                                         // arot_f32 (phase 26 gold-faithful path)
    al(S * c.q_dim * 4);                                      // q fp32
    al(S * c.kv_dim * 4);                                     // k fp32
    al(S * c.kv_dim * 4);                                     // v fp32
    al(S * c.q_dim * 4);                                      // attn_out fp32
    al(S * c.hidden_size * 4);                                // proj_out fp32
    al(S * c.intermediate_size * 4);                          // mlp_gate fp32
    al(S * c.intermediate_size * 4);                          // mlp_up fp32
    al(S * c.intermediate_size * 2);                          // mlp_act (legacy bf16)
    al(S * 4);                                                // token_ids
    al(3 * S * 8);                                            // pos_ids_3xs
    al(S * (c.head_dim / 2) * 4);                             // rope_cos
    al(S * (c.head_dim / 2) * 4);                             // rope_sin
    al(32ull * 1024 * 1024);                                  // attn_workspace
    // phase 37: XMX fast-path scratch — RESERVED ALWAYS so the plan is
    // mode-independent (untouched by scalar/ILP modes; see RuntimeBuffers):
    //   acc union 48 MiB + bf16 mirror of ONE weight matrix + bf16 mirror of
    //   the activations (rows padded to 32). Delta: +598 MiB (+0.584 GiB).
    al(static_cast<size_t>(xmx::kAccScratchBytes));           // tile accumulators
    al(max_nk * 2);                                           // w bf16 mirror
    al((((S + 31) / 32) * 32) * maxK * 2);                    // a bf16 mirror
    return (bytes + 255) & ~255;
}

bool Qwen3VLEncoderXpu::stage(queue& q, void* device_buffer, size_t device_bytes,
                              std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (!device_buffer || device_bytes < plan_device_bytes(cfg_.max_seq_len))
        return fail(err, "device buffer too small");
    // phase 26: real sub-allocator + single device copy of every weight tensor.
    // All views are offsets inside the caller's ONE device buffer; weights are
    // copied once through a small pinned staging chunk (64 MiB) so host RAM
    // stays tiny (the mmap file is read in place, no full host copy).
    SafetensorsView st;
    if (!st.open(path_, err)) return false;
    const Qwen3VLConfig& c = cfg_;
    uint8_t* base = static_cast<uint8_t*>(device_buffer);
    const size_t total = device_bytes;
    size_t off = 0;
    auto al = [&](size_t n) -> void* {
        off = (off + 255) & ~size_t(255);
        if (off + n > total) return nullptr;
        void* p = base + off;
        off += n;
        return p;
    };

    // pinned staging chunk (one allocation, reused per tensor)
    const size_t kChunk = 64ull * 1024 * 1024;
    // (non-template form so both real SYCL and the superbuild host stub compile)
    uint8_t* stage_buf = static_cast<uint8_t*>(sycl::malloc_host(kChunk, q));
    if (!stage_buf) return fail(err, "malloc_host staging failed");
    auto copy_tensor = [&](const std::string& key, void* dst, size_t nbytes, size_t elem_bytes) -> bool {
        const STensor& t = st.at(key);
        if (t.nbytes < nbytes) return false;  // phase 36: bounds guard
        size_t done = 0;
        while (done < nbytes) {
            const size_t n = std::min(kChunk, nbytes - done);
            // phase 36: read the payload slice (mmap memcpy or pread fallback)
            // into the pinned staging chunk, then copy to the device.
            if (!st.read_at(t.off + done, n, stage_buf)) return false;
            q.memcpy(static_cast<uint8_t*>(dst) + done, stage_buf, n);
            q.wait();
            done += n;
        }
        (void)elem_bytes;
        return true;
    };
    bool read_failed_ = false;  // phase 36: payload read (mmap/pread) failure flag

    RuntimeBuffers rb{};
    // embed_tokens bf16 [vocab, hidden]
    {
        const STensor& e = st.at("model.embed_tokens.weight");
        if (e.dt != kDtBF16) return fail(err, "embed_tokens must be BF16");
        const size_t nb = static_cast<size_t>(c.vocab_size) * c.hidden_size * 2;
        void* p = al(nb);
        if (!p) { sycl::free(stage_buf, q); return fail(err, "device buffer overflow (embed)"); }
        if (!copy_tensor("model.embed_tokens.weight", p, nb, 2)) {
            sycl::free(stage_buf, q);
            return fail(err, "stage: embed payload read failed");
        }
        rb.embed_tokens = static_cast<const __hip_bfloat16*>(p);
    }
    // per-layer weights
    rb.input_ln_w.resize(c.num_hidden_layers);
    rb.post_attn_ln_w.resize(c.num_hidden_layers);
    rb.q_norm_w.resize(c.num_hidden_layers);
    rb.k_norm_w.resize(c.num_hidden_layers);
    rb.q_proj.resize(c.num_hidden_layers); rb.k_proj.resize(c.num_hidden_layers);
    rb.v_proj.resize(c.num_hidden_layers); rb.o_proj.resize(c.num_hidden_layers);
    rb.gate_proj.resize(c.num_hidden_layers); rb.up_proj.resize(c.num_hidden_layers);
    rb.down_proj.resize(c.num_hidden_layers);
    auto lk = [&](int32_t i, const std::string& k) {
        return "model.layers." + std::to_string(i) + "." + k;
    };
    auto stage_norm = [&](int32_t i, const std::string& k, size_t n) -> const __hip_bfloat16* {
        void* p = al(n * 2);
        if (!p) { read_failed_ = true; return nullptr; }  // overflow or read failure
        if (!copy_tensor(lk(i, k), p, n * 2, 2)) { read_failed_ = true; return nullptr; }
        return static_cast<const __hip_bfloat16*>(p);
    };
    auto stage_qw = [&](int32_t i, const std::string& k, int32_t N, int32_t K, QuantWeightView& w) -> bool {
        void* pq = al(static_cast<size_t>(N) * K * 1);
        void* ps = al(static_cast<size_t>(N) * 4);
        if (!pq || !ps) return false;
        if (!copy_tensor(lk(i, k + ".weight"), pq, static_cast<size_t>(N) * K, 1)) { read_failed_ = true; return false; }
        // weight_scale is [N, 1] f32 in the file; store contiguous f32 [N]
        {
            const STensor& t = st.at(lk(i, k + ".weight_scale"));
            if (t.dt != kDtF32 || t.numel() != static_cast<size_t>(N)) return false;
            if (!copy_tensor(lk(i, k + ".weight_scale"), ps, static_cast<size_t>(N) * 4, 4)) { read_failed_ = true; return false; }
        }
        w.qweight = static_cast<const int8_t*>(pq);
        w.w_scale = static_cast<const float*>(ps);
        w.N = N; w.K = K;
        return true;
    };
    bool ok = true;
    for (int32_t i = 0; i < c.num_hidden_layers && ok; ++i) {
        rb.input_ln_w[i] = stage_norm(i, "input_layernorm.weight", c.hidden_size);
        rb.post_attn_ln_w[i] = stage_norm(i, "post_attention_layernorm.weight", c.hidden_size);
        rb.q_norm_w[i] = stage_norm(i, "self_attn.q_norm.weight", c.head_dim);
        rb.k_norm_w[i] = stage_norm(i, "self_attn.k_norm.weight", c.head_dim);
        ok = rb.input_ln_w[i] && rb.post_attn_ln_w[i] && rb.q_norm_w[i] && rb.k_norm_w[i];
        ok = ok && stage_qw(i, "self_attn.q_proj", c.q_dim, c.hidden_size, rb.q_proj[i]);
        ok = ok && stage_qw(i, "self_attn.k_proj", c.kv_dim, c.hidden_size, rb.k_proj[i]);
        ok = ok && stage_qw(i, "self_attn.v_proj", c.kv_dim, c.hidden_size, rb.v_proj[i]);
        ok = ok && stage_qw(i, "self_attn.o_proj", c.hidden_size, c.q_dim, rb.o_proj[i]);
        ok = ok && stage_qw(i, "mlp.gate_proj", c.intermediate_size, c.hidden_size, rb.gate_proj[i]);
        ok = ok && stage_qw(i, "mlp.up_proj", c.intermediate_size, c.hidden_size, rb.up_proj[i]);
        ok = ok && stage_qw(i, "mlp.down_proj", c.hidden_size, c.intermediate_size, rb.down_proj[i]);
        if (read_failed_) { sycl::free(stage_buf, q); return fail(err, "stage: payload read failed at layer " + std::to_string(i)); }
    }
    if (!ok) { sycl::free(stage_buf, q); return fail(err, "device buffer overflow (weights)"); }


    // activations (one reused set; max_seq_len = cfg_.max_seq_len)
    const size_t S = static_cast<size_t>(c.max_seq_len);
    // phase 37: xmx fast-path scratch sizes (reserved always, see plan_device_bytes)
    const size_t max_nk = std::max({static_cast<size_t>(c.q_dim) * c.hidden_size,
                                    static_cast<size_t>(c.hidden_size) * c.q_dim,
                                    static_cast<size_t>(c.intermediate_size) * c.hidden_size,
                                    static_cast<size_t>(c.hidden_size) * c.intermediate_size});
    const size_t maxKsz = std::max({static_cast<size_t>(c.hidden_size),
                                    static_cast<size_t>(c.q_dim),
                                    static_cast<size_t>(c.intermediate_size)});
    auto alloc_act = [&](size_t n) -> void* {
        void* p = al(n);
        return p;
    };
    rb.hidden_f32 = static_cast<float*>(alloc_act(S * c.hidden_size * 4));
    rb.norm_buf = static_cast<__hip_bfloat16*>(alloc_act(S * c.hidden_size * 2));
    rb.quant_a = static_cast<int8_t*>(alloc_act(((S + 127) / 128) * 128 *
                                                std::max({static_cast<size_t>(c.hidden_size),
                                                          static_cast<size_t>(c.q_dim),
                                                          static_cast<size_t>(c.intermediate_size)})));
    rb.quant_scale = static_cast<float*>(alloc_act(S * 4));
    rb.arot_f32 = static_cast<float*>(alloc_act(S * std::max({static_cast<size_t>(c.hidden_size),
                                                               static_cast<size_t>(c.q_dim),
                                                               static_cast<size_t>(c.intermediate_size)}) * 4));
    // phase 26: fp32 activation stream (the gold computes the TE in fp32)
    rb.q = static_cast<float*>(alloc_act(S * c.q_dim * 4));
    rb.k = static_cast<float*>(alloc_act(S * c.kv_dim * 4));
    rb.v = static_cast<float*>(alloc_act(S * c.kv_dim * 4));
    rb.attn_out = static_cast<float*>(alloc_act(S * c.q_dim * 4));
    rb.proj_out = static_cast<float*>(alloc_act(S * c.hidden_size * 4));
    rb.mlp_gate = static_cast<float*>(alloc_act(S * c.intermediate_size * 4));
    rb.mlp_up = static_cast<float*>(alloc_act(S * c.intermediate_size * 4));
    rb.mlp_act = static_cast<__hip_bfloat16*>(alloc_act(S * c.intermediate_size * 2));
    rb.token_ids = static_cast<int32_t*>(alloc_act(S * 4));
    rb.pos_ids_3xs = static_cast<int64_t*>(alloc_act(3 * S * 8));
    rb.rope_cos = static_cast<float*>(alloc_act(S * (c.head_dim / 2) * 4));
    rb.rope_sin = static_cast<float*>(alloc_act(S * (c.head_dim / 2) * 4));
    rb.attn_workspace = alloc_act(32ull * 1024 * 1024);
    // phase 37: xmx fast-path scratch (no host copies; written on device only)
    rb.xmx_acc_scratch = alloc_act(static_cast<size_t>(xmx::kAccScratchBytes));
    rb.xmx_w_bf16 = alloc_act(max_nk * 2);
    rb.xmx_a_bf16 = alloc_act((((S + 31) / 32) * 32) * maxKsz * 2);
    if (!rb.hidden_f32 || !rb.norm_buf || !rb.quant_a || !rb.quant_scale || !rb.arot_f32 || !rb.q || !rb.k ||
        !rb.v || !rb.attn_out || !rb.proj_out || !rb.mlp_gate || !rb.mlp_up || !rb.mlp_act ||
        !rb.token_ids || !rb.pos_ids_3xs || !rb.rope_cos || !rb.rope_sin || !rb.attn_workspace ||
        !rb.xmx_acc_scratch || !rb.xmx_w_bf16 || !rb.xmx_a_bf16) {
        sycl::free(stage_buf, q);
        return fail(err, "device buffer overflow (activations)");
    }
    sycl::free(stage_buf, q);
    q.wait();
    rb_ = rb;
    q_ = &q;
    staged_ = true;
    return true;
}

void Qwen3VLEncoderXpu::release() {
    staged_ = false;
    q_ = nullptr;
    rb_ = RuntimeBuffers{};
}

bool Qwen3VLEncoderXpu::encode(const int32_t* token_ids, int32_t S,
                               const int64_t* mrope_pos_3xs,
                               EncodeResult& out, std::string* err) {
    if (!staged_) return fail(err, "not staged");
    if (!rb_.embed_tokens) return fail(err, "device weights not bound");
    const Qwen3VLConfig& c = cfg_;
    const int32_t gs = c.convrot_groupsize;
    if (S <= 0 || S > c.max_seq_len) return fail(err, "S out of range");
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    queue& q = *q_;
    // phase 26 debug: TE_DBG_DUMP=dir dumps layer-0 intermediates (fp32) for parity triage.
    const char* dbg_dir = std::getenv("TE_DBG_DUMP");
    auto dbg_dump = [&](const char* name, const void* dev, size_t nbytes, size_t elem) {
        if (!dbg_dir) return;
        q.wait();
        const size_t n = nbytes / elem;
        std::vector<uint8_t> h(nbytes);
        q.memcpy(h.data(), dev, nbytes);
        q.wait();
        std::string fp = std::string(dbg_dir) + "/" + name + ".bin";
        std::ofstream f(fp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(nbytes));
        (void)n;
    };

    // phase 36: optional vectorised GEMM (bit-identical per-output order) and
    // optional per-op profiler.  Both off by default.
    const char* gv_env = std::getenv("TE_GEMM_VEC");
    const bool gemm_vec = c.use_gemm_vec || (gv_env && gv_env[0] && gv_env[0] != '0');
    const char* mode_env = std::getenv("TE_GEMM_MODE");
    const char* coal_env = std::getenv("TE_GEMM_COAL");
    const bool gemm_coal = coal_env && coal_env[0] && coal_env[0] != '0' && !gemm_vec;
    std::string gmode = (mode_env && mode_env[0]) ? std::string(mode_env)
                       : (gemm_vec ? std::string("vec") : (gemm_coal ? std::string("coal") : std::string("scalar")));
    auto gemm_call = [&](queue& qq, const float* a_f32, const int8_t* w_i8, const float* w_scale,
                         float* y_f32, int32_t M, int32_t N, int32_t K) {
        if (gmode == "vec") { kernels::launch_gemm_f32_i8w_vec(qq, a_f32, w_i8, w_scale, y_f32, M, N, K); return; }
        if (gmode == "coal") {
            qq.memset(y_f32, 0, static_cast<size_t>(M) * N * sizeof(float));
            kernels::launch_gemm_f32_i8w_coal(qq, a_f32, w_i8, w_scale, y_f32, M, N, K);
            return;
        }
        if (gmode == "ilp") { kernels::launch_gemm_f32_i8w_ilp(qq, a_f32, w_i8, w_scale, y_f32, M, N, K); return; }
        if (gmode == "ilp2") { kernels::launch_gemm_f32_i8w_ilp2(qq, a_f32, w_i8, w_scale, y_f32, M, N, K); return; }
        kernels::launch_gemm_f32_i8w(qq, a_f32, w_i8, w_scale, y_f32, M, N, K);
    };

    // phase 37: XMX fast-path modes (EXPERIMENTAL; default scalar = unchanged).
    //   i8scalar : xuan-style w8a8 pipeline (rmsnorm/rotate/swiglu + rowwise
    //              int8 act quant) with the SCALAR int8 GEMM. Parity probes:
    //              measures kappa (see NOTES-IMPL.md) without any XMX risk.
    //              phase 39: real-weights relL2 1.795e-2/1.378e-2/1.391e-2
    //              (S=7/16/30, kappa ~5.3-6.9) -> w8a8 semantics DISQUALIFIED
    //              vs the 5e-3 gate; keep for measurement only.
    //   xmxi8    : same w8a8 pipeline with the int8 joint_matrix GEMM
    //              (in-spec 8x16x32 tiles, exact sint32 accumulation).
    //              phase 39: XFAIL/FAIL-CLOSED — requires TE_XMX_I8_ALLOW=1;
    //              without it the encode runs the GOLD-FAITHFUL scalar path
    //              instead (one-time note records the kappa verdict).
    //   xmxbf16  : gold-faithful fp32 pipeline with the bf16 joint_matrix GEMM
    //              (per-GEMM bf16 mirrors; weights stay int8 in VRAM);
    //              fail-closed -> launch_gemm_f32_i8w (gold-faithful scalar).
    //              phase 39: MEASURED relL2 5.914e-4/5.799e-4/6.307e-4
    //              (S=7/16/30) <= 5e-3 PASS — the recommended fast path.
    //              Default tile 16x16x16 (32x64x32 opt-in: libigc limitation).
    bool i8_allow = false;
    {
        const char* e = std::getenv("TE_XMX_I8_ALLOW");
        i8_allow = e && e[0] && e[0] != '0';
    }
    auto note_once = [](const std::string& msg) {
        static std::map<std::string, bool> seen;
        if (!seen.count(msg)) {
            seen[msg] = true;
            std::fprintf(stderr, "[xmx] %s\n", msg.c_str());
        }
    };
    if (gmode == "xmxi8" && !i8_allow) {
        note_once("xmxi8 gated (TE_XMX_I8_ALLOW=1 required): w8a8 real-weights "
                  "relL2 1.795e-2/1.378e-2/1.391e-2 at S=7/16/30 (kappa ~5.3-6.9 "
                  "vs 5e-3) — running gold-faithful scalar instead");
    }
    const bool w8a8 = (gmode == "xmxi8" && i8_allow) || gmode == "i8scalar";
    // Unified linear dispatcher: in w8a8 modes the activation-prep kernels
    // wrote the rotated activation quantized to rb_.quant_a (row scales in
    // rb_.quant_scale) instead of rb_.arot_f32; the GEMM consumes the matching
    // input set. XMX calls fail-closed to the scalar kernel of the SAME
    // pipeline (never silently switches numeric semantics).
    auto te_linear = [&](const QuantWeightView& wv, float* y_f32,
                         int32_t M, int32_t N, int32_t K) {
        if (!w8a8) {
            if (gmode == "xmxbf16") {
                // mirrors: weight int8->bf16 (exact), activation f32->bf16 (RNE,
                // rows padded to 32 and zeroed). Kept out of the tile loops.
                const int64_t wnum = static_cast<int64_t>(wv.N) * wv.K;
                __hip_bfloat16* wmir = static_cast<__hip_bfloat16*>(rb_.xmx_w_bf16);
                __hip_bfloat16* amir = static_cast<__hip_bfloat16*>(rb_.xmx_a_bf16);
                kernels::launch_i8_to_bf16_mirror(q, wv.qweight, wmir, wnum);
                kernels::launch_f32_to_bf16(q, rb_.arot_f32, amir,
                                            static_cast<int64_t>(S) * K);
                const size_t a_rows_pad = ((static_cast<size_t>(S) + 31) / 32) * 32;
                const size_t pad_elems = (a_rows_pad - static_cast<size_t>(S)) *
                                         static_cast<size_t>(K);
                if (pad_elems)
                    q.memset(amir + static_cast<int64_t>(S) * K, 0, pad_elems * 2);
                std::string xerr;
                const bool okx = xmx::f32i8w_bf16_gemm(
                    q, amir, wmir, wv.w_scale, y_f32, M, N, K,
                    static_cast<int32_t>(a_rows_pad),
                    rb_.xmx_acc_scratch, xmx::kAccScratchBytes, &xerr);
                if (okx) return;
                note_once("xmxbf16 unavailable, gold-faithful scalar GEMM: " + xerr);
                kernels::launch_gemm_f32_i8w(q, rb_.arot_f32, wv.qweight, wv.w_scale,
                                             y_f32, M, N, K);
                return;
            }
            gemm_call(q, rb_.arot_f32, wv.qweight, wv.w_scale, y_f32, M, N, K);
            return;
        }
        // w8a8 pipelines (i8scalar | xmxi8)
        if (gmode == "xmxi8") {
            // quant_a rows are padded to 128 by stage(); tile reads of rows
            // >= S stay inside the buffer (bounded int8) and the unpack masks
            // the stores to m < M.
            const size_t rows_pad128 = ((static_cast<size_t>(S) + 127) / 128) * 128;
            std::string xerr;
            const bool okx = xmx::i8_gemm(
                q, rb_.quant_a, rb_.quant_scale, wv.qweight, wv.w_scale,
                y_f32, M, N, K, static_cast<int32_t>(rows_pad128),
                rb_.xmx_acc_scratch, xmx::kAccScratchBytes, &xerr);
            if (okx) return;
            note_once("xmxi8 unavailable, w8a8 scalar GEMM: " + xerr);
        }
        kernels::launch_gemm_i8_f32(q, rb_.quant_a, rb_.quant_scale, wv.qweight,
                                    wv.w_scale, y_f32, M, N, K);
    };
    // phase 37: activation prep — gold-faithful (rotate to fp32) or w8a8
    // (rotate + rowwise int8 quant, same ConvRot math either way).
    auto prep_rmsnorm_convrot = [&](const float* x, const __hip_bfloat16* w, int32_t K) {
        if (w8a8)
            kernels::launch_rmsnorm_f32_convrot_quant_i8(q, x, w, rb_.quant_a,
                                                         rb_.quant_scale, S, K, gs,
                                                         c.rms_norm_eps, false);
        else
            kernels::launch_rmsnorm_f32_convrot_f32(q, x, w, rb_.arot_f32, S, K, gs,
                                                    c.rms_norm_eps);
    };
    auto prep_convrot_rotate = [&](const float* x, int32_t K) {
        if (w8a8)
            kernels::launch_convrot_quant_i8_f32(q, x, rb_.quant_a, rb_.quant_scale,
                                                 S, K, gs, false);
        else
            kernels::launch_convrot_rotate_f32(q, x, rb_.arot_f32, S, K, gs);
    };
    auto prep_swiglu_convrot = [&](int32_t I) {
        if (w8a8)
            kernels::launch_swiglu_convrot_quant_i8(q, rb_.mlp_gate, rb_.mlp_up,
                                                    rb_.quant_a, rb_.quant_scale,
                                                    S, I, gs, false);
        else
            kernels::launch_swiglu_convrot_f32(q, rb_.mlp_gate, rb_.mlp_up,
                                               rb_.arot_f32, S, I, gs);
    };
    // phase 36: optional per-op profiler (TE_PROFILE=1).  When enabled every
    // op is followed by q.wait() and the elapsed time is accumulated per
    // bucket; the table is printed at the end of encode().  Off by default so
    // the normal path keeps its pipelining.
    const char* prof_env = std::getenv("TE_PROFILE");
    const bool prof = prof_env && prof_env[0] && prof_env[0] != '0';
    struct ProfBuckets {
        double gemm = 0, rmsnorm = 0, attn = 0, rope_qk = 0, swiglu = 0, rotate = 0, resid = 0,
               embed = 0, cos_sin = 0, other = 0, total = 0;
        long gemm_n = 0, rmsnorm_n = 0, attn_n = 0, rope_qk_n = 0, swiglu_n = 0, rotate_n = 0,
             resid_n = 0;
    } pf;
    auto pnow = []() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double prof_last_ = prof ? pnow() : 0.0;
    (void)pf;

    // 1. embed lookup -> hidden [S, hidden] fp32
    q.memcpy(rb_.token_ids, token_ids, S * 4);
    q.wait();
    if (prof) { q.wait(); prof_last_ = pnow(); }
    kernels::launch_embed_lookup_bf16_to_f32(q, rb_.embed_tokens, rb_.token_ids,
                                             rb_.hidden_f32, S, c.vocab_size, c.hidden_size);
    if (prof) { q.wait(); pf.embed += pnow() - prof_last_; prof_last_ = pnow(); }

    // 2. M-RoPE cos/sin. mrope_pos_3xs is a HOST pointer [3,S] int64; stage it
    //    into the device pos_ids_3xs buffer (kernel only sees device pointers).
    //    nullptr -> kernel uses 0..S-1 (correct for text-only prompts: all 3 axes
    //    = position index).
    const int64_t* pos_dev = nullptr;
    if (mrope_pos_3xs) {
        q.memcpy(rb_.pos_ids_3xs, mrope_pos_3xs, 3 * S * 8);
        q.wait();
        pos_dev = rb_.pos_ids_3xs;
    }
    if (prof) { q.wait(); prof_last_ = pnow(); }
    kernels::launch_build_mrope_cos_sin_f32(q, pos_dev,
                                            rb_.rope_cos, rb_.rope_sin,
                                            S, c.head_dim, c.rope_theta,
                                            c.mrope_section[0], c.mrope_section[1],
                                            c.mrope_section[2], true);
    if (prof) { q.wait(); pf.cos_sin += pnow() - prof_last_; prof_last_ = pnow(); }

    // 3. 50 LM layers, fp32 hidden stream (mirrors ComfyUI gold):
    //    input_layernorm -> ConvRot quant -> Q/K/V gemm ->
    //    QK RMSNorm + M-RoPE -> GQA causal attn -> o_proj (convrot quant + gemm) ->
    //    residual -> post_attn_layernorm -> convrot quant -> gate/up gemm ->
    //    swiglu+convrot+quant -> down_proj gemm -> residual.
    const int32_t n_layers = (stop_after_layer == -2) ? 0 : c.num_hidden_layers;  // -2: embed only (debug)
    const double t_enc_ref_ = prof ? pnow() : 0.0;  // phase 36 profiler reference
    // phase 26: GOLD-FAITHFUL numeric path.  ComfyUI int8_tensorwise has
    // quantize_input=False -> the gold dequantises the int8 ConvRot weight to
    // fp32 and runs an fp32 linear (no activation int8 quant).  Algebraically:
    //   y = x @ dequant(W)^T = (x @ H) @ (int8 qweight)^T * w_scale
    // so we rotate the fp32 activation (regular Hadamard, groupsize 256) and
    // dot it against the int8 weight in fp32.  (The old xuan-style int8
    // activation-quant path differs from the gold by ~2.6e-3 on q_proj output.)
    for (int32_t l = 0; l < n_layers; ++l) {
        if (prof) { q.wait(); prof_last_ = pnow(); }
        prep_rmsnorm_convrot(rb_.hidden_f32, rb_.input_ln_w[l], c.hidden_size);
        if (prof) { q.wait(); pf.rmsnorm += pnow() - prof_last_; pf.rmsnorm_n++; prof_last_ = pnow(); }
        te_linear(rb_.q_proj[l], rb_.q, S, c.q_dim, c.hidden_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        te_linear(rb_.k_proj[l], rb_.k, S, c.kv_dim, c.hidden_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        te_linear(rb_.v_proj[l], rb_.v, S, c.kv_dim, c.hidden_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        if (l == 0) {
            dbg_dump("d_hidden_after_embed", rb_.hidden_f32, static_cast<size_t>(S) * c.hidden_size * 4, 4);
            dbg_dump("d_arot", rb_.arot_f32, static_cast<size_t>(S) * c.hidden_size * 4, 4);
            dbg_dump("d_q", rb_.q, static_cast<size_t>(S) * c.q_dim * 4, 4);
            dbg_dump("d_k", rb_.k, static_cast<size_t>(S) * c.kv_dim * 4, 4);
            dbg_dump("d_v", rb_.v, static_cast<size_t>(S) * c.kv_dim * 4, 4);
            dbg_dump("d_rope_cos", rb_.rope_cos, static_cast<size_t>(S) * (c.head_dim / 2) * 4, 4);
            dbg_dump("d_rope_sin", rb_.rope_sin, static_cast<size_t>(S) * (c.head_dim / 2) * 4, 4);
        }
        // QK RMSNorm + M-RoPE (per head, in place)
        if (prof) { q.wait(); prof_last_ = pnow(); }
        kernels::launch_qk_rmsnorm_mrope_f32(q, rb_.q, rb_.k,
                                             rb_.q_norm_w[l], rb_.k_norm_w[l],
                                             rb_.rope_cos, rb_.rope_sin,
                                             S, c.num_heads, c.num_kv_heads, c.head_dim,
                                             c.rms_norm_eps);
        if (prof) { q.wait(); pf.rope_qk += pnow() - prof_last_; pf.rope_qk_n++; prof_last_ = pnow(); }
        // GQA causal attention (fp32)
        kernels::launch_gqa_causal_attn_f32(q, rb_.q, rb_.k, rb_.v, rb_.attn_out,
                                            S, c.num_heads, c.num_kv_heads, c.head_dim,
                                            attn_scale, true);
        if (prof) { q.wait(); pf.attn += pnow() - prof_last_; pf.attn_n++; prof_last_ = pnow(); }
        if (l == 0) dbg_dump("d_attn_out", rb_.attn_out, static_cast<size_t>(S) * c.q_dim * 4, 4);
        // o_proj: attn_out fp32 -> rotate/quant -> gemm -> proj_out
        prep_convrot_rotate(rb_.attn_out, c.q_dim);
        if (prof) { q.wait(); pf.rotate += pnow() - prof_last_; pf.rotate_n++; prof_last_ = pnow(); }
        te_linear(rb_.o_proj[l], rb_.proj_out, S, c.hidden_size, c.q_dim);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        kernels::launch_residual_add_f32(q, rb_.hidden_f32, rb_.proj_out, S, c.hidden_size);
        if (prof) { q.wait(); pf.resid += pnow() - prof_last_; pf.resid_n++; prof_last_ = pnow(); }
        if (l == 0) {
            dbg_dump("d_proj_out_attn", rb_.proj_out, static_cast<size_t>(S) * c.hidden_size * 4, 4);
            dbg_dump("d_hidden_after_attn_res", rb_.hidden_f32, static_cast<size_t>(S) * c.hidden_size * 4, 4);
        }

        // post-attn layernorm -> rotate/quant -> gate/up gemm
        prep_rmsnorm_convrot(rb_.hidden_f32, rb_.post_attn_ln_w[l], c.hidden_size);
        if (prof) { q.wait(); pf.rmsnorm += pnow() - prof_last_; pf.rmsnorm_n++; prof_last_ = pnow(); }
        te_linear(rb_.gate_proj[l], rb_.mlp_gate, S, c.intermediate_size, c.hidden_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        te_linear(rb_.up_proj[l], rb_.mlp_up, S, c.intermediate_size, c.hidden_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        if (l == 0) {
            dbg_dump("d_mlp_gate", rb_.mlp_gate, static_cast<size_t>(S) * c.intermediate_size * 4, 4);
            dbg_dump("d_mlp_up", rb_.mlp_up, static_cast<size_t>(S) * c.intermediate_size * 4, 4);
        }
        // swiglu -> rotate/quant -> down_proj gemm -> residual
        prep_swiglu_convrot(c.intermediate_size);
        if (prof) { q.wait(); pf.swiglu += pnow() - prof_last_; pf.swiglu_n++; prof_last_ = pnow(); }
        te_linear(rb_.down_proj[l], rb_.proj_out, S, c.hidden_size, c.intermediate_size);
        if (prof) { q.wait(); pf.gemm += pnow() - prof_last_; pf.gemm_n++; prof_last_ = pnow(); }
        kernels::launch_residual_add_f32(q, rb_.hidden_f32, rb_.proj_out, S, c.hidden_size);
        if (prof) { q.wait(); pf.resid += pnow() - prof_last_; pf.resid_n++; prof_last_ = pnow(); }
        if (stop_after_layer == l) break;
    }

    // final hidden -> bf16 on host (matches xuan EncodeResult) AND fp32 host
    // (phase 26: gold is fp32 — compare fp32-to-fp32 for the parity number).
    const size_t total = static_cast<size_t>(S) * c.hidden_size;
    // phase 26: drain the queue BEFORE host-visible copies; the host std::vector
    // pointers are not USM, so we copy only after the device work is complete.
    kernels::launch_f32_to_bf16(q, rb_.hidden_f32, rb_.norm_buf, total);  // bf16 copy via the (legacy) norm_buf
    q.wait();
    out.hidden_f32.resize(total);
    q.memcpy(out.hidden_f32.data(), rb_.hidden_f32, total * 4);
    out.hidden_bf16.resize(total);
    q.memcpy(out.hidden_bf16.data(), rb_.norm_buf, total * 2);
    q.wait();
    if (prof) {
        const double sum = pf.gemm + pf.rmsnorm + pf.attn + pf.rope_qk + pf.swiglu + pf.rotate + pf.resid;
        const double enc_total = pnow() - t_enc_ref_;
        std::fprintf(stderr,
            "[prof] S=%d layers=%d  gemm=%.3f s (%ld calls)  rmsnorm=%.3f (%ld)  attn=%.3f (%ld)  "
            "rope_qk=%.3f (%ld)  swiglu=%.3f (%ld)  rotate=%.3f (%ld)  resid=%.3f (%ld)\n"
            "[prof] embed=%.3f  cos_sin=%.3f  sum=%.3f s  (encode total %.3f s, overhead=%.3f s)\n",
            S, n_layers, pf.gemm, pf.gemm_n, pf.rmsnorm, pf.rmsnorm_n, pf.attn, pf.attn_n,
            pf.rope_qk, pf.rope_qk_n, pf.swiglu, pf.swiglu_n, pf.rotate, pf.rotate_n,
            pf.resid, pf.resid_n, pf.embed, pf.cos_sin, sum, enc_total,
            enc_total - sum - pf.embed - pf.cos_sin);
    }
    out.seq_len = S;
    out.hidden_size = c.hidden_size;
    return true;
}

}  // namespace xpu_qwen3vl
