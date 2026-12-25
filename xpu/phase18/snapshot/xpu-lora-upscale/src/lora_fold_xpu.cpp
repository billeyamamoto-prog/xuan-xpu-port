// lora_fold_xpu.cpp — xuan-XPU LoRA / Turbo 4-step fold host driver.
//
// Mirrors xuan src/models/h3/h3_lora_fold.* (Apache-2.0):
//   H3LoRAFolder::fold_targets_inplace: dequant INT8 ConvRot W [N,K] (btiled,
//   per-row scale, already Hadamard-rotated) -> FP32 -> add (alpha/rank)*(B@A)
//   LoRA delta -> Hadamard ConvRot -> quant -> pack btiled INT8, all in-place
//   on GPU. Multi-LoRA: dequant once, accumulate all deltas in FP32, requant
//   once. strength == 0 short-circuits (0 ms). BF16 weights also supported.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ compiler / Arc B70 here, so
// NOT compiled. stage/fold are compile-checked skeletons; fill in sub-allocator
// + per-tensor q.memcpy on B70 with oneAPI DPC++ 2026.2 (BUILD.md). Host-side
// probe/spec matching is standard C++20 and compiles standalone.
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no overcommit; existing DiT /
// dense/p10 paths untouched (fallback only).
#include "lora_fold_xpu.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <unordered_map>
#include <fstream>
#include <memory>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_lora_upscale {
namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

// ---------- minimal safetensors mmap reader (host, pure CPU) ----------
struct STensor {
    int dt = -1;            // 0=F32,1=F16,2=BF16,4=I8,5=U8
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
};

int8_t dtype_code(const std::string& dt);
size_t dtype_size(int8_t dt);

class SafetensorsView {
public:
    SafetensorsView() = default;
    ~SafetensorsView() { close(); }
    SafetensorsView(const SafetensorsView&) = delete;
    SafetensorsView& operator=(const SafetensorsView&) = delete;

    bool open(const std::string& path, std::string* err) {
        close();
        std::ifstream fs(path, std::ios::binary | std::ios::ate);
        if (!fs) return fail(err, "cannot open: " + path);
        size_t fsize = static_cast<size_t>(fs.tellg());
        fs.seekg(0);
        buf_.resize(fsize);
        if (!fs.read(reinterpret_cast<char*>(buf_.data()), fsize)) {
            return fail(err, "read failed: " + path);
        }
        if (fsize < 10) return fail(err, "file too small: " + path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize) return fail(err, "bad header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), hlen);
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(header_, err);
    }
    void close() { buf_.clear(); data_base_ = nullptr; tensors_.clear(); metadata_.clear(); }
    bool has(const std::string& k) const { return tensors_.count(k); }
    const STensor& at(const std::string& k) const { return tensors_.at(k); }
    const std::vector<std::string>& keys() const { return order_; }
    const std::vector<std::pair<std::string, std::string>>& metadata() const { return metadata_; }
    std::string read_utf8_tensor(const std::string& k) const {
        const auto& t = at(k);
        return std::string(reinterpret_cast<const char*>(t.data), t.nbytes);
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg; return false;
    }
    static size_t ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = json_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') { ++i; if (i < s.size()) out.push_back(s[i]); }
            else out.push_back(s[i]);
            ++i;
        }
        return i < s.size();
    }
    static size_t json_ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    bool parse_header(const std::string& s, std::string* err) {
        size_t i = json_ws(s, 0);
        if (i >= s.size() || s[i] != '{') return fail(err, "header not object");
        ++i;
        while (true) {
            i = json_ws(s, i);
            if (i < s.size() && s[i] == '}') return true;
            std::string key;
            if (!pstr(s, i, key)) return fail(err, "bad key");
            i = json_ws(s, i + 1);
            if (i >= s.size() || s[i] != ':') return fail(err, "expected ':'");
            i = json_ws(s, i + 1);
            if (i < s.size() && s[i] == '{') {
                // object value (metadata)
                ++i;
                while (true) {
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string mk, mv;
                    if (!pstr(s, i, mk)) return false;
                    i = json_ws(s, i + 1);
                    if (i >= s.size() || s[i] != ':') return false;
                    size_t i2 = i + 1;
                    if (!pstr(s, i2, mv)) return false;
                    metadata_.emplace_back(mk, mv);
                    i = json_ws(s, i + 1);
                    if (i < s.size() && s[i] == ',') ++i;
                }
            } else {
                STensor t;
                int64_t off0 = 0, off1 = 0;
                while (true) {
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string fk, fv;
                    if (!pstr(s, i, fk)) return false;
                    i = json_ws(s, i + 1);
                    if (i >= s.size() || s[i] != ':') return false;
                    i = json_ws(s, i + 1);
                    if (fk == "dtype") {
                        if (!pstr(s, i, fv)) return false;
                        t.dt = dtype_code(fv);
                    } else if (fk == "shape") {
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        while (true) {
                            i = json_ws(s, i);
                            if (i < s.size() && s[i] == ']') { ++i; break; }
                            t.shape.push_back(static_cast<int64_t>(std::strtoll(s.c_str() + i, nullptr, 10)));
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
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                size_t elems = 1;
                for (int64_t d : t.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
                t.nbytes = elems * dtype_size(t.dt);
                if (off1 < off0 || off1 - off0 != static_cast<int64_t>(t.nbytes)) {
                    return fail(err, "data_offsets mismatch for " + key);
                }
                t.data = data_base_ + off0;
                order_.push_back(key);
                tensors_.emplace(key, std::move(t));
            }
            i = json_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            else if (i < s.size() && s[i] == '}') return true;
        }
        return true;
    }

    std::vector<uint8_t> buf_;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::vector<std::pair<std::string, std::string>> metadata_;
    std::unordered_map<std::string, STensor> tensors_;  // phase 16: map (count/at/emplace used)
};

int8_t dtype_code(const std::string& dt) {
    if (dt == "F32") return 0;
    if (dt == "F16") return 1;
    if (dt == "BF16") return 2;
    if (dt == "I8") return 4;
    if (dt == "U8") return 5;
    return -1;
}
size_t dtype_size(int8_t dt) {
    switch (dt) {
        case 0: return 4; case 1: return 2; case 2: return 2;
        case 3: return 8; case 4: return 1; case 5: return 1;
        default: return 0;
    }
}

}  // namespace

// ===========================================================================
// LoRAFolderXpu
// ===========================================================================
bool LoRAFolderXpu::probe_dit_targets(const std::string& path, int32_t num_layers,
                                      std::vector<H3BlockFoldTargets>& blocks,
                                      std::string* err) {
    probed_ = false;
    blocks.clear();
    SafetensorsView st;
    if (!st.open(path, err)) return false;

    // xuan key prefixes: diffusion_model.<prefix> / model.diffusion_model.<prefix> /
    // transformer.<prefix> / <prefix>.  Per layer: qkv_proj, out_proj, fc1, fc2.
    const std::vector<std::string> prefixes = {
        "diffusion_model.", "model.diffusion_model.", "transformer.", ""
    };
    std::string active_prefix;
    for (const auto& p : prefixes) {
        if (st.has(p + "blocks.0.attn.qkv_proj.weight")) {
            active_prefix = p;
            break;
        }
    }
    if (active_prefix.empty()) {
        // try first layer-0 key present
        for (const auto& p : prefixes) {
            if (st.has(p + "attn.qkv_proj.weight")) { active_prefix = p; break; }
        }
    }
    if (active_prefix.empty()) {
        return fail(err, "no DiT qkv_proj weight found with any prefix");
    }

    const std::string lpre = "blocks.";
    for (int32_t l = 0; l < num_layers; ++l) {
        H3BlockFoldTargets bt;
        bt.layer_idx = l;
        const std::string base = active_prefix + lpre + std::to_string(l) + ".";
        auto try_target = [&](LoRALinearTarget& tgt, const std::string& suffix) {
            const std::string wkey = base + suffix + ".weight";
            if (!st.has(wkey)) return false;
            const auto& w = st.at(wkey);
            if (w.dt != 4 || w.shape.size() != 2) return false;
            tgt.N = static_cast<int32_t>(w.shape[0]);
            tgt.K = static_cast<int32_t>(w.shape[1]);
            // device pointers filled at stage() time; here we record metadata.
            return true;
        };
        bool any = false;
        if (try_target(bt.linears[0], "attn.qkv_proj")) any = true;
        if (try_target(bt.linears[1], "attn.out_proj")) any = true;
        if (try_target(bt.linears[2], "mlp.fc1")) any = true;
        if (try_target(bt.linears[3], "mlp.fc2")) any = true;
        if (any) blocks.push_back(std::move(bt));
    }
    if (blocks.empty()) {
        return fail(err, "no DiT block targets matched any layer");
    }
    probed_ = true;
    return true;
}

bool LoRAFolderXpu::fold_inplace(queue& q,
                                 const std::vector<LoRALinearTarget>& targets,
                                 float strength,
                                 queue& stream,
                                 std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (targets.empty() || strength == 0.0f) return true;  // short-circuit
    // TODO(B70): implement dequant->unrotate->accumulate->requant->pack btiled
    // as SYCL kernels (item 31 fusion kernels can be reused). Skeleton returns
    // not-implemented so the pipeline flow can be tested without GPU.
    return fail(err, "fold_inplace: device kernels not implemented on this host");
}

bool LoRAFolderXpu::fold_single_block(queue& q,
                                      const H3BlockFoldTargets& block,
                                      float strength,
                                      queue& stream,
                                      std::string* err) {
    if (!probed_) return fail(err, "not probed");
    if (strength == 0.0f) return true;
    return fail(err, "fold_single_block: device kernels not implemented on this host");
}

void LoRAFolderXpu::release() { probed_ = false; }

}  // namespace xpu_lora_upscale
