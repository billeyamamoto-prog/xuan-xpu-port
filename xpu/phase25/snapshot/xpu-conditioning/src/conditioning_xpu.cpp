// conditioning_xpu.cpp — xuan-XPU exact-bf16 conditioning host prototype.
//
// Mirrors xuan src/models/h3/h3_modules.* (condition_proj / token_refiner /
// patch proj), h3_adaln_precompute.* (AdaLN), h3_block.cpp (qk-norm+rope), and
// src/codecs/qwen3vl/qwen3vl_cpu_ref.cpp (torch bf16 rounding semantics).
//
// All conditioning ops with exact-bf16 GEMM accumulation/rounding:
//   * FP32 accumulation (never bf16 accumulation)
//   * f32 fused bias added in FP32 before the output cast
//   * single bf16 round-to-nearest-even (RNE) cast at output
//
// Original code, Apache-2.0, derivative of xuan's conditioning design.
//
// PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20
// reference implementations compile standalone for validation; treat device
// pointers as host-accessible in this stub. SYCL device kernels are structured
// for fill-in on B70 (BUILD.md).
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel <= 98,304 work-items; no weight overcommit; existing
// DiT / dense/p10 / TE fallback paths untouched (fallback only).
#include "conditioning_xpu.hpp"
#include "bf16_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xpu_conditioning {

namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

// ---------------------------------------------------------------------------
// Minimal safetensors mmap reader (host, pure C++20, 0 GPU)
// Mirrors xuan r9700/safetensors.hpp host-side parsing for weight probe.
// ---------------------------------------------------------------------------

struct STEntry {
    DType dt = DType::F32;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d < 0 ? 0 : d);
        return n;
    }
};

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
        if (!fs.read(reinterpret_cast<char*>(buf_.data()),
                      static_cast<std::streamsize>(fsize))) {
            return fail(err, "read failed: " + path);
        }
        if (fsize < 10) return fail(err, "file too small: " + path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, buf_.data(), 8);
        if (hlen == 0 || 8 + hlen > fsize) return fail(err, "bad header length");
        header_ = std::string(reinterpret_cast<const char*>(buf_.data() + 8), hlen);
        data_base_ = buf_.data() + 8 + hlen;
        return parse_header(err);
    }
    void close() {
        buf_.clear(); data_base_ = nullptr; entries_.clear(); order_.clear();
    }
    bool has(const std::string& k) const { return entries_.count(k) != 0; }
    const STEntry& at(const std::string& k) const { return entries_.at(k); }
    const std::vector<std::string>& order() const { return order_; }

private:
    static size_t ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') { ++i; if (i < s.size()) out.push_back(s[i]); }
            else out.push_back(s[i]);
            ++i;
        }
        return i < s.size() && s[i] == '"';
    }
    static DType dtype_code(const std::string& dt) {
        if (dt == "F32") return DType::F32;
        if (dt == "F16") return DType::F16;
        if (dt == "BF16") return DType::BF16;
        if (dt == "I8") return DType::I8;
        if (dt == "U8") return DType::U8;
        return DType::F32;
    }
    bool parse_header(std::string* err) {
        size_t i = ws(header_, 0);
        if (i >= header_.size() || header_[i] != '{') return fail(err, "header not object");
        ++i;
        while (true) {
            i = ws(header_, i);
            if (i < header_.size() && header_[i] == '}') return true;
            std::string key;
            if (!pstr(header_, i, key)) return fail(err, "bad key");
            i = ws(header_, i + 1);
            if (i >= header_.size() || header_[i] != ':') return fail(err, "expected ':'");
            i = ws(header_, i + 1);
            if (i < header_.size() && header_[i] == '{') {
                ++i;
                int depth = 1;
                while (i < header_.size() && depth > 0) {
                    if (header_[i] == '{') ++depth;
                    else if (header_[i] == '}') --depth;
                    ++i;
                }
            } else {
                STEntry e;
                int64_t off0 = 0, off1 = 0;
                bool has_dt = false, has_shape = false, has_off = false;
                while (true) {
                    i = ws(header_, i);
                    if (i < header_.size() && header_[i] == '}') { ++i; break; }
                    std::string fk, fv;
                    if (!pstr(header_, i, fk)) return fail(err, "bad field key");
                    i = ws(header_, i + 1);
                    if (i >= header_.size() || header_[i] != ':') return fail(err, "expected ':'");
                    i = ws(header_, i + 1);
                    if (fk == "dtype") {
                        if (!pstr(header_, i, fv)) return fail(err, "bad dtype");
                        e.dt = dtype_code(fv); has_dt = true;
                    } else if (fk == "shape") {
                        if (i >= header_.size() || header_[i] != '[') return fail(err, "bad shape");
                        ++i;
                        while (true) {
                            i = ws(header_, i);
                            if (i < header_.size() && header_[i] == ']') { ++i; break; }
                            e.shape.push_back(static_cast<int64_t>(
                                std::strtoll(header_.c_str() + i, nullptr, 10)));
                            while (i < header_.size() && header_[i] != ',' && header_[i] != ']') ++i;
                            if (i < header_.size() && header_[i] == ',') ++i;
                        }
                        has_shape = true;
                    } else if (fk == "data_offsets") {
                        if (i >= header_.size() || header_[i] != '[') return fail(err, "bad offsets");
                        ++i;
                        off0 = static_cast<int64_t>(std::strtoull(header_.c_str() + i, nullptr, 10));
                        while (i < header_.size() && header_[i] != ',') ++i;
                        off1 = static_cast<int64_t>(std::strtoull(header_.c_str() + i + 1, nullptr, 10));
                        while (i < header_.size() && header_[i] != ']') ++i;
                        ++i;
                        has_off = true;
                    } else {
                        while (i < header_.size() && header_[i] != ',' && header_[i] != '}') ++i;
                    }
                    i = ws(header_, i);
                    if (i < header_.size() && header_[i] == ',') ++i;
                    else if (i < header_.size() && header_[i] == '}') { ++i; break; }
                }
                if (!has_dt || !has_shape || !has_off) return fail(err, "incomplete tensor entry");
                size_t elems = 1;
                for (int64_t d : e.shape) elems *= static_cast<size_t>(d < 0 ? 0 : d);
                e.nbytes = elems * dtype_size(e.dt);
                if (off1 < off0 || off1 - off0 != static_cast<int64_t>(e.nbytes)) {
                    return fail(err, "data_offsets mismatch for " + key);
                }
                e.data = data_base_ + off0;
                order_.push_back(key);
                entries_.emplace(key, std::move(e));
            }
            i = ws(header_, i);
            if (i < header_.size() && header_[i] == ',') ++i;
            else if (i < header_.size() && header_[i] == '}') return true;
        }
        return true;
    }

    std::vector<uint8_t> buf_;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::map<std::string, STEntry> entries_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Host reference: FP32-accumulated GEMM with f32 fused bias, bf16 RNE output
//   C[M,N] = bf16_rne( A[M,K] @ W[N,K]^T + bias[N] )
// This is the exact-bf16 GEMM accumulation/rounding strategy core.
// ---------------------------------------------------------------------------

void gemm_f32_acc_f32_bias_bf16_out(const float* A, const float* W, const float* bias,
                                    __hip_bfloat16* C, int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const float* Ar = A + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* Wr = W + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += Ar[k] * Wr[k];  // FP32 accumulation, k-order contiguous
            }
            if (bias) acc += bias[n];  // f32 fused bias
            Cr[n] = f32_to_bf16_portable(acc);  // single bf16 RNE cast
        }
    }
}

void gemm_bf16_acc_f32_bias_bf16_out(const __hip_bfloat16* A, const __hip_bfloat16* W,
                                     const __hip_bfloat16* bias,
                                     __hip_bfloat16* C, int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const __hip_bfloat16* Ar = A + static_cast<size_t>(m) * K;
        __hip_bfloat16* Cr = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const __hip_bfloat16* Wr = W + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += bf16_to_f32_portable(Ar[k]) * bf16_to_f32_portable(Wr[k]);  // upcast, FP32 accum
            }
            if (bias) acc += bf16_to_f32_portable(bias[n]);  // f32 fused bias
            Cr[n] = f32_to_bf16_portable(acc);  // single bf16 RNE cast
        }
    }
}

// ---------------------------------------------------------------------------
// Host reference: RMSNorm (bf16)
//   y[r] = x[r] * rstd * w,  rstd = 1/sqrt(mean(x^2) + eps), f32 compute
// ---------------------------------------------------------------------------

void rmsnorm_bf16(const __hip_bfloat16* x, const __hip_bfloat16* w,
                  __hip_bfloat16* y, int32_t rows, int32_t cols, float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const __hip_bfloat16* xr = x + static_cast<size_t>(r) * cols;
        __hip_bfloat16* yr = y + static_cast<size_t>(r) * cols;
        double sq = 0.0;
        for (int32_t d = 0; d < cols; ++d) {
            float v = bf16_to_f32_portable(xr[d]);
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / cols) + eps);
        for (int32_t d = 0; d < cols; ++d) {
            float v = bf16_to_f32_portable(xr[d]) * rstd;
            if (w) v *= bf16_to_f32_portable(w[d]);
            yr[d] = f32_to_bf16_portable(v);  // bf16 RNE cast at output
        }
    }
}

// ===========================================================================
// ConditioningModuleXpu
// ===========================================================================

bool ConditioningModuleXpu::load_weights(const std::string& path,
                                          const ConditioningConfig& cfg,
                                          void* /*weight_arena*/,
                                          queue& /*q*/,
                                          std::string* err) {
    cfg_ = cfg;
    loaded_ = false;

    SafetensorsView st;
    if (!st.open(path, err)) return false;

    // --- ConditionProj (BF16) ---
    const std::string cp_w = "condition_proj.weight";
    const std::string cp_b = "condition_proj.bias";
    if (!st.has(cp_w)) return fail(err, "Missing condition_proj.weight");
    const auto& ce_w = st.at(cp_w);
    if (ce_w.dt != DType::BF16 || ce_w.shape.size() != 2) {
        return fail(err, "condition_proj.weight must be 2D BF16");
    }
    w_.cond_proj_w = reinterpret_cast<const __hip_bfloat16*>(ce_w.data);
    if (st.has(cp_b)) {
        const auto& ce_b = st.at(cp_b);
        if (ce_b.dt != DType::BF16 || ce_b.shape.size() != 1) {
            return fail(err, "condition_proj.bias must be 1D BF16");
        }
        w_.cond_proj_b = reinterpret_cast<const __hip_bfloat16*>(ce_b.data);
    }

    // --- TokenRefiner layers ---
    int32_t ref_layers = 0;
    while (st.has("token_refiner.blocks." + std::to_string(ref_layers) + ".norm1.weight")) {
        ++ref_layers;
    }
    if (ref_layers <= 0) return fail(err, "No token_refiner.blocks.* found");
    w_.refiner_layers.resize(static_cast<size_t>(ref_layers));
    for (int32_t l = 0; l < ref_layers; ++l) {
        const std::string p = "token_refiner.blocks." + std::to_string(l) + ".";
        auto& rw = w_.refiner_layers[static_cast<size_t>(l)];
        auto cp = [&](const __hip_bfloat16*& dst, const std::string& key,
                      DType expected) -> bool {
            if (!st.has(key)) return fail(err, "Missing " + key);
            const auto& e = st.at(key);
            if (e.dt != expected) return fail(err, "Bad dtype for " + key);
            dst = reinterpret_cast<const __hip_bfloat16*>(e.data);
            return true;
        };
        if (!cp(rw.norm1_w, p + "norm1.weight", DType::BF16)) return false;
        if (!cp(rw.norm2_w, p + "norm2.weight", DType::BF16)) return false;
        if (!cp(rw.qkv_w,   p + "attn.qkv_proj.weight", DType::BF16)) return false;
        if (!cp(rw.q_norm_w,p + "attn.q_norm.weight",   DType::BF16)) return false;
        if (!cp(rw.k_norm_w,p + "attn.k_norm.weight",   DType::BF16)) return false;
        if (!cp(rw.out_w,   p + "attn.out_proj.weight", DType::BF16)) return false;
        if (!cp(rw.fc1_w,   p + "mlp.fc1.weight",       DType::BF16)) return false;
        if (!cp(rw.fc2_w,   p + "mlp.fc2.weight",       DType::BF16)) return false;
    }
    if (!st.has("token_refiner.final_norm.weight")) {
        return fail(err, "Missing token_refiner.final_norm.weight");
    }
    const auto& fe = st.at("token_refiner.final_norm.weight");
    if (fe.dt != DType::BF16) return fail(err, "token_refiner.final_norm.weight must be BF16");
    w_.refiner_final_norm_w = reinterpret_cast<const __hip_bfloat16*>(fe.data);

    // --- Patch projections (F32) ---
    if (!st.has("video_patch_proj.weight")) {
        return fail(err, "Missing video_patch_proj.weight");
    }
    const auto& vpw = st.at("video_patch_proj.weight");
    if (vpw.dt != DType::F32 || vpw.shape.size() != 2) {
        return fail(err, "video_patch_proj.weight must be 2D F32");
    }
    w_.video_patch_w = reinterpret_cast<const float*>(vpw.data);
    if (st.has("video_patch_proj.bias")) {
        const auto& vpb = st.at("video_patch_proj.bias");
        if (vpb.dt != DType::F32) return fail(err, "video_patch_proj.bias must be F32");
        w_.video_patch_b = reinterpret_cast<const float*>(vpb.data);
    }
    if (st.has("audio_patch_proj.weight")) {
        const auto& apw = st.at("audio_patch_proj.weight");
        if (apw.dt != DType::F32 || apw.shape.size() != 2) {
            return fail(err, "audio_patch_proj.weight must be 2D F32");
        }
        w_.audio_patch_w = reinterpret_cast<const float*>(apw.data);
    }
    if (st.has("audio_patch_proj.bias")) {
        const auto& apb = st.at("audio_patch_proj.bias");
        if (apb.dt != DType::F32) return fail(err, "audio_patch_proj.bias must be F32");
        w_.audio_patch_b = reinterpret_cast<const float*>(apb.data);
    }

    // --- RoPE inv_freq (F32) ---
    if (!st.has("rope.inv_freq")) {
        return fail(err, "Missing rope.inv_freq");
    }
    const auto& rie = st.at("rope.inv_freq");
    if (rie.dt != DType::F32) return fail(err, "rope.inv_freq must be F32");
    w_.rope_inv_freq = reinterpret_cast<const float*>(rie.data);

    // --- TimeEmbedder (F32) ---
    auto tf32 = [&](const float*& dst, const std::string& key) -> bool {
        if (!st.has(key)) return fail(err, "Missing " + key);
        const auto& e = st.at(key);
        if (e.dt != DType::F32) return fail(err, key + " must be F32");
        dst = reinterpret_cast<const float*>(e.data);
        return true;
    };
    if (!tf32(w_.te_in_w, "time_embedder.proj_in.weight")) return false;
    if (!tf32(w_.te_in_b, "time_embedder.proj_in.bias")) return false;
    if (!tf32(w_.te_out_w, "time_embedder.proj_out.weight")) return false;
    if (!tf32(w_.te_out_b, "time_embedder.proj_out.bias")) return false;

    // --- AdaLN (pruned path) ---
    if (st.has("final_layer.adaln_proj.linear.weight")) {
        const auto& ae = st.at("final_layer.adaln_proj.linear.weight");
        w_.adaln_w = ae.data;
        w_.adaln_w_dt = ae.dt;
        if (st.has("final_layer.adaln_proj.linear.bias")) {
            const auto& abe = st.at("final_layer.adaln_proj.linear.bias");
            w_.adaln_b = abe.data;
            w_.adaln_b_dt = abe.dt;
        }
    }

    // --- FinalLayer (FP32 island) ---
    auto bf16ptr = [&](const __hip_bfloat16*& dst, const std::string& key) -> bool {
        if (!st.has(key)) return fail(err, "Missing " + key);
        const auto& e = st.at(key);
        if (e.dt != DType::BF16) return fail(err, key + " must be BF16");
        dst = reinterpret_cast<const __hip_bfloat16*>(e.data);
        return true;
    };
    if (!bf16ptr(w_.final_norm_w, "final_layer.norm.weight")) return false;
    if (!tf32(w_.final_video_w, "final_layer.video_out.weight")) return false;
    if (!tf32(w_.final_video_b, "final_layer.video_out.bias")) return false;
    if (st.has("final_layer.audio_out.weight")) {
        if (!tf32(w_.final_audio_w, "final_layer.audio_out.weight")) return false;
    }
    if (st.has("final_layer.audio_out.bias")) {
        if (!tf32(w_.final_audio_b, "final_layer.audio_out.bias")) return false;
    }

    loaded_ = true;
    return true;
}

bool ConditioningModuleXpu::forward_time_embedder(const float* t_dev_f32, int32_t M,
                                                   __hip_bfloat16* out_t_emb_bf16,
                                                   ConditioningWorkspace& ws,
                                                   queue& /*q*/,
                                                   std::string* err) {
    if (M <= 0 || !t_dev_f32 || !out_t_emb_bf16) return fail(err, "Invalid time_embedder args");
    // Host stub: needs time_freq_dim/time_hidden_dim from H3Config, which are
    // probed at load time but not stored here. Return not-implemented so the
    // pipeline flow can be tested; fill in on B70 with real SYCL kernels.
    (void)ws;
    return fail(err, "forward_time_embedder: host stub needs time_freq/time_hidden dims from H3Config");
}

bool ConditioningModuleXpu::forward_condition_proj(const __hip_bfloat16* text_in_bf16,
                                                    int32_t L,
                                                    __hip_bfloat16* out_bf16,
                                                    queue& /*q*/,
                                                    std::string* err) {
    if (!loaded_) return fail(err, "not loaded");
    if (L <= 0 || !text_in_bf16 || !out_bf16) return fail(err, "Invalid condition_proj args");
    if (!w_.cond_proj_w) return fail(err, "condition_proj.weight not loaded");
    const int32_t hidden = cfg_.hidden_size;
    const int32_t text_dim = cfg_.text_dim;

    // GEMM: out[L, hidden] = bf16_rne( text_in[L, text_dim] @ W[hidden, text_dim]^T + bias[hidden] )
    // Upcast bf16->f32, FP32 accumulation, f32 fused bias, single bf16 RNE cast.
    // Chunk rows to keep work-items <= kMaxWorkItemsPerLaunch.
    const auto chunks = chunk_range(L, rows_per_launch(L, hidden));
    for (const auto& [r0, c_len] : chunks) {
        const __hip_bfloat16* Arow = text_in_bf16 + static_cast<size_t>(r0) * text_dim;
        __hip_bfloat16* Crow = out_bf16 + static_cast<size_t>(r0) * hidden;
        for (int32_t m = 0; m < c_len; ++m) {
            const __hip_bfloat16* Ar = Arow + static_cast<size_t>(m) * text_dim;
            __hip_bfloat16* Cr = Crow + static_cast<size_t>(m) * hidden;
            for (int32_t n = 0; n < hidden; ++n) {
                const __hip_bfloat16* Wr = w_.cond_proj_w + static_cast<size_t>(n) * text_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < text_dim; ++k) {
                    acc += bf16_to_f32_portable(Ar[k]) * bf16_to_f32_portable(Wr[k]);
                }
                if (w_.cond_proj_b) acc += bf16_to_f32_portable(w_.cond_proj_b[n]);  // f32 fused bias
                Cr[n] = f32_to_bf16_portable(acc);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_token_refiner(const __hip_bfloat16* text_bf16,
                                                   int32_t L,
                                                   __hip_bfloat16* out_bf16,
                                                   ConditioningWorkspace& ws,
                                                   queue& /*q*/,
                                                   std::string* err) {
    if (!loaded_) return fail(err, "not loaded");
    if (L <= 0 || !text_bf16 || !out_bf16) return fail(err, "Invalid token_refiner args");
    const int32_t hidden = cfg_.hidden_size;
    const int32_t refiner_layers = cfg_.refiner_layers;
    const int32_t H = cfg_.num_heads;
    const int32_t D = cfg_.head_dim;
    const int32_t inner = H * D;
    const int32_t ffn = cfg_.refiner_ffn > 0 ? cfg_.refiner_ffn : cfg_.ffn_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float eps = cfg_.norm_eps;

    // Workspace: ref_norm [L,hidden], ref_qkv [L,3*inner], ref_attn [L,inner],
    // ref_fc1 [L,2*ffn], ref_mlp_in [L,ffn], ref_proj [L,hidden]
    const size_t need_elems =
        static_cast<size_t>(L) * (hidden + 3 * inner + inner + 2 * ffn + ffn + hidden);
    if (!ws.scratch_bf16 || ws.scratch_bf16_elems < need_elems) {
        return fail(err, "token_refiner workspace too small");
    }
    __hip_bfloat16* ref_norm = ws.scratch_bf16;
    __hip_bfloat16* ref_qkv = ref_norm + static_cast<size_t>(L) * hidden;
    __hip_bfloat16* ref_attn = ref_qkv + static_cast<size_t>(L) * 3 * inner;
    __hip_bfloat16* ref_fc1 = ref_attn + static_cast<size_t>(L) * inner;
    __hip_bfloat16* ref_mlp_in = ref_fc1 + static_cast<size_t>(L) * 2 * ffn;
    __hip_bfloat16* ref_proj = ref_mlp_in + static_cast<size_t>(L) * ffn;

    // Copy input to output (residual base)
    std::memcpy(out_bf16, text_bf16, static_cast<size_t>(L) * hidden * sizeof(__hip_bfloat16));

    for (int32_t l = 0; l < refiner_layers; ++l) {
        const auto& rw = w_.refiner_layers[static_cast<size_t>(l)];

        // Norm1
        rmsnorm_bf16(out_bf16, rw.norm1_w, ref_norm, L, hidden, eps);

        // QKV proj (no bias): [L, hidden] @ [3*inner, hidden]^T -> [L, 3*inner], bf16
        gemm_bf16_acc_f32_bias_bf16_out(ref_norm, rw.qkv_w, nullptr, ref_qkv,
                                        L, 3 * inner, hidden);

        // Per-head QK RMSNorm (no RoPE): in-place on ref_qkv
        queue q_lazy;  // host-side reference path: queue argument is unused
        forward_qk_rmsnorm_no_rope(ref_qkv, L, H, D, rw.q_norm_w, rw.k_norm_w,
                                   cfg_.qk_norm_eps, q_lazy, err);
        if (err && !err->empty()) return false;

        // Exact FP32-softmax dense attention (L <= ~1024): ref_qkv -> ref_attn [L, inner]
        for (int32_t s = 0; s < L; ++s) {
            const __hip_bfloat16* qbase = ref_qkv + static_cast<size_t>(s) * 3 * inner;
            const __hip_bfloat16* kbase = qbase + inner;
            const __hip_bfloat16* vbase = qbase + 2 * inner;
            __hip_bfloat16* out_row = ref_attn + static_cast<size_t>(s) * inner;
            for (int32_t h = 0; h < H; ++h) {
                const __hip_bfloat16* qh = qbase + static_cast<size_t>(h) * D;
                const __hip_bfloat16* kh = kbase + static_cast<size_t>(h) * D;
                const __hip_bfloat16* vh = vbase + static_cast<size_t>(h) * D;
                __hip_bfloat16* oh = out_row + static_cast<size_t>(h) * D;
                // scores[T]
                std::vector<float> scores(L);
                float max_score = -std::numeric_limits<float>::infinity();
                for (int32_t t = 0; t < L; ++t) {
                    float s = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        s += bf16_to_f32_portable(qh[d]) *
                             bf16_to_f32_portable(kh[static_cast<size_t>(t) * inner + d]);
                    }
                    s *= attn_scale;
                    scores[t] = s;
                    max_score = std::max(max_score, s);
                }
                // softmax
                float sum = 0.0f;
                for (int32_t t = 0; t < L; ++t) {
                    scores[t] = std::exp(scores[t] - max_score);
                    sum += scores[t];
                }
                float inv_sum = 1.0f / sum;
                for (int32_t d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t < L; ++t) {
                        acc += scores[t] * inv_sum *
                               bf16_to_f32_portable(vh[static_cast<size_t>(t) * inner + d]);
                    }
                    oh[d] = f32_to_bf16_portable(acc);
                }
            }
        }

        // Out proj + residual: [L, inner] @ [hidden, inner]^T -> [L, hidden]
        gemm_bf16_acc_f32_bias_bf16_out(ref_attn, rw.out_w, nullptr, ref_proj,
                                        L, hidden, inner);
        for (int64_t i = 0; i < static_cast<int64_t>(L) * hidden; ++i) {
            float v = bf16_to_f32_portable(out_bf16[i]) +
                      bf16_to_f32_portable(ref_proj[i]);
            out_bf16[i] = f32_to_bf16_portable(v);
        }

        // Norm2
        rmsnorm_bf16(out_bf16, rw.norm2_w, ref_norm, L, hidden, eps);

        // MLP: FC1 -> SwiGLU -> FC2 + residual
        gemm_bf16_acc_f32_bias_bf16_out(ref_norm, rw.fc1_w, nullptr, ref_fc1,
                                        L, 2 * ffn, hidden);
        for (int32_t s = 0; s < L; ++s) {
            const __hip_bfloat16* f1 = ref_fc1 + static_cast<size_t>(s) * 2 * ffn;
            __hip_bfloat16* mi = ref_mlp_in + static_cast<size_t>(s) * ffn;
            for (int32_t c = 0; c < ffn; ++c) {
                float g = bf16_to_f32_portable(f1[c]);
                float u = bf16_to_f32_portable(f1[c + ffn]);
                float silu = g / (1.0f + std::exp(-g));
                mi[c] = f32_to_bf16_portable(silu * u);
            }
        }
        gemm_bf16_acc_f32_bias_bf16_out(ref_mlp_in, rw.fc2_w, nullptr, ref_proj,
                                        L, hidden, ffn);
        for (int64_t i = 0; i < static_cast<int64_t>(L) * hidden; ++i) {
            float v = bf16_to_f32_portable(out_bf16[i]) +
                      bf16_to_f32_portable(ref_proj[i]);
            out_bf16[i] = f32_to_bf16_portable(v);
        }
    }

    // Final RMSNorm in-place
    rmsnorm_bf16(out_bf16, w_.refiner_final_norm_w, out_bf16, L, hidden, cfg_.final_norm_eps);
    return true;
}

bool ConditioningModuleXpu::forward_video_patch_embed(const float* video_ncthw_f32,
                                                       int32_t T, int32_t H, int32_t W,
                                                       __hip_bfloat16* out_tokens_bf16,
                                                       queue& /*q*/,
                                                       std::string* err) {
    if (!loaded_) return fail(err, "not loaded");
    if (T <= 0 || H <= 0 || W <= 0 || !video_ncthw_f32 || !out_tokens_bf16) {
        return fail(err, "Invalid video_patch_embed args");
    }
    const int32_t pt = cfg_.patch_t, ph = cfg_.patch_h, pw = cfg_.patch_w;
    const int32_t C = cfg_.video_channels;
    const int32_t patch_dim = cfg_.video_patch_dim;
    const int32_t hidden = cfg_.hidden_size;

    const int32_t T_pad = ((T + pt - 1) / pt) * pt;
    const int32_t H_pad = ((H + ph - 1) / ph) * ph;
    const int32_t W_pad = ((W + pw - 1) / pw) * pw;
    const int32_t t_tok = T_pad / pt, h_tok = H_pad / ph, w_tok = W_pad / pw;
    const int32_t n_tok = t_tok * h_tok * w_tok;
    if (n_tok <= 0) return fail(err, "Zero video tokens");

    // Patchify: clamp/edge-pad H/W, extract patches [n_tok, patch_dim] F32
    std::vector<float> patches(static_cast<size_t>(n_tok) * patch_dim, 0.0f);
    for (int32_t tt = 0; tt < t_tok; ++tt) {
        for (int32_t th = 0; th < h_tok; ++th) {
            for (int32_t tw = 0; tw < w_tok; ++tw) {
                const int32_t ti = tt * pt, hi = th * ph, wi = tw * pw;
                size_t poff = (static_cast<size_t>(tt) * h_tok + th) * w_tok + tw;
                poff *= patch_dim;
                for (int32_t c = 0; c < C; ++c) {
                    for (int32_t pi = 0; pi < pt; ++pi) {
                        int32_t gi = ti + pi;
                        if (gi >= T) gi = T - 1;
                        for (int32_t pj = 0; pj < ph; ++pj) {
                            int32_t gj = hi + pj;
                            if (gj >= H) gj = H - 1;
                            for (int32_t pk = 0; pk < pw; ++pk) {
                                int32_t gk = wi + pk;
                                if (gk >= W) gk = W - 1;
                                size_t vid_off = ((static_cast<size_t>(c) * T + gi) * H + gj) * W + gk;
                                patches[poff + c * pt * ph * pw + pi * ph * pw + pj * pw + pk] =
                                    video_ncthw_f32[vid_off];
                            }
                        }
                    }
                }
            }
        }
    }

    // linear_f32 then bf16 RNE cast per row ("patch proj is bf16 linear, target rows bf16-valued")
    const float* wp_w = w_.video_patch_w;
    const float* wp_b = w_.video_patch_b;
    if (!wp_w) return fail(err, "video_patch_proj.weight not loaded");
    const auto chunks = chunk_range(n_tok, rows_per_launch(n_tok, hidden));
    for (const auto& [r0, c_len] : chunks) {
        const float* Arow = patches.data() + static_cast<size_t>(r0) * patch_dim;
        __hip_bfloat16* Crow = out_tokens_bf16 + static_cast<size_t>(r0) * hidden;
        for (int32_t m = 0; m < c_len; ++m) {
            const float* Ar = Arow + static_cast<size_t>(m) * patch_dim;
            __hip_bfloat16* Cr = Crow + static_cast<size_t>(m) * hidden;
            for (int32_t n = 0; n < hidden; ++n) {
                const float* Wr = wp_w + static_cast<size_t>(n) * patch_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < patch_dim; ++k) {
                    acc += Ar[k] * Wr[k];  // FP32 accumulation
                }
                if (wp_b) acc += wp_b[n];  // f32 fused bias
                Cr[n] = f32_to_bf16_portable(acc);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_audio_patch_embed(const float* audio_nc2ta_f32,
                                                       int32_t Ta,
                                                       __hip_bfloat16* out_tokens_bf16,
                                                       queue& /*q*/,
                                                       std::string* err) {
    if (!loaded_) return fail(err, "not loaded");
    if (Ta <= 0 || !audio_nc2ta_f32 || !out_tokens_bf16) return fail(err, "Invalid audio_patch_embed args");
    if (!w_.audio_patch_w) return fail(err, "audio_patch_proj.weight not loaded");
    const int32_t C = cfg_.audio_channels;      // 2
    const int32_t patch_dim = cfg_.audio_patch_dim;  // 32
    const int32_t hidden = cfg_.hidden_size;

    const int32_t n_tok = C * Ta;  // [ch*Ta, C] -> [ch*Ta, hidden]
    std::vector<float> packed(static_cast<size_t>(n_tok) * patch_dim, 0.0f);
    // pack_audio: [1, C=32, ch=2, Ta] -> [ch*Ta, C] (interleave tracks)
    for (int32_t ch = 0; ch < C; ++ch) {
        for (int32_t ta = 0; ta < Ta; ++ta) {
            size_t row = static_cast<size_t>(ch) * Ta + ta;
            for (int32_t c = 0; c < patch_dim; ++c) {
                // audio layout [1, 32, 2, Ta]: index [c][ch][ta]
                size_t aoff = ((static_cast<size_t>(c) * C + ch) * Ta + ta);
                packed[row * patch_dim + c] = audio_nc2ta_f32[aoff];
            }
        }
    }

    const float* W = w_.audio_patch_w;
    const float* B = w_.audio_patch_b;
    const auto chunks = chunk_range(n_tok, rows_per_launch(n_tok, hidden));
    for (const auto& [r0, c_len] : chunks) {
        const float* Arow = packed.data() + static_cast<size_t>(r0) * patch_dim;
        __hip_bfloat16* Crow = out_tokens_bf16 + static_cast<size_t>(r0) * hidden;
        for (int32_t m = 0; m < c_len; ++m) {
            const float* Ar = Arow + static_cast<size_t>(m) * patch_dim;
            __hip_bfloat16* Cr = Crow + static_cast<size_t>(m) * hidden;
            for (int32_t n = 0; n < hidden; ++n) {
                const float* Wr = W + static_cast<size_t>(n) * patch_dim;
                float acc = 0.0f;
                for (int32_t k = 0; k < patch_dim; ++k) {
                    acc += Ar[k] * Wr[k];
                }
                if (B) acc += B[n];
                Cr[n] = f32_to_bf16_portable(acc);
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_qk_rmsnorm_no_rope(__hip_bfloat16* qkv_bf16,
                                                        int32_t S, int32_t H, int32_t D,
                                                        const __hip_bfloat16* q_norm_w,
                                                        const __hip_bfloat16* k_norm_w,
                                                        float eps,
                                                        queue& /*q*/,
                                                        std::string* err) {
    if (!qkv_bf16 || S <= 0 || H <= 0 || D <= 0 || !q_norm_w || !k_norm_w) {
        return fail(err, "Invalid qk_rmsnorm_no_rope args");
    }
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    for (int32_t s = 0; s < S; ++s) {
        __hip_bfloat16* row = qkv_bf16 + static_cast<size_t>(s) * row_stride;
        for (int32_t h = 0; h < H; ++h) {
            __hip_bfloat16* qh = row + static_cast<size_t>(h) * D;
            __hip_bfloat16* kh = row + static_cast<size_t>(H + h) * D;
            // Q RMSNorm
            double sq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                float v = bf16_to_f32_portable(qh[d]);
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            float rstd_q = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
            for (int32_t d = 0; d < D; ++d) {
                float v = bf16_to_f32_portable(qh[d]) * rstd_q * bf16_to_f32_portable(q_norm_w[d]);
                qh[d] = f32_to_bf16_portable(v);
            }
            // K RMSNorm
            sq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                float v = bf16_to_f32_portable(kh[d]);
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            float rstd_k = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
            for (int32_t d = 0; d < D; ++d) {
                float v = bf16_to_f32_portable(kh[d]) * rstd_k * bf16_to_f32_portable(k_norm_w[d]);
                kh[d] = f32_to_bf16_portable(v);
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_qk_rmsnorm_rope(__hip_bfloat16* qkv_bf16,
                                                     int32_t S, int32_t H, int32_t D,
                                                     int32_t rot_dim,
                                                     const float* cos_f32,
                                                     const float* sin_f32,
                                                     float eps,
                                                     queue& /*q*/,
                                                     std::string* err) {
    if (!qkv_bf16 || S <= 0 || H <= 0 || D <= 0 || !cos_f32 || !sin_f32) {
        return fail(err, "Invalid qk_rmsnorm_rope args");
    }
    if (rot_dim < 0 || rot_dim > D || (rot_dim & 1) != 0) {
        return fail(err, "rot_dim must be even and 0 <= rot_dim <= D");
    }
    const int32_t half_rot = rot_dim / 2;
    const int64_t row_stride = 3LL * static_cast<int64_t>(H) * D;
    for (int32_t s = 0; s < S; ++s) {
        __hip_bfloat16* row = qkv_bf16 + static_cast<size_t>(s) * row_stride;
        for (int32_t h = 0; h < H; ++h) {
            __hip_bfloat16* qh = row + static_cast<size_t>(h) * D;
            __hip_bfloat16* kh = row + static_cast<size_t>(H + h) * D;
            const float* cos_row = cos_f32 + static_cast<size_t>(s) * half_rot;
            const float* sin_row = sin_f32 + static_cast<size_t>(s) * half_rot;
            for (int32_t qk = 0; qk < 2; ++qk) {
                __hip_bfloat16* hd = (qk == 0) ? qh : kh;
                // RMSNorm over D
                double sq = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32_portable(hd[d]);
                    sq += static_cast<double>(v) * static_cast<double>(v);
                }
                float rstd = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                for (int32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32_portable(hd[d]) * rstd;
                    hd[d] = f32_to_bf16_portable(v);  // bf16 after norm
                }
                // Split-half RoPE on [0, rot_dim)
                for (int32_t d = 0; d < half_rot; ++d) {
                    float x0 = bf16_to_f32_portable(hd[d]);
                    float x1 = bf16_to_f32_portable(hd[d + half_rot]);
                    float c = cos_row[d];
                    float sn = sin_row[d];
                    hd[d] = f32_to_bf16_portable(x0 * c - x1 * sn);
                    hd[d + half_rot] = f32_to_bf16_portable(x0 * sn + x1 * c);
                }
                // [rot_dim, D): already bf16 from RMSNorm, keep
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_rmsnorm_mod(const __hip_bfloat16* x_bf16,
                                                 const __hip_bfloat16* norm_w_bf16,
                                                 const __hip_bfloat16* adaln_bf16,
                                                 float* out_mod_f32,
                                                 int32_t seg_start, int32_t seg_len,
                                                 int32_t mod_row,
                                                 int32_t hidden, float eps,
                                                 queue& /*q*/,
                                                 std::string* err) {
    if (!x_bf16 || !norm_w_bf16 || !adaln_bf16 || !out_mod_f32 || seg_len <= 0) {
        return fail(err, "Invalid rmsnorm_mod args");
    }
    // h_f32[r, c] = float( bf16_rmsnorm(x[seg_start+r]) * (1 + bf16_scale[mod_row]) +
    //                    bf16_shift[mod_row] )
    // Exact BF16 intermediate rounding (bf16_rmsnorm result rounded to bf16),
    // then f32 multiply-add, output f32.
    const __hip_bfloat16* shift = adaln_bf16 + static_cast<size_t>(mod_row) * 2 * hidden;
    const __hip_bfloat16* scale = shift + hidden;
    for (int32_t r = 0; r < seg_len; ++r) {
        const __hip_bfloat16* xr = x_bf16 + static_cast<size_t>(seg_start + r) * hidden;
        float* orow = out_mod_f32 + static_cast<size_t>(r) * hidden;
        double sq = 0.0;
        for (int32_t c = 0; c < hidden; ++c) {
            float v = bf16_to_f32_portable(xr[c]);
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / hidden) + eps);
        for (int32_t c = 0; c < hidden; ++c) {
            float v = bf16_to_f32_portable(xr[c]) * rstd;   // f32 rmsnorm
            v = bf16_rne(v);                                 // exact BF16 intermediate rounding
            v *= (1.0f + bf16_to_f32_portable(scale[c]));   // f32 scale
            v += bf16_to_f32_portable(shift[c]);             // f32 shift
            orow[c] = v;                                     // output f32 (.to(torch.float32))
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_adaln_pruned_gemv(const float* t_emb_f32, int32_t M,
                                                       int32_t in_dim,
                                                       const void* weight_dev,
                                                       DType weight_dtype,
                                                       const void* bias_dev,
                                                       DType bias_dtype,
                                                       __hip_bfloat16* out_bf16,
                                                       int32_t out_features,
                                                       queue& /*q*/,
                                                       std::string* err) {
    if (!t_emb_f32 || M <= 0 || in_dim <= 0 || !weight_dev || !out_bf16 || out_features <= 0) {
        return fail(err, "Invalid adaln_pruned_gemv args");
    }
    // out_bf16[M, out] = bf16_rne( t_emb_f32[M, in] @ W[out, in]^T + bias[out] )
    // Gold detail: "AdaLN GEMV is f32 t_emb x bf16-rounded f16 weights"
    const auto chunks = chunk_range(M, rows_per_launch(M, out_features));
    for (const auto& [m0, c_len] : chunks) {
        const float* Trow = t_emb_f32 + static_cast<size_t>(m0) * in_dim;
        __hip_bfloat16* Orow = out_bf16 + static_cast<size_t>(m0) * out_features;
        for (int32_t m = 0; m < c_len; ++m) {
            const float* Tr = Trow + static_cast<size_t>(m) * in_dim;
            __hip_bfloat16* Or = Orow + static_cast<size_t>(m) * out_features;
            for (int32_t n = 0; n < out_features; ++n) {
                float acc = 0.0f;
                for (int32_t k = 0; k < in_dim; ++k) {
                    float wv = 0.0f;
                    const uint8_t* wptr = static_cast<const uint8_t*>(weight_dev) +
                                          static_cast<size_t>(n) * in_dim + k;
                    if (weight_dtype == DType::BF16) {
                        wv = bf16_to_f32_portable(*reinterpret_cast<const __hip_bfloat16*>(wptr));
                    } else if (weight_dtype == DType::F16) {
                        uint16_t hbits;
                        std::memcpy(&hbits, wptr, 2);
                        wv = bf16_to_f32_portable(static_cast<uint16_t>(hbits));
                    } else {  // F32
                        wv = *reinterpret_cast<const float*>(wptr);
                    }
                    acc += Tr[k] * wv;
                }
                if (bias_dev) {
                    float bv = 0.0f;
                    const uint8_t* bptr = static_cast<const uint8_t*>(bias_dev) +
                                          static_cast<size_t>(n) * dtype_size(bias_dtype);
                    if (bias_dtype == DType::BF16) {
                        bv = bf16_to_f32_portable(*reinterpret_cast<const __hip_bfloat16*>(bptr));
                    } else if (bias_dtype == DType::F16) {
                        uint16_t hbits;
                        std::memcpy(&hbits, bptr, 2);
                        bv = bf16_to_f32_portable(hbits);
                    } else {
                        bv = *reinterpret_cast<const float*>(bptr);
                    }
                    acc += bv;  // f32 fused bias
                }
                Or[n] = f32_to_bf16_portable(acc);  // single bf16 RNE cast
            }
        }
    }
    return true;
}

bool ConditioningModuleXpu::forward_adaln_split(const __hip_bfloat16* adaln_raw_bf16,
                                                 __hip_bfloat16* shift_msa,
                                                 __hip_bfloat16* scale_msa,
                                                 __hip_bfloat16* gate_msa,
                                                 __hip_bfloat16* shift_mlp,
                                                 __hip_bfloat16* scale_mlp,
                                                 __hip_bfloat16* gate_mlp,
                                                 int32_t mod_rows, int32_t hidden,
                                                 queue& /*q*/,
                                                 std::string* err) {
    if (!adaln_raw_bf16 || !shift_msa || !scale_msa || !gate_msa ||
        !shift_mlp || !scale_mlp || !gate_mlp || mod_rows <= 0 || hidden <= 0) {
        return fail(err, "Invalid adaln_split args");
    }
    const size_t per_tensor = static_cast<size_t>(mod_rows) * static_cast<size_t>(hidden);
    // adaln_raw_bf16[mod_rows, 6*hidden] -> 6 tables [mod_rows, hidden] each
    // Layout: [shift_msa | scale_msa | gate_msa | shift_mlp | scale_mlp | gate_mlp]
    struct { __hip_bfloat16* dst; int32_t idx; } tables[6] = {
        {shift_msa, 0}, {scale_msa, 1}, {gate_msa, 2},
        {shift_mlp, 3}, {scale_mlp, 4}, {gate_mlp, 5}
    };
    for (int32_t t = 0; t < 6; ++t) {
        const __hip_bfloat16* src = adaln_raw_bf16 + tables[t].idx * per_tensor;
        std::memcpy(tables[t].dst, src, per_tensor * sizeof(__hip_bfloat16));
    }
    return true;
}

void ConditioningModuleXpu::release() {
    loaded_ = false;
}

}  // namespace xpu_conditioning
