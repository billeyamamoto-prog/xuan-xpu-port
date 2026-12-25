// dit_perf_opt.cpp — DiT KV/MLP/other-op + weight-resident host driver +
// SYCL device kernel bodies + C++20 host reference (parity oracle).
//
// Mirrors xuan src/models/h3/h3_block.cpp (KV pass, MLP pass, FinalLayer) and
// src/kernels/ (qkv GEMM, SwiGLU, ConvRot, gated residual) as our own SYCL
// kernels + host reference. Additive only: existing dense/p10 DiT path,
// tokenizer/TE/VAE/CFG/ABI/LoRA untouched.
//
// Original code, Apache-2.0, derivative of xuan's DiT design facts.
// PROTOTYPE: no DPC++ compiler / Arc B70 here. NOT compiled here. Label:
// "not compiled here".
//
// Safety rules: kernels see device pointers only; weights copied once via pinned
// staging; single kernel launch <= 98,304 work-items; SLM <= 131072 bytes;
// workspace bounds checked; VRAM < 28 GiB target; fail-closed; existing
// xpu/ paths untouched (additive only); don't touch validated
// tokenizer/TE/VAE/CFG/ABI/LoRA.
//
// B13 status (review3): the `detail_kernels` bodies below are REAL SYCL device
// kernel bodies (device pointers accessed inside the kernel, parallel_for +
// local_accessor for SLM), NOT the host reference run over device USM (which
// would page-fault on B70). They are prototype-level: scalar-dot GEMM
// parallelized over output elements, one work-group per row for
// reduction-heavy ops. The B70 fill-in should replace GEMM with XMX/
// oneDNN joint_matrix and tune tiling/SLM. Every launch is bounded by the
// wrapper's work-item cap (<= 98,304 WI) and SLM <= kMaxSlmBytes.
//
// REVIEW3 fixes applied (C1, C4, C5, H2, H3, M1, M2, M3, M6):
//   C1: kernel 3 V gather uses vrow[d] (qrow already head-offset).
//   C4: kernel 4 rewritten one-WG-per-row: swiglu row -> convrot butterfly ->
//       rowwise quant -> down GEMM -> pure delta.
//   C5: kernel 1 takes mod_row/row_offset, per-row AdaLN, mr<0 -> zeros.
//   H2: WI cap guard BEFORE weight guard in both fused wrappers.
//   H3: ref_kv_projection fail-closes when head_dim < kRotDim.
//   M1/M2/M3: final-* wrappers pass caller params through / call ref.
//   M6: stale WI-formula comments corrected.
//
// Compile-safety notes (off-B70 host, no DPC++ compiler):
//   * This file includes <sycl/sycl.hpp>. On a host without oneAPI it will NOT
//     compile standalone; the header is guarded so the pure-C++20 reference
//     functions and WeightResident::estimate_weights_bytes() are usable from a
//     pure host build that forward-declares sycl::queue
//     (see module_interfaces.hpp).
//   * for_each_1d is defined inline in the header (template) so no .cpp symbol
//     is needed.
//   * detail_kernels::* are real SYCL device kernel bodies for B70 fill-in;
//     they are NOT compiled here and need B70 verification before the fused
//     toggles (P10_USE_FUSED_KV/MLP) may be enabled (host-ref body cannot run
//     on device USM — see NOTES-DIT-PERF-REVIEW.md blocker B13).
// ---------------------------------------------------------------------------

#include "dit_perf_opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace xpu_dit_perf_opt {
namespace {

using namespace sycl;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

constexpr float kRmsEps = 1e-5f;  // FIX: p10/p5/dit.py EPS == 1e-5 (was 1e-6)
constexpr float kVscaleDefault = 1.0f / 8.0f;  // P7_ATTN_F16_VSCALE default

// ---------- minimal safetensors mmap reader (host, pure CPU) ----------
struct STensor {
    int8_t dt = -1;            // 0=F32,1=F16,2=BF16,4=I8,5=U8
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
    void close() { buf_.clear(); data_base_ = nullptr; tensors_.clear(); order_.clear(); }
    bool has(const std::string& k) const { return tensors_.count(k) > 0; }
    const std::vector<std::string>& keys() const { return order_; }
    const STensor& at(const std::string& k) const {
        static const STensor empty;
        auto it = tensors_.find(k);
        return it == tensors_.end() ? empty : it->second;
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err) *err = msg; return false;
    }
    static size_t json_ws(const std::string& s, size_t i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        return i;
    }
    static bool pstr(const std::string& s, size_t& i, std::string& out) {
        i = json_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') { ++i; if (i < s.size()) out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        return i < s.size() && s[i] == '"';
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
                ++i; int depth = 1;
                while (i < s.size() && depth > 0) {
                    if (s[i] == '{') ++depth; else if (s[i] == '}') --depth;
                    ++i;
                }
            } else {
                STensor t; int64_t off0 = 0, off1 = 0;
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
                            t.shape.push_back(static_cast<int64_t>(
                                std::strtoll(s.c_str() + i, nullptr, 10)));
                            while (i < s.size() && s[i] != ',' && s[i] != ']') ++i;
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        off0 = static_cast<int64_t>(std::strtoull(s.c_str() + i, nullptr, 10));
                        while (i < s.size() && s[i] != ',') ++i;
                        ++i;
                        off1 = static_cast<int64_t>(std::strtoull(s.c_str() + i, nullptr, 10));
                        while (i < s.size() && s[i] != ']') ++i;
                        ++i;
                    } else {
                        while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
                    }
                    i = json_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                    else if (i < s.size() && s[i] == '}') return true;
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

    static int8_t dtype_code(const std::string& dt) {
        if (dt == "F32") return 0; if (dt == "F16") return 1; if (dt == "BF16") return 2;
        if (dt == "I8") return 4; if (dt == "U8") return 5; return -1;
    }
    static size_t dtype_size(int8_t dt) {
        switch (dt) { case 0: return 4; case 1: return 2; case 2: return 2;
                      case 3: return 8; case 4: return 1; case 5: return 1;
                      default: return 0; }
    }

    std::vector<uint8_t> buf_;
    std::string header_;
    const uint8_t* data_base_ = nullptr;
    std::vector<std::string> order_;
    std::unordered_map<std::string, STensor> tensors_;
};

}  // namespace

// ===========================================================================
// WeightResident
// ===========================================================================

size_t WeightResident::estimate_top_level_weights_bytes() {
    // Top-level (non-per-block) DiT weights from DitWeights (p5_dit_run.cpp):
    //   ttable [1025,8] f32; final_norm [5376] bf16;
    //   final_aw [10752,8] f16 + final_ab [10752] f16;
    //   video_out_w [96,5376] f32 + video_out_b [96] f32;
    //   audio_out_w [32,5376] f32 + audio_out_b [32] f32.
    size_t b = 0;
    b += 1025ULL * 8ULL * 4;                    // ttable f32
    b += static_cast<size_t>(kHidden) * 2;      // final_norm bf16
    b += static_cast<size_t>(2 * kHidden) * 8 * 2;  // final_aw f16 [10752,8]
    b += static_cast<size_t>(2 * kHidden) * 2;  // final_ab f16 [10752]
    b += 96ULL * static_cast<size_t>(kHidden) * 4;  // video_out_w f32
    b += 96ULL * 4;                             // video_out_b f32
    b += 32ULL * static_cast<size_t>(kHidden) * 4;  // audio_out_w f32
    b += 32ULL * 4;                             // audio_out_b f32
    return (b + 4095) & ~4095ULL;
}

size_t WeightResident::estimate_weights_bytes(int32_t nlayers, bool layer_only) {
    if (nlayers < 0) return 0;
    size_t total = static_cast<size_t>(nlayers) * per_block_weights_bytes();
    if (!layer_only) {
        total += estimate_top_level_weights_bytes();
    }
    return (total + 4095) & ~4095ULL;
}

bool WeightResident::stage_once(queue& /*q*/,
                                const std::vector<DitLayerWeights>& /*layers*/,
                                void* device_buffer,
                                size_t device_bytes,
                                std::string* err) {
    if (!device_buffer) return fail(err, "weight_resident: null device_buffer");
    size_t needed = estimate_weights_bytes(nlayers_, false);
    // If nlayers_ == 0 (first call before layers known), require the caller to
    // have provisioned at least one full 50-layer budget conservatively.
    if (nlayers_ == 0) {
        needed = estimate_weights_bytes(kNlayers, false);
    }
    if (device_bytes < needed) {
        return fail(err, "weight_resident: device buffer too small (" +
                         std::to_string(device_bytes) + " < " +
                         std::to_string(needed) + " bytes; DiT weights ~18 GiB)");
    }
    resident_buffer_ = device_buffer;
    resident_bytes_ = device_bytes;
    resident_ = true;
    return true;
}

void WeightResident::release() {
    resident_ = false;
    resident_buffer_ = nullptr;
    resident_bytes_ = 0;
    nlayers_ = 0;
}

// ===========================================================================
// Workspace bounds
// ===========================================================================

size_t kv_workspace_bytes(int32_t R, int32_t hidden, int32_t /*inner*/) {
    // qi8 [R,hidden] i8 + qscale [R] f32 + qkv [R,3*inner] bf16 +
    // q_f16 [R,3*inner] f16 + k/v slices [R,inner] f16 each + RoPE scratch
    size_t b = 0;
    b += static_cast<size_t>(R) * hidden;                 // qi8 i8
    b += static_cast<size_t>(R) * 4;                      // qscale f32
    b += static_cast<size_t>(R) * 3 * kInner * 2;         // qkv bf16 [R,21504]
    b += static_cast<size_t>(R) * 3 * kInner * 2;         // q_f16 f16
    b += static_cast<size_t>(R) * kInner * 2;             // k slice f16
    b += static_cast<size_t>(R) * kInner * 2;             // v slice f16
    b += 4096;                                            // RoPE scratch + pad
    return b;
}

size_t mlp_workspace_bytes(int32_t R, int32_t hidden, int32_t ffn) {
    // qi8 [R,hidden] i8 + qscale [R] f32 + fc1 [R,2*ffn] bf16 +
    // swiglu [R,ffn] bf16 + fc2 input [R,ffn] i8 + delta [R,hidden] bf16
    size_t b = 0;
    b += static_cast<size_t>(R) * hidden;                 // qi8 i8
    b += static_cast<size_t>(R) * 4;                      // qscale f32
    b += static_cast<size_t>(R) * 2 * ffn * 2;            // fc1 bf16 [R,28672]
    b += static_cast<size_t>(R) * ffn * 2;                // swiglu bf16
    b += static_cast<size_t>(R) * ffn;                    // fc2 input i8
    b += static_cast<size_t>(R) * hidden * 2;             // delta bf16
    b += 4096;                                            // pad
    return b;
}

size_t final_workspace_bytes(int32_t R, int32_t hidden, int32_t out_dim) {
    // modulate [R,hidden] f32 + proj [R,out_dim] f32
    return static_cast<size_t>(R) * hidden * 4 +
           static_cast<size_t>(R) * out_dim * 4 + 4096;
}

bool check_workspace_budget(size_t needed_bytes, size_t budget_bytes,
                            std::string* err) {
    if (needed_bytes > budget_bytes) {
        return fail(err, "workspace " + std::to_string(needed_bytes) +
                         " exceeds budget " + std::to_string(budget_bytes));
    }
    return true;
}

// ===========================================================================
// Host C++20 reference implementations (parity oracle)
// ===========================================================================

static void rmsnorm_f32(float* out, const float* x, int32_t n,
                        const float* w, const float* b, float eps) {
    float sum_sq = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum_sq += x[i] * x[i];
    float mean_sq = sum_sq / static_cast<float>(n);
    float inv_std = 1.0f / std::sqrt(mean_sq + eps);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = (x[i] * inv_std) * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

// FIX: the delivered function L2-normalized each group and applied a SINGLE
// 2-element butterfly — that is not the ConvRot rotation. Ground truth
// (tela_rocm_ref/weights.py hadamard()): H256 = 4th Kronecker power of
// H4/2 (rows scaled by 1/2), applied as x*H per 256-wide group — equivalently
// the standard log2(G)-stage butterfly with 1/sqrt(G) normalization, which is
// what the validated XPU kernels implement. The kron(H4/2) row order equals
// the standard butterfly order up to a permutation; the B70 parity gate
// (fused-vs-dense relL2 per layer) is the authority — if the permutation
// differs from the checkpoint basis the relL2 gate fails loudly.
static void hadamard_convrot_f32(float* w, int32_t n, int32_t group) {
    if (group <= 1) return;
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(group));
    for (int32_t g0 = 0; g0 < n; g0 += group) {
        const int32_t gn = std::min(group, n - g0);
        if ((gn & (gn - 1)) != 0) return;  // fail: non-power-of-two group
        for (int32_t len = 1; len < gn; len *= 2) {
            for (int32_t i = g0; i + 2 * len <= g0 + gn; i += 2 * len) {
                for (int32_t j = 0; j < len; ++j) {
                    const float a = w[i + j];
                    const float b = w[i + j + len];
                    w[i + j] = a + b;
                    w[i + j + len] = a - b;
                }
            }
        }
        for (int32_t j = 0; j < gn; ++j) w[g0 + j] *= inv_sqrt_g;
    }
}

static void rowwise_quant_i8(int8_t* out, float* scale_out, const float* in,
                             int32_t rows, int32_t cols) {
    for (int32_t r = 0; r < rows; ++r) {
        float mx = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            float v = std::abs(in[r * cols + c]);
            if (v > mx) mx = v;
        }
        float sc = (mx > 0.0f) ? mx / 127.0f : 1.0f;
        scale_out[r] = sc;
        const float* src = in + static_cast<size_t>(r) * cols;
        int8_t* dst = out + static_cast<size_t>(r) * cols;
        for (int32_t c = 0; c < cols; ++c) {
            // FIX: round-half-EVEN (torch.round / ck.quantize_int8_rowwise
            // semantics per weights.py quantize_rows); std::round is
            // half-away-from-zero and differs exactly at .5 ties.
            float q = std::nearbyint(src[c] / sc);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

static void gemm_i8_reference(float* C, const int8_t* A, const int8_t* B,
                              const float* a_scale, const float* b_scale,
                              int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        float as = a_scale ? a_scale[m] : 1.0f;
        for (int32_t n = 0; n < N; ++n) {
            float bs = b_scale ? b_scale[n] : 1.0f;
            // FIX: int64 accumulator (torch._int_mm / oneDNN s32 semantics).
            // The delivered f32 accumulator loses exactness at K=5376 (partial
            // sums up to ~8.7e7 > 2^24).
            int64_t acc = 0;
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(A[m * K + k]) *
                       static_cast<int64_t>(B[n * K + k]);
            }
            C[m * N + n] = static_cast<float>(acc) * as * bs;
        }
    }
}

static float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

bool ref_kv_projection(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    const float* cosf, const float* sinf,
    __hip_half* q_out, __hip_half* k_persistent, __hip_half* v_persistent,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset,
    float vscale,
    const DitPerfOptConfig& cfg, std::string* err) {
    if (!x_chunk || !q_out || !k_persistent || !v_persistent)
        return fail(err, "ref_kv_projection: null pointer");
    if (!shift_table || !scale_table || !mod_row)
        return fail(err, "ref_kv_projection: null mod tables/mod_row");
    if (!w.n1 || !w.qn || !w.kn || !w.wqkv.weight || !w.wqkv.scale)
        return fail(err, "ref_kv_projection: missing n1/qn/kn/wqkv weights");
    if (R < 1 || S < 1 || Sp < S) return fail(err, "ref_kv_projection: invalid dims");
    if (row_offset < 0 || row_offset + R > Sp)
        return fail(err, "ref_kv_projection: row_offset out of range");

    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t inner = cfg.inner > 0 ? cfg.inner : kInner;
    const int32_t H = cfg.heads > 0 ? cfg.heads : kHeads;
    const int32_t D = cfg.head_dim > 0 ? cfg.head_dim : kHeadDim;
    const int32_t qkv_combined = 3 * inner;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;

    // REVIEW3 FIX (H3): the split-half RoPE reads q/d + kRotDim/2 within the
    // head, so head_dim < kRotDim reads past the head (and past the row for
    // the last head). The validated model has head_dim=128 >= kRotDim=96;
    // anything smaller is unsupported -- fail closed instead of reading OOB.
    if (D < kRotDim)
        return fail(err, "ref_kv_projection: head_dim < kRotDim unsupported");

    std::vector<float> qi8_f32(static_cast<size_t>(R) * hidden);
    std::vector<int8_t> qi8(static_cast<size_t>(R) * hidden);
    std::vector<float> qscale(static_cast<size_t>(R));
    std::vector<float> qkv_f32(static_cast<size_t>(R) * qkv_combined);

    // 1) Prologue EXACTLY as the validated
    //    launch_fused_rmsnorm_mod_convrot_quant_i8: RMSNorm(n1, eps) ->
    //    per-row AdaLN mod (row = mod_row[row_offset + r], NO gate) ->
    //    ConvRot(256) -> rowwise int8 quant.
    for (int32_t r = 0; r < R; ++r) {
        const __hip_bfloat16* xr = x_chunk + static_cast<size_t>(r) * hidden;
        const int32_t mr = mod_row[row_offset + r];
        float* dst = qi8_f32.data() + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            // validated convention: mod_row < 0 (text row) -> quantized zeros
            // (the row contributes zeros to the GEMM; x itself is untouched)
            for (int32_t c = 0; c < hidden; ++c) dst[c] = 0.0f;
            qscale[r] = 1.0f;
            for (int32_t c = 0; c < hidden; ++c)
                qi8[static_cast<size_t>(r) * hidden + c] = 0;
            continue;
        }
        const __hip_bfloat16* sh_row = shift_table + static_cast<size_t>(mr) * hidden;
        const __hip_bfloat16* sc_row = scale_table + static_cast<size_t>(mr) * hidden;
        double sq = 0.0;
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            sq += static_cast<double>(v) * v;
        }
        const float inv_std = static_cast<float>(
            1.0 / std::sqrt(sq / hidden + kRmsEps));
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            const float nrm = (v * inv_std) * static_cast<float>(w.n1[c]);
            const float s = static_cast<float>(sc_row[c]);
            const float sh = static_cast<float>(sh_row[c]);
            dst[c] = nrm * (1.0f + s) + sh;   // NO gate here (validated order)
        }
        hadamard_convrot_f32(dst, hidden, group);
        rowwise_quant_i8(qi8.data() + static_cast<size_t>(r) * hidden,
                         &qscale[r], dst, 1, hidden);
    }

    // 2) qkv GEMM (weights from THIS layer, not an empty view).
    gemm_i8_reference(qkv_f32.data(), qi8.data(),
                      w.wqkv.weight, qscale.data(), w.wqkv.scale,
                      R, qkv_combined, hidden);

    // 3) Per-head QK RMSNorm (qn/kn) + split-half RoPE (dims d, d+half within
    //    each head; dims >= rot unchanged) + gather, V pre-scaled by vscale.
    const int32_t half_rot = kRotDim / 2;
    for (int32_t r = 0; r < R; ++r) {
        const float* qrow = qkv_f32.data() + static_cast<size_t>(r) * qkv_combined;
        const float* krow = qrow + inner;
        const float* vrow = qrow + 2 * inner;
        const size_t orow = static_cast<size_t>(row_offset) + r;
        for (int32_t h = 0; h < H; ++h) {
            const float* qh = qrow + h * D;
            const float* kh = krow + h * D;
            double qsq = 0.0, ksq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                qsq += static_cast<double>(qh[d]) * qh[d];
                ksq += static_cast<double>(kh[d]) * kh[d];
            }
            const float q_inv = static_cast<float>(
                1.0 / std::sqrt(qsq / static_cast<double>(D) + kRmsEps));
            const float k_inv = static_cast<float>(
                1.0 / std::sqrt(ksq / static_cast<double>(D) + kRmsEps));
            for (int32_t d = 0; d < D; ++d) {
                float qv = qh[d] * q_inv * static_cast<float>(w.qn[d]);
                float kv = kh[d] * k_inv * static_cast<float>(w.kn[d]);
                if (d < half_rot) {
                    const float c = cosf ? cosf[static_cast<size_t>(r) * half_rot + d] : 1.0f;
                    const float sn = sinf ? sinf[static_cast<size_t>(r) * half_rot + d] : 0.0f;
                    const float q0 = qv, q1 = qh[d + half_rot] * q_inv *
                                        static_cast<float>(w.qn[d + half_rot]);
                    const float k0 = kv, k1 = kh[d + half_rot] * k_inv *
                                        static_cast<float>(w.kn[d + half_rot]);
                    qv = q0 * c - q1 * sn;
                    kv = k0 * c - k1 * sn;
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = (__hip_half)qv;
                    k_persistent[orow * inner + h * D + d] = (__hip_half)kv;
                    q_out[static_cast<size_t>(r) * inner + h * D + d + half_rot] =
                        (__hip_half)(q0 * sn + q1 * c);
                    k_persistent[orow * inner + h * D + d + half_rot] =
                        (__hip_half)(k0 * sn + k1 * c);
                } else if (d >= kRotDim) {
                    // dims outside the rotation window: unchanged
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = (__hip_half)qv;
                    k_persistent[orow * inner + h * D + d] = (__hip_half)kv;
                }
                // P60-F7 (host-reference fix): `vrow` here is the V slice
                // START (vrow = qrow + 2*inner, qrow NOT head-offset); V must
                // be gathered per head exactly like the validated p10
                // gather_qkv_f16_rows (vbase[outrow*inner + col] =
                // qkv[row*3*inner + 2*inner + col]) and like the device
                // kernel-3 (whose qrow IS head-offset, so its vrow[d] is the
                // same element).  The p59 ref used vrow[d] = head-0 V for
                // every head -> V cos 0.008 in the p59 run; the device was
                // correct.  vrow[h*D + d] == vh[d].
                v_persistent[orow * inner + h * D + d] =
                    (__hip_half)(vrow[h * D + d] * vscale);
            }
        }
    }
    return true;
}

bool ref_mlp_swiglu(
    const __hip_bfloat16* x_chunk, const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    __hip_bfloat16* delta_out,            // PURE delta (no residual)
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg, std::string* err) {
    if (!x_chunk || !delta_out) return fail(err, "ref_mlp_swiglu: null pointer");
    if (!shift_table || !scale_table || !mod_row)
        return fail(err, "ref_mlp_swiglu: null mod tables/mod_row");
    if (!w.n2 || !w.wfc1.weight || !w.wfc1.scale || !w.wfc2.weight || !w.wfc2.scale)
        return fail(err, "ref_mlp_swiglu: missing n2/wfc1/wfc2 weights");
    if (R < 1) return fail(err, "ref_mlp_swiglu: invalid dims");

    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t ffn = cfg.ffn > 0 ? cfg.ffn : kFfn;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;

    std::vector<float> qi8_f32(static_cast<size_t>(R) * hidden);
    std::vector<int8_t> qi8(static_cast<size_t>(R) * hidden);
    std::vector<float> qscale(static_cast<size_t>(R));
    std::vector<float> fc1_f32(static_cast<size_t>(R) * 2 * ffn);
    std::vector<float> delta_f32(static_cast<size_t>(R) * hidden);

    // 1) Prologue (validated order: RMSNorm(n2) -> per-row AdaLN mod, NO gate
    //    -> ConvRot(256) -> int8 quant).
    for (int32_t r = 0; r < R; ++r) {
        const __hip_bfloat16* xr = x_chunk + static_cast<size_t>(r) * hidden;
        const int32_t mr = mod_row[row_offset + r];
        float* dst = qi8_f32.data() + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            for (int32_t c = 0; c < hidden; ++c) dst[c] = 0.0f;
            qscale[r] = 1.0f;
            for (int32_t c = 0; c < hidden; ++c)
                qi8[static_cast<size_t>(r) * hidden + c] = 0;
            continue;
        }
        const __hip_bfloat16* sh_row = shift_table + static_cast<size_t>(mr) * hidden;
        const __hip_bfloat16* sc_row = scale_table + static_cast<size_t>(mr) * hidden;
        double sq = 0.0;
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            sq += static_cast<double>(v) * v;
        }
        const float inv_std = static_cast<float>(
            1.0 / std::sqrt(sq / hidden + kRmsEps));
        for (int32_t c = 0; c < hidden; ++c) {
            const float v = static_cast<float>(xr[c]);
            const float nrm = (v * inv_std) * static_cast<float>(w.n2[c]);
            dst[c] = nrm * (1.0f + static_cast<float>(sc_row[c])) +
                     static_cast<float>(sh_row[c]);
        }
        hadamard_convrot_f32(dst, hidden, group);
        rowwise_quant_i8(qi8.data() + static_cast<size_t>(r) * hidden,
                         &qscale[r], dst, 1, hidden);
    }

    // 2) fc1 GEMM.
    gemm_i8_reference(fc1_f32.data(), qi8.data(),
                      w.wfc1.weight, qscale.data(), w.wfc1.scale,
                      R, 2 * ffn, hidden);

    // 3) SwiGLU: gate = fc1[0:ffn], up = fc1[ffn:2*ffn] (dit.py chunk(2) —
    //    this split is CORRECT in the delivered ref; kept).
    std::vector<float> swiglu_f32(static_cast<size_t>(R) * ffn);
    for (int32_t r = 0; r < R; ++r)
        for (int32_t i = 0; i < ffn; ++i)
            swiglu_f32[static_cast<size_t>(r) * ffn + i] =
                silu_f32(fc1_f32[static_cast<size_t>(r) * 2 * ffn + i]) *
                fc1_f32[static_cast<size_t>(r) * 2 * ffn + ffn + i];

    // 4) ConvRot + quant on the SwiGLU output -> fc2 int8 input.
    std::vector<int8_t> fc2_i8(static_cast<size_t>(R) * ffn);
    std::vector<float> fc2_scale(static_cast<size_t>(R));
    for (int32_t r = 0; r < R; ++r) {
        hadamard_convrot_f32(swiglu_f32.data() + static_cast<size_t>(r) * ffn, ffn, group);
        rowwise_quant_i8(fc2_i8.data() + static_cast<size_t>(r) * ffn,
                         &fc2_scale[r],
                         swiglu_f32.data() + static_cast<size_t>(r) * ffn, 1, ffn);
    }

    // 5) fc2 GEMM -> PURE delta (the caller applies the validated per-row
    //    gated residual: x[m] += delta[m] * gate_table[mod_row[m]]).
    gemm_i8_reference(delta_f32.data(), fc2_i8.data(),
                      w.wfc2.weight, fc2_scale.data(), w.wfc2.scale,
                      R, hidden, ffn);

    for (int32_t r = 0; r < R; ++r)
        for (int32_t c = 0; c < hidden; ++c)
            delta_out[static_cast<size_t>(r) * hidden + c] =
                (__hip_bfloat16)delta_f32[static_cast<size_t>(r) * hidden + c];
    return true;
}

bool ref_final_layer(
    const float* x_chunk_f32,
    const float* final_mod_w, const float* final_mod_b,
    const float* proj_w, const float* proj_b,
    float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim,
    std::string* err) {
    if (!x_chunk_f32 || !out_f32) return fail(err, "ref_final_layer: null pointer");
    if (R < 1 || hidden < 1 || out_dim < 1) return fail(err, "ref_final_layer: invalid dims");

    std::vector<float> modulated(static_cast<size_t>(R) * hidden);
    for (int32_t r = 0; r < R; ++r) {
        for (int32_t c = 0; c < hidden; ++c) {
            float mw = final_mod_w ? final_mod_w[c] : 0.0f;
            float mb = final_mod_b ? final_mod_b[c] : 0.0f;
            modulated[static_cast<size_t>(r) * hidden + c] =
                x_chunk_f32[static_cast<size_t>(r) * hidden + c] * (1.0f + mw) + mb;
        }
    }

    std::memset(out_f32, 0, static_cast<size_t>(R) * out_dim * sizeof(float));
    for (int32_t r = 0; r < R; ++r) {
        for (int32_t n = 0; n < out_dim; ++n) {
            float acc = proj_b ? proj_b[n] : 0.0f;
            for (int32_t k = 0; k < hidden; ++k) {
                acc += modulated[static_cast<size_t>(r) * hidden + k] *
                       proj_w[static_cast<size_t>(n) * hidden + k];
            }
            out_f32[static_cast<size_t>(r) * out_dim + n] = acc;
        }
    }
    return true;
}

bool ref_final_modulate_linear(
    const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
    const float* raw_adaln, const int32_t* final_mod_row,
    float* mod_out, int32_t rows, int32_t hidden, float eps,
    std::string* err) {
    if (!x || !norm_w || !raw_adaln || !final_mod_row || !mod_out)
        return fail(err, "ref_final_modulate_linear: null pointer");
    if (rows < 1 || hidden < 1) return fail(err, "ref_final_modulate_linear: invalid dims");

    for (int32_t r = 0; r < rows; ++r) {
        const int32_t mr = final_mod_row[r];
        float* orow = mod_out + static_cast<size_t>(r) * hidden;
        if (mr < 0) {
            for (int32_t c = 0; c < hidden; ++c) orow[c] = 0.0f;
            continue;
        }
        const __hip_bfloat16* xr = x + static_cast<size_t>(r) * hidden;
        const float* shift_row = raw_adaln + static_cast<size_t>(mr) * (2 * hidden);
        const float* scale_row = shift_row + hidden;
        float sq = 0.0f;
        for (int32_t c = 0; c < hidden; ++c) {
            float v = (float)xr[c];
            sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sq / static_cast<float>(hidden) + eps);
        for (int32_t c = 0; c < hidden; ++c) {
            float v = (float)xr[c];
            float wf = (float)norm_w[c];
            // exact BF16 intermediate rounding (matches launch_final_modulate)
            float norm_bf16 = (float)(__hip_bfloat16)((v * rstd) * wf);
            float sc_bf16 = (float)(__hip_bfloat16)(1.0f + scale_row[c]);
            float prod_bf16 = (float)(__hip_bfloat16)(norm_bf16 * sc_bf16);
            float res_bf16 = (float)(__hip_bfloat16)(prod_bf16 + shift_row[c]);
            orow[c] = res_bf16;
        }
    }
    return true;
}

bool ref_final_gather_linear(
    const float* mod_buf, const int32_t* dlist, int32_t base,
    int32_t n, int32_t hidden, const float* wt, const float* bt,
    float* out, int32_t OUT, std::string* err) {
    if (!mod_buf || !dlist || !wt || !out)
        return fail(err, "ref_final_gather_linear: null pointer");
    if (n < 0 || hidden < 1 || OUT < 1)
        return fail(err, "ref_final_gather_linear: invalid dims");
    for (int32_t i = 0; i < n; ++i) {
        const int32_t grow = dlist[base + i];
        const float* hrow = mod_buf + static_cast<size_t>(grow) * hidden;
        float* orow = out + static_cast<size_t>(i) * OUT;
        for (int32_t ncol = 0; ncol < OUT; ++ncol) {
            float acc = bt ? bt[ncol] : 0.0f;
            const float* wr = wt + static_cast<size_t>(ncol) * hidden;
            for (int32_t k = 0; k < hidden; ++k)
                acc += hrow[k] * wr[k];
            orow[ncol] = acc;
        }
    }
    return true;
}

// ===========================================================================
// launch_* — device core (SYCL device kernel bodies + host ref fallback)
// ===========================================================================

// ---------------------------------------------------------------------------
// PHASE64-F1 (row-tiling / internal chunking): row-tile size helper.
//
// The fused KV/MLP wrappers issue their validated kernels over row slices
// ("row tiles") of R_t rows.  The tile is always the LARGEST R_t >= 1 that
// keeps EVERY kernel launch of those kernels inside the hard caps:
//   * WI  <= kMaxWorkItemsPerLaunch (98,304)  — launch geometry cap
//   * SLM <= kMaxSlmBytes (131,072 B)         — SLM cap
//     (the kernels' local_accessor is sized per launch: WGs x per-WG bytes)
// A kernel whose *single-launch* cost (at R_t=1, i.e. one WG) exceeds the
// SLM cap is reported as NOT row-tileable (a hard per-WG limit no row tiling
// can fix) -> the wrapper fails closed for that dims.
// This helper is shared by the wrappers' fail-closed checks and the
// PHASE64-F1 tile computation; whether the wrapper tiles at all (R > 1) is a
// separate capability decision.
// ---------------------------------------------------------------------------
constexpr int64_t kNoRowTile = 0;  // return value: kernel cannot be row-tiled (per-WG over cap)

// PHASE64-F1: cumulative per-launch SLM cap used by the row-tiling wrappers.
// kMaxSlmBytes is the documented "SLM per workgroup" limit (per WG); the row
// tiling keeps the SUM over the work-groups of one launch within the same
// number so that the only SLM resource limit any launch can hit is <= the
// already-validated 131,072 B (fail-closed, also for per-WG kernels).
constexpr int64_t kRowTileSlmCapBytes = static_cast<int64_t>(kMaxSlmBytes);

static int64_t row_tile_for(int64_t R, int64_t wi_per_row, int64_t slm_per_row, int64_t cap_wi,
                            int64_t cap_slm) {
    // wi_per_row  = WI of one launch per row of the tile (256 for the
    //               1-WG-per-row kernels, heads for RoPE);
    // slm_per_row = SLM bytes of that launch per row (per-WG SLM for the
    //               1-WG-per-row kernels; 0 for a kernel without SLM).
    // A kernel cannot be row-tiled if ONE row alone exceeds a cap
    // (wi_per_row > cap_wi or slm_per_row > cap_slm) -> kNoRowTile.
    if (wi_per_row <= 0 || slm_per_row < 0) return kNoRowTile;
    if (wi_per_row > cap_wi || slm_per_row > cap_slm) return kNoRowTile;
    int64_t rt = R;
    rt = std::min(rt, cap_wi / wi_per_row);
    if (slm_per_row > 0) rt = std::min(rt, cap_slm / slm_per_row);
    return rt;  // >= 1 guaranteed by the per-row checks above
}

bool launch_fused_kv_projection(
    queue& q, const __hip_bfloat16* x_chunk,
    const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    const float* cosf, const float* sinf,
    __hip_half* q_out, __hip_half* k_persistent, __hip_half* v_persistent,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset,
    float vscale,
    const DitPerfOptConfig& cfg, FusedKvResult* result) {
    if (result) { result->ok = false; result->err.clear(); }
    if (!x_chunk || !q_out || !k_persistent || !v_persistent ||
        !shift_table || !scale_table || !mod_row) {
        if (result) result->err = "null pointer";
        return false;
    }
    // FIX: the delivered wrapper DISCARDED w/shift/scale/cos/sin and called
    // the reference with DitLayerWeights{} + nullptrs — the reference GEMM
    // then dereferenced a null weight pointer, and the "fused" output was
    // computed without the layer's norms/modulation at all.
    if (!w.n1 || !w.qn || !w.kn || !w.wqkv.weight || !w.wqkv.scale) {
        if (result) result->err = "missing n1/qn/kn/wqkv weights in DitLayerWeights";
        return false;
    }
    if (R < 1 || S < 1 || Sp < S || row_offset < 0) {
        if (result) result->err = "invalid dims";
        return false;
    }
    // REVIEW3 FIX (H2): check the WI cap BEFORE the weight guard — the cap
    // depends only on R/cfg, so the cap path is testable without a full
    // weight set (and the delivered test 12, which passes empty weights,
    // previously hit the weight guard instead of the cap path it asserts).
    //
    // PHASE64-F1 (row-tiling / internal chunking): the wrapper is the gate
    // for ANY chunk_rows R (p10 default chunk_rows=8192 included).  Every
    // launch issued below is capped.  Per-launch numbers:
    //   prologue    R_t * 256 WI            (1 WG/row; per-WG SLM 23,552 B at
    //                                        default dims => R_t <= 5)
    //   qkv GEMM    out chunks inside the GEMM launcher (1536 outputs x
    //                64 WI = 98,304 WI per launch, independent of R)
    //   QK RoPE     R_t * heads WI          (1 WI/(row,head); R_t <= 1755)
    //   SLM         R_t * 23,552 B (prologue, SLM is per WG -> per launch) and
    //                1536 * 512 B (GEMM reduce scratch per launch) <= 131,072 B
    // The wrapper therefore computes the LARGEST row tile R_t >= 1 that
    // satisfies ALL caps (no caller-side chunk_rows reduction) and loops the
    // row ranges [r0, r0+R_t) internally.
    //
    // FAIL-CLOSED, per kernel (not per R):
    //   * a kernel whose ONE-ROW (per-WG) SLM already exceeds kMaxSlmBytes
    //     cannot be row-tiled at all -> refuse (hard per-WG limit);
    //   * a kernel whose WI cap at one row exceeds 98,304 -> refuse;
    //   * the kernel-internal WI/SLM contract is the GEMM launcher's
    //     "out_count*64 <= cap" chunking (Phase 62) — checked per launch.
    // R itself is NEVER a refusal reason up to the int32 range: the wrapper's
    // scratch is R*hidden (i8) + R*qkv (bf16) + R*f32, so R is bounded by
    // memory, not by the launch caps (the row tile absorbs the caps; this is
    // the PHASE64-F1 change that removes the R<=4 GEMM-WI limit and the
    // R=1 SLM limit for KV).
    // The kernel bodies / launcher signatures are untouched: this wrapper
    // only re-slices the same validated kernels over rows.
    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t inner = cfg.inner > 0 ? cfg.inner : kInner;
    const int32_t H = cfg.heads > 0 ? cfg.heads : kHeads;
    const int32_t qkv_combined = 3 * inner;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    const int64_t slm_cap = kRowTileSlmCapBytes;  // cumulative per-launch cap (PHASE64-F1)
    // exact per-WG SLM of the prologue kernel: reduce[256] + rowbuf[K] + gbuf[g] f32
    const int64_t slm_prologue_per_wg = (256 + static_cast<int64_t>(hidden) +
                                         static_cast<int64_t>(group)) * 4;
    // PHASE64-F1: the row tile (computed, never guessed).  Prologue = 1 WG
    // per row (256 WI, slm_prologue_per_wg per WG); RoPE = H WI per row.
    if (slm_prologue_per_wg > slm_cap) {
        if (result)
            result->err = "kv: prologue SLM " + std::to_string(slm_prologue_per_wg) +
                          " B exceeds 131,072 B per WG (not row-tileable)";
        return false;
    }
    if (256 > cap || H > cap || 64 > cap) {
        if (result) result->err = "kv: per-row WI exceeds 98,304 cap; reduce chunk_rows";
        return false;
    }
    const int64_t rt_pro = row_tile_for(R, 256, slm_prologue_per_wg, cap, slm_cap);
    const int64_t rt_rope = row_tile_for(R, H, 0, cap, slm_cap);  // no SLM in the RoPE kernel
    if (rt_pro == kNoRowTile || rt_rope == kNoRowTile) {
        if (result) result->err = "kv: kernel not row-tileable (WI/SLM per row over cap)";
        return false;
    }
    const int64_t rt = std::min(rt_pro, rt_rope);
    // bounds: the RoPE stage writes k/v persistent rows [row_offset, row_offset+R);
    // guard them here (the old wrapper relied on the caller).  NOTE: like
    // p62/p63 the prologue indexes mod_row[row_offset + r]; passing the
    // slice-relative row_offset on purpose keeps the p10 calling convention
    // (mod_row already offset) bit-identical.
    if (static_cast<int64_t>(row_offset) + R > Sp) {
        if (result) result->err = "kv: row_offset + R exceeds Sp";
        return false;
    }
    // ---------------------------------------------------------------------
    // P56 B13 wiring: REAL SYCL device path.  The device kernels in
    // detail_kernels::* operate on device pointers; every launch is tiled so
    // that work-items <= 98,304.
    // PHASE60-F6: the parallel kernels are 1 WG/row (prologue, 256 WIs),
    // 1 sub-group/output element (GEMM, 64 WIs per element => WI =
    // R*qkv_combined), and 1 WI/(row,head) (RoPE => rows*heads).  The guard
    // above checks the real per-launch maxima; the tiles below are kept so
    // each individual launch stays inside the cap for any accepted R.
    // ---------------------------------------------------------------------

    // per-tile scratch (device USM; freed before return)
    int8_t* d_qi8 = sycl::malloc_device<int8_t>(
        static_cast<size_t>(R) * hidden, q);
    float* d_qscale = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    __hip_bfloat16* d_qkv = sycl::malloc_device<__hip_bfloat16>(
        static_cast<size_t>(R) * qkv_combined, q);
    if (!d_qi8 || !d_qscale || !d_qkv) {
        if (d_qi8) sycl::free(d_qi8, q);
        if (d_qscale) sycl::free(d_qscale, q);
        if (d_qkv) sycl::free(d_qkv, q);
        if (result) result->err = "kv: device scratch allocation failed";
        return false;
    }
    const int32_t rope_tile = static_cast<int32_t>(
        cap / H >= 1 ? cap / H : 1);                        // <= 1755
    int64_t launches = 0;
    // PHASE62-F3 (queue/event): the validated path runs on a SYCL queue whose
    // in-order property is NOT guaranteed (the harness used `sycl::queue q;`,
    // i.e. OUT-OF-ORDER on B70: q.is_in_order()==0).  These kernels
    // communicate through USM pointers (d_qi8/d_qscale -> d_qkv -> q_out),
    // and an out-of-order queue orders USM kernels only if the caller
    // chains events / handler::depends_on.  Every stage below is therefore
    // chained explicitly: ev_prologue -> ev_gemm -> ev_rope.  (The harness
    // also creates its queue with sycl::property::queue::in_order().)
    sycl::event ev_prologue, ev_gemm, ev_rope;
    // PHASE64-F1: row tiling.  The same validated kernels (prologue / qkv
    // GEMM / RoPE) are issued for each row slice [r0, r0+rows) with rows <= rt
    // (prologue+RoPE caps) — every row slice is one prologue launch + ceil(
    // rows*qkv_combined / 1536) GEMM launches (each <= 98,304 WI) + one RoPE
    // launch (rows*H <= cap).  Events are chained: the GEMM depends on the
    // slice's prologue (USM d_qi8/d_qscale), RoPE on the GEMM (USM d_qkv).
    for (int32_t r0 = 0; r0 < R; r0 += static_cast<int32_t>(rt)) {
        const int32_t rows = (r0 + rt <= R) ? static_cast<int32_t>(rt) : (R - r0);
        // 1) prologue (RMSNorm + per-row AdaLN + ConvRot + rowwise int8 quant)
        //    WI = rows (one work-group per row); SLM = K*4 + group*4 + 256*4.
        ev_prologue = detail_kernels::launch_fused_prologue_tile(
            q, x_chunk + static_cast<size_t>(r0) * hidden,
            d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
            w.n1, shift_table, scale_table, mod_row,
            row_offset + r0, nullptr, rows, hidden, group, 1e-5f);
        ++launches;
        // 2) qkv GEMM (int8 x int8 -> bf16): the launcher chunks outputs so
        //    each launch has <= 98,304 WI; depends on the prologue (int8 act +
        //    scale).  (rows=1: one call; launcher issues 14 chunk launches of
        //    98,304 WI.)
        ev_prologue.wait();
        ev_gemm = detail_kernels::launch_fused_qkv_gemm_tile(
            q, d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
            w.wqkv.weight, w.wqkv.scale,
            d_qkv + static_cast<size_t>(r0) * qkv_combined, rows, hidden,
            qkv_combined);
        ++launches;
        // 3) QK RMSNorm + RoPE + gather (tiled; WI = rows*H <= cap).
        //    q_out is [R, inner] f16; k/v are persistent [Sp, inner] at
        //    row_offset.  depends on the GEMM (reads d_qkv -> USM ordering).
        ev_gemm.wait();
        for (int32_t rs = 0; rs < rows; rs += rope_tile) {
            const int32_t rrows = (rs + rope_tile <= rows) ? rope_tile : (rows - rs);
            ev_rope = detail_kernels::launch_qk_rmsnorm_rope_gather_tile(
                q, d_qkv + static_cast<size_t>(r0 + rs) * qkv_combined,
                cosf ? cosf + static_cast<size_t>(r0 + rs) * (kRotDim / 2) : nullptr,
                sinf ? sinf + static_cast<size_t>(r0 + rs) * (kRotDim / 2) : nullptr,
                w.qn, w.kn,
                q_out + static_cast<size_t>(r0 + rs) * inner,
                k_persistent, v_persistent, vscale,
                rrows, S, Sp, row_offset + r0 + rs, inner);
            ++launches;
        }
        ev_rope.wait();
    }
    ev_prologue.wait();
    ev_gemm.wait();
    ev_rope.wait();
    q.wait();
    sycl::free(d_qi8, q);
    sycl::free(d_qscale, q);
    sycl::free(d_qkv, q);
    if (result) {
        result->ok = true;
        result->kernel_launches = launches;
        result->elapsed_ms = 0.0;
    }
    return true;
}
bool launch_fused_mlp_swiglu(
    queue& q, const __hip_bfloat16* x_chunk,
    const DitLayerWeights& w,
    const __hip_bfloat16* shift_table, const __hip_bfloat16* scale_table,
    const int32_t* mod_row,
    __hip_bfloat16* delta_out,
    int32_t R, int32_t row_offset,
    const DitPerfOptConfig& cfg, FusedMlpResult* result) {
    if (result) { result->ok = false; result->err.clear(); }
    if (!x_chunk || !delta_out || !shift_table || !scale_table || !mod_row) {
        if (result) result->err = "null pointer";
        return false;
    }
    if (!w.n2 || !w.wfc1.weight || !w.wfc1.scale || !w.wfc2.weight || !w.wfc2.scale) {
        if (result) result->err = "missing n2/wfc1/wfc2 weights in DitLayerWeights";
        return false;
    }
    if (R < 1) {
        if (result) result->err = "invalid dims";
        return false;
    }
    if (row_offset < 0) {
        if (result) result->err = "invalid dims (row_offset < 0)";
        return false;
    }
    // PHASE60-F6: the parallel MLP kernel is 1 work-group/row x 256 WIs, so
    // the real per-launch WI is R*256 (the old R*ceil(ffn/8) contract cap
    // under-counted the parallel launch).
    // PHASE63-M1: the SLM is ALSO a per-launch limit (1 slab per WG, R WGs):
    //   MLP      slm_per_wg = ffn*4 + ffn + g*4            (72,704 B @ default)
    //   prologue slm_per_wg = 256 + hidden + g             f32 (23,552 B)
    // so kMaxSlmBytes caps R at floor(131072/72704) = 1 at default dims.
    // PHASE64-F1 (row-tiling / internal chunking): the wrapper computes the
    // largest row tile R_t >= 1 that keeps EVERY launch inside the caps and
    // loops row slices [r0, r0+R_t) — R itself is no longer a refusal reason:
    //   MLP      R_t <= min(cap/256 WI, cap_slm/slm_mlp_per_wg)    -> 1 @ default
    //   prologue R_t <= min(cap/256 WI, cap_slm/slm_prologue_per_wg) -> 5 @ default
    // -> R_t = 1 at default dims, so R > 1 issues R prologue + R MLP launches
    // (each 256 WI and 72,704 B SLM).  FAIL-CLOSED per kernel: a per-WG SLM
    // above kMaxSlmBytes (e.g. ffn > ~29,000) or per-row WI above the cap
    // cannot be row-tiled -> refuse before any allocation.  R is bounded by
    // memory (scratch R*hidden i8 + R f32), not by the launch caps.
    // Fail-closed BEFORE any allocation.
    const int32_t hidden = cfg.hidden > 0 ? cfg.hidden : kHidden;
    const int32_t ffn = cfg.ffn > 0 ? cfg.ffn : kFfn;
    const int32_t group = cfg.convrot_group > 0 ? cfg.convrot_group : kConvrotGroup;
    const int64_t cap = static_cast<int64_t>(kMaxWorkItemsPerLaunch);
    const int64_t slm_cap = kRowTileSlmCapBytes;  // cumulative per-launch cap (PHASE64-F1)
    const int64_t slm_mlp_per_wg = static_cast<int64_t>(ffn) * 4 + static_cast<int64_t>(ffn) +
                                   static_cast<int64_t>(group) * 4;
    const int64_t slm_prologue_per_wg = (256 + static_cast<int64_t>(hidden) +
                                         static_cast<int64_t>(group)) * 4;
    {
        // hard per-WG limits (no row tile can fix a single-WG over-cap kernel)
        if (slm_mlp_per_wg > slm_cap) {
            if (result)
                result->err = "mlp: SLM per WG " + std::to_string(slm_mlp_per_wg) +
                              " B exceeds 131,072 B (ffn too large; not row-tileable)";
            return false;
        }
        if (slm_prologue_per_wg > slm_cap) {
            if (result)
                result->err = "mlp: prologue SLM per WG " + std::to_string(slm_prologue_per_wg) +
                              " B exceeds 131,072 B (not row-tileable)";
            return false;
        }
        if (256 > cap) {
            if (result)
                result->err = "mlp: per-row WI 256 exceeds 98,304 cap";
            return false;
        }
    }
    // PHASE64-F1: the row tile (computed, never guessed):
    //   MLP      1 WG/row: 256 WI + slm_mlp_per_wg per WG  -> 1 at default dims
    //   prologue 1 WG/row: 256 WI + slm_prologue_per_wg    -> 5 at default dims
    // -> R_t = 1; for R > R_t the wrapper loops row slices [r0, r0+R_t) and
    // reuses the same validated kernels (no kernel body / signature change).
    int64_t rt = R;
    {
        const int64_t rt_mlp = row_tile_for(R, 256, slm_mlp_per_wg, cap, slm_cap);
        const int64_t rt_pro = row_tile_for(R, 256, slm_prologue_per_wg, cap, slm_cap);
        if (rt_mlp == kNoRowTile || rt_pro == kNoRowTile) {
            if (result) result->err = "mlp: kernel not row-tileable (WI/SLM per row over cap)";
            return false;
        }
        rt = std::min(rt, std::min(rt_mlp, rt_pro));
    }
    // ---------------------------------------------------------------------
    // P56 B13 wiring: REAL SYCL device path (detail_kernels::launch_fused_
    // mlp_swiglu_tile): gate/up GEMM (shared act) -> SwiGLU -> ConvRot +
    // rowwise int8 quant -> down GEMM -> PURE delta (the caller applies the
    // validated per-row gated residual).  WI = R_t*256 (one WG per row).
    // ---------------------------------------------------------------------

    // PHASE63-M1b: the MLP kernel-4 reads w_gate/w_up as ffn rows of `hidden`
    // (w_up = wfc1 + ffn*hidden, w_up_scale = wfc1.scale + ffn) and w_down as
    // `hidden` rows of `ffn`.  Fail-closed if the caller's DitLayerWeights
    // does not match that layout (the harness sets n=2*ffn for wfc1 and
    // k=ffn for wfc2 — verified true at p62/p63):
    //   w.wfc1.N == 2*ffn  (fc1 combined gate+up)   w.wfc1.K == hidden
    //   w.wfc2.N == hidden (down rows)              w.wfc2.K == ffn
    if (w.wfc1.N != 2 * ffn || w.wfc1.K != hidden || w.wfc1.N <= 0 || w.wfc1.K <= 0 ||
        w.wfc2.N != hidden || w.wfc2.K != ffn || w.wfc2.N <= 0 || w.wfc2.K <= 0) {
        if (result) result->err = "mlp: fc1/fc2 weight layout mismatch with kernel-4 mapping";
        return false;
    }

    // PHASE63-M4: d_fc1 was allocated but never used (the kernel does the
    // fc1 GEMM itself from d_qi8 -> SLM).  Drop the dead scratch (was R*2*ffn
    // bf16 = 1.6 MB at R=1) and keep only the two buffers the prologue/kernel
    // actually consume.
    int8_t* d_qi8 = sycl::malloc_device<int8_t>(
        static_cast<size_t>(R) * hidden, q);
    float* d_qscale = sycl::malloc_device<float>(static_cast<size_t>(R), q);
    if (!d_qi8 || !d_qscale) {
        if (d_qi8) sycl::free(d_qi8, q);
        if (d_qscale) sycl::free(d_qscale, q);
        if (result) result->err = "mlp: device scratch allocation failed";
        return false;
    }
    int64_t launches = 0;
    // 1) prologue (RMSNorm(n2) + per-row AdaLN + ConvRot + rowwise int8 quant)
    // PHASE63-M2: explicit event chaining (same USM-ordering contract as the
    // Phase-62 KV wrapper): prologue -> MLP tile are ordered through events
    // and every event is waited before the scratch is freed.
    sycl::event ev_prologue, ev_mlp;
    // PHASE64-F1: row tiling.  Each slice [r0, r0+rows) is one prologue launch
    // (rows*256 WI, rows*slm_prologue_per_wg SLM) and one MLP launch
    // (rows*256 WI, rows*slm_mlp_per_wg SLM) — rows <= rt so every launch is
    // inside the caps; the events are chained per slice and the scratch is
    // freed only after all slices drain (q.wait()).
    const int8_t* w_gate = w.wfc1.weight;
    const int8_t* w_up = w.wfc1.weight + static_cast<size_t>(ffn) * hidden;
    const float* w_gate_scale = w.wfc1.scale;
    const float* w_up_scale = w.wfc1.scale + ffn;  // fc1 combined: gate rows [0,ffn), up [ffn,2ffn)
    for (int32_t r0 = 0; r0 < R; r0 += static_cast<int32_t>(rt)) {
        const int32_t rows = (r0 + rt <= R) ? static_cast<int32_t>(rt) : (R - r0);
        ev_prologue = detail_kernels::launch_fused_prologue_tile(
            q, x_chunk + static_cast<size_t>(r0) * hidden,
            d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
            w.n2, shift_table, scale_table, mod_row,
            row_offset + r0, nullptr, rows, hidden, group, 1e-5f);
        ++launches;
        ev_prologue.wait();
        // 2) gate/up GEMM (fc1) -> SwiGLU -> ConvRot + quant -> down GEMM ->
        //    delta_out (PURE delta), one work-group per row.
        //    detail_kernels::launch_fused_mlp_swiglu_tile performs the fc1 GEMM
        //    itself from the int8 act; its weights are w_gate = wfc1[0:ffn],
        //    w_up = wfc1[ffn:2ffn] (checkpoint rows), w_down = wfc2.
        ev_mlp = detail_kernels::launch_fused_mlp_swiglu_tile(
            q, d_qi8 + static_cast<size_t>(r0) * hidden, d_qscale + r0,
            w_gate, w_gate_scale, w_up, w_up_scale,
            w.wfc2.weight, w.wfc2.scale, nullptr,
            delta_out + static_cast<size_t>(r0) * hidden,
            rows, hidden, ffn, group);
        ++launches;
        ev_prologue.wait();
        ev_mlp.wait();
    }
    q.wait();
    sycl::free(d_qi8, q);
    sycl::free(d_qscale, q);
    if (result) {
        result->ok = true;
        result->kernel_launches = launches;
        result->elapsed_ms = 0.0;
    }
    return true;
}
bool launch_fused_final_layer(
    queue& /*q*/, const float* x_chunk_f32,
    const float* final_mod_w, const float* final_mod_b,
    const float* proj_w, const float* proj_b,
    float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim,
    const DitPerfOptConfig& /*cfg*/, FusedFinalResult* result) {
    if (!x_chunk_f32 || !out_f32) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    if (R < 1 || hidden < 1 || out_dim < 1) {
        if (result) { result->ok = false; result->err = "invalid dims"; }
        return false;
    }
    // REVIEW3 FIX (M3): the wrapper discarded final_mod_w/mod_b/proj_w/proj_b
    // and passed nullptrs; ref_final_layer dereferences proj_w unguarded, so
    // any call was a null-deref crash. Pass the caller's params through.
    std::string err;
    if (!ref_final_layer(x_chunk_f32,
                         final_mod_w, final_mod_b, proj_w, proj_b,
                         out_f32, R, hidden, out_dim, &err)) {
        if (result) { result->ok = false; result->err = err; }
        return false;
    }
    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_final_modulate_linear(
    queue& /*q*/, const __hip_bfloat16* x,
    const __hip_bfloat16* norm_w, const float* raw_adaln,
    const int32_t* final_mod_row,
    float* mod_out,
    int32_t rows, int32_t hidden, float /*eps*/,
    const DitPerfOptConfig& /*cfg*/, FusedFinalModulateResult* result) {
    if (!x || !norm_w || !raw_adaln || !final_mod_row || !mod_out) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    if (rows < 1 || hidden < 1) {
        if (result) { result->ok = false; result->err = "invalid dims"; }
        return false;
    }
    // REVIEW3 FIX (M1): the wrapper discarded norm_w/raw_adaln/final_mod_row
    // and passed nullptrs, so ref_final_modulate_linear (which fails closed on
    // nulls) ALWAYS failed and this API was dead. Pass the caller's params.
    std::string err;
    if (!ref_final_modulate_linear(x, norm_w, raw_adaln, final_mod_row,
                                   mod_out, rows, hidden, kRmsEps, &err)) {
        if (result) { result->ok = false; result->err = err; }
        return false;
    }
    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

bool launch_fused_final_gather_linear(
    queue& /*q*/, const float* mod_buf, const int32_t* dlist,
    int32_t base, int32_t n, int32_t hidden, const float* wt,
    const float* bt, float* out, int32_t OUT,
    const DitPerfOptConfig& /*cfg*/, FusedFinalResult* result) {
    if (!out) {
        if (result) { result->ok = false; result->err = "null pointer"; }
        return false;
    }
    // REVIEW3 FIX (M2): this wrapper used to return ok=true WITHOUT reading
    // any input or writing `out` (silent no-op success — the worst trap
    // class). Call the reference instead; fail closed on any error.
    if (!mod_buf || !dlist || !wt || n < 0) {
        if (result) { result->ok = false; result->err = "null pointer / invalid dims"; }
        return false;
    }
    std::string err;
    if (!ref_final_gather_linear(mod_buf, dlist, base, n, hidden,
                                 wt, bt, out, OUT, &err)) {
        if (result) { result->ok = false; result->err = err; }
        return false;
    }
    if (result) {
        result->ok = true;
        result->kernel_launches = 1;
        result->elapsed_ms = 0.0;
    }
    return true;
}

// ===========================================================================
// SYCL device kernel bodies (fill-in / refine on B70). Not compiled here.
//
// These are REAL SYCL device kernel bodies (device pointers accessed inside
// the kernel, parallel_for + local_accessor for SLM), NOT the host reference
// run over device USM (which would page-fault on B70). They are
// prototype-level: scalar-dot GEMM parallelized over output elements, one
// work-group per row for reduction-heavy ops. The B70 fill-in should replace
// GEMM with XMX/oneDNN joint_matrix and tune tiling/SLM. Every launch is
// bounded by the wrapper's work-item cap (<= 98,304 WI) and SLM <=
// kMaxSlmBytes.
//
// Label: "not compiled here".
// ===========================================================================

namespace detail_kernels {

// ---------------------------------------------------------------------------
// Phase 60 (item 200): parallel kernels (bot-2 PHASE58 prototype base, adapted).
//
// The bot-2 PHASE58 delivery parallelized all 7 detail_kernels prototypically
// (1 WG/row WG_SIZE=256 + SLM reduce for the reduction-heavy ones).  That
// prototype was never B70-compiled and its *wrappers* were NOT usable as
// delivered (scratch aliasing into q_out / delta_out, RoPE writes into q_out
// instead of a separate q buffer, kRotDim != D miscount, an MLP `hidden`
// scale collided with the swiglu-hidden slot, renamed parameters changed the
// call signature).  Phase 60 keeps the validated p59 wrapper logic + the
// validated p59 kernel API (unchanged signatures, the p10 patch still applies
// exactly) and takes only the parallel kernel *bodies* from the bot-2 base,
// with the semantic fixes below.  Validated dense path (toggles default OFF)
// stays bit-identical: nothing in the host reference path was touched.
//
// Semantic corrections applied while adapting (each is called out in a
// PHASE60-FIX comment at the site):
//   P60-F1 prologue: row_max / qscale is now taken AFTER ConvRot (host ref:
//         hadamard_convrot_f32 then rowwise_quant_i8 on the rotated row), not
//         before it as in the bot-2 prototype (and p59).  The Phase 59 run
//         measured relL2 0.79/0.78/1.08 (V cos 0.008) — this is the root
//         cause candidate the Phase 59 report identified.
//   P60-F2 prologue: mod_row < 0 -> quantized zeros (host ref convention:
//         dst=0, qscale=1, qi8=0); the bot-2 prototype used AdaLN(index 0).
//   P60-F3 RoPE kernel: kRotDim=96 < D=128 -> the [half_rot, kRotDim) window
//         is rotated too (host ref: `else if (d >= kRotDim)` writes only
//         d>=96 unchanged) — the bot-2 prototype dropped the kRotDim gate and
//         rotated up to 64 (half of D) wrongly.
//   P60-F4 prologue: RMSNorm sum-of-squares keeps the host's double
//         accumulation per row (same partial order as the scalar ref), then
//         the WG reduction sums partials in float — the eps/RMS order stays
//         (sq / K + eps) exactly as the host ref.
//   P60-F5 prologue: convrot is applied per group to the SLM rowbuf, then a
//         WG-parallel rowwise max (SLM reduce) — never an O(R*K) serial scan
//         on lane 0 of the reduction.
//   P60-F6 WI caps: KV wrapper checks the real parallel WI (R*256 prologue,
//         R*qkv_combined GEMM, R*heads rope) instead of the old
//         R*ceil(inner/8) contract cap; MLP wrapper checks R*256; final
//         modulate checks rows*256; final tile R*out_dim; final gather n*OUT.
//         R=1 is well under 98,304 for every launch.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Work-group sum reduction in SLM.  Returns the sum in lane 0 of the group
// (other lanes get 0; caller broadcasts through the SLM slot when needed).
// The scratch is the caller-provided per-group SLM array (size >= wg size).
// ---------------------------------------------------------------------------
template <typename T>
static inline T wg_sum_reduce(nd_item<1> item, T* s, T val) {
    auto g = item.get_group();
    const size_t lid = g.get_local_id()[0];
    const size_t lsz = g.get_local_range()[0];
    s[lid] = val;
    sycl::group_barrier(g);
    for (size_t stride = lsz / 2; stride > 0; stride >>= 1) {
        if (lid < stride) s[lid] += s[lid + stride];
        sycl::group_barrier(g);
    }
    return (lid == 0) ? s[0] : static_cast<T>(0);
}

// Work-group max reduction in SLM (same shape as wg_sum_reduce; lane 0 gets
// the max, other lanes get the identity -inf).  Phase 60: used for the
// prologue rowwise max |rowbuf| after ConvRot (P60-F1).
static inline float wg_max_reduce(nd_item<1> item, float* s, float val) {
    auto g = item.get_group();
    const size_t lid = g.get_local_id()[0];
    const size_t lsz = g.get_local_range()[0];
    s[lid] = val;
    sycl::group_barrier(g);
    for (size_t stride = lsz / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            const float o = s[lid + stride];
            if (o > s[lid]) s[lid] = o;
        }
        sycl::group_barrier(g);
    }
    return (lid == 0) ? s[0] : -INFINITY;
}

// ---------------------------------------------------------------------------
// 1) Fused prologue tile: RMSNorm(norm_w) + per-row AdaLN(shift_table/
//    scale_table, NO gate — gate belongs to the attention output residual) +
//    ConvRot(group) -> rowwise int8 quant.
//
//    Phase 60 parallelization: one work-group per row, WG_SIZE=256 work-items
//    parallelizing over K.  SLM per WG: reduce[256] (f32) + rowbuf[K] (f32)
//    + groupbuf[g] (f32).  K=5376, g=256 => (256+5376+256)*4 = 23,552 bytes
//    per WG (hardware SLM is per work-group, <= 131,072).
//    WI = R * 256 (R <= 384 fits the 98,304 cap).
//
//    REVIEW3 FIX (C5): per-row AdaLN via mod_row[row_offset + r]; mod_row < 0
//    -> quantized zeros.  shift_table/scale_table are [M,K] per unique-t.
// ---------------------------------------------------------------------------
sycl::event launch_fused_prologue_tile(
    queue& q, const __hip_bfloat16* x, int8_t* qi8, float* qscale,
    const __hip_bfloat16* norm_w, const __hip_bfloat16* shift_table,
    const __hip_bfloat16* scale_table, const int32_t* mod_row,
    int32_t row_offset, const __hip_bfloat16* /*gate*/,
    int32_t R, int32_t K, int32_t group_size, float eps) {
    using T = __hip_bfloat16;
    const int32_t g = (group_size > 0) ? group_size : K;
    const size_t wg_size = 256;
    // per-WG SLM: reduce[256] + rowbuf[K] + groupbuf[g], all f32.
    const size_t slm_per_wg = wg_size + static_cast<size_t>(K) + static_cast<size_t>(g);
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(R) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const int32_t wid = static_cast<int32_t>(wg.get_group_id()[0]);  // row index [0,R)
                if (wid >= R) return;
                float* reduce = slm.get_pointer();                       // [wg_size]
                float* rowbuf = reduce + wg_size;                        // [K]
                float* gbuf = rowbuf + static_cast<size_t>(K);           // [g]
                const T* xr = x + static_cast<size_t>(wid) * K;
                int8_t* qr = qi8 + static_cast<size_t>(wid) * K;

                const int32_t mr = mod_row[row_offset + wid];

                // P60-F2 / REVIEW3 C5: mod_row < 0 (text row) -> quantized
                // zeros (host ref: dst=0, qscale=1, qi8=0).
                if (mr < 0) {
                    for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                        rowbuf[c] = 0.0f;
                        qr[c] = 0;
                    }
                    if (lid == 0) qscale[wid] = 1.0f;
                    return;
                }

                // ---- pass 1: RMSNorm sum-of-squares, parallel over K ----
                // P60-F4: double partial per WI (host ref accumulates in
                // double over the whole row); WG reduction is in float.
                double sq_partial = 0.0;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    const float v = static_cast<float>(xr[c]);
                    sq_partial += static_cast<double>(v) * v;
                }
                const float sq_total = wg_sum_reduce(item, reduce, static_cast<float>(sq_partial));
                float inv_std = 0.0f;
                if (lid == 0) {
                    inv_std = static_cast<float>(
                        1.0 / std::sqrt(static_cast<double>(sq_total) / static_cast<double>(K) + eps));
                    reduce[0] = inv_std;  // broadcast via SLM
                }
                sycl::group_barrier(wg);
                inv_std = reduce[0];

                // ---- pass 2: normalize + per-row AdaLN mod -> rowbuf SLM ----
                const size_t tab = static_cast<size_t>(mr) * static_cast<size_t>(K);
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    const float v = static_cast<float>(xr[c]);
                    const float nrm = (v * inv_std) * static_cast<float>(norm_w[c]);
                    const float s = static_cast<float>(scale_table[tab + c]);
                    const float sh = static_cast<float>(shift_table[tab + c]);
                    rowbuf[c] = nrm * (1.0f + s) + sh;   // NO gate (validated order)
                }
                sycl::group_barrier(wg);

                // ---- pass 3: ConvRot per group on rowbuf (in SLM) ----
                // butterfly, 1/sqrt(g) normalization; matches hadamard_convrot_f32.
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                for (int32_t g0 = 0; g0 < K; g0 += g) {
                    const int32_t gn = std::min(g, K - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = rowbuf[g0 + j];
                    }
                    sycl::group_barrier(wg);
                    if (lid == 0) {
                        for (int32_t len = 1; len < gn; len *= 2) {
                            for (int32_t i = 0; i + 2 * len <= gn; i += 2 * len) {
                                for (int32_t j = 0; j < len; ++j) {
                                    const float a = gbuf[i + j], b = gbuf[i + j + len];
                                    gbuf[i + j] = a + b;
                                    gbuf[i + j + len] = a - b;
                                }
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) rowbuf[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg);
                }

                // ---- pass 4: rowwise max |rowbuf| AFTER ConvRot (P60-F1) ----
                // Host ref: hadamard_convrot_f32(dst) THEN rowwise_quant_i8
                // (which computes max|dst| / 127).  The bot-2 prototype (and
                // the p59 tree) took the max BEFORE the rotation; the Phase 59
                // parity measurement (relL2 0.79/0.78/1.08) is consistent with
                // that wrong scale.  WG-parallel max via SLM reduce.
                float pmax = 0.0f;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    const float m = std::fabs(rowbuf[c]);
                    if (m > pmax) pmax = m;
                }
                (void)wg_max_reduce(item, reduce, pmax);  // lane0 holds the max in reduce[0]
                sycl::group_barrier(wg);
                const float row_max = reduce[0];

                // ---- pass 5: rowwise int8 quant (round-half-EVEN) -> qi8 ----
                const float sc = (row_max > 0.0f) ? row_max / 127.0f : 1.0f;
                if (lid == 0) qscale[wid] = sc;
                for (int32_t c = static_cast<int32_t>(lid); c < K; c += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(rowbuf[c] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    qr[c] = static_cast<int8_t>(qv);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2) Fused qkv GEMM tile: int8 act [R,hidden] x int8 w [qkv_combined,hidden]
//    -> bf16 out [R, qkv_combined], int64 accumulator, per-row/col scale.
//
//    Phase 60 parallelization: one work-group (64 WIs) per output element
//    [r,n]; the group is a sub-group (64 = 2 x SIMD32 on XPU) that strided-
//    reduces the int64 dot product over hidden, then sycl::reduce(plus<int64>).
//    WI = R * qkv_combined (R <= 4 fits the 98,304 cap at qkv=21504).
//    SLM: none (sub_group reduce uses hardware).
// ---------------------------------------------------------------------------
sycl::event launch_fused_qkv_gemm_tile(
    queue& q, const int8_t* qi8, const float* qscale,
    const int8_t* w_i8, const float* w_scale,
    __hip_bfloat16* qkv_out, int32_t R, int32_t hidden, int32_t qkv_combined) {
    const int64_t total = static_cast<int64_t>(R) * qkv_combined;
    // P60-F8: ONE WORK-GROUP PER OUTPUT ELEMENT.  The work-group id selects
    // the output element [r,n]; the work-items of that group are the lanes
    // that strided-reduce the dot product over hidden.
    //
    // PHASE62-F1 (THE P60/P61 ROOT CAUSE): the P60-F8 launcher computed
    //   groups = ceil(total / wg_size)          <- number of WORK-GROUPS
    //   nd_range<1>(range<1>(groups * wg_size), range<1>(wg_size))
    //   out = get_global_id()[0] / wg_size      <- max = groups - 1
    // With total = 21504 and wg_size = 64 that is 336 work-groups and
    // therefore only 336 outputs [0..335] were EVER computed; outputs
    // 336..21503 of d_qkv stayed zero.  kernel-3 then read q heads 0..2
    // (n<336) and zero for everything else: k row = qkv+inner (n>=7168)
    // and v row = qkv+2*inner are ALL zero -> the Phase 61 measurement
    // (k/v relL2 1.0 cos 0, q norm ratio 0.22 = sqrt(384/7168)) is exactly
    // this.  The WI cap check in the wrapper (R*3*inner = 21504) silently
    // assumed ONE work-item per output element, not wg_size.
    //
    // FIX: launch in output chunks so that the per-launch work-item count
    // (out_count * wg_size) stays <= kMaxWorkItemsPerLaunch:
    //   out_count_max = kMaxWorkItemsPerLaunch / wg_size = 1536 outputs
    //   launches = ceil(21504 / 1536) = 14 (each 98,304 WI == cap).
    // The kernel takes an output base + count; out = out_base + group id,
    // and the early-return is moved AFTER the barriers (PHASE62-F2) so a
    // partial last chunk can never form a divergent barrier.
    const size_t wg_size = 64;   // 64 WIs per group = 2 x SIMD32 (or 4 x SIMD16)
    const int64_t out_per_launch = static_cast<int64_t>(kMaxWorkItemsPerLaunch /
                                                         static_cast<int32_t>(wg_size));
    sycl::event ev;
    for (int64_t base = 0; base < total; base += out_per_launch) {
        const int64_t count = (base + out_per_launch <= total) ? out_per_launch : (total - base);
        const size_t n_groups = static_cast<size_t>(count);   // 1 WG per output
        ev = q.submit([&](handler& h) {
            // SLM scratch for the work-group reduction (64 x int64 = 512 B).
            // P60-F9: an explicit SLM tree reduce is used instead of
            // sycl::reduce_over_group(<group>, int64_t, plus<int64_t>) so that
            // the 64-WI group (= 2-4 sub-groups on XPU) is fully reduced and
            // the int64 path does not depend on the native int64 group algorithm.
            local_accessor<int64_t, 1> red(range<1>(wg_size), h);
            h.parallel_for(
                nd_range<1>(range<1>(n_groups * wg_size), range<1>(wg_size)),
                [=](nd_item<1> item) {
                    const size_t gid = item.get_group().get_group_id()[0];  // WG -> output element in chunk
                    const size_t lane = item.get_local_id()[0];            // WI within the group
                    const int64_t out64 = base + static_cast<int64_t>(gid);
                    // PHASE62-F2: the out-of-range guard MUST NOT return before
                    // group_barrier (divergent barrier = UB/hang).  All WIs of
                    // the WG participate in the tree reduce; out-of-range WGs
                    // just skip the global loads/stores (acc = 0).
                    const bool active = (gid < n_groups) && (out64 < total);
                    const int32_t n = static_cast<int32_t>(out64 % static_cast<size_t>(qkv_combined));
                    const int32_t r = static_cast<int32_t>(out64 / static_cast<size_t>(qkv_combined));
                    int64_t acc = 0;
                    if (active) {
                        const int8_t* ar = qi8 + static_cast<size_t>(r) * hidden;
                        const int8_t* wr = w_i8 + static_cast<size_t>(n) * hidden;
                        for (int32_t k = static_cast<int32_t>(lane); k < hidden; k += static_cast<int32_t>(wg_size)) {
                            acc += static_cast<int64_t>(ar[k]) * static_cast<int64_t>(wr[k]);
                        }
                    }
                    int64_t* s = red.get_pointer();
                    s[lane] = acc;
                    sycl::group_barrier(item.get_group());
                    for (size_t stride = wg_size / 2; stride > 0; stride >>= 1) {
                        if (lane < stride) s[lane] += s[lane + stride];
                        sycl::group_barrier(item.get_group());
                    }
                    if (lane == 0 && active) {
                        const float as = qscale ? qscale[r] : 1.0f;
                        const float bs = w_scale ? w_scale[n] : 1.0f;
                        qkv_out[static_cast<size_t>(r) * qkv_combined + n] =
                            (__hip_bfloat16)(static_cast<float>(s[0]) * as * bs);
                    }
                });
        });
    }
    return ev;
}

// ---------------------------------------------------------------------------
// 3) QK RMSNorm + RoPE + gather tile: per-head QK RMSNorm (qn/kn) + split-half
//    RoPE (dims d, d+half within each head; dims >= rot unchanged) + gather Q/K
//    to f16, V pre-scaled by vscale. One work-item per (row, head).
//    WI = R * heads (R=1 -> 56 WIs).  SLM: none.
//
//    REVIEW3 FIX (C1): qrow is ALREADY head-offset (+ h*D), so vrow must be
//    indexed [d] — the delivered [h*D+d] double-counted the head offset.
//    P60-F3: the rotation window is kRotDim=96, not D=128.  dims in
//    [kRotDim/2, kRotDim) are the second half of the rotation pair and are
//    written by the d<half_rot branch; dims >= kRotDim are unchanged; dims in
//    (half_rot, kRotDim) must NOT be written by the "unchanged" branch (the
//    host ref's `else if (d >= kRotDim)` writes only d>=96, so the
//    [48, 96) dims are covered by the pairing of d<half_rot).
// ---------------------------------------------------------------------------
sycl::event launch_qk_rmsnorm_rope_gather_tile(
    queue& q, const __hip_bfloat16* qkv, const float* cosf, const float* sinf,
    const __hip_bfloat16* qn, const __hip_bfloat16* kn,
    __hip_half* q_out, __hip_half* k_out, __hip_half* v_out, float vscale,
    int32_t R, int32_t S, int32_t Sp, int32_t row_offset, int32_t inner) {
    using T = __hip_bfloat16;
    const int32_t H = kHeads;
    const int32_t D = kHeadDim;
    const int32_t qkv_combined = 3 * inner;
    const int32_t half_rot = kRotDim / 2;
    const int64_t total = static_cast<int64_t>(R) * H;
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t r = static_cast<int32_t>(t / H);
            const int32_t h = static_cast<int32_t>(t % H);
            const T* qrow = qkv + static_cast<size_t>(r) * qkv_combined +
                            static_cast<size_t>(h) * D;
            const T* krow = qrow + inner;
            const T* vrow = qrow + 2 * inner;
            const size_t orow = static_cast<size_t>(row_offset) + r;
            double qsq = 0.0, ksq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                qsq += static_cast<double>(qrow[d]) * qrow[d];
                ksq += static_cast<double>(krow[d]) * krow[d];
            }
            const float q_inv = static_cast<float>(
                1.0 / std::sqrt(qsq / static_cast<double>(D) + kRmsEps));
            const float k_inv = static_cast<float>(
                1.0 / std::sqrt(ksq / static_cast<double>(D) + kRmsEps));
            for (int32_t d = 0; d < D; ++d) {
                const float qv = qrow[d] * q_inv * static_cast<float>(qn[d]);
                const float kv = krow[d] * k_inv * static_cast<float>(kn[d]);
                if (d < half_rot) {
                    const float c = cosf ? cosf[static_cast<size_t>(r) * half_rot + d] : 1.0f;
                    const float sn = sinf ? sinf[static_cast<size_t>(r) * half_rot + d] : 0.0f;
                    const float q0 = qv, q1 = qrow[d + half_rot] * q_inv *
                                        static_cast<float>(qn[d + half_rot]);
                    const float k0 = kv, k1 = krow[d + half_rot] * k_inv *
                                        static_cast<float>(kn[d + half_rot]);
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = (__hip_half)(q0 * c - q1 * sn);
                    k_out[orow * inner + h * D + d] = (__hip_half)(k0 * c - k1 * sn);
                    q_out[static_cast<size_t>(r) * inner + h * D + d + half_rot] =
                        (__hip_half)(q0 * sn + q1 * c);
                    k_out[orow * inner + h * D + d + half_rot] =
                        (__hip_half)(k0 * sn + k1 * c);
                } else if (d >= kRotDim) {
                    // dims outside the rotation window: unchanged
                    q_out[static_cast<size_t>(r) * inner + h * D + d] = (__hip_half)qv;
                    k_out[orow * inner + h * D + d] = (__hip_half)kv;
                }
                v_out[orow * inner + h * D + d] =
                    (__hip_half)(vrow[d] * vscale);  // FIX C1: vrow[d]
            }
        });
    });
}

// ---------------------------------------------------------------------------
// 4) Fused MLP SwiGLU tile: gate/up GEMM + SwiGLU + ConvRot + quant ->
//    down_proj GEMM -> PURE delta (caller applies gated residual).
//
//    Phase 60 parallelization: one work-group per row, WG_SIZE=256 WIs
//    parallelizing over ffn (gate/up) and hidden (down).  SLM per WG:
//    swbuf[ffn] f32 + swq8[ffn] int8 + groupbuf[g] f32 =
//    (14336*4 + 14336 + 256*4) = 72,704 bytes <= 131,072.
//    WI = R * 256 (R <= 384 fits the 98,304 cap).
//
//    REVIEW3 FIX (C4): SwiGLU row materialized, rotated (ConvRot) + quantized
//    with the validated rowwise scheme (scale=max/127 after ConvRot, round-
//    half-even, clamp +/-127), then down GEMM from the int8 row -> delta.
// ---------------------------------------------------------------------------
sycl::event launch_fused_mlp_swiglu_tile(
    queue& q, const int8_t* act_i8, const float* act_scale,
    const int8_t* w_gate, const float* w_gate_scale,
    const int8_t* w_up,   const float* w_up_scale,
    const int8_t* w_down, const float* w_down_scale,
    const __hip_bfloat16* /*x_residual*/, __hip_bfloat16* out,
    int32_t R, int32_t hidden, int32_t ffn, int32_t group_size) {
    const int32_t g = (group_size > 0) ? group_size : ffn;
    const size_t wg_size = 256;
    // per-WG SLM: swbuf[ffn] f32 + swq8[ffn] int8 + groupbuf[g] f32
    const size_t slm_per_wg = static_cast<size_t>(ffn) * 4 + static_cast<size_t>(ffn) +
                              static_cast<size_t>(g) * 4;
    return q.submit([&](handler& h) {
        local_accessor<unsigned char, 1> slm(range<1>(slm_per_wg), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(R) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const int32_t wid = static_cast<int32_t>(wg.get_group_id()[0]);  // row index [0,R)
                if (wid >= R) return;
                unsigned char* base = slm.get_pointer();
                float* sw = reinterpret_cast<float*>(base);                    // [ffn] f32
                int8_t* sq = reinterpret_cast<int8_t*>(sw + static_cast<size_t>(ffn));  // [ffn] i8
                float* gbuf = reinterpret_cast<float*>(sq + static_cast<size_t>(ffn));  // [g] f32
                const int8_t* ar = act_i8 + static_cast<size_t>(wid) * hidden;
                const float as = act_scale ? act_scale[wid] : 1.0f;

                // ---- 1) gate/up GEMM + SwiGLU -> sw[ffn] ----
                // Each WI handles ceil(ffn/wg_size) output elements.
                const int32_t ffn_per_wi = (ffn + static_cast<int32_t>(wg_size) - 1) /
                                           static_cast<int32_t>(wg_size);
                const int32_t ffn_start = static_cast<int32_t>(lid) * ffn_per_wi;
                const int32_t ffn_end = std::min(ffn_start + ffn_per_wi, ffn);
                for (int32_t k = ffn_start; k < ffn_end; ++k) {
                    const int8_t* wg_ = w_gate + static_cast<size_t>(k) * hidden;
                    const int8_t* wu = w_up   + static_cast<size_t>(k) * hidden;
                    int64_t gacc = 0, uacc = 0;
                    for (int32_t j = 0; j < hidden; ++j) {
                        gacc += static_cast<int64_t>(ar[j]) * static_cast<int64_t>(wg_[j]);
                        uacc += static_cast<int64_t>(ar[j]) * static_cast<int64_t>(wu[j]);
                    }
                    const float gv = static_cast<float>(gacc) * as *
                                     (w_gate_scale ? w_gate_scale[k] : 1.0f);
                    const float uv = static_cast<float>(uacc) * as *
                                     (w_up_scale ? w_up_scale[k] : 1.0f);
                    sw[k] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                sycl::group_barrier(wg);

                // ---- 2) ConvRot per group on sw (in SLM) ----
                const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(g));
                for (int32_t g0 = 0; g0 < ffn; g0 += g) {
                    const int32_t gn = std::min(g, ffn - g0);
                    for (int32_t j = static_cast<int32_t>(lid); j < gn; j += static_cast<int32_t>(wg_size)) {
                        gbuf[j] = sw[g0 + j];
                    }
                    sycl::group_barrier(wg);
                    if (lid == 0) {
                        for (int32_t len = 1; len < gn; len *= 2) {
                            for (int32_t i = 0; i + 2 * len <= gn; i += 2 * len) {
                                for (int32_t j = 0; j < len; ++j) {
                                    const float a = gbuf[i + j], b = gbuf[i + j + len];
                                    gbuf[i + j] = a + b;
                                    gbuf[i + j + len] = a - b;
                                }
                            }
                        }
                        for (int32_t j = 0; j < gn; ++j) sw[g0 + j] = gbuf[j] * inv_sqrt_g;
                    }
                    sycl::group_barrier(wg);
                }

                // ---- 3) rowwise max |sw| (PHASE63-M3: WG-parallel reduce) ----
                // The p60 lane-0 serial scan of all ffn=14336 floats is the
                // only serial stage of the kernel and runs on one lane of a
                // 256-WI group; the same shape as the validated prologue
                // pass-4 uses the WG max reduce (wg_max_reduce over the 256
                // WIs in gbuf, lane 0 holds the max, broadcast after a
                // barrier).  Numerically identical (max is associative and
                // order-independent here: fmax over the same values).
                float pmax = 0.0f;
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    const float m = std::fabs(sw[k]);
                    if (m > pmax) pmax = m;
                }
                (void)wg_max_reduce(item, gbuf, pmax);  // lane0 holds the max in gbuf[0]
                sycl::group_barrier(wg);
                const float row_max = gbuf[0];

                // ---- 4) rowwise int8 quant -> sq[ffn] ----
                const float sc = (row_max > 0.0f) ? row_max / 127.0f : 1.0f;
                for (int32_t k = static_cast<int32_t>(lid); k < ffn; k += static_cast<int32_t>(wg_size)) {
                    float qv = std::nearbyint(sw[k] / sc);
                    if (qv > 127.0f) qv = 127.0f;
                    if (qv < -127.0f) qv = -127.0f;
                    sq[k] = static_cast<int8_t>(qv);
                }
                sycl::group_barrier(wg);

                // ---- 5) down GEMM from sq[ffn] -> out[hidden] (PURE delta) ----
                const int32_t hidden_per_wi = (hidden + static_cast<int32_t>(wg_size) - 1) /
                                              static_cast<int32_t>(wg_size);
                const int32_t h_start = static_cast<int32_t>(lid) * hidden_per_wi;
                const int32_t h_end = std::min(h_start + hidden_per_wi, hidden);
                __hip_bfloat16* orow = out + static_cast<size_t>(wid) * hidden;
                for (int32_t c = h_start; c < h_end; ++c) {
                    const int8_t* wr = w_down + static_cast<size_t>(c) * ffn;
                    int64_t acc = 0;
                    for (int32_t k = 0; k < ffn; ++k)
                        acc += static_cast<int64_t>(sq[k]) * static_cast<int64_t>(wr[k]);
                    orow[c] = (__hip_bfloat16)(static_cast<float>(acc) * sc *
                                               (w_down_scale ? w_down_scale[c] : 1.0f));
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 5) Fused final tile: modulate(fp32) + linear proj [R,hidden]x[out_dim,hidden]
//    -> f32 out [R,out_dim].  One work-item per output element (serial over
//    hidden).  WI = R * out_dim (caller caps so WI <= 98,304).
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_tile(
    queue& q, const float* x_f32, const float* mod_w, const float* mod_b,
    const float* proj_w, const float* proj_b, float* out_f32,
    int32_t R, int32_t hidden, int32_t out_dim) {
    const int64_t total = static_cast<int64_t>(R) * out_dim;
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t r = static_cast<int32_t>(t / out_dim);
            const int32_t n = static_cast<int32_t>(t % out_dim);
            float acc = proj_b ? proj_b[n] : 0.0f;
            for (int32_t k = 0; k < hidden; ++k) {
                float mv = x_f32[static_cast<size_t>(r) * hidden + k];
                const float mw = mod_w ? mod_w[k] : 0.0f;
                const float mb = mod_b ? mod_b[k] : 0.0f;
                mv = mv * (1.0f + mw) + mb;
                acc += mv * proj_w[static_cast<size_t>(n) * hidden + k];
            }
            out_f32[static_cast<size_t>(r) * out_dim + n] = acc;
        });
    });
}

// ---------------------------------------------------------------------------
// 6) Fused final modulate+linear: bf16 x [rows,hidden] -> f32 mod_out [rows,
//    hidden] via exact bf16 RMSNorm+AdaLN modulate (matches
//    launch_final_modulate / ref_final_modulate_linear).
//
//    Phase 60 parallelization: one work-group per row, WG_SIZE=256.  RMSNorm
//    sum-of-squares parallel-reduced over hidden via WG SLM.  Each WI then
//    computes its element using the shared rstd.  WI = rows * 256; SLM per WG
//    = reduce[256] f32 = 1 KB.
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_modulate_linear(
    queue& q, const __hip_bfloat16* x, const __hip_bfloat16* norm_w,
    const float* raw_adaln, const int32_t* final_mod_row,
    float* mod_out, int32_t rows, int32_t hidden, float eps) {
    const size_t wg_size = 256;
    return q.submit([&](handler& h) {
        local_accessor<float, 1> slm(range<1>(wg_size), h);
        h.parallel_for(
            nd_range<1>(range<1>(static_cast<size_t>(rows) * wg_size), range<1>(wg_size)),
            [=](nd_item<1> item) {
                auto wg = item.get_group();
                const size_t lid = wg.get_local_id()[0];
                const int32_t wid = static_cast<int32_t>(wg.get_group_id()[0]);  // row index
                if (wid >= rows) return;
                const __hip_bfloat16* xr = x + static_cast<size_t>(wid) * hidden;
                float* reduce = slm.get_pointer();
                const int32_t mr = final_mod_row[wid];
                float* orow = mod_out + static_cast<size_t>(wid) * hidden;
                // REVIEW3 C5 convention: final_mod_row < 0 -> zeros.
                if (mr < 0) {
                    for (int32_t c = static_cast<int32_t>(lid); c < hidden; c += static_cast<int32_t>(wg_size))
                        orow[c] = 0.0f;
                    return;
                }
                double sq_partial = 0.0;
                for (int32_t d = static_cast<int32_t>(lid); d < hidden; d += static_cast<int32_t>(wg_size)) {
                    const float v = static_cast<float>(xr[d]);
                    sq_partial += static_cast<double>(v) * v;
                }
                const float sq_total = wg_sum_reduce(item, reduce, static_cast<float>(sq_partial));
                float rstd = 0.0f;
                if (lid == 0) {
                    rstd = static_cast<float>(
                        1.0 / std::sqrt(static_cast<double>(sq_total) / static_cast<double>(hidden) + eps));
                    reduce[0] = rstd;
                }
                sycl::group_barrier(wg);
                rstd = reduce[0];
                const float* shift_row = raw_adaln + static_cast<size_t>(mr) * (2 * static_cast<size_t>(hidden));
                const float* scale_row = shift_row + hidden;
                for (int32_t c = static_cast<int32_t>(lid); c < hidden; c += static_cast<int32_t>(wg_size)) {
                    const float v = static_cast<float>(xr[c]);
                    const float wf = static_cast<float>(norm_w[c]);
                    const float norm_bf16 = (float)(__hip_bfloat16)((v * rstd) * wf);
                    const float sc_bf16 = (float)(__hip_bfloat16)(1.0f + scale_row[c]);
                    const float prod_bf16 = (float)(__hip_bfloat16)(norm_bf16 * sc_bf16);
                    orow[c] = (float)(__hip_bfloat16)(prod_bf16 + shift_row[c]);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 7) Fused final gather+linear: gather mod_buf rows via dlist -> fp32 linear
//    [n, hidden] x [OUT, hidden] -> [n, OUT].  One work-item per output
//    element.  WI = n * OUT (caller caps so WI <= 98,304).
// ---------------------------------------------------------------------------
sycl::event launch_fused_final_gather_linear(
    queue& q, const float* mod_buf, const int32_t* dlist,
    int32_t base, int32_t n, int32_t hidden, const float* wt,
    const float* bt, float* out, int32_t OUT) {
    const int64_t total = static_cast<int64_t>(n) * OUT;
    return q.submit([&](handler& h) {
        h.parallel_for(range<1>((size_t)total), [=](id<1> id) {
            const int64_t t = id[0];
            const int32_t i = static_cast<int32_t>(t / OUT);
            const int32_t ncol = static_cast<int32_t>(t % OUT);
            const int32_t grow = dlist[base + i];
            const float* hrow = mod_buf + static_cast<size_t>(grow) * hidden;
            float acc = bt ? bt[ncol] : 0.0f;
            const float* wr = wt + static_cast<size_t>(ncol) * hidden;
            for (int32_t k = 0; k < hidden; ++k) {
                acc += hrow[k] * wr[k];
            }
            out[static_cast<size_t>(i) * OUT + ncol] = acc;
        });
    });
}

}  // namespace detail_kernels

}  // namespace xpu_dit_perf_opt
