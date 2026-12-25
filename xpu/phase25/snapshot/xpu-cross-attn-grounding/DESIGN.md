# DESIGN — xpu-cross-attn-grounding: DiT Grounding / Cross-Attention for Intel XPU

Grounding / Cross-Attention (CR) module for the DiT: reference image latents (from
VAE encode) are used as K/V, DiT hidden states as Q, producing cross-attention
output that is added to DiT hidden via residual. Optionally shares K/V with the DiT
block's self-attention to avoid recomputation.

Original code, Apache-2.0, derivative of xuan's cross-attention / grounding design
and public ComfyUI attention semantics (architecture facts; no ComfyUI code copied).

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Scalar SYCL
correctness-first; on B70 replace QK/attention inner loops with XMX joint_matrix
or oneDNN matmul.

Port rules: kernels receive device pointers only; Q/K/V pointers borrowed from
TE/VAE encode outputs (no weight staging needed for pure cross-attn);
single kernel <= 98,304 work-items (enforced by batching); no weight overcommit;
existing xpu/ paths untouched (additive only).

---

## 1. Architecture

```
DiT hidden [S, hidden]  -->  Q  -->\
                                   -->  Cross-Attention  -->  out [S, hidden]  -->  + residual  -->  DiT hidden
Ref latent [S_ref, ref_hidden] -->  K/V  -->/
                                                   |
                                                   -->  K/V cache  -->  shared with DiT self-attention (optional)
```

- **Q**: DiT hidden states, `[S, hidden]` — borrowed from DiT/TE output (device pointer)
- **K/V**: reference image latents, `[S_ref, ref_hidden]` — borrowed from VAE encode output (device pointer)
- **out**: cross-attention output, `[S, hidden]` — added to DiT hidden via residual by caller
- **KV cache**: cached K/V for sharing with DiT self-attention, `[S_ref, ref_hidden]` each

The Q/K/V are already projected (DiT hidden is Q, reference latent is K/V). The
cross-attention module only computes the attention; no learned projection weights
are needed in this module.

---

## 2. Public API

```cpp
namespace xpu_cross_attn_grounding {

struct CrossAttnConfig {
    int32_t hidden_size = 0;          // DiT hidden size (Q dim)
    int32_t ref_hidden_size = 0;      // reference latent dim (K/V dim)
    int32_t num_heads = 0;            // number of attention heads
    int32_t head_dim = 0;             // per-head dim
    int32_t kv_heads = 0;             // KV heads (for GQA; 0 = same as num_heads)
    float attn_scale = 0.0f;          // 0 -> 1/sqrt(head_dim)
    bool share_kv_with_self_attn = false;
    int32_t max_seq_len = 6144;
    int32_t max_ref_len = 1024;
};

struct CrossAttnBuffers {
    const float* q_dev = nullptr;     // [S, hidden] from DiT
    const float* k_dev = nullptr;     // [S_ref, ref_hidden] from VAE encode
    const float* v_dev = nullptr;
    float* out_dev = nullptr;         // [S, hidden] cross-attn output
    float* cached_k_dev = nullptr;    // [S_ref, ref_hidden] cached K
    float* cached_v_dev = nullptr;    // [S_ref, ref_hidden] cached V
    int32_t S = 0, S_ref = 0;
    bool kv_cached = false;
};

class CrossAttnGroundingXpu {
public:
    bool configure(const CrossAttnConfig& cfg, std::string* err = nullptr);
    bool is_configured() const;  const CrossAttnConfig& config() const;
    size_t plan_device_bytes(int32_t S, int32_t S_ref) const;
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const;  void release();
    bool cross_attend(const float* q_dev, const float* k_dev, const float* v_dev,
                      float* out_dev, int32_t S, int32_t S_ref,
                      std::string* err = nullptr);
    bool cache_kv_for_self_attn(const float* k_dev, const float* v_dev,
                                int32_t S_ref,
                                float** out_k_dev, float** out_v_dev,
                                std::string* err = nullptr);
    bool kv_cached() const;
};

inline const char* kXpuCrossAttnGroundingVersion =
    "xpu-cross-attn-grounding v1.0.0 (2026-12-23)";
}
```

Usage example:
```cpp
xpu_cross_attn_grounding::CrossAttnGroundingXpu ca;
CrossAttnConfig cfg;
cfg.hidden_size = 5376; cfg.ref_hidden_size = 5376;
cfg.num_heads = 56; cfg.head_dim = 96;
cfg.share_kv_with_self_attn = true;
ca.configure(cfg, &err);
size_t need = ca.plan_device_bytes(S_max, S_ref_max);
// allocate ONE device buffer from VMM pool
ca.stage(q, device_buffer, need, &err);
// per DiT block:
ca.cross_attend(dit_hidden_dev, ref_latent_dev, ref_latent_dev,
                cross_attn_out_dev, S, S_ref, &err);
// add cross_attn_out to dit_hidden via residual (caller)
// optionally share K/V with self-attention:
float* self_k = nullptr; float* self_v = nullptr;
ca.cache_kv_for_self_attn(ref_latent_dev, ref_latent_dev, S_ref,
                          &self_k, &self_v, &err);
// use self_k/self_v as self-attn K/V in DiT block
ca.release();
```

---

## 3. Kernels (`src/sycl_kernels.*`)

| Kernel | Operation | Notes |
|--------|-----------|-------|
| `launch_cross_attention` | QK dot + online softmax + weighted sum V | Two-pass online softmax; one job per (s, head); ≤98,304 WI via batching |
| `launch_kv_cache_store` | Copy K/V to cache buffers | Elementwise copy; ≤98,304 WI |
| `launch_residual_add` | out += alpha * delta | Elementwise residual add; ≤98,304 WI |

Online softmax (two-pass):
- Pass 1: compute `m = max(qk)` and `d = sum(exp(qk - m))` over all S_ref keys
- Pass 2: compute `out = sum(exp(qk - m) / d * V)` over all S_ref keys

Numerical stability: online softmax avoids overflow; fp32 accumulation throughout.

---

## 4. Integration with Existing Modules

| Existing module | Role |
|-----------------|------|
| item 23 `xpu-qwen3vl-encoder` (TE) | Provides DiT hidden states as Q input |
| item 27 `xpu-av-vd` / `xpu-audio-vae-encode` (VAE encode) | Provides reference image latents as K/V input |
| item 31 `xpu-fusion` | Fusion kernels for MLP/Residual (complementary) |
| item 50 `xpu-xmx-kernels` | Optional XMX fast path for QK/attention (future) |
| item 33 `xpu-pipeline` | Pipeline orchestrator; cross-attn injects as a DiT block sub-op |
| item 60 `xpu-te-vae-stage-runtime` | VmmStagingAllocator for single device buffer + sub-allocation |

Integration flow per DiT block:
1. TE produces DiT hidden `[S, hidden]` → Q
2. VAE encode produces reference latent `[S_ref, ref_hidden]` → K/V
3. `cross_attend(Q, K/V)` → cross-attn output `[S, hidden]`
4. Add cross-attn output to DiT hidden via residual (caller)
5. Optionally `cache_kv_for_self_attn(K/V)` → share with self-attention

No existing `xpu/` path is modified. The module depends additively on TE and VAE
encode outputs (device pointers only).

---

## 5. Memory Model (Safety Rules)

1. **Kernels see device pointers only** — Q/K/V pointers borrowed from TE/VAE encode outputs
2. **No weight staging** — pure cross-attn has no learned weights; projections are borrowed
3. **Single device buffer** — `stage()` sub-allocates output + KV cache from caller's buffer
4. **`plan_device_bytes()`** reports worst-case bytes before allocation:
   - Output: `[S_max, hidden] × 4 bytes`
   - Cached K: `[S_ref_max, ref_hidden] × 4 bytes`
   - Cached V: `[S_ref_max, ref_hidden] × 4 bytes`
   - QK scratch: 0 (two-pass online softmax recomputes QK)
5. **Per-launch work-item cap 98,304** — enforced by `for_each_1d` batching
6. **No weight overcommit** — VMM pool sub-allocation via `stage()`

---

## 6. Build

Host C++20 (no GPU needed):

```bash
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cross_attn_grounding_host xpu_cross_attn_grounding_test
./build/xpu_cross_attn_grounding_test
```

Direct g++:

```bash
g++ -O2 -std=c++20 -Wall -Wextra \
  -I xpu-cross-attn-grounding/include \
  xpu-cross-attn-grounding/src/sycl_kernels.cpp \
  xpu-cross-attn-grounding/src/cross_attn_grounding_xpu.cpp \
  xpu-cross-attn-grounding/tests/test_cross_attn_grounding.cpp \
  -o xpu_cross_attn_grounding_test
./xpu_cross_attn_grounding_test
```

B70 SYCL:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_cross_attn_grounding_sycl
```

XMX fast path (future):

```bash
cmake -S xpu-cross-attn-grounding -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
```

---

## 7. Test Plan

Host unit tests (`tests/test_cross_attn_grounding.cpp`, compile/run anywhere):

| Test | What it checks |
|------|----------------|
| configure / plan_device_bytes | valid config accepted; byte estimate covers output + KV cache |
| configure rejects invalid dims | `num_heads * head_dim != hidden_size` rejected |
| cross_attend vs host reference | relL2 < 1e-4 vs scalar online softmax reference |
| KV cache store | cached K/V match source; `kv_cached()` true after cache |
| release | `is_staged()` false after `release()` |

B70 device tests (declared, skipped off-B70):

| Test | What it checks |
|------|----------------|
| cross-attend vs ComfyUI grounding gold | relL2 ≤ 3e-3 |
| KV sharing with self-attn | K/V cache matches; no recomputation |
| Single kernel ≤ 98,304 WI | SYCL profiler |
| Device pointers only; no overcommit | VRAM within budget |

Acceptance: all host unit tests pass; B70 device tests meet relL2 budgets when ported.

---

## 8. Deliverables

1. `DESIGN.md` (this file)
2. `include/cross_attn_grounding_xpu.hpp` — public API
3. `src/sycl_kernels.hpp/.cpp` — SYCL kernel declarations + bodies
4. `src/cross_attn_grounding_xpu.cpp` — host driver
5. `tests/test_cross_attn_grounding.cpp` — host unit tests
6. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`

---

## 9. Attribution

Original code, Apache-2.0, derivative of xuan's cross-attention / grounding design
and public ComfyUI attention semantics. Public information only; no ComfyUI code
copied; no private files/keys/personal data.
