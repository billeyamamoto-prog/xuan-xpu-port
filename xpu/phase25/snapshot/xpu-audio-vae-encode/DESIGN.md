# DESIGN — xpu-audio-vae-encode: MiniMaxAudioVAE DAC Encoder for Intel XPU

Standalone audio VAE ENCODE (companion to xpu-av-vd item 27 decode):
waveform [B, S=2, T] → DAC encoder (conv1d downsample + AMPBlock residual +
RVQ quantizer + AttnProjection + latent norm) → audio latent
[B, latent_channels, 2, Ta]. Round-trips with xpu-av-vd
`AudioVaeXpu::decode()`.

Original code, Apache-2.0, derivative of xuan MiniMaxAudioVAE encode
(src/codecs/audio_vae/ encoder/DAC/AttnProjection flow + weight format) and
public ComfyUI audio VAE semantics. Public information only; no ComfyUI code
copied; no private files/keys/personal data.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 +
Python reference compile/run standalone; SYCL device bodies are stubs for B70.

CRITICAL SAFETY: every workspace sub-buffer has an explicit worst-case bound
computed by `encode_workspace_bounds()` / `plan_device_bytes()`, and
`check_workspace_bounds()` verifies the caller-supplied workspace fits before
any kernel launch. This prevents the OOB / xe ccs engine reset seen when the
up buffer was undersized (up buffer ≥ max(2·latent_dim·(T+4), bs·64·Lpad)).

Safety rules: kernels see device pointers only; weights copied once via pinned
staging; single kernel ≤ 98,304 work-items (for_each_1d batching); no weight
overcommit; independent module (`xpu-audio-vae-encode/` only); existing `xpu/`
paths untouched.

---

## 1. Architecture (MiniMaxAudioVAE DAC encoder)

```
waveform [B, S=2, T_samples] FP32 [-1,1]
  │
  ├─ flatten stereo into batch: [bs=B*2, 1, T_samples]
  ├─ pad1d (pad=3, k=7)            -> [bs, 1, T_pad]
  ├─ enc_conv_in conv1d [1->enc_dim], k=7, s=1, p=3
  │                                   -> [bs, enc_dim, T_pad]
  ├─ for each downsample stage i (N stages, rates product = hop_length):
  │   ├─ enc_down conv1d [ch_in->ch_out], k, stride=rate, p=k/2
  │   │                                   -> [bs, ch_out, L_i]
  │   └─ AMPBlock residual (num_kernels):
  │       act1d = upsample1d_kaiser(2x) -> snake_beta -> downsample1d_kaiser(2x)
  │       conv1d -> act1d -> conv1d -> residual add, ×(1/num_kernels)
  │                                   -> [bs, ch_out, L_i]
  ├─ enc_conv_out conv1d [ch_final->latent_dim], k=3, s=1, p=1
  │                                   -> [bs, latent_dim, Ta]
  ├─ RVQ quantizer (num_quantizers codebooks)
  │       -> codes [bs, num_quantizers, Ta], quant_out [bs, latent_dim, Ta]
  ├─ AttNProjection linear [latent_dim->latent_channels]
  │                                   -> [bs, latent_channels, Ta]
  ├─ latent norm (x - mean[c]) / std[c]
  │                                   -> [bs, latent_channels, Ta]
  └─ reshape [bs, C, Ta] -> [B, C, 2, Ta]   (stereo restored)
```

- `Ta = ceil(T_samples / hop_length)`, `hop_length = product(downsample_rates)` (e.g.
  5×5×2×2×2×2×2 = 800).
- All FP32, matching xuan `encode_gpu` so latent relL2 vs ComfyUI gold ≤ 1e-2/1.5e-2.
- Stereo is flattened into the batch dimension internally (`bs = B*2`) and restored
  at the end, so each channel is processed with shared conv weights.

---

## 2. Workspace / Buffer Bounds (OOB fix)

The previous audio VAE worker crashed B70 (`xe ccs engine reset`) because the
up buffer was undersized: it needed `max(2·latent_dim·(T+4), bs·64·Lpad)` but
was allocated smaller. This module eliminates that class of bug by computing
**explicit worst-case per-tensor bounds**.

### 2.1 `encode_workspace_bounds(batch, stereo_ch, T_samples, cfg)`

Returns an `AudioVaeEncodeWorkspaceBounds` with 256-byte-aligned offset+size for
each sub-buffer:

| Slice | Shape (float unless noted) | Worst-case driver |
|-------|---------------------------|-------------------|
| `buf_wave_pad` | [bs, 1, T_pad] | padded input |
| `buf_proj` | [bs, enc_dim, T_pad] | enc_conv_in output (full-res, usually largest) |
| `buf_down` | ping-pong A | 2 × max over stages of bs·ch_stage·L_stage·4 |
| `buf_amp` | ping-pong B | 2 × max over stages of bs·ch_stage·L_stage·4 |
| `buf_latent` | [bs, latent_dim, Ta] | enc_conv_out output |
| `buf_quant` | [bs, latent_dim, Ta] | RVQ dequantized latent |
| `buf_attn` | [bs, latent_channels, Ta] | AttNProjection output |
| `buf_out` | [bs, latent_channels, Ta] | normalized latent |
| `codes` | [bs, num_quantizers, Ta] int32 | RVQ code indices |

`total_bytes = activation_bytes + slack(32 MiB)`, 256-byte aligned.

The dominant term is usually **stage 0** (full-resolution `T_pad` × enc_dim),
not the final latent stage — the old worker underestimated this. `buf_down` and
`buf_amp` are each sized to `2 × max_stage_bytes` (ping-pong) so no stage can
overflow.

### 2.2 `check_workspace_bounds(workspace_bytes, bounds)`

Verifies:
- every slice is within `[0, workspace_bytes)`;
- slices are non-overlapping (pairwise sorted-range check).

Returns `false` with a descriptive `err` on any violation. `encode()` calls this
before launching any kernel.

---

## 3. Public API

```cpp
namespace xpu_audio_vae_encode {

struct AudioVaeEncodeConfig { ... probed ... };

struct WorkspaceSlice { size_t offset, bytes; std::string name; };
struct AudioVaeEncodeWorkspaceBounds {
    WorkspaceSlice buf_wave_pad, buf_proj, buf_down, buf_amp;
    WorkspaceSlice buf_latent, buf_quant, buf_attn, buf_out, codes;
    size_t weights_bytes, activation_bytes, total_bytes, slack_bytes;
    bool fits_within(size_t workspace_bytes) const;
};

AudioVaeEncodeWorkspaceBounds encode_workspace_bounds(
    int32_t batch, int32_t stereo_ch, int32_t T_samples,
    const AudioVaeEncodeConfig& cfg);
bool check_workspace_bounds(size_t workspace_bytes,
                            const AudioVaeEncodeWorkspaceBounds& b,
                            std::string* err = nullptr);

class AudioVaeEncoderXpu {
public:
    bool probe(const std::string& safetensors_path, std::string* err = nullptr);  // host mmap, 0 GPU
    bool is_probed() const;  const AudioVaeEncodeConfig& config() const;
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t T_samples) const;
    bool stage(queue& q, void* device_buffer, size_t device_bytes,
               std::string* err = nullptr,
               AudioVaeEncodeWorkspaceBounds* out_bounds = nullptr);
    bool is_staged() const;  void release();
    bool encode(const float* d_waveform, float* d_latent_out,
                int32_t batch, int32_t stereo_ch, int32_t T_samples,
                void* d_workspace, size_t workspace_bytes,
                std::string* err = nullptr);
};

inline const char* kXpuAudioVaeEncodeVersion = "xpu-audio-vae-encode v1.0.0 (2026-12-23)";
}
```

Usage:
```cpp
xpu_audio_vae_encode::AudioVaeEncoderXpu enc;
enc.probe("audio_vae_encode.safetensors", &err);
auto bounds = xpu_audio_vae_encode::encode_workspace_bounds(batch, 2, T_samples, enc.config());
size_t wsb = enc.plan_device_bytes(batch, 2, T_samples);  // weights + activation + slack
enc.stage(q, device_buffer, wsb, &err, &bounds);
// caller: check_workspace_bounds(workspace_bytes, bounds) before encode()
enc.encode(d_waveform, d_latent_out, batch, 2, T_samples, d_workspace, workspace_bytes, &err);
enc.release();
```

---

## 4. Kernels (src/sycl_kernels.*)

All FP32, scalar correctness-first, `for_each_1d` batching ≤ 98,304 work-items:

| Kernel | Op | Notes |
|--------|----|-------|
| `launch_pad1d` | zero-pad 1-D | pad_left/right |
| `launch_conv1d` | conv1d (downsample) | stride/padding/dilation, groups=1 |
| `launch_downsample1d_kaiser` | kaiser downsample 2× | convolve + decimate |
| `launch_upsample1d_kaiser` | kaiser upsample 2× | zero-insert + convolve |
| `launch_snake_beta` | x / sinh(a·x) · exp(b) | per-channel |
| `launch_ampblock` | AMPBlock residual | downsample→snake→upsample→conv→act→conv→residual |
| `launch_quantizer_rvq` | RVQ encode | nearest codebook entry per sub-band |
| `launch_attn_projection` | linear [D→C] | per-frame dot |
| `launch_norm_latent` | (x - mean) / std | per-channel |
| `launch_add/scale/clamp` | elementwise | in-place |

On B70, replace conv/linear inner loops with oneDNN matmul or XMX joint_matrix,
keeping the fusion structure and bounds.

---

### 4.1 XMX fast-path integration (xpu-xmx-kernels)

The audio VAE encoder delegates `conv1d`, `conv_transpose1d` and `snake_beta` to
`xpu-xmx-kernels::XmxKernels` when `AudioVaeEncodeConfig.use_xmx == true` and
`-DXPU_USE_XMX_KERNELS=ON` is set:

| Encoder op | XMX kernel | Notes |
|-----------|-----------|-------|
| `conv1d` (downsample, enc_conv_in, enc_conv_out) | `conv1d_bf16` | FP32→bf16 at XMX boundary |
| `conv_transpose1d` | `conv_transpose1d_bf16` | not used in encode path; reserved |
| `snake_beta` | `snake_bf16` | AMPBlock activation |

Since this module computes in FP32 but XMX kernels take bf16, the XMX boundary does
FP32→bf16 (input) and bf16→FP32 (output) elementwise conversion. RVQ quantizer and
AttNProjection stay FP32 scalar (per handoff — no type conversion needed).

Integration pattern in `encode()`:
```cpp
bool xmx_ok = false;
#ifdef XPU_USE_XMX_KERNELS
if (use_xmx) {
    // convert FP32 input → bf16 temp buffer
    xmx_ok = xmx.conv1d_bf16(in_bf16, N, C, L, w_bf16, Cout, K, nullptr,
                             out_bf16, N_out, q, &xerr);
    // convert bf16 output → FP32
}
#endif
if (!xmx_ok) {
    launch_conv1d(...);  // scalar SYCL fallback
}
```

Fallback rules:
- `use_xmx == false` → scalar SYCL everywhere (unchanged behavior).
- Any XMX call reports error → fall through to scalar SYCL for that op.
- relL2 target: XMX vs scalar within numerical noise (< 1e-3); latent vs ComfyUI
  gold ≤ 1e-2/1.5e-2; zero NaN.

---

## 5. Integration with Existing Modules

| Existing module | Role |
|-----------------|------|
| item 27 `xpu-av-vd` | `AudioVaeXpu::decode()` — this encoder's output round-trips through it |
| item 33 `xpu-pipeline` | Pipeline orchestrator; encoder injects as the audio VAE encode stage |
| item 35 `xpu-missing-modules` | tokenizer/sampler/mux (not audio-specific) |
| item 46 `xpu-pipeline-integration` | host module adapters pattern (this encoder follows same stage()/encode() style) |
| item 60 `xpu-te-vae-stage-runtime` | VmmStagingAllocator for single device buffer + sub-allocation |
| item 50 `xpu-xmx-kernels` | optional XMX fast path for conv/linear (future) |

This encoder is a **new independent module** (`xpu-audio-vae-encode/`). It does
not modify `xpu-av-vd` or any existing `xpu/` path. It depends additively on
the same SYCL kernel primitives (conv1d, downsample/upsample kaiser, snake_beta)
re-implemented here for self-containment.

---

## 6. Accuracy / Latency / Version

- Version: `xpu-audio-vae-encode v1.0.0 (2026-12-23)` — bump on API/behavior change.
- Accuracy target (vs ComfyUI/torch audio VAE gold latent): relL2 ≤ 1e-2 (tight)
  / ≤ 1.5e-2 (loose), matching the earlier audio baseline.
- Zero NaN/Inf in any output (snake_beta guards sinh==0; norm guards std==0).
- Latency: encoder is compute-bound on downsample convs + RVQ; B70 benchmark
  target ≥ 5× vs CPU reference (TBD on B70).
- B70 32 GB: `plan_device_bytes()` worst-case estimate must be < budget; no
  overcommit (single pre-allocated buffer, sub-allocated per tensor).

---

## 7. Test Plan

Host unit tests (`tests/test_audio_vae_encode.cpp`, compile/run anywhere):

| Test | What it checks |
|------|----------------|
| `encode_workspace_bounds` shape | buf_wave_pad/proj/latent/attn/codes bytes correct; 256-byte aligned; ordered non-overlapping |
| `check_workspace_bounds` | fits exactly / with slack; rejects undersized; rejects out-of-bounds slice; rejects overlapping slices |
| Frame length | `Ta = ceil(T / hop)` (320000/800=400, 801/800=2) |
| Worst-case stage | stage 0 (full-res) dominates final stage; buf_down/buf_amp ≥ stage0 bytes (ping-pong) |
| Reference encode shape | output [B, C, S, Ta] correct; reshape element/last correct |
| Version string | non-empty |

B70 device tests (declared, skipped off-B70):

| Test | What it checks |
|------|----------------|
| Encode → decode round-trip | waveform → latent → waveform relL2 vs ComfyUI gold ≤ 1.5e-2 |
| Latent vs ComfyUI gold | relL2 ≤ 1e-2 / 1.5e-2 |
| Workspace OOB | `check_workspace_bounds` passes; no `xe ccs engine reset` |
| Single kernel ≤ 98,304 work-items | SYCL profiler |
| Device pointers only; single weight copy; no overcommit | VRAM peak < 32 GiB |

Acceptance: all host unit tests pass; B70 device tests meet relL2 / no-OOB /
no-overcommit when ported.

---

## 8. Build

Host C++20 (no GPU needed):

```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2
cmake -S xpu-audio-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_audio_vae_encode_host xpu_audio_vae_encode_test
./build/xpu_audio_vae_encode_test
```

Python reference (stdlib only):

```bash
python3 xpu-audio-vae-encode/python/audio_vae_encode_ref.py
```

B70 SYCL:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-audio-vae-encode -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_audio_vae_encode_sycl
```

---

## 9. Deliverables

1. `DESIGN.md` (this file)
2. `include/xpu_audio_vae_encode_xpu.hpp` — public API + bounds structs
3. `src/sycl_kernels.hpp/.cpp` — SYCL kernel declarations + bodies (stub)
4. `src/audio_vae_encode_xpu.cpp` — host driver (probe/plan/stage/encode/release)
5. `tests/test_audio_vae_encode.cpp` — host unit tests (bounds safety focus)
6. `python/audio_vae_encode_ref.py` — stdlib-only Python reference
7. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`

---

## 10. Attribution

Original code, Apache-2.0, derivative of xuan's MiniMaxAudioVAE encoder design
(https://github.com/yixuzang01-design/xuan) and public ComfyUI audio VAE
semantics. Public information only; no ComfyUI code copied; no private
files/keys/personal data.
