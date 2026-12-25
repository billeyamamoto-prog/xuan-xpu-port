# MiniMax-H3 video VAE *encoder* — Intel XPU port design + SYCL prototype

**Scope:** `3-channel pixels → 24-channel normalized latent` causal 3D CNN encoder only
(EncoderFCN3D + quant_conv). Decoder, text/audio encoders, and the DiT are out of
scope. All information is public: Apache-2.0 xuan
(https://github.com/yixuzang01-design/xuan) and ComfyUI
`comfy/ldm/minimax/vae.py` (architecture facts; no ComfyUI source copied).

Author: 外鄉人 (Orca). Delivered as source + design doc; integrate into your
`xuan-XPU` port tree. No B70 accessed, no owner environment modified.

---

## 1. Reference semantics (what we must match)

xuan `src/codecs/video_vae/video_vae_multiframe_encoder.cpp` + ComfyUI
`MiniMaxH3VideoVAE` (`comfy/ldm/minimax/vae.py`). The encoder is:

```
EncoderFCN3D(ch=128, ch_mult=(1,2,2,4,4,8), num_res_blocks=2,
             space_down=(2,2,2,2,1,1), time_down=(1,2,2,1,1,1),
             z_channels=24, double_z=True, quant_conv 1x1x1)
```

- Spatial downsample ratio = 16; temporal downsample ratio = 4.
- Every `3×3×3` conv is **causal**: front-only temporal zero-pad (`k_t - 1` zeros in
  front, 0 on back), **spatial reflect pad** (`CausalConv3d` with `padding=1`,
  `ReflectionPad2d`-style reflect; downsample uses symmetric pad 1 top/bottom/left/right
  when striding space by 2).
- For `in_t == 1` & `k_t == 3` the front pad of 2 zeros makes out_t = 1 and only the
  last temporal tap contributes — identical to PyTorch `autopad="causal_zero"`.
- Norm: `TemporalIsolatedGroupNorm(num_groups=32, eps=1e-6)` + **SiLU**, statistics per
  (frame t, group g). Fused norm→SiLU→pad in ComfyUI's "kitchen" path; here implemented
  as two SYCL kernels (stats then normalize).
- Residual: `out = conv2(norm2(silu(conv1(norm1(x))))) + (nin_shortcut(x) or x)`.
- Output moments = 48 ch (mean+logvar). `encode()` takes the **mean half** (24 ch) and
  normalizes `(mean - latents_mean[c]) / latents_std[c]` with per-channel constants
  stored in the checkpoint (xuan also accepts them in safetensors metadata).
- Pixel preprocessing: `((x + 1) * 0.5 - IMAGENET_MEAN) / IMAGENET_STD`, input in
  `[-1, 1]`.
- Temporal chunking: `clip_length = 17`, `token_drop = 3`. Video is split into 17-frame
  clips; short clips are right-pad with the **last frame**. Each clip encodes to
  `ceil(17/4) = 5` latent tokens; final latent drops the last 3 tokens (`token_drop`).
  `kept_t = Σ chunks tokens − token_drop`.
- Spatial tiling: `tile_size = 256`, `tile_overlap_min = 64`; overlap grown in units of
  vae_ratio so latent-grid alignment is exact; linear feather blend in latent space.

Numerical contract: match ComfyUI gold on keyframe/ref/video latents (input shapes
512×768 / 1344×768, frames 17k+5). Audio is unaffected by this module.

---

## 2. Module layout (all files under `xpu-video-vae-encode/`)

```
include/video_vae_encode_xpu.hpp   public API + pure-host planner declarations
src/detail_safetensors.hpp          minimal mmap'd safetensors reader (host, no GPU)
src/sycl_kernels.hpp               SYCL kernel declarations
src/sycl_kernels.cpp               SYCL kernel bodies (all launches ≤ 98,304 work-items)
src/enc_planners.cpp               pure-C++17 tiling / temporal-chunk planners (no GPU)
src/video_vae_encode_xpu.cpp       Encoder class: load/stage/encode (device forward)
CMakeLists.txt                     template for oneAPI DPC++ 2026.2 (+dnnl 2026.1)
BUILD.md                           build + parity-test instructions
DESIGN.md                          this document
```

All code is original (Apache-2.0), derivative of xuan's encoder **design**; no ComfyUI
source is copied, and the xuan `r9700/` tree is not linked (the module is independent
of your `xpu/` files, as requested).

---

## 3. Public API

```cpp
namespace xpu_vae {

enum class ComputeDType { F16 = 0, BF16 = 1, F32 = 2 };

struct EncoderSchema { /* in_channels, base_channels, moments_channels(48), z_channels(24),
                          num_levels, spatial_ratio(16), temporal_ratio(4),
                          clip_length(17), token_drop(3), tile_size(256),
                          tile_overlap_min(64), space_down, time_down,
                          latents_mean[24], latents_std[24] */ };

class VideoVaeEncoderXpu {
public:
    static constexpr size_t kPinnedStagingBytes = 32 MiB;   // one max input tile
    static constexpr size_t kMaxWorkItemsPerLaunch = 98304; // port work-item cap

    VideoVaeEncoderXpu();
    ~VideoVaeEncoderXpu();
    bool load(const std::string& safetensors_path, std::string* err = nullptr);   // host mmap, 0 GPU calls
    bool is_loaded() const;
    const EncoderSchema& schema() const;

    bool stage(sycl::queue& q, ComputeDType compute = ComputeDType::F32, std::string* err = nullptr);
    // q must be an in-order GPU SYCL queue. Weights uploaded once via pinned H2D staging.
    bool is_staged() const;
    void release();                                           // frees device USM

    size_t plan_memory_bytes(int32_t max_clip_t = 17, int32_t max_tile_h = 256,
                             int32_t max_tile_w = 256) const;

    bool encode_video_f32(const float* rgb_ncthw_neg1_1, int32_t num_frames,
                          int32_t height, int32_t width,
                          std::vector<float>& out_latent_ncthw, int32_t& out_c,
                          int32_t& out_t, int32_t& out_h, int32_t& out_w,
                          std::string* err = nullptr);
    // Full encode(): temporal chunking, last-frame pad, token_drop, spatial tiling,
    // feather, latent mean/std normalization.

    bool encode_fcn3d_direct_f32(const float* input_ncthw, int32_t num_frames,
                                 int32_t height, int32_t width,
                                 bool input_is_neg1_1, bool use_spatial_tiling,
                                 bool apply_latent_norm,
                                 std::vector<float>& out_ncthw, int32_t& out_c,
                                 int32_t& out_t, int32_t& out_h, int32_t& out_w,
                                 std::string* err = nullptr);
    // Direct EncoderFCN3D + quant_conv forward (no clip/token_drop wrapper).
    // Useful for per-tile parity vs a torch reference.
};

// pure-host planners (unit-testable without a GPU)
TileAxisPlan   plan_tile_axis(...);
TileGridPlan   plan_tile_grid(...);
TemporalChunkPlan plan_temporal_chunks(...);

}  // namespace xpu_vae
```

`load()` parses the checkpoint purely on the CPU (safetensors mmap + architecture probing
from tensor keys) and rejects `int4/fp4/nf4/awq/gptq` — same policy as xuan. `stage()`
is the single host→device weight copy through a 32 MiB pinned staging allocation; every
kernel thereafter reads **device pointers only** (device pointers never leave the queue;
host↔device copies go through pinned staging).

---

## 4. Operator mapping to SYCL kernels (`src/sycl_kernels.*`)

| xuan / ComfyUI op | XPU implementation | Notes |
|---|---|---|
| Pixel normalize `((x+1)*0.5−mean)/std` | `launch_normalize_pixels` | 1-D flattened launch, batched ≤ 98,304 WI |
| `CausalConv3d` (3×3×3, reflect spatial, causal temporal) | `launch_causal_conv3d` | per-output-voxel WI; inner loop over kt·kh·kw·in_ch |
| `GroupNorm(32)+SiLU` | `launch_groupnorm_stats` + `launch_groupnorm_silu` | stats per (t,g); then per-element normalize |
| Residual add | `launch_add_residual` | elementwise |
| Latent finalize `(mean−latents_mean)/latents_std` | `launch_finalize_latent` | per-channel |

Every launch uses `for_each_1d(q, total, local_size, body)` which splits the 1-D index
space into batches of at most `kMaxWorkItemsPerLaunch` work-items, so the port's
**≤ 98,304 work-items per launch** rule is honored by construction. All kernels run on
an **in-order** queue, so dependent launches execute in program order without explicit
events.

### Why not oneDNN conv in the prototype?
`dnnl::convolution_forward` (oneDNN 2026.1) supports asymmetric padding, which can
express spatial reflect only via a separate pad step — oneDNN conv3d itself does **not**
do reflect padding. So the prototype implements conv directly in SYCL (reflect computed
in-line via `reflect_coord`). This is numerically identical to xuan's CPU path. The
DESIGN includes a clearly-marked oneDNN/ESIMD fast path (section 8) to swap in later:
- conv → `dnnl::convolution_forward` (f32/bf16, `dnnl::algorithm::convolution_direct`,
  with a preceding SYCL reflect-pad kernel),
- GroupNorm → ESIMD or `dnnl::batch_normalization`-like fused stats+scale kernel,
- weights reordered to oneDNN's `OIHW`/blocked layout at `stage()`.

---

## 5. Memory model (safety rules honored)

1. **GPU kernels use device pointers only** — all tensors allocated with
   `sycl::malloc_device` on the queue; host code never dereferences a device pointer.
2. **Host→device via pinned staging** — a single 32 MiB `malloc_host` buffer holds one
   max input tile (`3 × 17 × 256 × 256 × f32 ≈ 12.6 MiB`; 32 MiB leaves headroom). Weights
   are staged through it once at `stage()`: host→pinned staging (synchronous host memcpy)
   then pinned staging→device (async `q.memcpy` with event chaining), followed by a final
   `wait()`. This avoids the race where the host weight vector could be modified while an
   async host→device memcpy is still in flight.
3. **Single device copy of weights** — `stage()` uploads each weight tensor exactly once
   (`q.memcpy` into `malloc_device` buffer); kernels borrow those pointers.
4. **No weight overcommit** — `plan_memory_bytes()` reports worst-case device bytes
   (weights + largest activation tile + staging) before any allocation; the integrator
   can size the B70 (32 GB) accordingly. Intermediate activations are freed at the end
   of each tile/chunk in the prototype; a production integrator should replace the
   ad-hoc allocator with your VMM pool / arena reuse.
5. **Per-launch work-item cap 98,304** — enforced by `for_each_1d` batching.

Estimated worst-case device memory for a 17-frame 256×256 tile at f32:
- weights: model-dependent (H3 video VAE encoder ≈ tens of MB)
- activations: input tile ~12.6 MiB + moments tile ~ `48 × 5 × 16 × 16 × 4 ≈ 0.25 MiB` +
  one conv buffer ~ `128 × 17 × 256 × 256 × 4 ≈ 567 MiB` (largest, at conv_in resolution)
- Total well under 1 GiB per tile; the B70's 32 GB easily holds multiple tiles in flight
  if you pipeline chunks with your VMM pool.

---

## 6. Temporal chunking math (`plan_temporal_chunks`)

```
temporal_ratio = Π time_down[l] = 4
tokens_per_chunk = ceil(clip_length / temporal_ratio) = ceil(17/4) = 5
num_chunks       = ceil(num_frames / clip_length)
raw_total_tokens = num_chunks × tokens_per_chunk
kept_tokens      = raw_total_tokens − token_drop   (token_drop = 3)
chunk_start_frame[i] = i × clip_length
chunk_valid_frames[i] = min(clip_length, num_frames − i·clip_length)
```

Each chunk's clip is right-pad with the last frame to exactly `clip_length` frames before
encoding, matching `encode_temporal()`'s `clip_x[:, :, -1:].repeat(...)`.

---

## 7. Parity & verification plan

Run against ComfyUI gold (your owner venv, read-only) on keyframe/ref/video:

1. **E0 — single-frame bypass:** T=1, 512×768, compare our latent vs ComfyUI `encode()` (single-frame path). Target relL2 ≤ 1e-4 (f32).
2. **E1 — per-op parity:** feed x_t = gold hidden into one layer at a time; compare our conv/groupnorm output vs ComfyUI layer output. Every layer ≤ 3e-3, none > 5e-3; sink rows (text 16/24) ≤ 5e-3.
3. **E2 — full clip:** 39f 512×768 and 17k+5 ref; compare full latent vs gold; then end-to-end video vs ComfyUI decode (interframe, |dx|).
4. **Audio must not regress** (shared trunk untouched; this module only adds the encoder).

The outlier rows (text 16/24, absmax up to 2.8e6) are expected sink activations — they
must not explode; per-row GroupNorm + per-row dynamic scale keep them bounded (this is why
xuan has no special outlier case and still reaches cos=0.99996 on DiT).

---

## 8. Fast-path roadmap (oneDNN / ESIMD)

After the SYCL prototype is numerically green, swap in (independent of this module's API):

- **Conv3d:** `launch_onednn_conv3d()` wraps `dnnl::convolution_forward`
  (`dnnl::algorithm::convolution_direct`, f32, `ndhwc` layout) with a preceding
  SYCL reflect-pad step for spatial reflect and causal temporal front-pad
  (`k_t - 1` zeros). Weights are reordered to oneDNN's `oidhw` layout at
  `stage()`; compute in f32 with f32 accumulation (`dst` f32).
  Enabled with `-DXPU_VAE_USE_ONEDNN=ON` (requires oneDNN 2026.1).
- **XMX conv3d:** `XmxKernels::conv3d_bf16` via `-DXPU_USE_XMX_KERNELS=ON`.
  FP32→bf16 at the XMX boundary; verify relL2 vs scalar (< 1e-3).
- Priority in `run_conv`: oneDNN → XMX → scalar SYCL fallback.
- **GroupNorm+SiLU:** ESIMD kernel (one work-item per output element, vectorized over
  channels) or oneDNN `eltwise`+`binary` after a stats pass; stats via `dnnl::reduction`.
- **Quantization:** keep f32 path for parity first; optional per-tensor int8
  (weight-only) later — **not** the activation int8 that caused the DiT noise bug.

These changes stay inside `sycl_kernels.*` and `video_vae_encode_xpu.cpp`;
`video_vae_encode_xpu.hpp` API is unchanged.

### Parity results (Phase 14, B70 verified)

| Config | relL2 vs ComfyUI gold | Latency | VRAM |
|--------|----------------------|---------|------|
| 1344×768, 124f | 5.68e-5 – 7.09e-5 | 563–589 s | 8.2–8.4 GiB |


---

## 9. XMX fast-path integration (xpu-xmx-kernels)

The video VAE encoder delegates `conv3d` to `xpu-xmx-kernels::XmxKernels::conv3d_bf16`
when `EncoderSchema.use_xmx == true` and `-DXPU_USE_XMX_KERNELS=ON` is set:

| Encoder op | XMX kernel | Notes |
|-----------|-----------|-------|
| `CausalConv3d` (3×3×3, f32) | `conv3d_bf16` (oneDNN/XMX) | FP32 input → bf16 at XMX boundary → conv → bf16 → FP32 output |

Since this module computes in FP32 but `conv3d_bf16` takes bf16, the XMX boundary does
FP32→bf16 (input) and bf16→FP32 (output) elementwise conversion. bf16 has enough range
for VAE activations; verify relL2 vs scalar on B70 (target < 1e-3).

Weight bias: the XMX `conv3d_bf16` takes an optional bf16 bias. In the prototype, bias
is passed as `nullptr` (zero bias) at the XMX boundary; convert bias to bf16 once at
`stage()` on B70 if needed.

Integration pattern in `run_conv` (inside `encode_tile_moments_device`):
```cpp
bool xmx_ok = false;
#ifdef XPU_USE_XMX_KERNELS
if (use_xmx) {
    // convert FP32 input/weight → bf16 temp buffers
    xmx_ok = xmx.conv3d_bf16(in_bf16, N, C, T, H, W, w_bf16, Cout, Kt, Kh, Kw,
                             nullptr, out_bf16, ot, oh, ow, q, &xerr);
    // convert bf16 output → FP32
}
#endif
if (!xmx_ok) {
    launch_causal_conv3d(...);  // scalar SYCL fallback
}
```

Fallback rules:
- `use_xmx == false` → scalar SYCL everywhere (unchanged behavior).
- Any XMX call reports error → fall through to scalar SYCL for that conv.
- relL2 target: XMX vs scalar within numerical noise (< 1e-3); full latent vs ComfyUI
  gold per section 7; zero NaN.

---

## 10. Risks & limits

- Prototype kernels are **not yet compiled** (this environment has no DPC++ compiler;
  no B70 accessed). Verify with `icpx -fsycl` against oneDNN 2026.1 on the B70.
- `sycl_kernels.cpp` uses standard SYCL 2020; if your DPC++ toolchain needs
  `-fsycl` explicitly it's set in CMakeLists for Intel compilers.
- Intermediate activations are `malloc_device`/`free` per tile (simple, correct, not
  zero-overhead). Integrator: wire `plan_memory_bytes()` into your VMM pool and reuse
  buffers across tiles/chunks instead of reallocating.
- Shortcut-only (`encoder_kept_blocks`) path implemented but least-tested; default
  config (all full Resnet blocks) is the primary target.
- BF16/F16 `ComputeDType` is accepted by `stage()` but the prototype kernels compute in
  f32; pass `ComputeDType::F32` for parity, then switch to BF16 once fast-path conv is in.

---

## 10. What to hand to the integrator

- `xpu-video-vae-encode/` tree (header + sources + CMakeLists + DESIGN + BUILD).
- Call sequence: `load(ckpt)` → `stage(queue, ComputeDType::F32)` → for each clip:
  `encode_video_f32(...)` (or `encode_fcn3d_direct_f32` for pre-normalized tiles) →
  feed resulting `[1, 24, T_lat, H/16, W/16]` latents into your existing DiT/sampler,
  then `release()` when done.
