# DESIGN — xuan-XPU ControlNet / Control Hint Support

Intel Arc Pro B70 (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL) standalone
ControlNet / control hint module for the xuan-XPU pipeline. Provides control
hint conditioning (edge/depth/pose/custom hint image or video, control scale,
timestep range, start/end steps) injected into the DiT backbone via an extra
cond segment in the H3 multimodal packed layout, reusing the AddGuide/denoise
mask/reinject infrastructure (items 25/56) and the conditioning/elementwise
modules (items 40/44/54).

Original code, Apache-2.0, derivative of xuan src/models/h3/h3_controlnet_prep.*,
h3_full_modes.* (H3ControlNetMode, H3ControlNetRequestSpec,
compute_controlnet_active_steps, percent_to_h3_sigma) and ComfyUI
ControlNet/control hint semantics. Public information only.

PROTOTYPE: pure host C++20 + Python 3, compiles/runs standalone (no DPC++, no
B70, no GPU). SYCL device kernels are structured for fill-in on B70. Label:
"host prototype, not compiled here".

Safety rules honoured: independent module (`xpu-controlnet/` only); no edits to
existing `xpu/`, `dense/p10`, TE fallback; no private files/keys/personal data;
device pointers only in kernels; weights copied once via pinned staging; single
kernel launch ≤ 98,304 work-items; no weight overcommit.

---

## 1. Scope — Control Types Supported

Mirrors xuan `H3ControlNetMode` (h3_full_modes.hpp) and ComfyUI ControlNet
Union 2.0 hint types:

| Mode | Hint input | Preprocessing | Use case |
|------|-----------|---------------|----------|
| Depth | hint image/video | depth map (monodepth) or raw depth hint | depth-guided generation |
| Canny | hint image/video | Canny edge map | edge-guided generation |
| Pose | hint image/video | OpenPose skeleton | pose-guided generation |
| Tile | hint image/video | tiled/low-res hint (img2img style) | tile/upscale guidance |
| Inpaint | hint image + mask | inpaint mask + masked hint | inpainting |

Control hint can be a single image or a video (multi-frame). Each hint is
encoded to a latent via the VAE encoder (items 17/27) and packed as an extra
cond segment (kind = CondVideo, sub_index = control index) in the packed layout
(item 25 layout / item 42 preprocess).

Control parameters (per xuan `H3ControlNetRequestSpec`):
- `strength`: control hint strength (0.0 = off, 1.0 = full)
- `start_percent` / `end_percent`: timestep range where control is active
- `pass2_enabled`: whether control is active in pass 2 (two-pass mode)
- `has_control_video` / `has_mask` / `has_source_video`: input presence flags

Multiple control hints are supported by stacking multiple cond segments (one
per hint), each with its own control scale applied at injection time.

---

## 2. Integration Points

### 2.1 PackedLayout / AddGuide / multiref (items 25/42/56)

Control hint latents are packed as additional cond segments in
`H3MultimodalPackedLayout` (item 25). Each control hint corresponds to one
segment:

- kind_code = CondVideo (engine kind 1), sub_index = control hint index
- position_ids: (t, y, x) grid matching the hint latent spatial/temporal shape
- img_update = 0 (cond/ref, not target) — control hints are conditioning only
- Position in the sequence: after text, before/after other refs per ComfyUI
  control hint ordering; `target_origin_t` shifts accordingly

The control hint latent is upscaled/downscaled to match the target generation
resolution via `compute_ref_video_size` / ref video preprocessing (item 42),
then VAE-encoded to latent [1, 24, vt, h/16, w/16] (items 17/27).

### 2.2 Conditioning (items 40/44/54)

Control hint latents are fed as conditioning tokens into the DiT blocks via
the packed layout. The DiT block forward receives the cond segment and
incorporates control hint tokens via cross-attention (item 26 attention) —
control hint tokens attend to/are attended by target tokens per the segment
masking in `pack_h3_rows_with_cond_mask` (item 25).

Control scale is applied as a per-segment multiplier on the cond hint tokens
before injection (equivalent to ComfyUI control strength).

### 2.3 DiT forward (items 26/31/52)

No DiT block changes are required. Control hints are pure conditioning:
they enter as extra cond rows in the packed sequence and are consumed by the
existing attention/MLP machinery. The control strength schedule
(compute_controlnet_active_steps) gates whether control is active at each
step.

### 2.4 Denoise mask / reinject (items 25/56)

Control hints are conditioning, not denoise targets — they do not participate
in the reinject mask mechanism (mask==0 anchor / mask==1 generate applies to
target video/audio only). Control hints are always cond (img_update=0).

For inpaint mode, the denoise mask / reinject mechanism (item 56) is reused:
the inpaint mask defines which latent regions are anchored (mask==0) vs
generated (mask==1), and the control hint provides the hint content for the
anchored regions.

---

## 3. Preprocessing / VAE / Encoder (reuse existing modules)

| Preprocessing step | Module reused | Notes |
|-------------------|--------------|-------|
| Hint image/video decode | item 42 (ref media preprocess) | ffprobe/ffmpeg decode, RGB f32 [0,1] |
| Hint resize / canvas align | item 42 (compute_ref_video_size) | never upscale, ×32 canvas align |
| Hint → VAE latent | item 17/27 (video VAE encoder) | [1, 24, vt, h/16, w/16] f32 |
| Hint audio (if any) | item 27 (audio VAE encoder) | [1, 32, 2, Ta] f32 |
| Inpaint mask binarize + upscale | item 25/56 (controlnet_prep logic) | >0.5 binarize, fit/upscale, visibility |
| Hint latent pack | item 42 (packed layout) | cond segment in packed sequence |

No new VAE/encoder code is needed — existing item 17/27 VAE encoder and item 42
preprocess are reused. ControlNet-specific preprocessing (depth map, Canny,
Pose skeleton) is outside scope of this prototype; the caller supplies
preprocessed hint latents or raw hint media that the VAE encoder consumes.

---

## 4. Control Schedule (active steps)

Mirrors xuan `compute_controlnet_active_steps` / `percent_to_h3_sigma`:

```
start_sigma = percent_to_h3_sigma(start_pct, shift_v)   # sigma at start%
end_sigma   = percent_to_h3_sigma(end_pct, shift_v)     # sigma at end%
active[i] = (sigma_v[i] <= start_sigma) && (sigma_v[i] >= end_sigma) && strength > 0
```

Control is active for steps whose video sigma falls within [end_sigma,
start_sigma]. In pass 2 (two-pass mode), `pass2_enabled` controls whether
control continues.

Control strength at each active step: `strength` (constant) or a per-step
schedule derived from sigma interpolation between start/end.

---

## 5. Control Hint Injection (API)

```cpp
struct ControlHintSpec {
    H3ControlNetMode mode;           // Depth/Canny/Pose/Tile/Inpaint
    float strength = 1.0f;           // 0.0 = off
    float start_percent = 0.0f;      // 0.0 = start at first step
    float end_percent = 1.0f;        // 1.0 = end at last step
    bool pass2_enabled = false;      // active in pass 2
    bool has_mask = false;           // inpaint mask present
    // Hint media (caller-supplied public paths or latents)
    std::string hint_image_path;     // public hint image path
    std::string hint_video_path;     // public hint video path
    std::string inpaint_mask_path;   // public inpaint mask path (inpaint mode)
    // Optional pre-encoded hint latent (caller-owned, not copied here)
    const float* hint_latent = nullptr;   // [1, 24, vt, h/16, w/16] f32
    size_t hint_latent_numel = 0;
    const float* hint_mask_latent = nullptr; // [1, 1, Ta] or [1, 1, H, W] f32
    size_t hint_mask_numel = 0;
};

struct ControlHintResolved {
    H3ControlNetMode mode;
    int32_t cond_segment_index;      // index into packed layout segments
    int32_t latent_t, latent_h, latent_w;
    int32_t ref_audio_t;             // audio latent t if hint has audio
    float strength;
    float start_sigma, end_sigma;    // active sigma range
    bool active_at_step(int32_t step_idx, const std::vector<float>& sigmas_v) const;
};

class ControlNetModule {
public:
    // Parse + validate control hint request (host, no GPU)
    bool parse_request(const H3ControlNetRequestSpec& spec,
                       std::string* err = nullptr);

    // Resolve hint media → latents + cond segment (uses item 42 preprocess +
    // item 17/27 VAE encoder for latent encoding; caller supplies device buf)
    bool resolve_hint(const ControlHintSpec& spec,
                      const PreprocessConfig& pcfg,
                      ControlHintResolved& resolved,
                      std::string* err = nullptr);

    // Build active-step schedule from sigma schedule (host, no GPU)
    bool build_active_schedule(const std::vector<float>& sigmas_v,
                               float shift_v,
                               const ControlHintResolved& resolved,
                               std::vector<uint8_t>& active_steps,
                               std::string* err = nullptr);

    // Get control strength at a step (0.0 if inactive)
    float strength_at_step(int32_t step_idx,
                           const std::vector<uint8_t>& active_steps) const;

    // Inject control hint tokens into packed layout segments (host layout)
    bool inject_into_packed_layout(PackedLayout& layout,
                                   const ControlHintResolved& resolved,
                                   std::string* err = nullptr);

    void release();
};
```

---

## 6. Memory / Performance

| Component | Memory estimate (B70, 544p S=37,740) |
|-----------|--------------------------------------|
| Control hint latent [1,24,vt,h/16,w/16] f32 | vt=25 (124f): 24×25×24×48 ≈ 691 KB |
| Inpaint mask [1,1,H,W] f32 | 1344×768 ≈ 4 MB |
| Visibility latent [1,1,t_lat,h_lat,w_lat] f32 | t_lat=25: 25×24×48 ≈ 29 KB |
| Control hint cond segment in packed layout | included in text cond segment |
| Control scale schedule | steps × 4 bytes ≈ 80 bytes (20 steps) |

Control hint memory is negligible vs DiT weights (several GB) and activations.
Per-step control injection is O(cond segment tokens) — a GEMM multiply by
control strength, negligible vs DiT forward.

VRAM: control hint latents are staged once via pinned staging (item 33 VMM
pool) and reused every step. No per-step re-upload. No weight overmatch.

---

## 7. Accuracy / Performance / Risk

Accuracy targets (vs ComfyUI ControlNet gold, owner venv, read-only):
- Control hint latent vs ComfyUI control hint latent: relL2 ≤ 3e-3
- Active-step schedule vs ComfyUI ControlNet active steps: bit-exact
- Controlled generation vs ComfyUI ControlNet output: relL2 ≤ 3e-3 (depends on
  underlying DiT fidelity)

Performance:
- Control hint encoding: one-time VAE encode, ~100–500 ms
- Per-step control injection: O(cond tokens), ≪ 1 ms
- No impact on DiT forward time when control is disabled (strength=0)

Risks:
1. **ControlNet model patch format** — xuan ControlNet safetensors patch format
   must be probed/validated (forbidden INT4/W4A8/AWQ/GPTQ redline, item 35
   weight conversion). Risk: medium — document supported patch formats.
2. **Hint preprocessing parity** — depth/Canny/pose preprocessing must match
   ComfyUI ControlNet exactly. Risk: medium — caller supplies preprocessed
   hints or documents preprocessing.
3. **Control schedule alignment** — start/end percent → sigma mapping must
   match ComfyUI. Risk: low — mirrors xuan `percent_to_h3_sigma`.
4. **No compiler here** — host C++20 prototype only; SYCL device kernels (if
   any) untested on B70. Risk: high — mitigate by host validation first.

---

## 8. Test Plan

Host unit tests (compile/run anywhere, no B70):

1. `parse_request` — accept valid ControlNet request, reject forbidden
   quant tokens, invalid mode, out-of-range percent.
2. `percent_to_h3_sigma` — match xuan reference (start/end percent → sigma).
3. `compute_controlnet_active_steps` — match xuan reference active steps.
4. `resolve_hint` — hint resize / canvas align, latent shape correctness.
5. `inject_into_packed_layout` — cond segment added with correct kind_code,
   sub_index, img_update=0, position_ids grid.
6. `strength_at_step` — correct active/inactive steps.

B70 device tests (declared, skipped off-B70):
- Control hint VAE latent vs ComfyUI gold: relL2 ≤ 3e-3
- Controlled generation vs ComfyUI ControlNet gold: relL2 ≤ 3e-3
- Active-step schedule bit-exact vs ComfyUI

Acceptance: all host unit tests pass; API signatures stable; ControlNet disabled
(strength=0) is a no-op; fallback to no-control path retained.

---

## 9. Deliverables

1. `DESIGN.md` (this file)
2. `include/controlnet_kernels.hpp` — C++ public API (ControlNetModule)
3. `src/controlnet_kernels.cpp` — C++ host prototype (compilable with g++ -std=c++20)
4. `src/controlnet_schedule.cpp` — control schedule computation
5. `src/controlnet_prep.cpp` — hint preprocessing (resize, canvas align)
6. `tests/test_controlnet.cpp` — host unit test driver
7. `python/controlnet_pipeline.py` — Python pipeline stub
8. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`

SYCL device kernels: none required for control hint (control hints are
conditioning tokens, injected via packed layout). If future work adds
ControlNet model inference (control hint → control features), SYCL kernels
would be added here following item 54/56 patterns.
