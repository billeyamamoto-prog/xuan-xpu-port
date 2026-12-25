# DESIGN — xuan-XPU AddGuide / Denoise Mask / Reinject SYCL Device Kernels

Intel Arc Pro B70 (Xe-LP+, XMX BF16/INT8 dot pipes) + oneAPI DPC++ 2026.2 /
oneDNN 2026.1 / SYCL device kernel implementations for:

- **AddGuide keyframe/audio guide latent selection/placement/update**: resolved
  frame_idx (incl. negative ordinals count-from-end), multi-frame guide,
  timeline offset (FRAME_RESCALE × resolved_frame_index), cond segment packing
  into the H3 multimodal packed layout.
- **Denoise mask / reinject per-step**: mask==0 locks clean latent (anchor),
  mask==1 keeps model output; per-element replace with grid mask / row mask,
  latent shape/offset, index calculation; sizes S=37,740 (544p) and
  S=149,184 (1088p). Aligns with ComfyUI samplers.py + MiniMaxH3
  `scale_latent_inpaint` semantics.
- **Reinject state**: video/audio denoise mask [0,1], clean latent, token grid
  mask, row mask; per-step O(S) replace pipelined with the DiT compute stream.

Original code, Apache-2.0, derivative of xuan src/models/h3/h3_full_modes.*,
h3_controlnet_prep.* and ComfyUI MiniMaxH3AddGuide / samplers.py /
scale_latent_inpaint semantics. Extends item 25 (xpu-addguide-multiref host
layout/Python stub) and item 33 (pipeline skeleton) with SYCL device kernels +
host wrappers.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. SYCL device code
written for `icpx -fsycl` on B70; host wrappers compile standalone with any C++20
compiler (treat device pointers as host-accessible for validation). Label:
"not compiled here".

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging; single kernel launch ≤ 98,304 work-items; no weight overcommit;
independent module (`xpu-addguide-reinject-sycl-kernels/` only); existing `xpu/`
paths untouched; scalar item 25/33 fallback retained.

---

## 1. Performance Context

From prior handoffs: AddGuide / denoise mask / reinject are per-step operations
that must run every denoise step with minimal overhead (mask tensors are small,
O(S) per-step replace). The mask replace is memory-bandwidth bound on scalar
code; SYCL device kernels with SLM staging and chunked grid launch keep overhead
≪ DiT step time.

Accuracy target: bit-exact match to ComfyUI `samplers.py:650` +
`MiniMaxH3.scale_latent_inpaint` semantics for mask==0 anchor restore and
mask==1 model output preserve. No relL2 budget needed (elementwise replace is
exact), but NaN/Inf must not be introduced.

Performance target (B70, vs scalar host): reinject per-step ≥ 5× speedup via
chunked grid launch and coalesced memory access; overhead ≪ DiT step time.

---

## 2. Module Architecture

One kernel set with a host wrapper class:

| Kernel set | File | Host wrapper | Device kernels |
|------------|------|-------------|----------------|
| AddGuide / reinject | `src/kernels/reinject_kernels.cpp` | `ReinjectKernels` | build_reinject_state, reinject_step, mask_row_values, guide_select_place |

Common helpers (`src/kernels/xpu_common.cpp`):
- `bf16_rne`, `bf16_bits_to_f32`, `f32_to_bf16_bits`
- Latent shape/offset index calculation helpers
- Grid mask / row mask computation (2×2 patch amax + ceil(m*256)/256)

Work-item chunking via `rows_per_launch(n)` (cap 98,304) from items 40/44/44.

---

## 3. Reinject State & Mask Semantics

### 3.1 H3KeyframeReinjectState (mirrors xuan h3_full_modes.hpp)

```
video_shape   = [1, 24, T, H, W]           f32 device
audio_shape   = [1, 32, 2, Ta]             f32 device
video_clean_latent    [1, 24, T, H, W]     f32  (clean/anchor latent)
video_denoise_mask    [1, 1, T, H, W]      f32  (0=anchored, 1=generated)
video_token_grid_mask [1, 1, T, H_pad/2, W_pad/2] f32 (2x2 patch amax + ceil(m*256)/256)
video_patch_row_mask  [T * ceil(H/2) * ceil(W/2)] f32 (row values, empty if none)
audio_clean_latent    [1, 32, 2, Ta]       f32
audio_denoise_mask    [1, 1, 2, Ta]        f32
audio_token_grid_mask [1, 1, 2, Ta]        f32 (channel amax + ceil(m*256)/256)
audio_row_mask        [2 * Ta]             f32 (row values, empty if none)
has_masked_video, has_masked_audio         bool
```

### 3.2 Per-step reinject (matches ComfyUI samplers.py:650 + scale_latent_inpaint)

For each step with sigma_v, sigma_a, shift_v, shift_a:

```
video:   sve = max(sigma_v, 1 - VISUAL_COND_TIMESTEP)
         vx[c, i] = m * vx[c, i] + (1 - m) * ((1 - sve) * clean[c, i] + sve * noise[c, i])
         where m = video_token_grid_mask[i] (< 1 → anchor toward clean)
audio:   sae = max(shift_sig(sigma_v, shift_v, shift_a), 1 - AUDIO_COND_TIMESTEP)
         sc = carry ? audio_scale : 1.0
         ax[c, i] = m * ax[c, i] + (1 - m) * (((1 - sae) * clean[c, i] + sae * noise[c, i]) * sc)
         where m = audio_token_grid_mask[i]
```

- mask==0 (m < 1−1e-3): anchor → clean latent blended with noise at current sigma
- mask==1 (m ≈ 1): keep model output (generated)
- lock_audio: audio not denoised, only condition (t_a = 1.0)

### 3.3 Grid mask / row mask computation

```
video_token_grid_mask[t, y, x] = clamp(ceil(amax_2x2(mask[t, 2y:2y+2, 2x:2x+2]) * 256) / 256, 0, 1)
video_patch_row_mask[t, y, x] = video_token_grid_mask[t, y, x]  (non-empty iff any < 1−1e-3)
audio_token_grid_mask[c, i] = clamp(ceil(max(mask[c, i], mask[c+32, i]) * 256) / 256, 0, 1)
audio_row_mask[2*i] = audio_row_mask[2*i+1] = audio_token_grid_mask[c, i]
```

---

## 4. AddGuide Keyframe / Audio Guide Selection & Placement

### 4.1 Resolved keyframe (mirrors xuan H3ResolvedKeyframe)

```
raw_frame_idx        int32   (negative = count-from-end)
resolved_frame_index int32   (aligned into [0, target_frame_count))
timeline_offset_t    double  = FRAME_RESCALE * resolved_frame_index
crop_mode            Center
has_video / has_audio bool
guide_pixel_frames   int32   (<5 → 1 still; >=5 → 17k+5 family)
video_latent_t/h/w   int32
video_latent         [1, 24, vt, h, w] f32 (optional)
max_audio_latent_t   int32   (floor(target_audio_t - timeline_offset_t + 1e-9))
cropped_audio_latent_t int32 (min(raw_audio_latent_t, max_audio_latent_t))
audio_latent         [1, 32, 2, cropped_audio_latent_t] f32 (optional)
```

### 4.2 Frame sampling (17k+5 family)

```
cf = min(raw_frame_count, max(1, target_frame_count))
if cf < 5: cf = 1, latent_t = 1 (still frame)
else:   k = (cf - 5) // 17, cf = 17k + 5, latent_t = 2 + 5k
```
Family: 5→1, 22→2, 39→3, …, 124→25, 243→47, 362→69.

### 4.3 Audio cropping

```
max_audio_latent_t = floor(target_audio_t - timeline_offset_t + 1e-9)
cropped_audio_latent_t = min(raw_audio_latent_t, max_audio_latent_t)
```
Audio latent cropped to [cropped_start, cropped_start + cropped_audio_latent_t)
where cropped_start = round(timeline_offset_t) clamped to [0, at-1].

---

## 5. Public API (headers)

### `include/reinject_kernels.hpp`

```cpp
struct ReinjectConfig {
    float visual_cond_timestep = VISUAL_COND_TIMESTEP;  // ~0.999
    float audio_cond_timestep = AUDIO_COND_TIMESTEP;    // ~1.0
    float frame_rescale = 5.0/3.0;                      // FRAME_RESCALE
    int32_t min_frames = 5, frame_stride = 17;
    int32_t spatial_patch = 2;
    float mask_threshold = 1.0f - 1e-3f;
};

struct ReinjectState {
    // video
    int32_t video_t, video_h, video_w;
    float* video_clean_latent;     // [1, 24, T, H, W] device
    float* video_denoise_mask;     // [1, 1, T, H, W] device
    float* video_token_grid_mask;  // [1, 1, T, H_pad/2, W_pad/2] device
    float* video_patch_row_mask;   // [T * ceil(H/2) * ceil(W/2)] device (optional)
    bool has_masked_video;
    // audio
    int32_t audio_t;
    float* audio_clean_latent;     // [1, 32, 2, Ta] device
    float* audio_denoise_mask;     // [1, 1, 2, Ta] device
    float* audio_token_grid_mask;  // [1, 1, 2, Ta] device
    float* audio_row_mask;         // [2 * Ta] device (optional)
    bool has_masked_audio;
};

struct ResolvedKeyframe {
    int32_t raw_frame_idx, resolved_frame_index;
    double timeline_offset_t;
    int32_t guide_pixel_frames, video_latent_t, video_latent_h, video_latent_w;
    bool has_video, has_audio;
    int32_t max_audio_latent_t, cropped_audio_latent_t;
    const float* video_latent;  // [1, 24, vt, h, w] device or host-accessible
    size_t video_numel;
    const float* audio_latent;  // [1, 32, 2, cropped_audio_latent_t] device or host-accessible
    size_t audio_numel;
};

class ReinjectKernels {
public:
    explicit ReinjectKernels(const ReinjectConfig& cfg) : cfg_(cfg) {}

    // Build reinject state from resolved keyframes (host-side mask/row computation,
    // device pointers for latent buffers).
    bool build_reinject_state(queue& q,
                              int32_t video_t, int32_t video_h, int32_t video_w,
                              int32_t audio_t,
                              const std::vector<ResolvedKeyframe>& keyframes,
                              ReinjectState& state,
                              std::string* err = nullptr);

    // Per-step reinject: mask==0 anchor to clean, mask==1 keep model output.
    // Pipelined with DiT compute stream; O(S) per-step.
    bool reinject_step(queue& q,
                       const ReinjectState& state,
                       float sigma_v, float sigma_a,
                       const float* video_noise, float* io_video_x,
                       const float* audio_noise, float* io_audio_x,
                       bool audio_in_sampler_carry_space, float audio_scale,
                       std::string* err = nullptr);

    // Compute mask row values (grid mask → row mask) for sparse reinject.
    bool compute_mask_row_values(queue& q,
                                 const float* mask_thw,  // [T, H, W] f32
                                 int32_t latent_t, int32_t mask_h, int32_t mask_w,
                                 int32_t lat_h_pad, int32_t lat_w_pad,
                                 float* out_row_mask,  // [T * ceil(H/2) * ceil(W/2)] device
                                 bool& has_mask,
                                 std::string* err = nullptr);

    // Select/place AddGuide keyframe/audio guide latent into cond segment.
    bool select_place_guide(queue& q,
                            const ResolvedKeyframe& kf,
                            float* cond_latent,   // [1, 24, T_cond, H, W] device
                            int32_t cond_t, int32_t cond_h, int32_t cond_w,
                            int32_t place_t, int32_t place_h, int32_t place_w,
                            std::string* err = nullptr);

    void release();

private:
    ReinjectConfig cfg_;
};

// Chunking helper — keep every kernel launch <= 98,304 work-items.
inline constexpr int32_t kMaxWorkItemsPerLaunch = 98304;
inline int32_t rows_per_launch(int32_t n) {
    if (n <= 0) return n;
    return (n <= kMaxWorkItemsPerLaunch) ? n : kMaxWorkItemsPerLaunch;
}

// Frame sampling (17k+5 family).
struct RefVideoSample {
    int32_t sampled_frames, latent_t;
};
RefVideoSample sample_ref_video(int32_t raw_frame_count, int32_t target_frame_count);

// Audio latent crop for a keyframe.
int32_t keyframe_audio_crop_t(int32_t target_audio_t, double timeline_offset_t,
                              int32_t raw_audio_latent_t);
int32_t keyframe_audio_start_t(double timeline_offset_t, int32_t target_audio_t);
```

---

## 6. Integration with item 25 (host layout) + item 33 (pipeline)

Per denoise step, after DiT forward produces model output `io_video_x` / `io_audio_x`:

```
1. build_reinject_state() — once per sample (host-side mask/row computation,
   device pointers for clean latent/mask buffers). Small mask tensors, O(S).
2. reinject_step() — every step, after DiT forward, before/after sampler Euler
   update. mask==0 → anchor to clean; mask==1 → keep model output.
   Pipelined with DiT compute stream; overhead ≪ DiT step.
3. select_place_guide() — place AddGuide keyframe/audio guide latent into cond
   segment at resolved frame_idx / timeline offset.
```

Memory: mask tensors are small (video_denoise_mask [1,1,T,H,W] f32, S=37,740 for
544p → ~150 KB; row mask even smaller). Single device weight copy via pinned
staging at state build time. No overmatch: reinject state allocated once, reused
every step.

---

## 7. Accuracy / Perf / Risk

Accuracy targets (bit-exact vs ComfyUI samplers.py + scale_latent_inpaint):
- mask==0 rows: clean latent anchor (bit-exact replace)
- mask==1 rows: model output preserved (bit-exact)
- No NaN/Inf introduced

Performance targets (B70, vs scalar host):
- Reinject per-step: ≥ 5× speedup, overhead ≪ DiT step time
- Mask/row computation: O(S), single pass

Risks:
1. **Mask threshold semantics** — must match ComfyUI `mask_row_values` exactly
   (2×2 patch amax + ceil(m*256)/256, threshold 1−1e-3).
2. **Audio carry space** — `audio_in_sampler_carry_space` and `audio_scale`
   must match ComfyUI `scale_latent_inpaint`.
3. **Negative frame_idx** — count-from-end must match xuan
   `resolve_h3_keyframes_and_guides`.
4. **No compiler here** — all device code untested on B70.

---

## 8. Test Plan

Host unit tests (compile/run anywhere, no B70):
- `sample_ref_video` 17k+5 family (5/22/39/…/124/243/362), latent_t
- `keyframe_audio_crop_t` / `keyframe_audio_start_t` vs xuan formula
- `compute_mask_row_values` vs manual 2×2 patch amax + ceil(m*256)/256
- `reinject_step` vs manual mask==0 anchor / mask==1 keep (bit-exact)
- `build_reinject_state` state assembly correctness

B70 device tests (declared, skipped off-B70):
- Each kernel ≤ 98,304 work-items
- Device pointers only; single state allocation; no overmatch
- Reinject step bit-exact vs ComfyUI samplers.py + scale_latent_inpaint
- End-to-end AddGuide multi-frame/audio guide vs ComfyUI gold

Acceptance: all host unit tests pass; B70 device tests meet bit-exactness.

---

## 9. Deliverables

1. `DESIGN.md` (this file)
2. `include/sycl_compat.hpp`, `include/bf16_rne.hpp`
3. `include/reinject_kernels.hpp`
4. `src/kernels/reinject_kernels.cpp`
5. `src/kernels/xpu_common.cpp` (+ header)
6. `tests/test_reinject_kernels.cpp`
7. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`
