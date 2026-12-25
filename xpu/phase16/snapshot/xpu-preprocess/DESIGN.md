# DESIGN — xuan-XPU Reference Media Preprocessing + Prompt Tag / Vision Packaging Module

MiniMax-H3 (xuan, Apache-2.0) reference image/video/audio preprocessing and prompt-tag/vision
packaging ported to standalone host C++/Python (no Intel XPU / B70 needed). Prepares ref media
and prompt tags so they can be packed into the H3 multimodal conditioned sequence (item 25
AddGuide/multiref layout + item 40 conditioning TE tokenizer input).

Original code, Apache-2.0, derivative of xuan src/models/h3/h3_full_modes.*,
h3_cond_builder.*, h3_controlnet_prep.* and ComfyUI MiniMaxH3 preprocessing/packing semantics.
Public information only.

PROTOTYPE: pure host C++20 + Python 3, compiles/runs standalone (no DPC++, no B70, no GPU).
SYCL-free; device-free. Label: "host prototype, not compiled on B70".

Safety rules honoured: independent module — new `xpu-preprocess/` directory only; no edits to
existing `xpu/`, `dense/`, `p10/`, TE fallback paths; no private files/keys/personal data; all
media paths are caller-supplied public paths.

---

## 1. Scope — Preprocessing + Packaging Components

Per xuan h3_full_modes.* / h3_cond_builder.* / h3_controlnet_prep.* and ComfyUI MiniMaxH3
preprocessing, this module owns everything *before* the DiT conditioning pack:

| # | Component | Input | Output | Precision |
|---|-----------|-------|--------|-----------|
| 1 | Ref image resize | image W×H, mode (Match/Max), target W×H | scaled W×H (≤2048 short edge, never upscale, ×32 align) | host F32/int |
| 2 | Ref video frame sampling | frame count, target frame count | sampled frame count (17k+5 family: 5, 124, 243, 362…), latent t | host int |
| 3 | Audio preprocess | audio latent [1,32,2,Ta] / waveform | resampled/padded/trimmed audio latent [1,32,2,Ta′] | host F32 |
| 4 | Latent/audio pack 前置 | ref/guide latents | packed device-ready latent buffers ([1,24,t,h,w], [1,32,2,Ta]) | host F32 |
| 5 | Prompt tag parser | prompt string, ref counts | validated tag indices (<Picture i>/<Video k>/<Audio j>/@image_/…) | host string/int |
| 6 | Qwen vision blocks / <T.T seconds> | ref video frame count, fps | qwen_timestamps_sec (2 fps), position_ids t-axis | host F64 |
| 7 | Multi-ref tag alignment | refs × modalities | ordinal per modality (<Picture 1>, <Video 2>, <Audio 3>…), tag strings | host string |
| 8 | Packed layout builder | text len + refs + keyframes + target | H3MultimodalPackedLayout (position_ids, segments, img/audio pos/update) | host F64/int |

Components 1–4 are *media preprocessing* (pure CPU). Components 5–8 are *prompt packaging*
(builds the conditioning sequence that item 40's conditioning module consumes as text_embeds +
position_ids + segments).

---

## 2. Component Designs

### 2.1 Ref image resize (Match / Max)

Mirrors xuan `compute_h3_ref_image_size` / `compute_h3_image_edit_ref_size` /
`compute_h3_ref_video_size` (h3_full_modes_plan.cpp).

- **Match**: scale = min(1.0, sqrt((tw·th)/(iw·ih))) — aspect-preserving downscale to fit the
  target generation area, **never upscale**.
- **Max**: scale = min(1.0, 2048 / short_edge(iw, ih)) — downscale so short edge ≤ 2048,
  **never upscale**.
- Result: `round(iw·s)`, `round(ih·s)`, then align each to `canvas_multiple` (default 32), with a
  floor of `canvas_multiple`.
- Video refs additionally capped at `H3_BASE_SHORT_EDGE=768` short edge and
  `H3_MAX_ADAPT_PIXELS=768·1344` total pixels (adapt canvas).
- No upscale: if scaled dim > original, clamp to original (then ×32 align may still round up;
  this matches xuan's `align_h3_canvas_dim` floor).

API:
```
std::pair<int32_t,int32_t> compute_ref_image_size(img_w, img_h, target_w, target_h, mode, canvas_multiple=32);
std::pair<int32_t,int32_t> compute_ref_video_size(vid_w, vid_h, canvas_multiple=32);
```

### 2.2 Ref video frame sampling (17k+5 family)

Mirrors xuan `compute_controlnet_frame_count` / ref video sampling (h3_controlnet_prep.hpp,
h3_full_modes_plan.cpp).

Given target frame count `tfc` and raw frame count `rf`:
- `cf = min(rf, max(1, tfc))` — clamp to target.
- If `cf < 5`: `cf = 1` still frame, latent_t = 1.
- Else: `k = (cf - 5) / 17` (integer div), `cf = 17·k + 5`, latent_t = `2 + 5·k`.
- Family: 5→1, 22→2, 39→3, …, 124→25, 243→47, 362→69 … (matches 5, 124, 243, 362 latent
  frame counts).

Qwen vision timestamps (2 fps): for sampled frames `cf`, emit `t = 0, 0.5, 1.0, …` seconds while
`t < cf / 24.0` (24 fps assumed). These become `<T.T seconds>` vision-block anchors and the
video segment's t-coordinate spacing in position_ids.

API:
```
struct RefVideoSample { int32_t sampled_frames; int32_t latent_t; std::vector<double> qwen_timestamps_sec; };
RefVideoSample sample_ref_video(int32_t raw_frame_count, int32_t target_frame_count, double fps=24.0);
```

### 2.3 Audio preprocess (resample / pad / trim)

Audio latent shape: `[1, 32, 2, Ta]` (channels=32, tracks=2, latent time Ta). Audio latent fps =
40.0, video fps = 24.0, so `Ta = round(frame_count · 40/24)`.

- **Trim**: if `raw_Ta > target_Ta`, keep first `target_Ta`.
- **Pad**: if `raw_Ta < target_Ta`, pad with zeros (silence) to `target_Ta`.
- **Resample**: interface only (no resample library dependency). Caller supplies an external
  resampled waveform; this module validates shape/pad/trim and packs to `[1,32,2,Ta]`.
- Soundtrack audio for ref video: `Ta = ceil(cf · 5/3 − 1e-9)` (FRAME_RESCALE = 5/3).

API:
```
struct AudioPrep { int32_t out_t; std::vector<float> latent; };  // [1,32,2,out_t]
AudioPrep prep_audio_latent(const float* in, int32_t in_t, int32_t target_t);  // pad/trim/validate
```

### 2.4 Latent / audio pack 前置

- Ref image latent: `[1, 24, 1, th/16, tw/16]` (spatial compression 16).
- Ref video latent: `[1, 24, vt, ch/16, cw/16]`.
- Ref audio latent: `[1, 32, 2, Ta]`.
- Guide (AddGuide) keyframe latent: `[1, 24, guide_vt, lat_h, lat_w]` + audio `[1, 32, 2, cropped_Ta]`.
- Target video/audio: `[1, 24, T, H, W]` / `[1, 32, 2, Ta]`.

All packed as contiguous F32 host buffers, ready for pinned H2D staging (item 40 / item 33
VMM pool). This module produces host buffers only; the caller uploads once via pinned staging.

### 2.5 Prompt tag rules

Mirrors xuan `parse_h3_prompt_refs` / `validate_h3_multimodal_prompt_tags` (h3_cond_builder.cpp,
h3_full_modes_plan.cpp).

Recognised tags (ComfyUI MiniMaxH3 convention):
- `<Picture i>` / `<Video k>` / `<Audio j>` — 1-based per modality ordinal, `i` must close with
  `>`.
- `@image_i` / `@video_k` / `@audio_j` — legacy short form.
- Negative ordinals (`<Picture -1>`) supported for count-from-end (xuan parity).

Validation:
- Every tag index `v` must satisfy `1 ≤ v ≤ num_<modality>`, else error.
- Malformed tag (missing digits, missing `>`, no digit after prefix) → error.
- Duplicate indices deduped, sorted ascending.
- Cross-check: number of distinct `<Picture>` tags in prompt must equal number of ref images
  supplied; same for `<Video>`, `<Audio>`. Mismatch → error (tag/ref alignment).

API:
```
struct TagRefs { std::vector<int32_t> pictures, videos, audios; };
bool parse_prompt_tags(prompt, num_pictures, num_videos, num_audios, TagRefs&, std::string* err);
bool validate_prompt_tags(prompt, num_pictures, num_videos, num_audios, std::string* err);
```

### 2.6 Qwen vision blocks / <T.T seconds>

Ref videos carry `qwen_timestamps_sec` (2 fps, from `sample_ref_video`). These are emitted as
`<T.T seconds>` vision-block anchors in the prompt and drive the video segment's t-axis in
position_ids (xuan `append_vseg`: t_coord = base_t + frame_rescale · latent_pixel_frame_starts[t]).

The text segment uses position_ids `(i, 0, 0)` for i in [0, text_len). Video/audio segments
use `(t, y, x)` grid coordinates (3-axis RoPE).

### 2.7 Multi-ref tag alignment

Ordinals are 1-based **per modality**: `<Picture 1>`, `<Picture 2>`, …; `<Video 1>`, …; `<Audio 1>`, …
Order in the packed layout follows xuan `build_h3_multimodal_packed_layout`:
1. Text segment (`kind=Text`, update=target for video/audio target segment later)
2. Ref blocks in supplied order: Image → `<Picture i>` (kind=RefImg, update=0=cond), Audio →
   `<Audio j>` (kind=RefAudio, update=0), Video(+Audio) → `<Video k>` (+`<Audio j>` soundtrack)
   (kind=RefImg/RefAudio, update=0)
3. AddGuide keyframes: Cond (kind=CondVideo, update=0) + CondAudio (kind=RefAudio, update=0)
   at `target_origin_t + timeline_offset_t`
4. Target audio: kind=Audio, update=1 (target) at `target_origin_t`
5. Target video: kind=Video, update=1 (target) at `target_origin_t`

`img_update` / `audio_update`: 0 = cond/ref (cross-attention condition), 1 = target (denoise
object). This is the AddGuide/inpaint key.

### 2.8 Packed layout builder output

`H3MultimodalPackedLayout`:
- `packed.position_ids`: F64 [seq_len, 3]
- `packed.segments`: [{start, stop, kind_code, sub_index}]
- `comfy_segment_kinds`: [H3ComfySegmentKind …] mirror
- `img_pos`, `img_update`: per-image-row position + update flag
- `audio_pos`, `audio_update`: per-audio-row position + update flag
- `target_origin_t`: t where target audio/video begins
- `signature`: (text_len, latent_t, lat_h_pad, lat_w_pad, audio_t)

Consumed by item 40 conditioning (position_ids → RoPE cos/sin; segments → refiner/patch
embedding mask) and item 25 AddGuide/reinject (img_update/audio_update → mask replace).

---

## 3. Public API (include/preprocess_xpu.hpp)

All host C++20, zero GPU, zero DPC++. Python mirror in `python/xpu_preprocess_pipeline.py`.

```cpp
struct PreprocessConfig {
    int32_t canvas_multiple = 32;
    int32_t spatial_patch = 2;
    double coord_scale = 32.0;
    double frame_rescale = 5.0 / 3.0;   // FRAME_RESCALE
    double video_fps = 24.0;
    double audio_latent_fps = 40.0;
    std::vector<int32_t> frame_per_token{1, 4, 4, 4, 4};
    int32_t audio_tracks_per_step = 2;
    int32_t min_frames = 5, frame_stride = 17;
    int32_t latent_tokens_per_stride = 5;
    int32_t base_latent_tokens = 2;
};

// 2.1 Ref image resize
std::pair<int32_t,int32_t> compute_ref_image_size(int32_t img_w, int32_t img_h,
                                                  int32_t target_w, int32_t target_h,
                                                  H3RefImageSizeMode mode,
                                                  int32_t canvas_multiple=32, std::string* err=nullptr);
std::pair<int32_t,int32_t> compute_ref_video_size(int32_t vid_w, int32_t vid_h,
                                                  int32_t canvas_multiple=32, std::string* err=nullptr);

// 2.2 Ref video frame sampling
struct RefVideoSample { int32_t sampled_frames; int32_t latent_t; std::vector<double> qwen_timestamps_sec; };
RefVideoSample sample_ref_video(int32_t raw_frame_count, int32_t target_frame_count,
                                double fps=24.0, std::string* err=nullptr);

// 2.3 Audio preprocess
struct AudioPrep { int32_t out_t; std::vector<float> latent; };  // [1,32,2,out_t]
AudioPrep prep_audio_latent(const float* in_latent, int32_t in_t, int32_t target_t,
                            std::string* err=nullptr);

// 2.4 Tag parsing
struct TagRefs { std::vector<int32_t> pictures, videos, audios; };
bool parse_prompt_tags(const std::string& prompt, int32_t num_pictures, int32_t num_videos,
                       int32_t num_audios, TagRefs& out, std::string* err=nullptr);
bool validate_prompt_tags(const std::string& prompt, int32_t num_pictures, int32_t num_videos,
                          int32_t num_audios, std::string* err=nullptr);

// 2.5 Ref specs & blocks (mirror xuan H3RefImageSpec / H3RefVideoSpec / H3RefAudioSpec /
//     H3ResolvedRefBlock / H3RefPresentationItem)
struct RefImageSpec { int32_t width, height; };  // latent_data supplied by caller's VAE
struct RefVideoSpec { int32_t width, height, frame_count; bool has_soundtrack=false; int32_t soundtrack_audio_latent_t=0; };
struct RefAudioSpec { int32_t audio_latent_t=0; };
struct RefPresentationItem { int32_t kind; int32_t ordinal; std::string tag; int32_t scaled_w, scaled_h, cropped_frames; std::vector<double> qwen_timestamps_sec; };
struct ResolvedRefBlock { int32_t kind; int32_t latent_t, latent_h, latent_w, ref_audio_t; };

bool resolve_multimodal_refs(int32_t target_w, int32_t target_h, int32_t target_frame_count,
                             H3RefImageSizeMode ref_image_size,
                             std::span<const RefImageSpec> ref_images,
                             std::span<const RefVideoSpec> ref_videos,
                             std::span<const RefAudioSpec> ref_audios,
                             std::vector<RefPresentationItem>& out_presentation,
                             std::vector<ResolvedRefBlock>& out_ref_blocks,
                             const PreprocessConfig& cfg, std::string* err=nullptr);

// 2.6 Packed layout builder (mirror xuan H3MultimodalPackedLayout)
struct PackedLayout {
    std::vector<double> position_ids;   // [seq_len, 3]
    std::vector<int32_t> segments;      // flat [start, stop, kind_code, sub_index] × n
    std::vector<int32_t> img_pos;       // row indices in position_ids for image rows
    std::vector<uint8_t> img_update;    // 0=cond/ref, 1=target
    std::vector<int32_t> audio_pos;
    std::vector<uint8_t> audio_update;
    double target_origin_t;
    int32_t text_len, latent_t, lat_h_pad, lat_w_pad, audio_t;
};
bool build_packed_layout(int32_t text_len,
                         std::span<const ResolvedRefBlock> refs,
                         int32_t target_audio_t,
                         int32_t target_video_t, int32_t target_latent_h, int32_t target_latent_w,
                         std::vector<PackedLayout>& out,   // pos + (optional neg)
                         const PreprocessConfig& cfg, std::string* err=nullptr);
```

---

## 4. Integration with item 25 (AddGuide/multiref) + item 40 (conditioning TE)

- Output `PackedLayout.position_ids` → item 40 RoPE cos/sin generator (`rope.inv_freq` +
  3-axis cos/sin, F64 [S,3] → [S,48]).
- Output `segments` + `img_update`/`audio_update` → item 25 packed-sequence condition row
  assembly (`pack_h3_rows_with_cond_mask`: update_mask rows = target, else cond).
- Ref latents (`[1,24,t,h/16,w/16]`, `[1,32,2,Ta]`) → item 40 patch embed (video/audio patch
  proj) as conditioning tokens.
- Guide keyframes → item 25 reinject state (video/audio denoise mask + clean latent replace per
  step).

Do not modify existing `xpu/` paths; this module's host buffers are handed to item 33's VMM
pool for single pinned H2D staging.

---

## 5. Accuracy / Risk / Limits

Accuracy targets (vs ComfyUI/torch gold, owner venv, read-only):
- `compute_ref_image_size` Match/Max: exact dims vs xuan `compute_h3_ref_image_size` (0 diff).
- `sample_ref_video`: sampled_frames / latent_t / qwen_timestamps_sec exact vs xuan ref video
  sampling (0 diff).
- `validate_prompt_tags`: accept/reject set identical to xuan `validate_h3_multimodal_prompt_tags`.
- `build_packed_layout`: position_ids / segments byte-identical to xuan
  `build_h3_multimodal_packed_layout` for same inputs.

Risks:
1. **No resample library**: audio resample is interface-only; caller must supply resampled
   waveform. Pad/trim validated exactly. Risk: low.
2. **24 fps assumption**: qwen timestamps assume 24 fps video; mismatch vs source fps shifts
   `<T.T seconds>` anchors. Risk: medium — document fps param.
3. **Tag/ref count mismatch**: validated at pack time; clear error messages. Risk: low.
4. **Pure host**: no GPU acceleration; preprocessing is lightweight (ms scale) so acceptable.
   Risk: low.

---

## 6. Test Plan

Host unit tests (compile/run anywhere, no B70):

1. `compute_ref_image_size` Match/Max vs hand-computed xuan expectations, incl. no-upscale and ×32 align.
2. `sample_ref_video` frame-count family (5/22/39/…/124/243/362), latent_t, qwen_timestamps_sec count & values.
3. `prep_audio_latent` pad/trim exact lengths, zero-pad content.
4. `parse_prompt_tags` / `validate_prompt_tags`: accept valid, reject out-of-range/malformed,
   dedup+sort, negative ordinals.
5. `build_packed_layout`: position_ids/segments vs reference hand-built layout for a mixed
   ref (1 picture + 1 video + 1 audio) + target; verify img_update/audio_update flags (0 cond,
   1 target).
6. Cross-check tag count vs ref count mismatch → error.

Acceptance: all host unit tests pass; API signatures stable; no crashes on empty/missing refs.

---

## 7. Deliverables

1. `DESIGN.md` (this file)
2. `include/preprocess_xpu.hpp` — C++ public API
3. `src/preprocess_xpu.cpp` — C++ host prototype (compilable with g++ -std=c++20)
4. `src/test_preprocess.cpp` — host unit test driver
5. `python/xpu_preprocess_pipeline.py` — Python mirror (ComfyUI node-aligned)
6. `BUILD.md`, `BENCHMARK.md`
