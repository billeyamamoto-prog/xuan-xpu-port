# xuan AddGuide / denoise mask / 多參考輸入 — Intel XPU port 設計

目標：把 MiniMaxH3AddGuide（任意 frame_idx / 多幀 / audio guide）、denoise mask / inpaint、ref_image_size="max"、多張參考圖／多條參考影片／音訊變體，從 ComfyUI 語義對齊到 xuan 的 XPU port。設計為**獨立 module（Python layout/sampler/pipeline + C++/SYCL 介面）**，可整合進現有 T2VA/FL2VA/Ref2VA pipeline，不改既有路徑。

全部基於公開資訊（xuan Apache-2.0 src/models/h3/：h3_full_modes.hpp、h3_cond_io.hpp、h3_cond_builder.hpp、h3_cond_assembler.hpp、h3_sampler.hpp；ComfyUI MiniMaxH3AddGuide / model.py / samplers.py 語義事實，不複製 ComfyUI 程式碼）。作者：外鄉人（Orca）。此環境無 DPC++/B70，原型不在此編譯；B70 驗證由你們安排。

---

## 1. xuan 已有的對應（可直接複用）

xuan repo 已經把 ComfyUI 的 PackedLayout / conditioning / keyframe-reinject 語義映射成 C++（src/models/h3/h3_full_modes.hpp，inline，header-only）：

- `H3GuideSpec`（frame_idx、has_image、raw_image_frames、crop_mode、video/audio latent）→ `resolve_h3_keyframes_and_guides()` → `H3ResolvedKeyframe`（resolved_frame_index、timeline_offset、video_latent、audio_latent、crop）。
- `H3RefImageSpec / H3RefVideoSpec / H3RefAudioSpec` + `ref_image_size`（Match / Max）→ `resolve_h3_multimodal_refs()` → `H3ResolvedRefBlock` + `H3RefPresentationItem`（<Picture i>, <Video k>, <Audio j>）。
- `H3KeyframeReinjectState`（video_denoise_mask、audio_denoise_mask、video_token_grid_mask、video_patch_row_mask、audio_*mask）→ `build_h3_keyframe_reinject_state()`。
- `reinject_h3_keyframe_latents_step()`：per-step latent mask + replace（對 ComfyUI samplers.py:650 + MiniMaxH3.scale_latent_inpaint）。
- `build_h3_multimodal_packed_layout()` / `build_h3_packed_layout()` → `H3MultimodalPackedLayout`（packed sequence、img_update / audio_update：0=cond/ref，1=target）。
- `H3ComfySegmentKind` / `to_engine_segment_kind()`：ComfyUI segment label → H3SegmentKind（Text/CondVideo/RefAudio/Audio/Video）。
- `H3FullModeSpec`（guides / ref_images / ref_videos / ref_audios / ref_image_size / controlnet / twopass）→ `validate_h3_full_mode_spec()` → `H3ValidatedModePlan`。

你們要做的 XPU port 工作，不是重發明上述邏輯，而是：**把這些 host-side packing/mask/reinject 邏輯包成可從 Python sampler/pipeline 呼叫的介面**，並把 mask replace 與 packed-sequence update 做成可在 XPU 上執行的輕量 kernel（或 host F32 fallback），接到你們現有的 DiT encode/sampler 路徑。

---

## 2. 功能拆解與 XPU 對齊設計

### 2.1 MiniMaxH3AddGuide（任意 frame_idx / 多幀 / audio guide）

輸入：`H3GuideSpec`（frame_idx 負數從尾數、has_image、raw_image_frames、crop_mode=Center、video_latent/audio_latent 可選）。

XPU 端介面：
```cpp
struct AddGuideInput {
    int32_t frame_idx;
    bool has_image;
    int32_t raw_image_frames;   // <5 -> 1 still; >=5 -> crop to 17k+5
    H3ResizeCropMode crop_mode; // Center (last_frame / AddGuide)
    const float* video_latent;  // [1,24,guide_vt,lat_h,lat_w] or nullptr
    size_t video_latent_numel;
    const float* audio_latent;  // [1,32,2,raw_audio_latent_t] or nullptr
    size_t audio_latent_numel;
};
// 輸出：H3ResolvedKeyframe（resolved frame index、timeline offset、裁剪後 latent）
```

複用 `resolve_h3_keyframes_and_guides()`（host C++，無 GPU 需求）。XPU 介面只負責：將 resolved keyframe 的 video/audio latent 上傳到 device（pinned staging，單一 copy），並標記在 packed layout 裡的位置（cond segment，kind=RefVideo/RefAudio 或 CondVideo 視 guide type 而定）。多幀 guide：raw_image_frames>=5 時當 ref_video 處理（17k+5 裁剪）；單幀當 ref_image。

### 2.2 denoise mask / inpaint

`H3KeyframeReinjectState` 已定義全部 mask：
- `video_denoise_mask [1,1,T,H,W]`：0 = anchored（參考/keyframe 鎖住），1 = generated。
- `video_token_grid_mask [1,1,T,H_pad/2,W_pad/2]`：2x2 patch amax + ceil(m*256)/256（ComfyUI model.py mask_row_values 對應）。
- `video_patch_row_mask [T*ceil(H/2)*ceil(W/2)]`。
- audio 對應：`audio_denoise_mask [1,1,2,Ta]`、grid mask、row mask。

XPU 端：`compute_h3_mask_row_values()` 與 `build_h3_keyframe_reinject_state()` 可在 host 端（mask 稀疏、尺寸小）或輕量 SYCL kernel（2x2 amax + row reduce，≤98,304 work-item）。`reinject_h3_keyframe_latents_step()` 每步執行：
```
io_video_x[update_mask==0] = video_clean_latent * sigma_schedule + noise * (1-sigma)   // anchor
io_video_x[update_mask==1] = keep model output                                         // generate
```
（match ComfyUI samplers.py:650 + scale_latent_inpaint；audio 同理，lock_audio 時 audio 只作 t_a=1.0 條件，不 denoise。）

XPU SYCL 輕量 kernel：`launch_h3_reinject_step_xpu(io_video_x, video_clean_latent, video_denoise_mask, sigma_v, shift_v, S, ...)`，per-element replace，bf16/f32，≤98,304 work-item（batched）。

### 2.3 ref_image_size="max"

複用 `H3RefImageSizeMode::Max` + `compute_h3_ref_image_size(img_w,img_h,target_w,target_h,Max)` → scaled 2048 短邊（不 upscale）。XPU 介面只需要把 scaled ref latent 的位置寫進 packed layout；VAE encode 端複用你們現有 video VAE encoder XPU port（item 17）。

### 2.4 多參考圖 / 多條參考影片 / 音訊變體

`resolve_h3_multimodal_refs()` 接 `span<const H3RefImageSpec> / H3RefVideoSpec / H3RefAudioSpec` → `H3ResolvedRefBlock`（image / audio / video / video-audio）+ `H3RefPresentationItem`（ordinal、tag、scaled size、qwen timestamps）。XPU 端：每個 ref block 對應 packed layout 裡的一段 cond segment（kind 依據 block kind），latent 上傳 device；多條參考影片當多個 ref video block；音訊變體當 ref audio block（[1,32,2,Ta]）。

### 2.5 PackedLayout / conditioning / sampler 改動

Python 側（你們的 ComfyUI / 獨立 pipeline）：
- 暴露 `MiniMaxH3AddGuide` 節點：frame_idx / image / video / audio → 建 `H3GuideSpec` 陣列，呼叫 C++ `resolve_h3_keyframes_and_guides`（透過 pybind/ctypes 或你們既有 C++-Python bridge）。
- 暴露 ref 輸入（ref_image_size="max"、多圖/多影/多音）→ `resolve_h3_multimodal_refs` → packed layout。
- Sampler：每步 denoise 前呼叫 `reinject_h3_keyframe_latents_step`（mask + replace）；lock_audio 時 audio 搭 t_a=1.0 條件進 DiT，不參與 denoise。
-  CFG：cond/uncond 分支分別建 packed layout（neg_layout 可為 null），`combine_h3_cfg_velocity_av` 合併 v_pred。

C++/SYCL 介面（你們可整合到現有 pipeline）：
```cpp
// build packed layout from resolved keyframes + refs (host C++)
bool build_xpu_multimodal_packed_layout(...);
// build keyframe reinject state incl. masks (host C++, mask small)
bool build_xpu_keyframe_reinject_state(...);
// per-step reinject: SYCL kernel, device pointers only
sycl::event launch_h3_reinject_step_xpu(queue&, float* io_video_x, size_t video_numel,
    const float* video_clean, const float* video_denoise_mask,
    float sigma_v, float shift_v, ...);
```

---

## 3. 與現有 pipeline 的整合點

| 現有組件 | 整合方式 | 不改動處 |
|---|---|---|
| Qwen3-VL TE + DiT encode (item 23) | 複用，輸入為 packed layout 的 token/cond | DiT block 不變 |
| video VAE encoder XPU (item 17) | ref image/video encode 複用 | VAE kernel 不變 |
| DiT / sampler (item 26 attention) | 複用；reinject 在 sampler 每步插入 | attention kernel 不變 |
| cond_in.safetensors (H3CondIO) | 複用 load/save；AddGuide/refs 補充到 packed layout | safetensors 格式不變 |

Packed layout 的 `img_update` / `audio_update`（0=cond/ref，1=target）決定 DiT 裡哪些行是 conditioning（cross-attention 條件）哪些是 target（denoise 對象）—— 這是 AddGuide / inpaint 的關鍵，與 xuan 現有 `H3MultimodalPackedLayout` 完全對齊。

---

## 4. 記憶體與效能

- Mask 張量很小：video_denoise_mask [1,1,T,H,W] f32，S=37,740 (1344×768 124f) 下 latent grid 約 T×(H/32)×(W/32) ≈ 31×24×48 ≈ 35k，f32 ~140 KB；row mask 更小。記憶體可忽略。
- Reinject 每步 O(S) per-element replace，SYCL batched ≤98,304 work-item/launch，可與 DiT step 流水線（不同 stream）。
- 多參考 latent 上傳：每條參考影片 [1,24,vt,h,w] f32，一次 pinned staging copy；不與 DiT 權重共享 buffer（避免 overcommit），用你們現有 VMM pool 的條帶區。
- 不額外複製 DiT 權重；ref/guide latent 與 target latent 在 packed layout 裡以 segment 方式共享同一 activation buffer（view，不 copy）。

---

## 5. 相容性

- 與 T2VA/FL2VA/Ref2VA 共存：guides/ref 為空時，packed layout 退化為現有行為（text + target video + optional audio），`reinject` 為 no-op（mask 全 1）。
- ref_image_size：Match 與 Max 兩種，皆由 `compute_h3_ref_image_size` 決定 scaled size；不 upscale。
- 多參考時 ordinal 1-based per modality（<Picture 1>, <Video 2>...），與 ComfyUI tag 對齊；prompt tag 驗證複用 `validate_h3_multimodal_prompt_tags`。
- 權重/quant：與 INT8 ConvRot DiT 無關（conditioning 僅用 f32/bf16 latent），不碰 quant 路徑。

---

## 6. 風險與限制

- 此環境無 DPC++/B70：C++ host 邏輯（resolve/pack/reinject state）是標準 C++20，可編譯測試；SYCL reinject kernel 未在此編譯。
- Python bridge（pybind/ctypes）由你們既有 ComfyUI 環境決定；本設計只定義 C++ 介面簽名，不假設特定 bridge。
- 多條參考影片的 17k+5 裁剪與 qwen 2fps timestamp 對齊，由 `resolve_h3_multimodal_refs` 與 `compute_h3_ref_t_span` 處理；XPU 端只消費裁剪後 latent。
- lock_audio 時音訊不 denoise，只作條件；sampler 端需正確傳 `has_audio_cond=false` 避免多算。

---

## 7. 交付

1. `DESIGN.md`（本文）
2. `include/xpu_addguide.hpp`：C++ 公開介面（AddGuide / refs / packed layout / reinject state）
3. `src/xpu_addguide_layout.cpp`：C++ 原型（packed layout builder、mask row values、reinject step host 邏輯；可編譯，無 GPU）
4. `python/xpu_addguide_pipeline.py`：Python sampler/pipeline stub（ComfyUI 節點對齊、呼叫 C++ 介面）
5. `BUILD.md`：編譯模板（g++ host + icpx -fsycl for SYCL kernel）
6. `BENCHMARK.md`：測試計畫（packed layout 對齊、mask replace 正確性、AddGuide 多幀/音訊、多參考、ref_image_size=max）

---

## 8. 驗收標準

- Packed layout 與 ComfyUI gold 的 segment kind / img_update / audio_update 位元組一致（text/cond/ref/audio/video 段位對齊）。
- Reinject 步：mask==0 的行等於 clean latent（anchor），mask==1 的行等於 model output；audio lock 時音訊不變。
- AddGuide：frame_idx 負數、多幀、audio guide 均解析為正確 resolved frame index 與 timeline offset。
- ref_image_size="max"：ref 短邊裁到 2048（不 upscale）；多張參考圖/影片 ordinal 對應正確。
- 效能：reinject 每步 overhead ≪ DiT step（mask 小，O(S) replace）。
