# XPU 第八階段：xuan → Intel XPU 的 FL2VA（首幀／首尾幀 keyframe conditioning）支援

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_667c8ed5022a`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`…`XPU_PORT_PHASE7.md`、`docs/PORTING_XPU.md`。
所有數字皆同一張 B70（Arc Pro B70 32GB）實測；owner venv / ComfyUI / 系統套件皆**唯讀**，未修改；**沒有** poweroff/reboot、沒有停 owner 容器。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 把 FL2VA（`MiniMaxH3ImageToVideo` 的 first/last frame，即 keyframe＝`cond` rows）接進 xuan-XPU：`xpu/phase8/p8_kf.py`（image→resize→video VAE encode）、`p8_te.py`（Qwen3-VL + keyframe images → vision tokens + tags）、`p8_run.py`（`p6_run.py` + FL2VA：cond rows／noise augmentation／`VISUAL_COND_TIMESTEP=0.999`／unique-t 表 M=3）、`p8_gold_fl2va.py`（ComfyUI 官方路徑 gold）。`p6_layout.py`／`p6_dit.cpp` **不用改**（檢查後已支援 keyframe／cond rows；見 §1.4）。 |
| **FL2VA 語意（確認）** | keyframe latent = video VAE encode 的 `[1,24,1,H/16,W/16]`，以 `cond` rows 放喺 text 之後（cos 位置 `text_len + FRAME_RESCALE·resolved_frame_index`）；**需** `0.999·patchify(latent)+0.001·randn(Generator(seed))` 的 cond noise augmentation；cond rows 用 `max(t_v,0.999)` 嘅 modulation row（tag 0=video）；**要** Qwen3-VL vision tokens（`<Picture k>: ` + vision block，tag 0）；**冇** denoise mask（base FL2VA：keyframe 純 conditioning rows，target rows 正常 denoise）；audio 冇 keyframe cond rows（FL2VA 只有 first/last frame 圖）。noise augmentation 嘅 RNG 每個 keyframe 都由 `manual_seed(seed)` 重新開始。**用 fl2va checkpoint**（`minimax_h3_fl2va_pruned_int8_convrot.safetensors`）。 |
| **正確性（vs ComfyUI 官方 gold，同 prompt/keyframes/seed/sigmas/checkpoint）** | **step0（sigma=1）velocity**：video **relL2 8.05e-3（cos 0.99996）**；audio model_output relL2 4.44e-2（cos 0.9990；→ raw final-layer audio rows **1.53e-2**，4× 放大來自 `1+(audio_scale-1)σ_a`）。（first-frame-only：video 2.0e-2、audio 6.3e-2）。4-step euler 最終 latent：video **relL2 8.1e-3（cos 0.999974）**、audio 2.81e-2（cos 0.9996）；8-step res_multistep：video 9.6e-3、audio 4.9e-2。 |
| **解碼 frames（euler4）** | 我們 vs gold：全片 relL2 **1.20%**、frame0 0.60%、frame19 1.13%、frame38 0.57%、mean abs diff 0.43–1.00/255；`|dx|` 0.0052 vs 0.0052、`|dy|` 0.0082 vs 0.0081、temporal std 3.06 vs 3.05；frame0 vs keyframe relL2 0.0381（gold 0.0381）、frame38 vs keyframe 0.0281（gold 0.0284）→ keyframe 條件生效。 |
| **layout / cond rows parity** | 與 ComfyUI `PackedLayout(text=814,12,48,32,65,keyframes=…)`：seq_len **6320**、segments `text 814 | cond 384 | cond 384 | audio 130 | video 4608`、`position_ids` max abs diff **0.0**、img_pos/img_update/audio_pos/audio_update 全等；cond rows（augmented）與 gold `_cond_video_rows` max abs diff **0.0**。 |
| **產物** | `samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4`（39f 512×768 24 fps + AAC 32k stereo 0.34 MB）＋wav＋preview＋timings＋final_latents＋frames；`samples/p8_fl2va/res8/`（8-step res_multistep）；`samples/p8_fl2va/gold_ref/`（gold 的 decode）；`samples/p8_fl2va/keyframes/`；`samples/p8_fl2va/parity.json`（全部數字）。keyframe 來自我們自己的 `samples/p7_res8/preview_000.png`（first）／`preview_038.png`（last）。 |
| **速度（B70，不含 TE）** | 4-step euler FL2VA 全程 **38.2 s**（DiT load 14.1 s、text refiner 0.53 s、keyframe embed 0.003 s、sampler 7.2 s＝4×(forward 1.71 s＋final 10.5 ms＋embed 22 ms)、video VAE decode 9.7 s、audio VAE decode 1.6 s）；8-step res_multistep **40.1 s**。TE（Qwen3-VL + 2 張圖）：load 24.9 s＋encode 6.26 s＝39.4 s；keyframe VAE encode：每張 0.7 s load＋2.0 s encode（第一次）≈2.7 s。**冷啟動單次全流程 ≈ 83 s**。forward S=6320 係 **1.71 s**（比 T2VA S=4768 的 1.23 s 多 39%；S +32%）。 |
| **重要發現（phase 6/7 遺留）** | **p6_run.py 的 audio carry 約定同官方 ComfyUI flow 唔同**：p6/p7 用 `x_a = noise_a × audio_scale(=4)`；官方 `SamplerCustomAdvanced` 係 `x_a = noise_a`（sigma=1，audio_scale=4.0 喺 payload；model forward 自己乘 `σ_a/σ_v`）→ 官方 gold 嘅 `x[1]` rms=1.0003，而 p7 sample 嘅 audio latent rms 1.968 vs 官方 gold 0.338（relL2 **5.54**）；video 亦差 relL2 0.142。`p8_run.py --audio-carry official`（預設）修正後：T2VA euler4 最終 latent video relL2 **0.071**、audio **0.029**（step0 velocity video 1.09e-2／audio 3.29e-2）；`--audio-carry legacy` 可完全重現 p7 sample（video 1.4e-2、audio 1.6e-2，只係 build 差）。**FL2VA 用 official**。 |
| **未做／下一步** | Ref2VA（ref_img/ref_audio/ref blocks，item 11）、長序列 chunked/Spark（item 12）、`MiniMaxH3AddGuide`（任意 frame_idx、多幀 guide clip、audio guide）、denoise mask／inpaint 變體（`DifferentialDiffusion` 等：masked rows 用自己的 timestep → 要 per-row t）、video VAE encode 移植（今階段用 owner ComfyUI VAE）、`P5_ATTN=f16` 設預設。 |

**一句話**：FL2VA 的 keyframe conditioning 已接通並與 ComfyUI 官方 gold 對齊（step0 video velocity relL2 8e-3、最終 video latent relL2 0.8%、解碼 frames 差 ~1.2%、frame 統計幾乎相同）；速度 38–40 s/片（不含 TE）；遲啲順手發現 phase 6/7 的 audio carry 約定同官方 flow 差一個 `audio_scale` 因子，已在 `p8_run.py`（預設 official）修正。

---

## 1. 背景：FL2VA 到底包含什麼（讀 xuan + ComfyUI 語意，再查證）

### 1.1 來源（只讀）
- xuan：`src/models/h3/h3_full_modes.hpp`（`H3GuideSpec`、`H3ResolvedKeyframe`、`H3KeyframeReinjectState`、`reinject_h3_keyframe_latents_step`、`build_h3_multimodal_packed_layout`）、`h3_full_modes_plan.cpp`（`resolve_h3_keyframes_and_guides`、`append_vseg(…, Cond, …)`、`VISUAL_COND_TIMESTEP`、`calc_sched`）、`h3_mode_runtime.cpp`（`KeyframeReinjectEngine`）、`h3_full_parity_runner.cpp`（FL2VA 用 `minimax_h3_fl2va_int8_convrot` / `_pruned`：`diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`）、`qwen_bpe_tokenizer.cpp`（`preprocess_qwen3vl_image`／`build_minimax_token_tags`：vision span±1 → tag 0）、`README.md`（FL2VA first/last frame + keyframe guides）。
- ComfyUI vendor（`~/h3-intel/vendor/ComfyUI`，只讀語意，原創重寫）：`comfy/ldm/minimax/model.py`（`PackedLayout`、`MiniMaxH3Model._cond_video_rows`、`_cond_audio_rows`、`_embed_and_pack`、`forward`/`_forward`、`VISUAL_COND_TIMESTEP`、`AUDIO_COND_TIMESTEP`、`mask_row_values`）、`comfy_extras/nodes_minimax_h3.py`（`MiniMaxH3ImageToVideo`、`MiniMaxH3AddGuide`、`_resize`、`_empty_av_latent`、`temporal_shape`）、`comfy/text_encoders/minimax.py`（`MiniMaxH3Tokenizer.tokenize_with_weights(…, images=…)`、`token_tags_from_embeds_info`）、`comfy/model_base.py`（`MiniMaxH3.extra_conds`／`_cond_latents`／`scale_latent_inpaint`／`process_latent_in/out`）、`comfy/samplers.py`（`CFGGuider.sample/inner_sample/outer_sample`、`KSAMPLER.sample`）、`comfy/k_diffusion/sampling.py`（`sample_euler`／`sample_res_multistep`）、`comfy/model_sampling.py`（`ModelSamplingAV`、`CONST.noise_scaling`）、`comfy/ldm/minimax/vae.py`（`MiniMaxH3VideoVAE.encode`）、`comfy/sd.py`（`VAE.encode`、`MiniMaxH3` branch）、`tools mini test` `tests-unit/comfy_test/test_minimax_h3_model.py`。
- 兩個 checkpoint 都係 932 tensors／20.97 GB、同結構（md5 不同）；FL2VA 用 **`minimax_h3_fl2va_pruned_int8_convrot.safetensors`**（藍圖 `Image to Video (MiniMax H3)` 的 UNETLoader；xuan 同樣用 fl2va 變體）。

### 1.2 結論：FL2VA 的 conditioning 包含什麼（first/last frame，藍圖的 base FL2VA）
1. **TE（Qwen3-VL 32B）**：prompt + images。`MiniMaxH3ImageToVideo` 把 first frame（`_resize(…, "disabled")` = plain stretch）與 last frame（`_resize(…, "center")` = aspect-preserving cover crop）放入 `clip.tokenize(prompt, images=[…])` → `<Picture 1>: ` + vision block + `<Picture 2>: ` + vision block + prompt。Vision block 的 tokens（含 flank `<|vision_start|>`/`<|vision_end|>`）tag **0**（video modality），text tag **1**（`token_tags_from_embeds_info`：vision span±1 → 0）。TE 輸出是層 50 的 hidden state（無 final norm）＋ `minimax_token_tags`。**要**（不是只用文字）。
2. **keyframe latent**：`vae.encode(image)`（video VAE，`[1,H,W,3]∈[0,1]` → `process_input` `2x−1` → `MiniMaxH3VideoVAE.encode` 正規化 → `[1,24,1,H/16,W/16]` normalized latent）；first 與 last 都是 vt=1。
3. **PackedLayout**：keyframe 以 `cond` rows 放喺 text 之後（順序 = keyframes list：first、last）；位置 grid 用 target 空間 grid；t 原點 = `text_len + FRAME_RESCALE·resolved_frame_index`（first: 0 → t=814；last: `frame_count−1`=38 → t=814+63.333）；`img_update=False`、`audio_update=False`。**audio_latent 只在 AddGuide/ref 才有**（base FL2VA 冇 cond_audio rows）。
4. **cond rows 的內容**：`_cond_video_rows`：`r = patchify_video(z.float())`；`r = aug·r + (1−aug)·noise`（`aug = VISUAL_COND_TIMESTEP = 0.999`）；`noise = torch.randn(r.shape, generator=torch.Generator('cpu').manual_seed(seed))`，**每個 keyframe 都由 seed 重新開始同一個 RNG stream**（所以兩個 keyframe 若形狀相同 → 同一 noise）。之後同 target video rows 一樣行 `video_patch_proj`。
5. **timestep／modulation**：`seg_t = {text: t_v, video: t_v, audio: t_a, cond: max(t_v, 0.999), ref_img: max(t_v,0.999), cond_audio: max(t_a, 1.0), ref_audio: max(t_a,1.0)}`（`t_v = 1−σ_v`；`t_a = 1−time_shift_sigma(σ_v,12,3)`）；`unique_t = sorted({t_v,t_a} ∪ {seg_t[k] for k in layout.segments})`；`mod_row = t_row·3 + tag`（tag：text 1、video 0、audio 2、cond 0、cond_audio 2…）。所以 σ_v≥0.001 時 cond rows 一律用 t=0.999 的 modulation row（tag 0），M（unique t 數）由 2 變 **3**（t_v, t_a, 0.999；σ_v=1 時 t_v=t_a=0 → 2 個值，要 pad）。
6. **target rows**：x 的 video rows = noise（σ=1）→ patchify → video_patch_proj；audio rows = noise（官方 sampler 變數 = noise_a，見 §1.3）→ `audio_patch_proj`；**冇 denoise mask**（base FL2VA：keyframe 只係 cond rows；唔會 reinject 入 sampler 的 x）。Final layer 只出 target video rows `[va,vb)` 與 target audio rows `[aa,ab)`（cond rows 唔喺 output list）。
7. **sampler**：`SamplerCustomAdvanced`：`BasicGuider`（cfg=1）＋`RandomNoise(seed)`＋`KSamplerSelect(euler/res_multistep)`＋`BasicScheduler(simple, steps)`；sigmas（simple, shift 12, 4 steps）`[1.0, 0.97297, 0.92308, 0.8, 0.0]`。Sampler 的 x（packed）= `[noise_v, noise_a]`（sigma=1）；`MiniMaxH3Model.forward` 自己 `x[1]←x[1]·σ_a/σ_v`，輸出 `out[1] = (1−scale)(x%5B1%5D·σ_a/σ_v) + (1+(scale−1)σ_a)·raw_a`（scale=audio_scale=12/3=4）；最後 `process_latent_out` 把 audio ÷4。**注意**：`process_latent_in`（audio ×4）只在 `latent_image` 非零（img2img）時套用；空 latent（T2VA/FL2VA）係 zeros → 唔套用。
8. **xuan 對應**：`resolve_h3_keyframes_and_guides`（`frame_idx=0`→first，`-1`→last=`frame_count−1`；`video_latent_t=1`）、`build_h3_multimodal_packed_layout`（`Cond`/`CondAudio` segments）、`calc_sched`（`t_vcond = max(t_v, VISUAL_COND_TIMESTEP)`，`unique_t` 加 `t_vcond`）、`reinject_h3_keyframe_latents_step`（係 AddGuide/denoise-mask 變體的 reinject；base FL2VA 唔需要）。xuan 的 FL2VA 亦然用 fl2va checkpoint、keyframe 做 cond rows + vision tokens。

### 1.3 驗證：官方 gold 的 x／audio_scale（B70 實測）
用 ComfyUI 官方 path（`Guider_Basic`/`guider.sample`，見 `p8_gold_fl2va.py`）在 `MiniMaxH3Model.forward` 前打印：
`FWD 0 timestep 1000.0 audio_scale 4.0 x[0] 1.0010 x[1] 1.0003`；`payload keys ['audio_scale','cond_audio_latents','cond_video_latents','layout','seed','text_token_tags']`。
→ 官方 sampler 變數 x 的 audio slice 在 σ=1 是 **rms 1.0003（noise_a，唔係 ×4）**。所以 p6_run 的 `x_a = noise_a*audio_scale` 係 legacy 約定（見 §5）；`p8_run.py` 預設 `--audio-carry official`。

### 1.4 `p6_layout.py` / `p6_dit.cpp` 檢查（結果：唔使改）
- `p6_layout.PackedLayout(…, keyframes=…)` 已實作 `cond`/`cond_audio`：與 gold `PackedLayout(814,12,48,32,65,keyframes=[kf0,kf38])` 比：seq_len 6320、segments 相同、`position_ids` max abs diff **0.0**、img_pos/img_update/audio_pos/audio_update `torch.equal` 全 True（重新用實際 814-token 的 keyframe 對過；見 `samples/p8_fl2va/parity.json`）。`build_t_rows` 已把 `cond` 放 `max(t_v,0.999)`、`cond_audio` `max(t_a,1.0)`、tag 0/2。
- `p6_dit.cpp` 的 `p6_upload` 用 `seg` triples（a,b,mod_row）→ `expand_mod_rows` 展開 mod_row；target rows 由 Python 的 explicit 索引列（`p6_forward(vid_rows, aud_rows)`）決定 → cond rows 只會出現在 50 層的 x/mod_row，唔會入 final layer 的 row list。`p6_embed_batch(kind=0)` 係 `video_patch_proj` → 直接用於 cond rows。**完全唔改 C++**。
- p8_run 內 `mod_segments_for` 重寫成 only-used-kinds 的 unique_t（gold：`{t_v,t_a} ∪ {seg_t[k] for layout.segments}`）＋ M_FIXED = max over steps（T2VA 2；FL2VA 3）＋ short list pad 重複最後值；`t_row` 取 dict 最後出現的 index（值相同 → adaln table 值相同）。

---

## 2. 本階段實作（新增檔案，原創 Apache-2.0）

| 檔案 | 說明 |
|---|---|
| `xpu/phase8/p8_kf.py` | keyframe prep：PNG→`[1,H,W,3]` f32（PIL）；`comfy.utils.common_upscale(lanczos, crop=disabled|center)` 同節點 `_resize` 一樣；owner `comfy.sd.VAE`（fp16 video VAE，xpu）`encode` → latent `[1,24,1,48,32]`；存 `*.npy`(uint8 RGB)＋`*.pt`（latent+resized）。 |
| `xpu/phase8/p8_te.py` | TE stage（p6_te.py + images）：owner CLIP（Qwen3-VL 32B int8）`clip.tokenize(prompt, images=[…])`（MiniMax tokenizer → `<Picture k>: `+vision block）；`encode_from_tokens_scheduled` → `cond.bf16` `[L,5120]`、`text_tags.i32`（vision+flank tag 0、text tag 1）、`cond_meta.json`。 |
| `xpu/phase8/p8_run.py` | `p6_run.py` 的 FL2VA 擴充（copy + 修改，T2VA path 不變）：`--first-frame-pt/--last-frame-pt`（p8_kf.py .pt）；`PackedLayout(keyframes=…)`；cond rows embed（`0.999·patchify(latent)+0.001·randn(Generator(seed))` → `lib.embed(0)`）；`mod_segments_for`（cond→`max(t_v,0.999)` tag 0）；M_FIXED（max unique_t over steps，3 for FL2VA）；`--ckpt` 預設 fl2va（FL2VA）／ref2va（T2VA）；`--audio-carry official|legacy`（預設 official）；`--name`；`P8_DUMP_STEP0`（step0 velocity parity dump）；`P8_DEBUG`；VAE decode/mp4/wav 與 p6_run 相同（int8 video VAE、fp32 audio VAE、PyAV）。 |
| `xpu/phase8/p8_gold_fl2va.py` | **gold**：重建節點的 conditioning（p8_te.py 的 cond＋tags；keyframes = `{"resolved_frame_index", "latent": p8_kf latent}`），`comfy.sd.load_diffusion_model(fl2va ckpt, dtype=bf16)`，官方 `Guider_Basic`＋`Noise_RandomNoise(seed)`＋`sampler_object(sampler)`＋`calculate_sigmas(model_sampling,'simple',steps)` → `guider.sample(...)`（＝`SamplerCustomAdvanced` 的 path）；存 first-step x/denoised、traj、final latents、decode previews（同我們的 VAE：int8 video、fp32 audio）。係唯一係用官方 flow 全面跑落去（唔用 `apply_model` 手砌 sampler loop）的對照。 |
| `xpu/phase6/p6_layout.py`、`p6_dit.cpp` | **未改**（檢查後已支援；見 §1.4）。 |
| `xpu/phase6/p6_run.py`、`p6_te.py` | **未改**（保留相位 6/7 重現；legacy audio carry 的說明見 §5）。 |
| `samples/p8_fl2va/*` | 產物（見 §4）；`parity.json` 有全部數字。 |

**用到嘅 owner/ComfyUI 元件（唯讀）**：`comfy.sd.CLIP`/`MiniMaxH3Tokenizer`/Qwen3-VL TE；`comfy.sd.VAE` + `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.encode/decode`（fp16 phrase 用於 encode；int8 convrot 用於 decode）；`comfy_kitchen.int8_linear`（gold 的 int8 ConvRot linear）；`comfy.sd.load_diffusion_model`/`ModelPatcher`/`Guider_Basic`/`KSAMPLER`/`k_diffusion` sampler；`comfy.utils.common_upscale`。冇裝新套件、冇改 venv。

---

## 3. 正確性（B70 實測，vs ComfyUI 官方 gold）

### 3.1 Parity（prompt="A quiet cinematic landscape …"、first=`samples/p7_res8/preview_000.png`（stretch）、last=`preview_038.png`（center crop）、seed 1、39f 512×768、fl2va ckpt）

| 檢查 | 我們 | gold | 差 |
|---|---|---|---|
| PackedLayout（S=6320） | segs `text 814 | cond 384 | cond 384 | audio 130 | video 4608` | 同 | pos max abs 0.0；pos/update arrays 全等 |
| cond rows（augmented patchify） | — | — | max abs **0.0** |
| step0 velocity（σ=1）video | relL2 **8.05e-3**（cos 0.99996）| rms 1.558 | — |
| step0 velocity（σ=1）audio（model_output）| relL2 4.44e-2（cos 0.9990）| — | raw audio rows relL2 **1.53e-2**（cos 0.99988）；相差 4× = `1+(scale−1)σ_a` |
| euler4 final latent video | relL2 **8.14e-3**（cos 0.999974）| rms 1.21352 | 我們 1.21426 |
| euler4 final latent audio | relL2 2.81e-2（cos 0.999605）| rms 0.35963 | 我們 0.35979 |
| res8 final latent video | relL2 9.60e-3（cos 0.999959）| 1.22055 | 我們 1.22088 |
| res8 final latent audio | relL2 4.91e-2（cos 0.998895）| 0.47021 | 我們 0.47641 |
| first-frame-only euler4 | video 2.80e-2 / audio 6.34e-2（step0 video 2.00e-2／audio 6.34e-2）| — | 冇 last：text 422、S=5928 |

### 3.2 euler4 trajectory（x rms）

| step | ours x_v（after step） | gold callback x_v | ours x_a | gold callback x_a |
|---|---|---|---|---|
| init | 1.0010 | 1.0010 | 1.0003 | 1.0003 |
| 0 | 0.9750 | 0.97495 | 0.9733 | 0.9734 |
| 1 | 0.9299 | 0.9298 | 0.9305 | 0.9309 |
| 2 | 0.8394 | 0.8393 | 0.8646 | 0.8654 |
| final | 1.21426 | 1.21352 | 1.4392 (sampler; /4=0.3598) | 1.4385 (sampler; 0.3596) |

（gold `k_diffusion` callback 喺 update 前呼叫，所以 gold callback[i+1] ↔ ours after[i]。）res8 trajectory 同樣逐 step 對上（x_v：0.9896/0.9749/0.9559/0.9299/0.8932/0.8402/0.7831 vs gold 0.9895/0.9749/0.9558/0.9299/0.8931/0.8401/0.7832；final 1.22088 vs 1.22055）。
first-only trajectory：ours 0.9747/0.9291/0.8356 vs gold 0.9747/0.929/0.8356（final 1.16207 vs 1.16306）。

### 3.3 解碼 frames（euler4：int8 video VAE + fp32 audio VAE 同一個；兩邊都係同一個 VAE）

| | ours | gold |
|---|---|---|
| `|dx|` / `|dy|` | 0.0052 / 0.0082 | 0.0052 / 0.0081 |
| temporal std (per-pixel over time mean) | 3.06 | 3.05 |
| 全片 frames relL2（ours vs gold） | **1.20%** | — |
| per-frame relL2（0/1/19/37/38）| 0.60% / 1.49% / 1.13% / 0.60% / 0.57% | — |
| mean abs diff（0/1/19/37/38）/255 | 0.43 / 1.00 / 0.80 / 0.44 / 0.42 | — |
| frame0 vs kf_first relL2 | 0.0381 | 0.0381 |
| frame38 vs kf_last relL2 | 0.0281 | 0.0284 |
| frame mean（0→38）| 120.91 → 123.18 | 120.90 → 123.09 |

→ keyframe 條件有效（第一/最後 frame 幾乎等於 keyframe，與 gold 一樣）＋時間變化（std 3.06）同 gold 相同；整片同 gold 幾乎逐 pixel 一樣。

### 3.4 T2VA cross-check（p8_run official audio carry；ref2va ckpt, te_39f_30tok, seed 1, euler4）

| | 我們（p8_run official） | gold（官方 flow） |
|---|---|---|
| step0 velocity video | relL2 1.09e-2（cos 0.99993）| — |
| step0 velocity audio | relL2 3.29e-2（cos 0.9995）| — |
| euler4 final latent video | relL2 7.13e-2 | — |
| euler4 final latent audio | relL2 2.91e-2 | — |

（對照：legacy carry 的 p7 sample vs 同一官方 gold：video 0.142、audio **5.54**。）

---

## 4. 產物與速度

### 4.1 產物（`samples/p8_fl2va/`）
- `xuan_xpu_p8_fl2va.mp4`（4-step euler；39f 512×768 24 fps；h264 + AAC 32k stereo；0.34 MB；1.625 s）＋`xuan_xpu_p8_fl2va.wav`＋`preview_000/019/038.png`＋`timings.json`＋`final_latents.pt`＋`frames_uint8.npy`
- `res8/`：`xuan_xpu_p8_fl2va_res8.mp4`（8-step res_multistep，0.35 MB）＋wav＋previews＋timings＋latents＋frames
- `gold_ref/`：gold euler4 的 decode（`preview_*.png`、`frames_uint8.npy`、`final_latents.pt`）
- `keyframes/kf_first.pt`、`kf_last.pt`（latent+resized）、`first_rgb.npy`、`last_rgb.npy`（給 TE 的 uint8 圖）
- `parity.json`（所有對照數字）、`README.md`

### 4.2 速度（B70；4-step euler / 8-step res8；不含 TE）

| 階段 | euler4 | res8 |
|---|---|---|
| keyframe VAE encode（每張；fp16 VAE） | 0.7 s load + 2.0 s encode（每張；同一 process 第二次會快，~0.7 s） | — |
| TE（Qwen3-VL 32B + 2 張圖） | ckpt 0.3 s；CLIP init on xpu 24.9 s；encode 6.26 s → **39.4 s** | — |
| DiT load（50 blocks+top+cond） | 14.1 s（res8 run 9.0 s；變異 = 磁碟 cache/系統負載） | 9.0 s |
| text_refiner（condition_proj + token_refiner, 814 rows） | 0.53 s | 0.52 s |
| keyframe embed（768 cond rows, patch proj） | 0.003 s | 0.003 s |
| per-step embed（text+audio+video patch proj） | 22 ms | 22 ms |
| forward（50 層，S=6320，f16 attention） | **1.71 s**（第一個 1.86 s 含 warm-up） | 1.72 s |
| final layer | 10.5 ms | 10.6 ms |
| sampler 總計 | 7.2 s（4 steps） | 14.3 s（8 steps） |
| video VAE decode（39f 512×768，int8） | 9.7 s | 9.7 s |
| audio VAE decode | 1.6 s | 1.7 s |
| **總計（DiT+decode，不含 TE/kf）** | **38.2 s** | **40.1 s** |
| 冷啟動單次全流程（incl. TE + 2×kf） | ≈ **83 s** | — |

（S 由 4768 → 6320（+32%）令 forward 1.23 → 1.71 s（+39%）；FL2VA 多咗 TE 6.3 s（兩張圖的 vision tower）同 keyframe VAE encode。）

### 4.3 重現指令（B70，`/tmp/xuan-xpu-p8`）

```bash
# 0) build（同 phase 6/7；p6_dit.cpp 未改）
mkdir -p /tmp/xuan-xpu-p8/{src,build}
cd /tmp/xuan-xpu-p8/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase6/p6_build.py /tmp/xuan-xpu-p8
cp xpu/src/attn_p7_bridge.cpp /tmp/xuan-xpu-p8/src/   # p6_build.py 沒 copy（p5_dit_run.cpp include 它）
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
  -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
  -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -ldl
# 1) keyframes（from our own p7 samples; first = plain stretch, last = center crop）
P=~/h3-intel/.venv-xpu/bin/python; cd /tmp/xuan-xpu-p8/work/xpu/phase8
$P p8_kf.py --image ../../preview_000.png --crop disabled --width 512 --height 768 \
   --out-npy kf/first_rgb.npy --out-pt kf/kf_first.pt
$P p8_kf.py --image ../../preview_038.png --crop center  --width 512 --height 768 \
   --out-npy kf/last_rgb.npy  --out-pt kf/kf_last.pt
# 2) TE with images（<Picture 1>: / <Picture 2>: + vision blocks）
$P p8_te.py --out te_fl2va --prompt "A quiet cinematic landscape ..." \
   --image kf/first_rgb.npy --image kf/last_rgb.npy
# 3) FL2VA run（euler4；res8: --steps 8 --sampler res_multistep）
P5_ATTN=f16 $P p8_run.py --te-dir te_fl2va --out-dir out_fl2va --frames 39 --width 512 --height 768 \
   --steps 4 --sampler euler --seed 1 --dit-lib /tmp/xuan-xpu-p8/build/libp6dit.so \
   --first-frame-pt kf/kf_first.pt --last-frame-pt kf/kf_last.pt --name xuan_xpu_p8_fl2va
# first-frame only: 只加 --first-frame-pt 同 p8_te 只 --image first_rgb.npy
# 4) gold（官方 ComfyUI path；另一個 process。--no-decode 可省 12 s）
$P p8_gold_fl2va.py --out-dir gold_euler4 --te-dir te_fl2va \
   --first-frame-pt kf/kf_first.pt --last-frame-pt kf/kf_last.pt \
   --frames 39 --width 512 --height 768 --steps 4 --sampler euler --seed 1
```

## 5. 限制與已知問題

1. **audio carry 約定（phase 6/7 遺留 bug）**：`p6_run.py` 用 `x_a = noise_a × audio_scale`（legacy）。官方 `SamplerCustomAdvanced`：x_a（sampler 變數）= `noise_a` at σ=1；model forward 自己 `x[1]·σ_a/σ_v` 同 `out[1]=(1−scale)(x[1]·σ_a/σ_v)+(1+(scale−1)σ_a)·raw_a`；最後 `process_latent_out` ÷audio_scale。實測官方 gold `x[1]` rms 1.0003 at σ=1（payload audio_scale=4.0）。legacy p7 sample 的 audio latent rms 1.968 vs 官方 gold 0.338（relL2 5.54）；video 亦差 relL2 0.142（legacy）→ official 後 T2VA video 0.071、audio 0.029；**p8_run.py 預設 `--audio-carry official`**；`--audio-carry legacy` 重現 p7 sample（video 1.4e-2/audio 1.6e-2，只係 build 差）。**`samples/p7_*/final_latents.pt`、`samples/p6_*` 的 audio 係 legacy 約定**（phase 7 的「與 gold 一致」係對住 legacy-replica，唔係官方 flow）。未改 p6_run.py（保留重現）；如果要一致，可將 p6_run 的預設改成 official 或註明。
2. **base FL2VA only**：first/last frame（`MiniMaxH3ImageToVideo`，vt=1）＋冇 denoise mask。**未做**：`MiniMaxH3AddGuide`（任意 frame_idx、多幀 guide clip 17k+5 → vt>1、`cond_audio` audio guide）、`MiniMaxH3ReferenceToVideo`（ref blocks，ref_img/ref_audio/video_audio）＝ Ref2VA（item 11）；denoise mask/inpaint 變體（`DifferentialDiffusion` 等：masked rows own timestep `1−m·σ` → per-row mod row；`scale_latent_inpaint` mask＋寫回）也未做（p8_run 冇 mask path）。
3. **TE 用 owner venv（Qwen3-VL 32B int8，xpu）**；vision tower 係 ComfyUI 的 `qwen3vl`（只讀）；TE 6.3 s 係兩張圖的 vision + prompt；keyframe 用 **fp16 VAE encode**（0.7/2.0 s；int8 convrot VAE encode 3.96 s 較慢，而且 int8 vs fp16 latent 差 relL2 6.3e-3）；**VAE encode 未 port 去 XPU 自寫 kernel**（本階段用 owner）。
4. **p6/p7 的 T2VA final latent 誤差**：official carry 後 T2VA euler4 final latent video relL2 7.1%（step0 velocity 1.1e-2、cos 0.99993）— 1% 級 velocity 誤差經 4 步 chaotic 累積；FL2VA 反而只 0.8%（cond rows 令 trajectory 穩定）。若要把 T2VA 也降到 <1% → 需 per-layer 誤差更低（見 phase 7 §5）。
5. **`P5_ATTN` 預設仍 omni（bf16 sidecar）**：要 `P5_ATTN=f16` 才有上面數字（同 phase 7）。本階段全部 run 都用 `P5_ATTN=f16`。
6. **M_FIXED padding**：FL2VA σ_v=1 時 unique_t 得 2 個值（t_v=t_a=0）→ 要 pad 去 M=3（重複 0.999）；`t_row` 用最後出現 index，adaln 值一樣（已驗：trajectory/velocity 對上 gold）。如果未來 t_v 或 t_a > 0.999（σ_v<0.001）→ cond 跟 t_v（gold 語意，本階段 4/8-step 唔會遇到；M_FIXED 用同一個 formula 計）。
7. **未處理 `--frames` 非 17k+5**：`L.temporal_shape` snap 到 17k+5（同 p6）。
8. **frame0≈keyframe（relL2 3.8%）唔係 pixel-identical**：base FL2VA 係 cond rows 而唔係 mask/inpaint；gold 一樣（0.0381）；第一/最後 frame 同 keyframe 幾乎一樣係正常。
9. **B70**：GPU 全程開機、無 reset/oops；全程一次只一個 GPU job；owner 容器（open-webui/artex/juice-shop/postgres/docker-socket-proxy）healthy；沒 poweroff/reboot；/tmp/xuan-xpu-p8 事後清理（見 §7）。一個 process 一個 `p6_open` handle（無再犯 phase 7 的兩個 handle）。

---

## 6. 檔案清單（本階段新增/修改）

| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/phase8/p8_kf.py`、`xpu/phase8/p8_te.py`、`xpu/phase8/p8_run.py`、`xpu/phase8/p8_gold_fl2va.py` |
| 新增 | `samples/p8_fl2va/`：`xuan_xpu_p8_fl2va.mp4/.wav`、`preview_*.png`、`timings.json`、`final_latents.pt`、`frames_uint8.npy`、`res8/*`、`gold_ref/*`、`keyframes/*`、`parity.json`、`README.md` |
| 新增 | `XPU_PORT_PHASE8.md`（本文件） |
| 修改 | 無（`p6_layout.py`/`p6_dit.cpp`/`p6_run.py`/`p6_te.py` 未改；owner venv/ComfyUI/模型/系統 未改；冇 git commit） |
| B70 /tmp（事後清） | `/tmp/xuan-xpu-p8/{src,build,work,kf,te_fl2va,te_39f_30tok,gold_euler4,gold_res8,gold_t2va,gold_first_only,out_fl2va_*}` |

**授權標示**：
- `xpu/phase8/p8_kf.py`、`p8_te.py`、`p8_run.py`、`p8_gold_fl2va.py`：**原創 Apache-2.0**（xuan-xpu-port workers，2026-12-22）；p8_run 係 p6_run 的衍生（同為 Apache-2.0 原創）；語意參考 ComfyUI（`comfy/ldm/minimax/model.py` 等）但**冇 copy 其 code**（PackedLayout 用 p6_layout 原創版；gold 係 import ComfyUI 模組直接跑，唔抄）。
- owner venv / ComfyUI vendor / 模型 / system 套件：**只讀**（import 執行，未改檔、無安裝）。
- samples keyframes 來自我們自己 phase-7 的 `samples/p7_res8/preview_*.png`（非 owner 圖片）。

---

## 7. 清理

- 本階段全部 GPU job 已結束（無殘留 process）；B70 `/tmp/xuan-xpu-p8` 同 `/tmp/p8*` 已清（見最後的清理步驟）。owner 容器未動。

---

## 8. 下一步（建議）

1. **Ref2VA**（item 11）：ref blocks（image/video/video_audio/audio）用 `p6_layout.PackedLayout(refs=…)`（已實作；要同 gold 對 `ref_img`/`ref_audio` 位置）；要 video VAE encode 影像（已有 `p8_kf.py` 的做法）、audio VAE encode（`MiniMaxH3AudioVAE`，owner venv）、ref image 用 1024/2048 short edge 規則、prompt `<Picture i>/<Video k>/<Audio j>` tokenizer（`minimax_ref_items`）；以及 ref 的 `cond_audio` rows。`p8_run.py` 的 `SEG_TAG`/`mod_segments_for` 已備 `ref_img`/`ref_audio`。
2. **長序列（item 12）**：S 大（例如 124f 1344×768 → S≈?) f16 attention sidecar 的 memory／chunking；`p6_reset` 的 ActWs 隨 S 線性，要 chunked attention/MLP；cross-window 的 keyframe（對 gold `_window_payload`）。
3. **AddGuide / denoise mask 變體**：`MiniMaxH3AddGuide`（frame_idx 任意、多幀 guide clip、audio guide）＋ `DifferentialDiffusion`-style mask（`mask_row_values` → per-row t、`scale_latent_inpaint`、mask×σ 的 output scaling）；xuan 的 `reinject_h3_keyframe_latents_step` 對應呢個 reinject 語意）→ 要 per-row mod rows（`rows_to_mod_index`）同 mask（M 會變大）。
4. **`P5_ATTN=f16` 設預設**（速度一樣，精度好 10×；phase 7 建議）；`p6_run.py` 的 audio carry 改 official 或加註（§5.1）。
5. **video VAE encode 移植**（xuan 已證有 encode 15.73 s T39 / 44 ms audio）→ 可省 owner VAE；現時 fp16 encode 0.7–2 s 唔貴，優先度低。
6. **xuan 的 FL2VA 專用 `h3_fl2va` variant marker**：xuan `probe_h3_dit_entries` 對 `fl2v` 檔名偵測 FL2VA；ComfyUI 用同一 `MiniMaxH3` 類（無特別分支）→ 我們都係用同一類 + fl2va ckpt（藍圖），一致。
