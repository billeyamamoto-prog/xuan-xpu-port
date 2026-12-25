# XPU 第九階段：xuan → Intel XPU 的 Ref2VA（多參考圖／影／音 conditioning）支援

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_306563a88d99`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`…`XPU_PORT_PHASE8.md`、`docs/PORTING_XPU.md`。
所有數字皆同一張 B70（Arc Pro B70 32GB）實測；owner venv / ComfyUI / 系統套件皆**唯讀**，未修改；**沒有** poweroff/reboot、沒有停 owner 容器。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 把 Ref2VA（`MiniMaxH3ReferenceToVideo`：參考圖／參考影片／參考音訊，即 `ref_img`／`ref_audio` rows）接進 xuan-XPU：新增 `xpu/phase9/p9_ref.py`（參考媒體 → resize + video VAE/audio VAE encode + Qwen 2 fps frames）、`p9_te.py`（Qwen3-VL + `minimax_ref_items` 表現 `<Picture i>: ` / `<Audio j>: ` / `<Video k>: ` `<T.T seconds>` 2-frame vision block）、`p9_run.py`（`p8_run.py` + refs：`PackedLayout(refs=…)`、ref rows embed、`ref_img`/`ref_audio` segments）、`p9_gold_ref2va.py`（ComfyUI 官方 `SamplerCustomAdvanced` 路徑 gold）。`p6_layout.py` 的 refs 已存在，與 ComfyUI `PackedLayout(refs=…)` **全等**（唔使改）；`p6_dit.cpp` 亦**唔使改**。 |
| **Ref2VA 語意（確認，讀 ComfyUI vendor `nodes_minimax_h3.py` / `ldm/minimax/model.py` / `model_base.py` / `text_encoders/minimax.py` 只讀）** | ref blocks（image / video / video_audio / audio）pack 喺 text 之後、target 之前；`ref_img` rows（image + video 的 video VAE latent patchify rows）係 video modality tag 0，t = `max(t_v, VISUAL_COND_TIMESTEP=0.999)`；`ref_audio` rows（audio + video soundtrack 的 audio VAE latent）係 audio modality tag 2，t = `max(t_a, AUDIO_COND_TIMESTEP=1.0)`；全部係 cond rows（`img_update`/`audio_update`=False）→ 同 target rows 一樣行 `video_patch_proj`／`audio_patch_proj`，但係先做 condition noise augmentation：video rows `0.999·patchify(z)+0.001·randn(Generator(seed))`（每個 condition 重開 seed stream），audio rows aug=1.0（`pack_audio(z)`，冇 noise；`seed+1` 只喺 aug<1 時用）。target rows 正常 denoise，final layer 只出 target video/audio rows。**要** Qwen3-VL vision tokens（`<Picture i>` 1 張圖一個 vision block；`<Video k>` 2 fps frames 每 2 幀一個 `<T.T seconds>`+vision block；audio 唔入 Qwen 只有 `<Audio j>:` label；vision tag 0、text tag 1）。`position_ids`／segment cursor：ref 佔一段時間線（image 1.0、audio rt、video max(rt, video span)），target 由 cursor 之後開始。**ref video 需要 video VAE encode**（`vae.encode(frames)`，clip_length 17 chunk + token_drop 3），**ref audio 需要 audio VAE encode**（`MiniMaxH3AudioVAE`，32k，`[1,32,2,T]`）。 |
| **layout / cond rows parity（vs ComfyUI `PackedLayout`）** | 同一 refs（image 384 rows；video_audio：ref_audio 130 + ref_img 4608 rows；audio 130 rows）＋target：S=**11221**、segments `text 1231 | ref_img 384 | ref_audio 130 | ref_img 4608 | ref_audio 130 | audio 130 | video 4608`；`position_ids` max abs diff **0.0**、`img_pos`/`img_update`/`audio_pos`/`audio_update` `torch.equal` 全 True；gold 的 `mod_segments` 與我們 `packed.pt` 逐項相等（ref_audio rows 的 mod row 我們用 padding 的 t_row=3 ≠ gold 的 2，但 `tvals[3]=tvals[2]=1.0` → adaln 表值一樣；step≥1 時兩邊都係 3）。gold 的 cond rows（cv/ca）== 我們的 recipe（`0.999·patchify+0.001·randn(seed)` / `pack_audio`）`torch.equal` True；packed x vs gold packed h relL2 **3.37e-3**（bf16 rounding margin：text 9.6e-3、ref/audio/video 1.9–3.1e-3）。 |
| **正確性（vs ComfyUI gold，同 prompt/refs/seed/sigmas/ckpt）** | **step0（σ=1）velocity：video relL2 6.94e-2（cos 0.9981）、audio model_output 9.45e-2（raw audio final-layer rows 4.35e-2，cos 0.99909）**。4-step euler 最終 latent：video relL2 **0.240**（cos 0.9714）、audio **0.0542**（cos 0.9985）；rms video 1.0279 vs 1.0233、audio 0.3978 vs 0.3976。解碼 frames：全片 relL2 **0.384**、mean abs diff 12/255、frame stats 接近（|dx| 5.12 vs 5.12/255、temporal std 12.44 vs 13.32、frame mean 38.3→39.9 vs 40.0→42.9）；解碼 audio relL2 0.0933（corr 0.9957）。**比 phase 8 FL2VA（8e-3）差很多** — 見下「誤差來源」。 |
| **誤差來源（已證實）** | 語意／layout／cond rows／packed x／final layer 都對齊 gold；`final layer` 用 gold 的 exact L49 hidden state 跑我們 kernel → video velocity relL2 **2.6e-3**（cos 0.999985）；我們的 50 層 chain 用 **gold 的 exact packed h** 做輸入 → velocity **4.4e-2**（同我們自己 x 的 6.9e-2 同級）。50 層 isolated per-layer（gold input，S=11221）：**1.0e-3 – 2.9e-2**（同 phase 7 的 S=4768 家族 0.9e-3–1.54e-2 同級）。**敏感度實測（我們自己 chain，輸入加 `eps·|x|mean` 隨機擾動再 bf16 round）**：輸入 relL2 0.05% → velocity 3.8%；0.17% → 3.7%；0.57% → 9.9%。→ 這個 conditioning（S=11221、ref rows norm 大 rms 3.3–3.45）對 bf16 輸入級 rounding **極度敏感**（chaotic amplification），我們 0.34% 的 bf16 輸入差 → 6.9% velocity；FL2VA（S=6320）敏感度低 hence 8e-3。唔係語意 bug。 |
| **速度（B70）** | TE（Qwen3-VL 32B + ref items：1 image + 4-frame video blocks）：checkpoint 0.1 s、CLIP init on xpu 24.5 s、encode **6.68 s** → 31.4 s；ref prep（video VAE fp16 encode image 5.1 s + video 7.4 s、audio VAE fp32 encode 0.03 s、VAE load 3.0 s）→ 13.8 s；DiT：load 9.0 s、text refiner 0.85 s、ref embed 0.028 s、forward（S=11221，f16 attention）**3.59–3.65 s**/step、final 11–14 ms、embed 22 ms、sampler 14.7 s、video VAE decode 7.66 s、audio VAE decode 1.64 s → **總計 37.9 s**（不含 TE/ref prep）；**冷啟動單次全流程 ≈ 83 s**（31.4+13.8+37.9）。 |
| **產物** | `samples/p9_ref2va/`：`xuan_xpu_p9_ref2va.mp4/.wav`（39f 512×768 euler4，0.58 MB）、`preview_000/019/038.png`、`timings.json`、`final_latents.pt`、`frames_uint8.npy`、`gold_ref/`（gold decode）、`refs/`（p9_ref 輸出：ref blocks latents + Qwen frames + items）、`te_refs/`（cond.bf16 [1231,5120]、text_tags）、`parity.json`（全部數字）、`README.md`。參考用我們自己 p7/p8 樣本：`samples/p7_res8/preview_000.png`（圖）、`samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4`（影）＋ `.wav`（聲）、`samples/p7_res8/xuan_xpu_p7_res8.wav`（獨立音）。 |
| **未做／下一步** | 精確度改善（要 per-layer 誤差更低或 exact bf16 refiner；見 §5）、res_multistep 8-step 變體（本階段只跑 euler4，時間關係）、`MiniMaxH3AddGuide`（任意 frame_idx / guide clip / audio guide）、denoise mask／inpaint、`ref_image_size="max"`（2048 short edge）變體、`<Picture i>` 多張圖（p9_ref/p9_te/p9_run 已支援任意數量 image/video/audio；本階段只跑了 1 圖+1 影+1 音+1 獨立音）、長序列 chunked/Spark（item 12）、`P5_ATTN=f16` 設預設。 |

**一句話**：Ref2VA 的 conditioning（ref blocks、ref_img/ref_audio rows、noise augmentation、Qwen vision presentation、`<Picture i>/<Video i>/<Audio j>` tokenizer、while refs pack between text and targets）已按 ComfyUI 語意接通，layout／cond rows／packed x 與 ComfyUI 全等；但這個 conditioning 對 bf16 輸入級 rounding 極度敏感（0.05% 輸入擾動 → 3.8% velocity），令 step0 velocity video relL2 6.9e-2、euler4 最終 latent video 0.24（FL2VA 係 8e-3 / 8e-3）— 語意對、精度只是 partial。

---

## 1. 背景：Ref2VA 到底包含什麼（讀 xuan + ComfyUI 語意，再查證）

### 1.1 來源（只讀）
- ComfyUI vendor（`~/h3-intel/vendor/ComfyUI`，只讀語意，原創重寫）：
  - `comfy_extras/nodes_minimax_h3.py`：`MiniMaxH3ReferenceToVideo`（ref_images/ref_videos/ref_video_audios/ref_audios 的 resize、encode、ref_items、ref_blocks、`ref_image_size` match/max、`adapt_canvas`、`_encode_ref_audio`、Qwen 2 fps `sample_idx = range(0, n, FPS//2)`、frame 裁到 17k+5）、`MiniMaxH3AddGuide`（未做）、`_empty_av_latent`/`temporal_shape`；
  - `comfy/ldm/minimax/model.py`：`PackedLayout(refs=…)`、`_ref_t_span`、`_cond_video_rows`/`_cond_audio_rows`（augmentation、`Generator("cpu").manual_seed(seed)` / `seed+1`）、`_embed_and_pack`（`img_update`/`audio_update`、`all_video_rows[~img_update]=cond_video_rows` …）、`_forward` 的 `seg_t`（`ref_img: max(t_v, vis_aug)`, `ref_audio: max(t_a, aud_aug)`）、`seg_tag`、`unique_t`、`mod_segments`、`FinalLayer`；
  - `comfy/model_base.py`：`MiniMaxH3.extra_conds`（`minimax_refs`→payload `refs`；`_cond_latents`：keyframes 先、refs 後，`cond_video_latents` / `cond_audio_latents`）、`MiniMaxH3Model.forward`（audio_scale carry）、`MiniMaxH3.process_latent_in/out`；
  - `comfy/text_encoders/minimax.py`：`MiniMaxH3Tokenizer.tokenize_with_weights(…, minimax_ref_items=…)`（`<Picture i>: ` + vision block；`<Audio j>: `；`<Video k>: ` + 每 2 幀 `<T.T seconds>` + vision block(2 frames)，`process_video_block`）、`token_tags_from_embeds_info`（vision span±1 → tag 0）；
  - `comfy/ldm/minimax/vae.py`（`MiniMaxH3VideoVAE.encode`：`encode_temporal` clip_length 17 + token_drop 3）、`comfy/ldm/minimax/audio_vae.py`（`MiniMaxH3AudioVAE.encode`：32k stereo、`[1,32,2,T]`、L pad 到 800、posterior mean）、`comfy/sd.py` `VAE.encode`、`comfy/audio.py` `resample`、`comfy/utils.py` `common_upscale`、`comfy/samplers.py`/`comfy/k_diffusion/sampling.py`/`comfy/model_sampling.py`（official flow，同 phase 8）。
  - `tests-unit/comfy_test/test_minimax_h3_model.py`（`conditioning="refs"` 的 embed/pack 測試：`ref_img`→video_embed，`ref_audio`→audio_embed）。
- xuan：`src/models/h3/h3_full_modes.hpp`（`H3RefImageSpec`/`H3RefVideoSpec`/`H3RefAudioSpec`、`H3ResolvedRefBlock`、`compute_h3_ref_image_size`（match: `sqrt(tw*th/(iw*ih))`；max: `2048/min(iw,ih)`）、`compute_h3_ref_video_size`、`resolve_h3_multimodal_refs`（presentation 次序：images → per video: [audio soundtrack] video → audios；`<Audio j>` 先於 `<Video k>`）、`build_h3_multimodal_packed_layout`（ref segments `RefImg`/`RefAudio`、`target_origin_t`、cursor 用 `compute_h3_ref_t_span`）、`validate_h3_multimodal_prompt_tags`）、`h3_full_modes_plan.cpp`、`h3_mode_runtime.hpp`（`T2VA_Ref2VA`）、`h3_cond_io.hpp`（segment kind code：ref_img→cond video、ref_audio→RefAudio）、README（Ref2VA = multi-image character/scene reference）。
- xuan 的 ref resolve 與 ComfyUI node 的差異（已確認）：xuan 對 ref video 用 `compute_h3_ref_video_size`（short edge 768 / max area 768*1344 + round32、never upscale）同 ComfyUI `adapt_canvas` 等價；ref image 用 match/max 兩模式；ref audio 的 `ref_audio_t` 由 actual audio latent T 決定（ComfyUI node）而不是 xuan 的 `ceil(cf*FRAME_RESCALE)` 估計 — 我們採用 ComfyUI node 語意（gold 用 node 的 ref_blocks）。

### 1.2 結論：Ref2VA 的 conditioning 包含什麼（ComfyUI `MiniMaxH3ReferenceToVideo` 語意）
1. **ref presentation（TE）**：`clip.tokenize(prompt, minimax_ref_items=ref_items)`；ref_items 次序：每張 ref image → `{"type":"image","data": resized[1,H,W,3]}`；ref video →（如有 soundtrack）先 `{"type":"audio"}`、再 `{"type":"video","data": frames[::12] (2 fps), "timestamps":[i/2]}`；standalone audio → `{"type":"audio"}`。tokenizer 加 `<Picture i>: `+vision、`<Audio j>: `（無 vision）、`<Video k>: `+`<T.T seconds>`+2-frame vision block（`minimax_video_block` → `process_video_block`：2 frames 佔 temporal_patch 2 → grid_t=1、vision token 數同單圖）、最後 prompt。vision tags（含 flank）tag 0，text tag 1。**audio 唔入 Qwen**。
2. **ref blocks（DiT payload）**：image → `{"kind":"image","latent_h":th/16,"latent_w":tw/16,"latent": vae.encode(resized[1,:,:])}`（vt=1）；video（如有 soundtrack）→ `{"kind":"video_audio", "latent_t":z.shape[2], "latent_h": ch/16, "latent_w": cw/16, "ref_audio_t": rt, "latent": z (video VAE encode frames[1,n]), "audio_latent": audio_z}`；standalone audio → `{"kind":"audio","ref_audio_t":rt,"audio_latent":z}`。`minimax_refs` → payload `refs`；`_cond_latents`：`cond_video_latents = [keyframes latent…] + [r["latent"] for r in refs if "latent" in r]`，`cond_audio_latents = [keyframes audio_latent…] + [r["audio_latent"] …]`。
3. **PackedLayout（refs）**：`[text | ref blocks… | (keyframes cond/cond_audio) | audio | video]`。cursor 由 `text_len` 起，先加 `sum(_ref_t_span(blk))`；ref block 本身的 rows 再用 cursor：image → `ref_img` rows（n=frame_rows(r_lat_h,r_lat_w)，`g[:,0]=cursor`，`g[:,1:]=r_frame` 用 target 空間 grid 係 **ref 自己的 `_frame_grid(latent_h,latent_w)`**），cursor += 1.0；audio → `ref_audio` rows（`_audio_grid(cursor, rt, *target_audio_w)`，w_low/high 係 **target** w grid endpoints），cursor += rt；video / video_audio → 先 `ref_audio` rows（`_audio_grid(cursor, rt, *r_w_grid endpoints of the ref video frame grid)`），再 `ref_img` rows（`_video_grid(vt, r_frame, cursor)`，`_video_t_grid(vt,cursor)` 用 `FRAME_RESCALE·FRAME_PER_TOKEN[k%5]` spans），cursor += `max(rt, sum(_video_t_spans(vt)))`。`img_update`/`audio_update` = False for all ref rows。之後 keyframes（`cond`/`cond_audio`，cond_t = cursor + FRAME_RESCALE·resolved_frame_index）、target `audio` then `video`（`*_update=True`）。
4. **ref rows 的 timestep/mod row**：`seg_t = {text: t_v, video: t_v, audio: t_a, cond: max(t_v,0.999), ref_img: max(t_v,0.999), cond_audio: max(t_a,1.0), ref_audio: max(t_a,1.0)}`；`unique_t = sorted({t_v,t_a} ∪ {seg_t[k] for segments})`；`mod_row = t_row*3 + tag`，tag：`ref_img` 0（video modality）、`ref_audio` 2（audio modality）；`text` rows 按 `text_tags` 分成 tag runs（vision 0、text 1）。→ step0（σ=1）：`t_v=t_a=0`、`unique_t = [0.0, 0.999, 1.0]`（gold M=3）；step≥1：`[t_v, t_a, 0.999, 1.0]`（M=4）。
5. **ref rows 的內容 / embedding**：`_cond_video_rows`：每個 cond video latent（keyframes 先、refs 後，ref order）→ `patchify_video(z.float())`；`aug = visual_cond_noise_aug (0.999)`；`noise = torch.randn(r.shape, generator=torch.Generator("cpu").manual_seed(seed))`（**每個 condition 重開**）；`r = aug*r + (1-aug)*noise`。`_cond_audio_rows`：`pack_audio(z.float())`（`[ch*T, 32]` 通道主序）；`aug = audio_cond_noise_aug (1.0)` → 冇 noise 但 `seed+1` 只喺 aug<1 時用。`_embed_and_pack`：`all_video_rows[~img_update] = cond_video_rows`、`all_video_rows[img_update] = patchify_video(video_x)`；`all_audio_rows[~audio_update] = cond_audio_rows`、`[audio_update] = pack_audio(audio_x)`；之後一個 `video_patch_proj(all_video_rows)`、`audio_patch_proj(all_audio_rows)` → `h[a:b]` 按 segments（`cond`/`ref_img`/`video` → video_embed；`ref_audio`/`audio` → audio_embed）→ bf16。**ref rows 係純 conditioning rows（唔入 final layer 的 row lists）**。
6. **target rows / sampler**：同 phase 8：x = noise（video）＋ noise（audio，official carry）；`MiniMaxH3Model.forward` 自己做 `x[1]·σ_a/σ_v` 同 `(1−scale)(x[1]·σ_a/σ_v) + (1+(scale−1)σ_a)·raw_a`，`process_latent_out` ÷ scale。sampler = `SamplerCustomAdvanced`（euler / res_multistep、simple scheduler、shift 12/3、seed）。
7. **xuan 對應**：`H3RefBlockKind`（Image/Audio/Video/VideoAudio）、`H3RefPresentationItem`（Picture/Video/Audio，`<Picture i>`/`<Video k>`/`<Audio j>`，video 2 fps timestamps）、`build_h3_multimodal_packed_layout` 對應 ref segments `RefImg`(→comfy `ref_img`)、`RefAudio`(→`ref_audio`)、`target_origin_t`、`compute_h3_ref_t_span`。xuan 亦用 `Cond`/`CondAudio` 做 keyframes。

---

## 2. 本階段實作（新增檔案，原創 Apache-2.0）

| 檔案 | 說明 |
|---|---|
| `xpu/phase9/p9_ref.py` | 參考媒體 prep（ComfyUI `MiniMaxH3ReferenceToVideo` 語意，原創）：`--image`\*、`--video`\*（配 `--video-audio`\* index 對應 soundtrack）、`--audio`\*；image：`ref_image_size` match（`min(1, sqrt(W·H/(w·h)))`）/ max（`min(1, 2048/min(w,h))`）、Tw/Th=round32、`common_upscale(lanczos, "disabled")`、`vae.encode(img)`（fp16 video VAE，owner）→ `{"kind":"image","latent_h","latent_w","latent"}`；video：`adapt_canvas`（768 short edge / 768·1344 cap / round32；唔放大）、`common_upscale(lanczos,"disabled")`、裁到 ≤ target frame_count 再 snap 到 17k+5、Qwen frames `frames[::12]`（2 fps）＋ timestamps `i/2`、`vae.encode(frames)`（clip_length 17 chunk + token_drop 3）→ `latent_t`；soundtrack：audio VAE encode（`waveform[:1].movedim(1,-1)` → [1,L,2]，owner fp32 audio VAE；非 32k 先 `comfy.audio.resample`）→ `ref_audio_t`；standalone audio 同樣；寫 `ref_blocks.pt`、`ref_items.json`、`ref_meta.json`、`image_*_resized.npy`、`video_*_qwen.npy`；`--video-vae`/`--audio-vae` 可換。 |
| `xpu/phase9/p9_te.py` | TE stage（p8_te.py + `minimax_ref_items`）：owner CLIP（Qwen3-VL 32B int8）`clip.tokenize(prompt, minimax_ref_items=ref_items)`（由 `ref_items.json` + `*_resized.npy`/`*_qwen.npy` 還原 items）→ `encode_from_tokens_scheduled` → `cond.bf16` [L,5120]、`text_tags.i32`（vision+flank tag 0、text tag 1）、`cond_meta.json`。 |
| `xpu/phase9/p9_run.py` | `p8_run.py` 的 Ref2VA 擴充（copy + 修改；T2VA/FL2VA path 不變）：`--refs-dir`（`ref_blocks.pt`）；`PackedLayout(…, refs=refs or None)`；ref rows embed（`ref_vid_emb = lib.embed(0, 0.999·patchify(ref latent)+0.001·randn(seed))`；`ref_aud_emb = lib.embed(1, pack_audio(audio_latent))`（aug=1.0））；`embed_packed` 填 `ref_img`/`ref_audio` segments；`mod_segments_for` 已含 `ref_img`→`max(t_v,0.999)` tag 0、`ref_audio`→`max(t_a,1.0)` tag 2（M_FIXED 由 unique_t over steps 計：ref2va 4）；`--ckpt` 預設 ref2va（refs/fl2va 皆否）／fl2va（FL2VA）；`P9_DUMP_STEP0`（step0 velocity parity dump）、`P9_DUMP_PACKED`（packed x dump）、`P8_DEBUG`；VAE decode/mp4/wav 同 p8。 |
| `xpu/phase9/p9_gold_ref2va.py` | **gold**（ComfyUI 官方路徑；vendor ComfyUI 唯讀 import）：重建 node conditioning（`positive = [[cond.float(), {"minimax_token_tags": tags, "minimax_refs": refs}]]`；`refs` = `p9_ref.py` 的 `ref_blocks.pt`），`comfy.sd.load_diffusion_model(ref2va ckpt, dtype=bf16)`、`Guider_Basic` + `Noise_RandomNoise(seed).generate_noise(empty AV latent)` + `sampler_object(euler)` + `calculate_sigmas(model_sampling,"simple",steps)` → `guider.sample(...)`；存 `first_step.pt`（x/out=denoised）、`traj.json`、`final_latents.pt`、decode `frames_uint8.npy`、`preview_*.png`、`audio_out.npy`。 |
| `xpu/phase6/p6_layout.py`、`p6_dit.cpp`、`p6_run.py`、`p6_te.py`、`xpu/phase8/*` | **未改**（`p6_layout.PackedLayout(refs=…)` 檢查後已支援；見 §1.2 / §3.2）。 |
| （B70 臨時 probe，未入工作樹） | `probe_real_layout.py`、`p9_parity_full.py`、`probe_layer0.py`/`probe_iso_many.py`、`probe_chaingold.py`/`probe_final_gold.py`、`probe_perturb.py`、`gold_hook_*.py`（gold 的 hidden state / mod segments 抓取）、`probe_tok.py`/`probe_ref_layout*.py`（CPU layout/tokenizer 對照） |

**用到嘅 owner/ComfyUI 元件（唯讀）**：`comfy.sd.VAE`（fp16 video VAE encode、int8 video VAE decode、fp32 audio VAE encode/decode）、`comfy.utils.common_upscale`、`comfy.audio.resample`、Qwen3-VL TE（`comfy.sd.CLIP` / `MiniMaxH3Tokenizer` / `llama_detect` / `comfy.text_encoders.minimax.te`）、`comfy.sd.load_diffusion_model`/`ModelPatcher`/`Guider_Basic`/`KSAMPLER`/`k_diffusion` sampler。冇裝新套件、冇改 venv。

---

## 3. 正確性（B70 實測，vs ComfyUI 官方 gold）

### 3.1 場景／設定
- prompt（p9_te.py）：`A city street at night with neon signs, <Picture 1> style, accompanied by <Audio 1> soundtrack from <Video 1> and the tone of <Audio 2>.` → TE cond L=**1231**（tag0=1158、tag1=73；1 個 384-token 圖 vision + 2 個 2-frame video vision block 768 tokens + flanks/text）。
- refs（全部我們自己 p7/p8 樣本）：ref image `samples/p7_res8/preview_000.png`（512×768 → `[1,24,1,48,32]`）；ref video `samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4`（39f 512×768 → `[1,24,12,48,32]`，Qwen 4 frames）+ soundtrack `samples/p8_fl2va/xuan_xpu_p8_fl2va.wav`（audio latent rt 65）；ref audio `samples/p7_res8/xuan_xpu_p7_res8.wav`（rt 65）。
- frame/target：39f（17k+5）· 512×768 · latent `[1,24,12,48,32]`、audio `[1,32,2,65]`；seed 1；euler / simple（shift 12/3）；sigmas `[1.0, 0.97297, 0.92308, 0.8, 0.0]`；ckpt `minimax_h3_ref2va_pruned_int8_convrot.safetensors`；`P5_ATTN=f16`。
- gold：`p9_gold_ref2va.py`（官方 `SamplerCustomAdvanced` → `Guider_Basic`/`guider.sample`，同一 TE cond、同一 ref_blocks、同一 seed）。

### 3.2 layout / cond rows parity

| 檢查 | 我們 | gold | 差 |
|---|---|---|---|
| PackedLayout（S=11221） | segs `text 1231 | ref_img 384 | ref_audio 130 | ref_img 4608 | ref_audio 130 | audio 130 | video 4608` | 同 | segments `==` True；`position_ids` max abs **0.0**；`img_pos`/`img_update`/`audio_pos`/`audio_update` 全 `torch.equal` True |
| ref t spans（cursor） | image 1.0；video_audio max(65, sum(span(vt=12))=49.333)=65；audio 65 → cursor(text 1231) 之後 target 起點 = 1362+… | 同 | — |
| mod_segments（step0 σ=1） | `[(0,6,1),(6,392,0),(392,409,1),(409,795,0),(795,801,1),(801,1187,0),(1187,1231,1),(1231,1615,3),(1615,1745,11),(1745,6353,3),(6353,6483,11),(6483,6613,2),(6613,11221,0)]` | 同，只有 ref_audio rows 的 mod row 係 **8**（t_row(1.0)=2）而我們係 11（t_row(1.0)=3，因為 unique_t padded 到 4 = [0.0,0.999,1.0,1.0]） | 值一樣（`tvals[3]=tvals[2]=1.0` → adaln 表列相同）；step≥1 時兩邊 unique_t = [t_v, t_a, 0.999, 1.0]、mod row 相等。 |
| cond rows（gold `_cond_video_rows`/`_cond_audio_rows`） | `0.999·patchify+0.001·randn(seed)` / `pack_audio` | cv `[4992,96]`、ca `[260,32]` | gold cv/ca 與 recipe `torch.equal` True；我們 ref_vid_emb/ref_aud_emb 的輸入 rows 同 recipe；`torch.equal`（rows）― 我們的 `lib.embed(0/1)` 行 bf16 patch proj → packed x |
| packed x vs gold packed h | `[11221,5376]` bf16 | `[11221,5376]`（bf16-exact f32） | 全體 relL2 **3.37e-3**；text 9.64e-3、ref_img(1) 1.89e-3、ref_audio(1) 2.48e-3、ref_img(2) 1.90e-3、ref_audio(2) 2.50e-3、audio 3.14e-3、video 3.11e-3（bf16 rounding margin：~48% elements 差 1 ulp） |

### 3.3 正確性（vs gold）

| 檢查 | 我們 | gold | 差 |
|---|---|---|---|
| step0 velocity（σ=1）video | rms 1.5287 | 1.4847（x−out） | relL2 **6.94e-2**（cos 0.99808） |
| step0 velocity（σ=1）audio model_output | rms 1.8429 | 1.8189 | relL2 9.45e-2（cos 0.99568）；raw audio final-layer rows relL2 **4.35e-2**（cos 0.99909） |
| euler4 final latent video | rms 1.02789 | 1.02330 | relL2 **0.2398**（cos 0.97140） |
| euler4 final latent audio | rms 0.39781 | 0.39760 | relL2 0.0542（cos 0.99853） |
| 解碼 frames（ours vs gold，int8 video VAE 同一個） | — | — | 全片 relL2 **0.3837**；per-frame 0.395/0.391/0.365/0.393/0.392（frame 0/1/19/37/38）；mean abs diff 12.1–12.9/255 |
| frame stats | |dx| 5.12、|dy| 4.46、interframe 4.46、temporal std 12.44、frame0 mean 38.30、frame38 mean 39.91 | |dx| 5.12、|dy| 4.63、interframe 4.67、temporal std 13.32、frame0 mean 40.05、frame38 mean 42.91 | 接近 |
| 解碼 audio | wav | gold `audio_out.npy` | relL2 0.0933（corr 0.99568）；rms 0.11210 vs 0.11356 |

### 3.4 euler4 trajectory（x rms）

| step | ours x_v after | gold callback x_v | ours x_a | gold callback x_a |
|---|---|---|---|---|
| init | 1.0010 | 1.0010 | 1.0003 | 1.0003 |
| 0 | 0.9746 | 0.97451 | 0.9860 | 0.98658 |
| 1 | 0.9274 | 0.92743 | 0.9653 | 0.96642 |
| 2 | 0.8272 | 0.82711 | 0.9341 | 0.93398 |
| final | 1.02789 | 1.02330 | 1.5912 (sampler; /4=0.39781) | 1.4385 (sampler; 0.3976) |

（gold `k_diffusion` callback 喺 update 前呼叫：gold_callback_steps[i+1] ↔ ours_after_steps[i]；gold callback[0] = init。）

### 3.5 誤差來源分析（B70 實測）

| 測試 | 結果 |
|---|---|
| **isolated per-layer（S=11221，`P5_ATTN=f16` = 正式 config）**：gold 的 input state（`gold_in_blk{L}`，bf16）→ 我們單層（`P6_LAYER_ONLY=L`）vs gold block output | L0 1.42e-2、L5 1.24e-3、L10 9.9e-4、L15 1.43e-3、L20 2.13e-3、L25 3.86e-3、L30 1.04e-2、L35 1.53e-2、L40 8.87e-3、L45 1.31e-2、L49 **2.92e-2** → 同 phase 7 的 S=4768 isolated 家族（0.9e-3–1.54e-2）同級（最尾層 2×）。dense_fast attention（無 P5_ATTN 時的 fallback）版本：L0 5.44e-3 … L49 2.90e-2（同一 family）。 |
| **final layer**：gold 的 exact L49 hidden state（`gold_after_blk49`，bf16）→ 我們 final layer vs gold model_output video | video relL2 **2.61e-3**（cos 0.999985）→ final layer 正確 |
| **50 層 chain 用 gold 的 exact packed h**（bf16-exact）→ velocity vs gold | video relL2 **4.43e-2**（cos 0.999215）（同我們自己 x 的 6.94e-2 同級）→ 剩餘誤差係 chain drift，唔係輸入 rounding 主導 |
| **敏感度**（`P5_ATTN=f16`）：我們自己 50 層 chain，輸入加 `eps·|x|mean` 隨機擾動（bf16 round） | 輸入 relL2 0.0005 → velocity video **3.81e-2** / audio 3.45e-2；0.0017 → 3.65e-2；0.0057 → 9.88e-2 → **極度敏感**（0.05% 輸入擾動 → 3.8% velocity）；dense_fast 版本 3.18e-2/4.06e-2/6.62e-2 同結論 |
| **FL2VA 對照**（同機同 build、phase-8 prompt L=814、first/last 相同） | step0 velocity video **8.05e-3**（cos 0.999957）、audio 4.44e-2 → 重現 phase 8 數字（p8 sample vs gold 8.14e-3）；L0 chain 1.85e-2、L49 6.96e-2、video rows L49 3.42e-2；input diff 5.43e-3（text 1.43e-2）→ 同級 input 差但在 FL2VA conditioning 下放大得少（最終 8e-3） |

→ 結論：semantics/layout/cond rows/embed/final layer 都正確；本場景（S=11221、ref rows 具大 norm（rms 3.29–3.45）、更多 cond rows）對 bf16 輸入級 rounding 的 chaotic amplification 比 FL2VA/T2VA 大 ~10×；phase 7 已記錄 chain 放大（outlier rows）係 model+int8 固有限制。要降至 FL2VA 級別需 per-layer 精度 <1e-3 或 exact-bf16 refiner/ref rows。

---

## 4. 產物與速度

### 4.1 產物（`samples/p9_ref2va/`）
- `xuan_xpu_p9_ref2va.mp4`（39f 512×768 24 fps + AAC 32k stereo；0.58 MB）＋`.wav`＋`preview_000/019/038.png`＋`timings.json`＋`final_latents.pt`＋`frames_uint8.npy`
- `gold_ref/`：gold 的 decode（`preview_*`、`frames_uint8.npy`、`final_latents.pt`、`audio_out.npy`、`traj.json`）
- `refs/`：`ref_blocks.pt`（image latent `[1,24,1,48,32]`、video_audio latent `[1,24,12,48,32]` + audio `[1,32,2,65]`、audio `[1,32,2,65]`）、`ref_items.json`、`ref_meta.json`、`image_0_resized.npy`、`video_0_qwen.npy`
- `te_refs/`：`cond.bf16`（[1231,5120]）、`text_tags.i32`、`cond_meta.json`
- `parity.json`（全部數字）、`README.md`

### 4.2 速度（B70；4-step euler；不含 TE/ref prep）

| 階段 | 時間 |
|---|---|
| TE（Qwen3-VL 32B + ref items） | checkpoint 0.1 s；CLIP init on xpu 24.5 s；encode **6.68 s** → **31.4 s** |
| ref prep（p9_ref.py） | VAE load 3.0 s；encode：image 5.1 s + video 7.4 s（video VAE fp16）+ audio 0.03 s；總 **13.8 s** |
| DiT load（50 blocks + top + cond） | 9.0 s |
| text_refiner（condition_proj + token_refiner, 1231 rows） | 0.85 s |
| ref embed（ref_img 4992 rows + ref_audio 260 rows, patch proj） | 0.028 s |
| per-step embed（text+audio+video patch proj） | 22 ms |
| forward（50 層，S=11221，f16 attention） | **3.59–3.65 s**（4 steps: 3654/3591/3599/3608 ms） |
| final layer | 11–14 ms |
| sampler 總計 | 14.7 s（4 steps） |
| video VAE decode（39f 512×768，int8） | 7.66 s（load 0.18 s） |
| audio VAE decode | 1.64 s（load 0.07 s） |
| **總計（DiT+decode，不含 TE/ref prep）** | **37.9 s** |
| 冷啟動單次全流程（incl. TE + ref prep） | ≈ **83 s** |

（S 由 FL2VA 6320 → 11221（1.78×）令 forward 1.71 → 3.6 s（2.1×）；`S % 16 != 0` 的 warning 只係 p8_run 的 omni sidecar 提示 — `P5_ATTN=f16` 行 p7 bridge（S 唔需要 16 倍數，K/V zero-pad 到 64 倍數）→ 用法不變。）

### 4.3 重現指令（B70，`/tmp/xuan-xpu-p9`）

```bash
# 0) build（同 phase 6/7/8；p6_dit.cpp 未改）
ssh b70 'mkdir -p /tmp/xuan-xpu-p9/{src,build,work}'
scp -r xpu samples b70:/tmp/xuan-xpu-p9/work/
ssh b70 'cd /tmp/xuan-xpu-p9/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase6/p6_build.py /tmp/xuan-xpu-p9 \
  && cp xpu/src/attn_p7_bridge.cpp /tmp/xuan-xpu-p9/src/ && cd /tmp/xuan-xpu-p9 && source /opt/intel/oneapi/setvars.sh \
  && icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
     -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
     -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -ldl'
# 1) ref prep（我們自己 p7/p8 樣本）
ssh b70 'cd /tmp/xuan-xpu-p9/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase9/p9_ref.py --out-dir refs \
  --width 512 --height 768 --frames 39 \
  --image refs_src/preview_000.png \
  --video refs_src/xuan_xpu_p8_fl2va.mp4 --video-audio refs_src/xuan_xpu_p8_fl2va.wav \
  --audio refs_src/xuan_xpu_p7_res8.wav'
# 2) TE with ref presentation
ssh b70 'cd /tmp/xuan-xpu-p9/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase9/p9_te.py --out te_refs \
  --prompt "A city street at night with neon signs, <Picture 1> style, accompanied by <Audio 1> soundtrack from <Video 1> and the tone of <Audio 2>." \
  --refs-dir refs'
# 3) Ref2VA run（euler4）
ssh b70 'cd /tmp/xuan-xpu-p9/work && P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase9/p9_run.py \
  --te-dir te_refs --refs-dir refs --out-dir out_ref2va --frames 39 --width 512 --height 768 \
  --steps 4 --sampler euler --seed 1 --dit-lib /tmp/xuan-xpu-p9/build/libp6dit.so --name xuan_xpu_p9_ref2va'
# 4) gold（官方 ComfyUI path；--no-decode 可省 12 s）
ssh b70 'cd /tmp/xuan-xpu-p9/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase9/p9_gold_ref2va.py \
  --out-dir gold_ref2va --te-dir te_refs --refs-dir refs --frames 39 --width 512 --height 768 \
  --steps 4 --sampler euler --seed 1'
```

（refs_src 的檔案來自工作樹 `samples/p7_res8/preview_000.png`、`samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4/.wav`、`samples/p7_res8/xuan_xpu_p7_res8.wav`。）
`P9_DUMP_STEP0=step0.pt` dump step0 velocity；`P9_DUMP_PACKED=packed.pt` dump packed x；`P6_DUMP_DIR=… P6_DUMP_LAYERS=0,49` dump layer hidden states；`P6_LAYER_ONLY=L` isolated layer。parity 的比較用 B70 的臨時腳本（`p9_parity_full.py` 等，未入工作樹；所有數字見 `samples/p9_ref2va/parity.json`）。

## 5. 限制與已知問題

1. **精度只係 partial（見 §3.5）**：step0 velocity video relL2 6.94e-2（vs FL2VA 8.05e-3）、euler4 final latent video 0.240（cos 0.9714）、解碼 frames relL2 0.384（mean abs diff 12/255）。語意／layout／cond rows／embed／final layer 全對齊（isolated per-layer 1e-3–2.9e-2、final layer 2.6e-3、chain-with-gold-input 4.4e-2、敏感度：0.05% 輸入 → 3.8% velocity）。→ 本 conditioning 的 chaotic amplification 大；要改善 → per-layer 精度（fp32/更多位）或 exact-bf16 text refiner / cond rows 取代 bf16 rounding；或者接受 partial。
2. **TE 用 owner venv**（Qwen3-VL 32B int8，xpu；vision tower 用 ComfyUI `qwen3vl`）；ref 的 video VAE encode 用 fp16 VAE（owner；int8 convrot encode 較慢）；audio VAE encode 用 fp32 audio VAE（owner）；**VAE encode 未 port 去 XPU 自寫 kernel**。
3. **p9_run 的 mod row padding**：step0（σ=1）our unique_t = [0.0,0.999,1.0,1.0]（M_FIXED=4），ref_audio rows 用 trow=3 → mod row 11（gold 用 trow=2 → 8）；值一樣（tvals[3]=tvals[2]=1.0）。已在 step0/4-step trajectory 上驗證無影響。
4. **ref video 的 frame 裁切**：p9_ref.py 用 ComfyUI node 的 `adapt_canvas`（768 short edge、768·1344 cap、round32、唔放大）；xuan 的 `compute_h3_ref_video_size` 等價；ref video 的 Qwen 2fps frames = `frames[::12]`（frames 係 snap 後 17k+5 的 frames）；video 少於 5 frames → ValueError；`n % 17 != 5` → 向下 snap。
5. **`ref_image_size="max"`（2048 short edge）同多張圖／多條 video／多條 audio 未在 B70 跑過**（p9_ref/p9_te/p9_run 管線支援任意數量；本階段只跑 1 圖 + 1 影（含聲）+ 1 獨立音）。
6. **res_multistep 8-step、AddGuide、denoise mask／inpaint、context window/chunked**：未做（item 11 的 AddGuide 與 item 12 的長序列 chunked/Spark 是下一步）。refs 與 keyframes 同時（`PackedLayout(keyframes=…, refs=…)`）的 gold/run 對照未跑（layout 已通用；p9_run 支援 `--first-frame-pt/--last-frame-pt` + `--refs-dir` 同時，但 `--ckpt` 需明確指定 fl2va/ref2va）。
7. **`P5_ATTN` 預設仍 omni（bf16 sidecar）**：要 `P5_ATTN=f16`；S=11221 唔係 16 倍數時 omni sidecar 會 fall back 到 dense_fast（慢）；f16 path 唔受影響（已驗 S=11221 可用）；本階段全部 run 都用 `P5_ATTN=f16`。
8. **B70**：GPU 全程開機、無 reset/oops；一次只一個 GPU job（本階段有一個 15 分鐘的 probe 係無 `P5_ATTN=f16` 的 dense_fast fallback 慢速跑，非 hang）；owner 容器（open-webui/artex/juice-shop/postgres/docker-socket-proxy）healthy；沒 poweroff/reboot；一個 process 一個 `p6_open` handle；/tmp/xuan-xpu-p9 事後清理（見 §7）。

---

## 6. 檔案清單（本階段新增/修改）

| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/phase9/p9_ref.py`、`xpu/phase9/p9_te.py`、`xpu/phase9/p9_run.py`、`xpu/phase9/p9_gold_ref2va.py` |
| 新增 | `samples/p9_ref2va/`：`xuan_xpu_p9_ref2va.mp4/.wav`、`preview_*.png`、`timings.json`、`final_latents.pt`、`frames_uint8.npy`、`gold_ref/*`、`refs/*`、`te_refs/*`、`parity.json`、`README.md` |
| 新增 | `XPU_PORT_PHASE9.md`（本文件） |
| 修改 | 無（`p6_layout.py`/`p6_dit.cpp`/`p6_run.py`/`p6_te.py`/`xpu/phase8/*` 未改；owner venv/ComfyUI/模型/系統 未改；冇 git commit） |
| B70 /tmp（事後清） | `/tmp/xuan-xpu-p9/{src,build,work,…}`；`/tmp/p9_*`（臨時 preview） |

**授權標示**：
- `xpu/phase9/p9_ref.py`、`p9_te.py`、`p9_run.py`、`p9_gold_ref2va.py`：**原創 Apache-2.0**（xuan-xpu-port workers，2026-12-22）；p9_run 係 p8_run 的衍生（同為 Apache-2.0 原創）；語意參考 ComfyUI（`nodes_minimax_h3.py`、`ldm/minimax/model.py`、`text_encoders/minimax.py` 等）但**冇 copy 其 code**（layout 用 p6_layout 原創版；gold 係 import ComfyUI 模組直接跑，唔抄）。
- owner venv / ComfyUI vendor / 模型 / system 套件：**只讀**（import 執行，未改檔、無安裝）。
- samples 的參考媒體全部來自我們自己 phase 7/8 的產物（`samples/p7_res8/preview_000.png`、`samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4/.wav`、`samples/p7_res8/xuan_xpu_p7_res8.wav`），非 owner 私人媒體。

---

## 7. 清理

- 本階段全部 GPU job 已結束（無殘留 process）；B70 `/tmp/xuan-xpu-p9` 已清；owner 容器未動。

---

## 8. 下一步（建議）

1. **精度**：對 ref2va 這個 conditioning，要更準 → 令 text_refiner（condition_proj / token_refiner）同 gold 的 bf16 完全一致（e.g. 用 torch bf16 matmul 同樣的 rounding/accum 次序、或 fp32 refiner），或者 per-layer 提升（見 phase 7 §5）；量測「gold 的 exact packed h → chain」的 4.4e-2 顯示仲有 chain drift。可測：用 gold 的 `gold_in_blk` 逐層替換輸入的 chain 誤差累積（isolated 1e-3–2.9e-2）。
2. **res_multistep 8-step Ref2VA**、多張圖／多條 video 的 Ref2VA 樣本、`ref_image_size="max"`；`<Video k>` 多過 1 條（`<Movie>`… timestamps 規則已支援）。
3. **`MiniMaxH3AddGuide`**（任意 frame_idx、多幀 guide clip 17k+5 → vt>1、`cond_audio` audio guide）、denoise mask／inpaint 變體（masked rows own timestep → per-row t、`rows_to_mod_index`、`scale_latent_inpaint`）。
4. **長序列（item 12）**：S 大（11221 已經 3.6 s/forward）→ chunked attention/MLP、context window（`_window_payload` 對 keyframes/refs 的 crop）。
5. `P5_ATTN=f16` 設預設；`p6_run.py` audio carry 改 official 或加註（§5.1 of phase 8）。
6. video VAE encode 移植（xuan 證 unsigned）：現時 fp16 VAE encode 5–7 s 係 owner 呼叫。
