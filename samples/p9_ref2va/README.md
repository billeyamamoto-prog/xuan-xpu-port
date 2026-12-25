# samples/p9_ref2va — xuan-XPU 第九階段 Ref2VA（多參考圖／影／音 conditioning）

39 frames · 512×768 · 24 fps · AAC 32 kHz stereo（1.625 s / 0.21 MB wav）
seed 1 · 4-step euler / simple（shift 12）· ckpt `minimax_h3_ref2va_pruned_int8_convrot`
prompt：`A city street at night with neon signs, <Picture 1> style, accompanied by <Audio 1> soundtrack from <Video 1> and the tone of <Audio 2>.`

參考（全部是我們自己 p7/p8 的產物，非 owner 私人媒體）：
- ref image：`samples/p7_res8/preview_000.png`（512×768 → latent `[1,24,1,48,32]`）
- ref video：`samples/p8_fl2va/xuan_xpu_p8_fl2va.mp4`（39f 512×768 → latent `[1,24,12,48,32]`；Qwen 2 fps → 4 frames）+ soundtrack `samples/p8_fl2va/xuan_xpu_p8_fl2va.wav`（audio latent rt 65）
- ref audio：`samples/p7_res8/xuan_xpu_p7_res8.wav`（audio latent rt 65）

| 檔案 | 內容 |
|---|---|
| `xuan_xpu_p9_ref2va.mp4` | 4-step euler / simple 的 Ref2VA 輸出（39f 512×768 + AAC 32k stereo，0.58 MB） |
| `xuan_xpu_p9_ref2va.wav` | audio VAE decode 的 wav |
| `preview_000/019/038.png` | 解碼 frame 0 / 19 / 38 |
| `timings.json` | 分項時間（DiT load / text refiner / ref embed / forward / final / sampler / video+audio VAE decode / total） |
| `final_latents.pt`, `frames_uint8.npy` | 最終 latents 與解碼 frames（我們） |
| `gold_ref/` | ComfyUI gold（官方 SamplerCustomAdvanced 路徑，同一 prompt/refs/seed/sigmas/ckpt）的 decode：`preview_*.png`、`frames_uint8.npy`、`final_latents.pt`、`audio_out.npy`、`traj.json` |
| `refs/` | `p9_ref.py` 輸出：`ref_blocks.pt`（video/audio VAE latents）、`ref_items.json`、`ref_meta.json`、`image_0_resized.npy`、`video_0_qwen.npy`（2 fps frames） |
| `te_refs/` | `p9_te.py` 輸出：`cond.bf16`（[1231,5120]）、`text_tags.i32`（tag0=1158, tag1=73）、`cond_meta.json` |
| `parity.json` | 全部對照數字（layout / cond rows / step0 velocity / final latents / frames / audio / trajectory / isolated per-layer / sensitivity / timings） |

重點數字（詳見 `XPU_PORT_PHASE9.md` §3）：
- layout：S=11221、segments `text 1231 | ref_img 384 | ref_audio 130 | ref_img 4608 | ref_audio 130 | audio 130 | video 4608`，與 ComfyUI `PackedLayout(refs=…)` **全等**（position_ids max diff 0.0；img/audio pos/update 全 True）。
- step0 velocity（σ=1）：video relL2 **6.94e-2**（cos 0.9981）、audio model_output 9.45e-2（raw audio rows 4.35e-2，cos 0.99909）。
- euler4 最終 latent：video relL2 **0.240**（cos 0.9714）、audio **0.0542**（cos 0.9985）；rms video 1.0279 vs 1.0233、audio 0.3978 vs 0.3976。
- 解碼 frames：全片 relL2 0.384、mean abs diff 12/255；frame stats 接近（`|dx|` 5.12 vs 5.12、temporal std 12.44 vs 13.32（0..255 尺度）、frame mean 38.3→39.9 vs 40.0→42.9）；解碼 audio relL2 0.0933（corr 0.9957）。
- 誤差來源：語意／layout／mod segments／cond rows／final layer 都對齊；問題是 **這個 conditioning 對 bf16 輸入級 rounding 極度敏感**（實測：輸入 relL2 0.05% 的擾動 → velocity 3.8%），50 層 chain 的 isolated per-layer 誤差 1e-3–2.9e-2（同 phase 7 等級）。

重現：見 `XPU_PORT_PHASE9.md` §4.3。
授權：原創 Apache-2.0（xuan-xpu-port）；owner venv / ComfyUI / 模型只讀使用，未修改。
