# samples/p8_fl2va — xuan-XPU 第八階段 FL2VA（首幀/首尾幀 conditioning）

39 frames · 512×768 · 24 fps · AAC 32 kHz stereo（1.625 s / 0.21 MB wav）
seed 1 · prompt：`A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills.`

| 檔案 | 內容 |
|---|---|
| `xuan_xpu_p8_fl2va.mp4` | 4-step euler / simple（shift 12）FL2VA（first+last keyframe）— both 我們與 ComfyUI gold 的輸出（見 parity.json） |
| `xuan_xpu_p8_fl2va.wav` | audio VAE decode 的 wav |
| `preview_000/019/038.png` | 解碼 frame 0 / 19 / 38 |
| `timings.json` | 分項時間（DiT load / text refiner / keyframe embed / forward / final / sampler / video+audio VAE decode / total） |
| `final_latents.pt`, `frames_uint8.npy` | 最終 latents 與解碼 frames |
| `res8/` | 8-step res_multistep FL2VA 樣本（同樣式） |
| `gold_ref/` | ComfyUI gold（官方 SamplerCustomAdvanced 路徑，同一 prompt/keyframes/seed/sigmas/checkpoint）的 decode preview + frames + final_latents |
| `keyframes/kf_first.pt`, `kf_last.pt` | p8_kf.py 輸出：video VAE(fp16) encode 的 keyframe latent `[1,24,1,48,32]` + resized 圖 |
| `keyframes/first_rgb.npy`, `last_rgb.npy` | resize 後（stretch / center-crop）的 uint8 圖（給 TE tokenizer） |
| `parity.json` | 全部對照數字（layout / cond rows / step0 velocity / final latents / frames / trajectory / T2VA cross-check） |

Keyframes：`samples/p7_res8/preview_000.png`（first，plain stretch）與 `samples/p7_res8/preview_038.png`（last，center crop）— 是我們自己 phase-7 的產物，非 owner 圖片。
重現：見 `XPU_PORT_PHASE8.md` §6。
授權：原創 Apache-2.0（xuan-xpu-port）；owner venv / ComfyUI / 模型只讀使用，未修改。
