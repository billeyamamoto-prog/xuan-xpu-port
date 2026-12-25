# samples/p11_1344x768_124f — xuan-XPU 第十一階段 1344×768 124f 端到端樣本（chunked long-seq DiT）

124 frames · 1344×768 · 24 fps · AAC 32 kHz stereo（5.175 s）· packed S=**37,740**（text 30 + audio 414 + video 37,296）
seed 4242 · prompt：`A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills.`
TE：Qwen3-VL 32B int8（owner venv，唯讀）→ cond `[30,5120]`，`text_tags` 全 tag 1（T2VA，無 keyframe）。
DiT：**libp10dit.so**（phase-10 chunked long-sequence，50 層，chunk 8192，`P10_VSCALE=2^-12`）— 一個 process 一個 handle；sampler 與 VAE decode 分兩個 process（見報告 §5）。

| 檔案 | 內容 |
|---|---|
| `euler4/xuan_xpu_p11_1344x768_124f_euler4.mp4` | 4-step euler / simple（shift 12）T2VA 樣本（5.32 MB；h264 1344×768 124f + AAC 32k stereo） |
| `euler4/xuan_xpu_p11_1344x768_124f_euler4.wav` | audio VAE decode 的 wav（5.175 s，peak 0.294，rms 0.077） |
| `euler4/preview_000/031/062/093/123.png` | 解碼 frame 0 / 31 / 62 / 93 / 123 |
| `euler4/timings_dit.json`, `euler4/timings_vae.json` | 分項時間：DiT load / text refiner / embed / upload / forward(blocks·attn·kv·mlp·final) / sampler；VAE load/decode、audio decode、mux、total |
| `euler4/final_latents.pt`, `euler4/frames_uint8.npy` | 最終 latents（video `[1,24,37,48,84]`、audio `[1,32,2,207]`）與解碼 frames `[124,768,1344,3]` uint8 |
| `res8/…` | 8-step **res_multistep** 變體（同名結構；5.56 MB mp4，wav 5.175 s） |
| `te/cond.bf16`, `te/cond_meta.json`, `te/text_tags.i32` | TE conditioning（Qwen3-VL，L=30） |
| `logs/` | 每次 run 的完整 log 與 xpu-smi monitor（`mon_*`，每 2 s 取樣） |
| `stats_summary.json` | frame/audio/latent 統計、timings、VRAM 峰值、repeatability 摘要（機器可讀） |
| `../../XPU_PORT_PHASE11.md` | 完整報告（設定、速度、品質、限制、下一步） |

**性能摘要**（B70，xpu-smi peak）：
- TE：checkpoint 0.3 s + CLIP init on xpu 25.0 s + encode 3.15 s ≈ **28.5 s**（冷啟動）
- DiT load 10.9 s；text refiner 0.71 s；sampler **105.6 s**（4 steps；forward 26.0–26.1 s/step × 4）；forward 拆解：attn 16.7–16.9 s、kv 3.5 s、mlp 3.4 s、final 82 ms；**VRAM peak 24,299 MiB**（chunk 8192）
- VAE stage（分 process）：video VAE decode **55.4 s**、audio decode 1.8 s、mux 2.1 s；**VRAM peak 6,296 MiB**
- 8-step res_multistep：sampler **211.6 s**（forward 26.0–26.1 s/step × 8），VRAM peak 24,491 MiB；VAE stage 同 euler4
- **全流程（TE→mp4，分 stage 冷啟動）= ~28.5 + 117.3 + 67.7 ≈ 213.5 s ≈ 3.6 分鐘**（不計 VAE stage 的 0.2 s load；TE 已在同機先跑）
- 對照：39f 512×768（S=4,838）p7 euler4 = 28.7 s 全程（DiT 14.7 s、VAE 9.5 s）；本 124f 1344×768 的 DiT 每步 26 s 是 p6 dense 1.2 s 的 ~22×、S 是 7.8×（chunked 多一次 KV pass + attn 平方級）

**注意（重要，見報告 §4）**：full-res 124f 用 **`P10_VSCALE=2^-12`**（0.000244140625）。默認 0.125 在真實 TE conditioning 下 layer 49 溢出（hidden absmax ~8.7e6、inf 78.6M）→ video latent NaN；2^-12 後全層有限、audio/video 正常。phase-10 的 synthetic 輸入（t=0.5、randn）在 S=38.7k 用 0.125 無事，但真實 conditioning 唔得。

品質/限制見 `XPU_PORT_PHASE11.md` §3–§7：frame stats 正常（euler4 mean 94.4、per-channel [120,97,66] 暖色 sunrise palette、|dx| 1.94、|dy| 5.05、interframe 3.00；res8 mean 91.1、std 60.0、inter 3.70）；audio 正常（非靜音、rms 0.077/0.122、band 100–2000 Hz）；2 次單步 repeat 位元一致；chunk 4096 vs 8192 位元一致；**未做 full-resolution ComfyUI gold**（時間/記憶體；沿用 phase-10 chunked≡dense bit-exact 的結論）。

授權：原創 Apache-2.0（xuan-xpu-port）；owner venv / ComfyUI / 模型只讀使用，未修改。
