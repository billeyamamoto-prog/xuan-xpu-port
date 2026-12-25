# XPU 第十一階段：1344×768 124f 端到端樣本（chunked long-sequence DiT）

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_56fd6f80ef18`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE10.md`、`docs/PORTING_XPU.md`。
所有數字皆同一張 B70（Arc Pro B70 32GB，oneAPI 2026.2.1 / dnnl 2026.1.1 / owner venv 唯讀）實測；owner venv / ComfyUI / 系統套件皆唯讀，未修改；**沒有** poweroff/reboot、沒有停 owner 容器。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 新增 `xpu/phase11/p11_run.py`（phase-8 的 sampler／VAE decode／mp4 mux 管線，DiT 換成 phase-10 的 chunked long-seq `libp10dit.so`：`p10_open/reset/upload/embed_batch/text_rope/forward/close/mem_info`，一個 process 一個 handle；`--stage all|dit|vae` 可將 DiT 與 VAE decode 分 process）。B70 `/tmp/xuan-xpu-p11` 由 `p10_build.py` + `build_p10.sh` 建 `libp10dit.so`（同 phase-10，未改 kernel）。用 **T2VA、p7 的 landscape prompt**（Qwen3-VL TE，L=30）、seed 4242、**1344×768 124f**（packed **S=37,740** = text 30 + audio 414 + video 37,296）、4-step euler 與 8-step res_multistep，產出 `samples/p11_1344x768_124f/`（mp4+wav+previews+timings+logs+stats）。 |
| **全流程速度（B70，冷啟動）** | **~213.5 s ≈ 3.6 分鐘**（TE 28.5 s（checkpoint 0.3 + CLIP init 25.0 + encode 3.15）+ DiT stage 117.3 s（load 10.9、text refiner 0.71、sampler 105.6）+ VAE stage 67.7 s（video VAE decode 55.4、audio 1.8、mux 2.1））。**每步 forward 26.0–26.1 s**（50 層，S=37,740，chunk 8192；attn 16.7–16.9、kv 3.5、mlp 3.4、final 82 ms、upload 31 ms、embed 177 ms）。8-step res_multistep：sampler **211.6 s**（DiT stage 223.4 s）+ VAE stage 68.0 s。**VRAM 峰值**（xpu-smi）：DiT stage **24,299 MiB**（euler4）/ **24,491 MiB**（res8），chunk 4096 為 **22,911 MiB**；VAE stage **6,296 MiB**（分 process；若同 process 做 DiT+VAE 會到 **~29.8 GiB**，因為 p10 的 18.5 GiB weights 在 process exit 前唔會 free）。 |
| **重要發現（可變條件下 fp16 attention 仍會溢出）** | **默認 `P10_VSCALE=0.125`（2^-3）在真實 TE conditioning 的 full-res 124f 唔夠**：1-step 掃描（P10_DUMP_LAYERS）顯示 hidden rms 18→1,030（L35）→2,080（L45）、absmax 1.3e5→8.8e6，**L49 inf 78.6M + NaN 205k** → video latent NaN（audio 仍 finite）。改 **`P10_VSCALE=2^-12`**（0.000244140625，outscale 4096，power-of-two 無損）→ 全層 finite，4-step euler 每步 x_v rms 0.9745→0.9304→0.8446→1.2976、x_a rms 0.9598→0.9188→0.8558→1.5746（finite=True）；res8 亦全程 finite（x_v rms 0.9887→1.1530）。**結論：唔止 S≥96k；真實 conditioning 的 1344×768 124f 亦要 `P10_VSCALE=2^-12`**（phase-10 的 synthetic randn t=0.5 在 S=38.7k 用 0.125 無事）。 |
| **穩定性／重現性** | 所有 run exit 0，冇 OOM、冇 zombie、冇 Oops（dmesg 無新增）、GPU 回 idle 228 MiB（每次 run 前後檢查）。**50 層 repeatability**：兩個獨立單步 run（同 seed、chunk 8192）→ final latents video/audio **bit-identical（relL2 0.0, neq 0）**。**chunk invariance**：chunk 4096 vs 8192 單步 → **bit-identical**。phase-10 的 chunked≡dense（`P5_ATTN=f16`）bit-exact parity 沿用（本次 full S=37,740 未能用 dense p6 對照：dense ws ~22 GiB + p7 f16 scratch ~11 GiB + weights 18.5 GiB 超過 32 GiB）。 |
| **品質（frame/audio 統計）** | euler4 解碼：frames `[124,768,1344,3]`，mean 94.36、std 52.96、per-channel mean **[120.0, 97.0, 66.1]**（暖 sunrise palette，符合 prompt）、\|dx\| 1.937、\|dy\| 5.052、interframe 3.002（min 1.73 max 4.95）、per-frame mean 89.6–99.8；粗 4×4 luminance 顯示上半亮（天空／水平線）下半暗（地面）→ 風景結構合理。res8：mean 91.06、std 60.03、\|dx\| 2.388、\|dy\| 5.246、interframe 3.697。**audio**（official carry）：5.175 s、32 kHz stereo、euler4 peak 0.294 / rms 0.077 / silent_frac 1.2%，res8 peak 0.393 / rms 0.122；band 能量 100–2000 Hz（低頻環境聲），非靜音、無爆音。**對照**：p7 39f 512×768（legacy audio carry）mean 101.3、std 56.1、\|dx\| 1.88、\|dy\| 3.07、inter 2.35（legacy audio latent rms 1.97）；p8 39f（official）mean 121.9、std 55.2、\|dx\| 1.32、\|dy\| 2.09、inter 1.43；本片 audio latent rms 0.394（≈p9 0.398、p8 0.360）→ official convention 一致。**沒有**做 full-resolution ComfyUI gold（時間+記憶體理由），亦冇 1344×768 dense gold；沿用 phase-10 的 chunked≡dense bit-exact + phase-7/8/9 的 gold 結論。 |
| **限制／下一步** | full 124f 1344×768（S=37,740）：DiT 26 s/step、50 層；8 steps 全流程 ~4.9 分鐘（sampler 211.6 + VAE 67.7 + TE 28.5 ≈ 308 s），20 steps 約 10 分鐘級。**S=149k 級（更大尺寸）仍 294 s/step（phase 10）→ Spark 未 port（item 15）**；TE/VAE 仍用 owner 模組（Qwen3-VL、video VAE int8 decode、audio VAE fp32）；**video VAE encode 未 port**；Ref2VA 精度 partial（item 13）。**未做**：full-res ComfyUI gold、video VAE encode、8-step 的 ComfyUI gold、Spark kernel。 |
| **一句話** | 用 phase-10 的 chunked `libp10dit.so` 跑通真正 **1344×768 124f** T2VA 端到端（euler4 與 res8 兩片；`samples/p11_1344x768_124f/`）：全流程 ~3.6 分鐘（euler4）/ ~4.9 分鐘（res8），每步 26 s（S=37,740，50 層），VRAM 峰值 24.3/24.5 GiB（chunk 4096 22.9 GiB；VAE 另 process 6.3 GiB）——**關鍵教訓：真實 conditioning 下 full-res 124f 亦要 `P10_VSCALE=2^-12`（0.125 令 L49 fp16 溢出、video NaN）**；output finite、frame/audio 統計正常、repeat 與 chunk 位元一致。 |

---

## 1. 背景與本階段目標（item 14）

phase 10 已證：長序列 chunked DiT（xuan `forward_body_chunked` 語意）對 dense（`P5_ATTN=f16`）bit-exact；真 1344×768 124f 的 packed S = **38,710**（text 1000 時）或 **37,740**（text 30 時，本次）；50 層 chunked 27.0–27.5 s/step、峰值 22.9–23.4 GiB（synthetic randn、t=0.5）。本階段把 `libp10dit.so` 接到 p8 的 TE／sampler／VAE decode／mux 管線，跑完整端到端影片：

1. 文字 prompt（T2VA；無 keyframe）→ Qwen3-VL TE（owner venv 唯讀）→ cond `[L,5120]` + text tags。
2. PackedLayout（text 30 | audio 414 | video 37,296 → S=37,740）；RoPE cos/sin；text refiner（condition_proj + token_refiner）。
3. 初始 noise（official ComfyUI SamplerCustomAdvanced flow：noise_v、noise_a；audio_scale 4.0 carry 在 model forward 內）→ euler4 / res_multistep 8。
4. 每步：patchify + embed（video/audio patch proj）→ `p10_upload` → `p10_forward`（50 層 chunked + chunked final layer）。
5. video VAE decode（ComfyUI int8，owner）+ audio VAE decode（fp32，owner）→ PyAV mp4 + wav。
6. 量測：TE、DiT load、每步 forward（S=37,740、50 層；attn/kv/mlp/final）、sampler、video VAE、audio VAE、mux、總時間、xpu-smi 峰值 VRAM。

本階段**冇改** phase 1–10 任何檔（`xpu/src`、`p6_dit.cpp`、`p10_long_dit.cpp` 全部沿用）；新增 `xpu/phase11/p11_run.py`、`samples/p11_1344x768_124f/`、`XPU_PORT_PHASE11.md`（本檔）。

---

## 2. 設定與實作

### 2.1 設定（B70 實測）

| 項目 | 值 |
|---|---|
| 解析度／frames | **1344×768**、**124**（17k+5 → frame_count 124、latent_t 37、audio_t 207；lat_h 48、lat_w 84） |
| packed S | **37,740** = text **30** + audio 414 + video 37,296（37×24×42） |
| prompt | p7 的 landscape：`A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills.`（T2VA，無圖） |
| TE | Qwen3-VL 32B int8（owner venv 唯讀）`p8_te.py` → `cond.bf16` [30,5120]、`text_tags` 全 tag1 → `samples/p11_1344x768_124f/te/` |
| seed | **4242** |
| sampler | 4-step **euler**（simple shift 12/3；sigmas [1.0, 0.97297, 0.92308, 0.8, 0.0]）；8-step **res_multistep**（sigmas [1.0, 0.98824, 0.97297, 0.95238, 0.92308, 0.87805, 0.8, 0.63158, 0.0]） |
| DiT | `libp10dit.so`（phase-10，未改）；nlayers 50 + top；**chunk 8192**（預設；另測 chunk 4096）；**`P10_VSCALE=2^-12`**；`P10_ATTN_VARIANT=0`（sdp_fp16，默認） |
| ckpt | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（同 p7/p8/p9 T2VA） |
| audio carry | **official**（ComfyUI SamplerCustomAdvanced：x_a = noise_a at σ=1；model forward 套 (1−scale)(x_a·σ_a/σ_v)+(1+(scale−1)σ_a)·(−raw_a)；最後 ÷4） |
| VAE | video VAE int8 convrot decode（owner）、audio VAE fp32 decode（owner）；mp4 h264 crf20 + AAC 32k stereo |
| 執行 | **兩個 process**：`--stage dit`（p10 50 層 sampling，寫 final_latents.pt）→ `--stage vae`（讀 latents，VAE decode + mux）。p10 handle 一個 process 只有一個；p6_close 唔 free 18.5 GiB block weights（comment：「device memory is reclaimed by process exit」）→ 同 process 做埋 VAE 會 peak 29.8 GiB；分 process 後 DiT stage 24.3 GiB、VAE stage 6.3 GiB。 |
| 環境 | B70：oneAPI 2026.2.1、dnnl 2026.1.1、owner `.venv-xpu`（torch 2.15.0+xpu）；owner 容器（open-webui、artex×4、juice-shop）健康，未動 |

### 2.2 新增／修改檔案

| 檔案 | 說明 |
|---|---|
| `xpu/phase11/p11_run.py` | **新增**（原創 Apache-2.0）：p8_run.py 的 sampler／VAE decode／mux 管線（reuse p6_layout／p8 helpers：`patchify_video`、`unpatchify_video`、`pack_audio`、`unpack_audio`、`simple_scheduler_sigmas`），DiT 換成 **p10 chunked ABI**：`P10Lib`（p10_open/close/reset/upload/embed_batch/text_rope/forward/mem_info）；`p10_forward` 回 `ms[0..4]` = blocks / final / attn / kv / mlp；`--chunk N`（預設 0 = 庫默認）；`--stage all|dit|vae`（dit：sampling only → `timings_dit.json`；vae：讀 `final_latents.pt` → `timings_vae.json`）；`--latents-pt`；額外 timing（p10_reset、p10_mem_mib、attn/kv/mlp/upload/embed 每步、video/audio VAE load/decode、mux、total）；preview frames 0/31/62/93/123（5 張）。 |
| `samples/p11_1344x768_124f/` | **新增**：`euler4/`、`res8/`（mp4、wav、preview PNG×5、timings_dit.json、timings_vae.json、final_latents.pt、frames_uint8.npy）、`te/`（cond.bf16、cond_meta.json、text_tags.i32）、`logs/`（每次 run log + xpu-smi monitor）、`stats_summary.json`、`README.md`。 |
| `XPU_PORT_PHASE11.md` | 本檔。 |
| 未改 | `xpu/phase10/*`、`xpu/src/*`、`xpu/phase6/p6_dit.cpp|p6_layout.py`、`xpu/phase8/*`、`xpu/phase9/*`、owner venv／ComfyUI／模型／系統套件；冇 git commit。 |

### 2.3 重現指令（B70，`/tmp/xuan-xpu-p11`）

```bash
# 0) build（同 phase 10；p10_build.py 需 p5_safetensors.hpp，site/src 要包）
ssh b70 'mkdir -p /tmp/xuan-xpu-p11/{src,build,work,site/src,site/phase6,site/phase10}'
#   將工作樹 xpu/src/*（p5_*.cpp、xpu_i8_gemm.cpp、fused_prologue_esimd.cpp、adaln_xpu.cpp、
#   attn_*.cpp、p5_safetensors.hpp）、xpu/phase6/{p6_dit.cpp,p6_layout.py}、xpu/phase10/*、
#   xpu/phase11/p11_run.py、xpu/phase8/{p8_run.py,p8_te.py} scp 去 work/ 及 site/
ssh b70 'cd /tmp/xuan-xpu-p11 && P10_SITE=/tmp/xuan-xpu-p11/site python3 site/phase10/p10_build.py /tmp/xuan-xpu-p11'
ssh b70 'cd /tmp/xuan-xpu-p11 && bash build_p10.sh /tmp/xuan-xpu-p11'   # → build/libp10dit.so
# 1) TE（T2VA landscape prompt；~28.5 s 冷啟動）
ssh b70 'cd /tmp/xuan-xpu-p11/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase8/p8_te.py \
  --out /tmp/xuan-xpu-p11/te_124f --prompt "A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills."'
# 2) DiT stage（euler4；P10_VSCALE=2^-12 必要）
ssh b70 'cd /tmp/xuan-xpu-p11/work && P10_VSCALE=0.000244140625 ~/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage dit --te-dir /tmp/xuan-xpu-p11/te_124f --out-dir /tmp/xuan-xpu-p11/out_euler4 \
  --frames 124 --width 1344 --height 768 --steps 4 --sampler euler --seed 4242 --nlayers 50 --chunk 8192 \
  --dit-lib /tmp/xuan-xpu-p11/build/libp10dit.so --name xuan_xpu_p11_1344x768_124f_euler4'
# 3) VAE stage（另一個 process）
ssh b70 'cd /tmp/xuan-xpu-p11/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage vae --te-dir /tmp/xuan-xpu-p11/te_124f --out-dir /tmp/xuan-xpu-p11/out_euler4 \
  --frames 124 --width 1344 --height 768 --name xuan_xpu_p11_1344x768_124f_euler4'
#     （res8：--steps 8 --sampler res_multistep，其餘同）
# runmon.sh 包住即可取 xpu-smi 峰值：./runmon.sh mon.log <cmd...>
```
（samples 的 `te/cond.bf16` 已保存；唔重跑 TE 可直接用 `--te-dir samples/p11_1344x768_124f/te`。）

---

## 3. 正確性／品質

### 3.1 有限性（finite）與數值

| 設定 | euler4 | res8 |
|---|---|---|
| `P10_VSCALE=2^-12`（本次採用） | 全 finite：x_v rms 0.9745→0.9304→0.8446→**1.2976**；x_a rms 0.9598→0.9188→0.8558→1.5746；video latent rms 1.2976 absmax 4.93、audio rms 0.394 absmax 1.41 | 全 finite：x_v rms 0.9887→…→1.1530；x_a rms 0.9755→…→2.0370；video latent rms 1.1530 absmax 4.09、audio rms 0.509 absmax 2.11 |
| `P10_VSCALE=0.125`（默認） | **video NaN**（step 0 後 x_v rms nan；frame range [nan,nan]）；audio finite | （未跑） |

**溢出定位（P10_DUMP_LAYERS 單步、vscale 0.125、真實 TE cond）**：hidden absmax/rms：L0 1.31e5/18.1、L10 4.34e5/274、L20 7.62e5/389、L30 1.22e6/734、L35 1.50e6/1.02e3、L38 2.90e6/1.26e3、L40 8.52e6/1.61e3、L45 8.78e6/2.08e3 → **L49：finite 61.1%、inf 78.6M、NaN 205k**（absmax 8.72e6）。→ 同 phase-10 S=149k 的 late-layer outlier 放大（hidden rms 1.0e3 級）令 f16 SxV accumulator 溢出。**2^-12 後全層有限**。→ 建議：p10 的默認 vscale 應該係 2^-12（或 S≥某門檻 + 真實 conditioning 都要），唔好靠 0.125。

### 3.2 重現性／chunk 不變性

| 檢查 | 結果 |
|---|---|
| 兩個獨立單步 run（同 seed 4242、chunk 8192、vscale 2^-12） | video latent **bit-identical**（torch.equal True, neq 0, relL2 0.0）、audio 同 |
| chunk 4096 vs chunk 8192（單步） | **bit-identical**（video & audio relL2 0.0）→ chunk 切法唔影響數值（同 phase 10 的 bit-exact parity 一致） |
| 50 層 forward 穩定性 | 4 個 euler 步 + 8 個 res 步 + 3 個單步全 exit 0；每步 26.0–26.1 s（±0.5%）；VRAM 平穩 23.5–24.5 GiB；冇 zombie、冇 Oops |

### 3.3 解碼 frames 統計（euler4 主片；res8 對照）

| 指標 | euler4 | res8 | p7 39f 512×768（參考） | p8 39f（參考） |
|---|---|---|---|---|
| frames | `[124,768,1344,3]` | `[124,768,1344,3]` | `[39,768,512,3]` | `[39,768,512,3]` |
| mean / std | 94.36 / 52.96 | 91.06 / 60.03 | 101.25 / 56.06 | 121.93 / 55.21 |
| per-channel mean | [120.0, 97.0, 66.1] | [117.4, 93.7, 62.1] | [133, 98, 74]（legacy） | — |
| \|dx\| / \|dy\| / interframe | 1.937 / 5.052 / 3.002 | 2.388 / 5.246 / 3.697 | 1.880 / 3.067 / 2.353 | 1.324 / 2.090 / 1.428 |
| interframe min–max | 1.73–4.95 | 2.61–5.28 | — | — |
| per-frame mean 範圍 | 89.6–99.8 | 85.2–96.2 | — | — |

- 粗 4×4 luminance（euler4 frame 62）：`[[56,86,142,140],[88,144,177,149],[46,82,111,85],[28,48,70,58]]` → 上半（天空／水平線光）亮、下半（地面）暗，frame 0→62→123 漸變平滑（風景、日出金色光；飽和度 mean 0.43）。
- **視覺檢查限制**：本 worker 的模型冇圖像輸入，只能靠數值（逐幀 mean/std、粗區塊亮度、飽和度、per-frame 差分、時間平滑度）；preview PNG 已存（`euler4/preview_000/031/062/093/123.png`）供人眼檢查。
- 對照 39f：124f 的 \|dy\| 與 interframe 較大（5.05 vs 3.07/2.09；3.00 vs 2.35/1.43），但仍係平滑（interframe 1.73–4.95/255）、顏色暖、結構連貫（唔似噪聲/崩壞）；解像度 2.6× 寬、時間 3.2× 長，動作與紋理較多係合理。**未做 full-resolution ComfyUI gold**（時間與 VRAM；gold 的 ComfyUI XPU path 對 S=37,740 50 層會以小時計）→ 品質對照沿用：phase-10 chunked≡dense（`P5_ATTN=f16`）bit-exact（S=884/4,838 逐位相同，含 50 層）⇒ p10 的數值 = p6/p7 的 f16 attention 路徑；而 phase 7/8/9 已對 ComfyUI gold 驗證（step0 velocity relL2 8e-3–1.5e-2、final latent 0.7–0.8%、frames 1.2–1.4%）。

### 3.4 音訊（audio VAE decode）

| 指標 | euler4 | res8 |
|---|---|---|
| 長度 | 165,600 samples @32 kHz stereo = 5.175 s | 同 |
| peak / rms / mean | 0.294 / 0.0774 / 1e-5 | 0.393 / 0.122 / 2e-5 |
| silent_frac（\|x\|<1e-4） | 1.2% | 2.1% |
| spectral band（0–100 / 100–500 / 500–2k / 2k–8k / 8k–16k） | 0.00 / 0.62 / 0.38 / 0.00 / 0.00 | 0.00 / 0.84 / 0.16 / 0.00 / 0.00 |
| audio latent | rms 0.394、absmax 1.41 | rms 0.509、absmax 2.11 |

→ 非靜音、無 clipping、低頻為主（環境聲）。**與 p7 39f 的 wav 差別**：p7 用 legacy audio carry（x_a = noise_a×4）→ latent rms 1.97、wav peak 1.0/rms 0.73（saturate）；本次 official carry → latent rms 0.394 ≈ p9 0.398、p8 0.360（official 一致），wav peak 0.29/rms 0.077。係 convention 不同（phase 8 已修正），唔係 bug。

---

## 4. 速度與記憶體（B70，xpu-smi 每 2 s 取樣）

### 4.1 全流程（euler4，vscale 2^-12，chunk 8192，兩個 stage）

| 階段 | 時間 | 備註 |
|---|---|---|
| TE（qwen3vl_32b int8，xpu） | **28.5 s**（checkpoint 0.3 + CLIP init 25.0 + encode 3.15） | L=30、cond [30,5120]、tags 全 1；CPU/prefill 冷啟動 |
| DiT stage 總計 | **117.3 s** | 見下 |
| — p10 open（50 層 + top，weights 18,470.8 MiB） | 10.93 s | 之前 8.7–11.7 s（warm cache） |
| — text refiner（condition_proj + token_refiner，30 rows） | 0.71 s | |
| — p10 reset/ws alloc（S=37,740、M=2、chunk 8192） | 0.02 s | ws 2,808.2 MiB；weights 18,470.8；total 21,279.1 MiB（軟件計） |
| — 每步 embed（video patch proj 37,296×96 + audio patch proj 414×32） | 177 ms | |
| — 每步 upload（pinned h2d x/seg/tvals/cos/sin/mod_row/final_mod_row） | 31 ms | 第一步 89 ms（首次 pinned） |
| — **每步 forward（50 層，S=37,740）** | **26,085 / 25,998 / 26,063 / 26,067 ms**（平均 **26.05 s**） | 其中 **attn 16,734–16,888 ms**（64%）、**kv 3,485–3,596 ms**（13%）、**mlp 3,403–3,431 ms**（13%）、final 82 ms、其餘 ~2.4 s（prologue / wo GEMM / 等） |
| — sampler（4 steps，含 embed/upload/forward/final） | **105.6 s** | 每步 26.4 s |
| VAE stage 總計（另 process） | **67.7 s** | |
| — video VAE load / decode（int8 convrot，ComfyUI，124f 1344×768） | 0.10 s / **55.4 s** | 解 constraints：video latent [1,24,37,48,84] → frames [1,124,768,1344,3] |
| — audio VAE load / decode（fp32） | 0.07 s / 1.79 s | → [1,165600,2] |
| — mux（h264 crf20 + AAC） | 2.06 s | mp4 5.32 MB |
| **全流程（TE→mp4，冷啟動，分 stage）** | **~213.5 s ≈ 3.6 min** | 28.5 + 117.3 + 67.7（不含 arbitrate 的啟動 overhead 等；量測同機） |

### 4.2 8-step res_multistep（vscale 2^-12，chunk 8192）

| 階段 | 時間 |
|---|---|
| 每步 forward | 26,128 / 26,046 / 26,105 / 26,119 / 26,105 / 26,123 / 26,103 / 26,085 ms（平均 **26.10 s**；attn 16.75–16.92 s、kv 3.49–3.61 s、mlp 3.41–3.45 s、final 82 ms） |
| sampler（8 steps） | **211.6 s** |
| DiT stage 總計 | 223.4 s（load 11.07 + text refiner 0.71 + sampler 211.6） |
| VAE stage | 68.0 s（video VAE 55.4、audio 1.79、mux 1.81） |
| **全流程（冷啟動）** | **~320 s ≈ 5.3 min**（TE 28.5 + 223.4 + 68.0） |

### 4.3 VRAM（xpu-smi stats -d 0，每 2 s；idle 基線 228 MiB）

| run | 峰值 MiB | 備註 |
|---|---|---|
| euler4 DiT stage（chunk 8192） | **24,299** | 23.7 GiB；weights 18,470.8 + ws 2,808.2（軟件計 21,279.1 MiB，差額 = 執行期 buffers/allocator） |
| res8 DiT stage（chunk 8192） | **24,491** | 23.9 GiB |
| chunk 4096 單步（DiT） | **22,911** | 比 8192 少 ~1.4 GiB（phase-10：22,878） |
| VAE stage（另 process） | **6,296** | 6.15 GiB（video VAE int8 + 124f decode） |
| （同 process 做 DiT+VAE：euler4 首次 run） | **29,810** | 29.1 GiB — 因為 p10 的 18.5 GiB weights 在 process exit 前唔 free（p6_close 唔釋放 block weights）；所以拆 stage |

→ 全部 < 32 GiB；DiT stage 24.3/24.5 GiB 略高於 24 GB 目標（源於 weights 18.47 GiB + ws 2.8 GiB + 執行期）；**chunk 4096** 可降至 22.9 GiB（代價：forward 26.6 s vs 26.0 s，+2%）。無 OOM、無 zombie、無 Oops（每個 run 前後檢查；最終 GPU idle 228 MiB、6 個 owner 容器 Up）。

### 4.4 對比（39f 512×768 vs 124f 1344×768；phase 7 vs 本階段）

| | p7 39f 512×768（dense p6，`P5_ATTN=f16`） | 本階段 124f 1344×768（chunked p10） |
|---|---|---|
| packed S | 4,838 | 37,740（7.8×） |
| 每步 forward | 1.23–1.31 s（50 層） | **26.0 s**（≈21×；S 平方項主導：attn 16.7 s 佔 64%） |
| DiT load | 9.1 s | 10.9 s |
| sampler（4 steps） | 5.2 s | 105.6 s |
| video VAE decode | 7.8 s（39f 512×768） | **55.4 s**（124f 1344×768） |
| audio VAE decode | 1.6 s | 1.8 s |
| 全流程（冷啟動） | 28.7 s | **213.5 s（3.6 min）** |
| 8-step 全流程 | 32.6 s | **~320 s（5.3 min）** |
| VRAM 峰值 | —（p6 23.9 GiB 級 @S=21,504） | 24.3 GiB（chunk 4096 22.9）/ VAE 6.3 |

- 之前估算（phase 10）「8 steps ≈ 216 s + VAE 7.7 s + audio 1.6 s + TE 31 s → 4.3 min」：實測 4-step 全流程 3.6 min、8-step 5.3 min（VAE decode 55.4 s 比 phase-10 估的 7.7 s 大很多，因為 phase-10 的 VAE 時間是 39f 的；124f 1344×768 的 decode 係 55 s 級）。
- **S=149,184 級（更大尺寸，phase 10）**：294 s/step（attn 87%）→ 太慢；本階段未再測（已知）。若要做 1088p 級需要 Spark（item 15）。

---

## 5. 限制與已知問題

1. **fp16 attention 溢出（最重要）**：默認 `P10_VSCALE=0.125` 在真實 TE conditioning 的 1344×768 124f **L49 溢出 → video NaN**（見 §3.1）；必須 `P10_VSCALE=2^-12`（phase-10 亦建議 S≥96k；本次證明 **full-res 124f 真實 conditioning 也要**）。建議把 p10 的默認 vscale 改 2^-12，或 p11_run 自動設（本階段用 env）。phase-10 synthetic（t=0.5 randn）在 S=38.7k 用 0.125 無事，係因為 activation 尺度唔同（真實 cond 的 hidden rms 到 1e3–2e3 級）。
2. **VRAM 峰值**：DiT stage 24.3/24.5 GiB（chunk 8192）略高於「盡量 <24GB」目標；chunk 4096 → 22.9 GiB（+2% 時間）。p6_close 唔釋放 18.5 GiB weights（設計：process exit 回收）→ **必須分 process** 做 VAE decode，否則同日 process 峰值 29.8 GiB。
3. **VAE decode 55.4 s**（124f 1344×768）是除了 DiT 外的最大成本（亦是 VAE int8 的 ComfyUI owner 模組；video VAE encode 仍未 port）。audio decode 1.8 s、mux 2.1 s。
4. **沒有 full-resolution ComfyUI gold**：ComfyUI 的 XPU path 對 S=37,740、50 層、4/8 steps 的耗時太大（且 VRAM 與 p10 級數相當），本次冇跑；品質對照沿 phase-10 chunked≡dense（`P5_ATTN=f16`）bit-exact 及 phase-7/8/9 gold（step0 velocity 8e-3–1.5e-2、final latent 0.7–0.8%、frames 1.2–1.4%）。**視覺檢查**受限：本 worker 無圖像輸入，只做數值/統計檢查；preview PNG 已存。
5. **T2VA only**：本階段做 T2VA（無 keyframe/refs）；FL2VA/Ref2VA 在 S=37,740 級未跑（refs 會令 S 更大；p9 Ref2VA 精度 partial，item 13）。
6. **TE 仍用 owner venv**（Qwen3-VL 32B int8，xpu）；**video VAE encode 未 port**；**Spark 未 port**（item 15）；**Ref2VA 精度 partial**（item 13）。**S=149k 級太大**（294 s/step）。
7. **S % 16 != 0**（37,740 % 16 = 12）：p10 的 sidecar 用 kv_len=S、K/V zero-pad 到 ceil64（同 p7 bridge）→ 無問題（finite、bit-exact chunk-invariant）。
8. **sampler 與 VAE 分 process** 係因為 weights 唔 free（p6_close 唔釋放 block weights）；若將來加 free-weights 的 close，可同一 process 做（省 ~0.2 s VAE load 與一次 process 啟動，但 peak 會是 29.8 GiB；所以其實分 process 較安全）。
9. **B70 狀態**：所有 run exit 0；GPU 最後 idle 228 MiB、冇 zombie、dmesg 冇 Oops、owner 容器（open-webui、artex×4、juice-shop）健康；冇 reboot/poweroff；`/tmp/xuan-xpu-p11` 已清（見 §8）。

---

## 6. 檔案與授權

- **新增**：`xpu/phase11/p11_run.py`（原創 Apache-2.0）；`samples/p11_1344x768_124f/{README.md, stats_summary.json, te/*, euler4/*, res8/*, logs/*}`；`XPU_PORT_PHASE11.md`（本檔）。
- **未改**：`xpu/phase10/*`、`xpu/src/*`、`xpu/phase6/*`、`xpu/phase8/*`、`xpu/phase9/*`；owner venv／ComfyUI／模型／系統套件（唯讀）；冇 git commit。
- **授權標示**：`xpu/phase11/p11_run.py` 原創 Apache-2.0，係 p8_run.py（原創）的衍生（sampler / VAE decode / mux 流程同）；reuse `p6_layout.py`（原創）、p8 的 `patchify_video`/`unpatchify_video`/`pack_audio`/`unpack_audio`/`simple_scheduler_sigmas`（原創）；p10 的 `libp10dit.so` 為 phase-10 原創。owner 的 omni `lgrf_sdp` sidecar（dlopen）、ComfyUI 的 VAE/Qwen（import）唯讀使用，未複製未 re-license。
- **samples 內容**：全部係我們自己 phase 11 的產物（TE cond 由 owner Qwen3-VL 對公開 prompt 產生；frames/latents 由 p10 + ComfyUI VAE 產生），非 owner 私人資料。

---

## 7. 下一步（建議）

1. **改 p10 默認 vscale**：建議 `P10_VSCALE` 默認 2^-12（或 S≥某門檻或真實 conditioning 時自動）；本階段證明 full-res 124f 亦要。並把 overflow 檢查（hidden absmax/finite）加為 p10 的 debug 輸出。
2. **優化**：attn 16.7 s/步 = 64%（f16 sidecar dense，S=37,740）；kv 3.5 s（重算 Q 部分浪費 1/3）、mlp 3.4 s。要更快：Spark 稀疏（item 15；估 attention ×0.2）、KV pass 只做 K/V 行（省 ~1/6）、或 chunked 的 KV 重用。VAE decode 55 s → 若 video VAE 解碼可以再加速或 分塊 decode。
3. **full-resolution gold**：若要品質對照，用 ComfyUI 官方 `SamplerCustomAdvanced` 在 XPU 跑 1344×768 124f（估 2–4 小時？）；或至少與 **dense p6 + f16 attention** 對照（需要 32 GiB→ 會 OOM；可用 S=22,726 的 768×768 124f dense 做 gold）。
4. **video VAE encode 移植**（phase 9 遺留）、**TE 仍 owner**；**Spark kernel port**（item 15）；**Ref2VA 精度**（item 13）。
5. **其它**：`P10_ATTN_VARIANT=1`（sdp_fp16_fast，無 clamp）在 vscale 2^-12 下的正確性/速度未測；`P10_VSCALE` 不同值（2^-13）的 headroom 未測。

---

## 8. 產物、指令與清理

- 產物：`samples/p11_1344x768_124f/`（784 MB：euler4+res8 的 mp4/wav/preview×5/final_latents/frames_uint8.npy/timings、te/、logs/、stats_summary.json、README.md）。
- 報告：`XPU_PORT_PHASE11.md`（本檔）。
- B70 `/tmp/xuan-xpu-p11`（build、work、te_124f、out_euler4、out_res8、rep*、logs…）跑完已清（見 §8 尾）；最後狀態：GPU 228 MiB idle、冇 zombie、dmesg 冇 Oops、owner 容器健康、**冇 reboot**。
- **清理記錄**：`rm -rf /tmp/xuan-xpu-p11`（B70）由本次 job 執行；p11 相關臨時檔（dump0125、out_vs0125_scan 等）已刪。

---

## 9. 附：本次 run 清單（時間線）

| 時間（UTC+8） | run | 結果 |
|---|---|---|
| 15:35 | TE（p8_te.py，landscape prompt） | L=30、3.15 s encode、25.0 s CLIP init → 28.5 s |
| 15:38–15:41 | euler4，`P10_VSCALE=0.125`（默認），單 process（DiT+VAE） | forward 26.1–25.0 s；sampler 102.5 s；**video NaN**（L49）；VRAM peak 29,810 MiB；exit 0 |
| 15:41–15:42 | euler4，`P10_VSCALE=2^-12`，單 process | 全 finite、video decode 55.4 s、mp4 5.32 MB；185.7 s；peak 29,810；exit 0 |
| 15:45–15:46 | euler4 **stage dit**（2^-12，chunk 8192） | 117.3 s；peak **24,299 MiB**；finite；exit 0 |
| 15:47–15:49 | euler4 **stage vae** | 67.7 s；peak **6,296 MiB**；mp4 5.32 MB；exit 0（首次 mux crf 型別錯，修 p11_run 後重跑成功） |
| 15:50 | vscale 0.125 layer scan（P10_DUMP_LAYERS 0,10,20,30,35,38,40,45,49） | L49 inf 78.6M / NaN 205k；hidden absmax 8.72e6 |
| 15:51–15:54 | res8 **stage dit**（2^-12，chunk 8192） | sampler 211.6 s；peak 24,491 MiB；finite；exit 0 |
| 15:55–15:56 | res8 **stage vae** | 68.0 s；peak 6,296；mp4 5.56 MB；exit 0 |
| 15:58–15:59 | repeatability（2 × 單步，chunk 8192） | **bit-identical**（video/audio equal） |
| 15:59–16:01 | chunk invariance（單步 chunk 4096 vs 8192；4096 monitored） | **bit-identical**；peak chunk 4096 = 22,911 MiB |
| 16:01 | 清理 B70 /tmp、檢查 GPU idle / zombie / dmesg | idle 228 MiB、no Oops、containers healthy |
