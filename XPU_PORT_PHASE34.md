# XPU 第三十四階段：video VAE encode real-weights ComfyUI gold parity 與較大 shape 驗證（item 112）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 13:38，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE33.md`（修掉 pad_t front-only、oneDNN engine scratchpad、downsample pad (0,1,0,1)、conv in_ch=weight shape[1]；
gated 小 shape 17×16/17×32/17×64 scalar 與 oneDNN 全 PASS、bit-identical、relL2 8e-7–3e-6 vs torch oracle、reset 26→26）、
`XPU_PORT_PHASE14.md`（原始 prototype 的 gold parity：512×768 17f relL2 5.68e-5、39f 6.13e-5、1344×768 17f 6.47e-5、
124×1344×768 7.09e-5；XPU oneDNN 17×512×768 29.85–32.05 s、VRAM 8.2–8.4 GiB；per-layer free_ptr 設計）、
`samples/p14_vae_encode/`（gold 數據）。

**本階段一句話**：把 phase-33 snapshot 複製到 `/tmp/xuan-xpu-p34`（沒動 bot-2、沒 commit），確認 phase 31/33 fixes 都在、
icpx 2026.2 編譯（scalar 與 oneDNN 兩個 build）與 host tests（92 + 50）通過；用 owner ComfyUI vendor `MiniMaxH3VideoVAE.encode()`
（唯讀，`p14_gold.py`）產生最小可行 gold（17×32×32 gold 0.22 s、17×64×64 0.92 s，輸入 `x` 直接從 gold npz 取出給 XPU driver —
與我們合成輸入 bit-identical）：**XPU 真 weights 的 `encode_video_f32`（video mode，含 chunk/token_drop/latent norm）
對 ComfyUI gold 第一次 parity 通過：scalar 17×32×32 relL2 2.64e-6、17×64×64 9.15e-7；oneDNN 17×32×32 1.79e-6、17×64×64 1.71e-6**
（全部 finite、2 reps bit-identical、reset 26→26、無 Oops/zombie）。
較大 shape：**17×512×768 oneDNN 10.24–10.59 s（Phase 14 為 29.85–32.05 s）、VRAM peak 6,134 MiB（Phase 14 8,397 MiB）、relL2 vs gold 2.35e-6**；
**39×512×768 30.74–31.04 s、5,948 MiB、relL2 2.49e-6**；**17×1344×768 23.93–24.28 s、6,134 MiB、relL2 2.43e-6**；
17×272×256（tiled 2-tile blend）1.71–2.05 s、relL2 2.44e-6；**全部 2 reps bit-identical、finite、reset 26→26、無事故**。
為了跑大 shape 做了兩個 phase-34 patch（也已驗）：**per-layer lifetime free**（phase-14 `TileCtx::free_ptr` 設計）與
**`encode_video_f32` multi-frame 路徑改用 tiled+feather-blend 路徑**（phase-29..33 樹的 multi-frame 路徑是 untiled，
512×768 會是「一個 512×768 的 untiled forward」→ >24 GiB；這是一個實質 bug，已修並用 gold 驗過）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / patches** | `xpu/phase33/work/xpu-video-vae-encode/` → `xpu/phase34/work/xpu-video-vae-encode/`；B70 `/tmp/xuan-xpu-p34`（與 phase33 snapshot `diff -rq` 初始 IDENTICAL，套 p34 patch 後只差在 `src/video_vae_encode_xpu.cpp`）；patch `xpu/phase34/patches/p34_video_vae_encode_lifetime_free_tiling.patch`（112 行、1 檔；對 phase33 snapshot `git apply --check -p1` PASS；套用後與 phase34 樹 `diff -rq` IDENTICAL）。**沒有 commit**。**沒有動 bot-2**。 |
| **phase 31/33 fixes 都在** | 初始 snapshot 與 phase33 工作樹 `diff -rq` IDENTICAL、也與 B70 `/tmp/xuan-xpu-p33/...` IDENTICAL（含 pad front-only、oneDNN engine-managed scratchpad、downsample (0,1,0,1)、conv in_ch=hw.shape[1]）；編譯（icpx 2026.2.1 / dnnl 2026.1.1）兩個 build rc 0；`p33_pad_tests` **92 pass / 0 fail**、`p32_bounds_tests` **50 pass / 0 fail**；`shape_probe 17×64×64 → [48,5,4,4]`、`chunk_probe 17×64 → launches 1645 / total WI 156.8 M / max_global 98,304 / over_cap 0`（與 phase 33 相同）。 |
| **gold 取得方式** | owner ComfyUI vendor `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE`（`comfy.ops.disable_weight_init`，唯讀 import；`p14_gold.py` 原檔複製到 `samples/p34_video_encode_gold/scripts/`，只把 `FP32_CKPT` 路徑改 p34），`encode` 模式 → npz（`latent` / `raw_moments` / `x` / `time_s`）。gold 在 CPU 跑（無 GPU），與 XPU 測試分開 process；XPU driver 直接吃 gold npz 的 `x`（`p34_gold_dump_input.py`），**cmp 確認與 `p14_make_input.py` 的合成輸入 bit-identical**。**沒有**用 Phase 14 已保存的 gold（p14 的 npz 在 phase 14 清 /tmp 時已刪，故全部重產；時間見下表）。 |
| **gold parity（真 weights，小 shape ≥32×32）** | **17×32×32**（latent 2×2）：scalar **relL2 2.645e-6**/maxabs 2.04e-5；oneDNN **1.786e-6**/7.15e-6。**17×64×64**（latent 4×4）：scalar **9.153e-7**/9.54e-6；oneDNN **1.708e-6**/8.11e-6。gold 時間 0.224 s / 0.920 s。全部 finite、cos 1.000000000、2 reps bit-identical（relL2 vs rep0 = 0.0）。比 Phase 14 的 17×64×64 1.77e-6 稍好。 |
| **gold parity（較大 shape，oneDNN，tiled+blend）** | **17×272×256**（2 y-tiles）：**2.439e-6**/1.20e-4（gold 21.85 s）。**17×512×768**（3×4=12 tiles）：**2.349e-6**/1.39e-4（gold 134.33 s）。**39×512×768**（3 chunks×12 tiles）：**2.488e-6**/3.07e-4（gold 407.70 s；token_drop 12 = 5×3−3 ✓）。**17×1344×768**（28 tiles）：**2.431e-6**/2.54e-4（gold 306.63 s）。全部 finite、cos 1.0、2 reps bit-identical。**比 Phase 14 的 5.68e-5–6.47e-5 低 ~25×**（見 §4.2：phase 14 的誤差主要來自舊樹的實作差異；本階段重新 gold 驗證是全新量測）。 |
| **較大 shape timing / VRAM** | 17×512×768 oneDNN **10.24–10.59 s**（rep0/rep1；xproc 11.62 s）、VRAM peak **6,134 MiB**（phase 14：29.85–32.05 s、8,397 MiB）。39×512×768 **30.74–31.04 s**、**5,948 MiB**（phase 14：90.4–95.1 s）。17×1344×768 **23.93–24.28 s**、**6,134 MiB**（phase 14：70.3–74.0 s）。17×272×256 1.71–2.05 s。都 <24 GiB、無 OOM。gold CPU 時間與 phase 14 同級（134.3 vs 132.0、407.7 vs 417.9、306.6 vs 312.1）。 |
| **新發現 / 修的兩個實質問題（p34 patch）** | (a) **`encode_video_f32` multi-frame 路徑沒有 spatial tiling**：phase-29..33 樹的 `encode_video_f32` 直接呼叫 `encode_tile_moments_device(clip_norm, clip_len, height, width)` → 512×768 是一個 untiled forward（面積是 256×256 tile 的 6 倍 → >50 GiB），phase 14 verified 的 `encode_video_f32` 是 `encode_normalized_impl(..., tiling=true)`。改用 `encode_fcn3d_direct_f32(clip_norm, clip_len, height, width, input_is_neg1_1=false, use_spatial_tiling=true, apply_latent_norm=false)`（tiled + feather blend，= reference `tiled_encode`/phase-14）→ 大 shape 才跑得起來、也才對得上 gold（tiled 結果 relL2 2.4e-6）。(b) **per-layer lifetime free** 加進 `encode_tile_moments_device`（`free_ptr`：t1 用完 conv1 即 free；t2/cur/sc 用完 res_add free；downsample/conv_out/quant_conv 的 input 用完 free）→ VRAM peak 6.1 GiB（phase 14 是 8.4 GiB）。 |
| **oneDNN build 的坑** | **oneDNN build 必須把全部 TU（含 `video_vae_encode_xpu.cpp`）加上 `-DXPU_VAE_USE_ONEDNN=1`**：`launch_onednn_conv3d` 的呼叫在 `#ifdef XPU_VAE_USE_ONEDNN` 內，少這個 define 時「onednn」執行檔會**靜默地**跑 scalar（本階段第一次 build 就踩到：17×64×64 1367 ms 與 scalar 相同 → 發現 `nm video_vae_encode_xpu.o | grep launch_onednn` 是 0 → 全部 TU 重編含 define → 17×64 warm 71.6 ms）。上面數字都是修正後 build 的。 |
| **事故 / 停止** | **0 次 GPU 事故**：無 timeout、無 Engine reset（**26→26 全程**）、無 Oops、無 zombie、無 OOM；owner 容器 healthy=3 全程；GPU idle（0%）前後。**非 GPU 的雜訊**：我自己的 host-only helper `/tmp/p34build/tileplan`（檢查 plan_tile_grid 用）在非 tiled dims 時讀了空的 `overlaps` → 4 次 CPU segfault（dmesg `tileplan[...] segfault ... likely on CPU`，~05:50 CST，非 xe/非 GPU、reset 不上算）；helper 是純 host 程式，已說明，不影響任何 GPU 結果。 |
| **B70 狀態（結束）** | uptime 1 day 13:38 連續；dmesg `Engine reset` **26**（本階段 0 次新增）；Oops 0；zombie 0；healthy 3；GPU 0% / 415 MiB idle。`/tmp/xuan-xpu-p34`（work+build+data ~2.1 GB）、`/tmp/p34_logs`、`/tmp/p34build` **保留**供核對（報告 §6.9 有清理指令；phase 33 的 `/tmp/xuan-xpu-p33`、`/tmp/p33build` 也在，未動）。**沒有**改 owner venv/`~/h3-intel`/系統套件、沒有停/重啟 owner 容器、沒有 reboot/poweroff。**沒有 commit**。 |
| **交付物** | `XPU_PORT_PHASE34.md`（本檔）、`xpu/phase34/work/xpu-video-vae-encode/`（p34 樹）、`xpu/phase34/patches/p34_video_vae_encode_lifetime_free_tiling.patch`、`samples/p34_video_encode_gold/{scripts,logs}/`（scripts：`p34_gold_driver.cpp`、`p34_gold_compare.py`、`p34_gold_dump_input.py`、`run_gated_p34.sh`、`p14_gold.py`/`p14_build_data.py`/`p14_make_input.py`/`p14_compare.py` 副本、`p33_compare.py`；logs：`SUMMARY_p34_gold.txt`、`p34_logs_b70/`、`parity/`（輸出 bin、比較 JSON、gold digest）、`icpx_compile_audit.txt`、`cpu_tests_b70.log`、`b70_state_end.txt`、gold CPU 時間 log）。 |

---

## 1. Snapshot / patch / build

### 1.1 Snapshot 與 patch

- 起點：`xpu/phase33/work/xpu-video-vae-encode/`（報告 `XPU_PORT_PHASE33.md`）；B70 的 `/tmp/xuan-xpu-p33/work/xpu-video-vae-encode`
  與工作樹 `diff -rq` **IDENTICAL**（有拿來比對）。**沒動 bot-2**。
- 複製到 `xpu/phase34/work/xpu-video-vae-encode/` → 同步到 B70 `/tmp/xuan-xpu-p34/work/xpu-video-vae-encode/`。
- **p34 patch**（`xpu/phase34/patches/p34_video_vae_encode_lifetime_free_tiling.patch`，112 行、1 檔 `src/video_vae_encode_xpu.cpp`）：
  1. **per-layer lifetime free**（`free_ptr` lambda，模仿 phase-14 `TileCtx::free_ptr`）：
     - `t1`（norm1+silu，只被 conv1 讀）→ conv1 後 `free_ptr(t1)`；
     - `t2`（conv2 的 input）、block 的 input `cur`（residual）、`sc`（nin_shortcut 的輸出）→ 在 `res_add(t3, sc?sc:cur)` 之後 `free_ptr(t2); free_ptr(cur); if (sc) free_ptr(sc);`；
     - downsample：`run_conv` 後 `free_ptr(cur)`；
     - norm_out：`norm_in = cur`；gn_silu 後 `free_ptr(norm_in)`；conv_out 後 `free_ptr(cur)`；quant_conv 後 `free_ptr(cur)`。
     `gn_silu` 的 out 是新配置（不是 in-place），所以 `gn_silu(t2,…,t2)` 後 `t2` 被換成新 buffer，舊 buffer 仍在 bufs 中，最後由 res_add 後 `free_ptr(t2)` 釋放（或 `free_all()`）。
     安全性：單一 in-order queue，`sycl::free` 在已提交的 kernel 之後的 in-order 順序中完成（phase 14 同設計、已在 B70 驗過）。
  2. **`encode_video_f32` multi-frame 路徑改 tiled**：原本 `impl_->encode_tile_moments_device(clip_norm.data(), clip_len, height, width, chunk_moments, cc, ct, ch, cw, err)`；
     改為 `encode_fcn3d_direct_f32(clip_norm.data(), clip_len, height, width, /*input_is_neg1_1=*/false,
     /*use_spatial_tiling=*/true, /*apply_latent_norm=*/false, chunk_moments, cc, ct, ch, cw, err)`（`input_is_neg1_1=false` 表示 clip 已 normalize；
     `apply_latent_norm=false` 回傳 48-ch raw moments；tiled 路徑 = `plan_tile_grid` + feather blend，與 reference `MiniMaxH3VideoVAE.tiled_encode()` 和 phase-14 verified `encode_normalized_impl(..., tiling=true)` 同語意）。
     後面的 mean-half normalize、chunk concat、token_drop 不變（用回傳的 `ct`、`ch`、`cw`）。
     > **為什麼**：phase-29..33 的 `encode_video_f32` multi-frame 路徑是 untiled（直接 `encode_tile_moments_device`）；在 17×32/17×64 的時候剛好 <256 所以會走同一條；但 512×768 會是一個 untiled forward（3×17×512×768×4=53 MB input、conv_in 後 128×17×512×768×4=2.3 GB、block 內還有數個 2.3 GB buffer → 遠超 24 GiB）。而 `encode_fcn3d_direct_f32`（`--raw` 模式）本來就有 tiled 路徑（phase 33 的 gate 用的），所以 tiled + blend 的 code 在 phase 33 樹裡存在但 `encode_video_f32` 沒用到它。修後 17×272×256 / 17×512×768 / 39×512×768 / 17×1344×768 全部走 tiled 且 gold 對得上（§4）。
- 沒動：`sycl_kernels.{hpp,cpp}`、`onednn_conv3d.cpp`、`enc_planners.cpp`、`detail_safetensors.hpp`、`include/video_vae_encode_xpu.hpp`（=phase 33）；`tests/` 沒動（p33 的 92 + 50 測試不變）。

### 1.2 Build（B70，icpx 2026.2.1 / dnnl 2026.1.1）

- scalar build：`icpx -fsycl -O3 -std=c++20 -I include -I src -c sycl_kernels.cpp / enc_planners.cpp / video_vae_encode_xpu.cpp`（3 個 o）→ link `p34_gold_driver_scalar`、`smoke_video_encode_p34_scalar`。
- oneDNN build：**全部 4 個 TU 都加 `-DXPU_VAE_USE_ONEDNN=1`**（含 `video_vae_encode_xpu.cpp`），`onednn_conv3d.cpp` 另加 `-I /opt/intel/oneapi/dnnl/2026.1/include`；
  link `-L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,...` → `p34_gold_driver_onednn`、`smoke_video_encode_p34_onednn`。
- **坑（已修）**：第一次 oneDNN build 只把 `onednn_conv3d.cpp` 加了 define；`video_vae_encode_xpu.cpp` 沒加 → `launch_onednn_conv3d` 的 call 在 `#ifdef XPU_VAE_USE_ONEDNN` 內被編掉 → 那個「onednn」執行檔**默默跑 scalar**
  （17×64×64 1367.0 ms 與 scalar 1365.2 ms 相同；`nm -C video_vae_encode_xpu.o | grep launch_onednn` = 0 才抓到）。重編後
  17×64×64 warm **71.6 ms**（scalar 1364 ms）、17×32×32 warm **28.7 ms**（scalar 378 ms）→ fast path 生效。**第一版的 1367 ms「onednn」數字作廢**，不在下表。
- host CPU stub（g++ 13.3 `-std=c++20 -O2 -I tests/cpu_sycl`）：`p33_pad_tests` **92/0**、`p32_bounds_tests` **50/0**（與 phase 33 相同）；
  `shape_probe 17×64×64 → out[48,5,4,4] layers=46 max_wi=8,912,896`；`p32_chunk_probe 17×64×64 → launches 1645 / WI 156,760,992 / max_global 98,304 / over_cap 0`。
- 沒有 SPIR-V 工具 audit（module 無 nd_range / SLM；同 phase 33）；沒有開 F16/BF16（`XPU_VO_USE_VAE_FASTPATH` / `XPU_USE_XMX_KERNELS` 都沒編）。

---

## 2. Gold 的取得（owner ComfyUI，唯讀）

- `p14_gold.py`（phase 14 原檔，複製到 `samples/p34_video_encode_gold/scripts/`；只把 `FP32_CKPT` 字串改 `/tmp/xuan-xpu-p34/data/...`）：
  `from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE` + `comfy.ops.disable_weight_init`（真的 Conv3d autopad="causal_zero" / TemporalIsolatedGroupNorm）；
  `load_state_dict(sd, strict=False)`（只含非 decoder key）；`token_drop=3, clip_length=17, tokens_chunk_size=5`；權重 = owner `minimax_h3_video_vae_fp16.safetensors` 唯讀 cast f32。
  `encode` 模式：`run_encode()` → T>1 呼叫 vendor `encode_temporal`（chunk、last-frame pad、`_adaptive_encode`=tiled_encode、token_drop）→ `mean = chunk(moments,2)[0]` → `(mean−latents_mean)/latents_std`；
  npz 存 `latent`（[1,24,Tl,Hl,Wl] normalized）、`raw_moments`（[1,48,Tl,Hl,Wl]）、`x`（[1,3,T,H,W] −1..1 合成輸入，`synth_pixels(seed=1)`）、`time_s`。
- 和 phase 14 同一個 cli 用法：`cd /home/imbelliz/h3-intel/vendor/ComfyUI && PYTHONPATH=. ~/h3-intel/.venv-xpu/bin/python p14_gold.py encode <npz> --t T --h H --w W --seed 1`（owner venv 唯讀；沒寫 owner 樹；gold 是 CPU-only，沒碰 GPU）。
- **輸入對齊**：`p34_gold_dump_input.py <gold.npz> <out.f32>` 把 gold npz 的 `x[0]` 寫成 raw f32 [3,T,H,W] 給 XPU driver；每個 shape 都 `cmp` 過和 `p14_make_input.py` 的合成輸入 **bit-identical**（INPUT_IDENTICAL）。
- **沒有重用 phase 14 已保存的 gold**：phase 14 的 npz 在它 §7 清理 `/tmp/xuan-xpu-p14` 時已刪（B70 上沒有 `/tmp/xuan-xpu-p14`），我們全部重新產生。gold 時間：

| shape | gold CPU s | 指標（latent shape / absmax / finite） |
|---|---|---|
| 17×32×32 | **0.224** | [1,24,2,2,2]，absmax 3.4711，finite ✓ |
| 17×64×64 | **0.920** | [1,24,2,4,4]，absmax 4.6098，finite ✓ |
| 17×272×256 | **21.853** | [1,24,2,17,16]，absmax 3.3812，finite ✓ |
| 17×512×768 | **134.333** | [1,24,2,32,48]，absmax 5.0031，finite ✓（phase 14：132.0 s） |
| 39×512×768 | **407.699** | [1,24,12,32,48]，absmax 5.1536，finite ✓（phase 14：417.9 s） |
| 17×1344×768 | **306.630** | [1,24,2,84,48]，absmax 5.1778，finite ✓（phase 14：312.1 s） |

- gold 與 XPU 測試 **分開 process/時間**：gold 是 CPU-only，XPU driver 為單一 GPU process（單 in-order queue、單 handle、單 staged encoder）；兩者從不同時在 GPU 上。
  大 shape 的 gold（1344：5.1 min、39：6.8 min）在 CPU 背景跑時不做 GPU timing（GPU 量測是在 gold 完成後才做，或之前已完成）。
- gold npz 很大（1344：213 MB、39：189 MB、512：81 MB、272：14 MB），**不 copy 進工作樹**；工作樹只放：小 shape 的 npz（32：212 KB、64：846 KB）、所有 XPU 輸出 bin（合計 4.1 MB）、比較 JSON、gold digest JSON（`parity/gold_digest.json`：shape/absmax/mean/std/gold_time_s/first8）。B70 `/tmp/xuan-xpu-p34/data/` 保留全部 npz/輸入。

---

## 3. Driver 與安全閘門

- `samples/p34_video_encode_gold/scripts/p34_gold_driver.cpp`：`<ckpt> <in.f32> <t> <h> <w> <out.bin> [--reps=N] [--mode=video|moments] [--no-tiling]`；
  video 模式呼叫 **`encode_video_f32`**（= MiniMaxH3VideoVAE.encode 語意：chunk、token_drop、tiled blend、latent mean/std norm）；moments 模式呼叫 `encode_fcn3d_direct_f32(…,apply_latent_norm=false)`（raw 48-ch）。
  印 load/stage/plan_memory_bytes、每 rep wall ms、out shape、absmax、finite、nonzero、rep-vs-rep relL2/maxabs；寫 raw（`"c t h w\n"` header + f32）。
  單 process、單 `sycl::queue{gpu_selector_v, in_order}`、單 `VideoVaeEncoderXpu`、`stage()` 一次（一份 weights）；`release()` 後離開。
- `run_gated_p34.sh`：timeout + pre/post（xpu-smi GPU util/compute/mem/power、uptime、zombie 數、owner healthy 數、dmesg `Engine reset` 數 + Oops 數）；
  reset 增加 → rc 99 停手、zombie 增加 → rc 98 停手。**每個 GPU run 都經過它**（`OUTDIR=/tmp/p34_logs P34_TAG=... timeout ... bash run_gated_p34.sh <T> <cmd>`）。
- VRAM 峰值：`/tmp/p34_vram_poll.sh` 在背景以 5 Hz poll `xpu-smi stats`（`mem_poll_*.txt`，記每 sample 的 util/mem/power；表格的 VRAM peak 是 max `GPU Memory Used`）。
- `p34_gold_compare.py`：讀 XPU raw bin 與 gold npz 的 `latent`（video）或 `raw_moments`（moments），報告 shape/relL2/maxabs/finite/absmax/mean/std/cos/gold_time_s。
- 量前檢查：`sudo -n docker ps`（healthy=3）、`sudo -n xpu-smi stats -d 0`（GPU 0%、228–415 MiB）、dmesg reset 數、zombie、uptime；
  另有 `ss -ltn`（B70：22/3000/3999/8195/8787/8788/11434/15053 等 owner 服務的 listener，與 phase 33 相同的常駐服務；本階段沒開任何 listener，driver 不 bind port）。一次只跑一個 GPU 工作。

---

## 4. 結果

### 4.1 小 shape gold parity（真 weights；`encode_video_f32`，video mode，normalized 24ch latent 對 gold）

| # | shape | build | out | gold s | relL2 vs gold | maxabs | cos | finite | 2 reps determinism | wall ms (rep0/rep1) | dmesg reset | rc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 17×32×32 | scalar | [24,2,2,2] | 0.224 | **2.645e-6** | 2.04e-5 | 0.999999999997 | yes | bit-identical (0.0/0.0) | 381.1 / 378.2 | 26→26 | 0 |
| 2 | 17×32×32 | oneDNN | [24,2,2,2] | 0.224 | **1.786e-6** | 7.15e-6 | 0.999999999999 | yes | bit-identical | 265.1 / 28.7 | 26→26 | 0 |
| 3 | 17×64×64 | scalar | [24,2,4,4] | 0.920 | **9.153e-7** | 9.54e-6 | 0.9999999999996 | yes | bit-identical | 1365.2 / 1364.3 | 26→26 | 0 |
| 4 | 17×64×64 | oneDNN | [24,2,4,4] | 0.920 | **1.708e-6** | 8.11e-6 | 0.9999999999996 | yes | bit-identical | 331.4 / 71.6 | 26→26 | 0 |

- 全部走 `run_gated_p34.sh`（logs 在 `samples/p34_video_encode_gold/logs/p34_logs_b70/<build>_<shape>_*`）；每列 pre/post `zombie=0 healthy=3 reset_count=26 oops_count=0`。
- 「relL2 vs gold」= 我們 `encode_video_f32` 的 [24,Tl,Hl,Wl] normalized latent 對 gold `latent[0]`（同 shape）。gold 是 vendor `MiniMaxH3VideoVAE.encode()`（tiled_encode：17×32×32 只有 1 tile；17×64×64 1 tile）→ 我們 XPU 這裡也是 1 tile（<256）→ 對得上。
- absmax：scalar 17×32 3.471103 / gold 3.471104；17×64 4.609831 / gold 4.609828。
- **和 Phase 14 比**：phase 14 的 17×64×64 relL2 1.77e-6、maxabs 1.0e-5、gold 0.83 s — 同樣的「1 級」數字；本階段 9.15e-7（scalar）/1.71e-6（oneDNN）在同級。phase 14 的 17×128×128 4.35e-6、17×256×64 3.24e-6、17×64×256 5.64e-6 這幾個 shape 沒重測（可用 `p34_gold_driver` 直接補，見 §6）。
- 和 phase 33 的 torch oracle（p32_oracle.py 語意）比：17×32×32 scalar 1.46e-6 → 本階段 gold 2.645e-6（同一個 ckpt、同一個 input? **不同**：p32 oracle 用 `-2+4*frac((i*7+1)/101)` 輸入、gold 用 synth_pixels，所以兩個 relL2 不能直接比大小；但都是 1e-6 級）。gold parity 第一次成立。

### 4.2 較大 shape（真 weights，oneDNN，tiled + feather blend，`encode_video_f32` video mode）

| shape | tiles | out | gold s | relL2 vs gold | maxabs | finite | 2 reps bit-identical | wall ms (rep0/rep1) | VRAM peak MiB | reset | rc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 17×272×256 | 2 y-tiles (ov 240) | [24,2,17,16] | 21.853 | **2.439e-6** | 1.20e-4 | yes | yes | 2048.7 / 1708.1 | 415³ | 26→26 | 0 |
| 17×512×768 | 3 y × 4 x = 12 | [24,2,32,48] | 134.333 | **2.349e-6** | 1.39e-4 | yes | yes | 10585.5 / 10237.5 | **6,134** | 26→26 | 0 |
| 39×512×768 | 3 chunks × 12 | [24,12,32,48] | 407.699 | **2.488e-6** | 3.07e-4 | yes | yes | 31044.6 / 30744.2 | **5,948** | 26→26 | 0 |
| 17×1344×768 | 7 y × 4 x = 28 | [24,2,84,48] | 306.630 | **2.431e-6** | 2.54e-4 | yes | yes | 24282.2 / 23932.1 | **6,134** | 26→26 | 0 |

³ 17×272×256 沒有 poll（只 pre/post snapshot 415 MiB，前後相同）；其餘三個的 VRAM peak 是 poller 5 Hz 的 max `GPU Memory Used`（`mem_poll_*_onednn.txt`）。
- **tile plan**：`plan_tile_grid(512,768,256,64,16)` → y: starts [0,128,256]、lens [256,256,256]、ov [128,128]；x: starts [0,160,336,512]、lens [256,256,256,256]、ov [96,80,80] → 3×4=12 tiles。
  `plan_tile_grid(1344,768,…)` → y 7（starts [0,176,352,528,704,896,1088]、lens 256×7、ov [80,80,80,80,64,64,33]）、x 4 → 28 tiles。
  `17×272×256` → y: n=2 rem=176→rem_units=11→ov[0]=64+176=240、starts [0,16]、lens [256,256]；x 1 tile。
  （phase 14 報告寫「512×768 → y 2 × x 3 = 6 tiles」；planners 相同 → 實際是 12 tiles；報告那句應該是近似/筆誤。我們 12 tiles 的 tiled 結果 gold relL2 2.35e-6 驗證語意正確。）
- gold 輸入對齊：每個 shape 都 `cmp` 過 INPUT_IDENTICAL（synth input 檔 ≡ gold npz 的 x）。
- 39×512×768：3 chunks（17f ×2 + 5f→last-frame pad 到 17）→ total_mt=15 → token_drop 3 → kept 12；輸出 12 正確（5×3−3=12）。gold 同樣 [1,24,12,32,48]。
- 17×1344×768：out [24,2,84,48]（1344/16=84、768/16=48）。
- **與 Phase 14 同 shape 對比**（同一張 B70、f32、oneDNN、同 ckpt、gold CPU 時間幾乎一樣）：

| shape | XPU phase 14 s（timing_summary.json） | 本階段 s（rep0/rep1） | 相對 | gold phase 14 s | gold 本階段 s | phase 14 relL2 | 本階段 relL2 | phase 14 VRAM | 本階段 VRAM |
|---|---|---|---|---|---|---|---|---|---|
| 17×512×768 | 29.85 / 32.05 | **10.24–10.59** | **2.9× 快** | 132.0 | 134.3 | 5.68e-5 | **2.35e-6** | 8,397 MiB | **6,134 MiB** |
| 39×512×768 | 90.4 / 95.1 | **30.74–31.04** | **3.0× 快** | 417.9 | 407.7 | 6.13e-5 | **2.49e-6** | — | 5,948 MiB |
| 17×1344×768 | 70.3 / 71.4 / 74.0 | **23.93–24.28** | **2.9× 快** | 312.1 | 306.6 | 6.47e-5 | **2.43e-6** | 8,194 MiB | 6,134 MiB |
| 17×272×256 | （沒量） | 1.71–2.05 | — | 22.1 | 21.85 | 4.46e-5 | **2.44e-6** | — | — |
| 17×64×64 | 0.62 | oneDNN 0.33 cold / 71.6 ms warm；scalar 1.365 s | — | 0.83 | 0.92 | 1.77e-6 | 9.15e-7 (scalar) / 1.71e-6 (oneDNN) | — | — |

- **timing 為何比 phase 14 快 ~3×**：兩個樹不同的實作（phase 14 是原始 prototype；phase 29..33 樹是後續模組，很多地方改過：oneDNN 引擎快取/`make_stream`、plain layout 檢查、pad kernel 先做後 `q.wait()`、lifetime free 等）。小 shape 我們的 oneDNN warm 時間（17×64×64 71.6 ms）與 phase 33 的 oneDNN（71.4 ms）一致；phase 14 的 17×64×64「0.62 s」是它自己的定時（含 cold 初始化）。gold CPU 時間兩邊一致 → 這個比較基準本身沒問題。**Phase 14 的 29.85–32.05 s 是舊樹的數字，本階段量的是新樹（含 phase-31..33 fixes + p34 patch）。**
- **relL2 為何比 phase 14 低 ~25×**：phase 14 的 5.68e-5–6.47e-5 來自它自己的 tiled 實作（`encode_normalized_impl` 的 `blend_axis`、不同的 accumulation 順序與 tile 切法）；本階段用新的 tiled 路徑（`encode_fcn3d_direct_f32` 的 pass-1/pass-2 blend），與 gold 的 float 累加順序更接近（gold 是 CPU torch F.conv3d 的 MKL 累加；oneDNN 在 B70 上 blocked GEMM 的累加順序不同 → 2e-6 級已經很低，接近 f32 舍入極限）。
- **scalar 大 shape？** 沒跑（phase 14 的 naive scalar 512×768 是 472.6 s；本階段時間預算）。見 §6。
- **124×1344×768**（phase 14：XPU 563–589 s / gold 2658.6 s）：依 17×1344×768 的 24 s × 8 chunks ≈ 192 s，可跑但很長；**留待後續**（§6）。

### 4.3 deterministic / finite / 跨 process

- 每個 driver run 2 reps 在同一個 process 內 bit-identical（relL2_vs_rep0 = 0.0、maxabs_vs_rep0 = 0.0；表中每一列都是）。
- **跨 process**：17×512×768 oneDNN 再跑一次（xproc，`out_17x512x768_onednn_xproc.bin`，11619 ms）→ 與 `out_17x512x768_onednn_video.bin` **bit-identical（maxabs diff 0.0）**。
- finite=yes 全部；absmax 與 gold 對得上（§4.1 列）。
- 未做：與 phase 33 的 `P31_VDBG` 逐層對照（大 shape）；沒開 F16/BF16。

---

## 5. 事故 / 停止條件

- **0 次 GPU 事故**：本階段全部 GPU run 都是 rc=0、`dmesg Engine reset: before=26 after=26`、zombie=0、healthy=3、oops=0（每個 run 的 pre/post 在 `p34_logs_b70/`）。
  GPU util 0% before/after、power 回 59–61 W；VRAM 回 228–415 MiB。**沒有** timeout、Timedout job、Engine reset、xe coredump、Oops、zombie、OOM。**沒有**停手條件觸發。
- 停手規則（有寫進 `run_gated_p34.sh`）：reset 數增加 → rc 99、zombie → rc 98；都以 `dmesg | grep -c 'Engine reset'` / `ps -eo stat | grep -c '^Z'` 計數比較。
- **非 GPU 雜訊（要說明）**：我自己寫的 host-only helper `/tmp/p34build/tileplan`（印 `plan_tile_grid` 用）在非 tiled 的 dims（256×256、128×128）會讀空 `overlaps` 陣列 → **4 次 CPU segfault**
  （dmesg：`tileplan[1674744]… segfault at 0 … likely on CPU 17`，約 05:50 CST，uptime 133863–133866 s）。是純 host 程式、沒碰 SYCL/GPU，不是 xe 事件、reset 不上算（26→26），也不影響任何數字；只有我在做 dims 檢查時的一個 helper bug。
  沒有 core 檔殘留（apport）。之後改用 `/tmp/p34build/tp2` 修正的想法確認 plan 本身正確（planners 與 phase 14 相同、bounds 測試 50 pass）。
- 沒有重啟 owner 容器（`sudo -n docker ps` 一直 healthy=3）、沒有停/重啟系統服務、沒有 reboot/poweroff。

---

## 6. 限制 / 未做 / 下一步

1. **未做**：124×1344×768（phase 14：XPU 563–589 s、gold 2658.6 s）；依 17×1344×768 24 s × 8 chunks ≈ 190–200 s 可估，但 gold 44 min 太久 → 留後續（只用 17×1344×768 已 gold 驗過）。
2. **未做**：scalar 大 shape（512×768 scalar naive 估計 ~450 s；phase 14 的 naive 472 s）；本階段 scalar 只驗到 17×64×64（gold relL2 9.15e-7）。
3. **未做**：17×128×128、17×256×64、17×64×256 這幾個 phase 14 的 shape 沒重測 gold（小、gold <4 s，很容易補；預期 <5e-6）。
4. **未做**：`encode_fcn3d_direct_f32` raw moments（48-ch）對 gold `raw_moments` 的直接比較（本階段 driver 有 `--mode=moments`，但沒跑；video mode 的 parity 已經涵蓋 mean half 的 24 ch；raw moments 的 logvar half 未對金；phase 14 也只比 latent）。小 shape 可直接跑 `p34_gold_driver --mode=moments` 補。
5. **沒搬**：phase 33 §1.5 列的 `launch_add` fallback 尺寸檢查、`norm_in` host→device 直連 `q.memcpy` 改 pinned staging（contract 不一致仍存在；本階段用 17×512×768 證明這條路徑能跑，但嚴格說不符合「host→device 用 pinned staging」的規則；phase 14 的 `host_to_device` 用 pinned。**建議下一階段補**）。另 `encode_tile_moments_device` 的 input 是 host vector 直接 `q.memcpy`（DPC++ 接受 pageable host pointer → 其內部會 staging；非 USM 規則）。**這是 phase 33 遺留、非本階段新增。**
6. **沒做**：ASAN/UBSAN 重跑（phase 33 §6.3 建議）；沒做 SPIR-V audit；沒開 F16/BF16。
7. **沒做**：逐層（`P33_DBG_ABS`）大 shape 對照；沒做 decoder/audio/TE/sparse 等其他模組（不在範圍）。
8. **owner venv / `~/h3-intel` / 系統套件**沒改；owner 容器沒停/重啟；沒 reboot/poweroff；沒 commit；沒動 bot-2。
9. **B70 `/tmp`**：`/tmp/xuan-xpu-p34`（~2.1 GB，含 f32 ckpt 721 MB、gold npz 全部、輸入 f32、兩個 build、driver、scripts）、`/tmp/p34_logs`、`/tmp/p34build` **保留供核對**；
   要清：`ssh b70 'rm -rf /tmp/xuan-xpu-p34 /tmp/p34_logs /tmp/p34build /tmp/p34_vram_poll.sh /tmp/p34_tileplan.cpp /tmp/p34_tp2.cpp /tmp/onednn_conv3d.cpp.bak /tmp/onednn_dbg.txt'`。
   phase 33 的 `/tmp/xuan-xpu-p33`、`/tmp/p33build`、`/tmp/p33_logs_b70` 也在（未動）。
10. **下一階段建議**：
    - 124×1344×768 完整 gold parity（XPU 可估 ~200 s；gold CPU ~44 min，可背景跑）與 audio fast-path coverage；
    - phase-33 §6.3 的 ASAN/UBSAN 重跑（在 17×16×16 上）；
    - `norm_in` pinned staging 修正（§6.5）；
    - sparse perf3、TE 效能/mmap、standalone pipeline（本階段未動）；
    - 可把本階段的 gold parity driver/腳本接成 CI gate（p34 的 `p34_gold_driver` + `p34_gold_compare.py` 已可重現）。

---

## 7. 交付物（路徑）

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE34.md` | 本報告 |
| `xpu/phase34/work/xpu-video-vae-encode/` | phase 33 snapshot + p34 patch（lifetime free + encode_video_f32 tiling）；`tests/` 未改 |
| `xpu/phase34/patches/p34_video_vae_encode_lifetime_free_tiling.patch` | 112 行、1 檔（`src/video_vae_encode_xpu.cpp`）；對 phase33 snapshot `git apply --check -p1` PASS；套用後與 phase34 樹 `diff -rq` IDENTICAL |
| `samples/p34_video_encode_gold/scripts/p34_gold_driver.cpp` | gated gold-parity driver（`encode_video_f32` video mode / moments mode；2 reps determinism；印 out shape/absmax/finite/relL2_vs_rep0） |
| `samples/p34_video_encode_gold/scripts/p34_gold_compare.py` | XPU raw bin vs gold npz（latent 或 raw_moments）：relL2/maxabs/cos/finite/absmax/mean/std/gold_time_s |
| `samples/p34_video_encode_gold/scripts/p34_gold_dump_input.py` | 從 gold npz 的 `x[0]` 寫 XPU driver 的 raw f32 輸入（bit-identical 驗過） |
| `samples/p34_video_encode_gold/scripts/run_gated_p34.sh` | 安全閘門（timeout/pre-post xpu-smi/dmesg reset+oops/zombie/healthy；rc 99/98 停手） |
| `samples/p34_video_encode_gold/scripts/p14_gold.py` 等 | p14 gold 腳本副本（`FP32_CKPT` 路徑改 p34；owner ComfyUI 唯讀） |
| `samples/p34_video_encode_gold/logs/SUMMARY_p34_gold.txt` | 矩陣與數字摘要 |
| `samples/p34_video_encode_gold/logs/p34_logs_b70/` | 每個 gate 的 output/pre/post（scalar/oneDNN × 32/64；oneDNN × 272×256/512×768/39×512×768/1344×768；xproc；mem_poll_*；gold log） |
| `samples/p34_video_encode_gold/logs/parity/` | XPU 輸出 bin（32/64/272/512/39-512/1344、xproc）、小 shape gold npz（32/64）、比較 JSON（8 個）、gold_digest.json |
| `samples/p34_video_encode_gold/logs/icpx_compile_audit.txt` | 編譯 audit（scalar/oneDNN/TU define 坑/CPU stub 測試） |
| `samples/p34_video_encode_gold/logs/cpu_tests_b70.log` | p33_pad_tests 92/0、p32_bounds_tests 50/0 |
| `samples/p34_video_encode_gold/logs/b70_state_end.txt` | B70 結束狀態（uptime/reset 26/oops 0/GPU 0%/zombie 0/healthy 3） |

## 8. 一句話

**複製 phase-33 snapshot 到 `/tmp/xuan-xpu-p34`（沒 commit、沒動 bot-2），確認 phase 31/33 fixes 與 host tests（92+50）通過，用 owner ComfyUI vendor `MiniMaxH3VideoVAE.encode()` 產生 gold（17×32×32 0.22 s、17×64×64 0.92 s、17×512×768 134 s 等），
第一次做到 video VAE encode 真 weights 的 ComfyUI gold parity：小 shape scalar 9.15e-7–2.64e-6、oneDNN 1.71e-6–1.79e-6（全部 finite、bit-identical、reset 26→26），
較大 shape 17×512×768 10.24–10.59 s / 6,134 MiB / relL2 2.35e-6、39×512×768 30.74–31.04 s / 5,948 MiB / 2.49e-6、17×1344×768 23.93–24.28 s / 6,134 MiB / 2.43e-6（Phase 14 的 29.85–32.05 s / 8.4 GiB / 5.68e-5 等），
途中修了兩個實質問題（`encode_video_f32` multi-frame 沒 tiling → 改用 tiled+blend；補 per-layer lifetime free）並抓到 oneDNN build 少 `-DXPU_VAE_USE_ONEDNN` 會靜默跑 scalar 的坑；0 次 GPU 事故、reset 26→26、無 Oops/zombie/OOM，B70 開機/idle、owner 容器 healthy。**
