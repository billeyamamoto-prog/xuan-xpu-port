# samples/p15_vae_decode — Phase 15：B70 audio VAE（decode/encode）＋ video VAE decoder 驗證

此目錄是本階段（item 24）的樣本與數據。方法與指令見 `XPU_PORT_PHASE15.md`；code 在 `xpu/phase15/`。

## 檔案

| 檔 | 內容 |
|---|---|
| `parity_summary.json` | 各 case 的 XPU 輸出 vs vendor ComfyUI/torch gold（CPU f32）的 relL2 / maxabs / meanabs / finite / mean/std |
| `timing_summary.json` | XPU / gold 時間（audio decode/encode、video decode tile/512x768 39f/1344x768 124f）、VRAM peak、weights/plan bytes |
| `logs/p15_runs.log` | 樣本 driver 輸出摘要 |
| `p15_driver.cpp`、`p15_build.sh`、`p15_kunit.cpp`、`p15_*.py` | driver / build / kernel unit test / gold / compare / summarize（與 `xpu/phase15/` 相同） |

（B70 的 raw 輸出 `*.bin`、gold 檔、input `.bin` 體積大（512x768 39f 的 output 184 MB、1344x768 124f 744 MB），沒有放入工作樹，留在 B70 `/tmp/xuan-xpu-p15/data`；可由 §8 指令重建。）

## 關鍵數字

| case | XPU out | relL2 | maxabs |
|---|---|---|---|
| audio decode t=2 | [1,2,1600] | 1.33e-5 | 5.4e-5 |
| audio decode t=39 | [1,2,31200] | 1.66e-5 | 1.3e-4 |
| audio decode t=124 | [1,2,99200] | 1.71e-5 | 1.4e-4 |
| audio encode t=2 | [1,2,32,2] | 2.34e-6 | 4.9e-6 |
| audio encode t=124 | [1,2,32,124] | 4.02e-6 | 8.6e-6 |
| audio round-trip t=124 | [1,2,99200] | 3.1545e-2（=gold round-trip 0.0315447） | 7.64e-2 |
| video tile raw t=1 | [1,3,4,16,16] | 3.17e-4 | 1.1e-3 |
| video tile final t=1 | [1,3,4,16,16] | 1.54e-4 | 2.6e-4 |
| video full t=1 (still) | [1,3,1,16,16] | 1.12e-4 | 2.7e-4 |
| video full t=2 2x2 | [1,3,5,32,32] | 1.86e-4 | 4.4e-4 |
| video full t=2 20x4 (y tiling) | [1,3,5,320,64] | 1.78e-4 | 1.1e-3 |
| video full t=2 2x20 (x tiling) | [1,3,5,32,320] | 2.39e-4 | 9.4e-4 |
| video full t=2 20x20 (2x2) | [1,3,5,320,320] | 2.24e-4 | 1.2e-3 |
| video full t=2 32x48 (3x3) | [1,3,5,512,768] | 2.26e-4 | 1.8e-3 |
| video full t=2 2x48 (x 3 tiles) | [1,3,5,32,768] | 2.07e-4 | 1.1e-3 |
| video full t=12 2x2 (2 chunks) | [1,3,39,32,32] | 1.75e-4 | 1.1e-3 |
| video tile 512x768 t=7 (seq 1797) | [1,3,28,256,256] | 2.31e-4 | 1.3e-3 |
| **video full 39f 512x768** | [1,3,39,512,768] | **2.33e-4** | 1.57e-3 |
| **video full 124f 1344x768** | [1,3,124,1344,768] | **2.32e-4** | 1.92e-3 |

## 速度 / VRAM（詳 `timing_summary.json`）

- audio decode：t=39 0.21 s、t=124 0.60 s（gold CPU 2.2 / 3.2 s）；audio encode t=124 0.93 s。
- video：t=2 2x2 0.40 s（scalar fallback 16.15 s）；512x768 39f **366 s**（gold CPU wall 308 s）；1344x768 124f **2988.8 s（49.8 min）**（gold CPU 2693.7 s（44.9 min））。
- VRAM peak：512x768 39f 10.8 GiB；1344x768 124f 12.9–13.1 GiB；weights 9.69 GB（f32 upcast of f16 ckpt）；plan_workspace_bytes(12,32,48)=1.13 GB、(37,84,48)=1.45 GB。

## 重現

見 `XPU_PORT_PHASE15.md` §5.2 / §8（build：`p15_build.sh`；gold：`p15_gold_audio.py` / `p15_gold_video.py`，唯讀 vendor；compare：`p15_compare.py`；summarize：`p15_summarize.py`）。
