# samples/p14_vae_encode — Phase 14：B70 video VAE encode 原型驗證

此目錄是本階段（item 16）的樣本與數據。方法與指令見 `XPU_PORT_PHASE14.md`；code 在 `xpu/phase14/`。

## 檔案

| 檔 | 內容 |
|---|---|
| `parity_summary.json` | 各 shape 的 XPU（oneDNN 快路）輸出 vs vendor ComfyUI gold（CPU f32）的 relL2 / maxabs / cos / finite / gold 時間 |
| `timing_summary.json` | XPU oneDNN 快路 / XPU SYCL 參考 kernel / gold CPU 時間；VRAM peak；weights/plan bytes |

（B70 的 raw 輸出 `*.bin`、gold `*.npz`、input `.bin` 因體積大（1344×768 124f 的 input 1.5 GB）沒有放入工作樹，留在 B70 `/tmp/xuan-xpu-p14/data`；見 §7 清理。它們可由 §7 指令重建。）

## 關鍵數字（同 `parity_summary.json`）

| shape | XPU out | relL2 | maxabs | cos |
|---|---|---|---|---|
| 1×512×768 (keyframe, T=1) | [24,1,32,48] | 6.19e-5 | 5.46e-3 | 0.999999998 |
| 17×512×768 | [24,2,32,48] | 5.68e-5 | 5.55e-3 | 0.999999998 |
| 22×512×768 (17+5 pad/token_drop) | [24,7,32,48] | 6.19e-5 | 9.17e-3 | 0.999999998 |
| 39×512×768 | [24,12,32,48] | 6.13e-5 | 1.15e-2 | 0.999999998 |
| 17×272×256 (tiling 2 tiles) | [24,2,17,16] | 4.46e-5 | 1.43e-3 | 0.999999999 |
| 17×272×64 (tiling 2 tiles) | [24,2,17,4] | 8.95e-6 | 2.7e-4 | 1.000000000 |
| 17×1344×768 | [24,2,84,48] | 6.47e-5 | 9.8e-3 | 0.999999998 |
| 124×1344×768 (ref video, 8 chunks) | [24,37,84,48] | 7.09e-5 | 4.1e-2 | 0.999999997 |
| 17×64×64 | [24,2,4,4] | 1.77e-6 | 1.0e-5 | 1.000000000 |
| 1×64×64 | [24,1,4,4] | 1.45e-6 | 5.7e-6 | 1.000000000 |
| 17×128×128 | [24,2,8,8] | 4.35e-6 | 5.0e-5 | 1.000000000 |
| 17×256×64 | [24,2,16,4] | 3.24e-6 | 3.3e-5 | 1.000000000 |
| 17×64×256 | [24,2,4,16] | 5.64e-6 | 1.4e-4 | 1.000000000 |

## 逐層（17×64×64 vs gold layers）

`conv_in` relL2 1.8e-7；12 個 res block 輸出 1.4e-6–2.4e-6；`conv_out` 2.5e-6（target per-layer ≤3e-3 → 大幅達標）。

## 速度/記憶體（B70）

- oneDNN 快路：512×768 17f 29.85–32.05 s（SYCL 參考 kernel 472.6 s → 15.8×）；124×1344×768 563–589 s；1344×768 17f 70–74 s；1×512×768 2.8 s；17×64×64 0.62 s
- gold（vendor CPU f32）：512×768 17f 132 s；22f 266.6 s；39f 417.9 s；1×512×768 10.3 s；1344×768 17f 312.1 s；124f 2658.6 s
- device bytes：weights 721,351,744 B；plan_memory_bytes(17,256,256) 2.18 GB；VRAM peak 8.2–8.4 GiB（after lifetime free；before 18.5/18.8 GiB；皆 <24 GB）
