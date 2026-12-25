# Phase 26 samples — Qwen3-VL TE real-weights small-seq parity (safe preflight)

工作樹 `xuan-xpu-port`（未 commit）。所有 GPU job 都經 `scripts/run_gated_p26.sh`
（pre/post xpu-smi、dmesg Engine-reset 計數、zombie、healthy containers；reset 增加
→ rc 99 STOP、zombie 增加 → rc 98 STOP；不重試）。一次只跑一個 GPU process
（gold 或 ours，二選一），單一 in-order queue、單一 device buffer。

## 檔案

| 路徑 | 內容 |
|---|---|
| `scripts/te_gold_p26.py` | ComfyUI gold（owner venv `~/.venv-xpu/bin/python`，vendor ComfyUI 唯讀）：`comfy.sd.CLIP` + `MiniMaxH3TEModel`（qwen3vl_32b，50 層 int8 convrot）→ hidden after layer 50（fp32）→ npz |
| `scripts/te_parity_p26.cpp` | Our XPU driver：probe → plan_device_bytes（<28 GiB budget refuse）→ `sycl::malloc_device(plan)`（單一 buffer）→ `stage()`（一次權重 copy）→ `encode()` → `out.f32` / `.bf16`；`--max-seq`、`--stop-layer`（debug） |
| `scripts/run_gated_p26.sh` | 統一 gate（pre/post 安全快照 + stop 條件） |
| `scripts/mon_vram.sh` | xpu-smi 1s 取樣（peak VRAM 用） |
| `scripts/plan_dbg.cpp` | CPU-only：印 plan_device_bytes(64/256/1024/6144) |
| `scripts/probe_dbg.cpp` | CPU-only：open_and_probe 印 config |
| `results/gold.npz`（S=7）、`gold_s16.npz`、`gold_s30.npz` | gold：`hidden`(uint16 bf16) + `hidden_f32`(fp32) + `token_ids` + `prompt` + `meta` |
| `results/gold_l0.npz` | gold layer-0 中間值（ln_out / q_proj_out / q_after_qknorm_rope / l0_out）for debug |
| `results/out_s{7,16,30}.f32`、`out_s7_l0.f32` | 我們的 fp32 hidden [S,5120]（out.hidden_f32，gold 同格式）；l0 = layer-0 debug |
| `results/out_s7.bf16` | 我們的 bf16 hidden（xuan EncodeResult 格式；RNE of fp32） |
| `results/parity_summary.json` | relL2 / maxabs / corr / finite / rms / per-row |
| `logs/p26_*_{pre,output,post}.txt` | 每次 gated run（gold x3、ours s7/s16/s30、layer-0 debug 等） |
| `logs/vrammon_s16.txt`、`vrammon_s30.txt` | 1s 取樣；peak GPU Memory Used = **25,525 MiB = 24.93 GiB** |
| `xpu/phase26/work/xpu-qwen3vl-encoder/` | 修好的模組（= snapshot + patch，byte-exact） |
| `xpu/phase26/patches/p26_qwen3vl_encoder_gold_faithful.patch` | relative to `xpu/phase25/snapshot/xpu-qwen3vl-encoder/`；`git apply -p1` OK |
| `xpu/phase26/snapshot/` | phase25 snapshot + 套 patch 後的結果 |
| `XPU_PORT_PHASE26.md` | 完整報告 |

## 重現（B70，`/tmp/xuan-xpu-p26` 已在結束時清除）

```bash
# 同步 snapshot → /tmp/xuan-xpu-p26/snapshot（見報告 §1）
# build（icpx 2026.2.1, oneAPI 2026.2）
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -I /tmp/xuan-xpu-p26/snapshot/xpu-superbuild/common \
     -I /tmp/xuan-xpu-p26/work/include \
     te_parity_p26.cpp qwen3vl_encoder_xpu.cpp sycl_kernels.cpp -o te_parity_p26
# gold（xpu:0；owner venv 唯讀）
cd vendor/ComfyUI && ~/.venv-xpu/bin/python te_gold_p26.py --prompt "..." --out gold.npz
# ours
OUTDIR=logs bash run_gated_p26.sh p26_te_s7 900 ./te_parity_p26 <te.safetensors> gold_tokens.bin 7 gold_pos.bin out_s7.f32 --max-seq 256
```

## 結果（1 句話）

S=7 / 16 / 30 token 的 Qwen3-VL TE（50 層、真 int8 ConvRot 權重、hidden 5120）在
XPU 上 **全部 finite、無 reset（23→23）、VRAM peak 24.93 GiB（< 28 GiB）**；
與 ComfyUI gold（fp32）比：**relL2 7.85e-6 (S7) / 3.70e-6 (S16) / 1.34e-6 (S30)**，
maxabs 0.124 / 0.0566 / 0.0137（outlier 15889 的 7.8e-6 相對），corr ≈ 1.0。
最終 patch（std:: math 相容修正）重跑 S=7：relL2 8.333e-6、maxabs 0.1318（`logs/p26_te_s7_rerun_*`）。
`results/out_s7.f32` 是 G1 那次（relL2 7.845e-6）；rerun 的輸出未另存（數值同級）。

gated run 清單與 pre/post 快照：見 `logs/`（每次 `_pre`/`_output`/`_post`；每次 reset 23→23）。
