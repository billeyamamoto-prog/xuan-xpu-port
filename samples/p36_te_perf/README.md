# Phase 36 samples — Qwen3-VL TE perf profiling, real mmap, GEMM ILP fast path

工作樹 `xuan-xpu-port`（未 commit）。所有 GPU job 經 `scripts/run_gated_p36.sh`
（= Phase 26 gate；pre/post xpu-smi、reset/oops/zombie/healthy 計數；reset 增加 → rc 99 STOP、
zombie 增加 → rc 98 STOP；不重試）。一次一個 GPU process，單一 in-order queue、單一
device buffer（`plan_device_bytes(max_seq)`）。

## 檔案

| 路徑 | 內容 |
|---|---|
| `scripts/te_parity_p26.cpp` | 我們的 XPU driver（沿用 Phase 26；probe→plan→stage→encode→out.f32） |
| `scripts/run_gated_p36.sh` | 統一 gate（pre/post 安全快照） |
| `scripts/parity_p36.py` | relL2 / maxabs / corr / finite（vs gold npz；owner venv numpy 唯讀） |
| `scripts/probe_mmap_test.cpp` | CPU-only：mmap probe + FNV-64 spot hash（`TE_SPOT`）；`TE_NO_MMAP=1` 測 pread fallback |
| `scripts/rss_probe.cpp` | CPU-only：mmap 的 RSS 量測 |
| `scripts/xmx_i8_probe.cpp` | standalone：`uint8×uint8→sint32` joint_matrix GEMM probe（觸發 reset 的那個；見報告 §5） |
| `scripts/mon_vram.sh` | xpu-smi 1 s 取樣（VRAM peak）；沿用 Phase 26 |
| `logs/b70/` | 所有 gated run 的 pre/output/post + vrammon（p36_*）+ mmap/pread probe log |
| `logs/p36_incident_reset26_to_27.txt` | reset 事故記錄（dmesg 摘錄） |
| `results/parity_summary_p36.json` | 所有 relL2/maxabs/timing/VRAM 數字摘要 |
| `xpu/phase36/work/xpu-qwen3vl-encoder/` | phase36 樹（mmap + ILP GEMM + profiler） |
| `xpu/phase36/patches/p36_te_mmap_and_gemm_ilp.patch` | 對 phase26 樹的 patch（`git apply -p1` OK） |
| `XPU_PORT_PHASE36.md` | 完整報告 |

## 重現（B70，`/tmp/xuan-xpu-p36` 保留）

```bash
# source /opt/intel/oneapi/setvars.sh
# icpx -fsycl -O3 -std=c++20 -I snap/xpu-superbuild/common \
#   -I work/xpu-qwen3vl-encoder/include -I work/xpu-qwen3vl-encoder/src \
#   scripts/te_parity_p26.cpp work/.../src/qwen3vl_encoder_xpu.cpp \
#   work/.../src/sycl_kernels.cpp -o bins/te_parity_p36
OUTDIR=/tmp/xuan-xpu-p36/logs bash scripts/run_gated_p36.sh <label> 900 \
  ./bins/te_parity_p36 <te.safetensors> data/gold_tokens_s7.bin 7 data/gold_pos_s7.bin \
  data/out.f32 --max-seq 256
# 快路：TE_GEMM_MODE=ilp|vec|ilp2|coal|scalar ；剖面：TE_PROFILE=1
# mmap fallback：TE_NO_MMAP=1 ；payload spot：TE_SPOT=key:fnvhex[:,key:fnvhex]
/home/imbelliz/h3-intel/.venv-xpu/bin/python scripts/parity_p36.py data/out.f32 data/gold.npz
```

## 一句話

GEMM 占 encode 85.7%（profile）；real mmap 使 probe 21.8 s→0.006 s、host RSS peak
26.5 GB→8.6 MB、輸出 bit-identical；保 parity 的 GEMM ILP 使 S=7 3.47→1.28 s（2.7×）、
S=16 6.56→2.04 s、S=30 11.44→3.42 s，relL2 7.4e-6/4.7e-6/2.1e-6 vs gold；S=512/1024
finite、VRAM 25.06/25.49 GiB。XMX（joint_matrix int8）因 tile 尺寸組合不支援（B70 int8
只支援 M≤8/N=16/K=32）觸發 bcs engine reset 26→27，已停手、未接。
