# XPU 第三十七階段：video/audio VAE decoder fast-path 對 ComfyUI gold 的 parity 驗證（item 116）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 15:5x，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE36.md`（TE mmap/ILP，reset 27）、`XPU_PORT_PHASE29.md`（video BF16 fast path 124f、audio fast path 整合）、`XPU_PORT_PHASE28.md`（video decoder BF16 fast path）、`XPU_PORT_PHASE15.md`（gold 基礎設施、f32-vs-gold 2.33e-4/2.32e-4）

**本階段一句話**：用 Phase 15 的 gold 腳本（唯讀 owner ComfyUI、CPU f32、`torch.randn` seed 1 輸入）重新產生 **audio decode t=2/39/124** 與 **video decoder tile（t=7 h=16 w=16）＋ full（t=1/2 小 shape、5f 512×768、39f 512×768）** 的 gold；以此量測 **fast path 直接對 gold 的 relL2/maxabs**。結論：video decoder **fast-vs-gold = 2.48e-3（39f 512×768）、2.40e-3（5f 512×768）、2.74e-3（tile final）、2.48e-3 級**（base f32-vs-gold 2.31e-4/2.27e-4，與 Phase 15 的 2.33e-4 一致）；**Phase 29 的 1.25e-2 是「sin 輸入上的 fast-vs-f32-base」**（本階段重測 1.403e-2 ✓），不是 vs gold，也不是 gold 的輸入；在真 gold 輸入（randn）上 fast-vs-gold 只有 ~2.4e-3（≈10× f32 基準誤差，bf16 級、可接受）。Audio decode：base-vs-gold 與 Phase 15 完全相同（1.33e-5/1.66e-5/1.71e-5）；**Phase 29 的 4.57e-3/6.11e-3/3.55e-3 是 fast-vs-scalar、用 LCG synth 輸入**（重測 5.35e-3 ✓）；**同一個 fast path 換成 gold 輸入（torch.randn，denorm 後 max 10.4）→ fast-vs-gold 2.30e-2 / 1.44e-2 / 1.30e-2（Phase-29 樹）**——audio decode fast path 對 gold 的誤差（~1.3–2.3e-2）遠大於 Phase 29 報告的 1e-2 以下數字。另把 audio decode 的 convT1d 快路推廣到 **stride 5**（BigVGAN 前 2 個 stage）：op-level 對 scalar relL2 **2.87e-3（bf16 級、正確）**，並把 audio fastpath scratch 16→64 MiB（T=124 stride-5 stage-0 需要 ~17.2 MiB，原本會 fallback）；t=124 因此 2 個 stride-5 stage 也走 bf16（warm 0.552 s vs base 0.593 s，~7% 快），但 **fast-vs-gold 從 1.30e-2 變成 2.21e-2**，**建議 audio decode fast path 維持預設關閉**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 工作區** | 起點 `/tmp/xuan-xpu-p37` = `cp -a /tmp/xuan-xpu-p36`（100 MB；phase 36 snapshot，含 `work/`、`bins/`、`scripts/`、`hoststub/`、`snap/`；沒有動 phase36 目錄）。另有 `work/` 內放 Phase 29 的 `xpu-av-vd` 與 `xpu-vae-perf-opt`（= fast-path 版本）→ 本階段修改樹在 `xpu/phase37/work/{xpu-av-vd,xpu-vae-perf-opt}`；`work_p29/` 保留未改樹做對照；`tools/` = Phase 15 gold scripts（唯讀 vendor 呼叫）；`data/in` 輸入、`data/out` XPU 輸出、`data/gold_*` gold。**沒有動 bot-2、沒有 commit**。 |
| **patches（本階段 2 個）** | `xpu/phase37/patches/p37_vpo_convtranspose1d_stride.patch`（84 行）：perf-opt `conv_transpose1d_bf16` 加 **stride 參數**（預設 2；scatter primitive 的 dst 描述子改 `{stride, oL}`、key 加 stride）；`p37_av_vd_stride5_convt1d_scratch.patch`（64 行）：av-vd 的 `convt1d_bf16_bridge` 接受 stride∈{2,5}（`oFull=stride*(L-1)+Kw`）、`convT1d_plan` 依 stride 計算、`kAudioFpScratch` **16 MiB → 64 MiB**。兩個 patch 都相對 `xpu/phase29/work/`（diff -ruN）。 |
| **建置** | B70 oneAPI 2026.2.1 `icpx -fsycl -O3`（g++ hostless，本機無 g++）；`b70_p37_build.sh` → BUILD_P37（p37_vd_gold、smoke_audio_fastpath、smoke_vd_real、p37_op_check_s5）rc 0。 |
| **Gold 來源** | 重用 `xpu/phase15/p15_gold_video.py` / `p15_gold_audio.py`（唯讀 vendor ComfyUI，`--device cpu`，`~/h3-intel/.venv-xpu/bin/python`）；輸入 = Phase 15 的產生器（`torch.randn(..., generator seed=1)`）：video `[1,24,t,h,w]`、audio `[1,32,2,T]` comfy 格局；tile gold 也用同一個 randn 輸入（`--finalize` 另存）。**新跑的金標準**：audio t=2/39/124；video tile raw/final t=7 h=16 w=16、full t=1 h=1 w=1、t=2 h=2 w=2、t=2 h=32 w=48（5f 512×768）、**t=12 h=32 w=48（39f 512×768，gold CPU 約 5 分鐘，log 顯示 `gold decode: (1, 3, 39, 512, 768)`）**。沒有跑 124f gold（45 min CPU）。 |
| **Video decoder gold parity（直接 vs gold）** | **39f 512×768 full**：base 40.65 s、fast 34.15 s；**base-vs-gold 2.313e-4**（maxabs 1.91e-3，與 Phase 15 2.33e-4 一致）、**fast-vs-gold 2.483e-3**（maxabs 2.16e-2）、fast-vs-base 2.478e-3；nonfinite 0、[0,1]。**5f 512×768 (t=2)**：base-vs-gold 2.248e-4 / fast-vs-gold **2.398e-3**（maxabs 1.34e-2），fast 17.43 s、base 20.40 s。**tile t=7 h=16 w=16**：raw base-vs-gold 3.616e-4 / **fast-vs-gold 4.355e-3**（maxabs 0.0737）；final base 2.272e-4 / **fast-vs-gold 2.736e-3**（maxabs 0.0166）。**t=1 h=1 w=1**：base 7.97e-5 / fast 6.30e-4；**t=2 h=2 w=2**：base 1.59e-4 / fast 1.487e-3。**全部 finite、0 nonfinite；reset 27→27、oops 0→0、zombie 0→0、healthy 3、GPU 回 idle。** |
| **Video 快路誤差分析** | fast-vs-gold 的誤差 **完全來自 BF16 boundary**（fast-vs-base == fast-vs-gold 到 3 位有效：2.478e-3 vs 2.483e-3），不是語意/fallback/RMSNorm/LayerNorm/attention 對齊問題。BF16 boundary：per-block qkv/out/w1/w2 4 個 linear 的 **weight 預先轉 bf16 快取**（~4.83 GB）＋ **activation f32→bf16**、bf16 GEMM（f32 acc）→ 轉回 f32；attention_bf16 的 **Q/K/V bf16、S f32、online softmax f32、P bf16、PV f32 acc、out bf16→f32**；RMSNorm/RoPE/SwiGLU 仍 f32。誤差量級與 bf16 8-bit mantissa 單次捨入（2^-9≈2.0e-3）一致，經 36 層累積後仍 ~2.5e-3（沒有放大成大於單次捨入的倍數）。**Phase 29 的 1.253e-2 是 sin 輸入（`sin(0.007 i)*0.5`）上的 fast-vs-base**：本階段重測 **1.403e-2**（同一棵樹的 tile fast-vs-base）✓，顯著高於 randn gold 輸入的 2.4e-3——sin 的相干/低頻輸入讓 attention/SwiGLU 的 bf16 誤差被放大；Phase 29 的 1.25e-2 不能拿來當「fast-vs-gold」的估計。**驗證 layer 級別**：`P15_VID_DUMP` 可在 tile 上做逐 layer 對照（Phase 15 已做過 f32 級），本階段沒有再做（fast 級誤差已在 3e-3 級）。 |
| **決定 / 判定** | **video decoder fast path 精度可接受（PASS）**：fast-vs-gold 2.4–4.4e-3（單 tile raw 4.36e-3 最大），為 f32 基準 2.3e-4 的 ~10×，但仍是 bf16 級（≪ 5e-2 的 fail 門檻、也 ≪ 1.25e-2 的舊數字）；speed 仍 ~1.19× vs base（34.15 vs 40.65 s）。f32 基準（fast off）保持 Phase 15 的 2.3e-4 級與完全相同數字。 |
| **Audio decode gold parity** | base-vs-gold：**t=2 1.327e-5 / t=39 1.656e-5 / t=124 1.707e-5**（與 Phase 15 完全相同，maxabs 5.4e-5/1.32e-4/1.44e-4）。fast-vs-gold（**gold 輸入**，randn）：**Phase-29 樹** 2.302e-2 / 1.445e-2 / 1.303e-2；**p37 樹（含 stride-5 + 64MiB）** 2.447e-2 / 2.067e-2 / 2.207e-2（maxabs 0.1519）。**Phase 29 的 4.57e-3/6.11e-3/3.55e-3 是 fast-vs-scalar、用 LCG synth 輸入（amp 1.0、denorm 較小）**：本階段用同一支 `smoke_audio_fastpath` 重測 5.35e-3 ✓，並確認它以「xuan layout、LCG synth」輸入。**同一個 fast path 換成 gold 輸入（randn，denorm 值域到 10.4）後變 ~1.3–2.3e-2**（輸入相關：Snake 的 sin²(αx) 非線性放大 bf16 捨入）。**fast 沒有明顯加速**：warm 重複 3 次 t=2 0.026 vs 0.020 s、t=39 0.194 vs 0.204 s、t=124 0.552 vs 0.593 s（6.9%）；t=2 首次 cold 含 primitive 建立 ~1.6 s/3.8 s。**建議：audio decode fast path 維持預設關閉（`use_vae_fastpath=false` 預設）**，若要開需先解決精度/不穩定增益。 |
| **Audio coverage 改動** | perf-opt `conv_transpose1d_bf16` 加 **stride 參數**（預設 2，API 相容）；av-vd bridge 接受 **stride 5**（oFull=5(L-1)+Kw、crop [pad,pad+oL)、f32 bias 自己加）；`kAudioFpScratch` 16→64 MiB（t=124 stage-0 需 ~17.2 MiB）。**隔離 op check**（`p37_op_check_s5`）：stride 2 relL2 3.097e-3、stride 5 relL2 **2.744e-3–2.880e-3**（L=13/20/50/124/620 全部 ~2.87e-3，bf16 邊界；maxabs 1.16e-2–8.1e-2）→ **正確**。覆蓋結果：t=2/39 的 stride-5 stage 現在也走 bf16（t=39 之前 16MiB 時 stage0 就 fit，t=124 兩個 stride-5 stage 在 16MiB 下 fallback）；64MiB 後 t=124 的 2 個 stride-5 stage 也走 bf16。**效果：warm 快 7%（0.593→0.552 s），但 fast-vs-gold 從 1.30e-2 變 2.21e-2**；t=124 仍比另一樹的 fast-vs-gold 1.30e-2 差，故建議 **保留 scalar fallback**（stride 5 走 fast 只做「可行」證明，沒有收益）。 |
| **Timing / VRAM / determinism** | 39f 512×768 full：base 40.65 s、fast 34.15 s（Phase 28 的 39.79/33.15 s 相符）；**VRAM peak：base 11,031 MiB、fast 15,851 MiB ≈ 15.5 GiB（<24 GiB ✓）**（xpu-smi 1 s 取樣，見 `vrammon_39f_*.txt`）；workspace 1,127,993,600 B、weight_bytes 9,694,125,312。tile t=7 h=16 w=16：raw base 1.805 s / fast 1.505 s（Phase 29 的 2.865/1.533 s 因輸入/cold 差異），final base 1.791 s / fast 1.483 s。**Determinism**：同一 fast 重跑 **bit-identical**（`cmp`）、base 重跑 **bit-identical**；audio fast 重跑 bit-identical。**reset 27→27（每次 run）、oops 0、zombie 0、healthy 3**。 |
| **事故 / 停止** | **0 次 engine reset、0 Oops、0 zombie、0 segfault、0 OOM**；所有 GPU run 經 gated wrapper（`run_gated_p37.sh`：pre/post xpu-smi/dmesg/zombie/health；新增 reset 或 zombie 會 rc 99/98 停手）。曾有一次 **re-run 後 1.58-1.64 s 的 fast decode 慢速**（t=2/t=39 fast），是 **首次 oneDNN primitive 建立**（cold），warm（P37_REPEAT=3）回到 0.194–0.552 s/op；已用 warm 重測。**沒有** crash/timeout（所有 run 有 timeout）。**沒有碰 F16、沒有碰其他大模型、沒有動 owner venv/`~/h3-intel`/系統套件、沒有停/重啟容器、沒有 poweroff/reboot、沒有 commit**。 |
| **B70 狀態（結束）** | uptime 1 day 15:51（連續、無 reboot）、GPU Util **0%**、GPU Mem **228 MiB** idle、reset **27**（與 Phase 36 相同）、oops **0**、zombie **0**、healthy **3**、owner 容器 healthy；`/tmp/xuan-xpu-p37`（**956 MB**：~101 MB p36 snapshot + data 輸出/gold ~0.85 GB）**保留**供核對（§7 清理指令）。 |
| **交付物** | `XPU_PORT_PHASE37.md`（本檔）、`xpu/phase37/work/{xpu-av-vd,xpu-vae-perf-opt}`（modified trees）、`xpu/phase37/patches/{p37_vpo_convtranspose1d_stride.patch, p37_av_vd_stride5_convt1d_scratch.patch}`、`samples/p37_vae_decoder_parity/{scripts/, logs/b70/, results/parity_matrix.json}`。 |

---

## 1. 快照、來源與 patch

- 起點：`/tmp/xuan-xpu-p36`（Phase 36 snapshot，100 MB）→ `cp -a /tmp/xuan-xpu-p36 /tmp/xuan-xpu-p37`
  （沒有動 p36 目錄）。p37 內 `bins/`、`scripts/` 保留 p36 的 TE 內容，另新增：
  - `work/xpu-av-vd`、`work/xpu-vae-perf-opt` = **Phase 29 fast-path 樹**（`xpu/phase29/work/…`，
    `XPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1` 建置）；
  - `work_p29/` = 未改的 Phase 29 樹（同一份，用來對照 stride-5 改動前後）；
  - `tools/` = `p15_gold_video.py`、`p15_gold_audio.py`、`p15_common.py`、`p15_compare.py`（Phase 15，唯讀用 vendor ComfyUI）；
  - `scripts/` = `p37_vd_gold.cpp`（新 driver）、`p37_make_inputs.py`、`p37_compare.py`、
    `run_gated_p37.sh`（tag 化 gated wrapper）、`b70_p37_build.sh`、`b70_p37_run_audio.sh`、
    `p37_op_check_s5.cpp`（stride-5 隔離 check）、`mon_vram.sh`（p36 的 xpu-smi 1 s 取樣）；
  - `data/in`（14 個 randn/sin 輸入）、`data/out`（XPU 輸出）、`data/gold_*`（gold）。
- **Patch 1** `xpu/phase37/patches/p37_vpo_convtranspose1d_stride.patch`（相對 `xpu/phase29/work/xpu-vae-perf-opt`）：
  - `include/vae_perf_opt.hpp`：`conv_transpose1d_bf16(..., void* workspace, size_t workspace_bytes, int32_t stride = 2)`（尾端預設參數，既有 caller 相容）。
  - `src/vae_perf_opt.cpp`：`conv_transpose1d_onednn(..., int32_t stride = 2)`；dst 描述子
    `dims{L, Cout} strides{stride, oL}`（原本寫死 2）；primitive cache key 加 `stride`；
    `conv_transpose1d_bf16` 的定義加 `stride`、移除 `const int32_t stride = 2;` 寫死、檢查
    `stride > 0`、`out_L = (L-1)*stride + Kw`、傳 `stride` 給 onednn。
  - 語意：scatter 對每個 tap k 做一個 `{L,C}×{C,Cout}` matmul，寫入 `out[n, oc, i*stride + k]`；
    k=0 帶 bias（或外部 f32 bias）、k>0 用 `sum` post-op 累加（依 k 遞增順序，重疊位置正確）。
- **Patch 2** `xpu/phase37/patches/p37_av_vd_stride5_convt1d_scratch.patch`（相對 `xpu/phase29/work/xpu-av-vd`）：
  - `convt1d_bf16_bridge`：`if (stride != 2 && stride != 5) return false;`、
    `oFull = stride*(L-1) + kw`、`need = convT1d_plan(N,C,L,Cout,kw,stride) + N*Cout*oFull*4 + 2048`；
    呼叫 `mgr.conv_transpose1d_bf16(..., stride)`；padded 路徑的 crop `[pad, pad+oL)`、f32 bias 不變。
  - `Bf16AudioScratch::convT1d_plan(..., int32_t stride = 2)`：輸出 bf16 buffer 長度用
    `stride*(L-1)+Kw`。
  - `kAudioFpScratch` 16 MiB → **64 MiB**（註解：T=124 stride-5 stage-0 需 ~17.2 MiB）。
  - 沒有動 conv1d_bf16（關鍵字替換誤觸時已還原——見 §7 註記）。
- 所有 patch 皆 `diff -ruN` 對 phase29 樹；本階段 **沒有 commit**。

---

## 2. 建置（B70）

```bash
# /tmp/xuan-xpu-p37/scripts/b70_p37_build.sh
source /opt/intel/oneapi/setvars.sh
D=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++17 -I$W/include -I$W/src -c $W/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
     -I$W/include -I$W/src -I$V/include -I$D/include -c $W/src/av_vd_xpu.cpp -o av_vd_xpu.o
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 -I$V/include -I$D/include \
     -c $V/src/vae_perf_opt.cpp -o vae_perf_opt.o
# drivers: p37_vd_gold, smoke_audio_fastpath, smoke_vd_real（同上 link -ldnnl）
# op check: p37_op_check_s5.cpp（sycl_kernels.o + vae_perf_opt.o + av_vd_xpu.o）
```

`b70_p37_build.sh` → **BUILT_P37**；`p37_build_opcheck.sh` → **BUILT_OPCHECK**；
`p37_build_p29.sh`（未改 Phase 29 樹）→ **BUILT_P29DRV**（`build_p29/p37_vd_gold_p29` 用於對照）。
本機沒有 g++（只有 python3）；host build 只在 B70 用 icpx 做。

### 2.1 Driver 介面（`p37_vd_gold.cpp`）

```
p37_vd_gold video <ckpt> tile_raw|tile_final|full <in.bin> <out.bin> <t> <h> <w> <fast:0|1>
p37_vd_gold audio <ckpt> <in.bin> <out.bin> <t> <fast:0|1> [--comfy]
```

- 輸入格式 = Phase 15 raw（`"<dims>\n"` + f32）：video `[1,24,t_lat,h_lat,w_lat]`（normalized latent）、
  audio `[1,32,2,T]`（`--comfy`）或 `[1,2,32,T]`（xuan）。
- 輸出 = 相同 raw 格式；video full = `[1,3,frames,h*16,w*16]`（`decode()` 的 vendor tiled/temporal/finalize）；
  tile_raw = `decode_tile_raw`（raw、pre-ImageNet）、tile_final = `decode_chunk_final`；
  audio = `[1,2,T*800]`（clamp[-1,1]）。
- `P37_REPEAT=n`（env）：連續跑 n 次取 **最後一次** 的 decode 時間（warm steady-state），輸出仍是最後一次。
- 單 process、單 in-order queue、一次一個 decoder（weights 一次 staged）。
- `xpu-smi` 的 `GPU Memory Used` 只看 process exit 前最後一瞬；本階段用 `mon_vram.sh` 1 s 取樣 log 算 peak（§3.4）。

### 2.2 輸入與 gold 產生（B70）

- 輸入（`p37_make_inputs.py`，寫到 `data/in`）：
  - audio `audio_z_comfy_t{2,39,124}`：`torch.randn((1,32,2,t), generator seed=1)`（= Phase 15 gold 產生器的輸入）。
  - video `v_rn_t1_h1_w1`、`v_rn_t2_h2_w2`、`v_rn_t2_h32_w48`、`v_rn_t7_h16_w16`、`v_rn_t12_h32_w48`：
    `torch.randn((1,24,t,h,w), generator seed=1)`（= Phase 15 的產生器）。
  - `v_sin_t7_h16_w16`：`sin(0.007 i)*0.5`（Phase 28/29 `smoke_vd_real` 的輸入；給 legacy 1.25e-2 對照用）。
  - `audio_z_synth_xuan_t2`：LCG synth（Phase 29 `smoke_audio_fastpath` 的輸入，amp 1.0、xuan layout），用於重現 Phase 29 的 5e-3 級數字。
- gold（唯讀 vendor，`cd ~/h3-intel/vendor/ComfyUI`、`PYTHONPATH=.:/tmp/xuan-xpu-p37/tools`、`~/h3-intel/.venv-xpu/bin/python`）：
  - audio：`p15_gold_audio.py decode --latents data/in/audio_z_comfy_t<T>.bin --out data/gold_audio_t<T>.bin --layout comfy`（T=2/39/124；各 ~2–3 s）。
  - video tile：`p15_gold_video.py tile --z data/in/v_rn_t7_h16_w16.bin --out data/gold_v_tile_raw_t7_h16_w16.bin`（raw，`--finalize` 另存 final；各 ~5–10 s）。
  - video full：`p15_gold_video.py decode --z <in> --out <gold>`（t=1 h=1 w=1；t=2 h=2 w=2；t=2 h=32 w=48 → **5f 512×768**；**t=12 h=32 w=48 → 39f 512×768，gold CPU 約 5 分鐘**，輸出 `(1, 3, 39, 512, 768) finite True min 0.0000 max 1.0000 mean 0.3557`）。
  - **沒有跑 124f gold**（~45 min CPU，依任務指示，若已有 Phase 15 的 124f gold 才跑；Phase 15 的 124f gold 資料已刪，所以 124f 維持以 39f 結果與 Phase 15 的 f32 1.25e-2 為基準）。
  - gold 與 XPU decode **分開 process**（gold 全在 CPU、跑完才跑 GPU）；gold 期間 host RSS ~10.6 GB（`free` 可用 18 GB），所以 gold 進行時沒有跑 video GPU（audio GPU 只有 0.6 GB ckpt host、有跑）。

---

## 3. 結果 — video VAE decoder gold parity

所有數字都是 **XPU 輸出 vs gold**（relL2 / maxabs），除非標明 vs base。gold = ComfyUI CPU f32（唯讀）。
「base」= `use_vae_fastpath=false`（Phase 15 f32 路徑，oneDNN f32 GEMM + f32 attention）、
「fast」= `use_vae_fastpath=true`（BF16 linear + attention_bf16）。

### 3.1 Parity 矩陣（randn gold 輸入）

| case | xpu_shape | base-vs-gold relL2 | base maxabs | fast-vs-gold relL2 | fast maxabs | fast-vs-base relL2 | finite | base s | fast s | 判定 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| tile_raw t=7 h=16 w=16（seq 1797） | [1,3,28,256,256] | **3.616e-4** | 6.62e-3 | **4.355e-3** | 7.37e-2 | 4.340e-3 | ✓ | 1.805 | 1.505 | PASS |
| tile_final t=7 h=16 w=16 | [1,3,28,256,256] | **2.272e-4** | 1.489e-3 | **2.736e-3** | 1.657e-2 | 2.728e-3 | ✓ | 1.791 | 1.483 | PASS |
| full t=1 h=1 w=1（still） | [1,3,1,16,16] | **7.967e-5** | 1.98e-4 | **6.303e-4** | 1.803e-3 | 6.436e-4 | ✓ | 0.169 | 0.141 | PASS |
| full t=2 h=2 w=2 | [1,3,5,32,32] | **1.590e-4** | 5.41e-4 | **1.487e-3** | 3.708e-3 | 1.525e-3 | ✓ | 0.231 | 0.164 | PASS |
| full t=2 h=32 w=48（512×768, 5f） | [1,3,5,512,768] | **2.248e-4** | 2.198e-3 | **2.398e-3** | 1.336e-2 | 2.388e-3 | ✓ | 20.401 | 17.432 | PASS |
| **full t=12 h=32 w=48（39f 512×768）** | [1,3,39,512,768] | **2.313e-4** | 1.907e-3 | **2.483e-3** | 2.159e-2 | 2.478e-3 | ✓ | 40.654 | 34.145 | **PASS** |
| tile_raw t=7 h=16 w=16（sin 輸入，legacy） | [1,3,28,256,256] | —（無 gold） | — | — | — | **1.403e-2** | ✓ | 1.789 | 1.476 | 對照（≈ Phase 29 的 1.253e-2） |

- `nonfinite=0` 全部；full/tile_final 輸出 min 0.0000 / max 1.0000（finalize/clamp）；tile_raw 原始值域（randn：−5.236..6.684；sin：−1.740..2.108）。
- scratch 幾何：tile t=7 h=16 w=16 ws=781,938,944 B；full 39f ws=1,127,993,600 B；weight_bytes=9,694,125,312 B。
- **與 Phase 15 基準比較**：Phase 15 f32-vs-gold = **2.33e-4（39f full）/ 2.32e-4（124f full）**；本階段 base-vs-gold 39f = **2.313e-4**（同一級、同一個數字族，輸入不同但 seed 相同）；Phase 29 的 1.253e-2 是 sin 上的 fast-vs-base（本階段重測 1.403e-2，同一級）——**fast-vs-gold（randn）只有 2.4e-3 級，比 Phase 29 的數字小 ~5×**。
- **fast-vs-gold 的門檻判斷**：與 f32 基準的 2.3e-4 相比 10.7×，但仍是 BF16 級的單次捨入量（見 §3.2），且 ≈ 34 s vs 41 s（1.19×）；判定 **精度合理、可接受（PASS）**。若需更嚴的 parity，可把 fast 關掉用 base（2.3e-4）或另外評估混合精度（見 §8）。

### 3.2 快路誤差分析（BF16 boundary，非語意問題）

- **fast-vs-base == fast-vs-gold**（39f：2.478e-3 vs 2.483e-3；5f：2.388e-3 vs 2.398e-3；tile final：2.728e-3 vs 2.736e-3）
  → 差異**完全**來自 fast path 的 BF16 boundary，**不是** base 的 f32-vs-gold 差（2.3e-4）加上什麼別的；也**不是** fallback
  （`P15_VERBOSE=1`：tile fast run 只有 `vae fastpath taken (hit 1 M=1797 K=2048 N=6144)` 與
  `hit 100 M=1797 K=8192 N=2048`，沒有 `vae fastpath fallback` / `attention_bf16 fastpath fallback` 行）。
- **BF16 boundary 明細**（`xpu/phase37/work/xpu-av-vd/src/av_vd_xpu.cpp` 的 `gemm_nt_fp`/`decode_tile_core`，`xpu-vae-perf-opt` 的 `linear_bf16`/`attention_bf16`）：
  1. per-block `qkv`、`out`、`w1`、`w2` 的 **weight 在 `fastpath_prepare()` 一次轉 bf16 快取**（~4.83 GB，RNE）；**activation 每次 f32→bf16**；oneDNN bf16 GEMM（f32 acc）；輸出 bf16→f32。
  2. attention：**Q/K/V 由 f32→bf16**；`S = Q K^T`（bf16 in、f32 acc、scale 1/√64 內建）；online softmax 在 **f32**（m/l/acc f32）；**P（機率）轉 bf16**；`P V`（bf16、f32 acc）；out bf16→f32。
  3. 沒有變 bf16 的：RMSNorm（q/k norm 與 block norm）、3D split-half RoPE、SwiGLU act、residual add、norm_out LayerNorm、proj_out、x_embedder、post_quant_conv（f32）。
- **量級**：bf16 RNE 的相對捨入上限 2^-9 ≈ 1.95e-3；每一層的 4 個 GEMM 輸入（activation+weight）與 attention 的 Q/K/V/P 各有一次。36 層獨立累積的 rms 是 ~√36 × 單次 ≈ 1e-2 的上限；實測 **2.4e-3**（randn 輸入）與 **1.4e-2**（sin 輸入）都落在此範圍——前者幾乎等於單次捨入量級、後者接近最壞累積。**sin 輸入為何大 5–6×**：`sin(0.007 i)*0.5` 是相干/低頻 pattern，token 間高度相關，attention softmax 尖銳（P 集中在少數位置）＋ SwiGLU 閘門在單邊；bf16 P 的絕對捨入直接放大到 attention 輸出 → sin tile 的 maxabs 0.749 也遠大於 randn tile 的 0.074（同是 raw 輸出）。**所以 1.25e-2 的「fast-vs-base」數字是人工輸入的產物，不是模型在真 latent 上的誤差。**
- **沒有檢查到** RMSNorm/LayerNorm/attention/linear/conv 的語意對齊問題：fast 的輸出與 base 的差是純粹的數值雜訊（cos 0.9999969、meanabs 7.4e-4、maxabs 0.022），分佈無系統性；tile raw（seq 1797）與 full（tiled/temporal chunking）的相對誤差一致；小 shape（t=1/t=2）的 fast-vs-gold 0.6–1.5e-3 也一樣級距（深度效應；小輸出較少平均）。
- **Audio 的誤差**（§4.1）更大（1.3–2.3e-2），是音訊 VAE 的 Snake activation（`x + (1/α) sin²(αx)`，α 大）＋多個 convT1d/conv1d 的 bf16 邊界在 denorm 值域（std 1.986、max 10.4）上被非線性放大；與 video 相同，fast-vs-gold 隨輸入而異（synth 輸入 5.35e-3、randn 輸入 1.3–2.3e-2）。

### 3.3 快路誤差 vs Phase 15 / Phase 29 數字比較

| 指標 | 數字 | 來源 / 說明 |
|---|---:|---|
| Phase 15 f32-vs-gold 39f 512×768 | **2.33e-4** | Phase 15 §3.2；本階段 base-vs-gold 2.313e-4 吻合 ✓ |
| Phase 15 f32-vs-gold 124f 1344×768 | 2.32e-4 | Phase 15；本階段沒有重跑 124f gold |
| Phase 29 fast-vs-f32-base tile（sin 輸入） | **1.253e-2** | Phase 29 §2.1；本階段重測 **1.403e-2** ✓（同 order、同樹） |
| Phase 29 估算 fast-vs-gold（以 f32-base 為中介） | ≈1.25e-2 | **未直測**；本階段直測：randn 輸入 2.4e-3 級 |
| **本階段直測 fast-vs-gold 39f 512×768（randn）** | **2.483e-3**（maxabs 2.16e-2） | 直接 vs gold |
| 本階段直測 fast-vs-gold 5f 512×768 / tile final / tile raw | 2.398e-3 / 2.736e-3 / 4.355e-3 | 直接 vs gold |
| 相對：fast-vs-gold ÷ f32-vs-gold | ~10.7× | bf16 一次捨入量級（2^-9≈2e-3） |

### 3.4 Timing / VRAM / determinism

| 指標 | base（f32） | fast（BF16） | Phase 28 / 29 對照 |
|---|---:|---:|---:|
| 39f 512×768 full decode | **40.65 s** | **34.15 s**（1.19×） | 39.79 s / 33.15 s |
| 5f 512×768 full | 20.40 s | 17.43 s | — |
| tile t=7 h=16 w=16 raw | 1.805 s | 1.505 s | 1.742–2.865 s / 1.398–1.533 s（不同輸入/cold） |
| tile t=7 h=16 w=16 final | 1.791 s | 1.483 s | — |
| probe / stage | 5.51–5.75 s / 0.78–0.81 s | 同 | 5.5 s / 0.74–0.78 s |
| VRAM peak（xpu-smi 1 s 取樣） | 39f **11,031 MiB**（10.77 GiB）；5f 10,878 MiB | 39f **15,851 MiB**（15.48 GiB）；<24 GiB ✓ | Phase 29 124f 觀測 ~17.6 GiB |
| workspace / weight_bytes | 39f ws 1,127,993,600 B / 9,694,125,312 B | 同 | Phase 29 同 |
| determinism | 同版重跑 **bit-identical**（`cmp`） | 同版重跑 **bit-identical** | Phase 28/29 沒有逐 byte 驗 |
| reset / oops / zombie / healthy | 27→27 / 0 / 0 / 3 | 同 | Phase 36 reset 27 |

- VRAM 取樣檔：`samples/p37_vae_decoder_parity/logs/b70/vrammon_39f_base.txt`、`vrammon_39f_fast.txt`（每秒 mem_mib / util）。
  fast 的 15.48 GiB = 9.69 GB f32 weights + 4.83 GB bf16 cache + 1.13 GB ws + ~0.2 GB scratch/attention，與
  Phase 28/29 的估一致；< 24 GiB ✓。

---

## 4. Audio VAE decode fast-path gold parity（及可選覆蓋改動）

### 4.1 Gold parity 矩陣（audio decode）

gold = `MiniMaxH3AudioVAE.decode`（CPU f32，唯讀），輸入 `audio_z_comfy_t*`（torch.randn seed 1、comfy layout、經 `decode_comfy`）。
「p29 樹」= Phase 29 fast path（convT1d 只 stride 2；stride-5 stage 走 scalar fallback）；「p37 樹」= + stride 5 convT1d + 64 MiB scratch。

| T | base-vs-gold relL2 | base maxabs | fast-vs-gold（p29 樹） | fast-vs-gold（p37 樹） | fast maxabs（p37） | finite | base warm s | fast warm s（p37） | 判定 |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 2（wav 1,600） | **1.327e-5** | 5.38e-5 | 2.302e-2 | **2.447e-2** | 9.34e-2 | ✓ | 0.020 | 0.026 | PASS（fast 慢、誤差大） |
| 39（wav 31,200） | **1.656e-5** | 1.32e-4 | 1.445e-2 | **2.067e-2** | 1.04e-1 | ✓ | 0.204 | 0.194 | PASS |
| 124（wav 99,200） | **1.707e-5** | 1.44e-4 | 1.303e-2（16 MiB，stride-5 皆 fallback） | **2.207e-2**（64 MiB，stride-5 走 fast） | 1.52e-1 | ✓ | 0.593 | 0.552 | PASS |
| T=2 LCG synth（Phase 29 輸入，xuan） | — | — | fast-vs-base **5.354e-3**（重現 Phase 29 的 4.57e-3 級） | 同（fast-vs-base 5.354e-3） | 3.76e-3 | ✓ | 0.033 | 0.066 | 對于「synth 輸入」 |

- **base-vs-gold 與 Phase 15 完全相同**（1.327e-5 / 1.656e-5 / 1.707e-5、maxabs 5.38e-5 / 1.32e-4 / 1.44e-4）✓——gold 與輸入重建正確。
- **Phase 29 的 4.57e-3/6.11e-3/3.55e-3 是 fast-vs-scalar（不是 vs gold）且不是 gold 的輸入**：Phase 29 §3.3 的「base = scalar f32 path」＋其 `smoke_audio_fastpath` 用 LCG synth（xuan 格局、amp 1.0）→ 本階段重測 5.354e-3 ✓。
- 換成 gold 輸入（randn、denorm 後 std 1.986、範圍 −10.4..5.7）：**fast-vs-gold 變成 2.30e-2 / 1.44e-2 / 1.30e-2（p29 樹）**、**p37 樹 2.45e-2 / 2.07e-2 / 2.21e-2**。這是輸入相依的 bf16 放大（Snake 的 sin² 非線性；小值域 synth 的絕對誤差小）。
- 首次 cold fast（primitive 建立）decode 1.58–1.64 s（t=2/t=39）、3.76 s（t=124，64MiB）——**warm（P37_REPEAT=3）** 才是 0.026/0.194/0.552 s。
- 逐 stage dump（`P15_AUDIO_DUMP` 對 t=2）：fast vs base 的 relL2 從 `a_conv_pre` 1.84e-3（dec_in_proj fast）→ `a_ups1` 3.77e-3 → `a_stage1` 1.00e-2 → … → `a_wave` 2.45e-2（fast 誤差在 Snake/AMPBlock 非線性中被放大；不是某個 op 的錯）。
- **建議**：audio decode 的 fast path 維持 `use_vae_fastpath=false` 預設（更快（warm 快 0–7% 不穩定）、誤差 ~10× 大）；若要開，需教育使用者精度（~1–2e-2 vs gold），或改為只在 encode 用（Phase 29 的 encode 3.4× 是其增益來源）。

### 4.2 Audio fast-path coverage 改動（stride 5 convT1d）

- **背景**：BigVGAN decoder 的 7 個 upsample stage `stride = {5,5,2,2,2,2,2}`（`kRates`）、`Kw = {9,9,4,4,4,4,4}`，pad=(Kw−stride)/2（stride 5 → pad 2；stride 2 → pad 1）。Phase 29 的 perf-opt convT1d 寫死 stride 2，因此 2 個 stride-5 stage fallback scalar。
- **改動**（§1 patch）：perf-opt convT1d 平均化 stride（預設 2）；bridge 接受 stride ∈ {2,5}；scratch 16→64 MiB（t=124 stage-0 需要 ~17.2 MiB）。
- **隔離 op check**（`p37_op_check_s5`，gated）：對 scalar `launch_conv_transpose1d` 的 relL2：
  | case | oFull | relL2 vs scalar（bf16 邊界） | maxabs |
  |---|---:|---:|---:|
  | stride 2, kw 8, pad 3, L=5（Phase 29 case 形狀） | 16 | 3.097e-3 | 1.35e-2 |
  | stride 5, kw 9, pad 2, L=20 | 104 | 2.860e-3 | 4.79e-2 |
  | stride 5, kw 9, pad 2, L=13 | 69 | 2.745e-3 | 1.16e-2 |
  | stride 5, kw 9, pad 2, L=50（T=2 stage-1 實際形狀） | 254 | 2.876e-3 | 4.34e-2 |
  | stride 5, kw 9, pad 2, L=620（T=124 stage-1） | 3,104 | 2.868e-3 | 5.54e-2 |
  | stride 5, kw 9, pad 2, L=124（T=124 stage-0） | 624 | 2.880e-3 | 8.07e-2 |
  → **op 正確**（bf16 級，與 stride-2 的 3.1e-3 同級；maxabs 對應輸出絕對值大小）。reset 27→27。
- **覆蓋結果**：`P15_VERBOSE=1` 的 fallback 訊息：t=124 在 16 MiB 時 `audio convT1d fastpath fallback: `（stage-0 `C=1024, Cout=512, L=124, Kw=9, stride=5`，need≈17.2MiB > 16MiB）→ 64 MiB 後**沒有** fallback 訊息 → stride-5 stage 走 bf16（`conv_transpose1d_bf16` 的 stride 參數生效）。t=2/t=39 本來就 fit 16 MiB（t=2 的 stage-0 只需 ~13.5 MiB、t=39 stage-0 ~14.8 MiB）→ 16 MiB 時已經走 bf16（p37 樹的 t=2 2.44e-2 vs p29 樹 2.30e-2 的差別也來自此）。
- **效果**：t=124 warm fast 0.552 s vs base 0.593 s（**-6.9%**），t=39 0.194 vs 0.204（-4.9%），t=2 0.026 vs 0.020（+30%，慢）——**幾乎沒有 accel**；**fast-vs-gold 從 1.30e-2 變 2.21e-2**。因此**建議保留 scalar fallback 為預設**；stride-5 bridge 已可用（correct）但沒有開啟誘因（可以留著做覆蓋/bridge 的完整性，但提醒它讓誤差變大）。
- **scratch 議題**：16→64 MiB 只是把「「fallback」改成「走 fast 但更慢/更不準」」（t=124 沒有更快多少）；若真要加速 audio decode，需讓 conv1d 支援 pad>0（resblock 的 k=3/7/11 conv 都是 pad=(k−1)*d/2、c2 pad=kd/2，目前全 scalar）或改用其他 op（Snake/AMPBlock 的串聯才是主體）。

---

## 5. 安全、事故、停止

- **0 次 engine reset**（所有 run reset 27→27）、**0 Oops、0 zombie、0 segfault、0 OOM**；每次 GPU run 都經 `run_gated_p37.sh`（pre/post：xpu-smi util/mem/power、uptime、zombie、healthy、reset_count、oops_count；reset 增加 rc 99 / zombie 增加 rc 98 → 停手）。每次 run 都有 `timeout`（video 2400–2600 s、audio 120–600 s、op check 180 s）。
- 單 process、單 in-order queue、一次一個 GPU 工作；gold 在 CPU、與 XPU 分開 process（gold 期間 host RSS ~10.6 GB、可用的 18 GB → 不在 gold 進行時跑 video GPU；audio GPU 只有 ~0.6 GB host 有并行跑）。
- **時序事件（非事故）**：audio fast 第一跑的 cold primitive 建立（t=2 1.643 s、t=39 1.578 s、t=124 3.764 s）；已用 `P37_REPEAT=3` warm 重測並在 §4.1 標明 warm 數字。**t=39/t=124 fast 第一次（16 MiB）的輸出是「部分 fallback」的結果**，64 MiB 版是「全快路」——兩個數字都保留在表中（p29 樹 / p37 樹）以說明 delta 來源。
- **patch 還原註記**：第一次 Python 文字替換誤觸 `conv1d_bf16` 的定義簽名（把 stride 參數加到 conv1d 上）→ icpx 回報 out-of-line definition 不符；已還原 conv1d 簽名（patch 只動 conv_transpose1d），重建後 BUILD_P37 ✓。這只是 build 錯誤、沒有 GPU 影響。
- **B70 狀態（結束，08:31 UTC 量測）**：uptime 1 day 15:51（連續，**無 reboot/poweroff**）；GPU Util **0%**、GPU Memory **228 MiB**、power 59 W idle；**reset 27**（= Phase 36 的 27，本階段沒有新增）、**oops 0**、**zombie 0**、**healthy 3**、owner 容器 healthy；沒有殘留 p37/smoke/gold process；SSH 正常；host RAM avail 29 GiB。
- **沒有** F16、**沒有** 其他大模型、**沒有**動 owner venv / `~/h3-intel` / 系統套件、**沒有**停/重啟容器、**沒有**commit。

---

## 6. 下一步 / 剩餘工作

1. **TE XMX / oneDNN**：Phase 36 的 XMX probe 失敗（int8 joint_matrix 組合只有 `uint8/sint8×uint8/sint8→sint32, M≤8,N=16,K=32`）→ 用支援的 tile 或 bf16 joint_matrix 重試（先 host-ref、再 gated）；或 oneDNN matmul；S=512/1024 的真 weights gold。
2. **sparse b64 regression / 真 weights precision**：維持 Phase 30 R2（512 ms fallback）；真 weights 的 relL2 需量測。
3. **audio fast-path 更廣覆蓋**：conv1d 支援 pad>0（pre-pad）＋ convT1d stride 5 已做；但 decode 的瓶頸是 Snake/AMPBlock 的串聯，若要 audio decode 加速需更廣的 op coverage 或改變演算法；在達到「比 scalar 快」且「fast-vs-gold ≤ ~5e-3」之前，audio decode fast path 應維持預設關閉。
4. **standalone pipeline 整合**（xpu-pipeline conditioning，Phase 26 列項）。
5. **video decoder 124f gold 若未做**：本階段只做 39f gold（5 min CPU）；124f gold 需 ~45 min CPU（Phase 15 的 124f gold 資料已刪），若要做需排 time。
6. **video decoder fast-path 混合精度**（可選）：若要把 fast-vs-gold 壓回 ~2.3e-4 級，可考慮只讓 4 個 GEMM 走 bf16、attention 許 f32（attention 約 20% 時間）或 weight 保 f32；但現況 2.4e-3 已是 bf16 級、可接受。
7. **video decoder 剩餘 f32 op**（proj_out/x_embedder）的 bf16 覆蓋（Phase 29 列的 optional）——小 shape，不影響大局。
8. **audio encode fast path**：Phase 29 的 3.4×（T=2）仍有效，但本階段沒有重測 encode 的 gold（base 1.6e-5/3.8e-5、fast 1.57e-3/1.73e-3 是 Phase 31 舊數字）；如要再確認可跑 gold 對照。

---

## 7. 交付物與 B70 收尾

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE37.md` | 本報告 |
| `xpu/phase37/work/xpu-av-vd/` | Phase 29 av-vd + p37 改動（stride-5 bridge、scratch 64 MiB） |
| `xpu/phase37/work/xpu-vae-perf-opt/` | Phase 29 perf-opt + p37 改動（conv_transpose1d_bf16 stride 參數） |
| `xpu/phase37/patches/p37_vpo_convtranspose1d_stride.patch` | 84 行；相對 `xpu/phase29/work/xpu-vae-perf-opt` |
| `xpu/phase37/patches/p37_av_vd_stride5_convt1d_scratch.patch` | 64 行；相對 `xpu/phase29/work/xpu-av-vd` |
| `samples/p37_vae_decoder_parity/scripts/` | `p37_vd_gold.cpp`、`p37_make_inputs.py`、`p37_compare.py`、`p37_op_check_s5.cpp`、`b70_p37_build.sh`、`b70_p37_run_audio.sh`、`run_gated_p37.sh`、`p15_common.py` |
| `samples/p37_vae_decoder_parity/logs/b70/` | 所有 gated run 的 pre/output/post（`v_*`、`p37_op_check_s5*`、`vrammon_39f_{base,fast}.txt`、audio `_wrap_audio_*`） |
| `samples/p37_vae_decoder_parity/results/parity_matrix.json` | 上面矩陣的機器可讀版（video 7 cases、audio 4 cases） |
| B70 `/tmp/xuan-xpu-p37` | **保留**供核對（956 MB：~101 MB p36 snapshot + gold 39f 176MB、5f 22MB、tile gold 22MB×2、XPU 輸出 ~0.4 GB、dump 4MB…）。清理：`ssh b70 'rm -rf /tmp/xuan-xpu-p37'` |

- B70 已建立 `work/xpu-av-vd`、`work/xpu-vae-perf-opt`、`work_p29/…`、`build/`、`build_p29/`、`data/`、`logs/`、`tools/`、`scripts/`；沒有動 `/tmp/xuan-xpu-p36`。
- 沒有 commit、沒有動 bot-2、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、沒有 F16、沒有 poweroff/reboot。
