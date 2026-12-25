# XPU 第六十三階段：MLP kernel-4（`--mlp --R 1`）靜態檢查/修復 → build/ASan 預檢 → **唯一一次** native MLP+KV R=1 run **PASS**（MLP delta relL2 0.0 / cos 1.0，KV q/k/v 2.92e-3 / 2.85e-3 / 1.69e-3，gate failures=0，rc=0、resets 0→0、無事故）

日期：2026-12-25（CST 13:08–13:20；UTC 05:08–05:20）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p63`（**保留**）· `/tmp/xuan-xpu-p62` 未改（保留）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、g++ 13.3.0。**B70 新 boot baseline：engine_resets=0、Oops=0、OOM=0**（12:54 +08 主人重開之後；本階段全程 0→0）。

> **本階段結論（一句）**：MLP kernel-4（one-WG-per-row 平行版）靜態 review 冇語義 bug（C4 / ConvRot / quant / down GEMM / mr<0 / 偏移全對、SLM 72,704 B ≤ 131,072、WI 256 ≤ 98,304），只補了 4 個安全/健壯性修正（**M1** SLM-inclusive fail-closed cap → R=1；**M1b** fc1/fc2 layout guard；**M2** explicit event chaining；**M3** WG-parallel rowwise max 取代 lane-0 serial scan；**M4** 移除未用 d_fc1）。build native+ASan rc=0（0 errors、8 warnings）、ASan `--no-gpu --mlp` preflight rc=0 1.272 s、**唯一一次** native `--mlp --R 1 --dump-stages` run：**rc=0、wall 0.964 s、resets 0→0、gate failures=0**；**MLP delta relL2 0.000000e+00 / cos 1.00000000 / maxabs 0.0 / finite=1**（bit-exact 同 host ref；CPU replica 確認 kernel 語義輸出 nz 5376/5376、maxabs 4.32e3、同 ref relL2 0.0）、**KV q/k/v 同 Phase 62 完全一樣 PASS**（2.918395e-3 / 2.845299e-3 / 1.687424e-3）；VRAM peak 601 MiB、host avail min 28,700 MiB、GPU util 0%、power max 88 W；無 incident、無 zombie、owner healthy 3、無殘留 process。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **MLP kernel-4 靜態檢查** | `launch_fused_mlp_swiglu_tile` 係 **one-WG-per-row 平行版**（`nd_range<1>(R*256, 256)`、`wid = group_id`、`lid = local_id`；**唔係** bot-2 的 serial `nd_range<1>(R,1)` version）。**C4**：SwiGLU row materialized（gate/up GEMM，shared `ar`）→ ConvRot butterfly per `g` → rowwise max → `nearbyint` half-even clamp ±127 int8 → down GEMM → pure delta（`__hip_bfloat16`）。**偏移**：`w_gate = wfc1[0:ffn]`、`w_up = wfc1 + ffn*hidden`、`w_up_scale = wfc1.scale + ffn`、`w_down = wfc2`、`w_down_scale[c]`；`ar = act_i8 + wid*hidden`、`as = act_scale[wid]`。**mr<0**：prologue `if (mr < 0) { rowbuf=0; qi8=0; qscale=1; return; }`（同 host ref dst=0/qscale=1/qi8=0）。**SLM**：`unsigned char[72,704]` = `sw` f32[ffn] + `sq` i8[ffn] + `gbuf` f32[g]（無重疊；per-WG slab，唔係 R× per WG）。**WI**：R*256 = 256（R=1）≤ 98,304。**無語義 bug**。 |
| **Phase 63 修復（PHASE63-M1..M4）** | **M1**：wrapper fail-closed cap 由只查 WI 改為 **同時查 SLM**：`R * slm_per_wg > kMaxSlmBytes`（MLP 72,704 B/WG、prologue 23,552 B/WG）→ default dims **R=1 only**（SLM 累計 R=2 > 131,072）。**M1b**：`w.wfc1.N == 2*ffn && w.wfc1.K == hidden && w.wfc2.N == hidden && w.wfc2.K == ffn` else fail-closed（p62 樹係隱性信任）。**M2**：MLP wrapper 明示 `ev_prologue → ev_mlp` event 鏈（`ev_prologue.wait()` 後才 MLP；`ev_mlp.wait()` + `q.wait()` 後才 free），同 Phase-62 KV wrapper 的 USM-ordering contract。**M3**：p60 MLP kernel 的 `row_max` 係 **lane-0 serial scan 14,336 floats**（kernel 唯一 serial stage）→ 換成同 validated prologue pass-4 一樣的 `wg_max_reduce(item, gbuf, pmax)`（256 WI、SLM `gbuf`、lane0 持有 max、barrier 後 broadcast）；數值 same（max 同值集合）。**M4**：`d_fc1`（`R*2*ffn` bf16 = 1.6 MB at R=1）由 p60 起 allocate/free 但**冇用過**（kernel 自己做 fc1 GEMM）→ 移除；只留 `d_qi8`/`d_qscale`。 |
| **NIMNIM N1–N3 reconcile** | **absent in this tree**（同 Phase 62 結論）：N1 `wg_sum_reduce(nd_item<1>, T* s, T val)` 係 raw `T*`（冇 `reinterpret_cast<local_accessor>`）；N2 每個 WG 自己 slab（`slm(range<1>(slm_per_wg))`）；N3 MLP wrapper 的 `d_qi8/d_qscale` 係獨立 `sycl::malloc_device`，`q.wait()` 後 free；`delta_out` 冇被當 scratch。**NIMNIM `p60-parallel-base-fixes.patch` 唔套**。 |
| **default toggles／dense path** | 未改（只改 `detail_kernels` kernel body + `launch_fused_mlp_swiglu` wrapper）；`P10_USE_FUSED_*` default off、validated dense path bit-identical；host ref 未改；ABI/signatures 未改；hpp md5 不變 `742bd96e…`；harness md5 不變 `b2b8b51e…`。 |
| **R>1** | **唔跑**（依規則 R=1 小 case）；SLM cap 現在會 fail-closed 阻止 R≥2 at default dims（M1）。 |
| **build（icpx 2026.2.1）** | preflight（ASan -O0）rc=0、native（-O2 -g）rc=0；各 **0 errors、8 warnings**（全部 `local_accessor::get_pointer()` deprecated）；log md5 `46caab65…`（兩份相同）；preflight binary `b08e0b8e…`、native binary `90869aaf…`；src **`bb48427585d3c46a71292f6418812350`**、harness `b2b8b51e…`、hpp `742bd96e…`。 |
| **native = 真 native** | `nm … | grep -ci __asan` = **0**、`nm -D | grep -ci asan` = **0**、`ldd | grep -ci asan` = **0**、`strings | grep -ci DeviceSanitizer` = **0**；preflight `nm | grep -ci __asan` = **688**。 |
| **ASan `--no-gpu --mlp` preflight** | `timeout -k 30 --signal=INT 60 ./bin/xpu_p63_minharness_preflight --no-gpu --mlp` → **rc=0、wall 1.272001480 s**（budget 60 s）；`ref_kv ok=1 host_ms=153.455`、`ref_mlp ok=1 host_ms=306.279`、`SUMMARY: gate failures=0`；無 ASan error。 |
| **CPU replica（MLP 語義）** | `sim_p63_replica`（icpx -fsycl -O2，**無 queue/GPU**）：`ref_mlp ok=1`；REF delta nz 5376/5376 maxabs 4.32e3 l2 6.8558e4；REPLICA prologue qi8 nz 4707/5376 qscale 0.13148；swiglu nz 14336/14336 maxabs 1.0767e3；swq8 nz 14137/14336 row_max 281.5096 sc 2.216611；delta nz 5376/5376 maxabs 4.32e3；**REPLICA(kernel-4) vs ref relL2 0.000000e+00 maxabs 0.0 cos 1.0 finite=1 n=5376** → 解釋 GPU 的 relL2 0.0：係 bit-exact、唔係全零。 |
| **B70 baseline（run 前，05:12:59Z）** | resets **0**、oops **0**、oom **0**、zombies **0**、healthy **3**、GPU util 0%、GPU mem 228 MiB、avail **29,076 MiB**、`xpu-smi ps` No data、無殘留 xpu_p6*/minharness process；uptime 21 min。 |
| **單次 native `--mlp --R 1 --dump-stages` run（`minharness_mlp_p63`）** | `p63_run_minharness.sh minharness_mlp_p63 180`：`timeout -k 45 --signal=INT 180 bin/xpu_p63_minharness_native --mlp --R 1 --dump-stages`（單 process/queue/handle、無 ASAN_OPTIONS、`SYCL_PI_LEVEL0_TRACING=0`、0.5 s xpu-smi + host-mem monitor、before/after gate）。**rc=0、wall 0.964059062 s**（<< 180 s）。`fused_kv ok=1 err='' launches=3 wall_ms=282.772`、`fused_mlp ok=1 err='' launches=2 wall_ms=95.745`（2 個 launch：prologue 256 WI + MLP tile 256 WI，**全部 ≤98,304 WI**）。H2D 36.4 ms、memsets 0.6 ms、ref_kv 23.1 ms、ref_mlp 45.9 ms、D2H 0.2 ms、compare KV 1.3 ms、compare MLP 0.0 ms。pointer audit OK。**`SUMMARY: gate failures=0`**。 |
| **MLP 數字（fused vs host ref）** | **MLP delta relL2 0.000000e+00、maxabs 0.000000e+00、cos 1.00000000、finite=1、n=5376、gate=PASS**（bit-exact；replica 確認 kernel 輸出 nz 5376/5376 maxabs 4.32e3，唔係全零）。 |
| **KV 數字（fused vs host ref）** | 同 Phase 62 完全一樣（同一 source、同 run 內）：**q** relL2 **2.918395e-03** maxabs 1.5625e-02 cos 0.99999575 finite=1 n=7168 PASS；**k** relL2 **2.845299e-03** maxabs 1.7578e-02 cos 0.99999597 finite=1 n=458752 PASS；**v** relL2 **1.687424e-03** maxabs 1.5625e-02 cos 0.99999858 finite=1 n=458752 PASS。`RESULT R=1: kv[q k v] relL2 2.918395e-03 2.845299e-03 1.687424e-03 | mlp relL2 0.000000e+00 | model wall kv=282.8ms mlp=95.7ms ref_kv=23.1ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1`。 |
| **stage dump（`--dump-stages`）** | 同 Phase 62：q_out row0 nz=7168/7168 maxabs 3.757812e+00 l2 5.224576e+01（ref 3.753906/5.225355e+01）；k_out row_offset nz=7168/7168 maxabs 3.515625e+00 l2 5.277958e+01（ref 3.515625/5.279078e+01）；v_out row_offset nz=7168/7168 maxabs 5.406250e+00 l2 1.019569e+02（ref 5.414062/1.019586e+02）。 |
| **run 時 GPU/VRAM/host RAM** | 0.5 s monitor（3 個 RAW 樣本）：GPU util 0%（0.5 s 採樣冇捕捉到 ~380 ms burst；power max 88 W 顯示期間有 workload）；GPU mem 228 → 482 → 601 → 228；**peak 601 MiB**（<< 28 GiB）；power 58–88 W、temp 43°C；host avail：29,074 → 29,089 → 28,712 → **28,700（min）** → 28,937；gate before 29,076 → after 28,936。單 process。 |
| **事故/停止（run）** | **無 incident**：resets **0→0**、Oops **0**、OOM **0**、zombies **0**、healthy **3**、runtime 0.964 s << 180 s、dmesg 無新 Engine reset/Oops；`SUMMARY: gate failures=0` → **PASS**，唔需要停手。跑後（05:15:08Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU util 0%、mem 228 MiB、avail 29,085 MiB、無 xpu_p63/minharness/sim_p63 殘留。 |
| **收尾狀態** | B70 開機（uptime 21 min）、GPU idle 228 MiB、owner healthy 3。`/tmp/xuan-xpu-p63` 保留（`bin/`、`logs/`、`runs/minharness_mlp_p63/`、`p63_*.sh`、`src/`、`include/`、`sim_p63_replica*`）。`/tmp/xuan-xpu-p62` 未改。**未 commit**。 |
| **剩餘（Phase 64）** | **MLP now PASS** → 下一步：timing / chunk_rows（KV R≤4 by GEMM WI cap；**MLP SLM cap R=1 at default dims** → 要 row-tiling 才可 R>1；final modulate rows≤384；p10 預設 chunk_rows=8192 仍 fail-closed，需要 wrapper 內部 row-tiling）、tiling / fused A/B（P10_USE_FUSED_KV/MLP/FINAL default off，validated dense path bit-identical）、end-to-end vs omni、p50c/d/e、av-vd / video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19（owner 項）、phase51-integration.patch 對真 tree。**reset baseline 現為 0**（任何 0→1 立即停手）。 |

---

## 1. 背景 / 本階段目標（item 203）

- Phase 62 PASS（`XPU_PORT_PHASE62.md`、`xpu/phase62/patches/`、`samples/p62_minharness/`、B70 `/tmp/xuan-xpu-p62` 保留、未 commit）：root cause = `launch_fused_qkv_gemm_tile` launch geometry 只算 336/21504 outputs；修 chunked 1536-output launches（98,304 WI/launch × 14 chunks）+ active-predicate guard + explicit event chaining + in-order harness queue + `--dump-stages`；唯一一次 native KV-only R=1 run PASS：rc=0 wall 1.277 s、resets 0→0、healthy 3、VRAM peak 619 MiB、q/k/v relL2 2.918e-3/2.845e-3/1.687e-3、gate failures=0。
- 安全規則（不變 + 新增）：新 boot baseline **reset=0/Oops=0**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器；單 process/queue/handle；timeout INT 優先 + 45 s drain grace；VRAM<28GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤98,304 WI**。
- 本階段（照任務）：(1) MLP kernel-4（`--mlp --R 1`）靜態檢查：是否 one-WG-per-row/parallelized 最新版、C4/V gather/ConvRot/quant/down-GEMM pure delta/per-row AdaLN mr<0、SLM ≤131,072、WI cap ≤98,304（R=1）、event chain/in-order queue/active-predicate guard；有明顯 bug 就先靜態修/套 patch（記錄 diff）並 compile；MLP wrapper scratch/workspace（NIMNIM N3 delta_out/qi8/qscale race）；default toggles off/validated dense path bit-identical；不要把 `--mlp` 拉到 R>1；pointer audit/table offsets/weights view。(2) rebuild native+ASan（icpx，記錄 rc/errors/warnings/md5、native 0 ASan symbols、ASan preflight 688）；ASan `--no-gpu` preflight（timeout ≤60 s）rc=0；先跑 host path。(3) 一次 gated native MLP+KV R=1 run（新 tag；先 B70 baseline；harness/Phase62 script）。(4) 收尾 health；文件 `XPU_PORT_PHASE63.md`、patches `xpu/phase63/patches/`、logs/results `samples/p63_minharness/`；不 commit。

---

## 2. 靜態審核（MLP kernel-4 + wrapper）

### 2.1 檔案狀態（B70 `/tmp/xuan-xpu-p63`）

- `/tmp/xuan-xpu-p62`（保留）**未改**：`src/dit_perf_opt.cpp 977e243c…`、`src/xpu_p57_fused_small_test.cpp b2b8b51e…`、`include/.../dit_perf_opt.hpp 742bd96e…`、`bin/xpu_p62_minharness_{native,preflight}`（`df824cad…`/`a0b4e9b9…`）。
- `/tmp/xuan-xpu-p63` = `cp -a p62` 之後：`src/dit_perf_opt.cpp` 套 PHASE63-M1/M1b/M2/M3/M4 → `bb48427585d3c46a71292f6418812350`；harness / hpp 不變（`b2b8b51e…` / `742bd96e…`）。沒有改 bot-2/NIMNIM 原檔（唯讀）。
- 參考：`/tmp/bot2_perfopt_p56.tgz` 解到 `/tmp/p63_ref_bot2/`（bot-2 `xpu-dit-perf-opt` p56；**唯讀參考**，未改）：其 `launch_fused_mlp_swiglu_tile` 係 **serial `nd_range<1>(R, 1)`**（1 WI/row、無 WG 平行）— 我們的 tree 係 **P60 平行化之後** 的 one-WG-per-row 版（`nd_range<1>(R*256, 256)`），係最新版。
- `p59-kv-parity` NOTES（samples/p59_minharness、XPU_PORT_PHASE59/60/61/62.md）：N1/N2/N3 對本樹 absent（見 §2.5）；RC1（pre-ConvRot max）/RC2（V=K block）已修（Phase 60/62）。

### 2.2 MLP kernel-4 逐項檢查（p62 tree 行號）

| 項目 | 檢查結果 |
|---|---|
| 平行化 | `launch_fused_mlp_swiglu_tile`：`nd_range<1>(range<1>(R*wg_size), range<1>(wg_size))`，`wg_size = 256`，`wid = wg.get_group_id()[0]`、`lid = wg.get_local_id()[0]`；`if (wid >= R) return;`（R 行 × 256 WI → 永不觸發，且無 barrier 在此 return 之前 → 唔 divergent，同 prologue 的 `if (wid >= R) return;` 同 shape）。**one-WG-per-row**。 |
| C4 | step 1：gate/up GEMM（`wg_ = w_gate + k*hidden`、`wu = w_up + k*hidden`，shared `ar`）+ SwiGLU（`(gv/(1+exp(-gv)))*uv`）→ `sw[k]` SLM；step 2：ConvRot butterfly per `g`（`gbuf` scratch、`inv_sqrt_g`）直接寫返 `sw`；step 3：max；step 4：`nearbyint(sw/sc)` clamp ±127 → `sq[k]`；step 5：down GEMM（`wr = w_down + c*ffn`、`acc = Σ sq[k]*wr[k]`）→ `orow[c] = bf16((float)acc * sc * w_down_scale[c])`。**同 ref_mlp_swiglu 的 step 1–5 一一對應**（`ref` 用 `gemm_i8_reference` + `hadamard_convrot_f32` + `rowwise_quant_i8` + `silu_f32`；int64 acc、round-half-even、clamp ±127、scale=max/127）。 |
| 偏移/weights view | `w_gate = w.wfc1.weight`、`w_up = w.wfc1.weight + ffn*hidden`、`w_gate_scale = w.wfc1.scale`、`w_up_scale = w.wfc1.scale + ffn`、`w_down = w.wfc2.weight`、`w_down_scale = w.wfc2.scale`（harness: `d_dlw.wfc1 = {d_wfc1, d_sfc1, kFc1Combined=28672=2*ffn, h=5376}`、`d_dlw.wfc2 = {d_wfc2, d_sfc2, h, ffn}` ✓）。`ar = act_i8 + wid*hidden`、`as = act_scale[wid]`。 |
| mr<0 | prologue：`if (mr < 0) { for c: rowbuf[c]=0, qr[c]=0; if (lid==0) qscale[wid]=1.0f; return; }`（全部 WI 同一 branch → 唔 divergent）。MLP kernel 自身唔讀 `mod_row`（prologue 已消費），`x_residual` 參數 unused（pure delta：caller 才 apply gated residual）。 |
| SLM 大小 | `slm_per_wg = ffn*4 + ffn + g*4 = 57344 + 14336 + 1024 = **72,704 B** ≤ 131,072 ✓（per WG）；`sw = (float*)base`、`sq = (int8_t*)(sw + ffn)`、`gbuf = (float*)(sq + ffn)` — 無重疊。prologue `slm_per_wg = (256 + 5376 + 256)*4 = 23,552 B`。**累計** R 個 WG 時 `R * 72,704`：R=1 72,704 ✓、R=2 145,408 > 131,072 ✗ → **default dims R=1 only**（Phase 63 M1 fail-closed）。 |
| WI cap | `R*256 = 256`（R=1）≤ 98,304 ✓；prologue 亦 256；無其他 launch（`launch_fused_mlp_swiglu_tile` 內部冇 chunk loop——對比 GEMM 係 1 WG/output）。R≤384 by WI alone、但 SLM 先 cap R=1。 |
| event chain / in-order queue | p62 tree：MLP wrapper 只有 `q.wait()`（冇 explicit event；harness queue 自 p62 係 in-order）。**M2** 加 `ev_prologue`（prologue launch）→ `ev_prologue.wait()` → `ev_mlp`（MLP tile）→ `ev_mlp.wait()` + `q.wait()` → 才 free。 |
| active-predicate guard | 唔需要（唯一 early-return `if (wid >= R)` 永不觸發、無 barrier 在其前）。 |
| scratch / race | `d_qi8`、`d_qscale` 係獨立 `sycl::malloc_device`（唔 alias `delta_out`；**N3 absent**）；`q.wait()` 後 free。`d_fc1` 由 p60 起 allocate **冇用**（M4 移除）。prologue 寫 `d_qi8/d_qscale`，MLP tile 讀 → M2 event 鏈 + in-order queue。 |
| 其它 | `sycl::group_barrier(wg)` 在 step 1→2、ConvRot 每個 g0 內外、step 3（M3 的 max reduce 每個 stride 後 barrier）、step 4→5 之間；全部在 `if (wid < R)` 之後，冇 divergent。 |

### 2.3 Phase 63 修復（PHASE63-M1..M4）

diff 見 `xpu/phase63/patches/p63_dit_perf_opt_mlp_cap_slm_wgmax.patch`（`samples/p62_minharness/tree/dit_perf_opt.cpp` `977e243c…` → `samples/p63_minharness/tree/dit_perf_opt.cpp` `bb484275…`）。

1. **M1（SLM-inclusive fail-closed cap）**：wrapper 原本只查 `max(R*256, R*256) > 98304`。而 MLP kernel 的 SLM 係 **per WG**（× R 個 WG）——`R=2` 時累計 145,408 B > 131,072 B（單靠 WI cap 攔唔到）。Phase 63 改成同時查：
   - `slm_mlp = R * (ffn*4 + ffn + g*4)`（72,704 B @ default dims）
   - `slm_prologue = R * (256 + hidden + g) * 4`（23,552 B @ default dims）
   - `max(slm_mlp, slm_prologue) > kMaxSlmBytes` → fail-closed（message 報 SLM bytes；「reduce chunk_rows (R=1 @ default)」）。
   → default dims **R=1 only**；R>1 要 row-tiling（Phase 64）。
2. **M1b（fc1/fc2 layout guard）**：`w.wfc1.N == 2*ffn && w.wfc1.K == hidden && w.wfc2.N == hidden && w.wfc2.K == ffn`（及 >0）else fail-closed；p62 樹係隱性信任（一個 K/N 錯就讀歪 weights view 而冇 guard）。
3. **M2（explicit event chaining）**：MLP wrapper `sycl::event ev_prologue, ev_mlp; ev_prologue = launch_fused_prologue_tile(...); ev_prologue.wait(); ev_mlp = launch_fused_mlp_swiglu_tile(...); ev_prologue.wait(); ev_mlp.wait(); q.wait();`＋ free。同 Phase-62 KV wrapper 的 USM-ordering contract。
4. **M3（WG-parallel rowwise max）**：p60 MLP kernel 的 `row_max` 係 `if (lid == 0) { for (k=0..ffn) mmax = max(mmax, fabs(sw[k])); gbuf[0]=mmax; }` — **lane-0 serial scan 14,336 floats**（kernel 唯一 serial stage）。換成：
   ```cpp
   float pmax = 0.0f;
   for (int32_t k = lid; k < ffn; k += wg_size) { float m = fabs(sw[k]); if (m > pmax) pmax = m; }
   (void)wg_max_reduce(item, gbuf, pmax);  // lane0 holds the max in gbuf[0]
   sycl::group_barrier(wg);
   const float row_max = gbuf[0];
   ```
   （同 validated prologue pass-4 的 `wg_max_reduce`；max 係 same value set → 數值 same；唔影響 quant/scale。） 
5. **M4（remove dead d_fc1）**：`d_fc1`（R*2*ffn bf16 = 1.6 MB at R=1）由 p60 起 allocate/free 但冇用過 → 移除；只留 `d_qi8`/`d_qscale`（少 1.6 MB＋1 個 malloc/free）。

### 2.4 沒有改的（必要時列明）

- host reference（`ref_mlp_swiglu` / `ref_kv_projection`）未改。
- validated dense path / default toggles（`P10_USE_FUSED_*` default off）未改。
- ABI / signatures 未改；`include/xpu_dit_perf_opt/dit_perf_opt.hpp` md5 不變 `742bd96e…`；harness `src/xpu_p57_fused_small_test.cpp` md5 不變 `b2b8b51e…`。
- bot-2 / NIMNIM 原檔唯讀未改；`/tmp/xuan-xpu-p62` 未改。

### 2.5 NIMNIM N1–N3 / p60-parallel-base-fixes.patch reconcile

| item | 本樹？ |
|---|---|
| N1 `reinterpret_cast<local_accessor>` in `wg_sum_reduce` | **absent** — `wg_sum_reduce(nd_item<1> item, T* s, T val)` raw `T*`；call sites pass `reduce`；`wg_max_reduce` 同樣 raw `float*`。 |
| N2 SLM allocated R× per WG | **absent** — prologue `slm(range<1>(slm_per_wg))`、MLP `slm(range<1>(slm_per_wg))`（unsigned char 72,704 B）、final modulate `slm(range<1>(wg_size))` — 每個 WG 自己一個 slab。 |
| N3 MLP wrapper aliases `delta_out` as scratch | **absent** — `d_qi8`/`d_qscale` 係獨立 `sycl::malloc_device`，`q.wait()` 後 free；`delta_out` 只由 MLP kernel 寫。 |
| RC1 (pre-ConvRot row_max) | 已修（prologue pass 4 max 在 pass 3 ConvRot 之後）。 |
| RC2 (V sources K block) | 已修（kernel-3 `vrow = qrow + 2*inner`, `vrow[d]`）。 |

→ `p60-parallel-base-fixes.patch` **唔套**（base 不同；本樹已等價修好）。

---

## 3. build / ASan 預檢 / CPU replica / B70 baseline

### 3.1 build（icpx 2026.2.1）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p63_minharness_preflight` → **rc=0、0 errors、8 warnings**（全部 `'get_pointer' is deprecated … use get_multi_ptr()`）；log `logs/minharness_preflight_build.log`（`46caab65…`）。 |
| native build | 同命令去 sanitizer、改 `-O2 -g`、`-o bin/xpu_p63_minharness_native` → **rc=0、0 errors、8 warnings**；log `46caab65…`（同 preflight log 相同，因為 warnings 一樣）。 |
| 工具鏈 | icpx 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5 | preflight **`b08e0b8ecc649c1ce4e135f7cb48c0d9`**、native **`90869aafc8bb5c9d52db681b71dab841`**；src **`bb48427585d3c46a71292f6418812350`**、harness `b2b8b51e…`、hpp `742bd96e…`。 |
| 模式確認（native 非 ASan） | native：`nm | grep -ci __asan` = **0**、`nm -D | grep -ci asan` = **0**、`ldd | grep -ci asan` = **0**、`strings | grep -ci DeviceSanitizer` = **0**；preflight `nm | grep -ci __asan` = **688**。 |

### 3.2 ASan `--no-gpu --mlp` preflight（runtime；timeout ≤60 s）

`ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1" timeout -k 30 --signal=INT 60 ./bin/xpu_p63_minharness_preflight --no-gpu --mlp > logs/preflight_nogpu.log 2>&1`

```
rc=0 wall_s=1.272001480
[harness] asan_build=1 no_gpu=1 run_mlp=1 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 153.5 ms
ref_kv(h_dlw) ok=1 err='' host_ms=153.455
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 306.3 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=306.279
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```

- **rc=0、wall 1.272 s**（budget 60 s）；無 ASan error/warning；`--mlp` 令 host ref_mlp 都跑（host path 驗證：pointer audit、weights view、shape 299–350 行；`run_mlp=1`）。log `logs/preflight_nogpu.log`（`66db3ac1…`）。
- 冇在 `--no-gpu` 模式呼叫 GPU wrapper（harness 設計：`--no-gpu` 只跑 host ref + pointer audit，唔建 queue）；MLP wrapper 的 M1 cap / M1b layout guard 係 compile 後 host 側 if 判斷，沒有獨立 host test 呼叫；但 `--mlp --R 1` 在 GPU 上 true path 已跑（`fused_mlp ok=1`）。

### 3.3 CPU replica（MLP 語義；**無 queue/GPU**）

- 新增 `samples/p63_minharness/sim_p63_replica.cpp`（`icpx -fsycl -O2 -std=c++20 -I include -I include/xpu_dit_perf_opt -I src sim_p63_replica.cpp src/dit_perf_opt.cpp -o sim_p63_replica`，build rc=0、4 warnings `get_pointer` deprecated；**只在 CPU 跑，無 GPU**）。刻意**唔用** queue、唔碰 GPU。
- 輸出（`logs/sim_p63_replica.log`）：
  ```
  ref_mlp ok=1 err=''
  REF delta nz=5376/5376 maxabs=4.320000e+03 l2=6.855844e+04
  REPLICA prologue qi8 nz=4707/5376 qscale=1.314800e-01
  REPLICA swiglu nz=14336/14336 maxabs=1.076683e+03
  REPLICA swq8 nz=14137/14336 row_max=2.815096e+02 sc=2.216611e+00
  REPLICA delta nz=5376/5376 maxabs=4.320000e+03
  REPLICA(kernel-4) vs ref_mlp                 relL2=0.000000e+00 maxabs=0.000000e+00 cos=1.00000000 finite=1 n=5376
  ```
- **解釋**：kernel-4 的 scalar 語義（prologue → gate/up GEMM+SwiGLU → ConvRot → WG max → nearbyint quant → down GEMM → bf16）**逐 bit 等於** host ref（relL2 0.0、maxabs 0.0、nz=5376/5376、maxabs=4320 ≠ 0）→ 所以 GPU 的 MLP delta relL2 0.0 / cos 1.0 係 **bit-exact 真 match**，唔係「兩邊都係零」的假 PASS。
- replica 的 `swiglu maxabs 1076.68`、`row_max 281.51`、`sc 2.2166`、`qscale 0.13148`、`qi8 nz 4707/5376` 都係合理值（唔係零、唔係 NaN）。

### 3.4 B70 baseline（run 前，05:12:59Z；新 boot）

- `engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`；GPU util **0%**；GPU mem **228 MiB**；`xpu-smi ps` No data；avail **29,076 MiB**；uptime 21 min；無殘留 xpu_p6*/minharness 或 sim_p63 process。**新 boot baseline = 0**。

---

## 4. 唯一一次 native `--mlp --R 1 --dump-stages` run（`minharness_mlp_p63`）

### 4.1 執行（05:13:00–05:13:02Z；**唯一一次**）

`bash ./p63_run_minharness.sh minharness_mlp_p63 180`（`/tmp/xuan-xpu-p63`；0.5 s monitor、before/after gate、`timeout -k 45 --signal=INT 180`、單 process/queue/handle、無 ASan、無 model 載入；`SYCL_PI_LEVEL0_TRACING=0`）。跑 `timeout -k 45 --signal=INT 180 .../bin/xpu_p63_minharness_native --mlp --R 1 --dump-stages`。

- env_snapshot：bin md5 `90869aaf…`、module `bb484275…`、hpp `742bd96e…`、harness `b2b8b51e…`、`icpx 2026.2.1`、g++ 13.3.0、`ASAN_OPTIONS=<unset>`。
- run dir：`runs/minharness_mlp_p63/{harness.log, gate.log, mon.log, host_mem.log, rc.txt, wall.txt, env_snapshot.txt}`。

`harness.log`（rc=**0**、wall 0.964059062 s；全部 unbuffered；原文，未節略）：

```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 23.1 ms
ref_kv(h_dlw) ok=1 err='' host_ms=23.081
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 45.9 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=45.914
[STAGE] H2D copies BEGIN (budget 10000 ms)
[STAGE] H2D copies END 36.4 ms
[STAGE] device memsets BEGIN (budget 2000 ms)
[STAGE] device memsets END 0.6 ms
pointer audit OK: host dlw=0x7ffe34c80e08 device dlw=0x7ffe34c80be8 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms)
[STAGE] fused_kv device END 282.8 ms
fused_kv ok=1 err='' launches=3 wall_ms=282.772
[STAGE] D2H q/k/v BEGIN (budget 5000 ms)
[STAGE] D2H q/k/v END 0.2 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.757812e+00 l2=5.224576e+01
STAGE k_out row_offset nz=7168/7168 maxabs=3.515625e+00 l2=5.277958e+01
STAGE v_out row_offset nz=7168/7168 maxabs=5.406250e+00 l2=1.019569e+02
STAGE ref q row0 nz=7168/7168 maxabs=3.753906e+00 l2=5.225355e+01
STAGE ref k row_offset nz=7168/7168 maxabs=3.515625e+00 l2=5.279078e+01
STAGE ref v row_offset nz=7168/7168 maxabs=5.414062e+00 l2=1.019586e+02
[STAGE] compare KV BEGIN (budget 5000 ms)
[STAGE] compare KV END 1.3 ms
KV q             relL2=2.918395e-03 maxabs=1.562500e-02 cos=0.99999575 finite=1 n=7168 gate=PASS
KV k             relL2=2.845299e-03 maxabs=1.757812e-02 cos=0.99999597 finite=1 n=458752 gate=PASS
KV v             relL2=1.687424e-03 maxabs=1.562500e-02 cos=0.99999858 finite=1 n=458752 gate=PASS
[STAGE] fused_mlp device BEGIN (budget 120000 ms)
[STAGE] fused_mlp device END 95.7 ms
fused_mlp ok=1 err='' launches=2 wall_ms=95.745
[STAGE] D2H delta BEGIN (budget 5000 ms)
[STAGE] D2H delta END 0.1 ms
[STAGE] compare MLP BEGIN (budget 5000 ms)
[STAGE] compare MLP END 0.0 ms
MLP delta        relL2=0.000000e+00 maxabs=0.000000e+00 cos=1.00000000 finite=1 n=5376 gate=PASS
RESULT R=1: kv[q k v] relL2 2.918395e-03 2.845299e-03 1.687424e-03 | mlp relL2 0.000000e+00 | model wall kv=282.8ms mlp=95.7ms ref_kv=23.1ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1

SUMMARY: gate failures=0
```

（`harness.log` 原文喺 `samples/p63_minharness/runs/minharness_mlp_p63/harness.log`；上面係完整 43 行。）

- **rc=0** = `g_fail ? 1 : (rc ? rc : 0)`（`g_fail==0`、`rc==0`）；唔係 timeout（0.964 s << 180 s）、唔係 audit、唔係 wrapper error（`fused_kv ok=1`、`fused_mlp ok=1`）。
- **launches**：KV wrapper 3（prologue 256 WI、GEMM launcher 內部 14 chunk launch × 98,304 WI、RoPE 56 WI）；**MLP wrapper 2**（prologue 256 WI、MLP tile 256 WI）—— **任何 launch 都 ≤98,304 WI**（MLP 兩個都係 256）。冇任何 launch 超過 cap。
- **wall 時間**：`fused_kv wall_ms=282.772`（對比 p62 的 417.611 ms —— 快咗 ~135 ms，主要係 run-to-run 差異；KV 係相同 source）；`fused_mlp wall_ms=95.745`（MLP 兩個 launch：prologue 256 WI + MLP tile 256 WI，後者每個 WI 做 ~56 個 ffn row（ffn_per_wi=ceil(14336/256)=56）× hidden 5376 × 2（gate/up）int8 dot + down GEMM hidden_per_wi=21 × ffn 14336；95.7 ms 係合理、遠低於 budget 120 s）。ref_mlp 45.9 ms（host 單核；device MLP 95.7 ms 比 host ref 慢少少——因為每 WI serial loop 冇 XMX；Phase 64 才 tune）。
- **MLP 數字**：relL2 0.000000e+00、maxabs 0.000000e+00、cos 1.00000000、finite=1、n=5376、gate=PASS。**bit-exact**（replica 確認：kernel 語義輸出 nz 5376/5376、maxabs 4320、同 ref relL2 0.0）唔係全零。`n=5376 = R*hidden`。
- **KV 數字**：同 Phase 62 完全相同（q 2.918395e-03 / k 2.845299e-03 / v 1.687424e-03；cos 0.99999575 / 0.99999597 / 0.99999858；maxabs 1.5625e-2 / 1.7578e-2 / 1.5625e-2；finite 全部 1；n 7168/458752/458752；gate 全部 PASS）。KV 係同一 source（KV wrapper、GEMM launcher 未改）。
- **stage dump**：三條 row nz=7168/7168；maxabs/l2 同 ref 對上（q 52.2458 vs 52.2536、k 52.7796 vs 52.7908、v 101.957 vs 101.959）。

### 4.2 事故 / health（跑前 → 跑後）

- `gate.log`：before 05:12:59Z → `engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 avail_mib=29076 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1`；after 05:13:02Z → `engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 avail_mib=28936 GPU util 0% GPU mem avg 322/min 228/max 415/current 228 xpu-smi ps nodata=1`；**RESET_BEFORE=0 RESET_AFTER=0**。
- `mon.log`（0.5 s；3 個 RAW 樣本）：GPU util 0%（0.5 s 採樣冇捕捉到 ~380 ms burst；power max **88 W** 顯示期間有 workload）、GPU mem 228 → 482 → 601 → 228；**peak 601 MiB**（<< 28 GiB）；power 58–88 W、temp 43°C、freq 1200 MHz。
- `host_mem.log`（0.5 s）：29,074 → 29,089 → 28,712 → **28,700（min）** → 28,937；gate before 29,076 → after 28,936；收尾 29,085。單 process，無壓力。
- 收尾（05:15:08Z）：resets **0**、oops **0**、oom **0**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime 21 min、無 xpu_p63/minharness/sim_p63 殘留；dmesg 無新 Engine reset / Oops。之後再檢查（05:18Z）：resets 0、oops 0、zombies 0、healthy 3、GPU util 0%、`xpu-smi ps` No data、avail 29,188 MiB；GPU mem 在 228↔415 MiB 之間波動（owner/其他容器活動，唔係我們的 run；無殘留 process）。
- **停止**：PASS，唔需要停手；**未跑第二次、未跑 --suite、未跑 R>1、未再開任何 GPU job**；未 reboot/poweroff；未 commit。B70 保持開機、GPU idle、owner healthy。

---

## 5. 說明 / 評述

1. **MLP kernel-4 的語義早於 Phase 62 就已正確**（C4 修正、ConvRot/quant/down GEMM、mr<0、offsets 全部對）；Phase 63 唔係修 FAIL，而係補 fail-closed 安全 guard（SLM cap M1、layout M1b）、USM 次序（M2）同移除唯一 serial 熱點（M3：lane-0 scan 14,336 floats → WG max reduce，同 prologue 一致）、移除死碼（M4）。GPU 結果 **bit-exact 對 host ref（relL2 0.0）**，係一個好強嘅確認（唔係「兩邊都零」——CPU replica 顯示 nz 5376/5376、maxabs 4320）。
2. **R>1 的 SLM 事實**：`R * 72,704`（MLP）> 131,072 at R=2 → **default dims 只有 R=1 可行**（M1 fail-closed 會報 SLM bytes）；要 R>1 必須 row-tiling（每 chunk 一個 row、SLM 重用，或縮 ffn slab / 分 chunk 計算）——Phase 64。
3. **KV 不變**：KV wrapper/GEMM 由 Phase 62 之後未改；今次同 run KV 數字同 Phase 62 完全一樣（2.918395e-03 等），所以唔係「今次啱、上次錯」；KV 的 run-to-run 變異（wall_ms 417.6 → 282.8）只係時間。
4. **`--mlp` 的 harness 行為**：harness 的 `--mlp` 在同一 case 內先跑 KV 再跑 MLP（KV-only 係 default）；所以今次 run 係 MLP+KV（唔係純 MLP-only）——符合任務（「MLP+KV R=1 run（優先 MLP-only 或 --mlp --R1 如 harness 支援）」；harness 只支援 `--mlp` 加 KV）。
5. **安全規則**：本階段唯一 GPU run 係 `minharness_mlp_p63`（單 process/queue/handle、INT 180 s + 45 s KILL grace、VRAM 601 MiB max、host avail min 28,700 MiB、無 ASan on GPU、無 model 載入、無 reboot/poweroff/kill/owner 容器改動）；**所有 launch ≤98,304 WI**（KV：256、98,304×14、56；MLP：256、256）。無事故；reset baseline 新 boot = 0。
6. **replica 方法**：`sim_p63_replica.cpp` 用 icpx -fsycl -O2 只是為了 compile 同一 `dit_perf_opt.cpp`（host ref）；**沒有建 queue、沒有 GPU**。係在 CPU 上驗證 kernel 語義 → 解釋 GPU 的 relL2 0.0。

---

## 6. 剩餘（Phase 64 / 交接）

1. **MLP now PASS（R=1）**。下一步（按任務）：
   - **timing**：MLP fused 95.7 ms vs ref_mlp host 45.9 ms（device 慢過 host 單核少少，因為每 WI serial dot；XMX/tiling 係之後 tune）；KV fused 282.8 ms vs ref_kv 23.1 ms。下一步可以做 per-stage timing 拆解（prologue / GEMM chunk / RoPE；MLP prologue / fc1+SwiGLU / ConvRot / quant / down GEMM）同 XMX/oneDNN 化。
   - **chunk_rows / row-tiling**：KV `R*3*inner*64 ≤ 98,304 → R≤4`（GEMM WI cap）；**MLP SLM cap R=1 at default dims**（R*72,704 → R=2 145,408 B > 131,072）→ 要 wrapper 內部 row-tiling（每個 chunk 一行、SLM 重用）或改 SLM 佈局（例如 fc1 分塊唔放 14,336 f32 喺 SLM），才可 R>1；final modulate rows≤384（WI），final tile R*out_dim≤98,304，final gather n*OUT≤98,304；`p10` 預設 `chunk_rows=8192` 仍 fail-closed。
   - **fused A/B**：P10_USE_FUSED_KV/MLP/FINAL default off、validated dense path bit-identical（本階段未改 toggles；要對真 p10 路徑做 A/B 才知有冇人用）。
   - **end-to-end vs omni**、p50c/d/e、av-vd/video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19（owner 項）、phase51-integration.patch 對真 tree。
2. **如果 Phase 64 要再上 GPU**：先健康檢查（xpu-smi util/mem、dmesg Engine reset/Oops、zombies、owner healthy、free -g）→ 單次（新 tag）→ 任何 reset 0→1 / Oops / segfault / timeout / SSH hang 立即停手不 retry。**保留 ≤98,304 WI 上限**（MLP 兩個 launch 都係 256；R>1 row-tiling 後亦要逐 launch 檢查）。**唔好開 standalone probe 而唔 chunk**；新 embed 都要 fail-closed cap（M1 已加）。
3. **狀態**：B70 開機（uptime 21 min；主人 12:54 重開；新 boot baseline resets=0/Oops=0/OOM=0）、GPU idle 228 MiB、owner healthy 3、無 zombie；`/tmp/xuan-xpu-p63` 保留（`bin/`、`logs/`、`runs/minharness_mlp_p63/`、`p63_*.sh`、`sim_p63_replica*`、`src/`、`include/`）；`/tmp/xuan-xpu-p62` 未改；worktree `xpu/phase63/patches/`、`samples/p63_minharness/`、`XPU_PORT_PHASE63.md`；**未 commit**。

---

## 7. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE63.md`（本檔）
  - `xpu/phase63/patches/{p63_dit_perf_opt_mlp_cap_slm_wgmax.patch, p63_harness_unchanged.txt, README.md}`
  - `samples/p63_minharness/{p63_build_minharness.sh, p63_preflight.sh, p63_run_minharness.sh, sim_p63_replica.cpp, tree/{dit_perf_opt.cpp (bb484275…), dit_perf_opt.p62.cpp (977e243c… 原檔), dit_perf_opt.hpp (742bd96e…), xpu_p57_fused_small_test.cpp (b2b8b51e…)}, logs/{minharness_preflight_build.log (46caab65…), minharness_native_build.log (46caab65…), preflight_nogpu.log (66db3ac1…), sim_p63_replica.log (af0e98dd…), sim_p63_replica_build.log (91a45c80…)}, runs/minharness_mlp_p63/{harness.log, gate.log, mon.log, host_mem.log, rc.txt, wall.txt, env_snapshot.txt}}`
- B70 `/tmp/xuan-xpu-p63` 保留：`bin/xpu_p63_minharness_{native,preflight}`、`logs/`、`runs/minharness_mlp_p63/`、`p63_*.sh`、`src/`、`include/`、`sim_p63_replica{,.cpp}`。`/tmp/xuan-xpu-p62` 未改（保留）。`/tmp/p63_ref_bot2/` 係 bot-2 tarball 解壓（唯讀參考，未改）。
- host 側 `/tmp/p63_ref_bot2` 只係 reference；bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型未改；owner 容器未停/重啟；未 reboot/poweroff；未 commit；無私密資料。

---

## 8. 附錄：時間線（B70，UTC）

1. 05:08–05:10 讀 Phase 62 report/patches、`/tmp/xuan-xpu-p62` 狀態（md5 核對 977e243c… / b2b8b51e… / 742bd96e…；baseline resets=0/oops=0/oom=0/zombies=0/healthy=3/GPU 228 MiB/avail 29,163 MiB/uptime 14 min）。
2. 05:10 靜態審核 MLP kernel-4 + wrapper（§2）；`/tmp/bot2_perfopt_p56.tgz` 解到 `/tmp/p63_ref_bot2` 對照（bot-2 係 serial `nd_range<1>(R,1)`；本樹係 one-WG-per-row `R*256`）。
3. 05:11 `cp` p62 tree → `/tmp/xuan-xpu-p63`；套 PHASE63-M1/M1b/M2/M3/M4 → `bb484275…`；patch `xpu/phase63/patches/p63_dit_perf_opt_mlp_cap_slm_wgmax.patch`。
4. 05:11–05:12 `p63_build_minharness.sh`：preflight rc=0（`b08e0b8e…`）、native rc=0（`90869aaf…`）、0 errors / 8 warnings、ASan 688 syms / native 0。
5. 05:12 `p63_preflight.sh`：ASan `--no-gpu --mlp` rc=0 wall 1.272 s，gate failures=0。
6. 05:12–05:13 `sim_p63_replica`（CPU，無 GPU）：REPLICA vs ref relL2 0.0、nz 5376/5376、maxabs 4.32e3（解釋 GPU relL2 0.0 係 bit-exact）。
7. 05:12:59Z baseline gate（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,076 MiB/GPU 228 MiB util 0%）。
8. **05:13:00–05:13:02Z 唯一一次 `minharness_mlp_p63` run**：rc=0、wall 0.964 s、resets 0→0、無事故；`fused_kv ok=1 launches=3 wall_ms=282.772`、`fused_mlp ok=1 launches=2 wall_ms=95.745`；MLP delta relL2 0.0 / cos 1.0 / maxabs 0.0 / n=5376 PASS；KV q/k/v 2.918395e-03 / 2.845299e-03 / 1.687424e-03 PASS；stage dump nz=7168/7168；`SUMMARY: gate failures=0`。VRAM peak 601 MiB、host avail min 28,700 MiB。
9. 05:15:08Z 收尾 health：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU 228 MiB/util 0%、avail 29,085 MiB、無殘留。artifact 抄回 worktree。
