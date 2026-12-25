# XPU 第七十三階段：Phase 73 warm 對 warm A/B（serial lane0 vs p71 WG-parallel）＋ 單次重複 warm/cold run（**GATE PASS；warm steady-state：WG-parallel 快 serial 4×—15×（KV 6.73 vs 11.68 ms、MLP 2.51 vs 32.6 ms）；serial 的 ConvRot/rowmax/RoPE 係 warm 慢者（KV prologue 10.7~11.1 vs 6.22、RoPE 0.18 vs 0.038、MLP prologue 17.2~21.6 vs 1.14、epilogue 12.7 vs 0.80）**）

日期：2026-12-25（CST 18:28–18:47；UTC 10:28–10:47）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p73`（由 `/tmp/xuan-xpu-p72` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p72`、`p71`、`p70`、`p69`、`p68c`、`p68b`、`p68`、`p67`、`p66` 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1、g++ 13.3.0、uptime 5:41→5:46（同 12:54 +08 開機）。**pre-run baseline（18:35:54 手動）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU util 0% / mem 228 MiB / power 59 W / temp 42 °C / host avail 29,107 MiB / leftover=0；A-run gate baseline（18:39:55）resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,091 MiB、GPU mem 228、power 59、temp 42。**

> **本階段結論（一句）**：**p72 tree 的 `P71_OPT_PAR=0` 已等價外鄉人 Phase 71/72 的「serial ConvRot/rowmax（lane0）＋ RoPE serial default ＋ warm-up」**（同一 tree 用 env 控制；kernel/wrapper/hpp md5 完全未變；CPU parity 逐位同 p71）→ **warm 對 warm A/B 用同一 tree 兩個 env 各一次 gated `--repeat 2` run**（`minharness_mlp_R64_p73_serial`：`P71_OPT_PAR=0`；`minharness_mlp_R64_p73_parallel`：`P71_OPT_PAR=1`）：**兩次都 rc=0、GATE PASS、gate failures=0、parity 逐位同 p67–p72**；**warm steady-state 下 p71 WG-parallel 全面快過 serial**（KV 6.73 vs 11.68 ms；MLP 2.51 vs 32.6 ms；合計 **9.2 vs 44.3 ms，4.8×**）；外鄉人「serial 較快」分析**未獲 B70 warm 數據支持**（serial 的 MLP epilogue 12.7 ms、MLP prologue 17.2~21.6 ms、KV prologue 10.7~11.1 ms、RoPE 0.18 ms 全部較慢；warm parallel 全部 stage < 7 ms）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 238）** | (1) reconcile 外鄉人最新 serial/RoPE serial/warm-up 到 p73 tree（或確認 p72 tree `P71_OPT_PAR=0` 等價）；(2) warm 對 warm A/B（serial vs p71 WG-parallel），最多 2 個短 gated run；(3) 更新 `XPU_PORT_PHASE73.md`、`xpu/phase73/patches/`、`samples/p73_minharness/`；不 commit。 |
| **reconcile 判定：`P71_OPT_PAR=0` == 外鄉人 serial 版（等價）** | 讀 bot-2 `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`（src `dab1d595…`、hpp `7cf6d545…`；`PHASE71-NOTES.md`）：係 **p70-lineage** 文件（`launch_qk_rmsnorm_rope_gather_tile` 缺 `q_out` 參數、無 `xpu_i8_gemm_f32` fc1 f32、無 p68c fast epilogue、無 P69 SLM cap、無 `--repeat` harness、`use_gemm_warmup` 係 struct field default true），**唔可以盲目覆蓋**。逐段比對：外鄉人 serial ConvRot butterfly（lane0、`gbuf[j]±gbuf[j+len]`、stage len 倍増）、lane0 rowmax scan、RoPE serial（1 WI per (row,head)、D 迴圈、double qsq/ksq、double sqrt）**同 p72 tree `P71_OPT_PAR=0` 的 else-branch 逐行同構**（同樣 loop 次序、同樣 barrier 次序、同樣 `inv_sqrt_g`、同樣 `nearbyint` 量化）；warm-up（`ensure_gemm_warmed` dummy zero buffers + `xpu_i8_gemm_f32/bf16` 一次、`g_warmed_gemm_keys`）p72 tree 已有（`P68_OPT_WARMUP=1`）→ **p73 tree = p72 tree 原封不動**（`dit_perf_opt.cpp` fe32db16…、hpp 3677dad6…、harness 3a9c688e…、`xpu_i8_gemm.cpp` 6bbea47f… 全部未變）；**唯一未帶入的是 bot-2 的 `std::mutex`（`g_warmed_gemm_mutex`）warmed-key 保護**（單 process/queue/handle 下唔影響行為；已記 Phase 74 可加）。 |
| **p73 tree（B70 `/tmp/xuan-xpu-p73`）** | `cp -a /tmp/xuan-xpu-p72 → /tmp/xuan-xpu-p73`；md5 同 p72：`dit_perf_opt.cpp` **fe32db169cfb27d5542a76a73d1e52f1**、hpp **3677dad657e1721e0115bb63016473aa**、harness **3a9c688eb0bc7312e72926c0bcaa9085**、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改任何 kernel/wrapper）。p73 只加 scripts（目錄/binary 改 p73；**`P71_OPT_PAR` 預設 0（serial 變體）**；`ph73:` 行；第 8 個 positional `REPEAT` → `--repeat` 不變）。 |
| **build（`p73_build_minharness.sh`，icpx 2026.2.1 + dnnl 2026.1.1）** | preflight rc=0、native rc=0、**0 errors / 0 warnings**（兩個 build log 0 行）。md5：native **88e8d1e5276636f237a932e79fe38ad9**、preflight **7457de19cb4ece03433d5a06ffb8e2c8**；`src`/hpp/`xpu_i8_gemm` 同 p72（未改）。native `__asan`=**0**、DeviceSanitizer strings=0；preflight `__asan`=**688**；`T xpu_i8_gemm_bf16`／`T xpu_i8_gemm_f32` 有；`ldd` dnnl=1。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device）** | (a) default（serial）R=1：`RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p73_serial.log` → **rc=0、wall 1.527 s**、gate failures=0；(b) `P71_OPT_PAR=1 P68_OPT_WARMUP=1` R=1 → **rc=0、wall 1.526 s**、gate failures=0（`preflight_nogpu_R1_p73_par.log`）；(c) `--repeat 1` R=1 → **rc=0**（`repeat=1` 有印、gate failures=0）；(d) `REHEARSE=1 R=64` → **rc=0、wall 30.7 s**（p73 **kv tile=5 / mlp tile=1**、bounds ok=1、gate failures=0）；(e) `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、rc=0**（`preflight_reject_p73.log`）。 |
| **CPU parity（serial vs parallel；i5-13600K cpu aspect；無 XPU）** | `tests/test_p73_par`（=p71 的 par 測試，對 p73 tree）：**PROLOGUE-COMPACT R=2/4/8：0/10,752、0/21,504、0/43,008 int8 mismatch（exact）**；**EPILOGUE-FAST-f32in R=2/4/8：0/28,672、0/57,344、0/114,688（exact）**；**ROPE R=2：q 0／k 2 個（maxdiff 1.59e-3）／v 0；R=4：全 0；R=8：q 1 個（3.91e-3）／k,v 0**（float tree-sum last-bit，同 p71）；`test_p73_par2`（EPILOGUE-COMPACT-bf16in R=2 0/28,672；PROLOGUE-P67 R=2 0/10,752）。log `logs/p73_cpu_parity.log`。 |
| **WI / SLM（兩變體同一 tile plan；R=64）** | KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192`；RoPE `rope_wi=1792`（serial，`opt_par=0`）／`rope_wi=57344`（parallel，`opt_par=1`）；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_used=131072 slm_total=131072`；全部 ≤ 98,304 WI、≤ 131,072 B。 |
| **A：serial（`P71_OPT_PAR=0`）—— `minharness_mlp_R64_p73_serial`** | `cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=0 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_serial 300 64 0 128 128 0 2`（env：`P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=0 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`）。18:39:55 +08（UTC 10:39:55）。**rc=0、wall 1.401700644 s、GATE: PASS、gate failures=0**；resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；VRAM peak **1,136 MiB**；host avail min **28,668 MiB**；power peak **92 W**；temp **44 °C**；leftover 0。 |
| **B：parallel（`P71_OPT_PAR=1`）—— `minharness_mlp_R64_p73_parallel`** | `cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=1 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_parallel 300 64 0 128 128 0 2`（其餘 env 相同）。18:40:14 +08（UTC 10:40:14）。**rc=0、wall 1.251817623 s、GATE: PASS、gate failures=0**；resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；VRAM peak **1,136 MiB**；host avail min **28,643 MiB**；power peak **90 W**；temp **44 °C**；leftover 0。 |
| **parity（兩次 run 相同，逐位同 p67–p72）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / 7168；KV v **1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / 7168；MLP delta **1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / 5376。ALLROWS finite q=1 k=1 v=1 rows=64；delta=1 rows=64。 |
| **warm 對 warm A/B（ms；`[P68REP]` warm0／warm1）** | **KV**：parallel 6.742／6.720（prologue 6.233/6.211、gemm 0.462/0.465、rope 0.038/0.038） vs serial 11.747／11.614（prologue 11.078/10.962、gemm 0.467/0.465、rope 0.191/0.175）→ **parallel 快 1.73×（KV）**；**MLP**：parallel 2.543／2.486（prologue 1.169/1.142、gemm 0.545/0.529、epilogue 0.803/0.800） vs serial 34.886／30.367（prologue 21.566/17.175、gemm 0.523/0.506、epilogue 12.774/12.675）→ **parallel 快 ~12–13×（MLP）**；**合計 warm（warm1）：parallel 9.21 ms vs serial 41.98 ms → 4.56×**。 |
| **cold（第一次 call，兩變體）** | serial：KV wall **351.675**（prologue 116.200、gemm 0.523、rope 211.601、other 23.162、alloc 0.175）；MLP wall **335.153**（prologue 17.176、gemm 0.565、epilogue 271.606、other 45.174、alloc 0.624）。parallel：KV wall **290.474**（prologue 110.797、gemm 0.524、rope 155.833、other 23.131、alloc 0.175）；MLP wall **299.947**（prologue 0.656、gemm 0.574、epilogue 253.879、other 44.200、alloc 0.631）。**兩者 cold 都係 first-launch 成本主導**；serial 的 cold 比 parallel 慢（KV +21%、MLP +11.7%）——但 cold 數字的 run-to-run 波動大（見 §5.5），重點係 warm。 |
| **結論（warm steady-state 邊個快）** | **p71 WG-parallel（`P71_OPT_PAR=1`）在 warm steady-state 全面快過 serial lane0**：KV prologue 6.22 vs 10.7~11.1（1.7×）、RoPE 0.038 vs 0.18（4.7×）、MLP prologue 1.14 vs 17.2~21.6（15–19×）、MLP epilogue 0.80 vs 12.7（16×）。**外鄉人「serial ConvRot/rowmax/RoPE serial 較快」的分析（基於 barrier 數目推論）未獲 B70 warm 數據支持**——B70 上 WG-parallel 的 barrier 成本遠低於 lane0 serial 的單 lane 工作量（RoPE serial 的 double 運算／MLP epilogue 的 lane0 butterfly）。**建議 Phase 74 保留 `P71_OPT_PAR=1` 為 default（或把 default 反轉）**，唔好 revert 到 serial。 |
| **health（跑後；18:40:24 手動）** | resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**；GPU util 0%、mem 228 MiB、power 59 W、temp 43 °C；host avail **29,053 MiB**；uptime 5:46；leftover p73 procs=0；`xpu-smi ps` No data。**無事故；無 retry；無第三個 run。** |
| **剩餘（Phase 74）** | 見 §6：warm ≤ ms 級 → fused KV/MLP 真正接上 p10 pipeline／fused A/B vs dense/omni、R=8192 end-to-end、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch；＋（本階段發現）bot-2 `std::mutex` warm-up key 保護、KV prologue warm 6.2 ms 仍最大（atomic fetch_max 爭用／2-tile）、`P71_OPT_PAR` default 反轉、RoPE parallel 的 `k` last-bit（CPU R=2 2/7168）可接受性、serial branch 保留與否。 |

---

## 1. 背景 / 本階段目標（item 238）

- Phase 72（PASS）：只加 harness `--repeat <n>`（不改 kernel），一次 gated `--repeat 2` run（env 同 p71）→ cold KV 289.921 ms（prologue 111.346 / gemm 0.519 / rope 154.688 / other 23.189）、MLP 302.782（prologue 0.670 / gemm 0.584 / epilogue 252.854 / other 48.052）；**warm KV 7.23 ms（prologue 6.72 / gemm 0.47 / rope 0.037）、MLP 1.98 ms（prologue 0.85 / gemm 0.53 / epilogue 0.58）**；cold 開銷佔 KV 97.5%、MLP 99.3% → Phase 71 mixed timing 係 first-launch cold cost 污染。**但 p70 serial 數字同樣係 cold → 未證明 parallel 快過 serial。**
- 外鄉人（bot-2）最新 Phase 71/72 修正版（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`、`PHASE71-NOTES.md`）：ConvRot/rowmax 退回 lane0 serial（WG-parallel barrier 448/row 反而慢）、RoPE serial default + parallel opt-in、GEMM warm-up default true + mutex；預估 @R64 KV 100–130 / MLP 90–130 ms（analysis only；未編譯/未上 B70）。
- 本階段目標：
  1. **Reconcile 最新外鄉人 serial/RoPE serial/warm-up 到 p73 tree**（或確認 p71 tree `P71_OPT_PAR=0` 是否就是 serial 路徑），清楚記錄實際是否等價；確保 toggles default off/validated dense path bit-identical、parity/rounding、device pointer/event chain/≤98,304 WI/SLM/workspace/fail-closed。
  2. **Warm 對 warm A/B**（serial vs p71 WG-parallel，同一 tree 以 env 控制）：**最多兩個短 gated runs**（每次 `--mlp --R64 --S128 --Sp128 --row-offset 0 --dump-rows --repeat 2`；timeout INT300+45s grace；單 process/queue/handle；VRAM<28GiB；host RAM headroom；unbuffered；monitor/gate）；如第一個 fail/timeout/segfault/reset(0→1)/Oops/SSH hang 即停不跑第二個；不 retry。
  3. **結論/交接**：`XPU_PORT_PHASE73.md`、`xpu/phase73/patches/`、`samples/p73_minharness/`；不 commit；不得傳私密資料。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；單 process/queue/handle；timeout INT 300 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；任何 kernel launch ≤ 98,304 WI、SLM ≤ 131,072 B；任何異常立即停手不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner。

---

## 2. reconcile：外鄉人最新版 vs p72 tree `P71_OPT_PAR=0`（等價）

### 2.1 bot-2 最新版是什麼

- `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`（51,441 B；src `dab1d5957e007b47eb85b5b7535fd7ae`、hpp `7cf6d54563a26d760bd9f3db39ac17d6`，size 110,233 B / 36,027 B）＋ `PHASE71-NOTES.md`（7880 B，10:23）。
- 內容：**p70-lineage**（唔係 p67/p71 tree 的 lineage）：`launch_qk_rmsnorm_rope_gather_tile` 只有 `(qkv, cosf, sinf, qn, kn, k_out, v_out, vscale, R, S, Sp, row_offset, inner, bool rope_parallel)` — **缺 `q_out` 參數**（p66/p72 tree 有 `q_out`；p72 tree 的 p68c fast epilogue 註解已寫「bot-2's tarball version of this kernel has a lost q_out parameter — do NOT compile it directly」）；**無 `xpu_i8_gemm_f32` fc1 f32 路徑、無 p68c fast epilogue（`sw_temp` global）、無 P69 SLM cap、無 `xpu_i8_gemm` link 的 harness（`--repeat` 亦無）**；`use_gemm_warmup` 係 `DitPerfOptConfig` struct field（default true）、`use_rope_parallel` struct field（default false）——唔係 p72 tree 的 env toggle（`P68_OPT_WARMUP`／`P71_OPT_PAR`）。
- **唔可以盲目覆蓋**（會丟失 p67 f32 fc1、p68c fast epilogue、p69 SLM cap、`--repeat` harness、`xpu_i8_gemm` link 介面）。

### 2.2 逐段比對：serial 路徑

| 外鄉人最新版（serial default） | p72 tree `P71_OPT_PAR=0`（else-branch） | 等價？ |
|---|---|---|
| ConvRot butterfly：`if (lid == 0) { for len=1; len<gn; len*=2; for i=0; i+2*len<=gn; i+=2*len; for j=0; j<len; ++j { a=gbuf[i+j]; b=gbuf[i+j+len]; gbuf[i+j]=a+b; gbuf[i+j+len]=a-b; } }`（prologue / MLP-swiglu / fast epilogue（bf16+f32in）） | `else if (lid == 0) { for len=1; len<gn; len*=2; for i=0; i+2*len<=gn; i+=2*len; for j=0; j<len; ++j { a=gbuf[i+j]; b=gbuf[i+j+len]; gbuf[i+j]=a+b; gbuf[i+j+len]=a-b; } }`（同一 loop 次序；p72 版本在 `gbuf` 上做 in-place；同一 `inv_sqrt_g`、同一 barrier 次序） | **是（同構；同 loop 次序／同 barrier 次序）** |
| Rowmax：`if (lid == 0) { float mmax=0; for (c=0; c<K; ++c) { float m=fabs(rowbuf[c]); if (m>mmax) mmax=m; } reduce[0]=mmax; }`（prologue / epilogue） | `else if (lid == 0) { float mmax=0; for (c=0; c<K; ++c) { float m=fabs(rowbuf[c]); if (m>mmax) mmax=m; } reduce[0]=mmax; }`（同一） | **是** |
| RoPE serial：`range<1>(total)` 1 WI/(row,head)；`qsq/ksq` double 加總 → `double` sqrt → dims 迴圈（half_rot rope、`d>=kRotDim` 不變、`v_out=vrow[d]*vscale`） | `if (!p71_opt_par())` 的 `range<1>(total)` branch，逐行同構（同一 half_rot／kRotDim／vscale／`vrow[d]`） | **是** |
| warm-up：`ensure_gemm_warmed(q,M,K,N,dst_dt)`（dummy zero buffers、`xpu_i8_gemm_f32` dst_dt=0 / `xpu_i8_gemm_bf16` dst_dt=2、`g_warmed_gemm_keys`；`std::mutex g_warmed_gemm_mutex` 保護） | `ensure_gemm_warmed`（同 dummy zero buffers、同 xpu_i8_gemm_f32/bf16、同 `g_warmed_gemm_keys`；**冇 mutex**） | **是（行為相同；只差 mutex）** |
| `P68_OPT_WARMUP` 控制 warm-up | p72：`P68_OPT_WARMUP=1` env → `p68_warmup_enabled()`；p73 run env 兩個變體都係 1 | **是（env 等價）** |
| `P71_OPT_PAR` 控制 parallel | p72：`P71_OPT_PAR` env → `p71_opt_par()`；`0`/unset = serial、`1` = p71 WG-parallel（ConvRot butterfly WG-parallel、rowmax WG tree reduce、RoPE WG/(row,head)+lane parallel、wg 32、256 B SLM/WG） | **是（env 等價）** |

### 2.3 結論

- **p72 tree `P71_OPT_PAR=0` == 外鄉人 Phase 71/72 的 serial default（等價）**；p72 tree `P71_OPT_PAR=1` == p71 的 WG-parallel 版本（bot-2 Phase 70 原型，**p71 已 reconcile 到 p72 tree**：wg=32、per-WG 256 B SLM、flattened pair index、不用 kernel 內 getenv、double partial→float tree sum→double sqrt）。
- **p73 tree = p72 tree 原封不動**（kernel/wrapper/hpp md5 全部未變）→ toggles default（unset/0）仍係 p67/p70 validated path bit-identical；parity/rounding 冇改；device pointer/event chain/≤98,304 WI/SLM cap/workspace/fail-closed 全部沿用 p72 tree（已在 p67–p72 驗證）。
- **唯一差別**：bot-2 的 `std::mutex g_warmed_gemm_mutex` 未帶入 p72 tree（單 process/queue/handle 下無影響；已記 Phase 74）。
- **故整個 A/B 用同一 tree 兩個 env（`P71_OPT_PAR=0` vs `1`）**，kernel/wrapper 完全一樣 → 對比乾淨（只係 env flag 的 branch 差異）。
- `p73_*.sh` 的 `P71_OPT_PAR` 預設改為 **0**（serial 變體）；`P71_OPT_PAR=1` 如期跑 parallel。

---

## 3. build / ASan 預檢 / CPU parity（均無 GPU）

### 3.1 build（`p73_build_minharness.sh`，B70 `/tmp/xuan-xpu-p73`）

- `icpx -fsycl -fsanitize=address -O0 -g … -o bin/xpu_p73_minharness_preflight`、`icpx -fsycl -O2 -g … -o bin/xpu_p73_minharness_native`（flags 同 p72；`-I include -I include/xpu_dit_perf_opt -I src`、`-I dnnl/include -L dnnl/lib -ldnnl -Wl,-rpath`）。
- **rc=0 / rc=0**、**0 errors / 0 warnings**（兩個 build log 0 行）。
- md5：native **88e8d1e5276636f237a932e79fe38ad9**、preflight **7457de19cb4ece03433d5a06ffb8e2c8**；`src/dit_perf_opt.cpp` **fe32db169cfb27d5542a76a73d1e52f1**（未改）、`src/xpu_p57_fused_small_test.cpp` **3a9c688eb0bc7312e72926c0bcaa9085**（未改）、`include/xpu_dit_perf_opt/dit_perf_opt.hpp` **3677dad657e1721e0115bb63016473aa**（未改）、`src/xpu_i8_gemm/xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）。
- native `__asan` syms = **0**、DeviceSanitizer strings = **0**；preflight `__asan` syms = **688**；`T xpu_i8_gemm_bf16`／`T xpu_i8_gemm_f32` 有；`ldd` dnnl = 1。

### 3.2 ASan `--no-gpu` preflight（CPU only；最終 binary）

| case | 命令 | rc | wall | gate |
|---|---|---|---|---|
| serial R=1 | `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p73_serial.log bash ./p73_preflight.sh` | 0 | 1.527 s | failures=0 |
| parallel env R=1 | `P71_OPT_PAR=1 P68_OPT_WARMUP=1 … LOG=logs/preflight_nogpu_R1_p73_par.log` | 0 | 1.526 s | failures=0 |
| repeat arg R=1 | `--no-gpu --mlp --R 1 --S 128 --Sp 128 --repeat 1`（preflight binary） | 0 | — | failures=0（`repeat=1` 有印） |
| rehearse R=64 | `REHEARSE=1 DUMP_ROWS=1 RROWS=64 … LOG=logs/preflight_rehearse_R64_p73_serial.log` | 0 | 30.7 s | failures=0；`REHEARSE R=64: kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row); mlp tile=1 (256 WI + 72704 B SLM/row)`；`launches: kv=922 mlp=128; bounds ok=1` |
| reject | `--no-gpu --reject-test --R 1 --S 8` | 0 | — | **7/7 PASS**（`preflight_reject_p73.log`） |

### 3.3 CPU parity（serial vs parallel；i5-13600K `aspect::cpu`；無 XPU queue）

- `tests/test_p73_par`（拷貝 p71 的 `test_p71_par.cpp`；對 p73 tree 重編）：**PROLOGUE-COMPACT R=2/4/8：0/10,752、0/21,504、0/43,008 int8 mismatch（exact）**；**EPILOGUE-FAST-f32in R=2/4/8：0/28,672、0/57,344、0/114,688（exact）**；**ROPE R=2：q 0／k 2 個（maxdiff 1.59e-3）／v 0；R=4：全 0；R=8：q 1 個（3.91e-3）／k,v 0**（float tree-sum last-bit；≤2 f16 ulp ≪ 3e-3 gate；同 p71）。
- `tests/test_p73_par2`：EPILOGUE-COMPACT-bf16in R=2：0/28,672；PROLOGUE-P67 R=2：0/10,752。
- log：`logs/p73_cpu_parity.log`。

### 3.4 WI / SLM / plan（兩變體；R=64）

- KV：`rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_tile=1`；serial `rope_wi=1792 opt_par=0`；parallel `rope_wi=57344 opt_par=1`（32 rows × 56 heads × 32 WG；SLM 256 B/WG）；warmup=1。
- MLP：`rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=0/1 warmup=1`。
- 全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B（同 p72）。

---

## 4. 兩個正式 gated run（`--repeat 2`）— 兩次都 GATE PASS

### 4.1 命令與設定

- **A（serial）**：`cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=0 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_serial 300 64 0 128 128 0 2`（tag `minharness_mlp_R64_p73_serial`，18:39:55 +08）。
- **B（parallel）**：`cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=1 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_parallel 300 64 0 128 128 0 2`（tag `minharness_mlp_R64_p73_parallel`，18:40:14 +08）。
- 兩者共用：env `P68_OPT_FAST=1 P68_OPT_TILE=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；argv `--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --repeat 2 --dump-rows`；`timeout -k 45 --signal=INT 300`；單 process/queue/handle；unbuffered；monitor（0.5 s xpu-smi + host mem）；gate（baseline 必須 resets=0/oops=0/oom=0/zombies=0；跑後比對 + rc + SUMMARY gate failures + RESULT）。
- **順序**：先 A（serial）→ GATE PASS → 才做 B（parallel）→ GATE PASS；兩次之間有 baseline 檢查（`pre-B: resets=0 oops=0 zombies=0 healthy=3 avail 29,050 MiB`）。

### 4.2 A：serial（`P71_OPT_PAR=0`）結果（`runs/minharness_mlp_R64_p73_serial/`）

| 項目 | value |
|---|---|
| rc / wall | **rc=0**；wall_s=**1.401700644** |
| gate | `GATE: PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0, SUMMARY gate failures=0, RESULT present)` |
| parity | KV q 2.908220e-03 / k 2.862497e-03 / v 1.724066e-03（maxabs/cos/finite 同 p67–p72）；MLP delta 1.149935e-04；ALLROWS finite q=1 k=1 v=1 rows=64、delta=1 rows=64 |
| cold KV | `fused_kv ok=1 launches=6 wall_ms=351.675`；wrapper_ms=351.664 stages_ms=328.325 prologue=**116.200** gemm=0.523 rope=**211.601** alloc_free=0.175 final_wait=0.003 other=23.162 |
| cold MLP | `fused_mlp ok=1 launches=4 wall_ms=335.153`；wrapper_ms=335.146 stages_ms=289.347 prologue=**17.176** gemm=0.565 epilogue=**271.606** alloc_free=0.624 final_wait=0.001 other=45.174 |
| **warm KV warm0** | `[P68REP] kind=kv call=warm0 wall_ms=11.747 stages_ms=11.737 prologue=11.078 gemm=0.467 rope=0.191` |
| **warm KV warm1** | `[P68REP] kind=kv call=warm1 wall_ms=11.614 stages_ms=11.602 prologue=10.962 gemm=0.465 rope=0.175` |
| **warm MLP warm0** | `[P68REP] kind=mlp call=warm0 wall_ms=34.886 stages_ms=34.864 prologue=21.566 gemm=0.523 epilogue=12.774` |
| **warm MLP warm1** | `[P68REP] kind=mlp call=warm1 wall_ms=30.367 stages_ms=30.356 prologue=17.175 gemm=0.506 epilogue=12.675` |
| GEMM | cold：kv tile0 0.255 `cache_hit=1 cache_miss=1`、tile1 0.268 hit；mlp fc1 M=64 f32 0.321 hit（`cache_miss=2` = warm-up 嘅）、fc2 0.244 hit；warm 全 hit（`cache_miss=0`）：kv tile0/1 0.227–0.239、mlp fc1 0.308–0.321、fc2 0.197–0.202。 |
| monitor | VRAM peak **1,136 MiB**；power peak **92 W**；temp **44 °C**；host avail min **28,668 MiB** |

### 4.3 B：parallel（`P71_OPT_PAR=1`）結果（`runs/minharness_mlp_R64_p73_parallel/`）

| 項目 | value |
|---|---|
| rc / wall | **rc=0**；wall_s=**1.251817623** |
| gate | `GATE: PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0, SUMMARY gate failures=0, RESULT present)` |
| parity | 同 A：KV q 2.908220e-03 / k 2.862497e-03 / v 1.724066e-03；MLP delta 1.149935e-04；ALLROWS finite 全 1 |
| cold KV | `fused_kv ok=1 launches=6 wall_ms=290.474`；wrapper_ms=290.463 stages_ms=267.154 prologue=**110.797** gemm=0.524 rope=**155.833** alloc_free=0.175 final_wait=0.002 other=23.131 |
| cold MLP | `fused_mlp ok=1 launches=4 wall_ms=299.947`；wrapper_ms=299.940 stages_ms=255.109 prologue=0.656 gemm=0.574 epilogue=**253.879** alloc_free=0.631 final_wait=0.001 other=44.200 |
| **warm KV warm0** | `[P68REP] kind=kv call=warm0 wall_ms=6.742 stages_ms=6.732 prologue=6.233 gemm=0.462 rope=0.038` |
| **warm KV warm1** | `[P68REP] kind=kv call=warm1 wall_ms=6.720 stages_ms=6.714 prologue=6.211 gemm=0.465 rope=0.038` |
| **warm MLP warm0** | `[P68REP] kind=mlp call=warm0 wall_ms=2.543 stages_ms=2.517 prologue=1.169 gemm=0.545 epilogue=0.803` |
| **warm MLP warm1** | `[P68REP] kind=mlp call=warm1 wall_ms=2.486 stages_ms=2.471 prologue=1.142 gemm=0.529 epilogue=0.800` |
| GEMM | warm 全 hit（cache_miss=0）；fc1 M=64 f32 0.316–0.328、fc2 0.214–0.217。 |
| monitor | VRAM peak **1,136 MiB**；power peak **90 W**；temp **44 °C**；host avail min **28,643 MiB** |

### 4.4 warm 對 warm A/B（steady-state；ms；warm1／warm0）

| stage | **serial**（`P71_OPT_PAR=0`）warm1（warm0） | **parallel**（`P71_OPT_PAR=1`）warm1（warm0） | parallel vs serial |
|---|---|---|---|
| KV **total** | **11.614**（11.747） | **6.720**（6.742） | **1.73× 快** |
| KV prologue | 10.962（11.078） | 6.211（6.233） | 1.76× |
| KV gemm | 0.465（0.467） | 0.465（0.462） | 1.00×（同 tile plan，同一 oneDNN cache hit） |
| KV rope | 0.175（0.191） | 0.038（0.038） | **4.6×** |
| MLP **total** | **30.367**（34.886） | **2.486**（2.543） | **12.2× 快**（warm0 13.7×） |
| MLP prologue | 17.175（21.566） | 1.142（1.169） | **15.0×**（18.4×） |
| MLP gemm | 0.506（0.523） | 0.529（0.545） | 0.96× |
| MLP epilogue | 12.675（12.774） | 0.800（0.803） | **15.8×** |
| **KV+MLP total** | **41.981**（46.633） | **9.206**（9.285） | **4.56× 快** |

### 4.5 cold vs warm（兩變體；ms）

| stage | serial cold | serial warm | parallel cold | parallel warm |
|---|---|---|---|---|
| KV prologue | 116.200 | 10.962 | 110.797 | 6.211 |
| KV gemm | 0.523 | 0.465 | 0.524 | 0.465 |
| KV rope | 211.601 | 0.175 | 155.833 | 0.038 |
| KV other（warm-up JIT） | 23.162 | ~0.004 | 23.131 | ~0.004 |
| KV total（wrapper） | **351.664** | **11.614** | **290.463** | **6.720** |
| MLP prologue | 17.176 | 17.175 | 0.656 | 1.142 |
| MLP gemm | 0.565 | 0.506 | 0.574 | 0.529 |
| MLP epilogue | 271.606 | 12.675 | 253.879 | 0.800 |
| MLP other（warm-up JIT） | 45.174 | ~0.004 | 44.200 | ~0.004 |
| MLP total（wrapper） | **335.146** | **30.367** | **299.940** | **2.486** |

- cold 仍然係 first-launch 成本主導（KV cold 開銷 ≈ 97%（serial）／95%（parallel）；MLP cold 開銷 ≈ 91%／99%）；**serial 的 cold 亦比 parallel 慢**（KV 351.7 vs 290.5、MLP 335.1 vs 299.9）——但 cold 數字 run-to-run 波動大（p71 KV cold 321.4、p72 289.9、p73 serial 351.7／parallel 290.5），唔可以用單次 cold 去判快慢；**warm 數字兩次 call 一致（serial KV 11.747/11.614、MLP 34.886/30.367；parallel KV 6.742/6.720、MLP 2.543/2.486）→ steady-state 穩定**。
- **parallel warm 同 p72 warm 數字一致**（p72：KV 7.235/7.228、MLP 1.982/1.945；今次 6.742/6.720、2.543/2.486 — 同一 tree、同一 env、run-to-run 小幅差異 ~7%/22% 在 MLP prologue 1.14 vs 0.85；整體量級相同）。
- **serial warm vs p72 warm（parallel）**：serial KV 11.6 vs 7.2（1.6× 慢）、MLP 30.4 vs 2.0（15× 慢）。

### 4.6 health（A→B 之間及跑後）

- A after：`RESET_BEFORE=0 RESET_AFTER=0`、OOPS 0→0、OOM 0→0、ZOMBIES 0→0、healthy 3→3、leftover p73 procs=0。
- B after：同上；手動 18:40:24：resets=0 oops=0 oom=0 zombies=0 healthy=3、avail **29,053 MiB**、GPU util 0% / mem 228 MiB / power 59 W / temp 43 °C、uptime 5:46、leftover=0、`xpu-smi ps` No data。
- **無事故；無 retry；無第三個 run**；無 reboot/poweroff；`/tmp/xuan-xpu-p73` 保留；`/tmp/xuan-xpu-p72`／`p71`…未改。

---

## 5. 分析（實測意味住咩）

### 5.1 數值：正確（兩變體逐位同 p67–p72）
- parity gate 值逐位同 p67–p72（KV q/k/v 2.908220e-03、2.862497e-03、1.724066e-03；MLP delta 1.149935e-04；maxabs/cos/finite 同值）；gate failures=0；ALLROWS finite 全 1；冇 launch fail。
- CPU parity：prologue/epilogue fast f32in **exact**（0 mismatch）；RoPE float tree-sum last-bit（R=2 k 2/7168 1.59e-3；R=8 q 1/… 3.91e-3）——同 p71 一樣，≤ gate 3e-3 容差內（K/V 的 relL2 gate 係對 ref 計，唔係 serial-vs-parallel 比；serial-vs-parallel 的 RoPE 差異屬 last-bit，兩者對 ref 都 PASS）。

### 5.2 **warm steady-state：p71 WG-parallel 全面快過 serial lane0（實測）**
- KV：prologue 6.21 vs 10.96（1.76×）、RoPE 0.038 vs 0.175（4.6×）、gemm 相同。
- MLP：prologue 1.14 vs 17.18（15×）、epilogue 0.80 vs 12.68（15.8×）、gemm 相同。
- 合計 warm（warm1）：**parallel 9.21 ms vs serial 41.98 ms → 4.56×**（warm0 9.29 vs 46.63 → 5.0×）。
- **外鄉人「serial ConvRot/rowmax/RoPE serial 較快（因為 WG-parallel 加 barrier）」的推論未獲 B70 warm 數據支持**：B70 上 WG-parallel 的 barrier 成本（256-lane WG、8 stage）遠低於 lane0 serial 的單 lane 工作量（RoPE serial double 運算、MLP epilogue lane0 butterfly、MLP prologue lane0 rowmax）。外鄉人的估算（KV 100–130 ms、MLP 90–130 ms）亦**明顯高於**今日 parallel 實測 warm 6.7 / 2.5 ms——即「serial 預估」也唔止；parallel warm 快過佢預估 30–50×。
- **所以唔好 revert 到 serial**：Phase 74 應保留 `P71_OPT_PAR=1`（甚至可考慮把 default 反轉，唔再需要 serial branch 作 default；serial branch 保留作 fallback／對照）。

### 5.3 剩餘瓶頸（warm 尺度）
- **KV prologue 6.21 ms（2 tiles）仍然係最大單一 stage**（parallel）；MLP prologue 1.14、MLP epilogue 0.80、KV rope 0.038、gemm 0.46–0.53。
- KV prologue 6.2 ms vs MLP prologue 1.14（同一個 compact prologue kernel，KV 2 tiles × 32 rows vs MLP 1 tile × 64 rows）→ **KV prologue 的 atomic fetch_max 256-lane 爭用**（每 row 21 group × 256 lanes 對 `d_rmax[wid]` fetch_max）＋ 2-tile 結構；MLP prologue 冇 atomic（p68c fast epilogue 係 MLP epilogue，MLP prologue 係 compact prologue 同一款但 1 tile）——耐人尋味：MLP prologue 都係 compact prologue（有 atomic）但 1.14 ms，KV prologue 6.21——**主要係 2 tiles 的 launch 疊加／KV 係 process 中第一個 prologue kernel（第一次 warm call 都 6.23，warm1 6.21，兩次一樣）／或者 atomic 爭用同 K 的大小有關**。→ Phase 74 可查：KV prologue 的 `d_rmax` atomic fetch_max → WG-tree max per group（SLM reduce，唔用 atomic，像 bot-2 建議）；或者 `P69_KV_SLM_CAP` 調大令 KV rt=64（1 tile）——但 cap 131072 → 64*2048=131072 exactly（無 driver margin；p69 為安全設 65536 → rt=32 2 tiles）——可以試 cap 131072 + 觀察。
- MLP epilogue 0.80 ms（16,384 WI）、KV rope 0.038 ms（57,344 WI）：已經好快。
- **warm-up（`P68_OPT_WARMUP=1`）**：warm call 的 GEMM 全 hit、`other` 由 23.1/44.2 跌到 ~0.004；對 repeated call 淨賺、對單 call（harness timer 的第一次 wrapper call）仍然在 `other` 付 JIT（cold 的 other 23.1/44.2 = warm-up 成本）→ 同 p71/p72 結論。`g_warmed_gemm_keys` 仍係 process-global、**未加 mutex**（bot-2 有 `std::mutex g_warmed_gemm_mutex`）→ Phase 74 可加（多 thread 安全）。

### 5.4 與 Phase 74 的關聯
- **warm steady-state 已經係 ms 級**（KV 6.7 ms、MLP 2.5 ms；合計 9.2 ms）→ **唔再係瓶頸**；下一步應該係：把 fused KV/MLP 真正接上 p10 pipeline（`P10_USE_FUSED_KV/MLP`）／fused A/B vs dense/omni、**R=8192 end-to-end**、attention micro-opt（NIMNIM old sidecar）、p50c/d/e、av-vd / video-vae-encode GPU parity、B18/B19（owner 項）、phase51-integration.patch 對真 tree。
- 若仍要 optimize warm 的 KV/MLP：KV prologue 6.2 ms（atomic fetch_max → WG-tree max；`P69_KV_SLM_CAP=131072` → KV rt=64 1 tile）、MLP prologue 1.14／epilogue 0.80、`P68_OPT_WARMUP` 以外 pre-warm、`P71_OPT_PAR` default 反轉。

### 5.5 風險/限制
- (a) 2 次 run、各一個 tag（A、B），同一 tree 只係 env 差異 → 乾淨對比；(b) warm 只有 2 次（warm0/warm1）→ **兩次一致**（serial KV 11.747/11.614、MLP 34.886/30.367；parallel KV 6.742/6.720、MLP 2.543/2.486）；(c) **cold 數字 run-to-run 波動大**（p71 321.4、p72 289.9、p73 serial 351.7／parallel 290.5）→ **唔可以用單次 cold 判快慢**，本報告只以 warm 為準；(d) **唔可以將 p70/p71 的 cold 數字同今日的 warm 直接比**；(e) 冇改 kernel/wrapper → `dit_perf_opt.cpp`/hpp/`xpu_i8_gemm.cpp`/harness 同 p72 一樣（md5 同）；`P71_OPT_PAR`、`P68_OPT_WARMUP`、`P68_OPT_FAST`、`P68_OPT_TILE`、`P69_*_SLM_CAP` 係 env toggle；(f) **bot-2 的 `std::mutex` 未帶入**（單 process/queue/handle 無影響；記 Phase 74）；(g) serial 的 MLP prologue warm0 21.566 vs warm1 17.175 有 ~25% 差異（量測雜訊／cache state；兩次都 ≫ parallel 1.14）；(h) **CPU parity 的 RoPE last-bit 差（R=2 k 2/7168、R=8 q 1/…，≤3.9e-3）係 float tree-sum 次序造成**，唔係 bug；gate 以 ref 計、兩者都 PASS；(i) 單次 run per variant；冇做 `--repeat 3+`；(j) KV prologue 6.2 ms 的 atomic 爭用係「嫌疑」未直接量度（未改 kernel 驗證）。

---

## 6. 剩餘（Phase 74）

1. **fused KV/MLP 接上 p10 pipeline**：`P10_USE_FUSED_KV=1` / `P10_USE_FUSED_MLP=1`（chunk_rows ≤ 109 / ≤ 54 的 R_t 限制已由 tile plan 解決；至今 p10 未 wire fused）→ **fused A/B vs dense/omni**；**R=8192 end-to-end**（p10 DiT，唔止 KV/MLP）。
2. **attention micro-opt**（NIMNIM old sidecar；per-step attention 16,947 ms 仍係 DiT 主體）；**p50c/d/e**；**av-vd / video-vae-encode** 的 GPU parity；**B18/B19**（owner 項）；phase51-integration.patch 對真 tree。
3. **warm 層面的 micro-opt**（可選、非 bottleneck）：KV prologue atomic fetch_max → WG-tree max（SLM reduce）；`P69_KV_SLM_CAP=131072` → KV rt=64 1 tile（131,072 B exactly；要留意 driver margin）；`P71_OPT_PAR` default 反轉；`std::mutex` warm-up key 保護（bot-2）；warm-up 想 wall 真賺 → harness timer 以外 pre-warm 或第一層後 hit；`P68_OPT_WARMUP` 的 `other` 成本能否移出 wrapper。
4. **serial branch**：保留（fallback／對照）但唔再係 default；可考慮刪除或留 toggle。
5. **狀態**：B70 開機（uptime 5:46；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 59 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p73` 保留（由 p72 `cp -a` 派生）；`/tmp/xuan-xpu-p72`、`p71`、`p70`、`p69`、`p68c`、`p68b`、`p68`、`p67`、`p66` 未改；worktree `xpu/phase73/patches/`、`samples/p73_minharness/`、`XPU_PORT_PHASE73.md`；**未 commit**。

---

## 7. 說明 / 評述

1. **本階段最重要成果**：**warm 對 warm 的乾淨 A/B**（同一 tree、只換 `P71_OPT_PAR` 0/1；同一 `--repeat 2` harness；兩次都 GATE PASS、parity 逐位同 p67–p72）→ **p71 WG-parallel 在 steady-state 全面快過 serial lane0**：KV 6.72 vs 11.61 ms（1.73×）、MLP 2.49 vs 30.37 ms（12.2×）、合計 9.21 vs 41.98 ms（4.56×）；逐 stage：KV prologue 1.76×、RoPE 4.6×、MLP prologue 15×、MLP epilogue 15.8×；gemm 兩者相同（同一 oneDNN cache hit 路徑）。
2. **外鄉人「serial 較快」的分析未獲 B70 warm 數據支持**：serial 的 ConvRot/rowmax lane0、RoPE serial 在 B70 warm 上係**慢者**（MLP prologue 17–22 ms、epilogue 12.7 ms、KV prologue 10.9–11.1 ms、RoPE 0.18 ms）；WG-parallel 的 barrier 成本被高估、lane0 serial 的單 lane 工作量被低估。**唔好 revert；保留 `P71_OPT_PAR=1`**。
3. **reconcile 結論**：p72 tree 的 `P71_OPT_PAR=0` 等價外鄉人 Phase 71/72 serial default（同 loop 次序、同 barrier 次序、同 double sqrt、同 nearbyint、同 warm-up `ensure_gemm_warmed`）；bot-2 tarball 係 p70-lineage（缺 `q_out`／xpu_i8_gemm_f32／fast epilogue／SLM cap／harness）→ 唔可以直上；p73 tree = p72 tree 原封不動（md5 未變），唯一 bot-2 差異 `std::mutex` 未帶入（單 process/queue/handle 無影響）。
4. **cold 仍然係 first-launch 成本主導**：cold KV 290–352 ms、cold MLP 300–335 ms；warm 6.7–11.6 / 2.5–30.4 ms。**cold 數字 run-to-run 波動大（p71 321.4、p72 289.9、p73 351.7／290.5）→ 只以 warm 作準**；warm 兩次 call 一致。
5. **安全**：全程單 process/queue/handle、timeout INT300+45 grace、VRAM<28 GiB、2 次 run（A→B，第一次 PASS 才做第二次）、無 retry、無第三 shape；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B；無 out-of-resources；resets/Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak 1,136 MiB、host avail min 28,643 MiB、power peak 92 W、temp 44 °C。
6. **限制**：每變體 2 次 warm；cold 波動大（只 warm 作準）；warm loop 在 D2H 前（gate 用最後 call 輸出，數值同 cold 逐位相同）；bot-2 mutex 未帶入；KV prologue atomic 爭用係嫌疑未直接量度。
7. **檔案 / 交付**（見 §8）：`XPU_PORT_PHASE73.md`、`xpu/phase73/patches/`（3 個 patch + README）、`samples/p73_minharness/`（tree/scripts/logs/runs）；`/tmp/xuan-xpu-p73` 保留；**未 commit**；未動 p72/p71/p70/p69/p68c/p68b/p68/p67 tree、bot-2/NIMNIM 原檔、owner/系統/容器。

---

## 8. 檔案 / 交付

- **報告**：`XPU_PORT_PHASE73.md`（本檔）。
- **patches（`xpu/phase73/patches/`）**：
  - `p73_build_minharness_script.patch`（`p72_build_minharness.sh` → `p73_build_minharness.sh`：目錄 `/tmp/xuan-xpu-p73`、binary `xpu_p73_minharness_{native,preflight}`；flags 不變）
  - `p73_preflight_script.patch`（p72 preflight → p73：目錄/binary 改 p73）
  - `p73_run_minharness_script.patch`（p72 run → p73：目錄/binary/tag 預設 `minharness_mlp_R64_p73_serial`；**`P71_OPT_PAR` 預設改 0（serial 變體）**；`ph73:` 行；第 8 個 positional `REPEAT` → `--repeat` 不變；timeout/monitor/gate 不變）
  - `README.md`（phase73 patches 摘要）
  - **無 kernel/wrapper patch**：`dit_perf_opt.cpp`（fe32db16…）、`dit_perf_opt.hpp`（3677dad6…）、`xpu_p57_fused_small_test.cpp`（3a9c688e…）、`xpu_i8_gemm.cpp`（6bbea47f…）**同 p72 逐一 md5 相同**（p73 tree = p72 tree 原封不動）。
- **samples（`samples/p73_minharness/`）**：
  - `tree/dit_perf_opt.cpp`（fe32db16…）、`tree/dit_perf_opt.hpp`（3677dad6…）、`tree/xpu_i8_gemm.cpp`（6bbea47f…）、`tree/xpu_p57_fused_small_test.cpp`（3a9c688e…）——全部同 p72。
  - `scripts/p73_build_minharness.sh`、`p73_preflight.sh`、`p73_run_minharness.sh`
  - `logs/`：`preflight_nogpu_R1_p73_serial.log`、`preflight_nogpu_R1_p73_par.log`、`preflight_rehearse_R64_p73_serial.log`、`preflight_reject_p73.log`、`p73_cpu_parity.log`、`minharness_native_build.log`、`minharness_preflight_build.log`（0 行）
  - `tests/`：`test_p71_par.cpp`、`test_p71_par2.cpp`（拷貝到 p73 tests；p73 binary `test_p73_par`／`test_p73_par2` 在 B70）
  - `runs/minharness_mlp_R64_p73_serial/{harness.log, gate.log, mon.log, host_mem.log, env_snapshot.txt, rc.txt, wall.txt}`
  - `runs/minharness_mlp_R64_p73_parallel/{harness.log, gate.log, mon.log, host_mem.log, env_snapshot.txt, rc.txt, wall.txt}`
- **B70 tmp**：`/tmp/xuan-xpu-p73`（由 `/tmp/xuan-xpu-p72` `cp -a`；src fe32db16…、harness 3a9c688e…、hpp 3677dad6…、native 88e8d1e5…、preflight 7457de19…、p73_*.sh、logs/、runs/minharness_mlp_R64_p73_{serial,parallel}/）保留；`/tmp/xuan-xpu-p72`、`p71`、`p70`、`p69`、`p68c`、`p68b`、`p68`、`p67`、`p66` 未改。
- **未 commit**（worktree 只加 `XPU_PORT_PHASE73.md`、`xpu/phase73/`、`samples/p73_minharness/`）。
