# XPU 第七十二階段：Phase 72 warm vs cold separation（P71 lane0/warm-up）單次 gated R=64 run（**GATE PASS；warm 呼叫 KV 7.23 ms／MLP 1.98 ms — 比 cold 快 40×／153×，Phase 71「mixed timing」證實係 first-launch cold cost 污染**）

日期：2026-12-25（CST 18:13–18:30；UTC 10:13–10:30）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p72`（由 `/tmp/xuan-xpu-p71` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p71`、`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1、g++ 13.3.0、uptime 5:18→5:22（同 12:54 +08 開機）。**pre-run baseline（10:16:46Z 手動）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU util 0% / mem 228 MiB / power 58 W / temp 42 °C / host avail 29,073 MiB / leftover procs=0；run gate baseline（10:16:55Z）resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,079 MiB、GPU mem 228、power 59、temp 42。**

> **本階段結論（一句）**：**唔改 kernel、只加最少量 harness change**（`--repeat N`：同一 process／同一 queue，第一次 call = cold（原 p71 路徑），之後同一 buffers 再 call `repeat` 次 = warm，逐次印 `[P68REP]` 的 wall + wrapper stage breakdown；parity gate 由最後（warm）call 的輸出計，數值同 p71 逐位相同）→ build 0 err / 0 warn、ASan `--no-gpu` preflight/rehearse/reject 全 rc=0 → **單次** gated native R=64 run（新 tag `minharness_mlp_R64_p72_warmcold`、env 同 p71、`--repeat 2`）：**rc=0、wall 1.2505 s、GATE PASS、gate failures=0、parity 逐位同 p67–p71**（KV q/k/v 2.908220e-03 / 2.862497e-03 / 1.724066e-03、MLP delta 1.149935e-04）。**warm 呼叫：fused_kv 7.23 ms（cold 289.92；40× 快）、fused_mlp 1.98 ms（cold 302.78；153× 快）** — KV prologue 6.72（cold 111.35）／RoPE 0.037（cold 154.69）／gemm 0.47；MLP prologue 0.85／gemm 0.53／epilogue 0.581（cold 252.85）。**Phase 71 的「mixed timing」係 first-launch cold cost（module load／首次 touch）污染：KV 97.5%、MLP 99.3% 的 cold 數字係 cold 開銷**；steady-state 下 WG-parallel（P71_OPT_PAR=1）既快又唔再有慢咗嘅跡象（但 p70 的 serial 數字同樣係 cold，**唔可以** 由此得出 parallel vs serial 的 steady-state 對比 — 要 Phase 73 用 warm 對 warm 比）。resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak **1,136 MiB**、host avail min **28,658 MiB**、power peak **89 W**、temp 44 °C、無事故、無 retry、無第二 run/shape。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 231）** | 由 `/tmp/xuan-xpu-p71` `cp -a` → `/tmp/xuan-xpu-p72`（不改 p71/p70 validated tree、bot-2/NIMNIM 原檔、不 commit）；讀 Phase 71 report/patches/scripts/tree；檢查 harness 參數（`--mlp-blocks`：只係第一個 MLP call 之後再做 MLP timing block，唔 cover KV、唔印 stage 拆解，**唔適合**做 KV+MLP 的 warm/cold 對照）→ **最小改 harness**：加 `--repeat <n>`（default 0，0 = p71 行為逐 bit 不變）：KV wrapper 與 MLP wrapper 第一次 call（cold）後，同一 device buffers 再 call `n` 次（warm），逐次印 `[P68REP] kind=kv|mlp call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… rope=…|epilogue=…`；**唔改 kernel source**（`dit_perf_opt.cpp` fe32db16… 原封不動）；build native+ASan（icpx -fsycl + dnnl link；0 err / 0 warn）；ASan `--no-gpu` preflight（default R=1、p71 env R=1、`--repeat 1` R=1、rehearse R=64、reject-test）全 rc=0；確認 native 無 ASan（`__asan`=0）、preflight `__asan`=688；**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p72_warmcold`、env 同 p71、`--repeat 2`、INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor/gate 完整）；記錄 cold/warm 逐 stage timing/parity/health；寫 `XPU_PORT_PHASE72.md`、`xpu/phase72/patches/`、`samples/p72_minharness/`；不 commit。 |
| **harness 改動（最小；`p72_harness_warmcold_repeat.patch`；`xpu_p57_fused_small_test.cpp` ee648d32… → 3a9c688eb0bc7312e72926c0bcaa9085）** | (1) `CaseCfg` 加 `int32_t repeat = 0;`（PHASE72，timing only）；(2) argv 加 `--repeat <n>`；(3) 第一個 KV call（cold，含基準的 `fused_kv … wall_ms=…`／`profile_ms` 行）之後、D2H 之前：對同一 `d_x`＋`d_q/d_k/d_v` 做 `repeat` 次 `launch_fused_kv_projection`，每次印 `fused_kv[warm call k] ok=… launches=… wall_ms=…` + `[P68REP] kind=kv call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… rope=…`；(4) 第一個 MLP call（cold）之後、`--mlp-blocks` 之前：同一 buffers `d_delta` 再 call `repeat` 次 `launch_fused_mlp_swiglu`，印 `fused_mlp[warm call k] …` + `[P68REP] kind=mlp call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… epilogue=…`；(5) `[harness] asan_build=… R=%d repeat=%d` 加印 repeat。(6) **冇改**：kernel、wrapper（`dit_perf_opt.cpp`/hpp/xpu_i8_gemm.cpp 不變）、`--mlp-blocks` 語意、gate/ref、tile plan、`P66_PROFILE*`、`P71_OPT_PAR`/`P68_OPT_WARMUP` env 語意。**註**：warm loop 在 D2H 之前，故 gate 的 parity 數字來自最後（warm）call 的輸出；cold 與 warm 的 kernel 算術相同（決定性），數值同 p71 逐位一致（見 §4.4）→ 同時印證 warm re-run 輸出同 cold 逐位相同。 |
| **為何唔用 `--mlp-blocks 1`** | p64 harness 的 `--mlp-blocks` 只係 **MLP wrapper** 嘅「timing block」（第一個 MLP call 後再做 N 次 MLP），**唔包 KV**，**唔會再印 stage breakdown 行**（只印 `fused_mlp[timing blk k] … wall_ms`），所以唔可以用嚟同時分離 KV＋MLP 的 cold/warm，亦唔會有各 stage（prologue/gemm/rope/epilogue）拆解。`--mlp-blocks` 保留原狀（default 0），本階段唔用。 |
| **build（`p72_build_minharness.sh`，icpx 2026.2.1 + dnnl 2026.1.1）** | preflight rc=0、native rc=0、**0 errors / 0 warnings**（兩個 build log 0 行，d41d8cd9…）。md5：native **96a88349ddb3b64b93bf6c9b72e78df7**、preflight **a044c3f6c37ff84d59e9d577f375cbc3**；src `dit_perf_opt.cpp` **fe32db169cfb27d5542a76a73d1e52f1**（未改）、hpp **3677dad657e1721e0115bb63016473aa**（未改）、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）、harness **3a9c688eb0bc7312e72926c0bcaa9085**（p72 改動）。native `__asan`=**0**、DeviceSanitizer strings=0；preflight `__asan`=**688**；`nm` → `T xpu_i8_gemm_bf16`（0x428280）、`T xpu_i8_gemm_f32`（0x428e20）；`xpu_i8_gemm_f32` ref=1；`ldd \| grep -ci dnnl`=1。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device；最終 binary）** | (a) default R=1：`RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p72.log` → **rc=0、wall 1.517 s**；ref_kv 155.2／ref_mlp 307.6 ms；gate failures=0；log `15b75073…`。(b) p71 env（`P71_OPT_PAR=1 P68_OPT_WARMUP=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`）R=1 → **rc=0、wall 1.514 s**；log `d4c07ebb…`。(c) `--no-gpu --mlp --R 1 --S 128 --Sp 128 --repeat 1` → **rc=0**（`repeat=1` 有印；no-gpu 唔會行 warm loop，安全）；log `bad879c7…`。(d) rehearse R=64（REHEARSE=1 DUMP_ROWS=1）→ **rc=0、wall 30.7 s**；`REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`；bounds ok=1；log `11757504…`。(e) reject `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0、rc=0**；log `20ca3f07…`。 |
| **B70 baseline（run 前；10:16:46Z 手動；10:16:55Z gate baseline）** | 手動：resets=0 oops=0 oom=0 zombies=0 healthy=3、GPU util 0% / mem 228 MiB / power 58 W / temp 42 °C、host avail 29,073 MiB、uptime 5:22、leftover=0。**gate baseline（10:16:55Z）**：resets=0 oops=0 oom=0 zombies=0 healthy=3 avail **29,079 MiB**、GPU mem 228（min 228 max 228）、power 59、temp 42、nodata=1、leftover p72 procs=0。**baseline clean → 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p72_warmcold`** | `cd /tmp/xuan-xpu-p72 && bash ./p72_run_minharness.sh minharness_mlp_R64_p72_warmcold 300 64 0 128 128 0 2`（script 預設 `P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；argv `--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --repeat 2 --dump-rows`）。10:16:56Z–10:16:58Z。**rc=0、wall 1.250505116 s、GATE: PASS、gate failures=0**。 |
| **cold call（第一次 call；p72 實測）** | `fused_kv ok=1 launches=6 wall_ms=289.931`：`[P68PROF] kv wrapper_ms=289.921 stages_ms=266.553 prologue=111.346 gemm=0.519 rope=154.688 alloc_free=0.177 final_wait=0.002 other=23.189`；`fused_mlp ok=1 launches=4 wall_ms=302.789`：`mlp wrapper_ms=302.782 stages_ms=254.109 prologue=0.670 gemm=0.584 epilogue=252.854 alloc_free=0.621 final_wait=0.001 other=48.052`。**（同 p71 一樣：cold = first-launch 成本主導）** |
| **warm call（warm0／warm1；`--repeat 2`）** | **KV**：warm0 `[P68REP] kind=kv call=warm0 wall_ms=7.235 stages_ms=7.225 prologue=6.722 gemm=0.465 rope=0.037`、warm1 `wall_ms=7.228 … prologue=6.725 gemm=0.460 rope=0.037`（兩個幾乎一致 → steady-state 穩定）。**MLP**：warm0 `[P68REP] kind=mlp call=warm0 wall_ms=1.982 stages_ms=1.958 prologue=0.847 gemm=0.530 epilogue=0.581`、warm1 `wall_ms=1.945 … prologue=0.838 gemm=0.515 epilogue=0.579`。**cold→warm：KV 289.921 → 7.231 ms（40.1× 快，cold 開銷 282.69 ms = 97.5%）；MLP 302.782 → 1.979 ms（153× 快，cold 開銷 300.80 ms = 99.3%）**。 |
| **cold vs warm 逐 stage（KV）** | prologue **111.346 → 6.722 ms**（−104.6；16.6× 快）；rope **154.688 → 0.037 ms**（−154.65；~4,180×）；gemm 0.519 → 0.465（hit 後穩定，差異細）；other（=warm-up 的 oneDNN JIT + misc）**23.189 → 0.005**（warm 唔再 JIT）；alloc_free 0.177 → 0.002。**KV 的 cold 開銷 282.7 ms ≈ prologue 104.6 + rope 154.7 + other 23.2（=100%）**。 |
| **cold vs warm 逐 stage（MLP）** | prologue 0.670 → 0.847（+0.18；sub-ms，兩次都係 warm 類（compact prologue kernel 已被 KV 首次 launch 過），屬量測變異）；gemm 0.584 → 0.530；epilogue **252.854 → 0.581 ms**（−252.27；~435× 快）；other（warm-up JIT）**48.052 → 0.005**；alloc_free 0.621 → 0.015。**MLP 的 cold 開銷 300.8 ms ≈ epilogue 252.3 + other 48.0 + alloc 0.6**。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / 7168；KV v **1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / 7168；MLP delta **1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / 5376。**逐位同 p67/p68/p69/p70/p71 validated**。ALLROWS finite q=1 k=1 v=1 rows=64；delta=1 rows=64。 |
| **monitor（0.5 s xpu-smi + host mem；mon.log 47c44185…；5 samples）** | 0% / 228 MiB / 59 W / 42 °C → 0% / **482 MiB**（H2D）→ 0% / **1,136 MiB**（peak）/ **89 W** / 44 °C → 0% / 228 MiB / 61 W / 43 °C。**VRAM peak 1,136 MiB** ≪ 28 GiB（同 p71）；power peak **89 W**；temp 44 °C；host MemAvailable **min 28,658 MiB**（host_mem.log 161e1fc8…；baseline 29,079、收尾 29,007）→ headroom 充足。 |
| **health（跑後 gate.log after 10:16:58Z；手動 10:17:06Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p72 procs=0；GPU util 0%、mem 228 MiB、power 58 W、temp 42 °C、uptime 5:22、xpu-smi ps No data；`/tmp/xuan-xpu-p71`（src fe32db16…、native 9804765a…、hpp 3677dad6…、harness ee648d32…）未變；`/tmp/xuan-xpu-p72` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **結論** | (1) **Phase 71「mixed timing」係 first-launch cold cost 污染**：warm steady-state 下，p71 的 lane0 WG-parallel 各 stage 全部 < 7 ms（KV rope 0.037、MLP epilogue 0.581、KV prologue 6.72、MLP prologue 0.85）；p71 所見的「RoPE 165→186 ms」「epilogue 217→255 ms」「KV prologue 111 ms」係 cold 首次 launch 成本（module load／首次 touch），唔係 kernel 算術。**cold 開銷佔 cold 數字的 97.5%（KV）／99.3%（MLP）**。(2) **Steady-state 下 WG-parallel 有效且極快**（warm：KV 7.2 ms、MLP 2.0 ms、合計 9.2 ms vs cold 592.7 ms）；但 **p70 的 serial 數字同樣係 cold**，所以「parallel vs serial」的 steady-state 對比**未**由本階段得出（要 Phase 73 warm 對 warm 比）。(3) 仍慢（warm 尺度）：**KV prologue 6.72 ms（2 tiles）相對 MLP prologue 0.85 ms（1 tile）仍 ~8× 大**（同一 compact kernel，KV 2×32 行 vs MLP 1×64 行；嫌疑仍係 atomic fetch_max 256-lane 爭用／2 tile 結構）；gemm 0.46–0.53 與多數 stage 已到尾聲。→ Phase 73：外鄉人修正版 RoPE/epilogue/atomic/warm-up、warm 對 warm 的 parallel vs serial A/B、R=8192 p10、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。**註（coordinator FYI msg_265450efe591）**：外鄉人最新已改為 **lane0 serial ConvRot/rowmax + RoPE serial default（parallel opt-in）+ GEMM warm-up default true + mutex warmed keys**（「WG-parallel 其實慢過 serial」係分析，未 B70）— 該版本**待 Phase 73 驗證**；本報告 p72 數據係用 Phase 71 tree（WG-parallel default + warm-up、未換版）量度。 |
| **剩餘（Phase 73）** | (a) **warm 對 warm 的 A/B**：`P71_OPT_PAR=0`（serial p70）vs `P71_OPT_PAR=1`（p72 parallel）在同一 warm 條件（`--repeat 2`）下比各 stage → 才可判斷 parallel 是否真的比 serial 快（本階段只證明「cold 污染」）。(b) **外鄉人修正版**：RoPE（sub-group shuffle、float、lane0 sqrt）、epilogue（group_barrier 次數）、KV prologue atomic fetch_max → WG-tree max per group（唔用 atomic）；(c) warm-up：想 wall 真賺要喺 harness timer 以外 pre-warm（或第一層 call 後 hit）＋ `g_warmed_gemm_keys` 加 mutex；(d) fused A/B vs dense/omni；**R=8192 p10 end-to-end**；attention micro-opt；p50c/d/e；av-vd / video-vae-encode GPU parity；B18/B19；phase51-integration.patch 對真 tree。詳見 §6。 |

---

## 1. 背景 / 本階段目標（item 231）

- Phase 71（PASS，但 timing 混合）：reconcile bot-2 Phase 70 lane0 WG-parallel（`P71_OPT_PAR=1`）＋ GEMM warm-up（`P68_OPT_WARMUP=1`）到 p70 tree；gated native R=64 run **GATE PASS、parity 逐位同 p67–70**；timing：fused_kv 321.422 ms（p70 237.791；prologue 111.454 / gemm 0.524 / rope 185.892）、fused_mlp 302.941 ms（p70 281.972；prologue 0.678 / gemm 0.559 / epilogue 254.638）；MLP prologue −96%（28×）但 KV RoPE +61.6%、MLP epilogue +17.1%、KV prologue +8.9% 係「慢咗」；最可能係 **首次 launch/cold cost 污染**（同一個 compact prologue kernel：KV 2 tiles 111.454 vs MLP 1 tile 0.678，差 160×）。
- 本階段**唔改 kernel**；只做 **warm vs cold 量測**：在同一 process／同一 queue，先做一次冷 call（cold），再同一 buffers 再做一次／多次 timed call（warm），分別記錄 total 及各 stage timing（prologue/gemm/rope/epilogue/other/warmup），分開 cold/warm；保持 parity output 不變（比較只對 ref；timing 分 cold/warm）。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；**單 process/queue/handle**；timeout INT 300 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI、SLM ≤ runtime cap（131,072 B）**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysctl reset、不 reboot/poweroff、不 kill owner 容器；**只做一次 gated run**。

---

## 2. tree 準備 / harness 改動（最小；唔改 kernel）

### 2.1 來源與 md5（B70）

| 檔案 | p71 tree（起點） | p72 tree（本階段） | 備註 |
|---|---|---|---|
| `src/dit_perf_opt.cpp` | fe32db16… | **fe32db169cfb27d5542a76a73d1e52f1** | **未改**（kernel / wrapper 原封不動） |
| `include/xpu_dit_perf_opt/dit_perf_opt.hpp` | 3677dad6… | **3677dad657e1721e0115bb63016473aa** | 未改 |
| `src/xpu_i8_gemm/xpu_i8_gemm.cpp` | 6bbea47f… | **6bbea47fa37c8d86cf7b27d06ea023ab** | 未改 |
| `src/xpu_p57_fused_small_test.cpp`（harness） | ee648d32… | **3a9c688eb0bc7312e72926c0bcaa9085** | **只加 `--repeat`（warm/cold 分離）** |
| native bin | 9804765a…（p71） | **96a88349ddb3b64b93bf6c9b72e78df7** | p72 |
| preflight bin（ASan） | 3a851672…（p71） | **a044c3f6c37ff84d59e9d577f375cbc3** | p72 |

- `/tmp/xuan-xpu-p72` = `cp -a /tmp/xuan-xpu-p71`；`/tmp/xuan-xpu-p72/src/xpu_p57_fused_small_test.p71.cpp` 留 p71 原件備份（ee648d32…）；`src/dit_perf_opt.p70.cpp`、`src/dit_perf_opt.p69.cpp` 等舊備份保留。`/tmp/xuan-xpu-p71` 完全未改（md5 同 p71 記錄）。
- **harness patch**：`xpu/phase72/patches/p72_harness_warmcold_repeat.patch`（a/`src/xpu_p57_fused_small_test.cpp` ee648d32 → b/ 3a9c688e…；`patch -p1` dry-run 對 p71 copy PASS；實際套用後 md5 = 3a9c688e… 逐 byte 相同）。
- **scripts patch**（`xpu/phase72/patches/`）：`p72_build_minharness_script.patch`、`p72_preflight_script.patch`、`p72_run_minharness_script.patch`（p71 scripts → p72：目錄 `/tmp/xuan-xpu-p72`、binary `xpu_p72_minharness_{native,preflight}`、tag 預設 `minharness_mlp_R64_p72_warmcold`；run script **加第 8 個 positional `REPEAT`（default 0）→ 傳 `--repeat ${REPEAT}` 給 harness**；env_snapshot 加 `--repeat` 欄、`ph72:` 行；timeout/monitor/gate 不變）。`patch -p1` dry-run 全 PASS，套用後 md5 同 p72 相同（0feaa551… / 04b618c8… / 44a9bba8…）。

### 2.2 harness 改動（全部，`--repeat`；default 0 = p71 行為逐 bit 不變）

1. `CaseCfg`：加 `int32_t repeat = 0;  // PHASE72: extra timed warm calls (after the 1st cold call) of BOTH the KV and MLP wrappers; timing only`。
2. argv：`else if (!std::strcmp(argv[i], "--repeat")) cc.repeat = std::atoi(argv[++i]);`。
3. `[harness] asan_build=%d no_gpu=%d run_mlp=%d suite=%d R=%d repeat=%d`（加印 repeat）。
4. **KV warm loop**（放在第一個（cold）KV call 的 `fused_kv …` + `profile_ms` 行與 `stop_or_over_check()` 之後、D2H q/k/v 之前）：
   `for (int32_t rp = 0; rp < cc.repeat; ++rp) { FusedKvResult kw; auto tw0 = high_resolution_clock::now(); bool okw = launch_fused_kv_projection(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_cos, d_sin, d_q, d_k, d_v, R, S, Sp, row_offset, vscale, cfg, &kw); double kw_ms = …; printf("fused_kv[warm call %d] ok=%d err='%s' launches=%lld wall_ms=%.3f\n", rp, (int)okw, kw.err.c_str(), (long long)kw.kernel_launches, kw_ms); if (!okw) return 3; printf("[P68REP] kind=kv call=warm%d wall_ms=%.3f stages_ms=%.3f prologue=%.3f gemm=%.3f rope=%.3f\n", rp, kw_ms, kw.prof_prologue_ms + kw.prof_gemm_ms + kw.prof_rope_ms, kw.prof_prologue_ms, kw.prof_gemm_ms, kw.prof_rope_ms); stop_or_over_check(); }`。
5. **MLP warm loop**（放在第一個（cold）MLP call 之後、`--mlp-blocks` 之前）：對 `launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mw)` repeat 次，印 `fused_mlp[warm call k] …` + `[P68REP] kind=mlp call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… epilogue=…`。
6. **唔改**：kernel 算術、wrapper 的 stage timer（`P66_PROFILE*` 語意）、tile plan、gate/ref、`--mlp-blocks` 語意、`P71_OPT_PAR`/`P68_OPT_WARMUP`/`P68_OPT_*`/`P69_*_SLM_CAP`。

**語意澄清（重要）**：warm loop 喺 D2H 之前 → D2H（`d_q/d_k/d_v`、`d_delta`）與 gated parity 係 **最後一次（warm）call 的輸出**；因為 kernel 算術決定性（相同輸入、相同 weights、相同 tile plan），數值同 cold／p71 **逐位相同**（見 §4.4），所以 gate 唔變、parity 結果唔變。cold call 的 wall／stage 行（`fused_kv ok=… wall_ms=…`、`fused_kv profile_ms …`、`[P68PROF] kv wrapper_ms=…`）就係 cold 值；`[P68REP]` 行 = warm 值。**`fused_kv`/`fused_mlp` 的 `wall_ms` 與 `profile_ms` 行仍然係第一個 call（cold）的**（如 p71）；warm 的 total 用 `[P68REP]` 的 `wall_ms`（= wrapper 外 wall，與 `fused_kv … wall_ms` 同計法）；warm 各 stage 用 `[P68REP]` 行。warm 的 `[P68PROF] … wrapper_ms=… stages_ms=… prologue=…` 行亦會出現（wrapper 每次 call 都印），所以亦可以用 `[P68PROF] … wrapper_ms` 來核對 `[P68REP] wall_ms`（例如 warm0 KV：wrapper_ms 7.231 vs `[P68REP] wall_ms 7.235`，差 = harness 計時 overhead）。

### 2.3 安全 WI / SLM（不變；`P68_OPT_FAST=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1`；R=64）

| kernel | 每 WG SLM | 每 row WI | 本階段 rt | launch SLM | launch WI | tiles @ R=64 | 備註 |
|---|---:|---:|---:|---:|---:|---:|---|
| KV prologue（compact，parallel butterfly） | 2,048 B | 256 | **32** | 65,536 B | 8,192 | 2 | `P69_KV_SLM_CAP=65536` |
| KV qkv GEMM | — | — | 32 | — | — | 2 calls | oneDNN/XMX；warm-up 先 1 call |
| KV RoPE/gather（parallel branch，wg=32） | 256 B/WG | 56×32 = 1,792 | 32（rt_rope=54） | 256 B/WG | **57,344** | 2 launches | ≤ 98,304 ✓ |
| MLP prologue（compact，parallel butterfly） | 2,048 B | 256 | **64** | **131,072 B = cap 剛好** | 16,384 | **1** | 同 p70 |
| MLP fast epilogue（parallel butterfly+rowmax） | 1,024 B | 256 | 64 | 65,536 B | 16,384 | **1** | sw_temp global f32 3.67 MB |
| MLP fc1/fc2 GEMM | — | — | 64 | — | — | 2 calls | warm-up 先 2 calls |

- 全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap）；**warm loop 用同一 tile plan（plan 行在 warm call 也印，`rt=32 tiles=2 … opt_par=1 warmup=1`；MLP `rt=64 tiles=1 …`）**，所以同一樣 WI/SLM 上限。**如上一個 call 一樣，冇 out-of-resources、冇 launch fail。**
- warm-up dummy buffers：KV qkv ~117 MB、MLP fc1 154 MB + fc2 77 MB + out 3.7 MB → VRAM peak **1,136 MiB**（同 p71，≪28 GiB）。

---

## 3. build / ASan 預檢（無 CPU parity 測試：冇改 kernel；harness 改動由 `--no-gpu` + `--repeat 1` preflight 覆蓋）

### 3.1 build（`p72_build_minharness.sh`，B70 `/tmp/xuan-xpu-p72`）

- preflight build rc=0、native build rc=0、**0 errors / 0 warnings**（兩個 log 0 行）。
- md5：preflight **a044c3f6c37ff84d59e9d577f375cbc3**、native **96a88349ddb3b64b93bf6c9b72e78df7**；src fe32db16…（未改）、hpp 3677dad6…（未改）、`xpu_i8_gemm.cpp` 6bbea47f…（未改）、harness 3a9c688e…（改）。
- `nm`：preflight `__asan`=**688**、native `__asan`=0、native DeviceSanitizer strings=0；`T xpu_i8_gemm_bf16` 0x428280、`T xpu_i8_gemm_f32` 0x428e20；`xpu_i8_gemm_f32` ref=1；`ldd | grep -ci dnnl`=1。
- **無 compile error**（harness 改動只係普通 C++：用返 `std::chrono::high_resolution_clock`、`printf`、`FusedKvResult`/`FusedMlpResult` 的 `prof_*_ms` 欄，同原 cold 行的計法一樣；冇新 SYCL kernel code）。

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device；最終 binary）

| 測試 | 命令 | rc | wall | 結果 / log |
|---|---|---:|---:|---|
| default R=1 | `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p72.log bash ./p72_preflight.sh` | **0** | 1.517 s | ref_kv 155.2／ref_mlp 307.6 ms；gate failures=0；log `15b75073…` |
| p71 env R=1 | 同上 + `P71_OPT_PAR=1 P68_OPT_WARMUP=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1` | **0** | 1.514 s | gate failures=0；log `d4c07ebb…` |
| `--repeat 1` R=1（`--no-gpu`） | `./bin/xpu_p72_minharness_preflight --no-gpu --mlp --R 1 --S 128 --Sp 128 --repeat 1` | **0** | — | `[harness] … repeat=1`、`SUMMARY: gate failures=0`；no-gpu 唔行 warm loop（queue 未開）；log `bad879c7…` |
| rehearse R=64 | `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` | **0** | 30.7 s | `REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`；bounds ok=1；log `11757504…` |
| reject-test | `--no-gpu --reject-test --R 1 --S 8` | **0** | — | **7/7 PASS、failures=0**；log `20ca3f07…` |

- 註：rehearse 係 p64 靜態 plan（唔知 opt env），同 p71；實際 wrapper（GPU run）行 fast plan（§4.2 tile plan 行）。**冇 ASan 報告**（全部 rc=0、冇 ASan stack）。

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p72_warmcold`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p72
bash ./p72_run_minharness.sh minharness_mlp_R64_p72_warmcold 300 64 0 128 128 0 2
```
- script 預設 env（同 p71）：`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`。
- argv（script 傳給 native）：`--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --repeat 2 --dump-rows`；timeout `INT 300 + 45 s grace`；單 process / 單 queue / 單 handle；monitor 0.5 s xpu-smi + host mem；gate baseline/after；leftover p72 procs；無 retry。
- 時間：gate baseline **10:16:55Z**；run **10:16:56Z–10:16:58Z**；gate after 10:16:58Z；手動 health 10:17:06Z。
- env_snapshot（fff6a759…）：同上 env、`--repeat 2`；bin md5 96a88349…；harness 3a9c688e…；src fe32db16…；hpp 3677dad6…。

### 4.2 結果（`runs/minharness_mlp_R64_p72_warmcold/harness.log`，md5 4d52cec1…；原文重點）

```
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
ref_kv(h_dlw) ok=1 err='' host_ms=23.076
ref_mlp(h_dlw) ok=1 err='' host_ms=45.853
[STAGE] H2D copies END 37.1 ms
[STAGE] device memsets END 0.6 ms
pointer audit OK: host dlw=… device dlw=… (disjoint; host->ref, device->wrapper)
[P68PROF] kv tile plan: R=64 rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=57344 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1
[P68PROF] kv gemm call tile=0 rows=32 M=32 K=5376 N=21504 call_ms=0.259 cache_hit=1 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] kv gemm call tile=1 rows=32 M=32 K=5376 N=21504 call_ms=0.260 cache_hit=1 cache_miss=0 rc=0 impl='jit:gemm:any'
[P68PROF] kv wrapper_ms=289.921 stages_ms=266.553 prologue=111.346 gemm=0.519 rope=154.688 alloc_free=0.177 final_wait=0.002 other=23.189
[STAGE] fused_kv device END 289.9 ms
fused_kv ok=1 err='' launches=6 wall_ms=289.931
fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'
fused_kv profile_ms prologue=111.346 gemm=0.519 rope=154.688
[P68PROF] kv tile plan: … opt_par=1 warmup=1
[P68PROF] kv gemm call tile=0 … call_ms=0.231 cache_hit=1 cache_miss=0 rc=0 impl='jit:gemm:any'
[P68PROF] kv gemm call tile=1 … call_ms=0.234 cache_hit=1 cache_miss=0 rc=0 impl='jit:gemm:any'
[P68PROF] kv wrapper_ms=7.231 stages_ms=7.225 prologue=6.722 gemm=0.465 rope=0.037 alloc_free=0.002 final_wait=0.000 other=0.005
fused_kv[warm call 0] ok=1 err='' launches=6 wall_ms=7.235
[P68REP] kind=kv call=warm0 wall_ms=7.235 stages_ms=7.225 prologue=6.722 gemm=0.465 rope=0.037
[P68PROF] kv wrapper_ms=7.226 stages_ms=7.222 prologue=6.725 gemm=0.460 rope=0.037 alloc_free=0.001 final_wait=0.000 other=0.003
fused_kv[warm call 1] ok=1 err='' launches=6 wall_ms=7.228
[P68REP] kind=kv call=warm1 wall_ms=7.228 stages_ms=7.222 prologue=6.725 gemm=0.460 rope=0.037
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[P68PROF] mlp tile plan: R=64 rt=64 tiles=1 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1
[P68PROF] mlp gemm call tile=0 kind=fc1 M=64 K=5376 N=28672 call_ms=0.317 cache_hit=1 cache_miss=2 rc=0 impl='jit:gemm:any'
[P68PROF] mlp gemm call tile=0 kind=fc2 M=64 K=14336 N=5376 call_ms=0.267 cache_hit=1 cache_miss=0 rc=0 impl='jit:gemm:any'
[P68PROF] mlp wrapper_ms=302.782 stages_ms=254.109 prologue=0.670 gemm=0.584 epilogue=252.854 alloc_free=0.621 final_wait=0.001 other=48.052
[STAGE] fused_mlp device END 302.8 ms
fused_mlp ok=1 err='' launches=4 wall_ms=302.789
fused_mlp xmx=1 xmx_calls=2 xmx_rc=0 epilogue_launches=1 gemm_impl='jit:gemm:any'
fused_mlp profile_ms prologue=0.670 gemm=0.584 epilogue=252.854
…（warm call 0 / 1）…
[P68PROF] mlp wrapper_ms=1.979 stages_ms=1.958 prologue=0.847 gemm=0.530 epilogue=0.581 alloc_free=0.015 final_wait=0.000 other=0.005
fused_mlp[warm call 0] ok=1 err='' launches=4 wall_ms=1.982
[P68REP] kind=mlp call=warm0 wall_ms=1.982 stages_ms=1.958 prologue=0.847 gemm=0.530 epilogue=0.581
[P68PROF] mlp wrapper_ms=1.943 stages_ms=1.932 prologue=0.838 gemm=0.515 epilogue=0.579 alloc_free=0.008 final_wait=0.000 other=0.003
fused_mlp[warm call 1] ok=1 err='' launches=4 wall_ms=1.945
[P68REP] kind=mlp call=warm1 wall_ms=1.945 stages_ms=1.932 prologue=0.838 gemm=0.515 epilogue=0.579
ALLROWS finite delta=1 rows=64
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=289.9ms mlp=302.8ms ref_kv=23.1ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1
SUMMARY: gate failures=0
```
- `RESULT` 行的 `model wall kv=289.9ms mlp=302.8ms` 係第一個（cold）call 的 wall（harness 原有計法，同 p71 一樣）；warm = `[P68REP] wall_ms`（KV 7.235／7.228；MLP 1.982／1.945）。
- tile plan（cold 與 warm 每個 call 都印，內容相同）：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=57344 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`。
- GEMM：cold KV tile0 M=32 0.259 hit（cache_miss=1）、tile1 0.260 hit；cold MLP fc1 M=64 f32 0.317 hit（cache_miss=2 = warm-up 嗰兩個）、fc2 0.267 hit；**warm call 全部 hit、cache_miss=0**（KV 0.231/0.234、MLP fc1 0.324/0.308、fc2 0.207/0.207）。

### 4.3 cold vs warm 逐 stage 表（本 run 實測；ms）

**fused_kv**

| 項目 | cold（第一 call） | warm0 | warm1 | cold→warm | 倍數 | 備註 |
|---|---:|---:|---:|---:|---:|---|
| wrapper wall | **289.921** | **7.231** | **7.226** | −282.69 | **40.1×** | warm ≥2 次一致 |
| harness wall_ms | 289.931 | 7.235 | 7.228 | — | — | 差 = 計時 overhead |
| prologue（2 tiles） | **111.346** | **6.722** | **6.725** | −104.62 | 16.6× | cold 含 first-launch／首次 touch |
| gemm（2 calls；hit） | 0.519 | 0.465 | 0.460 | −0.05 | — | oneDNN/XMX；warm 全 hit |
| rope（2 launches） | **154.688** | **0.037** | **0.037** | −154.65 | ~4,180× | **cold = 首次 launch 成本主導** |
| alloc_free | 0.177 | 0.002 | 0.001 | — | — | — |
| final_wait | 0.002 | 0.000 | 0.000 | — | — | — |
| other（=warm-up oneDNN JIT + misc） | **23.189** | 0.005 | 0.003 | −23.18 | — | **warm-up 的 JIT 成本在 warm 消失（已 cache hit）** |
| launches | 6 | 6 | 6 | — | — | 同一 tile plan |

**fused_mlp**

| 項目 | cold（第一 call） | warm0 | warm1 | cold→warm | 倍數 | 備註 |
|---|---:|---:|---:|---:|---:|---|
| wrapper wall | **302.782** | **1.979** | **1.943** | −300.80 | **153×** | warm 兩次一致 |
| harness wall_ms | 302.789 | 1.982 | 1.945 | — | — | — |
| prologue（1 tile） | 0.670 | 0.847 | 0.838 | +0.18 | — | sub-ms；兩次都係 warm 類（compact prologue kernel 已被 KV 首次 launch 過）；屬量測變異 |
| gemm（fc1+fc2；hit） | 0.584 | 0.530 | 0.515 | −0.05 | — | warm 全 hit |
| epilogue（1 launch） | **252.854** | **0.581** | **0.579** | −252.27 | ~435× | **cold = 首次 launch 成本主導** |
| alloc_free（含 d_sw_temp） | 0.621 | 0.015 | 0.008 | — | — | — |
| final_wait | 0.001 | 0.000 | 0.000 | — | — | — |
| other（=warm-up oneDNN JIT） | **48.052** | 0.005 | 0.003 | −48.05 | — | warm 唔再 JIT |
| launches | 4 | 4 | 4 | — | — | 同一 tile plan |

**cold 開銷分解（cold − warm；≈100%）**

| | cold − warm（ms） | = prologue | + rope | + epilogue | + other（JIT） | + alloc | 佔 cold % |
|---|---:|---:|---:|---:|---:|---:|---:|
| KV | **282.69** | 104.62 | 154.65 | — | 23.18 | 0.18 | **97.5%** |
| MLP | **300.80** | −0.18（cold 較快） | — | 252.27 | 48.05 | 0.61 | **99.3%** |

> cold 開銷幾乎全部 = 首次 launch／首次 touch 的固定成本（module load、首次 device code fetch、cache 冷）+ warm-up 前（cold call）的 oneDNN JIT（23.2／48.1 ms，係 warm-up 設計上的「移入 other」成本）；warm 之後各 stage 就係真正的 kernel 算術時間：**KV 7.2 ms、MLP 1.98 ms，合計 9.2 ms**（vs cold 592.7 ms）。

### 4.4 gate / timing / parity 對照（p72 warm vs cold vs p71 vs p70）

| 項目 | **p72 warm**（`--repeat 2`；warm0/warm1） | **p72 cold**（第一 call） | p71（`minharness_mlp_R64_p71_lane0`；cold） | p70 fast（cold） |
|---|---|---|---|---|
| rc | 0 | 0 | 0 | 0 |
| wall（timeout 計時） | — | **1.250505116 s** | 1.261449423 s | 1.133234695 s |
| SUMMARY gate failures | 0 | 0 | 0 | 0 |
| KV q / k / v relL2 | **2.908220e-03 / 2.862497e-03 / 1.724066e-03**（warm 輸出，逐位同 cold） | 同 | 同（逐位） | 同（逐位） |
| MLP delta relL2 | **1.149935e-04**（warm 輸出，逐位同 cold） | 同 | 同（逐位） | 同（逐位） |
| `fused_kv` wall_ms | **7.235 / 7.228** | 289.931 | 321.422 | 237.791 |
| fused_kv prologue / gemm / rope | **6.722、6.725 / 0.465、0.460 / 0.037、0.037** | 111.346 / 0.519 / 154.688 | 111.454 / 0.524 / 185.892 | 102.356 / 20.186 / 115.037 |
| fused_kv other | 0.005 / 0.003 | 23.189 | 23.330 | 0.025 |
| `fused_mlp` wall_ms | **1.982 / 1.945** | 302.789 | 302.941 | 281.972 |
| fused_mlp prologue / gemm / epilogue | **0.847、0.838 / 0.530、0.515 / 0.581、0.579** | 0.670 / 0.584 / 252.854 | 0.678 / 0.559 / 254.638 | 18.985 / 44.538 / 217.537 |
| fused_mlp other | 0.005 / 0.003 | 48.052 | 46.251 | 0.026 |
| ref_kv / ref_mlp | 23.076 / 45.853 ms | 同 | 23.333 / 46.279 | 23.071 / 45.888 |
| H2D / memsets / D2H qkv / D2H delta | 37.1 / 0.6 / 0.5 / 0.1 ms | 同 | 36.5 / 0.5 / 0.5 / 0.1 | 36.8 / 0.7 / 0.5 / 0.1 |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 | 同 | 同 |
| gate.log | baseline 10:16:55Z → after 10:16:58Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,079→29,007；after GPU mem 228、power 70 avg（min 69 max 70）、temp 43、util 0%；leftover p72 procs=0 | — | — | — |
| gate.log md5 | **be8e804d…** | — | 233da7f5… | e589e1f3… |
| rc.txt / wall.txt md5 | ccbcc4e4… / **61d935b9…** | — | ccbcc4e4… / 33a591bf… | ccbcc4e4… / 0c2806fb… |

- **parity 逐位同 p67/p68/p69/p70/p71**（KV q/k/v、MLP delta；maxabs/cos/finite 同值）；**all-rows finite** q=1 k=1 v=1 delta=1 rows=64。warm call（同 buffers、同 tile plan）輸出同 cold **逐位相同** → 決定性 OK、gate 結果唔受 `--repeat` 影響。
- **cold 數值同 p71 對比**：KV 289.921 vs 321.422（−9.8%，主要係 rope 154.688 vs 185.892；prologue 111.346 vs 111.454 幾乎一樣；gemm 0.519 vs 0.524）；MLP 302.782 vs 302.941（一樣）。**cold 數字 run-to-run 有一點變異（rope first-launch 成本 155–186 ms），不影響 warm 結論**（warm 兩次一致：KV 7.23、MLP 1.98）。
- **WI/SLM 實測**：tile plan 行（cold 與 warm 每次 call 都印）同一內容，全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B；**冇 out-of-resources、冇 launch fail**。
- **冇 retry、冇第二 run、冇其他 shape**（依規則：只 run 一次；gate PASS 後停止）。

### 4.5 monitor（`runs/minharness_mlp_R64_p72_warmcold/mon.log` md5 47c44185…；0.5 s 迴圈、5 samples）

| 時間（UTC） | GPU util % | GPU mem MiB | GPU power W | temp °C |
|---|---|---|---|---|
| ~10:16:56 | 0 | 228 | 59 | 42 |
| ~10:16:56.5 | 0 | 482（H2D） | 59 | 43 |
| ~10:16:57 | 0 | **1,136**（peak） | **89** | 44 |
| ~10:16:57.5 | 0 | 228 | 61 | 43 |

- **VRAM peak 1,136 MiB** ≪ 28 GiB target（同 p71；warm-up dummy buffers 帶來的 +281 MiB）；power peak **89 W**；temp peak 44 °C；host MemAvailable **min 28,658 MiB**（host_mem.log 161e1fc8…；5 samples；baseline 29,079、收尾 29,007）→ headroom 充足；util 取樣全 0（run 短 1.25 s，只捉到頭尾 idle）。

### 4.6 health（跑後 gate.log after 10:16:58Z；手動 10:17:06Z）

- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p72 procs=0（`ps -eo pid,stat,cmd | grep xpu_p72_minharness` 冇）；GPU util 0%、mem **228 MiB**（收尾即回 idle）、power 58 W、temp 42 °C、uptime 5:22（同 12:54 開機，無 reboot/poweroff）、xpu-smi ps No data；`/tmp/xuan-xpu-p71`（src fe32db16…、native 9804765a…、hpp 3677dad6…、harness ee648d32…）、`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67` 未變；`/tmp/xuan-xpu-p72` 保留。
- **無事故、無 retry、無第二 run/shape。**

---

## 5. 分析（實測意味住咩）

### 5.1 數值：正確（warm 輸出同 cold 逐位相同）
- gate 值逐位同 p67–p71（KV q/k/v 2.908220e-03、2.862497e-03、1.724066e-03；MLP delta 1.149935e-04；maxabs/cos/finite 同值）；gate failures=0；ALLROWS finite 全 1；冇 launch fail。
- warm call 用同一 buffers、同一 tile plan、同一 kernel → 輸出同 cold 逐位相同（決定性驗證：`--repeat 2` 的 gated parity 數值同 p71 一樣）。`--repeat` 只係 timing，唔改變任何算術。

### 5.2 **Phase 71「mixed timing」= first-launch cold cost 污染：證實**
- **cold 開銷佔 cold 數字的 97.5%（KV）／99.3%（MLP）**：cold = warm + cold 開銷（KV 282.7 ms：prologue 104.6 + rope 154.7 + other 23.2；MLP 300.8 ms：epilogue 252.3 + other 48.1 + alloc 0.6）。
- **warm steady-state 下全部 stage 都快**：
  - **KV**：prologue **111.35 → 6.72 ms**（16.6×）、rope **154.69 → 0.037 ms**（~4,180×）、gemm 0.52 → 0.46（hit）、other 23.19 → 0.005（warm-up JIT 已 cache hit）；warm 總 7.23 ms。
  - **MLP**：epilogue **252.85 → 0.581 ms**（~435×）、gemm 0.58 → 0.53、prologue 0.67 → 0.85（sub-ms、量測變異）、other 48.05 → 0.005；warm 總 1.98 ms。
- **所以 Phase 71 講的「RoPE 慢咗（115→186 ms）」「epilogue 慢咗（217→255 ms）」「KV prologue 111 ms」全部係 cold 污染，唔係 kernel 算術**。p71 的「MLP prologue 28× 快（18.985→0.678）」就係真：MLP prologue 唔係 cold（compact prologue kernel 已被 KV 首次 launch 過），所以 0.678 就係 warm 值（p72 warm 0.847、cold 0.670，同量級）。
- **cold 數字 run-to-run 變異**：p71 KV cold 321.4 vs p72 cold 289.9（差在 rope 185.9 vs 154.7 — 首次 launch 成本會波動）；p72 warm 兩次一致（KV 7.235/7.228；MLP 1.982/1.945）→ **steady-state 穩定、可重複**。

### 5.3 steady-state 下「邊個仍慢」／「WG-parallel 有冇效」
- **warm 尺度下係乎全部都在 < 7 ms**：KV 7.23 ms（其中 prologue 6.72 = 93%）、MLP 1.98 ms（prologue 0.85、gemm 0.53、epilogue 0.58 幾乎平分）。
- **KV prologue warm 6.72 ms（2 tiles × 32 rows）vs MLP prologue warm 0.85 ms（1 tile × 64 rows）—— 同一個 compact prologue kernel，同一 row 數，差 ~8×**：warm 之下仍然係最大的單一 stage。可能原因（未經本階段量度）：(a) **atomic fetch_max 256-lane 爭用**（每 row 21 group × 256 lanes 對同一個 `d_rmax[wid]` fetch_max）仍然未改；(b) KV 係 2 個 32-row launch（多一次 launch 振動）而且係 process 中第一個 prologue kernel（第 1 次 warm call 的 KV prologue 6.722 同第 2 次 6.725，兩次一樣 → 唔似係「warm 未夠」）；(c) d_rmax 每個 launch 重新 malloc/free（R floats）。→ **Phase 73 外鄉人修正版（WG-tree max per group 唔用 atomic）** 可以針對呢點。
- **RoPE warm 0.037 ms（2 launches × 57,344 WI）**、**MLP epilogue warm 0.581 ms（16,384 WI）**：已經好快，唔再係瓶頸（warm 尺度下）；之前 p71 覺得佢哋「慢」係 cold 假象。
- **但「parallel vs serial」的 steady-state 對比仍未做**：p70 的 serial 數字（RoPE 115.037、epilogue 217.537、prologue 102.356/18.985）**同樣係 cold**。所以本階段只證明「cold 污染」，未證明「WG-parallel 在 steady-state 比 serial 快」。→ **Phase 73 要做 warm 對 warm 的 A/B**：`P71_OPT_PAR=0`（p70 serial）＋ `--repeat 2`（warm）vs `P71_OPT_PAR=1`（p72 parallel）＋ `--repeat 2`（warm），比各 stage（RoPE/epilogue/prologue）。（今日唯一 warm 證據：p71 的 MLP prologue 18.985（p70 路、cold? 待考）vs 0.678（p71 parallel、warm 類）—— 但要 clean 對比，要兩邊都 warm。）
- **warm-up（P68_OPT_WARMUP=1）**：結構成功 — warm call 的 GEMM 全部 cache hit、`other` 由 23.19/48.05 跌到 0.005（JIT 已 cache hit）。對 **repeated call（多層）** 就係淨賺；對 **單 call**（harness timer 一次 wrapper call）仍然在 `other` 付 JIT → 單 call wall 冇淨賺（同 p71 結論）。`g_warmed_gemm_keys` 仍係 process-global、未加 mutex（單 process/queue/handle OK）。

### 5.4 與 Phase 73 的關聯
- Phase 71 建議 Phase 72「clean 量度 → 再決定保留 / revert / 改設計」。**答案**：保留 WG-parallel 方向（steady-state 好快）；唔需要 revert。**下一步（Phase 73）**：外鄉人修正版 RoPE（sub-group shuffle/float/lane0 sqrt）、epilogue barrie 次數、KV prologue atomic fetch_max → WG-tree max per group（唔用 atomic）；warm 對 warm 的 parallel vs serial A/B；warm-up 若要 wall 真賺：harness timer 以外 pre-warm/第一層後 hit；R=8192 p10、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。
- **外鄉人最新更正（Phase 71/72 分析；coordinator FYI msg_265450efe591，未上 B70、待 Phase 73 驗證）**：外鄉人 Phase 71/72 分析更正 —— **Phase 70 WG-parallel ConvRot/rowmax 其實比 lane0 serial 慢**（g=256 每組加 8 個 group_barrier；MLP epilogue 448 barriers/row）；**Phase 71 MLP prologue 28× 係因為 R_t 2→64 少 tile launch，唔係並行化**；**最新版本已退回 lane0 serial ConvRot/rowmax、RoPE serial default（parallel opt-in）、GEMM warm-up default true + mutex warmed keys**（預期 @R64 KV ~100–130 ms、MLP ~90–130 ms；依然只係 analysis、未 B70；epilogue per-row 3.4 ms/row 不變）。→ **本報告的 p72 數據係用 Phase 71 tree（WG-parallel default + warm-up，未換版）量度**；**呢個「serial + warm-up」最新版待 Phase 73 驗證**（同 Phase 73 的 warm 對 warm parallel-vs-serial A/B 一致：本階段只證明「cold 污染」，未證明 parallel 本身快過 serial）。

### 5.5 風險/限制
- (a) 一次 run、一個 tag；`--repeat 2` 做 warm（2 次）→ 數值一致（KV 7.235/7.228；MLP 1.982/1.945）；(b) **warm loop 在 D2H 前** → gate 用最後（warm）call 輸出；數值同 cold 逐位相同（已列）；(c) `--mlp-blocks` 保留但本階段冇用（0）；(d) 冇 kernel 改動 → `dit_perf_opt.cpp`/hpp/`xpu_i8_gemm.cpp` 未變（md5 同 p71）；`P71_OPT_PAR=1`、`P68_OPT_WARMUP=1` 係唯一 env toggle；(e) warm 的 prologue（KV 6.72）仍然係最大 stage（atomic/2-tile 嫌疑；未 clean 量度）；(f) 並冇做 parallel vs serial warm 對比（要 Phase 73）；(g) 唔可以將 p70 的 cold 數字同 p72 的 warm 數字直接比（唔同條件）；(h) 安全：單 process/queue/handle、INT300+45 grace、VRAM<28 GiB、1 次 run、無 retry、無第二 shape；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B；無事故。

---

## 6. 剩餘（Phase 73）

1. **warm 對 warm A/B（最重要）**：`P71_OPT_PAR=0`（p70 serial kernel 路徑，p72 tree 仍然支援）＋ `--repeat 2`，對 `P71_OPT_PAR=1`（p72 parallel）＋ `--repeat 2`，比 RoPE / epilogue / prologue 的 warm stage → 才算得出 unambiguous 的 steady-state 加速（本階段只證明 cold 污染）。
2. **外鄉人修正版**：RoPE﹣sub-group shuffle reduce、float（唔用 double）、lane0 double sqrt 廣播（或全部 float）；epilogue﹣group_barrier 次數（56 group × 8 stage）、減少 barrier；KV prologue﹣**atomic fetch_max 256-lane 爭用** → WG-tree max per group（唔用 atomic，改 SLM reduce）；再量 warm（--repeat）。
3. **warm-up**：想 wall 真賺 → harness timer 以外 pre-warm，或第一層 call 後 hit（重複 call／多層）；`g_warmed_gemm_keys` 加 mutex（多 thread 安全）；考慮 cache hit 率統計。
4. **tile plan 比較**：p68b compact + p68c fast（`P68_OPT_TILE=1 P68_OPT_FAST=0` vs `P68_OPT_FAST=1`）、`P69_MLP_SLM_CAP=65536`（MLP rt=32／KV R_t=64 未試）。
5. fused A/B vs dense/omni；**R=8192 p10 end-to-end**（p10 未 wire `P10_USE_FUSED_*`）；attention micro-opt（NIMNIM old sidecar）；p50c/d/e；av-vd / video-vae-encode GPU parity；B18/B19（owner 項）；phase51-integration.patch 對真 tree。
6. **狀態**：B70 開機（uptime 5:22；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 58 W、temp 42 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p72` 保留；`/tmp/xuan-xpu-p71`、`p70`、`p69`、`p68c`、`p68b`、`p68`、`p67`、`p66` 未改；worktree `xpu/phase72/patches/`、`samples/p72_minharness/`、`XPU_PORT_PHASE72.md`；**未 commit**。

---

## 7. 說明 / 評述

1. **本階段最重要成果**：**warm vs cold 隔離量測**（`--repeat`：同一 process／同一 queue，第一次 call = cold、同 buffers 再 call = warm；逐次 `[P68REP]` wall + stage breakdown）→ **Phase 71 的「mixed timing」完全由 first-launch cold cost 解釋**：cold 開銷佔 KV 97.5%（282.7/289.9 ms）、MLP 99.3%（300.8/302.8 ms）。**warm steady-state：KV 7.23 ms（prologue 6.72 / gemm 0.47 / rope 0.037）；MLP 1.98 ms（prologue 0.85 / gemm 0.53 / epilogue 0.58）** — 全部 stage 都快，p71 講的「RoPE 慢咗」、「epilogue 慢咗」、「KV prologue 111 ms」都係 cold 假象（唔係 kernel 算術）。
2. **實測 vs p71（cold）**：p72 cold KV 289.921、MLP 302.782（p71 321.422 / 302.941）；warm KV 7.23、MLP 1.98。**cold→warm：KV 40.1× 快、MLP 153× 快**。
3. **仍然係瓶頸（warm 尺度）**：KV prologue 6.72 ms（2 tiles）仍係 KB 最大的單一 stage（vs MLP prologue 0.85 ms／1 tile，同一 kernel，差 ~8×）→ atomic fetch_max 256-lane 爭用／2-tile 結構；其餘 stage warm 之後 < 0.6 ms。
4. **唔可以講「parallel 快過 serial」**：p70 的 serial 數字同樣係 cold；要 Phase 73 warm 對 warm A/B。**可以講**：「warm steady-state 下 WG-parallel 各 stage 都好快、已冇『慢咗』的證據；cold 污染唔係 kernel 問題」。
5. **安全**：全程單 process/queue/handle、timeout INT300+45 grace、VRAM<28 GiB、1 次 run、無 retry、無第二 shape；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B；無 out-of-resources；resets/Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak 1,136 MiB、host avail min 28,658 MiB、power 89 W、temp 44 °C。
6. **限制**：一次 run；warm 只有 2 次（一致）；warm loop 在 D2H 前（gate 用最後 call 輸出，數值同 cold 逐位相同）；冇做 parallel vs serial warm A/B；冇改 kernel。
7. **檔案 / 交付**（見 §8）：`XPU_PORT_PHASE72.md`、`xpu/phase72/patches/`（4 個 patch + README）、`samples/p72_minharness/`（tree/scripts/logs/runs）；`/tmp/xuan-xpu-p72` 保留；**未 commit**；未動 p71/p70/p69/p68c/p68b/p68/p67 tree、bot-2/NIMNIM 原檔、owner/系統/容器。

---

## 8. 檔案 / 交付

- **報告**：`XPU_PORT_PHASE72.md`（本檔）。
- **patches（`xpu/phase72/patches/`）**：
  - `p72_harness_warmcold_repeat.patch`（src/xpu_p57_fused_small_test.cpp ee648d32… → 3a9c688e…；`--repeat N` warm/cold 分離；只加 harness，唔改 kernel；patch -p1 dry-run PASS，套用後 md5 相同）
  - `p72_build_minharness_script.patch`、`p72_preflight_script.patch`、`p72_run_minharness_script.patch`（p71 scripts → p72：目錄/binary/tag/第 8 個 positional `REPEAT` → `--repeat`；patch -p1 dry-run PASS，套用後 md5 相同）
  - `README.md`（phase72 patches 摘要）
- **samples（`samples/p72_minharness/`）**：
  - `tree/dit_perf_opt.cpp`（fe32db16…，未改）、`tree/dit_perf_opt.hpp`（3677dad6…，未改）、`tree/xpu_i8_gemm.cpp`（6bbea47f…，未改）、`tree/xpu_p57_fused_small_test.cpp`（**3a9c688e…**，p72 改動）
  - `scripts/p72_build_minharness.sh`（0feaa551…）、`p72_preflight.sh`（04b618c8…）、`p72_run_minharness.sh`（44a9bba8…）
  - `logs/preflight_nogpu_R1_p72.log`（15b75073…）、`preflight_nogpu_R1_p72_par.log`（d4c07ebb…）、`preflight_nogpu_R1_p72_repeat.log`（bad879c7…）、`preflight_rehearse_R64_p72.log`（11757504…）、`preflight_reject_p72.log`（20ca3f07…）、`p72_run_driver_console.log`（6c7fad23…）、`minharness_native_build.log`、`minharness_preflight_build.log`（0 行，d41d8cd9…）
  - `runs/minharness_mlp_R64_p72_warmcold/{harness.log 4d52cec1…, gate.log be8e804d…, mon.log 47c44185…, host_mem.log 161e1fc8…, env_snapshot.txt fff6a759…, rc.txt ccbcc4e4…, wall.txt 61d935b9…}`
- **B70 tmp**：`/tmp/xuan-xpu-p72`（src fe32db16…、src/xpu_p57_fused_small_test.p71.cpp 備份 ee648d32…、harness 3a9c688e…、hpp 3677dad6…、native 96a88349…、preflight a044c3f6…、p72_*.sh、logs/、runs/minharness_mlp_R64_p72_warmcold/）保留；`/tmp/xuan-xpu-p71`、`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改。
- **未 commit**（worktree 只加 `XPU_PORT_PHASE72.md`、`xpu/phase72/`、`samples/p72_minharness/`）。
