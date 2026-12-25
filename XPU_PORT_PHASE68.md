# XPU 第六十八階段：Phase 68 fused XMX KV/MLP profiling（`P66_PROFILE=1`）＋ 靜態分段/tile/primitive-cache 優化設計與 patch（單次 gated R=64 run — **GATE PASS**；優化**未上 GPU**）

日期：2026-12-25（CST 14:58–15:40；UTC 06:58–07:40）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p68`（profiling tree，**保留**）＋ `/tmp/xuan-xpu-p68b`（P68 優化 tree，**保留、未上 GPU**）；`/tmp/xuan-xpu-p66`、`/tmp/xuan-xpu-p67`、p65…原樹未改（md5 同 p67 記錄）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1（`-I /opt/intel/oneapi/dnnl/2026.1/include -L .../lib -ldnnl -Wl,-rpath,...`）、g++ 13.3.0、uptime 2:15（同 12:54 +08 開機）。**pre-run baseline（07:09:34Z）engine_resets=0、Oops=0、OOM=0、zombies=0、owner healthy=3、GPU idle（util 0%、mem 228 MiB、power 58 W、temp 43 °C）、host avail 29,141 MiB；run gate baseline（07:10:05Z）resets=0/oops=0/oom=0/zombies=0/healthy=3/avail 29,128 MiB。**

> **本階段結論（一句）**：`P66_PROFILE=1` 早已存在（p66 加的）並在 p68 tree 已**輸出 stage 總量**（prologue/gemm/rope、prologue/gemm/epilogue）；本階段加**最小** profiling（`P66_PROFILE_VERBOSE=1` 每 GEMM call 一行 call_ms + cache hit/miss（`xpu_i8_gemm_stats`）、`P66_PROFILE_MAIN=1` tile plan、wrapper 總量/alloc_free/final_wait/other），**只跑一次** gated native R=64 run `minharness_mlp_R64_p68_profile`：**rc=0、wall 1.361 s、GATE PASS、gate failures=0**、parity **逐位同 p67/p65**（KV q/k/v 2.908220e-03/2.862497e-03/1.724066e-03、MLP delta 1.149935e-04）；**profiling 結論**：`oneDNN primitive 每次 create/JIT compile` **唔係主因**——cache 早已命中（KV 13 calls 只有 2 misses（M=5、M=4 各 17.059/11.718 ms）＝31.267 ms 的 92%；MLP 128 calls 只有 2 misses（fc1 M=1 15.508 ms、fc2 M=1 17.225 ms）＝60.823 ms 的 54%；其餘 126 calls 平均 0.283/0.163 ms）；**主因係 SYCL row-level kernels**：KV = prologue 85.089 ms（36.5%）＋ RoPE 116.526 ms（50.0%）＋ gemm 31.267 ms（13.4%）；MLP = epilogue 338.314 ms（70.5%）＋ prologue 80.207 ms（16.7%）＋ gemm 60.823 ms（12.7%）；alloc/free 0.12/0.50 ms、final_wait 0.003/0.001 ms、other 0.05/0.17 ms — **近乎零**。**靜態優化設計＋patch（p68b tree，default OFF：`P68_OPT_TILE=1`）**：compact prologue（SLM (wg+g)*4=2,048 B/WG，KV R_t=64＝整個 R=64 一個 tile）＋ in-place-ConvRot compact MLP epilogue（SLM (ffn+g)*4=58,368 B/WG → R_t=2）；native+ASan compile/link **0 err/0 warn**、ASan `--no-gpu` preflight/rehearse/reject rc=0、**CPU host-device parity test**（R=1/2）**0 int8 mismatch（prologue 5,376/10,752；epilogue 14,336/28,672）**；**冇再跑 GPU**（依規則：優化留 Phase 69 單次 gated run 驗證）。resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak 859 MiB、host avail min 28,676 MiB、power peak 91 W（gate after 88）、temp 44 °C；**無事故、無 retry、無第二個 shape/run**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 250）** | copy `/tmp/xuan-xpu-p67` → `/tmp/xuan-xpu-p68`（`cp -a`，p67/p66/p65 未改）；檢查/最小加 `P66_PROFILE` profiling（per-stage + per-GEMM call + tile plan；unbuffered；唔影響 parity）；compile native+ASan、ASan `--no-gpu` preflight；B70 baseline；**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p68_profile`，INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor/gate）；靜態分析＋優化設計/實作（primitive cache、tile、SLM/epilogue、alloc）；patch/compile/preflight（**唔再跑 GPU**）；寫 `XPU_PORT_PHASE68.md`、`xpu/phase68/patches/`、`samples/p68_minharness/`；不 commit。 |
| **profiling 支援現況（p67 tree）** | `P66_PROFILE=1` **已經存在**（p66 加入）：harness 開 `cc.profile` → 印 `fused_kv profile_ms prologue/gemm/rope` 與 `fused_mlp profile_ms prologue/gemm/epilogue`（欄位 `FusedKvResult::prof_*`、`FusedMlpResult::prof_*`；wrapper 用 `p66_now_ms()` 對每個 prologue/GEMM/RoPE/epilogue 計時並 `ev.wait()`；env unset 零開銷、唔改 arithmetic/sync）。**p67 run 冇開**（p67 規則：唔加未驗證 opts）。本階段 p68 只加 **verbose/main 附加**（見 §2）。 |
| **(a) profiling 最小 patch（p68）** | (1) `dit_perf_opt.cpp`：`p68_profile_verbose()`（`P66_PROFILE_VERBOSE=1`）→ 每個 `xpu_i8_gemm_*` call 後印 `[P68PROF] kv/mlp gemm call tile=… M/K/N call_ms=… cache_hit=… cache_miss=… rc=… impl=…`（用 `xpu_i8_gemm_stats()` 的 hit/miss delta）；KV/MLP wrapper 入口/出口 `p68_now_ms()` 包住 → `[P68PROF] kv|mlp wrapper_ms=… stages_ms=… prologue=… gemm=… rope|epilogue=… alloc_free=… final_wait=… other=…`；`p68_profile_main()`（`P66_PROFILE_MAIN=1`）印 tile plan（R_t、#tiles、SLM/row、WI）；(2) `dit_perf_opt.hpp`：只加 `extern "C" void xpu_i8_gemm_stats(int64_t*, int64_t*, int64_t*)` 宣告（definition 本來已在 `xpu_i8_gemm.cpp`，**該檔一行未改**）；(3) harness：`P66_PROFILE_VERBOSE=1` 令 `cc.profile=true`、印 `[harness] profile p66_profile=… verbose=… main=…` 行。**唔改 arithmetic、唔改 sync 點、唔改 gate/ref/toggles**（default 冇 env 時=p67 行為；profile 只係 timing）。patches：`p68_dit_perf_opt_profile.patch`、`p68_dit_perf_opt_hpp_profile.patch`、`p68_harness_profile.patch`。 |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1.1）** | `p68_build_minharness.sh`（flags 同 p67 完全一樣）：preflight rc=0、native rc=0、**0 errors、0 warnings**（build logs 空檔）；md5：native **b9bac7ee71533b77395249aff0c376e8**、preflight **74ee196b5a96c4cf77ea8fa70b3fc15a**；src `dit_perf_opt.cpp` **1c7e84ce464e05de8773d1e587bf5f15**（p67 c565fe4d…）、harness **ee648d32a7dae9cd036d9b1ec30d69b0**（p67 2f914751…）、hpp **5c162d0c675b34be7fa5c29a313ad7b8**（p67 dbf5f2f4…）、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`nm` → `T xpu_i8_gemm_bf16`、`T xpu_i8_gemm_f32`、`T xpu_i8_gemm_stats`；`ldd | grep -ci dnnl`=1。patch dry-run 對 p67 tree：3/3 PASS、套用後 md5 同 B70 p68 tree。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device）** | (a) `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p68.log bash ./p68_preflight.sh` → **rc=0、wall 1.521 s**；ref_kv ok=1 155.812 ms、ref_mlp ok=1 311.364 ms；gate failures=0；log **fd49e48c…**；`[harness] profile p66_profile=0 …`（env unset）。 (b) 同 binary 加 `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（--no-gpu）：**rc=0**，`[harness] profile … 1 1 1`；gate failures=0；log **80e511c5…**（no-gpu 唔行 device 路徑，所以 [P68PROF] 行只在 GPU run）。 (c) rehearse `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall 31.088 s**；`REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`、bounds ok=1；log **d87e91ce…**。 (d) reject-test `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0**；log **023c204b…**。無 ASan 報告。 |
| **B70 baseline（run 前）** | 07:09:34Z 手動 check：engine_resets=0、oops=0、oom=0、zombies=0、healthy=3、GPU util 0% / mem 228 MiB（一次讀數 415 MiB、之後回 228）/ power 58 W / temp 43 °C、avail 29,141 MiB、uptime 2:15（同開機）。**run gate baseline（07:10:05Z）**：`engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 avail_mib=29128`、GPU util 0%（xpu-smi 顯示 idle 228 MiB/gate 寫 228）、`leftover p68 procs=0`、`xpu-smi ps nodata=1`。**baseline clean → 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p68_profile`** | `cd /tmp/xuan-xpu-p68 && bash ./p68_run_minharness.sh minharness_mlp_R64_p68_profile 300 64 0 128 128 0`（p68 script 預設 `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；env_snapshot 記錄 `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P66_SCALAR_GEMM=<unset> P67_F32_FC1_OUT=<unset>`）。07:10:05Z–07:10:07Z。**rc=0、wall 1.361455770 s、GATE: PASS、gate failures=0**。 |
| **run 結果（harness.log，md5 a5a6ceb5…）** | `fused_kv ok=1 err='' launches=39 wall_ms=233.059`、`fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'`、`fused_kv profile_ms prologue=85.089 gemm=31.267 rope=116.526`；`fused_mlp ok=1 err='' launches=256 wall_ms=480.017`、`fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'`、`fused_mlp profile_ms prologue=80.207 gemm=60.823 epilogue=338.314`。ref_kv 23.037 ms、ref_mlp 45.864 ms、H2D 43.4 ms、memsets 0.5 ms、D2H qkv 0.5 ms、D2H delta 0.1 ms。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **PASS** **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / n=7168；**KV v PASS 1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / n=7168；**MLP delta PASS 1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / n=5376。**逐位同 p67/p65 validated**。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64；all-rows nz q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064。 |
| **monitor（0.5 s xpu-smi + host mem；4 samples）** | 07:10:05.58Z 0% / 228 MiB / 58 W / 43 °C / 1200 MHz → 07:10:06.41Z 0% / 482 MiB（H2D）/ 58 W → **07:10:07.20Z util 100% / comp 100% / mem 859 MiB / 91 W（94W 瞬時）/ 44 °C / 2600 MHz** → 07:10:07.99Z 0% / 322 MiB（xpu-smi 瞬時讀數）/ 60 W。VRAM peak **859 MiB** ≪ 28 GiB；power peak 91 W（gate after max 88）、temp peak 44 °C、freq 2600 MHz；host MemAvailable **min 28,676 MiB**（host_mem.log md5 78ac354e…；baseline 29,128、收尾 29,054）。 |
| **health（跑後 gate.log after 07:10:07Z；手動 07:11:33Z、07:36:35Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p68 procs=0；GPU util 0%、mem **228 MiB**（收尾即回 idle）、power 58–59 W、temp 43–44 °C、1200 MHz、xpu-smi ps No data；uptime 2:17（同開機，無 reboot/poweroff）；`/tmp/xuan-xpu-p66` native 9b0f7627…、`/tmp/xuan-xpu-p67` native b62221b6…/src c565fe4d… 未變；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **靜態優化（p68b tree；default OFF）** | `P68_OPT_TILE=1`（新 env，default 0=p67）：(a) `launch_fused_prologue_tile_compact`（KV+MLP）：**SLM (wg 256+g 256)*4 = 2,048 B/WG**（p67 (256+hidden+g)*4=23,552 B）→ KV R_t=min(98304/256, 98304/56, 131072/2048)=**64＝整個 R=64 一個 tile**（1 prologue + 1 qkv GEMM + 1 RoPE 取代 13+13+13）；MLP prologue 同 kernel（R_t 由 epilogue 決定）；(b) `launch_fused_mlp_epilogue_tile_f32in_compact` / `_bf16in_compact`：**in-place ConvRot**、SLM **(ffn+g)*4 = 58,368 B/WG**（p67 (2*ffn+g)*4=115,712 B）→ MLP **R_t=2**（2 rows/tile：32 tiles、64 GEMM calls、32 epilogue launches 取代 64/128/64）；WI：KV 64×256=16,384 / 64×56=3,584；MLP 2×256=512；SLM 116,736 B ≤ 131,072（MLP）/ **131,072 B 剛好（KV R_t=64）** — Phase 69 須確認 runtime SLM cap（見 §5 風險）。**wire：KV/MLP wrapper `opt_tile` 選 compact kernel + `slm_*_per_wg` 公式 + tile plan print opt_tile flag**；p67 路徑不變。 |
| **p68b compile/preflight/test（唔上 GPU）** | `p68b_build_minharness.sh`（flags 同 p68）：preflight rc=0、native rc=0、**0 err/0 warn**；native **522614749f86a2674608717da586af53**、preflight **9d67c6f02123cf165dfb3649e5aa19ec**；src `dit_perf_opt.cpp` **0de870482a7fe79a94bde9818b92b810**、hpp **98eceb0e6f09dc19edccc91cb3ee2fc1**、harness 同 p68 **ee648d32…**、`xpu_i8_gemm.cpp` **6bbea47f…**（未改）；native `__asan`=0；preflight 688。 ASan `--no-gpu` R=1 → **rc=0**（log 8bacc533…）；opt env（P68_OPT_TILE=1/P66_PROFILE*）R=1 --no-gpu → rc=0（8ec71d23…、c5f0f343…）；rehearse R=64 → rc=0（643fb1d9…）；reject 7/7 PASS（32131cd…）。**CPU host-device（SYCL `aspect::cpu`，i5-13600K，無 XPU）parity test**（`samples/p68_minharness/tests/test_compact.cpp`）：R=1/2/3 → **compact prologue vs p67 prologue：int8 mismatches 0（5,376 / 10,752 / 16,128）、scale 相同；compact epilogue vs p67 epilogue R=1/2：0 mismatch（14,336 / 28,672）**；R=3 epilogue 在**CPU OpenCL** backend 出現 `UR_RESULT_ERROR_OUT_OF_RESOURCES`（連 p67 epilogue 都一樣，係 CPU device 的 WG SLM 限制，同 compact kernel 無關；GPU 未跑）。 |
| **剩餘（Phase 69）** | 套 p68b 優化後**單次 gated native R=64 run**（`P68_OPT_TILE=1` + `P66_PROFILE=1`；先確認 B70 runtime SLM 上限 131,072 B/WG 對 `R_t=64` prologue 可行，否則改 R_t=32/16 或驗證 `local_memory_size` 屬性）→ 預期 fused_kv ~10–15 ms（prologue 6.5 ms → 1 tile 6.5 ms＋1 qkv GEMM ~0.3–17 ms＋1 RoPE 9 ms；依賴 GEMM M=64 新 primitive JIT ~17 ms，冷啟）→ 若 warm（M=64 cache hit）~10 ms；fused_mlp ~（prologue 40 ms + epilogue 169 ms + gemm 61 ms→M=2 新 primitive JIT ×2 ~33 ms）≈ 170–210 ms（R_t=2）或再一步把 epilogue SLM 減半→R_t=4；**fused A/B vs dense/omni**；**R=8192** p10 end-to-end（p10 未 wire `P10_USE_FUSED_*`）；attention micro-opt；p50c/d/e；av-vd / video-vae-encode；B18/B19；phase51 patch。詳見 §5。 |

---

## 1. 背景 / 本階段目標（item 250）

- Phase 67（`XPU_PORT_PHASE67.md`）：兩個 parity items 修好（ref V index `vrow[h*D+d]`；fc1 f32 output `xpu_i8_gemm_f32`），只跑一次 gated native R=64 run（新 tag `minharness_mlp_R64_p67`）：rc=0、wall 1.316 s、gate failures=0、KV q/k/v 2.908220e-03/2.862497e-03/1.724066e-03、MLP delta 1.149935e-04（逐位同 p65）；fused_kv 232.942 ms（xmx_calls=13、rc=0、rope=13）、fused_mlp 482.482 ms（xmx_calls=128、rc=0、epilogue=64）、impl `jit:gemm:any`；resets 0→0、Oops/OOM/zombies 0、healthy 3、VRAM peak 859 MiB、host avail min 28,626 MiB、power peak 97 W、temp 45 °C。**效能仍遠慢於 dense/omni**（host refs kv 23 ms / mlp 46 ms；外鄉人期望 XMX GEMM 係 ms 級）。
- 效能問題假設（p67 交棒）：oneDNN primitive 每次 create/JIT compile（`jit:gemm:any` 每次）／row tile=1、每 row XMX call+epilogue launch／SLM 115.7 KB occupancy=1／scratch/alloc/event overhead。本階段**用一次 profiling run 實測拆解**，再靜態設計/實作優化（**唔上 GPU 喺本階段**），留 Phase 69 驗證。
- 本階段目標：copy p67→p68（不改 p67/p66/validated tree、bot-2/NIMNIM 原檔、不 commit）；讀 Phase66/67 report/patches/harness source；檢查/最小加 `P66_PROFILE`；compile native+ASan、ASan `--no-gpu` preflight；baseline check；**一次** gated native R=64 profiling run（新 tag `minharness_mlp_R64_p68_profile`、INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、unbuffered、monitor/gate 同 p67）；靜態分析＋優化設計/實作（primitive cache、tile、SLM/epilogue、alloc）＋patch + compile/preflight（唔再跑 GPU）；文件 `XPU_PORT_PHASE68.md`、`xpu/phase68/patches/`、`samples/p68_minharness/`；不 commit、不 private data。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機，不要 poweroff/reboot；**單 process/queue/handle**；timeout INT 先 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI、SLM ≤ 131,072 B**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset。

---

## 2. 靜態分析：p67→p68（profiling 最小 patch）

### 2.1 tree 準備

- `/tmp/xuan-xpu-p68` = `cp -a /tmp/xuan-xpu-p67`（B70；`bin/`（p64–p67 bin + 新 p68 bin）、`src/`（含 `xpu_i8_gemm/`）、`include/xpu_dit_perf_opt/`、`runs/minharness_mlp_R64_p65/p66/p67`、`logs/`、`p6x_*.sh`、`sim_p64_caps*`）。copy 後 md5 與 p67 相同（`dit_perf_opt.cpp` c565fe4d…、hpp dbf5f2f4…、harness 2f914751…、`xpu_i8_gemm.cpp` 6bbea47f…）。**p67 tree 未改**。
- p68 scripts 由 p67 scripts 以 sed 改目錄/binary/tag 名生成（`p68_build_minharness.sh` 2,964 B、`p68_preflight.sh` 1,190 B、`p68_run_minharness.sh` 7,723 B；diff 見 `xpu/phase68/patches/p68_{build_minharness,preflight,run_minharness}_script.patch`）：build flags / timeout / monitor / gate / baseline 檢查全部不變；p68 run script 預設 `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（可用 env 覆回 0 = p67 行為）；env_snapshot 加 `P66_PROFILE_VERBOSE`/`P66_PROFILE_MAIN` 與 `ph68:` 說明行；`leftover p68 procs`。

### 2.2 已有 `P66_PROFILE`（p66 起）

- `dit_perf_opt.cpp` L66–80：`p66_profile_enabled()`（`P66_PROFILE` env、static once）、`p66_now_ms()`（`std::chrono::high_resolution_clock` → ms）。
- KV wrapper：每個 tile 的 prologue（`ev_prologue.wait()` 後）、`xpu_i8_gemm_bf16` call、每 RoPE `ev_rope.wait()` 後 `prof_* += now - t0`；MLP wrapper：prologue、fc1/fc2 GEMM、epilogue（`ev_epi.wait()` 後）同樣累加。**prof off → 0 開銷**（timer 只在 `prof ?` 時取）。
- harness：`cc.profile = getenv("P66_PROFILE")`；`if (cc.profile) printf("fused_kv profile_ms prologue=%.3f gemm=%.3f rope=%.3f\n", …)`；MLP 同理 `prologue/gemm/epilogue`。`FusedKvResult/FusedMlpResult` 的 `prof_*` 欄位 default 0。
- **p67 run 時 `P66_PROFILE` unset** → profile 行冇出現（p67 log 只有 `wall_ms` 總量）→ p68 必須開。

### 2.3 本階段加的 profiling（最小、timing-only）

**原則**：唔改 arithmetic、唔改 sync 點（wrapper 本來每個 stage 都 `wait()`）、唔改 gate/ref/toggles、env 未開時=p67 位元行為；只係 **timing + 額外 print**（unbuffered stdout，harness 已 `setvbuf(_IONBF)`）；任何 print 都在 prof/verbose env 開啟時才做。

1. **`dit_perf_opt.cpp`（+140 行）**：
   - `p68_profile_verbose()`（`P66_PROFILE_VERBOSE`）、`p68_profile_main()`（`P66_PROFILE_MAIN`）兩個 static-once env helper（同 `p66_profile_enabled` 形狀；`P66_PROFILE_VERBOSE=1` 亦令 harness 的 `cc.profile=true` → stage `profile_ms` 行照印）。
   - KV wrapper：入口 `p68_t_entry = p66_now_ms()`；alloc 段 `p68_alloc_ms += …`（3 個 `malloc_device`）；GEMM call 後（若 `p68v`）`xpu_i8_gemm_stats(&hh,&mm,&ee)` delta → `[P68PROF] kv gemm call tile=%lld rows=%d M=%lld K=%d N=%d call_ms=%.3f cache_hit=%lld cache_miss=%lld rc=%d impl='%s'\n`；`q.wait()` 段 → `p68_wait_ms`；free 段 → `p68_alloc_ms`；出口（若 `p68v`）`[P68PROF] kv wrapper_ms=%.3f stages_ms=… prologue=… gemm=… rope=… alloc_free=… final_wait=… other=…`（`other = wall - stages - alloc_free - final_wait`；當 `P66_PROFILE` off 時 `stages_ms=0`，行尾註記）。`p68_profile_main()` → `[P68PROF] kv tile plan: R=%d rt=%lld tiles=%lld prologue_slm=%lld B/row prologue_wi=%lld rope_wi=%lld opt_tile=%d`。
   - MLP wrapper：同形狀；GEMM call 行有 `kind=fc1|fc2`；wrapper 行 `… epilogue=…`；tile plan 行印 `epilogue_slm`、`fc1_f32`、`opt_tile`。
   - **`xpu_i8_gemm.cpp` 零改動**（stats 定義本已在裡面：`void xpu_i8_gemm_stats(int64_t* hits, int64_t* misses, int64_t* entries)`，C linkage，g_cache hits/misses/entries）。
   - **注意**：`xpu_i8_gemm_stats` 宣告加在 `dit_perf_opt.hpp` 既有的 `extern "C" int xpu_i8_gemm_bf16/f32(...)` 旁邊（namespace `xpu_dit_perf_opt` 內 C linkage；符號名 `xpu_i8_gemm_stats`，與 xpu_i8_gemm.cpp 定義一致）。
2. **`xpu_p57_fused_small_test.cpp`（+8 行）**：`P66_PROFILE_VERBOSE=1` → `cc.profile=true`；執行前印 `[harness] profile p66_profile=%d p66_profile_verbose=%d p66_profile_main=%d`（env on 判斷、只讀）；其餘 argv/gate/報表行不變。
3. **scripts**：p68 run script 預設三個 env=1；env_snapshot 多印 `P66_PROFILE_VERBOSE`/`P66_PROFILE_MAIN`；p68 說明行。

### 2.4 patch 摘要（p67→p68；`xpu/phase68/patches/`）

| patch | 內容 |
|---|---|
| `p68_dit_perf_opt_profile.patch` | `src/dit_perf_opt.cpp`（c565fe4d… → 1c7e84ce…）：p68_profile_verbose/main helper；KV wrapper：tile plan print、alloc/wait/free timers、per-GEMM call print、wrapper summary print（+ opt_tile 欄位）；MLP wrapper 同；**無 arithmetic/sync 改動**（prof 原本就有）。 |
| `p68_dit_perf_opt_hpp_profile.patch` | `include/xpu_dit_perf_opt/dit_perf_opt.hpp`（dbf5f2f4… → 5c162d0c…）：`extern "C" void xpu_i8_gemm_stats(int64_t*, int64_t*, int64_t*);` 宣告。 |
| `p68_harness_profile.patch` | `src/xpu_p57_fused_small_test.cpp`（2f914751… → ee648d32…）：`P66_PROFILE_VERBOSE` 觸發 `cc.profile`；`[harness] profile …` 行。 |
| `p68_build_minharness_script.patch` / `p68_preflight_script.patch` / `p68_run_minharness_script.patch` | p67→p68 scripts：目錄/binary/tag 名、p68 run 預設 profile env、env_snapshot 欄位、`ph68:` 行、字串；flags/timeout/monitor/gate 不變。 |

- 已驗證：B70 `patch -p1 --dry-run` 對 p67 tree 3/3 PASS，套用後 md5 = p68 tree md5（1c7e84ce…/5c162d0c…/ee648d32…）；script patches 為 p67→p68 scripts 全 diff。

---

## 3. build / ASan 預檢 / baseline（p68 profiling tree）

### 3.1 build（icpx 2026.2.1；`p68_build_minharness.sh`，B70 `/tmp/xuan-xpu-p68`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp src/xpu_i8_gemm/xpu_i8_gemm.cpp -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -o bin/xpu_p68_minharness_preflight` → **rc=0、0 errors、0 warnings** |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p68_minharness_native` → **rc=0、0 errors、0 warnings** |
| md5 | native **`b9bac7ee71533b77395249aff0c376e8`**、preflight **`74ee196b5a96c4cf77ea8fa70b3fc15a`**；src `dit_perf_opt.cpp` **1c7e84ce464e05de8773d1e587bf5f15**、harness **ee648d32a7dae9cd036d9b1ec30d69b0**、hpp **5c162d0c675b34be7fa5c29a313ad7b8**、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）；build logs 空檔（0/0） |
| 非 ASan 確認 | native `nm \| grep -ci __asan`=**0**、`strings \| grep -ci DeviceSanitizer`=**0**；preflight `__asan`=**688** |
| 符號 | `nm -C` → `T xpu_i8_gemm_bf16`（0x422150）、`T xpu_i8_gemm_f32`（0x422cf0）、`T xpu_i8_gemm_stats`；`ldd \| grep -ci dnnl`=1 |
| 舊樹未改 | `/tmp/xuan-xpu-p66` native 9b0f7627…、`/tmp/xuan-xpu-p67` native b62221b6…、src c565fe4d…（同 p67 記錄） |

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device）

- `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p68.log bash ./p68_preflight.sh` → argv `--no-gpu --mlp --R 1 --S 128 --Sp 128`；**rc=0、wall 1.521 s**；`[harness] profile p66_profile=0 p66_profile_verbose=0 p66_profile_main=0`；ref_kv ok=1 host_ms=155.812、ref_mlp ok=1 host_ms=311.364；`SUMMARY: gate failures=0`；log md5 **fd49e48ced07442f8eac8bda7f578cb7**。無 ASan 報告。
- 同 binary + profile env（`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`，--no-gpu）：**rc=0**、`[harness] profile p66_profile=1 p66_profile_verbose=1 p66_profile_main=1`、gate failures=0；log **80e511c55cbd8ef19f2ba38cfa2c4e6a**（no-gpu 冇 device → 唔會行 xpu_i8_gemm_* 或 [P68PROF] 行）。
- rehearse：`RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1 LOG=logs/preflight_rehearse_R64_p68.log` → **rc=0、wall 31.088 s**（ASan+no-gpu host refs：ref_kv 10,007 ms、ref_mlp 20,021 ms）；`REHEARSE … kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row); mlp tile=1 (256 WI + 72704 B SLM/row)`；`REHEARSE launches: kv=922 (prologue + 896 GEMM chunks + 13 RoPE) mlp=128; bounds ok=1`；gate failures=0；log **d87e91ce78473fcc0299997c37706a9f**。
- reject-test：`--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0**；log **023c204b06f31f4972730c913f939af0**。
- 備註：`--no-gpu` 唔會呼叫 `xpu_i8_gemm_*`（無 device/queue）；新 print 只在 device run 出現；ASan 下 host 端冇新路徑出錯。

### 3.3 B70 baseline（run 前；07:09:34Z 手動；run gate baseline 07:10:05Z）

- 07:09:34Z：engine_resets=0、oops=0、oom=0、zombies=0、healthy=3；GPU util 0%、Compute Engines 0%、mem 228 MiB（07:09:45Z 一次讀數 415 MiB，07:09:49Z 回 228；xpu-smi ps No data）、power 58 W、temp 43 °C、freq 1200 MHz；MemAvailable 29,141 MiB；uptime 2:15（同 12:54 開機）；無 xpu_p6* process。
- gate.log baseline（07:10:05Z）：`engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 -- avail_mib=29128`、`-- leftover p68 procs=0`、`xpu-smi ps nodata=1`、GPU util 0%、mem 228 MiB、power 59 W、temp 43 °C。**baseline clean → 允許跑。**

---

## 4. 單次正式 scripted gated R=64 profiling run（`minharness_mlp_R64_p68_profile`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p68 && bash ./p68_run_minharness.sh minharness_mlp_R64_p68_profile 300 64 0 128 128 0
```
內部：`timeout -k 45 --signal=INT 300 /tmp/xuan-xpu-p68/bin/xpu_p68_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows > runs/minharness_mlp_R64_p68_profile/harness.log 2>&1`；env `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（script 預設）；單 process / 單 queue（in-order）/ 單 handle；native binary；unbuffered stdout；07:10:05Z 啟動 → 07:10:07Z 結束（wall 1.361 s）；gate after 07:10:07Z。**只此一次**；`--mlp-blocks 0`；無其他 shape、無第二 run、無 retry。
- env_snapshot（md5 07607fc1…）：bin md5 b9bac7ee…、src ee648d32…、module 1c7e84ce…、hpp 5c162d0c…、`ASAN_OPTIONS=<unset>`、`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P66_SCALAR_GEMM=<unset> P67_F32_FC1_OUT=<unset>`、argv 如上、g++ 13.3.0、icpx 2026.2.1.20261118。

### 4.2 結果（`runs/minharness_mlp_R64_p68_profile/harness.log`，md5 a5a6ceb5…；原文重點）

```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
[harness] profile p66_profile=1 p66_profile_verbose=1 p66_profile_main=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
ref_kv(h_dlw) ok=1 err='' host_ms=23.037
ref_mlp(h_dlw) ok=1 err='' host_ms=45.864
[STAGE] H2D copies BEGIN (budget 10000 ms)  END 43.4 ms
[STAGE] device memsets BEGIN (budget 2000 ms) END 0.5 ms
pointer audit OK: host dlw=… device dlw=… (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms)  END 233.1 ms
[P68PROF] kv tile plan: R=64 rt=5 tiles=13 prologue_slm=23552 B/row prologue_wi=1280 rope_wi=280
[P68PROF] kv gemm call tile=0 rows=5 M=5 K=5376 N=21504 call_ms=17.059 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] kv gemm call tile=1 .. tile=11 call_ms=0.256..0.228 cache_hit=1 cache_miss=0 impl='jit:gemm:any'
[P68PROF] kv gemm call tile=12 rows=4 M=4 K=5376 N=21504 call_ms=11.718 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] kv wrapper_ms=233.054 stages_ms=232.882 prologue=85.089 gemm=31.267 rope=116.526 alloc_free=0.120 final_wait=0.003 other=0.050
fused_kv ok=1 err='' launches=39 wall_ms=233.059
fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'
fused_kv profile_ms prologue=85.089 gemm=31.267 rope=116.526
KV q  relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k  relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v  relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device BEGIN (budget 120000 ms) END 480.0 ms
[P68PROF] mlp tile plan: R=64 rt=1 tiles=64 prologue_slm=23552 B/row epilogue_slm=115712 B/row fc1_f32=1
[P68PROF] mlp gemm call tile=0 kind=fc1 M=1 K=5376 N=28672 call_ms=15.508 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] mlp gemm call tile=0 kind=fc2 M=1 K=14336 N=5376 call_ms=17.225 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] mlp gemm call tile=1..63 kind=fc1 call_ms≈0.277..0.295 (avg 0.2826) cache_hit=1 ; kind=fc2 call_ms≈0.158..0.176 (avg 0.1633) cache_hit=1
[P68PROF] mlp wrapper_ms=480.014 stages_ms=479.344 prologue=80.207 gemm=60.823 epilogue=338.314 alloc_free=0.498 final_wait=0.001 other=0.170
fused_mlp ok=1 err='' launches=256 wall_ms=480.017
fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'
fused_mlp profile_ms prologue=80.207 gemm=60.823 epilogue=338.314
ALLROWS finite delta=1 rows=64
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=233.1ms mlp=480.0ms ref_kv=23.0ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1
SUMMARY: gate failures=0
```
（`grep -c 'P68PROF\] kv gemm'`=13、`grep -c 'P68PROF\] mlp gemm'`=128；`cache_miss=1` 共 4 行；MLP 行略去中間 63 對，完整行在 harness.log。）

### 4.3 per-stage 分解表（本次 run 實測）

**fused_kv（wrapper_ms=233.054；stage 總和 232.882 = 99.93%）**

| stage | ms | % of wall | 備註（per-tile） |
|---|---:|---:|---|
| prologue（RMSNorm+AdaLN+ConvRot+quant；SYCL, 1 WG/row） | **85.089** | **36.51%** | 13 tiles × 6.545 ms/tile（每 tile 5 rows × 256 WI；SLM 23,552 B/row；WI 1,280） |
| qkv GEMM（oneDNN/XMX `jit:gemm:any`，13 calls） | **31.267** | **13.42%** | 2 misses：tile0 M=5 **17.059 ms**、tile12 M=4 **11.718 ms**；11 個 hit 平均 **0.226 ms**（0.219–0.256）；同 M=5 的 hit 是 0.22 ms 級 |
| RoPE/gather（`launch_qk_rmsnorm_rope_gather_tile`, 13 launches） | **116.526** | **50.00%** | 13 × 8.964 ms/tile（5 rows × 56 heads = 280 WI；SLM 0；每 WI 做 q,k 2×128 迴圈＋rmsnorm＋rope） |
| alloc/free（3 × `malloc_device` + 3 × free） | 0.120 | 0.05% | 一次過（R×hidden i8 + R f32 + R×qkv bf16） |
| final q.wait | 0.003 | 0.00% | 全部 tile 都 wait 過，最終 wait 空 |
| other（loop/讀 qscale、bookkeeping） | 0.050 | 0.02% | — |

**fused_mlp（wrapper_ms=480.014；stage 總和 479.344 = 99.86%）**

| stage | ms | % of wall | 備註（per-tile） |
|---|---:|---:|---|
| prologue（SYCL；1 WG/row） | **80.207** | **16.71%** | 64 tiles × 1.253 ms/tile |
| fc1 GEMM（`xpu_i8_gemm_f32`，M=1, K=5376, N=28672，64 calls） | **33.311** | 6.94% | 1 miss（tile0）**15.508 ms**；63 hit 平均 **0.2826 ms**（0.277–0.295） |
| fc2 GEMM（`xpu_i8_gemm_bf16`，M=1, K=14336, N=5376，64 calls） | **27.516** | 5.73% | 1 miss（tile0）**17.225 ms**；63 hit 平均 **0.1633 ms**（0.158–0.176） |
| gemm 合計 | **60.823** | **12.67%** | 2 misses（32.733 ms = 53.8%）＋126 hits（28.090 ms = 46.2%） |
| epilogue（SwiGLU+ConvRot+quant；`launch_fused_mlp_epilogue_tile_f32in`；1 WG/row） | **338.314** | **70.48%** | 64 tiles × 5.286 ms/tile；SLM 115,712 B/WG（=1 WG/row occupancy 1 → tile=1） |
| alloc/free（5 malloc + frees） | 0.498 | 0.10% | — |
| final q.wait | 0.001 | 0.00% | — |
| other | 0.170 | 0.04% | — |

### 4.4 gate / timing / launches 對照（p68 run vs p67 run）

| 項目 | 值（p68 profile run） | Phase 67 run（對照） |
|---|---|---|
| rc | **0** | 0 |
| wall（timeout 計時） | **1.361455770 s** | 1.316340797 s |
| SUMMARY gate failures | **0** | 0 |
| KV q / k / v relL2 | **2.908220e-03 / 2.862497e-03 / 1.724066e-03** | 同（逐位） |
| MLP delta relL2 | **1.149935e-04** | 同（逐位） |
| `fused_kv` | launches=39 wall_ms=**233.059**；xmx_calls=13 rc=0 rope=13 impl `jit:gemm:any`；**profile_ms prologue=85.089 gemm=31.267 rope=116.526** | launches=39 wall_ms=232.942；xmx_calls=13 rc=0 rope=13 |
| `fused_mlp` | launches=256 wall_ms=**480.017**；xmx_calls=128 rc=0 epilogue=64 impl `jit:gemm:any`；**profile_ms prologue=80.207 gemm=60.823 epilogue=338.314** | launches=256 wall_ms=482.482；xmx_calls=128 rc=0 epilogue=64 |
| ref_kv / ref_mlp | 23.037 ms / 45.864 ms | 23.155 / 46.048 |
| H2D / memsets / D2H qkv / D2H delta | 43.4 ms / 0.5 ms / 0.5 ms / 0.1 ms | 36.6 / 0.5 / 0.4 / 0.2 |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 |
| all-rows nz q/k/v/delta | 458,751/458,752；458,751/458,752；458,747/458,752；344,063/344,064 | 同 |
| gate.log | baseline 07:10:05Z → after 07:10:07Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,128→29,054；after GPU mem 415 MiB（xpu-smi max；後回 228）、power 82 avg（max 88）、temp 44、util 0%；leftover p68 procs=0 | — |
| gate.log md5 | **f1fa9ba1e9a3c77ef8a41003b147bb3a** | f349d655… |
| rc.txt / wall.txt md5 | ccbcc4e4… / 4e97078d… | — |

- **profiling 唔影響 parity / output**：KV/MLP relL2 逐位同 p67/p65 validated（2.908220e-03、2.862497e-03、1.724066e-03、1.149935e-04），all-rows nz、maxabs/l2 同 p67 log 逐位相同。
- **timing 噪聲**：一次 run、無 warm 對照；fused_kv 233.059 vs p67 232.942（+0.1%）、fused_mlp 480.017 vs 482.482（−0.5%）→ 正常 run-to-run 噪聲級；profiling 開關（多行 print）佔 <0.05% wall。
- WI/SLM：KV prologue 13×1,280 WI / RoPE 13×280 WI（各 launch ≤ 98,304）；MLP prologue 64×256 / epilogue 64×256 WI；SLM KV prologue 23,552 B/WG、MLP epilogue 115,712 B/WG ≤ 131,072 B；oneDNN GEMM 由 oneDNN 內部 schedule（無 SYCL WI cap）。**任何 kernel launch ≤ 98,304 WI**。
- **沒有 retry、沒有第二 run、沒有其他 shape**（依規則：只 run 一次；gate PASS 後停止）。

### 4.5 monitor（`runs/minharness_mlp_R64_p68_profile/mon.log` md5 1154a586…；0.5 s 迴圈、4 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB | GPU power W | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 07:10:05.58 | 0 | 0 | 228 | 58 | 43 | 1200 |
| 07:10:06.41 | 0 | 0 | 482（H2D） | 58 | 44 | 1200 |
| 07:10:07.20 | **100** | **100** | **859** | **91**（avg 91，max 94，current 94） | 44 | 2600 |
| 07:10:07.99 | 0 | 0 | 322（xpu-smi 瞬時） | 60 | 44 | 1325 |

- **VRAM peak 859 MiB** ≪ 28 GiB target；收尾 gate after 讀數 415（xpu-smi max；再查 07:11:33Z 回 **228**、xpu-smi ps No data）；host MemAvailable **min 28,676 MiB**（host_mem.log md5 78ac354e…；6 samples；baseline 29,128、收尾 29,054）→ headroom 充足。
- 收尾 GPU：util 0%、mem 228 MiB、power 58–59 W、temp 43–44 °C、1200 MHz（07:11:33Z、07:36:35Z）。
- 註：run 只有 ~1.4 s（monitor 4 samples，1 個 100% sample）；power peak 91 W（p67 97 W）、temp peak 44 °C（p67 45 °C）、freq peak 2600 MHz（p67 2800）——正常範圍。

### 4.6 health（跑後 gate.log after 07:10:07Z；手動 07:11:33Z、07:36:35Z）

- engine_resets **0→0**、oops **0→0**、oom **0→0**、zombies **0→0**；owner healthy **3→3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1）。
- GPU util 0%、mem **228 MiB**、power 58–59 W、temp 43–44 °C、freq 1200 MHz、`xpu-smi ps` No data；無殘留 `xpu_p68_minharness` process（leftover p68 procs=0）；uptime 2:17 → 2:42（同 12:54 開機，**無 reboot/poweroff**）。
- `/tmp/xuan-xpu-p66` native 9b0f7627…、`/tmp/xuan-xpu-p67` native b62221b6…、src c565fe4d… 未變；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b` 保留。
- **事故：無**。冇 segfault / timeout / reset(0→1) / Oops / OOM / zombie / SSH hang；冇 retry、冇第二個 shape/run；冇 sysfs reset；冇 poweroff/reboot；冇 kill owner 容器。

---

## 5. 靜態分析：profiling 結論（核對 p67 假設）

**實測（p68 run，`P66_PROFILE[_VERBOSE|_MAIN]=1`）→ 結論：**

1. **oneDNN primitive 每次 create/JIT compile → 唔係主因（假設被否證一部分）**。`xpu_i8_gemm.cpp` 有 primitive cache（`g_cache` keyed by `{dev, M, K, N, dst_dt, has_bias, w_scale_scalar, has_res_scale}`；`get_state` 命中則唔重建 primitive）。本次：KV 13 calls → **2 misses**（M=5 第一次 17.059 ms、M=4 第一次 11.718 ms；其餘 11 hit 平均 0.226 ms）＝ **28.777 ms / 31.267 ms（92%）**；MLP 128 calls → **2 misses**（fc1 M=1 15.508 ms、fc2 M=1 17.225 ms）＝ **32.733 ms / 60.823 ms（54%）**；126 hits 平均 0.2826 / 0.1633 ms。→ **JIT/primitive creation 只在每種 M 第一次發生（~11.7–17.2 ms 一次），之後 hit 係 sub-ms**。**「每次 call 都 JIT」唔成立**（`gemm_impl='jit:gemm:any'` 只係 impl 名稱，唔代表每次重建）。`jit:gemm:any` 係 oneDNN 的 JIT GEMM（XMX）impl 名。
   - **KV 的 2 次 miss 原因**：R_t=5 → 13 tiles：12 個 M=5、最後 1 個 M=4 → cache key 含 M → M=4 需要另一個 primitive（JIT 第二次 11.718 ms）。**MLP**：R_t=1 → M=1，fc1 與 fc2 各 1 個 M=1 primitive（第一次各 15.5 / 17.2 ms；之後全 hit）。
   - **若把 KV 改成一個 tile（R_t=64）**：M=64 新 primitive → 1 次 miss（~17 ms 級，估）＋1 個 GEMM call；總 GEMM 由 31.3 → ~17–18 ms；但 prologue/RoPE 由 13 個 tile 變 1 個（~6.5 + ~9 ms 若線性縮放；實際可能更慢因 1 WG/row 的單行成本固定 → 見下）→ **tile 變大主要慳 SYCL kernel 的 launch/排程同 WG 內更多並行（同一 kernel 內 64 WG），但唔改變「1 WG per row」的單行算量**。
   - **primitive cache 的可靠改進（Phase 69 可做）**：key 唔應該用 M（一個 M 一條 primitive）而係用 oneDNN 的 dynamic-shape（`DNNL_RUNTIME_DIM_VAL`）或固定 M=chunk（e.g. 固定 rows 一個 primitive，最後不足的 tile 用同一 M 但只算 rows？→ 要小心 pad）；或者預熱（warm-up）在正式前用 dummy 一次（第一輪 profiling 已經顯示第一次 call 係 miss 15–17 ms → warm 後 wall 變 233−28.8=204 ms KV / 480−32.7=447 ms MLP，**如果** warm 後再 call）。**注意**：p68 run 係「cold」一次過計算，所以 miss 成本計入 wall；**Phase 69 若要量「steady-state 每層」應分開 warm/cold**（warm 後 KV ~204 ms、MLP ~447 ms）。
2. **主因：SYCL row-level kernels（佔 86.5% KV、87.2% MLP）**：
   - KV **RoPE/gather 116.526 ms（50.0%）**：13 launches × 5 rows × 56 heads = 280 WI/launch；SLM 0；每 WI 做 q/k 各 128 的平方和（double）、1/sqrt、再 128 維 norm+rope 寫 f16 → 每 WI ~512 FLOP + 256 記憶體存取（+ double 除）→ 13 launches 但每次 280 WI（=8.75 WG 的 32-lane sub-group 或 280 WG? 實作：`h.parallel_for(range<1>(total), [=](id<1> id))` → 280 WI 一個 range，喺 B70 得 280 個 work-item ≈ 5 WG（64）或 280 條 SIMD lane → 太少並行；**每個 tile 只有 280 WI，13 次 → 3640 WI 總量**；8.96 ms per 280 WI → ~32 µs/WI 級 → 好可能係 kernel launch/排隊 + 低 occupancy（`range<1>` 無 nd_range、無 WG 數目控制）+ double 運算慢（B70 double = 1/64 rate?）+ q/k 每 head 反覆讀 qkv（5 rows × 56 heads × 512 B read）→ **ASSH**）。
   - KV **prologue 85.089 ms（36.5%）**：13 × 6.545 ms/tile；每 tile 5 rows × 256 WI = 1,280 WI；SLM 23,552 B/row × 5 = 117,760 B（≤131,072）→ occupancy 1 WG/WG? → 5 個 WG × 256 WI，每 row 一個 WG：**WG 內 ConvRot butterfly 係 lane 0 串行**（g=256 → log2 256=8 層 × 128 對 = 1,024 對，248 個 WI 等 lane 0）、rowwise max 係 lane 0 串行掃 K=5376、per-row pass 4 次 K 迴圈（256 WI × 21 次）→ **單 WG 每 row 時間 6.5 ms**，5 個 WG 並行 → 唔係線性。
   - MLP **epilogue 338.314 ms（70.5%）**：64 tiles × 1 row × 256 WI（SLM 115,712 B/WG → 1 WG/row → tile=1）；每 row 內：SwiGLU 56 元素/WI、ConvRot 56 組 ×（lane0 butterfly 1,024 對）、rowmax lane0 掃 14,336、quant 56 元素/WI → 5.286 ms/row → **1 row/tile 的 epilogue kernel 完全冇並行（1 WG = 256 WI）**，64 次 launch 序列化 → 338 ms = 64 × 5.29 ms。**SLM 115.7 KB 令 occupancy=1 且 R_t=1**。
   - MLP **prologue 80.207 ms（16.7%）**：64 × 1.253 ms。
   - **alloc/free 0.12 / 0.50 ms、final_wait 0.003 / 0.001 ms、other 0.05 / 0.17 ms** → 幾乎零，**唔係 bottleneck**（否定「scratch/alloc/event overhead」假設）。注意 alloc 係 R 行一次過，唔係 per-tile。
3. **rough 成本模型（ASSH，用於 Phase 69 估計，非實測）**：每 tile 固定成本主導（kernel launch + end-of-kernel drain + WG 排程）；prologue 6.545 ms / 5 rows → 1.31 ms/row（13 tiles 總 85.1 ms）；RoPE 8.96 ms / 5 rows → 1.79 ms/row；MLP epilogue 5.29 ms/row；MLP prologue 1.25 ms/row。**如果** compact tile 把 #tiles 降到 1（KV R_t=64）／2-row（MLP R_t=2）：
   - KV：prologue 1 ×（64 rows × 1.31 ms/row ≈ 84 ms? 如果線性）→ **唔會變快** 除非 kernel 本身更快（compact 版本省掉 rowbuf SLM → 少 23 KB SLM → occupancy 升（多 WG 同時）？B70 SLM 131,072 B/WG → 新 SLM 2,048 B/WG × 64 WG = 131,072 B（全部 fit）；p67 23,552 × 5 = 117,760 B（5 WG）→ 由 5 WG 到 64 WG → **並行度 ×12.8**，prologue 理論 ~85/13（如果 p67 每個 tile 只 5 WG 並行，13 tiles 序列）→ 1 tile × 64 WG 並行 → ~6.5 ms 上限（依賴 SLM/並行實況）。**ASSH**。
   - RoPE：p67 RoPE 每 tile 280 WI（5 rows × 56 heads）→ 若 R_t=64：64×56=3,584 WI（≤98,304）1 個 launch → 13 launches → 1 launch；牆鐘時間取決於有多少 WG 可並行（B70 64 EU?）→ **ASSH** 會不會由 116.5 → ~64/5×8.96? 唔線性；保守估計 20–40 ms。
   - MLP epilogue：SLM 58,368 B/WG → R_t=2（116,736 B）；2 rows × 256 WI = 512 WI/launch → 32 launches vs 64；每 row 5.29 ms × 64 → 若 2 WG 並行（116.7 KB ≤ 131,072 → 2 WG fit）→ 338 → ~169 ms（2×）＋ kernel 內部 lane0 串行唔變；**R_t=2 只省 2×**。要再快就要改 epilogue kernel 本身：把 ConvRot butterfly 由 lane0 串行改為 256 WI 並行的 log2(g) 階段（WG：`for len` 層之間 `group_barrier` + 每 WI 做一個 butterfly pair）→ 理論 ~×8–16 快（1,024 對 ÷ 256 WI = 4 對/WI × 8 層 = 32 ops vs lane0 1,024 對×…）→ **ASSH**；同樣 rowmax 改 subgroup/WG reduce（p67 係 lane 0 掃 14,336 → 改 256 WI 並行 reduce → ~×10）；prologue 同（lane0 butterfly + lane0 rowmax）→ **kernel 內串行化先係真主因，唔止 SLM/occupancy**。**Phase 69 首要做：epilogue/prologue kernel 內 ConvRot+rowmax 並行化 + compact SLM 提 tile**。

> **ASSH 標示**：上列「1 WG per row、lane 0 串行、低並行」係由 profiling 的 per-tile 固定成本（6.5/9.0/5.3/1.25 ms per tile）＋ kernel 程式碼（§2.2 p67 版本：`if (lid == 0)` butterfly、rowmax；`range<1>` RoPE 280 WI）推導，**冇** per-kernel GPU 內部計數（冇使用 profiler counter）；Phase 69 用優化後 run 的實測檢驗。

---

## 6. P68 優化設計/實作（p68b tree；default OFF；**未上 GPU**）

### 6.1 設計決策（根據 §5）

| 假設 | 實測結論 | 設計（p68b） | default |
|---|---|---|---|
| oneDNN primitive 每次 create/JIT（`jit:gemm:any` 每次） | **否**（cache 有命中；只在 M 第一次 miss） | (i) 保留 cache；key 用實際 M（p67 已如此）→ 唔改；(ii) 避免 M=4 尾 tile miss：用相同 M 或 dynamic shape → **Phase 69**（見 §7）；(iii) warm vs cold 分開量（Phase 69 profiling plan） | — |
| MLP row tile=1、每 row launch/epilogue | **是**（SLM 115,712 B/WG → R_t=1；64 tiles × 5.29 ms epilogue + 1.25 ms prologue） | **compact epilogue**：in-place ConvRot（gbuf 重用）、SLM (ffn+g)*4=58,368 B/WG → **R_t=2**；(無第二個 ffn-sized f32 buffer) | `P68_OPT_TILE=1` |
| epilogue SLM 115.7 KB occupancy 1 | **是**（R_t=1） | 同上；**再下一步（Phase 69 候選）**：ConvRot butterfly 由 lane0 串行 → 256 WI 並行（log2(g) 階段 + group_barrier）、rowmax 由 lane0 掃 → WG/sub-group reduce；sw 可改 f16/i8？→ 需 parity，Phase 69 | （Phase 69 再做） |
| prologue SLM 23,552 B/row → KV R_t=5、MLP R_t=1 | **是**（85.1 / 80.2 ms，13/64 tiles） | **compact prologue**：SLM (wg+g)*4=2,048 B/WG；刪 rowbuf[hidden]（組內重讀 x bf16 + AdaLN 重算）；rowmax 改 atomic_ref<float> fetch_max；KV R_t=64（1 tile）、MLP prologue 同 kernel（R_t 由 epilogue 限制=2） | `P68_OPT_TILE=1` |
| KV tile=5 → 13 slices 序列化（13 prologue + 13 GEMM + 13 RoPE） | **是**（85.1 + 31.3 + 116.5 ms） | 同上：KV R_t=64 → **1 prologue + 1 qkv GEMM（M=64）+ 1 RoPE（3,584 WI）**；WI 16,384/3,584 ≤ 98,304；SLM 64×2,048=131,072 = cap | `P68_OPT_TILE=1` |
| alloc/event/D2H overhead | **否**（0.12/0.50/0.003 ms） | **唔改**（唔值得風險）；唔做 scratch reuse/persistent pool | — |
| oneDNN GEMM 每次 call 有 `stream` wrap / args map | 每 call ~0.28/0.16 ms（hit）係 GEMM 本身，唔係 overhead | 唔改（event/stream 重用收益 <0.1 ms） | — |

### 6.2 實作（p68b tree：`/tmp/xuan-xpu-p68b`；由 p68 profiling tree 派生）

**新 kernel（`dit_perf_opt.cpp`，+303 行 + wrapper 改動）**：

1. **`launch_fused_prologue_tile_compact`**（`detail_kernels`）：`SLM = (wg 256 + g 256) f32 = 2,048 B/WG`；`range R*256 WI, wg 256`。算術與 p67 prologue 相同 — RMSNorm（double sq 累加 + `wg_sum_reduce`）、per-row AdaLN（`nrm*(1+s)+sh`；`mod_row<0`→0）、ConvRot（每組 gbuf[g] 蝴蝶 ×1/√g）、rowwise max |convrot|（**atomic_ref<float, relaxed, device, global>::fetch_max**，每 row 一個 `d_rmax[wid]`，**每 launch `sycl::malloc_device<float>(R)` 256 B** + `ev.wait()` 後 free）、rowwise int8 quant（`nearbyint`、clamp ±127、`qscale = max/127`）。**p67 prologue 的 rowbuf[hidden] 刪掉**：每組重讀 `x[c]`(bf16) + scale_table/shift_table 重算 AdaLN（第二次 pass 重算 ConvRot）。`use_zero_row`、`row_offset+wid`、`gn=min(g,K-g0)` 同 p67。
   - **p68b 新增 `d_rmax` 用 `atomic_ref<float>` fetch_max**：已用 B70 trivial probe（`trivial.cpp`）驗證 `atomic_ref<float, relaxed, memory_order::relaxed, device, global>` `fetch_max` 在 B70 可行（`max=31.5` 正確）；CPU host-device test 亦通過（R=1/2/3：0 mismatch）。
   - **注意 `ev.wait()` 在 kernel 提交之後、free 之前**（wrapper 原本之後亦 `ev_prologue.wait()`；compact 版本在 launch 函式內先 wait 再 free d_rmax；再 return ev → wrapper 再 wait 無害）。
2. **`launch_fused_mlp_epilogue_tile_f32in_compact` / `_bf16in_compact`**（template `TIn`）：`SLM = (ffn + g) f32 = 58,368 B/WG`（p67 115,712 B）；SwiGLU → in-place ConvRot（寫回 sw[g0+j]）→ rowmax |sw| 存 `gbuf[0]`（g≥1）→ quant 讀 sw。**同 p67 算術**（同一 RNE/`nearbyint`/clamp/scale 公式）。
   - 注意 p67 的 `sqbuf[ffn]` 係 ConvRot 輸出 buffer；compact 直接 in-place 覆寫 sw（組內獨立），所以冇第二個 ffn buffer → SLM 一半。
3. **wrapper wiring**（KV + MLP）：`opt_tile = p68_opt_tile()`（`P68_OPT_TILE` env，default 0）；`slm_prologue_per_wg = opt_tile ? (256+g)*4 : (256+hidden+g)*4`；MLP `slm_epilogue_per_wg = opt_tile ? (ffn+g)*4 : (2*ffn+g)*4`；`rt = row_tile_for(...)` 由此得出：KV `rt=min(64, 98304/256=384, 98304/56=1755, 131072/2048=64)=64`（R=64 → 1 tile）；MLP `rt=min(384, 131072/58368=2)=2`；呼叫 compact kernel（prologue / epilogue），否則 p67 kernel（**p67 路徑完全唔變**）；tile plan print 加 `opt_tile` 欄位；**冇改 gate/ref/toggles**。
4. **header（`dit_perf_opt.hpp`）**：3 個新宣告（`launch_fused_prologue_tile_compact`、`launch_fused_mlp_epilogue_tile_f32in_compact`、`launch_fused_mlp_epilogue_tile_bf16in_compact`）+ 文件註解（WI/SLM 數字、NOT GPU-validated）。**無新 link 依賴**；`xpu_i8_gemm.cpp` 唔改。
5. **harness**：唔改（p68 harness 已支援 `P68_OPT_TILE`？→ **p68b run script** env echo 加 `P68_OPT_TILE=${P68_OPT_TILE:-0}`；`ph68b:` 說明行；harness 本身唔需要新 flag（env 由 wrapper 讀）。**p68b harness = p68 harness 逐位相同**（md5 ee648d32…）。
6. **scripts**：`p68b_build_minharness.sh`（同 p68 flags、目錄 p68b、binary xpu_p68b_*）、`p68b_preflight.sh`、`p68b_run_minharness.sh`（tag 預設 `minharness_mlp_R64_p68_profile`、`P68_OPT_TILE` 預設 0 → **用家要開 `P68_OPT_TILE=1` 先會行 compact 路徑**；timeout/monitor/gate 不變）。

### 6.3 安全約束檢查（p68b，靜態）

- **WI cap**：KV compact prologue：R_t=64 × 256 = **16,384 WI** ≤ 98,304；RoPE：64 × 56 = **3,584 WI** ≤ 98,304；MLP compact prologue/epilogue：2 × 256 = **512 WI** ≤ 98,304；oneDNN GEMM 唔係 SYCL WI（oneDNN 內部）。**全部 ≤ 98,304。**
- **SLM**：KV prologue 64 × 2,048 = **131,072 B**（= 上限；若 B70 runtime 報細過 131,072 → launch 會 fail；Phase 69 要先確認，否則 cap R_t 到 32（65,536 B）／16）；MLP prologue 2×2,048=4,096 B；MLP epilogue 2×58,368=**116,736 B** ≤ 131,072；RoPE 0。**≤ 131,072 B。**
- **default off**：`P68_OPT_TILE` unset → p67 kernels/caps 完全唔同路（p68 結果 = p67 行為；本階段唯一 GPU run 已證 p67 路徑）。**toggles default off / validated path 未改**（p10/p5 未 wire；本階段唔改）。
- **fail-closed**：compact 路徑只用於 `opt_tile=1`；`slm_*_per_wg > slm_cap` 仍然 fail（KV：2,048×… 唔會；MLP：58,368 ≤ cap）；`rt_pro/rt_epi == 0` 仍 fail。**冇新增可能 silent 出錯的路徑**；`xpu_i8_gemm` cache key 唔變。
- **memory**：KV 新 `d_rmax` R×4 B（256 B）／launch；MLP 唔需要；scratch 大小不變（R×hidden i8、R×2*ffn f32、R×ffn i8、R f32…）。

### 6.4 驗證（唔上 GPU；ASan/B70 CPU）

| 項目 | 結果 |
|---|---|
| p68b build（`p68b_build_minharness.sh`，icpx 2026.2.1 + dnnl 2026.1.1，flags 同 p68） | preflight rc=0、native rc=0、**0 errors / 0 warnings**（logs 空）；native **522614749f86a2674608717da586af53**、preflight **9d67c6f02123cf165dfb3649e5aa19ec**；src `dit_perf_opt.cpp` **0de87048…**、hpp **98eceb0e…**、harness ee648d32…（未改）、`xpu_i8_gemm.cpp` 6bbea47f…（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`nm` → xpu_i8_gemm_bf16/f32/stats 存在；`ldd` dnnl=1 |
| ASan `--no-gpu` R=1（default） | **rc=0**；ref_kv 156.464 ms、ref_mlp 311.452 ms；gate failures=0；log **8bacc533…**；無 ASan 報告 |
| ASan `--no-gpu` R=1 + P68_OPT_TILE=1/P66_PROFILE_MAIN=1 | **rc=0**；log **8ec71d23…**（no-gpu 唔行 compact kernel，只係 env wiring 冇 crash） |
| ASan `--no-gpu` R=1 + P68_OPT_TILE=1 + 3 profile env | **rc=0**；log **c5f0f343…** |
| ASan `--no-gpu` rehearse R=64 | rc=0、wall 31.037 s；REHEARSE 行係 p64 靜態 plan（唔知 opt env）；bounds ok=1；log **643fb1d9…** |
| ASan `--no-gpu` reject-test | 7/7 PASS、failures=0；log **32131cd…** |
| **CPU host-device parity test**（`tests/test_compact.cpp`；`queue{aspect_selector(aspect::cpu)}` = i5-13600K，**無 XPU**；icpx -O2，無 ASan） | 同一輸入下 **compact prologue vs p67 prologue**：R=1 → 0/5,376 int8 mismatch（scale_a=scale_b=0.015769321）；R=2 → 0/10,752（0.018014455）；R=3 → 0/16,128（0.018231183）。**compact epilogue vs p67 epilogue**：R=1 → 0/14,336（scale 0.15642537）；R=2 → 0/28,672。**exact（0 mismatch、scale 相同）**。R=3 epilogue 喺 CPU OpenCL backend 出 `UR_RESULT_ERROR_OUT_OF_RESOURCES`（連 p67 epilogue 都一樣；CPU device 的 WG SLM/資源限制，非 compact kernel 問題）；**GPU 未跑**。 |
| ASan CPU test（`-fsanitize=address`，host device） | R=1 → 通過（0 mismatch），但 DeviceSanitizer 報 leak（因為測試程式喺 `malloc_device` 之後冇 free 就 exit — 係 **測試程式** 的問題，唔係 kernel；已修正測試流程後 native 乾淨）。**註：ASan icpx binary 一律帶 DeviceSanitizer → 唔上 GPU（照規則）；CPU host-device 都經 OpenCL runtime，所以 ASan-CPU 測試只作輔助**。 |

**NOTE（設備/規則）**：`test_compact.cpp` 用 SYCL `aspect::cpu` 喺 B70 的 i5-13600K 上執行（SYCL CPU runtime = OpenCL CPU / oneAPI CPU RT）。**冇用 XPU**；不過 SYCL 的 `get_devices()` 會枚舉到 B70 GPU 但隊列建在 CPU device 上——**XPU 冇任何 kernel／memory 操作**；ASan 版本因 DeviceSanitizer 有 drain 行為，先用 native 版本，ASan 版本只作 CPU 端輔助（同上 p67 規則：ASan binary 只在 `--no-gpu` host 用）。

---

## 7. Phase 69 驗證步驟與預期 timing（交棒）

1. **先確認 B70 runtime SLM 上限 / compact KV R_t 可行**：Phase 69 第一個 run 前，用一個 static check（`device.get_info<info::device::local_memory_size>()` 或 oneAPI 文件）確認 SLM/WG ≥ 131,072 B；若 <（例如 64 KiB 或 128 KiB 但 oneDNN 佔用）→ 把 KV `rt_pro` cap 到 32（64 × 2,048 = 65,536 B）或 16，再跑。
2. **Phase 69 單次 gated native R=64 run（新 tag；`P68_OPT_TILE=1 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`）**：同 p68 script 的 timeout INT300+45 grace、單 process/queue/handle、monitor/gate、baseline clean 才跑；**只一次**（一經 gate fail/reset/timeout 即停）。預期（**ASSH**，基於 p68 profile 的成本模型）：
   - KV：1 tile：prologue 1 ×（64 rows，64 WG 並行；SLM 64×2,048=131,072）→ 目標 **~6–10 ms**（p68 prologue 85.1 ms / 13 tiles = 6.5 ms per 5-row tile → 若並行度 ×12.8 → 6.5 ms 級）；qkv GEMM M=64（新 primitive 1 miss ~17 ms；steady 0.3 ms 級？不確定 M=64 的 XMX 成本）；RoPE 1 launch 3,584 WI（p68 13×8.96 ms：每 tile 280 WI → 1 個 launch 3,584 WI；若 B70 可並行 ~100–300 WI/SIMD 單元 → 可能由 116.5 → **~10–30 ms**（ASSH））。**KV 總目標 ≤ 10 ms 唔一定一次達標**（RoPE kernel 本身 double/lane 行為、GEMM cold M=64），Phase 69 先量 **prologue / gemm / rope** 新值再決定。
   - MLP：R_t=2：prologue 32 tiles? 唔—tile=2 rows → 32 tiles ×（2-row prologue SPAN？compact prologue 一個 launch 2 WG）；epilogue 32 launches × 2 rows（2 WG 並行，SLM 116,736 B）；fc1/fc2 GEMM M=2（新 primitive 1 miss each ~15.5/17.2 ms；hit 0.28/0.16 ms）；預期 epilogue ~169 ms（2×）＋ prologue ~40 ms（2×）＋ gemm ~61 ms（M=2 可能與 M=1 同級）→ **~250–270 ms**（vs 480）。**MLP ≤ 25 ms 唔會喺呢步到**：要再改 kernel 內部的 lane0 串行（ConvRot butterfly 並行、rowmax reduce）＋ epilogue SLM 再減（sw f16? 需 parity 檢查）＋ 更大 R_t（4/8）；同埋 oneDNN GEMM 的 M=1→M=2 是否線性未驗。
   - **注意**：warm/cold 要分開量（同一 run 內可先 warm-up 一次？→ Phase 69 設計：跑兩個 sub-step？規則一次 run＝一個 process 但 harness `--mlp-blocks` 可做多次 call 量 steady；Jordan：Phase 69 可以用 `--mlp-blocks 1` 量 warmed 2nd call，但唔加第二個 shape）。
3. **fused A/B vs dense/omni**：fused_kv/fused_mlp（`P68_OPT_TILE=1`）vs p10 dense oneDNN GEMM 與 omni；relL2 對 dense（dense p10 用 bf16 intermediate → 標準要定）；R=8192 p10 end-to-end（p10 未 wire `P10_USE_FUSED_*`；weight-resident/VRAM budget：R=8192 chunk_rows 要 re-chunk）。
4. **attention micro-opt（NIMNIM old sidecar）**、**p50c/d/e**、**av-vd / video-vae-encode GPU parity**、**B18/B19（owner 項）**、**phase51-integration.patch 對真 tree**。
5. **狀態**：B70 開機（uptime 2:42；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p68`（profiling tree）、`/tmp/xuan-xpu-p68b`（opt tree，未上 GPU）保留；`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改；worktree `xpu/phase68/patches/`、`samples/p68_minharness/`、`XPU_PORT_PHASE68.md`；**未 commit**。

---

## 8. 說明 / 評述

1. **本階段最重要成果**：`P66_PROFILE=1` 已經可提供足夠分解（p66 已有）；本階段只加「每 GEMM call + cache hit/miss + tile plan + wrapper 總量」的 minimum verbose；**單次 gated native R=64 profiling run PASS**（rc=0、wall 1.361 s、gate failures=0、parity 逐位同 p67/p65、resets/Oops/OOM/zombies 0→0、healthy 3、VRAM peak 859 MiB、host avail min 28,676 MiB、power peak 91 W、temp 44 °C、無 retry/無第二 run）。
2. **profiling 的關鍵發現（同 p67 假設不同）**：(a) oneDNN primitive **唔係**每次 create/JIT——cache 每次 M 第一次 miss（KV M=5 17.1 ms、M=4 11.7 ms；MLP fc1/fc2 M=1 15.5/17.2 ms），其餘全 hit（0.22–0.17 ms）；miss 合計 KV 92% / MLP 54% 的 GEMM 時間，但 GEMM 只佔 wall 13.4% / 12.7%。(b) **SYCL row-level kernels 才是主因**：KV RoPE 116.5 ms（50.0%）＋ prologue 85.1 ms（36.5%）；MLP epilogue 338.3 ms（70.5%）＋ prologue 80.2 ms（16.7%）。(c) alloc/event/D2H **唔係**。→ 優化方向應係 **kernel 內在並行化**（lanes0 串行 ConvRot/rowmax → WG 並行）＋ **SLM 縮細提 tile**，而唔係 primitive cache。
3. **P68 優化（p68b）範圍**：只做 **tile/SLM**（compact prologue 2,048 B/WG、in-place-ConvRot compact epilogue 58,368 B/WG → KV R_t=64、MLP R_t=2），default OFF（`P68_OPT_TILE=1`）；**未做** kernel 內部 lane0 並行化（Phase 69 候選，預期才是 MLP epilogue / KV prologue / RoPE 的真正 ×8–16 改善）；**未做** warm-up / M key / dynamic shape（Phase 69）。
4. **p68b 的驗證限制**：本階段只做 compile/link（0 err/0 warn）、ASan `--no-gpu`（host refs；唔行 device 路徑）、**CPU host-device parity test**（R=1/2 完全一致 0 int8 mismatch；R=3 因 CPU OpenCL WG SLM 限制連 p67 kernel 一齊 fail（唔係 compact kernel 問題）、GPU 未跑）、rehearse/reject。**compact kernel 未經 B70 GPU 驗證**（依規則：本階段唔再加 run）→ Phase 69 必須先跑單次 gated run 驗 parity（p67 gate 定義不變）＋量 time。
5. **CPU host-device parity test 的意義**：i5-13600K 上 `aspect_selector(aspect::cpu)` 的 SYCL device 執行 compact kernel 與 p67 kernel 在同一輸入下 **逐 bit 相同（int8 0 mismatch、scale 相同）** → 算術無誤（只係 SLM/並行結構改變）。**呢個係 CPU 上嘅數值驗證，唔係 B70 GPU 驗證**；GPU 的 `atomic_ref<float>` fetch_max、SLM cap 131,072 B/WG、以及 R_t=64 / R_t=2 的實際行為仍待 Phase 69。
6. **Risks（Phase 69 前要知）**：(a) KV compact prologue SLM = 64 × 2,048 = **131,072 B 剛好係 cap** → 若 B70（或 oneDNN/驅動）報細過，launch fail → 需要 cap R_t（32/16）；(b) `atomic_ref<float>` fetch_max 係 relaxed，單一 row 內多個 WI 爭用 → rowmax 正確（max 係交換/結合）但性能未驗；(c) compact prologue 重算 ConvRot/x 讀取 → 對 B70 帶寬係否可接受未驗；(d) p68b 只係門檻（R_t=2），不足以達到 MLP ≤ 25 ms；請 Phase 69 一併做 kernel 內並行化（§5.2）。
7. **限制**：本階段只有 Lt=1 的 host gate（與 p67 同）；`--no-gpu` preflight 唔會行 device 路徑；CPU host-device test 唔係 GPU；p68b 未上 GPU；**冇跑 p67 bf16-fc1 canary、冇開 P66_PROFILE 於 p67 run、冇 second shape**。**冇 commit、冇私密資料**。

---

## 9. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE68.md`（本檔）
  - `xpu/phase68/patches/`：`README.md`、`p68_dit_perf_opt_profile.patch`、`p68_dit_perf_opt_hpp_profile.patch`、`p68_harness_profile.patch`、`p68_build_minharness_script.patch`、`p68_preflight_script.patch`、`p68_run_minharness_script.patch`、`p68_dit_perf_opt_opt.patch`、`p68_dit_perf_opt_hpp_opt.patch`、`p68b_build_minharness_script.patch`、`p68b_preflight_script.patch`、`p68b_run_minharness_script.patch`
  - `samples/p68_minharness/scripts/{p68_build_minharness.sh, p68_preflight.sh, p68_run_minharness.sh}`（p68 profiling tree scripts；md5 c2712d46… / 06961325… / 766921b1…）
  - `samples/p68_minharness/tree/{dit_perf_opt.cpp 1c7e84ce…, dit_perf_opt.hpp 5c162d0c…, xpu_p57_fused_small_test.cpp ee648d32…, xpu_i8_gemm.cpp 6bbea47f…}`（p68 profiling tree；p67 tree 的未改檔 = `samples/p67_minharness/tree/*`）
  - `samples/p68_minharness/logs/{preflight_nogpu_R1_p68.log fd49e48c…, preflight_nogpu_R1_p68_profenv.log 80e511c5…, preflight_rehearse_R64_p68.log d87e91ce…, preflight_reject_R1_p68.log 023c204b…}`
  - `samples/p68_minharness/runs/minharness_mlp_R64_p68_profile/{env_snapshot.txt 07607fc1…, gate.log f1fa9ba1…, harness.log a5a6ceb5…, host_mem.log 78ac354e…, mon.log 1154a586…, rc.txt ccbcc4e4…, wall.txt 4e97078d…}`
  - `samples/p68_minharness/scripts_b/{p68b_build_minharness.sh 8a95f639…, p68b_preflight.sh 1df11d87…, p68b_run_minharness.sh 0b242d78…}`、`tree_b/{dit_perf_opt.cpp 0de87048…, dit_perf_opt.hpp 98eceb0e…, xpu_p57_fused_small_test.cpp ee648d32…, xpu_i8_gemm.cpp 6bbea47f…}`、`logs_b/{preflight_nogpu_R1_p68b.log 8bacc533…, preflight_nogpu_R1_p68b_opt.log 8ec71d23…, preflight_nogpu_R1_p68b_optprof.log c5f0f343…, preflight_rehearse_R64_p68b.log 643fb1d9…, preflight_reject_R1_p68b.log 32131cdc…}`、`tests/test_compact.cpp`
- B70：`/tmp/xuan-xpu-p68`（profiling tree + `bin/xpu_p68_minharness_native b9bac7ee…`、`bin/xpu_p68_minharness_preflight 74ee196b…`、`runs/minharness_mlp_R64_p68_profile/*`、`logs/preflight_*_p68*.log`、`p68_*.sh`）；`/tmp/xuan-xpu-p68b`（opt tree；`bin/xpu_p68b_minharness_native 52261474…`、`preflight 9d67c6f0…`、`logs/preflight_*_p68b*.log`）；`/tmp/p68t/{test_compact,test_compact.cpp,t3,t3.cpp,probe.cpp,trivial*.cpp}`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66`、`/tmp/xuan-xpu-p65` 保留；p66/p67 未改。
- bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。

---

## 10. Reconciliation with bot-2 Phase 68 tarball（外鄉人 `xpu-dit-perf-opt.tar.gz` / `PHASE68-NOTES.md`，07:06 CST）— 唯讀、未改原檔

> **背景**：coordinator 轉來 bot-2 的 Phase 68 交付（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`，md5 `670291011e72dea0f323ec76a5bf89f1`（src）/ `35f1e193560f6a36b5b37104b7737a3d`（hpp）；`PHASE68-NOTES.md`）：fast epilogue（SwiGLU 寫 `sw_temp[rows,ffn]` f32、ConvRot 只用 `groupbuf[g]` ~1 KB SLM → epilogue SLM ~1 KB/WG → R_t 大）、f32 fc1、V index 修正；佢自報「靜態未編譯/未 B70」、預期 fused_kv ~50–80 ms、fused_mlp ~100–150 ms（3–5×）。**本節係 reconcile + 對照本階段 profiling 實測（唔改 bot-2 原檔）**。

### 10.1 同本階段實測的對照（bot-2 假設 vs p68 profiling）

| bot-2 假設（PHASE68-NOTES §1–§2） | 本階段 p68 profiling 實測（單次 run，§4.3） | 判斷 |
|---|---|---|
| 「不是 oneDNN compute；primitive cache g_cache 已命中」 | **同意**：KV 13 calls 只有 2 misses（M=5 **17.059 ms**、M=4 **11.718 ms**；其餘 11 hit ~0.226 ms）＝ 31.267 ms 的 92%；MLP 128 calls 只有 2 misses（fc1 15.508、fc2 17.225）＝ 60.823 ms 的 54%；126 hits 0.2826/0.1633 ms。 | ✅ 命中；但**miss 成本唔細**（每次新 M ~11.7–17.2 ms，冷啟）——bot-2 的 ~50–80 / ~100–150 ms 估計**未計** M=64（KV 一 tile）/M=2/5（MLP R_t>1）的新 M 第一次 JIT（~15–17 ms 一個）、亦未計 warm-up 影響。 |
| 「MLP epilogue SLM 115.7 KB → R_t=1 → 64 slices」 | **同意**（epilogue **338.314 ms = 70.5%**；64 tiles × 5.286 ms）。 | ✅ |
| 「prologue SLM 23.5 KB → R_t=5 → KV 13 slices」 | **同意**（KV prologue **85.089 ms = 36.5%**；13 tiles；MLP prologue 80.207 ms = 16.7%，64 tiles）。 | ✅ |
| 「host `.wait()` 每 stage stall」 | **唔同意**：wrapper 每 stage 都 `ev.wait()`（p67 起就係），但實測 `final_wait` 0.003/0.001 ms、wrapper other 0.050/0.170 ms；stage wait 已包含在 prologue/gemm/rope/epilogue 的 measured ms 內（wait 就係該 stage 牆鐘）。**冇「額外」host stall**（GEMM 的 `stream.wait()` 已計入 gemm 31.267/60.823 ms）。 | ❌ 唔係 bottleneck（p68 的 `gemm` 已含 `get_state`+`execute`+`stream.wait`）。 |
| 「wrapper 每次 5–7 次 malloc/free」 | **唔同意**（量級）：alloc+free 總計 **0.120 ms KV / 0.498 ms MLP**（一次過 R 行，唔係 per-slice）。free 唔係 bottleneck。 | ❌ 幾乎零（<0.15% wall）。 |
| 「fast epilogue（SLM ~1 KB → R_t=128），MLP R_t=5 → 13 slices → ~5× 少 launch」 | **方向同意**，但**只解決 launch/slice 數（×5）**；**每個 tile 的單 WG 成本**（顯示喺 p68 的 per-tile ms：prologue 6.5 ms/5 rows、RoPE 9.0 ms/5 rows、MLP epilogue 5.29 ms/row）主因係 **kernel 內 lane0 串行 ConvRot butterfly + lane0 rowmax + 1 WG/row 嘅低並行**——bot-2 的 fast epilogue 亦保留同樣 `if (lid == 0)` 蝴蝶同 lane0 rowmax（見佢 cite 的 kernel 源碼）；**所以 R_t=5 只會把 13×5.29 ms≈69 ms（epilogue）→ 但 R_t=5 嘅 epilogue 只用 1 KB SLM 後係 5 rows=5 WG 並行 → 唔係 5×；ASSH**。**本階段實測 → bot-2 的 100–150 ms 係樂觀**：即使 R_t=5，MLP prologue 仍是 p67 kernel（R_t=5 → 23,552×5=117,760 B，prologue 80.2 ms 唔變）＋ epilogue 仍要 13× 5 WG 的 lane0 串行；**關鍵係 kernel 內部並行化**（本階段 §5 第 2 點）。 | ⚠️ 部分同意：tile 放大有幫助，但唔會到 ~100 ms 以下而唔改 kernel 內部。 |
| 「f32 fc1 default true」 | 已在 p67 做咗（`xpu_i8_gemm_f32`、`f32_fc1_output=true`、epilogue f32in template）；p68 run 的 MLP delta 1.149935e-04（逐位同 p67/p65）→ 已驗證。 | ✅ 已喺 p67 validated（bot-2 notes 重述 p67 work）。 |
| 「ref V index vrow[h*D+d]」 | 已在 p67 修好（host ref；device kernel 3 `vrow[d]` 不變）；p68 run KV v 1.724066e-03（PASS，逐位 p65）。 | ✅ 已喺 p67 validated。 |

### 10.2 bot-2 tarball 靜態檢查（唯讀；未改原檔）— **compile FAIL（同佢自報一致：未編譯）**

- 我喺 B70 對 `/tmp/xuan-bot2-p68/xpu-dit-perf-opt`（由 tarball 解壓）做 `icpx -fsycl -fsyntax-only -std=c++20 -I include src/dit_perf_opt.cpp` → **FAIL**（rc≠0）；再檢查：**tarball 係 pre-p66 的舊 signature lineage**（唔係「已含 p66/p67 修正」）：
  1. `launch_qk_rmsnorm_rope_gather_tile` 宣告/定義 **少了 `q_out` 參數**（declared 參數數 14，call 有 15 個參數 → `error: too many arguments to function call, expected 14, have 15`；kernel body 內寫 `qkv_out[...]` 但冇呢個名 → `use of undeclared identifier 'q_out'`/`qkv_out`）。**p66/p67 已修（header 加 `q_out`、kernel 用 `q_out`）**；bot-2 tarball 又退返去 p65 之前 14-param 版。→ **syntax FAIL**。
  2. `launch_fused_final_layer` / `launch_fused_final_modulate_linear` / `launch_fused_final_gather_linear` 的 `queue& /*q*/`（被註解掉）但 body 又用 `q`（`use of undeclared identifier 'q'`）——p66/67 已改返 `queue& q`。
  3. `wg_sum_reduce(nd_item<1> item, local_accessor<T,1>& slm, T val)`：body `auto& g = item.get_group()`（non-const lvalue ref bind 到 temporary）→ `error: non-const lvalue reference ... cannot bind to a temporary`——p66/67 的 `wg_sum_reduce(nd_item<1> item, T* s, T val)` 已修（`auto g = item.get_group();`）。
  4. 其餘（body 內 `qkv_out` 係 qkv-GEMM 嘅名，唔係 rope kernel 嘅參數）→ 同 (1) 同源。
- **結論（bot-2 tarball）**：**tarball 內容係舊 lineage（p65 或更早的 p66 修之前）＋ 新 fast epilogue kernel；唔可以直接 compile/link**（`icpx -fsyntax-only` FAIL，4+ errors）。**唔可以「直接」用嚟上 B70**（要先把 p66/p67 的 signature fixes 套返落去——即本階段 p68c 的 port）。
- **bot-2 的 fast epilogue kernel 本身**（`launch_fused_mlp_epilogue_tile_fast` / `_f32in`；`sw_temp` global f32、`groupbuf[g]` SLM、lane0 butterfly、lane0 rowmax、nearbyint/clamp/quant）**算術正同本階段 p68b compact epilogue 一致**（同一 SwiGLU/蝴蝶順序/quant）→ 已 port 落 p68c（見 10.3）。

### 10.3 p68c（本階段 reconcile 實作；**default OFF、未上 GPU**）— bot-2 fast epilogue 移植到 p67-validated tree

- `/tmp/xuan-xpu-p68c` = `cp -a /tmp/xuan-xpu-p68b` + **bot-2 fast epilogue 設計**（`sw_temp[rows,ffn]` f32 global + `groupbuf[g]` SLM ~1 KB/WG）→ 新 env `P68_OPT_FAST=1`（default 0；**implies** compact prologue `P68_OPT_TILE`）：`slm_epilogue_per_wg = g*4 = 1,024 B`；`slm_prologue_per_wg = (256+g)*4 = 2,048 B`（compact prologue）→ `rt = min(98304/256=384, 131072/2048=64) = 64`（R=64 → **1 個 MLP tile**：1 prologue + 1 fc1 GEMM M=64 + 1 fast epilogue + 1 fc2 GEMM M=64；**對比 p68 run 64 tiles**）。KV wrapper 唔變（KV 冇 epilogue；KV 依賴 compact prologue `P68_OPT_TILE` → R_t=64）。
- 新 kernel：`launch_fused_mlp_epilogue_tile_fast_f32in` / `launch_fused_mlp_epilogue_tile_fast_bf16in`（template TIn；SwiGLU→`swr` global f32；ConvRot per group 用 gbuf[g]；rowmax lane0 → gbuf[0]；quant 讀 swr；**同 p67/p68b 算術**）；header 3 個新宣告（+ `P68_OPT_FAST` env 說明）；MLP wrapper：`opt_fast` 時 allocate `d_sw_temp`（R×ffn×4 B = 3.67 MB at R=64；R 行一次過）、epilogue call 走 fast 分支、所有 error path + 正常 exit 加 `if (d_sw_temp) sycl::free`。
- **patch（vs p68b tree；`patch -p1` dry-run PASS；套用後 md5 = p68c tree）**：`p68_dit_perf_opt_fast_epilogue.patch`（0de87048… → **c84c73df875b64ee35bc8dfed6ea3e6e**）、`p68_dit_perf_opt_hpp_fast_epilogue.patch`（98eceb0e… → **3677dad657e1721e0115bb63016473aa**）、`p68c_{build_minharness,preflight,run_minharness}_script.patch`（p68b→p68c scripts：目錄/binary `xpu_p68c_minharness_*`、p68c tag 預設 `minharness_mlp_R64_p68c_profile`）。**`xpu_i8_gemm.cpp` 未改（6bbea47f…）；harness 同 p68（ee648d32…）未改**（fast 由 wrapper env 讀）。
- **compile/link（`p68c_build_minharness.sh`，flags 同 p68）**：preflight rc=0、native rc=0、**0 err / 0 warn**；native **bfc9a68a95cd20753a072e94edf0ce66**、preflight **a4fedaf9526f9da8d0993fd140e782f6**；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688。
- **ASan `--no-gpu`**：R=1 default → rc=0（log fbfe19e8…）；`P68_OPT_FAST=1 P68_OPT_TILE=1 P66_PROFILE*=1` R=1 --no-gpu → rc=0（log f5b157bf…；no-gpu 唔行 device 路徑）。
- **CPU host-device parity test**（`tests/test_fast_epi.cpp`，i5-13600K，無 XPU；icpx -O2）：**fast epilogue vs p67 epilogue** 同一 f32 輸入：R=1 → **0 / 14,336 int8 mismatch**（scale 0.14122014 相同）；R=2 → **0 / 28,672**（同 scale）→ **exact**。**GPU 未跑**（依規則：本階段唔再加 GPU run）。
- **WI/SLM 檢查（p68c, `P68_OPT_FAST=1`）**：MLP prologue 64×256 WI=**16,384** ≤ 98,304（SLM 64×2,048=**131,072 B** = cap）；fast epilogue 64×256 WI=16,384（SLM 64×1,024=65,536 B ≤ 131,072）；KV compact prologue 64×256=16,384 WI、SLM 64×2,048=131,072 B = cap；RoPE 64×56=3,584 WI。**全部 ≤ 98,304 WI、≤ 131,072 B**（cap 邊界同 p68b 一樣：KV/MLP prologue SLM 啱啱等於 131,072 → Phase 69 先確認 runtime cap）。
- **其他 bot-2 項**：`P68_OPT_CACHE` 唔變（無）；`P68_OPT_TILE`（p68b compact）仍 default off；fast 唔改 p67 路徑。
- **Phase 69（更新）**：先確認 runtime SLM cap；然後**一次 gated R=64 run** 試 `P68_OPT_FAST=1`（＋`P68_OPT_TILE=1`、`P66_PROFILE*`）：預期 MLP 1 tile → prologue 1×(64 rows 並行) ~?、fc1 M=64 新 primitive ~17 ms、fast epilogue 1 launch 64×256 WI（SLM 1 KB/row）、fc2 M=64 ~17 ms → **ASSH**：MLP ~（prologue ~2–5？＋ge 34＋epi ~10–30）= **~50–70 ms**（要實測，唔係 100–150 的 bot-2 估計）；KV 同 p68b（compact prologue 1 tile）→ **(ASSH) ~10–35 ms**（RoPE 3,584 WI 1 launch 係未知數）。**若 fuse 唔到 ≤25 ms：下一步 kernel 內 lane0 並行化**（p68 §5.2；ConvRot butterfly 256 WI 並行、rowmax WG reduce）＋ RoPE kernel（double→float、4×128 並行）＋ warm-up/M key。**fused A/B vs dense/omni、R=8192、attention、p50c/d/e、av-vd、B18/B19、phase51 照舊**。
- **狀態（7:5x UTC 07:40Z 之後）**：B70 開機、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43–44 °C）、owner healthy 3、resets 0 / Oops 0 / OOM 0 / zombies 0；`/tmp/xuan-xpu-p68c`、`/tmp/xuan-bot2-p68`（bot-2 tarball 解壓 + `fixed/`）保留；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b`、p67/p66 未改；**本階段（reconcile）冇再跑 GPU**（仍然只有 07:10:05Z 那一次 gated run）。

### 10.4 本階段 reconcile 交付（新）

- worktree：`samples/p68_minharness/tree_c/*`（p68c：dit_perf_opt.cpp c84c73df…、dit_perf_opt.hpp 3677dad6…、harness ee648d32…、xpu_i8_gemm 6bbea47f…）、`samples/p68_minharness/scripts_c/p68c_*.sh`、`samples/p68_minharness/logs_b/preflight_nogpu_R1_p68c*.log`（fbfe19e8…、f5b157bf…）、`samples/p68_minharness/tests/test_fast_epi.cpp`（423cd014…）；`xpu/phase68/patches/p68_dit_perf_opt_fast_epilogue.patch`、`p68_dit_perf_opt_hpp_fast_epilogue.patch`、`p68c_{build_minharness,preflight,run_minharness}_script.patch`；`xpu/phase68/patches/README.md` 更新（§C）。B70：`/tmp/xuan-xpu-p68c`（bin/scripts/tree）、`/tmp/xuan-bot2-p68/{xpu-dit-perf-opt,fixed}`、`/tmp/p68t/{test_fast_epi,test_fast_epi.cpp}` 保留。**bot-2 / NIMNIM 原檔未改**（唯讀解壓到 `/tmp/bot2_p68`）；**未 commit**。
