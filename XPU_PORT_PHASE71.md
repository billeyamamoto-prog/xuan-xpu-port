# XPU 第七十一階段：Phase 71 reconcile bot-2 Phase 70 lane0 WG-parallelization + GEMM warm-up 到 p70 tree；單次 gated native R=64 run（**GATE PASS、parity 逐位同 p70、但 timing 混合：MLP prologue −96%，KV RoPE/epilogue 反而慢咗**）

日期：2026-12-25（CST 17:19–18:05；UTC 09:19–10:05）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p71`（由 `/tmp/xuan-xpu-p70` `cp -a` 派生 + reconcile；**保留**）；`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1、g++ 13.3.0、uptime 4:20→5:02（同 12:54 +08 開機）。**pre-run baseline（09:45:37Z 手動）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU util 0% / mem 228 MiB / power 58 W / temp 43 °C / host avail 29,016 MiB / leftover procs=0；run gate baseline（09:45:48Z）resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,085 MiB、GPU mem 228、power 58、temp 43。**

> **本階段結論（一句）**：把 bot-2 Phase 70 交付（lane0 WG-parallel：ConvRot butterfly 4 kernel／rowmax WG tree reduce 4 kernel／RoPE WG/(row,head)+lane parallel 32-WI WG 256 B SLM／GEMM warm-up toggle）**reconcile 到 p70 tree**（`P71_OPT_PAR` / `P68_OPT_WARMUP` **default OFF**；修咗 bot-2 原版 4 個問題：getenv 唔可以喺 kernel、RoPE SLM range total×per-wg 會爆 cap、butterfly `i<len` 只用 1 lane、RoPE WG=256 會令 KV rt 32→6；改 32-WI WG；warm-up 用 `dst_dt` 正確 + fc1 f32/fc2 bf16），build 0 err/0 warn、ASan `--no-gpu` preflight/rehearse/reject 全 rc=0、**CPU (aspect::cpu) parity：prologue compact / epilogue fast / compact epilogue / p67 prologue 全部 0 int8 mismatch（逐 bit），RoPE q/v exact＋k 1–2 個 f16 ulp（float tree-sum 差）**；**單次** gated native R=64 run（新 tag `minharness_mlp_R64_p71_lane0`，`P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072` + `P66_PROFILE*`）：**rc=0、wall 1.261 s、GATE PASS、gate failures=0**，parity **逐位同 p67/p68/p69/p70**（KV q/k/v 2.908220e-03 / 2.862497e-03 / 1.724066e-03、MLP delta 1.149935e-04）。**timing：fused_kv 321.422 ms（p70 237.791；+35%）、fused_mlp 302.941 ms（p70 281.972；+7%）——整體慢咗。** 拆開：**MLP prologue 18.985 → 0.678 ms（−96%，28× 快）**（証實 WG-parallel butterfly+rowmax 係 kernel 有效）；**MLP fast epilogue 217.537 → 254.638 ms（+17%，慢咗）**；**KV RoPE 115.037 → 185.892 ms（+62%，慢咗）**；**KV prologue 102.356 → 111.454 ms**；**GEMM warm-up 有效**（timed gemm 44.538 → 0.559 ms、0.524 ms，全部 cache_hit=1；JIT 成本 44.5/20 ms 移到 wrapper `other`（46.251/23.330 ms）→ 因為 harness 只量一次 wrapper call，**wall 冇淨賺**，只有 repeated-call/多層先賺）。resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak **1,136 MiB**、host avail min **28,661 MiB**、power peak **89 W**、temp 44 °C、xmx_calls=2/2 rc=0；**無事故、無 retry、無第二 run/shape**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 225）** | 由 `/tmp/xuan-xpu-p70` `cp -a` → `/tmp/xuan-xpu-p71`（不改 p70/p69 validated tree、bot-2/NIMNIM 原檔、不 commit）；讀 Phase 70 report/patches、bot-2 `xpu-dit-perf-opt.tar.gz`（src 4e4a3e73…、hpp 39afb6ce…、tar a059227a…）與 `PHASE70-NOTES.md`；確認 bot-2 版本係 **pre-p66/pre-p70 lineage**（`launch_qk_rmsnorm_rope_gather_tile` 少 q_out 參數、用 `local_accessor&` 而唔係 pointer、`sycl::reduce(sg, acc, plus<>)` 唔存在、無 p68c fast epilogue、無 `xpu_i8_gemm_f32` 12-arg、無 P68_OPT_* — 唔可以盲目覆蓋）→ **逐塊 reconcile/port 到 p70 tree**（保留 p70 已驗證 p69 SLM cap、p68c fast epilogue、compact prologue 行為）；build/ASan `--no-gpu` preflight/rehearse/reject；CPU parity；**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p71_lane0`、INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor/gate）；寫 `XPU_PORT_PHASE71.md`、`xpu/phase71/patches/`、`samples/p71_minharness/`；不 commit。 |
| **reconcile 設計（gate 不變）** | p71 src **fe32db169cfb27d5542a76a73d1e52f1**（p70 b1e3ed94… → p71）。**新 env toggle（default OFF）= p70 行為逐 bit 不變**：`P71_OPT_PAR=1` 開 WG-parallel（ConvRot butterfly 4 kernel：p67 prologue／p67 epilogue impl（bf16+f32 TIn）／p68b compact epilogue／p68c fast epilogue impl（bf16+f32 TIn）／compact prologue 兩個 butterfly；rowmax WG tree reduce 同樣 4 kernel；RoPE kernel WG-parallel branch）；`P68_OPT_WARMUP=1` 開 GEMM primitive warm-up（KV qkv；MLP fc1+fc2；喺 timed tile loop **之前**、唔喺 loop 內）。**唔改**：p70 gate/ref/gate 字樣、`xpu_i8_gemm.cpp`（6bbea47f…）、harness（ee648d32…）、hpp（3677dad6…，無新宣告；helpers 全部喺 .cpp `namespace detail_kernels` 內 `static inline`）。**未改** p68_opt_* 邏輯（`opt_tile = p68_opt_tile() || opt_fast` 仍原樣）；warm-up only 喺 `cfg.use_xmx_gemm && p68_warmup_enabled()` 先 call（scalar fallback 唔 call）；`ensure_gemm_warmed` 用 `xpu_i8_gemm_f32(…, 0, nullptr, d_out, …)`（12-arg 簽名）／`xpu_i8_gemm_bf16(…, 0, nullptr, nullptr, d_out, …)`，`dst_dt=0` f32（fc1_f32）／`2` bf16（qkv、fc2、fc1 bf16 路）；每次 warm 只做一次 per (M,K,N,dst_dt)（`std::set<uint64_t> g_warmed_gemm_keys`，key `(M<<40)|(K<<20)|(N&0xfffff)|(dst_dt<<56)`）；warm-up dummy buffers 全部 `sycl::free`（error path 亦 free）；`stream.wait()` 喺 `xpu_i8_gemm` 內部（xpu_i8_gemm.cpp:181）→ free 安全；warm-up 唔喺 timed loop 內。 |
| **reconcile 修補（bot-2 原版問題，全部修喺 p71）** | (1) **getenv in kernel compile fail**：bot-2 直接 `p71_opt_par()`／`p68_warmup_enabled()` 係函數內讀 `std::getenv`（DPC++ device compiler: `SYCL kernel cannot call an undefined function`／`cannot use a non-const static`）→ 改為 **host 端讀一次**（`const bool p71_par_arg = p71_opt_par();` 喺 `q.submit` 之前）再由 `[=]` capture 入 kernel（`p71_par = p71_par_arg`）；(2) **RoPE SLM range 爆 cap**：bot-2 `local_accessor<float,1> slm(range<1>(total * slm_per_wg))`（total=R*H）→ 每 WG SLM (R*H)*(2*wg)；以 wg=32 計 R=32 → 1,792×64×4 = 458,752 B ≫ 131,072 cap；改成 **per-WG** `range<1>(2*wg_size)` = 256 B（`reduce_q[slm+0..32)`、`reduce_k[slm+32..64)`），冇 wid 偏移；總 SLM = 256 B/WG ≪ cap；(3) **ConvRot butterfly 原版 `for (i = lid; i < len; …)` 只有 lane < len 有事做（len=1 只得 1 lane）** → 改為 flattened pair index：`npairs = (gn/(2*len))*len; for p = lid; p < npairs; p += wg_size { b=(p/len)*(2*len); j=p-(b/(2*len))*len; i0=b+j; a=gbuf[i0]; bb=gbuf[i0+len]; gbuf[i0]=a+bb; gbuf[i0+len]=a-bb; }` + `group_barrier` 每 stage（與 serial 逐 pair 同次序 → bit-identical）；(4) **RoPE WG=256 會令 KV rt 32→6**（WI/row = H*256 = 14,336 → rt_rope = 98,304/14,336 = 6 → KV 11 tiles 而非 2）→ 改 **wg_size=32**（一個 B70 sub-group；D=128 → 4 dims/lane；WI/row = H*32 = 1,792 → rt_rope = 54 → 仍 prologue-bound 32，**KV rt=32 不變**）；(5) **p71_rope_wi_per_row 對稱修正**（`p71_opt_par() ? H*32 : H`），`rope_tile = cap / p71_rope_wi_per_row`；(6) **`dst_dt` 正確**：bot-2 冇 `fc1_f32`（冇 xpu_i8_gemm_f32）→ p71 fc1 係 f32 out（dst_dt=0）／fc2/qkv bf16（dst_dt=2）；(7) `g_warmed_gemm_keys` 唔 thread-safe（單 process/queue/handle 下 OK；多 thread 要 mutex — 記錄）。 |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1.1；`p71_build_minharness.sh`，flags 同 p70）** | preflight rc=0、native rc=0、**0 errors / 0 warnings**（兩個 build log 0 行）；native **9804765a14634f52b0a201939f636159**、preflight **3a8516724108aa425ab89cd917b19cfa**；src **fe32db169cfb27d5542a76a73d1e52f1**、hpp **3677dad657e1721e0115bb63016473aa**（未改）、harness **ee648d32a7dae9cd036d9b1ec30d69b0**（未改）、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=**688**；`nm` → `T xpu_i8_gemm_bf16`（0x427ef0）、`T xpu_i8_gemm_f32`（0x428a90）、`xpu_i8_gemm_f32` ref=1；`ldd \| grep -ci dnnl`=1。**build 迭代**（最多幾輪）：第 1 次 fail = SYCL device compiler 拒絕 kernel 內 getenv（3 errors）；修為 host-capture 後 **0 err/0 warn**。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device；最終 binary）** | (a) `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p71.log` → **rc=0、wall 1.514 s**；ref_kv 156.2／ref_mlp 307.6 ms；gate failures=0；無 ASan 報告；log `383fe78f…`。(b) 同 binary + `P71_OPT_PAR=1 P68_OPT_WARMUP=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（--no-gpu）：**rc=0、wall 1.514 s**；log `96dcfb97…`。(c) rehearse `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall 30.7 s**；`REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`（p64 靜態 plan，唔知 opt env）、bounds ok=1；log `e2d58be4…`。(d) reject `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0、rc=0**；log `632ee3c4…`。 |
| **CPU host-device parity（i5-13600K，`aspect::cpu`，無 XPU queue；icpx -fsycl -O2）** | `tests/test_p71_par.cpp`（+`test_p71_par2.cpp`）：**p70 lane0 serial vs `P71_OPT_PAR=1`**：PROLOGUE-COMPACT R=2/4/8 → **0 / 10,752、0 / 21,504、0 / 43,008 int8 mismatch（maxdiff=0，scale 相同）**；EPILOGUE-FAST-f32in R=2/4/8 → **0 / 28,672、0 / 57,344、0 / 114,688**；EPILOGUE-COMPACT-bf16in R=1/2 → **0 / 14,336、0 / 28,672**；PROLOGUE-P67 R=1/2 → **0 / 5,376、0 / 10,752**；**ROPE**：R=2 → q 0 mismatch／k 2 個 maxdiff 1.59e-3／v 0；R=4 → 全 0；R=8 → q 1 個 maxdiff 3.91e-3（1 f16 ulp，float tree-sum vs serial double sum 差）／k、v 0 → **≤2 個 f16 ulp，遠低於 3e-3 gate**。log `p71_cpu_parity.log`（bfd76e62…）。R=3/6 RoPE 喺 CPU OpenCL backend 出 UR_RESULT_ERROR_OUT_OF_RESOURCES（CPU device SLM 限制，同 p68 的 p67-epilogue 一樣；非 kernel 問題；GPU 未試）。 |
| **B70 baseline（run 前）** | 09:45:37Z 手動：resets=0 oops=0 oom=0 zombies=0 healthy=3、GPU util 0% / mem 228 MiB / power 58 W / temp 43 °C、host avail 29,016 MiB、uptime 4:51、leftover p71 procs=0；**run gate baseline（09:45:48Z）**：resets=0 oops=0 oom=0 zombies=0 healthy=3 avail **29,085 MiB**、GPU mem 228（min 228 max 228）、power 58、temp 43、nodata=1、leftover p71 procs=0。**baseline clean → 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p71_lane0`** | `cd /tmp/xuan-xpu-p71 && bash ./p71_run_minharness.sh minharness_mlp_R64_p71_lane0 300 64 0 128 128 0`（script 預設 `P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；argv `--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows`）。09:45:48Z–09:45:51Z。**rc=0、wall 1.261449423 s、GATE: PASS、gate failures=0**。 |
| **run 結果（harness.log，md5 820a52e8…）** | `fused_kv ok=1 err='' launches=6 wall_ms=321.422`、`fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'`、`fused_kv profile_ms prologue=111.454 gemm=0.524 rope=185.892`；`fused_mlp ok=1 err='' launches=4 wall_ms=302.941`、`fused_mlp xmx=1 xmx_calls=2 xmx_rc=0 epilogue_launches=1 gemm_impl='jit:gemm:any'`、`fused_mlp profile_ms prologue=0.678 gemm=0.559 epilogue=254.638`。ref_kv 23.333 ms、ref_mlp 46.279 ms、H2D 36.5 ms、memsets 0.5 ms、D2H qkv 0.5 ms、D2H delta 0.1 ms。**tile plan：**KV `rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=57344 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`。**GEMM call：**KV tile0 M=32 0.265 ms cache_hit=1 cache_miss=1、tile1 0.259 ms hit；MLP fc1 M=64 0.311 ms hit（cache_miss=2 = warm-up 嗰兩個）、fc2 M=64 0.248 ms hit。**[P68PROF]：**`kv wrapper_ms=321.412 stages_ms=297.870 prologue=111.454 gemm=0.524 rope=185.892 alloc_free=0.209 final_wait=0.003 other=23.330`；`mlp wrapper_ms=302.933 stages_ms=255.875 prologue=0.678 gemm=0.559 epilogue=254.638 alloc_free=0.806 final_wait=0.001 other=46.251`（`other` 包含 warm-up 的 JIT 成本：KV 23.33 / MLP 46.25 ms）。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **PASS** **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / n=7168；**KV v PASS 1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / n=7168；**MLP delta PASS 1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / n=5376。**逐位同 p67/p68/p69/p70 validated**。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64。 |
| **monitor（0.5 s xpu-smi + host mem；mon.log e638ff1a…；6 samples）** | 0% / 228 MiB / 58 W / 43 °C → 0% / **668 MiB**（H2D）/ 58 W / 43 °C → 0% / **1,136 MiB**（peak）/ **89 W** / 44 °C → 0% / 228 MiB / 61 W / 43 °C。**VRAM peak 1,136 MiB** ≪ 28 GiB（warm-up dummy buffers：KV qkv 115 MB、MLP fc1 154 MB + fc2 77 MB + out 3.7 MB → 比 p70 +281 MiB）；power peak **89 W**；temp peak 44 °C；host MemAvailable **min 28,661 MiB**（host_mem.log 4084a3de…；6 samples；baseline 29,085、收尾 28,992）→ headroom 充足。 |
| **health（跑後 gate.log after 09:45:51Z；手動 09:57:03Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p71 procs=0（`ps` 確認冇）；GPU util 0%、mem **228 MiB**（收尾即回 idle）、power 57–58 W、temp 43 °C、uptime 5:02（同開機，無 reboot/poweroff）、xpu-smi ps No data；`/tmp/xuan-xpu-p70`（src b1e3ed94…、native 8d629b1d…、hpp 3677dad6…、harness ee648d32…）、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67` 未變；`/tmp/xuan-xpu-p71` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 72）** | **要 clean 量度＋解釋混合結果**：單次 run 內「cold/first-launch」同「warm」混埋（同一 kernel compact prologue：KV 2 tiles 111.454 ms vs MLP 1 tile 0.678 ms — 同一 kernel 同 rows 數量詞差 160×，最可能係 **首次 launch（module load / 首次 touch）** 污染）。Phase 72：用 `--mlp-blocks 1`（同一 process 第二 call）或加 wrapper 第二次 call 量 warm 值，分開 cold/warm；**RoPE WG=32 並行反而慢（115→186 ms）→ revert 或改設計**（sub-group shuffle reduce、float 唔用 double sqrt、每 lane 只 1 次 double sqrt（broadcast）、或回 serial）；**fast epilogue 並行 217.5→254.6 ms → 要 clean 量度確認係唔係 cold/cache 效應**；**KV prologue 111 ms 唔知係唔係個 kernel 定 cold**（p70 102 ms 同係）；KV/prologue 的 atomic fetch_max 256-lane 爭用未改；warm-up 若想 wall 真賺要喺 harness timer 以外 pre-warm（p57 harness 未改）或 `--mlp-blocks` 多 call；繼續：fused A/B vs dense/omni、R=8192 p10 end-to-end、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。詳見 §8。 |

---

## 1. 背景 / 本階段目標（item 225）

- Phase 70（PASS）：p68c fast epilogue 最小併入 p69 tree（p70 src b1e3ed94／hpp 3677dad6）；gated native R=64 run **GATE PASS**（rc=0、wall 1.133 s、gate failures=0、parity 逐位同 p67/p68/p69）；fused_kv 237.791 ms（prologue 102.356 / gemm 20.186 / rope 115.037）；fused_mlp 281.972 ms（prologue 18.985 / gemm 44.538 / epilogue 217.537）。
- 外鄉人（bot-2）已交 Phase 70版：`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`（tar a059227a…、src 4e4a3e73…、hpp 39afb6ce…）＋ `/home/node/.orca/bots/bot-2/PHASE70-NOTES.md`（8d6ee117…）：ConvRot butterfly WG-parallel（4 kernel）、rowmax WG tree reduce（4 kernel）、RoPE WG/(row,head)+lane parallel（SLM 2048B/WG）、GEMM primitive warm-up toggle default true（unique M/K/N/dst_dt timed loop 前 JIT 一次）；預期 @R64：KV 60–90 ms、MLP 90–130 ms（3–4×）；caveats：RoPE double rate、第一次 cold JIT 仍付、tree reduce last-bit 差異 ≤3e-3 gate。**靜態未編譯、未 B70**；基於 bot-2 module（**pre-p66/p70 lineage** — 同 Phase 68 tarball 一樣）。
- 本階段：reconcile／port 佢到 p70 tree（保留 p70 已驗證的 p69 SLM cap / p68c fast epilogue / compact prologue 行為），build/ASan no-gpu preflight/CPU parity，**一次** gated native R=64 run（新 tag），量 timing/launches/parity/health，寫報告/patch/samples；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；**單 process/queue/handle**；timeout INT 300 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI、SLM ≤ runtime cap（131,072 B）**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器。

---

## 2. tree 準備 / reconcile（p70 + bot-2 Phase 70 改動，全 default OFF）

### 2.1 來源與 md5（B70）

| 檔案 | p70 tree（起點） | bot-2 Phase 70（外鄉人） | p71 tree（本階段） |
|---|---|---|---|
| `src/dit_perf_opt.cpp` | **b1e3ed94…**（p69 8d561804… + p68c fast epilogue） | 4e4a3e73…（pre-p66/p70 lineage；未編譯） | **fe32db16…**（p70 + reconcile） |
| `include/xpu_dit_perf_opt/dit_perf_opt.hpp` | 3677dad6…（p68c） | 39afb6ce…（has `use_gemm_warmup`…） | **3677dad6…**（未改） |
| `src/xpu_p57_fused_small_test.cpp` | ee648d32… | — | **ee648d32…**（未改） |
| `src/xpu_i8_gemm/xpu_i8_gemm.cpp` | 6bbea47f… | — | **6bbea47f…**（未改） |
| native bin | 8d629b1d…（p70） | — | **9804765a…** |
| preflight bin | 5da5f033…（p70） | — | **3a851672…** |

- `/tmp/xuan-xpu-p71` = `cp -a /tmp/xuan-xpu-p70`；`/tmp/xuan-xpu-p71/src/dit_perf_opt.p70.cpp` 留 p70 原件備份（b1e3ed94…）；`/tmp/xuan-xpu-p71/bot2_p70_src_dit_perf_opt.cpp`（4e4a3e73…）＋ `bot2_PHASE70-NOTES.md`（8d6ee117…）唯讀副本供參。
- bot-2 版本係 **pre-p66/p70 lineage**（唔可以盲目覆蓋）：(a) `launch_qk_rmsnorm_rope_gather_tile` 少 `q_out` 參數（pre-p66 簽名）；(b) `wg_sum_reduce(item, local_accessor<T,1>&, T)` 簽名唔同（p70 係 pointer）；(c) `sycl::reduce(sg, acc, sycl::plus<int64_t>())` 唔存在（p70 用 `p66_sg_reduce_i64`）；(d) 冇 p68c fast epilogue／`launch_fused_mlp_epilogue_tile_fast`／`sw_temp`；(e) 冇 `xpu_i8_gemm_f32`（fc1 f32）路；(f) 冇 `P68_OPT_*`／`P69_*_SLM_CAP`／`p66_profile`；(g) 冇 p68b compact 路。→ 全部要逐塊 port。
- **patch**（`xpu/phase71/patches/`）：
  - `p71_dit_perf_opt_lane0_parallel.patch`（p70 b1e3ed94… → p71 fe32db16…；`patch -p1 --dry-run` 對 p70 copy PASS，實際套用後 md5 = fe32db16… 逐 byte 相同）。
  - `p71_build_minharness_script.patch` / `p71_preflight_script.patch` / `p71_run_minharness_script.patch`（p70 scripts → p71：目錄/binary/tag；run script 加 `P71_OPT_PAR=${P71_OPT_PAR:-1}`、`P68_OPT_WARMUP=${P68_OPT_WARMUP:-1}`、env_snapshot 欄、`ph71:` 行；timeout/monitor/gate 不變）。

### 2.2 p70 → p71 改動（reconcile 全部）

**A. 新 env toggle helper（host-only；喺 `namespace xpu_dit_perf_opt { namespace {` 內、`kVscaleDefault` 之後）**

- `static inline bool p71_env_on(const char* name)`（`std::getenv`，`p && p[0] != 0 && p[0] != 48`）
- `static inline bool p71_opt_par()` → `P71_OPT_PAR`
- `static inline bool p68_warmup_enabled()` → `P68_OPT_WARMUP`
- `static std::set<uint64_t> g_warmed_gemm_keys;`、`p68_gemm_key(M,K,N,dst_dt)`、`ensure_gemm_warmed(sycl::queue* q, int64_t M, int64_t K, int64_t N, int dst_dt)`（`#include <set>` 新加；`<atomic>` 加咗但最終無用— 可留）。
- **重要 reconcile 點**：DPC++ device compiler 拒絕 kernel lambda 內 call `std::getenv`（`SYCL kernel cannot call an undefined function without SYCL_EXTERNAL attribute`）同非 const static（`SYCL kernel cannot use a non-const static data variable`）→ 所以 **host 端喺每個 kernel launcher（`q.submit` 之前）讀一次 flag**：`const bool p71_par_arg = p71_opt_par();`，再由 `[=]` capture 入 kernel lambda（kernel 內用 `p71_par = p71_par_arg` 或 `if (p71_par_arg)`）。warm-up 係 wrapper（host）code，直接 `p68_warmup_enabled()`。

**B. WG-parallel ConvRot butterfly（`detail_kernels::p71_butterfly_wg(item, gbuf, gn, lid, wg_size)`）**

- flattened pair index（修正 bot-2 的 `i < len` 只 1 lane bug）：每 stage `npairs = (gn/(2*len))*len`；`for p = lid; p < npairs; p += wg_size { b=(p/len)*(2*len); j=p-(b/(2*len))*len; i0=b+j; a=gbuf[i0]; bb=gbuf[i0+len]; gbuf[i0]=a+bb; gbuf[i0+len]=a-bb; }`；每 stage `group_barrier(wg, memory_scope::work_group)`。與 serial 同次序同 pair → **bit-identical**（CPU parity 0 mismatch）。
- 套用（`p71_par` 分支）：p67 prologue（pass3）、p67 epilogue impl（TIn bf16/f32）、p68b compact epilogue impl、p68c fast epilogue impl（TIn bf16/f32）、compact prologue（兩個 butterfly：max pass 同 quant pass，in place `gbuf[j] *= inv_sqrt_g`）；**唔改 serial 分支**（`else if (lid == 0) {…}` 原樣）。
- 注意：compact prologue 的 per-group max（`atomic_ref<float>::fetch_max(d_rmax[wid], lmax)` 256 lane 爭用）**未改**（bot-2 都冇改）→ 仍係 compact prologue 的成本之一。

**C. WG tree-reduce rowmax（`detail_kernels::p71_rowmax_reduce(item, reduce, partial, lid, wg_size)`）**

- `reduce[lid] = partial; group_barrier; for (stride = wg_size/2; stride>0; stride>>=1) { if (lid<stride) reduce[lid] = max(reduce[lid], reduce[lid+stride]); group_barrier; } return reduce[0];`
- 套用：p67 prologue（pass4；`reduce` 用現有 `reduce[wg_size]`）、p67 epilogue impl（`base` = sw 起點，ConvRot 後已唔再讀 sw；256 剛好 = wg_size）、p68b compact epilogue（`gbuf`；g=256 剛好）、p68c fast epilogue（`gbuf`；g=256 剛好）。partial max 每 lane 掃自己 chunk（`c = lid; c < K/ffn; c += wg_size`）。`max()` 精確 → 與 serial 掃描 bit-identical。

**D. RoPE kernel WG-parallel branch（`launch_qk_rmsnorm_rope_gather_tile` 內 `if (p71_opt_par())`）**

- 一個 WG per (row, head)，**wg_size = 32**（一個 B70 sub-group；D=128 → 4 dims/lane）；`nd_range<1>(total*32, 32)`，total = R*H。
- SLM **per WG**：`local_accessor<float,1> slm(range<1>(2*wg_size), h)` → `reduce_q[0..32)`、`reduce_k[0..32)` = **256 B/WG**（唔係 bot-2 的 `total*slm_per_wg` range — 嗰個會令每 WG 65,536×N B 爆 cap）。
- qsq/ksq：每 lane 用 `double` 累加自己 4 個 dims，`reduce_q[lid] = (float)qsq; reduce_k[lid] = (float)ksq;` → WG tree **float** sum reduce（5 stages＋barrier）→ `qsum/ksum` double → `q_inv/k_inv = (float)(1.0/sqrt(double/D + kRmsEps))`（**每 lane 各自做 double sqrt** — 呢點係後述慢咗嘅嫌疑）。
- 之後 `for d = lid; d < D; d += 32`：rmsnorm× qn/kn → half_rot 的 rope（用 `cosf[r*half_rot+d]`）→ `d >= kRotDim` 不變 → `v_out = vrow[d]*vscale`（與 serial 相同 index）。
- **WI cap**：wrapper `p71_rope_wi_per_row = p71_opt_par() ? H*32 (=1,792) : H (=56)`；`rt_rope = row_tile_for(R, 1792, 0, cap, slm_cap)` = 54；`rope_tile = cap / p71_rope_wi_per_row` = 54 → 每個 tile rows=32 → 1 launch → WI = 32×56×32 = **57,344 ≤ 98,304** ✓（唔係 bot-2 的 256-WG → WI/row 14,336 → rt_rope 6 → KV 11 tiles）。
- 默認 OFF → 完全走 p70 serial `range<1>(total)` 路（WI/row = H = 56，rope_tile = 98,304/56 = 1755）。

**E. GEMM warm-up（`P68_OPT_WARMUP=1`；default OFF）**

- `ensure_gemm_warmed(q, M, K, N, dst_dt)`：key `p68_gemm_key`；already warmed → return；malloc dummy `d_a[M*K] i8`、`d_w[N*K] i8`、`d_as[M] f32`、`d_ws[N] f32`；`q->memset(0).wait()`；dst_dt==0 → `xpu_i8_gemm_f32(d_a, d_w, d_as, d_ws, 0, nullptr, d_out, M, K, N, q, &impl)`（**12-arg p70 簽名**；d_out f32 [M,N]），否則 → `xpu_i8_gemm_bf16(d_a, d_w, d_as, d_ws, 0, nullptr, nullptr, d_out, M, K, N, q, &impl)`（d_out `__hip_bfloat16` [M,N]）；全部 `sycl::free`；`g_warmed_gemm_keys.insert(key)`。`xpu_i8_gemm*` 內部 `stream.wait()`（xpu_i8_gemm.cpp:181）→ free 安全。`if (!q) return;`（--no-gpu 唔 call）。
- 呼叫點：KV wrapper（tile loop **之前**、alloc 之後）：`if (cfg.use_xmx_gemm && p68_warmup_enabled()) { first_rows = (rt <= R) ? rt : R; ensure_gemm_warmed(&q, first_rows, hidden, qkv_combined, 2); }`；MLP wrapper（tile loop 之前）：`ensure_gemm_warmed(&q, first_rows, hidden, fc1_combined, fc1_f32 ? 0 : 2); ensure_gemm_warmed(&q, first_rows, ffn, hidden, 2);`。**唔會**入 timed tile loop；`cfg.use_xmx_gemm==false`（scalar）唔 call。
- `p68_gemm_key` 用 `dst_dt`（0=f32、2=bf16）；`g_warmed_gemm_keys` 係 process-global `std::set`（單 process/queue/handle；多 thread 要 mutex — 記錄，P71 未加）。
- 成本計入 wrapper `other`（見 §4.4）：KV 23.33 ms（qkv M=32 K=5376 N=21504 JIT）、MLP 46.25 ms（fc1 M=64 K=5376 N=28672 f32 + fc2 M=64 K=14336 N=5376 bf16 JIT）。
- plan print 加 `opt_par=%d warmup=%d` 兩個欄（KV 與 MLP）。

**F. 未改**：kernel 算術（serial 分支）、gate/ref、`xpu_i8_gemm.cpp`、harness、hpp、p68_opt_* 邏輯、P69 SLM cap 查詢/預算、p68c fast epilogue 的 `sw_temp` 行為。

### 2.3 安全 R_t / WI / SLM（靜態，`P68_OPT_FAST=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1`；R=64）

| kernel | 每 WG SLM | 每 row WI | 本階段 rt | launch SLM | launch WI | tiles @ R=64 | 備註 |
|---|---:|---:|---:|---:|---:|---:|---|
| KV prologue（compact，parallel butterfly） | 2,048 B | 256 | **32** | 65,536 B | 8,192 | 2 | `P69_KV_SLM_CAP=65536`；rt 同 p70 |
| KV qkv GEMM | — | — | 32 | — | — | 2 calls | oneDNN/XMX；**warm-up 先 1 call**（qkv M=32 → dst_dt=2） |
| KV RoPE/gather（parallel branch，wg=32） | **256 B/WG** | **56×32 = 1,792** | 32（rt_rope=54） | 256 B/WG（launch 總 request 1,792×256 B = 448 KiB，per-WG 256 B） | **57,344** | 2 launches（1/tile） | WI cap 98,304 ✓；rope_tile=54 ≥ rows=32 |
| MLP prologue（compact，parallel butterfly） | 2,048 B | 256 | **64** | **131,072 B = cap 剛好** | 16,384 | **1** | slm_cap_used=131,072（同 p70） |
| MLP fast epilogue（parallel butterfly+rowmax） | 1,024 B | 256 | 64 | 65,536 B | 16,384 | **1** | sw_temp global f32 3.67 MB |
| MLP fc1/fc2 GEMM | — | — | 64 | — | — | 2 calls | **warm-up 先 2 calls**（fc1 M=64 dst_dt=0 f32；fc2 M=64 dst_dt=2） |

- **全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B**（實際 runtime cap；MLP prologue 頂 cap 剛好，同 p70 成功）。KV RoPE 由 p70 1,792 WI/launch → 57,344 WI/launch（32×）仍 ≤ cap。
- warm-up dummy buffers（VRAM add）：KV qkv：M*K i8 (32×5376=172 KB) + N*K i8 (21504×5376=115.6 MB) + d_out bf16 (32×21504×2=1.4 MB) ≈ **117 MB**；MLP fc1：154 MB + d_out f32 64×28672×4=7.3 MB；fc2：77 MB + d_out bf16 64×5376×2=0.7 MB → 並行/逐個 alloc+free；實測 VRAM peak **1,136 MiB**（p70 855 MiB；+281 MiB，≪28 GiB）。
- **fail-closed**：唔變（`slm_prologue_per_wg > slm_cap`、`rt==0`、alloc fail 全部 error）。warm-up alloc fail → 靜靜 return（唔會誤 `ok`；warm-up 係 best-effort，唔影響 wrapper 的 fail-closed；記錄）。
- **p71 default OFF 行為**：`P71_OPT_PAR` unset、`P68_OPT_WARMUP` unset → `p71_opt_par()==false`、`p68_warmup_enabled()==false` → 所有 kernel 走 p70 serial 分支、wrapper 唔 call warm-up、plan print 加 `opt_par=0 warmup=0`；GEMM call 序列同 p70（`cache_miss` 計數同 p70）。**p70 tree 未改**（md5 同記錄）。

---

## 3. build / ASan 預檢 / CPU parity

### 3.1 build（icpx 2026.2.1 + dnnl 2026.1.1；`p71_build_minharness.sh`，B70 `/tmp/xuan-xpu-p71`）

- preflight build rc=0、native build rc=0、**0 errors / 0 warnings**（兩個 build log 0 行）。
- md5：preflight **3a8516724108aa425ab89cd917b19cfa**、native **9804765a14634f52b0a201939f636159**；src `dit_perf_opt.cpp` **fe32db169cfb27d5542a76a73d1e52f1**、`dit_perf_opt.hpp` **3677dad657e1721e0115bb63016473aa**、harness ee648d32…、`xpu_i8_gemm.cpp` 6bbea47f…。
- `nm`: preflight `__asan`=**688**、native `__asan`=0、native DeviceSanitizer strings=0；`T xpu_i8_gemm_bf16` 0x427ef0、`T xpu_i8_gemm_f32` 0x428a90；`ldd | grep -ci dnnl`=1。
- **build 迭代（reconcile 修 compile 問題，最多 4 輪）**：round1 = 3 errors：`xpu_i8_gemm_f32` 13 args（要 12）＋ `SYCL kernel cannot call an undefined function`（getenv in kernel）＋ `SYCL kernel cannot use a non-const static data variable`；round2-4 = 逐步改為 host 端讀 flag + capture by value（`p71_par_arg`）→ **0 err/0 warn**。記錄：**bot-2 原版根本冇編譯過**（佢 PHASE70-NOTES 寫「✅ Done (not compiled)」）。

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device；最終 binary）

| 測試 | 命令 | rc | wall | 結果 / log |
|---|---|---:|---:|---|
| default R=1 | `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p71.log bash ./p71_preflight.sh` | **0** | 1.514 s | ref_kv 156.2 / ref_mlp 307.6 ms；gate failures=0；無 ASan 報告；`samples/p71_minharness/logs/preflight_nogpu_R1_p71.log`（383fe78f…） |
| par+warmup env R=1 | 同上 + `P71_OPT_PAR=1 P68_OPT_WARMUP=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1` | **0** | 1.514 s | gate failures=0；log `preflight_nogpu_R1_p71_par.log`（96dcfb97…） |
| rehearse R=64 | `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` | **0** | 30.7 s | `REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`（p64 靜態 plan，唔知 opt env）；bounds ok=1；log `preflight_rehearse_R64_p71.log`（e2d58be4…） |
| reject-test | `--no-gpu --reject-test --R 1 --S 8` | **0** | — | **7/7 PASS、failures=0**；log `preflight_reject_p71.log`（632ee3c4…） |

- 註：rehearse 係 p64 靜態 plan（唔知 `P68_OPT_TILE`/`P68_OPT_FAST`/`P71_OPT_PAR`/`P68_OPT_WARMUP`/`P69_*_SLM_CAP`），故仍印 kv tile=5 / mlp tile=1；實際 wrapper（GPU run）行 fast plan（§4 tile plan 行）。--no-gpu 唔行 device path（冇 queue），因此 warm-up 唔會 call（`ensure_gemm_warmed` 唔會喺 no-gpu 被 call，因 wrapper 唔跑）。

### 3.3 CPU host-device parity（i5-13600K，`aspect::cpu`，無 XPU queue；icpx -fsycl -O2）

- `tests/test_p71_par.cpp`（md5 見 worktree）、`tests/test_p71_par2.cpp`：**p70 lane0 serial vs `P71_OPT_PAR=1` 同一輸入**（p70 路 = `unsetenv("P71_OPT_PAR")`，p71 路 = `setenv("P71_OPT_PAR","1")`）：
  - **PROLOGUE-COMPACT**：R=2 → 0 / 10,752 int8 mismatch（maxdiff=0，scale 相同）；R=4 → 0 / 21,504；R=8 → 0 / 43,008 → **exact**。
  - **EPILOGUE-FAST-f32in**：R=2 → 0 / 28,672；R=4 → 0 / 57,344；R=8 → 0 / 114,688 → **exact**。
  - **EPILOGUE-COMPACT-bf16in**：R=1 → 0 / 14,336；R=2 → 0 / 28,672；**PROLOGUE-P67**：R=1 → 0 / 5,376；R=2 → 0 / 10,752 → **exact**。
  - **ROPE**（q/k/v f16 輸出）：R=2 → q 0 mismatch、k 2 個 maxdiff 1.58691406e-3、v 0；R=4 → 全 0；R=8 → q 1 個 maxdiff 3.90625e-3（1 f16 ulp）、k/v 0 → **≤2 個 f16 ulp**（float tree-sum 的 last-bit 差；遠低於 gate）。R=3/6 的 RoPE 喺 CPU OpenCL backend 會 `UR_RESULT_ERROR_OUT_OF_RESOURCES`（CPU device 的 WG SLM 限制；同 p68 的 p67-epilogue R=3 一樣；非 kernel 問題；GPU 未試）。log `p71_cpu_parity.log`（bfd76e62…）。
- 意義：**parallel butterfly / rowmax / compact-epilogue / p67-prologue 全部與 p70 逐 bit 相同**（算術冇變，只係並行結構／把 lane0 工作攤去所有 lane）；RoPE parallel 的差異只係 tree float sum 的 last-bit（≤2 個 f16 ulp）。

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p71_lane0`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p71
bash ./p71_run_minharness.sh minharness_mlp_R64_p71_lane0 300 64 0 128 128 0
```
- script 預設 env：`P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`。
- argv（script 傳給 native）：`--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows`；timeout `INT 300 + 45 s grace`；單 process / 單 queue / 單 handle；monitor 0.5 s xpu-smi + host mem；gate baseline/after；leftover p71 procs；無 retry。
- 時間：gate baseline **09:45:48Z**；run **09:45:48Z–09:45:51Z**；gate after 09:45:51Z；手動 health 09:57:03Z。
- env_snapshot（md5 30db7382…）：`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`；bin md5 9804765a…；src fe32db16…；hpp 3677dad6…。

### 4.2 結果（`runs/minharness_mlp_R64_p71_lane0/harness.log`，md5 820a52e8…；原文重點）

```
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
[STAGE] ref_kv host END 23.3 ms
ref_kv(h_dlw) ok=1 err='' host_ms=23.333
[STAGE] ref_mlp host END 46.3 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=46.279
[STAGE] H2D copies END 36.5 ms
[STAGE] device memsets END 0.5 ms
[STAGE] fused_kv device END 321.4 ms
fused_kv ok=1 err='' launches=6 wall_ms=321.422
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device END 302.9 ms
fused_mlp ok=1 err='' launches=4 wall_ms=302.941
ALLROWS finite delta=1 rows=64
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=321.4ms mlp=302.9ms ref_kv=23.3ms ref_mlp=46.3ms | finite q=1 k=1 v=1 mlp=1
SUMMARY: gate failures=0
```
- `fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'`；`fused_kv profile_ms prologue=111.454 gemm=0.524 rope=185.892`。
- `fused_mlp xmx=1 xmx_calls=2 xmx_rc=0 epilogue_launches=1 gemm_impl='jit:gemm:any'`；`fused_mlp profile_ms prologue=0.678 gemm=0.559 epilogue=254.638`。
- `[P68PROF] kv wrapper_ms=321.412 stages_ms=297.870 prologue=111.454 gemm=0.524 rope=185.892 alloc_free=0.209 final_wait=0.003 other=23.330`。
- `[P68PROF] mlp wrapper_ms=302.933 stages_ms=255.875 prologue=0.678 gemm=0.559 epilogue=254.638 alloc_free=0.806 final_wait=0.001 other=46.251`。
- GEMM calls：`kv gemm call tile=0 rows=32 M=32 K=5376 N=21504 call_ms=0.265 cache_hit=1 cache_miss=1 rc=0 impl='jit:gemm:any'`；`tile=1 … call_ms=0.259 cache_hit=1 cache_miss=0`；`mlp gemm call tile=0 kind=fc1 M=64 K=5376 N=28672 call_ms=0.311 cache_hit=1 cache_miss=2`；`kind=fc2 M=64 K=14336 N=5376 call_ms=0.248 cache_hit=1 cache_miss=0`。**全部 timed call 係 hit**（warm-up 先 create primitive）→ `cache_miss=1/2` 係 warm-up 嗰 1/2 個。
- tile plan（`P66_PROFILE_MAIN` 行）：KV `rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=57344 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1`；MLP `rt=64 tiles=1 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`。

### 4.3 per-stage 分解表（本次 run 實測 vs p70 實測）

**fused_kv（wrapper_ms=321.412；stage 總和 297.870 = 92.7%；other 23.330 = warm-up）**

| stage | p71 ms | % of wall | p70 ms | p71 vs p70 | 備註 |
|---|---:|---:|---:|---:|---|
| prologue（compact + parallel butterfly；2 tiles） | **111.454** | 34.7% | 102.356 | **+9.1 ms（+8.9%）** | 2 tiles × 32 rows；WI 8,192；SLM 65,536 B；**唔見快**（詳 §5.2） |
| qkv GEMM（2 calls；warm-up 後 hit） | **0.524** | 0.16% | 20.186 | −19.662（−97.4%） | tile0 0.265 hit、tile1 0.259 hit；**JIT 20→ moved to other（23.33）** |
| RoPE/gather（parallel branch，wg=32；2 launches） | **185.892** | 57.9% | 115.037 | **+70.855（+61.6%）** | 每個 launch = 32 rows × 56 heads × 32 = 57,344 WI / 256 B/WG SLM；**明顯慢咗（詳 §5.3）** |
| alloc/free | 0.209 | 0.07% | 0.177 | +0.032 | — |
| final q.wait | 0.003 | 0.00% | 0.003 | 0 | — |
| other | **23.330** | 7.3% | 0.025 | +23.305 | **= warm-up（qkv M=32 K=5376 N=21504 JIT 約 20 ms）+ misc** |

**fused_mlp（wrapper_ms=302.933；stage 總和 255.875 = 84.5%；other 46.251 = warm-up）**

| stage | p71 ms | % of wall | p70 ms | p71 vs p70 | 備註 |
|---|---:|---:|---:|---:|---|
| prologue（compact + parallel butterfly；1 tile × 64 rows） | **0.678** | 0.22% | 18.985 | **−18.307（−96.4%，28× 快）** | WI 16,384；SLM 131,072 = cap 剛好；**証實 WG-parallel 有效** |
| fc1 GEMM（f32 out；warm-up 後 hit） | **0.311** | 0.10% | 16.161 | −15.850（−98.1%） | 1 call hit |
| fc2 GEMM（bf16 out；hit） | **0.248** | 0.08% | 28.377 | −28.129（−99.1%） | 1 call hit |
| gemm 合計 | **0.559** | 0.18% | 44.538 | −43.979（−98.7%） | 2 hits；**JIT 44.5 → moved to other 46.25** |
| epilogue（fast + parallel butterfly+rowmax；1 tile × 64 rows） | **254.638** | 84.1% | 217.537 | **+37.101（+17.1%）** | WI 16,384；SLM 65,536 B；**慢咗（詳 §5.4）** |
| alloc/free（含 d_sw_temp 3.67 MB） | 0.806 | 0.27% | 0.877 | −0.071 | — |
| final q.wait | 0.001 | 0.00% | 0.001 | 0 | — |
| other | **46.251** | 15.3% | 0.026 | +46.225 | **= warm-up（fc1 fc1_f32 M=64 K=5376 N=28672 JIT + fc2 M=64 K=14336 N=5376 JIT 約 44.5 ms）+ malloc/free of warm-up buffers** |

> 註：MLP gemm 分項用 `[P68PROF] mlp gemm call … kind=` 行：fc1 0.311 + fc2 0.248 = 0.559 = wrapper gemm ✓（今次每個 kind 只有 1 call，全部 hit）。

### 4.4 gate / timing / launches 對照（p71 lane0+warmup vs p70 fast vs p69 compact vs p68 profile vs p67）

| 項目 | **p71 lane0+warmup**（`minharness_mlp_R64_p71_lane0`，`P71_OPT_PAR=1 P68_OPT_WARMUP=1`，KV rt=32 / MLP rt=64） | p70 fast（`P68_OPT_FAST=1`，KV rt=32 / MLP rt=64） | p69 compact（KV rt=32 / MLP rt=2） | p68 profile（p67 路徑，KV rt=5 / MLP rt=1） | p67 |
|---|---|---|---|---|---|
| rc | **0** | 0 | 0 | 0 | 0 |
| wall（timeout 計時） | **1.261449423 s** | 1.133234695 s | 1.248865791 s | 1.361455770 s | 1.316340797 s |
| SUMMARY gate failures | **0** | 0 | 0 | 0 | 0 |
| KV q / k / v relL2 | **2.908220e-03 / 2.862497e-03 / 1.724066e-03** | 同（逐位） | 同（逐位） | 同（逐位） | 同（逐位） |
| MLP delta relL2 | **1.149935e-04** | 同（逐位） | 同（逐位） | 同（逐位） | 同（逐位） |
| `fused_kv` | launches=**6** wall_ms=**321.422**；xmx_calls=2 rc=0 rope=2；**prologue=111.454 gemm=0.524 rope=185.892**；other=23.330 | launches=6 wall 237.791；xmx_calls=2 rope=2；prologue=102.356 gemm=20.186 rope=115.037 | launches=6 wall 237.973；xmx_calls=2 rope=2；prologue=101.919 gemm=20.088 rope=115.752 | launches=39 wall 233.059；xmx_calls=13 rope=13；prologue=85.089 gemm=31.267 rope=116.526 | launches=39 wall 232.942 |
| `fused_mlp` | launches=**4** wall_ms=**302.941**；xmx_calls=2 rc=0 epilogue=1；**prologue=0.678 gemm=0.559 epilogue=254.638**；other=46.251 | launches=4 wall 281.972；xmx_calls=2 epilogue=1；prologue=18.985 gemm=44.538 epilogue=217.537 | launches=128 wall 386.637；xmx_calls=64 epilogue=32；prologue=70.055 gemm=46.559 epilogue=269.430 | launches=256 wall 480.017；xmx_calls=128 epilogue=64；prologue=80.207 gemm=60.823 epilogue=338.314 | launches=256 wall 482.482 |
| ref_kv / ref_mlp | 23.333 / 46.279 ms | 23.071 / 45.888 | 23.071 / 45.934 | 23.037 / 45.864 | 23.155 / 46.048 |
| H2D / memsets / D2H qkv / D2H delta | 36.5 / 0.5 / 0.5 / 0.1 ms | 36.8 / 0.7 / 0.5 / 0.1 | 36.6 / 0.7 / 0.5 / 0.1 | 43.4 / 0.5 / 0.5 / 0.1 | 36.6 / 0.5 / 0.4 / 0.2 |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 | 同 | 同 | 同 |
| gate.log | baseline 09:45:48Z → after 09:45:51Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,085→28,992；after GPU mem 228、power 70 avg（min 70 max 73）、temp 44、util 0%；leftover p71 procs=0 | — | — | — | — |
| gate.log md5 | **233da7f5…** | e589e1f3… | — | — | — |
| rc.txt / wall.txt md5 | ccbcc4e4… / 33a591bf… | ccbcc4e4… / 0c2806fb… | ccbcc4e4… / bdab663e… | ccbcc4e4… / 4e97078d… | — |

- **parity 逐位同 p67/p68/p69/p70**（KV q/k/v、MLP delta；maxabs/cos/finite 同值）；**all-rows finite** q=1 k=1 v=1 delta=1 rows=64。→ **`P71_OPT_PAR=1`（WG-parallel butterfly/rowmax/RoPE）+ `P68_OPT_WARMUP=1` 喺 B70 GPU 上數值正確**。
- **timing**：fused_kv **321.422 vs 237.791（+35.2%；+83.6 ms）** — **慢咗**：prologue +9.1、gemm −19.7、rope +70.9、other（warm-up） +23.3 → 淨 +83.6。fused_mlp **302.941 vs 281.972（+7.4%；+21.0 ms）** — **慢咗**：prologue **−18.3（−96.4%）**、gemm −44.0、epilogue **+37.1（+17.1%）**、other（warm-up）+46.2 → 淨 +21.0。
- **warm-up 效果（結構上成功）**：4 個 timed GEMM call 全部 `cache_hit=1`（0.248–0.311 ms），p70 係 2 misses（19.926/16.161/28.377）→ 但因為 JIT 成本（KV ~20、MLP ~44.5 ms）移入 wrapper `other`（KV 23.330、MLP 46.251），而 **harness 只量一次 wrapper call** → wall 幾乎冇淨賺（KV other +23.3 vs gemm −19.7 → 淨 +3.6；MLP other +46.2 vs gemm −44.0 → 淨 +2.2）→ **要 repeated call / 多層（50 層）先賺**（第二次 call 起全部 hit）。
- **WI/SLM 實測**（tile plan 行）：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=57344 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`。**全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap）。冇 out-of-resources、冇 launch fail。**
- **冇 retry、冇第二 run、冇其他 shape**（依規則：只 run 一次；gate PASS 後停止）。

### 4.5 monitor（`runs/minharness_mlp_R64_p71_lane0/mon.log` md5 e638ff1a…；0.5 s 迴圈、6 samples）

| 時間（UTC） | GPU util % | GPU mem MiB | GPU power W | temp °C |
|---|---|---|---|---|
| ~09:45:49 | 0 | 228 | 58 | 43 |
| ~09:45:50 | 0 | 668（H2D） | 58 | 43 |
| ~09:45:50.5 | 0 | **1,136**（peak） | **89** | 44 |
| ~09:45:51 | 0 | 228 | 61 | 43 |

- **VRAM peak 1,136 MiB** ≪ 28 GiB target（warm-up dummy buffers 帶來的 +281 MiB；KV qkv 115.6 MB、MLP fc1 154 MB + fc2 77 MB + out 3.7 MB）；power peak **89 W**；temp peak 44 °C；host MemAvailable **min 28,661 MiB**（host_mem.log 4084a3de…；6 samples；baseline 29,085、收尾 28,992）→ headroom 充足；util 取樣全 0（run 短 1.26 s，只捉到頭尾 idle；p70 見到 38% mid-run）。

### 4.6 health（跑後 gate.log after 09:45:51Z；手動 09:57:03Z）

- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p71 procs=0（`ps -eo pid,stat,cmd | grep minharness` 冇）；GPU util 0%、mem **228 MiB**、power 57–58 W、temp 43 °C、uptime 5:02（同 12:54 開機，無 reboot/poweroff）、xpu-smi ps No data；`/tmp/xuan-xpu-p71` 保留（src fe32db16…、native 9804765a…、preflight 3a851672…、tests/test_p71_par_p71、src/dit_perf_opt.p70.cpp 備份）；`/tmp/xuan-xpu-p70`（src b1e3ed94…、native 8d629b1d…、hpp 3677dad6…、harness ee648d32…）、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67` 未變。
- **無事故、無 retry、無第二 run/shape。**

---

## 5. 分析（實測意味住咩）

### 5.1 數值：正確（GPU + CPU 都係）
- GPU：p71 parity 逐位同 p67/p68/p69/p70（KV q/k/v 2.908220e-03、2.862497e-03、1.724066e-03；MLP delta 1.149935e-04；maxabs/cos/finite 同值）；gate failures=0；ALLROWS finite 全 1；冇 launch fail。
- CPU:：p70 vs p71 的 prologue compact / epilogue fast / compact epilogue / p67 prologue 全部 **0 int8 mismatch（bit-identical）**；RoPE ≤2 個 f16 ulp（float tree sum 差）。
- → **WG-parallel butterfly（flattened pair index）、WG tree-reduce rowmax、wg=32 RoPE parallel、warm-up 全部喺 B70 上數值正確。**

### 5.2 timing 混合：MLP prologue 28× 快（真），但 KV prologue＋RoPE＋epilogue 反而慢（要 clean 量度）
- **MLP prologue 18.985 → 0.678 ms（−96.4%，28×）**：呢個係最乾淨的證據 — **WG-parallel butterfly + rowmax 喺 compact prologue kernel 真係有效**（同一個 kernel，p70 serial 18.985 vs p71 parallel 0.678 ms；CPU parity bit-exact）。
- **但同一 kernel 的 KV prologue 111.454 ms（2 tiles×32 rows）vs MLP prologue 0.678 ms（1 tile×64 rows）——同一 kernel 同一行數、差 160×** — 單憑 kernel 算術解釋唔到。最可能係 **首次 launch 的固定成本（module load / 首次 touch / driver 初始化）** 污染：p68 (prologue 85.089/80.207)、p69 (101.919/70.055)、p70 (102.356/18.985)、p71 (111.454/0.678) 的數字都同「每個新 build 每個 kernel binary 的首次 launch ~70–110 ms」一致（p70 係 KV 首次 launch 付 ~83 ms + serial 19 ms；p71 係 KV 首次 launch 付 ~110 ms + parallel 0.7 ms；MLP 第二次 launch 只係 kernel work）。**呢個假設未能夠喺單次 run 證實**（harness 只量一次 wrapper call，冇 warm/cold 分開）→ Phase 72 要 `--mlp-blocks 1`（同一 process 第二次 call = warm）或 wrapper 二次 call 驗證。
- **KV RoPE 115.037 → 185.892 ms（+61.6%）**：wg=32 的並行版**明顯慢咗**（唔係 cold 咁簡單：2 個 launch 合計）。嫌疑：(a) **每個 lane 自己做 2 次 `double` sqrt**（`1.0/sqrt(double)`，B70 double rate ~1/64）→ (row,head) × 32 lanes = 32× 多 sim emulated double sqrt；(b) WG tree reduce 用 SLM＋5×`group_barrier`（唔係 sub-group shuffle）；(c) WI 1,792 → 57,344（32×）。**建議：return 到 serial RoPE 或者改 sub-group shuffle reduce + 只由 lane0 做 double sqrt 廣播（或全部 float）**。
- **MLP fast epilogue 217.537 → 254.638 ms（+17.1%）**：parallel butterfly+rowmax 竟然慢咗（相反於 prologue 的 28× 快）。嫌疑：epilogue 嘅 `gbuf` SLM 只有 g=256 floats（1,024 B/WG）＋ swr 係 global（sw_temp）；parallel 版每 group 有額外 `group_barrier`（比 serial 版多 1 個 barrier × 56 groups）；而 **rowmax reduce 用`gbuf` 做 scratch 之前—但 gbuf 只有 256 floats，正好 = wg_size**（OK）。也可能係 cold first-launch（epilogue 係新 kernel binary，首次 launch）。**未能夠分開**（同 §5.2 一樣要 warm 量度）。
- **GEMM warm-up**：timed gemm 44.538→0.559（MLP）、20.186→0.524（KV），全部 hit；JIT 成本移到 `other`（46.251 / 23.330）→ 對單次 wrapper call **wall 冇淨賺**（KV other +23.3 vs gemm −19.7；MLP +46.2 vs −44.0）；**repeated call / 多層（50 層）先賺**（第二層起全部 hit ~0.25 ms）。另：warm-up 用的 dummy buffers 增加 VRAM peak 855 → 1,136 MiB。
- **KV prologue 111.454 vs p70 102.356（+8.9%）**：唔見快（如果係 cold first-launch 主導，呢個數字唔係 kernel 的算術時間）；p70 都係 ~102（有 cold）。
- **XI/SLM**：全部 ≤ 98,304 WI、≤ 131,072 B（實際 runtime cap）。KV RoPE WI 1,792 → 57,344（32×）仍 ≤ cap；MLP prologue SLM 131,072 = cap 剛好（同 p70 成功）；RoPE SLM 256 B/WG 修正後安全（bot-2 原版會爆 cap — 見 §2.2 D）。

### 5.3 什麼係「work」什麼係「cold」（未解，需要 Phase 72）
- 現時只有一個 wrapper call per stage，**冇 warm/cold 分開** → 唔可以將 111.454 / 185.892 / 254.638 明確歸因於 kernel 算術 vs 首次 launch。
- Phase 72 建議（最少 GPU 成本）：用 harness `--mlp-blocks 1`（同一 process 第二 call；p64 harness 有此選項 — 要確認）或 wrapper 內做二次 call 量 warm；或者 harness 唔改、wrapper 加 env 開關做「call twice, 量第二 call」；**唔可以** 用第二 shape。

### 5.4 與預期比較（bot-2 預期 @R64：KV 60–90 ms、MLP 90–130 ms，3–4×）
- 實測 p71：KV 321.4 ms（預期 60–90 → 3.6–5.4× 慢過預期；比 p70 237.8 慢 35%）、MLP 302.9 ms（預期 90–130 → 2.3–3.4× 慢過預期；比 p70 282.0 慢 7%）。**冇達到預期的 3–4× 提速**；只有 MLP prologue 一項達到 28×。
- 原因（推測）：(a) 首次 launch/cold 污染（§5.2）；(b) RoPE WG=32 並行設計反而慢（double sqrt per lane、SLM tree reduce）；(c) epilogue 並行慢（未明）；(d) warm-up 成本移入 other，單 call wall 冇淨賺。
- 正面：**MLP prologue 28× 快＋CPU parity bit-exact** → 原來 WG-parallel 係有效（至少喺 prologue kernel），問題係「唔應該」或「未夠」喺 RoPE/epilogue 用同一招。

### 5.5 風險/限制
- (a) 一次 run、冇 warm/cold 分開量；(b) 兩個 toggle default OFF → p70 行為不變（但 p71 tree 未經「全部 OFF」的 GPU run 驗證 — p70 已驗證同碼路；今次 run 開哂兩個 toggle）；(c) warm-up 的 `g_warmed_gemm_keys` 唔 thread-safe（單 process/queue/handle OK）；(d) warm-up alloc fail 係靜靜 return（best-effort；唔會令 wrapper 失敗）— 記錄；(e) warm-up VRAM +281 MiB → peak 1,136 MiB（≪28 GiB）；(f) MLP prologue SLM = 131,072 = cap 剛好（同 p70）；(g) KV RoPE 57,344 WI ≤ 98,304 ✓；(h) wg=32 的 group_barrier 依賴 WG=32==sub-group（B70 sub_group_sizes 16/32，OK）；(i) 本次 run 只係驗到 fast epilogue 的 parallel 路（P68_OPT_FAST=1）；p67 prologue/epilogue、compact epilogue 的 parallel 路只係 CPU parity 驗過（冇 GPU）；(j) **bot-2 原版 4 個問題已修**（getenv in kernel／RoPE SLM range 爆 cap／butterfly `i<len` 只用 1 lane／RoPE wg=256 令 KV rt 6）— 修法同理由記錄喺 patch 註釋。

---

## 6. 剩餘（Phase 72）

1. **clean 量度 warm vs cold**：harness `--mlp-blocks 1` 或 wrapper 二次 call；分開冷啟成本（首次 launch / oneDNN JIT / 首次 touch）同 kernel 算術時間；據此判斷 111.454（KV prologue）／185.892（RoPE）／254.638（epilogue）邊部分係 cold。
2. **RoPE**：WG=32 並行慢咗 → revert（用返 serial）或改設計：sub-group shuffle reduce（唔用 SLM+barrier）、只 lane0 做 double sqrt（或全部 float）、減少 WI（e.g. WG=8 per head → WI/row = 448，rt_rope = 219；或 1 WG per 8 heads）。目標 < 20 ms。
3. **fast epilogue**：parallel 版 217.5→254.6（慢咗）→ clean 量度確認；channel：可能係 group_barrier 次數（56 groups × 8 stages）或 cold；或改 sub-group 版本。目標 < 50 ms。
4. **KV prologue 111 ms**：atomic fetch_max 256-lane 爭用未改（p68b 設計）→ 可改 WG-tree max per group（唔用 atomic）→ 再量。
5. **warm-up**：想 wall 真賺要喺 harness timer 以外 pre-warm（p57 harness 未改；或 wrapper 接受一次 call 後 hit）；`g_warmed_gemm_keys` 加 mutex（多 thread 安全）。
6. **p68b compact + p68c fast 合併比較**（`P68_OPT_TILE=1 P68_OPT_FAST=0` vs `P68_OPT_FAST=1`；`P69_MLP_SLM_CAP=65536` → MLP rt=32／KV R_t=64 未試）。
7. fused A/B vs dense/omni；**R=8192 p10 end-to-end**（p10 未 wire `P10_USE_FUSED_*`）；attention micro-opt（NIMNIM old sidecar）；p50c/d/e；av-vd / video-vae-encode GPU parity；B18/B19（owner 項）；phase51-integration.patch 對真 tree。
8. **狀態**：B70 開機（uptime 5:02；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 57–58 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p71` 保留；`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改；worktree `xpu/phase71/patches/`、`samples/p71_minharness/`、`XPU_PORT_PHASE71.md`；**未 commit**。

---

## 7. 說明 / 評述

1. **本階段最重要成果**：**reconcile bot-2 Phase 70 lane0 WG-parallel + GEMM warm-up 到 p70 tree**（default OFF；修咗 4 個 bot-2 原版問題：getenv in kernel、RoPE SLM range 會爆 cap、butterfly 只用 1 lane、RoPE WG=256 會令 KV rt 32→6），build 0 err/0 warn、ASan `--no-gpu` preflight/rehearse/reject rc=0、**CPU parity：prologue/epilogue/compact-epilogue/p67-prologue 全部 0 int8 mismatch（bit-exact），RoPE ≤2 f16 ulp**；**單次 gated native R=64 run GATE PASS、parity 逐位同 p67/p68/p69/p70、resets/Oops/OOM/zombies 0→0、healthy 3、VRAM 1,136 MiB、host avail min 28,661 MiB、power 89 W、temp 44 °C、無 retry/無第二 run**。
2. **實測 vs p70**：fused_kv **321.422 vs 237.791（+35.2%）**、fused_mlp **302.941 vs 281.972（+7.4%）** — **整體慢咗**。拆開：**MLP prologue 18.985 → 0.678 ms（−96.4%，28× 快）**（證據：WG-parallel butterfly+rowmax 有效）；**MLP fast epilogue 217.537 → 254.638 ms（+17.1%）**、**KV RoPE 115.037 → 185.892 ms（+61.6%）**（慢咗）；**KV prologue 102.356 → 111.454 ms**；**GEMM warm-up 結構成功**（timed call 全 hit 0.25–0.31 ms，JIT 移入 other 46.25／23.33 → 單 call wall 冇淨賺、多層先賺）。
3. **為什麼混合**：最可能係 **首次 launch/cold 成本污染**（同一 compact prologue kernel：KV 2 tiles 111.454 vs MLP 1 tile 0.678 — 同 kernel 差 160×）＋ **RoPE WG=32 設計問題**（每 lane 2× double sqrt、SLM tree reduce）＋ epilogue 未明；**需要 Phase 72 做 warm vs cold 分開量度**。→ **唔建議** 直接宣佈「lane0 並行化有效」；建議 Phase 72 先 clean 量度，再決定保留 / revert / 改設計（sub-group shuffle、float、只 lane0 sqrt）。
4. **安全**：全程單 process/queue/handle、timeout INT300+45 grace、VRAM<28 GiB、1 次 run、無 retry、無第二 shape；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap；MLP prologue 131,072 = cap 剛好，成功）；冇 out-of-resources。
5. **限制**：一次 run、冇 warm/cold 分開；`--mlp-blocks 0` 單 call；MLP prologue SLM 頂 cap（0 餘量）；KV R_t=64 未試；p67 prologue/epilogue 同 compact epilogue 的 parallel 路只係 CPU parity（GPU 未跑）；warm-up 的 `g_warmed_gemm_keys` 未加 mutex。
6. **檔案 / 交付**（見 §8）：`XPU_PORT_PHASE71.md`、`xpu/phase71/patches/`（4 個 patch + README）、`samples/p71_minharness/`（tree/scripts/logs/runs/tests）；`/tmp/xuan-xpu-p71` 保留；**未 commit**；未動 p70/p69/p68c/p68b/p68/p67 tree、bot-2/NIMNIM 原檔、owner/系統/容器。

---

## 8. 檔案 / 交付

- **報告**：`XPU_PORT_PHASE71.md`（本檔）。
- **patches（`xpu/phase71/patches/`）**：
  - `p71_dit_perf_opt_lane0_parallel.patch`（p70 src b1e3ed94… → p71 fe32db16…；lane0 WG-parallel＋warm-up，全 default OFF；patch -p1 dry-run PASS，套用後 md5 相同）
  - `p71_build_minharness_script.patch`、`p71_preflight_script.patch`、`p71_run_minharness_script.patch`
  - `README.md`（phase71 patches 摘要）
- **samples（`samples/p71_minharness/`）**：
  - `tree/dit_perf_opt.cpp`（fe32db16…）、`tree/dit_perf_opt.hpp`（3677dad6…）、`tree/xpu_p57_fused_small_test.cpp`（ee648d32…）、`tree/xpu_i8_gemm.cpp`（6bbea47f…）
  - `scripts/p71_build_minharness.sh`、`p71_preflight.sh`、`p71_run_minharness.sh`
  - `logs/preflight_nogpu_R1_p71.log`（383fe78f…）、`preflight_nogpu_R1_p71_par.log`（96dcfb97…）、`preflight_rehearse_R64_p71.log`（e2d58be4…）、`preflight_reject_p71.log`（632ee3c4…）、`p71_run_driver_console.log`（75330f5e…）、`p71_cpu_parity.log`（bfd76e62…）、`minharness_native_build.log`、`minharness_preflight_build.log`（0 行）
  - `runs/minharness_mlp_R64_p71_lane0/{harness.log 820a52e8…, gate.log 233da7f5…, mon.log e638ff1a…, host_mem.log 4084a3de…, env_snapshot.txt 30db7382…, rc.txt ccbcc4e4…, wall.txt 33a591bf…}`
  - `tests/test_p71_par.cpp`、`tests/test_p71_par2.cpp`（CPU parity：p70 serial vs P71_OPT_PAR=1）
- **B70 tmp**：`/tmp/xuan-xpu-p71`（src fe32db16…、src/dit_perf_opt.p70.cpp 備份、hpp 3677dad6…、native 9804765a…、preflight 3a851672…、tests/test_p71_par_p71、bot2_p70_src_dit_perf_opt.cpp 4e4a3e73…、bot2_PHASE70-NOTES.md 8d6ee117…、p71_*.sh、logs/、runs/minharness_mlp_R64_p71_lane0/）保留；`/tmp/xuan-xpu-p70`、`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改。
- **未 commit**（worktree 只加 `XPU_PORT_PHASE71.md`、`xpu/phase71/`、`samples/p71_minharness/`）。
