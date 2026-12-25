# XPU 第七十階段：Phase 70 p68c fast-epilogue 首上 B70（`P68_OPT_FAST=1`；MLP R_t=64 → 1 tile；單次 gated native R=64 run — **GATE PASS**）

日期：2026-12-25（CST 16:50–17:00；UTC 08:50–09:00）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p70`（由 `/tmp/xuan-xpu-p69` `cp -a` 派生 + 併入 p68c fast epilogue；**保留**）；`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1、g++ 13.3.0、uptime 4:02–4:04（同 12:54 +08 開機）。**pre-run baseline（08:57:04Z 手動）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU util 0% / mem 228 MiB / power 58 W / temp 43 °C / host avail 29,102 MiB / leftover procs=0；run gate baseline（08:57:22Z）resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,119 MiB、GPU mem 229（min 229、max 415 為 xpu-smi 取樣）、power 58、temp 43。**

> **本階段結論（一句）**：把 **p68c fast epilogue**（bot-2 設計：SwiGLU 寫 `sw_temp[R,ffn]` f32 global USM，ConvRot 只用 `groupbuf[g]` 1,024 B/WG SLM）**最小併入 p69 tree**（保留 p69 runtime SLM cap 查詢 + `P69_*_SLM_CAP` 預算），build 0 err/0 warn、ASan `--no-gpu` preflight/rehearse/reject rc=0、CPU host-device parity 0 mismatch R=1/2；**單次** gated native R=64 run（新 tag `minharness_mlp_R64_p70_fast`，`P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072` + `P66_PROFILE*`）：**rc=0、wall 1.133 s、GATE PASS、gate failures=0**，parity **逐位同 p67/p68/p69**（KV q/k/v 2.908220e-03 / 2.862497e-03 / 1.724066e-03、MLP delta 1.149935e-04）。**timing：fused_kv 237.791 ms（p69 237.973；不變：prologue 102.356 + gemm 20.186 + rope 115.037、2 tiles rt=32）；fused_mlp 281.972 ms（p69 386.637；−27.1%：prologue 18.985 + gemm 44.538 + epilogue 217.537；rt=64、**1 tile**、launches=4、epilogue_launches=1、xmx_calls=2）**。MLP 快 27% 但仍 ~282 ms（未達 25 ms）：fast epilogue 仍係 lane0 串行 ConvRot butterfly + lane0 rowmax（217.5 ms/64 rows = 3.40 ms/row）＋ 新 M=64 冷啟 JIT（fc1 16.16 + fc2 28.38 = 44.5 ms）。resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak 855 MiB、host avail min 28,691 MiB、power peak 89 W、temp 44 °C；**無事故、無 retry、無第二 run/shape**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 218）** | 由 `/tmp/xuan-xpu-p69` + p68c 最小合併 → `/tmp/xuan-xpu-p70`（不改 p69/p68c/p68b/p67 validated tree、bot-2/NIMNIM 原檔、不 commit）；讀 Phase 68 §10 / p68c patches/tree_c/scripts_c；確認 p68c fast epilogue 係基於 **p68b compact**（`P68_OPT_TILE`）之上一層（`opt_tile = p68_opt_tile() \|\| opt_fast`、fast 隱含 compact prologue）；compile/link native+ASan；ASan `--no-gpu` preflight/rehearse/reject；CPU parity；**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p70_fast`、INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor/gate）；寫 `XPU_PORT_PHASE70.md`、`xpu/phase70/patches/`、`samples/p70_minharness/`；不 commit。 |
| **tree 合併（最小適配）** | `/tmp/xuan-xpu-p70` = `cp -a /tmp/xuan-xpu-p69`（p69 tree：8d561804… = p68b + p69 SLM cap；hpp 98eceb0e…；harness ee648d32…；xpu_i8_gemm 6bbea47f…；native 5135cc52…）；**覆蓋** `src/dit_perf_opt.cpp` ← p68c（c84c73df…）與 `include/.../dit_perf_opt.hpp` ← p68c（3677dad6…）（p68c = p68b 0de87048… + fast epilogue）；再以 python patch 把 **p69 SLM-cap 三塊**（`p69_env_slm_cap`/`p69_slm_budget`/`p69_device_slm_cap` helpers、KV/MLP wrapper 的 `p69_hw_slm_cap`/`slm_cap_hw`/`slm_cap = p69_slm_budget(slm_cap_hw, "P69_KV_SLM_CAP"/"P69_MLP_SLM_CAP")`、tile plan print `slm_cap_hw/slm_cap_used/slm_total` 欄位）套返上去 → p70 src **b1e3ed94…**。harness/xpu_i8_gemm 未改。patch：`p70_dit_perf_opt_merge_fast.patch`（p69 8d561804… → b1e3ed94…；267 行）、`p70_dit_perf_opt_hpp_merge_fast.patch`（98eceb0e… → 3677dad6…）。**patch -p1 --dry-run 對 p69 tree PASS**（實際套用為覆蓋 p68c + python 最小塊；等效）。scripts：`p70_{build,preflight,run}_minharness.sh` 由 p69 scripts sed 改目錄/binary/tag，run script 加 `P68_OPT_FAST=${P68_OPT_FAST:-1}`（**預設 1 = 本階段 fast epilogue**）、env_snapshot `P68_OPT_FAST=` 欄、`ph70:` 行；`P68_OPT_TILE=1`、`P69_KV_SLM_CAP=65536`、`P69_MLP_SLM_CAP=131072`、`P66_PROFILE*=1` 同 p69。**p68c / p69 / p68b / p68 / p67 tree 未改**（md5 同 p68/p69 記錄）。 |
| **fast epilogue 設計確認（靜態）** | p68c fast epilogue kernel `launch_fused_mlp_epilogue_tile_fast_impl<TIn>`：SwiGLU → `swr` global f32（`sw_temp[rows,ffn]` = 64×14,336×4 = **3.67 MB** at R=64；wrapper `malloc_device` R×ffn f32，所有 error path + 正常 exit free）；ConvRot per group 用 `gbuf[g]` SLM（**g*4 = 1,024 B/WG**；`local_accessor<float>(rows*g)` → launch 實際 SLM = rows×1,024 B）；rowmax 由 lane0 掃 ffn（`gbuf[0]`）；quant 讀 swr（nearbyint/clamp ±127/scale）。**算術同 p68b compact / p67 epilogue（CPU parity 0 mismatch）**。**KV 不變**：KV 冇 epilogue；KV 走 compact prologue（`opt_tile = p68_opt_tile() \|\| opt_fast` → `P68_OPT_TILE=1`）；KV rt 由 `P69_KV_SLM_CAP=65536` ⇒ rt=32（2 tiles）。**MLP rt=64（1 tile）**：prologue compact 2,048 B/row×64 = **131,072 B = cap 剛好**（slm_cap_used=131,072；cap_hw 131,072）；epilogue 1,024 B/row×64 = 65,536 B；**WI** prologue 64×256 = **16,384**、epilogue 64×256 = **16,384**、KV prologue 32×256 = 8,192、RoPE 32×56 = 1,792 — **全部 ≤ 98,304 WI、SLM ≤ 131,072 B**。 |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1.1；`p70_build_minharness.sh`，flags 同 p69）** | preflight rc=0、native rc=0、**0 errors / 0 warnings**（build logs 0 行）；native **8d629b1d613c2f0690b0e8b4003d8708**、preflight **5da5f033f726ad4a5452d906b9f35368**；src **b1e3ed94aefb545e3f6b979f06c45e4d**（p69 8d561804… → +p68c fast epilogue + p69 cap 塊）、hpp **3677dad657e1721e0115bb63016473aa**（p68c）、harness **ee648d32…**（未改）、`xpu_i8_gemm.cpp` **6bbea47f…**（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=**688**；`nm` → `T xpu_i8_gemm_bf16`（0x425200）、`T xpu_i8_gemm_f32`（0x425da0）、`xpu_i8_gemm_f32` ref=1；`ldd \| grep -ci dnnl`=1。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device）** | (a) `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p70.log bash ./p70_preflight.sh` → **rc=0、wall 1.519 s**；ref_kv 155.0 ms、ref_mlp 309.1 ms；gate failures=0；log **104fbd40…**；無 ASan 報告。 (b) 同 binary + `P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（--no-gpu）：**rc=0、wall 1.528 s**；`p66_profile=1 … 1 1 1`；log **859def7d…**（`preflight_nogpu_R1_p70_fast.log`）。 (c) rehearse `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall ~30 s**；`REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`（p64 靜態 plan，唔知 opt env）、bounds ok=1；log **7e21f607…**（`preflight_rehearse_R64_p70.log`）。 (d) reject-test `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0、rc=0**；log `preflight_reject_p70.log`。 |
| **CPU host-device parity（i5-13600K，無 XPU；icpx -fsycl -O2）** | 重編 p70 源（`tests/test_fast_epi.cpp`，同 p68c `test_fast_epi.cpp`）：**fast epilogue vs p67 epilogue 同一 f32 輸入：R=1 → 0 / 14,336 int8 mismatch（scale 0.14122014 相同）；R=2 → 0 / 28,672（同 scale）→ exact**。 |
| **B70 baseline（run 前）** | 08:57:04Z 手動：resets=0 oops=0 oom=0 zombies=0 healthy=3、GPU util 0% / mem 228 MiB / power 58 W / temp 43 °C、host avail 29,102 MiB、uptime 4:02、leftover p70 procs=0（pgrep 自身匹配 2 條係 ssh bash -c 字面；`ps` 確認冇）；**run gate baseline（08:57:22Z）**：resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,119 MiB、GPU mem 229（min 229 max 415）、power 58、temp 43、nodata=1、leftover p70 procs=0。**baseline clean → 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p70_fast`** | `cd /tmp/xuan-xpu-p70 && bash ./p70_run_minharness.sh minharness_mlp_R64_p70_fast 300 64 0 128 128 0`（script env 預設 `P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；argv `--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows`）。08:57:23Z–08:57:25Z。**rc=0、wall 1.133234695 s、GATE: PASS、gate failures=0**。 |
| **run 結果（harness.log，md5 200db810…）** | `fused_kv ok=1 err='' launches=6 wall_ms=237.791`、`fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'`、`fused_kv profile_ms prologue=102.356 gemm=20.186 rope=115.037`；`fused_mlp ok=1 err='' launches=4 wall_ms=281.972`、`fused_mlp xmx=1 xmx_calls=2 xmx_rc=0 epilogue_launches=1 gemm_impl='jit:gemm:any'`、`fused_mlp profile_ms prologue=18.985 gemm=44.538 epilogue=217.537`。ref_kv 23.071 ms、ref_mlp 45.888 ms、H2D 36.8 ms、memsets 0.7 ms、D2H qkv 0.5 ms、D2H delta 0.1 ms。**tile plan：**KV `rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=1792 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=64 tiles=1 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072`。**GEMM call：** KV tile0 M=32 19.926 ms **miss**、tile1 M=32 0.261 ms hit；MLP fc1 M=64 16.161 ms **miss**、fc2 M=64 28.377 ms **miss**（各 1 call；無 hit）。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **PASS** **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / n=7168；**KV v PASS 1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / n=7168；**MLP delta PASS 1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / n=5376。**逐位同 p67/p68/p69 validated**。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64。 |
| **monitor（0.5 s xpu-smi + host mem；4 samples；mon.log 3d2c755b…）** | 08:57:23.5 0% / 228 MiB / 58–59 W / 43 °C → 08:57:24.1 0% / 482 MiB（H2D）/ 57–59 W / 43 °C → **08:57:24.8 util 38% / comp 38% / mem 855 MiB max / power avg 82（min 74, max 89）/ 44 °C / 2800 MHz** → 08:57:25.3 0% / 228 MiB / 59 W / 43 °C。VRAM peak **855 MiB** ≪ 28 GiB；power peak 89 W；temp peak 44 °C；host MemAvailable **min 28,691 MiB**（host_mem.log 761cb100…；5 samples；baseline 29,109、收尾 28,919）→ headroom 充足。 |
| **health（跑後 gate.log after 08:57:25Z；手動 08:58:08Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p70 procs=0；GPU util 0%、mem **228 MiB**（收尾即回 idle）、power 59–60 W、temp 43 °C、uptime 4:03–4:04（同開機，無 reboot/poweroff）、xpu-smi ps No data；`/tmp/xuan-xpu-p69`（src 8d561804…）、`/tmp/xuan-xpu-p68c`（src c84c73df…）、`/tmp/xuan-xpu-p68b`（native 52261474…）未變；`/tmp/xuan-xpu-p70` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 71）** | fast epilogue 仍係 lane0 串行（ConvRot butterfly + rowmax 217.5 ms/64 rows = 3.40 ms/row；p69 compact epilogue 8.42 ms/2 rows = 4.21 ms/row → fast 只係 −19% per row）；**kernel 內 WG 並行化**（ConvRot butterfly 256 WI / rowmax reduce）；RoPE kernel 115 ms 不變（head_dim 內多 WI）；**新 M=64 冷啟 JIT 44.5 ms（fc1 16.2 + fc2 28.4，2 misses）** → warm-up / M key；**p68b compact + p68c fast 合併**（現時 p70 = compact prologue + fast epilogue + compact epilogue 選項；可再比較 opt_tile/opt_fast 交叉）；KV R_t=64（exact cap）未試；fused A/B vs dense/omni；R=8192 p10 end-to-end；attention micro-opt；p50c/d/e；av-vd / video-vae-encode；B18/B19；phase51 patch。詳見 §5。 |

---

## 1. 背景 / 本階段目標（item 218）

- Phase 68：p68 profiling run（PASS）；p68b compact SLM 優化靜態（未上 GPU）；**p68c**（reconcile bot-2 Phase 68 tarball 的 fast epilogue 移植到 p67-validated tree）：`P68_OPT_FAST=1` default OFF、`sw_temp` global f32 + `groupbuf[g]` ~1 KB SLM、CPU parity 0 mismatch R=1/2；build 0/0、ASan `--no-gpu` rc=0；**未上 GPU**。
- Phase 69：`P68_OPT_TILE=1` compact 首上 GPU，**GATE PASS**；runtime SLM cap 確認 131,072 B/WG；KV R_t=32（SLM 65,536）2 tiles、MLP R_t=2（SLM 116,736）32 tiles；timing：fused_kv 237.973 ms（p68 233.059，+2.1%：prologue 101.919 + gemm 20.088 + rope 115.752）、fused_mlp 386.637 ms（p68 480.017，−19.5%：prologue 70.055 + gemm 46.559 + epilogue 269.430）；仍未達 ms 級；lane0 串行 ConvRot/rowmax/RoPE + 新 M 冷啟 JIT 仍成本。
- 本階段：**只驗證 p68c fast-epilogue 在 B70 的 parity/timing**（同 p68b KV 不變；MLP epilogue 預期大減），不混其他改動（lane0 並行化 / warm-up / M-key 由外鄉人另接，本階段唔碰）。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；**單 process/queue/handle**；timeout INT 300 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI、SLM ≤ runtime cap（131,072 B）**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器。

---

## 2. tree 準備 / 最小合併（p69 + p68c fast epilogue）

### 2.1 來源與 md5（B70）

| 檔案 | p69 tree（起點） | p68c tree（fast epilogue 來源） | p70 tree（本階段） |
|---|---|---|---|
| `src/dit_perf_opt.cpp` | 8d561804…（p68b 0de87048… + p69 SLM cap 塊） | c84c73df…（p68b + fast epilogue） | **b1e3ed94…**（p68c + p69 cap 塊） |
| `include/xpu_dit_perf_opt/dit_perf_opt.hpp` | 98eceb0e…（p68b 5c162d0c… + compact 宣告） | 3677dad6…（+ fast 宣告） | **3677dad6…**（p68c） |
| `src/xpu_p57_fused_small_test.cpp` | ee648d32… | ee648d32… | **ee648d32…**（未改） |
| `src/xpu_i8_gemm/xpu_i8_gemm.cpp` | 6bbea47f… | 6bbea47f… | **6bbea47f…**（未改） |
| native bin | 5135cc52… | bfc9a68a…（p68c build） | **8d629b1d…** |
| preflight bin | b4d711db… | a4fedaf9… | **5da5f033…** |

- `/tmp/xuan-xpu-p70` = `cp -a /tmp/xuan-xpu-p69`；覆蓋 `src/dit_perf_opt.cpp`/`hpp` ← p68c；再 python 最小 patch 套回 p69 的 SLM-cap 三塊（見 §2.2）。`/tmp/xuan-xpu-p70/src/dit_perf_opt.p69.cpp` 留 p69 原件備份。
- **p68c 係基於 p68b compact**（`p68_opt_tile()` 仍在；`opt_tile = p68_opt_tile() || opt_fast`），**不是**獨立於 p67。本階段只啟用 `P68_OPT_FAST=1`（＋`P68_OPT_TILE=1` 一併開，因為 fast 隱含 compact prologue），KV 走 compact prologue（`P68_OPT_TILE=1`）＋ `P69_KV_SLM_CAP=65536` ⇒ rt=32（同 p69 行為，KV baseline 不變）。
- **patch**（`xpu/phase70/patches/`）：
  - `p70_dit_perf_opt_merge_fast.patch`（p69 8d561804… → b1e3ed94…；p68c fast epilogue 全部 hunks + p69 cap helpers/wrapper/print；`patch -p1 --dry-run` 對 p69 copy PASS）。
  - `p70_dit_perf_opt_hpp_merge_fast.patch`（p69 98eceb0e… → p68c 3677dad6…；fast 宣告）。
  - `p70_build_minharness_script.patch` / `p70_preflight_script.patch` / `p70_run_minharness_script.patch`（p69 scripts → p70：目錄/binary/tag `minharness_mlp_R64_p70_fast`；run script 加 `P68_OPT_FAST=${P68_OPT_FAST:-1}`、env_snapshot 欄、`ph70:` 行；timeout/monitor/gate 不變）。

### 2.2 p69 → p70 的 SLM-cap 最小塊（保留 p69 安全網）

- `p69_env_slm_cap(name)` / `p69_slm_budget(hw_cap, env_name)` / `p69_device_slm_cap(qref)`（`&q == nullptr` → `kMaxSlmBytes`；try/catch fallback）。
- KV wrapper：`p69_hw_slm_cap = p69_device_slm_cap(q)`、`slm_cap_hw = min(kMaxSlmBytes, p69_hw_slm_cap)`、`slm_cap = p69_slm_budget(slm_cap_hw, "P69_KV_SLM_CAP")`；tile plan print 加 `slm_cap_hw/slm_cap_used/slm_total`。
- MLP wrapper：同（`P69_MLP_SLM_CAP`）；print 加 `slm_cap_hw/slm_cap_used/slm_total`。
- **未改**：kernel 算術、gate/ref/toggles、p68c fast kernel body、`opt_fast`/`opt_tile` 選擇邏輯（`opt_tile = p68_opt_tile() || opt_fast` 保持 p68c 原樣）、`xpu_i8_gemm.cpp`、harness。

### 2.3 安全 R_t / WI / SLM（靜態，`P68_OPT_FAST=1`；R=64）

| kernel | 每 WG SLM | 每 row WI | 本階段 rt | launch SLM | launch WI | tiles @ R=64 | 備註 |
|---|---:|---:|---:|---:|---:|---:|---|
| KV prologue（compact） | 2,048 B | 256 | **32** | 65,536 B | 8,192 | 2 | `P69_KV_SLM_CAP=65536` |
| KV qkv GEMM | — | — | 32 | — | — | 2 calls | oneDNN/XMX |
| KV RoPE/gather | 0 | 56 | 32 | — | 1,792 | 2 | — |
| MLP prologue（compact） | 2,048 B | 256 | **64** | **131,072 B = cap 剛好** | 16,384 | **1** | slm_cap_used=131,072（hw cap 131,072，餘 0） |
| MLP fast epilogue | **1,024 B**（`groupbuf[g]`；`local_accessor<float>(rows*g)`） | 256 | 64 | 65,536 B | 16,384 | **1** | `sw_temp` global f32 64×14,336×4 = 3.67 MB |
| MLP fc1/fc2 GEMM | — | — | 64 | — | — | 2 calls | M=64 |

- **全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B**（實際 runtime cap；`slm_total` = 131,072 = cap，prologue 只用緊 cap，同 p68c 靜態預期一致；p69 的 KV cap=65536 係為咗避免頂 cap → 本階段 MLP 仍然頂 cap，成功 launch、冇 out-of-resources，因為 B70 runtime cap 確係 131,072）。
- `rt` 計法（同 p69 wrapper 公式）：`rt_pro = min(R, cap_wi/256, slm_cap/2048)`；`rt_epi = min(R, cap_wi/256, slm_cap/1024)`（fast epilogue SLM 1,024）→ MLP `min(64, 384, 64)=64`（1 tile）；KV `min(64, 384, 65536/2048=32)=32`（2 tiles）。
- **fail-closed**：`slm_prologue_per_wg > slm_cap || slm_epilogue_per_wg > slm_cap` → error；`rt_pro/rt_epi == 0` → error（`not row-tileable`）；`opt_fast && !d_sw_temp` → error；所有 error path/exit 加 `if (d_sw_temp) sycl::free`（p68c 已有）。

---

## 3. build / ASan 預檢

### 3.1 build（icpx 2026.2.1 + dnnl 2026.1.1；`p70_build_minharness.sh`，B70 `/tmp/xuan-xpu-p70`）

- preflight build rc=0、native build rc=0、**0 errors / 0 warnings**（兩個 build log 0 行）。
- md5：preflight **5da5f033f726ad4a5452d906b9f35368**、native **8d629b1d613c2f0690b0e8b4003d8708**；src `dit_perf_opt.cpp` **b1e3ed94aefb545e3f6b979f06c45e4d**、`dit_perf_opt.hpp` **3677dad657e1721e0115bb63016473aa**、harness ee648d32…、`xpu_i8_gemm.cpp` 6bbea47f…。
- `nm`: preflight `__asan`=**688**、native `__asan`=0、native DeviceSanitizer strings=0；`T xpu_i8_gemm_bf16` 0x425200、`T xpu_i8_gemm_f32` 0x425da0；`ldd | grep -ci dnnl`=1。

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device）

| 測試 | 命令 | rc | wall | 結果 / log |
|---|---|---:|---:|---|
| default R=1 | `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p70.log bash ./p70_preflight.sh` | **0** | 1.519 s | ref_kv 155.0 / ref_mlp 309.1 ms；gate failures=0；無 ASan 報告；`samples/p70_minharness/logs/preflight_nogpu_R1_p70.log` |
| fast env R=1 | 同上 + `P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1` | **0** | 1.528 s | `p66_profile=1 … 1 1 1`；log `preflight_nogpu_R1_p70_fast.log` |
| rehearse R=64 | `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` | **0** | ~30 s | `REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`（p64 靜態 plan，唔知 opt env）；bounds ok=1；log `preflight_rehearse_R64_p70.log` |
| reject-test | `--no-gpu --reject-test --R 1 --S 8` | **0** | — | **7/7 PASS、failures=0**；log `preflight_reject_p70.log` |

- 註：rehearse 係 p64 靜態 plan（唔知 `P68_OPT_TILE`/`P68_OPT_FAST`/`P69_*_SLM_CAP`），故仍印 kv tile=5 / mlp tile=1；實際 wrapper（GPU run）行 fast plan（§4 tile plan 行）。

### 3.3 CPU host-device parity（i5-13600K，無 XPU；icpx -fsycl -O2）

- 重編 `tests/test_fast_epi.cpp`（同 p68c；`-I include -I include/xpu_dit_perf_opt -I src … dit_perf_opt.cpp xpu_i8_gemm.cpp -ldnnl`）→ `tests/test_fast_epi_p70`（md5 dae2cee5…）：**fast epilogue vs p67 epilogue 同一 f32 輸入：R=1 → 0 / 14,336 int8 mismatch（scale 0.14122014 ×2 相同）；R=2 → 0 / 28,672（同 scale）→ exact**（同 p68c 結果）。

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p70_fast`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p70
bash ./p70_run_minharness.sh minharness_mlp_R64_p70_fast 300 64 0 128 128 0
```
- script 預設 env：`P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`。
- argv（script 傳給 native）：`--mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows`；timeout `INT 300 + 45 s grace`；單 process / 單 queue / 單 handle；monitor 0.5 s xpu-smi + host mem；gate baseline/after；leftover p70 procs；無 retry。
- 時間：gate baseline **08:57:22Z**；run **08:57:23Z–08:57:25Z**；gate after 08:57:25Z；手動 health 08:58:08Z。
- env_snapshot（md5 464c1905…）：`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`；bin md5 8d629b1d…；src b1e3ed94…；hpp 3677dad6…。

### 4.2 結果（`runs/minharness_mlp_R64_p70_fast/harness.log`，md5 200db810…；原文重點）

```
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
[STAGE] ref_kv host END 23.1 ms
ref_kv(h_dlw) ok=1 err='' host_ms=23.071
[STAGE] ref_mlp host END 45.9 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=45.888
[STAGE] H2D copies END 36.8 ms
[STAGE] device memsets END 0.7 ms
[STAGE] fused_kv device END 237.8 ms
fused_kv ok=1 err='' launches=6 wall_ms=237.791
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device END 282.0 ms
fused_mlp ok=1 err='' launches=4 wall_ms=281.972
ALLROWS finite delta=1 rows=64
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=237.8ms mlp=282.0ms ref_kv=23.1ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1
SUMMARY: gate failures=0
```
- `fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'`；`fused_kv profile_ms prologue=102.356 gemm=20.186 rope=115.037`。
- `fused_mlp xmx=1 xmx_calls=2 xmx_rc=0 epilogue_launches=1 gemm_impl='jit:gemm:any'`；`fused_mlp profile_ms prologue=18.985 gemm=44.538 epilogue=217.537`。
- `[P68PROF] kv wrapper_ms=237.784 stages_ms=237.579 prologue=102.356 gemm=20.186 rope=115.037 alloc_free=0.177 final_wait=0.003 other=0.025`。
- `[P68PROF] mlp wrapper_ms=281.965 stages_ms=281.061 prologue=18.985 gemm=44.538 epilogue=217.537 alloc_free=0.877 final_wait=0.001 other=0.026`。
- GEMM calls：`kv gemm call tile=0 rows=32 M=32 K=5376 N=21504 call_ms=19.926 cache_hit=0 cache_miss=1`；`tile=1 … call_ms=0.261 cache_hit=1`；`mlp gemm call tile=0 kind=fc1 M=64 K=5376 N=28672 call_ms=16.161 cache_hit=0 cache_miss=1`；`kind=fc2 M=64 K=14336 N=5376 call_ms=28.377 cache_hit=0 cache_miss=1`。
- tile plan（`P66_PROFILE_MAIN` 行）：KV `rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=1792 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=64 tiles=1 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072`。

### 4.3 per-stage 分解表（本次 run 實測 vs p69 實測）

**fused_kv（wrapper_ms=237.784；stage 總和 237.579 = 99.91%）**

| stage | p70 ms | % of wall | p69 ms | p70 vs p69 | 備註（per-tile） |
|---|---:|---:|---:|---:|---|
| prologue（compact；1 WG/row） | **102.356** | 43.04% | 101.919 | **+0.437（+0.4%）** | 2 tiles × 51.18 ms/tile（32 rows × 256 WI；SLM 65,536 B）；同 p69（KV 路徑不變） |
| qkv GEMM（oneDNN/XMX，2 calls） | **20.186** | 8.49% | 20.088 | +0.098（+0.5%） | tile0 M=32 **19.926 ms miss**；tile1 M=32 hit **0.261 ms** → 同 p69（新 M=32 冷啟一次 19.9 ms） |
| RoPE/gather（2 launches） | **115.037** | 48.35% | 115.752 | −0.715（−0.6%） | 2 × 57.52 ms/tile（32 rows × 56 heads = 1,792 WI；SLM 0）；**同 p68/p69**（kernel 內每 WI 串行工作主導） |
| alloc/free | 0.177 | 0.07% | 0.179 | — | 3 malloc + 3 free（+ d_rmax per launch） |
| final q.wait | 0.003 | 0.00% | 0.002 | — | — |
| other | 0.025 | 0.01% | 0.025 | — | — |

**fused_mlp（wrapper_ms=281.965；stage 總和 281.061 = 99.68%）**

| stage | p70 ms | % of wall | p69 ms | p70 vs p69 | 備註（per-tile） |
|---|---:|---:|---:|---:|---|
| prologue（compact；1 WG/row） | **18.985** | 6.73% | 70.055 | **−51.070（−72.9%）** | **1 tile × 18.985 ms**（64 rows × 256 WI = 16,384 WI；SLM 131,072 B = cap）；p69 32 tiles × 2.189 ms/tile（2 rows） |
| fc1 GEMM（`xpu_i8_gemm_f32`，M=64, K=5376, N=28672，1 call） | **16.161** | 5.73% | 24.346 | −8.185（−33.6%） | 1 miss（tile0 = 唯一 call）**16.161 ms**；p69 1 miss 15.565 + 31 hits 8.781 |
| fc2 GEMM（`xpu_i8_gemm_bf16`，M=64, K=14336, N=5376，1 call） | **28.377** | 10.06% | 22.219 | +6.158（+27.7%） | 1 miss **28.377 ms**；p69 1 miss 17.135 + 31 hits 5.084 |
| gemm 合計 | **44.538** | 15.79% | 46.559 | −2.021（−4.3%） | 2 misses（**44.538 = 100%**；冇 hit）；p69 2 misses 32.700 + 62 hits 13.865 |
| epilogue（fast：SwiGLU→sw_temp global；ConvRot groupbuf[g] SLM；rowmax lane0；quant f32in） | **217.537** | **77.16%** | 269.430 | **−51.893（−19.3%）** | **1 tile × 217.537 ms**（64 rows × 256 WI = 16,384 WI；SLM 65,536 B）→ **3.40 ms/row**；p69 32 tiles × 8.420 ms/tile = **4.21 ms/row**（2 rows）→ per-row −19.3%；p68 5.286 ms/row |
| alloc/free（8 malloc + frees；含 d_sw_temp 3.67 MB） | 0.877 | 0.31% | 0.481 | +0.396 | — |
| final q.wait | 0.001 | 0.00% | 0.001 | — | — |
| other | 0.026 | 0.01% | 0.104 | — | — |

> 註：MLP gemm 分項用 `[P68PROF] mlp gemm call … kind=` 行：fc1 16.161 + fc2 28.377 = 44.538 = wrapper gemm ✓（今次每個 kind 只有 1 call，全部 miss）。

### 4.4 gate / timing / launches 對照（p70 fast vs p69 compact vs p68 profile vs p67）

| 項目 | **p70 fast**（`minharness_mlp_R64_p70_fast`，`P68_OPT_FAST=1`，KV rt=32 / MLP rt=64） | p69 compact（`P68_OPT_TILE=1`，KV rt=32 / MLP rt=2） | p68 profile（p67 路徑，KV rt=5 / MLP rt=1） | p67 |
|---|---|---|---|---|
| rc | **0** | 0 | 0 | 0 |
| wall（timeout 計時） | **1.133234695 s** | 1.248865791 s | 1.361455770 s | 1.316340797 s |
| SUMMARY gate failures | **0** | 0 | 0 | 0 |
| KV q / k / v relL2 | **2.908220e-03 / 2.862497e-03 / 1.724066e-03** | 同（逐位） | 同（逐位） | 同（逐位） |
| MLP delta relL2 | **1.149935e-04** | 同（逐位） | 同（逐位） | 同（逐位） |
| `fused_kv` | launches=**6** wall_ms=**237.791**；xmx_calls=**2** rc=0 rope=**2**；**prologue=102.356 gemm=20.186 rope=115.037** | launches=6 wall 237.973；xmx_calls=2 rope=2；prologue=101.919 gemm=20.088 rope=115.752 | launches=39 wall 233.059；xmx_calls=13 rope=13；prologue=85.089 gemm=31.267 rope=116.526 | launches=39 wall 232.942；xmx_calls=13 rope=13 |
| `fused_mlp` | launches=**4** wall_ms=**281.972**；xmx_calls=**2** rc=0 epilogue=**1**；**prologue=18.985 gemm=44.538 epilogue=217.537** | launches=128 wall 386.637；xmx_calls=64 rc=0 epilogue=32；prologue=70.055 gemm=46.559 epilogue=269.430 | launches=256 wall 480.017；xmx_calls=128 rc=0 epilogue=64；prologue=80.207 gemm=60.823 epilogue=338.314 | launches=256 wall 482.482；xmx_calls=128 epilogue=64 |
| ref_kv / ref_mlp | 23.071 / 45.888 ms | 23.071 / 45.934 | 23.037 / 45.864 | 23.155 / 46.048 |
| H2D / memsets / D2H qkv / D2H delta | 36.8 / 0.7 / 0.5 / 0.1 ms | 36.6 / 0.7 / 0.5 / 0.1 | 43.4 / 0.5 / 0.5 / 0.1 | 36.6 / 0.5 / 0.4 / 0.2 |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 | 同 | 同 |
| gate.log | baseline 08:57:22Z → after 08:57:25Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,119→28,931；after GPU mem 228、power 70 avg（min 70 max 72）、temp 43、util 0%；leftover p70 procs=0 | — | — | — |
| gate.log md5 | **e589e1f3…** | — | — | — |
| rc.txt / wall.txt md5 | ccbcc4e4… / 0c2806fb… | ccbcc4e4… / bdab663e… | ccbcc4e4… / 4e97078d… | — |

- **fast epilogue 首次 GPU 驗證：parity 逐位同 p67/p68/p69**（KV q/k/v 2.908220e-03、2.862497e-03、1.724066e-03；MLP delta 1.149935e-04；maxabs/cos/finite 同 p67/p69 log 逐位相同）；**all-rows finite** q=1 k=1 v=1 delta=1 rows=64。
- **timing**：fused_kv **237.791 vs 237.973（−0.08%）** — KV 不變（預期：KV 冇 epilogue）；fused_mlp **281.972 vs 386.637（−27.1%；−104.7 ms）** — **快 27.1%**。
  - MLP：prologue **18.985 vs 70.055（−72.9%）**（1 tile × 18.985 ms；p69 32 tiles × 2.189 → 減 31 個 tile 的 launch 成本 + 較大並行）；gemm 44.538 vs 46.559（−4.3%：今次 fc1 16.161 + fc2 28.377 全部 miss（無 hit）；p69 係 2 misses 32.700 + 62 hits 13.865 → **fc2 M=64 冷啟 28.377 ms 比 p69 的 fc2 M=2 miss 17.135 ms 高 11.2 ms**）；epilogue **217.537 vs 269.430（−19.3%）**（1 tile 多 64 rows 並行；per row 3.40 vs 4.21 ms）。→ **fast epilogue 有效（1 launch 取代 32 launches、per-row −19%），但 epilogue 仍 217.5 ms 主因係 lane0 串行 ConvRot butterfly/rowmax；prologue 受 cap 限制（131,072 B = cap 剛好）只 1 tile；GEMM 冷啟 2 misses 44.5 ms。**
  - **預期 vs 實測**：p68 §10.3 預期 MLP ~50–70 ms（prologue ~2–5 + gemm ~34 + epilogue ~10–30）；實測 282 ms（prologue 19 + gemm 44.5 + epilogue 217.5）→ 未達：**epilogue 217.5 vs 預期 10–30（7–20×）** — 因為 fast kernel 仍保留 lane0 串行 ConvRot butterfly（g=256：O(g log g) 逐元素）＋ lane0 rowmax（ffn=14,336 掃一次）＋ SwiGLU 256 WI/row 並行但 64 rows × 256 WI = 16,384 WI 全部一齊行 → 每 row 3.40 ms 主因係 lane0 串行部分；prologue 18.985 vs 預期 2–5（~4–9×；SLM cap 導致 1 tile 但 64 rows×256 WI 一次執行，ConvRot 每組重算、atomic rowmax）；gemm 44.5 vs 預期 ~34（fc2 M=64 28.4 ms 佔大頭）。
- **WI/SLM 實測**（tile plan 行）：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=1792 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072`。**全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap）。冇 out-of-resources、冇 launch fail。**
- **冇 retry、冇第二 run、冇其他 shape**（依規則：只 run 一次；gate PASS 後停止）。

### 4.5 monitor（`runs/minharness_mlp_R64_p70_fast/mon.log` md5 3d2c755b…；0.5 s 迴圈、4 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB | GPU power W | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 08:57:23.5 | 0 | 0 | 228 | avg 58–59 | 43 | — |
| 08:57:24.1 | 0 | 0 | 482（H2D） | 57–59 | 43 | — |
| 08:57:24.8 | **38** | **38** | **855** | avg 82（min 74, **max 89**） | 44 | 2800 |
| 08:57:25.3 | 0 | 0 | 228 | 59 | 43 | — |

- **VRAM peak 855 MiB** ≪ 28 GiB target；gate after 讀數 228（收尾即回 idle）；host MemAvailable **min 28,691 MiB**（host_mem.log 761cb100…；5 samples；baseline 29,109、收尾 28,919）→ headroom 充足；power peak 89 W；temp peak 44 °C；freq 2800 MHz；util peak 38%（run 短 1.1 s，取樣只捉到中途）。

### 4.6 health（跑後 gate.log after 08:57:25Z；手動 08:58:08Z）

- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p70 procs=0；GPU util 0%、mem **228 MiB**、power 59–60 W、temp 43 °C、uptime 4:03–4:04（同 12:54 開機，無 reboot/poweroff）、xpu-smi ps No data；`/tmp/xuan-xpu-p70` 保留（src b1e3ed94…、native 8d629b1d…、preflight 5da5f033…、tests/test_fast_epi_p70）；`/tmp/xuan-xpu-p69`（src 8d561804…）、`/tmp/xuan-xpu-p68c`（src c84c73df…）、`/tmp/xuan-xpu-p68b`（native 52261474…）、`/tmp/xuan-xpu-p67`（src c565fe4d…）、`/tmp/xuan-xpu-p68` 未變。
- **無事故、無 retry、無第二 run/shape。**

---

## 5. 分析（實測意味住咩）

1. **fast epilogue 數值正確（GPU 首次驗證）**：p70 = p68c fast epilogue + p69 cap 塊；parity 逐位同 p67/p68/p69（KV q/k/v、MLP delta 全部同值）；gate failures=0；ALLROWS finite 全 1；冇 launch fail / out-of-resources。→ **`sw_temp` global f32 + `groupbuf[g]` 1,024 B/WG SLM 設計喺 B70 GPU 上數值正確**。
2. **timing 收益：MLP −27.1%（386.6 → 282.0 ms）、KV 不變（237.8 → 237.8 ms）**。MLP 減幅主要來自：(a) 1 tile（1 prologue + 1 epilogue + 2 GEMM 取代 32/32/64）→ launches 128→4；(b) epilogue per-row 4.21→3.40 ms（−19%）；(c) prologue 70.055→18.985（−72.9%）。
3. **但 epilogue 217.5 ms（77% wall）仍是最大項**：fast kernel 只改「row 存哪裡」（global sw_temp 取代 ffn-sized SLM），**冇改 kernel 內 lane0 串行**——ConvRot butterfly 由 `lid==0` 做 O(g log g) 逐元素（g=256 → 2,048+ 次運算/組 × 56 組/row × 64 rows 串行），rowmax 由 lane0 掃 ffn=14,336；SwiGLU 256 WI 並行但 64 rows × 256 WI 全部 16,384 WI 一齊行 → 每 row 3.40 ms 中大部分仍係 lane0 串行時間。**→ 下一步一定要 WG 並行化 ConvRot butterfly（256 WI / row，log2(g)=8 stages + group_barrier）同 rowmax（WG/sub-group reduce）**。
4. **GEMM 冷啟 M=64：fc1 16.161 + fc2 28.377 = 44.538 ms（2 misses、0 hits）**——今次只有 1 tile，所以只有 1 個 M=64 primitive；fc2 M=64 28.377 ms 比 p69 fc2 M=2 miss 17.135 ms 高 11.2 ms（M 大 × K=14336/N=5376，oneDNN 首次 JIT/執行成本更大）。warm-up（一次唔計 timing 的 warm call）或固定 M key 可省最多 ~44.5 ms。
5. **prologue 18.985 ms / 64 rows**（SLM 131,072 B = cap 剛好，0 餘量；成功 launch）：p69 prologue 2.189 ms/2 rows = 1.10 ms/row；p70 18.985/64 = 0.297 ms/row（−73% per row，因為 64 rows 並行 16,384 WI 一次執行，攤薄）；但 64 rows × 2,048 B = cap → 唔可以再大 rt（天然上限）。**KV prologue 102.356 ms（32 rows/tile × 2 tiles）冇變**：KV 用 compact prologue（2,048 B/WG），per-row 1.60 ms，仍係 lane0 串行。
6. **KV 115 ms RoPE 不變**：`launch_qk_rmsnorm_rope_gather_tile` 每 WI（1 row,1 head）做 2×128 迴圈（q/k）＋ rmsnorm＋ rope；WI 1,792/launch 但時間唔隨 tile 數變 → kernel 內 work 主導，要改 kernel（head_dim 內多 WI / 移除 double）。
7. **風險/限制**：(a) 一次 run、冇 warm/cold 分開量（冷啟已包喺內）；(b) MLP prologue SLM = 131,072 = cap **剛好（0 餘量）** — 成功今次，但若 runtime 有 driver reserve 就會 fail；p69 的 `P69_KV_SLM_CAP=65536` 保守策略今次**冇**套落 MLP（`P69_MLP_SLM_CAP=131072`），所以 MLP rt=64 只會喺 131,072 cap 下成立；想穩陣可 `P69_MLP_SLM_CAP=65536` ⇒ MLP rt=32（2 tiles）——**未試**（本階段只一次 run）；(c) KV R_t=64（exact cap）未試；(d) 只有 1 tile 的 MLP 令 GEMM 0 hits（全部 miss）；(e) `--mlp-blocks 0` 單 call；(f) 速度係單次冷啟 wall，冇重複量平均。
8. **下一步（Phase 71）**：
   - kernel 內 WG 並行化：fast/compact epilogue 的 ConvRot butterfly（256 WI per group，log2(g) stages + barrier）＋ rowmax（WG reduce）；compact/fast prologue 同（ConvRot 每組重算、atomic rowmax → WG reduce）；
   - RoPE kernel 並行化（head_dim 內多 WI / 移除 double）；
   - warm-up / M key（一次 warm primitive 唔計 timing，或固定 M=64 key → 省 ~44.5 ms JIT）；
   - p68b compact + p68c fast 合併：`P68_OPT_TILE` + `P68_OPT_FAST` 組合已可（本階段 fast 隱含 compact prologue；compact epilogue 仍可 `P68_OPT_TILE=1 P68_OPT_FAST=0` 對照）
   - KV R_t=64（exact cap；要加 SLM 餘量測試）或 `P69_MLP_SLM_CAP=65536`（MLP rt=32、2 tiles）
   - fused A/B vs dense/omni；R=8192 p10 end-to-end；attention micro-opt；p50c/d/e；av-vd / video-vae-encode；B18/B19；phase51 patch。

---

## 6. 剩餘（Phase 71）

1. **kernel 內 lane0 並行化**（最優先；p68 §5.2 / p69 §5.4 / 本階段 §5.3）：fast/compact epilogue ConvRot butterfly + rowmax WG 並行；prologue ConvRot/rowmax WG 並行；RoPE kernel 並行化（head_dim 多 WI / float）。
2. **warm-up / M key**：新 M=64 冷啟 JIT 44.5 ms（fc1 16.161 + fc2 28.377；本 run 2 misses 0 hits）；或 dynamic shape；或先 warm 一次 primitive 再量。
3. **p68b compact + p68c fast 合併比較**：本階段 fast（`P68_OPT_FAST=1`）已隱含 compact prologue；`P68_OPT_TILE=1 P68_OPT_FAST=0`（p69）已驗；下一步可測 `P68_OPT_FAST=1 P69_MLP_SLM_CAP=65536`（rt=32、2 tiles、SLM 66,560 B？→ 64,000？要算）或 `P69_MLP_SLM_CAP` 其他值；KV R_t=64（exact cap 131,072 B）未試。
4. **fused A/B vs dense/omni**；**R=8192 p10 end-to-end**（p10 未 wire `P10_USE_FUSED_*`）；**attention micro-opt（NIMNIM old sidecar）**、**p50c/d/e**、**av-vd / video-vae-encode GPU parity**、**B18/B19（owner 項）**、**phase51-integration.patch 對真 tree**。
5. **狀態**：B70 開機（uptime 4:04；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 59–60 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p70` 保留；`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改；worktree `xpu/phase70/patches/`、`samples/p70_minharness/`、`XPU_PORT_PHASE70.md`；**未 commit**。

---

## 7. 說明 / 評述

1. **本階段最重要成果**：p68c fast epilogue（bot-2 設計）**首次上 B70 GPU 並 PASS**（gate failures 0、parity 逐位同 p67/p68/p69、resets/Oops/OOM/zombies 0→0、healthy 3、VRAM 855 MiB、host avail min 28,691 MiB、power 89 W、temp 44 °C、無 retry/無第二 run）；MLP **386.6 → 282.0 ms（−27.1%）**、KV 不變 237.8 ms。
2. **實測 vs p69**：fused_kv 237.791 vs 237.973（−0.08%：prologue +0.4%、gemm +0.5%、RoPE −0.6% → KV 路徑不變，合理）；fused_mlp 281.972 vs 386.637（−27.1%：prologue −72.9%、gemm −4.3%、epilogue −19.3%）。**fast epilogue 有效（1 tile、1 epilogue launch、per-row −19%），但仍遠未達 ms 級**：epilogue 217.5 ms = 77% wall 主因係 lane0 串行 ConvRot butterfly/rowmax（kernel 內並行度唔夠）；prologue SLM 頂 cap（131,072 B）只 1 tile；GEMM 2 misses 44.5 ms（fc2 M=64 冷啟 28.4 ms）。→ **Phase 71 必須改 kernel 內並行化 + warm-up/M key**。
3. **p70 tree 合併**：p69 tree（含 runtime SLM cap 查詢 + `P69_*_SLM_CAP` 預算） + p68c fast epilogue；**最小適配**只係把 p69 cap 三塊套返落 p68c 之上（patch `p70_dit_perf_opt_merge_fast.patch`、`p70_dit_perf_opt_hpp_merge_fast.patch`；patch -p1 dry-run PASS）；未改 kernel 算術/gate/ref/toggles/xpu_i8_gemm/harness。
4. **安全**：全程單 process/queue/handle、timeout INT300+45 grace、VRAM<28 GiB、1 次 run、無 retry、無第二 shape；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap；MLP prologue 131,072 = cap 剛好，成功）；冇 out-of-resources。
5. **限制**：一次 run、冇 warm/cold 分開；`--mlp-blocks 0` 單 call；MLP prologue SLM 頂 cap（0 餘量）；KV R_t=64 未試。
6. **檔案 / 交付**（見 §8）：`XPU_PORT_PHASE70.md`、`xpu/phase70/patches/`（5 個 patch + README）、`samples/p70_minharness/`（tree/scripts/logs/runs/tests/probe）；`/tmp/xuan-xpu-p70` 保留；**未 commit**；未動 p69/p68c/p68b/p68/p67 tree、bot-2/NIMNIM 原檔、owner/系統/容器。

---

## 8. 檔案 / 交付

- **報告**：`XPU_PORT_PHASE70.md`（本檔）。
- **patches（`xpu/phase70/patches/`）**：
  - `p70_dit_perf_opt_merge_fast.patch`（p69 src → p70 src；p68c fast epilogue + p69 cap 塊）
  - `p70_dit_perf_opt_hpp_merge_fast.patch`（p69 hpp → p68c hpp：fast 宣告）
  - `p70_build_minharness_script.patch`、`p70_preflight_script.patch`、`p70_run_minharness_script.patch`
  - `README.md`（phase70 patches 摘要）
- **samples（`samples/p70_minharness/`）**：
  - `tree/dit_perf_opt.cpp`（b1e3ed94…）、`tree/dit_perf_opt.hpp`（3677dad6…）、`tree/xpu_p57_fused_small_test.cpp`（ee648d32…）、`tree/xpu_i8_gemm.cpp`（6bbea47f…）
  - `scripts/p70_build_minharness.sh`、`p70_preflight.sh`、`p70_run_minharness.sh`
  - `logs/preflight_nogpu_R1_p70.log`、`preflight_nogpu_R1_p70_fast.log`、`preflight_rehearse_R64_p70.log`、`preflight_reject_p70.log`、`p70_run_driver_console.log`
  - `runs/minharness_mlp_R64_p70_fast/{harness.log 200db810…, gate.log e589e1f3…, mon.log 3d2c755b…, host_mem.log 761cb100…, env_snapshot.txt 464c1905…, rc.txt ccbcc4e4…, wall.txt 0c2806fb…}`
  - `tests/test_fast_epi.cpp`（p68c 同款；CPU parity 0 mismatch R=1/2）
  - `probe/devinfo.cpp`（p69 的 SLM cap probe，未改，供參）
- **B70 tmp**：`/tmp/xuan-xpu-p70`（src b1e3ed94…、hpp 3677dad6…、native 8d629b1d…、preflight 5da5f033…、tests/test_fast_epi_p70 dae2cee5…、logs/、runs/minharness_mlp_R64_p70_fast/、p70_*.sh、src/dit_perf_opt.p69.cpp 備份）保留；`/tmp/xuan-xpu-p69`、`/tmp/xuan-xpu-p68c`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改；`/tmp/xuan-xpu-p70c`（p68c 副本，本階段建立，可保留/清理）。
- **未 commit**（worktree 只加 `XPU_PORT_PHASE70.md`、`xpu/phase70/`、`samples/p70_minharness/`）。
