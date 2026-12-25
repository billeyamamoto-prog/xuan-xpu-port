# XPU 第五十九階段：修 KV-only audit 一行 → rebuild → ASan 預檢 → 單次 native KV-only R=1 run → **fused KV parity gate FAIL（rc=1；relL2 0.79/0.78/1.08；3 launches、249 ms；無 reset、無事故）**

日期：2026-12-25（CST 11:37–11:43；UTC 03:37–03:43）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p59`（**保留**）· `/tmp/xuan-xpu-p58`、`/tmp/xuan-xpu-p57`、`/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52` 未改 · bot-2 / NIMNIM 原檔未改 · 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、dnnl 2026.1.1、g++ 13.3.0。B70 SSH OK。

> **本階段結論**：在 `/tmp/xuan-xpu-p59`（p58 樹 `cp -a`）套一行 fix `p59_harness_kvonly_audit_fix.patch`（`dev_ok(d_delta)` → `(!cc.run_mlp || dev_ok(d_delta))`，另加一個 run_mlp 一致性 assert；`dit_perf_opt.cpp` / `.hpp` / patch 其餘全部未改），rebuild native + ASan 兩個 binary（皆 rc=0、0 errors、10 個既有 `get_pointer` deprecation warnings；native 0 ASan symbols、0 DeviceSanitizer 字串、ldd 無 libasan），ASan `--no-gpu` preflight **rc=0、wall 1.2736 s**（ref_kv 153.4 ms / ref_mlp 306.9 ms、gate failures=0），然後做**唯一一次** native KV-only R=1 run（`minharness_kv_p59`，`timeout -k 45 --signal=INT 150`、單 process/queue/handle、無 ASan、無 model 載入）。
> **該次 run：rc=1、wall 0.7357 s（≤5 s 預期內）——pointer audit 過了（`pointer audit OK`），`fused_kv device` 真正執行完（`fused_kv ok=1 err='' launches=3 wall_ms=249.103`），D2H + compare 完成，但三個 parity gate 全部 FAIL**：KV q relL2 **7.907533e-01** (maxabs 3.960938, cos 0.68493509)、KV k relL2 **7.785792e-01** (maxabs 2.978638, cos 0.69628453)、KV v relL2 **1.080445e+00** (maxabs 4.867188, cos 0.00777011)，three finite=1、n=7168/458752/458752、gate 3e-3 → `SUMMARY: gate failures=3`。即 **device kernel 可跑、finite、無 fault，但輸出與 host reference 不一致**（miss rate ~79% relL2；V cos≈0 → 幾乎 uncorrelated）。
> **無事故**：resets **3→3**、Oops 0、OOM 2、zombies 0、owner healthy 3、GPU util 0%（mon 樣本 0；唯一樣本在 run 開始前/後）、VRAM peak **293 MiB**（mon 唯一樣本；before/after 皆 228 MiB）、host MemAvailable 29,967 → 29,942 MiB（mon 樣本 29,981；之後 30,010）、xpu-smi ps No data、uptime 連續無 reboot、dmesg 最後仍是 p57 的 `238068.758493 ccs` reset（無新條目）。依安全規則「parity gate FAIL → 立即停手、不 retry」→ **已立即停手：未重試、未跑第二次、未跑 MLP、未跑 `--suite`**。B70 保持開機、GPU idle、owner healthy。
> **下一步（Phase 60）**：**先靜態分析 kernel-1/2/3 語義（唔可以只靠再跑 GPU）**：本階段數字指向 device 路徑的**系統性語義差**（尤其 V relL2≈1.08、cos 0.008 → 完全唔相關，與「同一個 vrow[d] C1 修好就應該 V 對」矛盾）——頭號嫌疑：(a) `/tmp/xuan-xpu-p59/src/dit_perf_opt.cpp` 的 3 個 wired device kernel（prologue/GEMM/rope）與 host `ref_kv_projection` 的 bf16/f32 中間 rounding、convrot/sin/cos 次序、`w.qn/kn` indexing、或 rope `dims>=kRotDim` 之外的 dims 寫入（host ref 在 `d in [half_rot, kRotDim)` 不寫 → 但 `q_out`/`k_out` 已 memset 0 而 device 有寫 → 可能係其中一邊問題）；(b) `fused_kv` 3 launches 的 launch 次序/覆蓋（prologue R WI、gemm 1×21504 WI、rope 1×56 WI）與 scratch 內容（`d_qkv` 是 device `launch_fused_qkv_gemm_tile` 寫的 bf16、`d_qscale` 值）→ **建議喺 host 側或 device 側加 stage-level dump（prologue qi8/qscale、qkv bf16、rope 前的 q/k/v）逐 stage 對照 ref，而唔係直接再跑一次 blind**；(c) 確認 host `ref_kv_projection` 與 validated tela 的對照（latter 係 oracle）；(d) 若 device 有明顯 bug（如 prologue 的 `row_max`/quant scale、convrot 次序、or `mr` indexing 等），修咗再做**新一輪單次** KV run；(e) KV pass 後才做 MLP kernel-4 per-row/timing/chunk_rows。詳見 §4–§6。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p59 tree** | `/tmp/xuan-xpu-p59/`（由 `/tmp/xuan-xpu-p58` `cp -a`，移除 copy 過來的舊 `runs/minharness_kv`；`$R` 改為 `/tmp/xuan-xpu-p59`）。`src/dit_perf_opt.cpp` = `601616a1dbe2533b621c5cd59898506c`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp` = `3212ccb28f28671ac3e235ef2b6df0a0`（**未改**，與 p57/p58 同）；`src/xpu_p57_fused_small_test.cpp` = p58 harness + p59 patch → **md5 `c96ff46acded368c629f35a8b43febad`**；`patches/`（p57-minharness、p57-kernel-body-fixes-vs-original、**p59_harness_kvonly_audit_fix.patch md5 `928c17fb2cd447107d1ced9dcab71ac0`**）；`bin/xpu_p59_minharness_{native,preflight}`；`logs/`；`runs/minharness_kv_p59/`；`p59_build_minharness.sh`；`p59_run_minharness.sh`。`/tmp/xuan-xpu-p58`、`p57` 保持原樣未改。 |
| **audit fix（唯一 code 改動）** | `patches/p59_harness_kvonly_audit_fix.patch`：`src/xpu_p57_fused_small_test.cpp` audit 行 `dev_ok(d_delta)` → `(!cc.run_mlp || dev_ok(d_delta))`（與同處 wfc1/wfc2 audit 對稱），並加註解 + 一個 assert（`cc.run_mlp` 時 `d_dlw.wfc1.weight/scale`、`wfc2.weight/scale`、`d_delta` 必須非空）。`patch --dry-run -p1 --fuzz=0` → checking file；`patch -p1 --fuzz=0` → **rc=0**。同一次檢查其它 KV-only MLP-related 項：`d_dlw.wfc1/wfc2` audit 已有 `(!cc.run_mlp || …)`；`d_sfc1/d_sfc2` 未在 audit（非 wrapper 需要）；`d_delta` memset 已 `if (d_delta)`；`d_dlw` 的 `wfc1/wfc2` 行數在 KV-only 設 0（`{nullptr,nullptr,0,0}`）→ KV-only `launch_fused_kv_projection` 只讀 `wqkv/n1/qn/kn`（見 §2.2）。無其它 false positive。 |
| **build flags / rc** | 同 p58：ASan preflight `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p59_minharness_preflight` → **rc=0、0 errors、10 warnings**（全 `dit_perf_opt.cpp: 'get_pointer' is deprecated … use get_multi_ptr()`）。Native 同命令去掉 sanitizer、`-O2 -g` → **rc=0、0 errors、10 warnings**。script wall 11.96 s。log `samples/p59_minharness/logs/minharness_{preflight,native}_build.log`（各 10,282 bytes）。 |
| **native = 真 native（非 ASan）** | `nm -D … native | grep -ci asan` = **0**；`nm … | grep -ci __asan` = **0**；`strings … | grep -ci DeviceSanitizer` = **0**；`ldd` 無 libasan（只有 libsycl.9/libstdc++/libm/libgcc_s/libc/libdl/libpthread）。preflight：`nm … | grep -ci __asan` = **688**、`nm -D | grep -ci asan` = **179**。device path 拒絕 ASan build 守門在 harness 源碼未改（`g_asan_build` → REFUSING → rc=6）；本階段未再跑 ASan binary 的 `--R 1`（p58 已驗證 rc=6、不建 queue）。 |
| **md5** | native `0a13c42ac779b1bf66feb9206e62e6de`；preflight `b763528a0d550dea6c8218ac98cff7f2`；harness src `c96ff46a…`；`dit_perf_opt.cpp` `601616a1…`；hpp `3212ccb2…`；patch files：p57-minharness `8a2f43d8…`、p57-kernel-body-fixes `6019fbeb…`、p59 audit fix `928c17fb…`。 |
| **ASan --no-gpu preflight** | `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p59_minharness_preflight --no-gpu` → **rc=0、wall 1.273588 s**（budget 60 s）。`[STAGE] ref_kv host END 153.4 ms`（`ref_kv(h_dlw) ok=1 err='' host_ms=153.373`）、`[STAGE] ref_mlp host END 306.9 ms`（`ref_mlp(h_dlw) ok=1 err='' host_ms=306.909`）、`[no-gpu] host references ran on host-only data; no device pointer handed to host`、`SUMMARY: gate failures=0`。無 ASan error/warning。log `samples/p59_minharness/logs/preflight_nogpu.log`。 |
| **B70 baseline（run 前）** | 03:40:47Z gate：`engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`、GPU util **0%**、GPU mem 228 MiB（但 03:40:47Z 第一次 xpu-smi 見到 `avg 322, min 228, max 415, current 415` → 3 秒後再查係 228/228/228/228、xpu-smi ps No data → 短暫 idle 波動，非本 process；見 §3.1）、`avail_mib=29803`（gate 前）/ 29967（gate before）、uptime 2d19:00（up since Dec 22 16:40、無 reboot）、無殘留 xpu_p5*/probe/timeout process（只有 kprobe-optimizer）。 |
| **單次 native KV-only R=1 run（`minharness_kv_p59`）** | `p59_run_minharness.sh minharness_kv_p59 150`：`timeout -k 45 --signal=INT 150 ./bin/xpu_p59_minharness_native --R 1`（單 process / 單 queue / 單 handle；無 ASAN_OPTIONS；`SYCL_PI_LEVEL0_TRACING=0`；2 s xpu-smi + 2 s host-mem monitor；before/after `gate.log`）。**rc=1、wall 0.735722 s**（≤5 s 預期、<<150 s timeout）。**pointer audit OK**；`fused_kv ok=1 err='' launches=3 wall_ms=249.103`（`fused_kv device` stage 60000 ms budget、249.1 ms 完成）；D2H 0.3 ms、compare 1.3 ms；**KV q/k/v 全部 gate FAIL**（見下）；`SUMMARY: gate failures=3`。 |
| **KV 數字（fused vs host ref）** | **KV q** relL2 **7.907533e-01** maxabs 3.960938e+00 cos 0.68493509 finite=1 n=7168 gate=**FAIL**；**KV k** relL2 **7.785792e-01** maxabs 2.978638e+00 cos 0.69628453 finite=1 n=458752 gate=**FAIL**；**KV v** relL2 **1.080445e+00** maxabs 4.867188e+00 cos 0.00777011 finite=1 n=458752 gate=**FAIL**。`RESULT R=1 [KV-ONLY]: kv[q k v] relL2 7.907533e-01 7.785792e-01 1.080445e+00 | model wall kv=249.1ms ref_kv=23.2ms | finite q=1 k=1 v=1`。 |
| **run 時 GPU/VRAM/host RAM** | mon 只有 **1 個樣本**（03:41:07.912Z–03:41:08.123Z，即 run 開始前一刻）：GPU util 0%、GPU mem 293 MiB（avg/min/max 293）、power 59–61 W、freq 1200 MHz；**peak VRAM 293 MiB**（<<28 GiB）；after gate 228 MiB / 0%。host mem mon 1 樣本 host_mem.log `avail_mib 29981`（`1798170067.84`），gate before 29967 → after 29942 MiB（-25 MiB），收尾 30,010 MiB。無壓力。 |
| **事故/停止** | **無 incident**：resets **3→3**、Oops **0→0**、OOM **2→2**、zombies **0→0**、healthy **3→3**、uptime 連續（無 reboot）、無 segfault、無 dmesg 新條目（最後仍是 `238068.758493 ccs` reset）。run rc=1（parity gate FAIL）→ 依規則**立即停手、未重試、未再開任何 GPU job**；B70 保持開機、GPU idle、owner healthy。 |
| **收尾狀態（run 後）** | 03:42:46Z：resets **3**、oops **0**、oom **2**、zombies **0**、healthy **3**、uptime **2d19:02**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、MemAvailable **30,010 MiB**、無殘留 xpu_p5*/probe/timeout process。**`/tmp/xuan-xpu-p59` 保留**（含 `runs/minharness_kv_p59/`、`runs_driver_p59.out`、`bin/`、`logs/`、`patches/`、`p59_*.sh`）；`/tmp/xuan-xpu-p58`、`/tmp/xuan-xpu-p57` 保留。**未 commit**。 |
| **fused parity** | **已量測，FAIL**（上面數字）。KV device 路徑能跑完（3 launches、249 ms、finite），但輸出唔係 host ref 的近似（q/k ~0.79 relL2、cos ~0.69；v relL2 1.08、cos 0.008）。**MLP 未量測**（本階段只做 KV-only；依任務「不要跑 MLP/full cell」）。 |
| **剩餘（Phase 60）** | **先靜態分析 device kernel-1/2/3 語義（唔好盲再跑）**：用 present 的 `dit_perf_opt.cpp` 逐 stage 比對 host `ref_kv_projection`（prologue: RMSNorm+AdaLN+ConvRot+quant；GEMM: int8×int8→bf16；rope/rmsnorm/gather: qn/kn、split-half RoPE、vscale、`d>=kRotDim` 邊界）；強烈嫌疑：device kernel 3 在中間 bf16 rounding（`__hip_bfloat16` qkv 已是 bf16，host ref 係 f32→rope→f16）、`d>=kRotDim` 區域（host ref 在 `[half_rot, kRotDim)` 唔寫 q/k → 0；device 寫咗?）；device prologue 的 `row_max` 係 quant 前係 quant 後（現 code `row_max` 係 RMSNorm+AdaLN 後、convrot 前 → 同 host ref 一致? 要再核）、convrot group/次序、`qscale` 值；GEMM `qkv_out` bf16 truncation vs host f32；rope kernel 的 `qkv` 係 device bf16 vs host `qkv_f32` f32（係已知 bf16 中間差）。建議：加 stage-level debug dump（qi8/qscale/qkv_f32/qkv_bf16/q_out/k_out/v_out）喺 B70 CPU（或小 R，R=1）逐 stage 對，先量化邊個 stage 引入主要誤差；修咗再做**新一輪單次** KV run（新 tag、同安全設定、INT+45 s grace）。KV pass 後才諗 MLP kernel-4 per-row/timing/chunk_rows。詳見 §4–§5。 |

---

## 1. 背景 / 本階段目標（item 197）

- 主人方向：繼續 B70 GPU 對 MiniMax-H3 的仿 tela 優化；reset baseline 3、健康（SSH OK、GPU idle 228 MiB、0 zombie、owner healthy 3、Oops 0、無 reboot）。
- Phase 58 partial：p58 樹 /tmp/xuan-xpu-p58 已套 NIMNIM `p57-minharness.patch`；C1/C4/C5 fixes 已在 p57 樹；native+ASan build rc=0；ASan `--no-gpu` preflight rc=0（1.29 s、ref_kv 153.9 ms、ref_mlp 307.3 ms、gate failures=0）；但單次 native KV-only R=1 run rc=4 wall 0.4975 s：**在 `fused_kv device` 開始前被 pointer audit 擋住**——patch 將 `d_delta` 在 KV-only case 設 nullptr，但 audit 仍 `dev_ok(d_delta)`（`is_dev_ptr(nullptr)=false`）。全程無 kernel launch、無事故、已停手未重試。
- 本階段（照任務）：(1) `/tmp/xuan-xpu-p58` copy → `/tmp/xuan-xpu-p59`，修 KV-only audit 一行 + 檢查其它 KV-only MLP-related audit，不改其他路徑/語義；(2) rebuild native+ASan（記錄 rc/errors/warnings/md5；確認 native 無 ASan）；(3) ASan `--no-gpu` preflight（≤60 s，期望 rc=0）；(4) **唯一一次** native KV-only R=1 GPU run（新 tag；INT 優先+45 s kill grace；預期 ≤5 s；VRAM<28 GiB；host RAM headroom；單 process/queue/handle；先 baseline gate）；fail → 立即停手、不 retry、保存 partial；(5) 收尾 health；(6) 文件 `XPU_PORT_PHASE59.md`、patches `xpu/phase59/patches/`、logs/results `samples/p59_minharness/`；不 commit。

---

## 2. 工作樹 / audit fix / build / preflight

### 2.1 `/tmp/xuan-xpu-p59` 內容（B70，保留）

- 由 `/tmp/xuan-xpu-p58` `cp -a`（p58 樹 = p57 樹 + minharness patch；`runs/minharness_kv` 已從 copy 移除，避免混淆；`bin/xpu_p57_fused_small_test_preflight` 舊 binary 仍在 copy，本階段未用）。
- `src/dit_perf_opt.cpp`（md5 `601616a1dbe2533b621c5cd59898506c`；**未改**）、`include/xpu_dit_perf_opt/dit_perf_opt.hpp`（md5 `3212ccb28f28671ac3e235ef2b6df0a0`；**未改**）。
- `src/xpu_p57_fused_small_test.cpp` → 套 `p59_harness_kvonly_audit_fix.patch` 後 **md5 `c96ff46acded368c629f35a8b43febad`**（原 p58 md5 `ab428fb1…` 未改，仍在 `/tmp/xuan-xpu-p58`）。`src/xpu_p58_minharness_test.cpp` 留喺 copy（舊 md5 `ab428fb1…`，不變；build 用 `xpu_p57_fused_small_test.cpp`，同 p58 慣例）。
- `patches/{p57-minharness.patch, p57-kernel-body-fixes-vs-original.patch, p59_harness_kvonly_audit_fix.patch}`（前二 md5 與 NIMNIM 原檔同：`8a2f43d8…`、`6019fbeb…`；第三為本階段新 patch `928c17fb…`）。
- `bin/xpu_p59_minharness_native`（md5 `0a13c42ac779b1bf66feb9206e62e6de`、`-O2 -g -fsycl` 無 sanitizer）；`bin/xpu_p59_minharness_preflight`（md5 `b763528a0d550dea6c8218ac98cff7f2`、ASan `-fsanitize=address -O0 -g`）。
- `logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}`；`runs/minharness_kv_p59/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`；`runs_driver_p59.out`；`p59_build_minharness.sh`；`p59_run_minharness.sh`。
- 未改 `/tmp/xuan-xpu-p58`、`/tmp/xuan-xpu-p57`、`/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52`、bot-2、NIMNIM 原檔；未改 owner venv／`~/h3-intel`／系統套件／模型；未 commit。

### 2.2 audit fix（唯一 code 改動）與其它 KV-only audit 檢查

Patch `xpu/phase59/patches/p59_harness_kvonly_audit_fix.patch`（`diff -u`；一行 + 註解 + assert）：

```diff
--- a/src/xpu_p57_fused_small_test.cpp
+++ b/src/xpu_p57_fused_small_test.cpp
@@ -349,10 +349,19 @@
                            dev_ok(d_dlw.wfc2.weight) && dev_ok(d_dlw.wfc2.scale))))) {
         std::printf("FATAL: device-wrapper DitLayerWeights contains a non-device pointer\n"); bad = true;
     }
+    // P59 FIX: d_delta is allocated ONLY for the MLP stage (KV-only keeps it
+    // nullptr, see above); audit it only when it is actually allocated, the
+    // same guard shape as the wfc1/wfc2 audit just above.  The KV-only
+    // wrapper launch_fused_kv_projection never receives d_delta.
     if (!(dev_ok(d_x) && dev_ok(d_shift) && dev_ok(d_scale) && dev_ok(d_mod) && dev_ok(d_cos) && dev_ok(d_sin) &&
-          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && dev_ok(d_delta))) {
+          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && (!cc.run_mlp || dev_ok(d_delta)))) {
         std::printf("FATAL: device-wrapper input is not device USM\n"); bad = true;
     }
+    // P59: consistency assert for the conditional allocations (no behavior
+    // change): wfc1/wfc2/sfc1/sfc2/d_delta are all-or-nothing with run_mlp.
+    if (cc.run_mlp && !(d_dlw.wfc1.weight && d_dlw.wfc1.scale && d_dlw.wfc2.weight && d_dlw.wfc2.scale && d_delta)) {
+        std::printf("FATAL: run_mlp set but an MLP-only device buffer is missing\n"); bad = true;
+    }
     if (bad) return 4;
     std::printf("pointer audit OK: host dlw=%p device dlw=%p (disjoint; host->ref, device->wrapper)\n",
                 (void*)&h_dlw, (void*)&d_dlw);
```

- `patch --dry-run -p1 --fuzz=0` → checking；`patch -p1 --fuzz=0` → rc=0（cwd=`/tmp/xuan-xpu-p59`，target `src/xpu_p57_fused_small_test.cpp`）。
- **其它 KV-only MLP-related audit / 緩衝檢查（逐項核對，無 false positive；未改）**：
  - `d_dlw.wfc1/wfc2` DitLayerWeights audit：已 `(!cc.run_mlp || (dev_ok(d_dlw.wfc1.weight) && dev_ok(d_dlw.wfc1.scale) && dev_ok(d_dlw.wfc2.weight) && dev_ok(d_dlw.wfc2.scale)))`（line ~347–349；KV-only 整段跳過）。
  - `d_wfc1/d_wfc2/d_sfc1/d_sfc2`：KV-only 為 nullptr；只在 MLP 路徑（`run_mlp` 才走到）與 MLP-only 的 `sycl::free` 用；**不在 KV-only audit**（正確）。
  - `d_delta`：KV-only 為 nullptr；`device memsets` 用 `if (d_delta)` 包住；KV-only 路徑 `if (!cc.run_mlp) { … return 0; }` 之前唔會再掂 d_delta；MLP 路徑（`run_mlp`）一定有 alloc（現在由新 assert 再守）。KV-only 唔會呼叫 `launch_fused_mlp_swiglu(q, …, d_delta, …)`。
  - `launch_fused_kv_projection` 本身只讀 `w.n1/qn/kn/wqkv.weight/wqkv.scale`（見 `dit_perf_opt.cpp` line 778、797；`wfc1/wfc2` 唔讀）→ KV-only `d_dlw` 的 `wfc1/wfc2` 行數為 0、ptr nullptr 係 OK。
  - `host_ref_bad_ptr`（host reference 的 host array）同 `d_dlw`/`d_delta` 無關；`mr<0`、`row_offset` 等冇 audit false positive。
  - 其餘 audit 項（d_x, d_shift, d_scale, d_mod, d_cos, d_sin, d_q, d_k, d_v；d_dlw.wqkv/n1/n2/qn/kn）KV-only 全部非 null、device USM → 全部 pass（今次 run 印到 `pointer audit OK`）。
- 未改 `dit_perf_opt.cpp` / `.hpp` / 其他 harness 路徑（除以上 audit 行 + assert + 註解）；未改任何 MUL/WI cap/預算/比較 gate（3e-3）/輸出格式。

### 2.3 build（icpx）與 md5

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" -o "$R/bin/xpu_p59_minharness_preflight"` → **rc=0、0 errors、10 warnings**（全部 `dit_perf_opt.cpp: 'get_pointer' is deprecated: local_accessor::get_pointer() is deprecated, please use get_multi_ptr() [-Wdeprecated-declarations]`；harness 0 warning）。log `logs/minharness_preflight_build.log`（10,282 bytes）。 |
| native build | 同命令移除 `-fsanitize=address -O0 -fno-omit-frame-pointer`，改 `-O2 -g`，`-o "$R/bin/xpu_p59_minharness_native"` → **rc=0、0 errors、10 warnings**（同款）。log `logs/minharness_native_build.log`（10,282 bytes）。script `p59_build_minharness.sh`（= p58 版改 `R=/tmp/xuan-xpu-p59`、輸出 `xpu_p59_minharness_{preflight,native}`，另加一行 warnings count）wall 11.96 s。 |
| 工具鏈 | `icpx` 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5 | native `0a13c42ac779b1bf66feb9206e62e6de`；preflight `b763528a0d550dea6c8218ac98cff7f2`；`src/xpu_p57_fused_small_test.cpp` `c96ff46a…`；`src/dit_perf_opt.cpp` `601616a1…`；hpp `3212ccb2…`；patches `8a2f43d8…` / `6019fbeb…` / `928c17fb…`。 |
| 模式確認（native 非 ASan） | native：`nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**、`strings … | grep -ci DeviceSanitizer` = **0**、`ldd` 無 libasan（libsycl.so.9 / libstdc++ / libm / libgcc_s / libc / libdl / libpthread）。preflight：`nm … | grep -ci __asan` = **688**、`nm -D | grep -ci asan` = **179**。 |
| device path 拒絕 ASan build | 守門源碼未改（`g_asan_build` → print `REFUSING device run under AddressSanitizer…` → return 6，在 `static sycl::queue q` 之前）。本階段未再跑 ASan `--R 1`（p58 已驗證 rc=6、不建 queue、不碰 GPU）；ASan binary 只用 `--no-gpu`。 |

### 2.4 ASan `--no-gpu` preflight（runtime；timeout ≤60 s）

命令：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p59_minharness_preflight --no-gpu`（單 process；B70 CPU；無 queue/無 device）。

```
rc=0 wall=1.273588328
[harness] asan_build=1 no_gpu=1 run_mlp=0 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 153.4 ms
ref_kv(h_dlw) ok=1 err='' host_ms=153.373
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 306.9 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=306.909
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```

- 結論：ASan binary `--no-gpu` 走真 host `ref_kv_projection` / `ref_mlp_swiglu`；**rc=0、無 ASan error、無 warning**；與 p58 數字一致（153.4/306.9 vs 153.9/307.3 ms）。log `samples/p59_minharness/logs/preflight_nogpu.log`（539 bytes）。host-ref 路徑 OK → 可進 GPU（GPU 必須用 native binary）。

---

## 3. 單次 native KV-only R=1 run（B70 GPU）

### 3.1 run 前 health baseline

- 03:40:47Z（`gate.log` 之前的 gate 快照不在 gate.log 內，係 shell 直接查）：`engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1；另 artex-gateway/artex/juice-shop Up）、`avail_mib=29803`、uptime 2d19:00（up since 2026-12-22 16:40、無 reboot）；**GPU 記憶體第一次查為 `avg 322, min 228, max 415, current 415`（util 0%）** → 3 秒後再查 `avg 228, min 228, max 228, current 228`、`xpu-smi ps` No data；判斷係短暫 idle 波動（無任何 xpu_p5*/dit_perf/probe process；只有 kprobe-optimizer）→ 非本工作造成；之後 gate before（03:41:07Z）228 MiB / 0%。
- gate.log before（03:41:07Z）：`engine_resets=3, oops=0, oom=2, zombies=0, healthy=3, avail_mib=29967, GPU util 0%, GPU mem 228 MiB, xpu-smi ps nodata=1`。

### 3.2 run 設定（`p59_run_minharness.sh minharness_kv_p59 150`）

- 單一 process：`timeout -k 45 --signal=INT 150 ./bin/xpu_p59_minharness_native --R 1`（**native binary**、**KV-only**（無 `--mlp`）、**R=1**、無 `--suite`）；`SYCL_PI_LEVEL0_TRACING=0`；**無 ASAN_OPTIONS**。
- 單一 queue（`static sycl::queue q`）、單一 handle；無其他 GPU/容器並行；不載模型權重（synthetic data；KV-only 跳過 fc1/fc2 231 MB H2D，只 copy wqkv 115.6 MB 級）。
- 監控：2 s `sudo -n xpu-smi stats -d 0`（`mon.log`）＋ 2 s `/proc/meminfo MemAvailable`（`host_mem.log`）；before/after gate snapshot（`gate.log`）；`env_snapshot.txt`。
- timeout 設計：INT 先、KILL 只在 +45 s grace（harness SIGINT handler 會 `q->wait()` 後 exit 130；over-budget 則 exit 5）。預期 wall ≤5 s（150 s = 30× margin）。
- 規則：任何 segfault/timeout/reset(3→4)/Oops/SSH hang → 立即停手、保存 partial、不再重試。parity gate FAIL → 記錄數字、停手、不 retry。

### 3.3 結果

| 項目 | 值 |
|---|---|
| rc | **1**（harness `main` 回 `g_fail ? 1 : …`；`SUMMARY: gate failures=3` = 3 個 KV parity gate FAIL；唔係 rc=3/4 的 wrapper/audit error） |
| wall | **0.735722 s**（≤5 s 預期、<<150 s timeout） |
| harness.log | 見下（unbuffered、1,340 bytes、全 stage 即時出現） |
| stage 進度 | `ref_kv host` 23.2 ms（`ref_kv(h_dlw) ok=1 err='' host_ms=23.188`）→ H2D copies 14.3 ms → device memsets 0.8 ms → **`pointer audit OK: host dlw=0x7ffefc23dfa8 device dlw=0x7ffefc23dd00 (disjoint; host->ref, device->wrapper)`** → **`fused_kv device` 249.1 ms（`fused_kv ok=1 err='' launches=3 wall_ms=249.103`）** → D2H q/k/v 0.3 ms → compare KV 1.3 ms → gates FAIL → RESULT KV-ONLY → return 1 |
| device kernel launch | **3 launches**（prologue 1 WI、qkv GEMM 1×21,504 WI、rope gather 56 WI；per `launch_fused_kv_projection` `kernel_launches=3`）；無 MLP launch、無 suite |
| GPU util/VRAM | mon 1 樣本（run 開始前一刻）：util **0%**、VRAM **293 MiB**（avg/min/max 293）、power 59–61 W、1200 MHz；**peak 293 MiB**（<<28 GiB）。after gate：util 0%、VRAM 228 MiB、xpu-smi ps No data。**無 util 100% 觀測**（run 只有 0.74 s，2 s 監控只抽到 1 樣本、且抽樣在 run 前；不是異常，只係 sampling interval > run wall） |
| host RAM | MemAvailable gate before 29,967 → after 29,942 MiB（-25 MiB）；mon 樣本 29,981；收尾 30,010 MiB。無壓力。 |
| segfault / dmesg 新條目 | **無**（dmesg 最後仍係 p57 的 `238068.758493 ccs` reset；無新的 reset/fault/Oops） |
| reset 計數 | **before 3 == after 3**（不變）|

```
[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 23.2 ms
ref_kv(h_dlw) ok=1 err='' host_ms=23.188
[STAGE] H2D copies BEGIN (budget 10000 ms)
[STAGE] H2D copies END 14.3 ms
[STAGE] device memsets BEGIN (budget 2000 ms)
[STAGE] device memsets END 0.8 ms
pointer audit OK: host dlw=0x7ffefc23dfa8 device dlw=0x7ffefc23dd00 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms)
[STAGE] fused_kv device END 249.1 ms
fused_kv ok=1 err='' launches=3 wall_ms=249.103
[STAGE] D2H q/k/v BEGIN (budget 5000 ms)
[STAGE] D2H q/k/v END 0.3 ms
[STAGE] compare KV BEGIN (budget 5000 ms)
[STAGE] compare KV END 1.3 ms
KV q             relL2=7.907533e-01 maxabs=3.960938e+00 cos=0.68493509 finite=1 n=7168 gate=FAIL
KV k             relL2=7.785792e-01 maxabs=2.978638e+00 cos=0.69628453 finite=1 n=458752 gate=FAIL
KV v             relL2=1.080445e+00 maxabs=4.867188e+00 cos=0.00777011 finite=1 n=458752 gate=FAIL
RESULT R=1 [KV-ONLY]: kv[q k v] relL2 7.907533e-01 7.785792e-01 1.080445e+00 | model wall kv=249.1ms ref_kv=23.2ms | finite q=1 k=1 v=1

SUMMARY: gate failures=3
```

`env_snapshot.txt`：`bin=/tmp/xuan-xpu-p59/bin/xpu_p59_minharness_native md5=0a13c42ac779b1bf66feb9206e62e6de`、`src md5=c96ff46a…`、`module md5=601616a1…`、`hpp md5=3212ccb2…`、`ASAN_OPTIONS=<unset>`、`g++ 13.3.0`；`rc.txt` `rc=1`；`wall.txt` `wall_s=.735722036`；`host_mem.log` `1798170067.840107114,avail_mib,29981`（1 樣本）；`mon.log` 1 個 RAW 樣本（393 行 xpu-smi stats，Start 03:41:07.912Z、End 03:41:08.123Z：util 0%、mem 293 MiB、power 61 W、temp 43/44/59 °C、freq 1200 MHz）。

### 3.4 run 後 health（03:41:22Z gate after；03:42:46Z 收尾）

```
03:41:08Z gate after:  engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 avail_mib=29942 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1; RESET_BEFORE=3 RESET_AFTER=3
03:42:46Z: engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 (3 healthy) avail_mib=30010 GPU util 0% GPU mem 228 MiB xpu-smi ps No data
uptime 2d19:02 (no reboot; up since 2026-12-22 16:40)
dmesg 最後 3 條 reset 仍係 171526.799 bcs、224355.598 bcs、238068.758 ccs；無新 Oops/fault
無殘留 xpu_p5*/timeout/probe/dit_perf process（只有 kprobe-optimizer）
```

### 3.5 停止情況（時間線）

- 03:37–03:39Z：讀 report / 檢查 p58 樹與 source（host: 讀 `XPU_PORT_PHASE58.md`、`p58_minharness.sh`、p58 harness 源碼）。`//tmp/xuan-xpu-p58` 原樣；`/tmp/xuan-xpu-p58 → p59` `cp -a`（移除 copy 的舊 `runs/minharness_kv`）。
- 03:39Z：寫 `p59_harness_kvonly_audit_fix.patch`；B70 上 `patch --dry-run` → `patch -p1 --fuzz=0` rc=0；md5 記錄。
- 03:40Z：`p59_build_minharness.sh` → preflight rc=0 / native rc=0、0 errors、各 10 warnings；nm/strings/ldd 檢查（native 無 ASan）；md5 記錄。
- 03:40Z：ASan `--no-gpu` preflight → rc=0、1.2736 s、gate failures=0。
- 03:40:47Z 與 03:41:07Z：baseline 查（resets=3、oops=0、oom=2、zombies=0、healthy=3、GPU idle 228 MiB、avail ~29.8–30.0 GiB；03:40:47Z 首次 xpu-smi 見 avg 322/max 415 波動 → 3 s 後 228 穩定、無 process）。
- 03:41:07Z–03:41:08Z：`p59_run_minharness.sh minharness_kv_p59 150`（**唯一一次** GPU run）→ **rc=1、wall 0.7357 s**；`pointer audit OK`、`fused_kv ok=1 launches=3 wall_ms=249.1`、KV q/k/v gate FAIL（relL2 0.79 / 0.78 / 1.08；finite=1）；`SUMMARY: gate failures=3`；gate before/after 皆 resets=3 / oops=0 / oom=2 / zomb 0 / healthy 3 / GPU 228 MiB 0%；RESET_BEFORE=3 RESET_AFTER=3。
- 03:41:22Z–03:42:46Z：收尾 health 檢查（同上）；dmesg tail 無新條目；`/tmp/xuan-xpu-p59` 保留。
- **停止**：parity gate FAIL → 依規則立即停手；**未重試、未跑第二次、未跑 MLP / `--suite`**；未 reboot/poweroff；未 commit。B70 保持開機、GPU idle、owner containers healthy。

---

## 4. 說明 / 評述（parity FAIL 的靜態含義）

- **本階段達成了什麼**：(1) p58 → p59 tree；(2) audit fix 一行 + 一致性 assert（唯一 code 改動），其餘 KV-only audit 逐項核過無 false positive；(3) native+ASan rebuild rc=0、0 errors、native 真非 ASan；(4) ASan `--no-gpu` preflight rc=0、1.27 s；(5) **第一次**真行完 `fused_kv device`（3 launches、249 ms、finite、無 fault）並拿到 fused-vs-host-ref 的 KV 數字：**gate FAIL**；(6) 全程無 reset、無 Oops/OOM/zombie、owner healthy 3、GPU idle 228 MiB、無 reboot。
- **點解 FAIL（唔可以當成「再跑一次」就解決）**：今次 rc=1 唔係 timeout、唔係 audit、唔係 kernel fault——係**輸出唔對**：
  - q/k：relL2 ≈ 0.79 / 0.78（~79% 相對誤差、cos ≈ 0.69 / 0.696）→ 有部分相關但係大誤差。
  - **v：relL2 1.08（誤差 > 訊號 norm）、cos 0.0078（幾近 0 相關）、maxabs 4.87** → 唔似 rounding 誤差，似係內容/scale 完全唔同。host ref `v_persistent[orow*inner + h*D + d] = f16(vrow[d]*vscale)`；device kernel 3（C1 已修）`v_out[orow*inner + h*D + d] = f16(vrow[d]*vscale)`，公式一樣 → V 唔相關 = **上游 `d_qi8`/`d_qscale`（prologue）或 `d_qkv`（qkv GEMM）已經唔對**。
  - **靜態已確認一個明確語義差（本階段讀 `dit_perf_opt.cpp` 所得，未經 GPU 驗證；係最大嫌疑）**：`launch_fused_prologue_tile` 的 quant scale 用**錯 max** —— code 在 RMSNorm+AdaLN loop 內計 `row_max = max |rb[c]|`（**ConvRot 之前**），之後才做 ConvRot（`rb[g0+j] = gb[j]*inv_sqrt_g`），再 `sc = row_max/127; nearbyint(rb[c]/sc)`。host `ref_kv_projection` 係 `hadamard_convrot_f32(dst…); rowwise_quant_i8(..., dst, …)`，`rowwise_quant_i8` 係用 **ConvRot 之後**的 `dst` 取 max → `scale = max_after_convrot/127`。Hadamard 係正交旋轉，max 通常會變（~2–4×）→ device 用 ConvRot 前 max（通常較細）→ `sc` 太細 → `nearbyint(rb/sc)` 大量 clamp ±127 → qi8 飽和失真 → q/k/v 全部係錯數據（V 幾乎唔相關：飽和令向量分佈完全唔同）。**修法：ConvRot 完成後才計 row_max / qscale**（把 `row_max` 計算移到 convrot 之後、quant 之前；同 host 對齊）。**注意：未經 GPU 驗證前當作假設、一次只改一個疑點**；可先喺 B70 CPU 用 host scalar replica（照抄 device prologue 邏輯對 ref 的 qi8/qscale）確認。
  - **CPU 數值旁證（Python 快速 replica，唔係 GPU 量測）**：對 uniform 類 input 做同款 butterfly ConvRot(256, 5376)：ConvRot 前 max ≈ 3.7–3.9，ConvRot 後 max ≈ 4.9–5.6（pre/post ≈ 0.70–0.75）；若用 ConvRot 前 max 做 scale，ConvRot 後僅 ~0.3–0.5% 元素飽和（clamp ±127），即 **scale 錯主要令 qi8 數值集體偏大 ~1.4×（唔係全面飽和）→ 與 q/k relL2 ~0.79、cos ~0.69 同級；V cos≈0 就唔單止 scale，可能仲有其他（GEMM/buffer 對位）**。所以 (a) 係差值但**未必單獨解釋 V cos≈0**；Phase 60 要先做 stage-level 對照（prologue qi8/qscale、GEMM qkv、rope 輸出）再落判斷。
  - 其它已核、唔似主因的項：(b) `launch_fused_qkv_gemm_tile` `qkv_out` 係 `__hip_bfloat16`（host ref 係 f32）→ bf16 truncation 細差（~0.4% 級，唔會 79%）；(c) kernel 3 在 `d in [half_rot, kRotDim)` 同 host 一樣唔寫（留 0），`d>=kRotDim` 寫 f16(qv) 同 host，`v_out` 每 d 都寫，`qn/kn` indexing 一致；(d) R=1 無 tile（r0=0），`qscale[r]`/`w_scale[n]` indexing 與 host `gemm_i8_reference` `B[n*K+k]`、`d_wqkv` layout `[qkv, hidden]` row-major 一致；(e) `inv_std` 兩邊都係 double sum + float cast。
  - **不在此階段 blind retry**：依規則 parity FAIL → 停手；下一步係靜態 + 非 GPU 的 stage-level 對照（B70 CPU 的 host replica 或單獨 D2H intermediate），唔好直接再開 GPU run；若要用一次 GPU run 做 stage dump，一樣要單次 / INT+45 s grace / 新 tag。

---

## 5. 剩餘（Phase 60 建議 / 交接）

1. **先靜態 / CPU 驗證 prologue quant-scale 語義差，再修**：已在 §4 找到 `launch_fused_prologue_tile` 用 ConvRot 前 max（`row_max` 在 AdaLN loop 內）而 host ref 用 ConvRot 後 max（`rowwise_quant_i8` 對 `dst`）→ device `qscale` 錯 → qi8 飽和 → q/k/v 全錯的候選根因。Phase 60 開頭：先喺 B70 CPU 用 host scalar replica（或靜態 review）確認呢個差可產生 ~0.79 relL2 / v cos≈0；再改 device kernel 1：ConvRot 完成後才計 row_max / qscale（一行級，同 host 對齊）→ rebuild → **一次**新 tag native KV-only R=1 run（同安全設定、INT+45 s grace、新 tag）；若 V cos 變正常而 q/k 仍 ~0.79 → 再查 q/k 的 bf16 qkv truncation / kernel 3 bf16 中間 rounding（host 係 f32）；若仍 V≈0 → 再查 GEMM/buffer 對位。
2. **若 KV pass（Phase 60+）**：量測記錄 relL2/cos/maxabs/finite/timing/VRAM/host RAM/SLM/WI → MLP kernel-4 per-row 平行化（p57 樹已是 per-row one-WG-per-row：`swbuf`/`swq8` local_accessor，line ~1290/1299/1300）、fused A/B/timing、chunk_rows/tiling 可達性、與 omni 差距；`--suite` 2 case（R=2 row_offset=62 等）；`--mlp --R 1`（budget 120 s stage；預期 ≤30 s）；`mr<0` 語義（validated kernel skip AdaLN vs host ref quantized zeros）。
3. **若 fail**：回到 device kernel 語義（(a) prologue row_max 於 convrot 後、(b) GEMM 的 bf16 中間 rounding、convrot radix-4 vs radix-2、fc1 bf16-rounded、(c) `mr<0`）；或 kernel 3/4 的其它對位/覆蓋；若依然超 gate → 檢 tiling/WI cap。
4. **其它 pending**：p50c/d/e 驗證、`av-vd`/`video-vae-encode` GPU parity、attention 重設計（Phase 54 fail band：new 9.1 vs old 135.4 TFLOP/s）或回 old 路線、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity；**reset baseline 現為 3**，之後 gate 用 resets=3 做 baseline，任何 reset 3→4 立即停手。
5. **設備層面**：繼續「never die with kernels in flight」——timeout INT 先 + 45 s grace、unbuffered stdout、stage budget、queue drain on SIGINT；per-run baseline check（resets/Oops/OOM/zombies/docker healthy/xpu-smi ps）。**本階段 run 只有 0.74 s，2 s 監控只抽到 1 樣本（run 前）→ 下次若要量 peak VRAM/util，建議用 0.5 s 或 0.25 s 取樣間隔（僅讀 xpu-smi stats，不影響 GPU 工作）。**
6. **重要觀察（非本階段改動）**：`p59_run_minharness.sh` 的輸出 header 仍印 `---- p58 minharness result ----`（沿用 p58 腳本文字；只是 echo 標題，非功能問題；本階段未改以免多於必要 diff；已記喺此）。

---

## 6. 交付物 / 重現

- `XPU_PORT_PHASE59.md`（本檔）。
- `xpu/phase59/patches/p59_harness_kvonly_audit_fix.patch`（md5 `928c17fb2cd447107d1ced9dcab71ac0`；唯一 code 改動；`patch -p1 --fuzz=0` rc=0）。
- `samples/p59_minharness/`：`xpu_p59_minharness_test.cpp`（patched harness，md5 `c96ff46a…`）、`p59_build_minharness.sh`、`p59_run_minharness.sh`；`logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}`；`runs/minharness_kv_p59/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`。
- B70 `/tmp/xuan-xpu-p59` 保留（含 `bin/xpu_p59_minharness_{native,preflight}` md5 `0a13c42a…` / `b763528a…`、`src/`、`include/`、`logs/`、`runs/minharness_kv_p59/`、`runs_driver_p59.out`、`patches/`、`p59_build_minharness.sh`、`p59_run_minharness.sh`）；`/tmp/xuan-xpu-p58`、`/tmp/xuan-xpu-p57` 保留（未改）。
- 未 commit；未改 bot-2/NIMNIM 原檔；未改 owner venv／`~/h3-intel`／系統套件／模型；未 reboot/poweroff；owner containers healthy 3。

**參考命令（重現）**
```bash
# p59 tree on B70 (from p58 copy) + one-line audit fix patch
ssh b70 'cp -a /tmp/xuan-xpu-p58 /tmp/xuan-xpu-p59 && rm -rf /tmp/xuan-xpu-p59/runs/minharness_kv'
# p59_harness_kvonly_audit_fix.patch → /tmp/xuan-xpu-p59/patches/
ssh b70 'cd /tmp/xuan-xpu-p59 && patch --dry-run -p1 --fuzz=0 < patches/p59_harness_kvonly_audit_fix.patch && patch -p1 --fuzz=0 < patches/p59_harness_kvonly_audit_fix.patch'
# build both binaries
ssh b70 'cd /tmp/xuan-xpu-p59 && bash p59_build_minharness.sh'   # rc=0 both, 10 deprecation warnings each
# ASan --no-gpu preflight (<=60 s)
ssh b70 'cd /tmp/xuan-xpu-p59 && set +u; source /opt/intel/oneapi/setvars.sh; export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1; timeout -k 30 --signal=INT 60 ./bin/xpu_p59_minharness_preflight --no-gpu'
# THE single native KV-only R=1 run (already done once: rc=1, wall 0.7357 s — see §3)
ssh b70 'cd /tmp/xuan-xpu-p59 && bash p59_run_minharness.sh minharness_kv_p59 150'
# post-run health
ssh b70 'sudo -n dmesg | grep -c "Engine reset"; sudo -n dmesg | tail -4; sudo -n xpu-smi stats -d 0 | grep -E "GPU Memory Used|GPU Utilization"; xpu-smi ps'
```
