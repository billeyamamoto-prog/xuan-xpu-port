# XPU 第五十八階段：B70 單次安全 native KV-only R=1 minharness（NIMNIM p57 診斷修復）→ **blocked at harness pointer audit（rc=4，無 kernel launch、無 reset、無怪事）**

日期：2026-12-25（CST 11:16–11:31；UTC 03:16–03:31）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p58`（**保留**）· `/tmp/xuan-xpu-p57` 未改（保留）· `/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52` 未改 · bot-2 / NIMNIM 原檔未改 · 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 reboot/poweroff · 未 commit。
本階段環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、dnnl 2026.1.1、g++ 13.3.0。B70 SSH OK。

> **本階段結論**：把 NIMNIM 的 `p57-minharness.patch` 套到 `/tmp/xuan-xpu-p58`（p57 樹複本）、確認 p57 樹已含 round-3 C1/C4/C5（`dit_perf_opt.cpp` md5 `601616a1…`、`dit_perf_opt.hpp` md5 `3212ccb2…`；與 bot-2 current bodies 逐段對齊，**無需再套** `p57-kernel-body-fixes-vs-original.patch`，該 patch 對 p57 樹 `patch --dry-run -R` 顯示多數 hunk 已套/已存在）、build native + ASan 兩個 binary（皆 rc=0、0 errors、10 個既有 `get_pointer` deprecation warnings；native **0 ASan symbols**、無 DeviceSanitizer 字串）、跑 ASan `--no-gpu` preflight（**rc=0, 1.29 s**，ref_kv 153.9 ms / ref_mlp 307.3 ms）、並執行**一次** native KV-only R=1 run（`timeout -k 45 --signal=INT 150`、單 process/queue/handle）。
> **該次 run 結果：rc=4、wall 0.498 s —— 在 `fused_kv device` 之前、pointer audit 就 FATAL 停手**：`FATAL: device-wrapper input is not device USM`。**根因（靜態確定）**：minharness patch 把 `d_delta` 改成 `cc.run_mlp ? dalloc(...) : nullptr`（KV-only 不配 delta），但同一份 audit 仍檢查 `dev_ok(d_delta)` → `is_dev_ptr(nullptr)` 回 false → 這係 **NIMNIM patch 的一個 KV-only 整流 bug（rc=4 的 audit-bug，不是 device 問題、不是 pointer 誤用）**；p57 原 harness 在 KV-only 模式下 `d_delta` 一直非 null，所以以前冇事。
> **冇任何 device kernel 被 enqueue／launch**（`fused_kv device` stage 未開始）；**resets 3→3（不變）**、Oops 0、OOM 2、zombies 0、owner healthy 3、GPU idle 228 MiB、`xpu-smi ps` No data、uptime 連續、無 segfault、無 SSH hang。依主人安全規則「fail/timeout/hang → 立即停手、不要 retry、不要第二次 run」→ **已立即停手、未重試、未再開任何 GPU job**。**fused KV parity 仍未量測（無數字）。**
> **下一步（Phase 59）**：對 harness 的 audit 行做**一行修正**（KV-only 時 `d_delta` audit 用 `(!cc.run_mlp || dev_ok(d_delta))`，或直接在 KV-only 也配一個 d_delta malloc）→ 重新 build + ASan preflight → **再一次**單次 native KV-only R=1 run（新 tag）；若 pass 即可量測 KV fused vs dense relL2/cos/maxabs/finite，再議 MLP kernel-4 per-row 平行化與 timing / chunk_rows / model 變體；若 fail 則回到 device kernel 語義根因（kernel 3/4 bf16 中間 rounding、convrot radix-4、fc1 bf16-rounded、`mr<0`）。詳見 §4–§6。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p58 tree** | `/tmp/xuan-xpu-p58/`（由 `/tmp/xuan-xpu-p57` `cp -a` 複本；`src/dit_perf_opt.cpp` = `601616a1dbe2533b621c5cd59898506c`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp` = `3212ccb28f28671ac3e235ef2b6df0a0`，**未改**；`src/xpu_p57_fused_small_test.cpp` = p57 corrected harness + NIMNIM minharness patch，md5 `ab428fb10c740e91a04b21dfe9e95cf8`；`patches/`；`bin/` 兩個 p58 binary；`logs/`；`runs/minharness_kv/`；`p58_build_minharness.sh`；`p58_run_minharness.sh`）。`/tmp/xuan-xpu-p57` 保持原樣（含舊 preflight binary `d6876721…`）。 |
| **patch 套用** | `p57-minharness.patch`：對 p57 corrected harness（md5 `12bb18d9…`）**`patch --dry-run` 全部 13 hunks 乾淨** → 實套 `patch -p1` 成功（rc=0）。`p57-kernel-body-fixes-vs-original.patch`：**無需套**，p57 樹的 `dit_perf_opt.cpp`/`.hpp` 已經含 C1/C4/C5/H2/H3/M1/M2/M3/M6（`grep "vrow\[d\]"` 2 hits、`swbuf` per-row kernel-4、`mod_row[row_offset + r]` in kernel-1 prologue、H2 WI-cap-before-weight、H3 `D < kRotDim` fail-closed 全在）；對該檔 `patch --dry-run -R` 顯示 4 個 hunk 仍可反向套（與 bot-2 current = 未 wire 的 body 有別）、其餘大體已套 → **p57 樹的 `dit_perf_opt.cpp` 就是「已含 round-3 fixes + REAL SYCL device wiring（P56 B13）」的版本**，即 NIMNIM NOTES「對 p56-fixed wired tree 套 C1/C4/C5；kernel-1 call site 要加 mod_row/row_offset」在 p57 樹上**已經 fulfillment**（call sites 已傳 `mod_row, row_offset, nullptr`）。**kernel-1 call-site 適配：已存在、無需再加**（見 §2.2）。 |
| **build flags / rc** | ASan preflight：`icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p58_minharness_preflight` → **rc=0、0 errors、10 warnings**（全是 `dit_perf_opt.cpp` 既有 `local_accessor::get_pointer()` deprecation，與 p57 相同；harness 0 warning）。Native：同命令去掉 `-fsanitize=address -O0 -fno-omit-frame-pointer` 改 `-O2 -g` → **rc=0、0 errors、10 warnings**。log 存 `samples/p58_minharness/logs/minharness_{preflight,native}_build.log`。 |
| **native = 真 native（非 ASan）** | `nm -D bin/xpu_p58_minharness_native | grep -ci asan` = 0；`nm … | grep -ci __asan` = 0；preflight 則是 `nm` 688（`__asan_*`）／`nm -D` 179。`strings … | grep -i DeviceSanitizer` = 0；native 的 3 個 `sanitize` 字串全是 `std::bitset::_M_do_sanitize`（libstdc++），無 ASan runtime；`ldd` 兩者皆只有 libsycl/libstdc++/libm/libgcc_s/libc（無 libasan）。**device path 拒絕 ASan build**：對 preflight binary 跑 `--R 1`（會走 device path 分支前）印 `REFUSING device run under AddressSanitizer: … return 6` → **rc=6**（harness 源碼 `g_asan_build` 守門，失敗即印 `[harness] asan_build=1 …`）。**（`--R 1` 該次只係 guard 驗證，未建 queue、未碰 GPU：`asan_build=1 no_gpu=0` → 即刻 print REFUSING → return 6；無 GPU 動作旁證：gate 前後 resets 3、GPU util 0）** |
| **ASan --no-gpu preflight** | `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p58_minharness_preflight --no-gpu` → **rc=0、wall 1.29 s**（budget 60 s）。輸出：`[STAGE] ref_kv host BEGIN … END 153.9 ms`、`ref_kv(h_dlw) ok=1 err='' host_ms=153.850`、`[STAGE] ref_mlp host BEGIN … END 307.3 ms`、`ref_mlp(h_dlw) ok=1 err='' host_ms=307.321`、`[no-gpu] host references ran on host-only data; no device pointer handed to host`、`SUMMARY: gate failures=0`。**真 host references 在 host-only data 上跑、無 ASan error、無 warning**；log `samples/p58_minharness/logs/preflight_nogpu.log`。 |
| **B70 baseline（run 前）** | `engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`、GPU util **0%**、GPU memory **228 MiB**、`xpu-smi ps` **No data**、`avail_mib=30003`、uptime 2d18:46（無 reboot）。 |
| **單次 native KV-only R=1 run（`minharness_kv`）** | `p58_run_minharness.sh minharness_kv 150`：`timeout -k 45 --signal=INT 150 ./bin/xpu_p58_minharness_native --R 1`（單 process、單 queue、單 handle；2 s xpu-smi monitor + 2 s host-mem monitor）。**rc=4、wall 0.4975 s**（≤5 s 預期）。stdout 全部即時（unbuffered）：`[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1` → `queue device: Intel(R) Arc(TM) Pro B70 Graphics` → `===== case R=1 S=8 Sp=64 row_offset=0` → `[STAGE] ref_kv host BEGIN/END 31.3 ms`（`ref_kv ok=1 host_ms=25.640`）→ `[STAGE] H2D copies BEGIN/END 15.0 ms` → `[STAGE] device memsets BEGIN/END 0.9 ms` → **`FATAL: device-wrapper input is not device USM`** → `SUMMARY: gate failures=0`。**`fused_kv device` stage 從未開始**（Kernel launch = 0；device memsets 3 次 `q.memset`（d_k、d_v、d_q；d_delta 因 KV-only 為 nullptr 跳過）是唯一 device 動作，已完成，queue 已 drain）。 |
| **run 時 GPU/VRAM/host RAM** | GPU util 全程 **0%**（mon）；GPU mem 全程 **228 MiB**（peak 228）；host MemAvailable 30,003 → 29,972 MiB（-31 MiB；headroom 充足）；xpu-smi ps No data。 |
| **事故/停止** | **無 incident**：resets **3→3**（不變）、Oops **0→0**、OOM **2→2**、zombies **0→0**、healthy **3**、uptime 連續（無 reboot）、無 segfault、無 dmesg 新條目（最後一條仍是 p57 的 `238068.758493 ccs` reset）。fail-fast rc=4 → 依規則**立即停手、未重試、未再開任何 GPU job**；B70 保持開機、GPU idle。 |
| **收尾狀態（run 後）** | resets **3**；oops **0**；oom **2**；zombies **0**；owner containers **healthy 3**；uptime 連續 **2d 18:50**（up since Dec 22 16:40）；GPU **idle 228 MiB、util 0%**；`xpu-smi ps` **No data**；無殘留 xpu_p58/timeout/probe process（只有 kprobe-optimizer）；MemAvailable ~30,040 MiB。**`/tmp/xuan-xpu-p58` 保留**；`/tmp/xuan-xpu-p57` 保留。**未 commit**。 |
| **fused parity** | **仍未量測**（無 relL2/cos/maxabs/finite/timing 數字）——本次 run 在 device kernel 之前就 rc=4 停手（harness audit bug）。ASan preflight 只證明 host-ref 路徑 OK。 |
| **剩餘（Phase 59）** | (1) 修 harness 的 KV-only audit bug（一行）；(2) 重新 build two binaries + ASan `--no-gpu` preflight；(3) **再一次**單次 native KV-only R=1 run（新 tag；同安全設定 INT+45 s grace、150 s timeout）；(4) 若 pass：記錄 relL2/cos/maxabs/finite/timing/VRAM/SLM/WI → 再做 MLP kernel-4 per-row 平行化、fused A/B/timing、chunk_rows/tiling 可達性、與 omni 差距；若 fail：修 device kernel 語義（kernel 3/4 bf16 中間 rounding、convrot radix-4、fc1 bf16-rounded、`mr<0`）；(5) p50c/d/e、av-vd/video-vae-encode GPU parity、attention 重設計（見 §7）。 |

---

## 1. 背景 / 本階段目標（item 194）

- 主人方向：繼續 B70 GPU 對 MiniMax-H3 的仿 tela 優化；已同意安全範圍內繼續，但 **reset baseline 已變 3**，任何異常立即停手、不重試、不 reboot/poweroff。
- Phase 57 事故回顧：corrected-harness 的 gated run（240 s timeout、ASan/-O0 binary、`--suite`）在 240 s 被 SIGKILL → xe `ccs` engine reset 2→3；fused parity 未量測；B70 之後健康（SSH OK、GPU idle 228 MiB、zombies 0、owner healthy 3、resets=3、Oops 0、OOM 2、無 reboot）。
- NIMNIM 診斷（`/home/node/.orca/bots/nimnim/p57-timeout-diagnosis/`）：根因 = gated run 誤用 ASan/-O0 preflight binary 跑 GPU（DeviceSanitizer 插樁）+ scalar GEMM-class kernels（MLP 3.3e12 MACs/per-row shape）+ buffered stdout；無 deadlock/OOM/pointer bug；SIGKILL in-flight 造成 ccs reset。交付 `patches/p57-minharness.patch`（KV-only native 重設計）、`patches/p57-kernel-body-fixes-vs-original.patch`（C1/C4/C5 kernel body fixes vs original delivery）、`p57_build_minharness.sh`、`p57_run_minharness.sh`、NOTES、tarball。
- 本階段（照任務）：(1) 從 p57 copy → `/tmp/xuan-xpu-p58`，套 patches（先 dry-run；如 conflict 手動合併並記錄）；(2) 用 NIMNIM build/等價命令 build native + ASan binaries（記錄 flags/rc/warnings；確認 native 無 ASan、device path 拒絕 ASan build）；(3) ASan `--no-gpu` preflight（timeout ≤60 s）；(4) **一次** native KV-only R=1 GPU run（單 process/queue/handle；INT 優先 + 45 s kill grace；預期 wall ≤5 s；全程記錄）；(5) 收尾 health 檢查；(6) 文件 `XPU_PORT_PHASE58.md`、patches 存 `xpu/phase58/patches/`、logs/results 存 `samples/p58_minharness/`；不 commit。

---

## 2. 工作樹 / patch 套用 / build / preflight

### 2.1 `/tmp/xuan-xpu-p58` 內容（B70，保留）

- `src/dit_perf_opt.cpp`（= p57 樹、md5 `601616a1dbe2533b621c5cd59898506c`；**未改**）、`include/xpu_dit_perf_opt/dit_perf_opt.hpp`（md5 `3212ccb28f28671ac3e235ef2b6df0a0`；**未改**）。
- `src/xpu_p57_fused_small_test.cpp`（p57 corrected harness → 套 minharness patch 後；md5 `ab428fb10c740e91a04b21dfe9e95cf8`；與 `src/xpu_p58_minharness_test.cpp` 相同 md5，複本用）。
- `patches/{p57-minharness.patch, p57-kernel-body-fixes-vs-original.patch}`（唯讀來源在 NIMNIM bot dir，原檔未改；`xpu/phase58/patches/` 係 workspace 內的 copy，md5 與 NIMNIM 原檔相同）。
- `bin/xpu_p58_minharness_native`（`-O2 -g -fsycl`、**無 sanitizer**；md5 `10a0884fb08deeb21e902100e4cfbcf2`）；`bin/xpu_p58_minharness_preflight`（ASan `-fsanitize=address -O0 -g`；md5 `1fb9bba59b0d6ccea4bcca70382d99b6`）；舊 `bin/xpu_p57_fused_small_test_preflight`（`d6876721…`）仍在（複本帶過來，本階段未用）。
- `logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}`（另帶過來 p57 的 `logs/icpx_preflight_build.log` 未用）；`runs/minharness_kv/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`；`p58_build_minharness.sh`；`p58_run_minharness.sh`。
- 未改 `/tmp/xuan-xpu-p57`、`/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52`、bot-2、NIMNIM 原檔；未改 owner venv／`~/h3-intel`／系統套件／模型；未 commit。

### 2.2 patch 套用（先 dry-run、後實套；conflict 處理）

| patch | 基準 | dry-run | 實套 | 說明 |
|---|---|---|---|---|
| `p57-minharness.patch` | `xpu_p57_fused_small_test.cpp` md5 `12bb18d9…`（= p57 corrected harness，也就是 `/tmp/xuan-xpu-p57/src/xpu_p57_fused_small_test.cpp`） | `patch --dry-run -p1`（cwd=`src/`）→ 全部 13 hunks 乾淨 | `patch -p1` → **rc=0**，產物 md5 `ab428fb1…` | 套於 `/tmp/xuan-xpu-p58/src/`；無 conflict。 |
| `p57-kernel-body-fixes-vs-original.patch` | 原為 `ref-wjr-dit-perf3/xpu-dit-perf-opt`（original delivery：`dit_perf_opt.cpp` md5 `b85a095a…`、`dit_perf_opt.hpp` md5 `002f93d0…`）→ bot-2 current（`dit_perf_opt.cpp` md5 `536bcc93…`、`dit_perf_opt.hpp` md5 `b3344852…`） | 對 p57 tree 的 `dit_perf_opt.cpp`（`601616a1…`）試套：**Reversed/previously applied detected**（多數 hunk 已存在）；`patch --dry-run -R` → 4 hunks 可反向套、其餘忽略（差異在 p57 tree 有 wired wrappers、bot-2 current 係未 wire 的 body 版本） | **不套**（p57 樹已含 round-3 fixes C1/C4/C5/H2/H3/M1/M2/M3/M6 + 真 SYCL device wiring） | 詳見下方驗證。 |

**kernel-body fixes 在 p57 樹的逐項驗證（這是本階段「C1/C4/C5 修復」的實際狀態）**：
- C1：`grep -n "vrow\[d\]" src/dit_perf_opt.cpp` → **2 hits**（line 557 in `ref_kv_projection`、line 1256 in `launch_qk_rmsnorm_rope_gather_tile`），註解 `// FIX C1: vrow[d]`；`vrow[h * D + d]` **0 hits**。
- C5（kernel 1）：`grep -n "mod_row\[row_offset + r\]"` → kernel-1 prologue body（`launch_fused_prologue_tile`）line 1118 有 per-row AdaLN 讀取（另 ref 側 line 476/592、MLP prologue ref 側）；註解 `REVIEW3 FIX (C5)` 在 line 1080。
- C4（kernel 4）：`launch_fused_mlp_swiglu_tile` 已是 per-row one-WG-per-row 版本（`swbuf` / `swq8` local_accessor，line 1290/1299/1300；註解 `REVIEW3 FIX (C4)` line 1267）。
- H2：WI cap guard 在 weight guard 之前（line 786 註解 `REVIEW3 FIX (H2)`）；H3：`D < kRotDim` fail-closed（line 462–463 `ref_kv_projection: head_dim < kRotDim unsupported`）；M1/M2/M3 註解在 line 976/1009/1035。
- **kernel-1 call site 適配（NIMNIM NOTES 提的 +mod_row/+row_offset）**：p57 樹的 wired wrapper **已經**傳了 —— `launch_fused_prologue_tile(q, x_chunk, d_qi8, d_qscale, w.n1, shift_table, scale_table, mod_row, row_offset, nullptr, R, hidden, group, 1e-5f)`（line 839 ff. in `launch_fused_kv_projection`；MLP 側 `w.n2` 同型 at line 931 ff.）→ 對應 `dit_perf_opt.hpp` 461–469 的 signature（`mod_row`、`row_offset` 在內）。**無需再加 args、無 conflict、無手動合併 diff**。
- `dit_perf_opt.hpp` 與 bot-2 current 只差 1 行：p57 的 `launch_qk_rmsnorm_rope_gather_tile` 有 `q_out`（`__hip_half* q_out, __hip_half* k_out, ...`），bot-2 current 無 `q_out`（bot-2 係未 wire 版本，用 `qkv_out` 當 q 輸出）；p57 樹（wired）正確用 `q_out`。其餘 490 行相同。

### 2.3 build（icpx）與 md5

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p58_minharness_preflight` → **rc=0、0 errors、10 warnings**（全部 `dit_perf_opt.cpp: 'get_pointer' is deprecated … use get_multi_ptr()`，harness 0 warning）。log `logs/minharness_preflight_build.log`（10,282 bytes）。 |
| native build | `icpx -fsycl -O2 -g -std=c++20 -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p58_minharness_native` → **rc=0、0 errors、10 warnings**（同款）。log `logs/minharness_native_build.log`（10,282 bytes）。 |
| 工具鏈 | `icpx` 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5 | `bin/xpu_p58_minharness_native` `10a0884fb08deeb21e902100e4cfbcf2`；`bin/xpu_p58_minharness_preflight` `1fb9bba59b0d6ccea4bcca70382d99b6`；`src/xpu_p57_fused_small_test.cpp` `ab428fb10c740e91a04b21dfe9e95cf8`；`src/dit_perf_opt.cpp` `601616a1…`；`include/.../dit_perf_opt.hpp` `3212ccb2…`；`patch p57-minharness.patch` 8a2f43d8…、`patch p57-kernel-body-fixes…` 6019fbeb…（workspace copy 與 NIMNIM 原檔相同 md5）。 |
| build 腳本 | `p58_build_minharness.sh`（= NIMNIM `p57_build_minharness.sh` 改 `R=/tmp/xuan-xpu-p58`、輸出 `xpu_p58_minharness_{preflight,native}`；`set +u; source setvars; set -u`）。 |
| 模式確認 | native：`nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**；`strings … | grep -i DeviceSanitizer` = **0**；`strings … | grep -i "fsanitize\|sanitize"` 只 3 個 `std::bitset::_M_do_sanitize`（libstdc++）；`ldd` 無 libasan。preflight：`nm … | grep -ci __asan` = **688**、`nm -D | grep -ci asan` = **179**。→ **native 真的不含 ASan/-O0**（編譯 flags 亦無 `-fsanitize`）。 |
| device path 拒絕 ASan build | 對 ASan preflight binary 跑 `--R 1`（非 `--no-gpu`）：stdout 有 `[harness] asan_build=1 no_gpu=0 run_mlp=0 suite=0 R=1` → `REFUSING device run under AddressSanitizer: build the native binary (-O2 -fsycl, no -fsanitize) for GPU; ASan is for --no-gpu preflight only.` → **rc=6**。**該次沒有建 queue／沒碰 GPU**（`g_asan_build` check 在 `static sycl::queue q` 之前 return 6）；後續 gate 前後 resets=3、GPU util 0 旁證。 |

### 2.4 ASan `--no-gpu` preflight（runtime；timeout ≤60 s）

命令：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p58_minharness_preflight --no-gpu`（單 process；B70 CPU；無 queue/無 device）。

```
rc=0 wall=1.292983777
[harness] asan_build=1 no_gpu=1 run_mlp=0 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 153.9 ms
ref_kv(h_dlw) ok=1 err='' host_ms=153.850
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 307.3 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=307.321
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```
- 結論：ASan binary 在 `--no-gpu` 走真 host `ref_kv_projection` / `ref_mlp_swiglu`（host-only vectors / h_dlw），**rc=0、無 ASan error、無 warning**；無 `==== DeviceSanitizer: ASAN` banner（與 p57 的 ASan 輸出不同；ASan host runtime 有 symbol 但本次冇任何異常訊息）→ host-ref 路徑 OK，可進 GPU（且 GPU 必須用 native binary）。log `samples/p58_minharness/logs/preflight_nogpu.log`（539 bytes）。
- 註：今次 ref_kv/ref_mlp 時間（154/307 ms）比 p57 的 614/1226 ms 快 ~4×，係因為 R=1（p57 preflight case R=4）＋ LCG fill，非異常。

---

## 3. 單次 native KV-only R=1 run（B70 GPU）

### 3.1 run 前 health baseline（2026-12-25T03:27:05Z / CST 11:27:05）

```
engine_resets=3  (171526.799 bcs, 224355.598 bcs, 238068.758 ccs)
oops=0  oom=2  zombies=0  healthy=3 (open-webui, artex-postgres-1, artex-docker-socket-proxy-1; 另 artex-gateway/artex/juice-shop Up)
uptime 2d18:46 (up since 2026-12-22 16:40; no reboot)
GPU: Utilization 0%, Memory Used 228 MiB (avg/min/max 228); xpu-smi ps: No data
Mem: 31852 total / 30001 available (free 3972); 無殘留 xpu_p5*/probe/timeout/dit_perf process
```

### 3.2 run 設定（`p58_run_minharness.sh minharness_kv 150`）

- 單一 process：`timeout -k 45 --signal=INT 150 ./bin/xpu_p58_minharness_native --R 1`（**native binary**，**KV-only**（無 `--mlp`）、**R=1**、無 `--suite`）；`SYCL_PI_LEVEL0_TRACING=0`；**無 ASAN_OPTIONS**（native）。
- 單一 queue（`static sycl::queue q`）、單一 handle；無其他 GPU/容器並行；不載模型權重（synthetic data；KV-only 跳過 fc1/fc2 的 231 MB H2D，只 copy wqkv 115.6 MB 級）。
- 監控：2 s `sudo -n xpu-smi stats -d 0`（`mon.log`）＋ 2 s `/proc/meminfo MemAvailable`（`host_mem.log`）；before/after gate snapshot（`gate.log`）；`env_snapshot.txt`。
- timeout 設計：INT 先、KILL 只在 +45 s grace（drain path；harness SIGINT handler 會 `q->wait()` 後 exit 130；over-budget 則 exit 5）。預期 wall ≤5 s（150 s = 30× margin）。
- 規則：任何 segfault/timeout/reset(3→4)/Oops/SSH hang → 立即停手、保存 partial results、不再重試。

### 3.3 結果

| 項目 | 值 |
|---|---|
| rc | **4**（harness `run_case` 回傳 `4` = pointer-audit failure；`SUMMARY: gate failures=0` 係因為 audit 在 compare 之前就 return 4） |
| wall | **0.4975 s**（<< 5 s 預期、<< 150 s timeout） |
| harness.log（unbuffered，全 573 bytes） | 見下 |
| stage 進度 | `ref_kv host` 31.3 ms → H2D 15.0 ms → device memsets 0.9 ms → **`FATAL: device-wrapper input is not device USM`** → return 4；**`fused_kv device` 未開始**（無 `[STAGE] fused_kv device BEGIN`、無 `fused_kv ok=`、無 `RESULT`） |
| device kernel launch | **0**（唯一 device 動作 = 4 次 `q.memset`：d_k、d_v、d_q；d_delta 因 KV-only 為 nullptr 而 skip；`q.wait()` 已完成/queue drained） |
| GPU util/VRAM | 全程 **0%** / **228 MiB**（mon；peak 228，無上升） |
| host RAM | MemAvailable 30,003 → 29,972 MiB（mon 只取到 1 個樣本：29987；無壓力） |
| segfault / dmesg 新條目 | **無**（dmesg 最後仍係 p57 的 238068.758493 ccs reset；無新的 reset/fault/Oops） |
| reset 計數 | **before 3 == after 3**（不變） |

```
[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 31.3 ms
ref_kv(h_dlw) ok=1 err='' host_ms=25.640
[STAGE] H2D copies BEGIN (budget 10000 ms)
[STAGE] H2D copies END 15.0 ms
[STAGE] device memsets BEGIN (budget 2000 ms)
[STAGE] device memsets END 0.9 ms
FATAL: device-wrapper input is not device USM

SUMMARY: gate failures=0
```

### 3.4 根因（靜態確定）：minharness patch 的 KV-only audit bug（不是 device、不是 pointer 誤用、不是 kernel fault）

- harness 在 minharness patch 之後（`/tmp/xuan-xpu-p58/src/xpu_p57_fused_small_test.cpp`）：
  - line 327–328：`__hip_bfloat16* d_delta = cc.run_mlp ? (…dalloc…) : nullptr;`（KV-only 不配 delta）。
  - line 351–354 的 pointer audit 仍寫：`… dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && dev_ok(d_delta)`。
  - `is_dev_ptr(const void* p)`（line 143–146）：`if (!p || !g_q) return false;` → `d_delta == nullptr` → **`dev_ok(d_delta)` = false** → `bad = true` → `FATAL: device-wrapper input is not device USM` → `return 4`。
  - 其他 audit 項（d_x, d_shift, d_scale, d_mod, d_cos, d_sin, d_q, d_k, d_v；d_dlw 的 wqkv/n1/n2/qn/kn）全部 pass（冇其他 FATAL 訊息；且 `dev_ok(d_delta)` 是唯一 null 項；`DitLayerWeights` 的 FATAL 冇印）。**對照**：`d_dlw.wfc1/wfc2` 的 audit 已正確地用 `(!cc.run_mlp || dev_ok(...))` 條件跳過（line 347–349）——同一個 patch 在 delta 這一行漏了同樣的 guard。
- 這是 NIMNIM `p57-minharness.patch` 引入的 bug（patch 前 p57 harness 的 `d_delta` 係無條件 dalloc，line 224/227/245 都在，所以冇呢個問題；patch 改 `d_delta` 為 conditional 但冇改 audit line）。屬於「KV-only 整流 incomplete」的 **harness-level bug**，不是 device-kernel bug、不是 host/device pointer 混用（p56 那類）。**本階段 observation：一個 1 行的對稱修正即可修好**，見 §6。

### 3.5 run 後 health（2026-12-25T03:28:29Z / CST 11:28:29；run 後 ~26 s）

```
engine_resets=3  oops=0  oom=2  zombies=0  healthy=3
uptime 2d18:48 (no reboot)  MemAvailable ~29,992 MiB
GPU: Utilization 0%, Memory Used 228 MiB; xpu-smi ps: No data
無殘留 xpu_p58 / timeout / probe process（只有 kprobe-optimizer）
dmesg 最後 3 條 reset 仍係 171526.799 bcs、224355.598 bcs、238068.758 ccs；無新 Oops/fault
```

### 3.6 停止情況（時間線）

- 11:16Z–11:23Z：基線健康檢查（resets=3、GPU idle 228 MiB、healthy 3、avail 30,040）；`/tmp/xuan-xpu-p58` 由 p57 `cp -a` 建；minharness patch dry-run（13/13 hunks clean）→ 實套 rc=0；kernel-fixes patch dry-run 確認無需套；md5 記錄。
- 11:24Z：build ASan preflight（rc=0、0 err、10 warn）＋ native（rc=0、0 err、10 warn）；掩蓋檢查（nm/strings/ldd）→ native 無 ASan。
- 11:26Z：ASan `--no-gpu` preflight（rc=0、1.29 s、gate failures=0）。
- 11:27Z：再次 health baseline 快照（同 §3.1）。
- 11:28:02Z：`p58_run_minharness.sh minharness_kv 150` → **rc=4、wall 0.4975 s**，`FATAL: device-wrapper input is not device USM`；gate before/after 皆 resets=3 / oops=0 / oom=2 / zomb 0 / healthy 3 / GPU 228 MiB 0%。
- 11:28:03Z–11:28:29Z：收尾 health 檢查（§3.5）＋ dmesg tail（無新條目）；`/tmp/xuan-xpu-p58` 保留。
- **停止**：依規則 fail → 立即停手；**未重試、未再開任何 GPU job**；未 reboot/poweroff；未 commit。B70 保持開機、GPU idle、owner containers healthy。

---

## 4. 說明 / 評述

- **本階段達成了什麼**：(1) p58 tree 建好、minharness patch 套好（無 conflict）；(2) 確認 C1/C4/C5 等 kernel-body fixes 已在 p57 樹（`dit_perf_opt.cpp` 係 wired、含 round-3 fixes），kernel-1 call site 已帶 `mod_row/row_offset`；(3) native + ASan 兩個 binary build rc=0、0 errors；native 證實冇 ASan、device path 拒絕 ASan build（rc=6）；(4) ASan `--no-gpu` preflight rc=0、真 host refs、無 error；(5) 一次 native KV-only R=1 GPU run 在 0.5 s 內 fail-fast rc=4（pointer audit），**無 kernel launch、無 reset、無任何 device 異常**。
- **為何 fail**：不是 device kernel 問題——**係 minharness patch 把 `d_delta` 改成 KV-only 時 nullptr，但 audit 仍要求 `dev_ok(d_delta)`**。這是一個「patch 內兩處條件式同一開關、只改了一處」的整流 bug，**與 kernel body/C1/C4/C5 無關**。修法：audit 行改成 `(!cc.run_mlp || dev_ok(d_delta))`（與上面 wfc1/wfc2 的 audit 對稱），或 KV-only 也 dalloc d_delta（回歸 p57 原本行為；只係多一個 1×5376×2 = 10.75 KB 的 device buffer，微不足道）。**建議兩者都做**（對稱 guard + 註解），但只為量測可以先改 guard。
- **安全面**：本次 run 全程 <0.5 s、無 kernel launch，故對 B70 零風險；engine_resets 3→3、Oops/OOM 不變、zombies 0、owner healthy 3、GPU idle、無殘留。證明本次 safety 流程（baseline gate、INT+45 s grace、單 process/queue、before/after snapshot、monitor）work。
- **對 fused parity 的 implication**：仍未量測（無 relL2/cos/maxabs/finite/timing/VRAM/SLM/WI 數字）。ASan preflight 只證明 host refs 與 harness host 路徑 OK。**下一步要再做一次單次 run**，而且要先修好上面 1 行。之後如果 `fused_kv device` 真可以跑完（預期 ≤ 300 ms，KV R=1 是 1.16e8 MACs），將會第一次有 KV fused-vs-dense 的 relL2/cos/maxabs/finite 數字（gate 3e-3）。若 fail/timeout 再立即停手；若 relL2 超 gate → 回到 kernel 語義問題（kernel 3 bf16 中間 rounding、convrot radix-2 vs validated radix-4、fc1 用 int8 act 直接 f32 重算而非 bf16-rounded、`mr<0` semantics）。
- **MLP 不在本階段**：KV-only 預設、MLP device stage 未跑（task 要求「MLP device stage 不要跑」）。MLP kernel 4 已是 per-row（bot-2 current / p57 tree），但要等 KV parity pass 後再做；MLP R=1 預期 ~2.3e8 MAC/row（單 WG 串行）→ 可能 30 s 級，budget 120 s 的 stage 預算已喺 harness。
- **注意：`--suite`**：minharness 的 trimmed suite 仍有 2 個 tiny KV case（R=1 + R=2 row_offset=62），但 `--suite` 係在 `run_case(cc)` rc==0 之後才跑；今次 kv-only audit fail 唔會影響它。本階段冇跑 `--suite`（task 要一次 R=1 run only）。

---

## 5. 剩餘（Phase 59 建議 / 交接）

1. **修 minharness audit bug（1 行，必須先做）**：`src/xpu_p57_fused_small_test.cpp` 的 audit line（p58 樹 line 353）：
   ```
   -          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && dev_ok(d_delta))) {
   +          dev_ok(d_q) && dev_ok(d_k) && dev_ok(d_v) && (!cc.run_mlp || dev_ok(d_delta)))) {
   ```
   （維持對稱：`d_delta` 在 KV-only 時為 nullptr，guard 跳過 dev_ok；或把 KV-only 的 d_delta 也 dalloc。建議同時在註解寫「KV-only 不配 delta，audit 用 !run_mlp 跳過」，並把 p58 patch 存 `xpu/phase58/patches/p58_harness_kvonly_audit_fix.patch` — 本階段未實作，留待 Phase 59 或 owner 指示）。
2. 重新 build two binaries（native + ASan）→ 再跑 ASan `--no-gpu` preflight（≤60 s，rc=0）→ **再一次**單次 native KV-only R=1 run（新 tag，e.g. `minharness_kv2`；同安全設定 `timeout -k 45 --signal=INT 150`；先 baseline gate resets=3、GPU idle 228 MiB、healthy 3、avail）。
3. **若 KV parity pass**（relL2 ≤ 3e-3、finite）：量測記錄 relL2/cos/maxabs/finite/timing/VRAM/host RAM/SLM/WI → 然後再做 MLP kernel-4 per-row 平行化、fused A/B/timing、chunk_rows/tiling 可達性、與 omni 差距；`--suite` 2 case；`--mlp --R 1`（budget 120 s stage；預期 ≤ 30 s）。
4. **若 fail/timeout**：立即停手（不重試），回報 stage 名 + 預算超支；修 device kernel 語義（kernel 3 bf16 中間 rounding、convrot radix-4、fc1 bf16-rounded、`mr<0` semantics）或檢 tiling/WI cap。
5. **其他 pending**：p50c/d/e 驗證、`av-vd`/`video-vae-encode` GPU parity、attention 重設計（Phase 54 fail band：new 9.1 vs old 135.4 TFLOP/s）或回 old 路線、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity；**reset baseline 由 2→3（現為 3）**，之後 gate 用 resets=3 做 baseline，任何 reset 3→4 立即停手。
6. **設備層面**：繼續「never die with kernels in flight」——timeout INT 先 + 45 s grace、unbuffered stdout、stage budget、queue drain on SIGINT；per-run baseline check（resets/Oops/OOM/zombies/docker healthy/xpu-smi ps）。

---

## 6. 交付物 / 重現

- `XPU_PORT_PHASE58.md`（本檔）。
- `xpu/phase58/patches/p57-minharness.patch`、`xpu/phase58/patches/p57-kernel-body-fixes-vs-original.patch`（NIMNIM 原檔 copy，md5 與原檔相同；未改原檔）、`xpu/phase58/patches/xpu_p57_fused_small_test.cpp.pre-image`（p57 corrected harness pre-image，md5 `12bb18d9…`，供 patch 對照）。
- `samples/p58_minharness/`：`xpu_p58_minharness_test.cpp`（patched harness md5 `ab428fb1…`）、`p58_build_minharness.sh`、`p58_run_minharness.sh`；`logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}`；`runs/minharness_kv/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`。
- B70 `/tmp/xuan-xpu-p58` 保留（含 `bin/xpu_p58_minharness_{native,preflight}`、`src/`、`include/`、`logs/`、`runs/minharness_kv/`、`patches/`、`p58_build_minharness.sh`、`p58_run_minharness.sh`）；`/tmp/xuan-xpu-p57` 保留（未改）。

**參考命令（重現）**
```bash
# p58 tree on B70 (from p57 copy) + patch apply (dry-run first)
ssh b70 'rm -rf /tmp/xuan-xpu-p58 && cp -a /tmp/xuan-xpu-p57 /tmp/xuan-xpu-p58'
ssh b70 'cd /tmp/xuan-xpu-p58/src && patch --dry-run -p1 < ../patches/p57-minharness.patch && patch -p1 < ../patches/p57-minharness.patch'
# build both binaries
ssh b70 'cd /tmp/xuan-xpu-p58 && bash p58_build_minharness.sh'   # rc=0 both, 10 deprecation warnings each
# ASan --no-gpu preflight (<=60 s)
ssh b70 'cd /tmp/xuan-xpu-p58 && set +u; source /opt/intel/oneapi/setvars.sh; export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1; timeout -k 30 --signal=INT 60 ./bin/xpu_p58_minharness_preflight --no-gpu'
# THE single native KV-only R=1 run (already done once: rc=4, wall 0.4975 s — see §3)
ssh b70 'cd /tmp/xuan-xpu-p58 && bash p58_run_minharness.sh minharness_kv 150'
# post-run health
ssh b70 'sudo -n dmesg | grep -c "Engine reset"; sudo -n dmesg | tail -4; sudo -n xpu-smi stats -d 0 | grep -E "GPU Memory Used|GPU Utilization"; xpu-smi ps'
```
