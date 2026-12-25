# XPU 第六十五階段：runner 修正（`--Sp`）→ **一次正式 scripted gated R=64 run**（monitor/gate/timeout，新 tag `minharness_mlp_R64_p65`）— PASS

日期：2026-12-25（CST 13:55–14:00；UTC 05:55–06:00）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p65`（**保留**；由 `/tmp/xuan-xpu-p64` 完整 copy，p64 原樹未改）· `/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改（保留）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、g++ 13.3.0、uptime 1:01–1:06（同一個開機，12:54 +08 owner reboot；無新 reboot）。**baseline engine_resets=0、Oops=0、OOM=0、zombies=0、owner healthy=3、GPU idle 228 MiB / power 58–59 W / util 0%；全程 0→0。**

> **本階段結論（一句）**：p64 的 `bad case dims` rc=3 純粹係 **runner 冇傳 `--Sp`**（harness 預設 Sp=64 < S=128）——本階段**只改 runner scripts**（kernel/wrapper/harness 原始碼完全未改，md5 與 p64 validated tree byte-identical），p65 runner 加 `--Sp`/`--row-offset` 並擴充 monitor/gate；build（preflight+native rc=0、0 errors、8 個原有 warnings）+ ASan `--no-gpu` preflight（rc=0、1.27 s）+ CPU `--rehearse`（R=64/S=128/Sp=128、bounds ok=1、kv=922/mlp=128 launches）驗證 runner 路徑正確；之後在 B70 只跑**一次**正式 scripted gated run `minharness_mlp_R64_p65`（`timeout -k 45 --signal=INT 180 bin/xpu_p65_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows`，單 process/queue/handle、native 非 ASan、unbuffered）：**rc=0、wall 6.745 s、SUMMARY gate failures=0**；`fused_kv ok=1 launches=39 wall_ms=343.923`、`fused_mlp ok=1 launches=128 wall_ms=5766.426`；KV q/k/v relL2 2.908220e-03 / 2.862497e-03 / 1.724066e-03（cos 0.99999578 / 0.99999590 / 0.99999851、maxabs 1.5625e-2 / 1.7578e-2 / 1.5625e-2、finite=1、gate PASS）；MLP delta relL2 1.149935e-04（maxabs 8.0、cos 0.99999999、finite=1、gate PASS）；ALLROWS finite q=1 k=1 v=1 delta=1（rows=64）；monitor：GPU util 0→100%（7/9 samples）、GPU mem peak **1,029 MiB** current 843 MiB（idle 228）、GPU power peak **90 W**（idle 59）、GPU temp 46 °C、GPU freq 2800 MHz、host MemAvailable min **28,588 MiB**；跑後 **resets 0→0、Oops 0→0、OOM 0→0、zombies 0→0、healthy 3、GPU idle 228 MiB、xpu-smi ps No data、無殘留 process**；**無事故、無 retry、無其他 shape**。p65 樹保留；p64/p63/p62 未改；未 commit。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **修正（runner only）** | `samples/p65_minharness/p65_run_minharness.sh`（81c7bfbf…；base p64 efb2efcb…）：**加 `--Sp`（第 6 positional，預設 128）同 `--row-offset`（第 7 positional，預設 0）**，argv 變成 `--mlp --R <R> --mlp-blocks <n> --S <S> --Sp <Sp> --row-offset <ro> --dump-rows`；目錄/binary 改 p65；timeout 預設 180 s（INT + 45 s KILL grace，`-k 45 --signal=INT` 不變）；monitor 加 GPU power/temp/util/mem/頻率、host `free -m`、uptime、leftover process count；**baseline gate**（resets/Oops/OOM/zombies 必須全 0 否則 exit 4 唔跑）；**after gate**（resets/oops/oom/zombies before/after 相等、rc==0、`SUMMARY: gate failures=0`、`RESULT R=64` 存在 → `GATE: PASS` 否則 `GATE: FAIL` exit 1、禁止 retry）。`p65_build_minharness.sh`（b1489eac…）、`p65_preflight.sh`（c0e6a842…）只改目錄/binary 名 + 印 ASan/DeviceSanitizer 指標 + preflight 傳 `--S/--Sp/--row-offset/--rehearse/--dump-rows` 先驗 argv 形狀。**`src/`、`include/` 與 p64 byte-identical**（dit_perf_opt.cpp e7099f87…、harness a2b90fbc…、hpp 742bd96e…；p64 樹未改，md5 核對：native 80de744a…、preflight 260dd898…、runner efb2efcb…）。 |
| **build（icpx 2026.2.1）** | preflight rc=0、native rc=0、**0 errors、8 warnings**（全係原有 `local_accessor::get_pointer()` deprecated，4 sites × 2 builds）；log md5 `d3132ed1…`（兩份相同）；native **21d67eab5cc7ec7ddcc8ce011e3a8ffd**、preflight **94e86b1812d90ed0057654f359f0f933**；native `nm | grep -ci __asan`=**0**、`strings | grep -ci DeviceSanitizer`=**0**；preflight asan syms=688。 |
| **ASan `--no-gpu` preflight（CPU only）** | `RROWS=1 SEQ=128 SP=128` → **rc=0、wall 1.275 s**、ref_kv ok=1 153.0 ms、ref_mlp ok=1 304.6 ms、`SUMMARY: gate failures=0`（log 85877ae0…）。`RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1` → rc=0、wall 30.1 s（host ref R=64 **Lt=R**：ref_kv 9.75 s、ref_mlp 19.50 s；ASan 下 LSAN 級慢，唔係 GPU）、**REHEARSE R=64 S=128 Sp=128：kv tile=5、mlp tile=1、launches kv=922 (prologue + 896 GEMM chunks + 13 RoPE) / mlp=128、bounds ok=1**、gate failures=0（log a77ca179…）→ 依照正式 runner 的 argv 形狀證實 `--Sp 128` 被正確 parse（p64 的 `bad case dims` 不會再出現）。無 GPU 觸碰。 |
| **B70 baseline（05:55:23Z / 05:58:25Z）** | engine_resets=**0**、oops=**0**、oom=**0**、zombies=**0**、healthy=**3**；GPU util **0%**、GPU mem **228 MiB**、power 58–59 W、temp 43 °C、freq 1200 MHz；xpu-smi ps No data；MemAvailable 29,037–29,669 MiB（total 31,852 MiB、swap 7 GiB used 0）；uptime 1:01；無殘留 xpu_p6* process。**新 boot baseline = 0（維持）**。 |
| **正式 scripted gated run `minharness_mlp_R64_p65`** | `cd /tmp/xuan-xpu-p65 && bash ./p65_run_minharness.sh minharness_mlp_R64_p65 180 64 0 128 128 0` → 05:58:30–05:58:37Z（gate.log 05:58:29Z baseline → 05:58:37Z after）。**rc=0、wall 6.744893968 s、GATE: PASS、SUMMARY gate failures=0、RESULT R=64 present**。`fused_kv ok=1 err='' launches=39 wall_ms=343.923`；`fused_mlp ok=1 err='' launches=128 wall_ms=5766.426`；ref_kv 23.205 ms、ref_mlp 46.114 ms（Lt=1）、H2D 47.0 ms、memsets 0.7 ms、D2H 0.5/0.1 ms。詳細見 §4。 |
| **gate 值** | KV q relL2 **2.908220e-03** maxabs 1.562500e-02 cos 0.99999578 finite 1 n=458752 → PASS；KV k **2.862497e-03** maxabs 1.757812e-02 cos 0.99999590 finite 1 n=7168 → PASS；KV v **1.724066e-03** maxabs 1.562500e-02 cos 0.99999851 finite 1 n=7168 → PASS；MLP delta **1.149935e-04** maxabs 8.000000e+00 cos 0.99999999 finite 1 n=5376 → PASS。**ALLROWS finite q=1 k=1 v=1 rows=64**、**ALLROWS finite delta=1 rows=64**。all-rows nz：q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064。數值與 Phase 64 意外 run 並排相同（同 seed LCG、同 dims）→ 可重現。 |
| **monitor（0.5 s xpu-smi + host mem）** | 10 samples 05:58:30.50–05:58:37.64Z：GPU util 0→**100%**（05:58:32.1–05:58:36.9 共 7 個 sample 100%，last 6%）、Compute Engines Util 同步 0→100、GPU mem **228 → 482 → 842 MiB（穩定；max field 1,029 MiB @05:58:36.04）→ 843 → 228**、GPU power **58–59 W idle → 88–90 W peak → 收尾 59**、GPU core temp 43→46 °C、GPU freq 1200→2800 MHz、GPU mem util 1→3%。host MemAvailable **min 28,588 MiB**（max 29,028；baseline gate 29,037；收尾 06:00:17Z 29,847 MiB）→ host RAM headroom 充足。VRAM peak 1,029 MiB ≪ 28 GiB target。 |
| **health（跑後 05:58:44Z & 06:00:17Z）** | engine_resets **0→0**、Oops **0→0**、OOM **0→0**、zombies **0→0**；owner healthy **3**（open-webui/artex-postgres/artex-docker-socket-proxy healthy；artex、juice-shop up）；GPU util **0%**、GPU mem **228 MiB**、power 59 W、temp 43 °C、freq 1200 MHz、xpu-smi ps No data；無殘留 xpu_p65_minharness process；uptime 1:06；/tmp/xuan-xpu-p64 md5 未變；/tmp/xuan-xpu-p63 未變。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 66）** | fused KV/MLP 的 oneDNN/XMX GEMM 效能重設計（scalar dot 5715 ms MLP @R=64 ≈ 89 ms/row 太慢；已另派外鄉人做 GEMM 重設計、NIMNIM 做 old attention sidecar 微優化）；fused A/B vs dense/omni；R=8192 end-to-end；p50c/d/e；av-vd / video-vae-encode；attention 重設計（Phase 54 fail band）；B18/B19（owner 項）；phase51-integration.patch。 |

---

## 1. 背景 / 本階段目標（item 214）

- Phase 62：KV-only R=1 PASS。Phase 63：MLP kernel-4 R=1 PASS（MLP delta relL2 0 bit-exact、KV PASS、resets 0→0）。Phase 64：PHASE64-F1 row-tiling（KV wrapper 自動 row tile = 5 rows、MLP tile = 1 row；kernel body / signature / host ref / dense path / toggles / hpp md5 742bd96e 全部未改）；cap table R=1..98,304 全 PASS；ASan `--no-gpu` rc=0、`--reject-test` 7/7 PASS、`--rehearse` R=64/R=8192 表正確；**原定 scripted R=64 run 在 harness 輸入驗證就 fail-closed：`bad case dims` rc=3 wall 0.072 s**（runner 傳 `--S 128` 但冇傳 `--Sp`；harness 預設 Sp=64 < S=128）→ 未觸任何 wrapper/queue。之後**意外**在 GPU 跑了一次非 scripted native `--mlp --R 64 --S 128 --Sp 128 --dump-rows`（無 monitor/gate/timeout）：gate failures=0（KV relL2 2.908e-3/2.862e-3/1.724e-3、MLP 1.1499e-4/maxabs 8.0/cos 0.99999999、ALLROWS finite 1）、fused_kv launches=39 wall 342.1 ms、fused_mlp launches=128 wall 5715.2 ms（~89 ms/row）、resets 0→0；**非正式、無 monitor、屬流程事故**（已記錄於 `XPU_PORT_PHASE64.md` §4.2）。
- **本階段目標**：修正 scripted runner（加 `--Sp`），先 CPU/no-gpu preflight 驗證 runner 路徑；檢查 B70 baseline；然後**只跑一次**正式 scripted native gated run（`--mlp --R 64 --S 128 --Sp 128 --dump-rows`，新 tag、monitor+gate+timeout 180 s INT + 45 s grace、單 process/queue/handle、VRAM<28GiB、host RAM headroom）；記錄所有 gate/timing/launches/VRAM/host mem/power/health；更新文件、patches、logs；**不改 kernel/dense path**；不 commit。
- 安全規則（不變）：新 boot baseline reset=0/Oops=0；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器；單 process/queue/handle；timeout INT 優先 + 45 s drain grace；VRAM<28GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI**。

---

## 2. 靜態分析：p64 `bad case dims` 的根因與修正

### 2.1 根因（已確認，非 wrapper 問題）

- p64 runner L60：`timeout -k 45 --signal=INT "$TO" "$BIN_NATIVE" --mlp --R "${RROWS:-1}" --mlp-blocks "${MLP_BLOCKS:-0}" --S "${SEQ:-8}" --dump-rows` — **冇 `--Sp`**。
- harness `main`：`--S` 設 `cc.S`、`--Sp` 設 `cc.Sp`（預設 `Sp = 64`）。`run_case` 第一行：`if (R < 1 || S < 1 || Sp < S || row_offset < 0 || row_offset + R > Sp) { printf("bad case dims"); return 3; }`。S=128 > Sp=64 → return 3 在 host ref **之前** → 冇任何 wrapper / queue / kernel。
- 所以 p65 只需讓 runner 傳 `--Sp 128`（及 `--row-offset 0`），**唔需要改 harness 或 wrapper**；`src/`、`include/` 與 p64 validated tree byte-identical（md5 見 §3.1）。

### 2.2 p65 runner diff（`samples/p65_minharness/p65_run_minharness.sh`；→ `xpu/phase65/patches/p65_run_minharness_script.patch`）

- 參數：`<tag> [timeout_s=180] [R=64] [mlp_blocks=0] [S=128] [Sp=128] [row_offset=0]`；argv：`--mlp --R <R> --mlp-blocks <n> --S <S> --Sp <Sp> --row-offset <ro> --dump-rows`。
- 目錄 `/tmp/xuan-xpu-p65`、binary `bin/xpu_p65_minharness_native`、預設 tag `minharness_mlp_R64_p65`；`[ -e "$RUN" ] && exit 2`（唔會覆蓋既有 run）；`[ -x "$BIN_NATIVE" ]` 檢查；`case "$TAG" in */*|*..*) exit 2`。
- timeout：`timeout -k 45 --signal=INT "$TO" "$BIN_NATIVE" ...`（INT 180 s，KILL 45 s grace 之後；harness SIGINT handler drain queue 後 exit 130；grace 未被觸發）。
- monitor：0.5 s 迴圈寫 `mon.log`（`sudo -n xpu-smi stats -d 0` 全表；parse GPU Utilization / Compute Engines Util / GPU Power / GPU Core Temperature / GPU Memory Used / GPU Memory Util / GPU Frequency / GPU Memory Bandwidth）；0.5 s 迴圈寫 `host_mem.log`（`/proc/meminfo MemAvailable`）。
- `gate.log`：baseline（`snap baseline`：resets/oops/oom/zombies/healthy/avail/free -m/uptime/xpu-smi stats subset/xpu-smi ps nodata/leftover procs）→ `RES0/OOPS0/OOM0/Z0` 必須全 0（否則 exit 4 唔跑）→ after（`snap after` + `RESET_BEFORE/…_AFTER`、`OOPS_…`、`OOM_…`、`ZOMBIES_…`）→ gate 檢查：resets/oops/oom/zombies before==after、`rc==0`、`SUMMARY: gate failures=<0>`、`grep -qE "RESULT R=<R>"` → 全部 OK 印 `GATE: PASS (…)`；否則逐項 `*** … — STOP, do not retry, report ***` + `GATE: FAIL` exit 1。
- `env_snapshot.txt`：binary/src/module/hpp md5、ASAN_OPTIONS、argv、g++/icpx version。
- 其餘不變：單 process/queue/handle、native only（ASan binary 唔會用；harness 自己 rc=6 拒絕）、unbuffered stdout、無 retry。

### 2.3 其他 p65 scripts（`xpu/phase65/patches/`）

- `p65_build_minharness.sh`（b1489eac…）：同 p64 的 icpx 命令（ASan `-O0 -g -fsanitize=address` preflight；`-O2 -g` native；`-fsycl -std=c++20`、`-I include -I include/xpu_dit_perf_opt -I src`）→ `bin/xpu_p65_minharness_{preflight,native}`；加印 `nm | grep -ci __asan`（preflight/native）與 `strings | grep -ci DeviceSanitizer`（native）。
- `p65_preflight.sh`（c0e6a842…）：`--no-gpu` ASan host preflight（timeout 60 s INT+30 grace）；新加 `RROWS/SEQ/SP/ROW_OFF/REHEARSE/DUMP_ROWS` env → 傳 `--no-gpu --mlp --R … --S … --Sp … --row-offset … [--rehearse] [--dump-rows]`，用**正式 runner 的 argv 形狀**在 CPU 上驗證 parse（唔用 GPU）；log 路徑 `LOG` 可指定。
- `p65_no_source_change.txt`：md5 對照表（src/include 與 p64 byte-identical；新 binary/runner md5）。

---

## 3. build / ASan 預檢 / CPU 靜態測試 / baseline

### 3.1 build（icpx 2026.2.1；`p65_build_minharness.sh`，B70 `/tmp/xuan-xpu-p65`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p65_minharness_preflight` → **rc=0、0 errors、8 warnings**（全係原有 `local_accessor::get_pointer()` deprecated，4 sites × 2 builds）→ log `d3132ed1…` |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p65_minharness_native` → **rc=0、0 errors、8 warnings**；log `d3132ed1…`（兩份 log md5 相同，與 p64 d5aaf5f1… 不同只因路徑 p65） |
| md5 | native **`21d67eab5cc7ec7ddcc8ce011e3a8ffd`**、preflight **`94e86b1812d90ed0057654f359f0f933`**；src `dit_perf_opt.cpp` **e7099f87…**、harness **a2b90fbc…**、hpp **742bd96e…**（與 p64 完全相同）；p63/p64 對照檔 `*.p63.cpp` bb484275… / b2b8b51e… |
| 非 ASan 確認 | native：`nm | grep -ci __asan`=**0**、`strings | grep -ci DeviceSanitizer`=**0**；preflight `nm | grep -ci __asan`=**688** |
| p64 樹未改 | `/tmp/xuan-xpu-p64`：binary 80de744a…/260dd898…、src e7099f87…、harness a2b90fbc…、hpp 742bd96e…、runner efb2efcb…（全部與 Phase 64 記錄相同）；runs/ 仍只有 `minharness_mlp_R64_p64`、`argcheck_R64_S128_Sp128` |

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device）

- `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1.log bash ./p65_preflight.sh` → argv `--no-gpu --mlp --R 1 --S 128 --Sp 128`；**rc=0、wall 1.275 s**（`[harness] asan_build=1 no_gpu=1 run_mlp=1 suite=0 R=1`；`--no-gpu: host-only preflight (no SYCL queue, no device)`；ref_kv ok=1 host_ms=153.034、ref_mlp ok=1 host_ms=304.625；`SUMMARY: gate failures=0`）。log `85877ae0…`。
- `RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1 LOG=logs/preflight_rehearse_R64.log bash ./p65_preflight.sh` → argv `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows`；**rc=0、wall 30.08 s**（ASan + `--no-gpu` 的 host ref 以 **Lt=R=64** 跑：ref_kv 9,754 ms、ref_mlp 19,501 ms；唔係 GPU 路徑、唔係 wrapper 限制）；**REHEARSE R=64 S=128 Sp=128 row_offset=0：kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row)；mlp tile=1 (256 WI + 72704 B SLM/row)；KV slices [0,5)…[60,64) 的 offset 表正確；REHEARSE launches: kv=922 (prologue + 896 GEMM chunks + 13 RoPE) mlp=128; bounds ok=1**；`SUMMARY: gate failures=0`。log `a77ca179…`。→ 證實正式 runner 的 argv（尤其 `--Sp 128`）被 harness 正確 parse，p64 的 `bad case dims` 不會重現。**未有 GPU 被觸碰**（`--no-gpu` 不建 queue）。
- 註：`--no-gpu` 模式唔會 call GPU wrapper；wrapper fail-closed 路徑已由 p64 `--reject-test` 7/7 覆蓋（p64 樹）、row-tiling plan 由 `--rehearse` 覆蓋。

### 3.3 B70 baseline（run 前；05:55:23Z、05:58:25Z、gate.log 05:58:29Z）

- `engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1；artex-artex-1、juice-shop up）。
- GPU：util **0%**、mem **228 MiB**、power 58–59 W、core temp 43 °C、freq 1200 MHz、memory util 1%；`xpu-smi ps` No data。
- Host：MemAvailable **29,669,588 kB**（05:58:25Z）/ gate 29,037 MiB；free -m total 31,852 / used 2,814 / free 27,223 / available 29,030；swap 7 GiB used 0。
- uptime 1:04–1:06（同 12:54 +08 開機）；無殘留 xpu_p6*/sim_p64 process（pgrep 排除自己）。**新 boot baseline = 0（維持）、GPU idle、owner healthy**。

---

## 4. 正式 scripted gated R=64 run（`minharness_mlp_R64_p65`）

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p65 && bash ./p65_run_minharness.sh minharness_mlp_R64_p65 180 64 0 128 128 0
```
內部：`timeout -k 45 --signal=INT 180 /tmp/xuan-xpu-p65/bin/xpu_p65_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows > runs/minharness_mlp_R64_p65/harness.log 2>&1`。
- 單 process / 單 queue（in-order）/ 單 handle；native binary（非 ASan）；unbuffered stdout（`setvbuf(stdout, nullptr, _IONBF, 0)`）；stdout 導向 log 檔。
- 時間：05:58:30（runner 啟動、monitor 開始）→ 05:58:37Z（harness 結束）；gate after 05:58:37Z。**只此一次**；`--mlp-blocks 0`（冇 timing 額外 calls）；冇其他 shape、冇第二個 run。
- env_snapshot：bin md5 21d67eab…、src a2b90fbc…、module e7099f87…、hpp 742bd96e…、ASAN_OPTIONS=<unset>、argv 如上、g++ 13.3.0、icpx 2026.2.1.20261118。（log 300c3ade…）

### 4.2 結果（`runs/minharness_mlp_R64_p65/harness.log`，md5 c3b4b6fd…；原文重點）

```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)   END 23.2 ms        ref_kv(h_dlw) ok=1 err='' host_ms=23.205
[STAGE] ref_mlp host BEGIN (budget 60000 ms)  END 46.1 ms        ref_mlp(h_dlw) ok=1 err='' host_ms=46.114
[STAGE] H2D copies BEGIN (10000 ms)           END 47.0 ms
[STAGE] device memsets BEGIN (2000 ms)        END 0.7 ms
pointer audit OK: host dlw=0x7ffe55225dc0 device dlw=0x7ffe55225a50 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (60000 ms)      END 343.9 ms
fused_kv ok=1 err='' launches=39 wall_ms=343.923
[STAGE] D2H q/k/v BEGIN (5000 ms)             END 0.5 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424156e+01
STAGE k_out row_offset ... STAGE v_out row_offset ...
STAGE q_out all_rows nz=458751/458752 maxabs=5.140625e+00 l2=4.456000e+02
STAGE k_out all_rows nz=458751/458752 maxabs=4.332031e+00 l2=4.348630e+02
STAGE v_out all_rows nz=458747/458752 maxabs=7.000000e+00 l2=8.121288e+02
[STAGE] compare KV BEGIN/END 0.0 ms
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device BEGIN (120000 ms)    END 5766.4 ms
fused_mlp ok=1 err='' launches=128 wall_ms=5766.426
[STAGE] D2H delta BEGIN (5000 ms)             END 0.1 ms
ALLROWS finite delta=1 rows=64
STAGE delta_out all_rows nz=344063/344064 maxabs=5.568000e+03 l2=5.562095e+05
STAGE ref_delta gated_rows nz=5376/5376 maxabs=4.576000e+03 l2=6.956917e+04
[STAGE] compare MLP BEGIN/END 0.0 ms
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=343.9ms mlp=5766.4ms ref_kv=23.2ms ref_mlp=46.1ms | finite q=1 k=1 v=1 mlp=1

SUMMARY: gate failures=0
```

（`STAGE ref q/k/v` 與 `ref_q/k/v gated_rows` 行原文有印：ref q row0 maxabs=3.404297e+00 l2=5.424742e+01、ref k row_offset maxabs=3.716797e+00 l2=5.405736e+01、ref v row_offset maxabs=5.976562e+00 l2=1.020600e+02；與 p64 意外 run 相同數值。）

### 4.3 gate / timing / launches / 註記

| 項目 | 值（本次正式 run） | Phase 64 意外 run（非 scripted，對照） |
|---|---|---|
| rc | **0** | 0 |
| wall（timeout 計時） | **6.744893968 s** | （未量 wall；harness 內 refs+H2D+KV+MLP ≈ 0.07+0.34+5.72 ≈ 6.1 s） |
| SUMMARY gate failures | **0** | 0 |
| KV q relL2 / maxabs / cos / finite / gate | **2.908220e-03** / 1.562500e-02 / 0.99999578 / 1 / **PASS** | 2.908220e-03 / 1.5625e-2 / 0.99999578 / 1 / PASS |
| KV k | **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / **PASS** | 2.862497e-03 / 1.7578e-2 / 0.99999590 / 1 / PASS |
| KV v | **1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / **PASS** | 1.724066e-03 / 1.5625e-2 / 0.99999851 / 1 / PASS |
| MLP delta relL2 / maxabs / cos / finite / gate | **1.149935e-04** / 8.0 / 0.99999999 / 1 / **PASS** | 1.149935e-04 / 8.0 / 0.99999999 / 1 / PASS |
| ALLROWS finite | **q=1 k=1 v=1 rows=64**；**delta=1 rows=64** | 同 |
| `fused_kv` | ok=1 err='' **launches=39 wall_ms=343.923** | launches=39 wall_ms=342.094 |
| `fused_mlp` | ok=1 err='' **launches=128 wall_ms=5766.426** | launches=128 wall_ms=5715.222 |
| ref_kv / ref_mlp（host，Lt=1） | 23.205 ms / 46.114 ms | 23.166 ms / 54.646 ms |
| H2D / memsets / D2H qkv / D2H delta | 47.0 ms / 0.7 ms / 0.5 ms / 0.1 ms | 36.9 / 1.3 / 0.5 / 0.2 ms |
| all-rows nz q / k / v / delta | 458,751/458,752 / 458,751/458,752 / 458,747/458,752 / 344,063/344,064 | 同 |
| RESULT 行 | `RESULT R=64: … | finite q=1 k=1 v=1 mlp=1` | 同 |
| gate.log | baseline 05:58:29Z → after 05:58:37Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,037→29,024（free -m avail 29,030）；GPU mem 228→228、power 59→89（after sample 捕捉到 tail）、temp 43→46、util 0→0（after 時 GPU 已 idle） | — |

- **launches 註**：`launches=39`（KV）= 13 slices × (1 prologue + 1 GEMM call〔內含 70 chunk launches〕+ 1 RoPE) → **真實 kernel launches = 13×(1+70+1) = 936**；`launches=128`（MLP）= 64 slices × (prologue + MLP tile) = 真實 128。**所有 kernel launch ≤ 98,304 WI**（GEMM chunk 1536 outputs × 64 WI = 98,304；prologue 5×256=1,280；RoPE 5×56=280；MLP 256 WI/launch）；SLM per launch ≤ 131,072 B（KV prologue 5×23,552 = 117,760；MLP 72,704）。與 p64 `--rehearse` / sim_p64_caps 模型相符（sim：kv=922、mlp=128；差 14 只因實際 13×70=910 GEMM chunks vs 模型 12×70+56=896）。
- **比較**：本次正式 run 與 p64 意外 run 的**所有 gate 數值逐位相同**（同 LCG seed、同 dims、同 binary 邏輯）→ 結果可重現；KV 343.9 ms vs 342.1 ms（+0.5%）、MLP 5766.4 ms vs 5715.2 ms（+0.9%）、refs/H2D 正常波動。**本次係正式 monitor/gate/timeout 結果**（補充 Phase 64 非 scripted run：p64 沒有 monitor、沒有 gate、沒有 timeout wrapper、輸出經 pipeline 無 gating）。
- **效能結論不變（Phase 64 → Phase 65）**：row-tiling parity PASS，但 scalar fused MLP 5.77 s @ R=64（~90 ms/row，64×1-row tile，每 launch 256 WI）遠慢於 dense MLP（~3.4 s/full S）；KV 343.9 ms（~5.4 ms/row 攤分，13 slices × 70 GEMM chunk launches 每 chunk 98,304 WI 接近 WI 上限）。**必須用 oneDNN/XMX GEMM 取代 scalar dot**（已另派外鄉人做 fused KV/MLP GEMM 效能重設計、NIMNIM 做 old attention sidecar 微優化）；本階段**未改** kernel/dense path。

### 4.4 monitor（`runs/minharness_mlp_R64_p65/mon.log`，md5 ac5d9d3e…；0.5 s 迴圈，10 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB（current；max field） | GPU power W（current） | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 05:58:30.495 | 0 | 0 | 228 | 58 | 43 | 1200 |
| 05:58:31.304 | 0 | 0 | 482（H2D 中） | 58 | 43 | 1200 |
| 05:58:32.090 | **100** | 100 | 842 | 88 | 45 | 2800 |
| 05:58:32.884 | 100 | 100 | 842 | 88 | 45 | 2800 |
| 05:58:33.688 | 100 | 100 | 842 | 87 | 45 | 2800 |
| 05:58:34.478 | 100 | 100 | 842 | 89 | 45 | 2800 |
| 05:58:35.257 | 100 | 100 | 842 | **90**（max） | 46 | 2800 |
| 05:58:36.041 | 100 | 100 | 842（**max field 1,029**） | 89 | 46 | 2800 |
| 05:58:36.850 | 100 | 100 | 843 | 88 | 46 | 2800 |
| 05:58:37.635 | 6 | 6 | 228（收尾） | 90（tail） | 46 | 2800 |

- GPU mem util 1→3%（memory bandwidth % 0–1%）；GPU memory read/write 低（scalar 計算 bound）。
- **VRAM peak 1,029 MiB**（xpu-smi max field；current peak 843 MiB）≪ 28 GiB target；idle 228 MiB。
- **host MemAvailable min 28,588 MiB**（`host_mem.log`，md5 2b7d96df…；16 samples；max 29,028；baseline gate 29,037；收尾 06:00:17Z 29,847 MiB）→ host RAM headroom 充足（31 GiB total）。
- 收尾 GPU：util 0%、mem 228 MiB、power 59 W、temp 43 °C、freq 1200 MHz（06:00:17Z）。

### 4.5 health（跑後 05:58:44Z、06:00:17Z）

- engine_resets **0→0**、oops **0→0**、oom **0→0**、zombies **0→0**；owner healthy **3**；docker：open-webui (healthy)、artex-postgres-1 (healthy)、artex-docker-socket-proxy-1 (healthy)、artex-artex-1、juice-shop、artex-artex-gateway-1 up。
- GPU util 0%、mem 228 MiB、power 59 W、temp 43 °C、freq 1200 MHz、`xpu-smi ps` No data；無殘留 `xpu_p65_minharness` process；uptime 1:06（同 12:54 開機，**無 reboot/poweroff**）。
- `/tmp/xuan-xpu-p64` md5 未變（見 §3.1）；`/tmp/xuan-xpu-p63` 未變（bb484275… / b2b8b51e… / 742bd96e…）。B70 保持開機、GPU idle、owner healthy。
- **事故：無**。冇 segfault / timeout / reset(0→1) / Oops / OOM / zombie / SSH hang；冇 retry、冇第二個 shape/run；冇 sysfs reset。

---

## 5. 說明 / 評述

1. **p64 的 rc=3 是純 runner bug**：harness 的 `--S`/`--Sp` 語義要求 `Sp >= S` 且 `row_offset + R <= Sp`（p62/p63 R=1 時 S=8/Sp=64 從未觸發）；p65 runner 加 `--Sp 128`（預設）後在**同一個** validated binary 邏輯上通過。`src/`、`include/` 與 p64 byte-identical；p65 只是一個新目錄（p64/p63/p62 保留未改）。
2. **正式 run vs 意外 run**：兩者數值逐位相同（同 LCG seed、同 dims、同 wrappers）；差別在於本次有 monitor（0.5 s xpu-smi + host mem）、gate（baseline clean 檢查 + after 比對 resets/oops/oom/zombies + rc + SUMMARY + RESULT 檢查）、timeout（INT 180 + 45 s KILL grace）、env_snapshot、新 tag `minharness_mlp_R64_p65`，且是**唯一一次**。Phase 64 的意外 run 只有 harness.log（`samples/p64_minharness/runs/argcheck_R64_S128_Sp128/harness.log`）。
3. **R=64 row-tiling 已係 validated（正式 gated PASS）**：KV relL2 2.908e-3/2.862e-3/1.724e-3（≤3e-3 gate，與 R=1 2.918e-3/2.845e-3/1.687e-3 同級，fp16/bf16 舍入差異）；MLP delta 1.15e-4（maxabs 8.0、cos 0.99999999；gate 只對 row 0，Lt=1；host ref row-independent）；ALLROWS finite q/k/v/delta=1（rows=64）；all-rows nonzero。**gate failures=0**。
4. **效能**：KV 343.9 ms（13 slices；實際 936 kernel launches、每 GEMM chunk 98,304 WI）、MLP 5766.4 ms（128 launches、~90 ms/row、~1.65× dense MLP 3.4 s/full S 的差距仍大）。VRAM peak 1,029 MiB、host avail min 28,588 MiB → 資源安全邊際大；R=8192 的 KV 117,966 / MLP 16,384 launches 仍是模型值、未上 GPU（p64 sim；p65 未跑）。
5. **monitor 觀察**：GPU util 在 KV+MLP 期間 100%（7/9 samples）、power 88–90 W（idle 58–59）、temp 46 °C、freq 2800 MHz；mem 228→842 MiB（KV+MLP 的 device buffers 約 614 MiB：x,R×hidden bf16、qkv scratch、q/k/v half、delta bf16 等）+ H2D 時 482 MiB；收尾即回 228 MiB。無 reset、無 Oops/OOM。

---

## 6. 剩餘（Phase 66 / 交接）

1. **效能重設計（主線）**：fused KV/MLP 的 oneDNN/XMX GEMM 取代 scalar int64 dot（外鄉人已另派；NIMNIM 做 old attention sidecar 微優化）。目標：MLP 由 5.77 s → dense 級（~3.4 s/full S）或更好；KV GEMM XMX（現時 936 launches × 64 WI/chunk）。MLP tile 唔再 per-WG SLM 72,704 B（或 fc1 分塊）→ 可 R_t>1 / single-launch 多 WG。
2. **fused A/B vs dense/omni**：p10 chunk_rows=8192 end-to-end（p10 仍走 own oneDNN chunked 路徑；fused wrapper 對 R=8192 已可達但 p10 未 wire `P10_USE_FUSED_*`）；R=8192 end-to-end（未上 GPU）。
3. **其他行程**：p50c/d/e、av-vd / video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19（owner 項）、phase51-integration.patch 對真 tree。
4. **狀態**：B70 開機（uptime 1:06；同 12:54 開機）、GPU idle 228 MiB、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0；`/tmp/xuan-xpu-p65` 保留（`bin/xpu_p65_minharness_{native 21d67eab…, preflight 94e86b18…}`、`src/`、`include/`、`p65_*.sh`、`p64_*.sh`、`sim_p64_caps{,.cpp}`、`logs/{minharness_native_build.log d3132ed1…, minharness_preflight_build.log d3132ed1…, preflight_nogpu_R1.log 85877ae0…, preflight_rehearse_R64.log a77ca179…}`、`runs/minharness_mlp_R64_p65/{env_snapshot.txt 300c3ade…, gate.log 7d7da8d6…, harness.log c3b4b6fd…, host_mem.log 2b7d96df…, mon.log ac5d9d3e…, rc.txt ccbcc4e4…, wall.txt add63aec…}`）；`/tmp/xuan-xpu-p64`、`/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改；worktree `xpu/phase65/patches/`、`samples/p65_minharness/`、`XPU_PORT_PHASE65.md`；**未 commit**。

---

## 7. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE65.md`（本檔）
  - `xpu/phase65/patches/{p65_run_minharness_script.patch, p65_build_minharness_script.patch, p65_preflight_script.patch, README.md, p65_no_source_change.txt}`
  - `samples/p65_minharness/{p65_build_minharness.sh (b1489eac…), p65_preflight.sh (c0e6a842…), p65_run_minharness.sh (81c7bfbf…), tree/{dit_perf_opt.cpp e7099f87… 同 p64, dit_perf_opt.hpp 742bd96e… 同 p64, dit_perf_opt.p63.cpp bb484275…, xpu_p57_fused_small_test.cpp a2b90fbc… 同 p64, xpu_p57_fused_small_test.p63.cpp b2b8b51e…}, logs/{minharness_native_build.log d3132ed1…, minharness_preflight_build.log d3132ed1…, preflight_nogpu_R1.log 85877ae0…, preflight_rehearse_R64.log a77ca179…}, runs/minharness_mlp_R64_p65/{env_snapshot.txt 300c3ade…, gate.log 7d7da8d6…, harness.log c3b4b6fd…, host_mem.log 2b7d96df…, mon.log ac5d9d3e…, rc.txt ccbcc4e4…, wall.txt add63aec…}}`
- B70 `/tmp/xuan-xpu-p65` 保留（內容同上；`bin/xpu_p65_minharness_native 21d67eab…`、`bin/xpu_p65_minharness_preflight 94e86b18…`）；`/tmp/xuan-xpu-p64` 原樹未改（runs/ 仍 2 個舊 run）；`/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改。bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。
