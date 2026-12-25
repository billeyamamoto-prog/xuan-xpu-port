# XPU 第六十一階段：p60 final（F1+F7+F8+F9）tree → `/tmp/xuan-xpu-p61` → build/ASan 預檢 → **唯一一次** native KV-only R=1 run → **parity gate FAIL（rc=1；q/k/v relL2 0.9785/1.0000/1.0000、cos 0.2067/0/0；k/v 為「全零 device 輸出」特徵）**、無事故；靜態分析下一步（Phase 62）

日期：2026-12-25（CST 12:22–12:30；UTC 04:22–04:30）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p61`（**保留**；由 `/tmp/xuan-xpu-p60` `cp -a`，`runs/` 清空）· `/tmp/xuan-xpu-p60`、`p59`、`p58`、`p57`、`p56`、`p54`、`p52` 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、dnnl 2026.1.1、g++ 13.3.0。B70 SSH OK。

> **本階段結論**：從 `/tmp/xuan-xpu-p60` `cp -a` 出 `/tmp/xuan-xpu-p61`，核對源碼 md5 與 Phase 60 final **完全相同**（`src/dit_perf_opt.cpp dd7215aa…`、`hpp 742bd96e…`、harness `c96ff46a…`；`p61_tree_vs_p60.diff` 為空），確認 F8/F9 修正（GEMM = 1 WG/output + SLM int64 tree reduce）確實喺 source 與 binary 內（`nm` 可見 `nd_item<1>` 版本 `launch_fused_qkv_gemm_tile` kernel）。p61 tree 再 build native（`08e0d538…`，0 個 ASan symbol、無 libasan）+ ASan preflight（`0609886b…`，688 個 `__asan`），build rc=0、0 errors、8 warnings（全部 `get_pointer()` deprecated），ASan `--no-gpu` preflight **rc=0、1.289 s**（`gate failures=0`）。之後做咗**唯一一次** native KV-only R=1 run（`minharness_kv_p61`，`timeout -k 45 --signal=INT 150`、單 process/queue/handle、無 ASan、無 model 載入）：**rc=1、wall 0.817945 s、無事故**（resets **3→3**、Oops **0→0**、OOM **2→2**、zombies **0→0**、owner healthy **3→3**、GPU idle **228 MiB**、VRAM peak 488 MiB（xpu-smi avg/min/max 欄位 322/228/415 → 488 → 415）、host avail min 29,529 MiB、無 reboot），`fused_kv ok=1 err='' launches=3 wall_ms=277.504`、pointer audit OK、finite=1，但 **KV q/k/v 三個 parity gate 全部 FAIL**：q relL2 **9.784885e-01**（maxabs 3.753906, cos 0.20674712）、k **1.000000e+00**（maxabs 3.515625, cos 0.00000000）、v **1.000000e+00**（maxabs 5.414062, cos 0.00000000）→ `SUMMARY: gate failures=3`。**依安全規則已即停：未重試、未跑 MLP/`--suite`、未再開任何 GPU job**；B70 保持開機、GPU idle、owner healthy。
>
> **新特徵（與 p60 不同）**：p60 的 q/k/v 係「垃圾但非零」（relL2 1.2787/1.4950/0.9900、cos 0.128/0.176/0.143）；p61 **k、v 兩個 cos 剛好 0.00000000、relL2 剛好 1.000000e+00** → `compare()` 的 `relL2=sqrt(Σd²/Σb²)`、`cos` 需 `na>0`：呢個組合 **唯一對應「device 輸出 k/v 全部係 0」**（`na=0`）。q 則非零但對唔上（device norm ≈ 0.22× ref、cos 0.207；由 relL2/cos 反推 ρ=‖a‖²/‖b‖²≈0.0485）。即：**F8/F9 GEMM 修正之後，q 有寫出（但唔對）而 k/v 完全冇寫出/被寫 0** —— 呢個係 Phase 62 靜態追查的主線。
>
> **靜態候選（未上 GPU 驗證）**：(a) **queue 係 out-of-order**（`static sycl::queue q;` 無 property；B70 上實測 `q.is_in_order()=0`），三個 kernel（prologue → GEMM → RoPE）以 USM pointer 傳遞、submitted event 被丟棄、只靠最後 `q.wait()`；SYCL out-of-order queue 的 commands 對 USM 冇自動依賴，理論上可亂序/重疊（p59/p60 亦同樣，但 p59 的 scalar-WI kernel 量測與 CPU replica 逐位吻合，故此 hazard 唔一定係主因，但係**確定性缺陷**）；(b) 3 個 kernel 中 k/v 只在 kernel-3（RoPE）寫出，而 k/v device buffer 事先 `q.memset(...,0)` → 如果 kernel-2（GEMM）只寫了 `n<inner`（q 區）而 k/v 區 (n∈[inner,3·inner)) 係 0，kernel-3 讀到嘅 krow/vrow 即為 0 → 輸出 0（q 仍非零但唔對）；即 **GEMM 的 `n` 覆蓋/輸出映射在 n≥inner 的區域失效** 係一個可能（要 stage dump 確認）；(c) `if (out >= total) return;` 在 `group_barrier` 之前—— total=21504 係 64 的倍數（336 groups）所以今次唔觸發，但**如果 R×qkv_combined 非 64 倍數會係 divergent barrier bug**（值得修）；(d) k/v 全 0 亦可能來自 `crow`/`vrow` 佈局/所寫輸出 offset（例如 kernel-3 寫 `k_out[orow*inner + h*D + d]` 但 orow 或 inner 與實際 buffer 對唔上）而 RoPE 內 v 的 `vscale=0.125` 唔會令 k 全 0。詳見 §4。
>
> **剩餘（Phase 62）**：**唔可以再盲試**。要先用 CPU replica / stage-level dump（prologue qi8/qscale、qkv bf16、rope 前 q/k/v）對照；建議讀 `qkv_bf16` 的 `n∈[0,inner)` / `[inner,2·inner)` / `[2·inner,3·inner)` 三段是否只有第一段非零；同時檢查 (a) queue 改 **in-order**或 event 依賴（`q.submit` 之後 `ev.wait()` 或用 `sycl::property::queue::in_order`）、(c) 屏障前 early-return 的守衛、以及 GEMM `s[lane] += s[lane+stride]` 的 barrier 次序。其它 pending 不變（MLP kernel-4/timing/chunk_rows/fused A/B/end-to-end vs omni、p50c/d/e、av-vd、attention 重設計、B18/B19、phase51-integration.patch）。**reset baseline 仍為 3**（任何 3→4 立即停手）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p61 tree** | `/tmp/xuan-xpu-p61/` = `cp -a /tmp/xuan-xpu-p60`（`runs/` 清空、`runs_driver_p59.out` 移除）；源碼 **md5 同 Phase 60 final 完全一致**：`src/dit_perf_opt.cpp dd7215aad3be2f8a32b3983374ca4335`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp 742bd96e4178a2f6c1cafa5b9b5bfd01`、`src/xpu_p57_fused_small_test.cpp c96ff46acded368c629f35a8b43febad`。`p61_tree_vs_p60.diff` = 0 bytes（byte-identical）。 |
| **F8/F9 修正版確認** | source 內 `launch_fused_qkv_gemm_tile` 係 **1 WG / output element**（`out = item.get_global_id()[0] / wg_size`、`lane = item.get_local_id()[0]`、`wg_size=64`、`hidden` 以 wg_size stride 做 int64 累加）+ **SLM `int64[64]` tree reduce**（`group_barrier` 每步），唔再用 `reduce_over_group(sub_group)`。binary 符號 `launch_fused_qkv_gemm_tile(... nd_item<1>)` 與 prologue `nd_item` 版都在 native binary 中（`nm -C`）；舊版 `get_global_id` 當 output 的 bug 唔在 p61 source。`p10` patch 相容性未變（source 同 p60）。 |
| **build（icpx）** | `p61_build_minharness.sh`：ASan preflight `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p61_minharness_preflight` → **rc=0、0 errors、8 warnings**（全部 `local_accessor::get_pointer() is deprecated`）；native 同命令無 sanitizer、`-O2 -g` → **rc=0、0 errors、8 warnings**。 |
| **md5（p61 build）** | preflight `0609886b32b5cb3fd299e9c10c64ff8f`、native `08e0d53892e8a730a93b0ca932df14f3`；`dit_perf_opt.cpp dd7215aa…`、hpp `742bd96e…`、harness `c96ff46a…`。 |
| **native = 真 native** | native：`nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**、`strings … | grep -ci DeviceSanitizer` = **0**、`ldd` 無 libasan。preflight：`nm … | grep -ci __asan` = **688**。 |
| **ASan --no-gpu preflight** | `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p61_minharness_preflight --no-gpu` → **rc=0、wall 1.288985832 s**（budget 60 s）；`ref_kv(h_dlw) ok=1 host_ms=155.369`、`ref_mlp(h_dlw) ok=1 host_ms=309.130`、`gate failures=0`；無 ASan error。 |
| **B70 baseline（run 前，04:23:59Z）** | `engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`、GPU util 0%、GPU mem 228 MiB、`avail_mib=29,802`、uptime **2d19:43**（無 reboot）、無殘留 xpu_p*/sim_p* process。 |
| **單次 native KV-only R=1 run（`minharness_kv_p61`）** | `p61_run_minharness.sh minharness_kv_p61 150`：`timeout -k 45 --signal=INT 150 ./bin/xpu_p61_minharness_native --R 1`（單 process/queue/handle、無 ASAN_OPTIONS、`SYCL_PI_LEVEL0_TRACING=0`、0.5 s xpu-smi + 0.5 s host-mem monitor、before/after gate）。**rc=1、wall 0.817944705 s**（<< 150 s）。**pointer audit OK**、`fused_kv ok=1 err='' launches=3 wall_ms=277.504`（3 launches；H2D 14.7 ms、memsets 0.8 ms、ref_kv 23.1 ms、D2H 0.3 ms、compare 1.3 ms；stage budgets 全部未爆）。**KV 三 gate 全 FAIL、`SUMMARY: gate failures=3`**。 |
| **KV 數字（fused vs host ref）** | **KV q** relL2 **9.784885e-01** maxabs 3.753906e+00 cos **0.20674712** finite=1 n=7168 gate=**FAIL**；**KV k** relL2 **1.000000e+00** maxabs 3.515625e+00 cos **0.00000000** finite=1 n=458752 gate=**FAIL**；**KV v** relL2 **1.000000e+00** maxabs 5.414062e+00 cos **0.00000000** finite=1 n=458752 gate=**FAIL**。`RESULT R=1 [KV-ONLY]: kv[q k v] relL2 9.784885e-01 1.000000e+00 1.000000e+00 | model wall kv=277.5ms ref_kv=23.1ms | finite q=1 k=1 v=1`。 |
| **特徵解讀** | `compare()`：`relL2=sqrt(Σd²/Σb²)`（b=ref）；`cos` 只在 `na>0 && nb>0` 時計。**k/v relL2 剛好 1.000000e+00 + cos 剛好 0.00000000 ⇒ na=Σa²=0 ⇒ device 輸出 k/v 全部係 0**。q 非零但唔對（device norm ≈ 0.22× ref、ρ≈0.0485）。對比 p60：q/k/v 全部「非零垃圾」（1.2787/1.4950/0.9900）。**F8/F9 之後 q 有寫但錯、k/v 變全 0**。 |
| **run 時 GPU/VRAM/host RAM** | 0.5 s monitor：3 個 RAW 樣本（0.22/0.21/0.23 s elapsed；run 只有 0.818 s → 樣本少）。GPU util 全 0%（樣本皆 0）；GPU mem：avg 322/min 228/max 415 → 488 → 415，sample current 415/488/415 MiB → **peak 488 MiB**（xpu-smi 的 avg/min/max 欄位；遠 << 28 GiB）；power ~59 W、freq 1200 MHz、temp 44°C。host avail（0.5 s）：29,879 → 29,897 → **29,529（min）** → 29,761；gate before 29,877 → after 29,762；收尾 ~30,027。單 process、無壓力。 |
| **事故/停止** | **無 incident**：resets **3→3**、Oops **0→0**、OOM **2→2**、zombies **0→0**、healthy **3→3**、uptime 連續（無 reboot）、無 segfault、無 timeout（0.818 s << 150 s）、dmesg 無新條目（最後仍是 p57 的 `238068.758493 ccs` reset）。rc=1 = parity gate FAIL（唔係 timeout / audit / wrapper error）。依規則**立即停手：未重試、未跑第二次、未跑 MLP/`--suite`、未再開 GPU job**。 |
| **收尾狀態（run 後，04:27:19Z）** | resets **3**、oops **0**、oom **2**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime **2d19:47**、MemAvailable 30,027 MiB。**B70 保持開機、GPU idle、owner healthy**。**`/tmp/xuan-xpu-p61` 保留**（含 `runs/minharness_kv_p61/`、`bin/`、`logs/`、`p61_*.sh`）；`/tmp/xuan-xpu-p60`、`p59`、`p58`、`p57`、`p56`、`p54`、`p52` 保留。**未 commit**。 |
| **fused parity** | **FAIL（F8/F9 修正版，首次上 GPU）**：q/k/v relL2 0.9785/1.0000/1.0000、cos 0.2067/0/0；k/v 係全零輸出特徵。**MLP 未量測**（依任務只做 KV-only；`--mlp` 未跑）。 |
| **剩餘（Phase 62）** | 靜態追查 + stage-level dump（唔可以盲試）：queue out-of-order（`q.is_in_order()=0`，USM 無依賴）→ 建議 in-order queue / event 依賴；GEMM `if (out>=total) return;` 在 barrier 前（今次 total=21504 係 64 倍數所以唔觸發，但係 latent bug）；查 GEMM `n∈[inner,3·inner)` 區域是否真係寫出（q 有寫、k/v 冇 → 可能 GEMM output 只寫 `n<inner`）；查 kernel-3 讀 `krow/vrow` 是否 0。其它 pending 不變（MLP、timing/chunk_rows、fused A/B、end-to-end vs omni、p50c/d/e、av-vd、attention、B18/B19、phase51-integration.patch）。**reset baseline 仍 3**。詳見 §4–§5。 |

---

## 1. 背景 / 本階段目標（item 203）

- 主人方向：繼續 B70 GPU 對 MiniMax-H3 的仿 tela 優化；reset baseline 3、健康（SSH OK、GPU idle 228 MiB、0 zombie、owner healthy 3、Oops 0、無 reboot）。
- Phase 60：並行化 kernels compile/preflight pass；唯一一次 native KV-only R=1 run rc=1（q/k/v gate 全 FAIL、relL2 1.2787/1.4950/0.9900、cos 0.128/0.176/0.143）；無事故；即停手。之後定位/修 F1/F7/F8/F9（F8/F9 = bot-2 並行 qkv GEMM 映射 bug → 1 WG/output + SLM tree reduce）；F8/F9 修正版 build 好（src `dd7215aa…`、native `24cc57ff…`）**未上過 GPU**。
- 本階段（照任務）：(1) `/tmp/xuan-xpu-p60` copy → `/tmp/xuan-xpu-p61`；確認 F8/F9 修正版位置/對應（md5/符號/源碼），如已 build 直接核對，否則重建；(2) 先 ASan `--no-gpu` preflight（≤60 s；期望 rc=0 ms/s 級）；(3) **唯一一次** native KV-only R=1 GPU run（新 tag `minharness_kv_p61`、`timeout -k 45 --signal=INT 150`、單 process/queue/handle、VRAM<28GiB、host RAM headroom、預期 ms/s 級；先 baseline gate；量 q/k/v relL2/cos/maxabs/finite/timing/launches；pass 記錄；fail → 即停手、不 retry、不跑 MLP/full suite）；(4) 收尾 B70 health；(5) 文件 `XPU_PORT_PHASE61.md`、patches `xpu/phase61/patches/`、logs/results `samples/p61_minharness/`；不 commit；不得傳私密資料。

---

## 2. 工作樹 / F8/F9 修正版核對 / build / preflight

### 2.1 `/tmp/xuan-xpu-p61` 內容（B70，保留）

- 由 `/tmp/xuan-xpu-p60` `cp -a`（`runs/` 清空並重建、舊 `runs_driver_p59.out` 移除；p60 tree 内的 `p60_*.sh`、`sim_p5*`、`sim_p6*`、`site/`、`patches/`、`bin/` 全部照 copy，未改）。
- **源碼與 Phase 60 final 完全相同**：`src/dit_perf_opt.cpp dd7215aad3be2f8a32b3983374ca4335`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp 742bd96e4178a2f6c1cafa5b9b5bfd01`、`src/xpu_p57_fused_small_test.cpp c96ff46acded368c629f35a8b43febad`、`src/xpu_p58_minharness_test.cpp`（同 p60，未用）。
- **p61 tree 新增（只係 scripts）**：`p61_build_minharness.sh`、`p61_preflight.sh`、`p61_run_minharness.sh`（由 p60 對應 scripts 改：`R=/tmp/xuan-xpu-p61`、binary `xpu_p61_minharness_{native,preflight}`、tag 預設 `minharness_kv_p61`；其餘安全設定與 p60 相同）。
- `p61_tree_vs_p60.diff`（worktree `xpu/phase61/patches/`）＝ **0 bytes** → tree 與 Phase 60 final byte-identical。
- `/tmp/xuan-xpu-p61/bin/` 內有：舊 copy 的 `xpu_p57/p58/p59/p60_*` binary（未用）＋ **新 build 的 `xpu_p61_minharness_native`（`08e0d538…`）與 `xpu_p61_minharness_preflight`（`0609886b…`）**。
- 未改 `/tmp/xuan-xpu-p60`、`p59`、`p58`、`p57`、`p56`、`p54`、`p52`、bot-2、NIMNIM 原檔；未改 owner venv／`~/h3-intel`／系統套件／模型；未 commit。

### 2.2 F8/F9 修正版確認（source / 符號）

- **source**（`src/dit_perf_opt.cpp`，`dd7215aa…`；與 `xpu/phase60/patches/p60_dit_perf_opt_parallel_kernels.patch` 對得上）：
  - `launch_fused_qkv_gemm_tile`：`const size_t wg_size = 64;`、`groups = ceil(total/wg_size)`、`local_accessor<int64_t,1> red(range<1>(wg_size), h)`、`nd_range<1>(range<1>(groups*wg_size), range<1>(wg_size))`；kernel 內 `out = item.get_global_id()[0] / wg_size`（= work-group → output element）、`lane = item.get_local_id()[0]`、`for (k = lane; k < hidden; k += wg_size) acc += (int64)ar[k]*(int64)wr[k];`；`s[lane] = acc; group_barrier(item.get_group()); for (stride = wg_size/2; stride>0; stride>>=1) { if (lane<stride) s[lane] += s[lane+stride]; group_barrier; }`；`if (lane==0) qkv_out[r*qkv_combined+n] = (__hip_bfloat16)((float)s[0]*as*bs);`。**即 1 WG/output + SLM int64 tree reduce**（P60-F8/F9）。
  - 其餘 kernel：prologue（1 WG/row WG=256、`nd_item<1>`）、MLP（1 WG/row）、final modulate（1 WG/row）；RoPE/final tile/gather 仍 plain `range`；`local_accessor` 係 per-WG。WI cap（P60-F6）為 `max(R*256, R*3*inner, R*heads)`（R=1 → 21504）。
  - host reference 只有 F7 一行改動（V 取 `vrow[h*D+d]`；不變）；其餘 host ref 與 p59 同。
- **binary**：`nm -C bin/xpu_p61_minharness_native | grep qkv_gemm` → `xpu_dit_perf_opt::detail_kernels::launch_fused_qkv_gemm_tile(...)::{lambda(sycl::_V1::handler&)…}::{lambda(sycl::_V1::nd_item<1>)#1}`（**nd_item 版本**，即 1 WG/output 的 F8 新版；p59 的版本係 `id<1>`）；prologue 亦係 `nd_item<1>` 版本。`strings` 見到 `launch_fused_qkv_gemm_tile` 等。→ **F8/F9 修正的 source 確實入咗 binary**。
- **p10 patch 相容**：source/hpp 與 p60 相同（hpp doc-only 742bd96e…），所以 `p10-dit-fused-integration.patch`（69b649bc…）相容性不變（Phase 60 已 7/7 hunk context match）。

### 2.3 build（icpx）與 md5（p61 tree，B70）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I /tmp/xuan-xpu-p61/include -I …/include/xpu_dit_perf_opt -I …/src …/src/xpu_p57_fused_small_test.cpp …/src/dit_perf_opt.cpp -o bin/xpu_p61_minharness_preflight` → **rc=0、0 errors、8 warnings**（全部 `'get_pointer' is deprecated: local_accessor::get_pointer() is deprecated, please use get_multi_ptr()`；與 p60 同款）。log `logs/minharness_preflight_build.log`（8,326 B）。 |
| native build | 同命令去 sanitizer、改 `-O2 -g`，`-o bin/xpu_p61_minharness_native` → **rc=0、0 errors、8 warnings**（同款）。log `logs/minharness_native_build.log`（8,326 B）。 |
| 工具鏈 | `icpx` 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5 | preflight **`0609886b32b5cb3fd299e9c10c64ff8f`**、native **`08e0d53892e8a730a93b0ca932df14f3`**；`dit_perf_opt.cpp dd7215aa…`、hpp `742bd96e…`、harness `c96ff46a…`。 |
| 模式確認（native 非 ASan） | native：`nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**、`strings … | grep -ci DeviceSanitizer` = **0**、`ldd` 無 libasan。preflight：`nm … | grep -ci __asan` = **688**。device path 拒絕 ASan build 的守門（`g_asan_build` → `REFUSING …` → rc=6）未改。 |

### 2.4 ASan `--no-gpu` preflight（runtime；timeout ≤60 s）

命令：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p61_minharness_preflight --no-gpu`（單 process；B70 CPU；無 queue/無 device）。

```
rc=0 wall_s=1.288985832
[harness] asan_build=1 no_gpu=1 run_mlp=0 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 155.4 ms
ref_kv(h_dlw) ok=1 err='' host_ms=155.369
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 309.1 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=309.130
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```

- **rc=0、wall 1.289 s**（與 p60 F8/F9 版 1.294 s、p59 1.274 s 同級）；無 ASan error/warning。log 另存 `logs/preflight_nogpu.log`（B70 `/tmp/xuan-xpu-p61/logs/`）。
- **依規則：preflight pass 先至做 GPU run**（已做）。

### 2.5 queue 性質（B70 實測，CPU-side 檢查）

```cpp
// /tmp/qtype_check.cpp（B70，icpx -fsycl -O0；無 GPU work，只建 queue）
sycl::device d(sycl::default_selector_v); sycl::queue q(d);
std::printf("in_order=%d\n", (int)q.is_in_order());
→ in_order=0
```

harness 用 `static sycl::queue q;`（SYCL 2020 default = **out-of-order**）。`launch_fused_kv_projection` 內三次 `q.submit(...)` 的 event 被丟棄、只用最後 `q.wait()`。USM pointer 冇 buffer 依賴 → out-of-order queue 下三個 kernel **冇強制次序**。呢個係 Phase 61 靜態發現之一（見 §4）。

---

## 3. 單次 native KV-only R=1 run（B70 GPU）

### 3.1 前置 baseline gate（04:23:59–04:24:04Z）

- `engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`；GPU util **0%**；GPU mem **228 MiB**（avg/min/max 228）；`avail_mib=29,802`（gate before 29,877）；uptime **2d19:43**（無 reboot）；無殘留 xpu_p*/sim_p*/minharness/timeout process。
- 規則：任何 segfault/timeout/reset(3→4)/Oops/SSH hang → 立即停手、不再重試；parity gate FAIL → 記錄數字、停手、不 retry。單 process/queue/handle；無 ASan；無 model 載入。

### 3.2 執行（04:24:05–04:24:06Z；**唯一一次**）

`p61_run_minharness.sh minharness_kv_p61 150`（worktree `samples/p61_minharness/p61_run_minharness.sh`；安全設定同 p60：0.5 s monitor、before/after gate、`timeout -k 45 --signal=INT 150`）：

- `timeout -k 45 --signal=INT 150 /tmp/xuan-xpu-p61/bin/xpu_p61_minharness_native --R 1`（單 process/queue/handle；`SYCL_PI_LEVEL0_TRACING=0`；無 ASAN_OPTIONS）。
- env_snapshot：bin md5 `08e0d538…`、module `dd7215aa…`、hpp `742bd96e…`、harness `c96ff46a…`、`icpx 2026.2.1`、g++ 13.3.0、`ASAN_OPTIONS=<unset>`。
- run dir：`runs/minharness_kv_p61/{harness.log, gate.log, mon.log, host_mem.log, rc.txt, wall.txt, env_snapshot.txt}`。

`harness.log`（rc=**1**、wall **0.817944705 s**；全部 unbuffered）：

```
[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)   → END 23.1 ms   ref_kv(h_dlw) ok=1 err='' host_ms=23.102
[STAGE] H2D copies BEGIN → END 14.7 ms
[STAGE] device memsets BEGIN → END 0.8 ms
pointer audit OK: host dlw=0x7ffd383f4dc8 device dlw=0x7ffd383f4b20 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms) → END 277.5 ms
fused_kv ok=1 err='' launches=3 wall_ms=277.504
[STAGE] D2H q/k/v BEGIN → END 0.3 ms
[STAGE] compare KV BEGIN → END 1.3 ms
KV q             relL2=9.784885e-01 maxabs=3.753906e+00 cos=0.20674712 finite=1 n=7168 gate=FAIL
KV k             relL2=1.000000e+00 maxabs=3.515625e+00 cos=0.00000000 finite=1 n=458752 gate=FAIL
KV v             relL2=1.000000e+00 maxabs=5.414062e+00 cos=0.00000000 finite=1 n=458752 gate=FAIL
RESULT R=1 [KV-ONLY]: kv[q k v] relL2 9.784885e-01 1.000000e+00 1.000000e+00 | model wall kv=277.5ms ref_kv=23.1ms | finite q=1 k=1 v=1
SUMMARY: gate failures=3
```

- **rc=1**＝harness `main` 的 `g_fail ? 1 : …`（3 個 KV parity gate FAIL），唔係 timeout（0.818 s << 150 s）、唔係 audit（`pointer audit OK`）、唔係 wrapper error（`fused_kv ok=1`）、唔係 kernel fault（finite=1、無 reset）。
- **launches=3**：prologue（R×256=256 WI）、GEMM（R×qkv_combined / wg_size=64 → 336 groups = 21504 WI）、RoPE（R×heads=56 WI）。`wall_ms=277.504`（對比 p60 366.833 ms、p59 249.103 ms；今次 277.5 ms —— 數字本身不能講「正確與否」，要 pass 才有意義）。
- **KV 數字**：q relL2 0.9784885（cos 0.2067）、k relL2 1.0000000（cos 0.00000000）、v relL2 1.0000000（cos 0.00000000），全部 finite=1、n=7168/458752/458752；全部 FAIL（gate 3e-3）。
- **特徵解讀**：`compare()` 中 `relL2 = sqrt(Σ(a−b)² / Σb²)`；`cos` 需要 `na=Σa²>0`。「relL2 剛好 1.0 + cos 剛好 0」⇒ a≡0（device 輸出 k/v 全部係 0）。q 非零但唔對：由 relL2=0.9784885、cos=0.20674712 反推 ρ=‖a‖²/‖b‖² ≈ **0.04854**（device 向量 norm ≈ 0.22× ref；方向 cos 0.207）→ q 有寫出但數值大多唔對（大部分輸出接近 0 或錯位）。

### 3.3 事故 / health（跑前 → 跑後）

- `gate.log`：before 04:24:04Z → `engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 avail_mib=29877 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1`；after 04:24:06Z → `engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 avail_mib=29762 GPU util 0% GPU mem avg 322/min 228/max 415/current 228 xpu-smi ps nodata=1`；**RESET_BEFORE=3 RESET_AFTER=3**。
- `mon.log`（0.5 s）：3 個 RAW 樣本（0.22/0.21/0.23 s）。GPU util 全 0%；GPU mem：avg 322/min 228/max 415（cur 415）→ 488 → 415；**peak 488 MiB**（xpu-smi avg/min/max 欄位，遠 << 28 GiB）；power ~59 W、freq 1200 MHz、temp 44°C。
- `host_mem.log`（0.5 s）：29,879 → 29,897 → **29,529（min）** → 29,761；gate before 29,877 → after 29,762；收尾 ~30,027。單 process，無壓力。
- 收尾（04:27:19Z）：resets **3**、oops **0**、oom **2**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime **2d19:47**（無 reboot）、dmesg 最後仍是 `238068.758493 ccs` reset（無新條目）、無殘留 xpu_p61 process。
- **停止**：parity gate FAIL → 依規則立即停手；**未重試、未跑第二次、未跑 MLP / `--suite`**；未 reboot/poweroff；未 commit。B70 保持開機、GPU idle、owner healthy。

---

## 4. 說明 / 評述（今次 FAIL 的靜態含義與候選根因）

> **以下全部係 B70 CPU 靜態閱讀（無再開 GPU job）**；p61 只准一次 run，已用完。Phase 62 要先做 stage-level dump（CPU replica 或一次 gated run 先做），唔好盲試。

1. **「k/v 全零」的含義**：k/v 只在 kernel-3（RoPE-gather）寫出：`k_out[orow*inner + h*D + d]`、`v_out[orow*inner + h*D + d] = vrow[d]*vscale`。但在此之前 harness 做過 `q.memset(d_k,0,…)`、`q.memset(d_v,0,…)`（device memsets 0.8 ms）。若 kernel-3 冇寫到 → 讀返 0 → relL2=1、cos=0（吻合）。但 q 由同一 kernel-3 寫出而且非零（cos 0.207）→ kernel-3 **有跑**，並且寫了 `q_out`（n<inner）但好似冇寫到 `k_out/v_out`，或者寫咗都係 0。可能：
   - (2a) **kernel-2（GEMM）只寫了 `n<inner`（q 區），`n∈[inner,3·inner)`（k/v 區）仍然係 0**（若 out 映射/bounds 有分界 → 例如 `if (out >= total) return;` 的 `total` 唔啱、或者 floor/ceil division 對 `qkv_combined` 唔對，只接受 `n<inner` 的 out；但 `total=R*21504` 係對的）。→ 需要 dump `d_qkv` 三段（前 `inner`、中 `inner`、尾 `inner`）是否只有第一段非零。
   - (2b) **kernel-3 本身**：`qrow = qkv + r*qkv_combined + h*D`；`krow = qrow + inner`；`vrow = qrow + 2*inner` — 呢個 offset 係 `inner=7168`，`qrow` 已 `+h*D`，所以 krow = `qkv + h*D + inner`（正確為 qkv 段 1 的第 `h` 個 head）。`k_out[orow*inner + h*D + d]`、`v_out[orow*inner + h*D + d]` 寫入位置正確。如果 GEMM 寫出了正確 `qkv`，k/v 唔應該 0。→ 仍然係 (2a) 最可疑（q 有寫但 q 的 s[0] 乘 as*bs 变 0? 不，q 非零）。
   - (2c) **`s[lane]` 只寫到 lane 0..63 但 tree reduce 用到 s[lane+stride]，`group_barrier` 次序正確**。唯 `if (out >= total) return;` 在 barrier 前：今次 total=21504=336×64 所以唔會 return（若非 64 倍數會死鎖/UB — **latent bug**，Phase 62 要修）。
   - (2d) k/v 全 0 亦可能係 **kernel-2/3 的執行次序**（out-of-order queue、USM 無依賴）: 如果 kernel-3 在 kernel-2 之前跑（讀到 d_qkv 全 0 → q/k/v 全 0，包括 q 都應 0；但 q 非零、k/v 0 → 唔係完全亂序；可能係 q 部分被寫咗、k/v 未寫）。呢個 hazard 同 p59/p60 一樣存在，但 p59 的 scalar-WI kernel 量測與 CPU replica **逐位吻合**，所以之前冇暴露；F8/F9 的 kernel 結構唔同（nd_range + SLM）可能有新時序。**確定性修法**：queue 改 `sycl::property::queue::in_order`（或每個 submit 後 `ev.wait()` / 用 event 串接依賴）。呢個係最重要、成本最低的一步。
2. **q 唔對（非零但 cos 0.207、ρ≈0.0485）**：如果 kernel-1（prologue）或 kernel-2 的 GEMM 有任何次序/映射問題，q 亦會錯。注意 q 的 relL2 0.9785 同 p60 的 1.2787 唔同（p60 係 bot-2 原版 mapping bug 的數字）；p61 q 有部分正確（cos 0.207 > 0.128 但遠 <1）。呢個 φ 需要 dump 對照。
3. **F1/F7/F8/F9 的靜態驗證仍然成立**：CPU replica（p60 §2.6）顯示「映射正確的 kernel + F1 + F7」→ q/k/v ≈1.6e-3；今次 p61 的 source 的確係嗰個版本（md5 對）。所以 if (a) 次序、(b) 防 barrier 的 early-return（非 64 倍數）或 (c) 某 stage 的實際輸出 係不符預期，就係剩餘問題。**唔可以由此判斷 F8/F9 的 reduce 對唔對** —— 要 stage dump。
4. **其它待覆核（Phase 62 前靜態建議）**：MLP kernel-4 的並行版同樣係 bot-2 prototype 改寫（1 WG/row WG256、swbuf/swq8/groupbuf SLM 72,704 B、hidden_per_wi down GEMM）— 未上 GPU；final modulate 亦然。`launch_fused_mlp_swiglu` 仍 allocate `d_fc1`（未用）但無害。**`q.wait()` 之後 `sycl::free(d_qi8…)` 之前冇 exception 處理** — 若 kernel 出錯，free 前要 wait；今次冇事。
5. **對安全規則的提醒**：今次 3 個 kernel、launches=3、0.818 s、VRAM peak 488 MiB、host avail min 29,529 MiB — 全部安全無事故；但下次如果再 FAIL 一定要即停記數，唔好連續試。**reset baseline 仍 3**。

---

## 5. 剩餘（Phase 62 / 交接）

1. **Phase 62 第一步（靜態，唔用 GPU）**：
   - 用 **CPU replica**（p60 的 `sim_p60.cpp` 係 scalar 語義模型）加 **stage-level dump**：prologue 的 qi8/qscale（是否與 host ref 的 rowwise_quant_i8 一致）、qkv bf16 三段（n<inner、inner..2inner、2inner..3inner）是否只有第一段非零、RoPE 前後的 q/k/v、rope 的 qn/kn/cos/sin。最直接：喺 harness 的比較前加 `d_qkv` dump（但需要一次 GPU run）→ 或者用 CPU replica 直接模擬 p61 的 kernel 語義（1 WG/output + SLM tree reduce）對 host ref → 確認「正確映射」下的數字是否 ~1.6e-3（p60 已做過，但當時的 replica 係 scalar 模型，冇模擬 out-of-order queue 與 nd_range 的 barrier/early-return）。
   - **修 (a) queue**：`sycl::queue q{sycl::property::queue::in_order()};` 或者 `q.submit(...)` 保留 event 並 `ev.wait()`（或 `handler.depends_on`）將三個 kernel 串成依賴鏈。呢個係潛在的確定性缺陷，成本低。
   - **修 (b) barrier 前 early-return**：`if (out >= total) return;` 出現在 `group_barrier` 之前（`wg_sum_reduce`/`wg_max_reduce` 用了 caller 的 `reduce` SLM，但 GEMM 用的是自己的 `red`）；若 `groups*wg_size != total` 時最後一個 WG 的 `out >= total` 會 return 導致 divergent barrier。今次 total=21504 整除 64 所以唔觸發，但 R 唔係 1 或以別的 dims 時會中。修法：`total_pad = groups*wg_size`，讓「extra」WI 都參加 barrier 但唔寫 output（或者 `if (out >= total)` 改為設 `acc=0` 參與 reduce，最後唔寫）。
   - **靜態核對 p10 / hpp 相容**：source/hpp 同 p60 相同（已核）。
2. **MLP kernel-4 / timing / chunk_rows**（pass 之後才做）：`--mlp --R 1`（stage budget 120 s；先 `--no-gpu` preflight）；MLP 並行 kernel（WG256/SLM 72.7 KB）同樣係 bot-2 prototype → 同 KV 一樣要先靜態 review（SLM 佈局、映射、`w_gate`/`w_up` scale 偏移 `w.wfc1.scale + ffn`）。`chunk_rows` 可達性：KV `R*3*inner ≤ 98,304 → R≤4`；MLP `R*256 ≤ 98,304 → R≤384`；final modulate `rows≤384`；final tile `R*out_dim≤98,304`；final gather `n*OUT≤98,304`；default chunk_rows=8192 仍 fail-closed。
3. **fused A/B / end-to-end vs omni**：P10_USE_FUSED_KV/MLP/FINAL default off、validated dense path bit-identical（今次只改 host ref V 與 detail_kernels）；Phase 61 後才做 A/B、per-step timing、與 omni 差距。
4. **若 Phase 62 仍 fail**：用 CPU replica 加 stage-level dump 逐 stage 對照；睇 GEMM SLM reduce 係唔係還未啱（e.g. `sycl::group_barrier(item.get_group())` 與 `red` 的 barrier 次序、`wg_size` 64 的合法 local size 在 B70 max WG 1024 OK）；亦可以改用 `sycl::reduce_over_group(<sub_group>, …)` + 每 sub-group 寫 SLM 再 reduce；或者將 kernel-2 改回 1 WI/elem (p59 版) 並同 host ref 對（p59 版量測同 replica 逐位吻合 → 佢係「語義上正確」的參考點）。
5. **其它 pending**：p50c/d/e 驗證、`av-vd`/`video-vae-encode` GPU parity、attention 重設計（Phase 54 fail band）、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity。**reset baseline 現為 3**（任何 reset 3→4 立即停手）。
6. **設備層面建議**：今次 0.5 s 取樣 monitor 只見到 3 個 run-中樣本（run 只有 0.82 s）— 若下次要更細的 timing/VRAM，0.25 s 亦可（xpu-smi stats 讀取唔影響 GPU 工作）。仍係「never die with kernels in flight」（INT 先、45 s KILL grace、unbuffered、stage budget）。

---

## 6. 檔案 / 交付

- 工作樹新增：`XPU_PORT_PHASE61.md`（本檔）；`xpu/phase61/patches/{p61_tree_vs_p60.diff (0 bytes), p61_scripts_vs_p60.patch (2,856 B), README.md}`；`samples/p61_minharness/{p61_build_minharness.sh, p61_preflight.sh, p61_run_minharness.sh, tree/{dit_perf_opt.cpp (dd7215aa…), dit_perf_opt.hpp (742bd96e…)}, logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}, runs/minharness_kv_p61/{gate.log, rc.txt, wall.txt, env_snapshot.txt, harness.log, mon.log, host_mem.log}}`。
- B70 `/tmp/xuan-xpu-p61` 保留（含 `bin/`、`logs/`、`runs/minharness_kv_p61/`、`p61_*.sh`、`src/`、`include/`、`patches/`、`sim_p59*`、`sim_p60*`）；`/tmp/xuan-xpu-p60`、`p59`、`p58`、`p57`、`p56`、`p54`、`p52` 保留、未改。
- bot-2 / NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型未改；owner 容器未停/重啟；未 reboot/poweroff；未 commit；無私密資料。
- 給 NIMNIM / Phase 62：p61 的發現（k/v 全零特徵、out-of-order queue `is_in_order()=0`、barrier 前 early-return latent bug）與 p60 的三個語義發現（F1 同 NIMNIM 診斷一致；F7 host ref V；F8/F9 bot-2 GEMM 映射）已留在 worktree；bot-2 的 `xpu_p57_kv_minimal_test.cpp` 未 build/未用。

---

## 7. 附錄：時間線（B70）

1. 04:22:51Z health baseline：resets 3、oops 0、oom 2、zombies 0、healthy 3、avail 30,016 MiB、GPU idle 228 MiB、uptime 2d19:42。
2. 04:22:5x `cp -a /tmp/xuan-xpu-p60 /tmp/xuan-xpu-p61`；`runs/` 清空；md5 核對＝p60 final（dd7215aa… / 742bd96e… / c96ff46a…）。
3. 04:22:5x 寫 `p61_build_minharness.sh` / `p61_preflight.sh` / `p61_run_minharness.sh`。
4. 04:23:0x build：preflight rc=0、native rc=0（0 errors、各 8 warnings）；native `08e0d538…`（0 ASan symbols）、preflight `0609886b…`（688 `__asan`）。
5. 04:23:1x ASan `--no-gpu` preflight：rc=0、1.289 s、gate failures=0。
6. 04:23:59Z 再 check baseline（resets 3、oops 0、oom 2、zombies 0、healthy 3、avail 29,802 MiB、GPU idle 228 MiB、no leftover）。
7. 04:24:05–04:24:06Z **唯一一次** `minharness_kv_p61` run：rc=1、wall 0.818 s、resets 3→3、無事故；KV q/k/v relL2 0.9785/1.0000/1.0000、cos 0.2067/0/0（k/v 全零特徵）；`fused_kv ok=1 launches=3 wall_ms=277.504`；`SUMMARY: gate failures=3`。
8. 04:24:1x 收尾 health：resets 3、oops 0、oom 2、zombies 0、healthy 3、GPU idle 228 MiB、avail 29,865 MiB、no leftover。
9. 04:24–04:30 靜態：確認 queue `in_order=0`（B70 實測）；讀 source 確認 F8/F9 版本、barrier 前 early-return、`compare()` 的 zero 特徵解讀；`nm` 確認 binary 內 nd_item kernel；artifact tar 回傳至 worktree。04:27:19Z 最後 health check：resets 3、oops 0、oom 2、zombies 0、healthy 3、avail 30,027 MiB、GPU idle 228 MiB、uptime 2d19:47、無新 dmesg 條目。
