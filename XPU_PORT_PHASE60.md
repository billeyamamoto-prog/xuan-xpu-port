# XPU 第六十階段：並行化 fused kernels 上 B70 compile → ASan 預檢 → 單次 native KV-only R=1 run → **parity gate FAIL（rc=1；relL2 1.28/1.50/0.99；cos ~0.13）＋ CPU replica 重現 p59 數字並找到根因（已收錄 p60 fixes；Phase 61 再單次 run）**

日期：2026-12-25（CST 11:53–12:15；UTC 03:53–04:15）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p60`（**保留**）· `/tmp/xuan-xpu-p59`（保留、未改）· `/tmp/xuan-xpu-p58`、`p57`、`p56`、`p54`、`p52` 未改 · bot-2 / NIMNIM 原檔未改（唯讀參考）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、dnnl 2026.1.1、g++ 13.3.0。B70 SSH OK。

> **本階段結論**：由 `/tmp/xuan-xpu-p59` `cp -a` 出 `/tmp/xuan-xpu-p60`，把外鄉人（bot-2）Phase 57 follow-up 的 **並行化 detail_kernels** 接到 p59 validated wrapper/API（簽名不變，p10 patch 仍 exact apply），compile（native+ASan 皆 rc=0）、ASan `--no-gpu` preflight rc=0（1.294 s），然後做**唯一一次** native KV-only R=1 run（`minharness_kv_p60`，`timeout -k 45 --signal=INT 150`、單 process/queue/handle、無 ASan、無 model 載入）：**rc=1、wall 0.9031 s、無事故**（resets 3→3、Oops 0、OOM 2、zombies 0、owner healthy 3、GPU idle 228 MiB、VRAM peak 674 MiB、host avail min 29,539 MiB），**pointer audit OK、`fused_kv ok=1 err='' launches=3 wall_ms=366.833`**（3 launches、366.8 ms、finite），但 **KV q/k/v 三個 parity gate 全部 FAIL**：q relL2 **1.278699e+00**（maxabs 6.275391, cos 0.12829353）、k **1.495043e+00**（maxabs 10.17480, cos 0.17580403）、v **9.900279e-01**（maxabs 5.414062, cos 0.14305929），three finite=1 → `SUMMARY: gate failures=3`。依安全規則（parity FAIL → 立即停手、不 retry）**已即停：未重試、未跑 MLP/`--suite`、未再開任何 GPU job**。
> **本階段另做（B70 CPU、非 GPU）**：寫了一個 B70 CPU 的 scalar replica（`sim_p59.cpp` / `sim_p60.cpp`，`icpx -fsycl -O2`、**不建 queue、不碰 GPU**）逐行重建 p59/p60 device kernel 的語義並對 host ref 比對，**幾乎逐位重現 p59 GPU 量測**（q 0.7908 / k 0.7787 / v 1.080445 vs GPU 0.7907533 / 0.7785792 / 1.080445；v maxabs 4.867188 完全一致）。逐因子切換後定位到 **三個語義根因**并全部收錄在 p60 tree：**(F1) p59/p60 prologue 的 quant `row_max` 係在 ConvRot 之前計（host ref `hadamard_convrot_f32` 之後才 `rowwise_quant_i8` 取 max）→ 改到 ConvRot 之後**；**(F7) 是 host reference `ref_kv_projection` 的 V 取錯（`vrow[d]` 而 `vrow = qrow + 2*inner` 唔係 head-offset；validated p10 `gather_qkv_f16_rows` 係逐 element、即每 head → host ref 應為 `vrow[h*D + d]`，device kernel-3 的 `vrow[d]`（qrow 已 head-offset）係正確）→ 修 host ref（oracle）**；**(F8/F9) bot-2 的並行 qkv GEMM kernel 用 `get_global_id()` 當 output element 但 `reduce_over_group(sub_group)` 縮減近鄰 lane → 每個 sub-group 混合 32–64 個唔同 output → 改成「1 work-group / output element + SLM tree reduce」（bot-2 原碼從未 compile 過，今次 B70 才對到）**。CPU replica 顯示 F1+F7 後 q/k/v relL2 ≈ **1.61e-3 / 1.63e-3 / 1.69e-3**（cos 0.9999987 / 0.9999987 / 0.9999986，全部 ≤ 3e-3 gate）；F8/F9 的 GEMM 修正後 tree compile rc=0、ASan preflight rc=0（1.294 s）。**F8/F9 之後未再做 GPU run**（本階段只准一次、已用完；依規則 fail 即停）。**下一步（Phase 61）**：同一單次安全設定（新 tag、INT+45 s grace）跑已修的 p60 tree；預期 pass；若 pass 才做 MLP kernel-4/timing/chunk_rows。詳見 §4–§6。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p60 tree** | `/tmp/xuan-xpu-p60/`（由 `/tmp/xuan-xpu-p59` `cp -a`；`runs/` 清空）。`src/dit_perf_opt.cpp` **md5 `dd7215aad3be2f8a32b3983374ca4335`**（含 P60-F1/F7/F8/F9；p59 原為 `601616a1…`）、`include/xpu_dit_perf_opt/dit_perf_opt.hpp` **`742bd96e4178a2f6c1cafa5b9b5bfd01`**（doc-only 更新，signatures 未改）、`src/xpu_p57_fused_small_test.cpp` **`c96ff46acded368c629f35a8b43febad`**（= p59，未改；audit fix 已在）。`patches/`（p57-minharness、p57-kernel-body-fixes、p59 audit fix 未改）+ 新增 `patches/p60_*`；`p60_build_minharness.sh`、`p60_preflight.sh`、`p60_run_minharness.sh`；`sim_p59.cpp`、`sim_p60.cpp`、`sim_p59/`、`sim_p60/`（B70 CPU replica）；`logs/`；`runs/minharness_kv_p60/`。`/tmp/xuan-xpu-p59`、`p58`、`p57`、`p56`、`p54`、`p52` 未改。 |
| **bot-2 最新並行化 base 檢視** | `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt/{src/dit_perf_opt.cpp，md5 614b86e5…，1601 行；include/dit_perf_opt.hpp 0c1cf81b…}`、`PHASE58-NOTES.md`、`xpu_p57_kv_minimal_test.cpp`（cfd11c2a…）、`p10-dit-fused-integration.patch`（**md5 69b649bc… 與 Phase 59 相同、未變**）。**問題：bot-2 係「prototype」rewrite，從未 compile 過**：wrappers 把 qi8/qscale scratch **alias 到 `q_out`/`delta_out`**（會覆蓋 caller buffer）、RoPE wrapper **漏了 `q_out` 參數**（改為 `qkv_out` 並在 RoPE kernel 內寫 `qkv_out` 覆蓋掉 GEMM 的 q）、`kRotDim=64*wscale` 消失、`launch_fused_final_gather_linear` 的 `n` 參數被改名（`int32_t /*n*/`）導致個 `OUT` 變數名唔同、`launch_fused_final_tile` 改了簽名、`sycl::reduce(sub_group,…)` 係錯 API（SYCL 2020 係 `reduce_over_group`）、`item.get_group()` 被 `auto&` 綁定 temporary + `group::barrier()` 唔存在、`std::max({…})` 未 include `<algorithm>`、prologue `local_accessor` 用 `R*slm_per_wg` 誤 allocate。→ **不能照抄 bot-2 的 wrappers**。 |
| **p60 合併策略（所做的事）** | 以 **p59 validated wrappers + p59 kernel API（signatures 不變，p10 patch 仍 exact apply）** 為骨幹；**只取 bot-2 的並行化 kernel 體**進 `detail_kernels`（prologue：1 WG/row WG=256 + SLM reduce；qkv GEMM：1 WG/output WG=64 + SLM tree reduce；RoPE 1 WI/(row,head)；MLP 1 WG/row WG=256 + SLM；final tile/gather 保持 1 WI/elem；final modulate 1 WG/row + SLM reduce）→ 全部以 **`sycl::group_barrier`** 及 **`get_group_id`/`get_local_id`** 正確二維映射寫，**wi cap 改成真實並行 WI**（KV：`max(R*256, R*3*inner, R*heads)`；MLP：`R*256`）fail-closed。validated dense path（toggles default off）與 host reference 除 F7 外 bit-identical（見下）。 |
| **P60-F1（prologue quant max）** | `launch_fused_prologue_tile`：`row_max` 改為 **ConvRot 之後**才計（新 `wg_max_reduce` WG-parallel SLM max；host ref `hadamard_convrot_f32` → `rowwise_quant_i8` 取 max）；`mr<0` → quantized zeros（P60-F2，host ref 慣例，p59 亦然）。 |
| **P60-F7（host reference V oracle 修正）** | `ref_kv_projection` 的 V：`vrow = qrow + 2*inner` 係 V slice 開頭（唔係 head-offset）→ p59 用 `vrow[d]` 等於用 head-0 的 V 餵所有 head（p59 的 C1 fix 文字 `vrow[d], not vrow[h*D+d]` 被誤套到 host ref 上）；**validated p10 `gather_qkv_f16_rows` 係逐 element 全 inner（= 每 head）** → host ref 改成 `vrow[h*D + d]`（device kernel-3 的 `vrow[d]` 本身正確，因 qrow 已 `+h*D`）。 |
| **P60-F8/F9（GEMM 並行映射 + reduce）** | bot-2 的 qkv GEMM kernel：`out` 用 `get_global_id()`（每個 WI 一個唔同 output）但 `reduce_over_group(sub_group)` 只 reduce 同一 sub-group 的 near lanes（XPU 每 WG 64 WI = 2–4 個 sub-group）→ 每個 output 得到 32–64 個唔同 output 的 `acc` 之和 → 全部 qkv 垃圾。改成 **1 work-group / output element**（`out = global_id/wg_size`, `lane = local_id`，stride over hidden by wg_size）、**SLM 64×int64 tree reduce**（唔依賴 `reduce_over_group(<group>, int64)` / native int64 group algorithm）。 |
| **p10 patch** | `/home/node/.orca/bots/bot-2/p10-dit-fused-integration.patch` **md5 `69b649bc7bc54592a01a9cea2336f07a`（未變）**；用 Python 逐 hunk 對 global `xpu/phase10/p10_long_dit.cpp`（md5 8d38ce558ab3a749afd3675ba2aed8e4）→ **7/7 hunks 全部 context match**（無需重套/改動；p10 在 minharness path 不參與 build，只做 API/patch 相容核對）。hpp signatures 未改（diff 只有註解）。 |
| **build（icpx）** | `p60_build_minharness.sh`：ASan preflight `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p60_minharness_preflight` → **rc=0、0 errors、8 warnings**（全部 `local_accessor::get_pointer() is deprecated`）；native 同命令無 sanitizer、`-O2 -g` → **rc=0、0 errors、6–8 warnings**（同款）。script wall ~12 s。 |
| **native = 真 native** | 最後 build（F8/F9 後）native `24cc57ffe235578304ac5d6af4f70496`：`nm -D … | grep -ci asan` = 0、`nm … | grep -ci __asan` = 0、`strings … | grep -ci DeviceSanitizer` = 0、`ldd` 無 libasan；preflight `427f5c6e9262971fef31437249e0b352`：`nm … | grep -ci __asan` = 688。**GPU run 用的 native 係 `642fc97396d1ee6c0df545ebce70b3ec`（pre-F8/F9；見下）**。 |
| **md5（run 時）** | run env_snapshot：bin native `642fc97396d1ee6c0df545ebce70b3ec`、`src/xpu_p57_fused_small_test.cpp` `c96ff46a…`、`src/dit_perf_opt.cpp` `07e1d46b0964a67bf5023027d4117960`（= F1+F7 版，未含 F8/F9）、hpp `742bd96e…`。**之後**加了 F8/F9 → `src/dit_perf_opt.cpp` `dd7215aad3be2f8a32b3983374ca4335`、native `24cc57ff…`、preflight `427f5c6e…`。 |
| **ASan --no-gpu preflight** | （run 前，F1+F7 版）`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p60_minharness_preflight --no-gpu` → **rc=0、wall 1.272447 s**（budget 60 s）；ref_kv 154.7 ms、ref_mlp 309.3 ms、`gate failures=0`。**（最後 build、F8/F9 後）**再跑 → **rc=0、wall 1.294129682 s**（ref_kv 155.0 ms、ref_mlp 309.8 ms、gate failures=0）。與 p59（1.2736 s）同級。 |
| **B70 baseline（run 前）** | 04:09:37–04:09:42Z：`engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`、GPU util 0%、GPU mem 228 MiB（xpu-smi 一時 avg 322/min 228/max 415 — 與 p59 同款的 idle 波動）、`avail_mib=29,967`（gate before 29,974）、uptime **2d19:29**（無 reboot）、無殘留 xpu_p*/sim_p* process。 |
| **單次 native KV-only R=1 run（`minharness_kv_p60`）** | `p60_run_minharness.sh minharness_kv_p60 150`：`timeout -k 45 --signal=INT 150 ./bin/xpu_p60_minharness_native --R 1`（單 process / 單 queue / 單 handle、無 ASAN_OPTIONS、`SYCL_PI_LEVEL0_TRACING=0`、0.5 s xpu-smi + 0.5 s host-mem monitor、before/after gate）。**rc=1、wall 0.903125 s**（<< 150 s）。**pointer audit OK**、`fused_kv ok=1 err='' launches=3 wall_ms=366.833`（launches=3、366.8 ms、within 60000 ms budget）、D2H 0.2 ms、compare 1.3 ms；**KV q/k/v gate 全部 FAIL**；`SUMMARY: gate failures=3`。 |
| **KV 數字（fused vs host ref）** | **KV q** relL2 **1.278699e+00** maxabs 6.275391 cos 0.12829353 finite=1 n=7168 gate=**FAIL**；**KV k** relL2 **1.495043e+00** maxabs 1.017480e+01 cos 0.17580403 finite=1 n=458752 gate=**FAIL**；**KV v** relL2 **9.900279e-01** maxabs 5.414062 cos 0.14305929 finite=1 n=458752 gate=**FAIL**。`RESULT R=1 [KV-ONLY]: kv[q k v] relL2 1.278699e+00 1.495043e+00 9.900279e-01 | model wall kv=366.8ms ref_kv=23.2ms | finite q=1 k=1 v=1`。 |
| **run 時 GPU/VRAM/host RAM** | 0.5 s monitor：6 個 RAW 樣本。GPU util 0%（樣本皆 0）、GPU mem：228 → 415 → **avg 581 / min 488 / max 674 / current 488 MiB**（**peak 674 MiB**，<< 28 GiB）；power 58–60 W、freq 1200 MHz、temp 44°C。host avail（0.5 s 樣本）：29,956 → 29,949 → 29,554 → **29,539（min）** → 29,779；gate before 29,974 → after 29,774；收尾 ~29,900。單 process、無壓力。 |
| **事故/停止** | **無 incident**：resets **3→3**、Oops **0→0**、OOM **2→2**、zombies **0→0**、healthy **3→3**、uptime 連續（無 reboot）、無 segfault、無 timeout（0.903 s << 150 s）、dmesg 無新條目（最後仍是 p57 的 `238068.758493 ccs` reset）。rc=1 = parity gate FAIL（唔係 timeout / audit / wrapper error）。依規則**立即停手：未重試、未跑第二次、未跑 MLP/`--suite`、未再開 GPU job**。 |
| **收尾狀態（run 後）** | 04:09:54Z：resets **3**、oops **0**、oom **2**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime **2d19:29**、MemAvailable ~29.9 GB。**B70 保持開機、GPU idle、owner healthy**。**`/tmp/xuan-xpu-p60` 保留**（含 `runs/minharness_kv_p60/`、`bin/`、`logs/`、`p60_*.sh`、`sim_p5*/`、`sim_p6*/`）；`/tmp/xuan-xpu-p59`、`p58`、`p57`、`p56`、`p54`、`p52` 保留。**未 commit**。 |
| **fused parity** | **已量測（F1+F7 版 native，未含 F8/F9），FAIL**：q/k/v relL2 1.28/1.50/0.99、cos 0.13/0.18/0.14（比 p59 的 0.79/0.78/1.08 更差，因一併中了 F8 的 GEMM 映射 bug）。**MLP 未量測**（依任務只做 KV-only；`--mlp` 未跑）。 |
| **CPU replica 定位（B70 CPU，無 GPU）** | `sim_p59.cpp`（重建 p59 語義）對 p59 的 host ref：q 7.907671e-01（GPU 7.907533e-01）、k 7.786753e-01（7.785792e-01）、v 1.080445e+00（1.080445e+00，maxabs 4.867188 一致）→ **重現 p59 GPU 量測**。逐因子切換：`--fix-rmax`（即 F1）→ q/k 1.61e-3 / 1.63e-3、**v 1.39**；`--fix-v`（即 F7）→ 只修 V 對位 → v 0.79；`--fix-rmax --fix-v` → **q 1.610e-3、k 1.634e-3、v 1.695e-3（cos 0.9999987/0.9999987/0.9999986）全部 ≤ 3e-3**。`sim_p60.cpp`（= p60 語義，F1+F7）→ q 1.610e-3 / k 1.634e-3 / v 1.687e-3；`--no-fix-rmax` 回到 0.79 級。 |
| **剩餘（Phase 61）** | **用已修 p60 tree（F1+F7+F8+F9）做一次新的單次 native KV-only R=1 run（新 tag、INT+45 s grace、同安全設定）**；預期 q/k/v ≤ 3e-3（CPU replica：~1.6e-3）。若 pass：記錄 → MLP kernel-4（`--mlp --R 1`，120 s stage budget；先 `--no-gpu` 預檢）、timing/chunk_rows 可達性（KV R≤4、MLP R≤384、final modulate rows≤384、final tile R*out_dim≤98304、gather n*OUT≤98304）、fused A/B/end-to-end vs omni（P10_USE_FUSED_* default off；R≤4/`chunk_rows`）。若仍 fail：對照 CPU replica 加 stage dump（qi8/qscale/qkv/rope）。其它 pending：p50c/d/e、av-vd/video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19 owner 項、phase51-integration.patch。**reset baseline 仍為 3**（任何 3→4 立即停手）。詳見 §4–§6。 |

---

## 1. 背景 / 本階段目標（item 200）

- 主人方向：繼續 B70 GPU 對 MiniMax-H3 的仿 tela 優化；reset baseline 3、健康（SSH OK、GPU idle 228 MiB、0 zombie、owner healthy 3、Oops 0、無 reboot）。
- Phase 59：在 p59 tree 修 KV-only audit 一行、rebuild、ASan 預檢、單次 native KV-only R=1 run → **fused KV parity FAIL**（rc=1、wall 0.7357 s、launches=3、249.1 ms、finite、無事故；q/k/v relL2 0.7908/0.7786/1.0804、cos 0.6849/0.6963/0.0078）；已停手；`XPU_PORT_PHASE59.md`；B70 `/tmp/xuan-xpu-p59` 保留；NIMNIM 靜態診斷中。
- 外鄉人（bot-2）已交付 Phase 57 follow-up：**並行化 7 個 detail_kernels**（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt/` 與 tarball），宣稱含 C1/C4/C5 修復、WI cap 公式修正、wrappers 呼叫真 detail_kernels、p10 patch API 簽名不變、新最小 harness `xpu_p57_kv_minimal_test.cpp`、`PHASE58-NOTES.md`；**未 B70 compile/parity**。
- 本階段（照任務）：(1) `/tmp/xuan-xpu-p59` copy → `/tmp/xuan-xpu-p60`；唯讀參考 bot-2 最新並行化 base、`PHASE58-NOTES.md`、`xpu_p57_kv_minimal_test.cpp`；把最新並行化 source/headers 覆蓋/合併到對應路徑，如 p10 patch 有變/context 不合做最小適配並記錄 diff；保持 toggles default off / validated dense path bit-identical；include path 正確；harness 用 p59 minharness（audit fix 已在）或 bot-2 `xpu_p57_kv_minimal_test.cpp` 其一（優先可 build/正確呼叫最新 wrappers/支援 `--R 1 --kv-only --no-gpu`/unbuffered/pointer audit）；切勿 ASan binary 跑 GPU；(2) icpx -fsycl build native+ASan（記錄 rc/errors/warnings/md5；確認 native 無 ASan），ASan `--no-gpu` preflight（≤60 s）；(3) **唯一一次** native KV-only R=1 GPU run（先 baseline gate；INT 優先+45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；預期 ms/s 級；記錄 unbuffered stdout/log/rc/wall/VRAM/host mem/mon；量 KV fused-vs-dense q/k/v relL2/cos/maxabs/finite/timing/launches）；成功 pass（≤3e-3）記錄；fail（rc!=0/timeout/segfault/reset3→4/Oops/SSH hang）→ **立即停手、不 retry、不跑 MLP/full cell**；(4) 收尾 B70 health；(5) 文件 `XPU_PORT_PHASE60.md`、patches `xpu/phase60/patches/`、logs/results `samples/p60_minharness/`；不 commit；不得傳私密資料。

---

## 2. 工作樹 / 並行化 kernel 合併 / build / preflight

### 2.1 `/tmp/xuan-xpu-p60` 內容（B70，保留）

- 由 `/tmp/xuan-xpu-p59` `cp -a`（p59 樹已有 p57 kernel-body-fixes、p57-minharness、p59 audit fix；`runs/` 清空；舊 `bin/xpu_p57*/p58*/p59*` binary 仍在 copy，本階段未用）。
- `src/dit_perf_opt.cpp`：**p59 原 `601616a1…` → p60 `dd7215aad3be2f8a32b3983374ca4335`**（最終含 F1/F7/F8/F9；GPU run 時係中間版 `07e1d46b…`，只含 F1+F7）。
- `include/xpu_dit_perf_opt/dit_perf_opt.hpp`：`3212ccb2…` → **`742bd96e4178a2f6c1cafa5b9b5bfd01`**（**doc-only**；`diff <(grep -v '^//' …)` 為空 → 只改註解，**所有 declarations/signatures 未變**，p10 patch 相容）。
- `src/xpu_p57_fused_small_test.cpp`：**`c96ff46acded368c629f35a8b43febad`（= p59，未改）**；`src/xpu_p58_minharness_test.cpp` 留喺 copy（未改）。
- `patches/`＝p59 的三個（`p57-minharness.patch 8a2f43d8…`、`p57-kernel-body-fixes-vs-original.patch 6019fbeb…`、`p59_harness_kvonly_audit_fix.patch 928c17fb…`，均未改）；p60 的 diff patch 在 worktree `xpu/phase60/patches/`（見 §2.5）。
- 新增：`p60_build_minharness.sh`、`p60_preflight.sh`、`p60_run_minharness.sh`；`sim_p59.cpp` / `sim_p60.cpp`（B70 CPU replica）、`sim_p59_inc/`、`sim_p60_inc/`、`sim_p59`、`sim_p60`；`logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log, replica_p59_p60.log}`；`runs/minharness_kv_p60/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`（run 時 binary `642fc973…`）。
- **之後**（F8/F9 修正）再 build：源 `dd7215aa…`、native `24cc57ffe235578304ac5d6af4f70496`、preflight `427f5c6e9262971fef31437249e0b352`；preflight 再跑 rc=0（1.294 s）。**F8/F9 版 native 未上 GPU**（本階段只准一次）。
- 未改 `/tmp/xuan-xpu-p59`、`p58`、`p57`、`p56`、`p54`、`p52`、bot-2、NIMNIM 原檔；未改 owner venv／`~/h3-intel`／系統套件／模型；未 commit。

### 2.2 bot-2 最新並行化 base 檢視（唯讀）與為什麼不能照抄

- 參考：`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt/src/dit_perf_opt.cpp`（md5 `614b86e5f7000f099a1b3ba6e7844f91`、1601 行）、`include/dit_perf_opt.hpp`（`0c1cf81bcbb7621e5696c87f8bcd2b7f`）、`PHASE58-NOTES.md`、`xpu_p57_kv_minimal_test.cpp`（`cfd11c2aa2e6e75278685f2e7fb911af`）。
- **bot-2 係 prototype rewrite，未 compile 過**，wrappers 唔可直接用：
  - `launch_fused_kv_projection`：把 `qi8_scratch = reinterpret_cast<int8_t*>(const_cast<__hip_half*>(q_out))`、`qscale_scratch` 寫到其後 → **aliasing caller 的 `q_out`**（q_out 係 `[R, inner]` f16 = 2*[R,inner] bytes；qi8 [R,hidden] + qscale 未必放得落）；GEMM 把 `q_out` 當 `__hip_bfloat16*` 寫 `[R, qkv_combined]`（**q_out 只夠 [R,inner]，越界**）；RoPE 又被傳 `q_out` 當 `qkv` 讀（**RoPE kernel 內寫 `qkv_out` 覆蓋 q**）；RoPE wrapper 簽名**漏了 q_out**（改成 `k_out, v_out, …`）。
  - `launch_fused_mlp_swiglu`：`qi8_scratch = reinterpret_cast<int8_t*>(delta_out)`、qscale 在後面 → 同樣 aliasing caller 的 `delta_out`；`launch_fused_mlp_swiglu_tile` 的 `hidden` 參數被拿去當 SwiGLU 中間維（bot-2 的 MLP kernel 用 `sw[ffn]`，但 wrapper 傳的 `hidden` 係 hidden 定 ffn 要對齊）。
  - `launch_fused_final_gather_linear`：`int32_t /*n*/` + `int32_t OUT` → wrapper 內 `n` 變 0 → WI cap 變 0（`wi = 0`）→ 直接放行，但 `detail_kernels::launch_fused_final_gather_linear` 的參數次序亦被改；`launch_fused_final_tile` 簽名被改（少一個 `proj_b`/順序）；`launch_fused_final_modulate_linear` 等。
  - `detail_kernels`：`sycl::reduce(sg, acc, sycl::plus<int64_t>())` 係**錯 API**（SYCL 2020：`sycl::reduce_over_group`）；`auto& g = item.get_group();` 綁定 temporary、`g.barrier()`（`sycl::group` 冇 barrier，係 `sycl::group_barrier`）；`local_accessor` 用 `range<1>(R * slm_per_wg)`（SLM 係 per work-group，唔應該乘 R）；prologue 的 `*reinterpret_cast<local_accessor<float,1>*>(reduce)` 怪；`std::max({…})` 而未 include `<algorithm>`。
  - 7 個 kernels 的並行化方向（WG+SLM reduce over hidden/ffn）是好的，但**映射/簽名/API 都未 compile 過**。
  - **p10 patch**：`69b649bc…` **與 Phase 59 相同**（bot-2 宣稱 API 簽名不變 → 仍 exact apply）；實測（Python 逐 hunk）對 `xpu/phase10/p10_long_dit.cpp`（8d38ce55…）7/7 hunk context 全 match。
- 因此 **p60 合併 = p59 validated wrappers/API + bot-2 並行化 kernel 體（修正後）**，見 2.3。

### 2.3 p60 的 kernel 合併/修正（P60-F1…F9，全部記錄在 `src/dit_perf_opt.cpp` 註解）

`xpu/phase60/patches/p60_dit_perf_opt_parallel_kernels.patch`（vs p59 `dit_perf_opt.cpp`，md5 `caa6784937be1ceea8e4d7c47ae9da56`）＋`p60_dit_perf_opt_hpp_docs.patch`（hpp doc-only，md5 `49473f2d0e3cc59118d3865c4817dd07`）。

| 編號 | 位置 | 內容 |
|---|---|---|
| **P60-F1** | prologue（kernel 1） | `row_max`/`qscale` 改為 **ConvRot 之後**取 max（`wg_max_reduce`，WG=256 SLM tree max）；host ref `hadamard_convrot_f32` → `rowwise_quant_i8` 亦係之後 max。p59 係 ConvRot 之前（Phase 59 報告已在靜態指出）。`sc = row_max>0 ? row_max/127 : 1`、`nearbyint` round-half-even、clamp ±127 不變。 |
| **P60-F2** | prologue | `mod_row[row_offset + wid] < 0` → **quantized zeros**（host ref 慣例：dst=0、qscale=1、qi8=0）；bot-2 prototype 用 AdaLN(index 0)。 |
| **P60-F3** | RoPE（kernel 3） | 保留 p59 修好的 `vrow[d]`（qrow 已 `+h*D`，C1）；rotation window `kRotDim=96`（`d<half_rot` 寫 pair；`d>=kRotDim` 原值；`[48,96)` 由 pair 分支寫）；保留 `else if (d >= kRotDim)`。 |
| **P60-F4** | prologue | RMSNorm：每 WI **double** partial（host ref 全行 double），WG reduce 用 float；`inv_std = 1/sqrt(sq/K + eps)`（eps=1e-5）與 host 同序。 |
| **P60-F5** | prologue | ConvRot per group in SLM（lane0 butterfly、`1/sqrt(g)` 一次）→ 之後 WG-parallel max（唔再用 O(R*K) serial scan）。 |
| **P60-F6** | wrappers | **WI cap 改為真實並行 WI（fail-closed）**：KV = `max(R*256, R*3*inner, R*heads)`（R=1 → 21504）；MLP = `R*256`；final modulate `rows*256`；final tile `R*out_dim`；final gather `n*OUT`；唔再用舊 `R*ceil(inner/8)`/`R*ceil(ffn/8)` contract cap（under-count 24x）。 |
| **P60-F7** | host ref `ref_kv_projection` | **V gather oracle 修正**：`v_persistent[orow*inner + h*D + d] = (__hip_half)(vrow[h*D + d] * vscale)`（`vrow = qrow + 2*inner` 係 V 開頭；p59 係 `vrow[d]` = head-0 的 V 餵全部 head）。validated p10 `gather_qkv_f16_rows` 係逐 element 全 inner（每 head）。device kernel-3 的 `vrow[d]`（qrow 已 `+h*D`）係正確。 |
| **P60-F8** | qkv GEMM（kernel 2） | **1 work-group / output element**：`out = global_id/wg_size`、`lane = local_id`、hidden 以 `wg_size` 為 stride 的 int64 累加；`wg_size=64`。修正 bot-2 用 `get_global_id()` 當 output + `reduce_over_group(sub_group)` 混 near lanes 的 bug。 |
| **P60-F9** | qkv GEMM（kernel 2） | work-group 縮減用 **SLM `int64[64]` tree**（`group_barrier`），唔依賴 `reduce_over_group(<group>, int64_t, plus<int64_t>)`（native int64 group algorithm）— 64 WI group 在 XPU 係 2–4 個 sub-group。 |

- 其它：`detail_kernels` 的 7 個 kernel 全部使用 `sycl::group_barrier(wg)`，`auto wg = item.get_group()`；`local_accessor` 係 **per-WG**（prologue `256+K+g` floats = 23,552 B；GEMM `64*8` B；MLP `ffn*4+ffn+g*4` = 72,704 B；final modulate `256*4` B）≤ 131,072 B；prologue WG=256、MLP WG=256 為 `nd_range` local size；RoPE/final tile/gather 係 plain `range`。
- **validated dense path**（toggles default off：`use_fused_kv/use_fused_mlp/use_fused_final/weight_resident` default false）唔經過 `detail_kernels`；host reference 只有 F7 一行改動（oracle）；其它 host ref 與 p59 相同。
- hpp 只改註解（WI/SLM/P60 說明）；**所有 `launch_*`/`detail_kernels` 簽名與 p59/p10 patch 相同**。

### 2.4 build（icpx）與 md5

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I "$R/include" -I "$R/include/xpu_dit_perf_opt" -I "$R/src" "$R/src/xpu_p57_fused_small_test.cpp" "$R/src/dit_perf_opt.cpp" -o "$R/bin/xpu_p60_minharness_preflight"` → **rc=0、0 errors、8 warnings**（全部 `local_accessor::get_pointer() is deprecated … use get_multi_ptr()`；0 harness warning）。log `logs/minharness_preflight_build.log`（8,326 bytes）。 |
| native build | 同命令去 sanitizer、改 `-O2 -g`，`-o "$R/bin/xpu_p60_minharness_native"` → **rc=0、0 errors、8 warnings**（同款）。log `logs/minharness_native_build.log`（8,326 bytes）。script `p60_build_minharness.sh` wall ~12 s。 |
| 工具鏈 | `icpx` 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5（run 時 binary） | native `642fc97396d1ee6c0df545ebce70b3ec`（pre-F8/F9）、preflight `55808d010c5212ddc22966fca10d6aa2`；`dit_perf_opt.cpp` `07e1d46b…`、hpp `742bd96e…`、harness `c96ff46a…`。 |
| md5（最後 build，含 F8/F9） | `dit_perf_opt.cpp` `dd7215aad3be2f8a32b3983374ca4335`、native `24cc57ffe235578304ac5d6af4f70496`、preflight `427f5c6e9262971fef31437249e0b352`；hpp `742bd96e…`、harness `c96ff46a…`（未改）。 |
| 模式確認（native 非 ASan） | native：`nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**、`strings … | grep -ci DeviceSanitizer` = **0**、`ldd` 無 libasan。preflight：`nm … | grep -ci __asan` = **688**。device path 拒絕 ASan build 的守門（`g_asan_build` → `REFUSING …` → rc=6）未改；本階段未再跑 ASan `--R 1`（p58 已驗證 rc=6、不建 queue）。 |

### 2.5 ASan `--no-gpu` preflight（runtime；timeout ≤60 s）

命令：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p60_minharness_preflight --no-gpu`（單 process；B70 CPU；無 queue/無 device）。

- **run 前（F1+F7 版 preflight `55808d01…`）**：

```
rc=0 wall=1.272447248
[harness] asan_build=1 no_gpu=1 run_mlp=0 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)
...
ref_kv(h_dlw) ok=1 err='' host_ms=154.683
ref_mlp(h_dlw) ok=1 err='' host_ms=309.324
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```

- **最後 build（F8/F9 版 preflight `427f5c6e…`）**：`rc=0 wall=1.294129682`（ref_kv 155.0 ms、ref_mlp 309.8 ms、gate failures=0）。
- 與 p59（rc=0、1.2736 s、ref_kv 153.4 ms、ref_mlp 306.9 ms）同級；無 ASan error/warning。

### 2.6 CPU replica（B70 CPU，`icpx -fsycl -O2`，無 queue/無 GPU）

目的：唔可以用 GPU 盲試，所以喺 B70 CPU 用 scalar replica 重建 device kernel 語義（照 p59/p60 kernel 的邏輯逐步）對 host ref（p59 或 p60 ref）比對，量化每個 stage/因子。

```bash
# cwd=/tmp/xuan-xpu-p60（B70）
icpx -fsycl -O2 -std=c++20 -I sim_p59_inc -I sim_p59_inc/xpu_dit_perf_opt sim_p59.cpp sim_p59_p59module.cpp -o sim_p59
icpx -fsycl -O2 -std=c++20 -I sim_p60_inc -I sim_p60_inc/xpu_dit_perf_opt sim_p60.cpp src/dit_perf_opt.cpp   -o sim_p60
```

| variant | q relL2 / cos | k relL2 / cos | v relL2 / cos |
|---|---|---|---|
| `sim_p59`（p59 語義 vs p59 host ref） | 7.907671e-01 / 0.68494307 | 7.786753e-01 / 0.69626426 | 1.080445e+00 / 0.00777011 |
| **p59 GPU 量測（對照）** | 7.907533e-01 / 0.68493509 | 7.785792e-01 / 0.69628453 | 1.080445e+00 / 0.00777011 |
| `--fix-rmax`（= F1） | 1.610243e-03 / 0.99999870 | 1.633677e-03 / 0.99999867 | 1.390649e+00 / 0.01892758 |
| `--fix-v`（= F7） | 7.907671e-01 / — | 7.786753e-01 / — | 7.924888e-01 / 0.65261256 |
| `--fix-rmax --fix-v`（= F1+F7） | **1.610243e-03 / 0.99999870** | **1.633677e-03 / 0.99999867** | **1.695157e-03 / 0.99999857** |
| `sim_p60`（p60 語義，F1+F7） | 1.610243e-03 / 0.99999870 | 1.633677e-03 / 0.99999867 | 1.687424e-03 / 0.99999858 |
| `sim_p60 --no-fix-rmax` | 7.907671e-01 / 0.68494307 | 7.786753e-01 / 0.69626426 | 7.699296e-01 / 0.69278889 |

- **結論**：replica 幾乎逐位重現 p59 GPU 量測（q/k 差 ≤ 1e-4、v 完全一致、maxabs 一致）→ 確認 p59 的差唔係 GPU 執行誤差，而係**語義差**。
- 因子：F1 令 q/k 由 0.79 落到 1.61e-3（≤ gate 3e-3）；F1 之後 V 仍 1.39（因為 host ref 的 V 係 head-0 repeated）；F7（修 host ref）之後 V 由 1.39→1.695e-3。
- 注意：replica 係 scalar 模型（描述「正確映射的 kernel」）。**F8/F9（GEMM 映射 bug）係另一個獨立問題**（p60 GPU run 1.28/1.50/0.99 的來源）：p60 run 的 native 用 pre-F8/F9 的 GEMM kernel（bot-2 原碼），output element 用 `get_global_id()` + sub-group reduce → 垃圾。replica 冇模擬呢個 bug（所以 replica 1.6e-3 vs GPU 1.28）。F8/F9 修正後 GPU 應回到 replica 預測。**Phase 61 需重 build（已 build：`24cc57ff…`）再單次 run 驗證**。

---

## 3. 單次 native KV-only R=1 run（B70 GPU）

### 3.1 前置 baseline gate（04:09:37–04:09:42Z）

- `engine_resets=3`、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`；GPU util **0%**；GPU mem 228 MiB（xpu-smi 第一次見 avg 322/min 228/max 415——與 p59 同款的 idle 波動，之後 228）；`avail_mib=29,967`；uptime **2d19:29**（up since Dec 22 16:40、無 reboot）；無殘留 xpu_p*/sim_p*/probe/timeout process。
- 規則：任何 segfault/timeout/reset(3→4)/Oops/SSH hang → 立即停手、保存 partial、不再重試。parity gate FAIL → 記錄數字、停手、不 retry。單 process/queue/handle；無 ASan；無 model 載入。

### 3.2 執行（04:09:43–04:09:44Z；**唯一一次**）

`p60_run_minharness.sh minharness_kv_p60 150`（worktree `samples/p60_minharness/p60_run_minharness.sh`；與 p59 runner 相同安全設定，另把 monitor 取樣改成 **0.5 s**（因 p59 run 只有 0.74 s → 只剩 1 樣本））：

- `timeout -k 45 --signal=INT 150 /tmp/xuan-xpu-p60/bin/xpu_p60_minharness_native --R 1`（單 process/queue/handle；`SYCL_PI_LEVEL0_TRACING=0`；無 ASAN_OPTIONS）。
- 0.5 s xpu-smi stats -d 0 monitor + 0.5 s MemAvailable monitor；before/after `gate.log`（resets/oops/oom/zombies/healthy/avail/GPU mem/util/ps nodata）。
- env_snapshot：bin md5 `642fc973…`、module `07e1d46b…`、hpp `742bd96e…`、harness `c96ff46a…`、`icpx 2026.2.1`、g++ 13.3.0。

`harness.log`（rc=**1**、wall **0.903125 s**；全部 unbuffered）：

```
[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)   → END 23.3 ms   ref_kv(h_dlw) ok=1 err='' host_ms=23.267
[STAGE] H2D copies BEGIN → END 14.4 ms
[STAGE] device memsets BEGIN → END 0.7 ms
pointer audit OK: host dlw=0x7ffe0f7e2308 device dlw=0x7ffe0f7e2060 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms) → END 366.8 ms
fused_kv ok=1 err='' launches=3 wall_ms=366.833
[STAGE] D2H q/k/v BEGIN → END 0.2 ms
[STAGE] compare KV BEGIN → END 1.3 ms
KV q             relL2=1.278699e+00 maxabs=6.275391e+00 cos=0.12829353 finite=1 n=7168 gate=FAIL
KV k             relL2=1.495043e+00 maxabs=1.017480e+01 cos=0.17580403 finite=1 n=458752 gate=FAIL
KV v             relL2=9.900279e-01 maxabs=5.414062e+00 cos=0.14305929 finite=1 n=458752 gate=FAIL
RESULT R=1 [KV-ONLY]: kv[q k v] relL2 1.278699e+00 1.495043e+00 9.900279e-01 | model wall kv=366.8ms ref_kv=23.2ms | finite q=1 k=1 v=1
SUMMARY: gate failures=3
```

- **rc=1**＝harness `main` 的 `g_fail ? 1 : …`（3 個 KV parity gate FAIL 的摘要），唔係 timeout（0.903 s << 150 s）、唔係 audit（`pointer audit OK`）、唔係 wrapper error（`fused_kv ok=1`）、唔係 kernel fault（finite=1、無 reset）。
- **fused_kv device**：3 launches（prologue R*256=256 WI；GEMM R*qkv=21504 WI；RoPE R*heads=56 WI）、366.8 ms（≤ 60,000 ms stage budget）、`wall_ms=366.833`（p59 係 249.103 ms；今次 366.8 較慢係因為 07e1d46b 版已轉 prologue WG256/GEMM WG64；是否真正「正確」要 Phase 61 驗證）。D2H 0.2 ms、compare 1.3 ms。
- **KV 數字**：q relL2 1.278699（cos 0.1283）、k 1.495043（cos 0.1758）、v 0.9900279（cos 0.1431），全部 finite=1、n=7168/458752/458752；全部 FAIL（gate 3e-3）。

### 3.3 事故 / health（跑前 → 跑後）

- `gate.log`：before 04:09:42Z → `engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 avail_mib=29974 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1`；after 04:09:44Z → `engine_resets=3 oops=0 oom=2 zombies=0 healthy=3 avail_mib=29774 GPU util 0% GPU mem 228 MiB nodata=1`；**RESET_BEFORE=3 RESET_AFTER=3**。
- `mon.log`（0.5 s）：6 個 RAW samples。GPU util 全 0%；GPU mem：228 → 415 →（run 中）avg 581/min 488/**max 674**/current 488 → after 228 MiB；power 58–60 W、freq 1200 MHz、temp 44°C。**peak VRAM 674 MiB**（<< 28 GiB）。
- `host_mem.log`（0.5 s）：29,956 → 29,949 → 29,554 → **29,539（min）** → 29,779；gate before 29,974 → after 29,774；收尾 ~29,900。單 process，無壓力。
- 收尾（04:09:54Z）：resets **3**、oops **0**、oom **2**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime **2d19:29**（無 reboot）、dmesg 最後仍是 `238068.758493 ccs` reset（無新條目）、無殘留 xpu_p60 process。
- **停止**：parity gate FAIL → 依規則立即停手；**未重試、未跑第二次、未跑 MLP / `--suite`**；未 reboot/poweroff；未 commit。B70 保持開機、GPU idle、owner healthy。

---

## 4. 說明 / 評述（呢次 FAIL 的靜態含義 + 根因分析）

- **今次 p60 run（07e1d46b 版）的數字唔代表「F1/F7 之後應得」**：07e1d46b 的 GEMM 係 bot-2 原版並行 kernel（**P60-F8 bug**：`out = get_global_id()` + `reduce_over_group(sub_group)` 混 near lanes → 每個 output 得 32–64 個唔同 output 的和）。所以 q/k/v 全部 1.28/1.50/0.99、cos ~0.13 係**預期中嘅「錯上錯」**（唔係 F1/F7 失敗）。CPU replica 已示範：**映射正確的 kernel + F1 + F7 → q 1.610e-3、k 1.634e-3、v 1.695e-3（cos 0.9999987），全部 pass 3e-3**。
- **根因（三個）**：
  1. **p59/p60 prologue 的 quant `row_max` 在 ConvRot 前**（F1）：Hadamard 旋轉會改變 max（~2×；replica 的 pre max 2.0 vs post max 4.2 → scale ratio 0.97? 取決於 input），令 `qscale` 唔對 → qi8 值偏大/飽和 → q/k relL2 ~0.79（replica 確認：單修 F1 → q/k 1.61e-3）。
  2. **p59 host reference 的 V 取錯**（F7）：`vrow = qrow + 2*inner` 係 V slice 開頭（唔係 head-offset），p59 用 `vrow[d]` = 用 **head-0 的 V** 餵所有 56 個 heads → V 幾乎 uncorrelated（cos 0.008）【device kernel-3 的 `vrow[d]` 係正確（qrow 已 `+h*D`）】；validated p10 `gather_qkv_f16_rows` 證實應該每 head → host ref 修 `vrow[h*D + d]`。
  3. **bot-2 並行 GEMM 的映射 bug**（F8/F9）：未 compile 過、無測試；本次 B70 run 中招（q/k/v 1.28/1.50/0.99）→ 改成 1 WG/output + SLM tree reduce。
- **未做/未驗證**：F8/F9 修正後**未再上 GPU**（依規則本階段只准一次、已用完；fail 即停）。所以下一次 Phase 61 的單次 run 才係「F1+F7+F8+F9」的首次 GPU 驗證。CPU replica 只是 scalar 模型（驗證語義因子，唔驗證 SYCL 映射）；GEMM 映射修正靠靜態 review + 編譯（rc=0）+ 舊版 GPU 數字的反證（1.28 vs replica 1.6e-3）。
- **對 NIMNIM 的影響**：NIMNIM 的 Phase 59 靜態診斷（row_max 在 ConvRot 前）**正確**（我們 CPU replica 確認佢係 q/k 的主因）；但 V cos≈0 唔係同一個 bug，而是 **host ref 的 V（C1 fix 被誤套）**；bot-2 的並行化 base 亦有一個佢未發現的 GEMM 映射 bug。Phase 61 前應通知/請 NIMNIM 對照（見 §6 交接）。
- **其它待覆核（Phase 61 前靜態建議）**：MLP kernel 的並行版同樣係 bot-2 prototype 改寫（1 WG/row WG256、`swbuf`/`swq8`/`groupbuf` SLM、`hidden_per_wi` down GEMM）— 未上 GPU；`launch_fused_mlp_swiglu` wrapper 仍 allocate `d_fc1`（未用）但無害；final 的並行化只在 final modulate（1 WG/row）與 final tile/gather 保持 scalar-WI；其餘 semantic 對照（mc<0 分支、`d_fc1` 未用）留 Phase 61。

---

## 5. 剩餘（Phase 61 / 交接）

1. **Phase 61 第一步**：`/tmp/xuan-xpu-p60` 已含 F1/F7/F8/F9（`dd7215aa…`）、native `24cc57ff…` 已 build（rc=0、0 ASan symbols）→ 做**一次**新 tag 的 native KV-only R=1 run（e.g. tag `minharness_kv_p61`、`timeout -k 45 --signal=INT 150`、先 baseline gate、同安全設定）；**預期 pass**（CPU replica q/k/v ≈ 1.6e-3）。若 pass：記錄 relL2/cos/maxabs/finite/timing/launches/VRAM/host RAM（今次 366.8 ms；觀察並行 prologue/GEMM 是否真係快過 p59 的 249 ms）→ 之後才諗 MLP。
2. **MLP kernel-4 / timing / chunk_rows**：`--mlp --R 1`（stage budget 120 s；先 `--no-gpu` preflight）；MLP 並行 kernel（WG256/SLM 72.7 KB）亦係 bot-2 prototype → 同 KV 一樣要先靜態 review（SLM 佈局、映射、`w_gate`/`w_up` scale 偏移 `w.wfc1.scale + ffn`）。`chunk_rows` 可達性：KV `R*3*inner ≤ 98,304 → R≤4`；MLP `R*256 ≤ 98,304 → R≤384`；final modulate `rows≤384`；final tile `R*out_dim≤98,304`；final gather `n*OUT≤98,304`；default chunk_rows=8192 仍 fail-closed（要 P10_CHUNK_ROWS 調小）。
3. **fused A/B / end-to-end vs omni**：P10_USE_FUSED_KV/MLP/FINAL default off、validated dense path bit-identical（今次只改 host ref V 與 detail_kernels）；Phase 61 後才做 A/B、per-step timing、與 omni 差距。
4. **若 Phase 61 仍 fail**：用 CPU replica 加 stage-level dump（prologue qi8/qscale、qkv bf16、rope 前 q/k/v）逐 stage 對照；睇 GEMM SLM reduce 係唔係還未啱（e.g. `sycl::group_barrier(item.get_group())` 與 `red` 的 barrier 次序、`wg_size` 64 的合法 local size 在 B70 max WG 1024 OK）；亦可以改用 `sycl::reduce_over_group(<sub_group>, …)` + 每 sub-group 寫 SLM 再 reduce。
5. **其它 pending**：p50c/d/e 驗證、`av-vd`/`video-vae-encode` GPU parity、attention 重設計（Phase 54 fail band）、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity。**reset baseline 現為 3**（任何 reset 3→4 立即停手）。
6. **設備層面建議**：今次 0.5 s 取樣 monitor 見到 2 個 run-中樣本（peak 674 MiB VRAM）— 若下次要更細的 timing/VRAM，0.25 s 亦可（xpu-smi stats 讀取唔影響 GPU 工作）。仍係「never die with kernels in flight」（INT 先、45 s KILL grace、unbuffered、stage budget）。

---

## 6. 檔案 / 交付

- 工作樹新增：`XPU_PORT_PHASE60.md`（本檔）；`xpu/phase60/patches/{p60_dit_perf_opt_parallel_kernels.patch (caa67849…), p60_dit_perf_opt_hpp_docs.patch (49473f2d…)}`；`samples/p60_minharness/{p60_build_minharness.sh, p60_preflight.sh, p60_run_minharness.sh, sim_p59_replica.cpp, sim_p60_replica.cpp, logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log, replica_p59_p60.log}, runs/minharness_kv_p60/{gate.log, rc.txt, wall.txt, env_snapshot.txt, harness.log, mon.log, host_mem.log}, tree/{dit_perf_opt.cpp (dd7215aa…), dit_perf_opt.hpp (742bd96e…)}}`。
- B70 `/tmp/xuan-xpu-p60` 保留（含 `bin/`, `logs/`, `runs/minharness_kv_p60/`, `p60_*.sh`, `sim_p59*`, `sim_p60*`, `src/`, `include/`, `patches/`）；`/tmp/xuan-xpu-p59`、`p58`、`p57`、`p56`、`p54`、`p52` 保留、未改。
- bot-2 / NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型未改；owner 容器未停/重啟；未 reboot/poweroff；未 commit；無私密資料。
- 給 NIMNIM / Phase 61：p60 的三個語義發現（F1 同 NIMNIM 診斷一致；F7 host ref V；F8/F9 bot-2 GEMM 映射）與 CPU replica 數據（見 §2.6）已留在 worktree；bot-2 的 `xpu_p57_kv_minimal_test.cpp` 未 build/未用（p59 minharness 有 audit + unbuffered + `--R`/`--no-gpu`，較完整）。

---

## 7. 附錄：p60 run 之後的「靜態追查」時間線（B70 CPU，無 GPU）

1. GPU run（07e1d46b 版）→ q/k/v relL2 1.278699 / 1.495043 / 0.9900279，cos 0.1283/0.1758/0.1431；rc=1；無事故 → 依規則停手（唔重試）。
2. 追查：build `sim_p59.cpp`（重建 p59 語義）+ `sim_p59` 對 p59 host ref → 幾乎逐位重現 p59 GPU 量測（q 7.907671e-01 / k 7.786753e-01 / v 1.080445e+00）→ 確認係語義差；逐因子（`--fix-rmax`、`--fix-v`）→ F1 係 q/k 主因、F7（host ref V）係 V 主因。
3. `sim_p60.cpp`（p60 語義，F1+F7）→ q 1.610243e-03 / k 1.633677e-03 / v 1.687424e-03（cos 0.9999987）全部 ≤ 3e-3。
4. 但 p60 GPU run 數字遠差於 replica（1.28 vs 1.6e-3）→ 靜態 re-read `launch_fused_qkv_gemm_tile` → **發現 bot-2 並行 GEMM 映射 bug（F8：`out=get_global_id()` 但 `reduce_over_group(sub_group)`）** → 改成 1 WG/output + SLM tree reduce（F8/F9）→ rebuild rc=0（native `24cc57ff…`、preflight `427f5c6e…`）→ ASan `--no-gpu` preflight 再跑 rc=0（1.294 s）→ **未再上 GPU**（本階段只准一次；已用完）。
5. 收尾 health（04:19:26Z）：resets 3、oops 0、oom 2、zombies 0、healthy 3、avail 30,026 MiB、GPU util 0%、GPU mem 228 MiB、無殘留 process、uptime 2d19:39、無 reboot。
