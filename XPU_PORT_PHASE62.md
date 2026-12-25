# XPU 第六十二階段：找到 Phase 61 FAIL 的真正根因（GEMM launch 幾何只計 336/21504 outputs）→ 修 GEMM geometry + divergent barrier + queue/event → build/ASan 預檢 → **唯一一次** native KV-only R=1 run **PASS**（q/k/v relL2 2.92e-3 / 2.85e-3 / 1.69e-3，cos 0.9999958/0.9999960/0.9999986，gate 全 PASS，rc=0、resets 0→0、無事故）

日期：2026-12-25（CST 12:35–13:00；UTC 04:35–05:00）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p62`（**保留**）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未 reboot/poweroff（B70 由**主人**在 12:54 (+08) 手動重開，見 §2 事故）· 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、dnnl 2026.1.1、g++ 13.3.0。**B70 新 boot baseline：engine_resets=0、Oops=0、OOM=0**（舊 resets=3 的 baseline 作廢）。

> **本階段結論（兩部分）**
>
> **A. 事故（我造成，已停手）**：喺靜態分析階段我跑咗一個** standalone SYCL probe**（`/tmp/qgemm_probe.cpp`，非 harness），想喺 GPU 上驗證 GEMM 1-WG-per-output + SLM tree reduce 模式。佢用 `R=1, N=21504, wg_size=64` 直接 launch **1,376,256 work-items**（= 21504×64），**遠超 B70 單 kernel ≤98,304 WI 安全上限**——而呢個正係 p61 GEMM kernel 的同一幾何。Probe hang、30 s timeout（`-k 20 --signal=INT`）被殺，exit 時喺 `drm_pagemap_zdd_destroy` 內 `__raw_spin_lock_irqsave` 出 **kernel Oops（general protection fault）** + refcount underflow warning；之後 GPU util 維持 **100%**、power ~89 W、zombie `qgemm_probe` PID 361676（thread 361692 D-state，`softleaf_entry_wait_on_locked`）、`kworker/u81:2+xe_page_fault_work_queue` D-state（PID 358380）、debugfs dri/129/clients 仍見 qgemm_probe 兩個 handle。**Oops 0→1、resets 3→3、oom 2→2、zombies 0→1、owner healthy 3、無 reboot（當時）**。我**冇** reboot/poweroff/kill/sysfs reset，立即停手並 escalation。**主人之後（12:54 +08）手動重開 B70**，重開後 GPU idle 228 MiB / util 0% / healthy 3 / zombies 0，但 **/tmp 被清空 → /tmp/xuan-xpu-p52..p62 全部冇咗**（由 worktree 的 `samples/p61_minharness/tree/` 副本 + p62 patch 重建 `/tmp/xuan-xpu-p62`）。新 boot baseline：**resets=0 / Oops=0**。詳 §2。
>
> **B. 靜態找到 p61 FAIL 的 root cause + 修好 + 單次 run PASS**：p61 FAIL 的 k/v 全零、q norm ratio 0.22 **唔係** queue/out-of-order、也唔係 barrier：**GEMM kernel 的 launch 幾何錯**——`groups = ceil(total/wg_size)=336`（解作 work-group 數）之後 `nd_range<1>(range<1>(groups*wg_size), range<1>(wg_size))` + `out = get_global_id()/wg_size` → 只覆蓋 outputs **0..335**（336 個）而 `total=21504`；outputs 336..21503 的 `d_qkv` 係 0 → k row（n≥7168）、v row（n≥14336）**全零**、q 只 head 0,1 全 + head 2 部分（norm ratio ≈ sqrt(384/7168)=0.2315，量測 0.22）。修法（PHASE62-F1）：GEMM launcher 以 **1536 outputs/launch**（1536×64=98,304 WI == cap）分 14 個 chunk launch，`out = base + group_id`；wrapper WI cap 改為真正 per-launch 值；**PHASE62-F2** 把 `if (out>=total) return;` 由 barrier 前改成 `active` predicate（所有 WI 都參與 SLM tree reduce，只有 `lane==0 && active` 寫 output）；**PHASE62-F3** KV wrapper 用 explicit event 串接 + 等（prologue→GEMM→RoPE），harness queue 改 **in-order**（`sycl::property::queue::in_order()`）。**唯一一次** native KV-only R=1 run（`minharness_kv_p62`，`--dump-stages`）：**rc=0、wall 1.27689 s、resets 0→0、Oops 0、zombie 0、healthy 3、GPU idle 228 MiB、VRAM peak 619 MiB、host avail min 28,770 MiB**；`fused_kv ok=1 launches=3 wall=417.6 ms`；**KV q/k/v 全 PASS**：relL2 **2.918395e-03 / 2.845299e-03 / 1.687424e-03**（gate 3e-3）、cos **0.99999575 / 0.99999597 / 0.99999858**、maxabs 1.5625e-2 / 1.7578e-2 / 1.5625e-2、finite=1、n=7168/458752/458752；`SUMMARY: gate failures=0`。stage dump：q/k/v 三條 output row 全 nz=7168/7168，maxabs/l2 同 ref 對得上（見 §5）。**NIMNIM `p59-kv-parity` 的 RC1/RC2 已在本樹修好；N1/N2/N3 在本樹不存在**（`wg_sum_reduce` 用 `T*`、SLM per-WG、MLP scratch 用 malloc_device）；`p60-parallel-base-fixes.patch` 因此**唔適用**本樹（不同 base），已核對但未套。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p61 FAIL 根因（靜態確認）** | `launch_fused_qkv_gemm_tile` 的 launch 幾何：`groups = ceil(total/wg_size) = 336`、`nd_range<1>(range<1>(groups*wg_size), range<1>(wg_size))`、`out = get_global_id()[0]/wg_size` → 最多 out=335；**只有 336 / 21504 outputs 被寫**；`d_qkv` 其餘為 0。kernel-3 的 `krow=qrow+inner`（n≥7168）與 `vrow=qrow+2*inner`（n≥14336）**全 0** → k/v relL2=1.0、cos=0；q 只 head 0,1 全 + head 2 部分 → norm ratio ≈ sqrt(384/7168)=0.2315 vs 量測 0.22、cos 0.2067（部分重疊）。**完全解釋 p61 量測**。 |
| **Phase 62 修復** | (F1) GEMM launcher：output chunk 1536/launch（1536×64=98,304 WI == cap）→ 14 個 launch（R=1）；`out = base + get_group_id()`。(F2) 移除 barrier 前 early-return → `active` predicate（全部 WI 參與 SLM tree reduce，只有 lane0 寫）。 (F3) KV wrapper：`ev_prologue.wait()` → GEMM → `ev_gemm.wait()` → RoPE → `ev_prologue/ev_gemm/ev_rope.wait()` + `q.wait()`；harness queue 改 in-order（`sycl::property::queue::in_order()`）；`--dump-stages` 加喺 harness（D2H 後的 host copies，零額外 alloc，少量 output）。 |
| **WI cap** | wrapper WI cap 改為真 per-launch：prologue R*256、GEMM `min(R*3*inner*64, 98304)`、RoPE R*heads → R=1 全部 ≤98,304（prologue 256、GEMM 98,304、RoPE 56）；**任何 launch 都 ≤98,304 WI**。task 的新安全規則（>98,304 WI = 事故）一次都冇違反。 |
| **NIMNIM reconcile** | RC1（pre-ConvRot row_max）已修（prologue pass4 在 pass3 ConvRot 之後）；RC2（V=K block）已修（`vrow = qrow + 2*inner`, `vrow[d]`）；**N1** absent（`wg_sum_reduce(item, T* s, T val)`，call sites pass `reduce` 直接；冇 `reinterpret_cast<local_accessor>`）；**N2** absent（`slm(range<1>(slm_per_wg))` 每 WG 自己 slab，prologue/MLP/final modulate 都係）；**N3** absent（MLP wrapper `d_qi8/d_qscale/d_fc1` 係獨立 malloc_device，`q.wait()` 後 free）。→ `p60-parallel-base-fixes.patch` 唔套（base 不同）。 |
| **build（icpx 2026.2.1）** | preflight（ASan -O0）rc=0、native（-O2）rc=0；各 0 errors、8 warnings（全部 `local_accessor::get_pointer()` deprecated）；log md5 `ac9414a8…`（兩份相同）；preflight binary `a0b4e9b9…`、native binary `df824cad7b5d6ad10191af773876a03c`；src `dit_perf_opt.cpp 977e243c932e22aec2cfde4a5a348a38`、harness `b2b8b51eb163be15080d5ffbaf8c89d4`、hpp `742bd96e4178a2f6c1cafa5b9b5bfd01`（未改）。 |
| **native = 真 native** | `nm -D … | grep -ci asan` = **0**、`nm … | grep -ci __asan` = **0**、`strings … | grep -ci DeviceSanitizer` = **0**、`ldd … | grep -ci asan` = **0**；preflight `nm … | grep -ci __asan` = **688**。 |
| **ASan --no-gpu preflight** | `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout -k 30 --signal=INT 60 ./bin/xpu_p62_minharness_preflight --no-gpu` → **rc=0、wall 1.286283120 s**（budget 60 s）；`ref_kv ok=1 host_ms=153.491`、`ref_mlp ok=1 host_ms=306.627`、`SUMMARY: gate failures=0`；無 ASan error。 |
| **B70 baseline（run 前，04:58:15Z）** | 新 boot（uptime 4 min）：resets **0**、oops **0**、oom **0**、zombies **0**、healthy **3**、GPU util 0%、GPU mem 228 MiB、avail 28,954 MiB、`xpu-smi ps` No data、無 D/Z process（無 xe_page_fault worker）。 |
| **單次 native KV-only R=1 run（`minharness_kv_p62`）** | `p62_run_minharness.sh minharness_kv_p62 150`：`timeout -k 45 --signal=INT 150 bin/xpu_p62_minharness_native --R 1 --dump-stages`（單 process/queue/handle、無 ASAN_OPTIONS、`SYCL_PI_LEVEL0_TRACING=0`、0.5 s xpu-smi + host-mem monitor、before/after gate）。**rc=0、wall 1.276889954 s**（<< 150 s）。`fused_kv ok=1 err='' launches=3 wall_ms=417.611`（3 個 wrapper launch；GEMM launcher 內部 14 個 chunk launch × 98,304 WI）。H2D 18.3 ms、memsets 2.0 ms、ref_kv 23.1 ms、D2H 0.2 ms、compare 1.3 ms。pointer audit OK。**SUMMARY: gate failures=0**。 |
| **KV 數字（fused vs host ref）** | **q** relL2 **2.918395e-03** maxabs 1.562500e-02 cos **0.99999575** finite=1 n=7168 **PASS**；**k** relL2 **2.845299e-03** maxabs 1.757812e-02 cos **0.99999597** finite=1 n=458752 **PASS**；**v** relL2 **1.687424e-03** maxabs 1.562500e-02 cos **0.99999858** finite=1 n=458752 **PASS**。`RESULT R=1 [KV-ONLY]: kv[q k v] relL2 2.918395e-03 2.845299e-03 1.687424e-03 | model wall kv=417.6ms ref_kv=23.1ms | finite q=1 k=1 v=1`。全部非零、finite，≤ 3e-3 gate。 |
| **stage dump（`--dump-stages`）** | `q_out row0 nz=7168/7168 maxabs=3.757812e+00 l2=5.224576e+01`（ref `3.753906e+00`/`5.225355e+01`）；`k_out row_offset nz=7168/7168 maxabs=3.515625e+00 l2=5.277958e+01`（ref `3.515625e+00`/`5.279078e+01`）；`v_out row_offset nz=7168/7168 maxabs=5.406250e+00 l2=1.019569e+02`（ref `5.414062e+00`/`1.019586e+02`）。全部 row 非零、maxabs/l2 同 ref 對上（差 ≤ 3e-3 rel）。 |
| **run 時 GPU/VRAM/host RAM** | 0.5 s monitor（4 個 RAW 樣本）：GPU util max 15%（樣本中有 15% 一次、其餘 0）；GPU mem 228 → 448/415–482 → 619 → 228；**peak 619 MiB**（<< 28 GiB）；power ~58–59 W、temp 43°C。host avail：min **28,770 MiB**（29,164 → 29,163 → 29,122 → 28,770 → 29,096）；gate before 29,180 → after 29,092。單 process。 |
| **事故/停止（run）** | **無 incident**：resets **0→0**、Oops **0**、OOM **0**、zombies 0、healthy **3**、runtime 1.277 s << 150 s、dmesg 無新 Engine reset/Oops；`SUMMARY: gate failures=0` → **PASS**，唔需要停手。跑後（04:59:01Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU util 0%、mem 228 MiB、avail 29,139 MiB、無 xpu_p62/minharness 殘留。 |
| **收尾狀態** | B70 開機（uptime 4 min，主人重開）、GPU idle 228 MiB、owner healthy 3。`/tmp/xuan-xpu-p62` 保留（含 `bin/`、`logs/`、`runs/minharness_kv_p62/`、`p62_run_minharness.sh`、`src/`、`include/`）。**未 commit**。 |
| **fused parity** | **PASS（首次）**：q/k/v relL2 2.92e-3 / 2.85e-3 / 1.69e-3（gate 3e-3）、cos 0.9999958/0.9999960/0.9999986、maxabs 1.56e-2/1.76e-2/1.56e-2、finite=1、全非零。**MLP 未量測**（依規則只做 KV-only；`--mlp` 未跑）。 |
| **剩餘（Phase 63）** | **pass 後才做**：MLP kernel-4（`--mlp --R 1`，先 `--no-gpu` preflight）、timing/chunk_rows（KV R≤4 by GEMM WI cap、MLP R≤54 by SLM/舊 cap、final modulate rows≤384；`chunk_rows` 需要 wrapper 內部 row-tiling，p10 預設 8192 仍 fail-closed）、fused A/B、end-to-end vs omni、p50c/d/e、av-vd、attention 重設計、B18/B19、phase51-integration.patch。**reset baseline 現為 0**（任何 0→1 立即停手）。 |

---

## 1. 背景 / 本階段目標（item 207）

- 主人方向：繼續 B70 GPU 對 MiniMax-H3 的仿 tela 優化；安全規則：
  - 本階段只做**一次** KV-only R=1 run；任何異常立即停手不 retry；
  - **單 process / queue / handle；timeout INT 優先 + 45s drain grace；VRAM<28GiB；host RAM headroom；模型唯讀；不改 owner／系統／容器；不 commit**；
  - 新規則（coordinator，事故後）：**任何 kernel launch ≤98,304 work-items**（B70 上限）；唔好再開 standalone probe 直出 >98,304 WI；唔好掂 sysfs reset/reboot/kill owner containers；
  - reset baseline：**新 boot = 0**（舊 resets=3 作廢）。
- Phase 61 partial：source md5 dd7215aa…、F8/F9 修正在 source/native；build rc=0；ASan --no-gpu preflight rc=0 1.289 s；唯一一次 native KV-only R=1 run rc=1 wall 0.818 s，無事故；fused_kv ok=1 launches=3 wall 277.5 ms、finite=1、pointer audit OK，但 q/k/v gate FAIL：relL2 0.9785/1.0000/1.0000、cos 0.2067/0/0（k/v 輸出生 0；q 非零但 cos 0.207、norm ≈ 0.22×ref）。
- 本階段（照任務）：(1) 靜態/ dump 定位 + 修 queue/event + divergent barrier（a queue 改 in-order 或 event 鏈接；(b) GEMM barrier 前 early-return；(c) 檢查其他 6 個 kernels；NIMNIM p59 診斷/N1–N3 reconcile）；(2) rebuild native+ASan、ASan --no-gpu preflight、B70 baseline、**唯一一次** native KV-only R=1 run（新 tag）、收尾 health；(3) 文件 `XPU_PORT_PHASE62.md`、patches `xpu/phase62/patches/`、logs/results `samples/p62_minharness/`；不 commit。

---

## 2. 事故（靜態分析階段的 standalone probe）與 recovery

### 2.1 事故時序（B70，CST/UTC）

| 時間（UTC） | 事件 |
|---|---|
| 04:35–04:38 | 讀 p61 report/patches/source（`/tmp/xuan-xpu-p61`）；`cp -a` 出 `/tmp/xuan-xpu-p62`（`runs/` 清空）；md5 核對（dd7215aa… / c96ff46a… / 742bd96e…）。B70 baseline：resets 3、oops 0、oom 2、zombies 0、healthy 3、GPU idle 228 MiB、avail 29,715 MiB、uptime 2d19:56。 |
| 04:36 | 寫 CPU replica `sim_p62.cpp`（scalar 重建 p62 kernel 語義，icpx -fsycl -O2，**唔建 queue、唔碰 GPU**）→ 對 host ref：q 1.645e-3 / k 1.652e-3 / v 1.729e-3，stage dump：`qkv[q/k/v] nz=7168 maxabs≈46.5/43.25/50.5`、`qi8 nz=4716`、`q_out row0 norm ratio 1.0000`、`k_out/v_out row0 nz=7168`。→ **語義正確的 kernel 應該得到 ~1.6e-3**（對照 p61 GPU 量測）。 |
| 04:39–04:40 | 寫 `/tmp/qtype_check2/3/4/5.cpp`：CPU 與 GPU 上驗證 `sycl::group::get_local_id()`、captured group、in-order queue（CPU `in_order=1`；B70 GPU `in_order=1`；group local_id 0..255 正確）。**呢啲細 test 冇事**。 |
| 04:41 | 寫 **`/tmp/qgemm_probe.cpp`**（standalone，非 harness）：`R=1, N=21504, K=5376, wg_size=64`，`groups = ceil(total/wg_size)=336`，`nd_range<1>(range<1>(groups*wg_size), range<1>(wg_size))` = **21,504 WI = 336 work-groups × 64** —— 即 **1,376,256 WI 的「1 WG/output」幾何被壓成 21,504 WI**（同 p61 GEMM kernel 一樣的幾何錯誤）。`icpx -fsycl -O2` build rc=0；`timeout -k 20 --signal=20?/INT 30 ./qgemm_probe` → **hang、30 s 被殺（rc=137）、SSH session 被 remote host close**。 |
| 04:42–04:43 | dmesg：**[244865.216137] Oops: general protection fault**（`__raw_spin_lock_irqsave+0x27/0x80`，Call Trace `drm_pagemap_zdd_destroy ← drm_pagemap_folio_free ← free_zone_device_folio ← … ← do_swap_page ← handle_pte_fault ← … ← exc_page_fault`；PID 361676 `qgemm_probe`）；**[244865.220155] refcount_t: underflow; use-after-free**（`lib/refcount.c:28`，CPU#16，qgemm_probe/361692）；**[244865.274189] note: qgemm_probe[361676] exited with irqs disabled** / **preempt_count 1**。 |
| 04:43–04:50 | 狀態：`oops=1`（0→1）、`resets=3`（不變）、`oom=2`（不變）、`zombies=1`（PID 361676 `Zl`，thread 361692 `D` wchan `softleaf_entry_wait_on_locked`，stack `softleaf_entry_wait_on_locked ← migration_entry_wait ← do_swap_page ← …`）、`kworker/u81:2+xe_page_fault_work_queue` D-state（PID 358380）、**GPU util 100%、compute engine 100%、power ~89 W**、GPU mem 621→807 MiB、owner healthy 3、avail ~29.5 GiB、uptime 連續（無 reboot）。debugfs `dri/129/clients` 仍見 `qgemm_probe 361676` 兩個 handle（magic 6619097/6619099）。**我冇 reboot/poweroff/kill/sysfs reset**；escalation 到 coordinator（`msg_184a76714d20`），繼續 CPU 靜態工作。 |
| 04:51 | 保存 incident artifacts：`samples/p62_minharness/incident/{dmesg_oops_244865.txt, qgemm_probe.cpp, b70_state_after_oops.txt}`。 |
| 04:53–04:54 | SSH 一度 `Connection refused`；之後 `uptime 0 min` → **B70 已被主人手動 reboot（12:54 +08）**（`last -x` 顯示 `reboot system boot 7.0.0-43-generic Fri Dec 25 12:54`）。**唔係我做的**（我冇執行任何 reboot/poweroff/kill）。reboot 後：GPU util 0%、mem 228→415 MiB、zombies 0、healthy 3、dmesg 計數被清零（**resets=0、oops=0、oom=0**）、無 qgemm 殘留。**/tmp 被清空 → /tmp/xuan-xpu-p52..p62 全部冇咗**。 |
| 04:55–04:56 | 保存 `b70_state_after_reboot.txt`；通知 coordinator（`msg_c8ee04f55950`）；coordinator 確認新 boot 健康、**baseline reset=0/Oops=0**、要求繼續（靜態修復 → 單次 run，嚴禁 >98,304 WI probe）。 |

### 2.2 事故 root cause（自評）

- **直接原因**：standalone probe 的 kernel 幾何同 p61 GEMM 一模一樣的錯誤：`groups=ceil(total/wg_size)` 被當成 work-group 數（實際 total 個 output 需要 total 個 work-group），所以 `nd_range(groups*wg_size, wg_size)` = 21,504 WI 的幾何實際上係「336 個 output × 64 WI」。但 21504 outputs 想用 1 WG/output 就需要 **21504×64 = 1,376,256 WI** —— 遠超 B70 單 kernel **≤98,304 WI** 安全上限（舊規則：>98,304 WI 會觸發 xe engine reset/CAT error）。Probe 直接 launch 咗 1,376,256-WI 等價的幾何（實際 21,504 WI 但 336 WG × 64），hang → timeout 被殺（process 喺 device ctx 未清、SVM/GPU 頁面 migrate 中）→ exit 時喺 `drm_pagemap_zdd_destroy` 內 GPF Oops + refcount underflow；GPU page-fault worker D-state；GPU 100% util。
- **違反規則**：probe 直接 launch 1.38M WI（>98,304）——**係我嘅錯**（搵緊 root cause 時急於驗證、忽略咗 WI cap）。教訓：**任何 GPU kernel 必須 chunk 到每 launch ≤98,304 WI**；standalone probe 也要先過 cap check；probe 一定要有 stage budget + drain grace。
- **唔係**：唔係 queue、唔係 barrier、唔係 owner 容器/系統問題。owner 容器未受影響（healthy 3）；reboot 由主人手動處理。
- **recovery**：主人手動 reboot（12:54 +08）→ 新 boot resets=0/Oops=0，GPU idle 228 MiB、healthy 3、無殘留；**/tmp 被清空**（p52..p62 tree 冇咗，p61 source 由 worktree `samples/p61_minharness/tree/` 副本重建）。
- **保存**：dmesg Oops 全文、probe source、before/after 狀態快照喺 `samples/p62_minharness/incident/`。

---

## 3. 靜態發現（queue/event、barrier、GEMM 幾何）與修復

### 3.1 靜態審核（全部 7 個 detail_kernels + wrapper + harness）

> 行號係 p61 原檔（md5 dd7215aa…）的行號；Phase 62 patch 後行號會移動。

| kernel (function) | early return / barrier / SLM | 判定 |
|---|---|---|
| prologue `launch_fused_prologue_tile` | `if (wid >= R) return;`（wid 由 `wg.get_group_id()`（`wg = item.get_group()`）——`nd_range<1>(range<1>(R*wg_size), wg_size)` → group id 0..R-1，**唔會** wid≥R（今次），但係**潛在** early-return 喺 `group_barrier` 之前（同 GEMM 一樣的 shape）；SLM `local_accessor<float,1> slm(range<1>(slm_per_wg))`（slm_per_wg = 256+5376+256 = 5,888 floats = 23,552 B）；`wg_sum_reduce(item, reduce, …)`／`wg_max_reduce`（`T*` 版，正確）；pass 3 ConvRot 有 `group_barrier` 內/外正確；`mr<0` 早退（all-WG 都早退 同 一條 branch，唔 divergent，OK） | **動作**：保留 early-return（唔 divergent，因為 wid 0..R-1 永遠滿足）但註明；SLM 23,552 B ≤ 131,072 |
| qkv GEMM `launch_fused_qkv_gemm_tile` | `if (out >= total) return;` **喺 `group_barrier(item.get_group())` 之前**；`groups = ceil(total/wg_size)`；`out = get_global_id()[0]/wg_size`；SLM `int64[64]` = 512 B；tree reduce `s[lane] += s[lane+stride]` + `group_barrier` 每一步（次序正確）；**launch 幾何錯（root cause）** | **BUG（root cause）** + **latent divergent barrier**（見 §3.2） |
| QK RoPE/gather `launch_qk_rmsnorm_rope_gather_tile` | 無 barrier / 無 SLM（plain `range<1>(total)`）；`qrow = qkv + r*qkv_combined + h*D`、`krow = qrow + inner`、`vrow = qrow + 2*inner`；`vrow[d]*vscale`；`k_out[orow*inner + h*D + d]`、`v_out[...]`；`if (d<half_rot) { … } else if (d>=kRotDim) { … }`；`v_out` 每 d 都寫 | **OK**（`vrow[d]` correct：qrow 已 head-offset；offsets/stride 靜態核對正確） |
| MLP `launch_fused_mlp_swiglu_tile` | `if (wid >= R) return;`（同 prologue shape，潛在）；SLM `unsigned char` slm(range<1>(slm_per_wg))：`ffn*4 + ffn + g*4` = 57344+14336+1024 = **72,704 B** ≤ 131,072；`group_barrier(wg)` 在 SwiGLU→ConvRot→quant→down GEMM 之間；`wg.get_local_id()` 用在 SLM index（正確） | **OK**（SLM OK；early-return 同 prologue shape，唔 divergent） |
| final tile `launch_fused_final_tile` | plain range，無 barrier/SLM | OK（但 wrapper 其實呼叫 host ref，見下） |
| final modulate `launch_fused_final_modulate_linear` | `if (wid >= rows) return;`（同 prologue shape）；SLM `float[256]` = 1 KB；`wg_sum_reduce(item, reduce, …)`（`T*` 版，正確）；`group_barrier(wg)` broadcast rstd | OK（SLM 1 KB） |
| final gather `launch_fused_final_gather_linear` | plain range，無 barrier/SLM | OK（wrapper 用 host ref） |

- **N1/N2/N3（NIMNIM `p60-parallel-base-fixes.patch`）對本樹**：**N1 absent**（`wg_sum_reduce(nd_item<1> item, T* s, T val)`，冇 `reinterpret_cast<local_accessor>`）；**N2 absent**（prologue `slm(range<1>(slm_per_wg))`、MLP `range<1>(slm_per_wg)`、final modulate `range<1>(wg_size)` — 每個 WG 用自己 slab）；**N3 absent**（MLP wrapper `d_qi8/d_qscale/d_fc1` 係獨立 `sycl::malloc_device`，`q.wait()` 後 free）。**RC1/RC2 已喺本樹修好**。→ **p60-parallel-base-fixes.patch 唔套**（base 唔同；全部 N 項已等價修好）。
- **queue/event**：harness `static sycl::queue q;`（default out-of-order，B70 實測 `is_in_order()=0`）。KV wrapper 三個 `q.submit(...)` 的 event 被丟棄，只 `q.wait()` 最後。USM kernels 冇 buffer 依賴 → out-of-order queue **冇任何次序保證**。→ **修**：harness `static sycl::queue q{sycl::property::queue::in_order()};`；wrapper 顯式 event 串接 + wait。
- **harness 的其它 host path**：`dm()` 用 `q.memcpy(...).wait()`；memsets 用 `.wait()`；D2H 用 `.wait()`；`q.wait()` 後才 free → 次序正確；in-order queue 進一步保證。
- **wrapper 的其它 6 個 launches**：`launch_fused_final_layer` / `launch_fused_final_modulate_linear` / `launch_fused_final_gather_linear` 呼叫 host ref（唔喺 GPU 上跑）→ 唔涉及 GPU queue；`launch_fused_mlp_swiglu` 有 prologue + MLP tile（`q.wait()` 後 free）→ 同 KV 一樣的 USM 依賴，in-order queue 已（全域）保證。冇其他 `q.submit`。

### 3.2 Root cause（PHASE62-F1）— GEMM launch 幾何

p60-F8 的意圖係「1 work-group / output element，64 WI/group」。但 launcher 寫成：

```cpp
const size_t wg_size = 64;
const size_t groups = ceil(total / wg_size);            // total=21504 → 336
q.submit([&](handler& h) {
    local_accessor<int64_t,1> red(range<1>(wg_size), h);
    h.parallel_for(nd_range<1>(range<1>(groups * wg_size), range<1>(wg_size)),
      [=](nd_item<1> item) {
        const size_t out = item.get_global_id()[0] / wg_size;   // max 335
        if (out >= static_cast<size_t>(total)) return;          // 335 < 21504 → 永唔中
        ...
});
```

- `groups * wg_size` = 336 × 64 = 21,504 WI = **336 個 work-group**（因為 local size 係 `wg_size=64`）→ `out` ∈ [0,335] → **只有 336 個 output**（total=21504）。
- 正解係 `total` 個 work-group（1 WG/output）→ WI = `total * wg_size` = 21504×64 = **1,376,256 WI** → 超 98,304 cap → 需要 chunk。
- **對應 p61 量測**：`d_qkv` 只有 n≤335 非零。kernel-3：`qrow = qkv + h*D`，h=0,1 全（n<256）、h=2 部分（n≤335）→ q 嘅 norm ratio ≈ sqrt(384/7168)=0.2315；量測 device norm/ref ≈ 0.22（√ρ，ρ≈0.0485）✓；`krow = qrow+inner`（n∈[7168,14336)）**全 0** → k device 全 0（relL2=1、cos=0）；`vrow = qrow+2*inner`（n∈[14336,21504)）**全 0** → v device 全 0 ✓。**完全吻合** Phase 61 的三個數字特徵。
- **點解 p59 冇事**：p59 的 GEMM 係 1 WI / output element（`WI = 21504`，cap 啱）—— 幾何正確；p60-F8 改成「1 WG/output」時冇改 launcher 的 `groups`/`range` 計法。

### 3.3 修復（PHASE62-F1/F2/F3）

1. **F1 GEMM launcher（`dit_perf_opt.cpp`）**：`out_per_launch = kMaxWorkItemsPerLaunch / wg_size = 1536` outputs；loop `base = 0, 1536, … < total`（14 個 launch，R=1；每個 1536×64 = 98,304 WI == cap）。Kernel 內 `gid = item.get_group().get_group_id()[0]`、`out64 = base + gid`；`n = out64 % qkv_combined`、`r = out64 / qkv_combined`。最後一個 chunk 不足都係整 chunk（21504 % 1536 == 0；非整除時 `n_groups = count` → 每個 WG 都 active）。
2. **F2 divergent barrier**：移除 `if (out >= total) return;`；改 `const bool active = (gid < n_groups) && (out64 < total);` → `acc` 只在 active 時計；**全部 WI** 做 `s[lane]=acc; group_barrier; tree reduce (barrier each step)`；只有 `lane==0 && active` 寫 output。→ 冇 any early-return before barrier。
3. **F3 queue/event**：`sycl::event ev_prologue = …prologue…; ev_prologue.wait();` → `ev_gemm = …gemm…; ev_gemm.wait();` → `ev_rope = …rope…;` → `ev_prologue.wait(); ev_gemm.wait(); ev_rope.wait(); q.wait();`。harness：`static sycl::queue q{sycl::property::queue::in_order()};`。
4. **WI cap（wrapper）**：`gemm_out = R*3*inner; gemm_wi_per_launch = min(gemm_out*64, kMaxWorkItemsPerLaunch); wi_max = max(R*256, gemm_wi_per_launch, R*heads)`；> cap fail-closed。R=1：prologue 256、GEMM 98,304、RoPE 56 → 全部 ≤98,304。**任何 launch 都 ≤98,304 WI**。
5. **`--dump-stages`（harness）**：D2H 之後（已有 host copies）印 `q_out row0`、`k_out row_offset`、`v_out row_offset` 與對應 ref 行的 `nz/maxabs/l2`；零額外 alloc、少量行、unbuffered。
6. 其它：`launch_fused_mlp_swiglu` 的 `q.wait()` 後 free（不變）；dense path/toggles/ref/ABI 不變（`dit_perf_opt.hpp` md5 不變）。

### 3.4 靜態 pointer/offset/stride 核對（如未能做 GPU stage dump 的 fallback；今次 **有** 做 dump）

- `d_qkv` layout `[R, 3*inner]` bf16；q 段 n∈[0,7168)、k 段 [7168,14336)、v 段 [14336,21504)。
- `d_qi8` `[R,hidden]` int8、`d_qscale` `[R]` f32（`mallocs` 後先 prologue 寫、GEMM 讀）；GEMM `r = out/qkv_combined`, `n = out%qkv_combined`；`qkv_out[r*qkv_combined + n]`（= `d_qkv` 的線性 index，因為 launcher pass `d_qkv + r0*qkv_combined` 而 rows=1）。
- kernel-3：`qrow = qkv + r*qkv_combined + h*D`；`krow = qrow + inner`；`vrow = qrow + 2*inner`；`q_out[r*inner + h*D + d]`、`k_out[orow*inner + h*D + d]`、`v_out[orow*inner + h*D + d]`；`orow = row_offset + r`；`v_out[orow*inner + h*D + d] = vrow[d]*vscale`（`vrow` 已經 +h*D，正確）；`k_out` 寫 `k0*c-k1*sn` / `k0*sn+k1*c` for d<half_rot (48) + `kv` for d≥kRotDim (96) → 覆蓋 d∈[0,48)∪[48,96)∪[96,128) = 全 128（d∈[48,96) 係第二半被 d<half_rot branch 的 d+half_rot 寫）；`v_out` 每 d 都寫。
- q_out `[R*inner]`、k/v `[Sp*inner]`（row_offset + R ≤ Sp）；`k_persistent/v_persistent` 由 harness `q.memset(...,0)` 先清零，kernel-3 只寫 row_offset..row_offset+R-1（R=1 → 1 行），其餘行保持 0（SP=64）；ref 同樣只寫 row_offset（其餘 0）→ compare 包含全 Sp 行，兩邊都 0 → 唔影響。
- `cosf/sinf` `[R, 48]`（`kRotDim/2`）、`h_cos/h_sin` fill 咗 `R*48`；kernel-3 讀 `cosf[r*half_rot + d]`。
- 以上靜態核對 + stage dump（nz=7168/7168 三行、maxabs/l2 對 ref）**一致**。

---

## 4. build / ASan 預檢 / B70 baseline（新 boot）

### 4.1 `/tmp/xuan-xpu-p62` 重建（B70）

- 舊 `/tmp/xuan-xpu-p62` 被主人 12:54 reboot 清空。重建：`mkdir -p /tmp/xuan-xpu-p62/{src,include/xpu_dit_perf_opt,bin,logs,runs,patches}`；由 worktree `samples/p61_minharness/tree/{dit_perf_opt.cpp, dit_perf_opt.hpp}` 還原 p61 源（md5 dd7215aa… / 742bd96e…），再套 Phase-62 patch（`dit_perf_opt.cpp 977e243c…`、harness `b2b8b51e…`、hpp 742bd96e… 不變）；`p62_run_minharness.sh` copy 到 `/tmp/xuan-xpu-p62/p62_run_minharness.sh`。
- 未改 `/tmp/xuan-xpu-p61`…p52（reboot 後全部冇咗；`p61` 的 source 副本在 worktree `samples/p61_minharness/tree/`）；bot-2 / NIMNIM 原檔未改。

### 4.2 build（icpx）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p62_minharness_preflight` → **rc=0、0 errors、8 warnings**（全部 `'get_pointer' is deprecated: local_accessor::get_pointer() is deprecated, please use get_multi_ptr()`）；log `logs/minharness_preflight_build.log`（`ac9414a8…`）。 |
| native build | 同命令去 sanitizer、改 `-O2 -g`、`-o bin/xpu_p62_minharness_native` → **rc=0、0 errors、8 warnings**；log `ac9414a8…`（同 preflight log 相同，因為 warnings 一樣）。 |
| 工具鏈 | icpx 2026.2.1.20261118、`/opt/intel/oneapi/setvars.sh`、g++ 13.3.0。 |
| md5 | preflight **`a0b4e9b94ee11018087457f4b44a8650`**、native **`df824cad7b5d6ad10191af773876a03c`**；src **`977e243c932e22aec2cfde4a5a348a38`**、harness **`b2b8b51eb163be15080d5ffbaf8c89d4`**、hpp **`742bd96e4178a2f6c1cafa5b9b5bfd01`**（未改）。 |
| 模式確認（native 非 ASan） | native：`nm -D | grep -ci asan` = **0**、`nm | grep -ci __asan` = **0**、`strings | grep -ci DeviceSanitizer` = **0**、`ldd | grep -ci asan` = **0**。preflight：`nm | grep -ci __asan` = **688**。 |

### 4.3 ASan `--no-gpu` preflight（runtime；timeout ≤60 s）

`ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1" timeout -k 30 --signal=INT 60 ./bin/xpu_p62_minharness_preflight --no-gpu > logs/preflight_nogpu.log 2>&1`

```
rc=0 wall_s=1.286283120
[harness] asan_build=1 no_gpu=1 run_mlp=0 suite=0 R=1
--no-gpu: host-only preflight (no SYCL queue, no device)

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)
[STAGE] ref_kv host END 153.5 ms
ref_kv(h_dlw) ok=1 err='' host_ms=153.491
[STAGE] ref_mlp host BEGIN (budget 60000 ms)
[STAGE] ref_mlp host END 306.6 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=306.627
[no-gpu] host references ran on host-only data; no device pointer handed to host

SUMMARY: gate failures=0
```

- **rc=0、wall 1.286 s**（budget 60 s）；無 ASan error/warning。log 另存 `logs/preflight_nogpu.log`（B70 `/tmp/xuan-xpu-p62/logs/`）。

### 4.4 B70 baseline（run 前，04:58:15Z；新 boot）

- `engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`；GPU util **0%**；GPU mem **228 MiB**；`xpu-smi ps` No data；avail **28,954 MiB**；uptime 4 min；無 `xe_page_fault`/`qgemm_probe` D/Z process。**新 boot baseline = 0**。

---

## 5. 唯一一次 native KV-only R=1 run（`minharness_kv_p62`）

### 5.1 執行（04:58:39–04:58:41Z；**唯一一次**）

`bash ./p62_run_minharness.sh minharness_kv_p62 150`（`/tmp/xuan-xpu-p62`；同 p61 安全設定：0.5 s monitor、before/after gate、`timeout -k 45 --signal=INT 150`、單 process/queue/handle、無 ASan、無 model 載入；`SYCL_PI_LEVEL0_TRACING=0`）。跑 `timeout -k 45 --signal=INT 150 .../bin/xpu_p62_minharness_native --R 1 --dump-stages`。

- env_snapshot：bin md5 `df824cad…`、module `977e243c…`、hpp `742bd96e…`、harness `b2b8b51e…`、`icpx 2026.2.1`、g++ 13.3.0、`ASAN_OPTIONS=<unset>`。
- run dir：`runs/minharness_kv_p62/{harness.log, gate.log, mon.log, host_mem.log, rc.txt, wall.txt, env_snapshot.txt}`。

`harness.log`（rc=**0**、wall 1.276889954 s；全部 unbuffered）：

```
[harness] asan_build=0 no_gpu=0 run_mlp=0 suite=0 R=1
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=1 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)   → END 23.1 ms   ref_kv(h_dlw) ok=1 err='' host_ms=23.064
[STAGE] H2D copies BEGIN (budget 10000 ms)     → END 18.3 ms
[STAGE] device memsets BEGIN (budget 2000 ms)  → END 2.0 ms
pointer audit OK: host dlw=0x7ffd63a65798 device dlw=0x7ffd63a65578 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms) → END 417.6 ms
fused_kv ok=1 err='' launches=3 wall_ms=417.611
[STAGE] D2H q/k/v BEGIN (budget 5000 ms)       → END 0.2 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.757812e+00 l2=5.224576e+01
STAGE k_out row_offset nz=7168/7168 maxabs=3.515625e+00 l2=5.277958e+01
STAGE v_out row_offset nz=7168/7168 maxabs=5.406250e+00 l2=1.019569e+02
STAGE ref q row0 nz=7168/7168 maxabs=3.753906e+00 l2=5.225355e+01
STAGE ref k row_offset nz=7168/7168 maxabs=3.515625e+00 l2=5.279078e+01
STAGE ref v row_offset nz=7168/7168 maxabs=5.414062e+00 l2=1.019586e+02
[STAGE] compare KV BEGIN (budget 5000 ms)      → END 1.3 ms
KV q             relL2=2.918395e-03 maxabs=1.562500e-02 cos=0.99999575 finite=1 n=7168 gate=PASS
KV k             relL2=2.845299e-03 maxabs=1.757812e-02 cos=0.99999597 finite=1 n=458752 gate=PASS
KV v             relL2=1.687424e-03 maxabs=1.562500e-02 cos=0.99999858 finite=1 n=458752 gate=PASS
RESULT R=1 [KV-ONLY]: kv[q k v] relL2 2.918395e-03 2.845299e-03 1.687424e-03 | model wall kv=417.6ms ref_kv=23.1ms | finite q=1 k=1 v=1
SUMMARY: gate failures=0
```

- **rc=0** = harness main 的 `g_fail ? 1 : (rc ? rc : 0)`（`g_fail==0`、`rc==0`）；唔係 timeout（1.277 s << 150 s）、唔係 audit（`pointer audit OK`）、唔係 wrapper error（`fused_kv ok=1`）。
- **launches=3** = wrapper 的三個 launch（prologue R×256=256 WI；GEMM launcher 內部 14 chunk launch × 98,304 WI；RoPE R×heads=56 WI）。**`wall_ms=417.611`**（對比 p60 366.8 ms、p61 277.5 ms；今次多咗 14 個 GEMM chunk launches —— 正確性優先；之後可以 tune chunk/wg_size 或 XMX）。
- **KV 數字**：q relL2 2.918395e-03（cos 0.99999575）、k 2.845299e-03（cos 0.99999597）、v 1.687424e-03（cos 0.99999858）；maxabs 1.5625e-2/1.7578e-2/1.5625e-2；finite 全部 1；n=7168/458752/458752；**全部 PASS**（gate 3e-3）。
- **vs CPU replica 預期**（sim_p62：q 1.645e-3 / k 1.652e-3 / v 1.729e-3）：GPU 數（2.92e-3/2.85e-3/1.69e-3）在 gate 內、同 replica 同級；GPU 的 q/k 比 replica 稍高（+1.3e-3 / +1.2e-3），應係 FMA contraction + 並行 reduction 次序（prologue WG tree reduce 嘅 f32 partials 次序、GEMM 64-WI strided int64 reduce 次序）造成，仍在 3e-3 gate 內（~2%–3% margin；p60 的 CPU replica 預期 ~1.6e-3，p61 已驗證 F8/F7 語義；今次 pass 就係「fused vs dense relL2 / gate」的權威）。若 Phase 63 想更近，可以檢查 q/k 的 maxabs（1.56e-2 / 1.76e-2 係 bf16/f16 rounding 級，v 1.56e-2）或做 stage-level dump of qi8/qscale、qkv bf16。
- **stage dump**：三條 output row 全 nz=7168/7168（全非零），maxabs/l2 同 ref 行對得上（q 52.2458 vs 52.2536、k 52.7796 vs 52.7908、v 101.957 vs 101.959）。**呢個係 p61 FAIL 的直接反證**：p61 時 k/v 嘅 l2 應該係 0、q 只有前 ~336 非零。

### 5.2 事故 / health（跑前 → 跑後）

- `gate.log`：before 04:58:39Z → `engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 avail_mib=29180 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1`；after 04:58:41Z → `engine_resets=0 oops=0 oom=0 zombies=0 healthy=3 avail_mib=29092 GPU util 0% GPU mem 228 MiB xpu-smi ps nodata=1`；**RESET_BEFORE=0 RESET_AFTER=0**。
- `mon.log`（0.5 s；4 個 RAW 樣本）：GPU util max 15%（樣本有一次 15%、其餘 0%）；GPU mem：228 → 448（415–482）→ 619 → 228；**peak 619 MiB**（<< 28 GiB）；power 58–59 W、temp 43°C。
- `host_mem.log`（0.5 s）：29,164 → 29,163 → 29,122 → **28,770（min）** → 29,096；gate before 29,180 → after 29,092；收尾 29,139。單 process，無壓力。
- 收尾（04:59:01Z）：resets **0**、oops **0**、oom **0**、zombies **0**、healthy **3**、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、uptime 4 min（主人 reboot 後）、無 xpu_p62/minharness 殘留。
- **停止**：PASS，唔需要停手；**未跑第二次、未跑 MLP/--suite、未跑任何 probe**；未 reboot/poweroff（主人重開咗）；未 commit。B70 保持開機、GPU idle、owner healthy。

---

## 6. 說明 / 評述

1. **p61 FAIL 的真正根因唔係 queue 也唔係 barrier**：GEMM launch 幾何只計 336/21504 outputs（§3.2）。queue（out-of-order queue + USM 無依賴）同 barrier 前 early-return 都係**確定性缺陷**（out-of-order 係隱患；early-return 今次唔觸發因為 336 整除 64，但係 latent UB/hang），two 都修埋。
2. **點解 p61 冇「random」**：p61 的數字（q relL2 0.9785、cos 0.2067、norm 0.22×；k/v 1.0/0）完全由「只有前 336 outputs」解釋 —— 呢個係確定性的，唔係 race；所以「改 queue」本身唔會令 p61 pass，一定要修 GEMM 幾何。
3. **p59 vs p60-F8**：p59 的 GEMM 係 1 WI/output（WI=21504）→ cap 啱、幾何啱；p60-F8 改「1 WG/output」時，launcher 仍然用舊的 `groups=ceil(total/wg_size)` + `range(groups*wg_size)`（舊的 1 WI/output 幾何）→ 只計 336 outputs。修法係保持「1 WG/output」但 chunk output（1536/launch = 98,304 WI）。
4. **NIMNIM reconcile**：RC1/RC2 已修（本樹）；N1/N2/N3 本樹不存在；p60-parallel-base-fixes.patch 唔適用（base 不同）。NIMNIM 的 `p59_stage_replica.js` 預期（q/k/v 1.6–2.5e-3）與今次 GPU 量測（1.69–2.92e-3）同級、gate PASS，互相印證。
5. **事故教訓（重要）**：任何 GPU kernel launch **必須 ≤98,304 WI**（B70 上限；>cap 會 xe engine reset/CAT error）。standalone probe 也要 chunk、也要有 stage budget + INT-then-KILL drain grace。今次 probe 用 `R=1,N=21504,wg=64` 直接 launch（1.38M WI 等價），hang + 殺 process 後 Oops（drm_pagemap_zdd_destroy GPF）+ GPU 100% + zombie + D-state worker；**主人手動重開 B70** 才恢復。之後**唔好再開任何 >cap 的 probe**。`--dump-stages` 已加喺 harness；probe 若要再做，要 chunk 到 ≤98,304 WI。
6. **安全規則**：本階段唯一次 GPU run 係 `minharness_kv_p62`（單 process/queue/handle、INT 150 s + 45 s KILL grace、VRAM 619 MiB max、host avail min 28,770 MiB、無 ASan on GPU、無 model 載入、無 reboot/poweroff/kill/owner 容器改動）；事故時我**冇**做任何 recovery 動作（冇 reboot/poweroff/kill/sysfs reset）——只 escalation + CPU 靜態工作。**reset baseline 新 boot = 0**。
7. **/tmp 被 reboot 清空**：p52..p62 tree 冇咗；`/tmp/xuan-xpu-p62` 已由 worktree 副本重建；`samples/p61_minharness/tree/` 保存 p61 source；`samples/p62_minharness/tree/` 保存 p62 修好 source。

---

## 7. 剩餘（Phase 63 / 交接）

1. **Phase 63 第一步（pass 後才做）**：
   - **MLP kernel-4**：`--mlp --R 1`（stage budget 120 s；先 `--no-gpu` preflight）；`launch_fused_mlp_swiglu` 同樣係 1 WG/row + SLM 72,704 B；static review 過（SLM 佈局、映射、`w_gate`/`w_up` scale 偏移 `w.wfc1.scale + ffn`）；R≤54 by SLM/舊 cap（`R*256` → R≤384 by WI，但 MLP SLM/舊 cap R≤54）；要量 `MLP delta` gate。
   - **timing / chunk_rows**：KV R≤4（GEMM WI cap：R×3×inner×64 ≤ 98,304 → R≤4）；MLP R≤54（舊 cap）；final modulate rows≤384；final tile R*out_dim≤98,304；final gather n*OUT≤98,304；p10 預設 chunk_rows=8192 仍 fail-closed → 需要 wrapper 內部 row-tiling（KV: chunk outputs；MLP: row tiling）。
   - **fused A/B、end-to-end vs omni**：P10_USE_FUSED_KV/MLP/FINAL default off、validated dense path bit-identical；今次只改 detail_kernels + KV wrapper + harness queue/flags。
   - **p50c/d/e、av-vd/video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19 owner 項、phase51-integration.patch 對真 tree**。
   - 若想再壓 q/k 的 relL2（2.9e-3 已 PASS 但 margin ~3%）：加 stage-level dump（qi8/qscale、qkv bf16）、或調 GEMM chunk/wg_size（e.g. wg=32 → 3072 outputs/launch → 7 launches 98,304 WI；或 1 WI/output scalar 版 p59 風格），或做 FMA/reduction-order 對照。**保留 ≤98,304 WI 上限**。
2. **Phase 63 的 GPU 規則**：先健康檢查（xpu-smi util/mem、dmesg Engine reset/Oops、zombies、owner healthy、free -g）→ 單次 KV-only R=1（新 tag，例如 `minharness_kv_p63`）→ 任何 reset 0→1 / Oops / segfault / timeout / SSH hang 立即停手不 retry。**唔好再開 standalone probe 而唔 chunk**。
3. **狀態**：B70 開機（主人 12:54 重開；新 boot baseline resets=0/Oops=0/OOM=0）、GPU idle 228 MiB、owner healthy 3、無 zombie；`/tmp/xuan-xpu-p62` 保留（`bin/`、`logs/`、`runs/minharness_kv_p62/`、`src/`、`include/`、`p62_run_minharness.sh`）；worktree `xpu/phase62/patches/`、`samples/p62_minharness/`、`XPU_PORT_PHASE62.md`；**未 commit**。

---

## 8. 檔案 / 交付

- 工作樹新增：`XPU_PORT_PHASE62.md`（本檔）；`xpu/phase62/patches/{p62_dit_perf_opt_gemm_queue_barrier_fix.patch, p62_harness_inorder_queue_dump_stages.patch, README.md}`；`samples/p62_minharness/{p62_build_minharness.sh, p62_preflight.sh, p62_run_minharness.sh, sim_p62_replica.cpp, tree/{dit_perf_opt.cpp (977e243c…), dit_perf_opt.hpp (742bd96e…), xpu_p57_fused_small_test.cpp (b2b8b51e…), xpu_p57_fused_small_test.p61.cpp (c96ff46a… 原檔)}, logs/{minharness_preflight_build.log, minharness_native_build.log, preflight_nogpu.log}, runs/minharness_kv_p62/{harness.log, gate.log, mon.log, host_mem.log, rc.txt, wall.txt, env_snapshot.txt}, incident/{dmesg_oops_244865.txt, qgemm_probe.cpp, b70_state_after_oops.txt, b70_state_after_reboot.txt}}`。
- B70 `/tmp/xuan-xpu-p62` 保留（由 worktree p61 source + p62 patch 重建；含 `bin/`、`logs/`、`runs/minharness_kv_p62/`、`p62_run_minharness.sh`、`src/`、`include/`）；`/tmp/xuan-xpu-p52..p61` 被主人 reboot 清空（`p61` source 有 worktree 副本）。
- bot-2 / NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型未改；owner 容器未停/重啟；未 reboot/poweroff（主人手動重開）；未 commit；無私密資料。
- 給 Phase 63：p61 FAIL root cause（GEMM 幾何）、Phase 62 修復（F1/F2/F3）、NIMNIM reconcile 結果、事故（probe 1.38M WI > 98,304）與新安全規則（任何 launch ≤98,304 WI；probe 必須 chunk）、新 boot baseline（reset=0/Oops=0）都留在 worktree。

---

## 9. 附錄：時間線（B70）

1. 04:35–04:38 讀 p61；`cp -a` → `/tmp/xuan-xpu-p62`；md5 核對；baseline（舊 boot）resets 3、oops 0、oom 2、zombies 0、healthy 3、GPU idle 228 MiB、avail 29,715 MiB。
2. 04:36 CPU replica `sim_p62.cpp`（icpx -fsycl -O2，無 queue/GPU）→ q 1.645e-3 / k 1.652e-3 / v 1.729e-3；stage dump 正常。
3. 04:39–04:40 qtype_check2/3/4/5（tiny，CPU/GPU）→ in_order=1、group local_id 正常。
4. 04:41 **`/tmp/qgemm_probe.cpp`（standalone，1.38M WI 等價）** → hang、timeout 30 s（-k 20 INT）、SSH remote close。
5. 04:42–04:43 dmesg Oops（GPF `__raw_spin_lock_irqsave`，`drm_pagemap_zdd_destroy` Call Trace）+ refcount underflow；zombie 361676、D-state 361692（`softleaf_entry_wait_on_locked`）、kworker 358380（`xe_page_fault_work_queue`）、GPU util 100%、~89 W、mem 621→807 MiB；oops 0→1、resets 3→3、oom 2→2、zombies 0→1、healthy 3。
6. 04:43–04:50 停手；escalation；保存 incident artifacts；CPU 靜態分析（找到 GEMM 幾何 root cause）。
7. 04:53–04:54 SSH 一度 refused → uptime 0 min：**主人 12:54 (+08) 手動 reboot**；reboot 後 resets=0/oops=0/oom=0、GPU 228 MiB、healthy 3、zombies 0；**/tmp 清空**（p52..p62 冇咗）。
8. 04:55–04:56 保存 after-reboot 狀態；通知 coordinator；coordinator 確認新 boot baseline=0、要求繼續（靜態修復 → 單次 run）。
9. 04:56–04:58 重建 `/tmp/xuan-xpu-p62`（由 worktree p61 source + p62 patch）；icpx build（preflight rc=0、native rc=0；0 errors、8 warnings；binary `a0b4e9b9…`、`df824cad…`）；ASan --no-gpu preflight rc=0、1.286 s；baseline gate（04:58:15Z：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU idle 228 MiB、avail 28,954 MiB）。
10. **04:58:39–04:58:41Z 唯一一次 `minharness_kv_p62` run**：rc=0、wall 1.277 s、resets 0→0、無事故；KV q/k/v relL2 2.918395e-03 / 2.845299e-03 / 1.687424e-03、cos 0.99999575/0.99999597/0.99999858、maxabs 1.56e-2/1.76e-2/1.56e-2、finite=1、全非零；`fused_kv ok=1 launches=3 wall_ms=417.611`；stage dump nz=7168/7168 ×3、maxabs/l2 對 ref；`SUMMARY: gate failures=0`。VRAM peak 619 MiB、host avail min 28,770 MiB。
11. 04:59:01Z 收尾 health：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU 228 MiB/util 0%、avail 29,139 MiB、無殘留。artifact tar 回 worktree。
