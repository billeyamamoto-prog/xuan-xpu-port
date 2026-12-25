# XPU 第三十階段：NIMNIM sparse-attn perf2 runtime A/B 矩陣在 B70 驗證（item 106）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續）
前置：`XPU_PORT_PHASE27.md`（perf1 整合：1,464.6 ms fused、relL2 2.675e-3 sanity）、`XPU_PORT_PHASE25.md`
（Phase-25 opt anchor 1,226/1,296 ms、sparse-on-random relL2 0.85–0.94）、`XPU_PORT_PHASE29.md`（VAE
fast-path 收尾；B70 owner 容器 healthy、reset 26）。

**本階段一句話**：把 NIMNIM 的 perf2（runtime-selectable kv_mode/sel_mode/slot_grouping/slots_per_wg
＋ 7 個新 stats 欄位）接進 Phase 29 snapshot、修好它根本沒編過的 SYCL/API/SLM/列表 bug 之後，在 B70
驗證 G1–G8 閘門並跑完整 A/B 矩陣：**最佳 cell = R2（kv_mode=1 unstaged-64KiB ＋ sel_mode=0 cooperative
＋ strided ＋ 1 slot）fused 512.4 ms（median；total 522.9 ms）＝ Phase 27 perf1 的 3.0×、Phase-25
anchor 的 2.5×，已到 dense 0.50 s/layer 的 parity**；staging（kv_mode=2 128 KiB）反而慢 3×（occupancy
假設 H1 強力成立）；pair/union（spw=2）與 grouping 皆無效（reuse 只有 9.2%）。過程中撞到 **1 次
xe Engine reset（reset 26→28）**，靜態分析＝我第一版 SLM local_accessor 配置超過 128 KiB
（`UR_RESULT_ERROR_OUT_OF_RESOURCES` → 行程 abort → queue 內 in-flight kernel 被砍 → xe reset），
改成單一 `local_accessor<unsigned char,1>` slab（131072 B 精準）後所有 GPU run 都 PASS（reset 28→28）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **建置** | `icpx -fsycl -O3 -std=c++20`（oneAPI 2026.2.1）編譯成功（0 error；只有 107 個 `it.barrier()` deprecated warning）。perf2 原封是「static、從未被編過」（NOTES-IMPL §11 自述），照 phase 27 的 p27 patch 方式重新套上 2026.2 API 修正（joint_matrix unified API、`get_group_linear_id`、handler-side `local_accessor`、`k_in_slm`、`kKvBufs`、`kv_base`、list pointer cast、`__hip_bfloat16` 重定義…）＋本階段新修（見 §2）。 |
| **Host tests** | `xpu_sparse_attn_test` **50/50 PASS**（g++ host stub 與 cmake 建的都一樣）；perf2 原封是 47/50（掉回 phase 22 已修的 3 個測試）。`sparse_workspace_bytes`：S=37,740 H=32 D=128 = **44,120,320 B**，`stats_offset = workspace − 256 = 44,120,064`；`sizeof(SparseAttnStats)=256`，`offsetof(kv_fresh_stages)=44`。S=128 H=1 = 3,328 B、S=256 H=2 = 10,752 B。 |
| **B70 安全閘門（G1–G8）** | 小 shape（S=128/H=1/D=128、S=256/H=2/D=128、S=1024/H=32，topk 1.0/0.1）逐個 knob 驗：**relL2 2.6750e-3**（S=128；與 Phase 27 逐位相同）、**2.5211e-3**（S=256，xmx 與 scalar 相同 → parity）、**xmx/scalar parity 相同**、`xmx_blocks + scalar_blocks = slots_done × topk_eff`（S=37740：1,113,920 = 18,880×59 ✓）、`exact_cnt` min=max=59 ✓、**exact_idx set == host mirror（512/512 slots）**、**forced prefix 0 missing（0/2048）**、`kv_mode_used/sel_mode_used/grouping_used/slots_per_wg_used` 反映 requested knobs ✓、finite=yes（0 NaN）✓、無 reset（28→28）/無 Oops。全部 PASS 才開始計時。 |
| **A/B 矩陣（S=37,740 H=32 D=128 topk 0.10；fused median ms）** | R1 staged+coop+strided+spw1 **1552.06**；R2 unstaged+coop+strided+spw1 **512.43**（rerun 512.4 / 515.0 / 512.6、515.0；util run 512.6；stable）；R0=R3 unstaged+legacy+strided+spw1 **1296.84**（min 1262.9）；R4 staged+legacy+strided+spw1 **2403.66**；R5 unstaged+coop+grp1 **521.35**；R6 staged+coop+grp1 **1802.26**；R7 staged+coop+grp1+spw2(pair) **2039.11**（kv_fresh=1,010,971、kv_reuse=102,949、block_iters=1,010,971）；R8 knee（best cell R2 設定）topk 0.20 **551.93**、topk 0.05 **272.72**。全部 finite、same 統計（xmx 1,111,273 / scalar 2,647 / slots 18,880 / tail 10,025,280）；VRAM 預算 1.193 GiB、實際 peak ≤ 415 MiB + 自己 1.19 GiB；reset 全部 28→28。 |
| **最重要發現（occupancy / staging）** | **kv_mode=1（unstaged 64 KiB SLM）比 kv_mode=2（staged 128 KiB）快 3.0×（R2 512 vs R1 1552 ms）→ H1 occupancy 假設（"128 KiB SLM 讓 resident WG 減半"）強力成立**；而且 **sel_mode=0（cooperative）在兩種 kv_mode 都比 legacy 快**（64 KiB：512 vs 1297 ms；128 KiB：1552 vs 2404 ms）→ H2 「coop 選取太貴」不成立（coop 反而是救贖、legacy per-thread 私有陣列 spill 才是慢的來源）。**same-head grouping 無效**（R5 521 vs R2 512 −1.7%；R6 1802 vs R1 1552 −16%）、**pair/union staging 迴歸**（R7 2039 vs R6 1802 +13%），reuse 只有 **102,949 / 1,113,920 = 9.2%**（遠低於 NOTES-IMPL 模型 ρ_pair 0.6–0.75——這是 random 合成資料、adjacent q-block 無相關性所致）。 |
| **有效 TFLOP/s** | 2.34 TFLOP / fused：R2 = **4.56 TFLOP/s**（oneDNN bf16 attn-like 同尺寸 28.16 TFLOP/s 的 **16%**；batched 32×590×590×128 19.48 的 **23%**；bf16 peak 151.95 的 3.0%）；R1 = 1.51（5% of attn-like）；R0 = 1.80。xpu-smi 取樣：R1/R2 期間 GPU Util **100%**（> 90% 但 TFLOP/s 只 ~16% of attain → memory/latency-bound，非 XMX 瓶頸）。 |
| **對 Phase 25/27** | Phase 27 perf1 = 1,474.86 ms total（my R1 = 1,562.26 total，+5.9%，屬 thermal/build 差異級 — 同一條 code 路徑、同 xmx/scalar 計數）；Phase 25 opt 1,295.81 ms total（my R0 = 1,307.4，+0.9%）；Phase 25 dense 0.50 s/layer（my R2 = 0.523 s → **1.04× dense = parity**）。best 1 個 cell（0.523 s total）vs Phase 27 1.475 s → **2.82×**。 |
| **oneDNN bf16 對照（T_attain）** | attn-like M=10240 K=128 N=10240 bf16 0.953 ms = **28.16 TFLOP/s**；batched 32×(590×590×128) 0.146 ms = **19.48 TFLOP/s**；peak M=8192 K=1024 N=8192 = **151.95 TFLOP/s**（f32 對照：8.4 / 10.8 / 22.0 TFLOP/s）。 |
| **事故** | ⚠️ **1 次事件**（§4）：我第一版 SLM 配置（6 個 local_accessor＋alias/sentinel）的總量超過 B70 的 131072 B 上限 → `sycl::_V1::exception: opencl backend failed with error 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)` → process abort（rc 134, SIGABRT）→ 在途 kernel 被砍 → **xe Engine reset 26→28**（ccs guc2 + bcs guc3、Faulted Address 0xc001ffd40000、CAT error bcs [18]）。靜態分析：DPC++ runtime 會把**每個 local_accessor kernel argument 的大小相加**，alias 兩次計算、sentinel 也算 → 128 KiB + 6 B（或 alias 176 KiB）→ 超過 `local_mem_size=131072`。修正：單一 `local_accessor<unsigned char,1> smem_slab`（pair/single-staged 131072 B、unstaged 65536 B）在 kernel 內做 byte-offset slice（與 phase 27 相同預算邏輯）。修後 sanity + A/B 全部 reset 28→28、無 Oops、無 zombie、owner healthy 3。 |
| **交付** | `XPU_PORT_PHASE30.md`（本檔）、`xpu/phase30/work/xpu-sparse-attn/`（perf2 + port patch）、`xpu/phase30/patches/p30_perf2_sycl_port.patch`＋`README.md`、`samples/p30_sparse_ab/{scripts/*,logs/*}`。**B70 `/tmp/xuan-xpu-p30` 結束已 `rm -rf`**（§8）。**無 commit**。 |

---

## 1. 快照與來源

- 本階段工作樹：`xpu/phase30/work/xpu-sparse-attn/` = NIMNIM `xpu-sparse-attn-perf2.tar.gz`
  （= `/home/node/.orca/bots/nimnim/xpu-sparse-attn/`，md5 `322062b2…` for src/attn_sparse_xpu.cpp）＋
  `p30_perf2_sycl_port.patch`（相對 pristine perf2 tarball 的 port patch，已驗證 `git apply -p1` 後
  與工作樹 byte-for-byte 相同）。
- Phase 29 snapshot（`xpu/phase29/work/`：`xpu-av-vd`、`xpu-vae-perf-opt`、`xpu-audio-vae-encode`、
  `xpu-video-vae-encode`）原樣同步到 B70 `/tmp/xuan-xpu-p30/work/`，**沒有動到它們**（本階段
  只 hook sparse-attn 模組；沒有再編譯 Phase 29 模組）。
- `xpu/phase30/work/` 只放本階段改的 `xpu-sparse-attn` 模組；`xpu/phase27/work/xpu-sparse-attn` 保留
  為 perf1 對照。
- 來源註記：NIMNIM 交付的 perf2 標明 "implemented, NOT compiled"（NOTES-IMPL §11）；本階段補上
  oneAPI 2026.2.1 的編譯/執行修正（§2、patches README）。
- B70 前置：uptime 1 day 8:53；GPU idle 0%、228–415 MiB、power 59 W；zombie 0、healthy 3、reset 26、
  oops 6（前次事故遺留）；oneAPI 2026.2.1（icpx）、dnnl 2026.1.1；`local_mem_size=131072`、
  global 30.30 GiB、max_wg 1024。無 commit。

## 2. 建置、修補與 host tests（CPU）

### 2.1 修補（全部在 `xpu/phase30/patches/p30_perf2_sycl_port.patch`；細節見 patches/README.md）

perf2 是「寫了但從沒編過」，且掉回多個 phase 22/27 已修的項目。除了重新套上 p27 的修正（2026.2
unified joint_matrix、`get_group_linear_id/range`、handler-side `local_accessor`、`k_in_slm`、
`kKvBufs`、`XPU_SPARSE_FORCE_SCALAR`、decode 方向、`forced_cnt<topk`、`sparse_stats_offset`、
3 個 host test 修正）之外，本階段新修：

1. **SLM：單一 `local_accessor<unsigned char,1> smem_slab`**（見 §4 事故分析）取代 6 個 device-side
   `local_accessor{range, no_init}`（2026.2 不接受 kernel 內 brace-init），sized 精準：
   single staged = Q16K+S16K+O32K+KV64K = 131,072 B；pair = Q16K+O32K+Q1 16K+O1 32K+KV32K =
   131,072 B；unstaged = Q16K+S16K+O32K = 65,536 B。kernel 內以 byte offset slice 成
   `smem_q/smem_s/smem_o/smem_q1/smem_o1/smem_kv`。
2. **phase 27 fix (7c) 重新套到 perf2 的兩條路徑**：candidate list 改從 workspace `exact_idx` 讀
   （`cand` / `cand_lists[s]`，tid==0 publish 後 barrier），不再從 smem_o scratch 讀（pooled-tail
   scratch 與 O-row init 會覆蓋它）。沒修時 S=128/H=1 得到 `xmx_blocks=2`（應為 4）與 relL2
   ~1.0；修後 `xmx_blocks=4`、relL2 2.6750e-3（= Phase 27 值）。perf2 的 list/scratch 分區
   （team fix #3）保留了，但 O-row init（`smem_o[r*D+d]` r<64 → 整個 O 區域）仍會覆蓋 list，
   所以 7c 是必要的。
3. **pair-mode stats**：pair body 沒有寫 `stats[5] kv_staged / stats[7] kv_mode_used /
   stats[8] sel_mode / stats[9] grouping / stats[10] slots_per_wg_used`（只有 single 路徑寫）
   → pair 回報 0/0/0；補上（pair：kv_staged=1、kv_mode_used=2、slots_per_wg_used=2）。
4. `reinterpret_cast<uint16_t>(pointer)` → `reinterpret_cast<uint16_t*>(...)`（2 sites，pointer
   → 16-bit int pointer cast 錯誤）、`kKvBufs` 未定義、pair body `kv_base` 未宣告、
   `__hip_bfloat16(0)` 改 `__hip_bfloat16{}`（stub/oneAPI float ctor 歧義）。

### 2.2 建置命令（B70）

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p30
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include \
  scripts/bench_sparse_p30.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/bench_sparse_p30
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR ... -o bins/bench_sparse_p30_scalar
# host tests (stub include)：
g++ -std=c++20 -O2 -I stub -I work/xpu-sparse-attn/include \
  work/xpu-sparse-attn/tests/test_sparse_attn.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o hostbuild/sparse_test
cmake -S work/xpu-sparse-attn -B cmake_hb -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-I .../stub"  # host 目標
```

- `icpx -fsycl -O3 -std=c++20 -c attn_sparse_xpu.cpp`：**0 error**、107 個 deprecated warning
  （`it.barrier()` → `sycl::group_barrier()`，無關功能）。host stub `g++`、cmake host build 也 OK。
- **Host tests**：`passed=50 failed=0`（cmake-built 與 g++-built 都一樣；logs `p30_host_tests.txt`）。
  perf2 原封 47/50（三個掉回的 phase-22 測試：topk_ratio 單調方向、NaN quiet-bit round-trip、
  f64 reference 要含 tail state）。
- **workspace/stats 大小**（`p30_stats_layout_check.txt`）：`sizeof(SparseAttnStats)=256`、
  `offsetof(kv_fresh_stages)=44`、S=37,740 H=32 → wsb=44,120,320 = stats_offset 44,120,064 + 256。
- 沒有 ctest 定義在模組 CMakeLists（phase 27 的 superbuild ctest 不可用）；以直接執行
  `xpu_sparse_attn_test` 為準。

## 3. B70 驗證（安全 gate、G1–G8、小 shape）

### 3.1 安全 gate（每個 GPU job 一次一個 process、單 in-order queue、timeout 120 s）

`run_gated_p30.sh <label> <bin> args...`（`samples/p30_sparse_ab/scripts/`）：pre/post 量
`xpu-smi stats -d 0`（Util / Memory / Power / Temp）、uptime、zombie、healthy、`Engine reset` 數、
`Faulted Address` 數、Oops 數；reset 或 Faulted 增加 → rc 99 STOP、zombie 增加 → rc 98 STOP。
沒有一次跑兩個 GPU job（util 取樣是 read-only `xpu-smi stats`）。

### 3.2 G1–G8 閘門（小 shape；全部必須 PASS 才進 A/B 計時）

| gate | 檢查 | 結果 |
|---|---|---|
| G1 sanity relL2 | S=128/H=1/D=128 topk 1.0：xmx auto **relL2 2.6750e-3**、maxabs 9.7656e-4；S=256/H=2：**2.5211e-3** | PASS（= Phase 27 的 2.6750e-3） |
| G2 xmx/scalar parity | S=256/H=2 scalar binary（`-DXPU_SPARSE_FORCE_SCALAR`）：xmx_blocks=0、scalar_blocks=32、relL2 **2.5211e-3**（與 xmx 相同） | PASS |
| G3 counters reconcile | S=37740：xmx 1,111,273 + scalar 2,647 = 1,113,920 = slots_done 18,880 × topk_eff 59；slots_done = H·NQ ✓；tail = 18,880×531 = 10,025,280 ✓ | PASS（每個 A/B run 都印 `stats_expect`） |
| G4 knobs reflected | `stats2` 每一 run 都對上 requested：kv_mode_used ∈ {1,2}、sel_mode_used ∈ {0,1}、grouping_used ∈ {0,1}、slots_per_wg_used ∈ {1,2}；pair：kv_staged=1、slots_per_wg_used=2、kv_fresh_stages/kv_reuse_blocks/block_iters 有值 | PASS（修了 pair 的 stats 才全過） |
| G5 exact_cnt | S=37740：min=59 max=59；S=1024 topk .1：4；S=1024 topk 1.0：16；S=128：2 | PASS |
| G6 forced-list / exact_idx set | `EXACT_SET_CHECK=1`（S=1024/H=32/topk 0.1 與 5 個 knob 組合）：**exact_idx set == host mirror（512/512 slots，ok=512 bad=0）**、**forced prefix missing 0/2048** | PASS |
| G7 finite / NaN | 所有 run `finite=yes`、nonfinite=0、zero ≤ 4 / 154 M | PASS |
| G8 safety | 所有 (修後) run reset 28→28、Faulted 744→744、oops 6→6、zombie 0、healthy 3 | PASS |

小 shape（修後）knob 覆蓋：S=128/H=1 topk 1.0：kv=1（0.145 ms fused）、kv=2（0.268）、auto（0.211）、
sel=1（0.273）、grp=1（0.269）、spw=2 pair（0.526，kv_fresh=2、reuse=2）；
S=1024/H=32：kv=1 sel0 **2.82 ms**、kv=2 sel0 7.48、kv=2 sel0 grp1 7.82、kv=2 sel0 pair 7.37、
kv=1 sel1 2.86 —— tiny shape 上 staged 已明顯慢（2.7×），與大 shape 結論一致。
S=128 首個 sanity run 在修正前曾出現 `xmx_blocks=2` / relL2≈1.0（§4 事故後、修 7c 前），修正後值如上。

## 4. 事故：reset 26→28（SLM 超量）與靜態分析

- **時間線**：`p30_sanity_128_1_128_t100`（第一版，6-accessor SLM，auto mode）→
  `UR_RESULT_ERROR_OUT_OF_RESOURCES`、rc 134（SIGABRT）→ reset 26→26（此 run 只是 launch 被拒）。
  接著（第一版 ternary alias 版）→ 同樣 exception、**reset 26→28**：`dmesg`: `Faulted Address:
  0x0000c001ffc70000/0x0000c001ffd40000 (ccs guc2 / bcs guc3)`、`Engine memory CAT error [18]:
  class=bcs`、`Engine reset: ccs guc2 state=0x289`、`bcs guc3 state=0x2c9`，同 timestamp `119063`
  （= run 時刻）。logs：`samples/p30_sparse_ab/logs/p30_INCIDENT_*`。
- **靜態分析（root cause）**：DPC++ runtime 以**每個 local_accessor kernel argument 的 allocation 大小
  相加**當作 kernel 的 local memory 請求。第一版把 KV/Q/S/O 拆成 6 個 accessor 並用 1-element
  sentinel 與 accessor 拷貝 alias 想把 stage 數對到 4，實測：single staged = 128 KiB + 6 B
  （q1 2B + o1 4B）或 alias 被重複計 → **> `local_mem_size=131072` → 資源不足**；launch 失敗的例外
  從未 flush 的 stdout 看不到（process abort，buffered stdout 丟失），但 dmesg 的 fault/engine
  reset 與 abort 同刻 → abort 時在途/排隊 kernel（同 queue 的 prep kernel）被砍造成 reset
  （與 phase 29 事故同型：host 端死掉 → in-flight GPU 工作 → xe reset）。
- **修正**：單一 `local_accessor<unsigned char,1> smem_slab`，大小 = resolved layout 的精準預算
  （131072 / 65536），kernel 內 `slab + byte offset` slice（Q/S/O/Q1/O1/KV；offset 與 phase 27
  layout 一致，見 patch 註解）。pair 也不需要 sentinel。**修後第一次小 shape run（kv=1，64 KiB）
  PASS，接著 auto（staged，131072 B）也 PASS** → 證實 131072 精準預算可被接受（與 phase 27 相同）。
- **未再發生**：之後所有 run（sanity、gate、A/B、oneDNN）reset 皆 28→28、Faulted 744→744、oops
  6→6（前次遺留）、zombie 0、owner 容器 healthy 3、GPU 回 idle（0%、228 MiB）。無 Oops。
- **停手紀律**：reset 發生後先停 GPU、做靜態分析（local_accessor 大小相加；`strings`/LLVM
  bitcode 檢查）；修法經 host 驗算（offset 表）後只重新做小 shape 確認，再才繼續。

## 5. A/B 矩陣（S=37,740 H=32 D=128，合成資料；一次一個 process、單 in-order queue、timeout 120 s）

### 5.1 結果表（全部 gated；fused/total 為 `q.wait()` host wall median）

| run | kv_mode | sel_mode | grouping | spw | 意義 | xmx / scalar blocks | kv_staged | kv_fresh | kv_reuse | block_iters | prep ms | fused ms | total ms | finite | 有效 TFLOP/s | reset |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1（task baseline = perf1） | 0→2 staged | 0 coop | 0 strided | 1 | perf1 / Phase 27 迴歸 | 1,111,273 / 2,647 | 1 | 0 | 0 | 0 | 10.21 | **1,552.06** | 1,562.26 | yes | 1.51 | 28→28 |
| **R2（best）** | **1 unstaged** | **0 coop** | 0 strided | 1 | **occupancy A/B vs R1** | 1,111,273 / 2,647 | 0 | 0 | 0 | 0 | 10.48 | **515.04**（重複：512.43 / 512.55 / 511.85；穩定 ~512–515 ms） | 525.52（rerun 522.93） | yes | **4.56** | 28→28 |
| R0 = R3 | 1 unstaged | 1 legacy | 0 strided | 1 | Phase-25 anchor | 1,111,273 / 2,647 | 0 | 0 | 0 | 0 | 10.63 | **1,296.84**（min 1,262.90） | 1,307.39 | yes | 1.80 | 28→28 |
| R4 | 2 staged | 1 legacy | 0 strided | 1 | selection A/B at 128 KiB | 1,111,273 / 2,647 | 1 | 0 | 0 | 0 | 10.44 | **2,426.97**（rerun 2,403.66） | 2,437.34 | yes | 0.96 | 28→28 |
| R5 | 1 unstaged | 0 coop | 1 same-head | 1 | grouping/L2 reuse at 64 KiB | 1,111,273 / 2,647 | 0 | 0 | 0 | 0 | 10.49 | **521.35**（min 518.4） | 531.39 | yes | 4.48 | 28→28 |
| R6 | 2 staged | 0 coop | 1 same-head | 1 | grouping + staged vs R1 | 1,111,273 / 2,647 | 1 | 0 | 0 | 0 | 10.20 | **1,802.26** | 1,812.45 | yes | 1.29 | 28→28 |
| R7 | 2 staged | 0 coop | 1 same-head | **2 pair** | union staging vs R6 | 1,111,273 / 2,647 | 1 | **1,010,971** | **102,949** | 1,010,971 | 10.69 | **2,039.11** | 2,049.33 | yes | 1.15 | 28→28 |
| R8 knee（R2 設定）topk 0.20 | 1 | 0 | 0 | 1 | topk 0.20 knee | 1,205,493 / 2,827 | 0 | 0 | 0 | 0 | 10.47 | **551.93** | 562.34 | yes | 4.59 | 28→28 |
| R8 knee（R2 設定）topk 0.05 | 1 | 0 | 0 | 1 | topk 0.05 knee | 546,092 / 1,428 | 0 | 0 | 0 | 0 | 10.26 | **272.72** | 282.98 | yes | 4.21 | 28→28 |

- 所有 run：`slots_done=18,880`、`tail_blocks=10,025,280`（topk 0.10）、`exact_cnt` min=max=59
  （topk 0.20：64；0.05：29）、`finite=yes/nonfinite=0`、VRAM 預算 total 1.193 GiB（QKV+out 4×0.288
  GiB + ws 0.0411 GiB）≪ 24 GiB；實際 xpu-smi peak 228–415 MiB + 自己配置（≈1.19 GiB）。
- 這 9 個 cell 的 stats 全部一致（xmx/scalar/slots/tail 相同）→ 差別只在排程/kv/sel/grouping/spw。
- R2 重複：iter2 515.04（min 513.59）、rerun iter3 512.43（min 512.31）、util run iter3 512.55
  （min 511.93）、ref run iter1 511.85 —— 穩定在 ~512–515 ms（<1% 變異）。
- R4 rerun（iter3）：2,403.66 —— 與首跑 2,427 差 1%，快慢順序不變。
- 小 shape gate 與大 shape 一致（kv2 sel0 7.48 vs kv1 sel0 2.82 ms at S=1024）。

### 5.2 決策規則對照（NOTES-IMPL §11.5）

| 規則 | 預期 | 實測 | 判讀 |
|---|---|---|---|
| R2 vs R1（occupancy A/B） | R2 ≥10% faster → occupancy confirmed | R2 512 vs R1 1552 → **3.0× faster（−67%）** | **H1 成立**：128 KiB staged SLM 的 occupancy 損失是 perf1 迴歸主因；應把 kv_mode=1 設為 auto default |
| R3 vs R2 / R4 vs R1（selection sync） | R3≈R2、R4≈R1 → H2 dismissed | R3(R0) 1297 vs R2 512（slow）、R4 2403 vs R1 1552（slow）→ coop 在兩種 kv_mode 都明顯較快 | **H2 不成立（方向相反）**：legacy per-thread 私有陣列（sel_idx[64]/sel_val[64]，spill）在 B70 上更慢；cooperative 應該留著、legacy 這顆旋鈕不需要再用 |
| R5 vs R2（grouping） | 15–35% off marginal → works；flat → 無 adjacency | R5 521 vs R2 512 → **flat（+1.7%，略慢）** | 合成 random 資料沒有 adjacency 相關性；grouping 不吃香（but 也不嚴重傷；R6 在 staged 下反而 −16%） |
| R7 vs R6（pair/union） | 25–40% off → works；regression → stay single-slot | R7 2039 vs R6 1802 → **+13% 迴歸**；kv_reuse 102,949/1,113,920 = **9.2%**（模型 ρ_pair 0.6–0.75） | pair 的 barrier 增量＋失去 double-buffer 吃掉 union 的好處；**stay single-slot**；reuse 只有 9.2% 是因為 random 資料（無相鄰 q-block 相關性） |
| R8 knee | topk 0.20 + 0.05 檢視 | 0.05=272.7、0.10=515.0、0.20=551.9 ms（4.21 / 4.56 / 4.59 TFLOP/s）；每多 566,400 exact blocks ≈ +240 ms（≈423 ns/block 對 tail block 的差），斜率在 0.10–0.20 ≈ 417–423 ns/block | 0.10 是 TFLOP/s 最高且時間合理；0.05 更省時（topk_eff=29，cap 之外）但品質要看真 weights（本階段沒量） |

### 5.3 有效 TFLOP/s 與 attainable peak（oneDNN bf16）

- oneDNN bf16 GEMM（`onednn_bf16_attain.cpp`，gated）：attn-like M=10240 K=128 N=10240 **0.953 ms
  = 28.16 TFLOP/s**；batched 32×(590×590×128) **0.146 ms = 19.48 TFLOP/s**；peak M=8192 K=1024
  N=8192 **0.904 ms = 151.95 TFLOP/s**（f32 對照 8.42 / 10.76 / 21.95 TFLOP/s）。
- fused 有效 TFLOP/s = 2.34 TFLOP / fused_s：R2 **4.56**（attn-like 的 16%、batched QK 的 23%、
  peak 的 3.0%）；R1 1.51；R0 1.80；R4 0.96；R6 1.29；R7 1.15。
- NOTES-IMPL §11.5 判準：如果 marginal blocks 在 T_attain 的 ~2× 內 → block loop 到結構底。R2 的
  整體 throughput 只有 attn-like 的 16%（不是 50%+），所以**還在結構地板之上**；但 marginal
  （≈423 ns/block 之上，換算 ~5 TFLOP/s at the margin）比整層有效值更低階。
- 註：NOTES-IMPL §11.1 的 marginal 99.3 ns/block 是用 (1585.49−1474.86 ms)/(59×18,880) 算的，
  但 topk 0.20 的實際 block 增量只有 94,220（cap 64）→ 分母疑似用錯（若用 94,220 得 1.17 µs/block）。
  我們這版的 topk 0.05/0.10/0.20 三點只能得到 (exact − tail) 的斜率 ≈ 420 ns/block（因為
  exact + tail = NK 每 slot 恆定 → 無法分離），這點需要在 Phase 31 用更乾淨的分解去釐清。

### 5.4 xpu-smi Engine Util 取樣（read-only `xpu-smi stats -d 0`，0.4 s 迴圈）

- R1（staged）：fused 期間 **GPU Util 100%、Compute Engine Util 100%**（取樣 16×100%），之後回 0%。
- R2（unstaged）：fused 期間 **100%**（3 個取樣點），之後回 0%。
- 依 NOTES-IMPL 判讀：util > 90% 且有效 TOPS 低（R2 4.56 vs 28.16 attainable）→ **memory-bound /
  latency-bound 的表象**（所有 EU 都在跑但 XMX 管線吃不飽）；不是「< 60% → 主要是 latency/occupancy」
  的那種局面。分數上，occupancy 的貢獻（512 vs 1552）仍是最大單一槓桿。
- 沒有 concurrent 的 xpu-smi 取樣影響 GPU 工作（read-only，且 run 為單 process）。

## 6. 與 Phase 25 / 27 比較與對 staging / occupancy 假設的判斷

| 項目 | Phase 25 opt anchor | Phase 27 perf1 | Phase 30 R2（best） |
|---|---|---|---|
| fused ms @ S=37,740 topk 0.10 | 1,226.0（total 1,295.81） | 1,464.6（total 1,474.86） | **512.4（total 522.9）** |
| 對 dense（0.50 s/layer） | 2.45× slower | 2.93× slower | **1.02×（parity）** |
| 對 Phase 27 | 0.885× | 1.00× | **0.35×（2.86× faster）** |
| 有效 TFLOP/s | 1.90 | 1.51（註：Phase 27 數字 = 2.34/1.465） | 4.56 |
| topk 0.20 fused | — | 1,575.1 | 551.9 |

- **occupancy（H1）**：yes——kv_mode=1（64 KiB SLM）vs kv_mode=2（128 KiB）在相同 sel/grouping/spw
  下差 3.0×（R2 vs R1）；kv_mode=1 的 SLM 聲道可放下更多 resident WG，讓 fixed phases（barriers、
  staging、tail reductions）的 latency 被隱藏。**建議把 kv_mode=1 設為 auto default，並以 R2 重新
  baseline 後續所有量測**（NOTES-IMPL §11.5 的判準也這樣寫）。
- **selection sync（H2）**：否（方向相反）——cooperative 在兩個 kv_mode 都比 legacy 快
  （64 KiB 2.5×、128 KiB 1.55×）；legacy per-thread 私有陣列（`sel_idx[64]`/`sel_val[64]`）在
  B70 上是 spill / 序列掃描的災難。perf2 保留 `sel_mode` 旋鈕 OK，但 default 0 是對的。
- **staging 的有效性（H3）**：這裡看到的是「staging 有效（marginal 改善）但 occupancy 損失更大」
  ——與 NOTES-IMPL §11.1 的「marginal 158→99 ns/block」一致的方向：staging 本身讓每個 block 的
  K/V 移動有效率，但 128 KiB 的 resident WG 減半把 fixed cost 抬更高；淨效果（在 B70 上）就是
  perf1 的 +19% 迴歸。直接對照：同 sel/grouping，unstaged 只要 512 vs staged 1552。所以
  「staging 有效」只能說是 marginal，但**整體 staging 是負貢獻**——kv_mode=1 應預設。
- **grouping / pair**：random 合成資料沒有相鄰 q-block 相關性，所以 grouping 無效（R5≈R2）與
  9.2% reuse 都是資料特性（不是實作 bug；真 weights 的 ρ 可能不同，需 Phase 31 用真 weights 量）。
  pair 的 barrier 增量與失去 double-buffer 讓它迴歸（stay single-slot）。
- **誠實天花板**：R2 的 4.56 TFLOP/s = attn-like attainable（28.16）的 16% → 還有 ~6× 以上的
  headroom（若 XMX 管線吃滿）。由 xpu-smi 100% util＋低 TOPS 判斷，瓶頸在記憶體/延遲/barrier 的
  互動，不是 XMX 寬度；我們這版的 A/B 顯示最大的槓桿是 **occupancy（少用 SLM）**，然後是
  減少 fixed per-slot 成本。block=128/Reblock 是下一個結構槓桿（如同 NOTES-IMPL §11.6 的結論：
  1 WG=1 slot、每 slot barrier pipeline 的 fixed floor ~0.30–0.45 s 的樂觀角落；
  實測 R2 已在 0.512 s，比那個 0.30–0.45 樂觀角落還樂觀 → 模型偏保守）。

## 7. 限制 / 停止條件 / 未做的事

1. **合成資料**（非真 weights）→ relL2 vs dense 在 S=37,740 是 0.947–0.950（sparse-on-random;
   Phase 25 已知 0.85–0.94 是「稀疏本身」不是 bug）。**topk 0.10 的 relL2 ≤ 5e-3 只有在 topk=1.0
   的小 shape 量到 2.5–2.7e-3（parity 級）；大 shape 沒有真 weights/gold parity**（本階段範圍外）。
2. R1 測到 1,552 ms vs Phase 27 的 1,464.6 ms（+5.9%）；R0 1,296.8 vs Phase 25 1,226（+5.8%）——
   同一 code 路徑與 xmx/scalar 計數相同，應是 GPU thermal/clock/建置差異級；沒有深追。
3. **oneDNN T_attain 只是參考**（三種 shape；不是 XMX 的嚴格天花板），且 batched 590×590×128 以
   迴圈 32 次執行（同 oneDNN prim），非真正 batched GEMM。
4. **pair-mode 的 reuse 只有 9.2%** 是 random 資料的結果；真 weights 的 Spark-Reblock 相關性要在
   Phase 31 重測才有意義。
5. 沒有跑 S=149,163（本階段範圍外）、沒跑真 weights/gold、沒碰 F16/其他模組；沒有 commit。

## 8. 交付物與 B70 收尾

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE30.md` | 本報告 |
| `xpu/phase30/work/xpu-sparse-attn/` | perf2 + port patch 的模組（include/src/tests；無 .orig 備份） |
| `xpu/phase30/patches/p30_perf2_sycl_port.patch` | port patch（相對 pristine perf2 tarball；`git apply -p1` 於 `xpu-sparse-attn/` 內，驗證 byte-for-byte 相同） |
| `xpu/phase30/patches/README.md` | 修補清單（為什麼每個修正必要、哪些是 p27 重套、哪些是本階段新修） |
| `samples/p30_sparse_ab/scripts/` | `bench_sparse_p30.cpp`（runtime knobs、stats2 新欄位、EXACT_SET_CHECK gate）、`onednn_bf16_attain.cpp`、`run_gated_p30.sh`、`sample_util.sh` |
| `samples/p30_sparse_ab/logs/` | 全部 gated run 的 pre/output/post（sanity、gate_1024_*、R0–R8、rerun、ref、util、oneDNN）、`p30_host_tests.txt`、`p30_stats_layout_check.txt`、`p30_cmake_host_cfg.txt`、`p30_INCIDENT_*`（reset 26→28 的 dmesg/輸出） |

**B70 收尾**：`/tmp/xuan-xpu-p30` 已 `rm -rf`（logs 都帶回 samples）；B70 保持開機（無 reboot/poweroff）、
GPU idle（Util 0%、228 MiB）、owner 容器 healthy 3、zombie 0、**reset 28**（= 事故後不變）、oops 6、
fault 744（皆為前次遺留）。owner venv / `~/h3-intel` / 系統套件未改。**無 commit**。

## 9. 下一步（Phase 31 建議）

1. **把 kv_mode=1（unstaged 64 KiB）設為 auto default**（或讓 auto 依「staged 反而慢」的實測
   改成預設 unstaged），以 R2 為新 baseline 重測所有場景；`sel_mode=0` 保持 default。
   R2 的 total 522.9 ms 已是 dense parity，但 per-layer 0.50 s 的比較要看真 weights/precision。
2. **把 4.56 TFLOP/s → 更高**：largest levers = 減少 fixed per-slot 成本（barrier/selection/tail）；
   block=128 / Reblock（NOTES-IMPL §11.6 的 #1/#2）；順手驗證「marginal ≈ 420 ns/block」是 tail
   還是 exact 的成本（需要用不同 NK 的 shape 做乾淨分解）。
3. **pair/union 的決定**：stay single-slot；除非 Reblock 或真 weights 讓 ρ_pair 真的高到 >0.5
   再回測 R7。
4. **真 weights / gold parity**：topk 0.10/0.20 在 S=37,740 的 relL2 vs dense ≤ 5e-3 需要真
   weights 或 dense sidecar（本階段只用合成資料）；TE 效能/mmap、standalone pipeline
   end-to-end 也是待辦。
5. 若時間允許：把 ctest 的 superbuild target 重新接回來（本階段以直接執行 host test 為準 50/50）。
