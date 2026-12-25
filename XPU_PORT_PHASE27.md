# XPU 第二十七階段：xpu-sparse-attn NIMNIM perf1 整合編譯與 B70 效能驗證（item 102）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE26.md`、`XPU_PORT_PHASE25.md`（sparse-attn 大 shape bench：opt prep 69.8 ms + fused 1.226 s = total 1.296 s/layer，VRAM 1.193 GiB，reset 23，無 reset）。

**本階段結果一句話**：把 NIMNIM 的 `xpu-sparse-attn` perf1（cooperative SLM histogram top-k、K/V SLM double-buffer + prefetch、兩 kernel prep、`SparseAttnStats` counters、`sparse_read_stats()`、workspace +256 B）整合進 Phase 26 snapshot 並在 B70 用 oneAPI 2026.2.1 `icpx -fsycl` 成功編譯（host tests **44/44 PASS**；superbuild `xpu_sparse_attn_host`/`_test`/`_sycl` 都 BUILT；`ctest -R xpu_sparse_attn` 1/1 Passed）；但 **perf1 原始碼有 5 個會在 B70 上「全零輸出／hang → xe Engine reset」的 bug**，本階段修好後（`p27_sparse_perf1_fixes.patch`）S=128 → 256 → 1,024 → 4,838 → **37,740 全部 PASS**（finite、stats 對帳精確、xmx joint_matrix 路徑確實執行、kv_staged=1、無 reset 24→24、無 Oops、0 zombie）。**效能不如預期**：S=37,740 topk 0.10 **total 1.4749 s/layer**（prep **10.3 ms** 比 Phase 25 opt 69.8 ms 快 6.8×，但 fused **1.4646 s** 比 Phase 25 opt 1.2260 s **慢 19%**），topk 0.20 total 1.5855 s（Phase 25 opt 1.4717 s）→ **未達 ≤0.50 s 也遠未達 ≤250 ms**，比 Phase 25 opt 的 1.296 s 還慢 14%。另發生一次 **new xe Engine reset（23→24）**：在修好前的 `dbg_prep_dump` 小 shape 跑出 ccs Timedout job + Faulted Address 0x0 → 依停止規則停手；靜態分析找到 root cause（k_in_slm 未傳 → SLM 指標當 global multi_ptr），修好後重跑乾淨。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源/快照** | `xpu/phase26/snapshot/` 複製成 `xpu/phase27/snapshot/`（80 files, 4.6 MB）；`xpu-sparse-attn` 六檔用 NIMNIM perf1（`/home/node/.orca/bots/nimnim/xpu-sparse-attn/`，含 NOTES-IMPL §10）覆蓋；patch 存 `xpu/phase27/patches/`（`p27_perf1_import.patch`、`p27_sparse_perf1_fixes.patch`、`p27_superbuild_stub_sycl_depends_on.patch`、README）；工作副本 `xpu/phase27/work/xpu-sparse-attn/`（byte-exact = snapshot）。B70 `/tmp/xuan-xpu-p27` 結束**已清掉**。**不動 bot-2、不 commit**。 |
| **工具鏈** | B70：oneAPI 2026.2.1 `icpx -fsycl -O3 -std=c++20`（DPC++ 20260201）、dnnl 2026.1.1（superbuild shim `scripts/phase19_setup_shim.sh` + `cmake --preset b70`）。 |
| **編譯 / host tests** | `test_sparse_host`：**passed=44 failed=0**（perf1 原始碼 41/44，修 3 個 Phase 22 測試回歸後 44/44）。superbuild：`xpu_sparse_attn_host`、`xpu_sparse_attn_test`、`xpu_sparse_attn_sycl`（`libxpu_sparse_attn_sycl.a` 119,176 B）**BUILT**；`ctest -R xpu_sparse_attn` **1/1 Passed**。`xpu_sparse_attn_test` 確認 workspace +256 B stats（`sparse_workspace_bytes` 尾巴 256 B，`S=37,740 wsb=42 MB`）。`ctest` 全 16 項只有 sparse 這 1 項有 build，其餘 15 項 Not Run（本階段只建 sparse targets，非 regression）。 |
| **整合修好的 compile/link 事項（p27 patch）** | (1) `__hip_bfloat16` 重複定義（header 設 guard macro）；(2) `kKvBufs` 未定義（補 `= 2`）；(3) `local_accessor{range, no_init}` 在 kernel body（改 handler-side 參數：fused kernel 4 個、proxy kernel `smem_qm` 1 個）；(4) joint_matrix shims 改用 oneAPI 2026.2 **unified** API（`joint_matrix_fill/load/store/mad`、multi_ptr address space、layout 當 template 參數、`get_group_linear_id/range`）；(5) `__hip_bfloat16(0)` → `__hip_bfloat16{}`（int 轉型 ambiguous）；(6) 恢復 `XPU_SPARSE_FORCE_SCALAR` hook（perf1 遺失 → scalar 測試會偷跑 XMX）；(7) 恢復 Phase 22 host-test 修訂（decode 反向、forced fill guard、topk_ratio 單調方向、bf16 NaN quiet bit、f64 reference 含 tail）。 |
| **修好的 perf1 邏輯 bug（p27 patch，影響 GPU 正確性）** | ① `xmx_qk_bf16_impl` / `xmx_pv_bf16_impl` 呼叫未傳 `k_in_slm=kv_staged` → `kv_staged=1`（B70 SLM=131072）時把 **SLM 指標當 global multi_ptr** 載入 → xe Faulted Address 0x0 / ccs timeout / Engine reset（**事故 root cause**）。② `coop_select_blocks` 的 forced 清單（sink+diagonal）只寫進 `forced[]`、**從沒複製到 `list_out`**；`R=topk-forced_cnt==0`（小 NK）時整個 list 未寫 → `sel_list` 讀到垃圾 → klen≤0 → 全部 block 跳過 → 輸出全零、`xmx_blocks=0`。③ `sel_list` 借 `smem_o` 當 scratch，但 tail 階段用同一個 `smem_o` 當 reduction scratch（`smem_o[tid]=my_max` 等）→ 把 candidate list 蓋掉（小 shape 變成 {0,0}，兩個 iteration 都跑 block 0 → 輸出恰等於 block0-only、xmx_blocks=2）。修：candidate list 改放 workspace 的 `exact_idx` slice（global、tid0 寫後加 barrier，之後只讀）。 |
| **SPIR-V audit** | 修好後把 device BC 轉 SPIR-V（`llvm-spirv --spirv-ext=+SPV_KHR_cooperative_matrix`）：`Capability CooperativeMatrixKHR` + `SPV_KHR_cooperative_matrix`；fused kernel 有 5 個 **Workgroup (storage class 4)** `CooperativeMatrixLoadKHR`（SLM：Q/P/4 個 staged K/V 讀取點）與 2 個 **CrossWorkgroup (storage class 5)**（unstaged K/V 的 global 讀取），2 個 `CooperativeMatrixMulAddKHR`、2 個 `StoreKHR` → `k_in_slm` 分支的位址空間正確（`samples/p27_sparse_perf/logs/p27_spv_audit.txt`）。 |
| **GPU 事件** | ⚠️ **一次 new xe Engine reset（23→24）**：`dbg_prep_dump`（S=128/H=1/D=128，修好 `k_in_slm` 之前的 binary）在 23:10Z 啟動後沒輸出，8.5 分鐘後 dmesg：`Timedout job … in dbg_prep_dump`、`Faulted Address 0x0000000000000000`、`Engine memory CAT error [18]: class=ccs`、`exec queue reset detected` ×4、`Engine reset: engine_class=ccs … state=0x289`（t≈110178 s）。依停止規則立刻停所有 GPU 工作，改了流程再繼續（先靜態/SPIR-V audit、重編譯、再單一 gated small shape sanity）。註：先前 3 個 sanity（xmx/scalar S=128、xmx S=256 之前）沒有 reset 但也得到全零輸出（同 bug 家族）。 |
| **修好後 GPU 矩陣（全部 gated，一 shape/process，in-order queue，合成資料）** | S=128/H=1/D=128/topk 1.0 xmx：relL2 **2.6750e-3**、finite、xmx_blocks=4、slots_done=2、kv_staged=1、prep_mode=1、0 非finite；S=256/H=2/D=128/topk 1.0 xmx：relL2 **2.4471e-3**、xmx_blocks=32（scalar_blocks=0）；同 shape scalar：scalar_blocks=32、同一 relL2 **2.4471e-3**（xmx/scalar parity 相同）；S=1,024/H=32/topk0.10：prep 0.190 + fused 6.618 = **6.808 ms**；S=4,838/H=32/topk0.10：prep 0.727 + fused 25.706 = **26.434 ms**；**S=37,740/H=32/topk0.10：prep 10.299 + fused 1,464.563 = 1,474.862 ms**（rerun 1,475.084 ms）；topk0.20：prep 10.386 + fused 1,575.147 = **1,585.487 ms**。全 finite、無新 reset（24→24）、無 Oops、0 zombie、owner healthy 3。 |
| **相對 Phase 25 基線** | Phase 25 opt（本階段前一版）S=37,740 t0.10：prep 69.78 + fused 1,226.03 = **1,295.81 ms**。**perf1 在本階段是慢 1.14×（1,474.86 vs 1,295.81）**；prep 10.30 vs 69.78 ms（快 6.8×，1 個 k-means kernel + 1 個 proxy kernel 取代兩個 kernel 的冗餘）；fused 1,464.56 vs 1,226.03（慢 19%）。相對 dense 0.50 s/layer baseline 仍 **2.95× 慢**（目標 ≤0.50 s 未達、≤250 ms 更遠）。相對於 Phase 25 的裸版（Phase 24 原版，4,900 ms）快 3.3×。 |
| **VRAM** | S=37,740/H=32：`budget NQ=590 NK=590 topk_eff=59 qkv_each=0.288 GiB (x4=QKV+out) ws=0.0411 GiB total=1.193 GiB (3.9% of 30.30 GiB)`；xpu-smi 觀察 GPU Memory Used max **415 MiB**；遠 < 24 GiB。 |
| **stats 對帳** | 37,740 t0.10：`xmx_blocks=1,111,337 scalar_blocks=2,583 slots_done=18,880 tail_blocks=10,025,280 kv_staged=1 prep_mode=1`；`xmx+scalar=1,113,920 = slots_done×topk_eff=18,880×59`；`exact_cnt n=18,880 sum=1,113,920 min=59 max=59`。t0.20：`1,205,557+2,763=1,208,320=18,880×64`、`tail=9,930,880=18,880×526`。S=4,838 t0.10：`16,985+39=17,024=2,432×7`（39 個 ragged edge block 走 scalar）、`tail=167,808`。S=1,024：`2,048=512×4`、`tail=6,144`。 |
| **事故/停止** | 1 次 new xe Engine reset（見上，reset 23→24）；無 Oops（6→6）、無 segfault（本階段）、無 zombie（0→0）、owner healthy 3、GPU 回 idle 0%/228 MiB。B70 一直開機（uptime 1 day 6:58、無 reboot）。 |
| **B70 狀態** | 結束時（15:38Z）：開機 uptime 1 day 6:58、GPU idle 0%、GPU Mem 415→228 MiB、reset **24**（無新）、oops 6（無新）、0 zombie、owner healthy 3、`xpu-smi discovery` Device State normal。`/tmp/xuan-xpu-p27` **已 `rm -rf`**。 |
| **交付** | `XPU_PORT_PHASE27.md`（本檔）、`xpu/phase27/{snapshot,work,patches/{p27_perf1_import.patch,p27_sparse_perf1_fixes.patch,p27_superbuild_stub_sycl_depends_on.patch,README.md}}`、`samples/p27_sparse_perf/{README.md,scripts/{bench_sparse_p27.cpp,dbg_prep_dump.cpp,run_gated_p27.sh},logs/*}`。**無 commit**。 |

---

## 1. 來源、快照、安全前置

1. **快照**：`xpu/phase26/snapshot/` → `xpu/phase27/snapshot/`（80 files，4.6 MB）；
   `xpu-sparse-attn` 的 `include/attn_sparse_xpu.hpp`、`src/attn_sparse_xpu.cpp`、
   `tests/test_sparse_attn.cpp`、`DESIGN.md`、`BENCHMARK.md`、`NOTES-IMPL.md` 用
   `/home/node/.orca/bots/nimnim/xpu-sparse-attn/`（同 tarball
   `xpu-sparse-attn-perf1.tar.gz`）的 perf1 版本覆蓋（`p27_perf1_import.patch`）。
   之後的 p27 修正（`p27_sparse_perf1_fixes.patch`，見 §2.2）也套進
   `xpu/phase27/work/xpu-sparse-attn/`（= `xpu/phase27/snapshot/xpu-sparse-attn/`，
   md5 `2ca488d2…` src / `0c368e6b…` hpp / `0e314613…` tests）。
   xpu-superbuild 的 host-stub 補 `depends_on`（`p27_superbuild_stub_sycl_depends_on.patch`）。
2. **B70 安全前置（15:05Z，第一次 GPU 之前）**：uptime 1 day 6:27（無 reboot）、GPU Util 0%、
   GPU Mem 415 MiB、Power 59 W、Core Temp 44 °C、zombie 0、owner healthy 3、
   reset **23**、oops **6**、`xpu-smi discovery` normal、local_mem_size **131072**。
3. **規則**：一個 GPU job 一個 process；單一 in-order queue；device USM + `malloc_host`
   pinned staging；每個 run 由 `run_gated_p27.sh` 包住（pre/post xpu-smi、dmesg
   Engine-reset 計數、zombie、healthy-container；reset 增加 → rc 99 STOP、zombie 增加
   → rc 98；不重試）。**先用 CPU 預估 VRAM 再分配**（driver 印 budget，>80% global
   mem 就 REFUSE）。任何 crash/segfault/engine reset/Oops 立即停手。
   本階段每個 GPU run 另外包 `timeout 60`（sanity）或 `timeout 280`（大 shape）。
   無真 weights / gold / owner gold。

---

## 2. 建置（B70）

### 2.1 直接編譯 + host tests

```bash
source /opt/intel/oneapi/setvars.sh          # oneAPI 2026.2.1 / icpx 2026.2.1
cd /tmp/xuan-xpu-p27
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include \
     -I snapshot/xpu-superbuild/common \
     work/xpu-sparse-attn/tests/test_sparse_attn.cpp \
     work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/test_sparse_host
./bins/test_sparse_host                        # === Results: passed=44 failed=0 ===
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include \
     bench_sparse_p27.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/bench_sparse_xmx
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I work/xpu-sparse-attn/include \
     bench_sparse_p27.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/bench_sparse_scalar
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include \
     dbg_prep_dump.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/dbg_prep_dump
```

- `test_sparse_host`（44/44 PASS，`samples/p27_sparse_perf/logs/p27_host_tests.txt`）。
  與 perf1 原始碼的差別：perf1 是 41/44（3 個 Phase 22 的 test 修訂被 perf1 測試版拿掉：
  NaN quiet-bit round-trip、`topk_ratio_for_relL2` 單調方向、f64 reference 缺 tail）。
  **注意**：`test_coop_select_mirror` 印的 "PASS" 只驗證 mirror 的**集合**（mirror 自帶
  forced 複製），沒驗證 device 版 `list_out` 是否真的含 forced 項 → 這正是 perf1 的
  bug ② 沒被 host test 抓到、只有 GPU 才爆發的原因。
- **superbuild**：`snapshot/xpu-superbuild` 跑 `scripts/phase19_setup_shim.sh`
  （oneDNN 2026.1 shim）→ `cmake --preset b70` → `make xpu_sparse_attn_host
  xpu_sparse_attn_test xpu_sparse_attn_sycl`：
  `[100%] Built target xpu_sparse_attn_host`、`…_test`、`…_sycl`（`libxpu_sparse_attn_sycl.a`
  119,176 B, `libxpu_sparse_attn_host.a` 39,320 B）；`ctest --test-dir build/b70 -R
  xpu_sparse_attn` → **1/1 Test Passed**；`ctest -N` 共 16 個 test（本階段只 build
  sparse，其他 15 個 Not Run = 未 build，非 regression；`samples/p27_sparse_perf/logs/
  p27_superbuild_sparse.txt`、`p27_ctest_list.txt`、`p27_ctest_all.txt`）。
- **workspace +256 B stats 配置**：`sparse_workspace_bytes` 仍 256-byte 對齊，
  最後 256 B 是 `SparseAttnStats`（magic `0x31534158`「XSA1」）；`sparse_read_stats(q,
  ws, wsb, &st)` 讀回（USM/Host 可讀 workspace）。`test_sparse_host` 的
  "workspace bytes matches manual layout (S=37,740)" 仍 PASS（expected 含 +256）；
  S=37,740 wsb=42 MB（42.1 MiB）、S=149,163 wsb=413 MB。另於 header 加 host helper
  `sparse_stats_offset()`（= wsb−256）方便 host 讀。
- **修好的 compile/link 事項**（全部在 `p27_sparse_perf1_fixes.patch`，逐項見
  `xpu/phase27/patches/README.md`）：header `__hip_bfloat16` guard macro、`kKvBufs`
  常數、handler-side `local_accessor`、2026.2 unified joint_matrix shims、`__hip_bfloat16{}`
  預設值、`XPU_SPARSE_FORCE_SCALAR` hook、Phase 22 test 修訂、以及下文 §2.2 的
  3 個 GPU 邏輯 bug 修復。

### 2.2 perf1 的 GPU 邏輯 bug（本階段最重要的發現）

| # | 位置 | 症狀（B70 觀測） | root cause | 修法 |
|---|---|---|---|---|
| ① | `attn_sparse_fused_xmx_kernel` 呼叫 `xmx_qk_bf16_impl(... nullptr)` / `xmx_pv_bf16_impl(... nullptr)` | `kv_staged=1`（B70 SLM=131072）時 **xe ccs Timedout + Faulted Address 0x0 + CAT error + Engine reset**（23→24）；修前小 shape 全零輸出 / stats 矛盾 | perf1 新增的 `k_in_slm` 參數是 default `false`，呼叫端**沒有傳**；staged 時 K/V tile 在 **SLM**（`kv_cur`），shim 卻走 `jm_load_b_global` → 用 `address_space_cast<global_space>` 載 SLM 指標 → 位址 0x0 fault | 兩個 call site 傳 `/*k_in_slm=*/kv_staged`（QK B-tile、PV B-tile）。SPIR-V audit 確認 Workgroup 4 vs CrossWorkgroup 5 分支正確 |
| ② | `coop_select_blocks`：forced（sink+diagonal）只寫 `forced[]`，**從不寫 `list_out`**；Phase 4 只寫 `list_out[forced_cnt + at]` | 小 NK、`topk_min`/sink/diagonal 使 `forced_cnt == topk`（R=0）→ 完全沒寫 list；`sel_list[0..cand_cnt)` 讀到 `smem_o` scratch 垃圾 → klen≤0 → **xmx_blocks=0、輸出全零**（sanity2 1 次）；大 NK 時 forced 項亦錯 | perf1 重寫 cooperative selection 時漏了「forced 清單複製進 caller list」這一步（`test_coop_select_mirror` 自帶強制複製，host test 沒抓到） | `if (tid == 0) { … *cnt = fcnt; for i<fcnt list_out[i] = forced[i]; }`（p27 patch；host 測試仍 44/44） |
| ③ | `sel_list` 與 `smem_o` 共位（`sel_scratch = (uint32_t*)&smem_o[0]`），而 **pooled-tail 階段也用 `smem_o` 當 reduction scratch**（`smem_o[tid] = my_max`、max/sum tree、`tail_vec` 發佈） | 小 shape：`sel_list[0..2)` 被蓋成 {0,0} → 兩個 block 都跑 kb=0 → 輸出恰等於 **block0-only** attention（rms 7.64e-2 vs dense 5.45e-2；xmx_blocks=2 不是 4） | perf1 docstring 說「Scratch is borrowed from the O region **before O init**」，但 tail 階段在 O init 之前就用了同一個 O region → list 在 exact-block 迴圈讀之前已被覆寫 | candidate list 改放 workspace 的 **`exact_idx` slice**（device global，tid 0 寫、加 `it.barrier()` 後只讀；`cand` 取代 `sel_list` 的所有讀點：tail 的 `is_selected`、staged 起始 `cand[0]`、block loop `cand[bi]`、prefetch `cand[bi+1]`）。SLM scratch 只用於 cooperative selection 本身 |
| ④ | `sparse_xmx_available` 沒檢查 `XPU_SPARSE_FORCE_SCALAR`（phase 24/25 hook） | scalar 測試 binary 偷偷跑 XMX（`xmx_blocks>0`、`scalar_blocks=0`） | perf1 重寫 `sparse_xmx_available` 時弄丟 hook | `launch_attn_sparse_xpu` 中 `#ifdef XPU_SPARSE_FORCE_SCALAR use_xmx = false; #endif` |
| ⑤ | header 的 `ordered_fp16_decode` 反向、`select_topk_blocks` forced fill-loop guard、測試（NaN quiet bit、topk ratio 單調方向、f64 ref 缺 tail） | host tests 41/44 FAIL（perf1 原始碼）；`decode(encode(0))=NaN`、forced 被覆寫 | perf1 的 header/tests 回退了 Phase 22 的修訂 | 恢復 Phase 22 修訂（p27 patch）；44/44 PASS |

> ④⑤ 是 host-side 可見的；①②③ 只有 GPU 上才會爆（①直接 reset；②③ 全零/錯值）。
> 這說明 NIMNIM 的「implemented, NOT compiled（無 DPC++/B70）」註記確實代表 device 碼
> 從未被任何 compiler/GPU 驗證過。

---

## 3. SPIR-V audit（修好後、CPU only）

- `icpx -fsycl -O3 … -c work/…/attn_sparse_xpu.cpp -save-temps` → device BC
  `attn_sparse_xpu-sycl-spir64-unknown-unknown.bc` → `llvm-spirv --spirv-ext=
  +SPV_KHR_cooperative_matrix` → `dev.spv`（SPIR-V 1.4，Capability
  `CooperativeMatrixKHR`，Extension `SPV_KHR_cooperative_matrix`）→ `--to-text`。
- fused kernel 的 `CooperativeMatrixLoadKHR`：5 個 Workgroup pointer（storage class 4，
  型別 1472）分支（SLM：Q、P、staged K、staged V、acc）與 2 個 CrossWorkgroup pointer
  （storage class 5，型別 81）分支（unstaged 的 global K/V）；`CooperativeMatrixMulAddKHR`
  2 個（QK、PV）、`CooperativeMatrixStoreKHR` 2 個（scores、O）。`GenericCastToPtrExplicit`
  把 generic 指標轉到對的 storage class，證實 `k_in_slm` 分支的位址空間一致。
- 摘要存 `samples/p27_sparse_perf/logs/p27_spv_audit.txt`。這與 coordinator 的
  「先在 CPU 上做最終 static/SPIR-V audit」一致。

---

## 4. GPU 驗證矩陣（全部 gated；一 shape/process；in-order queue；合成資料）

### 4.1 修好後（p27_sparse_perf1_fixes.patch 全部套用）

| # | mode | S | H | D | topk | topk_eff | prep ms | fused ms | total ms | finite | relL2 vs dense ref | xmx blocks | scalar blocks | slots | tail | kv_staged | prep_mode | rms | reset |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | xmx | 128 | 1 | 128 | 1.0 | 2 | 0.100 | 0.254 | **0.354** | yes | **2.6750e-3**（rows=16, n=2048） | 4 | 0 | 2 | 0 | 1 | 1 | 5.4455e-2 | 24→24 |
| G2 | xmx | 256 | 2 | 128 | 1.0 | 4 | 0.094 | 0.432 | **0.526** | yes | **2.4471e-3**（rows=8, n=2048） | 32 | 0 | 8 | 0 | 1 | 1 | 3.8833e-2 | 24→24 |
| G3 | scalar | 256 | 2 | 128 | 1.0 | 4 | 0.110 | 4.101 | 4.211 | yes | **2.4471e-3** | 0 | 32 | 8 | 0 | 1 | 1 | 3.8833e-2 | 24→24 |
| G4 | xmx | 1,024 | 32 | 128 | 0.10 | 4 | 0.190 | 6.618 | **6.808** | yes | — | 2,048 | 0 | 512 | 6,144 | 1 | 1 | 1.0004e-2 | 24→24 |
| G5 | xmx | 4,838 | 32 | 128 | 0.10 | 7 | 0.727 | 25.706 | **26.434** | yes | — | 16,985 | 39 | 2,432 | 167,808 | 1 | 1 | 3.0282e-3 | 24→24 |
| G6 | xmx | 37,740 | 32 | 128 | 0.10 | 59 | 10.299 | 1,464.563 | **1,474.862** | yes | — | 1,111,337 | 2,583 | 18,880 | 10,025,280 | 1 | 1 | 1.2060e-3 | 24→24 |
| G7 | xmx | 37,740 | 32 | 128 | 0.10（rerun） | 59 | 10.274 | 1,464.830 | **1,475.084** | yes | — | 1,111,337 | 2,583 | 18,880 | 10,025,280 | 1 | 1 | 1.2060e-3 | 24→24 |
| G8 | xmx | 37,740 | 32 | 128 | 0.20 | 64 | 10.386 | 1,575.147 | **1,585.487** | yes | — | 1,205,557 | 2,763 | 18,880 | 9,930,880 | 1 | 1 | 1.2414e-3 | 24→24 |

- G1/G2 的 relL2 是 vs dense bf16 window reference（bench driver `REF_ROWS=16/8`）：
  2.675e-3 / 2.447e-3，與 Phase 24/25 sanity 的 2.2403e-3 / 2.2675e-3 同級（小差異
  來自不同 driver 的 reference window 與 bf16 P 量化順序）→ parity 級。
- **xmx/scalar parity**：G2 vs G3 同一組輸入 relL2 相同（2.4471e-3）、xmx_blocks 32 vs
  scalar_blocks 32 → 結構性一致（scaler 只在 FORCE_SCALAR binary 觸發）。
- **stats 對帳**（每 run 印 `stats_expect`）：xmx+scalar 都等於 `slots_done×topk_eff`
  （G4 2048=512×4；G5 17,024=2,432×7；G6 1,113,920=18,880×59；G8 1,208,320=18,880×64）。
  `exact_cnt` min=max=topk_eff（非零全滿）。`kv_staged=1`、`prep_mode=1`（B70
  local_mem_size=131072 ≥ 131072 → staged 128 KiB 路徑；64 KiB unstaged fallback 只在
  <131072 的 device 才走，本階段未測）。`tail_blocks = slots_done×(NK−cand_cnt)` 完全
  對帳（例 G6：18,880×(590−59)=10,025,280）。
- G5 的 scalar_blocks=39 = ragged edge block（S=4,838：NK=76 塊，最後 kb=75 的
  k0=4,800、klen=4,838−4,800=**38** 不是 16 倍數 → 走 scalar fallback）；G6/G8 的 scalar
  2,583 / 2,763 同理（S=37,740：NK=590 塊，最後 kb=589 的 k0=37,696、klen=**44** 不是
  16 倍數）。**非 bug**（是設計上的 per-block guard：`xmx_ok = use_xmx && D%16==0 &&
  klen%16==0`，ragged 尾塊走 scalar、同一 buffers、同一 softmax flow）。
- **VRAM**：driver 分配前 CPU 預估（G6）：`qkv_each=0.288 GiB (x4=QKV+out) ws=0.0411 GiB
  total=1.193 GiB (3.9% of 30.30 GiB)`；xpu-smi 量到 GPU Memory Used 峰值 415 MiB
  （含系統/owner 228 MiB 基線）。遠低於 24 GiB 目標。
- **穩定性**：G6 vs G7 rerun total 差 0.22 ms（<0.02%）、stats 完全相同 → 穩定。
  G7 有 1 個元素為 0（154,583,039/154,583,040 非零）但仍 finite（非nonfinite）；
  G5 也 1 個 0，其餘 run 全非零。屬 bf16 輸出舍入到 0 的合法值。
- **時間**：prep/fused 是 host 對 `q.wait()` 的 wall（event 計時不可用時 driver 用
  steady_clock；沒有 kernel-level profiler）。warm-up 含 JIT（G1 674 ms、G6 1,485 ms）。
- 每個 run 的 pre/post：GPU Util 0% before/after、GPU Mem 228→415 MiB、reset 24→24、
  Oops 6→6、zombie 0、healthy 3、timeout 60/280 s 內結束（無 hang）。

### 4.2 修好前的 sanity（參考；同一 bug 家族的早期證據）

| run（修前） | 觀測 |
|---|---|
| p27_sanity_xmx_128_1_128_t100（15:08Z） | 全零輸出（zero 16128 / nonzero 256）、xmx_blocks=0、slots_done=2、kv_staged=1；rc=0、resets 23→23 |
| p27_sanity_scalar_128_1_128_t100 | 同上（同 bug） |
| p27_dbg_prep_dump_128（15:10Z） | `xmx=4 scalar=0 slots=2 kv=1 prep=1`、但 got 全零（block loop 跑了、XMX 路徑讀錯位址空間 → 全零）；**沒有 reset** |
| p27_dbg_prep_dump2_128（15:11Z 起，timeout 180 s） | **hang 8.5 分鐘 → xe ccs Timedout + Faulted Address 0x0 + CAT error + exec queue reset ×4 + Engine reset（t=110178 s）** → **reset_count 23→24**；依 STOP 規則停手 |

**事故記錄（完整）**：`samples/p27_sparse_perf/logs/p27_INCIDENT_dmesg_engine_reset.txt`（dmesg
片段：`Timedout job: seqno=4294967171 … in dbg_prep_dump [670359]`、`Faulted Address:
0x0000000000000000`、`EngineClass: 5 ccs`、`Engine memory CAT error [18]: class=ccs`、
`Xe device coredump has been created`、`exec queue reset detected` ×4、`Tile0: GT0:
Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=6, state=0x289`）。
`p27_b70_state_after_incident.txt` 記錄事故後 B70：開機 uptime 1d6h38（無 reboot）、GPU
idle 0%、reset 24、oops 6、zombie 0、healthy 3、`xpu-smi discovery` Device State normal。
`dbg_prep_dump2_128` 本身沒有 output（process 被 timeout 殺掉，stdout 被 buffer），
所以 log 只有 pre/post。**之後的修復 runs（G1–G8）全部 reset 24→24 乾淨**。

### 4.3 與 Phase 25 的比較（S=37,740 / H=32 / D=128）

| 版本 | topk | prep ms | fused ms | total ms | xmx blocks | scalar blocks | kv_staged | prep_mode | source |
|---|---|---|---|---|---|---|---|---|---|
| Phase 24 原版（裸） | 0.10 | 3,662.4 | 1,237.9 | **4,900.3** | — | — | — | — | phase 25 §4.3 |
| Phase 25 opt（p25 patch） | 0.10 | 69.78 | 1,226.03 | **1,295.81** | — | — | — | — | phase 25 §4.3 |
| **p27 perf1（修好後）** | **0.10** | **10.30** | **1,464.56** | **1,474.86** | 1,111,337 | 2,583 | 1 | 1 | G6 |
| Phase 25 opt（p25 patch） | 0.20 | 69.79 | 1,401.95 | **1,471.74** | — | — | — | — | phase 25 §4.3 |
| **p27 perf1（修好後）** | **0.20** | **10.39** | **1,575.15** | **1,585.49** | 1,205,557 | 2,763 | 1 | 1 | G8 |
| dense baseline（Phase 12 量測） | — | — | — | 0.327 s / 0.50 s（文件值） | — | — | — | — | phase 12 / 任務 |
| 目標 | — | — | — | **≤0.50 s（及格） / ≤250 ms（目標）** | — | — | — | — | 任務 |

| 差值 | 結果 |
|---|---|
| p27 perf1 total（1,474.86 ms） / Phase 25 opt（1,295.81 ms） | **1.138× 慢**（+179 ms，+13.8%） |
| p27 prep（10.30 ms） / Phase 25 opt prep（69.78 ms） | **6.78× 快**（−59.5 ms） |
| p27 fused（1,464.56 ms） / Phase 25 opt fused（1,226.03 ms） | **1.195× 慢**（+238.5 ms，+19.5%） |
| p27 total / dense 0.50 s baseline | **2.95× 慢**（未達 ≤0.50 s） |
| p27 total / 250 ms 樂觀目標 | **5.9× 慢**（未達） |
| 相對 Phase 24 裸版 4,900.3 ms | **3.32× 快** |
| topk 0.10→0.20 增量（perf1） | fused +110.6 ms / +5 blocks×18,880 slots = **1.17 µs/block marginal**；prep +0.09 ms |

**解的意義 / 為什麼 perf1 沒變快**（只是記錄，沒有再跑更多 GPU 來深挖）：
- NIMNIM NOTES-IMPL §10 的「marginal 158 ns/block、fixed 7.1 µs/slot、13.3 TFLOP/s
  XMX healthy」算術**用了錯的 block 數**：它把 topk 0.20 當成 118 blocks/slot（+59），
  但實際 `topk_cap=64` 夾住 → 0.20 只有 64 blocks/slot（+5，不是 +59）。以 0.10→0.20 的
  真實差值計算：Phase 25 opt marginal = 175.92 ms / (5×18,880) = **1.86 µs/block**；
  perf1 = 110.57 ms / (5×18,880) = **1.17 µs/block**（略好）。以兩點外推 59 blocks 的
  「block 成本」= 1.17 µs×59×18,880 = 1,303 ms（perf1）vs 2,075 ms（Phase 25 opt）→
  兩個模型都不自洽（fused 總時間小於外推的 block 成本），代表 cost 不是線性，而是
  cache/occupancy 效應主導；不能拿來做 fixed/marginal 分解。
- 但最直接的事實：**fused 1,464.6 ms 是 Phase 25 opt 的 1.195×**（而兩個版本的
  硬體工作總量相同：topk 0.10 的 1.11 M blocks）。perf1 的改變是 (a) cooperative
  histogram top-k、(b) K/V SLM double-buffer + prefetch、(c) P overlay、(d) tail 的
  改動。其中 (b) 的 K/V 是「SLM staging + prefetch into SLM」，但每一輪的 PV/QK
  joint_matrix tile load 都是**同樣的 16×16×16 fragments**——SLM staged 並沒有減少
  XMX 的 tile loads，且 staging（copy 64×128×2 bf16）加上 barrier 反而增加工作量；
  同時 `jm_load_b` 走 SLM 的 `CooperativeMatrixLoadKHR` 在 B70 的吞吐可能不如 global
  L1/L2 讀（Cached：每 tile 讀是從 cache 來的）。而 (a) cooperative histogram 用了
  **多輪 SLM atomics + 多個 barrier**（Phase 0–4：5+ barrier、2-level histogram、
  forced 迴圈），在小 NK 之外、每 slot 還是要 ~590 次 proxy 讀 + 255-bin 掃描（thread 0
  序列 256 次）→ 恐怕沒有比 Phase 25 的「每 thread 冗餘 select_topk_blocks」便宜多少。
  (c) P overlay 省的只是一次 barrier 和 s_row 寄存器。
- 換句話說，本輪的 **perf1 沒有針對真正的熱點（fused 的 joint_matrix 吞吐/occupancy）
  給出提升**；耗時大部分仍在那 1.11 M blocks 的 XMX 計算/記憶體搬運上（fused ~1.46 s，
  約 1.9–2.3 TOPS effective，< 2% XMX peak model）。

---

## 5. 下一步建議（Phase 28）

1. **不要再把 time 花在 top-k 選塊的 fixed cost**：cooperative histogram 的增益
   已被證明 ≤ 5%（若有的話）；瓶頸是 fused 的 joint_matrix 管線（per-block cost
   1.17–1.86 µs/block = 2.1 MFLOP / 1.17 µs ≈ 1.8 TFLOP/s、遠低於硬體）。
2. **multi-slot per WG / 2-block 交錯 tile**（NIMNIM §10.6 的下一 lever）：一個 WG
   同時處理 2 個 (h,qb) slot，讓 XMX 管線與 SLM staging 重疊；或 tile 大小改 32×64
   / 128×64（減少邊緣 tile overhead 與 load 次數）。
3. **量 XMX 真正的吞吐**：用 SYCL profiler / `xpu-smi` 的 Engine Util、或把 oneDNN
   bf16 GEMM 同尺寸當參考，確認 joint_matrix 16×16×16 的 bf16 on B70 是硬體還是
   emulation path、occupancy（SLM 128 KiB → 1 WG/EU？）、以及 SLM-staged
   `CooperativeMatrixLoadKHR` 是否比 global cached 慢（做一次 A/B：`kv_staged=0`
   unstaged 64 KiB vs staged 128 KiB vs no-staging-global，只改 launch 條件）。
4. **降低 KV 搬運量**：3 個版本都是每 slot 讀 ~59 blocks × 32 KiB = 1.89 MiB（35.6 GiB/layer），
   和 dense 0.5 s 的記憶體模型相比，L2/L3 命中是關鍵；考慮 K/V 重排（Spark-Reblock）
   或 cache blocking 讓相鄰 q-block 共用 K/V。
5. **headline：先確保 correctness regression**：把 G1–G8 變成固定 gated 回歸；把
   `test_coop_select_mirror` 補上「device path list_out 必須含 forced 項」的檢查（host
   mirror 不夠）；把 `dbg_prep_dump` 這類 debug driver 改成「永遠加 timeout、不要單獨
   在沒修完的 binary 上跑」。
6. **Phase 27 剩下的已知 gap**：S=37,740 的 fused 1.46 s 離 0.50 s 及格線還有 2.9×、
   離 0.25 s 目標 5.9×；`unstaged 64 KiB fallback` 路徑尚未在 B70 上跑過（本階段只跑了
   staged）；topk 0.20 只有 1 個 run；relL2 vs dense 在大 shape 沒有量（合成資料不是
   高相關 Q/K/V，Phase 25 已知 0.85–0.94 的 relL2 是「稀疏本身」不是 bug，見 Phase 25
   §4.4）。
7. **F16 / 真 weights**：本階段仍沒有 true weights/gold（合成資料）；下一步要接回
   Phase 26 的 TE 真 weights（這星期的 `xpu-qwen3vl-encoder`）。

---

## 6. 事故 / 停止條件

- **1 次 new xe Engine reset**：`dbg_prep_dump2_128`（修前的 k_in_slm bug binary），
  23:11:33Z 啟動 → dmesg `109826.87`（t≈110178 s）：`Timedout job … in dbg_prep_dump
  [670359]`、`Faulted Address 0x0000000000000000`、`EngineClass: 5 ccs`、`Engine memory
  CAT error [18]` ×3、`Xe device coredump has been created`、`exec queue reset
  detected` ×4、`Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=6,
  state=0x289` → reset_count 23→24。依規則立即停手，沒有重試；做了靜態/SPIR-V
  audit + 修好 + 重新 build 後，才在新的單一 gated small shape sanity 上繼續。
- 之後 G1–G8 全部 reset 24→24、Oops 6→6、zombie 0、healthy 3、GPU 回 idle。
- **無** Oops（6→6）、**無** segfault（本階段）、**無** OOM、**無** zombie（0→0）、
  owner healthy 3、SSH 正常、B70 從頭到尾**沒有 poweroff/reboot**（uptime 1 day 6:58）。
- 本階段沒有**其他** GPU hang：只有 4.2 的 dbg 那次。修好後所有 run 都在 timeout 內
  結束（最長 37,740 的 2 iters ≈ 3 s）。

---

## 7. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE27.md` | 本報告 |
| `xpu/phase27/snapshot/` | phase 26 snapshot + perf1 覆蓋 + p27 修補（80 files、4.6 MB） |
| `xpu/phase27/work/xpu-sparse-attn/` | 可見的 work 副本（= snapshot 的 `xpu-sparse-attn`，byte-exact） |
| `xpu/phase27/patches/p27_perf1_import.patch` | phase26 → perf1 drop（取代 6 個檔） |
| `xpu/phase27/patches/p27_sparse_perf1_fixes.patch` | perf1 → p27 修好（compile + 3 GPU bugs + 測試回歸） |
| `xpu/phase27/patches/p27_superbuild_stub_sycl_depends_on.patch` | superbuild host-stub `handler::depends_on` + `<vector>` |
| `xpu/phase27/patches/README.md` | patch 逐項說明 + 驗證摘要 |
| `samples/p27_sparse_perf/README.md` | 重現說明、檔案清單、headline 結果 |
| `samples/p27_sparse_perf/scripts/{bench_sparse_p27.cpp,dbg_prep_dump.cpp,run_gated_p27.sh}` | bench driver（xmx/scalar/prep + stats + dense-ref window）、debug driver、gated wrapper（reset/zombie/healthy 檢查、timeout） |
| `samples/p27_sparse_perf/logs/` | 所有 gated run 的 `_pre/_output/_post` + `p27_host_tests.txt`、`p27_superbuild_sparse.txt`、`p27_ctest_list.txt`、`p27_ctest_all.txt`、`p27_spv_audit.txt`、`p27_INCIDENT_dmesg_engine_reset.txt`、`p27_b70_state_after_incident.txt`、`p27_b70_state_final.txt` |
| B70 `/tmp/xuan-xpu-p27` | **已清除**（work、snapshot、bins、logs、spv 都已拉回 repo；不保留）。`/tmp/xuan-xpu-p23`、`p21`、`p22` 等舊目錄仍在（未動） |

---

## 8. 收尾（B70 狀態，2026-12-23 15:38Z）

- uptime 1 day 6:58（無 reboot、**保持開機**）、GPU Util 0%、GPU Mem 415→228 MiB、
  Power 59 W、Core Temp 44 °C、reset **24**（本階段唯一的 new = 那次 dbg 事故；
  修好後 G1–G8 無新）、oops **6**（無新）、zombie **0**、owner healthy **3**、
  `xpu-smi discovery` Device State normal。
- `/tmp/xuan-xpu-p27` 已 `rm -rf`；其他舊暫存（p16–p23）未動。
- **無 commit**：工作樹新增 `xpu/phase27/`、`samples/p27_sparse_perf/`、
  `XPU_PORT_PHASE27.md`（未 commit）。
