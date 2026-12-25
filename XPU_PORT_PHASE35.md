# XPU 第三十五階段：NIMNIM sparse-attn perf3（block_kv=128／Spark-Reblock）B70 驗證（item 113）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 13:59 → 1 day 14:25，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE30.md`（perf2 A/B：R2 unstaged-64+coop 512 ms fused @S=37,740；topk 0.05=273 ms；reset 26→28 事故）、
`XPU_PORT_PHASE34.md`（video VAE gold parity；B70 reset 26、healthy 3、zombie 0）、
`XPU_PORT_PHASE25.md`（sparse-on-random relL2 0.85–0.94 的合成資料 caveat）、`XPU_PORT_PHASE27.md`（perf1 整合）。

**本階段一句話**：把 NIMNIM 的 perf3（`xpu-sparse-attn-perf3.tar.gz`，block_kv=128 精確度閘＋Spark-Reblock、單 slab 修正、Phase 30 折回）
整合進 Phase 34 snapshot，修好它「從沒編過」的 2026.2 編譯錯誤與 4 個**實質 correctness bug**（block-128 P 指標、reblock 區偏移、
host 側 slab 大小、O(topk²) 診斷迴圈）之後，在 B70 完成小 shape G1–G8 回歸＋ S=37,740 的完整 A/B；
**結論：block64+coop（R2，un-staged 64 KiB）的 relL2（同 Phase 30 方法，topk 0.10 → 0.94988 完全相同）與效能（fused 569 ms）都達不到 NOTES-IMPL 預期；
block128（824 ms @0.10、1605 ms @0.20）與 Spark-Reblock（prep 536 ms 的 bitonic sort 代價）都是**迴歸**，不是加速；
「relL2(64,0.05) ≤ 5e-3 → 250 ms 目標」在合成隨機資料上無法證實（稀疏 relL2 由 tail 近似主導，0.05 是 0.96867，Phase 25/27/30 同類結果）**。
全程 **0 次 GPU 事故**：reset 26→26、Faulted 802→802、Oops 6→6、zombie 0、healthy 3。**建議：維持 Phase 30 的 R2（512 ms）為 fallback，不把 block128/reblock 設為預設。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / patch** | `xpu/phase34/work/`（`xpu-video-vae-encode` 不變）＋ `xpu-sparse-attn` 六檔用 perf3 覆蓋（`/home/node/.orca/bots/nimnim/xpu-sparse-attn/`，與 tarball 逐位相同）；工作樹 `xpu/phase35/work/xpu-sparse-attn/` = pristine perf3 + `p35_perf3_sycl_port_and_fixes.patch`（3 檔 449+/134−，`git apply -p1` 對 pristine 可套且結果 byte-for-byte 相同）；**沒有動 bot-2、沒有 commit**。B70 `/tmp/xuan-xpu-p35`（16 MB，含 logs/bins/scripts）**保留**供核對（§7 有清理指令）。 |
| **建置** | B70 oneAPI 2026.2.1 `icpx -fsycl -O3 -std=c++20 -c attn_sparse_xpu.cpp` rc 0（119 個 deprecated `it.barrier()` warning，0 error）；`-DXPU_SPARSE_FORCE_SCALAR` 版 rc 0；driver `bench_sparse_p35`（xmx + scalar）rc 0。 |
| **Host tests** | **58/58 PASS**（`xpu_sparse_attn_test`，g++ + superbuild host stub；perf3 pristine 是 47/50 + 8 phase-33 新檢查）。`sizeof(SparseAttnStats)=256`、`offsetof(kv_fresh_stages)=44`、`offsetof(block_kv_used)=56`、`selected_tokens=76`、`tail_tokens=80`、`span_orig_sum_pm=84`；S=37,740 H=32 D=128：`b64 ws=44,120,320`＝與 Phase 30 相同；`b128 ws=28,147,968`；`b64+reblock = 672,194,560`（+613 MiB）；`b128+reblock=651,351,296`；`sparse_effective_block_kv(128,0.10)=128、(128,0.05)=64（自動退回）、(128,0.20)=128、(64,·)=64`。 |
| **小 shape gates（全部 PASS）** | G1 sanity：S=128/H=1/D=128 topk1.0 **block64 relL2 2.4951e-3**（rows=128）、**block128 2.4790e-3**（=修 p_ld 後；修前 0.48）；S=256/H=2 topk1.0 **2.4892e-3**（xmx 與 scalar 相同）。G2 scalar parity：`XPU_SPARSE_FORCE_SCALAR` → xmx_blocks=0、scalar_blocks=32、relL2 同 2.4892e-3。G3 counters reconcile：S=37740 b64 xmx 1,111,273 + scalar 2,647 = 1,113,920 = 18,880×59 ✓；b128 545,919+1,601=547,520=18,880×29 ✓；block_iters 相符。G4 knobs reflected：kv_mode_used/sel_mode_used/grouping_used/slots_per_wg_used/block_kv_used/reblock_on 都對上。G5 exact_cnt：59（37740 b64）、29（37740 b128）、4（1024 t0.1）、16（1024 t1.0）、2（128 t1.0）。G6 exact_idx set == host mirror：1024/32/t0.1 b64 與 **b128：ok=512 bad=0 forced_missing=0/2048**。G7 finite=yes 全部（nonfinite=0）。G8 safety：所有 41 個 gated run 全程 **reset 26→26、Faulted 802→802、oops 6→6、zombie 0、healthy 3**。 |
| **A/B 大 shape（S=37,740 H=32 D=128；fused median ms；單 process 單 in-order queue；timeout 120 s）** | **b64 t0.10 R2＝prep 10.43 + fused 569.0–570.2（total 579–580）**（rerun 569.0）— 與 Phase 30 的 512.4 比 **+11%**（recheck p30 build 同機同 B70 為 511.9 ms）；**b64 t0.05＝prep 10.6 + fused 303.6–305.8（total 314–316）**（Phase 30 272.7 → +11%）；**b128 t0.10＝prep 6.97 + fused 824.3（total 831）**；**b128 t0.20＝prep 7.01 + fused 1604.8（total 1612）**；**b64 t0.10 + reblock＝prep 536.4 + fused 566.2（total 1103）**；**b128 t0.10 + reblock＝prep 540.9 + fused 835.7（total 1377）**；**b64 t0.10 kv=2 staged（R6 regression guard）＝prep 10.34 + fused 1646.6（total 1657）**。全部 finite、同 xmx/scalar 統計、exact_cnt min=max、VRAM 預算 1.193 GiB（實際 peak ≤415 MiB + 自己 1.19 GiB）、重置 26→26。 |
| **relL2 vs dense（合成隨機資料；同 Phase 30 方法 REF_ROWS=2）** | S=37,740 H=32 t0.10：b64 **0.94988**（與 Phase 30 的 0.94988 **逐位相同**）、b128 **0.94601**、b64 t0.05 **0.96867**。S=1024 H=8：t1.0 b64 **2.5554e-3**、b128 **2.5600e-3**；t0.5 0.721、t0.2 0.881（b64）vs 0.721（b128）；**合成隨機資料的稀疏 relL2 由 pooled-tail 近似主導（0.7–0.97），無法用來判斷 ≤5e-3 目標**（Phase 25 已說明）。block128 與 block64 在同一設定下 relL2 幾乎相同（t0.5 一樣 0.721）。**precision gate 的硬性判斷（relL2(64,0.05) ≤5e-3?）在合成資料上無法驗證**；需真實權重。 |
| **最重要發現** | (a) **block128 沒有比較快**：b128@0.10 = 824 ms vs b64@0.10 = 569 ms（1.45× 慢）；b128@0.20 是 1605 ms（~線性），不是 NOTES 預測的 0.27–0.36 s。原因的最可能解釋：b128 的 slab 是 **96 KiB**（Q16+S32+P16+O32；S 是 f32 [64,128]，P 另一個 bf16 區），SLM 用量增加半→WG 駐留減半；再加上 **xmx PV 的 k_chunks 是 8（bkv/16）而非 4**、P 額外讀寫。block128 沒有「減半 NK」帶來的 per-block 固定成本節省多到能蓋過此代價。xpu-smi util 仍是 100%（不是 occupancy 空閒問題，而是實質 throughput 下降）。**(b) Spark-Reblock 代價高**：reblock 的 prep（plan bitonic sort 1024 keys，1 WG/head＝32 WG，+apply 重排 K/V 155 MB）量到 **prep 456–540 ms**（vs 10 ms）——遠超 fused 565 ms 省下的 4 ms；**總時間 1103 ms（+523 ms）**；而且 fused 本身只快 0.7%（566 vs 569）。reblock 的 span/overlap 計數（adjacent overlap 18.4%→18.7%、span 98.2%→97.3%）顯示隨機資料的 adjacent-set overlap 低（與 Phase 30 的 9.2% reuse 一致），locality 回收有限。**(c) 這版 perf3 本身比 Phase 30 慢 ~11%**：除了 block128/reblock 額外功能外，b64 未開任何新功能的路徑也比 phase-30 build 慢 57 ms（569 vs 512，recheck p30 同刻同機 512），且無 diag 也一樣（566 ms）。靜態比對：p35 的 b64 路徑多了 runtime `bkv` 參數分支（`bkv==128` 分支、`bkv` 乘式取代 `kBlockTokens` 常數）、多 3 個 kernel 參數（bkv/orig_kb_of/reblock_on）與多 3 個 stats atomic；推測是這些使 compiler 無法摺疊常數/增加 register 壓力（未能用 profiler 證實；可再查 SPIR-V private memory）。**誠實說：11% 回歸尚未定位到單一原因。** |
| **與 Phase 25/27/30 比較** | Phase 25 opt 1,296 ms；Phase 27 perf1 1,475 ms；Phase 30 R2 512.4 ms（fused）／272.7（t0.05）是至今最快；本階段 b64 未開新 knob 是 569 ms（+11%），b64 t0.05 是 303.6 ms（+11%）；b128 824/1605、reblock 1103/1377 都更差。**沒有達到 250 ms/layer 目標**。 |
| **精度閘 / fallback 驗證** | `sparse_effective_block_kv(128, 0.05f)=64`（host + device 兩邊 gate）；去官方先 `bkv` 閘在 launch/prep 裡 `bkv = sparse_effective_block_kv(cfg)` → 0.05 自動回退 64（run `p35_g_b128_128_1_t010_forcedfallback`：effective block_kv=64，stats block_kv_used=64）；0.10→128；0.20→128。`force_dense_fallback` 路徑未變（launch 回空 event）；`NK > 65535` 退化仍在。scalar fallback（`XPU_SPARSE_FORCE_SCALAR`）與 xmx parity 相同。 |
| **事故 / 停止** | **0 次**：41 個 gated run 全部 reset 26→26、Faulted 802→802、oops 6→6、zombie 0、healthy 3；無 timeout、無 segfault、無 OOM、無 SLM overflow（本次全部 SLM slab 精準 65536/98304/131072 B，靜態 assert 都在）。**本階段沒有 crash/hang/reset 發生**（block128 初次 debug 的差值是數值錯不是 crash；reblock 初次 debug 是 NaN 不是 crash）。 |
| **B70 狀態（結束）** | uptime 1 day 14:25 連續；GPU 0% / 415 MiB idle（含既有 phase-12 遗留 bash 52844 每 0.3 s xpu-smi poll，etime 1–13:46，非本階段所開）；reset 26、fault 802、oops 6（都與階段前相同）；zombie 0；healthy 3；owner 容器 healthy。`/tmp/xuan-xpu-p35`（16 MB）**保留**。**沒有**改 owner venv/`~/h3-intel`/系統套件、沒有停/重啟容器、沒有 reboot/poweroff、沒有 commit、沒有開 F16、沒有真 weights/gold。 |
| **交付物** | `XPU_PORT_PHASE35.md`（本檔）、`xpu/phase35/work/xpu-sparse-attn/`（p35 樹）、`xpu/phase35/patches/p35_perf3_sycl_port_and_fixes.patch`＋`README.md`、`samples/p35_sparse_perf3/{scripts/{bench_sparse_p35.cpp,bench_sparse_p35_dump.cpp,run_gated_p35.sh,run_p35.sh,p35_layout_probe.cpp,poll_xpu.sh},logs/b70/*,logs/b70_state_end.txt,p35_host_tests.txt,p35_stats_layout_check.txt,icpx_build.log}`。 |

---

## 1. 快照、来源與 patch

- 起點：Phase 34 snapshot（B70 `/tmp/xuan-xpu-p34/work/xpu-video-vae-encode` 與 `xpu/phase34/work/` md5 相同；本階段 `cp -r` 到 `/tmp/xuan-xpu-p35/work/`，**沒有改**）。
- **xpu-sparse-attn**：`xpu-sparse-attn-perf3.tar.gz`（2026-12-23 18:36 UTC）解出與 `/home/node/.orca/bots/nimnim/xpu-sparse-attn/` 逐位相同（`diff -rq` 無差異）。覆蓋為 `xpu/phase35/work/xpu-sparse-attn/`（6 檔：include/attn_sparse_xpu.hpp、src/attn_sparse_xpu.cpp、tests/test_sparse_attn.cpp、NOTES-IMPL.md、BENCHMARK.md/DESIGN.md/BUILD.md/CMakeLists.txt）。**沒有動 bot-2、沒有動 phase 34 其他模組、沒有 commit**。
- **patch**：`xpu/phase35/patches/p35_perf3_sycl_port_and_fixes.patch`（3 檔，449+/134−；路徑 a/… b/…）。驗證：對 pristine perf3 `git apply --check -p1` → APPLY_OK；套用後與 `xpu/phase35/work/xpu-sparse-attn/` `diff -rq` 無差異（rc 0）。細節見 `patches/README.md`（A 段：2026.2 編譯/phase-22..30 回歸修補；B 段：本階段在 B70 發現、修掉的 perf3 實質 bug；C 段：tests）。
- B70：`/tmp/xuan-xpu-p35/{work,bins,hostbuild,hoststub,scripts,logs,...}`（16 MB）**保留**。

## 2. 建置、修補與 host tests（CPU）

### 2.1 修補（摘要）

perf3 是「static analysis + implementation; NOT compiled」（NOTES-IMPL §12 自述）。本階段補上 oneAPI 2026.2.1 的編譯/執行修正（同 phase 27/30 的 p27/p30 patch 模式），另有 4 個**本階段新發現的實質 bug**：

**A. 編譯/回歸修補（讓它編得過）**
1. header `__hip_bfloat16` 用 `XPU_SPARSE_HIP_BF16_DEFINED` guard（.cpp 不再重覆定義）。
2. `ordered_fp16_decode` 分支順序回歸（decode(encode(0)) 曾是 NaN 型）→ 恢復。
3. `select_topk_blocks` 的 fill loop 加 `forced_cnt < topk` guard；**17 參數 LUT overload 在 call site 之後才宣告**，被 13 參數版遮蔽（"no matching function"）→ 把 LUT overload 改名 `select_topk_blocks_lut`、定義放前面，legacy call site 用它。
4. `sparse_stats_offset()` 恢復（additive host helper）。
5. `sparse_wg_units` 的 strided fallback 改為 inline（SYCL kernel 不能遞迴）。
6. joint_matrix 改 oneAPI 2026.2 unified API（`joint_matrix_fill/load/store/mad`、`multi_ptr` address-space cast、layout 進 A/B tile 型別、`get_group_linear_id/range`），加 `jm_load_b_global` 與 `k_in_slm` 參數（perf3 完全沒有 k_in_slm → SLM 指標會被當 global multi_ptr 載入，是 Phase 27 fix #1 那類 reset 風險）。
7. `kKvBufs = 2`；2 處 pointer→uint16_t cast 修成 uint16_t*；pair body 的 `kv_base` 補宣告；`__hip_bfloat16(0)` 改 `__hip_bfloat16{}`。
8. `XPU_SPARSE_FORCE_SCALAR` 測試 hook 恢復。
9. **handler-side `local_accessor`**（2026.2 不能在 device code 裡 brace-init）：proxy kernel 的 `smem_qm`（兩處 call site）、reblock plan slab（8,192 + 4·kMaxD B）、single fused slab。
10. `coop_select_blocks` 的 `forced_cnt`/`R` 兩個區域變數補回（perf3 引用未宣告 → 10 個 compile error）。
11. reblock plan/apply 鏈的 `depends_on` 保持。

**B. 本階段 B70 發現的實質 bug（NOTES-IMPL 未提及，全部修好在 patch）**

12. **SLM slab 位元組預算**：`kSlabKvBuf = 2*2*kKvBufElems`＝65,536 B（`kKvBufElems` 已是 K+V bf16 = 16,384 elems = 32 KiB），使 `kSlabStaged` = 16K+16K+32K+2×64K = **196,608 B**（static_assert 失敗；若強行 launch 會 >128 KiB SLM → `UR_RESULT_ERROR_OUT_OF_RESOURCES` → SIGABRT → xe reset，與 Phase 30 事故同型）。修為 `2*kKvBufElems` = 32 KiB → staged/pair 精準 131,072、unstaged 65,536 B。
13. **block-128 的 P operand**：XMX/scalar PV 呼叫一律傳 `kBlockTokens`(64) 當 `p_ld`；block 128 把 P 列寫在 `p_buf` 的 `tid*128` → **relL2 0.48 @topk1.0（全 block exact 時）**；且 perf3 的 unstaged PV 把 `smem_s` 的 **f32 原始位元組**當 P 傳入（「perf3 忘了 P 指標」）。修：`p_ld = bkv`；unstaged P = `p_buf`(bk128) 或 in-place `smem_s`(bk64)。修後 S=128 block128 relL2 2.4790e-3（= 正確）。
14. **host 側 unstaged slab 大小**：`off_kv_h + kSlabO`（off_kv_h 已含 O）→ 64 KiB 變 **96 KiB**（bk128：128 KiB）→ WG occupancy 減半 → fused 569→1,063 ms（實測）。修 `slab_bytes = off_kv_h`（bk64 unstaged = `kSlabUnstaged` 65,536；bk128 = 98,304）。
15. **Spark-Reblock prep 區起點早 512 B**：prep launch 沒把 `base` 推過 `v_scale`（+ 可選 global_mean_q）就 `base_end`，reblock region 比 launch 側早 512 B（H·D·4）→ perm 全 0、apply 以零 LUT 散列 → **rms 1.26e35 / NaN（reblock=1 S=128、S=1024）**。修：prep 的 `base` 比照 launch 推進；修後 reblock 小 shape relL2 = 2.4951e-3（= non-reblock）。
16. **Phase-33 診斷迴圈成本**：perf3 的 adjacent-overlap 診斷是 thread-0 的 **O(topk²)=3,481 個相依 global load** 串行迴圈、每 slot 無 barrier → S=37,740 時 **~660 ms**（fused 511→1,171 ms）。改 WG-平行（thread i 檢查 prev[] 成員、SLM atomic 計重疊、thread 0 在 SLM 陣列上取 min/max，多了 barrier 約 4 ms）。`span_orig_sum_pm`(stats[21]) = ORIGINAL block 空間的 span（WG-平行）。
17. **新 stats 欄位**（additive，struct 仍 256 B）：`selected_tokens`(stats[19], exact blocks 的 klen 和)、`tail_tokens`(stats[20])、`span_orig_sum_pm`(stats[21])；`block_iters`(stats[13]) 單 slot 路徑也寫（= xmx+scalar）。`tail_blocks`(stats[4]) 維持 Phase 30 的 block 數語意。
18. tests：恢復 phase 22/27 的三個測試修正（topk_ratio 單調方向、NaN quiet-bit round-trip skip、f64 reference 含 tail）→ **58/58 PASS**（perf3 pristine 47/50 + 8 phase-33 檢查 = 55/58）。

### 2.2 建置（B70）

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p35
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include -c work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/attn_sparse_xpu.o   # rc 0, 119 deprecated warnings
icpx -fsycl -O3 -std=c++20 -I work/xpu-sparse-attn/include scripts/bench_sparse_p35.cpp bins/attn_sparse_xpu.o -o bins/bench_sparse_p35
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I work/xpu-sparse-attn/include scripts/bench_sparse_p35.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/bench_sparse_p35_scalar
# host tests (superbuild host stub 從 /tmp/xuan-xpu-p23/xpu-superbuild/common 複製到 hoststub/，+depends_on 補丁)
g++ -std=c++20 -O2 -I hoststub -I work/xpu-sparse-attn/include work/xpu-sparse-attn/tests/test_sparse_attn.cpp work/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o hostbuild/xpu_sparse_attn_test
./hostbuild/xpu_sparse_attn_test     # === Results: passed=58 failed=0 ===
```

- 編譯：**0 error**、119 個 `it.barrier()` deprecated warning（→ `sycl::group_barrier()`，與 phase 30 相同，不影響功能）。host stub 需補 `handler::depends_on`（phase 27 的 p27_superbuild_stub_sycl_depends_on.patch 已教訓；本階段只在 hoststub 複本上加），另 `__hip_bfloat16(0)` → `{}` 解決 stub 的歧義。
- **沒有 ctest 定義**在模組 CMakeLists（同 phase 27/30）；以直接執行 `xpu_sparse_attn_test` 為準。
- Stats layout / workspace 大小（`p35_stats_layout_check.txt`）：`sizeof(SparseAttnStats)=256`；offsetof：kv_fresh_stages=44、block_kv_used=56、selected_tokens=76、tail_tokens=80、span_orig_sum_pm=84。`S=37,740 H=32`：b64 ws=44,120,320（同 Phase 30）；b128 ws=28,147,968；b64+reblock 672,194,560；b128+reblock 651,351,296；S=128 H=1 b64 3,328（同 Phase 30）、b128 2,816、rb 69,120。`sparse_effective_block_kv`：(128,0.10)=128、(128,0.05)=64（fallback）、(128,0.20)=128、(64,·)=64。

## 3. B70 驗證（安全 gate、小 shape G1–G8）

### 3.1 安全 gate

`run_gated_p35.sh`（同 phase 30 模式）：每個 GPU job 單 process、單 in-order queue（driver 內）、預設 timeout 120 s；pre/post 量 `xpu-smi stats -d 0`（Util/Memory/Power/Temp/up），zombie 數、healthy 容器數、`dmesg` 的 `Engine reset` 數、`Faulted Address` 數、Oops 數；reset/fault 增加 → rc 99、zombie 增加 → rc 98、STOP。`run_p35.sh` 是 wrapper（LABEL/TMO/REF_ROWS/EXACT_SET_CHECK）。**一次只跑一個 GPU 工作**（driver 本身單一 queue）。
**前後狀態（全程）**：reset 26→26、Faulted 802→802、Oops 6→6（均與階段前相同，6 個 Oops 是 phase 29 遺留；802 個 Faulted 是 phase 12 等舊事）、zombie 0、healthy 3、GPU idle 0%、415 MiB（含既有 phase-12 遗留 bash pid 52844 的 0.3 s xpu-smi poll，elapsed 1–13:46，非本階段所開）。

### 3.2 Gates（小 shape；全部 PASS）

| gate | 檢查 | 結果 |
|---|---|---|
| G1 sanity relL2 | S=128/H=1 t1.0：**b64 relL2 2.4951e-3**（rows=128）、**b128 2.4790e-3**（修 p_ld 後）；S=256/H=2 t1.0：**2.4892e-3**；S=1024/H=8 t1.0：**2.5554e-3**（b64）、**2.5600e-3**（b128） | PASS |
| G2 xmx/scalar parity | S=256/H=2 scalar binary：xmx_blocks=0, scalar_blocks=32, relL2 2.4892e-3（與 xmx 相同） | PASS |
| G3 counters reconcile | 37740 b64：xmx 1,111,273 + scalar 2,647 = 1,113,920 = 18,880×59 ✓；b128：545,919+1,601=547,520=18,880×29 ✓；tail_blocks ✓；block_iters=同值 ✓；selected_tokens=Σklen ✓ | PASS（每個 A/B 都印 stats_expect35） |
| G4 knobs reflected | stats `kv_mode_used/sel_mode_used/grouping_used/slots_per_wg_used/block_kv_used/reblock_on` 全部對上 requested（kv=1→1、kv=2→2；b128→128；b64→64；reblock→1） | PASS |
| G5 exact_cnt | 37740 b64 59、37740 b128 29、1024 t0.1 4、1024 t1.0 16、128 t1.0 2（min=max） | PASS |
| G6 exact_idx set / forced | EXACT_SET_CHECK=1（1024/32/t0.1）：**b64 ok=512 bad=0 forced_missing=0/2048；b128 ok=512 bad=0 forced_missing=0/2048** | PASS |
| G7 finite | 全部 run finite=yes、nonfinite=0（phase 30 的 zero≤4 同級） | PASS |
| G8 safety | 41 個 gated run 全部 reset 26→26、Faulted 802→802、Oops 6→6、zombie 0、healthy 3 | PASS |

小 shape knob 覆蓋：S=128/H=1 t1.0 b64 fused 0.205 ms、b128 0.176 ms（修後）；b64+reblock prep 0.365 + fused 0.217；S=1024/H=32 t0.1：b64 5.45 ms、b128 7.59 ms、b64 rb prep 6.98 + fused 4.71、b128 rb prep 6.69 + fused 6.34、kv=2 staged 7.95 ms；S=1024/H=32 t1.0 b64 7.55 ms（= phase 30 7.545 同級）。

## 4. A/B 大 shape（S=37,740 H=32 D=128）

**設定**：單 process、單 in-order queue、合成資料（driver 的 synth_f32 seed 7/8/9）、timeout 120 s、`REF_ROWS` 只對 1–2 rows 做 dense window 參考（同 phase 30 方法）；VRAM 預算 1.193 GiB（實際 peak ≤415 MiB + 1.19 GiB；xpu-smi 讀 415 MiB 為空閒 baseline 的上界，含 poll 程式 186 MiB）、<24 GiB。

| mode | block_kv req→eff | topk | reblock | kv | finite | relL2 (REF_ROWS=2) | prep ms (med) | fused ms (med) | total ms (med) | xmx/scalar blocks | slots | block_iters | reblock counters | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R2 b64 (anchor) | 64→64 | 0.10 | 0 | 1 | yes | **0.94988** | 10.43 | **569.02–570.18** | 579.27–580.44 | 1,111,273 / 2,647 | 18,880 | 1,113,920 | overlap 18.41%，span 98.2% NK | PASS（rerun 569.0 / 569.0、570.2；stable） |
| b64 | 64→64 | 0.05 | 0 | 1 | yes | **0.96867** | 10.6 / 10.4 | **303.58–305.79** | 313.84–316.35 | 546,092 / 1,428 | 18,880 | 547,520 | overlap 23.88%，span 95.9% | PASS（rerun 305.8） |
| b128 | 128→128 | 0.10 | 0 | 1 | yes | **0.94601** | 6.97 | **824.29** | 831.21 | 545,919 / 1,601 | 18,880 | 547,520 | overlap 24.19%，span 95.9% | PASS（慢） |
| b128 | 128→128 | 0.20 | 0 | 1 | yes | （未量；估 0.93） | 7.01 | **1604.76** | 1611.77 | 1,110,372 / 3,548 | 18,880 | 1,113,920 | — | PASS（慢） |
| b64 + reblock | 64→64 | 0.10 | 1 | 1 | yes | （與 b64 同；小 shape 已驗） | **536.42**（min 464） | 566.17 | **1102.59** | 1,112,239 / 1,681 | 18,880 | 1,113,920 | reblock_on=1，overlap 18.67%，span 97.3%，orig-span 98.2% | PASS（prep 太貴） |
| b128 + reblock | 128→128 | 0.10 | 1 | 1 | yes | — | **540.94**（min 455） | 835.66 | **1376.60** | 545,870 / 1,650 | 18,880 | 547,520 | reblock_on=1，overlap 24.48%，span 95.8%，orig-span 95.8% | PASS（最慢） |
| R6 b64 kv2 staged（regression guard） | 64→64 | 0.10 | 0 | 2 | yes | — | 10.34 | **1646.59** | 1656.93 | 1,111,273 / 2,647 | 18,880 | 1,113,920 | kv_staged=1 | PASS（同 phase 30 R1 1552–1802 級） |
| （對照）p30 build rerun | 64 | 0.10 | — | 1 | yes | 0.94988（p30 log） | 10.32 | **511.93** | 522.25 | 1,111,273 / 2,647 | 18,880 | — | — | 同一 B70 同刻重測 = Phase 30 值 ✓ |

**參考/直方與閘**：所有 run 的 stats ok=1、magic 0x31534158、prep_mode=1；`block_kv_used`/`reblock_on` 對上；exact_cnt min=max（59/29/4/2）；finite=yes、nonfinite=0。**relL2 的合成資料 caveat**：S=37,740 的 relL2 0.95 是**合成隨機資料 sparse 本身**（Phase 25 已說明：sparse-on-random relL2 0.85–0.94）；本階段 b64 t0.10 的 0.94988 與 Phase 30 的 0.94988 **逐位相同**（同一 seed/方法），可作為「同方法比較」的位準。topk 愈低 → relL2 愈高（0.05：0.96867；0.5：0.72；0.2：0.88），**不能用來判定 ≤5e-3 的門檻**（合成資料的 pooled-tail 近似主導了誤差）；block128 與 block64 的 relL2 幾乎相同（t0.5 都 0.721），所以 block128 精度閘的模型 est 4.68e-3 在合成資料上無從驗證。**要驗證 250 ms 路線是否夠精確（relL2(64,0.05) ≤ 5e-3）需要真實重心權重/dense gold，本階段依任務不做。**

**GPU util**：b128 t0.10 期間 xpu-smi GPU Utilization 也到 100%（與 phase 30 的 R1/R2 同），所以 b128 的慢不是「GPU 閒置」而是實質 throughput 下降（SLM 96 KiB → WG 駐留減半 + PV 的 k_chunks 8/16 + P 額外記憶體）。

**與 Phase 25/27/30 的比較**：
- Phase 25 opt（anchor）：1,296 ms total；Phase 27 perf1：1,475 ms total；**Phase 30 R2：512.4 ms fused（522.9 total），topk 0.05：272.7 ms**。
- 本階段 **b64 未開新功能：569 ms fused（580 total），+11%**（同機同刻 p30 build 511.9 ms 對照）；**b64 t0.05：303.6 ms（+11%）**。
- **b128 824 ms（0.10）/1605 ms（0.20）＝比 b64 慢 45%/4.7×**；**reblock 加 prep 536 ms（總 1103）＝比 b64 慢 91%**。
- **結論：沒有任何 cell 打到 250 ms/layer 的目標**；最好的是 b64 t0.05 303.6 ms（合成資料的精度不足以作為真實工作負載的代表）。**建議：維持 Phase 30 的 R2（un-staged 64 KiB + coop，topk 0.10 512 ms）為務實 fallback（dense parity 0.50 s/layer）**；block128/reblock 不設為預設（perf3 的 default 是 block64/un-staged/reblock off，與 phase 30 相同的 R2 設定，只是多 11% 的可疑 overhead）。

## 5. 精度閘與 fallback 驗證

- 閘門：`sparse_effective_block_kv(cfg)`（host+device）→ block_kv=128 只在 `2.675e-3 × (0.10/ratio) × 1.75 ≤ 5e-3` 才放行（ratio ≥ ~0.094）；0.05 自動退回 64。實測 `p35_g_b128_128_1_t010_forcedfallback`（req 128 topk 0.05）→ `effective block_kv=64`、stats `block_kv_used=64`；`p35_g_b128_1024_32_t010` → 128；0.20 → 128。host 單元測試（test_phase33_knobs）5 個 gate check 全 PASS。
- block_kv=128 強制 unstaged：launch 的 `kv_staged = (cfg.kv_mode == 2 && bkv == 64) ? staged_fits : false` → kv=2 + b128 仍走 unstaged（本階段未單獨測 kv2+b128）。`slots_per_wg=2` 需要 staged（bkv=64）。
- dense fallback：`force_dense_fallback`/`topk_ratio<=0`/`NK>65535` → launch 回空 event（不變）。scalar fallback：`-DXPU_SPARSE_FORCE_SCALAR` → use_xmx=false（xmx_blocks=0, scalar_blocks=n）且 relL2 與 xmx 相同。
- SLM：靜態 assert slab = 64/96/128 KiB；launch 的 `slab_bytes`（b64 unstaged 65,536、b128 98,304、staged 131,072、pair 131,072）；runtime 只一個 `local_accessor<unsigned char,1>`（phase 30 incident 的單 slab 紀律保留）。無 >131072 的 launch。
- 98,304 WI cap：`num_wgs = min(kMaxWorkgroups=384, H*NQ)`、`kThreadsPerWG=256` → ≤98,304；reblock apply 用 `kMaxWorkgroups` 的 WG 數（384×256）；plan 用 `min(384, H)` 個 WG；prep 的 kmeans/proxy 同 cap。所有 run 皆在此 cap 內。
- VRAM：預算 1.193 GiB（b128 1.178 GiB、reblock 672 MiB ws）；<24 GiB；未 OOM。

## 6. 事故 / 停止情況

- **0 次 GPU 事故**：41 個 gated run 全部 reset 26→26、Faulted 802→802、oops 6→6、zombie 0、healthy 3、無 timeout（全部 rc 0）、無 segfault、無 OOM、無 SLM overflow。
- **none**（無 engine reset、無 Oops、無 zombie、無 SSH 無反應）。
- **本階段修好但未在 GPU 上發生 crash 的危險**：(i) 第一次 block128 GPU test 若沒修 p_ld 只是數值錯（relL2 0.48），不是 crash；(ii) 第一次 reblock 是 NaN 非 crash；(iii) slab 196,608 B 的 static_assert 會在編譯時擋住（若沒有 static_assert 才會是 SLM OUT_OF_RESOURCES → reset）；
- **非本階段的既有背景**：B70 pid 52844（phase 12 遗留 bash，elapsed 1–13:46:22，每 0.3 s `xpu-smi stats`）仍然在跑；它是 xpu-smi 186 MiB 的佔用者，**非本階段所開/所停**；未動它。另 phase 34 的 `/tmp/xuan-xpu-p33`、`/tmp/p33build` 等也還在（未動）。

## 7. 剩餘工作 / 下一步

1. **決策**：維持 **Phase 30 的 R2（un-staged 64 KiB + coop, block 64）** 為 sparse-attn 預設／fallback；**不**把 block128 / reblock 設為預設（本階段量測：b128 慢 45%、reblock 慢 91%）。perf3 的 default 配置與 R2 相同（block64/unstaged/coop/reblock off），但本階段這條路徑比 phase-30 build 慢 ~11%（b64 569 vs 512）且 source 比較大——**若要採用 perf3，先查清/消除 11% 回歸**（建議下一步：用 `-fsycl -fsycl-device-code-split` 或 SPIR-V 檢查 kernel 的 private memory/register 用量；對照 p30 的 kernel 指令數；試著把 runtime `bkv` 分支改成 compile-time 模板特化：`attn_sparse_fused_xmx_kernel<64>`/`<128>` 讓 bkv 成為常數、`__builtin_assume(bkv==64||bkv==128)`；並移除沒用的額外參數 reblock_on/orig_kb_of 在非 reblock 時的常數化）。
2. **block128 的真正瓶頸**：96 KiB slab（Q16+S32+P16+O32）讓 WG 駐留減半；若要 block128 有希望，需把 S 改成 bf16 或把 P 與 S 重疊／O 放 register（NOTES-IMPL §12.2 提到的 split-K-step / O-in-registers 被 defer）——不是本階段可做；**目前 block128 是迴歸，不要啟用**。
3. **Spark-Reblock**：prep 456–540 ms（bitonic sort 1024 keys 每 head 一個 WG：32 WG 串行）+ apply 重排；fused 只快 0.7%。若要用，需把 plan kernel 改成多 WG/head 或 radix sort、或用更輕量的 bucket 排序（減少 55 個 stage 的 barrier）並只在 heavy-tailed proxy 分佈（真實資料）才啟；隨機資料的 adjacent overlap 18%（與 phase 30 的 9.2% reuse 相符）無利可圖。
4. **precision gate 的真實驗證**：需要真實權重/dense gold（本階段依規定不做）。`relL2(64,0.05) ≤ 5e-3?` 是「250 ms 目標是否已達成」的關鍵；合成隨機資料無法判（relL2 0.7–0.97 由 tail 主導）。下一次有真 weights 時優先量 (64,0.05)、(64,0.10)、(128,0.10)。
5. **audio fast-path / TE / mmap / standalone pipeline**（不在本階段範圍）：仍待後續階段；本階段沒有碰。
6. 清理：`ssh b70 'rm -rf /tmp/xuan-xpu-p35'`（16 MB；本階段**保留**供核對，報告撰寫時未刪；`/tmp/xuan-xpu-p30`/`p33`/`p34` 的舊目錄也未動）。B70 保持開機、GPU idle、owner 容器 healthy、zombie 0。**無 commit**。

## 8. 交付物

- `XPU_PORT_PHASE35.md`（本檔）
- `xpu/phase35/work/xpu-sparse-attn/`（p35 樹 = pristine perf3 + patch）
- `xpu/phase35/patches/p35_perf3_sycl_port_and_fixes.patch`（3 檔 449+/134−）+ `README.md`
- `samples/p35_sparse_perf3/scripts/`：`bench_sparse_p35.cpp`（phase 30 driver + block/reblock knobs + stats3 輸出）、`bench_sparse_p35_dump.cpp`（RB_DUMP 診斷）、`run_gated_p35.sh`、`run_p35.sh`、`p35_layout_probe.cpp`、`poll_xpu.sh`
- `samples/p35_sparse_perf3/logs/b70/`（全部 pre/post/output，127 檔）、`logs/b70_state_end.txt`、`p35_host_tests.txt`、`p35_stats_layout_check.txt`、`icpx_build.log`
