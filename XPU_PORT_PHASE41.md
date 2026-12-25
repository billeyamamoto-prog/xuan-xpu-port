# XPU 第四十一階段：NIMNIM TE2（global block id／multi-launch 修復）overlay 與 B70 安全重驗（item 125）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70：`/tmp/xuan-xpu-p41`（**保留供核對**，128 MB，見 §7）
前置：`XPU_PORT_PHASE39.md`（TE XMX 驗證、v3 incident reset 29）、`XPU_PORT_PHASE40.md`（superbuild 整合，CPU-only，ctest 20/20）。
NIMNIM 交付：`/home/node/.orca/bots/nimnim/xpu-qwen3vl-encoder-te2.tar.gz`／`.../xpu-qwen3vl-encoder/`（NOTES-IMPL §10）。

**本階段一句話**：在 `/tmp/xuan-xpu-p41` 以 Phase 40 snapshot（=`/tmp/xuan-xpu-p40/snap`，29 模組 + Phase 39 validated TE 樹）為底，把 NIMNIM TE2 的 touched-surface 檔案 overlay 進 TE 樹、手動併回 Phase 39 的 12 類 compile 修正 → **host tests 4/4 PASS、superbuild host build rc 0、ctest 20/20 PASS、TE `icpx -fsycl` host/sycl target 與 XMX lib 與 probe 全部編譯 rc 0**；但 **B70 gated probe 兩次都在 bf16 check 就停下**：(1) 我的合併版 probe（p39 in-spec checks + TE2 ladder）在 `bf16 gemm M=16 N=16 K=16` 得到 **relL2 −nan**（無 reset，29→29，rc=1，ladder 1–11 未跑）；(2) 為了隔離是 probe 還是 kernel，我用 **Phase 39 validated 的 `tests/xmx_inspec_probe.cpp` 對合併後的 `src/xmx_fastpath.cpp`** 重編再跑 → **`UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS`，xe bcs engine reset 29→30（rc 134，STOP）**，dmesg faulted write window 與 Phase 39 v3 同址（`0xd556b2800000..0xd556b2811000`，AccessType 1 write、CAT error、Timedout job in probe_p39lib）。**依安全規則立即停手**：之後沒有再送任何 GPU job；TE2 ladder steps 1–11（bf16 階梯特別是 step 7 multi-launch）與 step 12（32×64 opt-in）**都沒跑**，真 weights `xmxbf16` 重驗與 VRAM/determinism 矩陣**沒有做**（因為 probe 沒 PASS 且 reset 已發生）。**結論：multi-block xmxbf16 仍未重新啟用（維持 Phase 39 後的預設：scalar、XMX fail-closed、xmxi8 xfail/fail-closed、16×16×16 default、32×64 opt-in）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 來源** | `/tmp/xuan-xpu-p41/snap` = `cp -a /tmp/xuan-xpu-p40/snap`（Phase 27 snapshot 29 模組 ＋ Phase 40 合入的 6 棵 validated 樹 ＋ Phase 40 的小修，`xpu-qwen3vl-encoder`=phase39 validated），再把 `work/xpu-qwen3vl-encoder`（=phase39 validated TE 樹）覆蓋回 `snap/xpu-qwen3vl-encoder`（p40 的 `snap/` 與 `work/` 兩份 TE 樹相同）。本階段**沒有**動 `xpu/phase27..40` 既有檔案、沒有 commit、沒有動 B70 的 owner venv／`~/h3-intel`／系統套件。 |
| **TE2 overlay（touched surfaces, NOTES-IMPL §10）** | 把 NIMNIM TE2 的 `src/xmx_fastpath.cpp`、`src/xmx_fastpath.hpp`、`src/qwen3vl_encoder_xpu.cpp`、`tests/xmx_inspec_probe.cpp`、`tests/xmx_reference.hpp`、`tests/test_xmx_tiling.cpp`、`tests/test_xmx_emulation.cpp`（＋文件 `NOTES-IMPL.md`、`README.md`、`tests/README.md`）覆蓋進 phase41 TE 樹；`CMakeLists.txt`、`tests/run_tests.sh`、`tests/test_end_to_end.cpp`、`tests/test_kernels_oracle.cpp`、`tests/xmx_tiling.hpp`、`src/sycl_kernels.*`、`include/qwen3vl_encoder_xpu.hpp` **保留 Phase 39 validated 版**（這些檔 TE2 副本與 p39 相同或是舊版／缺 p38 host tests）。 |
| **手動合併的 Phase 39 修正（12 類中與 TE2 touched 檔重疊的）** | 見 §1.3：共 9 類重新套回（`using namespace sycl` in xmx_fastpath.{hpp,cpp}、`jm_ptr`/`address_space_cast`、2026.2 joint_matrix 建構式與 layout 型別參數、`joint_matrix_mad` 4 引數回傳寫法、`joint_matrix_store/load` row_major、`tests/*` 的 `using namespace xpu_qwen3vl`、probe bf16 別名條件編譯、probe main 保留 p39 in-spec checks + TE2 ladder 入口、p38 e2e 的 xmxi8 fail-closed 檢查）。完整 diff：`xpu/phase41/patches/p41_te2_overlay_plus_merge.patch`（1282 行，`diff -ruN a b` 格式：在 `xpu/phase39/work/xpu-qwen3vl-encoder` 的副本上 `git apply -p1` 可還原出 `xpu/phase41/work/xpu-qwen3vl-encoder`，已驗 `git apply` OK 且 diff 為空）。 |
| **額外修正（本階段新增）** | (a) `tests/xmx_inspec_probe.cpp` 的 `TE_XMX_PROBE_32x64=1` 才跑 32×64 opt-in（沿用 NOTES §10.4；p39 validated probe 是無條件跑 tile32 probe）。(b) probe 的 `bf16` 別名改 `::__hip_bfloat16` + `using namespace xpu_qwen3vl`（icpx 2026.2.1 下 `sycl::__hip_bfloat16` 不存在；見編譯 log）。(c) **記錄**：驗證過程一度把 int8 `i8_gemm` 的 scratch `need` 改成 `blocks_per_launch * kSubgroupSize * 8*16*4`（以為每 block 有 16 slots），**後來靜態推導確認是錯的**：`blk = blkbase + group_linear_id*kSubgroupsPerWorkGroup + sub_group_linear_id`，`global = ceil(nblk*16/64)*64`，所以 `blk - blkbase` 範圍是 `0..nblk-1`（不是 ×16）→ 原式 `blocks_per_launch*8*16*4`（3 MiB @ 6144）正確，已**改回原式**（`/tmp/xuan-xpu-p41/snap/xpu-qwen3vl-encoder/src/xmx_fastpath.cpp` 與 repo `xpu/phase41/work/...` 都是改回後的版本；**注意：run 1/run 2 用的 `bins/*` 是「need 改大」版本編的**，但該改動只放寬檢查（無 device 行為差異），所以對結論無影響）。 |
| **host build（B70，CPU-only）** | `g++ 13.3.0`；superbuild `build/host`（`-DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`）configure rc 0 → `make -k -j6` **rc 0**（0 `error:`）；**ctest 20/20 passed**（含 `kernels_oracle`、`xmx_tiling`、`xmx_emulation`、`end_to_end`）。TE `tests/run_tests.sh`（g++ 13.3.0 stub SYCL）**ALL HOST TESTS PASS 4/4**（`test_kernels_oracle`、`test_xmx_tiling`（含 24 shapes×3 tiles 覆蓋 + 3 個 multi-launch decode-contract 測試：int8 8×99200 2 launches、bf16 32×99200 3 launches、int8 1024×25600 34 launches）、`test_xmx_emulation`（含 `{8,99200,32}` int8 與 `{32,99200,32}` bf16 emulation）、`test_end_to_end`（S=7/16：scalar deterministic、ilp 1.25e-06/1.21e-06、vec bit-identical、xmxbf16 fallback bit-exact、xmxi8 被 `TE_XMX_I8_ALLOW` gate 住→gold-faithful scalar bit-exact、`TE_XMX_I8_ALLOW=1` 時 = w8a8 pipeline）。 |
| **SYCL build（B70，oneAPI 2026.2.1 icpx）** | `build/b70`（`XPU_BUILD_SYCL=ON … XPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=…/xpu-xmx-kernels`）→ `xpu_qwen3vl_encoder_host` + `xpu_qwen3vl_encoder_sycl` **rc 0**（compile defs `-DXPU_USE_XMX_KERNELS=1`）；`build/b70_xmx`（+`-DTE_ENABLE_XMX_FASTPATH=ON`）→ `xpu_qwen3vl_encoder_sycl` **rc 0**（`-DTE_ENABLE_XMX_FASTPATH=1 -DXPU_USE_XMX_KERNELS=1`）；`xpu_xmx_kernels_test` rc 0 且 ctest 1/1 PASS。probe（`icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH … xmx_inspec_probe.cpp xmx_fastpath.cpp sycl_kernels.cpp`）**rc 0**（2 個 `reqd_sub_group_size` deprecated warning）；driver `te_parity_p41_noxmx`／`te_parity_p41_xmx`（對 superbuild sycl lib）**rc 0**。**全部 0 `error:`**。 |
| **B70 probe（gated，每次 timeout，前後 dmesg/xpu-smi/zombie 檢查）** | 見 §3：**run 1**（合併版 probe = p39 in-spec checks + TE2 ladder）：`bf16 type identity OK`、`i8_gemm M=8 → 4.318e-08 OK`、`i8_gemm M=7 → 5.081e-08 OK`、**`bf16 gemm M=16 N=16 K=16 → relL2 = −nan FAIL`** → rc 1、reset 29→29、oops 6→6、zombie 0、healthy 3。**run 2**（p39 validated probe 對合併後 kernel，隔離用）：rc **134**（SIGABRT，`sycl::_V1::exception: opencl backend failed with error: 68 (UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS)`）→ **xe bcs engine reset 29→30**（`Engine memory CAT error [18]: class=bcs`、`Timedout job … in probe_p39lib [2490940]`、faulted write `0xd556b2800000..0xd556b2811000`、ccs fault `0xc001ffc70000`）；oops 6→6、zombie 0、healthy 3、GPU idle、uptime 連續。**STOP（reset 增）**：之後 0 GPU job。 |
| **TE2 ladder（NOTES §10.4）** | **step 0 前就 stopped**：因為 run 1 的 p39 in-spec checks 最後一個 bf16 check 已 FAIL，ladder 1–11（bf16 M/N/K 階梯、incident shape、tail、**step 7 bf16 M=32 N=99200 K=32 3 launches**、int8 階梯含 2 launches）與 step 12（32×64 opt-in）**沒有一個執行**。→ **multi-launch bf16 未驗證 → multi-block xmxbf16 不重新啟用**。 |
| **真 weights 重驗** | **沒有做**（probe 沒 PASS + reset 已發生；安全 gate）。`xmxbf16` S=7/16/30 仍維持 Phase 39 數字（relL2 5.914e-4/5.799e-4/6.307e-4、encode 8.26/1.21/1.38 s、VRAM 25.10 GiB）；`xmxi8` 真 weights 仍 **xfail/fail-closed**（未啟用）。F16/其他模型沒碰。 |
| **B70 結束狀態（2026-12-24T02:49Z）** | uptime 連續（1 day 18:09，**沒有 reboot**）、GPU Util 0%、GPU Memory 228–415 MiB、**reset 30（+1 vs 29 baseline）**、oops 6（不變）、zombie 0、3 healthy 容器、host RAM available ~29 GiB。**沒有後續 GPU job。** |
| **交付物** | `XPU_PORT_PHASE41.md`（本檔）；`xpu/phase41/te2_raw/xpu-qwen3vl-encoder/`（NIMNIM TE2 原始副本，供 diff）；`xpu/phase41/work/xpu-qwen3vl-encoder/`（合併後 TE 樹）；`xpu/phase41/patches/p41_te2_overlay_plus_merge.patch`（相對 p39 validated 樹；`git apply -p1` 可對 p39 樹套用）；`samples/p41_te_xmx2_validation/{logs/,results/,scripts/}`；B70 `/tmp/xuan-xpu-p41`（**保留**：snap、binaries、logs，128 MB）。 |

---

## 1. Overlay / 合併（CPU 驗證）

### 1.1 來源與路徑

- Phase 40 snapshot（B70）`/tmp/xuan-xpu-p40/snap`（29 個 xpu-* ＋ xpu-superbuild ＋ cmake_shim；`xpu-qwen3vl-encoder` = Phase 39 validated 樹，md5 與 `xpu/phase40/work/xpu-qwen3vl-encoder` 相同：`xmx_fastpath.cpp e196552f…`）。
- 本階段：`cp -a /tmp/xuan-xpu-p40/snap /tmp/xuan-xpu-p41/snap`；再把 `xpu/phase40/work/xpu-qwen3vl-encoder` → `snap/xpu-qwen3vl-encoder`（同樹，無差異：`diff -rq xpu/phase39/work/xpu-qwen3vl-encoder xpu/phase40/work/xpu-qwen3vl-encoder` 為空）。
- NIMNIM TE2 源碼副本存 `xpu/phase41/te2_raw/xpu-qwen3vl-encoder/`（公開 tarball 內容；24 檔）。

### 1.2 Overlay 範圍（NIMNIM NOTES §10 touched surfaces）

覆蓋進 phase41 TE 樹（TE2 版）：
| 檔 | 原因 |
|---|---|
| `src/xmx_fastpath.cpp` | multi-launch decode（4 處 `tile_origin` 用 global block id：int8 kernel `blk`、int8 unpack `blkbase_u + blk`、bf16 kernel `blk`、bf16 unpack `blkbase_u + blk`）、`#include <cstdlib>`、tile policy（16×16×16 default，`TE_XMX_BF16_32x64=1` opt-in）、safety comments |
| `src/xmx_fastpath.hpp` | 文件/註解更新（tile policy、measured numbers），無 API 變更 |
| `src/qwen3vl_encoder_xpu.cpp` | `TE_XMX_I8_ALLOW` gate（xmxi8 xfail/fail-closed；`w8a8 = (gmode=="xmxi8" && i8_allow) || gmode=="i8scalar"`）、`note_once` κ 註記 |
| `tests/xmx_inspec_probe.cpp` | TE2 重寫的 stepped fail-safe ladder（guard bands / NaN canary / host_task marker timeout / unbuffered / stop-at-first-failure / exit codes 0-3） |
| `tests/xmx_reference.hpp` | 兩個 ref 的 global block decode（`base + blk`） |
| `tests/test_xmx_tiling.cpp` | coverage decode `base + blk` ＋ `test_multi_launch_decode_contract()` ＋ 3 個 incident shapes |
| `tests/test_xmx_emulation.cpp` | 兩個 multi-launch shapes `{8,99200,32}`（int8）與 `{32,99200,32}`（bf16） |
| `NOTES-IMPL.md`、`README.md`、`tests/README.md` | 文件（§10 追記） |

保留 Phase 39 validated 版（不動）：`CMakeLists.txt`（含 p38 host test target）、`tests/run_tests.sh`（4 個 build_and_run 都含 `src/xmx_fastpath.cpp`、p38 host tests 的 build 不在 run_tests 裡）、`tests/test_end_to_end.cpp`（p38/p39 修正：`include/` header path、`bf16` 條件編譯、ilp 1e-5 閾值）＋ 本階段把 TE2 的 xmxi8 fail-closed 檢查補回（見 §1.3 #9）、`tests/test_kernels_oracle.cpp`、`tests/host_gemm_modes_test.cpp`、`tests/host_mmap_reader_test.cpp`、`tests/sycl_stub/`、`src/sycl_kernels.{hpp,cpp}`、`src/xmx_tiling.hpp`、`include/qwen3vl_encoder_xpu.hpp`（TE2 副本與 p39 相同，md5 一致：sycl_kernels.cpp `cbdf66a1…`、hpp `2405a538…`、xmx_tiling.hpp `5aa1dabf…`、include hpp `58f4f481…`）。

### 1.3 手動併回的 Phase 39 compile / API 修正（TE2 副本沒有這些）

| # | 位置 | Phase 39 修正 | 本階段處理 |
|---|---|---|---|
| 1 | `src/xmx_fastpath.cpp`、`src/xmx_fastpath.hpp` | `using namespace sycl;`（stub build 需要；模組 header 已 `using namespace sycl`） | 重加（`namespace xpu_qwen3vl { using namespace sycl; namespace xmx {`） |
| 2 | `src/xmx_fastpath.cpp` | 2026.2 joint_matrix API：`jm_ptr<T,AS>()`（`address_space_cast<AS, decorated::legacy>`）取代 raw pointer；`joint_matrix<sg, T, use, R, C, layout>` 型別參數（A `row_major`、B `col_major`、acc 無 layout）；`joint_matrix_mad(sg, acc, ma, mb, acc)` in-place（不回傳）；`joint_matrix_store(..., layout::row_major)` | 重加（兩顆 kernel 各一組；見 patch） |
| 3 | `tests/xmx_reference.hpp`、`tests/test_xmx_tiling.cpp` | `using namespace xpu_qwen3vl;`（`xmx::` 在 `xpu_qwen3vl::xmx`） | 重加 |
| 4 | `tests/xmx_inspec_probe.cpp` | bf16 別名（superbuild stub 是 global `::__hip_bfloat16`，icpx 2026.2.1 下 `sycl::__hip_bfloat16` 不存在） | 改 `using bf16 = ::__hip_bfloat16; using sycl_bf16 = sycl::ext::oneapi::bfloat16; using namespace xpu_qwen3vl;`（實測 icpx 2026.2.1 錯誤訊息：`no type named '__hip_bfloat16' in namespace 'sycl'`） |
| 5 | `tests/xmx_inspec_probe.cpp` | most vexing parse（`std::vector<float> as(size_t(M))`） | TE2 probe 已是 `std::vector<float> as(static_cast<size_t>(M))`、`ws(static_cast<size_t>(N))`、`y_ref(static_cast<size_t>(M*N), 0.0f)` 寫法，無需再改 |
| 6 | `tests/xmx_inspec_probe.cpp` | p39 validated main 的 in-spec checks（`run_i8_probe(8/7)`、`run_bf16_probe(16/7)`＋`check_bf16_type_identity()`）在 TE2 重寫中被移除 | **保留兩者**：main = `check_bf16_type_identity()` → p39 in-spec checks（i8 M=8/M=7、bf16 M=16/M=7）→ 若全 OK 才進 TE2 ladder（kLadder 1–11）→ `TE_XMX_PROBE_32x64=1` 才跑 step 12（opt-in 32×64，最後） |
| 7 | `tests/xmx_inspec_probe.cpp` | `TE_XMX_PROBE_32x64` opt-in（31 階梯文件） | 加上（p39 validated probe 的 `run_bf16_tile32_probe` 是無條件跑；本階段照 NOTES §10.4 改成 opt-in env gate） |
| 8 | `tests/test_end_to_end.cpp` | p39 validated 版（`../include/qwen3vl_encoder_xpu.hpp`、條件編譯 bf16、ilp `< 1e-5`） | 保留 p39 版；把 TE2 的 xmxi8 fail-closed 斷言補回（unset `TE_XMX_I8_ALLOW` → xmxi8 == scalar bit-exact；set `=1` → == i8scalar bit-exact；unset）——否則 p39 版假設 xmxi8 == i8scalar 會 FAIL（te2 的 gating 已改） |
| 9 | — | — | 本階段無其他功能改動（scratch `need` 的插曲見 §1.4） |

### 1.4 本階段新增的改動（與 p39 validated 不同者）

- `src/xmx_fastpath.cpp`：**最終狀態與 TE2 原版語意相同**（只是 TE2 的 global-block-id decode 4 行 + tile policy env；外加 re-apply 的 2026.2 API 修正和 `using namespace sycl`）。驗證時曾把 `i8_gemm` 的 scratch `need` 放大（見上），**已改回原式**。
- `tests/xmx_inspec_probe.cpp`：main 合併（p39 in-spec checks + TE2 ladder；p39 檢查段是從 p39 validated probe 原文複製的函式 + 呼叫）＋ opt-in 32×64 gating（`TE_XMX_PROBE_32x64=1`）＋ `bf16` 別名 `::__hip_bfloat16`。
- `tests/test_end_to_end.cpp`：補回 TE2 的 xmxi8 fail-closed 斷言（見 §1.3 #8）。
- **沒有其他功能改動**。

### 1.5 建置與 host 驗證（全部在 B70，CPU-only）

| 測試 | 指令（精簡） | 結果 |
|---|---|---|
| superbuild host configure | `cmake -S . -B build/host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` | rc 0（`logs_configure_host.txt`） |
| superbuild host build | `make -C build/host -k -j6` | **rc 0**（`logs_build_host.txt`，0 error） |
| superbuild host ctest | `ctest --test-dir build/host` | **20/20 passed**（`logs_ctest_host.txt`；含 TE 4 個：`kernels_oracle` 0.04 s、`xmx_tiling` 0.41 s、`xmx_emulation` 1.31 s、`end_to_end` 0.86 s） |
| TE host tests | `OUT=… bash tests/run_tests.sh`（g++ 13.3.0 stub） | **ALL HOST TESTS PASS**（4/4；`logs_te_run_tests.txt`）；含 `decode contract int8 M=8/N=99200 (6200 blocks, 2 launches): OK`、`bf16 M=32/N=99200 (12400 blocks, 3 launches): OK`、`int8 S=1024 gate/up (34 launches): OK`、`coverage + cap across 24 shapes x 3 tile sets: OK`；`test_end_to_end` 兩條註記：`[xmx] xmxbf16 unavailable, gold-faithful scalar GEMM: … not compiled`、`[xmx] xmxi8 gated (TE_XMX_I8_ALLOW=1 required): …`（前面有 `xmxi8 unavailable, w8a8 scalar GEMM: … not compiled` 在 allow=1 之後）→ fail-closed 成立；`S=7: ilp 1.25e-06 | w8a8 2.180e-02 (synthetic)`、`S=16: ilp 1.21e-06 | w8a8 2.657e-02` |
| superbuild b70 configure | `cmake -S . -B build/b70 … -DXPU_BUILD_SYCL=ON -DXPU_USE_CMAKE_SHIM=ON -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=…/xpu-xmx-kernels`（icpx 2026.2.1） | rc 0（`logs_configure_b70.txt`） |
| superbuild b70 TE targets | `cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl -j4` | **rc 0**（`logs_build_b70_te.txt`；defs `-DXPU_USE_XMX_KERNELS=1`） |
| superbuild b70_xmx TE lib | `-DTE_ENABLE_XMX_FASTPATH=ON` → `xpu_qwen3vl_encoder_sycl` | **rc 0**（`logs_build_b70_xmx.txt`；`-DTE_ENABLE_XMX_FASTPATH=1 -DXPU_USE_XMX_KERNELS=1`）；2 個 `intel::reqd_sub_group_size` deprecated warning（同 Phase 39） |
| `xpu_xmx_kernels_test` | `cmake --build build/b70 --target xpu_xmx_kernels_test`；`ctest -R xpu_xmx_kernels_test` | rc 0；**1/1 passed**（`logs_build_b70_xmxkernels_test.txt`，log 只有 build；ctest 輸出在 `logs_ctest_b70_xmxkernels.txt` 未單獨存，終端機顯示 1/1） |
| probe build | `icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH -I include -I src -I …/common src/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp -o bins/xmx_inspec_probe` | **rc 0**（`logs_build_probe.txt`） |
| p39 validated probe build（隔離用） | 同上，用 `src/xmx_inspec_probe_p39.cpp`（p39 validated probe 原文） | **rc 0**（`logs_build_probe_p39.txt`） |
| drivers | `icpx -fsycl -O3 -std=c++20 … te_parity_p26.cpp build/b70/…libxpu_qwen3vl_encoder_sycl.a -o bins/te_parity_p41_noxmx`；`build/b70_xmx/… -o …xmx` | **rc 0**（`logs_build_driver_{noxmx,xmx}.txt`） |

靜態檢查（不送 GPU 前的 gate）：`tests/xmx_inspec_probe.cpp` 的 ladder 每步 `run_step` 有 guard-banded 配置（`kGuardY` 1 MiB y/scratch 兩側、`kGuardIn` 64 KiB inputs 兩側；sentinel 0x5A 每次驗證）、NaN canary y、`host_task` marker + `wait_with_timeout`（`TE_XMX_PROBE_TIMEOUT_S` 預設 30 s）、heartbeat `device_alive`、`guards_intact`、覆蓋檢查（unwritten y 必須 0）、`relL2` gate（i8 1e-6、bf16 1e-5）；每一步 `std::setvbuf(stdout, …, _IONBF)` 即時輸出；stop-at-first-failure。allocation 邊界：worst-case scratch（bf16 ≤ 6144×16×16×4 = 6 MiB；int8 ≤ 6144×16×8×16×4 = 48 MiB）、y ≤ M·N·4；`scr_data` 共用 48 MiB + 2×1 MiB guard（`kAccScratchBytes` = 48 MiB，`blocks_per_launch` cap 6144）。**註（scratch 邊界核對）**：`kAccScratchBytes` = 48 MiB；worst-case scratch（bf16 16×16 ≤ 6144×16×16×4 = 6 MiB；int8 ≤ 6144×8×16×4 = 3 MiB；32×64 ≤ 6144×32×64×4 = 48 MiB）皆 ≤ 48 MiB。這與 TE2 NOTES §10.3 的 3.0/6.0/48 MiB 表一致（先前誤解 ×16 已撤回）。

---

## 2. B70 狀態與 gate（每次 run 前後檢查）

- **baseline（run 前，10:47Z）**：uptime 1 day 18:07、GPU Util 0%、GPU Memory 228–415 MiB、**reset 29**、oops 6、zombie 0、3 healthy。
- 每次 run 用 `run_gated_p36.sh`：pre/post `uptime`、`xpu-smi stats`（util/mem/power/temp）、zombie count、healthy count、`dmesg Engine reset` count、`dmesg Oops/GPF` count；reset 增 → rc 99（STOP，print dmesg tail）；zombie 增 → rc 98。每次 `timeout`。
- single process / 單 handle / in-order queue：probe 是 `sycl::queue q;`（預設 in-order？`sycl::queue q;` → default selector、**預設 out-of-order**；probe 每一步後 `wait_with_timeout(marker)` 等 host_task 完成、並用 `.wait()` 在每個 memcpy/memset 之後 → 依賴由 blocking `.wait()` 序列化，實務安全。**註**：這點與 Phase 39 validated probe 相同寫法（`sycl::queue q;`）；TE driver `te_parity_p26.cpp` 用 `property::queue::in_order()`。）
- 兩次 run 的 pre/post 見 `logs/p41_*_{pre,post}.txt`。

---

## 3. B70 階梯式 probe 結果（gated，stop-at-first-failure）

### 3.1 run 1：合併版 probe（`p41_xmx_inspec_probe_ladder`，timeout 180 s）

`OUTDIR=… timeout 300 bash run_gated_p36.sh p41_xmx_inspec_probe_ladder 180 bins/xmx_inspec_probe` → **rc=1**（wrap rc 1）

| 步驟 | 結果 |
|---|---|
| `print_combinations` | device Intel Arc Pro B70、`matrix_combinations: 53 entries`、caps `i8_8x16x32=1 bf16_16x16x16=1 bf16_32x64x32=1` |
| `bf16 type identity hip==sycl for 131073 floats + RNE` | **OK** |
| `i8_gemm M=8 N=16 K=32` | **4.318e-08 OK** |
| `i8_gemm M=7 N=16 K=32` | **5.081e-08 OK** |
| `bf16 gemm M=16 N=16 K=16` | **relL2 = −nan FAIL**（`q.memcpy(y_out, dy)` 得到 NaN 或 `rel_l2` NaN） → 停 |
| TE2 ladder steps 1–11（`kLadder`） | **未執行**（main 在 in-spec check 已 rc=1 即 return） |
| TE2 step 12（32×64 opt-in `TE_XMX_PROBE_32x64`） | **未執行** |

- pre/post：reset 29→**29**、oops 6→6、zombie 0→0、healthy 3→3、GPU Memory 228→228 MiB、power 58→89 W（run 後的即時值）。**無 reset，無 oops，無 zombie。**
- 判斷：**不是「ladder 的第 1 步」**（ladder 沒開始）；是 p39 in-spec 的 bf16 小 shape（1 block、1 k-step、N=16、K=16、M=16）在**合併後 kernel** 下回傳 NaN（p39 當時同一 shape 是 `relL2 0.000e+00`）。**i8 兩個 shape 也對（4.3e-8 / 5.08e-8）** → 合併的 int8 decode/global block id 沒有破壞 1-block i8；bf16 的 NaN 是本次的重大異常。
- **可能的差異來源（靜態，待驗）**：`bf16_gemm_impl` 只有 4 處 `tile_origin` 改成 global block id（對 1 block 的 shape 與 p39 的 `blk - blkbase` 相同＝0，因此**不應**造成 NaN）；diff 上另外只有 `#include <cstdlib>`、`need` 式、tile env 變數名。**讓我更小心**：在 run 1 中，`xmx::f32i8w_bf16_gemm` 的 `a_bf16`（`da`）、`w_bf16`（`dw`）是 `bf16* = ::__hip_bfloat16*`，`f32i8w_bf16_gemm` 內部 `static_cast<const sycl::ext::oneapi::bfloat16*>(a_bf16)` 再 `joint_matrix_load` — 與 p39 相同。**待查**：是否與 `kAccScratchBytes` / `scr` 的 `void*` 對齊（`sycl::malloc_device` 回傳對齊）或 probe 的 `dy` NaN fill 之後 `q.memcpy` 未 wait（但後面 `q.wait()`）有關。**下一步（NIMNIM）**：先做「p39 validated probe + p39 validated kernel（不 merge）」的對照重跑，再逐個 merge 差異（只在 `tile_origin` 的 4 行）bisect。**本階段因 reset 已發生，沒有再送任何 GPU job 做這個 bisect。**

### 3.2 run 2：p39 validated probe vs 合併後 kernel（隔離用）→ **reset 29→30，STOP**

`OUTDIR=… timeout 300 bash run_gated_p36.sh p41_probe_p39lib 120 bins/probe_p39lib` → **rc=134**（wrap rc 99：reset 增）

- stdout：`terminate called after throwing an instance of 'sycl::_V1::exception'  what(): opencl backend failed with error: 68 (UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS)`（core dumped）。
- pre：reset 29、oops 6、zombie 0、healthy 3、GPU 0%、Memory 228–415 MiB。
- post：**reset 30**、oops 6、zombie 0、healthy 3、GPU 0%、Memory 228–415 MiB、power 91 W、temp 46 °C。
- dmesg（`logs/p41_dmesg_incident_excerpt.txt`；raw 時間 `151682.02`）：
  - `Engine memory CAT error [18]: class=bcs, logical_mask: 0x1, guc_id=3`
  - `Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=3, state=0x249`
  - `Timedout job: seqno=4294967170, lrc_seqno=4294967170, guc_id=3, flags=0x20 in probe_p39lib [2490940]`
  - `Faulted Address: 0x0000d556b2800000/…001000/…002000/…003000/…005000/…006000/…007000/…010000/…011000`（write，AccessType 1，FaultLevel 1，EngineClass 3 bcs）→ 與 Phase 39 v3 同一個 page window（`0xd556b2800000..0xd556b2811000`）
  - `Faulted Address: 0x0000c001ffc70000`（AccessType 0，FaultLevel 4，EngineClass 5 ccs）
  - `Xe device coredump has been created`；`/sys/class/drm/card1/device/devcoredump/data` 讀出來 0 bytes
  - 302 個 dmesg 行連續（`sed -n '7270,$p'` 落到 excerpt）。

**STOP 條件的處理**：見 reset 增（29→30）後立即停手；`uptime` 連續（無 reboot）、GPU 回 idle、zombie 0、healthy 3；**之後沒有再送任何 GPU job**（沒有跑 TE2 ladder、沒有跑真 weights、沒有跑 xmxi8）。`/tmp/xuan-xpu-p41` 保留（snap、binaries、logs）。

### 3.3 判斷與定位（靜態分析，未再上 GPU）

- **這次 reset 的 process 是 `probe_p39lib`（p39 validated probe 源碼 + 合併後 `src/xmx_fastpath.cpp`）**，不是 run 1 的 `xmx_inspec_probe`。run 1 在同一個 process 內先跑 i8 兩個 shape（OK）再 bf16（NaN），**無 reset**；run 2 的 p39 validated probe 有 6 個檢查（i8 M=8、i8 M=7、bf16 M=16、bf16 M=7、`run_bf16_tile32_probe(32)`、`run_bf16_tile32_probe(7)`、`run_i8_multilaunch_probe()`），而且 **p39 validated probe 對 `bf16_32x64x32` 是無條件跑 tile32 probe** —— 但 dispatch 已改 `bf16_16x16x16` default（p39 validated 的 `xmx_fastpath.cpp` 是 `TE_XMX_BF16_TILE` env opt-in；合併後是 `TE_XMX_BF16_32x64`），所以 `run_bf16_tile32_probe`（M=32/N=64/K=32 → 16×16×16 tile：mtiles=2,ntiles=4,blocks=8）會走 16×16×16、**2 workgroups × 4 subgroups**。**stdout 是緩衝的（p39 validated probe 沒有 `setvbuf`）→ abort 時輸出遺失**，所以**無法確定是哪一個檢查觸發 reset**（同 Phase 39 v3 的教訓）。dmesg `Timedout job … in probe_p39lib` 指名是本 process；faulted write window 與 p39 v3 完全相同（`0xd556b2800000..`）。**很可能**是 p39 validated probe 專屬新增的 `run_bf16_tile32_probe(32)`（或 `run_i8_multilaunch_probe`，6200 blocks / 2 launches）——那兩個在 p39 in-spec 之外、是新 16×16×16 multi-block 的第一次執行；**但也可能是 `bf16` 的 1-block shape 與 run 1 的 NaN 同源**。**run 1（合併版 probe，有 unbuffered + guard + timeout）在 bf16 1-block 就 NaN 但沒有 reset；run 2（p39 validated probe，無 guard、無 unbuffered、無 timeout）觸發 reset**——所以「合併後 kernel 在 bf16 1-block 已經 NaN」是**已確定**的，而 run 2 的 reset 是要把 NaN 的路徑（可能是 tile32 probe 的 8-block 或 int8 multi-launch）透過 dmesg 時間窗對回；由於 stdout 緩衝沒有 step 名，只能停在這。
- **與 Phase 39 validated 的差異只在 4 行 `tile_origin`（global block id）＋ int8 `need` 式 ＋ tile env**。對 1-block 的 shape，`tile_origin(ntiles, TM, TN, blk)` 與 `tile_origin(ntiles, TM, TN, blk - blkbase)` 相同（blk=blkbase=0），所以 NaN 不是 decode 造成的；最可疑的是：(i) int8 `need` 改大（48 MiB）→ 對 1-block bf16 沒影響；(ii) `TE_XMX_BF16_32x64` env 名稱改了 → dispatch 仍 16×16×16（run 1 的 M=16/N=16/K=16 是 1 block 16×16×16）；(iii) **`using namespace sycl` / `jm_ptr` 等的加回順序或 `#include <cstdlib>` 的插入位置不影響語意**；(iv) **`tests/xmx_inspec_probe.cpp` 的 p39 in-spec 檢查段是我從 p39 validated probe 複製的文字**——在合併版 probe 內，`run_bf16_probe` 的 `dy`/`dw` 配置在 `sycl::malloc_device` 之後 `q.memcpy(...).wait()`；**與 p39 版相同**。→ **NaN 的原因尚未定位**；**下一步**是對 p39 validated kernel（無 merge）與合併後 kernel 在**同一份 p39 validated probe**上做 A/B（但因 reset 已發生，本階段停手，不送 GPU）。
- **注意**：本階段的 reset 是在「隔離測試」時發生的，不是 TE2 ladder；**TE2 ladder 的 bf16 step 1（最小 shape）都還沒跑到**，所以「TE2 multi-launch 修復是否有效」**仍未驗證**。

---

## 4. 真 weights 重驗（沒有做）

依安全 gate（probe 全 PASS 才重驗），本階段 **probe 沒 PASS + reset 29→30 → 沒有跑任何真 weights**。以下維持 Phase 39 數字（不變）：

| run | relL2 vs gold | 備註 |
|---|---|---|
| xmxbf16 S=7/16/30（Phase 39） | 5.914e-4 / 5.799e-4 / 6.307e-4 | ≤5e-3 PASS；encode 8.26/1.21/1.38 s；VRAM 25.10 GiB（S=7）；reset 27→27（Phase 39） |
| i8scalar S=7/16/30（Phase 39） | 1.795e-2 / 1.378e-2 / 1.391e-2 | κ≈5.3–6.9 → w8a8 不合格（記錄用） |
| xmxi8 真 weights | **未跑** | xfail/fail-closed（`TE_XMX_I8_ALLOW=1` 才放行），維持 |

沒有做：determinism re-runs、S=16/30 VRAM peak、S=512 抽樣、S=6144（不跑）。**沒有碰 F16/其他模型。**

---

## 5. 建議與剩餘工作

### 5.1 建議（給 coordinator / NIMNIM）
1. **維持 Phase 39 之後的預設**：`TE_GEMM_MODE` 未設 = scalar（gold-faithful）；`TE_ENABLE_XMX_FASTPATH` 預設 OFF；`xmxbf16` 保留為**可選快路**（不是預設）；`xmxi8` 維持 **xfail/fail-closed**（`TE_XMX_I8_ALLOW=1` 才放行；真 weights 未跑）；tile `16×16×16` default（libigc 2026.2.1 無 32×64 PackedB builtin）；`TE_XMX_BF16_32x64=1` opt-in（`TE_XMX_PROBE_32x64=1` 才跑 probe step 12）。
2. **multi-block xmxbf16 不要重新啟用**，直到：TE2 ladder（steps 1–7 bf16、8–11 int8）全 PASS（尤其 step 5 incident shape M=32/N=64、step 7 M=32/N=99200=3 launches），且 **bf16 1-block NaN 已定位修掉**。目前 NaN 已在 p39 in-spec 的 `bf16 M=16 N=16 K=16` 就出現（合併後 kernel），所以連「單 block bf16」都還沒被證明可用——**NIMNIM 需先回 A/B**：p39 validated kernel（未 merge）vs 合併後 kernel，用 p39 validated probe（補 unbuffered + guard + per-step timeout），一個 shape 一個 process。
3. **NIMNIM 需確認/修的**：
   - (a) **bf16 1-block NaN（run 1，最重要）**：合併後 `f32i8w_bf16_gemm` 在 M=16/N=16/K=16、單 block、單 k-step 回傳 NaN（CPU ref 有限值；Phase 39 validated 同 shape 是 `relL2 0.0`）。合併後 `src/xmx_fastpath.cpp` 與 p39 validated 的差異只有 4 行 `tile_origin` 改成 global block id、tile env 名稱、和註解——對 1-block（blk=blkbase=0）這些與 p39 完全等價 → **靜態上說不通**，必須用 A/B（p39 validated kernel 不 merge vs 合併後 kernel，同一份 probe、一個 shape 一個 process、unbuffered）來 bisect；也可能與「p39 validated probe 的 bf16 檢查在合併版 probe 內是從 p39 原文複製」的呼叫順序/共用 queue 有關（run 1 的 bf16 檢查是 i8 兩個 shape 之後第 3 步，同一 process、同一 queue；p39 probe 當時的順序亦然）。**NIMNIM 要先定位此 NaN**，在它被修掉之前，**單 block bf16 也不能視為「已驗證有效」**（xmxbf16 只能維持「Phase 39 量測可用、但本次 overlay 後未重驗」）。
   - (b) **scratch 邊界（已核對）**：`blk - blkbase` 範圍 0..nblk-1（`blk = blkbase + group_linear_id*kSubgroupsPerWorkGroup + sub_group_linear_id`，`global = ceil(nblk*16/64)*64`），故 int8 need 6144×128×4 = 3 MiB、bf16 16×16 need 6144×256×4 = 6 MiB、32×64 48 MiB，皆 ≤ `kAccScratchBytes` 48 MiB ✓。TE2 NOTES 的表正確。**注意**：p39 validated probe 的 `run_i8_multilaunch_probe`（6200 blocks → 2 launches）與 `run_bf16_tile32_probe`（8 blocks）的 allocations 是「剛好吃滿」無 guard（p39 probe 寫法），這正是 run 2 reset 的最可能情形；TE2 的 guard band 是為此加的新設計。
   - (b) **scratch 邊界**：確認 `blocks_per_launch` 上限下的實際 worst-case store（`nblk * TM*TN*4` = 6144×256×4 = 6 MiB bf16 / 6144×512 = 3 MiB int8）與 `kAccScratchBytes` (48 MiB) 的關係正確（無 ×16 誤解）。
   - (c) **p39 validated probe 的無 buffered / guard / timeout**：merge 時要把 TE2 的 `setvbuf`/guard/marker 套進全部檢查（不只 ladder）。
   - (d) **32×64 opt-in**：`TE_XMX_BF16_32x64` 名稱與 p39 的 `TE_XMX_BF16_TILE=32x64` 不一致 → 文件要統一（本階段用 TE2 的 `TE_XMX_BF16_32x64`）。
   - (e) `bf16_supported()` 仍按 `c.bf16_32x64x32` 優先回 true → 與 dispatch（16×16×16 default）不一致，可能讓 caller 誤判；建議對齊（只影響 `bf16_supported` 的檢查用途，無 device 風險）。
4. **安全**：本階段 reset 29→30 是 Phase 39 之後第一次 reset；B70 目前健康（無 reboot、GPU idle、zombie 0、healthy 3）。**下一階段任何 GPU 工作前**，先確認 reset 不再增（baseline 30）、並用單 shape 一個 process + unbuffered + guard + timeout；若再 reset 立即停。
5. `TE2` ladder step 12（32×64 opt-in）已知 libigc JIT fail（host-side exception、無 reset）——本次未跑到（run 1 在 bf16 就停）；未來驗時要放最後。

### 5.2 剩餘工作（延續 Phase 40 的）
- tf32 joint_matrix probe（NOTES §6）。
- audio decode fast 預設 off（p37；未動）。
- sparse b64 R2（p30/p35；未動）。
- standalone pipeline Stage A / DiT（Phase 40 的 P0：整個 DiT 實作 + Stage A/B1 資料流 + 分階段 staging/VRAM；本階段未動）。
- xmxbf16 真 weights re-validation（S=7/16/30 + determinism + VRAM）、S=512 抽樣 → 需 probe 全 PASS。
- xmxi8 真 weights（xfail；`TE_XMX_I8_ALLOW=1` 才放行）。

---

## 6. B70 / 環境狀態（開始 → 結束）

| | 開始（10:47Z） | 結束（10:49Z） |
|---|---|---|
| uptime | 1 day 18:07（連續） | 1 day 18:09（**連續，無 reboot**） |
| reset count | **29** | **30**（+1：run 2 `probe_p39lib` 的 bcs engine reset） |
| oops / GPF | 6 | 6 |
| zombie | 0 | 0 |
| healthy containers | 3（open-webui、artex-postgres-1、artex-docker-socket-proxy-1） | 3 |
| GPU util / memory | 0% / 228–415 MiB | 0% / 228–415 MiB |
| host RAM available | ~29 GiB | ~29 GiB |
| 之後的 GPU job | — | **0（STOP）** |

沒有停/重啟 owner 容器、沒有改 owner venv / `~/h3-intel` / 系統套件、沒有 commit。

---

## 7. Deliverables / `/tmp/xuan-xpu-p41`（保留）

- **`/tmp/xuan-xpu-p41`（B70，保留供核對，128 MB）**：`snap/`（p40 snapshot + 合併後 TE 樹）、`snap/xpu-superbuild/build/{host,b70,b70_xmx}`（build 產物）、`bins/{xmx_inspec_probe, probe_p39lib, te_parity_p41_noxmx, te_parity_p41_xmx}`、`src/{xmx_inspec_probe.cpp, xmx_inspec_probe_p39.cpp, te_parity_p26.cpp, run_gated_p36.sh, parity_p36.py, mon_vram.sh}`、`logs_*`、`logs/`（gated pre/output/post/wrap、incident dmesg）、`te_host_tests/`、`results/`。**沒有清除**（保留供 coordinator / NIMNIM 核對）。
- **工作樹** `xuan-xpu-port`（未 commit）：
  - `XPU_PORT_PHASE41.md`（本檔）
  - `xpu/phase41/te2_raw/xpu-qwen3vl-encoder/`（NIMNIM TE2 tarball 原文副本，24 檔）
  - `xpu/phase41/work/xpu-qwen3vl-encoder/`（合併後 TE 樹，= `/tmp/xuan-xpu-p41/snap/xpu-qwen3vl-encoder` 的來源）
  - `xpu/phase41/patches/p41_te2_overlay_plus_merge.patch`（`diff -ruN a b`，TE 樹根目錄 `git apply -p1`；已驗可套、套後與 `xpu/phase41/work/xpu-qwen3vl-encoder` 完全相同）
  - `samples/p41_te_xmx2_validation/logs/`：`logs_te_run_tests.txt`、`logs_configure_{host,b70,b70_xmx}.txt`、`logs_build_{host,b70_te,b70_xmx,b70_xmxkernels_test,b70_te2,b70_xmx2,probe,probe_p39,driver_noxmx,driver_xmx}.txt`、`logs_ctest_host.txt`、`p41_xmx_inspec_probe_ladder_{pre,output,post,wrap}.txt`、`p41_probe_p39lib_{pre,output,post,wrap}.txt`、`p41_dmesg_incident_excerpt.txt`
  - `samples/p41_te_xmx2_validation/results/`：`p41_ladder_results.json`、`p41_state_after_incident.txt`
  - `samples/p41_te_xmx2_validation/scripts/`：`run_gated_p36.sh`、`parity_p36.py`、`mon_vram.sh`、`te_parity_p26.cpp`（沿用）
- 沒有 commit。

---

## 8. 給 coordinator 的一句話

TE2 overlay 合併/編譯/CPU 測試全部成功（host tests 4/4、ctest 20/20、icpx SYCL 與 XMX lib、probe 與 driver 全部 rc 0），但 **B70 沒有通過安全 gate**：合併後 kernel 在 p39 in-spec 的 bf16 1-block shape 就回傳 NaN（無 reset），隔離重跑 p39 validated probe 時觸發 xe bcs engine reset **29→30**（faulted write window 與 Phase 39 v3 相同），依規則立即停手；TE2 ladder（含 step 7 multi-launch bf16）與真 weights 重驗皆未執行。**維持 Phase 39 之後的預設（xmxbf16 可選、xmxi8 fail-closed、16×16×16 default），multi-block xmxbf16 不重新啟用**；NIMNIM 需先定位 bf16 1-block NaN 與 reset 的 step，再重跑 ladder。B70 保持開機、GPU idle、無 zombie、3 healthy、reset 30。
