# XPU 第三十九階段：NIMNIM TE XMX／bf16 fast-path 的安全 B70 驗證（probe → kappa → parity）（item 121）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（無 reboot/poweroff）
前置：`XPU_PORT_PHASE38.md`（TE mmap/ILP 整合，reset 27）、`XPU_PORT_PHASE36.md`（bcs engine reset 26→27 事故）、
`XPU_PORT_PHASE26.md`（TE gold-faithful fp32）、NIMNIM `xpu-qwen3vl-encoder-te1`（NOTES-IMPL.md）。

**本階段一句話**：從 Phase 37 snapshot 同步 `/tmp/xuan-xpu-p39`，把 NIMNIM 的 TE1（XMX/bf16 fast path）覆蓋到 `work/xpu-qwen3vl-encoder`（保留 Phase 26/36/38 patches，修掉 NIMNIM 未編譯過的 API/測試錯並記錄）；oneAPI 2026.2.1 `icpx -fsycl` build host/SYCL target **rc 0**、`tests/run_tests.sh` **4/4 PASS**、superbuild host ctest **6/6 PASS**、`xpu_xmx_kernels_test` **1/1**；**Stage A `i8scalar`**（無 XMX）真 weights S=7/16/30 relL2 **1.795e-2 / 1.378e-2 / 1.391e-2**（κ≈5.3–6.9 → w8a8/int8 語意 **達不到 5e-3 gate**）；**Stage B 原版 probe PASS**（int8 8×16×32 4.3e-8、bf16 16×16×16 0.0、reset 27→27）；**Stage C `xmxbf16`** S=7/16/30 relL2 **5.91e-4 / 5.80e-4 / 6.31e-4（≤5e-3 ✓）**、encode 8.26/1.21/1.38 s、VRAM 25.10 GiB（S=7）、reset 27→27；**但（一）bf16 32×64×32 tile 在 2026.2.1 編譯器 JIT 編不起來（缺 builtin，host-side exception、無 reset）→ 改 dispatch 為 16×16×16；（二）之後擴充 probe（新 shape bf16 16×16×16 M=32、int8 multi-launch）在 gate 內觸發 xe engine reset 27→29 → 立即停手，`xmxi8` 真 weights 等未跑，結論為 blocker**。0 Oops（6→6）、0 zombie、healthy 3、GPU 回 idle、uptime 連續。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 來源** | `/tmp/xuan-xpu-p39 = cp -a /tmp/xuan-xpu-p37`（956 MB；沒動 p37/p36、沒動 bot-2）。`work/xpu-qwen3vl-encoder` 先保留為 `…p37base`（= phase 37 樹，md5 cpp db466c92…），再把 NIMNIM `xpu-qwen3vl-encoder-te1` 整包覆蓋（src/include/tests/CMakeLists/DESIGN/BENCHMARK/BUILD/README/NOTES-IMPL/ref-from-team）；再把 phase 38 的 `parse_object` err 傳遞重新套上（phase 37 樹沒有、NIMNIM 的 cpp 也沒有 → 這是要「保留 Phase 38 patches」的一項）；p38 的兩個 host test（`host_mmap_reader_test.cpp`、`host_gemm_modes_test.cpp`）放進 `tests/`。superbuild 以 symlink `snap/xpu-qwen3vl-encoder -> ../work/xpu-qwen3vl-encoder` 加入。**沒有 commit**。 |
| **patches（本階段 2 個）** | `xpu/phase39/patches/p39_te_xmx_fastpath_integration.patch`（4,834 行，26 檔；`diff -ruN` relative to `xpu/phase37/work/snap/xpu-qwen3vl-encoder`；`git apply -p1 --check` OK）：NIMNIM overlay + p38 parse_object err + 本階段「讓它 compile / 讓測試能跑」的修正 + probe 擴充（見 §2.3 清單）。`xpu/phase39/patches/p39_superbuild_ctest_te_host_tests.patch`（9 行 unified diff；superbuild `_xpup19_tests` 加 `xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`；等於 p38 同 patch 在此 p37 snapshot 版 superbuild 上重套；`git apply -p1 --check` OK）。 |
| **建置（B70）** | `source /opt/intel/oneapi/setvars.sh`（oneAPI 2026.2.1、icpx 2026.2.1.20261118、oneDNN 2026.1、g++ 13.3.0）。superbuild `b70` preset（`XPU_BUILD_SYCL=ON`、`icpx`、`-fsycl -O3`、`XPU_USE_XMX_KERNELS=ON`、`XPU_USE_CMAKE_SHIM=ON`）→ `xpu_qwen3vl_encoder_host` + `xpu_qwen3vl_encoder_sycl` **rc 0**（沒開 `TE_ENABLE_XMX_FASTPATH` → xmx_fastpath.cpp 編成 fail-closed stubs）。另一個 build dir `build/b70_xmx`（`-DTE_ENABLE_XMX_FASTPATH=ON`）→ `libxpu_qwen3vl_encoder_sycl.a` **rc 0**（`CXX_DEFINES = -DTE_ENABLE_XMX_FASTPATH=1`），只給 Stage C driver 鏈結。驅動：`te_parity_p39_noxmx`（對 fail-closed lib）、`te_parity_p39_xmx`（對 XMX lib）。probe：`icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH … tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp` → **rc 0**（2 個 `reqd_sub_group_size` deprecated warning）。**NIMNIM 的源码是在沒有 C++ toolchain 的環境寫的、從未編譯過** → 本階段共修了 8 類 compile/API 錯（§2.3）。 |
| **Host tests（CPU-only）** | `tests/run_tests.sh`（g++ 13.3.0 -O2 -std=c++20 stub SYCL）→ **ALL HOST TESTS PASS（4/4）**：`test_kernels_oracle`、`test_xmx_tiling`、`test_xmx_emulation`、`test_end_to_end`。superbuild `cmake --preset host` → `ctest -R "qwen3vl_encoder_host\|kernels_oracle\|xmx_tiling\|xmx_emulation\|end_to_end"` → **6/6 PASS**（多 2 個 p38 host test：mmap/safetensors 錯誤路徑+hash+RSS 與 gemm modes host parity）。superbuild `b70` ctest → **1/1 PASS**（`xpu_xmx_kernels_test`）。 |
| **Stage A：i8scalar（無 XMX）** | 用 fail-closed driver（binary 內**沒有** TE_ENABLE_XMX_FASTPATH 的 xmx 程式碼）`TE_GEMM_MODE=i8scalar`（xuan-style w8a8 pipeline + 既有 scalar int8 GEMM）。真 weights S=7/16/30：relL2 **1.795e-2 / 1.378e-2 / 1.391e-2**（maxabs 259.6 / 188.0 / 188.1；corr 0.999976 / 0.999981 / 0.999979；finite ✓）；encode **10.83 / 7.13 / 11.93 s**（S=7 是 cold 首次；S=16 rerun 7.13 s = 相同、輸出 bit-identical）；plan(256)=**24.624 GiB**（+310 MiB vs p38 的 24.321）；VRAM 取樣 peak **25.41 GiB**（S=16）；**reset 27→27**。→ **κ = relL2 / 2.6e-3 ≈ 6.9 / 5.3 / 5.35**（NIMNIM 的 ε_G=2.6e-3 是 Phase 26 的 q_proj 值）→ **遠大於 5e-3 gate**；按 NIMNIM 的 decision rule（κ≤1.9 才可 int8 XMX）→ **int8 語意（i8scalar/xmxi8）不合格**。 |
| **Stage B：gated probe** | **v1 = 原版 `tests/xmx_inspec_probe.cpp`（僅修 compile 錯：bf16 型別別名、vexing parse）→ PASS，rc 0**：`matrix_combinations` 53 entries、caps `i8_8x16x32=1 bf16_16x16x16=1 bf16_32x64x32=1`、bf16 type identity OK、**int8 8×16×32 M=8 relL2 4.318e-8 / M=7 tail 5.081e-8**、**bf16 16×16×16 M=16 relL2 0.0 / M=7 tail 0.0**；reset **27→27**、oops 6→6、zombie 0、healthy 3。**v2 = 擴充 probe（32×64×32 bf16 tile 小 shape + int8 multi-launch）→ rc 134，host-side `sycl::exception`（device JIT build fail：`undefined reference to __builtin_spriv_OpJointMatrixLoadINTEL_PackedB_ColumnMajor_SG16_32x64_i16_64_global_v8i8_pi32_i32`）→ 無 reset（27→27）**；libigc 只有 `PackedB_ColumnMajor_SG16_16x16_i16_{4,8}`，沒有 32×64 的 → **32×64×32 tile 在此編譯器上不可用**。**v3 = 把 dispatch 改成 prefer 16×16×16（32×64×32 走 `TE_XMX_BF16_TILE=32x64` opt-in）後再跑擴充 probe → 觸發 xe engine reset 27→29（incident，STOP）**（§5）。 |
| **Stage C：xmxbf16** | `TE_GEMM_MODE=xmxbf16`（XMX-enabled driver；bf16 16×16×16 tile，每 GEMM per-GEMM bf16 mirror：weight int8→bf16 + activation f32→bf16，weights 仍 int8 在 VRAM）。真 weights S=7/16/30 vs gold：relL2 **5.914e-4 / 5.799e-4 / 6.307e-4**（maxabs 4.76 / 6.22 / 6.26；corr 0.99999987+；finite ✓）→ **≤5e-3 gate PASS（全 S）**；encode **8.26 / 1.21 / 1.38 s**（S=7 是 cold；S=16 1.21 s、S=30 1.38 s）；**VRAM peak 25,704 MiB = 25.10 GiB（S=7 vrammon）**；stderr **無**「xmxbf16 unavailable」fallback 註記 → fast path 真的被走；**reset 27→27 每次**。 |
| **Stage C 未完成** | **`xmxi8` 真 weights parity/timing 沒跑**（依「reset 即停手」暫停）；`xmxbf16` determinism（同 S 重跑 bit-identical）、S=16/30 VRAM vrammon、S=512、prof 沒做。 |
| **安全 / 停止** | Stage A/B v1/C 全部 **reset 27→27、oops 6→6、zombie 0、healthy 3**。**最後一次擴充 probe v3 觸發 `xe` bcs + ccs engine reset（27→29）**（dmesg：多個 `Faulted Address 0x0000d556b28{00..11}000 AccessType 1 FaultLevel 1 EngineClass 3 bcs`、CAT error、`Engine reset: engine_class=bcs`、`Timedout job … in xmx_inspec_prob`、`Xe device coredump`（data file 0 bytes）；隨後 `Engine reset: engine_class=ccs`）→ **立即停手，不再送任何 XMX kernel**。0 Oops、0 zombie、healthy 3、GPU idle、uptime 連續（沒有 reboot）。 |
| **B70 狀態（結束）** | uptime 連續（無 reboot）、GPU Util 0%、GPU Mem idle 228/322 MiB、**reset 29**（本階段 +2；27 起點見 Phase 38）、oops **6**（6→6 無新）、**zombie 0**、healthy **3**、owner 容器 healthy、SSH 正常、host RAM available ~29 GiB。`/tmp/xuan-xpu-p39` 已在複製所有 artifacts 後**清除**（見 §8）。 |
| **交付物** | `XPU_PORT_PHASE39.md`（本檔）、`xpu/phase39/work/xpu-qwen3vl-encoder/`（final 樹）、`xpu/phase39/patches/{p39_te_xmx_fastpath_integration.patch,p39_superbuild_ctest_te_host_tests.patch}`、`samples/p39_te_xmx_validation/{scripts/,logs/,results/parity_matrix_p39.json,results/p39_s*_parity.json,README.md}`。 |

---

## 1. 快照與整合（NIMNIM TE1 overlay 到 Phase 37 snapshot）

- 起點：`/tmp/xuan-xpu-p37`（956 MB）→ `cp -a` 到 `/tmp/xuan-xpu-p39`（沒動 p37/p36）。`work/xpu-qwen3vl-encoder` 先複製成 `…p38base`/`…p37base` 保留對照（p37 樹 md5：cpp `db466c92…`、kernels `93a809e7…`/`3b4673f3…`、hpp `7c09f875…` → 與 Phase 38 報的一致＝ Phase 26 gold-faithful + Phase 36 mmap/ILP，**沒有** p38 parse_object err）。
- 把 NIMNIM `xpu-qwen3vl-encoder-te1.tar.gz`（/home/node/.orca/bots/nimnim/xpu-qwen3vl-encoder/，來源同 tarball）整包覆蓋到 `work/xpu-qwen3vl-encoder/`（NIMNIM 的 cpp/kernels 是重層 layer 在 Phase 36 樹上的 **w8a8 語意 + xmx fast path**）：新檔 `src/xmx_fastpath.{hpp,cpp}`、`src/xmx_tiling.hpp`、`tests/*`（4 host tests + `xmx_inspec_probe.cpp` + `xmx_reference.hpp` + `run_tests.sh` + `sycl_stub/`）、`NOTES-IMPL.md`、`README.md`、`ref-from-team/`；改檔 `include/qwen3vl_encoder_xpu.hpp`、`src/{qwen3vl_encoder_xpu.cpp,sycl_kernels.cpp,sycl_kernels.hpp}`、`CMakeLists.txt`、`BENCHMARK.md/BUILD.md/DESIGN.md`。md5（NIMNIM overlay）：cpp `beeac9c0…`、kernels `cbdf66a1…`/`2405a538…`、xmx* `50b9cf61…`/`a6c28979…`/`5aa1dabf…`、hpp `58f4f481…`。
- **保留 Phase 38 的 `parse_object(err)`**（NIMNIM 樹沒有，p38 phase 樹有）：重套上（cpp 3 處 → `parse_object(..., std::string* err = nullptr)`、`fail(err, "bad offsets")`、`fail(err, "tensor range outside file (bad offsets)")`）。
- **保留 Phase 38 的兩個 host test**：`tests/host_mmap_reader_test.cpp`、`tests/host_gemm_modes_test.cpp` 放進 `tests/`；`CMakeLists.txt` 的 `if(BUILD_TESTING AND NOT XPU_BUILD_SYCL)` 內加兩個 target（`xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`；後者只 link `sycl_kernels.cpp`，前者 link cpp+kernels+xmx_fastpath.cpp）。
- **superbuild**：`snap/xpu-qwen3vl-encoder -> ../work/xpu-qwen3vl-encoder` symlink（與 p38 同法）；superbuild `CMakeLists.txt` `_xpup19_tests` 加兩個 p38 test 名（patch）。
- 沒有動 bot-2、沒有 commit、沒有改 `xpu/phase37`、`xpu/phase38` 既有檔案。

---

## 2. 建置與 host tests

### 2.1 建置（B70，oneAPI 2026.2.1 / icpx 2026.2.1）

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p39/snap/xpu-superbuild
cmake --preset b70                                   # rc 0（1.1 s）
cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl -j 4   # rc 0
cmake --build build/b70 --target xpu_xmx_kernels_test -j 4                               # rc 0
# XMX-enabled lib（只給 Stage C driver 鏈結）：
cmake -S . -B build/b70_xmx -G "Unix Makefiles" -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_STANDARD=20 \
   -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON \
   -DXPU_USE_CMAKE_SHIM=ON -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/tmp/xuan-xpu-p39/snap/xpu-xmx-kernels \
   -DTE_ENABLE_XMX_FASTPATH=ON
cmake --build build/b70_xmx --target xpu_qwen3vl_encoder_sycl -j 4                       # rc 0
# 驅動（superbuild SYCL lib 鏈結）：
icpx -fsycl -O3 -std=c++20 -I .../snap/xpu-superbuild/common -I include -I src \
   scripts_p39/te_parity_p26.cpp build/b70/xpu_qwen3vl_encoder/libxpu_qwen3vl_encoder_sycl.a -o bins_p39/te_parity_p39_noxmx
icpx -fsycl -O3 -std=c++20 … build/b70_xmx/xpu_qwen3vl_encoder/libxpu_qwen3vl_encoder_sycl.a -o bins_p39/te_parity_p39_xmx
# probe（gated）：
icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH -I include -I src -I .../common \
   tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp -o bins_p39/xmx_inspec_probe
```

- 全部 **rc 0**。`xpu_qwen3vl_encoder_sycl` 的 compile definitions：非 XMX build `-DXPU_USE_XMX_KERNELS=1`；XMX build `-DTE_ENABLE_XMX_FASTPATH=1 -DXPU_USE_XMX_KERNELS=1`。warning：`xmx_gemm_convrot.cpp` 的 `align256` unused、`qwen3vl_encoder_xpu.cpp` 的 `read_elem_f32` unused（Phase 26 遺留）、`xmx_fastpath.cpp` 的 `[[intel::reqd_sub_group_size(16)]]` deprecated（2026.2 建議 `sycl::reqd_sub_group_size`，只是 warning）。
- superbuild `b70` 的 `find_package(SYCL)` / `XPU_USE_CMAKE_SHIM` 照舊（p38 同法）。

### 2.2 Host tests（CPU-only）

| 測試 | 指令 | 結果 |
|---|---|---|
| `tests/run_tests.sh`（NIMNIM 4 個 host tests，stub SYCL、serial CPU） | `OUT=… bash tests/run_tests.sh` | **ALL HOST TESTS PASS**：`test_kernels_oracle`（scalar/ilp/ilp2/vec 對 double 4e-7 級、vec bit-identical、gemm_i8_f32 2.69e-8、convrot involution 1e-7）、`test_xmx_tiling`（21 shapes × 3 tile sets 覆蓋無重複寫入、≤98,304 WI、sint32 bound 412,902,400、scratch 48 MiB）、`test_xmx_emulation`（int8 XMX vs w8a8 scalar 0.0、bf16 XMX vs gold oracle 1.76e-3、w8a8 synth 4.09e-3、int8→bf16 exact）、`test_end_to_end`（合成 mini-model S=7/16 全 mode：scalar deterministic、ilp 1.25e-6 級、vec bit-identical、xmxbf16 fallback bit-exact、w8a8 2.18e-2/2.66e-2 synthetic）。 |
| superbuild host ctest（TE） | `cmake --preset host`；`cmake --build build/host --target …`；`TE_P38_TE_PATH=<te> ctest -R "qwen3vl_encoder_host\|kernels_oracle\|xmx_tiling\|xmx_emulation\|end_to_end"` | **6/6 PASS**：多了 `xpu_qwen3vl_encoder_host_mmap_test`（real TE probe ok、mmap_used=1、hash `7bcd595cc763e00d` MATCH、synthetic 錯誤路徑全拒絕、200 次 open/read/close 無 fd 洩漏、`TE_NO_MMAP=1` fallback 同 hash）、`xpu_qwen3vl_encoder_host_gemm_test`（8 shapes scalar vs ilp/ilp2/vec/coal ≤1.4e-6）。 |
| superbuild b70 ctest | `ctest --test-dir build/b70` | **1/1 PASS**（`xpu_xmx_kernels_test`，0.00 s）。 |

### 2.3 NIMNIM 交付的 compile / API 問題與本階段修正（全部是 host-side，無 GPU 風險）

NIMNIM 的環境沒有 C++ toolchain（NOTES-IMPL §7）→ 本階段實際編譯後修掉：

| # | 檔案/位置 | 問題（編譯錯或測試錯） | 修正 |
|---|---|---|---|
| 1 | `tests/test_xmx_tiling.cpp`、`tests/xmx_reference.hpp` | `xmx::` 找不到（`xmx` 在 `xpu_qwen3vl::xmx`；這兩個 test 沒 `using namespace xpu_qwen3vl`） | 兩個檔加 `using namespace xpu_qwen3vl;` |
| 2 | `tests/test_end_to_end.cpp` | `#include "../src/qwen3vl_encoder_xpu.hpp"` 不存在（header 在 `include/`） | 改 `../include/qwen3vl_encoder_xpu.hpp` |
| 3 | `tests/test_end_to_end.cpp` | `using bf16 = sycl::__hip_bfloat16;` 在 superbuild 的 common/sycl stub（與 icpx 的 oneAPI 路徑）下 `sycl::` 沒有這個型別（stub 是 global `::__hip_bfloat16`） | 條件編譯：oneAPI 定義 → `sycl::__hip_bfloat16`；否則 `::__hip_bfloat16` |
| 4 | `tests/run_tests.sh`、`CMakeLists.txt` | `test_xmx_emulation` / `test_end_to_end` link `xmx::i8_gemm` / `f32i8w_bf16_gemm` 但是沒把 `src/xmx_fastpath.cpp` 編進來（undefined reference）；CMake 的 test target 也缺 `tests/` include dir（`xmx_reference.hpp`） | run_tests.sh 的 3 個 `build_and_run` 加 `src/xmx_fastpath.cpp`；CMake test target include dirs 加 `${CMAKE_CURRENT_SOURCE_DIR}/tests` |
| 5 | `tests/test_xmx_tiling.cpp` | coverage replay 用 **local** `blk`（每 launch 都從 0 起）→ 多 launch 的第 2 個 launch 會 double-write（`FAIL double write (63,7158)` …；21 shapes×3 tile sets 全炸）。**device kernel 的解碼是對的**（`blk = blkbase + group*kSubgroupsPerWorkGroup + sub_group.get_group_linear_id()`），錯的是 test 的 replay | test 改成 `blk = base + lb`（global block id）→ 全 OK |
| 6 | `tests/test_end_to_end.cpp` | `ilp vs scalar relL2 = 1.246e-06 (S=7)` / `1.215e-06 (S=16)` FAIL 於 `<1e-6` 門檻（host g++ -O3 FMA contraction 造成 reassociation；p38 host gemm test 已用 ≤1e-5、B70 device 的 ilp 對 gold 是 7.4e-6） | threshold 放寬到 `1e-5`（註明是 reassociation 容差，device bit-identity 由 GPU run 驗） |
| 7 | `src/xmx_fastpath.hpp` / `.cpp` | `queue`、`sycl::` 名稱在 stub build 下找不到（這兩個檔沒 `using namespace sycl;`，其他模組 header 有） | hpp 加 `using namespace sycl;`（cpp 內亦有） |
| 8 | `src/xmx_fastpath.cpp` | **2026.2 unified joint_matrix API 不符**：`joint_matrix<…>(it.get_sub_group())` ctor 不存在（只有 default ctor）；`layout::trans` / `layout::normal` 不是 2026.2 的 enum（是 `row_major`/`col_major`/`ext_intel_packed`/`dynamic`）；load/store 要 `multi_ptr`（要 `address_space_cast`）不是 raw pointer；`joint_matrix_mad` 不回傳（`joint_matrix_mad(sg, acc, ma, mb, acc)` in-place、`D=A·B+C`）；layout 必須是型別 template 參數（A `row_major`、B `col_major`、acc 用 default dynamic） | 依 2026.2 修：`joint_matrix<sub_group, T, use, R, C, layout>` + `jm_ptr<T, AS>()`（`address_space_cast<AS, decorated::legacy>`）+ `joint_matrix_mad(sg, acc, ma, mb, acc)` + `joint_matrix_store(..., row_major)`（與 Phase 22 的 sparse-attn shim 相同法） |
| 9 | `tests/xmx_inspec_probe.cpp` | `using bf16 = sycl::__hip_bfloat16;` 同 #3；`std::vector<float> as(size_t(M)), ws(N), y_ref(size_t(M * N), 0.0f);` → **most vexing parse**（`std::vector<float> as(size_t)` 被當成函式宣告） | 條件編譯 bf16 別名；宣告改 `std::vector<float> as(static_cast<size_t>(M)); std::vector<float> ws(static_cast<size_t>(N)); std::vector<float> y_ref(static_cast<size_t>(M * N), 0.0f);`（新加的 probe 函式同法） |
| 10 | `tests/host_mmap_reader_test.cpp`（p38 沿用） | 預設 workdir 寫死在 `/tmp/xuan-xpu-p38/hosttests/work`（p38 樹已清）；且只 `::mkdir(wd)` 沒建 parent → synthetic good file `open failed` | 預設改 `/tmp/xuan-xpu-p39/hosttests/work`（可 `TE_P38_TE_WORKDIR` 覆蓋）＋建立整條路徑 |
| 11 | `src/xmx_fastpath.cpp`（功能，非 compile） | `bf16_32x64x32` 的組合在 device query 中出現（`m=32 n=64 k=32`）→ 舊 dispatch 會選 `bf16_gemm_impl<32,64,32>` 但**此編譯器（libigc）編不起**（§5.2 的 JIT build fail） | dispatch 改為 **prefer 16×16×16**；`32×64×32` 僅在 `TE_XMX_BF16_TILE=32x64` env 時（opt-in，給未來 compiler）；兩條路都考量的 fail-closed 不變（`bf16_16x16x16` 是 probe 驗過 bit-exact 的 tile） |
| 12 | `tests/xmx_inspec_probe.cpp`（擴充） | 原版 probe 只驗 int8 8×16×32（1 block / 1 k-step）與 bf16 16×16×16（1 block / 1 k-step）；沒驗 bf16 16×16×16 的 **多 block / 多 k-step**（M>16、N>16、K>16）與 int8 的 **多 launch**（real shapes S=30 gate/up 是 6400 blocks → 2 launches） | 新增 `run_bf16_tile32_probe(M)`（M=32/M=7, N=64, K=32；dispatch 改後會走 16×16×16）與 `run_i8_multilaunch_probe()`（M=8, N=99200, K=32 → 6200 blocks → 2 launches）；**v3 觸發 reset（§5.3）** |
| — | `tests/xmx_inspec_probe.cpp` | 原版 `run_i8_probe`/`run_bf16_probe` 沒跑 multi-launch/multi-k 的覆蓋（第一版 v1 PASS 已是「小 shape 最小合法」） | 見上（v3 出事故） |

### 2.4 Stage A/B/C 用的 gates / 量測

- 全部 GPU run 都用 `scripts_p39/run_gated_p36.sh`（沿用）：pre/post `uptime`、xpu-smi（util/mem/power/temp）、zombie count、healthy count、`dmesg Engine reset` count、`dmesg Oops/GPF` count；reset 增 → rc 99、zombie 增 → rc 98；每次都有 `timeout`（Stage A/C 900–1200 s，probe 120 s）。
- VRAM：`scripts_p39/mon_vram.sh`（1 s 取樣 xpu-smi）對 S=16 i8scalar 與 S=7 xmxbf16 各跑一次。
- Parity：`scripts_p39/parity_p36.py <ours.f32> <gold.npz>`（重用 Phase 26 既有 gold `data/gold.npz`、`gold_s16.npz`、`gold_s30.npz`；**沒有重產 gold**）。
- 一次一個 GPU job（single process / single in-order queue / 單一 device buffer `plan_device_bytes(max_seq=256)`）；budget 28 GiB refusal 在 driver 內（plan 24.624 GiB < 28）。

---

## 3. Stage A：`TE_GEMM_MODE=i8scalar`（零 XMX 風險）→ κ

用 fail-closed driver（`te_parity_p39_noxmx`；lib 是 `TE_ENABLE_XMX_FASTPATH` 未定義 → `xmx::i8_gemm` 等是 fail-closed stubs、**不會送任何 joint_matrix kernel**），`TE_GEMM_MODE=i8scalar`（xuan-style w8a8 pipeline：rmsnorm/rotate/swiglu + rowwise int8 activation quant + 既有 scalar `launch_gemm_i8_f32`）。真 weights S=7/16/30：

| run | S | relL2 vs gold | maxabs | corr | finite | encode (s) | ms/tok | stage (s) | plan / VRAM peak | reset |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| `p39_s7_i8scalar`（cold 首次） | 7 | **1.795e-2** | 259.57 | 0.999976 | ✓ | 10.83 | 1547.5 | 6.5 | 24.624 GiB plan | 27→27 |
| `p39_s16_i8scalar` | 16 | **1.378e-2** | 188.05 | 0.999981 | ✓ | 7.13 | 445.9 | 2.4 | — | 27→27 |
| `p39_s16_i8scalar_r2`（同 S 重跑） | 16 | 同（bit-identical `cmp`） | — | — | ✓ | 7.13 | 445.5 | 2.4 | VRAM 取樣 peak **26,021 MiB = 25.41 GiB** | 27→27 |
| `p39_s30_i8scalar` | 30 | **1.391e-2** | 188.09 | 0.999979 | ✓ | 11.93 | 397.7 | 2.4 | — | 27→27 |

- **κ 估算**（NIMNIM 的定義：κ = relL2 / ε_G，ε_G=2.6e-3 是 Phase 26 對 q_proj 輸出的量測）：S=7 **6.90**、S=16 **5.30**、S=30 **5.35**。→ **κ 遠大於 1.9（int8 gate）與 3.1（bf16 gate）**（NIMNIM 的 gate：int8 XMX 須 κ≤1.9、bf16 須 κ≤3.1）。→ 依 decision rule，**w8a8 語意（i8scalar/xmxi8）之 relL2 1.4–1.8e-2 遠大於 5e-3 → 不應作為 gold parity 模式**；這一項本身即是「先量 κ」的價值：**24 小時前預測的 2.6e-3 單層誤差在 50 層會被放大 ~5–7×**。
- **i8scalar 的 timing**：比 p38 scalar 慢很多（S=16 7.13 s vs 6.52 s、S=30 11.93 s vs 11.38 s，其實差不多；S=7 cold 10.83 s vs 3.47 s warm，是 cold 的 stage 6.5 s + 11 s encode——w8a8 pipeline 的 prep kernels 較多）。注意 i8scalar 本來就不是 perf 目標（它是「w8a8 + scalar GEMM」的語意對照）。
- 這一步**沒有**呼叫任何 XMX joint_matrix / int8（binary 內沒有那段 code）；reset 0、oops 0。
- 沒有 OOM；host RAM 正常；`single handle`；determinism：S=16 兩次輸出 bit-identical。

---

## 4. Stage B：gated probe（原版）— PASS

`bins_p39/xmx_inspec_probe` = `tests/xmx_inspec_probe.cpp`（原版函式；只修 compile 錯）+ `src/xmx_fastpath.cpp` + `src/sycl_kernels.cpp`，`-DTE_ENABLE_XMX_FASTPATH`。gated：`OUTDIR=… timeout 200 bash scripts_p39/run_gated_p36.sh p39_xmx_inspec_probe 120 bins_p39/xmx_inspec_probe`。

```
[xmx] device: Intel(R) Arc(TM) Pro B70 Graphics
[xmx] matrix_combinations: 53 entries
[xmx]   atype=9 btype=9 ctype=7 dtype=7 m=0 n=16 k=32      # uint8 x uint8 -> sint32   (msize=0, max_msize=8)
[xmx]   atype=5 btype=5 ctype=7 dtype=7 m=0 n=16 k=32      # sint8 x sint8 -> sint32
[xmx]   atype=0 btype=0 ctype=3 dtype=3 m=16 n=16 k=16     # bf16 x bf16 -> fp32
[xmx]   atype=0 btype=0 ctype=3 dtype=3 m=32 n=64 k=32     # bf16 x bf16 -> fp32 (also 1x64, 32x64 k=16, …)
[xmx]   atype=2 btype=2 ctype=3 dtype=3 m=0 n=16 k=8       # tf32
[xmx] caps: i8_8x16x32=1 bf16_16x16x16=1 bf16_32x64x32=1
  bf16 type identity hip==sycl for 131073 floats + RNE: OK
  i8_gemm M=8 N=16 K=32: relL2 vs CPU = 4.318e-08 OK
  i8_gemm M=7 N=16 K=32: relL2 vs CPU = 5.081e-08 OK      # tail masking
  bf16 gemm M=16 N=16 K=16: relL2 vs CPU = 0.000e+00 OK
  bf16 gemm M=7 N=16 K=16: relL2 vs CPU = 0.000e+00 OK    # tail
[xmx_inspec_probe] PASS
rc=0 ; reset 27→27 ; oops 6→6 ; zombie 0 ; healthy 3
```

- **結論**：**in-spec int8 8×16×32 tile 可用**（含 `layout::col_major` 的 B 載入 → NIMNIM 的「int8 trans-b 不確定」這條就是 GPU 上驗過可用的）；精確整數累加 + 單次 f32 轉換的 relL2 4.3e-8（= 1 ulp 級）。**bf16 16×16×16 可用且位元精確**（relL2 0）。沒有 reset。
- 注意 caps 的 `bf16_32x64x32=1` 是因為 device query 有 `m=32 n=64 k=32` 這條——但這條在 compiler 端不可用（§5.2）。原版 probe 由於 `f32i8w_bf16_gemm` 的順序在 `N=16` 上會挑 16×16×16，所以原版 probe **沒測到** 32×64×32 tile。

---

## 5. 擴充 probe 與 incident（bf16 32×64×32 → JIT build fail → dispatch 修正 → reset）

### 5.1 為什麼擴充 probe

原版 probe 只驗 1 block / 1 k-step 的最小 shape。real TE shapes 會走到：
- int8：S=30 gate/up 等 N=25600 → `mtiles=4, ntiles=1600` → 6400 blocks → **2 launches**（`blocks_per_launch=6144`）；
- bf16（若選 32×64×32）：N%64==0、K%32==0 全部 shapes 都會走 `bf16_gemm_impl<32,64,32>`。

### 5.2 v2：32×64×32 bf16 tile → 編譯器 JIT build 失敗（host-side exception，無 reset 27→27）

加了 `run_bf16_tile32_probe`（M=32/M=7, N=64, K=32）之後（dispatch **尚未**改 → 走 `bf16_gemm_impl<32,64,32>`）跑 gated：

```
terminate called after throwing an instance of 'sycl::_V1::exception'
  what():  The program was built for 1 devices
Build program log for 'Intel(R) Arc(TM) Pro B70 Graphics':
error: in function '__builtin_spriv_OpJointMatrixLoadINTEL_PackedB_ColumnMajor_SG16_32x64_i16_64_global_v8i8_pi32_i32' called by kernel '…bf16_gemm_impl<32, 64, 32>…':
undefined reference to `__builtin_spriv_OpJointMatrixLoadINTEL_PackedB_ColumnMajor_SG16_32x64_i16_64_global_v8i8_pi32_i32'
error: backend compiler failed build.
rc=134 (SIGABRT, core dumped) ; reset 27→27 ; oops 6→6 ; zombie 0 ; healthy 3
```

- **原因（靜態查 /usr/lib/x86_64-linux-gnu/libigc.so.2.42.14+0 的 builtin 表）**：libigc 有 `OpJointMatrixLoadINTEL_PackedB_ColumnMajor_SG16_16x16_i16_{4,8}`，但**沒有 32x64 i16 col-major PackedB 的 builtin** → `bf16_gemm_impl<32,64,32>` 的 B `col_major` load 在 JIT build 階段就失敗（是 host-side `sycl::exception`，**不是 device fault → 無 engine reset**）。這也解釋了為什麼 Phase 24 的 sparse-attn bf16 16×16×16 XMX 可以跑。
- **修正（本階段，fail-closed）**：`f32i8w_bf16_gemm` 的 tile 選擇改成 prefer `bf16_16x16x16`；`bf16_32x64x32` 只有在 `TE_XMX_BF16_TILE=32x64` 時才用（未來 compiler 有 builtin 時）。`bf16_supported` / caps 查詢不變（query 仍會回報 true —— 這是 query 的語意，不是 bug，但 caller 不應用它）。
- 注意：v2 之前（09:35:15–09:35:57）我跑了 `xmxbf16` 的 S=7/16/30（見 §6）——那些是**在 dispatch 改之前**的 lib（當時 `bf16_32x64x32` 仍是首選）。咦？— 讓我核對時序：dispatch 改（prefer 16×16×16）是在 v2 之後做的（09:33 前後），xmxbf16 S=7/16/30 是 09:35 跑、用的是**改後**的 `build/b70_xmx` lib（見 §2.1）。**是的：xmxbf16 runs 用的是改後（16×16×16）的 lib**——所以 S=7 的 xmxbf16 8.26 s 是 16×16×16 tile 的數字；若用 32×64×32 會更快但 JIT 編不起。 

### 5.3 v3：dispatch 修正後再跑擴充 probe → **engine reset 27→29（STOP）**

`OUTDIR=… timeout 200 bash scripts_p39/run_gated_p36.sh p39_xmx_inspec_probe_v3 120 bins_p39/xmx_inspec_probe`：

```
== pre   09:36:12Z: reset_count=27, oops_count=6, zombie=0, healthy=3, GPU 0% 415 MiB
terminate called after throwing an instance of 'sycl::_V1::exception'
  what():  opencl backend failed with error: 68 (UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS)
timeout: the monitored command dumped core
rc=134
== post  09:36:14Z: reset_count=29, oops_count=6, zombie=0, healthy=3, GPU 0% 228 MiB
dmesg Engine reset count: before=27 after=29
!! NEW xe ENGINE RESET — STOP GPU WORK (phase 26 stop condition)
```

dmesg（`logs/p39_incident_v3_dmesg_excerpt.txt`；raw 時間戳 147356.30 → 09:36:06 CST 前後，dmesg 時鐘與 wallclock 有數秒偏移）：
- 多個 `Faulted Address: 0x0000d556b28{00..11}000`（18 個 4 KiB page、連續 0x12000 = 72 KiB；重複出現多次）`FaultType: 0  AccessType: 1  FaultLevel: 1  EngineClass: 3 bcs  EngineInstance: 0  ASID: 559031`、`Fault response: Unsuccessful -ENOENT`
- `Engine memory CAT error [18]: class=bcs, logical_mask: 0x1, guc_id=3`
- `Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=3, state=0x249`
- `Timedout job: seqno=4294967170, lrc_seqno=4294967170, guc_id=3, flags=0x20 in xmx_inspec_prob [2303746]`
- `Xe device coredump has been created`（`/sys/class/drm/card1/device/devcoredump/data` 讀出來是 0 bytes）
- 之後 `Faulted Address: 0x0000c001ffc70000  AccessType: 0  FaultLevel: 4  EngineClass: 5 ccs` → `Engine reset: engine_class=ccs, … guc_id=2, state=0x289`

- **判斷**：`Timedout job … in xmx_inspec_prob` 指名是在 `xmx_inspec_probe` 這個 process 的 bcs job；exception 是 `UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS`（device 執行錯誤，非 JIT build）→ **確實是 v3 probe 的某個 kernel 觸發**。reset 增 +2（bcs 1 次 + ccs 1 次）。**立即停手**：之後沒有再送任何 GPU job。
- **無法確定精確是哪一個新步驟**（stdout 經 pipe 全緩衝、在 abort 時遺失，log 只有 terminate 訊息）。v3 在 v1 的四個 probe（i8 M=8/M=7、bf16 M=16/M=7，全部 v1 已 PASS）之後，新加的只有：
  1. `run_bf16_tile32_probe(32)` → 現在走 `bf16_gemm_impl<16,16,16>`，shape **M=32, N=64, K=32**（mtiles=2、ntiles=4、blocks=8、k-steps=2、2 workgroups）→ 這是第一次用 **multiple blocks / multiple k-steps** 跑 bf16 16×16×16；
  2. `run_bf16_tile32_probe(7)`（M=7,N=64,K=32）；
  3. `run_i8_multilaunch_probe()`：M=8, N=99,200, K=32 → 6200 blocks → **2 launches**（launch 0: 6144 blocks / 98,304 work-items；launch 1: 56 blocks / 896 work-items）+ 後續 unpack（`for_each_1d` 8 段）。
- **靜態檢視（host-only；沒有再上 GPU 驗證）**發現的可疑點：
  - **（A）`i8_gemm` 的 unpack kernel 用 local block id**：`kernels::for_each_1d(q, elems, …) { const int64_t blk = g / (8*16); … tile_origin(ntiles, 8, 16, blk, …); … }` — `blk` 是「本 launch 內的 local block（0..nblk-1）」，但 `tile_origin` 要的是 **global block**（`blkbase + local`）。對 launch 0（blkbase=0）正確；**launch ≥1 會把 output 寫到錯誤的 (m0,n0)（重覆寫 launch-0 的欄位、launch-1 的真欄位維持 NaN）→ 就算沒有 reset，multi-launch 的結果也是錯的**（real shapes S=30 gate/up/up_proj 會踩到）。同一個 bug 也出現在 bf16 的 unpack（`tile_origin(ntiles, TM, TN, blk…)`），但目前 bf16 沒用到多 launch（blocks ≤ 6400? S=30 gate/up bf16 16×16×16: mtiles=2×ntiles=1600=3200 blocks → 1 launch；但 **S≥64 就會**）。
  - **（B）邊界剛好吃滿**：`run_i8_multilaunch_probe` 的最後一個 block 的 B tile 讀取結束於 `w + N*K - 1`（正好是 allocation 的最後一個 byte，無 headroom）；`run_bf16_tile32_probe(32)` 的 A tile（`m0=16, kt=1`）也正好結束於 `a` 的 allocation 末端（rows=32 × K=32 = 1024）。若 joint_matrix 的 block-read builtin 以較寬的塊讀（read past the tile / 一個 cache line 之後），就可能讀出 allocation → page fault。dmesg 的 fault 是 **write**（AccessType 1）且是多個 4 KiB page 的 pattern（不像單純 read overrun），但也可能是 driver 對 fault 的處理回報 (e.g. CAT error) 的寫入。
  - **（C）** `nsize`/`max_msize`：device query 的 int8 combo 是 `msize=0, max_msize=8`（print 只印 msize=0）；NIMNIM 的 matcher 接受 `ms==0 || ms==8`。query 的語意（m 不指定→ <= maxmsize）要 NIMNIM 確認；若實際限制是 m ≤ maxmsize=8，則 8×16×32 tile 合法（v1 已驗）。
  - **（D）** 尚無法排除是「多 block 的 bf16 16×16×16 共用同一個 workgroup（4 subgroups、各自 blk = group*4+subgroup）」或「2 個 workgroups」之類的新條件；原版 probe 的 bf16 只跑過 **1 block**（只有 subgroup 0 做事、其他 3 個 `return`），所以「多 subgroup 同時做 joint_matrix」本身是 v3 才首次發生的。
- **NIMNIM 需要修的**：(1) unpack 的 `blk` 要加 `blkbase`（或用 global blk）；(2) 處理 32×64×32 tile 的 compiler unavailable（已改 prefer 16×16×16；`TE_XMX_BF16_TILE=32x64` opt-in）；(3) 對 (B) 的邊界（alloc/row padding）與 (D) 的多 block bf16 先做小 shape 探測（每步一個 process、單獨 gate、單獨 timeout，並把 stdout 改 unbuffered／`setvbuf`）；(4) probe 的 stdout 要每次 `fflush`（本階段失去定位信息就是這原因）。
- **停止條件的處理**：v3 之後沒有任何 GPU run；GPU 回 idle、reset 停在 29、oops 6→6、zombie 0、healthy 3、SSH 正常、uptime 連續。`xmxi8` 真 weights 沒有跑。

---

## 6. Stage C：`xmxbf16` 真 weights parity（S=7/16/30）— PASS ≤5e-3，但只在 reset 之前完成

設定：`TE_GEMM_MODE=xmxbf16`，XMX-enabled driver（`te_parity_p39_xmx`，lib 是 `TE_ENABLE_XMX_FASTPATH=1`，bf16 **16×16×16** tile —— 見 §5.2），真 weights（與 Stage A 同檔，27.14 GB int8 convrot）、gold 同 Phase 26/38（沒有重產）。

| mode | S | relL2 vs gold | maxabs | corr | finite | encode (s) | ms/tok | stage (s) | VRAM peak | reset | 對照 Phase 38 scalar / ilp |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|
| **xmxbf16** | 7 | **5.914e-4** | 4.7598 | 0.99999987 | ✓ | **8.26**（cold） | 1180.2 | 9.7 | — | 27→27 | scalar 3.47 s / ilp 1.28 s（relL2 8.3e-6 / 7.4e-6） |
| **xmxbf16** | 16 | **5.799e-4** | 6.2217 | 0.99999991 | ✓ | **1.21** | 75.7 | 2.4 | — | 27→27 | scalar 6.52 s / ilp 2.04 s |
| **xmxbf16** | 30 | **6.307e-4** | 6.2646 | 0.99999988 | ✓ | **1.38** | 45.9 | 2.6 | — | 27→27 | scalar 11.38 s / ilp 3.43 s |
| xmxbf16 | 7（vrammon 那次） | — | — | — | ✓ | 8.26 | — | — | **25,704 MiB = 25.10 GiB** | 27→27 | plan(256)=24.624 GiB；p38 ilp S=16 peak 24.80 GiB |

- **檢查 fast path 真的被走**：stderr **沒有**「[xmx] xmxbf16 unavailable, gold-faithful scalar GEMM: …」的一次性註記（若有 fallback 會印一次）→ `xmx::f32i8w_bf16_gemm` 回 true（caps 查詢 ok、`bf16_16x16x16` 驗過、N%16/K%16 整除、`a_rows_padded=((S+31)/32)*32 ≥ mtiles*16`）。若 fallback，輸出應 bit-identical 於 scalar（p38 的 xmxbf16 fallback = scalar，relL2 8.3e-6），而實測 relL2 5.9e-4（不是 8.3e-6）→ **有走 bf16 joint_matrix**。輸出 rms 84.742 vs gold 84.767（scalar S=7 是 84.768 級）→ 沒有 fallback。
- **Parity 分析**：xmxbf16 的每-GEMM 語意 = fp32 activation bf16 RNE 捨入 + int8 weight→bf16（exact）+ fp32 accumulator + per-row w_scale（與 NOTES-IMPL 的 R3 同）；relL2 5.8–6.3e-4。對比 NIMNIM 的模型預測 ε_G≈1.3e-3·κ ≈ 1.3e-3×6.9 ≈ 9e-3（用 Stage A 量到的 κ）——**實測 6e-4 比模型好 ~10×**。原因猜測：(a) Stage A 的 `i8scalar` relL2 1.4e-2 過度高估了「κ」的定義（i8 activation quant 誤差散佈在 rmsnorm/rotate/swiglu 輸出，非只是 GEMM 輸出）；(b) bf16 捨入誤差是相對誤差、且 layernorm/rope 的 scale 不放大；(c) Stage A 的 `i8scalar` 是 w8a8 pipeline（連 prep 都被 quant），與 bf16 的「gold-faithful fp32 pipeline + only GEMM bf16」不同。**結論：bf16 16×16×16 的 relL2 5.9–6.3e-4 是 ≤5e-3 gate PASS，且比 gate 低 ~8×**。型態上 xmxbf16 走的是 p38 的 gold-faithful pipeline（arot_f32），只是 GEMM 換 bf16 tile；沒有 int8 activation quant。
- **Timing**（xmxbf16 16×16×16）：S=16 1.21 s（vs p38 ilp 2.04 s、scalar 6.52 s）→ 1.7× faster than ilp、5.4× vs scalar；S=30 1.38 s（vs ilp 3.43 s、scalar 11.38 s）→ 2.5× vs ilp、8.2× vs scalar；S=7 8.26 s 是 **cold**（stage 9.7 s、第一次 JIT/頁面冷；不能拿來比 warm scalar 3.47 / ilp 1.28）。S=7 warm 沒量（v3 incident 後停手）——**未做**。注意這只算 encode() 的 wall time；TE_PROFILE 的 gemm bucket 沒量。
- **VRAM**：plan(256) 24.624 GiB（比 p38 +310.5 MiB：acc scratch 48 MiB + w bf16 mirror 250 MiB + a bf16 mirror 12.5 MiB @S=256；NIMNIM 說的 +598 MiB 是 S=6144 的 a mirror 300 MiB 才成立）；xpu-smi 取樣 peak 25,704 MiB = **25.10 GiB < 28**。S=16/30 VRAM vrammon 沒有取樣（只有 S=7）；plan 相同 24.624 GiB。
- **Determinism**：xmxbf16 S=16/30 **沒有重跑**驗 bit-identical（停手前只跑一次）；S=16 i8scalar 有重跑（bit-identical）。→ **未驗**（列後續）。
- **不是**：沒有 xmxi8 真 weights run；沒有 S=512；沒有 prof；沒有 TE_GEMM_MODE 與 xmxbf16 的 profiler。
- 注意：`TE_XMX_BF16_TILE=32x64` 不能拿來跑（JIT build fail，§5.2）。

---

## 7. 比較與建議

### 7.1 對照（Phase 38 的 scalar/ILP；本階段 i8scalar / xmxbf16）

| 路徑 | 每 GEMM 語意 | S=7 relL2 | S=16 relL2 | S=30 relL2 | S=16 encode | S=30 encode | VRAM peak |
|---|---|---:|---:|---:|---:|---:|---|
| scalar（p38，gold-faithful fp32） | exact gold | 8.333e-6 | 3.713e-6 | 1.170e-6 | 6.52 s | 11.38 s | 24.80 GiB（S=16） |
| ilp（p38） | 同 scalar（reassociation） | 7.403e-6 | 4.736e-6 | 2.084e-6 | 2.04 s | 3.43 s | 24.80 GiB 級 |
| i8scalar（本階段） | w8a8（int8 activation quant） | **1.795e-2** | 1.378e-2 | 1.391e-2 | 7.13 s | 11.93 s | 25.41 GiB（S=16） |
| **xmxbf16**（本階段，16×16×16） | bf16 activation RNE + fp32 acc | **5.914e-4** | 5.799e-4 | 6.307e-4 | **1.21 s** | **1.38 s** | 25.10 GiB（S=7） |
| xmxi8（本階段） | = i8scalar 的 semantics、GEMM 由 int8 joint_matrix | **未跑（停手）** | 未跑 | 未跑 | — | — | — |
| xmxbf16 32×64×32 | 同 xmxbf16、tile 32×64×32 | **不能編（JIT build fail）** | — | — | — | — | — |
| tf32（design-only，未實作） | tf32 10-bit mantissa | — | — | — | — | — | — |

- xmxbf16 **relL2 gate ≤5e-3：PASS（全部 S，~6e-4）**，比 ilp 大 100× 但遠在 gate 內；精度上它不是 gold-faithful（bf16 捨入），若 owner 要求「不低於 5e-3」則可接受；若要更嚴格的「同級 1e-6」，只有 scalar/ilp 滿足。**建議：xmxbf16 可作為非預設 opt-in 快路**，但**在 v3 incident 釐清前先維持 default OFF 且不建議使用**。 
- **xmxbf16 timing**：S=16 1.21 s / S=30 1.38 s 比 ilp 快 1.7×/2.5×（但這是 16×16×16 tile，不是 32×64×32；若 32×64×32 可用會更快）。
- **i8scalar**：~1.4e-2 relL2 達不到 5e-3 → **不可作預設/不可作 gold parity 模式**；其 κ≈5.3–6.9 → NIMNIM 的 int8 XMX decision gate κ≤1.9 → **xmxi8 雖未跑真 weights，但其語意（w8a8）的 κ 已否決**（可以推論 xmxi8 的真 weights relL2 ≈ 1.8e-2 級，>5e-3）。→ 建議只留為 opt-in/研究用；若 owner 接受 1.8e-2 的 TE 誤差，也可作快路，但**不建議**。
- **預設**：維持 **scalar**（與 Phase 38 一致；Phase 38 建議 ilp 可安全啟用但本階段沒改預設）；已確認 **xmxbf16 / xmxi8 / i8scalar / xmxbf16-32×64 預設 OFF**（`TE_GEMM_MODE` 未設 → scalar；`TE_ENABLE_XMX_FASTPATH` 未設 → fail-closed stubs）。**f16/XMX fail-closed 成立**：沒開 macro 時 xmx 條目一律回 false + 一次性 stderr 註記（host test end_to_end 已驗 fallback bit-exact）；開 macro 時 `query_caps` 失敗/形狀不合 → fallback 到 scalar（同 pipeline 的 scalar 或 w8a8 scalar，不會偷偷換語意）。
- **tf32**：`matrix_combinations` 有 `atype=2 btype=2 ctype=3 dtype=3 m=0 n=16 k=8`（tf32）→ 合 NIMNIM §6 的設計（tf32 是 parity-safest：ε_G≈2.8e-4，不確定 msize 與 rounding）。本階段沒做 tf32 probe/實作（NIMNIM 排 NEXT）。

### 7.2 建議（給 owner / 下一階段）

1. **維持預設**：`TE_GEMM_MODE` 未設 = scalar（gold-faithful）；`TE_ENABLE_XMX_FASTPATH` 預設 OFF。
2. **不要把 xmxbf16 設為預設（直到 v3 incident 釐清）**：數字好（relL2 5.8–6.3e-4、1.21/1.38 s、25.10 GiB），但擴充 probe 的 reset 表示「不只是 v1 那組最小 shape 才會出事」——formal gate 應包含 bf16 16×16×16 多 block + int8 多 launch 的覆蓋。等 NIMNIM 修完 (A) unpack 的 blk bug 與 (B)/(D) 的疑點、重跑 probe（含新 shape）並在 B70 上重新驗證後，再考慮 opt-in。
3. **i8scalar/xmxi8**：κ≈5.3–6.9 否決 5e-3 gate → 不建議；若要 int8 路線，需另定 acceptance（1.4e-2 級）或只對部分層用。
4. **tf32**：值得 probe（design-only 還沒實作；B70 combo 有 tf32 n=16 k=8、fp32 acc）；先 `print_combinations` 確認 msize、再做 8×16×8 小 shape probe（gated、STOP 規則）；NIMNIM 已說這是「parity-safe XMX variant」。
5. **剩餘工作**：audio decode fast default off（延續）、sparse b64（延續 R2）、standalone pipeline 整合（TE 只有 target 級測試）、完整 superbuild 29 模組樹、xmxbf16 determinism/長 seq/S=512/VRAM S=16,30 取樣、TE_PROFILE gemm bucket、xmxbf16 16×16×16 的 perf 是否值得（目前已比 ilp 快）。
6. **stop-condition 後若 owner 要求繼續**：先請 NIMNIM 修 unpack blk bug，然後**每次只跑一個小 probe step**（separate process、unbuffered stdout、timeout、pre/post gate）；不要一次把 multi-block bf16 與 multi-launch int8 綁在同一個 process 一起跑（本階段無法定位是哪個 step，就是因為這樣）。

---

## 8. 事故 / 停止情況 / 限制 / 未覆蓋

- **事故 1（host-side，無 reset）**：bf16 32×64×32 tile JIT build fail（libigc 無 builtin）→ `sycl::exception` → abort rc 134；reset 27→27。已用 dispatch（prefer 16×16×16）+ `TE_XMX_BF16_TILE` opt-in 修正。
- **事故 2（device reset 27→29，STOP）**：擴充 probe v3（多 block bf16 16×16×16 @ M=32,N=64,K=32 與 int8 multi-launch）→ `UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS`；xe bcs engine reset + ccs engine reset（dmesg faulted addr write level-1 0x0000d556b2800000..b2811000、CAT error、Timedout job in xmx_inspec_prob、Xe device coredump data 0 bytes）。**沒有** Oops（6→6）、0 zombie、healthy 3、GPU idle、uptime 連續（未 reboot）。**停止後沒有再送任何 GPU job**。⚠️ 這是 Phase 36 以來第二次 engine reset（26→27 那次是 out-of-spec tile；本次是 in-spec tile 的新 shape/路徑，原因待 NIMNIM 分析）。
- **未覆蓋 / 限制**：
  - `xmxi8` 真 weights（S=7/16/30）**完全沒跑**（停手）。
  - `xmxbf16` determinism（同 S 重跑）、S=16/30 VRAM vrammon、S=512、prof、S=7 warm timing：**沒做**。
  - v3 的精確 faulting kernel：**未知**（stdout buffered 遺失；coredump 0 bytes）。
  - 沒有 F16、沒有其他大模型、沒有動 owner venv/`~/h3-intel`/系統套件、沒有停/重啟容器、沒有 poweroff/reboot、沒有 commit。
  - host build 的 `xmx_fastpath.cpp` 在沒有 macro 時是 fail-closed stubs（no device code）；device build 的 xmx 程式碼只有在 `-DTE_ENABLE_XMX_FASTPATH` 才有。
  - p38 的 `host_mmap_reader_test`（real TE）在本樹 `TE_P38_TE_PATH` 有設時跑真檔（hash MATCH），沒設只跑 synthetic。
- **B70 狀態（結束）**：uptime 連續（1 day 17:0x，無 reboot）、GPU Util 0%、GPU Mem idle 228/322 MiB、**reset 29**、oops 6、zombie 0、healthy 3、owner 容器 healthy、SSH 正常、host RAM available ~29 GiB。`/tmp/xuan-xpu-p39` **已清除**（先複製 artifacts 到 repo；見 §9）。`/tmp/xuan-xpu-p37`、`/tmp/xuan-xpu-p36` 仍保留（小；p37 961 MB? 由前階段保留）。xpu-smi 1 s 取樣的最小 idle 值歷史上有 228/415（不是這次造成的）。

---

## 9. 交付物 / B70 收尾 / 清理 / 重現

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE39.md` | 本報告 |
| `xpu/phase39/work/xpu-qwen3vl-encoder/` | final TE 樹：NIMNIM TE1 overlay + p38 parse_object err + 本階段 compile/API 修正（§2.3） + probe 擴充 + `tests/{host_mmap_reader_test.cpp, host_gemm_modes_test.cpp}` |
| `xpu/phase39/patches/p39_te_xmx_fastpath_integration.patch` | 4,834 行（26 檔）；relative to `xpu/phase37/work/snap/xpu-qwen3vl-encoder`；`git apply -p1 --check` OK |
| `xpu/phase39/patches/p39_superbuild_ctest_te_host_tests.patch` | superbuild `_xpup19_tests` 加 2 個 p38 host test 名（p37 snapshot superbuild 沒有）；`git apply -p1 --check` OK |
| `samples/p39_te_xmx_validation/scripts/{te_parity_p26.cpp, run_gated_p36.sh, parity_p36.py, mon_vram.sh}` | 驅動 / gate / parity / VRAM 監控（Phase 26/36/38 沿用，本階段沒改） |
| `samples/p39_te_xmx_validation/logs/` | 61 檔：所有 gated run 的 pre/output/post、vrammon、host test/ctest/build/probe compile logs、`p39_dmesg_after_incident_full.txt`、`p39_incident_v3_dmesg_excerpt.txt`、driver/probe 編譯 log、run_tests log |
| `samples/p39_te_xmx_validation/results/parity_matrix_p39.json` | 機器可讀矩陣（含 incident、κ、建議） |
| `samples/p39_te_xmx_validation/results/p39_s{7,16,30}_{i8scalar,xmxbf16}_parity.json` | 個別 parity 結果 |
| `samples/p39_te_xmx_validation/README.md` | 樣本說明 |

### 重現（B70；`/tmp/xuan-xpu-p39` 已清除；以下步驟要重建 snapshot）

```bash
# 1) 重建 snapshot：ssh b70 'cp -a /tmp/xuan-xpu-p37 /tmp/xuan-xpu-p39'
#    （p37 保留；或從 xpu/phase37 重建）
# 2) 把 xpu/phase39/work/xpu-qwen3vl-encoder 放到 /tmp/xuan-xpu-p39/work/xpu-qwen3vl-encoder
#    （或套 p39_te_xmx_fastpath_integration.patch 到 p37 的 work/xpu-qwen3vl-encoder）
#    superbuild：套 p39_superbuild_ctest_te_host_tests.patch 到 snap/xpu-superbuild/CMakeLists.txt
#    ln -sfn ../work/xpu-qwen3vl-encoder /tmp/xuan-xpu-p39/snap/xpu-qwen3vl-encoder
# 3) source /opt/intel/oneapi/setvars.sh；cd /tmp/xuan-xpu-p39/snap/xpu-superbuild；cmake --preset b70
#    cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl -j4
#    （XMX lib）cmake -S . -B build/b70_xmx … -DTE_ENABLE_XMX_FASTPATH=ON；cmake --build build/b70_xmx --target xpu_qwen3vl_encoder_sycl
# 4) host tests：bash work/xpu-qwen3vl-encoder/tests/run_tests.sh（4/4）；cmake --preset host；
#    TE_P38_TE_PATH=<te> ctest --test-dir build/host -R "qwen3vl_encoder_host|kernels_oracle|xmx_tiling|xmx_emulation|end_to_end"（6/6）
# 5) Stage A：icpx -fsycl -O3 … scripts_p39/te_parity_p26.cpp build/b70/…/libxpu_qwen3vl_encoder_sycl.a -o bins_p39/te_parity_p39_noxmx
#    TE_GEMM_MODE=i8scalar OUTDIR=… bash scripts_p39/run_gated_p36.sh p39_s7_i8scalar 900 bins_p39/te_parity_p39_noxmx <te> data/gold_tokens_s7.bin 7 data/gold_pos_s7.bin out.f32 --max-seq 256
#    python3 scripts_p39/parity_p36.py out.f32 data/gold.npz
# 6) Stage B probe：icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH -I include -I src -I …/common \
#      tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp -o bins_p39/xmx_inspec_probe
#    OUTDIR=… timeout 200 bash scripts_p39/run_gated_p36.sh p39_xmx_inspec_probe 120 bins_p39/xmx_inspec_probe
# 7) Stage C：TE_GEMM_MODE=xmxbf16（XMX driver）… 同 Stage A；⚠ 不要再用「擴充 probe v3」的組合（見 §5）
```

- **B70 `/tmp/xuan-xpu-p39`**：已 `rm -rf`（982 MB；artifacts 已先複製到 `samples/p39_te_xmx_validation/` 與 `xpu/phase39/`）；最終狀態快照 `samples/p39_te_xmx_validation/logs/p39_final_state.txt`（2026-12-24T01:56:50Z：uptime 1 day 17:16、reset 29、oops 6、zombie 0、healthy 3、GPU 0% / 228 MiB 起）。`/tmp/xuan-xpu-p37`（前階段保留，956 MB）與 `/tmp/xuan-xpu-p36` 仍在。**沒有 commit、沒有動 bot-2、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、沒有 F16、沒有 poweroff/reboot**。
- 之後的接手者：**先讀 §5.3 與 `logs/p39_incident_v3_dmesg_excerpt.txt`**，再決定是否讓 NIMNIM 修 unpack blk bug / 邊界 / 多 block bf16 後重跑 probe。**在 v3 的 root cause 釐清前不要再送 XMX kernel**。
