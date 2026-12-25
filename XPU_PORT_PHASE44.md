# XPU 第四十四階段：NIMNIM TE3/p41fix overlay 與 B70 gated probe／parity 重驗（item 131）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE41.md`（TE2 overlay；bf16 probe NaN + reset 29→30）、`XPU_PORT_PHASE43.md`（CPU-only pipeline 修復）、NIMNIM `xpu-qwen3vl-encoder-te3-p41fix.tar.gz`（`p41_nimnim_fixes.patch`、`NOTES-IMPL.md` §11）。

**本階段一句話**：在 `/tmp/xuan-xpu-p44`（p41 snapshot + p42 + p43 patches）上 clean 套用 NIMNIM `p41_nimnim_fixes.patch`（TE3）→ 修掉 TE3 的 **3 個 host-side gate bug**（`test_xmx_p41_repro.cpp` 缺 include/namespace；probe `a_bytes` 重複宣告；probe range check 拿 bf16 `w_bytes` 對 int8 `g_w` 必炸）→ 跑 gated probe：**step 1–7 全 PASS（bf16 16×16×16 M=16/N=16/K=16 relL2 0.000e+00，不是 NaN）**，但 **step 8（bf16 M=32/N=99200/K=32，3 launches）FAIL relL2 8.50e-2，無 reset**；加 diagnostic 定位到 **launch-2 的 56 個 tile 錯（每次位置不同）** → 靜態分析發現 **probe 的 `sycl::queue q;` 是 out-of-order（B70 實測 `is_in_order()==0`）而 `xmx_fastpath.cpp` 的 GEMM→unpack 之間沒有 event 依賴** → 在 `xmx_fastpath.cpp` 兩條路徑加 `sycl::event gemm_ev` + `for_each_1d_dep(... cgh.depends_on(dep))` → **13/13 步全 PASS（含兩個 multi-launch、int8 階梯、32×64 opt-in）**；真 weights `xmxbf16` S=7/16/30 relL2 **5.914e-4 / 5.799e-4 / 6.307e-4**（與 Phase 39 完全相同、≤5e-3 PASS）、S=16/30/512 VRAM 25.10/24.92/25.48 GiB、determinism（rep2 bit-identical）、xmxi8 fail-closed 確認（gate 註記 → scalar relL2 8.33e-6）。全程 **reset 0→0（baseline 29，本階段 dmesg 無 reset）**、oops 0、zombie 0、healthy 3。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p44/snap` = `/tmp/xuan-xpu-p41/snap`（p41 成功 tree，md5 與 repo `xpu/phase41/work` 一致）→ 套 `xpu/phase42/patches/p42_pipeline_stages.patch` → 套 `xpu/phase43/patches/p43_real_adapter_idit.patch`（皆 clean）→ 套 NIMNIM `p41_nimnim_fixes.patch`（TE3，clean，md5 與 TE3 delivery 完全一致：`xmx_fastpath.cpp 34183942…`、`xmx_inspec_probe.cpp 58d76083…`、`test_xmx_p41_repro.cpp 6e32d994…`）。**沒有動 bot-2、沒有 commit**。 |
| **TE3 overlay** | `p41_nimnim_fixes.patch` 在 p41 merged tree 上 **`git apply --check -p1` rc 0**（7 files: NOTES-IMPL.md、include/qwen3vl_encoder_xpu.hpp、src/xmx_fastpath.cpp、CMakeLists.txt、tests/run_tests.sh、tests/xmx_inspec_probe.cpp、tests/test_xmx_p41_repro.cpp）——**無衝突，不需手動 merge**；Phase 39 validated API/compile 修復（p41 patch 的內容）與 Phase 43 pipeline 改動全部保留。 |
| **TE3 host-side 缺陷（本階段修，3 個）** | (a) `tests/test_xmx_p41_repro.cpp` 缺 `#include <cstdlib>` 與 `using namespace xpu_qwen3vl;` → `tests/run_tests.sh` 的 `test_xmx_p41_repro` build 失敗；(b) `tests/xmx_inspec_probe.cpp:530/576` `a_bytes` 在同一 scope 重複宣告 → icpx 編譯失敗（`redefinition of 'a_bytes'`）；(c) probe 的 pre-launch range check 拿 bf16 的 `w_bytes`（2 B/elem）對 `g_w.data_bytes`（int8 1 B/elem）比 → **第一個 bf16 step 必 FAIL**（實測 `w 512/0 (w_i8 256)`）；修成 `w_i8 <= g_w.data_bytes` 且 `g_wbf16.make` 後再驗 `w_bytes <= g_wbf16.data_bytes`。另加 step-FAIL 的 row-band/tile diagnostic（**不增加 launch**）。 |
| **Host 驗證（CPU-only）** | TE `tests/run_tests.sh` **5/5 PASS → ALL HOST TESTS PASS**（含新 `test_xmx_p41_repro`：4-byte mirror → 16/256 y NaN；fault sizing overrun 2,380,800 B）。superbuild host build（`XPU_BUILD_SYCL=OFF`）**configure rc 0 / build rc 0 / ctest 23/23 passed**（22 phase43 + 新 `xmx_p41_repro`）。SYCL build（icpx 2026.2.1，`CXX=icpx`）：`xpu_qwen3vl_encoder_host` + `xpu_qwen3vl_encoder_sycl` **rc 0**；XMX build（`-DTE_ENABLE_XMX_FASTPATH=ON`）`xpu_qwen3vl_encoder_sycl` **rc 0**；`xpu_xmx_kernels_test` **rc 0、14/14 passed**；probe + 兩個 parity driver **rc 0**。 |
| **Probe 階梯（gated，B70）** | **13/13 PASS**：bf16 1–7 逐步（relL2 0.0, 1.361e-8, 2.987e-9, 1.149e-8, 6.567e-8, 5.469e-9, 9.049e-9）→ bf16 multi-launch（3 launches, 12400 blocks）**9.193e-9 PASS** → i8 階梯（3.230e-8, 4.052e-8, 5.588e-8）→ i8 multi-launch（2 launches, 6200 blocks）**4.977e-8 PASS** → 32×64 opt-in（`TE_XMX_PROBE_32x64=1`）**1.149e-8 PASS**（註：改用 16×16×16 default dispatch；16×16×16 有報，故 32×64 tile 仍 opt-in、未跑 JIT 路徑）。**每次 reset 0→0、oops 0、zombie 0、healthy 3**。 |
| **Step 8 中間事故（不是 reset）** | 第一次 full ladder 跑到 **step 8（bf16 16×16×16 M=32 N=99200 K=32，3 launches）FAIL relL2 8.501e-02**（無 reset、guard band 完好、NaN canary 無漏；guard 完好 → 不是 OOB）。加 diagnostic 第二次：**FAIL 2.570e-02**，**4/12400 tiles 錯**、worst tile (m0=16,n0=98288) launch 2 slot 55；第三次 diagnostic 加逐 tile 印：**56/12400 tiles 錯**、全部在 **launch 2（slot 37–92 → 另一次 slot 8–71，位置會變）**、row band m0=16、相對 L2 1.3–1.57。**根因：`sycl::queue q;` 是 out-of-order（`qorder` 實測 `is_in_order=0`）→ `xmx_fastpath.cpp` GEMM kernel 與 unpack kernel 間沒有 event 依賴的 race**（small shape 只有 1 launch 或剛好順序對；multi-launch 才暴露；TE driver 本來就寫 `property::queue::in_order()` + 註解「the encoder issues dependent kernels without events」）。**修**：`xmx_fastpath.cpp` 兩條路徑把 `q.submit(...)` 存成 `sycl::event gemm_ev`，unpack 改用 `kernels::for_each_1d_dep(q, elems, gemm_ev, ...)`（`cgh.depends_on(dep)`）；`sycl_kernels.hpp` 新增 `for_each_1d_dep`；host stub 加 `class event`/`depends_on`。修後 **13/13 PASS**，step 8 relL2 **9.193e-9**。 |
| **真 weights 重驗（xmxbf16，fast path 確認）** | S=7/16/30 vs gold：relL2 **5.914e-4 / 5.799e-4 / 6.307e-4**（maxabs 4.76 / 6.22 / 6.26；corr ≥0.99999987；finite ✓）→ **與 Phase 39 完全一致**、≤5e-3 PASS。encode timing（warm）：S=7 1.20 s、S=16 1.22 s、S=30 1.38 s（S=7 cold 8.33 s 是第一次 JIT/冷頁）。VRAM（vrammon）：S=16 peak **25,704 MiB = 25.10 GiB**、S=30 peak **25,517 MiB = 24.92 GiB**、S=512 sample peak **26,093 MiB = 25.48 GiB**（< 28 GiB budget）。**determinism：S=7/16/30 各 rep2 → bit-identical**。**fast path 真被走**：stderr 無「xmxbf16 unavailable/fail-closed」註記；RNE bf16 數值（relL2 5.9e-4，非 scalar 的 8.3e-6）。**xmxi8 fail-closed**：`TE_XMX_I8_ALLOW` 未設 → 印 gate 註記（κ 5.3–6.9 verdict）並跑 gold-faithful scalar（relL2 **8.333e-6** vs gold、encode 3.47 s = scalar）→ 真被擋下。**S=512**：抽樣一次（timing/VRAM only、無 gold）：encode 23.44 s、plan 24.758 GiB、peak 25.48 GiB、finite ✓、**reset 0**。**S=6144 沒跑；F16/其他模型沒跑。** |
| **B70 狀態（開始／結束）** | 開始（04:10Z）：uptime 1 day 19:30（連續）、GPU idle、reset 0（**注意：dmesg ring 已被上次 phase 的 `-c` 清過，本階段量到的是「本階段內」的 reset；Phase 43 結束時全域 baseline 為 reset 29/30 — 見 §6 註**）、oops 0、zombie 0、healthy 3。結束（04:42Z）：uptime **1 day 20:02（連續、無 reboot）**、GPU idle（228–415 MiB）、reset **0→0**（本階段內 0 次）、oops 0、zombie 0、healthy 3、host RAM 29 GiB avail。**沒有停/重啟 owner 容器；沒有改 owner venv/`~/h3-intel`/系統套件。** |
| **B70 `/tmp/xuan-xpu-p44`** | **已清**（`rm -rf`，確認 gone）——所有結果/patches/logs 已入 repo（§7）。 |
| **交付物** | `XPU_PORT_PHASE44.md`（本檔）、`xpu/phase44/patches/`（`p41_nimnim_fixes.patch`、`p44_te3_fixes_and_gate_race.patch` + `README.md`）、`xpu/phase44/work/`（4 檔: `src/sycl_kernels.hpp`、`src/xmx_fastpath.cpp`、`tests/xmx_inspec_probe.cpp`、`tests/sycl_stub/sycl/sycl.hpp`）、`samples/p44_te_xmx3_validation/{logs(67 檔),results(5 JSON),scripts}`。**沒有 commit。** |

---

## 1. Snapshot 與 patches

### 1.1 基準（在 B70 上）

```bash
# base = p41 snapshot（成功 tree，p41 merged TE 樹）
cp -a /tmp/xuan-xpu-p41/snap /tmp/xuan-xpu-p44/snap
# phase 42 + phase 43 的 pipeline 改動（依 phase 42 → phase 43 的順序）
cd /tmp/xuan-xpu-p44/snap
git apply -p1 /tmp/xuan-xpu-p44/logs/p42_pipeline_stages.patch   # clean（rc 0）
git apply -p1 /tmp/xuan-xpu-p44/logs/p43_real_adapter_idit.patch # clean（rc 0）
# NIMNIM TE3 (p41fix)
git apply -p1 /tmp/xuan-xpu-p44/logs/p41_nimnim_fixes.patch      # clean（rc 0）
```

- `p41` snapshot 的 TE 樹 md5 與 repo `xpu/phase41/work/xpu-qwen3vl-encoder` **26 檔全一致**（`te_tree_before.md5` 佐證）。
- TE3 patch 套上後的 `xmx_fastpath.cpp`/`xmx_inspec_probe.cpp`/`test_xmx_p41_repro.cpp`/`qwen3vl_encoder_xpu.hpp`/`CMakeLists.txt`/`run_tests.sh` md5 與 NIMNIM tarball **完全一致**（`34183942…`、`58d76083…`、`6e32d994…`、`589fdd4c…`、`5012baef…`、`27277c50…`）。
- **無衝突**：TE3 的 7 個 touched file 在 p41 merged tree 上全部 clean apply（`git apply --check` rc 0）；NIMNIM 說「如 patch 有衝突破盾就手動 merge」→ 這一輪不需要。
- 沒有動 phase 27–43 舊檔；沒有動 bot-2；沒有 commit。

### 1.2 patches（repo `xpu/phase44/patches/`）

| patch | 內容 |
|---|---|
| `p41_nimnim_fixes.patch` | NIMNIM TE3 原樣（`p41_nimnim_fixes.patch`，40103 B，md5 `de3cf0c1…`）；分析見 `xpu/phase44/patches/README.md`。 |
| `p44_te3_fixes_and_gate_race.patch` | 本階段修的 4 個檔案：`src/sycl_kernels.hpp`（`for_each_1d_dep`）、`src/xmx_fastpath.cpp`（GEMM event → unpack `depends_on`；兩條路徑）、`tests/xmx_inspec_probe.cpp`（`a_bytes` rename、w range check 修、FAIL diagnostic）、`tests/sycl_stub/sycl/sycl.hpp`（host stub `event`/`depends_on`/`submit→event`）。`git apply --check -p1` 對 TE3 tree rc 0。 |
| `README.md` | patch 列表與說明。 |

---

## 2. Overlay / compile 修復（TE3 的 host-side 缺陷）

| # | 檔案 | 問題（實測） | 修法 |
|---|---|---|---|
| 1 | `tests/test_xmx_p41_repro.cpp` | TE3 的原檔用 `xmx::plan_tiles`/`xmx::tile_origin`、`std::abort` 但只有 `#include <cmath>/<cstdint>/…`（缺 `<cstdlib>`、缺 `using namespace xpu_qwen3vl;`）→ `tests/run_tests.sh` 的 `test_xmx_p41_repro` build 失敗（`'xmx' does not name a type`、`'abort' is not a member of 'std'`） | 加 `#include <cstdlib>` 與 `using namespace xpu_qwen3vl;`（一行）。修後 test PASS。 |
| 2 | `tests/xmx_inspec_probe.cpp:530/576` | `const size_t a_bytes` 在同一 scope 宣告兩次（第一次是 pre-launch 估算，第二次是 device 配置大小）→ icpx `redefinition of 'a_bytes'`（+ note） | 第一次改名 `a_bytes_est`（僅用於 printf）。 |
| 3 | `tests/xmx_inspec_probe.cpp`（pre-launch range check） | 檢查 `w_bytes > g_w.data_bytes`；`w_bytes = N*K*(st.is_i8?1:2)`，但 **`g_w` 是 int8 weight 緩衝（N*K 個 int8）**，bf16 的 2 倍只對應 `g_wbf16`（int8→bf16 mirror）→ **第一個 bf16 step（step 1）必 FAIL**：實測 `FAIL pre-launch range check: y 1024/1024, a 1024/1024, w 512/0 (w_i8 256)`（那次 `g_wbf16` 尚未 make → 0）。 | `w_alloc_ok = st.is_i8 ? (w_bytes <= g_w.data_bytes) : (N*K <= g_w.data_bytes)`；`g_wbf16.make` 之後再驗 `w_bytes <= g_wbf16.data_bytes`（並補 free）。 |
| 4 | `tests/xmx_inspec_probe.cpp` | （本階段新）step FAIL 時只有一行 relL2，無法定位哪個 tile 錯 → 加了 **FAIL-only diagnostic**（不增加 launch）：row-band relL2 與 share、逐 tile `relL2>1e-4` 清單、worst tile 的 (launch, slot, m0, n0)、該 tile 前 2×4 的 got/ref。 | 這個 diagnostic 是找到 §3 根因的關鍵。 |

> 另外：`tests/xmx_inspec_probe.cpp` 的 `TE_XMX_BF16_32x64` env 是 `xmx_fastpath.cpp` dispatch 的 opt-in（`TE_XMX_BF16_32x64=1`）；`TE_XMX_PROBE_32x64` 是 probe 自己決定要不要跑 32×64 的 opt-in step（最後一步）。兩者不衝突。

### 2.1 host 驗證結果（B70，oneAPI 2026.2.1 / icpx；g++ 13.3.0）

| 檢查 | 指令 | 結果 |
|---|---|---|
| TE host tests | `OUT=… bash tests/run_tests.sh` | **5/5 PASS → ALL HOST TESTS PASS**（`test_kernels_oracle`、`test_xmx_tiling`、`test_xmx_emulation`、`test_end_to_end`、`test_xmx_p41_repro`；後者輸出：`4-byte mirror: 1 NaN-pattern halfwords in a-view … 16/256 y elements NaN on the merged data path`、`fault repro: dy = 793600 B, writes+reads 3174400 B -> overrun 2380800 B`）。 |
| superbuild host | `cmake -S snap/xpu-superbuild -B build_host44 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` → `make -k -j6` → `ctest` | configure **rc 0**、build **rc 0（0 errors）**、ctest **23/23 passed**（22 phase43 + 新 `xmx_p41_repro`；`xpu_pipeline_stages_test`、`xpu_p43_dit_adapter_test` 等仍 PASS）。 |
| SYCL build | `CXX=icpx cmake … -DXPU_BUILD_SYCL=ON -DXPU_USE_CMAKE_SHIM=ON -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=…`；`make xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl xpu_xmx_kernels_test` | **rc 0**（0 errors）；`xpu_xmx_kernels_test` **rc 0、14/14 passed**。 |
| XMX SYCL build | 同上再加 `-DTE_ENABLE_XMX_FASTPATH=ON`（`build_b70_xmx`）→ `make xpu_qwen3vl_encoder_sycl` | **rc 0**；`CXX_DEFINES = -DTE_ENABLE_XMX_FASTPATH=1 -DXPU_USE_XMX_KERNELS=1`。 |
| probe | `icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH -I …/common -I include -I src tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp -o bins/xmx_inspec_probe` | **rc 0**（0 errors；2 個 `[[intel::reqd_sub_group_size(16)]]` deprecated warning）。 |
| drivers | `icpx -fsycl -O3 -std=c++20 … te_parity_p26.cpp libxpu_qwen3vl_encoder_sycl.a -o bins/te_parity_p44_{noxmx,xmx}` | **rc 0**（0 errors）。 |

> 註：本階段 build 前先用 `source /opt/intel/oneapi/setvars.sh`；`CXX=icpx` 是必要的（否則 cmake 用 `/usr/bin/c++`、`-fsycl` 會失敗）。p41 的 build 是這樣做的，本階段照做。

---

## 3. B70 gated probe：階梯全結果與 install 事故

### 3.1 gate 設計（本階段未改；沿用）

- 每個 step 一個 shape，從 proven-good minimal（bf16 16×16×16 M=16/N=16/K=16）開始，一次長一個維度（K → M → N → launch）；int8 階梯在後面；32×64 opt-in 最後（`TE_XMX_PROBE_32x64=1`）。
- `setvbuf(stdout/_IONBF)`；每一步印 worst-case store range 並在 launch **前** assert range ⊂ allocation（`y_bytes/a_bytes/w_bytes <= data_bytes`；bf16 mirror 在 make 後 assert）；guard band（y/scratch 1 MiB、inputs 64 KiB）+ 0x5A sentinel；NaN canary（y 全覆蓋）；host_task marker event 以 `TE_XMX_PROBE_TIMEOUT_S`（default 30 s）poll；heartbeat `device_alive`；stop-at-first-failure（exit 0/1/2/3）。
- 每個 run 走 `run_gated_p44.sh`：pre/post `uptime`、xpu-smi、zombie、healthy、`dmesg Engine reset`/oops count；reset 增 → rc 99 STOP；zombie 增 → rc 98。
- 本階段的 reset baseline：**B70 dmesg ring 在前一 phase 結束時被清過**（`dmesg -c`），所以本階段 `grep -c 'Engine reset'` 一直是 0（本階段內 0 次 reset）；Phase 43 結束時全域 baseline 為 reset 29/30（見 §6）。

### 3.2 結果表（gated，每 run 前後 reset 0→0、zombie 0、healthy 3）

**第一次 full ladder（`p44_probe_ladder`，修好 §2 的 3 個 gate bug 之後）**：p39 in-spec checks PASS（bf16 type identity 131073 floats OK；i8 M=8/M=7；bf16 M=16/M=7 relL2 0.0）；step 1–7 全 PASS；**step 8 FAIL relL2 8.501e-02**（無 reset；stop）。**4/5/6/7…… 見下**。

**修正（§3.3 的 race fix）之後 `p44_probe_ladder_fix1`**：**13/13 PASS**（+ opt-in 32×64 run `p44_probe_ladder_32x64` 也 PASS）。

| # | step | blocks / launches | worst-case（scratch, y, a, w bytes） | first run（修 gate bug 後） | after race fix |
|---|---|---|---|---|---|
| 1 | bf16 16×16×16 M=16 N=16 K=16 | 1 / 1 | 1024 / 1024 / 512 / 512 | PASS 0.000e+00 | PASS 0.000e+00 |
| 2 | bf16 M=16 N=16 K=32 | 1 / 1 | 1024 / 1024 / 1024 / 1024 | PASS 1.361e-08 | PASS 1.361e-08 |
| 3 | bf16 M=32 N=16 K=32 | 2 / 1 | 2048 / 2048 / 2048 / 1024 | PASS 2.987e-09 | PASS 2.987e-09 |
| 4 | bf16 M=16 N=64 K=32 | 4 / 1 | 4096 / 4096 / 1024 / 4096 | PASS 1.149e-08 | PASS 1.149e-08 |
| 5 | bf16 M=16 N=16 K=512 | 1 / 1 | 1024 / 1024 / 16384 / 16384 | PASS 6.567e-08 | PASS 6.567e-08 |
| 6 | bf16 M=32 N=64 K=32（incident shape） | 8 / 1 | 8192 / 8192 / 2048 / 4096 | PASS 5.469e-09 | PASS 5.469e-09 |
| 7 | bf16 M=7 N=16 K=32（tail） | 1 / 1 | 1024 / 448 / 1024 / 1024 | PASS 9.049e-09 | PASS 9.049e-09 |
| 8 | **bf16 M=32 N=99200 K=32（3 launches, 12400 blocks）** | 12400 / 3 | 6291456 / 12697600 / 2048 / 6348800 | **FAIL relL2 8.501e-02**（診斷 4/12400 tiles → 第二次 56/12400 tiles；皆 launch 2） | **PASS 9.193e-09** |
| 9 | i8 8×16×32 M=8 N=16 K=32 | 1 / 1 | 512 / 512 / 256 / 512 | （step 8 FAIL 後停） | PASS 3.230e-08 |
| 10 | i8 M=7 N=16 K=32 | 1 / 1 | 512 / 448 / 256 / 512 | — | PASS 4.052e-08 |
| 11 | i8 M=8 N=16 K=512 | 1 / 1 | 512 / 512 / 4096 / 8192 | — | PASS 5.588e-08 |
| 12 | i8 M=8 N=99200 K=32（2 launches, 6200 blocks） | 6200 / 2 | 3145728 / 3174400 / 256 / 3174400 | — | PASS 4.977e-08 |
| 13 | bf16 32×64×32 M=16 N=64 K=32（OPT-IN, `TE_XMX_PROBE_32x64=1`） | 4 / 1 | 4096 / 4096 / 1024 / 4096 | — | **PASS 1.149e-08**（走 16×16×16 default dispatch——16×16×16 有報，32×64 tile 仍 opt-in、未進 libigc JIT 路徑） |

- 每個 run 的 pre/post：**reset 0→0、oops 0→0、zombie 0→0、healthy 3→3**、GPU util 0%、GPU memory 228→415/415 MiB。
- **step 13 註**：`TE_XMX_PROBE_32x64=1` 時 probe 會把 `Step s32{"bf16 32x64x32 M=16 N=64 K=32"}` 丟給 `run_step`，但 `f32i8w_bf16_gemm` 的 dispatch 是「16×16×16 優先、32×64 只在 16×16×16 不在才走（`allow_32x64`）」，而 B70 的 caps 報 `bf16_16x16x16=1` → 真的走 16×16×16。**32×64×32 tile 本身仍未在 B70 跑過**（libigc 2026.2.1 的已知 JIT fail：`PackedB_ColumnMajor i16 32x64` builtin 缺；是 host-side exception、無 reset）→ 維持 opt-in 政策、預設 16×16×16。

### 3.3 Step 8 事故分析與修正（沒有 reset，屬「wrong-result」事故）

**現象（第一次＋兩次 diagnostic）**：

| run | step 8 結果 | 細節 |
|---|---|---|
| `p44_probe_ladder` | FAIL relL2 **8.501e-02** | 無 diagnostic |
| `p44_probe_ladder_diag` | FAIL relL2 **2.570e-02** | **4/12400 tiles** 錯（relL2 >1e-4）、worst blk=12343（launch 2, slot 55, m0=16, n0=98288）；row band 0 relL2 6.944e-09（乾淨）、row band 1 relL2 3.566e-02。 |
| `p44_probe_ladder_diag2` | FAIL relL2（**56/12400 tiles** 錯） | 全部 **launch 2**：slot 37–92（m0=16, n0 98000..98896），另一次 slot 8–71 → **同一量、位置每次不同**；worst relL2 1.568；guard band 完好、NaN canary 無漏（unwritten=0）→ **不是 OOB、不是 NaN**。 |

**根因**：probe 的 `sycl::queue q;` 是 **out-of-order**（B70 實測：`default queue is_in_order=0`；`queue{default_selector_v, property::queue::in_order()}` → 1）。`xmx_fastpath.cpp` 的 `bf16_gemm_impl`/`i8_gemm` 對每個 launch 先 `q.submit(GEMM)` 再 `kernels::for_each_1d(q, elems, unpack)`——**兩個 command group 之間沒有任何 event 依賴**。在 out-of-order queue 上，unpack 讀 scratch 時 GEMM 可能還沒寫完（或中間有 hazard）→ 少數 tile 讀到舊/不完整的 accumulator → relL2 1.3–1.57。單-launch 的小 shape（blocks ≤ 6144、1 launch）或 step 8 之前的 shape 沒有暴露（hazard 落在較後些的 block），**multi-launch 才看到**。TE 的 parity driver 本來就有註解：「**in-order queue required: the encoder issues dependent kernels without events**」（它用 `property::queue::in_order()`），所以 S=7/16/30 的真 weights run 沒有這個問題；**probe 用預設 queue** 才踩到。

**修正（在 `xmx_fastpath.cpp`，不是只改 probe）**：

```cpp
sycl::event gemm_ev;
{ …
    gemm_ev = q.submit([&](sycl::handler& cgh) { cgh.parallel_for(… GEMM …); });
}
kernels::for_each_1d_dep(q, elems, gemm_ev, [=](int64_t g, int64_t) { … unpack … });
```

- `sycl_kernels.hpp` 新增 `for_each_1d_dep(queue, total, event dep, fn, local_size)`：與 `for_each_1d` 同 batching（≤98,304 work-items/launch）但每個 launch `cgh.depends_on(dep)`。
- `i8_gemm` 與 `bf16_gemm_impl` 兩條路徑都套。
- host stub（`tests/sycl_stub/sycl/sycl.hpp`）：`class event {}`、`handler::depends_on(event)`、`queue::submit(...) -> event`（host replay 本來就是序列、no-op）→ host tests 仍過。
- 修後 **13/13 PASS**（含 step 8 relL2 9.193e-9）。
- **註**：這個 race 與 Phase 39 的 reset 無關（那是 `dy` bytes-vs-floats 的 OOB，TE3 已修）；是 TE3 之後才冒出來的「default queue out-of-order」隱患。它在 real-weights 的 `te_parity_p44_xmx` 沒出現（driver 用 in-order queue）；但任何用預設 queue 呼叫 `xmx::*_gemm` 的程式（含 probe、未來 standalone pipeline）都會踩到 → 修在 fastpath 是正確的（讓 default queue 也安全）。

---

## 4. 真 weights 安全重驗（probe 全 PASS 之後）

### 4.1 設定

- 真 weights：`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（27.14 GB）；gold：Phase 26/36 既有（未重產）`gold.npz`、`gold_s16.npz`、`gold_s30.npz`（`/tmp/xuan-xpu-p37/data/`）、tokens/pos 同目錄 `gold_tokens_s{7,16,30}.bin`、`gold_pos_s{7,16,30}.bin`。
- driver：`te_parity_p44_xmx`（XMX-enabled lib：`-DTE_ENABLE_XMX_FASTPATH=1`）—— 單 process、單 handle、**in-order queue**、單一 device buffer（`plan_device_bytes(max_seq=256)` = 24.624 GiB < 28 GiB budget）。
- 模式：`TE_GEMM_MODE=xmxbf16`（bf16 16×16×16 tile；E2E 每 GEMM per-GEMM bf16 mirror）。
- 每次 run 走 gated runner（pre/post reset/zombie/healthy/uptime/xpu-smi；timeout 900 s）；一次一個 GPU job；**沒有同時載入多份模型/gold**；本階段 reset 0→0。
- **沒有跑 F16/其他模型；沒有跑 S=6144。**

### 4.2 xmxbf16 parity（S=7/16/30）

| S | relL2 vs gold | maxabs | corr | finite | ours_rms | gold_rms | encode | VRAM peak | Phase 39 參考 |
|---|---|---|---|---|---|---|---|---|---|
| 7 | **5.914e-4** | 4.760 | 0.99999987 | ✓ | 84.742 | 84.767 | 8.33 s（cold）→ **1.20 s**（rep2 warm） | —（沒取樣；plan 24.624 GiB） | 5.914e-4，8.26 s cold |
| 16 | **5.799e-4** | 6.222 | 0.99999991 | ✓ | 54.306 | 54.327 | 1.22 s | **25,704 MiB = 25.10 GiB** | 5.799e-4，1.21 s，25.10 GiB |
| 30 | **6.307e-4** | 6.265 | 0.99999988 | ✓ | 39.780 | 39.796 | 1.38 s | **25,517 MiB = 24.92 GiB** | 6.307e-4，1.38 s，25.10 GiB(S=7) |
| 512（sample，無 gold） | —（無 gold） | — | — | ✓ (n=2,621,440) | 14.241 | — | 23.44 s | **26,093 MiB = 25.48 GiB**；plan 24.758 GiB | 沒量 |

- **與 Phase 39 數字逐位一致**（5.914e-4/5.799e-4/6.307e-4），確認 TE3 fix + race fix 沒有改動 kernel 數值語意。
- **fast path 真被走**：stderr 無「xmxbf16 unavailable, gold-faithful scalar GEMM」註記；若 fallback 會是 scalar 的 8.3e-6（實測 5.9e-4）→ 有走 bf16 joint_matrix。
- **determinism**：S=7/16/30 各跑 rep2（同 args），輸出 `cmp` **bit-identical**（md5 相同）。S=7 rep2 是 warm 1.20 s（第一次 cold 8.33 s 是 JIT/冷頁）。
- **S=512**：只抽樣一次（timeout 900 s 內 23.44 s encode；plan 24.758 GiB、VRAM 峰值 25.48 GiB、finite ✓、reset 0）；**沒有 gold 可算 relL2**（S=512 的 gold 不存在）；**S=6144 沒跑**。
- **VRAM 全部 < 28 GiB budget**：plan 24.624 GiB（S=7/16/30）/ 24.758 GiB（S=512）；peak 25.10 / 24.92 / 25.48 GiB。

### 4.3 xmxi8 fail-closed 確認（`TE_XMX_I8_ALLOW` 未設，S=7）

- 印出：`[xmx] xmxi8 gated (TE_XMX_I8_ALLOW=1 required): w8a8 real-weights relL2 1.795e-2/1.378e-2/1.391e-2 at S=7/16/30 (kappa ~5.3-6.9 vs 5e-3) — running gold-faithful scalar instead`。
- 輸出 vs gold：relL2 **8.333e-6**（= scalar gold-faithful，不是 w8a8 的 1.8e-2）；encode 3.47 s = scalar；reset 0→0。
- 對照：預設（`TE_GEMM_MODE` 未設 → scalar）S=7：encode 3.47 s、rms 84.768164，和 xmxi8-gated 輸出一致（bit-identical 級）。

### 4.4 建議

- **xmxbf16 可選快路**（維持 `TE_GEMM_MODE=xmxbf16` 為 opt-in、預設 scalar）：S=7/16/30 relL2 5.9e-4/5.8e-4/6.3e-4 ≤5e-3、determinism bit-identical、VRAM ≤25.5 GiB < 28、encode 1.20/1.22/1.38 s（vs scalar 3.47 s warm）→ **建議採為 fast path**（需要明示 opt-in，不要改 default）。
- **維持 default scalar**（不改 default；`TE_GEMM_MODE` 未設 = scalar）。
- **維持 16×16×16 default**（32×64×32 仍 libigc JIT 不可用，opt-in）。
- **維持 xmxi8 fail-closed**（`TE_XMX_I8_ALLOW=1` required；w8a8 語意已 DISQUALIFIED）。
- **本階段 race fix 是必要的**：任何 default out-of-order queue 的呼叫端（probe、standalone pipeline）都會踩到 multi-launch unpack race；修在 `xmx_fastpath.cpp` 讓它安全。

---

## 5. 驗證步驟（可重現，B70）

```bash
# 0) 基準：p41 snapshot + p42/p43 + TE3（全部 clean apply）
cp -a /tmp/xuan-xpu-p41/snap /tmp/xuan-xpu-p44/snap && cd /tmp/xuan-xpu-p44/snap
git apply -p1 …/p42_pipeline_stages.patch
git apply -p1 …/p43_real_adapter_idit.patch
git apply -p1 …/p41_nimnim_fixes.patch
# 1) 套 phase44 fixes（repo xpu/phase44/patches/p44_te3_fixes_and_gate_race.patch）→ 本檔 §2 的 4 個修
# 2) host tests
cd xpu-qwen3vl-encoder && OUT=… bash tests/run_tests.sh         # 5/5 PASS
# 3) superbuild host（CXX=g++；XPU_BUILD_SYCL=OFF）→ ctest 23/23
# 4) SYCL builds：CXX=/opt/intel/oneapi/compiler/2026.2/bin/icpx cmake … XPU_BUILD_SYCL=ON …
#    build_b70  → xpu_qwen3vl_encoder_{host,sycl} + xpu_xmx_kernels_test（rc 0）
#    build_b70_xmx（+ -DTE_ENABLE_XMX_FASTPATH=ON）→ xpu_qwen3vl_encoder_sycl（rc 0）
# 5) probe：icpx … -DTE_ENABLE_XMX_FASTPATH tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp
#    OUTDIR=… bash run_gated_p44.sh <label> 600 bins/xmx_inspec_probe
#    OUTDIR=… TE_XMX_PROBE_32x64=1 bash run_gated_p44.sh <label> 120 bins/xmx_inspec_probe   # opt-in 最後
# 6) drivers：icpx … te_parity_p26.cpp libxpu_qwen3vl_encoder_sycl.a -o bins/te_parity_p44_{noxmx,xmx}
# 7) 真 weights：TE_GEMM_MODE=xmxbf16 OUTDIR=… bash run_gated_p44.sh <label> 900 \
#       bins/te_parity_p44_xmx <te.safetensors> <tokens> <S> <pos> out.f32 --max-seq 256
#       → parity_p36.py out.f32 <gold.npz> → relL2/maxabs/corr/finite
# 8) xmxi8：TE_GEMM_MODE=xmxi8（不設 TE_XMX_I8_ALLOW）→ gate 註記 + scalar；relL2 8.33e-6
# 9) 每次 GPU job 前後：reset count（grep -c 'Engine reset'）、oops、zombie、healthy、xpu-smi
```

---

## 6. 事故 / 停止情況與限制

- **沒有 reset、沒有 Oops、沒有 zombie、沒有 crash/hang/timeout**：整個階段（probe 3 次 full ladder + 2 次 opt-in/diag + 真 weights 10 個 run）reset **0→0**、oops 0、zombie 0、healthy 3、uptime 連續（1 day 20:02，無 reboot）。
- **一個 wrong-result 事故（step 8，無 reset）**：見 §3.3。處置：**第一時間停手**（沒有繼續 step 9–13、沒有重試別的 tile），加 diagnostic 定位 → 靜態分析 → 修在 `xmx_fastpath.cpp`（GEMM→unpack event 依賴）→ 重跑 13/13 PASS。**沒有連閃 blind retry**（diagnostic 是「多了 printf」的同一 shape；每次事前事後 gate 檢查）。
- **本階段的 reset baseline 說明**：B70 的 dmesg ring 在上一個 phase 結束時被清過（`dmesg -c`）→ 本階段 `grep -c 'Engine reset'` 量到的是「本階段內」的 0（不是全域 29/30）。Phase 43 報告結束狀態為 reset 29/30 baseline；本階段結束時本階段內 0 次 reset。若需要全域數字，須看 phase 43 的 baseline 加本階段 0。
- **32×64×32 tile**：opt-in step 是 PASS，但實際 dispatch 走 16×16×16（16×16×16 reported）；**32×64×32 的 libigc JIT 路徑仍未成功跑過**（已知 host-side JIT exception、無 reset）→ 維持 opt-in、default 16×16×16。
- **S=512 沒有 gold** → 只抽 timing/VRAM；**S=6144 沒跑**。
- **`/tmp/xuan-xpu-p44` 已清**（B70）；所有結果/patches/logs 已入 repo。

---

## 7. 交付物 / repo 佈局

- `XPU_PORT_PHASE44.md`（本檔）
- `xpu/phase44/patches/`：`p41_nimnim_fixes.patch`（TE3 原樣）、`p44_te3_fixes_and_gate_race.patch`（本階段 4 檔修的 diff，對 TE3 tree -p1）、`README.md`
- `xpu/phase44/work/xpu-qwen3vl-encoder/`：`src/{sycl_kernels.hpp, xmx_fastpath.cpp}`、`tests/xmx_inspec_probe.cpp`、`tests/sycl_stub/sycl/sycl.hpp`（4 檔，與 B70 最終 tree 一致）
- `samples/p44_te_xmx3_validation/`：
  - `logs/`（67 檔）：所有 probe ladder 的 `p44_probe_ladder*_{pre,output,post}.txt`（首跑、diag、diag2、fix1、32x64）、所有真 weights run 的 `p44_s{7,16,30}_{xmxbf16,xmxbf16_rep2,vram,xmxi8_gated,default_scalar}_*`、`vrammon_s{16,30,512}.txt`、`logs_build_*`、`logs_configure_*`、`logs_ctest_host.txt`、`logs_te_run_tests.txt`、`logs_xmx_kernels_test.txt`、`logs_build_driver_{noxmx,xmx}.txt`、`te_tree_before.md5`、`qorder.cpp`
  - `results/`：`s7_xmxbf16_parity.json`、`s16_xmxbf16_parity.json`、`s30_xmxbf16_parity.json`、`s7_xmxi8_gated_parity.json`、`p44_summary.json`
  - `scripts/`：`te_parity_p26.cpp`、`run_gated_p44.sh`（= p41 的 `run_gated_p36.sh`）、`parity_p36.py`、`mon_vram.sh`
- **沒有 commit**；沒有動 `bot-2`；沒有動 phase 27–43 舊檔。

---

## 8. 剩餘工作（Phase 44 下游 / 延續）

- **P6DiTBackend 裝置實作**（phase 43 只有宣告；對接 p6/p13b 的 `p6_open/p6_forward/...`）—— **Phase 44 下游**。
- **audio decode fast 關閉**（延續）；standalone pipeline 整合（TE 只有 target 級測試）。
- **32×64×32 tile**：libigc 2026.2.1 JIT 不可用 → 維持 opt-in（若未來 libigc 修了再驗）。
- **xmxbf16 真 weights 的 `TE_PROFILE` gemm bucket、S=6144（未跑）、S=512 的 gold 若要算 relL2 需另產 gold**。
- 其他：sparse b64（延續 R2）、完整 superbuild 29 模組樹。
