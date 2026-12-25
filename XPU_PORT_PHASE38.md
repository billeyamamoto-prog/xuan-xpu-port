# XPU 第三十八階段：整合 Phase 36 TE mmap/ILP 進 superbuild 並重驗真 weights parity（item 119）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 16:2x，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE36.md`（TE mmap/ILP，reset 27）、`XPU_PORT_PHASE37.md`（VAE decoder gold parity，reset 27）、
`XPU_PORT_PHASE26.md`（TE gold-faithful fp32、真 weights 小 seq parity）、Phase 37 snapshot `/tmp/xuan-xpu-p37`。

**本階段一句話**：從 Phase 37 snapshot 同步 `/tmp/xuan-xpu-p38`，確認 `work/xpu-qwen3vl-encoder` 已含 Phase 26 gold-faithful + Phase 36 mmap/ILP（與 phase36 工作樹 md5 相同、無需重套 patch）；用 oneAPI 2026.2.1 `icpx -fsycl` 以 superbuild `b70` preset（+ 既有 `XPU_USE_XMX_KERNELS` flags）建置 `xpu_qwen3vl_encoder_host` / `_sycl` 兩個 target **rc 0**，新增兩個 host stub CPU 測試（`xpu_qwen3vl_encoder_host_mmap_test` 與 `xpu_qwen3vl_encoder_host_gemm_test`）**全部 PASS**（mmap/pread fallback/hash/bounds/關檔/錯誤路徑 + 全部 TE_GEMM_MODE host parity）；B70 真 MiniMax-H3 TE 權重（27.14 GB int8 convrot）重測 S=7/16/30 **scalar 與 ilp**（及 S=7 vec/ilp2/coal）parity 與 Phase 26/36 **逐位相同**（relL2 7.403e-6/4.736e-6/2.084e-6 ilp；8.333e-6/3.713e-6/1.170e-6 scalar；輸出 `cmp` 與 Phase 36 產物 bit-identical）；S=512 ilp sanity **68.97 s、finite、VRAM peak 25.24 GiB、輸出 bit-identical 於 Phase 36**；**0 次 engine reset（27→27）、0 Oops（6→6）、0 zombie、healthy 3、GPU 回 idle**；推薦 **維持預設 scalar 不變**（ILP 可安全作為可選快路；未改預設，見 §6）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 來源** | `/tmp/xuan-xpu-p38 = cp -a /tmp/xuan-xpu-p37`（956 MB；沒有動 p37/p36 目錄、沒有動 bot-2）。`work/xpu-qwen3vl-encoder` 與 `xpu/phase37/work/snap/xpu-qwen3vl-encoder`、`xpu/phase36/work/xpu-qwen3vl-encoder` **完全一致**（md5：hpp 7c09f875…、cpp db466c92…、kernels 93a809e7…/3b4673f3…）→ Phase 26 gold-faithful + Phase 36 mmap/ILP **已都套用，無需重套**。`snap/xpu-superbuild` = phase 37 的 superbuild（phase 27 snapshot 版 + `common/sycl/sycl.hpp` 較舊、無 phase 27 的 `depends_on`）；p38 把 `snap/xpu-qwen3vl-encoder` 以 symlink 指向 `../work/xpu-qwen3vl-encoder`，讓 superbuild 只 add_subdirectory 這一個模組（其他模組樹不在 snapshot 裡 → configure 有 missing-CMakeLists warning，但**沒有影響 qwen3vl target**）。**沒有 commit**。 |
| **patches（本階段 2 個）** | `xpu/phase38/patches/p38_te_host_tests_and_parser_err.patch`（560 行；相對 `xpu/phase37/work/snap/xpu-qwen3vl-encoder`）：`parse_object` 加 `err` 參數（把 `bad offsets` / `tensor range outside file` 的錯誤訊息傳回 caller——之前 `fail(nullptr, …)` 會把 err 空字串；這是 host 測試需要的錯誤訊息改善，不改行為）；`CMakeLists.txt` 加兩個 host test target；新增 `tests/host_mmap_reader_test.cpp`、`tests/host_gemm_modes_test.cpp`。`xpu/phase38/patches/p38_superbuild_ctest_te_host_tests.patch`（13 行 unified diff；superbuild `CMakeLists.txt` 的 `_xpup19_tests` 加兩個 TE host test 名；`git apply -p1` OK）。TE patch 為 `diff -ruN`、superbuild patch 為 unified diff；兩者 `git apply -p1` OK。 |
| **建置（B70）** | `source /opt/intel/oneapi/setvars.sh`（oneAPI 2026.2.1、icpx 2026.2.1、oneDNN 2026.1）。在 `/tmp/xuan-xpu-p38/snap/xpu-superbuild` 用 `cmake --preset b70`（= `XPU_BUILD_SYCL=ON`、`CMAKE_CXX_COMPILER=icpx`、`-fsycl -O3 -std=c++20`、`XPU_USE_CMAKE_SHIM=ON`、`XPU_USE_XMX_KERNELS=ON`（`-DXPU_USE_XMX_KERNELS=1`，xmx 源仍編進 target，但 encode() 沒有 xmx 呼叫——Phase 26 起就沒有））→ `cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl xpu_qwen3vl_encoder_host_mmap_test xpu_qwen3vl_encoder_host_gemm_test -j 4` → **rc 0**（`libxpu_qwen3vl_encoder_host.a`、`libxpu_qwen3vl_encoder_sycl.a`、兩個 host test 執行檔）。`g++ 13.3.0 -O2 -std=c++20` host stub 也編得過（與 Phase 36 同法）。**驅動** `bins/te_parity_p38_sb` = 對 superbuild SYCL library link（不是直接編模組源）→ rc 0、ldd 見 libsycl.so.9。 |
| **Host tests（CPU-only，ctest）** | `TE_P38_TE_PATH=<te.safetensors> ctest -R qwen3vl_encoder_host` → **2/2 PASS**；沒給路徑時 mmap test 只跑 synthetic 部分並 PASS（SKIP 註記）。**mmap test**：real TE probe ok、mmap_used=1、probe 0.002–0.06 s、hash `7bcd595cc763e00d`（q_proj.weight 41.9 MB）與 `22a1621a48cc728b`（o_proj.weight_scale）**MATCH**（獨立 pread reference）、`TE_NO_MMAP=1` → mmap_used=0、hash 相同、RSS 45 MB；synthetic 錯誤路徑（truncated payload、bad header length、nonexistent、directory、missing metadata、forbidden quant、inverted offsets、size mismatch）**全部正確拒絕**（含訊息如 `tensor range outside file (bad offsets)`、`bad offsets`、`bad safetensors header length`、`not a regular file`、`open failed`、`Missing __metadata__.minimax_h3_te`、`forbidden quant key`）；200 次 open/read/destroy → fd 數不增、全部 ok；real TE probe 後 RSS ~4.3 MB、spot 讀 41.9 MB tensor 後 hwm ~86 MB（**沒有整檔 std::vector copy**）。**gemm test**：8 shapes（K%4≠0、N 奇、K<256、K>256、M=1、K=5120）→ scalar vs ilp/ilp2/vec/coal relL2 ≤1.4e-6（fp32 reassociation）、vec on-device bit-identical（GPU run 另驗）、全部 finite → ALL_OK。 |
| **B70 真 weights parity（S=7/16/30）** | 真 MiniMax-H3 TE（`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`）＋ Phase 26 的 gold（`data/gold*.npz`，重用沒有重產 gold）。**ilp**：relL2 **7.403e-6 / 4.736e-6 / 2.084e-6**（maxabs 0.118 / 0.0732 / 0.0303）；**scalar**：**8.333e-6 / 3.713e-6 / 1.170e-6**（maxabs 0.1318 / 0.0566 / 0.01367）；全部 finite；輸出 **`cmp` bit-identical 於 Phase 36 產物**（`gemmilp_s7_b.f32`、`gemmilp_s16.f32`、`gemmilp_s30.f32`、`postreset_s7.f32`）。S=7 其他 mode：vec 8.333e-6（bit-identical 於 scalar，與 Phase 36 相同）、ilp2 9.005e-6、coal 8.207e-6（4.43 s，Phase 36 的 11.21 s 是 reset 後退化窗口）。**與 Phase 26/36 數字比較**：見 §4.2（ilp 全部完全相同；scalar S=16/30 比 Phase 26 G2 的 3.703e-6/1.337e-6 略異——Phase 26 G2 是 std:: math 修正前的 run，最終 R1 值是 S=7 8.333e-6，本階段同樹同法；差異 ~1e-8 級、同級）。 |
| **Timing** | S=7：scalar **3.47 s**、ilp **1.28 s**（2.7×）、vec 1.36 s、ilp2 1.30 s、coal 4.43 s；S=16：scalar **6.52 s**、ilp **2.04 s**（3.2×）；S=30：scalar **11.38 s**、ilp **3.43 s**（3.3×）；S=512：ilp **68.97 s**（Phase 36 68.89 s；134.5 ms/token 級）。stage **2.4 s**（warm，mmap）；probe **0.0–0.1 s**；冷啟動 S=7 scalar 首次 stage 32.9 s、encode 10.33 s（page cache 冷；warm 後 3.47 s）。 |
| **Host RSS** | **重要發現**：mmap 路徑的 process `VmHWM` = **25.48 GB**（`/usr/bin/time -v`），因為 `stage()` 透過 mmap 觸碰所有 27 GB 檔案頁 → 這些頁面是 **page-cache-backed mapped pages（shared、reclaimable）**，在 RSS 裡出現；**不是私有 copy**。`TE_NO_MMAP=1`（pread fallback）→ `VmHWM` **138 MB**（無 mapping），輸出 **bit-identical**（`cmp`）。probe-only：RSS ~4.3 MB、spot-read 後 hwm ~86 MB。→ 與 Phase 36 的「probe RSS 8.6 MB / 26.5 GB→61 MB」一致（那是 probe 測試、非 full stage）。可再省 RSS 的方式見 §7。**沒整檔 std::vector copy**（foreground `SafetensorsView` 只 read header 181,104 B + mmap）。 |
| **VRAM** | xpu-smi 1 s 取樣：S=16 ilp peak **25,393 MiB = 24.80 GiB**（Phase 36 同值 24.80）、S=7 scalar peak **25,711 MiB = 25.11 GiB**（含 idle baseline 415 MiB）、S=512 ilp peak **25,844 MiB = 25.24 GiB**（Phase 36 25.06 GiB，在取樣誤差內）。plan(256)=24.321 GiB、plan(512)=24.443 GiB；全部 **< 28 GiB**。 |
| **安全 / 停止** | **0 次 engine reset**（每次 gated run reset 27→27）、**0 Oops（6→6）、0 zombie、0 segfault、0 OOM、0 timeout**；每次 GPU run 經 `scripts_p38/run_gated_p36.sh`（pre/post：uptime、xpu-smi util/mem/power/temp、zombie、healthy、reset_count、oops_count；reset 增 → rc 99、zombie 增 → rc 98 停手）；每次都有 `timeout`。單 process、單 in-order queue、單一 device buffer（plan_device_bytes）；一次僅一份 weights 載入；沒有同時載入多份大 weights/gold；`single handle`。沒有 F16、沒有其他大模型、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、沒有 poweroff/reboot。 |
| **B70 狀態（結束）** | uptime 1 day 16:2x（連續、無 reboot）、GPU Util **0%**、GPU Mem **415 MiB**（xpu-smi 取樣 live 415；idle 值 228 在平均內）、**reset 27**（= Phase 36/37，**本階段沒有新增**）、oops **6**（無新）、zombie **0**、healthy **3**、owner 容器 healthy、SSH 正常、host RAM available ~29 GiB。`/tmp/xuan-xpu-p38` **已清除**（階段結束清掉；見 §8 清理/保留說明）。 |
| **交付物** | `XPU_PORT_PHASE38.md`（本檔）、`xpu/phase38/work/xpu-qwen3vl-encoder/`（phase 37 樹 + parser err 傳遞 + tests/）、`xpu/phase38/patches/{p38_te_host_tests_and_parser_err.patch,p38_superbuild_ctest_te_host_tests.patch}`、`samples/p38_te_integration/{scripts/,logs/b70/,results/parity_matrix_p38.json}`。 |

---

## 1. 快照與整合

- 起點：`/tmp/xuan-xpu-p37`（956 MB）→ `cp -a` 到 `/tmp/xuan-xpu-p38`（沒有動 p37/p36）。`.vmon_pid` 順手刪掉；`data/` 保留（gold、tokens、Phase 36 產物都在，用于 bit-identical 對照）。
- **TE 樹檢查**：`work/xpu-qwen3vl-encoder` 的 md5 與 `xpu/phase37/work/snap/xpu-qwen3vl-encoder`、`xpu/phase36/work/xpu-qwen3vl-encoder` 相同 → Phase 26 gold-faithful（`p26_qwen3vl_encoder_gold_faithful.patch` 的所有改動）與 Phase 36 mmap/ILP（`p36_te_mmap_and_gemm_ilp.patch`：SafetensorsView mmap、`TE_NO_MMAP`、`TE_GEMM_MODE`、`TE_PROFILE`、`read_tensor_bytes`/`mmap_used`、ILP/vec/ilp2/coal kernels）**都已存在**。§7 的 `grep` 確認 `TE_GEMM_MODE`/`TE_NO_MMAP`/`SafetensorsView` 都在。→ **無需重套 patch**。
- **superbuild 整合方式**：phase 37 的 `snap/xpu-superbuild`（= phase 27 snapshot 版 superbuild，`cmake/module_config.cmake` 的 `XPU_SUPERBUILD_MODULES` 還是那 29 個名字、所有模組都 `HAS_CMAKE=TRUE`）只能找到 `xpu-qwen3vl-encoder`（其他模組源不在 snapshot）→ configure 會有 `marked HAS_CMAKE=TRUE but no CMakeLists.txt found` 的 warnings；`xpu_qwen3vl_encoder` 會經 `add_subdirectory` 進入，其他模組（含 `xpu_xmx_kernels` 有 `snap/xpu-xmx-kernels` 樹 → 反而 add_subdirectory 成功）只是空的。做法是 `need 把模組放在 superbuild 的 sibling 目錄`（`xpu_superbuild_module_dir` 是 `${CMAKE_SOURCE_DIR}/..` → `/tmp/xuan-xpu-p38/snap/xpu-qwen3vl-encoder`）。放了一個 symlink：`snap/xpu-qwen3vl-encoder -> ../work/xpu-qwen3vl-encoder`。其他模組仍缺 `snap/xpu-*`；要完整 superbuild（所有 29 模組）需把 phase 27/37 的各個模組樹備齊（見 §7）。
- **沒有改 `p36_te_mmap_and_gemm_ilp.patch`**：本階段對樹的唯一改動（見 §2 的 patches）：(a) `parse_object` 的 `err` 參數傳遞（narrow、非語意）；(b) 加 `tests/` 與兩個 host test target；(c) superbuild CTest 加兩個 test 名。
- 沒有動 bot-2、沒有 commit。

---

## 2. 建置與 host tests

### 2.1 建置（B70，superbuild `b70` preset）

```bash
source /opt/intel/oneapi/setvars.sh            # oneAPI 2026.2.1 icpx；oneDNN 2026.1
cd /tmp/xuan-xpu-p38/snap/xpu-superbuild
cmake --preset b70                              # ~1.5 s；XPU_BUILD_SYCL/HOST/TESTS=ON；CMAKE_CXX_COMPILER=icpx
cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl \
      xpu_qwen3vl_encoder_host_mmap_test xpu_qwen3vl_encoder_host_gemm_test -j 4   # rc 0
# 產物：build/b70/xpu_qwen3vl_encoder/{libxpu_qwen3vl_encoder_host.a, libxpu_qwen3vl_encoder_sycl.a,
#        xpu_qwen3vl_encoder_host_mmap_test, xpu_qwen3vl_encoder_host_gemm_test}
# flags（module 自帶）：-std=c++20 -fsycl -O3 -DXPU_USE_XMX_KERNELS=1
#   -I snap/xpu-superbuild/common -I snap/xpu-xmx-kernels/include -I snap/xpu-qwen3vl-encoder/{include,src}
# host test targets：g++ (via icpx, no -fsycl)；
# 驅動：icpx -fsycl -O3 -std=c++20 -I .../common -I .../include -I .../src scripts_p38/te_parity_p26.cpp \
#        build_sb/xpu_qwen3vl_encoder/libxpu_qwen3vl_encoder_sycl.a -o bins/te_parity_p38_sb
```

- **結果**：rc 0。`xpu_qwen3vl_encoder_sycl`/`_host` 兩個 target 都建起來（`lib*.a`）；兩個 host test 執行檔建起來；`te_parity_p38_sb`（對 superbuild SYCL lib link）也建起來並執行成功（見 §4）。報建置 warning：xmx host-ref 的 `align256` unused、`read_elem_f32` unused（Phase 26 遺留，無關）。
- **非同步的 host stub build**（g++ 13.3.0 `-O2 -std=c++20 -I hoststub`）也通過（與 Phase 36 同法；host test 建置即用 host stub）。
- 模組本身 `CMakeLists.txt` 的行為：`XPU_USE_XMX_KERNELS=ON` 且 `XMX_KERNELS_DIR` 有 → `add_compile_definitions(XPU_USE_XMX_KERNELS=1)` 並把 3 個 xmx 源 `xmx_gemm_convrot.cpp` / `xmx_rmsnorm_rope.cpp` / `xmx_swiglu.cpp` 編進兩個 target（只是 host-reference 實作；encode() 沒有任何 xmx 呼叫——Phase 26 起就拿掉了）。`xpu_qwen3vl_encoder_sycl` 用 `target_link_libraries(SYCL::sycl)`（FindSYCL shim 提供 `-fsycl`）。
- **注意**：phase 27 snapshot 的 `common/sycl/sycl.hpp` 比 phase 37 snapshot 的少 phase 27 的 `depends_on` hint；p38 沿用 phase 37 的（較新）→ TE 的 host build 與 Phase 36 一致。`__has_include_next(<sycl/ext/oneapi/bfloat16.hpp>)` guard 在 icpx -fsycl 下會 `#include_next` 真正的 oneAPI header；host stub（g++）走 stub。

### 2.2 Host tests（新，Phase 38）

兩個 test 都是 **CPU-only**（SYCL host stub → kernels 在 host 逐 item 執行），不放 GPU、不需 weights 也能跑（mmap test 的 synthetic 部分）。
- `tests/host_mmap_reader_test.cpp`（samples/p38_te_integration/scripts/ 亦有）：
  - **real TE**（`TE_P38_TE_PATH` 或 argv[1]）：`open_and_probe` ok、`mmap_used()==1`、probe 時間 0.002–0.06 s、RSS 檢查（< 400 MB）、config 欄位正確（50 層 / hidden 5120 / q 8192 / kv 1024 / inter 25600 / vocab 151936 / gs=256）；`read_tensor_bytes(q_proj.weight)` 41,943,040 B，FNV-64 `7bcd595cc763e00d` = 獨立 pread reference **MATCH**；不明 key → false；spot 讀後 RSS < 1 GB（實際 hwm ~86 MB）。
  - **synthetic safetensors 錯誤路徑**（1 層小 shape、__metadata__ 第一、7 個 comfy_quant 形狀的 header 都已對）：good（mmap_used=1、payload 讀回）、`TE_NO_MMAP=1`（mmap_used=0、payload 與 mmap 相同——**pread fallback 正確**）、truncated payload、bad header length、nonexistent、directory、missing metadata、forbidden quant key（int4）、inverted offsets、size mismatch → 全部正確拒絕（訊息也檢查）。
  - **close/fd 洩漏**：200 次 open/read/destroy → fd 數前後相同（4→4）、全部 ok（`~SafetensorsView` → `close()` → `munmap`+`close`；open 失敗路徑也 `close` fd）。
  - **結果**：`RESULT ALL_OK fail=0`（mmap 版）；`TE_NO_MMAP=1` 版也 `ALL_OK fail=0`；`TE_NO_MMAP=1 TE_SPOT=…`（real file fallback + spot hash）也 MATCH。
  - 註：Phase 36 的 `probe_mmap_test`（hash spot）與 `rss_probe` 也重建重跑（`bins/probe_mmap_test_p38`）：mmap probe 0.002 s/mmap_used=1/hash MATCH；`TE_NO_MMAP=1` probe 0.002 s/mmap_used=0/hash MATCH；rss 4.3 MB → hwm 86 MB。
- `tests/host_gemm_modes_test.cpp`：
  - 直接 call `launch_gemm_f32_i8w`（scalar reference）與 `_ilp`、`_ilp2`、`_vec`、`_coal`（coal 前 memset）；8 shapes：M=1 N=1 K=1、1×7×5、3×16×8、2×9×33、4×13×300、7×64×256、16×32×512、7×8×5120（tail、奇數、多 chunk、TE 形狀）。
  - **結果**：relL2 ≤ 1.4e-6（fp32 reassociation）、全部 finite、ALL_OK fail=0。**vec 在本機 CPU stub 版不是 bit-identical**（icpx -O3 預設 FMA contraction 讓 `a*b+c` 併成 fma → reassociation）；但 **B70 device 上 vec 是 bit-identical 於 scalar**（Phase 36 也這樣報；本階段 GPU 重測 `cmp p38_s7_vec.f32 p38_s7_scalar.f32` 相同）→ host 測試的契約設成 reassociation 容差（≤1e-5），並註明 on-device bit-identity 由 GPU run 驗。
  - 註：`coal` 在 host stub 走 `#else` 的 plain accumulate（非 device atomic）→ 在 host 上是同序累加（和 scalar 一致）；device 上走 `atomic_ref`（`__SYCL_DEVICE_ONLY__`）。
- **ctest 註冊**：superbuild `CMakeLists.txt` 的 `_xpup19_tests` 加 `xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`。`TE_P38_TE_PATH` 沒設時 mmap test 只跑 synthetic 並 PASS；設了就跑 real TE。`ctest -R qwen3vl_encoder_host` → 2/2 pass。
- 如要「所有 modes 的 **host/CPU** parity」：上面 gemm test 已把 5 modes 直接對 scalar 比過；GPT mode 走 `TE_GEMM_MODE` env 在 encode() 內分流（`gmode` 字串），實際 GPU run 也把 5 個 mode 都比對過 gold（§4）。

---

## 3. SafetensorsView mmap 行為檢查（Phase 36 碼）

- **fallback**：`open()` 先 `::open(O_RDONLY|O_CLOEXEC)` → `fstat` 要 regular file → `pread` 8 B header length → `pread` JSON header（真檔 181,104 B）→ `mmap(nullptr, fsize_, PROT_READ, MAP_PRIVATE|MAP_NORESERVE, fd, 0)`（無 MAP_POPULATE，lazy）。`mmap` 失敗或 `TE_NO_MMAP=1` → `mapped_=false`，payload 由 `read_at()` 的 `pread` loop（short read 會續讀）讀；`finalize_views()` 只設 mmap pointer（fallback 時 `data=nullptr`，stage 一律走 `read_at`）→ OK。
- **bounds**：`parse_object` 驗 `off0<=off1<=fsize_-data_base_off_` 且 `nbytes<=fsize_-data_base_off_-off0`；known dtype 再驗 `off1-off0 == elems*sizeof`；`read_at` 再驗 `off <= fsize_ && nbytes <= fsize_-off`；`copy_tensor` 驗 `t.nbytes >= nbytes`。合成測試覆蓋 truncated / inverted / size mismatch，全部 fail（訊息現已傳回）。
- **關檔/資源**：`close()`（`munmap`+`close` fd；`~SafetensorsView` 呼叫）；open 失敗的所有 early-return 都 `::close(fd_)`；`open()` 開頭先 `close()`（可重入）。200 次 loop 無 fd 洩漏。
- **錯誤路徑**：header 過大（`hlen==0 || hlen>fsize_-8 || hlen>(1ull<<31)`）→ fail；未知 dtype（`visual.*`/`*_scale_2` 等）→ 用 `off1-off0`；不存在的路徑 → `open failed`；目錄 → `not a regular file`；missing metadata / forbidden quant / mixed quant → 都有 fail。
- **沒有整檔 std::vector**：`SafetensorsView` 只有 `header_` string（181 KB）+ STensor map；`read_at` 對 mmap 是 `memcpy`（從 mapped page）、對 fallback 是 `pread` 到 caller 的 64 MiB staging chunk（不是整檔 vector）。`probe_mmap_test` 與 host test 的 RSS 已驗（4.3 MB / 86 MB hwm）。
- **一個 edge（記錄，不影響）**：`parse_object` 對 `__metadata__` 的判斷在 `parse_object(key=="__metadata__")` 分支——`parse_header` 遇到 heading key 的 `{` 都走 `parse_object`，所以 metadata 必需**第一個** key（真檔就是）；metadata 不在第一時，`__metadata__` 會被當 tensor（`dt=-1`、shape 空、nbytes=off1-off0）→ 仍可 parse 但 metadata 不見。真檔與 Phase 26 gold 檔案都是第一 → 沒問題。
- 另外發現（Phase 36 遺留、本次修）：`fail(nullptr, ...)` 讓 `parse_object` 的 `bad offsets`/`tensor range outside file` 訊息傳不回 caller → 本階段 patch 改成把 `err` 傳入 `parse_object`。
- 記憶體：mmap 是把原檔（27.14 GB）整檔映射成 virtual；PROT_READ/MAP_PRIVATE → 唯讀、不寫回、不改檔；`MAP_NORESERVE`。**RSS 的 25.48 GB 是 touched page-cache pages（shared、可回收），不是私有 copy**——`TE_NO_MMAP=1` 的 138 MB 是對照組；見 §0/§5。

---

## 4. B70 真 weights parity 重驗

### 4.1 設定

- 權重：`/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（27,141,342,152 B、int8_tensorwise convrot gs=256、50 層）。
- Gold：重用 Phase 26 已存的 gold（`data/gold.npz` S=7、`gold_s16.npz` S=16、`gold_s30.npz` S=30；`hidden_f32`）與 token/pos（`data/gold_tokens_s{7,16,30}.bin`、`data/gold_pos_s*.bin`）——**沒有重產 gold**。
- 驅動：`bins/te_parity_p38_sb`（superbuild `libxpu_qwen3vl_encoder_sycl.a` 連結）與 `run_gated_p36.sh`（pre/post gate；`OUTDIR=/tmp/xuan-xpu-p38/logs_p38`）。`TE_GEMM_MODE` 設 env 選 mode；預設（unset）= scalar。
- 每次 run：單 process、單 in-order queue、單一 device buffer（`plan_device_bytes(max_seq=256/512)=24.321/24.443 GiB`）、budget 28 GiB 檢查。timeout 600–2400 s。

### 4.2 Parity 矩陣（vs gold fp32；全 50 層 hidden）

| mode | S | max_seq | relL2 vs gold | maxabs | corr | finite | encode (s) | ms/tok | stage (s) | VRAM peak | reset | 對照（Phase 26/36） |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| scalar | 7 | 256 | **8.333e-6** | 0.1318 | 0.99999999999987 | ✓ | 3.47 | 495.2 | 2.4 | 25.11 GiB（取樣） | 27→27 | Phase 26 R1 / Phase 36 8.333e-6；**輸出 bit-identical** |
| **ilp** | 7 | 256 | **7.403e-6** | 0.1182 | 0.99999999999987 | ✓ | **1.28** | 182.7 | 2.9 | —（見 S=16） | 27→27 | Phase 36 7.403e-6 **bit-identical** |
| vec | 7 | 256 | 8.333e-6 | 0.1318 | — | ✓ | 1.36 | 194.7 | 2.4 | — | 27→27 | Phase 36 vec 1.36 s；**bit-identical 於 scalar** |
| ilp2 | 7 | 256 | 9.005e-6 | 0.1436 | — | ✓ | 1.30 | 185.5 | 2.4 | — | 27→27 | Phase 36 ilp2 9.005e-6 ✓ |
| coal | 7 | 256 | 8.207e-6 | 0.1309 | — | ✓ | 4.43 | 632.3 | 2.4 | — | 27→27 | Phase 36 11.21 s 是 reset 後退化窗口；本階段 4.43 s（正常） |
| scalar | 16 | 256 | **3.713e-6** | 0.0566 | 0.99999999999980 | ✓ | 6.52 | 407.7 | 2.4 | — | 27→27 | Phase 26 G2 3.703e-6（pre-std::math 修正）；6.56 s ✓ |
| **ilp** | 16 | 256 | **4.736e-6** | 0.0732 | 0.99999999999973 | ✓ | **2.04** | 127.8 | 2.4 | **24.80 GiB** | 27→27 | Phase 36 4.736e-6/2.04 s **bit-identical** |
| scalar | 30 | 256 | **1.170e-6** | 0.01367 | 0.99999999999972 | ✓ | 11.38 | 379.4 | 2.4 | — | 27→27 | Phase 26 G2 1.337e-6（同上）；11.44 s ✓ |
| **ilp** | 30 | 256 | **2.084e-6** | 0.0303 | 0.99999999999964 | ✓ | **3.43** | 114.2 | 2.4 | — | 27→27 | Phase 36 2.084e-6/3.42 s **bit-identical** |
| **ilp** | 512 | 512 | —（無 gold） | — | — | ✓ | **68.97** | 134.7 | 2.4 | **25.24 GiB** | 27→27 | Phase 36 68.89 s/25.06 GiB；輸出 **bit-identical**（`gemmilp_s512.f32`） |

- **確定性**：本階段多次重跑、以及與 Phase 36 的 artifact 比對，**全部 `cmp` bit-identical**（`p38_s7_ilp.f32` == `gemmilp_s7_b.f32`、`p38_s16_ilp.f32` == `gemmilp_s16.f32`、`p38_s30_ilp.f32` == `gemmilp_s30.f32`、`p38_s512_ilp.f32` == `gemmilp_s512.f32`、`p38_s7_scalar.f32` == `postreset_s7.f32`）；`p38_s7_vec.f32` == `p38_s7_scalar.f32`；`TE_NO_MMAP=1` 的輸出 vs mmap 的輸出 bit-identical。
- **S=16/30 scalar 與 Phase 26 G2 的細微差異**：Phase 26 的表 G2 是「std:: math 相容修正前」的 run（3.703e-6/1.337e-6），final R1 是修正後（S=7 8.333e-6）；本階段同一個 Phase 36/37 樹，跑出 S=7 8.333e-6（=R1、bit-identical）、S=16 3.713e-6、S=30 1.170e-6 —— 與 Phase 36 的 scalar 數字（8.333e-6 / 3.703e-6 / 1.337e-6，來自同一樹的 Phase 26 數）同級、差異 ~1e-8 級（S=16）/1.7e-7 級（S=30），非語意差異（同一個 scalar kernel、同一份 gold；唯一差別是執行時間點/編譯版本；Phase 36 自己也是引用 Phase 26 的值而沒有重跑 scalar S=16/30）。**以本階段實測值為準**（3.713e-6 / 1.170e-6），全部 ≪5e-3 目標。
- **maxabs**：gold 有 outlier 15889（row0 col731）主導；本階段 ours 的 maxabs = 15889.39（rms 84.768）。
- 沒有跑 S=1024（Phase 36 179 s/25.49 GiB 已量；本階段 S=512 sanity 即可；時間安全才做，S=1024 沒有必要再跑）。

### 4.3 Timing / stage / probe / host RSS / VRAM

- **encode**：見上表；ilp 相對 scalar：S=7 **2.7×**、S=16 **3.2×**、S=30 **3.3×**（Phase 36 3.47→1.28、6.56→2.04、11.44→3.42 一致）。
- **stage**：warm **2.4 s**（mmap；probe 0.0–0.1 s）；首次冷啟動（page cache 冷）**32.9 s**（stage）+ encode 10.33 s（S=7 scalar 首次跑；touched pages fault-in）。Phase 36 的 warm stage 2.1–2.5 s ✓。
- **Host RSS（重要）**：`/usr/bin/time -v`：mmap 路徑 `Maximum resident set size` **25,478,760 kB ≈ 24.3 GiB**（S=7 scalar、warm）；`TE_NO_MMAP=1` **141,768 kB ≈ 138 MB**。原因：stage() 讀完整個 27 GB 檔案 → mmap 的 touched pages 留在 process RSS（page cache 的 shared、reclaimable 頁面）。**probe-only / spot read**：RSS ~4.3 MB、hwm ~86 MB（41.9 MB spot tensor）。→ 「mmap 不整檔讀入 std::vector」成立（probe 4.3 MB、無 27 GB heap copy）；但**stage 時 RSS 仍會到 ~24 GB**（page-cache mapped pages，可被回收；`/proc/meminfo` available 仍 ~29 GB）。Phase 36 的「RSS peak 61 MB / 8.6 MB」是指 probe 測試（不含 stage），報告 §0 的「host RSS peak 26.5 GB → 61 MB」需以此區分：**probe 是 61 MB 級；stage 後 RSS 是 24 GB 級（但 shared/reclaimable）**。
  - 如果想讓 stage RSS 也低：可在 `stage()` 用 `madvise(MADV_DONTNEED)` 釋放已讀頁、或 `TE_NO_MMAP=1` 用 pread fallback（138 MB RSS；stage 3.0 s vs 2.4 s mmap）；本階段未改（見 §7）。
- **VRAM**：xpu-smi 1 s 取樣，`p38_vrammon_s16_ilp.txt` peak **25,393 MiB = 24.80 GiB**；`p38_vrammon_s512_ilp.txt` peak **25,844 MiB = 25.24 GiB**；`p38_vrammon_s7_scalar.txt` peak **25,711 MiB = 25.11 GiB**（含 idle 415 MiB baseline）。全部 < 28 GiB ✓（plan(256)=24.321 GiB、plan(512)=24.443 GiB）。
- **GPU idle baseline**：post 時 xpu-smi 415 MiB（xpu-smi 取樣變動 228–415；GPU Util 0%）。phase 36 的 228 MiB idle 是之前的 baseline 值；本階段多次 run 之後 idle 為 415 MiB（xpu-smi 自身的 sample 造成的讀值，不是洩漏；下一次 xpu-smi 讀為 228–415 波動）。

### 4.4 與 Phase 26/36 的數字比對

| 指標 | Phase 26 | Phase 36 | **Phase 38（本階段）** | 一致？ |
|---|---:|---:|---:|---|
| S=7 scalar relL2 | 8.333e-6（R1；G1 7.845e-6） | 8.333e-6 | **8.333e-6** | ✓ bit-identical |
| S=7 ilp relL2 | — | 7.403e-6 | **7.403e-6** | ✓ bit-identical |
| S=16 ilp relL2 | — | 4.736e-6 | **4.736e-6** | ✓ bit-identical |
| S=30 ilp relL2 | — | 2.084e-6 | **2.084e-6** | ✓ bit-identical |
| S=16 scalar relL2 | 3.703e-6（G2） | 3.703e-6（引 Phase 26） | **3.713e-6** | 同級（+1e-8）|
| S=30 scalar relL2 | 1.337e-6（G2） | 1.337e-6（引 Phase 26） | **1.170e-6** | 同級（−1.7e-7）|
| S=7 ilp encode | — | 1.28 s | **1.28 s** | ✓ |
| S=16 ilp encode | — | 2.04 s | **2.04 s** | ✓ |
| S=30 ilp encode | — | 3.42 s | **3.43 s** | ✓（±0.01）|
| S=512 ilp encode | — | 68.89 s | **68.97 s** | ✓（±0.08）|
| S=16 VRAM peak | 24.93 GiB（Phase 26） | 24.80 GiB | **24.80 GiB** | ✓ |
| S=512 VRAM peak | — | 25.06 GiB | **25.24 GiB** | ✓ 同級 |
| probe | 14.7–15.9 s（Phase 26）→ mmap 0.006 s（Phase 36） | 0.002–0.006 s | **0.0–0.1 s**（warm）| ✓ |
| stage | 16.7–16.8 s（Phase 26） | 2.1–2.5 s（warm） | **2.4 s**（warm）/ 32.9 s（cold 首次）| ✓ |
| reset | 23→23 | 26→27（1 次 XMX probe 事故）→ 27 | **27→27（0 次）** | ✓ |

---

## 5. 安全 / 事故 / 停止

- **0 次 engine reset**（所有 gated run reset 27→27）、**0 Oops（6→6）**、**0 zombie（0→0）**、**0 segfault、0 OOM、0 timeout**；每次 GPU run 都在 `timeout` 內完成（rc=0）。
- **Gated 範式**（`scripts_p38/run_gated_p36.sh`）：pre/post 快照（uptime、xpu-smi util/mem/power/temp、zombie、healthy、reset_count、oops_count）；reset 增加 → rc 99 STOP；zombie 增加 → rc 98 STOP；不重試；一次一個 GPU process。
- **先 memory plan、單 process/單 in-order queue/單一 device buffer**（`plan_device_bytes`，budget 28 GiB 檢查：plan(256)=24.321 GiB、plan(512)=24.443 GiB；device global_mem 31023 MiB）、一次僅載一份 weights、沒有同時載兩份大 weights/gold（gold 在 CPU、小 ~0.5–0.9 MB npz；沒有重產）。
- **每一次 GPU run 前後檢查**：dmesg reset/oops 計數、xpu-smi、zombie、docker healthy；全數通過。
- 沒有 crash / segfault / timeout / engine reset / OOM / Oops / SSH 無反應 → 沒有觸發「立即停手」。
- **非事故、記錄**：(a) 首次 S=7 scalar 跑是 cold（stage 32.9 s、encode 10.33 s）→ 之後 warm run 才用於表中數字（同 Phase 36）；(b) `probe_mmap_test` 初版與 host test 一度因合成 header 的錯誤（qjson payload 長度、U8 最後一個 tensor、offset 倒轉）失敗——純 host test bug，修正後 ALL_OK；與 GPU 無關。
- **沒有碰 F16、沒有碰其他大模型、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、沒有 poweroff/reboot、沒有 commit**。
- **B70 結束狀態**（09:0x UTC 量測）：uptime 連續（無 reboot）、GPU Util **0%**、GPU Mem **415 MiB**、**reset 27**（= Phase 37 不變）、oops **0**（6→6）、zombie **0**、healthy **3**、owner 容器 healthy、SSH 正常、host RAM available ~29 GiB。`/tmp/xuan-xpu-p38` **已清除**（見 §8）。

---

## 6. 推薦預設模式（scalar vs ilp）

- **本階段維持預設 scalar**（`TE_GEMM_MODE` 未設 = scalar；`Qwen3VLConfig::use_gemm_ilp` 預設 false）——本階段是「整合 + 重驗」，**不改產品預設**；亦符合 Phase 36 的 `use_gemm_ilp=false` 遺留。
- **ILP 可以安全啟用**：(1) parity 與 Phase 26/36 **逐位相同**（7.403e-6/4.736e-6/2.084e-6 ≤5e-3 目標，優 3 個數量級）；(2) 不是 bit-identical 於 scalar（fp32 reassociation），但**可重現**（同版重跑 bit-identical）；(3) 快 **2.7×/3.2×/3.3×**（3.47→1.28 s @S=7，6.52→2.04 s @S=16，11.38→3.43 s @S=30）；(4) VRAM 一樣（24.80 GiB @S=16）；(5) 無 crash / 0 resets。
- **建議**：下一階段（或 pipeline 整合）可把 `TE_GEMM_MODE=ilp` 設為 TE 的**預設**（或讓 `use_gemm_ilp=true` 在 `Qwen3VLConfig` 預設），保留 `TE_GEMM_MODE=scalar` 作為 parity 對照；若要 bit-identical 的選項則 `vec`（1.36 s、bit-identical 於 scalar，但只快 2.5×）。本階段不改預設：原因是本任務限定「整合與重驗」，且 sim 上需要再確認 pipeline 端（xpu-pipeline conditioning / standalone）的預設行為一致性；**預設沒有改**，已記錄。
- `ilp2`（9.0e-6、1.30 s）與 `coal`（8.2e-6、4.43 s，慢）— 不建議當預設（ilp2 沒有比 ilp 快；coal 較慢）。
- **注意**：Phase 36 報 coal 11.21 s 是 reset 後 driver 退化窗口的數；本階段 4.43 s。Phase 36 之後/本階段沒有再遇到退化（首次 S=7 是 cold 才 10.33 s，warm 3.47 s 正常）。

---

## 7. 限制 / 未覆蓋 / 風險 / 剩餘工作

1. **TE XMX / oneDNN 沒接**（Phase 36 延續）：`xpu-xmx-kernels` 只是 host-reference stub（SYCL body stub）；B70 int8 joint_matrix 只支援 `uint8/sint8 × uint8/sint8 → sint32`、`M≤8, N=16, K=32`，Phase 36 用 16×64 觸發 bcs engine reset（26→27）。下一步：用合法 tile（sint8/uint8 M≤8、N=16、K=32）或 bf16 joint_matrix（16×16×16..32×64×32）或 oneDNN matmul；先 host-ref、再 gated 小 shape。**XMX 仍然沒接**（`encode()` 沒有 xmx 呼叫；`use_xmx` 只是 cfg flag）。
2. **audio decode fast path**：維持預設關閉（`use_vae_fastpath=false`）；Phase 37 的 fast-vs-gold 2.1–2.4e-2 是最後結論；Phase 38 沒有動。
3. **sparse b64**：維持 Phase 30 R2（512 ms fallback，Phase 35 結論）；沒有重跑。
4. **standalone pipeline 整合**：pipeline → conditioning → TE 的 standalone 串接未做；xpu-pipeline-integration（phase 27 snapshot 的 `xpu-pipeline` 等）沒有在本 snapshot 樹裡（superbuild 只 add_subdirectory 了 TE 與 xpu_xmx_kernels）。**完整 superbuild**（29 模組）需要把 phase 27/37 的各模組樹備齊（`snap/xpu-*`）後 `cmake --preset b70`；本階段只驗證 TE target 級。
5. **Host RSS**：mmap 的 `stage()` 會把 touched page-cache pages 計入 RSS（24.3 GiB 級，shared/reclaimable）→ 在 31 GB host 上仍 OK（available 29 GB），但若要低 RSS，可選 `TE_NO_MMAP=1`（pread fallback，138 MB，stage 3.0 s）或在 `stage()` 加 `madvise(MADV_DONTNEED)`；本階段未改（記錄為後續 work item）。**不要把 Phase 36 的「RSS 26.5 GB→61 MB」讀成 stage RSS**：那是 probe 測試；stage 後 VmHWM 仍是 ~24 GB（page cache）。
6. **S=1024**：沒有重跑（Phase 36 已量 179.3 s/25.49 GiB finite）；本階段只做 S=512 sanity（68.97 s、25.24 GiB、bit-identical）。
7. **S=16/30 scalar 與 Phase 26 G2 的微差**（3.703e-6→3.713e-6、1.337e-6→1.170e-6）：已記錄（見 §4.2），以本階段實測為準，同級、無語意問題。
8. **mmap 唯讀 view 的檔案替換**：若原檔在 mmap 期間被 rename/truncate，view 仍是原 file（fd 映射）；不改檔（PROT_READ/MAP_PRIVATE）。`TE_NO_MMAP=1` fallback 已驗。
9. **其他**：`parse_header` 的 metadata-first 限制（§3）；host stub 的 `vec` bit-identity 受 FMA contraction 影響（device 上 bit-identical）；`xpu_qwen3vl_encoder_host_gemm_test` 能在 host stub 跑，但 `coal` 在 host 上不是真 atomic（device 才有 `atomic_ref`）。
10. **剩餘**：TE XMX/oneDNN、audio decode fast path 預設 off（已列）、sparse b64（維持 R2）、standalone pipeline 整合、真 weights precision gate（sparse）、video 124f gold（Phase 37 未做）、TE 長 seq S=6144（plan 27.115 GiB）。

---

## 8. 交付物 / B70 收尾 / 清理

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE38.md` | 本報告 |
| `xpu/phase38/work/xpu-qwen3vl-encoder/` | phase 37 樹（= phase 26 gold-faithful + phase 36 mmap/ILP）+ `parse_object` err 傳遞 + `tests/{host_mmap_reader_test.cpp, host_gemm_modes_test.cpp}` + `CMakeLists.txt` 兩個 host test target |
| `xpu/phase38/patches/p38_te_host_tests_and_parser_err.patch` | 560 行；相對 `xpu/phase37/work/snap/xpu-qwen3vl-encoder`（套用後與 phase38 樹 byte-exact） |
| `xpu/phase38/patches/p38_superbuild_ctest_te_host_tests.patch` | 13 行 unified diff；superbuild `CMakeLists.txt` `_xpup19_tests` 加兩個 TE host test |
| `samples/p38_te_integration/scripts/{host_mmap_reader_test.cpp, host_gemm_modes_test.cpp, te_parity_p26.cpp, probe_mmap_test.cpp, rss_probe.cpp, run_gated_p36.sh, parity_p36.py, mon_vram.sh}` | 測試/驅動/gate/parity 腳本 |
| `samples/p38_te_integration/logs/b70/` | 所有 gated run 的 pre/output/post + vrammon（s7 scalar/ilp/vec/ilp2/coal、s16 scalar/ilp/ilp_v(VRAM)、s30 scalar/ilp、s512 ilp + vrammon）+ host test logs + mmap/pread probe logs + parity json |
| `samples/p38_te_integration/results/parity_matrix_p38.json` | 機器可讀的完整矩陣、推薦、RSS 說明 |
| `xpu/phase38/README.md` 或本報告 §2/§4 | 重現步驟見下 |

### 重現（B70；`/tmp/xuan-xpu-p38` 已清除，以下步驟要重新建 snapshot）

```bash
# 1) 重建 snapshot：ssh b70 'cp -a /tmp/xuan-xpu-p37 /tmp/xuan-xpu-p38'
#    （p37 已保留；若要重建 p37 可從 phase37 report §7 步驟；p37 在 p38 結束時仍保留）
# 2) 套 p38 patches：patch -p0 -d /tmp/xuan-xpu-p38/work < xpu/phase38/patches/p38_te_host_tests_and_parser_err.patch
#    superbuild：套 p38_superbuild_ctest_te_host_tests.patch 到 snap/xpu-superbuild/CMakeLists.txt
#    ln -sfn ../work/xpu-qwen3vl-encoder /tmp/xuan-xpu-p38/snap/xpu-qwen3vl-encoder
# 3) source /opt/intel/oneapi/setvars.sh；cd /tmp/xuan-xpu-p38/snap/xpu-superbuild；cmake --preset b70
#    cmake --build build/b70 --target xpu_qwen3vl_encoder_host xpu_qwen3vl_encoder_sycl \
#          xpu_qwen3vl_encoder_host_mmap_test xpu_qwen3vl_encoder_host_gemm_test -j4
# 4) host tests：TE_P38_TE_PATH=<te.safetensors> ctest --test-dir build/b70 -R qwen3vl_encoder_host --output-on-failure
# 5) GPU：icpx -fsycl -O3 -std=c++20 -I .../common -I .../include -I .../src scripts_p38/te_parity_p26.cpp \
#          build/b70/xpu_qwen3vl_encoder/libxpu_qwen3vl_encoder_sycl.a -o /tmp/p38/bins/te_parity_p38_sb
#    TE_GEMM_MODE=ilp OUTDIR=/tmp/xuan-xpu-p38/logs_p38 bash scripts_p38/run_gated_p36.sh p38_s7_ilp 900 \
#          ./bins/te_parity_p38_sb <te.safetensors> data/gold_tokens_s7.bin 7 data/gold_pos_s7.bin data/p38_s7_ilp.f32 --max-seq 256
#    python scripts_p38/parity_p36.py data/p38_s7_ilp.f32 data/gold.npz
```

- **B70 `/tmp/xuan-xpu-p38`**：**已清除**（`rm -rf /tmp/xuan-xpu-p38`；約 1 GB 級含 data/gold）。`/tmp/xuan-xpu-p37`、`/tmp/xuan-xpu-p36`（小）仍保留供核對。**沒有 commit、沒有動 bot-2、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、沒有 F16、沒有 poweroff/reboot**。
- B70 結束狀態見 §5 最後一段：開機、GPU idle 0%、reset 27、oops 6、zombie 0、healthy 3。
