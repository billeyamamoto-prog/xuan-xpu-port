# XPU 第二十二階段：整合 NIMNIM 交付的 xpu-vae-perf-opt / xpu-sparse-attn 並在 B70 編譯／host 測試（item 91）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE21.md`（bf16-attn scalar kernel 10/10 GPU PASS、無新 xe reset、reset 計數 21；59/59 superbuild BUILT；未跑 GPU 的其他模組仍待驗證）。

**本階段結果一句話**：把 NIMNIM 的兩個交付模組（`xpu-vae-perf-opt`：oneDNN
conv3d/conv1d/convT1d/linear/attention + SwiGLU/RVQ/AttnProjection；
`xpu-sparse-attn`：xmx joint_matrix QK/PV fused kernel）覆蓋進 Phase 21
snapshot，修掉兩模組的 **compile blockers**（oneAPI 2026.2 joint_matrix API
拼法全部不成立、`__hip_bfloat16` 重複定義、kernel 內構造 local_accessor、
`dnnl::sycl_interop::make_engine(q)` 不存在、`__SYCL_DEVICE_ONLY__` 下
bf16 型別被排除）與 **host-test 測試／實作 bug**（含 2 個 stack-buffer
overflow、ordered-fp16 decode 反向、select_topk 覆蓋 forced block、RVQ
測試假設錯），之後在 B70 上 **superbuild 63/63 targets BUILT（0 FAILED；
59 原 + 4 新：`xpu_sparse_attn_test`、`xpu_vae_perf_opt_host/sycl/test`）**，
**ctest 16/16 PASS**，`xpu_vae_perf_opt_test` **87/0 PASS**、
`xpu_sparse_attn_test` **38/0 PASS**（ASAN/UBSan clean）。
**本階段完全不跑 GPU kernel**：沒有開 device queue、沒有 xpu-smi GPU job、
`Engine reset` 計數維持 21、GPU idle、owner 容器 healthy、0 zombie、
B70 全程開機（uptime 連續）。無 commit。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源** | NIMNIM 交付：`/home/node/.orca/bots/nimnim/xpu-vae-perf-opt-impl.tar.gz`（sha256 `2eca072a3c8fdc3b344914b0fd615ad1a3e22d1cc892e7393acaa3f08f5b1034`）、`xpu-sparse-attn-impl.tar.gz`（sha256 `8f54f485685d76348b9e032c5014f7a8e56e4017ee5c16955ba3a1c841afe735`）；tarball 與對應目錄逐檔相同（已 diff 檢查）。各自的 `NOTES-IMPL.md`（2026-12-23）含 API 假設 §6、SLM 預算 §8、runbook §7。 |
| **快照** | `/tmp/xuan-xpu-p22` = `xpu/phase21/snapshot/` + 兩個模組被 NIMNIM 交付覆蓋（`xpu-sparse-attn/`、新 `xpu-vae-perf-opt/`）+ 本階段修正；`OLD-xpu-sparse-attn-p21/` 保留供對照。回寫 `xpu/phase22/snapshot/`（4.5 MB，不含 build/logs）。 |
| **工具鏈** | B70：oneAPI DPC++ 2026.2.1（icpx）、oneDNN 2026.1.1（dnnl 3.13）、cmake 3.28.3、g++ 13.3；`source /opt/intel/oneapi/setvars.sh`；`cmake --preset b70`（`XPU_BUILD_SYCL=ON`，icpx）。 |
| **設定** | `bash xpu-superbuild/scripts/phase19_setup_shim.sh` → `cmake --preset b70`（configure exit 0；`XPU_USE_ONEDNN=ON` + `XPU_USE_XMX_KERNELS=ON` 套到 `xpu_vae_perf_opt_sycl`：flags.make `-DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS`；`XPU_USE_ONEDNN` 由本階段 module CMake 在 `find_package(DNNL QUIET)` 找到時預設 ON，順便讓 `find_package(DNNL REQUIRED)` 生效）。`XPU_USE_XMX_KERNELS` 是 superbuild 全域 option（預設 ON）。 |
| **建置** | 逐 target `make -j6`（`build_all_targets_p22.sh`）→ **63 BUILT / 0 FAILED**（`deltarget` = 59 原 + 4 新）。`xpu_vae_perf_opt_sycl` 真的編進 oneDNN primitive（`dnnl_convolution_forward_primitive_desc_create`、`dnnl_matmul_primitive_desc_create`… 等 symbols 在 object 內），`xpu_sparse_attn_sycl` 真的含 XMX joint_matrix（SPIR-V：`OpCooperativeMatrixMulAddKHR` ×5）。 |
| **SPIR-V 審計** | sparse-attn sycl object unbundle→`llvm-spirv`（需 `+SPV_KHR_cooperative_matrix,+SPV_KHR_float_controls2`）→ `OpTypePointer Workgroup (SC=4)` ×5、`OpControlBarrier` ×20、`OpCooperativeMatrixMulAddKHR` ×5；fused kernel 在 device image 內（`launch_attn_sparse_xpu ... nd_item<1>`）。SLM 仍是 64 KiB 佈局（static_assert：`2·3072 + 4·4096 + 4·3072 = 65536`）。 |
| **Host tests** | `xpu_vae_perf_opt_test` **87/0**；`xpu_sparse_attn_test` **38/0**；`ctest` **16/16**（14 個 phase-19 tests + 兩個新 test）；ASAN+UBSan 兩個 module 都 clean（vpo 87/0、sparse 38/0）。 |
| **compile fixes** | 見 §2：8 類錯誤、10 個 patch（`xpu/phase22/patches/`，`git apply -p1` 驗過；套後與 snapshot byte-exact）。 |
| **host-test fixes** | 見 §3：vpo test 7 處（含 2 個 buffer overflow：conv3d out[12]→out[24]、conv1d out[4]→out[6] 與 oL 2→3；RVQ 測試改 per-quantizer codebook + channel-major；causal attention oracle 錯；null queue reinterpret_cast）；sparse test/實作 4 處（ordered_fp16_decode 反向、select_topk forced 被覆蓋、ratio 單調方向、NaN round-trip、f64 tail reference）。 |
| **未執行** | **沒有任何 GPU kernel**：沒有 device queue、沒有 smoke、沒有 xpu-smi GPU job。`xpu-vae-perf-opt` 的 oneDNN prim（conv3d…attention…）與 sparse-attn XMX fused kernel 的 GPU 驗證仍全部留 Phase 23。 |
| **BL 剩餘 blocker** | ① 兩模組的 GPU 驗證（Phase 23）。② sparse-attn SLM 剛好 64 KiB（B70 128 KiB/XVE、1 WG/XVE）風險未測。③ oneDNN 2026.1 bf16 conv3d 5-D `ncdhw` 支援、primitive scratchpad 大小、`make_engine(device,context)` runtime 行為未測。④ sparse-attn `sparse_xmx_available()` 需要 `local_mem_size >= 65536`（B70 應該 OK，未量）。 |
| **交付** | `XPU_PORT_PHASE22.md`（本檔）、`xpu/phase22/snapshot/`、`xpu/phase22/patches/`（10 patch + README）、`samples/p22_nimnim_build/{logs,scripts,README.md}`。無 commit。 |
| **B70 狀態** | 開機（uptime 1 day 3h02 連續，沒有 reboot）、GPU idle 0% / ~228–415 MiB、owner 容器 3 healthy、0 zombie、`Engine reset`=21（無新 reset、無 Oops）、SSH 正常、`/tmp/xuan-xpu-p22` **保留**供核對（phase22 snapshot + build/b70 + logs；可 `rm -rf` 清掉）。 |

---

## 1. 來源與快照（再做一次也能一致）

### 1.1 NIMNIM 交付

| 模組 | 來源 | sha256 | 備註 |
|---|---|---|---|
| `xpu-vae-perf-opt` | `~/.orca/bots/nimnim/xpu-vae-perf-opt-impl.tar.gz`（或目錄） | `2eca072a…f5b1034` | 八個 fast-path：oneDNN conv3d / conv1d / conv_transpose1d / linear + attention（oneDNN matmul ×2 + softmax epilogue）/ swiglu（matmul ×3 + silu-mul epilogue）/ rvq（自有 SYCL kernel）/ attn_projection（走 linear）；F16 只有 conv3d/conv1d/linear（attention/swiglu/rvq/convT1d 回 false）；FP32 全回 false → caller scalar 路徑。`NOTES-IMPL.md` §6 有 9 個 oneDNN verify-points、§7 build、§8 B70 runbook。 |
| `xpu-sparse-attn` | `~/.orca/bots/nimnim/xpu-sparse-attn-impl.tar.gz`（或目錄） | `8f54f485…1afe735` | `xmx_qk_bf16` / `xmx_pv_bf16` whole-workgroup cooperative device functions（joint_matrix 16×16×16 bf16，f32 累加），fused kernel：top-k 選擇 + online softmax + pooled-tail + epilogue；SLM Q[64,128] bf16 (16K) + S[64,64] f32 (16K) + O[64,128] f32 (32K) = **64 KiB exactly**；K/V 直接從 global 讀（不進 SLM）。`NOTES-IMPL.md` §6 API 假設表、§7 runbook、§8 風險（SLM 剛好 64 KiB 的 fallback 計畫）。 |

（兩個 tarball 解出後與目錄 `diff -rq` 無差異；交付源碼視為公開/既有材料。）

### 1.2 快照骨架

- 起點：`xpu/phase21/snapshot/` → `/tmp/xuan-xpu-p22`（本機）。
- 覆蓋：`xpu-sparse-attn/` ← NIMNIM 交付（舊 phase-21 版 rename 為 `OLD-xpu-sparse-attn-p21/` 保留對照；舊版本身也不 compile，見 §2.1）；`xpu-vae-perf-opt/` ← 新模組（Phase 21 snapshot 沒有此目錄）。
- 另修：`xpu-superbuild/{cmake/module_config.cmake, CMakeLists.txt, common/sycl/sycl.hpp}`（見 §2.2/§2.3）。
- snapshot 回寫 `xpu/phase22/snapshot/`（4.5 MB；不含 `logs/` 與 build；含 `OLD-xpu-sparse-attn-p21/`）。
- 所有 patch 見 `xpu/phase22/patches/README.md`（baseline：兩模組相對 NIMNIM 交付、superbuild 三個檔相對 phase21 snapshot；`git apply -p1` 全部 OK、套後與 snapshot byte-exact——已驗）。

---

## 2. Build：B70 編譯/link（compile only，不跑 GPU）

### 2.1 首次 B70 編譯與錯誤（實際 error）

**`xpu-sparse-attn`**（`icpx -fsycl -O3 -std=c++20 -I xpu-sparse-attn/include -c …`）：
attempt 1 → **20 errors**（`logs/p22_sa_compile_attempt1.log`）：

| 錯誤（實際） | 檔案:行 | 根因 / 修正 |
|---|---|---|
| `redefinition of '__hip_bfloat16'` | `src/attn_sparse_xpu.cpp:78` vs `include/attn_sparse_xpu.hpp:38` | 標頭與 .cpp 各定義一次同一 guarded struct；移除 .cpp 那份（header 唯一） |
| `no member named 'fill'/'load'/'store'/'mul_add' in namespace 'sycl::ext::oneapi::experimental::matrix'` | `src/…:182/186/190/194/198/202` | 交付的 shim 用了 **pre-unified joint_matrix API**（`jm::fill(sg,acc,0)` 等），oneAPI 2026.2 只有 unified API：`joint_matrix_fill`、`joint_matrix_load/store`（要 `multi_ptr`、layout 只對 `layout::dynamic` accumulator 給額外參數）、`joint_matrix_mad`、以及 layout-templated tile 型別、`joint_matrix` **沒有 sub_group constructor**。重寫 shim：`AccDynTile`/`ARowTile`/`BColTile`、`joint_matrix_load(sg, t, address_space_cast<AS>(p), ld)`、`joint_matrix_mad(sg, acc, a, b, acc)`（D=A·B+C） |
| `no member named 'get_linear_id' in 'sycl::id<>'/'sycl::range<>'` | `:235/237/315/317` | `sg.get_group_id()` 回 `id` 沒有 `get_linear_id()` → `sg.get_group_linear_id()` / `sg.get_group_linear_range()` |
| `no matching constructor for initialization of 'xmx_detail::AccTile/ABfTile/BBfTile'` | `:250/256/262/331/338/343` | `joint_matrix(sg)` 構造子不存在（見上）→ 預設構造 + layout-templated 型別 |
| `no matching constructor for initialization of 'local_accessor<…,1>'`（`{range, no_init}`） | `:630–632` | **kernel 內不能**直接用 `{range, no_init}` 建 local_accessor（SYCL 2020 的 local_accessor ctor 要 handler&，無範圍 ctor）→ 三個 local_accessor 改由 `launch_attn_sparse_xpu` 的 `handler&`（command group）建、當 kernel 參數傳入，kernel 變數改為參數（`smem_q, smem_s, smem_o`）；`launch_attn_sparse_xpu` 用 `q.submit([&](handler& h){ local_accessor…{range,h}; h.parallel_for(nd_range<1>(gws,lws), [=](nd_item<1> it){…}); })` |
| `'barrier' is deprecated: use sycl::group_barrier() free function instead` | 22 處 | `it.barrier()` → `sycl::group_barrier(it.get_group())`（注意：group_barrier 要 group，不能直接丟 nd_item） |
|（host build）`call of overloaded '__hip_bfloat16(int)' is ambiguous` | `:752/917/924` | 在 superbuild host stub（有 uint16_t 與 float 兩個 ctor）`__hip_bfloat16(0)` 有歧義 → `__hip_bfloat16(static_cast<uint16_t>(0))` |

最後（attempt 5）：`icpx -fsycl` **exit 0、0 error、0 warning**（`logs/p22_sa_compile_attempt5.log` 空）。
另外：**phase-21 的舊版 `OLD-xpu-sparse-attn-p21` 本身也不 compile**（`unknown type name '__hip_bfloat16'/'bf16'`，20 errors，`logs/p22_sa_old_compile.log`）——NIMNIM 這版是第一個能編的。

**`xpu-vae-perf-opt`**（`icpx -fsycl --fsycl-unnamed-lambda -O3 -std=c++20 -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS -I …/include -I /opt/intel/oneapi/dnnl/2026.1/include -c …`）：

| 錯誤（實際） | 檔案:行 | 根因 / 修正 |
|---|---|---|
| `unknown type name '__hip_bfloat16'`（20+ errors；無 gates 時 attempt 1 也有） | `include/vae_perf_opt.hpp:137…`（header guard `!defined(__SYCL_DEVICE_ONLY__)` 把 struct 排除，誤以為 HIP 會提供） | oneAPI 2026.2 `<sycl/sycl.hpp>` **沒有** `__hip_bfloat16` → device pass 每個簽名/參數都失敗。移除 `!defined(__SYCL_DEVICE_ONLY__)`（維持 `__hip_bfloat16__`/`XPU_BF16_HOST_SHIM`/HIP 巨集 guard）；與 xpu-sparse-attn 相同做法。 |
| `too few arguments to function call, expected 2, have 1`：`rt.eng = dnnl::sycl_interop::make_engine(q);` | `src/vae_perf_opt.cpp:193` | oneDNN 2026.1 `sycl_interop::make_engine(const sycl::device&, const sycl::context&)`（NOTES-IMPL §6 verify-point 1 命中）→ `make_engine(q.get_device(), q.get_context())`。`make_stream(eng, q)` 的 `(const engine&, sycl::queue&)` 簽名存在，不動。 |
|（host build）`'usm' does not name a type` / `'t' was not declared`（`get_pointer_type`, `usm::alloc`） | `src/vae_perf_opt.cpp:121–122` | superbuild host stub 沒有 `usm::alloc`/`get_pointer_type` → 加進 stub（見 §2.3）。 |
|（host test）`'f32_to_bf16_rne' was not declared in this scope` 等 | `tests/test_vae_perf_opt.cpp:31/32/151/167` | 助手函式只存在 .cpp 的 anonymous namespace，test 只見 header → 把 `f32_to_bf16_rne`/`bf16_to_f32` 移進 header（inline，host+device 可呼叫），.cpp 移除重複定義。 |
|（host test）`call of overloaded '__hip_bfloat16(unsigned int)' is ambiguous` | `tests/…:171–177` | 同 host stub 的雙 ctor → `static_cast<uint16_t>(…)`。 |
|（host test）`invalid cast from type 'std::nullptr_t' to type 'sycl::queue*'` | `tests/…:394/417` | g++ 13 不接受 `reinterpret_cast<sycl::queue*>(nullptr)`（icpx/clang 可以）→ 改用 default `sycl::queue nq;`（host build 在 config/compile-time gate 就 return false，不會碰 queue） |
|（host test）`conv3d_bf16(...)` `invalid conversion from 'int32_t' to '__hip_bfloat16*'` | `tests/…:402` | 該呼叫**少了 `output` 參數**（prototype 把 oT 傳到 output 位置）→ 補回 `dummy`（`conv3d_bf16(nq, dummy,…, bias, output=dummy, oT,oH,oW,&err)`） |

最後（attempt 4）：`icpx -fsycl -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS` **exit 0、0 error、0 warning**（`logs/p22_vpo_compile_attempt4.log` 空）。
無 gates 的 `icpx -fsycl` 也 exit 0（attempt 2；fast-path 都會回 false → scalar fallback）。

### 2.2 Superbuild 整合（module_config / module_index / CMake）

- `xpu-superbuild/cmake/module_config.cmake`：新增 `MODULE_xpu_vae_perf_opt_*`（`DIR "xpu-vae-perf-opt"`, `HAS_CMAKE TRUE`, `STD 20`, `BUILD "host;sycl"`, `TEST "host;sycl"`, `NEEDS_B70 TRUE`, `NEEDS_WEIGHTS FALSE`, `NEEDS_GOLD FALSE`, `ITEM "new"`…），並把 `xpu_vae_perf_opt` 加進 `XPU_SUPERBUILD_MODULES` 尾端。
- `xpu-superbuild/CMakeLists.txt`：CTest host-test 清單加 `xpu_sparse_attn_test`、`xpu_vae_perf_opt_test`（現在 16 個）。
- `xpu-vae-perf-opt/CMakeLists.txt`：`find_package(DNNL QUIET)`；找到就把 `XPU_USE_ONEDNN` 的預設值設為 ON（`option()` 不覆蓋使用者顯式 `-D`；`XPU_USE_XMX_KERNELS` 是 superbuild 全域 option、b70 preset 預設 ON）。這樣 `cmake --preset b70` 時 `xpu_vae_perf_opt_sycl` 的 flags.make 是 `-DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS`，`find_package(DNNL REQUIRED)` 透過 cmake_shim 的 `dnnl::dnnl` alias 成功。**此前第一次 configure 是 `XPU_USE_ONEDNN:BOOL=OFF`（gate 沒開）**——已修並複驗（`XPU_USE_ONEDNN:BOOL=ON`）。
- module_index.md 未改（`xpu-sparse-attn` 原本就有；`xpu-vae-perf-opt` 只是新增，索引表的更新非必要；本報告代之）。
- `cmake_shim`：沿用 phase19 的 `phase19_setup_shim.sh`（複製 oneDNN 2026.1 package 到 `xpu-superbuild/cmake_shim/dnnl`、alias `dnnl::dnnl`→`DNNL::dnnl`）。

### 2.3 Superbuild host stub（`xpu-superbuild/common/sycl/sycl.hpp`）

因為新模組的 host 目標（`xpu_sparse_attn_host`、`xpu_sparse_attn_test`、`xpu_vae_perf_opt_host`、`xpu_vae_perf_opt_test`）在 superbuild 下用**共同的 host-only SYCL stub**（不是真的 SYCL），stub 要補上模組需要的 SYCL 2020 表面（這些都是 stub-only 的 host 支援；不影響 B70 真 SYCL build）：
`sycl::min/max`、單引數 `group_barrier`（`group_barrier(it.get_group())`；stub 的 `nd_item::get_group()` 回 `id`）、`sub_group::get_group_linear_id/get_group_linear_range`、`nd_item::get_group_linear_id`、`queue::fill(T*, const T&, size_t)`、`queue::parallel_for(nd_range<Dims>)`、`device`/`context`/`info::device::local_mem_size`/`get_info<T>()`、`queue::get_device/get_context/is_in_order`、`usm::alloc`/`get_pointer_type`、USM `malloc_*`/`free` overloads（device/context 形式）。
（原本的 stub 只有 phase-17 時期最小子集；phase-21 的 sparse-attn 舊版不需要這些，故未暴露。）

### 2.4 Configure / Build 結果（實際）

```bash
# B70；CPU-only（沒有開 device queue）
cd /tmp/xuan-xpu-p22/xpu-superbuild
bash scripts/phase19_setup_shim.sh
source /opt/intel/oneapi/setvars.sh && rm -rf build/b70 && cmake --preset b70
bash /tmp/xuan-xpu-p22/build_all_targets_p22.sh        # 逐 target make -j6
ctest --output-on-failure                              # 16/16
```

- configure：exit 0（`logs/p22_configure3.log`；最後一次；`XPU_USE_ONEDNN:BOOL=ON`）。
- 逐 target build（`logs/target_status.txt`、`logs/build_<target>.log`）：**63 BUILT / 0 FAILED**。
  - 與 phase 19 的 59 相同：59/59 全部仍 BUILT（XMX ON + oneDNN ON，cmake_shim active）。
  - 新增 4 個：`xpu_sparse_attn_test`、`xpu_vae_perf_opt_host`、`xpu_vae_perf_opt_sycl`、`xpu_vae_perf_opt_test`（`xpu_sparse_attn_host/sycl` 已在原 59 內）。
  - `xpu_vae_perf_opt_sycl`：object 內有 `dnnl_convolution_forward_primitive_desc_create` / `dnnl_matmul_primitive_desc_create` / `dnnl_memory_create_v2` …（oneDNN one path 真的編入），`flags.make` = `-std=c++20 -fsycl -O3`，`CXX_DEFINES = -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS`。
  - `xpu_sparse_attn_sycl`：object 內有 sycl-spir64 device image：`launch_sparse_prep_xpu`（nd_item<3>）+ `launch_attn_sparse_xpu` 的 fused kernel（nd_item<1>）+ `handler::fill`；SPIR-V `OpCooperativeMatrixMulAddKHR` ×5。
- 選項：XMX=ON（`XPU_USE_XMX_KERNELS=ON` superbuild 全域 + `XMX_KERNELS_DIR=…/xpu-xmx-kernels`），oneDNN=ON（`XPU_USE_ONEDNN=ON` for vae sycl、`DNNL_DIR=…/cmake_shim/dnnl`）。`xpu_vae_perf_opt_host` / `xpu_vae_perf_opt_test` 沒有 gates（host 版本永遠 fallback false）。
- 註：`xpu_sparse_attn_host` 在 icpx 的 b70 build 內（`-fsycl` 加在 sycl target 上，host target 用 regular icpx）；兩個 module 的 host target 都 BUILT。

### 2.5 SPIR-V / SLM 靜態審計（sparse-attn）

- unbundle `xpu_sparse_attn_sycl` 的 object → LLVM bitcode → `llvm-spirv --spirv-ext=+SPV_KHR_cooperative_matrix,+SPV_KHR_float_controls2` → SPIR-V（33 KB；`logs/p22_spirv_audit_sparse_attn.txt`）。
- 統計：`OpTypePointer` storage class 4 (Workgroup) ×5、`OpControlBarrier` ×20、`OpCooperativeMatrixMulAddKHR` ×5、`OpCooperativeMatrixLengthKHR` ×3。
- 原始碼的 SLM 佈局 static_assert 仍然成立：`2·kSmemQElems + 4·kSmemSElems + 4·kSmemOElems = 2·3072 + 4·4096 + 4·3072 = 65536` bytes = **64 KiB exactly / workgroup**（B70 XVE SLM 128 KiB → 每個 XVE 1 個 WG；這仍是最大風險）。
- **所有 barrier 在靜態檢查中都是 uniform**（`group_barrier(it.get_group())` 不在 divergent branch 內；`xmx_ok`/`have_tail`/`klen<=0` 都是 workgroup-uniform 條件；`if (tid < stride)` 在 barrier 之前、之後的 `group_barrier` 在迴圈外迭代處）。這是 phase-21 SLM 事故後最重要的教訓（任何 SLM race/無 barrier 都可能 engine reset）。
- 注意：phase-22 只做「compile + 靜態」層級；**還不能**保證 runtime 的 SLM 分配被 driver 接受（64 KiB exactly）——見 §5 Phase 23 gate。

---

## 3. Host tests（CPU only）

### 3.1 結果

| test | 結果 |
|---|---|
| `xpu_vae_perf_opt_test` | **87 passed / 0 failed**（exit 0；`logs/p22_host_test_xpu_vae_perf_opt.txt`） |
| `xpu_sparse_attn_test` | **38 passed / 0 failed**（exit 0；`logs/p22_host_test_xpu_sparse_attn.txt`） |
| `ctest`（b70 build） | **16/16 passed**（14 個 phase-19 host test + 這 2 個新 test；`logs/p22_ctest.txt`） |
| ASAN+UBSan | vae test 87/0 clean（`-fsanitize=address`；先前 ASAN 抓到 stack-buffer-overflow 已修，見 §3.2）；sparse test 38/0 clean（`-fsanitize=address,undefined`） |

### 3.2 NIMNIM 交付的 host test 從沒編過、從沒跑過——這階段一跑就是 15 個 fail + 一個 stack smash

我沒有對原始交付直接跑（因為一是 compile 不過；二是 host build 原始交付也要先 stub 補齊）。
以下是把「交付測試」修到能跑、並區分實作 bug vs 測試問題的明細（全部以 patch 記錄）：

**xpu-vae-perf-opt test（feat. 2 個真實 memory bug 在測試裡）**

1. **conv3d 測試 out[12] → 要 24**：`Cout=2`、輸出 `1×2×3×2×2=24`，原 `__hip_bfloat16 out[12]` → **stack-buffer-overflow**（ASAN 抓到，g++ 執行結束 "stack smashing detected"）。測試 bug。
2. **conv1d 測試**：`out_L = L − Kw + 1 = 3 − 1 + 1 = 3`（原 expectation 2 錯）；`out[4]` → 需 1×2×3=6 元素；原 `out[4]` 又被寫 6 → 另一個 stack buffer overflow。修 expectation & 大小（out[0..2]=oc0=[1,2,3]、out[3..5]=oc1=[4,5,6]）。測試 bug。
3. **config 測試**：header 預設 `precision = BF16`（README 的 config 表也是 BF16），原 test 把 default config 當 FP32 並期望 fast path disabled → fail。改為顯式 `c.precision = FP32` 再驗 disabled，並加一條「default precision == BF16」。測試 bug（預期與實作/文件不一致）。
4. **causal attention oracle**：原 `p0 = 1.0f` 寫死（只有在 s0 是 max 才對）；本例 s1=8 > s0=6 → 應 `p0 = exp(s0−max)`。測試 bug。
5. **RVQ 測試**：原以為 codebook 共用（q1 拿 q0 的 codebook）、data layout 用 `[B, Ta, latent_dim]`；但 header 文件（`quant_in/quant_out [B, latent_dim, Ta]`、`codebook [num_quantizers, codebook_size, codebook_dim]`）、device kernel `rvq`、以及既有 `xpu-audio-vae-encode::launch_quantizer_rvq` 都是 **per-quantizer codebook + channel-major [c][t]（channel stride = Ta）**。另外 `cb2[4]` 對 num_quantizers=2 時 reference 要讀 8 個（`num_quantizers·codebook_size·codebook_dim`）→ **越界讀**。測試 bug；依文件/device kernel 重寫 expectations 與 buffer（cb2[8]），含 Ta=2 的 q0t0/q0t1/q1 期望。實作（ref 與 device kernel）一致、與文件一致，**是對的**。
6. **null queue**：`*reinterpret_cast<sycl::queue*>(nullptr)` 被 g++ 13 拒絕（`invalid cast from std::nullptr_t`；icpx 可以）→ 換 `sycl::queue nq;`（host build 在 compile-time gate 就回 false、不碰 device）。
7. **conv3d fallback 呼叫少了 `output` 參數**（`conv3d_bf16(q, in, N,C,T,H,W, w, Cout,Kt,Kh,Kw, bias, output, oT,oH,oW, err)`）→ 補 `dummy`。

修後：**87 passed / 0 failed**；ASAN clean。

**xpu-sparse-attn（實作 bug 2 個 + 測試 bug 3 個）**

1. **實作 bug：`ordered_fp16_decode` 不是 `ordered_fp16_encode` 的反變換**（兩個 branch 對調）：
   encode：`u` 為非負 → `u ^ 0x8000`（high bit set）；負 → `~u`（high bit clear）。decode 要 `high bit set ? ordered ^ 0x8000 : ~ordered`，交付寫反了 → `decode(encode(0.0f)) = 0x7fff`（NaN）；`select_topk_blocks` 以 decode 後的 proxy 值排序，故 topk 選錯。修：decode branch 對調。→ 解掉 2 個 fail（ordered round-trip at 0、case A score fill desc）。
2. **實作 bug：`select_topk_blocks` 在 forced blocks（sink+diagonal）已填滿 topk 時，fill loop 仍會覆蓋 forced 項**：case B（nk=10, topk=2, diag 0..2）原本 `sel=[0,1]` 被 candidate 3/4/5 改成 `[0,5]`。修：fill loop 只在 `forced_cnt < topk` 時執行（`for (kb=0; kb<nk && forced_cnt<topk; ++kb)`）。
3. **測試 bug：`topk_ratio_for_relL2` 單調方向**：函式隨 target 單調遞減（target 越高 → ratio 越低）；原 check `ratio(0.05) >= ratio(0.01)` 反了（0.05 ≥ 0.5 false）→ 改 `ratio(0.01f) >= ratio(0.05f)`。
4. **測試 bug：bf16 round-trip stride-97 sweep** 掃到 NaN pattern（如 0x7FB1）：`f32_to_bf16_rne` 依設計會設 quiet bit → 0x7FF1 ≠ 0x7FB1。sweep 改為跳過 NaN（exp==0xFF 且 mantissa!=0）；infinity 照常 round-trip。
5. **測試 bug：block-attention f64 reference 沒含 synthetic tail**：pipeline 有 `tail_m/tail_l/tail_vec`（merge_tail），f64 ref 只算單一 block → relL2 0.114。把 ref 改成含同一個 tail（`tail_w = tail_l·exp(tail_m−mx)` 加入分母/分子）→ relL2 ≈ **1.96e-3**（bf16 rounding 級）→ PASS。tail-first 與 tail-last 的等價檢查（≤1e-6）維持 PASS。

修後：**38 passed / 0 failed**；ASAN+UBSan clean。

### 3.3 沒有修改但要記錄的 known assumptions（未驗證、留 Phase 23）

- vae-perf-opt：`dnnl::sycl_interop::make_engine(device, context)`、`make_stream(engine, queue&)` 的 runtime 行為、`primitive_desc(eng, a_md, b_md, bias_md, c_md, attr)` 參數序、`post_ops::append_sum(1.0f)`、顯式 stride 的 3-D batched matmul descriptor、`ncdhw/oidhw/ncw/oiw` format tag、`sycl::get_pointer_type` 的 USM 檢查、`queue::is_in_order()` — 都是 NOT verified（只有 compile 通過，非 runtime）。
- sparse-attn：`joint_matrix_mad` 的 `D=A·B+C` 結果方向（我 shim 用 `joint_matrix_mad(sg, acc, a, b, acc)` 即 in-place）、`joint_matrix_load` 對 dynamic accumulator 需 layout 參數（已給）、bf16 16×16×16 是否為 SIMD32 合法 tile（交付 NOTES §6 說未驗證）、SLM 64 KiB exactly 是否被 driver 接受、`sparse_xmx_available()` 需要 `local_mem_size >= 65536`。

---

## 4. 逐 target 建置結果（摘要）

- **63 BUILT / 0 FAILED**（清單見 `samples/p22_nimnim_build/logs/target_status.txt`）。
- 其中 **4 個新**：`xpu_sparse_attn_test`、`xpu_vae_perf_opt_host`、`xpu_vae_perf_opt_sycl`、`xpu_vae_perf_opt_test`。
- 原本 59 個：全部仍 BUILT（含 `xpu_bf16_attn_host/sycl`、`xpu_fusion`、`xpu_lora_upscale`…）。
- 兩個新 module 的 sycl targets：`xpu_sparse_attn_sycl`（80020 bytes .a；含 device image）、`xpu_vae_perf_opt_sycl`（538884 bytes .a；含 oneDNN primitives）。

---

## 5. 剩餘 blocker 與 Phase 23（B70 GPU 驗證）建議

**Phase 23 的 gate（照 phase 21 的安全規則）**：先**靜態核對**再**極小 shape**；單 process、single queue、≤98,304 WI、VRAM<2GiB；前後 `xpu-smi` / `dmesg Engine reset`（現在 21）/zombie/docker；任何 xe reset/Oops/zombie/SSH 無反應立刻停手回報。

1. **sparse-attn SLM 64 KiB 風險最大**：先做一个**極小的 1 slot**（例如 S_q=S_kv=128, H=1, D=128, topk_ratio 使 cand_cnt 小，或直接 `use_xmx=false` scalar 路徑）的 launch gate：
   - 先在 CPU 上讀 `sparse_xmx_available(q)` 回傳值（需要 GPU device：one tiny `queue` 的 dev query；**不 submit kernel**）確認 `local_mem_size >= 65536`；
   - 第一次真的 launch 只做 **scalar 路徑**（`sparse_xmx_available` 可暫時用 env 或直接測 `use_xmx=false` 的 branch），確認無 reset；
   - 再開 XMX path（`use_xmx=true`）：**只有當** `klen%16==0` 且 `D%16==0`；若不 OK → engine reset 立即停手，照 NOTES §8 fallback（O 拆兩個 d-half、兩次 pass，SLM 48 KiB）。
   - 注意 `group_barrier` 已取代 `it.barrier()`；所有 barrier 靜態上是 uniform；但是 `select_topk_blocks` 是「每 thread 冗餘做」，這在 device 上與 host 邏輯一致（decode 修正後排序正確）。
   - 輸出對 dense reference（或 scalar path）比 relL2 ≤ 5e-3（NOTES §7）。
2. **vae-perf-opt oneDNN 路徑**：先**不上 GPU** 用 `xpu-vae-perf-opt` 的 scalar reference + `VaePerfOptXpu::*` 逐 op：
   - 先確認 `make_engine(device, context)`（單一 engine/process；second device 會 fallback）、`make_stream(engine, q)` 與 `queue::is_in_order()` 的行為（in-order queue）。
   - **check_device_ptrs**（USM device/shared）→ 所有 fast path pointer 必須 device USM（malloc_device）；不要 host pointer。
   - 先小 shape：conv3d `[1,1,3,2,2] × [2,1,1,1,1]`、conv1d `[1,2,3]×[2,2,1]`、linear `[2,2]×[2,2]`、convT1d stride 2、rvq 小（B=1, latent=4, Ta=1）→ 與 host ref 比；再放大到 NOTES §8 的 39f 目標（relL2 ≤ 3e-3）。
   - 第一個 concern：`dnnl::convolution_forward` 5-D `ncdhw` bf16 支援、primitive scratchpad 大小（需要 caller workspace；`scratchpad_mode::user`）與 `scratch_ok`）→ 最好每 call 印出 scratchpad_bytes/workspace_bytes；真實 workspace `*_workspace_bytes` 是保守上界。
   - 第二個 concern：attention 的 oneDNN matmul ×2 + `softmax_update_rows` epilogue（`for_each_1d` chunk ≤98,304 WI）；tile 大小（BQ≤512、BK≤2048）→ 先小 shape 驗證，再看 `attention_workspace_bytes` 的 conservative 要求。
   - 第三：F16 path 只有 conv3d/conv1d/linear，且有 `f16_output_check`；先 BF16，F16 後。
3. **不要**在 Phase 23 一次同時開 sparse-attn XMX + vae oneDNN；一次一個 kernel、一個 process、一個 queue。
4. **尚未做**：`XPU_VAE_USE_ONEDNN` 原生 vae modules 目前**還沒**把 `VaePerfOptXpu` wiring 進去（這個模組目前是新增、additive；integration 在後續；不影響 phase22 的 compile/test）。integration 時要確認接上後 caller 都傳 device pointers + in-order queue。
5. **B70 狀態**：`/tmp/xuan-xpu-p22` **保留**（與 p19/p21 相同）；可 `rm -rf` 清掉。沒有其他 B70 變更；owner 容器/venv/系統套件沒動；沒 commit。

---

## 6. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE22.md` | 本報告 |
| `xpu/phase22/snapshot/` | phase-21 snapshot + 兩個 NIMNIM 模組覆蓋 + superbuild 整合 + 本階段修正（含 `OLD-xpu-sparse-attn-p21/`）；**不含** build/logs（4.5 MB） |
| `xpu/phase22/patches/p22_*.patch`（10 檔）+ `README.md` | 相對 NIMNIM 交付（兩模組）與 phase21 snapshot（superbuild）的 unified diff；`git apply -p1` 全部 OK、套後與 snapshot byte-exact |
| `samples/p22_nimnim_build/README.md` | 這批 logs/scripts 的說明與重現方式 |
| `samples/p22_nimnim_build/logs/target_status.txt`、`targets.txt`、`build_*.log` | 逐 target 建置（63 BUILT / 0 FAILED） |
| `samples/p22_nimnim_build/logs/p22_configure3.log` | 最後一次 `cmake --preset b70`（XPU_USE_ONEDNN=ON） |
| `samples/p22_nimnim_build/logs/p22_ctest.txt`、`p22_host_test_*.txt` | ctest 16/16；vpo 87/0；sparse 38/0 |
| `samples/p22_nimnim_build/logs/p22_{sa,vpo}_compile_attempt*.log`、`p22_sa_old_compile.log` | 編譯迭代錯誤/最終 clean 的證據（attempt 1: 20 errors → final: exit 0） |
| `samples/p22_nimnim_build/logs/p22_spirv_audit_sparse_attn.txt` | SPIR-V 審計（Workgroup SC=4、OpControlBarrier、CooperativeMatrixMulAddKHR） |
| `samples/p22_nimnim_build/logs/b70_safety_{before,final}.txt` | B70 安全狀態（reset=21 不變、GPU idle、0 zombie、owner healthy、uptime 連續） |
| `samples/p22_nimnim_build/scripts/{sync_snapshot_p22.sh,configure_b70_p22.sh,build_all_targets_p22.sh,run_host_tests_p22.sh,spv_stat.py,spv_detail.py}` | 重現腳本/審計工具 |
| B70 `/tmp/xuan-xpu-p22` | 保留供核對：snapshot + `xpu-superbuild/build/b70`（63-target build）+ `logs/` + `build_all_targets_p22.sh` |

**沒有 commit。** bot-2 / NIMNIM 原目錄未改（唯讀）。B70 開機、GPU idle、owner 容器 healthy、無 zombie、`Engine reset`=21（無新 reset）。
