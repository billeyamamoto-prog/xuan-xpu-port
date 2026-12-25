# XPU 第十七階段：B70 SYCL 編譯與 link 修復（18 個外鄉人 SYCL 模組；item 84）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE16.md`（host 建置 29 BUILT / 18 FAILED 全部是 SYCL target）。
本階段：**只做 compile + link**（沒有跑任何 GPU kernel、沒有 `xpu-smi` GPU job、沒有
poweroff/reboot、沒有停/重啟 owner 容器；`sudo -n docker ps` 全 healthy、`ss -ltn`
跑前檢查乾淨、GPU 全程 idle）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **快照** | 從 `xpu/phase16/snapshot/` 複製到 B70 `/tmp/xuan-xpu-p17`（不改 bot-2 原目錄）。Phase-16 patches 已在 snapshot 內（已套用）。所有修正只動這份 snapshot。 |
| **設定** | B70 `source /opt/intel/oneapi/setvars.sh`；`cmake -S xpu-superbuild -B build/b70`（= `b70` preset 等價）以 `icpx` 2026.2.1、`-DXPU_BUILD_SYCL=ON`、`-DXPU_USE_XMX_KERNELS=OFF`、`-DXPU_VAE_USE_ONEDNN=OFF`。透過 `cmake_shim`（`FindSYCL.cmake` + `dnnl-config.cmake`）把 oneAPI 的 `IntelSYCL::SYCL_CXX` / `DNNL::dnnl` 對應到模組 CMake 檔用的 `SYCL::sycl` / `dnnl::dnnl`。 |
| **建置** | 59 個 target 逐個 `make`：**49 BUILT / 10 FAILED**。Phase-16 的 18 個 FAILED SYCL target 中 **11 個現在 BUILT、7 個仍 FAILED**（另 4 個 test target 也 BUILT）。其他原本 host FAILED 的 module host target / CLI 也都 BUILT。 |
| **修了什麼** | 見 §2（19 個 patch、`xpu/phase17/patches/`）：(1) 真正的 oneAPI `<sycl/sycl.hpp>` 被 superbuild 自己的 host stub 遮蔽 → stub 以 `__has_include_next(<sycl/ext/oneapi/bfloat16.hpp>)` 判斷是否為真 oneAPI 而 `include_next`；(2) host stub 的 SYCL API 擴充成可編譯 kernel 原始碼的 subset（submit/parallel_for/handler/range/id/nd_item/nd_range/event/local_accessor/sub_group/reduce_over_group/…）；(3) bf16 型別單一可攜 struct（`.bits`、`explicit operator float`、guarded helpers）；(4) 多個 prototype 真實 source bug（`q` 參數衝突、`std::<f>f`、`return fail()` in void、`pstr` rvalue、缺欄位/缺 include、`local_accessor` 需 handler → 改 `q.submit(cgh.parallel_for)`、Fusion `for_each_1d` 只有宣告、AMD-only `__builtin_amdgcn_rcpf`、`JValue` 遞迴型別、C++17 vs `std::bit_cast`、`target_compile_options()` 在 `add_library()` 前等）。 |
| **仍然 FAILED（10）** | SYCL/device：`xpu_av_vd`、`xpu_video_vae_encode`、`xpu_longctx`、`xpu_qwen3vl_encoder_host/sycl`、`xpu_bf16_attn_host/sycl`、`xpu_sparse_attn_host/sycl`。測試：`xpu_conditioning_elementwise_sycl_kernels_test`。具體 blocker 見 §3。 |
| **沒碰 GPU** | 沒有 GPU kernel、沒有 xpu-smi job、沒有 dmesg 新 error、owner 容器 healthy、B70 開機。B70 `/tmp/xuan-xpu-p17` 保留供核對（可刪）。 |
| **交付** | `xpu/phase17/patches/`（19 個 patch）+ `xpu/phase17/snapshot/`（= phase16 snapshot + 這 19 patch，已 byte-exact 驗證）+ `samples/p17_sycl_build/`（target_status.txt、target_status.md、failures_summary.txt、每 target 的 build log、configure_b70.sh、build_all_targets.sh）+ 本檔。**沒有 commit**。 |

---

## 1. 做了什麼 / 怎麼建的

### 1.1 Snapshot

```bash
# 在 cubi 上，從 phase16 snapshot 複製到 B70 /tmp/xuan-xpu-p17（不改 bot-2）
cd xpu/phase16/snapshot   # <- patched phase16 snapshot
tar cf - . | ssh b70 'mkdir -p /tmp/xuan-xpu-p17 && cd /tmp/xuan-xpu-p17 && tar xf -'
```

確認 Phase-16 patches 已在 snapshot 中（tarball 對比：`xpu-av-vd`、`xpu-superbuild`、
`xpu-video-vae-encode` 等 only CMakeLists/common headers 有 diff，和 `xpu/phase16/patches/README.md`
一致）。所有本階段的修改先在 B70 `/tmp/xuan-xpu-p17` 與 local `/tmp/p17snap` 的相同副本中
進行，之後同步、diff 出 19 個 patch。

### 1.2 Configure（`b70` preset 等價）

`cmake/b70` preset 本身會失敗於兩個 oneAPI 2026.2 的實際 package 名稱：
- 模組 CMakeLists `find_package(SYCL REQUIRED)` 期待 `SYCL::sycl`；oneAPI 只提供
  **IntelSYCL** package（`IntelSYCL::SYCL_CXX`，`-fsycl`）。
- 模組 `target_link_libraries(... dnnl::dnnl)`；oneDNN 2026.1 install 的是
  **`DNNL::dnnl`**。

本階段以 `cmake_shim`（在 `/tmp/xuan-xpu-p17/cmake_shim`，由 `configure_b70.sh` 建）
解：`FindSYCL.cmake` 建立 `SYCL::sycl`（INTERFACE、`-fsycl` compile+link flag）並
`find_library(sycl)`；`dnnl-config.cmake` 以 `ALIAS DNNL::dnnl → dnnl::dnnl` 並帶
`dnnl_INCLUDE_DIRS`。`b70` preset 的 `CMAKE_PREFIX_PATH` 只需要 `$SHIM;$CMAKE_PREFIX_PATH`。
（沒改 superbuild 的 CMakePresets，維持原樣；`configure_b70.sh` 是重現用的等價命令。）

```bash
source /opt/intel/oneapi/setvars.sh
bash samples/p17_sycl_build/configure_b70.sh     # == cmake -S xpu-superbuild -B build/b70 \
#   -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_STANDARD=20 \
#   -DCMAKE_PREFIX_PATH="$SHIM;$CMAKE_PREFIX_PATH" -DCMAKE_MODULE_PATH="$SHIM" \
#   -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON \
#   -DXPU_USE_XMX_KERNELS=OFF -DXPU_VAE_USE_ONEDNN=OFF
bash samples/p17_sycl_build/build_all_targets.sh # per-target make；logs in /tmp/xuan-xpu-p17/logs
```

也可以 `cmake --preset b70` 的等價直接跑（本質相同）；`b70` preset 沒帶 shim 會停在
`find_package(SYCL REQUIRED)`（見上）。

### 1.3 Build

`build_all_targets.sh` 逐個 target `make -j6`，記錄 `BUILT`/`FAILED` 到
`logs/target_status.txt`，每 target 一個 `logs/build_<target>.log`（失敗的第一個 error 在
`logs/failures_summary.txt`）。實測：**49 BUILT / 10 FAILED**。

### 1.4 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase17/patches/p17_*.patch`（19 檔）+ `README.md` | 相對 `xpu/phase16/snapshot/` 的 unified diff；`git apply --check` 全部 OK，套後與 `xpu/phase17/snapshot/` byte-exact |
| `xpu/phase17/snapshot/` | phase16 snapshot + 這 19 patch 的結果（3.9 MB，75 項） |
| `samples/p17_sycl_build/REPORT.md` | 建置結果摘要 + 修了什麼 + 剩餘 blocker |
| `samples/p17_sycl_build/logs/target_status.txt` / `target_status.md` | 逐 target BUILT/FAILED |
| `samples/p17_sycl_build/logs/build_<target>.log` | 每個 target 的 build log（含 error） |
| `samples/p17_sycl_build/logs/failures_summary.txt` | FAILED target 的第一批 error |
| `samples/p17_sycl_build/configure_b70.sh`、`build_all_targets.sh` | 重現用腳本 |
| `XPU_PORT_PHASE17.md` | 本報告 |
| B70 `/tmp/xuan-xpu-p17` | 保留供核對（可刪）；`build/b70`、`logs/`、`cmake_shim/` 在裡面。 |

---

## 2. 修正清單（詳細見 `xpu/phase17/patches/README.md`）

### 2.1 類別

1. **真 oneAPI `<sycl/sycl.hpp>` 被遮蔽**（最重要）
   superbuild 的 `include_directories(common)` 使 `common/sycl/sycl.hpp`（host stub）
   在 include path 上先於 oneAPI 的系統目錄；即便 `icpx -fsycl`，所有 `#include
   <sycl/sycl.hpp>` 仍落到 stub（stub 只有 queue/malloc/wait）→ 大量
   `no member named submit`/`handler`/`range`/`id` 等。
   修：`common/sycl/sycl.hpp` 在 `icpx -fsycl` 且 **`__has_include_next(<sycl/ext/oneapi/
   bfloat16.hpp>)`**（只有真 oneAPI 有；module 的 stub mapping 不會有）時
   `#include_next <sycl/sycl.hpp>`，並在該分支提供 `__hip_bfloat16` struct +
   `<cstdint>/<cstring>`。這個 discriminator 很重要：`xpu-pipeline-integration/include/sycl/sycl.hpp`
   也是個 stub mapping，`__has_include_next(<sycl/sycl.hpp>)` 也會為真（曾造成
   `sycl::queue` incomplete type 的 regression）；改用 `ext/oneapi/bfloat16.hpp` 後
   就分得清「真 oneAPI」與「module stub」。
2. **host stub 的 SYCL API subset 擴充**（`common/sycl/sycl.hpp`，serial host 執行）
   `submit`、`parallel_for`、`handler`、`range<N>`、`id<N>`、`item<N>`、`nd_item<N>`
   （含 `get_group/get_group_range/get_local_range/get_local_id/barrier/get_sub_group`）、
   `nd_range<N>`、`event`、`local_accessor<T,N>`（`{range, no_init}`、`{range, cgh}`、2-D
   row proxy `smem[r][d]`）、`no_init`、`sub_group`、`reduce_over_group`/`any_of_group`/
   `group_barrier`、`plus<T>`/`maximum<T>`/`minimum<T>`/`logical_and<T>`、`__sycl_inline__`、
   `SYCL_EXTERNAL`、`reqd_sub_group_size`。讓 `_host` target 也能編 SYCL kernel 檔。
3. **bf16 型別**
   所有模組 bf16 header（`bf16_rne.hpp`/`bf16_compat.hpp`/`xmx_compat.hpp`）改為同一個
   可攜 `struct __hip_bfloat16 { uint16_t bits; … explicit operator float() … }`（不再
   alias 到 `sycl::ext::oneapi::bfloat16`，因為原型碼到處用 `.bits` 與
   `static_cast<float>`），並加 guarded `bf16_raw_bits`/`bf16_from_raw`（原先多個模組
   同時 include 會 redefinition）。
4. **prototype 真實 source bug**（見 patch README 逐模組）：
   - `queue& q` 與名為 `q` 的 buffer 參數衝突（av-vd `launch_rmsnorm_qk_rope`/
     `launch_apply_rope`、cross-attn `launch_cross_attention`）
   - `std::expf/sqrtf/...` 改 `std::exp/sqrt/...`（icpx 的 `<cmath>` `std::` 只有
     float/double overload）
   - `void` launch 函式 `return fail(...)` → `fail(...); return;`
   - `pstr(s, i + 1, mv)` 的 `size_t&` rvalue → 區域 `vi`
   - `SafetensorsView`/`SafetensorsView`-like 無 default ctor → `= default`
   - 缺 struct 欄位：`AudioConvT1dView.dilation`、`VideoVaeDecoderConfig.rms_norm_eps`、
     `Qwen3VLConfig.te_output_mode`、`EncoderSchema.{spatial_downsample_factor,
     temporal_downsample_factor, out_channels}`
   - `for_each_1d` 在 Fusion 只有宣告（定義在 driver .cpp）→ 移進 header inline；
     `MlpFusionConfig` driver/kernels 兩個重複 struct → 轉換；`launch_fused_downproj_quant_xpu`
     缺宣告；`use_xmx` 參數在 header 宣告缺失
   - `__builtin_amdgcn_rcpf`（AMD-only）→ portable reciprocal
   - `__global`（HIP qualifier）巨集在 kernel 檔
   - `__hip_bfloat16{0}` brace-init 歧義 → `static_cast<uint16_t>(0)`
   - `local_accessor{range, no_init}` 在 real SYCL 需要 `handler&` → 在
     bf16-attn / sparse-attn / longctx 改為 `q.submit([&](handler& cgh){ cgh.parallel_for(
       nd_range, [=, &cgh](nd_item<1> it){ kernel(..., it, cgh); });});`（這是 SYCL 2020
       的正確寫法；stub 也接受 `{range, cgh}` ctor）
   - `JValue` 的 `std::vector<std::pair<std::string, JValue>>` 用 incomplete type →
     libstdc++ static_assert → `unique_ptr<JValue>` 間接、copy 改 const-ref
   - 4 個模組的 CMake `CMAKE_CXX_STANDARD 17` → 20（用到 `std::bit_cast`）
   - `xpu-video-vae-encode/CMakeLists.txt` 的 `target_compile_options(... ` 在
     `add_library()` 之前（在 target 還不存在時呼叫 → configure abort）→ 移到
     `add_library()` 之後；也不再把 `XPU_VAE_USE_ONEDNN` 強制 ON（尊重使用者
     `-DXPU_VAE_USE_ONEDNN=OFF`）
   - 測試檔：`sycl::queue{}` temporary → 區域 lvalue queue；`ceil_div_i32` 未宣告 →
     test 內 helper；`y_ref` bf16 vector 當 f32 用 → `std::vector<float>`（real bug）
   - 其他：`ref_mask_grid_value` 用未宣告的 `y`/`x`；reinject 的 anon-namespace 重複
     定義（`keyframe_audio_start_t` ambiguous）；`xpu-longctx` 多餘的
     `#include "sycl_kernels.hpp"`（不存在）、`kNegInf`/`kMaxWorkgroups`/`kThreadsPerWG` 未定義；
     sparse-attn 的 `using bf16 = __hip_bfloat16`、`<bit>`、ill-formed
     `bit_cast<float>(uint16_t)`；`<array>`/`<string>` 缺 include；
     `plan_device_bytes()` const 方法寫 member → `mutable`；`xpu_xmx_kernels_sycl` OK。

### 2.2 逐模組 compile/link 結果表（`logs/target_status.txt`）

**BUILT（49）**：`convert_weights`、`muxer`、`sample_schedule`、`tokenize`、
`test_stage_runtime`、`test_vmm_staging_allocator`、`xpu_addguide_multiref_host`、
`xpu_addguide_multiref_python`、`xpu_addguide_multiref_sycl`、
`xpu_addguide_reinject_sycl_kernels_host`、`xpu_addguide_reinject_sycl_kernels_sycl`、
`xpu_audio_vae_encode_host`、`xpu_audio_vae_encode_sycl`、`xpu_cli_runner`、
`xpu_cli_runner_host`、`xpu_cli_runner_test`、`xpu_comfyui_gold_probe_python`、
`xpu_conditioning_elementwise_sycl_kernels_host`、
`xpu_conditioning_elementwise_sycl_kernels_sycl`、`xpu_conditioning_host`、
`xpu_conditioning_sycl`、`xpu_conditioning_test`、`xpu_controlnet_host`、
`xpu_controlnet_sycl`、`xpu_controlnet_test`、`xpu_cross_attn_grounding_host`、
`xpu_cross_attn_grounding_sycl`、`xpu_elementwise_host`、`xpu_elementwise_test`、
`xpu_fusion`、`xpu_lora_upscale`、`xpu_lora_upscale_sycl_kernels_host`、
`xpu_lora_upscale_sycl_kernels_sycl`、`xpu_lora_upscale_sycl_kernels_test`、
`xpu_missing_modules_host`、`xpu_pipeline`、`xpu_pipeline_integration_host`、
`xpu_preprocess_host`、`xpu_preprocess_test`、`xpu_te_vae_stage_runtime_host`、
`xpu_validation_harness_python`、`xpu_vmm_staging_allocator_host`、
`xpu_xmx_kernels_host`、`xpu_xmx_kernels_sycl`、`xpu_xmx_kernels_test`、
`xpu_cross_attn_grounding_test`、`xpu_addguide_reinject_sycl_kernels_test`、`xpu_audio_vae_encode_test`。

**FAILED（10）** — blocker 摘要（完整 error 見 `logs/failures_summary.txt`）：

| target | blocker（第一個 error） | 類別 |
|---|---|---|
| `xpu_av_vd` | `av_vd_xpu.cpp:1121` 把 `bw.norm1_w.weight`（`const float*`，driver 的 f32 weight view）傳給 `launch_rmsnorm_qk_rope(..., const __hip_bfloat16* norm_w, ...)` | **f32 vs bf16 型別設計不一致** |
| `xpu_video_vae_encode` | `video_vae_encode_xpu.cpp:296` `static_cast<const char*>(const float*)`、`sycl::event` 用於 bool context；後續欄位/型別不符 | driver 型別/設計 bug |
| `xpu_qwen3vl_encoder_host/sycl` | `qwen3vl_encoder_xpu.cpp:483` `__hip_bfloat16*` → kernel 參數 `float*`（f32/bf16 不一致） | f32 vs bf16 |
| `xpu_bf16_attn_host/sycl` | `xpu_bf16_attn.cpp:274` 另一 kernel（float* `out` 版本）cast 成 `__hip_bfloat16*`；`handler&` 不能當 kernel 參數（SYCL 不允許） | kernel 簽名需再重構 |
| `xpu_sparse_attn_host/sycl` | `attn_sparse_xpu.cpp:309` ill-formed `bit_cast`；`v_scale` 未宣告（340） | kernel 內變數/型別 bug |
| `xpu_longctx` | `sycl_kernels.cpp:322` `kMaxWorkgroups`/`kThreadsPerWG` 未定義；`xpu_longctx_xpu.cpp:77` `bool` 回傳給 `sycl::event` | 缺常數定義（driver 裡叫 `kThreads`）+ 回傳型別 |
| `xpu_conditioning_elementwise_sycl_kernels_test` | `test_...cpp:183` bf16/float 向量型別不符（`y_ref` 等還有幾處） | test 小修 |

---

## 3. 限制 / 未覆蓋 / 注意事項

- **沒有跑任何 GPU kernel**（本階段只 compile+link）。B70 GPU 全程 idle；`xpu-smi`
  stats 只在跑前檢查（owner 容器 healthy、`ss -ltn` 清理、無 zombie/Oops）。
- **沒有做 parity / big-shape benchmark**（後續階段）。
- 上述 10 個 SYCL target 的 blocker 多是 prototype 真的設計/型別問題（f32 與 bf16
  的 weight/緩衝型別不一致、kernel 簽名與 driver 呼叫不符、缺常數定義），不是
  「再補一個 flag」就能過；需要 source-level 決定（可能要回到外鄉人原設計）。
- `xpu_longctx`、`xpu_bf16_attn`、`xpu_sparse_attn` 的 `local_accessor` 已用 SYCL 2020
  正確寫法（`handler& cgh` + `cgh.parallel_for`）；`xpu_bf16_attn` 仍有一個 kernel
  簽名的 `handler&` 參數要改（見上表）——這是剩下的那一小步。
- Host g++ build（Phase 16 的 `build/host`）本階段沒重跑；Phase 16 的
  `/tmp/xuan-xpu-p16` 保留未動。
- `xpu/phase17/patches/` 是相對 **phase16 snapshot**（不是原始 tarball）的 diff；
  `xpu/phase17/snapshot/` 就是 phase16 snapshot + 這些 patch 的結果。
- CMake shim 是本階段為 oneAPI 2026.2 的 package 名稱差異所做的工作不動
  `CMakePresets.json`；建議下一階段把 shim 納入 superbuild（例如在
  `cmake/module_config.cmake` 或 superbuild CMakeLists 裡 `find_package(IntelSYCL)` /
  `DNNL::dnnl` → 產出 `SYCL::sycl`/`dnnl::dnnl` INTERFACE targets），讓 `cmake --preset
  b70` 本身就能 configure。

---

## 4. 下一步（Phase 18 建議）

1. **解掉剩餘 10 個 SYCL target 的設計級 blocker**（先看 §2.2 表）：
   - av-vd：確認 decoder 的 norm/weight 到底是 f32 還是 bf16，把 kernel 簽名與 driver
     對齊（或加一個 f32 `launch_rmsnorm_qk_rope` overload）。
   - qwen3vl：同類 f32 vs bf16（`qwen3vl_encoder_xpu.cpp:483`）。
   - bf16-attn：把 `handler&` 從 kernel 參數移掉（改成 `cgh` 傳 local_accessor，
     或 kernel 內部直接建；SYCL 不允許 handler 當 kernel 參數）。
   - sparse-attn / longctx：補 `kMaxWorkgroups`/`kThreadsPerWG`/`v_scale` 等定義、
     修 `bit_cast`。
   - video-vae-encode：driver 型別/欄位。
2. **補測試小修**（剩 `xpu_conditioning_elementwise_sycl_kernels_test`）：bf16/float vector 型別；`xpu_cross_attn_grounding_test`、`xpu_addguide_reinject_sycl_kernels_test`、`xpu_audio_vae_encode_test` 已修好 BUILT。
3. **回到 GPU parity / 小 shape smoke**（單 process 單 handle、≤98,304 work-items、
   VRAM <24 GB、pinned staging、跑前後 `xpu-smi`/`dmesg`/zombie 檢查）。優先順序：
   av-vd（audio decode/encode + video VAE decode）、video-vae-encode、
   qwen3vl-encoder、audio-vae-encode、lora-upscale（Stage C）、bf16-attn /
   sparse-attn / cross-attn-grounding / addguide-reinject、
   lora-upscale-sycl-kernels / conditioning-elementwise-sycl-kernels —— 都需
   weights/gold 或 synthetic tiny shape。
4. **把 shim 納入 superbuild**（讓 `cmake --preset b70` 直接可用），並把這些 patch
   回饋外鄉人（bot-2 沒動；若回饋需先重新同步再 diff）。
5. Host-only regression gate：Phase 16 的 29 host target + 9 test binary 應繼續綠；
   本階段 b70(icpx) build 也把 host CLI/target 都編過了（`xpu_missing_modules_host`、
   `xpu_cli_runner*` 等），可一併當 gate。

---

## 5. 重現（B70）

```bash
# 0) 安全檢查（只讀）
ssh b70 'sudo -n docker ps --format "{{.Names}} {{.Status}}"; ss -ltn; uptime'
ssh b70 'sudo -n xpu-smi stats -d 0 | head -20; sudo -n dmesg | tail -5'

# 1) 快照（cubi → B70）
cd xpu/phase16/snapshot && tar cf - . | ssh b70 'mkdir -p /tmp/xuan-xpu-p17 && cd /tmp/xuan-xpu-p17 && tar xf -'

# 2) 套 phase17 patches（在 snapshot root）；或直接 scp xpu/phase17/snapshot
cd /tmp/xuan-xpu-p17 && for p in .../xpu/phase17/patches/p17_*.patch; do patch -p1 < "$p"; done

# 3) configure + build（building 腳本在 samples/p17_sycl_build/）
bash .../samples/p17_sycl_build/configure_b70.sh
bash .../samples/p17_sycl_build/build_all_targets.sh   # 逐 target make；logs → /tmp/xuan-xpu-p17/logs
cat /tmp/xuan-xpu-p17/logs/target_status.txt
```

---

## 6. 參考

- `samples/p17_sycl_build/REPORT.md`、`logs/`（target_status、failures_summary、per-target build logs）。
- `xpu/phase17/patches/README.md`（patch 對照表）、`xpu/phase17/snapshot/`（修正後 snapshot）。
- `XPU_PORT_PHASE16.md`（host 建置：29 BUILT/18 FAILED、356 checks、harness）、
  `XPU_PORT_PHASE15.md`（av-vd 的 icpx 獨立 driver 驗證與 parity）。
- oneAPI：`/opt/intel/oneapi/compiler/2026.2`（IntelSYCL package）、
  `/opt/intel/oneapi/dnnl/2026.1`（`DNNL::dnnl`）。
- 外鄉人：bot-2 `xpu-superbuild`、`xpu-*`（本階段沒動 bot-2）。
