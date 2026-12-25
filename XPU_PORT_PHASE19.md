# XPU 第十九階段：修復 4 個 runtime/測試失敗 + superbuild genex/cmake_shim（B70，CPU only；item 87）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE18.md`（59/59 BUILT；9 個 host test 356/0；conditioning_elementwise 19/19；
4 個 pre-existing runtime/測試失敗待修）。

本階段 **只做 CPU host compile + host tests**：沒有跑任何 GPU kernel、沒有 `xpu-smi` GPU job、
沒有 poweroff/reboot、沒有停/重啟 owner 容器；B70 全程開機、GPU idle、owner 容器 healthy、
無 zombie。所有 host test 都是 build tree 裡的 **host-stub 執行檔**（`ldd` 無 `libsycl`，CPU 上跑）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **快照** | `xpu/phase18/snapshot/` → B70 `/tmp/xuan-xpu-p19`（不改 bot-2；`/tmp/xuan-xpu-p18-clean` 保留供對照）。修正後回寫 `xpu/phase19/snapshot/`（= phase18 snapshot + 26 個 patch + cmake_shim/scripts）。 |
| **設定** | `cmake --preset b70`（icpx 2026.2.1、C++20、oneAPI 2026.2、oneDNN 2026.1）；snapshot 內建 `cmake_shim` 由 `module_config.cmake` 自動偵測（`FindSYCL.cmake` → `SYCL::sycl`；`dnnl-config.cmake` → `dnnl::dnnl` alias）；`XPU_USE_XMX_KERNELS=ON`（預設 ON、`XMX_KERNELS_DIR` 自動指向 sibling `xpu-xmx-kernels`）、`XPU_VAE_USE_ONEDNN=ON`（dnnl 找到即 ON）。 |
| **建置** | 從 clean snapshot `cmake --preset b70` → 逐個 target `make`：**59 BUILT / 0 FAILED**（XMX ON + oneDNN ON；`xpu_fusion`、`xpu_lora_upscale` 現在是真 `-fsycl` target）。 |
| **4 個失敗** | 全部修好（都是實作/測試期望 bug，**不需要 GPU**）：cross-attn 18/18、addguide-reinject 14/14、audio-vae 24/24、lora-upscale 13/13。 |
| **host tests** | **14 個 host test binary 全部 exit 0：444 checks / 0 failed**（Phase 16 的 9 個 356 + conditioning_elementwise 19 + 今次修的 4 個 14+24+18+13 = 69）。CTest 14/14 pass。 |
| **額外發現** | ① `XPU_USE_XMX_KERNELS` 這個 CMake option 從來沒有被定義成 macro，`#ifdef XPU_USE_XMX_KERNELS` 的 fast path 是 dead code → 今次在 CMake 補 `XPU_USE_XMX_KERNELS=1`；② `xpu-longctx` 的 `LongCtxConfig` 缺 `causal` 欄位（XMX macro 一開就 compile error）→ 補欄位並讓 scalar kernel 也用；③ `xpu_cli_runner` 的 timeout 路徑 detach 一條持 stack 參照的 thread → 偶發 SIGSEGV（~1/3 次）→ 改成 worker 持有 heap state 且 caller 一定 join（20/20 次穩定）。 |
| **沒碰 GPU** | 沒有 GPU kernel、沒有 xpu-smi job；dmesg 只多 CPU 端的 segfault/trap（修好的 lora/ cli_runner 測試在修之前的舊 binary 執行時產生；修完後 20 次重跑無新 trap）。owner 容器 healthy、B70 開機、無 zombie。 |
| **交付** | `xpu/phase19/patches/`（26 patch + README）、`xpu/phase19/snapshot/`、`samples/p19_host_tests/`（logs/ 59 build log + target_status + host_test_outputs_p19.txt + ctest_p19.txt + configure.log + 3 個重現腳本）、本檔。**沒有 commit**。 |

一句話：4 個 pre-existing host test 失敗全部是實作/測試期望 bug（buffer 尺寸/對齊、mask 迴圈
只看 token 0、plan/stage 語義不一致、convrot group > K 越界、bf16 RNE 誤把 exact 值當 tie、
strength==0 short-circuit 次序、Stage C reference 多處 buffer 尺寸不符），已修；superbuild
把 fusion/lora-upscale 的 `-fsycl` genex 改成 `Intel,IntelLLVM`、cmake_shim 納入 snapshot 並
自動偵測、補上 XMX macro，`cmake --preset b70` clean 重跑 59/59 BUILT；14 個 host test binary
444/0 全 PASS；仍然沒有跑任何 GPU kernel。

---

## 1. 怎麼建的 / 怎麼重現

### 1.1 Snapshot

```bash
# cubi：把 phase18 snapshot 送到 B70
cd xpu/phase18/snapshot && tar cf /tmp/p19snap.tar . && scp -q /tmp/p19snap.tar b70:/tmp/p19snap.tar
ssh b70 'rm -rf /tmp/xuan-xpu-p19 && mkdir -p /tmp/xuan-xpu-p19 && cd /tmp/xuan-xpu-p19 && tar xf /tmp/p19snap.tar'
# 修正（見 §2）→ 回寫 xpu/phase19/snapshot（不含 build/）
```

### 1.2 Configure / Build（clean）

`samples/p19_host_tests/configure_b70_p19.sh`：

```bash
source /opt/intel/oneapi/setvars.sh
P19=/tmp/xuan-xpu-p19
bash $P19/xpu-superbuild/scripts/phase19_setup_shim.sh   # 複製 oneDNN 2026.1 package 到 cmake_shim/dnnl
cd $P19/xpu-superbuild && rm -rf build/b70 && cmake --preset b70
bash samples/p19_host_tests/build_all_targets_p19.sh $P19 $P19/logs   # 逐 target make -j6 → target_status.txt
bash samples/p19_host_tests/run_host_tests_p19.sh $P19                # 14 個 host test + ctest
```

實際結果：`configure` exit 0（`-- xpu-superbuild: phase 19 cmake_shim active: .../cmake_shim`），
`target_status.txt` **59 BUILT / 0 FAILED**，`ctest` **14/14**，host tests **14/14 exit 0（444 checks / 0 failed）**。
（preset 內 `jobs` 從不合法的 `${logicalProcessors}` 改成 `6`，CMake 3.28 才能讀。）

### 1.3 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase19/patches/p19_*.patch`（26 檔）+ `README.md` | 相對 phase18 snapshot 的 unified diff；`git apply -p1` 全部 OK，套後與 `xpu/phase19/snapshot/` byte-exact（已驗） |
| `xpu/phase19/snapshot/` | phase18 snapshot + 26 patch + `xpu-superbuild/cmake_shim/` + `scripts/phase19_setup_shim.sh`（4.0 MB） |
| `samples/p19_host_tests/logs/target_status.txt` | 逐 target BUILT/FAILED（59 BUILT） |
| `samples/p19_host_tests/logs/build_<target>.log` | 59 個 build log |
| `samples/p19_host_tests/logs/host_test_outputs_p19.txt` | 14 個 host test binary 的完整輸出（exit=0） |
| `samples/p19_host_tests/logs/ctest_p19.txt` | ctest 14/14 |
| `samples/p19_host_tests/logs/configure.log` | `cmake --preset b70` 的 configure log |
| `samples/p19_host_tests/configure_b70_p19.sh`、`build_all_targets_p19.sh`、`run_host_tests_p19.sh` | 重現腳本 |
| `XPU_PORT_PHASE19.md` | 本報告 |
| B70 `/tmp/xuan-xpu-p19` | **保留**供核對（29 MB，含 build/b70）；`/tmp/xuan-xpu-p19build` 是 logs 暫存；舊 `/tmp/xuan-xpu-p18-clean` 不動（Phase 18 保留） |

---

## 2. 4 個失敗的根因與修正

全部都是 **實作 bug 或測試期望錯誤**（不是需要 GPU/SYCL device）：這些 test 跑的是 host-stub
reference / host driver，用 CPU 就能覆蓋。逐項：

### 2.1 cross-attn（`xpu_cross_attn_grounding_test`：10/12 → 18/18）

- 根因（實作 bug + 測試 bug）：
  1. `plan_device_bytes(S, S_ref)` 用 `cached_kv_bytes_ +=` 累加、從不重置；且 `stage()` 內部
     重新 `plan_device_bytes(max_seq_len, max_ref_len)` 來決定 `need` 與 offset，但 caller 用
     `plan_device_bytes(S, S_ref)`（S=16, S_ref=8）的大小配置 buffer → `stage()` 回
     "device buffer too small"（need 65536 vs have 16384）。這是 phase18 §3.2 說的 plan/stage 語義不一致。
  2. KV cache 測試拿從未寫入的 local `ck`/`cv` vector 比對（要讀 returned `ck_dev`/`cv_dev`）。
- 修正：`plan_device_bytes` 改成「依傳入的 (S, S_ref) 設定（非累加）out/kv bytes」；
  `stage()` 沿用上次 plan 的尺寸（clamp 到 max）並用 256-byte aligned slice；只有在從未
  plan 過時才 plan maxima。測試改比對 `ck_dev`/`cv_dev`。API/fallback 不變。
  `cross_attend relL2 = 1.216415e-07 < 1e-4`。

### 2.2 addguide-reinject（`xpu_addguide_reinject_sycl_kernels_test`：12/14 → 14/14）

- 根因（測試期望錯誤 + reference 實作 bug）：
  1. `5 frames` 期望 `latent_t=1` 錯：17k+5 family 是 `cf=5 → k=0 → latent_t = 2 + 5k = 2`；
     「still（latent_t=1）」是 raw frame <5（同 `xpu-preprocess` 的 `sample_ref_video` test：
     「5 frames -> cf=5, latent_t=2 (k=0)」）。
  2. `ref_reinject_step_video()`（reference）只用 `token_grid_mask[i]`（i < vp）處理第一個
     token，迴圈完全沒有 T：latent 是 `[C, T, vp]`（ncthw），mask 是 `[T, vp]`；t≥1 的
     tokens 從未被 anchor → 「mask==0 → anchor」失敗。測試也只給了 T*vp 的一排 mask。
- 修正：`ref_reinject_step_video` 改成對每個 (c, t) 以 `token_grid_mask + t*vp + i` 對
  `(c*T + t)*vp + i` 做 `m*io + (1-m)*anchor`；測試 mask 改成 `[T, vp]`、5 frames 期望
  latent_t=2。`ref_reinject_step_audio` 不變（audio mask 本來就 [2, Ta]）。

### 2.3 audio-vae（`xpu_audio_vae_encode_test`：23/24 → 24/24）

- 根因（測試期望錯誤）：`WorkspaceSlice::bytes` 是 256-byte aligned（`encode_workspace_bounds`
  對每個 slice 做 `align_up_sz`，同一測試的「all slices 256-byte aligned」也驗了這點），但
  測試拿 raw `bs*1*(T+6)*4 = 5,120,096` 比；實際 = 5,120,256。實作沒問題。
- 修正：期望改成 `align_up_sz(raw, 256)`（`(raw + 255) & ~255`）。

### 2.4 lora-upscale（`xpu_lora_upscale_sycl_kernels_test`：abort exit 134 → 13/13）

- 根因（多個）：用 ASan 找到整條鏈：
  1. `ref_hadamard_convrot_f32(group=256)` 在 K=64 時 `for (base=0; base<K; base+=group)` 只跑
     base=0 但處理 256 個元素/row → 每 row 越界寫 192 floats（heap corruption → glibc
     `malloc(): corrupted top size`，exit 134）。而且測試 fixture 硬寫 `convrot_group=256`
     （> K=64；INT8 layout 是 64）。
  2. bf16 RNE 測試把 0.5/1.5/2.5/3.5 當 ties；這些在 bf16 是 exact（8-bit significand）→
     RNE 期望錯；真 tie 是 `1+2^-8`（→1.0）與 `1+2^-7+2^-8`（→1+2^-6）。
  3. `fold_target_inplace` 先驗 target 再 short-circuit，而 strength==0 測試（null target）
     期望「0 ms short-circuit」→ 失敗。
  4. Stage C reference（`upscaler_3d_kernels.cpp`）的 host reference 有多處 buffer 尺寸
     不符（ASan 一路抓到）：`ref_patch_embed` 每 row 寫 `C*4=96` floats 但 patch_dim=24；
     `ref_conv3d_l3_gemm` 以 `in_ch*27` 讀 in_ch 寬的 row；`ref_temporal_conv` 用 plane=`H*W`
     索引 token buffer；`ref_post_norm_conv_out` 把 `out_ch=96` 寫進 24-wide row 且 alias 覆寫；
     `ref_pixel_shuffle_2x` 用 `c*4+sub` 索引 C-channel buffer；placeholder weights 傳 nullptr
     被 deref；全 0 placeholder 讓輸出恆 0 → "non-zero output" 永遠不過。
- 修正：
  - `ref_hadamard_convrot_f32`：group 必須整除 K 且 ≤ K，否則 fallback 到 INT8 layout 用的
    ConvRot group（K%64==0 → 64；否則 K）；scale = 1/sqrt(group)。
  - 測試：bf16 RNE 改 exact + 真 ties；fixture `convrot_group = 64`，reference 用同一 group。
  - `fold_target_inplace`：`strength == 0` 先 short-circuit。
  - Stage C reference：依實際緩衝形狀修正 patch_dim（`C*4`）、conv3d（column=`in_ch`）、
    temporal conv（token 軸、每 row C）、post_norm（clamp 到 hidden、scratch row 防 alias）、
    pixel shuffle（input C_out*4 channels）、placeholder 改成 deterministic 非零（identity-ish）
    權重。**這些是 skeleton reference 的修正，不是真 Stage C 數值**（真權重/parity 是 Phase 20）。
  - ASan 驗證：`-fsanitize=address` 版測試 13/13、`rc=0`，無 heap overflow；正式 build binary
    13/13 PASS 且 20+ 次重跑穩定。Stage C output abs sum = 991711（non-zero）。

### 2.5 額外修的（不算在 4 個內，但 superbuild 必需）

- **`XPU_USE_XMX_KERNELS` macro 從未被定義**：8 個模組的 CMakeLists 只在 `XPU_USE_XMX_KERNELS AND
  XMX_KERNELS_DIR` 時加 include dir + 把 `xpu-xmx-kernels` 的 .cpp 編進來，但沒有
  `add_compile_definitions(XPU_USE_XMX_KERNELS=1)`；source 是 `#ifdef XPU_USE_XMX_KERNELS`
  → fast path 永遠是 dead code、而且這些 .cpp 沒有被任何 target 連結（local static library
  不 link 無所謂）。今次補上 `add_compile_definitions(XPU_USE_XMX_KERNELS=1)`。
- **`LongCtxConfig` 缺 `causal`**：macro 真的定義後 `xpu-longctx/src/sycl_kernels.cpp:314` 的
  `cfg.causal` 是 compile error（Phase 18 這條路徑被 `#ifdef` 編掉了）。補 `bool causal = true;`
  並讓 scalar kernel 也用同一個 causal 判斷（原本 scalar 一律 causal、無 config 開關）。
- **`xpu_cli_runner` timeout 的 detached thread**：`run_with_timeout()` 對一個持有 stack-local
  `local_err`/`local_result` 與 `*this` 參照的 worker `detach()`，caller 緊接著 `cleanup()` /
  destructor → 偶發 SIGSEGV（在 clean rebuild 後的 host test 跑出 exit 139，~1/3 次；dmesg 有
  `xpu_cli_runner_` CPU general protection fault，非 GPU）。修正：worker 拿 `shared_ptr<Pipeline>`
  + config 複本 + heap-owned result slot，caller 一定 `join()`（timeout 也只是短暫等目前 stage
  完成）；`run()` 拆成 `run_body()`。改後 20/20 次重跑 exit 0、無新 trap。

---

## 3. 逐 target / test 結果

### 3.1 Build（`logs/target_status.txt`）

**59 BUILT / 0 FAILED**。與 Phase 18 相同的 59 個 target；差異：
- `xpu_fusion`：`-fsycl` genex 改成 `Intel,IntelLLVM` → **真的 `-fsycl`**（flags.make 有
  `-fsycl` + `-DXPU_USE_XMX_KERNELS=1`；`libxpu_fusion.a` 內出現 `xpu_xmx::XmxKernels::*` 參照）。
- `xpu_lora_upscale`：同樣 `-fsycl`。
- 7 個 XMX-aware 模組（av-vd、longctx、qwen3vl-encoder、video-vae-encode、cross-attn、bf16-attn、
  audio-vae-encode）`-DXPU_USE_XMX_KERNELS=1`；`xpu_video_vae_encode` `-DXPU_VAE_USE_ONEDNN=1`（dnnl 找到）。
- `xpu_longctx`（補 `causal`）、`xpu_cli_runner`/`xpu_cli_runner_host`/`xpu_cli_runner_test`、
  `xpu_cross_attn_grounding_*`、`xpu_addguide_reinject_sycl_kernels_*`、`xpu_audio_vae_encode_test`、
  `xpu_lora_upscale_sycl_kernels_test`、`xpu_lora_upscale_sycl_kernels_host` 等依賴 source 改過。

（逐 target 名單見 `samples/p19_host_tests/logs/target_status.txt`；每個 target 一個
`logs/build_<target>.log`。）

### 3.2 Host tests（`logs/host_test_outputs_p19.txt`；CPU only）

| # | binary | 結果 | 說明 |
|---|---|---:|---|
| 1 | `xpu_addguide_reinject_sycl_kernels_test` | 14 / 0 | 今次修（12/14 → 14/14） |
| 2 | `xpu_audio_vae_encode_test` | 24 / 0 | 今次修（23/24 → 24/24） |
| 3 | `xpu_cli_runner_test` | 53 / 0 | Phase 16；今次修好 timeout flake（20/20 次穩定） |
| 4 | `xpu_conditioning_elementwise_sycl_kernels_test` | 19 / 0 | Phase 18 修好 |
| 5 | `xpu_conditioning_test` | 11 / 0 | Phase 16 |
| 6 | `xpu_controlnet_test` | 35 / 0 | Phase 16 |
| 7 | `xpu_cross_attn_grounding_test` | 18 / 0 | 今次修（10/12 → 18/18） |
| 8 | `xpu_elementwise_test` | 23 / 0 | Phase 16 |
| 9 | `xpu_lora_upscale_sycl_kernels_test` | 13 / 0 | 今次修（abort 134 → 13/13） |
| 10 | `xpu_pipeline_integration_test` | 41 / 0 | Phase 16 |
| 11 | `xpu_preprocess_test` | 40 / 0 | Phase 16 |
| 12 | `test_stage_runtime` | 45 / 0 | Phase 16 |
| 13 | `test_vmm_staging_allocator` | 94 / 0 | Phase 16 |
| 14 | `xpu_xmx_kernels_test` | 14 / 0 | Phase 16 |
| | **合計** | **444 / 0** | 14/14 exit 0 |

- Phase 16 的 9 個：356 / 0（53+11+35+23+41+40+45+94+14，無 regression）。
- CTest（`logs/ctest_p19.txt`）：**14/14 passed**（superbuild `CMakeLists.txt` 新增註冊全部 14 個
  host-stub test executable，含 `test_stage_runtime`）。
- 沒有跑 GPU kernel；所有 test binary `ldd` 無 `libsycl`，都是 host-stub（CPU）。

### 3.3 superbuild 選項檢查

| 選項 | 結果 |
|---|---|
| `XPU_USE_XMX_KERNELS=ON`（預設，`XMX_KERNELS_DIR` 自動 = snapshot sibling） | 8 個 XMX-aware target 全部 BUILT（59/59 含在內）；fusion 真的用到 `xpu_xmx::XmxKernels::*` |
| `XPU_VAE_USE_ONEDNN=ON`（dnnl 找到即 ON） | `xpu_video_vae_encode` BUILT（oneDNN 2026.1 API 路徑，phase 18 rewrite） |
| `-fsycl` 真的套到 fusion / lora-upscale | flags.make 有 `-fsycl`；`xpu_fusion`、`xpu_lora_upscale` BUILT |
| cmake_shim | `xpu-superbuild/cmake_shim/{FindSYCL.cmake,dnnl/dnnl-config.cmake}` 在 snapshot 內；`cmake --preset b70` 自動偵測（`XPU_USE_CMAKE_SHIM` 預設 ON）；`scripts/phase19_setup_shim.sh` 可重生成 dnnl package 複本 |
| CMakePresets `jobs` | `${logicalProcessors}` 在 CMake 3.28 buildPresets 不合法 → 改成 `6` |

---

## 4. 限制 / 未覆蓋 / 注意事項

- **沒有跑任何 GPU kernel**：以上全是 CPU compile + host-stub tests；真正的 SYCL device 路徑、
  XMX joint_matrix、oneDNN primitives 都沒有執行過（只有 compile/link）。
- **Stage C / fusion / xmx 的數值是 skeleton reference**：修正只是讓 host reference 不越界、
  期望正確；**不是**真實 weights 的 parity。真 Stage C weights / gold 對比是 Phase 20。
- **XMX macro 的補上讓 fast path 真的被編譯**：可能還有沒被之前 `#ifdef` 編到的 code path
  的 compile 問題（本次 59/59 過了）；執行正確性未驗。
- **`xpu-longctx` 的 causal 語義**：我補的 `causal=true` 預設與原本 scalar kernel 的硬編碼
  causal 行為一致；XMX fast path 呼叫 `attention_bf16(..., causal, ...)`。若設計上是
  non-causal（grounding / 某些 ref-attn），要由呼叫端設 `cfg.causal=false`。
- **CTest 註冊**：14 個 host-stub test executable 全部 registered（14/14 pass）。
- **cmake_shim 的 dnnl package 複本**：`dnnl-real-config.cmake`/`dnnl-targets*.cmake` 是從
  `/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl` 複製；snapshot 內的 `cmake_shim/dnnl` 只有
  alias 檔，需要 `scripts/phase19_setup_shim.sh` 先複製（configure 腳本會做）。
- **安全檢查（B70 跑後）**：`uptime` 1 day 1h（沒 reboot）；`xpu-smi stats -d 0` GPU
  Utilization 0%（idle）；`sudo -n docker ps` owner 容器全 healthy（open-webui healthy 等）；
  `ps -eo stat | grep -c ^Z` = 0；`dmesg` 沒有新的 xe reset / Oops（engine reset 19 條是歷史）。
  dmesg 多了 CPU 端的 segfault/trap：`xpu_lora_upscale…`（修 lora reference 前的舊 binary）
  與 `xpu_cli_runner_` general protection fault（修 timeout 前的舊 binary，~1/3 次偶發）；
  修完後重跑 20/20 次 cli_runner、lora 測試多次均無新 trap。全部是 **CPU**（非 GPU/xe）。
- 沒有改 bot-2、沒有改 owner venv/`~/h3-intel`/系統套件；沒有 commit。

---

## 5. 下一步（Phase 20 建議）

1. **GPU 小 shape parity / smoke**（單 process、單 handle、≤98,304 work-items、VRAM <24 GB、
   pinned staging、跑前後 xpu-smi/dmesg/zombie 檢查；有 reset/Oops/zombie 立即停手）：優先
   av-vd（audio decode/encode + video VAE decode）、video-vae-encode、qwen3vl-encoder、
   audio-vae-encode、lora-upscale Stage C、bf16-attn / sparse-attn / cross-attn-grounding /
   addguide-reinject、lora-upscale-sycl-kernels / conditioning-elementwise-sycl-kernels。
2. **真實 weights/gold**：Stage C 真權重、video/audio VAE 真權重、DiT int8 ConvRot gold
   （Phase 6 gold ref 的形狀）；`upscaler_3d_kernels.cpp` 目前是 skeleton reference，真
   im2col/conv3d/ATTN 要照 xuan 對齊。
3. **XMX fast path 執行驗證**：`XPU_USE_XMX_KERNELS=ON` 後 fusion / longctx / av-vd / qwen3vl /
   video-vae-encode / cross-attn / bf16-attn / audio-vae-encode 的 `use_xmx=true` 路徑要跑
   parity；`causal` 開關和 XMX `attention_bf16` 的 mask 行為要看設計。
4. **Host-only regression gate**：Phase 16 的 9 + conditioning_elementwise 19 + 今次修好的 4 個
   = 14 binary、444/0，可當 gate；`cmake --preset b70` + `build_all_targets_p19.sh` 可當
   59/59 build gate。
