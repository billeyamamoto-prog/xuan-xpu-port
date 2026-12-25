# XPU 第十八階段：修完剩餘 10 個 SYCL compile/link blocker（B70，CPU / compile only；item 85）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE17.md`（B70 `icpx -fsycl` 建置：59 targets → 49 BUILT / 10 FAILED）。

本階段：**只做 compile + link**，沒有跑任何 GPU kernel、沒有 `xpu-smi` GPU job、沒有
poweroff/reboot、沒有停/重啟 owner 容器；`sudo -n docker ps` 全 healthy、GPU 全程 idle。
測試方面只跑了 build tree 裡的 **host-stub 測試執行檔**（`ldd` 無 `libsycl`，CPU 上執行）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **快照** | 從 `xpu/phase17/snapshot/` 複製到 B70 `/tmp/xuan-xpu-p18`（clean 重跑用 `/tmp/xuan-xpu-p18-clean`；不改 bot-2）。所有修正只動這份 snapshot。 |
| **設定** | 與 Phase 17 相同：B70 `source /opt/intel/oneapi/setvars.sh`；`cmake -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_STANDARD=20` + `cmake_shim`（`FindSYCL.cmake` → `SYCL::sycl`；`dnnl-config.cmake` → `dnnl::dnnl`）+ `-DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_USE_XMX_KERNELS=OFF -DXPU_VAE_USE_ONEDNN=OFF`。 |
| **建置** | 59 個 target 逐個 `make`：**59 BUILT / 0 FAILED**（Phase 17 的 49 BUILT / 10 FAILED → 全數修完）。從 clean snapshot 重新 configure + 建置一次得到同樣結果。 |
| **修了什麼** | 7 個模組、19 個檔案的 source-level 型別/簽名對齊（見 §2；`xpu/phase18/patches/`）：f32 與 bf16 的 weight/activation 型別對齊（av-vd、qwen3vl）、`handler&` 不當 kernel 參數 → 改在 command-group handler 建 `local_accessor` 傳值（bf16-attn、sparse-attn、longctx）、缺漏常數/參數（longctx `kMaxWorkgroups`/`kThreadsPerWG`、sparse-attn `v_scale`）、`bit_cast` 大小不符、`q.fill` 與 3-D `parallel_for` 的可攜寫法（sparse-attn）、`sycl::event` 不轉 bool / `static_cast` char* / 缺 member 宣告 / 缺 `for_each_1d` 3-arg 重載（video-vae-encode）、oneDNN 2026.1 API（`convolution_forward::primitive_desc`、`sycl_interop::make_engine/make_stream`，video-vae-encode 的 optional ONEDNN 路徑）、conditioning-elementwise 測試的 bf16/f32 比較與 RNE 期望修正。 |
| **額外發現的結構 problem** | `xpu-av-vd`、`xpu-longctx`、`xpu-video-vae-encode` 的 CMakeLists genex `$<$<CXX_COMPILER_ID:Intel>:-fsycl>` **永遠不比對 icpx**（icpx 的 CMake compiler id 是 `IntelLLVM`），所以 Phase 17 這 3 個 target 其實是用 host stub（`common/sycl/sycl.hpp`）編的、沒有真 `-fsycl`。本階段把 genex 改成 `Intel,IntelLLVM`，這 3 個 target 現在**真的以 `-fsycl` 編**（flags.make 有 `-fsycl`），也 BUILT。`xpu-fusion`、`xpu-lora-upscale` 也有同一個 genex，但不在本次 10 個 blocker 內、改成 `-fsycl` 會暴露 fusion 的 `__sycl_inline__` 等新 blocker → 先維持原樣。 |
| **沒碰 GPU** | 沒有 GPU kernel、沒有 xpu-smi job、沒有新的 xe reset / Oops（本階段 dmesg 只多 3 條 host-stub `xpu_cli_runner_test` timeout 子行程的 CPU trap；見 §3.3）、owner 容器 healthy、B70 開機、無 zombie。 |
| **host tests** | Phase 16 的 9 個 host test binary：**356 checks / 0 failed**（53+11+35+23+41+40+45+94+14），無 regression。新修好的 `xpu_conditioning_elementwise_sycl_kernels_test`：**19/19 PASS**。另外 3 個 `*_test` + 1 個 lora test 有 **pre-existing** 的 runtime/期望失敗（見 §3.2；不在 10 個 compile blocker 內）。 |
| **交付** | `xpu/phase18/patches/`（7 個 patch + README）+ `xpu/phase18/snapshot/`（= phase17 snapshot + 這 7 patch，byte-exact 驗證）+ `samples/p18_sycl_build/`（REPORT.md、`logs/` 59 個 build log + target_status + host_test_outputs、configure_b70.sh、build_all_targets.sh）+ 本檔。**沒有 commit**。 |

一句話：Phase 17 剩下的 10 個 SYCL compile/link FAILED 全部修好（59/59 BUILT），同時
修掉 3 個模組的 CMake `-fsycl` genex 沒對上 icpx 的潛在問題（讓它們真的以 SYCL 編譯）、
把 video-vae-encode 的 oneDNN 2026.1 API 對齊；仍沒有跑任何 GPU kernel，GPU 仍 idle。

---

## 1. 做了什麼 / 怎麼建的

### 1.1 Snapshot

```bash
# 在 cubi 上，從 phase17 snapshot 複製到 B70 /tmp/xuan-xpu-p18（不改 bot-2）
cd xpu/phase17/snapshot && tar cf - . | ssh b70 'mkdir -p /tmp/xuan-xpu-p18 && cd /tmp/xuan-xpu-p18 && tar xf -'
# 修正完成後，canonical p18 snapshot（= phase17 snapshot + 7 patches）再同步
# 到 B70 /tmp/xuan-xpu-p18-clean 做一次 clean configure+build（本次數字即來自那次）
```

### 1.2 Configure / Build（與 Phase 17 等價）

`samples/p18_sycl_build/configure_b70.sh`（= phase17 腳本，只換路徑到 `/tmp/xuan-xpu-p18-clean`）：

```bash
source /opt/intel/oneapi/setvars.sh
bash samples/p18_sycl_build/configure_b70.sh
bash samples/p18_sycl_build/build_all_targets.sh   # 逐 target make -j6；logs → logs/target_status.txt
```

`build_all_targets.sh` 逐個 target `make -j6`，記錄 `BUILT`/`FAILED` 到 `logs/target_status.txt`，
每 target 一個 `logs/build_<target>.log`。實測 **59 BUILT / 0 FAILED**。

### 1.3 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase18/patches/p18_*.patch`（7 檔）+ `README.md` | 相對 `xpu/phase17/snapshot/` 的 unified diff；`git apply --check` 全部 OK，套後與 `xpu/phase18/snapshot/` byte-exact |
| `xpu/phase18/snapshot/` | phase17 snapshot + 這 7 patch 的結果（3.9 MB，75 項） |
| `samples/p18_sycl_build/REPORT.md` | 建置結果摘要 + host tests + 設定 |
| `samples/p18_sycl_build/logs/target_status.txt` / `target_status.md` | 逐 target BUILT/FAILED（59 BUILT / 0 FAILED） |
| `samples/p18_sycl_build/logs/build_<target>.log` | 每個 target 的 build log |
| `samples/p18_sycl_build/logs/host_test_outputs_p18.txt` | 14 個 host test binary 的完整輸出（含 4 個 pre-existing failure 的細節） |
| `samples/p18_sycl_build/configure_b70.sh`、`build_all_targets.sh` | 重現用腳本 |
| `XPU_PORT_PHASE18.md` | 本報告 |
| B70 `/tmp/xuan-xpu-p18-clean` | **保留**供核對（可刪）；含 build/b70、build/xmx（XMX=ON 檢查）、build/onednn（oneDNN=ON 檢查）、logs、cmake_shim。舊 scratch `/tmp/xuan-xpu-p18` 已刪除。 |

---

## 2. 修正清單（詳細見 `xpu/phase18/patches/README.md`）

| # | 模組 / target | 原 blocker（Phase 17） | 修法 |
|---|---|---|---|
| 1 | `xpu_av_vd` | `av_vd_xpu.cpp:1121` 把 `const float*`（`bw.norm1_w.weight`，FP32 weight view）傳給 `launch_rmsnorm_qk_rope(..., const __hip_bfloat16* norm_w, ...)` | `launch_rmsnorm_qk_rope` / `launch_rmsnorm_head` 加 **FP32 `norm_w` overload**（保留 bf16 overload）；xuan 的 ViT3D RMSNorm weight 本來就是 FP32。另：driver 的 `launch_ffn_swiglu` 呼叫傳了第 3 個矩陣 `bw.out_w`（ViT3D FFN 沒有第 3 個矩陣，xuan 是 `ff_w1`(stacked gate+up) → `ff_w2` → residual）→ 加 **2-matrix FFN overload** 並讓 driver 用該形式（舊 3-matrix overload 保留）。 |
| 2 | `xpu_qwen3vl_encoder_host` / `_sycl` | `RuntimeBuffers.hidden_f32` 是 `__hip_bfloat16*`，但 kernel 全部收 `float*`（`embed_lookup`, `rmsnorm_f32_convrot_quant_i8`, `residual_add_bf16_to_f32`, `f32_to_bf16`） | `hidden_f32` 改 **`float*`**（comment 與 `plan_device_bytes` 本來就寫 fp32 residual stream / 4 bytes）。另：o_proj fallback 把 bf16 `attn_out` 當 `const int8_t*` 傳給 `launch_gemm_i8_bf16` → 新增 `launch_convrot_quant_i8_bf16`（bf16 activation → ConvRot → rowwise int8 quant）並在 fallback 先量化（XMX `gemm_convrot_int8_bf16_out` 路徑不變）。 |
| 3 | `xpu_bf16_attn_host` / `_sycl` | `xpu_bf16_attn.cpp:274` 把 `float*` static_cast 成 `__hip_bfloat16*`；`333` `handler&` 當 kernel 參數（SYCL 不允許） | `bf16_flash_reference_f32` 本來就寫 f32 → 改 `float* orow`；`bf16_flash_kernel` 改收 **`local_accessor` by value**（兩個 SMEM accessor），`launch_attn_bf16_flash_xpu` 的 `q.submit([&](handler& cgh){...})` 內建 accessor 後傳值。 |
| 4 | `xpu_sparse_attn_host` / `_sycl` | `bit_cast<uint16_t>(float)` 大小不符；`v_scale` 未宣告（340）；`q.fill(v_scale, 1.0f, H*D)`（stub 簽名）；`q.parallel_for(nd_range<3>)`；`handler&` kernel 參數（438） | `bit_cast<uint16_t>(float)` 改直接讀 stored float 值；`attn_sparse_fused_kernel` 加 `v_scale` 參數；`q.fill` 改 1-D `parallel_for` overwrite kernel（可攜）；3-D `nd_range` 改 `q.submit(cgh.parallel_for(...))`（oneAPI `queue::parallel_for` 只吃 `nd_range<1>`；`handler::parallel_for` 吃任意 Dims）；kernel 改收 3 個 `local_accessor` by value（launcher 建）。 |
| 5 | `xpu_longctx` | `kMaxWorkgroups`/`kThreadsPerWG` 未定義（322-324）；`return fail(err, ...), {};` bool→`sycl::event`（77/79）；`kernels::` 命名空間錯（84/91/107/111） | 在 `xpu_longctx` namespace 補 `kThreadsPerWG=256`、`kMaxWorkgroups=384`（= 384×256 = 98,304 work-item cap）；`fail(...); return {};`；`kernels::` 拿掉（函式直接在 `namespace xpu_longctx`）；`qchunked_flash_attn_kernel` 改收 2 個 `local_accessor` by value（no `handler&`）；**CMakeLists genex** `Intel` → `Intel,IntelLLVM`。 |
| 6 | `xpu_video_vae_encode` | `static_cast<const char*>(const float*)`（296）、`sycl::event` 不轉 bool（300/307）、`encode_tile_moments_device` 未宣告（358）、`for_each_1d` 3-arg（382/390）、`Conv3dSpec` unqualified（466）、`EncoderSchema.level_max_blk` 缺（544）、`Impl::is_staged` 缺（723/906）、`impl_->encode_fcn3d_direct_f32` 缺（925） | `reinterpret_cast` char*、`have_upload` bool flag、`Impl` 加 `is_staged()` 與 `encode_tile_moments_device(...)` 宣告、`xpu_vae::sycl_kernels::Conv3dSpec`、`EncoderSchema.level_max_blk`（移除重複 `Impl::level_max_blk`）、`sycl_kernels.hpp` 加 3-arg `for_each_1d(q,total,body)` 重載、`encode_video_f32` single-frame 呼叫 wrapper `encode_fcn3d_direct_f32`、`q.memcpy(..., std::vector<sycl::event>)` → 單一 event dep（oneAPI 簽名）、**CMakeLists genex** `Intel,IntelLLVM`。optional `-DXPU_VAE_USE_ONEDNN=ON`：`onednn_conv3d.cpp` 改 **oneDNN 2026.1 API**（`convolution_forward::primitive_desc`、`sycl_interop::make_engine(device, context)`、`make_stream(engine, queue)`；舊 `convolution_forward::desc` / `padding_kind` 已不存在）。 |
| 7 | `xpu_conditioning_elementwise_sycl_kernels_test` | 183/212/223/255/307 `out_ref`/`C_ref` 是 bf16 vector 卻賦 f32；190/218/227/266/320 把 bf16 vector `reinterpret_cast<const float*>` 比 `rel_l2`/`max_abs_diff` | 測試參考 buffer 改 `std::vector<float>`；新增 `bf16_to_f32_vec` / `rel_l2_bf16_ref` / `max_abs_diff_bf16_ref` / `max_abs_diff_bf16_bf16` 把 bf16 輸出轉 f32 再比；參考值改用 kernel 實際看到的 **bf16-rounded** 輸入；RNE 測試的 0.5/1.5/2.5/3.5「ties-to-even」期望本來就錯（這些值在 bf16 是精確可表示）→ 改成 exact 檢查 + 真正的 ties-to-even（1+2^-8 → 1.0；1+2^-7+2^-8 → 1+2^-6）。結果 **19/19 PASS**。 |

### 2.1 有沒有動到 fallback/API？

- 既有 API/overload 全部保留（av-vd 的 bf16 `norm_w` 與 3-matrix FFN overload 仍在）；新增 overload 是對齊型別用的。
- XMX fast path 與 scalar fallback 都在（`XPU_USE_XMX_KERNELS=ON` 的 7 個 SYCL target 也 BUILT，見 §3.1）。
- qwen3vl o_proj fallback 修改是**行為修正**：原本 bf16 當 int8 activation 傳是 wrong type，現在先 convrot-quantize。

### 2.2 逐模組結果表（`logs/target_status.txt`）

**BUILT（59）**：`convert_weights`、`muxer`、`sample_schedule`、`tokenize`、
`test_stage_runtime`、`test_vmm_staging_allocator`、`xpu_addguide_multiref_host`、
`xpu_addguide_multiref_python`、`xpu_addguide_multiref_sycl`、
`xpu_addguide_reinject_sycl_kernels_host`、`xpu_addguide_reinject_sycl_kernels_sycl`、
`xpu_addguide_reinject_sycl_kernels_test`、`xpu_audio_vae_encode_host`、
`xpu_audio_vae_encode_sycl`、`xpu_audio_vae_encode_test`、`xpu_av_vd`、`xpu_bf16_attn_host`、
`xpu_bf16_attn_sycl`、`xpu_cli_runner`、`xpu_cli_runner_host`、`xpu_cli_runner_test`、
`xpu_comfyui_gold_probe_python`、`xpu_conditioning_elementwise_sycl_kernels_host`、
`xpu_conditioning_elementwise_sycl_kernels_sycl`、`xpu_conditioning_elementwise_sycl_kernels_test`、
`xpu_conditioning_host`、`xpu_conditioning_sycl`、`xpu_conditioning_test`、`xpu_controlnet_host`、
`xpu_controlnet_sycl`、`xpu_controlnet_test`、`xpu_cross_attn_grounding_host`、
`xpu_cross_attn_grounding_sycl`、`xpu_cross_attn_grounding_test`、`xpu_elementwise_host`、
`xpu_elementwise_test`、`xpu_fusion`、`xpu_longctx`、`xpu_lora_upscale`、
`xpu_lora_upscale_sycl_kernels_host`、`xpu_lora_upscale_sycl_kernels_sycl`、
`xpu_lora_upscale_sycl_kernels_test`、`xpu_missing_modules_host`、`xpu_pipeline`、
`xpu_pipeline_integration_host`、`xpu_pipeline_integration_test`、`xpu_preprocess_host`、
`xpu_preprocess_test`、`xpu_qwen3vl_encoder_host`、`xpu_qwen3vl_encoder_sycl`、
`xpu_sparse_attn_host`、`xpu_sparse_attn_sycl`、`xpu_te_vae_stage_runtime_host`、
`xpu_validation_harness_python`、`xpu_video_vae_encode`、`xpu_vmm_staging_allocator_host`,
`xpu_xmx_kernels_host`、`xpu_xmx_kernels_sycl`、`xpu_xmx_kernels_test`。

**FAILED（0）** — Phase 17 的 10 個 FAILED target 全部修好。

---

## 3. 限制 / 未覆蓋 / 注意事項

### 3.1 建置選項的額外檢查（compile only；沒有跑 GPU）
- `-DXPU_USE_XMX_KERNELS=ON`（`XMX_KERNELS_DIR` 空）：7 個 SYCL target（av_vd、bf16_attn_sycl、
  sparse_attn_sycl、longctx、qwen3vl_encoder_sycl、video_vae_encode、xmx_kernels_sycl）**7/7 BUILT**，
  沒有新 blocker。
- `-DXPU_VAE_USE_ONEDNN=ON`：`xpu_video_vae_encode` 在 oneDNN 2026.1 API rewrite + genex 修好後 **BUILT**。
- `xpu_av_vd`、`xpu_longctx`、`xpu_video_vae_encode` 的 `-fsycl` genex 修好後 flags.make **有 `-fsycl`**，BUILT。
- 仍有 pre-existing 的 warning（不是 blocker、也不是本階段引入）：`longctx` 20、`bf16_attn_sycl` 10、
  `sparse_attn_sycl` 10、`xpu_bf16_attn_host` 6、`qwen3vl_encoder_host` 6、`addguide_multiref_host` 17、
  `cli_runner` 24、`lora_upscale_sycl_kernels_host` 8、`addguide_reinject_sycl_kernels_host` 7、
  `audio_vae_encode_host` 6、`xmx_kernels_host` 5、`controlnet_host` 4、`conditioning_elementwise_sycl_kernels_host` 1
  → 共 129 條（多屬 prototype 的 `const __global const`、deprecated `it.barrier()`、unused parameter）。

### 3.2 host test binaries（CPU only；由 build tree 的 host-stub 執行檔直接跑）
- Phase 16 的 **9/9** host test binary 仍 **356 checks / 0 failed**（無 regression）：
  cli 53、conditioning 11、controlnet 35、elementwise 23、pipeline_integration 41、preprocess 40、
  stage_runtime 45、vmm 94、xmx 14。
- `xpu_conditioning_elementwise_sycl_kernels_test`（Phase 17 的 compile blocker 修好後）：**19/19 PASS**。
- **pre-existing（Phase 17 從未 run 過、現在 compile 過後才浮出）的 runtime/測試期望失敗**：
  - `xpu_cross_attn_grounding_test`：10/12（`stage device buffer` / `stage for KV cache` —
    `plan_device_bytes(S, S_ref)` 與 stage() 用 `cfg_.max_seq_len/max_ref_len` 的語義不一致 + 對齊 padding）。
  - `xpu_addguide_reinject_sycl_kernels_test`：12/14（`5 frames → latent_t=1`、`reinject mask==0 → anchor`）。
  - `xpu_audio_vae_encode_test`：23/24（`buf_wave_pad bytes`：slice `bytes` 是 256-aligned；
    測試拿未對齊的 `bs*1*(T+6)*4` 比）。
  - `xpu_lora_upscale_sycl_kernels_test`：abort (exit 134)（`ref_hadamard_convrot_f32` 在 group=256 > K=64
    時讀寫越界；且同上的 bf16 RNE 期待錯誤）。
  這些都不在 10 個 compile blocker 內，列為 Phase 19 的候選修復（每個都是小修）。
- 沒有跑任何 GPU kernel；`sycl::queue` 的真實 device 路徑沒被執行過（只有 compile/link）。

### 3.3 安全檢查（B70，跑後）
- `sudo -n docker ps`：owner 容器全 healthy（`open-webui`、`artex-*`、`juice-shop`），沒有停/重啟。
- `uptime`：開機 1 天（沒 poweroff/reboot）；`xpu-smi stats -d 0`：GPU Utilization 0%、idle。
- `dmesg`：本階段期間（uptime > 80000s）**沒有新的 xe reset / Oops**（`grep -ci "engine reset"` 的
  20 條都是歷史紀錄，時間戳在 ~58900–63290s，早於本階段）。
- 本階段期間 dmesg 多了 3 條 `traps: xpu_cli_runner_ ... general protection fault`（uptime ≈ 86340s）：
  來自 **host-stub 的 `xpu_cli_runner_test` timeout 子行程**（測試 53/53 PASS；純 CPU，非 GPU，
  與 SYCL device 無關）。
- 沒有 zombie（`ps -eo stat | grep -c ^Z` = 0）、SSH 正常。

### 3.4 其他注意事項
- `xpu-fusion`、`xpu-lora-upscale` 的 CMakeLists 也有同一個 `$<CXX_COMPILER_ID:Intel>` genex
  （icpx 不 match），Phase 17 以來同樣是以 host stub 編譯。改成 `Intel,IntelLLVM` 會讓 fusion
  暴露新 blocker（`__sycl_inline__` 未定義）；本次不動，列為 Phase 19。
- `onednn_conv3d.cpp` 的 rewrite 只是 compile-level 對齊（沒執行、沒做 numerical parity）。
- `xpu_video_vae_encode` 的 `stage()` 用 pinned staging `std::memcpy` 後 `q.memcpy`；
  compile 通過但沒有實際跑過。
- 全部修改都在 B70 `/tmp/xuan-xpu-p18` / `/tmp/xuan-xpu-p18-clean` 與 cubi 的
  `xpu/phase18/snapshot/`；bot-2 沒動、沒有 commit。

---

## 4. 下一步（Phase 19 建議）

1. **GPU parity / 小 shape smoke**（單 process、單 handle、≤98,304 work-items、VRAM <24 GB、
   pinned staging、跑前後 `xpu-smi`/`dmesg`/zombie 檢查；有 reset/Oops/zombie 立即停手）：
   優先序：av-vd（audio decode/encode + video VAE decode）、video-vae-encode、qwen3vl-encoder、
   audio-vae-encode、lora-upscale（Stage C）、bf16-attn / sparse-attn / cross-attn-grounding /
   addguide-reinject、lora-upscale-sycl-kernels / conditioning-elementwise-sycl-kernels。
2. **修 §3.2 的 4 個 pre-existing test 失敗**（cross-attn `plan_device_bytes`/stage 語義、
   reinject 的 latent_t/mask 期望、audio-vae 的 aligned-bytes 期望、lora `ref_hadamard_convrot_f32`
   的 group>K 越界與 RNE 期待）。
3. **把 `-fsycl` genex 修到 fusion / lora-upscale**（`Intel,IntelLLVM`），順手清 `__sycl_inline__`
   等新 blocker，讓全部真 SYCL（或統一改由 superbuild 的 `XPU_COMMON_SYCL_FLAGS` 驅動）。
4. **把 cmake_shim 納入 superbuild**（讓 `cmake --preset b70` 直接可 configure），
   並決定 `xpu_conditioning_elementwise_sycl_kernels_test` 是否改為真的 device test。
5. **Host-only regression gate**：Phase 16 的 9 test binary + p18 的 19/19 + 全量 59 target b70 build
   可繼續當 gate。
6. **回饋外鄉人**（bot-2 沒動；如要回饋需重新同步再 diff）。

---

## 5. 重現（B70）

```bash
# 0) 安全檢查（只讀）
ssh b70 'sudo -n docker ps --format "{{.Names}} {{.Status}}"; uptime'
ssh b70 'sudo -n xpu-smi stats -d 0 | head -20; sudo -n dmesg | tail -5'

# 1) 快照（cubi → B70）
cd xpu/phase17/snapshot && tar cf - . | ssh b70 'rm -rf /tmp/xuan-xpu-p18 && mkdir -p /tmp/xuan-xpu-p18 && cd /tmp/xuan-xpu-p18 && tar xf -'
# 2) 套 phase18 patches（在 snapshot root）
cd /tmp/xuan-xpu-p18 && for p in .../xpu/phase18/patches/p18_*.patch; do patch -p1 < "$p"; done
# （或直接同步 xpu/phase18/snapshot → /tmp/xuan-xpu-p18-clean）
# 3) configure + build
bash .../samples/p18_sycl_build/configure_b70.sh   # = phase17 configure，路徑改 /tmp/xuan-xpu-p18-clean
bash .../samples/p18_sycl_build/build_all_targets.sh
cat /tmp/xuan-xpu-p18-clean/logs/target_status.txt   # 59 BUILT / 0 FAILED
```

---

## 6. 參考

- `samples/p18_sycl_build/REPORT.md`、`logs/`（target_status、每 target build log、host_test_outputs_p18.txt）。
- `xpu/phase18/patches/README.md`（逐 patch 對照）、`xpu/phase18/snapshot/`（修正後 snapshot）。
- `XPU_PORT_PHASE17.md`（49 BUILT / 10 FAILED、cmake_shim）、`XPU_PORT_PHASE16.md`（host 建置、
  9/9 host tests、356 checks）。
- xuan host 參考：`src/codecs/video_vae/video_vae.hpp`（`run_vit3d_block_gpu` / `launch_rmsnorm_bf16`）、
  `src/codecs/video_vae/video_vae.hip`（`k_qk_unit_rmsnorm_3d_rope_bf16`）、
  `src/models/h3/h3_modules.cpp`（refiner 的 rmsnorm/QK norm 用法）。
- oneAPI：`/opt/intel/oneapi/compiler/2026.2`（IntelSYCL）、`/opt/intel/oneapi/dnnl/2026.1`
  （`DNNL::dnnl`、oneDNN 2026.1 C++ API：`convolution_forward::primitive_desc`、
  `dnnl::sycl_interop::make_engine/make_stream`）。
- 外鄉人：bot-2 `xpu-superbuild`、`xpu-*`（本階段沒動 bot-2）。
