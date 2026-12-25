# XPU 第四十三階段：P3 real adapters host compile 修復與真 IDiT adapter 接入（CPU-only，item 128）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· **本階段 CPU-only：沒有執行任何 GPU kernel、沒有開 SYCL device queue、沒有送 kernel 上 GPU、沒有載入真 weights（沒有碰 TE/TE2 XMX 實驗）。**
前置：`XPU_PORT_PHASE42.md`（Stage A contract + 分階段 staging plan，P3 real adapters 62 errors 留待本階段）。

**本階段一句話**：以 Phase 42 結果（p40 snapshot + `p42_pipeline_stages.patch`）為底在 B70 開 `/tmp/xuan-xpu-p43` → **修掉 P3 real adapters host compile 的 62 errors（0 errors 收尾）；修好 superbuild 與 `XPU_PIPELINE_USE_REAL_MODULES=ON` 的結構衝突 → real-modules host build configure/build rc 0 並 link 到真實 `xpu_qwen3vl_encoder_host` / `xpu_video_vae_encode` / `xpu_av_vd` 目標；把 IDiT 從 placeholder 換成真正的 backend adapter（`RealDiTAdapter` + `IDiTBackend` seam + `CpuReferenceDiTBackend` host 可測後端 + `P6DiTBackend` 對接既有 p6/p13b DiT extern C API 的裝置後端宣告）；把 CFG 接進 DiT（`forward_step_cfg`）；把 stage boundary device buffer 的 malloc/free 以 `StageBufferAllocator` 抽象接進 `StagePlanManager`；HostMux 加 PCM 欄位（pipeline Stage D 的 PCM 填充留 TODO）；新增 `xpu_p43_dit_adapter_test`（102 assertions）與 `xpu_p43_real_adapters_test`（25 assertions，只在 real-modules build 出現）。host build 22/22 PASS、real-modules build 23/23 PASS、TE `tests/run_tests.sh` 4/4 PASS。沒有跑 GPU。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **工作樹 / snapshot** | B70 `/tmp/xuan-xpu-p43`（同時入 repo：`xpu/phase43/work/` 14 檔 + `xpu/phase43/patches/`）。base = Phase 42 結果（`/tmp/xuan-xpu-p40/snap` + `xpu/phase42/patches/p42_pipeline_stages.patch`，md5 與 phase 42 work 一致）。本階段**沒有動** phase 27–42 的舊檔案、沒有觸碰 validated 模組內部（TE/video VAE/audio VAE 的 header/source 未改）。 |
| **P3 real adapters（62 errors）** | **62 → 0 errors**（`g++ -std=c++20 -fsyntax-only -DXPU_PIPELINE_USE_REAL_MODULES` 對 `host_modules.cpp`；before/after logs 見 samples）。根因與修法見 §1。修正後 `host_modules.cpp`、`pipeline_integration_main.cpp`、兩個 integration test、`test_p43_*.cpp` 全 0 errors。 |
| **real-modules host build** | `cmake -S . -B build_real43 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF -DXPU_PIPELINE_USE_REAL_MODULES=ON` → **configure rc 0**；`make -k -j6` → **build rc 0**（0 errors）；`ctest` → **23/23 passed**（22 + `xpu_p43_real_adapters_test`）。real-modules host lib 真的 link 到 `xpu_qwen3vl_encoder_host`、`xpu_video_vae_encode`、`xpu_av_vd` 三個 module 目標（不是假 linker symbol）。**零 GPU、零 device queue、零真 weights。** |
| **host build（基準）** | 同參數、`XPU_PIPELINE_USE_REAL_MODULES` 預設 OFF → **configure rc 0 / build rc 0 / ctest 22/22 passed**（原 21/21 + 新 `xpu_p43_dit_adapter_test`）。原 20 個 + `xpu_pipeline_stages_test` 全部仍 PASS（沒被本階段改壞）。 |
| **TE host tests** | `tests/run_tests.sh` 4/4 → `ALL HOST TESTS PASS`（未碰 xmx 預設 fail-closed）。 |
| **真 IDiT adapter（P0）** | 新增 `xpu-pipeline/include/dit_adapter.hpp` + `src/dit_adapter.cpp`：`IDiTBackend`（backend seam：probe/plan_device_bytes/stage/forward/hidden_size/is_staged/release）、`DiTForwardArgs`（latent、text condition、cond video/audio、segments、timesteps、**cfg_scale / neg_text_embed / neg_text_len / lock_audio / reuse_kv**、latent geometry）、`RealDiTAdapter : xpu_pipeline::IDiT`（把 `IDiT::forward_step` 映到 backend；`forward_step_cfg` 做 CFG）、`CpuReferenceDiTBackend`（host 可測的確定性 CPU backend）、`P6DiTBackend`（裝置後端**宣告**：對接既有 validated DiT — `xpu/phase6/p6_dit.cpp` extern C API `p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close` 與 `xpu/phase13/p13b_dit.cpp` `p13b_forward_fp`；host build 回 `needs B70/SYCL`）。**沒有由零重寫 DiT**；既有 p6/p13b/p5 DiT code 原封不動。 |
| **CFG 接進 DiT** | `module_interfaces.hpp` 的 `IDiT` 上加 additive `forward_step_cfg(...)`（**非 pure**，預設實作 = 呼叫 `forward_step`，舊實作 `HostDiT`、`DiTPlaceholder` 不改一行也編得過；`RealDiTAdapter` override 真正做兩次 branch 並 blend：`v = v_pos + cfg_scale * (v_pos - v_neg)`）；另加 additive `configure_latent_geometry(...)`（預設 no-op）讓 pipeline 把 Stage A 的 latent geometry / velocity numel 交給 adapter/backend。`xpu_pipeline.cpp` 的 B1 loop 在 `sa.cfg_active && cfg != 1.0f && !sa.neg_text_embed.empty()` 時改呼叫 `forward_step_cfg`，否則維持 `forward_step`（cfg==1 => identity，單 branch）。 |
| **stage boundary device buffer malloc/free** | 新增 `StageBufferAllocator` seam（`HostStubStageBufferAllocator` 用 host malloc/free；`SyclStageBufferAllocator` 用 `sycl::malloc_device`/`sycl::free`，未 bind queue 時 fail-closed）。`StagePlanManager::set_allocator()`：`load_stage()` 先 alloc（stage.resident_bytes；alloc 失敗 fail-closed、stage 留在 Unloaded），`finish_stage()` 在 stage 邊界 free；`buffer_for(kind)` / `buffer_bytes_for(kind)` 查詢；`install()` 時清舊 buffer。**沒有 allocator 時仍是 phase 42 行為（只記 transition）**，因此既有 `xpu_pipeline_stages_test` 不受影響。 |
| **HostMux latent→PCM** | `AudioLatent` 加 additive `pcm` / `pcm_channels` / `pcm_samples` 欄位；`HostMux::mux` 有 PCM 就用 PCM（mux 的是解碼後 PCM 而不是 latent），沒有才 fallback 到 latent-shape placeholder（host-stub 路徑）。pipeline Stage D 在 `avae->decode(...)` 之後把 `audio_latent.pcm = nullptr` 並留 `TODO(phase 44)`（decode 輸出 PCM device buffer 的配置還沒接；host stub 的 decode 在更早處就回 `needs B70/SYCL`）。 |
| **測試** | 新 `xpu_p43_dit_adapter_test`（102 assertions，0 failed）：RealDiTAdapter 介面/生命週期/fallback（no backend、failing backend、stage before probe、timestep 驗證）；CFG wiring（cfg=1 identity 單 branch、cfg>1 兩 branch + blend 數學 `v=v_pos+cfg*(v_pos−v_neg)`、cfg>1 無 neg embed => 單 branch、cfg<1 拒收、lock_audio 傳遞）；IDiT additive hooks（`DiTPlaceholder` / `HostDiT` 仍 work）；stage boundary allocator（alloc/free counters、load alloc → running alive → finish free、run_all_stages 每 stage 一次 alloc+free、alloc 失敗 fail-closed、SyclStageBufferAllocator 無 queue fail-closed）；pipeline+RealDiTAdapter+CFG end-to-end（cfg=2 有 neg branch、cfg=1 無 neg branch）。新 `xpu_p43_real_adapters_test`（25 assertions，0 failed，real-modules build only）：P3 三個 adapter 的建構/預設/缺檔 probe 失敗不 crash/未 staged 前 encode 失敗/無 queue 失敗/encoder-only decode 訊息/build_and_inject_real_modules 缺 tokenizer 檔失敗。 |
| **新發現 / 剩餘缺口（誠實列）** | (1) `P6DiTBackend` 只是**宣告 + 映射註解**，裝置實作（p6_open/p6_forward 等）是 Phase 44；(2) audio velocity 仍沒有獨立 out pointer：`IDiT::forward_step` 只有一個 out_velocity，pipeline 傳的是 video buffer（`video_numel`），audio 端的 CFG/velocity 要等 Phase 44 加第二個 out；(3) pipeline Stage D 的 PCM 填充仍是 TODO(phase 44)（buffer 配置沒做）；(4) `run()` 的 Stage C/B2 two_pass 仍空；`reuse_kv` 只傳進 args、backend 未用；(5) stage plan 的數字在 host tests 仍是 B70 類比常數（TE 24,320 MiB 等），真 weights 的 plan 數字待 Phase 44；(6) `XPU_PIPELINE_USE_REAL_MODULES=ON` 時 `xpu-pipeline-integration` 的 `HostDiT` stub 路徑仍然存在（real adapters 沒有 DiT — DiT 是真的 `RealDiTAdapter`，但 `build_and_inject_real_modules` 仍注入 `HostDiT`，Phase 44 要改成注入 `RealDiTAdapter`+device backend）；(7) `xpu_pipeline_stages_test` 在 11:14 local 的 dmesg 有 segfault 記錄，是**本階段開始前**（本階段開始 11:28 local）的舊記錄，本階段 ctest 全過。 |
| **B70 狀態（開始/結束）** | 開始：uptime 1 day 18:48、GPU idle（228 MiB）、無 running GPU process、owner 容器 healthy、zombie 0。結束（2026-12-24T04:03Z / 12:03 CST）：uptime 1 day 19:23（**連續、無 reboot**）、GPU idle（228 MiB，xpu-smi「No running GPU processes」）、reset count（current dmesg ring）29（latest engine reset 10:48:11 CST — **在本階段開始 11:28 CST 之前**；本階段 0 GPU job/or 0 new reset）、zombie 0、owner 容器 healthy（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1）、host RAM available ~28 GiB。**沒有停/重啟 owner 容器；沒有改 owner venv/`~/h3-intel`/系統套件。** |
| **交付物** | `XPU_PORT_PHASE43.md`（本檔）、`xpu/phase43/work/`（14 檔）、`xpu/phase43/patches/p43_real_adapter_idit.patch`（對 phase 42 狀態 `patch -p1 --dry-run` 乾淨 apply）+ `README.md`、`samples/p43_real_adapter_idit/{logs,results}`。`/tmp/xuan-xpu-p43` 在 B70 已清（§7）。 |

---

## 1. P3 real adapters host compile：62 errors 修正

### 1.1 重現

在 B70 上（oneAPI 2026.2.1，host g++ 13.3.0）以 `-DXPU_PIPELINE_USE_REAL_MODULES` + 各模組 include dir 對 `xpu-pipeline-integration/src/host_modules.cpp` 做 `-fsyntax-only`，得到與 Phase 42 相同的 **62 errors**（`samples/p43_real_adapter_idit/logs/manual_compile_try1.txt`）。錯誤類別：

| 類別 | 例子 | 數量（約） |
|---|---|---|
| `fail` 在 header 不可見 | `host_modules.hpp:321: ‘fail’ was not declared in this scope` | 7 |
| `__hip_bfloat16` 不是型別 | `qwen3vl_encoder_xpu.hpp:82: ‘__hip_bfloat16’ does not name a type`、`template argument 1 is invalid` | 15+ |
| `EncodeResult::hidden_bf16` 找不到 | `struct xpu_pipeline_integration::xpu_qwen3vl::EncodeResult’ has no member named ‘hidden_bf16’` | 2（加上面一串 template 錯誤） |
| `sycl::free/malloc_device` 找不到 | `‘free’ is not a member of ‘sycl’`、`‘malloc_device’ is not a member of ‘sycl’` | 5 |
| AudioVae encode 參數順序錯 | `invalid conversion from ‘int32_t’ to ‘float*’ …` | 4 |
| `q_.memcpy` 指標用法錯 | `request for member ‘memcpy’ in (…)q_ which is of pointer type` | 1 |
| `Pipeline` 未限定 | `‘Pipeline’ was not declared; did you mean ‘xpu_pipeline::Pipeline’?` | 2× 8 |
| `build_and_inject_real_modules` 重複定義 | `redefinition of ‘bool xpu_pipeline_integration::build_and_inject_real_modules’` | 1 |
| `#endif without #if` 等 | — | — |

### 1.2 根因與修法（逐條）

1. **P3 real-module include 放在 `namespace xpu_pipeline_integration {` 之內**（`host_modules.hpp:286` 起的 `#include "sycl_compat.hpp"`、`vmm_staging_allocator.hpp`、`qwen3vl_encoder_xpu.hpp`、`video_vae_encode_xpu.hpp`、`xpu_av_vd_xpu.hpp`）。這些 header 會 `#include <sycl/sycl.hpp>` 與 std headers → 全部被 nested 進 namespace → `std::` 與 `__hip_bfloat16` 找不到（兩個 symptom 都是這個）。**修**：把這些 include **提早在 file scope（namespace 開頭之前）**，加註解說明原因；`host_modules.cpp` 內的同一組 include 也移除（已在 header 提過，`#pragma once`）。
2. **`fail()` 在 `host_modules.cpp` 匿名 namespace**，header 內 inline adapter 呼叫不到。**修**：header 內改用各 adapter class 已有的 `static bool fail_nq(std::string*, const std::string&)`（Audio/Video/Text 各一）——不改語意。
3. **`__hip_bfloat16` 是 struct（host SYCL stub：`xpu-superbuild/common/sycl/sycl.hpp` 的 `struct __hip_bfloat16 { uint16_t bits; }`）**，不是 `uint16_t` alias；`static_cast<uint32_t>(v)` 無效。**修**：`bf16_to_f32` 改讀 `v.bits`（header 與 .cpp 各一處）；`HostTextEncoderAdapter::encode` 的 `result.hidden_bf16` 現在因 include 提到 namespace 外而正確解析為 `xpu_qwen3vl::EncodeResult::hidden_bf16`。
4. **`HostTextEncoderAdapter` 沒實作 pure virtual `ITextEncoder::plan_device_bytes`**。**修**：加 `plan_device_bytes(max_seq_len, …) const override { return probed_ ? real_.plan_device_bytes(max_seq_len) : 0; }`，轉 real module 的 plan。
5. **`HostAudioVaeAdapter::encode` 參數順序與 `AudioVaeXpu::encode` 不符**：real 是 `encode(d_waveform, d_latents_out, batch, stereo_ch, num_samples, d_workspace, workspace_bytes, err)`；adapter 是 `encode(pcm, num_samples, out_latent_device, out_c, out_stereo, out_t, err)`。**修**：adapter 內固定 `batch=1, stereo_ch=2`，用 `real_.plan_encode_workspace_bytes(batch, stereo, num_samples)` 配 encode workspace（新增 `encode_workspace_` 成員與 `alloc_encode_workspace()`，`release()` 一併 free），再呼叫 real encode，回填 `out_c = config().latent_channels`、`out_stereo = 2`、`out_t = num_samples / hop_length`（min 1）。
6. **`HostVideoVaeAdapter::encode` 的 `q_.memcpy` → `q_->memcpy`**（`q_` 是 `sycl::queue*`）。
7. **`build_and_inject_real_modules` 宣告/定義用未限定 `Pipeline`**（在 `namespace xpu_pipeline_integration` 內）→ 改 `xpu_pipeline::Pipeline`。
8. **`pipeline_integration_main.cpp` 的 real-modules 分支是 `{ … } else { … }`**（bare block + else，非法 C++）——屬 pre-existing 接線 bug。**修**：改成單一 `{ … }` block（real-module path；`#else` 分支不變）；順手移除在 function body 內的 `#include "sycl_compat.hpp"`（已由 header 提過，放 function body 會把 header 內容塞進函式內）。
9. **`xpu-pipeline-integration/CMakeLists.txt`**：`target_compile_definitions(xpu_pipeline_integration_host …)` 在 `add_library()` **之前**呼叫 → 「target … is not built by this project」configure error。**修**：搬到 `add_library()` 之後；real-modules include dirs 補上 `xpu-vmm-staging-allocator/include`、`xpu-superbuild/common`；新增 link 真實 module 目標（`xpu_qwen3vl_encoder_host`、`xpu_video_vae_encode`、`xpu_av_vd`，`if(TARGET …)` guard）；`XPU_PIPELINE_USE_REAL_MODULES` 同時以 `PRIVATE`（lib 本身）與 `INTERFACE`（測試 driver include host_modules.hpp 也要看到她）定義。
10. **superbuild 與 xpu-pipeline 的 `XPU_PIPELINE_USE_REAL_MODULES=ON` 重複 `add_subdirectory` 同一模組 → duplicate target configure 失敗**（phase 42 已記的 pre-existing structural issue）。**修**：在 `xpu-superbuild/CMakeLists.txt` 加 `option(XPU_PIPELINE_USE_REAL_MODULES …)` + `XPU_PIPELINE_MODULE_DIR` 預設為 bot root；在 module loop 之前**預先**把所有將被 add_subdirectory 的 module dir 記到 GLOBAL property `XPU_SUPERBUILD_ADDED_DIRS`（注意：`xpu_pipeline` 在 module 清單中比很多模組早 add，所以不能等 loop 走完才記）；`xpu-pipeline/CMakeLists.txt` 的 real-modules loop 用兩個都 `get_filename_component(... ABSOLUTE)` 正規化後比對，命中就 skip `add_subdirectory`（改為直接 link 已存在的目標）。`XPU_PIPELINE_MODULE_DIR` 空時不再 FATAL_ERROR（預設 = 模組樹的上一層 bot root）。

### 1.3 修正後結果

- `g++ -std=c++20 -fsyntax-only -DXPU_PIPELINE_USE_REAL_MODULES <superbuild include order>` 對 `host_modules.cpp`、`pipeline_integration_main.cpp`、`test_integration.cpp`、`test_pipeline_stages.cpp`、`test_p43_dit_adapter.cpp`、`test_p43_real_adapters.cpp` → **全部 0 errors**（`manual_compile_try4.txt` 為 0 bytes）。
- real-modules superbuild：configure rc 0 → build rc 0（0 errors，link `xpu_qwen3vl_encoder_host` / `xpu_video_vae_encode` / `xpu_av_vd`）→ ctest 23/23。
- **保留下來的 host stub / fallback**：`HostDiT`、`HostAttention`、`HostFusion`、`HostTextEncoder`、`HostVideoVae`、`HostAudioVae` 等 host stubs 不變（`XPU_PIPELINE_USE_REAL_MODULES=OFF` 的預設 build 仍用它）；real adapters 只在開 option 時出現，且 probe 缺檔會以 error 回傳。xmx / conditioning / elementwise 等維持原樣（conditioning/elementwise 走 host 實作，xmx 預設 fail-closed）。

### 1.4 未修 / 不在本階段範圍（明確列）

- `xpu-cli-runner` 的 `XPU_CLI_USE_REAL_MODULES` 路徑（CLI host build）本階段沒有重新 smoke；superbuild 並未把 `xpu-cli-runner` 與 `XPU_PIPELINE_USE_REAL_MODULES` 綁定（CLI 是獨立 target）。其 `--use-real-modules` spec（phase 42 已修）不變。
- `xpu-pipeline/CMakeLists.txt` 的 real-modules block 原本 links `xpu_<module>_host` 的設計沒有本階段接完（只有 integration 的 lib 新增 link 三個真實目標）；superbuild 的 module 目標名（`xpu_qwen3vl_encoder_host` 等）與 `xpu-pipeline` block 列的目標不是同一個清單；Phase 44 可統一。
- `HostTextEncoderAdapter::encode` 把 bf16→f32 寫進 `out_hidden_device`（host stub 路徑）；真 B70 上 `out_hidden_device` 是 device 指標，這段還需要 device copy（phase 44）。

---

## 2. 真 IDiT adapter（P0）：設計 / backend mapping / 已接既有 code

### 2.1 找過的既有 DiT / backend code（search 結果）

| 檔案 | 內容 | 本階段如何處理 |
|---|---|---|
| `xpu/phase6/p6_dit.cpp` | Phase-6 DiT library（含 `p5_dit_run.cpp` 50-block loop、conditioning/proj、refiner、PackedLayout、`extern "C" p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close`；bf16 matmul 走 oneDNN，SYCL/USM device） | 不改；`P6DiTBackend` 的映射對象（見 §2.4） |
| `xpu/phase13/p13b_dit.cpp` | Phase-13b full-precision（exact-bf16 gold operator）DiT GEMM 路徑；`p13b_open/p13b_forward_fp/p13b_close`（include `p6_dit.cpp`） | 不改；映射對象（等同 p6 API + fp 路徑） |
| `xpu/phase10/p10_long_dit.cpp`、`xpu/phase12/p10_long_dit_spark.cpp` | long-context / Spark chunked DiT | 不改；列為 Phase 44 可選 backend |
| `xpu/src/p5_dit_run.cpp` | Phase-5 driver（50-block loop + final layer + weight loader） | 不改；p6/p13b 的底層 |
| `xpu/phase40/work/*`（TE、av-vd、video-vae-encode、sparse-attn、audio-vae-encode、vae-perf-opt、longctx） | validated 模組樹 | **未改**（本階段沒碰模組內部） |

**結論**：既有 DiT 是 device-only 的 extern "C" library（需要 `icpx -fsycl` + oneDNN + B70），host g++ 不能直接 link；本階段依 P0 指示做「CPU/host 可驗證的 adapter 介面 + backend 隔離層」，不改既有 DiT 實作，也不由零重寫 DiT。

### 2.2 `dit_adapter.hpp` 設計（新增檔）

```
IDiTBackend（backend seam；host-testable）
  probe(path, err) / plan_device_bytes(seq, tile_h, tile_w) / stage(buf, bytes, err)
  forward(const DiTForwardArgs&, err) / hidden_size() / is_staged() / release()

DiTForwardArgs（DiT forward 的完整契約）
  hidden / hidden_numel            —— latent hidden state（video latent 起頭）
  text_embed / text_len / hidden_size
  cond_video / cond_audio / segments / n_segments
  sigma_v, sigma_a, t_v, t_a       —— dual-clock timestep
  out_velocity / out_velocity_numel
  latent_t, latent_h, latent_w     —— Stage A geometry
  cfg_scale / neg_text_embed / neg_text_len / lock_audio / reuse_kv   —— CFG / Phase 42 介面欄位

RealDiTAdapter : xpu_pipeline::IDiT
  probe/plan/stage/forward_step/hidden_size/is_staged/release  -> 對映到 backend
  forward_step(...)        : 由 IDiT::forward_step 資訓組 DiTForwardArgs 再 backend.forward
  forward_step_cfg(...)    : CFG-aware（見 §3）
  set_latent_geometry / configure_latent_geometry / last_args / forward_calls / neg_calls（測試 hook）

CpuReferenceDiTBackend : IDiTBackend   （host/CPU，無 weights，確定性；forward 會算）
  forward: v[i] = weight_a*hidden[i] + 0.05*t_v + 0.05*t_a + text_gain*text_embed[i % text_numel]
  Config { hidden_size=5376, weight_a=1.0, text_gain=1e-3, require_probe=true, plan_bytes=64MiB }

P6DiTBackend : IDiTBackend            （device backend 宣告；host build 回 needs B70/SYCL）
```

**Interface mapping（IDiT::forward_step ↔ DiTForwardArgs）**：`hidden_device → args.hidden`；`text_embed_device → text_embed`、`text_len`；`cond_video_device / cond_audio_device / segments / n_segments` 直傳；`sigma_v/sigma_a/t_v/t_a` 直傳；`out_velocity_device → args.out_velocity`；`video_numel`（由 pipeline 的 `configure_latent_geometry(latent_t, latent_h, latent_w, video_numel)` 傳入）→ `hidden_numel`/`out_velocity_numel`；latent geometry 直傳。`IDiT` 介面 `forward_step` 沒有 numel 欄位，所以靠 additive `configure_latent_geometry` hook（預設 no-op）通知 adapter。**note**：pipeline 的 `video_x_device` / `v_pred_video_device` 都是 video-only buffer（`video_numel`），所以 geometry numel 用 `video_numel`（不是 `video_numel+audio_numel`——一度寫錯會 out-of-bounds write，已修；audio velocity 要 Phase 44 在介面上加第二個 out）。

**Fallback / stub 行為**：`RealDiTAdapter` 的 backend 是 raw pointer，未設 backend 時 `probe` 回 `"RealDiTAdapter: no backend (needs B70/SYCL device backend or a CPU reference backend)"`，`stage`/`forward_step` fail-closed；`forward_step` 先驗 probed/staged/hidden/out_velocity/timestep 非負有限；`P6DiTBackend` 在 host build 每個 method 都回 `needs B70/SYCL device backend`。原本的 `HostDiT`、`DiTPlaceholder` 保留且不改（介面 additive 後仍編過），host stub 路徑不變。

### 2.3 `module_interfaces.hpp` 的 additive hooks（沒改既有 pure virtual）

- `IDiT::forward_step_cfg(...)`：**非 pure**；預設實作忽略 neg/cfg/lock_audio 直接呼叫 `forward_step(...)`（所以 `HostDiT`、`DiTPlaceholder` 的 CFG 呼叫還是回它們原本的 `needs B70/SYCL` / velocity 0 行為）。`RealDiTAdapter` override 做真的 CFG。
- `IDiT::configure_latent_geometry(int32_t latent_t, int32_t latent_h, int32_t latent_w, size_t hidden_numel)`：非 pure，預設 no-op；pipeline 在 B1 之前呼叫。
- `AudioLatent` 加 `pcm/pcm_channels/pcm_samples`（additive，預設 nullptr/0/0）——HostMux PCM 用（§3.4）。

### 2.4 `P6DiTBackend` 對既有 validated DiT 的映射（Phase 44 實作清單）

| `IDiTBackend` | 既有 p6 / p13b extern "C" API | 備註 |
|---|---|---|
| `probe(path,err)` / `stage(...)` | `p6_open(ckpt, nlayers=50, with_top=1)`（p13b：`p13b_open`） | device-only；weights 20.9 GB int8 ConvRot |
| forward 前 shape 設置 | `p6_reset(h, S, M)` | S = text+latent rows，M = modulation rows |
| `args.hidden` / text embed 上載 | `p6_upload(h, x_bf16, seg, M, tvals, cosf, sinf)`；`p6_embed_batch(h, kind, rows, n_rows, out_bf16, ms)`（video_patch_proj / audio_patch_proj / cond_proj） | — |
| text RoPE | `p6_text_rope(h, n_text, cosf, sinf)` | — |
| `forward()` velocity | `p6_forward(h, vid_rows, nv, aud_rows, na, out_video_f32, out_audio_f32, ms)`（p13b：`p13b_forward_fp(h, vid_rows, nv, aud_rows, na, out_v_f32, out_a_f32, ms)`） | 含 final layer（video_out 96 / audio_out 32） |
| `release()` | `p6_close(h)` | — |
| **CFG** | 兩次 `p6_forward`（cond + uncond）後 `v = v_uncond + cfg*(v_cond − v_uncond)`（等價 `v_pos + cfg*(v_pos − v_neg)`）；`lock_audio` => audio rows 依 lock_audio 選 branch（Stage A cfg/lock_audio 契約） | `RealDiTAdapter::forward_step_cfg` 已經實作 blend；device backend 只要收到兩個 branch 的 args |
| `reuse_kv` | 目前 p6 未使用；`DiTForwardArgs::reuse_kv` 已帶，backend 可自行決定 | Phase 44 TODO |

`P6DiTBackend` 的 device 實作需要 `icpx -fsycl` + oneDNN + B70；本階段只宣告（`P6DiTBackend` 類別 8 個 method 在 .cpp 全回 `needs B70/SYCL`），所以 host build link 沒問題、也沒有 device queue。

---

## 3. CFG / stage boundary / HostMux 狀態

### 3.1 CFG wiring（已做）

- Stage A（phase 42）在 `cfg != 1.0 && negative_prompt 非空` 時已建 `neg_token_ids` / `neg_text_embed` 並設 `sa.cfg_active`。
- 本階段：`xpu_pipeline.cpp` 的 Stage B1 loop：
  ```
  const bool cfg_on = sa.cfg_active && im.cfg.cfg != 1.0f && !sa.neg_text_embed.empty();
  const float* neg_text_embed_device = cfg_on ? sa.neg_text_embed.data() : nullptr;
  if (cfg_on) dit_ok = im.dit->forward_step_cfg(video_x_device, text_embed_device, text_len,
                       neg_text_embed_device, sa.neg_text_len, im.cfg.cfg, im.cfg.lock_audio,
                       nullptr, nullptr, nullptr, 0, sigma_v, sigma_a, t_v, t_a,
                       v_pred_video_device, err);
  else       dit_ok = im.dit->forward_step(video_x_device, text_embed_device, text_len,
                       nullptr, nullptr, nullptr, 0, sigma_v, sigma_a, t_v, t_a,
                       v_pred_video_device, err);
  ```
- `RealDiTAdapter::forward_step_cfg`：cfg_scale < 1.0 拒收；cfg_scale > 1.0 且 neg embed 有 → 呼叫 backend 兩次（positive：`cfg_scale` 1.0、text=positive；negative：`cfg_scale`>1.0、text=neg），`out_velocity[i] = v_pos[i] + cfg_scale*(v_pos[i]-v_neg[i])`；否則（cfg==1.0 或無 neg）單一 positive branch（仍把 `lock_audio` 傳進 backend args）。
- 其他 IDiT 實作（`DiTPlaceholder`、`HostDiT`）透過 `IDiT::forward_step_cfg` 的**預設**實作照舊運作（測試：`DiTPlaceholder` forward_step_cfg 成功、`HostDiT` 仍回 needs B70/SYCL）。
- **未做**：`reuse_kv` 沒被用；scheduler / sampler 的 cfg 影響（phase 42 已列 P2）沒動；audio branch 的 velocity/CFG 等 Phase 44 加 `out_audio_velocity`（見 §2.2 note）。

### 3.2 Stage boundary device buffer malloc/free（host-abstracted；已做 seam + 接線）

`stage_plan_manager.hpp/.cpp` 新增：

- `StageBufferAllocator`（abstract）：`alloc(name, bytes, err) -> void*`、`free(void*)`、`alignment()`（預設 256）。
- `HostStubStageBufferAllocator`：host `std::malloc/std::free`；counters `alloc_calls()/free_calls()/peak_bytes()/live_bytes()`（`free()` 用 `std::map<void*,size_t>` 追蹤大小以扣 `live_bytes_`；`free(nullptr)` no-op）。
- `SyclStageBufferAllocator`：`sycl::malloc_device` / `sycl::free`（host stub 會映到 malloc/free；未 bind queue 時 alloc 回 nullptr + `"no queue bound"`，fail-closed；不開 device queue——test 只在無 queue 時呼叫確認 fail-closed）。
- `StagePlanManager`：`set_allocator(StageBufferAllocator*)`、`allocator()`、`buffer_for(kind)`、`buffer_bytes_for(kind)`、`free_all_buffers()`。`load_stage(kind)` 在記錄 transition **之前**先 `allocator_->alloc(stage.name, stage.resident_bytes)`（失敗 → 回 false、stage 維持 Unloaded）；`finish_stage(kind)` 記錄 transition 後 free 該 stage buffer；`install()` 時先 `free_all_buffers()`。`allocator_ == nullptr` 時 = phase 42 行為（只記 transition、不配 buffer）。
- **不是**真 `sycl::malloc_device` 的 queue path：有 queue 的 pipeline `prepare()` 還沒把 `StagePlanManager` 的 allocator 換成 `SyclStageBufferAllocator`（`xpu_pipeline.cpp` 仍只在 `q_` 非空時配 Stage A buffer；B1/B2/D 的 lazy 配置還是 Phase 44 TODO）。

### 3.3 HostMux latent→PCM（小修 + TODO）

- `AudioLatent` 加 `const float* pcm`、`int32_t pcm_channels`、`int32_t pcm_samples`（預設 nullptr/0/0）。
- `HostMux::mux`：`audio_pcm = audio.pcm; channels=audio.pcm_channels; samples=audio.pcm_samples`；若無 pcm/通道/samples 才 fallback 到 `channels=2, samples=audio.shape[3]`（latent-shape placeholder，host-stub 情況）。**mux 有 PCM 就 mux PCM**（條註解寫明）。
- `xpu_pipeline.cpp` Stage D 在 `im.avae->decode(...)` 之後：`audio_latent.pcm = nullptr; pcm_channels = 0; pcm_samples = 0;` 並留 `TODO(phase 44)`：要在 Stage D allocator 配 PCM device buffer、`avae->decode(..., out_pcm_device)`、再在 mux 前 copy 到 host-visible `AudioLatent::pcm`。host-stub 的 `avae->decode` 在更早處就回 `needs B70/SYCL`，所以這段沒被執行到。
- **不是** video decode 的 `Pixels`（phase 42 已接）。

### 3.4 其他 phase 42 gap 的狀態（對照）

| Phase 42 gap | 本階段 |
|---|---|
| 真 IDiT module 未有 | **→ 介面/backend seam 已建（RealDiTAdapter + IDiTBackend + CpuReferenceDiTBackend；P6DiTBackend 裝置後端宣告 + 映射）**；device 實作 = Phase 44 |
| P3 real adapters 62 errors | **修完，0 errors；real-modules build 0/rc 0、23/23 ctest** |
| stage boundary device buffer malloc/free 未接 queue path | **StageBufferAllocator seam + StagePlanManager load/finish 接線（host stub allocator 已驗）；真 queue path 的 SyclStageBufferAllocator 實作有、但 pipeline 仍未 bind（Phase 44）** |
| CFG 未傳入 IDiT::forward_step | **additive forward_step_cfg 已做 + pipeline B1 呼叫 + RealDiTAdapter blend；audio 端 + reuse_kv 未接（Phase 44）** |
| HostMux 仍餵 latent 而不是 PCM | **AudioLatent::pcm 欄位 + HostMux 優先 PCM；pipeline Stage D PCM 填值 TODO(phase 44)** |
| `XPU_PIPELINE_USE_REAL_MODULES=ON` superbuild 重複 add_subdirectory | **修（預註冊 + skip）** |
| two_pass / Stage C / B2 空分支 | 未做（不變） |
| xmx / conditioning / elementwise / fusion 接進 pipeline | 未做（不變；xmx 預設 fail-closed） |

---

## 4. 測試 / 驗證（CPU-only）

### 4.1 build 與 ctest 結果

| build | configure | build | ctest |
|---|---|---|---|
| host（`XPU_PIPELINE_USE_REAL_MODULES=OFF`，`build_host43`） | rc 0 | rc 0（`build_host43.log`） | **22/22 passed**（原 21 + `xpu_p43_dit_adapter_test`；`ctest_host43.log`） |
| real-modules（`-DXPU_PIPELINE_USE_REAL_MODULES=ON`，`build_real43`） | rc 0 | rc 0（`build_real43.log`，0 errors；link 真 module libs） | **23/23 passed**（22 + `xpu_p43_real_adapters_test`；`ctest_real43.log`） |
| TE `tests/run_tests.sh` | — | — | **4/4 PASS（ALL HOST TESTS PASS）**（`te_run_tests.sh` log `te_run_tests.log`） |

原 21 個測試（phase 42 的 21/21 內容：`xpu_pipeline_integration_test` 41 assertions、`xpu_pipeline_stages_test` 115 assertions、`xpu_cli_runner_test` 53 assertions 等）全部仍 PASS；`xpu_pipeline_stages_test` 未被 allocator seam 改壞（allocator 預設 nullptr → phase 42 行為）。

### 4.2 新測試 assertion 明細

- **`xpu_p43_dit_adapter_test`（102 assertions，0 failed；`p43_dit_adapter_test.log` / `run_p43_test.log`）**：
  - RealDiTAdapter 介面/生命週期/fallback：no backend（probe/stage/forward 全 fail，err 含 `no backend`、plan 0、hidden 5376）；probe→stage→forward→release 順序；stage before probe fail；failing backend 的 error 傳遞；forward before probe/stage fail；negative sigma / null out_velocity / null hidden fail-closed。
  - CFG wiring：cfg=1 identity（單 branch，neg_calls=0，結果 == forward_step）；cfg>1 兩 branch + `v=v_pos+cfg*(v_pos−v_neg)` 數學（3 + 2.5*(3−1) = 8.0，~1e-5）；cfg>1 但無 neg embed => 單 branch；cfg<1 拒收；lock_audio 傳到 backend args。
  - IDiT additive hooks：`DiTPlaceholder::forward_step_cfg`（預設實作）成功；`configure_latent_geometry` no-op 不破；`HostDiT::forward_step` 與 `HostDiT::forward_step_cfg` 仍回 needs B70/SYCL。
  - Stage boundary allocator：host allocator alloc/free counters + live bytes（map 追蹤）+ `free(nullptr)` no-op；無 allocator 時 `buffer_for==nullptr`（phase 42 行為）；有 allocator：load Stage B1 配 buffer（`buffer_bytes_for == stage.resident_bytes`、alloc_calls==1）、enter 後 buffer 還活著、finish 後 buffer 為 null + free_calls==1 + live 0；`run_all_stages`：每 stage alloc/free 各一次、live 0、peak resident == plan peak；alloc 失敗 → load_stage fail + error 傳遞 + stage 仍 Unloaded；`SyclStageBufferAllocator` 無 queue → nullptr + `no queue`。
  - pipeline+RealDiTAdapter+CFG（cfg=2, negative prompt）：configure→prepare→run 走到 Stage D（`video decode failed: … needs B70/SYCL`）→ `CpuReferenceDiTBackend::forward_calls() >= 2`、`neg_branch_calls >= 1`；cfg=1：`neg_branch_calls == 0`、`forward_calls == 2`（2 steps × 1）。
- **`xpu_p43_real_adapters_test`（25 assertions，0 failed；real-modules build only；`p43_real_adapters_test.log`）**：
  - `HostTextEncoderAdapter`：初始 not staged/hidden 0/plan 0；缺檔 probe fail + err；failed probe 後 not staged；encode before stage fail；release 後 reset；無 queue probe fail（err 含 queue）。
  - `HostAudioVaeAdapter`：初始 not staged/plan 0；缺檔 probe fail；無 queue encode fail；有 queue 但未 staged encode fail-closed；release。
  - `HostVideoVaeAdapter`：初始 not staged；`plan_device_bytes` 可呼叫（缺 probe 前回 activation 部分 plan；不像 TE 是 0）；缺檔 probe fail；decode 回 encoder-only（err 含 encoder-only）；無 queue stage fail。
  - `build_and_inject_real_modules`（缺 tokenizer 檔）：回 false（clean）。
  - 全程只建 `sycl::queue q;`（host stub queue；不開 device queue）。

### 4.3 怎麼重現（B70）

```bash
source /opt/intel/oneapi/setvars.sh        # oneAPI 2026.2.1; g++ 13.3.0
# phase 42 state (p40 snapshot + p42 patch) → 套 p43 patch
rm -rf /tmp/xuan-xpu-p43 && mkdir -p /tmp/xuan-xpu-p43
cp -a /tmp/xuan-xpu-p40/snap /tmp/xuan-xpu-p43/snap
cd /tmp/xuan-xpu-p43/snap && patch -p1 < xpu/phase42/patches/p42_pipeline_stages.patch
patch -p1 < xpu/phase43/patches/p43_real_adapter_idit.patch
cd xpu-superbuild
# host build
cmake -S . -B build_host43 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF
make -C build_host43 -k -j6 && ctest --test-dir build_host43 --output-on-failure          # 22/22
# real-modules host build
cmake -S . -B build_real43 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF -DXPU_PIPELINE_USE_REAL_MODULES=ON
make -C build_real43 -k -j6 && ctest --test-dir build_real43 --output-on-failure           # 23/23
./build_host43/xpu_pipeline_integration/xpu_p43_dit_adapter_test                          # 102 assertions
```

（patch 的 base 是 phase 42 state 的目錄：含 `xpu-pipeline/`、`xpu-pipeline-integration/`、`xpu-cli-runner/`、`xpu-superbuild/CMakeLists.txt`；p43 patch 只改 xpu-pipeline、xpu-pipeline-integration、xpu-superbuild 三塊。）

---

## 5. 限制 / 未覆蓋 / 風險

- **CPU-only**：沒有 GPU kernel、沒有 SYCL device queue、沒有真 weights；所有「validated」數字是引用 phase 26–39 的結果，本階段沒有重跑。
- **P6DiTBackend 只是宣告**：device backend 實作（p6_open/p6_forward 等）是 Phase 44；`RealDiTAdapter` 在 host build 只能配 `CpuReferenceDiTBackend`，真 DiT 還是要到 B70 的 SYCL 環境才 link 得到 p6/p13b。
- **audio velocity / CFG**：`IDiT::forward_step` 只有單一 out_velocity（pipeline 傳 video buffer）；audio 端的 velocity 與 CFG 需要 Phase 44 加第二個 out 指標 / audio args。`reuse_kv` 只傳進 args、backend 未消費。
- **Stage D PCM**：`AudioLatent::pcm` 欄位與 HostMux 偏好已做，但 pipeline Stage D 的 buffer 配置 + decode 輸出 + host copy 未做（TODO(phase 44)）。
- **真 queue path 的 allocator**：`SyclStageBufferAllocator` 實作有，但 pipeline 的 `prepare()` 沒有把它設進 `StagePlanManager`（沒開 queue，test 只在無 queue 時呼叫確認 fail-closed）；pipeline 的 `device_buffer` 仍是 Stage A 一個 buffer。
- **`build_and_inject_real_modules` 仍注入 `HostDiT`**（不是 `RealDiTAdapter`）：真魔組和 DiT adapter 的接線要在 Phase 44 換成 `RealDiTAdapter` + device backend（`P6DiTBackend`）；本階段沒動這段是因為 real adapters 只在 `XPU_PIPELINE_USE_REAL_MODULES` build 出現，而 `P6DiTBackend` 在 host 是 stub。
- **stage plan 數字**：host tests 的 B70 類比常數（TE 24,320 MiB、DiT 20,000 MiB、video VAE 15,872 MiB、audio VAE 358 MiB）仍是模擬；真 weights 的 `plan_device_bytes()` 值要 Phase 44 量。
- **host stub 行為不變**：`HostDiT::forward_step` 仍回 `needs B70/SYCL`；`xpu_pipeline_integration_test` 仍停在那裡；新的 placeholder/adapter 路徑只在新 tests / 注入 RealDiTAdapter 時使用。
- **superbuild 的 xpu-pipeline real-modules block** 仍列 17 個模組名，但實際 link 是在 integration CMakeLists（三個目標）；要統一名單是 Phase 44 的清整。
- **沒有做 `XPU_BUILD_SYCL=ON` 的 build**（CPU-only）；p6/p13b DiT 的 SYCL target 本階段沒建。
- **沒有 commit**。
- 本階段沒有動 `xpu/phase27/snapshot` 與任何 `xpu/phase*` 舊檔（只新增 `xpu/phase43/`、`XPU_PORT_PHASE43.md`、`samples/p43_real_adapter_idit/`）；`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。

---

## 6. B70 / 收尾 / 交付物

- **全程沒有開 GPU**：沒有 SYCL device queue、沒有 kernel；host build 只是 g++ 編譯 + ctest（都是 CPU）；`xpu-smi` / `dmesg` 只是讀狀態。
- **B70 狀態（開始 → 結束）**：
  - 開始（~11:28 CST / 03:28 UTC）：uptime 1 day 18:48、GPU idle（228 MiB）、無 running GPU process、owner 容器 healthy、zombie 0。
  - 結束（2026-12-24 04:03 UTC / 12:03 CST）：uptime **1 day 19:23（連續、無 reboot）**、GPU idle（xpu-smi 228 MiB，「No running GPU processes」）、dmesg ring engine reset **29**（latest 10:48:11 CST — **在 11:28 CST 開始之前**；本階段 0 new reset）、zombie 0、owner 容器 healthy（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1，up 43 h）、host RAM available ~28 GiB。`samples/p43_real_adapter_idit/logs/p43_b70_state_end.txt`。
  - **note**：dmesg ring 是旋轉的，ring 內的 reset / oops 計數會變（phase 42 記 29；本階段開始時 ring 內有 33 條、結束時 29）。本階段**沒有**新的 engine reset；ring 裡 5 條 `xpu_pipeline_stages_test` segfault 記錄是 11:14 CST（**本階段開始前**）的舊記錄，本階段 ctest 的 `xpu_pipeline_stages_test` 全過。**沒有停/重啟 owner 容器、沒有改 owner venv / `~/h3-intel` / 系統套件。**
- **`/tmp/xuan-xpu-p43`**：本階段在 B70 的 `/tmp/xuan-xpu-p43`（snap + build_host43 + build_real43 + base42 + patchtmp + logs）**已清掉**（`rm -rf /tmp/xuan-xpu-p43`，確認 gone）；不保留。所有結果在 repo 的 `xpu/phase43/` + `samples/p43_real_adapter_idit/`，可用 §4.3 的步驟重建（p40 snapshot + p42 patch + p43 patch）。`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。
- **交付物**：

  | 路徑 | 內容 |
  |---|---|
  | `XPU_PORT_PHASE43.md` | 本報告 |
  | `xpu/phase43/work/` | 14 個新增/修改檔（與 B70 snapshot 的 md5 一致）：2 新（dit_adapter.hpp/.cpp）、2 新 test、10 改（見 §7 表） |
  | `xpu/phase43/patches/p43_real_adapter_idit.patch` | 相對 phase 42 state 的 unified diff（`patch -p1 --dry-run` 乾淨 apply，14 檔） |
  | `xpu/phase43/patches/README.md` | patch 說明 |
  | `samples/p43_real_adapter_idit/logs/` | `configure_host43.log`、`build_host43.log`、`ctest_host43.log`、`configure_real43.log`、`build_real43.log`、`ctest_real43.log`、`manual_compile_try1.txt`（62 errors before）、`manual_compile_try2.txt`（include 順序錯 run 的 trimmed 摘要）、`manual_compile_try3.txt`（9 errors 中間）、`manual_compile_try4.txt`（0 errors、0 bytes）、`run_p43_test.log`、`p43_dit_adapter_test.log`、`p43_real_adapters_test.log`、`build_p43_test.log`、`build_real_test.log`、`te_run_tests.log`、`p43_b70_state_end.txt` |
  | `samples/p43_real_adapter_idit/results/p43_real_adapter_idit_summary.json` | 機器可讀摘要（errors before/after、build/ctest、md5、B70 state、gap） |
- **關鍵 md5（本階段改動，見 summary JSON `changed_files_md5`）**：
  `xpu-pipeline/include/dit_adapter.hpp 54112e99…`、`xpu-pipeline/src/dit_adapter.cpp c990115f…`、`xpu-pipeline/include/module_interfaces.hpp 39db4d11…`、`xpu-pipeline/include/stage_plan_manager.hpp e42cf8d4…`、`xpu-pipeline/src/stage_plan_manager.cpp 311c5ee1…`、`xpu-pipeline/src/xpu_pipeline.cpp fb3c99c9…`、`xpu-pipeline/CMakeLists.txt 2b9445b5…`、`xpu-pipeline-integration/CMakeLists.txt 258a5805…`、`xpu-pipeline-integration/include/host_modules.hpp c180b535…`、`xpu-pipeline-integration/src/host_modules.cpp c2f099c1…`、`xpu-pipeline-integration/src/pipeline_integration_main.cpp d2b25234…`、`xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp 51abeca7…`、`xpu-pipeline-integration/tests/test_p43_real_adapters.cpp e8d39068…`、`xpu-superbuild/CMakeLists.txt 3e3df4b1…`。

---

## 7. 剩余実装清单 + Phase 44 建議

| 優先 | 項目 | 內容 |
|---|---|---|
| **P0** | `P6DiTBackend` device 實作 | 真的接 p6/p13b extern "C" API（`p6_open`/`p6_reset`/`p6_upload`/`p6_embed_batch`/`p6_text_rope`/`p6_forward`/`p6_close` 或 `p13b_*`）：`icpx -fsycl` + oneDNN、B70 gated、小 shape 先做；`build_and_inject_real_modules` 換成注入 `RealDiTAdapter` + `P6DiTBackend`。 |
| **P0** | audio velocity / CFG out | `IDiT::forward_step` 加第二個 audio out（或 `DiTForwardArgs` 的 audio 欄位在介面上暴露）；`RealDiTAdapter::forward_step_cfg` 的 audio rows 用 lock_audio 選 branch。 |
| **P1** | Stage D PCM 接完 | pipeline Stage D：Stage D allocator 配 PCM device buffer、`avae->decode(..., out_pcm_device, ...)`、host copy → `AudioLatent::pcm`；HostMux 走 PCM。 |
| **P1** | 真 queue path 的 allocator | pipeline `prepare()` 在 `q_` 非空時把 `SyclStageBufferAllocator` 設入 `StagePlanManager`；B1/B2/D 的 lazy buffer 配置與 release 接到真 `sycl::malloc_device/free`（不是只有 Stage A）。 |
| **P1** | 真 weights 的 plan 數字 | 用 `plan_device_bytes()` 實測（TE / DiT / video decoder fast-base / audio VAE workspace）替換 host test 常數；`compute_stage_plan` 的 Stage D max(video,audio) 規則用真 plan 驗。 |
| **P1** | two_pass / Stage C / B2 | 仍是空分支；plan 已支援 B2/C（two_pass=true 5 stages）。 |
| **P2** | `reuse_kv` | 傳進 args 了；backend 與 sampler 要消費（long-context S>=149k）。 |
| **P2** | HostTextEncoderAdapter bf16→f32 device path | host stub 的 host-visible 寫法在真 B70 要改 device copy。 |
| **P2** | xmx / conditioning / elementwise / fusion 接進 pipeline | 仍 stubs；xmx 要等 p39 v3 root cause 釐清（p41 reset 30 後 fail-closed）。 |
| **P2** | 統一 xpu-pipeline real-modules 的目標清單 | 目前連結在 integration CMakeLists，`xpu-pipeline` block 列 17 個模組名；Phase 44 清整。 |
| **P2** | 裝置驗證 | B70 gated 小 shape `RealDiTAdapter`+`P6DiTBackend`；TE/TE2 XMX 維持 fail-closed、不碰。 |
