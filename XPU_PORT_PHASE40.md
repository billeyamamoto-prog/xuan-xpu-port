# XPU 第四十階段：superbuild 整合盤點與 standalone pipeline 差距分析（CPU-only，item 123）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· **本階段 CPU-only：沒有執行任何 GPU kernel、沒有開 SYCL device queue、沒有送 kernel 上 GPU、沒有載入真 weights。**
前置：`XPU_PORT_PHASE38.md`（TE superbuild 整合 + host tests）、`XPU_PORT_PHASE39.md`（TE XMX 驗證，reset 29、v3 incident 停手）、Phase 34/37（VAE）、Phase 30（sparse R2）、Phase 31（audio encode）、Phase 27 snapshot（29 模組 superbuild）。

**本階段一句話**：以 Phase 27 snapshot（唯一含完整 29 模組樹的 snapshot）為底建立 `/tmp/xuan-xpu-p40` → 把 Phase 30/31/34/37/39 已驗證的模組樹（TE、video/audio VAE、vae-perf-opt、sparse-attn、audio-vae-encode）合入同一個 snapshot；CPU host build 時修掉 4 個整合 blocker（`common/sycl/sycl.hpp` 缺 `sycl::exp/sqrt/...` 與 typed USM allocators、xpu-longctx 的 `const __global const` 重複 const、xpu-av-vd 的 oneDNN include 無 guard、xpu-audio-vae-encode CMakeLists 漏列 `audio_lineage_kernels.*`）→ **全量 host build 成功（rc 0，所有 host target）且 ctest 20/20 PASS**（含 p39 樹在 `tests/run_tests.sh` 的 4 個 TE host tests；p38 的 2 個 host test 名稱未進 p27 snapshot superbuild 的 CTest 名單，見 §2.3）、TE `tests/run_tests.sh` 4/4 PASS；**沒有做 XMX/bf16 的合併（維持預設 scalar、xmx fail-closed）**。Standalone pipeline 差距分析結論：**pipeline 骨架 + host adapters 只到「設定→prepare→run 走到 DiT stub」為止（`run() stopped at: DiT step 0 failed: HostDiT::forward_step: needs B70/SYCL`）· 最大的缺口是整個 DiT（IDiT::forward_step）沒有任何 xpu 模組實作**；TE/video VAE/audio VAE 等 validated 模組的實作也只以 guarded adapter（`XPU_PIPELINE_USE_REAL_MODULES`）接上、未被 host build 驗過。B70 全程開機、GPU idle、reset 29 不變、oops 6 不變、zombie 0、owner 容器 healthy；`/tmp/xuan-xpu-p40` 保留供核對（見 §7）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 來源** | `/tmp/xuan-xpu-p40`：`snap/` = Phase 27 snapshot（29 個 xpu-* 模組樹 + xpu-superbuild + cmake_shim + OLD-xpu-sparse-attn-p21），`work/` = 本階段合入的 6 棵 validated 模組樹（xpu-qwen3vl-encoder=phase39、xpu-av-vd=phase37、xpu-vae-perf-opt=phase37、xpu-video-vae-encode=phase34、xpu-sparse-attn=phase30、xpu-audio-vae-encode=phase31）＋ 2 個小型修補（xpu-longctx src、xpu-superbuild/common sycl stub）。本階段**沒有**動 phase 27–39 既有檔案、沒有 commit、沒有動 B70 的 owner venv / `~/h3-intel`。 |
| **host build（CPU-only）** | `source /opt/intel/oneapi/setvars.sh`（oneAPI 2026.2.1；host g++ 13.3.0）；在 `/tmp/xuan-xpu-p40/snap/xpu-superbuild` 以 `cmake -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` configure（0.6 s、rc 0，**29 個模組全部 add_subdirectory 成功**、無 missing-CMakeLists warning）→ `make -k -j6` → **EXIT=0**（所有 host target 建起來）。**零 GPU**（沒開 SYCL device queue）。 |
| **ctest（host）** | `ctest --test-dir build_host` → **20/20 passed**（0.72–1.90 s；含 `xpu_pipeline_integration_test`、`xpu_cli_runner_test`、`test_stage_runtime`、`test_vmm_staging_allocator`、`xpu_sparse_attn_test`、`xpu_vae_perf_opt_test`、`xpu_audio_vae_encode_test`、`xpu_xmx_kernels_test` 等 16 個 superbuild 註冊的 test，加上 TE 的 `kernels_oracle`、`xmx_tiling`、`xmx_emulation`、`end_to_end`）。*註：p38/p39 的兩個 host test 名稱（`xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`）未出現在 p27 snapshot 的 `_xpup19_tests` 名單中（p39 的 `p39_superbuild_ctest_te_host_tests.patch` 是對 p37 snapshot superbuild 的）；本階段**沒有**把它們加回 superbuild CTest，只以 `tests/run_tests.sh` 4/4 驗證（見 §2.3）。 |
| **TE host tests（CPU）** | `cd /tmp/xuan-xpu-p40/work/xpu-qwen3vl-encoder && OUT=... bash tests/run_tests.sh`（g++ 13.3.0、stub SYCL）→ **ALL HOST TESTS PASS**（`test_kernels_oracle`、`test_xmx_tiling`、`test_xmx_emulation`、`test_end_to_end`）。 |
| **本階段修的 4 個整合 blocker（全部 host-only）** | (1) `xpu-superbuild/common/sycl/sycl.hpp` host stub：補 `sycl::exp/sqrt/sin/cos/tanh/pow/log/fmax/fmin`（`<cmath>`）與 typed USM (`malloc_device<T>`, `malloc_host<T>`, `malloc_shared<T>`)；缺了它們 xpu-av-vd / xpu-video-vae-encode / xpu-vae-perf-opt 等在 host stub 下編不過。(2) `xpu-longctx/src/sycl_kernels.cpp`：`const __global const __hip_bfloat16*`（8 處）在 host stub（`#define __global` 為空）下變成 `const const` → duplicate const；改成 `const __hip_bfloat16*`（device 上等價）。p19 的 patch 只修了 `causal`，p27 snapshot 從未被 host build 過。(3) `xpu-av-vd/src/av_vd_xpu.cpp`：無條件 `#include <oneapi/dnnl/dnnl.hpp>`（無 guard）→ 改用 `XPU_AV_VD_USE_ONEDNN` 或 `XPU_USE_ONEDNN` guard；未開時改走 scalar fallback inline（`dnnl_gemm_nt`/`dnnl_attn_scores`/`dnnl_attn_pv` 回 false）；CMakeLists 加 `option(XPU_AV_VD_USE_ONEDNN ... OFF)`（host build 用 OFF；B70 要 oneDNN 時 `-DXPU_AV_VD_USE_ONEDNN=ON`）。(4) `xpu-audio-vae-encode/CMakeLists.txt`：p31 的 `audio_lineage_kernels.{hpp,cpp}` 沒被列進任何 target（p31 當時只直接 `icpx` 編、沒改 CMake）→ host/sycl target 都補上。 |
| **沒做的（誠實列）** | **沒有**嘗試 XMX/bf16 合併（p39 v3 incident 後，xmx 預設 fail-closed、預設 scalar；Phase 39 的 XMX 樹本體已含在 TE 合入樹中，但 `TE_ENABLE_XMX_FASTPATH` 預設 undefined → stub）；沒有做 merged snapshot 的 `XPU_BUILD_SYCL=ON` / `b70` preset build（會編 SYCL 目標，CPU-only 原則是「compile 可以」，但時間與風險考量本階段只做 host preset；p39/p37 的 SYCL host-target build 已在各自階段驗過）；audio decode fast、video fast path 預設 OFF 未動；sparse R2 預設未動；F16 fail-closed 未動。 |
| **Standalone pipeline 現況（最重要的差距）** | `xpu-pipeline`（item 33）只有骨架：`Pipeline::run()` 的 Stage A（condition/TE 編碼）是空的（`text_embed_device = nullptr`；見 `src/xpu_pipeline.cpp` §Stage A）、Stage B1 的 DiT 呼叫拿 `video_x_device=nullptr`，且 **`IDiT` 沒有任何真實實作**（`xpu/phase*/` 裡沒有 DiT 模組；`HostDiT::forward_step` 回 `needs B70/SYCL` stub）→ `xpu_pipeline_integration_test` 的「pass」是**預期中**的「走到 device boundary 就停」：`run() stopped at: DiT step 0 failed: HostDiT::forward_step: needs B70/SYCL implementation`。**pipeline 從未跑過任何一步真計算**（除了 tokenizer/sampler/preprocess/elementwise 的 host 邏輯）。 |
| **validated 模組接上與否** | `xpu-pipeline-integration` 的 `HostTextEncoderAdapter`/`HostAudioVaeAdapter`/`HostVideoVaeAdapter`（P3 adapters，items 17/23/27）是 **guarded**（`#ifdef XPU_PIPELINE_USE_REAL_MODULES`）且**只在 `-DXPU_PIPELINE_USE_REAL_MODULES=ON` 時才編**；p27 snapshot 的 superbuild 沒有開這個 option → 本階段 host build 只有 host stubs。`xpu-cli-runner` 的 `--use-real-modules` 同理 guarded (`XPU_CLI_USE_REAL_MODULES`)，且 `build_and_inject_real_modules(pipeline, q, SyntheticModelSpec{}, err)` 傳的是**空的 spec**（model paths 全空 → probe 必失敗）。 |
| **新發現（pipeline 細節）** | (a) `xpu_pipeline.cpp` 的 Stage A 完全沒有呼叫 `te->encode(...)`（只有註解與空行）；(b) `prepare()` 在 `q_==nullptr`（host stub）時 `stage(nullptr, 0)` 會呼叫 stub（stub 回 true）→ 所以 test 看似「prepare 過了」其實沒有任何 staging；(c) `build_conditioning_inputs` 回的是 **全零** text_embed/cond latents（synthetic，沒有 real TE/preprocess 產出）；(d) `HostTextEncoder::encode` stub 回 true + 全零輸出；(e) `HostVideoVaeAdapter::decode()` 明講 encoder-only（`VideoVaeDecoderXpu` 無 adapter）；(f) `HostMux::mux` 把 audio `AudioLatent`（latent 形狀）當 PCM 傳（audio_samples=shape[3]=T_a）→ 就算跑到 mux 也是錯的輸入；(g) `Pipeline::release()` 對每個已 set 模組呼叫 `release()`（沒有 null guard，但都判空）。 |
| **B70 狀態（開始/結束）** | 開始：uptime 1 day 17:22、GPU Util 0%、GPU memory idle 228–415 MiB、reset 29、oops 6、zombie 0、healthy containers（open-webui / artex-*）。結束（2026-12-24T02:25Z）：uptime 1 day 17:45、GPU Util 0%、GPU Memory Used 228–415 MiB、**reset 29（不變）**、**oops 6（不變）**、**zombie 0**、open-webui/artex-postgres/artex-docker-socket-proxy healthy、host RAM available ~29 GiB。**本階段從頭到尾沒開 GPU、沒送 kernel、沒開 device queue。** |
| **交付物** | `XPU_PORT_PHASE40.md`（本檔）、`xpu/phase40/work/`（含 6 棵合入樹 + xpu-longctx src + xpu-superbuild-common）、`xpu/phase40/patches/{p40_merged_*.patch (6), p40_superbuild_common_sycl_stub.patch, p40_xpu-longctx_host_dup_const.patch, README.md}`、`samples/p40_integration_gap/{logs/(build/configure/ctest/te logs + B70 state),results/(module_inventory.csv, p40_integration_summary.json, pipeline_gap_summary.json)}`，以及 B70 `/tmp/xuan-xpu-p40`（保留供核對，74 MB，見 §7）。 |

---

## 1. Snapshot 整合盤點與模組版本對照

### 1.1 可用 snapshot 的狀態（檢查過）

| snapshot | 模組樹 | 狀況 |
|---|---|---|
| `xpu/phase27/snapshot/` | 29 個 `xpu-*` 目錄 + `xpu-superbuild` + `cmake_shim` + `OLD-xpu-sparse-attn-p21`、`p20_smoke`、`p21_smoke`（共 33 目錄） | **唯一含完整 29 模組樹 + superbuild 的 snapshot**；也是 p37/p38/p39 snapshot 的拼接基礎（B70 上 `/tmp/xuan-xpu-p37/snap/xpu-superbuild` 即此 superbuild；p37 的 `work/` 只有 TE、av-vd、vae-perf-opt 三棵）。 |
| `xpu/phase37` | `work/{xpu-qwen3vl-encoder,xpu-av-vd,xpu-vae-perf-opt}` + `snap/xpu-qwen3vl-encoder` | 沒有 superbuild 樹的完整副本（只有 `snap/xpu-superbuild` 在 B70 p37 上，repo 裡無 superbuild 副本）。 |
| `xpu/phase38` / `phase39` | `work/xpu-qwen3vl-encoder` | 只有 TE 樹（p38：p26+36+38 host tests；p39：NIMNIM TE1 + parse_object err + p38 tests + xmx_fastpath compile fixes）。 |
| `xpu/phase34` | `work/xpu-video-vae-encode` | 最新 video VAE encode 樹（p34 tiled encode + per-layer lifetime）。 |
| `xpu/phase30` | `work/xpu-sparse-attn` | 最新 sparse-attn 樹（perf2 R2）。 |
| `xpu/phase31` | `work/xpu-audio-vae-encode` | 最新 audio-vae-encode 樹（lineage driver）。 |

→ **做法**：以 p27 snapshot 為 base，把上述 6 棵 validated 樹合入 `/tmp/xuan-xpu-p40/work/` 與 `snap/`（相同名稱目錄替換），其餘 23 個模組沿用 p27 snapshot 的原始樹。**沒有**把 `xpu/phase27/snapshot` 的任何檔案改壞；合入後的樹也放一份到 `xpu/phase40/work/`（repo 交付物）。

### 1.2 模組清單 / 版本 / validated / host build（完整 CSV 見 `samples/p40_integration_gap/results/module_inventory.csv`）

| 模組 | p27 snapshot 樹 | 本階段合入的 validated 樹 | 來源 phase | host build | validated 狀態（摘要，來自對應 phase） |
|---|---|---|---|---:|---|
| xpu-vmm-staging-allocator | 是 | —（不變） | p27 | ✓ | host tests PASS（p16/19） |
| xpu-te-vae-stage-runtime | 是 | —（不變） | p27 | ✓ | host tests PASS（p16/19） |
| **xpu-video-vae-encode** | 是 | **phase34 樹**（含 cmake 修） | p33/p34 | ✓ | p34 gold parity ~1e-6、多個 shape PASS（0 reset）；p33 pad/scratchpad/OOB 修 |
| **xpu-av-vd** | 是 | **phase37 樹**（含 oneDNN guard） | p28/29/37 | ✓（oneDNN off） | video decoder base 2.31e-4 / fast 2.48e-3；audio decode fast 1.3–1.7e-5 base / fast 2.1–2.4e-2（**預設關閉**）；p37 stride5 convt1d 修 |
| **xpu-qwen3vl-encoder** | 是 | **phase39 樹** | p26/36/38/39 | ✓ | p38 scalar/ilp relL2 ~1e-5（bit-identical）；p39 xmxbf16 relL2 5.8–6.3e-4（≤5e-3 gate PASS，但 v3 reset → 預設 OFF、scalar 預設）；p39 tests 4/4 + p38 6/6 |
| xpu-addguide-multiref | 是 | — | p25 | ✓ | host tests |
| xpu-bf16-attn | 是 | — | p21 | ✓ | p21 小 shape GPU 10/10 PASS（scalar, 0 SLM）；XMX 未驗 |
| xpu-longctx | 是 | **src 修 patch**（不是 validated 樹） | p27+本階段 | ✓（修後） | host build 修復：duplicate const；無 GPU 資料 |
| xpu-fusion | 是 | — | p20 | ✓ | p20 GPU smoke 7/7 PASS（sycl_fusion_kernels 之 host reference + p20 smoke） |
| xpu-pipeline | 是 | — | p27 | ✓ | 只有骨架；run() 到 DiT stub |
| xpu-missing-modules | 是 | — | p27 | ✓ | tokenizer/sampler/mux/weight_converter host tests PASS |
| xpu-lora-upscale | 是 | — | p27 | ✓ | host tests PASS |
| xpu-conditioning | 是 | — | p27 | ✓ | **host stub only**（p24 審計：無 submit/parallel_for） |
| xpu-preprocess | 是 | — | p27 | ✓ | host tests PASS |
| xpu-elementwise | 是 | — | p27 | ✓ | host ref；deviceify 只在 p20 smoke 的 `elementwise_xpu_sycl.cpp`（不在 CMake target） |
| xpu-pipeline-integration | 是 | — | p27 | ✓ | host stubs；P3 adapters guarded |
| xpu-cli-runner | 是 | — | p27 | ✓ | host stub mode；real-module mode guarded |
| **xpu-audio-vae-encode** | 是 | **phase31 樹**（cmake 補 lineage 源） | p29/31 | ✓ | p31 lineage driver base 1.6e-5/3.8e-5、fast 1.57e-3/1.73e-3（host/GPU 數據見 p31） |
| xpu-cross-attn-grounding | 是 | — | p27 | ✓ | host tests PASS |
| xpu-xmx-kernels | 是 | — | p27 | ✓ | **host reference + SYCL stub**（p24 審計：queue 參數未用、無 submit） |
| xpu-lora-upscale-sycl-kernels | 是 | — | p27 | ✓ | host tests PASS |
| xpu-conditioning-elementwise-sycl-kernels | 是 | — | p27 | ✓ | **host stub only** |
| xpu-addguide-reinject-sycl-kernels | 是 | — | p27 | ✓ | host tests PASS |
| xpu-controlnet | 是 | — | p27 | ✓ | host tests PASS |
| xpu-validation-harness | 是 | — | p27 | python only | no build step |
| xpu-comfyui-gold-probe | 是 | — | p27 | python only | no build step |
| **xpu-sparse-attn** | 是 | **phase30 樹**（perf2） | p30 | ✓ | p30 R2 unstaged-64+coop：fused 512 ms @S=37740（~dense parity）、50/50 host tests；p35 結論維持 R2 |
| **xpu-vae-perf-opt** | 是 | **phase37 樹** | p37 | ✓ | p37 fastpath wiring；host test PASS |

### 1.3 合併衝突 / 缺漏 / 版本不一致（記錄）

- **版本不一致（已處理）**：p27 snapshot 的 6 個模組樹（TE、av-vd、vae-perf-opt、video-vae-encode、audio-vae-encode、sparse-attn）是較舊版本；本階段以 validated 樹整棵替換（不是 patch 疊加），所以沒有衝突。
- **缺漏（本階段修復）**：見 §0（sycl stub math/USM、longctx dup const、av-vd oneDNN guard、audio CMakeLists lineage）。
- **缺漏（未處理，列後續）**：
  - p27 snapshot 的 superbuild `CMakeLists.txt` 的 `_xpup19_tests` 只列 16 個 test 名稱（不含 TE 的 4 個 host tests 與 p38 的 2 個 host test、不含 p39 的 `xpu_xmx_kernels_test` 之外的…）；TE 的 4 個（kernels_oracle/xmx_tiling/xmx_emulation/end_to_end）因 `xpu-qwen3vl-encoder/CMakeLists.txt` 自己 `add_test` 才進 ctest；**p38 的兩個 host test 名稱沒有註冊**（`xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`）→ 本階段沒加（p39 的 `p39_superbuild_ctest_te_host_tests.patch` 是針對 p37 snapshot superbuild 的 `_xpup19_tests`；p27 snapshot 的 superbuild 是不同版 → 若要加要重新做 patch；本階段只驗 `tests/run_tests.sh`）。
  - `xpu-pipeline`/`xpu-cli-runner` 的 `XPU_PIPELINE_USE_REAL_MODULES=ON` 路徑（sibling include dirs + link 真實模組）在本階段沒驗（需要 `xpu-pipeline-integration/CMakeLists.txt` 的 `MODULE_INCLUDE_DIRS` 指向 sibling 目錄；superbuild 裡這些目錄都在 `snap/` 下，理論上可以，但本階段 CPU-only 只做 host preset 驗證）。
  - 其餘 23 個模組樹沒有「最新 validated 版本」可換（最新改動就是 p27 snapshot）；除此之外 p33/34 的 `xpu-video-vae-encode/tests` 存在樹裡但不在 CMake target（沒有 add_test）。

---

## 2. Host build / ctest（B70，CPU-only）

### 2.1 指令與結果

```bash
source /opt/intel/oneapi/setvars.sh                 # oneAPI 2026.2.1；g++ 13.3.0
cd /tmp/xuan-xpu-p40/snap/xpu-superbuild
cmake -S . -B build_host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON \
      -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF   # rc 0（0.6 s）
make -C build_host -k -j 6                            # EXIT=0（所有 host target 建起來）
ctest --test-dir build_host                           # 20/20 passed
```

- **configure**：`xpu-superbuild: add_subdirectory <29 modules>` 全部成功（p27 snapshot 樹都在）；`xpu-video-vae-encode` 的 `find_package(dnnl)` 在 `setvars.sh` 之後成功 → 但 `-DXPU_VAE_USE_ONEDNN=OFF` 避免 `dnnl.hpp` include 問題（`cmake_shim/dnnl` 的 TBB `find_package` 在沒 `setvars` 時會失敗；這是 p27 snapshot `cmake_shim` 的已知問題，**只要先 source setvars 就 OK**）。
- **build**：見 `samples/p40_integration_gap/logs/logs_build_host5.txt`（最終版）等 5 份進度 log（`logs_build_host*.txt` 是修正過程，最後一份是成功版）；修正 record 見 §2.2/§2.3。
- **ctest**：`samples/p40_integration_gap/logs/ctest_host_full.txt`（46 行）與 `ctest_list_host.txt`（20 個 test 名）——**20/20 passed, 0 failed**，含：
  - `xpu_pipeline_integration_test`（41 assertions：tokenizer/sampler/preprocess/conditioning/elementwise + pipeline orchestration）
  - `xpu_cli_runner_test`（host stub mode）
  - `test_stage_runtime`、`test_vmm_staging_allocator`
  - `xpu_sparse_attn_test`（p30 樹；50/50）
  - `xpu_vae_perf_opt_test`、`xpu_audio_vae_encode_test`、`xpu_conditioning_test`、`xpu_elementwise_test`、`xpu_preprocess_test`、`xpu_conditioning_elementwise_sycl_kernels_test`、`xpu_cross_attn_grounding_test`、`xpu_xmx_kernels_test`、`xpu_addguide_reinject_sycl_kernels_test`、`xpu_controlnet_test`、`xpu_lora_upscale_sycl_kernels_test`
  - TE：`kernels_oracle`（0.02 s）、`xmx_tiling`（0.38 s）、`xmx_emulation`（0.03 s）、`end_to_end`（0.75 s）
- **TE `tests/run_tests.sh`**：`OUT=/tmp/xuan-xpu-p40/te_host_tests bash tests/run_tests.sh` → `ALL HOST TESTS PASS`（`logs_te_run_tests.txt`）。輸出含 2 條 fail-closed 註記（`[xmx] xmxbf16 unavailable ... TE_ENABLE_XMX_FASTPATH undefined`、`[xmx] xmxi8 unavailable ...`）→ **xmx 預設 fail-closed 成立**；`test_end_to_end` 的 synthetic w8a8 relL2 2.18e-2/2.66e-2 與 p39 一致。

### 2.2 本階段 host-build 的 4 個修復（全部 host-only、不改語意）

| # | 檔案 | 問題（host build 失敗） | 修正 | patch |
|---|---|---|---|---|
| 1 | `xpu-superbuild/common/sycl/sycl.hpp` | host stub 沒有 `sycl::exp/sqrt/sin/cos/tanh/pow/log/fmax/fmin`（xpu-av-vd `sycl_kernels.cpp` 22 處等）→ `'exp' is not a member of 'sycl'`；也沒有 typed USM 模板 `sycl::malloc_host<float>(...)`（av_vd_xpu.cpp 9 處）→ `expected primary-expression before 'float'` | 在 stub 的 `namespace sycl` 加 9 個 math 模板（轉 `std::`），加 `<cmath>`；在 untyped `malloc_*` 之後加三個 `template <typename T>` 的 typed allocators | `p40_superbuild_common_sycl_stub.patch` |
| 2 | `xpu-longctx/src/sycl_kernels.cpp` | host stub 把 `__global` 定義為空 → `const __global const __hip_bfloat16*` 變成 `const const`（8 處）→ `error: duplicate 'const'` | 參數改為 `const __hip_bfloat16*` / `const uint64_t*` / `const float*`（等價；device 上的 `__global const` 修飾不影響 type） | `p40_xpu-longctx_host_dup_const.patch` |
| 3 | `xpu-av-vd/src/av_vd_xpu.cpp` + `CMakeLists.txt` | `#include <oneapi/dnnl/dnnl.hpp>` 無 guard：host build 沒加 oneDNN include → `fatal error: oneapi/dnnl/dnnl.hpp: No such file`；且 `DnnlEngine`/`dnnl_gemm_nt`/`dnnl_attn_scores`/`dnnl_attn_pv` 需要 dnnl 型別 | 以 `#if defined(XPU_AV_VD_USE_ONEDNN) || defined(XPU_USE_ONEDNN)` guard include；未開時提供 inline stub（回 false → 走 scalar fallback）。CMakeLists 加 `option(XPU_AV_VD_USE_ONEDNN ... OFF)`（+ 如開則加 `/opt/intel/oneapi/dnnl/2026.1/include` 與 compile def）。**預設 OFF**：host build 完全不需要 oneDNN | `p40_merged_xpu-av-vd.patch` |
| 4 | `xpu-audio-vae-encode/CMakeLists.txt` | p31 的 lineage driver 用了 `audio_lineage_kernels` 的符號，但 CMakeLists 的 `xpu_audio_vae_encode_host`（與 `_sycl`）目標沒有列 `src/audio_lineage_kernels.{hpp,cpp}` → link 時 `undefined reference to xpu_audio_vae_encode::lineage_kernels::...`（例：`snake_alpha`, `conv1d`, `layernorm`, `linear_nt`, `rvq_quantize`, ... ~30 個） | 兩個目標的來源列表都補上兩個檔案（p31 當時是直接 `icpx` 逐檔編，沒有經過 CMake） | `p40_merged_xpu-audio-vae-encode.patch` |

**這些修正的性質**：全部只在 host stub 路徑（`XPU_BUILD_SYCL=OFF` 的 g++ 編譯）生效；#1 #2 在 icpx -fsycl 的 device 路徑也只會是等價（#1 用 `std::*` 對 device 友善？→ **注意**：icpx -fsycl 下這個 `common/sycl/sycl.hpp` 會 `#include_next <sycl/sycl.hpp>`（見 patched 檔開頭的 discriminator），所以 `sycl::exp` 等由 oneAPI 的 header 提供；新增的 `template <typename T> inline auto exp(T)` 只在 host stub 路徑才被使用（oneAPI 路徑整個檔被 include_next 取代一部分 → 實際上 patch 後 `#include <cmath>` 在 oneAPI 路徑也會被包含進來，不影響）。**#3 是唯一對 device build 有影響的選項化**：`XPU_AV_VD_USE_ONEDNN` 預設 OFF 與原本 p37 的 device build（phase37 `b70_p37_build.sh` 用 `-DXPU_USE_ONEDNN=1 -DXPU_AV_VD_USE_VAE_FASTPATH=1`）不同：p37 的 device build 有 `XPU_USE_ONEDNN=1`，所以 `#if ... || defined(XPU_USE_ONEDNN)` 會開回原本 dnnl 路徑（**沒有破壞**）。若跑 CMake 的 `-DXPU_AV_VD_USE_VAE_FASTPATH=ON`，CMake 自身 `find_package(DNNL)` → `XPU_USE_ONEDNN=1` 也會開 dnnl include（但加 `XPU_AV_VD_USE_ONEDNN=ON` 更直白）。
- 沒有改動任何 p27 snapshot 既有檔案（原檔案仍在 `xpu/phase27/snapshot/`）；本階段所有修改的檔案都在 `xpu/phase40/work/`（+ patch 檔）。
- `xpu/phase40/patches/README.md` 有清單與 `git apply -p1` 用法。

### 2.3 host tests 沒涵蓋的（誠實列）

- **p38 的兩個 host test**（`xpu_qwen3vl_encoder_host_mmap_test`、`xpu_qwen3vl_encoder_host_gemm_test`）在 `xpu/phase40/work/xpu-qwen3vl-encoder/tests/` 存在，`CMakeLists.txt` 有 target，但 **superbuild p27 snapshot 的 `_xpup19_tests` 沒有他們的名字** → 本階段 ctest **20 個**（不含這 2 個）；要跑他們需 `TE_P38_TE_PATH=<te.safetensors>` 與手動 build target（`cmake --build build_host --target xpu_qwen3vl_encoder_host_mmap_test xpu_qwen3vl_encoder_host_gemm_test`）；本階段沒有做（p38/p39 已在 p37 snapshot superbuild 驗過 6/6；本階段只求全量 `-k` 能過）。
- ctest 的 `xpu_pipeline_integration_test` 看似驗證了 pipeline 串接，實際是 **host stubs 的「走到 device boundary」契約**（見 §3）——不算真實 pipeline 驗證。
- 沒有跑 `XPU_PIPELINE_USE_REAL_MODULES=ON` 的 host build（要為 `xpu-pipeline-integration` 與 `xpu-cli-runner` 的 CMake URL 指定 `XPU_PIPELINE_MODULE_DIR`），**沒有**驗 P3 adapters 的 host 編譯（只在 p16/p17 的 `-DXPU_PIPELINE_USE_REAL_MODULES=ON` B70 路徑做過一次）。
- 沒有 `XPU_BUILD_SYCL=ON`（b70 preset）的 merged-snapshot build：本階段 CPU-only、時間有限，且 p38/p39 已分別驗過 TE 的 SYCL host target；合併後 SYCL target 的互 link 相容性（尤其 av-vd/vae-perf-opt/video-encode/sparse-attn 的 `XPU_USE_XMX_KERNELS` 與 oneDNN link）**待 Phase 41 做**。注意本階段的 `XPU_USE_XMX_KERNELS` 在 host preset 下由 `module_config.cmake` 預設值處理（p27 snapshot 的 `XPU_USE_XMX_KERNELS` 是 ON？—— 本階段 configure 用預設值，`common` include 與 `xmx_kernels` 目錄由 `xpu-xmx-kernels` 的 add_subdirectory 提供；沒有 build SYCL 的東西）。

---

## 3. Standalone pipeline 差距分析（閱讀 xpu-pipeline / xpu-pipeline-integration / xpu-cli-runner / xpu-p3-adapters 與各模組 API）

### 3.1 目前 pipeline 骨架的實際行為（`xpu-pipeline/src/xpu_pipeline.cpp`，516 行）

| 步驟 | 程式現況 | 真實？ |
|---|---|---|
| configure | 存 `PipelineConfig` | ✓ |
| prepare | 檢查 `te`/`vvae`/`avae`/`dit`/`sampler`/`mux` 必須已 set → `probe()`（host 可做）→ 算 `plan_device_bytes()` → `check_memory_budget(≤32 GiB)` → 若 `q_` 有（有 bind_queue）`sycl::malloc_device(total)` + `VmmStagingAllocator::alloc_arena` 分 sub-region 給每個模組 → `stage(region)`；若 `q_==nullptr` → `stage(nullptr, 0)`（stub） | host 路徑只有 probe；**stage 都是 stub** |
| run → tokenize | `tok->encode(prompt)`；失敗 → 用 prompt 每個 byte 當 token id（fallback） | HostTokenizer 是真的（但 tokenizer 檔案路徑要真的存在） |
| **run → Stage A（Condition/Reference Encoding）** | **`float* text_embed_device = nullptr; int32_t te_hidden = im.te->hidden_size(); (void)…;` → 空；沒有呼叫 `te->encode()`** | **空**（整個 Stage A 是空的） |
| run → sampler schedule | `im.sampler->build_schedule(sc, sigmas_v, sigmas_a)` | HostSampler 真的（Euler dual-clock 公式） |
| run → Stage B1 | for s in total_steps: `im.dit->forward_step(video_x_device (nullptr), text_embed_device (nullptr), text_len, nullptr, nullptr, nullptr, 0, sigma_v, sigma_a, t_v, t_a, v_pred_video_device (nullptr), err)`；失敗 → 回報錯並停 | **DiT 無真實實作** → 第一個 step 就失敗（host stub）或 nullptr 空指針（若真有 DiT 實作） |
| Stage C / B2 | two_pass 分支是空的（tC=0/tB2=0） | 空 |
| Stage D | `im.vvae->decode(video_x_device (nullptr), latent_t, latent_h, latent_w, nullptr, err)`；`im.avae->decode(audio_x_device (nullptr), 1, 2, latent_t, nullptr, err)`；`im.mux->mux(video_pixels{}, audio_latent{}, out_path, err)` | 空輸入；stub 回失敗；**HostMux 收到的是空 Pixels** |
| release | 呼叫各模組 release；`sycl::free(device_buffer)` | ✓ |

**結論**：pipeline 的「邏輯框架」存在（configure/prepare/run/release 介面、預算檢查、VMM 切分、sampler schedule、mux/ffmpeg wrapper、tokenizer wrapper），但 **沒有任何一站（stage）餵真實資料給下一站**。目前 `xpu_pipeline_integration_test` 的通過條件是「`run()` 回 `needs B70/SYCL` 錯誤即算 success」（見 test_integration.cpp 的 check），實際輸出：
`run() stopped at: DiT step 0 failed: HostDiT::forward_step: needs B70/SYCL implementation (host stub only; device module not available in this build)`。

### 3.2 模組真實 / stub 分類（device 實作 / host stub / skeleton）

| 模組 | 真實 device 實作？ | host-only 狀態 | 驗證狀態 |
|---|---|---|---|
| xpu-qwen3vl-encoder (TE) | ✓ SYCL 真 kernel（scalar/ilp/…；xmxbf16 opt-in） | ✓ 可 host stub build（hooks 在 sycl stub 上） | p26/36/38/39 真 weights parity |
| xpu-video-vae-encode | ✓ | ✓（需 oneDNN 才能走 conv3d 快路，host build 用 scalar fallback） | p33/34 |
| xpu-av-vd（audio decode/encode + video decoder） | ✓ | ✓ host stub build | p15/28/29/37 |
| xpu-audio-vae-encode（audio encode） | ✓（p31 lineage） | ✓ | p31 |
| xpu-sparse-attn | ✓（R2 perf2） | ✓ | p30 / p27 |
| xpu-vae-perf-opt | ✓ | ✓ | p23/p28/37 |
| xpu-bf16-attn | ✓ scalar（p21）；XMX fastpath 未驗 | ✓ | p21 |
| xpu-fusion | ✓（p20 smoke 7/7；sycl_fusion_kernels 是 host ref） | ✓ | p20 |
| xpu-longctx | ✓（p19 之後有 SYCL 編譯；無 GPU 執行資料） | ✓（本階段修 build） | 無真 GPU 資料 |
| xpu-vmm-staging-allocator、xpu-te-vae-stage-runtime | host-only | ✓ | p16-19 |
| xpu-elementwise | host ref（`elementwise_xpu.cpp`）；`elementwise_xpu_sycl.cpp` 是 p20 smoke 專用，**不在任何 CMake target** | ✓ | p20 GPU smoke |
| xpu-conditioning | **無**（host stub only） | ✓ | none |
| xpu-conditioning-elementwise-sycl-kernels | **無**（全部 host stub：queue 參數未用、無 parallel_for） | ✓ | none |
| xpu-xmx-kernels | **無**（p24 審計：host reference + SYCL stub，queue 參數未用、無 submit/parallel_for） | ✓ | none（XMX kernel 由 TE 自有的 `xmx_fastpath.cpp` 才在 p39 驗過） |
| xpu-cross-attn-grounding、xpu-controlnet、xpu-addguide-*、xpu-lora-upscale*、xpu-preprocess、xpu-missing-modules（tokenizer/sampler/mux/weight_converter） | host-only 功能 ✓ | ✓ | host tests |
| xpu-pipeline / xpu-pipeline-integration / xpu-cli-runner | skeleton / host stub | ✓ | 「到 device boundary」 |
| **DiT（IDiT）** | **不存在**（repository 裡沒有任何 xpu DiT 模組） | — | — |
| **xpu-xmx-kernels 之外的 XMX attention / fused attention** | bf16-attn 的 XMX fastpath 未驗（p21 預設關）；sparse-attn 自己用了 joint_matrix（p30） | — | — |

### 3.3 最小 standalone T2VA（真 weights）所需集合與資料流

```
prompt ── tokenizer (HostTokenizer, xpu-missing-modules) ──► token_ids [S]
token_ids + mrope_pos [3,S] ── TE (xpu-qwen3vl-encoder: Qwen3VLEncoderXpu::open_and_probe → stage → encode) ──► hidden [S, 5376] (bf16 host vector，目前 EncodeResult)
ref media / prompt ── preprocess (xpu-preprocess) + conditioning (xpu-conditioning；host stub) ──► packed layout / text_embed [S,5376] / cond latents
latents init (noise) + text_embed + cond ── DiT::forward_step（**缺，無真實實作**）──► v_pred [video, audio]
sampler (HostSampler euler_step) ──► video_x / audio_x latent
video_x [1,24,Tl,74,42] ── video VAE decoder (xpu-av-vd VideoVaeDecoderXpu::decode, workspace) ──► rgb [1,3,T,1184,672] f32
audio_x [1,32,2,Tal] ── audio VAE decode (xpu-av-vd AudioVaeXpu::decode, workspace) ──► pcm [1,2,N]
rgb + pcm ── muxer (xpu-missing-modules Muxer, ffmpeg) ──► out.mp4
```

- **最小集合（T2VA，最短）**：tokenizer、TE、DiT、sampler、video decoder、audio decoder、muxer（preprocess/conditioning 在純 T2VA 文字 prompt 下為可選；cfg 是恆等時不用）。
- **VRAM 預算（用既知數據粗估）**：TE plan(256)=24.321 GiB（p38）/ plan(512)=24.443 GiB；但 p38 的 TE 預算已幾乎吃滿 28 GiB budget。video VAE decoder weights 9.69 GB + fast bf16 cache 4.83 GB + workspace 1.13 GB → fast path ~15.5 GiB（p37）；audio decode weights ~0.35 GB + workspace ~0.5 GB（p31）；DiT 未知（weights 20–23 GB int8 convrot 的 safetensors；不可能與 TE 同時常駐在 28 GiB）。**→ 必需「載入-釋放」或階段式重載（stage → 用 → release → 載下一個），不可能把 TE + DiT + VAE 同時放進同一個 24–28 GiB plan**（p38 TE 24.32 GiB + video decoder base 9.69 GB + audio 0.35 GB ≈ 35 GiB > 32 GiB；pipeline `prepare()` 的 `sum(plan_device_bytes)` + budget 會在 32 GiB budget 下**直接拒**）。這是 pipeline 設計的一個**根本問題**：現在的 `prepare()` 是一次性「所有模組同時 stage」。→ 需要 Phase 41 設計「stage-unstage 分段」或「單一 arena 重用」（目前只有 TE 與 VAE 是分別的 plan）。
- **序列化 / 介面**：目前 `ITextEncoder::encode` 的簽名是 `(token_ids, S, mrope_pos_3xs, float* out_hidden_device, int32_t& out_hidden_size, err)`，但真 TE 的 `encode()` 回傳 `EncodeResult{hidden_bf16 host vector, hidden_f32, ...}` 且 mrope_pos 是 `const int64_t*`（3×S）。adapter 事前做 bf16→f32 轉換（host 端 loop）；但在 device pipeline 上，hidden 應該直接是 device buffer（TE 輸出 bf16）——**目前 adapter 走的是「host 結果 copy 回 caller 的 out_hidden_device」**（在 host stub 環境可以，因為 device pointer 是 host 可碰的；真 device pointer 要 `q.memcpy`）。DI 這需要 Phase 41 釐清：相容 adapter（host staging）或在 IDiT 之前把 text_embed 變成 device 可讀（`map` 或 `malloc_shared`）。
- **採樣器**：HostSampler 已實現（build_schedule + euler_step）但 **從未被真 pipeline 呼叫過**（Stage B1 第一個 step 就失敗）。
- **VAE 輸出**：IDiT 會回 velocity 不是 latent；`euler_step` 需要 `video_x` 的 host 可讀 pointer（目前 `video_x_device=nullptr`）→ **pipeline 目前根本沒有分配 latent buffers**（註解寫「device; sub-allocated in module stage() regions; pointers obtained from each module's device views」——這些 getter 不存在）。**這是 P0 級的設計缺口**。

### 3.4 缺塊 / 必須補的實作與 adapter（優先序）

| 優先 | 缺口 | 為何需要 | 估計 |
|---|---|---|---|
| **P0** | **DiT 模組 + IDiT 實作**（Qwen3-VL text embed / refiner / 50-layer DiT block: RMSNorm+QK-RMSNorm+3D RoPE+int8 ConvRot GEMM+attention+SwiGLU FFN+AdaLN + final_layer，含 video/audio dual-clock timestep 與 T2VA 的 CFG/segment 條件） | 沒有 DiT，`run()` 第一步就失敗；它是整個 T2VA 的核心；~20.9 GB int8 convrot weights。可參考 xuan `src/models/h3/h3_block.*` / `h3_model.*` + ComfyUI MiniMaxH3Model。 | **最大塊，40 階段內從未開始**（估 ≥ 2 週，先做小 shape 合成 parity → 真 weights parity → int8/bfloat 精度 gate；p39 的 XMX 教訓說明要先小 shape gated）。 |
| **P0** | **Pipeline::run() 的 Stage A/B1 資料流**：真的呼叫 `te->encode()`、真的（device）分配/保存 `video_x`/`audio_x`/`v_pred`（由 module 提供 device-view getter 或 pipeline 自己 malloc_shared/memcpy）、把 text_embed 接到 DiT 的 `text_embed_device` 參數；把 `IDiT::forward_step` 的 `hidden_device`（video_x）與 cond latents 的實際 layout 定清楚。 | 沒有這些，就算 DiT 有了也跑不起來。 | 1–2 天（純 glue + host tests，可在 CPU 上跑通） |
| **P0** | **Prepare 的分階段 staging/VRAM 管理**：目前把所有模組 plan 相加 + 32 GiB budget → TE + DiT + VAE 同時 stage 會超 32 GiB。需要「load → run → unload」階段化（例如 TE 階段用完釋放再載 DiT）或 arena 重疊。 | 真實 T2VA 的 VRAM 可行性。 | 2–3 天（設計 + host simulation test） |
| **P0** | **pipeline → TE 的 real adapter 在 host build 上真的能編/跑**（XPU_PIPELINE_USE_REAL_MODULES=ON + superbuild host） | 目前 guarded adapters 在 p27 snapshot 的 superbuild 從未編過；有 API mismatch：probe() vs `open_and_probe()`、`stage(q, dev, bytes)`、`encode()` 回 `EncodeResult`（host 向量）→ adapter 需要在 host-stub 環境可用。 | 1 天（小 wiring + host test） |
| **P1** | **VideoVaeDecoderXpu adapter**（IVideoVae::decode）：目前 `HostVideoVaeAdapter::decode()` 是 encoder-only 明確回錯。需要 wrap `VideoVaeDecoderXpu::decode(d_z, d_rgb_out, t_lat, h_lat, w_lat, d_workspace, workspace_bytes, err)`，含 workspace plan（plan_workspace_bytes）與 latent 形狀對應（[1,24,t,h,w] vs pipeline 的 `latent_t/latent_h/latent_w`） | deployment 需要 decode；p37 已驗真 weights gold parity（2.48e-3 fast / 2.31e-4 base） | 1–2 天 |
| **P1** | **AudioVaeEncoderXpu adapter**（IAudioVae::encode）：用 `AudioVaeEncoderXpu`（p31 lineage）或 `p31 audio_vae_encode`（xpu-audio-vae-encode）或 `xpu-av-vd AudioVaeXpu::encode`（p15 已驗） | IAudioVae 需要 encode（ref audio）；目前只有 decode 的 adapter。 | 1 天（xpu-av-vd 的 encode 已在 p15/p29 驗過，最快） |
| **P1** | **xpu-cli-runner --use-real-modules 的 wiring**：現在 `build_and_inject_real_modules(pipeline, q, SyntheticModelSpec{}, err)` 傳空 spec → probe 失敗；CLI 的 `CLIConfig` 有 model paths 但沒傳進 adapters。 | standalone CLI 是 user 入口 | 1 天 |
| **P1** | **pipeline 的 conditioning / text_embed 真實化**：`build_conditioning_inputs` 回全零 text_embed/cond latents（synthetic）；需接上真實 TE 輸出與 preprocess/conditioning 的實際結果（後者是 host stub，p24 審計 → 需要 device kernel）。 | 全部 T2VA / Ref2VA 條件都要 | 2–3 天（conditioning 真 device kernel + cross-attn grounding） |
| **P2** | **xpu-xmx-kernels 的 device 實作**（joint_matrix GEMM / oneDNN conv） | 只影響 perf；p39 顯示 xmx 要很小心（reset 事故） | ≥ 1 週，且需 gated 小 shape probe（見 p39 §5.3） |
| **P2** | **elementwise / fusion / bf16-attn / cross-attn / longctx 的真 device 整合進 pipeline**：只有 `elementwise_xpu_sycl.cpp`（p20 smoke）是真的 device kernel，bf16-attn 有 scalar；fusion 的 sycl_fusion_kernels 是 host ref。 | 目前 IDiT 若走自己的 kernel 可以不依賴它們；但若要「validated modules 接上」需把 DiT 內的 attn/fusion/elementwise 換成這些模組。 | 3–5 天 |
| **P2** | **Sparse-attn（R2）接進 pipeline**：`IAttention` 介面與 sparse `launch_attn_sparse_xpu` 不符（shape [S,H,D] bf16 vs void\*+row_stride；需要 workspace） | long-seq（S=37740/149184）效能 | 2–3 天 |
| **P2** | **pipeline 的 mux 正確性**：`HostMux::mux` 把 audio `AudioLatent`（latent）當 PCM（`audio_pcm=nullptr`）→ must consume decoded PCM（`AudioLatent` → decoder → PCM）；`pipeline.run()` 的 Stage D 也沒有把 `avae->decode()` 的輸出 buffer 傳對（目前 `audio_x_device` 是 nullptr）。 | 輸出 mp4 的 audio 必須正確 | 1 天 |
| **P2** | **2-pass / 1088p / CFG / lock_audio / negative prompt**：`PipelineConfig` 有 field 但 run() 沒有用到（`cfg`, `negative_prompt`, `two_pass`, `pass2_*`） | 完整 T2VA | 2 天 |

### 3.5 需要釐清的介面 mismatch（列點）

1. `ITextEncoder::probe(path)` vs `Qwen3VLEncoderXpu::open_and_probe(path)`（名字不同；adapter 已對應）。
2. `ITextEncoder::stage(void* buffer, size_t)` vs `Qwen3VLEncoderXpu::stage(queue&, void*, size_t)`（adapter 補 queue）。
3. `ITextEncoder::encode(...) -> bool + out_hidden_device (float*)` vs `Qwen3VLEncoderXpu::encode(...) -> EncodeResult (host bf16 vector)`。adapter 到底是「copy 回 device」還是「host 假設」，是 host stub 環境的特別約定（device pointers are host-accessible）→ **在真 device 上必須是 memcpy 或直接讓 TE 接受 device 輸出**。
4. `plan_device_bytes(max_seq_len, max_tile_h, max_tile_w)`（ITextEncoder）vs `plan_device_bytes(max_seq_len)`（TE 只有一個參數）。
5. `IVideoVae::encode(rgb_ncthw, num_frames, height, width, out_latent_device, out_c, out_t, out_h, out_w, err)` vs `VideoVaeEncoderXpu::encode_video_f32(rgb, num_frames, height, width, out_vector, c,t,h,w, err)`（host vector vs device）。
6. `IVideoVae::stage(void* buffer, bytes)` vs `VideoVaeEncoderXpu::stage(queue&, ComputeDType, err)`（沒有 caller buffer — 模組自己管 device buffer；adapter 只記錄 caller buffer 但不使用 → **VMM 的 sub-allocation 對 video VAE 無效**）。
7. `IAudioVae::decode(latent_device, batch, stereo_ch, latent_frames, out_pcm_device, err)` 沒有 workspace 參數（adapter 自己 alloc workspace）；`AudioVaeXpu::decode` 需要 `d_workspace, workspace_bytes`。
8. `IVideoVae::decode(... , float* out_rgb_device, err)` 沒有 shape 輸出；真 decoder 的 `decode(d_z, d_rgb_out, t_lat, h_lat, w_lat, d_workspace, workspace_bytes, err)` 要 `d_workspace`（plan_workspace_bytes）。
9. `IDiT::forward_step(hidden_device, text_embed_device, text_len, cond_video_device, cond_audio_device, segments, n_segments, sigma_v, sigma_a, t_v, t_a, out_velocity_device, err)` — 沒有 timestep 的 timestep/embed 格式（只有 sigma/t）也沒有 `H3CondMetadata` 的 cfg/steps 等，而（未來的）DiT 需要 AdaLN curve table / modality tag / noise type 等更多參數。
10. `IAttention::forward(q,k,v,out,S,H,D,attn_scale,causal,err)` — 沒有 stride；與 bf16-attn / sparse 的 API（有 row_stride、workspace）不合。
11. `IFusion::fused_mlp_swiglu(...)` 的參數是 int8 act i8 + scale 等（layout 由 fusion 模組定義），與 DiT 的 in-memory layout 未對過。
12. `prepare()` 的 budget：`check_memory_budget({te_bytes, vvae_bytes, avae_bytes, dit_bytes}, 256 MiB, 32 GiB)` → 在真 weights 下 **te 24.32 GiB + vvae 1.25 GiB + avae 0.54 GiB + dit (>10 GiB) 超 32 GiB** → `prepare()` 會直接失敗（就算有 DiT）。這是真實的設計衝突。

### 3.6 已做的小 wiring / host tests（本階段）

- 本階段**沒有改** `xpu-pipeline` / `xpu-pipeline-integration` / `xpu-cli-runner` 的原始碼（它們都在 `xpu/phase27/snapshot/`；要 patch 可以，但 task 說「不要硬做需要 GPU/large weights 的大改動」；也避免改壞 p27 snapshot 的既有檔案）。本階段的 wiring 是「合入 validated 模組樹 + 補 host build 相容性 + host tests（ctest 20/20、TE run_tests 4/4）」。
- **可以做的安全小改動（Phase 41 起）**：
  - 把 p38 的 2 個 host test 名加進 superbuild CTest（需依 p27 snapshot superbuild 重做 small patch；本階段沒有做）。
  - `xpu-pipeline-integration` 的 `build_and_inject_real_modules` 加「spec 為空則從 CLIConfig 帶 model paths」、給 `run()` 的 Stage A 接 te->encode（CPU host test 可驗）。
  - `xpu-cli-runner` 的 `init()` 若 `use_real_modules` 就建 `SyntheticModelSpec`（model paths、prompt、width/height/length 等）→ `build_and_inject_real_modules`。
  - `HostMux::mux` 接真正的 PCM（AudioVae decode 的輸出）與 Pixels（video VAE decode 的輸出）。

---

## 4. 下一步建議（Phase 41）

1. **首先（P0，CPU 可做）**：把 `xpu_pipeline.cpp` 的 Stage A/B1 接起來（真的叫 `te->encode`、真的分配 latent buffers、真的呼叫 sampler 的 euler_step）；在 host-stub 模式下用「synthetic DiT stub + 真的 TE host 測試」驗資料流；補 `build_and_inject_real_modules` 的 spec 傳遞（CLI model paths）——這不依賴 GPU 也不依賴大 weights，可以用很小的 model 或 synthetic TE 做 unit test。
2. **第二（P0，需要設計）**：VRAM/stage 的分段管理：把 `prepare()` 的「所有模組同時 stage」改成「per-stage stage/release」（TE → DiT → VAE），或讓 TE 的 plan 可以和 DiT 的 plan 共用（重疊）而非相加。目前 p38 TE 24.32 GiB 已近 28 GiB 上限，不可能和其他模組共存。
3. **第三（P0，最大工）**：DiT 模組（IDiT）——可從 xuan `src/models/h3/h3_block.*`/`h3_model.*` 的結構 + ComfyUI MiniMaxH3Model 對照，先做「小 shape 合成 parity」的 host 參考（p10–p13 已有 gold/bench 基礎）→ 再在 B70 做 gated 小 shape → 真 weights parity（注意 p39 的教訓：XMX 要單獨 gated 小 shape、unbuffered stdout、reset 即停）。
4. **第四（P1）**：VideoVaeDecoderXpu adapter + workspace；AudioVaeEncoderXpu adapter；xpu-cli-runner --use-real-modules 的真 spec；fix `HostMux::mux` 的 audio PCM。
5. **第五（P1）**：參加 p38 的 2 個 host test 進 superbuild CTest（重做 patch）；p40 的 4 個 host-build 修復若 owner 同意，之後可把 `phase40/patches` 正式套用到專案樹（本階段只放 `xpu/phase40/`，不 commit）。
6. **第六（P2）**：xpu-xmx-kernels 的 device 實作（only after p39 v3 root-cause 釐清）；xpu-conditioning / elementwise / fusion / bf16-attn / sparse 接進 pipeline 的 IAttention/IFusion 介面；2-pass/CFG 等。
7. **若要重跑 GPU**：先確認 p39 v3 的 root cause 是否已修（NIMNIM 的 unpack blk bug、multi-block bf16、邊界 padding）；在 root cause 釐清前**不要**送 XMX kernel（p39 §8）。本階段沒有 GPU 工作，reset 29 不變。

---

## 5. 限制 / 未覆蓋 / 風險

- 本階段 **CPU-only**；沒有 GPU kernel、沒有 SYCL device queue、沒有真 weights 載入；所有「validated」數字都是引用對應 phase 的結果（p26/30/31/33/34/36/37/38/39），本階段沒有重跑。
- 沒有做 merged snapshot 的 `XPU_BUILD_SYCL=ON` / b70 preset build（只做 host preset）→ merged 的 SYCL host targets（xpu_av_vd 等）編譯相容性待 Phase 41；本階段 av-vd 的 `XPU_AV_VD_USE_ONEDNN` 修復**改變了**預設 oneDNN 路徑（host build 用 OFF；device build 若沒設 `XPU_USE_ONEDNN`/`XPU_AV_VD_USE_ONEDNN` 會失去 oneDNN f32 gemm 路徑 → 效能變慢但語意正確；需在 Phase 41 的 b70 build 明確設 `-DXPU_AV_VD_USE_ONEDNN=ON`）。
- 沒驗 p38 的兩個 host test（見 §2.3）；沒驗 `XPU_PIPELINE_USE_REAL_MODULES=ON` 的 host build。
- `xpu-superbuild/common/sycl/sycl.hpp` 的 patch 在 oneAPI `-fsycl` 路徑下由 `#include_next <sycl/sycl.hpp>` 處理；新加的 `<cmath>` include 會出現在 oneAPI 路徑前面（無害）。
- interface mismatch 列表（§3.5）只是靜態閱讀；多數未編譯驗證。
- `xpu-pipeline` 的 `run()` 在 host stub 模式下把「needs B70/SYCL」視為成功——這種「測試通過」的假象要小心（真正要驗的是 pipeline 真的有輸出）；建議 Phase 41 把測試改為「真的產生輸出或用 fake DiT + 真 TE」。
- 本階段沒有動 `xpu/phase27/snapshot` 與任何 `xpu/phase*` 舊檔（只新增 `xpu/phase40/` 與 `samples/p40_integration_gap/` 與 `XPU_PORT_PHASE40.md`）。

---

## 6. 交付物

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE40.md` | 本報告 |
| `xpu/phase40/work/{xpu-qwen3vl-encoder, xpu-av-vd, xpu-vae-perf-opt, xpu-video-vae-encode, xpu-sparse-attn, xpu-audio-vae-encode}` | 合入的 validated 模組樹（與 p30/31/34/37/39 的樹一致，加上本階段 host-build 修復） |
| `xpu/phase40/work/xpu-longctx/src/sycl_kernels.cpp` | 修 duplicate const 的版本 |
| `xpu/phase40/work/xpu-superbuild-common/sycl/sycl.hpp` | 修 SYCL math/typed USM 的 host stub |
| `xpu/phase40/patches/p40_merged_xpu-*.patch` (6) + `p40_superbuild_common_sycl_stub.patch` + `p40_xpu-longctx_host_dup_const.patch` + `README.md` | 相對 `xpu/phase27/snapshot` 的 `git apply -p1` patches（已驗 apply 後與 work 樹 byte-exact） |
| `samples/p40_integration_gap/logs/` | `logs_configure_host.txt`（configure）、`logs_build_host*.txt`（host build 過程 1–5）、`logs_ctest_host_full.txt`、`ctest_list_host.txt`、`ctest_summary_host.txt`、`logs_te_run_tests.txt`、`p40_b70_state_end.txt` |
| `samples/p40_integration_gap/results/module_inventory.csv` | 29 模組的版本 / validated / host build 對照表 |
| `samples/p40_integration_gap/results/p40_integration_summary.json`、`pipeline_gap_summary.json` | 機器可讀摘要與 pipeline 差距/優先序 |
| B70 `/tmp/xuan-xpu-p40` | **保留**（74 MB，含 snap/ work/ build_host/ logs/）供 owner/Phase 41 核對；Phase 41 可 `rm -rf` 或在確認後清理。 |

**關鍵檔案 md5（本階段修復）**：`xpu-longctx/src/sycl_kernels.cpp` `ccfb9a46f24f07c90a5d6d787971a8a1`、`xpu-superbuild/common/sycl/sycl.hpp` `8f42ba52ccddd8fd6e20159d21244a45`、`xpu-av-vd/src/av_vd_xpu.cpp` `87f2f29a1f079a6679df4c95f6da7813`、`xpu-audio-vae-encode/CMakeLists.txt` `f5ad77c89717016f607c5d6753fc1d38`。

**重現步驟（B70）**：

```bash
# canonical snapshot 來源：repo 的 xpu/phase27/snapshot + xpu/phase40/work（本檔的 6 棵樹）
# B70 上 /tmp/xuan-xpu-p40 已存在（snap + work + build_host）；直接：
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p40/snap/xpu-superbuild
cmake -S . -B build_host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON \
      -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF    # 注意：若沒 source setvars，dnnl 的 TBB find_package 會失敗
make -C build_host -k -j6
ctest --test-dir build_host --output-on-failure        # 20/20
cd /tmp/xuan-xpu-p40/work/xpu-qwen3vl-encoder && OUT=/tmp/xuan-xpu-p40/te_host_tests bash tests/run_tests.sh
# 從 repo 重建：把 xpu/phase27/snapshot 的 29 個模組樹 + superbuild 放到 /tmp/xuan-xpu-p40/snap，
#   再把 xpu/phase40/work/xpu-* 覆蓋到 snap/（同名替換）與 work/，套 p40 patches 到對應樹（若需重建）
```

---

## 7. B70 / 收尾

- **全程沒有開 GPU**：沒有 SYCL device queue、沒有 kernel、沒有 `xpu-smi` 之外的 GPU 觸碰；host build 只是 g++ 編譯。
- **B70 狀態（結束，2026-12-24T02:25Z）**：uptime 1 day 17:45（連續、無 reboot）、GPU Util 0%、GPU Memory Used 228–415 MiB、**reset 29（不變）**、**oops 6（不變）**、**zombie 0**、owner 容器 healthy（open-webui / artex-postgres / artex-docker-socket-proxy）、SSH 正常、host RAM available ~29 GiB。`samples/p40_integration_gap/logs/p40_b70_state_end.txt`。
- **`/tmp/xuan-xpu-p40`**：**保留**（74 MB：snap 3.1 MB + work 1.6 MB + build_host（其餘））供 Phase 41 核對；如要清：`ssh b70 'rm -rf /tmp/xuan-xpu-p40'`。**沒有動 `/tmp/xuan-xpu-p37`、`/tmp/xuan-xpu-p36`、`/tmp/xuan-xpu-p35` 等舊目錄。**
- **沒有 commit**。新增檔案：`XPU_PORT_PHASE40.md`、`xpu/phase40/`、`samples/p40_integration_gap/`。
- **沒有碰**：owner venv、`~/h3-intel`、vendor ComfyUI、系統套件、owner 容器（沒停/重啟）、F16、XMX 實驗、任何 GPU kernel。
