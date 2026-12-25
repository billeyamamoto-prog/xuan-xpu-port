# XPU 第十六階段：外鄉人 xpu-superbuild host 編譯與 host tests（B70，CPU only；item 78）

日期：2026-12-23（UTC）· 執行者：xuan-xpu-port worker（task `task_5bd5b99652ee`，dispatch `ctx_18d75cc08def`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE15.md`；外鄉人交付的 `xpu-superbuild` 與全部 `xpu-*` 模組（cubi `/home/node/.orca/bots/bot-2/`）。
所有結果皆在 **B70 的 CPU** 上：`g++ 13.3.0`、`cmake 3.28.3`、`ninja 1.11.1`（實際用 Unix Makefiles generator）。
**本階段沒有跑任何 GPU kernel**、沒有 `xpu-smi` GPU job、沒有 poweroff/reboot、沒有停/重啟 owner 容器
（`open-webui`、`artex*`、`juice-shop` 全程 healthy、`sudo -n docker ps` / `ss -ltn` 跑前檢查乾淨、GPU 全程 idle）。

> 快照註記：外鄉人仍在其 bot-2 目錄持續更新（協調者已預警）。本階段在 03:55 UTC 把 bot-2 的
> `xpu-superbuild` + 全部 `xpu-*`（含 tarball）整份快照到 B70 `/tmp/xuan-xpu-p16/`，之後所有編修只動這份
> snapshot（bot-2 原目錄未動；我們既有的 `xpu/` 路徑也未改）。快照內 `xpu-*.tar.gz` 即為當時原版；
> `xpu/phase16/patches/` 是相對這些 tarball 的 diff。注意：bot-2 在快照後仍有變動
> （例如 04:16 UTC `xpu-av-vd/include/xpu_av_vd_xpu.hpp`），所以 patch 是對「快照原版」，不是對「現在 bot-2」。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 快照 bot-2 → B70 `/tmp/xuan-xpu-p16`；在 B70 用 `cmake -S xpu-superbuild -B build/host` + `cmake --build build/host` 建置全部 **host** 目標；修掉 CMake configure 阻斷（6 類）與各模組真實 compile/test bug（見 §2）；跑 9 個 host test binary、missing-modules 的 4 個 host CLI、Python 模組 ast.parse + sampler/muxer/tokenizer、以及 `xpu-validation-harness` 的 host 路徑；輸出 patch（25 檔，含 validation-harness）、`samples/p16_superbuild_host/`（REPORT、logs、harness results）。 |
| **建置** | CMake configure **成功**（修 6 類 superbuild/模組 CMakeLists bug：`continue`→`continue()`、`MODULE_*_DIR` 多一層 `../`、`add_subdirectory` 需 binary dir、`//` 註解、`$<CXX_COMPILER_ID:Intel,-fsycl>` genex、cli-runner 把 EXECUTABLE 當 lib link）。逐 target：**29 BUILT / 18 FAILED**。18 個 FAILED 全是需要真正 SYCL 編譯器的 device-kernel 模組（host stub 無法編 `parallel_for`/`nd_item`/`sycl::event`/`local_accessor`/`__sycl_inline__` 等）；它們在 module_config 就是 `NEEDS_B70=TRUE`。 |
| **host tests** | **9/9 test binaries PASS**：`xpu_cli_runner_test` 53/53、`xpu_conditioning_test` 11/11、`xpu_controlnet_test` 35/35、`xpu_elementwise_test` 23/23、`xpu_pipeline_integration_test` 41/41、`xpu_preprocess_test` 40/40、`test_stage_runtime` 45/45、`test_vmm_staging_allocator` 94/94、`xpu_xmx_kernels_test` 14/14 → 合計 **356 checks passed, 0 failed**。 |
| **CLI / Python** | 4 個 missing-modules host CLI 全部 built；smoke：`sample_schedule`（sigma 表）OK、`muxer`（有/無音訊 → MP4，ffprobe ok）OK（修好 CLI 參數反轉）、`tokenize`（byte-level BPE ids）OK、`convert_weights` usage OK。Python 14 個 `python/*.py` 全部 ast.parse OK；python sampler self-test OK；python muxer（有/無音訊）OK（修好 arg 解析）；python tokenizer 需 GPT-2 byte-mapped vocab（harness 的 synthetic_vocab 是玩具 → `KeyError`，預期）。 |
| **validation harness** | 修掉其 `env_values.get("compiler_host", default)` 會回 `None` 的 crash（改 `or` fallback）後可跑；報告：PASS 1 / FAIL 15 / SKIP 12。**它是 standalone per-module 建置模型**（`cmake -S <mod>` 或裸 `g++ test src/*.cpp`，沒有 superbuild 的 include/target 關係），因此 FAIL 多屬模型差異，不是 superbuild 結果；本階段以 superbuild 表為準。 |
| **沒碰 GPU** | 沒呼叫任何 GPU kernel、沒動 owner venv/`~/h3-intel`/系統套件、沒 commit。B70 `/tmp/xuan-xpu-p16` 保留給協調者核對（可刪）。 |
| **仍然失敗/未覆蓋** | SYCL device-kernel 18 targets 需 `icpx -fsycl` + `XPU_BUILD_SYCL=ON`（B70）；av-vd、video-vae-encode、qwen3vl-encoder、audio-vae-encode、lora-upscale 等 weights/gold parity 需 B70+weights+gold；python tokenizer 需公開 Qwen vocab/merges（`/home/imbelliz/h3-intel` 只找到 sd1_tokenizer，沒有 Qwen vocab）；harness standalone 路徑對多數模組不適用。 |

**一句話**：xpu-superbuild 的 **host** 路徑先前從沒編過；經約 60 處修正（含 superbuild CMake、共享 SYCL stub 的 `__hip_bfloat16` 型別衝突、多個模組真實 bug 與不正確的測試期望），B70 上 29 個 host target 可建置、9/9 host test binaries 全過（356 checks）、4 個 missing-modules CLI 可跑；剩下 18 個 target 是真正的 SYCL device-kernel 模組，需 `icpx -fsycl`（Phase 17）。

---

## 1. 背景與本階段目標（item 78）

外鄉人交付 `xpu-superbuild`（統一 CMake superbuild、`build_all.sh`/`test_all.sh`、host/b70 presets、
`cmake/module_config.cmake`、共享 `common/sycl/sycl.hpp` 與 `common/sycl_compat.hpp` host stub、
`modules/module_index.md`）以及 20+ 個 standalone `xpu-*` 模組。先前只有 Phase 14/15 以各自 driver 驗過
`xpu-av-vd` 等少數模組；其餘模組從未被編譯/測試。本階段只做 **host（CPU）**：快照 → 建置 → 修 → 測 →
回報；不碰 GPU、不動 owner、不改 bot-2 原目錄、不改既有 `xpu/`、不 commit。

### 1.1 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase16/patches/p16_<module>.patch`（25 檔 + README） | 相對 snapshot tarball 的 unified diff（`a/`/`b/` prefix，`patch -p1` 套於 snapshot root），每模組一檔 |
| `xpu/phase16/patches/README.md` | patch 對照表（每個 patch 修什麼） |
| `xpu/phase16/snapshot/` | 修正後的 snapshot（`/tmp/xuan-xpu-p16` 去掉 build/log 的複本） |
| `samples/p16_superbuild_host/REPORT.md` | 結果摘要報告 |
| `samples/p16_superbuild_host/logs/target_status.txt` | 逐 target BUILT/FAILED |
| `samples/p16_superbuild_host/logs/host_test_outputs.txt` | 9 個 host test binary 的完整輸出 |
| `samples/p16_superbuild_host/logs/python_tool_results.txt` | ast.parse、python/C++ CLI smoke 結果 |
| `samples/p16_superbuild_host/results/final_build_all.log` | `cmake --build build/host` 全 log |
| `samples/p16_superbuild_host/results/harness_results/` | `harness_core.py --root <snapshot> --build host --test host` 的 `REPORT.md`/`results.json`/logs |
| `XPU_PORT_PHASE16.md` | 本報告 |

B70 臨時工作：`/tmp/xuan-xpu-p16/{xpu-*,xpu-superbuild,harness_results,*.log,target_status.txt,chronous…}`；
`build/host` 與 `build/asan`（ASAN 用來找 tokenizer heap-buffer-overflow）留在 B70 給協調者核對。

### 1.2 契約/安全規則（本階段遵守）

- 只用 CPU；`g++`/`cmake`；沒有 `icpx`、沒有 dnnl link；沒有 GPU kernel、沒有 `xpu-smi`；
- 跑前檢查 `sudo -n docker ps`（容器 healthy）、`ss -ltn`；不動 owner 容器、不 poweroff/reboot；
- B70 上只動 `/tmp/xuan-xpu-p16`（不改 bot-2、不改 `/home/imbelliz/h3-intel`、不改 owner venv）；
- 工作樹只新增 `xpu/phase16/`、`samples/p16_superbuild_host/`、`XPU_PORT_PHASE16.md`，不 commit；
- 快照後 bot-2 仍會被外鄉人更新，所有 patch 以 snapshot tarball 為基準。

---

## 2. 建置與修正

### 2.1 快照（B70 `/tmp/xuan-xpu-p16`）

```bash
# cubi (workspace host) → B70
cd /home/node/.orca/bots/bot-2
tar cf - xpu-superbuild xpu-* 2>/dev/null | ssh b70 'cd /tmp/xuan-xpu-p16 && tar xf -'
# 28 個 xpu-* 目錄 + 對應 tarball + reply/audit md；~3.8 MB；共 75 entries
```

快照含 `xpu-superbuild`（比 tarball 新：含 `cmake/`、`common/`、`modules/` 等 11 個檔，tarball 只有 18 條路徑/9 檔；
以最新/完整的目錄為準）與所有模組目錄；tarball 留作「原版」基準。驗證：解開 tarball 與 snapshot 目錄比對，
差異只有本次的修正檔（或原本在 bot-2 目錄裡、tarball 沒有的小檔，如 `xpu-elementwise/include/sycl_compat.hpp`）。

### 2.2 建置命令（B70，host）

```bash
cd /tmp/xuan-xpu-p16/xpu-superbuild
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release   # preset host 的等價（Unix Makefiles, g++）
cmake --build build/host -j 8                           # 全部 host targets（"all" 會含 SYCL-only 模組 → 首錯停）
# 逐 target 狀態：
for t in ...; do cmake --build build/host --target $t -j 8; done   # → logs/target_status.txt
```

`build_all.sh host` / `test_all.sh host` 的流程與 `cmake --preset host` 等價；本階段直接用 `cmake -S/-B`
（preset 檔的 `make` generator 與 jobs 無關緊要）。`test_all.sh` 只跑 `ctest` + ast.parse，但 superbuild 沒有
註冊 `add_test()`（模組 CMakeLists 只 add_executable），所以沒有 `ctest` 測試清單；本階段直接跑 9 個 test binary。

### 2.3 CMake configure 阻斷（已修，全部在 snapshot）

| # | 問題（首次出現的訊息） | 修正 |
|---|---|---|
| C1 | `CMakeLists.txt:82 Parse error. Expected "(", got newline` | CMake 3.28 把 `continue  # comment` 的註解當成 `continue` 的參數 → 要寫 `continue()`；改成 `continue()  # handled below…` |
| C2 | 模組全部解析到 `/tmp/xpu-*`（少一層） | `cmake/module_config.cmake` 的 `MODULE_*_DIR` 是 `"../xpu-…"`，但函式以 `${CMAKE_SOURCE_DIR}/..`（= bot root）為 BASE_DIR → 應是 `"xpu-…"`（27 個 DIR 全改）。另 CMake 3.28 的 `get_filename_component(... ABSOLUTE BASE_DIR <結尾 ..>)` 不會先正規化 → 先把 bot root `ABSOLUTE` 正規化再當 BASE_DIR |
| C3 | `add_subdirectory not given a binary directory … not a subdirectory of xpu-superbuild` | 對 out-of-tree source 需明給 binary dir → `add_subdirectory(${mod_abs_dir} ${CMAKE_CURRENT_BINARY_DIR}/${mod})` |
| C4 | `Parse error. Expected a command name, got "//"`（xpu-video-vae-encode/CMakeLists.txt:38） | 8 個模組的 `CMakeLists.txt` 有 `//` 註解行（CMake 不認）→ 改 `#`：xpu-conditioning、xpu-qwen3vl-encoder、xpu-xmx-kernels、xpu-pipeline-integration、xpu-video-vae-encode、xpu-av-vd、xpu-cross-attn-grounding、xpu-audio-vae-encode |
| C5 | `Error evaluating generator expression: $<CXX_COMPILER_ID:Intel,-fsycl>` | 逗號被當第二參數 → `$<$<CXX_COMPILER_ID:Intel>:-fsycl>`（xpu-longctx、xpu-lora-upscale、xpu-video-vae-encode、xpu-av-vd、xpu-fusion） |
| C6 | `Target "xpu_cli_runner" of type EXECUTABLE may not be linked into another target` | 加 `xpu_cli_runner_host` STATIC（cli_runner.cpp），executable 只留 main.cpp 並 link host lib；test link host lib |
| C7 | `conflicting declaration 'using __hip_bfloat16 = uint16_t'` | 共享 stub（`common/sycl/sycl.hpp`、`common/sycl_compat.hpp`）的 `__hip_bfloat16` 與模組 bf16 header 的 `struct __hip_bfloat16{uint16_t bits;}` 衝突 → stub 改為同一 struct 慣例（含 `uint16_t`/`float` 的 explicit ctor 與 `explicit operator float()`），以 `__hip_bfloat16__` 巨集守衛；模組 bf16 headers（bf16_rne.hpp / bf16_compat.hpp / xmx_compat.hpp）也在自己的 struct 後 `#define __hip_bfloat16__ 1` |
| C8 | `'sycl' has not been declared`（xpu-xmx-kernels/include/xmx_compat.hpp:75） | `__has_include(<sycl/sycl.hpp>)` 為真時它跳過自己的 `sycl::queue` forward decl 卻沒 `#include` → 改成 include `<sycl/sycl.hpp>`（host 是 superbuild stub、B70 是真 oneAPI），否則才用最小宣告 |
| C9 | `hipStream_t has not been declared`（xpu-lora-upscale） | AMD HIP 殘留 → `queue& stream`（SYCL；host skeleton 未用到） |
| C10 | link 不到 `VmmStagingAllocator` / `xpu_pipeline` 等 | 在模組 CMakeLists 加 `if(TARGET …)` 守衛的相依 link：xpu-pipeline → vmm；xpu-te-vae-stage-runtime → vmm；xpu-pipeline-integration → pipeline/missing-modules/conditioning/preprocess/elementwise；xpu-cli-runner → 同上+pipeline-integration；xpu-missing-modules 新增 `xpu_missing_modules_host` STATIC（原本只有 4 個 executable），executables 也 link 它 |

configure 最後 OK；再來是各模組的 compile/test bug（真實 delivered bug，從未編譯過）。

### 2.4 模組 source / test 修正（真實 bug；詳 `xpu/phase16/patches/`）

僅列摘要，逐項見 patch 與 `samples/p16_superbuild_host/REPORT.md`：

| 模組 | 主要 bug → 修 |
|---|---|
| **xpu-conditioning** | `SafetensorsView` 無 default ctor（copy 被 delete + 有 dtor）→ `= default`；變數名 `or`（C++ alternative token）→ `orow`；`sycl::queue{}` rvalue 綁 `queue&` → 區域 lvalue；local `W` 遮蔽參數 → `wp_w/wp_b`；host reference 函式（`gemm_*_bf16_out`、`rmsnorm_bf16`）在 anon namespace 且 header 沒宣告 → 移出並宣告；`bf16_to_f32_portable(uint16_t)` overload；測試：`f32_to_bfloat16_portable` typos、bf16 RNE 期望錯誤（0.5/1.5/2.5/3.5 在 bf16 是精確可表示）、reference 用未 round 的 f32、`reinterpret_cast<const float*>` 比較 → `to_f32` |
| **xpu-elementwise** | 只在測試（同型別/語意：bf16 期望、`to_f32` 比較、bf16-rounded reference、lvalue queue） |
| **xpu-preprocess** | `out.packed.seq_len` 已不存在（PackedLayout）→ 由 `position_ids.size()` 推；`img_pos`/`audio_pos` off-by-one；malformed prompt tag（`<Picture >`、缺 `>`）原本默默跳過 → 回 error（對齊 xuan `validate_h3_multimodal_prompt_tags`）；測試：`using std::string` + `<string>`、錯誤期望（Max short-edge 2048 對齊：3872×2048；x32 nearest align；5 frames → latent_t=2；4 presentation items；err.clear） |
| **xpu-vmm-staging-allocator** | `PinnedStaging()` 只有宣告沒有定義 → 補定義；test CMake 重複編 `src/*.cpp`（又 link lib）→ 拿掉重複 source；測試用未對齊 stack buffer 但 arena 對「絕對位址」對齊（同 xuan StaticArena，device base 256-aligned）→ `alignas(256)`；修正期望（DESIGN 2.1：bump+alignment padding，無 size-class rounding；`check_memory_budget` headroom 期望） |
| **xpu-te-vae-stage-runtime** | `StageContext` ctor/alloc_activations/used/remaining 在 header inline 又 cpp 重定義 → 移除 cpp 重複；lambda view_ptr 型別 `__hip_bfloat16**` → `const __hip_bfloat16**`；`std::vector<const std::vector<const float*>>`（const value_type 不合法）→ `std::vector<std::vector<const float*>>`；staged `norm1_b`（簽名沒有、ViT3D RMSNorm 也無 bias）→ 移除；`dtype_size`/`tensor_nbytes` 移出 anon namespace + header 宣告；測試：qwen3vl 呼叫缺 1 組 (qw,qs)、video-VAE-encoder 少 2 個 nullptr、OOM 邊界（256-byte rounding：50→256 剛好填滿） |
| **xpu-pipeline** | `is_prepared()` inline 參照不存在的 `prepared_` → 宣告 + cpp 定義（`impl_ && impl_->prepared`）；`VmmStagingAllocator`/`VmmArenaConfig`/`check_memory_budget` 未限定 → using；`Pipeline(Pipeline&&)`/move-assign 宣告與 cpp 的 noexcept 不符；`im.te->encode(prompt, token_ids, err)`（那是 ITokenizer 簽名）→ `im.tok->encode(...)`；`(void)pass2_steps` → `im.cfg.pass2_steps`；`ITextEncoder` 缺 `plan_device_bytes`（其他 interface 都有）→ 加宣告 + `TextEncoderStub` 實作；tokenizer 未載入（無 vocab）時 fallback 成 per-byte ids，讓 host-stub orchestration 仍能走到 device boundary |
| **xpu-pipeline-integration** | `"xpu_pipeline/module_interfaces.hpp"`、`"xpu_pipeline_integration/pipeline_integration.hpp"`（帶目錄前綴但 include dir 是平的）→ 扁平 include；using `Pipeline/PipelineConfig/PipelineResult`；`SyntheticModelSpec` 缺 `pass2_*`、`prompt`、`ref_images/videos/audios`；`build_conditioning_inputs` 參數名被註解 + 缺 preprocess usings；raw-string `R"(…)"` 含 `)"` → `R"J(…)J"`；缺 `<fstream>`；`err` 同時當指標與 string；tokenizer 路徑（接受目錄或 vocab+merges 檔案，新增 `HostTokenizer::load_files`）；`HostTokenizer::Impl`/`HostSampler::Impl` 從沒被建立（`impl_` nullptr → **segfault**）→ cpp 使用者定義 ctor `make_unique<Impl>()`；測試 vocab 要覆蓋 prompt 字元、`err.clear()` |
| **xpu-missing-modules** | tokenizer：`add_special_tokens` 欄位（在 config）→ 成員 `add_special_tokens_` 於 `load()` 設定；`flush_word` lambda 回 void/bool 不一致 → `-> bool`；GPT-2 byte map 只產 ~191 chars、卻索引 `bm_.bs[0..255]` → **ASAN heap-buffer-overflow**，改成正確 256-entry 映射、`ByteMap` 改 per-byte UTF-8 字串 + 反向 map（code point ≥0x100 不是單 byte）、decode 重寫；sampler：`build_simple_sigmas` 未定義 → `simple_scheduler_from_table`，`build_schedule` 的 `sigmas_v` 改 in/out（支援 explicit schedule）；muxer：缺 `<fcntl.h>`、`have_audio` vs `have_audio_tmp`；weight_converter：`STensor` 是 private nested class 卻在 namespace scope 用 → 移到 namespace scope、加 `json_escape(const string&)` 回傳 string、`*err <<` → `*err =`；CMake standard 17→20（`std::bit_cast`）；`tools/muxer_main.cpp` CLI 參數反轉（看 `argv[argi+1]` 是否 `.mp4` 卻拿 `argv[argi]` 當 out）→ 修 |
| **xpu-cli-runner** | include 前綴 → 扁平；`CLIRunner::run_cli_main` 宣告成 free function 但 main.cpp 用 `CLIRunner::run_cli_main` → 加 public static member；`CLIRunner::now_ms()` 只有 anon namespace 的 free function → 定義 member；link 相依模組；測試：`parse_cli(6, …)` 但 argv 有 7 元素 → 7、`--1088p` 高度期望 1080→1088、frame snap 期望 249→260（249 不是 17k+5）、`<cmath>` |
| **xpu-controlnet** | `pcfg` typo → `pcfg_`；`inject_into_packed_layout` 透過 `const&` 寫 `resolved.cond_segment_index` → 改非 const 參數；測試：`<algorithm>`、small-image x32 nearest align 96、segment kind 欄位索引 |
| **xpu-xmx-kernels** | 測試：`sycl::queue{}` lvalues、`out_W`→`oW`、bf16 期望、bf16 references、`to_f32` 比較（xmx_compat sycl include 修於 C8） |
| **xpu-lora-upscale** | `STensor` 用 `unordered_map`（vector 上用了 map API）、`dtype_code`/`dtype_size` forward decl、`SafetensorsView` default ctor、`pstr(s, i+1, …)` rvalue → temp、`is_probed_and_ready`/`upscale_needed` 在 header inline 又 cpp 重定義 → 移除重複、`estimate_vram_budget` 回傳型別 `UpscalerVramBudget`（header/DESIGN）且 `return b;` |
| **xpu-validation-harness** | `env_values.get("compiler_host", default)` 因 key 存在但值為 `None` 而回 `None` → 造成 `subprocess` TypeError crash；compiler_host / compiler_sycl / python3 改 `or` fallback |

### 2.5 `xpu-superbuild` host 目標逐項結果（`logs/target_status.txt`）

**BUILT（29）**：`xpu_vmm_staging_allocator_host`、`xpu_te_vae_stage_runtime_host`、
`xpu_conditioning_host`/`_test`、`xpu_elementwise_host`/`_test`、`xpu_preprocess_host`/`_test`、
`xpu_pipeline`、`xpu_pipeline_integration_host`/`_test`、`xpu_cli_runner`/`_host`/`_test`、
`xpu_controlnet_host`/`_test`、`xpu_lora_upscale`、`xpu_missing_modules_host`、`xpu_xmx_kernels_host`/`_test`、
`test_stage_runtime`、`test_vmm_staging_allocator`、`tokenize`、`sample_schedule`、`muxer`、`convert_weights`、
`xpu_validation_harness_python`、`xpu_comfyui_gold_probe_python`、`xpu_addguide_multiref_python`。

**FAILED（18，全部是 SYCL device-kernel 模組；需 `icpx -fsycl` + `XPU_BUILD_SYCL=ON`）**：
`xpu_av_vd`、`xpu_video_vae_encode`、`xpu_longctx`、`xpu_fusion`、`xpu_qwen3vl_encoder_host`、
`xpu_audio_vae_encode_host`/`_test`、`xpu_bf16_attn_host`、`xpu_sparse_attn_host`、`xpu_addguide_multiref_host`、
`xpu_cross_attn_grounding_host`/`_test`、`xpu_addguide_reinject_sycl_kernels_host`/`_test`、
`xpu_lora_upscale_sycl_kernels_host`/`_test`、`xpu_conditioning_elementwise_sycl_kernels_host`/`_test`。

根因：這些 source 用真正 SYCL device 語法（`q.parallel_for`、`sycl::handler`、`nd_item<1>`、`sycl::event`、
`local_accessor`、`__global`、`__sycl_inline__`…），superbuild 的 host stub（`common/sycl/sycl.hpp`、
`common/sycl_compat.hpp`）只有 `sycl::queue`（memcpy/wait）、`malloc_device/host/free` 與 host bf16 型別；
module_config 對這些模組就是 `NEEDS_B70=TRUE`。這不是「修 code 就能 host 過」的類別（Phase 15 已用
`icpx -fsycl` 的獨立 driver 驗過 av-vd）。

### 2.6 host test binaries（9/9 PASS，356 checks）

| binary | checks | 註 |
|---|---|---|
| `xpu_cli_runner_test` | 53 / 0 fail | CLI parse、frame snap、VRAM budget、runner init/run（host stub 到 device boundary）、timeout |
| `xpu_conditioning_test` | 11 / 0 fail | bf16 RNE（含 tie-to-even：1+2^-8→0x3F80；1+2^-7+2^-8→0x3F82）、GEMM、RMSNorm、QK RoPE、condition_proj（relL2 0.0） |
| `xpu_controlnet_test` | 35 / 0 fail | hint size、resolve_hint、inject_into_packed_layout（segments [0,7200,kind=1,0]、pos=21600、img_pos=7200）等 |
| `xpu_elementwise_test` | 23 / 0 fail | bf16 RNE、RMSNorm、QK RoPE、SwiGLU、residual、gated residual、GEMM（relL2 0.0） |
| `xpu_pipeline_integration_test` | 41 / 0 fail | tokenizer/sampler/preprocess/conditioning/elementwise + orchestration：configure→inject→prepare→**run 到 HostDiT::forward_step「needs B70/SYCL」**（預期的 host 邊界）→release |
| `xpu_preprocess_test` | 40 / 0 fail | ref image/video size、音訊 pad/trim、prompt tags（含 malformed→err）、resolve_multimodal_refs（4 presentation items）、build_packed_layout（kind 0/1/4、target update=1） |
| `test_stage_runtime` | 45 / 0 fail | dtype_size/tensor_nbytes、StageContext、PinnedStaging、stage_weights、4 個 stage_* validation（含 VMM sub-alloc） |
| `test_vmm_staging_allocator` | 94 / 0 fail | VmmArena bump/align、mark/reset、scope guard、PinnedStaging、budget tracker、VmmStagingAllocator、check_memory_budget |
| `xpu_xmx_kernels_test` | 14 / 0 fail | bf16 RNE、conv3d/conv1d/linear/snake（relL2 < 1e-3） |

### 2.7 missing-modules host CLI 與 Python

- C++ CLI（`build/host/xpu_missing_modules/`）：`sample_schedule 10 1.0 12.0 3.0` → sigma 表（step、sigma_v/a…）OK；
  `muxer`（無音訊 → 1615 B mp4；有音訊 → 3114 B mp4）OK（修好參數解析後）；`tokenize <vocab> <merges> "a b"` →
  `0 2 1` OK；`convert_weights` usage OK（未跑真 safetensors）。
- Python：14 個 `python/*.py` ast.parse 全 OK；`sampler.py 10 1.0 12.0 3.0` OK；`muxer.py`（有/無音訊）OK
  （修好參數解析後，ffprobe duration 0.1667）；`tokenizer.py` 對 harness 的 synthetic_vocab → `KeyError: 'ă'`
  （fixture 不是 GPT-2 byte-mapped；預期）。
- `xpu-validation-harness`（`python/harness_core.py --root /tmp/xuan-xpu-p16 --build host --test host --out ...`）：
  修 crash（`compiler_host` None fallback）後跑完：**PASS 1 / FAIL 15 / SKIP 12**。它的 build 是
  standalone（`cmake -S <mod>` 或裸 `g++ test src/*.cpp`，沒有 superbuild include dirs/target 關係），
  所以多數 FAIL；SKIP 是 `needs_b70`/`needs_weights`/`needs_gold`/`no_sycl` 等。報告與 logs 見
  `samples/p16_superbuild_host/results/harness_results/`。

---

## 3. 限制 / 仍然失敗 / 未覆蓋

- **SYCL device-kernel 模組（18 host targets）**：需 `icpx -fsycl`（`XPU_BUILD_SYCL=ON`）於 B70；host stub 無法
  編 `parallel_for`/`nd_item`/`sycl::event`/`local_accessor`/`__sycl_inline__`。含 av-vd、video-vae-encode、
  longctx、fusion、qwen3vl-encoder、audio-vae-encode、bf16-attn、sparse-attn、addguide-multiref、
  cross-attn-grounding、addguide-reinject、lora-upscale-sycl-kernels、conditioning-elementwise-sycl-kernels。
  它們的 device/parity 測試需 B70 + weights + gold（本階段沒跑）。
- **weights/gold**：av-vd、video-vae-encode、qwen3vl-encoder、audio-vae-encode、lora-upscale、comfyui-gold-probe
  需公開 weights / ComfyUI gold；本階段只到 host 建置/host 測試。
- **Python tokenizer** 沒有真正的 Qwen vocab/merges（`/home/imbelliz/h3-intel` 只看到 `vendor/ComfyUI/comfy/sd1_tokenizer`）；
  harness 的 `synthetic_vocab.json` 是玩具、非 GPT-2 byte-mapped → KeyError。需公開 Qwen3-VL vocab。
- `harness_core.py` 的 standalone 建置模型對多數模組不適用（沒有 superbuild 的 include/target/links）；
  本階段把它的結果當參考資訊，superbuild 表為準。
- superbuild 沒有註冊 `add_test()`（`ctest` 無測試清單）；`test_all.sh host` 也只做 `ctest` + ast.parse；
  本階段改為直接執行 9 個 test binary。
- 沒跑 `convert_weights`（safetensors → tiled）對真 checkpoint（需 weights；host reference 未驗 round-trip）。
- bot-2 在快照後有變動：patch 是對 snapshot tarball；若要把修補回饋，需先重同步並重新 diff（勿改 bot-2 原目錄）。

---

## 4. 下一步（Phase 17 建議）

1. **B70 SYCL 建置**：`source /opt/intel/oneapi/setvars.sh && cmake --preset b70 && cmake --build build/b70`
   （`icpx -fsycl`；`XPU_BUILD_SYCL=ON`）驗證 18 個 SYCL 模組的 host/SYCL targets；套用同樣的 patch 到 snapshot
   （genex、`SYCL::sycl` link、`-fsycl` flags 需再看）。
2. **GPU parity（單 process/單 handle、≤98,304 work-items/launch、VRAM<24 GB）**：av-vd（audio/video VAE，
   Phase 15 已用獨立 driver 驗過 decode/encode/tile）、video-vae-encode、qwen3vl-encoder、audio-vae-encode、
   lora-upscale（Stage C）、bf16-attn / sparse-attn / cross-attn-grounding / addguide-reinject / lora-upscale-sycl-kernels /
   conditioning-elementwise-sycl-kernels（vs ComfyUI gold）。
3. **CI 閘門**：把這 29 個 host target + 9 個 test binary 當 host-only regression gate（目前全綠）；
   可在 superbuild 增加 `add_test()`/`ctest` 清單。
4. **回饋外鄉人**：把 patch 清單與 snapshot 交回去；bot-2 已更新，要重新同步再 diff（不可直接覆寫 bot-2）。
5. Python：補公開 Qwen vocab/merges fixture（tokenizer 測試）；修 harness 的 standalone 建置路徑或讓它走 superbuild；
   跑 `convert_weights` round-trip（需 safetensors weights）。

---

## 5. 重現（B70；本階段所有指令）

```bash
# 0) 安全檢查（只讀）
ssh b70 'sudo -n docker ps; ss -ltn; uptime'

# 1) 快照（cubi → B70）——已完成於 /tmp/xuan-xpu-p16
cd /home/node/.orca/bots/bot-2 && tar cf - xpu-superbuild xpu-* | ssh b70 'cd /tmp/xuan-xpu-p16 && tar xf -'

# 2) 套用 patch（在 snapshot root；本階段是在 B70 直接修，patch 為事後 diff）
cd /tmp/xuan-xpu-p16 && for p in /path/to/xpu/phase16/patches/p16_*.patch; do patch -p1 < "$p"; done

# 3) configure + build（逐 target 才有全部狀態）
cd xpu-superbuild && cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release
for t in $(cmake --build build/host --target help | sed -n 's/^\.\.\. //p' | grep -v '\.o$\|/fast$\|^all$\|^clean$\|^depend$\|^edit_cache$\|^install\|^list_install\|^rebuild_cache$'); do
  cmake --build build/host --target "$t" -j 8 >/dev/null 2>&1 && echo "BUILT $t" || echo "FAILED $t"
done

# 4) host tests
cd build/host && ./xpu_conditioning/xpu_conditioning_test && ./xpu_elementwise/xpu_elementwise_test && \
  ./xpu_preprocess/xpu_preprocess_test && ./xpu_controlnet/xpu_controlnet_test && \
  ./xpu_cli_runner/xpu_cli_runner_test && ./xpu_pipeline_integration/xpu_pipeline_integration_test && \
  ./xpu_te_vae_stage_runtime/test_stage_runtime && ./xpu_vmm_staging_allocator/test_vmm_staging_allocator && \
  ./xpu_xmx_kernels/xpu_xmx_kernels_test

# 5) harness（standalone；修過 compiler None fallback）
cd /tmp/xuan-xpu-p16/xpu-validation-harness && \
  python3 python/harness_core.py --root /tmp/xuan-xpu-p16 --build host --test host --out /tmp/xuan-xpu-p16/harness_results
```

---

## 6. 參考

- `samples/p16_superbuild_host/REPORT.md`（完整結果表）、`samples/p16_superbuild_host/logs/`、`results/`。
- `xpu/phase16/patches/README.md`（patch 對照）、`xpu/phase16/snapshot/`（修正後 snapshot）。
- 外鄉人：`xpu-superbuild_reply.md`、`xpu-vmm-staging-allocator_reply.md`、`missing_modules_reply.md`（bot-2）。
- xuan 對照：`src/models/h3/h3_full_modes_plan.cpp`（`compute_h3_ref_image_size`、`align_h3_canvas_dim`、
  `validate_h3_multimodal_prompt_tags`、`resolve_h3_multimodal_refs`）、`src/runtime/arena.cpp`（`StaticArena`）。
- 前階段：`XPU_PORT_PHASE14.md`、`XPU_PORT_PHASE15.md`（av-vd 的 `icpx` 驗證與 parity）。
