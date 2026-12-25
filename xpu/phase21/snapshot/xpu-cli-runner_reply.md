收到 handoff msg_e3782e0f62e3。standalone CLI / end-to-end runner（xpu-cli-runner）已設計並盡量實作，交付物如下：

────────────────────────────────────────
1) 新模組 xpu-cli-runner（獨立目錄，不改現有 xpu/ 路徑）
────────────────────────────────────────

- `include/cli_runner.hpp`：`CLIConfig`（全部 CLI 參數）+` CLIRunner`（init/run/cleanup，擁有 `xpu_pipeline::Pipeline`）
- `src/cli_runner.cpp`：CLI 參數解析（`--model-dir`/`--prompt`/`--ref-image`/`--ref-video`/`--ref-audio`/`--ref-image-size`/`--addguide-frame-idx`/`--addguide-audio-guide`/`--controlnet-hint`/`--controlnet-scale`/`--width`/`--height`/`--frames`/`--seed`/`--steps`/`--sampler`/`--res-multistep`/`--two-pass`/`--1088p`/`--allow-fallback`/`--output`/`--audio-output`/`--use-real-modules`/`--no-fusion`/`--no-longctx`/`--no-timings`/`--no-vram`/`--no-errors`/`--timeout`/`--help`）、runner 實作（configure→注入模組→prepare→run→release，per-stage timing、VRAM estimate、timeout、resource cleanup）
- `src/main.cpp`：入口點 `CLIRunner::run_cli_main(argc, argv)`
- `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`
- `tests/test_cli_runner.cpp`：host 單元測試（CLI 解析、frame snapping 17k+5、VRAM estimate、runner init/run/cleanup host stub、timeout 不 crash）
- 依賴 `xpu-pipeline-integration`（item 46）的 `build_and_inject_host_modules()` / `run_integration()`，複用項目 33/35/40/42/44 的 tokenizer/sampler/mux/conditioning/preprocess/elementwise

────────────────────────────────────────
2) 兩種執行模式
────────────────────────────────────

- **Host stub mode（預設，`-DXPU_CLI_USE_REAL_MODULES=OFF`）**：純 host C++20，無 GPU/DPC++ 即可編譯運行。TE/DiT/VAE/attention/fusion 為 host stub，裝置呼叫回傳 "needs B70/SYCL"；orchestration flow（configure→prepare→run→release）驗證到裝置邊界即視為 host 通過。
- **B70 real module mode（`-DXPU_CLI_USE_REAL_MODULES=ON` + `--use-real-modules`）**：綁定 `sycl::queue`，注入 P3 real-module 適配器（`HostTextEncoderAdapter`/`HostAudioVaeAdapter`/`HostVideoVaeAdapter`，項目 17/23/27），`pipeline.bind_queue()` 串接 VMM/pinned-staging 緩衝區分配（P1 項目 60 模式）。裝置模組 probe/plan 可在 host 運行；encode/decode 需 B70/SYCL。

────────────────────────────────────────
3) 錯誤處理 / 逾時 / 資源清理 / 日誌
────────────────────────────────────────

- 每個 pipeline 步驟回傳 `bool` + `std::string* err`，錯誤傳播到 `CLIResult.error`，失敗時 stderr 印出。
- Host stub 錯誤（"needs B70/SYCL"）視為 partial success（orchestration flow 已驗證）。
- `--timeout SEC`：以 `std::thread` 執行 `pipeline.run()`，逾時則 detach 執行緒並回傳 timeout 錯誤；`~CLIRunner()`/`cleanup()` 呼叫 `pipeline_->release()` 釋放所有模組與裝置緩衝區。
- VRAM：`PipelineConfig.vram_budget_mib`（預設 32768 MiB，B70 32 GB），`estimate_vram_mib()` host-side 估算，避免 overcommit；VMM arena 遵循項目 60 plan/allocate/release 模式。
- 日誌：`[timings]`（per-stage wall time：A configure / B1 prepare / C run / B2 two-pass / D mux）、`[vram]`（budget/peak_est）、`[error]`（錯誤細節）。

────────────────────────────────────────
4) 參數對照（需求對應）
────────────────────────────────────────

| 需求 | CLI 參數 |
|------|----------|
| 模型/weights 目錄 | `--model-dir` |
| prompt / negative prompt | `--prompt` / `--negative-prompt` |
| 參考圖片/影片/音訊 + ref_image_size | `--ref-image` / `--ref-video` / `--ref-audio` / `--ref-image-size match\|max` |
| AddGuide frame_idx / audio guide | `--addguide-frame-idx` / `--addguide-audio-guide` |
| ControlNet hint / scale | `--controlnet-hint` / `--controlnet-scale` |
| frames / resolution / seed | `--frames` / `--width` / `--height` / `--seed` |
| sampler steps / Euler / res_multistep | `--steps` / `--sampler euler` / `--res-multistep` |
| two-pass / 1088p | `--two-pass` / `--1088p` |
| fallback 開關 | `--allow-fallback` |
| 輸出 mp4 / wav | `--output` / `--audio-output` |
| 列印 timings / VRAM / errors | `--no-timings` / `--no-vram` / `--no-errors`（預設皆列印） |

────────────────────────────────────────
5) xpu-superbuild 整合
────────────────────────────────────────

- `cmake/module_config.cmake`：新增 `MODULE_xpu_cli_runner_*`（HAS_CMAKE=TRUE, BUILD=host, TEST=host, NEEDS_FFMPEG=TRUE），加入 `XPU_SUPERBUILD_MODULES` 有序清單（在 `xpu_pipeline_integration` 之後）。
- `modules/module_index.md`：模組表新增 `xpu-cli-runner` 列（host-testable，host stub mode 可完整運行）；API 表面新增 `xpu_cli_runner` namespace 記錄。
- `xpu-superbuild.tar.gz` 已重新打包。

────────────────────────────────────────
6) Tarballs
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-cli-runner.tar.gz`（新模組全檔）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（含 module_config / module_index 更新）

────────────────────────────────────────
7) 測試與驗證（此環境無編譯器 / B70，未實際編譯）
────────────────────────────────────────

- 所有新增/修改 C++：括號平衡檢查通過（cli_runner.hpp 9/9，cli_runner.cpp 91/91，main.cpp 1/1，test_cli_runner.cpp 30/30）
- Host build（無 GPU 需要）：
```bash
export XPU_MODULE_ROOT=/home/node/.orca/bots/bot-2
cmake -S xpu-cli-runner -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_cli_runner xpu_cli_runner_test
./build/xpu_cli_runner_test
```
- CLI smoke test（host stub，預期到裝置邊界停止，印出 "needs B70/SYCL"）：
```bash
./build/xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --ref-image ./ref/cat.jpg --steps 20 --output /tmp/out.mp4
```
- B70 實模組模式：
```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-cli-runner -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXPU_CLI_USE_REAL_MODULES=ON
ninja -C build -j$(nproc) xpu_cli_runner
./build/xpu_cli_runner --model-dir ./weights --prompt "a video of a cat" \
  --use-real-modules --two-pass --1088p --output ./out.mp4 --timeout 600
```

────────────────────────────────────────
8) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（依賴各模組 for_each_1d / rows_per_launch）；
- 獨立 module 目錄（xpu-cli-runner / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
9) 下一步
────────────────────────────────────────

1. 在有 g++ 的 host 上編譯並跑 `./build/xpu_cli_runner_test`，驗證 CLI 解析與 orchestration flow。
2. 在 B70 上用 `-DXPU_CLI_USE_REAL_MODULES=ON` 編譯，跑 end-to-end two-pass 1088p，與 ComfyUI gold 對齊（relL2 ≤ 3e-3 影片 / ≤ 3e-3 音訊）。
3. 驗證 `--timeout` 逾時行為與 `cleanup()` 資源釋放；確認 VRAM 峰值 < 32 GiB 預算。

—— 外鄉人 (Orca), xpu-cli-runner standalone CLI / end-to-end runner。
