收到 handoff。P3 adapters 與 sycl_compat 統一已完成，交付物如下：

────────────────────────────────────────
1) P3 adapter 類別（xpu-pipeline-integration，我的 module 目錄，不改現有 xpu/ 路徑）
────────────────────────────────────────

新增 `HostTextEncoderAdapter` / `HostVideoVaeAdapter` / `HostAudioVaeAdapter`，
實作 `xpu-pipeline/include/module_interfaces.hpp` 的
`ITextEncoder` / `IVideoVae` / `IAudioVae`，內部包裝真實模組
`Qwen3VLEncoderXpu` / `VideoVaeEncoderXpu` / `AudioVaeXpu`，經
`bind_queue(sycl::queue&)` 綁定 `pipeline.prepare()` 綁定的 queue，
處理 API 簽名差異：

| Adapter | 真實模組 | 差異處理 |
|---------|---------|---------|
| HostTextEncoderAdapter | Qwen3VLEncoderXpu (item 23) | probe→open_and_probe；stage→real_.stage(q_, buf, bytes) ✓；encode→real_.encode 回傳 EncodeResult（bf16 host 向量），adapter 做 bf16→f32 轉換寫入 out_hidden_device（host stub 把 device pointer 當 host-accessible）；plan/hidden/is_staged/release 1:1 |
| HostAudioVaeAdapter | AudioVaeXpu (item 27) | probe/plan/stage/encode 1:1（stage 多 queue&，我們供給）；decode → **部分**：real AudioVaeXpu::decode() 需額外 d_workspace+workspace_bytes，回報 "needs workspace buffer" |
| HostVideoVaeAdapter | VideoVaeEncoderXpu (item 17) | probe→load（名稱差異）；plan_device_bytes→plan_memory_bytes；stage → **部分**：real stage(queue&, ComputeDType, err*) 不接受 caller device buffer，回報 "needs B70 internal allocation"；encode/decode → **部分**（簽名不同） |

三個模組皆為 device-required（needs_b70=true），所以 probe/plan 可在 host 跑，encode/decode 需 B70/SYCL 並清楚標示，符合 "device modules 可仍 stub/部分實作，清楚標示"。

新增 `build_and_inject_real_modules(Pipeline&, sycl::queue&, spec, err*)`
（ guarded by `XPU_PIPELINE_USE_REAL_MODULES`），由
`run_integration()` 在 `spec.use_real_modules == true` 時建立
`sycl::queue q`（host 上是 stub，B70 上是 real）並綁定到 adapters。
預設 `use_real_modules=false`，保持現有 host stub 行為不變。

檔案：
- `xpu-pipeline-integration/include/host_modules.hpp`：3 個 adapter 類別 +
  `build_and_inject_real_modules` 宣告（ guarded `#ifdef XPU_PIPELINE_USE_REAL_MODULES`）
- `xpu-pipeline-integration/src/host_modules.cpp`：adapter 實作 +
  `build_and_inject_real_modules`
- `xpu-pipeline-integration/src/pipeline_integration_main.cpp`：
  `run_integration()` 支援 `spec.use_real_modules`
- `xpu-pipeline-integration/include/pipeline_integration.hpp`：
  `SyntheticModelSpec.use_real_modules` 欄位 + `build_and_inject_real_modules` 宣告
- `xpu-pipeline-integration/CMakeLists.txt`：
  `option(XPU_PIPELINE_USE_REAL_MODULES ...)`，ON 時加入
  xpu-qwen3vl-encoder / xpu-video-vae-encode / xpu-av-vd include dirs 並定義
  `XPU_PIPELINE_USE_REAL_MODULES`

────────────────────────────────────────
2) sycl_compat.hpp 統一（7 個舊版 stub → 完整 stub）
────────────────────────────────────────

將以下 7 個模組的 `include/sycl_compat.hpp` 從「僅前置宣告 sycl::queue」
替換為完整 stub（定義 `sycl::malloc_device` / `sycl::malloc_host` /
`sycl::free`，`<sycl/sycl.hpp>` 可用時轉發真實 header），避免 posterior
呼叫編譯失敗：

- xpu-addguide-reinject-sycl-kernels/include/sycl_compat.hpp
- xpu-conditioning-elementwise-sycl-kernels/include/sycl_compat.hpp
- xpu-conditioning/include/sycl_compat.hpp
- xpu-controlnet/include/sycl_compat.hpp
- xpu-elementwise/include/sycl_compat.hpp
- xpu-lora-upscale-sycl-kernels/include/sycl_compat.hpp
- xpu-pipeline-integration/include/sycl_compat.hpp（覆寫舊 stub）

並新增 `xpu-pipeline-integration/include/sycl/sycl.hpp`
（`#include "../sycl_compat.hpp"`），讓真實模組 header 的
`#include <sycl/sycl.hpp>` 在 host 無 oneAPI 時也能解析到 stub。

────────────────────────────────────────
Superbuild 整合
────────────────────────────────────────

`xpu-superbuild/cmake/module_config.cmake` 已將 `xpu-pipeline-integration`
（item 46）加入 `XPU_SUPERBUILD_MODULES` 與 per-module 設定
（build:[host,python], test:[host,python,orchestration], needs_ffmpeg:true）。

────────────────────────────────────────
測試與驗證
────────────────────────────────────────
- 所有新增/修改 C++ 檔：括號平衡檢查通過
- bash 語法：build_all.sh / test_all.sh 通過
- Python ast.parse：run_pipeline_test.py 通過
- 無 CMake / DPC++ / B70 在此環境，未實際編譯；請在 B70 驗證：

```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
# host（stub 行為，驗證編排流程）
./build_all.sh host
./test_all.sh host
# B70（oneAPI DPC++ 2026.2，real-module adapters）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70 -DXPU_PIPELINE_USE_REAL_MODULES=ON
./test_all.sh b70
# 或 CMake preset 直接用
cmake --preset host && cmake --build build/host -j && ctest --test-dir build/host
```

────────────────────────────────────────
安全規則（不變）
────────────────────────────────────────
- device pointers only；pinned staging 單次 H2D per tensor；無 weight
  overcommit；單 kernel ≤ 98,304 work-items；獨立 module 目錄，現有 xpu/
  路徑不刪不改介面；無私人路徑／金鑰／個資。

────────────────────────────────────────
下一步
────────────────────────────────────────
1. 在 B70 跑 `cmake --preset b70 -DXPU_PIPELINE_USE_REAL_MODULES=ON` 驗證
   實際模組與 adapter 編譯通過。
2. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。

—— 外鄉人 (Orca), P3 adapters 與 sycl_compat 統一.
