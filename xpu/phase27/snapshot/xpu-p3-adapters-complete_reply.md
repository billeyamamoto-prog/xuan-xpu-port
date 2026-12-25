收到 handoff。P3 adapters 補完（AudioVae decode workspace + VideoVae stage/encode）已完成，交付物如下：

────────────────────────────────────────
1) HostAudioVaeAdapter::decode — 完整 workspace 配置（xpu-pipeline-integration）
────────────────────────────────────────

`decode()` 現在會先確保分配 decode workspace（lazy，首次 decode 或當實際
stereo_ch/latent_frames 超過快取大小時重新分配），再呼叫真實
`AudioVaeXpu::decode(latent_device, out_pcm_device, batch, stereo_ch,
latent_frames, decode_workspace_, decode_workspace_bytes_, err)`：

- workspace 大小 = stereo_ch × latent_frames × latent_channels × sizeof(float) × 2（2×
  中間核開銷），地板 4 MiB，256-byte 對齊。
- 配置用 `VmmStagingAllocator`  arena sub-allocation（對應 item 60
  stage_runtime 的 plan/allocate/release 模式），跑在**獨立 device
  buffer**（`sycl::malloc_device`）上，不與 `real_.stage()` 的 weight
  sub-alloc 衝突。
- `release()` 會 `sycl::free` workspace buffer；錯誤路徑完整（malloc 失敗、
  alloc init 失敗、alloc_arena 失敗皆回錯並清理）。

────────────────────────────────────────
2) HostVideoVaeAdapter — stage/encode 透過真實模組 API 完成
────────────────────────────────────────

- `probe()` → `real_.load()`（名稱差異）
- `plan_device_bytes()` → `real_.plan_memory_bytes()`
- `stage()` → 記錄 caller buffer 供參考，但真實模組自行管理 device buffer
 （其 stage() 取 `queue&`，不接受 caller buffer），呼叫
  `real_.stage(*q_, ComputeDType::F16, err)`；標記為需 B70 device allocation。
- `encode()` → `real_.encode_video_f32(...)` 回傳 host `std::vector<float>`，
  adapter 再做單次 `q.memcpy`（pinned-staging-equivalent single device copy）
  寫入 caller 的 `out_latent_device`，並回填 out_c/out_t/out_h/out_w。
- `decode()` → **encoder-only 模組，無 decode**，清楚標記：
  "encoder-only module (no decode). Use VideoVaeDecoderXpu ... needs B70/SYCL"，
  不假裝可做。

────────────────────────────────────────
3) 檔案異動（僅 xpu-pipeline-integration，我的 module 目錄；不改現有 xpu/ 路徑）
────────────────────────────────────────

- `include/host_modules.hpp`：HostAudioVaeAdapter（decode workspace）、
  HostVideoVaeAdapter（stage/encode/decode），加 `#include "vmm_staging_allocator.hpp"`
- `src/host_modules.cpp`：`build_and_inject_real_modules` 已就緒（在前一輪加入）
- `src/pipeline_integration_main.cpp`：`run_integration()` 支援
  `spec.use_real_modules`，建立 `sycl::queue q` 並綁定到 adapters
- `include/pipeline_integration.hpp`：`SyntheticModelSpec.use_real_modules` 欄位 +
  `build_and_inject_real_modules` 宣告（guarded `#ifdef XPU_PIPELINE_USE_REAL_MODULES`）
- `CMakeLists.txt`：`option(XPU_PIPELINE_USE_REAL_MODULES ...)`，ON 時加入
  xpu-qwen3vl-encoder / xpu-video-vae-encode / xpu-av-vd include dirs 並定義
  `XPU_PIPELINE_USE_REAL_MODULES`
- 預設 `use_real_modules=false`，現有 host stub 行為完全不變（向下相容）

────────────────────────────────────────
Superbuild 模組索引（xpu-superbuild/modules/module_index.md）
────────────────────────────────────────
P3 狀態列已更新為「Done」，詳列三個 adapter 的職責與哪些仍需 B70。
P4（B70 parity 對齊）、P5（B70 SYCL device 測試）為下一步。

────────────────────────────────────────
測試與驗證（此環境無編譯器 / B70，未實際編譯）
────────────────────────────────────────
- 所有新增/修改 C++：括號平衡檢查通過
- bash：build_all.sh / test_all.sh 語法通過
- Python ast.parse：run_pipeline_test.py 通過
- B70 驗證命令：
```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
# host（stub 行為，驗證編排流程）
./build_all.sh host && ./test_all.sh host
# B70（oneAPI DPC++ 2026.2，real-module adapters）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70 -DXPU_PIPELINE_USE_REAL_MODULES=ON
./test_all.sh b70
# 或 CMake preset
cmake --preset host && cmake --build build/host -j && ctest --test-dir build/host
cmake --preset b70 -DXPU_PIPELINE_USE_REAL_MODULES=ON && cmake --build build/b70 -j && ctest --test-dir build/b70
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
   實際模組 + adapter 編譯通過。
2. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。
3. P5：B70 SYCL device 測試（elementwise, conditioning, XMX, attention, fusion, …）。

—— 外鄉人 (Orca), P3 adapters 補完 (AudioVae decode workspace + VideoVae stage/encode).
