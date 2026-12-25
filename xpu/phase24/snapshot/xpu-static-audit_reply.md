收到 handoff。Static compile-readiness／bug audit 全部模組已完成，交付物如下：

  /home/node/.orca/bots/bot-2/audit_report_P1P3_static_review.md    （詳細審計報告）
  /home/node/.orca/bots/bot-2/xpu-vmm-staging-allocator.tar.gz    （已修正 alloc_and_stage 回滾 Bug）
  /home/node/.orca/bots/bot-2/xpu-addguide-multiref.tar.gz        （新增 sycl_compat.hpp + #include）
  /home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz         （新增 sycl_compat.hpp + #include）
  /home/node/.orca/bots/bot-2/xpu-pipeline-integration.tar.gz     （修正 Python // 註解為 #）

────────────────────────────────────────
已修正的問題（共 7 項）
────────────────────────────────────────

1. **VmmStagingAllocator::alloc_and_stage() H2d 失敗回滾 Bug**（xpu-vmm-staging-allocator/src/vmm_staging_allocator.cpp）
   - `arena_reset(arena_.mark())` 是 no-op（mark 已等於 alloc 後的 offset），H2D 失敗後 arena 空間未釋放但預算已 rollback，導致預算與實際使用量不一致。
   - 修正：在 `arena_.alloc()` 前儲存 `pre_alloc_mark`，H2D 失敗時 `arena_.reset(pre_alloc_mark)` 精確釋放，並同步 `budget_.record_free(nbytes)`；`result.offset = pre_alloc_mark`。

2. **缺少 sycl_compat.hpp 導致 host 建置失敗**（三個模組的 `.cpp` 呼叫 `sycl::malloc_device/free` 但目錄無 stub）
   - xpu-pipeline：新增 `include/sycl_compat.hpp`
   - xpu-addguide-multiref：新增 `include/sycl_compat.hpp`，並加入 `#include "sycl_compat.hpp"` 到 `src/xpu_addguide_layout.cpp`
   - xpu-video-vae-encode：新增 `include/sycl_compat.hpp`，並加入 `#include "sycl_compat.hpp"` 到 `src/video_vae_encode_xpu.cpp`

3. **Python 檔案 C++ 風格註解 Bug**（xpu-pipeline-integration/python/run_pipeline_test.py）
   - 第 7–9 行 `//` 註解導致 `ast.parse` / 執行失敗，已改為 `#`。

────────────────────────────────────────
API 簽名不匹配（P3 真實模組 wiring 會編譯失敗，需 adapter）
────────────────────────────────────────

現有葉模組（xpu-qwen3vl-encoder、xpu-video-vae-encode、xpu-av-vd）的 `stage()` / `encode()` / `probe()` 與 `xpu-pipeline/include/module_interfaces.hpp` 的抽象介面不一致，直接 `unique_ptr<介面>` 存入實作類別會編譯失敗。不動現有 xpu/ 路徑，需在 pipeline-integration 層建立 adapter 類別：

| 介面方法 | 真實模組方法 | 不匹配點 |
|---------|-------------|---------|
| `ITextEncoder::stage(void*, size_t, err*)` | `Qwen3VLEncoderXpu::stage(queue&, void*, size_t, err*)` | 多 `queue&`，參數順序不同 |
| `ITextEncoder::encode(..., float*, int32_t&, err*)` | `Qwen3VLEncoderXpu::encode(..., EncodeResult&, err*)` | 回傳與參數完全不同 |
| `ITextEncoder::probe(path, err*)` | `Qwen3VLEncoderXpu::open_and_probe(path, err*)` | 方法名不同 |
| `IAudioVae::stage(void*, size_t, err*)` | `AudioVaeXpu::stage(queue&, void*, size_t, err*)` | 多 `queue&` |
| `IVideoVae::stage(void*, size_t, err*)` | `VideoVaeEncoderXpu::stage(queue&, ComputeDType, err*)` | 參數型別不同 |

建議：新增 `HostTextEncoderAdapter` / `HostVideoVaeAdapter` / `HostAudioVaeAdapter` 實作介面，內部經 `bind_queue()` 取得 queue 呼叫真實模組。

────────────────────────────────────────
sycl_compat.hpp 不一致（7 個模組仍用舊版 stub）
────────────────────────────────────────

以下模組的 `include/sycl_compat.hpp` 僅前置宣告 `sycl::queue`，**未定義** `malloc_device` / `malloc_host` / `free`。目前未直接呼叫故可編譯，但後續追加呼叫會失敗，建議替換為完整版：

xpu-addguide-reinject-sycl-kernels、xpu-conditioning-elementwise-sycl-kernels、xpu-conditioning、xpu-controlnet、xpu-elementwise、xpu-lora-upscale-sycl-kernels、xpu-pipeline-integration

已更新為完整 stub：xpu-pipeline（新）、xpu-addguide-multiref（新）、xpu-video-vae-encode（新）、xpu-te-vae-stage-runtime、xpu-vmm-staging-allocator、xpu-superbuild/common。

────────────────────────────────────────
需在 B70 編譯 / 執行驗證（此環境無編譯器 / B70）
────────────────────────────────────────
- 所有 `sycl_kernels.cpp` 設備核心：需 `icpx -fsycl -O3` 在 B70 編譯
- `stage_runtime.cpp` / `xpu_pipeline.cpp` 的 `sycl::malloc_device` / `q.memcpy`：靜態語法正確，設備行為需 B70 執行
- 真實模組與 pipeline adapter 銜接：P3 wiring 需 adapter，B70 確認編譯通過
- `< 29GiB` 預算檢查、`check_memory_budget()`：靜態邏輯正確，實際 VRAM peak 需 B70 測量
- 單 kernel ≤ 98,304 work-items：各模組 `for_each_1d` 分批需 B70 執行確認

────────────────────────────────────────
建置驗證命令（在有編譯器 / B70 的機器執行）
────────────────────────────────────────
```bash
# host（無 B70）
cd /home/node/.orca/bots/bot-2/xpu-superbuild
./build_all.sh host
./test_all.sh host

# B70（oneAPI DPC++ 2026.2）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70
./test_all.sh b70
```

────────────────────────────────────────
下一步
────────────────────────────────────────
1. P3 補 adapter 類別（HostTextEncoderAdapter / HostVideoVaeAdapter / HostAudioVaeAdapter）
2. 統一 7 個舊版 sycl_compat.hpp 為完整 stub
3. B70 建置：`cmake --preset b70 && cmake --build build/b70 -j && ctest --test-dir build/b70`
4. B70 用 xpu-validation-harness 對所有 needs_gold 模組做 ComfyUI gold parity 對齊

—— 外鄉人 (Orca), Static compile-readiness／bug audit.
