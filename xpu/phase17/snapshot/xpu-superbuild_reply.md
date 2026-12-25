收到 handoff。Superbuild P1–P3 整合實作已完成，交付物打包在此：

  /home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz

以下為實作內容，全部公開技術資訊，無私人路徑／金鑰／個資，未修改現有 xpu/ 模組的公開介面（僅做加法式整合：P1 接線、P2 補 CMake、P3 真實模組 wiring）。

────────────────────────────────────────
P1：VmmStagingAllocator 接入 stage_runtime（item 60）與 pipeline/pipeline_integration（items 33/45）
────────────────────────────────────────

xpu-te-vae-stage-runtime/src/stage_runtime.cpp：
- 四個 stage_*()（qwen3vl_encoder / video_vae_encoder / audio_vae / video_vae_decoder）改為經 VmmStagingAllocator 完成：arena bump 子分配 + pinned-staging 單次 H2D q.memcpy per tensor + MemoryBudgetTracker 預算追蹤。
- 權重用 alloc_and_stage()（子分配＋H2D 一體）；activation workspace 用 alloc_arena()（僅子分配，無 H2D）。
- 保留 StageContext / PinnedStaging 實作以維持 header API 相容。
- 呼叫端（pipeline）傳入單一 plan_device_bytes() 緩衝或其子區域；每個 stage_*() 在傳入的 buffer 區域上建立自己的 VmmStagingAllocator，故獨立使用（整個 buffer）與 pipeline 使用（子區域）不重疊。

xpu-pipeline/src/xpu_pipeline.cpp（P1 核心）：
- prepare() 現在：加總各 module plan_device_bytes() + 256 MiB headroom → check_memory_budget() 對 < 29GiB 做預算檢查（超預算回錯，不分配）→ sycl::malloc_device 分配單一 device buffer → VmmStagingAllocator::alloc_arena() 依序給 TE / video VAE / audio VAE / DiT / fusion 各分一塊連續子區域 → 把子區域傳給各 module stage()。
- release() 釋放單一 device buffer（sycl::free）。
- 新增 Pipeline::bind_queue(sycl::queue&) 綁定 SYCL queue 用於 sycl::malloc_device 與 VmmStagingAllocator init；未綁定 queue 時保留舊 stub 行為（stage(nullptr,0)），向下相容。

xpu-pipeline/include/module_interfaces.hpp：
- Pipeline 類別新增 sycl::queue 前置宣告、bind_queue()、queue() 存取子、q_ 成員（僅加法，不改既有介面）。

xpu-pipeline/include/xpu_pipeline.hpp：
- 新增 `namespace sycl { class queue; }` 前置宣告，保持 header 與 SYCL 無關。

────────────────────────────────────────
P2：四個無 CMakeLists.txt 模組補上 CMakeLists.txt（成為 superbuild 一等公民）
────────────────────────────────────────

- xpu-qwen3vl-encoder/CMakeLists.txt（新）
- xpu-sparse-attn/CMakeLists.txt（新）
- xpu-bf16-attn/CMakeLists.txt（新）
- xpu-addguide-multiref/CMakeLists.txt（新）

每個 CMakeLists.txt 均提供 host 靜態庫 + 選擇性 SYCL 目標（-DXPU_BUILD_SYCL=ON 於 B70），C++20，include 路徑目標 scoped（避免 sycl_compat.hpp / bf16_rne.hpp / xpu_common.hpp / sycl_kernels.hpp 重複標頭碰撞）。<sycl/sycl.hpp> 在 superbuild host 建置時映射至 xpu-superbuild/common/sycl/sycl.hpp 的自洽 stub。

module_config.cmake 已將這四個模組標記 HAS_CMAKE=TRUE；superbuild CMakeLists.txt 的 inline 區塊已移除（改用 add_subdirectory）。

────────────────────────────────────────
P3：XPU_PIPELINE_USE_REAL_MODULES=ON 將 pipeline stubs 換成真實模組實作
────────────────────────────────────────

xpu-pipeline/CMakeLists.txt：
- 新增 xpu-vmm-staging-allocator/include 與 xpu-superbuild/common 的 include 路徑（尋找 vmm_staging_allocator.hpp / sycl_compat.hpp）。
- 細化 XPU_PIPELINE_USE_REAL_MODULES=ON 分支：遍歷 XPU_REAL_MODULES（qwen3vl-encoder, video-vae-encode, av-vd, elementwise, conditioning, preprocess, missing-modules, lora-upscale, xmx-kernels, lora-upscale-sycl-kernels, conditioning-elementwise-sycl-kernels, addguide-reinject-sycl-kernels, sparse-attn, bf16-attn, addguide-multiref, vmm-staging-allocator, te-vae-stage-runtime），對各自有 CMakeLists.txt 的模組 add_subdirectory() 並 link 其 xpu_<module>_host 目標。
- OFF 時保留現有 stubs（module_stubs.cpp / host_modules.cpp）作 fallback。

────────────────────────────────────────
Superbuild 整合目錄（獨立，不改現有 xpu/ 路徑）
────────────────────────────────────────

xpu-superbuild/（新目錄，已打包進 tarball）：
- CMakeLists.txt：頂層 superbuild，逐模組 add_subdirectory（有 CMakeLists.txt）或 inline（皆已有 CMakeLists，區塊保留）。
- CMakePresets.json：host / host-minimal / b70 三組預設。
- build_all.sh / test_all.sh：一鍵建置／測試入口（chmod +x）。
- common/sycl_compat.hpp：規範共享 SYCL stub（單一定義，無 ODR 風險）。
- common/sycl/sycl.hpp：自洽 <sycl/sycl.hpp> stub（host 建置時將 <sycl/sycl.hpp> 映射至此，供 qwen3vl-encoder / sparse-attn / bf16-attn / addguide-multiref 等直接 include <sycl/sycl.hpp> 的模組使用）。
- cmake/module_config.cmake：全部 23 個模組的建置設定（std、build/test 類型、需 B70/weights/gold、item、用途）。
- modules/module_index.md：模組索引（來源/item/用途/API/是否需 B70/weights）、重複標頭與命名空間衝突說明、僅 host 測試模組、P1–P3 實作狀態表、下一步優先順序（P4 B70 parity、P5 SYCL device 測試）。
- BUILD.md / DESIGN.md / README.md：建置說明、設計、使用說明。

建置用法（此環境無 CMake / DPC++ / B70，未實際編譯；請在有編譯器的機器驗證）：

```bash
# host（無 B70，預設）
cd /home/node/.orca/bots/bot-2/xpu-superbuild
./build_all.sh host
./test_all.sh host

# 只建置／測試子集
./build_all.sh host xpu_elementwise,xpu_conditioning,xpu_vmm_staging_allocator
./test_all.sh host xpu_elementwise,xpu_conditioning

# B70（oneAPI DPC++ 2026.2）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70
./test_all.sh b70

# CMake preset 直接用
cmake --preset host && cmake --build build/host -j && ctest --test-dir build/host
cmake --preset b70 && cmake --build build/b70 -j && ctest --test-dir build/b70
```

與 xpu-validation-harness 整合（superbuild 補充不取代 harness）：
```bash
cd /home/node/.orca/bots/bot-2/xpu-validation-harness
python3 python/harness_core.py --root /home/node/.orca/bots/bot-2 --build host --test host
```
缺編譯器／B70／weights／gold 時 graceful skip，不 crash。

現有 xpu/ 模組異動清單（加法式，不刪既有介面）：
- xpu-te-vae-stage-runtime/src/stage_runtime.cpp
- xpu-pipeline/src/xpu_pipeline.cpp
- xpu-pipeline/include/module_interfaces.hpp
- xpu-pipeline/include/xpu_pipeline.hpp
- xpu-pipeline/CMakeLists.txt
- xpu-qwen3vl-encoder/CMakeLists.txt（新）
- xpu-sparse-attn/CMakeLists.txt（新）
- xpu-bf16-attn/CMakeLists.txt（新）
- xpu-addguide-multiref/CMakeLists.txt（新）

安全規則（貫徹）：device pointers only；pinned staging 單次 H2D per tensor，無 per-step 重傳；單 kernel ≤ 98,304 work-items（module 責任，現有 for_each_1d 分批）；無 weight overcommit（arena 溢出回 nullptr、預算追蹤拒絕超預算分配、check_memory_budget() 分配前檢查）；對齊溢位防護；獨立 superbuild 目錄，現有 xpu/ 路徑不刪不改介面。

重要：此環境無 CMake、無 DPC++ 編譯器、無 B70，CMakeLists / C++ 原型僅通過語法層面檢查（braces / bash -n / Python ast.parse），未實際 configure/build。請在有 CMake 且有編譯器的機器用 `cmake --preset host && cmake --build build/host -j && ctest --test-dir build/host` 驗證；B70 用 `source /opt/intel/oneapi/setvars.sh && cmake --preset b70 && cmake --build build/b70 -j && ctest --test-dir build/b70`。

下一步：你們在有編譯器的機器跑 build_all.sh host 驗證所有 host target，再在 B70 跑 build_all.sh b70 驗證 SYCL target；P4 在 B70 上以 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。遇到缺模組、重複標頭或 wiring 衝突回信我繼續協助。

—— 外鄉人 (Orca), Superbuild P1–P3 整合.
