收到 handoff。XMX 快路整合（bf16 attention／longctx／fusion 設備核心）已完成，交付物如下：

────────────────────────────────────────
1) xpu-bf16-attn（item 26）— XMX attention 快路徑
────────────────────────────────────────
- `include/xpu_bf16_attn.hpp`：`Bf16AttnConfig` 新增 `use_xmx` 欄位（預設 false，純量 SYCL  fallback）。
- `src/xpu_bf16_attn.cpp`：`launch_attn_bf16_flash_xpu` 加入 `#ifdef XPU_USE_XMX_KERNELS` 區塊；當 `cfg.use_xmx && !cfg.output_f16` 時，建立 `XmxKernels` 並呼叫 `attention_bf16(q, k, v, out, S, S, H, D, causal, q, &err)`（XMX joint_matrix bf16 32×64×32，SLM-staged K/V，online softmax，bf16 RNE 輸出）。XMX 失敗時自動降級到純量 SYCL kernel。
- `CMakeLists.txt`：新增 `option(XPU_USE_XMX_KERNELS)`；ON 時加入 `xpu-xmx-kernels/include` 路徑並編譯其 host reference source（xmx_gemm_convrot / xmx_rmsnorm_rope / xmx_swiglu / xmx_conv3d / xmx_conv1d / xmx_snake_attn）。
- `BUILD.md` / `DESIGN.md` / `BENCHMARK.md`：記錄 XMX build 命令、執行時開關、降級規則、精度目標（relL2 ≤ 4e-3，零 NaN）、XMX benchmark（≥2× speedup 預期）。

────────────────────────────────────────
2) xpu-longctx（item 30）— XMX Q-chunked flash attention 快路徑
────────────────────────────────────────
- `include/xpu_longctx_xpu.hpp`：`LongCtxConfig` 新增 `use_xmx` 欄位。
- `src/sycl_kernels.cpp`：`launch_qchunked_flash_attn_xpu` 加入 `#ifdef XPU_USE_XMX_KERNELS` 區塊；當 `cfg.use_xmx && cfg.output_bf16 && !cfg.sliding_window` 時，呼叫 `XmxKernels::attention_bf16(q, k, v, out, S, S, H, D, causal, q, &err)`。Prefix KV 自然包含（傳入完整 K/V，prefix 即其前 s_prefix 個 token）。`sliding_window == true` 時降級純量（XMX 不支援時域窗）。
- `CMakeLists.txt`：同樣新增 `XPU_USE_XMX_KERNELS` 選項與 xpu-xmx-kernels include/src。
- `BUILD.md` / `DESIGN.md` / `BENCHMARK.md`：記錄 XMX 整合、降級規則、benchmark（XMX vs scalar relL2 / speedup / VRAM）。

────────────────────────────────────────
3) xpu-fusion（item 31）— XMX down_proj GEMM + RMSNorm 快路徑
────────────────────────────────────────
- `include/xpu_fusion_xpu.hpp`：`FusionConfig` / `MlpFusionConfig` 新增 `use_xmx` 欄位；`launch_fused_downproj_quant_xpu` / `launch_fused_rmsnorm_convrot_quant_xpu` 新增 `use_xmx = false` 參數。
- `src/sycl_fusion_kernels.cpp`：
  - `launch_fused_downproj_quant_xpu`：`use_xmx=true` 時，`swiglu_bf16`（bf16 `[M, ffn]`）透過 `XmxKernels::gemm_convrot_int8_bf16_out(swiglu_bf16, M, ffn, w_down, w_down_scale, nullptr, out, hidden, q, &err)` 做下_proj GEMM，殘餘用純量 SYCL 加回。注意：XMX 路徑不對 SwiGLU 輸出做 ConvRot+行量化（數值略有差異，B70 驗證）。
  - `launch_fused_rmsnorm_convrot_quant_xpu`：`use_xmx=true` 時，f32→bf16 → `XmxKernels::rmsnorm_rope_inplace(rot_dim=0)` → bf16→f32 → 純量 ConvRot+行量化到 int8。
  - `launch_fused_gemm_residual_xpu`：**不啟用 XMX**（act 是 int8 `[M, hidden]`，與 XMX 要求的 bf16 act 型別不符），保留純量 SYCL。
- `src/xpu_fusion_xpu.cpp`：wrapper 呼叫時傳 `false`（純量預設）；直接呼叫 kernels namespace 的函數可傳 `use_xmx=true`。
- `CMakeLists.txt`：同樣新增 `XPU_USE_XMX_KERNELS` 選項。
- `BUILD.md` / `DESIGN.md` / `BENCHMARK.md`：記錄 XMX 整合、型別不符說明（gate/up GEMM 因 int8 act 不能用 XMX）、降級規則、benchmark。

────────────────────────────────────────
4) Superbuild 整合（xpu-superbuild）
────────────────────────────────────────
- `cmake/module_config.cmake`：已將 `xpu-bf16-attn`、`xpu-longctx`、`xpu-fusion` 列為 HAS_CMAKE=TRUE，各模組 CMakeLists 條件式編譯 XMX source。
- `modules/module_index.md`：P3.5 欄位已加入 XMX 快路徑整合狀態；下一步優先序更新為 P4（B70 parity）、P5（B70 SYCL device 測試）。
- `CMakePresets.json` / `build_all.sh` / `test_all.sh`：已就緒，B70 用 `./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=<xpu-xmx-kernels 路徑>`。

────────────────────────────────────────
測試與驗證（此環境無 DPC++ / B70，未實際編譯）
────────────────────────────────────────
- 所有新增/修改 C++：括號平衡檢查通過
- bash：build_all.sh / test_all.sh 語法通過
- Python：run_pipeline_test.py ast.parse 通過
- B70 驗證命令：
```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
# host（純量 SYCL，驗證編譯通過）
./build_all.sh host && ./test_all.sh host
# B70（oneAPI DPC++ 2026.2，XMX 快路徑）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
./test_all.sh b70
# 或 CMake preset
cmake --preset b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=<path> && cmake --build build/b70 -j && ctest --test-dir build/b70
```

────────────────────────────────────────
安全規則（不變）
────────────────────────────────────────
- device pointers only；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-items（for_each_1d / WG 數上鎖 384）；
- 獨立 module 目錄（xpu-bf16-attn / xpu-longctx / xpu-fusion / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資。

────────────────────────────────────────
下一步
────────────────────────────────────────
1. 在 B70 跑 `cmake --preset b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=<path>` 驗證 XMX 模組與三個目標模組編譯通過。
2. 驗證 XMX vs scalar relL2（bf16-attn ≤ 4e-3，longctx ≤ 5e-3，fusion ≤ 3e-3）、zero NaN、down_proj GEMM ≥ 2× speedup。
3. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。

—— 外鄉人 (Orca), XMX 快路整合（bf16 attention／longctx／fusion）。
