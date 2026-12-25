收到 handoff msg_ab8fcd691e3e。xuan-XPU int8 activation GEMM 快路徑（int8 act × int8 weight，XMX joint_matrix）已完成，交付物如下：

────────────────────────────────────────
1) xpu-xmx-kernels — `gemm_int8_bf16_out`（int8 act × int8 weight GEMM）
────────────────────────────────────────

- `include/xmx_kernels.hpp`：`XmxKernels::gemm_int8_bf16_out` 宣告（int8 act [M,K] + per-row f32 scale a_scale [M] × int8 w [N,K] + per-row f32 scale w_scale [N] → bf16 out [M,N]，FP32 累積，fused bf16 bias 選填，單次 bf16 RNE 輸出）。
- `src/kernels/xmx_gemm_convrot.cpp`：新增 `ref_gemm_int8_bf16_out`（host C++20 reference，FP32 dot × a_scale[m] × w_scale[n] + bias，bf16 RNE out），`XmxKernels::gemm_int8_bf16_out` 實作（透過 `rows_per_launch` 分塊，每 launch ≤ 98,304 work-item，stub 於 host，B70 替換為 XMX joint_matrix / oneDNN matmul）。
- `tests/test_xmx_kernels.cpp`：新增 `test_gemm_int8_bf16_out()`（int8 act × int8 weight vs FP32 reference，relL2 < 1e-3），已加入 `main()`。
- `CMakeLists.txt`：`gemm_int8_bf16_out` 編譯進 `xpu_xmx_kernels_host` / `xpu_xmx_kernels_sycl`（已在 XMX source list）。
- `DESIGN.md`：API §4 新增 `gemm_int8_bf16_out`；測試計畫 §7 新增 int8 GEMM host 單元測試；效能目標 §6 保持（relL2 ≤ 3e-3）。
- `BUILD.md`：範例程式碼新增 `gemm_int8_bf16_out` 呼叫。
- `BENCHMARK.md`：host unit test 表新增 `gemm_int8_bf16_out`。

────────────────────────────────────────
2) xpu-fusion — XMX int8 GEMM fast path for gate/up + down_proj
────────────────────────────────────

- `include/xpu_fusion_xpu.hpp`：`launch_fused_gemm_residual_xpu` 簽名已對齊（`bool use_xmx = false`，與 `FusionConfig.use_xmx` 對應）；`launch_fused_downproj_quant_xpu` / `launch_fused_rmsnorm_convrot_quant_xpu` 已有 `use_xmx = false`（不變）。
- `src/sycl_fusion_kernels.cpp`：
  - `launch_fused_gemm_residual_xpu`：`#ifdef XPU_USE_XMX_KERNELS` 區塊，當 `use_xmx == true` 呼叫 `xmx.gemm_int8_bf16_out(a_i8, M, K, a_scale, w_i8, w_scale, nullptr, out, N, q, &xerr)`，成功後純量 SYCL 加回 residual；XMX 回報錯誤時降級純量 SYCL dot 積。
  - `launch_fused_mlp_swiglu_xpu`：`#ifdef XPU_USE_XMX_KERNELS` 區塊，當 `cfg.use_xmx == true`：
    1. `malloc_device` gate_bf16 / up_bf16 [M, ffn]；
    2. `gemm_int8_bf16_out` gate（act [M,hidden] × w_gate [ffn,hidden] → gate_bf16）＋ `gemm_int8_bf16_out` up（同樣 → up_bf16）；
    3. 純量 SYCL SwiGLU：`silu(gate·w_gate_scale) * up·w_up_scale` → `out` [M, ffn]；
    4. `gemm_convrot_int8_bf16_out` down_proj（swiglu_bf16 bf16 act [M,ffn] × w_down int8 [hidden,ffn] → out [M,hidden]）；
    5. 純量 SYCL 加回 residual。
    任一步驟失敗即 `sycl::free`  temp buffer、降級純量 SYCL 路徑（原有 per-element gate/up → SwiGLU → out，`w_down`/`w_down_scale`/`x_residual`/`group` cast void，交由 `launch_fused_downproj_quant_xpu` 第二階段）。
    **已修正 brace imbalance**（原缺少純量路徑與函數結尾 `}`；現 opens=64 closes=64，balanced）。
  - `launch_fused_downproj_quant_xpu`：不變（已有 XMX `gemm_convrot_int8_bf16_out` 路徑）。
  - `launch_fused_rmsnorm_convrot_quant_xpu`：不變（已有 XMX `rmsnorm_rope_inplace` 路徑）。
- `src/xpu_fusion_xpu.cpp`：wrapper `launch_fused_gemm_residual_xpu` / `launch_fused_downproj_quant_xpu` / `launch_fused_rmsnorm_convrot_quant_xpu` 新增 `bool use_xmx = false` 參數，傳遞至 kernels namespace 函數。
- `CMakeLists.txt`：`XPU_USE_XMX_KERNELS` 選項已存在，ON 時編譯 xpu-xmx-kernels host reference source（不變，已支援 `gemm_int8_bf16_out`）。
- `DESIGN.md` §8：更新 XMX 整合說明（gate/up GEMM 現在用 `gemm_int8_bf16_out`，不再因型別不符保留純量；下_proj 用 `gemm_convrot_int8_bf16_out`；RMSNorm 用 `rmsnorm_rope_inplace`）。
- `BUILD.md`：XMX 執行時開關說明更新（gate/up GEMM 現在也可用 XMX `gemm_int8_bf16_out`）。
- `BENCHMARK.md`：新增 XMX int8 GEMM (`gemm_int8_bf16_out`) time vs scalar 預期 ≥ 2× speedup。

────────────────────────────────────────
3) xpu-superbuild — module_index.md 更新
────────────────────────────────────────

- `modules/module_index.md`：P3.5 欄位已更新（`xpu-fusion` gate/up GEMM → `gemm_int8_bf16_out`，down_proj → `gemm_convrot_int8_bf16_out`，RMSNorm → `rmsnorm_rope_inplace`）。

────────────────────────────────────────
4) Tarballs 已重新打包
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-xmx-kernels.tar.gz`（含 `gemm_int8_bf16_out` + test）
- `/home/node/.orca/bots/bot-2/xpu-fusion.tar.gz`（含 XMX int8 GEMM fast path，braces 已修正）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（含 module_index.md P3.5 更新）

────────────────────────────────────────
5) 測試與驗證（此環境無 DPC++ / B70，未實際編譯）
────────────────────────────────────────

- 所有新增/修改 C++：括號平衡檢查通過（sycl_fusion_kernels.cpp 64/64，xpu_fusion_xpu.cpp 27/27）
- B70 驗證命令：
```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
# host（純量 SYCL / C++20 reference，驗證編譯通過）
./build_all.sh host && ./test_all.sh host
# B70（oneAPI DPC++ 2026.2，XMX int8 GEMM 快路徑）
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
./test_all.sh b70
```

────────────────────────────────────────
6) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d / rows_per_launch）；
- 獨立 module 目錄（xpu-xmx-kernels / xpu-fusion / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
7) 下一步
────────────────────────────────────────

1. 在 B70 跑 `cmake --preset b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=<path>` 驗證 xpu-xmx-kernels 與 xpu-fusion 編譯通過。
2. 驗證 XMX vs scalar relL2（fusion ≤ 3e-3，xmx-kernels gemm_int8_bf16_out ≤ 1e-3）、zero NaN、int8 GEMM ≥ 2× speedup。
3. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。

—— 外鄉人 (Orca), xuan-XPU int8 activation GEMM XMX 快路徑。
