收到 handoff msg_8967f3722682。XMX 快路徑靜態 audit 與最終整合 manifest 已完成，交付物如下：

────────────────────────────────────────
1) 靜態 audit 發現並修正的問題（共 8 項）
────────────────────────────────────────

| # | 模組 | 檔案 | 問題 | 嚴重度 | 修正 |
|---|------|------|------|--------|------|
| 1 | xpu-xmx-kernels | `src/kernels/xmx_gemm_convrot.cpp` | 多餘的 `}  // namespace` 過早關閉 `xpu_xmx`，導致 `XmxKernels::` 方法定義在命名空間外（編譯失敗） | Critical（編譯失敗） | 刪除多餘括號行；方法現正確位於 `namespace xpu_xmx` 內 |
| 2 | xpu-qwen3vl-encoder | `src/qwen3vl_encoder_xpu.cpp` QK RMSNorm+RoPE | XMX `rmsnorm_rope_inplace(rot_dim=0)` 僅做 RMSNorm 不做 RoPE；`&&` 鏈式呼叫有兩個 bug：(a) q 成功 k 失敗時 scalar 重複 RMSNorm 對 q（double RMSNorm）；(b) 兩者皆成功時 M-RoPE 從未套用 | Critical（數值損壞） | 移除 XMX 對 QK RMSNorm+RoPE；保留純量 `launch_qk_rmsnorm_mrope_bf16`（RMSNorm+RoPE 一起，如 xuan 設計） |
| 3 | xpu-qwen3vl-encoder | `src/qwen3vl_encoder_xpu.cpp` | 缺 `#include "xmx_kernels.hpp"`，`XPU_USE_XMX_KERNELS` 定義時 `xpu_xmx::XmxConfig/XmxKernels` 未定義 | High（編譯失敗） | 加入條件式 include |
| 4 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | 同上缺 include | High（編譯失敗） | 加入條件式 include |
| 5 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | `for_each_1d` 未限定命名空間（實在 `xpu_vae::sycl_kernels`） | High（編譯失敗）| 改為 `xpu_vae::sycl_kernels::for_each_1d(...)` |
| 6 | xpu-video-vae-encode | `src/video_vae_encode_xpu.cpp` | 使用 `std::bit_cast`（C++20），但模組是 C++17 | High（編譯失敗） | 改為 `std::memcpy` 基礎的 bf16 轉換 |
| 7 | xpu-audio-vae-encode | `src/audio_vae_encode_xpu.cpp` | 同上缺 include | High（編譯失敗） | 加入條件式 include |
| 8 | xpu-audio-vae-encode | `src/audio_vae_encode_xpu.cpp` | `xcfg/xmx/xerr/xmx_enabled` 宣告未使用（XMX conv1d/snake 呼叫為預留樁） | Medium（警告） | 加入 `(void)` 並註解說明預留用途 |

全部修正後，所有檔案括號平衡檢查通過（depth=0）。

────────────────────────────────────────
2) API 簽名一致性（XMX ↔ 模組呼叫點）
────────────────────────────────────────

已與 `xpu-xmx-kernels/include/xmx_kernels.hpp` 逐一比對：
- `gemm_int8_bf16_out(act, M, K, a_scale, w, w_scale, bias, out, N, q, &err)` ✅
- `gemm_convrot_int8_bf16_out(act, M, K, w, w_scale, bias, out, N, q, &err)` ✅
- `swiglu_gated_residual(gate, up, x, gate_res, value, out, n, q, &err)` ✅
- `conv3d_bf16(input, N, C, T, H, W, weight, Cout, Kt, Kh, Kw, bias, output, &oT, &oH, &oW, q, &err)` ✅

────────────────────────────────────────
3) 降級路徑檢查
────────────────────────────────────────

| 模組 | use_xmx=false | XMX 執行時回報錯誤 |
|------|--------------|-------------------|
| qwen3vl-encoder | 全程純量 SYCL（行為不變） | `xmx_ok=false` → 該 op 降級純量 |
| video-vae-encode | 純量 `launch_causal_conv3d` | `xmx_ok=false` → 純量 conv3d |
| audio-vae-encode | 全程純量 SYCL | N/A（XMX conv1d/snake 仍為預留樁，未填入呼叫） |
| av-vd | 純量 SYCL（無 XMX 呼叫，decode 仍為 stub）| N/A |

無靜默失敗；所有降級路徑保留純量 correctness-first 行為。

────────────────────────────────────────
4) workspace bounds 與 device pointer 檢查
────────────────────────────────────────

| 模組 | bounds 檢查 | device pointers only | pinned staging | ≤98,304 WI |
|------|------------|---------------------|----------------|------------|
| qwen3vl-encoder | `plan_device_bytes()` worst-case | ✅ | ✅ | ✅ `for_each_1d` |
| video-vae-encode | `plan_memory_bytes()` per tile | ✅ | ✅（32 MiB）| ✅ `for_each_1d` |
| audio-vae-encode | `encode_workspace_bounds()` + `check_workspace_bounds()` per-slice | ✅ | ✅ | ✅ `for_each_1d` |
| av-vd | `plan_device_bytes()` | ✅ | ✅ | ✅ |

音訊編碼器有最嚴格的 bounds 執行：`check_workspace_bounds()` 在任何 kernel 啟動前驗證每個 sub-buffer 在 `[0, workspace_bytes)` 內且互不重疊，直接對應先前 OOB / `xe ccs engine reset` 事件。

────────────────────────────────────────
5) 修正後的 tarballs
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-xmx-kernels.tar.gz`（xmx_gemm_convrot.cpp namespace bug 已修正）
- `/home/node/.orca/bots/bot-2/xpu-qwen3vl-encoder.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-av-vd.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-audio-vae-encode.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（module_config + module_index 已更新）

────────────────────────────────────────
6) 最終整合 manifest / 狀態表
────────────────────────────────────────

請參閱附帶的完整報告檔：
`/home/node/.orca/bots/bot-2/xpu-xmx-static-audit_report.md`

報告內含：
- 各模組狀態表（delivered / partial / host-only，需 B70 / weights / gold 標記）
- 已知限制與建議下一步（每模組）
- B70 驗證 runbook（cmake / harness / gold probe 順序；記憶體 / timeout / 事故停止條件）

────────────────────────────────────────
7) B70 驗證 runbook（摘要）
────────────────────────────────────────

```bash
source /opt/intel/oneapi/setvars.sh
cd /home/node/.orca/bots/bot-2/xpu-superbuild
./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
./test_all.sh b70
# parity vs ComfyUI gold（owner venv, read-only）
python3 python/harness_core.py --root /home/node/.orca/bots/bot-2 --build b70 --test b70
```

事故停止條件：`xe ccs engine reset`、VRAM 過分配、relL2 超過目標 2×、任何 XMX 呼叫回報錯誤且未降級、輸出含 NaN/Inf。

────────────────────────────────────────
8) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item；workspace bounds 嚴格檢查（音訊編碼器）；
- 獨立 module 目錄，現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
9) 下一步
────────────────────────────────────────

1. 在 B70 上用 `-DXPU_USE_XMX_KERNELS=ON` 編譯四個模組，驗證編譯通過。
2. 跑 XMX vs scalar relL2（TE ≤ 2e-3；audio VAE ≤ 1e-2/1.5e-2；video VAE ≤ 3e-3/層）、zero NaN、XMX speedup ≥2×。
3. 音訊 VAE decode / video VAE decode 的 `decode()`/`decode_chunk()` 於 B70 填入實際實作後再串接 XMX。
4. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。

完整細節請見：`/home/node/.orca/bots/bot-2/xpu-xmx-static-audit_report.md`

—— 外鄉人 (Orca), XMX 快路徑靜態 audit 與最終整合 manifest。
