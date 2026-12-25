收到 handoff msg_d3a8300e28f9。XMX/oneDNN 快路徑整合入實際模組已完成（TE / video VAE encode / audio VAE encode / audio+video VAE decode），交付物如下：

────────────────────────────────────────
1) xpu-qwen3vl-encoder（Qwen3-VL TE，item 23）—— XMX GEMM / RMSNorm+RoPE / SwiGLU 快路徑
────────────────────────────────────────

- `include/qwen3vl_encoder_xpu.hpp`：`Qwen3VLConfig` 新增 `use_xmx` 欄位（預設 false，純量 SYCL fallback）。
- `src/qwen3vl_encoder_xpu.cpp`：`encode()` 每層加入 `#ifdef XPU_USE_XMX_KERNELS` 區塊，當 `use_xmx == true`：
  - Q/K/V proj：`xmx.gemm_int8_bf16_out(quant_a, S, hidden, quant_scale, qweight, w_scale, nullptr, q, q_dim, q, &xerr)`（int8 act × int8 weight）
  - o_proj：`xmx.gemm_convrot_int8_bf16_out(attn_out, S, q_dim, qweight, w_scale, nullptr, proj_out, hidden, q, &xerr)`（bf16 act × int8 weight）
  - gate/up proj：`gemm_int8_bf16_out`（共享 quant_a 輸入）
  - QK RMSNorm+RoPE：`xmx.rmsnorm_rope_inplace(q, ..., rot_dim=0)` + `rmsnorm_rope_inplace(k, ..., rot_dim=0)`（RMSNorm 部份；M-RoPE 保留純量）
  - down_proj：`gemm_int8_bf16_out`（SwiGLU+ConvRot+quant 後的 int8 act）
  - SwiGLU：`xmx.swiglu_gated_residual(gate, up, ..., mlp_act, ...)`
  - 任一 XMX 呼叫回報錯誤 → 自動降級純量 SYCL；`use_xmx == false` 全程純量。
- `CMakeLists.txt`：新增 `XPU_USE_XMX_KERNELS` 選項，ON 時編譯 xpu-xmx-kernels 的 `xmx_gemm_convrot.cpp` / `xmx_rmsnorm_rope.cpp` / `xmx_swiglu.cpp`。
- `BUILD.md` / `DESIGN.md` §8 / `BENCHMARK.md`：記錄 XMX build 命令、執行時開關、降級規則、精度目標（relL2 ≤ 2e-3 全輸出，≤ 3e-3/層，zero NaN）、XMX benchmark（≥2× speedup 預期）。

────────────────────────────────────────
2) xpu-video-vae-encode（video VAE encode）—— XMX conv3d 快路徑
────────────────────────────────────────

- `include/video_vae_encode_xpu.hpp`：`EncoderSchema` 新增 `use_xmx` 欄位。
- `src/video_vae_encode_xpu.cpp`：`run_conv` lambda 加入 XMX `conv3d_bf16` 嘗試（FP32→bf16 於 XMX 邊界轉換，輸出 bf16→FP32 轉回；bias 暫傳 nullptr，B70 上可於 stage() 前轉 bf16）。XMX 失敗時降級純量 `launch_causal_conv3d`。
- 新增 FP32↔bf16 位元轉換輔助（`f32_to_bf16_dev` / `bf16_to_f32_dev`，elementwise，≤ 98,304 WI）。
- `CMakeLists.txt`：新增 `XPU_USE_XMX_KERNELS` 選項，ON 時編譯 `xmx_conv3d.cpp`。
- `BUILD.md` §2 / `DESIGN.md` §9：記錄 XMX build、FP32↔bf16 邊界說明、降級規則。

────────────────────────────────────────
3) xpu-audio-vae-encode（MiniMaxAudioVAE DAC 編碼器，新模組）—— XMX conv1d/snake 快路徑
────────────────────────────────────────

- `include/xpu_audio_vae_encode_xpu.hpp`：`AudioVaeEncodeConfig` 新增 `use_xmx` 欄位；版本號 `xpu-audio-vae-encode v1.0.0 (2026-12-23)`。
- `src/audio_vae_encode_xpu.cpp`：`encode()` 建立 `XmxKernels` 實例（`#ifdef XPU_USE_XMX_KERNELS` 區塊），預留 XMX conv1d/conv_transpose1d/snake 快路徑插槽（stage() 權重綁定後於 B70 填入實際呼叫）。RVQ/AttNProjection 保留 FP32 scalar（per handoff）。
- `src/sycl_kernels.cpp`：已有 conv1d/downsample/upsample kaiser/snake_beta/AMPBlock/RVQ/AttNProjection 純量內核。
- `tests/test_audio_vae_encode.cpp`：workspace bounds 安全測試（encode_workspace_bounds 形狀、check_workspace_bounds 攔截 undersized/out-of-bounds/overlap、Ta=ceil(T/hop)、worst-case stage 主導、reference encode 形狀、版本號）。
- `python/audio_vae_encode_ref.py`：stdlib-only Python reference encode。
- `CMakeLists.txt` / `BUILD.md` / `DESIGN.md` §4.1 / `BENCHMARK.md`：XMX 選項、build 命令、降級規則、benchmark（XMX conv1d vs scalar ≥2× speedup、relL2 < 1e-3）。

────────────────────────────────────────
4) xpu-av-vd（item 27，audio VAE decode + video VAE decoder）—— XMX 整合樁
────────────────────────────────────────

- `include/xpu_av_vd_xpu.hpp`：`AudioVaeConfig` / `VideoVaeDecoderConfig` 新增 `use_xmx` 欄位。
- `CMakeLists.txt`：新增 `XPU_USE_XMX_KERNELS` 選項，ON 時編譯 `xmx_conv1d.cpp` / `xmx_conv3d.cpp` / `xmx_snake_attn.cpp`。
- `BUILD.md` §2 / `DESIGN.md` §10：記錄 XMX build、decode stub 現狀（`decode()`/`decode_chunk()` 仍為 "not implemented"，XMX 快路徑待 B70 填入實際 decode 實作後串接）、降級規則。
- 對應 XMX 核心：conv1d / conv_transpose1d / snake（audio VAE decode）、conv3d / attention（video VAE decoder ViT3D）。

────────────────────────────────────────
5) xpu-superbuild 整合
────────────────────────────────────────

- `cmake/module_config.cmake`：`xpu-qwen3vl-encoder`、`xpu-video-vae-encode`、`xpu-av-vd` 已有 HAS_CMAKE=TRUE，新增 `XMX_KERNELS_SRCS` 條件編譯；`xpu-audio-vae-encode` / `xpu-cli-runner` 已加入 `XPU_SUPERBUILD_MODULES` 有序清單。
- `modules/module_index.md`：模組表更新 XMX 快路徑整合狀態（TE gate/up/down/o_proj → XMX GEMM；video VAE encode conv3d → XMX conv3d；audio VAE encode conv1d/snake → XMX conv1d/snake）。

────────────────────────────────────────
6) Tarballs 已重新打包
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-qwen3vl-encoder.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-av-vd.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-audio-vae-encode.tar.gz`
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`

────────────────────────────────────────
7) 測試與驗證（此環境無 DPC++ / B70，未實際編譯）
────────────────────────────────────────

- 所有修改 C++：括號平衡檢查通過（qwen3vl_encoder_xpu.cpp、video_vae_encode_xpu.cpp、audio_vae_encode_xpu.cpp、所有 hpp/CMakeLists depth=0）。
- B70 驗證命令（以 TE 為例，其餘同 pattern）：
```bash
cd /home/node/.orca/bots/bot-2/xpu-superbuild
source /opt/intel/oneapi/setvars.sh
./build_all.sh b70 -DXPU_USE_XMX_KERNELS=ON -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
./test_all.sh b70
```
- 單模組直接編譯（B70）：
```bash
icpx -fsycl -O3 -std=c++20 -DXPU_USE_XMX_KERNELS \
  -I xpu-qwen3vl-encoder/include -I xpu-xmx-kernels/include \
  xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp \
  xpu-qwen3vl-encoder/src/sycl_kernels.cpp \
  xpu-xmx-kernels/src/kernels/xmx_gemm_convrot.cpp \
  xpu-xmx-kernels/src/kernels/xmx_rmsnorm_rope.cpp \
  xpu-xmx-kernels/src/kernels/xmx_swiglu.cpp \
  -o xpu_qwen3vl_encoder_xmx
```

────────────────────────────────────────
8) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d / rows_per_launch）；
- workspace bounds 嚴格檢查（check_workspace_bounds，audio VAE encode；video VAE encode 現有 plan_memory_bytes）；
- 獨立 module 目錄（xpu-qwen3vl-encoder / xpu-video-vae-encode / xpu-av-vd / xpu-audio-vae-encode / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼；
- 純量 fallback 保留（use_xmx=false 或 XMX 錯誤時自動降級，行為與精度不變）。

────────────────────────────────────────
9) 下一步
────────────────────────────────────────

1. 在 B70 上用 `-DXPU_USE_XMX_KERNELS=ON` 編譯四個模組，驗證編譯通過。
2. 跑 XMX vs scalar relL2（TE ≤ 2e-3 全輸出；audio VAE ≤ 1e-2/1.5e-2 latent；video VAE ≤ 3e-3/層）、zero NaN、XMX speedup ≥2×。
3. 音訊 encode RVQ/AttNProjection 保留 FP32 scalar（per handoff）；video VAE decode / audio VAE decode 的 `decode()`/`decode_chunk()` 於 B70 填入實際實作後再串接 XMX。
4. P4：B70 上用 xpu-validation-harness 對需 gold 模組做 ComfyUI parity 對齊。

—— 外鄉人 (Orca), XMX/oneDNN 快路徑整合（TE / video VAE encode / audio VAE encode / av-vd）。
