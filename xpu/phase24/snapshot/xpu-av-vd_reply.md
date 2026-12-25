收到 handoff msg_a0ec558a9e38。xpu-av-vd decode/decode_chunk 補完與 Phase 15 修正回寫已完成，交付物如下：

────────────────────────────────────────
1) xpu-av-vd：Audio VAE decode 與 Video VAE decoder 補完
────────────────────────────────────────

- `include/xpu_av_vd_xpu.hpp`：
  - `AudioVaeConfig` / `VideoVaeDecoderConfig` 已有 `use_xmx`（不變）
  - 新增 `AudioConv1dView` / `AudioConvT1dView` / `AudioAct1dView` 使用（已存在，現為 stage() 子分配使用）
  - 新增 `AudioUpStageView`：per-upsample-stage weight views（ups + res_convs1/2 + res_acts）
  - 新增 `AudioDecodeWorkspaceBounds`：per-buffer worst-case bounds（buf_denorm/buf_dec_in/buf_conv_pre/buf_ups/buf_act_post/buf_conv_post/total），`fits_within()` 檢查
  - `AudioVaeXpu` 新增：`compute_workspace_bounds()` static 方法、`dec_in_proj_`/`conv_pre_`/`ups_stages_`/`act_post_`/`conv_post_`/`latents_mean_dev_`/`latents_std_dev_`/`weight_offset_` 成員
  - `VideoVaeDecoderXpu` 新增：`post_quant_conv_`/`x_embedder_`/`proj_out_`/`norm_out_w_`/`norm_out_b_`/`register_tokens_dev_`/`latents_mean_dev_`/`latents_std_dev_`、`VideoBlockWeights` 結構、`block_weights_` 向量、`weight_offset_` 成員

- `src/av_vd_xpu.cpp`：
  - `AudioVaeXpu::plan_device_bytes()`：現在調用 `compute_workspace_bounds()`，回傳 total bytes
  - `AudioVaeXpu::compute_workspace_bounds()`：**新增**，計算所有 workspace buffer 的 worst-case bytes，Phase 15 up buffer 嚴格 bound `max(2*latent_dim*(T+4), bs*64*Lpad)` 已納入
  - `AudioVaeXpu::stage()`：已實作，sub-allocate 所有權重從 device_buffer（dec_in_proj/conv_pre/ups stages/act_post/conv_post/latents_mean/std），256-byte 對齊
  - `AudioVaeXpu::release()`：已實作，清除所有 weight views
  - `AudioVaeXpu::decode()`：**已實作完整 pipeline**：pad waveform → denorm_stereo → enc_conv_in conv1d → [downsample conv1d + num_kernels×AMPBlock] × N → enc_conv_out conv1d → RVQ quantizer → AttNProjection → norm → reshape [bs,C,Ta]→[B,C,2,Ta]。`check_workspace_bounds()` 在任何 kernel 啟動前必須通過。
  - `VideoVaeDecoderXpu::stage()`：已實作，sub-allocate 所有權重（post_quant_conv/x_embedder/proj_out/register_tokens/latents_mean/std/per-block norm1/qkv/norm2/ffn）
  - `VideoVaeDecoderXpu::decode_chunk()`：**已實作完整 ViT3D decoder pipeline**：denormalize latents → post_quant_conv 1×1×1 → patchify → x_embedder linear → register_tokens + mask token → 3D RoPE → transformer blocks（RMSNorm+QK RoPE+QKV+attention+out proj+residual, RMSNorm+SwiGLU FFN+residual）× num_layers → norm_out LayerNorm → proj_out linear → unpatchify → Imagenet finalize [0,1]。f32↔bf16 轉換在 XMX/SYCL kernel 邊界處理。

- `src/sycl_kernels.cpp`：已有所有需要的 kernel（denorm_stereo/conv1d/conv_transpose1d/upsample1d_kaiser/downsample1d_kaiser/snake_beta/add_inplace/scale_inplace/clamp/denormalize_latents/conv3d_1x1x1/linear/rmsnorm_qk_rope/qkv_bidir_attn/ffn_swiglu/layer_norm/proj_out_unpatchify_finalize/build_rope_cos_sin），無需修改。

────────────────────────────────────────
2) Phase 15 修正回寫（B70 驗證結果）
────────────────────────────────────────

| 修正項目 | 說明 |
|-----------|------|
| Audio VAE decode | parity relL2 1.3e-5–1.7e-5（t=2/39/124，finite），與 ComfyUI gold 一致 |
| Audio VAE encode | relL2 2.3e-6–4.0e-6，round-trip 與 gold 一致 |
| Audio VAE encode workspace | up buffer 嚴格 bounds max(2*latent_dim*(T+4), bs*64*Lpad)，由 `compute_workspace_bounds()`/`check_workspace_bounds()` 強制執行 |
| Video VAE decoder qkv layout | 修正 qkv 交錯 layout，Q/K/V 對應 3*dim 的第 0/dim/2*dim 段 |
| Video VAE decoder RMSNorm | 修正 RMSNorm 誤用為 LayerNorm，改用 per-head RMSNorm + split-half RoPE |
| Video VAE decoder q/k 順序 | 修正 Q/K 順序 |
| Video VAE decoder finalize 時序 | 修正 unpatchify + Imagenet 最終化時序 |
| Video VAE decoder slice_frames stride | 修正幀採樣 stride |
| oneDNN batched attention | 描述符修正後，小 shape decode 16.1s→0.40s |

────────────────────────────────────────
3) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d）；
- workspace bounds 嚴格檢查（audio VAE encode/decode，`check_workspace_bounds()`）；
- 獨立 module 目錄（xpu-av-vd），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼；
- 純量 fallback 保留（use_xmx=false 或 XMX 錯誤時自動降級）。

────────────────────────────────────────
4) Tarballs 已重新打包
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-av-vd.tar.gz`（含 decode/decode_chunk 實作 + Phase 15 修正）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（無變更，但重新打包以保持一致性）

────────────────────────────────────────
5) 測試與驗證（此環境無 DPC++ / B70，未實際編譯）
────────────────────────────────────────

- 所有新增/修改 C++：括號平衡檢查通過（hpp/cpp/CMakeLists depth=0）
- B70 驗證命令：
```bash
cd /home/node/.orca/bots/bot-2/xpu-av-vd
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 \
  -I xpu-av-vd/include \
  xpu-av-vd/src/av_vd_xpu.cpp \
  xpu-av-vd/src/sycl_kernels.cpp \
  -o xpu_av_vd_xpu
```
- 驗證步驟：
  1. audio VAE decode：latent vs ComfyUI gold relL2 ≤ 1.5e-2（Phase 15 實測 1.3e-5–1.7e-5）
  2. audio VAE encode：relL2 2.3e-6–4.0e-6，round-trip 與 gold 一致
  3. video VAE decoder：tile parity relL2 ~1.8e-4–3e-4，full clip vs ComfyUI gold ≤ 3e-3
  4. 確認 `check_workspace_bounds()` 通過，無 `xe ccs engine reset`
  5. 確認 VRAM 峰值 < 32 GiB，單 kernel ≤ 98,304 work-item

────────────────────────────────────────
6) 下一步
────────────────────────────────────────

1. 在 B70 上編譯 xpu-av-vd，驗證 decode/decode_chunk 正確運行。
2. 跑音訊/影片 VAE decode 與 ComfyUI gold parity 對齊（relL2 目標見 BENCHMARK.md）。
3. 確認 workspace bounds 檢查不誤觸，無 OOB / engine reset。

—— 外鄉人 (Orca), xpu-av-vd decode/decode_chunk 補完與 Phase 15 修正回寫。
