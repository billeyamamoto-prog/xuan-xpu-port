收到 handoff msg_99eabc20ff1a。MiniMaxAudioVAE DAC 音訊編碼器（xpu-audio-vae-encode）已設計並盡量實作，特別針對 workspace/buffer 界檢查（避免 OOB / xe ccs engine reset），交付物如下：

────────────────────────────────────────
1) 新模組 xpu-audio-vae-encode（獨立目錄，不改現有 xpu/ 路徑；與 xpu-av-vd item 27 decode 對稱/round-trip）
────────────────────────────────────────

- `include/xpu_audio_vae_encode_xpu.hpp`：`AudioVaeEncodeConfig`（probe 從 safetensors 讀取，含 latent_channels=32、latent_dim=2048、enc_dim=1024、7 級 downsample、AMPBlock、RVQ 量化碼本、AttNProjection）、`AudioVaeEncoderXpu` 類（probe/plan_device_bytes/stage/encode/release）、`encode_workspace_bounds()` / `check_workspace_bounds()`（每個 workspace 子緩衝區明確 offset+bytes，256-byte 對齊）、版本號 `xpu-audio-vae-encode v1.0.0 (2026-12-23)`。
- `src/sycl_kernels.hpp/.cpp`：encoder SYCL 內核（FP32，scalar correctness-first）：pad1d、conv1d（downsample）、downsample1d_kaiser、upsample1d_kaiser、snake_beta、AMPBlock 殘差塊、RVQ 量化編碼、AttNProjection 線性投影、latent norm、(x-mean)/std、add/scale/clamp 等。皆用 `for_each_1d` 批次，單 kernel ≤ 98,304 work-item。
- `src/audio_vae_encode_xpu.cpp`：host 驅動。encode 流程：pad waveform → enc_conv_in conv1d → [downsample conv1d + num_kernels×AMPBlock] × N → enc_conv_out conv1d → RVQ 量化（codes + dequantized latent）→ AttNProjection → latent norm → reshape [bs,C,Ta]→[B,C,2,Ta]。encode() 前必須通過 `check_workspace_bounds()`，否則拒絕啟動 kernel。
- `tests/test_audio_vae_encode.cpp`：host 單元測試（bounds shape 正確、check_workspace_bounds 攔截 undersized/out-of-bounds/overlap、Ta=ceil(T/hop)、worst-case stage 緩衝區主導、reference encode 形狀、版本號非空）。
- `python/audio_vae_encode_ref.py`：stdlib-only Python reference encode（pad/conv1d/downsample-kaiser/upsample-kaiser/snake_beta/ampblock/rvq/attn_projection/norm_latent），供 host 端 relL2 與形狀驗證。
- `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`。

────────────────────────────────────────
2) workspace/buffer 界檢查（OOB 修復的核心）
────────────────────────────────────────

先前 Phase 15 worker 的 up buffer 算太小（需 `max(2*latent_dim*(T+4), bs*64*Lpad)`）導致 B70 xe ccs engine reset。本模組以明確 worst-case 公式消除：

- `encode_workspace_bounds(batch, stereo_ch, T_samples, cfg)` 算出每個子緩衝區的 worst-case bytes：
  - `buf_wave_pad`：[bs,1,T_pad]（T_pad=T+2*pad）
  - `buf_proj`：[bs,enc_dim,T_pad]（全解析度，通常最大）
  - `buf_down` / `buf_amp`：ping-pong，各為 2× 所有 stage 中 `bs*ch_stage*L_stage*4` 的最大值（stage 0 全解析度通常主導，不是最終 latent 階段）
  - `buf_latent`/`buf_quant`：[bs,latent_dim,Ta]；`buf_attn`/`buf_out`：[bs,latent_channels,Ta]；`codes`：[bs,num_quantizers,Ta] int32
- `total_bytes = activation_bytes + 32 MiB slack`，256-byte 對齊。
- `check_workspace_bounds(workspace_bytes, bounds)`：驗證每個 slice 在 `[0, workspace_bytes)` 內且互不重疊；encode() 啟動任何 kernel 前必須通過。

────────────────────────────────────────
3) 與現有模組的關係（不改現有 xpu/ 路徑）
────────────────────────────────────────

- xpu-av-vd（item 27）：`AudioVaeXpu::decode()` — 本編碼器輸出的 latent [B,C,2,Ta] 可直接送入 decode 做 round-trip（waveform→latent→waveform）。
- xpu-pipeline（item 33）：作為音訊 VAE 編碼階段注入 pipeline。
- xpu-pipeline-integration（item 46）：參照相同 stage()/encode() 樣式的 host module 適配器。
- xpu-te-vae-stage-runtime（item 60）：VmmStagingAllocator 單一 device buffer + 子分配模式。
- xpu-xmx-kernels（item 50）：未來可將 conv/linear 換成 XMX joint_matrix/oneDNN，保持 bounds 與 fusion 結構不變。

────────────────────────────────────────
4) 精度 / 延遲 / 版本目標
────────────────────────────────────────

- 版本：xpu-audio-vae-encode v1.0.0 (2026-12-23)，API/行為變更時遞增。
- 精度目標（vs ComfyUI/torch 音訊 VAE gold latent）：relL2 ≤ 1e-2（緊）/ ≤ 1.5e-2（寬），與先前音訊 baseline 對齊；zero NaN/Inf（snake_beta 防 sinh==0，norm 防 std==0）。
- 全 FP32，與 xuan encode_gpu 語義一致。
- 延遲：下採樣 conv + RVQ 為計算瓶頸；B70 基準待驗證（目標 ≥5× vs CPU reference）。
- VRAM：`plan_device_bytes()` worst-case 估算須 < 32 GiB 預算，無 overcommit。

────────────────────────────────────────
5) xpu-superbuild 整合
────────────────────────────────────────

- `cmake/module_config.cmake`：新增 `MODULE_xpu_audio_vae_encode_*`（HAS_CMAKE=TRUE, BUILD=host;sycl, TEST=host, NEEDS_B70/WEIGHTS/GOLD=TRUE），加入 `XPU_SUPERBUILD_MODULES` 有序清單（在 `xpu_cli_runner` 之後）。
- `modules/module_index.md`：模組表新增 `xpu-audio-vae-encode` 列（host-testable off-B70，B70 需 weights/gold）；API 表面新增 `xpu_audio_vae_encode` namespace 記錄。
- `xpu-superbuild.tar.gz` 已重新打包。

────────────────────────────────────────
6) Tarballs
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-audio-vae-encode.tar.gz`（新模組全檔）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（含 module_config / module_index 更新）

────────────────────────────────────────
7) 測試與驗證（此環境無編譯器 / B70，未實際編譯）
────────────────────────────────────────

- 所有新增/修改 C++：括號平衡檢查通過（hpp/cpp 均 depth=0）。
- Host build（無 GPU 需要）：
```bash
cmake -S xpu-audio-vae-encode -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_audio_vae_encode_host xpu_audio_vae_encode_test
./build/xpu_audio_vae_encode_test
```
- Python reference：
```bash
python3 xpu-audio-vae-encode/python/audio_vae_encode_ref.py
```
- B70 實模組模式：
```bash
source /opt/intel/oneapi/setvars.sh
cmake -S xpu-audio-vae-encode -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXPU_BUILD_SYCL=ON
ninja -C build -j$(nproc) xpu_audio_vae_encode_sycl
```
- B70 驗證步驟：encode→decode round-trip 與 ComfyUI gold 對齊（latent relL2 ≤ 1e-2/1.5e-2）、確認 `check_workspace_bounds` 通過且無 `xe ccs engine reset`、單 kernel ≤ 98,304 work-item、VRAM 峰值 < 32 GiB。

────────────────────────────────────────
8) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d）；
- 獨立 module 目錄（xpu-audio-vae-encode / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
9) 下一步
────────────────────────────────────────

1. 在有 g++ 的 host 上編譯並跑 `./build/xpu_audio_vae_encode_test`，驗證 bounds safety 與 shapes。
2. 跑 `python/audio_vae_encode_ref.py` smoke test 確認 Ta=ceil(T/hop)。
3. 在 B70 上用 `-DXPU_BUILD_SYCL=ON` 編譯，跑 encode→decode round-trip 與 ComfyUI gold 對齊；確認無 OOB / engine reset；確認 VRAM 內預算。

—— 外鄉人 (Orca), xpu-audio-vae-encode MiniMaxAudioVAE DAC 編碼器（bounded workspace）。
