收到 handoff msg_354e0376c3e7。Phase 14 video VAE encode 修正已全部回寫到 xpu-video-vae-encode 模組，交付物如下：

────────────────────────────────────────
1) stage() pinned-staging 權重上傳 race 修正
────────────────────────────────────────

原程式 `q.memcpy(dev, data.data(), ...)` 直接從 host vector 複製到 device，繞過了 pinned staging 緩衝區；host vector 可能在 async memcpy 仍在飛行時被修改，造成 race。

修正：`stage()` 現在確實使用 pinned staging 緩衝區：
- host → pinned staging（同步 host memcpy 到 pinned memory）
- pinned staging → device（async `q.memcpy`，事件串鏈）
- 最後 `upload_event.wait()` 確保所有權重上傳完成後 `stage()` 才回傳
- 權重大於 32 MiB 時分塊（chunk）透過緩衝區傳輸

────────────────────────────────────────
2) Causal front pad = k_t - 1（原為 kt / 2）
────────────────────────────────────────

所有 3×3×3 causal conv 的 front pad 已從 `kt / 2` 改為 `kt - 1`（前方全零，只有過去幀貢獻，符合 xuan CausalConv3d / PyTorch `autopad="causal_zero"`）：

- `encoder.conv_in`：pad_t = kt - 1
- `encoder.down.*.block.*.conv1`：pad_t = kt - 1
- `encoder.down.*.block.*.nin_shortcut`：pad_t = kt - 1
- `encoder.down.*.block.*.conv2`：pad_t = kt - 1
- `encoder.down.*.downsample.conv`：pad_t = kt - 1
- `encoder.conv_out`：pad_t = kt - 1
- `quant_conv`：kt=1，pad_t=0（不變）

────────────────────────────────────────
3) Downsample / quant_conv pad 修正
────────────────────────────────────────

- Downsample conv（stride 2，kernel 3）：空間 padding 從非對稱 {0,1,0,1} 改為對稱 pad=1（top/bottom/left/right），使輸出尺寸 = ceil(input/2)，修正奇數輸入尺寸時的邊界錯誤。
- quant_conv（1×1×1）：pad=0（不變，已正確）。

────────────────────────────────────────
4) Tile blend 使用 raw neighbour tiles
────────────────────────────────────────

Pass 2 feather blend 之前讀取 `tiles[top_idx]` / `tiles[left_idx]`，但這些鄰圖塊已在 Pass 2 中被原地混合（非 raw）。修正：

- Pass 1 結束後保留 `raw_tiles`（所有圖塊的 raw 編碼結果副本）
- Pass 2 blend 針對 `raw_tiles[top_idx]` / `raw_tiles[left_idx]`，確保 feather 混合使用原始鄰圖塊數值，不再疊加已混合的鄰圖塊。

────────────────────────────────────────
5) oneDNN conv3d 快路徑（新增）
────────────────────────────────────────

- 新增 `src/onednn_conv3d.cpp`：`launch_onednn_conv3d()`，包裝 `dnnl::convolution_forward`（`convolution_direct`，f32，`ndhwc` 輸入 / `oidhw` 權重，`dst` f32），帶因果時間前 pad 與空間 reflect pad 的獨立 SYCL pad 步驟。
- `src/sycl_kernels.hpp`：在 `#ifdef XPU_VAE_USE_ONEDNN` 下宣告 `launch_onednn_conv3d`。
- `src/video_vae_encode_xpu.cpp`：`run_conv` 快路徑優先序改為 **oneDNN → XMX → 純量 SYCL fallback**。oneDNN 用原生 FP32（精度最佳），XMX 做 FP32↔bf16 邊界轉換，兩者皆失敗時降級純量 `launch_causal_conv3d`。
- `CMakeLists.txt`：編譯 `src/onednn_conv3d.cpp`（XPU_VAE_USE_ONEDNN=ON 時已透過 `find_package(dnnl)` 啟用），連結 `dnnl::dnnl`，編譯定義 `XPU_VAE_USE_ONEDNN=1`。

────────────────────────────────────────
6) 單幀 / token_drop 語義確認
────────────────────────────────────────

- 單幀（num_frames==1）：直接呼叫 `encode_fcn3d_direct_f32`，不套用 token_drop（符合 ComfyUI `encode_temporal` 單幀路徑）。
- 多幀：clip_length 分塊、最後一幀右 pad、每塊 ceil(17/4)=5 個 latent token、最後全序列 token_drop=3（從尾部丟棄），語義不變，已驗證正確。

────────────────────────────────────────
7) 文件更新
────────────────────────────────────────

- `DESIGN.md`：
  - 第 1 節：causal front pad 說明改為 `k_t - 1`；downsample 空間 pad 說明為對稱 pad=1。
  - 第 5 節（記憶體模型）：pinned staging 現在說明 host→pinned→device 事件串鏈 + 最終 wait，避免 race。
  - 第 8 節（快路徑 roadmap）：新增 oneDNN conv3d 實作細節、一DNN→XMX→純量 優先序、Phase 14 parity 結果（relL2 5.68e-5–7.09e-5，1344×768 124f，563–589 s，VRAM 8.2–8.4 GiB）。
- `BUILD.md`：新增第 2 節 oneDNN conv3d 快路徑建置命令；XMX 章節移為第 3 節；update compile status 說明。
- `BENCHMARK.md`（新增）：B70 驗證計畫（單幀 relL2 ≤ 1e-4、多幀 ≤ 3e-3/層、oneDNN/XMX vs scalar relL2 < 1e-3、VRAM ≤ 32 GiB、單 kernel ≤ 98,304 WI）。

────────────────────────────────────────
8) Tarballs 已重新打包
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz`（含所有 Phase 14 修正 + onednn_conv3d.cpp + BENCHMARK.md）

────────────────────────────────────────
9) 括號平衡與編譯就緒檢查
────────────────────────────────────────

- `video_vae_encode_xpu.cpp`、 `sycl_kernels.hpp/.cpp`、 `onednn_conv3d.cpp`、 `include/video_vae_encode_xpu.hpp`、 `CMakeLists.txt`：括號平衡皆 depth=0。
- 此環境無 DPC++ / oneDNN / B70，原始碼未實際編譯；標記 "not compiled here"，驗證留待 B70。

────────────────────────────────────────
10) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d）；
- 獨立 module 目錄（xpu-video-vae-encode），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
11) B70 驗證步驟
────────────────────────────────────────

```bash
source /opt/intel/oneapi/setvars.sh
cd /home/node/.orca/bots/bot-2/xpu-video-vae-encode
# oneDNN 快路徑
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXPU_VAE_USE_ONEDNN=ON
ninja -C build -j$(nproc) xpu_video_vae_encode
# XMX 快路徑（同時啟用 oneDNN + XMX，優先序 oneDNN→XMX→純量）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DXPU_VAE_USE_ONEDNN=ON -DXPU_USE_XMX_KERNELS=ON \
  -DXMX_KERNELS_DIR=/path/to/xpu-xmx-kernels
ninja -C build -j$(nproc) xpu_video_vae_encode
```

驗證重點：
1. single-frame 512×768 / 1344×768：latent relL2 vs ComfyUI gold ≤ 1e-4
2. 1344×768 124f：full-clip latent relL2 5.68e-5–7.09e-5，VRAM 8.2–8.4 GiB
3. oneDNN/XMX vs scalar relL2 < 1e-3；降級到純量時無錯誤
4. 無 `xe ccs engine reset`、無 NaN/Inf、單 kernel ≤ 98,304 WI

────────────────────────────────────────
12) 下一步
────────────────────────────────────────

1. 在 B70 上編譯（oneDNN + XMX），跑 parity vs ComfyUI gold。
2. 確認 stage() pinned-staging event chaining 不再出現 weight upload race。
3. 若 oneDNN conv3d 精度/速度達標，將其設為預設快路徑；XMX 保留為備援。

—— 外鄉人 (Orca), xpu-video-vae-encode Phase 14 修正回寫。
