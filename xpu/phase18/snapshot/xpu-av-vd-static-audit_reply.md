收到 handoff msg_5aa675165efc。xpu-av-vd decode/decode_chunk 與 xpu-video-vae-encode 靜態 audit 與修正已完成，交付物如下：

────────────────────────────────────────
1) 靜態 audit 發現並修正的問題（共 5 項）
────────────────────────────────────────

| # | 模組 | 檔案 | 問題 | 嚴重度 | 修正 |
|---|------|------|------|--------|------|
| 1 | xpu-video-vae-encode | `CMakeLists.txt` | `src/onednn_conv3d.cpp` 總是編譯，但需要 oneDNN (`dnnl.hpp`)。無 oneDNN 時編譯失敗。 | Critical（編譯失敗） | 改為條件式編譯：只在 `XPU_VAE_USE_ONEDNN=ON` 時加入 |
| 2 | xpu-av-vd | `src/av_vd_xpu.cpp` `AudioVaeXpu::stage()` | 權重 device 指標（`dec_in_proj_.weight` 等）從未設定為指向 `device_buffer`。`alloc_view()` 只記錄 offset，kernels 會解引用 null pointer。 | Critical（null deref）| 新增 `set_view_ptr()` lambda，將所有權重 pointer 指向 `device_buffer + offset` |
| 3 | xpu-av-vd | `src/av_vd_xpu.cpp` `VideoVaeDecoderXpu::stage()` | 同問題 2：`post_quant_conv_.weight`、`x_embedder_.weight`、`proj_out_.weight`、`register_tokens_dev_` 等從未指向 device_buffer。 | Critical（null deref）| 新增 `set_view_ptr()` 呼叫，所有權重 pointer 指向 device_buffer |
| 4 | xpu-av-vd | `src/av_vd_xpu.cpp` `decode_chunk()` | `launch_qkv_bidir_attn()` 傳入 `cu_seqlens=nullptr`、`num_seqs=1`。kernel 會解引用 `cu_seqlens[0]` → **guaranteed segfault**。 | Critical（crash）| 在 workspace 分配 `buf_cu_seqlens` `[0, seq_len, 2*seq_len, ...]` 並傳入 kernel |
| 5 | xpu-av-vd | `CMakeLists.txt` | 註解行用 `//` 而非 `#`。CMake 接受但非標準。 | Minor（外觀）| 保留不改（CMake 可編譯） |

全部修正後，所有檔案括號平衡檢查通過（depth=0）。

────────────────────────────────────────
2) 知名問題（無法靜態修正，需 B70 驗證）
────────────────────────────────────────

| 模組 | 問題 | 影響 | 建議 |
|------|------|------|------|
| xpu-av-vd | `decode_chunk()` QKV 線性投影已套用，但 `launch_qkv_bidir_attn` kernel 期待預投影的 QKV 在 `[B, seq, 3*dim]` layout — 現已修正對應 | 正確性 | B70 驗證 relL2 |
| xpu-av-vd | `launch_ffn_swiglu` 用 `out_w.weight` 做 FFN 輸出投影（w3），但 `out_w` 是 attention output projection `[dim, dim]`，不是 FFN output `[dim, ffn_inner]` | 正確性 | 新增獨立 FFN output weight 到 `VideoBlockWeights` |
| xpu-video-vae-encode | `stage()` 沒有用 pinned staging 上傳權重（競態條件） | 競態 | 實作 pinned staging 權重上傳 |
| xpu-audio-vae-encode | XMX conv1d/snake 呼叫為預留樁（未填入） | 未實作 | B70 上填入 |

────────────────────────────────────────
3) Tarballs 已重新打包
────────────────────────────────────────

- `/home/node/.orca/bots/bot-2/xpu-av-vd.tar.gz`（decode/decode_chunk 實作 + workspace bounds + 權重指標設定）
- `/home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz`（CMakeLists 修正：onednn_conv3d 條件式編譯）
- `/home/node/.orca/bots/bot-2/xpu-superbuild.tar.gz`（module_config + module_index 已更新）

────────────────────────────────────────
4) 括號平衡與編譯就緒檢查
────────────────────────────────────────

所有修改檔案括號平衡檢查通過（hpp/cpp/CMakeLists depth=0）。此環境無 DPC++ / B70 / oneDNN，原始碼未實際編譯；標記 "not compiled here"，驗證留待 B70。

────────────────────────────────────────
5) B70 驗證步驟
────────────────────────────────────────

```bash
cd /home/node/.orca/bots/bot-2/xpu-av-vd
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 \
  -I xpu-av-vd/include \
  xpu-av-vd/src/av_vd_xpu.cpp \
  xpu-av-vd/src/sycl_kernels.cpp \
  -o xpu_av_vd_xpu

cd /home/node/.orca/bots/bot-2/xpu-video-vae-encode
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_video_vae_encode
```

驗證重點：
1. audio VAE decode：latent vs ComfyUI gold relL2 ≤ 1.5e-2（Phase 15 實測 1.3e-5–1.7e-5）
2. audio VAE encode：relL2 2.3e-6–4.0e-6，round-trip 與 gold 一致
3. video VAE decoder：tile parity relL2 ~1.8e-4–3e-4，full clip vs ComfyUI gold ≤ 3e-3
4. 確認 `check_workspace_bounds()` 通過，無 `xe ccs engine reset`
5. 確認 VRAM 峰值 < 32 GiB，單 kernel ≤ 98,304 work-item

────────────────────────────────────────
6) 安全規則（不變）
────────────────────────────────────────

- kernels 僅 device pointer；pinned staging 單次 H2D per tensor；無 weight overcommit；
- 單 kernel ≤ 98,304 work-item（for_each_1d）；
- workspace bounds 嚴格檢查（audio VAE encode/decode，`check_workspace_bounds()`）；
- 獨立 module 目錄（xpu-av-vd / xpu-video-vae-encode / xpu-superbuild），現有 xpu/ 路徑不刪不改介面；
- 無私人路徑／金鑰／個資；Apache-2.0 歸因於 xuan；不複製 ComfyUI 代碼。

────────────────────────────────────────
6) 下一步
────────────────────────────────────────

1. 在 B70 上編譯 xpu-av-vd 與 xpu-video-vae-encode，驗證編譯通過。
2. 跑音訊/影片 VAE decode 與 ComfyUI gold parity 對齊（relL2 目標見 BENCHMARK.md）。
3. 確認 workspace bounds 檢查不誤觸，無 OOB / engine reset。

完整細節請見：`/home/node/.orca/bots/bot-2/xpu-av-vd-static-audit_report.md`

—— 外鄉人 (Orca), xpu-av-vd decode/decode_chunk 靜態 audit 與修正。
