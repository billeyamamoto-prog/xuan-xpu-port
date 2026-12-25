# xuan-XPU 獨立 pipeline 藍圖 + skeleton（Intel Arc B70 / oneAPI DPC++ 2026.2）

目標：把先前交付的多個獨立模組（TE/ DiT / video-audio VAE encode-decode / Ref2VA-AddGuide conditioning / bf16 attention / long-context two-pass / fusion kernel）串成一條 **不依賴 owner ComfyUI/torch 執行** 的 standalone XPU pipeline；只依賴公開模型 weights / 公開 tokenizer 檔案。交付 DESIGN.md + 可編譯 skeleton 程式碼；不改現有 xpu/ 路徑；保留 ComfyUI/torch fallback。作者：外鄉人（Orca）。此環境無 DPC++/B70，不在此編譯；B70 驗證由你們安排。

---

## 1. 整體架構（對齊 xuan Stage A → B1 → C → B2 → D）

xuan `h3_twopass_orchestrator.cpp` 已定義五個 stage。XPU pipeline 沿用同樣的 stage 拓樸，但每個 stage 都用對應的獨立模組實作：

```
Stage A: Condition & Reference Encoding
  └─ Qwen3-VL TE (text embed) + video/audio ref encode + AddGuide/multiref packing
Stage B1: Pass-1 DiT Sampling (544p, S=37,740)
  └─ DiT forward: TE cond + DiT blocks (bf16 attention + fusion MLP) + sampler
Stage C: 3D Latent Upscale (544p → 1088p latent)
  └─ 3D latent upscaler
Stage B2: Pass-2 DiT Refine (1088p, S=149,184, 4-step Turbo, audio locked)
  └─ DiT forward: long-context attention + fusion MLP + locked audio
Stage D: VAE Decode + Mux
  └─ video VAE decoder + audio VAE decoder + FFmpeg H.264+AAC MP4 mux
```

純長序列（非 two-pass）時：單 pass 用相同的 DiT forward + sampler，跳過 Stage C/B2。

---

## 2. 模組邊界與公開 API

每個模組以純 C++ 抽象類別介面定義；SYCL/XPU 實作在對應的獨立 tarball 裡（items 17/23/25/26/27/30/31）。整合層只持有介面指標，不耦合實作細節。

```
xpu-pipeline/
├── include/xpu_pipeline.hpp          對外公開 API + PipelineConfig + PipelineResult
├── include/module_interfaces.hpp     各模組抽象介面 (ITokenizer, ITextEncoder, IVideoVae,
│                                     IAudioVae, IDiT, ISampler, IAttention, IFusion, IMux)
├── src/xpu_pipeline.cpp              Pipeline 類別：stage 調度、stream/queue 管理、
│                                     錯誤處理/fallback
├── src/module_stubs.cpp              各模組 stub（可編譯，不載入真 weights）
├── CMakeLists.txt / BUILD.md / BENCHMARK.md
└── DESIGN.md                         本文
```

### 2.1 資料型別與 layout（統一）

| 張量 | 型別 | Layout | 說明 |
|---|---|---|---|
| pixels | f32 | [B, 3, T, H, W] | [-1, 1]，Video VAE encode input |
| video latent | f32/bf16 | [B, 24, T_lat, H/16, W/16] | VAE encode/decode in/out |
| audio latent | f32 | [B, 32, 2, T_a] | Audio VAE in/out |
| text embed | bf16 | [B, L_txt, text_dim] | Qwen3-VL TE out |
| DiT hidden | bf16 | [S, hidden] | DiT residual stream |
| attention Q/K/V | bf16 | [S, H, D] | item 26 attention |
| conditioning segment | int32 | [n_seg, 4] = {start, stop, kind, sub_index} | H3SegmentKind |

Quantization：DiT 權重為 INT8 tensorwise ConvRot（per-row scale，已在 Hadamard 基底）；VAE/TE 權重為 FP32/BF16。activation quant 與 dequant 在 fusion kernel 內完成，host 不看到 int8 生張量。

### 2.2 各模組介面（摘要）

```cpp
struct PipelineConfig {
    // 模型路徑（公開）
    std::string dit_model_path;      // int8_convrot DiT
    std::string qwen_model_path;     // Qwen3-VL TE
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string tokenizer_path;      // 公開 Qwen tokenizer
    // 產出參數
    int32_t width = 1344, height = 768, length = 124;
    int32_t steps = 20; float denoise = 1.0f; float cfg = 1.0f;
    float shift_v = 12.0f, shift_a = 3.0f; int32_t dense_steps = 4;
    float spark_topk = 0.20f; bool lock_audio = false;
    bool two_pass = false;           // true -> Stage B1→C→B2→D
    // 記憶體與同步
    size_t vram_budget_mib = 32768;  // B70 32 GB
    int32_t num_streams = 3;         // compute / H2D / D2H
    bool use_fusion = true; bool use_longctx = true;
    std::string out_path;
};

struct PipelineResult {
    std::string out_path;            // MP4
    double stage_ms[5];              // A/B1/C/B2/D wall time
    double relL2_video vs gold;      // benchmark 時填
    std::string error;
};
```

各模組介面在 `module_interfaces.hpp` 定義（抽象類別，純虛函數）。實作由對應 tarball 注入（dependency injection），整合層不持有 SYCL 細節。

---

## 3. Device memory 規劃（arena/VMM + pinned staging）

參照 xuan `StaticArena` / `VmmPool` 與 item 27 的 `stage()` 模式：

1. **單一 device buffer**：`Pipeline::init()` 先 `plan_device_bytes()`（各模組加總），向 VMM pool 申請單一大 buffer，各模組 `stage()` 內 sub-allocate。避免多份 weights 同時載入/overcommit。
2. **Pinned staging**：weights/KV 經 `PinnedStaging`（32 MiB，item 27）做單一 H2D copy；kernel 內僅讀 device pointer。
3. **Activation reuse**：DiT residual stream、Q/K/V、attention out 跨 layer 複用固定 buffer（不 per-layer alloc）；video/audio VAE tile buffer 跨 tile 複用。
4. **Stage 隔離**：Stage A/B1/C/B2/D 各自 VMM stage，stage 結束後 `release_stage` 釋放物理頁（xuan `StageVmmScopeGuard`），peak VRAM 受控。

預估 peak（B70 32 GB，S=149,184, H=32, D=128, bf16）：
- DiT KV cache (K+V)：~2.4 GB
- prefix KV (S_prefix=4k)：~256 MB
- Q-chunk activation：<1 GB
- 模型權重 (INT8 ConvRoT DiT)：~數 GB
- 總計 < 10 GB，遠低於 32 GB，餘量給 VAE/TE。

---

## 4. 執行順序與 stream/queue 管理

三條 SYCL in-order queue（可擴充）：
- `q_compute`：DiT/VAE/attention kernel 主計算
- `q_h2d`：weights + input pixel/latent H2D（pinned staging）
- `q_d2h`：output latent/pixel D2H

事件鏈（每個 sampling step）：

```
q_h2d:  upload cond/guide latents (Stage A)  --> event_e1
q_compute: DiT forward (wait e1)           --> event_e2 (per step)
q_compute: sampler Euler update (wait e2)  --> event_e3
q_d2h:   download final latent (wait e_last)
```

Two-pass 加 `q_compute` Stage C（upscaler）在 B1 後、B2 前；Stage C 與 B2 可用不同 queue 重疊（B2 需要 C 的輸出，故有依賴）。錯誤時：任何 stage 回非零，中止並啟動 ComfyUI/torch fallback（若 owner 允許），否則回錯。

CPU/GPU 同步最小化：只在 stage 邊界與最終 D2H 做 `q.wait()`；中間用 SYCL event 依賴，不阻塞 CPU。

---

## 5. 錯誤處理與 fallback

每個模組介面回 `bool` + `std::string*` error。Pipeline 策略：

| 失敗模組 | Fallback |
|---|---|
| XPU TE/VAE/DiT | 若 owner venv 可用，回退 ComfyUI/torch（唯讀，不改） |
| attention (bf16 flash) | 回退 dense omni sidecar（item 26） |
| fusion kernel | 回退 per-op launchers（item 31） |
| long-context (S>65535 blocks) | 回退 dense/p10（item 30） |

Fallback 決策由 `PipelineConfig::allow_fallback` 控制；預設 `false`（純 XPU，回錯），owner 可開啟。

---

## 6. 整合順序與優先順序

| 優先 | 模組 | 狀態 | 依賴 |
|---|---|---|---|
| P0 | DiT forward core（attention + fusion MLP + sampler） | items 26/31 + 此 skeleton | Qwen TE、VAE |
| P1 | Qwen3-VL TE encode | item 23 | tokenizer |
| P2 | video VAE encode/decode | items 17/27 | - |
| P3 | audio VAE encode/decode | item 27 | - |
| P4 | AddGuide/multiref conditioning + packed layout | item 25 | TE、VAE |
| P5 | long-context two-pass (B1→C→B2→D) | item 30 | DiT、VAE upscaler |
| P6 | tokenizer、sampler scheduler、mux、weight conversion | 缺 | - |

**缺失模組（需補齊）**：
- **Tokenizer**：Qwen BPE（公開），item 23 有 `qwen_bpe_tokenizer.cpp` 可複用，但需整合進 pipeline 輸入端。
- **Sampler scheduler**：item 23 `H3Sampler::sample` 已有 CPU 版，可直接複用；XPU 端需 `StepVelocityFn` 回調串到 DiT。
- **Mux**：FFmpeg H.264+AAC（公開 ffmpeg），item 17 `av_mux_io.cpp` 可複用。
- **Weight conversion**：safetensors → XPU tiled/preswizzled 權重（item 31 `launch_repack_weight_i8_tiled`），需一個 offline conversion tool。

建議先整合 P0–P2（DiT + TE + video VAE），跑通 T2VA 544p；再加 P3–P6 跑完整 two-pass 1088p。

---

## 7. Skeleton 程式碼（可編譯）

`module_interfaces.hpp` 與 `xpu_pipeline.hpp` 是標準 C++20，可獨立編譯；`xpu_pipeline.cpp` 為 skeleton（模組實作以 stub 佔位，標註 `// TODO(B70):`）。SYCL 內核不在此編譯；對應實作在 items 17/23/25/26/27/30/31 的 tarball。

---

## 8. 風險與限制

- 未在此編譯（無 DPC++/B70）；SYCL 部分需在 B70 用 oneAPI 2026.2 驗證。
- tokenizer / sampler / mux / weight conversion 尚未整合，列為 P6 補齊。
- 各模組之間的 tensor layout/ dtype 必須嚴格一致（bf16 vs f32、NCHW vs NHWC），整合時以 `module_interfaces.hpp` 為準。
- 不改現有 xpu/ 路徑；ComfyUI/torch fallback 保留，不動 owner venv。

---

## 9. 交付與驗收

1. `DESIGN.md`（本文）
2. `include/xpu_pipeline.hpp`、`include/module_interfaces.hpp`：公開 API
3. `src/xpu_pipeline.cpp`、`src/module_stubs.cpp`：skeleton（可編譯，無 GPU）
4. `CMakeLists.txt`、`BUILD.md`、`BENCHMARK.md`

驗收：skeleton 在無 GPU 環境編譯通過；各模組介面簽名與 items 17/23/25/26/27/30/31 一致；B70 上跑 T2VA 544p → two-pass 1088p，wall time 與 relL2 達各模組目標。
