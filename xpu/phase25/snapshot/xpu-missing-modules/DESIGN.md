# xuan-XPU 缺失模組：tokenizer / sampler / mux / weight conversion

目標：補齊 xuan-XPU 獨立 pipeline 尚缺的四個 host-side 模組，全部**公開資訊**、可在 host 上編譯/執行（不需 B70 / DPC++），獨立於現有 xpu/ 路徑，不改現有路徑：

1. **Tokenizer**：Qwen BPE tokenizer + prompt formatting（公開 Qwen tokenizer 檔案格式 vocab.json / merges.txt / 特殊 token）。
2. **Sampler scheduler**：對齊 xuan / ComfyUI 的 Euler 與 res_multistep（sigma schedule、audio/video latent、CFG）。
3. **Mux**：mp4 + wav/audio 封裝（ffmpeg/av 子行程呼叫，或純 C++ 介面；B70 無 owner 套件時可用系統 ffmpeg）。
4. **Weight conversion**：safetensors → tiled/preswizzled/device layout 轉換工具（INT8 ConvRot、TE INT8、VAE），含驗證 / round-trip 測試構想。

交付：DESIGN.md + 可編譯/可執行原型 + API + 風險 + 測試計畫。作者：外鄉人（Orca）。此環境無 DPC++ / B70，host 程式碼可先編譯測試；B70 驗證由你們安排。

---

## 1. 模組概覽與介面約定

所有模組以純 C++20 抽象介面定義，實作可選 C++ 或 Python（python/ 目錄）。資料交換以 host buffer（std::vector / 記憶體映射檔）為主，權重轉換輸出 safetensors 或 raw binary，供 XPU runtime（item 33 pipeline）直接 mmap / stage。

| 模組 | 輸入 | 輸出 | 依賴 |
|---|---|---|---|
| Tokenizer | 文字 prompt + vocab.json / merges.txt | token_ids [S] int32 | 無（純 host） |
| Sampler | sigmas schedule、latent 初始化、step velocity 函式 | video/audio latent 階段結果 | 無（純 host） |
| Mux | video pixels [B,3,T,H,W] + audio PCM [B,2,N] | MP4 (H.264+AAC) | ffmpeg (系統工具) |
| Weight conversion | safetensors (xuan/ComfyUI 格式) | tiled/preswizzled raw binary + meta.json | 無（純 host，safetensors mmap 讀取） |

---

## 2. Tokenizer（Qwen BPE + prompt formatting）

### 2.1 設計
- 讀取 `vocab.json`（token → id）與 `merges.txt`（BPE 合併規則，依序），以及特殊 token（im_start / im_end / 視訊/音訊佔位符等，ComfyUI Qwen-VL 格式）。
- 實作 Byte-level BPE：預設用 `gpt2` 式 byte 映射（bytes_to_unicode），依合併規則順序貪婪合併。
- 支援 ChatML 式 prompt 模板（system / user / assistant），以及 ComfyUI Qwen-VL 視訊提示格式（`<|ref|>video` / `<|ref|>image` 等佔位符轉為特殊 token id）。
- 輸出 `token_ids [S] int32`，供 XPU TE（item 23）直接消費；不依賴 transformers / sentencepiece。

### 2.2 API（C++）
```cpp
struct QwenTokenizerConfig {
    std::string vocab_json;      // 公開 vocab.json 路徑
    std::string merges_txt;      // 公開 merges.txt 路徑
    std::string special_tokens;  // 可選：特殊 token json
    bool add_special_tokens = true;
};

class QwenTokenizer {
public:
    bool load(const QwenTokenizerConfig&, std::string* err);
    bool encode(const std::string& text,
                std::vector<int32_t>& token_ids,
                std::string* err) const;
    bool encode_chat(const std::vector<std::pair<std::string,std::string>>& messages,
                     std::vector<int32_t>& token_ids,
                     std::string* err) const;  // ChatML
    int32_t vocab_size() const;
    int32_t token_id(const std::string& tok) const;
    bool is_loaded() const;
};
```

### 2.3 測試向量
- 以公開 `gpt2` / `qwen` 合併規則對已知字串（例如 "hello world"）做 encode，與 `tokenizers` 库結果位元組一致（relL2 = 0，exact match）。
- 特殊 token `<|endoftext|>` 等 id 與 vocab.json 一致。

---

## 3. Sampler scheduler（Euler / res_multistep，對齊 xuan / ComfyUI）

### 3.1 設計
參照 xuan `src/models/h3/h3_sampler.cpp` 與 ComfyUI `ModelSamplingDiscreteFlow` / `KSampler`：
- `build_discrete_flow_table_1000(shift)`：1000-entry DiscreteFlow sigma table。
- `simple_scheduler_from_table(table, steps)`：等間距取樣，末點補 0。
- `time_shift_sigma(sigma, from_shift, to_shift)`：flow shift 轉換。
- 雙時鐘 (dual-clock)：video sigma_v 與 audio sigma_a 分開（shift_v / shift_a），`t = 1 - sigma`。
- Euler 更新：`x_next = x + (sigma_next - sigma) * v_pred`。
- res_multistep（ComfyUI KSampler `euler_annealed` / `heun` 變體）：可選更高階整合，預設 Euler（xuan 預設）。
- CFG：`v = v_uncond + cfg * (v_cond - v_uncond)`（合併至 step velocity 函式之外，sampler 僅負責 sigma 與 x 更新）。
- lock_audio：audio 固定為 `audio_init`（bit-exact，bit-compare 與 B1）。

### 3.2 API（C++）
```cpp
struct SamplerConfig {
    int32_t steps = 20;
    float denoise = 1.0f;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int32_t dense_steps = 4;
    float spark_topk = 0.20f;
    bool lock_audio = false;
    bool reuse_kv = false;
    std::string sampler = "euler";   // euler | heun | res_multistep
};

struct StepTimestepMap {
    int32_t step = 0;
    float sigma_v = 0, sigma_v_next = 0;
    float sigma_a = 0, sigma_a_next = 0;
    float t_v = 0, t_a = 0;
    float t_vcond = 0.999f, t_acond = 1.0f;
    int32_t idx_v = -1, idx_a = -1;
    int32_t idx_vcond = -1, idx_acond = -1;
};

class SamplerScheduler {
public:
    bool build_schedule(const SamplerConfig&,
                        std::vector<float>& sigmas_v,
                        std::vector<float>& sigmas_a,
                        std::vector<StepTimestepMap>& step_maps,
                        std::string* err);
    bool euler_step(float* video_x, const float* v_pred_video, size_t video_numel,
                    float sigma_v, float sigma_v_next,
                    float* audio_x, const float* v_pred_audio, size_t audio_numel,
                    float sigma_a, float sigma_a_next, bool lock_audio,
                    std::string* err);
    int32_t total_steps() const;
};
```

### 3.3 測試向量
- 與 xuan `build_simple_sigmas(steps=20, denoise=1.0, shift_v=12.0)` 輸出位元組一致（relL2 = 0）。
- `time_shift_sigma` 與 ComfyUI `time_shift_sigma` 對已知 sigma 輸出一致。
- 鎖音（lock_audio）時 audio latent bit-exact 不變。

---

## 4. Mux（mp4 + wav/audio）

### 4.1 設計
- 首選：呼叫系統 `ffmpeg`（B70 通常預裝；owner venv 不需安裝套件）。子行程傳入 rawvideo（RGB24）+ 音訊 PCM（f32le/s16le），輸出 H.264 + AAC MP4。
- 後備：純 C++ 介面僅做容器協議（不實作完整 MP4 編碼，因專利/複雜度），文件說明需 ffmpeg。
- 輸入：video pixels [B,3,T,H,W] f32 [0,1]（host，由 VAE decoder 輸出），audio PCM [B,2,N] f32 [-1,1]（由 audio VAE decode 輸出）。
- 輸出：單一 MP4 檔案。

### 4.2 API（C++）
```cpp
struct MuxConfig {
    std::string ffmpeg_bin = "ffmpeg";   // 系統 ffmpeg 路徑
    int32_t fps = 24;
    std::string vcodec = "libx264";
    std::string acodec = "aac";
    std::string pix_fmt = "yuv420p";
    int32_t audio_sample_rate = 32000;
    std::string preset = "medium";
    std::string crf = "18";
};

class Muxer {
public:
    bool mux(const float* video_rgb, int32_t B, int32_t T, int32_t H, int32_t W,
             const float* audio_pcm, int32_t audio_channels, int32_t audio_samples,
             const std::string& out_path,
             const MuxConfig& cfg, std::string* err);
};
```

### 4.3 測試
- 以合成 RGB 渐变 + 正弦波音訊，輸出 MP4，用 `ffprobe` 驗證有音視訊流、時長正確。
- 缺少 ffmpeg 時回報明確錯誤（不崩潰）。

---

## 5. Weight conversion（safetensors → tiled/preswizzled device layout）

### 5.1 設計
讀取 xuan / ComfyUI safetensors 權重，轉為 XPU runtime 直接 mmap / stage 使用的 device layout：
- **INT8 ConvRot**（DiT / TE）：`w_rowmajor [N,K] int8` → tiled `[n_tiles, k_tiles, 128, 64]` bf16 storage，保留 `weight_scale [N] f32`、`comfy_quant` JSON。選擇性 preswizzle（XOR 紓解 LDS bank 衝突，xuan `repack_weight_i8_tiled_kernel` 邏輯的主機版）。
- **TE INT8**（Qwen3-VL 文字編碼器）：相同 tiled/preswizzle 處理，保留 per-channel scale。
- **VAE**（FP32/BF16 conv1d / conv_transpose1d / linear）：直接 fp32 → bf16（選擇性），保留 bias。
- 輸出：`converted.safetensors`（tiled 張量）+ `meta.json`（layout 參數：tile 大小、是否 preswizzled、per-tensor scale），供 XPU runtime `stage()` 直接 mmap。

### 5.2 API（C++）
```cpp
struct WeightConversionConfig {
    std::string input_safetensors;   // 來源（xuan / ComfyUI 格式）
    std::string output_safetensors;  // 目標（tiled layout）
    std::string output_meta_json;    // layout 元資料
    bool tile_weights = true;        // 啟用 128x64 tiling
    bool preswizzle = true;          // 啟用 LDS bank 紓解 swizzle
    int32_t tile_m = 128, tile_k = 64;
    bool convert_int8_convrot = true;
    bool convert_te_int8 = true;
    bool convert_vae_bf16 = false;   // VAE 轉 bf16（選擇性）
};

class WeightConverter {
public:
    bool convert(const WeightConversionConfig&, std::string* err);
    bool verify_roundtrip(const std::string& original,
                          const std::string& converted,
                          std::string* err);  // 反轉 tile/preswizzle 與原檔比較
};
```

### 5.3 測試
- round-trip：轉換後反轉 tile/preswizzle，與原 safetensors 位元組一致（relL2 = 0）。
- INT8 權重 scale 與 `comfy_quant` JSON 保留不變。
- 輸出 meta.json 可被 XPU runtime `stage()` 直接解讀。

---

## 6. 檔案版圖

```
xpu-missing-modules/
├── DESIGN.md                 本文
├── include/
│   ├── tokenizer.hpp         Qwen BPE tokenizer 介面
│   ├── sampler.hpp           Euler / res_multistep 排程器介面
│   ├── muxer.hpp             MP4 mux 介面
│   └── weight_converter.hpp  權重轉換介面
├── src/
│   ├── tokenizer.cpp         Qwen BPE 實作（純 C++20）
│   ├── sampler.cpp           Euler / res_multistep 實作
│   ├── muxer.cpp             ffmpeg 子行程呼叫實作
│   └── weight_converter.cpp  safetensors 轉 tiled/preswizzled 實作
├── python/
│   ├── tokenizer.py          Qwen tokenizer Python 版（快速原型）
│   ├── sampler.py            Euler / res_multistep Python 版
│   ├── muxer.py              ffmpeg subprocess Python 版
│   └── weight_converter.py   權重轉換 Python 版
├── tools/
│   ├── convert_weights       命令列工具 main（weight conversion）
│   ├── tokenize              命令列工具 main（tokenizer 測試）
│   └── sample_schedule       命令列工具 main（sigma schedule 印表）
├── CMakeLists.txt            host C++20 編譯（無 GPU 需求）
├── BUILD.md                  編譯說明
└── BENCHMARK.md              測試 / 驗收計畫
```

---

## 7. 風險與限制

- **Tokenizer**：Qwen BPE 與 `tokenizers` 库在 edge case（不常見 unicode、長合併鏈）上可能有微分歧；以公開 vocab/merges 為準，render 與 ComfyUI 對齊即可。
- **Sampler**：res_multistep / heun 與 ComfyUI 實作細節（betas、noise schedule）可能有微差；預設 Euler 與 xuan 一致，風險低。
- **Mux**：依賴系統 ffmpeg；B70 若未裝 ffmpeg 需先安裝或改用純 C++ MP4 寫入器（較複雜，後續）。
- **Weight conversion**：tiled/preswizzle 與 XPU runtime LDS 版面必須嚴格一致（tile_m=128, tile_k=64, swizzle 規則），轉換工具與 runtime 契約以 `meta.json` 為準；INT8 權重已在 Hadamard 基底，轉換時**不再 rotate 權重**（xuan 已修正此 bug）。
- 所有模組皆純 host，不需 B70 / DPC++，可在此環境編譯測試。

---

## 8. 交付與驗收

1. `DESIGN.md`（本文）
2. `include/*.hpp`：四個模組介面
3. `src/*.cpp`：四個模組實作（可編譯，無 GPU）
4. `python/*.py`：四個模組 Python 原型（快速驗證）
5. `tools/*`：命令列工具（convert_weights / tokenize / sample_schedule / mux）
6. `CMakeLists.txt`、`BUILD.md`、`BENCHMARK.md`

驗收：tokenizer 與公開 vocab/merges encode 位元組一致；sampler sigma 與 xuan `build_simple_sigmas` 位元組一致；mux 輸出 MP4 經 ffprobe 驗證；weight conversion round-trip 與原 safetensors 位元組一致。皆可在本 host 環境完成，不需 B70。
