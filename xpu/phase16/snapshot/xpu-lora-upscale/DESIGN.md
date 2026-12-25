# xuan-XPU LoRA / Turbo 4-step 與 Stage C latent upscale — Intel XPU 設計與原型

目標：把 xuan 的 Turbo LoRA 載入/合併（H3LoRAFolder）與 Stage C 3D 2x latent upscale（LatentUpscaler3D）移植到 Intel Arc B70（oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL，bf16 XMX 16x16x16 與 32x64x32），做成可在 XPU standalone pipeline（item 33）使用的獨立模組。全部基於公開資訊（xuan Apache-2.0 src/models/h3/h3_lora_fold.* 與 src/codecs/upscaler_3d/*；ComfyUI Turbo LoRA / latent upscaler 語義事實，不複製 ComfyUI 程式碼）。不改現有 xpu/ 路徑，保留 fallback。作者：外鄉人（Orca）。此環境無 DPC++ / B70，原型不在此編譯；B70 驗證由你們安排。

---

## 1. xuan 已有的對應（可直接複用語義）

### 1.1 LoRA / Turbo 4-step（src/models/h3/h3_lora_fold.*）
- 權重格式：INT8 tensorwise ConvRot（per-row scale，已在 Hadamard 旋轉基底，**不再 rotate 權重**；xuan 已修正此 bug）。BF16 權重（token_refiner.* 等）也支援。
- 每個 DiT layer 有 4 個線性投影：qkv_proj、out_proj、fc1、fc2（H3BlockFoldTargets）。LoRA 權重為 BF16 lora_A [rank, K] / lora_B [N, rank] + alpha（scale = alpha / rank）。
- 折疊公式：W' = W + (alpha/rank) · (B @ A)，W 先 dequant（INT8 → f32，× weight_scale，inverse Hadamard ConvRot）→ FP32 加上 LoRA delta → 再 ConvRot + quant 回 INT8。xuan 的 fold_targets_inplace 會 dequant→unrotate→accumulate→requant→pack btiled，整個在 device 上完成，短路 strength == 0（0 ms）。
- Tensor 前綴：diffusion_model.<prefix> / model.diffusion_model.<prefix> / transformer.<prefix> / <prefix>；LoRA key 為 <prefix>.lora_A.weight / .lora_B.weight（或 .lora_down / .lora_up）+ .alpha。
- 安全：拒絕 INT4/NF4/AWQ/GPTQ/qweight/qzeros/.g_idx / packed I32 2D weight（xuan check_lora_lossless_quant_policy）。

### 1.2 Stage C 3D latent upscale（src/codecs/upscaler_3d/*）
- 輸入：latent [B, 24, t, in_h, in_w] f32（BF16 存儲），輸出 [B, 24, t, out_h, out_w] f32（2x 空間 upscale，544p→1088p latent）。
- 結構：in_res_blocks / in_temporal_blocks / out_res_blocks / out_temporal_blocks，每個 block 有 GroupNorm(32) + 3D Conv + 線性投影（emb_proj）+ SiLU；temporal conv（depthwise + pointwise）；最後 conv_out + pixel_shuffle_2x。
- 工作流程（per spatial/temporal slab，slab_frames=16，halo）：denorm latent → patch embed → per-block GroupNorm+SiLU+3D conv+residual → temporal conv → post norm → conv_out → pixel_shuffle_2x → renorm → 輸出。RoPE 不用於 upscaler（僅 DiT 用）。
- 記憶體：L3-tiled im2col + BF16 GEMM，col_tile ≤ 36 MiB，acc_tile ≤ 16 MiB（64 MiB L3 內），stage 整個 upscaler 進 VmmPool (< 8 GiB for 124f 1088p latent)。
- CPU reference：cpu_conv3d_naive_ncthw / cpu_trilinear_upsample3d_ndhwc / cpu_pixel_shuffle_2x_ndhwc 作 parity oracle。

---

## 2. 模組版圖

```
xpu-lora-upscale/
├── DESIGN.md                 本文
├── include/
│   ├── lora_fold_xpu.hpp     LoRA/Turbo fold 公開 API
│   └── upscaler_3d_xpu.hpp   Stage C 3D latent upscale 公開 API
├── src/
│   ├── lora_fold_xpu.cpp     host driver：safetensors 讀取、prefix match、dequant/requant 編排
│   └── upscaler_3d_xpu.cpp   host driver：slab 規劃、權重 stage、slab 迴圈 dispatch
├── CMakeLists.txt / BUILD.md / BENCHMARK.md
└── DESIGN.md                 本文
```

與現有 module 的關係：
- 與 item 23（Qwen3-VL TE）、item 27（audio/video VAE）、item 33（pipeline）獨立；LoRA fold 作用於 DiT 權重（在 DiT stage 前/後呼叫），Stage C 作用於 B1 輸出 latent（在 B1→B2 之間）。
- 與 item 26（bf16 attention）和 item 31（fusion kernel）互補：LoRA fold 用於權重預處理，Stage C 用於 544p→1088p latent 放大。
- 不改現有 xpu/ 路徑；作為 `use_lora` / `use_stage_c` 開關下的替代/補充 primitive。

---

## 3. 公開 API

```cpp
namespace xpu_lora_upscale {

// ===========================================================================
// 1. LoRA / Turbo 4-step fold（host driver，device kernels 在 sycl 端）
// ===========================================================================

struct LoRALinearTarget {
    std::string model_prefix;      // e.g. "blocks.0.attn.qkv_proj"
    const int8_t* qdata_device = nullptr;   // [tiled_weight_i8_bytes(N,K)] device
    const float*  weight_scale_device = nullptr; // [N] f32
    int32_t N = 0, K = 0, convrot_group = 256;
    bool weight_preswizzled = false;
};

struct LoRASpec {
    std::string path;          // LoRA safetensors 路徑（公開）
    float strength = 1.0f;     // 強度；0.0f 時短路（0 ms）
    bool is_turbo = false;     // Turbo LoRA 4-step
};

struct LoRAFoldConfig {
    std::vector<LoRASpec> loras;           // 多 LoRA 合併 fold（single-quantization）
    int32_t convrot_group = 256;           // 64 或 256
    bool preswizzle = true;                // 目標權重 tiled 佈局是否 preswizzled
    bool debug_rowmajor = false;           // 是否輸出 row-major INT8 供數值檢查
};

class LoRAFolderXpu {
public:
    LoRAFolderXpu() = default;
    ~LoRAFolderXpu() = default;
    LoRAFolderXpu(const LoRAFolderXpu&) = delete;
    LoRAFolderXpu& operator=(const LoRAFolderXpu&) = delete;

    // 探測 DiT 權重（host mmap，0 GPU），回報每個 layer 的 4 個 linear target。
    bool probe_dit_targets(const std::string& dit_safetensors,
                           const class DiTConfigXpu& cfg,   // 與 item 23/33 對齊的 DiT config
                           std::vector<H3BlockFoldTargets>& blocks,
                           std::string* err = nullptr);

    // 單次 fold：dequant→unrotate→accumulate LoRA delta→requant→pack btiled，in-place。
    // strength == 0 時短路（0 ms）。multi-LoRA 時 dequant 一次、累積所有 delta、requant 一次。
    bool fold_inplace(queue& q,
                      const std::vector<LoRALinearTarget>& targets,
                      float strength,
                      hipStream_t stream,
                      std::string* err = nullptr);

    // 便利：fold 單一 block（4 個 projection），可選 debug 輸出 row-major INT8。
    bool fold_single_block(queue& q,
                           const H3BlockFoldTargets& block,
                           float strength,
                           hipStream_t stream,
                           std::string* err = nullptr);

    bool is_ready() const noexcept { return ready_; }
    void release();

private:
    bool ready_ = false;
};

// ===========================================================================
// 2. Stage C 3D latent upscale（host driver，device kernels 在 sycl 端）
// ===========================================================================

struct Upscaler3DConfig {
    int32_t in_channels = 24, out_channels = 24;
    int32_t model_channels = 0, emb_channels = 0;
    int32_t num_groups = 32;
    int32_t in_res_blocks = 0, in_temporal_blocks = 0;
    int32_t out_res_blocks = 0, out_temporal_blocks = 0;
    int32_t temporal_kernel = 0;
    int32_t slab_frames = 16;
    float norm_eps = 1e-5f;
};

struct UpscalerVramBudget {
    size_t weights_bytes = 0;
    size_t persistent_act_bytes = 0;
    size_t slab_scratch_bytes = 0;
    size_t l3_im2col_col_bytes = 0;
    size_t l3_im2col_acc_bytes = 0;
    size_t blas_workspace_bytes = 0;
    size_t total_stage_bytes = 0;
    size_t vmm_aligned_bytes = 0;
};

class LatentUpscaler3DXpu {
public:
    LatentUpscaler3DXpu() = default;
    ~LatentUpscaler3DXpu() = default;
    LatentUpscaler3DXpu(const LatentUpscaler3DXpu&) = delete;
    LatentUpscaler3DXpu& operator=(const LatentUpscaler3DXpu&) = delete;

    // 探測 safetensors（host mmap，0 GPU），回報結構與 latents_mean/std。
    bool load_and_probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }
    const Upscaler3DConfig& config() const noexcept { return cfg_; }

    // Stage C VRAM 預算（供 VmmPool allocate_stage）。
    UpscalerVramBudget estimate_vram_budget(int32_t batch, int32_t latent_t,
                                            int32_t in_h, int32_t in_w,
                                            int32_t out_h, int32_t out_w) const;

    // 將權重 + 工作區 stage 到 caller 的 VmmPool（單一 device copy）。
    bool stage_to_vmm(void* pool, int32_t max_batch, int32_t max_t,
                      int32_t max_in_h, int32_t max_in_w,
                      int32_t max_out_h, int32_t max_out_w,
                      hipStream_t stream, std::string* err = nullptr);

    // 執行全片 3D Latent Upscaler BF16 forward（slab 迴圈，halo 交疊）。
    // d_in_ncthw [B,24,t,in_h,in_w] f32 -> d_out_ncthw [B,24,t,out_h,out_w] f32。
    bool upscale_gpu(const float* d_in_ncthw, float* d_out_ncthw,
                     int32_t batch, int32_t t,
                     int32_t in_h, int32_t in_w,
                     int32_t out_h, int32_t out_w,
                     hipStream_t stream, std::string* err = nullptr);

    bool is_staged() const noexcept { return staged_; }
    void release();

private:
    bool loaded_ = false, staged_ = false;
    Upscaler3DConfig cfg_;
    // 權重/工作區 sub-alloc 指標（由 stage_to_vmm 填入，caller 擁有 VmmPool）。
    // 此處僅宣告；實際佈局與 item 33 VmmPool 對齊。
};

// ===========================================================================
// 3. Pipeline 整合輔助（純 host，無 GPU）
// ===========================================================================

// 建立 Stage C slab 計劃（mirror xuan build_temporal_slabs，SLAB=16, halo）。
std::vector<std::tuple<int32_t,int32_t,int32_t,int32_t>>  // (t0,t1,a,b)
plan_temporal_slabs(int32_t total_t, int32_t halo, int32_t slab_frames = 16);

// 檢查 LoRA/Turbo 是否啟用（strength > 0 且有 lora 路徑）。
bool lora_enabled(const std::vector<LoRASpec>& loras);

// Stage C 是否需要（two_pass 且出入解析度不同）。
bool upscale_needed(bool two_pass, int32_t in_h, int32_t in_w,
                    int32_t out_h, int32_t out_w);

}  // namespace xpu_lora_upscale
```

---

## 4. 核心 kernel 設計（SYCL，correctness-first）

### 4.1 LoRA fold（per matrix）
```
for each target (qkv/out/fc1/fc2 per layer):
  if strength == 0: skip (0 ms)
  1. dequant: int8 qdata [N,K] (btiled) × weight_scale [N] → f32 W [N,K]
     + inverse Hadamard ConvRot（group 64/256）→ W_orig [N,K] f32
  2. load LoRA A [rank,K] BF16, B [N,rank] BF16, alpha → delta = (alpha/rank)·(B@A) [N,K] f32
  3. W' = W + delta（FP32）
  4. requant: Hadamard ConvRot(W') → int8 q' [N,K] + scale' [N] f32
  5. pack btiled [n_tiles,k_tiles,128,64] int8，可選 preswizzle
```
- 數值：bf16 儲存，f32 累積；per-layer relL2 vs ComfyUI gold ≤ 3e-3（與 DiT 預算一致）。
- 記憶體：單矩陣暫存 W_f32 [N,K] + delta [N,K]（可從 scratch_arena 分配，或 transient hipMalloc/hipFree）。大模型（DiT 50 層 × 200 矩陣）建議逐矩陣 fold，不同時驻留全部。

### 4.2 Stage C 3D latent upscale（per slab）
```
for each slab (t0,t1) with halo [a,b]:
  1. denorm latent slab [B,24,slab_t,in_h,in_w] × latents_std + latents_mean
  2. patch embed → tokens [B, slab_t, H/16, W/16, C]
  3. per block: GroupNorm(32)+SiLU + 3D conv (L3-tiled im2col + GEMM) + emb_proj + residual
  4. temporal conv (depthwise + pointwise)
  5. post norm → conv_out → pixel_shuffle_2x → renorm → 輸出 [B,24,t_slab,out_h*2,out_w*2]
  6. 斜邊去重（halo 區段只取第一次寫入）
```
- 記憶體：per slab col_tile ≤ 36 MiB，acc_tile ≤ 16 MiB（64 MiB L3 內），輸出滑動視窗寫回。
- 數值：與 ComfyUI latent_upscaler.py（trilinear align_corners=False，pixel_shuffle）relL2 ≤ 3e-3。

---

## 5. 與現有 pipeline/longctx/sampler 的接口與整合順序

兩-pass Stage A→B1→C→B2→D：
1. Stage A：條件/參考編碼（TE/VAE encode，item 17/23/27）。
2. Stage B1：544p DiT 採樣（dense 前 k 步 + spark 後 n-k 步，**此處可選擇 fold Turbo LoRA 到 DiT 權重，strength=1.0，4-step**）。
3. Stage C：3D 2x latent upscale（B1 輸出 latent 544p → 1088p latent，slab 迴圈）。
4. Stage B2：1088p DiT refine（4-step Turbo，**audio 鎖死 bit-exact 與 B1 相同**，cond 路徑用 Stage C 輸出 + TE conditioning）。
5. Stage D：VAE 解碼 + mux（item 27）。

Dispatcher：
- 若 `use_lora && lora.strength > 0`：在 B1 前 fold LoRA 到 DiT 權重（in-place），B2 復用同一組已 fold 權重（不重複 fold）。
- 若 `two_pass`：B1 後呼叫 Stage C upscale_gpu，B2 使用 upscaled latent + locked audio。
- attention 用 item 26（bf16 flash），MLP 用 item 31（fusion），整體不改 dense/p10 路徑。

---

## 6. 效能模型（預期，B70 驗證）

| 模組 | 預期 | 依據 |
|---|---|---|
| LoRA fold（200 矩陣，DiT 50 層） | ~1–3 s 一次（strength > 0），可跨步復用 | per-matrix dequant/requant INT8，FP32 中間，XMX GEMM |
| Stage C（124f 1088p latent，slab=16） | ~2–5 s/clip | L3-tiled im2col + GEMM，slab 並行，記憶體 < 8 GiB |
| 兩-pass 1088p 124f | P1 ~430s + C ~5s + B2 ~400s ≈ 14 min/39f 等比 | 與 xuan README 10.1s/243f @147k 等比 |
| 品質：LoRA fold relL2 ≤ 3e-3/層；Stage C relL2 ≤ 3e-3 | 與 xuan 預算一致 |

---

## 7. 交付

1. `DESIGN.md`（本文）
2. `include/lora_fold_xpu.hpp`、`include/upscaler_3d_xpu.hpp`：公開 API
3. `src/lora_fold_xpu.cpp`、`src/upscaler_3d_xpu.cpp`：host driver（prototype，B70 編譯驗證）
4. `CMakeLists.txt`、`BUILD.md`、`BENCHMARK.md`

---

## 8. 風險與限制

- **未編譯驗證**（無 DPC++/B70）。XMX joint_matrix / oneDNN conv3d API 須在 oneAPI 2026.2 headers 上確認。
- LoRA 權重為 BF16，DiT 權重為 INT8 ConvRot；fold 時 dequant→FP32→requant，中間 FP32 臨時緩衝佔用額外記憶體（單矩陣，可控）。
- Stage C slab halo 邊界去重必須正確，否則縫合處會有明顯條紋。
- LoRA 與 DiT INT8 權重共享同一個 weight_arena，fold in-place 會修改權重；多 LoRA 切換需備份/重 fold 原始權重（xuan 有 segment-based restore 概念，此處未實作）。
- 不改動現有 dense/p10 路徑；作為 `use_lora` / `use_stage_c` 開關下的替代/補充。
