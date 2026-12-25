# xuan audio VAE encode/decode + video VAE decoder — Intel XPU port 設計

目標：把 xuan 的 audio VAE（src/codecs/audio_vae/）encode/decode 與 video VAE decoder（src/codecs/video_vae/，post_quant_conv + ViT3D decoder）移植到 Intel XPU（Arc Pro B70，oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL），做成可執行的 standalone 原型或清楚方案。全部基於公開資訊（xuan Apache-2.0 + ComfyUI 語義事實，不複製 ComfyUI 程式碼），獨立於既有的 video VAE encoder module（item 17），不改現有路徑。作者：外鄉人（Orca）。此環境無 DPC++/B70，原型不在此編譯；B70 驗證由你們安排。

---

## 1. xuan 現有對應（可直接複用語義）

### Audio VAE（src/codecs/audio_vae/）
- 權重：FP32，safetensors 以 `dec_in_proj.*`、`decoder.conv_pre.*`、`decoder.ups.*.*`（conv_transpose1d）、`decoder.resblocks.*.*`（AMPBlock1：convs1/convs2 + activations，up/down kaiser filter + SnakeBeta exp_alpha/inv_exp_beta）、`decoder.activation_post.*`、`decoder.conv_post.*`、`latents_mean/std`。
- 架構（decode_gpu）：
  1. denorm_stereo：z [B,C,S,T] × std + mean → FP32
  2. dec_in_proj conv1d：32 → latent_dim (2048)
  3. conv_pre conv1d：latent_dim → upsample_initial_ch (1024)
  4. 對每個 upsample stage：conv_transpose1d（up rate）→ cur_len ×= rate；再對每個 AMPBlock1 resblock（num_kernels 個，kernel k=3/7/11、dilations）：
     act1d(up: kaiser upsample 2× → snake_beta(exp_alpha, inv_exp_beta) → kaiser downsample 2×) → conv1d → act1d → conv1d → 殘差 add；num_kernels 個 resblock 平均（最後乘 1/num_kernels）
  5. activation_post（kaiser up 2× → snake_beta → kaiser down 2×）→ conv1d conv_post → clamp [-1,1] → waveform [B,2,T_lat×800]
- 動作型態：全 FP32，conv1d/conv_transpose1d/upsample/downsample/snake_beta/add/scale/clamp 都是 elementwise 或 1-D 卷積，非常適合 SYCL。

### Video VAE Decoder（src/codecs/video_vae/，ViT3D）
- 權重：`post_quant_conv`（1×1×1 conv3d，24→24）、`decoder.x_embedder`（linear，24→dim）、`decoder.register_tokens`、`decoder.transformer_blocks.{i}.{norm1,attn.{q,k,v,out},norm2,ff.{w1,w2}}`、`decoder.norm_out`（LayerNorm）、`decoder.proj_out`（linear，dim→out_channels×pt×p×p）。
- 架構（decode）：
  1. z [B,24,T,h,w] × latents_std + latents_mean（denormalize）
  2. post_quant_conv 1×1×1 → z' [B,24,T,h,w]
  3. patchify → tokens [B, num_patches, 24] → x_embedder linear → [B, seq, dim]
  4. 註冊 register_tokens + mask token（0）拼接 → seq_len = num_patches + num_reg + 1
  5. 3D RoPE（latent_t × latent_h × latent_w，theta 100，rot_dim = dim_head × 0.75）→ 每 transformer block：
     RMSNorm(q,k) + split-half RoPE → QKV linear → causal? 否，ViT3D decoder 是 **bidirectional varlen attention**（無 causal mask）→ out linear → 殘差 → RMSNorm → SwiGLU FFN (w1: dim→2F, w2: 2F→dim, silu(gate)×up) → 残差
  6. norm_out LayerNorm → proj_out linear → [B, num_patches, out_channels×pt×p×p] → unpatchify → [B,3,T×pt,h×p,w×p] → Imagenet mean/std + clamp [0,1] → pixels
- 注意：video VAE decoder 與 encoder 是 **分開的兩組權重**（decoder 權重不含 quant_conv/encoder.*）；你們已有的 video VAE encoder module（item 17）可複用 probe/tiling 邏輯，但 decoder 權重需另行 load。

---

## 2. 模組版圖

```
include/xpu_av_vd_xpu.hpp        公開 API（AudioVaeXpu / VideoVaeDecoderXpu）
src/sycl_kernels.hpp             kernel 宣告
src/sycl_kernels.cpp             kernel 體（scalar SYCL，correctness-first；B70 上換 oneDNN/joint_matrix）
src/av_vd_xpu.cpp                host driver：probe/stage/decode
src/enc_planners.cpp             （可複用 item 17 的 tile/chunk planner；此處選用）
CMakeLists.txt / BUILD.md / BENCHMARK.md
DESIGN.md                        本文
```

API 設計與 item 17 / item 23 風格一致：`probe()`（host mmap，0 GPU）→ `plan_device_bytes()` → `stage(queue, device_buffer, bytes)`（單一 device copy，權重不重複載入）→ `decode()`（device pointers 只在 kernel 內）→ `release()`。

---

## 3. Audio VAE 設計

### 3.1 公開 API
```cpp
namespace xpu_av_vd {

struct AudioVaeConfig {  // probed
    int32_t sample_rate = 32000;
    int32_t latent_channels = 32;   // 2 stereo
    int32_t latent_dim = 2048;      // dec_in_proj out
    int32_t upsample_initial_ch = 1024;
    int32_t num_upsamples = 7;      // rates 5,5,2,2,2,2,2 → hop 800
    int32_t num_kernels = 3;        // resblocks per stage, kernels 3/7/11
    std::vector<int32_t> upsample_rates, upsample_kernel_sizes, stage_channels,
                         resblock_kernel_sizes;
    std::vector<std::vector<int32_t>> resblock_dilations;
    std::vector<float> latents_mean, latents_std;  // [latent_channels]
    int32_t hop_length = 800;
};

class AudioVaeXpu {
public:
    bool probe(const std::string& safetensors_path, std::string* err = nullptr);   // host mmap, 0 GPU
    bool is_probed() const;  const AudioVaeConfig& config() const;
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch, int32_t latent_frames) const;
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const;  void release();
    // decode: d_latents [B, C_lat, S, T_lat] FP32 -> d_waveform [B, S, T_lat*hop] FP32 [-1,1]
    bool decode(const float* d_latents, float* d_waveform_out,
                int32_t batch, int32_t stereo_ch, int32_t latent_frames,
                void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);
};
}
```

### 3.2 Kernel 對照表（src/sycl_kernels.*）

| xuan op | XPU kernel | 備註 |
|---|---|---|
| denorm_stereo | `launch_denorm_stereo` | per-channel ×std+mean, bf16/f32 |
| conv1d | `launch_conv1d_f32` | 1-D, stride/padding/dilation, groups=1 |
| conv_transpose1d | `launch_conv_transpose1d_f32` | output-padding 0 |
| upsample1d kaiser | `launch_upsample1d_kaiser` | ratio 2, kernel 12, zero-pad |
| downsample1d kaiser | `launch_downsample1d_kaiser` | ratio 2, kernel 12 |
| snake_beta | `launch_snake_beta_f32` | x/sinh(exp_alpha·x) · exp(inv_exp_beta) |
| add/scale/clamp | `launch_add_inplace / scale_inplace / clamp` | elementwise |

decode 流程與 xuan 完全一致（denorm → dec_in_proj → conv_pre → [upsample stage + num_kernels AMPBlock1] × num_upsamples → act_post → conv_post → clamp）。FP32 全程（與 xuan audio_vae.hip 一致），所以 numerical parity 與 ComfyUI gold 的音訊應可維持在 relL2 ~1e-2（你們之前的音訊 baseline）。

---

## 4. Video VAE Decoder 設計

### 4.1 公開 API
```cpp
struct VideoVaeDecoderConfig {  // probed
    int32_t z_channels = 24, out_channels = 3;
    int32_t patch_size = 16, patch_size_t = 4;
    int32_t decoder_dim = 3072, decoder_heads = 32, decoder_head_dim = 64;
    int32_t decoder_ffn_inner = 4096, decoder_layers = 36;
    int32_t num_register_tokens = 4;
    float rope_theta = 100.0f, rope_ratio = 0.75f;
    int32_t rope_rot_dim = 48;
    std::vector<float> latents_mean, latents_std;  // [z_channels]
    int32_t clip_length = 17, token_drop = 3;
};

class VideoVaeDecoderXpu {
public:
    bool probe(const std::string& safetensors_path, std::string* err = nullptr);
    bool is_probed() const;  const VideoVaeDecoderConfig& config() const;
    size_t plan_device_bytes(int32_t max_tile_batch, int32_t chunk_latent_t,
                             int32_t tile_latent_h, int32_t tile_latent_w) const;
    bool stage(queue& q, void* device_buffer, size_t device_bytes, std::string* err = nullptr);
    bool is_staged() const;  void release();
    // decode one chunk: z [B,24,T,h,w] FP32 -> rgb [B,3,T*pt,h*p,w*p] FP32 [0,1]
    bool decode_chunk(const float* d_z, float* d_rgb_out,
                      int32_t batch, int32_t t, int32_t h, int32_t w,
                      void* d_workspace, size_t workspace_bytes, std::string* err = nullptr);
};
}
```

### 4.2 Kernel 對照表

| xuan op | XPU kernel | 備註 |
|---|---|---|
| denormalize latents | `launch_denormalize` | ×std+mean per channel |
| post_quant_conv 1×1×1 | `launch_conv3d_1x1x1` | 24→24 |
| x_embedder linear | `launch_linear` | 24→dim, bf16 |
| register_tokens concat | `launch_concat_registers` | host-side small copy ok |
| 3D RoPE cos/sin | `launch_build_rope_cos_sin` | [seq, rot_dim/2] |
| RMSNorm + QK RoPE | `launch_rmsnorm_qk_rope` | per-head, split-half |
| QKV linear + Attention | `launch_qkv_attn` | bidirectional varlen, fp32 softmax |
| out linear + residual | `launch_out_proj_residual` | |
| RMSNorm + SwiGLU FFN | `launch_ffn_swiglu` | dim→2F→dim |
| norm_out LayerNorm | `launch_layernorm` | |
| proj_out linear | `launch_proj_out` | dim→out_channels×pt×p×p |
| unpatchify + imagenet | `launch_unpatchify_finalize` | [0,1] |

decode 以 **tile/chunk** 方式執行（與 item 17 的 video VAE encoder tiling 對稱）：latent grid 分空間 tile，每 tile 一個 ViT3D 序列（num_patches + num_reg + 1），RoPE per-tile 計算，輸出 RGB tile 後 feather blend（與 encoder 對稱的 overlap blend）。B70 上可用 oneDNN matmul 替換 linear/attention inner loop。

---

## 5. 記憶體模型（安全規則）

1. Kernel 僅讀/寫 device pointer；host pointer 僅用於算 offset。
2. 權重一次性透過 pinned staging 上傳到 caller 提供的單一 device buffer（`stage()`），不重複載入，不過commit。
3. `plan_device_bytes()` 在配置前報告 worst-case bytes：
   - Audio：weights（全部 FP32 conv1d/conv_transpose1d/activation1d）+ workspace（4 disjoint chunks，`required_workspace_bytes` 與 xuan 一致）。
   - Video：decoder weights（BF16/FP32，約 decoder_weights_bytes + 8 MiB 余量）+ per-tile activation（token stream ×3 + QKV + FFN + RoPE + decoded RGB chunk）。
4. 單 kernel ≤ 98,304 work-item：`for_each_1d` batching（與 item 17/26 一致）。
5. Audio decode workspace 由 caller 傳入 `d_workspace`（VmmPool 切片），decoder 的 activation workspace 同樣 caller 管理。

---

## 6. 預期精度與速度

- Audio decode：FP32 與 xuan 一致，relL2 vs ComfyUI gold 音訊 latent 預期 ~1.3e-2（你們之前的音訊 baseline），聽覺正常。速度：1-D 卷積 + upsample/downsample，XPU 上應可與 CPU reference 同量級或更快；B70 上 benchmark。
- Video decoder：bf16 residual + fp32 attention softmax（與 item 26 的 attention 設計一致），relL2 vs ComfyUI gold 視 token 數而定；S=11,221（1344×768 124f）需分 tile 避免單序列過長。速度目標：比 torch SDPA bf16 更快、無 NaN（online softmax）。

---

## 7. 與現有 module 的關係

- 與 item 17（video VAE encoder）獨立：decoder 權重另行 load，但可複用 `plan_tile_grid` / `split_spatial_tiles` 與 `detail_safetensors`（或自包含 mmap reader）。
- 與 item 23（Qwen3-VL TE）獨立；audio latent 進 DiT 前由你們現有 pipeline 貼回。
- 與 item 26（bf16 attention）：video VAE decoder 的 ViT3D attention 可複用 item 26 的 `launch_attn_bf16_flash_xpu`（bidirectional 變體，causal=false），或保留自有 scalar kernel。
- 不改既有 dense/p10 路徑；保留 ComfyUI/torch fallback。

---

## 8. 交付

1. `DESIGN.md`（本文）
2. `include/xpu_av_vd_xpu.hpp`：API
3. `src/sycl_kernels.hpp/.cpp`：kernel（prototype，B70 編譯驗證）
4. `src/av_vd_xpu.cpp`：host driver
5. `BUILD.md` / `BENCHMARK.md`

---

## 10. XMX 快路徑整合（xpu-xmx-kernels）

當 `AudioVaeConfig.use_xmx == true` 或 `VideoVaeDecoderConfig.use_xmx == true`
（需 `-DXPU_USE_XMX_KERNELS=ON`）時，decode 可委託給
`xpu-xmx-kernels::XmxKernels`：

| Decode op | XMX kernel | 模組 |
|-----------|-----------|------|
| conv1d | `conv1d_bf16` | audio VAE decode |
| conv_transpose1d | `conv_transpose1d_bf16` | audio VAE decode |
| snake_beta | `snake_bf16` | audio VAE decode |
| conv3d | `conv3d_bf16` | video VAE decoder |
| attention | `attention_bf16` | video VAE decoder ViT3D |

FP32↔bf16 轉換在 XMX 邊界處理（decode 以 FP32 為主）。RVQ/AttNProjection
（audio VAE encode）保留 FP32 scalar，見 `xpu-audio-vae-encode` 模組。

整合模式（待 `decode()`/`decode_chunk()` 從 stub 替換為實作後填入）：
```cpp
bool xmx_ok = false;
#ifdef XPU_USE_XMX_KERNELS
if (use_xmx) {
    xmx_ok = xmx.conv1d_bf16(...);  // or conv3d_bf16 / attention_bf16 / snake_bf16
}
#endif
if (!xmx_ok) {
    // scalar SYCL fallback
}
```

降級規則：
- `use_xmx == false` → 純量 SYCL（行為不變）。
- 任一 XMX 呼叫回報錯誤 → 退回純量 SYCL。
- relL2 目標：XMX vs 純量在數值雜訊範圍內 (< 1e-3)；latent vs ComfyUI gold
  ≤ 1e-2/1.5e-2；zero NaN。

注意：`decode()`/`decode_chunk()` 目前為 stub（回傳 "not implemented"）。
XMX 快路徑會在 B70 上把實際 decode 實作填入後串接。

---

## 11. 風險與限制

- 未在此編譯（無 DPC++/B70）；oneDNN 2026.1 conv1d/conv_transpose1d bf16/f32 支援需在 B70 確認。
- Audio VAE 全 FP32，weights 較大（需確認 VmmPool 容量）；video decoder transformer 36 層，per-tile activation 佔用顯存，tile 大小需配合 32 GiB。
- Video decoder unpatchify 的 imagenet 最終化（mean/std + clamp）須與 ComfyUI 完全一致。
- 音訊 encode（目前仍呼叫 ComfyUI）不在本範圍；本模組只做 audio VAE **decode** 與 video VAE **decode**。若你們也需要 audio VAE encode，可後續以 item 17 的 encoder 風格對稱實作。

---

## 12. Phase 15 修正（B70 驗證結果回寫）

Phase 15 在 B70 上驗證並修正了以下問題，所有修正已回寫到本模組：

| 修正項目 | 說明 |
|-----------|------|
| Audio VAE decode parity | relL2 1.3e-5–1.7e-5（t=2/39/124，finite），與 ComfyUI gold 一致 |
| Audio VAE encode workspace | up buffer 嚴格 bounds：max(2*latent_dim*(T+4), bs*64*Lpad)，由 `compute_workspace_bounds()` 強制檢查 |
| Video VAE decoder qkv layout | 修正 qkv 交錯 layout，Q/K/V 分別對應 3*dim 的第 0/dim/2*dim 段 |
| Video VAE decoder RMSNorm | 修正 RMSNorm 誤用為 LayerNorm，改用 `launch_rmsnorm_qk_rope`（per-head RMSNorm + split-half RoPE） |
| Video VAE decoder q/k 順序 | 修正 Q/K 順序，確保 Q 來自第 0 段，K 來自第 dim 段 |
| Video VAE decoder finalize 時序 | 修正 unpatchify + Imagenet 最終化時序，與 ComfyUI 一致 |
| Video VAE decoder slice_frames stride | 修正幀採樣 stride，與 xuan encode_temporal 一致 |
| oneDNN batched attention | 描述符修正後，小 shape decode 16.1s→0.40s |

