# xuan-XPU 融合 kernel 與效能最佳化 — Intel XPU 設計與原型

目標：把 xuan（Apache-2.0, https://github.com/yixuzang01-design/xuan）的融合/效能優化設計
（fused gated residual、tiled_a、fused prologue、pixel-shuffle/unpatchify、paired Gate+Up SwiGLU
GEMM、減少 host-device sync）移植到 Intel Arc B70（oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL，
bf16 XMX 16x16x16 與 32x64x32），做成獨立 module 與可整合的 SYCL/oneDNN 原型，並量化
預期加速/記憶體節省/風險與測試計畫。全部基於公開資訊，不碰私人檔案/金鑰/個資；不改
現有 dense/p10 路徑，保留 fallback。作者：外鄉人（Orca）。此環境無 DPC++/B70，原型不在此
編譯；B70 驗證由你們安排。

---

## 1. 從 xuan 借鏡的融合設計（Apache-2.0，架構事實）

xuan `src/kernels/` 的關鍵 kernel：

| xuan kernel | 作用 | XPU 對應方案 |
|---|---|---|
| `residual.hip`: `segmented_gated_residual_vec8_kernel` | `x += delta * gate`，per-segment gate table，vec8（8 bf16/lane），per-CTA 行切片 | SYCL `launch_fused_gated_residual_xpu`（元素式，coalesced，≤98,304 WI/launch） |
| `convrot_quant.hip`: `launch_fused_rmsnorm_mod_convrot_quant_i8` | RMSNorm + AdaLN modulation + Hadamard ConvRot + rowwise int8 quant（fused prologue） | `launch_fused_rmsnorm_convrot_quant_xpu`（bf16 儲存，f32 累積；與 item 23/27 對齊） |
| `gemm_i8_paired_swiglu.hip`: `gemm_i8_paired_swiglu_128x64x64_kernel` | Gate/Up paired INT8 WMMA GEMM + SwiGLU + ConvRot + quant → down_proj GEMM + residual；16 KiB LDS union，single-stage，kk=3 pipeline | XPU：oneDNN matmul 或 ESIMD/XMX joint_matrix (bf16 16x16x16/32x64x32) + 融合 SwiGLU epilogue |
| `gemm_i8_wmma.hip`: `gemm_i8_wmma_128x128x64_kernel` | GEMM + residual fuse，BF16x8 LDS-staged coalesced epilogue，2D L3 swizzle | `launch_fused_gemm_residual_xpu`（GEMM output + residual + scale，單 kernel） |
| `repack_weight_i8_tiled_kernel` | 權重 tiled 重排 + preswizzle（coalesced 128-bit 載入） | 權重 staging 時一次性 repack 到 device（item 27 的 `stage()` 模式） |

效能優化原則（從 xuan 應到 XPU）：
1. **減少 kernel launch 次數**：把 GEMM 與 residual add、SwiGLU 與 quant、RMSNorm 與 modulation 融合進單一 kernel，消除中間 DRAM 寫回與再讀（每層省 2–3 次 launch × 50 層 × 20 步 = 數千次 launch）。
2. **壓中間激活 DRAM 流量**：fused residual 省去「寫出 GEMM 結果 → 再讀回做 residual add」的來回（該 op 記憶體流量約減半）。
3. **XMX 陣列飽和**：bf16 16x16x16 / 32x64x32 joint_matrix；tile 大小對齊 64/128，避免小 block launch overhead（這是你們之前 0.4–0.8 TOPS vs dense 120 TOPS 的主因）。
4. **權重一次 staging、tiled + preswizzle 載入**：與 item 27 的 `stage()` 模式一致，避免多份 weights 同時載入/overcommit。
5. **流水線與非同步**：多條 SYCL stream（compute vs H2D staging），reducing host-device sync；VMM pool 與 pinned staging（item 27 與 item 17 的記憶體模型）。

---

## 2. 模組版圖

```
include/xpu_fusion_xpu.hpp        公開 API（fusion kernels + staging wrapper）
src/sycl_fusion_kernels.hpp       kernel 宣告
src/sycl_fusion_kernels.cpp       kernel 體（scalar SYCL，correctness-first；B70 上換 XMX/ESIMD/oneDNN）
src/xpu_fusion_xpu.cpp            host driver（stage/launch 骨架；C++20，可獨立編譯）
CMakeLists.txt / BUILD.md / BENCHMARK.md
DESIGN.md                         本文
```

與現有 module 的關係：
- 與 item 17（video VAE encoder）、item 23（Qwen3-VL TE）、item 27（audio/video VAE decoder）獨立；融合 kernel 是**op 級 primitive**，可插入它們的 GEMM/residual/quant 路徑。
- 與 item 26（bf16 attention）互補：attention 用 item 26 的 flash kernel；MLP/residual 用本 module。
- 不改現有 dense/p10 路徑；作為 `use_fusion` 開關下的替代 primitive dispatcher。

---

## 3. 公開 API

```cpp
namespace xpu_fusion {

struct FusionConfig {
    int32_t D = 128;                 // head dim (attention) / hidden (MLP)
    int32_t block = 256;             // per-launch work unit (tokens/rows)
    bool use_esimd = false;          // true -> 試用 ESIMD/XMX joint_matrix 快路徑（B70 上驗證）
    bool use_xmx = false;            // XMX/oneDNN 快路徑（B70 only）；下_proj GEMM 與 RMSNorm 委託 XmxKernels
    float attn_scale = 0.0f;         // 0 -> 1/sqrt(D)
};

struct MlpFusionConfig {
    int32_t hidden = 0;              // input hidden size
    int32_t ffn = 0;                 // intermediate size
    int32_t convrot_group = 64;      // 64 or 256
    float rms_norm_eps = 1e-6f;
    bool tiled_a = false;            // tiled activation buffer layout (item 23/27)
    bool use_xmx = false;            // XMX joint_matrix 快路徑用於 gate/up 與 down_proj GEMM（B70 only）
};
```

[API declarations continue — see include/xpu_fusion_xpu.hpp for full signatures]

---

## 4. 核心 kernel 設計（SYCL，correctness-first）

### 4.1 Fused gated residual (`launch_fused_gated_residual_xpu`)
- 一 thread 處理 8 個元素（vec8，對齊 128-bit 載入），per row 找 segment → mod_row → gate。
- 每 CTL 處理 4 行（ROWS_PER_CTA=4），緩存 gate row（`cached_mod_row`），避免重複讀 gate_table。
- `for_each_1d` 把 [S × ceil(K/8)] 切成 ≤98,304 WI/launch。
- 數學：`x = bf16( f32(x) + f32(delta) * f32(gate) )`，與 xuan bit-aligned。
- XPU 快路徑選項：ESIMD 讓每 thread 向量化過 channels；本 prototype 先用 scalar SYCL。

### 4.2 Fused GEMM + residual (`launch_fused_gemm_residual_xpu`)
- int8 a [M,K] × int8 w [N,K] → f32 acc → × a_scale[row] × w_scale[col] → + residual (f32) → bf16 out。
- a 行可 tiled（tiled_a，與 item 23/27 layout 一致），w 行 per-col scale。
- 正確性優先：scalar SYCL dot 積；B70 上換 oneDNN `dnnl::matmul`（bf16，f32 acc）或 XMX joint_matrix。
- 殘差與 GEMM 在同一 kernel epilogue 融合，省中間寫回/讀回。

### 4.3 Fused MLP SwiGLU (`launch_fused_mlp_swiglu_xpu`)
- gate/up 兩路 int8 GEMM（共享 a_i8，權重 w_gate/w_up）→ `silu(gate) * up`（f32，fast rcpf SiLU 與 xuan 對齊）→ ConvRot + rowwise int8 quant → down_proj int8 GEMM → + residual。
- 這是 xuan `gemm_i8_paired_swiglu` 的核心優化：Gate/Up 共享 K 維讀取，LDS/SLM 復用；XPU 上用 SLM（local_accessor）放 K-tile，或 oneDNN 兩路 matmul 併發。
- 數值：bf16 儲存，f32 累積；relL2 目標 ≤ 3e-3/層。
- 下_proj GEMM 可由 XMX `gemm_convrot_int8_bf16_out` 委託（swiglu_bf16 是 bf16，與 XMX act 輸入匹配）；gate/up GEMM 因為 act 是 int8 而 XMX 要求 bf16 act，型別不符，保留純量 SYCL。

### 4.4 Fused prologue (`launch_fused_rmsnorm_convrot_quant_xpu`)
- RMSNorm（f32 sum_sq，eps）+ AdaLN modulation `h*(1+scale)+shift` + Hadamard ConvRot（group 64/256，精確 2 的冪 normalize）+ rowwise int8 quant（scale=max/127，rintf，clamp [-127,127]）。
- 與 item 23 的 `launch_rmsnorm_f32_convrot_quant_i8` 對齊；可做為 DiT layer 的 prologue fusion。
- RMSNorm 可由 XMX `rmsnorm_rope_inplace`（rot_dim=0）委託；ConvRot+quant 保留純量 SYCL。

### 4.5 Pixel-shuffle / unpatchify (`launch_pixel_shuffle_unpatchify_xpu`)
- ViT3D decoder 輸出 [B, num_patches, out_channels×pt×p×p] → [B, 3, T×pt, H×p, W×p] + Imagenet mean/std + clamp [0,1]（item 27 已涵蓋；這裡作為 fusion primitive 選項）。

---

## 5. 效能模型（預期，B70 驗證）

| 優化點 | 預期效果 | 依據 |
|---|---|---|
| GEMM + residual fuse | 該 op 記憶體流量約減半；launch 次數 −1/層 | 無中間 DRAM 寫回/再讀 |
| SwiGLU + ConvRot + down_proj fuse | MLP 相關中間激活 DRAM 流量大幅降 | gate/up 共享 K 讀取；SwiGLU 與 quant 在 register/SLM 完成 |
| Kernel launch 總數 | 每層省 ~4–6 次 launch；50 層 × 20 步省數千次 | 減少 host-device sync 與 driver overhead |
| XMX bf16 16x16x16 飽和 | GEMM TOPS 從 sparse 0.4–0.8 提升至 dense 60–75% | 與 item 26/19 相同假設 |
| 端到端 50 層 27s/step (S=37,740) | 目標 ≤ 20s/step（約 25% 加速），不退步數值 | fusion 副產品；主因仍是 attention（item 26） |

品質契約：bf16 儲存 + f32 累積，per-layer relL2 vs dense ≤ 3e-3，與 xuan 相同量級。

---

## 6. 記憶體模型（安全規則）

1. Kernel 僅讀/寫 device pointer；host pointer 僅用於算 offset。
2. Weights/KV 單次透過 pinned staging 上傳到 caller 提供的單一 device buffer（`stage()` 模式，item 27）。
3. `fused_mlp_workspace_bytes()` 報告 worst-case bytes；配置前檢查，避免 overcommit（B70 32 GB）。
4. 單 kernel ≤ 98,304 work-item：`for_each_1d` 強制 batching。
5. 多 stream：compute stream 與 H2D staging stream 分開，overlap 權重上傳與計算。

---

## 7. 交付

1. `DESIGN.md`（本文）
2. `include/xpu_fusion_xpu.hpp`：公開 API
3. `src/sycl_fusion_kernels.hpp/.cpp`：kernel（prototype，B70 編譯驗證）
4. `src/xpu_fusion_xpu.cpp`：host driver（stage/launch 骨架）
5. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`

---

## 8. XMX 快路整合（xpu-xmx-kernels）

與 `xpu-xmx-kernels`（item 50）的 `XmxKernels` 整合：

- 啟用方式：CMake `-DXPU_USE_XMX_KERNELS=ON` 並將 `xpu-xmx-kernels/include` 加入 include 路徑；執行時設 `cfg.use_xmx = true`（在 `FusionConfig` 或 `MlpFusionConfig` 中）。
- `launch_fused_gemm_residual_xpu`（gate/up GEMM）：act 是 int8 `[M, hidden]`，透過 XMX `gemm_int8_bf16_out`（int8 act × int8 weight，per-row/col f32 scale，f32 accum，bf16 RNE out，fused bf16 bias opt）做 joint_matrix GEMM；殘餘加法用純量 SYCL。當 `fc.use_xmx == true` 且 `XPU_USE_XMX_KERNELS` 已定義時啟用；否則純量 SYCL。
- `launch_fused_downproj_quant_xpu`（下_proj GEMM）：`swiglu_bf16` 是 bf16 `[M, ffn]`，與 XMX `gemm_convrot_int8_bf16_out` 的 bf16 act 輸入相符；`w_down` 是 int8 `[hidden, ffn]`，`w_down_scale` 是 f32 per-row，與 XMX 介面完全對齊。下_proj GEMM 委託 XMX joint_matrix；殘餘加法用純量 SYCL。注意：XMX 路徑不再對 SwiGLU 輸出做 ConvRot+行量化（XMX GEMM 僅做 GEMM），數值與純量路徑略有差異，在 B70 上驗證 relL2。
- `launch_fused_rmsnorm_convrot_quant_xpu`（RMSNorm）：`rmsnorm_rope_inplace`（rot_dim=0，不做 RoPE）做 f32→bf16→RMSNorm→bf16→f32，再純量 ConvRot+行量化到 int8。
- 降級規則：當 `use_xmx == false` 或 XMX 回報錯誤時，自動退回至純量 SYCL kernel；精度與行為不變。
- 數值目標：與純量路徑 relL2 差異在數值雜訊範圍內（< 1e-3）；零 NaN。
- 需 B70 + oneAPI 2026.2 驗證；此環境無 DPC++ 編譯器，XMX 路徑在 host build 下被 `#ifdef XPU_USE_XMX_KERNELS` 完全編譯出。

---

## 9. 風險與限制

- **未編譯驗證**（無 DPC++/B70）。XMX joint_matrix / ESIMD API 須在 oneAPI 2026.2 headers 上確認。
- Scalar SYCL prototype 正確但慢；吞吐量目標依賴 B70 上的 oneDNN/XMX 快路徑。
- `tiled_a` 與 weight preswizzle layout 與 item 23/27 必須一致，否則數值不對。
- 不改動現有 dense/p10 路徑；作為 `use_fusion` 開關下的替代 primitive。