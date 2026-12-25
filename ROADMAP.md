# `xuan-xpu-port` 演進方向與大幅超越 ComfyUI / `omni` 之技術 Roadmap

> **目標平台**：Intel® Arc™ Pro B70 (BMG-G31 / Xe2 Battlemage, 32 GiB GDDR6) \+ \~31 GiB Host RAM  
> **基準任務**：MiniMax-H3 (1344×768, 124 frames, 8-step `res_multistep`, Video \+ Audio 同步生成)  
> **核心目標**：在嚴守硬體安全紅線與 Video Gold Parity 的前提下，先從端到端與單步速度反超官方 `intel/llm-scaler-omni`，再借鏡 `sfumato-ai/tela` 的多層加速體系，在 B70 上達成對標 ComfyUI **2.0×～3.0×+** 的推論加速。

---

## 0\. 硬體安全鐵律與品質護欄（Non-Negotiable Invariants）

後續所有優化與實驗，均須嚴格遵守過去至 Phase 75 累積的工程紅線，避免重演 Phase 60 的 kernel Oops 與 OOM 事故：

1. **Launch 規模上限**：單次 SYCL kernel launch 總 work-items **嚴禁超過 `98,304`**（建議對大 shape 統一採用 **Persistent Work-Group / Grid-stride loop**，將單次 launch 鎖死在 `≤ 65,536` WI）。  
2. **記憶體雙紅線**：  
   - **Device VRAM Peak `≤ 28.0 GiB`**（保留 ≥ 4 GiB 給驅動、Level Zero context 與 oneDNN 動態 scratchpad）。  
   - **Host RAM Peak** 嚴控於 \~31 GiB 實體記憶體安全水位內，禁止大型權重同時在 Host 產生多份拷貝。  
3. **執行模型**：維持 **Single-Process、Single In-Order SYCL Queue** 為主幹（避免多 queue 併發引發 Xe2 驅動層級死鎖或 VRAM 峰值疊加）。  
4. **數值品質門檻（Parity Gates）**：  
   - 算子級 tiny / single-layer gate：`relL2 ≤ 3.0e-3`（對齊 `phase-13d` dense baseline）。  
   - 端到端 Video Gold Parity：維持現有達標水準；啟用算法層加速（如 Spectral / Cache）時，需附帶 LPIPS / PSNR / FVD 或視覺 A/B 對照開關（預設可切換 `exact` vs `fast` 模式）。

---

## 1\. 現況時間帳本與對標基線（Baseline Ledger）

綜合 Phase 52 與 Phase 75 的實測數據，目前系統與官方 `intel/llm-scaler-omni`（ComfyUI XPU 最佳化堆疊）的差距拆解如下：

| 階段 / 模組 | 現況 (`MICRO=0`) | 現況 (`P11_ATTN_MICRO=3`) | 官方 `omni` 參考 | 佔比 / 瓶頸本質 |
| :---- | :---: | :---: | :---: | :---- |
| **DiT Attention（封閉 sidecar）** | \~17.80 s/step | **\~16.80 s/step** | — | 佔 DiT **67.0%**；受限於封閉 binary 與 $O({N}^{2})$ token 規模 |
| **DiT 非 Attention（KV/MLP/Norm/RoPE）** | \~8.27 s/step | **\~8.27 s/step** | — | 佔 DiT **33.0%**；完全可控（目前 Fused MLP 已過 gate） |
| **DiT 單步合計** | 26.08 s/step | **25.07 s/step** | **23.0–23.6 s/step** | 落後 `omni` 約 **1.5–2.0 s/step**（約 6.5%–8.8%） |
| **DiT 8-Step 總計** | \~221.0 s | **213.0 s** | — | 含首步與排程開銷 |
| **VAE \+ Audio \+ Mux（Phase 52）** | **69.05 s** | **69.05 s** *(待重測)* | — | Video VAE 佔 **55.37 s** \+ Audio 1.78 s \+ Mux 1.81 s \+ \~10.09 s 間隙 |
| **End-to-End 總時間** | \~290.1 s | **\~282.1 s** | **267.57 s (cold)** | 端到端僅差 **\~14.5 s**；VRAM Peak 為 24.3 / 26.0 GiB |

### 核心戰略洞察

1. **為何純壓榨 Dense Kernel 無法達成 `tela` 級加速？**  
   即便把非 Attention 的 `8.27 s/step` 砍半，單步也只能從 `25.07 s` 降到 `21.0 s`（約 1.19×）。`sfumato-ai/tela` 能對比 ComfyUI 拉開 **2×～4×** 差距，核心在於\*\*「算法層砍計算量（Spectral \+ Cache \+ Spark）× 系統層砍冷啟動（Server \+ Plato Keys）× 算子層砍頻寬（Fused \+ W4A8）」\*\*的乘積效應。  
2. **B70 專屬破局順序**：  
   不要一開始就硬寫標準 SYCL FlashAttention 去撞 16.8 s/step 的封閉 sidecar（先前已證實未走 XMX DPAS 會慢 14.9×）。**先完成手邊已接近收割的 Dense/VAE 優化反超 `omni`，接著直接從 sidecar「外部」透過 Spectral Tracing 與 Block Cache 把餵進 sidecar 的計算量砍掉 40%–60%，最後才用 XeTLA / ESIMD XMX 取代 sidecar。**

---

## 2\. 核心參考架構對照（References Mapping）

本 Roadmap 深度整合以下參考專案之設計精髓並適配至 B70：

* **現有 Codebase (`xuan-xpu-port` Phase 13d–75)**：  
  * `phase-13d` Dense INT8 ConvRot \+ oneDNN GEMM 穩定基線。  
  * Phase 72–75 Fused ConvRot radix-4 \+ INT8 GEMM (`P10_USE_FUSED_MLP` / `P10_USE_FUSED_KV`) 與 `P11_ATTN_MICRO=3` chunked scatter staging。  
* **`intel/llm-scaler` (`llm-scaler-omni:0.2.0+`)**：  
  * Intel 官方針對 Arc Pro B60/B70 的 ComfyUI XPU 堆疊（整合 CacheDiT、PyTorch XPU SDPA、INT4/FP8/GGUF 與 oneDNN 圖優化），作為我們第一階段必須擊敗的 **23.0 s/step & 267.57 s E2E** 標竿。  
* **`sfumato-ai/tela` (Bare-metal C++20 Inference Engine)**：  
  * **Spectral Tracing (`--spectral`)**：前段擴散步於 0.5×–0.65× 潛空間 / DCT 頻域運行，利用 $O({N}^{2})$ 特性大幅削減 Attention 成本。  
  * **Plato Keys (`--plato-key`)**：以 41–81 MB 校準線性投影矩陣，用 Qwen3-VL-4B/8B 取代 25.6 GB 的 Qwen3-VL-32B Text Encoder。  
  * **Spark (`--spark-*`)**：Block-sparse 稀疏注意力，動態跳過低貢獻 K/V 區塊。  
  * **LiteCa / Step & Block Caching** 與 **Resident Server Mode (`tela serve`)**。  
* **Intel Xe2 底層算子庫（`uxlfoundation/oneDNN`、`intel/xetla`、`codeplaysoftware/cutlass-sycl`）**：  
  * 在 BMG-G31 (Xe2) 上唯一能打滿 XMX 矩陣引擎（`16×16×16` DPAS）與 131 KB SLM 的官方實作範本，是後期自研稀疏 FlashAttention 的必經底座。

---

## 3\. 四階段演進路線圖（Phased Execution Roadmap）

### Milestone 1（近期收割，1–2 週）：無損 Parity 下正式反超 `intel/llm-scaler-omni`

> **目標**：DiT 單步壓至 **`≤ 22.8 s/step`**，End-to-End 壓至 **`≤ 245 s`**，VRAM Peak 壓回 **`≤ 25.0 GiB`**，完全維持 Gold Parity。

#### M1.1 修復 Fused KV `k` Parity（`3.451e-3` → `≤ 3.0e-3`）

`v` 已達 `2.069e-4`，證明 ConvRot radix-4 與 INT8 GEMM 無誤；`k` 的誤差（恰好 \~0.5 BF16 ULP）100% 位於 **QK RMSNorm \+ RoPE** 後處理鏈：

- [ ] **四點中介 FP32 Dump 二分定位**：在 tiny gate 單層同時 dump Dense (`phase-13d`) 與 Fused 的 `k_gemm_out`、`k_norm_out`、`k_rope_mul`、`k_final`，直接鎖定誤差跳變點。  
- [ ] **改用無偏 IEEE RNE 捨入**：將手寫 round-half-up 的 `bf16_round` 改為無單向統計偏移的 Round-to-Nearest-Even（`sycl::ext::oneapi::bfloat16` 或 `u += 0x7FFFu + ((u >> 16) & 1u)` 並保留 NaN/Inf 保護）。  
- [ ] **對齊編譯器 FMA 與數學指令精度**：  
  - 檢查 `icpx` 在 RoPE 乘加（`x0 * cs - x1 * sn`）是否因 FMA contraction 吃掉中間 BF16 截斷（必要時加 `-ffp-contract=off` 或顯式轉型）。  
  - 檢查 QK RMSNorm 是否混用了 `sycl::native::rsqrt`（約 `1e-3`～`3e-3` 誤差）與 IEEE `1.0f / sycl::sqrt(...)`，以及 RoPE `cos/sin` 表在輸入前是否先經過 BF16 量化。

#### M1.2 Full `p10`（`R=8192`）Fused MLP / KV 驗證與 Persistent WG 保護

- [ ] **現在立即先跑 Mixed Path A/B**：`MLP` 已過 gate（`6.30e-4`），無需等待 `k` 修復，立即在 full `p10` 測試 `P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0`。  
- [ ] **檢查 `R=8192` 下的 Work-Item 數量**：確認 Fused kernel 採用 Persistent WG / Grid-stride loop，避免 `R=8192 × subgroup` 突破 `98,304` WI 上限。  
- [ ] **消除 Cold JIT 假象**：確認跨層 / 跨步呼叫時 oneDNN primitive cache 100% 命中（Phase 72 的 97%–99% cold overhead 在 warm loop 中應趨近 0）。  
- [ ] **設立明確止損線**：在 `R=8192` warm 狀態下，若 Fused MLP \+ KV 合計省不到 **`1.2 s/step`**，則保留有效部分後立即結案，不在此處過度消耗時間。

#### M1.3 `P11_ATTN_MICRO=3` 記憶體瘦身與預設化

- [x] **Staging Buffer 複用（Workspace Aliasing）**（Phase 81：alias patch 上線，`P11_ATTN_MICRO_ALIAS` default 1；micro1+alias 8-step bit-identical、VRAM peak 24,491 MiB ≤25.0 GiB、−904 ms/step；micro3+alias 1-step 25,145 MiB）：單 queue 串行架構下，Attention 執行期間 MLP 的大型 scratchpad 處於閒置狀態；將 `MICRO=3` 的 staging buffer 指派至共用 scratchpad pool，目標把 `+1,704 MiB` 的額外 VRAM 增量降至 **`~0–200 MiB`**。  
- [x] **Chunk Size 敏感度掃描**：`chunk=8192` 已驗（p74：micro1 1-step 25,216 ms vs micro3 chunk16384 25,066 ms；p75 micro3_res8 chunk 16384 26,295 MiB）；Phase 82：`P11_ATTN_MICRO_CHUNK=8192` override 生效（ws 2,808.2 MiB），`MICRO=3` + chunk 8192 + alias 8-step = 25,177.2 ms/step、VRAM peak 24,491 MiB、bit-identical（同 micro1 無分別，噪音內）。
- [x] **預設化（Phase 82，item 310）**：`P11_ATTN_MICRO` default 由 0 改為 **1**（`kMicroDefault = 1`，bit 1 only；alias default 1、chunk 8192；`P11_ATTN_MICRO=0` 還原舊路徑 bit-identical；env 0/1/2/3、`ALIAS`、`CHUNK` override 保留）。B70 gated 8-step default（唔設 env）：bit-identical（sha256 a211c114…）、forward 25,137.2 ms/step（−932.5 ms、−3.58% vs p75 old）、VRAM peak 24,491 MiB（≤25.0 GiB）、0 事故。**正式預設＝micro1（唔係 MICRO=3）**：chunk 16384 的 micro3 8-step 未達 ≤25.0 GiB 實證（預期 ~25.6 GiB 級餘量薄）→ 留 Phase 83 如需要；Phase 82 報告 `XPU_PORT_PHASE82.md`。

#### M1.4 Video VAE Decode（`55.37 s`）無損快贏優化

- [x] **補齊 VAE 細部 Profiling**（Phase 83–86：`XPU_PORT_PHASE86.md`）：查明 10.09 s 未明開銷（comfy import ~2.3 s、uint8/D2H 0.41、serial mux 1.59、audio 1.81 等）；拆解 3D Conv／GroupNorm+SiLU／Reorder 佔比（decode 55.41 s = GPU-bound，92.46 % device；無安全 lever）。  
- [ ] **消除 oneDNN 3D Conv 隱形 Reorder**：全程改用 `ndhwc`（channels-last）或保留 oneDNN `any` blocked format 跨層傳遞，避免每層進出時在 `ncdhw` 與硬體格式間反覆搬移。  
- [x] **動態放大 VAE Tile Size \+ 管線化 Mux**：Phase 87/88 落地 **streaming chunked mux**（vendor `on_chunk_finalize` hook + P87.1 一行修正；`P11_VAE_STREAM_MUX`）、Phase 85 host toggles（`P11_VAE_ASYNC_IO`、`P11_VAE_AUDIO_THREAD`、`P11_VAE_TIMERS`）；**Phase 89（item 390）**：三個 toggle 改 **default ON**（`!= "0"`；`P11_VAE_TIMERS` 維持 default off）＋一次 gated default run（唔設任何 `P11_VAE_*` env，`p89_vae_default_124f`）：rc=0、streaming `enabled true / fell_back false / frames 124`、**wall 61.710 s／total 60.405 s／decode 55.465 s**（vs p86 default-off 65.372／61.613：−3.662／−1.208）、輸出 byte-identical anchors、0 事故。**M1.4 收尾：default VAE stage ~60.4 s total／~61.7 s wall**（誠實 re-scope：≤48–54 s 需 decode device 工作 −7–13 s，無安全 lever；剩餘可選 audio CPU-in-thread ~−1.8 s）。報告 `XPU_PORT_PHASE89.md`；下一步 M2 xuan-serve／Plato Keys、M3 Spectral／Cache、M4 XeTLA。

---

### Milestone 2（系統與編碼層，2–4 週）：消滅冷啟動與 Host RAM 瓶頸（對齊 `tela serve` \+ Plato Keys）

> **目標**：連續生成 / 互動場景下省去全部冷啟動與大型 Text Encoder 開銷，端到端體感壓至 **`170–195 s`**，同時徹底解除 31 GiB Host RAM 緊繃問題。

#### M2.1 常駐單佇列服務模式（`xuan-serve` Daemon）

- [ ] 將現有 CLI 封裝為常駐單進程、單 SYCL Queue HTTP / Unix-socket Daemon：  
  - DiT 與 VAE 權重、oneDNN primitive JIT cache、Level Zero memory pool 全程常駐，徹底消滅每次執行的 JIT 與權重載入成本。  
  - 對固定 System Prompt / 常用負向條件實作 **Text Feature / Prefix Cache**。

#### M2.2 移植 `tela` Plato Keys（輕量級 Text Encoder 映射）

- [ ] 參考 `tela` 的 `calibrate_plato_key.py` 機制，使用校準後的線性映射矩陣（約 40–80 MB），在 `--fast-encoder` 模式下以 **Qwen3-VL-4B 或 8B** 替代原本龐大的 **32B** 編碼器：  
  - Text Encoding 階段直接加速 **3.8×～4.5×**。  
  - 大幅降低 Host RAM（31 GiB）換頁與權重卸載開銷，讓 DiT 主幹可全程常駐 VRAM 不必為了騰空間給 Text Encoder 而反覆搬移。

---

### Milestone 3（算法層破局，4–7 週）：不改封閉 Sidecar，直接砍半 Attention 耗時

> **目標**：繞過封閉 sidecar 限制，直接把 DiT 總時間從 `~185 s` 腰斬至 **`105–125 s`**，端到端推進至 **`125–145 s`（對比 ComfyUI / `omni` 達 \~2.0× 加速）**。

#### M3.1 實作 Spectral Tracing（多尺度粗到細潛空間排程）

這是**在 B70 上投資報酬率最高、且完全不需碰封閉 sidecar 內部**的殺手級優化：

- **原理**：在 8-step `res_multistep` 的前 2～3 步（高噪聲、決定全局構圖與動態的粗略階段），將輸入 Video Latent（必要時含 Reference 空間維度）透過頻域 DCT 截斷或平滑雙線性/區域降採樣縮減至 **`0.5×`～`0.65×` 寬高**（Token 數 $N$ 降至原本的 `25%`～`42%`），調整對應 3D RoPE 步距後直接送入**現有的封閉 sidecar**；進入後 5～6 步細節成形期前再無縫升採樣回原尺寸並修正噪聲排程方差。  
- **在 B70 上的威力**：因為 Attention 是 $O({N}^{2})$，當 $N$ 變為 `0.65×0.65 ≈ 0.42` 時，sidecar 耗時從 `16.8 s` 直接降為 **`~3.0–3.5 s`**（若 `0.5×` 更降至 **`~1.5 s`**）！前 3 步開啟即可直接省下 **`40–45 秒`**，且 launch 規模更小、VRAM 更省、完全零 Oops 風險。  
- [ ] 提供 `--spectral [off|on|speed]` 開關：`off` 保證嚴格 Gold Parity；`on`（前 2 步 0.65×）追求畫質幾乎無損；`speed`（前 3–4 步 0.5×–0.65×）追求極致速度。
  - **Phase 91（item 410）結果：未達品質 gate（`on` 時間命中、品質 FAIL）**：reconciled sketch 到 p90 tree（p91 copy；runner 4f4c518a…；`P11_SPECTRAL` default off；off inert／fail-closed fallback 在；guard＋NIMNIM host mirror 13/13＋CPU self-test PASS）。一次 gated 8-step `P11_SPECTRAL=on` `--stage dit` run（`spectral_on_124f`）：GATE PASS、rc=0、resets 0→0、healthy 3、0 fallback；**DiT wall 182.264 s（−36.71 s／−16.8 % vs p90 218.970）**、spectral steps forward 7,672／7,491 ms（attn 3,855／kv 1,592／mlp 1,514 avg）、VRAM peak 25,150 MiB（<28 GiB）、host avail min 27,664 MiB；**但 latents vs anchor a211c114：video relL2 1.1118（cos 0.3099）、audio 非 bit-identical（relL2 0.694）→ quality gate FAIL** → 依規則停手、**`speed` 冇跑、perceptual 未做**。CPU-side host-tensor probe（owner 批准）：`p10_reset(S')→forward→p10_reset(S)→forward` bit-exact（A/D）、S' tables well-formed、spectral I/O bookkeeping／audio detach 無偏差（C）、input reshape 正確（E）→ 排除 lib state／table／I/O；**最可能 root cause＝2/3 grid 對 model 係 OOD（NIMNIM §1f 早已預告 relL2 唔應作 gate）**（未直接證明）。報告 `XPU_PORT_PHASE91.md`；下一步 Phase 92：1-step velocity A/B 診斷、fallback plan（0.5× grid／step-0 only／video-only spectral）、perceptual 只在 relL2 過後、之後才 speed；`P11_SPECTRAL` default 維持 off。

#### M3.2 針對 8-Step `res_multistep` 的 Block-Level Residual Cache（LiteCa / CacheDiT 適配）

- **為何不做粗暴的整步跳過？** 在僅有 8 步的 `res_multistep` 下，直接跳過整步容易造成運動模糊或細節丟失；更穩健的做法是 **Mid-Block Selective Caching**。  
- [ ] **實作方式**：剖析 DiT 各層在 Step 2～Step 6 間的輸入/輸出殘差相對變化率（L1 relative delta）。頭尾數層（負責輸入投影與最終高頻收斂）每步必算；中段變化平緩的 30%–45% DiT blocks 在變化率低於門檻時，直接複用上一步快取的 `block_residual`。  
- [ ] **VRAM 預算控管**：若快取全模型每層殘差超出 28 GiB 紅線，改採\*\*「隔層交錯快取（Alternating Even/Odd Block Cache）」\*\*或將殘差以 **FP8 / INT8 per-token scale** 壓縮存放（僅需 `< 1.2 GiB` VRAM），即可再砍掉整體 DiT **20%–30%** 時間。

---

### Milestone 4（終極底層自主化，8 週\+）：Xe2 XMX 原生稀疏注意力取代封閉 Sidecar

> **目標**：徹底擺脫封閉 sidecar 黑盒，支援 **Spark 稀疏注意力 \+ INT8 SageAttention \+ W4A8**，將端到端推向 **`85–110 s`（對比 ComfyUI 達 2.5×～3.2×+ 加速）**。

#### M4.1 為何先前自寫 SYCL FlashAttention 會慢 14.9×？

在 Intel Xe2 (BMG-G31) 上，若以一般標準 SYCL `nd_range` 撰寫純量/向量點積而不呼叫硬體矩陣單元，只會用到 XVE 向量管線，算力不到 XMX 矩陣引擎的 1/10，且極易引發 GRF 暫存器溢出（spill 到 GDDR6）與 131 KB SLM bank conflict。

#### M4.2 正確的自研路徑：XeTLA / ESIMD XMX \+ Persistent Spark Block-Mask

- [ ] **底座選型**：嚴禁從零手刻標準 SYCL 迴圈；直接基於 **`intel/xetla`** 或 **SYCL `joint_matrix` / ESIMD `dpas`（Xe2 16×16×16 BF16/INT8 XMX 指令）** 建立 Dense SDPA baseline，先確認單層速度追平封閉 sidecar（`~16.8 s/step` 等效水準）。  
- [ ] **Persistent Work-Group 調度器**：外層固定只 launch `N_XE_CORES × M` 個常駐 Work-Groups（總 WI 恆定 **`≤ 32,768`**，永久免疫 Phase 60 的 `>98,304` WI 崩潰），由 WG 內部以原子計數器或靜態分片迴圈領取 `(batch, head, q_tile)`。  
- [ ] **疊加 `tela` Spark \+ SageAttention（INT8 $Q{K}^{T}$）**：  
  1. 先對每個 `64` 或 `128` 大小的 Q/K block 做 mean-pooling，快速算出低維度粗略分數矩陣，生成 **Top-K Block Mask**（跳過 50%–70% 無關背景與跨幀冗餘 K/V tiles）。  
  2. 對留下的活躍區塊，將 Q 與 K 動態量化為 **INT8** 送入 Xe2 XMX INT8 DPAS（算力為 BF16 的 2 倍），V 維持 BF16/FP16 累加，完美結合 **Spark 稀疏度** 與 **SageAttention 量化吞吐**。  
- [ ] **進階頻寬壓縮（W4A8 Linear）**：若未來擴展更高解析度或更長幀數，將 DiT 線性層權重由 INT8 進一步壓至 **4-bit 權重 \+ 8-bit 激活（W4A8）**，權重讀取頻寬與常駐 VRAM 再減半。

---

## 4\. 綜合收益預估總表（Projected Trajectory on B70）

以 **1344×768, 124 frames, 8 steps** 為統一基準：

| 演進階段 | 關鍵落地技術 | 預估 DiT (8 steps) | 預估 VAE \+ 其他 | 預估 E2E 總耗時 | 對比 `omni` (267.6s) | 品質屬性 |
| :---- | :---- | :---: | :---: | :---: | :---: | :---- |
| **Current (Phase 75\)** | `MICRO=3` \+ Dense INT8 | 213.0 s (25.1s/step) | 69.1 s | **\~282.1 s** | 0.95× | Exact Gold Parity |
| **Milestone 1** | Fused MLP/KV \+ `MICRO=3` 瘦身 \+ VAE Layout/Tile | \~192 s (\~22.6s/step) | \~48 s | **\~240 s** | **1.11×（正式反超）** | **Exact Gold Parity** |
| **Milestone 2** | `xuan-serve` 常駐 \+ Plato Keys 輕量編碼 | \~188 s | \~42 s *(零冷啟)* | **\~220–230 s** *(含編碼對比省更多)* | **1.20×～1.35×** | Exact DiT / 校準編碼 |
| **Milestone 3** | **Spectral Tracing** \+ Mid-Block Cache | **\~105–115 s** | \~42 s | **\~145–155 s** | **1.75×～1.85×** | 視覺近似無損 (`--spectral on`) |
| **Milestone 4** | **XeTLA XMX \+ Spark 稀疏 INT8 Attn** | **\~55–70 s** | \~38 s | **\~93–108 s** | **2.50×～2.85×+** | 稀疏可控 (`tela` 級體驗) |

---

## 5\. Audio Parity（`relL2` 0.54 / 0.67）專項收斂方針

在不拖慢上述主線速度的前提下，針對 Audio 分支 8 步 ODE 累積相位漂移採取以下輕量治理：

1. **混合精度護欄**：Audio token 序列極短，將 Audio 分支內的 **AdaLN 調變、殘差相加、QK RMSNorm 與 ODE 積分更新（`x += dt * v`）** 全程鎖定為 **FP32**（對總耗時影響 `< 0.3%`）。  
2. **評估指標升級**：時域 PCM `relL2` 對微小相位偏移極度敏感；在測試套件中新增 **Multi-Resolution STFT Magnitude Distance** 與 **Log-Mel L1**，以客觀區分「真實頻譜失真」與「無聽感差異的純相位漂移」。

---

## 6\. 立即行動清單（Immediate Next 5 Actions）

1. **\[Day 1–2\]** 在 Full `p10` (`R=8192`) 單開 `P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0`，確認 Persistent WG 未超 `98,304` WI，量測 warm 單步收益與 VRAM 水位。  
2. **\[Day 2–4\]** 執行 KV `k` 四點中介 FP32 dump，修正 RNE / FMA / `rsqrt` 差異，使 `k` 跨過 `≤ 3.0e-3` gate 並完成 Full Fused A/B 測試。  
3. **\[Day 4–5\]** 將 `P11_ATTN_MICRO=3` 的 staging buffer 改為複用 MLP 閒置 scratchpad（或降 chunk 至 `8192`），把 VRAM Peak 壓回 `≤ 25.0 GiB` 後設為預設。  
4. **\[Week 2\]** 對 Phase 52 的 `69.05 s` VAE 階段做細部計時，落地 oneDNN 3D Conv `ndhwc`/blocked layout 與大 Tile 解碼，直接拿下首個端到端反超 `omni` 的版本。  
5. **\[Week 3+\]** 在不碰封閉 sidecar 的前提下，開分支驗證 **Spectral Tracing（前 2–3 步 0.65× 潛空間降採樣）**，邁向 `tela` 等級的倍數加速。