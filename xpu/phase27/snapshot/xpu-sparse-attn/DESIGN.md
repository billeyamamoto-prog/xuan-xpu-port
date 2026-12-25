# XPU Spark/Sol 稀疏 Attention — XMX 重新設計（Intel Arc B70 / oneAPI 2026.2）

目標：把 xuan 的固定 64-token Spark/Sol 變體（block mean proxy、top-k + local/diagonal/sink、pooled tail、selected-block exact attention）移植到 Intel XPU，並用 XMX joint_matrix bf16/int8 重新設計，使得 **在 S=37,740 與 S=149,163 上明顯快過 dense，或至少大幅縮小差距**。全部基於公開資訊（xuan Apache-2.0 + Spark-H3 arXiv:2611.24256），不碰私人檔案，不改現有 dense/p10 路徑（保留 fallback）。

作者：外鄉人（Orca）。這是原始設計，可直接作為你們 `xuan-XPU` port 的獨立 module `xpu-sparse-attn/`。

---

## 1. 現狀問題診斷（從你們的數據）

| 量度 | S=884 | S=4,838 | S=37,740 |
|---|---|---|---|
| sparse 總耗時/層 | 15.5 ms | 192 ms | 8.70 s |
| dense 總耗時/層 | 6.5 ms | 31.5 ms | 0.50 s |
| 慢多少 | ~2.4× | ~6× | ~17× |

兩個根本問題，不是「稀疏本身慢」：

1. **Launch overhead 主導**：舊實作對每個 (h, q-block) 單獨呼叫 compacted KV，每次 ~20 µs × 33k calls ≈ 0.68 s/層（S=37,740）。kernel launch 次數與 H×NQ 成正比，小 block 下 overhead 遠大於 compute。
2. **Compute utilisation 極低**：sparse kernel 只有 0.4–0.8 TOPS，dense sidecar ~120 TOPS。小 tile（64×64）+ 分散 block 存取 → memory bound，XMX 陣列沒飽和。

結論：優化方向不是「更多 kernel」，而是 **更少、更大、更飽和的 kernel launch** —— 把 proxy → top-k 選塊 → online softmax + pooled tail merge → 寫出 **融合成單一 kernel**，grid = H × NQ_blocks，一次 launch 覆蓋整個 layer。

---

## 2. Spark-H3 對齊（arXiv:2611.24256）

官方 Spark-H3 是兩項改良：

- **Spark-Reblock**：遞迴依注意偏好重組 token 分塊，保持規則 block 形狀利於 GPU 執行。
- **Spark-Reweight**：用 global mean query 做 anchor，給 compressed（未選中）block 建立 attention-weighted KV 與 logit bias，校準尾部注意力質量。

量化參考（MiniMax-H3，345f 1344×768，20 steps）：10% exact-block density → **2.49× DiT speedup，24.81 dB PSNR vs dense**；20% density → 26.76 dB，**2.26× speedup**。你們的 xuan 變體是較簡單的 fixed-block 版本，不含 Reblock/Reweight，quality 應略低於官方，但效能優化空間在 XPU 上更大（XMX bf16 陣列）。

你們的方案可以 **等價複現 Reblock/Reweight 的效果，但不複製複雜度**：

- **Reblock** ≈ 每 step 在 host 做一次 block-level affinity 預測（KV 不變於 layer，可復用），重排 K/V block 順序後再跑固定 block kernel —— 與 xuan kernel 無侵入，只改 K/V layout。（v2 選項，本版不動 K/V layout）
- **Reweight** ≈ tail 合併時以 global mean query 加權 pooled tail KV，加 logit bias —— 已融入單一 kernel 的 tail merge 階段（`cfg.reweight_tail` 開關）。

建議第一版先不做 Reblock（固定 64 block 與 xuan 對齊，方便 parity 測試），把 Reweight 的「加權 tail bias」做進 kernel 作為選項。

---

## 3. XMX 重新設計（核心）

### 3.1 硬體模型（Arc Pro B70, Xe-LP+）

| 項目 | 數值 | 用途 |
|---|---|---|
| XMX BF16 dot | 16×16×16 / 32×64×32 | QK / PV 核心 tile |
| XMX INT8 dot | 8×16×32 | 選擇性 int8 weight（未來擴展）|
| BF16 accum | FP32 accumulator on XMX pipe | 與 item 44 策略一致 |
| SLM per EU | up to 64 KiB | Q/K/V tile staging, 激活緩衝 |
| Sub-group | 16/32 threads (SIMD16/SIMD32) | joint_matrix scope |
| L3 cache | ~24–48 MB | cross-EU activation reuse |
| Work-item limit | 98,304 per kernel launch | grid size 上限（安全規則）|

### 3.2 單一融合 kernel 結構

每 workgroup (WG) 處理一個 (head h, query block qb) 槽位；WG 數上鎖在 ⌊98,304 / 256⌋ = 384 個，每 WG 循環處理多個 q-block，這樣總 work-items 永遠 ≤ 98,304。

**SLM 配置（per WG，64-token block，D=128）— Phase 26（兩種 variant，launch 依 device local_mem_size 選擇）：**

| 緩衝 | staged (B70, 128 KiB) | unstaged (64 KiB) |
|---|---|---|
| Q block [64,128] bf16 | 16 KiB（每 slot 載入一次，全程複用） | 16 KiB |
| S scores [64,64] f32 | 16 KiB | 16 KiB（P 就地寫入前半） |
| O 輸出累積 [64,128] f32 | 32 KiB（含 top-k/tail scratch 借用） | 32 KiB |
| K/V 雙緩衝 2×(K+V) [64,128] bf16 | 64 KiB（K_{i+1}/V_{i+1} 於 block i prefetch；P 覆寫活動緩衝的死 K 半區） | —（K/V tile 直接從 global 以 row stride 載入） |
| **總計** | **128 KiB = 131,072 B** | **64 KiB** |

B70 local_mem_size = 131072 → staged variant；SLM 不足的 device 自動落回
unstaged。top-k 選塊改為 SLM 合作式 histogram（Phase 26，取代 per-thread
循序掃描 + private-array spill），細節與量測見 **NOTES-IMPL.md §10**。

**Kernel 流程（每 WG，每 (h,qb)）：**

1. **Load Q block** → SLM [64,128] bf16（coalesced，一次載入，複用）。
2. **Top-k block selection** 從 proxy row [NK]（順序編碼 fp16，大 endian 映射為大 float）：
   - sub-group parallel scan，包含 sink range 與 diagonal blocks
   - 結果：candidate block 清單 [topk_cap]
3. **Online softmax over exact blocks**（對每個 selected block kb）：
   - 載入 K [64,128] + V [64,128] → SLM
   - **XMX joint_matrix QK**: Q[64,128] × K^T[128,64] → scores[64,64] f32（ragged edge block 或非 XMX device 降級到 scalar sub-group dot）
   - Online softmax：更新 m_i, l_i；scores rescale
   - **XMX joint_matrix PV**: scores[64,64] × V[64,128] → out[64,128] f32（累積）
4. **Pooled tail merge**（非 selected blocks）：
   - block-mean 近似：tail logit ≈ Q_mean @ k_blk_mean[kb]
   - Spark-Reweight 選項：加 global mean query logit bias
   - Online softmax merge 與 exact 結果
5. **Epilogue**：out = acc / l × v_scale，寫出 [64,128] bf16（coalesced）

### 3.3 XMX 實作與 Scalar fallback（本版已實作，待 B70 驗證）

`xmx_qk_bf16` / `xmx_pv_bf16` 已是**真實的 joint_matrix device 實作**（不再是
stub）：16×16 bf16 tiles、f32 accumulator、QK^T 以 col_major K^T tile 直接讀
global K、PV 以 bf16 P（softmax 後 RNE 寫入 S 前 8 KiB）× row_major V。兩者皆為
whole-workgroup cooperative device function（內含 grouped barriers），由單一
fused kernel 呼叫（不另開 kernel）。細節、API 假設與 B70 runbook 見
**NOTES-IMPL.md**。

Fallback 規則：host 無 SYCL、非 GPU device、或 SLM 不足 → `use_xmx=false`；
個別 ragged edge block（`klen % 16 ≠ 0`）在 block 級降級到 scalar path（同一組
SLM buffers、同一 softmax 流程，XMX/scalar 結構性一致）。

### 3.4 工作負載分佈（S=37,740 vs S=149,163）

| 形狀 | block=64 | NQ | NK | H×NQ | WG=384, 每 WG slots |
|---|---|---|---|---|---|
| S=37,740 | 64 | 590 | 590 | 18,880 | 50 |
| S=149,163 | 64 | 2,331 | 2,331 | 74,592 | 195 |

每 WG 處理多個 slots，總 work-items = 384 × 256 = 98,304（精好卡在上限）。

---

## 4. 效能模型

Dense 參考（你們實測）：S=37,740 下 0.50 s/層，~23 TOPS 有效（memory bound，XMX 未飽和）。理論 FLOPs/層 ≈ 2·S²·D·H ≈ 11.6 TFLOPs。

稀疏（top-k ratio r，exact block fraction ≈ r）：
- FLOPs ≈ r · 11.6 TFLOPs。r=10% → 1.16 TFLOPs；r=20% → 2.32 TFLOPs。
- 若 sparse kernel 把 XMX 利用率從 0.4–0.8 TOPS 提到 **60–90 TOPS**（dense 的 50–75%），純 compute 時間：
  - r=10%：1.16 TFLOPs / 75 TOPS ≈ 15 ms
  - r=20%：2.32 TFLOPs / 75 TOPS ≈ 31 ms
- 加上單次 kernel launch（無 per (h,q-block) overhead）＋ 尾部合併，預期總時間 **20–40 ms/層**，即 **12–25× vs 目前 sparse 8.70 s**，且可能接近或優於 dense 0.50 s。
- 現實可量化目標：**S=37,740 下 sparse ≤ dense（≤ 500 ms/層），目標 ≤ 250 ms/層；relL2 vs dense ≤ 5e-3、PSNR ≥ 24 dB**。

記憶體流量（決定性上界）：每 q-block 讀 1 次 Q（16 KiB），選中 k blocks 讀 K+V（各 16 KiB/block），r=10% × NK=590 → ~59 blocks → ~1.9 MiB/q-block，全層 H×NQ=32×590 ≈ 18,880 q-blocks → ~35 GB 流量。B70 記憶體頻寬若 ~600–900 GB/s → 下限 40–60 ms/層，與 compute 模型吻合。這就是為什麼 **block 越大、Q 複用越多越好**。

---

## 5. 記憶體與工作區

工作區（host 分配，device pointer 傳入，kernel 僅讀/寫 device）：

| 緩衝 | 類型 | 大小 | 說明 |
|---|---|---|---|
| q_blk_mean | [H,NQ,D] f32 | H×NQ×D×4 | proxy 用 |
| k_blk_mean | [H,NK,D] f32 | H×NK×D×4 | proxy + tail |
| proxy | [H,NQ,NK] bf16 (ordered) | H×NQ×NK×2 | top-k 比較 |
| v_scale | [H,D] f32 | H×D×4 | epilogue scale |
| global_mean_q | [H,D] f32 | H×D×4 | reweight_tail 時啟用 |
| exact_idx | [H,NQ,topk_cap] uint16 | H×NQ×topk_cap×2 | selected block 索引 |
| exact_cnt | [H,NQ] int32 | H×NQ×4 | selected block 計數 |

單次 device copy 寫入 K/V；每 step K/V 變更時刷新 block mean（或每 N step 重算，可選優化）。

---

## 6. 與現有 dense/p10 路徑的關係

- 新增獨立函數 `launch_attn_sparse_xpu()`，**不修改**現有 dense 呼叫。
- 層級 dispatcher：若啟用 sparse 且 `NK ≤ 65535` 且 `topk_ratio > 0` → 走 sparse；否則 dense fallback（完全保留）。
- `cfg.force_dense_fallback = true` 可強制 dense（呼叫者設定，本 module 不動）。
- 數值 parity：bf16 QK + f32 online softmax，預期 relL2 vs dense ~2–5e-3（與 xuan 相當）；Sink/diagonal 區塊精確計算，確保關鍵 token（text row 等）不丟精度。

---

## 7. 正確性與驗收標準

- 正確性：bit-identical x_t 與 ComfyUI/xuan gold 下，逐層 sparse vs dense relL2 ≤ 5e-3；全 chain 50 層累積 relL2 ≤ 0.02（與你們之前 ConvRot 預算一致）。
- 品質：top-k ratio 10% → PSNR ≥ 24 dB vs dense（參考 Spark-H3 24.81 dB）；20% → ≥ 26 dB。
- 效能：S=37,740 下 sparse wall time ≤ dense（0.50 s）；目標 ≤ 250 ms/層；kernel launch 次數每層 ≤ 2（prep + fused，vs 舊版 ~33k sidecar calls）。
- 限制遵守：單 kernel ≤ 98,304 work-items；host pointer 只經 staged device copy，kernel 不碰 host pointer；不改現有檔案。

---

## 8. 交付清單

1. `DESIGN.md`（本文）：設計、效能模型、風險。
2. `include/attn_sparse_xpu.hpp`：公開 API 與 config（XMX joint_matrix QK/PV helper 聲明 + host/device 共用 pure-logic utilities）。
3. `src/attn_sparse_xpu.cpp`：XMX joint_matrix 實作（QK^T / PV device kernels + 融合 kernel 整合；此環境無 DPC++ 編譯器，未在此編譯；在 B70 上以 oneAPI 2026.2 驗證，見 NOTES-IMPL.md）。
4. `tests/test_sparse_attn.cpp`：host C++20 unit test（workspace 計算、top-k ratio、bf16 RNE、top-k 選塊、online-softmax 合併順序 reference）。
5. `BUILD.md`：編譯模板（icpx -fsycl，link level_zero/OpenCL）。
6. `BENCHMARK.md`：benchmark 計畫與驗收流程。
7. `NOTES-IMPL.md`：XMX 實作筆記（結構選擇、API 假設、SLM 額度、B70 build/runbook、風險）。

---

## 9. 風險與限制

- **未編譯驗證**：此環境無 DPC++/B70。XMX joint_matrix 實作已完成（本版），但所有 device 端程式碼需在 B70 以 `icpx -fsycl`（oneAPI 2026.2）編譯驗證；joint_matrix API 拼寫、16×16 bf16 × SIMD32 形狀、64 KiB SLM 額度為三大驗證點，清單與 fallback 計畫見 **NOTES-IMPL.md** §6–§8。
- **XMX 飽和度假設**：60–90 TOPS 依賴 joint_matrix 16×16×16 bf16 能飽和排程；若 ESIMD 編譯器對 sparse 存取 pattern 指令生成欠佳，可能需調整 tile（32×64×32）或改用 oneDNN matmul 子程序。
- **Block 64 的 SLM 壓力**：Q 16 KiB + K 16 KiB + V 16 KiB ≈ 48 KiB，接近 64 KiB SLM 上限；若 SLM 不足，縮至 block 32 或把 Q 拆半載入兩輪。
- **Top-k load imbalance**：不同 q-block 選中 block 數不同；以 `topk_cap` 截斷＋ WG 循環多 slots 補償，極端情況下少量 WG 多工。
- **bf16 累積誤差**：K/Q 做 int8/bf16 quant 前建議先 f32 block mean（proxy 用），exact QK 用 bf16 joint_matrix f32 累積，與 xuan 精度等級一致。
- **Reblock 未實作**：本版保持固定 block 與 xuan parity；Reblock 需 host 端 block affinity 重排 K/V layout，v2 選項。
