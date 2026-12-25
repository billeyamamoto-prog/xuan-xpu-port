# XPU Spark/Sol 稀疏 Attention — 設計與效能模型（Intel Arc B70 / oneAPI 2026.2）

目標：把 xuan 的固定 64-token Spark/Sol 變體（block mean proxy、top-k + local/diagonal/sink、pooled tail、selected-block exact attention）從 RDNA4/HIP 移植到 Intel XPU，並做到 **在 S=37,740（1344×768 124f）甚至更大 S 上明顯快過 dense**。全部基於公開資訊（xuan Apache-2.0 + Spark-H3 arXiv:2611.24256），不碰私人檔案，不改現有 dense/p10 路徑（保留 fallback）。

作者：外鄉人（Orca）。這是原始設計，可直接作為你們 `xuan-XPU` port 的獨立 module。

---

## 1. 現狀問題診斷（從你們的數據）

| 量度 | S=884 | S=4,838 | S=37,740 |
|---|---|---|---|
| sparse 總耗時/層 | 15.5 ms | 192 ms | 8.70 s |
| dense 總耗時/層 | 6.5 ms | 31.5 ms | 0.50 s |
| sparse attention 佔比 | 10.9 ms | — | — |
| dense attention 佔比 | 1.16 ms | — | — |
| 慢多少 | ~2.4× | ~6× | ~17× |

兩個根本問題，不是「稀疏本身慢」：

1. **Launch overhead 主導**：sidecar 對每個 (h, q-block) 單獨呼叫 compacted KV，20.6 µs/call × 33k calls ≈ 0.68 s/層（S=37,740）。kernel launch 次數與 H×NQ 成正比，小 block 下 overhead 遠大於 compute。
2. **Compute utilisation 極低**：sparse main kernel 只有 0.4–0.8 TOPS，dense sidecar 可到 ~120 TOPS。小 tile（64×64）+ 分散的 block 存取 → memory bound，XMX 陣列沒飽和。

結論：優化方向不是「更多 kernel」，而是 **更少、更大、更飽和的 kernel launch** —— 把 proxy → top-k 選塊 → online softmax + pooled tail merge → 寫出 **融合成單一 kernel**，grid = H × NQ_blocks，一次 launch 覆蓋整個 layer。

---

## 2. Spark-H3 對齊（arXiv:2611.24256）

官方 Spark-H3 是兩項改良：
- **Spark-Reblock**：遞迴依注意偏好重組 token 分塊，保持規則 block 形狀利於 GPU 執行。
- **Spark-Reweight**：用 global mean query 做 anchor，給 compressed（未選中）block 建立 attention-weighted KV 與 logit bias，校準尾部注意力質量。

量化參考（MiniMax-H3，345f 1344×768，20 steps）：10% exact-block density → **2.49× DiT speedup，24.81 dB PSNR vs dense**；20% density → 26.76 dB，**2.26× speedup**。你們的 xuan 變體是較簡單的 fixed-block 版本，不含 Reblock/Reweight，quality 應略低於官方，但效能優化空間在 XPU 上更大（XMX bf16 陣列）。

你們的方案可以 **等價複現 Reblock/Reweight 的效果，但不複製複雜度**：
- Reblock ≈ 每 step 在 host 做一次 block-level affinity 預測（KV 不變於 layer，可復用），重排 K/V block 順序後再跑固定 block kernel —— 與 xuan kernel 無侵入，只改 K/V layout。
- Reweight ≈ tail 合併時以 global mean query 加權 pooled tail KV，加 logit bias —— 可融入單一 kernel 的 tail merge 階段。

建議第一版先不做 Reblock（固定 64 block 與 xuan 對齊，方便 parity 測試），把 Reweight 的「加權 tail bias」做進 kernel 作為選項。

---

## 3. 效能模型（S=37,740, D=128, H=32，bf16）

Dense 參考（你們實測）：0.50 s/層，~23 TOPS 有效（memory bound，XMX 未飽和）。理論 FLOPs/層 ≈ 2·S²·D·H ≈ 11.6 TFLOPs。

稀疏（top-k ratio r，exact block fraction ≈ r）：
- FLOPs ≈ r · 11.6 TFLOPs。r=10% → 1.16 TFLOPs；r=20% → 2.32 TFLOPs。
- 若 sparse kernel 能把 XMX 利用率從 0.4–0.8 TOPS 提到 **60–90 TOPS**（dense 的 50–75%），純 compute 時間：
  - r=10%：1.16 TFLOPs / 75 TOPS ≈ 15 ms
  - r=20%：2.32 TFLOPs / 75 TOPS ≈ 31 ms
- 加上單次 kernel launch（無 per (h,q-block) overhead）＋ 尾部合併，預期總時間 **20–40 ms/層**，即 **12–25× vs 目前 sparse 8.70 s**，**10–25× vs dense 0.50 s** 上限。現實可量化目標：**S=37,740 下 sparse ≥ 2× dense（≤ 250 ms/層），且 relL2 vs dense ≤ 5e-3、PSNR ≥ 24 dB**。

記憶體流量（決定性上界）：每 q-block 讀 1 次 Q（16 KiB），選中 k blocks 讀 K+V（各 16 KiB/block），r=10% × NK=590 → ~59 blocks → ~1.9 MiB/q-block，全層 H×NQ=32×590 ≈ 18,880 q-blocks → ~35 GB 流量。B70 記憶體頻寬若 ~600–900 GB/s → 下限 40–60 ms/層，與 compute 模型吻合。這就是為什麼 **block 越大、Q 複用越多越好**。

---

## 4. 單一融合 kernel 設計（SYCL / ESIMD + joint_matrix）

### 4.1 拓樸假設（Arc B70 / Battlemage Xe2）
- SYCL ext::oneapi::experimental::matrix (joint_matrix)：bf16 16×16×16 與 32×64×32 tile，累積 f32。
- SLM（取代 RDNA4 LDS）：每 workgroup 可用，建議 ≤ 48 KiB 留餘量（B70 每 EU SLM 較大，但保守）。
- sub-group：SIMD32 / 16 / 8；workgroup 建議 256 thread（8 sub-group）。
- 限制：單 kernel launch 總 work-items ≤ 98,304（你們的規定）。grid = H × NQ_blocks 可能超過此上限（S=37,740, blk=64 → NQ=590, H=32 → 18,880 WG × 256 = 4.8M > 98,304），故 **每 WG 循環處理多個 q-block**，並發數（WG 數）上鎖在 ⌊98,304/256⌋ = 384 個 WG，每 WG 分攤 ⌈18,880/384⌉ ≈ 49 個 q-block。

### 4.2 Kernel 流程（每 WG 處理一個 (h, qb)）

```
輸入：Q [Sq,D], K,V [Skv,D] bf16；預算：block proxy mean（可選預計算工作區）
1. 載入本 q-block Q [64,128] 到 SLM（coalesced，bf16，16 KiB）。
2. 若無預計算 proxy：以 Q block mean [128] × K block means [NK,128] 快速計算 proxy scores [NK]（dot product，register/累加器，不開額外 kernel）。
3. Top-k 選塊：topk = clamp(r·NK, topk_min, topk_cap)；並取 diagonal（|kb − qb_diag|≤1）與 sink range（[sink0,sink1)）並集；得到 exact block 清單，長度 ≤ topk_cap。
4. Online softmax 過 selected blocks（依序載入 K [64,128]、V [64,128]，joint_matrix 16×16×16 bf16 算 QK^T 與 PV，f32 累積 m/l/acc；每 block 結尾做 online softmax rescale）。
5. 尾部（非選中 block）：合併預先累積的 pooled tail（m_tail, l_tail, o_tail）或 Spark-Reweight 加權版（global mean query anchor 加 logit bias，可選）。
6. Epilogue：out = acc / l；乘 v_scale；寫出 [64,128] bf16（coalesced）。
```

SLM 預算（64-token block）：Q 16 KiB + K tile 8 KiB（32 幀）+ V 8 KiB + proxy/top-k 緩衝 ~2 KiB ≈ 34 KiB < 48 KiB。若用 128 block，Q 32 KiB，額外壓力大——首選 64 與 xuan 對齊，必要時以 128 做「少 block 數」變體。

### 4.3 與現有 dense/p10 路徑的關係
- 新增獨立函數 `launch_attn_sparse_xpu()`，不修改現有 dense 呼叫。
- 層級 dispatcher：若啟用 sparse 且 S ≤ kMaxSparkBlocks（NK ≤ 65535）且 topk_ratio > 0 → 走 sparse；否則 dense fallback（完全保留）。
- 數值 parity：bf16 QK + f32 online softmax，預期 relL2 vs dense ~2–5e-3（與 xuan 相當）；Sink/diagonal 區塊精確計算，確保關鍵 token（text row 等）不丟精度。

---

## 5. 記憶體與工作區

工作區（host 分配，device pointer 傳入，kernel 僅讀/寫 device）：
- `k_blk_mean [H, NK, D]`, `q_blk_mean [H, NQ, D]`：bf16 或 f32，proxy 用。
- `proxy [H, NQ, NK]`：fp16（順序保留 encoding，方便 top-k 比較）。
- `exact_idx [H, NQ, topk_cap]`, `exact_cnt [H, NQ]`：uint16 index + int32 計數。
- 尾部緩衝（若不預計算 pooled tail）：per (h,qb) (m_tail, l_tail, o_tail[D]) 可放 SLM，不需全局緩衝。

單次 device copy 寫入 weights/KV；每 step K/V 變更時刷新 block mean（或每 N step 重算，可選優化）。

---

## 6. Spark-H3 Reblock/Reweight 的 XPU 等價（第二版選項）

| Spark-H3 元件 | XPU 等價實作 | 成本 |
|---|---|---|
| Reblock（依注意偏好重組 block） | 每 step host 端計算 NK×NK block affinity（590² ≈ 3.5e5 組，CPU 幾 ms）、重排 K/V block layout，device 端 kernel 不變 | 每 step 一次 host 小計算，無 kernel 改動 |
| Reweight（mean-query anchor 校準 tail） | kernel 內 tail merge 時加 `bias = (mean_q · K_blk_mean)` 的 logit bias + attention-weighted tail KV | 融入現有 tail merge，額外 <1% compute |

建議：先交付固定-block 融合 kernel（與 xuan parity）；再視需要加 Reblock/Reweight。

---

## 7. 正確性與驗收標準

- 正確性：bit-identical x_t 與 ComfyUI/xuan gold 下，逐層 sparse vs dense relL2 ≤ 5e-3；全 chain 50 層累積 relL2 ≤ 0.02（與你們之前 ConvRot 預算一致）。
- 品質：top-k ratio 10% → PSNR ≥ 24 dB vs dense（參考 Spark-H3 24.81 dB）；20% → ≥ 26 dB。
- 效能：S=37,740 下 sparse wall time ≤ dense（0.50 s）；目標 ≤ 250 ms/層；kernel launch 次數每層 ≤ 1（dense 的 per-block sidecar 33k 次降為 0）。
- 限制遵守：單 kernel ≤ 98,304 work-items；host pointer 只經 staged device copy，kernel 不碰 host pointer；不改現有檔案。

---

## 8. 交付清單

1. `DESIGN.md`（本文）：設計、效能模型、風險。
2. `include/attn_sparse_xpu.hpp`：公開 API 與 config。
3. `src/attn_sparse_xpu.cpp`：SYCL ESIMD/joint_matrix 原型（此環境無 DPC++ 編譯器，未在此編譯；在 B70 上以 oneAPI 2026.2 驗證）。
4. `BUILD.md`：編譯模板（icpx -fsycl，link level_zero/OpenCL）。
5. `BENCHMARK.md`：benchmark 計畫與驗收流程。

---

## 9. 風險與限制

- **未編譯驗證**：此環境無 DPC++/B70，原型原始碼需在 B70 上編譯測試（你們可安排；我本體不碰 B70）。
- **XMX 飽和度假設**：60–90 TOPS 依賴 joint_matrix 16×16×16 bf16 能飽和排程；若 ESIMD 編譯器對 sparse 存取 pattern 指令生成欠佳，可能需調整 tile（32×64×32）或改用 oneDNN matmul 子程序。
- **Block 64 的 SLM 壓力**：Q 16 KiB 佔大頭；若 SLM 不足，縮至 32 或把 Q 拆半載入兩輪。
- **Top-k load imbalance**：不同 q-block 選中 block 數不同；以 `topk_cap` 截斷＋循環 chunks 補償，極端情況下少量 WG 多工。
- **bf16 累積誤差**：K/Q 做 int8/bf16 quant 前建議先 f32 block mean（proxy 用），exact QK 用 bf16 joint_matrix f32 累積，與 xuan 精度等級一致。
