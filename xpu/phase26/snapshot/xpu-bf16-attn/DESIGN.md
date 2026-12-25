# Ref2VA 高精度 bf16 Attention — Intel XPU 設計與原型

目標：Ref2VA（S ≈ 11,221，Q/K/V bf16）的 attention 又快又準：
- 精度：bf16 QKV + **f32 softmax / f32 accumulation**，輸出 bf16（或 f16）；relL2 vs torch SDPA bf16 ≈ 3e-3 級，避開 f16 omni sidecar 的 8.2e-3 與 dense_fast32 v2 的 NaN。
- 速度：dense flash attention，XMX bf16 16x16x16 / 32x64x32，單 kernel ≤ 98,304 work-item，S=11,221 時明顯快於 255 s/forward 的 dense_fast v1，且不 NaN。

全部基於公開資訊（xuan Apache-2.0 src/kernels/attn_dense_wmma.hip、attn_spark_wmma.hip；Intel oneAPI XMX/ESIMD）。獨立 module，不改現有 dense/p10 路徑，保留 fallback。作者：外鄉人（Orca）。

---

## 1. 現狀診斷

| 方案 | relL2 (L0 vs gold) | 速度 (S=11,221) | 問題 |
|---|---|---|---|
| f16 omni lgrf_sdp sidecar | ~8.2e-3 | 快 | 精度不足（f16 rounding） |
| torch SDPA bf16 | ~3.2e-3 | 參考 | owner venv 唯讀，不適合作為生產路徑 |
| dense_fast v1 (bf16) | 1.77e-3 | 255 s/forward | 太慢（未 tiling/flash，memory bound） |
| dense_fast32 v2 (fp32) | ? | NaN at S=11,221 | softmax/accum 數值不穩（無 max-subtract / online softmax） |

結論：**bf16 儲存 + f32 累積與 softmax 的 flash attention** 是正確設計點：存成本等於 bf16，計算精度接近 fp32，且 online softmax 天然避免 NaN。

---

## 2. 數值設計（核心：穩健的 online softmax）

fast32 v2 的 NaN 通常來自：
1. `exp(s - m)` 在 `m` 未初始化或 max-subtract 做錯時 overflow；
2. fp32 QK 內積在長序列下累積誤差（可用 f32 做，誤差可接受）；
3. 最後 `acc / l` 當 `l` 為 0（全 mask）。

正確的 per-q-row online softmax（flash attention）：

```
m = -inf; l = 0; acc = 0   (fp32)
for each kv block:
    s = Q_row · K_block^T * scale        (fp32 acc from bf16 QK)
    m_new = max(m, max(s))
    if m_new > m: alpha = exp(m - m_new); l *= alpha; acc *= alpha; m = m_new
    p = exp(s - m)        (fp32, s-m <= 0 => p in (0,1], 無 overflow)
    l += sum(p); acc += p @ V_block
out = acc / l   (l > 0 保證，因為每行至少一個 causal kv)
```

- QK：bf16 Q × bf16 K → f32 accum（XMX joint_matrix 或 f32 dot）。
- PV：p(f32) × V(bf16) → f32 accum。
- 最後 `out = bf16(acc / l)`，可選再乘 v_scale（xuan 的 per-head v_scale）。
- NaN 防線：`l` 起始為 0，但每 q-row 至少處理一個 causal kv-block（t=0..s），故 `l > 0`；`m` 初始 `-inf`，第一個 block 後變成有限值。

精度預期：bf16 儲存 + f32 累積的 relL2 應落在 2e-3–4e-3（與 torch SDPA bf16 同量級，優於 f16 sidecar 的 8.2e-3）。

---

## 3. 核心拓樸（Arc B70 / XMX）

- joint_matrix：bf16 A(16×16) × bf16 B(16×16) → f32 acc(16×16)；也支援 32×64×32。
- SLM（取代 RDNA4 LDS）：每 workgroup 放一個 K tile 與 V tile（bf16），Q tile 保持 register。
- sub-group：SIMD32；workgroup 建議 256 thread（8 × SIMD32）。
- 限制：單 kernel launch 總 work-item ≤ 98,304（你們的規定）。S=11,221，q-block=64 → NQ=176；H=32 → H×NQ=5,632 個 q-row，每 WG 循環多個 q-row，WG 數上鎖 384（384×256=98,304）。
- 因果 mask：q-row s 只讀 kv t≤s；block 級剪枝（kv-block 全在 s 之前才進 WMMA，否則 skip），避免 per-token branch。

---

## 4. Kernel 流程（單一 flash-attention kernel，每 WG 處理一個 q-tile，循環多個 q-tile）

```
grid = 1..384 WG（由 host 按 H×NQ_tiles 切分，每 WG 循環），256 thread/WG
SLM: K_tile [64, D] bf16 + V_tile [64, D] bf16 ≈ 16 KiB x2 = 32 KiB（B70 SLM 可容納）

對每個 q_tile (q0..q0+63)：
  1. 載入 Q tile [64, D] 到 register（每 thread 段落）。
  2. m[q]=-inf, l[q]=0, acc[q]=0 (fp32, per q-row, per head)
  3. for kv_tile = 0 .. ceil(S/64)-1:
        if causal && kv_tile_end > q_row: continue  // block-level causal prune
        載入 K_tile [64, D]、V_tile [64, D] 到 SLM（coalesced）
        barrier
        for 16×16 sub-tiles:
            s = Q_sub · K_sub^T (bf16 WMMA → f32 acc)
            online-softmax update (m, l, acc)  // fp32
            p = exp(s - m)  // f32
            acc += p · V_sub (f32 WMMA)
        barrier
  4. out[q] = acc / l → bf16（或 f16），coalesced 寫出
```

SLM 預算：K_tile 64×128×2B = 16 KiB，V_tile 同樣 16 KiB，共 32 KiB；加上小的 per-WG 狀態 < 40 KiB，B70 SLM（per EU 較大）可負荷。

GQA：num_kv_heads < num_heads 時，kv head = q_head / gqa_ratio，K/V tile 複用於多個 q head（SLM 跨 head 复用，省頻寬）。

---

## 5. 與 xuan 現有 dense 路徑的關係

- 新增 `launch_attn_bf16_flash_xpu(queue, q,k,v, out, S,H,D,scale,causal, stream)` —— 獨立函數，不呼叫現有 omni sidecar。
- Dispatcher（你們整合時）：若 `use_bf16_flash` 且 S ≤ kMaxSparseBlocks（NK 受限）且 precision == bf16 → 走此 kernel；否則 dense fallback（現有路徑完全不動）。
- 數值 parity：與 xuan `launch_attn_dense_wmma` 相同輸入 layout（bf16 [S,H,D] row-major），可直接換入 `H3DiTBlock::forward_attn_mlp` 的 dense 分支做 A/B。

---

## 6. 記憶體與限制

- 僅 device pointer（kernel 內）；host→device 透過 pinned staging（weight/KV 已在 device，Q/KV 為 activation buffer）。
- 單 kernel ≤ 98,304 work-item：由 `for_each_1d`（或 WG 循環）強制上鎖 384 WG。
- VRAM：無額外全局緩衝（online softmax 不需要存整個 S×S attention matrix），peak activation = Q/KV input + output，約 `3 × S × H × D × 2B`。S=11,221, H=32, D=128 → 約 110 MB（輸出含在內），遠低於 32 GiB。
- 避免多份 weights：K/V 直接讀 activation buffer，不重複複製。

---

## 7. 預期精度與速度

| 指標 | 預期 | 依據 |
|---|---|---|
| relL2 vs torch SDPA bf16 | ≤ 4e-3 (L0), 銅板 ≤ 2e-3 | bf16 儲存 + f32 accum，與 SDPA 同類 |
| relL2 vs f16 omni sidecar | 明顯更好 (8.2e-3 → ~3e-3) | f32 softmax 消除 f16 rounding |
| NaN | 零（online softmax + max-subtract） | 設計保證 l>0、s-m≤0 |
| S=11,221 wall time | 目標 < 60 s/forward（vs 255 s） | flash tiling + XMX WMMA，待 B70 驗證 |

---

## 8. 交付

1. `DESIGN.md`（本文）
2. `include/xpu_bf16_attn.hpp`：公開 API
3. `src/xpu_bf16_attn.cpp`：SYCL 原型（此環境無 DPC++/B70，未編譯；B70 用 oneAPI 2026.2 驗證）
4. `BUILD.md`：icpx -fsycl 編譯模板
5. `BENCHMARK.md`：benchmark 與驗收計畫

---

## 9. 風險與限制

- 未編譯驗證；XMX joint_matrix API 視 oneAPI 2026.2 實際 header 調整。
- bf16 QK 內積在極長序列（S > 100k）累積誤差可能漸增；Ref2VA S=11,221 在安全範圍。
- 此 prototype 僅做 self-attention（DiT 的 Q=K=V 來源同一 x stream）；cross-attention（如有）另作 kernel。
- 如需 fp16 輸出，最後 epilogue 改 pack_f16 即可，精度略降。

---

## 10. XMX 快路整合（xpu-xmx-kernels）

與 `xpu-xmx-kernels`（item 50）的 `XmxKernels::attention_bf16` 整合：

- 啟用方式：CMake `-DXPU_USE_XMX_KERNELS=ON` 並將 `xpu-xmx-kernels/include` 加入 include 路徑；執行時設 `cfg.use_xmx = true`。
- `launch_attn_bf16_flash_xpu` 優先呼叫 `XmxKernels::attention_bf16(Q, K, V, out, S, S, H, D, causal, q, &err)`（XMX joint_matrix bf16 32×64×32，SLM-staged K/V，online softmax，bf16 RNE 輸出）。
- 降級規則：當 `use_xmx == false`、`output_f16 == true`（XMX 僅支援 bf16 輸出）、或 XMX 回報錯誤時，自動退回至標量 SYCL `bf16_flash_kernel`；精度與行為不變。
- 數值目標與標量版相同：relL2 vs torch SDPA bf16 ≤ 4e-3，零 NaN。
- 需 B70 + oneAPI 2026.2 驗證；此環境無 DPC++ 編譯器，XMX 路徑在 host build 下被 `#ifdef XPU_USE_XMX_KERNELS` 完全編譯出。
