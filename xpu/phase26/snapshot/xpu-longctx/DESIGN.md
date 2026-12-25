# xuan 長序列 S≥149k context window / two-pass 加速 — Intel XPU 設計與原型

目標：讓 S=149,184（1344×768 124f latent，50 層 DiT）級或更長影片在 Intel Arc B70（32GB，oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL，bf16 XMX 16x16x16 與 32x64x32）上可跑，且品質可接受。目前 Phase 10 chunked dense DiT 在 S=37,740 27s/step，S=149,184 293.9s/step（attention 256s，≈87%）；fixed-block Spark/Sol 原型正確但比 dense 慢 9–26×。

依據：xuan README 的 native ultra-long 1088p two-pass（10.1s/243f @S=147,740；15.1s/362f @S=219,536，全駐留 32GB；Q-chunked long-seq attention S>96K、prefix-only d_h_static_、chunked FinalLayer；kMaxSparkBlocks 2048→65535；Spark topk=0.20；reuse_kv=0）與 src/models/h3/（h3_block.cpp chunked_attn / forward_body_chunked / stage_k_bf16、h3_sampler.cpp DualPassScheduler dense_steps+spark_topk、h3_full_modes/twopass Stage A→B1→C→B2→D）。

全部基於公開資訊（xuan Apache-2.0）；獨立 module，不改現有 dense/p10 路徑，保留 fallback。作者：外鄉人（Orca）。此環境無 DPC++/B70，原型不在此編譯；B70 驗證由你們安排。

---

## 1. 問題分析

Attention 成本 O(S²·H·D)。S 從 37,740 → 149,184（×3.95），attention FLOPs ×15.6，27s → 256s/step 呈線性放大，符合預期。兩個根本問題：

1. **S² 記憶體與頻寬**：dense attention 需要 S×S 注意力矩陣（S=149k 約 88GB f32，不可能），且每步重算全部 QK。
2. **Fixed-block Spark/Sol 慢 9–26×**：per (head, q-block) sidecar launch overhead（如你們之前 ConvRot/attention sidecar 經驗），小 block launch 沒把 XMX 陣列飽和（0.4–0.8 TOPS vs dense 120 TOPS）。

結論：優化方向是 **Q-chunked flash attention（單 launch 處理一個 Q-chunk，KV 分塊串流，online softmax，O(S) 記憶體）+ prefix KV 複用（d_h_static_，上下文/keyframe KV 算一次複用）+ 時域滑動窗（context window 只看最近 W 幀 + keyframes）+ Spark top-k 區塊級剪枝 + chunked FinalLayer**。這與 xuan README 的 two-pass 路徑一致，只是把 kernel 端從 RDNA4 WMMA 改成 Intel XMX/SYCL，並把 per-block sidecar 改成單一融合 kernel。

---

## 2. 整體架構（與 xuan two-pass 對齊）

```
Stage A  條件/參考編碼（複用 item 17/23/27，不動）
Stage B1 Pass-1 DiT  @544p，S=37,740，dense 前 k 步 + spark 後 n-k 步（top-k=0.20）
Stage C  3D 2x latent upscale 544p→1088p（3D latent upscaler，bf16）
Stage B2 Pass-2 DiT  @1088p，S=149,184，4 步 Turbo LoRA refine，audio 鎖死（bit-exact 與 B1 相同）
Stage D  VAE 解碼 + mux
```

純長序列（非 twopass）情況：單 pass 用相同的 Q-chunked attention + prefix 複用 + 時域窗，直接壓 per-step 時間。

關鍵參數（從 xuan）：dense_steps（P1 前 k 步 dense，其餘 spark）、spark_topk（0.10–0.20）、clip_length=17、token_drop=3、kMaxSparkBlocks=65535（S≤4,194,240 時 Spark 可適用，S=149k OK）。

---

## 3. 核心設計：Q-chunked flash attention（XPU）

### 3.1 核心思路
每次 kernel launch 處理 **一個 Q-chunk**（q0..q0+Bq-1，Bq=256 對齊，xuan kLongSeqAttnChunkRows=16384 上限），KV 分塊（Bk=64）串流進 SLM，per Q-row online softmax（m/l/acc fp32），輸出 bf16。記憶體 O(Bq·Bk·H·D) 不依賴 S²；per-launch work-items ≤98,304（WG 數上鎖 384 @256 thread，每 WG 循環多個 Q-chunk）。

### 3.2 Kernel 流程
```
grid = min(384, n_q_chunks) WG × 256 thread；每 WG 循環 q-chunks
SLM：K_tile [64, D] bf16 + V_tile [64, D] bf16 ≈ 32 KiB

對每個 Q-chunk:
  1. 載入 Q tile [Bq, D]（bf16，coalesced）
  2. 每 Q-row: m=-inf, l=0, acc=0 (fp32)
  3. for kv_tile = 0 .. ceil(S/64)-1:
        時域窗/因果 mask：若整個 kv tile 在 q-row 之後（causal）或窗外，skip（block 級剪枝，零 branch）
        載入 K_tile/V_tile 到 SLM
        barrier
        16×16×16 bf16 WMMA: s = Q_sub·K_sub^T (→f32 acc)
        online-softmax 更新 (m, l, acc)；p = exp2(s - m)
        acc += p · V_sub (fp32 WMMA)
        barrier
  4. out[Q-chunk] = acc / l → bf16，coalesced 寫出
```

GQA：num_kv_heads < num_heads 時，K/V tile 複用於多個 q head（SLM 跨 head 複用，省頻寬）。

### 3.3 與 xuan block chunking 的關係
xuan forward_body_chunked 已把 Q 切成 attn_chunk_tokens（256 對齊，最多 128 chunks，stage_k_bf16 旋轉 K stage）。XPU 版沿用同樣的 **Q-chunk × KV-block** 拓樸，把 attn_dense_wmma/spark_wmma 換成單一融合的 `launch_qchunked_flash_attn_xpu`；dense path（spark_topk=0）與 spark path（top-k>0，block-level proxy 選塊）共用同一 kernel，只在 skip 決策不同。

---

## 4. Prefix KV 複用（d_h_static_）

上下文框架/keyframes/conditioning 的 K/V 在整個 sampling step 內不變。設計：
- **Prefix KV cache**：每 sampling step 算一次 static prefix 的 K/V（bf16，device），寫入 `prefix_kv_cache [H, S_prefix, D] ×2`；Q-chunk attention 讀取時把 prefix blocks 併進 KV block 流（優先，不重算）。
- **跨步複用**：若該 step 的 conditioning 沒變（例如两-pass 中 B2 的部分條件與 B1 相同），prefix KV 直接複用，零重算。
- 記憶體：S_prefix·H·D·2B×2；S_prefix 假設 4k → ~256 MB，可忽略。

---

## 5. 時域滑動窗（context window）

Context-window 模式下，每幀只參與自己 + keyframes + 最近 W 幀（W 可設，例如 8–16 latent frames）的注意，其餘 KV block 在 block 級 skip。這把有效 S² 約降到 S·(W + n_keyframes)，對超長影片是決定性加速。窗邊界按 latent frame 對齊（patch_size_t=4），避免切半幀。

品質影響：遠幀交互略微損失，但 keyframes 補足關鍵幀；可先開 W=16 驗證 relL2，再調整。

---

## 6. Spark top-k 區塊級剪枝

- Block-level proxy：Q block mean × K block mean → proxy scores [NQ, NK]（fp16 ordered u16，與 xuan spark_proxy_scores_u16 一致）。
- top-k = clamp(ratio·NK, topk_min=4, topk_cap=64)；並集 diagonal（|kb−qb_diag|≤1）與 sink range。
- 選中 block 走精確 QK；未選中進 pooled tail（block-mean 近似，xuan spark_select_and_tail）。
- 調度：single kernel 處理 select+attn，避免 per (h,q-block) sidecar launch（這是你們之前 0.4–0.8 TOPS 的主因）。

---

## 7. Chunked FinalLayer / 投影

FinalLayer（proj_out）按 Q-chunk 分塊計算，避免一次性材料化 S×D 輸出；與 Q-chunked attention 同一 kernel epilogue 內完成，減少 DRAM 來回。

---

## 8. 記憶體模型（B70 32GB）

| 項目 | 估算（S=149,184, H=32, D=128, bf16） |
|---|---|
| KV cache (K+V) | 2 × 149,184 × 32 × 128 × 2B ≈ 2.4 GB |
| Prefix KV cache (S_prefix=4k) | ≈ 256 MB |
| Q-chunk activation (Bq=256) | ≈ 32 MB |
| 殘差/MLP 緩衝 | < 1 GB |
| 模型權重 (INT8 ConvRot DiT) | 模型相關，與 VMM 池共用 |
| 總額外 | < 4 GB，遠低於 32 GB |

**不需要 S×S attention matrix**（online softmax），這是讓 S=149k 可行的關鍵。`plan_memory_bytes()` 報告 worst-case，供 VMM pool 排程；避免 overcommit（xuan 既有規則：單一 weights device copy、pinned staging）。

---

## 9. 效能模型（預期，B70 驗證）

| 場景 | 目前 | 目標（本設計） | 依據 |
|---|---|---|---|
| S=37,740 attention | 10.9 ms（你們量的） | ≤ 10.9 ms（不退步） | Q-chunked flash 與 dense 同量級 |
| S=149,184 attention | 256 s/step | 目標 ≤ 100 s/step | dense ×15.6 → 400s；spark top-0.2 ×0.2 + Q-chunk 頻寬優勢 → ~80–100s |
| S=149,184 full step | 293.9 s | 目標 ≤ 180 s | attention 佔 87%，壓到 ~1/3 |
| 兩-pass (544p P1 + 1088p P2 4 步) | — | P1 ~430s + P2 ~400s ≈ 14 min/39f 1088p | 與 xuan 10.1s/243f @147k 同量級 |

品質：spark top-0.2 relL2 vs dense ≤ 5e-3/層（與你們之前 ConvRot 預算一致）；滑動窗 W≥16 與 keyframes 保持視覺一致性（PSNR 與 full attention 比，損失可接受）。

---

## 10. 交付

1. `DESIGN.md`（本文）
2. `include/xpu_longctx_xpu.hpp`：公開 API（LongCtxConfig, LongCtxAttention, prefix KV, sliding window）
3. `src/sycl_kernels.cpp`：Q-chunked flash attention + prefix KV build + chunked final layer（SYCL 原型，B70 編譯驗證）
4. `src/xpu_longctx_xpu.cpp`：host driver（二-pass 調度、chunk plan）
5. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`

---

## 12. XMX 快路整合（xpu-xmx-kernels）

與 `xpu-xmx-kernels`（item 50）的 `XmxKernels::attention_bf16` 整合：

- 啟用方式：CMake `-DXPU_USE_XMX_KERNELS=ON` 並將 `xpu-xmx-kernels/include` 加入 include 路徑；執行時設 `cfg.use_xmx = true`。
- `launch_qchunked_flash_attn_xpu` 優先呼叫 `XmxKernels::attention_bf16(q, k, v, out, S, S, H, D, causal, q, &err)`（XMX joint_matrix bf16，SLM-staged K/V，online softmax，bf16 輸出）。Prefix KV 自然包含：我們傳入完整 K/V buffer（prefix 即其前 s_prefix 個 token）。
- 降級規則：當 `use_xmx == false`、`output_bf16 == false`（XMX 僅支援 bf16 輸出）、`sliding_window == true`（XMX 不支援時域窗）、前綴與主 K/V buffer 不連續（需額外拷貝）、或 XMX 回報錯誤時，自動退回至標量 Q-chunked SYCL kernel；精度與行為不變。
- 數值目標與標量版相同：relL2 vs dense attention ≤ 5e-3/層（與 Spark/Sol 同量級），零 NaN。
- 需 B70 + oneAPI 2026.2 驗證；此環境無 DPC++ 編譯器，XMX 路徑在 host build 下被 `#ifdef XPU_USE_XMX_KERNELS` 完全編譯出。

---

## 11. 風險與限制

- **未編譯驗證**（此環境無 DPC++/B70）。XMX joint_matrix API 須在 oneAPI 2026.2 headers 上確認。
- Fixed-block Spark 與 dense 的品質差距（relL2）須在 B70 上逐層驗證；若 top-0.2 仍超預算，降至 0.05–0.10 或加關鍵層 dense。
- 時域滑動窗是近似；若要求 lossless，設 W = S（退化成全序列 Q-chunked flash，仍比 dense 快）。
- Prefix KV 跨步複用需 conditioning hash 比對，避免條件改變卻用舊 KV。
- 不改動現有 dense/p10 路徑；此模組作為 `use_longctx` 開關下的替代 attention dispatcher。
