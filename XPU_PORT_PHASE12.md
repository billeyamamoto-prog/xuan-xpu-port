# XPU 第十二階段：Spark 稀疏 attention XPU kernel（xuan Sol/Spark 語意）

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_fda0206eae4c`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE11.md`、`docs/PORTING_XPU.md`；xuan `src/kernels/attn_spark_wmma.hip`（只讀語意）。
所有數字皆同一張 B70（Arc Pro B70 32GB，oneAPI 2026.2.1 / dnnl 2026.1.1 / owner venv 唯讀）實測；owner venv / ComfyUI / 系統套件皆唯讀，未修改；owner 容器健康；B70 保持開機（本階段中途一次 Oops→zombie 由我回報、協調者 SSH reboot+WOL；見 §5）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 新增 `xpu/phase12/`: (1) `attn_spark_xpu.cpp` + `attn_spark_xpu_api.h` — **原創 SYCL** 實作 xuan `attn_spark_wmma.hip` 的 Spark/Sol 語意：block stats（q/k block mean、k mean、v block sum）→ proxy scores（ordered-fp16）→ 門檻 top-k 選 block（histogram top-k + diag±1 + sink）＋ pooled tail（m_tail/l_tail/o_tail from `v_blk_sum`）→ selected-block exact attention（XMX 16x16x16 joint_matrix，f32 online softmax/exp2、bf16 P）→ tail merge（f32，log2 單位）；(2) `p10_long_dit_spark.cpp` — phase-10 chunked DiT 的 **Spark 版**（`P10_ATTN=spark` + `SPARK_TOPK`/`SPARK_SINK0/1`/`SPARK_TAIL`/`SPARK_FULL` 環境變數；預設關閉＝phase-10 dense 路徑不變）；(3) `p12_spark_test.cpp`（ctypes 測試/微基準：在單一 in-order `sycl::queue` 上跑 Spark、獨立 fp32 dense 參考 kernel、selection dump）；(4) torch 參考 `xuan_ref.py`（xuan-exact 語意）與 `p12_test.py`/`p12_cmp_xuan.py`/`p12_real_qkv.py`/`p12_sem.py`/`p12_sdp_probe.cpp`。 |
| **正確性（vs xuan-exact torch 參考 `xuan_ref.py`）** | **2.0–2.3e-3 relL2**（kernel bf16 P 的 rounding 級；cos ≥ 0.99999）於 S=256/1024 H=8 全部 topk 1.0/0.5/0.2/0.1；真實 layer-0 qkv（S=884 H=56，p10 layer-0 dump）**3.05e-4–3.71e-4 relL2**（cos ≥ 0.9999999）；語意 edge cases 全部通過：partial last block（S=884, 1.3–2.0e-3）、topk_ratio 0、sink blocks、include_tail=0、xuan cap（topk≤NK−1）、all-exact（cap_topk=0, topk=1.0）：對 torch fp32 dense 3.05e-4（real S=884）/ 2.23e-3（synthetic）。 |
| **品質（vs dense，真實 layer0 qkv S=884）** | SYCL Spark vs torch fp32 dense relL2：topk 1.0 cap0 **3.05e-4**、1.0 cap1 1.41e-2、0.5 **7.24e-2**、0.2 **0.203**、0.1 **0.294**；與 phase-10 `spark_ref.py` 的數字（3.15e-7、8.9e-2、0.217、0.249）同級但**不完全相同**——`spark_ref.py` 與 xuan kernel 有兩個語意差異（它把 diag 遮蔽後才 top-k；它把 natural-log 的 exact m 與 log2 的 tail u 混著 merge）。見 §4。p10 1-layer final output relL2（video/audio）：S=884 topk0.2 **0.156**/0.0062、S=4838 **0.068**/0.0059、S=37740 **0.114**/0.0229、S=149184 **0.122**/0.0856（全部 finite）。 |
| **速度（B70，p10 chunked，1 layer vs steady state）** | **實測 Spark 比 dense 慢**：steady-state per layer（= nl2/nl10 − nl1 差值）：S=884 **spark 15.5 ms vs dense 6.5 ms**（attn 10.9 vs 1.16 ms，9.4× 慢）；S=4838 **spark 192 ms vs dense 31.5 ms**（attn 162 vs 9.1 ms，17.8×）；S=37740 **spark 8.70 s vs dense 0.50 s**（attn 8.51 s vs 0.327 s，26×）。S=149184 1 layer spark 82.7 s（含 first-call JIT）vs dense 6.06 s；外推 steady-state ~136 s/layer（二次）→ **50 層 ~6800 s/step 級**，唔現實。瓶頸：自寫 XMX 16x16x16 block-sparse main kernel 只到 **~0.4–0.8 TOPS 級**（phase-4 v1 的 0.57 TOPS 機），而 dense 用 owner 的 omni `sdp_fp16` sidecar 約 **120 TOPS**。 |
| **替代路線量測（sidecar compacted-KV）** | 探針：sidecar 單次 call overhead ~**20.6 µs**（q_len=64, kv_len=320, Hq=Hkv=1）；S=37740 要做 56×590=33,040 次 → **~0.68 s/layer**，dense 只需 0.327 s/layer → **一樣唔會快**（20 µs/call overhead 主導）。所以 Spark 要真加速需要一個更好的 block-sparse XMX/ESIMD kernel（32x64x32 或 sidecar 型的 Q_GROUP 吸收），**本階段未達 speedup 目標**。 |
| **記憶體** | p10 spark workspace 額外：S=37740 +1.19 GB（out32 [R,inner] f32 已改成 chunk rows R → 235 MiB at R=8192；sblk [H,NQ,NK] f32 78 MB；km/kmc/vsum [H,NK,D] 51 MB；qm/tail_o 34 MB）；S=149184 **+1.45 GB**（sblk 1.22 GB + …）；monitor（xpu-smi 抽樣 1 s）peak：dense S=37740 5202 MiB / spark 6763 MiB；S=149184 dense 8776 / spark 10313 MiB（抽樣峰值，weights 不在同 process 時）。所有 run 結束 GPU 回 idle 228 MiB、無 zombie、無 Oops。 |
| **重要發現（codegen 交互）** | 把 `attn_spark_xpu.cpp` **include 入 p6/p5 同一個 TU** 會令 **dense 的 KV pass 慢 ~4.7×**（kv 97→461 ms @ S=884 chunk 1024；P10_ATTN 未設的 dense 路徑也一樣）→ **改為獨立 translation unit**（`attn_spark_xpu_api.h`）後 dense KV pass 回復（117 ms，對照 libp10dit 97 ms）。Spark 的 kernel 用獨立 kernel-id 範圍（32001–32021；p5 `fused_prologue` 的 id 範圍 ~9321–13061、`p5_weight_rotate` 9621+GS*10+ROUNDS_MAX 可與 12201 相撞 → 已避開）。 |
| **限制/下一步** | (a) 只做 xuan fixed-64-block Sol 變體，**無**官方 Spark-H3 Reblock+Reweight；(b) 速度未達標（見上）→ 需要更快的 block-sparse XMX/ESIMD kernel 或 sidecar 吸收批次；(c) 未做 end-to-end 影片（只做 p10 1–10 層 forward 與微基準）；(d) S=149184 只有 1 層； (e) sinks 在 p10 未測；(f) 下一步：把 main kernel 改成 32x64x32 tile/ESIMD 或 per-head-qb sidecar 的 Q_GROUP 批次；或接受 xuan-Sol 品質代價後只在高 S 試。 |

**一句話**：以原創 SYCL 實作了 xuan fixed-block Spark/Sol（block stats/proxy/select+tail/main+merge）並以 `P10_ATTN=spark` 接入 phase-10 chunked 路徑；正確性對 xuan-exact torch 參考到 2e-3（real layer-0 qkv 3e-4），品質代價與 phase-10 評估一致（topk0.2 → 0.20 relL2 on real qkv），但**自寫 XMX main kernel 只有 ~0.4–0.8 TOPS → 比 dense sidecar 慢 9–26×**（S=884→37740 steady state）；sidecar compacted-KV 替代路線估 0.68 s/layer @37740 亦無優勢，所以 **Spark 加速本階段未達成**；dense 路徑維持預設、不變；另發現並修正 SYCL codegen 交互（spark TU 需獨立編譯）與 ordered-fp16 編碼、queue 順序等 bug。

---

## 1. 背景與目標（item 15）

phase-10 的評估（`XPU_PORT_PHASE10.md` §6）指出：xuan 的 `src/kernels/attn_spark_wmma.hip` 是 **固定 64-token block** 的 Spark/Sol 變體（block-mean proxy 分數 → top-k + diagonal ±1 + sink → pooled tail（`v_blk_sum`）→ selected-block exact attention + online merge），**唔係**官方 Spark-H3 的 Reblock+Reweight。本次目標（item 15）：
1. 以原創 SYCL/ESIMD 實作 xuan fixed-block Spark/Sol 語意（block stats/proxy/select/tail、exact block attention、merge），接入 p10 chunked 為 optional（`P10_ATTN=spark`/`SPARK_TOPK`），保留 dense fallback。
2. 正確性對照：phase-10 `spark_ref.py`/其他 reference、topk=1.0 與 dense 接近、topk 0.5/0.2/0.1 近似行為與 phase-10 數字一致（或解釋差異）、有限性/NaN/overflow（P10_VSCALE）。
3. 速度/記憶體/限制：dense vs Spark 在可跑 S 的時間、memory peak；估算 1344×768 124f（S=37,740）與 S=149k 的 trade-off。
4. 文件與回報：本檔 `XPU_PORT_PHASE12.md`、`samples/p12_spark/`。

---

## 2. 實作

### 2.1 新增檔案（`xpu/phase12/`）

| 檔案 | 說明 |
|---|---|
| `attn_spark_xpu.cpp` + `attn_spark_xpu_api.h` | **原創 Apache-2.0** SYCL 模組（xuan_xpu_p12 namespace）。**Stage 1a** `block_stats_f16`（每 (h,block) 一 WG，64 rows → mean/sum；partial last block 用 real rows）、`k_head_mean_f16`、`centre_kmeans`（`kmc = km − k_mean`）。**Stage 1b** `proxy_scores`（每 (h,qb) 一 WG 128 threads 做 D=128 SLM reduction；`s = qm·kmc * scale*log2e`；以 `f32_to_ordered_u16`（fp16 bits：正數 ^0x8000、負數 ^0xFFFF → unsigned 比較等於 float 比較）取 ordered-fp16 值存 f32）。**Stage 2** `select_and_tail`：xuan 門檻 = 對 **所有 non-sink blocks**（diag 唔遮蔽）取第 k_select 大 ordered score（2-pass 256-bin SLM histogram：hi byte → lo byte；`k_select=min(topk,n_non_sink)`、`topk=rint(clamp(r)*(NK−n_sink))`、`NK>1` 時 xuan 的 `max(1,min(topk,NK−1))`（`cap_topk` 可關，測試用））；exact = `diag(|kb−(qb+qb_diag_offset)|≤1) | sink | u≥thr`；tail：`m_tail=max u`、`l_tail=Σ len(kb)·exp2(u−m_tail)`、`o_tail[d]=Σ exp2(u−m_tail)·vsum[kb,d]`（`len=min(64,S_kv−kb·64)`）；`include_tail=0` 時 tail 全 0。**Stage 3** `spark_main_exact`：每 (h, 16-row query group) 一 WG（32 threads = 1 sub-group）；loop kb=0..NK−1、只算 exact blocks；QK^T 用 8×(16x16x16) bf16 joint_matrix_mad（Q [16,128] → 8 個 16x16 A tiles；K^T staged 成 `kt[dc*4+tc][16][16]`），score × `scale*log2e` → f32 exp2 online softmax（`m,l` 每 row；`alpha=exp2(m_old−m_new)`）；P 轉 bf16 → P@V 8 個 16x16 f32 accumulators（V [64,128] row-major）；epilogue `mf=max(me,mt)`、`ae=exp2(me−mf)`、`at=exp2(mt−mf)`、`lf=le*ae+lt*at`、`out=(o*ae+ot*at)/lf * out_scale`。→ f32 `out32 [rows, 128]`。**Split API**：`spark_kv_prepare`（每層一次：K stats）、`spark_q_chunk`（每 Q chunk：q block means/proxy/select+tail for chunk 的 q-blocks → main）、`spark_run_views`（單次全序列）、`spark_ws_alloc(S_q,S_kv,H,out_rows)`/`spark_ws_free`/`spark_ws_create/destroy/bytes/out32`。全部 launch ≤ 98304 work-items（per-wave loop）。 |
| `p10_long_dit_spark.cpp` | phase-10 `p10_long_dit.cpp` 的 **Spark 版 copy**（原 dense 路徑邏輯不變、預設 `P10_ATTN` 未設時 `spark_opts_from_env().enabled=false` → 與 phase-10 相同的 kernel 順序、相同的 oneDNN GEMM、相同的 sidecar `sdp_fp16` call）。新增：`SparkOpts`/`spark_opts_from_env()`（`P10_ATTN=spark`,`SPARK_TOPK` (0.2),`SPARK_SINK0/1`,`SPARK_TAIL` (1),`SPARK_FULL`（cap_topk=0））；`P10Ws.spark_ws`；`p10_reset` 在 spark 開啟時 alloc Spark ws（**out_rows=R**，chunk rows only）；`p10_block` 在 KV pass 後（+spark_kv_prepare）、Q pass per chunk 用 `spark_q_chunk`（q chunk 的 qf → out32 → f16 `w.of`，`out_f16_to_bf16 × osc` 共用）取代 sidecar call；`P10Times.spark_ms/spark_kv_ms`；`p10_forward` ms[5]=spark_ms（attention total incl proxy/select/main/tail）、ms[6]=spark_kv_ms（extension；dense 路徑為 0）；`p10_attn_bench`/`p10_mem_info` 支援 spark。 **自己嘅 TU**：只 `#include "attn_spark_xpu_api.h"`（唔 include spark .cpp，避免 codegen 交互，見 §5）。 |
| `p12_spark_test.cpp` | **原創** ctypes 測試/微基準庫 `libp12spark.so`（**一個 in-order `sycl::queue`**、**所有 host↔device 經 `sycl::malloc_host` pinned staging**、**kernel 只收 device USM pointers**）：`p12_attn_bf16`（packed qkv bf16 → Spark → bf16 out；timing 中位數）、`p12_dense_bf16`（獨立 naïve fp32 dense kernel，同一 qkv）、`p12_spark_f16v`/`p12_dense_f16v`（f16 views [S_q,S_kv,H] → f32 out；out_scale；chunked `qb_diag_offset`；`cap_topk`）、`p12_dump_sel`（dump selection: exact_cnt/sel/tail_ml/sblk/tail_o，debug 用；`P12_DUMP_*` env）。 |
| `p12_test.py`, `p12_cmp_xuan.py`, `p12_real_qkv.py`, `p12_sem.py`, `dbg_*.py` | 測試/對照 scripts（synth、real-layer0 qkv、語意 edge cases、selection debug、timing）。 |
| `xuan_ref.py` | torch CPU **xuan-exact** Spark/Sol 參考（與 phase-10 `spark_ref.py` 不同：ordered-fp16 proxy、xuan cap `topk≤NK−1`、top-k threshold 對 **所有 non-sink blocks**（diag 唔遮蔽）、**log2 單位** exact softmax 與 tail merge；partial block mean 用 real rows）。 |
| `p12_sdp_probe.cpp` | 探針：dlopen owner 的 omni lgrf_sdp sidecar `sdp_fp16`，量 per-call overhead（q_len/kv_len/Hq/Hkv）。 |
| `p12_prep.py`, `build_p12.sh`, `runmon.sh` | B70 build 準備（copy xpu/src/p5_*、xpu_i8_gemm、fused_prologue_esimd、adaln_xpu、attn_*、xpu/phase6/p6_dit.cpp、xpu/phase10/p10_run.py/make_inputs.py/spark_ref.py、xpu/phase12/* 到 `/tmp/xuan-xpu-p12`）；icpx 編 `libp12spark.so`、`libp10dit.so`（dense）、`libp10ditspark.so`（`p10_long_dit_spark.cpp` + `attn_spark_xpu.cpp` 兩個 TU）；`p12_p10_run.py`（p10_run.py + `P10_LIB` 環境變數 + 印 ms[5]/ms[6]）。 |
| `XPU_PORT_PHASE12.md`, `samples/p12_spark/` | 本檔、`results.json`、`README.md`、`logs/`。 |

未改：`xpu/src/*`、`xpu/phase6/p6_dit.cpp`、`xpu/phase10/*`、`xpu/phase11/*`、owner venv/ComfyUI/系統套件；無 git commit。

### 2.2 API / 環境變數（B70，p10 spark variant）

```
P10_ATTN=spark            # 啟用 Spark attention（預設未設 = phase-10 dense sidecar path）
SPARK_TOPK=<float>        # topk_ratio, default 0.2（0..1；clamp；xuan: k_select=min(max(1,min(rint(r*(NK-sink))),NK-1),NK-sink)）
SPARK_SINK0 / SPARK_SINK1 # sink KV block range [sink0,sink1)（xuan sink_kv0/1），default 0/0
SPARK_TAIL=0|1            # include pooled tail, default 1
SPARK_FULL=1              # cap_topk=0：topk_ratio=1.0 => 全部 exact（dense-equivalent；否則 xuan cap 會留 1 個 tail block）
P10_VSCALE=<float>        # 同 phase-10（V pre-scale；2^-12 for S>=96k / 真實 conditioning）
```
p10_forward 的 `ms[5]` = Spark attention total（proxy+select+main+tail，所有 chunk、所有 layer）、`ms[6]` = Spark KV-side stats（k block means + k mean + v block sums，所有 layer）；dense 路徑該兩項為 0。
C ABI（`libp12spark.so`）：`p12_attn_bf16(qkv_bf16, out_bf16, S, H, topk, sink0, sink1, include_tail, iters, &ms, warmup, cap_topk)`、`p12_dense_bf16(...)`、`p12_spark_f16v(q16,k16,v16,out32,S_q,S_kv,H,topk,sink0,sink1,include_tail,qb_diag_offset,out_scale,iters,&ms,cap_topk)`、`p12_dense_f16v(...)`、`p12_dump_sel(...)`、`p12_last_error()`。

### 2.3 語意細節（與 xuan `attn_spark_wmma.hip` 對照；重要的差異/注意）

- **partial last block**：q/k block mean 用 real rows（xuan `inv_len = 1/valid_len`）；`v_blk_sum` sum real rows；tail `len=min(64,S_kv−kb·64)`。
- **top-k threshold**：xuan histogram 對 **所有 non-sink blocks**（包括 diag blocks）取 `k_select`-th ordered-fp16 score，再 exact = diag | sink | u≥thr（ties 全收：GB `>=`）。**xuan cap** `topk=max(1,min(topk,NK−1))`（NK>1）→ 即使 topk_ratio=1.0 都只會選 NK−1 個（1 個 tail block）；`SPARK_FULL=1`（cap_topk=0）才是真正 all-exact = dense-equivalent。
- **tail**：`m_tail=max u`、`l_tail=Σ len·exp2(u−m_tail)`、`o_tail=Σ exp2(u−m_tail)·vsum`；merge 用 **log2 單位**（與 xuan 的 exp2/scale*log2e 一致）。
- **sink**：xuan `sink_kv0/1` block range（唔係 token）→ exact（唔入 tail）；`n_non_sink=NK−n_sink`。
- **q-chunk**：`qb_diag_offset = q_row_start/64`（global q-block index）在手動 chunk 路徑中傳遞；p10 的 `spark_q_chunk` 以 `qb = (q_row_start+q0)/64` 直接用 global index。
- **ordered fp16**：儲存為 decoded f32 值（＝ordered u16 的浮點值），selection 比較用 `f32_to_ordered_u16(val)`；跟 xuan 的 ordered-u16 比較順序相同。
- **官方 Spark-H3**：**未**實作 Reblock（landmark tree 重排）+ Reblock 的 anchor-summary K/V + log-mass bias（`XPU_PORT_PHASE4.md` §6.1b/6.1c、`xpu/phase4/spark_public_reference.md`）。本檔只係 xuan fixed-64-block Sol 變體。
- `nk > 65535`（S_kv > 4.19M）：`spark_ws_alloc` / `spark_run_views` 會 return error（`kMaxBlocks=65535`），caller可 fallback dense（本階段未在 p10 做 nk 檢查）。

---

## 3. 正確性（B70 實測）

### 3.1 vs xuan-exact torch 參考（`xuan_ref.py`；synthetic random bf16 qkv → f16/f32 值）

`p12_cmp_xuan.py`（p12_test / p12_cmp_xuan）：
| S (H=8) | topk 1.0 cap0 (all-exact) | topk 1.0 cap1 | topk 0.5 cap1 | topk 0.2 cap1 | topk 0.1 cap1 |
|---|---|---|---|---|---|
| 256 | 2.168e-3 | 2.158e-3 | 2.141e-3 | 2.130e-3 | 2.130e-3 |
| 1024 | 2.228e-3 | 2.221e-3 | 2.162e-3 | 2.072e-3 | 2.048e-3 |
（relL2 SYCL Spark vs `xuan_ref`；`xuan_ref` vs torch dense 同日為 ~4e-7。SYCL vs torch dense 同樣係 2.1e-3（xuan_ref 同 SYCL 都對 dense 同一距離）→ kernel 正確；級別來自 bf16 P rounding 與 f16 QKV 值。）

語意 edge cases（`p12_sem.py`；f16 值、H=4，vs xuan_ref）：
| 測試 | 結果 |
|---|---|
| partial last block S=884（NK=14, 最後 block 52 rows）topk 0.2/0.5/0.1 | 1.576e-3 / 2.005e-3 / 1.316e-3 |
| S_q=64, S_kv=884（q 只有 1 block, kv full; diag offset 0） | rc 0, finite（xuan_ref 只支援 S_q=S_kv；只檢 finite） |
| topk_ratio 0（只有 diag） | 1.987e-3 |
| sink=(0,2) | 2.302e-3 |
| include_tail=0 | 2.340e-3 |
| topk 1.0 cap（xuan cap → k_select=NK−1, 1 tail） | 2.305e-3 |

### 3.2 真實 layer-0 qkv（S=884, H=56）

資料：p10 dense 的 `P10_DUMP_QKVROPE`（layer 0, chunk≥S, `qkvrope.bf16` = packed [884, 3·56·128] bf16；q absmax 12.19, k 12.31, v 29.88）。`p12_real_qkv.py`（f16 inputs, XPU dense fp32 kernel vs torch fp32 dense vs xuan_ref vs phase-10 spark_ref）：

| topk (cap) | vs torch fp32 dense relL2 / cos | vs `xuan_ref` | vs phase-10 `spark_ref.py` | finite |
|---|---|---|---|---|
| 1.0 (cap=0, all-exact) | **3.053e-4** / 1.000000 | 3.05e-4 | 3.05e-4 | True |
| 1.0 (cap=1, xuan) | 1.414e-2 / 0.999900 | 3.05e-4 | 1.414e-2 | True |
| 0.5 | 7.244e-2 / 0.99742 | 3.25e-4 | 7.83e-2 | True |
| 0.2 | 2.033e-1 / 0.97971 | 3.49e-4 | 1.434e-1 | True |
| 0.1 | 2.937e-1 / 0.95896 | 3.71e-4 | 1.916e-1 | True |

（XPU dense f16-in vs torch fp32 dense relL2 8.8e-7；比較：phase-10 `spark_ref.py` 在真實 layer0 得到 1.0→3.15e-7、0.5→8.91e-2、0.2→0.2168、0.1→0.2489。**同級但唔同**的原因見 §4。SYCL 與 spark_ref 的差異主要在 selection（spark_ref 的 top-k 係明確把 diag/sink 遮蔽 −inf 之後取 top-k，再加 diag → 佢選多咗 k_select 個額外 blocks；xuan kernel 係對所有 non-sink blocks 取 top-k 再 union diag → 我哋跟 xuan）；其次 spark_ref 在 merge 時 exact m 是 natural-log（`logits=qk*scale`, `exp`）而 tail u 是 log2-scaled（`s_blk`），混合單位；xuan kernel 全程 log2（exp2）→ 我跟 xuan。）

### 3.3 有限性 / overflow（P10_VSCALE）

- p10 spark 全部 run finite（S=884/4838/37740/149184 1 layer；S=884 10 layers；S=4838 2 layers）→ 冇 NaN/inf。
- `P10_VSCALE=2^-12`（0.000244140625）在 p10 spark 路徑：S=884 topk0.2 → finite；vs dense(2^-12) video relL2 0.1564 / audio 0.00622（同 0.125 的 0.15637/0.00622 一致）；dense 0.125 vs 2^-12 的 relL2 0.0076 → **vscale 不影響 Spark 語意**（V 只在 f16 view 縮放；tail vsum 與 main 都由同一 scaled V → 最後 out_f16_to_bf16 ×osc 還原）。S=149184 與 37740 的 spark run 用的是預設 0.125（synthetic randn t=0.5 條件下無 overflow）→ 如真實 conditioning 請照 phase-11 用 `P10_VSCALE=2^-12`。
- tail 的 `exp2(u−m_tail)` 在 u−m_tail 極負時 underflow 到 0（可接受）；`m_tail` 用 ordered-fp16 decode（clamp ±65504）→ 唔會 inf。

---

## 4. 速度、記憶體、與 dense / 參考的對照

### 4.1 p10 chunked DiT timing（B70；**final split-TU build**；每格 ms）

方法：`p12_p10_run.py chunk <inp> <out> <nlayers> <chunk>`；**steady-state per layer = (nl2 − nl1) 或 (nl10 − nl1)/9**（1-layer 的 spark 數字包含第一次 kernel 編譯 JIT：spark_kv 顯示 ~393 ms；steady state 才是比較基準）；dense 同理（dense 1-layer 已 ~157 ms vs steady 6.5 ms @884，JIT/primitive init 主導 1-layer）。

| S (chunk) | dense 1L blocks / attn | dense steady /layer (attn) | spark 1L blocks / attn | spark steady /layer (attn) | attn 倍數 spark vs dense |
|---|---|---|---|---|---|
| 884 (1024) | 157.3 / 1.23 | **6.5** (1.16) | 894.6 / 332.4 | **15.5** (10.9) | **9.4× 慢** |
| 4838 (8192) | 252.9 / 9.11 | **31.5** (9.1) | 1115.3 / 471.6 | **192** (162) | **17.8× 慢** |
| 37740 (8192) | 737.6 / 331.4 | **495** (327) | 6712.5 / 5908.2 | **8,698** (8,509) | **26× 慢** |
| 149184 (2048) | 6063.4 / 5103.4 | 5880 (5130)（phase 10 量 294 s/step） | 82696.6 / 81326.8 | 外推 ~136,000（二次） | ~26× 慢 |

- 一致：spark 的 main kernel 每 block-group（16 query rows × 1 exact 64-KV block）~1.4 µs → **~0.38–0.76 TOPS**（staging vectorize 後 S=1024 topk0.2 H=56 = 12.2 ms，before 25 ms）。與 phase-4 v1（0.57 TOPS）同級，遠低於 dense sidecar 的 ~120 TOPS。
- 階段開支：spark 1-layer 的 `spark_kv_ms`（第一次 spark kernel JIT）~393 ms 係 one-time；steady-state 的 `spark_kv_prepare` 只 ~0.1 ms/layer（k mean/vsum）。`spark_q_chunk` 的 proxy/select/tail 相對 main 可忽略（S=884 10 layers: spark_ms 10.9 ms/layer 中 main 佔大部分）。
- 沒有做官方 Spark-H3 的 Reblock/Reweight（所以亦冇「50% selection 再加速」等數字）。

### 4.2 品質（p10 1-layer final output，dense vs spark；同 input/seed）

| S | topk | video relL2 | audio relL2 | finite |
|---|---|---|---|---|
| 884 | 0.5 | 0.0259 | 0.00267 | yes |
| 884 | 0.2 | **0.156** | 0.00622 | yes |
| 884 | 0.1 | 0.202 | 0.00678 | yes |
| 4838 | 0.2 | **0.0683** | 0.00590 | yes |
| 37740 | 0.5 | 0.0976 | 0.0251 | yes |
| 37740 | 0.2 | **0.114** | 0.0229 | yes |
| 37740 | 0.1 | 0.125 | 0.0219 | yes |
| 149184 | 0.2 | 0.122 | 0.0856 | yes |
（1-layer 的 relL2：layer0 的 attention 誤差再經 final layer/velocity → video 會比 attention 本身的 relL2 細；兩者都係近似風險。S=884 的 video 0.156 最大，因為 small S 的 64-block 稀疏相對更粗。S=149184 的 audio relL2 0.086 較大，同一個 layer 的 audio rows 少 → 抽樣效應。）
> 注意：以上係 **1-layer**；phase-10/11 的 50 層 end-to-end 品質未必等比例（誤差會累積/放大）；本階段冇做 Spark 50 層 sampling run。

### 4.3 記憶體

- p10 workspace 帳面（`p10_mem_info`）：S=37740 dense 2807 MiB / spark **3994.5 MiB**（+1187 MiB）；S=149184 dense 6009 MiB / spark **7546.5 MiB**（+1537 MiB）。spark ws 構成：`sblk [H,NQ,NK] f32` 78 MB / 1.22 GB；`km/kmc/vsum [H,NK,D] f32` 51 MB / 200 MB；`qm/tail_o [H,NQ,D]` 34 MB / 67 MB；`out32 [R,inner] f32` 235 MB at R=8192（已改為 chunk rows R → 唔再係 [S,inner] 的 1.08 GB / 4.28 GB）；`sel/exact_cnt/tail_ml/sel` 細。
- xpu-smi 抽樣峰值（1 s 間隔、weights 唔在同 process 的 run）：S=37740 dense 5202 / spark 6763 MiB；S=149184 dense 8776 / spark 10313 MiB（抽樣，可能低估峰值；phase-10 量 dense 50 層 S=149k 峰 26.7 GiB 係含 weights）。全部 < 24 GB 目標（此等 1-layer spark run 未含 weights）。
- 所有 run 後：`xpu-smi` GPU util 0%、memory 228 MiB、冇 zombie、冇新增 Oops。

### 4.4 codegen 交互（重要，已修）

- 把 `attn_spark_xpu.cpp` include 入 `p10_long_dit_spark.cpp` 同一個 TU（p6/p5 ESIMD dense 同樣）→ **dense 的 KV pass 慢 4.7×**（S=884 chunk 1024：kv 97→461 ms；`P10_ATTN` 未設、`libp10ditspark.so` 的 dense 路徑同樣慢；`attn_ms`/`mlp_ms` 不變）；把 spark include 放在 `sycl.hpp` 前更慢（KV 9 s）。
- 對照實驗：原 `p10_long_dit.cpp` + `#include "attn_spark_xpu.cpp"` → 同樣 476 ms（不是 p10 spark 版的編輯問題）→ **純 codegen 交互**。
- 修：spark 模組編成 **獨立 TU**（`attn_spark_xpu.cpp` + `attn_spark_xpu_api.h`），`p10_long_dit_spark.cpp` 只 include API header → dense KV pass 回 117 ms（libp10dit 為 97 ms）；spark path 正常。
- 另：kernel-id 衝突已避開：spark 用 32001–32021；p5 `fused_prologue_esimd` 的 id 為 `9321+MODE*1000+GS*10+ROUNDS_MAX`（~9300–13000）、`p5_weight_rotate` 為 `9621+GS*10+ROUNDS_MAX`（可到 12201）→ 最初 12201 撞名（編譯 error `_ZTSSt17integral_constantIiLi12201EE` 重複）→ 已改。

### 4.5 sidecar 探針（Spark compacted-KV 替代路線評估）

`p12_sdp_probe.cpp`（dlopen owner `lgrf_sdp` 的 `sdp_fp16`，in-order queue、device tensors）：
| q_len | kv_len | Hq=Hkv | ms |
|---|---|---|---|
| 1024 | 1024 | 56 | 0.605 |
| 2048 | 37740 | 56 | **15.61**（dense p10 的 per-chunk call，同 phase-10 的 17.5 s/step 一致） |
| 64 | 320 | 1 | **0.0206** |
| 64 | 1024 | 1 | 0.047 |
| 64 | 19200 | 1 | 0.69 |
| 2048 | 320 | 56 | 0.171 |
| 256 | 1024 | 1 | 0.0455 |
→ 若 Spark 用「per-(h,qb) compacted KV + sidecar」：S=37740 = 56×590 = 33,040 calls × 20.6 µs = **~0.68 s/layer** vs dense 0.327 s/layer → **仍慢 2×**（20 µs/call 主導；sidecar Q_GROUP=256 但 q_len=64 只用 1/4）。所以「用 sidecar 做 exact-block」也唔係 free lunch；要真加速需要 improve main kernel（32x64x32 tile / ESIMD）或 sidecar 的多 q-block 批次（唔 exact）。

---

## 5. 事故與安全（重要；全部已修，記錄）

- **第一次 Spark GPU 測試（16:24:03）→ B70 Oops + zombie**：`p12_test.py synth 256 8` 第一次 run 時 python process `Zl`（defunct），journal 同 phase-10 事故簽名：`Oops: general protection fault ... __raw_spin_lock_irqsave ← complete_all ← drm_pagemap_zdd_destroy [drm_gpusvm_helper] ← __drm_pagemap_migrate_to_ram ← do_swap_page`（"python[108108] exited with irqs disabled/preempt_count 1"）。**Root cause：我的測試 harness bug** — 把 NumPy/pageable host pointers 直接傳入 kernel（`bf16qkv_to_f16` kernel 讀 host `qkv_bf16`；out32→bf16 kernel 寫 host `out_bf16`；`p12_dense_bf16` 同樣）→ GPU 讀 host 位址 → xe fault → drm_gpusvm migrate host page → CPU 觸到 → Oops。**修**：所有 host↔device 經 `sycl::malloc_host` pinned staging helper（`h2d_stage`/`d2h_stage` + `dev_buf` grow-only device buffer；為 NULL 才 free），kernel 只收 device pointers（pointer audit 過）。之後 B70 短暫 unreachable（ping fail、SSH reset、No route to host）→ 我立即停手回報（escalation）；coordinator 用 SSH reboot+WOL 16:40 開機（GPU idle 228 MiB、無 zombie、/tmp 清空、owner 容器啟動中）。重來後由最小 S=256/H=8 開始，全程 clean（exit 0、idle 228 MiB、無 zombie、無 Oops）。
- **其他修過的 bug**：(1) `ordered-u16` encode/decode 的 bit 轉換寫錯（正數要 `bits ^ 0x8000`、負數 `bits ^ 0xFFFF`；之前用了 `^0x8000`/`~`）→ 令 proxy scores 變 ±數千、threshold 錯；修後 sblk 與 torch 一致。(2) 測試 harness 用了 **out-of-order** `sycl::queue`（production p5/p10 用 `sycl::property::queue::in_order()`）→ stage 之間 race（select 讀到未寫完的 sblk）→ 改 in-order。(3) 重複 `spark_ws_alloc`（free+realloc）在同一 queue 的第三次 call → `UR_RESULT_ERROR_INVALID_MEM_OBJECT` → harness 在 shape 未變時重用 ws（唔重 alloc）。(4) kernel-id 撞 p5_weight_rotate（12201）→ 改用 32001+。(5) spark include 入 p10 TU 令 dense KV pass 慢 4.7× → split TU（見 §4.4）。(6) `xuan_ref.py`（我自己寫的參考）兩個 bug：`bmean` 用 zero-pad 除以 64（partial block 錯；應除以 real rows）、merge 用 natural-log m 混 log2 tail（應全程 log2）→ 修後對照通過。
- **安全守則遵守**：一個 process 一個 handle/queue（`p10_open` 只有一個；`libp12spark.so` 內一個 in-order queue）；所有 launch ≤ 98304 work-items（per-wave loops；`kMaxGroupsPerWave3=3072`、`block_stats` per_wave 1536 groups ×64、`proxy_scores` 768×128 等）；kernel 只收 device pointer；host I/O 經 pinned staging；VRAM 峰值 < 24 GB；一次一個 GPU job；每一步後檢查 xpu-smi / zombie / dmesg。
- **事故後用過**：S=256/1024/884/4838/37740/149184 的測試與 p10 runs 全部 exit 0、GPU idle 228 MiB、無 zombie、journal 無 Oops（自 16:40 起）。

---

## 6. 限制（誠實）與 correctness 未完成部分

1. **速度未達成 acceleration**：self-written XMX 16x16x16 main kernel ~0.4–0.8 TOPS vs dense sidecar ~120 TOPS → **spark 慢 9–26×**（steady state）。要「5× 減量」需要：更好的 block-sparse kernel（32x64x32 / ESIMD / 用 sidecar 的 Q_GROUP 吸收多個 q-blocks，或 sidecar compacted-KV + 更小 overhead；探針說 per-call 20 µs × 33k calls = 0.68 s/layer 也不夠）。
2. **只是 xuan fixed-64-block Sol 變體**：**無**官方 Spark-H3 Reblock+Reweight（landmark tree、anchor K/V 摘要、log-mass bias）；所以「10% density → 24.81 dB PSNR」的官方數字不適用。
3. **品質代價**：real layer0 qkv topk0.2 → 0.203 relL2（cos 0.98），topk0.1 → 0.294；p10 1-layer output relL2 0.07–0.16；50 層端到端未量（可能累積放大）。
4. **語意差異（與 phase-10 `spark_ref.py`）**：我哋跟 xuan kernel：threshold 對所有 non-sink blocks（唔遮蔽 diag）、log2 merge；`spark_ref.py` 冇（diag 遮蔽 top-k；natural-log exact m 混 log2 tail）→ 所以 phase-10 報告的數字（0.5→8.9e-2、0.2→0.217、0.1→0.249）與本 SYCL 的（7.2e-2、0.203、0.294）**不完全一致**；已量到「SYCL vs xuan_ref = 3e-4」，即 SYCL 係 xuan 語意的正確實作；xuan_ref vs dense 與 SYCL vs dense 的差別係參考本身選擇不同。
5. **xuan cap**：`topk=max(1,min(topk,NK−1))` → topk_ratio=1.0 仍留 1 個 tail block（非 all-exact）；要 all-exact dense-equivalent 需 `SPARK_FULL=1`（cap_topk=0）→ 量到 2e-3（synthetic）/3e-4（real S=884）。
6. **未做**：p10 的 sink 測試、p10 的 SPARK_FULL 測試、S=149184 的 50 層、end-to-end sampling、T2VA video 品質（PSNR/SSIM）、官方 Reblock/Reweight、triton-xpu 路線。
7. **p12_spark_test 的 `p12_attn_bf16` 要求 S%64==0**（因為其 entry 限制）；S 非 64 倍數用 `p12_spark_f16v`（f16 views + ceil64 padding），已測 S=884。
8. **p10 spark 的 S_kv>65535 blocks 檢查**：`spark_q_chunk`/`spark_run_views` 會 return 2（NK > 65535 = 4.19M tokens）；p10 spark variant 未自動 fallback dense（但 S=149184 NK=2331 ✓）。

---

## 7. 重現指令（B70；`/tmp/xuan-xpu-p12`）

```bash
# 0) 準備（本機 -> B70）
ssh b70 'rm -rf /tmp/xuan-xpu-p12 && mkdir -p /tmp/xuan-xpu-p12/{src,build,site/phase6,site/phase10,logs}'
#    copy xpu/src/{p5_*.cpp,p5_safetensors.hpp,xpu_i8_gemm.cpp,fused_prologue_esimd.cpp,adaln_xpu.cpp,
#                  attn_dense_*.cpp,attn_flash_sycl.cpp,attn_omni_bridge.cpp,attn_p7_bridge.cpp}
#        xpu/phase6/{p6_dit.cpp,p6_layout.py} -> src/ 及 site/phase6/
#        xpu/phase10/{p10_long_dit.cpp,p10_run.py,make_inputs.py,spark_ref.py}、xpu/phase12/* -> src/ 及 site/phase10/
#    （或 scp 整個 xpu/ 樹 + 直接在 B70 上跑 p12_prep.py）
scp xpu/phase12/* b70:/tmp/xuan-xpu-p12/src/  # + xpu/src, phase6, phase10 檔
# 1) build（icpx -fsycl；需要 source /opt/intel/oneapi/setvars.sh）
ssh b70 'cd /tmp/xuan-xpu-p12 && set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u;
 DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include; DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib;
 icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p12_spark_test.cpp -o build/libp12spark.so
 icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl
 icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit_spark.cpp src/attn_spark_xpu.cpp -o build/libp10ditspark.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl
 icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p12_sdp_probe.cpp -o build/libp12sdp_probe.so'
# 2) 正確性（synthetic / semantics / real qkv）
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && P12_BUILD=/tmp/xuan-xpu-p12/build ~/h3-intel/.venv-xpu/bin/python p12_test.py synth 256 8 0'
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && ~/h3-intel/.venv-xpu/bin/python p12_cmp_xuan.py 256 8 0'
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && ~/h3-intel/.venv-xpu/bin/python p12_sem.py'
# real layer0 qkv: p10 dump（libp10dit.so, S=884 input）
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && P10_SITE=/tmp/xuan-xpu-p12/site ~/h3-intel/.venv-xpu/bin/python make_inputs.py inp884 5 512 768 100 1234 /tmp/xuan-xpu-p12/inv_freq.f32'
ssh b70 'cd /tmp/xuan-xpu-p12 && mkdir -p dump0 && P10_BUILD=/tmp/xuan-xpu-p12/build P10_DUMP_QKVROPE=/tmp/xuan-xpu-p12/dump0 P10_DBG_LAYER=0 P10_LAYER_ONLY=0 ~/h3-intel/.venv-xpu/bin/python site/phase10/p12_p10_run.py chunk /tmp/xuan-xpu-p12/site/phase10/inp884 /tmp/xuan-xpu-p12/out_d 1 1024'
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && ~/h3-intel/.venv-xpu/bin/python p12_real_qkv.py /tmp/xuan-xpu-p12/dump0/qkvrope.bf16 884'
# 3) p10 integration（dense / spark；1 layer / steady state）
ssh b70 'cd /tmp/xuan-xpu-p12 && P10_BUILD=$PWD/build P10_LIB=libp10dit.so ~/h3-intel/.venv-xpu/bin/python site/phase10/p12_p10_run.py chunk .../inp884 .../out_d884 1 1024'
ssh b70 'cd /tmp/xuan-xpu-p12 && P10_BUILD=$PWD/build P10_LIB=libp10ditspark.so P10_ATTN=spark SPARK_TOPK=0.2 ~/h3-intel/.venv-xpu/bin/python site/phase10/p12_p10_run.py chunk .../inp884 .../out_s884 1 1024'
#    S=37740: make_inputs.py inp124f 124 1344 768 30 1234 inv_freq.f32；S=149184: ... 124 1344 768 111474
#    steady state: nlayers 1 vs 2 (or 10) 取差值
# 4) sidecar probe
ssh b70 'cd /tmp/xuan-xpu-p12/site/phase10 && ~/h3-intel/.venv-xpu/bin/python sdp_probe.py'
# （script 位置：`site/phase10/` 內需要 p12_test.py/p12_cmp_xuan.py/p12_sem.py/p12_real_qkv.py/xuan_ref.py/spark_ref.py/p12_p10_run.py/make_inputs.py/p6_layout.py 等；見 p12_prep.py）
```
（B70 的 `/tmp/xuan-xpu-p12` 已清理；scripts 在工作樹 `xpu/phase12/`，`samples/p12_spark/` 有 logs/results。）

---

## 8. 產物、授權與附註

- **新增（工作樹，未 commit）**：`xpu/phase12/`（`attn_spark_xpu.cpp`、`attn_spark_xpu_api.h`、`p10_long_dit_spark.cpp`、`p12_spark_test.cpp`、`p12_sdp_probe.cpp`、`p12_prep.py`、`build_p12.sh`、`p12_test.py`、`p12_cmp_xuan.py`、`p12_real_qkv.py`、`p12_sem.py`、`p12_p10_run.py`、`xuan_ref.py`、`dbg_*.py`、`runmon.sh`）、`samples/p12_spark/{results.json,README.md,logs/*}`、`XPU_PORT_PHASE12.md`（本檔）。
- **授權標示**：`xpu/phase12/*.cpp|h|py|sh` 為 **原創 Apache-2.0**（xuan-xpu-port）。語意參考 xuan（Apache-2.0：`src/kernels/attn_spark_wmma.hip` 的 Spark/Sol 語意、`attn_dense_wmma.hip`、`attn_common.hpp`）只作為事實/數學契約（無複製 HIP 代碼或 gfx1201 intrinsics）。omni `lgrf_sdp` sidecar（owner venv，Apache-2.0 預編譯）只透過 `dlopen` 在探針/phase-10 dense 路徑 runtime 呼叫（唔係 spark path；未複製未 re-license）。`xpu/phase10/spark_ref.py` 只讀參考（未改）。官方 Spark-H3（Apache-2.0）語意對照見 `xpu/phase4/spark_public_reference.md`、`XPU_PORT_PHASE4.md` §6.1b/6.1c；Ascend-H3（PolyForm Noncommercial 1.0.0）只參考唔抄。
- **B70 清理**：`/tmp/xuan-xpu-p12`（src/build/outputs/inputs）+ 我們的 processes 全部結束；`/tmp/test_atomic*`、`/tmp/test_hist*`、`/tmp/p10_sp_try.cpp` 等已清；owner 容器（open-webui、artex×4、juice-shop）健康，未動；B70 保持開機；無 poweroff/reboot 由我執行（16:40 的 reboot 是 coordinator 的 SSH+WOL）。
