# XPU 第二十五階段：xpu-sparse-attn 大 shape 效能 benchmark（S 至 37,740，安全 gate）（item 95）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE24.md`（F16 fail-closed、sparse-attn 小 shape scalar/XMX PASS、reset=23、GPU idle）。

**本階段結果一句話**：Phase 24 snapshot 在 B70 上重驗小 shape sanity 全 PASS
（relL2 2.2403e-3 / 2.2675e-3 與 Phase 24 相同），然後依安全 gate **逐步放大**
S=1,024 → S=4,838 → **S=37,740（H=32, D=128, topk 0.10/0.20）全部成功、finite、
無 segfault、無 xe Engine reset（23→23）、無 Oops、0 zombie**；但裸 Phase 24 的
prep kernel 有 **594× 冗餘**（每個 K-block mean 被每個 q-block tile 重算），
S=37,740 時 prep 3.66 s、fused 1.24 s、**total 4.90 s/layer**。本階段另寫了
**優化版 prep**（每個 block mean 只算一次，patch 已存），S=37,740 的 prep 降到
**69.8 ms（52×）**、**total 1.296 s/layer**；fused 不變 1.226 s。相對文件上的
dense 0.50 s/layer（Phase 12 量測 0.327 s/layer）仍慢 ~2.6×，fused 本身 ~1.9 TOPS
effective；離 ≤250 ms/layer 目標尚遠。另發現原 prep 的 **q_mean 正規化只在
lane 0 做**的潛在 bug（記錄於 §3.3），優化版算的是正確的 block-mean dot。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源/快照** | `xpu/phase24/snapshot/` → B70 `/tmp/xuan-xpu-p25/snapshot`（80 files, 4.5 MB, md5 與 repo 相同）；不動 bot-2；不 commit。本階段工作副本 `xpu/phase25/work/`；`xpu/phase25/snapshot/` = phase 24 snapshot + phase 25 patch（與 work 檔 byte-exact）；patch `xpu/phase25/patches/p25_sparse_prep_opt.patch`。B70 `/tmp/xuan-xpu-p25` 結束**已清掉**（`/tmp/xuan-xpu-p23` 保留，`p21/p22` 也在）。 |
| **工具鏈** | B70：oneAPI 2026.2.1 `icpx -fsycl -O3 -std=c++20`（與 Phase 24 相同；無 oneDNN 需求）。`test_sparse_host` 38/38 PASS。 |
| **Step 1 sanity（Phase 24 重驗）** | 用 Phase 24 原 `smoke_sparse_attn` driver 與 Phase 25 bench driver 各跑小 shape：S=128/H=1/D=128、S=256/H=2/D=128（scalar/XMX）**全 PASS**，relL2 **2.2403e-3 / 2.2675e-3**（與 Phase 24 相同）、finite、reset 23→23。無 regression。 |
| **大 shape 效能（裸 Phase 24 prep）** | S=1,024/H=32/D=128/topk0.10：prep 5.93 + fused 2.24 = **8.17 ms**；S=4,838：prep 58.8 + fused 8.9 = **67.7 ms**；**S=37,740：prep 3,662 + fused 1,238 = 4,900 ms/layer**；scalar fused @37,740 6,133 ms（XMX 5.0× 快）。全 finite、無 crash、reset 23→23。 |
| **prep 優化（新 patch）** | 找 root cause：Phase 24 prep 對每個 (qb_tile,kb) 重算 K-block mean → 594× 冗餘（91.9 G element loads vs 0.155 G distinct）。`prep_means_kernel`（每 block mean 一次）+ `prep_proxy_kernel`（proxy rows）兩個 launch。S=37,740 prep **3,662 → 69.8 ms（52×）**，**total 4,900 → 1,296 ms/layer**；S=4,838 prep 58.8→1.35 ms；S=1,024 5.9→0.265 ms。fused 不變。 |
| **topk ratio（opt build）** | S=37,740：topk0.10→topk_eff=59, total **1,296 ms**；topk0.20→topk_eff=64（topk_cap=64 截斷）, total **1,472 ms**（fused 1,402）。S=4,838：0.10→eff 7, 10.2 ms；0.20→eff 15, 20.2 ms；S=1,024：0.10/0.20 都 eff 4（topk_min=4）, 2.84/2.83 ms。 |
| **品質（dense-ref relL2，同 Sub-window）** | 合成資料（非真 weights）不是高相關的 Q/K/V，topk<1 時 sparse 與 dense 差很大：S=1024 rows=16 → **0.853**（opt 8.5308e-1 vs orig 8.5289e-1，t0.10）；S=4838 rows=4 → **0.944**（opt 9.4433e-1 vs orig 9.4375e-1）；t0.20 S=4838 → 0.885 vs orig 0.883。差異主要來自稀疏本身（隨機資料無 block 相關性），**非**理想 parity 數字（見 §4.4）。topk=1.0 小 shape relL2 2.24e-3 才是 parity 級。 |
| **VRAM** | 分配前 CPU 預估：S=37,740 H=32 → Q/K/V/out 各 294.8 MiB、workspace 42.1 MiB，**total 1.193 GiB = 3.9% of 30.30 GiB**（< 24 GiB 目標很遠）；xpu-smi 觀察 Memory Used max 415 MiB。 |
| **發現的潛在 bug** | 原 `sparse_prep_kernel`：`q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>())` 回傳是 token **SUM** 給每個 lane，但 `q_mean[d] /= tlen` 只在 `lane==0` 做 → k loop 讀的 q_mean 在 lanes 1..31 是未縮放 sum（124/128 dims）= 舊 proxy ≈ 64× 預期 block-mean dot（4 個 lane0 dims 有縮放）。排名大致相同（S=37,740 t0.10 output rms 1.0371e-3 vs 1.0375e-3），但不是預期的公式；優化版算正確 dot。**列入 Phase 26 修正/確認**。 |
| **事故/停止** | **無** xe Engine reset（每次 run pre/post 比對，23→23）、**無 Oops**、**無 segfault**、0 zombie、owner healthy 3、GPU idle。dmesg 最後一筆仍是 Phase 24 的 smoke_vpo segfault（20:56 本地，早於本階段 21:15 開始）。無 STOP 觸發。 |
| **B70 狀態** | 開機（uptime 1 day 4:51、無 reboot）、GPU idle 0%、GPU Mem 228 MiB、0 zombie、owner healthy 3、SSH 正常、**reset 23（無新增）**、無新 Oops。 |
| **交付** | `XPU_PORT_PHASE25.md`（本檔）、`xpu/phase25/{snapshot,work,patches/p25_sparse_prep_opt.patch}`、`samples/p25_sparse_bench/{README.md,scripts/,logs/}`。**無 commit**。 |

---

## 1. 來源、快照與安全前置

1. **快照**：`xpu/phase24/snapshot/` → tar 上傳 → B70 `/tmp/xuan-xpu-p25/snapshot`（80 files，
   4.5 MB；src md5 `2c1341f6…` 與 repo 相同）。工作副本 `xpu/phase25/work/xpu-sparse-attn/`
   （= snapshot + optimized prep，md5 `cd9064b2…`）、`xpu/phase25/snapshot/`（完整）。
   patch `xpu/phase25/patches/p25_sparse_prep_opt.patch`（`git apply --check` OK）。
2. **B70 安全前置（13:15Z）**：uptime 1 day 4:35（無 reboot）、GPU Util 0%、
   GPU Mem 415 MiB、Power 60 W、Core Temp 44°C、zombie 0、owner healthy 3、
   reset_count **23**、oops 6（全為歷史）、ss 正常；`xpu-smi discovery` 顯示 B70
   Device State normal。
3. **規則**：一個 GPU job 一個 process（bench driver 也一次一個 shape）、單一
   in-order queue、device USM + `malloc_host` pinned staging；每個 run 由
   `run_gated_p25.sh` 包住（pre/post xpu-smi、dmesg Engine-reset 計數、zombie、
   healthy-container 快照；reset 增加 → rc 99 STOP；zombie 增加 → rc 98；不重試）。
   一次只跑一個 GPU 工作。**先用 CPU 預估 VRAM/workspace 再分配**（driver 裡
   `budget` 行；>80% global mem 就 REFUSE）。任何 crash/segfault/engine reset/Oops
   立即停手。**沒有**真 weights / gold / owner gold。
4. **本階段不送 F16 kernel**（同 Phase 24 fail-closed 規則）。

---

## 2. 準備 × Step 1 sanity

### 2.1 建置（B70）

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p25
icpx -fsycl -O3 -std=c++20 -I snapshot/xpu-sparse-attn/include \
     snapshot/xpu-sparse-attn/tests/test_sparse_attn.cpp \
     snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp -o bins/test_sparse_host
# -> passed=38 failed=0
icpx -fsycl -O3 -std=c++20 -I snapshot/xpu-sparse-attn/include \
     smoke_sparse_attn_p24.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/smoke_sparse_xmx          # phase 24 driver, XMX
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I snapshot/xpu-sparse-attn/include \
     smoke_sparse_attn_p24.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/smoke_sparse_scalar       # phase 24 driver, scalar
# phase 25 driver:
icpx -fsycl -O3 -std=c++20 -I snapshot/xpu-sparse-attn/include \
     bench_sparse_p25.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_xmx
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I snapshot/xpu-sparse-attn/include \
     bench_sparse_p25.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_scalar
```

（每個 `icpx` 約 4–5 s compile；無 oneDNN/XMX flags 需求——與 Phase 24 相同，
不用 oneDNN；`-DXPU_SPARSE_FORCE_SCALAR` 仍是 Phase 24 test hook。）

### 2.2 Step 1 sanity（Phase 24 小 shape 重驗；全部經 gate）

| driver | mode | shape（S,H,D,topk） | relL2 | maxabs | finite | 時間 | 結果 | reset |
|---|---|---|---|---|---|---|---|---|
| p24 smoke | xmx | 128,1,128,1.0 | **2.2403e-3** | 4.8828e-4 | yes | 243.6 ms（首 run 含 JIT） | PASS | 23→23 |
| p24 smoke | scalar | 128,1,128,1.0 | **2.2403e-3** | 4.8828e-4 | yes | 250.1 ms | PASS | 23→23 |
| p24 smoke | xmx | 256,2,128,1.0 | **2.2675e-3** | 4.8828e-4 | yes | 4.82 ms | PASS | 23→23 |
| p24 smoke | scalar | 256,2,128,1.0 | **2.2675e-3** | 4.8828e-4 | yes | 6.67 ms | PASS | 23→23 |
| p25 bench | xmx | 128,1,128,1.0 | n/a（rms 5.4455e-2 同 p24） | — | yes | prep 0.438 + fused 0.186 = 0.62 ms | 同值 | 23→23 |
| p25 bench | scalar | 128,1,128,1.0 | 同上 rms | — | yes | prep 0.442 + fused 1.489 = 1.93 ms | 同值 | 23→23 |
| p25 bench | xmx | 256,2,128,1.0 | n/a（rms 3.8833e-2 同 p24） | — | yes | prep 1.144 + fused 0.285 = 1.43 ms | 同值 | 23→23 |
| p25 bench | scalar | 256,2,128,1.0 | 同上 rms | — | yes | prep 1.141 + fused 2.888 = 4.03 ms | 同值 | 23→23 |

relL2/maxabs 與 Phase 24 逐位相同 → 版本無 regression；Phase 25 build 的
p24 driver 行為一致。**沒有**跑 F16 / vpo（本階段不在範圍）。

---

## 3. prep 冗餘分析 × 優化

### 3.1 根因（Phase 24 kernel）

`sparse_prep_kernel` 的 grid 是 `n_kb_tiles*n_qb_tiles*H` groups（每個 group 是
8×8 的 (qb,kb) tile）；每個 group 的 8 個 sub-groups 各自對每個 qb 做 q_mean
（8× 冗餘），然後對每個 kb 把 K-block 的 64×128 元素重算一次 mean——每個
(qb,kb) 都重算，**K-block mean 在全部 (qb_tile, qb) 上被重算 594×**
（S=37,740/H=32：91.87 G element loads vs 0.1547 G distinct）。數值上
q_mean 是 token sum 再在 lane0 除 tlen（見 §3.3）。

### 3.2 優化（`p25_sparse_prep_opt.patch`）

- `sparse_prep_means_kernel`：同一個 grid（`n_kb_tiles*n_qb_tiles*H` groups ×
  256 threads），但每個 group 只算自己 tile 內的 8 個 Q-block mean 和 8 個
  K-block mean（sg 0..3 → Q blocks、sg 4..7 → K blocks；每 lane 負責 d =
  lane, lane+32, lane+64, lane+96），寫入 `q_blk_mean` / `k_blk_mean`。
  每個 block mean 只算**一次**（總量 = H*(NQ+NK)*64*128 ≈ 0.31 G ops，
  memory-bound 讀 Q+K 約 590 MiB）。
- `sparse_prep_proxy_kernel`：grid = H*NQ groups（每 group 一行 proxy）：
  `proxy[h,qb,kb] = ordered_fp16_encode(Σ_d q_blk_mean[h,qb,d]*k_blk_mean[h,kb,d])`，
  thread tid 處理 `kb = tid, tid+256, …`；D=128 串行加總。
- `launch_sparse_prep_xpu` 改為依序 enqueue 這兩個 kernel（同一個 in-order
  queue → 後者看得到前者結果；`v_scale` fill 不變），回傳 proxy kernel的
  event（caller `q.wait()` 照舊）。
- 合成的 proxy 值與舊版**不同**：舊版是「SUM×k_mean」級（~64×），新版是
  真正的 block-mean dot。small-shape 比對（§4.4）：選塊數總和完全一樣
  （S=37,744 t0.10 的 18,880 rows × 59 blocks；S=4,838 t0.10 2,432×7、
  t0.20 2,432×15），output rms 幾乎相同（1.0371e-3 vs 1.0375e-3），
  dense-ref relL2 差 ~0.001（8.5289e-1 vs 8.5308e-1）。

### 3.3 原 prep 的潛在 bug（記錄）

```
q_mean[d] = reduce_over_group(sg, q_mean[d], plus<float>());  // 回傳 SUM 給每個 lane
if (lane == 0) { q_mean[d] /= tlen; q_blk_mean[...] = q_mean[d]; }
...
acc += q_mean[d] * k_mean;   // d = lane, lane+32, ...：lanes 1..31 用的是未縮放 sum
```
SYCL `reduce_over_group` 的回傳值是整個 group 的 reduction（每個 work-item
都得到同一結果），但 `/tlen` 只在 lane 0 做 → **124/128 dims 的 q_mean 是
64× 的 token sum**，舊 proxy ≈ 64× dot，4 個 lane-0 dims 才縮放。排名大致
相同（output rms 幾乎一樣），但這不是預期的 block-mean dot；優化版修正。
**Phase 26 要做**：確認 xuan 參考（`proxy` 的量化語意本來 Phase 24 就 flag）
並決定 top-k 選塊是否要用正確 dot；要測 topk=1.0 / 多 layer / 真 weights 的
selection 差異。

---

## 4. GPU 大 shape 效能矩陣（全部經 `run_gated_p25.sh`；一個 process 一個 shape）

### 4.1 S=1,024 / H=32 / D=128（NQ=NK=16）

| build | mode | topk | topk_eff | prep ms | fused ms | total ms | finite | relL2 vs dense ref | reset |
|---|---|---|---|---|---|---|---|---|---|
| phase 24 | xmx | 0.10 | 4 | 5.93 | 2.24 | **8.17** | yes | 8.5289e-1（rows=32, n=131072） | 23→23 |
| phase 24 | scalar | 0.10 | 4 | 4.52 | 10.82 | 15.34 | yes | 8.5307e-1（rows=16） | 23→23 |
| phase 24 | xmx | 0.20 | 4 | 6.19 | 2.26 | 8.44 | yes | — | 23→23 |
| **opt** | xmx | 0.10 | 4 | **0.265** | 2.57 | **2.84** | yes | 8.5308e-1（rows=16） | 23→23 |
| opt | xmx | 0.20 | 4 | 0.264 | 2.57 | 2.83 | yes | — | 23→23 |

- S=1,024 時 NK=16，`topk_eff = int(ratio*NK)` 被 `topk_min=4` 夾住 → 0.10/0.20 都是 4
  （xmx/scalar 都是）。
- 第一個 fused launch 的 JIT 數：xmx warmup 4.2–11.8 ms，scalar 31 ms；之後
  min/med 在上面表格的 iter 內。
- xmx-vs-scalar：relL2 只差 1e-4（8.5308e-1 vs 8.5307e-1）→ 屬選塊/量化小差，
  fused 速度差 ~4.8×（2.24 vs 10.82 ms）。

### 4.2 S=4,838 / H=32 / D=128（NQ=NK=76）

| build | mode | topk | topk_eff | prep ms | fused ms | total ms | finite | relL2 vs dense ref | reset |
|---|---|---|---|---|---|---|---|---|---|
| phase 24 | xmx | 0.10 | 7 | 58.84 | 8.86 | **67.72** | yes | 9.4375e-1（rows=8, n=32768） | 23→23 |
| phase 24 | scalar | 0.10 | 7 | 58.91 | 86.32 | 145.17 | yes | 9.4422e-1（rows=4） | 23→23 |
| phase 24 | xmx | 0.20 | 15 | 58.68 | 18.81 | 77.42 | yes | 8.8307e-1（rows=4） | 23→23 |
| **opt** | xmx | 0.10 | 7 | **1.35** | 8.70 | **10.23** | yes | 9.4433e-1（rows=4） | 23→23 |
| **opt** | xmx | 0.20 | 15 | 1.36 | 18.87 | **20.23** | yes | 8.8475e-1（rows=4） | 23→23 |

- 0.10→7 blocks；0.20→15 blocks（NK=76：int(0.2*76)=15 < topk_cap 64）。
- phase 24 prep 58.8 ms → opt 1.35 ms（44×）。fused 8.7 ms（xmx）vs 86.3 ms（scalar）→ 9.7×。

### 4.3 S=37,740（1344×768 124f 對應 tokens）/ H=32 / D=128（NQ=NK=590）

| build | mode | topk | topk_eff | prep ms | fused ms | total ms | finite | rms | reset |
|---|---|---|---|---|---|---|---|---|---|
| phase 24 | xmx | 0.10 | 59 | 3,662.4 | 1,237.9 | **4,900.3** | yes | 1.0371e-3 | 23→23 |
| phase 24 | xmx | 0.20 | 64 | 3,662.0 | 1,362.0 | 5,024.0 | yes | 1.0782e-3 | 23→23 |
| **opt** | xmx | 0.10 | 59 | **69.78** | **1,226.03** | **1,295.81** | yes | 1.0375e-3 | 23→23 |
| **opt** | xmx | 0.20 | 64 | 69.79 | 1,401.95 | **1,471.74** | yes | 1.0791e-3 | 23→23 |
| opt | scalar | 0.10 | 59 | 69.79 | 6,133.27 | 6,203.06 | yes | 1.0375e-3 | 23→23 |
| phase 24 | prep only | 0.10 | — | 3,658.7 | — | 3,658.7 | n/a（output 全 0） | — | 23→23 |

- **VRAM 預算（driver 分配前印出）**：`NQ=590 NK=590 topk_eff=59 qkv_each=0.288 GiB
  (x4=QKV+out) ws=0.0411 GiB total=1.193 GiB (3.9% of 30.30 GiB)`；遠低於 24 GiB。
  xpu-smi 觀察 Memory Used max 415 MiB（run 中，samples 每 100 ms 級）。
- **work-item**：fused gws = min(384, H*NQ)=384 WGs × 256 = **98,304**（上限，剛好）；
  prep 是 44.9 M work-items（Phase 24 已是 44.9 M，是 memory-bound scan；98,304
  上限是寫給 fused 的）。optimized prep 同 grid 44.9 M（means）＋ H*NQ=18,880 WGs
  （proxy）→ 可再優化但已 69.8 ms。
- **exact_cnt**：18,880 rows × 59 blocks（t0.10）→ 全部 row 的 min=max=topk_eff、
  nonzero=18,880（無 row 少選）。t0.20：全部 64（topk_cap 截斷；int(0.2*590)=118
  → min(64,118)=64）。
- **finite / NaN / Inf**：2 個大 shape 全部 output（S*H*D=154,583,040 elements）
  finite；`zero=` 0（t0.10 opt）或 1–2（orig/0.20，正常 bf16 0）。
- **JIT/first launch**：xmx warmup 1,309 ms（opt, 含第一個 fused JIT）→ 之後 iter
  med 1,296 ms；scalar warmup 6,199 ms。
- fused 的 ~1.9 TOPS effective（2.34 TFLOPs/1.23 s）：fused 是 memory bound
  + 少 WG（384）游走 18,880 slots（每 WG 49 slots）；距 dense 120 TOPS 仍遠。

### 4.4 dense-ref 品質（合成資料）說明

- driver 的 `REF_ROWS=N` 對「前 N 個 query rows × H heads × S_kv」做 host dense
  attention（f32 累積、bf16 RNE）；rows 很小（4–32）是因為host dense 太慢（S=4,838
  rows=4 要 ~730 ms；S=37,740 rows=1 會上分鐘）。
- 結果（t0.10）：S=1024 → 0.853、S=4838 → 0.944；t0.20 S=4838 → 0.885。
  **這是隨機合成資料的正常現象**：隨機 Q/K 無 block 相關性，只用 4/16 或 7/76
  個 exact block 的 sparse attention 與 dense 差很多（Phase 10/12 的
  `spark_ref.py` 也量到隨機 q/k S=1024 top0.2 relL2 ~0.655）。**不是 parity
  數字**；真 weights 的 parity 要 Phase 26（真 weights/gold）。
- topk=1.0 的 parity（小 shape） relL2 2.2403e-3 是 encoder-level，與 Phase 24
  相同。xmx vs scalar 同 shape 同選塊時輸出幾乎相同（S=128/256 relL2 相同值）。

### 4.5 對照 dense / 舊 Spark / 目標

| 指標 | 數字 | 來源 |
|---|---|---|
| Phase 24 裸 sparse total @37,740 t0.10 | **4.90 s/layer**（prep 3.66 + fused 1.24） | 本階段實測 |
| Phase 25 優化 sparse total @37,740 t0.10 | **1.296 s/layer**（prep 69.8 ms + fused 1.226 s） | 本階段實測 |
| Phase 25 優化 sparse total @37,740 t0.20 | 1.472 s/layer | 本階段實測 |
| dense attention sidecar @37,740 | **0.50 s/layer**（task）/ **0.327 s/layer**（Phase 12 量測） | Phase 10/12 文件 |
| 舊 Spark（Phase 12 原型）@37,740 | **8.70 s/layer** | Phase 12 文件 |
| 目標 | **≤250 ms/layer**（≤dense 0.50 s） | 任務 |
| 本階段達標 | 總 1.296 s = dense 0.50 s 的 ~2.6×（0.327 s 的 ~4.0×）；比舊 Spark 快 ~6.7× | — |

→ **仍未達 ≤250 ms/layer 目標**。主要 cost 從 prep（3.66 s）轉移到 fused
（1.226 s）。fused 的 ~1.9 TOPS effective 遠低於 XMX dense 的 ~120 TOPS：
可能是 global K/V 載入放大（~4×）、SLM 64 KiB occupancy 低（1 WG/XVE）、
384 WG 少、每 block 的 barrier/softmax 序列化、或向量化不足。下一步（Phase 26）
先做 XMX-vs-scalar relL2 + profiler/簡化實驗定位 fused 的 bottleneck 再談
SLM/occupancy/tile 重排。

### 4.6 本階段 GPU run 清單（全部 gated，log 在 `samples/p25_sparse_bench/logs/`）

- `p25_sanity_xmx_128_1_128`、`p25_sanity_smoke_sparse_{scalar_128_1_128, xmx_256_2_128, scalar_256_2_128}`
- `p25_sanity2_bench_sparse_{xmx_128_1_128, scalar_128_1_128, xmx_256_2_128, scalar_256_2_128}`
- `p25_xmx_1024_32_128_t010`、`p25_scalar_1024_32_128_t010`、`p25_orig_xmx_1024_t020`、
  `p25_xmx_4838_32_128_t010`、`p25_scalar_4838_32_128_t010`、`p25_orig_xmx_4838_t020`、
  `p25_xmx_37740_32_128_t010`、`p25_xmx_37740_32_128_t020`、`p25_prep_only_37740`
- `p25_opt_xmx_128`、`p25_opt_xmx_256_2_128`、`p25_opt_xmx_1024_32_128_t010`、
  `p25_opt_xmx_1024_t020`、`p25_opt_xmx_4838_32_128_t010`、`p25_opt_xmx_4838_t020`、
  `p25_opt_xmx_37740_32_128_t010`、`p25_opt_xmx_37740_32_128_t020`、
  `p25_opt_scalar_37740_32_128_t010`
- `pdump_{orig,opt}*`（proxy/means hash 比對，小 shape x4）
- 全部 `_pre` / `_output` / `_post` 都在；每次 post 都 `dmesg Engine reset count:
  before=23 after=23`、`reset_count=23`、`zombie=0`、`healthy=3`。

---

## 5. 事故 / 停止條件

- **全程無事故**：每次都 reset_count 23→23、oops 6→6、zombie 0→0、healthy 3、
  GPU idle（0%）。**沒有** xe Engine reset、**沒有** Oops、**沒有** segfault、
  沒有啟動 timeout（timeout 300–420 s；最大 run S=37,740 約 5 s 級）。
- 唯一注意：`dmesg` 最後一筆是 Phase 24 的 `smoke_vpo` host segfault
  （20:56 本地，時間早於本階段 21:15 開始）；本階段沒有新 dmesg 行。
- driver 自己的小 bug 修正（非模組）：
  - `bench_sparse_p25` 的 exact_cnt 讀出 offset 用 layout 算（q_blk_mean、k_blk_mean、
    proxy、v_scale、exact_idx、exact_cnt）——與 `sparse_workspace_bytes` 一致，
    已驗證 18,880 × 59。
  - `REF_ROWS` windowed dense ref：row 的 layout 是 [r, H, D] 而非 [r, D]；driver 用
    `(r_row*H+h)*D+d` 對齊 — 已在 S=1024/4838 明驗 relL2 合理（非 0）。
  - 第一版 opt prep 的注释說「same math」— 實際上是修正了 §3.3 的 bug（見 §3.2/3.3）。

---

## 6. 剩餘風險 / Phase 26 下一步

1. **fused 仍是 1.226 s/layer @37,740，距 ≤250 ms/layer 目標 ~5×**。要先量
   XMX-vs-scalar relL2 在同 in-plane 輸出（scalar fused 6.13 s）做 parity；
   再用 profiler（或把 inner loop 的 K/V global 載入、SLM 用法、barrier 次數、
   slot 分配 384 WG 的負載平衡）定位。可能方向：
   - SLM occupancy：64 KiB = 1 WG/XVE；可拆 O 成兩個 d-half（48 KiB）→ 2 WG/XVE。
   - K/V global 載入放大 ~4×：把 sub-group tile 指派改為每個 K/V row-range 只由一個 SG
     讀（或把 K/V 放 SLM 但需縮 O）。
   - 384 WG 游走 18,880 slots：`H*NQ = 18,880` 偏多，可能需要更大的 q-block 或
     多 slot 的 WG 內迴圈工作拆分。
2. **top-k selection 的 proxy 語意**：Phase 25 修正 q_mean normalize bug；要
   決定 kept「xuan 語意」還是「正確 block-mean dot」，並測 topk=1.0/多層/真 weights 的
   選塊對照。`ordered_fp16` proxy 的量化語意也仍未完全確認（Phase 24 flag）。
3. **真 weights / gold parity（Phase 26）**：本階段全部為合成資料。下一步要做真
   1344×768 124f 的 layer-0 / 多層 relL2 vs dense sidecar，並整合 sparse-attn
   到 p10/p6（dispatch 條件：NK≤65535 且 topk_ratio>0，否則 dense fallback 不變）。
4. **formal same-value race**（Phase 24 已 flag：tail_vec_final 發布後 row owners
   讀 smem_o[d]，row 0 同值寫回）— Phase 26 cleanup。
5. **SLM 64 KiB = 2 WGs/XVE occupancy 不足**的 fallback 計畫（拆 O 兩個 d-half）— 若
   fused 效能要再提升。
6. **xpu-xmx-kernels / xpu-conditioning** 仍 host stub（Phase 24 確認），跳過。

---

## 7. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE25.md` | 本報告 |
| `xpu/phase25/snapshot/` | phase 24 snapshot + phase 25 prep patch（xpu-sparse-attn/src/attn_sparse_xpu.cpp 已改、NOTES-IMPL.md 加 phase 25 註記） |
| `xpu/phase25/work/xpu-sparse-attn/` | 本階段工作副本（與 snapshot byte-exact：src md5 cd9064b2…） |
| `xpu/phase25/patches/p25_sparse_prep_opt.patch` | prep 優化（`prep_means_kernel` + `prep_proxy_kernel` + `launch_sparse_prep_xpu` 改兩個 launch）；`git apply --check` OK |
| `samples/p25_sparse_bench/README.md` | 這批 logs/scripts 說明與重現方式 |
| `samples/p25_sparse_bench/scripts/bench_sparse_p25.cpp` | 大 shape bench driver（xmx/scalar/prep、budget、iter timing、finite、bounded dense ref、exact_cnt） |
| `samples/p25_sparse_bench/scripts/smoke_sparse_attn_p24.cpp` | Phase 24 小 shape driver（Step 1 sanity 用） |
| `samples/p25_sparse_bench/scripts/proxy_dump.cpp` | prep workspace proxy/means hash dump（orig vs opt） |
| `samples/p25_sparse_bench/scripts/run_gated_p25.sh` | 單一 GPU job 的 pre/post 安全快照 + STOP 條件 |
| `samples/p25_sparse_bench/logs/` | 全部 gated run 的 pre/output/post、`b70_safety_final.txt` |
| B70 `/tmp/xuan-xpu-p25` | **已清掉**（結束 `rm -rf`）；`/tmp/xuan-xpu-p23` 保留 |

**沒有 commit。**

---

## 8. 收尾

- B70 `/tmp/xuan-xpu-p25` 已 `rm -rf`；`/tmp/xuan-xpu-p23`（與 p21/p22）保留。
- B70 保持開機（無 reboot）、GPU idle（0%）、GPU Mem 228 MiB、owner 容器
  healthy 3、0 zombie、SSH 正常、Engine reset **23**（本階段無新增）、無新
  xe Oops（oops 計數 6 全為歷史）、無新 segfault（上一個是 Phase 24 的 smoke_vpo）。
- 未改 owner venv / `~/h3-intel` / 系統套件；xpu 模組只在 `xpu/phase25/`、
  `samples/p25_sparse_bench/`、`XPU_PORT_PHASE25.md` 新增；無 commit。
