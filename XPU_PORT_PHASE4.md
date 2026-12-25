# XPU 第四階段：修正 dense attention 效能（XMX joint_matrix flash kernel）／往多層與影音 pipeline 邁進

日期：2026-12-21 · 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`（第一階段）、`XPU_PORT_PHASE2.md`（第二階段）、`XPU_PORT_PHASE3.md`（第三階段）、`docs/PORTING_XPU.md`。
本文件所有數字皆在同一天、同一張 B70（Arc Pro B70 32GB）量測，且**標明 fusion/精度差異**。

---

## 0. 摘要（TL;DR）

本階段把 Phase 3 的 attention 瓶頸（S=1024 佔 block 54.6 ms 中的 50.6 ms）換成**自寫的 XMX
joint_matrix flash-attention kernel**（原創 SYCL，Apache-2.0），並接回完整單一 H3 block：

| 項目 | 狀態 | 正確性（B70 實測） | 效能（B70 實測） |
|---|---|---|---|
| **Fast dense attention v1（16x16x16 XMX joint_matrix，交付版）** `xpu/src/attn_dense_fast.cpp` | 已實作並接回 block | random：S=64 relL2 **2.31e-3**（vs CPU fp32）、vs torch SDPA fp32 **2.30e-3**；S=1024 relL2 **2.33e-3** / vs torch **2.34e-3**；真實 block-0 qkv：S=64 **1.03e-3**（與 naive 1.02e-3 同級） | **S=64: 0.54 ms；S=1024: 52.5 ms（0.57 TOPS）**。和 Phase 3 naive（50.5 ms）**同級**，**沒有**達到 torch SDPA 同級（S=1024 0.36 ms）或 block <10 ms 的目標 — 瓶頸在「單一 WG 佔滿 SLM → 每個 XVE 只有 1 WG / 2 個 subgroup 在飛 → XMX mad latency(~170 cyc) 無法被隱藏」 |
| **Fast dense attention v2（32x64x32 XMX，實驗版）** `xpu/src/attn_dense_fast32.cpp` | 已實作；**單一 KV tile（S≤64）正確，multi-tile（S≥128）會 NaN → 未接進 block 路徑** | S=64 relL2 2.31e-3（vs fp32）/ 2.30e-3（vs torch）| S=64 **0.89 ms**、S=1024 **148.7 ms（0.20 TOPS）**，比 v1 慢：大 tile 的 mad 依賴鏈更長、SLM 更大（88 KB）→ 更 latency-bound |
| **完整單一 H3 block（`P3_ATTN=fast`，v1）** | 已接回 block-check/block-bench（`p3_bench.cpp` 新 env 開關） | S=64 **relL2 3.491e-2**、S=1024 **relL2 3.535e-2** vs fp32 參考（與 Phase 3 naive 3.457e-2 / 3.486e-2 同級，量化噪聲量級） | S=64 **1.38 ms**（attention 0.28 ms）；S=1024 **60.3 ms**（attention 57.4 ms，比 naive 的 50.6 ms 還慢 ~13%）|
| **torch SDPA（XPU bf16）參考** | 對照（owner venv，唯讀） | — | S=64 **0.021 ms**、S=1024 **0.617 ms**、S=4096 **4.41 ms** |
| **omni lgrf_sdp sidecar 參考** | 以 `ctypes` 直接呼叫（唯讀；B70 上 omni 的 Python API 之前因符號問題不能呼叫，但 sidecar `.so` 的 `sdp_bf16io` 可用） | S=64 3.51e-3、S=1024 9.95e-3、S=4096 1.91e-2 vs torch fp32 | S=64 **0.0199 ms**、S=1024 **0.307 ms**、S=4096 **3.70 ms**（與 torch SDPA 同級或更好） |
| **Spark（xuan `attn_spark_wmma.hip`）** | 只做**調研/設計**（未實作）；語意、資料流與 XPU 等價設計寫在 §5 | — | — |

**一句話**：我做出並驗證了原創的 XMX joint_matrix flash-attention kernel（v1 16x16x16），它是**數值正確**的、
也接回 block（parity 不變），但**效能瓶頸仍未解決**：v1 和 Phase 3 naive 一樣慢（S=1024 ~52 ms），
遠不是 torch SDPA（0.36–0.6 ms）等級，因此 block 仍是 ~60 ms 而非 <10 ms。
真正的瓶頸不是 FLOPs，而是 B70 的 **joint_matrix bf16 形狀只有 16x16x16 與 32x64x32**（我探測到的）、
mad 的 latency 很高（單一依賴鏈 ~104–190 ns/mad），而 attention kernel 的 SLM 用量把 occupancy 壓到每 XVE 1 WG。
若要真正達到 torch SDPA 同級，下一步應往 (a) 大幅縮小 SLM／增加 concurrent WGs、(b) 增加 mad ILP、
(c) 用 32x64x32 但解決 multi-tile NaN 與 SLM/寄存器壓力、(d) 或沿用已驗證可用的 omni lgrf_sdp sidecar
（但要解決 ABI/授權與 [N,L,H,D] layout transpose 的問題）或 torch SDPA 過渡。詳見 §4–§6。

---

## 1. 環境與驗證

| 項目 | 值 |
|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics 32GB（BMG G31） |
| oneAPI | DPC++ 2026.2.1；dnnl 2026.1.1（`/opt/intel/oneapi/dnnl/2026.1`，`libdnnl.so.3`；**dnnl 版本是 3.13.x，含 dnnl.hpp/types 的 matmul 等 primitive；沒有 SDPA/attention primitive** — 見 §2.1） |
| 編譯 | `icpx -fsycl -O3 -std=c++20 -I src src/p4_bench.cpp -o build/p4_bench`（p4 只需 libsycl；p3 同 Phase 3）|
| 對照 | `/home/imbelliz/h3-intel/.venv-xpu`（torch 2.15.0+xpu；只讀，未修改）|
| 模型 | `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| 工作目錄 | B70 `/tmp/xuan-xpu-p4`（p4 程式與 build）、`/tmp/xuan-xpu-p3`（p3 程式 + `real/`（S=64）+ `real1024/`（S=1024），由 `xpu/phase3/make_p3_real.py` 重建）|
| 建置腳本 | `xpu/phase4/build_p4.sh` |

> **裝置狀態**：B70 開機、GPU idle（xpu-smi util 0%、mem 568 MiB）、owner 容器（open-webui、artex、juice-shop）
> 未停過。本次有一次 **Xe engine reset（ccs，guc_id=6）**：跑 32x64x32 bf16 peak probe
> （`jm_peak_bf16_32`，1024 執行緒 WG、巨大 JSON）時 driver 回 EPERM fault response 並重置 ccs engine；
> 該 probe 行程變 zombie，**GPU 事後仍可使用**（後續 kernel 都正常），未重開機。dmesg 另有一次
> `build_p3` 的 **CPU segfault**（21:18，`attn-check` 第一次跑）與另一次 `bcs` engine reset 記錄（20:43，
> 非本次基準）。之後重跑 `block-check`/`attn-check` 都正常。
> 本次新跑的 kernel 都遵守 **單一 launch ≤ 98304 work-items**（v1：64 threads × 56 × ceil(S/32) → 以 wave ≤ 1536 groups 拆成多次 launch；v2 同理 ≤1536 groups）。

### 重現指令（B70）

```bash
# 0) 準備 p4 工作目錄
mkdir -p /tmp/xuan-xpu-p4/src && cp xpu/src/{attn_dense_fast.cpp,attn_dense_fast32.cpp,p4_bench.cpp,p3_bench.cpp} /tmp/xuan-xpu-p4/src/
# 1) 建置 p4 driver
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p4 && icpx -fsycl -O3 -std=c++20 -I src src/p4_bench.cpp -o build/p4_bench
# 2) 檢查/bench（預設 = v2 32x64x32；P4_IMPL=1 選 v1 16x16x16）
P4_S=64   ./build/p4_bench attn-fast-check        # CPU fp32 ref (first 8 rows) + dumps /tmp/xuan-xpu-p4/{in_attn_qkv,out_attn_fast}.bf16
P4_S=1024 ./build/p4_bench attn-fast-check
P4_IMPL=1 P4_S=64   ./build/p4_bench attn-fast-check
P4_IMPL=1 P4_S=1024 ./build/p4_bench attn-fast-check
for S in 64 1024; do P4_IMPL=1 P4_S=$S ./build/p4_bench attn-fast-bench; done
# 3) torch SDPA fp32 參考對照（owner venv 唯讀）
/home/imbelliz/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p4/torch_ref.py 64    # 先跑 attn-fast-check 產生 in_attn_qkv.bf16 / out_attn_fast.bf16
/home/imbelliz/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p4/torch_ref.py 1024
# 4) 真實 block 資料 + p3 driver（P3_ATTN=fast 啟用 v1 kernel）
cd /tmp/xuan-xpu-p3 && P3_DIR=/tmp/xuan-xpu-p3/real P3_S=64    /home/imbelliz/h3-intel/.venv-xpu/bin/python make_p3_real.py
P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 /home/imbelliz/h3-intel/.venv-xpu/bin/python make_p3_real.py
DD=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++20 -I src src/p3_bench.cpp -o build_p3 -I $DD/include -L $DD/lib -ldnnl -Wl,-rpath,$DD/lib
P3_ATTN=fast P3_DIR=/tmp/xuan-xpu-p3/real     P3_S=64   ./build_p3 block-check
P3_ATTN=fast P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-check
P3_ATTN=fast P3_STAGES=1 P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-bench
# 5) omni lgrf_sdp sidecar 對照（ctypes 直接呼叫 .so，唯讀）：/tmp/xuan-xpu-p4/omni_sdp_probe2.py（見 §3.4）
# 完整 log：xpu/phase4/p4_results.log
```

---

## 2. 本階段新增/修改檔案

| 檔案 | 說明 |
|---|---|
| `xpu/src/attn_dense_fast.cpp` | **v1 fast dense attention（交付版）**：原創 SYCL XMX joint_matrix flash-attention。語意與 Phase 3 `attn_dense_sycl.cpp`/xuan `launch_attn_dense_wmma` 相同（packed qkv [S,3·H·D] bf16、out [S,H·D] bf16、scale 由 caller 给定、無 mask、f32 累加、bf16 in/out）。API：`launch_attn_dense_fast(qkv, out, S, H, D, scale, q_row_start, sycl::queue*)`。16x16x16 XMX tiles：BQ=32（2 subgroup × 16 queries/WG）、BK=64、D=128、64 threads/WG；QK 用 `joint_matrix<bf16,a,16,16>` A（Q 的 8 個 16-dim 塊）× `joint_matrix<bf16,b,16,16>` B（K^T chunk）→ 4 個 16x16 f32 累加器；SLM 上 f32 score 16×64；softmax 用 per-half max/sum 寫 SLM 交換（**不用 `permute_group_by_xor`**，原因見 §3.2）；P@V 用 8 個 16x16 f32 累加器；online softmax state 在 SLM（m/l/o/fresh）；wave 切分使單一 launch ≤ 98304 work-items（`kMaxGroupsPerWave=1536`）。 |
| `xpu/src/attn_dense_fast32.cpp` | **v2 實驗版（32x64x32 XMX tiles）**：原創實作，API `launch_attn_dense_fast32(...)`；BQ=64（2 subgroup × 32 queries/WG）、BK=64；QK：A `joint_matrix<bf16,a,32,32>`（qA 4 塊 32 dim） × B `joint_matrix<bf16,b,32,64>`（K^T [32 d][64 t] stride 64）→ 單一 32x64 f32 acc（4 mad）；softmax 每 lane 一整列（32 rows per subgroup，lane=r，無跨 lane 交換）；P@V：A `joint_matrix<bf16,a,32,32>`（p[32][64] 取 kc 32 chunk） × B `joint_matrix<bf16,b,32,64>`（V [32 t][64 d] stride 128）× 2 個 N chunk、acc 直接從 SLM 的 o 載入／存回（省掉 fresh buffer）。**單 tile 正確、multi-tile 會 NaN（未接進 block 路徑）**；見 §4。 |
| `xpu/src/p4_bench.cpp` | 第四階段 standalone driver：`attn-fast-check`（vs CPU fp32 參考；dump in/out .bf16 給 torch 對照）、`attn-fast-bench`、`attn-fast-qchunk`。環境變數 `P4_S`、`P4_IMPL`（未設=v2；`1`=v1）。 |
| `xpu/src/p3_bench.cpp` | **修改**：`#include` 兩個新 kernel；新增 `P3_ATTN` env 開關（未設=naive（Phase 3 路徑）；`fast`=v1 16x16；`fast32`=v2）與 `launch_attn_dispatch(...)` 包裹原本 7 個 `launch_attn_dense_wmma` 呼叫點（attn-check/attn-bench/block-check/block-bench stage 等）。 |
| `xpu/phase4/build_p4.sh` | p4 建置腳本 |
| `xpu/phase4/p4_results.log` | 本報告數字依據（全部量測原始輸出） |
| `xpu/phase4/*probe*.py / *.py` | （在 B70 `/tmp/xuan-xpu-p4/`）`torch_ref.py`（torch SDPA fp32 對照）、`omni_sdp_probe2.py`（omni lgrf_sdp sidecar ctypes 對照）等 |

**授權標示**：
- xuan（`src/kernels/attn_dense_wmma.hip`、`attn_spark_wmma.hip`、`attn_common.hpp`，Apache-2.0）僅作為**語意/數學契約**參考：
  packed qkv、scale=1/√D、無 mask、f32 累加、bf16 in/out、q_row_start、Spark 的 topk/sink/tail 規則；**沒有複製其 HIP 程式碼或 gfx1201 內聯彙編**。
- `omni_xpu_kernel`（Apache-2.0，`lgrf_uni/sdp_kernels.cpp`、`lgrf_uni/single_kernels/flash.attn.b.mha128.bf16io.h`、`csrc/sdp.cpp`）：只讀過其公開演算法（bf16 QK DPAS + fp32 acc、bf16 P@V DPAS、exp2 softmax、online rescale）以確認「什麼是可行的」；**本程式的程式碼是原創 SYCL joint_matrix，沒有複製 omni 的 ESIMD 程式碼**。B70 上實測其 sidecar `lgrf_sdp*.so` 的 `sdp_bf16io` 可直接用 ctypes 呼叫（§3.4），可作為未來 fallback/參考（見 §6 授權注意）。
- oneDNN 2026.1：只確認它**沒有** SDPA/attention primitive（見 §2.1），本次沒有使用 oneDNN 做 attention。
- ComfyUI（GPL-3.0）與 Phase 2/3 的說明同前，未複製程式碼。

### 2.1 oneDNN 檢查（SDPA/attention primitive）

我搜尋了 `/opt/intel/oneapi/dnnl/2026.1/include/oneapi/dnnl/{dnnl.hpp,dnnl_types.h,dnnl_graph*.hpp}`：
- 只有 RNN 的 AUGRU attention 欄位（`DNNL_ARG_AUGRU_ATTENTION`）；**沒有** standalone SDPA / scaled-dot-product-attention / flash-attention primitive。
- （dnnl 版本：`DNNL_VERSION_MAJOR/MINOR/PATCH = 3/13/2`，雖然目錄名是 2026.1。）
→ oneDNN 這條路（a）在 B70 上 2026.1.1 不提供 SDPA primitive，故本次沒做。可改寫成 primitive 拼裝（matmul+softmax+matmul）但那不是 flash、也不會有較好效能。

---

## 3. 正確性

### 3.1 測試方法

- **Reference A（CPU fp32、naive O(S²)）**：`p4_bench attn-fast-check` 對前 8 個 query row 做 `o = softmax(scale·q·kᵀ)·v`（直接從 packed qkv 讀，fp32 累加），並回報 relL2 / maxabs（first 8 rows）以及整份輸出的 finite 檢查。
- **Reference B（torch SDPA fp32 on CPU）**：`torch_ref.py` 把 `in_attn_qkv.bf16` reshape 成 [S,3·H·D]、切成 q/k/v [S,H,D] → `.transpose(0,1)` [H,S,D] → `scaled_dot_product_attention(q,k,v,scale=1/√128)` → 輸出 [S,H·D] 後對整份做 relL2/maxabs（不只看 8 列）。
- **真實 block-0 qkv**：`P3_ATTN=fast ./build_p3 attn-check` 對真實 block-0 qkv（`make_p3_real.py` 的 b0_x → norm → qkv → rope；注意 `real/` 沒有 `b0_qkv_rope.bf16`，attn-check 用 random qkv，所以 block 端 parity 用 block-check 看）。
- **block parity**：`block-check` 的完整 forward 對 fp32 torch 參考（`b0_ref_out.f32`，見 Phase 3 文件）。

### 3.2 結果（交付版 v1：`attn_dense_fast.cpp`，16x16x16）

| 測試 | relL2 | maxabs | 備註 |
|---|---|---|---|
| S=64 random qkv vs CPU fp32（first 8 rows） | **2.3087e-03** | 1.099e-03 | finite=1 |
| S=64 random qkv vs torch SDPA fp32（**整份**） | **2.2972e-03** | 1.318e-03 | finite=True |
| S=1024 random qkv vs CPU fp32（first 8 rows） | **2.3300e-03** | 2.736e-04 | finite=1 |
| S=1024 random qkv vs torch SDPA fp32（**整份**） | **2.3400e-03** | 3.279e-04 | finite=True |
| S=64 real block-0 qkv（p3 attn-check，naive 為 1.0189e-03） | **1.0324e-03** | 3.422e-02 | **與 naive 同級**（差異來自 bf16 P 的 rounding；見下） |
| block-check S=64（fast）| **3.4912e-02** | 2.402e+02 | Phase 3 naive：3.4568e-02 → 同級 |
| block-check S=1024（fast）| **3.5351e-02** | 2.085e+02 | Phase 3 naive：3.4860e-02 → 同級 |

註：v1 的 relL2 ~2.3e-3 vs fp32 參考比 naive 的 1.0e-3（S=64 random）略高，原因是 v1 在 P@V 前把 softmax 機率 rounding 成 **bf16**（跟 flash-attention/omni 的 bf16io 一樣），naive/Phase 3 則保留 f32 機率；這與 xuan 的 RDNA4 版（FP8 E4M3 機率）相比仍較精確。在真實 block（量化噪聲主導）兩者 relL2 都是 3.46–3.53e-2，差異在量測噪聲內。

### 3.2.1 重要發現：`permute_group_by_xor` 在此 kernel 中回傳 0

在 v1 的 softmax 中，我原本用 `sycl::permute_group_by_xor(qsub, vmax, 16)` / `permute(psum,16)` 來合併 lane r（half 0）與 lane r+16（half 1）的 max/sum。獨立 probe（`perm_probe*.cpp`：不同 WG 大小、不同資料型別）都正常；但在**此 kernel 內**量到 `pother = 0.0000`（lane 0 與 lane 16 都是 0），導致 l = 半邊和 → 輸出剛好 2×（factor-2 bug）。原因未完全釐清（看起來是 oneAPI 2026.2 對此 kernel 的 compiler codegen/最佳化）；我當時的修正方案：**不用 subgroup shuffle**，改為把 per-half max/sum 寫到 SLM 小array（`hmax`/`hsum`）再 `group_barrier` + 讀取兩半。之後 v1 數值正確。此點記錄在限制裡：未來寫 flashattention 時若用到 subgroup shuffle，要實測（不要只看 probe）。

### 3.3 v2（32x64x32）正確性狀態

- S=64（單一 KV tile）：relL2 **2.3088e-3** vs CPU fp32；vs torch SDPA fp32 **2.2972e-3**，finite=True → **正確**。
- S=128/256/1024（multi-tile online softmax）：**NaN**（`relL2=-nan`，每 row 很多 NaN）。已排除：accumulator 從 SLM 載入／mad 行為（t32acc/t32mad2 測試正常）、QK 部分（v2_diag2 S=64 raw QK relL2=0）、softmax 的 l/m 計算（S=128 diag：l=10.0585 正確 = a·e0+e1）。觀察到 S=128 diag 的 `o_raw = l × ref`（即輸出 10.06× 太大 ~ 等於 l），且輸出 o 是 2 倍於預期（4×45.1 vs 應 90.2）→ 疑似 P@V 的 **oacc 載入加 mad 在 tile 1 時累加的內容/係數錯**；這是**尚未解決的 bug**，v2 因此**不接進 block-check 路徑**（`P3_ATTN=fast32` 僅供實驗）。
- 效能也比 v1 慢（見 §4）：S=1024 148.7 ms vs v1 52.5 ms。

### 3.4 omni lgrf_sdp sidecar 對照（參考）

B70 上 omni 的 Python API 之前無法呼叫（`_ZN3c1015report_overflowEPKc` 符號缺失），但直接 `ctypes.CDLL(.../lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so)` 取 `sdp_bf16io(q,k,v,alpha,out,q_len,kv_len,headQ,headKv, sycl_queue_ptr)` 可以跑（`torch.xpu.current_stream().sycl_queue` 傳 pointer；輸入 layout 是 **[B,L,H,D] bf16**，不是我們的 packed qkv，所以我另做 transpose 對照）：
| S | relL2 vs torch SDPA fp32 | median |
|---|---|---|
| 64 | 3.5112e-03 | **0.0199 ms** |
| 1024 | 9.9539e-03 | **0.3074 ms** |
| 4096 | 1.9058e-02 | **3.6951 ms** |
（relL2 較高是因為 omni bf16io 全程 bf16 DPAS、機率為 bf16，且用 exp2 近似；速度與 torch SDPA 同級。）torch SDPA（XPU bf16）我自己量的：S=64 0.0210 ms、S=1024 0.6167 ms、S=4096 4.4058 ms。
注意：omni 的 kernel 要求 [B,L,H,D] 連續、D=128、B=1，且其 `csrc/sdp.cpp` 對 `kv_len % 16 != 0` 會先 pad；若要用在我們的 packed qkv 上需要先做 layout 轉換（packed [S,3·inner] → 3 個 [H,S,D] 連續buffer，成本不小），或把它的 kernel 改寫成從 packed layout 讀。**未**把 omni sidecar 接進 block 路徑（授權/ABI/維持性考量；且它是 ESIMD 二進位、要依賴 owner venv 的 `.so`）。

---

## 4. 效能（B70，median，不含 host/alloc 開銷）

### 4.1 attention kernel

| kernel | S=64 | S=1024 | 備註 |
|---|---|---|---|
| Phase 3 naive（`attn_dense_sycl.cpp`）| 0.2525 ms | 50.53 ms（0.30 TOPS） | Phase 3 基準 |
| **v1 fast（16x16x16，交付）** | **0.5391 ms** | **52.53 ms（0.57 TOPS）** | 與 naive 同級；S=64 還慢 2× |
| v2 fast32（32x64x32，實驗） | 0.8919 ms | 148.65 ms（0.20 TOPS） | multi-tile 有 NaN；未接 block |
| torch SDPA（XPU bf16） | 0.0210 ms | 0.6167 ms | 參考；S=4096 4.41 ms |
| omni lgrf_sdp sidecar | 0.0199 ms | 0.3074 ms | 參考；S=4096 3.70 ms |

> v1 的 TOPS 低（0.57 TOPS）不是因為 FLOPs 算得多，而是 **mad 的 latency 沒被藏住**（詳下）。

### 4.2 瓶頸分析（為什麼 v1 沒有比 naive 快）

1. **B70 上的 bf16 joint_matrix 形狀極有限**（probed，`jm_probe_shapes*.cpp`）：
   - 可行：`16x16x16`（row-major operands）、`32x64x32`（row-major only；A `32x32`、B `32x64`、acc `32x64`）。
   - 不可行：`16x128`、`16x64`、`16x32`、`32x32`、任何 col-major operand 的 load（會是 backend 未定義 builtin）；`8x16x16` bf16 也不行。
   → flash-attention 的「大 tile」在 B70 只能用 16x16x16 或 32x64x32，前者造成巨量小 mad，後者（v2）需特殊安排且未解。
2. **mad latency 很高**：`micro32` 微基準：單一累加器依賴鏈 32x64x32 mad = **~104–186 ns/mad**（~170–300 cycles），只有當大量 subgroup 同時飛（> 數千個）時才到 peak 的 ~50 TOPS。獨立 probe 的 peak（Phase 1：`32x64x32` 50–70 TOPS；16x16x16 上次 probe 57 TOPS）是在高 oversubscription（1024-thread WG、無 SLM）下量到的。
3. **SLM → 低 occupancy**：v1 的 SLM 用了約 76 KB（k/v tiles 32 KB、score/p/o/fresh 等），v2 ~88 KB（fresh 省掉後），B70 每 XVE 128 KB → 每 XVE 只能有 **1 個 WG（64 threads = 2 subgroup）**。mad 依賴鏈的 latency 無其他 WG 可切換。
4. **halved per-tile work**：v1 每 subgroup per KV tile 只有 64 個 16x16x16 mad（QK 32 + PV 32），各加一次 SLM 讀；與 naive 比，mad 數大量增加（但 mad 本身不是瓶頸），真正的消耗在 softmax 的 SLM round-trip（`hmax/hsum` 交換）、P 的 bf16 寫回、以及 o 的 rescale 迴圈。
5. **我的 breakdown 實驗**（S=256，v2）：總 11.26 ms；只做 QK（不 softmax/PV）7.48 ms；不 stage 只 mads 7.40 ms；只 stage 1.88 ms → QK mads 本身 ~5.4 ms（7168 個 32x64x32 mad = 0.94 GFLOP → **0.17 TOPS**），staging ~1.9 ms，其餘 ~3.8 ms softmax+PV+epilogue。換言之，mads 的吞吐遠低於 peak，原因是低 occupancy/依賴鏈。
6. 縮小 SLM（drop fresh → 88 KB）、改變 loop 順序（dc outer → 4 個獨立 acc）、拿掉 qA[4] 暫存器等改動對 v2 時間都只有小幅（~150 ms 上下），確認不是 register 或 single-chain 問題。

### 4.3 結論

- **所需目標**（S=1024 ≈ torch SDPA 0.3–1 ms，或 block <10 ms）**本次未達成**：v1 S=1024 52.5 ms（與 naive 相同），block 60.3 ms。
- 但 **正確性已達標**（v1：vs torch SDPA 2.3e-3、vs real block qkv 1.03e-3、block parity 與 naive 同級），且**接回 block 無回歸**（block-check/block-bench 均跑通）。
- 效能：v1/v2 都受 #2/#3 限制。要跨數量級改善，需要有大幅不同的方向（見 §6）。

---

## 5. 完整單一 H3 block（接回）

`p3_bench.cpp` 加了 `P3_ATTN` env：`fast` → v1、`fast32` → v2、未設 → naive。
`block-check`（真實 block-0 權重與輸入）：
| S | `P3_ATTN=fast` relL2 vs fp32 ref | 備註 |
|---|---|---|
| 64 | **3.4912e-02** | Phase 3 naive 3.4568e-02 |
| 1024 | **3.5351e-02** | Phase 3 naive 3.4860e-02 |

`block-bench`（`P3_STAGES=1` 各 stage median，S=1024；**注意**：下表的 stage 加總（59.4 ms）比 block 總 median 60.29 ms 稍小，因為 stage 量測是分開重跑、cache/TLB 效應不同；phase 3 也有一樣現象）：
| 項目 | S=64 | S=1024 |
|---|---|---|
| rmsnorm+mod+qkv GEMM | 0.2935 ms | 0.8107 ms |
| qk rmsnorm+rope | 0.1015 ms | 0.8314 ms |
| **dense attention (kernel)** | **0.2805 ms** | **57.37 ms** |
| attn_out quant+out_proj+res | 0.1223 ms | 0.4354 ms |
| norm2+fc1 | 0.3242 ms | 1.0001 ms |
| swiglu+fc2+res2 | 0.2230 ms | 0.9324 ms |
| adaln (lookup+gemv+split) | 0.0317 ms | 0.0328 ms |
| **block median** | **1.3848 ms** | **60.2916 ms** |

- S=1024 的 attention 57.4 ms > naive 的 50.6 ms：因為 `block-bench` 的 `b.qkv` 是**真實 block-0 的 qkv 值**（不是均勻常數）；v1 在真實資料上的時間量到 57.4 ms，比 p4 random 的 52.5 ms 稍慢（可能是 cache/資料分佈或 stage 分開量測的 overhead）；block-check 3.535e-2 與 naive 3.486e-2 同級，正確性無回歸。
- **S=64 block 1.38 ms**（phase 3 1.33 ms）幾乎相同；S=1024 block 60.3 ms（phase 3 54.6 ms）**變慢一點**（因 v1 attention 在真實資料下比 naive 略慢）。所以階段目標「block <10 ms」**尚未達成**。

---

## 6. Spark 調研（xuan `attn_spark_wmma.hip` 語意與 XPU 設計）

（僅調研，未實作；檔內註解與簽名的讀後整理。）

### 6.1 xuan 的 Spark/Sol 語意（`src/kernels/attn_spark_wmma.hip` + `attn_common.hpp`）

- **佈局/語意與 dense 相同**：packed qkv [S, 3·H·D] bf16、out [S,H·D] bf16、scale=1/√D、無 mask、f32 累加；D=128。額外參數：`topk_ratio`（0..1，預設 0.20，見 `h3_cli.hpp`/`h3_cond_assembler.cpp`）、`sink_kv0/sink_kv1`（sink KV token 區間）、`include_tail`（pooled tail）、`q_row_start`、qchunk 版的 `qb_diag_offset`。
- **Stage 1 — block proxy scores**（`spark_proxy_scores_u16_kernel`，256 threads）：
  `s_blk[h,qb,kb] = (Q_blk_mean[h,qb,:] · K_blk_mean[h,kb,:]) * scale*log2e`，其中 block size = `kAttnBc=64`（KV 塊）、Q 塊 `kAttnBr=64`；`q_blk_mean/k_blk_mean` 為預處理出的每 block 平均向量（k 以 k_mean 置中；`v_blk_sum` 是每 block 的 V 和，供 tail 用）。分數用 **order-preserving FP16 uint16** 存 `spark_scores[H,NQ,NK]`。浮點上限 clamp[,
-65504]。`NQ=ceil(S/64)`、`NK=ceil(S/64)`（NK ≤ 65535，否則 fallback dense）。
- **Stage 2 — select + tail**（`spark_select_and_tail_kernel`）：
  - 先算 `n_sink = sink1-sink0`、`topk = rint(clamp(topk_ratio,0,1)·(NK-n_sink))`；`k_select = min(topk, n_non_sink)`；`n_non_sink=NK−n_sink`。
  - **exact blocks**（會被精算的 KV block）：`is_diag = |kb − (qb + qb_diag_offset)| ≤ 1`（對角 ±1）∪ `is_sink = kb ∈ [sink_kv0, sink_kv1)` ∪ `(k_select>0 && u ≥ thr)`（ordered-u16 的 top-k 門檻，2-pass 256-bin radix histogram）；若 `k_select ≥ n_non_sink` 則全部 exact。
  - **pooled tail**（沒被選中的 KV blocks）：以每 block 的 `u = s_blk`（ordered FP16）做 **per-block 權重** `w = exp2(u − m_tail)`、`l_tail = Σ len_i·w_i`、`o_tail = Σ w_i·v_blk_sum_i`（`v_blk_sum` 是 block 的 V 向量和），即 tail 用「block 均勻 pooled」近似：`softmax` 權重乘 block 的 V 和（不是個別 token）。
  - 輸出：`spark_exact_idx[H,NQ,NK]`（uint16 block index）、`spark_exact_cnt[H,NQ]`、`spark_tail_ml[H,NQ,2]`（m_tail,l_tail）、`spark_tail_o[H,NQ,128]`。
- **Stage 3 — main**（`attn_dense_wmma_kernel`，496 行）：對每個 (h,qb)：先對 exact blocks 做 dense WMMA attention（Q i8、K i8、V_t fp8，與 dense 相同）並與 `tail` 的 `(m_tail,l_tail,o_tail)` **合併 online softmax**（`include_tail` 時）；參數 `spark_exact_cnt` 為 0 等情況有 fallback。與 dense 的差別僅在「只算 exact blocks + 加上預先算好的 pooled tail」。
- **qchunk 版**（`launch_attn_spark_wmma_qchunk`）：`S_q`（chunk 大小）× `S_kv`（全序列）：先 `launch_attn_preprocess_q_only`（只對 Q chunk）、`proxy`、`select`（`qb_diag_offset` 傳入，讓 diag 用全域 qb）、`main`；`nk > kMaxSparkBlocks` 時 fallback 到 dense qchunk。

### 6.1b 公開資訊對照：官方 Spark-H3 vs xuan 的 Spark/Sol 變體（2026-12-21 查）

協調者轉來的公開資訊（本節由我上網核對原文：GitHub `zechengtang/Spark-H3` README、
`h3_sparse_attention/README.md`、arXiv:2611.24256 摘要；詳細筆記另存 `xpu/phase4/spark_public_reference.md`）：

| 項目 | 官方 Spark-H3（Apache-2.0，CUDA/CuTe + Triton only） | xuan `attn_spark_wmma.hip`（本 repo，HIP gfx1201） |
|---|---|---|
| 方法 | **Spark-Attn = Spark-Reblock + Spark-Reweight**：Reblock 依 attention preference 用 recursive landmark tree（cosine distance、32 midpoint landmarks、fanout 16、power-of-two fanout）遞迴把 token 重排成 64-token 塊；Reweight 用 **global mean query 為 anchor** 算 attention-weighted K/V 摘要（`ak, av`）與 **log-mass bias** `lm = logsumexp(a@k/√128) − a@ak/√128`，讓壓縮塊的 attention mass 被校正、不被低估 | **固定 64-token block**（不 reblock）：q_blk_mean/k_blk_mean 的 block proxy score → top-k（radix 門檻）+ diagonal ±1 + sink ∪ exact blocks；未選中塊用 **mean K、mean-V-sum 的 pooled tail**（`w = exp2(u − m_tail)`、`o_tail = Σ w·v_blk_sum`）近似，無 reweight、無 anchor、無 log-mass bias |
| top-k | 預設 ratio 0.1（`gemm_radix` 門檻）；<8192 packed tokens 用 dense；`warmup_steps=4`、`dense_layers=0`；context/sink 為 exact sinks、context query dense；最後不完整 video block 用 dense tail（`sol_video_tail_mode=dense`）；有 packed External Top-K route（`packed_external_no_route_qk`，不重算 route QK） | `topk_ratio`（H3 預設 0.20；`h3_cli.hpp`）、sink_kv0/1、`include_tail`；`k_select = min(topk, NK−n_sink)`；diag = |kb − (qb+qb_diag_offset)| ≤ 1；`NK > 65535` fallback dense |
| 加速數據（官方宣稱） | 10% exact-block density → **2.49× DiT speedup**、24.81 dB PSNR；20% → 26.76 dB、2.26×（345 frames 1344×768, 20 steps） | xuan README 有 Spark 的 1088p qchunk 路徑與數字（見 repo README；本 port 尚未接） |
| 實作現況 | GitHub：CUDA/CuTe（SM80/86/89/90/100/120）+ Triton kernels；ComfyUI 0.48 原生 spark-attn node（Kijai PR #17988）；**沒有 Intel XPU/SYCL 版**（GitHub 查無） | xuan 的 HIP kernel 僅供 RDNA4；XPU 尚未 port |
| 非 NVIDIA 先例 | Ascend-H3（Huage001/Ascend-H3，910B3）有 custom AscendC `spark_joint_v4`；**license PolyForm Noncommercial 1.0.0（非商業）→ 只參考、不可抄** | — |

**對本 port 的意涵**：
1. **xuan 的 Spark 是「Sol 風格」的簡化 Spark/Sol 變體**（固定塊 + pooled tail），**不是**官方 Spark-H3 的 Reblock+Reweight；若要和官方/ComfyUI 對齊品質（PSNR），需另外實作 reblock（重排/permutation）與 reweight（anchor-summary K/V + log-mass bias）。本 port 先做 dense 與既有 xuan 變體即可。
2. **沒有現成的 XPU Spark kernel 可用**；官方 repo 是 CUDA/Triton（`triton` 3.7.0 在 B70 venv 有，但只是 **triton（含 intel backend）**）。我實測 `triton` 的 Intel backend 在 B70 上可以嘗試編譯，但 **缺兩個 host-side 前置**：(a) level_zero headers（`ze_api.h` 不在 oneAPI 安裝內，但 owner 的 `/home/imbelliz/ze-loader-1.34.0/include/level_zero/` 有，可用 `CPATH` 指）；(b) **`Python.h` 不在 B70 上**（沒有 python3-dev），所以 triton 第一次 JIT 編 `spirv_utils` 的 C++ host extension 會 fail —— 需要系統層補（owner 決定）或安裝 python3.12-dev；另注意 owner venv 不能改。所以 triton-xpu 這條路目前**受阻於系統 headers**，不是 kernel 問題。
3. 建議順序：**先 dense attention 真正做快（目前仍是 52 ms）→ 單 block → 才 Spark**；Spark 先用 SYCL 實作 xuan 的 block-sparse 語意（exact-only: topk_ratio=1 應等價 dense；再 tail merge），若之後要對齊官方再考慮 reblock/reweight。

### 6.1c 官方 Spark-H3 的關鍵細節（供未來實作參考，未實作）

- `spark_reblock(samples, grid_shape)`：回傳 permutation / inverse_permutation [..., T]、block_indices [..., T//64, 64]、excluded_indices（T%64 餘數）。64-token leaves、cosine distance、8 children、32 midpoint landmarks、flat initial order、single-token groups、stable parent order；CUDA takes FP16/BF16；CPU 有 PyTorch reference。
- `spark_reweight(a, k, v)`：a [B,P,H,128] query representatives（官方：**per-head 的單一 global target-video mean query anchor**）、k/v [B,T,H,128]；回傳 ak, av [B,P,H,ceil(T/64),128]（attention-weighted K/V 摘要）與 lm [B,P,H,ceil(T/64)]（FP32 log-mass correction）。partial final block 排除 padding。
- 官方 H3 整合：`context/text/audio` 為 exact K/V sinks；context query 用 dense；若 video boundary 切到 64-token block，該 mixed block 也 dense；`sol_tail_granularity="query"`（預設）或 `"block"`；`warmup` 前 N 步 dense、第一層 dense；`softmax` 的 exact 與 approximate blocks 共用同一個 online softmax / output accumulator（FP32）。
- 官方 kernel 的 title 稱「Spark-H3 v0.2.1（2026-12-12）」；ComfyUI 0.48.x/0.42.x 支援；`min_tokens=0` 可關 dense size gate。

### 6.2 XPU 對等方案設計（建議；未實作）

改用「小 block 數」的 XPU 版本，逐步建立可驗證原型（**先照 xuan 的 Sol 風格**；若要對齊官方，把 §6.1c 的 reblock/reweight 作為第二階段）：

1. **Preprocess（XPU kernel 1）**：由 packed qkv 算 `q_blk_mean[H,NQ,128] f32`、`k_blk_mean`（每 64 KV 塊平均、减去 k_mean 置中）、`v_blk_sum[H,NK,128] f32`。可直接用 SYCL kernel：每 (h,block) 一個 work-group（128 threads，stride over d 128；block 64 rows 相加/avg）。注意 q_blk_mean 以 block 64 rows（含最後不足 64 的 partial block 實際長度）。
2. **Proxy scores（kernel 2）**：`S_blk[H,NQ,NK] f32 or ordered u16` = `scale*log2e * q_blk_mean @ k_blk_mean^T`。B70 上可用 joint_matrix 16x16x16（NQ, NK ≤ 數千：例如 S=21504→NK=336，S=1024→NK=16）；或直接用 scalar f64/f32 kernel（NQ·NK·128 FLOP 很小，例如 S=21504: 336×336×128 = 14.5M FLOP → trivial）。在 XPU 最先不必用 XMX；後續可換。
3. **Select + tail（kernel 3）**：對每 (h,qb)：
   - 讀 `S_blk` row，套用 exact 規則（diag ±1 ∪ sink ∪ u ≥ thr）。top-k 的 thr 可以用「排序/直方圖」或對 NK 較小直接用 global sort（NK 只有數百時，簡單用 per-row bitonic sort 或 insertion 太慢；用 256-bin radix 的 XPU 等價：shared histogram + prefix；或者直接用 `kth` 選取法）。
   - XPU 上亦可先用簡化版：**只實作 exact block（無 tail）**：`exact_cnt` 列出被選中的 block index，`main` 只算 exact blocks；tail 的 pooled 近似改成簡單的 `w = exp2(u−m_tail)` 用 v_blk_sum（與 xuan 同）。
   - 資料量：`spark_exact_idx` 用 uint16（NK≤65535）或 int32；`spark_exact_cnt` int32 [H,NQ]。
   - tail 累加：對每 (h,qb) 做 `o_tail = Σ_kb w_i·v_blk_sum[h,kb,:]`（128 f32），`m_tail/l_tail` 由 block 分數與 block 長度算。可用一個 work-group per (h,qb)（128 lanes = d）走 NK blocks；NK 數百 → 每 lane 數百次加乘，很快。
4. **Main（kernel 4）= dense kernel + block list + tail 合併**：在 v1（或未來真正快的 dense kernel）kernel 上加兩個選項：(i) 只 iterate `exact_idx[h,qb,0..n_exact)` 的 64-block KV 而不是 0..S；(ii) 最後與 tail `(m_tail, l_tail, o_tail)` 做 online-softmax merge：`m = max(m_main, m_tail); l = l_main·exp2(m_main−m) + l_tail·exp2(m_tail−m)`；`o = (o_main·exp2(m_main−m)+o_tail·exp2(m_tail−m))/l`。xuan 是 `exact_cnt==0` 等情況有 fallback（全 tail 或 dense）；XPU 需保留。
5. **Q-chunk（qchunk）**：與 xuan 相同概念：Q chunk（小 S_q）× 全 S_kv；`qb_diag_offset` 讓 diagonal 以全域 qb 判定；重點是 50 層 loop 的記憶體規劃（Phase 5+），不是本次硬做。
6. **工作量估計（粗略）**：1) preprocess+proxy+select 的 XPU 版本：以 S=21504、H=56、D=128 計：qkv 讀取 + 塊平均約 ~56·(336·2)·128·\~2 bytes→ 不大；proxy 14.5M FLOP/head×56=0.8 GFLOP（scalar kernel 可接受，XMX 亦行）；select 每 (h,qb) 讀 NK 分數 56×336×336 = 6.3M 次比較。整體 <1 ms 級。2) main：只算 ~20% blocks → dense cost × 0.2（且含 tail 加法）→ 瓶頸仍是 dense kernel 的速度（目前 v1 的 S=21504 會是 O(S²) 巨大：v1 0.57 TOPS → S=21504 的 dense attention ≈ 4·56·21504²·128/0.57e12 = 4.6 s！），所以 Spark 的價值要在 dense kernel 提速後才感受到（或直接用 torch SDPA/omni 過渡）。
7. **正確性驗證**：先做「exact block only」（topk_ratio=1 → 全部 exact → 應與 dense 完全等價（same math）；topk_ratio=0 → 只有 diag+sink → 比對 xuan 的結果不是必須（xuan 無基準），但要確認 merge 與 tail 的公式與 xuan 相同（可用 xuan 的公式在 torch 上實作 ref 檢查）。XPU 上需新寫 `attn_spark_xpu.cpp`（~300–400 行）與 torch reference（~100 行）。
8. **風險/限制**：B70 的 joint_matrix shape 受限（見 §4.2）；XPU 沒有 `__builtin_amdgcn_ballot_w32`-style primitives，top-k 需重新寫（radix/histogram 可用 SYCL atomic 或 work-group 內整理）；`v_blk_sum` 的 pooled tail 是 approximation（與 xuan 相同），需接受近似誤差。
9. **triton-xpu 現況（2026-12-21 實測）**：owner venv 有 triton 3.7.0（含 intel backend），但 JIT 的 C++ host extension 需要 **level_zero 的 `ze_api.h`**（oneAPI 安裝內沒有；`/home/imbelliz/ze-loader-1.34.0/include` 有 → 用 `CPATH` 指）與 **`Python.h`**（B70 沒有 python3.12-dev；triton 會失敗在 `-I/usr/include/python3.12`）。所以 triton 的 Intel backend 目前**不能直接用**；要嘛請 owner 裝 python3.12-dev，要嘛走 SYCL 實作。這也意味著官方 Spark-H3 的 Triton kernels 不能拿來直接用；CuTe/CUDA 更不行。
10. **官方 Spark-H3 vs xuan 變體的差異（重要）**：xuan 的 `attn_spark_wmma.hip` 是 **Sol 風格（固定 64-block、block-mean proxy、pooled tail）**，非官方 Spark-H3 的 **Reblock（landmark tree 重排）+ Reweight（anchor-weighted K/V + log-mass bias）**；若要對齊 ComfyUI/官方 PSNR，需要照 §6.1c 另做 reblock/reweight。本 port 第一版可先照 xuan 語意（較簡單、與 xuan 對齊），把官方版當第二階段。

---

## 7. 限制、注意事項

- **Attention 效能仍是瓶頸**，v1 未達標：S=1024 52.5 ms（0.57 TOPS）vs torch SDPA 0.62 ms；block 60.3 ms vs 目標 <10 ms。這是因為 B70 bf16 XMX shape 只有 16x16x16 / 32x64x32、mad latency 高、SLM 大→occupancy 低（§4.2）。要跨量級需要換策略。
- **v2 32x64x32 multi-tile（S≥128）有 NaN bug**（未解），只用於 S=64 驗證；未接進 block 路徑。
- **`permute_group_by_xor` 在此 kernel 內回傳 0**（oneAPI 2026.2 codegen 問題）；v1 用 SLM 交換取代。
- **col-major bf16 joint_matrix load 在 B70 上不支援**（backend 缺 builtin）；32x64x32 只能用 row-major A/B。
- **joint_matrix 形狀限制**：`16x16x16` 與 `32x64x32` 是 B70 bf16 可用的僅有兩種形狀。
- **work-items 上限**：所有新 kernel 遵守單一 launch ≤ 98304（wave 切分）；但仍有一次 Xe engine reset（ccs, gid=6）發生在我自己的 peak probe（`jm_peak_bf16_32`: 1024-thread WG × 128 WG × STS=1..8，跑 `32x64x32` bf16 peak）：之後 GPU 正常，無需重開機。註：`jm_peak_bf16_32` 的並行量（128×1024=131072 work-items）>98304；以後跑 peak probe 也要遵守此上限或用小一點的 probe。
- **資料差異**：`attn-bench` 是以 random qkv 量；`block-bench` 的真實 qkv 期望時間略不同（57.4 ms vs 52.5 ms）。
- **Stage 量測**：`block-bench` 的 stage 時間是各 stage 分別重複量（不是同一次 run 的 breakdown），和總 median 可能有 ~1–10% 差異。
- **oneDNN**：2026.1.1（dnnl 3.13.2）**沒有** SDPA primitive；本次沒有用它做 attention。
- **omni lgrf_sdp sidecar**：可經 ctypes 使用（0.31 ms @S=1024，與 torch 同級）但 layout 是 [B,L,H,D]、授權/ABI 與 owner venv 綁定（`.so` 在 owner venv），未接進 block。
- **Spark 公開資訊**：官方 Spark-H3（Apache-2.0，CUDA/Triton）的 Spark-Attn 是 **Reblock+Reweight**，沒有 Intel XPU 版；xuan 的 Spark 是**固定 64-block 的 Sol 風格變體**（見 §6.1b/§6.1c）；triton-xpu 3.7.0 在 B70 缺 `Python.h`（無 python3.12-dev）與 system level_zero headers，所以官方 Triton kernels 目前不能直接用；Ascend-H3 的 `spark_joint_v4` license 是 PolyForm Noncommercial 1.0.0（僅參考）。詳細筆記：`xpu/phase4/spark_public_reference.md`。
- B70 被我用過 2 次 GPU reset（1 次 ccs 為我的 probe、1 次 bcs 在 20:43 非本次 benchmark 且細節未記）；owner 容器仍健康、GPU idle、未重開機。
- 沒有做任何 git commit。

---

## 8. 下一步（建議，Phase 5+ 方向照原任務）

1. **真正的 attention 效能**（必要）：
   - 選項 A（最容易達到目標效能）：**改用 omni lgrf_sdp sidecar 或 torch SDPA 過渡**——但需先做 packed qkv ↔ [B,L,H,D] 的 layout 轉換（三個 [H,S,D] bf16 buffer 的 gather），成本約 ~S·3·inner·2 bytes 讀 + write（S=1024: 44 MB → 0.1 ms 級 at 400 GB/s… 也許 0.2-0.5 ms）；或者修改（自行重寫）omni 的 ESIMD kernel 為 packed-qkv 讀取（需複製並標示 Apache-2.0；它是 owner venv 的 binary 與 header-only source，並不公開在 repo 中）。注意 omni 的 kernel 對 kv_len%16 會 pad；我們的 S 不一定對齊。
   - 選項 B：把 v1 的 SLM 瘦身／改變資料流以提升 occupancy：例如 **avoid sl.fresh (32 KB) → 已省成 load-acc 的 o（v2 作法）**、縮小 `sc`（分塊）、或用 **2 個 KV tile double-buffer**、或 **WG=128 threads（4 subgroup）**共用 K/V 使單一 XVE 有更多 concurrent subgroups（但要解決 SLM 128 KB 限制，可能需要 BK=32 → 每 subgroup 分攤更小）。或 **試 16x16x16 with 更多獨立累加器鏈（ILP）與更少 barrier**。
   - 選項 C：解法 v2 NaN（推測在 P@V 的 oacc 載入／累加，tile-1 數值 2×），並把 32x64x32 做大（mad 較高效），解決 occupancy（SLM 88 KB → 需 <64 KB 才能 2 WG/XVE：drop o(32 KB)… 得犧牲；或改 BQ=32 per WG 只有 1 subgroup+共享）。
   - 選項 D：用 oneDNN matmul 拼 attention（QK^T=BMM，softmax，PV=BMM）— 沒有大好處（不只 flash，還有中間 S×S 矩陣），但對 S=1024 的 QK^T/PV 矩陣乘（56·1024² 大小）或許不錯？中間 scores 56×1024×1024 f32 = 235 MB，膨脹。不建議。
2. **Spark**：依 §6.2 做 `attn_spark_xpu.cpp`（先 exact-only，topk=1 應等價 dense），再 tail merge；用 torch reference 檢查。
3. **tiled_a、GEMM 內 fused gated residual、chunked attention**（Phase 5+ 原方向）。
4. **50 層 DiT loop / AdaLN tables 只算一次 / TE / VAE / codec / 排程與 conditioning / 端到端影片**（後續 Phase）。
5. 注意：下次跑 `jm_peak_bf16_32`-類型的雙倍 oversubscribed probe 時要加上 work-item 上限（≤98304）或減少 NWG/WG，避免再触发 Xe reset。

---

## 9. 檔案清單（本次新增/修改）

| 類型 | 路徑 |
|---|---|
| 新增 | `XPU_PORT_PHASE4.md`（本檔） |
| 新增 | `xpu/src/attn_dense_fast.cpp`（v1，交付） |
| 新增 | `xpu/src/attn_dense_fast32.cpp`（v2，實驗） |
| 新增 | `xpu/src/p4_bench.cpp` |
| 修改 | `xpu/src/p3_bench.cpp`（P3_ATTN 開關與 dispatch） |
| 新增 | `xpu/phase4/build_p4.sh`、`xpu/phase4/p4_results.log`、`xpu/phase4/torch_ref.py`、`xpu/phase4/omni_sdp_probe2.py`、`xpu/phase4/spark_public_reference.md` |
| 新增 | B70 only：`/tmp/xuan-xpu-p4/`（程式、probe、build、dump）、`/tmp/xuan-xpu-p3/`（由 `make_p3_real.py` 重建的 real 資料與 build） |

（B70 的 `/tmp` 工作目錄可以刪；本次跑完無殘留 process，GPU idle。）

---

# Phase 4b（同一天後續）：真正快的 dense attention 路徑（omni lgrf_sdp sidecar + packed-qkv gather）接回完整 block

日期：2026-12-21 · 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
前置：本檔 Phase 4（v1 16x16x16 kernel 正確但 52.5 ms @S=1024；v2 慢/NaN；oneDNN 無 SDPA；torch SDPA 0.32–0.62 ms；omni lgrf_sdp ctypes 0.31 ms）。

## 10. 摘要（Phase 4b）

**採用路線：整合 owner venv 既有的 omni `lgrf_sdp` ESIMD sidecar 為 runtime 呼叫，加上自寫的 packed-qkv ↔ [1,S,H,D] layout gather／輸出 copy。
`P3_ATTN=omni` 已接回 `p3_bench` 的 `block-check`/`block-bench`（`P3_ATTN` 未設仍是 Phase 3 naive；`fast`=v1 16x16；`fast32`=v2；`omni`=本路線）。**

| 項目 | 狀態 | 正確性（B70 實測） | 效能（B70 實測） |
|---|---|---|---|
| **omni lgrf_sdp sidecar bridge（新，交付）** `xpu/src/attn_omni_bridge.cpp` | 已實作 + 已接回 block（`P3_ATTN=omni`） | random：S=64 relL2 **3.47e-3**（vs CPU fp32）；S=1024 **9.95e-3**；vs torch SDPA fp32 整份：S=64 **3.50e-3**、S=1024 **9.87e-3**；S=4096 1.91e-2；finite ✓ | 單獨 attention（含 gather/out copy）：S=64 **0.041 ms**、S=1024 **0.657 ms**、S=4096 **4.52 ms**、S=21504 **103.35 ms**；不含 gather 的 sidecar 呼叫本身：S=64 ~0.015 ms、S=1024 ~0.31–0.61 ms |
| **完整單一 H3 block（`P3_ATTN=omni`）** | 已接回 | S=64 **relL2 3.3875e-2**、S=1024 **relL2 3.5891e-2** vs fp32 參考（Phase 3 naive：3.4568e-2 / 3.4860e-2；Phase 4 v1：3.4912e-2 / 3.5351e-2 → 同級，量化噪聲主導） | S=64 **1.12 ms**（attention stage 0.026 ms）；**S=1024 4.61–5.19 ms**（attention stage **0.529 ms**；其餘 stages ~4.1 ms）→ **達成目標 <10ms，~4–5ms 級** |
| 對照：Phase 3 naive block | — | 3.4568e-2 / 3.4860e-2 | 1.33 ms / **54.62 ms**（attention 50.6 ms） |
| 對照：Phase 4 v1 block | — | 3.49e-2 / 3.54e-2 | 1.38 ms / **60.3 ms** |
| 對照：torch SDPA（XPU bf16）| 對照 | — | S=64 0.023 ms、S=1024 0.326 ms、S=4096 4.37 ms、S=21504 121.5 ms |
| **torch SDPA bridge（interim fallback，未接進 block）** | 只量測/記錄（見 §12）；未採用為 block 路徑（需 torch/venv，比 omni 慢且綁 python） | — | 0.023 / 0.326 / 4.37 / 121.5 ms |

**一句話**：把 omni 的 lgrf_sdp sidecar 以 dlopen 在 runtime 使用 + 我們自己的 vectorized gather，block 從 **54.6 ms → 4.6–5.2 ms**（S=1024，>10× 加速，attention 0.53 ms ≈ torch SDPA 0.33 ms 的量級），S=64 block 1.12 ms；parity 不變（3.39e-2 / 3.59e-2）。限制：omni sidecar 的邊界 mask 是 per-16-element group，**只有 S % 16 == 0 才 exact**（S=64/1024 是），其他 S 我們 fallback 到 v1 kernel（正確但慢）；此路線依賴 owner venv 內的 omni artifact（Apache-2.0）與 runtime ABI，非 standalone XPU-only runtime。

---

## 11. 實作（新檔案/修改）

| 檔案 | 說明 |
|---|---|
| `xpu/src/attn_omni_bridge.cpp`（新）| **原創 Apache-2.0**。`int launch_attn_omni(const bf16* qkv, bf16* out, int32_t S, int32_t H, int32_t D, float scale, int32_t q_row_start, sycl::queue*)`。流程：`dlopen` omni 的 `lgrf_sdp.cpython-312-x86_64-linux-gnu.so`（預設路徑在 owner venv；也可用 `omni_sdp_load(path)`）→ `dlsym("sdp_bf16io")` → 用 2 個原創 SYCL kernel 轉 layout：(1) `omni_gather_qkv` 把 packed qkv [S,3·H·D] **向量化 8×bf16** 讀出並寫成 q/k/v 三個 [1,Sp,H,128] 連續 bf16 buffer（Sp=ceil(S/64)*64；S 之後的 row 補零——omni kernel 的 2D block load 讀 64-row tile）；(2) `omni_out_copy` 向量化 copy 回 out [S,H·D]（q_row_start>0 時只 copy rows [q_row_start,S)）。所有 buffer（gather 的 q/k/v、out、alpha）**persistent cache** 重用（第一次 malloc，之後重用）。呼叫 sidecar：`(dq, dk, dv, alpha(=1.0f × H·D), dout, q_len=S, kv_len=S, headQ=H, headKv=H, (void*)q)`。回傳 0 成功；10 = sidecar load 失敗、11 = scale 非 1/√128、12 = scratch 配置失敗。|
| `xpu/src/p3_bench.cpp`（修改）| `#include "attn_omni_bridge.cpp"`；`P3_ATTN=omni` 新增；dispatch 只在 `(S%16==0 && D==128)` 時走 omni，否則 fallback 到 v1 kernel；omni 載入失敗也 fallback 並印警告。`P3_ATTN` 未設=naive。|
| `xpu/src/p4b_bench.cpp`（新）| Phase 4b driver：`attn-fast-check`（CPU fp32 前 8 rows + finite）、`attn-fast-bench`；`P4B_IMPL=omni|v1`、`P4B_S`、`P4B_ITERS`、`P4B_DUMP`；dump `in_attn_qkv.bf16`/`out_attn.bf16` 給 `torch_ref_p4b.py` 做整份對照。link `-ldl`。|
| `xpu/phase4/p4b_results.log`（新）| Phase 4b 量測原始記錄（本節數字依據）。|
| `xpu/phase4/torch_ref_p4b.py`、`xpu/phase4/torch_sdpa_bench.py`（新）| torch SDPA fp32 對照 / torch SDPA 基準（owner venv 唯讀）。|
| `xpu/phase4/build_p4b.sh`（新）| 建置（`icpx -fsycl -O3 -std=c++20 -I src src/p4b_bench.cpp -o build_p4b -ldl`）。|

B70 工作目錄：`/tmp/xuan-xpu-p4b/`（新；build_p4b、probe）、`/tmp/xuan-xpu-p3/`（real 資料 + build_p3 重建，同 Phase 3/4）。
建置指令：
```bash
source /opt/intel/oneapi/setvars.sh
# p4b (standalone attention bench/check)
cd /tmp/xuan-xpu-p4b && icpx -fsycl -O3 -std=c++20 -I src src/p4b_bench.cpp -o build_p4b -ldl
# p3 (block path with P3_ATTN=omni): 同 Phase 3 build 指令，加 -ldl
cd /tmp/xuan-xpu-p3 && DD=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++20 -I src src/p3_bench.cpp -o build_p3 -I $DD/include -L $DD/lib -ldnnl -Wl,-rpath,$DD/lib -ldl
P3_ATTN=omni P3_STAGES=1 P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-bench
P3_ATTN=omni P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-check
```

### 11.1 omni sidecar 的 ABI / 語意（讀 owner venv 原始碼，Apache-2.0；**沒有抄程式碼，只讀介面**）

- C ABI（`lgrf_uni/sdp_kernels.cpp`）：`extern "C" void sdp_bf16io(void* Q, void* K, void* V, void* normAlpha, void* out, int q_len, int kv_len, int headQ, int headKv, void* sycl_queue_ptr)`。
- Layout: Q/K/V/out = bf16 **`[B, L, H, D]` 連續、B=1、D=128**（我們的 packed qkv 是 `[S, 3·H·D]` → 需 gather）。
- `normAlpha`: f32 `[H*D]`，epilogue 的 per-element output scale（omni wrapper 傳 ones；只有 V 很大時才做 V-scaling）。我們傳全 1。
- 內部 QK scale 是**硬編碼** `matMulQuantCoeff*log2e = 0.08838834764831844*log2e = log2(e)/√128` → 等於 H3 的 `1/√D`（D=128）乘 log2e；所以我們**強制** caller 的 scale == 1/√128（否則回 11）。softmax 用 exp2、bf16 QK→fp32 acc、P@V 用 **bf16 DPAS + bf16 accum**（比較不精確 → 這是 S=1024 relL2 ~9.9e-3 的原因之一）。
- kernel 結構（`single_kernels/flash.attn.b.mha128.bf16io.h`）：WG=16 threads、Q_GROUP=256 行 per WG、KV_TILE=64、2 個 subgroup…；`kv_len` 是**原始**長度用於 last-loop boundary mask（`softmaxPositions >= kvSeqLen`），但**mask 是 per-16-element group**（`select<16,0>(kk)` 取單一值對整組 16 個 element 判定）→ **只有 kvLen % 16 == 0 才 exact**；若 kvLen%16 != 0 會多 mask 掉最多 15 個有效 KV positions（實測 S=49 → relL2 0.157 vs S=48 → 3.3e-3；S=100 → 0.166 vs S=96 → 4.0e-3）。因此我們的 dispatch 對 `S%16!=0` fallback v1。
- `q_len` 不需 padding；`kv_len` 在 16 對齊時不需 padding。我們仍把 K/V buffer 配到 `ceil(S/64)*64` rows 並把 S 之後 rows 填 0（因為 kernel 的 2D block load 讀 64-row tile，會讀到 row > S；填 0 可避免 OOB garbage），且 `kv_len` 傳**原始 S**（不是 padded 長度）→ 超出 S 的 rows 被 boundary mask 正確排除（S%16==0 時）。
- `q_row_start > 0`：sidecar 沒有 q-start 概念；我們算全 S rows 後只 copy rows [q_row_start,S) 到 out（caller 語意：rows < q_row_start untouched）。
- **不修改 owner venv**：sidecar `.so` 與 headers 只用 `dlopen`/讀取；沒有 touch owner 的檔案（`stat` 過）。`sdp_fp16`/`sdp_fp16_fast` 也在同一個 `.so`（fp16 I/O，H3 是 bf16，用 `sdp_bf16io`）。

### 11.2 為什麼選 omni sidecar（quick prototype 評比）

| 路線 | 實測結果 | 結論 |
|---|---|---|
| (1) omni lgrf_sdp sidecar + 自寫 gather（本節）| 0.657 ms @S=1024（含 gather；sidecar ~0.31 ms）；block 4.6–5.2 ms | **採用**：最快且已可接 block |
| (1b) 同上但直接 ctypes（Phase 4 §3.4）| 0.31 ms @S=1024；layout [B,L,H,D] | 參考（同一 artifact，但 python 呼叫；我們用 C++ dlopen）|
| (2) 自家 v1 joint_matrix（Phase 4）| 52.5 ms @S=1024；block 60.3 ms | 正確但太慢；作為 S%16!=0 的 fallback |
| (2b) 自家 v2 32x64x32 | 148.7 ms；multi-tile NaN | 不採用 |
| (3) torch SDPA bridge | 0.326 ms @S=1024；但需 torch/venv、要 python bridge | 未採用（可用作 fallback；比 omni 慢一點、依賴更重）；詳細見 §12 |
| oneDNN SDPA | 2026.1.1 無 SDPA primitive | 不適用 |
| oneDNN batched matmul 拼 attention | 未實作（中間 S×S f32 矩陣大：56×1024²×4 = 235 MB；且不是 flash）；不建議 | — |

### 11.3 別做的嘗試/小發現

- 第一次 bridge（每個 call 都 malloc/fill）0.90 ms @S=1024；改成 **persistent scratch + vectorized 8×bf16 gather/out-copy** 後 0.657 ms（gather 0.233 → ~0.1 ms，out copy 0.099 → ~0.04 ms）。
- sidecar 的 kernel call 本身在我們的 C++ bench（call+`q.wait()`）量到 0.61–0.68 ms @S=1024，比 ctypes probe 的 0.31 ms 慢；原因主要是**單次呼叫的 host 排隊/sync 成本**：back-to-back 連呼 3 次除以 3 是 0.52 ms；只量 kernel 的 sidecar 本體在 ctypes 迴圈（不逐次 sync）是 0.31 ms。我們的 block-bench stage 量（synchronous per-call）是 0.529 ms —— 對外報的 **block 時間 (4.6–5.2 ms) 是用同一量法（median of synchronous 7 次）**，和 Phase 3 的 54.6 ms 可比。
- 非 16 倍數 S 的 detect 實驗（S=40/49/50/56/60/62/63/65/66/72/97/99/100/101/110/120）都是 ~1e-1 級的錯誤，S=48/96/128/192/256 都是 ~3–6e-3 → 歸因於 omni 的 per-16 mask（上面的 §11.1）。
- 一次 `attn-check` 的 CPU segfault（build_p3，21:18 的 Phase 4 run）在 Phase 4b 沒重現；不影響本節結果。

---

## 12. torch SDPA bridge（interim fallback，僅記錄；未接進 block）

- 量測（owner venv，XPU bf16）：S=64 0.0231 ms、S=1024 0.3259 ms、S=4096 4.367 ms、S=21504 121.54 ms（`xpu/phase4/torch_sdpa_bench.py`）。torch SDPA 的 XPU 後端也是用 oneDNN/oneMKL 的 SDPA（內部是 flash/oneDNN）——**torch 2.15.0+xpu 在 B70 其實有 flash/SDPA 可用**，只是我們不用 python 在 block 路徑。
- 若要作 interim：要在 C++ block 路徑中用 python bridge（torch tensor from DLPack 或 copy），或把 SDPA 的 oneDNN/oneMKL 入口直接 call；成本 ~0.3 ms + host 開銷；但我們的 omni bridge 已 0.53 ms stage 且更輕（只要 libsycl + dlopen），故不採用。
- 備註：torch SDPA 的注意力語意 = H3（scale=1/√D、無 mask、雙向、bf16 I/O、f32 accum? torch XPU SDPA 是 bf16 in/out with fp32 accumulation? 一般而言是 fp32 accumulate）。若之後要最高精度，可拿 torch SDPA 的 fp32 參考（as in block-check）。

---

## 13. 正確性（Phase 4b，omni path）

| 測試 | relL2 | maxabs | 備註 |
|---|---|---|---|
| S=64 random qkv vs CPU fp32（first 8 rows） | **3.4732e-03** | 1.923e-03 | finite=1 |
| S=64 random vs torch SDPA fp32（整份） | **3.4977e-03** | 2.918e-03 | finite=True |
| S=1024 random qkv vs CPU fp32（first 8 rows） | **9.9481e-03** | 2.332e-03 | finite=1 |
| S=1024 random vs torch SDPA fp32（整份） | **9.8715e-03** | 2.784e-03 | finite=True |
| S=4096 random qkv vs CPU fp32（first 8 rows） | **1.9126e-02** | 1.857e-03 | finite=1 |
| S=96 / 128 / 192 / 256 random vs CPU fp32 | 3.98e-3 / 4.31e-3 / 5.00e-3 / 5.57e-3 | — | S%16==0 OK |
| S=48 vs CPU fp32 | 3.28e-3 | — | — |
| S%16!=0（40/49/50/56/60/62/63/65/66/72/97/99/100/101/110/120） | 1.5e-2 – 2.0e-1 | — | **omni sidecar 的 per-16 mask 限制 → p3 dispatch fallback v1** |
| **block-check S=64（P3_ATTN=omni）** | **3.3875e-02** | 1.922e+02 | Phase 3 naive 3.4568e-02；Phase 4 v1 3.4912e-02 |
| **block-check S=1024（P3_ATTN=omni）** | **3.5891e-02** | 1.983e+02 | Phase 3 naive 3.4860e-02；Phase 4 v1 3.5351e-02 |

註：omni bf16io 的 relL2（9.9e-3 @1024）比我們 v1（2.3e-3）高，因為 omni 用 **bf16 P@V DPAS + bf16 accumulator**（不是 f32 accumulation）跟 exp2 近似；但仍在 block 的量化噪聲量級內（block relL2 3.39e-2 / 3.59e-2 vs 3.46e-2 / 3.49e-2），與 naive 同級。若要更精確可改呼叫 `sdp_fp16`（fp16 I/O + f32 accum，但 H3 是 bf16 → 需 convert，未試）。**注意**：`p3_bench` `attn-check` 的 S=64 是 random qkv（`real/` 沒有 `b0_qkv_rope.bf16`）。

---

## 14. 效能（Phase 4b，B70，median）

### 14.1 Attention 單獨（p4b_bench `attn-fast-bench`，含 gather+out-copy；synchronous per-call）

| S | omni bridge（含 gather）| v1（16x16）| torch SDPA（參考）|
|---|---|---|---|
| 64 | **0.0410 ms** | 0.5391 ms | 0.0231 ms |
| 1024 | **0.6574 ms** | 52.55 ms | 0.326 ms |
| 4096 | **4.5235 ms** | — | 4.367 ms |
| 21504 | **103.35 ms** | — | 121.54 ms |

- 拆解（S=1024，`p4b_prof`）：gather 0.233 ms（vectorize 後 ~0.1 ms）、sidecar 本體 0.61–0.68 ms（single-call with wait；back-to-back/3 = 0.52 ms；ctypes 無 wait 0.31 ms）、out copy 0.099 ms（vectorize 後 ~0.04 ms）。
- 對比 peak：135 系… omni sidecar 在 S=21504 達 128 TOPS（4·H·S²·D FLOPs 的 128 TOPS）；torch SDPA 在那個長度是 121.5 ms（我們 bridge 更快因為不用多投 python/額外 copy）。S=4096 我們 4.52 vs torch 4.37（同級）。

### 14.2 完整單一 H3 block（`p3_bench block-bench`，真實 block-0 權重/輸入；`P3_STAGES=1` 各 stage median）

| 項目 | S=64（omni）| S=1024（omni）| S=1024（Phase 3 naive）|
|---|---|---|---|
| rmsnorm+mod+qkv GEMM | 0.2966 ms | 0.8122 ms | 0.8057 ms |
| qk rmsnorm+rope | 0.1010 ms | 0.8530 ms | 0.8330 ms |
| **dense attention (kernel)** | **0.0260 ms** | **0.5289 ms** | **50.61 ms** |
| attn_out quant+out_proj+res | 0.1188 ms | 0.4346 ms | 0.4354 ms |
| norm2+fc1 | 0.3234 ms | 1.0055 ms | 1.0056 ms |
| swiglu+fc2+res2 | 0.2215 ms | 0.9344 ms | 0.9277 ms |
| adaln (lookup+gemv+split) | 0.0321 ms | 0.0316 ms | 0.0320 ms |
| **block median** | **1.1216 ms** | **4.6146 ms**（另一輪 4.71/5.19 ms）| 54.6242 ms |

- **S=1024 block：4.61–5.19 ms（目標 <10 ms，達成；~4–5 ms 級）** — 相對 Phase 3 naive 54.6 ms 是 **~11×** 加速；相對 Phase 4 v1 60.3 ms 是 ~12×。
- S=64 block 1.12 ms（naive 1.33 ms，v1 1.38 ms）：attention stage 0.026 ms（naive 0.25 ms）。
- Stage 加總（S=1024）：0.812+0.853+0.529+0.435+1.006+0.934+0.032 = **4.60 ms**，與 block median 4.61 ms 一致（好）。
- 不含 attention 的 block（S=1024）~4.1 ms，與 Phase 3 的 ~4.0 ms 相同 → 現在 block 的瓶頸已轉到 GEMM/prologue/AdaLN（fc1 1.0 ms、qkv 0.81 ms、fc2 0.93 ms、qk rope 0.85 ms…），不是 attention。

### 14.3 穩定性

- 多次重跑 block-bench S=1024：4.61 / 4.71 / 5.19 ms 波動（±10%）；block-check S=64/S=1024 parity 逐位重現（3.3875e-2 / 3.5891e-2 數次相同）。
- 跑 S=21504 的 bench（103 ms × 3 iters + warmups ≈ 0.7 s GPU）後 GPU 回 idle（util 0%，568 MiB），owner 容器健康，**無 engine reset / 無 device fault**（本次 Phase 4b 全程沒有 reset；Phase 4 的 ccs reset 已是早前的事）。
- 就是說：omni sidecar 的 work-item/grid 是它自己內部（WG=16、grid=(headQ*groupV) 等）—— 我們沒有控制它的 grid；之前的 `>98304` work-item 教訓是關於*我們自己的* joint_matrix kernel；omni 在 1024/4096/21504 都跑得穩（多次重跑無 reset）。

---

## 15. 限制（Phase 4b）

- **依賴 owner venv 的 omni artifact**：路徑 `/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so`（`dlopen`），執行時需要它能被載入（同一個 B70、libsycl.9、owner venv 不變）。若 owner 更新 omni 或移掉 venv，bridge 會 fail（我們會 fallback v1 + 印警告）。**沒有修改 owner venv**（只讀）。
- **不是 standalone XPU-only kernel**：我們的是 bridge + gather；sidecar 是 omni_xpu_kernel 的 Apache-2.0 預編譯 ESIMD kernel（單一 .so；`lgrf_uni/sdp_kernels.cpp`、`single_kernels/flash.attn.b.mha128.bf16io.h` 原始碼在 owner venv 可讀，Apache-2.0）。若要把這個 kernel 成為「我們自己的」standalone，可以照它的 ESIMD 原碼（Apache-2.0 → 需保留授權標頭/NOTICE）重編一份放進我們 repo（會增加 build 依賴 ESIMD/`ext/intel/esimd` 與 `-fsycl` ESIMD）：本次**沒有**重寫/重編，只做 runtime 呼叫。授權標示見 §17。
- **只有 S % 16 == 0 才 exact**（omni bf16io 的 per-16 boundary mask；見 §11.1）。S=64/1024/4096/21504 都是 16 倍數（H3 常見 S=1344·… 也是 16 倍數）。**非 16 倍數**時 p3 dispatch **fallback v1**（正確，可能慢 ~0.57 TOPS）；或者之後可以把 S 補到 16 倍數並遮罩。
- **精度**：omni bf16io 的 relL2 ~9.9e-3（S=1024）比 v1 的 2.3e-3 差（bf16 P@V accumulator）。block parity 仍是 3.39e-2 / 3.59e-2（與 naive 同級；量化噪聲主導）。如果需要更精確，可試 `sdp_fp16`（fp16 I/O + f32 accum；H3 是 bf16 → 需 cast，未試）；或之後自家 kernel。
- **scale 固定 1/√128**：sidecar 內部 `matMulQuantCoeff` 是 0.088388 = 1/√128 的硬編碼；`launch_attn_omni` 檢查 caller scale == 1/√128（H3 D=128 就是），否則回 11（dispatch 會 fallback v1）。
- **q_row_start > 0**：我們算全 S rows 後只 copy rows [q_row_start, S)（比 xuan 的 qchunk 語意簡單，不是真 qchunk；S_kv 也 = S）。Phase 5+ 的 chunked attention 需要另外處理。
- **buffer 記憶體**：scratch 是 grow-only persistent（依 S 最大：S=21504 時 k/v 各 21504·7168·2 ≈ 308 MB ×2 + q 154 MB + out 154 MB ≈ 1 GB；在 B70 32GB 內 OK；跑完 process 結束就釋放）。
- **host overhead / single-call latency**：我們 bench 是 synchronous per-call；在 block 裡 attention stage 量到 0.53 ms（比 p4b bench 的 0.66 ms 快一點，可能因為 block 的 buffer 已在 L2/熱）。真實 throughput 不會低於此。
- **v1/v2 的舊限制仍在**：v1 仍是 S%16!=0 的 fallback；v2（32x64x32）multi-tile NaN 未解、未接進 block（保留在 repo 作實驗）。
- **本次沒有做 Spark、50 層 loop、TE/VAE**（Spark 公開資訊已寫在 Phase 4 §6；本階段任務明確說不用再做）。

---

## 16. 下一步

1. **把 omni sidecar 變成真正的 standalone（可選）**：把 `lgrf_uni/sdp_kernels.cpp` + `single_kernels/flash.attn.b.mha128.bf16io.h` 的原碼（Apache-2.0，保留 headers/NOTICE）用 `icpx -fsycl` 編成我們的 `.so`/object，去 `dlopen` 依賴；或改寫成我們的 CI pipeline 可重建的 build step。先確認 license 標示與 build 可行（ESIMD 需要 `-fsycl -fno-sycl-device-code-split-esimd` 等旗標，見 omni 原 code 的 note）。
2. **非 16 倍數 S**：在 bridge 裡做「補到 16 倍數 + score mask」的包裝，或在 H3 路徑上保證 S 是 16 倍數；或在 kernel 裡改 mask（需重編 sidecar 原碼）。
3. **Phase 5+ 原方向**：50 層 DiT loop / AdaLN tables 只算一次 / tiled_a / GEMM 內 fused gated residual / chunked attention / Spark（xuan 風格 + 官方 Reblock/Reweight 第二階段）/ TE (Qwen3-VL) / video+audio VAE / codecs / 排程與 conditioning / 端到端影片。現在 block S=1024 4.6 ms 的瓶頸是 GEMM/prologue，下一步是把 50 層 loop 與記憶體規劃接起來（attention 已不再主導）。
4. **不要把 omni artifact 路徑寫死在別的地方**：`omni_default_path()` 是寫死的 owner venv 路徑；若要 port 到其他機器，需提供 `omni_sdp_load(path)` 呼叫或環境變數（目前 `omni_sdp_load(const char*)` 已可指定；dispatch 傳 nullptr 用預設）。可以之後加 env var `XPU_OMNI_SDP_PATH`（尚未加）。

---

## 17. 授權標示（Phase 4b）

- `xpu/src/attn_omni_bridge.cpp`、`xpu/src/p4b_bench.cpp`、`xpu/src/attn_dense_fast*.cpp`：**原創 Apache-2.0**（xuan-xpu-port）。gather/out-copy kernels、scratch cache、scale 檢查、dispatch、p4b driver 都是原創。
- **omni_xpu_kernel（Apache-2.0）**：其 `lgrf_uni/lgrf_sdp.cpython-312-x86_64-linux-gnu.so` 是 owner venv 的**預編譯 artifact**，我們以 `dlopen` 在 runtime 呼叫（沒有複製、沒有 re-license）。我們讀過其 `sdp_kernels.cpp`、`single_kernels/flash.attn.b.mha128.bf16io.h`、`csrc/sdp.cpp` 只為了確認 ABI/語意（Apache-2.0 允許；此為事實介面/規格，不是轉載程式碼）。若未來要把其 ESIMD kernel 原碼重編進我們 repo，會保留 Apache-2.0 授權標頭與 NOTICE（omni 的 LICENSE 在 owner venv 的 omni_xpu_kernel 目錄）。
- **xuan（Apache-2.0）** 語意參考同 Phase 4（packed qkv、scale=1/√D、無 mask、f32 累加、bf16 in/out）。
- **torch SDPA（BSD-3-Clause，torch）** 只做量測/參考（owner venv 唯讀）；`xpu/phase4/torch_ref*.py` 是原創。
- B70 owner venv 的 omni artifact 未被修改（只讀/載入）；owner 容器（open-webui、artex、juice-shop）未停/重啟；沒有改 owner 任何檔案；沒有 git commit。

---

## 18. 檔案清單（Phase 4b 新增/修改）

| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/src/attn_omni_bridge.cpp`（omni sidecar bridge + vectorized gather/copy + scratch cache）|
| 修改 | `xpu/src/p3_bench.cpp`（`P3_ATTN=omni` + fallback v1 for S%16!=0；include bridge）|
| 新增 | `xpu/src/p4b_bench.cpp`（Phase 4b attention check/bench driver；`-ldl`）|
| 新增 | `xpu/phase4/p4b_results.log`、`xpu/phase4/build_p4b.sh`、`xpu/phase4/torch_ref_p4b.py`、`xpu/phase4/torch_sdpa_bench.py` |
| 新增 | `XPU_PORT_PHASE4.md` 本節（Phase 4b；§10–§18）|
| B70 only | `/tmp/xuan-xpu-p4b/`（src、build_p4b、probes、dumps）、`/tmp/xuan-xpu-p3/`（real 資料 + build_p3 重建）；跑完無殘留 process，GPU idle |
