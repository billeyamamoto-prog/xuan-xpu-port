# XPU 第三階段：單一完整 H3 Block（AdaLN、fused ConvRot prologues、dense attention）

日期：2026-12-21 · 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`（第一階段）、`XPU_PORT_PHASE2.md`（第二階段）、`docs/PORTING_XPU.md`。
本文件所有數字皆在同一天、同一張 B70（Arc Pro B70 32GB）量測，且**標明 fusion/精度差異**。

---

## 0. 摘要（TL;DR）

本階段把第二階段缺的 H3 block 元件補齊，並把**單一完整 H3 block** 在 XPU 上跑通、與 fp32
參考做 parity（真實 block-0 權重）：

| 項目 | 狀態 | 正確性（B70 實測） | 效能（B70 實測） |
|---|---|---|---|
| **AdaLN（curve-form）** | 已實作 | curve lookup+GEMV relL2 **7.3e-8** vs fp64 ref；split6 與 raw 逐位一致 | M=2：**0.034–0.05 ms**（curve+GEMV+split） |
| **Fused RMSNorm+mod+ConvRot quant**（G=256） | 已實作（ESIMD fused prologue） | **0 differing** vs CPU reference（S=8,K=1024；實 block K=5376 的 kernel 輸出與 torch ConvRot 對照 corr 0.99997） | S=1024: **0.098–0.123 ms**；S=21504: **0.86–0.88 ms**（~400 GB/s） |
| **Fused SwiGLU+ConvRot quant**（G=256） | 已實作 | **0 differing**（K=1024）；**1/28672**（K=14336，RNE 邊界） | S=1024: **0.22–0.26 ms**；S=21504: **3.41–3.42 ms**（361 GB/s） |
| **SiLU+ConvRot quant（G=64，AdaLN t-embedding 路徑）** | 已實作 | 0/1024 differing | S=21504: 0.96 ms |
| **Dense bf16 attention** | XPU SYCL kernel（原創，naive/parity 版） | vs CPU fp32 ref relL2 **1.02e-3**（S=64 隨機）；對真實 block qkv 的 torch SDPA 對照：S=64 1.5e-2、S=1024 1.45e-2（與 qkv relL2 1.6e-2 同量級，量化噪聲主導） | **S=64: ~0.25 ms；S=1024: ~50.5 ms（0.3 TOPS）— 這個 kernel 很慢，是效能瓶頸**；torch SDPA（XPU）對照：S=64 0.021 ms、S=1024 0.36 ms；torch SDPA（XPU fp32）：S=64 0.044 ms、S=1024 2.7 ms |
| **完整單一 H3 block** | 已接起來 | S=64: **relL2 3.46e-2**；S=1024: **relL2 3.49e-2** vs fp32 參考（量化噪聲量級，與 phase2 MLP-only 2.36e-2 同量級） | S=64: **1.33 ms**；S=1024: **54.6 ms**（其中 attention kernel 50.6 ms） |
| **Spark 稀疏 attention** | 只做調研（未 port） | — | — |

**一句話**：block 的 AdaLN、fused prologues、GEMM、QK RoPE、gated residual 都已 XPU 化且數值正確；
**dense attention 有正確的 XPU kernel 但效能只有 torch SDPA(XPU) 的 ~1/140（S=1024）**，
是下一步必須處理的（或用 oneDNN/omni/自寫 flash kernel 取代）；Spark 尚未 port。

---

## 1. 環境與建置

| 項目 | 值 |
|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics 32GB（BMG G31） |
| oneAPI | DPC++ 2026.2.1；dnnl 2026.1.1（`/opt/intel/oneapi/dnnl/2026.1`，`libdnnl.so.3`） |
| 編譯 | `icpx -fsycl -O3 -std=c++20 -I src src/p3_bench.cpp -o build_p3 -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib` |
| 對照 | `/home/imbelliz/h3-intel/.venv-xpu`（torch 2.15.0+xpu；只讀，未修改） |
| 建置腳本 | `xpu/phase3/build_p3.sh` |
| B70 工作目錄 | `/tmp/xuan-xpu-p3`（程式、`real/`、`real1024/`、log；跑完可刪） |
| 模型 | `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` |

> 註：B70 在本次工作期間 **重開機過一次**（GPU 驅動對部分大 kernel 異常時機器的 xpu 狀態會卡住；
> 重開機後 `/tmp/xuan-xpu-p3` 內容需重建，已用 repo 的 `xpu/src` + `xpu/phase3/make_p3_real.py` 重建）。
> B70 現在開機、GPU idle；owner 容器（open-webui、artex、juice-shop）未被停過。

### 重現指令（B70）

```bash
# 1) 準備工作目錄：把 repo 的 xpu/src 與 xpu/phase3 放到 /tmp/xuan-xpu-p3
export P3_DIR=/tmp/xuan-xpu-p3/real
# 2) 產生真實 block-0 參考資料（owner 的 venv；read-only）
P3_DIR=$P3_DIR P3_S=64   /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase3/make_p3_real.py
P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase3/make_p3_real.py
# 3) 建置
source /opt/intel/oneapi/setvars.sh
DD=/opt/intel/oneapi/dnnl/2026.1
icpx -fsycl -O3 -std=c++20 -I src src/p3_bench.cpp -o build_p3 -I $DD/include -L $DD/lib -ldnnl -Wl,-rpath,$DD/lib
# 4) 檢查與量測
./build_p3 adaln-check      && ./build_p3 adaln-bench
./build_p3 prologue-check   && ./build_p3 prologue-bench
./build_p3 attn-check       && ./build_p3 attn-bench
P3_DIR=$P3_DIR          P3_S=64   ./build_p3 block-check
P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-check
P3_STAGES=1 P3_DIR=$P3_DIR          P3_S=64   ./build_p3 block-bench
P3_STAGES=1 P3_DIR=/tmp/xuan-xpu-p3/real1024 P3_S=1024 ./build_p3 block-bench
# 完整 log: xpu/phase3/p3_results.log
```

---

## 2. 本階段新增/修改檔案（全部 Apache-2.0 原創）

| 檔案 | 說明 |
|---|---|
| `xpu/src/adaln_xpu.cpp` | AdaLN：curve table 查表內插 (`adaln_curve_lookup`)、F16 K=8 小 GEMV (`adaln_linear_f16`)、6 路 split (`adaln_split6`)；API `launch_adaln_curve(t_vals, M, table, grid, KD, w, b, raw_out, mod6_out, hidden, q)` |
| `xpu/src/fused_prologue_esimd.cpp` | ESIMD fused prologue：`launch_fused_rmsnorm_mod_convrot_quant_i8`（MODE 2，G=256/64）、`launch_fused_swiglu_convrot_quant_i8`（MODE 1）、`launch_convrot_quant_i8_fused`（MODE 3=SiLU、MODE 0=plain，G=256/64） |
| `xpu/src/attn_dense_sycl.cpp` | Dense bf16 attention（SYCL，naive online-softmax；語意 = xuan `launch_attn_dense_wmma`：Q/K/V 由 packed qkv [S,3·H·D] 讀取，scale=1/√D，無 mask，f32 累加、bf16 in/out）；`launch_attn_dense_wmma(qkv, out, S, H, D, scale, q_row_start, q)` |
| `xpu/src/attn_flash_sycl.cpp` | Flash-style dense attention v4（subgroup 32 lanes/row，SLM tile BK=32；語意同上）。**數值尚未獨立驗證**（本階段未與 torch SDPA 對照），列為下一步 |
| `xpu/src/p3_bench.cpp` | 第三階段 driver：`adaln-check` / `adaln-bench` / `prologue-check` / `prologue-bench` / `attn-check` / `attn-bench` / `block-check` / `block-fp32` / `block-bench`（`P3_STAGES=1` 加印各 stage 時間）；含 QK RMSNorm+split-half RoPE in-place kernel、gated residual kernel、逐 stage dump |
| `xpu/phase3/make_p3_real.py` | 從真實 checkpoint 抽 block-0 權重（ConvRot rotated int8 + scale + fp32 dequant）、`adaln_t_table`/f16 adaln 權重、x、cos/sin、segments；計算 torch fp32 full-block 參考 `b0_ref_out.f32` |
| `xpu/phase3/build_p3.sh` | 建置腳本 |
| `xpu/phase3/p3_results.log` | 本報告的原始量測 log |

**授權標示**：
- xuan（`h3_adaln_precompute.*`、`h3_adaln_split.hip`、`convrot_quant.hip`、`attn_dense_wmma.hip`、
  `h3_block.*`）為 Apache-2.0：本階段是**依語意重寫的原創 SYCL/ESIMD**（沒有複製 xuan 的 HIP/gfx1201 內聯彙編；
  沿用其數學契約：radix-4 FWHT + 1/√G、rowwise absmax/127、rintf→clamp[-127,127]、shift/scale/gate 6 路 layout、
  attention 的 packed-qkv 與 scale 語意）。
- ComfyUI `comfy/ldm/minimax/model.py` 的 curve-form AdaLN 公式（`adaln_t_table` lerp、view+chunk(6)）只用來確認
  **checkpoint 的格式語意**（GPL-3.0，未複製程式碼）。
- `omni_xpu_kernel`（Apache-2.0）：本階段**未直接改編其程式碼**；其 `csrc/adaln.cpp`、`h3_silu_mul.cpp`、
  `kitchen_int8.cpp`、`sdp.cpp` 只作為 API/行為對照。omni 的 SDP 在 B70 這台 venv 上因
  `_ZN3c1015report_overflowEPKc` 符號缺失而無法呼叫（phase 2 已記），本階段沒能用它做對照。
- 本階段沒有複製任何未授權程式碼。

---

## 3. AdaLN（curve-form checkpoint）

### 3.1 checkpoint 格式的發現（重要）

真實 checkpoint `minimax_h3_ref2va_pruned_int8_convrot.safetensors` 是 **curve-form（pruned AdaLN）**：

| 張量 | dtype / shape | 意義 |
|---|---|---|
| `adaln_t_table` | F32 [1025, 8] | time-embedding curve basis grid |
| `blocks.L.adaln_proj.linear.weight` | **F16 [96768, 8]** | K=8（不是 xuan unpruned 的 INT8 ConvRot K=2688/G=64） |
| `blocks.L.adaln_proj.linear.bias` | F16 [96768] | |
| `final_layer.adaln_proj.linear.weight/bias` | F16 [10752,8]/[10752] | |

也就是：
- **xuan 的 unpruned INT8 ConvRot AdaLN（K=2688，G=64）不適用這顆 checkpoint**；這裡 `adaln_proj` 是一個
  M×96768×8 的 F16 GEMV（M = unique timesteps）。
- ComfyUI 的 curve-form 語意（`use_adaln_curves=True`）：`t_emb = lerp(table[i0], table[i0+1], frac)`，
  `i0 = floor(clamp(t,0,1)*1024)` clamp 到 ≤1023；`adaln_proj.linear(t_emb)`，**不做 SiLU**
  （`apply_silu = not use_adaln_curves`）；輸出 view 成 `[M*3, 6*hidden]` 再 `chunk(6, dim=-1)`：
  `[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]`，mod row = `m*3 + tag`
  （tag：0 video、1 text、2 audio；與 xuan/oracle 的 tag map 一致）。
- xuan 的 `h3_adaln_precompute.cpp` 在此檔走的是 pruned path（`adaln_is_pruned=true`，
  `launch_pruned_adaln_linear_bf16`：SiLU(t_emb) 後 BF16/F16/F32 linear + `launch_split_adaln_6_bf16`）；
  但 xuan 的 pruned 路徑假設 `t_emb` 由 TimeEmbedder 得來，沒有實作 ComfyUI curve-form 的 table lerp
  （xuan `h3_config` 只把 `adaln_t_table` 當 pruned flag）。本階段依 ComfyUI 語意補上 curve lerp。

### 3.2 XPU 實作

三步，各一個 kernel（M 很小）：
1. `adaln_curve_lookup(t[M], table[grid,KD], t_emb[M,KD])`：clamp、`pos=t* (grid-1)`、`i0=floor`、lerp。
2. `adaln_linear_f16`：out[m,n] = bias[n] + Σ_k t_emb[m,k]·W[n,k]（F16→F32 在 kernel 內轉換；W、bias 是 f16）。
3. `adaln_split6(raw[M*3, 6*H], out6[6] each [M*3,H])`：chunk c 的第 r 列 = raw[r*6+c, :]；輸出成 6 個
   `[mod_rows, hidden]` bf16 表（`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`）。

行查表（mod row）：`mod_row[token]` 由 segments `(start, stop, mod_row)` 展成 per-row int32；-1 = no modulation
（xuan `find_segment_mod_row` 的語意；fused prologue 支援 `mr>=0` 才套 shift/scale）。

### 3.3 正確性與效能

- `adaln-check`：curve lookup + linear（f32 out）vs fp64 CPU 參考 **relL2 7.26e-8，maxabs 4.8e-7**；
  split6 → bf16 tables vs raw 逐位 **relL2 0**。
- `adaln-bench` M=2：**0.034–0.05 ms**（curve+GEMV+split 三個 kernel）。
- 值得一提的 kernel 地雷（實測）：把三步合成「一個 kernel 一次 launch 193536 work-items（>98304）」時，
  B70 會出現**間歇性輸出垃圾/NaN 或 device fault**（重開機後仍可重現；同樣的 kernel 在 ≤98304工作項時正常；
  分成三個小 kernel 也正常）。本階段採用「三個小 kernel」的可靠路徑；`>98304 work-item` 的異常列為
  B70/driver 限制（誠實記錄，未完全定位原因）。
- 另一雷：`M*N` 的 raw buffer 若配太小（只配 N）會被 `adaln_linear_f16` 越界寫入，踩爛後續 buffer（曾造成
  cos/sin 表被污染）。driver 已修正為 `2*N` float；報告此坑以提醒後續移植者。

---

## 4. Fused ConvRot prologues（ESIMD）

### 4.1 語意（同 xuan `convrot_quant.hip`）

- `MODE 2` = RMSNorm + modulation + ConvRot → INT8（xuan `launch_fused_rmsnorm_mod_convrot_quant_i8`）：
  `rstd = rsqrt(mean(x^2)+eps)`；`h = (x*rstd)*norm_w`；`h = h*(1+scale_table[mr]) + shift_table[mr]`；
  每 256（或 64）元素一組做 radix-4 FWHT × 1/√G；row absmax → `scale = max(absmax/127, 1e-30)`；
  `q = clamp(rint(v/scale), -127, 127)`（RNE）。
- `MODE 1` = SwiGLU + ConvRot → INT8（`launch_fused_swiglu_convrot_quant_i8`）：fc1 是 `[S, 2*K]`，
  gate=前 K 欄、up=後 K 欄；`v = silu(bf16(gate)) * bf16(up)`；之後同上。
- `MODE 3` = SiLU + ConvRot（AdaLN t-embedding 路徑，`apply_silu=true`）；`MODE 0` = plain ConvRot（attn_out→out_proj）。
- 本實作格式：輸入 bf16 [S,K] row-major → 輸出 **plain** row-major i8 [S,K] + scale[S]；
  xuan 的 **tiled_a 128×64 layout 本階段仍沒有實作**（與 phase 2 相同；使用 oneDNN 的 plain layout）。

### 4.2 實作與差異

原創 SYCL/ESIMD（`fused_prologue_esimd.cpp`）：每個 work-group 一行（WG=8 ESIMD work-item，每個 work-item 擁有
一個 GS-wide group 的 `simd<float,GS>`；K=5376 → 21 groups ÷ 8 = 3 rounds）。RMSNorm 的 sum-of-squares 與 row
absmax 都是 WG 內 SLM（`local_accessor`）reduce + `group_barrier`；旋轉後的 group 放在寄存器，**只轉一次**；
row absmax 後由同一份寄存器量化 → 比 phase 2 的 2-pass 省一次讀取+旋轉。

| 測試 | 結果 |
|---|---|
| rmsnorm+mod+convrot（S=8,K=1024,G=256） | **0 differing / 8192**；scale max rel err 1.2e-7 |
| swiglu+convrot（S=1024,K=1024,G=256） | **0 differing / 8192**；scale max rel err 2.1e-7 |
| swiglu+convrot big（S=2,K=14336,G=256，真實 FFN 寬度） | **1 differing / 28672**（RNE 邊界）；scale max rel err 9.3e-8 |
| silu+convrot（S=4,K=256,G=64） | 0 differing / 1024 |
| 真實 block 路徑對照（XPU prologue 的 h1 量化輸出 vs torch ConvRot(h1_ref)） | corr 0.99997；scale 逐列相符；norms 相符 → 只是量化噪聲 |

### 4.3 效能（B70，median，單 kernel，含讀取/輸出）

| 形狀 | S=64 | S=1024 | S=21504 |
|---|---|---|---|
| rmsnorm+mod+convrot [S,5376] G256 | 0.025 ms | 0.098–0.123 ms（134–168 GB/s） | **0.86–0.88 ms（~394–404 GB/s）** |
| swiglu+convrot [S,14336] G256 | 0.035 ms | 0.218–0.257 ms（229–269 GB/s） | **3.41–3.42 ms（~361 GB/s）** |
| silu+convrot [S,5376] G64 | 0.029 ms | 0.094–0.123 ms | 0.956 ms |
| convrot [S,7168] G256 | 0.025 ms | 0.105–0.127 ms | 0.942 ms（491 GB/s） |

對照 phase 2：純 ConvRot quant（ESIMD 2-pass，不含 RMSNorm/mod/SwiGLU）S=21504,K=5376 為 1.29 ms /
M=1024 0.174 ms — 本階段的 fused 版本在相同 K 上**包含** RMSNorm+mod 仍只 ~0.86 ms（因為只轉一次），
S=1024 也更快（0.098 vs 0.174 ms）。不同 fusion 內容，不直接宣稱勝負，但 fusion 有效而且數值逐位一致。

---

## 5. Dense attention（bf16）

### 5.1 語意與實作

- xuan `launch_attn_dense_wmma` 的語意：對每個 head h、query row q：
  `o[q,h,:] = softmax_t(scale·q[q,h,:]·k[t,h,:]) @ v[t,h,:]`，Q/K/V 從 packed qkv `[S,3·H·D]` 讀（row stride
  3·H·D；Q at 0、K at inner、V at 2·inner），output `[S, H·D]` 連續 bf16；`scale = 1/√D`；沒有 mask/causal
  （H3 dense attention 是雙向、含 text prefix）。
- XPU 實作（`attn_dense_sycl.cpp`，原創 SYCL）：work-group per (head, query block BQ=2/4)，thread
  per (q,d)，KV tile BK=32 staged 到 SLM，scores 由 thread tid<tn 計算寫 SLM，online softmax（f32；p@V f32 累加），
  最後輸出 bf16。xuan 的 RDNA4 版本用 WMMA + FP8 E4M3 打包機率；本版保 f32（精度較高、fusion 不同）。
- 另一版 flash-style（`attn_flash_sycl.cpp`，subgroup 32 lanes/row，SLM BK=32 tile）在早先測試中
  S=1024 比 naive 慢很多（~70.9 ms vs 50.5 ms@S=1024；v4 後 ~51 ms），**數值尚未驗證**，本階段不採用。
- 另有 2 個早期變體（每 work-item 一個 `simd<D>`）：S=64 3.15 ms、S=1024 890 ms（1–2 個 ESIMD item 序列化整行），
  放棄。

### 5.2 正確性

| 測試 | 結果 |
|---|---|
| XPU dense kernel vs CPU fp32 ref（S=64，H=56，D=128，隨機 qkv） | **relL2 1.02e-3**，maxabs 3.1e-2（bf16 I/O 精度） |
| XPU dense kernel（在 XPU qkv 上）vs torch SDPA（在 torch qkv 上），真實 block S=64 | 1.51e-2（qkv 本身 relL2 1.52e-2；由 qkv 噪聲主導） |
| 同上，S=1024 | 1.45e-2（qkv relL2 1.63e-2） |
| torch SDPA(XPU) bf16 vs fp32 CPU ref | S=64 2.11e-3；S=1024 2.24e-3 |

### 5.3 效能（B70 medians）

| attention 實作 | S=64 | S=1024 | 備註 |
|---|---|---|---|
| **本階段 XPU SYCL kernel（naive）** | **0.25 ms** | **50.5 ms**（0.3 TOPS） | 正確但很慢；per-(q,d) 冗餘使 ALU 飽和 |
| torch SDPA（XPU，bf16） | 0.021 ms | 0.36 ms | 對照 |
| torch SDPA（XPU，fp32） | 0.044 ms | 2.72 ms | 對照 |
| omni_xpu_kernel SDP（lgrf ESIMD flash） | 無法呼叫（venv 符號缺失） | 同左 | 只在 phase 2 記錄過 |

**結論**：dense attention 已有正確的 XPU kernel，但**效能是 block 的瓶頸**（S=1024 佔 50.6/54.6 ms）。
下一步首選：把 attention 換成 (a) oneDNN 的 SDPA/attention primitive、(b) 自寫 XMX/DPAS flash kernel、
或 (c) 暫用 torch SDPA(XPU)（0.36 ms @S=1024）。若用 torch SDPA 換掉 attention，block 其餘部分
S=1024 只需 **~4.0 ms**（54.6−50.6）。

---

## 6. 完整單一 H3 block（真實 block-0）

### 6.1 路徑（`block-check`，int8 ConvRot 路徑）

```
AdaLN（curve lookup → f16 GEMV → split6 → 6 張 [6,H] 表）
  ↓
x → fused RMSNorm(norm1)+mod(shift_msa,scale_msa)+ConvRot(G256) → oneDNN scaled INT8 GEMM(Wqkv_rot) → bf16 qkv [S,21504]
  ↓ QK RMSNorm + split-half RoPE（in-place on packed qkv；q_norm_w/k_norm_w；rot_dim=96）
  ↓ dense attention（XPU SYCL kernel）→ attn [S,7168] bf16
  ↓ ConvRot quant(attn) → GEMM(Wo_rot) → delta → x += delta·gate_msa[mod_row]（gated residual）
  ↓ fused RMSNorm(norm2)+mod(shift_mlp,scale_mlp)+ConvRot → GEMM(Wfc1_rot) → fc1 [S,28672]
  ↓ fused SwiGLU+ConvRot → GEMM(Wfc2_rot) → delta → x += delta·gate_mlp[mod_row]
```
用到的權重（真實 checkpoint `blocks.0.*`，ConvRot rotated：把 dequant 的 W 旋轉 W@H^T 再 rowwise int8 quant，
`xpu/phase3/make_p3_real.py`）：qkv [21504,5376]、out [5376,7168]、fc1 [28672,5376]、fc2 [5376,14336]；
norm1/norm2/q_norm/k_norm；adaln f16 權重；cos/sin [S,48]；segments 展成 mod_row。

> **注意**：本階段的 `hidden=5376, heads=56, dim=128, ffn=14336, rot_dim=96`，checkpoint 是
> `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（pruned/curve-form）。xuan 的 tiled_a layout、
> fused gated residual in GEMM、Spark 都**沒有** port/納入這條路徑（gated residual 是獨立 SYCL kernel）。

### 6.2 Parity（vs fp32 參考）

參考（`make_p3_real.py`）：把 checkpoint 的 int8 權重 dequant 成 fp32（unrotated basis）→ fp32 torch
full-block（RMSNorm fp32、mod、QK RMSNorm+RoPE fp32、torch SDPA fp32、gated residual fp32）。
測試資料：x bf16 [S,5376] 隨機（std 0.6），segments `(0,8,1),(8,S/2,0),(S/2,S,3)`（text/video/video；
mod_row 含第二個 time 的 tag 0），rope 用 pos 向量（t=0.07·idx 等）；兩個 unique_t。

| 測試 | S=64 | S=1024 |
|---|---|---|
| **完整 XPU block（int8 ConvRot 路徑）vs fp32 ref** | **relL2 3.46e-2**，maxabs 188 | **relL2 3.49e-2**，maxabs 193 |
| （參考）phase 2 MLP-only block-0 | 2.36e-2 | 2.36e-2 |
| （診斷）fp32-dequant 權重+fp32 GEMM 管線（其餘 XPU kernels） | 4.67e-2 | — |

- 3.46e-2 的 breakdown（與參考逐 stage 對照，全部是量化噪聲量級）：
  qkv（含 prologue+GEMM）relL2 **1.5e-2**；k/v 同量級；attention 後（vs torch attn on torch qkv）
  **~2.1e-2 @S=64**；x1（attn residual 後）**2.9e-2**；fc1 **2.1e-2**；swiglu quant 後 vs torch
  ConvRot(h) **7/917504 元素 differ**、corr 1.0；x2 最終 **3.46e-2**。→ 誤差由 int8 量化主導，不是 kernel bug。
- 註：`make_p3_real.py` 的 fp32 參考最初曾把 norm2 的 shift/scale 誤用 norm1 的 chunk（0,1）而非
  (3,4)；已修正（改為 norm1→(0,1)、norm2→(3,4)）後重算 `b0_ref_out.f32`，才有上面數字。
  該 bug 只影響參考，不影響 XPU path。
- 診斷用 `block-fp32`（fp32 權重+fp32 GEMM 的 GEMM 用一個很慢的 naive fp32 kernel）4.67e-2 比 int8 還大，
  主要來自 GEMM bf16 進出與 naive fp32 GEMM 的舍入；僅用來確認「除 GEMM/量化外的階段都對」。

### 6.3 效能（B70，median；含所有 kernel 與 oneDNN primitive cache hit）

| Stage | S=64 | S=1024 |
|---|---|---|
| rmsnorm+mod+qkv GEMM | 0.296 ms | 0.806 ms |
| QK rmsnorm+rope | 0.102 ms | 0.833 ms |
| **dense attention（XPU kernel）** | **0.248 ms** | **50.61 ms** |
| attn_out quant + out_proj + res1 | 0.120 ms | 0.435 ms |
| norm2 + fc1 | 0.321 ms | 1.006 ms |
| swiglu + fc2 + res2 | 0.219 ms | 0.928 ms |
| adaln（lookup+gemv+split） | 0.032 ms | 0.032 ms |
| **block 合計（run_block）** | **1.33 ms** | **54.6 ms** |
| 不含 attention 的 block（算術） | ~1.08 ms | ~4.0 ms |
| 參考：torch SDPA（XPU，bf16） | 0.021 ms | 0.36 ms |

（S=64 的 stage 相加 1.34 ms ≈ block 1.33 ms 合理；S=1024 stage 相加 54.65 ms ≈ 54.6 ms。）

**解讀**：
- 扣掉 attention kernel，其餘 H3 block 的 XPU 路徑 S=1024 是 **~4.0 ms**，S=64 是 **~1.1 ms**。
  phase 2 的 4 個 linear（含 quant）S=1024 是 4.27 ms；與這裡 4.0 ms 的數字一致（因為 block 的
  GEMM+quant 就是那些，加上 fused prologue 的節省）。
- attention kernel 是唯一讓 block 慢到 54.6 ms 的原因。換 torch SDPA（0.36 ms）或更好的 kernel，
  S=1024 block 可到 ~4.4 ms 級。

---

## 7. Spark（稀疏 attention）調研（未 port）

- xuan `attn_spark_wmma.hip`（994 行）：`topk_ratio` 稀疏 + pooled tail；gfx1201 WMMA、FP8 E4M3 packing、
  `permlane16`。語意入口 `launch_attn_spark_wmma(qkv, out, workspace, S, H, D, scale, topk_ratio, sink_kv0,
  sink_kv1, include_tail, stream, q_row_start)`（`include_tail=true` 在 H3 `forward_attn_mlp` 裡）。
- 本階段範圍允許只調研：**未 port**。block 路徑用 dense attention；xuan 的 chunked attention
  （`attn_dense_wmma_qchunk` 等）也未 port。
- 建議下一階段：(1) 先修 dense attention 的效能（oneDNN SDPA 或自寫 XMX flash kernel，一步就能把
  block 從 54.6 ms 拉到 ~4.4 ms）；(2) 再做 Spark：需要 top-k block indirection + pooled tail + FP8/bf16
  機率 packing 的 XPU 等價；(3) 評估 `S=21504` 實測 shape 的 chunked KV。

---

## 8. 限制、發現與提醒

1. **Attention kernel 效能是瓶頸**：naive per-(q,d) online-softmax SYCL kernel 只有 0.3 TOPS
   （S=1024 50.5 ms vs torch SDPA 0.36 ms）。正確性 OK（1.0e-3 vs fp32）。下一階段必須換掉。
2. **`>98304` work-item 的單一 kernel 在 B70 會偶發異常**（輸出垃圾/NaN 或 device fault / engine reset）；
   ≤98304 或拆成多個小 kernel 正常；同一天內重開機後仍可重現。本階段採用可靠的小 kernel 路徑
   （AdaLN 三步、prologue WG=8 但 grid = S*8 = 8192@S=1024 等）；需留意任何單一 launch 的 grid 大小。
3. **B70 重開機**：工作期間 GPU 發生 engine reset / xe CAT error（kernel timeout），之後機器被重開機
   （uptime 0），`/tmp/xuan-xpu-p3` 重建。owner 容器保持未動；B70 目前開機、GPU idle。
   所有重現步驟已文件化。
4. **無 tiled_a / fused gated residual**：與 phase 2 相同，activation 是 plain row-major；gated residual 是獨立
   SYCL kernel（`x = x + delta*gate[mod_row]`）。xuan 的 in-GEMM epilogue 效能優勢仍未被本階段涵蓋。
5. **AdaLN checkpoint 格式**：本 checkpoint 是 curve-form、F16 K=8；xuan 的 unpruned INT8 ConvRot AdaLN
   （K=2688，G=64）**不是**這顆 checkpoint 的路徑。要移植 xuan unpruned 34GB checkpoint 的 AdaLN，
   還需要 ConvRot(G=64) prologue（本階段 `MODE 3` 只做了 G=256/64 的 SiLU+ConvRot）與 oneDNN GEMV 的
   `M=3` 小 GEMM；未跑 unpruned 資料。
6. **omni_xpu_kernel SDP 無法在 venv 呼叫**（符號缺失，phase 2 已記）；本階段無 omni SDP 對照。
   `omni_xpu_kernel.int8_linear(convrot=True)` 仍可做為 linear 的對照（phase 2 已做）。
7. **`xpu/src/attn_flash_sycl.cpp`**（v4 subgroup flash kernel，S=1024 ~51 ms）正確性未驗證，目前不在 block 路徑；
   留作參考/下一步起點或可刪。
8. 本階段程式未編進 CMake（和 phase 2 一樣，用 `xpu/phase3/build_p3.sh` 手動編）；未 commit。

---

## 9. 下一步建議

1. **Attention 效能**：把 `attn_dense_sycl.cpp` 換成 (a) oneDNN attention/SDPA primitive，或 (b) 自寫
   XMX/DPAS flash attention（bf16 32x64x32 joint_matrix），或 (c) block 內暫用 torch SDPA(XPU)（0.36 ms）。
   這一步能把完整 block 從 54.6 ms 拉到 ~4.4 ms。
2. **Spark sparse attention**：設計 top-k block indirection + pooled tail；先在 dense 上用階梯式驗證。
3. **fused gated residual**：把 `x += bf16(delta)*gate[mod_row]` 併進 GEMM epilogue（oneDNN post-op 的
   [M,N] gate gather + add），省 2 個 kernel 的 read/write。
4. **tiled_a**：在 fused prologue 的 EXIT 加 tile-store（128×64），對齊 xuan 的 `tiled_a` layout。
5. **多層**：把 block 路徑用到 50 層（先 2–3 層 smoke，注意 memory / oneDNN cache / AdaLN 表只算一次）；
   最後才做影片 pipeline。
6. **>98304 grid 的異常**：找出 driver/UB 條件（可能是 USM 配置或某硬體 errata），或用 CU/波次上限避免。

---

## 10. 檔案清單（本階段）

| 檔案 | 說明 |
|---|---|
| `xpu/src/adaln_xpu.cpp` | AdaLN curve lookup + F16 GEMV + split6（Apache-2.0 原創） |
| `xpu/src/fused_prologue_esimd.cpp` | ESIMD fused RMSNorm+mod+ConvRot / SwiGLU+ConvRot / SiLU+ConvRot / ConvRot quant（MODE 0/1/2/3；G=256/64；plain layout） |
| `xpu/src/attn_dense_sycl.cpp` | Dense bf16 attention（naive SYCL，正確性版） |
| `xpu/src/attn_flash_sycl.cpp` | Flash-style dense attention v4（subgroup；數值未驗證，參考） |
| `xpu/src/p3_bench.cpp` | 第三階段 driver（adaln/prologue/attn/block check & bench；QK RoPE、gated residual、逐 stage dump） |
| `xpu/phase3/make_p3_real.py` | 真實 checkpoint 抽取 + torch fp32 full-block 參考（含 ConvRot weight rotate） |
| `xpu/phase3/build_p3.sh` | 建置腳本 |
| `xpu/phase3/p3_results.log` | 原始量測 log |
| `xpu/phase2/*` | 第二階段（沿用：`xpu_i8_gemm.cpp`、`convrot_quant_esimd.cpp`） |
