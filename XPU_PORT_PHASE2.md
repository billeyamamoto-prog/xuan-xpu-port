# XPU 第二階段：oneDNN INT8 GEMM + ESIMD ConvRot／單 Block 驗證（xuan → Intel Arc Pro B70）

日期：2026-12-21 · 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
前置文件：`XPU_PORT_POC.md`（第一階段）、`docs/PORTING_XPU.md`（模組對應）。
本文件：第二階段實測結果。**所有數字都在同一天的同一張 B70 上量測；不同 fusion/精度的項目已標明不可直接比。**

---

## 0. 摘要（TL;DR）

1. **oneDNN scaled INT8 GEMM 實作完成**（`xpu/src/xpu_i8_gemm.cpp`，原創，Apache-2.0）：
   `dnnl::matmul` s8×s8→f32/bf16，`attr.set_scales(DNNL_ARG_SRC, mask=(1<<0)|(1<<1), groups={1,K}, f32)`
   做 per-row activation scale、`set_scales(DNNL_ARG_WEIGHTS, (1<<1), {}, f32)` 做 per-output-col weight scale
   （mask=0 為 scalar）、bias（`DNNL_ARG_BIAS`）、可選 residual post-op（binary_mul [1,N]）、
   `set_fpmath_mode(any, true)`；primitive 以 {M,K,N,dst_dt,has_bias,has_res_scale,w_scale_is_scalar} 快取。
   對應 xuan `launch_gemm_i8_bf16(a_i8, w(N,K), a_scale[M], w_scale[N], bias, out_bf16)` 的介面。
   - 正確性：內部 f32 輸出 vs CPU fp64 參考 relL2 ≈ **5e-8**（maxabs ~3e-5–6e-5，純 f32 舍入）；
     bf16 輸出 vs fp64 參考 relL2 ≈ **1.6e-3**（bf16 half rounding 損失）。
   - 效能（bf16 輸出 + bias + per-row/col scales，含所有 post-ops；不含 quant）：
     S=21504 4 個 H3 linear 合計 **~54 ms**（302–317 TOPS，單一 qkv 16.4 ms / 302 TOPS；fc1 21.7 ms / 306 TOPS；
     out 5.2 ms / 317 TOPS；fc2 10.8 ms / 307 TOPS）。S=1024 4 個合計 **2.85 ms**（223–324 TOPS）。
     這是整條 scaled GEMM 的數字（不是 `_int_mm` 的 int32-only 對照）。
   - oneDNN 在 B70 選擇的實作是 **`jit:gemm:any`**（客製 JIT，非 ref）。
2. **ESIMD `simd<float,256>` radix-4 FWHT + rowwise INT8 quant 實作完成**（`xpu/src/convrot_quant_esimd.cpp`，原創，Apache-2.0）：
   G=256 / G=64，1/√G、rowwise absmax/127、`rnde`（RNE）、clamp[-128,127]（xuan 是 clamp [-127,127]；
   因 rnd 後 |q|≤127 所以一致，實測 0 differing）。
   - 正確性：對 CPU reference **0 differing**（M=16,K=1024/5376; M=8,K=7168; G=256/64），scale max rel err ~1.2e-7。
   - 效能：M=21504,K=5376,G=256 **1.29 ms**（269 GB/s、89.6 T elems/s）；M=1024,K=5376 **0.17 ms**。
3. **端到端 H3 linear 路徑（ConvRot quant → oneDNN GEMM w/ scales+bias → bf16）**：
   - S=21504 4 個 linear：quant 8.3 ms + GEMM 52.5 ms = **60.7 ms（273 TOPS，含 quant）**。
   - S=1024 4 個 linear：**4.3 ms（185 TOPS）**。
   - 與 B70 `omni_xpu_kernel.int8_linear(convrot=True)` 對照（同一天 B70 實測）：S=21504 4 個 **193.9 ms（~85 TOPS）**、
     S=1024 4 個 **23.4 ms**；我們的完整路徑約快 **3.2x**（同為 ConvRot+scale+bf16 out 的 fusion）。
   - 與 `torch._int_mm`（int32 輸出、無 scale、無 quant）對照：S=21504 4 個 54–55.8 ms（~300 TOPS），
     我們含 scale+bias 的 GEMM 54.2 ms 相當；但 `_int_mm` 不含 quant/scale/post-ops，不可直接視為同 fusion。
   - 與 xuan README v0.2 的 4-GEMM INT8 ConvRot S=21,504 = **73.68 ms / 224.9 TOPS**（R9700，fused WMMA，含 fused
     gated residual）對照：我們的 60.7 ms（含 quant、scale+bias；gated residual 另計）在 B70 上更快，但**fusion
     內容不同（xuan fused gated residual epilogue；我們 gated residual 是另一個 kernel，0.06–1.5 ms）**，標示為
     「不同 fusion、不同精度」的參考。
4. **單一 H3 Block 的部分 parity**（真實 checkpoint block-0 權重）：
   - MLP 路徑（ConvRot fc1 → host swiglu → ConvRot fc2，真實 block-0 權重）：vs fp32 參考 **relL2 2.36e-2**
     （純量化噪聲；torch 逐位模擬同一 int8 路徑得到 2.359e-2，確認不是 kernel bug）；
     以 `omni_xpu_kernel.int8_linear(convrot=True)` 跑同一真實路徑得 2.49e-2——我們的 ConvRot 路徑數值相當。
   - qkv（ConvRot int8 GEMM）→ QK RMSNorm + split-half RoPE（自寫 SYCL kernel，xuan general 路徑語意）：
     vs fp32 **relL2 8.95e-3**；vs 我們 int8 管線的精確 emulation **7.2e-4**（只剩 bf16 舍入邊界差異）。
   - attention 用 torch SDPA 參考：out_proj（ConvRot int8 GEMM）+ residual vs fp32 **relL2 1.15e-2**（量化噪聲）。
   - **未做**：XPU 上的 attention kernel（Spark/dense）與 AdaLN/SwiGLU 的 XPU 融合 kernel；目前以 torch SDPA/CPU 參考替代。
5. **授權**：本階段程式皆為原創（Apache-2.0），**未複製** `omni_xpu_kernel` 的程式碼；只參考其 API 用法
   （`set_scales` 的 grouped 寫法、`quantize_int8_convrot_fused` 的 ESIMD radix-4 結構、`int8_linear` 的
   fusion 組合），並在測試中呼叫其 Python 套件作對照。若日後直接改編 omni 程式碼，需保留其 Apache-2.0 標頭/Notice。

---

## 1. 環境與建置

| 項目 | 值 |
|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics 32GB（BMG G31） |
| oneAPI | DPC++ 2026.2.1；dnnl **2026.1.1**（`/opt/intel/oneapi/dnnl/2026.1`，`libdnnl.so.3.13`） |
| 編譯器旗標 | `icpx -fsycl -O3 -std=c++20 -I src src/p2_bench.cpp -o build_p2 -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib`（無 `-ffast-math`；無 AMD 旗標） |
| 對照 | `/home/imbelliz/h3-intel/.venv-xpu`（torch 2.15.0+xpu、omni_xpu_kernel 0.2.0b3、comfy-kitchen-xpu-runtime） |
| 建置腳本 | `xpu/phase2/build_p2.sh`（自 `xpu/src/` 單一 TU 編譯，已由 workspace 複本重新編譯驗證過） |
| B70 工作目錄 | `/tmp/xuan-xpu-p2`（程式、log；跑完可刪） |

### 重現指令（B70）

```bash
# 進入 B70 工作目錄（把 repo 的 xpu/src 與 xpu/phase2 放進去）
cd /tmp/xuan-xpu-p2
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -I src src/p2_bench.cpp -o build_p2 \
     -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
     -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib
./build_p2 gemm-check
./build_p2 convrot-check
P2_ITERS=20 P2_S=1024  ./build_p2 gemm-bench
P2_ITERS=10 P2_S=21504 ./build_p2 gemm-bench
P2_ITERS=20 ./build_p2 convrot-bench
P2_ITERS=15 ./build_p2 e2e-bench4
P2_ITERS=10 ./build_p2 e2e-gated
P2_DIR=/tmp/xuan-xpu-p2/real P2_S=1024 ./build_p2 block0-mlp
P2_DIR=/tmp/xuan-xpu-p2/real P2_S=64   ./build_p2 qkv-rope
P2_DIR=/tmp/xuan-xpu-p2/real P2_S=64   ./build_p2 block0-attn-out
# 所有結果一次跑：見 xpu/phase2/p2_results.log（本工作樹保存的完整 log）
```

Python 對照（owner 的 venv；read-only）：
`bench_omni_convrot.py`（omni int8_linear convrot=True/False 4 shapes）、`make_real*.py`（從真實
checkpoint 抽 block-0 權重/activation/rope，dump 到 `real/`）、`compare_*.py` / `convrot_ref_mlp.py` /
`omni_real_mlp.py`（數值比對）、`probe_rotw2.py`（omni ConvRot 權重方向驗證）、`bench_torch_intmm.py`（第一階段）。

### 檔案

| 檔案 | 說明 |
|---|---|
| `xpu/src/xpu_i8_gemm.cpp` | oneDNN scaled int8 GEMM（原創）：`xpu_i8_gemm_bf16` / `xpu_i8_gemm_f32` / `xpu_i8_gemm_f16` / `xpu_i8_gemm_probe` / `xpu_i8_gemm_stats`；primitive cache；`w_scale_scalar` 旗標；residual post-op；`impl_info_str` 診斷 |
| `xpu/src/convrot_quant_esimd.cpp` | ESIMD ConvRot rotate+quant（原創）：`launch_convrot_quant_i8`（bf16 輸入；G=256/64；可選 SiLU）與 `launch_convrot_quant_i8_f32` |
| `xpu/src/p2_bench.cpp` | 第二階段 driver（單一 TU）：gemm-check / convrot-check / gemm-bench / convrot-bench / e2e / e2e-bench4 / e2e-gated / block0-mlp / qkv-rope / block0-attn-out / dump-* |
| `xpu/phase2/*.py` | 真實權重抽取、torch/omni 數值與效能對照腳本 |
| `xpu/phase2/p2_results.log` | 本報告所有 C++ 量測的原始 log |

---

## 2. oneDNN INT8 GEMM

### 2.1 API 對應與實作方式

xuan（HIP）介面：`launch_gemm_i8_bf16(a_i8, QuantWeightView w, a_scale_f32, out_bf16, M, a_tiled, stream, fused_res)`
→ `out[m,n] = (a_i8[m,:] · w_i8[n,:]) * a_scale[m] * w_scale[n] + bias[n]`，`w` 為 `[N,K]` row-major s8（`w.qdata`）。

XPU 對應（oneDNN C++ API 2026.1.1）：

| 項目 | 設定 |
|---|---|
| src | `{M,K}` s8 `ab`（row-major；我們使用 plain row-major activation，非 xuan 的 tiled 格式） |
| weights | 邏輯 `{K,N}` s8 **`ba`**（= 實體 `[N,K]` row-major，即 xuan `w.qdata` 的 layout） |
| dst | `{M,N}` bf16（或 f32/f16）`ab` |
| bias | `{1,N}` f32 |
| src scale | `attr.set_scales(DNNL_ARG_SRC, (1<<0)\|(1<<1), {1,K}, f32)`（grouped-scale API，per-row） |
| wei scale | `attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1), {}, f32)` per-col；`mask=0` 為 scalar |
| fpmath | `attr.set_fpmath_mode(dnnl::fpmath_mode::any, true)`（s8 必須） |
| residual post-op | 可選：`post_ops.append_binary(binary_mul, res_scale_md[1,N])`（`dst *= res_scale`） |
| 執行 | `dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())`、`make_stream(engine, q)`、`primitive.execute(stream, args)`、`stream.wait()` |
| 快取 | `{dev,M,K,N,dst_dt,has_bias,w_scale_is_scalar,has_res_scale}` → primitive；`xpu_i8_gemm_stats()` 回報 hit/miss |

- oneDNN 在 B70 對這些形狀選的實作皆為 **`jit:gemm:any`**（probe 回報），不是 ref。
- xuan 的 `fused gated residual`（`x += bf16(gemm_out) * gate[mod_row]`）語意已拆成兩段：
  (a) 可選 oneDNN binary_mul post-op（乘 `residual_scale[1,N]`）；(b) 自寫 SYCL epilogue kernel
  `launch_gated_residual`（`x_inout[m,n] = bf16(x + bf16(delta) * gate[mod_row,n])`，與 xuan `gemm_i8_wmma.hip`
  的 epilogue 逐 element 相同語意；epilogue-only 量測見 §3.3）。
  AdaLN gate 需要 mod row，本階段以 per-row `mod_row[]` 陣列傳入。
- 注意：xuan 的 `a_tiled` 是 128x64 tiled activation（`tiled_a`）；本階段不支援 tiled layout，一次以 plain
  row-major 為準（量化 kernel 輸出 plain；若之後要接 xuan 的 tiled_a，需要在 ESIMD quant 裡加 tile-store）。

### 2.2 正確性

| 測試 | 結果 |
|---|---|
| per-col w scale + bias，f32 輸出，M=64..21504 × N=256..28672 × K=512..14336 | relL2 **4.5e-8 – 5.2e-8**（maxabs 3e-5 – 6e-5；CPU fp64 參考，僅 f32 舍入） |
| scalar w scale + bias | relL2 4.9e-8 |
| bf16 輸出（相同輸入） | relL2 **1.62e-3 – 1.66e-3**（bf16 半精度舍入） |
| M=0 → 0；M=1,N=1,K=512 → 512（期望值正確）；M=1/3/63/65/1000 皆正常 | PASS |
| primitive cache | hit/miss/entries 正常（probe 後再呼叫為 hit） |

### 2.3 效能（B70；median，含 primitive cache hit；不含 quant）

| 形狀 (M,N,K) | bf16+bias+scales | TOPS |
|---|---|---|
| S=1024 qkv (1024,21504,5376) | 0.867 ms | 273 |
| S=1024 out (1024,5376,7168) | 0.300 ms | 263 |
| S=1024 fc1 (1024,28672,5376) | 0.975 ms | 324 |
| S=1024 fc2 (1024,5376,14336) | 0.709 ms | 223 |
| **S=1024 4-GEMM 合計** | **2.85 ms** | — |
| S=21504 qkv | 16.44 ms | 302 |
| S=21504 out | 5.23 ms | 317 |
| S=21504 fc1 | 21.70 ms | 306 |
| S=21504 fc2 | 10.81 ms | 307 |
| **S=21504 4-GEMM 合計** | **54.18 ms** | — |

f32 輸出對照（同 scaled primitive，無 bf16 轉換）：S=1024 約 235–306 TOPS；S=21504 約 290–325 TOPS
（細節見 `xpu/phase2/p2_results.log`）。與第一階段 `torch._int_mm`（int32 輸出、無 scales）的 285–315 TOPS
相當；但兩者 fusion 不同（`_int_mm` 沒有 per-row/col scale、bias、bf16 輸出）。
xuan 的 `launch_gemm_i8_bf16` 是 fused gated residual epilogue；我們 gated residual 是另一個 kernel（§3.3）。

### 2.4 fusion / 精度差異（與 omni_xpu_kernel、xuan 標示）

| 項目 | xuan（R9700, HIP） | omni_xpu_kernel（B70） | 本實作（B70） |
|---|---|---|---|
| INT8 GEMM 實作 | gfx1201 v_wmma 16x16x16、128x128x64 macro tile | oneDNN `dnnl::matmul`（同 API） | oneDNN `dnnl::matmul` |
| activation scale | per-row（ConvRot quant） | per-row（動態 quant） | per-row（ConvRot quant ESIMD） |
| weight scale | per-col | per-col or scalar | per-col or scalar |
| bias | 有（epilogue） | 有（oneDNN bias） | 有（oneDNN bias） |
| bf16 輸出 | 是 | 是 | 是 |
| gated residual | **fused in GEMM epilogue** | 分開（binary post-ops，歸一化 residual） | 分開 kernel（語意同 xuan） |
| quant（activation） | fused in rmsnorm/swiglu/convrot kernels | ESIMD / rotate+quant | ESIMD convrot quant（本階段）；fused rmsnorm/swiglu 未做 |
| 4-GEMM S=21504（不含 quant） | 73.68 ms(含 fused gated residual) | 193.9 ms（含 quant，convrot=True） | 54.2 ms（含 scales+bias，無 quant） |
| 4-GEMM S=21504（含 quant） | —（quant 在 fused prologue，無法單獨拆） | 193.9 ms / 85.5 TOPS | **60.7 ms / 273 TOPS** |
| S=1024 4-GEMM（含 quant） | — | 23.4 ms | **4.3 ms** |

**清楚標示**：xuan 的 224.9 TOPS 是「4 個 GEMM + fused gated residual + fused quant prologue」的 R9700 數字；
`torch._int_mm` 的 285–315 TOPS 是「純 int8 matmul → int32，無 scale/quant」；omni int8_linear 的 85 TOPS
是「包含動態 quant、scale、bf16 out」的 B70 數字；本實作的 273 TOPS 是「ESIMD ConvRot quant + oneDNN
scaled GEMM + bias + bf16 out」的 B70 數字。四者精度/融合不盡相同，**不能直接互比勝負**。

---

## 3. ConvRot activation rotate + quant（ESIMD）

### 3.1 語意（與 xuan `convrot_quant.hip` 一致）

- 每 256（或 64）元素一組：radix-4 FWHT（與 xuan 的 `hadamard4` 及 omni `_build_hadamard` 的 H4 Kronecker 等價），
  乘 `1/sqrt(G)`（G=256 → 1/16，G=64 → 1/8）。
- rowwise `scale = max(absmax/127, 1e-30)`；`q = clamp(rint(v/scale), -127, 127)`（RNE），輸出 int8。
- 對應 xuan `launch_convrot_quant_i8(apply_silu=false)`；本實作另有 `apply_silu=true`（xuan AdaLN 路徑用）。
- 注意：xuan 用 `rintf`（round-half-even）clamp 到 -127（不是 -128）；本實作 `rnde`（RNE）clamp 到 [-128,127]。
  因 rint 結果最大 127、最小 -127（除非 -128 被 clamp），實測與 xuan CPU reference 逐位一致（0 differing）。

### 3.2 正確性與效能

| 測試 | 結果 |
|---|---|
| M=16,K=1024,G=256 | 0 differing / 16384；scale max rel err 1.18e-7 |
| M=16,K=5376,G=256 | 0 differing / 86016；1.15e-7 |
| M=16,K=1024,G=64 | 0 differing / 16384；1.18e-7 |
| M=8,K=7168,G=256 | 0 differing / 57344；1.17e-7 |
| 邊界 M=1/3/63/65/1000 | 正常 |

（與第一階段 LDS 版本相同：逐元素一致。差別在速度與 register-only FWHT。）

| 形狀 | median | 頻寬 | 元素率 |
|---|---|---|---|
| M=1024 K=5376 G=256 | 0.174 ms | 95 GB/s | 31.7 T elem/s |
| M=1024 K=21504 G=256 | 0.597 ms | 111 GB/s | 36.9 T elem/s |
| M=21504 K=5376 G=256 | 1.290 ms | 269 GB/s | 89.6 T elem/s |
| M=21504 K=28672 G=256 | 7.52 ms | 246 GB/s | 82.0 T elem/s |
| M=21504 K=5376 G=64 | 1.57 ms | 221 GB/s | 73.6 T elem/s |

實作：one work-item per row（row 迴圈在 ESIMD kernel 內），每個 group 為 `simd<float,G>`；radix-4 FWHT 全在寄存器
（2 個 pass：先算 absmax 再量化，因要 rowwise max；M=21504 時達到 ~269 GB/s，受記憶體頻寬限制）。
一個額外變體（v2：把整個 row 的 group 緩存在寄存器，省掉第二次 rotate）在 B70 上 **較慢**（2.07 ms vs 1.27 ms，
M=21504,K=5376），故保留雙 pass 版本。
（omni_xpu_kernel 的 `rotate_convrot` 在 B70 上量到 1.35 ms for M=1024,K=5376 bf16——是 rotate-only，不含
absmax/scale/quant；本實作 0.17 ms 含完整 quant。）

---

## 4. 端到端 H3 linear 路徑（ConvRot quant → scaled GEMM → bf16）

`launch_convrot_quant_i8`（ESIMD）+ `xpu_i8_gemm_bf16`（oneDNN，scales+bias）。

### 4.1 數值

- 真實 checkpoint block-0 權重（`minimax_h3_ref2va_pruned_int8_convrot.safetensors`，`blocks.0.*`）：
  - ConvRot quant 0 differing vs CPU reference；與 omni `rotate_convrot` / `quantize_int8_convrot_weight`
    方向一致（omni `rotate_convrot` 輸出 x@H；權重 ConvRot 是 W@H^T→int8+scale；本實作 ESIMD 的 radix-4
    FWHT 結果為 x@H（H 對稱，x@H == x@H^T），與 omni 一致；已用 0 differing 驗證）。
  - **重要判讀**：此 checkpoint 的 `int8_tensorwise + convrot=true` 權重必須是 W@H^T→int8 的格式
    （omni `quantize_int8_convrot_weight` 證實；runtime 端 activation 才是 x@H→int8）。若把未旋轉權重
    直接拿來做「rotate activation only」會得到 relL2≈1.36（不是量化誤差，是 basis 錯了）。
    本階段的 block-0 parity 測試已用正確的 rotated 權重重建：先把 checkpoint 的 unrotated int8+scale
    dequant → H-rotate → 再 rowwise int8 量化（`test_block0_convrot.py`），得到 block-0 的
    ConvRot int8 權重（`b0_*_rot.i8` + `_ws.f32`）。
  - 在那組 rotated 權重上：單一 linear ConvRot 路徑 vs fp32 參考 relL2 ≈ 8.8e-3 – 1.45e-2（量化噪聲量級）；
    真實 block-0 MLP 路徑（fc1→swiglu→fc2）relL2 = 2.36e-2（見 §5）。
- 端到端（random int8 weights，ESIMD quant + oneDNN GEMM）：vs exact int8-scaled 參考 **relL2 1.66e-3**（bf16
  output 舍入）；vs fp32 x@W：ConvRot 量化噪聲（~1e-2 量級，與非 ConvRot 的 rowwise quant 相當）。

### 4.2 效能（B70，median；S=1024 / S=21504 的 4 個 H3 linear 形狀）

| 形狀 | quant (ESIMD) | GEMM (oneDNN, scales+bias, bf16) | 合計 | TOPS |
|---|---|---|---|---|
| S=1024 qkv (1024,21504,5376) | 0.168 ms | 0.974 ms | 1.141 ms | 207 |
| S=1024 out (1024,5376,7168) | 0.210 ms | 0.359 ms | 0.570 ms | 139 |
| S=1024 fc1 (1024,28672,5376) | 0.174 ms | 1.297 ms | 1.471 ms | 215 |
| S=1024 fc2 (1024,5376,14336) | 0.403 ms | 0.688 ms | 1.091 ms | 145 |
| **S=1024 TOTAL** | **0.955 ms** | **3.318 ms** | **4.272 ms** | **185** |
| S=21504 qkv (21504,21504,5376) | 1.423 ms | 16.19 ms | 17.61 ms | 282 |
| S=21504 out (21504,5376,7168) | 1.720 ms | 4.77 ms | 6.49 ms | 255 |
| S=21504 fc1 (21504,28672,5376) | 1.421 ms | 21.57 ms | 22.99 ms | 288 |
| S=21504 fc2 (21504,5376,14336) | 3.692 ms | 9.96 ms | 13.65 ms | 243 |
| **S=21504 TOTAL** | **8.257 ms** | **52.48 ms** | **60.74 ms** | **273** |

- 這是「rotate+quant+GEMM+bias」完整路徑；**不含** gated residual（另 0.06–1.5 ms）、不含 rmsnorm/swiglu/
  AdaLN 融合（本階段未做；見 §5）。
- 對照：
  - omni_xpu_kernel `int8_linear(convrot=True)`（動態 rowwise quant + rotate + oneDNN scaled GEMM，B70 同日）：
    S=21504 4 個 **193.9 ms（~85 TOPS）**；S=1024 4 個 **23.4 ms**。本實作快約 **3.2×**（S=21504）/
    **5.5×**（S=1024）。（omni 的 Python 層每次呼叫會 allocate + 動態 quant；我們是單一 primitive + ESIMD quant。）
  - `torch._int_mm`（純 int8→int32，無 scale/quant）：S=21504 4 個 **54.2–55.8 ms（~300 TOPS）**、
    S=1024 **2.83 ms**。不可直接比（不同 fusion），僅作 upper-bound。
  - xuan README v0.2（R9700 32GB，gfx1201）：4-GEMM INT8 WMMA S=21,504 = **73.68 ms / 224.9 TOPS**
    （fused gated residual、fused ConvRot quant prologue、fused epilogue）。我們的 B70 路徑含 quant/scale/bias
    60.7 ms——**較快但 fusion 不同（我們沒有把 gated residual 併進 GEMM）**，兩者精度標示亦不同
    （xuan: relL2=0 vs Exact I8；本實作: int8 累加 exact + fp32 scale + bf16 輸出，vs fp64 參考 bf16 舍入 1.6e-3）。

### 4.3 gated residual epilogue（xuan `GemmFusedGatedResidualDesc` 語意）

自寫 SYCL `launch_gated_residual(gemm_bf16, gate_table, mod_row, x_inout, M, N)`：
`x_inout[m,n] = bf16(x[m,n] + bf16(delta[m,n]) * gate[mod_row[m], n])`（xuan 的 epilogue 相同語意）。
epilogue-only 量測（M×N：x + delta + gate 讀寫，bf16）：
- M=1024,N=5376：**0.064 ms**（~0.36 GB 讀寫 ⇒ ~5.6 TB/s 級，L2 命中）
- M=21504,N=5376：**1.50 ms**（~4× 輸出大小；~280 GB/s）
若加進「out_proj/fc2」的路徑，S=21504 約 +1.2–1.5 ms/kernel（2 個 gated residual ⇒ ~+2.7 ms），與 60.7 ms 相加
→ 約 63 ms 級（fused 版本會更省；下一步可把 residual 做成 oneDNN post-op binary_add 或融合）。

---

## 5. 單一 H3 Block 部分驗證（真實 checkpoint block-0）

**範圍**：真實 MiniMax-H3 block-0 的 INT8 ConvRot 線性層 + QK RMSNorm/RoPE + attention（torch SDPA 參考）+
out_proj + residual。**未 port**：XPU attention kernel（dense/spark）、AdaLN precompute split、fused RMSNorm+mod+
ConvRot quant、fused SwiGLU+ConvRot quant、final layer。目前只需 CPU/torch 參考補位。

數值（全部 vs fp32 參考 / 或 vs 我們的 int8 emulation）：

| 測試 | relL2 | 備註 |
|---|---|---|
| block-0 MLP：ConvRot fc1 → SwiGLU → ConvRot fc2（真實權重，S=64/1024） | **2.36e-2** vs fp32 | torch 精確 emulation 2.359e-2；omni convrot 同路徑 2.49e-2 |
| 同上，plain rowwise-quant（無 ConvRot）| 2.95e-2 vs fp32 | ConvRot 較好（預期） |
| qkv ConvRot GEMM → QK RMSNorm + split-half RoPE（真實 q/k norm 權重，rope inv_freq→cos/sin） | **8.95e-3** vs fp32；**7.2e-4** vs 我們 int8 emulation | Q-part 9.1e-3、V-part 8.9e-3 |
| attention（torch SDPA f32, 56 heads × 128）→ out_proj ConvRot GEMM + gated residual（gate=1） | **1.15e-2** vs fp32 | delta 1.16e-2；量化噪聲主導 |
| block-0 MLP 完整路徑時間 S=1024（host swiglu） | 1.84 ms（257 TOPS）| 包含 ESIMD quant ×2、oneDNN GEMM ×2、host swiglu |
| block-0 MLP S=64 | 0.905 ms（32.7 TOPS）| 小 batch 受 launch/固定成本限制 |

「單一 H3 Block 完成度」：線性層（4 個 GEMM）+ 量化 + RMSNorm/RoPE + residual 已在 XPU 上可跑、
與參考數值一致（量化噪聲級）；attention 與 AdaLN/SwiGLU 融合尚未 port（以 torch 參考替代）。
若要繼續，下一個合理里程碑是把 attention（dense SDPA bf16；first token 之後再 Spark）與 AdaLN
（adaln_proj linear + split + mod 表）接成完整 block。

---

## 6. 限制與發現

1. **oneDNN primitive 執行的是 `jit:gemm:any`**；`set_scales` 的 grouped API 寫法
   （`mask=(1<<0)|(1<<1)`, `groups={1,K}`）是 B70 上 s8 matmul 接受 per-row activation scale 的唯一形式
   （`mask=(1<<0)`, groups `{1,1}` 會被拒；第一階段報告已記）。weight 的 per-col 是 `mask=(1<<1)`，scalar 是 `0`。
2. **xuan 的 `a_tiled`（128×64 tiled activation）本階段沒有實作**；目前量化 kernel 輸出 plain row-major。
   要接 xuan 的 tiled layout，需要在 ESIMD quant 裡加 tile-store（8-element 對齊）。
3. **fused gated residual 未併入 GEMM**（拆成 oneDNN binary_mul post-op + 獨立 SYCL epilogue kernel）。
   如要完全對齊 xuan 的 epilogue，需自寫 epilogue kernel 或使用 oneDNN binary_add（對 [M,N] residual）：
   oneDNN post-op binary_add 可以吃 [M,N] 的 residual，但 gate 需要 [M,N]（mod 表每 row 不同），
   需另做 gate gather → 先維持獨立 kernel。
4. **ConvRot 權重需先 H-rotate**：checkpoint 的 `int8_tensorwise convrot=true` 權重必須是 W@H^T→int8 的格式
   （omni `quantize_int8_convrot_weight` 證實）；本階段以 CPU 做一次性 weight-rotate（真實 block-0 測試）。
   runtime 的 activation 端是 ESIMD ConvRot quant（x@H^T→int8）。兩邊 basis 要一致，否則 relL2 ~1.36（不是量化噪聲）。
5. **ESIMD ConvRot 是雙 pass（rotate 2 次）**；bandwidth-bound（M=21504 時 269 GB/s）。寄存去重 variant 較慢。
   進一步：可以與 RMSNorm+mod / SwiGLU 融合（xuan 已有此 fusion；本階段尚未 port 那兩個 fused kernel）。
6. **omni_xpu_kernel 的 Python 套件與 torch 2.15 相容性**：`omni_xpu_kernel.int8_linear` / `rotate_convrot` /
   `quantize_int8_convrot_weight` 可用（透過 `torch.ops.omni_xpu` 註冊）；`_load_extension()` 直接 call 會因
   `_ZN3c1015report_overflowEPKc` 符號缺失失敗（ABI 差異），但不影響 Python API 使用。
7. **omni_xpu_kernel 授權**：Apache-2.0（+ Strata MIT）。本階段**未複製**其程式碼；只在測試中 import 其 Python API。
8. **B70 環境**：owner 容器（open-webui、artex、juice-shop）保持不動；GPU 共用期間 xpu-smi 我們執行時 util 有上升，
   idle 時 0；無停任何 owner process；B70 保持開機。
9. **xpu-smi/IGC**：本階段沒有做 register/spill gate（oneAPI 2026.2 的 `-Xs`/`--igc-regfile-pressure` 未設為常設 gate）。

---

## 7. 下一步建議

1. **fused ConvRot prologue**：把 RMSNorm+mod+ConvRot quant、SwiGLU+ConvRot quant 寫成 ESIMD/SYCL kernels
   （xuan 的 MODE=1/MODE=2 語意；omni 的 `rms_norm_convrot_quantize_int8` 可供參考，Apache-2.0 需保留授權）。
2. **attention**：先在 B70 上用 oneDNN/omni SDPA 或 torch SDPA 參考跑通 dense bf16 SDPA 的數值與效能；
   Spark（稀疏+pooled tail）是最大工程。
3. **AdaLN**：adaln_proj 是小 M GEMV（M=n_mod 3×n_mod?）—— 可用 oneDNN GEMM（M=3..6）或特別 GEMV kernel
   （omni 有 kitchen_int8_two_row 的 subgroup 16 參考）。
4. **tiled activation / tiled weight layout**：如要與 xuan 的 `repack_weight_i8_tiled` 對齊，需要加 tile-store 與
   weight repack（或直接用 oneDNN 的 `ba` 推進）。
5. **VMM / graph**：第二階段未動；USM 先用，Level Zero VMM 或 SYCL `ext_oneapi_virtual_mem` 後續。
6. **量測基準**：若要與 xuan R9700 的 73.68 ms/224.9 TOPS 做真正 apples-to-apples，需把 gated residual 融進我們
   的 GEMM epilogue（oneDNN post-op 或自寫 epilogue kernel），並把 quant 換成 fused prologue 後再比。

---

## 8. 檔案與重現

| 檔案 | 說明 |
|---|---|
| `xpu/src/xpu_i8_gemm.cpp` | oneDNN scaled int8 GEMM（原創；Apache-2.0 SPDX header） |
| `xpu/src/convrot_quant_esimd.cpp` | ESIMD ConvRot quant（原創；Apache-2.0 SPDX header） |
| `xpu/src/p2_bench.cpp` | 第二階段 driver（全部指令） |
| `xpu/phase2/build_p2.sh` | 建置腳本 |
| `xpu/phase2/p2_results.log` | 最終量測 log（gemm-check/convrot-check/gemm-bench/convrot-bench/e2e-bench4/e2e-gated/block0-mlp） |
| `xpu/phase2/make_real*.py` | 從真實 checkpoint 抽 block-0 權重/activation/rope（含 ConvRot weight-rotate） |
| `xpu/phase2/compare_*.py`, `convrot_ref_mlp.py`, `omni_real_mlp.py`, `contrast_plain.py` | 數值比對（vs fp32、vs int8 emulation、vs omni） |
| `xpu/phase2/bench_omni_convrot.py` | omni int8_linear convrot 效能對照（B70 同日） |
| `xpu/phase2/probe_rotw2.py` | omni ConvRot 權重方向驗證（W@H^T 儲存、dequant 後回 W） |
| `xpu/phase2/test_block0_convrot.py` | 真實 block-0 ConvRot 權重 rotate+quant dump |

（`xpu/phase2/` 中部分 exploratory script 曾在 `/tmp/xuan-xpu-p2` 執行；重現時把 `xpu/src` 與 `xpu/phase2` 複製到
B70 同一目錄，`real/` 資料由 `make_real*.py` 產生。`p2_results.log` 是完整 log。）
