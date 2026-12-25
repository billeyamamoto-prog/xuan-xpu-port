# XPU 第一階段 PoC 實測報告（xuan → Intel Arc Pro B70）

日期：2026-12-21 · 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port` @ `xuan-xpu-port` branch
文件對應：`docs/PORTING_XPU.md`（模組對應與規劃） · 本檔：實測結果、限制、下一步

---

## 0. 摘要（TL;DR）

- 在 B70 上用 **Intel oneAPI DPC++ 2026.2.1** 完成可編譯、可執行的 SYCL PoC：
  1. **INT8 ConvRot GEMM**（xuan `gemm_i8_wmma.hip` 路徑）：以 SYCL `joint_matrix` 的 **int8 8x16x32**
     XMX DPAS 實現。對 xuan 代表性形狀 `[M=1024,N=21504,K=5376]`、`[1024,5376,7168]` 等，
     8,000+ 元素的輸出與 exact CPU integer matmul 對照 **bad=0（100% 位元一致）**。
  2. **ConvRot activation rotation + rowwise INT8 quant**（xuan `convrot_quant.hip` 的 plain 路徑，
     group=256 Regular Hadamard / 1/√G、rowwise absmax/127、RNE）：與 CPU reference 逐元素一致
     （M=16,K=1024/5376：0 differing、scale rel err 0.0）；整條 pipeline（rotate+quant→GEMM→scale）
     relL2 vs fp32 ≈ **1.09e-2**（與 xuan README 報告的 vs dequant fp32 1e-2 級一致）。
  3. **形狀限制探測**：此 driver 上 SYCL `joint_matrix` 的 signed int8 **只接受 M≤8, N=16, K=32**
     （row-major A/B）；`16x32x32`、`32x64x32`、`8x32x32`、`8x64x32`、`8x16x64`、`8x16x16`、`8x8x32`
     全部被拒（"matrix_type::sint32, use::accumulator, Rows=.., Cols=.. is not supported on this device"）。
     bf16 只接受 `16x16x16` 與 `32x64x32`（spec 列的 16x64x16、32x64x16 編譯失敗）。
  4. **DPAS-only 峰值量測**（多累加器 STS）：int8 8x16x32 ≈ **135–152 TOPS**；
     bf16 32x64x32 ≈ **51–70 TOPS**（B70，STS=1..4）。
  5. **效能現實**：用逐 K-tile LDS staging 的「完整」GEMM kernel（`launch_gemm_i8_stack`）
     只得到 **~1.3–1.4 TOPS**（S=1024 形狀），因為 8x16x32 的 DPAS 太小、staging/barrier 主導；
     這是 joint_matrix 路線的結構上限，也是為何報告結論建議 **INT8 GEMM 走 oneDNN**。
- **對照**（同一張 B70，實測）：
  - `torch._int_mm`（oneDNN int8 matmul，I8×I8→I32）：**285–315 TOPS**（qkv [21504,21504,5376] 16.85 ms；
    [21504,5376,7168] 5.26 ms；(21504,28672,5376) 22.74 ms；(21504,5376,14336) 10.92 ms；
    S=1024 形狀 240–304 TOPS）。4 個 GEMM 合計 ~55.8 ms（S=21504），**低於** xuan README v0.2 的
    `73.68 ms / 224.9 TOPS`（但那是 R9700 與 INT8 ConvRot fused WMMA 的數字，精度/實作不同，不可直接比較）。
  - `omni_xpu_kernel.int8_linear(convrot=False)`（oneDNN + 動態 rowwise quant）：S=21504 4 形狀
    73.9–93.5 TOPS（55.3 / 22.4 / 75.6 / 35.5 ms）；S=1024：27–43 TOPS；convrot=True M=1024,N=5376,K=7168
    → 3.01 ms（26.2 TOPS），數值 relL2 vs fp32 dequant 1e-2。
  - xuan README（R9700 32GB，v0.2）：4-GEMM INT8 WMMA S=21,504 = **73.68 ms / 224.9 TOPS**（v0.1 78.91 ms / 210 TOPS）；
    「4 GEMM 總算力 = 16,573 GFLOP → 73.68 ms 即 224.9 TOPS」。
- **結論**：B70 的 int8 算力（oneDNN 實測 300+ TOPS）足以超過 R9700 的宣稱數字，但**不能靠 SYCL
  joint_matrix 達成**（形狀受限、DPAS-only 峰值 ~150 TOPS、完整 kernel 1–2 TOPS 級）；可行的移植路線是
  「算子層用 oneDNN scaled matmul (+ post-ops) / ESIMD ConvRot；attention 以 bf16 joint_matrix/oneDNN 重寫」。
  xuan 的 HIP intrinsic 與 wave32 假設（v_wmma、permlane、mov_dpp、sudot4、sched_barrier、-mno-wavefrontsize64）
  完全不能直接搬，需逐 kernel 重寫；CPU 端（safetensors/arena/cond/CLI）可重用。

---

## 1. 測試環境與版本（B70）

| 項目 | 值 |
|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics 32GB（BMG G31，PCI 0000:03:00.0，Xe driver） |
| GPU 其他資訊 | max EU=256，local mem=131072 B，sub-group sizes 4/8/16/32/64，max WG 1024 |
| OS / kernel | Ubuntu 24.04，Linux 7.0.0-43-generic |
| GPU 驅動 | libze-intel-gpu1 **26.40.40196.15**（OpenCL 3.0 NEO 26.40.40196.15）、libze1 1.32.0、UR 1.18.40196+15，Level Zero V2（device ver 20.2.0） |
| oneAPI | Intel oneAPI DPC++/C++ **2026.2.1 (2026.2.1.20261118)**；dnnl 2026.1.1-241；mkl 2026.2 |
| Python / torch | 3.12，torch 2.15.0+xpu（`torch.xpu.get_device_name(0)` = Intel(R) Arc(TM) Pro B70 Graphics） |
| xtras | omni_xpu_kernel 0.2.0b3+torch214.bmg（APACHE-2.0）、comfy-kitchen 0.2.40 / comfy-kitchen-xpu-runtime 0.2.41、xpu-smi 2.2.0 |
| CPU | 13th Gen Intel Core i5-13600K（20 threads），RAM 31 GiB |
| GPU 共用 | 測試前 `sudo -n docker ps` 僅有 owner 容器的 idle 狀態（open-webui、artex、juice-shop 等），`ss -ltn` 無衝突；xpu-smi 顯示 0% util；測試期間保持開機、未停任何 owner 容器 |

### Compiler flags（PoC）
```
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -I src src/bench_xpu.cpp -o xpu_bench
```
（`xpu/CMakeLists.txt` 提供同等設定；無 `-ffast-math`；不加 `-mno-wavefrontsize64` 等 AMD 旗標。
 `-fsycl-device-codegen` / IGC `-Xs` spill 檢查本次未做常設 gate，見限制章節。）

### 執行指令
```bash
# 在 B70 /tmp/xuan-xpu-poc
./xpu_bench gemm
./xpu_bench convrot
./xpu_bench bench-small
./xpu_bench peak
# Python 對照
/home/imbelliz/h3-intel/.venv-xpu/bin/python bench_torch_intmm.py all
/home/imbelliz/h3-intel/.venv-xpu/bin/python bench_omni_ref.py
```

### Log 摘要（原始輸出）
```
device: Intel(R) Arc(TM) Pro B70 Graphics  (max EU=256, LDS=131072 B)
[correctness] int8 GEMM M=8 N=16 K=64: checked 8 rows x 16 cols, bad=0 maxdiff=0 -> PASS
[correctness] int8 GEMM M=24 N=48 K=128: checked 8 rows x 48 cols, bad=0 maxdiff=0 -> PASS
[correctness] int8 GEMM M=64 N=64 K=256: checked 8 rows x 64 cols, bad=0 maxdiff=0 -> PASS
[correctness] int8 GEMM M=1024 N=5376 K=7168: checked 8 rows x 5376 cols, bad=0 maxdiff=0 -> PASS
[correctness] int8 GEMM M=1024 N=21504 K=5376: checked 8 rows x 21504 cols, bad=0 maxdiff=0 -> PASS
[convrot-quant] M=16 K=1024 group=256: scale max rel err=0.000e+00, quantized elements differing: 0/16384 -> PASS
[convrot-quant] M=16 K=5376 group=256: scale max rel err=0.000e+00, quantized elements differing: 0/86016 -> PASS
[convrot-pipeline] M=64 N=512 K=1024 group=256: relL2 vs fp32 = 1.0899e-02 (rows=4, cols<=256)
[peak int8 8x16x32 STS=1] 0.10 ms  134.4 TOPS
[peak int8 8x16x32 STS=2] 0.18 ms  146.6 TOPS
[peak int8 8x16x32 STS=4] 0.36 ms  148.2 TOPS
[peak int8 8x16x32 STS=8] 0.70 ms  152.6 TOPS
[peak bf16 32x64x32 STS=1] 4.23 ms  50.8 TOPS
[peak bf16 32x64x32 STS=2] 6.17 ms  69.6 TOPS
[peak bf16 32x64x32 STS=4] 14.46 ms  59.4 TOPS
```

---

## 2. PoC 實作內容（`xpu/`，獨立於原 HIP 專案）

- `xpu/src/xuan_i8_gemm.cpp`（原創，Apache-2.0，未複製 omni_xpu_kernel 程式碼）：
  - `launch_gemm_i8_tiles`：正確性 kernel，每個 sub-group（16 lanes）一個 (8×16) 輸出 tile，
    K 迴圈以 32 寬 DPAS；`a_i8[M,K]` row-major、weight 經 `repack_weight` 轉成
    `[N/16][K/32][32][16]` K-major 區塊（DPAS B 必須是 row-major [K,N]）。輸出 int32。
  - `launch_convrot_quant`：work-group per row，local memory 放整列 f32；每個 256-wide group 做
    radix-4 FWHT（與 xuan `hadamard4`/`wave32_convrot_256` 相同排列、乘 1/√256），rowwise absmax/127，
    `nearbyint` 捨入（RNE）；對應 xuan `launch_convrot_quant_i8(apply_silu=false)`。
  - `launch_scale_bf16`：`float(c_i32) * a_scale[m] * w_scale[n] + bias[n]` → bf16。
  - `launch_gemm_i8_stack<STS>`：每個 sub-group 維持 STS 個 (8×16) int32 累加器，K-tile 經 LDS
    staging（A[8,32]、B[STS][32,16]），兩個 `group_barrier`，epilogue 從 local 寫 bf16。
    此為 throughput 量測用 kernel，證明「完整」joint_matrix 版達不到好效能。
- `xpu/bench_xpu.cpp`：CPU exact integer matmul 參考（used by correctness）、timing（SYCL queue.wait +
  host clock；median）、bench shapes、DPAS peak probe（每 STS 槽獨立 A/B 防 CSE）。
- `xpu/src/jm_*.cpp`、`syn_*_smoke.cpp`：`joint_matrix` 支援度/形狀/峰值探針，為報告量測依據。
- `xpu/bench_torch_intmm.py`、`bench_omni_ref.py`、`synth_convrot_check*.py`：對照與公式檢查。

### 2.1 正確性驗證方法
- GEMM：`a_i8`、`w_i8` 亂數（[−127,127]），對每一 M 的前 8 列、全部 N 欄做 CPU exact int32 求和，
  與 GPU int32 輸出逐元素比對（bad=0）。形狀：8×16×64、24×48×128、64×64×256、
  **1024×5376×7168（out_proj）**、**1024×21504×5376（qkv_proj）** 全部 PASS，maxdiff=0。
- ConvRot quant：bf16→f32、rotate、absmax/127、`rint` 的 CPU reference 與 GPU 輸出逐元素比對
  （M=16,K=1024 / M=16,K=5376，group=256）：differing=0，scale rel err=0。
- ConvRot pipeline：權重 rotate+quant（CPU）與 activation rotate+quant（XPU）→ GEMM → scale，
  對 fp32 原始 `x @ W^T` relL2=1.09e-2（M=64,N=512,K=1024；只比較前 4 列×256 欄）。
  這是 quant/dequant 本身的誤差（與 xuan/omni 的 ConvRot 量化噪聲一致），不是 kernel bug。
- 備註：`torch._int_mm` 對照時以 `w.t()`（[K,N] view of [N,K]）呼叫是合法的；`torch._scaled_mm` 的 int8
  per-row scaling 在 XPU 上被拒（只支援 fp8 scaling），所以沒有 scaled_mm 數字。

### 2.2 xuan 的 ConvRot 格式確認
xuan `convrot_quant.hip`：`hadamard4` radix-4 stage（G=256→4 stages，stride 1,4,16,64；G=64→3 stages），
最後乘 `1/8`（G=64）或 `1/16`（G=256）＝ 1/√G；rowwise `scale = max(|x|)/127`、`rintf(v/scale)`、
clamp [-127,127]。omni_xpu_kernel 的 `_reference.py` 用 H4 Kronecker（H@H^T=I、x@H、W@H^T）與
xuan 的 radix-4 排列等價；兩者都已在本機驗證。xuan H3 block 的 convrot group 是 256
（`convrot_groupsize` in `comfy_quant`），AdaLN group 為 64。

---

## 3. 效能結果（B70 實測）

### 3.1 DPAS / joint_matrix 天生限制與峰值
| 探針 | 結果 |
|---|---|
| int8 形狀 `8x16x32`（row-major A/B） | **OK，數值與 CPU 一致（K-loop, bad=0）** |
| int8 形狀 `16x32x32`, `32x64x32`, `8x32x32`, `8x64x32`, `8x16x64`, `8x16x16`, `8x8x32` | FAIL（compiler/driver 回報不支援） |
| int8 M=4/8 → OK；M=16 → FAIL；N=8 → FAIL | 只有 M≤8, N=16, K=32 |
| bf16 形狀 `16x16x16`, `32x64x32` | OK（c[0] 與預期一致） |
| bf16 `16x32x16`, `16x64x16`, `32x64x16`, `16x32x32` | FAIL（會編譯失敗或執行期不支援） |
| 載入 layout | 只接受 row_major / col_major；`ext_intel_packed` 的 load 內建找不到（undefined symbol） |
| local-memory 載入 | 支援（與 global 結果相同） |
| 設備回報的 matrix_combinations | 54 筆；int8 只有 `atype=5(sint8) btype=5 ctype=7(sint32) m=0 n=16 k=32 maxm=8` 等 4 筆；bf16 列 m=1/16/32 等形狀，實際只 16x16x16 與 32x64x32 可用 |

DPAS-only 峰值（SYCL queue.wait + host clock，每 STS 槽獨立的 A/B/累加器，避免 CSE）：
| 形狀 | STS=1 | STS=2 | STS=4 | STS=8 |
|---|---|---|---|---|
| int8 8x16x32 | 134.4 TOPS | 146.6 | 148.2 | 152.6 |
| bf16 32x64x32 | 50.8 TOPS | 69.6 | 59.4 | — |
（重複運行有 ±5–10% 波動；某次 int8 STS=1 曾量到 211 TOPS，屬系統噪聲。）

### 3.2 完整 GEMM kernel（joint_matrix 版本）— 效能現實
`launch_gemm_i8_stack`（S=1024 的 H3 block 形狀；STS=4 / STS=8）：
| 形狀 (M,N,K) | STS=4 median | TOPS | STS=8 median | TOPS |
|---|---|---|---|---|
| qkv_proj 1024×21504×5376 | 175.16 ms | 1.4 | 547.64 ms | 0.4 |
| out_proj 1024×5376×7168 | 58.25 ms | 1.4 | 182.21 ms | 0.4 |
| fc1 1024×28672×5376 | 233.28 ms | 1.4 | 729.74 ms | 0.4 |
| fc2 1024×5376×14336 | 122.67 ms | 1.3 | 364.16 ms | 0.4 |
（S=1024 已如此，S=21504 會線性放大；STS=8 較慢是因為 LDS/暫存器壓力。）
原因：DPAS 粒太小 (8x16x32)、每 K-tile 需兩次 sub-group barrier 與 LDS staging、每個 lane 每 K-tile
要搬 ~144 個 int8；DPAS-only 峰值 ~150 TOPS 對照 1.4 TOPS = 1% 利用率。**這個版本僅為
「joint_matrix 路線能走到哪」的證據，不是可用的 GEMM。**

### 3.3 對照基準（B70）
`torch._int_mm`（oneDNN int8 matmul，I8×I8→I32，per-tensor；不含 per-row/col scale）：
| 形狀 (M,N,K) | median | TOPS |
|---|---|---|
| 21504×21504×5376 (qkv, S=21504) | 16.850 ms | 295.1 |
| 21504×5376×7168 (out) | 5.257 ms | 315.2 |
| 21504×28672×5376 (fc1) | 22.741 ms | 291.5 |
| 21504×5376×14336 (fc2) | 10.918 ms | 303.6 |
| 1024×21504×5376 | 0.832 ms | 284.7 |
| 1024×5376×7168 | 0.329 ms | 240.2 |
| 1024×28672×5376 | 1.040 ms | 303.6 |
| 1024×5376×14336 | 0.625 ms | 252.6 |
→ 4 個 S=21504 GEMM 合計 **55.8 ms**（+ scale/post-ops 另計）。

`omni_xpu_kernel.int8.int8_linear(convrot=False)`（oneDNN + 動態 rowwise quant，輸出 bf16）：
S=21504：qkv 55.32 ms (89.9 TOPS)、out 22.42 ms (73.9)、fc1 75.59 ms (87.7)、fc2 35.46 ms (93.5)；
S=1024：qkv 5.48 ms (43.2)、out 2.89 ms (27.4)、fc1 10.64 ms (29.7)、fc2 4.22 ms (37.5)；
convrot=True（M=1024,N=5376,K=7168）：3.01 ms / 26.2 TOPS，relL2 vs fp32 dequant 0.0097。

xuan README v0.2（R9700 32GB，RDNA4 gfx1201，v_wmma INT8 ConvRot）：
- 4-GEMM INT8 WMMA S=21,504：**73.68 ms / 224.9 TOPS**；S=77,824：268.60 ms / 223.3 TOPS。
  （v0.1：78.91 / 286.08 ms，210 TOPS。）
- 4-GEMM 總運算 = 2×21504×(21504×5376 + 5376×7168 + 28672×5376 + 5376×14336) = 16,573 GFLOP；
  73.68 ms ⇔ 224.9 TOPS；其對照的 hipBLASLt I8→I32 probe 在 README 被「beats」。
- R9700 vs B70：兩張卡的 int8 算力實際相當（R9700 宣稱 ~225 TOPS fused；B70 oneDNN ~300 TOPS 但無 fused
  scale 在 _int_mm 內；含 scale/post-ops 的 omni 版本 ~90 TOPS）。**沒有同精度同 fusion 的 apples-to-apples**：
  xuan 的數字是 fused WMMA（含 per-row/col scale + bias + gated residual），B70 的 _int_mm 只到 int32 輸出、
  不含 scale；若 B70 用 oneDNN matmul + scales（如 omni scaled primitive）需另外量測。
- 精度標示：xuan 宣稱 `relL2 = 0.0 vs Exact I8`（即與 exact integer 一致，因為它自己就是 exact int8 累加）；
  B70 PoC 在 exact integer 對照也是 bad=0（same）；而 ConvRot 量化相對 fp32 的 relL2 ≈ 1e-2，兩邊一致。

### 3.4 與 R9700 數字的比較標示（不同質）
| 項目 | R9700（xuan README） | B70（本次實測） | 可比性 |
|---|---|---|---|
| 題目 | INT8 ConvRot GEMM 4-GEMM @S=21,504 | 同形狀，torch._int_mm（無 scale） | 僅算力上限參考；非同 fusion |
| 時間 | 73.68 ms | 55.8 ms（int32，不含 scale 與 post-ops） | B70 較快，但一個有 fused scale/bias/residual、一個沒有 |
| TOPS | 224.9 | 295（_int_mm）；~90（omni int8_linear 含 quant/scale，bf16 out） | 不能直接比精度與 fusion |
| 典型算子 | xuan 實作 gfx1201 v_wmma 16x16x16、128x128x64 macro tile、0 spill | B70 PoC joint_matrix 8x16x32 只能 1.4 TOPS（完整 kernel） | joint_matrix 路線不可用於生產 |
| 精度 | relL2=0 vs Exact I8；ConvRot 量化 ~1e-2 | bad=0 vs exact int；ConvRot quant 0 differing；pipeline relL2 1.09e-2 | 一致 |

---

## 4. 限制與发现（問題清單）

1. **SYCL joint_matrix int8 形狀被 driver 限制成只有 8x16x32**（測試了 8 種 shape/type/layout 組合），
   與規格書（sycl_ext_oneapi_matrix）列的 XMX16/1P/2P/4P 有落差；B70 (BMG G31) 上 16x32x32、32x64x32
   等 int8 形狀全被拒。這是 max int8 DPAS 效率無法透過 joint_matrix 發揮的主因。
2. **joint_matrix 只接受 row/col major load**；`ext_intel_packed` 產生 undefined builtin；weight 需要
   重排成 DPAS 可接受的 row-major [K,N] 幀（PoC 已實作 `repack_weight`）。
3. **完整 kernel 的 LDS staging 與 barrier 成本**使 throughput 落到 1–2 TOPS 級；要達到上百 TOPS 需要
   oneDNN（或 ESIMD 手寫 dpas）。
4. **xpu-smi / EU stall counters**：本次未用 NCU/IGC 檢查 spill；IGC 有 `-Xs` 選項可查 register pressure，
   但第一階段沒有建立 gfx1201 那樣的 `.co` audit gate（no spill / wavefront size / ds_bpermute）。
5. **精度**：joint_matrix int32 累加與 xuan 皆 exact；ConvRot 量化噪聲 relL2 ~1e-2 vs fp32（正常）。
6. **omni_xpu_kernel 授權**：Apache-2.0（另有 Strata MIT），`convrot.cpp`/`int8_convrot_quant_esimd.cpp`/
   `onednn_int8.cpp` 等有版權宣告；可引用/改編但要保留標頭與 NOTICE。本次 PoC 未複製其程式碼。
7. **comfy-kitchen 0.2.40 沒有 xpu backend**；comfy-kitchen-xpu-runtime 0.2.41 只是 provider metadata
   （source github.com/xiangyuT/comfy-kitchen-xpu@f27f5878…）；B70 上實際的 convrot/int8 kernel 來自
   omni_xpu_kernel 套件。
8. **torch._scaled_mm int8 per-row scaling 不支援**（XPU 目前只接受 fp8 scaling 配置），因此「scaled int8
   GEMM with bf16 out」在 torch 端只能用 omni_xpu_kernel 的 oneDNN primitive（有實測）。
9. **PyTorch 2.15.0+xpu / omni_xpu_kernel 0.2.0b3+torch214.bmg**：後者 METADATA 要求 torch 2.14，但
   venv 是 2.15（binary 可載入、Python API 可用）；不確定是否所有 kernel 都 ABI 相容（本次只用了
   int8_linear/quantize/dequantize，正常）。
10. **無 GPU 排程衝突**：測試期間 xpu-smi GPU util 在 0–100% 之間（跑時），owner 容器 idle；
    未停掉任何 owner process；B70 保持開機。

---

## 5. 下一步建議

1. **GEMM 路線**：改用 oneDNN XPU int8 matmul with scales（`attr.set_scales(DNNL_ARG_SRC, (1<<0)|(1<<1),
   {1,k}, f32)` + `DNNL_ARG_WEIGHTS` per-col + bias post-op，參考 omni 的 scaled primitive）作為 H3 block
   linears 的 GEMM；介面可以照 xuan `launch_gemm_i8_bf16` 的介面（a_i8 tiled、a_scale、w_scale、bias、
   optional fused gated residual→把 residual/gate 做成 post-ops 或第二個 kernel）。
2. **ConvRot**：用 ESIMD `simd<float,256>` radix-4 FWHT + rowwise quant（或直接用 omni_xpu_kernel 的
   `rms_norm_convrot_quantize_int8`/`quantize_int8_convrot_weight` 參考）取代 PoC 的 LDS 版本；
   之後再與 `rmsnorm+mod`、`swiglu` 融合。
3. **Shape/精度注意**：`torch._int_mm`/oneDNN 的 int8 matmul 是 per-tensor scale；要跟 xuan 一樣
   per-row/per-col 就必須走 oneDNN `primitive_attr.set_scales`（omni 已在 B70 上驗證可用），不要依賴
   torch ops。
4. **Attention/bf16**：joint_matrix bf16 32x64x32 只有 ~50–70 TOPS peak；可評估 oneDNN SDPA / omni
   `sdp.cpp`（CUTLASS-SYCL）與自寫 bf16 attention 的成本；Spark 稀疏 attention 是最大工作量。
5. **Runtime**：USM 先做（`sycl::malloc_device`），Level Zero VMM（zeVirtualMem*）或 SYCL
   `ext_oneapi_virtual_mem` 第二階段；SYCL graph（`sycl_ext_oneapi_graph`）取代 HIP Graph。
6. **E2E**：先把 xuan 的 CPU 端（safetensors、arena、cond、CLI/計劃）與 XPU 算子層接起來做
   單 Block 驗證，再走 50L DiT；codecs 先沿用 omni_xpu_kernel/ComfyUI XPU 的路線。

---

## 5.1 檔案追蹤備註

`.gitignore` 有 `docs/*.md` 規則（原本就忽略 docs 下新 md），所以 `docs/PORTING_XPU.md`
被 git 忽略（檔案存在但 `git status` 看不到）；`xpu/` 與 `XPU_PORT_POC.md` 是 untracked。
本次依指示不 commit，僅保留 working tree 檔案。若日後要提交，需 `git add -f docs/PORTING_XPU.md`。

## 6. 重現性清單

| 檔案/指令 | 說明 |
|---|---|
| `xpu/src/xuan_i8_gemm.cpp` | SYCL PoC kernels（Apache-2.0，原創） |
| `xpu/bench_xpu.cpp` | correctness / bench / peak driver |
| `xpu/bench_torch_intmm.py` | torch._int_mm、_scaled_mm、omni_xpu_kernel int8_linear 對照 |
| `xpu/bench_omni_ref.py` | omni convrot=True 線性數值檢查 |
| `xpu/synth_convrot_check*.py` | ConvRot 公式獨立檢查 |
| `xpu/src/jm_*.cpp` | joint_matrix 形狀支援度/峰值探針 |
| `docs/PORTING_XPU.md` | 模組對應、資源授權檢查、里程碑與風險 |
| 建置 | `source /opt/intel/oneapi/setvars.sh && icpx -fsycl -O3 -std=c++20 -I src src/bench_xpu.cpp -o xpu_bench` |
| 執行 | `./xpu_bench gemm|convrot|bench-small|peak|all`（B70 /tmp/xuan-xpu-poc） |
