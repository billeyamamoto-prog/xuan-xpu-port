# xuan XPU PoC（第一階段）

這是 xuan 移植到 Intel XPU 的第一階段 PoC：在 B70（Intel Arc Pro B70，BMG G31）上以
oneAPI DPC++/SYCL 驗證 xuan 的 **INT8 ConvRot GEMM 路徑**（含 ConvRot activation rotation +
rowwise INT8 量化）與相關的 `joint_matrix` 形狀限制。規劃文件：`docs/PORTING_XPU.md`；
實測報告：`XPU_PORT_POC.md`。

> 本目錄完全 independent，不修改原本的 HIP 專案（`CMakeLists.txt`、`src/` 等）。
> 所有測試都建立在 B70 的 `/tmp/xuan-xpu-poc` 工作區與本目錄的原始碼。

## 檔案

| 檔案 | 用途 |
|---|---|
| `src/xuan_i8_gemm.cpp` | SYCL kernels：`launch_gemm_i8_tiles`（correctness：DPAS 8x16x32 int8 GEMM）、`launch_convrot_quant`（FWHT rotation + rowwise INT8 量化）、`launch_scale_bf16`（scale/bias epilogue）、`launch_gemm_i8_stack`（STS 堆疊 throughput kernel） |
| `bench_xpu.cpp` | Host driver（同 `src/` 目錄下）：正確性（exact CPU int matmul 對照）、ConvRot 對照、效能 bench、DPAS 峰值 probe |
| `bench_torch_intmm.py` | `torch._int_mm` / `torch._scaled_mm` / `omni_xpu_kernel.int8_linear` 對照基準 |
| `bench_omni_ref.py` | `omni_xpu_kernel` convrot=True linear 的數值檢查 |
| `synth_convrot_check*.py` | ConvRot 公式（Hadamard/scale）在 torch 上的獨立檢查 |
| `src/jm_*.cpp`, `src/syn_*_smoke.cpp` | `joint_matrix` 形狀/支援度/峰值探針（報告引用的量測依據） |

## 建置與執行（B70）

```bash
ssh b70
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-poc            # 工作目錄（複製自本目錄 src/ 與 bench_xpu.cpp）
icpx -fsycl -O3 -std=c++20 -I src src/bench_xpu.cpp -o xpu_bench

./xpu_bench gemm         # 正確性：int8 GEMM 100% 對照 CPU exact integer matmul
./xpu_bench convrot      # 正確性：ConvRot quant 對照 CPU reference
./xpu_bench bench        # 效能：S=21504 的 4 個 H3 GEMM 形狀（時間較長）
./xpu_bench bench-small  # 效能：S=1024 形狀
./xpu_bench peak         # DPAS 峰值（int8 8x16x32、bf16 32x64x32）
./xpu_bench all

# Python 對照（owner 的 venv，不要修改）
/home/imbelliz/h3-intel/.venv-xpu/bin/python bench_torch_intmm.py all
/home/imbelliz/h3-intel/.venv-xpu/bin/python bench_omni_ref.py
```

CMake（可選；同樣是 independent 的）：

```bash
cmake -S xpu -B /tmp/xuan-xpu-poc/build -G Ninja
ninja -C /tmp/xuan-xpu-poc/build
```

---

# 第二階段（phase 2）：oneDNN INT8 GEMM + ESIMD ConvRot

實測報告：`XPU_PORT_PHASE2.md`（工作樹根目錄）。程式與文件在 `xpu/src/`、`xpu/phase2/`。

| 檔案 | 用途 |
|---|---|
| `src/xpu_i8_gemm.cpp` | oneDNN scaled INT8 GEMM（原創）：`xpu_i8_gemm_bf16/f32/f16`、`xpu_i8_gemm_probe`、`xpu_i8_gemm_stats`；per-row activation scale（grouped scales）+ per-col/scalar weight scale + bias + optional residual post-op；bf16/f32 輸出；primitive cache；`dnnl::sycl_interop` engine/stream |
| `src/convrot_quant_esimd.cpp` | ESIMD `simd<float,256>` radix-4 FWHT + rowwise INT8 quant（原創）：`launch_convrot_quant_i8`（bf16 in；G=256/64；可選 SiLU）、`launch_convrot_quant_i8_f32` |
| `src/p2_bench.cpp` | 第二階段 driver：gemm-check / convrot-check / gemm-bench / convrot-bench / e2e / e2e-bench4 / e2e-gated / block0-mlp / qkv-rope / block0-attn-out / dump-gemm / dump-convrot |
| `phase2/build_p2.sh` | 建置（`icpx -fsycl -O3 -std=c++20`，link oneAPI dnnl 2026.1 `libdnnl.so.3`） |
| `phase2/p2_results.log` | 完整量測 log（本報告數字依據） |
| `phase2/make_real*.py`, `compare_*.py`, `convrot_ref_mlp.py`, `omni_real_mlp.py`, `contrast_plain.py`, `bench_omni_convrot.py`, `probe_rotw2.py`, `test_block0_convrot.py` | 真實 checkpoint block-0 權重的抽取/比對、omni 對照 |

建置與執行（B70）：

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p2
icpx -fsycl -O3 -std=c++20 -I src src/p2_bench.cpp -o build_p2 \
  -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
  -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib
./build_p2 gemm-check && ./build_p2 convrot-check
P2_ITERS=20 P2_S=1024 ./build_p2 gemm-bench
P2_ITERS=10 P2_S=21504 ./build_p2 gemm-bench
P2_ITERS=15 ./build_p2 e2e-bench4
P2_DIR=/tmp/xuan-xpu-p2/real P2_S=1024 ./build_p2 block0-mlp
```

要點（詳見 `XPU_PORT_PHASE2.md`）：
- S=21504 4 個 H3 linear（ConvRot quant + scaled GEMM + bias + bf16）合計 **60.7 ms（273 TOPS）**；
  S=1024 合計 **4.3 ms（185 TOPS）**。純 GEMM（無 quant）54.2 ms / 2.85 ms。
- ConvRot ESIMD quant 對 CPU reference **0 differing**（G=256/64），M=21504,K=5376 1.29 ms（269 GB/s）。
- oneDNN 選 `jit:gemm:any`；f32 輸出 relL2 ≈ 5e-8 vs fp64 參考，bf16 輸出 ≈ 1.6e-3（舍入）。
- 單一 block-0 部分驗證：MLP ConvRot 路徑 vs fp32 relL2 2.36e-2（torch emulation 2.359e-2；omni convrot 2.49e-2）；
  qkv→RMSNorm+RoPE 8.95e-3（vs emulation 7.2e-4）；attention 以 torch SDPA 參考、out_proj+residual 1.15e-2。
  未 port：XPU attention kernel、fused RMSNorm+mod+ConvRot、fused SwiGLU+ConvRot、AdaLN。

---

# 第三階段（phase 3）：單一完整 H3 Block（AdaLN、fused ConvRot prologues、dense attention）

實測報告：`XPU_PORT_PHASE3.md`（工作樹根目錄）。程式與文件在 `xpu/src/`、`xpu/phase3/`。

| 檔案 | 用途 |
|---|---|
| `src/adaln_xpu.cpp` | AdaLN（curve-form）：`adaln_curve_lookup`、`adaln_linear_f16`（F16 K=8 GEMV）、`adaln_split6` |
| `src/fused_prologue_esimd.cpp` | ESIMD fused prologues：`launch_fused_rmsnorm_mod_convrot_quant_i8`（MODE 2）、`launch_fused_swiglu_convrot_quant_i8`（MODE 1）、`launch_convrot_quant_i8_fused`（MODE 3 SiLU / MODE 0 plain；G=256/64） |
| `src/attn_dense_sycl.cpp` | Dense bf16 attention（SYCL，naive online-softmax；語意同 xuan `launch_attn_dense_wmma`） |
| `src/attn_flash_sycl.cpp` | Flash-style dense attention v4（subgroup 32 lanes/row；數值未驗證，參考用） |
| `src/p3_bench.cpp` | driver：adaln-check/bench、prologue-check/bench、attn-check/bench、block-check/fp32/bench（P3_STAGES=1 印 stage 時間） |
| `phase3/make_p3_real.py` | 從真實 checkpoint 抽 block-0 權重 + torch fp32 full-block 參考（curve-form AdaLN、segments、cos/sin） |
| `phase3/build_p3.sh` | 建置（同 phase 2 旗標） |
| `phase3/p3_results.log` | 完整量測 log |

要點（詳見 `XPU_PORT_PHASE3.md`）：
- checkpoint 是 **curve-form AdaLN**：`adaln_t_table` [1025,8] + `adaln_proj` F16 [96768,8]（K=8；不是 xuan
  unpruned 的 INT8 ConvRot K=2688/G=64）；ComfyUI 語意 `t_emb=lerp(table[i0],table[i0+1],frac)` → linear（無 SiLU）
  → view `[M*3,6*H]` → chunk(6) = shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp。
- AdaLN XPU：curve lookup+GEMV relL2 7.3e-8 vs fp64 ref、split6 逐位一致、M=2 0.034–0.05 ms。
- fused prologues：ESIMD 原創；rmsnorm+mod+convrot **0 differing**、swiglu+convrot 0（K=1024）/ 1 of 28672（K=14336）；
  S=21504：0.86 ms（~400 GB/s）/ 3.41 ms（361 GB/s）。
- dense attention：XPU SYCL kernel 正確（vs fp32 1.02e-3 @S=64）但慢（S=1024 50.5 ms；torch SDPA(XPU) 0.36 ms）。
- **完整單一 H3 block（真實 block-0，int8 ConvRot 路徑）**：S=64 relL2 **3.46e-2**、S=1024 **3.49e-2** vs fp32 參考；
  時間 S=64 **1.33 ms**、S=1024 **54.6 ms**（其中 attention kernel 50.6 ms；不含 attention ~4.0 ms）。
- 未 port：Spark 稀疏 attention、tiled_a、fused gated residual in GEMM、chunked attention；omni SDP 在 venv 無法呼叫。
