# XPU 第二十三階段：NIMNIM fast-path 安全 GPU 小 shape 驗證（xpu-vae-perf-opt 優先，item 93）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE22.md`（兩個 NIMNIM 模組整合進 snapshot、63/63 BUILT、host tests 87/0 + 38/0、ctest 16/16、全程無 GPU kernel、Engine reset=21）。

**本階段結果一句話**：`xpu-vae-perf-opt` 的 BF16 fast path 在 B70 上以極小合成
shape、單 process/單 queue 逐 op 做 GPU smoke：**9/9 通過（relL2 0 ~ 2.3e-3、
finite、fast path 確定被走）**；過程中抓到並修正 **3 個 fast-path 實作 bug**
（convT1d dst stride、attn_projection per-channel bias、bias==nullptr 的 USM
檢查會誤擋導致所有無 bias 呼叫靜默 fallback），修正 patch 在
`xpu/phase23/patches/`，修正後全部重跑 9/9 PASS。**F16 conv3d 觸發 L0 driver
GPF + 2 次 xe Engine reset（reset 21→23）→ 依停止規則立刻停手**，之後未再送任何
kernel：`xpu-sparse-attn` 的 64 KiB SLM XMX fused kernel **沒有在 GPU 啟動**，
連同 F16 路徑和「其他模組」一併列 Phase 24。B70 保持開機、GPU idle、owner 容器
healthy、0 zombie。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源/快照** | `xpu/phase22/snapshot/` → B70 `/tmp/xuan-xpu-p23`（整份 4.5 MB，不動 bot-2、不 commit）。本階段工作副本在 B70 `/tmp/xuan-xpu-p23`（含 build/logs），**保留供核對**（可 `rm -rf` 清掉）。 |
| **工具鏈** | B70：oneAPI 2026.2（icpx）、oneDNN 2026.1（`/opt/intel/oneapi/dnnl/2026.1`，libdnnl.so.3.13）、cmake 3.28.3；`source /opt/intel/oneapi/setvars.sh`。 |
| **device query**（`devprobe`，無 kernel submit） | `device=Intel(R) Arc(TM) Pro B70 Graphics`；`max_work_group_size=1024`；`max_work_item_sizes=[1024,1024,1024]`；`max_compute_units=256`；**`local_mem_size=131072`（128 KiB）**；`global_mem_size=34242297856`；sub-group sizes 16/32。 |
| **vpo BF16 fast path GPU smoke（修正後）** | **9/9 PASS**：conv3d 0.0 / conv1d 0.0 / convt1d 2.32e-3 / linear 0.0 / attention 2.22e-3 / attention_causal 2.12e-3 / swiglu 0.0 / rvq 0.0（codes exact） / attnp 0.0；全部 finite；全部 module 回傳 true（= fast path 真的跑；log 的 relL2≠999 即 ok=true——`fastpath=` 欄位是後來才加到 printf，`all_ops_afterfix.log` 那批是在它之前）→ 非 silent fallback。 |
| **抓到並修的 3 個實作 bug** | ① conv_transpose1d dst stride `{2,1}`→`{2,oL}`（relL2 1.24→2.3e-3）。② attn_projection bias descriptor 用 `{1,N}`（N=Ta）→ 應為 per-channel `{M,1}` strides `{1,0}`（relL2 0.58→0，並修掉對 `bias[C]` buffer 的 OOB 讀）。③ `ptrs[4]={…,bias,…}` + `bias?4:3` 在 bias==nullptr 時檢查到 null 而非 dst → conv3d/conv1d/convT1d/gemm_impl 無 bias 全部 fail 靜默 fallback（ok=0，err "pointer 2 is not device USM"）→ 改 `{…,dst,bias}`。patch：`xpu/phase23/patches/p23_vpo_gpu_smoke_fixes.patch`。 |
| **F16 conv3d（opt-in `VaePrecision::F16`）** | **FAIL + 事故**：第一次跑 relL2=2.55e3、finite=NO、`f16_output_check` 竟然回 true（非有限輸出不拒絕）；第二次同 binary 觸發 **libze_intel_gpu.so 的 general protection fault** + **2 次 xe Engine reset（bcs、0xc001ff8e0000 / 0xc001ffd40000，reset 21→23）**，之後 `munmap_chunk(): invalid pointer` core。依停止規則停止 GPU 工作。F16 路徑列 Phase 24，F16 模式在 callers 保持關閉（預設仍 BF16）。 |
| **xpu-sparse-attn** | **GPU 未啟動**（連 scalar/fallback 也不能避免 64 KiB SLM：三個 local_accessor 在 `launch_attn_sparse_xpu` 無條件配置）。靜態/資源檢查：SLM 65536 B 恰為 64 KiB（device local_mem_size 131072 → 50%）；gws=num_wgs×256 ≤ 384×256=98304；lws=256 ≤ 1024；`sparse_xmx_available()` 會回 true（131072 ≥ 65536）；SPIR-V Workgroup SC=4×5、CooperativeMatrixMulAddKHR×5、ControlBarrier×20。**kernel local_mem_size 無法用 SYCL 2026.2 查**（無 info trait；zeKernelGetProperties 需 kernel handle，匿名 lambda 未 submit 前 get_kernel_ids()=0）→ 只有「64 KiB < 128 KiB 剛好一半」這項靜態證據；加上本階段 F16 引擎 reset 停止條件 → **列 Phase 24**。 |
| **其他模組** | `xpu-xmx-kernels` / `xpu-conditioning` 本階段**未做** GPU smoke（停止條件後不動 GPU；其 GPU kernel 安全 gate 未驗）→ 列 Phase 24。 |
| **事故** | ① F16 conv3d：L0 驅動 GPF + 2 個新 engine reset（reset 21→23）→ 停止 GPU 工作。② 一個 ad-hoc debug 程式（`nobias_dbg`）的 **host（CPU）segfault**（我自己測試程式的 bug：直接寫 malloc_device 指標）→ 無 GPU reset。詳見 §4。 |
| **B70 狀態** | 開機（uptime 連續、無 reboot）、GPU idle 0%、0 zombie、owner 容器 healthy、SSH 正常、reset 計數 **23**（21 legacy + 2 本階段）。`/tmp/xuan-xpu-p23` 保留供核對。 |
| **交付** | `XPU_PORT_PHASE23.md`（本檔）、`xpu/phase23/snapshot/`（phase22 snapshot + 本階段 patch 套用後）、`xpu/phase23/patches/p23_vpo_gpu_smoke_fixes.patch`、`samples/p23_gpu_vae/{README.md,scripts/,logs/}`。**無 commit**。 |

---

## 1. 來源、快照與安全前置

1. **快照**：`xpu/phase22/snapshot/`（4.5 MB，80 個項目）→ `/tmp/p23snap.tar` → B70 `/tmp/xuan-xpu-p23/`（4.5 MB）。本階段所有編譯/執行都在 B70 `/tmp/xuan-xpu-p23/p23_smoke/` 與 `/tmp/p23bins/`；未改 owner venv / `~/h3-intel` / 系統套件。
2. **B70 安全前置（`logs/b70_safety_before.txt`）**：2026-12-23 19:59 CST、uptime 1 day 3h19（無 reboot）、xpu-smi GPU Util 0%、Compute 0%、GPU Mem 228 MiB、Power 59 W、`dmesg | grep -c "Engine reset"` = **21**、zombie 0、healthy 容器 3、ss 正常。
3. **規則**：一個 process 只能一個 queue（in-order）；device USM 分配 + `malloc_host` pinned staging；自訂 kernel 經 `for_each_1d` chunk ≤ 98,304 WI；一次只跑一個 GPU 工作；每次跑前後檢查 xpu-smi / dmesg / zombie / docker；任何 reset/crash 立即停手。
4. **`run_smoke_op.sh`**：pre（xpu-smi/xpu-smi mem/uptime/zombie/healthy/reset_count）→ `timeout 180 /tmp/p23bins/smoke_vpo <op>` → post；若 reset 增加 → rc 99（STOP）並列 dmesg tail；若 zombie 增加 → rc 98。`set -u` 不能放在 `source setvars.sh` 之前（setvars 會踩 unbound variable）— 已調整順序。

---

## 2. 靜態核對（先做，再逐 op GPU smoke）

### 2.1 oneDNN API / descriptor / stride（vae_perf_opt.cpp 對 oneDNN 2026.1）

| 檢查 | 結果 |
|---|---|
| `dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())` | 可建立（runtime 沒 throw）；engine 只建一次（mutex + `rt.ready`），第二個 device 會 fail → fallback。 |
| `dnnl::sycl_interop::make_stream(eng, q)` | 可建立；每次 call 建新 stream，in-order queue 上依序跑。 |
| `q.is_in_order()` | `onednn_begin` 檢查；我們用 `queue{property::queue::in_order{}}` → 通過。 |
| `get_pointer_type(p, q.get_context())` USM 檢查 | host pointer 會被拒（見 §3.3 的 null-bias bug）；device USM 通過。 |
| `attr.set_scratchpad_mode(user)` + `pd.scratchpad_desc().get_size()` | conv3d 小 shape：scratchpad 1344 B（bf16 與 f16 相同）；workspace 嚴格檢查（`workspace_ok(kFlagRegion + scratchpad_bytes)`、`scratch_ok`）。 |
| conv3d 描述子 | `src ncdhw {N,C,T,H,W}`、`wei oidhw {Cout,C,Kt,Kh,Kw}`、`dst ncdhw`、gpu `jit:ir` impl（`pd_inspect`），bias `{Cout}` tag `a`。**BF16 數值正確（relL2 0）**。 |
| conv1d 描述子 | `ncw` / `oiw` / `ncw`，bias `{Cout}`。BF16 正確（relL2 0）。 |
| convT1d 描述子 | **原 `dst_md` strides `{2,1}` 錯**（見 §3.1）→ 修成 `{2,oL}`；其餘：src `{L,C}` strides `{1,L}`、wei `{C,Cout}` strides `{Cout*Kw,Kw}`、bias `{1,Cout}` strides `{Cout,1}`、`append_sum(1.0f)` post-op、`q.memset` 歸零、tap 0 帶 bias / tap>0 帶 sum → 修正後數值正確（relL2 2.3e-3）。 |
| gemm_impl（linear / attn_projection / swiglu） | `a_md {M,K}` strides `{lda,1}`；`b_md {K,N}` 顯式 strides `{sb_k,sb_n}`；`c_md {M,N}` strides `{ldd,1}`；`aux` bias descriptor（見 §3.2/§3.3）。`matmul_probe` 用同一組 explicit-stride descriptor 算 attnp shape：relL2 1.86e-3（基準正確）；bias `{1,N}` 版本 1.53e-3。 |
| attention（batched 3D matmul ×2） | `a_md {H,BQa,D}` strides `{D,H·D,1}`、`b_md {H,D,BKa}` strides `{D,1,H·D}`、`s_md {H,BQa,BKa}` f32 strides `{BQ·BK,BK,1}`；PV 對稱；有 `append_sum(1.0f)`。小 shape GPU 正確（relL2 2.2e-3）。 |
| swiglu | gemm 3 次（gate、up: f32 out；down: bf16 out）+ `silu_mul_epilogue`；`bias_md {1,N}`; `w1/w2 {F,dim}` strides `{1,dim}` `w3` 同；relL2 0。 |
| rvq | 自訂 SYCL kernel，device USM pointer 檢查；codes exact + quant_out 0。 |
| work-item cap | `for_each_1d` chunk ≤ 98,304；`configure()` 驗 `max_batch_items ∈ [1,98304]`。 |
| workspace bounds | `*_workspace_bytes` helpers（conv3d 8 MiB+、attention 4 MiB+、swiglu tile+2 MiB…）→ 我們乘上確實夠；太小會回 false（不 crash）。 |

### 2.2 本階段靜態檢查發現的 3 個實作 bug（先靜態定位，再 patch，再 GPU 重跑）

見 §3。

---

## 3. 逐 op GPU smoke 矩陣（修正後；合成資料）

**判讀**：`fastpath=TAKEN` 表示 `VaePerfOptXpu::<op>` 回傳 true → fast path 真的有跑（不是 fallback）；`relL2/maxabs` 對照 host 參考（`ref_conv3d_bf16` / `ref_conv1d_bf16` / `ref_attention_bf16` / `ref_rvq_quantize_bf16` 或本 driver 的參考）；`finite` 檢查 bf16 值 isfinite。
（`fastpath=` 欄位是在修正後那批 all_ops 之後才加到 RESULT 行的；`all_ops_afterfix.log` 的 9 行沒有這個欄位，但 relL2 都不是 999（smoke 在 ok==false 時印 999）→ 全部 ok=true。`conv3d_f16` 與其後的 log 有 `fastpath=` 欄位。）

| op | shape | 修正後 relL2 | maxabs | finite | fastpath | 結果 | GT~ / 時間 | 備註 |
|---|---|---|---|---|---|---|---|---|
| conv3d | N=1,C=2,T=4,H=6,W=6, Cout=2,Kt=Kh=Kw=2, bias | 0.0000e+00 | 0.0000e+00 | yes | TAKEN | PASS | 22.9 ms | oneDNN conv3d `jit:ir`；bit-exact。 |
| conv1d | N=1,C=2,L=7, Cout=2,Kw=3, bias | 0.0 | 0.0 | yes | TAKEN | PASS | 24.3 ms | |
| conv_transpose1d | N=1,C=2,L=4, Cout=2,Kw=3, bias；out_L=2(L−1)+Kw=9 | 2.3178e-03 | 1.9531e-03 | yes | TAKEN | PASS | 18.8 ms（首跑 394 ms 含 prim 建立/JIT） | **修正 stride 後**；之前 1.24。 |
| linear | M=4,K=8,N=6, bias | 0.0 | 0.0 | yes | TAKEN | PASS | 9.4 ms | |
| attention（非 causal） | Sq=Sk=8, H=1, D=16 | 2.2194e-03 | 9.7656e-04 | yes | TAKEN | PASS | 9.6 ms（首跑 131 ms） | Sq=Sk=8 → BQa=8, BK=64（tile pick：最小 BK=64）→ S 8×64、softmax_rows 8 WI + 2×matmul + normalize。 |
| attention（causal） | Sq=Sk=8, H=1, D=16, causal | 2.1218e-03 | 1.9531e-03 | yes | TAKEN | PASS | 19.8 ms | causal mask 正確。 |
| swiglu | seq=4, dim=8, F=6, bias 1/2/3 | 0.0 | 0.0 | yes | TAKEN | PASS | 19.2 ms | 3 matmul + silu_mul epilogue。 |
| rvq | B=1, latent=4, Ta=2, nq=2, codebook 4×2 | 0.0 | 0.0 | yes | TAKEN | PASS（codes_exact=yes） | 1.6 ms | int32 code 完全相等。 |
| attn_projection | B=2, D=4, C=3, Ta=5, weight [C,D], bias [C] | 0.0 | 0.0 | yes | TAKEN | PASS | 59.0 ms | **修正 bias_over_m 後**；之前 relL2 0.58。 |
| conv3d **F16** | 同 conv3d 但 `VaePrecision::F16` | 2.55e+03 | 1.97e+04 | **NO** | TAKEN | **FAIL + 事故** | 23.8 ms（第一跑）→ 第二跑 L0 GPF + 2 engine reset | 見 §4。 |

**「fast path vs silent fallback」**：每個 op 的 PASS 行是 module 回傳 true（= fast path 真的跑）。**若回 false 則會是 FALLBACK**（例如 null-bias bug 的情況，見 §3.3 的 ok=0），此時 smoke 的 relL2 會是 999 並印 FAIL（err 經 report 的 extra 欄位）。修正後 9/9 皆 ok=true。

**修正前後對照**（`logs/before_fix_recorded_values.txt`）：
- convT1d：1.2102e+00 →（參考修正）1.2395e+00 →（stride 修正）2.3178e-03。
- attnp：5.8012e-01 →（bias_over_m 修正）0.0。
- null bias：`linear_bf16`/`conv1d_bf16` 回 ok=0 `err=…: pointer 2 is not device USM …` → 修正後 ok=1。

### 3.1 Bug 1：conv_transpose1d dst descriptor stride `{2,1}` → `{2,oL}`

- `conv_transpose1d_onednn` 把 dst 描述成 `dims{L,Cout} strides{2,1}`；但 caller 的實際 layout 是 `out[n,oc,i*2+k]`（`[N,Cout,oL]`，`oL=2(L−1)+Kw`）。
- 用 `{2,1}`：元素 (i,oc) 被寫到 `2i+oc`——oc=1 會撞進 k=1 的位置（而 k=1 的 sum tap 又會再寫進去）。Smoke 看到 `oc=1` 整段被覆蓋、其餘位置錯亂（relL2 1.24）。
- 修：`strides{2, oL}`（`k + 2i + oc*oL`，正好是 `oc*oL + (i*2+k)`；base 仍是 `output + n*Cout*oL + k`）。修後 relL2 2.3178e-03（bf16 捨入級），bf16 與 k 疊加（`append_sum`）都正確。
- 附註：`bias_md {1,Cout}` strides `{Cout,1}` 在修正後只加到 `i*2`（k=0 tap）——與「bias 只掛在 k==0 的 matmul」的設計一致。

### 3.2 Bug 2：attn_projection 的 bias 維度錯了（per-channel，不是 per-column）

- API：`attn_projection_bf16(q, x[B,D,Ta], B, D, C, Ta, weight[C,D], bias[C], y[B,C,Ta])`。
  輸出是 `y[b,c,t] = Σ_d x[b,d,t]·W[c,d] + bias[c]`——bias 是 **per-channel (M=C)**。
- 實作走 `gemm_impl(q, weight, C, D, D, x_b, Ta, 1, Ta, bias, y_b, Ta, …)` → M=C、N=Ta、K=D；而 `gemm_impl` 的 bias descriptor 是 `{1,N}` strides `{N,1}`（= per-column，對應 `linear` / `swiglu` 的 out-feature 方向）。
  → 它讀 `bias[0..Ta-1]`（從 `C` 個元素的 buffer 讀 `Ta` 個，**OOB read**），並把錯的 bias 加到錯的位置（smoke：relL2 0.58）。
- 修：`gemm_impl` 加一個 `bool bias_over_m=false` 參數；true 時 `bias_md = dims{M,1}` strides `{1,0}`（per-row broadcast，對 N 廣播），cache key 加 `+bm`；`attn_projection_bf16` 傳 true。
- 驗證：`bias_probe` 先證明 oneDNN 接受 `{M,1}` strides `{1,0}`（及 `{1,1}`）且數值正確（relL2 1.49e-3）；修後 attnp relL2 **0.0**。
- 註：這條路徑原本是 ONE-DNN bias 直接掛在 matmul；修法不改 API、仍單一 primitive。

### 3.3 Bug 3：bias==nullptr 時 USM pointer 檢查檢查錯位置 → 無 bias 的 fast path 全部靜默 fallback

- 四處（conv3d / conv1d / convT1d / gemm_impl）都是 `ptrs[4] = {a, b, bias, dst}; onednn_begin(..., ptrs, bias ? 4 : 3)`。
  當 `bias == nullptr`：`n=3` 只檢查 `ptrs[0..2]` = `{a,b,bias=null}` → `get_pointer_type(nullptr)` 回 unknown → `check_device_ptrs` 回 `pointer 2 is not device USM` → **fast path 回 false → 呼叫者 fallback 到 scalar（安全，但 fast path 靜默失效）**。
- 修：改成 `ptrs[4] = {input, weight, output, bias}` / `{a, b, dst, bias}`（null 項永遠在最後）。
- 驗證：`nobias_dbg2`：修前 `linear nobias ok=0 … pointer 2 is not device USM`、`conv1d nobias ok=0`；修後 `ok=1`、err 空（`logs/nobias_afterfix.log`）。修後 9 op 重跑仍 9/9 PASS（含帶 bias 的）。

**patch**：`xpu/phase23/patches/p23_vpo_gpu_smoke_fixes.patch`（對 `xpu/phase22/snapshot/xpu-vae-perf-opt/src/vae_perf_opt.cpp`，unified diff，`git apply -p1` 驗過，套後與 B70 檔案 byte-exact；`xpu/phase23/snapshot/` = phase22 snapshot + 此 patch）。

---

## 4. 事故與停止條件（重要）

### 4.1 F16 conv3d：L0 driver GPF + 2 次 xe Engine reset → STOP

時間軸（B70 uptime s；2026-12-23 CST）：

1. **20:21:28**（第一跑，`run_smoke_op.sh conv3d_f16`，`VaePrecision::F16`）：
   `RESULT op=conv3d_f16 relL2=2.5468e+03 maxabs=1.9712e+04 finite=NO FAIL 23.788 ms note=f16_mode`；
   dmesg reset 計數 21→21（**這次沒有 reset**）。
   並且 **`f16_output_check` 沒有擋下非有限輸出**（module 回 true）——f16_output_check 的 isfinite 檢查在此情境失效（或輸出本身被讀到非有限位元）。
2. **20:22:04**（同邏輯 binary，只是加了 `fastpath=` 欄位的 printf）：直接執行 → 
   `dmesg [99707.425997] traps: smoke_vpo[239902] general protection fault ip:79c51073fb6a … in libze_intel_gpu.so.1.18.40196[33fb6a,…]`；
   `[99708.497306] xe … Engine reset: engine_class=bcs … guc_id=10`（Faulted Address `0x0000c001ff8e0000`，ASID 371616）；
   `[99714.501346] xe … Engine reset: engine_class=bcs … guc_id=9`（Faulted Address `0x0000c001ffd40000`，ASID 371640；中間 `Engine memory CAT error [18] class=bcs guc_id=9`）。
   其後再跑一次 → `munmap_chunk(): invalid pointer` + core dump（host heap 壞）。
   **reset 計數 21 → 23（2 個新 reset）**。
3. 依規則：**立即停止 GPU 工作**，不再送任何 kernel（包含原本打算做的 sparse-attn XMX 測試）。

**事後靜態分析**：
- 測試本身無 host 端錯誤：half 輸入以 `malloc_host` + `queue::memcpy` staging；`sizeof(sycl::half)==2`、IEEE bits 已驗（`half_check`）。
- fault 位址 `0xc001ff8e0000` / `0xc001ffd40000` 與 phase-20/21 legacy 的 bcs reset 位址**相同**（同一 fault 位址 class）；本次是 **libze_intel_gpu.so 的 host userspace GPF**，同時伴隨 bcs engine reset。
- 差異點（相對已通過的 BF16）：(a) oneDNN conv primitive 用 `dt=f16`（`jit:ir`，scratchpad 1344 B，和 bf16 一樣；pd 建立本身沒 reset）；(b) 之後執行 `f16_output_check`（`single_task` 歸零 flag + `for_each_1d` isfinite 掃描 + `q.memcpy` flag→host）。
- 目前無法靜態判定 root cause（oneDNN 2026.1 GPU f16 conv 的 jit:ir kernel、driver、缺少 `fpmath_mode`、或 `f16_output_check` 的旗標寫法）。**Phase 24 專項**：以單一最小 shape、fresh process + dmesg watch 再驗；先試 `fpmath_mode`/blocked layout，或改「BF16 儲存 + caller 端 f16↔bf16 轉換」；在驗過之前 **`cfg.precision` 保持 BF16（預設）**，audio/video VAE caller 不要開 F16。
- `f16_output_check` 回 true 卻是非有限輸出，也是 Phase 24 要修的項目。
- 註：F16 模式原本就是 opt-in（`config.precision = F16`），不影響 BF16 的 9/9 PASS。

### 4.2（非 GPU）ad-hoc debug 程式的 host segfault

- `nobias_dbg`（我為了快速驗 null-bias 寫的丟棄式程式）在 host CPU segfault：`dmesg [99421.897561] nobias_dbg[221973]: segfault at ffffeaab54dffe00 …`。
- 原因（我的測試程式 bug）：直接對 `malloc_device` 指標寫 `x[i]=bf(0.1f)`（device USM 沒有 host 映射）→ 無效 host 位址。**不是 GPU 問題**：reset 計數 21→21、0 zombie、GPU idle。
- 之後改用 `malloc_host + queue::memcpy` staging 的 `nobias_dbg2` 重做（結果見 §3.3）。`logs/incident_nobias_dbg.txt` 有記錄。

### 4.3 停止條件後的 B70 狀態（`logs/b70_safety_after_incident.txt` / `logs/b70_safety_final.txt`）

- 2026-12-23 20:25/20:26 CST：uptime 連續（無 reboot）、GPU Util 0%、GPU Power 58–59 W、GPU Mem 415 MiB、GPU Core Temp 44°C；**reset 計數 23**；zombie 0；owner 容器 healthy 3（open-webui、artex-postgres、artex-docker-socket-proxy；其餘 up）；SSH 正常、ss 正常。
- 沒有再送任何 GPU kernel；`xpu-smi`/`dmesg` 沒有再出現新 reset。

---

## 5. xpu-sparse-attn（靜態/資源檢查；GPU 未啟動）

詳見 `samples/p23_gpu_vae/logs/static_check_sparse_attn.txt`。

| 檢查項 | 數值/結果 |
|---|---|
| device `local_mem_size` | 131072（128 KiB） |
| SLM layout（static_assert `attn_sparse_xpu.cpp:966`） | `2·kSmemQElems·2 + 4·kSmemSElems·4 + 4·kSmemOElems·4` = 16384+16384+32768 = **65536 B = 64 KiB 恰好**（128 KiB 的 50%；1 WG/XVE 時剛好塞一個） |
| `max_work_group_size` / `max_work_item_sizes` | 1024 / [1024,1024,1024]；`lws=kThreadsPerWG=256`（≤1024，合法）；sub-group sizes 16/32 |
| gws | `num_wgs=min(384, max(1,H·NQ))` → ≤384 → gws ≤ 384×256 = **98304**；H=1、S=128（NQ=NK=2）→ num_wgs=2 → gws=512 |
| `sparse_xmx_available(q)` | `is_gpu() && local_mem_size ≥ 65536` → **true** → 真的 launch 會走 joint_matrix XMX 路徑 |
| SPIR-V（unbundle → llvm-spirv，33248 B，和 p22 的 33 KB 相同） | `OpTypePointer` storage class 4（Workgroup）×5、`OpCooperativeMatrixMulAddKHR`×5、`OpControlBarrier`×20（與 p22 審計一致） |
| kernel local_mem_size（SYCL info） | SYCL 2026.2 `info::kernel` 沒有 local_mem_size trait（UR 有 `UR_KERNEL_GROUP_INFO_LOCAL_MEM_SIZE` 但 SYCL 沒 expose）；`zeKernelGetProperties` 需 kernel handle；fused kernel 是 `launch_attn_sparse_xpu` 內的匿名 lambda，未 submit 的 kernel_bundle `get_kernel_ids()` = 0 → **查不到 kernel-level local_mem_size**（`devprobe2`）。`devprobe` 原意為此探測，只能報 device-level。 |
| `force_dense_fallback` | `launch_attn_sparse_xpu` 在 `force_dense_fallback \|\| topk_ratio<=0 \|\| NK>65535` 時 early-return（呼叫端走 dense path）。 |
| sparse 路徑的 fallback | 同一 fused kernel 內：`use_xmx=false` 走 scalar sub-group（`xmx_qk_bf16`/`xmx_pv_bf16` 回 false）→ 但 **三個 local_accessor 仍在 `launch_attn_sparse_xpu` 無條件配置**（不管 use_xmx）→ **scalar fallback 也會是 64 KiB SLM**，沒有「zero-SLM scalar」可試。 |

**決定：Phase 23 不在 GPU 啟動 xpu-sparse-attn**（任何路徑）。理由：
1. 唯一的靜態資源證據是「64 KiB < 128 KiB（剛好一半）」— 這正是 Phase 22 標記的最大風險；沒有 kernel-level local_mem_size 可直接證實；`sparse_xmx_available()`=true 會讓 launch 走 XMX。
2. 本階段 F16 事故（2 個 engine reset）觸發停止規則 → 不再送 kernel。
3. → **Phase 24**：先縮 SLM/tile（或拆 O 為兩個 d-half 的兩 pass，48 KiB）或改 0-SLM scalar；再以最小 S（例如 S=128,H=1,D=16）單一 fresh process + pre/post 檢查做一次 gated 測試。

---

## 6. 其他模組（xpu-xmx-kernels / xpu-conditioning 等）

- **未做 GPU smoke**：F16 事故後停止 GPU 工作。這兩個模組本階段只做了一段 quick check：`xpu-xmx-kernels` 的 `conv_transpose1d_bf16` host reference（`xmx_conv1d.cpp`）用的是「stride=1, out_L=L+Kw−1、per-position bias、逐次 bf16 RNE 累加」的舊語意，和 vae-perf-opt 的 stride=2（`out_L=2(L−1)+Kw`）不同——若日後要對齊 caller，需先確認語意。Phase 24 再處理（有實際 device kernel 且安全才跑）。
- `xpu-conditioning` 本階段同樣未做 GPU smoke → Phase 24。

---

## 7. 剩餘工作（Phase 24 建議）

1. **xpu-sparse-attn**：縮 SLM（tile 縮小、O 拆兩半/half-pass = 48 KiB）、或 0-SLM scalar 路徑；先在 CPU 確認 kernel local_mem_size（可用 Level Zero `zeKernelGetProperties` 對 compile 出的 kernel handle、或走 ELF/ocloc metadata）；之後才 gated 小 S 一次測試（pre/post xpu-smi/dmesg/zombie），對 dense reference 比 relL2 ≤ 5e-3。
2. **F16 路徑**：專項排查 oneDNN 2026.1 GPU f16 conv（jit:ir）在 B70 的 crash/數值；試 `fpmath_mode`、blocked layout、或 BF16 儲存 + caller 轉換；並修 `f16_output_check`（不再回 true 帶非有限輸出）。Phase 24 前 callers 保持 BF16。
3. **真 weights/gold parity**：把 vae-perf-opt 的 BF16 fast path 接進 xpu-video-vae-encode / xpu-audio-vae-encode（目前尚未 wiring，`XPU_VAE_USE_ONEDNN` 原生 vae modules 還沒接），先小 shape、再 39f/124f（relL2 ≤ 3e-3；時間目標）。注意現有三個 bug 已修；integration 時 caller 要傳 device pointers + in-order queue。
4. **其他模組**：xpu-xmx-kernels、xpu-conditioning 等（具備實際 device kernel 且安全才做極小 synthetic smoke；若仍是 host-reference 就記錄跳過）。
5. **後續**：`xpU-bf16-attn` 已 10/10 PASS（Phase 21）；本階段只做 vae-perf-opt BF16 小 shape；大 shape、true weights 都不在本階段範圍。

---

## 8. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE23.md` | 本報告 |
| `xpu/phase23/snapshot/` | phase22 snapshot + 本階段 patch（4.5 MB；含 `xpu-vae-perf-opt/src/vae_perf_opt.cpp` 修正） |
| `xpu/phase23/patches/p23_vpo_gpu_smoke_fixes.patch` | 3 個 fast-path bug 修正（convT1d stride、attn_projection bias_over_m、null-bias ptr list）；`git apply -p1` 驗過 |
| `samples/p23_gpu_vae/README.md` | 這批 logs/scripts 說明與重現方式 |
| `samples/p23_gpu_vae/scripts/smoke_vpo.cpp` | vae-perf-opt GPU smoke driver（一個 op 一個 process） |
| `samples/p23_gpu_vae/scripts/run_smoke_op.sh` | 單 op 執行 + pre/post 安全檢查（reset 增加 → rc 99 STOP） |
| `samples/p23_gpu_vae/scripts/devprobe.cpp` | device resource query（無 kernel submit） |
| `samples/p23_gpu_vae/scripts/{matmul_probe,pd_inspect,bias_probe,nobias_dbg2,devprobe2}.cpp` | 輔助靜態/暫存檢查程式 |
| `samples/p23_gpu_vae/logs/op_*.log`、`*/{pre,output,post}.txt` | 每 op 結果與安全前後 |
| `samples/p23_gpu_vae/logs/all_ops_afterfix.log` | 修正後 9/9 PASS（reset 21→21） |
| `samples/p23_gpu_vae/logs/before_fix_recorded_values.txt` | 修正前數值 |
| `samples/p23_gpu_vae/logs/op_conv3d_f16.log`、`incident_f16_engine_reset.txt`、`dmesg_after_f16_incident.txt` | F16 事故證據 |
| `samples/p23_gpu_vae/logs/incident_nobias_dbg.txt` | ad-hoc debug 的 host segfault 記錄 |
| `samples/p23_gpu_vae/logs/static_check_sparse_attn.txt` | sparse-attn 靜態/資源表與 gate 決定 |
| `samples/p23_gpu_vae/logs/b70_safety_{before,after_incident,final}.txt`、`devprobe.log`、`nobias_afterfix.log` | 安全快照 / device query / null-bias 修正後 |
| B70 `/tmp/xuan-xpu-p23` | 保留供核對：snapshot（含 patch）+ `p23_smoke/` + logs（可 `rm -rf` 清掉） |

**沒有 commit。** bot-2 / NIMNIM 原目錄未改（唯讀）。owner venv / `~/h3-intel` / 系統套件未動。B70 開機（無 reboot）、GPU idle、owner 容器 healthy、0 zombie、**Engine reset = 23（21 legacy + 2 本階段 F16 事故）**。
