# XPU 第二十四階段：F16 fast-path 安全化、sparse-attn 安全小 shape 驗證（item 93）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE23.md`（BF16 9/9 PASS、F16 conv3d 事故 reset 21→23、sparse-attn 只做靜態、reset=23、GPU idle）。

**本階段結果一句話**：F16 fast path 改為 **fail-closed**（任何 F16 呼叫在建立
oneDNN engine 前就回 `false`，caller 走 scalar fallback）＋ `f16_output_check`
強化為檢查 NaN/Inf/overflow/relL2；host tests **127/127**（host build）與
**115/115**（oneDNN+XMX build）PASS、device check 在 CPU SYCL device 11/11
PASS。xpu-sparse-attn 的 64 KiB SLM XMX fused kernel 在 B70 上做了嚴格 gate
的小 shape GPU smoke：**scalar 與 XMX 各 2 個 shape 都 PASS**
（relL2 2.24e-3 / 2.27e-3、finite、**reset 23→23、無 Oops、0 zombie**）。
BF16 vpo 9 op GPU regression 仍 9/9 PASS。全程 **無新 xe Engine reset**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源/快照** | `xpu/phase23/snapshot/` → B70 `/tmp/xuan-xpu-p24`（4.6 MB；不動 bot-2）。本階段工作副本在 `xpu/phase24/work/`；`xpu/phase24/snapshot/` = phase 23 snapshot + 本階段 patch（與 work 檔 byte-exact）。B70 `/tmp/xuan-xpu-p24` 已清掉（見 §8）；p23 的 `/tmp/xuan-xpu-p23` 保留供核對。 |
| **工具鏈** | B70：oneAPI 2026.2.1（icpx）、oneDNN 2026.1（`/opt/intel/oneapi/dnnl/2026.1`，libdnnl.so.3.13）、`source /opt/intel/oneapi/setvars.sh`。 |
| **F16 安全化（fail-closed）** | `VaePerfOptConfig::precision == F16` 的**所有** public fast-path 入口（conv3d/conv1d/convT1d/linear/attention/swiglu/rvq/attn_projection）在建立 oneDNN engine / primitive / kernel **之前**回 `false`（`f16_fast_path_gate`，`kF16FastPathEnabled=false`）；`is_fast_path_enabled()` 對 F16 也回 false。BF16/FP32 不變。patch：`xpu/phase24/patches/p24_vpo_f16_fail_closed.patch`。 |
| **f16_output_check 強化** | 舊版只檢查 isfinite（exp==31），relL2 2.5e3 的非有限輸出也回 true。新版：NaN/Inf → false；|v|>65504 → false；提供 f32 參考時 relL2>5e-2 → false（double、host 端比對）；device flag 用 `atomic_ref::fetch_max`（無 lost-update）；null/空指標 → false。純函式 `f16_decode` / `f16_output_bits_ok` / `f16_output_relL2_ok` 放 header，host test 可直接測。 |
| **host tests** | vpo host build **127/127 PASS**（原 87 + 40 新：f16_decode/NaN/+Inf/-Inf/overflow/relL2 大誤差/phase-23 signature/F16 disabled fallback×8/BF16 gate 不受影響）；vpo oneDNN+XMX build **115/115 PASS**；f16_output_check **device kernel** 在 CPU SYCL device **11/11 PASS**（finite/NaN/Inf/-Inf/大 relL2/small relL2/empty/phase-23 signature）。sparse-attn host test 38/38 PASS。 |
| **BF16 GPU regression** | 9/9 PASS（conv3d 0.0、conv1d 0.0、convt1d 2.32e-3、linear 0.0、attention 2.22e-3、attention_causal 2.12e-3、swiglu 0.0、rvq 0.0 codes exact、attnp 0.0）；**reset 23→23**。 |
| **F16 GPU** | **完全不送 F16 kernel**（依規則）。只跑 `conv3d_f16gate`：`FALLBACK` + err「F16 fast path is disabled (fail-closed, phase 24)」，0.002 ms，**未建 oneDNN engine**。reset 23→23。 |
| **sparse-attn 靜態** | SLM 65536 B = 64 KiB = device local_mem_size 131072 的 50%；lws=256≤1024；gws=num_wgs×256 ≤ 98304（S=128/H=1 → 512；S=256/H=2 → 2048）；D=128、klen∈{16,32,48,64}、lds=64、ldo=D；joint_matrix 16×16 bf16 tile、D%16==0、klen%16==0 才走 XMX，ragged 走 scalar；topk/tail/merge 索引與 bounds 逐項核對（見 `logs/static_check_sparse_attn_p24.txt`）。抓到 1 個 host launch bug（見下）＋1 個 formal same-value race（flagged，Phase 25）。 |
| **sparse-attn GPU gate（小 shape）** | **scalar 先**：S=128/H=1/D=128/topk=1.0 → relL2 **2.2403e-3**，maxabs 4.88e-4，finite，5.9 ms（PASS）；S=256/H=2/D=128 → relL2 **2.2675e-3**，6.3 ms（PASS）。**XMX fused**：同兩 shape → relL2 **2.2403e-3 / 2.2675e-3**（與 scalar 相同值）、3.5 ms / 3.8 ms、finite（PASS）；首次 XMX launch ~48 ms（含 JIT）。每個 run 前後 xpu-smi/dmesg/zombie：**reset 23→23、無 Oops、0 zombie、GPU idle**。 |
| **本階段修的 bug（static + 小 shape 揭露）** | ① `launch_sparse_prep_xpu` 的 `nd_range<3>` + lws(256,1,1) 在 `NK≤7`（S_kv≤448）時 gws.x=1 < 256 → SYCL 丟「Local work-group size exceeds global range size」。改為 1-D work-group grid（`ceil(NK/8)*ceil(NQ/8)*H` groups × 256 threads），kernel 由線性 group id 解出 (kb_tile, qb_tile, h)；數學不變。patch：`xpu/phase24/patches/p24_sparse_prep_launch.patch`。②（測試 driver 自己的 bug，非模組）：dense 參考算成 P²、Q/K/V row stride 應為 H*D、fused 前沒跑 prep、k/kv 傳 stride=D 而非 H*D — 已修，模組源碼無關。 |
| **其他模組** | `xpu-xmx-kernels`：`src/kernels/*` 與 `src/onednn/*` 全是 **host reference + SYCL stub**（`xmx_conv1d/conv3d/snake_attn.cpp` 的 queue 參數未用、無 parallel_for/submit）→ **跳過 GPU smoke**，記錄待 Phase 25/post-MVP。`xpu-conditioning` / `xpu-conditioning-elementwise-sycl-kernels`：**全部 host stub**（`(queue& /*q*/…)`，無 submit/parallel_for，回 not-implemented）→ **跳過**。 |
| **事故/停止** | 無 engine reset / 無 Oops / 無 GPU crash。唯一異常：**rvq smoke op 間歇性 host teardown segfault**（印完 RESULT PASS 後 rc=139；無 xe reset，reset 23→23）— 用 **Phase 23 舊 binary 也重現**（1/10），非本階段引入；-O0 build rc=0；詳 `logs/incident_rvq_teardown_segfault.txt`。 |
| **B70 狀態** | 開機（uptime 連續、無 reboot）、GPU idle 0%、GPU Mem 415 MiB、0 zombie、owner 容器 healthy 3、SSH 正常、**reset 計數 23（無新增）**、無新 Oops。 |
| **交付** | `XPU_PORT_PHASE24.md`（本檔）、`xpu/phase24/snapshot/`、`xpu/phase24/patches/{p24_vpo_f16_fail_closed.patch,p24_sparse_prep_launch.patch}`、`xpu/phase24/work/`、`samples/p24_gpu_safety/{README.md,scripts/,logs/}`。**無 commit**。 |

---

## 1. 來源、快照與安全前置

1. **快照**：`xpu/phase23/snapshot/` → B70 `/tmp/xuan-xpu-p24/`（4.6 MB）。工作副本 `xpu/phase24/work/xpu-vae-perf-opt/`、`xpu/phase24/work/xpu-sparse-attn/`。`xpu/phase24/snapshot/` = phase 23 snapshot + patches（`git apply -p1` 驗過；與 work 檔 byte-exact）。未改 owner venv / `~/h3-intel` / 系統套件。
2. **B70 安全前置（`logs/b70_safety_before.txt`，12:38:56Z）**：uptime 1 day 3:58（無 reboot）、GPU Util 0%、GPU Mem 415 MiB、Power 59 W、Core Temp 44°C、zombie 0、owner healthy 3（open-webui / artex-postgres / artex-docker-socket-proxy）、reset_count **23**、oops/segfault 計數 6（全為歷史）、ss 正常。
3. **規則**：一個 process 一個 in-order queue、device USM + `malloc_host` pinned staging；每個 GPU run 由 `run_gated.sh` 包住（pre/post xpu-smi/dmesg/zombie/healthy/reset/oops 快照；reset 增加 → rc 99 STOP，zombie 增加 → rc 98；不重試）；一次只跑一個 GPU 工作；任何 crash/segfault/engine reset/Oops 立即停手。
4. **本階段不送 F16 kernel**（依任務：先 CPU/static；F16 隔離排查留 Phase 25）。

---

## 2. F16 fast-path 安全化（fail-closed）— 變更

### 2.1 `f16_fast_path_gate`（`src/vae_perf_opt.cpp`）

```cpp
// header (vae_perf_opt.hpp) / .cpp
inline constexpr bool kF16FastPathEnabled = false;
```
- 8 個 public fast-path 入口的第一個 precision 判斷前插入
  `if (!f16_fast_path_gate(cfg_, err, "<who>")) return false;`
  （conv3d_bf16, conv1d_bf16, conv_transpose1d_bf16, linear_bf16,
  attention_bf16, swiglu_ffn_bf16, rvq_quantize_bf16, attn_projection_bf16）。
- F16 時回 `false` 且 err =「<who>: F16 fast path is disabled (fail-closed, phase 24).
  Phase 23 showed the oneDNN f16 conv3d path on B70 produces non-finite output and
  can reset the xe engine; use VaePrecision::BF16 (default) or FP32. F16 is
  re-enabled only after an isolated Phase 25 investigation.」
- 這在 `zednn_begin` / `dnnl::convolution_forward::primitive_desc` / 任何 kernel
  之前 → **不建立 engine、不送任何 kernel**；caller 的 scalar SYCL fallback 接手。
- `is_fast_path_enabled()`：`precision == F16` → false（BF16 仍 true；FP32 仍 false）。
- `configure()` 仍接受 F16 config（只是 fast path 不會跑）。
- header 的 `VaePrecision::F16` 註解與 `NOTES-IMPL.md`/`README.md` 加入 phase 24
  fail-closed 說明與 Phase 23 事故原因。

### 2.2 `f16_output_check` 強化（device kernel 部分，保留給 Phase 25 重新啟用時用）

| 檢查 | 舊（phase 23） | 新（phase 24） |
|---|---|---|
| NaN / Inf | `f16_bits_finite` 檢查 exp==31（work-items 以 plain `flag[0]=1u` 寫旗標） | 檢查 exp==31（bit 0）＋ `atomic_ref<uint32_t>::fetch_max`（無 lost-update） |
| 有限但 > 65504 | 沒檢查 | `(bits & 0x7FFF) > 0x7BFF` → bit 1 → false |
| 數值準確度 | 沒有 | 傳 f32 參考時：readback 到 pinned host，double relL2 > 5e-2 → false |
| null / n<=0 | n<=0 true、null 會 deref | null out/flag → false；n<=0 → true |
| 傳回 false 的訊息 | 「f16 output contains non-finite values」 | 明確區分 non-finite / |v|>65504 / relL2>5e-2 vs reference |

header 純函式：`f16_decode(uint16_t)`、`f16_output_bits_ok(bits,n)`、
`f16_output_relL2_ok(out_bits, ref_f32, n)`（門檻 `kF16MaxAbs=65504.0f`、
`kF16MaxRelL2=5.0e-2f`）。call sites 改為 5 參數（`ref_f32`；conv3d/conv1d/
linear 的 API 沒有參考 → nullptr）。

### 2.3 本階段實際 GPU 只驗「gate 生效」

`conv3d_f16gate`（smoke_vpo_p24.cpp 新 op）：F16 config + conv3d 呼叫 →
`RESULT op=conv3d_f16gate fastpath=FALLBACK relL2=999 maxabs=999 finite=n/a PASS 0.002 ms note=fail_closed_gate`
（`ok=false`、err 含「F16 fast path is disabled」、**0.002 ms 表示完全沒進
oneDNN**；reset 23→23）。**不重跑 F16 GPU 事故路徑。**

---

## 3. 靜態核對 × host tests（無 GPU）

### 3.1 vpo host tests（B70，icpx -fsycl）

| build | 結果 |
|---|---|
| `icpx -fsycl -O2 -std=c++20`（無 oneDNN/XMX，host build） | **127/127 PASS**（phase 22/23 的 87 + 40 新） |
| `-DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS`（oneDNN 2026.1） | **115/115 PASS** |
| `f16check_cpu`（device `f16_output_check` 跑在 **CPU SYCL device**，非 GPU） | **11/11 PASS** |

新測試覆蓋（`tests/test_vae_perf_opt.cpp`）：`f16_decode` 0x3C00/0xBC00/0x0000/
0x7BFF/0x7C00(+Inf)/0xFC00(-Inf)/0x7E00(NaN)/0x7C01(sNaN)/0x0001(subnormal)；
`f16_output_bits_ok` finite→true、NaN→false、+Inf→false、-Inf→false、0x7C00→false、
n=0→true、null→false；`f16_output_relL2_ok` identical→true、~1.5e-3→true、
huge→false、NaN→false、phase-23 signature→false；`kF16FastPathEnabled==false`；
F16：`fast_path_enabled()==false`、8 個 op 全部 false 且 err 含 fail-closed；
BF16：config enabled、conv3d 未被 F16 gate 擋（err 不含 fail-closed）。

### 3.2 xpu-sparse-attn 靜態核對（`samples/p24_gpu_safety/logs/static_check_sparse_attn_p24.txt`）

| 項目 | 數值/結果 |
|---|---|
| device | Arc Pro B70 Graphics；`local_mem_size=131072`、`max_wg=1024`、max_work_item_sizes [1024,1024,1024]、sub_group sizes 16/32、global ~31.9 GiB |
| SLM（static_assert `attn_sparse_xpu.cpp:966`） | Q 16384 + S 16384 + O 32768 = **65536 B = 64 KiB 恰為 131072 的 50%**；2 WG/XVE 剛好不足（1 WG/XVE 為上限）；occupancy 風險註記 |
| gws/lws | lws=256（≤1024）；gws=min(384,max(1,H*NQ))*256 ≤ **98304**；S=128/H=1→NQ=NK=2→gws 512；S=256/H=1→gws 1024；S=256/H=2→gws 2048 |
| XMX gate | `sparse_xmx_available(q)`：is_gpu && local_mem_size≥65536 → **true**（正常 xmx binary 會走 joint_matrix）；scalar binary 用 `-DXPU_SPARSE_FORCE_SCALAR`（phase 24 test hook，production 不定義）走**同一 kernel 的 scalar sub-group 路徑、同一 64 KiB SLM** |
| joint_matrix shape | 16×16 bf16 tile（ARow/BRow/BCol + f32 Acc）、D%16==0、klen%16==0 才 XMX；ragged 走 scalar；lds=64（scores [64,64] f32 16 KiB）、ldo=D（O [64,128] f32 32 KiB）；QK：A=Q chunk（SLM，q_ld=D）、B=K^T col-major（global，ld=k_stride）；PV：A=P bf16（SLM 前半）、B=V row-major（global，ld=v_stride） |
| 索引/bounds | 逐項核對（`static_check_sparse_attn_p24.txt` §5）：smem_q[e] e<64*D、tlen clamp；k_head/v_head + h*D；o_head=t0*out_stride+h*D（out_stride=H*D）；qmean=(h*NQ+qb)*D；kmean=h*NK*D；exact_idx (h*NQ+qb)*topk_cap（cnt≤64）；topk/tail/merge：`sel_idx` cnt≤topk≤min(cap,NK)≤64；candidate≤64；`klen≤64`；`t≥tlen` 的 P 列/列 row 歸零；tree reductions 在 smem_o[0..256)（smem_o 8192 f32）；row owners tid<tlen≤64；P bf16 head 8192 B≤16384 B |
| **發現** | ① **host launch bug**（已修）：prep `nd_range<3>`+lws(256,1,1)、gws.x=ceil(NK/8)=1（NK≤7，S_kv≤448）→ SYCL「Local work-group size {1,1,256} is greater than global range size {1,1,1}」→ 改 1-D grid（`p24_sparse_prep_launch.patch`）。② **formal same-value race**（flagged、未改）：tail_vec_final 發布後 row owners 讀 `smem_o[d]`，row 0 同值寫回 `smem_o[d]`（r≥1 寫 r*D+d≥D 不重疊）— 值相同屬 benign，但 SYCL formal race，列 Phase 25 cleanup。 |

### 3.3 xpu-xmx-kernels / xpu-conditioning（其他模組：跳過 GPU）

| 模組 | 實際 device kernel？ | 結論 |
|---|---|---|
| xpu-xmx-kernels `src/kernels/{xmx_gemm_convrot,xmx_rmsnorm_rope,xmx_swiglu}.cpp` | **否**：`host C++20 reference; SYCL stub`、`return false` | 跳過 GPU smoke |
| xpu-xmx-kernels `src/onednn/{xmx_conv1d,xmx_conv3d,xmx_snake_attn}.cpp` | **否**：`SYCL stub for B70`、queue 參數未用、無 parallel_for/submit | 跳過 |
| xpu-conditioning `src/conditioning_xpu.cpp` | **否**：host prototype；`forward_time_embedder: host stub` | 跳過 |
| xpu-conditioning-elementwise-sycl-kernels `src/kernels/*.cpp` | **否**：`(queue& /*q*/…)`、無 submit/parallel_for、`host stub needs …` | 跳過 |

→ 列 Phase 25/post-MVP（要等實際 SYCL device kernel 寫好才有 GPU 可測）。

---

## 4. GPU 測試矩陣（全部經 `run_gated.sh`；一個 process 一個 shape/op）

### 4.1 vpo BF16 regression（9 op，合成資料，同 Phase 23 小 shape）

| op | relL2 | maxabs | finite | fastpath | 時間 | 結果 | reset |
|---|---|---|---|---|---|---|---|
| conv3d | 0.0 | 0.0 | yes | TAKEN | 12.755 ms | PASS | 23→23 |
| conv1d | 0.0 | 0.0 | yes | TAKEN | 11.923 ms | PASS | 23→23 |
| conv_transpose1d | 2.3178e-3 | 1.9531e-3 | yes | TAKEN | 7.022 ms | PASS | 23→23 |
| linear | 0.0 | 0.0 | yes | TAKEN | 3.947 ms | PASS | 23→23 |
| attention | 2.2194e-3 | 9.7676e-4 | yes | TAKEN | 137.990 ms（首跑含 JIT） | PASS | 23→23 |
| attention_causal | 2.1218e-3 | 1.9531e-3 | yes | TAKEN | 7.174 ms | PASS | 23→23 |
| swiglu | 0.0 | 0.0 | yes | TAKEN | 15.661 ms | PASS | 23→23 |
| rvq | 0.0（codes_exact=yes） | 0.0 | yes | TAKEN | 2.401 ms | PASS（見 §5 teardown） | 23→23 |
| attn_projection | 0.0 | 0.0 | yes | TAKEN | 54.962 ms | PASS | 23→23 |
| **F16 gate** `conv3d_f16gate` | n/a（999） | n/a | n/a | **FALLBACK** | 0.002 ms | **PASS（fail-closed gate）** | 23→23 |

（9/9 與 Phase 23 數值一致 → BF16 fast path 未被 F16 gate 影響。）

### 4.2 xpu-sparse-attn 小 shape（合成資料；host dense 參考 f32 累積 bf16 RNE）

| mode | shape（S,H,D,topk） | NQ/NK | gws | relL2 | maxabs | finite | 時間 | 結果 | reset |
|---|---|---|---|---|---|---|---|---|---|
| prep only | 128,1,128,1.0 | 2/2 | 256（2 groups × 256） | — | — | — | 47.3 ms（首跑） | PASS（只跑 prep；1-D grid 修正後 gws=512） | 23→23 |
| scalar | 128,1,128,1.0 | 2/2 | 512 | **2.2403e-3** | 4.8828e-4 | yes | 5.9 ms | **PASS** | 23→23 |
| **xmx** | 128,1,128,1.0 | 2/2 | 512 | **2.2403e-3** | 4.8828e-4 | yes | 3.536 ms（首跑 48.2 ms 含 JIT） | **PASS** | 23→23 |
| scalar | 256,2,128,1.0 | 4/4 | 2048 | **2.2675e-3** | 4.8828e-4 | yes | 6.297 ms | **PASS** | 23→23 |
| **xmx** | 256,2,128,1.0 | 4/4 | 2048 | **2.2675e-3** | 4.8828e-4 | yes | 3.801 ms（首跑 4.5 ms） | **PASS** | 23→23 |

- XMX 與 scalar 在同 shape 的 relL2/maxabs **相同**（XMX 有 joint_matrix bf16
  tile，scalar 走 sub-group；這裡兩者輸出一致）。
- 每次 run 的 pre/post：xpu-smi GPU Util 0% / Mem 415→228 MiB、reset_count
  23→23、zombie 0、healthy 3、oops/segfault 計數不變。
- **第一次 XMX fused launch 沒有 segfault/engine reset** → 依 gate 規則可繼續
  測較小 shape（S=256/H=2/D=128）→ PASS。**沒有**跑大 shape / 真 weights / gold。
- **沒有**遇到 runtime local mem / launch error。
- 依 `NOTES-IMPL.md` 根因備註：`xpu-sparse-attn` 的 `sparse_prep_kernel` 舊
  `nd_range<3>` 在 S_kv≤448（NK≤7）會丟 SYCL 例外（見 §3.2）；已修（1-D grid），
  修後 S=128 的 prep 可跑；prep 的 `q_blk_mean` 值正常（-0.058, -0.029, …）；
  proxy bits 為 0 是因為 ordered_fp16 對 q·k 的和 ~ -0.0007 / +0.0003 的 bf16 RNE
  （~0）——**待 Phase 25 確認** proxy 的量化語意（目前 topk=1.0 所以不影響本次
  測試；`select_topk` 在 topk=NK 時回全選）。

### 4.3 本階段 GPU run 清單（log 檔）

`p24_vpo_bf16_{conv3d,conv1d,convt1d,linear,attention,attention_causal,swiglu,rvq,rvq_retry,attnp}_*`
`p24_vpo_f16gate_*`、`p24_sparse_prep_only_*`、`p24_sparse_scalar_128_1_128_{,2,3,4,diag}_*`、
`p24_sparse_xmx_128_1_128_{,2,3}_*`、`p24_sparse_scalar_256_2_128_{,2}_*`、
`p24_sparse_xmx_256_2_128_{,2}_*`（每個 `_pre` / `_output` / `_post`）。
失敗/中途 log：`p24_sparse_scalar_128_1_128`（舊 driver 沒跑 prep → 全 0）、
`p24_sparse_prep_only`（第一次: nd_range<3> 例外 → 修後 PASS）、
`p24_sparse_xmx_128_1_128`（舊 xmx binary 沒 prep → 全 0）— 均為測試
driver/launch 修正過程，非模組回歸。

---

## 5. 事故 / 停止條件

### 5.1 無 GPU 事故

- 全程 **reset_count 23→23**（每次 run 的 pre/post 都比對）、無 xe Oops、無
  GPU crash、無 zombie、owner 容器 healthy、GPU idle。
- **沒有送 F16 kernel**；`conv3d_f16gate` 完全沒進 oneDNN（0.002 ms）。
- XMX fused kernel 第一次 launch 就 PASS，沒有 segfault/engine reset；因此依
  規則做了第二個（仍很小）shape，也沒有問題。

### 5.2 唯一異常：rvq smoke op 間歇性 host teardown segfault（非 GPU）

- 現象：`smoke_vpo rvq` 印出 `RESULT op=rvq … PASS` 後，process 有時
  rc=139（SIGSEGV，host userspace，在 mapped code library；`dmesg`: segfault
  at 0x79… error 14, ip 0x79…）。**無 xe Engine reset**、reset 23→23、無 Oops。
- 重現率：p24 build 3/10、p23 舊 binary **1/10**（`/tmp/p23bins/smoke_vpo rvq`）
  → **Phase 23 就存在**、非本階段引入、與 vpo 模組碼無關（-O0 rc=0）。
- 判定：ad-hoc smoke driver 的 buffer teardown 生命週期（process exit 時
  `sycl::free`），與 Phase 23 §4.2 的 nobias_dbg host segfault 同類。
- 處理：無 GPU reset → 不觸發停止；rvq 的 PASS 有效，其餘 8 op 不受影響。
  列 Phase 25：修 driver teardown。詳：`logs/incident_rvq_teardown_segfault.txt`。

### 5.3 測試 driver 自身的 bug（均已修，非模組）

- dense 參考公式：`acc += s[c]*inv*V`（原誤 `acc += s[c]*V` 再乘 inv）。
- Q/K/V row stride = `H*D`（原傳 `D`，H=2 時錯）。
- fused 模式要先呼叫 `launch_sparse_prep_xpu`（原直接 fused → workspace 未初始化 → 全 0）。

### 5.4 模組本身在本階段修的 bug

- `launch_sparse_prep_xpu` 的 3D grid（見 §3.2）；`p24_sparse_prep_launch.patch`。
- （Phase 24 hook）`-DXPU_SPARSE_FORCE_SCALAR` 讓 `sparse_xmx_available()` 回 false
  （compile-time、production 不定義）。

---

## 6. 剩餘 blocker / Phase 25 下一步

1. **F16 隔離排查（Phase 25，另開）**：單一最小 shape、fresh process、dmesg
   watch；先試 `fpmath_mode` / blocked layout / BF16 儲存 + caller 轉換；
   修 root cause 後再把 `kF16FastPathEnabled` 改回 true 並用強化版
   `f16_output_check`（含 f32 參考 relL2）重驗。**在此之前 F16 永遠 fail-closed**。
2. **xpu-sparse-attn 大 shape / 真 weights**：S 大/多 head、topk_ratio 0.1/0.5、
   tail（topk<NK）與 reweight_tail、Spark-Reblock、dense parity vs sidecar、
   效能 vs dense（目標 ≤ 250 ms/layer @ S=37,740）；XMX-vs-scalar parity 在大
   shape 下逐項重驗（小 shape 已相同值）；formal same-value race cleanup；
   SLM 64 KiB occupancy 若不足 → 拆 O 兩個 d-half（48 KiB）；`proxy` 的
   ordered_fp16 量化語意（本次 q·k 和 ~0 → bf16 0）需確認。
3. **其他模組**：xpu-xmx-kernels / xpu-conditioning 需先有實際 SYCL device
   kernel（目前全是 host reference + stub）才有 GPU smoke；`xmx_conv1d.cpp`
   的 host reference 語意（stride=1）與 vae-perf-opt stride=2 不同，需對齊。
4. **真 weights/gold parity**：vae-perf-opt BF16 fast path 接進
   xpu-video-vae-encode / xpu-audio-vae-encode（尚未 wiring），先小 shape 再
   39f/124f（relL2 ≤ 3e-3、時間目標）。
5. **driver**：rvq teardown segfault（見 §5.2）；smoke driver 也需改用最終
   teardown 順序。
6. **B70 `/tmp/xuan-xpu-p24`**：本階段結束**已清掉**（`rm -rf`）。
   `/tmp/xuan-xpu-p23` 保留供核對。B70 保持開機、GPU idle、owner 容器 healthy、
   0 zombie、reset 23。

---

## 7. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE24.md` | 本報告 |
| `xpu/phase24/snapshot/` | phase 23 snapshot + phase 24 patch（`xpu-vae-perf-opt/{src,include,tests}` 已改、`xpu-sparse-attn/src` 已改；`NOTES-IMPL.md`/`README.md` 加 phase 24 註記） |
| `xpu/phase24/patches/p24_vpo_f16_fail_closed.patch` | F16 fail-closed gate + f16_output_check 強化 + header 純函式 + host tests（`git apply -p1` 驗過） |
| `xpu/phase24/patches/p24_sparse_prep_launch.patch` | `sparse_prep_kernel` 1-D work-group grid 修正 + `XPU_SPARSE_FORCE_SCALAR` test hook（`git apply -p1` 驗過） |
| `xpu/phase24/work/` | 本階段編輯中的工作副本（與 snapshot byte-exact） |
| `samples/p24_gpu_safety/README.md` | 這批 logs/scripts 說明與重現方式 |
| `samples/p24_gpu_safety/scripts/smoke_vpo_p24.cpp` | vpo smoke driver（phase 23 driver + `conv3d_f16gate` op） |
| `samples/p24_gpu_safety/scripts/smoke_sparse_attn.cpp` | sparse-attn 小 shape GPU driver（prep/scalar/xmx） |
| `samples/p24_gpu_safety/scripts/f16check_cpu.cpp` | device `f16_output_check` 的 CPU SYCL device 測試 |
| `samples/p24_gpu_safety/scripts/run_gated.sh` | 單一 GPU job 的 pre/post 安全快照 + STOP 條件 |
| `samples/p24_gpu_safety/logs/test_vpo_{host,onednn}.log`、`f16check_cpu.log`、`test_sparse_host.log` | host/CPU 測試結果（127/127、115/115、11/11、38/38） |
| `samples/p24_gpu_safety/logs/p24_*_{pre,output,post}.txt` | 每個 GPU run 的輸出與安全前後 |
| `samples/p24_gpu_safety/logs/static_check_sparse_attn_p24.txt` | sparse-attn 靜態 re-audit 與 gate 決定 |
| `samples/p24_gpu_safety/logs/incident_rvq_teardown_segfault.txt` | rvq teardown host segfault 證據與判定 |
| `samples/p24_gpu_safety/logs/b70_safety_{before,final}.txt` | B70 安全快照（reset 23→23） |
| B70 `/tmp/xuan-xpu-p24` | **已清掉**（結束時 `rm -rf`）；`/tmp/xuan-xpu-p23` 保留 |

**沒有 commit。**

---

## 8. 收尾

- B70 `/tmp/xuan-xpu-p24` 已 `rm -rf`（`/tmp/p24_logs.tgz`、`/tmp/p24apply` 等
  暫存也清掉）；`/tmp/xuan-xpu-p23` 保留供核對。
- B70 保持開機（無 reboot）、GPU idle（0%）、GPU Mem 415 MiB、owner 容器
  healthy 3、0 zombie、SSH 正常、Engine reset **23**（本階段無新增）、無新
  xe Oops。
- 未改 owner venv / `~/h3-intel` / 系統套件；xpu 模組只在 `xpu/phase24/`、
  `samples/p24_gpu_safety/`、`XPU_PORT_PHASE24.md` 新增；無 commit。
